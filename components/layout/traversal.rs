/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::sync::Arc;
use std::sync::atomic::Ordering;

use layout_api::{
    DangerousStyleElement, DangerousStyleNode, LayoutDamage, LayoutElement, LayoutNode,
};
use script::layout_dom::ServoLayoutNode;
use style::context::{SharedStyleContext, StyleContext};
use style::dom::{NodeInfo, TElement, TNode};
use style::selector_parser::RestyleDamage;
use style::traversal::{DomTraversal, recalc_style_at};

use crate::BoxTree;
use crate::context::LayoutContext;
use crate::dom::{DOMLayoutData, NodeExt};
use crate::layout_root::LayoutRoot;

pub struct RecalcStyle<'a> {
    context: &'a LayoutContext<'a>,
}

impl<'a> RecalcStyle<'a> {
    pub(crate) fn new(context: &'a LayoutContext<'a>) -> Self {
        RecalcStyle { context }
    }
}

fn has_paint_worklet(style: &style::properties::ComputedValues) -> bool {
    style
        .get_background()
        .background_image
        .0
        .iter()
        .any(|image| matches!(image, style::values::generics::image::Image::PaintWorklet(_)))
}

fn style_visually_unchanged_for_repaint(
    old: &style::properties::ComputedValues,
    new: &style::properties::ComputedValues,
    allow_zero_opacity_elision: bool,
) -> bool {
    if std::ptr::eq(old, new) {
        return true;
    }
    // During static `opacity: 0` animation plateaus (e.g. keyframes holding `opacity: 0`
    // while custom properties or gradients are evaluated), neither the old nor new style
    // paints visible pixels. Once opacity becomes non-zero, `old != new` produces a real
    // repaint and repairs fragment styles.
    if allow_zero_opacity_elision &&
        old.get_effects().opacity == 0.0 &&
        new.get_effects().opacity == 0.0
    {
        return true;
    }
    // Stylo conservatively inserts `RestyleDamage::REPAINT` whenever custom properties
    // change in case a Paint Worklet reads them. When neither style uses a paint worklet
    // and all visual style structs are equal, no display list rebuild is needed.
    !has_paint_worklet(old) &&
        !has_paint_worklet(new) &&
        old.get_background() == new.get_background() &&
        old.get_border() == new.get_border() &&
        old.get_outline() == new.get_outline() &&
        old.get_effects() == new.get_effects() &&
        old.get_inherited_text() == new.get_inherited_text() &&
        old.get_text() == new.get_text() &&
        old.get_box() == new.get_box() &&
        old.get_inherited_box() == new.get_inherited_box() &&
        old.get_svg() == new.get_svg() &&
        old.get_inherited_svg() == new.get_inherited_svg() &&
        old.get_column() == new.get_column() &&
        old.get_inherited_ui() == new.get_inherited_ui() &&
        old.get_ui() == new.get_ui()
}

fn element_styles_visually_unchanged_for_repaint(
    old: &style::data::ElementStyles,
    new: &style::data::ElementStyles,
    allow_zero_opacity_elision: bool,
) -> bool {
    let primary_unchanged = match (old.get_primary(), new.get_primary()) {
        (Some(old_p), Some(new_p)) => {
            style_visually_unchanged_for_repaint(old_p, new_p, allow_zero_opacity_elision)
        },
        (None, None) => true,
        _ => false,
    };
    if !primary_unchanged {
        return false;
    }
    old.pseudos
        .as_array()
        .iter()
        .zip(new.pseudos.as_array().iter())
        .all(|(old_pseudo, new_pseudo)| match (old_pseudo, new_pseudo) {
            (Some(old_s), Some(new_s)) => {
                style_visually_unchanged_for_repaint(old_s, new_s, allow_zero_opacity_elision)
            },
            (None, None) => true,
            _ => false,
        })
}

impl<'dom, E> DomTraversal<E> for RecalcStyle<'_>
where
    E: DangerousStyleElement<'dom> + TElement,
    E::ConcreteNode: 'dom + DangerousStyleNode<'dom>,
{
    fn process_preorder<F>(
        &self,
        context: &mut StyleContext<E>,
        node: E::ConcreteNode,
        note_child: F,
    ) where
        F: FnMut(E::ConcreteNode),
    {
        let Some(dangerous_style_element) = node.as_element() else {
            return;
        };

        let layout_element = dangerous_style_element.layout_element();
        let had_style_data = layout_element.style_data().is_some();
        layout_element.initialize_style_and_layout_data::<DOMLayoutData>();
        layout_element.ensure_presentational_hints();

        let mut element_data = dangerous_style_element.mutate_data().unwrap();
        let is_svg_element = dangerous_style_element.is_svg_element();
        let will_restyle = element_data.restyle_kind().is_some();
        let had_empty_damage = element_data.damage.is_empty();

        // Snapshot prior styles only when this element is actually going to be restyled.
        let old_animation_styles = if had_style_data &&
            had_empty_damage &&
            will_restyle &&
            !dangerous_style_element.has_snapshot() &&
            dangerous_style_element.may_have_animations()
        {
            Some(element_data.styles.clone())
        } else {
            None
        };
        let old_svg_style = if old_animation_styles.is_none() &&
            had_style_data &&
            is_svg_element &&
            will_restyle &&
            !element_data.damage.contains(RestyleDamage::REPAINT)
        {
            element_data.styles.get_primary().cloned()
        } else {
            None
        };
        if !had_style_data {
            element_data.damage = RestyleDamage::reconstruct();
        }

        recalc_style_at(
            self,
            context,
            dangerous_style_element,
            &mut element_data,
            note_child,
        );

        if is_svg_element && !element_data.damage.contains(RestyleDamage::REPAINT) {
            let old_primary = old_svg_style
                .as_ref()
                .or_else(|| old_animation_styles.as_ref().and_then(|s| s.get_primary()));
            if let Some(old_style) = old_primary &&
                let Some(new_style) = element_data.styles.get_primary() &&
                !std::ptr::eq(&**old_style, &**new_style) &&
                (old_style.get_inherited_svg() != new_style.get_inherited_svg() ||
                    old_style.get_svg() != new_style.get_svg() ||
                    old_style.get_inherited_box().dominant_baseline !=
                        new_style.get_inherited_box().dominant_baseline)
            {
                element_data.damage.insert(RestyleDamage::REPAINT);
            }
        }

        if let Some(old_styles) = old_animation_styles &&
            element_data.damage == RestyleDamage::REPAINT &&
            element_styles_visually_unchanged_for_repaint(
                &old_styles,
                &element_data.styles,
                !is_svg_element,
            )
        {
            element_data.damage.remove(RestyleDamage::REPAINT);
        }
    }

    #[inline]
    fn needs_postorder_traversal() -> bool {
        false
    }

    fn process_postorder(&self, _style_context: &mut StyleContext<E>, _node: E::ConcreteNode) {
        panic!("this should never be called")
    }

    fn shared_context(&self) -> &SharedStyleContext<'_> {
        &self.context.style_context
    }
}

#[servo_tracing::instrument(skip_all)]
pub(crate) fn compute_damage_and_rebuild_box_tree<'dom>(
    box_tree: &mut Option<Arc<BoxTree>>,
    layout_context: &LayoutContext,
    dirty_root: ServoLayoutNode<'dom>,
    root_node: ServoLayoutNode<'dom>,
    damage_from_environment: LayoutDamage,
    layout_roots: &mut Vec<LayoutRoot<'dom>>,
) -> LayoutDamage {
    let dirty_root_is_purely_out_of_flow_abspos = dirty_root
        .has_no_box_or_is_out_of_flow_abspos_box() &&
        dirty_root.is_display_none_or_abspos_generating_box();

    // First process damage below the dirty root, returning the damage that
    // should be propagated upward into the clean part of the tree.
    let layout_damage = compute_damage_and_rebuild_box_tree_below_dirty_root(
        layout_context,
        dirty_root,
        damage_from_environment,
        layout_roots,
    );

    // If there was no box tree at all at this point, a full box tree / fragment
    // tree layout is necessary and there is no point processing any other damage.
    if box_tree.is_none() {
        *box_tree = Some(Arc::new(BoxTree::construct(layout_context, root_node)));
        return layout_damage;
    }

    // Propagate the damage from the dirty part of the tree upward. In this part of
    // the traversal no elements can add damage, but they might isolate damage being
    // propagated upward between the dirty root and the root of the DOM.
    let layout_damage = compute_damage_and_rebuild_box_tree_above_dirty_root(
        layout_context,
        dirty_root,
        layout_damage,
        dirty_root_is_purely_out_of_flow_abspos,
        layout_roots,
    );

    // We could not find a place in the middle of the tree to run box tree reconstruction,
    // so just rebuild the whole tree.
    if layout_damage.contains(LayoutDamage::DescendantHasBoxDamage) {
        *box_tree = Some(Arc::new(BoxTree::construct(layout_context, root_node)));
    }

    layout_damage
}

#[expect(unsafe_code)]
#[servo_tracing::instrument(skip_all)]
pub(crate) fn compute_damage_and_rebuild_box_tree_above_dirty_root<'dom>(
    layout_context: &LayoutContext,
    dirty_root: ServoLayoutNode<'dom>,
    layout_damage: LayoutDamage,
    dirty_root_is_purely_out_of_flow_abspos: bool,
    layout_roots: &mut Vec<LayoutRoot<'dom>>,
) -> LayoutDamage {
    // Cases where propagating damage up the tree is necessary:
    //
    // 1. Box tree layout of the dirty root is necessary, in which case we
    //    search for a place to re-run box tree layout and also invalidate
    //    all fragments and fragment caches to the root.
    // 2. Fragment tree layout needs to run again, in which case fragments
    //    and fragment caches need to be invalidated.
    // 3. Overflow is dirty, in which case overflow needs to be cleared.
    //
    // In every other case, just return early (after ensuring any repaint-only
    // SVG descendant restyle still queues its enclosing `<svg>` for re-serialization).
    let needs_fragment_tree_rebuild = layout_damage.contains(LayoutDamage::Relayout);
    let needs_overflow_recalculation = layout_damage.contains(LayoutDamage::RecalculateOverflow);
    if !needs_fragment_tree_rebuild && !needs_overflow_recalculation {
        assert!(!layout_damage.contains(LayoutDamage::DescendantCollectedAsLayoutRoot));
        if !layout_damage.is_empty() &&
            dirty_root
                .as_element()
                .is_some_and(|e| unsafe { e.dangerous_style_element().is_svg_element() })
        {
            let mut maybe_parent_node = unsafe { dirty_root.dangerous_flat_tree_parent() };
            while let Some(parent_node) = maybe_parent_node {
                if let Some(svg_data) = parent_node.as_svg() &&
                    svg_data.source.is_some()
                {
                    layout_context
                        .image_resolver
                        .queue_svg_element_for_serialization(parent_node);
                }
                if !parent_node
                    .as_element()
                    .is_some_and(|e| unsafe { e.dangerous_style_element().is_svg_element() })
                {
                    break;
                }
                maybe_parent_node = unsafe { parent_node.dangerous_flat_tree_parent() };
            }
        }
        return layout_damage;
    }

    let mut damage_for_parent = layout_damage;
    let mut direct_child_is_purely_out_of_flow_abspos = dirty_root_is_purely_out_of_flow_abspos;
    let mut maybe_parent_node = unsafe { dirty_root.dangerous_flat_tree_parent() };
    while let Some(parent_node) = maybe_parent_node {
        let damage_set = ElementDamageSet {
            node: parent_node,
            from_parent: LayoutDamage::empty(),
            on_element: LayoutDamage::empty(),
            from_children: damage_for_parent,
            // Ancestors above the dirty root do not have damage, so will never subsume
            // any existing layout roots, but they may isolate upward flowing fragment
            // tree damage.
            incoming_layout_root_count: layout_roots.len(),
            all_damaged_children_are_out_of_flow_abspos: direct_child_is_purely_out_of_flow_abspos,
        };
        direct_child_is_purely_out_of_flow_abspos = false;

        damage_for_parent = damage_set.apply_damage(layout_context, layout_roots);
        maybe_parent_node = unsafe { parent_node.dangerous_flat_tree_parent() };
    }

    damage_for_parent
}

pub(crate) fn compute_damage_and_rebuild_box_tree_below_dirty_root<'dom>(
    layout_context: &LayoutContext,
    node: ServoLayoutNode<'dom>,
    damage_from_parent: LayoutDamage,
    layout_roots: &mut Vec<LayoutRoot<'dom>>,
) -> LayoutDamage {
    // Don't do any kind of damage propagation or box tree construction for non-Element
    // nodes, such as text and comments.
    let Some(element) = node.as_element() else {
        return damage_from_parent;
    };

    let (element_damage, is_display_none) = {
        let mut element_data = element.element_data_mut();
        (
            LayoutDamage::from(std::mem::take(&mut element_data.damage)),
            element_data.styles.is_display_none(),
        )
    };

    let has_dirty_descendants;
    #[expect(unsafe_code)]
    unsafe {
        let dangerous_style_element = element.dangerous_style_element();
        has_dirty_descendants = dangerous_style_element.has_dirty_descendants();
        dangerous_style_element.unset_dirty_descendants();
    };

    if is_display_none {
        node.unset_all_boxes();
        return element_damage | damage_from_parent;
    }

    let mut damage_set = ElementDamageSet {
        node,
        from_parent: damage_from_parent,
        on_element: element_damage,
        from_children: LayoutDamage::empty(),
        incoming_layout_root_count: layout_roots.len(),
        all_damaged_children_are_out_of_flow_abspos: false,
    };

    // Depending on the incoming damage, it can be isolated, meaning that some damage
    // doesn't get passed down to children.
    let damage_for_children = damage_set.isolate_incoming_damage();

    // Propagate damage to children and gather the resulting damage into `from_children`.
    damage_set.propagate_damage_to_children(
        layout_context,
        has_dirty_descendants,
        damage_for_children,
        layout_roots,
    );

    // Apply the calculated damage to this element (perhaps triggering box tree layout),
    // and propagate resulting damage to ancestors.
    damage_set.apply_damage(layout_context, layout_roots)
}

enum BoxDamageAction<'a> {
    RebuildAncestor,
    TryRebuild,
    InvalidateFragmentTreeBelowLayoutRoot,
    CollectLayoutRoot(LayoutRoot<'a>),
    InvalidateFragmentTreeAboveLayoutRoot,
    InvalidateScrollableOverflow,
    None,
}

impl BoxDamageAction<'_> {
    fn rebuilds_box(&self) -> bool {
        matches!(self, Self::RebuildAncestor | Self::TryRebuild)
    }
}

pub(crate) struct ElementDamageSet<'a> {
    node: ServoLayoutNode<'a>,
    pub from_parent: LayoutDamage,
    pub on_element: LayoutDamage,
    pub from_children: LayoutDamage,
    pub incoming_layout_root_count: usize,
    all_damaged_children_are_out_of_flow_abspos: bool,
}

impl<'a> ElementDamageSet<'a> {
    /// Given the damage on the element and damage from parents, determine which damage
    /// should be passed to children, returning that value.
    fn isolate_incoming_damage(&mut self) -> LayoutDamage {
        // Children only receive layout mode damage from their parents, except when an ancestor
        // needs to be completely rebuilt. In that case, descendants are rebuilt down to the
        // first independent formatting context, which should isolate that tree from further
        // box damage.
        let mut damage_for_children = (self.on_element | self.from_parent).only_layout_modes();
        let rebuild_children = self.on_element.contains(LayoutDamage::BoxDamage) ||
            (self.from_parent.contains(LayoutDamage::BoxDamage) &&
                !self.node.isolates_damage_for_damage_propagation());

        if rebuild_children {
            damage_for_children.insert(LayoutDamage::BoxDamage);
        } else if self.from_parent.contains(LayoutDamage::Relayout) &&
            !self.on_element.contains(LayoutDamage::Relayout) &&
            self.node.isolates_damage_for_damage_propagation()
        {
            // If not rebuilding the boxes for this node, but fragments need to be laid out
            // only because of an ancestor, fragment layout caches should still be valid when
            // crossing down into new independent formatting contexts.
            damage_for_children.remove(LayoutDamage::Relayout);
            self.from_parent.remove(LayoutDamage::Relayout);
        }

        damage_for_children
    }

    /// Given the damage the damage to children and whether or not this element had any
    /// dirty descendants, conditionally propagated damage to children and set the resulting
    /// damage from children on this [`ElementDamageSet`].
    fn propagate_damage_to_children(
        &mut self,
        layout_context: &LayoutContext<'_>,
        has_dirty_descendants: bool,
        damage_for_children: LayoutDamage,
        layout_roots: &mut Vec<LayoutRoot<'a>>,
    ) {
        // Propagate damage into children, but only if:
        //  1. There is a descendant that was dirty / possibly restyled.
        //  2. We detected that we need to rebuild child boxes.
        //  3. An ancestor will be laid out and children need to have their fragment caches cleared.
        //
        // In other situations, such as when layout will not run at all or when we are
        // guaranteed that children are undamaged, we can skip traversing children entirely.
        if has_dirty_descendants ||
            damage_for_children.contains(LayoutDamage::BoxDamage) ||
            damage_for_children.contains(LayoutDamage::Relayout)
        {
            let mut saw_layout_damaged_child = false;
            let mut all_out_of_flow_abspos = true;
            for child in self.node.flat_tree_children() {
                if child.is_element() {
                    let child_is_purely_out_of_flow_abspos =
                        child.has_no_box_or_is_out_of_flow_abspos_box() &&
                            child.is_display_none_or_abspos_generating_box();
                    let child_damage = compute_damage_and_rebuild_box_tree_below_dirty_root(
                        layout_context,
                        child,
                        damage_for_children,
                        layout_roots,
                    );
                    if child_damage.contains(LayoutDamage::Relayout) ||
                        child_damage.contains(LayoutDamage::DescendantHasBoxDamage) ||
                        child_damage.contains(LayoutDamage::RecomputeInlineContentSizes)
                    {
                        saw_layout_damaged_child = true;
                        if !child_is_purely_out_of_flow_abspos {
                            all_out_of_flow_abspos = false;
                        }
                    }
                    self.from_children |= child_damage;
                }
            }
            self.all_damaged_children_are_out_of_flow_abspos =
                saw_layout_damaged_child && all_out_of_flow_abspos;
        }
    }

    /// Given the damage from this element, the parent, and children, determine what action to
    /// take for this element's boxes and return the damage that should be propagated to parents.
    fn apply_damage(
        self,
        layout_context: &LayoutContext<'_>,
        layout_roots: &mut Vec<LayoutRoot<'a>>,
    ) -> LayoutDamage {
        let only_layout_mode_damage =
            (self.from_parent | self.on_element | self.from_children).only_layout_modes();

        let invalidate_for_rebuild = || {
            self.node.unset_all_boxes();
            LayoutDamage::DescendantHasBoxDamage | LayoutDamage::Relayout
        };

        // This removes any dirty layout roots from descendants.
        let discard_any_descendant_layout_roots = |layout_roots: &mut Vec<LayoutRoot>| {
            layout_roots.truncate(self.incoming_layout_root_count);
        };

        let action = self.box_damage_action();
        let will_rebuild_box = action.rebuilds_box();
        let damage_for_parent = match action {
            BoxDamageAction::TryRebuild => {
                discard_any_descendant_layout_roots(layout_roots);

                // If this element is already an isolated `LayoutRoot` (or a definite-size /
                // abspos-only-damaged in-flow independent formatting context) and only its
                // descendants have box damage, preserve its fragment across the in-place box
                // rebuild so we can re-lay out just this root instead of forcing a full relayout.
                let existing_layout_root = if self.on_element.is_empty() &&
                    !self.from_parent.contains(LayoutDamage::Relayout) &&
                    let Ok(layout_root) = LayoutRoot::try_from_node(
                        self.node,
                        true,
                        self.all_damaged_children_are_out_of_flow_abspos,
                    )
                {
                    self.node
                        .with_layout_box_base(|base| base.fragments().first().cloned())
                        .flatten()
                        .map(|saved_fragment| (layout_root, saved_fragment))
                } else {
                    None
                };

                if self
                    .node
                    .rebuild_box_tree_from_independent_formatting_context(layout_context)
                {
                    if let Some((layout_root, saved_fragment)) = existing_layout_root {
                        self.node.with_layout_box_base(|base| {
                            base.set_fragment(saved_fragment);
                            base.mark_fragments_as_descendants_changed();
                        });
                        layout_roots.push(layout_root);
                        LayoutDamage::RecalculateOverflow |
                            LayoutDamage::DescendantCollectedAsLayoutRoot
                    } else {
                        // In this case, we have rebuilt the box tree from this point and we do not
                        // have to propagate rebuild box tree damage up the tree any further.
                        let mut damage_for_parent = LayoutDamage::Relayout;
                        if !self.on_element.is_empty() {
                            if !self.node.is_absolutely_positioned() {
                                damage_for_parent.insert(LayoutDamage::RecomputeInlineContentSizes);
                            }
                        } else if !self.all_damaged_children_are_out_of_flow_abspos {
                            let inline_size_depends_on_content = self
                                .node
                                .with_layout_box_base(|base| {
                                    !base.base_fragment_info.is_anonymous() &&
                                        base.outer_inline_content_sizes_depend_on_content
                                            .load(Ordering::Relaxed)
                                })
                                .unwrap_or(true);
                            if inline_size_depends_on_content {
                                damage_for_parent.insert(LayoutDamage::RecomputeInlineContentSizes);
                            }
                        }
                        damage_for_parent
                    }
                } else {
                    // A descendant needs to be rebuilt, but couldn't be rebuilt here,
                    // because this node was an not a rebuild-compatible independent
                    // formatting context. In this case do the same thing as if we needed
                    // to rebuild an ancestor.
                    invalidate_for_rebuild()
                }
            },
            BoxDamageAction::RebuildAncestor => {
                // In this case an ancestor needs to be completely rebuilt.
                //
                // This means that this box is no longer valid and also needs to be rebuilt
                // (perhaps some of its descendants do not though). In this case, unset all existing
                // boxes for the node and ensure that the appropriate rebuild-type damage
                // propagates up the tree.
                discard_any_descendant_layout_roots(layout_roots);
                invalidate_for_rebuild()
            },
            BoxDamageAction::InvalidateFragmentTreeBelowLayoutRoot => {
                // In this case, this node's boxes are preserved! It's possible that we still need
                // to run fragment tree layout in this subtree due to an ancestor, this node, or a
                // descendant changing style. In that case, we ask the `LayoutBoxBase` to clear
                // any cached information that cannot be used.
                discard_any_descendant_layout_roots(layout_roots);

                let mut damage_for_parent =
                    (self.on_element | self.from_children) | self.from_parent.only_layout_modes();

                // This node also needed new fragment tree layout, so if any descendant
                // was collected as a layout root, it's now discarded. This means we
                // should also clear the damage (though harmless as Relayout takes
                // precedence) indicating that there was a collected layout root.
                damage_for_parent.remove(LayoutDamage::DescendantCollectedAsLayoutRoot);

                let mut inline_size_depends_on_content = false;
                self.node.with_layout_box_base_including_pseudos(|base| {
                    inline_size_depends_on_content |=
                        base.invalidate_caches_for_fragment_tree_layout(&self);
                });

                self.adjust_inline_content_size_damage(
                    &mut damage_for_parent,
                    inline_size_depends_on_content,
                );

                damage_for_parent
            },
            BoxDamageAction::CollectLayoutRoot(layout_root) => {
                // A layout root should only be collected if a parent node does not
                // produce damage requiring a fragment tree layout. This is essential
                // to ensure the invariant that layout roots are only collected when
                // they isolate damage from ancestors. If an ancestor has damage, a
                // layout root's final position depends on that ancestor's layout
                // and should never be a collected layout root.
                debug_assert!(!self.from_parent.contains(LayoutDamage::Relayout));

                // This removes any dirty layout roots from descendants and then adds this
                // node as a dirty layout root. As this node itself as a dirty layout
                // root, it subsumes all dirty descendant layout roots.
                discard_any_descendant_layout_roots(layout_roots);
                layout_roots.push(layout_root);

                self.node.with_layout_box_base_including_pseudos(|base| {
                    base.invalidate_caches(&self);
                    base.mark_fragments_as_descendants_changed();
                });
                LayoutDamage::RecalculateOverflow |
                    LayoutDamage::DescendantCollectedAsLayoutRoot |
                    LayoutDamage::RecomputeInlineContentSizes
            },
            BoxDamageAction::InvalidateFragmentTreeAboveLayoutRoot => {
                // Damage propagation works exactly the same at the point the layout root is collected
                // and above it. Layout caches are invalidated and damage is adjusted, maybe limited
                // inline content size recalculation.
                let mut damage_for_parent = LayoutDamage::RecalculateOverflow |
                    LayoutDamage::DescendantCollectedAsLayoutRoot;

                let mut inline_size_depends_on_content = false;
                self.node.with_layout_box_base_including_pseudos(|base| {
                    inline_size_depends_on_content |= base.invalidate_caches(&self);
                    base.mark_fragments_as_descendants_changed();
                });
                self.adjust_inline_content_size_damage(
                    &mut damage_for_parent,
                    inline_size_depends_on_content,
                );

                damage_for_parent
            },
            BoxDamageAction::InvalidateScrollableOverflow => {
                // In this case the node's fragments are preserved, but it or one of its descendants
                // had scrollable overflow damage, which means that scrollable overflow should be
                // cleared. This causes it to be recalculated the next time it's queried.
                self.node.with_layout_box_base_including_pseudos(|base| {
                    base.clear_scrollable_overflow_all_on_fragments();
                });
                only_layout_mode_damage
            },
            BoxDamageAction::None => only_layout_mode_damage,
        };

        // If this element's boxes are preserved and its style has changed, whether or not
        // we run fragment tree layout, we need to update any preserved layout data
        // structures' style references.
        if !self.on_element.is_empty() && !will_rebuild_box {
            self.node.repair_style(&layout_context.style_context);
        }

        // Inline `<svg>` elements serialize computed CSS properties (such as inherited `fill`,
        // `stroke`, and `color`) into their standalone SVG payload. If the `<svg>` or any of its
        // descendants were restyled after an earlier serialization, re-queue serialization so
        // dynamic style changes (e.g. class or theme changes) update the rendered SVG.
        if let Some(svg_data) = self.node.as_svg() &&
            svg_data.source.is_some() &&
            !(self.on_element | self.from_children).is_empty()
        {
            layout_context
                .image_resolver
                .queue_svg_element_for_serialization(self.node);
        }

        damage_for_parent
    }

    fn box_damage_action(&self) -> BoxDamageAction<'a> {
        // When a parent box is going to be reconstructed, that overrides everything else.
        if self
            .from_parent
            .contains(LayoutDamage::DescendantHasBoxDamage)
        {
            return BoxDamageAction::RebuildAncestor;
        }

        // When this element or one of its descendants needs to be reconstructed, try to
        // rebuild it here. If that fails, an ancestor box will be reconstructed instead.
        let element_and_children_damage = self.on_element | self.from_children;
        if element_and_children_damage.contains(LayoutDamage::DescendantHasBoxDamage) {
            return BoxDamageAction::TryRebuild;
        }

        if element_and_children_damage.contains(LayoutDamage::Relayout) &&
            !self.from_parent.contains(LayoutDamage::Relayout) &&
            let Ok(layout_root) = LayoutRoot::try_from_node(
                self.node,
                self.on_element.is_empty(),
                self.all_damaged_children_are_out_of_flow_abspos,
            )
        {
            return BoxDamageAction::CollectLayoutRoot(layout_root);
        }

        // If this element needs a new fragment layout, then invalidate fragment caches
        // clear the resulting fragments, and clear scrollable overflow.
        if (self.from_parent | element_and_children_damage).contains(LayoutDamage::Relayout) {
            return BoxDamageAction::InvalidateFragmentTreeBelowLayoutRoot;
        }

        // If one of this element's descendants was collected as a layout root, then
        // invalidate fragment caches and clear scrollable overflow.
        if self
            .from_children
            .contains(LayoutDamage::DescendantCollectedAsLayoutRoot)
        {
            return BoxDamageAction::InvalidateFragmentTreeAboveLayoutRoot;
        }

        // If the scrollable overflow of this element has changed, invalidate the
        // scrollable overflow.
        if element_and_children_damage.contains(LayoutDamage::RecalculateOverflow) {
            return BoxDamageAction::InvalidateScrollableOverflow;
        }

        BoxDamageAction::None
    }

    fn adjust_inline_content_size_damage(
        &self,
        damage_for_parent: &mut LayoutDamage,
        inline_size_depends_on_content: bool,
    ) {
        let children_need_inline_content_size_recalculation = self
            .from_children
            .contains(LayoutDamage::RecomputeInlineContentSizes) &&
            inline_size_depends_on_content;
        damage_for_parent.set(
            LayoutDamage::RecomputeInlineContentSizes,
            !self.on_element.is_empty() || children_need_inline_content_size_recalculation,
        );
    }
}
