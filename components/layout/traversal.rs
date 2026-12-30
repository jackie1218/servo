/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::sync::Arc;
use std::sync::atomic::Ordering;

use layout_api::{
    DangerousStyleElement, DangerousStyleNode, LayoutDamage, LayoutElement, LayoutNode,
};
use rustc_hash::FxHashMap;
use script::layout_dom::ServoLayoutNode;
use servo_arc::Arc as ServoArc;
use style::context::{SharedStyleContext, StyleContext};
use style::dom::{OpaqueNode, TElement, TNode};
use style::properties::ComputedValues;
use style::selector_parser::RestyleDamage;
use style::traversal::{DomTraversal, recalc_style_at};
use webrender_api as wr;
use webrender_api::units::LayoutTransform;

use crate::BoxTree;
use crate::context::LayoutContext;
use crate::display_list::{self, DynamicNodeBindings};
use crate::dom::{DOMLayoutData, NodeExt};
use crate::fragment_tree::FragmentFlags;
use crate::layout_root::LayoutRoot;
use crate::style_ext::ComputedValuesExt;

#[derive(Clone, Debug)]
pub(crate) struct PendingDynamicUpdate {
    pub node: OpaqueNode,
    pub transform: Option<LayoutTransform>,
    pub opacity: Option<f32>,
    pub background_color: Option<wr::ColorF>,
}

/// Tracks whether a style-only reflow can bypass `StackingContextTree::new` (Level 2:
/// in-place transform updates, e.g. `Design`/`Focus`) and/or `DisplayListBuilder::build`
/// (Level 1: pure WebRender `DynamicProperties` updates for `transform`, `opacity`, and
/// solid `background-color`, e.g. `Leaves`/`Multiply`).
pub(crate) struct DynamicPropertyTracker<'a> {
    pub bindings: Option<&'a FxHashMap<OpaqueNode, DynamicNodeBindings>>,
    pub can_use_dynamic_properties_only: bool,
    pub can_skip_stacking_context_rebuild: bool,
    needs_fcp: bool,
    pub updates: Vec<PendingDynamicUpdate>,
    pub newly_animated_opacity_nodes: Vec<OpaqueNode>,
    pub newly_animated_background_color_nodes: Vec<OpaqueNode>,
}

impl<'a> DynamicPropertyTracker<'a> {
    pub(crate) fn new(
        bindings: Option<&'a FxHashMap<OpaqueNode, DynamicNodeBindings>>,
        allow_dynamic_only: bool,
        needs_fcp: bool,
    ) -> Self {
        let has_bindings = bindings.is_some();
        Self {
            bindings,
            can_use_dynamic_properties_only: has_bindings && allow_dynamic_only,
            can_skip_stacking_context_rebuild: has_bindings,
            needs_fcp,
            updates: Vec::new(),
            newly_animated_opacity_nodes: Vec::new(),
            newly_animated_background_color_nodes: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn invalidate_all(&mut self) {
        self.can_use_dynamic_properties_only = false;
        self.can_skip_stacking_context_rebuild = false;
    }

    /// Returns `true` if `classify_repaired_element` needs to inspect this element's style
    /// diff. When Level 1 (`can_use_dynamic_properties_only`) is already disabled and no
    /// newly-animated opacity/background-color registration is in progress, `Repaint`-only
    /// descendants (such as `table`/`tbody`/`tr`/`td` inheriting `color` in MotionMark `Design`)
    /// cannot affect `can_skip_stacking_context_rebuild` or emit transform updates, so we avoid
    /// cloning `old_style`, querying pseudo boxes, and inspecting fragments on every descendant.
    #[inline]
    pub(crate) fn needs_classification(&self, on_element: LayoutDamage) -> bool {
        if self.bindings.is_none() {
            return false;
        }
        self.can_use_dynamic_properties_only ||
            !self.newly_animated_opacity_nodes.is_empty() ||
            !self.newly_animated_background_color_nodes.is_empty() ||
            (self.can_skip_stacking_context_rebuild &&
                on_element.intersects(
                    LayoutDamage::Relayout |
                        LayoutDamage::DescendantHasBoxDamage |
                        LayoutDamage::DescendantCollectedAsLayoutRoot |
                        LayoutDamage::RecalculateOverflow |
                        LayoutDamage::RebuildStackingContextTree,
                ))
    }

    #[expect(unsafe_code)]
    fn classify_repaired_element(
        &mut self,
        node: ServoLayoutNode<'_>,
        style_context: &SharedStyleContext<'_>,
        on_element: LayoutDamage,
        old_style: Option<ServoArc<ComputedValues>>,
        has_pseudo_boxes: bool,
    ) {
        let node_opaque = node.opaque();
        let new_style = node.style(style_context);

        let Some(old_style) = old_style else {
            self.can_use_dynamic_properties_only = false;
            if on_element.intersects(
                LayoutDamage::Relayout |
                    LayoutDamage::RecalculateOverflow |
                    LayoutDamage::RebuildStackingContextTree,
            ) {
                self.can_skip_stacking_context_rebuild = false;
            }
            return;
        };

        let old_effects = old_style.get_effects();
        let new_effects = new_style.get_effects();
        let opacity_changed =
            !std::ptr::eq(old_effects, new_effects) && old_effects.opacity != new_effects.opacity;
        if opacity_changed {
            self.newly_animated_opacity_nodes.push(node_opaque);
        }

        let old_bg = old_style.get_background();
        let new_bg = new_style.get_background();
        let bg_color_changed =
            !std::ptr::eq(old_bg, new_bg) && old_bg.background_color != new_bg.background_color;
        if bg_color_changed {
            self.newly_animated_background_color_nodes.push(node_opaque);
        }

        let needs_sc_or_overflow_check = on_element.intersects(
            LayoutDamage::Relayout |
                LayoutDamage::DescendantHasBoxDamage |
                LayoutDamage::DescendantCollectedAsLayoutRoot |
                LayoutDamage::RecalculateOverflow |
                LayoutDamage::RebuildStackingContextTree,
        );
        if !self.can_use_dynamic_properties_only &&
            (!self.can_skip_stacking_context_rebuild || !needs_sc_or_overflow_check)
        {
            return;
        }

        let Some(bindings) = self.bindings else {
            self.invalidate_all();
            return;
        };

        let is_root_or_svg = node.as_element().is_some_and(|element| {
            element.is_root() || unsafe { element.dangerous_style_element().is_svg_element() }
        });
        if has_pseudo_boxes ||
            is_root_or_svg ||
            on_element.intersects(
                LayoutDamage::Relayout |
                    LayoutDamage::DescendantHasBoxDamage |
                    LayoutDamage::DescendantCollectedAsLayoutRoot,
            )
        {
            self.invalidate_all();
            return;
        }

        let old_box = old_style.get_box();
        let new_box = new_style.get_box();
        let transform_changed = !std::ptr::eq(old_box, new_box) &&
            (old_box.transform != new_box.transform ||
                old_box.translate != new_box.translate ||
                old_box.rotate != new_box.rotate ||
                old_box.scale != new_box.scale ||
                old_box.transform_origin != new_box.transform_origin);

        // Extract the single BoxFragment (and compute the new transform matrix if needed).
        let fragment_info = node.with_fragments(|fragments| {
            if fragments.len() != 1 {
                return None;
            }
            let box_fragment = fragments[0].retrieve_box_fragment()?;
            let flags = box_fragment.base.flags;
            let new_transform = if transform_changed {
                box_fragment.calculate_transform_matrix(&box_fragment.border_rect())
            } else {
                None
            };
            Some((flags, new_transform))
        });

        let Some((flags, computed_new_transform)) = fragment_info else {
            self.can_use_dynamic_properties_only = false;
            if on_element.intersects(
                LayoutDamage::RecalculateOverflow | LayoutDamage::RebuildStackingContextTree,
            ) {
                self.can_skip_stacking_context_rebuild = false;
            }
            return;
        };

        if has_non_transform_overflow_or_sc_change(&old_style, &new_style, flags) {
            self.invalidate_all();
            return;
        }

        let binding = bindings.get(&node_opaque);
        let pending_transform = if transform_changed {
            if !old_style.has_effective_transform(flags) ||
                !new_style.has_effective_transform(flags)
            {
                self.invalidate_all();
                return;
            }
            let Some(entry) = binding else {
                self.invalidate_all();
                return;
            };
            if entry.ambiguous_transform {
                self.invalidate_all();
                return;
            }
            let Some(tf_binding) = entry.transform else {
                self.invalidate_all();
                return;
            };
            if tf_binding.has_scrollable_overflow_ancestor {
                self.invalidate_all();
                return;
            }
            let Some(new_transform) = computed_new_transform else {
                self.invalidate_all();
                return;
            };
            if !new_transform.is_invertible() ||
                (tf_binding.is_2d_scale_translation &&
                    !display_list::is_2d_scale_translation_transform(&new_transform))
            {
                self.invalidate_all();
                return;
            }
            Some(new_transform)
        } else {
            None
        };

        let mut pending_opacity = None;
        let mut pending_bg_color = None;

        if self.can_use_dynamic_properties_only {
            if has_non_dynamic_repaint_change(&old_style, &new_style) {
                self.can_use_dynamic_properties_only = false;
            } else {
                if opacity_changed {
                    if self.needs_fcp && old_effects.opacity <= 0.0 && new_effects.opacity > 0.0 {
                        // A subtree transitioning from `opacity: 0` to `> 0` before FCP could
                        // reveal the first contentful text/image.
                        self.can_use_dynamic_properties_only = false;
                    } else if let Some(entry) = binding &&
                        !entry.ambiguous_opacity &&
                        entry.opacity_key.is_some()
                    {
                        pending_opacity = Some(new_effects.opacity);
                    } else {
                        self.can_use_dynamic_properties_only = false;
                    }
                }
                if bg_color_changed {
                    if let Some(entry) = binding &&
                        !entry.ambiguous_background_color &&
                        entry.background_color_key.is_some()
                    {
                        let resolved = new_style.resolve_color(&new_bg.background_color);
                        pending_bg_color = Some(display_list::rgba(resolved));
                    } else {
                        self.can_use_dynamic_properties_only = false;
                    }
                }
            }
        }

        if pending_transform.is_some() || pending_opacity.is_some() || pending_bg_color.is_some() {
            self.updates.push(PendingDynamicUpdate {
                node: node_opaque,
                transform: pending_transform,
                opacity: pending_opacity,
                background_color: pending_bg_color,
            });
        }
    }
}

/// Returns `true` if any property affecting scrollable overflow or stacking context tree
/// structure changed between `old` and `new`, OTHER than in-place transform matrix changes
/// or opacity changes that preserve `establishes_stacking_context`.
fn has_non_transform_overflow_or_sc_change(
    old: &ComputedValues,
    new: &ComputedValues,
    flags: FragmentFlags,
) -> bool {
    let old_box = old.get_box();
    let new_box = new.get_box();
    if !std::ptr::eq(old_box, new_box) &&
        (old_box.perspective != new_box.perspective ||
            old_box.perspective_origin != new_box.perspective_origin ||
            old_box.transform_style != new_box.transform_style ||
            old_box.isolation != new_box.isolation)
    {
        return true;
    }

    let old_text = old.get_text();
    let new_text = new.get_text();
    if !std::ptr::eq(old_text, new_text) &&
        (old_text.text_decoration_line != new_text.text_decoration_line ||
            old_text.text_decoration_color != new_text.text_decoration_color ||
            old_text.text_decoration_style != new_text.text_decoration_style ||
            old_text.text_decoration_inset != new_text.text_decoration_inset ||
            old_text.text_decoration_thickness != new_text.text_decoration_thickness)
    {
        return true;
    }

    let old_inherited_text = old.get_inherited_text();
    let new_inherited_text = new.get_inherited_text();
    if !std::ptr::eq(old_inherited_text, new_inherited_text) &&
        (old_inherited_text.text_underline_offset != new_inherited_text.text_underline_offset ||
            old_inherited_text.text_underline_position !=
                new_inherited_text.text_underline_position ||
            (old_inherited_text.color != new_inherited_text.color &&
                (!old_text.text_decoration_line.is_empty() ||
                    !new_text.text_decoration_line.is_empty())))
    {
        return true;
    }

    let old_position = old.get_position();
    let new_position = new.get_position();
    if !std::ptr::eq(old_position, new_position) && old_position.z_index != new_position.z_index {
        return true;
    }

    let old_svg = old.get_svg();
    let new_svg = new.get_svg();
    if !std::ptr::eq(old_svg, new_svg) && old_svg.clip_path != new_svg.clip_path {
        return true;
    }

    let old_effects = old.get_effects();
    let new_effects = new.get_effects();
    if !std::ptr::eq(old_effects, new_effects) &&
        old_effects.mix_blend_mode != new_effects.mix_blend_mode
    {
        return true;
    }

    old.establishes_stacking_context(flags) != new.establishes_stacking_context(flags)
}

/// Returns `true` if any repaint-level CSS property changed between `old` and `new` OTHER than
/// `transform`/`translate`/`rotate`/`scale`/`transform-origin`, `opacity`, and `background-color`.
fn has_non_dynamic_repaint_change(old: &ComputedValues, new: &ComputedValues) -> bool {
    if has_paint_worklet(old) || has_paint_worklet(new) {
        return true;
    }

    let old_bg = old.get_background();
    let new_bg = new.get_background();
    if !std::ptr::eq(old_bg, new_bg) &&
        (old_bg.background_image != new_bg.background_image ||
            old_bg.background_position_x != new_bg.background_position_x ||
            old_bg.background_position_y != new_bg.background_position_y ||
            old_bg.background_repeat != new_bg.background_repeat ||
            old_bg.background_size != new_bg.background_size ||
            old_bg.background_attachment != new_bg.background_attachment ||
            old_bg.background_clip != new_bg.background_clip ||
            old_bg.background_origin != new_bg.background_origin ||
            old_bg.background_blend_mode != new_bg.background_blend_mode)
    {
        return true;
    }

    let old_border = old.get_border();
    let new_border = new.get_border();
    if !std::ptr::eq(old_border, new_border) &&
        (old_border.border_image_outset != new_border.border_image_outset ||
            old_border.border_image_repeat != new_border.border_image_repeat ||
            old_border.border_image_slice != new_border.border_image_slice ||
            old_border.border_image_source != new_border.border_image_source ||
            old_border.border_image_width != new_border.border_image_width)
    {
        return true;
    }

    let old_box = old.get_box();
    let new_box = new.get_box();
    if !std::ptr::eq(old_box, new_box) &&
        (old_box.isolation != new_box.isolation ||
            old_box.backface_visibility != new_box.backface_visibility)
    {
        return true;
    }

    let old_column = old.get_column();
    let new_column = new.get_column();
    if !std::ptr::eq(old_column, new_column) &&
        (old_column.column_rule_color != new_column.column_rule_color ||
            old_column.column_rule_style != new_column.column_rule_style ||
            old_column.column_rule_width != new_column.column_rule_width)
    {
        return true;
    }

    let old_effects = old.get_effects();
    let new_effects = new.get_effects();
    if !std::ptr::eq(old_effects, new_effects) &&
        (old_effects.filter != new_effects.filter ||
            old_effects.mix_blend_mode != new_effects.mix_blend_mode)
    {
        return true;
    }

    let old_inherited_text = old.get_inherited_text();
    let new_inherited_text = new.get_inherited_text();
    if !std::ptr::eq(old_inherited_text, new_inherited_text) &&
        (old_inherited_text.color != new_inherited_text.color ||
            old_inherited_text.text_shadow != new_inherited_text.text_shadow ||
            old_inherited_text._webkit_text_fill_color !=
                new_inherited_text._webkit_text_fill_color)
    {
        return true;
    }

    let old_inherited_ui = old.get_inherited_ui();
    let new_inherited_ui = new.get_inherited_ui();
    if !std::ptr::eq(old_inherited_ui, new_inherited_ui) &&
        (old_inherited_ui.caret_color != new_inherited_ui.caret_color ||
            old_inherited_ui.color_scheme != new_inherited_ui.color_scheme ||
            old_inherited_ui.cursor != new_inherited_ui.cursor ||
            old_inherited_ui.pointer_events != new_inherited_ui.pointer_events ||
            old_inherited_ui._moz_inert != new_inherited_ui._moz_inert ||
            old_inherited_ui.interactivity != new_inherited_ui.interactivity)
    {
        return true;
    }

    let old_outline = old.get_outline();
    let new_outline = new.get_outline();
    if !std::ptr::eq(old_outline, new_outline) &&
        (old_outline.outline_color != new_outline.outline_color ||
            old_outline.outline_offset != new_outline.outline_offset ||
            old_outline.outline_style != new_outline.outline_style ||
            old_outline.outline_width != new_outline.outline_width)
    {
        return true;
    }

    false
}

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
    dynamic_tracker: &mut DynamicPropertyTracker<'_>,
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
        dynamic_tracker,
    );

    // If there was no box tree at all at this point, a full box tree / fragment
    // tree layout is necessary and there is no point processing any other damage.
    if box_tree.is_none() {
        dynamic_tracker.invalidate_all();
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
        dynamic_tracker,
    );

    // We could not find a place in the middle of the tree to run box tree reconstruction,
    // so just rebuild the whole tree.
    if layout_damage.contains(LayoutDamage::DescendantHasBoxDamage) {
        dynamic_tracker.invalidate_all();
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
    dynamic_tracker: &mut DynamicPropertyTracker<'_>,
) -> LayoutDamage {
    // Cases where propagating damage up the tree is necessary:
    //
    // 1. Box tree layout of the dirty root is necessary, in which case we
    //    search for a place to re-run box tree layout and also invalidate
    //    all fragments and fragment caches to the root.
    // 2. Fragment tree layout needs to run again, in which case fragments
    //    and fragment caches need to be invalidated.
    // 3. Overflow is dirty and cannot be handled via in-place dynamic transform updates,
    //    in which case overflow needs to be cleared.
    //
    // In every other case, just return early (after ensuring any repaint-only
    // SVG descendant restyle still queues its enclosing `<svg>` for re-serialization).
    let needs_fragment_tree_rebuild = layout_damage.contains(LayoutDamage::Relayout);
    let needs_overflow_recalculation = layout_damage.contains(LayoutDamage::RecalculateOverflow) &&
        !dynamic_tracker.can_skip_stacking_context_rebuild;
    if !needs_fragment_tree_rebuild && !needs_overflow_recalculation {
        assert!(!layout_damage.contains(LayoutDamage::DescendantCollectedAsLayoutRoot));
        if !layout_damage.is_empty() &&
            dirty_root
                .as_element()
                .is_some_and(|e| unsafe { e.dangerous_style_element().is_svg_element() })
        {
            let dirty_root_is_svg_root = dirty_root.as_svg().is_some();
            let mut queued_serialized_ancestor_svg = false;
            let mut maybe_parent_node = unsafe { dirty_root.dangerous_flat_tree_parent() };
            while let Some(parent_node) = maybe_parent_node {
                if let Some(svg_data) = parent_node.as_svg() &&
                    svg_data.source.is_some()
                {
                    layout_context
                        .image_resolver
                        .queue_svg_element_for_serialization(parent_node);
                    queued_serialized_ancestor_svg = true;
                }
                if !parent_node
                    .as_element()
                    .is_some_and(|e| unsafe { e.dangerous_style_element().is_svg_element() })
                {
                    break;
                }
                maybe_parent_node = unsafe { parent_node.dangerous_flat_tree_parent() };
            }
            if !dirty_root_is_svg_root && queued_serialized_ancestor_svg {
                // Visual changes inside an already-serialized `<svg>` update its persistent
                // image in place without altering the outer HTML display list.
                return LayoutDamage::empty();
            }
            dynamic_tracker.invalidate_all();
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

        damage_for_parent = damage_set.apply_damage(layout_context, layout_roots, dynamic_tracker);
        maybe_parent_node = unsafe { parent_node.dangerous_flat_tree_parent() };
    }

    damage_for_parent
}

pub(crate) fn compute_damage_and_rebuild_box_tree_below_dirty_root<'dom>(
    layout_context: &LayoutContext,
    node: ServoLayoutNode<'dom>,
    damage_from_parent: LayoutDamage,
    layout_roots: &mut Vec<LayoutRoot<'dom>>,
    dynamic_tracker: &mut DynamicPropertyTracker<'_>,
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
        let combined = element_damage | damage_from_parent;
        if !combined.is_empty() {
            dynamic_tracker.invalidate_all();
        }
        node.unset_all_boxes();
        return combined;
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
        dynamic_tracker,
    );

    // Apply the calculated damage to this element (perhaps triggering box tree layout),
    // and propagate resulting damage to ancestors.
    damage_set.apply_damage(layout_context, layout_roots, dynamic_tracker)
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
    #[expect(unsafe_code)]
    fn isolate_incoming_damage(&mut self) -> LayoutDamage {
        // Inline `<svg>` elements are replaced leaves in Servo's box tree: their SVG
        // descendants never generate layout boxes, so never propagate `BoxDamage` or
        // `Relayout` down into potentially thousands of SVG children.
        if self
            .node
            .as_element()
            .is_some_and(|e| unsafe { e.dangerous_style_element().is_svg_element() })
        {
            return LayoutDamage::empty();
        }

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
    #[expect(unsafe_code)]
    fn propagate_damage_to_children(
        &mut self,
        layout_context: &LayoutContext<'_>,
        has_dirty_descendants: bool,
        damage_for_children: LayoutDamage,
        layout_roots: &mut Vec<LayoutRoot<'a>>,
        dynamic_tracker: &mut DynamicPropertyTracker<'_>,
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
            let is_svg_parent = self
                .node
                .as_element()
                .is_some_and(|e| unsafe { e.dangerous_style_element().is_svg_element() });
            let mut saw_layout_damaged_child = false;
            let mut all_out_of_flow_abspos = true;
            for child in self.node.flat_tree_children() {
                if let Some(child_element) = child.as_element() {
                    if is_svg_parent && damage_for_children.is_empty() {
                        let child_has_dirty_descendants = unsafe {
                            child_element
                                .dangerous_style_element()
                                .has_dirty_descendants()
                        };
                        let child_has_damage = child_element
                            .style_data()
                            .is_some_and(|data| !data.element_data.borrow().damage.is_empty());
                        if !child_has_dirty_descendants && !child_has_damage {
                            continue;
                        }
                    }
                    let child_is_purely_out_of_flow_abspos =
                        child.has_no_box_or_is_out_of_flow_abspos_box() &&
                            child.is_display_none_or_abspos_generating_box();
                    let child_damage = compute_damage_and_rebuild_box_tree_below_dirty_root(
                        layout_context,
                        child,
                        damage_for_children,
                        layout_roots,
                        dynamic_tracker,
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
        dynamic_tracker: &mut DynamicPropertyTracker<'_>,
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
                dynamic_tracker.invalidate_all();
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
                dynamic_tracker.invalidate_all();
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
                dynamic_tracker.invalidate_all();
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
                dynamic_tracker.invalidate_all();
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
                dynamic_tracker.invalidate_all();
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
                // had scrollable overflow damage. Defer clearing scrollable overflow when all
                // overflow damage so far is covered by in-place dynamic transform updates; if any
                // later node falls back, `LayoutThread::restyle_and_build_trees` clears the entire
                // fragment tree's scrollable overflow.
                if !dynamic_tracker.can_skip_stacking_context_rebuild {
                    self.node.with_layout_box_base_including_pseudos(|base| {
                        base.clear_scrollable_overflow_all_on_fragments();
                    });
                }
                only_layout_mode_damage
            },
            BoxDamageAction::None => only_layout_mode_damage,
        };

        // If this element's boxes are preserved and its style has changed, whether or not
        // we run fragment tree layout, we need to update any preserved layout data
        // structures' style references.
        if !self.on_element.is_empty() && !will_rebuild_box {
            if dynamic_tracker.needs_classification(self.on_element) {
                let old_style = self.node.with_layout_box_base(|base| base.style.clone());
                let has_pseudo_boxes = self.node.has_pseudo_boxes();
                self.node.repair_style(&layout_context.style_context);
                dynamic_tracker.classify_repaired_element(
                    self.node,
                    &layout_context.style_context,
                    self.on_element,
                    old_style,
                    has_pseudo_boxes,
                );
            } else {
                self.node.repair_style(&layout_context.style_context);
            }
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
            if self.on_element.is_empty() &&
                !self.from_children.contains(LayoutDamage::Relayout) &&
                !self.from_children.contains(LayoutDamage::DescendantHasBoxDamage) &&
                !self.from_children.contains(LayoutDamage::BoxDamage) &&
                !self.from_children.contains(LayoutDamage::RecalculateOverflow)
            {
                return LayoutDamage::empty();
            }
            dynamic_tracker.invalidate_all();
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
