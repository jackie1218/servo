/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::rc::Rc;
use std::sync::Arc;

use app_units::Au;
use layout_api::{LayoutElement, LayoutNode};
use script::layout_dom::ServoLayoutNode;
use style::Zero;
use style::computed_values::position::T as Position;
use style::logical_geometry::{LogicalAxis, WritingMode};
use style::properties::ComputedValues;
use style::properties::longhands::flex_direction::computed_value::T as FlexDirection;
use style::properties::longhands::flex_wrap::computed_value::T as FlexWrap;
use style::values::computed::LengthPercentage;
use style::values::generics::flex::GenericFlexBasis as FlexBasis;
use style::values::specified::align::AlignFlags;
use style::values::specified::box_::DisplayInside as StyloDisplayInside;

use crate::containing_block::{ContainingBlock, ContainingBlockSize};
use crate::context::LayoutContext;
use crate::dom::{LayoutBox, NodeExt};
use crate::flexbox::FlexLevelBox;
use crate::flow::BlockLevelBox;
use crate::flow::inline::InlineItem;
use crate::formatting_contexts::IndependentFormattingContext;
use crate::fragment_tree::{
    BaseFragmentInfo, BoxFragment, Fragment, FragmentChildren, FragmentFlags, FragmentStatus,
    FragmentTree, PhysicalBoxSides,
};
use crate::geom::{LengthPercentageOrAuto, LogicalVec2};
use crate::positioned::PositioningContext;
use crate::sizing::{LazySize, Size, SizeConstraint, Sizes};
use crate::style_ext::ComputedValuesExt;

#[derive(Clone, Copy)]
enum LayoutRootKind {
    AbsolutelyPositioned,
    InFlowBlockLevelIndependent { definite_block_size: bool },
    InFlowFlexItem { definite_block_size: bool },
}

/// An in-flow [`LayoutRoot`] fragment replacement to be spliced into [`FragmentTree`]
/// on the main layout thread after `try_layout` succeeds.
pub(crate) struct InFlowFragmentReplacement<'dom> {
    node: ServoLayoutNode<'dom>,
    old_fragment: Arc<BoxFragment>,
    new_fragment: Arc<BoxFragment>,
}

/// A data structure to track a layout root.
///
/// Layout roots are places in the fragment tree where fragment tree layout can start.
/// These are fragments that isolate fragment damage from their ancestors sufficiently
/// that their ancestors can be preserved from one fragment tree layout to the next.
/// This includes:
///
/// 1. Absolutely-or-fixed-positioned fragments with a [`Fragment::LayoutRoot`] wrapper
///    that do not have any escaping fixed position fragments.
/// 2. Conservatively validated in-flow independent formatting contexts
///    ([`BlockLevelBox::Independent`] or [`FlexLevelBox::FlexItem`]) whose own style did
///    not change and whose size, baselines, and hoisted positioned descendants cannot
///    affect ancestors.
///
/// During damage propagation, upward flowing fragment tree `Relayout` damage can be
/// converted into `DescendantCollectedAsLayoutRoot` damage. When an ancestor of a layout
/// root has fragment tree layout damage, `DescendantCollectedAsLayoutRoot` damage is
/// converted back into `Relayout` and propagated up to the next layout root or the root
/// of the DOM.
///
/// It's possible that upon laying out a layout root again, a new positioned element
/// has started to escape from the layout root or an auto-height abspos-only root changed
/// block size. In that case, a full fragment tree layout becomes necessary to rebuild the
/// fragment tree cleanly.
pub(crate) struct LayoutRoot<'dom> {
    node: ServoLayoutNode<'dom>,
    kind: LayoutRootKind,
}

impl<'dom> LayoutRoot<'dom> {
    pub(crate) fn try_from_node(
        node: ServoLayoutNode<'dom>,
        allow_in_flow: bool,
        only_abspos_children_damaged: bool,
    ) -> Result<Self, ()> {
        // First check the existing absolutely-positioned `Fragment::LayoutRoot` path.
        if node.is_absolutely_positioned() {
            // Only accept previously known layout roots without fragmentation as compatible layout roots.
            let is_layout_root = node
                .with_layout_box_base(|base| {
                    let fragments = base.fragments();
                    fragments.len() == 1 &&
                        matches!(fragments.first(), Some(Fragment::LayoutRoot(..)))
                })
                .unwrap_or(false);

            return if is_layout_root {
                Ok(Self {
                    node,
                    kind: LayoutRootKind::AbsolutelyPositioned,
                })
            } else {
                Err(())
            };
        }

        if !allow_in_flow {
            return Err(());
        }

        let Some(element) = node.as_element() else {
            return Err(());
        };
        if element.is_root() || element.is_body_element_of_html_element_root() {
            return Err(());
        }

        let Some(inner_layout_data) = node.inner_layout_data() else {
            return Err(());
        };
        let self_box = inner_layout_data.self_box.borrow();
        let Some(layout_box) = &*self_box else {
            return Err(());
        };

        let kind = match layout_box {
            LayoutBox::BlockLevel(block_level) => match &*block_level.borrow() {
                BlockLevelBox::Independent(ifc) => validate_in_flow_ifc_layout_root(
                    ifc,
                    false, /* is_flex_item */
                    only_abspos_children_damaged,
                )?,
                _ => return Err(()),
            },
            LayoutBox::FlexLevel(flex_level) => match &*flex_level.borrow() {
                FlexLevelBox::FlexItem(flex_item) => validate_in_flow_ifc_layout_root(
                    &flex_item.independent_formatting_context,
                    true, /* is_flex_item */
                    only_abspos_children_damaged,
                )?,
                _ => return Err(()),
            },
            _ => return Err(()),
        };

        Ok(Self { node, kind })
    }

    /// Try to run layout for this [`LayoutRoot`]. Returns `Ok(None)` for absolutely-positioned
    /// layout roots (updated in place), `Ok(Some(replacement))` for in-flow layout roots whose
    /// new fragment must be spliced into [`FragmentTree`], or `Err(())` to trigger a full
    /// [`FragmentTree`] relayout fallback.
    pub(crate) fn try_layout(
        &self,
        layout_context: &LayoutContext,
    ) -> Result<Option<InFlowFragmentReplacement<'dom>>, ()> {
        let layout_box_cell = {
            let Some(inner_layout_data) = self.node.inner_layout_data() else {
                return Err(());
            };
            inner_layout_data.self_box.clone()
        };

        match self.kind {
            LayoutRootKind::AbsolutelyPositioned => {
                let positioned_box = {
                    let layout_box = layout_box_cell.borrow();
                    let Some(layout_box) = &*layout_box else {
                        return Err(());
                    };
                    match layout_box {
                        LayoutBox::BlockLevel(block_level) => {
                            let block_level = block_level.borrow();
                            match &*block_level {
                                BlockLevelBox::OutOfFlowAbsolutelyPositionedBox(positioned_box) => {
                                    positioned_box.clone()
                                },
                                _ => return Err(()),
                            }
                        },
                        LayoutBox::InlineLevel(InlineItem::OutOfFlowAbsolutelyPositionedBox(
                            positioned_box,
                            _,
                        )) => positioned_box.clone(),
                        LayoutBox::FlexLevel(flex_level_box) => {
                            let flex_level_box = flex_level_box.borrow();
                            match &*flex_level_box {
                                FlexLevelBox::OutOfFlowAbsolutelyPositionedBox(positioned_box) => {
                                    positioned_box.clone()
                                },
                                _ => return Err(()),
                            }
                        },
                        _ => return Err(()),
                    }
                };

                let positioned_box = positioned_box.borrow();
                let formatting_context = &positioned_box.context;
                let fragments = formatting_context.base.fragments();
                let Some(Fragment::LayoutRoot(layout_root_fragment)) = fragments.first() else {
                    return Err(());
                };

                let layout_inputs = formatting_context.layout_root_layout_inputs.borrow();
                let Some(layout_inputs) = &*layout_inputs else {
                    return Err(());
                };

                // If an `Err` is returned here, that means that this layout root is no longer
                // a viable layout root and a full fragment tree layout is necessary.
                layout_inputs.layout(
                    layout_context,
                    formatting_context,
                    &layout_root_fragment.fragment,
                )?;
                Ok(None)
            },
            LayoutRootKind::InFlowBlockLevelIndependent {
                definite_block_size,
            } => {
                let block_level = {
                    let layout_box = layout_box_cell.borrow();
                    let Some(LayoutBox::BlockLevel(block_level)) = &*layout_box else {
                        return Err(());
                    };
                    block_level.clone()
                };
                let block_level = block_level.borrow();
                let BlockLevelBox::Independent(ifc) = &*block_level else {
                    return Err(());
                };
                let (old_fragment, new_fragment) = Self::try_layout_in_flow_formatting_context(
                    ifc,
                    layout_context,
                    definite_block_size,
                    false, /* is_flex_item */
                )?;
                Ok(Some(InFlowFragmentReplacement {
                    node: self.node,
                    old_fragment,
                    new_fragment,
                }))
            },
            LayoutRootKind::InFlowFlexItem {
                definite_block_size,
            } => {
                let flex_level = {
                    let layout_box = layout_box_cell.borrow();
                    let Some(LayoutBox::FlexLevel(flex_level)) = &*layout_box else {
                        return Err(());
                    };
                    flex_level.clone()
                };
                let flex_level = flex_level.borrow();
                let FlexLevelBox::FlexItem(flex_item) = &*flex_level else {
                    return Err(());
                };
                let (old_fragment, new_fragment) = Self::try_layout_in_flow_formatting_context(
                    &flex_item.independent_formatting_context,
                    layout_context,
                    definite_block_size,
                    true, /* is_flex_item */
                )?;
                Ok(Some(InFlowFragmentReplacement {
                    node: self.node,
                    old_fragment,
                    new_fragment,
                }))
            },
        }
    }

    fn try_layout_in_flow_formatting_context(
        ifc: &IndependentFormattingContext,
        layout_context: &LayoutContext,
        definite_block_size: bool,
        is_flex_item: bool,
    ) -> Result<(Arc<BoxFragment>, Arc<BoxFragment>), ()> {
        let old_box = {
            let fragments = ifc.base.fragments();
            if fragments.len() != 1 {
                return Err(());
            }
            match fragments.first() {
                Some(Fragment::Box(box_frag)) => box_frag.clone(),
                _ => return Err(()),
            }
        };

        let style = &ifc.base.style;
        let flags = old_box.base.flags;
        let writing_mode = style.writing_mode;
        let old_content_size =
            LogicalVec2::from_physical_size(&old_box.content_rect().size, writing_mode);

        let block_constraint = if definite_block_size {
            SizeConstraint::Definite(old_content_size.block)
        } else {
            SizeConstraint::default()
        };
        let containing_block_for_children = ContainingBlock {
            size: ContainingBlockSize::new(old_content_size.inline, block_constraint),
            style,
        };
        let fixed_block_sizes = Sizes::new(
            Size::Numeric(old_content_size.block),
            Size::Initial,
            Size::Initial,
        );
        let lazy_block_size = if definite_block_size {
            LazySize::new(
                &fixed_block_sizes,
                LogicalAxis::Block,
                Size::Initial,
                Au::zero,
                None,
                false,
                None,
            )
        } else {
            LazySize::intrinsic()
        };

        let mut positioning_context = PositioningContext::default();
        let layout = ifc.layout(
            layout_context,
            &mut positioning_context,
            &containing_block_for_children,
            &(&containing_block_for_children).into(),
            None,
            &lazy_block_size,
        );

        // Self-verification for auto-height abspos-only roots: if content block size changed
        // by even 1 Au, bail cleanly to full `FragmentTree` layout.
        if !definite_block_size && layout.content_block_size != old_content_size.block {
            return Err(());
        }

        let mut new_box = BoxFragment::new(
            BaseFragmentInfo {
                tag: old_box.base.tag,
                flags,
            },
            style.clone(),
            layout.fragments,
            old_box.content_rect().size,
            PhysicalBoxSides {
                padding: old_box.padding(),
                border: old_box.border(),
                margin: old_box.margin(),
            },
            layout.specific_layout_info,
        );
        if !is_flex_item {
            new_box =
                new_box.with_baselines(layout.baselines, writing_mode, ifc.is_block_container());
        }

        if style.establishes_containing_block_for_absolute_descendants(flags) {
            positioning_context.layout_collected_children(layout_context, &mut new_box);
        }
        if !positioning_context.is_empty() {
            return Err(());
        }

        new_box.base.set_rect(old_box.base.rect());
        new_box.set_cumulative_content_rect(&old_box.cumulative_parent_content_rect.get());
        new_box.background_mode = old_box.background_mode.clone();
        new_box.block_level_layout_info = old_box.block_level_layout_info.clone();

        Ok((old_box, Arc::new(new_box)))
    }

    /// Atomically splice a re-laid-out in-flow [`LayoutRoot`] fragment up its ancestor spine
    /// into [`FragmentTree`] (or the nearest enclosing [`Fragment::LayoutRoot`]).
    /// Returns `false` without mutating state if the spine cannot be spliced.
    pub(crate) fn splice_in_flow_fragment(
        replacement: InFlowFragmentReplacement<'_>,
        fragment_tree_slot: &mut Option<Rc<FragmentTree>>,
    ) -> bool {
        let parent_box = {
            let Some(inner_layout_data) = replacement.node.inner_layout_data() else {
                return false;
            };
            let self_box = inner_layout_data.self_box.borrow();
            let Some(layout_box) = &*self_box else {
                return false;
            };
            layout_box.parent()
        };

        let mut spine_updates: Vec<(LayoutBox, Arc<BoxFragment>)> = Vec::new();
        let mut old_child = replacement.old_fragment;
        let mut new_child = replacement.new_fragment.clone();
        let mut maybe_parent = parent_box;

        while let Some(parent) = maybe_parent {
            let next_parent = parent.parent();
            let is_block_container = parent.is_block_container();
            let parent_fragment = parent
                .with_base(|base| {
                    let fragments = base.fragments();
                    if fragments.len() == 1 {
                        fragments.first().cloned()
                    } else {
                        None
                    }
                })
                .flatten();

            match parent_fragment {
                Some(Fragment::LayoutRoot(layout_root_fragment)) => {
                    let replacement_parent = {
                        let old_parent = layout_root_fragment.inner_box_fragment();
                        let Some(child_idx) = old_parent.children.iter().position(|child| {
                            matches!(child, Fragment::Box(box_frag) if Arc::ptr_eq(box_frag, &old_child))
                        }) else {
                            return false;
                        };
                        shallow_clone_box_fragment_replacing_child(
                            &old_parent,
                            child_idx,
                            Fragment::Box(new_child),
                            is_block_container,
                        )
                    };
                    layout_root_fragment.fragment.borrow_mut().fragment =
                        Some(Fragment::Box(replacement_parent));
                    replacement.node.with_layout_box_base(|base| {
                        base.set_fragment(Fragment::Box(replacement.new_fragment));
                    });
                    for (ancestor_box, ancestor_fragment) in spine_updates {
                        ancestor_box.with_base(|base| {
                            base.set_fragment(Fragment::Box(ancestor_fragment));
                        });
                    }
                    return true;
                },
                Some(Fragment::Box(old_parent)) => {
                    let Some(child_idx) = old_parent.children.iter().position(|child| {
                        matches!(child, Fragment::Box(box_frag) if Arc::ptr_eq(box_frag, &old_child))
                    }) else {
                        return false;
                    };
                    let new_parent = shallow_clone_box_fragment_replacing_child(
                        &old_parent,
                        child_idx,
                        Fragment::Box(new_child),
                        is_block_container,
                    );
                    spine_updates.push((parent, new_parent.clone()));
                    old_child = old_parent;
                    new_child = new_parent;
                    maybe_parent = next_parent;
                },
                _ => return false,
            }
        }

        // Reached `FragmentTree::root_fragments`.
        let Some(fragment_tree_rc) = fragment_tree_slot.as_mut() else {
            return false;
        };
        let Some(root_idx) = fragment_tree_rc.root_fragments.iter().position(|child| {
            matches!(child, Fragment::Box(box_frag) if Arc::ptr_eq(box_frag, &old_child))
        }) else {
            return false;
        };

        if let Some(fragment_tree) = Rc::get_mut(fragment_tree_rc) {
            fragment_tree.root_fragments[root_idx] = Fragment::Box(new_child);
            fragment_tree.clear_scrollable_overflow();
        } else {
            let mut new_roots = fragment_tree_rc.root_fragments.clone();
            new_roots[root_idx] = Fragment::Box(new_child);
            *fragment_tree_rc = Rc::new(FragmentTree::new(
                new_roots,
                fragment_tree_rc.initial_containing_block,
                fragment_tree_rc.viewport_scroll_sensitivity,
            ));
        }

        replacement.node.with_layout_box_base(|base| {
            base.set_fragment(Fragment::Box(replacement.new_fragment));
        });
        for (ancestor_box, ancestor_fragment) in spine_updates {
            ancestor_box.with_base(|base| {
                base.set_fragment(Fragment::Box(ancestor_fragment));
            });
        }
        true
    }

    pub(crate) fn handle_failed_layout_root_layout(&self) {
        self.node
            .clear_fragments_and_dirty_fragment_caches_recursively();
    }

    pub(crate) fn node(&self) -> ServoLayoutNode<'dom> {
        self.node
    }
}

fn shallow_clone_box_fragment_replacing_child(
    old: &Arc<BoxFragment>,
    child_index: usize,
    replacement: Fragment,
    is_block_container: bool,
) -> Arc<BoxFragment> {
    let mut new_children = old.children.clone();
    new_children[child_index] = replacement;
    let style = old.style().clone();
    let writing_mode = style.writing_mode;
    let old_baselines = old.baselines();
    let preserve_block_container_baseline = is_block_container && old_baselines.last.is_some();
    let mut cloned = BoxFragment::new(
        BaseFragmentInfo {
            tag: old.base.tag,
            flags: old.base.flags,
        },
        style,
        FragmentChildren::default(),
        old.content_rect().size,
        PhysicalBoxSides {
            padding: old.padding(),
            border: old.border(),
            margin: old.margin(),
        },
        old.specific_layout_info().map(|info| (*info).clone()),
    )
    .with_baselines(old_baselines, writing_mode, preserve_block_container_baseline);
    cloned.children = new_children;
    cloned.base.set_rect(old.base.rect());
    cloned.base.set_status(FragmentStatus::OnlyDescendantsChanged);
    cloned.set_cumulative_content_rect(&old.cumulative_parent_content_rect.get());
    cloned.background_mode = old.background_mode.clone();
    cloned.block_level_layout_info = old.block_level_layout_info.clone();
    Arc::new(cloned)
}

fn is_non_intrinsic_size(size: &Size<LengthPercentage>) -> bool {
    matches!(size, Size::Initial | Size::Numeric(_))
}

fn size_has_percentage(size: &Size<LengthPercentage>) -> bool {
    matches!(size, Size::Numeric(lp) if lp.has_percentage())
}

fn is_explicit_non_percentage_numeric(size: &Size<LengthPercentage>) -> bool {
    matches!(size, Size::Numeric(lp) if !lp.has_percentage())
}

fn ancestor_chain_has_definite_block_size(layout_box: &LayoutBox, wm: WritingMode) -> bool {
    let mut current = layout_box.with_base(|base| {
        let style = &base.style;
        if style.writing_mode != wm {
            return None;
        }
        let box_size = style.box_size(wm).block;
        let min_size = style.min_box_size(wm).block;
        let max_size = style.max_box_size(wm).block;
        Some((box_size, min_size, max_size, base.parent_box()))
    });

    while let Some(Some((box_size, min_size, max_size, parent_box))) = current {
        if !is_non_intrinsic_size(&min_size) || !is_non_intrinsic_size(&max_size) {
            return false;
        }
        let Size::Numeric(lp) = box_size else {
            return false;
        };
        let needs_parent =
            lp.has_percentage() || size_has_percentage(&min_size) || size_has_percentage(&max_size);
        if !needs_parent {
            return true;
        }
        let Some(parent) = parent_box else {
            // Reached the initial containing block (viewport), whose block size is definite.
            return true;
        };
        current = parent.with_base(|base| {
            let style = &base.style;
            if style.writing_mode != wm {
                return None;
            }
            Some((
                style.box_size(wm).block,
                style.min_box_size(wm).block,
                style.max_box_size(wm).block,
                base.parent_box(),
            ))
        });
    }

    false
}

fn block_size_is_definite(
    box_block: &Size<LengthPercentage>,
    min_block: &Size<LengthPercentage>,
    max_block: &Size<LengthPercentage>,
    parent_box: &LayoutBox,
    wm: WritingMode,
) -> bool {
    if !is_non_intrinsic_size(min_block) || !is_non_intrinsic_size(max_block) {
        return false;
    }
    let Size::Numeric(lp) = box_block else {
        return false;
    };
    if !lp.has_percentage() && !size_has_percentage(min_block) && !size_has_percentage(max_block) {
        return true;
    }
    ancestor_chain_has_definite_block_size(parent_box, wm)
}

fn ancestors_depend_on_child_inline_size(start_parent: &LayoutBox, wm: WritingMode) -> bool {
    let mut maybe_box = start_parent.with_base(|base| (base.style.clone(), base.parent_box()));
    let mut current_is_block_or_flex = matches!(
        start_parent,
        LayoutBox::BlockLevel(_) | LayoutBox::FlexLevel(_)
    );
    let mut current_is_flex_item = matches!(start_parent, LayoutBox::FlexLevel(_));

    while let Some((style, next_parent)) = maybe_box {
        if !current_is_block_or_flex ||
            style.writing_mode != wm ||
            style.get_float().is_floating() ||
            style.get_box().position.is_absolutely_positioned()
        {
            return true;
        }
        if matches!(
            style.get_box().display.inside(),
            StyloDisplayInside::Table | StyloDisplayInside::Grid
        ) {
            return true;
        }
        let inline_size = style.box_size(wm).inline;
        let min_inline = style.min_box_size(wm).inline;
        let max_inline = style.max_box_size(wm).inline;
        if !is_non_intrinsic_size(&inline_size) ||
            !is_non_intrinsic_size(&min_inline) ||
            !is_non_intrinsic_size(&max_inline)
        {
            return true;
        }
        if current_is_flex_item {
            let basis_is_definite = match &style.get_position().flex_basis {
                FlexBasis::Content => false,
                FlexBasis::Size(size) => match Size::<LengthPercentage>::from(size) {
                    Size::Initial => matches!(inline_size, Size::Numeric(_)),
                    Size::Numeric(_) => true,
                    _ => false,
                },
            };
            if !basis_is_definite {
                return true;
            }
        }
        if is_explicit_non_percentage_numeric(&inline_size) &&
            !size_has_percentage(&min_inline) &&
            !size_has_percentage(&max_inline)
        {
            return false;
        }
        let Some(parent) = next_parent else {
            // Reached the initial containing block (viewport), whose inline size is definite.
            return false;
        };
        current_is_block_or_flex =
            matches!(parent, LayoutBox::BlockLevel(_) | LayoutBox::FlexLevel(_));
        current_is_flex_item = matches!(parent, LayoutBox::FlexLevel(_));
        maybe_box = parent.with_base(|base| (base.style.clone(), base.parent_box()));
    }

    true
}

fn flex_item_stretches_to_definite_cross_size(
    item_style: &ComputedValues,
    parent_style: &ComputedValues,
    parent_box: &LayoutBox,
    wm: WritingMode,
) -> bool {
    let parent_pos = parent_style.get_position();
    if !matches!(
        parent_style.slow_clone_flex_direction(),
        FlexDirection::Row | FlexDirection::RowReverse
    ) || parent_pos.flex_wrap != FlexWrap::NOWRAP
    {
        return false;
    }
    let item_margin = item_style.margin(wm);
    if matches!(item_margin.block_start, LengthPercentageOrAuto::Auto) ||
        matches!(item_margin.block_end, LengthPercentageOrAuto::Auto)
    {
        return false;
    }
    let align_items = match parent_style.get_align_items().0 {
        AlignFlags::AUTO | AlignFlags::NORMAL => AlignFlags::STRETCH,
        value => value,
    };
    let effective_align = match item_style.get_align_self().0 {
        AlignFlags::AUTO => align_items,
        AlignFlags::NORMAL => AlignFlags::STRETCH,
        value => value,
    };
    if effective_align.value() != AlignFlags::STRETCH {
        return false;
    }
    ancestor_chain_has_definite_block_size(parent_box, wm)
}

fn validate_in_flow_ancestor_spine(
    mut cur_box: LayoutBox,
    mut cur_frag: Arc<BoxFragment>,
) -> bool {
    loop {
        let is_valid_ancestor_kind =
            matches!(cur_box, LayoutBox::BlockLevel(_) | LayoutBox::FlexLevel(_));
        if !is_valid_ancestor_kind {
            return false;
        }
        let is_flex_item = matches!(cur_box, LayoutBox::FlexLevel(_));
        let Some((style, fragment, next_parent)) = cur_box.with_base(|base| {
            let fragments = base.fragments();
            let frag = if fragments.len() == 1 {
                fragments.first().cloned()
            } else {
                None
            };
            (base.style.clone(), frag, base.parent_box())
        }) else {
            return false;
        };

        if matches!(style.get_box().display.inside(), StyloDisplayInside::Flex) &&
            matches!(
                style.get_align_items().0.value(),
                AlignFlags::BASELINE | AlignFlags::LAST_BASELINE
            )
        {
            return false;
        }
        if is_flex_item &&
            matches!(
                style.get_align_self().0.value(),
                AlignFlags::BASELINE | AlignFlags::LAST_BASELINE
            )
        {
            return false;
        }

        match fragment {
            Some(Fragment::LayoutRoot(layout_root)) => {
                return layout_root.inner_box_fragment().children.iter().any(|child| {
                    matches!(child, Fragment::Box(box_frag) if Arc::ptr_eq(box_frag, &cur_frag))
                });
            },
            Some(Fragment::Box(anc_frag)) => {
                if !anc_frag.children.iter().any(|child| {
                    matches!(child, Fragment::Box(box_frag) if Arc::ptr_eq(box_frag, &cur_frag))
                }) {
                    return false;
                }
                match next_parent {
                    Some(parent) => {
                        cur_frag = anc_frag;
                        cur_box = parent;
                    },
                    None => return true,
                }
            },
            _ => return false,
        }
    }
}

fn fragment_subtree_has_escaping_placeholder(
    fragment: &Fragment,
    catches_absolute: bool,
    catches_all: bool,
) -> bool {
    if catches_all {
        return false;
    }
    match fragment {
        Fragment::AbsoluteOrFixedPositionedPlaceholder(shared) => {
            if !catches_absolute {
                return true;
            }
            let shared = shared.borrow();
            match shared
                .fragment
                .as_ref()
                .and_then(Fragment::retrieve_box_fragment)
            {
                Some(box_frag) => box_frag.style().get_box().position == Position::Fixed,
                None => true,
            }
        },
        Fragment::LayoutRoot(layout_root) => fragment_subtree_has_escaping_placeholder(
            &layout_root.inner(),
            catches_absolute,
            catches_all,
        ),
        Fragment::Box(box_frag) | Fragment::Float(box_frag) => {
            let style = box_frag.style();
            let flags = box_frag.base.flags;
            let child_catches_all =
                catches_all || style.establishes_containing_block_for_all_descendants(flags);
            if child_catches_all {
                return false;
            }
            let child_catches_abs = catches_absolute ||
                style.establishes_containing_block_for_absolute_descendants(flags);
            box_frag.children.iter().any(|child| {
                fragment_subtree_has_escaping_placeholder(
                    child,
                    child_catches_abs,
                    child_catches_all,
                )
            })
        },
        Fragment::Positioning(pos_frag) => pos_frag.children.iter().any(|child| {
            fragment_subtree_has_escaping_placeholder(child, catches_absolute, catches_all)
        }),
        Fragment::Text(..) | Fragment::Image(..) | Fragment::IFrame(..) => false,
    }
}

fn validate_in_flow_ifc_layout_root(
    ifc: &IndependentFormattingContext,
    is_flex_item: bool,
    only_abspos_children_damaged: bool,
) -> Result<LayoutRootKind, ()> {
    if ifc.is_replaced() || ifc.is_table() || ifc.is_grid() {
        return Err(());
    }

    let old_box = {
        let fragments = ifc.base.fragments();
        if fragments.len() != 1 {
            return Err(());
        }
        match fragments.first() {
            Some(Fragment::Box(box_frag)) => box_frag.clone(),
            _ => return Err(()),
        }
    };

    let flags = old_box.base.flags;
    if flags.contains(FragmentFlags::IS_COLLAPSED) {
        return Err(());
    }

    let style = &ifc.base.style;
    if style.in_top_layer() ||
        style.get_box().position.is_absolutely_positioned() ||
        style.get_float().is_floating()
    {
        return Err(());
    }

    if style
        .preferred_aspect_ratio_for_non_replaced(&LogicalVec2::zero(), style.writing_mode)
        .is_some()
    {
        return Err(());
    }

    let Some(parent_box) = ifc.base.parent_box() else {
        return Err(());
    };
    let Some(parent_style) = parent_box.with_base(|base| base.style.clone()) else {
        return Err(());
    };

    let wm = style.writing_mode;
    if parent_style.writing_mode != wm {
        return Err(());
    }

    if is_flex_item &&
        matches!(
            style.get_align_self().0.value(),
            AlignFlags::BASELINE | AlignFlags::LAST_BASELINE
        )
    {
        return Err(());
    }

    let box_size = style.box_size(wm);
    let min_size = style.min_box_size(wm);
    let max_size = style.max_box_size(wm);

    if !is_non_intrinsic_size(&max_size.inline) || !is_non_intrinsic_size(&max_size.block) {
        return Err(());
    }

    let definite_block_size = if !is_flex_item {
        if !is_non_intrinsic_size(&min_size.inline) || !is_non_intrinsic_size(&min_size.block) {
            return Err(());
        }
        let has_definite_block = block_size_is_definite(
            &box_size.block,
            &min_size.block,
            &max_size.block,
            &parent_box,
            wm,
        );
        if has_definite_block {
            if !is_non_intrinsic_size(&box_size.inline) {
                return Err(());
            }
            let explicit_inline = is_explicit_non_percentage_numeric(&box_size.inline) &&
                !size_has_percentage(&min_size.inline) &&
                !size_has_percentage(&max_size.inline);
            if !explicit_inline && ancestors_depend_on_child_inline_size(&parent_box, wm) {
                return Err(());
            }
            true
        } else if only_abspos_children_damaged &&
            style.establishes_containing_block_for_absolute_descendants(flags) &&
            matches!(box_size.block, Size::Initial) &&
            matches!(min_size.block, Size::Initial) &&
            matches!(max_size.block, Size::Initial)
        {
            false
        } else {
            return Err(());
        }
    } else {
        let flex_direction = parent_style.slow_clone_flex_direction();
        let is_row = matches!(flex_direction, FlexDirection::Row | FlexDirection::RowReverse);
        let is_single_line = parent_style.get_position().flex_wrap == FlexWrap::NOWRAP;
        let has_definite_block = block_size_is_definite(
            &box_size.block,
            &min_size.block,
            &max_size.block,
            &parent_box,
            wm,
        ) || (is_row &&
            is_single_line &&
            matches!(box_size.block, Size::Initial) &&
            is_non_intrinsic_size(&min_size.block) &&
            !size_has_percentage(&min_size.block) &&
            !size_has_percentage(&max_size.block) &&
            flex_item_stretches_to_definite_cross_size(style, &parent_style, &parent_box, wm));

        if has_definite_block {
            let (main_box_size, main_min_size, cross_min_size) = if is_row {
                (&box_size.inline, &min_size.inline, &min_size.block)
            } else {
                (&box_size.block, &min_size.block, &min_size.inline)
            };
            if !is_non_intrinsic_size(cross_min_size) {
                return Err(());
            }
            // In CSS Flexbox, `min-size: auto` on the main axis uses min-content unless the
            // item establishes a scroll container.
            let main_min_independent = matches!(main_min_size, Size::Numeric(_)) ||
                (matches!(main_min_size, Size::Initial) &&
                    style.establishes_scroll_container(flags));
            if !main_min_independent {
                return Err(());
            }
            // `flex-basis` must resolve extrinsically without consulting children's content.
            let flex_basis_resolved = match &style.get_position().flex_basis {
                FlexBasis::Content => return Err(()),
                FlexBasis::Size(size) => match Size::<LengthPercentage>::from(size) {
                    Size::Initial => main_box_size.clone(),
                    other => other,
                },
            };
            let Size::Numeric(basis_lp) = flex_basis_resolved else {
                return Err(());
            };
            if basis_lp.has_percentage() {
                if is_row {
                    if ancestors_depend_on_child_inline_size(&parent_box, wm) {
                        return Err(());
                    }
                } else if !ancestor_chain_has_definite_block_size(&parent_box, wm) {
                    return Err(());
                }
            }
            if !is_row {
                if !is_non_intrinsic_size(&box_size.inline) {
                    return Err(());
                }
                let explicit_inline = is_explicit_non_percentage_numeric(&box_size.inline) &&
                    !size_has_percentage(&min_size.inline) &&
                    !size_has_percentage(&max_size.inline);
                if !explicit_inline && ancestors_depend_on_child_inline_size(&parent_box, wm) {
                    return Err(());
                }
            } else if ancestors_depend_on_child_inline_size(&parent_box, wm) {
                return Err(());
            }
            true
        } else if only_abspos_children_damaged &&
            style.establishes_containing_block_for_absolute_descendants(flags) &&
            matches!(box_size.block, Size::Initial) &&
            matches!(min_size.block, Size::Initial) &&
            matches!(max_size.block, Size::Initial)
        {
            false
        } else {
            return Err(());
        }
    };

    // Ensure no out-of-flow positioned descendants previously escaped above this node.
    let catches_all = style.establishes_containing_block_for_all_descendants(flags);
    let catches_abs = style.establishes_containing_block_for_absolute_descendants(flags);
    if !catches_all &&
        old_box.children.iter().any(|child| {
            fragment_subtree_has_escaping_placeholder(child, catches_abs, catches_all)
        })
    {
        return Err(());
    }

    if !validate_in_flow_ancestor_spine(parent_box, old_box) {
        return Err(());
    }

    Ok(if is_flex_item {
        LayoutRootKind::InFlowFlexItem {
            definite_block_size,
        }
    } else {
        LayoutRootKind::InFlowBlockLevelIndependent {
            definite_block_size,
        }
    })
}
