/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use embedder_traits::{SCROLLBAR_HIT_HORIZONTAL, SCROLLBAR_HIT_VERTICAL, TouchAction};
use paint_api::display_list::{
    ScrollType, ScrollbarAxis, ScrollbarPaintInfo, SpatialTreeNodeInfo,
};
use servo_base::id::ScrollTreeNodeId;
use servo_config::pref;
use style::computed_values::direction::T as Direction;
use style::properties::ComputedValues;
use style::properties::longhands::visibility::computed_value::T as Visibility;
use style::queries::values::PrefersColorScheme;
use style::values::computed::{ScrollbarColor, ScrollbarWidth};
use webrender_api::units::{LayoutPoint, LayoutRect, LayoutTransform, LayoutVector3D};
use webrender_api::{
    self as wr, BorderRadius, ClipChainId, ClipMode, ColorF, CommonItemProperties,
    ComplexClipRegion, ExternalScrollId, PrimitiveFlags, PropertyBinding, PropertyBindingKey,
    ReferenceFrameKind, SpatialId, TransformStyle,
};

use crate::display_list::{DisplayListBuilder, TraversalState, rgba};
use crate::fragment_tree::BoxFragment;

/// Flush-to-edge interactive hit-test strip thickness (CSS px, Fitts's Law).
const HIT_STRIP_THICKNESS: f32 = 14.0;
/// Visual hover track thickness (CSS px).
const TRACK_VISUAL_THICKNESS: f32 = 12.0;
/// Expanded (hover/drag) thumb thickness for `scrollbar-width: auto` (CSS px).
const THUMB_WIDTH_AUTO: f32 = 8.0;
/// Expanded (hover/drag) thumb thickness for `scrollbar-width: thin` (CSS px).
const THUMB_WIDTH_THIN: f32 = 6.0;
/// Gap between the outer edge of the scrollport and the outer edge of the thumb pill (CSS px).
const THUMB_EDGE_INSET: f32 = 2.0;
/// End-cap inset along the scrollbar track axis (CSS px).
const THUMB_END_INSET: f32 = 2.0;
/// Reserved corner square size when both vertical and horizontal scrollbars are visible (CSS px).
const CORNER_SIZE: f32 = 12.0;
/// Minimum scrollport length along the scroll axis to show a scrollbar (CSS px).
const MIN_SCROLLPORT_AXIS_LEN: f32 = 28.0;
/// Minimum cross-axis scrollport size to avoid overlapping tiny containers (CSS px).
const MIN_SCROLLPORT_CROSS_LEN: f32 = 12.0;
/// Minimum scrollable extent to show a scrollbar (CSS px).
const MIN_SCROLLABLE_EXTENT: f32 = 0.5;
/// Minimum usable track length required to paint a thumb (CSS px).
const MIN_USABLE_TRACK_LEN: f32 = 12.0;
/// Resting cross-axis scale factor (`8px * 0.625 = 5px`, expands to `1.0` = `8px` on hover/drag).
const RESTING_CROSS_SCALE: f32 = 0.625;

/// Allocate a collision-free WebRender `PropertyBindingKey` ID for a scrollbar part.
///
/// Bit layout (64 bits, zero overlap):
/// - bit 63: `1` (separates from pinch-zoom `0..N` and caret `u64::from(pipeline_id)`)
/// - bits 31..62 (32 bits): `(pipeline_id.0 & 0xFFFF) << 16 | (pipeline_id.1 & 0xFFFF)`
/// - bits 3..30 (28 bits): `scroll_node_index & 0x0FFF_FFFF`
/// - bit 2 (1 bit): axis (`0` = Vertical, `1` = Horizontal)
/// - bits 0..1 (2 bits): part (`0` = transform, `1` = thumb fill, `2` = track fill, `3` = thumb border)
fn scrollbar_property_key_id(
    pipeline_id: wr::PipelineId,
    scroll_node_index: usize,
    axis: ScrollbarAxis,
    part: u8,
) -> u64 {
    let pipe_bits =
        (((pipeline_id.0 as u64) & 0xFFFF) << 16) | ((pipeline_id.1 as u64) & 0xFFFF);
    let node_bits = (scroll_node_index as u64) & 0x0FFF_FFFF;
    let axis_bit = match axis {
        ScrollbarAxis::Vertical => 0u64,
        ScrollbarAxis::Horizontal => 1u64,
    };
    let part_bits = (part as u64) & 0x3;
    (1u64 << 63) | (pipe_bits << 31) | (node_bits << 3) | (axis_bit << 2) | part_bits
}

fn resolve_scrollbar_colors(style: &ComputedValues) -> Option<(ColorF, ColorF)> {
    match &style.get_inherited_ui().scrollbar_color {
        ScrollbarColor::Auto => None,
        ScrollbarColor::Colors { thumb, track } => {
            let thumb = rgba(style.resolve_color(thumb));
            let track = rgba(style.resolve_color(track));
            Some((thumb, track))
        },
    }
}

fn initial_resting_colors(
    custom_colors: Option<(ColorF, ColorF)>,
    is_dark_scheme: bool,
) -> (ColorF, ColorF, ColorF) {
    if let Some((thumb, track)) = custom_colors {
        // For author `scrollbar-color`, render the exact thumb color on the full outer pill
        // (`thumb_border_color_key`) and leave the inner pill transparent.
        return (ColorF::TRANSPARENT, thumb, track);
    }
    if is_dark_scheme {
        (
            ColorF::new(0.84, 0.84, 0.84, 0.52),
            ColorF::new(0.0, 0.0, 0.0, 0.36),
            ColorF::TRANSPARENT,
        )
    } else {
        (
            ColorF::new(0.24, 0.24, 0.24, 0.56),
            ColorF::new(1.0, 1.0, 1.0, 0.34),
            ColorF::TRANSPARENT,
        )
    }
}

impl DisplayListBuilder<'_> {
    /// Emit overlay scrollbars for the root viewport (top-level page or `<iframe>` viewport).
    pub(crate) fn build_root_scrollbars(&mut self) {
        if !pref!(shell_scrollbars_enabled) {
            return;
        }

        let root_scroll_node_id = self.paint_info.root_scroll_node_id;
        let parent_scroll_node_id = self.paint_info.root_reference_frame_id;
        let parent_spatial_id = SpatialId::root_reference_frame(self.pipeline_id());

        let mut scrollbar_width = ScrollbarWidth::Auto;
        let mut custom_colors = None;
        let mut is_rtl = false;

        if let Some(root_fragment) = self.fragment_tree.root_box_fragment() {
            let root_style = root_fragment.style();
            scrollbar_width = root_style.get_ui().scrollbar_width;
            custom_colors = resolve_scrollbar_colors(&root_style);
            is_rtl = root_style.get_inherited_box().direction == Direction::Rtl;
        }

        if let Some(body_fragment) = self.fragment_tree.body_fragment() {
            let body_style = body_fragment.style();
            if scrollbar_width == ScrollbarWidth::Auto {
                scrollbar_width = body_style.get_ui().scrollbar_width;
            }
            if custom_colors.is_none() {
                custom_colors = resolve_scrollbar_colors(&body_style);
            }
        }

        if scrollbar_width == ScrollbarWidth::None {
            return;
        }

        self.emit_scrollbars_for_node(
            root_scroll_node_id,
            parent_scroll_node_id,
            parent_spatial_id,
            ClipChainId::INVALID,
            true,
            scrollbar_width,
            custom_colors,
            is_rtl,
        );
    }

    /// Emit overlay scrollbars for an inner scrollable container (`overflow: auto` / `scroll`,
    /// `<textarea>`, `<dialog>`, etc.).
    pub(crate) fn build_box_scrollbars(
        &mut self,
        state: &TraversalState,
        box_fragment: &BoxFragment,
    ) {
        if !pref!(shell_scrollbars_enabled) {
            return;
        }

        let Some(scroll_node_id) = box_fragment.generated_scroll_tree_node_id() else {
            return;
        };
        if scroll_node_id == self.paint_info.root_scroll_node_id {
            return;
        }

        let node = self.paint_info.scroll_tree.get_node(scroll_node_id);
        // `generated_scroll_tree_node_id` is also set for `position: sticky` nodes;
        // only real scroll nodes emit scrollbars.
        let SpatialTreeNodeInfo::Scroll(scroll_info) = &node.info else {
            return;
        };
        if scroll_info.external_id == ExternalScrollId(0, self.pipeline_id()) {
            return;
        }
        let Some(parent_scroll_node_id) = node.parent else {
            return;
        };

        let (scrollbar_width, custom_colors, is_rtl) = {
            let style = box_fragment.style();
            if style.get_inherited_box().visibility != Visibility::Visible {
                return;
            }
            let scrollbar_width = style.get_ui().scrollbar_width;
            if scrollbar_width == ScrollbarWidth::None {
                return;
            }
            let custom_colors = resolve_scrollbar_colors(&style);
            let is_rtl = style.get_inherited_box().direction == Direction::Rtl;
            (scrollbar_width, custom_colors, is_rtl)
        };

        let parent_spatial_id = self.spatial_id(parent_scroll_node_id);
        let clip_chain_id =
            self.clip_chain_id(box_fragment.generated_clip_id().unwrap_or(state.clip_id));

        self.emit_scrollbars_for_node(
            scroll_node_id,
            parent_scroll_node_id,
            parent_spatial_id,
            clip_chain_id,
            false,
            scrollbar_width,
            custom_colors,
            is_rtl,
        );
    }

    #[expect(clippy::too_many_arguments)]
    fn emit_scrollbars_for_node(
        &mut self,
        scroll_node_id: ScrollTreeNodeId,
        parent_scroll_node_id: ScrollTreeNodeId,
        parent_spatial_id: SpatialId,
        clip_chain_id: ClipChainId,
        is_root: bool,
        scrollbar_width: ScrollbarWidth,
        custom_colors: Option<(ColorF, ColorF)>,
        is_rtl: bool,
    ) {
        let SpatialTreeNodeInfo::Scroll(scroll_info) =
            &self.paint_info.scroll_tree.get_node(scroll_node_id).info
        else {
            return;
        };

        let external_scroll_id = scroll_info.external_id;
        let clip_rect = scroll_info.clip_rect;
        let sensitivity = scroll_info.scroll_sensitivity;
        let offset = scroll_info.offset;
        let (min_range, max_range) = scroll_info.scroll_range();

        let extent_y = max_range.y - min_range.y;
        let extent_x = max_range.x - min_range.x;

        let show_vertical = sensitivity.y.contains(ScrollType::InputEvents) &&
            extent_y > MIN_SCROLLABLE_EXTENT &&
            clip_rect.height() >= MIN_SCROLLPORT_AXIS_LEN &&
            clip_rect.width() >= MIN_SCROLLPORT_CROSS_LEN;
        let show_horizontal = sensitivity.x.contains(ScrollType::InputEvents) &&
            extent_x > MIN_SCROLLABLE_EXTENT &&
            clip_rect.width() >= MIN_SCROLLPORT_AXIS_LEN &&
            clip_rect.height() >= MIN_SCROLLPORT_CROSS_LEN;

        if !show_vertical && !show_horizontal {
            return;
        }

        let thumb_thickness = match scrollbar_width {
            ScrollbarWidth::Thin => THUMB_WIDTH_THIN,
            _ => THUMB_WIDTH_AUTO,
        };
        let is_dark_scheme = self.color_scheme == PrefersColorScheme::Dark;

        if show_vertical {
            let initial_fraction = ((offset.y - min_range.y) / extent_y).clamp(0.0, 1.0);
            self.emit_single_scrollbar(
                external_scroll_id,
                scroll_node_id,
                parent_scroll_node_id,
                parent_spatial_id,
                clip_chain_id,
                is_root,
                ScrollbarAxis::Vertical,
                clip_rect,
                extent_y,
                initial_fraction,
                show_horizontal,
                thumb_thickness,
                custom_colors,
                is_dark_scheme,
                is_rtl,
            );
        }

        if show_horizontal {
            let initial_fraction = ((offset.x - min_range.x) / extent_x).clamp(0.0, 1.0);
            self.emit_single_scrollbar(
                external_scroll_id,
                scroll_node_id,
                parent_scroll_node_id,
                parent_spatial_id,
                clip_chain_id,
                is_root,
                ScrollbarAxis::Horizontal,
                clip_rect,
                extent_x,
                initial_fraction,
                show_vertical,
                thumb_thickness,
                custom_colors,
                is_dark_scheme,
                is_rtl,
            );
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn emit_single_scrollbar(
        &mut self,
        external_scroll_id: ExternalScrollId,
        scroll_tree_node_id: ScrollTreeNodeId,
        parent_scroll_node_id: ScrollTreeNodeId,
        parent_spatial_id: SpatialId,
        clip_chain_id: ClipChainId,
        is_root: bool,
        axis: ScrollbarAxis,
        clip_rect: LayoutRect,
        scrollable_extent: f32,
        initial_fraction: f32,
        other_axis_visible: bool,
        thumb_thickness: f32,
        custom_colors: Option<(ColorF, ColorF)>,
        is_dark_scheme: bool,
        is_rtl: bool,
    ) {
        let corner_reserve = if other_axis_visible { CORNER_SIZE } else { 0.0 };

        let (
            track_rect,
            visual_track_rect,
            thumb_base_rect,
            max_thumb_travel,
            anchor_origin,
            thumb_local_rect,
            hit_axis_flag,
        ) = match axis {
            ScrollbarAxis::Vertical => {
                let track_min_y = clip_rect.min.y;
                let track_max_y = clip_rect.max.y - corner_reserve;
                let usable_min_y = track_min_y + THUMB_END_INSET;
                let usable_max_y = track_max_y - THUMB_END_INSET;
                let usable_len = usable_max_y - usable_min_y;
                if usable_len < MIN_USABLE_TRACK_LEN {
                    return;
                }

                let viewport_len = clip_rect.height();
                let content_len = viewport_len + scrollable_extent;
                let min_thumb_len = 32.0_f32.min(usable_len * 0.5);
                let thumb_len =
                    (usable_len * (viewport_len / content_len)).clamp(min_thumb_len, usable_len);
                let max_thumb_travel = (usable_len - thumb_len).max(0.0);

                let (track_rect, visual_track_rect, thumb_min_x, thumb_max_x, anchor_x, local_min_x, local_max_x) =
                    if is_rtl {
                        let hit_max_x = (clip_rect.min.x + HIT_STRIP_THICKNESS).min(clip_rect.max.x);
                        let vis_max_x = (clip_rect.min.x + TRACK_VISUAL_THICKNESS).min(clip_rect.max.x);
                        let t_min_x = clip_rect.min.x + THUMB_EDGE_INSET;
                        let t_max_x = t_min_x + thumb_thickness;
                        (
                            LayoutRect::new(
                                LayoutPoint::new(clip_rect.min.x, track_min_y),
                                LayoutPoint::new(hit_max_x, track_max_y),
                            ),
                            LayoutRect::new(
                                LayoutPoint::new(clip_rect.min.x, track_min_y),
                                LayoutPoint::new(vis_max_x, track_max_y),
                            ),
                            t_min_x,
                            t_max_x,
                            t_min_x,
                            0.0,
                            thumb_thickness,
                        )
                    } else {
                        let hit_min_x = (clip_rect.max.x - HIT_STRIP_THICKNESS).max(clip_rect.min.x);
                        let vis_min_x = (clip_rect.max.x - TRACK_VISUAL_THICKNESS).max(clip_rect.min.x);
                        let t_max_x = clip_rect.max.x - THUMB_EDGE_INSET;
                        let t_min_x = t_max_x - thumb_thickness;
                        (
                            LayoutRect::new(
                                LayoutPoint::new(hit_min_x, track_min_y),
                                LayoutPoint::new(clip_rect.max.x, track_max_y),
                            ),
                            LayoutRect::new(
                                LayoutPoint::new(vis_min_x, track_min_y),
                                LayoutPoint::new(clip_rect.max.x, track_max_y),
                            ),
                            t_min_x,
                            t_max_x,
                            t_max_x,
                            -thumb_thickness,
                            0.0,
                        )
                    };

                let thumb_base_rect = LayoutRect::new(
                    LayoutPoint::new(thumb_min_x, usable_min_y),
                    LayoutPoint::new(thumb_max_x, usable_min_y + thumb_len),
                );
                let anchor_origin = LayoutPoint::new(anchor_x, usable_min_y);
                let thumb_local_rect = LayoutRect::new(
                    LayoutPoint::new(local_min_x, 0.0),
                    LayoutPoint::new(local_max_x, thumb_len),
                );
                (
                    track_rect,
                    visual_track_rect,
                    thumb_base_rect,
                    max_thumb_travel,
                    anchor_origin,
                    thumb_local_rect,
                    SCROLLBAR_HIT_VERTICAL,
                )
            },
            ScrollbarAxis::Horizontal => {
                let track_min_x = clip_rect.min.x + if is_rtl { corner_reserve } else { 0.0 };
                let track_max_x = clip_rect.max.x - if is_rtl { 0.0 } else { corner_reserve };
                let usable_min_x = track_min_x + THUMB_END_INSET;
                let usable_max_x = track_max_x - THUMB_END_INSET;
                let usable_len = usable_max_x - usable_min_x;
                if usable_len < MIN_USABLE_TRACK_LEN {
                    return;
                }

                let viewport_len = clip_rect.width();
                let content_len = viewport_len + scrollable_extent;
                let min_thumb_len = 32.0_f32.min(usable_len * 0.5);
                let thumb_len =
                    (usable_len * (viewport_len / content_len)).clamp(min_thumb_len, usable_len);
                let max_thumb_travel = (usable_len - thumb_len).max(0.0);

                let hit_min_y = (clip_rect.max.y - HIT_STRIP_THICKNESS).max(clip_rect.min.y);
                let vis_min_y = (clip_rect.max.y - TRACK_VISUAL_THICKNESS).max(clip_rect.min.y);
                let track_rect = LayoutRect::new(
                    LayoutPoint::new(track_min_x, hit_min_y),
                    LayoutPoint::new(track_max_x, clip_rect.max.y),
                );
                let visual_track_rect = LayoutRect::new(
                    LayoutPoint::new(track_min_x, vis_min_y),
                    LayoutPoint::new(track_max_x, clip_rect.max.y),
                );

                let thumb_max_y = clip_rect.max.y - THUMB_EDGE_INSET;
                let thumb_min_y = thumb_max_y - thumb_thickness;
                let thumb_base_rect = LayoutRect::new(
                    LayoutPoint::new(usable_min_x, thumb_min_y),
                    LayoutPoint::new(usable_min_x + thumb_len, thumb_max_y),
                );
                let anchor_origin = LayoutPoint::new(usable_min_x, thumb_max_y);
                let thumb_local_rect = LayoutRect::new(
                    LayoutPoint::new(0.0, -thumb_thickness),
                    LayoutPoint::new(thumb_len, 0.0),
                );
                (
                    track_rect,
                    visual_track_rect,
                    thumb_base_rect,
                    max_thumb_travel,
                    anchor_origin,
                    thumb_local_rect,
                    SCROLLBAR_HIT_HORIZONTAL,
                )
            },
        };

        let pipeline_id = self.pipeline_id();
        let node_index = scroll_tree_node_id.index;
        let thumb_transform_key = PropertyBindingKey::new(scrollbar_property_key_id(
            pipeline_id,
            node_index,
            axis,
            0,
        ));
        let thumb_color_key = PropertyBindingKey::new(scrollbar_property_key_id(
            pipeline_id,
            node_index,
            axis,
            1,
        ));
        let track_color_key = PropertyBindingKey::new(scrollbar_property_key_id(
            pipeline_id,
            node_index,
            axis,
            2,
        ));
        let thumb_border_color_key = PropertyBindingKey::new(scrollbar_property_key_id(
            pipeline_id,
            node_index,
            axis,
            3,
        ));

        let initial_thumb_pos = initial_fraction * max_thumb_travel;
        let initial_transform = match axis {
            ScrollbarAxis::Vertical => LayoutTransform::scale(RESTING_CROSS_SCALE, 1.0, 1.0)
                .then_translate(LayoutVector3D::new(0.0, initial_thumb_pos, 0.0)),
            ScrollbarAxis::Horizontal => LayoutTransform::scale(1.0, RESTING_CROSS_SCALE, 1.0)
                .then_translate(LayoutVector3D::new(initial_thumb_pos, 0.0, 0.0)),
        };
        let (initial_thumb_fill, initial_thumb_border, initial_track_color) =
            initial_resting_colors(custom_colors, is_dark_scheme);

        // 1. Interactive hit-test strip (14px flush to scrollport edge). Keeps
        //    `tag.0 = external_scroll_id.0` so wheel scrolling over the scrollbar
        //    scrolls this exact container.
        self.wr().push_hit_test(
            track_rect,
            clip_chain_id,
            parent_spatial_id,
            PrimitiveFlags::default(),
            (external_scroll_id.0, hit_axis_flag | TouchAction::Auto.encode()),
        );

        // 2. Subtle hover track background (transparent when resting unless custom track color).
        let track_common = CommonItemProperties {
            clip_rect: visual_track_rect,
            spatial_id: parent_spatial_id,
            clip_chain_id,
            flags: PrimitiveFlags::default(),
        };
        self.wr().push_rect_with_animation(
            &track_common,
            visual_track_rect,
            PropertyBinding::Binding(track_color_key, initial_track_color),
        );

        // 3. Animated thumb pill inside an outer-edge-anchored reference frame.
        //    Translating along the scroll axis and scaling cross-axis from 0.625 -> 1.0
        //    runs purely on WebRender's RenderBackend with zero scene rebuilds.
        let thumb_spatial_id = self.wr().push_reference_frame(
            anchor_origin,
            parent_spatial_id,
            TransformStyle::Flat,
            PropertyBinding::Binding(thumb_transform_key, initial_transform),
            ReferenceFrameKind::Transform {
                is_2d_scale_translation: true,
                should_snap: true,
                paired_with_perspective: false,
            },
        );

        let parent_clip_for_chain = match clip_chain_id {
            ClipChainId::INVALID => None,
            id => Some(id),
        };
        let outer_clip_id = self.wr().define_clip_rounded_rect(
            thumb_spatial_id,
            ComplexClipRegion {
                rect: thumb_local_rect,
                radii: BorderRadius::uniform(thumb_thickness * 0.5),
                mode: ClipMode::Clip,
            },
        );
        let outer_clip_chain = self
            .wr()
            .define_clip_chain(parent_clip_for_chain, [outer_clip_id]);
        let outer_common = CommonItemProperties {
            clip_rect: thumb_local_rect,
            spatial_id: thumb_spatial_id,
            clip_chain_id: outer_clip_chain,
            flags: PrimitiveFlags::default(),
        };
        self.wr().push_rect_with_animation(
            &outer_common,
            thumb_local_rect,
            PropertyBinding::Binding(thumb_border_color_key, initial_thumb_border),
        );

        let hairline_inset = (thumb_thickness * 0.125).clamp(0.75, 1.0);
        let thumb_inner_rect = thumb_local_rect.inflate(-hairline_inset, -hairline_inset);
        if !thumb_inner_rect.is_empty() {
            let inner_radius = ((thumb_thickness - hairline_inset * 2.0) * 0.5).max(0.0);
            let inner_clip_id = self.wr().define_clip_rounded_rect(
                thumb_spatial_id,
                ComplexClipRegion {
                    rect: thumb_inner_rect,
                    radii: BorderRadius::uniform(inner_radius),
                    mode: ClipMode::Clip,
                },
            );
            let inner_clip_chain = self
                .wr()
                .define_clip_chain(parent_clip_for_chain, [inner_clip_id]);
            let inner_common = CommonItemProperties {
                clip_rect: thumb_inner_rect,
                spatial_id: thumb_spatial_id,
                clip_chain_id: inner_clip_chain,
                flags: PrimitiveFlags::default(),
            };
            self.wr().push_rect_with_animation(
                &inner_common,
                thumb_inner_rect,
                PropertyBinding::Binding(thumb_color_key, initial_thumb_fill),
            );
        }

        self.wr().pop_reference_frame();

        self.paint_info.scrollbars.push(ScrollbarPaintInfo {
            external_scroll_id,
            scroll_tree_node_id,
            parent_scroll_node_id,
            is_root,
            axis,
            track_rect,
            thumb_base_rect,
            max_thumb_travel,
            thumb_transform_key,
            thumb_color_key,
            track_color_key,
            thumb_border_color_key,
            custom_colors,
            is_dark_scheme,
            is_rtl,
        });
    }
}
