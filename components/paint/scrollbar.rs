/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use embedder_traits::MouseButton;
use paint_api::display_list::{ScrollbarAxis, ScrollbarPaintInfo};
use servo_base::id::PipelineId;
use webrender_api::units::{LayoutPoint, LayoutTransform, LayoutVector2D, LayoutVector3D};
use webrender_api::{ColorF, ExternalScrollId, PropertyValue};

use crate::webview_renderer::WebViewRenderer;

/// Resting cross-axis scale factor matching `layout/display_list/scrollbar.rs`.
pub(crate) const RESTING_CROSS_SCALE: f32 = 0.625;

/// Unique identifier for a single scrollbar axis inside a `WebViewRenderer`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct ScrollbarId {
    pub pipeline_id: PipelineId,
    pub external_scroll_id: ExternalScrollId,
    pub axis: ScrollbarAxis,
}

/// Active thumb drag session state.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ActiveScrollbarDrag {
    pub id: ScrollbarId,
    pub button: MouseButton,
    /// Pointer coordinate along the scrollbar axis (in `parent_scroll_node_id` CSS px) at drag start.
    pub grab_axis_pos: f32,
    /// Scroll offset along the scrollbar axis at drag start.
    pub grab_scroll_offset: f32,
}

/// Per-`WebViewRenderer` scrollbar hover/drag/modifier interaction state.
#[derive(Default)]
pub(crate) struct ScrollbarInteractionState {
    pub hovered: Option<ScrollbarId>,
    pub active_drag: Option<ActiveScrollbarDrag>,
    pub cursor_override_active: bool,
    pub shift_pressed: bool,
    pub dirty: bool,
}

#[inline]
pub(crate) fn axis_value(axis: ScrollbarAxis, v: LayoutVector2D) -> f32 {
    match axis {
        ScrollbarAxis::Vertical => v.y,
        ScrollbarAxis::Horizontal => v.x,
    }
}

#[inline]
pub(crate) fn point_axis_value(axis: ScrollbarAxis, p: LayoutPoint) -> f32 {
    match axis {
        ScrollbarAxis::Vertical => p.y,
        ScrollbarAxis::Horizontal => p.x,
    }
}

/// Normalize a scroll offset into `[0.0, 1.0]` across `[min_scroll, max_scroll]`.
/// Handles both LTR (`[0, +max]`) and RTL / `column-reverse` (`[-min, 0]`) ranges.
pub(crate) fn scroll_fraction(offset: f32, min_scroll: f32, max_scroll: f32) -> f32 {
    let extent = max_scroll - min_scroll;
    if extent <= 0.0 || !extent.is_finite() {
        0.0
    } else {
        ((offset - min_scroll) / extent).clamp(0.0, 1.0)
    }
}

/// Return `(thumb_start, thumb_end)` along the scrollbar's scroll axis in `parent_scroll_node_id`
/// CSS pixels for a given normalized `fraction`.
pub(crate) fn thumb_span_along_axis(sb: &ScrollbarPaintInfo, fraction: f32) -> (f32, f32) {
    let thumb_pos = fraction.clamp(0.0, 1.0) * sb.max_thumb_travel;
    match sb.axis {
        ScrollbarAxis::Vertical => {
            let start = sb.thumb_base_rect.min.y + thumb_pos;
            (start, start + sb.thumb_base_rect.height())
        },
        ScrollbarAxis::Horizontal => {
            let start = sb.thumb_base_rect.min.x + thumb_pos;
            (start, start + sb.thumb_base_rect.width())
        },
    }
}

/// Compute the dynamic `LayoutTransform` for the thumb reference frame.
pub(crate) fn thumb_transform(
    axis: ScrollbarAxis,
    thumb_pos: f32,
    expanded: bool,
) -> LayoutTransform {
    let cross_scale = if expanded { 1.0 } else { RESTING_CROSS_SCALE };
    match axis {
        ScrollbarAxis::Vertical => LayoutTransform::scale(cross_scale, 1.0, 1.0)
            .then_translate(LayoutVector3D::new(0.0, thumb_pos, 0.0)),
        ScrollbarAxis::Horizontal => LayoutTransform::scale(1.0, cross_scale, 1.0)
            .then_translate(LayoutVector3D::new(thumb_pos, 0.0, 0.0)),
    }
}

/// Compute `(thumb_fill, thumb_border, track_fill)` dynamic colors for a scrollbar.
pub(crate) fn scrollbar_colors(
    sb: &ScrollbarPaintInfo,
    hovered: bool,
    active: bool,
    hidden_fullscreen: bool,
) -> (ColorF, ColorF, ColorF) {
    if hidden_fullscreen {
        return (ColorF::TRANSPARENT, ColorF::TRANSPARENT, ColorF::TRANSPARENT);
    }

    if let Some((thumb, track)) = sb.custom_colors {
        let thumb_alpha = if active {
            (thumb.a * 1.15).min(1.0)
        } else if hovered {
            (thumb.a * 1.08).min(1.0)
        } else {
            thumb.a
        };
        let thumb = ColorF::new(thumb.r, thumb.g, thumb.b, thumb_alpha);
        return (ColorF::TRANSPARENT, thumb, track);
    }

    if sb.is_dark_scheme {
        if active {
            (
                ColorF::new(0.95, 0.95, 0.95, 0.88),
                ColorF::new(0.0, 0.0, 0.0, 0.54),
                ColorF::new(0.55, 0.55, 0.55, 0.22),
            )
        } else if hovered {
            (
                ColorF::new(0.88, 0.88, 0.88, 0.72),
                ColorF::new(0.0, 0.0, 0.0, 0.46),
                ColorF::new(0.55, 0.55, 0.55, 0.16),
            )
        } else {
            (
                ColorF::new(0.84, 0.84, 0.84, 0.52),
                ColorF::new(0.0, 0.0, 0.0, 0.36),
                ColorF::TRANSPARENT,
            )
        }
    } else if active {
        (
            ColorF::new(0.15, 0.15, 0.15, 0.88),
            ColorF::new(1.0, 1.0, 1.0, 0.50),
            ColorF::new(0.50, 0.50, 0.50, 0.20),
        )
    } else if hovered {
        (
            ColorF::new(0.20, 0.20, 0.20, 0.74),
            ColorF::new(1.0, 1.0, 1.0, 0.44),
            ColorF::new(0.50, 0.50, 0.50, 0.14),
        )
    } else {
        (
            ColorF::new(0.24, 0.24, 0.24, 0.56),
            ColorF::new(1.0, 1.0, 1.0, 0.34),
            ColorF::TRANSPARENT,
        )
    }
}

/// Compute the target scroll offset along the scrollbar axis during a thumb drag.
pub(crate) fn drag_target_offset(
    grab_scroll_offset: f32,
    grab_axis_pos: f32,
    cur_axis_pos: f32,
    min_scroll: f32,
    max_scroll: f32,
    max_thumb_travel: f32,
) -> f32 {
    let extent = max_scroll - min_scroll;
    if max_thumb_travel <= 0.0 || extent <= 0.0 || !extent.is_finite() {
        return grab_scroll_offset.clamp(min_scroll, max_scroll);
    }
    let delta_scroll = (cur_axis_pos - grab_axis_pos) * (extent / max_thumb_travel);
    (grab_scroll_offset + delta_scroll).clamp(min_scroll, max_scroll)
}

/// Compute the scroll offset that centers the thumb around `click_axis_pos`
/// (used for middle-click and Shift+Left direct jump).
pub(crate) fn direct_jump_offset(
    click_axis_pos: f32,
    sb: &ScrollbarPaintInfo,
    min_scroll: f32,
    max_scroll: f32,
) -> f32 {
    let (base_start, thumb_len) = match sb.axis {
        ScrollbarAxis::Vertical => (sb.thumb_base_rect.min.y, sb.thumb_base_rect.height()),
        ScrollbarAxis::Horizontal => (sb.thumb_base_rect.min.x, sb.thumb_base_rect.width()),
    };
    let target_thumb_pos = (click_axis_pos - base_start - thumb_len * 0.5)
        .clamp(0.0, sb.max_thumb_travel.max(0.0));
    let frac = if sb.max_thumb_travel > 0.0 {
        (target_thumb_pos / sb.max_thumb_travel).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (min_scroll + frac * (max_scroll - min_scroll)).clamp(min_scroll, max_scroll)
}

/// Compute the new scroll offset for a track click page-jump (`±0.85 * viewport`),
/// clamped so it never overshoots the clicked position.
pub(crate) fn track_page_jump_offset(
    cur_offset: f32,
    click_axis_pos: f32,
    sb: &ScrollbarPaintInfo,
    viewport_axis_size: f32,
    min_scroll: f32,
    max_scroll: f32,
) -> f32 {
    let frac = scroll_fraction(cur_offset, min_scroll, max_scroll);
    let (thumb_start, thumb_end) = thumb_span_along_axis(sb, frac);
    let direct_offset = direct_jump_offset(click_axis_pos, sb, min_scroll, max_scroll);
    let page_step = (viewport_axis_size * 0.85).max(1.0);

    if click_axis_pos < thumb_start {
        (cur_offset - page_step)
            .max(direct_offset)
            .clamp(min_scroll, max_scroll)
    } else if click_axis_pos > thumb_end {
        (cur_offset + page_step)
            .min(direct_offset)
            .clamp(min_scroll, max_scroll)
    } else {
        cur_offset.clamp(min_scroll, max_scroll)
    }
}

/// Collect live WebRender dynamic transforms and colors for all overlay scrollbars
/// across every connected pipeline of `webview_renderer`.
pub(crate) fn collect_dynamic_properties(
    webview_renderer: &WebViewRenderer,
    transforms: &mut Vec<PropertyValue<LayoutTransform>>,
    colors: &mut Vec<PropertyValue<ColorF>>,
) {
    if webview_renderer.hidden() {
        return;
    }

    webview_renderer.for_each_connected_pipeline_with_id(&mut |pipeline_id, details| {
        for sb in &details.scrollbars {
            let Some(scroll_info) = details
                .scroll_tree
                .scrollable_node_info(sb.scroll_tree_node_id)
            else {
                continue;
            };

            let (min_range, max_range) = scroll_info.scroll_range();
            let offset = axis_value(sb.axis, scroll_info.offset);
            let min_s = axis_value(sb.axis, min_range);
            let max_s = axis_value(sb.axis, max_range);
            let frac = scroll_fraction(offset, min_s, max_s);
            let thumb_pos = frac * sb.max_thumb_travel;

            let id = ScrollbarId {
                pipeline_id,
                external_scroll_id: sb.external_scroll_id,
                axis: sb.axis,
            };
            let is_active = webview_renderer
                .scrollbar_state
                .active_drag
                .is_some_and(|drag| drag.id == id);
            let is_hovered = webview_renderer.scrollbar_state.hovered == Some(id);
            let hidden_fullscreen = webview_renderer.is_fullscreen && sb.is_root;

            transforms.push(PropertyValue {
                key: sb.thumb_transform_key,
                value: thumb_transform(sb.axis, thumb_pos, !hidden_fullscreen && (is_hovered || is_active)),
            });

            let (thumb_fill, thumb_border, track_fill) =
                scrollbar_colors(sb, is_hovered, is_active, hidden_fullscreen);
            colors.push(PropertyValue {
                key: sb.thumb_color_key,
                value: thumb_fill,
            });
            colors.push(PropertyValue {
                key: sb.thumb_border_color_key,
                value: thumb_border,
            });
            colors.push(PropertyValue {
                key: sb.track_color_key,
                value: track_fill,
            });
        }
    });
}

#[cfg(test)]
#[allow(clippy::panic, clippy::unwrap_used)]
mod tests {
    use servo_base::id::ScrollTreeNodeId;
    use webrender_api::units::{LayoutPoint, LayoutRect};
    use webrender_api::{ColorF, ExternalScrollId, PipelineId as WrPipelineId, PropertyBindingKey};

    use super::*;

    fn sample_vertical_scrollbar() -> ScrollbarPaintInfo {
        ScrollbarPaintInfo {
            external_scroll_id: ExternalScrollId(0, WrPipelineId(1, 1)),
            scroll_tree_node_id: ScrollTreeNodeId { index: 1 },
            parent_scroll_node_id: ScrollTreeNodeId { index: 0 },
            is_root: true,
            axis: ScrollbarAxis::Vertical,
            track_rect: LayoutRect::new(LayoutPoint::new(786.0, 0.0), LayoutPoint::new(800.0, 600.0)),
            thumb_base_rect: LayoutRect::new(
                LayoutPoint::new(790.0, 2.0),
                LayoutPoint::new(798.0, 102.0),
            ),
            max_thumb_travel: 496.0,
            thumb_transform_key: PropertyBindingKey::new(1 << 63),
            thumb_color_key: PropertyBindingKey::new((1 << 63) | 1),
            track_color_key: PropertyBindingKey::new((1 << 63) | 2),
            thumb_border_color_key: PropertyBindingKey::new((1 << 63) | 3),
            custom_colors: None,
            is_dark_scheme: false,
            is_rtl: false,
        }
    }

    fn sample_horizontal_rtl_scrollbar() -> ScrollbarPaintInfo {
        ScrollbarPaintInfo {
            external_scroll_id: ExternalScrollId(42, WrPipelineId(1, 1)),
            scroll_tree_node_id: ScrollTreeNodeId { index: 3 },
            parent_scroll_node_id: ScrollTreeNodeId { index: 2 },
            is_root: false,
            axis: ScrollbarAxis::Horizontal,
            track_rect: LayoutRect::new(LayoutPoint::new(12.0, 286.0), LayoutPoint::new(400.0, 300.0)),
            thumb_base_rect: LayoutRect::new(
                LayoutPoint::new(14.0, 290.0),
                LayoutPoint::new(114.0, 298.0),
            ),
            max_thumb_travel: 284.0,
            thumb_transform_key: PropertyBindingKey::new((1 << 63) | 4),
            thumb_color_key: PropertyBindingKey::new((1 << 63) | 5),
            track_color_key: PropertyBindingKey::new((1 << 63) | 6),
            thumb_border_color_key: PropertyBindingKey::new((1 << 63) | 7),
            custom_colors: None,
            is_dark_scheme: true,
            is_rtl: true,
        }
    }

    #[test]
    fn test_scroll_fraction_ltr_and_rtl() {
        assert_eq!(scroll_fraction(0.0, 0.0, 1000.0), 0.0);
        assert_eq!(scroll_fraction(500.0, 0.0, 1000.0), 0.5);
        assert_eq!(scroll_fraction(1500.0, 0.0, 1000.0), 1.0);
        assert_eq!(scroll_fraction(-50.0, 0.0, 1000.0), 0.0);
        assert_eq!(scroll_fraction(0.0, 0.0, 0.0), 0.0);

        // RTL range [-500, 0]: initial offset 0 sits at fraction 1.0 (right edge).
        assert_eq!(scroll_fraction(0.0, -500.0, 0.0), 1.0);
        assert_eq!(scroll_fraction(-250.0, -500.0, 0.0), 0.5);
        assert_eq!(scroll_fraction(-500.0, -500.0, 0.0), 0.0);
    }

    #[test]
    fn test_drag_target_offset_clamping_and_rtl() {
        // LTR vertical drag: moving 248px out of 496px travel advances 50% of 2000px extent.
        let target = drag_target_offset(100.0, 50.0, 298.0, 0.0, 2000.0, 496.0);
        assert!((target - 1100.0).abs() < 0.01);

        // Overshoot clamps cleanly to [min, max].
        assert_eq!(
            drag_target_offset(100.0, 50.0, -500.0, 0.0, 2000.0, 496.0),
            0.0
        );
        assert_eq!(
            drag_target_offset(100.0, 50.0, 5000.0, 0.0, 2000.0, 496.0),
            2000.0
        );

        // RTL horizontal drag: starting at rightmost (offset = 0) and dragging left by half travel
        // moves offset to -250.
        let rtl_target = drag_target_offset(0.0, 300.0, 158.0, -500.0, 0.0, 284.0);
        assert!((rtl_target - (-250.0)).abs() < 0.01);
    }

    #[test]
    fn test_track_page_jump_and_direct_jump() {
        let sb = sample_vertical_scrollbar();
        // Currently at top (thumb spans [2, 102]); clicking far down at y=500 jumps +0.85 * 600 = 510.
        let jumped = track_page_jump_offset(0.0, 500.0, &sb, 600.0, 0.0, 3000.0);
        assert!((jumped - 510.0).abs() < 0.01);

        // Clicking just below thumb at y=110 must NOT overshoot direct jump position.
        let direct = direct_jump_offset(110.0, &sb, 0.0, 3000.0);
        let near_jump = track_page_jump_offset(0.0, 110.0, &sb, 600.0, 0.0, 3000.0);
        assert!((near_jump - direct).abs() < 0.01);

        // Clicking on thumb itself does not move offset.
        assert_eq!(
            track_page_jump_offset(0.0, 50.0, &sb, 600.0, 0.0, 3000.0),
            0.0
        );

        // Direct jump to track bottom reaches max scroll.
        assert_eq!(direct_jump_offset(598.0, &sb, 0.0, 3000.0), 3000.0);
    }

    #[test]
    fn test_fullscreen_and_custom_colors() {
        let mut sb = sample_vertical_scrollbar();
        let (fill, border, track) = scrollbar_colors(&sb, true, true, true);
        assert_eq!(fill, ColorF::TRANSPARENT);
        assert_eq!(border, ColorF::TRANSPARENT);
        assert_eq!(track, ColorF::TRANSPARENT);

        let (fill, border, track) = scrollbar_colors(&sb, false, false, false);
        assert!(fill.a > 0.0);
        assert!(border.a > 0.0);
        assert_eq!(track, ColorF::TRANSPARENT);

        let custom_thumb = ColorF::new(1.0, 0.0, 0.0, 0.8);
        let custom_track = ColorF::new(0.0, 0.0, 1.0, 0.4);
        sb.custom_colors = Some((custom_thumb, custom_track));
        let (fill, border, track) = scrollbar_colors(&sb, false, false, false);
        assert_eq!(fill, ColorF::TRANSPARENT);
        assert_eq!(border, custom_thumb);
        assert_eq!(track, custom_track);
    }

    #[test]
    fn test_rtl_horizontal_thumb_span_starts_at_right() {
        let sb = sample_horizontal_rtl_scrollbar();
        let frac = scroll_fraction(0.0, -500.0, 0.0);
        let (start, end) = thumb_span_along_axis(&sb, frac);
        assert!((start - (14.0 + 284.0)).abs() < 0.01);
        assert!((end - (114.0 + 284.0)).abs() < 0.01);
    }
}
