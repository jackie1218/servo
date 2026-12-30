/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Fast parallel CPU rasterizer for [`InlineSvgScene`] extracted directly from live
//! inline `<svg>` DOM subtrees.
//!
//! Eliminates:
//! - Per-frame `Pixmap::new` OS page-faulting allocations via a reusable triple-buffered
//!   pixel backing pool ([`SvgPixelBufferPool`]) with dirty-row tracking,
//! - `resvg`'s 3-buffer/5-pass `<clipPath>` overhead via direct collapsed path fills, and
//! - Single-threaded CPU bottlenecks via safe Rayon horizontal strip binning (`par_chunks_mut`).

use std::sync::Arc;

use net_traits::svg_scene::{InlineSvgClip, InlineSvgDrawItem, InlineSvgFill, InlineSvgScene};
use pixels::{CorsStatus, ImageFrame, ImageMetadata, PixelFormat, RasterImage};
use rayon::prelude::*;
use resvg::tiny_skia::{
    BlendMode, Color, FilterQuality, GradientStop, IntSize, LinearGradient, Mask, Paint, Pixmap,
    PixmapMut, PixmapPaint, Point, RadialGradient, Shader, Transform,
};

/// Minimum number of draw items required to justify Rayon horizontal strip dispatch.
const PARALLEL_ITEM_THRESHOLD: usize = 32;
/// Minimum raster height (in device pixels) to justify Rayon horizontal strip dispatch.
const PARALLEL_MIN_HEIGHT: u32 = 128;
/// Maximum number of recycled pixel backing buffers retained per inline `<svg>` UUID
/// (matches triple-buffering while WebRender holds the previous frame's `Arc<Vec<u8>>`).
const MAX_POOLED_BUFFERS: usize = 3;

struct PooledPixelBuffer {
    bytes: Arc<Vec<u8>>,
    /// Inclusive-exclusive device row range `[y_start, y_end)` dirtied during the last render
    /// into this buffer (`None` means the buffer is already fully cleared to transparent zero).
    dirty_rows: Option<(u32, u32)>,
}

/// Reusable per-`<svg>` pixel buffer pool that avoids reallocating and page-faulting large
/// `W * H * 4` framebuffers on every animation frame while safely respecting WebRender's
/// shared `Arc<Vec<u8>>` ownership.
#[derive(Default)]
pub struct SvgPixelBufferPool {
    width: u32,
    height: u32,
    slots: Vec<PooledPixelBuffer>,
}

impl SvgPixelBufferPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take an exclusively-owned, zero-cleared `Vec<u8>` of `width * height * 4` bytes from
    /// the pool (or allocate a fresh buffer if all slots are still pinned by WebRender),
    /// returning `(buffer, slot_idx)` so [`Self::put_rendered`] can re-store the `Arc`.
    fn take_cleared(&mut self, width: u32, height: u32) -> Option<(Vec<u8>, usize)> {
        let byte_len = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        if self.width != width || self.height != height {
            self.slots.clear();
            self.width = width;
            self.height = height;
        }
        let stride = (width as usize).checked_mul(4)?;

        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.bytes.len() == byte_len &&
                Arc::strong_count(&slot.bytes) == 1 &&
                Arc::weak_count(&slot.bytes) == 0
            {
                let sole = std::mem::replace(&mut slot.bytes, Arc::new(Vec::new()));
                let mut buf = Arc::try_unwrap(sole).ok()?;
                if let Some((y0, y1)) = slot.dirty_rows.take() {
                    let start = (y0.min(height) as usize) * stride;
                    let end = (y1.min(height) as usize) * stride;
                    if end > start {
                        buf[start..end].fill(0);
                    }
                }
                return Some((buf, idx));
            }
        }

        let buf = vec![0u8; byte_len];
        let idx = if self.slots.len() < MAX_POOLED_BUFFERS {
            let idx = self.slots.len();
            self.slots.push(PooledPixelBuffer {
                bytes: Arc::new(Vec::new()),
                dirty_rows: None,
            });
            idx
        } else {
            // Recycle slot 0 metadata if all pooled slots are currently pinned by WebRender.
            self.slots[0] = PooledPixelBuffer {
                bytes: Arc::new(Vec::new()),
                dirty_rows: None,
            };
            0
        };
        Some((buf, idx))
    }

    fn put_rendered(
        &mut self,
        slot_idx: usize,
        bytes: Arc<Vec<u8>>,
        dirty_rows: Option<(u32, u32)>,
    ) {
        if let Some(slot) = self.slots.get_mut(slot_idx) {
            slot.bytes = bytes;
            slot.dirty_rows = dirty_rows;
        }
    }
}

/// Compute the target device-pixel raster size for an [`InlineSvgScene`], matching
/// `compute_svg_raster_size` in `image_cache.rs`.
pub fn compute_scene_raster_size(
    viewport_size: [f32; 2],
    requested_size: webrender_api::units::DeviceIntSize,
    max_dim: u32,
) -> Option<IntSize> {
    let nat_w = viewport_size[0].ceil().max(0.0) as u32;
    let nat_h = viewport_size[1].ceil().max(0.0) as u32;
    let natural_size = IntSize::from_wh(nat_w.min(max_dim), nat_h.min(max_dim))?;
    let req_w = u32::try_from(requested_size.width)
        .unwrap_or(0)
        .min(max_dim);
    let req_h = u32::try_from(requested_size.height)
        .unwrap_or(0)
        .min(max_dim);
    IntSize::from_wh(req_w, req_h).or(Some(natural_size))
}

#[inline]
fn rgba_f32_to_color(rgba: [f32; 4], extra_opacity: f32) -> Color {
    let r = rgba[0].clamp(0.0, 1.0);
    let g = rgba[1].clamp(0.0, 1.0);
    let b = rgba[2].clamp(0.0, 1.0);
    let a = (rgba[3] * extra_opacity).clamp(0.0, 1.0);
    Color::from_rgba(r, g, b, a).unwrap_or(Color::TRANSPARENT)
}

fn build_item_paint<'a>(
    scene: &InlineSvgScene,
    item: &InlineSvgDrawItem,
) -> Option<Paint<'a>> {
    let mut paint = Paint {
        anti_alias: true,
        blend_mode: BlendMode::SourceOver,
        ..Paint::default()
    };
    match &item.fill {
        InlineSvgFill::Solid(rgba) => {
            let color = rgba_f32_to_color(*rgba, item.opacity);
            if color.alpha() == 0.0 {
                return None;
            }
            paint.shader = Shader::SolidColor(color);
        },
        InlineSvgFill::LinearGradient {
            p0,
            p1,
            gradient_to_local,
            stops_start,
            stops_len,
            spread_method,
            opacity,
            ..
        } => {
            let combined_opacity = (*opacity * item.opacity).clamp(0.0, 1.0);
            if combined_opacity == 0.0 {
                return None;
            }
            let stops_raw = scene.stops_slice(*stops_start, *stops_len);
            if stops_raw.is_empty() {
                return None;
            }
            let mut stops = Vec::with_capacity(stops_raw.len());
            for s in stops_raw {
                let c = rgba_f32_to_color(s.color, combined_opacity);
                stops.push(GradientStop::new(s.offset, c));
            }
            paint.shader = LinearGradient::new(
                Point::from_xy(p0[0], p0[1]),
                Point::from_xy(p1[0], p1[1]),
                stops,
                *spread_method,
                *gradient_to_local,
            )?;
        },
        InlineSvgFill::RadialGradient {
            fx,
            fy,
            fr,
            cx,
            cy,
            r,
            gradient_to_local,
            stops_start,
            stops_len,
            spread_method,
            opacity,
        } => {
            let combined_opacity = (*opacity * item.opacity).clamp(0.0, 1.0);
            if combined_opacity == 0.0 {
                return None;
            }
            let stops_raw = scene.stops_slice(*stops_start, *stops_len);
            if stops_raw.is_empty() {
                return None;
            }
            let mut stops = Vec::with_capacity(stops_raw.len());
            for s in stops_raw {
                let c = rgba_f32_to_color(s.color, combined_opacity);
                stops.push(GradientStop::new(s.offset, c));
            }
            paint.shader = RadialGradient::new(
                Point::from_xy(*fx, *fy),
                *fr,
                Point::from_xy(*cx, *cy),
                *r,
                stops,
                *spread_method,
                *gradient_to_local,
            )?;
        },
    }
    Some(paint)
}

fn draw_item_into_pixmap(
    scene: &InlineSvgScene,
    item: &InlineSvgDrawItem,
    band_transform: Transform,
    pixmap: &mut PixmapMut<'_>,
) {
    let Some(shape) = scene.shapes.get(item.shape_index as usize) else {
        return;
    };
    if shape.bounds.width() == 0.0 || shape.bounds.height() == 0.0 {
        return;
    }
    let Some(paint) = build_item_paint(scene, item) else {
        return;
    };

    let Some(clip) = &item.clip else {
        pixmap.fill_path(&shape.path, &paint, item.fill_rule, band_transform, None);
        return;
    };

    // Uncollapsed single-path clip: allocate a tight sub-rect mask + sub-pixmap clipped
    // to the current band, avoiding full-canvas mask allocation.
    let InlineSvgClip::Path {
        shape_index: clip_shape_idx,
        clip_to_local,
        fill_rule: clip_fill_rule,
    } = clip;
    let Some(clip_shape) = scene.shapes.get(*clip_shape_idx as usize) else {
        return;
    };
    let Some(local_bbox) = net_traits::svg_scene::transform_rect_bbox(shape.bounds, band_transform)
    else {
        return;
    };
    let pm_w = pixmap.width() as i32;
    let pm_h = pixmap.height() as i32;
    let x0 = (local_bbox.left().floor() as i32).saturating_sub(2).clamp(0, pm_w);
    let y0 = (local_bbox.top().floor() as i32).saturating_sub(2).clamp(0, pm_h);
    let x1 = (local_bbox.right().ceil() as i32).saturating_add(2).clamp(0, pm_w);
    let y1 = (local_bbox.bottom().ceil() as i32).saturating_add(2).clamp(0, pm_h);
    let sub_w = (x1 - x0).max(0) as u32;
    let sub_h = (y1 - y0).max(0) as u32;
    if sub_w == 0 || sub_h == 0 {
        return;
    }

    let Some(mut sub_pm) = Pixmap::new(sub_w, sub_h) else {
        return;
    };
    let Some(mut sub_mask) = Mask::new(sub_w, sub_h) else {
        return;
    };
    let shift = Transform::from_translate(-(x0 as f32), -(y0 as f32));
    let shifted_item_ts = shift.pre_concat(band_transform);
    let shifted_clip_ts = shifted_item_ts.pre_concat(*clip_to_local);

    sub_mask.fill_path(&clip_shape.path, *clip_fill_rule, true, shifted_clip_ts);
    sub_pm.fill_path(
        &shape.path,
        &paint,
        item.fill_rule,
        shifted_item_ts,
        Some(&sub_mask),
    );
    let blit_paint = PixmapPaint {
        opacity: 1.0,
        blend_mode: BlendMode::SourceOver,
        quality: FilterQuality::Nearest,
    };
    pixmap.draw_pixmap(
        x0,
        y0,
        sub_pm.as_ref(),
        &blit_paint,
        Transform::identity(),
        None,
    );
}

/// Rasterize an [`InlineSvgScene`] into a premultiplied RGBA8 [`RasterImage`] at
/// `target_size` device pixels.
///
/// Uses persistent pixel backing buffer recycling (when `pool` is provided) and parallel
/// Rayon horizontal strip rasterization for scenes with many items.
pub fn render_inline_svg_scene_cpu(
    scene: &InlineSvgScene,
    target_size: IntSize,
    mut pool: Option<&mut SvgPixelBufferPool>,
) -> Result<RasterImage, ()> {
    let width = target_size.width();
    let height = target_size.height();
    let vw = scene.viewport_size[0];
    let vh = scene.viewport_size[1];
    if width == 0 || height == 0 || !vw.is_finite() || !vh.is_finite() || vw <= 0.0 || vh <= 0.0 {
        return Err(());
    }

    let scale_x = width as f32 / vw;
    let scale_y = height as f32 / vh;
    let dpr_scale = Transform::from_scale(scale_x, scale_y);

    // Acquire a zero-cleared backing buffer (reusing a pooled slot if available).
    let (mut owned_bytes, pool_slot) = match pool.as_deref_mut() {
        Some(p) => {
            let (buf, idx) = p.take_cleared(width, height).ok_or(())?;
            (buf, Some(idx))
        },
        None => {
            let byte_len = (width as usize)
                .checked_mul(height as usize)
                .and_then(|n| n.checked_mul(4))
                .ok_or(())?;
            (vec![0u8; byte_len], None)
        },
    };

    let mut dirty_y_min = height;
    let mut dirty_y_max = 0u32;

    if let Some(bg) = scene.background {
        let bg_color = rgba_f32_to_color(bg, 1.0);
        if bg_color.alpha() > 0.0 {
            if let Some(mut pm) = PixmapMut::from_bytes(&mut owned_bytes, width, height) {
                pm.fill(bg_color);
            }
            dirty_y_min = 0;
            dirty_y_max = height;
        }
    }

    let stride = (width as usize) * 4;
    let use_parallel = scene.items.len() >= PARALLEL_ITEM_THRESHOLD &&
        height >= PARALLEL_MIN_HEIGHT &&
        rayon::current_num_threads() > 1;

    if use_parallel {
        let threads = rayon::current_num_threads().max(2) as u32;
        let band_h = (height / (threads * 2)).clamp(32, 128);
        let band_count = height.div_ceil(band_h) as usize;
        let mut bands: Vec<Vec<usize>> = (0..band_count).map(|_| Vec::new()).collect();

        for (idx, item) in scene.items.iter().enumerate() {
            let dev_top = (item.viewport_bbox.top() * scale_y).floor() as i32;
            let dev_bot = (item.viewport_bbox.bottom() * scale_y).ceil() as i32;
            let dev_left = (item.viewport_bbox.left() * scale_x).floor() as i32;
            let dev_right = (item.viewport_bbox.right() * scale_x).ceil() as i32;
            let dev_top = dev_top.saturating_sub(2);
            let dev_bot = dev_bot.saturating_add(2);
            let dev_left = dev_left.saturating_sub(2);
            let dev_right = dev_right.saturating_add(2);
            if dev_bot <= 0 || dev_top >= height as i32 || dev_right <= 0 || dev_left >= width as i32
            {
                continue;
            }
            let y0 = dev_top.clamp(0, height as i32) as u32;
            let y1 = dev_bot.clamp(0, height as i32) as u32;
            if y1 <= y0 {
                continue;
            }
            dirty_y_min = dirty_y_min.min(y0);
            dirty_y_max = dirty_y_max.max(y1);

            let first_band = (y0 / band_h) as usize;
            let last_band = ((y1 - 1) / band_h) as usize;
            for band in &mut bands[first_band..=last_band.min(band_count - 1)] {
                band.push(idx);
            }
        }

        let band_byte_len = (band_h as usize) * stride;
        owned_bytes
            .par_chunks_mut(band_byte_len)
            .enumerate()
            .for_each(|(band_idx, band_bytes)| {
                let item_indices = &bands[band_idx];
                if item_indices.is_empty() {
                    return;
                }
                let bh = (band_bytes.len() / stride) as u32;
                if bh == 0 {
                    return;
                }
                let Some(mut band_pm) = PixmapMut::from_bytes(band_bytes, width, bh) else {
                    return;
                };
                let y0 = (band_idx as u32) * band_h;
                let y_shift = Transform::from_translate(0.0, -(y0 as f32));
                let band_base = y_shift.pre_concat(dpr_scale);

                for &item_idx in item_indices {
                    let item = &scene.items[item_idx];
                    let band_ts = band_base.pre_concat(item.transform);
                    draw_item_into_pixmap(scene, item, band_ts, &mut band_pm);
                }
            });
    } else if let Some(mut pm) = PixmapMut::from_bytes(&mut owned_bytes, width, height) {
        for item in &scene.items {
            let dev_top = ((item.viewport_bbox.top() * scale_y).floor() as i32).saturating_sub(2);
            let dev_bot = ((item.viewport_bbox.bottom() * scale_y).ceil() as i32).saturating_add(2);
            let dev_left = ((item.viewport_bbox.left() * scale_x).floor() as i32).saturating_sub(2);
            let dev_right =
                ((item.viewport_bbox.right() * scale_x).ceil() as i32).saturating_add(2);
            if dev_bot <= 0 || dev_top >= height as i32 || dev_right <= 0 || dev_left >= width as i32
            {
                continue;
            }
            let y0 = dev_top.clamp(0, height as i32) as u32;
            let y1 = dev_bot.clamp(0, height as i32) as u32;
            if y1 > y0 {
                dirty_y_min = dirty_y_min.min(y0);
                dirty_y_max = dirty_y_max.max(y1);
            }
            let item_ts = dpr_scale.pre_concat(item.transform);
            draw_item_into_pixmap(scene, item, item_ts, &mut pm);
        }
    }

    let dirty_rows = (dirty_y_min < dirty_y_max).then_some((dirty_y_min, dirty_y_max));
    let byte_len = owned_bytes.len();
    let bytes_arc = Arc::new(owned_bytes);

    if let (Some(p), Some(slot_idx)) = (pool.as_deref_mut(), pool_slot) {
        p.put_rendered(slot_idx, bytes_arc.clone(), dirty_rows);
    }

    let frame = ImageFrame {
        delay: None,
        byte_range: 0..byte_len,
        width,
        height,
    };

    Ok(RasterImage {
        metadata: ImageMetadata { width, height },
        format: PixelFormat::RGBA8,
        frames: vec![frame],
        bytes: bytes_arc,
        id: None,
        cors_status: CorsStatus::Safe,
        load_time: None,
        is_opaque: false,
        loop_count: None,
    })
}
