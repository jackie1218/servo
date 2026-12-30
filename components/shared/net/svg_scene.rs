/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Compact, backend-agnostic vector scene representation extracted directly from
//! live inline `<svg>` DOM trees.
//!
//! Bypasses XML serialization, `roxmltree`, and `usvg::Tree::from_xmltree` for
//! eligible inline SVGs and feeds both the fast parallel CPU rasterizer
//! (`servo-net`) and hardware GPU SVG rendering backends (`servo-canvas`).

use std::sync::Arc;

use resvg::tiny_skia::{FillRule, Path, Point, Rect, SpreadMode, Transform};

/// Stable content-addressed identifier for a normalized vector shape path,
/// enabling cross-frame mask/geometry caching in both CPU and GPU backends.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SvgShapeId(pub u64);

/// Reusable vector shape geometry shared across draw items (and across frames).
#[derive(Clone, Debug)]
pub struct InlineSvgShape {
    pub id: SvgShapeId,
    /// Vector path in the shape's own local coordinate space.
    pub path: Path,
    /// Tight local bounding box of `path` (finite, non-zero area for filled paths).
    pub bounds: Rect,
}

/// Straight sRGB color stop (`r, g, b, a` in `0.0..=1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InlineSvgGradientStop {
    pub offset: f32,
    pub color: [f32; 4],
}

/// Fill paint resolved in the draw item's shape-local coordinate space.
#[derive(Clone, Debug, PartialEq)]
pub enum InlineSvgFill {
    /// Straight sRGB RGBA (`0.0..=1.0`, with `fill-opacity` already folded into alpha).
    Solid([f32; 4]),
    /// Linear gradient defined in gradient space and mapped into shape-local space
    /// by `gradient_to_local`.
    ///
    /// Both `(p0, p1, gradient_to_local)` and the exact precomputed affine projection
    /// `(g_local, g_off)` are stored so:
    /// - CPU (`tiny-skia::LinearGradient::new`) reproduces `resvg` gradient math directly, and
    /// - GPU shaders can evaluate `t(x, y) = x * g_local[0] + y * g_local[1] + g_off`
    ///   in a single dot+add for any invertible 2D affine `gradient_to_local`.
    LinearGradient {
        p0: [f32; 2],
        p1: [f32; 2],
        gradient_to_local: Transform,
        g_local: [f32; 2],
        g_off: f32,
        stops_start: u32,
        stops_len: u32,
        spread_method: SpreadMode,
        /// Additional `fill-opacity` multiplier (`0.0..=1.0`).
        opacity: f32,
    },
    /// Radial gradient defined in gradient space and mapped into shape-local space
    /// by `gradient_to_local`.
    RadialGradient {
        fx: f32,
        fy: f32,
        fr: f32,
        cx: f32,
        cy: f32,
        r: f32,
        gradient_to_local: Transform,
        stops_start: u32,
        stops_len: u32,
        spread_method: SpreadMode,
        /// Additional `fill-opacity` multiplier (`0.0..=1.0`).
        opacity: f32,
    },
}

/// Optional per-item clip path when a `<clipPath>` could not be geometrically
/// collapsed into the draw item's primary shape.
#[derive(Clone, Debug)]
pub enum InlineSvgClip {
    Path {
        shape_index: u32,
        clip_to_local: Transform,
        fill_rule: FillRule,
    },
}

/// A single flat filled vector primitive in an [`InlineSvgScene`].
#[derive(Clone, Debug)]
pub struct InlineSvgDrawItem {
    /// Index into [`InlineSvgScene::shapes`].
    pub shape_index: u32,
    /// Transform from shape-local space to SVG viewport CSS px space (before DPR scale).
    pub transform: Transform,
    pub fill: InlineSvgFill,
    pub fill_rule: FillRule,
    /// Combined element/ancestor opacity (`0.0..=1.0`).
    pub opacity: f32,
    /// Tight axis-aligned bounding box in SVG viewport CSS px space (before DPR scale).
    pub viewport_bbox: Rect,
    /// Optional non-collapsed clip path in the item's shape-local space.
    pub clip: Option<InlineSvgClip>,
}

/// Self-contained flat vector scene extracted directly from a live inline `<svg>` DOM.
#[derive(Clone, Debug)]
pub struct InlineSvgScene {
    /// Logical SVG viewport size in CSS px (matches `usvg::Tree::size()`).
    pub viewport_size: [f32; 2],
    /// Root `viewBox` + `preserveAspectRatio` transform (already baked into each
    /// item's `transform` and `viewport_bbox`).
    pub root_transform: Transform,
    /// Optional root `<svg>` background color (straight sRGB RGBA).
    pub background: Option<[f32; 4]>,
    /// Deduplicated shapes referenced by `items[i].shape_index`.
    pub shapes: Vec<Arc<InlineSvgShape>>,
    /// Flat gradient stop table shared across all gradient fills in `items`.
    pub gradient_stops: Vec<InlineSvgGradientStop>,
    /// Draw items in painter's (back-to-front DOM) order.
    pub items: Vec<InlineSvgDrawItem>,
    /// Union of all item `viewport_bbox`es in SVG viewport CSS px space.
    pub content_bbox: Option<Rect>,
}

impl InlineSvgScene {
    /// Slice of gradient stops for a `(stops_start, stops_len)` range.
    #[inline]
    pub fn stops_slice(&self, start: u32, len: u32) -> &[InlineSvgGradientStop] {
        let s = start as usize;
        let e = s.saturating_add(len as usize);
        self.gradient_stops.get(s..e).unwrap_or(&[])
    }
}

/// Compute the exact affine linear gradient projection `(g_local, g_off)` in shape-local
/// coordinates such that for any local point `(px, py)`:
/// `t(px, py) = px * g_local[0] + py * g_local[1] + g_off`,
/// matching `tiny-skia::LinearGradient::new(p0, p1, ..., gradient_to_local)` for every
/// invertible 2D affine transform (including rotation, skew, and non-uniform scale).
pub fn compute_linear_gradient_affine(
    p0: [f32; 2],
    p1: [f32; 2],
    gradient_to_local: Transform,
) -> Option<([f32; 2], f32)> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len_sq = dx * dx + dy * dy;
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return None;
    }
    let inv = gradient_to_local.invert()?;
    let inv_len_sq = 1.0 / len_sq;
    let vx = dx * inv_len_sq;
    let vy = dy * inv_len_sq;

    // `g = inv * p`, where:
    //   gx = inv.sx * px + inv.kx * py + inv.tx
    //   gy = inv.ky * px + inv.sy * py + inv.ty
    // `t = (gx - p0.x) * vx + (gy - p0.y) * vy`
    let g_local = [
        inv.sx * vx + inv.ky * vy,
        inv.kx * vx + inv.sy * vy,
    ];
    let g_off = (inv.tx - p0[0]) * vx + (inv.ty - p0[1]) * vy;
    if !g_local[0].is_finite() || !g_local[1].is_finite() || !g_off.is_finite() {
        return None;
    }
    Some((g_local, g_off))
}

/// Transform the 4 corners of `rect` by `ts` and return the tight enclosing axis-aligned `Rect`.
pub fn transform_rect_bbox(rect: Rect, ts: Transform) -> Option<Rect> {
    let mut corners = [
        Point::from_xy(rect.left(), rect.top()),
        Point::from_xy(rect.right(), rect.top()),
        Point::from_xy(rect.right(), rect.bottom()),
        Point::from_xy(rect.left(), rect.bottom()),
    ];
    ts.map_points(&mut corners);
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for pt in corners {
        if !pt.x.is_finite() || !pt.y.is_finite() {
            return None;
        }
        min_x = min_x.min(pt.x);
        min_y = min_y.min(pt.y);
        max_x = max_x.max(pt.x);
        max_y = max_y.max(pt.y);
    }
    Rect::from_ltrb(min_x, min_y, max_x, max_y)
}

/// Union two axis-aligned `Rect`s.
#[inline]
pub fn union_rect(a: Option<Rect>, b: Rect) -> Option<Rect> {
    match a {
        None => Some(b),
        Some(r) => Rect::from_ltrb(
            r.left().min(b.left()),
            r.top().min(b.top()),
            r.right().max(b.right()),
            r.bottom().max(b.bottom()),
        ),
    }
}

/// Compute a deterministic 64-bit FNV-1a [`SvgShapeId`] from a kind tag and canonical bytes.
pub fn hash_shape_bytes(tag: u8, data: &[u8]) -> SvgShapeId {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut h = FNV_OFFSET ^ u64::from(tag);
    h = h.wrapping_mul(FNV_PRIME);
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    SvgShapeId(h)
}
