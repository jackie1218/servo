/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, TAU};
use std::sync::{Arc, OnceLock, Weak};

use euclid::default::{Point2D, Rect, Size2D, Transform2D};
use fonts::FontIdentifier;
use kurbo::Shape;
use malloc_size_of::MallocSizeOf;
use paint_api::SerializableImageData;
use pixels::{Snapshot, SnapshotAlphaMode, SnapshotPixelFormat};
use profile_traits::mem::ReportKind;
use servo_base::generic_channel::GenericSharedMemory;
use servo_canvas_traits::canvas::{
    CompositionOptions, CompositionOrBlending, CompositionStyle, FillOrStrokeStyle, FillRule,
    LineCapStyle, LineOptions, Path, ShadowOptions, SimplePathHint, TextRun,
};
use servo_config::pref;
use vello_cpu::{PixmapMut, RasterizerSettings, RenderSettings, TargetInit, kurbo, peniko};
use webrender_api::{ImageDescriptor, ImageDescriptorFlags};

use crate::backend::{CanvasStoreSizesPerType, Convert, GenericDrawTarget};
use crate::canvas_data::Filter;

const MAX_BACKING_POOL_BUFFERS: usize = 3;
const PIXMAP_CACHE_MAX_ENTRIES: usize = 64;
const PIXMAP_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;
const CIRCLE_KAPPA: f64 = 0.5522847498307936;

pub(crate) fn is_multiprocess() -> bool {
    static MULTIPROCESS: OnceLock<bool> = OnceLock::new();
    *MULTIPROCESS.get_or_init(|| {
        let opts = servo_config::opts::get();
        opts.multiprocess || opts.force_ipc
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PixmapCacheKey {
    data_ptr: usize,
    byte_start: usize,
    byte_end: usize,
    size: Size2D<u32>,
    format: SnapshotPixelFormat,
    alpha_mode: SnapshotAlphaMode,
}

struct PixmapCacheEntry {
    key: PixmapCacheKey,
    backing: Weak<Vec<u8>>,
    pixmap: Arc<vello_cpu::Pixmap>,
    bytes: usize,
}

#[derive(Default)]
struct PixmapCache {
    entries: Vec<PixmapCacheEntry>,
    total_bytes: usize,
}

impl PixmapCache {
    fn get(&mut self, key: PixmapCacheKey, backing: &Arc<Vec<u8>>) -> Option<Arc<vello_cpu::Pixmap>> {
        for i in 0..self.entries.len() {
            if self.entries[i].key == key {
                if self.entries[i]
                    .backing
                    .upgrade()
                    .is_some_and(|arc| Arc::ptr_eq(&arc, backing))
                {
                    if i > 0 {
                        self.entries[..=i].rotate_right(1);
                    }
                    return Some(Arc::clone(&self.entries[0].pixmap));
                }
                let removed = self.entries.remove(i);
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
                return None;
            }
        }
        None
    }

    fn insert(
        &mut self,
        key: PixmapCacheKey,
        backing: &Arc<Vec<u8>>,
        pixmap: Arc<vello_cpu::Pixmap>,
    ) {
        let bytes = usize::from(pixmap.width()) * usize::from(pixmap.height()) * 4;
        if bytes > PIXMAP_CACHE_MAX_BYTES / 2 {
            return;
        }
        // Reclaim entries whose source image buffer has already been dropped.
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].backing.strong_count() == 0 {
                let removed = self.entries.remove(i);
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            } else {
                i += 1;
            }
        }
        while self.entries.len() >= PIXMAP_CACHE_MAX_ENTRIES ||
            self.total_bytes + bytes > PIXMAP_CACHE_MAX_BYTES
        {
            if let Some(evicted) = self.entries.pop() {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
            } else {
                break;
            }
        }
        self.total_bytes += bytes;
        self.entries.insert(
            0,
            PixmapCacheEntry {
                key,
                backing: Arc::downgrade(backing),
                pixmap,
                bytes,
            },
        );
    }
}

thread_local! {
    /// The shared font cache used by all canvases that render on a thread.
    static SHARED_FONT_CACHE: RefCell<HashMap<FontIdentifier, peniko::FontData>> = RefCell::default();
    /// Bounded LRU cache of premultiplied RGBA8 `vello_cpu::Pixmap`s keyed by shared immutable
    /// `Arc<Vec<u8>>` backing buffers, avoiding repeated conversion/allocation across `drawImage`
    /// and pattern draws on all canvases sharing this `CanvasPaintThread`.
    static SHARED_PIXMAP_CACHE: RefCell<PixmapCache> = RefCell::default();
}

/// Reusable ring of `Arc<Vec<u8>>` pixel buffers in premultiplied RGBA8.
///
/// In single-process mode, [`GenericSharedMemory::from_arc_vec`] hands WebRender a zero-copy
/// `Arc` clone of `front`. On subsequent frames we render directly into whichever buffer in
/// the ring is no longer referenced by WebRender (`strong_count == 1`), eliminating per-frame
/// 5.76–23 MB heap allocations and `memcpy` copies.
struct BackingBuffers {
    front: Arc<Vec<u8>>,
    free_buffers: Vec<Arc<Vec<u8>>>,
    byte_len: usize,
}

impl BackingBuffers {
    fn new(width: u16, height: u16) -> Self {
        let byte_len = usize::from(width) * usize::from(height) * 4;
        Self {
            front: Arc::new(vec![0u8; byte_len]),
            free_buffers: Vec::new(),
            byte_len,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        self.front.as_slice()
    }

    #[inline]
    fn clone_arc(&self) -> Arc<Vec<u8>> {
        Arc::clone(&self.front)
    }

    /// Acquire a uniquely-owned mutable buffer, discarding previous pixel contents.
    fn acquire_writable_discard(&mut self) -> &mut Vec<u8> {
        if Arc::strong_count(&self.front) == 1 && Arc::weak_count(&self.front) == 0 {
            return Arc::get_mut(&mut self.front).unwrap();
        }
        if let Some(idx) = self
            .free_buffers
            .iter()
            .position(|buf| Arc::strong_count(buf) == 1 && Arc::weak_count(buf) == 0)
        {
            std::mem::swap(&mut self.front, &mut self.free_buffers[idx]);
            return Arc::get_mut(&mut self.front).unwrap();
        }
        let new_buf = Arc::new(vec![0u8; self.byte_len]);
        let old_front = std::mem::replace(&mut self.front, new_buf);
        if self.free_buffers.len() + 1 < MAX_BACKING_POOL_BUFFERS {
            self.free_buffers.push(old_front);
        }
        Arc::get_mut(&mut self.front).unwrap()
    }

    /// Acquire a uniquely-owned mutable buffer initialized with the current `front` pixels.
    fn acquire_writable_preserve(&mut self) -> &mut Vec<u8> {
        if Arc::strong_count(&self.front) == 1 && Arc::weak_count(&self.front) == 0 {
            return Arc::get_mut(&mut self.front).unwrap();
        }
        if let Some(idx) = self
            .free_buffers
            .iter()
            .position(|buf| Arc::strong_count(buf) == 1 && Arc::weak_count(buf) == 0)
        {
            let dst = Arc::get_mut(&mut self.free_buffers[idx]).unwrap();
            dst.copy_from_slice(&self.front);
            std::mem::swap(&mut self.front, &mut self.free_buffers[idx]);
            return Arc::get_mut(&mut self.front).unwrap();
        }
        let new_buf = Arc::new((*self.front).clone());
        let old_front = std::mem::replace(&mut self.front, new_buf);
        if self.free_buffers.len() + 1 < MAX_BACKING_POOL_BUFFERS {
            self.free_buffers.push(old_front);
        }
        Arc::get_mut(&mut self.front).unwrap()
    }

    /// Replace `front` directly with an already-owned premultiplied RGBA8 `Vec<u8>`.
    fn replace_with_owned(&mut self, data: Vec<u8>) {
        debug_assert_eq!(data.len(), self.byte_len);
        let old_front = std::mem::replace(&mut self.front, Arc::new(data));
        if self.free_buffers.len() + 1 < MAX_BACKING_POOL_BUFFERS {
            self.free_buffers.push(old_front);
        }
    }

    fn size_of(&self, ops: &mut malloc_size_of::MallocSizeOfOps) -> usize {
        let mut total = self.front.as_ref().size_of(ops);
        for buf in &self.free_buffers {
            total += buf.as_ref().size_of(ops);
        }
        total
    }
}

#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
enum State {
    /// Scene is drawing. It will be consumed when rendered.
    Drawing,
    /// Scene is already rendered into `backing.front`.
    /// Subsequent `SourceOver` draws composite via `TargetInit::SrcOver` without cloning `front`;
    /// non-`SourceOver` draws materialize `front` into `ctx` so blend modes see the true backdrop.
    Rendered,
    /// `backing.front` is already transparent black and `ctx` has no pending commands.
    /// Avoids both an unnecessary render on readback and a backing buffer clone on first draw.
    Cleared,
}

pub(crate) struct VelloCPUDrawTarget {
    /// Because this is stateful context
    /// caller cannot assume anything about transform, paint, stroke,
    /// so it should provide it's own used by each command
    /// but it can assume paint_transform to be identity
    /// and fill rule to be `peniko::Fill::NonZero`
    ///
    /// This is because paint_transform is rarely set,
    /// so it's cheaper to always reset it after use.
    ctx: vello_cpu::RenderContext,
    resources: vello_cpu::Resources,
    backing: BackingBuffers,
    pending_init: TargetInit,
    has_scene_draws: bool,
    is_opaque: bool,
    cached_surface: Option<Arc<vello_cpu::Pixmap>>,
    scratch_path: kurbo::BezPath,
    clips: Vec<(Path, kurbo::Affine, peniko::Fill)>,
    state: State,
}

impl VelloCPUDrawTarget {
    fn with_composition(
        &mut self,
        composition_operation: CompositionOrBlending,
        f: impl FnOnce(&mut Self),
    ) {
        // Fast-path for default and most common composition operation
        if composition_operation == CompositionOrBlending::Composition(CompositionStyle::SourceOver)
        {
            f(self);
            return;
        }
        self.ctx.push_blend_layer(composition_operation.convert());
        f(self);
        self.ctx.pop_layer();
    }

    fn ignore_clips(&mut self, f: impl FnOnce(&mut Self)) {
        // pop all clip layers
        for _ in &self.clips {
            self.ctx.pop_layer();
        }
        f(self);
        // push all clip layers back
        for (path, affine, fill_rule) in &self.clips {
            self.ctx.set_transform(*affine);
            self.ctx.set_fill_rule(*fill_rule);
            self.ctx.push_clip_layer(path.as_bez_path());
        }
        if !self.clips.is_empty() {
            self.ctx.set_fill_rule(peniko::Fill::NonZero);
        }
    }

    fn restore_clips_after_reset(&mut self) {
        for (path, affine, fill_rule) in &self.clips {
            self.ctx.set_transform(*affine);
            self.ctx.set_fill_rule(*fill_rule);
            self.ctx.push_clip_layer(path.as_bez_path());
        }
        if !self.clips.is_empty() {
            self.ctx.set_fill_rule(peniko::Fill::NonZero);
        }
    }

    /// Load `backing.front` into `ctx` as an explicit non-isolated background image.
    /// Only needed when a non-`SourceOver` blend/compose operation must interact with
    /// previously rendered pixels.
    fn draw_front_into_ctx(&mut self) {
        let width = self.ctx.width();
        let height = self.ctx.height();
        let mut bytes = self.backing.as_slice().to_vec();
        if !bytes.capacity().is_multiple_of(4) {
            bytes.shrink_to_fit();
        }
        let pixmap = Arc::new(vello_cpu::Pixmap::from_parts(
            bytes,
            width,
            height,
            vello_cpu::PixelMetadata::new(
                peniko::ImageAlphaType::AlphaPremultiplied,
                !self.is_opaque,
            ),
        ));
        self.ignore_clips(|self_| {
            self_.ctx.set_transform(kurbo::Affine::IDENTITY);
            self_.ctx.set_paint(vello_cpu::Image {
                image: vello_cpu::ImageSource::Pixmap(pixmap),
                sampler: peniko::ImageSampler {
                    x_extend: peniko::Extend::Pad,
                    y_extend: peniko::Extend::Pad,
                    quality: peniko::ImageQuality::Low,
                    alpha: 1.0,
                },
            });
            self_.ctx.fill_rect(&kurbo::Rect::from_origin_size(
                (0., 0.),
                self_.size().cast(),
            ));
        });
        self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
        self.has_scene_draws = true;
        self.state = State::Drawing;
    }

    fn ensure_drawing_for_op(&mut self, composition_operation: CompositionOrBlending) {
        self.cached_surface = None;
        let is_source_over =
            composition_operation == CompositionOrBlending::Composition(CompositionStyle::SourceOver);

        if is_source_over {
            match self.state {
                State::Drawing => {},
                State::Cleared => {
                    self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
                    self.has_scene_draws = false;
                    self.state = State::Drawing;
                },
                State::Rendered => {
                    // Composite subsequent SourceOver draws over existing `backing.front`
                    // directly via `TargetInit::SrcOver`, avoiding a full pixmap clone and
                    // full-screen image draw call.
                    self.pending_init = TargetInit::SrcOver;
                    self.has_scene_draws = false;
                    self.state = State::Drawing;
                },
            }
            return;
        }

        // `vello_cpu` treats non-transparent `TargetInit::Clear` and `TargetInit::SrcOver` as
        // isolated backgrounds that do not participate in root blend/compose operations.
        // Materialize the backdrop into `ctx` before recording any non-SourceOver op.
        self.is_opaque = false;
        match self.state {
            State::Cleared => {
                self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
                self.has_scene_draws = false;
                self.state = State::Drawing;
            },
            State::Rendered => {
                self.draw_front_into_ctx();
            },
            State::Drawing => match self.pending_init {
                TargetInit::Clear(color) if color.components[3] == 0.0 => {},
                TargetInit::Clear(color) if !self.has_scene_draws => {
                    self.ignore_clips(|self_| {
                        self_.ctx.set_transform(kurbo::Affine::IDENTITY);
                        self_.ctx.set_paint(vello_cpu::PaintType::Solid(color));
                        self_.ctx.fill_rect(&kurbo::Rect::from_origin_size(
                            (0., 0.),
                            self_.size().cast(),
                        ));
                    });
                    self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
                    self.has_scene_draws = true;
                },
                _ => {
                    self.render_to_front();
                    self.draw_front_into_ctx();
                },
            },
        }
    }

    fn render_to_front(&mut self) {
        if self.state != State::Drawing {
            return;
        }

        let width = self.ctx.width();
        let height = self.ctx.height();

        // Fast path: full-viewport clear or opaque solid fill with no subsequent draws —
        // fill the backing buffer directly without waking Vello's rasterizer thread pool.
        if !self.has_scene_draws {
            match self.pending_init {
                TargetInit::SrcOver => {
                    self.state = State::Rendered;
                    return;
                },
                TargetInit::Clear(color) => {
                    let premul = color.premultiply().to_rgba8();
                    let buf = self.backing.acquire_writable_discard();
                    if premul.to_u32() == 0 {
                        buf.fill(0);
                        self.is_opaque = false;
                        self.state = State::Cleared;
                    } else {
                        let bytes = [premul.r, premul.g, premul.b, premul.a];
                        for pixel in buf.as_chunks_mut::<4>().0 {
                            *pixel = bytes;
                        }
                        self.is_opaque = premul.a == 255;
                        self.state = State::Rendered;
                    }
                    self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
                    return;
                },
            }
        }

        let target_init = self.pending_init;
        let settings = RasterizerSettings {
            target_init,
            ..Default::default()
        };

        for _ in &self.clips {
            self.ctx.pop_layer();
        }
        self.ctx.flush();

        let buf = match target_init {
            TargetInit::Clear(_) => self.backing.acquire_writable_discard(),
            TargetInit::SrcOver => self.backing.acquire_writable_preserve(),
        };
        let pixmap_mut = PixmapMut::new(width, height, buf)
            .expect("backing buffer length matches canvas dimensions");
        self.ctx
            .render_with(pixmap_mut, &mut self.resources, settings);

        // Use `reset()` instead of `reset_and_shrink()`: in vello_cpu,
        // `reset_and_shrink()` reconstructs `RenderContext` from scratch,
        // destroying and respawning its multi-threaded Rayon worker pool.
        self.ctx.reset();
        self.restore_clips_after_reset();

        self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
        self.has_scene_draws = false;
        self.state = State::Rendered;
    }

    fn pixmap(&mut self) -> &[u8] {
        self.render_to_front();
        self.backing.as_slice()
    }

    pub(crate) fn pixmap_bytes(&mut self) -> &[u8] {
        self.pixmap()
    }

    pub(crate) fn is_cleared(&self) -> bool {
        self.state == State::Cleared
    }

    pub(crate) fn is_opaque(&self) -> bool {
        self.is_opaque
    }

    /// Construct a [`VelloCPUDrawTarget`] initialized with an existing full-canvas snapshot
    /// and active clip stack (used when transparently demoting a GPU canvas to CPU).
    pub(crate) fn new_with_snapshot_and_clips(
        size: Size2D<u32>,
        snapshot: Snapshot,
        clips: &[(Path, Transform2D<f64>, FillRule)],
    ) -> Self {
        let mut target = Self::new(size);
        if !snapshot.size().is_empty() && snapshot.size() == size {
            target.put_image_data(snapshot, Rect::from_size(size));
        }
        for (path, transform, fill_rule) in clips {
            target.push_clip(path, fill_rule.clone(), *transform);
        }
        target
    }

    fn size(&self) -> Size2D<u32> {
        Size2D::new(self.ctx.width(), self.ctx.height()).cast()
    }

    fn is_axis_aligned_viewport_cover(&self, rect: &Rect<f32>, transform: Transform2D<f64>) -> bool {
        if rect.is_empty() {
            return false;
        }
        let is_axis_aligned = (transform.m12 == 0.0 && transform.m21 == 0.0) ||
            (transform.m11 == 0.0 && transform.m22 == 0.0);
        if !is_axis_aligned {
            return false;
        }
        let transformed_rect = transform.outer_transformed_rect(&rect.cast());
        if transformed_rect.is_empty() ||
            !transformed_rect.origin.x.is_finite() ||
            !transformed_rect.origin.y.is_finite() ||
            !transformed_rect.size.width.is_finite() ||
            !transformed_rect.size.height.is_finite()
        {
            return false;
        }
        let viewport: Rect<f64> = Rect::from_size(self.size().cast());
        transformed_rect.contains_rect(&viewport)
    }
}

fn worker_thread_count(size: &Size2D<u16>) -> u16 {
    // TODO: Somewhat arbitrary chosen, should be based on a benchmark,
    // measuring where we start to benefit from multithreading
    const SMALL_CANVAS_SIZE: u32 = 512 * 512;
    // For small sizes single-threaded is better.
    if u32::from(size.width) * u32::from(size.height) < SMALL_CANVAS_SIZE {
        0
    } else {
        // The fallback `3` is the default value from `prefs.rs`
        pref!(thread_pool_canvas_workers).try_into().unwrap_or(3)
    }
}

impl GenericDrawTarget for VelloCPUDrawTarget {
    type SourceSurface = Arc<vello_cpu::Pixmap>;

    fn new(size: Size2D<u32>) -> Self {
        let size = size.cast();
        let settings = RenderSettings {
            num_threads: worker_thread_count(&size),
            ..Default::default()
        };
        let ctx = vello_cpu::RenderContext::new_with(size.width, size.height, settings);
        Self {
            ctx,
            resources: vello_cpu::Resources::new(),
            backing: BackingBuffers::new(size.width, size.height),
            pending_init: TargetInit::Clear(peniko::Color::TRANSPARENT),
            has_scene_draws: false,
            is_opaque: false,
            cached_surface: None,
            scratch_path: kurbo::BezPath::with_capacity(16),
            clips: Vec::new(),
            state: State::Cleared,
        }
    }

    fn clear_to_transparent_black(&mut self) {
        self.cached_surface = None;
        self.ctx.reset();
        self.backing.acquire_writable_discard().fill(0);
        self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
        self.has_scene_draws = false;
        self.is_opaque = false;
        self.clips.clear();
        self.state = State::Cleared;
    }

    fn canvas_store_sizes(
        &self,
        ops: &mut malloc_size_of::MallocSizeOfOps,
    ) -> Option<Vec<CanvasStoreSizesPerType>> {
        Some(vec![CanvasStoreSizesPerType {
            name: "backing-buffer",
            size: self.backing.size_of(ops),
            kind: ReportKind::ExplicitJemallocHeapSize,
        }])
    }

    fn clear_rect(&mut self, rect: &Rect<f32>, transform: Transform2D<f64>) {
        if self.clips.is_empty() && self.is_axis_aligned_viewport_cover(rect, transform) {
            self.cached_surface = None;
            self.ctx.reset();
            self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
            self.has_scene_draws = false;
            self.is_opaque = false;
            if self.state != State::Cleared {
                self.state = State::Drawing;
            }
            return;
        }
        self.ensure_drawing_for_op(CompositionOrBlending::Composition(CompositionStyle::Clear));
        let rect: kurbo::Rect = rect.cast().into();
        let blend_mode = peniko::Compose::Clear;
        self.ctx.set_transform(transform.cast().into());
        self.ctx.push_layer(
            Some(&rect.to_path(0.1)),
            Some(blend_mode.into()),
            None,
            None,
            None,
        );
        self.ctx.pop_layer();
        self.has_scene_draws = true;
    }

    fn copy_surface(
        &mut self,
        surface: Self::SourceSurface,
        source: Rect<i32>,
        destination: Point2D<i32>,
    ) {
        let canvas_size = self.size();
        let canvas = Rect::from_size(canvas_size.to_i32());
        let Some(dest) = Rect::new(destination, source.size).intersection(&canvas) else {
            return;
        };
        let source_origin = source.origin + (dest.origin - destination);
        let dest_u32 = dest.to_u32();
        let full_canvas = dest_u32 == Rect::from_size(canvas_size);
        self.cached_surface = None;
        if full_canvas {
            if self.state == State::Drawing {
                self.ctx.reset();
                self.restore_clips_after_reset();
                self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
                self.has_scene_draws = false;
            }
        } else {
            self.render_to_front();
        }
        let buf = if full_canvas {
            self.backing.acquire_writable_discard()
        } else {
            self.backing.acquire_writable_preserve()
        };
        pixels::copy_rgba8_image(
            Size2D::new(surface.width(), surface.height()).cast(),
            Rect::new(source_origin, dest.size).to_u32(),
            surface.data_as_u8_slice(),
            canvas_size,
            dest_u32,
            buf,
        );
        if full_canvas {
            self.is_opaque = !surface.may_have_transparency();
        } else if surface.may_have_transparency() {
            self.is_opaque = false;
        }
        self.state = State::Rendered;
    }

    fn put_image_data(&mut self, mut snapshot: Snapshot, rect: Rect<u32>) {
        assert_eq!(rect.size, snapshot.size());
        let canvas_size = self.size();
        let canvas = Rect::from_size(canvas_size.to_i32());
        let dest_i32 = Rect::new(rect.origin.to_i32(), rect.size.to_i32());
        let Some(dest) = dest_i32.intersection(&canvas) else {
            return;
        };
        let dest_u32 = dest.to_u32();
        let src_origin = Point2D::new(
            (dest.origin.x - rect.origin.x as i32) as u32,
            (dest.origin.y - rect.origin.y as i32) as u32,
        );

        let full_canvas = dest_u32 == Rect::from_size(canvas_size) &&
            src_origin == Point2D::zero() &&
            snapshot.size() == canvas_size;

        self.cached_surface = None;

        if full_canvas &&
            !snapshot.is_owned() &&
            snapshot.format() == SnapshotPixelFormat::RGBA
        {
            if self.state == State::Drawing {
                self.ctx.reset();
                self.restore_clips_after_reset();
                self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
                self.has_scene_draws = false;
            }
            let buf = self.backing.acquire_writable_discard();
            buf.copy_from_slice(snapshot.as_raw_bytes());
            self.is_opaque = match snapshot.alpha_mode() {
                SnapshotAlphaMode::Opaque => true,
                SnapshotAlphaMode::AsOpaque { premultiplied: true } |
                SnapshotAlphaMode::Transparent { premultiplied: true } => false,
                SnapshotAlphaMode::AsOpaque { premultiplied: false } |
                SnapshotAlphaMode::Transparent { premultiplied: false } => {
                    pixels::rgba8_premultiply_inplace(buf)
                },
            };
            self.state = State::Rendered;
            return;
        }

        let may_have_transparency = snapshot.alpha_mode() != SnapshotAlphaMode::Opaque;
        snapshot.transform(
            SnapshotAlphaMode::Transparent {
                premultiplied: true,
            },
            SnapshotPixelFormat::RGBA,
        );

        if full_canvas {
            if self.state == State::Drawing {
                self.ctx.reset();
                self.restore_clips_after_reset();
                self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
                self.has_scene_draws = false;
            }
            if snapshot.is_owned() {
                self.backing.replace_with_owned(snapshot.into());
            } else {
                let buf = self.backing.acquire_writable_discard();
                buf.copy_from_slice(snapshot.as_raw_bytes());
            }
            self.is_opaque = !may_have_transparency;
            self.state = State::Rendered;
            return;
        }

        self.render_to_front();
        let buf = self.backing.acquire_writable_preserve();
        pixels::copy_rgba8_image(
            snapshot.size(),
            Rect::new(src_origin, dest_u32.size),
            snapshot.as_raw_bytes(),
            canvas_size,
            dest_u32,
            buf,
        );
        if may_have_transparency {
            self.is_opaque = false;
        }
        self.state = State::Rendered;
    }

    fn create_similar_draw_target(&self, size: &Size2D<i32>) -> Self {
        Self::new(size.cast())
    }

    fn draw_surface(
        &mut self,
        surface: Self::SourceSurface,
        dest: Rect<f64>,
        source: Rect<f64>,
        filter: Filter,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        let is_1to1_axis_aligned = transform.m11 == 1.0 &&
            transform.m22 == 1.0 &&
            transform.m12 == 0.0 &&
            transform.m21 == 0.0 &&
            transform.m31.fract() == 0.0 &&
            transform.m32.fract() == 0.0 &&
            dest.origin.x.fract() == 0.0 &&
            dest.origin.y.fract() == 0.0 &&
            dest.size == source.size &&
            source.origin == Point2D::zero();

        // Direct pixel copy fast path for 1:1 unscaled full-canvas blits onto a cleared canvas
        // or under `Copy` compositing, bypassing Vello rasterization completely.
        if is_1to1_axis_aligned &&
            self.clips.is_empty() &&
            composition_options.alpha == 1.0 &&
            ((self.state == State::Cleared &&
                composition_options.composition_operation ==
                    CompositionOrBlending::Composition(CompositionStyle::SourceOver)) ||
                composition_options.composition_operation ==
                    CompositionOrBlending::Composition(CompositionStyle::Copy))
        {
            let dx = (dest.origin.x + transform.m31) as i32;
            let dy = (dest.origin.y + transform.m32) as i32;
            let canvas_size = self.size();
            let surf_size = Size2D::new(u32::from(surface.width()), u32::from(surface.height()));
            if dx == 0 && dy == 0 && surf_size == canvas_size {
                self.cached_surface = None;
                if self.state == State::Drawing {
                    self.ctx.reset();
                    self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
                    self.has_scene_draws = false;
                }
                let buf = self.backing.acquire_writable_discard();
                buf.copy_from_slice(surface.data_as_u8_slice());
                self.is_opaque = !surface.may_have_transparency();
                self.state = State::Rendered;
                return;
            }
        }

        self.ensure_drawing_for_op(composition_options.composition_operation);
        let quality = if is_1to1_axis_aligned {
            // At exact 1:1 integer pixel alignment, nearest-neighbor samples exact pixel centers
            // (bit-identical to bilinear) and hits vello_cpu's fast `PlainNNImagePainter`.
            peniko::ImageQuality::Low
        } else {
            filter.convert()
        };
        self.with_composition(composition_options.composition_operation, move |self_| {
            self_.ctx.set_transform(transform.cast().into());
            self_.ctx.set_paint(vello_cpu::Image {
                image: vello_cpu::ImageSource::Pixmap(surface),
                sampler: peniko::ImageSampler {
                    x_extend: peniko::Extend::Pad,
                    y_extend: peniko::Extend::Pad,
                    quality,
                    alpha: composition_options.alpha as f32,
                },
            });
            self_.ctx.set_paint_transform(
                kurbo::Affine::translate((dest.origin.x, dest.origin.y)).pre_scale_non_uniform(
                    dest.size.width / source.size.width,
                    dest.size.height / source.size.height,
                ),
            );
            self_.ctx.fill_rect(&dest.into());
            self_.ctx.reset_paint_transform();
            self_.has_scene_draws = true;
        })
    }

    fn draw_surface_with_shadow(
        &self,
        _surface: Self::SourceSurface,
        _dest: &Point2D<f32>,
        _shadow_options: ShadowOptions,
        _composition_options: CompositionOptions,
    ) {
        log::warn!("no support for drawing shadows");
        /*
        We will need to do some changes to support drawing shadows with vello, as current abstraction is made for azure.
        In vello we do not need new draw target (we will use layers) and we need to pass whole rect.
        offsets will be applied to rect directly. shadow blur will be passed directly to let backend do transforms.
        */
        // self_.scene.draw_blurred_rounded_rect(self_.transform, rect, color, 0.0, sigma);
    }

    fn fill(
        &mut self,
        path: &Path,
        fill_rule: FillRule,
        style: FillOrStrokeStyle,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        self.ensure_drawing_for_op(composition_options.composition_operation);
        let is_even_odd = matches!(fill_rule, FillRule::Evenodd);
        self.with_composition(composition_options.composition_operation, |self_| {
            self_.ctx.set_transform(transform.cast().into());
            if is_even_odd {
                self_.ctx.set_fill_rule(peniko::Fill::EvenOdd);
            }
            self_.ctx.set_paint(paint(style, composition_options.alpha));
            self_.ctx.fill_path(path.as_bez_path());
            self_.has_scene_draws = true;
        });
        if is_even_odd {
            self.ctx.set_fill_rule(peniko::Fill::NonZero);
        }
    }

    fn fill_text(
        &mut self,
        text_runs: Vec<TextRun>,
        style: FillOrStrokeStyle,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        self.ensure_drawing_for_op(composition_options.composition_operation);
        self.ctx.set_paint(paint(style, composition_options.alpha));
        self.ctx.set_transform(transform.cast().into());
        self.with_composition(composition_options.composition_operation, |self_| {
            for text_run in text_runs.iter() {
                SHARED_FONT_CACHE.with(|font_cache| {
                    let identifier = &text_run.font.identifier;
                    if !font_cache.borrow().contains_key(identifier) {
                        let Some(font_data_and_index) = text_run.font.font_data_and_index() else {
                            return;
                        };
                        let font = font_data_and_index.convert();
                        font_cache.borrow_mut().insert(identifier.clone(), font);
                    }

                    let font_cache = font_cache.borrow();
                    let Some(font) = font_cache.get(identifier) else {
                        return;
                    };
                    if let Err(error) = self_
                        .ctx
                        .glyph_run(&mut self_.resources, font)
                        .font_size(text_run.pt_size)
                        .fill_glyphs(text_run.glyphs_and_positions.iter().map(
                            |glyph_and_position| vello_cpu::Glyph {
                                id: glyph_and_position.id,
                                x: glyph_and_position.point.x,
                                y: glyph_and_position.point.y,
                            },
                        ))
                    {
                        log::warn!("Failed to render glyph on fillText: {error:?}");
                    };
                });
            }
            self_.has_scene_draws = true;
        })
    }

    fn fill_rect(
        &mut self,
        rect: &Rect<f32>,
        style: FillOrStrokeStyle,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        // Fast path: opaque full-viewport solid `fillRect` (or any solid `fillRect` under `Copy`)
        // discards the previous frame and records `TargetInit::Clear(color)` without cloning
        // `backing.front` or emitting a full-screen background image draw call.
        if self.clips.is_empty() &&
            self.is_axis_aligned_viewport_cover(rect, transform) &&
            let FillOrStrokeStyle::Color(absolute_color) = &style
        {
            let mut color: peniko::Color = (*absolute_color).convert();
            if composition_options.alpha != 1.0 {
                color = color.multiply_alpha(composition_options.alpha as f32);
            }
            let overwrites_all = match composition_options.composition_operation {
                CompositionOrBlending::Composition(CompositionStyle::Copy) => true,
                CompositionOrBlending::Composition(CompositionStyle::SourceOver) => {
                    color.components[3] >= 1.0
                },
                _ => false,
            };
            if overwrites_all {
                self.cached_surface = None;
                self.ctx.reset();
                self.has_scene_draws = false;
                if color.components[3] <= 0.0 {
                    self.pending_init = TargetInit::Clear(peniko::Color::TRANSPARENT);
                    self.is_opaque = false;
                    if self.state != State::Cleared {
                        self.state = State::Drawing;
                    }
                } else {
                    self.pending_init = TargetInit::Clear(color);
                    self.is_opaque = color.components[3] >= 1.0;
                    self.state = State::Drawing;
                }
                return;
            }
        }

        self.ensure_drawing_for_op(composition_options.composition_operation);
        self.with_composition(composition_options.composition_operation, |self_| {
            self_.ctx.set_transform(transform.cast().into());
            self_.ctx.set_paint(paint(style, composition_options.alpha));
            self_.ctx.fill_rect(&rect.cast().into());
            self_.has_scene_draws = true;
        })
    }

    fn get_size(&self) -> Size2D<i32> {
        self.size().cast()
    }

    fn pop_clip(&mut self) {
        if self.clips.pop().is_some() {
            self.ctx.pop_layer();
        }
    }

    fn push_clip(&mut self, path: &Path, fill_rule: FillRule, transform: Transform2D<f64>) {
        let affine = transform.cast().into();
        let fill_rule = fill_rule.convert();
        self.ctx.set_transform(affine);
        self.ctx.set_fill_rule(fill_rule);
        self.ctx.push_clip_layer(path.as_bez_path());
        self.clips.push((path.clone(), affine, fill_rule));
        self.ctx.set_fill_rule(peniko::Fill::NonZero);
    }

    fn push_clip_rect(&mut self, rect: &Rect<i32>) {
        let mut path = Path::new();
        let rect = rect.cast();
        path.rect(
            rect.origin.x,
            rect.origin.y,
            rect.size.width,
            rect.size.height,
        );
        self.push_clip(&path, FillRule::Nonzero, Transform2D::identity());
    }

    fn stroke(
        &mut self,
        path: &Path,
        style: FillOrStrokeStyle,
        line_options: LineOptions,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        self.ensure_drawing_for_op(composition_options.composition_operation);

        // Fast path for single straight line segments (`MoveTo` + `LineTo`) with `Butt` or
        // `Square` caps and no dash pattern (hot path of MotionMark `Canvas Lines`): expand
        // directly to a 4-vertex quad (or axis-aligned `fill_rect`), bypassing `kurbo::stroke_with`
        // and avoiding `kurbo::Stroke` state/task cloning.
        let elements = path.as_bez_path().elements();
        if line_options.dash.is_empty() &&
            matches!(
                line_options.cap_style,
                LineCapStyle::Butt | LineCapStyle::Square
            ) &&
            line_options.width > 0.0 &&
            line_options.width.is_finite() &&
            let [kurbo::PathEl::MoveTo(p0), kurbo::PathEl::LineTo(p1)] = elements
        {
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let len_sq = dx * dx + dy * dy;
            if len_sq > 1e-18 && len_sq.is_finite() {
                let hw = 0.5 * line_options.width;
                let cap_ext = if line_options.cap_style == LineCapStyle::Square {
                    hw
                } else {
                    0.0
                };
                self.with_composition(composition_options.composition_operation, |self_| {
                    self_.ctx.set_transform(transform.cast().into());
                    self_.ctx.set_paint(paint(style, composition_options.alpha));
                    if dy == 0.0 {
                        let rect = kurbo::Rect::new(
                            p0.x.min(p1.x) - cap_ext,
                            p0.y - hw,
                            p0.x.max(p1.x) + cap_ext,
                            p0.y + hw,
                        );
                        self_.ctx.fill_rect(&rect);
                    } else if dx == 0.0 {
                        let rect = kurbo::Rect::new(
                            p0.x - hw,
                            p0.y.min(p1.y) - cap_ext,
                            p0.x + hw,
                            p0.y.max(p1.y) + cap_ext,
                        );
                        self_.ctx.fill_rect(&rect);
                    } else {
                        let inv_len = len_sq.sqrt().recip();
                        let tx = dx * inv_len;
                        let ty = dy * inv_len;
                        let nx = -ty * hw;
                        let ny = tx * hw;
                        let ax = p0.x - tx * cap_ext;
                        let ay = p0.y - ty * cap_ext;
                        let bx = p1.x + tx * cap_ext;
                        let by = p1.y + ty * cap_ext;
                        self_.scratch_path.truncate(0);
                        self_
                            .scratch_path
                            .push(kurbo::PathEl::MoveTo(kurbo::Point::new(ax + nx, ay + ny)));
                        self_
                            .scratch_path
                            .push(kurbo::PathEl::LineTo(kurbo::Point::new(bx + nx, by + ny)));
                        self_
                            .scratch_path
                            .push(kurbo::PathEl::LineTo(kurbo::Point::new(bx - nx, by - ny)));
                        self_
                            .scratch_path
                            .push(kurbo::PathEl::LineTo(kurbo::Point::new(ax - nx, ay - ny)));
                        self_.scratch_path.push(kurbo::PathEl::ClosePath);
                        self_.ctx.fill_path(&self_.scratch_path);
                    }
                    self_.has_scene_draws = true;
                });
                return;
            }
        }

        // Fast path for stroked circular arcs (hot path of MotionMark `Canvas Arcs`): expand
        // analytically into two concentric circular arcs + caps in `scratch_path` and call
        // `ctx.fill_path`, completely bypassing `kurbo::stroke_with`'s Euler-spiral offset solver.
        if line_options.dash.is_empty() &&
            line_options.width > 0.0 &&
            line_options.width.is_finite() &&
            let Some(SimplePathHint::CircularArc {
                cx,
                cy,
                radius,
                start_angle,
                sweep,
            }) = path.simple_hint()
        {
            let hw = 0.5 * line_options.width;
            let abs_sweep = sweep.abs();
            let is_full_circle = abs_sweep >= TAU - 1e-6;
            if is_full_circle || (abs_sweep > 1e-4 && radius > hw + 1e-4) {
                self.with_composition(composition_options.composition_operation, |self_| {
                    self_.ctx.set_transform(transform.cast().into());
                    self_.ctx.set_paint(paint(style, composition_options.alpha));
                    build_stroked_circular_arc_path(
                        &mut self_.scratch_path,
                        cx,
                        cy,
                        radius,
                        start_angle,
                        sweep,
                        hw,
                        line_options.cap_style,
                    );
                    self_.ctx.fill_path(&self_.scratch_path);
                    self_.has_scene_draws = true;
                });
                return;
            }
        }

        // `vello_common::flatten::stroke` computes flattening tolerance as
        // `0.25 / max(|m11|, |m22|, 1.0)` before calling `kurbo::stroke_with`.
        let stroke_tol = 0.25 / transform.m11.abs().max(transform.m22.abs()).max(1.0);
        let sanitized = sanitize_collinear_degenerate_beziers(path.as_bez_path(), stroke_tol);
        self.with_composition(composition_options.composition_operation, |self_| {
            self_.ctx.set_transform(transform.cast().into());
            self_.ctx.set_paint(paint(style, composition_options.alpha));
            self_.ctx.set_stroke(line_options.convert());
            self_.ctx.stroke_path(sanitized.as_ref());
            self_.has_scene_draws = true;
        })
    }

    fn stroke_text(
        &mut self,
        text_runs: Vec<TextRun>,
        style: FillOrStrokeStyle,
        line_options: LineOptions,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        self.ensure_drawing_for_op(composition_options.composition_operation);
        self.ctx.set_paint(paint(style, composition_options.alpha));
        self.ctx.set_stroke(line_options.convert());
        self.ctx.set_transform(transform.cast().into());
        self.with_composition(composition_options.composition_operation, |self_| {
            for text_run in text_runs.iter() {
                SHARED_FONT_CACHE.with(|font_cache| {
                    let identifier = &text_run.font.identifier;
                    if !font_cache.borrow().contains_key(identifier) {
                        let Some(font_data_and_index) = text_run.font.font_data_and_index() else {
                            return;
                        };
                        let font = font_data_and_index.convert();
                        font_cache.borrow_mut().insert(identifier.clone(), font);
                    }

                    let font_cache = font_cache.borrow();
                    let Some(font) = font_cache.get(identifier) else {
                        return;
                    };
                    if let Err(error) = self_
                        .ctx
                        .glyph_run(&mut self_.resources, font)
                        .font_size(text_run.pt_size)
                        .stroke_glyphs(text_run.glyphs_and_positions.iter().map(
                            |glyph_and_position| vello_cpu::Glyph {
                                id: glyph_and_position.id,
                                x: glyph_and_position.point.x,
                                y: glyph_and_position.point.y,
                            },
                        ))
                    {
                        log::warn!("Failed to render glyph on strokeText: {error:?}");
                    };
                });
            }
            self_.has_scene_draws = true;
        })
    }

    fn stroke_rect(
        &mut self,
        rect: &Rect<f32>,
        style: FillOrStrokeStyle,
        line_options: LineOptions,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        self.ensure_drawing_for_op(composition_options.composition_operation);
        self.with_composition(composition_options.composition_operation, |self_| {
            self_.ctx.set_transform(transform.cast().into());
            self_.ctx.set_paint(paint(style, composition_options.alpha));
            self_.ctx.set_stroke(line_options.convert());
            self_.ctx.stroke_rect(&rect.cast().into());
            self_.has_scene_draws = true;
        })
    }

    fn image_descriptor_and_serializable_data(
        &mut self,
    ) -> (ImageDescriptor, SerializableImageData) {
        self.render_to_front();
        let mut flags = ImageDescriptorFlags::empty();
        if self.is_opaque {
            flags.insert(ImageDescriptorFlags::IS_OPAQUE);
        }
        let image_desc = ImageDescriptor {
            format: webrender_api::ImageFormat::RGBA8,
            size: self.size().cast().cast_unit(),
            stride: None,
            offset: 0,
            flags,
        };
        let data = SerializableImageData::Raw(GenericSharedMemory::from_arc_vec(
            self.backing.clone_arc(),
        ));
        (image_desc, data)
    }

    fn snapshot(&mut self) -> pixels::Snapshot {
        self.snapshot_rect(None)
    }

    fn snapshot_rect(&mut self, rect: Option<Rect<u32>>) -> pixels::Snapshot {
        let canvas_size = self.size();
        let alpha_mode = SnapshotAlphaMode::Transparent {
            premultiplied: true,
        };
        let Some(read_rect) = rect else {
            if self.state == State::Cleared {
                return Snapshot::cleared(canvas_size);
            }
            return Snapshot::from_vec(
                canvas_size,
                SnapshotPixelFormat::RGBA,
                alpha_mode,
                self.pixmap().to_vec(),
            );
        };
        let canvas_rect = Rect::from_size(canvas_size);
        let Some(clipped) = canvas_rect.intersection(&read_rect) else {
            return Snapshot::empty();
        };
        if clipped.is_empty() {
            return Snapshot::empty();
        }
        if self.state == State::Cleared {
            return Snapshot::cleared(clipped.size);
        }
        let bytes = self.pixmap();
        let data = if clipped == canvas_rect {
            bytes.to_vec()
        } else {
            pixels::rgba8_get_rect(bytes, canvas_size, clipped).into_owned()
        };
        Snapshot::from_vec(clipped.size, SnapshotPixelFormat::RGBA, alpha_mode, data)
    }

    fn surface(&mut self) -> Self::SourceSurface {
        self.render_to_front();
        if let Some(ref cached) = self.cached_surface {
            return Arc::clone(cached);
        }
        let mut bytes = self.backing.as_slice().to_vec();
        if !bytes.capacity().is_multiple_of(4) {
            bytes.shrink_to_fit();
        }
        let pixmap = Arc::new(vello_cpu::Pixmap::from_parts(
            bytes,
            self.ctx.width(),
            self.ctx.height(),
            vello_cpu::PixelMetadata::new(
                peniko::ImageAlphaType::AlphaPremultiplied,
                !self.is_opaque,
            ),
        ));
        self.cached_surface = Some(Arc::clone(&pixmap));
        pixmap
    }

    fn create_source_surface_from_data(&self, data: Snapshot) -> Option<Self::SourceSurface> {
        Some(snapshot_as_pixmap_cached(data))
    }
}

fn push_full_circle_cubics(
    out: &mut kurbo::BezPath,
    cx: f64,
    cy: f64,
    radius: f64,
    counterclockwise: bool,
) {
    let dir = if counterclockwise { -1.0 } else { 1.0 };
    let k = radius * CIRCLE_KAPPA;
    let dy = dir * radius;
    let ky = dir * k;
    out.push(kurbo::PathEl::MoveTo(kurbo::Point::new(cx + radius, cy)));
    out.push(kurbo::PathEl::CurveTo(
        kurbo::Point::new(cx + radius, cy + ky),
        kurbo::Point::new(cx + k, cy + dy),
        kurbo::Point::new(cx, cy + dy),
    ));
    out.push(kurbo::PathEl::CurveTo(
        kurbo::Point::new(cx - k, cy + dy),
        kurbo::Point::new(cx - radius, cy + ky),
        kurbo::Point::new(cx - radius, cy),
    ));
    out.push(kurbo::PathEl::CurveTo(
        kurbo::Point::new(cx - radius, cy - ky),
        kurbo::Point::new(cx - k, cy - dy),
        kurbo::Point::new(cx, cy - dy),
    ));
    out.push(kurbo::PathEl::CurveTo(
        kurbo::Point::new(cx + k, cy - dy),
        kurbo::Point::new(cx + radius, cy - ky),
        kurbo::Point::new(cx + radius, cy),
    ));
    out.push(kurbo::PathEl::ClosePath);
}

fn push_partial_arc_cubics(
    out: &mut kurbo::BezPath,
    cx: f64,
    cy: f64,
    radius: f64,
    start_angle: f64,
    sweep: f64,
    emit_move_to: bool,
) {
    let abs_sweep = sweep.abs();
    let n_quad = (abs_sweep / FRAC_PI_2).ceil().max(1.0);
    let n = if radius <= 366.0 {
        n_quad as usize
    } else {
        let n_err = ((radius / 0.1) * 1.1163).powf(1.0 / 6.0);
        let n_tol = (n_err * abs_sweep * (1.0 / TAU)).ceil();
        n_quad.max(n_tol) as usize
    };
    let angle_step = sweep / (n as f64);
    let arm_len = (4.0 / 3.0) * (0.25 * angle_step).tan();
    let (sin0, cos0) = start_angle.sin_cos();
    let (sin_step, cos_step) = angle_step.sin_cos();

    let mut ux = radius * cos0;
    let mut uy = radius * sin0;
    if emit_move_to {
        out.push(kurbo::PathEl::MoveTo(kurbo::Point::new(cx + ux, cy + uy)));
    }
    for _ in 0..n {
        let nx = ux * cos_step - uy * sin_step;
        let ny = ux * sin_step + uy * cos_step;
        out.push(kurbo::PathEl::CurveTo(
            kurbo::Point::new(cx + ux - arm_len * uy, cy + uy + arm_len * ux),
            kurbo::Point::new(cx + nx + arm_len * ny, cy + ny - arm_len * nx),
            kurbo::Point::new(cx + nx, cy + ny),
        ));
        ux = nx;
        uy = ny;
    }
}

fn push_round_semicircle_cap(
    out: &mut kurbo::BezPath,
    mid_x: f64,
    mid_y: f64,
    ux: f64,
    uy: f64,
    vx: f64,
    vy: f64,
) {
    let kux = ux * CIRCLE_KAPPA;
    let kuy = uy * CIRCLE_KAPPA;
    let kvx = vx * CIRCLE_KAPPA;
    let kvy = vy * CIRCLE_KAPPA;
    out.push(kurbo::PathEl::CurveTo(
        kurbo::Point::new(mid_x + ux + kvx, mid_y + uy + kvy),
        kurbo::Point::new(mid_x + vx + kux, mid_y + vy + kuy),
        kurbo::Point::new(mid_x + vx, mid_y + vy),
    ));
    out.push(kurbo::PathEl::CurveTo(
        kurbo::Point::new(mid_x + vx - kux, mid_y + vy - kuy),
        kurbo::Point::new(mid_x - ux + kvx, mid_y - uy + kvy),
        kurbo::Point::new(mid_x - ux, mid_y - uy),
    ));
}

/// Solve `c0 + c1*t + c2*t^2 = 0` for real roots in ascending order, mirroring
/// `kurbo::common::solve_quadratic`.
fn solve_quadratic_roots(c0: f64, c1: f64, c2: f64) -> ([f64; 2], usize) {
    let mut out = [0.0; 2];
    let sc0 = c0 * c2.recip();
    let sc1 = c1 * c2.recip();
    if !sc0.is_finite() || !sc1.is_finite() {
        let root = -c0 / c1;
        if root.is_finite() {
            out[0] = root;
            return (out, 1);
        }
        return (out, 0);
    }
    let arg = sc1 * sc1 - 4.0 * sc0;
    let root1 = if !arg.is_finite() {
        -sc1
    } else if arg < 0.0 {
        return (out, 0);
    } else if arg == 0.0 {
        out[0] = -0.5 * sc1;
        return (out, 1);
    } else {
        -0.5 * (sc1 + arg.sqrt().copysign(sc1))
    };
    let root2 = sc0 / root1;
    if root2.is_finite() {
        if root2 > root1 {
            out[0] = root1;
            out[1] = root2;
        } else {
            out[0] = root2;
            out[1] = root1;
        }
        (out, 2)
    } else {
        out[0] = root1;
        (out, 1)
    }
}

/// Robust endpoint tangents for a cubic Bézier matching `kurbo::PathSeg::Cubic::tangents`.
#[inline]
fn cubic_endpoint_tangents(c: kurbo::CubicBez) -> (kurbo::Vec2, kurbo::Vec2) {
    const EPS: f64 = 1e-12;
    let d01 = c.p1 - c.p0;
    let d0 = if d01.hypot2() > EPS {
        d01
    } else {
        let d02 = c.p2 - c.p0;
        if d02.hypot2() > EPS {
            d02
        } else {
            c.p3 - c.p0
        }
    };
    let d23 = c.p3 - c.p2;
    let d1 = if d23.hypot2() > EPS {
        d23
    } else {
        let d13 = c.p3 - c.p1;
        if d13.hypot2() > EPS {
            d13
        } else {
            c.p3 - c.p0
        }
    };
    (d0, d1)
}

/// Inspect a cubic Bézier (or raised quadratic) for the `kurbo::stroke::do_linear` zero-tangent
/// `NaN` hazard (e.g. collinear `p = [a, b, a, b]` stationary inflections where `solve_quadratic`
/// emits two nearly-identical roots around `t = 0.5` whose evaluated points coincide in `f64`,
/// causing `tan = p(t2) - p(t1) == (0, 0)` -> `0.5 * width / 0.0 * 0.0 = NaN` and causing
/// `vello_common::flatten` to drop the entire multi-segment stroked path).
///
/// Returns `None` if the curve is safe for `kurbo::stroke_with` as-is (preserving exact Nehab
/// round turnaround caps on safe reversing collinear curves), or `Some((pts, count))` with up to
/// 3 deduplicated `LineTo` endpoints covering the exact linear excursion without zero-length
/// tangents.
fn sanitize_collinear_cubic_if_hazardous(
    c: kurbo::CubicBez,
    tolerance: f64,
) -> Option<([kurbo::Point; 3], usize)> {
    let chord = c.p3 - c.p0;
    let mut chord_ref = chord;
    let mut chord_ref_hypot2 = chord_ref.hypot2();
    let d01 = c.p1 - c.p0;
    if d01.hypot2() > chord_ref_hypot2 {
        chord_ref = d01;
        chord_ref_hypot2 = chord_ref.hypot2();
    }
    let d23 = c.p3 - c.p2;
    if d23.hypot2() > chord_ref_hypot2 {
        chord_ref = d23;
        chord_ref_hypot2 = chord_ref.hypot2();
    }
    if !(chord_ref_hypot2 > 0.0 && chord_ref_hypot2.is_finite()) {
        return None;
    }

    let s0 = c.p0.to_vec2().dot(chord_ref);
    let s1 = c.p1.to_vec2().dot(chord_ref);
    let s2 = c.p2.to_vec2().dot(chord_ref);
    let s3 = c.p3.to_vec2().dot(chord_ref);
    const ENDPOINT_D: f64 = 0.01;
    let maybe_cusp = s3 <= s0 ||
        s1 > s2 ||
        s1 < s0 + ENDPOINT_D * (s3 - s0) ||
        s2 > s3 - ENDPOINT_D * (s3 - s0);
    if !maybe_cusp {
        return None;
    }

    // Use a slight safety margin (1.05x) around `kurbo`'s collinearity threshold so boundary
    // floating-point differences never slip through into `do_linear`.
    let x01 = d01.cross(chord_ref);
    let x23 = d23.cross(chord_ref);
    let x03 = chord.cross(chord_ref);
    let tol = tolerance.max(1e-6) * 1.05;
    let thresh = tol * tol * chord_ref_hypot2;
    if !(x01 * x01 < thresh && x23 * x23 < thresh && x03 * x03 < thresh) {
        return None;
    }

    let c0 = s1 - s0;
    let c1 = 2.0 * s2 - 4.0 * s1 + 2.0 * s0;
    let c2 = s3 - 3.0 * s2 + 3.0 * s1 - s0;
    let (roots, root_count) = solve_quadratic_roots(c0, c1, c2);

    let ref_vec = chord_ref / chord_ref_hypot2;
    let ref_pt = c.p0.midpoint(c.p3) - 0.5 * (s0 + s3) * ref_vec;
    let eval_pt = |t: f64| -> kurbo::Point {
        let mt = 1.0 - t;
        let z = mt * (mt * mt * s0 + 3.0 * t * (mt * s1 + t * s2)) + t * t * t * s3;
        ref_pt + z * ref_vec
    };

    const ROOT_EPS: f64 = 1e-6;
    let mut interior_roots = [0.0; 2];
    let mut interior_count = 0usize;
    for &t in &roots[..root_count] {
        if t > ROOT_EPS && t < 1.0 - ROOT_EPS {
            interior_roots[interior_count] = t;
            interior_count += 1;
        }
    }

    let mut raw_pts = [kurbo::Point::ZERO; 4];
    let mut raw_len = 0usize;
    raw_pts[raw_len] = c.p0;
    raw_len += 1;
    for &t in &interior_roots[..interior_count] {
        raw_pts[raw_len] = eval_pt(t);
        raw_len += 1;
    }
    raw_pts[raw_len] = c.p3;
    raw_len += 1;

    let mut hazardous = interior_count == 2 && (interior_roots[1] - interior_roots[0]).abs() < 1e-4;
    if !hazardous {
        for pair in raw_pts[..raw_len].windows(2) {
            if (pair[1] - pair[0]).hypot2() <= 1e-12 {
                hazardous = true;
                break;
            }
        }
    }
    if !hazardous {
        let (tan0, tan1) = cubic_endpoint_tangents(c);
        if tan0.hypot2() <= 1e-12 || tan1.hypot2() <= 1e-12 {
            hazardous = true;
        }
    }
    if !hazardous {
        return None;
    }

    // Deduplicate consecutive coincident waypoints (`<= 1e-6` px) and collapse monotonic
    // stationary inflection points (`p = [a, b, a, b]`) into a single exact `LineTo(p3)`.
    let mut dedup = [kurbo::Point::ZERO; 4];
    dedup[0] = c.p0;
    let mut dedup_len = 1usize;
    for &pt in &raw_pts[1..raw_len] {
        if (pt - dedup[dedup_len - 1]).hypot2() > 1e-12 {
            dedup[dedup_len] = pt;
            dedup_len += 1;
        }
    }
    let mut out = [kurbo::Point::ZERO; 3];
    let mut out_len = 0usize;
    let mut prev = dedup[0];
    let mut idx = 1usize;
    while idx < dedup_len {
        let pt = dedup[idx];
        if idx + 1 < dedup_len {
            let next = dedup[idx + 1];
            if (pt - prev).dot(next - pt) > 0.0 {
                idx += 1;
                continue;
            }
        }
        if (pt - prev).hypot2() > 1e-12 {
            out[out_len] = pt;
            out_len += 1;
            prev = pt;
        }
        idx += 1;
    }
    Some((out, out_len))
}

/// Zero-allocation-on-clean-paths sanitizer for stroked paths that prevents
/// `kurbo::stroke::do_linear` from emitting `NaN` on collinear degenerate cubics/quadratics.
fn sanitize_collinear_degenerate_beziers(
    path: &kurbo::BezPath,
    tolerance: f64,
) -> Cow<'_, kurbo::BezPath> {
    let elements = path.elements();
    let mut cur: Option<kurbo::Point> = None;
    let mut subpath_start: Option<kurbo::Point> = None;
    let mut needs_sanitize = false;
    for &el in elements {
        match el {
            kurbo::PathEl::MoveTo(p) => {
                subpath_start = Some(p);
                cur = Some(p);
            },
            kurbo::PathEl::LineTo(p) => {
                if subpath_start.is_none() {
                    subpath_start = Some(p);
                }
                cur = Some(p);
            },
            kurbo::PathEl::QuadTo(p1, p2) => {
                if let Some(p0) = cur &&
                    (p1 != p0 || p2 != p0) &&
                    sanitize_collinear_cubic_if_hazardous(
                        kurbo::QuadBez::new(p0, p1, p2).raise(),
                        tolerance,
                    )
                    .is_some()
                {
                    needs_sanitize = true;
                    break;
                }
                cur = Some(p2);
            },
            kurbo::PathEl::CurveTo(p1, p2, p3) => {
                if let Some(p0) = cur &&
                    (p1 != p0 || p2 != p0 || p3 != p0) &&
                    sanitize_collinear_cubic_if_hazardous(
                        kurbo::CubicBez::new(p0, p1, p2, p3),
                        tolerance,
                    )
                    .is_some()
                {
                    needs_sanitize = true;
                    break;
                }
                cur = Some(p3);
            },
            kurbo::PathEl::ClosePath => {
                cur = subpath_start;
            },
        }
    }

    if !needs_sanitize {
        return Cow::Borrowed(path);
    }

    let mut out = kurbo::BezPath::with_capacity(elements.len() + 4);
    let mut cur: Option<kurbo::Point> = None;
    let mut subpath_start: Option<kurbo::Point> = None;
    for &el in elements {
        match el {
            kurbo::PathEl::MoveTo(p) => {
                subpath_start = Some(p);
                cur = Some(p);
                out.push(el);
            },
            kurbo::PathEl::LineTo(p) => {
                if subpath_start.is_none() {
                    subpath_start = Some(p);
                }
                cur = Some(p);
                out.push(el);
            },
            kurbo::PathEl::QuadTo(p1, p2) => {
                if let Some(p0) = cur &&
                    (p1 != p0 || p2 != p0) &&
                    let Some((pts, len)) = sanitize_collinear_cubic_if_hazardous(
                        kurbo::QuadBez::new(p0, p1, p2).raise(),
                        tolerance,
                    )
                {
                    if len == 0 {
                        out.push(kurbo::PathEl::LineTo(p2));
                    } else {
                        for &pt in &pts[..len] {
                            out.push(kurbo::PathEl::LineTo(pt));
                        }
                    }
                } else {
                    out.push(el);
                }
                cur = Some(p2);
            },
            kurbo::PathEl::CurveTo(p1, p2, p3) => {
                if let Some(p0) = cur &&
                    (p1 != p0 || p2 != p0 || p3 != p0) &&
                    let Some((pts, len)) = sanitize_collinear_cubic_if_hazardous(
                        kurbo::CubicBez::new(p0, p1, p2, p3),
                        tolerance,
                    )
                {
                    if len == 0 {
                        out.push(kurbo::PathEl::LineTo(p3));
                    } else {
                        for &pt in &pts[..len] {
                            out.push(kurbo::PathEl::LineTo(pt));
                        }
                    }
                } else {
                    out.push(el);
                }
                cur = Some(p3);
            },
            kurbo::PathEl::ClosePath => {
                cur = subpath_start;
                out.push(el);
            },
        }
    }
    Cow::Owned(out)
}

fn build_stroked_circular_arc_path(
    out: &mut kurbo::BezPath,
    cx: f64,
    cy: f64,
    radius: f64,
    start_angle: f64,
    sweep: f64,
    hw: f64,
    cap_style: LineCapStyle,
) {
    out.truncate(0);
    let r_out = radius + hw;
    if sweep.abs() >= TAU - 1e-6 {
        push_full_circle_cubics(out, cx, cy, r_out, false);
        if radius > hw + 1e-4 {
            push_full_circle_cubics(out, cx, cy, radius - hw, true);
        }
        return;
    }

    let r_in = radius - hw;
    let end_angle = start_angle + sweep;
    let dir = if sweep >= 0.0 { 1.0 } else { -1.0 };
    let (ss, cs) = start_angle.sin_cos();
    let (se, ce) = end_angle.sin_cos();
    let (ts_x, ts_y) = (-dir * ss, dir * cs);
    let (te_x, te_y) = (-dir * se, dir * ce);

    // 1. Outer arc from start_angle to end_angle.
    push_partial_arc_cubics(out, cx, cy, r_out, start_angle, sweep, true);

    // 2. End cap from outer_end to inner_end.
    let inner_end_x = cx + r_in * ce;
    let inner_end_y = cy + r_in * se;
    match cap_style {
        LineCapStyle::Butt => {
            out.push(kurbo::PathEl::LineTo(kurbo::Point::new(
                inner_end_x,
                inner_end_y,
            )));
        },
        LineCapStyle::Square => {
            let outer_end_x = cx + r_out * ce;
            let outer_end_y = cy + r_out * se;
            out.push(kurbo::PathEl::LineTo(kurbo::Point::new(
                outer_end_x + hw * te_x,
                outer_end_y + hw * te_y,
            )));
            out.push(kurbo::PathEl::LineTo(kurbo::Point::new(
                inner_end_x + hw * te_x,
                inner_end_y + hw * te_y,
            )));
            out.push(kurbo::PathEl::LineTo(kurbo::Point::new(
                inner_end_x,
                inner_end_y,
            )));
        },
        LineCapStyle::Round => {
            push_round_semicircle_cap(
                out,
                cx + radius * ce,
                cy + radius * se,
                hw * ce,
                hw * se,
                hw * te_x,
                hw * te_y,
            );
        },
    }

    // 3. Inner arc from end_angle back to start_angle.
    push_partial_arc_cubics(out, cx, cy, r_in, end_angle, -sweep, false);

    // 4. Start cap from inner_start back to outer_start and close.
    match cap_style {
        LineCapStyle::Butt => {},
        LineCapStyle::Square => {
            let inner_start_x = cx + r_in * cs;
            let inner_start_y = cy + r_in * ss;
            let outer_start_x = cx + r_out * cs;
            let outer_start_y = cy + r_out * ss;
            out.push(kurbo::PathEl::LineTo(kurbo::Point::new(
                inner_start_x - hw * ts_x,
                inner_start_y - hw * ts_y,
            )));
            out.push(kurbo::PathEl::LineTo(kurbo::Point::new(
                outer_start_x - hw * ts_x,
                outer_start_y - hw * ts_y,
            )));
        },
        LineCapStyle::Round => {
            push_round_semicircle_cap(
                out,
                cx + radius * cs,
                cy + radius * ss,
                -hw * cs,
                -hw * ss,
                -hw * ts_x,
                -hw * ts_y,
            );
        },
    }
    out.push(kurbo::PathEl::ClosePath);
}

pub(crate) fn snapshot_as_pixmap_cached(snapshot: Snapshot) -> Arc<vello_cpu::Pixmap> {
    if let Some((arc, range)) = snapshot.shared_vec() {
        let key = PixmapCacheKey {
            data_ptr: Arc::as_ptr(arc) as usize,
            byte_start: range.start,
            byte_end: range.end,
            size: snapshot.size(),
            format: snapshot.format(),
            alpha_mode: snapshot.alpha_mode(),
        };
        if let Some(cached) = SHARED_PIXMAP_CACHE.with(|cache| cache.borrow_mut().get(key, arc)) {
            return cached;
        }
        let backing = Arc::clone(arc);
        let pixmap = snapshot_as_pixmap(snapshot);
        SHARED_PIXMAP_CACHE
            .with(|cache| cache.borrow_mut().insert(key, &backing, Arc::clone(&pixmap)));
        return pixmap;
    }
    snapshot_as_pixmap(snapshot)
}

fn snapshot_as_pixmap(mut snapshot: Snapshot) -> Arc<vello_cpu::Pixmap> {
    let size = snapshot.size().cast();
    let may_have_transparency = snapshot.alpha_mode() != SnapshotAlphaMode::Opaque;

    snapshot.transform(
        SnapshotAlphaMode::Transparent {
            premultiplied: true,
        },
        SnapshotPixelFormat::RGBA,
    );

    let mut data: Vec<u8> = snapshot.into();
    if !data.capacity().is_multiple_of(4) {
        data.shrink_to_fit();
        if !data.capacity().is_multiple_of(4) {
            data = data.as_slice().to_vec();
        }
    }

    Arc::new(vello_cpu::Pixmap::from_parts(
        data,
        size.width,
        size.height,
        vello_cpu::PixelMetadata::new(
            peniko::ImageAlphaType::AlphaPremultiplied,
            may_have_transparency,
        ),
    ))
}

impl Convert<vello_cpu::PaintType> for FillOrStrokeStyle {
    fn convert(self) -> vello_cpu::PaintType {
        use servo_canvas_traits::canvas::FillOrStrokeStyle::*;
        match self {
            Color(absolute_color) => vello_cpu::PaintType::Solid(absolute_color.convert()),
            LinearGradient(style) => {
                let start = kurbo::Point::new(style.x0, style.y0);
                let end = kurbo::Point::new(style.x1, style.y1);
                let mut gradient = peniko::Gradient::new_linear(start, end);
                gradient.stops = style.stops.convert();
                vello_cpu::PaintType::Gradient(gradient)
            },
            RadialGradient(style) => {
                let center1 = kurbo::Point::new(style.x0, style.y0);
                let center2 = kurbo::Point::new(style.x1, style.y1);
                let mut gradient = peniko::Gradient::new_two_point_radial(
                    center1,
                    style.r0 as f32,
                    center2,
                    style.r1 as f32,
                );
                gradient.stops = style.stops.convert();
                vello_cpu::PaintType::Gradient(gradient)
            },
            Surface(surface_style) => {
                let snapshot = if is_multiprocess() {
                    surface_style.surface_data.to_owned()
                } else {
                    surface_style.surface_data.into_in_process_snapshot()
                };
                let pixmap = snapshot_as_pixmap_cached(snapshot);
                vello_cpu::PaintType::Image(vello_cpu::Image {
                    image: vello_cpu::ImageSource::Pixmap(pixmap),
                    sampler: peniko::ImageSampler {
                        x_extend: if surface_style.repeat_x {
                            peniko::Extend::Repeat
                        } else {
                            peniko::Extend::Pad
                        },
                        y_extend: if surface_style.repeat_y {
                            peniko::Extend::Repeat
                        } else {
                            peniko::Extend::Pad
                        },
                        quality: peniko::ImageQuality::Low,
                        alpha: 1.0,
                    },
                })
            },
        }
    }
}

fn paint(style: FillOrStrokeStyle, alpha: f64) -> vello_cpu::PaintType {
    assert!((0.0..=1.0).contains(&alpha));
    let paint = style.convert();
    if alpha == 1.0 {
        paint
    } else {
        match paint {
            vello_cpu::PaintType::Solid(alpha_color) => {
                vello_cpu::PaintType::Solid(alpha_color.multiply_alpha(alpha as f32))
            },
            vello_cpu::PaintType::Gradient(gradient) => {
                vello_cpu::PaintType::Gradient(gradient.multiply_alpha(alpha as f32))
            },
            vello_cpu::PaintType::Image(mut image) => {
                image.sampler.alpha = alpha as f32;
                vello_cpu::PaintType::Image(image)
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use euclid::default::{Point2D, Rect, Size2D, Transform2D};
    use paint_api::SerializableImageData;
    use pixels::{Snapshot, SnapshotAlphaMode, SnapshotPixelFormat};
    use servo_canvas_traits::canvas::{
        CompositionOptions, CompositionOrBlending, CompositionStyle, FillOrStrokeStyle,
        LineCapStyle, LineJoinStyle, LineOptions, Path,
    };
    use style::color::AbsoluteColor;
    use webrender_api::ImageDescriptorFlags;

    use super::{State, VelloCPUDrawTarget, snapshot_as_pixmap_cached};
    use crate::backend::GenericDrawTarget;

    #[test]
    fn clear_to_transparent_black_and_copy_surface_preserve_pixel_semantics() {
        let mut target = VelloCPUDrawTarget::new(Size2D::new(8, 8));
        assert_eq!(target.state, State::Cleared);
        assert!(target.pixmap().iter().all(|&b| b == 0));

        // Draw opaque red rect covering entire 8x8 canvas.
        let red = AbsoluteColor::srgb_legacy(255, 0, 0, 1.0);
        let comp = CompositionOptions {
            alpha: 1.0,
            composition_operation: CompositionOrBlending::Composition(CompositionStyle::SourceOver),
        };
        target.fill_rect(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(8.0, 8.0)),
            FillOrStrokeStyle::Color(red),
            comp,
            Transform2D::identity(),
        );
        let pixels = target.pixmap();
        assert_eq!(&pixels[0..4], &[255, 0, 0, 255]);
        assert_eq!(target.state, State::Rendered);

        // In-place clear_to_transparent_black resets pixmap and returns to State::Cleared.
        target.clear_to_transparent_black();
        assert_eq!(target.state, State::Cleared);
        assert!(target.pixmap().iter().all(|&b| b == 0));

        // Writing via copy_surface (putImageData) transitions Cleared -> Rendered so subsequent
        // draws composite over the written pixels instead of discarding them.
        let green_data = vec![0u8, 255, 0, 255].repeat(64);
        let snapshot = Snapshot::from_vec(
            Size2D::new(8, 8),
            SnapshotPixelFormat::RGBA,
            SnapshotAlphaMode::Transparent {
                premultiplied: true,
            },
            green_data,
        );
        let surface = target.create_source_surface_from_data(snapshot).unwrap();
        target.copy_surface(
            surface,
            Rect::new(Point2D::new(0, 0), Size2D::new(8, 8)),
            Point2D::new(0, 0),
        );
        assert_eq!(target.state, State::Rendered);

        // Draw a 4x4 red rect in the top-left; bottom-right must still be green.
        target.fill_rect(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(4.0, 4.0)),
            FillOrStrokeStyle::Color(red),
            comp,
            Transform2D::identity(),
        );
        let pixels = target.pixmap();
        assert_eq!(&pixels[0..4], &[255, 0, 0, 255]);
        let bottom_right = (7 * 8 + 7) * 4;
        assert_eq!(&pixels[bottom_right..bottom_right + 4], &[0, 255, 0, 255]);

        // Full-viewport clear_rect clears pixels using TargetInit::Clear.
        target.clear_rect(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(8.0, 8.0)),
            Transform2D::identity(),
        );
        assert!(target.pixmap().iter().all(|&b| b == 0));
    }

    #[test]
    fn full_viewport_opaque_fill_and_non_source_over_materialization() {
        let mut target = VelloCPUDrawTarget::new(Size2D::new(8, 8));
        let red = AbsoluteColor::srgb_legacy(255, 0, 0, 1.0);
        let blue = AbsoluteColor::srgb_legacy(0, 0, 255, 1.0);
        let src_over = CompositionOptions {
            alpha: 1.0,
            composition_operation: CompositionOrBlending::Composition(CompositionStyle::SourceOver),
        };

        // Full-viewport opaque fill sets IS_OPAQUE and skips background clone.
        target.fill_rect(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(8.0, 8.0)),
            FillOrStrokeStyle::Color(red),
            src_over,
            Transform2D::identity(),
        );
        let (desc, _data) = target.image_descriptor_and_serializable_data();
        assert!(desc.flags.contains(ImageDescriptorFlags::IS_OPAQUE));
        assert_eq!(&target.pixmap()[0..4], &[255, 0, 0, 255]);

        // Full-viewport opaque fill followed immediately by partial clear_rect must punch a hole
        // (materializing the pending clear color into ctx rather than isolating it).
        target.fill_rect(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(8.0, 8.0)),
            FillOrStrokeStyle::Color(blue),
            src_over,
            Transform2D::identity(),
        );
        target.clear_rect(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(4.0, 4.0)),
            Transform2D::identity(),
        );
        let pixels = target.pixmap();
        assert_eq!(&pixels[0..4], &[0, 0, 0, 0]);
        let bottom_right = (7 * 8 + 7) * 4;
        assert_eq!(&pixels[bottom_right..bottom_right + 4], &[0, 0, 255, 255]);

        // Non-SourceOver (DestinationOut) after State::Rendered must erase existing blue pixels.
        let dest_out = CompositionOptions {
            alpha: 1.0,
            composition_operation: CompositionOrBlending::Composition(
                CompositionStyle::DestinationOut,
            ),
        };
        target.fill_rect(
            &Rect::new(Point2D::new(4.0, 4.0), Size2D::new(4.0, 4.0)),
            FillOrStrokeStyle::Color(red),
            dest_out,
            Transform2D::identity(),
        );
        let pixels = target.pixmap();
        assert_eq!(&pixels[bottom_right..bottom_right + 4], &[0, 0, 0, 0]);
    }

    #[test]
    fn backing_buffer_ring_preserves_shared_frame_and_recycles() {
        let mut target = VelloCPUDrawTarget::new(Size2D::new(8, 8));
        let red = AbsoluteColor::srgb_legacy(255, 0, 0, 1.0);
        let green = AbsoluteColor::srgb_legacy(0, 255, 0, 1.0);
        let blue = AbsoluteColor::srgb_legacy(0, 0, 255, 1.0);
        let comp = CompositionOptions {
            alpha: 1.0,
            composition_operation: CompositionOrBlending::Composition(CompositionStyle::SourceOver),
        };

        // Frame 0: red, shared with simulated WebRender.
        target.fill_rect(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(8.0, 8.0)),
            FillOrStrokeStyle::Color(red),
            comp,
            Transform2D::identity(),
        );
        let (_, frame0_data) = target.image_descriptor_and_serializable_data();
        let frame0_ptr = match &frame0_data {
            SerializableImageData::Raw(shm) => shm.as_ref().as_ptr(),
            _ => panic!("expected raw image data"),
        };

        // Frame 1: green while Frame 0 is still held — must NOT overwrite Frame 0 bytes!
        target.fill_rect(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(8.0, 8.0)),
            FillOrStrokeStyle::Color(green),
            comp,
            Transform2D::identity(),
        );
        let (_, frame1_data) = target.image_descriptor_and_serializable_data();
        if let SerializableImageData::Raw(shm) = &frame0_data {
            assert_eq!(&shm[0..4], &[255, 0, 0, 255]);
        }

        // WebRender finishes Frame 0 and drops its handle; Frame 2 must recycle Frame 0's buffer.
        drop(frame0_data);
        target.fill_rect(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(8.0, 8.0)),
            FillOrStrokeStyle::Color(blue),
            comp,
            Transform2D::identity(),
        );
        let (_, frame2_data) = target.image_descriptor_and_serializable_data();
        let frame2_ptr = match &frame2_data {
            SerializableImageData::Raw(shm) => {
                assert_eq!(&shm[0..4], &[0, 0, 255, 255]);
                shm.as_ref().as_ptr()
            },
            _ => panic!("expected raw image data"),
        };
        assert_eq!(frame0_ptr, frame2_ptr);
        drop(frame1_data);
    }

    #[test]
    fn pixmap_cache_shares_converted_pixmap_for_same_backing() {
        let bytes = Arc::new(vec![200u8, 100, 50, 255].repeat(16));
        let snap1 = Snapshot::from_arc_vec(
            Size2D::new(4, 4),
            SnapshotPixelFormat::RGBA,
            SnapshotAlphaMode::Transparent {
                premultiplied: true,
            },
            Arc::clone(&bytes),
            ..,
        );
        let snap2 = Snapshot::from_arc_vec(
            Size2D::new(4, 4),
            SnapshotPixelFormat::RGBA,
            SnapshotAlphaMode::Transparent {
                premultiplied: true,
            },
            Arc::clone(&bytes),
            ..,
        );
        let p1 = snapshot_as_pixmap_cached(snap1);
        let p2 = snapshot_as_pixmap_cached(snap2);
        assert!(Arc::ptr_eq(&p1, &p2));
    }

    #[test]
    fn single_segment_stroke_fast_path_renders_caps_accurately() {
        let mut target = VelloCPUDrawTarget::new(Size2D::new(16, 16));
        let mut path = Path::new();
        path.move_to(4.0, 8.0);
        path.line_to(12.0, 8.0);
        let white = AbsoluteColor::srgb_legacy(255, 255, 255, 1.0);
        let comp = CompositionOptions {
            alpha: 1.0,
            composition_operation: CompositionOrBlending::Composition(CompositionStyle::SourceOver),
        };
        target.stroke(
            &path,
            FillOrStrokeStyle::Color(white),
            LineOptions {
                width: 4.0,
                cap_style: LineCapStyle::Square,
                join_style: LineJoinStyle::Miter,
                miter_limit: 10.0,
                dash: Vec::new(),
                dash_offset: 0.0,
            },
            comp,
            Transform2D::identity(),
        );
        let pixels = target.pixmap();
        // Square cap extends by width/2 = 2px: x in [2, 14), y in [6, 10).
        let px = |x: usize, y: usize| &pixels[(y * 16 + x) * 4..(y * 16 + x) * 4 + 4];
        assert_eq!(px(2, 7), &[255, 255, 255, 255]);
        assert_eq!(px(13, 8), &[255, 255, 255, 255]);
        assert_eq!(px(1, 8), &[0, 0, 0, 0]);
        assert_eq!(px(14, 8), &[0, 0, 0, 0]);
    }

    #[test]
    fn circular_arc_stroke_fast_path_renders_full_and_partial_arcs_accurately() {
        use std::f64::consts::{FRAC_PI_2, PI, TAU};

        let white = AbsoluteColor::srgb_legacy(255, 255, 255, 1.0);
        let comp = CompositionOptions {
            alpha: 1.0,
            composition_operation: CompositionOrBlending::Composition(CompositionStyle::SourceOver),
        };

        // 1. Full circle ring (center 32,32, r=16, width=6 -> ring spans r in [13, 19]).
        let mut target = VelloCPUDrawTarget::new(Size2D::new(64, 64));
        let mut circle = Path::new();
        circle.arc(32.0, 32.0, 16.0, 0.0, TAU, false).unwrap();
        target.stroke(
            &circle,
            FillOrStrokeStyle::Color(white),
            LineOptions {
                width: 6.0,
                cap_style: LineCapStyle::Butt,
                join_style: LineJoinStyle::Miter,
                miter_limit: 10.0,
                dash: Vec::new(),
                dash_offset: 0.0,
            },
            comp,
            Transform2D::identity(),
        );
        let pixels = target.pixmap();
        let px = |x: usize, y: usize| &pixels[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4];
        // Center is hollow.
        assert_eq!(px(32, 32), &[0, 0, 0, 0]);
        // Cardinal ring points at r=16 are opaque white.
        assert_eq!(px(48, 32), &[255, 255, 255, 255]);
        assert_eq!(px(16, 32), &[255, 255, 255, 255]);
        assert_eq!(px(32, 48), &[255, 255, 255, 255]);
        assert_eq!(px(32, 16), &[255, 255, 255, 255]);
        // Far outside is transparent.
        assert_eq!(px(60, 32), &[0, 0, 0, 0]);

        // 2. Partial arc (0..PI, bottom half) with Butt, Square, and Round caps vs reference.
        for cap in [LineCapStyle::Butt, LineCapStyle::Square, LineCapStyle::Round] {
            let mut fast = VelloCPUDrawTarget::new(Size2D::new(64, 64));
            let mut arc_path = Path::new();
            arc_path.arc(32.0, 32.0, 16.0, 0.0, PI, false).unwrap();
            fast.stroke(
                &arc_path,
                FillOrStrokeStyle::Color(white),
                LineOptions {
                    width: 6.0,
                    cap_style: cap,
                    join_style: LineJoinStyle::Miter,
                    miter_limit: 10.0,
                    dash: Vec::new(),
                    dash_offset: 0.0,
                },
                comp,
                Transform2D::identity(),
            );
            let fast_px = fast.pixmap().to_vec();

            // Strip the SimplePathHint by applying identity transform to force kurbo::stroke_with.
            let mut ref_path = arc_path.clone();
            ref_path.transform(Transform2D::identity());
            assert_eq!(ref_path.simple_hint(), None);
            let mut reference = VelloCPUDrawTarget::new(Size2D::new(64, 64));
            reference.stroke(
                &ref_path,
                FillOrStrokeStyle::Color(white),
                LineOptions {
                    width: 6.0,
                    cap_style: cap,
                    join_style: LineJoinStyle::Miter,
                    miter_limit: 10.0,
                    dash: Vec::new(),
                    dash_offset: 0.0,
                },
                comp,
                Transform2D::identity(),
            );
            let ref_px = reference.pixmap();

            // Every pixel must match closely (minor AA differences <= 8/255 allowed from cubic tolerance).
            let max_diff = fast_px
                .iter()
                .zip(ref_px.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 12,
                "analytic arc stroke diverged from kurbo::stroke_with for {cap:?}: max_diff={max_diff}"
            );
            // Bottom midpoint (32, 48) is filled; top (32, 16) is empty.
            assert_eq!(&fast_px[(48 * 64 + 32) * 4..(48 * 64 + 32) * 4 + 4], &[255, 255, 255, 255]);
            assert_eq!(&fast_px[(16 * 64 + 32) * 4..(16 * 64 + 32) * 4 + 4], &[0, 0, 0, 0]);
        }

        // 3. CCW quarter arc (0..-FRAC_PI_2, top-right quadrant).
        let mut ccw = VelloCPUDrawTarget::new(Size2D::new(64, 64));
        let mut ccw_arc = Path::new();
        ccw_arc.arc(32.0, 32.0, 16.0, 0.0, -FRAC_PI_2, true).unwrap();
        ccw.stroke(
            &ccw_arc,
            FillOrStrokeStyle::Color(white),
            LineOptions {
                width: 6.0,
                cap_style: LineCapStyle::Round,
                join_style: LineJoinStyle::Miter,
                miter_limit: 10.0,
                dash: Vec::new(),
                dash_offset: 0.0,
            },
            comp,
            Transform2D::identity(),
        );
        let ccw_px = ccw.pixmap();
        // Midpoint of top-right quadrant: (32 + 11, 32 - 11) = (43, 21) is filled.
        assert_eq!(&ccw_px[(21 * 64 + 43) * 4..(21 * 64 + 43) * 4 + 4], &[255, 255, 255, 255]);
        // Opposite bottom-left quadrant: (21, 43) is empty.
        assert_eq!(&ccw_px[(43 * 64 + 21) * 4..(43 * 64 + 21) * 4 + 4], &[0, 0, 0, 0]);
    }

    #[test]
    fn stroke_collinear_degenerate_beziers_never_drop_on_nan() {
        use std::borrow::Cow;

        use super::sanitize_collinear_degenerate_beziers;

        let white = AbsoluteColor::srgb_legacy(255, 255, 255, 1.0);
        let comp = CompositionOptions {
            alpha: 1.0,
            composition_operation: CompositionOrBlending::Composition(
                CompositionStyle::SourceOver,
            ),
        };
        let make_opts = |width: f64| LineOptions {
            width,
            cap_style: LineCapStyle::Butt,
            join_style: LineJoinStyle::Bevel,
            miter_limit: 10.0,
            dash: Vec::new(),
            dash_offset: 0.0,
        };

        // 1. Clean non-collinear curve must stay zero-allocation (`Cow::Borrowed`).
        let mut clean = Path::new();
        clean.move_to(10.0, 10.0);
        clean.bezier_curve_to(40.0, 80.0, 90.0, 10.0, 120.0, 60.0);
        assert!(matches!(
            sanitize_collinear_degenerate_beziers(clean.as_bez_path(), 0.25),
            Cow::Borrowed(_)
        ));

        // 2. Multi-segment path containing MotionMark `Paths` stroke #6498's exact
        //    `[a, b, a, b]` collinear double-root cubic followed by additional segments.
        let mut inflect = Path::new();
        inflect.move_to(83.33333333333333, 270.7317073170732);
        inflect.bezier_curve_to(
            38.888888888888886,
            270.7317073170732,
            83.33333333333333,
            270.7317073170732,
            38.888888888888886,
            270.7317073170732,
        );
        inflect.line_to(83.33333333333333, 270.7317073170732);
        inflect.quadratic_curve_to(38.888888888888886, 270.7317073170732, 50.0, 300.0);
        inflect.line_to(72.22222222222223, 300.0);
        assert!(matches!(
            sanitize_collinear_degenerate_beziers(inflect.as_bez_path(), 0.25),
            Cow::Owned(_)
        ));

        let mut target = VelloCPUDrawTarget::new(Size2D::new(300, 320));
        target.stroke(
            &inflect,
            FillOrStrokeStyle::Color(white),
            make_opts(6.0),
            comp,
            Transform2D::identity(),
        );
        let px = target.pixmap();
        // Both the `[a, b, a, b]` cubic segment (`(60, 271)`) and trailing horizontal segment
        // (`(62, 300)`) must render solid white rather than being wiped by `NaN`.
        assert_eq!(&px[(271 * 300 + 60) * 4..(271 * 300 + 60) * 4 + 4], &[255, 255, 255, 255]);
        assert_eq!(&px[(300 * 300 + 62) * 4..(300 * 300 + 62) * 4 + 4], &[255, 255, 255, 255]);

        // Also verify with MotionMark's exact thin stroke width (~1.0087px).
        let mut thin_target = VelloCPUDrawTarget::new(Size2D::new(300, 320));
        thin_target.stroke(
            &inflect,
            FillOrStrokeStyle::Color(white),
            make_opts(1.0087242676395778),
            comp,
            Transform2D::identity(),
        );
        let thin_ink = thin_target
            .pixmap()
            .chunks_exact(4)
            .filter(|p| p[3] > 0)
            .count();
        assert!(
            thin_ink > 50,
            "thin [a,b,a,b] multi-segment stroke must not be dropped by NaN (ink={thin_ink})"
        );

        // 3. Collinear reversing cubic (`p0 == p3`) and collinear reversing quadratic must both
        //    render their full turnaround excursion without dropping or truncating.
        let mut rev_target = VelloCPUDrawTarget::new(Size2D::new(300, 200));
        let mut rev_cubic = Path::new();
        rev_cubic.move_to(260.0, 60.0);
        rev_cubic.bezier_curve_to(110.0, 60.0, 185.0, 60.0, 260.0, 60.0);
        rev_target.stroke(
            &rev_cubic,
            FillOrStrokeStyle::Color(white),
            make_opts(6.0),
            comp,
            Transform2D::identity(),
        );

        let mut rev_quad = Path::new();
        rev_quad.move_to(260.0, 140.0);
        rev_quad.quadratic_curve_to(110.0, 140.0, 185.0, 140.0);
        rev_target.stroke(
            &rev_quad,
            FillOrStrokeStyle::Color(white),
            make_opts(6.0),
            comp,
            Transform2D::identity(),
        );

        let rev_px = rev_target.pixmap();
        // Excursion midpoint of reversing cubic (`(210, 60)`) and excursion past `p2 = 185` on
        // reversing quadratic (`(170, 140)`) must both be solid white.
        assert_eq!(
            &rev_px[(60 * 300 + 210) * 4..(60 * 300 + 210) * 4 + 4],
            &[255, 255, 255, 255]
        );
        assert_eq!(
            &rev_px[(140 * 300 + 170) * 4..(140 * 300 + 170) * 4 + 4],
            &[255, 255, 255, 255]
        );
    }
}
