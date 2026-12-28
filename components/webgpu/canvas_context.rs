/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Main process implementation of [GPUCanvasContext](https://www.w3.org/TR/webgpu/#canvas-context)

use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard};

use arrayvec::ArrayVec;
use euclid::default::Size2D;
use glow::HasContext as _;
use log::{debug, warn};
use paint_api::rendering_context::RenderingContext;
use paint_api::{
    CrossProcessPaintApi, ExternalImageSource, SerializableImageData, WebRenderExternalImageApi,
};
use pixels::{SharedSnapshot, Snapshot, SnapshotAlphaMode, SnapshotPixelFormat};
use rustc_hash::FxHashMap;
use servo_base::Epoch;
use servo_base::generic_channel::GenericSender;
use webgpu_traits::{
    CommandBufferDescriptor, CommandEncoderDescriptor, ContextConfiguration, Error, Extent3d,
    HostMap, Origin3d, PRESENTATION_BUFFER_COUNT, PendingTexture, TextureAspect, WebGPUContextId,
};
use webrender_api::units::DeviceIntSize;
use webrender_api::{
    ExternalImageData, ExternalImageId, ExternalImageType, ImageBufferKind, ImageDescriptor,
    ImageDescriptorFlags, ImageFormat, ImageKey,
};
use wgpu_core::command::CommandBuffer;
use wgpu_core::device::Device;
use wgpu_core::device::queue::Queue;
use wgpu_core::resource::{BufferAccessError, BufferMapping, ParentDevice, Texture};
use wgpu_types::{BufferUsages, COPY_BYTES_PER_ROW_ALIGNMENT, TextureUses};

use crate::native_surface::{
    self, GlImportedTexture, GlInteropCaps, NATIVE_POOL_MAX_SLOTS, NativePresentationSlot,
    PendingGlDelete, PlatformGlImporter, SlotLifecycle, SlotState, SurfaceSpec,
};
use crate::wgpu_thread::WGPU;

/// WebRender `channel_index` tag for CPU staging-buffer (`ExternalImageType::Buffer`) images.
const CHANNEL_BUFFER: u8 = 0;
/// WebRender `channel_index` tag for zero-copy GPU (`ExternalImageType::TextureHandle`) images.
const CHANNEL_NATIVE_TEXTURE: u8 = 1;

#[derive(Default)]
struct WebGpuExternalImageMapInner {
    contexts: Mutex<FxHashMap<WebGPUContextId, ContextData>>,
    gl_interop_caps: Mutex<Option<Arc<GlInteropCaps>>>,
    pending_gl_deletes: Mutex<Vec<PendingGlDelete>>,
}

/// Shared state between the `WGPU` / `WGPU poller` threads and the Paint / WebRender thread.
///
/// Lock-ordering invariant: never nest locks on `contexts`, `gl_interop_caps`, or
/// `pending_gl_deletes`, and never call `Buffer::unmap()` while holding `contexts`.
#[derive(Clone, Default)]
pub struct WebGpuExternalImageMap(Arc<WebGpuExternalImageMapInner>);

impl WebGpuExternalImageMap {
    fn contexts(&self) -> MutexGuard<'_, FxHashMap<WebGPUContextId, ContextData>> {
        self.0.contexts.lock().unwrap()
    }

    fn set_gl_interop_caps(&self, caps: Arc<GlInteropCaps>) {
        *self.0.gl_interop_caps.lock().unwrap() = Some(caps);
    }

    fn gl_interop_caps(&self) -> Option<Arc<GlInteropCaps>> {
        self.0.gl_interop_caps.lock().unwrap().clone()
    }

    fn queue_gl_deletes(&self, slot_ids: impl IntoIterator<Item = u64>) {
        let mut queue = self.0.pending_gl_deletes.lock().unwrap();
        queue.extend(
            slot_ids
                .into_iter()
                .map(|slot_id| PendingGlDelete { slot_id }),
        );
    }

    fn take_pending_gl_deletes(&self) -> Vec<PendingGlDelete> {
        std::mem::take(&mut *self.0.pending_gl_deletes.lock().unwrap())
    }
}

const fn buffer_image_data(context_id: WebGPUContextId) -> ExternalImageData {
    ExternalImageData {
        id: ExternalImageId(context_id.0),
        channel_index: CHANNEL_BUFFER,
        image_type: ExternalImageType::Buffer,
        normalized_uvs: false,
    }
}

const fn native_image_data(
    context_id: WebGPUContextId,
    kind: ImageBufferKind,
) -> ExternalImageData {
    ExternalImageData {
        id: ExternalImageId(context_id.0),
        channel_index: CHANNEL_NATIVE_TEXTURE,
        image_type: ExternalImageType::TextureHandle(kind),
        normalized_uvs: false,
    }
}

fn native_image_descriptor(config: &ResolvedContextConfiguration) -> ImageDescriptor {
    ImageDescriptor {
        format: config.format,
        size: config.size.cast().cast_unit(),
        stride: None,
        offset: 0,
        flags: if config.is_opaque {
            ImageDescriptorFlags::IS_OPAQUE
        } else {
            ImageDescriptorFlags::empty()
        },
    }
}

pub type ResolvedContextConfiguration = ContextConfiguration<Arc<Device>, Arc<Queue>>;
pub type ResolvedPendingTexture = PendingTexture<Arc<Texture>, ResolvedContextConfiguration>;

impl WGPU {
    pub(crate) fn resolve_canvas_config(
        &self,
        config: ContextConfiguration,
    ) -> ResolvedContextConfiguration {
        ContextConfiguration {
            device: self.global.resolve_device_id(config.device),
            queue: self.global.resolve_queue_id(config.queue),
            format: config.format,
            is_opaque: config.is_opaque,
            size: config.size,
        }
    }

    pub(crate) fn resolve_pending_texture(
        &self,
        pending_texture: PendingTexture,
    ) -> ResolvedPendingTexture {
        ResolvedPendingTexture {
            texture: self.global.resolve_texture_id(pending_texture.texture),
            configuration: self.resolve_canvas_config(pending_texture.configuration),
        }
    }
}

/// Allocated buffer on GPU device
#[derive(Clone, Debug)]
struct Buffer(Arc<wgpu_core::resource::Buffer>);

impl Buffer {
    /// Returns true if buffer is compatible with provided configuration
    fn has_compatible_config(&self, config: &ResolvedContextConfiguration) -> bool {
        self.0.same_device(&config.device).is_ok() && self.0.size() == config.buffer_size()
    }
}

/// Mapped GPUBuffer
#[derive(Debug, Clone)]
struct MappedBuffer {
    buffer: Buffer,
    image_size: Size2D<u32>,
    image_format: ImageFormat,
    is_opaque: bool,
}

// Mapped buffer can be shared between safely (it's read-only)
unsafe impl Send for MappedBuffer {}
unsafe impl Sync for MappedBuffer {}

fn stride(image_size: Size2D<u32>, image_format: ImageFormat) -> u32 {
    (image_size.width * image_format.bytes_per_pixel() as u32)
        .next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT)
}

impl MappedBuffer {
    /// Obtain a snapshot from this buffer if is mapped or return `None` if it is not mapped.
    fn snapshot(&self) -> Option<Snapshot> {
        let mapping = self.buffer.0.get_mapped_range(0, None).ok()?;
        let padded_byte_width = stride(self.image_size, self.image_format) as usize;
        let bytes_per_pixel = self.image_format.bytes_per_pixel() as usize;
        let unpadded_byte_width = self.image_size.width as usize * bytes_per_pixel;
        let mut data = vec![0; self.image_size.height as usize * unpadded_byte_width];
        let read_slice = mapping.read_slice();
        for row in 0..self.image_size.height {
            let data_start = row as usize * unpadded_byte_width;
            let read_start = row as usize * padded_byte_width;
            data[data_start..data_start + unpadded_byte_width]
                .copy_from_slice(&read_slice[read_start..read_start + unpadded_byte_width]);
        }
        let format = match self.image_format {
            ImageFormat::RGBA8 => SnapshotPixelFormat::RGBA,
            ImageFormat::BGRA8 => SnapshotPixelFormat::BGRA,
            _ => unreachable!("GPUCanvasContext does not support other formats per spec"),
        };
        let alpha_mode = if self.is_opaque {
            SnapshotAlphaMode::AsOpaque {
                premultiplied: false,
            }
        } else {
            SnapshotAlphaMode::Transparent {
                premultiplied: true,
            }
        };
        let mut snapshot = Snapshot::from_vec(self.image_size, format, alpha_mode, data);
        if self.is_opaque {
            snapshot.transform(SnapshotAlphaMode::Opaque, snapshot.format())
        }
        Some(snapshot)
    }
}

/// A staging buffer used for texture to buffer to CPU copy operations.
#[derive(Debug, Default)]
enum StagingBuffer {
    #[default]
    /// The Initial state: the buffer has yet to be created with only an
    /// id reserved for it.
    Unassigned,
    /// The buffer is allocated in the WGPU Device and is ready to be used.
    Available(Buffer),
    /// `mapAsync` is currently running on the buffer.
    Mapping(Buffer),
}

impl StagingBuffer {
    fn new() -> Self {
        Self::Unassigned
    }

    /// Return true if buffer can be used directly with provided config
    /// without any additional work
    fn is_available_and_has_compatible_config(
        &self,
        config: &ResolvedContextConfiguration,
    ) -> bool {
        let StagingBuffer::Available(buffer) = self else {
            return false;
        };
        buffer.has_compatible_config(config)
    }

    /// Return true if buffer is not mapping or being mapped
    const fn needs_assignment(&self) -> bool {
        matches!(
            self,
            StagingBuffer::Unassigned | StagingBuffer::Available(_)
        )
    }

    /// Make buffer available by unmapping / destroying it and then recreating it if needed.
    fn ensure_available(&mut self, config: &ResolvedContextConfiguration) -> Result<(), Error> {
        let recreate = match self {
            StagingBuffer::Unassigned => true,
            StagingBuffer::Available(buffer) => !buffer.has_compatible_config(config),
            StagingBuffer::Mapping(buffer) => {
                if buffer.has_compatible_config(config) {
                    buffer.0.unmap();
                    false
                } else {
                    true
                }
            },
        };
        if recreate {
            let buffer_size = config.buffer_size();
            config
                .device
                .push_error_scope(webgpu_traits::ErrorFilter::Validation);
            let buffer = config
                .device
                .create_buffer(&wgpu_core::resource::BufferDescriptor {
                    label: None,
                    size: buffer_size,
                    usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });

            if let Ok(Some(error)) = config.device.pop_error_scope() {
                return Err(error.into());
            };
            *self = StagingBuffer::Available(Buffer(buffer));
        }
        Ok(())
    }

    /// Makes buffer available and prepares command encoder
    /// that will copy texture to this staging buffer.
    ///
    /// Caller must submit command buffer to queue.
    fn prepare_load_texture_command_buffer(
        &mut self,
        texture: Arc<Texture>,
        config: &ResolvedContextConfiguration,
    ) -> Result<Arc<CommandBuffer>, Box<dyn std::error::Error>> {
        self.ensure_available(config)?;
        let StagingBuffer::Available(buffer) = self else {
            unreachable!("Should be made available by `ensure_available`")
        };
        let command_descriptor = CommandEncoderDescriptor { label: None };
        config
            .device
            .push_error_scope(webgpu_traits::ErrorFilter::Validation);
        let encoder = config.device.create_command_encoder(&command_descriptor);
        let buffer_info = wgpu_types::TexelCopyBufferInfo {
            buffer: buffer.0.clone(),
            layout: wgpu_types::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(config.stride()),
                rows_per_image: None,
            },
        };
        let texture_info = wgpu_types::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        };
        let copy_size = Extent3d {
            width: config.size.width,
            height: config.size.height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(&texture_info, &buffer_info, &copy_size);
        let cmd_buffer = encoder.finish(&CommandBufferDescriptor::default());
        if let Ok(Some(error)) = config.device.pop_error_scope() {
            Err(error.into())
        } else {
            Ok(cmd_buffer)
        }
    }
}

/// Paint/WebRender-thread external image handler for WebGPU canvases.
///
/// Owns all GL/EGL/CGL/ANGLE objects (`imported_textures`, `retiring_fences`, `gl_importer`)
/// strictly on the Paint thread so the `WGPU` and `WGPU poller` threads never touch OpenGL.
pub struct WebGpuExternalImages {
    pub image_map: WebGpuExternalImageMap,
    rendering_context: Rc<dyn RenderingContext>,
    gl_importer: Option<PlatformGlImporter>,
    imported_textures: FxHashMap<u64, GlImportedTexture>,
    retiring_fences: Vec<(WebGPUContextId, u64, glow::NativeFence)>,
    deferred_gl_deletes: Vec<u64>,
    pub locked_ids: FxHashMap<WebGPUContextId, BufferMapping>,
    locked_native: FxHashMap<WebGPUContextId, u64>,
}

impl WebGpuExternalImages {
    pub fn new(
        image_map: WebGpuExternalImageMap,
        rendering_context: Rc<dyn RenderingContext>,
    ) -> Self {
        let (caps, gl_importer) = native_surface::probe_gl_interop(&*rendering_context);
        image_map.set_gl_interop_caps(Arc::new(caps));
        Self {
            image_map,
            rendering_context,
            gl_importer,
            imported_textures: FxHashMap::default(),
            retiring_fences: Vec::new(),
            deferred_gl_deletes: Vec::new(),
            locked_ids: FxHashMap::default(),
            locked_native: FxHashMap::default(),
        }
    }

    fn destroy_imported_slot(&mut self, gl: &glow::Context, slot_id: u64) {
        if let Some(imported) = self.imported_textures.remove(&slot_id) {
            if let Some(importer) = self.gl_importer.as_ref() {
                importer.destroy_texture(gl, imported);
            } else {
                unsafe { gl.delete_texture(imported.gl_texture) };
            }
        }
    }

    /// Polls in-flight GL sync fences non-blockingly and destroys any deferred GL textures whose
    /// fences have signaled and are no longer locked by WebRender.
    fn maintenance_on_gl_thread(&mut self) {
        let gl = self.rendering_context.glow_gl_api();

        // 1. Pull newly queued deletes from the shared map into Paint-thread-local queue.
        for pending in self.image_map.take_pending_gl_deletes() {
            if !self.deferred_gl_deletes.contains(&pending.slot_id) {
                self.deferred_gl_deletes.push(pending.slot_id);
            }
        }

        // 2. Non-blocking poll of retiring GL sync fences.
        let mut signaled = Vec::new();
        let mut idx = 0;
        while idx < self.retiring_fences.len() {
            let (ctx_id, slot_id, fence) = self.retiring_fences[idx];
            let status = unsafe { gl.client_wait_sync(fence, glow::SYNC_FLUSH_COMMANDS_BIT, 0) };
            if status == glow::ALREADY_SIGNALED
                || status == glow::CONDITION_SATISFIED
                || status == glow::WAIT_FAILED
            {
                unsafe { gl.delete_sync(fence) };
                self.retiring_fences.swap_remove(idx);
                signaled.push((ctx_id, slot_id));
            } else {
                idx += 1;
            }
        }

        if !signaled.is_empty() {
            let mut newly_retired = Vec::new();
            {
                let mut contexts = self.image_map.contexts();
                for (ctx_id, slot_id) in signaled {
                    if let Some(context_data) = contexts.get_mut(&ctx_id) {
                        if context_data.native_pool.on_gl_fence_signaled(slot_id) {
                            newly_retired.push(slot_id);
                        }
                    }
                }
            }
            for slot_id in newly_retired {
                if !self.deferred_gl_deletes.contains(&slot_id) {
                    self.deferred_gl_deletes.push(slot_id);
                }
            }
        }

        // 3. Destroy any deferred GL textures that are neither locked nor awaiting a GL fence.
        let mut del_idx = 0;
        while del_idx < self.deferred_gl_deletes.len() {
            let slot_id = self.deferred_gl_deletes[del_idx];
            let still_locked = self.locked_native.values().any(|&locked| locked == slot_id);
            let still_fenced = self
                .retiring_fences
                .iter()
                .any(|&(_, fenced, _)| fenced == slot_id);
            if !still_locked && !still_fenced {
                self.deferred_gl_deletes.swap_remove(del_idx);
                self.destroy_imported_slot(&gl, slot_id);
            } else {
                del_idx += 1;
            }
        }
    }

    fn lock_buffer(&mut self, id: WebGPUContextId) -> (ExternalImageSource<'_>, Size2D<i32>) {
        // Acquire `BufferMapping` (which holds `buffer.map_state.read()`) while holding
        // `self.image_map`, so a concurrent presentation swap on the poller thread cannot
        // unmap the buffer between lookup and `get_mapped_range()`. Stale presentations are
        // always unmapped outside `self.image_map`, preserving strict lock ordering.
        let locked = {
            let webgpu_contexts = self.image_map.contexts();
            webgpu_contexts.get(&id).and_then(|context_data| {
                let Presentation::Buffer(presentation) = context_data.presentation.as_ref()? else {
                    return None;
                };
                let buffer_mapping = presentation
                    .mapped_buffer
                    .buffer
                    .0
                    .get_mapped_range(0, None)
                    .ok()?;
                Some((buffer_mapping, presentation.mapped_buffer.image_size))
            })
        };
        let Some((buffer_mapping, size)) = locked else {
            return (ExternalImageSource::Invalid, Size2D::zero());
        };
        self.locked_ids.insert(id, buffer_mapping);
        let buffer_mapping = self.locked_ids.get(&id).unwrap();
        (
            ExternalImageSource::RawData(buffer_mapping.read_slice()),
            size.cast().cast_unit(),
        )
    }

    fn lock_native(&mut self, id: WebGPUContextId) -> (ExternalImageSource<'_>, Size2D<i32>) {
        let Some(importer) = self.gl_importer.as_ref() else {
            return (ExternalImageSource::Invalid, Size2D::zero());
        };
        let gl = self.rendering_context.glow_gl_api();

        let locked = {
            let mut contexts = self.image_map.contexts();
            let Some(context_data) = contexts.get_mut(&id) else {
                return (ExternalImageSource::Invalid, Size2D::zero());
            };
            let Some(Presentation::Native { slot_id, .. }) = context_data.presentation.as_ref()
            else {
                return (ExternalImageSource::Invalid, Size2D::zero());
            };
            let slot_id = *slot_id;
            let Some(slot) = context_data.native_pool.slot_mut(slot_id) else {
                return (ExternalImageSource::Invalid, Size2D::zero());
            };

            let gl_tex_id = if let Some(imported) = self.imported_textures.get(&slot_id) {
                imported.gl_texture.0.get()
            } else {
                match importer.import_texture(&gl, &slot.handle) {
                    Ok(imported) => {
                        let tex_id = imported.gl_texture.0.get();
                        self.imported_textures.insert(slot_id, imported);
                        tex_id
                    },
                    Err(err) => {
                        warn!(
                            "WebGPU native GL texture import failed ({err}); falling back to staging buffer"
                        );
                        context_data.native_pool.native_disabled = true;
                        return (ExternalImageSource::Invalid, Size2D::zero());
                    },
                }
            };

            slot.lifecycle.on_wr_lock();
            (slot_id, gl_tex_id, slot.spec.size2d())
        };

        let (slot_id, gl_tex_id, size) = locked;
        self.locked_native.insert(id, slot_id);
        (
            ExternalImageSource::NativeTexture(gl_tex_id),
            size.cast().cast_unit(),
        )
    }
}

impl Drop for WebGpuExternalImages {
    fn drop(&mut self) {
        let _ = self.rendering_context.make_current();
        let gl = self.rendering_context.glow_gl_api();
        for (_, _, fence) in self.retiring_fences.drain(..) {
            unsafe { gl.delete_sync(fence) };
        }
        let imported: Vec<GlImportedTexture> =
            self.imported_textures.drain().map(|(_, tex)| tex).collect();
        for tex in imported {
            if let Some(importer) = self.gl_importer.as_ref() {
                importer.destroy_texture(&gl, tex);
            } else {
                unsafe { gl.delete_texture(tex.gl_texture) };
            }
        }
        let _ = self.image_map.take_pending_gl_deletes();
    }
}

impl WebRenderExternalImageApi for WebGpuExternalImages {
    fn lock(&mut self, id: u64) -> (ExternalImageSource<'_>, Size2D<i32>) {
        self.lock_with_channel(id, CHANNEL_BUFFER)
    }

    fn lock_with_channel(
        &mut self,
        id: u64,
        channel_index: u8,
    ) -> (ExternalImageSource<'_>, Size2D<i32>) {
        self.maintenance_on_gl_thread();
        let id = WebGPUContextId(id);
        match channel_index {
            CHANNEL_NATIVE_TEXTURE => self.lock_native(id),
            _ => self.lock_buffer(id),
        }
    }

    fn unlock(&mut self, id: u64) {
        let id = WebGPUContextId(id);
        let _ = self.locked_ids.remove(&id);

        if let Some(slot_id) = self.locked_native.remove(&id) {
            let gl = self.rendering_context.glow_gl_api();
            let fence = unsafe { gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0).ok() };
            let mut retired_now = false;
            {
                let mut contexts = self.image_map.contexts();
                if let Some(context_data) = contexts.get_mut(&id) {
                    let is_still_active = matches!(
                        context_data.presentation,
                        Some(Presentation::Native {
                            slot_id: active_slot_id,
                            ..
                        }) if active_slot_id == slot_id
                    );
                    retired_now = context_data.native_pool.on_wr_unlock(
                        slot_id,
                        is_still_active,
                        fence.is_some(),
                    );
                }
            }
            if let Some(fence) = fence {
                self.retiring_fences.push((id, slot_id, fence));
            }
            if retired_now && !self.deferred_gl_deletes.contains(&slot_id) {
                self.deferred_gl_deletes.push(slot_id);
            }
        }

        self.maintenance_on_gl_thread();
    }
}

/// Staging buffer currently used for presenting the epoch.
///
/// Users should [`ContextData::replace_presentation`] when done.
pub struct PresentationStagingBuffer {
    epoch: Epoch,
    mapped_buffer: MappedBuffer,
}

impl PresentationStagingBuffer {
    fn new(epoch: Epoch, mapped_buffer: MappedBuffer) -> Self {
        Self {
            epoch,
            mapped_buffer,
        }
    }

    fn destroy(self) -> StagingBuffer {
        let buffer = self.mapped_buffer.buffer;
        buffer.0.unmap();
        StagingBuffer::Available(buffer)
    }
}

/// Active presentation backing for a WebGPU canvas context.
enum Presentation {
    Buffer(PresentationStagingBuffer),
    Native {
        epoch: Epoch,
        slot_id: u64,
        config: ResolvedContextConfiguration,
    },
}

impl Presentation {
    fn epoch(&self) -> Epoch {
        match self {
            Self::Buffer(p) => p.epoch,
            Self::Native { epoch, .. } => *epoch,
        }
    }
}

/// Pool of OS-backed native presentation slots owned by a single [`ContextData`].
#[derive(Default)]
struct NativePresentationPool {
    slots: Vec<NativePresentationSlot>,
    native_disabled: bool,
}

impl NativePresentationPool {
    fn slot_mut(&mut self, slot_id: u64) -> Option<&mut NativePresentationSlot> {
        self.slots.iter_mut().find(|s| s.slot_id == slot_id)
    }

    /// Marks any slot whose spec or device no longer matches `config` for retirement, returning
    /// `slot_id`s that are immediately free and ready for GL-thread teardown.
    fn retire_incompatible(&mut self, device: &Arc<Device>, spec: SurfaceSpec) -> Vec<u64> {
        let mut retired = Vec::new();
        let mut idx = 0;
        while idx < self.slots.len() {
            let compatible =
                self.slots[idx].spec == spec && Arc::ptr_eq(&self.slots[idx].device, device);
            if !compatible {
                self.slots[idx].lifecycle.retire_on_free = true;
                if self.slots[idx].lifecycle.can_retire_now() {
                    let slot = self.slots.swap_remove(idx);
                    retired.push(slot.slot_id);
                    continue;
                }
            }
            idx += 1;
        }
        retired
    }

    /// Finds an idle compatible slot and transitions it to [`SlotState::InFlightWgpu`].
    fn acquire_reusable(
        &mut self,
        device: &Arc<Device>,
        spec: SurfaceSpec,
    ) -> Option<(u64, Arc<Texture>, TextureUses)> {
        let slot = self.slots.iter_mut().find(|s| {
            s.lifecycle.is_reusable() && s.spec == spec && Arc::ptr_eq(&s.device, device)
        })?;
        slot.lifecycle.state = SlotState::InFlightWgpu;
        Some((slot.slot_id, slot.texture.clone(), slot.tracked_state))
    }

    fn active_compatible_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| !s.lifecycle.retire_on_free)
            .count()
    }

    /// Marks a previously active slot as superseded; removes it immediately if `retire_on_free`
    /// and already idle.
    fn supersede_slot(&mut self, slot_id: u64) -> Vec<u64> {
        let mut retired = Vec::new();
        if let Some(pos) = self.slots.iter().position(|s| s.slot_id == slot_id) {
            self.slots[pos].lifecycle.on_superseded();
            if self.slots[pos].lifecycle.can_retire_now() {
                let slot = self.slots.swap_remove(pos);
                retired.push(slot.slot_id);
            }
        }
        retired
    }

    /// Reverts an in-flight slot back to `Free` / `RetiringGl` (e.g. stale epoch or failed submit).
    fn discard_in_flight(&mut self, slot_id: u64) -> Vec<u64> {
        let mut retired = Vec::new();
        if let Some(pos) = self.slots.iter().position(|s| s.slot_id == slot_id) {
            self.slots[pos].lifecycle.on_wgpu_discarded();
            if self.slots[pos].lifecycle.can_retire_now() {
                let slot = self.slots.swap_remove(pos);
                retired.push(slot.slot_id);
            }
        }
        retired
    }

    fn on_wr_unlock(&mut self, slot_id: u64, is_still_active: bool, fence_inserted: bool) -> bool {
        if let Some(pos) = self.slots.iter().position(|s| s.slot_id == slot_id) {
            self.slots[pos]
                .lifecycle
                .on_wr_unlock(is_still_active, fence_inserted);
            if self.slots[pos].lifecycle.can_retire_now() {
                let _ = self.slots.swap_remove(pos);
                return true;
            }
        }
        false
    }

    fn on_gl_fence_signaled(&mut self, slot_id: u64) -> bool {
        if let Some(pos) = self.slots.iter().position(|s| s.slot_id == slot_id) {
            self.slots[pos].lifecycle.on_gl_fence_signaled();
            if self.slots[pos].lifecycle.can_retire_now() {
                let _ = self.slots.swap_remove(pos);
                return true;
            }
        }
        false
    }

    fn finish_readback(&mut self, slot_id: u64, copy_succeeded: bool) -> Vec<u64> {
        let mut retired = Vec::new();
        if let Some(pos) = self.slots.iter().position(|s| s.slot_id == slot_id) {
            self.slots[pos].lifecycle.active_readbacks =
                self.slots[pos].lifecycle.active_readbacks.saturating_sub(1);
            if copy_succeeded {
                self.slots[pos].tracked_state = TextureUses::COPY_SRC;
            }
            if self.slots[pos].lifecycle.can_retire_now() {
                let slot = self.slots.swap_remove(pos);
                retired.push(slot.slot_id);
            }
        }
        retired
    }

    fn drain_all_slot_ids(&mut self) -> Vec<u64> {
        self.slots.drain(..).map(|s| s.slot_id).collect()
    }
}

fn recycle_stale_presentation(
    wgpu_image_map: &WebGpuExternalImageMap,
    context_id: WebGPUContextId,
    stale: Option<PresentationStagingBuffer>,
) {
    let Some(stale) = stale else {
        return;
    };
    // Unmap outside `wgpu_image_map` so `WebGpuExternalImages::lock` (which acquires
    // `wgpu_image_map` -> `buffer.map_state.read()`) can never race or deadlock with us.
    let staging_buffer = stale.destroy();
    if let Some(context_data) = wgpu_image_map.contexts().get_mut(&context_id) {
        context_data.return_staging_buffer(staging_buffer);
    }
}

/// The embedder process-side representation of what is the `GPUCanvasContext` in script.
pub struct ContextData {
    /// The [`ImageKey`] of the WebRender image associated with this context.
    image_key: Option<ImageKey>,
    /// The current size of this context.
    size: DeviceIntSize,
    /// Staging buffers that are not actively used.
    ///
    /// Staging buffers here are either [`StagingBuffer::Unassigned`] or
    /// [`StagingBuffer::Available`]. They are removed from here when they are in process of being
    /// mapped or are already mapped.
    inactive_staging_buffers: ArrayVec<StagingBuffer, PRESENTATION_BUFFER_COUNT>,
    /// Native zero-copy GPU presentation surface pool for this context.
    native_pool: NativePresentationPool,
    /// The most recent presentation (either zero-copy [`Presentation::Native`] or CPU fallback
    /// [`Presentation::Buffer`]). `None` directly after initialization, as clearing is handled
    /// completely in the `ScriptThread`.
    presentation: Option<Presentation>,
    /// Next epoch to be used
    next_epoch: Epoch,
}

impl ContextData {
    fn new(size: DeviceIntSize) -> Self {
        Self {
            image_key: None,
            size,
            inactive_staging_buffers: (0..PRESENTATION_BUFFER_COUNT)
                .map(|_| StagingBuffer::new())
                .collect(),
            native_pool: NativePresentationPool::default(),
            presentation: None,
            next_epoch: Epoch(1),
        }
    }

    fn presentation_epoch(&self) -> Epoch {
        self.presentation
            .as_ref()
            .map(Presentation::epoch)
            .unwrap_or_default()
    }

    /// Returns `None` if no staging buffer is unused or failure when making it available
    fn get_or_make_available_buffer(
        &'_ mut self,
        config: &ResolvedContextConfiguration,
    ) -> Option<StagingBuffer> {
        self.inactive_staging_buffers
            .iter()
            // Try to get first preallocated GPUBuffer.
            .position(|staging_buffer| {
                staging_buffer.is_available_and_has_compatible_config(config)
            })
            // Fall back to the first inactive staging buffer.
            .or_else(|| {
                self.inactive_staging_buffers
                    .iter()
                    .position(|staging_buffer| staging_buffer.needs_assignment())
            })
            // Or just use the first one.
            .or_else(|| {
                if self.inactive_staging_buffers.is_empty() {
                    None
                } else {
                    Some(0)
                }
            })
            .and_then(|index| {
                let mut staging_buffer = self.inactive_staging_buffers.remove(index);
                if staging_buffer.ensure_available(config).is_ok() {
                    Some(staging_buffer)
                } else {
                    // If we fail to make it available, return it to the list of inactive staging buffers.
                    self.inactive_staging_buffers.push(staging_buffer);
                    None
                }
            })
    }

    /// Destroy the context that this [`ContextData`] represents,
    /// freeing all of its buffers, and deleting the associated WebRender image.
    fn destroy(mut self, paint_api: &CrossProcessPaintApi) -> Vec<u64> {
        if let Some(image_key) = self.image_key.take() {
            paint_api.delete_image(image_key);
        }
        self.native_pool.drain_all_slot_ids()
    }

    /// Advance the [`Epoch`] and return the new one.
    fn next_epoch(&mut self) -> Epoch {
        let epoch = self.next_epoch;
        self.next_epoch.next();
        epoch
    }

    /// If `presentation` is for a newer epoch, replace the existing one and return any stale
    /// [`PresentationStagingBuffer`] plus any retired native `slot_id`s so the caller can unmap
    /// and enqueue GL deletes outside the `contexts` lock.
    #[must_use]
    fn replace_presentation(
        &mut self,
        presentation: Presentation,
    ) -> (Option<PresentationStagingBuffer>, Vec<u64>) {
        if presentation.epoch() >= self.presentation_epoch() {
            match self.presentation.replace(presentation) {
                Some(Presentation::Buffer(stale)) => (Some(stale), Vec::new()),
                Some(Presentation::Native { slot_id, .. }) => {
                    (None, self.native_pool.supersede_slot(slot_id))
                },
                None => (None, Vec::new()),
            }
        } else {
            match presentation {
                Presentation::Buffer(stale) => (Some(stale), Vec::new()),
                Presentation::Native { slot_id, .. } => {
                    (None, self.native_pool.discard_in_flight(slot_id))
                },
            }
        }
    }

    #[must_use]
    fn clear_presentation(&mut self) -> (Option<PresentationStagingBuffer>, Vec<u64>) {
        match self.presentation.take() {
            Some(Presentation::Buffer(stale)) => (Some(stale), Vec::new()),
            Some(Presentation::Native { slot_id, .. }) => {
                (None, self.native_pool.supersede_slot(slot_id))
            },
            None => (None, Vec::new()),
        }
    }

    fn return_staging_buffer(&mut self, staging_buffer: StagingBuffer) {
        self.inactive_staging_buffers.push(staging_buffer)
    }
}

impl crate::WGPU {
    pub(crate) fn create_context(&self, context_id: WebGPUContextId, size: DeviceIntSize) {
        let context_data = ContextData::new(size);
        assert!(
            self.wgpu_image_map
                .contexts()
                .insert(context_id, context_data)
                .is_none(),
            "Context should be created only once!"
        );
    }

    pub(crate) fn set_image_key(&self, context_id: WebGPUContextId, image_key: ImageKey) {
        let mut webgpu_contexts = self.wgpu_image_map.contexts();
        let context_data = webgpu_contexts.get_mut(&context_id).unwrap();

        if let Some(old_image_key) = context_data.image_key.replace(image_key) {
            self.paint_api.delete_image(old_image_key);
        }

        self.paint_api.add_image(
            image_key,
            ImageDescriptor {
                format: ImageFormat::BGRA8,
                size: context_data.size,
                stride: None,
                offset: 0,
                flags: ImageDescriptorFlags::empty(),
            },
            SerializableImageData::External(buffer_image_data(context_id)),
            false,
        );
    }

    pub(crate) fn get_image(
        &self,
        context_id: WebGPUContextId,
        pending_texture: Option<ResolvedPendingTexture>,
        sender: GenericSender<SharedSnapshot>,
    ) {
        let mut webgpu_contexts = self.wgpu_image_map.contexts();
        let context_data = webgpu_contexts.get_mut(&context_id).unwrap();
        if let Some(PendingTexture {
            texture,
            configuration,
        }) = pending_texture
        {
            let Some(staging_buffer) = context_data.get_or_make_available_buffer(&configuration)
            else {
                warn!("Failure obtaining available staging buffer");
                sender
                    .send(SharedSnapshot::cleared(configuration.size))
                    .unwrap();
                return;
            };

            let epoch = context_data.next_epoch();
            let wgpu_image_map = self.wgpu_image_map.clone();
            drop(webgpu_contexts);
            self.texture_download(
                texture,
                staging_buffer,
                configuration.clone(),
                move |result| {
                    let snapshot = result
                        .as_ref()
                        .ok()
                        .and_then(|mb| mb.snapshot())
                        .map(|snapshot| snapshot.to_shared())
                        .unwrap_or_else(|| SharedSnapshot::cleared(configuration.size));
                    let _ = sender.send(snapshot);
                    let (stale, retired_slot_ids) = {
                        let mut webgpu_contexts = wgpu_image_map.contexts();
                        if let Some(context_data) = webgpu_contexts.get_mut(&context_id) {
                            match result {
                                Ok(mapped_buffer) => {
                                    // If this context is presenting via NativeTexture, do not
                                    // overwrite its active native presentation with a Buffer one;
                                    // simply recycle the temporary staging buffer.
                                    if matches!(
                                        context_data.presentation,
                                        Some(Presentation::Native { .. })
                                    ) {
                                        (
                                            Some(PresentationStagingBuffer::new(
                                                epoch,
                                                mapped_buffer,
                                            )),
                                            Vec::new(),
                                        )
                                    } else {
                                        context_data.replace_presentation(Presentation::Buffer(
                                            PresentationStagingBuffer::new(epoch, mapped_buffer),
                                        ))
                                    }
                                },
                                Err(staging_buffer) => {
                                    context_data.return_staging_buffer(staging_buffer);
                                    (None, Vec::new())
                                },
                            }
                        } else {
                            (None, Vec::new())
                        }
                    };
                    if !retired_slot_ids.is_empty() {
                        wgpu_image_map.queue_gl_deletes(retired_slot_ids);
                    }
                    recycle_stale_presentation(&wgpu_image_map, context_id, stale);
                },
            );
        } else {
            match context_data.presentation.as_ref() {
                Some(Presentation::Buffer(presentation_staging_buffer)) => {
                    let snapshot = presentation_staging_buffer
                        .mapped_buffer
                        .snapshot()
                        .unwrap_or_else(Snapshot::empty)
                        .into_shared();
                    drop(webgpu_contexts);
                    let _ = sender.send(snapshot);
                },
                Some(Presentation::Native {
                    slot_id, config, ..
                }) => {
                    let slot_id = *slot_id;
                    let config = config.clone();
                    let Some(staging_buffer) = context_data.get_or_make_available_buffer(&config)
                    else {
                        warn!("Failure obtaining available staging buffer for native readback");
                        drop(webgpu_contexts);
                        let _ = sender.send(SharedSnapshot::cleared(config.size));
                        return;
                    };
                    let Some(slot) = context_data.native_pool.slot_mut(slot_id) else {
                        context_data.return_staging_buffer(staging_buffer);
                        drop(webgpu_contexts);
                        let _ = sender.send(Snapshot::empty().into_shared());
                        return;
                    };
                    slot.lifecycle.active_readbacks += 1;
                    let slot_texture = slot.texture.clone();
                    let tracked_state = slot.tracked_state;
                    let wgpu_image_map = self.wgpu_image_map.clone();
                    drop(webgpu_contexts);

                    self.native_slot_download(
                        slot_texture,
                        tracked_state,
                        staging_buffer,
                        config.clone(),
                        move |result, copy_succeeded| {
                            let snapshot = result
                                .as_ref()
                                .ok()
                                .and_then(|mb| mb.snapshot())
                                .map(|snapshot| snapshot.to_shared())
                                .unwrap_or_else(|| SharedSnapshot::cleared(config.size));
                            let _ = sender.send(snapshot);

                            let staging_to_return = match result {
                                Ok(mapped_buffer) => {
                                    // Unmap outside `contexts` lock.
                                    mapped_buffer.buffer.0.unmap();
                                    StagingBuffer::Available(mapped_buffer.buffer)
                                },
                                Err(staging_buffer) => staging_buffer,
                            };

                            let retired_slot_ids = {
                                let mut contexts = wgpu_image_map.contexts();
                                if let Some(context_data) = contexts.get_mut(&context_id) {
                                    context_data.return_staging_buffer(staging_to_return);
                                    context_data
                                        .native_pool
                                        .finish_readback(slot_id, copy_succeeded)
                                } else {
                                    Vec::new()
                                }
                            };
                            if !retired_slot_ids.is_empty() {
                                wgpu_image_map.queue_gl_deletes(retired_slot_ids);
                            }
                        },
                    );
                },
                None => {
                    drop(webgpu_contexts);
                    let _ = sender.send(Snapshot::empty().into_shared());
                },
            }
        }
    }

    /// Presents the canvas frame to WebRender, using the zero-copy GPU `ExternalImageType::TextureHandle`
    /// path whenever supported and falling back seamlessly to the CPU `StagingBuffer` (`ExternalImageType::Buffer`)
    /// path on headless/software renderers or unsupported drivers.
    pub(crate) fn present(
        &self,
        context_id: WebGPUContextId,
        pending_texture: Option<ResolvedPendingTexture>,
        size: Size2D<u32>,
        canvas_epoch: Epoch,
    ) {
        let Some(PendingTexture {
            texture,
            configuration,
        }) = pending_texture
        else {
            let (image_key, stale, retired_slot_ids) = {
                let mut webgpu_contexts = self.wgpu_image_map.contexts();
                let Some(context_data) = webgpu_contexts.get_mut(&context_id) else {
                    return;
                };
                let Some(image_key) = context_data.image_key else {
                    return;
                };
                let (stale, retired) = context_data.clear_presentation();
                (image_key, stale, retired)
            };
            if !retired_slot_ids.is_empty() {
                self.wgpu_image_map.queue_gl_deletes(retired_slot_ids);
            }
            recycle_stale_presentation(&self.wgpu_image_map, context_id, stale);
            self.paint_api.update_image(
                image_key,
                ImageDescriptor {
                    format: ImageFormat::BGRA8,
                    size: size.cast_unit().cast(),
                    stride: None,
                    offset: 0,
                    flags: ImageDescriptorFlags::empty(),
                },
                SerializableImageData::External(buffer_image_data(context_id)),
                Some(canvas_epoch),
            );
            return;
        };

        // Try native zero-copy GPU-to-GPU presentation first.
        if let Some(caps) = self.wgpu_image_map.gl_interop_caps()
            && caps.enabled
            && native_surface::image_format_to_wgpu(configuration.format).is_some()
            && configuration.size.width > 0
            && configuration.size.height > 0
        {
            if self.try_present_native(context_id, &texture, &configuration, canvas_epoch, &caps) {
                return;
            }
        }

        // Fallback: CPU staging buffer (`ExternalImageType::Buffer`).
        self.present_buffer(context_id, texture, configuration, canvas_epoch);
    }

    /// Attempts to present via the zero-copy native shared-texture pool.
    ///
    /// Returns `true` if the frame was handed off (or the context no longer exists); returns
    /// `false` if the caller should immediately present this same frame via [`Self::present_buffer`].
    fn try_present_native(
        &self,
        context_id: WebGPUContextId,
        src_texture: &Arc<Texture>,
        configuration: &ResolvedContextConfiguration,
        canvas_epoch: Epoch,
        caps: &GlInteropCaps,
    ) -> bool {
        let spec = SurfaceSpec {
            width: configuration.size.width,
            height: configuration.size.height,
            format: configuration.format,
            is_opaque: configuration.is_opaque,
        };

        enum SlotPlan {
            UseExisting {
                image_key: ImageKey,
                epoch: Epoch,
                slot_id: u64,
                slot_texture: Arc<Texture>,
                tracked_state: TextureUses,
            },
            AllocateNew {
                image_key: ImageKey,
                epoch: Epoch,
            },
            Fallback,
        }

        let (plan, retired_on_resize) = {
            let mut contexts = self.wgpu_image_map.contexts();
            let Some(context_data) = contexts.get_mut(&context_id) else {
                return true;
            };
            let Some(image_key) = context_data.image_key else {
                return true;
            };
            if context_data.native_pool.native_disabled {
                (SlotPlan::Fallback, Vec::new())
            } else {
                let retired = context_data
                    .native_pool
                    .retire_incompatible(&configuration.device, spec);
                if let Some((slot_id, slot_texture, tracked_state)) = context_data
                    .native_pool
                    .acquire_reusable(&configuration.device, spec)
                {
                    let epoch = context_data.next_epoch();
                    (
                        SlotPlan::UseExisting {
                            image_key,
                            epoch,
                            slot_id,
                            slot_texture,
                            tracked_state,
                        },
                        retired,
                    )
                } else if context_data.native_pool.active_compatible_count() < NATIVE_POOL_MAX_SLOTS
                {
                    let epoch = context_data.next_epoch();
                    (SlotPlan::AllocateNew { image_key, epoch }, retired)
                } else {
                    debug!(
                        "All {} native WebGPU presentation slots are busy; falling back to buffer for this frame",
                        NATIVE_POOL_MAX_SLOTS
                    );
                    (SlotPlan::Fallback, retired)
                }
            }
        };

        if !retired_on_resize.is_empty() {
            self.wgpu_image_map.queue_gl_deletes(retired_on_resize);
        }

        let (image_key, epoch, slot_id, slot_texture, tracked_state) = match plan {
            SlotPlan::Fallback => return false,
            SlotPlan::UseExisting {
                image_key,
                epoch,
                slot_id,
                slot_texture,
                tracked_state,
            } => (image_key, epoch, slot_id, slot_texture, tracked_state),
            SlotPlan::AllocateNew { image_key, epoch } => {
                match native_surface::allocate_native_surface(&configuration.device, spec, caps) {
                    Ok((slot_texture, handle)) => {
                        let slot_id = native_surface::next_slot_id();
                        let mut contexts = self.wgpu_image_map.contexts();
                        let Some(context_data) = contexts.get_mut(&context_id) else {
                            return true;
                        };
                        if context_data.native_pool.native_disabled {
                            return false;
                        }
                        context_data.native_pool.slots.push(NativePresentationSlot {
                            slot_id,
                            spec,
                            device: configuration.device.clone(),
                            texture: slot_texture.clone(),
                            handle,
                            lifecycle: SlotLifecycle::new_in_flight(),
                            tracked_state: TextureUses::COPY_DST,
                        });
                        (
                            image_key,
                            epoch,
                            slot_id,
                            slot_texture,
                            TextureUses::COPY_DST,
                        )
                    },
                    Err(reason) => {
                        debug!(
                            "WebGPU native surface allocation failed ({reason}); disabling native interop for context"
                        );
                        if let Some(context_data) =
                            self.wgpu_image_map.contexts().get_mut(&context_id)
                        {
                            context_data.native_pool.native_disabled = true;
                        }
                        return false;
                    },
                }
            },
        };

        let cmd_buffers = match native_surface::record_present_copy(
            &configuration.device,
            src_texture.clone(),
            slot_texture,
            spec,
            tracked_state,
        ) {
            Ok(cmds) => cmds,
            Err(err) => {
                warn!(
                    "WebGPU native present copy recording failed ({err}); falling back to buffer"
                );
                let retired = {
                    let mut contexts = self.wgpu_image_map.contexts();
                    if let Some(context_data) = contexts.get_mut(&context_id) {
                        context_data.native_pool.native_disabled = true;
                        context_data.native_pool.discard_in_flight(slot_id)
                    } else {
                        Vec::new()
                    }
                };
                if !retired.is_empty() {
                    self.wgpu_image_map.queue_gl_deletes(retired);
                }
                return false;
            },
        };

        configuration
            .device
            .push_error_scope(webgpu_traits::ErrorFilter::Validation);
        configuration.queue.submit(&cmd_buffers);
        if let Ok(Some(err)) = configuration.device.pop_error_scope() {
            warn!("WebGPU native present submit failed ({err:?}); falling back to buffer");
            let retired = {
                let mut contexts = self.wgpu_image_map.contexts();
                if let Some(context_data) = contexts.get_mut(&context_id) {
                    context_data.native_pool.native_disabled = true;
                    context_data.native_pool.discard_in_flight(slot_id)
                } else {
                    Vec::new()
                }
            };
            if !retired.is_empty() {
                self.wgpu_image_map.queue_gl_deletes(retired);
            }
            return false;
        }

        let token = self.poller.token();
        let wgpu_image_map = self.wgpu_image_map.clone();
        let paint_api = self.paint_api.clone();
        let image_buffer_kind = caps.image_buffer_kind;
        let config_for_cb = configuration.clone();
        configuration
            .queue
            .on_submitted_work_done(Box::new(move || {
                drop(token);
                enum UpdateAction {
                    None,
                    Native,
                    FallbackBuffer,
                }
                let (stale_buffer, retired_slot_ids, action) = {
                    let mut contexts = wgpu_image_map.contexts();
                    if let Some(context_data) = contexts.get_mut(&context_id) {
                        if context_data.native_pool.native_disabled {
                            let mut retired = context_data.native_pool.discard_in_flight(slot_id);
                            let (stale_buf, cleared_retired) = context_data.clear_presentation();
                            retired.extend(cleared_retired);
                            (stale_buf, retired, UpdateAction::FallbackBuffer)
                        } else if epoch < context_data.presentation_epoch() {
                            let retired = context_data.native_pool.discard_in_flight(slot_id);
                            (None, retired, UpdateAction::None)
                        } else {
                            if let Some(slot) = context_data.native_pool.slot_mut(slot_id) {
                                slot.tracked_state = TextureUses::COPY_DST;
                                slot.lifecycle.on_wgpu_presented();
                            }
                            let (stale_buf, retired) =
                                context_data.replace_presentation(Presentation::Native {
                                    epoch,
                                    slot_id,
                                    config: config_for_cb.clone(),
                                });
                            (stale_buf, retired, UpdateAction::Native)
                        }
                    } else {
                        (None, Vec::new(), UpdateAction::None)
                    }
                };
                if !retired_slot_ids.is_empty() {
                    wgpu_image_map.queue_gl_deletes(retired_slot_ids);
                }
                recycle_stale_presentation(&wgpu_image_map, context_id, stale_buffer);
                match action {
                    UpdateAction::Native => {
                        paint_api.update_image(
                            image_key,
                            native_image_descriptor(&config_for_cb),
                            SerializableImageData::External(native_image_data(
                                context_id,
                                image_buffer_kind,
                            )),
                            Some(canvas_epoch),
                        );
                    },
                    UpdateAction::FallbackBuffer => {
                        paint_api.update_image(
                            image_key,
                            config_for_cb.into(),
                            SerializableImageData::External(buffer_image_data(context_id)),
                            Some(canvas_epoch),
                        );
                    },
                    UpdateAction::None => {},
                }
            }));
        self.poller.wake();
        true
    }

    fn present_buffer(
        &self,
        context_id: WebGPUContextId,
        texture: Arc<Texture>,
        configuration: ResolvedContextConfiguration,
        canvas_epoch: Epoch,
    ) {
        let mut webgpu_contexts = self.wgpu_image_map.contexts();
        let Some(context_data) = webgpu_contexts.get_mut(&context_id) else {
            return;
        };
        let Some(image_key) = context_data.image_key else {
            return;
        };

        let Some(staging_buffer) = context_data.get_or_make_available_buffer(&configuration) else {
            warn!("Failure obtaining available staging buffer");
            let (stale, retired_slot_ids) = context_data.clear_presentation();
            drop(webgpu_contexts);
            if !retired_slot_ids.is_empty() {
                self.wgpu_image_map.queue_gl_deletes(retired_slot_ids);
            }
            recycle_stale_presentation(&self.wgpu_image_map, context_id, stale);
            self.paint_api.update_image(
                image_key,
                configuration.into(),
                SerializableImageData::External(buffer_image_data(context_id)),
                Some(canvas_epoch),
            );
            return;
        };
        let epoch = context_data.next_epoch();
        let wgpu_image_map = self.wgpu_image_map.clone();
        let paint_api = self.paint_api.clone();
        drop(webgpu_contexts);
        self.texture_download(
            texture,
            staging_buffer,
            configuration.clone(),
            move |result| {
                let (stale, retired_slot_ids, context_alive) = {
                    let mut webgpu_contexts = wgpu_image_map.contexts();
                    if let Some(context_data) = webgpu_contexts.get_mut(&context_id) {
                        let (stale, retired) = match result {
                            Ok(mapped_buffer) => {
                                context_data.replace_presentation(Presentation::Buffer(
                                    PresentationStagingBuffer::new(epoch, mapped_buffer),
                                ))
                            },
                            Err(staging_buffer) => {
                                context_data.return_staging_buffer(staging_buffer);
                                context_data.clear_presentation()
                            },
                        };
                        (stale, retired, true)
                    } else {
                        (None, Vec::new(), false)
                    }
                };
                if !retired_slot_ids.is_empty() {
                    wgpu_image_map.queue_gl_deletes(retired_slot_ids);
                }
                recycle_stale_presentation(&wgpu_image_map, context_id, stale);
                if context_alive {
                    // update image in WR
                    paint_api.update_image(
                        image_key,
                        configuration.into(),
                        SerializableImageData::External(buffer_image_data(context_id)),
                        Some(canvas_epoch),
                    );
                }
            },
        );
    }

    /// Reads back a presented native GPU slot into `staging_buffer`, keeping Vulkan/DX12
    /// layout/queue-family ownership consistent with `wgpu-core`'s internal resource tracker.
    ///
    /// `callback` is guaranteed to be called with `(result, copy_succeeded)`.
    fn native_slot_download(
        &self,
        slot_texture: Arc<Texture>,
        tracked_state: TextureUses,
        mut staging_buffer: StagingBuffer,
        config: ResolvedContextConfiguration,
        callback: impl FnOnce(Result<MappedBuffer, StagingBuffer>, bool) + Send + 'static,
    ) {
        if staging_buffer.ensure_available(&config).is_err() {
            return callback(Err(staging_buffer), false);
        }
        let StagingBuffer::Available(buffer) = &staging_buffer else {
            unreachable!("`ensure_available` should make buffer available")
        };
        let buffer = buffer.0.clone();
        let buffer_size = buffer.size();

        let Ok(cmd_buffers) = native_surface::record_readback_commands(
            &config.device,
            slot_texture,
            buffer.clone(),
            config.size,
            config.stride(),
            tracked_state,
        ) else {
            return callback(Err(staging_buffer), false);
        };

        {
            config
                .device
                .push_error_scope(webgpu_traits::ErrorFilter::Validation);
            config.queue.submit(&cmd_buffers);
            if let Ok(Some(_)) = config.device.pop_error_scope() {
                return callback(Err(staging_buffer), false);
            }
        }

        let t = std::mem::take(&mut staging_buffer);
        staging_buffer = match t {
            StagingBuffer::Available(buffer) => StagingBuffer::Mapping(buffer),
            _ => unreachable!("`ensure_available` should make buffer available"),
        };
        let map_callback = {
            let token = self.poller.token();
            Box::new(move |result: Result<HostMap, BufferAccessError>| {
                drop(token);
                let result = match staging_buffer {
                    StagingBuffer::Mapping(buffer) => match result {
                        Ok(_) => Ok(MappedBuffer {
                            buffer,
                            image_size: config.size,
                            image_format: config.format,
                            is_opaque: config.is_opaque,
                        }),
                        Err(_) => Err(StagingBuffer::Available(buffer)),
                    },
                    _ => {
                        unreachable!("Mapping buffer should have StagingBuffer::Mapping state")
                    },
                };
                callback(result, true);
            })
        };
        {
            config
                .device
                .push_error_scope(webgpu_traits::ErrorFilter::Validation);
            buffer.map_async(HostMap::Read, 0, Some(buffer_size), Some(map_callback));
            self.poller.wake();
            let _ = config.device.pop_error_scope();
        }
    }

    /// Copies data from provided texture using `encoder_id` to the provided [`StagingBuffer`].
    ///
    /// `callback` is guaranteed to be called.
    ///
    /// Returns a [`StagingBuffer`] with the [`StagingBuffer::Mapping`] state
    /// on success or [`StagingBuffer::Available`] on failure.
    fn texture_download(
        &self,
        texture: Arc<Texture>,
        mut staging_buffer: StagingBuffer,
        config: ResolvedContextConfiguration,
        callback: impl FnOnce(Result<MappedBuffer, StagingBuffer>) + Send + 'static,
    ) {
        let Ok(command_buffer) =
            staging_buffer.prepare_load_texture_command_buffer(texture, &config)
        else {
            return callback(Err(staging_buffer));
        };
        let StagingBuffer::Available(buffer) = &staging_buffer else {
            unreachable!("`prepare_load_texture_command_buffer` should make buffer available")
        };
        let buffer = buffer.0.clone();
        let buffer_size = buffer.size();
        {
            config
                .device
                .push_error_scope(webgpu_traits::ErrorFilter::Validation);
            config.queue.submit(&[command_buffer]);
            if let Ok(Some(_)) = config.device.pop_error_scope() {
                return callback(Err(staging_buffer));
            }
        }
        let t = std::mem::take(&mut staging_buffer);
        staging_buffer = match t {
            StagingBuffer::Available(buffer) => StagingBuffer::Mapping(buffer),
            _ => unreachable!("`prepare_load_texture_command_buffer` should make buffer available"),
        };
        let map_callback = {
            let token = self.poller.token();
            Box::new(move |result: Result<HostMap, BufferAccessError>| {
                drop(token);
                let result = match staging_buffer {
                    StagingBuffer::Mapping(buffer) => match result {
                        Ok(_) => Ok(MappedBuffer {
                            buffer,
                            image_size: config.size,
                            image_format: config.format,
                            is_opaque: config.is_opaque,
                        }),
                        Err(_) => Err(StagingBuffer::Available(buffer)),
                    },
                    _ => {
                        unreachable!("Mapping buffer should have StagingBufferState::Mapping state")
                    },
                };
                callback(result);
            })
        };
        {
            config
                .device
                .push_error_scope(webgpu_traits::ErrorFilter::Validation);

            buffer.map_async(HostMap::Read, 0, Some(buffer_size), Some(map_callback));
            self.poller.wake();
            // ignore errors here as they will be reported in the callback
            let _ = config.device.pop_error_scope();
        }
    }

    pub(crate) fn destroy_context(&mut self, context_id: WebGPUContextId) {
        let context_data = self.wgpu_image_map.contexts().remove(&context_id);
        if let Some(context_data) = context_data {
            let retired_slot_ids = context_data.destroy(&self.paint_api);
            if !retired_slot_ids.is_empty() {
                self.wgpu_image_map.queue_gl_deletes(retired_slot_ids);
            }
        }
    }
}
