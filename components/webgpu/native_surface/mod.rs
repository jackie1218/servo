/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Cross-platform zero-copy WebGPU → WebRender presentation surface interop.
//!
//! Supported platforms:
//! - Linux: Vulkan DMA-BUF (`VK_EXT_image_drm_format_modifier`) → EGL (`EGL_LINUX_DMA_BUF_EXT`) → `GL_TEXTURE_2D`
//! - macOS: Metal (`MTLTexture` backed by `IOSurfaceRef`) → CGL (`CGLTexImageIOSurface2D`) → `GL_TEXTURE_RECTANGLE`
//! - Windows: DX12 shared NT `HANDLE` → ANGLE D3D11 (`ID3D11Device1::OpenSharedResource1` + `EGL_D3D_TEXTURE_ANGLE`) → `GL_TEXTURE_2D`
//!
//! Threading invariants:
//! - All GL / EGL / CGL / ANGLE calls happen strictly on the Paint / WebRender thread inside
//!   [`WebGpuExternalImages`].
//! - All Vulkan / Metal / DX12 allocations and command recording happen strictly on the `WGPU`
//!   thread (or readback callbacks).
//! - Software renderers (`llvmpipe`, `softpipe`, `swrast`, `SwiftShader`,
//!   `Microsoft Basic Render Driver`, `WARP`, `Apple Software`) and unsupported drivers
//!   automatically disable native interop and fall back to `ExternalImageType::Buffer`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use euclid::default::Size2D;
use glow::HasContext as _;
use log::{debug, info};
use paint_api::rendering_context::RenderingContext;
use webgpu_traits::{
    CommandBufferDescriptor, CommandEncoderDescriptor, Extent3d, Origin3d, TextureAspect,
};
use webrender_api::{ImageBufferKind, ImageFormat};
use wgpu_core::command::CommandBuffer;
use wgpu_core::device::Device;
use wgpu_core::resource::{Buffer as CoreBuffer, Texture as CoreTexture};
use wgpu_types::TextureUses;

#[cfg(target_os = "linux")]
pub(crate) mod linux;
#[cfg(target_os = "macos")]
pub(crate) mod macos;
#[cfg(target_os = "windows")]
pub(crate) mod windows;

/// Maximum number of native GPU presentation slots lazily allocated per canvas context.
/// Steady-state rendering typically uses 2–3 slots; allowing up to 6 avoids transient stalls
/// under deep triple-buffered compositors or high-FPS rendering while keeping VRAM bounded.
pub(crate) const NATIVE_POOL_MAX_SLOTS: usize = 6;

static NEXT_SLOT_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_slot_id() -> u64 {
    NEXT_SLOT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Geometry, pixel format, and alpha configuration of a native shared presentation surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SurfaceSpec {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: ImageFormat,
    pub(crate) is_opaque: bool,
}

impl SurfaceSpec {
    pub(crate) fn size2d(&self) -> Size2D<u32> {
        Size2D::new(self.width, self.height)
    }
}

/// Maps a WebRender canvas [`ImageFormat`] to the corresponding WebGPU [`wgpu_types::TextureFormat`].
pub(crate) fn image_format_to_wgpu(format: ImageFormat) -> Option<wgpu_types::TextureFormat> {
    match format {
        ImageFormat::BGRA8 => Some(wgpu_types::TextureFormat::Bgra8Unorm),
        ImageFormat::RGBA8 => Some(wgpu_types::TextureFormat::Rgba8Unorm),
        _ => None,
    }
}

/// Returns `true` if the OpenGL / GLES `GL_RENDERER` string identifies a software rasterizer
/// where cross-API GPU handle sharing cannot work or would be counterproductive.
pub(crate) fn is_software_gl_renderer(renderer: &str) -> bool {
    let lower = renderer.to_ascii_lowercase();
    if lower.contains("llvmpipe")
        || lower.contains("softpipe")
        || lower.contains("swrast")
        || lower.contains("swiftshader")
        || lower.contains("microsoft basic render driver")
        || lower.contains("apple software")
    {
        return true;
    }
    // Match standalone "warp" token (e.g. "D3D11 WARP", "ANGLE (Microsoft, ..., WARP)") without
    // accidentally matching unrelated hardware names.
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| token == "warp")
}

/// Lifecycle state of a single native presentation slot in a context's presentation pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotState {
    /// Available for the `WGPU` thread to copy a new frame into.
    Free,
    /// `WGPU` thread has submitted a copy into this slot and is waiting for `on_submitted_work_done`.
    InFlightWgpu,
    /// Holds the latest completed frame and is ready for WebRender to `lock()`.
    ReadyForWr,
    /// Currently locked by WebRender between `ExternalImageHandler::lock()` and `unlock()`.
    LockedByWr,
    /// Superseded by a newer frame while one or more GL draws referencing this slot have not yet
    /// signaled their `glFenceSync`.
    RetiringGl,
}

/// Pure state-machine metadata for a native presentation slot (separated so unit tests can
/// exercise every transition without needing a live GPU device).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotLifecycle {
    pub(crate) state: SlotState,
    pub(crate) gl_reads_in_flight: usize,
    pub(crate) active_readbacks: usize,
    pub(crate) retire_on_free: bool,
}

impl SlotLifecycle {
    pub(crate) const fn new_in_flight() -> Self {
        Self {
            state: SlotState::InFlightWgpu,
            gl_reads_in_flight: 0,
            active_readbacks: 0,
            retire_on_free: false,
        }
    }

    pub(crate) const fn is_reusable(&self) -> bool {
        !self.retire_on_free
            && matches!(self.state, SlotState::Free)
            && self.gl_reads_in_flight == 0
            && self.active_readbacks == 0
    }

    pub(crate) const fn can_retire_now(&self) -> bool {
        self.retire_on_free
            && matches!(self.state, SlotState::Free)
            && self.gl_reads_in_flight == 0
            && self.active_readbacks == 0
    }

    /// Called when this slot finishes its WGPU submission and becomes the active presented slot.
    pub(crate) fn on_wgpu_presented(&mut self) {
        self.state = SlotState::ReadyForWr;
    }

    /// Called when this slot's WGPU submission was superseded before completion (stale epoch) or
    /// failed before submission.
    pub(crate) fn on_wgpu_discarded(&mut self) {
        self.state = if self.gl_reads_in_flight > 0 {
            SlotState::RetiringGl
        } else {
            SlotState::Free
        };
    }

    /// Called when this previously active slot is replaced by a newer presentation (or cleared).
    pub(crate) fn on_superseded(&mut self) {
        match self.state {
            SlotState::LockedByWr => {
                // Keep `LockedByWr`; `on_wr_unlock(is_still_active = false, ...)` will transition
                // it to `RetiringGl` or `Free`.
            },
            SlotState::ReadyForWr => {
                self.state = if self.gl_reads_in_flight > 0 {
                    SlotState::RetiringGl
                } else {
                    SlotState::Free
                };
            },
            SlotState::Free | SlotState::InFlightWgpu | SlotState::RetiringGl => {},
        }
    }

    /// Called on `WebRenderExternalImageApi::lock()`.
    pub(crate) fn on_wr_lock(&mut self) {
        self.state = SlotState::LockedByWr;
    }

    /// Called on `WebRenderExternalImageApi::unlock()`.
    pub(crate) fn on_wr_unlock(&mut self, is_still_active: bool, fence_inserted: bool) {
        if fence_inserted {
            self.gl_reads_in_flight += 1;
        }
        if is_still_active {
            self.state = SlotState::ReadyForWr;
        } else {
            self.state = if self.gl_reads_in_flight > 0 {
                SlotState::RetiringGl
            } else {
                SlotState::Free
            };
        }
    }

    /// Called when a GL sync fence associated with an earlier `unlock()` signals complete.
    pub(crate) fn on_gl_fence_signaled(&mut self) {
        self.gl_reads_in_flight = self.gl_reads_in_flight.saturating_sub(1);
        if self.state == SlotState::RetiringGl && self.gl_reads_in_flight == 0 {
            self.state = SlotState::Free;
        }
    }
}

/// Deferred GL-thread cleanup request for an obsolete or destroyed native presentation slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingGlDelete {
    pub(crate) slot_id: u64,
}

/// A single OS-backed shared GPU texture in a canvas context's presentation pool.
pub(crate) struct NativePresentationSlot {
    pub(crate) slot_id: u64,
    pub(crate) spec: SurfaceSpec,
    pub(crate) device: Arc<Device>,
    pub(crate) texture: Arc<CoreTexture>,
    pub(crate) handle: NativeSurfaceHandle,
    pub(crate) lifecycle: SlotLifecycle,
    /// Last `wgpu-core` tracked usage of `texture` (`COPY_DST` after `present()`, `COPY_SRC`
    /// after an on-demand `get_image()` readback). Used to keep raw HAL acquire/release barriers
    /// strictly consistent with `wgpu-core`'s internal resource tracker.
    pub(crate) tracked_state: TextureUses,
}

/// Platform-specific GL interop capabilities probed once on the Paint/GL thread and shared
/// read-only (`Arc<GlInteropCaps>`) with the `WGPU` thread.
#[derive(Debug)]
pub(crate) struct GlInteropCaps {
    pub(crate) enabled: bool,
    pub(crate) image_buffer_kind: ImageBufferKind,
    #[cfg(target_os = "linux")]
    pub(crate) platform: Option<linux::LinuxGlCaps>,
    #[cfg(target_os = "macos")]
    pub(crate) platform: Option<macos::MacOsGlCaps>,
    #[cfg(target_os = "windows")]
    pub(crate) platform: Option<windows::WindowsGlCaps>,
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    pub(crate) platform: Option<()>,
}

impl GlInteropCaps {
    pub(crate) fn disabled() -> Self {
        Self {
            enabled: false,
            image_buffer_kind: ImageBufferKind::Texture2D,
            platform: None,
        }
    }
}

/// Cross-thread handle to an exported OS-backed GPU surface.
pub(crate) enum NativeSurfaceHandle {
    #[cfg(target_os = "linux")]
    LinuxDmaBuf(linux::DmaBufHandle),
    #[cfg(target_os = "macos")]
    MacOsIoSurface(macos::IoSurfaceHandle),
    #[cfg(target_os = "windows")]
    WindowsSharedHandle(windows::SharedNtHandle),
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    Unsupported,
}

/// Paint/GL-thread-only cached import of a [`NativeSurfaceHandle`].
pub(crate) struct GlImportedTexture {
    pub(crate) gl_texture: glow::NativeTexture,
    #[cfg(target_os = "linux")]
    pub(crate) platform: linux::LinuxImportedTexture,
    #[cfg(target_os = "macos")]
    pub(crate) platform: macos::MacOsImportedTexture,
    #[cfg(target_os = "windows")]
    pub(crate) platform: windows::WindowsImportedTexture,
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    pub(crate) platform: (),
}

/// Paint/GL-thread-only importer responsible for lazily importing [`NativeSurfaceHandle`]s into
/// GL textures and tearing them down on the GL thread.
pub(crate) struct PlatformGlImporter {
    #[cfg(target_os = "linux")]
    inner: linux::LinuxGlImporter,
    #[cfg(target_os = "macos")]
    inner: macos::MacOsGlImporter,
    #[cfg(target_os = "windows")]
    inner: windows::WindowsGlImporter,
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    inner: (),
}

impl PlatformGlImporter {
    pub(crate) fn import_texture(
        &self,
        gl: &glow::Context,
        handle: &NativeSurfaceHandle,
    ) -> Result<GlImportedTexture, String> {
        #[cfg(target_os = "linux")]
        {
            let NativeSurfaceHandle::LinuxDmaBuf(dmabuf) = handle;
            let (gl_texture, platform) = self.inner.import_texture(gl, dmabuf)?;
            Ok(GlImportedTexture {
                gl_texture,
                platform,
            })
        }
        #[cfg(target_os = "macos")]
        {
            let NativeSurfaceHandle::MacOsIoSurface(iosurface) = handle;
            let (gl_texture, platform) = self.inner.import_texture(gl, iosurface)?;
            Ok(GlImportedTexture {
                gl_texture,
                platform,
            })
        }
        #[cfg(target_os = "windows")]
        {
            let NativeSurfaceHandle::WindowsSharedHandle(shared) = handle;
            let (gl_texture, platform) = self.inner.import_texture(gl, shared)?;
            Ok(GlImportedTexture {
                gl_texture,
                platform,
            })
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        {
            let _ = (gl, handle, &self.inner);
            Err("Native WebGPU zero-copy is unsupported on this platform".into())
        }
    }

    pub(crate) fn destroy_texture(&self, gl: &glow::Context, imported: GlImportedTexture) {
        #[cfg(target_os = "linux")]
        {
            self.inner
                .destroy_texture(gl, imported.gl_texture, imported.platform);
        }
        #[cfg(target_os = "macos")]
        {
            self.inner
                .destroy_texture(gl, imported.gl_texture, imported.platform);
        }
        #[cfg(target_os = "windows")]
        {
            self.inner
                .destroy_texture(gl, imported.gl_texture, imported.platform);
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        {
            let _ = (&self.inner, imported.platform);
            unsafe { gl.delete_texture(imported.gl_texture) };
        }
    }
}

/// Probes Paint-thread OpenGL / EGL / CGL / ANGLE capabilities once at `Painter` initialization.
///
/// Must be called on the Paint/WebRender thread while `rendering_context` is current.
pub(crate) fn probe_gl_interop(
    rendering_context: &dyn RenderingContext,
) -> (GlInteropCaps, Option<PlatformGlImporter>) {
    if std::env::var_os("ASTRALIS_DISABLE_WEBGPU_ZEROCOPY").is_some()
        || std::env::var_os("SERVO_DISABLE_WEBGPU_ZEROCOPY").is_some()
    {
        info!("WebGPU zero-copy presentation disabled by environment variable");
        return (GlInteropCaps::disabled(), None);
    }

    let gl = rendering_context.glow_gl_api();
    let renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
    if renderer.is_empty() || is_software_gl_renderer(&renderer) {
        debug!(
            "WebGPU zero-copy presentation disabled for software/headless GL renderer: {:?}",
            renderer
        );
        return (GlInteropCaps::disabled(), None);
    }

    #[cfg(target_os = "linux")]
    {
        match linux::probe_gl_caps(&gl) {
            Ok((platform_caps, importer)) => {
                info!(
                    "WebGPU zero-copy presentation enabled (Linux Vulkan DMA-BUF → EGL, GL renderer: {})",
                    renderer
                );
                (
                    GlInteropCaps {
                        enabled: true,
                        image_buffer_kind: ImageBufferKind::Texture2D,
                        platform: Some(platform_caps),
                    },
                    Some(PlatformGlImporter { inner: importer }),
                )
            },
            Err(reason) => {
                debug!(
                    "WebGPU zero-copy presentation unavailable on Linux ({reason}); using Buffer fallback"
                );
                (GlInteropCaps::disabled(), None)
            },
        }
    }

    #[cfg(target_os = "macos")]
    {
        match macos::probe_gl_caps(&gl) {
            Ok((platform_caps, importer)) => {
                info!(
                    "WebGPU zero-copy presentation enabled (macOS Metal IOSurface → CGL, GL renderer: {})",
                    renderer
                );
                (
                    GlInteropCaps {
                        enabled: true,
                        image_buffer_kind: ImageBufferKind::TextureRect,
                        platform: Some(platform_caps),
                    },
                    Some(PlatformGlImporter { inner: importer }),
                )
            },
            Err(reason) => {
                debug!(
                    "WebGPU zero-copy presentation unavailable on macOS ({reason}); using Buffer fallback"
                );
                (GlInteropCaps::disabled(), None)
            },
        }
    }

    #[cfg(target_os = "windows")]
    {
        match windows::probe_gl_caps(&gl) {
            Ok((platform_caps, importer)) => {
                info!(
                    "WebGPU zero-copy presentation enabled (Windows DX12 NT HANDLE → ANGLE D3D11, GL renderer: {})",
                    renderer
                );
                (
                    GlInteropCaps {
                        enabled: true,
                        image_buffer_kind: ImageBufferKind::Texture2D,
                        platform: Some(platform_caps),
                    },
                    Some(PlatformGlImporter { inner: importer }),
                )
            },
            Err(reason) => {
                debug!(
                    "WebGPU zero-copy presentation unavailable on Windows ({reason}); using Buffer fallback"
                );
                (GlInteropCaps::disabled(), None)
            },
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        (GlInteropCaps::disabled(), None)
    }
}

/// Allocates a new OS-backed shared GPU texture on the `WGPU` thread and wraps it as a `wgpu-core`
/// texture (`TextureUses::COPY_DST | TextureUses::COPY_SRC`, initial tracked state `COPY_DST`).
pub(crate) fn allocate_native_surface(
    device: &Arc<Device>,
    spec: SurfaceSpec,
    caps: &GlInteropCaps,
) -> Result<(Arc<CoreTexture>, NativeSurfaceHandle), String> {
    if !caps.enabled {
        return Err("GL interop caps disabled".into());
    }
    if spec.width == 0 || spec.height == 0 {
        return Err("Zero-sized surface cannot be allocated".into());
    }

    #[cfg(target_os = "linux")]
    {
        let platform_caps = caps
            .platform
            .as_ref()
            .ok_or_else(|| "Missing Linux GL interop caps".to_string())?;
        let (tex, handle) = linux::allocate_native_surface(device, spec, platform_caps)?;
        Ok((tex, NativeSurfaceHandle::LinuxDmaBuf(handle)))
    }

    #[cfg(target_os = "macos")]
    {
        let platform_caps = caps
            .platform
            .as_ref()
            .ok_or_else(|| "Missing macOS GL interop caps".to_string())?;
        let (tex, handle) = macos::allocate_native_surface(device, spec, platform_caps)?;
        Ok((tex, NativeSurfaceHandle::MacOsIoSurface(handle)))
    }

    #[cfg(target_os = "windows")]
    {
        let platform_caps = caps
            .platform
            .as_ref()
            .ok_or_else(|| "Missing Windows GL interop caps".to_string())?;
        let (tex, handle) = windows::allocate_native_surface(device, spec, platform_caps)?;
        Ok((tex, NativeSurfaceHandle::WindowsSharedHandle(handle)))
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = (device, spec);
        Err("Native WebGPU zero-copy is unsupported on this platform".into())
    }
}

/// Records the command buffer(s) needed to copy `src_texture` into a shared `dst_texture` slot
/// and release `dst_texture` for external GL consumption.
pub(crate) fn record_present_copy(
    device: &Arc<Device>,
    src_texture: Arc<CoreTexture>,
    dst_texture: Arc<CoreTexture>,
    spec: SurfaceSpec,
    tracked_state: TextureUses,
) -> Result<Vec<Arc<CommandBuffer>>, String> {
    device.push_error_scope(webgpu_traits::ErrorFilter::Validation);
    let result = record_present_copy_inner(device, src_texture, dst_texture, spec, tracked_state);
    if let Ok(Some(err)) = device.pop_error_scope() {
        return Err(format!(
            "Validation error during native present copy: {err:?}"
        ));
    }
    result
}

fn record_present_copy_inner(
    device: &Arc<Device>,
    src_texture: Arc<CoreTexture>,
    dst_texture: Arc<CoreTexture>,
    spec: SurfaceSpec,
    tracked_state: TextureUses,
) -> Result<Vec<Arc<CommandBuffer>>, String> {
    let copy_cmd = {
        let encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        let src_info = wgpu_types::TexelCopyTextureInfo {
            texture: src_texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        };
        let dst_info = wgpu_types::TexelCopyTextureInfo {
            texture: dst_texture.clone(),
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        };
        let copy_size = Extent3d {
            width: spec.width,
            height: spec.height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_texture(&src_info, &dst_info, &copy_size);
        encoder.finish(&CommandBufferDescriptor::default())
    };

    #[cfg(target_os = "linux")]
    {
        let (acquire_cmd, release_cmd) =
            linux::record_present_barriers(device, &dst_texture, tracked_state)?;
        Ok(vec![acquire_cmd, copy_cmd, release_cmd])
    }

    #[cfg(target_os = "macos")]
    {
        let _ = (dst_texture, tracked_state);
        Ok(vec![copy_cmd])
    }

    #[cfg(target_os = "windows")]
    {
        let (acquire_cmd, release_cmd) =
            windows::record_present_barriers(device, &dst_texture, tracked_state)?;
        Ok(vec![acquire_cmd, copy_cmd, release_cmd])
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = (dst_texture, tracked_state);
        Ok(vec![copy_cmd])
    }
}

/// Records the command buffer(s) needed to read back a presented native slot into a staging buffer
/// (used on demand by `canvas.toDataURL()` / `drawImage()` when `pending_texture == None`).
pub(crate) fn record_readback_commands(
    device: &Arc<Device>,
    slot_texture: Arc<CoreTexture>,
    staging_buffer: Arc<CoreBuffer>,
    size: Size2D<u32>,
    stride: u32,
    tracked_state: TextureUses,
) -> Result<Vec<Arc<CommandBuffer>>, String> {
    device.push_error_scope(webgpu_traits::ErrorFilter::Validation);
    let result = record_readback_commands_inner(
        device,
        slot_texture,
        staging_buffer,
        size,
        stride,
        tracked_state,
    );
    if let Ok(Some(err)) = device.pop_error_scope() {
        return Err(format!(
            "Validation error during native slot readback: {err:?}"
        ));
    }
    result
}

fn record_readback_commands_inner(
    device: &Arc<Device>,
    slot_texture: Arc<CoreTexture>,
    staging_buffer: Arc<CoreBuffer>,
    size: Size2D<u32>,
    stride: u32,
    tracked_state: TextureUses,
) -> Result<Vec<Arc<CommandBuffer>>, String> {
    let copy_cmd = {
        let encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        let texture_info = wgpu_types::TexelCopyTextureInfo {
            texture: slot_texture.clone(),
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        };
        let buffer_info = wgpu_types::TexelCopyBufferInfo {
            buffer: staging_buffer,
            layout: wgpu_types::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        };
        let copy_size = Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(&texture_info, &buffer_info, &copy_size);
        encoder.finish(&CommandBufferDescriptor::default())
    };

    #[cfg(target_os = "linux")]
    {
        let (acquire_cmd, release_cmd) =
            linux::record_readback_barriers(device, &slot_texture, tracked_state)?;
        Ok(vec![acquire_cmd, copy_cmd, release_cmd])
    }

    #[cfg(target_os = "macos")]
    {
        let _ = (slot_texture, tracked_state);
        Ok(vec![copy_cmd])
    }

    #[cfg(target_os = "windows")]
    {
        let (acquire_cmd, release_cmd) =
            windows::record_readback_barriers(device, &slot_texture, tracked_state)?;
        Ok(vec![acquire_cmd, copy_cmd, release_cmd])
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = (slot_texture, tracked_state);
        Ok(vec![copy_cmd])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn software_gl_renderer_detection() {
        assert!(is_software_gl_renderer("llvmpipe (LLVM 17.0.6, 256 bits)"));
        assert!(is_software_gl_renderer("softpipe"));
        assert!(is_software_gl_renderer("Mesa DRI swrast"));
        assert!(is_software_gl_renderer("Google SwiftShader"));
        assert!(is_software_gl_renderer(
            "ANGLE (Microsoft, Microsoft Basic Render Driver Direct3D11 vs_5_0 ps_5_0)"
        ));
        assert!(is_software_gl_renderer(
            "ANGLE (Microsoft, Direct3D11 vs_5_0 ps_5_0, D3D11 WARP)"
        ));
        assert!(is_software_gl_renderer("Apple Software Renderer"));

        assert!(!is_software_gl_renderer("AMD Radeon RX 7900 XTX"));
        assert!(!is_software_gl_renderer(
            "NVIDIA GeForce RTX 4090/PCIe/SSE2"
        ));
        assert!(!is_software_gl_renderer(
            "Mesa Intel(R) Iris(R) Xe Graphics"
        ));
        assert!(!is_software_gl_renderer("Apple M3 Max"));
        assert!(!is_software_gl_renderer(
            "ANGLE (NVIDIA, NVIDIA GeForce RTX 4080 Direct3D11 vs_5_0 ps_5_0, D3D11)"
        ));
    }

    #[test]
    fn format_and_spec_mapping() {
        assert_eq!(
            image_format_to_wgpu(ImageFormat::BGRA8),
            Some(wgpu_types::TextureFormat::Bgra8Unorm)
        );
        assert_eq!(
            image_format_to_wgpu(ImageFormat::RGBA8),
            Some(wgpu_types::TextureFormat::Rgba8Unorm)
        );
        assert_eq!(image_format_to_wgpu(ImageFormat::R8), None);

        let opaque = SurfaceSpec {
            width: 640,
            height: 480,
            format: ImageFormat::BGRA8,
            is_opaque: true,
        };
        let premul = SurfaceSpec {
            is_opaque: false,
            ..opaque
        };
        assert_ne!(opaque, premul);
    }

    #[test]
    fn slot_lifecycle_normal_and_retirement() {
        let mut slot = SlotLifecycle::new_in_flight();
        assert_eq!(slot.state, SlotState::InFlightWgpu);
        assert!(!slot.is_reusable());

        // WGPU finishes copy -> ready for WebRender.
        slot.on_wgpu_presented();
        assert_eq!(slot.state, SlotState::ReadyForWr);
        assert!(!slot.is_reusable());

        // WebRender locks and unlocks while still active.
        slot.on_wr_lock();
        assert_eq!(slot.state, SlotState::LockedByWr);
        slot.on_wr_unlock(true, true);
        assert_eq!(slot.state, SlotState::ReadyForWr);
        assert_eq!(slot.gl_reads_in_flight, 1);

        // Superseded by a newer frame while GL fence is still in flight -> RetiringGl.
        slot.on_superseded();
        assert_eq!(slot.state, SlotState::RetiringGl);
        assert!(!slot.is_reusable());

        // Fence signals -> returns to Free and reusable.
        slot.on_gl_fence_signaled();
        assert_eq!(slot.state, SlotState::Free);
        assert_eq!(slot.gl_reads_in_flight, 0);
        assert!(slot.is_reusable());
    }

    #[test]
    fn slot_lifecycle_superseded_while_locked_and_resized() {
        let mut slot = SlotLifecycle::new_in_flight();
        slot.on_wgpu_presented();
        slot.on_wr_lock();

        // Superseded while locked AND marked obsolete due to resize.
        slot.on_superseded();
        slot.retire_on_free = true;
        assert_eq!(slot.state, SlotState::LockedByWr);
        assert!(!slot.can_retire_now());

        // WebRender unlocks -> moves to RetiringGl until GL fence signals.
        slot.on_wr_unlock(false, true);
        assert_eq!(slot.state, SlotState::RetiringGl);
        assert!(!slot.can_retire_now());

        // Fence completes -> ready for deferred GL deletion.
        slot.on_gl_fence_signaled();
        assert_eq!(slot.state, SlotState::Free);
        assert!(slot.can_retire_now());
    }

    #[test]
    fn slot_lifecycle_unsampled_frame_recycles_immediately() {
        let mut slot = SlotLifecycle::new_in_flight();
        slot.on_wgpu_presented();
        // Never locked by WebRender before the next WebGPU frame arrives.
        slot.on_superseded();
        assert_eq!(slot.state, SlotState::Free);
        assert!(slot.is_reusable());
    }

    #[test]
    fn slot_lifecycle_readback_pins_slot() {
        let mut slot = SlotLifecycle::new_in_flight();
        slot.on_wgpu_presented();
        slot.active_readbacks = 1;
        slot.on_superseded();
        assert_eq!(slot.state, SlotState::Free);
        // Must not be reused or retired while async readback is still reading.
        assert!(!slot.is_reusable());
        slot.retire_on_free = true;
        assert!(!slot.can_retire_now());

        slot.active_readbacks = 0;
        assert!(slot.can_retire_now());
    }
}
