/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Windows zero-copy WebGPU → WebRender presentation via DX12 shared NT `HANDLE` →
//! ANGLE D3D11 (`ID3D11Device1::OpenSharedResource1` + `EGL_D3D_TEXTURE_ANGLE`) → `GL_TEXTURE_2D`.

use std::borrow::Cow;
use std::ffi::c_void;
use std::mem::transmute;
use std::sync::Arc;

use glow::HasContext as _;
use khronos_egl as egl;
use webgpu_traits::{
    CommandBufferDescriptor, CommandEncoderDescriptor, Extent3d, ImageSubresourceRange,
    TextureDimension, TextureUsages,
};
use webrender_api::ImageFormat;
use wgpu_core::command::CommandBuffer;
use wgpu_core::device::Device;
use wgpu_core::resource::Texture as CoreTexture;
use wgpu_hal::CommandEncoder as _;
use wgpu_types::TextureUses;
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE};
use windows::Win32::Graphics::Direct3D11::{ID3D11Device, ID3D11Device1, ID3D11Texture2D};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{IDXGIAdapter, IDXGIDevice};
use windows_core::{Interface as _, PCWSTR};

use super::{SurfaceSpec, image_format_to_wgpu};

const EGL_DEVICE_EXT: egl::Int = 0x322C;
const EGL_D3D11_DEVICE_ANGLE: egl::Int = 0x33A1;
const EGL_D3D_TEXTURE_ANGLE: egl::Enum = 0x33A3;

type EglQueryDisplayAttribExtFn =
    unsafe extern "system" fn(egl::EGLDisplay, egl::Int, *mut egl::Attrib) -> egl::Boolean;

type EglQueryDeviceAttribExtFn =
    unsafe extern "system" fn(*mut c_void, egl::Int, *mut egl::Attrib) -> egl::Boolean;

/// RAII wrapper around a Win32 NT `HANDLE` that closes it on drop.
pub(crate) struct OwnedHandle(pub(crate) HANDLE);

unsafe impl Send for OwnedHandle {}
unsafe impl Sync for OwnedHandle {}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

/// Windows ANGLE D3D11 capabilities probed once on the Paint/GL thread and shared with `WGPU`.
#[derive(Debug)]
pub(crate) struct WindowsGlCaps {
    /// `(LowPart, HighPart)` of ANGLE's D3D11 DXGI adapter LUID. DX12 allocation verifies an
    /// exact LUID match so cross-adapter sharing never fails silently.
    pub(crate) adapter_luid: (u32, i32),
}

/// Exported DX12 shared NT handle transferred from the `WGPU` thread to the Paint/GL thread.
pub(crate) struct SharedNtHandle {
    pub(crate) nt_handle: OwnedHandle,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) is_opaque: bool,
}

/// Paint/GL-thread-only ANGLE EGL pbuffer + D3D11 texture kept alive for the GL texture's lifetime.
pub(crate) struct WindowsImportedTexture {
    egl_surface: egl::Surface,
    // Keep the D3D11 texture alive until after `eglReleaseTexImage` + `eglDestroySurface`.
    _d3d11_texture: ID3D11Texture2D,
}

/// Paint/GL-thread-only ANGLE D3D11 importer.
pub(crate) struct WindowsGlImporter {
    egl: egl::DynamicInstance<egl::EGL1_4>,
    display: egl::Display,
    egl_config: egl::Config,
    d3d11_device1: ID3D11Device1,
}

fn has_extension(ext_list: &str, name: &str) -> bool {
    ext_list.split_ascii_whitespace().any(|ext| ext == name)
}

pub(crate) fn probe_gl_caps(
    _gl: &glow::Context,
) -> Result<(WindowsGlCaps, WindowsGlImporter), String> {
    let egl =
        unsafe { egl::DynamicInstance::<egl::EGL1_4>::load_required_from_filename("libEGL.dll") }
            .map_err(|e| format!("Failed to load libEGL.dll: {e}"))?;

    let display = egl
        .get_current_display()
        .ok_or_else(|| "No current ANGLE EGLDisplay on Paint thread".to_string())?;

    let display_exts = egl
        .query_string(Some(display), egl::EXTENSIONS)
        .map_err(|e| format!("eglQueryString(EGL_EXTENSIONS) failed: {e}"))?
        .to_string_lossy();
    if !has_extension(&display_exts, "EGL_ANGLE_d3d_texture_client_buffer") {
        return Err("Missing EGL_ANGLE_d3d_texture_client_buffer extension".into());
    }

    let query_display_attrib: EglQueryDisplayAttribExtFn = unsafe {
        transmute(
            egl.get_proc_address("eglQueryDisplayAttribEXT")
                .ok_or_else(|| "Missing eglQueryDisplayAttribEXT".to_string())?,
        )
    };
    let query_device_attrib: EglQueryDeviceAttribExtFn = unsafe {
        transmute(
            egl.get_proc_address("eglQueryDeviceAttribEXT")
                .ok_or_else(|| "Missing eglQueryDeviceAttribEXT".to_string())?,
        )
    };

    let mut egl_device_attrib: egl::Attrib = 0;
    let ok =
        unsafe { query_display_attrib(display.as_ptr(), EGL_DEVICE_EXT, &mut egl_device_attrib) };
    if ok != egl::TRUE || egl_device_attrib == 0 {
        return Err("eglQueryDisplayAttribEXT(EGL_DEVICE_EXT) failed".into());
    }

    let mut d3d11_device_attrib: egl::Attrib = 0;
    let ok = unsafe {
        query_device_attrib(
            egl_device_attrib as *mut c_void,
            EGL_D3D11_DEVICE_ANGLE,
            &mut d3d11_device_attrib,
        )
    };
    if ok != egl::TRUE || d3d11_device_attrib == 0 {
        return Err("eglQueryDeviceAttribEXT(EGL_D3D11_DEVICE_ANGLE) failed".into());
    }

    // Borrow the COM interface pointer from ANGLE and clone (AddRef) so we hold an owned ref.
    let raw_d3d11_ptr = d3d11_device_attrib as *mut c_void;
    let d3d11_device: ID3D11Device = unsafe { ID3D11Device::from_raw_borrowed(&raw_d3d11_ptr) }
        .ok_or_else(|| "ANGLE returned null ID3D11Device".to_string())?
        .clone();

    let d3d11_device1: ID3D11Device1 = d3d11_device
        .cast()
        .map_err(|e| format!("ID3D11Device::cast::<ID3D11Device1>() failed: {e}"))?;

    let dxgi_device: IDXGIDevice = d3d11_device
        .cast()
        .map_err(|e| format!("ID3D11Device::cast::<IDXGIDevice>() failed: {e}"))?;
    let dxgi_adapter: IDXGIAdapter = unsafe { dxgi_device.GetAdapter() }
        .map_err(|e| format!("IDXGIDevice::GetAdapter failed: {e}"))?;
    let adapter_desc = unsafe { dxgi_adapter.GetDesc() }
        .map_err(|e| format!("IDXGIAdapter::GetDesc failed: {e}"))?;
    let adapter_luid = (
        adapter_desc.AdapterLuid.LowPart,
        adapter_desc.AdapterLuid.HighPart,
    );

    let egl_config = choose_pbuffer_config(&egl, display)
        .ok_or_else(|| "No bindable RGBA8 EGLConfig for ANGLE D3D11 pbuffer".to_string())?;

    Ok((
        WindowsGlCaps { adapter_luid },
        WindowsGlImporter {
            egl,
            display,
            egl_config,
            d3d11_device1,
        },
    ))
}

fn choose_pbuffer_config(
    egl: &egl::DynamicInstance<egl::EGL1_4>,
    display: egl::Display,
) -> Option<egl::Config> {
    let es3_attribs = [
        egl::SURFACE_TYPE,
        egl::PBUFFER_BIT,
        egl::RENDERABLE_TYPE,
        egl::OPENGL_ES3_BIT,
        egl::RED_SIZE,
        8,
        egl::GREEN_SIZE,
        8,
        egl::BLUE_SIZE,
        8,
        egl::ALPHA_SIZE,
        8,
        egl::BIND_TO_TEXTURE_RGBA,
        egl::TRUE as egl::Int,
        egl::NONE,
    ];
    if let Ok(Some(cfg)) = egl.choose_first_config(display, &es3_attribs) {
        return Some(cfg);
    }

    let es2_attribs = [
        egl::SURFACE_TYPE,
        egl::PBUFFER_BIT,
        egl::RENDERABLE_TYPE,
        egl::OPENGL_ES2_BIT,
        egl::RED_SIZE,
        8,
        egl::GREEN_SIZE,
        8,
        egl::BLUE_SIZE,
        8,
        egl::ALPHA_SIZE,
        8,
        egl::BIND_TO_TEXTURE_RGBA,
        egl::TRUE as egl::Int,
        egl::NONE,
    ];
    if let Ok(Some(cfg)) = egl.choose_first_config(display, &es2_attribs) {
        return Some(cfg);
    }

    let current_ctx = egl.get_current_context()?;
    let config_id = egl
        .query_context(display, current_ctx, egl::CONFIG_ID)
        .ok()?;
    let id_attribs = [egl::CONFIG_ID, config_id, egl::NONE];
    egl.choose_first_config(display, &id_attribs).ok().flatten()
}

impl WindowsGlImporter {
    pub(crate) fn import_texture(
        &self,
        gl: &glow::Context,
        handle: &SharedNtHandle,
    ) -> Result<(glow::NativeTexture, WindowsImportedTexture), String> {
        let display = self.egl.get_current_display().unwrap_or(self.display);

        // Open the D3D12 shared NT handle directly on ANGLE's D3D11 device (never call
        // `surfman::angle::Device::create_surface_texture_from_texture`, which asserts on a
        // legacy KMT share handle that DX12 NT-handle resources do not have).
        let d3d11_texture: ID3D11Texture2D =
            unsafe { self.d3d11_device1.OpenSharedResource1(handle.nt_handle.0) }
                .map_err(|e| format!("ID3D11Device1::OpenSharedResource1 failed: {e}"))?;

        let pbuffer_attribs = [
            egl::WIDTH,
            handle.width as egl::Int,
            egl::HEIGHT,
            handle.height as egl::Int,
            egl::TEXTURE_FORMAT,
            egl::TEXTURE_RGBA,
            egl::TEXTURE_TARGET,
            egl::TEXTURE_2D,
            egl::NONE,
        ];
        let client_buffer = unsafe { egl::ClientBuffer::from_ptr(d3d11_texture.as_raw()) };
        let egl_surface = self
            .egl
            .create_pbuffer_from_client_buffer(
                display,
                EGL_D3D_TEXTURE_ANGLE,
                client_buffer,
                self.egl_config,
                &pbuffer_attribs,
            )
            .map_err(|e| {
                format!("eglCreatePbufferFromClientBuffer(EGL_D3D_TEXTURE_ANGLE) failed: {e}")
            })?;

        let gl_texture = match unsafe { gl.create_texture() } {
            Ok(tex) => tex,
            Err(err) => {
                let _ = self.egl.destroy_surface(display, egl_surface);
                return Err(format!("glCreateTexture failed: {err}"));
            },
        };

        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(gl_texture));
        }
        if let Err(err) = self
            .egl
            .bind_tex_image(display, egl_surface, egl::BACK_BUFFER)
        {
            unsafe {
                gl.bind_texture(glow::TEXTURE_2D, None);
                gl.delete_texture(gl_texture);
            }
            let _ = self.egl.destroy_surface(display, egl_surface);
            return Err(format!("eglBindTexImage failed: {err}"));
        }

        unsafe {
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_S,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_T,
                glow::CLAMP_TO_EDGE as i32,
            );
            if handle.is_opaque {
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_SWIZZLE_A, glow::ONE as i32);
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
        }

        Ok((
            gl_texture,
            WindowsImportedTexture {
                egl_surface,
                _d3d11_texture: d3d11_texture,
            },
        ))
    }

    pub(crate) fn destroy_texture(
        &self,
        gl: &glow::Context,
        gl_texture: glow::NativeTexture,
        imported: WindowsImportedTexture,
    ) {
        let display = self.egl.get_current_display().unwrap_or(self.display);
        let _ = self
            .egl
            .release_tex_image(display, imported.egl_surface, egl::BACK_BUFFER);
        let _ = self.egl.destroy_surface(display, imported.egl_surface);
        unsafe { gl.delete_texture(gl_texture) };
        drop(imported._d3d11_texture);
    }
}

pub(crate) fn allocate_native_surface(
    device: &Arc<Device>,
    spec: SurfaceSpec,
    caps: &WindowsGlCaps,
) -> Result<(Arc<CoreTexture>, SharedNtHandle), String> {
    if device.adapter_info().device_type == wgpu_types::DeviceType::Cpu {
        return Err("Skipping DX12 shared-handle zero-copy on CPU/WARP adapter".into());
    }

    let wgpu_format = image_format_to_wgpu(spec.format)
        .ok_or_else(|| format!("Unsupported canvas format {:?}", spec.format))?;
    let dxgi_format = match spec.format {
        ImageFormat::BGRA8 => DXGI_FORMAT_B8G8R8A8_UNORM,
        ImageFormat::RGBA8 => DXGI_FORMAT_R8G8B8A8_UNORM,
        other => return Err(format!("Unsupported Windows DXGI format {other:?}")),
    };

    let (hal_tex, nt_handle) = {
        let hal_dev = unsafe { device.clone().as_hal::<wgpu_hal::api::Dx12>() }
            .ok_or_else(|| "WGPU device is not using DX12 backend".to_string())?;
        let raw_device = hal_dev.raw_device();

        let dev_luid = unsafe { raw_device.GetAdapterLuid() };
        if (dev_luid.LowPart, dev_luid.HighPart) != caps.adapter_luid {
            return Err(format!(
                "DX12 adapter LUID ({:#x}, {:#x}) does not match ANGLE D3D11 adapter LUID ({:#x}, {:#x})",
                dev_luid.LowPart, dev_luid.HighPart, caps.adapter_luid.0, caps.adapter_luid.1
            ));
        }

        let heap_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };
        let resource_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: spec.width as u64,
            Height: spec.height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: dxgi_format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
        };

        let mut resource: Option<ID3D12Resource> = None;
        unsafe {
            raw_device.CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_SHARED,
                &resource_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut resource,
            )
        }
        .map_err(|e| format!("ID3D12Device::CreateCommittedResource(SHARED) failed: {e}"))?;
        let resource =
            resource.ok_or_else(|| "CreateCommittedResource returned null resource".to_string())?;

        let raw_handle = unsafe {
            raw_device.CreateSharedHandle(&resource, None, GENERIC_ALL.0, PCWSTR::null())
        }
        .map_err(|e| format!("ID3D12Device::CreateSharedHandle failed: {e}"))?;
        let nt_handle = OwnedHandle(raw_handle);

        let hal_tex = unsafe {
            wgpu_hal::dx12::Device::texture_from_raw(
                resource,
                wgpu_format,
                TextureDimension::D2,
                Extent3d {
                    width: spec.width,
                    height: spec.height,
                    depth_or_array_layers: 1,
                },
                1,
                1,
                None,
            )
        };
        (hal_tex, nt_handle)
    };

    let core_desc = wgpu_core::resource::TextureDescriptor {
        label: Some(Cow::Borrowed("webgpu-native-dx12")),
        size: Extent3d {
            width: spec.width,
            height: spec.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: wgpu_format,
        usage: TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
        view_formats: Vec::new(),
        texture_binding_view_dimension: None,
    };

    let (texture, err) = unsafe {
        device.create_texture_from_hal(Box::new(hal_tex), &core_desc, TextureUses::COPY_DST, true)
    };
    if let Some(err) = err {
        return Err(format!("create_texture_from_hal failed: {err:?}"));
    }

    Ok((
        texture,
        SharedNtHandle {
            nt_handle,
            width: spec.width,
            height: spec.height,
            is_opaque: spec.is_opaque,
        },
    ))
}

/// Records the DX12 acquire (`PRESENT/COMMON → tracked_state`) and release
/// (`COPY_DST → PRESENT/COMMON`) resource barriers bracketing a present copy.
pub(crate) fn record_present_barriers(
    device: &Arc<Device>,
    dst_texture: &Arc<CoreTexture>,
    tracked_state: TextureUses,
) -> Result<(Arc<CommandBuffer>, Arc<CommandBuffer>), String> {
    let acquire_cmd =
        record_dx12_texture_barrier(device, dst_texture, TextureUses::PRESENT, tracked_state)?;
    let release_cmd = record_dx12_texture_barrier(
        device,
        dst_texture,
        TextureUses::COPY_DST,
        TextureUses::PRESENT,
    )?;
    Ok((acquire_cmd, release_cmd))
}

/// Records the DX12 acquire (`PRESENT/COMMON → tracked_state`) and release
/// (`COPY_SRC → PRESENT/COMMON`) resource barriers bracketing an on-demand readback copy.
pub(crate) fn record_readback_barriers(
    device: &Arc<Device>,
    slot_texture: &Arc<CoreTexture>,
    tracked_state: TextureUses,
) -> Result<(Arc<CommandBuffer>, Arc<CommandBuffer>), String> {
    let acquire_cmd =
        record_dx12_texture_barrier(device, slot_texture, TextureUses::PRESENT, tracked_state)?;
    let release_cmd = record_dx12_texture_barrier(
        device,
        slot_texture,
        TextureUses::COPY_SRC,
        TextureUses::PRESENT,
    )?;
    Ok((acquire_cmd, release_cmd))
}

fn record_dx12_texture_barrier(
    device: &Arc<Device>,
    texture: &Arc<CoreTexture>,
    from: TextureUses,
    to: TextureUses,
) -> Result<Arc<CommandBuffer>, String> {
    let hal_tex = unsafe { texture.clone().as_hal::<wgpu_hal::api::Dx12>() }
        .ok_or_else(|| "Texture is not a DX12 texture".to_string())?;
    let encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    let recorded = unsafe {
        encoder.as_hal_mut::<wgpu_hal::api::Dx12, _, _>(|hal_enc| {
            let Some(hal_enc) = hal_enc else {
                return false;
            };
            hal_enc.transition_textures(std::iter::once(wgpu_hal::TextureBarrier {
                texture: &*hal_tex,
                range: ImageSubresourceRange::default(),
                usage: wgpu_hal::StateTransition { from, to },
                queue_family_ownership_transfer: None,
            }));
            true
        })
    };
    drop(hal_tex);
    if !recorded {
        return Err("Failed to access DX12 HAL command encoder".into());
    }
    Ok(encoder.finish(&CommandBufferDescriptor::default()))
}
