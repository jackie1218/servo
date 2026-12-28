/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! macOS zero-copy WebGPU → WebRender presentation via Metal `IOSurfaceRef` → CGL `GL_TEXTURE_RECTANGLE`.

use std::borrow::Cow;
use std::ffi::{CStr, c_void};
use std::sync::Arc;

use cgl::{CGLErrorString, CGLGetCurrentContext, CGLTexImageIOSurface2D, GLenum, kCGLNoError};
use glow::HasContext as _;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2::{msg_send, sel};
use objc2_core_foundation::{
    CFDictionary, CFIndex, CFNumber, CFRetained, CFString, kCFAllocatorDefault,
    kCFTypeDictionaryKeyCallBacks, kCFTypeDictionaryValueCallBacks,
};
use objc2_core_video::kCVPixelFormatType_32BGRA;
use objc2_io_surface::{
    IOSurfaceRef, kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow, kIOSurfaceCacheMode,
    kIOSurfaceHeight, kIOSurfacePixelFormat, kIOSurfaceWidth,
};
use objc2_metal::{
    MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureType,
    MTLTextureUsage,
};
use webgpu_traits::{Extent3d, TextureDimension, TextureUsages};
use webrender_api::ImageFormat;
use wgpu_core::device::Device;
use wgpu_core::resource::Texture as CoreTexture;
use wgpu_types::TextureUses;

use super::{SurfaceSpec, image_format_to_wgpu};

const BYTES_PER_PIXEL: i32 = 4;
const K_IO_MAP_DEFAULT_CACHE: i32 = 0;
/// FourCC `'RGBA'` (`kCVPixelFormatType_32RGBA` in CoreVideo's `CVPixelBuffer.h`).
const PIXEL_FORMAT_32RGBA: i32 = u32::from_be_bytes(*b"RGBA") as i32;

const GL_RGB: GLenum = 0x1907;
const GL_RGBA: GLenum = 0x1908;
const GL_BGRA: GLenum = 0x80E1;
const GL_TEXTURE_RECTANGLE_ARB: GLenum = 0x84F5;
const GL_UNSIGNED_BYTE: GLenum = 0x1401;
const GL_UNSIGNED_INT_8_8_8_8_REV: GLenum = 0x8367;

/// macOS CGL interop capabilities probed once on the Paint/GL thread.
#[derive(Debug)]
pub(crate) struct MacOsGlCaps;

/// Exported macOS `IOSurfaceRef` shared between Metal (`WGPU`) and CGL (Paint/WebRender).
pub(crate) struct IoSurfaceHandle {
    pub(crate) io_surface: CFRetained<IOSurfaceRef>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: ImageFormat,
    pub(crate) is_opaque: bool,
}

// `IOSurfaceRef` is a kernel-backed object explicitly designed for cross-thread / cross-API sharing.
unsafe impl Send for IoSurfaceHandle {}
unsafe impl Sync for IoSurfaceHandle {}

/// Paint/GL-thread-only metadata for a CGL-imported IOSurface texture.
pub(crate) struct MacOsImportedTexture;

/// Paint/GL-thread-only CGL IOSurface importer.
pub(crate) struct MacOsGlImporter;

pub(crate) fn probe_gl_caps(_gl: &glow::Context) -> Result<(MacOsGlCaps, MacOsGlImporter), String> {
    let ctx = unsafe { CGLGetCurrentContext() };
    if ctx.is_null() {
        return Err("No current CGL context on Paint thread".into());
    }
    Ok((MacOsGlCaps, MacOsGlImporter))
}

impl MacOsGlImporter {
    pub(crate) fn import_texture(
        &self,
        gl: &glow::Context,
        handle: &IoSurfaceHandle,
    ) -> Result<(glow::NativeTexture, MacOsImportedTexture), String> {
        let cgl_ctx = unsafe { CGLGetCurrentContext() };
        if cgl_ctx.is_null() {
            return Err("No current CGL context during IOSurface import".into());
        }

        let gl_texture =
            unsafe { gl.create_texture() }.map_err(|e| format!("glCreateTexture failed: {e}"))?;

        let internal_format = if handle.is_opaque { GL_RGB } else { GL_RGBA };
        let width = handle.width as i32;
        let height = handle.height as i32;
        let io_surface_ptr = &*handle.io_surface as *const IOSurfaceRef as cgl::IOSurfaceRef;

        unsafe {
            gl.bind_texture(glow::TEXTURE_RECTANGLE, Some(gl_texture));

            let (cgl_err, needs_rb_swizzle) = match handle.format {
                ImageFormat::BGRA8 => {
                    let err = CGLTexImageIOSurface2D(
                        cgl_ctx,
                        GL_TEXTURE_RECTANGLE_ARB,
                        internal_format,
                        width,
                        height,
                        GL_BGRA,
                        GL_UNSIGNED_INT_8_8_8_8_REV,
                        io_surface_ptr,
                        0,
                    );
                    (err, false)
                },
                ImageFormat::RGBA8 => {
                    let err = CGLTexImageIOSurface2D(
                        cgl_ctx,
                        GL_TEXTURE_RECTANGLE_ARB,
                        internal_format,
                        width,
                        height,
                        GL_RGBA,
                        GL_UNSIGNED_BYTE,
                        io_surface_ptr,
                        0,
                    );
                    if err == kCGLNoError {
                        (err, false)
                    } else {
                        // Fall back to BGRA binding + R/B hardware texture swizzle if CGL rejects
                        // GL_RGBA / GL_UNSIGNED_BYTE on this macOS driver.
                        let fallback_err = CGLTexImageIOSurface2D(
                            cgl_ctx,
                            GL_TEXTURE_RECTANGLE_ARB,
                            internal_format,
                            width,
                            height,
                            GL_BGRA,
                            GL_UNSIGNED_INT_8_8_8_8_REV,
                            io_surface_ptr,
                            0,
                        );
                        (fallback_err, true)
                    }
                },
                other => {
                    gl.bind_texture(glow::TEXTURE_RECTANGLE, None);
                    gl.delete_texture(gl_texture);
                    return Err(format!("Unsupported macOS canvas format {other:?}"));
                },
            };

            if cgl_err != kCGLNoError {
                let err_msg = CStr::from_ptr(CGLErrorString(cgl_err))
                    .to_string_lossy()
                    .into_owned();
                gl.bind_texture(glow::TEXTURE_RECTANGLE, None);
                gl.delete_texture(gl_texture);
                return Err(format!("CGLTexImageIOSurface2D failed: {err_msg}"));
            }

            gl.tex_parameter_i32(
                glow::TEXTURE_RECTANGLE,
                glow::TEXTURE_MIN_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_RECTANGLE,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_RECTANGLE,
                glow::TEXTURE_WRAP_S,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_RECTANGLE,
                glow::TEXTURE_WRAP_T,
                glow::CLAMP_TO_EDGE as i32,
            );
            if needs_rb_swizzle {
                gl.tex_parameter_i32(
                    glow::TEXTURE_RECTANGLE,
                    glow::TEXTURE_SWIZZLE_R,
                    glow::BLUE as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_RECTANGLE,
                    glow::TEXTURE_SWIZZLE_B,
                    glow::RED as i32,
                );
            }
            if handle.is_opaque {
                gl.tex_parameter_i32(
                    glow::TEXTURE_RECTANGLE,
                    glow::TEXTURE_SWIZZLE_A,
                    glow::ONE as i32,
                );
            }
            gl.bind_texture(glow::TEXTURE_RECTANGLE, None);
        }

        Ok((gl_texture, MacOsImportedTexture))
    }

    pub(crate) fn destroy_texture(
        &self,
        gl: &glow::Context,
        gl_texture: glow::NativeTexture,
        _imported: MacOsImportedTexture,
    ) {
        unsafe { gl.delete_texture(gl_texture) };
    }
}

fn create_io_surface(
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<CFRetained<IOSurfaceRef>, String> {
    let pixel_format = match format {
        ImageFormat::BGRA8 => kCVPixelFormatType_32BGRA as i32,
        ImageFormat::RGBA8 => PIXEL_FORMAT_32RGBA,
        other => return Err(format!("Unsupported macOS IOSurface format {other:?}")),
    };

    unsafe {
        let bytes_per_row = IOSurfaceRef::align_property(
            kIOSurfaceBytesPerRow,
            (width as usize) * (BYTES_PER_PIXEL as usize),
        ) as i32;
        let keys: [&CFString; 6] = [
            kIOSurfaceWidth,
            kIOSurfaceHeight,
            kIOSurfaceBytesPerElement,
            kIOSurfaceBytesPerRow,
            kIOSurfacePixelFormat,
            kIOSurfaceCacheMode,
        ];
        let cf_width = CFNumber::new_i32(width as i32);
        let cf_height = CFNumber::new_i32(height as i32);
        let cf_bpe = CFNumber::new_i32(BYTES_PER_PIXEL);
        let cf_bpr = CFNumber::new_i32(bytes_per_row);
        let cf_pf = CFNumber::new_i32(pixel_format);
        let cf_cm = CFNumber::new_i32(K_IO_MAP_DEFAULT_CACHE);
        let values: [&CFNumber; 6] = [&cf_width, &cf_height, &cf_bpe, &cf_bpr, &cf_pf, &cf_cm];

        let keys_ptr: *const &CFString = keys.as_ptr();
        let values_ptr: *const &CFNumber = values.as_ptr();
        let properties = CFDictionary::new(
            kCFAllocatorDefault,
            keys_ptr as *mut *const c_void,
            values_ptr as *mut *const c_void,
            keys.len() as CFIndex,
            &kCFTypeDictionaryKeyCallBacks,
            &kCFTypeDictionaryValueCallBacks,
        )
        .ok_or_else(|| "CFDictionary::new failed for IOSurface properties".to_string())?;

        IOSurfaceRef::new(&properties).ok_or_else(|| "IOSurfaceRef::new failed".to_string())
    }
}

pub(crate) fn allocate_native_surface(
    device: &Arc<Device>,
    spec: SurfaceSpec,
    _caps: &MacOsGlCaps,
) -> Result<(Arc<CoreTexture>, IoSurfaceHandle), String> {
    if device.adapter_info().device_type == wgpu_types::DeviceType::Cpu {
        return Err("Skipping IOSurface zero-copy on CPU/software adapter".into());
    }

    let wgpu_format = image_format_to_wgpu(spec.format)
        .ok_or_else(|| format!("Unsupported canvas format {:?}", spec.format))?;
    let mtl_pixel_format = match spec.format {
        ImageFormat::BGRA8 => MTLPixelFormat::BGRA8Unorm,
        ImageFormat::RGBA8 => MTLPixelFormat::RGBA8Unorm,
        other => return Err(format!("Unsupported macOS Metal pixel format {other:?}")),
    };

    let io_surface = create_io_surface(spec.width, spec.height, spec.format)?;

    let hal_tex = {
        let hal_dev = unsafe { device.clone().as_hal::<wgpu_hal::api::Metal>() }
            .ok_or_else(|| "WGPU device is not using Metal backend".to_string())?;
        let raw_device = hal_dev.raw_device();

        let has_unified_memory = {
            let responds: bool =
                unsafe { msg_send![&**raw_device, respondsToSelector: sel!(hasUnifiedMemory)] };
            if responds {
                raw_device.hasUnifiedMemory()
            } else {
                cfg!(target_arch = "aarch64")
            }
        };

        let mtl_texture: Option<Retained<ProtocolObject<dyn MTLTexture>>> = autoreleasepool(|_| {
            let descriptor = MTLTextureDescriptor::new();
            descriptor.setTextureType(MTLTextureType::Type2D);
            unsafe {
                descriptor.setWidth(spec.width as usize);
                descriptor.setHeight(spec.height as usize);
                descriptor.setMipmapLevelCount(1);
            }
            descriptor.setPixelFormat(mtl_pixel_format);
            descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
            #[allow(deprecated)]
            let storage_mode = if has_unified_memory {
                MTLStorageMode::Shared
            } else {
                MTLStorageMode::Managed
            };
            descriptor.setStorageMode(storage_mode);

            let io_surface_ref: &IOSurfaceRef = &io_surface;
            unsafe {
                msg_send![
                    &**raw_device,
                    newTextureWithDescriptor: &*descriptor,
                    iosurface: io_surface_ref,
                    plane: 0usize
                ]
            }
        });

        let mtl_texture = mtl_texture.ok_or_else(|| {
            "MTLDevice::newTextureWithDescriptor:iosurface:plane: returned nil".to_string()
        })?;

        unsafe {
            wgpu_hal::metal::Device::texture_from_raw(
                mtl_texture,
                wgpu_format,
                MTLTextureType::Type2D,
                1,
                1,
                wgpu_hal::CopyExtent {
                    width: spec.width,
                    height: spec.height,
                    depth: 1,
                },
                None,
            )
        }
    };

    let core_desc = wgpu_core::resource::TextureDescriptor {
        label: Some(Cow::Borrowed("webgpu-native-iosurface")),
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
        IoSurfaceHandle {
            io_surface,
            width: spec.width,
            height: spec.height,
            format: spec.format,
            is_opaque: spec.is_opaque,
        },
    ))
}
