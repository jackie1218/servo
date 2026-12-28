/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Linux zero-copy WebGPU → WebRender presentation via Vulkan DMA-BUF → EGL → `GL_TEXTURE_2D`.

use std::borrow::Cow;
use std::ffi::{c_char, c_void};
use std::mem::{MaybeUninit, transmute};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr;
use std::sync::Arc;

use ash::vk;
use glow::HasContext as _;
use khronos_egl as egl;
use rustc_hash::FxHashMap;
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

use super::{SurfaceSpec, image_format_to_wgpu};

const fn fourcc_code(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// `[31:0] A:R:G:B 8:8:8:8 little endian` (matches `VK_FORMAT_B8G8R8A8_UNORM`, premultiplied).
pub(crate) const DRM_FORMAT_ARGB8888: u32 = fourcc_code(b'A', b'R', b'2', b'4');
/// `[31:0] x:R:G:B 8:8:8:8 little endian` (matches `VK_FORMAT_B8G8R8A8_UNORM`, opaque).
pub(crate) const DRM_FORMAT_XRGB8888: u32 = fourcc_code(b'X', b'R', b'2', b'4');
/// `[31:0] A:B:G:R 8:8:8:8 little endian` (matches `VK_FORMAT_R8G8B8A8_UNORM`, premultiplied).
pub(crate) const DRM_FORMAT_ABGR8888: u32 = fourcc_code(b'A', b'B', b'2', b'4');
/// `[31:0] x:B:G:R 8:8:8:8 little endian` (matches `VK_FORMAT_R8G8B8A8_UNORM`, opaque).
pub(crate) const DRM_FORMAT_XBGR8888: u32 = fourcc_code(b'X', b'B', b'2', b'4');

const DRM_FORMAT_MOD_LINEAR: u64 = 0;
const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

const EGL_DEVICE_EXT: egl::Int = 0x322C;
const EGL_DRM_DEVICE_FILE_EXT: egl::Int = 0x3233;
const EGL_DRM_RENDER_NODE_FILE_EXT: egl::Int = 0x3377;
const EGL_LINUX_DMA_BUF_EXT: egl::Enum = 0x3270;
const EGL_LINUX_DRM_FOURCC_EXT: egl::Int = 0x3271;
const EGL_DMA_BUF_PLANE0_FD_EXT: egl::Int = 0x3272;
const EGL_DMA_BUF_PLANE0_OFFSET_EXT: egl::Int = 0x3273;
const EGL_DMA_BUF_PLANE0_PITCH_EXT: egl::Int = 0x3274;
const EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT: egl::Int = 0x3443;
const EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT: egl::Int = 0x3444;

type EglImageKhr = *mut c_void;

type EglCreateImageKhrFn = unsafe extern "system" fn(
    egl::EGLDisplay,
    egl::EGLContext,
    egl::Enum,
    egl::EGLClientBuffer,
    *const egl::Int,
) -> EglImageKhr;

type EglDestroyImageKhrFn = unsafe extern "system" fn(egl::EGLDisplay, EglImageKhr) -> egl::Boolean;

type EglQueryDmaBufModifiersExtFn = unsafe extern "system" fn(
    egl::EGLDisplay,
    egl::Int,
    egl::Int,
    *mut u64,
    *mut egl::Boolean,
    *mut egl::Int,
) -> egl::Boolean;

type EglQueryDisplayAttribExtFn =
    unsafe extern "system" fn(egl::EGLDisplay, egl::Int, *mut egl::Attrib) -> egl::Boolean;

type EglQueryDeviceStringExtFn = unsafe extern "system" fn(*mut c_void, egl::Int) -> *const c_char;

type GlEglImageTargetTexture2dOesFn = unsafe extern "system" fn(u32, EglImageKhr);

/// Linux EGL DMA-BUF capabilities probed once on the Paint/GL thread and shared with `WGPU`.
#[derive(Debug)]
pub(crate) struct LinuxGlCaps {
    /// Non-external-only DMA-BUF modifiers advertised by EGL per DRM fourcc.
    pub(crate) modifiers_by_fourcc: FxHashMap<u32, Vec<u64>>,
    /// `st_rdev` of EGL's DRM render node (if available) for detecting multi-GPU / PRIME setups.
    pub(crate) drm_dev_id: Option<u64>,
}

/// Exported Vulkan DMA-BUF descriptor transferred from the `WGPU` thread to the Paint/GL thread.
pub(crate) struct DmaBufHandle {
    pub(crate) fd: OwnedFd,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) drm_fourcc: u32,
    pub(crate) modifier: u64,
    pub(crate) offset: u32,
    pub(crate) stride: u32,
    /// Set when `is_opaque` was requested but EGL only advertised an alpha-bearing fourcc,
    /// so GL import sets `GL_TEXTURE_SWIZZLE_A = GL_ONE`.
    pub(crate) force_opaque_swizzle: bool,
}

/// Paint/GL-thread-only EGL state kept per imported DMA-BUF texture.
pub(crate) struct LinuxImportedTexture {
    egl_image: EglImageKhr,
}

/// Paint/GL-thread-only EGL DMA-BUF importer.
pub(crate) struct LinuxGlImporter {
    egl: egl::DynamicInstance<egl::EGL1_4>,
    display: egl::Display,
    create_image_khr: EglCreateImageKhrFn,
    destroy_image_khr: EglDestroyImageKhrFn,
    image_target_texture_2d_oes: GlEglImageTargetTexture2dOesFn,
}

fn has_extension(ext_list: &str, name: &str) -> bool {
    ext_list.split_ascii_whitespace().any(|ext| ext == name)
}

pub(crate) fn probe_gl_caps(gl: &glow::Context) -> Result<(LinuxGlCaps, LinuxGlImporter), String> {
    if !gl.supported_extensions().contains("GL_OES_EGL_image") {
        return Err("GL_OES_EGL_image is not supported by current GL context".into());
    }

    let egl = unsafe { egl::DynamicInstance::<egl::EGL1_4>::load_required() }
        .map_err(|e| format!("Failed to load libEGL: {e}"))?;

    let display = egl
        .get_current_display()
        .ok_or_else(|| "No current EGLDisplay on Paint thread".to_string())?;

    let display_exts = egl
        .query_string(Some(display), egl::EXTENSIONS)
        .map_err(|e| format!("eglQueryString(EGL_EXTENSIONS) failed: {e}"))?
        .to_string_lossy();

    for required in [
        "EGL_KHR_image_base",
        "EGL_EXT_image_dma_buf_import",
        "EGL_EXT_image_dma_buf_import_modifiers",
    ] {
        if !has_extension(&display_exts, required) {
            return Err(format!("Missing required EGL extension {required}"));
        }
    }

    let create_image_khr: EglCreateImageKhrFn = unsafe {
        transmute(
            egl.get_proc_address("eglCreateImageKHR")
                .ok_or_else(|| "Missing eglCreateImageKHR".to_string())?,
        )
    };
    let destroy_image_khr: EglDestroyImageKhrFn = unsafe {
        transmute(
            egl.get_proc_address("eglDestroyImageKHR")
                .ok_or_else(|| "Missing eglDestroyImageKHR".to_string())?,
        )
    };
    let query_modifiers: EglQueryDmaBufModifiersExtFn = unsafe {
        transmute(
            egl.get_proc_address("eglQueryDmaBufModifiersEXT")
                .ok_or_else(|| "Missing eglQueryDmaBufModifiersEXT".to_string())?,
        )
    };
    let image_target_texture_2d_oes: GlEglImageTargetTexture2dOesFn = unsafe {
        transmute(
            egl.get_proc_address("glEGLImageTargetTexture2DOES")
                .ok_or_else(|| "Missing glEGLImageTargetTexture2DOES".to_string())?,
        )
    };

    let mut modifiers_by_fourcc = FxHashMap::default();
    for fourcc in [
        DRM_FORMAT_ARGB8888,
        DRM_FORMAT_XRGB8888,
        DRM_FORMAT_ABGR8888,
        DRM_FORMAT_XBGR8888,
    ] {
        let mut count: egl::Int = 0;
        let ok = unsafe {
            query_modifiers(
                display.as_ptr(),
                fourcc as egl::Int,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut count,
            )
        };
        if ok != egl::TRUE || count <= 0 {
            continue;
        }
        let mut mods = vec![0u64; count as usize];
        let mut external_only = vec![egl::FALSE; count as usize];
        let mut out_count: egl::Int = 0;
        let ok = unsafe {
            query_modifiers(
                display.as_ptr(),
                fourcc as egl::Int,
                count,
                mods.as_mut_ptr(),
                external_only.as_mut_ptr(),
                &mut out_count,
            )
        };
        if ok != egl::TRUE || out_count <= 0 {
            continue;
        }
        let usable: Vec<u64> = mods
            .into_iter()
            .zip(external_only)
            .take(out_count as usize)
            .filter_map(|(m, ext_only)| {
                if ext_only == egl::FALSE && m != DRM_FORMAT_MOD_INVALID {
                    Some(m)
                } else {
                    None
                }
            })
            .collect();
        if !usable.is_empty() {
            modifiers_by_fourcc.insert(fourcc, usable);
        }
    }

    if modifiers_by_fourcc.is_empty() {
        return Err("EGL advertised no non-external-only DMA-BUF modifiers for RGBA/BGRA".into());
    }

    let drm_dev_id = query_egl_drm_device_id(&egl, display);

    Ok((
        LinuxGlCaps {
            modifiers_by_fourcc,
            drm_dev_id,
        },
        LinuxGlImporter {
            egl,
            display,
            create_image_khr,
            destroy_image_khr,
            image_target_texture_2d_oes,
        },
    ))
}

fn query_egl_drm_device_id(
    egl: &egl::DynamicInstance<egl::EGL1_4>,
    display: egl::Display,
) -> Option<u64> {
    let client_exts = egl
        .query_string(None, egl::EXTENSIONS)
        .ok()?
        .to_string_lossy();
    if !has_extension(&client_exts, "EGL_EXT_device_query") {
        return None;
    }
    let query_display_attrib: EglQueryDisplayAttribExtFn =
        unsafe { transmute(egl.get_proc_address("eglQueryDisplayAttribEXT")?) };
    let query_device_string: EglQueryDeviceStringExtFn =
        unsafe { transmute(egl.get_proc_address("eglQueryDeviceStringEXT")?) };

    let mut device_attrib: egl::Attrib = 0;
    let ok = unsafe { query_display_attrib(display.as_ptr(), EGL_DEVICE_EXT, &mut device_attrib) };
    if ok != egl::TRUE || device_attrib == 0 {
        return None;
    }
    let egl_device = device_attrib as *mut c_void;

    for attr in [EGL_DRM_RENDER_NODE_FILE_EXT, EGL_DRM_DEVICE_FILE_EXT] {
        let path_ptr = unsafe { query_device_string(egl_device, attr) };
        if path_ptr.is_null() {
            continue;
        }
        let mut st = MaybeUninit::<libc::stat>::uninit();
        if unsafe { libc::stat(path_ptr, st.as_mut_ptr()) } == 0 {
            let st = unsafe { st.assume_init() };
            #[allow(clippy::unnecessary_cast)]
            return Some(st.st_rdev as u64);
        }
    }
    None
}

impl LinuxGlImporter {
    pub(crate) fn import_texture(
        &self,
        gl: &glow::Context,
        handle: &DmaBufHandle,
    ) -> Result<(glow::NativeTexture, LinuxImportedTexture), String> {
        let display = self.egl.get_current_display().unwrap_or(self.display);
        let mod_lo = (handle.modifier & 0xFFFF_FFFF) as u32 as egl::Int;
        let mod_hi = (handle.modifier >> 32) as u32 as egl::Int;
        let attribs: [egl::Int; 17] = [
            egl::WIDTH,
            handle.width as egl::Int,
            egl::HEIGHT,
            handle.height as egl::Int,
            EGL_LINUX_DRM_FOURCC_EXT,
            handle.drm_fourcc as egl::Int,
            EGL_DMA_BUF_PLANE0_FD_EXT,
            handle.fd.as_raw_fd(),
            EGL_DMA_BUF_PLANE0_OFFSET_EXT,
            handle.offset as egl::Int,
            EGL_DMA_BUF_PLANE0_PITCH_EXT,
            handle.stride as egl::Int,
            EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
            mod_lo,
            EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
            mod_hi,
            egl::NONE,
        ];

        let egl_image = unsafe {
            (self.create_image_khr)(
                display.as_ptr(),
                egl::NO_CONTEXT,
                EGL_LINUX_DMA_BUF_EXT,
                ptr::null_mut(),
                attribs.as_ptr(),
            )
        };
        if egl_image.is_null() {
            let err = self.egl.get_error();
            return Err(format!(
                "eglCreateImageKHR(EGL_LINUX_DMA_BUF_EXT) failed: {err:?}"
            ));
        }

        let gl_texture = match unsafe { gl.create_texture() } {
            Ok(tex) => tex,
            Err(err) => {
                unsafe { (self.destroy_image_khr)(display.as_ptr(), egl_image) };
                return Err(format!("glCreateTexture failed: {err}"));
            },
        };

        unsafe {
            // Drain any pre-existing GL error so we check only our import call.
            let _ = gl.get_error();
            gl.bind_texture(glow::TEXTURE_2D, Some(gl_texture));
            (self.image_target_texture_2d_oes)(glow::TEXTURE_2D, egl_image);
            let gl_err = gl.get_error();
            if gl_err != glow::NO_ERROR {
                gl.bind_texture(glow::TEXTURE_2D, None);
                gl.delete_texture(gl_texture);
                (self.destroy_image_khr)(display.as_ptr(), egl_image);
                return Err(format!(
                    "glEGLImageTargetTexture2DOES failed with GL error 0x{gl_err:x}"
                ));
            }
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
            if handle.force_opaque_swizzle {
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_SWIZZLE_A, glow::ONE as i32);
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
        }

        Ok((gl_texture, LinuxImportedTexture { egl_image }))
    }

    pub(crate) fn destroy_texture(
        &self,
        gl: &glow::Context,
        gl_texture: glow::NativeTexture,
        imported: LinuxImportedTexture,
    ) {
        unsafe {
            gl.delete_texture(gl_texture);
            let display = self.egl.get_current_display().unwrap_or(self.display);
            let _ = (self.destroy_image_khr)(display.as_ptr(), imported.egl_image);
        }
    }
}

pub(crate) fn drm_fourcc_for_spec(
    format: ImageFormat,
    is_opaque: bool,
) -> Option<(u32, vk::Format)> {
    match (format, is_opaque) {
        (ImageFormat::BGRA8, false) => Some((DRM_FORMAT_ARGB8888, vk::Format::B8G8R8A8_UNORM)),
        (ImageFormat::BGRA8, true) => Some((DRM_FORMAT_XRGB8888, vk::Format::B8G8R8A8_UNORM)),
        (ImageFormat::RGBA8, false) => Some((DRM_FORMAT_ABGR8888, vk::Format::R8G8B8A8_UNORM)),
        (ImageFormat::RGBA8, true) => Some((DRM_FORMAT_XBGR8888, vk::Format::R8G8B8A8_UNORM)),
        _ => None,
    }
}

fn select_fourcc_and_egl_modifiers<'a>(
    spec: SurfaceSpec,
    caps: &'a LinuxGlCaps,
) -> Result<(u32, vk::Format, &'a [u64], bool), String> {
    let (preferred_fourcc, vk_format) = drm_fourcc_for_spec(spec.format, spec.is_opaque)
        .ok_or_else(|| format!("Unsupported WebGPU canvas format {:?}", spec.format))?;

    if let Some(mods) = caps.modifiers_by_fourcc.get(&preferred_fourcc)
        && !mods.is_empty()
    {
        return Ok((preferred_fourcc, vk_format, mods.as_slice(), false));
    }

    // If an opaque XRGB/XBGR fourcc is not advertised by EGL, fall back to the alpha-bearing
    // ARGB/ABGR fourcc and force alpha = 1.0 via GL_TEXTURE_SWIZZLE_A on import.
    if spec.is_opaque {
        let (alpha_fourcc, _) = drm_fourcc_for_spec(spec.format, false).unwrap();
        if let Some(mods) = caps.modifiers_by_fourcc.get(&alpha_fourcc)
            && !mods.is_empty()
        {
            return Ok((alpha_fourcc, vk_format, mods.as_slice(), true));
        }
    }

    Err(format!(
        "EGL has no compatible non-external-only DMA-BUF modifiers for {:?} (opaque={})",
        spec.format, spec.is_opaque
    ))
}

fn is_same_drm_device(
    vk_instance: &ash::Instance,
    phys_dev: vk::PhysicalDevice,
    egl_drm_dev_id: u64,
) -> Option<bool> {
    let exts = unsafe { vk_instance.enumerate_device_extension_properties(phys_dev) }.ok()?;
    let supports_drm_props = exts
        .iter()
        .any(|ext| ext.extension_name_as_c_str() == Ok(ash::ext::physical_device_drm::NAME));
    if !supports_drm_props {
        return None;
    }

    let mut drm_props = vk::PhysicalDeviceDrmPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drm_props);
    unsafe { vk_instance.get_physical_device_properties2(phys_dev, &mut props2) };

    let mut matches = false;
    if drm_props.has_primary != 0 {
        #[allow(clippy::unnecessary_cast)]
        let primary =
            libc::makedev(drm_props.primary_major as _, drm_props.primary_minor as _) as u64;
        if primary == egl_drm_dev_id {
            matches = true;
        }
    }
    if drm_props.has_render != 0 {
        #[allow(clippy::unnecessary_cast)]
        let render = libc::makedev(drm_props.render_major as _, drm_props.render_minor as _) as u64;
        if render == egl_drm_dev_id {
            matches = true;
        }
    }
    Some(matches)
}

pub(crate) fn allocate_native_surface(
    device: &Arc<Device>,
    spec: SurfaceSpec,
    caps: &LinuxGlCaps,
) -> Result<(Arc<CoreTexture>, DmaBufHandle), String> {
    if device.adapter_info().device_type == wgpu_types::DeviceType::Cpu {
        return Err("Skipping DMA-BUF zero-copy on CPU/software Vulkan adapter".into());
    }

    let wgpu_format = image_format_to_wgpu(spec.format)
        .ok_or_else(|| format!("Unsupported canvas format {:?}", spec.format))?;
    let (drm_fourcc, vk_format, egl_modifiers, force_opaque_swizzle) =
        select_fourcc_and_egl_modifiers(spec, caps)?;

    let hal_desc = wgpu_hal::TextureDescriptor {
        label: Some("webgpu-native-dmabuf"),
        size: Extent3d {
            width: spec.width,
            height: spec.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: wgpu_format,
        usage: TextureUses::COPY_DST | TextureUses::COPY_SRC,
        memory_flags: wgpu_hal::MemoryFlags::empty(),
        view_formats: Vec::new(),
        texture_binding_view_dimension: None,
    };

    let (hal_tex, handle) = {
        let hal_dev = unsafe { device.clone().as_hal::<wgpu_hal::api::Vulkan>() }
            .ok_or_else(|| "WGPU device is not using Vulkan backend".to_string())?;

        if hal_dev.shared_instance().instance_api_version() < vk::API_VERSION_1_1 {
            return Err("Vulkan instance version < 1.1; DMA-BUF interop requires 1.1+".into());
        }

        let enabled = hal_dev.enabled_device_extensions();
        for required in [
            ash::khr::external_memory_fd::NAME,
            ash::ext::external_memory_dma_buf::NAME,
            ash::ext::image_drm_format_modifier::NAME,
        ] {
            if !enabled.contains(&required) {
                return Err(format!("Missing required Vulkan extension {required:?}"));
            }
        }

        let vk_instance = hal_dev.shared_instance().raw_instance();
        let phys_dev = hal_dev.raw_physical_device();
        let raw_dev = hal_dev.raw_device();

        let same_gpu = caps
            .drm_dev_id
            .and_then(|egl_dev| is_same_drm_device(vk_instance, phys_dev, egl_dev))
            .unwrap_or(true);

        // Query Vulkan's supported DRM format modifiers for this format.
        let mut mod_list_query = vk::DrmFormatModifierPropertiesListEXT::default();
        let mut fmt_props2 = vk::FormatProperties2::default().push_next(&mut mod_list_query);
        unsafe {
            vk_instance.get_physical_device_format_properties2(
                phys_dev,
                vk_format,
                &mut fmt_props2,
            );
        }
        let mod_count = mod_list_query.drm_format_modifier_count as usize;
        if mod_count == 0 {
            return Err("Vulkan advertised zero DRM format modifiers".into());
        }

        let mut vk_mod_props = vec![vk::DrmFormatModifierPropertiesEXT::default(); mod_count];
        let mut mod_list = vk::DrmFormatModifierPropertiesListEXT::default()
            .drm_format_modifier_properties(&mut vk_mod_props);
        let mut fmt_props2 = vk::FormatProperties2::default().push_next(&mut mod_list);
        unsafe {
            vk_instance.get_physical_device_format_properties2(
                phys_dev,
                vk_format,
                &mut fmt_props2,
            );
        }

        let required_features =
            vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::TRANSFER_SRC;
        let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;

        let mut candidate_modifiers = Vec::new();
        for prop in &vk_mod_props {
            if prop.drm_format_modifier_plane_count != 1 {
                continue;
            }
            if !prop
                .drm_format_modifier_tiling_features
                .contains(required_features)
            {
                continue;
            }
            let modifier = prop.drm_format_modifier;
            if !same_gpu && modifier != DRM_FORMAT_MOD_LINEAR {
                continue;
            }
            if !egl_modifiers.contains(&modifier) {
                continue;
            }

            // Confirm this specific modifier supports exportable DMA-BUF external memory.
            let mut ext_img_fmt_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let mut drm_mod_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
                .drm_format_modifier(modifier)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let img_fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(vk_format)
                .ty(vk::ImageType::TYPE_2D)
                .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                .usage(usage)
                .push_next(&mut ext_img_fmt_info)
                .push_next(&mut drm_mod_info);

            let mut ext_img_fmt_props = vk::ExternalImageFormatProperties::default();
            let mut img_fmt_props =
                vk::ImageFormatProperties2::default().push_next(&mut ext_img_fmt_props);

            let res = unsafe {
                vk_instance.get_physical_device_image_format_properties2(
                    phys_dev,
                    &img_fmt_info,
                    &mut img_fmt_props,
                )
            };
            if res.is_ok()
                && ext_img_fmt_props
                    .external_memory_properties
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
                && !candidate_modifiers.contains(&modifier)
            {
                candidate_modifiers.push(modifier);
            }
        }

        if candidate_modifiers.is_empty() {
            return Err(format!(
                "No common exportable DMA-BUF modifiers between Vulkan and EGL (same_gpu={same_gpu})"
            ));
        }

        let mut mod_list_create = vk::ImageDrmFormatModifierListCreateInfoEXT::default()
            .drm_format_modifiers(&candidate_modifiers);
        let mut ext_mem_img = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width: spec.width,
                height: spec.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_mem_img)
            .push_next(&mut mod_list_create);

        let vk_image = unsafe { raw_dev.create_image(&image_info, None) }
            .map_err(|e| format!("vkCreateImage(DRM_FORMAT_MODIFIER_EXT) failed: {e}"))?;

        let mem_reqs = unsafe { raw_dev.get_image_memory_requirements(vk_image) };
        let mem_props = unsafe { vk_instance.get_physical_device_memory_properties(phys_dev) };
        let mem_type_index = find_memory_type_index(
            &mem_props,
            mem_reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|| {
            find_memory_type_index(
                &mem_props,
                mem_reqs.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
            )
        });
        let Some(mem_type_index) = mem_type_index else {
            unsafe { raw_dev.destroy_image(vk_image, None) };
            return Err("No compatible Vulkan memory type for DMA-BUF image".into());
        };

        let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut dedicated_alloc = vk::MemoryDedicatedAllocateInfo::default().image(vk_image);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(mem_type_index)
            .push_next(&mut export_alloc)
            .push_next(&mut dedicated_alloc);

        let vk_mem = match unsafe { raw_dev.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(e) => {
                unsafe { raw_dev.destroy_image(vk_image, None) };
                return Err(format!("vkAllocateMemory(DMA_BUF_EXT) failed: {e}"));
            },
        };

        if let Err(e) = unsafe { raw_dev.bind_image_memory(vk_image, vk_mem, 0) } {
            unsafe {
                raw_dev.free_memory(vk_mem, None);
                raw_dev.destroy_image(vk_image, None);
            }
            return Err(format!("vkBindImageMemory failed: {e}"));
        }

        let ext_mem_fd = ash::khr::external_memory_fd::Device::new(vk_instance, raw_dev);
        let get_fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(vk_mem)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let fd_raw = match unsafe { ext_mem_fd.get_memory_fd(&get_fd_info) } {
            Ok(fd) => fd,
            Err(e) => {
                unsafe {
                    raw_dev.free_memory(vk_mem, None);
                    raw_dev.destroy_image(vk_image, None);
                }
                return Err(format!("vkGetMemoryFdKHR(DMA_BUF_EXT) failed: {e}"));
            },
        };
        let fd = unsafe { OwnedFd::from_raw_fd(fd_raw) };

        let mod_ext = ash::ext::image_drm_format_modifier::Device::new(vk_instance, raw_dev);
        let mut chosen_mod = vk::ImageDrmFormatModifierPropertiesEXT::default();
        if let Err(e) =
            unsafe { mod_ext.get_image_drm_format_modifier_properties(vk_image, &mut chosen_mod) }
        {
            unsafe {
                raw_dev.free_memory(vk_mem, None);
                raw_dev.destroy_image(vk_image, None);
            }
            return Err(format!(
                "vkGetImageDrmFormatModifierPropertiesEXT failed: {e}"
            ));
        }

        let subresource = vk::ImageSubresource {
            aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
            mip_level: 0,
            array_layer: 0,
        };
        let layout = unsafe { raw_dev.get_image_subresource_layout(vk_image, subresource) };
        let Ok(offset) = u32::try_from(layout.offset) else {
            unsafe {
                raw_dev.free_memory(vk_mem, None);
                raw_dev.destroy_image(vk_image, None);
            }
            return Err("DMA-BUF plane 0 offset overflows u32".into());
        };
        let Ok(stride) = u32::try_from(layout.row_pitch) else {
            unsafe {
                raw_dev.free_memory(vk_mem, None);
                raw_dev.destroy_image(vk_image, None);
            }
            return Err("DMA-BUF plane 0 row_pitch overflows u32".into());
        };

        let hal_tex = unsafe {
            hal_dev.texture_from_raw(
                vk_image,
                &hal_desc,
                None,
                wgpu_hal::vulkan::TextureMemory::Dedicated(vk_mem),
            )
        };

        let handle = DmaBufHandle {
            fd,
            width: spec.width,
            height: spec.height,
            drm_fourcc,
            modifier: chosen_mod.drm_format_modifier,
            offset,
            stride,
            force_opaque_swizzle,
        };
        (hal_tex, handle)
    };

    let core_desc = wgpu_core::resource::TextureDescriptor {
        label: Some(Cow::Borrowed("webgpu-native-dmabuf")),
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

    Ok((texture, handle))
}

fn find_memory_type_index(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required_flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for (i, mem_type) in props.memory_types_as_slice().iter().enumerate() {
        if (type_bits & (1u32 << i)) != 0 && mem_type.property_flags.contains(required_flags) {
            return Some(i as u32);
        }
    }
    None
}

/// Records the Vulkan acquire (`UNDEFINED → tracked_state`) and release
/// (`COPY_DST → GENERAL`, `Explicit(qfi) → External`) barriers bracketing a full-image copy.
pub(crate) fn record_present_barriers(
    device: &Arc<Device>,
    dst_texture: &Arc<CoreTexture>,
    tracked_state: TextureUses,
) -> Result<(Arc<CommandBuffer>, Arc<CommandBuffer>), String> {
    let qfi = {
        let hal_dev = unsafe { device.clone().as_hal::<wgpu_hal::api::Vulkan>() }
            .ok_or_else(|| "WGPU device is not Vulkan".to_string())?;
        hal_dev.queue_family_index()
    };

    let acquire_cmd = record_vk_texture_barrier(
        device,
        dst_texture,
        TextureUses::UNINITIALIZED,
        tracked_state,
        None,
    )?;

    // `COPY_DST | COPY_SRC` maps to `VK_IMAGE_LAYOUT_GENERAL` in `wgpu_hal::vulkan::conv`.
    let release_cmd = record_vk_texture_barrier(
        device,
        dst_texture,
        TextureUses::COPY_DST,
        TextureUses::COPY_DST | TextureUses::COPY_SRC,
        Some(wgpu_hal::QueueFamilyOwnershipTransfer {
            src: wgpu_hal::QueueFamily::Explicit(qfi),
            dst: wgpu_hal::QueueFamily::External,
        }),
    )?;

    Ok((acquire_cmd, release_cmd))
}

/// Records content-preserving Vulkan acquire (`GENERAL / External → tracked_state / Explicit`)
/// and release (`COPY_SRC / Explicit → GENERAL / External`) barriers bracketing a readback copy.
pub(crate) fn record_readback_barriers(
    device: &Arc<Device>,
    slot_texture: &Arc<CoreTexture>,
    tracked_state: TextureUses,
) -> Result<(Arc<CommandBuffer>, Arc<CommandBuffer>), String> {
    let qfi = {
        let hal_dev = unsafe { device.clone().as_hal::<wgpu_hal::api::Vulkan>() }
            .ok_or_else(|| "WGPU device is not Vulkan".to_string())?;
        hal_dev.queue_family_index()
    };

    let acquire_cmd = record_vk_texture_barrier(
        device,
        slot_texture,
        TextureUses::COPY_DST | TextureUses::COPY_SRC,
        tracked_state,
        Some(wgpu_hal::QueueFamilyOwnershipTransfer {
            src: wgpu_hal::QueueFamily::External,
            dst: wgpu_hal::QueueFamily::Explicit(qfi),
        }),
    )?;

    let release_cmd = record_vk_texture_barrier(
        device,
        slot_texture,
        TextureUses::COPY_SRC,
        TextureUses::COPY_DST | TextureUses::COPY_SRC,
        Some(wgpu_hal::QueueFamilyOwnershipTransfer {
            src: wgpu_hal::QueueFamily::Explicit(qfi),
            dst: wgpu_hal::QueueFamily::External,
        }),
    )?;

    Ok((acquire_cmd, release_cmd))
}

fn record_vk_texture_barrier(
    device: &Arc<Device>,
    texture: &Arc<CoreTexture>,
    from: TextureUses,
    to: TextureUses,
    queue_family_ownership_transfer: Option<wgpu_hal::QueueFamilyOwnershipTransfer>,
) -> Result<Arc<CommandBuffer>, String> {
    let hal_tex = unsafe { texture.clone().as_hal::<wgpu_hal::api::Vulkan>() }
        .ok_or_else(|| "Texture is not a Vulkan texture".to_string())?;
    let encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    let recorded = unsafe {
        encoder.as_hal_mut::<wgpu_hal::api::Vulkan, _, _>(|hal_enc| {
            let Some(hal_enc) = hal_enc else {
                return false;
            };
            hal_enc.transition_textures(std::iter::once(wgpu_hal::TextureBarrier {
                texture: &*hal_tex,
                range: ImageSubresourceRange::default(),
                usage: wgpu_hal::StateTransition { from, to },
                queue_family_ownership_transfer,
            }));
            true
        })
    };
    drop(hal_tex);
    if !recorded {
        return Err("Failed to access Vulkan HAL command encoder".into());
    }
    Ok(encoder.finish(&CommandBufferDescriptor::default()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drm_fourcc_mapping_matches_little_endian_channels() {
        assert_eq!(DRM_FORMAT_ARGB8888, 0x3432_5241);
        assert_eq!(DRM_FORMAT_XRGB8888, 0x3432_5258);
        assert_eq!(DRM_FORMAT_ABGR8888, 0x3432_4241);
        assert_eq!(DRM_FORMAT_XBGR8888, 0x3432_4258);

        assert_eq!(
            drm_fourcc_for_spec(ImageFormat::BGRA8, false),
            Some((DRM_FORMAT_ARGB8888, vk::Format::B8G8R8A8_UNORM))
        );
        assert_eq!(
            drm_fourcc_for_spec(ImageFormat::BGRA8, true),
            Some((DRM_FORMAT_XRGB8888, vk::Format::B8G8R8A8_UNORM))
        );
        assert_eq!(
            drm_fourcc_for_spec(ImageFormat::RGBA8, false),
            Some((DRM_FORMAT_ABGR8888, vk::Format::R8G8B8A8_UNORM))
        );
        assert_eq!(
            drm_fourcc_for_spec(ImageFormat::RGBA8, true),
            Some((DRM_FORMAT_XBGR8888, vk::Format::R8G8B8A8_UNORM))
        );
    }
}
