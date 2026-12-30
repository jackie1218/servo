/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Cross-platform hardware-accelerated Canvas 2D backend using `surfman` + `glow`
//! (zero new crates) with WebRender `ExternalImage` zero-copy presentation and a
//! transparent hybrid `VelloCPUDrawTarget` fallback for 100% Canvas 2D spec compliance.
//!
//! Coordinate convention:
//! - Canvas 2D `(0, 0)` is top-left (`+x` right, `+y` down).
//! - The GL FBO is rendered **top-down** (`ndc_y = (py / height) * 2.0 - 1.0`), so Canvas
//!   row 0 lives at GL FBO row 0 (`gl_FragCoord.y == Canvas y`).
//! - Therefore `glReadPixels`, `glTexSubImage2D`, `glScissor`, `VelloCPUDrawTarget`, and
//!   WebRender `TexelRect::new(0.0, 0.0, w, h)` all align 1:1 with zero Y-flips.

use std::cell::RefCell;
use std::f64::consts::{PI, TAU};
use std::ffi::OsStr;
use std::rc::Rc;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use euclid::default::{Point2D, Rect, Size2D, Transform2D};
use glow::HasContext as _;
use log::{debug, info, warn};
use paint_api::{
    PainterSurfmanDetails, PainterSurfmanDetailsMap, SerializableImageData,
    WebRenderExternalImageIdManager, WebRenderImageHandlerType,
};
use pixels::{Snapshot, SnapshotAlphaMode, SnapshotPixelFormat};
use profile_traits::mem::ReportKind;
use rustc_hash::FxHashMap;
use servo_base::id::PainterId;
use servo_canvas_traits::canvas::{
    Canvas2DBusyMap, CanvasId, CompositionOptions, CompositionOrBlending, CompositionStyle,
    FillOrStrokeStyle, FillRule, GpuSvgScene, LineCapStyle, LineJoinStyle, LineOptions, Path,
    ShadowOptions, SimplePathHint, TextRun,
};
use style::color::AbsoluteColor;
use surfman::chains::{PreserveBuffer, SwapChain, SwapChainAPI, SwapChains, SwapChainsAPI};
use surfman::{
    Context, ContextAttributeFlags, ContextAttributes, Device, GLApi, GLVersion, SurfaceAccess,
    SurfaceType,
};
use webrender_api::{
    ExternalImageData, ExternalImageId, ExternalImageType, ImageBufferKind, ImageDescriptor,
    ImageDescriptorFlags, ImageFormat,
};

use crate::backend::{CanvasStoreSizesPerType, GenericDrawTarget};
use crate::svg_gl_renderer::{SvgGlPipeline, SvgGlTarget, force_gpu_svg};
use crate::canvas_data::Filter;
use crate::vello_cpu_backend::{VelloCPUDrawTarget, snapshot_as_pixmap_cached};

/// Thread-safe Surfman swap-chain registry shared between `CanvasPaintThread` and
/// Paint's `Canvas2DExternalImages` handler.
pub type Canvas2DSwapChains = SwapChains<CanvasId, Device>;

/// Minimum pixel area (`width * height > 128 * 128`) required to promote a Canvas 2D
/// surface to the hardware GL backend. Keeps tiny readback-heavy canvases (such as
/// MotionMark `Images`'s 50x50 canvases) on CPU.
pub(crate) const GPU_MIN_CANVAS_AREA: u64 = 128 * 128;

/// Number of `getImageData` readbacks after which a GPU canvas transparently demotes
/// to `VelloCPUDrawTarget` to avoid recurring `glReadPixels` stalls.
pub(crate) const GPU_DEMOTE_READBACK_THRESHOLD: u32 = 2;

/// Maximum dimension of the reusable small CPU overlay scratch target used for
/// tight-bbox `SourceOver` fallback draws (e.g. `Canvas Lines`'s 4 radial gradient circles,
/// which reach ~356x356 at 1600x800 and ~500x500 at 2560x1440).
const SMALL_OVERLAY_MAX_DIM: u32 = 512;

/// Ring size for streaming CPU-to-GPU overlay upload textures, preventing same-frame
/// `glTexSubImage2D` overwrites of textures still sampled by in-flight GPU draws.
const UPLOAD_TEX_RING_LEN: usize = 4;

/// Opt-in testability hook allowing the GL Canvas 2D backend to run on software GL
/// renderers (such as Mesa `llvmpipe` in headless CI/verification) when explicitly
/// requested via `ASTRALIS_FORCE_GPU_CANVAS2D=1`.
fn force_gpu_canvas2d() -> bool {
    std::env::var_os("ASTRALIS_FORCE_GPU_CANVAS2D").as_deref() == Some(OsStr::new("1"))
}

/// Returns `true` if `GL_RENDERER` identifies a software OpenGL/GLES rasterizer where
/// GPU Canvas 2D would be slower than `VelloCPUDrawTarget`.
pub(crate) fn is_software_gl_renderer(renderer: &str) -> bool {
    let lower = renderer.to_ascii_lowercase();
    if lower.contains("llvmpipe") ||
        lower.contains("softpipe") ||
        lower.contains("swrast") ||
        lower.contains("swiftshader") ||
        lower.contains("microsoft basic render") ||
        lower.contains("apple software")
    {
        return true;
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| token == "warp")
}

/// Decides whether a Canvas 2D surface should use the hardware GL backend under the
/// automatic hybrid policy.
pub(crate) fn should_use_gpu_for_canvas(
    size: Size2D<u64>,
    will_read_frequently: bool,
    readback_count: u32,
    max_texture_size: u32,
) -> bool {
    if will_read_frequently || readback_count >= GPU_DEMOTE_READBACK_THRESHOLD {
        return false;
    }
    if size.width == 0 || size.height == 0 {
        return false;
    }
    let max_dim = u64::from(max_texture_size.max(1));
    if size.width > max_dim || size.height > max_dim {
        return false;
    }
    size.width.saturating_mul(size.height) > GPU_MIN_CANVAS_AREA
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LineInstance {
    /// Segment endpoints `(x0, y0, x1, y1)` in canvas device pixels.
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    /// `(half_width, start_cap, end_cap, 0.0)` where cap is `0=Butt, 1=Round, 2=Square`.
    half_width: f32,
    start_cap: f32,
    end_cap: f32,
    _pad: f32,
    /// Straight sRGB RGBA in `[0, 1]` with `globalAlpha` already folded into `a`.
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ArcInstance {
    /// `(cx, cy, radius, half_width)` in canvas device pixels.
    cx: f32,
    cy: f32,
    radius: f32,
    half_width: f32,
    /// `(cos(mid_angle), sin(mid_angle), cos(half_sweep), sin(half_sweep))`.
    mid_cos: f32,
    mid_sin: f32,
    sc_cos: f32,
    sc_sin: f32,
    /// `(is_fill, is_full, cap_mode, 0.0)`.
    is_fill: f32,
    is_full: f32,
    cap_mode: f32,
    _pad: f32,
    /// Straight sRGB RGBA in `[0, 1]` with `globalAlpha` already folded into `a`.
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

const LINE_VS_BODY: &str = r#"
in vec2 a_corner;
in vec4 a_p0_p1;
in vec4 a_params;
in vec4 a_color;

uniform vec2 u_viewport;

out vec2 v_local;
out vec4 v_seg_info;
out vec4 v_color;

void main() {
    vec2 corner = a_corner;
    vec2 p0 = a_p0_p1.xy;
    vec2 p1 = a_p0_p1.zw;
    vec2 d = p1 - p0;
    float seg_len = length(d);
    vec2 dir = (seg_len > 1e-6) ? (d / seg_len) : vec2(1.0, 0.0);
    vec2 nrm = vec2(-dir.y, dir.x);
    float hw = a_params.x;
    float aa = 1.0;
    float ext_start = (a_params.y > 0.5) ? (hw + aa) : aa;
    float ext_end = (a_params.z > 0.5) ? (hw + aa) : aa;
    float u = (corner.x < 0.0) ? -ext_start : (seg_len + ext_end);
    float v = corner.y * (hw + aa);
    vec2 pos = p0 + dir * u + nrm * v;
    vec2 ndc = (pos / u_viewport) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_local = vec2(u, v);
    v_seg_info = vec4(seg_len, hw, a_params.y, a_params.z);
    v_color = a_color;
}
"#;

const LINE_FS_BODY: &str = r#"
in vec2 v_local;
in vec4 v_seg_info;
in vec4 v_color;

out vec4 frag_color;

void main() {
    float seg_len = v_seg_info.x;
    float hw = v_seg_info.y;
    float start_cap = v_seg_info.z;
    float end_cap = v_seg_info.w;
    float u = v_local.x;
    float v = v_local.y;
    float dist;
    if (u < 0.0) {
        if (start_cap > 1.5) {
            vec2 q = vec2(-u - hw, abs(v) - hw);
            dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
        } else if (start_cap > 0.5) {
            dist = length(vec2(u, v)) - hw;
        } else {
            vec2 q = vec2(-u, abs(v) - hw);
            dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
        }
    } else if (u > seg_len) {
        float du = u - seg_len;
        if (end_cap > 1.5) {
            vec2 q = vec2(du - hw, abs(v) - hw);
            dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
        } else if (end_cap > 0.5) {
            dist = length(vec2(du, v)) - hw;
        } else {
            vec2 q = vec2(du, abs(v) - hw);
            dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
        }
    } else {
        float d_side = abs(v) - hw;
        float d_start = (start_cap < 0.5) ? -u : -(u + hw);
        float d_end = (end_cap < 0.5) ? (u - seg_len) : (u - seg_len - hw);
        dist = max(d_side, max(d_start, d_end));
    }
    float max_cov = min(1.0, 2.0 * hw);
    if (start_cap < 0.5 && end_cap < 0.5) {
        max_cov = min(max_cov, seg_len);
    }
    float cov = clamp(0.5 - dist, 0.0, max_cov);
    if (cov <= 0.0) {
        discard;
    }
    float alpha = v_color.a * cov;
    frag_color = vec4(v_color.rgb * alpha, alpha);
}
"#;

const ARC_VS_BODY: &str = r#"
in vec2 a_corner;
in vec4 a_geom;
in vec4 a_angles;
in vec4 a_flags;
in vec4 a_color;

uniform vec2 u_viewport;

out vec2 v_offset;
out vec4 v_geom;
out vec4 v_angles;
out vec4 v_flags;
out vec4 v_color;

void main() {
    vec2 corner = a_corner;
    float pad = (a_flags.x > 0.5) ? 1.5 : (a_geom.w * 1.45 + 1.5);
    float extent = a_geom.z + pad;
    vec2 offset = corner * extent;
    vec2 pos = a_geom.xy + offset;
    vec2 ndc = (pos / u_viewport) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_offset = offset;
    v_geom = a_geom;
    v_angles = a_angles;
    v_flags = a_flags;
    v_color = a_color;
}
"#;

const ARC_FS_BODY: &str = r#"
in vec2 v_offset;
in vec4 v_geom;
in vec4 v_angles;
in vec4 v_flags;
in vec4 v_color;

out vec4 frag_color;

void main() {
    float R = v_geom.z;
    float hw = v_geom.w;
    bool is_fill = v_flags.x > 0.5;
    bool is_full = v_flags.y > 0.5;
    float cap_mode = v_flags.z;

    float dist;
    if (is_full) {
        float r = length(v_offset);
        dist = is_fill ? (r - R) : (abs(r - R) - hw);
    } else {
        vec2 mid = v_angles.xy;
        vec2 sc = v_angles.zw;
        vec2 lp = vec2(
            v_offset.x * mid.x + v_offset.y * mid.y,
            abs(-v_offset.x * mid.y + v_offset.y * mid.x)
        );
        float r = length(lp);
        vec2 t_end = vec2(-sc.y, sc.x);
        float du = dot(t_end, lp);
        if (is_fill) {
            float proj = clamp(dot(lp, sc), 0.0, R);
            float d_ray = length(lp - sc * proj);
            if (du <= 0.0) {
                dist = (r <= R) ? -min(R - r, d_ray) : (r - R);
            } else {
                dist = d_ray;
            }
        } else {
            if (cap_mode > 1.5) {
                // Square cap.
                if (du <= 0.0) {
                    dist = abs(r - R) - hw;
                } else {
                    float dr = dot(lp, sc) - R;
                    vec2 q = vec2(du - hw, abs(dr) - hw);
                    dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
                }
            } else if (cap_mode > 0.5) {
                // Round cap.
                if (du <= 0.0) {
                    dist = abs(r - R) - hw;
                } else {
                    dist = length(lp - R * sc) - hw;
                }
            } else {
                // Butt cap: use exact distance to the cap segment `[R - hw, R + hw] * sc`
                // rather than raw `du`, so `half_sweep > PI/2` arcs near 2*PI never carve
                // a slit through the opposite side of the stroke.
                float proj_r = clamp(dot(lp, sc), R - hw, R + hw);
                float d_cap = length(lp - proj_r * sc);
                if (du <= 0.0) {
                    dist = max(abs(r - R) - hw, -d_cap);
                } else {
                    dist = d_cap;
                }
            }
        }
    }

    float max_cov = is_fill ? 1.0 : min(1.0, 2.0 * hw);
    float cov = clamp(0.5 - dist, 0.0, max_cov);
    if (cov <= 0.0) {
        discard;
    }
    float alpha = v_color.a * cov;
    frag_color = vec4(v_color.rgb * alpha, alpha);
}
"#;

const BLIT_VS_BODY: &str = r#"
in vec2 a_corner;

uniform vec2 u_viewport;
uniform vec4 u_dst_rect;
uniform vec4 u_uv_rect;
uniform vec3 u_xform_x;
uniform vec3 u_xform_y;

out vec2 v_uv;

void main() {
    vec2 t = a_corner * 0.5 + 0.5;
    vec2 local = u_dst_rect.xy + t * u_dst_rect.zw;
    vec2 pos = vec2(
        u_xform_x.x * local.x + u_xform_x.y * local.y + u_xform_x.z,
        u_xform_y.x * local.x + u_xform_y.y * local.y + u_xform_y.z
    );
    vec2 ndc = (pos / u_viewport) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = mix(u_uv_rect.xy, u_uv_rect.zw, t);
}
"#;

const BLIT_FS_BODY: &str = r#"
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_alpha;
uniform vec4 u_uv_clamp;

out vec4 frag_color;

void main() {
    vec2 uv = clamp(v_uv, u_uv_clamp.xy, u_uv_clamp.zw);
    frag_color = texture(u_tex, uv) * u_alpha;
}
"#;

struct LinePipeline {
    program: glow::NativeProgram,
    vao: glow::NativeVertexArray,
    vbo: glow::NativeBuffer,
    vbo_capacity_bytes: usize,
    u_viewport: Option<glow::NativeUniformLocation>,
}

struct ArcPipeline {
    program: glow::NativeProgram,
    vao: glow::NativeVertexArray,
    vbo: glow::NativeBuffer,
    vbo_capacity_bytes: usize,
    u_viewport: Option<glow::NativeUniformLocation>,
}

struct BlitPipeline {
    program: glow::NativeProgram,
    vao: glow::NativeVertexArray,
    u_viewport: Option<glow::NativeUniformLocation>,
    u_dst_rect: Option<glow::NativeUniformLocation>,
    u_uv_rect: Option<glow::NativeUniformLocation>,
    u_uv_clamp: Option<glow::NativeUniformLocation>,
    u_xform_x: Option<glow::NativeUniformLocation>,
    u_xform_y: Option<glow::NativeUniformLocation>,
    u_alpha: Option<glow::NativeUniformLocation>,
    u_tex: Option<glow::NativeUniformLocation>,
    upload_tex_ring: [glow::NativeTexture; UPLOAD_TEX_RING_LEN],
    upload_tex_sizes: [Size2D<i32>; UPLOAD_TEX_RING_LEN],
    upload_tex_cursor: usize,
}

pub(crate) unsafe fn compile_program(
    gl: &glow::Context,
    header: &str,
    vs_body: &str,
    fs_body: &str,
    attribs: &[(u32, &str)],
    is_embedded: bool,
) -> Result<glow::NativeProgram, String> {
    let vs = unsafe { gl.create_shader(glow::VERTEX_SHADER)? };
    let vs_src = format!("{header}{vs_body}");
    unsafe {
        gl.shader_source(vs, &vs_src);
        gl.compile_shader(vs);
    }
    if !unsafe { gl.get_shader_compile_status(vs) } {
        let log = unsafe { gl.get_shader_info_log(vs) };
        unsafe { gl.delete_shader(vs) };
        return Err(format!("vertex shader compile failed: {log}"));
    }

    let fs = unsafe { gl.create_shader(glow::FRAGMENT_SHADER)? };
    let fs_src = format!("{header}{fs_body}");
    unsafe {
        gl.shader_source(fs, &fs_src);
        gl.compile_shader(fs);
    }
    if !unsafe { gl.get_shader_compile_status(fs) } {
        let log = unsafe { gl.get_shader_info_log(fs) };
        unsafe {
            gl.delete_shader(vs);
            gl.delete_shader(fs);
        }
        return Err(format!("fragment shader compile failed: {log}"));
    }

    let program = unsafe { gl.create_program()? };
    unsafe {
        gl.attach_shader(program, vs);
        gl.attach_shader(program, fs);
        for &(index, name) in attribs {
            gl.bind_attrib_location(program, index, name);
        }
        if !is_embedded {
            gl.bind_frag_data_location(program, 0, "frag_color");
        }
        gl.link_program(program);
        gl.delete_shader(vs);
        gl.delete_shader(fs);
    }
    if !unsafe { gl.get_program_link_status(program) } {
        let log = unsafe { gl.get_program_info_log(program) };
        unsafe { gl.delete_program(program) };
        return Err(format!("program link failed: {log}"));
    }
    Ok(program)
}

pub(crate) struct PainterGLContext {
    device: Device,
    context: Context,
    gl: glow::Context,
    anchor_swap_chain: SwapChain<Device>,
    attached_swap_chain: Option<CanvasId>,
    webrender_swap_chains: Canvas2DSwapChains,
    busy_map: Canvas2DBusyMap,
    external_image_id_manager: WebRenderExternalImageIdManager,
    pending_destroy: Vec<CanvasId>,
    image_buffer_kind: ImageBufferKind,
    max_texture_size: u32,
    is_software_renderer: bool,
    is_embedded: bool,
    quad_vbo: glow::NativeBuffer,
    line_pipeline: LinePipeline,
    arc_pipeline: ArcPipeline,
    blit_pipeline: BlitPipeline,
    svg_pipeline: Option<SvgGlPipeline>,
}

impl PainterGLContext {
    pub(crate) fn try_new(
        details: PainterSurfmanDetails,
        webrender_swap_chains: Canvas2DSwapChains,
        busy_map: Canvas2DBusyMap,
        external_image_id_manager: WebRenderExternalImageIdManager,
        allow_software: bool,
    ) -> Result<Option<Self>, String> {
        let device = details
            .connection
            .create_device(&details.adapter)
            .map_err(|e| format!("create_device failed: {e:?}"))?;

        let gl_api = details.connection.gl_api();
        // Canvas 2D never uses depth or stencil buffers; requesting ALPHA only cuts
        // per-surface VRAM in half and avoids depth/stencil attachment mismatches.
        let flags = ContextAttributeFlags::ALPHA;
        // Request OpenGL 3.3 Core on desktop GL (where `glVertexAttribDivisor` became core),
        // falling back cleanly to 3.2 Core if the platform only exposes 3.2 (e.g. legacy CGL).
        let candidate_versions: &[GLVersion] = match gl_api {
            GLApi::GLES => &[GLVersion { major: 3, minor: 0 }],
            GLApi::GL => &[
                GLVersion { major: 3, minor: 3 },
                GLVersion { major: 3, minor: 2 },
            ],
        };
        let mut last_err = String::new();
        let mut created_context = None;
        for &version in candidate_versions {
            match device.create_context_descriptor(&ContextAttributes { version, flags }) {
                Ok(descriptor) => match device.create_context(&descriptor, None) {
                    Ok(ctx) => {
                        created_context = Some(ctx);
                        break;
                    },
                    Err(e) => {
                        last_err = format!("create_context({version:?}) failed: {e:?}");
                    },
                },
                Err(e) => {
                    last_err = format!("create_context_descriptor({version:?}) failed: {e:?}");
                },
            }
        }
        let mut context = created_context.ok_or(last_err)?;

        let anchor_surface = match device.create_surface(
            &context,
            SurfaceAccess::GPUOnly,
            SurfaceType::Generic {
                size: Size2D::new(1, 1),
            },
        ) {
            Ok(surface) => surface,
            Err(e) => {
                let _ = device.destroy_context(&mut context);
                return Err(format!("create anchor surface failed: {e:?}"));
            },
        };
        if let Err((e, mut surface)) = device.bind_surface_to_context(&mut context, anchor_surface) {
            let _ = device.destroy_surface(&mut context, &mut surface);
            let _ = device.destroy_context(&mut context);
            return Err(format!("bind anchor surface failed: {e:?}"));
        }
        if let Err(e) = device.make_context_current(&context) {
            if let Ok(Some(mut surface)) = device.unbind_surface_from_context(&mut context) {
                let _ = device.destroy_surface(&mut context, &mut surface);
            }
            let _ = device.destroy_context(&mut context);
            return Err(format!("make_context_current failed: {e:?}"));
        }

        let gl = unsafe {
            glow::Context::from_loader_function(|sym| device.get_proc_address(&context, sym))
        };

        let renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
        let is_software_renderer = is_software_gl_renderer(&renderer);
        if is_software_renderer && !allow_software {
            info!(
                "Canvas 2D GPU backend disabled for software GL renderer ({renderer}); using vello_cpu"
            );
            if let Ok(Some(mut surface)) = device.unbind_surface_from_context(&mut context) {
                let _ = device.destroy_surface(&mut context, &mut surface);
            }
            let _ = device.destroy_context(&mut context);
            return Ok(None);
        }

        let anchor_swap_chain =
            match SwapChain::create_attached(&device, &mut context, SurfaceAccess::GPUOnly) {
                Ok(chain) => chain,
                Err(e) => {
                    if let Ok(Some(mut surface)) = device.unbind_surface_from_context(&mut context)
                    {
                        let _ = device.destroy_surface(&mut context, &mut surface);
                    }
                    let _ = device.destroy_context(&mut context);
                    return Err(format!("create anchor swap chain failed: {e:?}"));
                },
            };

        let max_texture_size = unsafe { gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE) }
            .clamp(2048, 16384) as u32;
        let image_buffer_kind = match device.surface_gl_texture_target() {
            glow::TEXTURE_RECTANGLE => ImageBufferKind::TextureRect,
            _ => ImageBufferKind::Texture2D,
        };
        let is_embedded = gl.version().is_embedded;
        let header = if is_embedded {
            "#version 300 es\nprecision highp float;\n"
        } else {
            "#version 150 core\n"
        };

        let pipelines = Self::init_pipelines(&gl, header, is_embedded);
        let (quad_vbo, line_pipeline, arc_pipeline, blit_pipeline) = match pipelines {
            Ok(p) => p,
            Err(e) => {
                let _ = anchor_swap_chain.destroy(&device, &mut context);
                let _ = device.destroy_context(&mut context);
                return Err(e);
            },
        };

        info!(
            "Canvas 2D Surfman+glow GPU backend enabled (renderer={renderer}, max_tex={max_texture_size}, kind={image_buffer_kind:?})"
        );

        Ok(Some(Self {
            device,
            context,
            gl,
            anchor_swap_chain,
            attached_swap_chain: None,
            webrender_swap_chains,
            busy_map,
            external_image_id_manager,
            pending_destroy: Vec::new(),
            image_buffer_kind,
            max_texture_size,
            is_software_renderer,
            is_embedded,
            quad_vbo,
            line_pipeline,
            arc_pipeline,
            blit_pipeline,
            svg_pipeline: None,
        }))
    }

    fn init_pipelines(
        gl: &glow::Context,
        header: &str,
        is_embedded: bool,
    ) -> Result<(glow::NativeBuffer, LinePipeline, ArcPipeline, BlitPipeline), String> {
        unsafe {
            // Drain any stale GL error before validating pipeline setup.
            while gl.get_error() != glow::NO_ERROR {}

            // Shared static 4-vertex unit quad VBO bound at attribute 0 (`divisor = 0`) on
            // every VAO. Avoids driver bugs with empty VAOs (`blit_vao`) and all-divisor-1
            // instanced VAOs (`line_vao`, `arc_vao`) on Apple OpenGL / ANGLE / Intel / AMD.
            let quad_corners: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
            let quad_vbo = gl.create_buffer()?;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(quad_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&quad_corners),
                glow::STATIC_DRAW,
            );

            // 1. Line pipeline.
            let line_program = compile_program(
                gl,
                header,
                LINE_VS_BODY,
                LINE_FS_BODY,
                &[
                    (0, "a_corner"),
                    (1, "a_p0_p1"),
                    (2, "a_params"),
                    (3, "a_color"),
                ],
                is_embedded,
            )?;
            let line_vao = gl.create_vertex_array()?;
            let line_vbo = gl.create_buffer()?;
            let line_stride = std::mem::size_of::<LineInstance>() as i32;
            gl.bind_vertex_array(Some(line_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(quad_vbo));
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 8, 0);
            gl.vertex_attrib_divisor(0, 0);
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(line_vbo));
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 4, glow::FLOAT, false, line_stride, 0);
            gl.vertex_attrib_divisor(1, 1);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 4, glow::FLOAT, false, line_stride, 16);
            gl.vertex_attrib_divisor(2, 1);
            gl.enable_vertex_attrib_array(3);
            gl.vertex_attrib_pointer_f32(3, 4, glow::FLOAT, false, line_stride, 32);
            gl.vertex_attrib_divisor(3, 1);
            let line_u_viewport = gl.get_uniform_location(line_program, "u_viewport");
            let line_pipeline = LinePipeline {
                program: line_program,
                vao: line_vao,
                vbo: line_vbo,
                vbo_capacity_bytes: 0,
                u_viewport: line_u_viewport,
            };

            // 2. Arc / PieWedge / Circle pipeline.
            let arc_program = compile_program(
                gl,
                header,
                ARC_VS_BODY,
                ARC_FS_BODY,
                &[
                    (0, "a_corner"),
                    (1, "a_geom"),
                    (2, "a_angles"),
                    (3, "a_flags"),
                    (4, "a_color"),
                ],
                is_embedded,
            )?;
            let arc_vao = gl.create_vertex_array()?;
            let arc_vbo = gl.create_buffer()?;
            let arc_stride = std::mem::size_of::<ArcInstance>() as i32;
            gl.bind_vertex_array(Some(arc_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(quad_vbo));
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 8, 0);
            gl.vertex_attrib_divisor(0, 0);
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(arc_vbo));
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 4, glow::FLOAT, false, arc_stride, 0);
            gl.vertex_attrib_divisor(1, 1);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 4, glow::FLOAT, false, arc_stride, 16);
            gl.vertex_attrib_divisor(2, 1);
            gl.enable_vertex_attrib_array(3);
            gl.vertex_attrib_pointer_f32(3, 4, glow::FLOAT, false, arc_stride, 32);
            gl.vertex_attrib_divisor(3, 1);
            gl.enable_vertex_attrib_array(4);
            gl.vertex_attrib_pointer_f32(4, 4, glow::FLOAT, false, arc_stride, 48);
            gl.vertex_attrib_divisor(4, 1);
            let arc_u_viewport = gl.get_uniform_location(arc_program, "u_viewport");
            let arc_pipeline = ArcPipeline {
                program: arc_program,
                vao: arc_vao,
                vbo: arc_vbo,
                vbo_capacity_bytes: 0,
                u_viewport: arc_u_viewport,
            };

            // 3. Textured Blit pipeline (4-texture ring to avoid same-frame overwrite hazards).
            let blit_program = compile_program(
                gl,
                header,
                BLIT_VS_BODY,
                BLIT_FS_BODY,
                &[(0, "a_corner")],
                is_embedded,
            )?;
            let blit_vao = gl.create_vertex_array()?;
            gl.bind_vertex_array(Some(blit_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(quad_vbo));
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 8, 0);
            gl.vertex_attrib_divisor(0, 0);

            let mut upload_tex_vec = Vec::with_capacity(UPLOAD_TEX_RING_LEN);
            for _ in 0..UPLOAD_TEX_RING_LEN {
                let tex = gl.create_texture()?;
                gl.bind_texture(glow::TEXTURE_2D, Some(tex));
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
                upload_tex_vec.push(tex);
            }
            let upload_tex_ring: [glow::NativeTexture; UPLOAD_TEX_RING_LEN] = upload_tex_vec
                .try_into()
                .expect("exact ring length");

            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);

            // Establish clean baseline GL state so draws never inherit unexpected driver defaults.
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::STENCIL_TEST);
            gl.disable(glow::CULL_FACE);
            gl.color_mask(true, true, true, true);

            let init_err = gl.get_error();
            if init_err != glow::NO_ERROR {
                gl.delete_buffer(quad_vbo);
                gl.delete_program(line_pipeline.program);
                gl.delete_vertex_array(line_pipeline.vao);
                gl.delete_buffer(line_pipeline.vbo);
                gl.delete_program(arc_pipeline.program);
                gl.delete_vertex_array(arc_pipeline.vao);
                gl.delete_buffer(arc_pipeline.vbo);
                gl.delete_program(blit_program);
                gl.delete_vertex_array(blit_vao);
                for tex in upload_tex_ring {
                    gl.delete_texture(tex);
                }
                return Err(format!("init_pipelines produced GL error {init_err:#x}"));
            }

            let blit_pipeline = BlitPipeline {
                u_viewport: gl.get_uniform_location(blit_program, "u_viewport"),
                u_dst_rect: gl.get_uniform_location(blit_program, "u_dst_rect"),
                u_uv_rect: gl.get_uniform_location(blit_program, "u_uv_rect"),
                u_uv_clamp: gl.get_uniform_location(blit_program, "u_uv_clamp"),
                u_xform_x: gl.get_uniform_location(blit_program, "u_xform_x"),
                u_xform_y: gl.get_uniform_location(blit_program, "u_xform_y"),
                u_alpha: gl.get_uniform_location(blit_program, "u_alpha"),
                u_tex: gl.get_uniform_location(blit_program, "u_tex"),
                program: blit_program,
                vao: blit_vao,
                upload_tex_ring,
                upload_tex_sizes: [Size2D::zero(); UPLOAD_TEX_RING_LEN],
                upload_tex_cursor: 0,
            };

            Ok((quad_vbo, line_pipeline, arc_pipeline, blit_pipeline))
        }
    }

    fn make_current(&self) -> bool {
        if let Err(err) = self.device.make_context_current(&self.context) {
            warn!("Canvas 2D GL make_context_current failed: {err:?}");
            return false;
        }
        true
    }

    /// Pre-seed 2 extra surfaces into the swap chain's recycle pool so steady-state
    /// rendering rotates across 3 surfaces (FIFO via `surfman`'s `swap_remove(0)`):
    /// `CanvasPaintThread` back buffer, `pending_surface`, and the buffer still being
    /// sampled by WebRender's asynchronous GPU command queue.
    fn seed_triple_buffer_surfaces(&mut self, swap_chain_id: CanvasId, size: Size2D<i32>) {
        let Some(swap_chain) = self.webrender_swap_chains.get(swap_chain_id) else {
            return;
        };
        for _ in 0..2 {
            match self.device.create_surface(
                &self.context,
                SurfaceAccess::GPUOnly,
                SurfaceType::Generic { size },
            ) {
                Ok(surface) => swap_chain.recycle_surface(surface),
                Err(err) => {
                    debug!("Canvas 2D triple-buffer seed surface failed: {err:?}");
                    break;
                },
            }
        }
    }

    pub(crate) fn create_swap_chain(
        &mut self,
        size: Size2D<i32>,
    ) -> Result<(CanvasId, ExternalImageId), String> {
        if !self.make_current() {
            return Err("make_context_current failed".into());
        }
        let external_image_id = self
            .external_image_id_manager
            .next_id(WebRenderImageHandlerType::Canvas2D);
        let swap_chain_id = CanvasId(external_image_id.0);
        self.webrender_swap_chains
            .create_detached_swap_chain(
                swap_chain_id,
                size,
                &self.device,
                &mut self.context,
                SurfaceAccess::GPUOnly,
            )
            .map_err(|e| {
                self.external_image_id_manager.remove(&external_image_id);
                format!("create_detached_swap_chain failed: {e:?}")
            })?;
        self.seed_triple_buffer_surfaces(swap_chain_id, size);
        self.busy_map.register(swap_chain_id);
        Ok((swap_chain_id, external_image_id))
    }

    pub(crate) fn ensure_attached(
        &mut self,
        swap_chain_id: CanvasId,
    ) -> Option<Option<glow::NativeFramebuffer>> {
        if !self.make_current() {
            return None;
        }
        if self.attached_swap_chain != Some(swap_chain_id) {
            let target = self.webrender_swap_chains.get(swap_chain_id)?;
            let prev = match self.attached_swap_chain {
                Some(prev_id) => self
                    .webrender_swap_chains
                    .get(prev_id)
                    .unwrap_or_else(|| self.anchor_swap_chain.clone()),
                None => self.anchor_swap_chain.clone(),
            };
            if let Err(err) =
                target.take_attachment_from(&self.device, &mut self.context, &prev)
            {
                warn!("Canvas 2D take_attachment_from failed: {err:?}");
                return None;
            }
            self.attached_swap_chain = Some(swap_chain_id);
        }
        let info = self
            .device
            .context_surface_info(&self.context)
            .ok()??;
        Some(info.framebuffer_object)
    }

    fn detach_to_anchor(&mut self, swap_chain_id: CanvasId) {
        if self.attached_swap_chain != Some(swap_chain_id) {
            return;
        }
        if !self.make_current() {
            return;
        }
        if let Some(current) = self.webrender_swap_chains.get(swap_chain_id) {
            if let Err(err) = self.anchor_swap_chain.take_attachment_from(
                &self.device,
                &mut self.context,
                &current,
            ) {
                warn!("Canvas 2D detach_to_anchor failed: {err:?}");
                return;
            }
        }
        self.attached_swap_chain = None;
    }

    pub(crate) fn retire_swap_chain(&mut self, swap_chain_id: CanvasId) {
        self.detach_to_anchor(swap_chain_id);
        if self.busy_map.retire(swap_chain_id) {
            if self.make_current() {
                if let Err(err) = self.webrender_swap_chains.destroy(
                    swap_chain_id,
                    &self.device,
                    &mut self.context,
                ) {
                    warn!("Canvas 2D destroy swap chain {swap_chain_id:?} failed: {err:?}");
                }
            }
            self.external_image_id_manager
                .remove(&ExternalImageId(swap_chain_id.0));
        } else {
            self.pending_destroy.push(swap_chain_id);
        }
    }

    pub(crate) fn drain_pending_destroys(&mut self) {
        if self.pending_destroy.is_empty() {
            return;
        }
        if !self.make_current() {
            return;
        }
        let mut remaining = Vec::new();
        for id in self.pending_destroy.drain(..) {
            if self.busy_map.take_ready_to_destroy(id) {
                let _ = self
                    .webrender_swap_chains
                    .destroy(id, &self.device, &mut self.context);
                self.external_image_id_manager
                    .remove(&ExternalImageId(id.0));
            } else {
                remaining.push(id);
            }
        }
        self.pending_destroy = remaining;
    }

    pub(crate) fn resize_swap_chain(&mut self, swap_chain_id: CanvasId, new_size: Size2D<i32>) -> bool {
        if self.ensure_attached(swap_chain_id).is_none() {
            return false;
        }
        let Some(swap_chain) = self.webrender_swap_chains.get(swap_chain_id) else {
            return false;
        };
        // `SwapChain::resize` drains `recycled_surfaces` but leaves `pending_surface` untouched,
        // which would otherwise leak a stale wrong-size surface into `recycled_surfaces` on the
        // next swap. Destroy any pending old-size surface before resizing.
        while let Some(mut stale_pending) = swap_chain.take_pending_surface() {
            if let Err(err) = self
                .device
                .destroy_surface(&mut self.context, &mut stale_pending)
            {
                debug!("Canvas 2D destroy stale pending surface failed: {err:?}");
            }
        }
        if let Err(err) = swap_chain.resize(&self.device, &mut self.context, new_size) {
            warn!("Canvas 2D resize_swap_chain failed: {err:?}");
            return false;
        }
        self.seed_triple_buffer_surfaces(swap_chain_id, new_size);
        true
    }

    pub(crate) fn swap_buffers(&mut self, swap_chain_id: CanvasId) -> bool {
        if self.ensure_attached(swap_chain_id).is_none() {
            return false;
        }
        let Some(swap_chain) = self.webrender_swap_chains.get(swap_chain_id) else {
            return false;
        };
        unsafe {
            self.gl.disable(glow::SCISSOR_TEST);
            // Guarantee producer GPU draws complete before WebRender's non-shared GL
            // context imports the surface (EGL/CGL/ANGLE without keyed mutex).
            self.gl.finish();
            // Drain any pending GL error so surfman surface allocation never fails spuriously.
            let pending_error = self.gl.get_error();
            if pending_error != glow::NO_ERROR {
                debug!("Canvas 2D GL discarding pending error {pending_error:#x} before swap");
            }
        }
        // Always pass `PreserveBuffer::No`: Surfman's `PreserveBuffer::Yes` performs an
        // undefined 0->0 self-blit on ANGLE (where `framebuffer_object == None`), reads an
        // unlocked DX-interop surface on WGL, and leaves an unflushed blit on CGL/EGL.
        // Cross-frame preservation is handled cleanly via per-target `preserve_tex`.
        if let Err(err) =
            swap_chain.swap_buffers(&self.device, &mut self.context, PreserveBuffer::No)
        {
            warn!("Canvas 2D swap_buffers failed: {err:?}");
            return false;
        }
        if let Ok(Some(info)) = self.device.context_surface_info(&self.context) {
            unsafe {
                self.gl
                    .bind_framebuffer(glow::FRAMEBUFFER, info.framebuffer_object);
            }
        }
        true
    }

    fn delete_texture(&mut self, tex: glow::NativeTexture) {
        if self.make_current() {
            unsafe {
                self.gl.delete_texture(tex);
            }
        }
    }

    fn copy_fbo_to_texture(
        &mut self,
        fbo: Option<glow::NativeFramebuffer>,
        size: Size2D<u32>,
        tex: &mut Option<glow::NativeTexture>,
        tex_size: &mut Size2D<u32>,
    ) {
        if size.is_empty() {
            return;
        }
        let w = size.width as i32;
        let h = size.height as i32;
        unsafe {
            let handle = match *tex {
                Some(existing) => existing,
                None => match self.gl.create_texture() {
                    Ok(created) => {
                        *tex = Some(created);
                        *tex_size = Size2D::zero();
                        created
                    },
                    Err(err) => {
                        warn!("Canvas 2D preserve texture allocation failed: {err}");
                        return;
                    },
                },
            };
            self.gl.active_texture(glow::TEXTURE0);
            self.gl.bind_texture(glow::TEXTURE_2D, Some(handle));
            if *tex_size != size {
                self.gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_WRAP_S,
                    glow::CLAMP_TO_EDGE as i32,
                );
                self.gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_WRAP_T,
                    glow::CLAMP_TO_EDGE as i32,
                );
                self.gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MIN_FILTER,
                    glow::NEAREST as i32,
                );
                self.gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MAG_FILTER,
                    glow::NEAREST as i32,
                );
                self.gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA8 as i32,
                    w,
                    h,
                    0,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(None),
                );
                *tex_size = size;
            }
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, fbo);
            self.gl
                .copy_tex_sub_image_2d(glow::TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
            self.gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }

    fn clear_fbo(&mut self, fbo: Option<glow::NativeFramebuffer>, size: Size2D<u32>, rgba: [f32; 4]) {
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, fbo);
            self.gl.viewport(0, 0, size.width as i32, size.height as i32);
            self.gl.disable(glow::SCISSOR_TEST);
            self.gl.color_mask(true, true, true, true);
            self.gl.clear_color(rgba[0], rgba[1], rgba[2], rgba[3]);
            self.gl.clear(glow::COLOR_BUFFER_BIT);
        }
    }

    fn clear_fbo_rect(
        &mut self,
        fbo: Option<glow::NativeFramebuffer>,
        size: Size2D<u32>,
        rect: Rect<u32>,
    ) {
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, fbo);
            self.gl.viewport(0, 0, size.width as i32, size.height as i32);
            self.gl.enable(glow::SCISSOR_TEST);
            self.gl.scissor(
                rect.origin.x as i32,
                rect.origin.y as i32,
                rect.size.width as i32,
                rect.size.height as i32,
            );
            self.gl.color_mask(true, true, true, true);
            self.gl.clear_color(0.0, 0.0, 0.0, 0.0);
            self.gl.clear(glow::COLOR_BUFFER_BIT);
            self.gl.disable(glow::SCISSOR_TEST);
        }
    }

    fn draw_lines(
        &mut self,
        fbo: Option<glow::NativeFramebuffer>,
        size: Size2D<u32>,
        instances: &[LineInstance],
    ) {
        if instances.is_empty() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(instances);
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, fbo);
            self.gl.viewport(0, 0, size.width as i32, size.height as i32);
            self.gl.disable(glow::SCISSOR_TEST);
            self.gl.enable(glow::BLEND);
            self.gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);

            self.gl.use_program(Some(self.line_pipeline.program));
            self.gl.uniform_2_f32(
                self.line_pipeline.u_viewport.as_ref(),
                size.width as f32,
                size.height as f32,
            );
            self.gl.bind_vertex_array(Some(self.line_pipeline.vao));
            self.gl
                .bind_buffer(glow::ARRAY_BUFFER, Some(self.line_pipeline.vbo));
            // Always orphan the streaming VBO before uploading so repeated draws within
            // the same frame never stall on or clobber in-flight GPU vertex reads.
            let cap = bytes
                .len()
                .max(self.line_pipeline.vbo_capacity_bytes)
                .next_power_of_two()
                .max(4096);
            self.gl
                .buffer_data_size(glow::ARRAY_BUFFER, cap as i32, glow::STREAM_DRAW);
            self.line_pipeline.vbo_capacity_bytes = cap;
            self.gl
                .buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, bytes);
            self.gl
                .draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 4, instances.len() as i32);
        }
    }

    fn draw_arcs(
        &mut self,
        fbo: Option<glow::NativeFramebuffer>,
        size: Size2D<u32>,
        instances: &[ArcInstance],
    ) {
        if instances.is_empty() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(instances);
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, fbo);
            self.gl.viewport(0, 0, size.width as i32, size.height as i32);
            self.gl.disable(glow::SCISSOR_TEST);
            self.gl.enable(glow::BLEND);
            self.gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);

            self.gl.use_program(Some(self.arc_pipeline.program));
            self.gl.uniform_2_f32(
                self.arc_pipeline.u_viewport.as_ref(),
                size.width as f32,
                size.height as f32,
            );
            self.gl.bind_vertex_array(Some(self.arc_pipeline.vao));
            self.gl
                .bind_buffer(glow::ARRAY_BUFFER, Some(self.arc_pipeline.vbo));
            // Always orphan the streaming VBO before uploading so repeated draws within
            // the same frame never stall on or clobber in-flight GPU vertex reads.
            let cap = bytes
                .len()
                .max(self.arc_pipeline.vbo_capacity_bytes)
                .next_power_of_two()
                .max(4096);
            self.gl
                .buffer_data_size(glow::ARRAY_BUFFER, cap as i32, glow::STREAM_DRAW);
            self.arc_pipeline.vbo_capacity_bytes = cap;
            self.gl
                .buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, bytes);
            self.gl
                .draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 4, instances.len() as i32);
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn blit_existing_texture(
        &mut self,
        fbo: Option<glow::NativeFramebuffer>,
        viewport: Size2D<u32>,
        tex: glow::NativeTexture,
        tex_size: Size2D<i32>,
        upload_size: Size2D<u32>,
        uv_rect: [f32; 4],
        dst_rect: [f32; 4],
        transform: Transform2D<f64>,
        filter: Filter,
        alpha: f32,
        blend_src_over: bool,
    ) {
        if upload_size.is_empty() || tex_size.width <= 0 || tex_size.height <= 0 {
            return;
        }
        let upload_w = upload_size.width as f32;
        let upload_h = upload_size.height as f32;
        let tex_w = tex_size.width as f32;
        let tex_h = tex_size.height as f32;
        let scale_u = upload_w / tex_w;
        let scale_v = upload_h / tex_h;

        let u0 = uv_rect[0] * scale_u;
        let v0 = uv_rect[1] * scale_v;
        let u1 = uv_rect[2] * scale_u;
        let v1 = uv_rect[3] * scale_v;

        // Clamp strictly to the half-texel interior of the active `uv_rect` sub-region
        // within `[0..upload_size]` so `GL_LINEAR` never bleeds outside sub-rect `drawImage`
        // bounds or into stale texels when reusing a larger texture slot.
        let half_u = 0.5 / tex_w;
        let half_v = 0.5 / tex_h;
        let max_valid_u = (upload_w - 0.5).max(0.5) / tex_w;
        let max_valid_v = (upload_h - 0.5).max(0.5) / tex_h;
        let u_lo = u0.min(u1);
        let u_hi = u0.max(u1);
        let v_lo = v0.min(v1);
        let v_hi = v0.max(v1);
        let min_u = (u_lo + half_u).clamp(half_u, max_valid_u);
        let max_u = (u_hi - half_u).clamp(min_u, max_valid_u);
        let min_v = (v_lo + half_v).clamp(half_v, max_valid_v);
        let max_v = (v_hi - half_v).clamp(min_v, max_valid_v);

        unsafe {
            self.gl.active_texture(glow::TEXTURE0);
            self.gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            let gl_filter = match filter {
                Filter::Bilinear => glow::LINEAR as i32,
                Filter::Nearest => glow::NEAREST as i32,
            };
            self.gl
                .tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, gl_filter);
            self.gl
                .tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, gl_filter);

            self.gl.bind_framebuffer(glow::FRAMEBUFFER, fbo);
            self.gl
                .viewport(0, 0, viewport.width as i32, viewport.height as i32);
            self.gl.disable(glow::SCISSOR_TEST);
            if blend_src_over {
                self.gl.enable(glow::BLEND);
                self.gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
            } else {
                self.gl.disable(glow::BLEND);
            }

            self.gl.use_program(Some(self.blit_pipeline.program));
            self.gl.uniform_2_f32(
                self.blit_pipeline.u_viewport.as_ref(),
                viewport.width as f32,
                viewport.height as f32,
            );
            self.gl.uniform_4_f32(
                self.blit_pipeline.u_dst_rect.as_ref(),
                dst_rect[0],
                dst_rect[1],
                dst_rect[2],
                dst_rect[3],
            );
            self.gl
                .uniform_4_f32(self.blit_pipeline.u_uv_rect.as_ref(), u0, v0, u1, v1);
            self.gl.uniform_4_f32(
                self.blit_pipeline.u_uv_clamp.as_ref(),
                min_u,
                min_v,
                max_u,
                max_v,
            );
            self.gl.uniform_3_f32(
                self.blit_pipeline.u_xform_x.as_ref(),
                transform.m11 as f32,
                transform.m21 as f32,
                transform.m31 as f32,
            );
            self.gl.uniform_3_f32(
                self.blit_pipeline.u_xform_y.as_ref(),
                transform.m12 as f32,
                transform.m22 as f32,
                transform.m32 as f32,
            );
            self.gl
                .uniform_1_f32(self.blit_pipeline.u_alpha.as_ref(), alpha);
            self.gl.uniform_1_i32(self.blit_pipeline.u_tex.as_ref(), 0);
            self.gl.bind_vertex_array(Some(self.blit_pipeline.vao));
            self.gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn upload_and_blit_rgba8(
        &mut self,
        fbo: Option<glow::NativeFramebuffer>,
        viewport: Size2D<u32>,
        pixels: &[u8],
        upload_size: Size2D<u32>,
        unpack_row_length_px: u32,
        uv_rect: [f32; 4],
        dst_rect: [f32; 4],
        transform: Transform2D<f64>,
        filter: Filter,
        alpha: f32,
        blend_src_over: bool,
    ) {
        if upload_size.is_empty() {
            return;
        }
        let upload_w = upload_size.width as i32;
        let upload_h = upload_size.height as i32;
        let slot = self.blit_pipeline.upload_tex_cursor;
        self.blit_pipeline.upload_tex_cursor = (slot + 1) % UPLOAD_TEX_RING_LEN;
        let tex = self.blit_pipeline.upload_tex_ring[slot];
        let mut tex_size = self.blit_pipeline.upload_tex_sizes[slot];

        unsafe {
            self.gl.active_texture(glow::TEXTURE0);
            self.gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            self.gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            self.gl
                .pixel_store_i32(glow::UNPACK_ROW_LENGTH, unpack_row_length_px as i32);

            if tex_size.width < upload_w || tex_size.height < upload_h {
                let alloc_w = tex_size.width.max(upload_w);
                let alloc_h = tex_size.height.max(upload_h);
                self.gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA8 as i32,
                    alloc_w,
                    alloc_h,
                    0,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(None),
                );
                tex_size = Size2D::new(alloc_w, alloc_h);
                self.blit_pipeline.upload_tex_sizes[slot] = tex_size;
            }

            self.gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                0,
                0,
                0,
                upload_w,
                upload_h,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(Some(pixels)),
            );
            self.gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, 0);
        }

        self.blit_existing_texture(
            fbo,
            viewport,
            tex,
            tex_size,
            upload_size,
            uv_rect,
            dst_rect,
            transform,
            filter,
            alpha,
            blend_src_over,
        );
    }

    pub(crate) fn read_fbo_rect(
        &mut self,
        fbo: Option<glow::NativeFramebuffer>,
        rect: Rect<u32>,
    ) -> Vec<u8> {
        let len = rect.size.width as usize * rect.size.height as usize * 4;
        let mut buf = vec![0u8; len];
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, fbo);
            self.gl.pixel_store_i32(glow::PACK_ALIGNMENT, 4);
            self.gl.pixel_store_i32(glow::PACK_ROW_LENGTH, 0);
            self.gl.read_pixels(
                rect.origin.x as i32,
                rect.origin.y as i32,
                rect.size.width as i32,
                rect.size.height as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(&mut buf[..])),
            );
        }
        buf
    }

    pub(crate) fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    pub(crate) fn image_buffer_kind(&self) -> ImageBufferKind {
        self.image_buffer_kind
    }

    pub(crate) fn render_inline_svg_scene(
        &mut self,
        swap_chain_id: CanvasId,
        target_size: Size2D<u32>,
        scene: &GpuSvgScene,
    ) -> bool {
        let Some(fbo) = self.ensure_attached(swap_chain_id) else {
            return false;
        };
        if self.svg_pipeline.is_none() {
            match SvgGlPipeline::try_new(&self.gl, self.quad_vbo, self.is_embedded) {
                Ok(pipeline) => self.svg_pipeline = Some(pipeline),
                Err(err) => {
                    warn!("Inline SVG GPU pipeline init failed: {err}");
                    return false;
                },
            }
        }
        if let Some(ref mut pipeline) = self.svg_pipeline {
            pipeline.render_scene(&self.gl, fbo, target_size, scene);
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub(crate) fn last_gl_error(&self) -> u32 {
        unsafe { self.gl.get_error() }
    }
}

impl Drop for PainterGLContext {
    fn drop(&mut self) {
        if self.make_current() {
            if let Some(mut svg_pipeline) = self.svg_pipeline.take() {
                svg_pipeline.destroy(&self.gl);
            }
            unsafe {
                self.gl.delete_buffer(self.quad_vbo);
                self.gl.delete_program(self.line_pipeline.program);
                self.gl.delete_vertex_array(self.line_pipeline.vao);
                self.gl.delete_buffer(self.line_pipeline.vbo);
                self.gl.delete_program(self.arc_pipeline.program);
                self.gl.delete_vertex_array(self.arc_pipeline.vao);
                self.gl.delete_buffer(self.arc_pipeline.vbo);
                self.gl.delete_program(self.blit_pipeline.program);
                self.gl.delete_vertex_array(self.blit_pipeline.vao);
                for tex in self.blit_pipeline.upload_tex_ring {
                    self.gl.delete_texture(tex);
                }
            }
            for id in self.pending_destroy.drain(..) {
                let _ = self
                    .webrender_swap_chains
                    .destroy(id, &self.device, &mut self.context);
                self.external_image_id_manager
                    .remove(&ExternalImageId(id.0));
            }
            let _ = self
                .anchor_swap_chain
                .destroy(&self.device, &mut self.context);
            let _ = self.device.destroy_context(&mut self.context);
        }
    }
}

enum PainterGLSlot {
    Ready(Rc<RefCell<PainterGLContext>>),
    Unavailable,
}

/// Manages lazily-initialized [`PainterGLContext`] instances (at most one per [`PainterId`])
/// on `CanvasPaintThread`.
pub(crate) struct GLBackendManager {
    painter_surfman_details_map: PainterSurfmanDetailsMap,
    webrender_swap_chains: Canvas2DSwapChains,
    busy_map: Canvas2DBusyMap,
    external_image_id_manager: WebRenderExternalImageIdManager,
    painters: FxHashMap<PainterId, PainterGLSlot>,
}

impl GLBackendManager {
    pub(crate) fn new(
        painter_surfman_details_map: PainterSurfmanDetailsMap,
        webrender_swap_chains: Canvas2DSwapChains,
        busy_map: Canvas2DBusyMap,
        external_image_id_manager: WebRenderExternalImageIdManager,
    ) -> Self {
        Self {
            painter_surfman_details_map,
            webrender_swap_chains,
            busy_map,
            external_image_id_manager,
            painters: FxHashMap::default(),
        }
    }

    fn get_or_init_context(
        &mut self,
        painter_id: PainterId,
    ) -> Option<Rc<RefCell<PainterGLContext>>> {
        if let Some(slot) = self.painters.get(&painter_id) {
            return match slot {
                PainterGLSlot::Ready(ctx) => Some(Rc::clone(ctx)),
                PainterGLSlot::Unavailable => None,
            };
        }
        // Do not cache Unavailable if the painter hasn't registered Surfman details yet.
        let details = self.painter_surfman_details_map.get(painter_id)?;
        let allow_software = force_gpu_canvas2d() || force_gpu_svg();
        match PainterGLContext::try_new(
            details,
            self.webrender_swap_chains.clone(),
            self.busy_map.clone(),
            self.external_image_id_manager.clone(),
            allow_software,
        ) {
            Ok(Some(ctx)) => {
                let rc = Rc::new(RefCell::new(ctx));
                self.painters
                    .insert(painter_id, PainterGLSlot::Ready(Rc::clone(&rc)));
                Some(rc)
            },
            Ok(None) => {
                self.painters.insert(painter_id, PainterGLSlot::Unavailable);
                None
            },
            Err(err) => {
                warn!("Canvas 2D GL init failed for {painter_id:?}: {err}; falling back to vello_cpu");
                self.painters.insert(painter_id, PainterGLSlot::Unavailable);
                None
            },
        }
    }

    pub(crate) fn try_create_target(
        &mut self,
        painter_id: PainterId,
        size: Size2D<u64>,
        will_read_frequently: bool,
        readback_count: u32,
    ) -> Option<SurfmanGLDrawTarget> {
        // Quick area/flag check before touching GL at all so small or readback-heavy canvases
        // never trigger unnecessary GL context creation.
        if !should_use_gpu_for_canvas(size, will_read_frequently, readback_count, u32::MAX) {
            return None;
        }
        let gl_ctx = self.get_or_init_context(painter_id)?;
        {
            let ctx = gl_ctx.borrow();
            if ctx.is_software_renderer && !force_gpu_canvas2d() {
                return None;
            }
            if !should_use_gpu_for_canvas(size, will_read_frequently, readback_count, ctx.max_texture_size) {
                return None;
            }
        }
        SurfmanGLDrawTarget::try_new(size.cast(), gl_ctx)
    }

    pub(crate) fn try_create_svg_target(
        &mut self,
        painter_id: PainterId,
        size: Size2D<u32>,
    ) -> Option<SvgGlTarget> {
        let gl_ctx = self.get_or_init_context(painter_id)?;
        if gl_ctx.borrow().is_software_renderer && !force_gpu_svg() {
            return None;
        }
        SvgGlTarget::try_new(size, gl_ctx)
    }

    pub(crate) fn drain_pending_destroys(&mut self) {
        for slot in self.painters.values() {
            if let PainterGLSlot::Ready(ctx) = slot {
                ctx.borrow_mut().drain_pending_destroys();
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuSurfaceState {
    /// Canvas is logically all transparent black (`[0, 0, 0, 0]`).
    Cleared,
    /// Authoritative pixels live in the GL back-buffer FBO (plus pending_clear / batches).
    GpuActive,
    /// Authoritative pixels live in `cpu_fallback` (e.g. after a non-SourceOver or clipped draw).
    CpuSynced,
}

pub(crate) struct SurfmanGLDrawTarget {
    gl_ctx: Rc<RefCell<PainterGLContext>>,
    swap_chain_id: CanvasId,
    external_image_id: ExternalImageId,
    size: Size2D<u32>,
    clips: Vec<(Path, Transform2D<f64>, FillRule)>,
    pending_clear: Option<[f32; 4]>,
    line_instances: Vec<LineInstance>,
    arc_instances: Vec<ArcInstance>,
    flatten_scratch: Vec<LineInstance>,
    gpu_state: GpuSurfaceState,
    cpu_fallback: Option<VelloCPUDrawTarget>,
    small_overlay_scratch: Option<VelloCPUDrawTarget>,
    preserve_tex: Option<glow::NativeTexture>,
    preserve_tex_size: Size2D<u32>,
    preserve_pending: bool,
    is_opaque: bool,
    dirty_since_present: bool,
    has_swapped_once: bool,
}

impl Drop for SurfmanGLDrawTarget {
    fn drop(&mut self) {
        let mut ctx = self.gl_ctx.borrow_mut();
        if let Some(tex) = self.preserve_tex.take() {
            ctx.delete_texture(tex);
        }
        ctx.retire_swap_chain(self.swap_chain_id);
    }
}

impl SurfmanGLDrawTarget {
    fn try_new(size: Size2D<u32>, gl_ctx: Rc<RefCell<PainterGLContext>>) -> Option<Self> {
        let clamped_size = Size2D::new(size.width.max(1), size.height.max(1));
        let (swap_chain_id, external_image_id) = gl_ctx
            .borrow_mut()
            .create_swap_chain(clamped_size.cast())
            .ok()?;
        Some(Self {
            gl_ctx,
            swap_chain_id,
            external_image_id,
            size: clamped_size,
            clips: Vec::new(),
            pending_clear: Some([0.0, 0.0, 0.0, 0.0]),
            line_instances: Vec::with_capacity(256),
            arc_instances: Vec::with_capacity(256),
            flatten_scratch: Vec::with_capacity(64),
            gpu_state: GpuSurfaceState::Cleared,
            cpu_fallback: None,
            small_overlay_scratch: None,
            preserve_tex: None,
            preserve_tex_size: Size2D::zero(),
            preserve_pending: false,
            is_opaque: false,
            dirty_since_present: true,
            has_swapped_once: false,
        })
    }

    pub(crate) fn clips_snapshot(&self) -> Vec<(Path, Transform2D<f64>, FillRule)> {
        self.clips.clone()
    }

    pub(crate) fn is_cleared(&self) -> bool {
        self.gpu_state == GpuSurfaceState::Cleared &&
            self.line_instances.is_empty() &&
            self.arc_instances.is_empty()
    }

    pub(crate) fn max_texture_size(&self) -> u32 {
        self.gl_ctx.borrow().max_texture_size
    }

    /// Ensure the GL FBO is authoritative (uploading `cpu_fallback` if currently `CpuSynced`),
    /// materialize any lazily-preserved previous frame if not superseded by a full clear,
    /// and flush any pending clear + instanced batches to the GL FBO.
    fn flush_gpu_batches(&mut self) {
        if self.gpu_state == GpuSurfaceState::CpuSynced {
            self.upload_cpu_fallback_to_gpu();
        }
        let has_clear = self.pending_clear.is_some();
        if has_clear {
            self.preserve_pending = false;
        }
        let has_preserve = self.preserve_pending;
        let has_lines = !self.line_instances.is_empty();
        let has_arcs = !self.arc_instances.is_empty();
        if !has_preserve && !has_clear && !has_lines && !has_arcs {
            return;
        }
        let mut ctx = self.gl_ctx.borrow_mut();
        let Some(fbo) = ctx.ensure_attached(self.swap_chain_id) else {
            self.preserve_pending = false;
            self.pending_clear = None;
            self.line_instances.clear();
            self.arc_instances.clear();
            return;
        };
        if has_preserve {
            self.preserve_pending = false;
            if let Some(tex) = self.preserve_tex {
                ctx.blit_existing_texture(
                    fbo,
                    self.size,
                    tex,
                    self.preserve_tex_size.cast(),
                    self.size,
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, self.size.width as f32, self.size.height as f32],
                    Transform2D::identity(),
                    Filter::Nearest,
                    1.0,
                    false,
                );
            }
        }
        if let Some(rgba) = self.pending_clear.take() {
            ctx.clear_fbo(fbo, self.size, rgba);
        }
        if has_lines {
            ctx.draw_lines(fbo, self.size, &self.line_instances);
            self.line_instances.clear();
        }
        if has_arcs {
            ctx.draw_arcs(fbo, self.size, &self.arc_instances);
            self.arc_instances.clear();
        }
    }

    fn upload_cpu_fallback_to_gpu(&mut self) {
        if self.gpu_state != GpuSurfaceState::CpuSynced {
            return;
        }
        self.preserve_pending = false;
        let Some(ref mut cpu) = self.cpu_fallback else {
            self.gpu_state = GpuSurfaceState::Cleared;
            return;
        };
        let is_cleared = cpu.is_cleared();
        self.is_opaque = cpu.is_opaque();
        if is_cleared {
            self.pending_clear = Some([0.0, 0.0, 0.0, 0.0]);
            self.gpu_state = GpuSurfaceState::Cleared;
            return;
        }
        let bytes = cpu.pixmap_bytes();
        let mut ctx = self.gl_ctx.borrow_mut();
        if let Some(fbo) = ctx.ensure_attached(self.swap_chain_id) {
            ctx.upload_and_blit_rgba8(
                fbo,
                self.size,
                bytes,
                self.size,
                0,
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, self.size.width as f32, self.size.height as f32],
                Transform2D::identity(),
                Filter::Nearest,
                1.0,
                false,
            );
        }
        self.gpu_state = GpuSurfaceState::GpuActive;
    }

    /// Prepare the full-canvas `cpu_fallback` target with the current canvas contents and clips
    /// so arbitrary Canvas 2D operations execute with 100% spec fidelity.
    fn ensure_cpu_synced(&mut self) -> &mut VelloCPUDrawTarget {
        if self.gpu_state == GpuSurfaceState::CpuSynced && self.cpu_fallback.is_some() {
            return self.cpu_fallback.as_mut().expect("checked is_some");
        }
        let was_cleared = self.is_cleared();
        let snapshot = if was_cleared {
            self.preserve_pending = false;
            Snapshot::cleared(self.size)
        } else {
            self.flush_gpu_batches();
            let mut ctx = self.gl_ctx.borrow_mut();
            if let Some(fbo) = ctx.ensure_attached(self.swap_chain_id) {
                let bytes = ctx.read_fbo_rect(fbo, Rect::from_size(self.size));
                let alpha_mode = if self.is_opaque {
                    SnapshotAlphaMode::Opaque
                } else {
                    SnapshotAlphaMode::Transparent {
                        premultiplied: true,
                    }
                };
                Snapshot::from_vec(self.size, SnapshotPixelFormat::RGBA, alpha_mode, bytes)
            } else {
                Snapshot::cleared(self.size)
            }
        };

        let cpu = match self.cpu_fallback.take() {
            Some(mut existing) if existing.get_size() == self.size.cast() => {
                existing.clear_to_transparent_black();
                if !was_cleared {
                    existing.put_image_data(snapshot, Rect::from_size(self.size));
                }
                for (path, transform, fill_rule) in &self.clips {
                    existing.push_clip(path, fill_rule.clone(), *transform);
                }
                existing
            },
            _ => VelloCPUDrawTarget::new_with_snapshot_and_clips(self.size, snapshot, &self.clips),
        };
        self.cpu_fallback = Some(cpu);
        self.preserve_pending = false;
        self.pending_clear = None;
        self.line_instances.clear();
        self.arc_instances.clear();
        self.gpu_state = GpuSurfaceState::CpuSynced;
        self.dirty_since_present = true;
        self.cpu_fallback.as_mut().expect("just inserted")
    }

    /// Fast hybrid `SourceOver` fallback: when unclipped and `dirty_rect` fits within
    /// `SMALL_OVERLAY_MAX_DIM`, rasterize ONLY the tight `dirty_rect` on a tiny reusable
    /// CPU scratch target and composite it onto the GL FBO with zero `glReadPixels`!
    /// Otherwise fall back to full `ensure_cpu_synced()`.
    fn run_fallback_draw<F>(
        &mut self,
        composition_op: CompositionOrBlending,
        dirty_rect: Option<Rect<u32>>,
        draw_fn: F,
    ) where
        F: FnOnce(&mut VelloCPUDrawTarget, Transform2D<f64>),
    {
        if self.gpu_state != GpuSurfaceState::CpuSynced &&
            self.clips.is_empty() &&
            composition_op == CompositionOrBlending::Composition(CompositionStyle::SourceOver) &&
            let Some(rect) = dirty_rect
        {
            if rect.is_empty() {
                return;
            }
            if rect.size.width <= SMALL_OVERLAY_MAX_DIM &&
                rect.size.height <= SMALL_OVERLAY_MAX_DIM
            {
                self.flush_gpu_batches();
                let need_realloc = match self.small_overlay_scratch {
                    Some(ref s) => {
                        let sz = s.get_size();
                        (sz.width as u32) < rect.size.width ||
                            (sz.height as u32) < rect.size.height
                    },
                    None => true,
                };
                if need_realloc {
                    let alloc_w = rect.size.width.max(64).min(SMALL_OVERLAY_MAX_DIM);
                    let alloc_h = rect.size.height.max(64).min(SMALL_OVERLAY_MAX_DIM);
                    self.small_overlay_scratch =
                        Some(VelloCPUDrawTarget::new(Size2D::new(alloc_w, alloc_h)));
                }
                let scratch = self.small_overlay_scratch.as_mut().expect("just ensured");
                scratch.clear_to_transparent_black();
                let offset_xform =
                    Transform2D::translation(-(rect.origin.x as f64), -(rect.origin.y as f64));
                draw_fn(scratch, offset_xform);
                let scratch_w = scratch.get_size().width as u32;
                let bytes = scratch.pixmap_bytes();

                let mut ctx = self.gl_ctx.borrow_mut();
                if let Some(fbo) = ctx.ensure_attached(self.swap_chain_id) {
                    ctx.upload_and_blit_rgba8(
                        fbo,
                        self.size,
                        bytes,
                        rect.size,
                        scratch_w,
                        [0.0, 0.0, 1.0, 1.0],
                        [
                            rect.origin.x as f32,
                            rect.origin.y as f32,
                            rect.size.width as f32,
                            rect.size.height as f32,
                        ],
                        Transform2D::identity(),
                        Filter::Nearest,
                        1.0,
                        true,
                    );
                }
                self.gpu_state = GpuSurfaceState::GpuActive;
                self.dirty_since_present = true;
                return;
            }
        }

        let cpu = self.ensure_cpu_synced();
        draw_fn(cpu, Transform2D::identity());
        self.is_opaque = cpu.is_opaque();
        self.dirty_since_present = true;
    }

    #[inline]
    fn clamp_bbox_to_canvas(&self, bbox: Rect<f64>, pad: f64) -> Option<Rect<u32>> {
        if !(bbox.origin.x.is_finite() &&
            bbox.origin.y.is_finite() &&
            bbox.size.width.is_finite() &&
            bbox.size.height.is_finite())
        {
            return None;
        }
        let x0 = (bbox.origin.x - pad).floor().max(0.0);
        let y0 = (bbox.origin.y - pad).floor().max(0.0);
        let x1 = (bbox.origin.x + bbox.size.width + pad)
            .ceil()
            .min(self.size.width as f64);
        let y1 = (bbox.origin.y + bbox.size.height + pad)
            .ceil()
            .min(self.size.height as f64);
        if x1 <= x0 || y1 <= y0 {
            return Some(Rect::zero());
        }
        Some(Rect::new(
            Point2D::new(x0 as u32, y0 as u32),
            Size2D::new((x1 - x0) as u32, (y1 - y0) as u32),
        ))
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
        const EPS: f64 = 1e-6;
        let max_x = transformed_rect.origin.x + transformed_rect.size.width;
        let max_y = transformed_rect.origin.y + transformed_rect.size.height;
        transformed_rect.origin.x <= EPS &&
            transformed_rect.origin.y <= EPS &&
            max_x >= self.size.width as f64 - EPS &&
            max_y >= self.size.height as f64 - EPS
    }

    #[inline]
    fn begin_line_batch(&mut self) {
        if self.gpu_state == GpuSurfaceState::CpuSynced {
            self.upload_cpu_fallback_to_gpu();
        }
        if !self.arc_instances.is_empty() {
            self.flush_gpu_batches();
        }
        self.gpu_state = GpuSurfaceState::GpuActive;
        self.dirty_since_present = true;
    }

    #[inline]
    fn begin_arc_batch(&mut self) {
        if self.gpu_state == GpuSurfaceState::CpuSynced {
            self.upload_cpu_fallback_to_gpu();
        }
        if !self.line_instances.is_empty() {
            self.flush_gpu_batches();
        }
        self.gpu_state = GpuSurfaceState::GpuActive;
        self.dirty_since_present = true;
    }

    /// Try to emit a multi-segment opaque stroked path (`Paths`) directly into `line_instances`
    /// via `kurbo::flatten`. Returns `true` if handled on GPU, `false` to fall back to CPU.
    fn try_stroke_multisegment_path_gpu(
        &mut self,
        path: &Path,
        rgba: [f32; 4],
        line_options: &LineOptions,
        transform: Transform2D<f64>,
        scale: f64,
    ) -> bool {
        // Multi-segment overlapping round joints are exact only when fully opaque (`a == 1.0`).
        if rgba[3] < 1.0 - 1e-4 {
            return false;
        }
        let hw = (0.5 * line_options.width * scale) as f32;
        if !(hw.is_finite() && hw > 0.0) {
            return false;
        }
        let cap_code = line_cap_to_f32(line_options.cap_style);
        let allow_sharp_corners = line_options.join_style == LineJoinStyle::Round;
        let flat_tol = (0.25 / scale).clamp(1e-3, 0.25);

        // Pre-scan path elements before flattening: `kurbo::flatten` only tests perpendicular
        // distance from the chord `p0 -> p_end`, so collinear/near-collinear reversing curves
        // (common in MotionMark `Paths`) either emit zero segments (100% dropped) or chop off
        // turnaround excursions beyond `p0`/`p_end`. Also track whether the input path has any
        // non-zero span so `flatten_scratch.is_empty()` never silently drops non-degenerate paths.
        let mut scan_cur: Option<kurbo::Point> = None;
        let mut scan_subpath_start: Option<kurbo::Point> = None;
        let mut has_nonzero_span = false;
        let control_reverses_chord =
            |p0: kurbo::Point, p_end: kurbo::Point, ctrls: &[kurbo::Point]| -> bool {
                let dx = p_end.x - p0.x;
                let dy = p_end.y - p0.y;
                let len_sq = dx * dx + dy * dy;
                if len_sq <= 1e-10 {
                    // Zero-chord loopback / reversal with non-zero control arm span.
                    return ctrls.iter().any(|c| {
                        let cx = c.x - p0.x;
                        let cy = c.y - p0.y;
                        cx * cx + cy * cy > 1e-10
                    });
                }
                let lo = -1e-4 * len_sq;
                let hi = (1.0 + 1e-4) * len_sq;
                ctrls.iter().any(|c| {
                    let dot = (c.x - p0.x) * dx + (c.y - p0.y) * dy;
                    dot < lo || dot > hi
                })
            };

        for &el in path.as_bez_path().elements() {
            match el {
                kurbo::PathEl::MoveTo(pt) => {
                    scan_subpath_start = Some(pt);
                    scan_cur = Some(pt);
                },
                kurbo::PathEl::LineTo(pt) => {
                    if let Some(p0) = scan_cur {
                        let dx = pt.x - p0.x;
                        let dy = pt.y - p0.y;
                        if dx * dx + dy * dy > 1e-10 {
                            has_nonzero_span = true;
                        }
                    } else {
                        scan_subpath_start = Some(pt);
                    }
                    scan_cur = Some(pt);
                },
                kurbo::PathEl::QuadTo(p1, p2) => {
                    if let Some(p0) = scan_cur {
                        if control_reverses_chord(p0, p2, &[p1]) {
                            return false;
                        }
                        if (p1.x - p0.x).hypot(p1.y - p0.y) > 1e-5 ||
                            (p2.x - p0.x).hypot(p2.y - p0.y) > 1e-5
                        {
                            has_nonzero_span = true;
                        }
                    } else {
                        scan_subpath_start = Some(p2);
                    }
                    scan_cur = Some(p2);
                },
                kurbo::PathEl::CurveTo(p1, p2, p3) => {
                    if let Some(p0) = scan_cur {
                        if control_reverses_chord(p0, p3, &[p1, p2]) {
                            return false;
                        }
                        if (p1.x - p0.x).hypot(p1.y - p0.y) > 1e-5 ||
                            (p2.x - p0.x).hypot(p2.y - p0.y) > 1e-5 ||
                            (p3.x - p0.x).hypot(p3.y - p0.y) > 1e-5
                        {
                            has_nonzero_span = true;
                        }
                    } else {
                        scan_subpath_start = Some(p3);
                    }
                    scan_cur = Some(p3);
                },
                kurbo::PathEl::ClosePath => {
                    if let (Some(p0), Some(start)) = (scan_cur, scan_subpath_start) {
                        let dx = start.x - p0.x;
                        let dy = start.y - p0.y;
                        if dx * dx + dy * dy > 1e-10 {
                            has_nonzero_span = true;
                        }
                    }
                    scan_cur = scan_subpath_start;
                },
            }
        }

        self.flatten_scratch.clear();
        let mut subpath_start: Option<Point2D<f32>> = None;
        let mut cur: Option<Point2D<f32>> = None;
        let mut subpath_first_idx: usize = 0;
        let mut subpath_closed = false;
        let mut prev_dir: Option<(f32, f32)> = None;
        let mut first_dir: Option<(f32, f32)> = None;
        let mut rejected = false;

        let check_open_subpath_ends =
            |scratch: &[LineInstance], first_idx: usize, closed: bool, rejected: &mut bool| {
                if *rejected || allow_sharp_corners || closed || hw <= 1.5 {
                    return;
                }
                let count = scratch.len().saturating_sub(first_idx);
                if count < 2 {
                    return;
                }
                let hw_sq = hw * hw;
                let first = &scratch[first_idx];
                let first_len_sq = (first.x1 - first.x0).powi(2) + (first.y1 - first.y0).powi(2);
                let last = &scratch[scratch.len() - 1];
                let last_len_sq = (last.x1 - last.x0).powi(2) + (last.y1 - last.y0).powi(2);
                if first_len_sq < hw_sq || last_len_sq < hw_sq {
                    *rejected = true;
                }
            };

        let push_seg = |scratch: &mut Vec<LineInstance>,
                        p0: Point2D<f32>,
                        p1: Point2D<f32>,
                        prev_dir: &mut Option<(f32, f32)>,
                        first_dir: &mut Option<(f32, f32)>,
                        rejected: &mut bool| {
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let len_sq = dx * dx + dy * dy;
            if len_sq <= 1e-10 {
                return;
            }
            let inv_len = len_sq.sqrt().recip();
            let dir = (dx * inv_len, dy * inv_len);
            if let Some(pd) = *prev_dir {
                let dot = pd.0 * dir.0 + pd.1 * dir.1;
                if !allow_sharp_corners && dot < 0.90 {
                    *rejected = true;
                    return;
                }
                // Connect previous segment to this segment smoothly with a round vertex joint.
                if let Some(prev_inst) = scratch.last_mut() {
                    prev_inst.end_cap = 1.0;
                }
                scratch.push(LineInstance {
                    x0: p0.x,
                    y0: p0.y,
                    x1: p1.x,
                    y1: p1.y,
                    half_width: hw,
                    start_cap: 1.0,
                    end_cap: cap_code,
                    _pad: 0.0,
                    r: rgba[0],
                    g: rgba[1],
                    b: rgba[2],
                    a: rgba[3],
                });
            } else {
                *first_dir = Some(dir);
                scratch.push(LineInstance {
                    x0: p0.x,
                    y0: p0.y,
                    x1: p1.x,
                    y1: p1.y,
                    half_width: hw,
                    start_cap: cap_code,
                    end_cap: cap_code,
                    _pad: 0.0,
                    r: rgba[0],
                    g: rgba[1],
                    b: rgba[2],
                    a: rgba[3],
                });
            }
            *prev_dir = Some(dir);
        };

        kurbo::flatten(path.as_bez_path().elements().iter().copied(), flat_tol, |el| {
            if rejected {
                return;
            }
            match el {
                kurbo::PathEl::MoveTo(pt) => {
                    check_open_subpath_ends(
                        &self.flatten_scratch,
                        subpath_first_idx,
                        subpath_closed,
                        &mut rejected,
                    );
                    if rejected {
                        return;
                    }
                    let tp = transform.transform_point(Point2D::new(pt.x, pt.y));
                    let p = Point2D::new(tp.x as f32, tp.y as f32);
                    subpath_start = Some(p);
                    cur = Some(p);
                    subpath_first_idx = self.flatten_scratch.len();
                    subpath_closed = false;
                    prev_dir = None;
                    first_dir = None;
                },
                kurbo::PathEl::LineTo(pt) => {
                    let tp = transform.transform_point(Point2D::new(pt.x, pt.y));
                    let p = Point2D::new(tp.x as f32, tp.y as f32);
                    if let Some(p0) = cur {
                        push_seg(
                            &mut self.flatten_scratch,
                            p0,
                            p,
                            &mut prev_dir,
                            &mut first_dir,
                            &mut rejected,
                        );
                    } else {
                        subpath_start = Some(p);
                        subpath_first_idx = self.flatten_scratch.len();
                        subpath_closed = false;
                    }
                    cur = Some(p);
                },
                kurbo::PathEl::ClosePath => {
                    if let (Some(p0), Some(start)) = (cur, subpath_start) {
                        push_seg(
                            &mut self.flatten_scratch,
                            p0,
                            start,
                            &mut prev_dir,
                            &mut first_dir,
                            &mut rejected,
                        );
                        if !rejected && let (Some(pd), Some(fd)) = (prev_dir, first_dir) {
                            let dot = pd.0 * fd.0 + pd.1 * fd.1;
                            if !allow_sharp_corners && dot < 0.90 {
                                rejected = true;
                            } else if self.flatten_scratch.len() > subpath_first_idx {
                                self.flatten_scratch[subpath_first_idx].start_cap = 1.0;
                                if let Some(last) = self.flatten_scratch.last_mut() {
                                    last.end_cap = 1.0;
                                }
                            }
                        }
                    }
                    subpath_closed = true;
                    cur = subpath_start;
                    prev_dir = None;
                    first_dir = None;
                },
                kurbo::PathEl::QuadTo(..) | kurbo::PathEl::CurveTo(..) => unreachable!(),
            }
        });

        check_open_subpath_ends(
            &self.flatten_scratch,
            subpath_first_idx,
            subpath_closed,
            &mut rejected,
        );

        if rejected {
            self.flatten_scratch.clear();
            return false;
        }
        if self.flatten_scratch.is_empty() {
            return !has_nonzero_span && line_options.cap_style == LineCapStyle::Butt;
        }
        self.begin_line_batch();
        self.line_instances
            .extend_from_slice(&self.flatten_scratch);
        self.flatten_scratch.clear();
        true
    }
}

#[inline]
fn color_to_straight_rgba(color: AbsoluteColor, global_alpha: f64) -> [f32; 4] {
    let srgb = color.into_srgb_legacy();
    [
        srgb.components.0,
        srgb.components.1,
        srgb.components.2,
        (srgb.alpha * (global_alpha as f32)).clamp(0.0, 1.0),
    ]
}

#[inline]
fn line_cap_to_f32(cap: LineCapStyle) -> f32 {
    match cap {
        LineCapStyle::Butt => 0.0,
        LineCapStyle::Round => 1.0,
        LineCapStyle::Square => 2.0,
    }
}

/// If `transform` is a similarity transform (translation + rotation + uniform scale + optional
/// reflection), returns `(uniform_scale, det_sign)`. Otherwise returns `None`.
#[inline]
fn isotropic_transform_scale(transform: Transform2D<f64>) -> Option<(f64, f64)> {
    let col0_sq = transform.m11 * transform.m11 + transform.m12 * transform.m12;
    let col1_sq = transform.m21 * transform.m21 + transform.m22 * transform.m22;
    if !(col0_sq.is_finite() && col1_sq.is_finite()) || col0_sq <= 1e-12 {
        return None;
    }
    let dot = transform.m11 * transform.m21 + transform.m12 * transform.m22;
    if (col0_sq - col1_sq).abs() > 1e-4 * col0_sq || dot.abs() > 1e-4 * col0_sq {
        return None;
    }
    let det = transform.m11 * transform.m22 - transform.m12 * transform.m21;
    Some((col0_sq.sqrt(), if det < 0.0 { -1.0 } else { 1.0 }))
}

/// Converts a transformed rectangle into a `LineInstance` (with Butt caps) when the
/// transform has orthogonal columns (all translations, rotations, and axis-aligned scales).
#[inline]
fn rect_to_line_instance(
    rect: &Rect<f32>,
    transform: Transform2D<f64>,
    rgba: [f32; 4],
) -> Option<LineInstance> {
    if rect.is_empty() {
        return None;
    }
    let col0_sq = transform.m11 * transform.m11 + transform.m12 * transform.m12;
    let col1_sq = transform.m21 * transform.m21 + transform.m22 * transform.m22;
    if !(col0_sq.is_finite() && col1_sq.is_finite()) || col0_sq <= 1e-12 || col1_sq <= 1e-12 {
        return None;
    }
    let dot = transform.m11 * transform.m21 + transform.m12 * transform.m22;
    if dot.abs() > 1e-4 * (col0_sq * col1_sq).sqrt() {
        return None;
    }
    let cx = rect.origin.x as f64 + 0.5 * rect.size.width as f64;
    let cy = rect.origin.y as f64 + 0.5 * rect.size.height as f64;
    let center = transform.transform_point(Point2D::new(cx, cy));
    let hx = 0.5 * rect.size.width as f64;
    let hy = 0.5 * rect.size.height as f64;
    let ux = transform.m11 * hx;
    let uy = transform.m12 * hx;
    let vy_len = ((transform.m21 * hy).powi(2) + (transform.m22 * hy).powi(2)).sqrt();
    Some(LineInstance {
        x0: (center.x - ux) as f32,
        y0: (center.y - uy) as f32,
        x1: (center.x + ux) as f32,
        y1: (center.y + uy) as f32,
        half_width: vy_len as f32,
        start_cap: 0.0,
        end_cap: 0.0,
        _pad: 0.0,
        r: rgba[0],
        g: rgba[1],
        b: rgba[2],
        a: rgba[3],
    })
}

/// Build an [`ArcInstance`] in canvas device pixels from an analytic circular arc or pie wedge
/// under a similarity transform.
#[expect(clippy::too_many_arguments)]
fn build_arc_instance(
    cx: f64,
    cy: f64,
    radius: f64,
    start_angle: f64,
    sweep: f64,
    transform: Transform2D<f64>,
    scale: f64,
    det_sign: f64,
    is_fill: bool,
    half_width: f64,
    cap_style: LineCapStyle,
    rgba: [f32; 4],
) -> ArcInstance {
    let center = transform.transform_point(Point2D::new(cx, cy));
    let scaled_r = (radius * scale) as f32;
    let scaled_hw = (half_width * scale) as f32;
    let abs_sweep = sweep.abs();
    let is_full = abs_sweep >= TAU - 1e-6;
    let (mid_cos, mid_sin, sc_cos, sc_sin) = if is_full {
        (1.0f32, 0.0f32, -1.0f32, 0.0f32)
    } else {
        // Transform the local arc midpoint unit vector through the linear part of `transform`,
        // which handles both rotations and reflections (`det_sign < 0`) cleanly.
        let local_mid = start_angle + 0.5 * sweep;
        let (ls, lc) = local_mid.sin_cos();
        let tx = transform.m11 * lc + transform.m21 * ls;
        let ty = transform.m12 * lc + transform.m22 * ls;
        let inv_len = (tx * tx + ty * ty).sqrt().recip();
        let _ = det_sign;
        let half_sweep = (0.5 * abs_sweep).min(PI);
        let (hs, hc) = half_sweep.sin_cos();
        ((tx * inv_len) as f32, (ty * inv_len) as f32, hc as f32, hs as f32)
    };
    ArcInstance {
        cx: center.x as f32,
        cy: center.y as f32,
        radius: scaled_r,
        half_width: scaled_hw,
        mid_cos,
        mid_sin,
        sc_cos,
        sc_sin,
        is_fill: if is_fill { 1.0 } else { 0.0 },
        is_full: if is_full { 1.0 } else { 0.0 },
        cap_mode: line_cap_to_f32(cap_style),
        _pad: 0.0,
        r: rgba[0],
        g: rgba[1],
        b: rgba[2],
        a: rgba[3],
    }
}

impl GenericDrawTarget for SurfmanGLDrawTarget {
    type SourceSurface = Arc<vello_cpu::Pixmap>;

    fn new(_size: Size2D<u32>) -> Self {
        unreachable!("SurfmanGLDrawTarget must be constructed via GLBackendManager")
    }

    fn create_similar_draw_target(&self, _size: &Size2D<i32>) -> Self {
        unreachable!("SurfmanGLDrawTarget uses resize_and_clear instead of create_similar_draw_target")
    }

    fn resize_and_clear(&mut self, size: Size2D<i32>) {
        let new_size = Size2D::new(size.width.max(1) as u32, size.height.max(1) as u32);
        self.clips.clear();
        self.line_instances.clear();
        self.arc_instances.clear();
        self.cpu_fallback = None;
        self.preserve_pending = false;
        self.size = new_size;
        {
            let mut ctx = self.gl_ctx.borrow_mut();
            if self.preserve_tex_size != new_size {
                if let Some(tex) = self.preserve_tex.take() {
                    ctx.delete_texture(tex);
                }
                self.preserve_tex_size = Size2D::zero();
            }
            ctx.resize_swap_chain(self.swap_chain_id, new_size.cast());
        }
        self.pending_clear = Some([0.0, 0.0, 0.0, 0.0]);
        self.gpu_state = GpuSurfaceState::Cleared;
        self.is_opaque = false;
        self.has_swapped_once = false;
        self.dirty_since_present = true;
    }

    fn clear_to_transparent_black(&mut self) {
        self.clips.clear();
        self.line_instances.clear();
        self.arc_instances.clear();
        if let Some(ref mut cpu) = self.cpu_fallback {
            cpu.clear_to_transparent_black();
        }
        self.preserve_pending = false;
        self.pending_clear = Some([0.0, 0.0, 0.0, 0.0]);
        self.gpu_state = GpuSurfaceState::Cleared;
        self.is_opaque = false;
        self.dirty_since_present = true;
    }

    fn canvas_store_sizes(
        &self,
        ops: &mut malloc_size_of::MallocSizeOfOps,
    ) -> Option<Vec<CanvasStoreSizesPerType>> {
        let surface_bytes = self.size.width as usize * self.size.height as usize * 4;
        let preserve_bytes = if self.preserve_tex.is_some() {
            self.preserve_tex_size.width as usize * self.preserve_tex_size.height as usize * 4
        } else {
            0
        };
        let gpu_bytes = surface_bytes * 3 + preserve_bytes;
        let cpu_bytes: usize = self.cpu_fallback.as_ref().map_or(0, |cpu| {
            cpu.canvas_store_sizes(ops)
                .into_iter()
                .flatten()
                .map(|entry| entry.size)
                .sum()
        });
        let scratch_bytes: usize = self.small_overlay_scratch.as_ref().map_or(0, |s| {
            s.canvas_store_sizes(ops)
                .into_iter()
                .flatten()
                .map(|entry| entry.size)
                .sum()
        });
        let batch_bytes = self.line_instances.capacity() * std::mem::size_of::<LineInstance>() +
            self.arc_instances.capacity() * std::mem::size_of::<ArcInstance>();
        Some(vec![
            CanvasStoreSizesPerType {
                name: "surfman-gl-cpu",
                size: cpu_bytes + scratch_bytes + batch_bytes,
                kind: ReportKind::ExplicitSystemHeapSize,
            },
            CanvasStoreSizesPerType {
                name: "surfman-gl-gpu",
                size: gpu_bytes,
                kind: ReportKind::ExplicitUnknownLocationSize,
            },
        ])
    }

    fn clear_rect(&mut self, rect: &Rect<f32>, transform: Transform2D<f64>) {
        if self.clips.is_empty() && self.is_axis_aligned_viewport_cover(rect, transform) {
            self.line_instances.clear();
            self.arc_instances.clear();
            if let Some(ref mut cpu) = self.cpu_fallback {
                cpu.clear_to_transparent_black();
            }
            self.preserve_pending = false;
            self.pending_clear = Some([0.0, 0.0, 0.0, 0.0]);
            self.gpu_state = GpuSurfaceState::Cleared;
            self.is_opaque = false;
            self.dirty_since_present = true;
            return;
        }

        // Fast GPU scissor clear for axis-aligned unclipped partial integer rects.
        if self.clips.is_empty() &&
            self.gpu_state != GpuSurfaceState::CpuSynced &&
            ((transform.m12 == 0.0 && transform.m21 == 0.0) ||
                (transform.m11 == 0.0 && transform.m22 == 0.0))
        {
            let tr = transform.outer_transformed_rect(&rect.cast());
            let is_integer = tr.origin.x.fract() == 0.0 &&
                tr.origin.y.fract() == 0.0 &&
                tr.size.width.fract() == 0.0 &&
                tr.size.height.fract() == 0.0;
            if is_integer && let Some(clamped) = self.clamp_bbox_to_canvas(tr, 0.0) {
                if clamped.is_empty() {
                    return;
                }
                if self.is_cleared() {
                    return;
                }
                self.flush_gpu_batches();
                let mut ctx = self.gl_ctx.borrow_mut();
                if let Some(fbo) = ctx.ensure_attached(self.swap_chain_id) {
                    ctx.clear_fbo_rect(fbo, self.size, clamped);
                }
                self.gpu_state = GpuSurfaceState::GpuActive;
                self.is_opaque = false;
                self.dirty_since_present = true;
                return;
            }
        }

        let cpu = self.ensure_cpu_synced();
        cpu.clear_rect(rect, transform);
        self.is_opaque = cpu.is_opaque();
        self.dirty_since_present = true;
    }

    fn copy_surface(
        &mut self,
        surface: Self::SourceSurface,
        source: Rect<i32>,
        destination: Point2D<i32>,
    ) {
        let src_w = surface.width() as i32;
        let src_h = surface.height() as i32;
        let Some(clipped_src) = source.intersection(&Rect::new(Point2D::zero(), Size2D::new(src_w, src_h))) else {
            return;
        };
        let dst_rect = Rect::new(
            Point2D::new(
                destination.x + (clipped_src.origin.x - source.origin.x),
                destination.y + (clipped_src.origin.y - source.origin.y),
            ),
            clipped_src.size,
        );
        let Some(clipped_dst) = dst_rect.intersection(&Rect::from_size(self.size.cast())) else {
            return;
        };
        let adj_src_x = clipped_src.origin.x + (clipped_dst.origin.x - dst_rect.origin.x);
        let adj_src_y = clipped_src.origin.y + (clipped_dst.origin.y - dst_rect.origin.y);
        let rect_u32 = clipped_dst.to_u32();

        if self.gpu_state == GpuSurfaceState::CpuSynced {
            let cpu = self.ensure_cpu_synced();
            cpu.copy_surface(surface, source, destination);
            self.is_opaque = cpu.is_opaque();
            self.dirty_since_present = true;
            return;
        }

        self.flush_gpu_batches();
        let bytes = surface.data_as_u8_slice();
        let row_bytes = surface.width() as usize * 4;
        let start_offset = adj_src_y as usize * row_bytes + adj_src_x as usize * 4;
        let mut ctx = self.gl_ctx.borrow_mut();
        if let Some(fbo) = ctx.ensure_attached(self.swap_chain_id) {
            ctx.upload_and_blit_rgba8(
                fbo,
                self.size,
                &bytes[start_offset..],
                rect_u32.size,
                surface.width() as u32,
                [0.0, 0.0, 1.0, 1.0],
                [
                    rect_u32.origin.x as f32,
                    rect_u32.origin.y as f32,
                    rect_u32.size.width as f32,
                    rect_u32.size.height as f32,
                ],
                Transform2D::identity(),
                Filter::Nearest,
                1.0,
                false,
            );
        }
        self.gpu_state = GpuSurfaceState::GpuActive;
        self.is_opaque = false;
        self.dirty_since_present = true;
    }

    fn put_image_data(&mut self, mut snapshot: Snapshot, rect: Rect<u32>) {
        assert_eq!(rect.size, snapshot.size());
        let canvas = Rect::from_size(self.size.to_i32());
        let dest_i32 = Rect::new(rect.origin.to_i32(), rect.size.to_i32());
        let Some(dest) = dest_i32.intersection(&canvas) else {
            return;
        };
        let dest_u32 = dest.to_u32();
        let src_origin = Point2D::new(
            (dest.origin.x - rect.origin.x as i32) as u32,
            (dest.origin.y - rect.origin.y as i32) as u32,
        );

        if self.gpu_state == GpuSurfaceState::CpuSynced {
            let cpu = self.ensure_cpu_synced();
            cpu.put_image_data(snapshot, rect);
            self.is_opaque = cpu.is_opaque();
            self.dirty_since_present = true;
            return;
        }

        let is_full = dest_u32 == Rect::from_size(self.size) &&
            src_origin == Point2D::zero() &&
            snapshot.size() == self.size;
        let may_have_transparency = snapshot.alpha_mode() != SnapshotAlphaMode::Opaque;
        snapshot.transform(
            SnapshotAlphaMode::Transparent {
                premultiplied: true,
            },
            SnapshotPixelFormat::RGBA,
        );

        if is_full {
            // Discarding prior GPU state avoids redundant work before replacing the whole surface.
            self.preserve_pending = false;
            self.pending_clear = None;
            self.line_instances.clear();
            self.arc_instances.clear();
            self.is_opaque = !may_have_transparency;
        } else {
            self.flush_gpu_batches();
            if may_have_transparency {
                self.is_opaque = false;
            }
        }

        let row_bytes = snapshot.size().width as usize * 4;
        let start_offset = src_origin.y as usize * row_bytes + src_origin.x as usize * 4;
        let mut ctx = self.gl_ctx.borrow_mut();
        if let Some(fbo) = ctx.ensure_attached(self.swap_chain_id) {
            ctx.upload_and_blit_rgba8(
                fbo,
                self.size,
                &snapshot.as_raw_bytes()[start_offset..],
                dest_u32.size,
                snapshot.size().width,
                [0.0, 0.0, 1.0, 1.0],
                [
                    dest_u32.origin.x as f32,
                    dest_u32.origin.y as f32,
                    dest_u32.size.width as f32,
                    dest_u32.size.height as f32,
                ],
                Transform2D::identity(),
                Filter::Nearest,
                1.0,
                false,
            );
        }
        self.gpu_state = GpuSurfaceState::GpuActive;
        self.dirty_since_present = true;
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
        let max_tex = self.max_texture_size();
        if self.clips.is_empty() &&
            self.gpu_state != GpuSurfaceState::CpuSynced &&
            composition_options.composition_operation ==
                CompositionOrBlending::Composition(CompositionStyle::SourceOver) &&
            surface.width() > 0 &&
            surface.height() > 0 &&
            (surface.width() as u32) <= max_tex &&
            (surface.height() as u32) <= max_tex
        {
            self.flush_gpu_batches();
            let sw = surface.width() as f32;
            let sh = surface.height() as f32;
            let uv_rect = [
                (source.origin.x as f32) / sw,
                (source.origin.y as f32) / sh,
                ((source.origin.x + source.size.width) as f32) / sw,
                ((source.origin.y + source.size.height) as f32) / sh,
            ];
            let dst_rect = [
                dest.origin.x as f32,
                dest.origin.y as f32,
                dest.size.width as f32,
                dest.size.height as f32,
            ];
            let mut ctx = self.gl_ctx.borrow_mut();
            if let Some(fbo) = ctx.ensure_attached(self.swap_chain_id) {
                ctx.upload_and_blit_rgba8(
                    fbo,
                    self.size,
                    surface.data_as_u8_slice(),
                    Size2D::new(surface.width() as u32, surface.height() as u32),
                    0,
                    uv_rect,
                    dst_rect,
                    transform,
                    filter,
                    composition_options.alpha as f32,
                    true,
                );
            }
            self.gpu_state = GpuSurfaceState::GpuActive;
            self.dirty_since_present = true;
            return;
        }

        let dirty = self.clamp_bbox_to_canvas(transform.outer_transformed_rect(&dest), 2.0);
        self.run_fallback_draw(
            composition_options.composition_operation,
            dirty,
            |cpu, offset| {
                cpu.draw_surface(
                    surface,
                    dest,
                    source,
                    filter,
                    composition_options,
                    transform.then(&offset),
                );
            },
        );
    }

    fn draw_surface_with_shadow(
        &self,
        _surface: Self::SourceSurface,
        _dest: &Point2D<f32>,
        _shadow_options: ShadowOptions,
        _composition_options: CompositionOptions,
    ) {
        log::warn!("no support for drawing shadows");
    }

    fn fill(
        &mut self,
        path: &Path,
        fill_rule: FillRule,
        style: FillOrStrokeStyle,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        // Fast GPU instanced path for filled full circles and pie wedges (MotionMark `Canvas Arcs`).
        if self.clips.is_empty() &&
            composition_options.composition_operation ==
                CompositionOrBlending::Composition(CompositionStyle::SourceOver) &&
            let FillOrStrokeStyle::Color(color) = &style &&
            let Some((scale, det_sign)) = isotropic_transform_scale(transform)
        {
            let arc_params = match path.simple_hint() {
                Some(SimplePathHint::PieWedge {
                    cx,
                    cy,
                    radius,
                    start_angle,
                    sweep,
                }) => Some((cx, cy, radius, start_angle, sweep)),
                Some(SimplePathHint::CircularArc {
                    cx,
                    cy,
                    radius,
                    start_angle,
                    sweep,
                }) if sweep.abs() >= TAU - 1e-6 => Some((cx, cy, radius, start_angle, sweep)),
                _ => None,
            };
            if let Some((cx, cy, radius, start_angle, sweep)) = arc_params {
                let rgba = color_to_straight_rgba(*color, composition_options.alpha);
                if rgba[3] > 0.0 {
                    let inst = build_arc_instance(
                        cx,
                        cy,
                        radius,
                        start_angle,
                        sweep,
                        transform,
                        scale,
                        det_sign,
                        true,
                        0.0,
                        LineCapStyle::Butt,
                        rgba,
                    );
                    self.begin_arc_batch();
                    self.arc_instances.push(inst);
                }
                return;
            }
        }

        let dirty = self.clamp_bbox_to_canvas(
            transform.outer_transformed_rect(&path.bounding_box()),
            2.0,
        );
        self.run_fallback_draw(
            composition_options.composition_operation,
            dirty,
            |cpu, offset| {
                cpu.fill(
                    path,
                    fill_rule,
                    style,
                    composition_options,
                    transform.then(&offset),
                );
            },
        );
    }

    fn fill_text(
        &mut self,
        text_runs: Vec<TextRun>,
        style: FillOrStrokeStyle,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        let mut bbox: Option<Rect<f64>> = None;
        for run in &text_runs {
            bbox = Some(match bbox {
                Some(b) => b.union(&run.bounds),
                None => run.bounds,
            });
        }
        let dirty = bbox.and_then(|b| {
            self.clamp_bbox_to_canvas(transform.outer_transformed_rect(&b), 4.0)
        });
        self.run_fallback_draw(
            composition_options.composition_operation,
            dirty,
            |cpu, offset| {
                cpu.fill_text(
                    text_runs,
                    style,
                    composition_options,
                    transform.then(&offset),
                );
            },
        );
    }

    fn fill_rect(
        &mut self,
        rect: &Rect<f32>,
        style: FillOrStrokeStyle,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        if self.clips.is_empty() && let FillOrStrokeStyle::Color(color) = &style {
            let rgba = color_to_straight_rgba(*color, composition_options.alpha);
            if self.is_axis_aligned_viewport_cover(rect, transform) {
                let overwrites_all = match composition_options.composition_operation {
                    CompositionOrBlending::Composition(CompositionStyle::Copy) => true,
                    CompositionOrBlending::Composition(CompositionStyle::SourceOver) => {
                        rgba[3] >= 1.0
                    },
                    _ => false,
                };
                if overwrites_all {
                    self.line_instances.clear();
                    self.arc_instances.clear();
                    if let Some(ref mut cpu) = self.cpu_fallback {
                        cpu.clear_to_transparent_black();
                    }
                    let premul = [
                        rgba[0] * rgba[3],
                        rgba[1] * rgba[3],
                        rgba[2] * rgba[3],
                        rgba[3],
                    ];
                    self.preserve_pending = false;
                    self.pending_clear = Some(premul);
                    self.is_opaque = rgba[3] >= 1.0;
                    self.gpu_state = if rgba[3] <= 0.0 {
                        GpuSurfaceState::Cleared
                    } else {
                        GpuSurfaceState::GpuActive
                    };
                    self.dirty_since_present = true;
                    return;
                }
            }

            if composition_options.composition_operation ==
                CompositionOrBlending::Composition(CompositionStyle::SourceOver) &&
                let Some(inst) = rect_to_line_instance(rect, transform, rgba)
            {
                if rgba[3] > 0.0 {
                    self.begin_line_batch();
                    self.line_instances.push(inst);
                }
                return;
            }
        }

        let dirty = self.clamp_bbox_to_canvas(
            transform.outer_transformed_rect(&rect.cast()),
            2.0,
        );
        self.run_fallback_draw(
            composition_options.composition_operation,
            dirty,
            |cpu, offset| {
                cpu.fill_rect(
                    rect,
                    style,
                    composition_options,
                    transform.then(&offset),
                );
            },
        );
    }

    fn get_size(&self) -> Size2D<i32> {
        self.size.cast()
    }

    fn pop_clip(&mut self) {
        if self.clips.pop().is_some() && self.gpu_state == GpuSurfaceState::CpuSynced {
            if let Some(ref mut cpu) = self.cpu_fallback {
                cpu.pop_clip();
            }
        }
    }

    fn push_clip(&mut self, path: &Path, fill_rule: FillRule, transform: Transform2D<f64>) {
        self.clips.push((path.clone(), transform, fill_rule.clone()));
        if self.gpu_state == GpuSurfaceState::CpuSynced {
            if let Some(ref mut cpu) = self.cpu_fallback {
                cpu.push_clip(path, fill_rule, transform);
            }
        }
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
        if self.clips.is_empty() &&
            composition_options.composition_operation ==
                CompositionOrBlending::Composition(CompositionStyle::SourceOver) &&
            line_options.dash.is_empty() &&
            line_options.width > 0.0 &&
            line_options.width.is_finite() &&
            let FillOrStrokeStyle::Color(color) = &style &&
            let Some((scale, det_sign)) = isotropic_transform_scale(transform)
        {
            let rgba = color_to_straight_rgba(*color, composition_options.alpha);
            if rgba[3] <= 0.0 {
                return;
            }
            let hw = 0.5 * line_options.width;

            match path.simple_hint() {
                // Fast path 1: Single straight line (`Canvas Lines`, `Paths` line segments).
                Some(SimplePathHint::Line { x0, y0, x1, y1 }) => {
                    let p0 = transform.transform_point(Point2D::new(x0, y0));
                    let p1 = transform.transform_point(Point2D::new(x1, y1));
                    let dx = p1.x - p0.x;
                    let dy = p1.y - p0.y;
                    if dx * dx + dy * dy > 1e-12 {
                        let cap = line_cap_to_f32(line_options.cap_style);
                        self.begin_line_batch();
                        self.line_instances.push(LineInstance {
                            x0: p0.x as f32,
                            y0: p0.y as f32,
                            x1: p1.x as f32,
                            y1: p1.y as f32,
                            half_width: (hw * scale) as f32,
                            start_cap: cap,
                            end_cap: cap,
                            _pad: 0.0,
                            r: rgba[0],
                            g: rgba[1],
                            b: rgba[2],
                            a: rgba[3],
                        });
                        return;
                    }
                },
                // Fast path 2: Circular arc (`Canvas Arcs`).
                Some(SimplePathHint::CircularArc {
                    cx,
                    cy,
                    radius,
                    start_angle,
                    sweep,
                }) => {
                    let abs_sweep = sweep.abs();
                    let is_full = abs_sweep >= TAU - 1e-6;
                    if is_full || (abs_sweep > 1e-4 && radius > hw + 1e-3) {
                        let inst = build_arc_instance(
                            cx,
                            cy,
                            radius,
                            start_angle,
                            sweep,
                            transform,
                            scale,
                            det_sign,
                            false,
                            hw,
                            line_options.cap_style,
                            rgba,
                        );
                        self.begin_arc_batch();
                        self.arc_instances.push(inst);
                        return;
                    }
                },
                _ => {
                    // Fast path 3: Opaque smooth curved / round-joined paths (`Paths`).
                    if self.try_stroke_multisegment_path_gpu(
                        path,
                        rgba,
                        &line_options,
                        transform,
                        scale,
                    ) {
                        return;
                    }
                },
            }
        }

        let max_scale = (transform.m11.hypot(transform.m12))
            .max(transform.m21.hypot(transform.m22))
            .max(1.0);
        let stroke_pad =
            (line_options.width * max_scale * line_options.miter_limit.clamp(1.0, 10.0) + 4.0)
                .min(256.0);
        let dirty = self.clamp_bbox_to_canvas(
            transform.outer_transformed_rect(&path.bounding_box()),
            stroke_pad,
        );
        self.run_fallback_draw(
            composition_options.composition_operation,
            dirty,
            |cpu, offset| {
                cpu.stroke(
                    path,
                    style,
                    line_options,
                    composition_options,
                    transform.then(&offset),
                );
            },
        );
    }

    fn stroke_text(
        &mut self,
        text_runs: Vec<TextRun>,
        style: FillOrStrokeStyle,
        line_options: LineOptions,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        let mut bbox: Option<Rect<f64>> = None;
        for run in &text_runs {
            bbox = Some(match bbox {
                Some(b) => b.union(&run.bounds),
                None => run.bounds,
            });
        }
        let dirty = bbox.and_then(|b| {
            self.clamp_bbox_to_canvas(
                transform.outer_transformed_rect(&b),
                line_options.width.max(4.0) + 4.0,
            )
        });
        self.run_fallback_draw(
            composition_options.composition_operation,
            dirty,
            |cpu, offset| {
                cpu.stroke_text(
                    text_runs,
                    style,
                    line_options,
                    composition_options,
                    transform.then(&offset),
                );
            },
        );
    }

    fn stroke_rect(
        &mut self,
        rect: &Rect<f32>,
        style: FillOrStrokeStyle,
        line_options: LineOptions,
        composition_options: CompositionOptions,
        transform: Transform2D<f64>,
    ) {
        let max_scale = (transform.m11.hypot(transform.m12))
            .max(transform.m21.hypot(transform.m22))
            .max(1.0);
        let dirty = self.clamp_bbox_to_canvas(
            transform.outer_transformed_rect(&rect.cast()),
            line_options.width * max_scale + 4.0,
        );
        self.run_fallback_draw(
            composition_options.composition_operation,
            dirty,
            |cpu, offset| {
                cpu.stroke_rect(
                    rect,
                    style,
                    line_options,
                    composition_options,
                    transform.then(&offset),
                );
            },
        );
    }

    fn image_descriptor_and_serializable_data(
        &mut self,
    ) -> (ImageDescriptor, SerializableImageData) {
        if !self.has_swapped_once || self.dirty_since_present {
            let was_cleared = self.is_cleared();
            self.flush_gpu_batches();

            {
                let mut ctx = self.gl_ctx.borrow_mut();
                if !was_cleared {
                    if let Some(fbo) = ctx.ensure_attached(self.swap_chain_id) {
                        ctx.copy_fbo_to_texture(
                            fbo,
                            self.size,
                            &mut self.preserve_tex,
                            &mut self.preserve_tex_size,
                        );
                        self.preserve_pending = self.preserve_tex.is_some();
                    }
                } else {
                    self.preserve_pending = false;
                }
                ctx.swap_buffers(self.swap_chain_id);
            }

            if was_cleared {
                // Swap with PreserveBuffer::No left a recycled back buffer; clear lazily before next draw.
                self.pending_clear = Some([0.0, 0.0, 0.0, 0.0]);
            }
            self.has_swapped_once = true;
            self.dirty_since_present = false;
        }

        let mut flags = ImageDescriptorFlags::empty();
        if self.is_opaque {
            flags.insert(ImageDescriptorFlags::IS_OPAQUE);
        }
        let image_desc = ImageDescriptor {
            format: ImageFormat::RGBA8,
            size: self.size.cast().cast_unit(),
            stride: None,
            offset: 0,
            flags,
        };
        let image_buffer_kind = self.gl_ctx.borrow().image_buffer_kind;
        let data = SerializableImageData::External(ExternalImageData {
            id: self.external_image_id,
            channel_index: 0,
            image_type: ExternalImageType::TextureHandle(image_buffer_kind),
            normalized_uvs: false,
        });
        (image_desc, data)
    }

    fn snapshot(&mut self) -> Snapshot {
        self.snapshot_rect(None)
    }

    fn snapshot_rect(&mut self, rect: Option<Rect<u32>>) -> Snapshot {
        let canvas_rect = Rect::from_size(self.size);
        let read_rect = match rect {
            Some(r) => match canvas_rect.intersection(&r) {
                Some(clipped) if !clipped.is_empty() => clipped,
                _ => return Snapshot::empty(),
            },
            None => canvas_rect,
        };
        if self.is_cleared() {
            return Snapshot::cleared(read_rect.size);
        }
        if self.gpu_state == GpuSurfaceState::CpuSynced {
            if let Some(ref mut cpu) = self.cpu_fallback {
                return cpu.snapshot_rect(Some(read_rect));
            }
        }
        self.flush_gpu_batches();
        let mut ctx = self.gl_ctx.borrow_mut();
        let Some(fbo) = ctx.ensure_attached(self.swap_chain_id) else {
            return Snapshot::cleared(read_rect.size);
        };
        let data = ctx.read_fbo_rect(fbo, read_rect);
        let alpha_mode = if self.is_opaque {
            SnapshotAlphaMode::Opaque
        } else {
            SnapshotAlphaMode::Transparent {
                premultiplied: true,
            }
        };
        Snapshot::from_vec(read_rect.size, SnapshotPixelFormat::RGBA, alpha_mode, data)
    }

    fn surface(&mut self) -> Self::SourceSurface {
        snapshot_as_pixmap_cached(self.snapshot())
    }

    fn create_source_surface_from_data(&self, data: Snapshot) -> Option<Self::SourceSurface> {
        Some(snapshot_as_pixmap_cached(data))
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    use euclid::default::{Point2D, Rect, Size2D, Transform2D};
    use servo_canvas_traits::canvas::LineCapStyle;

    use super::{
        GPU_DEMOTE_READBACK_THRESHOLD, build_arc_instance, is_software_gl_renderer,
        isotropic_transform_scale, rect_to_line_instance, should_use_gpu_for_canvas,
    };

    #[test]
    fn software_gl_renderer_detection_covers_known_rasterizers() {
        assert!(is_software_gl_renderer("llvmpipe (LLVM 17.0.6, 256 bits)"));
        assert!(is_software_gl_renderer("Mesa Offscreen softpipe"));
        assert!(is_software_gl_renderer("swrast"));
        assert!(is_software_gl_renderer("Google SwiftShader"));
        assert!(is_software_gl_renderer("Microsoft Basic Render Driver"));
        assert!(is_software_gl_renderer("Apple Software Renderer"));
        assert!(is_software_gl_renderer("ANGLE (Microsoft, D3D11 WARP)"));

        assert!(!is_software_gl_renderer("Apple M3 Max"));
        assert!(!is_software_gl_renderer("NVIDIA GeForce RTX 4090/PCIe/SSE2"));
        assert!(!is_software_gl_renderer("AMD Radeon RX 7900 XTX"));
        assert!(!is_software_gl_renderer("Mesa Intel(R) Iris(R) Xe Graphics"));
        assert!(!is_software_gl_renderer("WarpDrive Hardware GPU"));
    }

    #[test]
    fn hybrid_policy_gates_small_and_readback_heavy_canvases() {
        // MotionMark Images 50x50 stays on CPU.
        assert!(!should_use_gpu_for_canvas(Size2D::new(50, 50), false, 0, 8192));
        // 128x128 boundary stays on CPU.
        assert!(!should_use_gpu_for_canvas(Size2D::new(128, 128), false, 0, 8192));
        // MotionMark 900x600 uses GPU.
        assert!(should_use_gpu_for_canvas(Size2D::new(900, 600), false, 0, 8192));
        // Default 300x150 uses GPU.
        assert!(should_use_gpu_for_canvas(Size2D::new(300, 150), false, 0, 8192));
        // willReadFrequently stays on CPU.
        assert!(!should_use_gpu_for_canvas(Size2D::new(900, 600), true, 0, 8192));
        // Demote after threshold readbacks.
        assert!(should_use_gpu_for_canvas(
            Size2D::new(900, 600),
            false,
            GPU_DEMOTE_READBACK_THRESHOLD - 1,
            8192
        ));
        assert!(!should_use_gpu_for_canvas(
            Size2D::new(900, 600),
            false,
            GPU_DEMOTE_READBACK_THRESHOLD,
            8192
        ));
        // Oversized or zero-sized stays on CPU.
        assert!(!should_use_gpu_for_canvas(Size2D::new(0, 600), false, 0, 8192));
        assert!(!should_use_gpu_for_canvas(Size2D::new(16384, 600), false, 0, 8192));
    }

    #[test]
    fn transform_classification_and_arc_instance_math() {
        let rot_scale = Transform2D::rotation(euclid::Angle::radians(FRAC_PI_2))
            .then_scale(2.0, 2.0)
            .then_translate(euclid::vec2(10.0, 20.0));
        let (scale, det_sign) = isotropic_transform_scale(rot_scale).unwrap();
        assert!((scale - 2.0).abs() < 1e-6);
        assert_eq!(det_sign, 1.0);

        // Non-uniform scale is rejected by isotropic_transform_scale, accepted by rect_to_line_instance.
        let non_uniform = Transform2D::scale(2.0, 3.0);
        assert!(isotropic_transform_scale(non_uniform).is_none());
        let rect_inst = rect_to_line_instance(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(10.0, 4.0)),
            non_uniform,
            [1.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        assert!((rect_inst.x0 - 0.0).abs() < 1e-5);
        assert!((rect_inst.x1 - 20.0).abs() < 1e-5);
        assert!((rect_inst.half_width - 6.0).abs() < 1e-5);

        // Reflected quarter arc (0..PI/2 under scale(-1, 1)): midpoint (cos(PI/4), sin(PI/4))
        // maps to (-cos(PI/4), +sin(PI/4)).
        let reflect = Transform2D::scale(-1.0, 1.0);
        let (r_scale, r_det) = isotropic_transform_scale(reflect).unwrap();
        assert!((r_scale - 1.0).abs() < 1e-6);
        assert_eq!(r_det, -1.0);
        let arc = build_arc_instance(
            0.0,
            0.0,
            10.0,
            0.0,
            FRAC_PI_2,
            reflect,
            r_scale,
            r_det,
            false,
            2.0,
            LineCapStyle::Round,
            [1.0, 1.0, 1.0, 1.0],
        );
        let sq2 = std::f32::consts::FRAC_1_SQRT_2;
        assert!((arc.mid_cos - (-sq2)).abs() < 1e-5);
        assert!((arc.mid_sin - sq2).abs() < 1e-5);
        assert!((arc.sc_cos - (PI / 4.0).cos() as f32).abs() < 1e-5);
        assert!((arc.sc_sin - (PI / 4.0).sin() as f32).abs() < 1e-5);
        assert_eq!(arc.is_full, 0.0);

        let full = build_arc_instance(
            5.0,
            6.0,
            10.0,
            0.0,
            TAU,
            Transform2D::identity(),
            1.0,
            1.0,
            true,
            0.0,
            LineCapStyle::Butt,
            [0.0, 1.0, 0.0, 1.0],
        );
        assert_eq!(full.is_full, 1.0);
        assert_eq!(full.is_fill, 1.0);
    }

    #[test]
    fn surfman_gl_matches_vello_cpu_for_canvas_lines_arcs_preserve_and_resize() {
        use std::cell::RefCell;
        use std::rc::Rc;

        use glow::HasContext as _;
        use paint_api::{PainterSurfmanDetails, WebRenderExternalImageIdManager};
        use pixels::{SnapshotAlphaMode, SnapshotPixelFormat};
        use servo_canvas_traits::canvas::{
            Canvas2DBusyMap, CanvasGradientStop, CompositionOptions, FillOrStrokeStyle, FillRule,
            LineJoinStyle, LineOptions, LinearGradientStyle, Path,
        };
        use style::color::AbsoluteColor;
        use surfman::Connection;
        use surfman::chains::{SwapChainAPI, SwapChains, SwapChainsAPI};

        use crate::backend::GenericDrawTarget;
        use crate::vello_cpu_backend::VelloCPUDrawTarget;

        use super::{PainterGLContext, SurfmanGLDrawTarget};

        let Ok(connection) = Connection::new() else {
            return;
        };
        let Ok(adapter) = connection
            .create_software_adapter()
            .or_else(|_| connection.create_adapter())
        else {
            return;
        };
        let swap_chains = SwapChains::new();
        let busy_map = Canvas2DBusyMap::default();
        let id_manager = WebRenderExternalImageIdManager::default();
        let Ok(Some(gl_ctx)) = PainterGLContext::try_new(
            PainterSurfmanDetails {
                connection,
                adapter,
            },
            swap_chains.clone(),
            busy_map,
            id_manager,
            true,
        ) else {
            return;
        };
        let gl_ctx = Rc::new(RefCell::new(gl_ctx));

        let read_premul_rgba = |snap: pixels::Snapshot| -> Vec<u8> {
            let mut s = snap;
            s.transform(
                SnapshotAlphaMode::Transparent {
                    premultiplied: true,
                },
                SnapshotPixelFormat::RGBA,
            );
            s.into()
        };
        let px_at = |buf: &[u8], w: u32, x: u32, y: u32| -> [u8; 4] {
            let i = ((y * w + x) * 4) as usize;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        let assert_pixel_close = |label: &str, actual: [u8; 4], expected: [u8; 4], tol: u8| {
            for c in 0..4 {
                assert!(
                    actual[c].abs_diff(expected[c]) <= tol,
                    "{label}: channel {c} actual={actual:?} expected={expected:?} (tol={tol})"
                );
            }
        };

        // 1. Resize sequence mimicking MotionMark `Stage.initialize` (300x150 -> 400x150 -> 400x300)
        //    and verifying zero stale wrong-size surfaces remain in `SwapChain`.
        let mut gl = SurfmanGLDrawTarget::try_new(Size2D::new(300, 150), Rc::clone(&gl_ctx))
            .expect("create initial GL target");
        let _ = gl.image_descriptor_and_serializable_data();
        gl.resize_and_clear(Size2D::new(400, 150));
        let _ = gl.image_descriptor_and_serializable_data();
        gl.resize_and_clear(Size2D::new(400, 300));
        let _ = gl.image_descriptor_and_serializable_data();
        {
            let sc = swap_chains.get(gl.swap_chain_id).expect("swap chain");
            assert_eq!(sc.size(), Size2D::new(400, 300));
            let mut popped = Vec::new();
            while let Some(surf) = sc.take_surface() {
                let info = gl_ctx.borrow().device.surface_info(&surf);
                assert_eq!(
                    info.size,
                    Size2D::new(400, 300),
                    "leaked wrong-size surface in SwapChain after resize: {:?}",
                    info.size
                );
                popped.push(surf);
            }
            assert!(
                popped.len() >= 2,
                "expected triple-buffered swap chain to hold >=2 available surfaces, got {}",
                popped.len()
            );
            for surf in popped {
                sc.recycle_surface(surf);
            }
        }

        let size = Size2D::new(400u32, 300u32);
        let mut cpu = VelloCPUDrawTarget::new(size);
        let identity = Transform2D::identity();
        let src_over = CompositionOptions {
            alpha: 1.0,
            composition_operation: super::CompositionOrBlending::Composition(
                super::CompositionStyle::SourceOver,
            ),
        };
        let mk_line_opts = |width: f64, cap_style: LineCapStyle| LineOptions {
            width,
            cap_style,
            join_style: LineJoinStyle::Miter,
            miter_limit: 10.0,
            dash: Vec::new(),
            dash_offset: 0.0,
        };

        // 2. MotionMark `Canvas Lines`: 4 stroked+filled+LinearGradient circles + radial Square-cap lines.
        let full_rect = Rect::new(Point2D::zero(), Size2D::new(400.0f32, 300.0f32));
        gl.clear_rect(&full_rect, identity);
        cpu.clear_rect(&full_rect, identity);

        let stroke_colors = [
            AbsoluteColor::srgb_legacy(0xe0, 0x10, 0x40, 1.0),
            AbsoluteColor::srgb_legacy(0x10, 0xc0, 0x30, 1.0),
            AbsoluteColor::srgb_legacy(0x74, 0x4c, 0xba, 1.0),
            AbsoluteColor::srgb_legacy(0xe0, 0x50, 0x10, 1.0),
        ];
        let fill_colors = [
            AbsoluteColor::srgb_legacy(0x70, 0x05, 0x1d, 1.0),
            AbsoluteColor::srgb_legacy(0x01, 0x61, 0x12, 1.0),
            AbsoluteColor::srgb_legacy(0x2f, 0x0c, 0x6e, 1.0),
            AbsoluteColor::srgb_legacy(0x70, 0x27, 0x01, 1.0),
        ];
        let circle_x = [70.0, 155.0, 245.0, 330.0];
        let circle_y = [210.0, 90.0, 210.0, 90.0];
        let radius = 42.0;
        let grad = FillOrStrokeStyle::LinearGradient(LinearGradientStyle::new(
            40.0,
            20.0,
            360.0,
            280.0,
            vec![
                CanvasGradientStop {
                    offset: 0.0,
                    color: AbsoluteColor::srgb_legacy(48, 48, 96, 0.4),
                },
                CanvasGradientStop {
                    offset: 1.0,
                    color: AbsoluteColor::srgb_legacy(96, 96, 48, 0.4),
                },
            ],
        ));
        for i in 0..4 {
            let mut path = Path::new();
            path.arc(circle_x[i], circle_y[i], radius, 0.0, TAU, false)
                .unwrap();
            for dt_is_gl in [true, false] {
                if dt_is_gl {
                    gl.stroke(
                        &path,
                        FillOrStrokeStyle::Color(stroke_colors[i]),
                        mk_line_opts(15.0, LineCapStyle::Square),
                        src_over,
                        identity,
                    );
                    gl.fill(
                        &path,
                        FillRule::Nonzero,
                        FillOrStrokeStyle::Color(fill_colors[i]),
                        src_over,
                        identity,
                    );
                    gl.fill(&path, FillRule::Nonzero, grad.clone(), src_over, identity);
                } else {
                    cpu.stroke(
                        &path,
                        FillOrStrokeStyle::Color(stroke_colors[i]),
                        mk_line_opts(15.0, LineCapStyle::Square),
                        src_over,
                        identity,
                    );
                    cpu.fill(
                        &path,
                        FillRule::Nonzero,
                        FillOrStrokeStyle::Color(fill_colors[i]),
                        src_over,
                        identity,
                    );
                    cpu.fill(&path, FillRule::Nonzero, grad.clone(), src_over, identity);
                }
            }
        }
        for i in 0..48 {
            let c = i % 4;
            let theta = (i as f64) * 0.53;
            let dir = if (i / 4) % 2 == 0 { 1.0 } else { -1.0 };
            let len = 16.0 + ((i * 7) % 20) as f64;
            let sx = circle_x[c] + radius * theta.cos();
            let sy = circle_y[c] + radius * theta.sin();
            let ex = sx + dir * len * theta.cos();
            let ey = sy + dir * len * theta.sin();
            let mut seg = Path::new();
            seg.move_to(sx, sy);
            seg.line_to(ex, ey);
            let width = 3.0 + (i % 7) as f64;
            gl.stroke(
                &seg,
                FillOrStrokeStyle::Color(stroke_colors[c]),
                mk_line_opts(width, LineCapStyle::Square),
                src_over,
                identity,
            );
            cpu.stroke(
                &seg,
                FillOrStrokeStyle::Color(stroke_colors[c]),
                mk_line_opts(width, LineCapStyle::Square),
                src_over,
                identity,
            );
        }

        let gl_lines_px = read_premul_rgba(gl.snapshot());
        let cpu_lines_px = read_premul_rgba(cpu.snapshot());
        // Verify each circle center (proves solid fill + LinearGradient small_overlay_scratch offset).
        for i in 0..4 {
            let cx = circle_x[i] as u32;
            let cy = circle_y[i] as u32;
            assert_pixel_close(
                &format!("Canvas Lines circle {i} center"),
                px_at(&gl_lines_px, size.width, cx, cy),
                px_at(&cpu_lines_px, size.width, cx, cy),
                4,
            );
        }
        let mut major_diff_pixels = 0usize;
        for (a, b) in gl_lines_px.chunks_exact(4).zip(cpu_lines_px.chunks_exact(4)) {
            let max_d = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap();
            if max_d > 32 {
                major_diff_pixels += 1;
            }
        }
        assert!(
            major_diff_pixels < (size.width * size.height) as usize / 50,
            "Canvas Lines GL vs CPU diverged on {major_diff_pixels} pixels (>2%)"
        );

        // 3. MotionMark `Canvas Arcs`: >180deg Butt-cap arc near 360deg (no opposite-side slit)
        //    + CW/CCW `lineTo+arc+lineTo` PieWedge directly on GPU.
        gl.clear_rect(&full_rect, identity);
        cpu.clear_rect(&full_rect, identity);

        let mut near_full = Path::new();
        near_full.arc(100.0, 150.0, 60.0, 0.0, 6.27, false).unwrap();
        let red = AbsoluteColor::srgb_legacy(224, 16, 64, 1.0);
        gl.stroke(
            &near_full,
            FillOrStrokeStyle::Color(red),
            mk_line_opts(16.0, LineCapStyle::Butt),
            src_over,
            identity,
        );
        cpu.stroke(
            &near_full,
            FillOrStrokeStyle::Color(red),
            mk_line_opts(16.0, LineCapStyle::Butt),
            src_over,
            identity,
        );

        let green = AbsoluteColor::srgb_legacy(16, 192, 48, 1.0);
        let mut wedge = Path::new();
        wedge.line_to(270.0, 150.0);
        wedge.arc(270.0, 150.0, 65.0, 0.3, 4.4, false).unwrap();
        wedge.line_to(270.0, 150.0);
        gl.fill(&wedge, FillRule::Nonzero, FillOrStrokeStyle::Color(green), src_over, identity);
        cpu.fill(&wedge, FillRule::Nonzero, FillOrStrokeStyle::Color(green), src_over, identity);

        let orange = AbsoluteColor::srgb_legacy(224, 80, 16, 1.0);
        let mut ccw_wedge = Path::new();
        ccw_wedge.line_to(350.0, 70.0);
        ccw_wedge.arc(350.0, 70.0, 45.0, 1.8, 0.2, true).unwrap();
        ccw_wedge.line_to(350.0, 70.0);
        gl.fill(&ccw_wedge, FillRule::Nonzero, FillOrStrokeStyle::Color(orange), src_over, identity);
        cpu.fill(&ccw_wedge, FillRule::Nonzero, FillOrStrokeStyle::Color(orange), src_over, identity);
        // Verify both CW and CCW pie wedges stayed on GPU batch without flushing to CPU.
        assert_eq!(gl.gpu_state, super::GpuSurfaceState::GpuActive);

        let gl_arcs_px = read_premul_rgba(gl.snapshot());
        let cpu_arcs_px = read_premul_rgba(cpu.snapshot());
        // Opposite side of the 359.2deg arc `(cx - R, cy) = (40, 150)` must be solid red (no slit!).
        assert_pixel_close(
            "359.2deg Butt-cap opposite side (no slit)",
            px_at(&gl_arcs_px, size.width, 40, 150),
            px_at(&cpu_arcs_px, size.width, 40, 150),
            2,
        );
        // Interior of the >180deg CW pie wedge `(270, 185)` must be solid green.
        assert_pixel_close(
            "CW PieWedge interior",
            px_at(&gl_arcs_px, size.width, 270, 185),
            px_at(&cpu_arcs_px, size.width, 270, 185),
            2,
        );
        // Interior of the CCW pie wedge `(365, 92)` (angle ~1.0 rad) must be solid orange.
        assert_pixel_close(
            "CCW PieWedge interior",
            px_at(&gl_arcs_px, size.width, 365, 92),
            px_at(&cpu_arcs_px, size.width, 365, 92),
            2,
        );
        let mut arc_diff_pixels = 0usize;
        for (a, b) in gl_arcs_px.chunks_exact(4).zip(cpu_arcs_px.chunks_exact(4)) {
            let max_d = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap();
            if max_d > 32 {
                arc_diff_pixels += 1;
            }
        }
        assert!(
            arc_diff_pixels < (size.width * size.height) as usize / 100,
            "Canvas Arcs GL vs CPU diverged on {arc_diff_pixels} pixels (>1%)"
        );
        println!(
            "Mesa GL vs VelloCPU verified: Canvas Lines major_diff={major_diff_pixels}/{} px, Canvas Arcs major_diff={arc_diff_pixels}/{} px",
            size.width * size.height,
            size.width * size.height
        );

        // 4. Cross-frame preservation via `preserve_tex` + `PreserveBuffer::No` swap,
        //    and discarding preservation on full `clearRect`.
        gl.clear_rect(&full_rect, identity);
        gl.fill_rect(
            &Rect::new(Point2D::new(20.0, 20.0), Size2D::new(40.0, 40.0)),
            FillOrStrokeStyle::Color(red),
            src_over,
            identity,
        );
        let _ = gl.image_descriptor_and_serializable_data();
        // Frame 2: incremental draw WITHOUT clearRect must keep Frame 1's red square.
        gl.fill_rect(
            &Rect::new(Point2D::new(100.0, 20.0), Size2D::new(40.0, 40.0)),
            FillOrStrokeStyle::Color(green),
            src_over,
            identity,
        );
        let preserved_px = read_premul_rgba(gl.snapshot());
        assert_pixel_close("Frame 1 red preserved", px_at(&preserved_px, size.width, 40, 40), [224, 16, 64, 255], 2);
        assert_pixel_close("Frame 2 green drawn", px_at(&preserved_px, size.width, 120, 40), [16, 192, 48, 255], 2);

        // Frame 3: full clearRect discards preserve_pending and clears prior squares.
        let _ = gl.image_descriptor_and_serializable_data();
        gl.clear_rect(&full_rect, identity);
        let blue = AbsoluteColor::srgb_legacy(20, 80, 240, 1.0);
        gl.fill_rect(
            &Rect::new(Point2D::new(200.0, 20.0), Size2D::new(40.0, 40.0)),
            FillOrStrokeStyle::Color(blue),
            src_over,
            identity,
        );
        let cleared_px = read_premul_rgba(gl.snapshot());
        assert_pixel_close("Frame 3 red cleared", px_at(&cleared_px, size.width, 40, 40), [0, 0, 0, 0], 0);
        assert_pixel_close("Frame 3 blue drawn", px_at(&cleared_px, size.width, 220, 40), [20, 80, 240, 255], 2);

        // 5. MotionMark `Paths` parity: collinear reversing cubic `p0 == p3`, collinear reversing
        //    quadratic, and multi-segment stationary-inflection `[a, b, a, b]` cubic (formerly
        //    dropped by GPU `kurbo::flatten` or wiped by `kurbo::stroke::do_linear` NaN).
        gl.clear_rect(&full_rect, identity);
        cpu.clear_rect(&full_rect, identity);
        let make_paths_opts = || LineOptions {
            width: 12.0,
            cap_style: LineCapStyle::Butt,
            join_style: LineJoinStyle::Bevel,
            miter_limit: 10.0,
            dash: Vec::new(),
            dash_offset: 0.0,
        };
        let black = AbsoluteColor::srgb_legacy(16, 16, 16, 1.0);

        // 5a. Collinear reversing cubic (`p0 == p3`): goes left from 260 to ~180 and back to 260.
        let mut rev_cubic = Path::new();
        rev_cubic.move_to(260.0, 70.0);
        rev_cubic.bezier_curve_to(110.0, 70.0, 185.0, 70.0, 260.0, 70.0);
        gl.stroke(&rev_cubic, FillOrStrokeStyle::Color(black), make_paths_opts(), src_over, identity);
        cpu.stroke(&rev_cubic, FillOrStrokeStyle::Color(black), make_paths_opts(), src_over, identity);

        // 5b. Collinear reversing quadratic: goes left past `p2 = 185` to ~160 before returning.
        let mut rev_quad = Path::new();
        rev_quad.move_to(260.0, 140.0);
        rev_quad.quadratic_curve_to(110.0, 140.0, 185.0, 140.0);
        gl.stroke(&rev_quad, FillOrStrokeStyle::Color(blue), make_paths_opts(), src_over, identity);
        cpu.stroke(&rev_quad, FillOrStrokeStyle::Color(blue), make_paths_opts(), src_over, identity);

        // 5c. Multi-segment path containing the exact MotionMark `[a, b, a, b]` double-root cubic
        //     (`stroke #6498`: non-integer grid coords) followed by additional segments.
        let mut inflect_path = Path::new();
        inflect_path.move_to(83.33333333333333, 220.7317073170732);
        inflect_path.bezier_curve_to(
            38.888888888888886,
            220.7317073170732,
            83.33333333333333,
            220.7317073170732,
            38.888888888888886,
            220.7317073170732,
        );
        inflect_path.line_to(180.0, 220.7317073170732);
        inflect_path.line_to(180.0, 270.0);
        gl.stroke(&inflect_path, FillOrStrokeStyle::Color(red), make_paths_opts(), src_over, identity);
        cpu.stroke(&inflect_path, FillOrStrokeStyle::Color(red), make_paths_opts(), src_over, identity);

        let gl_paths_px = read_premul_rgba(gl.snapshot());
        let cpu_paths_px = read_premul_rgba(cpu.snapshot());
        // Midpoint of reversing cubic (`x=210, y=70`) must be solid black on BOTH GPU and CPU.
        assert_pixel_close(
            "Paths reversing cubic p0==p3",
            px_at(&gl_paths_px, size.width, 210, 70),
            [16, 16, 16, 255],
            2,
        );
        assert_pixel_close(
            "Paths reversing cubic GL == CPU",
            px_at(&gl_paths_px, size.width, 210, 70),
            px_at(&cpu_paths_px, size.width, 210, 70),
            2,
        );
        // Turnaround excursion beyond `p2 = 185` on reversing quad (`x=170, y=140`) must be blue.
        assert_pixel_close(
            "Paths reversing quad excursion",
            px_at(&gl_paths_px, size.width, 170, 140),
            [20, 80, 240, 255],
            2,
        );
        assert_pixel_close(
            "Paths reversing quad GL == CPU",
            px_at(&gl_paths_px, size.width, 170, 140),
            px_at(&cpu_paths_px, size.width, 170, 140),
            2,
        );
        // Both the `[a, b, a, b]` cubic segment (`x=60, y=221`) and trailing vertical segment
        // (`x=180, y=250`) must render red on BOTH GPU and CPU (zero NaN path wipe).
        assert_pixel_close(
            "Paths [a,b,a,b] cubic segment",
            px_at(&gl_paths_px, size.width, 60, 221),
            [224, 16, 64, 255],
            2,
        );
        assert_pixel_close(
            "Paths [a,b,a,b] trailing segment",
            px_at(&gl_paths_px, size.width, 180, 250),
            [224, 16, 64, 255],
            2,
        );
        let mut paths_diff_pixels = 0usize;
        for (a, b) in gl_paths_px.chunks_exact(4).zip(cpu_paths_px.chunks_exact(4)) {
            let max_d = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap();
            if max_d > 16 {
                paths_diff_pixels += 1;
            }
        }
        assert_eq!(
            paths_diff_pixels, 0,
            "Paths degenerate Bezier GL vs CPU diverged on {paths_diff_pixels} pixels"
        );

        // 6. MotionMark `Canvas Arcs` load -> unload -> reload -> unload cycle:
        //    `C=50 -> 5 -> 0 -> 20 -> 0` across real SwapChain presents must leave 0 residual
        //    ink pixels whenever unloaded to 0.
        let draw_arcs_frame = |target: &mut SurfmanGLDrawTarget, count: usize| {
            target.clear_rect(&full_rect, identity);
            for i in 0..count {
                let cx = 40.0 + ((i * 53) % 320) as f64;
                let cy = 40.0 + ((i * 37) % 220) as f64;
                let r = 20.0 + (i % 5) as f64 * 8.0;
                let start = (i as f64) * 0.31;
                let end = start + 1.2 + (i % 3) as f64 * 0.7;
                let color = match i % 3 {
                    0 => red,
                    1 => green,
                    _ => blue,
                };
                let mut p = Path::new();
                if i % 4 == 0 {
                    p.line_to(cx, cy);
                    p.arc(cx, cy, r, start, end, i % 2 == 0).unwrap();
                    p.line_to(cx, cy);
                    target.fill(&p, FillRule::Nonzero, FillOrStrokeStyle::Color(color), src_over, identity);
                } else {
                    p.arc(cx, cy, r, start, end, i % 2 == 1).unwrap();
                    target.stroke(
                        &p,
                        FillOrStrokeStyle::Color(color),
                        LineOptions {
                            width: 4.0 + (i % 6) as f64 * 2.0,
                            cap_style: LineCapStyle::Butt,
                            join_style: LineJoinStyle::Miter,
                            miter_limit: 10.0,
                            dash: Vec::new(),
                            dash_offset: 0.0,
                        },
                        src_over,
                        identity,
                    );
                }
            }
            let _ = target.image_descriptor_and_serializable_data();
        };
        let count_nonzero_alpha = |buf: &[u8]| -> usize {
            buf.chunks_exact(4).filter(|px| px[3] > 0).count()
        };

        draw_arcs_frame(&mut gl, 50);
        let ink_50 = count_nonzero_alpha(&read_premul_rgba(gl.snapshot()));
        assert!(ink_50 > 5_000, "expected substantial ink at C=50, got {ink_50}");

        draw_arcs_frame(&mut gl, 5);
        let ink_5 = count_nonzero_alpha(&read_premul_rgba(gl.snapshot()));
        assert!(
            ink_5 > 0 && ink_5 < ink_50 / 2,
            "expected unload from C=50 ({ink_50}) to C=5 ({ink_5}) to drop ink sharply"
        );

        draw_arcs_frame(&mut gl, 0);
        let ink_0a = count_nonzero_alpha(&read_premul_rgba(gl.snapshot()));
        assert_eq!(ink_0a, 0, "expected 0 residual pixels after unloading Canvas Arcs to C=0");

        draw_arcs_frame(&mut gl, 20);
        let ink_20 = count_nonzero_alpha(&read_premul_rgba(gl.snapshot()));
        assert!(ink_20 > 2_000, "expected reloaded ink at C=20, got {ink_20}");

        draw_arcs_frame(&mut gl, 0);
        let ink_0b = count_nonzero_alpha(&read_premul_rgba(gl.snapshot()));
        assert_eq!(ink_0b, 0, "expected 0 residual pixels after second unload to C=0");

        // Also force a real GPU FBO clear + glReadPixels after C=20 -> C=0 by painting a single
        // 1x1 corner marker after clear_rect (bypassing `snapshot()`'s `is_cleared()` shortcut).
        draw_arcs_frame(&mut gl, 20);
        gl.clear_rect(&full_rect, identity);
        gl.fill_rect(
            &Rect::new(Point2D::new(0.0, 0.0), Size2D::new(1.0, 1.0)),
            FillOrStrokeStyle::Color(red),
            src_over,
            identity,
        );
        let fbo_after_clear_ink = count_nonzero_alpha(&read_premul_rgba(gl.snapshot()));
        assert_eq!(
            fbo_after_clear_ink, 1,
            "expected only the 1x1 marker pixel after clearing C=20 arcs on recycled FBO, got {fbo_after_clear_ink}"
        );

        let gl_err = unsafe { gl_ctx.borrow().gl.get_error() };
        assert_eq!(gl_err, glow::NO_ERROR, "unexpected GL error: {gl_err:#x}");
    }
}
