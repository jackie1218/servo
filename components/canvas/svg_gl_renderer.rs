/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Hardware-accelerated instanced OpenGL / OpenGL ES 3.0 renderer for eligible
//! inline `<svg>` scenes ([`GpuSvgScene`]).
//!
//! Shares the existing `CanvasPaintThread` [`PainterGLContext`], `Surfman`
//! `SwapChain`s, and WebRender `Canvas2DExternalImages` zero-copy pipeline:
//! - Unique vector shape silhouettes `(shape_id, fill_rule)` are rasterized ONCE
//!   into a `256×256×64` `GL_R8` `GL_TEXTURE_2D_ARRAY` with a 2px transparent
//!   gutter and hardware mipmaps (`GL_LINEAR_MIPMAP_LINEAR`).
//! - Each animation frame uploads a compact streaming instance VBO (`96 B`/item)
//!   and renders all items in **one single `glDrawArraysInstanced` call** with
//!   exact affine linear gradients and premultiplied alpha blending.
//! - Zero full-screen CPU rasterization and zero CPU-to-GPU pixel uploads.

use std::cell::RefCell;
use std::rc::Rc;

use euclid::default::Size2D;
use glow::HasContext;
use log::warn;
use paint_api::SerializableImageData;
use resvg::tiny_skia::{FillRule as TinyFillRule, Mask, Path, PathBuilder, Transform};
use rustc_hash::FxHashMap;
use servo_canvas_traits::canvas::{CanvasId, GpuSvgScene, GpuSvgShape};
use webrender_api::{
    ExternalImageData, ExternalImageId, ExternalImageType, ImageDescriptor, ImageDescriptorFlags,
    ImageFormat,
};

use crate::gl_backend::{PainterGLContext, compile_program};

/// Dimensions of each cached shape alpha mask layer in `GL_TEXTURE_2D_ARRAY`.
pub(crate) const SVG_MASK_SIZE: u32 = 256;
/// Transparent inset border (in mask texels) on each side so rotated/bilinear
/// sampling never clips corners or bleeds across edges.
const SVG_MASK_PAD: f32 = 2.0;
/// Maximum simultaneously cached `(shape_id, fill_rule)` mask layers (`~5.3 MB` VRAM w/ mips).
pub(crate) const SVG_MAX_MASK_LAYERS: u32 = 64;

/// Returns `true` when `ASTRALIS_FORCE_GPU_SVG` is explicitly enabled (`1`/`true`)
/// so tests on Mesa `llvmpipe` / software GL can exercise the GPU SVG pipeline directly.
pub(crate) fn force_gpu_svg() -> bool {
    std::env::var("ASTRALIS_FORCE_GPU_SVG")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

const SVG_VS_BODY: &str = r#"
in vec2 a_corner;
in vec4 a_bounds;
in vec4 a_mat0;
in vec4 a_mat1;
in vec4 a_grad;
in vec4 a_c0;
in vec4 a_c1;

uniform vec2 u_viewport;

out vec2 v_uv;
out float v_grad_t;
flat out vec4 v_c0;
flat out vec4 v_c1;
flat out vec3 v_params;

void main() {
    vec2 uv = a_corner * 0.5 + 0.5;
    vec2 local_pos = mix(a_bounds.xy, a_bounds.zw, uv);
    vec2 dev_pos = vec2(
        a_mat0.x * local_pos.x + a_mat0.z * local_pos.y + a_mat1.x,
        a_mat0.y * local_pos.x + a_mat0.w * local_pos.y + a_mat1.y
    );
    vec2 ndc = vec2(
        (dev_pos.x / u_viewport.x) * 2.0 - 1.0,
        (dev_pos.y / u_viewport.y) * 2.0 - 1.0
    );
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = uv;
    v_grad_t = local_pos.x * a_grad.x + local_pos.y * a_grad.y + a_grad.z;
    v_c0 = a_c0;
    v_c1 = a_c1;
    v_params = vec3(a_mat1.z, a_mat1.w, a_grad.w);
}
"#;

const SVG_FS_BODY: &str = r#"
uniform sampler2DArray u_masks;

in vec2 v_uv;
in float v_grad_t;
flat in vec4 v_c0;
flat in vec4 v_c1;
flat in vec3 v_params;

out vec4 frag_color;

void main() {
    float mask = texture(u_masks, vec3(v_uv, v_params.y), -0.5).r;
    if (mask <= 0.001) {
        discard;
    }
    float t = v_grad_t;
    if (v_params.z < 0.5) {
        t = clamp(t, 0.0, 1.0);
    } else if (v_params.z < 1.5) {
        t = 1.0 - abs(mod(abs(t), 2.0) - 1.0);
    } else {
        t = fract(t);
    }
    vec4 col = mix(v_c0, v_c1, t);
    frag_color = col * (v_params.x * mask);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SvgGlInstance {
    /// Padded local bounds `[lx0, ly0, lx1, ly1]` matching UV `[0..1]²` (with 2px mask gutter).
    bounds: [f32; 4],
    /// DPR-scaled 2×2 linear transform `[sx, ky, kx, sy]`.
    mat0: [f32; 4],
    /// `[tx * scale_x, ty * scale_y, opacity, mask_layer_f32]`.
    mat1: [f32; 4],
    /// `[g_local_x, g_local_y, g_off, spread_mode_f32]`.
    grad: [f32; 4],
    /// Premultiplied sRGB RGBA stop 0.
    c0: [f32; 4],
    /// Premultiplied sRGB RGBA stop 1.
    c1: [f32; 4],
}

fn decode_gpu_svg_path(shape: &GpuSvgShape) -> Option<Path> {
    let mut pb = PathBuilder::new();
    let mut ci = 0usize;
    for &verb in &shape.verbs {
        match verb {
            0 => {
                let x = *shape.coords.get(ci)?;
                let y = *shape.coords.get(ci + 1)?;
                ci += 2;
                pb.move_to(x, y);
            },
            1 => {
                let x = *shape.coords.get(ci)?;
                let y = *shape.coords.get(ci + 1)?;
                ci += 2;
                pb.line_to(x, y);
            },
            2 => {
                let x1 = *shape.coords.get(ci)?;
                let y1 = *shape.coords.get(ci + 1)?;
                let x = *shape.coords.get(ci + 2)?;
                let y = *shape.coords.get(ci + 3)?;
                ci += 4;
                pb.quad_to(x1, y1, x, y);
            },
            3 => {
                let x1 = *shape.coords.get(ci)?;
                let y1 = *shape.coords.get(ci + 1)?;
                let x2 = *shape.coords.get(ci + 2)?;
                let y2 = *shape.coords.get(ci + 3)?;
                let x = *shape.coords.get(ci + 4)?;
                let y = *shape.coords.get(ci + 5)?;
                ci += 6;
                pb.cubic_to(x1, y1, x2, y2, x, y);
            },
            4 => pb.close(),
            _ => return None,
        }
    }
    pb.finish()
}

fn rasterize_shape_mask(shape: &GpuSvgShape) -> Option<Mask> {
    let bw = shape.bounds[2] - shape.bounds[0];
    let bh = shape.bounds[3] - shape.bounds[1];
    if !bw.is_finite() || !bh.is_finite() || bw <= 0.0 || bh <= 0.0 {
        return None;
    }
    let path = decode_gpu_svg_path(shape)?;
    let fill_rule = if shape.fill_rule == 1 {
        TinyFillRule::EvenOdd
    } else {
        TinyFillRule::Winding
    };
    let inner = (SVG_MASK_SIZE as f32) - 2.0 * SVG_MASK_PAD;
    let sx = inner / bw;
    let sy = inner / bh;
    let mask_ts = Transform::from_translate(SVG_MASK_PAD, SVG_MASK_PAD)
        .pre_scale(sx, sy)
        .pre_translate(-shape.bounds[0], -shape.bounds[1]);
    let mut mask = Mask::new(SVG_MASK_SIZE, SVG_MASK_SIZE)?;
    mask.fill_path(&path, fill_rule, true, mask_ts);
    Some(mask)
}

/// Lazily-initialized instanced GPU SVG pipeline & `GL_TEXTURE_2D_ARRAY` mask cache owned
/// by [`PainterGLContext`].
pub(crate) struct SvgGlPipeline {
    program: glow::NativeProgram,
    vao: glow::NativeVertexArray,
    instance_vbo: glow::NativeBuffer,
    instance_vbo_capacity: usize,
    u_viewport: Option<glow::NativeUniformLocation>,
    u_masks: Option<glow::NativeUniformLocation>,
    mask_array_tex: glow::NativeTexture,
    layer_map: FxHashMap<(u64, u8), u32>,
    shape_defs: FxHashMap<(u64, u8), GpuSvgShape>,
    next_layer: u32,
    instance_scratch: Vec<SvgGlInstance>,
}

impl SvgGlPipeline {
    pub(crate) fn try_new(
        gl: &glow::Context,
        quad_vbo: glow::NativeBuffer,
        is_embedded: bool,
    ) -> Result<Self, String> {
        let header = if is_embedded {
            "#version 300 es\nprecision highp float;\nprecision highp sampler2DArray;\n"
        } else {
            "#version 150 core\n"
        };

        let program = unsafe {
            compile_program(
                gl,
                header,
                SVG_VS_BODY,
                SVG_FS_BODY,
                &[
                    (0, "a_corner"),
                    (1, "a_bounds"),
                    (2, "a_mat0"),
                    (3, "a_mat1"),
                    (4, "a_grad"),
                    (5, "a_c0"),
                    (6, "a_c1"),
                ],
                is_embedded,
            )?
        };

        unsafe {
            let vao = gl.create_vertex_array()?;
            let instance_vbo = gl.create_buffer()?;
            let stride = std::mem::size_of::<SvgGlInstance>() as i32;

            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(quad_vbo));
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 8, 0);
            gl.vertex_attrib_divisor(0, 0);

            gl.bind_buffer(glow::ARRAY_BUFFER, Some(instance_vbo));
            for (loc, offset) in [(1, 0), (2, 16), (3, 32), (4, 48), (5, 64), (6, 80)] {
                gl.enable_vertex_attrib_array(loc);
                gl.vertex_attrib_pointer_f32(loc, 4, glow::FLOAT, false, stride, offset);
                gl.vertex_attrib_divisor(loc, 1);
            }
            gl.bind_vertex_array(None);

            let mask_array_tex = gl.create_texture()?;
            gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(mask_array_tex));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, 0);
            gl.tex_image_3d(
                glow::TEXTURE_2D_ARRAY,
                0,
                glow::R8 as i32,
                SVG_MASK_SIZE as i32,
                SVG_MASK_SIZE as i32,
                SVG_MAX_MASK_LAYERS as i32,
                0,
                glow::RED,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(None),
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_MIN_FILTER,
                glow::LINEAR_MIPMAP_LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_WRAP_S,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_WRAP_T,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.generate_mipmap(glow::TEXTURE_2D_ARRAY);
            gl.bind_texture(glow::TEXTURE_2D_ARRAY, None);

            let u_viewport = gl.get_uniform_location(program, "u_viewport");
            let u_masks = gl.get_uniform_location(program, "u_masks");

            Ok(Self {
                program,
                vao,
                instance_vbo,
                instance_vbo_capacity: 0,
                u_viewport,
                u_masks,
                mask_array_tex,
                layer_map: FxHashMap::default(),
                shape_defs: FxHashMap::default(),
                next_layer: 0,
                instance_scratch: Vec::with_capacity(256),
            })
        }
    }

    pub(crate) fn destroy(&mut self, gl: &glow::Context) {
        unsafe {
            gl.delete_program(self.program);
            gl.delete_vertex_array(self.vao);
            gl.delete_buffer(self.instance_vbo);
            gl.delete_texture(self.mask_array_tex);
        }
        self.layer_map.clear();
        self.shape_defs.clear();
    }

    fn ensure_shape_layer(&mut self, gl: &glow::Context, key: (u64, u8)) -> Option<(u32, bool)> {
        if let Some(&layer) = self.layer_map.get(&key) {
            return Some((layer, false));
        }
        let shape = self.shape_defs.get(&key)?;
        let mask = rasterize_shape_mask(shape)?;

        if self.next_layer >= SVG_MAX_MASK_LAYERS {
            // Reset layer table when saturated across many distinct SVGs; any active shapes
            // still present in `shape_defs` re-upload cleanly on demand.
            self.layer_map.clear();
            self.next_layer = 0;
        }
        let layer = self.next_layer;
        self.next_layer += 1;

        unsafe {
            gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(self.mask_array_tex));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, 0);
            gl.tex_sub_image_3d(
                glow::TEXTURE_2D_ARRAY,
                0,
                0,
                0,
                layer as i32,
                SVG_MASK_SIZE as i32,
                SVG_MASK_SIZE as i32,
                1,
                glow::RED,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(Some(mask.data())),
            );
        }
        self.layer_map.insert(key, layer);
        Some((layer, true))
    }

    pub(crate) fn render_scene(
        &mut self,
        gl: &glow::Context,
        fbo: Option<glow::NativeFramebuffer>,
        target_size: Size2D<u32>,
        scene: &GpuSvgScene,
    ) {
        let w = target_size.width;
        let h = target_size.height;
        let vw = scene.viewport_size[0];
        let vh = scene.viewport_size[1];
        if w == 0 || h == 0 || !vw.is_finite() || !vh.is_finite() || vw <= 0.0 || vh <= 0.0 {
            return;
        }

        // Register any newly transmitted shape definitions in CPU cache (bounded).
        if self.shape_defs.len() > 256 && !scene.new_shapes.is_empty() {
            self.shape_defs.clear();
            self.layer_map.clear();
            self.next_layer = 0;
        }
        for shape in &scene.new_shapes {
            self.shape_defs
                .entry((shape.id, shape.fill_rule))
                .or_insert_with(|| shape.clone());
        }

        let scale_x = w as f32 / vw;
        let scale_y = h as f32 / vh;
        let pad_frac = SVG_MASK_PAD / ((SVG_MASK_SIZE as f32) - 2.0 * SVG_MASK_PAD);

        // Pre-populate all required shape mask layers and check if mipmaps need rebuilding.
        let mut uploaded_any_mask = false;
        self.instance_scratch.clear();
        self.instance_scratch.reserve(scene.items.len());

        // First pass: ensure every unique shape referenced by this frame has a live layer.
        // If a wrap-around resets `layer_map` mid-frame, do a single retry pass so all
        // items in this frame share consistent layer indices.
        let mut retried = false;
        loop {
            let start_next = self.next_layer;
            let mut wrapped = false;
            self.instance_scratch.clear();

            for item in &scene.items {
                let key = (item.shape_id, item.fill_rule);
                let Some((layer, uploaded)) = self.ensure_shape_layer(gl, key) else {
                    continue;
                };
                if uploaded {
                    uploaded_any_mask = true;
                    if self.next_layer <= start_next && !self.instance_scratch.is_empty() {
                        wrapped = true;
                        break;
                    }
                }
                let [min_x, min_y, max_x, max_y] = item.shape_bounds;
                let bw = max_x - min_x;
                let bh = max_y - min_y;
                if bw <= 0.0 || bh <= 0.0 {
                    continue;
                }
                let pad_x = bw * pad_frac;
                let pad_y = bh * pad_frac;
                let [sx, ky, kx, sy, tx, ty] = item.transform;
                self.instance_scratch.push(SvgGlInstance {
                    bounds: [min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y],
                    mat0: [sx * scale_x, ky * scale_y, kx * scale_x, sy * scale_y],
                    mat1: [tx * scale_x, ty * scale_y, item.opacity, layer as f32],
                    grad: [
                        item.g_local[0],
                        item.g_local[1],
                        item.g_off,
                        item.spread_mode as f32,
                    ],
                    c0: item.color0,
                    c1: item.color1,
                });
            }

            if !wrapped || retried {
                break;
            }
            retried = true;
        }

        unsafe {
            if uploaded_any_mask {
                gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(self.mask_array_tex));
                gl.generate_mipmap(glow::TEXTURE_2D_ARRAY);
                gl.bind_texture(glow::TEXTURE_2D_ARRAY, None);
            }

            gl.bind_framebuffer(glow::FRAMEBUFFER, fbo);
            gl.viewport(0, 0, w as i32, h as i32);
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            gl.color_mask(true, true, true, true);

            if let Some([r, g, b, a]) = scene.background {
                gl.clear_color(r * a, g * a, b * a, a);
            } else {
                gl.clear_color(0.0, 0.0, 0.0, 0.0);
            }
            gl.clear(glow::COLOR_BUFFER_BIT);

            if !self.instance_scratch.is_empty() {
                gl.enable(glow::BLEND);
                gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
                gl.use_program(Some(self.program));
                if let Some(ref loc) = self.u_viewport {
                    gl.uniform_2_f32(Some(loc), w as f32, h as f32);
                }
                gl.active_texture(glow::TEXTURE0);
                gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(self.mask_array_tex));
                if let Some(ref loc) = self.u_masks {
                    gl.uniform_1_i32(Some(loc), 0);
                }

                let byte_slice: &[u8] = bytemuck::cast_slice(&self.instance_scratch);
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_vbo));
                let alloc_size = byte_slice.len().max(self.instance_vbo_capacity);
                gl.buffer_data_size(glow::ARRAY_BUFFER, alloc_size as i32, glow::STREAM_DRAW);
                self.instance_vbo_capacity = alloc_size;
                gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, byte_slice);

                gl.bind_vertex_array(Some(self.vao));
                gl.draw_arrays_instanced(
                    glow::TRIANGLE_STRIP,
                    0,
                    4,
                    self.instance_scratch.len() as i32,
                );
                gl.bind_vertex_array(None);
                gl.bind_texture(glow::TEXTURE_2D_ARRAY, None);
            }

            gl.finish();
        }
    }
}

/// GPU swap-chain target dedicated to an inline `<svg>` element, publishing zero-copy
/// `ExternalImage` updates onto the `ImageKey` owned by `ImageCache` (never calling
/// `paint_api.delete_image` on drop).
pub(crate) struct SvgGlTarget {
    gl_ctx: Rc<RefCell<PainterGLContext>>,
    swap_chain_id: CanvasId,
    external_image_id: ExternalImageId,
    size: Size2D<u32>,
}

impl Drop for SvgGlTarget {
    fn drop(&mut self) {
        self.gl_ctx.borrow_mut().retire_swap_chain(self.swap_chain_id);
    }
}

impl SvgGlTarget {
    pub(crate) fn try_new(size: Size2D<u32>, gl_ctx: Rc<RefCell<PainterGLContext>>) -> Option<Self> {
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
        })
    }

    /// Render `scene` at `target_size` device pixels onto the back buffer, swap the Surfman
    /// swap chain, and return the WebRender `ExternalImage` descriptor & handle.
    pub(crate) fn render_and_present(
        &mut self,
        target_size: Size2D<u32>,
        scene: &GpuSvgScene,
    ) -> Option<(ImageDescriptor, SerializableImageData)> {
        let mut ctx = self.gl_ctx.borrow_mut();
        let max_tex = ctx.max_texture_size();
        let clamped_size = Size2D::new(
            target_size.width.clamp(1, max_tex),
            target_size.height.clamp(1, max_tex),
        );
        if clamped_size != self.size {
            if !ctx.resize_swap_chain(self.swap_chain_id, clamped_size.cast()) {
                warn!("SvgGlTarget resize_swap_chain failed");
                return None;
            }
            self.size = clamped_size;
        }

        if !ctx.render_inline_svg_scene(self.swap_chain_id, clamped_size, scene) {
            return None;
        }
        ctx.swap_buffers(self.swap_chain_id);

        let image_desc = ImageDescriptor {
            format: ImageFormat::RGBA8,
            size: clamped_size.cast().cast_unit(),
            stride: None,
            offset: 0,
            flags: ImageDescriptorFlags::empty(),
        };
        let data = SerializableImageData::External(ExternalImageData {
            id: self.external_image_id,
            channel_index: 0,
            image_type: ExternalImageType::TextureHandle(ctx.image_buffer_kind()),
            normalized_uvs: false,
        });
        Some((image_desc, data))
    }

    #[cfg(test)]
    fn render_and_readback(&mut self, target_size: Size2D<u32>, scene: &GpuSvgScene) -> Vec<u8> {
        let mut ctx = self.gl_ctx.borrow_mut();
        if target_size != self.size {
            assert!(
                ctx.resize_swap_chain(self.swap_chain_id, target_size.cast()),
                "resize_swap_chain succeeded"
            );
            self.size = target_size;
        }
        assert!(
            ctx.render_inline_svg_scene(self.swap_chain_id, target_size, scene),
            "render_inline_svg_scene failed"
        );
        let fbo = ctx
            .ensure_attached(self.swap_chain_id)
            .expect("ensure_attached succeeded");
        let pixels = ctx.read_fbo_rect(
            fbo,
            euclid::default::Rect::new(euclid::default::Point2D::zero(), target_size),
        );
        ctx.swap_buffers(self.swap_chain_id);
        pixels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use paint_api::{PainterSurfmanDetails, WebRenderExternalImageIdManager};
    use resvg::tiny_skia::{PathSegment, Pixmap};
    use servo_canvas_traits::canvas::{Canvas2DBusyMap, GpuSvgDrawItem};
    use surfman::chains::SwapChains;
    use surfman::Connection;

    fn encode_tiny_path(id: u64, fill_rule: u8, path: &Path) -> GpuSvgShape {
        let mut verbs = Vec::new();
        let mut coords = Vec::new();
        for seg in path.segments() {
            match seg {
                PathSegment::MoveTo(p) => {
                    verbs.push(0);
                    coords.extend_from_slice(&[p.x, p.y]);
                },
                PathSegment::LineTo(p) => {
                    verbs.push(1);
                    coords.extend_from_slice(&[p.x, p.y]);
                },
                PathSegment::QuadTo(p1, p) => {
                    verbs.push(2);
                    coords.extend_from_slice(&[p1.x, p1.y, p.x, p.y]);
                },
                PathSegment::CubicTo(p1, p2, p) => {
                    verbs.push(3);
                    coords.extend_from_slice(&[p1.x, p1.y, p2.x, p2.y, p.x, p.y]);
                },
                PathSegment::Close => verbs.push(4),
            }
        }
        let b = path.bounds();
        GpuSvgShape {
            id,
            fill_rule,
            bounds: [b.left(), b.top(), b.right(), b.bottom()],
            verbs,
            coords,
        }
    }

    fn compute_grad_affine(
        p0: [f32; 2],
        p1: [f32; 2],
        grad_to_local: Transform,
    ) -> ([f32; 2], f32) {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let inv_len_sq = 1.0 / (dx * dx + dy * dy);
        let vx = dx * inv_len_sq;
        let vy = dy * inv_len_sq;
        let inv = grad_to_local.invert().unwrap();
        let g_local = [inv.sx * vx + inv.ky * vy, inv.kx * vx + inv.sy * vy];
        let g_off = (inv.tx - p0[0]) * vx + (inv.ty - p0[1]) * vy;
        (g_local, g_off)
    }

    #[test]
    fn svg_gl_renderer_matches_resvg_for_suits_and_gradients() {
        let Ok(connection) = Connection::new() else {
            return;
        };
        let adapter = connection
            .create_software_adapter()
            .or_else(|_| connection.create_adapter())
            .expect("Surfman adapter available");
        let details = PainterSurfmanDetails {
            connection,
            adapter,
        };
        let swap_chains = SwapChains::new();
        let busy_map = Canvas2DBusyMap::default();
        let ext_mgr = WebRenderExternalImageIdManager::default();
        let gl_ctx = Rc::new(RefCell::new(
            PainterGLContext::try_new(details, swap_chains, busy_map, ext_mgr, true)
                .expect("GL context creation failed")
                .expect("software GL context allowed in test"),
        ));

        const SUIT_SHAPES: [&str; 4] = [
            "M0.5,0.214 C0.466,0.164 0.369,0.09 0.267,0.092 C0.137,0.093 -0,0.186 -0,0.345 C-0,0.659 0.395,0.655 0.5,0.938 C0.605,0.655 1,0.659 1,0.345 C1,0.186 0.863,0.093 0.733,0.092 C0.631,0.09 0.534,0.164 0.5,0.214 z",
            "M0.5,0.018 C0.62,0.018 0.718,0.115 0.718,0.235 C0.718,0.31 0.679,0.377 0.618,0.418 C0.657,0.393 0.703,0.382 0.749,0.381 C0.869,0.381 0.967,0.468 0.967,0.588 C0.967,0.709 0.869,0.806 0.749,0.806 C0.664,0.805 0.578,0.756 0.542,0.677 C0.538,0.799 0.605,0.918 0.708,0.982 C0.593,0.941 0.407,0.941 0.292,0.982 C0.397,0.917 0.461,0.799 0.459,0.676 C0.422,0.756 0.337,0.804 0.251,0.806 C0.131,0.806 0.033,0.709 0.033,0.588 C0.033,0.468 0.131,0.381 0.251,0.381 C0.298,0.38 0.342,0.395 0.382,0.418 C0.319,0.378 0.284,0.309 0.282,0.235 C0.282,0.115 0.38,0.018 0.5,0.018 z",
            "M0.301,0.982 C0.374,0.941 0.469,0.804 0.469,0.72 C0.374,0.857 0.039,0.825 0.049,0.563 C0.059,0.28 0.406,0.269 0.5,0.018 C0.594,0.269 0.941,0.28 0.951,0.563 C0.961,0.825 0.626,0.857 0.531,0.72 C0.531,0.804 0.626,0.941 0.699,0.982 C0.584,0.941 0.416,0.941 0.301,0.982",
            "M0.495,0 C0.424,0.153 0.199,0.439 0.128,0.5 C0.199,0.561 0.424,0.847 0.495,1 C0.566,0.847 0.791,0.561 0.862,0.5 C0.791,0.439 0.566,0.153 0.495,0 z",
        ];

        let mut shapes = Vec::new();
        let mut raw_paths = Vec::new();
        for (i, d) in SUIT_SHAPES.iter().enumerate() {
            let single = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"><path d="{d}"/></svg>"#
            );
            let tree = resvg::usvg::Tree::from_str(
                &single,
                &resvg::usvg::Options::default(),
                &resvg::usvg::Resolvers::default(),
            )
            .unwrap();
            let path = match &tree.root().children()[0] {
                resvg::usvg::Node::Path(p) => p.data().clone(),
                _ => panic!("expected path"),
            };
            shapes.push(encode_tiny_path(100 + i as u64, 0, &path));
            raw_paths.push(path);
        }

        let vw = 400u32;
        let vh = 300u32;
        let mut xml = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{vw}" height="{vh}"><defs>"#
        );
        for i in 0..24usize {
            let rot = ((i * 41) % 360) as f32;
            let r0 = ((i * 53 + 30) % 210) as u8;
            let g0 = ((i * 89 + 40) % 210) as u8;
            let b0 = ((i * 127 + 50) % 210) as u8;
            let r1 = ((i * 67 + 70) % 240) as u8;
            let g1 = ((i * 31 + 80) % 240) as u8;
            let b1 = ((i * 19 + 90) % 240) as u8;
            xml.push_str(&format!(
                r##"<linearGradient id="g{i}" gradientTransform="rotate({rot})"><stop offset="0%" stop-color="#{r0:02x}{g0:02x}{b0:02x}"/><stop offset="100%" stop-color="#{r1:02x}{g1:02x}{b1:02x}"/></linearGradient>"##
            ));
        }
        for (idx, d) in SUIT_SHAPES.iter().enumerate() {
            let k = idx + 1;
            xml.push_str(&format!(
                r#"<clipPath id="s{k}" clipPathUnits="objectBoundingBox"><path d="{d}"/></clipPath>"#
            ));
        }
        xml.push_str("</defs>");

        let mut items = Vec::new();
        for i in 0..24usize {
            let shape_idx = i % 4;
            let sz = 36.0 + ((i * 9) % 30) as f32;
            let x = 45.0 + ((i % 6) as f32) * 60.0;
            let y = 45.0 + ((i / 6) as f32) * 70.0;
            let angle = ((i * 33) % 360) as f32;
            let rot = ((i * 41) % 360) as f32;
            let opacity = if i % 5 == 0 { 0.7 } else { 1.0 };

            let r0 = ((i * 53 + 30) % 210) as f32 / 255.0;
            let g0 = ((i * 89 + 40) % 210) as f32 / 255.0;
            let b0 = ((i * 127 + 50) % 210) as f32 / 255.0;
            let r1 = ((i * 67 + 70) % 240) as f32 / 255.0;
            let g1 = ((i * 31 + 80) % 240) as f32 / 255.0;
            let b1 = ((i * 19 + 90) % 240) as f32 / 255.0;

            let is_solid = i % 6 == 0;
            let is_clip_rect = i % 2 == 1;
            let (ts, grad_to_shape) = if is_clip_rect {
                let half = sz * 0.5;
                let fill_attr = if is_solid {
                    format!(
                        "#{:02x}{:02x}{:02x}",
                        (r0 * 255.0).round() as u8,
                        (g0 * 255.0).round() as u8,
                        (b0 * 255.0).round() as u8
                    )
                } else {
                    format!("url(#g{i})")
                };
                xml.push_str(&format!(
                    r#"<rect x="0" y="0" width="{sz}" height="{sz}" clip-path="url(#s{})" fill="{fill_attr}" opacity="{opacity}" transform="translate({x},{y}) rotate({angle},0,0) translate(-{half},-{half})"/>"#,
                    shape_idx + 1
                ));
                let elem_ts = Transform::from_translate(x, y)
                    .pre_rotate(angle)
                    .pre_translate(-half, -half);
                let rect_bbox = resvg::tiny_skia::Rect::from_xywh(0.0, 0.0, sz, sz)
                    .unwrap()
                    .to_non_zero_rect()
                    .unwrap();
                let clip_to_rect = Transform::from_bbox(rect_bbox);
                (elem_ts.pre_concat(clip_to_rect), Transform::from_rotate(rot))
            } else {
                let fill_attr = if is_solid {
                    format!(
                        "#{:02x}{:02x}{:02x}",
                        (r0 * 255.0).round() as u8,
                        (g0 * 255.0).round() as u8,
                        (b0 * 255.0).round() as u8
                    )
                } else {
                    format!("url(#g{i})")
                };
                xml.push_str(&format!(
                    r#"<path d="{}" fill="{fill_attr}" opacity="{opacity}" transform="translate({x},{y}) rotate({angle},0,0) scale({sz}) translate(-0.5,-0.5)"/>"#,
                    SUIT_SHAPES[shape_idx]
                ));
                let elem_ts = Transform::from_translate(x, y)
                    .pre_rotate(angle)
                    .pre_scale(sz, sz)
                    .pre_translate(-0.5, -0.5);
                let path_bbox = raw_paths[shape_idx].bounds().to_non_zero_rect().unwrap();
                (
                    elem_ts,
                    Transform::from_bbox(path_bbox).pre_concat(Transform::from_rotate(rot)),
                )
            };

            let (g_local, g_off, color0, color1) = if is_solid {
                ([0.0, 0.0], 0.0, [r0, g0, b0, 1.0], [r0, g0, b0, 1.0])
            } else {
                let (gl, go) = compute_grad_affine([0.0, 0.0], [1.0, 0.0], grad_to_shape);
                (gl, go, [r0, g0, b0, 1.0], [r1, g1, b1, 1.0])
            };

            items.push(GpuSvgDrawItem {
                shape_id: 100 + shape_idx as u64,
                fill_rule: 0,
                spread_mode: 0,
                shape_bounds: shapes[shape_idx].bounds,
                transform: [ts.sx, ts.ky, ts.kx, ts.sy, ts.tx, ts.ty],
                g_local,
                g_off,
                color0,
                color1,
                opacity,
            });
        }
        xml.push_str("</svg>");

        let scene_frame1 = GpuSvgScene {
            viewport_size: [vw as f32, vh as f32],
            background: None,
            new_shapes: shapes,
            items: items.clone(),
        };
        // Frame 2 tests zero-shape-upload steady-state path (`new_shapes` empty!).
        let scene_frame2 = GpuSvgScene {
            viewport_size: [vw as f32, vh as f32],
            background: None,
            new_shapes: Vec::new(),
            items,
        };

        let ref_tree = resvg::usvg::Tree::from_str(
            &xml,
            &resvg::usvg::Options::default(),
            &resvg::usvg::Resolvers::default(),
        )
        .unwrap();

        let mut target = SvgGlTarget::try_new(Size2D::new(vw, vh), Rc::clone(&gl_ctx))
            .expect("SvgGlTarget creation succeeded");

        for (rw, rh, scene) in [
            (vw, vh, &scene_frame1),
            (vw * 2, vh * 2, &scene_frame2),
        ] {
            let gpu_bytes = target.render_and_readback(Size2D::new(rw, rh), scene);
            assert_eq!(gl_ctx.borrow().last_gl_error(), glow::NO_ERROR);

            let mut ref_pm = Pixmap::new(rw, rh).unwrap();
            let scale_ts = Transform::from_scale(rw as f32 / vw as f32, rh as f32 / vh as f32);
            resvg::render(&ref_tree, scale_ts, &mut ref_pm.as_mut());
            let ref_bytes = ref_pm.data();

            assert_eq!(gpu_bytes.len(), ref_bytes.len());
            let mut total_abs_diff = 0u64;
            let mut non_zero_ref = 0usize;
            let mut non_zero_gpu = 0usize;
            let mut alpha_sum_ref = 0u64;
            let mut alpha_sum_gpu = 0u64;
            let mut large_diff = 0usize;
            for (a, b) in gpu_bytes.chunks_exact(4).zip(ref_bytes.chunks_exact(4)) {
                alpha_sum_gpu += u64::from(a[3]);
                alpha_sum_ref += u64::from(b[3]);
                if b[3] > 128 {
                    non_zero_ref += 1;
                }
                if a[3] > 128 {
                    non_zero_gpu += 1;
                }
                let px_max = a
                    .iter()
                    .zip(b.iter())
                    .map(|(&x, &y)| x.abs_diff(y))
                    .max()
                    .unwrap_or(0);
                total_abs_diff += u64::from(px_max);
                if px_max > 24 {
                    large_diff += 1;
                }
            }
            let total_px = (rw as usize) * (rh as usize);
            let mean_diff = total_abs_diff as f64 / total_px as f64;
            let area_ratio = alpha_sum_gpu as f64 / alpha_sum_ref as f64;
            let coverage_ratio = non_zero_gpu as f64 / non_zero_ref as f64;
            println!(
                "SvgGlRenderer vs resvg ({rw}x{rh}): mean_diff={mean_diff:.3}, area_ratio={area_ratio:.4}, cov128_ratio={coverage_ratio:.4}, large_diff={large_diff}/{non_zero_ref}"
            );
            assert!(non_zero_ref > total_px / 10);
            assert!(
                (0.97..=1.03).contains(&area_ratio),
                "GPU SVG integrated alpha area mismatch at {rw}x{rh}: area_ratio={area_ratio:.4}"
            );
            assert!(
                (0.97..=1.03).contains(&coverage_ratio),
                "GPU SVG ink coverage mismatch at {rw}x{rh}: gpu={non_zero_gpu} ref={non_zero_ref}"
            );
            assert!(
                mean_diff < 1.5,
                "GPU SVG renderer diverged from resvg at {rw}x{rh}: mean_diff={mean_diff:.3}"
            );
            assert!(
                (large_diff as f64 / non_zero_ref as f64) < 0.08,
                "GPU SVG renderer had too many >24-diff edge pixels at {rw}x{rh}: {large_diff}/{non_zero_ref}"
            );
        }

        // Verify shrink resize + clean swap-chain retirement.
        let empty_scene = GpuSvgScene {
            viewport_size: [200.0, 150.0],
            background: None,
            new_shapes: Vec::new(),
            items: Vec::new(),
        };
        let cleared = target.render_and_readback(Size2D::new(200, 150), &empty_scene);
        assert!(cleared.iter().all(|&b| b == 0), "empty GPU SVG scene must clear to transparent");
        drop(target);
        gl_ctx.borrow_mut().drain_pending_destroys();
    }
}
