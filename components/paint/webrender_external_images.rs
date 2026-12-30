/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::rc::Rc;

use euclid::default::Size2D;
use log::debug;
use paint_api::rendering_context::RenderingContext;
use paint_api::{ExternalImageSource, WebRenderExternalImageApi};
use rustc_hash::FxHashMap;
use servo_canvas_traits::canvas::{Canvas2DBusyMap, CanvasId};
#[cfg(feature = "webgl")]
use servo_canvas_traits::webgl::{WebGLContextId, WebGLThreads};
use surfman::chains::{SwapChainAPI, SwapChains, SwapChainsAPI};
use surfman::{Device, SurfaceTexture};
#[cfg(feature = "webgl")]
use webgl::webgl_thread::WebGLContextBusyMap;

/// Bridge between WebRender's `ExternalImageHandler` and GPU Canvas 2D Surfman swap chains.
///
/// Mirrors [`WebGLExternalImages`] with zero-copy `SurfaceTexture` import/release and
/// race-free [`Canvas2DBusyMap`] synchronization so retiring or demoting a canvas never
/// destroys a swap chain while WebRender still holds its front buffer.
pub struct Canvas2DExternalImages {
    rendering_context: Rc<dyn RenderingContext>,
    swap_chains: SwapChains<CanvasId, Device>,
    busy_map: Canvas2DBusyMap,
    locked_front_buffers: FxHashMap<CanvasId, SurfaceTexture>,
}

impl Canvas2DExternalImages {
    pub fn new(
        rendering_context: Rc<dyn RenderingContext>,
        swap_chains: SwapChains<CanvasId, Device>,
        busy_map: Canvas2DBusyMap,
    ) -> Self {
        Self {
            rendering_context,
            swap_chains,
            busy_map,
            locked_front_buffers: FxHashMap::default(),
        }
    }

    fn lock_swap_chain(&mut self, id: CanvasId) -> Option<(u32, Size2D<i32>)> {
        debug!("... locking Canvas 2D front buffer for {id:?}");
        if !self.busy_map.try_lock(id) {
            return None;
        }
        let Some(front_buffer) = self
            .swap_chains
            .get(id)
            .and_then(|swap_chain| swap_chain.take_surface())
        else {
            self.busy_map.unlock(id);
            return None;
        };

        let Some((surface_texture, gl_texture, size)) =
            self.rendering_context.create_texture(front_buffer)
        else {
            self.busy_map.unlock(id);
            return None;
        };
        debug!("... Canvas 2D surface texture is {surface_texture:?}");

        self.locked_front_buffers.insert(id, surface_texture);
        Some((gl_texture, size))
    }

    fn unlock_swap_chain(&mut self, id: CanvasId) {
        if let Some(locked_front_buffer) = self.locked_front_buffers.remove(&id) {
            debug!("... unlocking Canvas 2D front buffer {locked_front_buffer:?}");
            if let Some(front_buffer) = self
                .rendering_context
                .destroy_texture(locked_front_buffer)
            {
                if let Some(swap_chain) = self.swap_chains.get(id) {
                    swap_chain.recycle_surface(front_buffer);
                }
            }
            self.busy_map.unlock(id);
        }
    }
}

impl WebRenderExternalImageApi for Canvas2DExternalImages {
    fn lock(&mut self, id: u64) -> (ExternalImageSource<'_>, Size2D<i32>) {
        match self.lock_swap_chain(CanvasId(id)) {
            Some((texture_id, size)) => (ExternalImageSource::NativeTexture(texture_id), size),
            None => (ExternalImageSource::Invalid, Size2D::zero()),
        }
    }

    fn unlock(&mut self, id: u64) {
        self.unlock_swap_chain(CanvasId(id));
    }
}

/// WebRender External Image Handler implementation.
#[cfg(feature = "webgl")]
pub struct WebGLExternalImages {
    webgl_threads: WebGLThreads,
    rendering_context: Rc<dyn RenderingContext>,
    swap_chains: SwapChains<WebGLContextId, Device>,
    busy_webgl_context_map: WebGLContextBusyMap,
    locked_front_buffers: FxHashMap<WebGLContextId, SurfaceTexture>,
}

#[cfg(feature = "webgl")]
impl WebGLExternalImages {
    pub fn new(
        webgl_threads: WebGLThreads,
        rendering_context: Rc<dyn RenderingContext>,
        swap_chains: SwapChains<WebGLContextId, Device>,
        busy_webgl_context_map: WebGLContextBusyMap,
    ) -> Self {
        Self {
            webgl_threads,
            rendering_context,
            swap_chains,
            busy_webgl_context_map,
            locked_front_buffers: FxHashMap::default(),
        }
    }

    fn lock_swap_chain(&mut self, id: WebGLContextId) -> Option<(u32, Size2D<i32>)> {
        debug!("... locking front buffer for {:?}", id);
        let front_buffer = self.swap_chains.get(id)?.take_surface()?;

        let (surface_texture, gl_texture, size) =
            self.rendering_context.create_texture(front_buffer)?;
        debug!("... surface texture is {:?}", surface_texture);

        self.locked_front_buffers.insert(id, surface_texture);

        // Increase the count of busy WebGL contexts, so that the `WebGLThread` will not
        // destroy the context while WebRender is using it.
        *self.busy_webgl_context_map.write().entry(id).or_default() += 1;

        Some((gl_texture, size))
    }

    fn unlock_swap_chain(&mut self, id: WebGLContextId) {
        let Some(locked_front_buffer) = self.locked_front_buffers.remove(&id) else {
            return;
        };

        debug!("... unlocking front buffer {:?}", locked_front_buffer);
        let Some(front_buffer) = self
            .rendering_context
            .destroy_texture(locked_front_buffer)
        else {
            return;
        };

        let swap_chain = self.swap_chains.get(id).expect("Where's the swap chain?");
        swap_chain.recycle_surface(front_buffer);

        // Decrease the count of busy WebGL contexts. If the count drops to 0, notify
        // the `WebGLThread` that it can destroy the context if it was marked for deletion.
        let mut busy_webgl_context_map = self.busy_webgl_context_map.write();
        if let Some(count) = busy_webgl_context_map.get_mut(&id) {
            *count -= 1;
            if *count == 0 {
                busy_webgl_context_map.remove(&id);
                let _ = self.webgl_threads.finished_rendering_to_context(id);
            }
        }
    }
}

#[cfg(feature = "webgl")]
impl WebRenderExternalImageApi for WebGLExternalImages {
    fn lock(&mut self, id: u64) -> (ExternalImageSource<'_>, Size2D<i32>) {
        let (texture_id, size) = self
            .lock_swap_chain(WebGLContextId(id))
            .unwrap_or((0, Size2D::zero()));
        (ExternalImageSource::NativeTexture(texture_id), size)
    }

    fn unlock(&mut self, id: u64) {
        self.unlock_swap_chain(WebGLContextId(id));
    }
}
