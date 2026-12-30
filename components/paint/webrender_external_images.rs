/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::RefCell;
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
use surfman::{Device, Surface, SurfaceTexture};
#[cfg(feature = "webgl")]
use webgl::webgl_thread::WebGLContextBusyMap;

struct LockedCanvasBuffer {
    surface_texture: SurfaceTexture,
    gl_texture: u32,
    size: Size2D<i32>,
    lock_count: usize,
}

struct CachedCanvasBuffer {
    surface: Surface,
    size: Size2D<i32>,
}

struct Canvas2DExternalImagesState {
    rendering_context: Rc<dyn RenderingContext>,
    swap_chains: SwapChains<CanvasId, Device>,
    busy_map: Canvas2DBusyMap,
    locked_front_buffers: FxHashMap<CanvasId, LockedCanvasBuffer>,
    /// Consumer-owned most-recently-presented front buffers held between WebRender frames so
    /// re-composites without a new producer swap always re-present the latest frame instead of
    /// falling back to `SwapChain::take_surface()` / `recycled_surfaces.pop()`.
    /// Each entry retains one `busy_map` lock until superseded or released upon retirement.
    cached_front_buffers: FxHashMap<CanvasId, CachedCanvasBuffer>,
}

impl Canvas2DExternalImagesState {
    fn lock_swap_chain(&mut self, id: CanvasId) -> Option<(u32, Size2D<i32>)> {
        self.release_retired_buffers();

        debug!("... locking Canvas 2D front buffer for {id:?}");
        // If WebRender locks the same Canvas 2D image more than once in a single frame
        // (e.g. duplicated/tiled references), reuse the active SurfaceTexture rather than
        // popping a second surface or overwriting and dropping the first SurfaceTexture.
        if let Some(locked) = self.locked_front_buffers.get_mut(&id) {
            locked.lock_count += 1;
            return Some((locked.gl_texture, locked.size));
        }

        // Check whether we already hold a consumer-owned cached front buffer (which already
        // retains a `busy_map` lock for `id`).
        let mut cached = self.cached_front_buffers.remove(&id);
        if self.busy_map.is_retired(id) &&
            let Some(entry) = cached.take()
        {
            if let Some(swap_chain) = self.swap_chains.get(id) {
                swap_chain.recycle_surface(entry.surface);
            }
            self.busy_map.unlock(id);
            return None;
        }

        // Acquire a `busy_map` lock only if we did not inherit one from `cached`.
        if cached.is_none() && !self.busy_map.try_lock(id) {
            return None;
        }

        let Some(swap_chain) = self.swap_chains.get(id) else {
            self.busy_map.unlock(id);
            return None;
        };

        let expected_size = swap_chain.size();

        // Only consume newly presented surfaces via `take_pending_surface()`, never
        // `take_surface()`, so `recycled_surfaces.pop()` (which can hold uninitialized seeded
        // surfaces or older frames reordered by `swap_remove(0)`) is never displayed.
        let mut fresh_texture: Option<(SurfaceTexture, u32, Size2D<i32>)> = None;
        while let Some(pending_surface) = swap_chain.take_pending_surface() {
            let Some((surface_texture, gl_texture, size)) =
                self.rendering_context.create_texture(pending_surface)
            else {
                break;
            };
            if expected_size.width > 0 && expected_size.height > 0 && size != expected_size {
                if let Some(returned) = self.rendering_context.destroy_texture(surface_texture) {
                    swap_chain.recycle_surface(returned);
                }
                continue;
            }
            if let Some((old_tex, _, _)) = fresh_texture.replace((surface_texture, gl_texture, size)) &&
                let Some(returned) = self.rendering_context.destroy_texture(old_tex)
            {
                swap_chain.recycle_surface(returned);
            }
        }

        let (surface_texture, gl_texture, size) = if let Some(fresh) = fresh_texture {
            if let Some(old_cached) = cached.take() {
                swap_chain.recycle_surface(old_cached.surface);
            }
            fresh
        } else if let Some(existing) = cached.take() {
            if expected_size.width > 0 && expected_size.height > 0 && existing.size != expected_size
            {
                swap_chain.recycle_surface(existing.surface);
                self.busy_map.unlock(id);
                return None;
            }
            let Some(tex) = self.rendering_context.create_texture(existing.surface) else {
                self.busy_map.unlock(id);
                return None;
            };
            tex
        } else {
            self.busy_map.unlock(id);
            return None;
        };
        debug!("... Canvas 2D surface texture is {surface_texture:?}");

        self.locked_front_buffers.insert(
            id,
            LockedCanvasBuffer {
                surface_texture,
                gl_texture,
                size,
                lock_count: 1,
            },
        );
        Some((gl_texture, size))
    }

    fn unlock_swap_chain(&mut self, id: CanvasId) {
        if let Some(locked) = self.locked_front_buffers.get_mut(&id) &&
            locked.lock_count > 1
        {
            locked.lock_count -= 1;
            return;
        }
        if let Some(locked) = self.locked_front_buffers.remove(&id) {
            debug!(
                "... unlocking Canvas 2D front buffer {:?}",
                locked.surface_texture
            );
            if let Some(front_buffer) = self
                .rendering_context
                .destroy_texture(locked.surface_texture)
            {
                if self.busy_map.is_retired(id) {
                    if let Some(swap_chain) = self.swap_chains.get(id) {
                        swap_chain.recycle_surface(front_buffer);
                    }
                    self.busy_map.unlock(id);
                } else if self.swap_chains.get(id).is_some() {
                    self.cached_front_buffers.insert(
                        id,
                        CachedCanvasBuffer {
                            surface: front_buffer,
                            size: locked.size,
                        },
                    );
                } else {
                    self.busy_map.unlock(id);
                }
            } else {
                self.busy_map.unlock(id);
            }
        }
        self.release_retired_buffers();
    }

    fn release_retired_buffers(&mut self) {
        if self.cached_front_buffers.is_empty() {
            return;
        }
        let retired_ids: Vec<CanvasId> = self
            .cached_front_buffers
            .keys()
            .copied()
            .filter(|&id| self.busy_map.is_retired(id))
            .collect();
        for id in retired_ids {
            if let Some(cached) = self.cached_front_buffers.remove(&id) {
                if let Some(swap_chain) = self.swap_chains.get(id) {
                    swap_chain.recycle_surface(cached.surface);
                }
                self.busy_map.unlock(id);
            }
        }
    }

    fn release_all_buffers(&mut self) {
        for (id, locked) in self.locked_front_buffers.drain() {
            if let Some(front_buffer) = self
                .rendering_context
                .destroy_texture(locked.surface_texture) &&
                let Some(swap_chain) = self.swap_chains.get(id)
            {
                swap_chain.recycle_surface(front_buffer);
            }
            self.busy_map.unlock(id);
        }
        for (id, cached) in self.cached_front_buffers.drain() {
            if let Some(swap_chain) = self.swap_chains.get(id) {
                swap_chain.recycle_surface(cached.surface);
            }
            self.busy_map.unlock(id);
        }
    }
}

impl Drop for Canvas2DExternalImagesState {
    fn drop(&mut self) {
        self.release_all_buffers();
    }
}

/// Bridge between WebRender's `ExternalImageHandler` and GPU Canvas 2D Surfman swap chains.
///
/// Mirrors [`WebGLExternalImages`] with zero-copy `SurfaceTexture` import/release, consumer-owned
/// front-buffer retention, and race-free [`Canvas2DBusyMap`] synchronization so retiring or
/// demoting a canvas never destroys a swap chain while WebRender still holds its front buffer.
#[derive(Clone)]
pub struct Canvas2DExternalImages(Rc<RefCell<Canvas2DExternalImagesState>>);

impl Canvas2DExternalImages {
    pub fn new(
        rendering_context: Rc<dyn RenderingContext>,
        swap_chains: SwapChains<CanvasId, Device>,
        busy_map: Canvas2DBusyMap,
    ) -> Self {
        Self(Rc::new(RefCell::new(Canvas2DExternalImagesState {
            rendering_context,
            swap_chains,
            busy_map,
            locked_front_buffers: FxHashMap::default(),
            cached_front_buffers: FxHashMap::default(),
        })))
    }

    /// Recycle and unlock any cached front buffers belonging to canvases that have been retired.
    pub(crate) fn release_retired_buffers(&self) {
        self.0.borrow_mut().release_retired_buffers();
    }

    /// Recycle and unlock all active and cached front buffers during [`Painter`] shutdown.
    pub(crate) fn release_all_buffers(&self) {
        self.0.borrow_mut().release_all_buffers();
    }
}

impl WebRenderExternalImageApi for Canvas2DExternalImages {
    fn lock(&mut self, id: u64) -> (ExternalImageSource<'_>, Size2D<i32>) {
        match self.0.borrow_mut().lock_swap_chain(CanvasId(id)) {
            Some((texture_id, size)) => (ExternalImageSource::NativeTexture(texture_id), size),
            None => (ExternalImageSource::Invalid, Size2D::zero()),
        }
    }

    fn unlock(&mut self, id: u64) {
        self.0.borrow_mut().unlock_swap_chain(CanvasId(id));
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
