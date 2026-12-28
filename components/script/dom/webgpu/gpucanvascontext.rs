/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use dom_struct::dom_struct;
use js::context::JSContext;
use pixels::Snapshot;
use script_bindings::cformat;
use script_bindings::cell::DomRefCell;
use script_bindings::codegen::GenericBindings::WebGPUBinding::{
    GPUDeviceMethods, GPUTextureFormat, GPUTextureUsageConstants,
};
use script_bindings::reflector::{Reflector, reflect_weak_referenceable_dom_object};
use script_bindings::trace::RootedTraceableBox;
use script_webgpu::gpuconvert::convert_texture_descriptor;
use servo_base::{Epoch, generic_channel};
use webgpu_traits::{
    ContextConfiguration, PendingTexture, WebGPU, WebGPUContextId, WebGPUDevice, WebGPURequest,
};
use webrender_api::{ImageFormat, ImageKey};

use super::gputexture::GPUTexture;
use crate::canvas_context::{CanvasContext, CanvasHelpers, HTMLCanvasElementOrOffscreenCanvas};
use crate::dom::bindings::codegen::Bindings::WebGPUBinding::GPUTexture_Binding::GPUTextureMethods;
use crate::dom::bindings::codegen::Bindings::WebGPUBinding::{
    GPUCanvasAlphaMode, GPUCanvasConfiguration, GPUCanvasContextMethods, GPUExtent3D,
    GPUExtent3DDict, GPUObjectDescriptorBase, GPUTextureDescriptor, GPUTextureDimension,
};
use crate::dom::bindings::codegen::UnionTypes::HTMLCanvasElementOrOffscreenCanvas as RootedHTMLCanvasElementOrOffscreenCanvas;
use crate::dom::bindings::error::{Error, Fallible};
use crate::dom::bindings::root::{Dom, DomRoot, MutNullableDom};
use crate::dom::bindings::str::USVString;
use crate::dom::globalscope::GlobalScope;
use crate::dom::htmlcanvaselement::HTMLCanvasElement;

/// Number of reusable textures in the canvas swapchain ring.
/// Three slots safely cover 1 texture rendering on GPU, 1 texture downloading/presenting,
/// and 1 texture acquired by the next CPU frame without per-frame allocation or `DestroyTexture` stalls.
const SWAPCHAIN_RING_SIZE: usize = 3;

#[derive(Clone, Debug, PartialEq, MallocSizeOf)]
struct SwapchainKey {
    device: WebGPUDevice,
    width: u32,
    height: u32,
    format: GPUTextureFormat,
    usage: u32,
    view_formats: Vec<GPUTextureFormat>,
}

/// <https://gpuweb.github.io/gpuweb/#supported-context-formats>
fn supported_context_format(format: GPUTextureFormat) -> bool {
    // TODO: GPUTextureFormat::Rgba16float
    matches!(
        format,
        GPUTextureFormat::Bgra8unorm | GPUTextureFormat::Rgba8unorm
    )
}

#[derive(JSTraceable, MallocSizeOf)]
struct DroppableGPUCanvasContext {
    #[no_trace]
    context_id: WebGPUContextId,
    #[no_trace]
    channel: WebGPU,
}

impl Drop for DroppableGPUCanvasContext {
    fn drop(&mut self) {
        if let Err(error) = self.channel.0.send(WebGPURequest::DestroyContext {
            context_id: self.context_id,
        }) {
            warn!(
                "Failed to send DestroyContext({:?}): {error}",
                self.context_id,
            );
        }
    }
}

#[dom_struct]
pub(crate) struct GPUCanvasContext {
    reflector_: Reflector,
    /// <https://gpuweb.github.io/gpuweb/#dom-gpucanvascontext-canvas>
    canvas: HTMLCanvasElementOrOffscreenCanvas,
    /// <https://gpuweb.github.io/gpuweb/#dom-gpucanvascontext-configuration-slot>
    configuration: RefCell<Option<GPUCanvasConfiguration>>,
    /// <https://gpuweb.github.io/gpuweb/#dom-gpucanvascontext-texturedescriptor-slot>
    texture_descriptor: RefCell<Option<GPUTextureDescriptor>>,
    /// <https://gpuweb.github.io/gpuweb/#dom-gpucanvascontext-currenttexture-slot>
    current_texture: MutNullableDom<GPUTexture>,
    /// Reusable swapchain ring of up to [`SWAPCHAIN_RING_SIZE`] textures matching [`Self::swapchain_key`].
    swapchain_ring: DomRefCell<Vec<Dom<GPUTexture>>>,
    /// Configuration key corresponding to [`Self::swapchain_ring`].
    #[no_trace]
    swapchain_key: RefCell<Option<SwapchainKey>>,
    /// Next slot index in [`Self::swapchain_ring`] to acquire on the next frame.
    swapchain_next_slot: Cell<usize>,
    /// Set if image is cleared
    /// (usually done by [`GPUCanvasContext::replace_drawing_buffer`])
    cleared: Cell<bool>,
    droppable: DroppableGPUCanvasContext,
}

impl GPUCanvasContext {
    #[cfg_attr(crown, expect(crown::unrooted_must_root))]
    fn new_inherited(canvas: HTMLCanvasElementOrOffscreenCanvas, channel: WebGPU) -> Self {
        let (sender, receiver) = generic_channel::channel().unwrap();
        let size = canvas.size().cast().cast_unit();
        if let Err(error) = channel
            .0
            .send(WebGPURequest::CreateContext { size, sender })
        {
            warn!("Failed to send CreateContext ({error:?})");
        }
        let context_id = receiver.recv().unwrap();

        Self {
            reflector_: Reflector::new(),
            canvas,
            configuration: RefCell::new(None),
            texture_descriptor: RefCell::new(None),
            current_texture: MutNullableDom::default(),
            swapchain_ring: DomRefCell::new(Vec::new()),
            swapchain_key: RefCell::new(None),
            swapchain_next_slot: Cell::new(0),
            cleared: Cell::new(true),
            droppable: DroppableGPUCanvasContext {
                context_id,
                channel,
            },
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        canvas: &HTMLCanvasElement,
        channel: WebGPU,
    ) -> DomRoot<Self> {
        reflect_weak_referenceable_dom_object(
            cx,
            Rc::new(GPUCanvasContext::new_inherited(
                HTMLCanvasElementOrOffscreenCanvas::HTMLCanvasElement(Dom::from_ref(canvas)),
                channel,
            )),
            global,
        )
    }
}

// Abstract ops from spec
impl GPUCanvasContext {
    pub(crate) fn set_image_key(&self, image_key: ImageKey) {
        if let Err(error) = self.droppable.channel.0.send(WebGPURequest::SetImageKey {
            context_id: self.context_id(),
            image_key,
        }) {
            warn!(
                "Failed to send WebGPURequest::Present({:?}) ({error})",
                self.context_id()
            );
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#abstract-opdef-updating-the-rendering-of-a-webgpu-canvas>
    pub(crate) fn update_rendering(&self, canvas_epoch: Epoch) -> bool {
        // Present by updating the image in WebRender. This will copy the texture into
        // the presentation buffer and use it for presenting or send a cleared image to WebRender.
        if let Err(error) = self.droppable.channel.0.send(WebGPURequest::Present {
            context_id: self.context_id(),
            pending_texture: self.pending_texture(),
            size: self.size(),
            canvas_epoch,
        }) {
            warn!(
                "Failed to send WebGPURequest::Present({:?}) ({error})",
                self.context_id()
            );
        }

        // Release the current frame's swapchain texture without destroying it so the
        // 3-texture swapchain ring can reuse it on future frames without triggering
        // `DestroyTexture` -> `snatchable_lock.write()` stalls on the WGPU thread.
        self.current_texture.set(None);

        true
    }

    /// <https://gpuweb.github.io/gpuweb/#abstract-opdef-gputexturedescriptor-for-the-canvas-and-configuration>
    fn texture_descriptor_for_canvas_and_configuration(
        &self,
        configuration: &GPUCanvasConfiguration,
    ) -> GPUTextureDescriptor {
        let size = self.size();
        GPUTextureDescriptor {
            size: GPUExtent3D::GPUExtent3DDict(GPUExtent3DDict {
                width: size.width,
                height: size.height,
                depthOrArrayLayers: 1,
            }),
            format: configuration.format,
            // We need to add `COPY_SRC` so we can copy texture to presentation buffer
            // causes FAIL on webgpu:web_platform,canvas,configure:usage:*
            usage: configuration.usage | GPUTextureUsageConstants::COPY_SRC,
            viewFormats: configuration.viewFormats.clone(),
            // All other members set to their defaults.
            mipLevelCount: 1,
            sampleCount: 1,
            parent: GPUObjectDescriptorBase {
                label: USVString::default(),
            },
            dimension: GPUTextureDimension::_2d,
        }
    }

    fn swapchain_key(&self, configuration: &GPUCanvasConfiguration) -> SwapchainKey {
        let size = self.size();
        SwapchainKey {
            device: configuration.device.id(),
            width: size.width,
            height: size.height,
            format: configuration.format,
            usage: configuration.usage | GPUTextureUsageConstants::COPY_SRC,
            view_formats: configuration.viewFormats.clone(),
        }
    }

    fn destroy_swapchain_ring(&self) {
        let current = self.current_texture.take();
        let ring: Vec<DomRoot<GPUTexture>> = self
            .swapchain_ring
            .borrow_mut()
            .drain(..)
            .map(|tex| DomRoot::from_ref(&*tex))
            .collect();
        self.swapchain_key.borrow_mut().take();
        self.swapchain_next_slot.set(0);
        for tex in ring {
            if !tex.is_destroyed() {
                tex.Destroy();
            }
        }
        if let Some(current) = current && !current.is_destroyed() {
            current.Destroy();
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#abstract-opdef-replace-the-drawing-buffer>
    fn replace_drawing_buffer(&self) {
        // 1. Clear the current texture slot without destroying reusable ring textures
        // (callers that invalidate the configuration/size call `destroy_swapchain_ring`).
        self.current_texture.set(None);
        self.mark_as_dirty();
        // 2. Let configuration be context.[[configuration]].
        // 3. Set context.[[drawingBuffer]] to
        // a transparent black image of the same size as context.canvas
        self.cleared.set(true);
    }
}

// Internal helper methods
impl GPUCanvasContext {
    fn context_configuration(&self) -> Option<ContextConfiguration> {
        let configuration = self.configuration.borrow();
        let configuration = configuration.as_ref()?;
        Some(ContextConfiguration {
            device: configuration.device.id().0,
            queue: configuration.device.queue_id().0,
            format: match configuration.format {
                GPUTextureFormat::Bgra8unorm => ImageFormat::BGRA8,
                GPUTextureFormat::Rgba8unorm => ImageFormat::RGBA8,
                _ => unreachable!("Configure method should set valid texture format"),
            },
            is_opaque: matches!(configuration.alphaMode, GPUCanvasAlphaMode::Opaque),
            size: self.size(),
        })
    }

    fn pending_texture(&self) -> Option<PendingTexture> {
        self.current_texture.get().map(|texture| PendingTexture {
            texture: texture.id().0,
            configuration: self
                .context_configuration()
                .expect("Context should be configured if there is a texture."),
        })
    }
}

impl CanvasContext for GPUCanvasContext {
    type ID = WebGPUContextId;

    fn context_id(&self) -> WebGPUContextId {
        self.droppable.context_id
    }

    /// <https://gpuweb.github.io/gpuweb/#abstract-opdef-update-the-canvas-size>
    fn resize(&self) {
        self.destroy_swapchain_ring();
        // 1. Replace the drawing buffer of context.
        self.replace_drawing_buffer();
        // 2. Let configuration be context.[[configuration]]
        let configuration = self.configuration.borrow();
        // 3. If configuration is not null:
        if let Some(configuration) = configuration.as_ref() {
            // 3.1. Set context.[[textureDescriptor]] to the
            // GPUTextureDescriptor for the canvas and configuration(canvas, configuration).
            self.texture_descriptor.replace(Some(
                self.texture_descriptor_for_canvas_and_configuration(configuration),
            ));
        }
    }

    fn reset_bitmap(&self) {
        warn!("The GPUCanvasContext 'reset_bitmap' is not implemented yet");
    }

    /// <https://gpuweb.github.io/gpuweb/#ref-for-abstract-opdef-get-a-copy-of-the-image-contents-of-a-context%E2%91%A5>
    fn get_image_data(&self) -> Option<Snapshot> {
        // 1. Return a copy of the image contents of context.
        Some(if self.cleared.get() {
            Snapshot::cleared(self.size())
        } else {
            let (sender, receiver) = generic_channel::channel().unwrap();
            self.droppable
                .channel
                .0
                .send(WebGPURequest::GetImage {
                    context_id: self.context_id(),
                    // We need to read from the pending texture, if one exists.
                    pending_texture: self.pending_texture().map(Box::new),
                    sender,
                })
                .ok()?;
            receiver.recv().ok()?.to_owned()
        })
    }

    fn canvas(&self) -> Option<RootedHTMLCanvasElementOrOffscreenCanvas> {
        Some(RootedHTMLCanvasElementOrOffscreenCanvas::from(&self.canvas))
    }

    fn mark_as_dirty(&self) {
        self.canvas.mark_as_dirty();
    }
}

impl GPUCanvasContextMethods<crate::DomTypeHolder> for GPUCanvasContext {
    /// <https://gpuweb.github.io/gpuweb/#dom-gpucanvascontext-canvas>
    fn Canvas(&self) -> RootedHTMLCanvasElementOrOffscreenCanvas {
        RootedHTMLCanvasElementOrOffscreenCanvas::from(&self.canvas)
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucanvascontext-configure>
    fn Configure(&self, configuration: &GPUCanvasConfiguration) -> Fallible<()> {
        // 1. Let device be configuration.device
        let device = &configuration.device;

        // 6. Let descriptor be the GPUTextureDescriptor for the canvas and configuration.
        let descriptor = self.texture_descriptor_for_canvas_and_configuration(configuration);

        // 2. Validate texture format required features of configuration.format with device.[[device]].
        // 3. Validate texture format required features of each element of configuration.viewFormats with device.[[device]].
        let (mut wgpu_descriptor, _) =
            convert_texture_descriptor::<crate::DomTypeHolder>(&descriptor, device)?;
        wgpu_descriptor.label = Some(Cow::Borrowed(
            "dummy texture for texture descriptor validation",
        ));

        // 4. If Supported context formats does not contain configuration.format, throw a TypeError
        if !supported_context_format(configuration.format) {
            return Err(Error::Type(cformat!(
                "Unsupported context format: {:?}",
                configuration.format
            )));
        }

        // 5. If configuration.usage includes the TRANSIENT_ATTACHMENT bit, throw a TypeError.
        if configuration.usage & GPUTextureUsageConstants::TRANSIENT_ATTACHMENT != 0 {
            return Err(Error::Type(
                c"configuration.usage includes the TRANSIENT_ATTACHMENT bit".into(),
            ));
        }

        let new_key = self.swapchain_key(configuration);
        if self.swapchain_key.borrow().as_ref() != Some(&new_key) {
            self.destroy_swapchain_ring();
        }

        // 7. Let this.[[configuration]] to configuration.
        self.configuration.replace(Some(configuration.clone()));

        // 8. Set this.[[textureDescriptor]] to descriptor.
        self.texture_descriptor.replace(Some(descriptor));

        // 9. Replace the drawing buffer of this.
        self.replace_drawing_buffer();

        // 10. Issue the subsequent steps on the Device timeline of device.
        // 10.1. Validate texture descriptor
        self.droppable
            .channel
            .0
            .send(WebGPURequest::ValidateTextureDescriptor {
                device_id: device.id().0,
                descriptor: Box::new(wgpu_descriptor),
            })
            .expect("Failed to create WebGPU SwapChain");

        Ok(())
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucanvascontext-unconfigure>
    fn Unconfigure(&self) {
        // 1. Set this.[[configuration]] to null.
        self.configuration.take();
        // 2. Set this.[[textureDescriptor]] to null.
        self.texture_descriptor.take();
        // Destroy all swapchain ring textures on unconfigure.
        self.destroy_swapchain_ring();
        // 3. Replace the drawing buffer of this.
        self.replace_drawing_buffer();
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-getconfiguration>
    fn GetConfiguration(&self) -> Option<RootedTraceableBox<GPUCanvasConfiguration>> {
        self.configuration
            .borrow()
            .clone()
            .map(RootedTraceableBox::new)
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucanvascontext-getcurrenttexture>
    fn GetCurrentTexture(&self, cx: &mut JSContext) -> Fallible<DomRoot<GPUTexture>> {
        // 1. If this.[[configuration]] is null, throw an InvalidStateError and return.
        let configuration = self.configuration.borrow();
        let Some(configuration) = configuration.as_ref() else {
            return Err(Error::InvalidState(Some(
                "GPUCanvasContext is not configured".into(),
            )));
        };
        // 2. Assert this.[[textureDescriptor]] is not null.
        let texture_descriptor = self.texture_descriptor.borrow();
        let texture_descriptor = texture_descriptor.as_ref().unwrap();
        // 3. Let device be this.[[configuration]].device.
        let device = &configuration.device;
        let current_texture = if let Some(current_texture) = self.current_texture.get() {
            current_texture
        } else {
            // Acquire the next texture from the 3-texture swapchain ring for matching
            // `(device, size, format, usage, view_formats)`, lazily allocating up to
            // `SWAPCHAIN_RING_SIZE` textures on startup/resize/reconfigure.
            let key = self.swapchain_key(configuration);
            if self.swapchain_key.borrow().as_ref() != Some(&key) {
                self.destroy_swapchain_ring();
                *self.swapchain_key.borrow_mut() = Some(key);
            }

            let (slot, existing) = {
                let ring = self.swapchain_ring.borrow();
                let slot = if ring.len() < SWAPCHAIN_RING_SIZE {
                    ring.len()
                } else {
                    self.swapchain_next_slot.get() % SWAPCHAIN_RING_SIZE
                };
                let existing = ring
                    .get(slot)
                    .map(|tex| DomRoot::from_ref(&**tex))
                    .filter(|tex| !tex.is_destroyed());
                (slot, existing)
            };

            let current_texture = if let Some(tex) = existing {
                tex
            } else {
                let tex = device.CreateTexture(cx, texture_descriptor)?;
                let mut ring = self.swapchain_ring.borrow_mut();
                if slot < ring.len() {
                    ring[slot] = Dom::from_ref(&*tex);
                } else {
                    ring.push(Dom::from_ref(&*tex));
                }
                tex
            };

            self.swapchain_next_slot
                .set((slot + 1) % SWAPCHAIN_RING_SIZE);
            self.current_texture.set(Some(&current_texture));
            // Mark canvas dirty so `Document::update_the_rendering` presents this frame.
            self.mark_as_dirty();
            // The content of the texture is the content of the canvas.
            self.cleared.set(false);

            current_texture
        };
        // 6. Return this.[[currentTexture]].
        Ok(current_texture)
    }
}
