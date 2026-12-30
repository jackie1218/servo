/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::borrow::Cow;
use std::cell::{Cell, RefCell};

use dom_struct::dom_struct;
use js::context::{JSContext, NoGC};
use log::warn;
use malloc_size_of_derive::MallocSizeOf;
use script_bindings::DomTypes;
use script_bindings::cell::DomRefCell;
use script_bindings::codegen::GenericBindings::WebGPUBinding::{
    GPUCommandBufferDescriptor, GPUCommandEncoderDescriptor, GPUCommandEncoderMethods,
    GPUCommandEncoderWrap, GPUComputePassDescriptor, GPURenderPassDescriptor, GPUSize64,
    GPUTexelCopyBufferInfo, GPUTexelCopyTextureInfo,
};
use script_bindings::codegen::GenericUnionTypes::{
    GPUTextureOrGPUTextureView, RangeEnforcedUnsignedLongSequenceOrGPUExtent3DDict as GPUExtent3D,
};
use script_bindings::interfaces::PromiseHelpers;
use script_bindings::reflector::{DomGlobalGeneric, Reflector, reflect_dom_object_with_wrap};
use webgpu_traits::{
    CommandBufferDescriptor, CommandEncoderCommand, CommandEncoderDescriptor,
    ComputePassDescriptor, ComputePassEncoderCommand, DebugCommand,
    EncodeAndFinishCommandBufferRequest, EncodedEncoderOp, EncoderFinishStateError,
    Error as WebGPUError, Label, PassChannel, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPassEncoderCommand, WebGPU,
    WebGPUCommandBuffer, WebGPURequest,
};

use crate::JSTraceable;
use crate::dom::bindings::error::Fallible;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::USVString;
use crate::gpubindgroup::GPUBindGroup;
use crate::gpubuffer::GPUBuffer;
use crate::gpucommandbuffer::GPUCommandBuffer;
use crate::gpucomputepassencoder::GPUComputePassEncoder;
use crate::gpucomputepipeline::GPUComputePipeline;
use crate::gpuconvert::{
    WebGPUConvert, WebGPUTryConvert, convert_load_op, convert_texture_for_wgpu_with_cx,
};
use crate::gpuqueryset::GPUQuerySet;
use crate::gpurenderbundle::GPURenderBundle;
use crate::gpurenderpassencoder::GPURenderPassEncoder;
use crate::gpurenderpipeline::GPURenderPipeline;
use crate::gputexture::GPUTexture;
use crate::gputextureview::GPUTextureView;
use crate::traits::{Equivalence, WebGPUGlobalTrait, WebGPUPromise};

/// Fixed-size zero-allocation direct-mapped pointer cache used to filter duplicate
/// `retain_*` calls on hot render/compute pass bindings without heap allocation or rehashing.
///
/// Soundness: a direct-mapped cache can only produce false misses (causing a duplicate `Dom<T>`
/// push), never false hits, because slots store exact non-zero DOM addresses and are zeroed
/// whenever `retained_resources` is cleared.
const RETAIN_CACHE_BITS: u32 = 6;
const RETAIN_CACHE_LEN: usize = 1 << RETAIN_CACHE_BITS;
#[cfg(target_pointer_width = "64")]
const RETAIN_HASH_MUL: usize = 0x9e37_79b9_7f4a_7c15;
#[cfg(not(target_pointer_width = "64"))]
const RETAIN_HASH_MUL: usize = 0x9e37_79b9;

struct RetainedPtrCache([Cell<usize>; RETAIN_CACHE_LEN]);

impl Default for RetainedPtrCache {
    #[inline]
    fn default() -> Self {
        Self([const { Cell::new(0) }; RETAIN_CACHE_LEN])
    }
}

impl RetainedPtrCache {
    #[inline(always)]
    fn insert(&self, addr: usize) -> bool {
        let slot = ((addr >> 4).wrapping_mul(RETAIN_HASH_MUL)) >> (usize::BITS - RETAIN_CACHE_BITS);
        let entry = &self.0[slot & (RETAIN_CACHE_LEN - 1)];
        if entry.get() == addr {
            return false;
        }
        entry.set(addr);
        true
    }

    #[inline]
    fn clear(&self) {
        for slot in &self.0 {
            slot.set(0);
        }
    }
}

/// WebGPU command encoder state mirrored on the script thread so commands and
/// passes can be batched locally until `finish()` without losing validation semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, MallocSizeOf)]
enum EncoderState {
    /// Ready to record commands (WebGPU "open" state).
    Open,
    /// Locked by an active render or compute pass (WebGPU "locked" state).
    Locked,
    /// Invalidated by an encoder state error while open/locked; deferred until `finish()`.
    Invalid,
    /// `finish()` has already been called (WebGPU "ended" state).
    Ended,
}

/// Lifecycle state of a batched `GPURenderPassEncoder` or `GPUComputePassEncoder`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, MallocSizeOf)]
pub(crate) enum PassState {
    /// Opened while parent encoder was Open (validly locked it).
    Open,
    /// Opened while parent encoder was Locked (parent became Invalid).
    InvalidLocked,
    /// Opened while parent encoder was Ended (immediate Ended error on begin & end).
    InvalidEnded,
    /// Opened while parent encoder was already Invalid (deferred error on parent).
    InvalidParent,
    /// `end()` has already been called on this pass.
    Ended,
}

/// DOM resource references retained while commands are buffered in `GPUCommandEncoder`,
/// preventing GC from sending `Drop*` to `wgpu_thread` before `EncodeAndFinishCommandBuffer`.
#[derive(JSTraceable, MallocSizeOf)]
#[cfg_attr(crown, crown::unrooted_must_root_lint::must_root)]
enum RetainedWebGPUResource<D: DomTypes> {
    Buffer(Dom<GPUBuffer<D>>),
    Texture(Dom<GPUTexture<D>>),
    TextureView(Dom<GPUTextureView<D>>),
    BindGroup(Dom<GPUBindGroup<D>>),
    RenderPipeline(Dom<GPURenderPipeline<D>>),
    ComputePipeline(Dom<GPUComputePipeline<D>>),
    RenderBundle(Dom<GPURenderBundle<D>>),
    QuerySet(Dom<GPUQuerySet<D>>),
}

#[dom_struct]
pub struct GPUCommandEncoder<D: DomTypes> {
    reflector_: Reflector,
    #[no_trace]
    channel: WebGPU,
    label: DomRefCell<USVString>,
    device: Dom<D::GPUDevice>,
    #[no_trace]
    #[ignore_malloc_size_of = "External type"]
    encoder_descriptor: RefCell<CommandEncoderDescriptor<Label<'static>>>,
    #[no_trace]
    #[ignore_malloc_size_of = "External type"]
    ops: RefCell<Vec<EncodedEncoderOp>>,
    #[no_trace]
    state: Cell<EncoderState>,
    retained_resources: DomRefCell<Vec<RetainedWebGPUResource<D>>>,
    /// Raw DOM object addresses already present in `retained_resources`, avoiding duplicate
    /// GC-traced `Dom<T>` entries when the same buffers/bind groups/pipelines are bound
    /// thousands of times per encoder. Always cleared alongside `retained_resources`.
    #[no_trace]
    #[ignore_malloc_size_of = "Inline pointer deduplication cache"]
    retained_resource_ptrs: RetainedPtrCache,
}

impl<D: Equivalence> GPUCommandEncoder<D> {
    pub(crate) fn new_inherited(
        channel: WebGPU,
        device: &D::GPUDevice,
        encoder_descriptor: CommandEncoderDescriptor<Label<'static>>,
        label: USVString,
    ) -> Self {
        Self {
            reflector_: Reflector::new(),
            channel,
            label: DomRefCell::new(label),
            device: Dom::from_ref(device),
            encoder_descriptor: RefCell::new(encoder_descriptor),
            ops: RefCell::new(Vec::new()),
            state: Cell::new(EncoderState::Open),
            retained_resources: DomRefCell::new(Vec::new()),
            retained_resource_ptrs: RetainedPtrCache::default(),
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        global: &D::GlobalScope,
        channel: WebGPU,
        device: &D::GPUDevice,
        encoder_descriptor: CommandEncoderDescriptor<Label<'static>>,
        label: USVString,
    ) -> DomRoot<Self> {
        reflect_dom_object_with_wrap::<D, _, _>(
            cx,
            Box::new(GPUCommandEncoder::new_inherited(
                channel,
                device,
                encoder_descriptor,
                label,
            )),
            global,
            GPUCommandEncoderWrap::<D>,
        )
    }
}

impl<D> GPUCommandEncoder<D>
where
    D: Equivalence,
    <D::Promise as PromiseHelpers<D>>::StackRoot: WebGPUPromise<D>,
{
    /// <https://gpuweb.github.io/gpuweb/#dom-gpudevice-createcommandencoder>
    pub(crate) fn create(
        cx: &mut JSContext,
        device: &D::GPUDevice,
        descriptor: &GPUCommandEncoderDescriptor,
    ) -> DomRoot<GPUCommandEncoder<D>> {
        let encoder_descriptor = CommandEncoderDescriptor {
            label: (&descriptor.parent).convert(),
        };

        GPUCommandEncoder::new(
            cx,
            &*device.global_from_reflector(),
            device.channel(),
            device,
            encoder_descriptor,
            descriptor.parent.label.clone(),
        )
    }

    pub(crate) fn dispatch_validation_error(&self, message: &str) {
        if let Err(e) = self.channel.0.send(WebGPURequest::DispatchError {
            device_id: self.device.id().0,
            error: WebGPUError::Validation(message.to_owned()),
        }) {
            warn!("Failed to send WebGPURequest::DispatchError with {e:?}");
        }
    }

    fn clear_retained_resources(&self) {
        self.retained_resources.borrow_mut().clear();
        self.retained_resource_ptrs.clear();
    }

    #[inline(always)]
    fn mark_retained<T>(&self, resource: &T) -> bool {
        self.retained_resource_ptrs
            .insert(std::ptr::from_ref(resource) as usize)
    }

    fn invalidate_locked(&self) {
        self.state.set(EncoderState::Invalid);
        self.ops.borrow_mut().clear();
        self.clear_retained_resources();
    }

    fn begin_pass(&self) -> PassState {
        match self.state.get() {
            EncoderState::Open => {
                self.state.set(EncoderState::Locked);
                PassState::Open
            },
            EncoderState::Locked => {
                self.invalidate_locked();
                PassState::InvalidLocked
            },
            EncoderState::Ended => {
                self.dispatch_validation_error("Command encoding has already ended");
                PassState::InvalidEnded
            },
            EncoderState::Invalid => PassState::InvalidParent,
        }
    }

    pub(crate) fn end_render_pass(
        &self,
        pass_state: PassState,
        descriptor: Option<RenderPassDescriptor<'static>>,
        commands: Vec<RenderPassEncoderCommand>,
    ) {
        match pass_state {
            PassState::Ended | PassState::InvalidEnded => {
                self.dispatch_validation_error("Command encoding has already ended");
            },
            PassState::InvalidLocked => match self.state.get() {
                EncoderState::Ended => {
                    self.dispatch_validation_error("Command encoding has already ended");
                },
                _ => {
                    self.dispatch_validation_error(
                        "Command encoder is locked by a previously created render/compute pass",
                    );
                },
            },
            PassState::InvalidParent => {
                if self.state.get() == EncoderState::Ended {
                    self.dispatch_validation_error("Command encoding has already ended");
                }
            },
            PassState::Open => match self.state.get() {
                EncoderState::Locked => {
                    self.state.set(EncoderState::Open);
                    if let Some(descriptor) = descriptor {
                        self.ops.borrow_mut().push(EncodedEncoderOp::RenderPass {
                            descriptor,
                            commands,
                        });
                    }
                },
                EncoderState::Ended => {
                    self.dispatch_validation_error("Command encoding has already ended");
                },
                EncoderState::Invalid => {},
                EncoderState::Open => {
                    self.invalidate_locked();
                },
            },
        }
    }

    pub(crate) fn end_compute_pass(
        &self,
        pass_state: PassState,
        descriptor: Option<ComputePassDescriptor<'static>>,
        commands: Vec<ComputePassEncoderCommand>,
    ) {
        match pass_state {
            PassState::Ended | PassState::InvalidEnded => {
                self.dispatch_validation_error("Command encoding has already ended");
            },
            PassState::InvalidLocked => match self.state.get() {
                EncoderState::Ended => {
                    self.dispatch_validation_error("Command encoding has already ended");
                },
                _ => {
                    self.dispatch_validation_error(
                        "Command encoder is locked by a previously created render/compute pass",
                    );
                },
            },
            PassState::InvalidParent => {
                if self.state.get() == EncoderState::Ended {
                    self.dispatch_validation_error("Command encoding has already ended");
                }
            },
            PassState::Open => match self.state.get() {
                EncoderState::Locked => {
                    self.state.set(EncoderState::Open);
                    if let Some(descriptor) = descriptor {
                        self.ops.borrow_mut().push(EncodedEncoderOp::ComputePass {
                            descriptor,
                            commands,
                        });
                    }
                },
                EncoderState::Ended => {
                    self.dispatch_validation_error("Command encoding has already ended");
                },
                EncoderState::Invalid => {},
                EncoderState::Open => {
                    self.invalidate_locked();
                },
            },
        }
    }

    fn record_command(&self, command: CommandEncoderCommand<'static>) -> bool {
        match self.state.get() {
            EncoderState::Open => {
                self.ops
                    .borrow_mut()
                    .push(EncodedEncoderOp::Command(command));
                true
            },
            EncoderState::Locked => {
                self.invalidate_locked();
                false
            },
            EncoderState::Invalid => false,
            EncoderState::Ended => {
                self.dispatch_validation_error("Command encoding has already ended");
                false
            },
        }
    }

    pub(crate) fn retain_buffer(&self, buffer: &GPUBuffer<D>) {
        if self.mark_retained(buffer) {
            self.retained_resources
                .borrow_mut()
                .push(RetainedWebGPUResource::Buffer(Dom::from_ref(buffer)));
        }
    }

    pub(crate) fn retain_texture(&self, texture: &GPUTexture<D>) {
        if self.mark_retained(texture) {
            self.retained_resources
                .borrow_mut()
                .push(RetainedWebGPUResource::Texture(Dom::from_ref(texture)));
        }
    }

    pub(crate) fn retain_texture_view(&self, view: &GPUTextureView<D>) {
        if self.mark_retained(view) {
            self.retained_resources
                .borrow_mut()
                .push(RetainedWebGPUResource::TextureView(Dom::from_ref(view)));
        }
    }

    fn retain_texture_or_view(&self, texture_or_view: &GPUTextureOrGPUTextureView<D>) {
        match texture_or_view {
            GPUTextureOrGPUTextureView::GPUTextureView(view) => self.retain_texture_view(view),
            GPUTextureOrGPUTextureView::GPUTexture(texture) => self.retain_texture(texture),
        }
    }

    pub(crate) fn retain_bind_group(&self, bind_group: &GPUBindGroup<D>) {
        if self.mark_retained(bind_group) {
            self.retained_resources
                .borrow_mut()
                .push(RetainedWebGPUResource::BindGroup(Dom::from_ref(bind_group)));
        }
    }

    pub(crate) fn retain_render_pipeline(&self, pipeline: &GPURenderPipeline<D>) {
        if self.mark_retained(pipeline) {
            self.retained_resources
                .borrow_mut()
                .push(RetainedWebGPUResource::RenderPipeline(Dom::from_ref(
                    pipeline,
                )));
        }
    }

    pub(crate) fn retain_compute_pipeline(&self, pipeline: &GPUComputePipeline<D>) {
        if self.mark_retained(pipeline) {
            self.retained_resources
                .borrow_mut()
                .push(RetainedWebGPUResource::ComputePipeline(Dom::from_ref(
                    pipeline,
                )));
        }
    }

    pub(crate) fn retain_render_bundle(&self, bundle: &GPURenderBundle<D>) {
        if self.mark_retained(bundle) {
            self.retained_resources
                .borrow_mut()
                .push(RetainedWebGPUResource::RenderBundle(Dom::from_ref(bundle)));
        }
    }

    pub(crate) fn retain_query_set(&self, query_set: &GPUQuerySet<D>) {
        if self.mark_retained(query_set) {
            self.retained_resources
                .borrow_mut()
                .push(RetainedWebGPUResource::QuerySet(Dom::from_ref(query_set)));
        }
    }
}

impl<D> GPUCommandEncoderMethods<D> for GPUCommandEncoder<D>
where
    D: Equivalence,
    <D::Promise as PromiseHelpers<D>>::StackRoot: WebGPUPromise<D>,
{
    /// <https://gpuweb.github.io/gpuweb/#dom-gpuobjectbase-label>
    fn Label(&self) -> USVString {
        self.label.borrow().clone()
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpuobjectbase-label>
    fn SetLabel(&self, no_gc: &NoGC, value: USVString) {
        *self.label.safe_borrow_mut(no_gc) = value;
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucommandencoder-begincomputepass>
    fn BeginComputePass(
        &self,
        cx: &mut JSContext,
        descriptor: &GPUComputePassDescriptor<D>,
    ) -> DomRoot<GPUComputePassEncoder<D>> {
        let pass_state = self.begin_pass();
        let desc = if pass_state == PassState::Open {
            if let Some(ts) = &descriptor.timestampWrites {
                self.retain_query_set(&ts.querySet);
            }
            Some(ComputePassDescriptor {
                label: (&descriptor.parent).convert(),
                timestamp_writes: descriptor
                    .timestampWrites
                    .as_ref()
                    .map(WebGPUConvert::convert),
            })
        } else {
            None
        };

        GPUComputePassEncoder::new(
            cx,
            &*self.global_from_reflector(),
            self,
            desc,
            pass_state,
            descriptor.parent.label.clone(),
        )
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucommandencoder-beginrenderpass>
    fn BeginRenderPass(
        &self,
        cx: &mut JSContext,
        descriptor: &GPURenderPassDescriptor<D>,
    ) -> Fallible<DomRoot<GPURenderPassEncoder<D>>> {
        let depth_stencil_attachment =
            descriptor
                .depthStencilAttachment
                .as_ref()
                .map(|ds| RenderPassDepthStencilAttachment {
                    depth: PassChannel {
                        load_op: ds
                            .depthLoadOp
                            .as_ref()
                            .map(|l| convert_load_op(l, ds.depthClearValue.map(|v| *v).convert()))
                            .convert(),
                        store_op: ds
                            .depthStoreOp
                            .as_ref()
                            .map(WebGPUConvert::convert)
                            .convert(),
                        read_only: ds.depthReadOnly,
                    },
                    stencil: PassChannel {
                        load_op: ds
                            .stencilLoadOp
                            .as_ref()
                            .map(|l| convert_load_op(l, Some(ds.stencilClearValue).convert()))
                            .convert(),
                        store_op: ds
                            .stencilStoreOp
                            .as_ref()
                            .map(WebGPUConvert::convert)
                            .convert(),
                        read_only: ds.stencilReadOnly,
                    },
                    view: convert_texture_for_wgpu_with_cx(cx, &ds.view).0,
                });

        let color_attachments = descriptor
            .colorAttachments
            .iter()
            .map(|color| -> Fallible<_> {
                Ok(Some(RenderPassColorAttachment {
                    resolve_target: color
                        .resolveTarget
                        .as_ref()
                        .map(|t| convert_texture_for_wgpu_with_cx(cx, t).0),
                    load_op: convert_load_op(
                        &color.loadOp,
                        color
                            .clearValue
                            .as_ref()
                            .map(|color| (color).try_convert())
                            .transpose()?
                            .unwrap_or_default(),
                    ),
                    store_op: color.storeOp.convert(),
                    view: convert_texture_for_wgpu_with_cx(cx, &color.view).0,
                    depth_slice: None.convert(),
                }))
            })
            .collect::<Fallible<Vec<_>>>()?;

        let pass_state = self.begin_pass();
        let desc = if pass_state == PassState::Open {
            if let Some(ds) = &descriptor.depthStencilAttachment {
                self.retain_texture_or_view(&ds.view);
            }
            for color in &descriptor.colorAttachments {
                self.retain_texture_or_view(&color.view);
                if let Some(resolve_target) = &color.resolveTarget {
                    self.retain_texture_or_view(resolve_target);
                }
            }
            if let Some(ts) = &descriptor.timestampWrites {
                self.retain_query_set(&ts.querySet);
            }
            if let Some(qs) = &descriptor.occlusionQuerySet {
                self.retain_query_set(qs);
            }
            Some(RenderPassDescriptor {
                label: (&descriptor.parent).convert(),
                depth_stencil_attachment,
                color_attachments: Cow::Owned(color_attachments),
                timestamp_writes: descriptor
                    .timestampWrites
                    .as_ref()
                    .map(WebGPUConvert::convert),
                occlusion_query_set: descriptor.occlusionQuerySet.as_ref().map(|qs| qs.id().0),
            })
        } else {
            None
        };

        Ok(GPURenderPassEncoder::new(
            cx,
            &*self.global_from_reflector(),
            self,
            desc,
            pass_state,
            descriptor.parent.label.clone(),
        ))
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucommandencoder-copybuffertobuffer>
    fn CopyBufferToBuffer(
        &self,
        source: &GPUBuffer<D>,
        source_offset: GPUSize64,
        destination: &GPUBuffer<D>,
        destination_offset: GPUSize64,
        size: Option<GPUSize64>,
    ) {
        if self.record_command(CommandEncoderCommand::CopyBufferToBuffer {
            source: source.id().0,
            source_offset,
            destination: destination.id().0,
            destination_offset,
            size,
        }) {
            self.retain_buffer(source);
            self.retain_buffer(destination);
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucommandencoder-copybuffertotexture>
    fn CopyBufferToTexture(
        &self,
        source: &GPUTexelCopyBufferInfo<D>,
        destination: &GPUTexelCopyTextureInfo<D>,
        copy_size: GPUExtent3D,
    ) -> Fallible<()> {
        let command = CommandEncoderCommand::CopyBufferToTexture {
            source: source.convert(),
            destination: destination.try_convert()?,
            copy_size: (&copy_size).try_convert()?,
        };
        if self.record_command(command) {
            self.retain_buffer(&source.buffer);
            self.retain_texture(&destination.texture);
        }

        Ok(())
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucommandencoder-copybuffertotexture>
    fn CopyTextureToBuffer(
        &self,
        source: &GPUTexelCopyTextureInfo<D>,
        destination: &GPUTexelCopyBufferInfo<D>,
        copy_size: GPUExtent3D,
    ) -> Fallible<()> {
        let command = CommandEncoderCommand::CopyTextureToBuffer {
            source: source.try_convert()?,
            destination: destination.convert(),
            copy_size: (&copy_size).try_convert()?,
        };
        if self.record_command(command) {
            self.retain_texture(&source.texture);
            self.retain_buffer(&destination.buffer);
        }

        Ok(())
    }

    /// <https://gpuweb.github.io/gpuweb/#GPUCommandEncoder-copyTextureToTexture>
    fn CopyTextureToTexture(
        &self,
        source: &GPUTexelCopyTextureInfo<D>,
        destination: &GPUTexelCopyTextureInfo<D>,
        copy_size: GPUExtent3D,
    ) -> Fallible<()> {
        let command = CommandEncoderCommand::CopyTextureToTexture {
            source: source.try_convert()?,
            destination: destination.try_convert()?,
            copy_size: (&copy_size).try_convert()?,
        };
        if self.record_command(command) {
            self.retain_texture(&source.texture);
            self.retain_texture(&destination.texture);
        }

        Ok(())
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucommandencoder-finish>
    fn Finish(
        &self,
        cx: &mut JSContext,
        descriptor: &GPUCommandBufferDescriptor,
    ) -> DomRoot<GPUCommandBuffer<D>> {
        let command_buffer_id = self
            .global_from_reflector()
            .global_wgpu_id_hub()
            .create_command_buffer_id();

        let prev_state = self.state.replace(EncoderState::Ended);
        let (ops, state_error) = match prev_state {
            EncoderState::Open => (std::mem::take(&mut *self.ops.borrow_mut()), None),
            EncoderState::Locked | EncoderState::Invalid => {
                self.ops.borrow_mut().clear();
                (Vec::new(), Some(EncoderFinishStateError::Locked))
            },
            EncoderState::Ended => {
                self.ops.borrow_mut().clear();
                (Vec::new(), Some(EncoderFinishStateError::Ended))
            },
        };
        let encoder_descriptor = self.encoder_descriptor.borrow().clone();

        if let Err(error) = self
            .channel
            .0
            .send(WebGPURequest::EncodeAndFinishCommandBuffer(Box::new(
                EncodeAndFinishCommandBufferRequest {
                    device_id: self.device.id().0,
                    encoder_descriptor,
                    ops,
                    finish_descriptor: CommandBufferDescriptor {
                        label: (&descriptor.parent).convert(),
                    },
                    command_buffer_id,
                    state_error,
                },
            )))
        {
            warn!("Failed to send WebGPURequest::EncodeAndFinishCommandBuffer {error:?}");
        }

        // Safe to release retained DOM references now: `EncodeAndFinishCommandBuffer`
        // is already enqueued ahead of any subsequent GC `Drop*` messages on `self.channel`.
        self.clear_retained_resources();

        let buffer = WebGPUCommandBuffer(command_buffer_id);
        GPUCommandBuffer::new(
            cx,
            &*self.global_from_reflector(),
            self.channel.clone(),
            buffer,
            descriptor.parent.label.clone(),
        )
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpudebugcommandsmixin-pushdebuggroup>
    fn PushDebugGroup(&self, group_label: USVString) {
        self.record_command(CommandEncoderCommand::DebugCommand(
            DebugCommand::PushDebugGroup(group_label.to_string()),
        ));
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpudebugcommandsmixin-popdebuggroup>
    fn PopDebugGroup(&self) {
        self.record_command(CommandEncoderCommand::DebugCommand(
            DebugCommand::PopDebugGroup,
        ));
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpudebugcommandsmixin-insertdebugmarker>
    fn InsertDebugMarker(&self, marker_label: USVString) {
        self.record_command(CommandEncoderCommand::DebugCommand(
            DebugCommand::InsertDebugMarker(marker_label.to_string()),
        ));
    }

    fn ResolveQuerySet(
        &self,
        query_set: &GPUQuerySet<D>,
        first_query: u32,
        query_count: u32,
        destination: &GPUBuffer<D>,
        destination_offset: u64,
    ) {
        if self.record_command(CommandEncoderCommand::ResolveQuerySet {
            query_set: query_set.id().0,
            first_query,
            query_count,
            destination: destination.id().0,
            destination_offset,
        }) {
            self.retain_query_set(query_set);
            self.retain_buffer(destination);
        }
    }
}
