/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::{Cell, RefCell};

use dom_struct::dom_struct;
use js::context::{JSContext, NoGC};
use js::gc::CustomAutoRooterGuard;
use js::typedarray;
use malloc_size_of_derive::MallocSizeOf;
use script_bindings::DomTypes;
use script_bindings::cell::DomRefCell;
use script_bindings::codegen::GenericBindings::WebGPUBinding::{
    GPUIndexFormat, GPURenderPassEncoderMethods, GPURenderPassEncoderWrap, GPUSize64,
};
use script_bindings::codegen::GenericUnionTypes::DoubleSequenceOrGPUColorDict as GPUColor;
use script_bindings::error::{Error, Fallible};
use script_bindings::interfaces::PromiseHelpers;
use script_bindings::reflector::{Reflector, reflect_dom_object_with_wrap};
use script_bindings::root::DomRoot;
use webgpu_traits::{
    BindingCommand, DebugCommand, IndexFormat, RenderCommand, RenderPassDescriptor,
    RenderPassEncoderCommand,
};

use crate::JSTraceable;
use crate::dom::bindings::num::Finite;
use crate::dom::bindings::root::Dom;
use crate::dom::bindings::str::USVString;
use crate::gpubindgroup::GPUBindGroup;
use crate::gpubuffer::GPUBuffer;
use crate::gpucommandencoder::{GPUCommandEncoder, PassState};
use crate::gpuconvert::WebGPUTryConvert;
use crate::gpurenderbundle::GPURenderBundle;
use crate::gpurenderpipeline::GPURenderPipeline;
use crate::traits::{Equivalence, WebGPUPromise};

/// Initial command buffer capacity for open render passes to avoid repeated `Vec` growth.
const INITIAL_RENDER_PASS_COMMANDS_CAPACITY: usize = 64;

#[dom_struct]
pub struct GPURenderPassEncoder<D: DomTypes> {
    reflector_: Reflector,
    label: DomRefCell<USVString>,
    command_encoder: Dom<GPUCommandEncoder<D>>,
    #[no_trace]
    #[ignore_malloc_size_of = "External type"]
    descriptor: RefCell<Option<RenderPassDescriptor<'static>>>,
    #[no_trace]
    #[ignore_malloc_size_of = "External type"]
    commands: RefCell<Vec<RenderPassEncoderCommand>>,
    #[no_trace]
    state: Cell<PassState>,
}

impl<D> GPURenderPassEncoder<D>
where
    D: Equivalence,
    <D::Promise as PromiseHelpers<D>>::StackRoot: WebGPUPromise<D>,
{
    fn new_inherited(
        parent: &GPUCommandEncoder<D>,
        descriptor: Option<RenderPassDescriptor<'static>>,
        state: PassState,
        label: USVString,
    ) -> Self {
        let commands = if state == PassState::Open {
            Vec::with_capacity(INITIAL_RENDER_PASS_COMMANDS_CAPACITY)
        } else {
            Vec::new()
        };
        Self {
            reflector_: Reflector::new(),
            label: DomRefCell::new(label),
            command_encoder: Dom::from_ref(parent),
            descriptor: RefCell::new(descriptor),
            commands: RefCell::new(commands),
            state: Cell::new(state),
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        global: &D::GlobalScope,
        parent: &GPUCommandEncoder<D>,
        descriptor: Option<RenderPassDescriptor<'static>>,
        state: PassState,
        label: USVString,
    ) -> DomRoot<Self> {
        reflect_dom_object_with_wrap::<D, _, _>(
            cx,
            Box::new(GPURenderPassEncoder::new_inherited(
                parent, descriptor, state, label,
            )),
            global,
            GPURenderPassEncoderWrap::<D>,
        )
    }

    fn send_render_command(&self, render_command: RenderPassEncoderCommand) -> bool {
        match self.state.get() {
            PassState::Open => {
                self.commands.borrow_mut().push(render_command);
                true
            },
            PassState::Ended => {
                // Preserve spec validation errors for commands recorded after `end()`.
                self.command_encoder
                    .dispatch_validation_error("Command encoding has already ended");
                false
            },
            PassState::InvalidLocked | PassState::InvalidEnded | PassState::InvalidParent => false,
        }
    }

    fn record_set_bind_group(
        &self,
        index: u32,
        bind_group: Option<&GPUBindGroup<D>>,
        dynamic_offsets: Vec<u32>,
    ) {
        if self.send_render_command(RenderPassEncoderCommand::BindingCommand(
            BindingCommand::SetBindGroup {
                index,
                bind_group: bind_group.map(|bg| bg.id().0),
                dynamic_offsets,
            },
        )) && let Some(bind_group) = bind_group
        {
            self.command_encoder.retain_bind_group(bind_group);
        }
    }
}

impl<D> GPURenderPassEncoderMethods<D> for GPURenderPassEncoder<D>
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

    /// <https://gpuweb.github.io/gpuweb/#dom-gpuprogrammablepassencoder-setbindgroup>
    fn SetBindGroup(
        &self,
        index: u32,
        bind_group: Option<&GPUBindGroup<D>>,
        offsets: Vec<u32>,
    ) -> Fallible<()> {
        self.record_set_bind_group(index, bind_group, offsets);
        Ok(())
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpuprogrammablepassencoder-setbindgroup>
    fn SetBindGroup_(
        &self,
        index: u32,
        bind_group: Option<&GPUBindGroup<D>>,
        dynamic_offsets_data: CustomAutoRooterGuard<typedarray::Uint32Array>,
        dynamic_offsets_data_start: u64,
        dynamic_offsets_data_length: u32,
    ) -> Fallible<()> {
        // SAFETY: No JS runs while `slice` is borrowed; we immediately copy the subslice
        // into an owned `Vec<u32>`.
        #[expect(deprecated)]
        let slice = unsafe { dynamic_offsets_data.as_slice() }.unwrap_or(&[]);
        let data_len = slice.len() as u64;
        let end = dynamic_offsets_data_start
            .checked_add(u64::from(dynamic_offsets_data_length))
            .ok_or_else(|| {
                Error::Range(
                    c"dynamicOffsetsDataStart + dynamicOffsetsDataLength overflow".to_owned(),
                )
            })?;
        if dynamic_offsets_data_start > data_len || end > data_len {
            return Err(Error::Range(
                c"dynamicOffsetsDataStart + dynamicOffsetsDataLength exceeds dynamicOffsetsData length"
                    .to_owned(),
            ));
        }
        let offsets = slice[dynamic_offsets_data_start as usize..end as usize].to_vec();
        self.record_set_bind_group(index, bind_group, offsets);
        Ok(())
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderpassencoder-setviewport>
    fn SetViewport(
        &self,
        x: Finite<f32>,
        y: Finite<f32>,
        width: Finite<f32>,
        height: Finite<f32>,
        min_depth: Finite<f32>,
        max_depth: Finite<f32>,
    ) {
        self.send_render_command(RenderPassEncoderCommand::SetViewport {
            x: *x,
            y: *y,
            width: *width,
            height: *height,
            min_depth: *min_depth,
            max_depth: *max_depth,
        });
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderpassencoder-setscissorrect>
    fn SetScissorRect(&self, x: u32, y: u32, width: u32, height: u32) {
        self.send_render_command(RenderPassEncoderCommand::SetScissorRect {
            x,
            y,
            width,
            height,
        });
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderpassencoder-setblendcolor>
    fn SetBlendConstant(&self, color: GPUColor) -> Fallible<()> {
        self.send_render_command(RenderPassEncoderCommand::SetBlendConstant(
            (&color).try_convert()?,
        ));
        Ok(())
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderpassencoder-setstencilreference>
    fn SetStencilReference(&self, reference: u32) {
        self.send_render_command(RenderPassEncoderCommand::SetStencilReference(reference));
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderpassencoder-beginocclusionquery>
    fn BeginOcclusionQuery(&self, query_index: u32) {
        self.send_render_command(RenderPassEncoderCommand::BeginOcclusionQuery(query_index));
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderpassencoder-endocclusionquery>
    fn EndOcclusionQuery(&self) {
        self.send_render_command(RenderPassEncoderCommand::EndOcclusionQuery);
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderpassencoder-end>
    fn End(&self) {
        let prev_state = self.state.replace(PassState::Ended);
        let descriptor = self.descriptor.borrow_mut().take();
        let commands = std::mem::take(&mut *self.commands.borrow_mut());
        self.command_encoder
            .end_render_pass(prev_state, descriptor, commands);
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderencoderbase-setpipeline>
    fn SetPipeline(&self, pipeline: &GPURenderPipeline<D>) {
        if self.send_render_command(RenderPassEncoderCommand::RenderCommand(
            RenderCommand::SetPipeline(pipeline.id().0),
        )) {
            self.command_encoder.retain_render_pipeline(pipeline);
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurendercommandsmixin-setindexbuffer>
    fn SetIndexBuffer(
        &self,
        buffer: &GPUBuffer<D>,
        index_format: GPUIndexFormat,
        offset: u64,
        size: Option<GPUSize64>,
    ) {
        if self.send_render_command(RenderPassEncoderCommand::RenderCommand(
            RenderCommand::SetIndexBuffer {
                buffer: buffer.id().0,
                index_format: match index_format {
                    GPUIndexFormat::Uint16 => IndexFormat::Uint16,
                    GPUIndexFormat::Uint32 => IndexFormat::Uint32,
                },
                offset,
                size,
            },
        )) {
            self.command_encoder.retain_buffer(buffer);
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderencoderbase-setvertexbuffer>
    fn SetVertexBuffer(
        &self,
        slot: u32,
        buffer: Option<&GPUBuffer<D>>,
        offset: u64,
        size: Option<GPUSize64>,
    ) {
        if self.send_render_command(RenderPassEncoderCommand::RenderCommand(
            RenderCommand::SetVertexBuffer {
                slot,
                buffer: buffer.map(|b| b.id().0),
                offset,
                size,
            },
        )) && let Some(buffer) = buffer
        {
            self.command_encoder.retain_buffer(buffer);
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderencoderbase-draw>
    fn Draw(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32) {
        self.send_render_command(RenderPassEncoderCommand::RenderCommand(
            RenderCommand::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            },
        ));
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderencoderbase-drawindexed>
    fn DrawIndexed(
        &self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) {
        self.send_render_command(RenderPassEncoderCommand::RenderCommand(
            RenderCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            },
        ));
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderencoderbase-drawindirect>
    fn DrawIndirect(&self, buffer: &GPUBuffer<D>, offset: u64) {
        if self.send_render_command(RenderPassEncoderCommand::RenderCommand(
            RenderCommand::DrawIndirect {
                indirect_buffer: buffer.id().0,
                indirect_offset: offset,
            },
        )) {
            self.command_encoder.retain_buffer(buffer);
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderencoderbase-drawindexedindirect>
    fn DrawIndexedIndirect(&self, buffer: &GPUBuffer<D>, offset: u64) {
        if self.send_render_command(RenderPassEncoderCommand::RenderCommand(
            RenderCommand::DrawIndexedIndirect {
                indirect_buffer: buffer.id().0,
                indirect_offset: offset,
            },
        )) {
            self.command_encoder.retain_buffer(buffer);
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderpassencoder-executebundles>
    fn ExecuteBundles(&self, bundles: Vec<DomRoot<GPURenderBundle<D>>>) {
        let bundle_ids: Vec<_> = bundles.iter().map(|b| b.id().0).collect();
        if self.send_render_command(RenderPassEncoderCommand::ExecuteBundles(bundle_ids)) {
            for bundle in &bundles {
                self.command_encoder.retain_render_bundle(bundle);
            }
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpudebugcommandsmixin-pushdebuggroup>
    fn PushDebugGroup(&self, group_label: USVString) {
        self.send_render_command(RenderPassEncoderCommand::DebugCommand(
            DebugCommand::PushDebugGroup(group_label.to_string()),
        ));
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpudebugcommandsmixin-popdebuggroup>
    fn PopDebugGroup(&self) {
        self.send_render_command(RenderPassEncoderCommand::DebugCommand(
            DebugCommand::PopDebugGroup,
        ));
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpudebugcommandsmixin-insertdebugmarker>
    fn InsertDebugMarker(&self, marker_label: USVString) {
        self.send_render_command(RenderPassEncoderCommand::DebugCommand(
            DebugCommand::InsertDebugMarker(marker_label.to_string()),
        ));
    }
}
