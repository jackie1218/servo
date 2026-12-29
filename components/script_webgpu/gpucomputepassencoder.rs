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
    GPUComputePassEncoderMethods, GPUComputePassEncoderWrap,
};
use script_bindings::error::{Error, Fallible};
use script_bindings::interfaces::PromiseHelpers;
use script_bindings::reflector::{Reflector, reflect_dom_object_with_wrap};
use webgpu_traits::{ComputePassDescriptor, ComputePassEncoderCommand, DebugCommand};

use crate::JSTraceable;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::USVString;
use crate::gpubindgroup::GPUBindGroup;
use crate::gpubuffer::GPUBuffer;
use crate::gpucommandencoder::{GPUCommandEncoder, PassState};
use crate::gpucomputepipeline::GPUComputePipeline;
use crate::traits::{Equivalence, WebGPUPromise};

/// Initial command buffer capacity for open compute passes to avoid repeated `Vec` growth.
const INITIAL_COMPUTE_PASS_COMMANDS_CAPACITY: usize = 16;

#[dom_struct]
pub struct GPUComputePassEncoder<D: DomTypes> {
    reflector_: Reflector,
    label: DomRefCell<USVString>,
    command_encoder: Dom<GPUCommandEncoder<D>>,
    #[no_trace]
    #[ignore_malloc_size_of = "External type"]
    descriptor: RefCell<Option<ComputePassDescriptor<'static>>>,
    #[no_trace]
    #[ignore_malloc_size_of = "External type"]
    commands: RefCell<Vec<ComputePassEncoderCommand>>,
    #[no_trace]
    state: Cell<PassState>,
}

impl<D> GPUComputePassEncoder<D>
where
    D: Equivalence,
    <D::Promise as PromiseHelpers<D>>::StackRoot: WebGPUPromise<D>,
{
    fn new_inherited(
        parent: &GPUCommandEncoder<D>,
        descriptor: Option<ComputePassDescriptor<'static>>,
        state: PassState,
        label: USVString,
    ) -> Self {
        let commands = if state == PassState::Open {
            Vec::with_capacity(INITIAL_COMPUTE_PASS_COMMANDS_CAPACITY)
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
        descriptor: Option<ComputePassDescriptor<'static>>,
        state: PassState,
        label: USVString,
    ) -> DomRoot<Self> {
        reflect_dom_object_with_wrap::<D, _, _>(
            cx,
            Box::new(GPUComputePassEncoder::new_inherited(
                parent, descriptor, state, label,
            )),
            global,
            GPUComputePassEncoderWrap::<D>,
        )
    }

    fn send_command(&self, command: ComputePassEncoderCommand) -> bool {
        match self.state.get() {
            PassState::Open => {
                self.commands.borrow_mut().push(command);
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
        if self.send_command(ComputePassEncoderCommand::BindingCommand(
            webgpu_traits::BindingCommand::SetBindGroup {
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

impl<D> GPUComputePassEncoderMethods<D> for GPUComputePassEncoder<D>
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

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucomputepassencoder-dispatchworkgroups>
    fn DispatchWorkgroups(&self, x: u32, y: u32, z: u32) {
        self.send_command(ComputePassEncoderCommand::DispatchWorkgroups {
            workgroup_count_x: x,
            workgroup_count_y: y,
            workgroup_count_z: z,
        });
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucomputepassencoder-dispatchworkgroupsindirect>
    fn DispatchWorkgroupsIndirect(&self, buffer: &GPUBuffer<D>, offset: u64) {
        if self.send_command(ComputePassEncoderCommand::DispatchWorkgroupsIndirect {
            indirect_buffer: buffer.id().0,
            indirect_offset: offset,
        }) {
            self.command_encoder.retain_buffer(buffer);
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpurenderpassencoder-endpass>
    fn End(&self) {
        let prev_state = self.state.replace(PassState::Ended);
        let descriptor = self.descriptor.borrow_mut().take();
        let commands = std::mem::take(&mut *self.commands.borrow_mut());
        self.command_encoder
            .end_compute_pass(prev_state, descriptor, commands);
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

    /// <https://gpuweb.github.io/gpuweb/#dom-gpucomputepassencoder-setpipeline>
    fn SetPipeline(&self, pipeline: &GPUComputePipeline<D>) {
        if self.send_command(ComputePassEncoderCommand::SetPipeline(pipeline.id().0)) {
            self.command_encoder.retain_compute_pipeline(pipeline);
        }
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpudebugcommandsmixin-pushdebuggroup>
    fn PushDebugGroup(&self, group_label: USVString) {
        self.send_command(ComputePassEncoderCommand::DebugCommand(
            DebugCommand::PushDebugGroup(group_label.to_string()),
        ));
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpudebugcommandsmixin-popdebuggroup>
    fn PopDebugGroup(&self) {
        self.send_command(ComputePassEncoderCommand::DebugCommand(
            DebugCommand::PopDebugGroup,
        ));
    }

    /// <https://gpuweb.github.io/gpuweb/#dom-gpudebugcommandsmixin-insertdebugmarker>
    fn InsertDebugMarker(&self, marker_label: USVString) {
        self.send_command(ComputePassEncoderCommand::DebugCommand(
            DebugCommand::InsertDebugMarker(marker_label.to_string()),
        ));
    }
}
