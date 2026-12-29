/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Data and main loop of WebGPU thread.

use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

use log::{info, warn};
use paint_api::{CrossProcessPaintApi, WebRenderExternalImageIdManager, WebRenderImageHandlerType};
use rustc_hash::FxHashMap;
use servo_base::generic_channel::{
    GenericCallback, GenericReceiver, GenericSender, GenericSharedMemory, TryReceiveError,
};
use servo_base::id::PipelineId;
use servo_config::pref;
use webgpu_traits::id::DeviceId;
use webgpu_traits::{
    Adapter, BindingCommand, BufferAddress, BufferMapAsyncRequest, BufferUpdate,
    CommandEncoderCommand, CompilationInfo, ComputePassDescriptor, ComputePassEncoderCommand,
    ComputePipelineDescriptor, CopyExternalImageToTextureRequest, DebugCommand,
    EncodeAndFinishCommandBufferRequest, EncodedEncoderOp, EncoderFinishStateError, Error,
    Extent3d, FfiOption, HostMap, Mapping, Origin3d, Pipeline, PipelineError, RenderCommand,
    RenderPassDescriptor, RenderPassEncoderCommand, RenderPipelineDescriptor,
    TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect, TextureDescriptor,
    TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor, WebGPU, WebGPUAdapter,
    WebGPUComputePipelineResponse, WebGPUContextId, WebGPUDevice, WebGPUMsg, WebGPUQueue,
    WebGPURenderPipelineResponse, WebGPURequest, WriteBufferData, WriteTextureRequest, id,
};
use webrender_api::ExternalImageId;
use wgpu_core::LabelHelpers;
use wgpu_core::command::{
    CommandBuffer, CommandEncoder, ComputePassDescriptor as CoreComputePassDescriptor,
    PassChannel as CorePassChannel, PassTimestampWrites as CorePassTimestampWrites,
    RenderPassColorAttachment as CoreRenderPassColorAttachment,
    RenderPassDepthStencilAttachment as CoreRenderPassDepthStencilAttachment,
    ResolvedRenderPassDescriptor,
};
use wgpu_core::device::Device;
use wgpu_core::device::queue::QueueBatchOp;
use wgpu_core::pipeline::{
    ComputePipeline, ComputePipelineDescriptor as CoreComputePipelineDescriptor,
    CreatePipelineError, FragmentState as CoreFragmentState,
    ProgrammableStageDescriptor as CoreProgrammableStageDescriptor, RenderPipeline,
    RenderPipelineVertexProcessor, ResolvedGeneralRenderPipelineDescriptor,
    VertexBufferLayout as CoreVertexBufferLayout, VertexState as CoreVertexState,
};
use wgpu_core::resource::{Buffer, BufferAccessResult};
use wgpu_core_remote::global::Global;
use wgpu_core_remote::map_buffer_access_error;
use wgpu_types::error::{ErrorType, WebGpuError};
use wgpu_types::{
    CompilationMessage, ExternalTextureDescriptor, ExternalTextureFormat,
    ExternalTextureTransferFunction, InstanceDescriptor,
};

use crate::canvas_context::WebGpuExternalImageMap;
use crate::poll_thread::Poller;

/// Upper bound on consecutive same-queue `Submit` requests coalesced into one
/// `Queue::submit_batch` call, preventing unbounded latency under runaway loops.
const MAX_COALESCED_SUBMITS: usize = 64;

/// Maximum number of persistent worker threads spawned for parallel
/// `createRenderPipelineAsync` / `createComputePipelineAsync` compilation.
const MAX_ASYNC_PIPELINE_WORKERS: usize = 4;

/// Worker thread stack size (4 MiB) so deep WGSL/SPIR-V/MSL shader compilation
/// does not overflow smaller default thread stacks on macOS (512 KiB) or Windows (1 MiB).
const ASYNC_PIPELINE_WORKER_STACK_SIZE: usize = 4 * 1024 * 1024;

enum CoalescedQueueOp {
    WriteBuffer {
        buffer: Arc<Buffer>,
        offset: u64,
        data: WriteBufferData,
    },
    Submit(Vec<Arc<CommandBuffer>>),
}

enum AsyncPipelineJob {
    Render {
        device: Arc<Device>,
        render_pipeline_id: id::RenderPipelineId,
        descriptor: ResolvedGeneralRenderPipelineDescriptor<'static>,
        label: String,
        sender: GenericCallback<WebGPURenderPipelineResponse>,
    },
    Compute {
        device: Arc<Device>,
        compute_pipeline_id: id::ComputePipelineId,
        descriptor: CoreComputePipelineDescriptor<'static>,
        label: String,
        sender: GenericCallback<WebGPUComputePipelineResponse>,
    },
}

enum CompletedAsyncPipeline {
    Render {
        render_pipeline_id: id::RenderPipelineId,
        result: Result<Arc<RenderPipeline>, PipelineError>,
        label: String,
        sender: GenericCallback<WebGPURenderPipelineResponse>,
    },
    Compute {
        compute_pipeline_id: id::ComputePipelineId,
        result: Result<Arc<ComputePipeline>, PipelineError>,
        label: String,
        sender: GenericCallback<WebGPUComputePipelineResponse>,
    },
}

fn map_pipeline_error(err: CreatePipelineError) -> PipelineError {
    if err.webgpu_error_type() == ErrorType::Validation {
        PipelineError::Validation(err.to_string())
    } else {
        PipelineError::Internal(err.to_string())
    }
}

fn supports_parallel_pipeline_compilation(device: &Device) -> bool {
    matches!(
        device.backend(),
        wgpu_types::Backend::Vulkan | wgpu_types::Backend::Metal | wgpu_types::Backend::Dx12
    )
}

/// Lazily-spawned persistent worker pool for parallel async pipeline compilation.
struct AsyncPipelinePool {
    job_tx: Option<mpsc::Sender<AsyncPipelineJob>>,
    completion_rx: mpsc::Receiver<CompletedAsyncPipeline>,
    completion_tx: mpsc::Sender<CompletedAsyncPipeline>,
    shutdown_flag: Arc<AtomicBool>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl AsyncPipelinePool {
    fn new() -> Self {
        let (completion_tx, completion_rx) = mpsc::channel();
        Self {
            job_tx: None,
            completion_rx,
            completion_tx,
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            workers: Vec::new(),
        }
    }

    fn ensure_started(&mut self, wake_tx: &GenericSender<WebGPURequest>) -> bool {
        if self.shutdown_flag.load(Ordering::Acquire) {
            return false;
        }
        if self.job_tx.is_some() {
            return true;
        }

        let worker_count = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(1, MAX_ASYNC_PIPELINE_WORKERS);
        let (job_tx, job_rx) = mpsc::channel::<AsyncPipelineJob>();
        let shared_rx = Arc::new(Mutex::new(job_rx));

        for idx in 0..worker_count {
            let rx = Arc::clone(&shared_rx);
            let completion_tx = self.completion_tx.clone();
            let wake_tx = wake_tx.clone();
            let shutdown_flag = Arc::clone(&self.shutdown_flag);
            match thread::Builder::new()
                .name(format!("WGPU-Pipeline-{idx}"))
                .stack_size(ASYNC_PIPELINE_WORKER_STACK_SIZE)
                .spawn(move || {
                    loop {
                        if shutdown_flag.load(Ordering::Acquire) {
                            break;
                        }
                        let job = {
                            let Ok(guard) = rx.lock() else {
                                break;
                            };
                            if shutdown_flag.load(Ordering::Acquire) {
                                break;
                            }
                            match guard.recv() {
                                Ok(job) => job,
                                Err(_) => break,
                            }
                        };
                        if shutdown_flag.load(Ordering::Acquire) {
                            break;
                        }
                        let completed = match job {
                            AsyncPipelineJob::Render {
                                device,
                                render_pipeline_id,
                                descriptor,
                                label,
                                sender,
                            } => {
                                let result = device
                                    .create_render_pipeline_or_error(descriptor)
                                    .map_err(map_pipeline_error);
                                CompletedAsyncPipeline::Render {
                                    render_pipeline_id,
                                    result,
                                    label,
                                    sender,
                                }
                            },
                            AsyncPipelineJob::Compute {
                                device,
                                compute_pipeline_id,
                                descriptor,
                                label,
                                sender,
                            } => {
                                let result = device
                                    .create_compute_pipeline_or_error(descriptor)
                                    .map_err(map_pipeline_error);
                                CompletedAsyncPipeline::Compute {
                                    compute_pipeline_id,
                                    result,
                                    label,
                                    sender,
                                }
                            },
                        };
                        if !shutdown_flag.load(Ordering::Acquire)
                            && completion_tx.send(completed).is_ok()
                        {
                            let _ = wake_tx.send(WebGPURequest::AsyncPipelineReady);
                        }
                    }
                }) {
                Ok(handle) => self.workers.push(handle),
                Err(err) => warn!("Failed to spawn WGPU-Pipeline-{idx} worker thread: {err}"),
            }
        }

        if self.workers.is_empty() {
            return false;
        }
        self.job_tx = Some(job_tx);
        true
    }

    fn dispatch(
        &mut self,
        wake_tx: &GenericSender<WebGPURequest>,
        job: AsyncPipelineJob,
    ) -> Result<(), AsyncPipelineJob> {
        if !self.ensure_started(wake_tx) {
            return Err(job);
        }
        match self.job_tx.as_ref() {
            Some(tx) => tx.send(job).map_err(|err| err.0),
            None => Err(job),
        }
    }

    fn shutdown(&mut self) {
        self.shutdown_flag.store(true, Ordering::Release);
        self.job_tx.take();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        while self.completion_rx.try_recv().is_ok() {}
    }
}

impl Drop for AsyncPipelinePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[expect(clippy::upper_case_acronyms)] // Name of the library
pub(crate) struct WGPU {
    receiver: GenericReceiver<WebGPURequest>,
    sender: GenericSender<WebGPURequest>,
    pub(crate) script_sender: GenericSender<WebGPUMsg>,
    pub(crate) global: Global,
    devices: FxHashMap<DeviceId, PipelineId>,
    buffers: Arc<Mutex<FxHashMap<id::BufferId, GenericSharedMemory>>>,
    pub(crate) paint_api: CrossProcessPaintApi,
    pub(crate) webrender_external_image_id_manager: WebRenderExternalImageIdManager,
    pub(crate) wgpu_image_map: WebGpuExternalImageMap,
    /// Provides access to poller thread
    pub(crate) poller: Poller,
    async_pipeline_pool: AsyncPipelinePool,
}

impl WGPU {
    pub(crate) fn new(
        receiver: GenericReceiver<WebGPURequest>,
        sender: GenericSender<WebGPURequest>,
        script_sender: GenericSender<WebGPUMsg>,
        paint_api: CrossProcessPaintApi,
        webrender_external_image_id_manager: WebRenderExternalImageIdManager,
        wgpu_image_map: WebGpuExternalImageMap,
    ) -> Self {
        let backend_pref = pref!(dom_webgpu_wgpu_backend);
        let backends = if backend_pref.is_empty() {
            wgpu_types::Backends::PRIMARY
        } else {
            info!(
                "Selecting backends based on dom.webgpu.wgpu_backend pref: {:?}",
                backend_pref
            );
            wgpu_types::Backends::from_comma_list(&backend_pref)
        };
        let global = Global::new(
            "wgpu-core",
            InstanceDescriptor {
                backends,
                backend_options: wgpu_types::BackendOptions {
                    gl: wgpu_types::GlBackendOptions {
                        gles_minor_version: wgpu_types::Gles3MinorVersion::Automatic,
                        fence_behavior: wgpu_types::GlFenceBehavior::Normal,
                        debug_fns: wgpu_types::GlDebugFns::Auto,
                    },
                    dx12: wgpu_types::Dx12BackendOptions::default(),
                    vulkan: wgpu_types::VulkanBackendOptions::default(),
                    noop: wgpu_types::NoopBackendOptions::default(),
                },

                flags: wgpu_types::InstanceFlags::from_build_config()
                    | wgpu_types::InstanceFlags::AUTOMATIC_TIMESTAMP_NORMALIZATION
                    | wgpu_types::InstanceFlags::STRICT_WEBGPU_COMPLIANCE,
                // TODO(sagudev): firefox actually sets this, but it can cause OOM for us
                // meaning that we are likely leaking something
                memory_budget_thresholds: wgpu_types::MemoryBudgetThresholds {
                    for_resource_creation: Some(95),
                    for_device_loss: Some(99),
                },
                display: None,
            },
            None,
        );
        WGPU {
            poller: Poller::new(global.instance().clone()),
            receiver,
            sender,
            script_sender,
            global,
            devices: FxHashMap::default(),
            buffers: Arc::new(Mutex::new(FxHashMap::default())),
            paint_api,
            webrender_external_image_id_manager,
            wgpu_image_map,
            async_pipeline_pool: AsyncPipelinePool::new(),
        }
    }

    pub(crate) fn run(&mut self) {
        loop {
            let msg = match self.receiver.recv() {
                Ok(msg) => msg,
                Err(_) => break,
            };
            if self.process_request_or_batch(msg) {
                break;
            }
        }
        self.async_pipeline_pool.shutdown();
        if let Err(e) = self.script_sender.send(WebGPUMsg::Exit) {
            warn!("Failed to send WebGPUMsg::Exit to script ({})", e);
        }
    }

    fn process_request_or_batch(&mut self, first_msg: WebGPURequest) -> bool {
        let mut pending = Some(first_msg);
        while let Some(msg) = pending.take() {
            log::trace!("recv: {msg:?}");
            if let WebGPURequest::Submit {
                device_id,
                queue_id,
                command_buffers,
            } = msg
            {
                pending = self.handle_submit_and_coalesce(device_id, queue_id, command_buffers);
                continue;
            }
            if self.handle_single_request(msg) {
                return true;
            }
        }
        false
    }

    fn handle_submit_and_coalesce(
        &mut self,
        batch_device_id: DeviceId,
        batch_queue_id: id::QueueId,
        first_command_buffers: Vec<id::CommandBufferId>,
    ) -> Option<WebGPURequest> {
        let first_peek = match self.receiver.try_recv() {
            Ok(next) => next,
            Err(TryReceiveError::Empty | TryReceiveError::ReceiveError(_)) => {
                self.global
                    .queue_submit(batch_queue_id, &first_command_buffers);
                return None;
            },
        };

        let mut ops = Vec::with_capacity(8);
        ops.push(CoalescedQueueOp::Submit(
            first_command_buffers
                .iter()
                .map(|&id| self.global.resolve_command_buffer_id(id))
                .collect(),
        ));
        let mut submit_count = 1usize;
        let mut deferred_msg: Option<WebGPURequest> = None;

        let mut next_opt = Some(first_peek);
        while let Some(next) = next_opt.take() {
            log::trace!("recv (coalesced): {next:?}");
            match next {
                WebGPURequest::Submit {
                    device_id,
                    queue_id,
                    command_buffers,
                } if queue_id == batch_queue_id
                    && device_id == batch_device_id
                    && submit_count < MAX_COALESCED_SUBMITS =>
                {
                    ops.push(CoalescedQueueOp::Submit(
                        command_buffers
                            .iter()
                            .map(|&id| self.global.resolve_command_buffer_id(id))
                            .collect(),
                    ));
                    submit_count += 1;
                },
                WebGPURequest::WriteBuffer {
                    device_id,
                    queue_id,
                    buffer_id,
                    buffer_offset,
                    data,
                } if queue_id == batch_queue_id && device_id == batch_device_id => {
                    ops.push(CoalescedQueueOp::WriteBuffer {
                        buffer: self.global.resolve_buffer_id(buffer_id),
                        offset: buffer_offset,
                        data,
                    });
                },
                WebGPURequest::EncodeAndFinishCommandBuffer(request)
                    if request.device_id == batch_device_id && request.state_error.is_none() =>
                {
                    self.encode_and_finish_command_buffer(*request);
                },
                WebGPURequest::DropCommandBuffer(id) => {
                    self.global.command_buffer_remove(id);
                    if let Err(e) = self.script_sender.send(WebGPUMsg::FreeCommandBuffer(id)) {
                        warn!("Unable to send FreeCommandBuffer({:?}) ({:?})", id, e);
                    }
                },
                WebGPURequest::AsyncPipelineReady => {
                    self.drain_async_pipelines();
                },
                other => {
                    deferred_msg = Some(other);
                    break;
                },
            }

            match self.receiver.try_recv() {
                Ok(msg) => next_opt = Some(msg),
                Err(TryReceiveError::Empty | TryReceiveError::ReceiveError(_)) => break,
            }
        }

        // Split off any trailing WriteBuffers after the final Submit so they stay buffered
        // in `PendingWrites` for the next submit rather than flushing a staging chunk early.
        let last_submit_idx = ops
            .iter()
            .rposition(|op| matches!(op, CoalescedQueueOp::Submit(_)))
            .expect("coalesced queue batch always begins with a Submit");
        let trailing_writes = ops.split_off(last_submit_idx + 1);

        let queue = self.global.resolve_queue_id(batch_queue_id);
        if ops.len() == 1 {
            if let CoalescedQueueOp::Submit(cbs) = &ops[0] {
                queue.submit(cbs);
            }
        } else {
            let batch_ops: Vec<QueueBatchOp<'_>> = ops
                .iter()
                .map(|op| match op {
                    CoalescedQueueOp::WriteBuffer {
                        buffer,
                        offset,
                        data,
                    } => QueueBatchOp::WriteBuffer {
                        buffer: Arc::clone(buffer),
                        offset: *offset,
                        data: data.as_slice(),
                    },
                    CoalescedQueueOp::Submit(cbs) => QueueBatchOp::Submit(cbs),
                })
                .collect();
            queue.submit_batch(&batch_ops);
        }

        for write in trailing_writes {
            if let CoalescedQueueOp::WriteBuffer {
                buffer,
                offset,
                data,
            } = write
            {
                queue.write_buffer(buffer, offset, data.as_slice());
            }
        }

        deferred_msg
    }

    fn drain_async_pipelines(&self) {
        while let Ok(completed) = self.async_pipeline_pool.completion_rx.try_recv() {
            match completed {
                CompletedAsyncPipeline::Render {
                    render_pipeline_id,
                    result,
                    label,
                    sender,
                } => {
                    let response = result.map(|pipeline| {
                        self.global
                            .import_render_pipeline(pipeline, render_pipeline_id);
                        Pipeline {
                            id: render_pipeline_id,
                            label,
                        }
                    });
                    let imported = response.is_ok();
                    if let Err(error) = sender.send(response) {
                        log::warn!(
                            "Failed to send render pipeline creation result: {:?}",
                            error
                        );
                        if imported {
                            self.global.render_pipeline_remove(render_pipeline_id);
                        }
                    }
                },
                CompletedAsyncPipeline::Compute {
                    compute_pipeline_id,
                    result,
                    label,
                    sender,
                } => {
                    let response = result.map(|pipeline| {
                        self.global
                            .import_compute_pipeline(pipeline, compute_pipeline_id);
                        Pipeline {
                            id: compute_pipeline_id,
                            label,
                        }
                    });
                    let imported = response.is_ok();
                    if let Err(error) = sender.send(response) {
                        log::warn!(
                            "Failed to send compute pipeline creation result: {:?}",
                            error
                        );
                        if imported {
                            self.global.compute_pipeline_remove(compute_pipeline_id);
                        }
                    }
                },
            }
        }
    }

    fn resolve_render_pipeline_descriptor(
        &self,
        desc: RenderPipelineDescriptor<'static>,
    ) -> ResolvedGeneralRenderPipelineDescriptor<'static> {
        let layout = desc
            .layout
            .map(|layout| self.global.resolve_pipeline_layout_id(layout));

        let vertex = {
            let module = self
                .global
                .resolve_shader_module_id(desc.vertex.stage.module);
            let stage = CoreProgrammableStageDescriptor {
                module,
                entry_point: desc.vertex.stage.entry_point,
                constants: desc.vertex.stage.constants,
                zero_initialize_workgroup_memory: true,
            };
            let buffers = desc
                .vertex
                .buffers
                .into_owned()
                .into_iter()
                .map(|v| {
                    v.map(|v| CoreVertexBufferLayout {
                        array_stride: v.array_stride,
                        step_mode: v.step_mode,
                        attributes: v.attributes,
                    })
                })
                .collect();
            RenderPipelineVertexProcessor::Vertex(CoreVertexState { stage, buffers })
        };

        let fragment = desc.fragment.map(|state| {
            let module = self.global.resolve_shader_module_id(state.stage.module);
            let stage = CoreProgrammableStageDescriptor {
                module,
                entry_point: state.stage.entry_point,
                constants: state.stage.constants,
                zero_initialize_workgroup_memory: true,
            };
            CoreFragmentState {
                stage,
                targets: state.targets,
            }
        });

        ResolvedGeneralRenderPipelineDescriptor {
            label: desc.label,
            layout,
            vertex,
            primitive: desc.primitive,
            depth_stencil: desc.depth_stencil,
            multisample: desc.multisample,
            fragment,
            multiview_mask: None,
            cache: None,
        }
    }

    fn resolve_compute_pipeline_descriptor(
        &self,
        desc: ComputePipelineDescriptor<'static>,
    ) -> CoreComputePipelineDescriptor<'static> {
        let layout = desc
            .layout
            .map(|layout| self.global.resolve_pipeline_layout_id(layout));
        let module = self.global.resolve_shader_module_id(desc.stage.module);
        let stage = CoreProgrammableStageDescriptor {
            module,
            entry_point: desc.stage.entry_point,
            constants: desc.stage.constants,
            zero_initialize_workgroup_memory: true,
        };
        CoreComputePipelineDescriptor {
            label: desc.label,
            layout,
            stage,
            cache: None,
        }
    }

    fn handle_single_request(&mut self, msg: WebGPURequest) -> bool {
        match msg {
            WebGPURequest::SetImageKey {
                context_id,
                image_key,
            } => self.set_image_key(context_id, image_key),
            WebGPURequest::BufferMapAsync(request) => {
                let BufferMapAsyncRequest {
                    callback: sender,
                    buffer_id,
                    device_id: _,
                    mode,
                    offset,
                    size,
                    buffer_size,
                } = *request;
                let buffer = self.global.resolve_buffer_id(buffer_id);
                let buffers = Arc::clone(&self.buffers);
                let resp_sender = sender.clone();
                let token = self.poller.token();
                let callback =
                    Box::from(move |result: BufferAccessResult| {
                        drop(token);
                        let response =
                            result.and_then(|mode| {
                                let mut data =
                                    buffers.lock().unwrap().remove(&buffer_id).unwrap_or_else(
                                        || GenericSharedMemory::from_byte(0, buffer_size as usize),
                                    );
                                if mode == HostMap::Read {
                                    let mapping = buffer.get_mapped_range(offset, size)?;
                                    let data = unsafe { data.deref_mut() };
                                    data[offset as usize..(offset + mapping.len()) as usize]
                                        .copy_from_slice(mapping.read_slice());
                                }

                                Ok(Mapping {
                                    data,
                                    range: offset..size.map(|s| offset + s).unwrap_or(buffer_size),
                                    mode,
                                })
                            });
                        if let Err(e) = resp_sender.send(response.map_err(map_buffer_access_error))
                        {
                            warn!("Could not send BufferMapAsync Response ({})", e);
                        }
                    });

                self.global
                    .buffer_map_async(buffer_id, mode, offset, size, Some(callback));
                self.poller.wake();
            },
            WebGPURequest::CommandEncoderCommand {
                command_encoder_id,
                command,
                device_id: _,
            } => {
                self.global
                    .handle_command_encoder_command(command_encoder_id, *command);
            },
            WebGPURequest::EncodeAndFinishCommandBuffer(request) => {
                self.encode_and_finish_command_buffer(*request);
            },
            WebGPURequest::CreateBindGroup {
                device_id,
                bind_group_id,
                descriptor,
            } => {
                self.global
                    .device_create_bind_group(device_id, &descriptor, bind_group_id);
            },
            WebGPURequest::CreateBindGroupLayout {
                device_id,
                bind_group_layout_id,
                descriptor,
            } => {
                self.global.device_create_bind_group_layout(
                    device_id,
                    &descriptor,
                    bind_group_layout_id,
                );
            },
            WebGPURequest::CreateBuffer {
                device_id,
                buffer_id,
                descriptor,
            } => {
                self.global
                    .device_create_buffer(device_id, &descriptor, buffer_id);
            },
            WebGPURequest::CreateCommandEncoder {
                device_id,
                command_encoder_id,
                desc,
            } => {
                self.global
                    .device_create_command_encoder(device_id, &desc, command_encoder_id);
            },
            WebGPURequest::CreateComputePipeline {
                device_id,
                compute_pipeline_id,
                descriptor,
                async_sender: sender,
            } => {
                if let Some(sender) = sender {
                    let device = self.global.resolve_device_id(device_id);
                    if supports_parallel_pipeline_compilation(&device) {
                        let label = descriptor.label.to_string();
                        let resolved = self.resolve_compute_pipeline_descriptor(*descriptor);
                        let job = AsyncPipelineJob::Compute {
                            device,
                            compute_pipeline_id,
                            descriptor: resolved,
                            label,
                            sender,
                        };
                        if let Err(AsyncPipelineJob::Compute {
                            device,
                            compute_pipeline_id,
                            descriptor,
                            label,
                            sender,
                        }) = self.async_pipeline_pool.dispatch(&self.sender, job)
                        {
                            let response = device
                                .create_compute_pipeline_or_error(descriptor)
                                .map_err(map_pipeline_error)
                                .map(|pipeline| {
                                    self.global
                                        .import_compute_pipeline(pipeline, compute_pipeline_id);
                                    Pipeline {
                                        id: compute_pipeline_id,
                                        label,
                                    }
                                });
                            let imported = response.is_ok();
                            if let Err(error) = sender.send(response) {
                                log::warn!(
                                    "Failed to send compute pipeline creation result: {:?}",
                                    error
                                );
                                if imported {
                                    self.global.compute_pipeline_remove(compute_pipeline_id);
                                }
                            }
                        }
                    } else if let Err(error) = sender.send(
                        self.global
                            .device_create_compute_pipeline_or_error(
                                device_id,
                                &descriptor,
                                compute_pipeline_id,
                            )
                            .map(|()| Pipeline {
                                id: compute_pipeline_id,
                                label: descriptor.label.to_string(),
                            }),
                    ) {
                        log::warn!(
                            "Failed to send compute pipeline creation result: {:?}",
                            error
                        );
                    }
                } else {
                    self.global.device_create_compute_pipeline(
                        device_id,
                        &descriptor,
                        compute_pipeline_id,
                    );
                }
            },
            WebGPURequest::CreatePipelineLayout {
                device_id,
                pipeline_layout_id,
                descriptor,
            } => {
                self.global.device_create_pipeline_layout(
                    device_id,
                    &descriptor,
                    pipeline_layout_id,
                );
            },
            WebGPURequest::CreateRenderPipeline {
                device_id,
                render_pipeline_id,
                descriptor,
                async_sender: sender,
            } => {
                if let Some(sender) = sender {
                    let device = self.global.resolve_device_id(device_id);
                    if supports_parallel_pipeline_compilation(&device) {
                        let label = descriptor.label.to_string();
                        let resolved = self.resolve_render_pipeline_descriptor(*descriptor);
                        let job = AsyncPipelineJob::Render {
                            device,
                            render_pipeline_id,
                            descriptor: resolved,
                            label,
                            sender,
                        };
                        if let Err(AsyncPipelineJob::Render {
                            device,
                            render_pipeline_id,
                            descriptor,
                            label,
                            sender,
                        }) = self.async_pipeline_pool.dispatch(&self.sender, job)
                        {
                            let response = device
                                .create_render_pipeline_or_error(descriptor)
                                .map_err(map_pipeline_error)
                                .map(|pipeline| {
                                    self.global
                                        .import_render_pipeline(pipeline, render_pipeline_id);
                                    Pipeline {
                                        id: render_pipeline_id,
                                        label,
                                    }
                                });
                            let imported = response.is_ok();
                            if let Err(error) = sender.send(response) {
                                log::warn!(
                                    "Failed to send render pipeline creation result: {:?}",
                                    error
                                );
                                if imported {
                                    self.global.render_pipeline_remove(render_pipeline_id);
                                }
                            }
                        }
                    } else if let Err(error) = sender.send(
                        self.global
                            .device_create_render_pipeline_or_error(
                                device_id,
                                &descriptor,
                                render_pipeline_id,
                            )
                            .map(|()| Pipeline {
                                id: render_pipeline_id,
                                label: descriptor.label.to_string(),
                            }),
                    ) {
                        log::warn!(
                            "Failed to send render pipeline creation result: {:?}",
                            error
                        );
                    }
                } else {
                    self.global.device_create_render_pipeline(
                        device_id,
                        &descriptor,
                        render_pipeline_id,
                    );
                }
            },
            WebGPURequest::CreateSampler {
                device_id,
                sampler_id,
                descriptor,
            } => {
                self.global
                    .device_create_sampler(device_id, &descriptor, sampler_id);
            },
            WebGPURequest::CreateShaderModule {
                device_id,
                program_id,
                descriptor,
                callback,
            } => {
                self.global
                    .device_create_shader_module(device_id, &descriptor, program_id);
                let compilation_info = self.global.shader_module_compilation_info(program_id);
                let compilation_info = CompilationInfo {
                    messages: compilation_info
                        .messages
                        .into_iter()
                        .map(
                            |CompilationMessage {
                                 message,
                                 message_type,
                                 location,
                             }| CompilationMessage {
                                message,
                                message_type,
                                location: location.map(|l| l.to_utf16(&descriptor.code)),
                            },
                        )
                        .collect(),
                };
                if let Err(error) = callback.send(compilation_info) {
                    log::warn!("Failed to send shader module compilation info: {:?}", error);
                }
            },
            WebGPURequest::CreateContext { size, sender } => {
                let id = self
                    .webrender_external_image_id_manager
                    .next_id(WebRenderImageHandlerType::WebGpu);
                let context_id = WebGPUContextId(id.0);

                if let Err(error) = sender.send(context_id) {
                    warn!("Failed to send ContextId to new context ({error})");
                };

                self.create_context(context_id, size);
            },
            WebGPURequest::Present {
                context_id,
                pending_texture,
                size,
                canvas_epoch,
            } => {
                self.present(
                    context_id,
                    pending_texture.map(|pt| self.resolve_pending_texture(pt)),
                    size,
                    canvas_epoch,
                );
            },
            WebGPURequest::GetImage {
                context_id,
                pending_texture,
                sender,
            } => self.get_image(
                context_id,
                pending_texture.map(|pt| self.resolve_pending_texture(*pt)),
                sender,
            ),
            WebGPURequest::ValidateTextureDescriptor {
                device_id,
                descriptor,
            } => {
                // https://gpuweb.github.io/gpuweb/#dom-gpucanvascontext-configure
                let error = self
                    .global
                    .device_validate_texture_descriptor(device_id, &descriptor);
                if let Some(error) = error {
                    self.global.device_handle_error(
                        device_id,
                        error,
                        None,
                        "GPUCanvasContext.configure",
                    );
                }
            },
            WebGPURequest::DestroyContext { context_id } => {
                self.destroy_context(context_id);
                self.webrender_external_image_id_manager
                    .remove(&ExternalImageId(context_id.0));
            },
            WebGPURequest::CreateTexture {
                device_id,
                texture_id,
                descriptor,
            } => {
                self.global
                    .device_create_texture(device_id, &descriptor, texture_id);
            },
            WebGPURequest::CreateTextureView {
                texture_id,
                texture_view_id,
                device_id: _,
                descriptor,
            } => {
                self.global
                    .texture_create_view(texture_id, &descriptor, texture_view_id);
            },
            WebGPURequest::DestroyBuffer(buffer) => {
                let global = &self.global;
                global.buffer_destroy(buffer);
            },
            WebGPURequest::DestroyDevice(device) => {
                let global = &self.global;
                global.device_destroy(device);
                // Wake poller thread to trigger DeviceLostClosure
                self.poller.wake();
            },
            WebGPURequest::DestroyTexture(texture_id) => {
                let global = &self.global;
                global.texture_destroy(texture_id);
            },
            WebGPURequest::Exit(sender) => {
                self.async_pipeline_pool.shutdown();
                if let Err(e) = sender.send(()) {
                    warn!("Failed to send response to WebGPURequest::Exit ({})", e)
                }
                return true;
            },
            WebGPURequest::DropCommandEncoder(id) => {
                let global = &self.global;
                global.command_encoder_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeCommandEncoder(id)) {
                    warn!("Unable to send FreeCommandEncoder({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropCommandBuffer(id) => {
                let global = &self.global;
                global.command_buffer_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeCommandBuffer(id)) {
                    warn!("Unable to send FreeCommandBuffer({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropDevice(device_id) => {
                self.global.device_remove(device_id);
                let pipeline_id = self.devices.remove(&device_id).unwrap();
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeDevice {
                    device_id,
                    pipeline_id,
                }) {
                    warn!("Unable to send FreeDevice({:?}) ({:?})", device_id, e);
                };
            },
            WebGPURequest::RequestAdapter {
                sender,
                options,
                adapter_id,
            } => {
                let global = &self.global;
                let response = self
                    .global
                    .request_adapter(&options, false, wgpu_types::Backends::all(), adapter_id)
                    .map(|adapter_id| {
                        // TODO: can we do this lazily
                        let adapter_info = global.adapter_get_info(adapter_id);
                        let limits = global.adapter_limits(adapter_id);
                        let features = global.adapter_features(adapter_id);
                        Adapter {
                            adapter_info,
                            adapter_id: WebGPUAdapter(adapter_id),
                            features: features.features_webgpu,
                            limits,
                            channel: WebGPU(self.sender.clone()),
                        }
                    })
                    .map_err(|err| err.to_string());

                if let Err(e) = sender.send(Some(response)) {
                    warn!(
                        "Failed to send response to WebGPURequest::RequestAdapter ({})",
                        e
                    )
                }
            },
            WebGPURequest::RequestDevice {
                sender,
                adapter_id,
                descriptor,
                device_id,
                queue_id,
                pipeline_id,
            } => {
                // enable external texture support if available
                let adapter_features = self.global.adapter_features(adapter_id.0);
                let additional_features =
                    if adapter_features.contains(wgpu_types::Features::EXTERNAL_TEXTURE) {
                        wgpu_types::Features::EXTERNAL_TEXTURE
                    } else {
                        wgpu_types::Features::empty()
                    };
                let device = WebGPUDevice(device_id);
                let queue = WebGPUQueue(queue_id);
                let result = self
                    .global
                    .adapter_request_device(
                        adapter_id.0,
                        &descriptor,
                        wgpu_types::Trace::Off,
                        additional_features,
                        device_id,
                        queue_id,
                    )
                    .map(|_| {
                        {
                            self.devices.insert(device_id, pipeline_id);
                        }
                        let script_sender = self.script_sender.clone();
                        let callback = Box::from(move |reason, msg| {
                            if let Err(e) = script_sender.send(WebGPUMsg::DeviceLost {
                                device,
                                pipeline_id,
                                reason,
                                msg,
                            }) {
                                warn!("Failed to send WebGPUMsg::DeviceLost: {e}");
                            }
                        });
                        self.global
                            .device_set_device_lost_closure(device_id, callback);
                        let sender = self.script_sender.clone();
                        self.global.device_on_uncaptured_error(
                            device_id,
                            Arc::new(move |error| {
                                sender
                                    .send(WebGPUMsg::UncapturedError {
                                        device,
                                        pipeline_id,
                                        error: error.into(),
                                    })
                                    .unwrap();
                            }),
                        );
                        let mut descriptor = *descriptor;
                        descriptor.required_limits = self.global.device_limits(device_id);
                        descriptor.required_features =
                            self.global.device_features(device_id).features_webgpu;
                        (
                            descriptor,
                            additional_features.contains(wgpu_types::Features::EXTERNAL_TEXTURE),
                        )
                    });

                if let Err(e) = sender.send((device, queue, result)) {
                    warn!(
                        "Failed to send response to WebGPURequest::RequestDevice ({})",
                        e
                    )
                }
            },
            WebGPURequest::ComputePassCommands {
                compute_pass_id,
                compute_commands,
                device_id: _,
            } => {
                for compute_command in compute_commands {
                    self.global
                        .handle_compute_pass_command(compute_pass_id, compute_command);
                }
            },
            WebGPURequest::RenderPassCommands {
                render_pass_id,
                render_commands,
                device_id: _,
            } => {
                for render_command in render_commands {
                    self.global
                        .handle_render_pass_command(render_pass_id, render_command);
                }
            },
            WebGPURequest::Submit {
                device_id: _,
                queue_id,
                command_buffers,
            } => {
                self.global.queue_submit(queue_id, &command_buffers);
            },
            WebGPURequest::UnmapBuffer {
                buffer_id,
                buffer_update,
            } => {
                if let BufferUpdate::Write(data, range) = &buffer_update
                    && let Ok(mapping) = self.global.buffer_get_mapped_range(
                        buffer_id,
                        range.start,
                        Some(range.end - range.start),
                    )
                {
                    mapping
                        .write_slice()
                        .copy_from_slice(&data.as_ref()[range.start as usize..range.end as usize]);
                }
                let data = match buffer_update {
                    BufferUpdate::Read(generic_shared_memory) => generic_shared_memory,
                    BufferUpdate::Write(generic_shared_memory, _) => generic_shared_memory,
                };
                self.buffers.lock().unwrap().insert(buffer_id, data);

                self.global.buffer_unmap(buffer_id);
            },
            WebGPURequest::WriteBuffer {
                device_id: _,
                queue_id,
                buffer_id,
                buffer_offset,
                data,
            } => {
                self.global.queue_write_buffer(
                    queue_id,
                    buffer_id,
                    buffer_offset as BufferAddress,
                    data.as_slice(),
                );
            },
            WebGPURequest::WriteTexture(request) => {
                let WriteTextureRequest {
                    device_id: _,
                    queue_id,
                    texture_cv,
                    data_layout,
                    size,
                    data,
                } = *request;
                self.global
                    .queue_write_texture(queue_id, &texture_cv, &data, &data_layout, &size);
            },
            WebGPURequest::CopyExternalImageToTexture(request) => {
                let CopyExternalImageToTextureRequest {
                    device_id,
                    queue_id,
                    usable_source,
                    destination,
                    dest_tex_descriptor,
                    copy_size,
                } = *request;
                // device and queue timeline of https://www.w3.org/TR/webgpu/#dom-gpuqueue-copyexternalimagetotexture
                // If any of the following requirements are unmet, generate a validation error and return.
                // usability must be good.
                let Some(source) = usable_source else {
                    self.global.device_handle_error(
                        device_id,
                        Error::Validation("Source is not usable".to_string()),
                        None,
                        "GPUQueue.copyExternalImageToTexture",
                    );
                    return false;
                };
                // texture.usage must include both RENDER_ATTACHMENT
                if !dest_tex_descriptor
                    .usage
                    .contains(TextureUsages::RENDER_ATTACHMENT)
                {
                    self.global.device_handle_error(
                        device_id,
                        Error::Validation(
                            "Texture usage must include RENDER_ATTACHMENT".to_string(),
                        ),
                        None,
                        "GPUQueue.copyExternalImageToTexture",
                    );
                    return false;
                }
                // texture.dimension must be "2d".
                if dest_tex_descriptor.dimension != TextureDimension::D2 {
                    self.global.device_handle_error(
                        device_id,
                        Error::Validation("Texture dimension must be 2d".to_string()),
                        None,
                        "GPUQueue.copyExternalImageToTexture",
                    );
                    return false;
                }
                // texture.format must be a plain color format supporting RENDER_ATTACHMENT and be a unorm/unorm-srgb or float/ufloat format (not snorm, uint, or sint).
                // currently to to hard to check
                // the rest will be checked as part of write texture
                self.global.queue_write_texture(
                    queue_id,
                    &destination,
                    source.data(),
                    &TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(source.size().width * 4),
                        rows_per_image: None,
                    },
                    &copy_size,
                );
            },
            WebGPURequest::QueueOnSubmittedWorkDone { sender, queue_id } => {
                let global = &self.global;
                let token = self.poller.token();
                let callback = Box::from(move || {
                    drop(token);
                    if let Err(e) = sender.send(()) {
                        warn!("Could not send SubmittedWorkDone Response ({})", e);
                    }
                });
                global.queue_on_submitted_work_done(queue_id, callback);
                self.poller.wake();
            },
            WebGPURequest::DropTexture(id) => {
                let global = &self.global;
                global.texture_remove(id);
                self.poller.wake();
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeTexture(id)) {
                    warn!("Unable to send FreeTexture({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropAdapter(id) => {
                let global = &self.global;
                global.adapter_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeAdapter(id)) {
                    warn!("Unable to send FreeAdapter({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropBuffer(id) => {
                let global = &self.global;
                global.buffer_remove(id);
                self.buffers.lock().unwrap().remove(&id);
                self.poller.wake();
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeBuffer(id)) {
                    warn!("Unable to send FreeBuffer({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropPipelineLayout(id) => {
                let global = &self.global;
                global.pipeline_layout_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreePipelineLayout(id)) {
                    warn!("Unable to send FreePipelineLayout({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropComputePipeline(id) => {
                let global = &self.global;
                global.compute_pipeline_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeComputePipeline(id)) {
                    warn!("Unable to send FreeComputePipeline({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropComputePass(id) => {
                self.global.compute_pass_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeComputePass(id)) {
                    warn!("Unable to send FreeComputePass({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropRenderPass(id) => {
                self.global.render_pass_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeRenderPass(id)) {
                    warn!("Unable to send FreeRenderPass({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropRenderPipeline(id) => {
                let global = &self.global;
                global.render_pipeline_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeRenderPipeline(id)) {
                    warn!("Unable to send FreeRenderPipeline({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropBindGroup(id) => {
                let global = &self.global;
                global.bind_group_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeBindGroup(id)) {
                    warn!("Unable to send FreeBindGroup({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropBindGroupLayout(id) => {
                let global = &self.global;
                global.bind_group_layout_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeBindGroupLayout(id)) {
                    warn!("Unable to send FreeBindGroupLayout({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropTextureView(id) => {
                let global = &self.global;
                global.texture_view_remove(id);
                self.poller.wake();
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeTextureView(id)) {
                    warn!("Unable to send FreeTextureView({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropSampler(id) => {
                let global = &self.global;
                global.sampler_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeSampler(id)) {
                    warn!("Unable to send FreeSampler({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropShaderModule(id) => {
                let global = &self.global;
                global.shader_module_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeShaderModule(id)) {
                    warn!("Unable to send FreeShaderModule({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropRenderBundleEncoder(id) => {
                let global = &self.global;
                global.render_bundle_encoder_remove(id);
                if let Err(e) = self
                    .script_sender
                    .send(WebGPUMsg::FreeRenderBundleEncoder(id))
                {
                    warn!("Unable to send FreeRenderBundleEncoder({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropRenderBundle(id) => {
                let global = &self.global;
                global.render_bundle_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeRenderBundle(id)) {
                    warn!("Unable to send FreeRenderBundle({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DropQuerySet(id) => {
                let global = &self.global;
                global.query_set_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeQuerySet(id)) {
                    warn!("Unable to send FreeQuerySet({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::PushErrorScope { device_id, filter } => {
                self.global.device_push_error_scope(device_id, filter);
            },
            WebGPURequest::DispatchError { device_id, error } => {
                self.global.device_handle_error(device_id, error, None, "");
            },
            WebGPURequest::PopErrorScope {
                device_id,
                callback: sender,
            } => {
                let result = self.global.device_pop_error_scope(device_id);
                let result = result
                    .map(|error| error.map(|error| error.into()))
                    .map_err(|_| ());
                if let Err(error) = sender.send(result) {
                    warn!("Error while sending PopErrorScope result: {error}");
                }
            },
            WebGPURequest::ComputeGetBindGroupLayout {
                device_id: _,
                pipeline_id,
                index,
                id,
            } => {
                self.global
                    .compute_pipeline_get_bind_group_layout(pipeline_id, index, id);
            },
            WebGPURequest::RenderGetBindGroupLayout {
                device_id: _,
                pipeline_id,
                index,
                id,
            } => {
                self.global
                    .render_pipeline_get_bind_group_layout(pipeline_id, index, id);
            },
            WebGPURequest::CreateQuerySet {
                device_id,
                query_set_id,
                descriptor,
            } => {
                self.global
                    .device_create_query_set(device_id, &descriptor, query_set_id);
            },
            WebGPURequest::CreatePlanarTexture {
                device_id,
                size,
                format,
                texture_id,
                texture_view_id,
            } => {
                self.global.device_create_texture(
                    device_id,
                    &TextureDescriptor {
                        label: None,
                        size: Extent3d {
                            width: size.width,
                            height: size.height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: match format {
                            pixels::SnapshotPixelFormat::RGBA => TextureFormat::Rgba8Unorm,
                            pixels::SnapshotPixelFormat::BGRA => TextureFormat::Bgra8Unorm,
                        },
                        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
                        view_formats: Vec::new(),
                        texture_binding_view_dimension: None,
                    },
                    texture_id,
                );
                self.global.texture_create_view(
                    texture_id,
                    &TextureViewDescriptor {
                        ..Default::default()
                    },
                    texture_view_id,
                );
            },
            WebGPURequest::UpdatePlanarTexture {
                device_id: _,
                queue_id,
                texture_id,
                snapshot,
            } => {
                self.global.queue_write_texture(
                    queue_id,
                    &TexelCopyTextureInfo {
                        texture: texture_id,
                        mip_level: 0,
                        origin: Origin3d::ZERO,
                        aspect: TextureAspect::All,
                    },
                    snapshot.data(),
                    &TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(snapshot.size().width * 4),
                        rows_per_image: None,
                    },
                    &Extent3d {
                        width: snapshot.size().width,
                        height: snapshot.size().height,
                        depth_or_array_layers: 1,
                    },
                );
            },
            WebGPURequest::DropPlanarTexture(id, view_id) => {
                self.global.texture_view_remove(view_id);
                self.global.texture_remove(id);
                self.poller.wake();
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeTextureView(view_id)) {
                    warn!("Unable to send FreeTextureView({:?}) ({:?})", view_id, e);
                };
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeTexture(id)) {
                    warn!("Unable to send FreeTexture({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::ImportExternalTexture {
                device_id,
                external_texture_id,
                size,
                label,
                plane0,
            } => {
                let desc = ExternalTextureDescriptor {
                    label: Some(label.into()),
                    width: size.width,
                    height: size.height,
                    format: ExternalTextureFormat::Rgba,
                    yuv_conversion_matrix: [0.; 16],
                    gamut_conversion_matrix: [
                        1., 0., 0., //
                        0., 1., 0., //
                        0., 0., 1., //
                    ],
                    src_transfer_function: ExternalTextureTransferFunction::default(),
                    dst_transfer_function: ExternalTextureTransferFunction::default(),
                    sample_transform: [
                        1., 0., //
                        0., 1., //
                        0., 0., //
                    ],
                    load_transform: [
                        1., 0., //
                        0., 1., //
                        0., 0., //
                    ],
                };
                if let Some(plane0) = plane0 {
                    self.global.device_create_external_texture(
                        device_id,
                        &desc,
                        &[plane0],
                        external_texture_id,
                    );
                } else {
                    self.global.create_external_texture_error(
                        device_id,
                        external_texture_id,
                        &desc,
                    );
                }
            },
            WebGPURequest::DestroyExternalTexture(id) => {
                self.global.external_texture_destroy(id);
            },
            WebGPURequest::DropExternalTexture(id) => {
                self.global.external_texture_remove(id);
                if let Err(e) = self.script_sender.send(WebGPUMsg::FreeExternalTexture(id)) {
                    warn!("Unable to send FreeExternalTexture({:?}) ({:?})", id, e);
                };
            },
            WebGPURequest::DestroyQuerySet(query_set_id) => {
                self.global.query_set_destroy(query_set_id);
            },
            WebGPURequest::CreateRenderBundleEncoder {
                device_id,
                render_bundle_encoder_id,
                desc,
            } => {
                self.global.device_create_render_bundle_encoder(
                    device_id,
                    &desc,
                    render_bundle_encoder_id,
                );
            },
            WebGPURequest::RenderBundleEncoderCommand {
                render_bundle_encoder_id,
                render_command,
                device_id: _,
            } => {
                self.global.handle_render_bundle_encoder_command(
                    render_bundle_encoder_id,
                    *render_command,
                );
            },
            WebGPURequest::AsyncPipelineReady => {
                self.drain_async_pipelines();
            },
        }
        false
    }

    fn encode_and_finish_command_buffer(&self, request: EncodeAndFinishCommandBufferRequest) {
        let EncodeAndFinishCommandBufferRequest {
            device_id,
            encoder_descriptor,
            ops,
            finish_descriptor,
            command_buffer_id,
            state_error,
        } = request;

        let device = self.global.resolve_device_id(device_id);
        let cmd_enc = device.create_command_encoder(&encoder_descriptor);

        if let Some(state_error) = state_error {
            match state_error {
                EncoderFinishStateError::Locked => {
                    // Leave a pass open so `cmd_enc.finish` generates the native
                    // `EncoderStateError::Locked` validation error and invalid buffer.
                    let _open_pass = cmd_enc.begin_compute_pass(&CoreComputePassDescriptor {
                        label: None,
                        timestamp_writes: None,
                    });
                    let cmd_buf = cmd_enc.finish(&finish_descriptor);
                    self.global
                        .import_command_buffer(cmd_buf, command_buffer_id);
                },
                EncoderFinishStateError::Ended => {
                    // Transition the encoder to Ended cleanly (when the device is valid),
                    // then call `finish` again so `wgpu_core` reports `EncoderStateError::Ended`.
                    if device.is_valid() {
                        let _ =
                            cmd_enc.finish(&wgpu_types::CommandBufferDescriptor { label: None });
                    }
                    let cmd_buf = cmd_enc.finish(&finish_descriptor);
                    self.global
                        .import_command_buffer(cmd_buf, command_buffer_id);
                },
            }
            return;
        }

        for op in ops {
            match op {
                EncodedEncoderOp::Command(command) => {
                    self.apply_command_encoder_command(&cmd_enc, command);
                },
                EncodedEncoderOp::RenderPass {
                    descriptor,
                    commands,
                } => {
                    self.execute_batched_render_pass(&cmd_enc, descriptor, commands);
                },
                EncodedEncoderOp::ComputePass {
                    descriptor,
                    commands,
                } => {
                    self.execute_batched_compute_pass(&cmd_enc, descriptor, commands);
                },
            }
        }

        let cmd_buf = cmd_enc.finish(&finish_descriptor);
        self.global
            .import_command_buffer(cmd_buf, command_buffer_id);
    }

    fn apply_command_encoder_command(
        &self,
        cmd_enc: &Arc<CommandEncoder>,
        command: CommandEncoderCommand<'static>,
    ) {
        match command {
            CommandEncoderCommand::CopyBufferToBuffer {
                source,
                source_offset,
                destination,
                destination_offset,
                size,
            } => {
                cmd_enc.copy_buffer_to_buffer(
                    self.global.resolve_buffer_id(source),
                    source_offset,
                    self.global.resolve_buffer_id(destination),
                    destination_offset,
                    size,
                );
            },
            CommandEncoderCommand::CopyBufferToTexture {
                source,
                destination,
                copy_size,
            } => {
                let source = wgpu_types::TexelCopyBufferInfo {
                    buffer: self.global.resolve_buffer_id(source.buffer),
                    layout: source.layout,
                };
                let destination = wgpu_types::TexelCopyTextureInfo {
                    texture: self.global.resolve_texture_id(destination.texture),
                    mip_level: destination.mip_level,
                    origin: destination.origin,
                    aspect: destination.aspect,
                };
                cmd_enc.copy_buffer_to_texture(&source, &destination, &copy_size);
            },
            CommandEncoderCommand::CopyTextureToBuffer {
                source,
                destination,
                copy_size,
            } => {
                let source = wgpu_types::TexelCopyTextureInfo {
                    texture: self.global.resolve_texture_id(source.texture),
                    mip_level: source.mip_level,
                    origin: source.origin,
                    aspect: source.aspect,
                };
                let destination = wgpu_types::TexelCopyBufferInfo {
                    buffer: self.global.resolve_buffer_id(destination.buffer),
                    layout: destination.layout,
                };
                cmd_enc.copy_texture_to_buffer(&source, &destination, &copy_size);
            },
            CommandEncoderCommand::CopyTextureToTexture {
                source,
                destination,
                copy_size,
            } => {
                let source = wgpu_types::TexelCopyTextureInfo {
                    texture: self.global.resolve_texture_id(source.texture),
                    mip_level: source.mip_level,
                    origin: source.origin,
                    aspect: source.aspect,
                };
                let destination = wgpu_types::TexelCopyTextureInfo {
                    texture: self.global.resolve_texture_id(destination.texture),
                    mip_level: destination.mip_level,
                    origin: destination.origin,
                    aspect: destination.aspect,
                };
                cmd_enc.copy_texture_to_texture(&source, &destination, &copy_size);
            },
            CommandEncoderCommand::ClearBuffer {
                buffer,
                offset,
                size,
            } => {
                cmd_enc.clear_buffer(self.global.resolve_buffer_id(buffer), offset, size);
            },
            CommandEncoderCommand::ResolveQuerySet {
                query_set,
                first_query,
                query_count,
                destination,
                destination_offset,
            } => {
                cmd_enc.resolve_query_set(
                    self.global.resolve_query_set_id(query_set),
                    first_query,
                    query_count,
                    self.global.resolve_buffer_id(destination),
                    destination_offset,
                );
            },
            CommandEncoderCommand::DebugCommand(debug_command) => match debug_command {
                DebugCommand::PushDebugGroup(label) => cmd_enc.push_debug_group(&label),
                DebugCommand::PopDebugGroup => cmd_enc.pop_debug_group(),
                DebugCommand::InsertDebugMarker(label) => cmd_enc.insert_debug_marker(&label),
            },
            CommandEncoderCommand::BeginRenderPass { .. }
            | CommandEncoderCommand::BeginComputePass { .. }
            | CommandEncoderCommand::Finish { .. } => {
                unreachable!(
                    "BeginRenderPass, BeginComputePass, and Finish are handled as top-level EncodedEncoderOp variants"
                );
            },
        }
    }

    fn execute_batched_render_pass(
        &self,
        cmd_enc: &Arc<CommandEncoder>,
        desc: RenderPassDescriptor<'static>,
        commands: Vec<RenderPassEncoderCommand>,
    ) {
        let resolved = ResolvedRenderPassDescriptor {
            label: desc.label.as_deref().map(Cow::Borrowed),
            color_attachments: Cow::Owned(
                desc.color_attachments
                    .iter()
                    .map(|at| {
                        at.as_ref().map(|at| CoreRenderPassColorAttachment {
                            view: self.global.resolve_texture_view_id(at.view),
                            depth_slice: at.depth_slice.to_std(),
                            resolve_target: at
                                .resolve_target
                                .map(|rt| self.global.resolve_texture_view_id(rt)),
                            load_op: at.load_op.to_wgt(),
                            store_op: at.store_op,
                        })
                    })
                    .collect(),
            ),
            depth_stencil_attachment: desc.depth_stencil_attachment.as_ref().map(|at| {
                CoreRenderPassDepthStencilAttachment {
                    view: self.global.resolve_texture_view_id(at.view),
                    depth: CorePassChannel {
                        load_op: at
                            .depth
                            .load_op
                            .to_std()
                            .map(|x| x.map_clear_value(FfiOption::to_std).to_wgt()),
                        store_op: at.depth.store_op.to_std(),
                        read_only: at.depth.read_only,
                    },
                    stencil: CorePassChannel {
                        load_op: at
                            .stencil
                            .load_op
                            .to_std()
                            .map(|x| x.map_clear_value(FfiOption::to_std).to_wgt()),
                        store_op: at.stencil.store_op.to_std(),
                        read_only: at.stencil.read_only,
                    },
                }
            }),
            timestamp_writes: desc
                .timestamp_writes
                .as_ref()
                .map(|tw| CorePassTimestampWrites {
                    query_set: self.global.resolve_query_set_id(tw.query_set),
                    beginning_of_pass_write_index: tw.beginning_of_pass_write_index.to_std(),
                    end_of_pass_write_index: tw.end_of_pass_write_index.to_std(),
                }),
            occlusion_query_set: desc
                .occlusion_query_set
                .map(|query_set| self.global.resolve_query_set_id(query_set)),
            multiview_mask: None,
        };

        let mut pass = cmd_enc.begin_render_pass(resolved);
        pass.reserve_commands(commands.len());
        let mut ended = false;
        for command in commands {
            match command {
                RenderPassEncoderCommand::SetViewport {
                    x,
                    y,
                    width,
                    height,
                    min_depth,
                    max_depth,
                } => pass.set_viewport(x, y, width, height, min_depth, max_depth),
                RenderPassEncoderCommand::SetScissorRect {
                    x,
                    y,
                    width,
                    height,
                } => pass.set_scissor_rect(x, y, width, height),
                RenderPassEncoderCommand::SetBlendConstant(color) => pass.set_blend_constant(color),
                RenderPassEncoderCommand::SetStencilReference(value) => {
                    pass.set_stencil_reference(value);
                },
                RenderPassEncoderCommand::BeginOcclusionQuery(query_index) => {
                    pass.begin_occlusion_query(query_index);
                },
                RenderPassEncoderCommand::EndOcclusionQuery => pass.end_occlusion_query(),
                RenderPassEncoderCommand::ExecuteBundles(ids) => {
                    let bundles: Vec<_> = ids
                        .iter()
                        .map(|&id| self.global.resolve_render_bundle_id(id))
                        .collect();
                    pass.execute_bundles(&bundles);
                },
                RenderPassEncoderCommand::BindingCommand(binding_command) => {
                    match binding_command {
                        BindingCommand::SetBindGroup {
                            index,
                            bind_group,
                            dynamic_offsets,
                        } => pass.set_bind_group(
                            index,
                            bind_group.map(|id| self.global.resolve_bind_group_id(id)),
                            &dynamic_offsets,
                        ),
                        BindingCommand::SetImmediates { range_offset, data } => {
                            pass.set_immediates(range_offset, &data);
                        },
                    }
                },
                RenderPassEncoderCommand::RenderCommand(render_command) => match render_command {
                    RenderCommand::SetPipeline(pipeline_id) => {
                        pass.set_pipeline(self.global.resolve_render_pipeline_id(pipeline_id));
                    },
                    RenderCommand::SetIndexBuffer {
                        buffer,
                        index_format,
                        offset,
                        size,
                    } => pass.set_index_buffer(
                        self.global.resolve_buffer_id(buffer),
                        index_format,
                        offset,
                        size,
                    ),
                    RenderCommand::SetVertexBuffer {
                        slot,
                        buffer,
                        offset,
                        size,
                    } => pass.set_vertex_buffer(
                        slot,
                        buffer.map(|id| self.global.resolve_buffer_id(id)),
                        offset,
                        size,
                    ),
                    RenderCommand::Draw {
                        vertex_count,
                        instance_count,
                        first_vertex,
                        first_instance,
                    } => pass.draw(vertex_count, instance_count, first_vertex, first_instance),
                    RenderCommand::DrawIndexed {
                        index_count,
                        instance_count,
                        first_index,
                        base_vertex,
                        first_instance,
                    } => pass.draw_indexed(
                        index_count,
                        instance_count,
                        first_index,
                        base_vertex,
                        first_instance,
                    ),
                    RenderCommand::DrawIndirect {
                        indirect_buffer,
                        indirect_offset,
                    } => pass.draw_indirect(
                        self.global.resolve_buffer_id(indirect_buffer),
                        indirect_offset,
                    ),
                    RenderCommand::DrawIndexedIndirect {
                        indirect_buffer,
                        indirect_offset,
                    } => pass.draw_indexed_indirect(
                        self.global.resolve_buffer_id(indirect_buffer),
                        indirect_offset,
                    ),
                },
                RenderPassEncoderCommand::DebugCommand(debug_command) => match debug_command {
                    DebugCommand::PushDebugGroup(label) => pass.push_debug_group(&label, 0),
                    DebugCommand::PopDebugGroup => pass.pop_debug_group(),
                    DebugCommand::InsertDebugMarker(label) => pass.insert_debug_marker(&label, 0),
                },
                RenderPassEncoderCommand::End => {
                    pass.end();
                    ended = true;
                },
            }
        }
        if !ended {
            pass.end();
        }
    }

    fn execute_batched_compute_pass(
        &self,
        cmd_enc: &Arc<CommandEncoder>,
        desc: ComputePassDescriptor<'static>,
        commands: Vec<ComputePassEncoderCommand>,
    ) {
        let resolved = CoreComputePassDescriptor {
            label: desc.label.as_deref().map(Cow::Borrowed),
            timestamp_writes: desc
                .timestamp_writes
                .as_ref()
                .map(|tw| CorePassTimestampWrites {
                    query_set: self.global.resolve_query_set_id(tw.query_set),
                    beginning_of_pass_write_index: tw.beginning_of_pass_write_index.to_std(),
                    end_of_pass_write_index: tw.end_of_pass_write_index.to_std(),
                }),
        };

        let mut pass = cmd_enc.begin_compute_pass(&resolved);
        let mut ended = false;
        for command in commands {
            match command {
                ComputePassEncoderCommand::BindingCommand(binding_command) => match binding_command
                {
                    BindingCommand::SetBindGroup {
                        index,
                        bind_group,
                        dynamic_offsets,
                    } => pass.set_bind_group(
                        index,
                        bind_group.map(|id| self.global.resolve_bind_group_id(id)),
                        &dynamic_offsets,
                    ),
                    BindingCommand::SetImmediates { range_offset, data } => {
                        pass.set_immediates(range_offset, &data);
                    },
                },
                ComputePassEncoderCommand::SetPipeline(pipeline_id) => {
                    pass.set_pipeline(self.global.resolve_compute_pipeline_id(pipeline_id));
                },
                ComputePassEncoderCommand::DispatchWorkgroups {
                    workgroup_count_x,
                    workgroup_count_y,
                    workgroup_count_z,
                } => {
                    pass.dispatch_workgroups(
                        workgroup_count_x,
                        workgroup_count_y,
                        workgroup_count_z,
                    );
                },
                ComputePassEncoderCommand::DispatchWorkgroupsIndirect {
                    indirect_buffer,
                    indirect_offset,
                } => {
                    pass.dispatch_workgroups_indirect(
                        self.global.resolve_buffer_id(indirect_buffer),
                        indirect_offset,
                    );
                },
                ComputePassEncoderCommand::DebugCommand(debug_command) => match debug_command {
                    DebugCommand::PushDebugGroup(label) => pass.push_debug_group(&label, 0),
                    DebugCommand::PopDebugGroup => pass.pop_debug_group(),
                    DebugCommand::InsertDebugMarker(label) => pass.insert_debug_marker(&label, 0),
                },
                ComputePassEncoderCommand::End => {
                    pass.end();
                    ended = true;
                },
            }
        }
        if !ended {
            pass.end();
        }
    }
}
