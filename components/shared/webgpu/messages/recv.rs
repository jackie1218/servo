/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! IPC messages that are received in the WebGPU thread
//! (usually from the ScriptThread, and more specifically from DOM objects)

use pixels::{SharedSnapshot, SnapshotPixelFormat};
use serde::{Deserialize, Serialize};
use servo_base::Epoch;
use servo_base::generic_channel::{
    GenericCallback, GenericOneshotSender, GenericSender, GenericSharedMemory,
};
use servo_base::id::PipelineId;
use webrender_api::ImageKey;
use webrender_api::euclid::default::Size2D;
use webrender_api::units::DeviceIntSize;

use crate::id::*;
use crate::{
    BindGroupDescriptor, BindGroupLayoutDescriptor, BufferDescriptor, BufferMapError, BufferUpdate,
    CommandBufferDescriptor, CommandEncoderCommand, CommandEncoderDescriptor, CompilationInfo,
    ComputePassDescriptor, ComputePassEncoderCommand, ComputePipelineDescriptor,
    ContextConfiguration, DeviceDescriptor, Error, ErrorFilter, Extent3d, Label, MapMode, Mapping,
    PipelineLayoutDescriptor, QuerySetDescriptor, RenderBundleEncoderCommand,
    RenderBundleEncoderDescriptor, RenderPassDescriptor, RenderPassEncoderCommand,
    RenderPipelineDescriptor, RequestAdapterOptions, SamplerDescriptor, ShaderModuleDescriptor,
    TexelCopyBufferLayout, TexelCopyTextureInfo, TextureDescriptor, TextureViewDescriptor,
    WebGPUAdapter, WebGPUAdapterResponse, WebGPUComputePipelineResponse, WebGPUContextId,
    WebGPUDeviceResponse, WebGPUPoppedErrorScopeResponse, WebGPURenderPipelineResponse,
};

#[derive(Debug, Deserialize, Serialize)]
pub struct PendingTexture<T = TextureId, C = ContextConfiguration> {
    pub texture: T,
    pub configuration: C,
}

/// Maximum payload size in bytes for `GPUQueue::writeBuffer` sent inline in a `Vec<u8>`
/// rather than wrapped in `GenericSharedMemory`.
pub const INLINE_WRITE_BUFFER_THRESHOLD: usize = 8192;

/// Payload storage for [`WebGPURequest::WriteBuffer`], avoiding `GenericSharedMemory`
/// allocation / IPC shared-memory overhead for small uniform and staging writes.
#[derive(Debug, Deserialize, Serialize)]
pub enum WriteBufferData {
    Inline(Vec<u8>),
    Shared(GenericSharedMemory),
}

impl WriteBufferData {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        if bytes.len() <= INLINE_WRITE_BUFFER_THRESHOLD {
            Self::Inline(bytes.to_vec())
        } else {
            Self::Shared(GenericSharedMemory::from_bytes(bytes))
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline(bytes) => bytes,
            Self::Shared(shm) => shm,
        }
    }
}

#[derive(Debug, Deserialize, Serialize)]
pub struct BufferMapAsyncRequest {
    pub callback: GenericCallback<Result<Mapping, BufferMapError>>,
    pub buffer_id: BufferId,
    pub device_id: DeviceId,
    pub mode: MapMode,
    pub offset: u64,
    pub size: Option<u64>,
    pub buffer_size: u64,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct CopyExternalImageToTextureRequest {
    pub device_id: DeviceId,
    pub queue_id: QueueId,
    pub usable_source: Option<SharedSnapshot>,
    pub destination: TexelCopyTextureInfo,
    pub dest_tex_descriptor: TextureDescriptor<'static>,
    pub copy_size: Extent3d,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct WriteTextureRequest {
    pub device_id: DeviceId,
    pub queue_id: QueueId,
    pub texture_cv: TexelCopyTextureInfo,
    pub data_layout: TexelCopyBufferLayout,
    pub size: Extent3d,
    pub data: GenericSharedMemory,
}

/// A single operation recorded into a `GPUCommandEncoder` prior to `finish()`.
#[derive(Debug, Deserialize, Serialize)]
pub enum EncodedEncoderOp {
    Command(CommandEncoderCommand<'static>),
    RenderPass {
        descriptor: RenderPassDescriptor<'static>,
        commands: Vec<RenderPassEncoderCommand>,
    },
    ComputePass {
        descriptor: ComputePassDescriptor<'static>,
        commands: Vec<ComputePassEncoderCommand>,
    },
}

/// Encoder state error detected on the script thread before or during `finish()`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub enum EncoderFinishStateError {
    /// Encoder was locked by an un-ended pass or a command was recorded while locked.
    Locked,
    /// `finish()` was called on an encoder that had already ended.
    Ended,
}

/// Batched create + encode + finish command buffer request sent on `GPUCommandEncoder::finish()`.
#[derive(Debug, Deserialize, Serialize)]
pub struct EncodeAndFinishCommandBufferRequest {
    pub device_id: DeviceId,
    pub encoder_descriptor: CommandEncoderDescriptor<Label<'static>>,
    pub ops: Vec<EncodedEncoderOp>,
    pub finish_descriptor: CommandBufferDescriptor<Label<'static>>,
    pub command_buffer_id: CommandBufferId,
    pub state_error: Option<EncoderFinishStateError>,
}

#[derive(Debug, Deserialize, Serialize)]
pub enum WebGPURequest {
    SetImageKey {
        context_id: WebGPUContextId,
        image_key: ImageKey,
    },
    BufferMapAsync(Box<BufferMapAsyncRequest>),
    CommandEncoderCommand {
        command_encoder_id: CommandEncoderId,
        command: Box<CommandEncoderCommand<'static>>,
        device_id: DeviceId,
    },
    EncodeAndFinishCommandBuffer(Box<EncodeAndFinishCommandBufferRequest>),
    CopyExternalImageToTexture(Box<CopyExternalImageToTextureRequest>),
    CreateBindGroup {
        device_id: DeviceId,
        bind_group_id: BindGroupId,
        descriptor: Box<BindGroupDescriptor<'static>>,
    },
    CreateBindGroupLayout {
        device_id: DeviceId,
        bind_group_layout_id: BindGroupLayoutId,
        descriptor: Box<BindGroupLayoutDescriptor<'static>>,
    },
    CreateBuffer {
        device_id: DeviceId,
        buffer_id: BufferId,
        descriptor: Box<BufferDescriptor<'static>>,
    },
    CreateCommandEncoder {
        device_id: DeviceId,
        command_encoder_id: CommandEncoderId,
        desc: CommandEncoderDescriptor<Label<'static>>,
    },
    CreateComputePipeline {
        device_id: DeviceId,
        compute_pipeline_id: ComputePipelineId,
        descriptor: Box<ComputePipelineDescriptor<'static>>,
        /// present only on ASYNC versions
        async_sender: Option<GenericCallback<WebGPUComputePipelineResponse>>,
    },
    CreatePipelineLayout {
        device_id: DeviceId,
        pipeline_layout_id: PipelineLayoutId,
        descriptor: Box<PipelineLayoutDescriptor<'static>>,
    },
    CreateRenderPipeline {
        device_id: DeviceId,
        render_pipeline_id: RenderPipelineId,
        descriptor: Box<RenderPipelineDescriptor<'static>>,
        /// present only on ASYNC versions
        async_sender: Option<GenericCallback<WebGPURenderPipelineResponse>>,
    },
    CreateSampler {
        device_id: DeviceId,
        sampler_id: SamplerId,
        descriptor: Box<SamplerDescriptor<'static>>,
    },
    CreateShaderModule {
        device_id: DeviceId,
        program_id: ShaderModuleId,
        descriptor: Box<ShaderModuleDescriptor<'static>>,
        callback: GenericCallback<CompilationInfo>,
    },
    /// Creates context
    CreateContext {
        size: DeviceIntSize,
        sender: GenericSender<WebGPUContextId>,
    },
    /// Present texture to WebRender
    Present {
        context_id: WebGPUContextId,
        pending_texture: Option<PendingTexture>,
        size: Size2D<u32>,
        canvas_epoch: Epoch,
    },
    /// Create [`pixels::Snapshot`] with contents of the last present operation
    /// or provided pending texture and send it over provided [`IpcSender`].
    GetImage {
        context_id: WebGPUContextId,
        pending_texture: Option<Box<PendingTexture>>,
        sender: GenericSender<SharedSnapshot>,
    },
    ValidateTextureDescriptor {
        device_id: DeviceId,
        descriptor: Box<TextureDescriptor<'static>>,
    },
    DestroyContext {
        context_id: WebGPUContextId,
    },
    CreateTexture {
        device_id: DeviceId,
        texture_id: TextureId,
        descriptor: Box<TextureDescriptor<'static>>,
    },
    CreateTextureView {
        texture_id: TextureId,
        texture_view_id: TextureViewId,
        device_id: DeviceId,
        descriptor: Box<TextureViewDescriptor<'static>>,
    },
    DestroyBuffer(BufferId),
    DestroyDevice(DeviceId),
    DestroyTexture(TextureId),
    DropTexture(TextureId),
    DropAdapter(AdapterId),
    DropDevice(DeviceId),
    DropBuffer(BufferId),
    DropPipelineLayout(PipelineLayoutId),
    DropComputePipeline(ComputePipelineId),
    DropRenderPipeline(RenderPipelineId),
    DropBindGroup(BindGroupId),
    DropBindGroupLayout(BindGroupLayoutId),
    DropCommandEncoder(CommandEncoderId),
    DropCommandBuffer(CommandBufferId),
    DropTextureView(TextureViewId),
    DropSampler(SamplerId),
    DropShaderModule(ShaderModuleId),
    DropRenderBundle(RenderBundleId),
    DropQuerySet(QuerySetId),
    DropComputePass(ComputePassEncoderId),
    DropRenderPass(RenderPassEncoderId),
    Exit(GenericOneshotSender<()>),
    RequestAdapter {
        sender: GenericCallback<WebGPUAdapterResponse>,
        options: RequestAdapterOptions,
        adapter_id: AdapterId,
    },
    RequestDevice {
        sender: GenericCallback<WebGPUDeviceResponse>,
        adapter_id: WebGPUAdapter,
        descriptor: Box<DeviceDescriptor<'static>>,
        device_id: DeviceId,
        queue_id: QueueId,
        pipeline_id: PipelineId,
    },
    ComputePassCommands {
        compute_pass_id: ComputePassEncoderId,
        compute_commands: Vec<ComputePassEncoderCommand>,
        device_id: DeviceId,
    },
    RenderPassCommands {
        render_pass_id: RenderPassEncoderId,
        render_commands: Vec<RenderPassEncoderCommand>,
        device_id: DeviceId,
    },
    Submit {
        device_id: DeviceId,
        queue_id: QueueId,
        command_buffers: Vec<CommandBufferId>,
    },
    UnmapBuffer {
        buffer_id: BufferId,
        buffer_update: BufferUpdate,
    },
    WriteBuffer {
        device_id: DeviceId,
        queue_id: QueueId,
        buffer_id: BufferId,
        buffer_offset: u64,
        data: WriteBufferData,
    },
    WriteTexture(Box<WriteTextureRequest>),
    QueueOnSubmittedWorkDone {
        sender: GenericCallback<()>,
        queue_id: QueueId,
    },
    PushErrorScope {
        device_id: DeviceId,
        filter: ErrorFilter,
    },
    DispatchError {
        device_id: DeviceId,
        error: Error,
    },
    PopErrorScope {
        device_id: DeviceId,
        callback: GenericCallback<WebGPUPoppedErrorScopeResponse>,
    },
    ComputeGetBindGroupLayout {
        device_id: DeviceId,
        pipeline_id: ComputePipelineId,
        index: u32,
        id: BindGroupLayoutId,
    },
    RenderGetBindGroupLayout {
        device_id: DeviceId,
        pipeline_id: RenderPipelineId,
        index: u32,
        id: BindGroupLayoutId,
    },
    CreateQuerySet {
        device_id: DeviceId,
        query_set_id: QuerySetId,
        descriptor: Box<QuerySetDescriptor<'static>>,
    },
    /// Create planar texture and view to be imported as external texture
    CreatePlanarTexture {
        device_id: DeviceId,
        size: Size2D<u32>,
        format: SnapshotPixelFormat,
        texture_id: TextureId,
        /// aka plane
        texture_view_id: TextureViewId,
    },
    UpdatePlanarTexture {
        device_id: DeviceId,
        queue_id: QueueId,
        texture_id: TextureId,
        snapshot: SharedSnapshot,
    },
    DropPlanarTexture(TextureId, TextureViewId),
    /// Import plane as external texture, if plane not provided it creates invalid external texture
    ImportExternalTexture {
        device_id: DeviceId,
        external_texture_id: ExternalTextureId,
        label: String,
        size: Size2D<u32>,
        plane0: Option<TextureViewId>,
    },
    DestroyExternalTexture(ExternalTextureId),
    DropExternalTexture(ExternalTextureId),
    DestroyQuerySet(QuerySetId),
    CreateRenderBundleEncoder {
        device_id: DeviceId,
        render_bundle_encoder_id: RenderBundleEncoderId,
        desc: Box<RenderBundleEncoderDescriptor<'static>>,
    },
    RenderBundleEncoderCommand {
        render_bundle_encoder_id: RenderBundleEncoderId,
        render_command: Box<RenderBundleEncoderCommand<'static>>,
        device_id: DeviceId,
    },
    DropRenderBundleEncoder(RenderBundleEncoderId),
    /// Internal wakeup posted by the `WGPU` thread's async pipeline compilation worker pool
    /// when one or more compiled pipelines are ready to be imported into `Global`.
    AsyncPipelineReady,
}
