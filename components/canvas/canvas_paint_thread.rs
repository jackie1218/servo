/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::collections::HashMap;
use std::sync::Arc;
use std::thread;

use crossbeam_channel::{Sender, select, unbounded};
use euclid::default::{Rect, Size2D};
use log::{debug, warn};
use paint_api::{
    CrossProcessPaintApi, PainterSurfmanDetailsMap, WebRenderExternalImageIdManager,
};
use pixels::Snapshot;
use profile_traits::mem::{
    ProcessReports, ProfilerChan, Report, ReportsChan, perform_memory_report,
};
use servo_base::generic_channel::{GenericSender, RoutedReceiver};
use servo_base::id::PainterId;
use servo_base::threadboost::{BoostAffinity, ThreadPriority};
use servo_canvas_traits::ConstellationCanvasMsg;
use servo_canvas_traits::canvas::*;

use crate::backend::GenericDrawTarget;
use crate::canvas_data::{CanvasData, MIN_WR_IMAGE_SIZE};
use crate::gl_backend::{
    Canvas2DSwapChains, GLBackendManager, GPU_DEMOTE_READBACK_THRESHOLD, SurfmanGLDrawTarget,
    should_use_gpu_for_canvas,
};
use crate::svg_gl_renderer::SvgGlTarget;
use crate::vello_cpu_backend::{VelloCPUDrawTarget, is_multiprocess};

struct CanvasEntry {
    canvas: Canvas,
    painter_id: Option<PainterId>,
    will_read_frequently: bool,
    readback_count: u32,
}

pub struct CanvasPaintThread {
    canvases: HashMap<CanvasId, CanvasEntry>,
    svg_targets: HashMap<CanvasId, SvgGlTarget>,
    next_canvas_id: CanvasId,
    paint_api: CrossProcessPaintApi,
    gl_manager: GLBackendManager,
    force_cpu: bool,
}

impl CanvasPaintThread {
    fn new(
        paint_api: CrossProcessPaintApi,
        webrender_external_image_id_manager: WebRenderExternalImageIdManager,
        painter_surfman_details_map: PainterSurfmanDetailsMap,
        webrender_swap_chains: Canvas2DSwapChains,
        busy_map: Canvas2DBusyMap,
    ) -> CanvasPaintThread {
        let force_cpu = match servo_config::pref!(dom_canvas_backend)
            .to_lowercase()
            .as_str()
        {
            "vello_cpu" => true,
            "" | "auto" | "gl" => false,
            other => {
                warn!("Unknown canvas backend `{other}`. Using automatic hybrid backend.");
                false
            },
        };
        CanvasPaintThread {
            canvases: HashMap::new(),
            svg_targets: HashMap::new(),
            next_canvas_id: CanvasId(0),
            paint_api,
            gl_manager: GLBackendManager::new(
                painter_surfman_details_map,
                webrender_swap_chains,
                busy_map,
                webrender_external_image_id_manager,
            ),
            force_cpu,
        }
    }

    /// Creates a new `CanvasPaintThread` and returns channels to communicate with it.
    pub fn start(
        paint_api: CrossProcessPaintApi,
        mem_profiler_chan: ProfilerChan,
        webrender_external_image_id_manager: WebRenderExternalImageIdManager,
        painter_surfman_details_map: PainterSurfmanDetailsMap,
        webrender_swap_chains: Canvas2DSwapChains,
        busy_map: Canvas2DBusyMap,
    ) -> (Sender<ConstellationCanvasMsg>, GenericSender<CanvasMsg>) {
        let (ipc_sender, ipc_receiver) = servo_base::generic_channel::channel::<CanvasMsg>()
            .expect("ipc channel creation failed");
        let msg_receiver = ipc_receiver.route_preserving_errors();
        let (create_sender, create_receiver) = unbounded();
        let mem_profiler_registration = mem_profiler_chan.prepare_memory_reporting(
            "canvas".into(),
            create_sender.clone(),
            ConstellationCanvasMsg::CollectMemoryReport,
        );
        thread::Builder::new()
            .name("Canvas".to_owned())
            .spawn(move || {
                servo_base::threadboost::boost_thread(
                    ThreadPriority::Elevated,
                    BoostAffinity::Boost,
                );
                let _mem_profiler_registration = mem_profiler_registration;
                let mut canvas_paint_thread = CanvasPaintThread::new(
                    paint_api,
                    webrender_external_image_id_manager,
                    painter_surfman_details_map,
                    webrender_swap_chains,
                    busy_map,
                );
                loop {
                    select! {
                        recv(msg_receiver) -> msg => {
                            match msg {
                                Ok(Ok((canvas_id, command))) => {
                                    canvas_paint_thread.process_command(canvas_id, command);
                                    canvas_paint_thread.drain_pending_commands(&msg_receiver);
                                },
                                Ok(Err(e)) => {
                                    warn!("CanvasPaintThread message deserialization error: {e:?}");
                                },
                                Err(e) => {
                                    warn!("Error on CanvasPaintThread receive ({})", e);
                                    break;
                                },
                            }
                        }
                        recv(create_receiver) -> msg => {
                            match msg {
                                Ok(ConstellationCanvasMsg::Create { sender: creator, size, painter_id }) => {
                                    let _ = creator.send(canvas_paint_thread.create_canvas(size, painter_id));
                                },
                                Ok(ConstellationCanvasMsg::CollectMemoryReport(sender)) => {
                                    canvas_paint_thread.collect_memory_report(sender);
                                },
                                Ok(ConstellationCanvasMsg::Exit(exit_sender)) => {
                                    canvas_paint_thread.canvases.clear();
                                    canvas_paint_thread.svg_targets.clear();
                                    canvas_paint_thread.gl_manager.drain_pending_destroys();
                                    let _ = exit_sender.send(());
                                    break;
                                },
                                Err(e) => {
                                    warn!("Error on CanvasPaintThread receive ({})", e);
                                    break;
                                },
                            }
                        }
                    }
                }
            })
            .expect("Thread spawning failed");

        (create_sender, ipc_sender)
    }

    pub fn create_canvas(
        &mut self,
        size: Size2D<u64>,
        painter_id: Option<PainterId>,
    ) -> Option<CanvasId> {
        let canvas_id = self.next_canvas_id;
        self.next_canvas_id.0 += 1;

        let clamped_size = size.max(MIN_WR_IMAGE_SIZE);
        let canvas = if !self.force_cpu &&
            let Some(pid) = painter_id &&
            let Some(gl_target) =
                self.gl_manager
                    .try_create_target(pid, clamped_size, false, 0)
        {
            Canvas::SurfmanGL(CanvasData::from_parts(
                gl_target,
                self.paint_api.clone(),
                None,
            ))
        } else {
            Canvas::VelloCPU(CanvasData::new(size, self.paint_api.clone()))
        };

        self.canvases.insert(
            canvas_id,
            CanvasEntry {
                canvas,
                painter_id,
                will_read_frequently: false,
                readback_count: 0,
            },
        );

        Some(canvas_id)
    }

    /// Transparently demote a GPU canvas to `VelloCPUDrawTarget`, preserving its pixels,
    /// active clip stack, and WebRender `ImageKey`.
    fn demote_to_cpu(&mut self, canvas_id: CanvasId, preserve_pixels: bool, new_size: Option<Size2D<u64>>) {
        let Some(entry) = self.canvases.get_mut(&canvas_id) else {
            return;
        };
        let Canvas::SurfmanGL(gl_data) = &mut entry.canvas else {
            return;
        };
        let target_size: Size2D<u32> = new_size
            .map(|s| s.max(MIN_WR_IMAGE_SIZE).cast())
            .unwrap_or_else(|| gl_data.get_size().cast());
        let clips = if preserve_pixels {
            gl_data.draw_target().clips_snapshot()
        } else {
            Vec::new()
        };
        let snapshot = if preserve_pixels && !gl_data.draw_target().is_cleared() {
            Some(gl_data.read_pixels(None))
        } else {
            None
        };
        let image_key = gl_data.take_image_key();

        let vello_target = match snapshot {
            Some(snap) => {
                VelloCPUDrawTarget::new_with_snapshot_and_clips(target_size, snap, &clips)
            },
            None => {
                let mut target = VelloCPUDrawTarget::new(target_size);
                for (path, transform, fill_rule) in &clips {
                    target.push_clip(path, fill_rule.clone(), *transform);
                }
                target
            },
        };
        let mut vello_data =
            CanvasData::from_parts(vello_target, self.paint_api.clone(), image_key);
        if image_key.is_some() {
            vello_data.update_image_rendering(None);
        }
        // Replacing `entry.canvas` drops the old `SurfmanGLDrawTarget`, retiring its swap chain.
        entry.canvas = Canvas::VelloCPU(vello_data);
        self.gl_manager.drain_pending_destroys();
    }

    fn handle_recreate(&mut self, canvas_id: CanvasId, size: Option<Size2D<u64>>) {
        enum RecreateAction {
            Demote(Size2D<u64>),
            Promote(Size2D<u64>, PainterId, bool, u32),
            InPlace,
        }

        let action = {
            let Some(entry) = self.canvases.get(&canvas_id) else {
                return;
            };
            let target_size = size
                .unwrap_or_else(|| entry.canvas.get_size().to_u64())
                .max(MIN_WR_IMAGE_SIZE);

            match &entry.canvas {
                Canvas::SurfmanGL(gl_data) => {
                    let keep_gpu = !self.force_cpu &&
                        should_use_gpu_for_canvas(
                            target_size,
                            entry.will_read_frequently,
                            entry.readback_count,
                            gl_data.draw_target().max_texture_size(),
                        );
                    if keep_gpu {
                        RecreateAction::InPlace
                    } else {
                        RecreateAction::Demote(target_size)
                    }
                },
                Canvas::VelloCPU(vello_data) => {
                    let want_gpu = !self.force_cpu &&
                        should_use_gpu_for_canvas(
                            target_size,
                            entry.will_read_frequently,
                            entry.readback_count,
                            u32::MAX,
                        );
                    let painter_id = entry
                        .painter_id
                        .or_else(|| vello_data.image_key().map(PainterId::from));
                    if want_gpu && let Some(pid) = painter_id {
                        RecreateAction::Promote(
                            target_size,
                            pid,
                            entry.will_read_frequently,
                            entry.readback_count,
                        )
                    } else {
                        RecreateAction::InPlace
                    }
                },
            }
        };

        match action {
            RecreateAction::Demote(target_size) => {
                self.demote_to_cpu(canvas_id, false, Some(target_size));
            },
            RecreateAction::Promote(target_size, pid, will_read_frequently, readback_count) => {
                if let Some(gl_target) = self.gl_manager.try_create_target(
                    pid,
                    target_size,
                    will_read_frequently,
                    readback_count,
                ) {
                    if let Some(entry) = self.canvases.get_mut(&canvas_id) {
                        let image_key = match &mut entry.canvas {
                            Canvas::VelloCPU(vello_data) => vello_data.take_image_key(),
                            Canvas::SurfmanGL(gl_data) => gl_data.take_image_key(),
                        };
                        let mut gl_data =
                            CanvasData::from_parts(gl_target, self.paint_api.clone(), image_key);
                        if image_key.is_some() {
                            gl_data.update_image_rendering(None);
                        }
                        entry.canvas = Canvas::SurfmanGL(gl_data);
                    }
                } else if let Some(entry) = self.canvases.get_mut(&canvas_id) {
                    entry.canvas.recreate(size);
                }
            },
            RecreateAction::InPlace => {
                if let Some(entry) = self.canvases.get_mut(&canvas_id) {
                    entry.canvas.recreate(size);
                }
            },
        }
    }

    fn collect_memory_report(&self, sender: ReportsChan) {
        perform_memory_report(|ops| {
            let mut reports = Vec::new();
            for (canvas_id, entry) in &self.canvases {
                reports.extend(entry.canvas.collect_memory_report(*canvas_id, ops));
            }
            sender.send(ProcessReports::new(reports));
        });
    }

    /// Drain any already-queued canvas messages without re-entering `crossbeam_channel::select!`.
    /// When Script queues bursts of batched commands for a frame, draining them inline cuts
    /// per-message channel select overhead.
    fn drain_pending_commands(&mut self, msg_receiver: &RoutedReceiver<CanvasMsg>) {
        while let Ok(msg) = msg_receiver.try_recv() {
            match msg {
                Ok((canvas_id, command)) => self.process_command(canvas_id, command),
                Err(e) => {
                    warn!("CanvasPaintThread message deserialization error: {e:?}");
                },
            }
        }
    }

    fn process_command(&mut self, canvas_id: CanvasId, command: CanvasCommand) {
        match command {
            CanvasCommand::Recreate(size) => {
                self.handle_recreate(canvas_id, size);
            },
            CanvasCommand::Destroy => {
                self.canvases.remove(&canvas_id);
                self.svg_targets.remove(&canvas_id);
                self.gl_manager.drain_pending_destroys();
            },
            CanvasCommand::SetImageKey(image_key) => {
                if let Some(entry) = self.canvases.get_mut(&canvas_id) {
                    if entry.painter_id.is_none() {
                        entry.painter_id = Some(PainterId::from(image_key));
                    }
                    entry.canvas.set_image_key(image_key);
                }
            },
            CanvasCommand::SetWillReadFrequently(will_read_frequently) => {
                let should_demote = if let Some(entry) = self.canvases.get_mut(&canvas_id) {
                    entry.will_read_frequently = will_read_frequently;
                    will_read_frequently && matches!(entry.canvas, Canvas::SurfmanGL(_))
                } else {
                    false
                };
                if should_demote {
                    debug!("Demoting canvas {canvas_id:?} to CPU due to willReadFrequently=true");
                    self.demote_to_cpu(canvas_id, true, None);
                }
            },
            CanvasCommand::FillRect(rect, style, shadow_options, composition_options, transform) => {
                self.canvas(canvas_id).fill_rect(
                    &rect,
                    style,
                    shadow_options,
                    composition_options,
                    transform,
                );
            },
            CanvasCommand::StrokeRect(
                rect,
                style,
                line_options,
                shadow_options,
                composition_options,
                transform,
            ) => {
                self.canvas(canvas_id).stroke_rect(
                    &rect,
                    style,
                    line_options,
                    shadow_options,
                    composition_options,
                    transform,
                );
            },
            CanvasCommand::ClearRect(rect, transform) => {
                self.canvas(canvas_id).clear_rect(&rect, transform)
            },
            CanvasCommand::FillPath(
                style,
                path,
                fill_rule,
                shadow_options,
                composition_options,
                transform,
            ) => {
                self.canvas(canvas_id).fill_path(
                    &path,
                    fill_rule,
                    style,
                    shadow_options,
                    composition_options,
                    transform,
                );
            },
            CanvasCommand::StrokePath(
                path,
                style,
                line_options,
                shadow_options,
                composition_options,
                transform,
            ) => {
                self.canvas(canvas_id).stroke_path(
                    &path,
                    style,
                    line_options,
                    shadow_options,
                    composition_options,
                    transform,
                );
            },
            CanvasCommand::ClipPath(path, fill_rule, transform) => {
                self.canvas(canvas_id)
                    .clip_path(&path, fill_rule, transform);
            },
            CanvasCommand::PopClips(clips) => self.canvas(canvas_id).pop_clips(clips),
            CanvasCommand::FillText(
                text_bounds,
                text_runs,
                style,
                shadow_options,
                composition_options,
                transform,
            ) => self.canvas(canvas_id).fill_text(
                text_bounds,
                text_runs,
                style,
                shadow_options,
                composition_options,
                transform,
            ),
            CanvasCommand::StrokeText(
                text_bounds,
                text_runs,
                style,
                line_options,
                shadow_options,
                composition_options,
                transform,
            ) => self.canvas(canvas_id).stroke_text(
                text_bounds,
                text_runs,
                style,
                line_options,
                shadow_options,
                composition_options,
                transform,
            ),
            CanvasCommand::DrawImage(
                snapshot,
                dest_rect,
                source_rect,
                smoothing_enabled,
                shadow_options,
                composition_options,
                transform,
            ) => {
                let snapshot = if is_multiprocess() {
                    snapshot.to_owned()
                } else {
                    snapshot.into_in_process_snapshot()
                };
                self.canvas(canvas_id).draw_image(
                    snapshot,
                    dest_rect,
                    source_rect,
                    smoothing_enabled,
                    shadow_options,
                    composition_options,
                    transform,
                )
            },
            CanvasCommand::DrawEmptyImage(
                image_size,
                dest_rect,
                source_rect,
                shadow_options,
                composition_options,
                transform,
            ) => self.canvas(canvas_id).draw_image(
                Snapshot::cleared(image_size),
                dest_rect,
                source_rect,
                false,
                shadow_options,
                composition_options,
                transform,
            ),
            CanvasCommand::DrawImageInOther(
                other_canvas_id,
                dest_rect,
                source_rect,
                smoothing,
                shadow_options,
                composition_options,
                transform,
            ) => {
                // In-process zero-copy fast path: grab the cached `Arc<vello_cpu::Pixmap>`
                // directly from the source canvas without cloning pixels into a Snapshot.
                let source_surface = self
                    .canvases
                    .get_mut(&canvas_id)
                    .map(|entry| entry.canvas.source_surface());
                if let Some(source_surface) = source_surface {
                    self.canvas(other_canvas_id).draw_surface_in_canvas(
                        source_surface,
                        dest_rect,
                        source_rect,
                        smoothing,
                        shadow_options,
                        composition_options,
                        transform,
                    );
                } else {
                    let snapshot = Snapshot::cleared(Size2D::new(
                        source_rect.size.width as u32,
                        source_rect.size.height as u32,
                    ));
                    self.canvas(other_canvas_id).draw_image(
                        snapshot,
                        dest_rect,
                        source_rect,
                        smoothing,
                        shadow_options,
                        composition_options,
                        transform,
                    );
                }
            },
            CanvasCommand::GetImageData(rect, sender) => {
                let should_demote = if let Some(entry) = self.canvases.get_mut(&canvas_id) {
                    entry.readback_count = entry.readback_count.saturating_add(1);
                    matches!(entry.canvas, Canvas::SurfmanGL(_)) &&
                        entry.readback_count >= GPU_DEMOTE_READBACK_THRESHOLD
                } else {
                    false
                };
                if should_demote {
                    debug!(
                        "Demoting canvas {canvas_id:?} to CPU after >= {GPU_DEMOTE_READBACK_THRESHOLD} readbacks"
                    );
                    self.demote_to_cpu(canvas_id, true, None);
                }
                let snapshot = self.canvas(canvas_id).read_pixels(rect);
                if let Err(e) = sender.send(snapshot.into_shared()) {
                    warn!("Failed to send pixels from canvas ({})", e);
                }
            },
            CanvasCommand::PutImageData(rect, snapshot) => {
                self.canvas(canvas_id)
                    .put_image_data(snapshot.into_owned(), rect);
            },
            CanvasCommand::UpdateImage(canvas_epoch) => {
                self.canvas(canvas_id).update_image_rendering(canvas_epoch);
                self.gl_manager.drain_pending_destroys();
            },
            CanvasCommand::ProcessBatchMessages(commands) => {
                for command in commands {
                    self.process_command(canvas_id, command);
                }
            },
            CanvasCommand::InitSvgGpuTarget(reply_sender) => {
                let painter_id = self
                    .canvases
                    .remove(&canvas_id)
                    .and_then(|entry| entry.painter_id);
                let created = !self.force_cpu &&
                    painter_id
                        .and_then(|pid| {
                            self.gl_manager
                                .try_create_svg_target(pid, Size2D::new(1, 1))
                        })
                        .map(|target| {
                            self.svg_targets.insert(canvas_id, target);
                        })
                        .is_some();
                self.gl_manager.drain_pending_destroys();
                let _ = reply_sender.send(created);
            },
            CanvasCommand::RenderInlineSvg {
                image_key,
                target_size,
                scene,
                canvas_epoch,
            } => {
                if let Some(target) = self.svg_targets.get_mut(&canvas_id) &&
                    let Some((descriptor, data)) = target.render_and_present(target_size, &scene)
                {
                    self.paint_api
                        .update_image(image_key, descriptor, data, canvas_epoch);
                }
                self.gl_manager.drain_pending_destroys();
            },
        }
    }

    fn canvas(&mut self, canvas_id: CanvasId) -> &mut Canvas {
        &mut self.canvases.get_mut(&canvas_id).expect("Bogus canvas id").canvas
    }
}

enum Canvas {
    VelloCPU(CanvasData<VelloCPUDrawTarget>),
    SurfmanGL(CanvasData<SurfmanGLDrawTarget>),
}

impl Canvas {
    fn get_size(&self) -> Size2D<i32> {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.get_size(),
            Canvas::SurfmanGL(canvas_data) => canvas_data.get_size(),
        }
    }

    fn recreate(&mut self, size: Option<Size2D<u64>>) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.recreate(size),
            Canvas::SurfmanGL(canvas_data) => canvas_data.recreate(size),
        }
    }

    fn set_image_key(&mut self, image_key: webrender_api::ImageKey) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.set_image_key(image_key),
            Canvas::SurfmanGL(canvas_data) => canvas_data.set_image_key(image_key),
        }
    }

    fn collect_memory_report(
        &self,
        canvas_id: CanvasId,
        ops: &mut malloc_size_of::MallocSizeOfOps,
    ) -> Vec<Report> {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.collect_memory_report(canvas_id, ops),
            Canvas::SurfmanGL(canvas_data) => canvas_data.collect_memory_report(canvas_id, ops),
        }
    }

    fn fill_rect(
        &mut self,
        rect: &Rect<f32>,
        style: FillOrStrokeStyle,
        shadow_options: ShadowOptions,
        composition_options: CompositionOptions,
        transform: euclid::default::Transform2D<f64>,
    ) {
        match self {
            Canvas::VelloCPU(canvas_data) => {
                canvas_data.fill_rect(rect, style, shadow_options, composition_options, transform)
            },
            Canvas::SurfmanGL(canvas_data) => {
                canvas_data.fill_rect(rect, style, shadow_options, composition_options, transform)
            },
        }
    }

    fn stroke_rect(
        &mut self,
        rect: &Rect<f32>,
        style: FillOrStrokeStyle,
        line_options: LineOptions,
        shadow_options: ShadowOptions,
        composition_options: CompositionOptions,
        transform: euclid::default::Transform2D<f64>,
    ) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.stroke_rect(
                rect,
                style,
                line_options,
                shadow_options,
                composition_options,
                transform,
            ),
            Canvas::SurfmanGL(canvas_data) => canvas_data.stroke_rect(
                rect,
                style,
                line_options,
                shadow_options,
                composition_options,
                transform,
            ),
        }
    }

    fn clear_rect(&mut self, rect: &Rect<f32>, transform: euclid::default::Transform2D<f64>) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.clear_rect(rect, transform),
            Canvas::SurfmanGL(canvas_data) => canvas_data.clear_rect(rect, transform),
        }
    }

    fn fill_path(
        &mut self,
        path: &Path,
        fill_rule: FillRule,
        style: FillOrStrokeStyle,
        shadow_options: ShadowOptions,
        composition_options: CompositionOptions,
        transform: euclid::default::Transform2D<f64>,
    ) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.fill_path(
                path,
                fill_rule,
                style,
                shadow_options,
                composition_options,
                transform,
            ),
            Canvas::SurfmanGL(canvas_data) => canvas_data.fill_path(
                path,
                fill_rule,
                style,
                shadow_options,
                composition_options,
                transform,
            ),
        }
    }

    fn stroke_path(
        &mut self,
        path: &Path,
        style: FillOrStrokeStyle,
        line_options: LineOptions,
        shadow_options: ShadowOptions,
        composition_options: CompositionOptions,
        transform: euclid::default::Transform2D<f64>,
    ) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.stroke_path(
                path,
                style,
                line_options,
                shadow_options,
                composition_options,
                transform,
            ),
            Canvas::SurfmanGL(canvas_data) => canvas_data.stroke_path(
                path,
                style,
                line_options,
                shadow_options,
                composition_options,
                transform,
            ),
        }
    }

    fn clip_path(
        &mut self,
        path: &Path,
        fill_rule: FillRule,
        transform: euclid::default::Transform2D<f64>,
    ) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.clip_path(path, fill_rule, transform),
            Canvas::SurfmanGL(canvas_data) => canvas_data.clip_path(path, fill_rule, transform),
        }
    }

    fn pop_clips(&mut self, clips: usize) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.pop_clips(clips),
            Canvas::SurfmanGL(canvas_data) => canvas_data.pop_clips(clips),
        }
    }

    fn fill_text(
        &mut self,
        text_bounds: Rect<f64>,
        text_runs: Vec<TextRun>,
        style: FillOrStrokeStyle,
        shadow_options: ShadowOptions,
        composition_options: CompositionOptions,
        transform: euclid::default::Transform2D<f64>,
    ) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.fill_text(
                text_bounds,
                text_runs,
                style,
                shadow_options,
                composition_options,
                transform,
            ),
            Canvas::SurfmanGL(canvas_data) => canvas_data.fill_text(
                text_bounds,
                text_runs,
                style,
                shadow_options,
                composition_options,
                transform,
            ),
        }
    }

    fn stroke_text(
        &mut self,
        text_bounds: Rect<f64>,
        text_runs: Vec<TextRun>,
        style: FillOrStrokeStyle,
        line_options: LineOptions,
        shadow_options: ShadowOptions,
        composition_options: CompositionOptions,
        transform: euclid::default::Transform2D<f64>,
    ) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.stroke_text(
                text_bounds,
                text_runs,
                style,
                line_options,
                shadow_options,
                composition_options,
                transform,
            ),
            Canvas::SurfmanGL(canvas_data) => canvas_data.stroke_text(
                text_bounds,
                text_runs,
                style,
                line_options,
                shadow_options,
                composition_options,
                transform,
            ),
        }
    }

    fn draw_image(
        &mut self,
        snapshot: Snapshot,
        dest_rect: Rect<f64>,
        source_rect: Rect<f64>,
        smoothing_enabled: bool,
        shadow_options: ShadowOptions,
        composition_options: CompositionOptions,
        transform: euclid::default::Transform2D<f64>,
    ) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.draw_image(
                snapshot,
                dest_rect,
                source_rect,
                smoothing_enabled,
                shadow_options,
                composition_options,
                transform,
            ),
            Canvas::SurfmanGL(canvas_data) => canvas_data.draw_image(
                snapshot,
                dest_rect,
                source_rect,
                smoothing_enabled,
                shadow_options,
                composition_options,
                transform,
            ),
        }
    }

    fn source_surface(&mut self) -> Arc<vello_cpu::Pixmap> {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.source_surface(),
            Canvas::SurfmanGL(canvas_data) => canvas_data.source_surface(),
        }
    }

    fn draw_surface_in_canvas(
        &mut self,
        surface: Arc<vello_cpu::Pixmap>,
        dest_rect: Rect<f64>,
        source_rect: Rect<f64>,
        smoothing_enabled: bool,
        shadow_options: ShadowOptions,
        composition_options: CompositionOptions,
        transform: euclid::default::Transform2D<f64>,
    ) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.draw_surface_in_canvas(
                surface,
                dest_rect,
                source_rect,
                smoothing_enabled,
                shadow_options,
                composition_options,
                transform,
            ),
            Canvas::SurfmanGL(canvas_data) => canvas_data.draw_surface_in_canvas(
                surface,
                dest_rect,
                source_rect,
                smoothing_enabled,
                shadow_options,
                composition_options,
                transform,
            ),
        }
    }

    fn read_pixels(&mut self, read_rect: Option<Rect<u32>>) -> Snapshot {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.read_pixels(read_rect),
            Canvas::SurfmanGL(canvas_data) => canvas_data.read_pixels(read_rect),
        }
    }

    fn put_image_data(&mut self, snapshot: Snapshot, rect: Rect<u32>) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.put_image_data(snapshot, rect),
            Canvas::SurfmanGL(canvas_data) => canvas_data.put_image_data(snapshot, rect),
        }
    }

    fn update_image_rendering(&mut self, canvas_epoch: Option<servo_base::Epoch>) {
        match self {
            Canvas::VelloCPU(canvas_data) => canvas_data.update_image_rendering(canvas_epoch),
            Canvas::SurfmanGL(canvas_data) => canvas_data.update_image_rendering(canvas_epoch),
        }
    }
}
