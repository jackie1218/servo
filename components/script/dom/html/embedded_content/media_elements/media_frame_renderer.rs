/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::sync::{Arc, Mutex, RwLock, Weak};

use euclid::default::Size2D;
use layout_api::MediaFrame;
use media::{GLPlayerMsg, GLPlayerMsgForward, WindowGLContext};
use paint_api::{CrossProcessPaintApi, ImageUpdate, SerializableImageData};
use pixels::RasterImage;
use servo_base::generic_channel::{GenericCallback, GenericSharedMemory};
use servo_base::id::WebViewId;
use servo_media::player::video::{VideoFrame, VideoFrameRenderer};
use webrender_api::{
    ExternalImageData, ExternalImageId, ExternalImageType, ImageBufferKind, ImageDescriptor,
    ImageDescriptorFlags, ImageFormat, ImageKey,
};

use crate::tasks::task_source::SendableTaskSource;

#[derive(MallocSizeOf, PartialEq)]
enum FrameStatus {
    Locked,
    Unlocked,
}

#[derive(MallocSizeOf)]
pub(crate) struct FrameHolder {
    status: FrameStatus,
    frame: VideoFrame,
    pending_frame: Option<VideoFrame>,
}

impl FrameHolder {
    fn new(frame: VideoFrame) -> FrameHolder {
        FrameHolder {
            status: FrameStatus::Unlocked,
            frame,
            pending_frame: None,
        }
    }

    fn lock(&mut self) {
        if self.status == FrameStatus::Unlocked {
            self.status = FrameStatus::Locked;
        }
    }

    fn unlock(&mut self) {
        if self.status == FrameStatus::Locked {
            self.status = FrameStatus::Unlocked;
            if let Some(pending_frame) = self.pending_frame.take() {
                self.frame = pending_frame;
            }
        }
    }

    fn set(&mut self, new_frame: VideoFrame) {
        if self.status == FrameStatus::Unlocked {
            self.frame = new_frame;
            self.pending_frame = None;
        } else {
            self.pending_frame = Some(new_frame);
        }
    }

    fn get(&self) -> (u32, Size2D<i32>, usize) {
        if self.status == FrameStatus::Locked {
            if !self.frame.is_gl_texture() {
                return (0, Size2D::zero(), 0);
            }
            (
                self.frame.get_texture_id(),
                Size2D::new(self.frame.get_width(), self.frame.get_height()),
                0,
            )
        } else {
            unreachable!();
        }
    }

    pub(crate) fn get_frame(&self) -> VideoFrame {
        self.frame.clone()
    }
}

#[derive(MallocSizeOf)]
pub(crate) struct MediaFrameRenderer {
    webview_id: WebViewId,
    player_id: Option<usize>,
    #[conditional_malloc_size_of]
    glplayer_id: Arc<RwLock<Option<u64>>>,
    paint_api: CrossProcessPaintApi,
    player_context: WindowGLContext,
    current_frame: Option<MediaFrame>,
    old_frame: Option<ImageKey>,
    very_old_frame: Option<ImageKey>,
    current_frame_holder: Option<FrameHolder>,
    #[conditional_malloc_size_of]
    gl_frame_holder: Arc<Mutex<Option<FrameHolder>>>,
    /// <https://html.spec.whatwg.org/multipage/#poster-frame>
    poster_frame: Option<MediaFrame>,
}

impl MediaFrameRenderer {
    pub(crate) fn new(
        webview_id: WebViewId,
        paint_api: CrossProcessPaintApi,
        player_context: WindowGLContext,
    ) -> Self {
        Self {
            webview_id,
            player_id: None,
            glplayer_id: Arc::new(RwLock::new(None)),
            paint_api,
            player_context,
            current_frame: None,
            old_frame: None,
            very_old_frame: None,
            current_frame_holder: None,
            gl_frame_holder: Arc::new(Mutex::new(None)),
            poster_frame: None,
        }
    }

    pub(crate) fn current_frame(&self) -> Option<MediaFrame> {
        self.current_frame
    }

    pub(crate) fn poster_frame(&self) -> Option<MediaFrame> {
        self.poster_frame
    }

    pub(crate) fn current_frame_holder(&self) -> Option<&FrameHolder> {
        self.current_frame_holder.as_ref()
    }

    fn image_data_for_frame(&self, frame: &VideoFrame) -> SerializableImageData {
        self.glplayer_id
            .read()
            .unwrap()
            .filter(|_| frame.is_gl_texture())
            .map(|glplayer_id| {
                let texture_target = if frame.is_external_oes() {
                    ImageBufferKind::TextureExternal
                } else {
                    ImageBufferKind::Texture2D
                };

                SerializableImageData::External(ExternalImageData {
                    id: ExternalImageId(glplayer_id),
                    channel_index: 0,
                    image_type: ExternalImageType::TextureHandle(texture_target),
                    normalized_uvs: false,
                })
            })
            .unwrap_or_else(|| {
                SerializableImageData::Raw(GenericSharedMemory::from_arc_vec(frame.get_data()))
            })
    }

    fn set_current_frame_holder(&mut self, frame: VideoFrame) {
        let gl_frame = if frame.is_gl_texture() {
            Some(frame.clone())
        } else {
            None
        };

        self.current_frame_holder
            .get_or_insert_with(|| FrameHolder::new(frame.clone()))
            .set(frame);

        let mut gl_holder = self.gl_frame_holder.lock().unwrap();
        if let Some(gl_frame) = gl_frame {
            gl_holder
                .get_or_insert_with(|| FrameHolder::new(gl_frame.clone()))
                .set(gl_frame);
        } else {
            *gl_holder = None;
        }
    }

    pub(crate) fn setup(
        &mut self,
        player_id: usize,
        _task_source: SendableTaskSource,
        weak_video_renderer: Weak<Mutex<MediaFrameRenderer>>,
    ) {
        self.player_id = Some(player_id);
        let glplayer_id = self.glplayer_id.clone();
        let gl_frame_holder = self.gl_frame_holder.clone();
        let callback = GenericCallback::new(move |message| {
            let Ok(message) = message else {
                return;
            };
            trace!("GLPlayer message {:?}", message);

            match message {
                GLPlayerMsgForward::Lock(sender) => {
                    let response = if weak_video_renderer.strong_count() > 0 {
                        if let Some(holder) = gl_frame_holder.lock().unwrap().as_mut() {
                            holder.lock();
                            holder.get()
                        } else {
                            (0, Size2D::zero(), 0)
                        }
                    } else {
                        (0, Size2D::zero(), 0)
                    };
                    let _ = sender.send(response);
                },
                GLPlayerMsgForward::Unlock() => {
                    if let Some(holder) = gl_frame_holder.lock().unwrap().as_mut() {
                        holder.unlock();
                    }
                },
                GLPlayerMsgForward::PlayerId(id) => {
                    if weak_video_renderer.strong_count() == 0 {
                        return;
                    }
                    let mut glplayer_id = glplayer_id.write().unwrap();
                    if let Some(already_set_id) = *glplayer_id {
                        error!(
                            "Player id already set to {already_set_id} will be replaced with {id}"
                        );
                    }
                    *glplayer_id = Some(id);
                },
            }
        })
        .expect("Could not create callback");

        if let Some(glplayer_thread_sender) = &self.player_context.glplayer_thread_sender {
            let _ = glplayer_thread_sender.send(GLPlayerMsg::RegisterPlayer(callback));
        }
    }

    pub(crate) fn reset(&mut self) {
        self.player_id = None;

        if let Some(glplayer_id) = self.glplayer_id.write().unwrap().take() {
            self.player_context
                .send(GLPlayerMsg::UnregisterPlayer(glplayer_id));
        }

        self.current_frame_holder = None;
        *self.gl_frame_holder.lock().unwrap() = None;
        self.gl_frame_holder = Arc::new(Mutex::new(None));

        let mut updates = smallvec::smallvec![];

        if let Some(current_frame) = self.current_frame.take() {
            updates.push(ImageUpdate::DeleteImage(current_frame.image_key));
        }

        if let Some(old_image_key) = self.old_frame.take() {
            updates.push(ImageUpdate::DeleteImage(old_image_key));
        }

        if let Some(very_old_image_key) = self.very_old_frame.take() {
            updates.push(ImageUpdate::DeleteImage(very_old_image_key));
        }

        if !updates.is_empty() {
            self.paint_api
                .update_images(self.webview_id.into(), updates);
        }
    }

    pub(crate) fn set_poster_frame(&mut self, image: Option<Arc<RasterImage>>) {
        self.poster_frame = image.and_then(|image| {
            image.id.map(|image_key| MediaFrame {
                image_key,
                width: image.metadata.width as i32,
                height: image.metadata.height as i32,
                load_time: image.load_time,
            })
        });
    }
}

impl Drop for MediaFrameRenderer {
    fn drop(&mut self) {
        self.reset();
    }
}

impl VideoFrameRenderer for MediaFrameRenderer {
    fn render(&mut self, frame: VideoFrame) {
        if self.player_id.is_none() ||
            (frame.is_gl_texture() && self.glplayer_id.read().unwrap().is_none())
        {
            return;
        }

        let mut updates = smallvec::smallvec![];

        if let Some(old_image_key) =
            std::mem::replace(&mut self.very_old_frame, self.old_frame.take())
        {
            updates.push(ImageUpdate::DeleteImage(old_image_key));
        }

        let format = if frame.is_gl_texture() {
            ImageFormat::RGBA8
        } else {
            ImageFormat::BGRA8
        };

        let descriptor = ImageDescriptor::new(
            frame.get_width(),
            frame.get_height(),
            format,
            ImageDescriptorFlags::empty(),
        );

        match self.current_frame {
            Some(current_frame)
                if current_frame.width == frame.get_width() &&
                    current_frame.height == frame.get_height() =>
            {
                let image_data = self.image_data_for_frame(&frame);
                updates.push(ImageUpdate::UpdateImage(
                    current_frame.image_key,
                    descriptor,
                    image_data,
                    None,
                ));

                self.set_current_frame_holder(frame);

                if let Some(old_image_key) = self.old_frame.take() {
                    updates.push(ImageUpdate::DeleteImage(old_image_key));
                }
            },
            Some(current_frame) => {
                self.old_frame = Some(current_frame.image_key);

                let Some(new_image_key) =
                    self.paint_api.generate_image_key_blocking(self.webview_id)
                else {
                    return;
                };

                /* update current_frame */
                self.current_frame = Some(MediaFrame {
                    image_key: new_image_key,
                    width: frame.get_width(),
                    height: frame.get_height(),
                    load_time: current_frame.load_time,
                });

                let image_data = self.image_data_for_frame(&frame);
                self.set_current_frame_holder(frame);

                updates.push(ImageUpdate::AddImage(
                    new_image_key,
                    descriptor,
                    image_data,
                    false,
                ));
            },
            None => {
                let Some(image_key) = self.paint_api.generate_image_key_blocking(self.webview_id)
                else {
                    return;
                };

                self.current_frame = Some(MediaFrame {
                    image_key,
                    width: frame.get_width(),
                    height: frame.get_height(),
                    load_time: None,
                });

                let image_data = self.image_data_for_frame(&frame);
                self.set_current_frame_holder(frame);

                updates.push(ImageUpdate::AddImage(
                    image_key, descriptor, image_data, false,
                ));
            },
        }
        self.paint_api
            .update_images(self.webview_id.into(), updates);
    }
}
