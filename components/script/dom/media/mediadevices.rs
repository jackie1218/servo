/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use dom_struct::dom_struct;
use embedder_traits::AllowOrDeny;
use js::context::JSContext;
use js::realm::CurrentRealm;
use script_bindings::reflector::reflect_dom_object;
use servo_base::generic_channel::GenericCallback;
use servo_media::ServoMedia;
use servo_media::streams::MediaStreamType;
use servo_media::streams::capture::{Constrain, ConstrainRange, MediaTrackConstraintSet};

use crate::conversions::Convert;
use crate::dom::bindings::codegen::Bindings::MediaDevicesBinding::{
    MediaDevicesMethods, MediaStreamConstraints,
};
use crate::dom::bindings::codegen::Bindings::PermissionStatusBinding::{
    PermissionName, PermissionState,
};
use crate::dom::bindings::codegen::Bindings::WindowBinding::WindowMethods;
use crate::dom::bindings::codegen::UnionTypes::{
    BooleanOrMediaTrackConstraints, ClampedUnsignedLongOrConstrainULongRange as ConstrainULong,
    DoubleOrConstrainDoubleRange as ConstrainDouble,
};
use crate::dom::bindings::error::Error;
use crate::dom::bindings::refcounted::{Trusted, TrustedPromise};
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::DomRoot;
use crate::dom::eventtarget::EventTarget;
use crate::dom::globalscope::GlobalScope;
use crate::dom::media::mediadeviceinfo::MediaDeviceInfo;
use crate::dom::media::mediastream::MediaStream;
use crate::dom::media::mediastreamtrack::MediaStreamTrack;
use crate::dom::permissions::{
    AsyncPermissionRequest, descriptor_permission_state, record_permission_request_result,
    request_permission_to_use_async,
};
use crate::dom::promise::{Promise, RootedPromise};

#[dom_struct]
pub(crate) struct MediaDevices {
    eventtarget: EventTarget,
}

impl MediaDevices {
    pub(crate) fn new_inherited() -> MediaDevices {
        MediaDevices {
            eventtarget: EventTarget::new_inherited(),
        }
    }

    pub(crate) fn new(cx: &mut JSContext, global: &GlobalScope) -> DomRoot<MediaDevices> {
        reflect_dom_object(cx, Box::new(MediaDevices::new_inherited()), global)
    }

    fn resolve_user_media_stream(
        &self,
        cx: &mut JSContext,
        promise: &RootedPromise,
        audio_constraints: Option<MediaTrackConstraintSet>,
        video_constraints: Option<MediaTrackConstraintSet>,
    ) {
        let media = ServoMedia::get();
        let global = self.global();
        let stream = MediaStream::new(cx, &global);
        if let Some(constraints) = audio_constraints &&
            let Some(audio) = media.create_audioinput_stream(constraints)
        {
            let track = MediaStreamTrack::new(cx, &global, audio, MediaStreamType::Audio);
            stream.add_track(&track);
        }
        if let Some(constraints) = video_constraints &&
            let Some(video) = media.create_videoinput_stream(constraints)
        {
            let track = MediaStreamTrack::new(cx, &global, video, MediaStreamType::Video);
            stream.add_track(&track);
        }
        promise.resolve_native(cx, &stream);
    }

    fn request_next_media_permission(
        &self,
        cx: &mut JSContext,
        promise: RootedPromise,
        mut pending_permissions: Vec<PermissionName>,
        audio_constraints: Option<MediaTrackConstraintSet>,
        video_constraints: Option<MediaTrackConstraintSet>,
    ) {
        let global = self.global();
        while let Some(permission_name) = pending_permissions.pop() {
            match descriptor_permission_state(permission_name, Some(&global)) {
                PermissionState::Granted => continue,
                PermissionState::Denied => {
                    promise.reject_error(
                        cx,
                        Error::NotAllowed(Some(
                            "User denied access to requested media devices".into(),
                        )),
                    );
                    return;
                },
                PermissionState::Prompt => {
                    if global.webview_id().is_none() {
                        promise.reject_error(
                            cx,
                            Error::NotAllowed(Some(
                                "User denied access to requested media devices".into(),
                            )),
                        );
                        return;
                    }
                    let this = Trusted::new(self);
                    let task_source = global
                        .task_manager()
                        .media_element_task_source()
                        .to_sendable();
                    let mut pending_state = Some((
                        TrustedPromise::from(&promise),
                        pending_permissions,
                        audio_constraints,
                        video_constraints,
                    ));
                    let callback = GenericCallback::new(move |response: Result<AllowOrDeny, _>| {
                        let Some((
                            trusted_promise,
                            remaining,
                            audio_constraints,
                            video_constraints,
                        )) = pending_state.take()
                        else {
                            return;
                        };
                        let this = this.clone();
                        task_source.queue(task!(get_user_media_permission_response: move |cx| {
                            let this = this.root();
                            let promise = trusted_promise.root(cx);
                            let state = match response {
                                Ok(response) => record_permission_request_result(
                                    permission_name,
                                    &this.global(),
                                    response,
                                ),
                                Err(_) => PermissionState::Denied,
                            };
                            if state == PermissionState::Granted {
                                this.request_next_media_permission(
                                    cx,
                                    promise,
                                    remaining,
                                    audio_constraints,
                                    video_constraints,
                                );
                            } else {
                                promise.reject_error(
                                    cx,
                                    Error::NotAllowed(Some(
                                        "User denied access to requested media devices".into(),
                                    )),
                                );
                            }
                        }));
                    })
                    .expect("Could not create MediaDevices permission callback.");

                    if let AsyncPermissionRequest::Settled(state) =
                        request_permission_to_use_async(permission_name, &global, callback) &&
                        state != PermissionState::Granted
                    {
                        promise.reject_error(
                            cx,
                            Error::NotAllowed(Some(
                                "User denied access to requested media devices".into(),
                            )),
                        );
                    }
                    return;
                },
            }
        }
        self.resolve_user_media_stream(cx, &promise, audio_constraints, video_constraints);
    }
}

impl MediaDevicesMethods<crate::DomTypeHolder> for MediaDevices {
    /// <https://w3c.github.io/mediacapture-main/#dom-mediadevices-getusermedia>
    fn GetUserMedia(
        &self,
        cx: &mut CurrentRealm,
        constraints: &MediaStreamConstraints,
    ) -> RootedPromise {
        let p = Promise::new_in_realm(cx);
        let audio_constraints = convert_constraints(&constraints.audio);
        let video_constraints = convert_constraints(&constraints.video);

        // Step 4: If requestedMediaTypes is the empty set, return a promise rejected with TypeError.
        if audio_constraints.is_none() && video_constraints.is_none() {
            p.reject_error(
                cx,
                Error::Type(c"At least one of audio or video must be requested".to_owned()),
            );
            return p;
        }

        let global = self.global();
        if !global.is_secure_context() {
            p.reject_error(
                cx,
                Error::NotAllowed(Some("getUserMedia requires a secure context".into())),
            );
            return p;
        }

        let document = global.as_window().Document();
        if !document.is_fully_active() {
            p.reject_error(
                cx,
                Error::InvalidState(Some("Document is not fully active".into())),
            );
            return p;
        }

        // Collect required permissions (popped in reverse order: microphone then camera).
        let mut pending_permissions = Vec::new();
        if video_constraints.is_some() {
            pending_permissions.push(PermissionName::Camera);
        }
        if audio_constraints.is_some() {
            pending_permissions.push(PermissionName::Microphone);
        }

        self.request_next_media_permission(
            cx,
            p.clone(),
            pending_permissions,
            audio_constraints,
            video_constraints,
        );
        p
    }

    /// <https://w3c.github.io/mediacapture-main/#dom-mediadevices-enumeratedevices>
    fn EnumerateDevices(&self, cx: &mut JSContext) -> RootedPromise {
        // Step 1.
        let mut realm = CurrentRealm::assert(cx);
        let p = Promise::new_in_realm(&mut realm);

        // Step 2.
        // XXX These steps should be run in parallel.
        // XXX Steps 2.1 - 2.4

        // Step 2.5
        let global = self.global();
        let has_device_info_permission =
            descriptor_permission_state(PermissionName::Camera, Some(&global)) ==
                PermissionState::Granted ||
                descriptor_permission_state(PermissionName::Microphone, Some(&global)) ==
                    PermissionState::Granted;

        let media = ServoMedia::get();
        let device_monitor = media.get_device_monitor();
        let result_list = device_monitor
            .enumerate_devices()
            .map(|devices| {
                devices
                    .iter()
                    .map(|device| {
                        // Per W3C Media Capture & Streams §10.2.1, hide device labels and IDs
                        // until camera or microphone permission has been granted.
                        let (device_id, label) = if has_device_info_permission {
                            (device.device_id.as_str(), device.label.as_str())
                        } else {
                            ("", "")
                        };
                        // XXX The media backend has no way to group devices yet.
                        MediaDeviceInfo::new(
                            cx,
                            &global,
                            device_id,
                            device.kind.convert(),
                            label,
                            "",
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        p.resolve_native(cx, &result_list);

        // Step 3.
        p
    }
}

fn convert_constraints(js: &BooleanOrMediaTrackConstraints) -> Option<MediaTrackConstraintSet> {
    match js {
        BooleanOrMediaTrackConstraints::Boolean(false) => None,
        BooleanOrMediaTrackConstraints::Boolean(true) => Some(Default::default()),
        BooleanOrMediaTrackConstraints::MediaTrackConstraints(c) => Some(MediaTrackConstraintSet {
            height: c.parent.height.as_ref().and_then(convert_culong),
            width: c.parent.width.as_ref().and_then(convert_culong),
            aspect: c.parent.aspectRatio.as_ref().and_then(convert_cdouble),
            frame_rate: c.parent.frameRate.as_ref().and_then(convert_cdouble),
            sample_rate: c.parent.sampleRate.as_ref().and_then(convert_culong),
        }),
    }
}

fn convert_culong(js: &ConstrainULong) -> Option<Constrain<u32>> {
    match js {
        ConstrainULong::ClampedUnsignedLong(val) => Some(Constrain::Value(*val)),
        ConstrainULong::ConstrainULongRange(range) => {
            if range.parent.min.is_some() || range.parent.max.is_some() {
                Some(Constrain::Range(ConstrainRange {
                    min: range.parent.min,
                    max: range.parent.max,
                    ideal: range.ideal,
                }))
            } else {
                range.exact.map(Constrain::Value)
            }
        },
    }
}

fn convert_cdouble(js: &ConstrainDouble) -> Option<Constrain<f64>> {
    match js {
        ConstrainDouble::Double(val) => Some(Constrain::Value(**val)),
        ConstrainDouble::ConstrainDoubleRange(range) => {
            if range.parent.min.is_some() || range.parent.max.is_some() {
                Some(Constrain::Range(ConstrainRange {
                    min: range.parent.min.map(|x| *x),
                    max: range.parent.max.map(|x| *x),
                    ideal: range.ideal.map(|x| *x),
                }))
            } else {
                range.exact.map(|exact| Constrain::Value(*exact))
            }
        },
    }
}
