/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::str::FromStr;

use data_url::mime::Mime;
use dom_struct::dom_struct;
use js::context::JSContext;
use js::realm::CurrentRealm;
use script_bindings::reflector::{Reflector, reflect_dom_object};
use servo_media::{ServoMedia, SupportsMediaType};

use crate::dom::bindings::codegen::Bindings::MediaCapabilitiesBinding::{
    AudioConfiguration, MediaCapabilitiesInfo, MediaCapabilitiesMethods, MediaConfiguration,
    MediaDecodingConfiguration, MediaDecodingType, MediaEncodingConfiguration, VideoConfiguration,
};
use crate::dom::bindings::error::Error;
use crate::dom::bindings::root::DomRoot;
use crate::dom::globalscope::GlobalScope;
use crate::dom::promise::{Promise, RootedPromise};

/// <https://w3c.github.io/media-capabilities/#mediacapabilities>
#[dom_struct]
pub(crate) struct MediaCapabilities {
    reflector_: Reflector,
}

impl MediaCapabilities {
    fn new_inherited() -> Self {
        Self {
            reflector_: Reflector::new(),
        }
    }

    pub(crate) fn new(cx: &mut JSContext, global: &GlobalScope) -> DomRoot<Self> {
        reflect_dom_object(cx, Box::new(Self::new_inherited()), global)
    }
}

/// <https://w3c.github.io/media-capabilities/#valid-video-mime-type>
fn validate_video_configuration(video: &VideoConfiguration) -> Result<(), Error> {
    let content_type = video.contentType.str();
    let Ok(mime) = Mime::from_str(&content_type) else {
        return Err(Error::Type(
            c"Invalid video contentType MIME type".to_owned(),
        ));
    };
    if mime.type_ != "video" || mime.subtype.is_empty() {
        return Err(Error::Type(
            c"Video contentType must be a video/* MIME type".to_owned(),
        ));
    }
    if video.width == 0 || video.height == 0 {
        return Err(Error::Type(
            c"Video width and height must be positive".to_owned(),
        ));
    }
    if video.bitrate == 0 {
        return Err(Error::Type(c"Video bitrate must be positive".to_owned()));
    }
    if *video.framerate <= 0.0 {
        return Err(Error::Type(c"Video framerate must be positive".to_owned()));
    }
    Ok(())
}

/// <https://w3c.github.io/media-capabilities/#valid-audio-mime-type>
fn validate_audio_configuration(audio: &AudioConfiguration) -> Result<(), Error> {
    let content_type = audio.contentType.str();
    let Ok(mime) = Mime::from_str(&content_type) else {
        return Err(Error::Type(
            c"Invalid audio contentType MIME type".to_owned(),
        ));
    };
    if mime.type_ != "audio" || mime.subtype.is_empty() {
        return Err(Error::Type(
            c"Audio contentType must be an audio/* MIME type".to_owned(),
        ));
    }
    if audio.bitrate == Some(0) {
        return Err(Error::Type(c"Audio bitrate must be positive".to_owned()));
    }
    if audio.samplerate == Some(0) {
        return Err(Error::Type(c"Audio samplerate must be positive".to_owned()));
    }
    Ok(())
}

/// <https://w3c.github.io/media-capabilities/#valid-media-configuration>
fn validate_media_configuration(config: &MediaConfiguration) -> Result<(), Error> {
    if config.video.is_none() && config.audio.is_none() {
        return Err(Error::Type(
            c"MediaConfiguration must include at least one of video or audio".to_owned(),
        ));
    }
    if let Some(ref video) = config.video {
        validate_video_configuration(video)?;
    }
    if let Some(ref audio) = config.audio {
        validate_audio_configuration(audio)?;
    }
    Ok(())
}

impl MediaCapabilitiesMethods<crate::DomTypeHolder> for MediaCapabilities {
    /// <https://w3c.github.io/media-capabilities/#dom-mediacapabilities-decodinginfo>
    fn DecodingInfo(
        &self,
        realm: &mut CurrentRealm,
        configuration: &MediaDecodingConfiguration,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(realm);

        if let Err(error) = validate_media_configuration(&configuration.parent) {
            promise.reject_error(realm, error);
            return promise;
        }

        // Servo does not implement Media Source Extensions yet, so report media-source as
        // unsupported honestly. For file/webrtc, query the compiled media backend directly.
        let supported = if configuration.type_ == MediaDecodingType::Media_source {
            false
        } else {
            let media = ServoMedia::get();
            let video_ok = configuration.parent.video.as_ref().is_none_or(|video| {
                media.can_play_type(&video.contentType.str()) != SupportsMediaType::No
            });
            let audio_ok = configuration.parent.audio.as_ref().is_none_or(|audio| {
                media.can_play_type(&audio.contentType.str()) != SupportsMediaType::No
            });
            video_ok && audio_ok
        };

        let info = MediaCapabilitiesInfo {
            supported,
            smooth: supported,
            powerEfficient: supported,
        };
        promise.resolve_native(realm, &info);
        promise
    }

    /// <https://w3c.github.io/media-capabilities/#dom-mediacapabilities-encodinginfo>
    fn EncodingInfo(
        &self,
        realm: &mut CurrentRealm,
        configuration: &MediaEncodingConfiguration,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(realm);

        if let Err(error) = validate_media_configuration(&configuration.parent) {
            promise.reject_error(realm, error);
            return promise;
        }

        // Servo does not currently expose a media encoding pipeline.
        let info = MediaCapabilitiesInfo {
            supported: false,
            smooth: false,
            powerEfficient: false,
        };
        promise.resolve_native(realm, &info);
        promise
    }
}
