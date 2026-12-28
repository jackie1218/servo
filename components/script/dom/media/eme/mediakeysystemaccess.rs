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

use crate::dom::bindings::codegen::Bindings::MediaKeySystemAccessBinding::{
    MediaKeySystemAccessMethods, MediaKeySystemConfiguration, MediaKeySystemMediaCapability,
    MediaKeysRequirement,
};
use crate::dom::bindings::error::Error;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::DomRoot;
use crate::dom::bindings::str::DOMString;
use crate::dom::globalscope::GlobalScope;
use crate::dom::media::eme::mediakeys::MediaKeys;
use crate::dom::media::eme::{CLEARKEY_KEY_SYSTEM, SUPPORTED_INIT_DATA_TYPES};
use crate::dom::promise::{Promise, RootedPromise};

#[derive(Clone, JSTraceable, MallocSizeOf)]
struct SelectedMediaCapability {
    content_type: String,
    encryption_scheme: Option<String>,
    robustness: String,
}

#[derive(Clone, JSTraceable, MallocSizeOf)]
pub(crate) struct SelectedKeySystemConfiguration {
    label: String,
    init_data_types: Vec<String>,
    audio_capabilities: Vec<SelectedMediaCapability>,
    video_capabilities: Vec<SelectedMediaCapability>,
    distinctive_identifier: MediaKeysRequirement,
    persistent_state: MediaKeysRequirement,
    session_types: Vec<String>,
}

impl SelectedKeySystemConfiguration {
    fn to_idl(&self) -> MediaKeySystemConfiguration {
        MediaKeySystemConfiguration {
            label: DOMString::from(self.label.clone()),
            initDataTypes: self
                .init_data_types
                .iter()
                .cloned()
                .map(DOMString::from)
                .collect(),
            audioCapabilities: self
                .audio_capabilities
                .iter()
                .map(|cap| MediaKeySystemMediaCapability {
                    contentType: DOMString::from(cap.content_type.clone()),
                    encryptionScheme: cap.encryption_scheme.clone().map(DOMString::from),
                    robustness: DOMString::from(cap.robustness.clone()),
                })
                .collect(),
            videoCapabilities: self
                .video_capabilities
                .iter()
                .map(|cap| MediaKeySystemMediaCapability {
                    contentType: DOMString::from(cap.content_type.clone()),
                    encryptionScheme: cap.encryption_scheme.clone().map(DOMString::from),
                    robustness: DOMString::from(cap.robustness.clone()),
                })
                .collect(),
            distinctiveIdentifier: self.distinctive_identifier,
            persistentState: self.persistent_state,
            sessionTypes: Some(
                self.session_types
                    .iter()
                    .cloned()
                    .map(DOMString::from)
                    .collect(),
            ),
        }
    }
}

/// <https://w3c.github.io/encrypted-media/#mediakeysystemaccess-interface>
#[dom_struct]
pub(crate) struct MediaKeySystemAccess {
    reflector_: Reflector,
    key_system: String,
    configuration: SelectedKeySystemConfiguration,
}

impl MediaKeySystemAccess {
    fn new_inherited(key_system: String, configuration: SelectedKeySystemConfiguration) -> Self {
        Self {
            reflector_: Reflector::new(),
            key_system,
            configuration,
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        key_system: String,
        configuration: SelectedKeySystemConfiguration,
    ) -> DomRoot<Self> {
        reflect_dom_object(
            cx,
            Box::new(Self::new_inherited(key_system, configuration)),
            global,
        )
    }
}

impl MediaKeySystemAccessMethods<crate::DomTypeHolder> for MediaKeySystemAccess {
    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysystemaccess-keysystem>
    fn KeySystem(&self) -> DOMString {
        DOMString::from(self.key_system.clone())
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysystemaccess-getconfiguration>
    fn GetConfiguration(&self) -> MediaKeySystemConfiguration {
        self.configuration.to_idl()
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysystemaccess-createmediakeys>
    fn CreateMediaKeys(&self, realm: &mut CurrentRealm) -> RootedPromise {
        let promise = Promise::new_in_realm(realm);
        let media_keys = MediaKeys::new(
            realm,
            &self.global(),
            self.key_system.clone(),
            self.configuration.session_types.clone(),
        );
        promise.resolve_native(realm, &media_keys);
        promise
    }
}

fn is_supported_clearkey_mime(content_type: &str, expected_type: &str) -> bool {
    let Ok(mime) = Mime::from_str(content_type) else {
        return false;
    };
    if mime.type_ != expected_type || mime.subtype.is_empty() {
        return false;
    }

    if ServoMedia::get().can_play_type(content_type) != SupportsMediaType::No {
        return true;
    }

    // Allow standard ClearKey container MIME types so W3C ClearKey EME sessions work
    // consistently even when built with the dummy media backend.
    match expected_type {
        "audio" => matches!(
            mime.subtype.as_str(),
            "mp4" | "webm" | "ogg" | "mpeg" | "aac" | "flac" | "wav"
        ),
        "video" => matches!(mime.subtype.as_str(), "mp4" | "webm" | "ogg"),
        _ => false,
    }
}

fn filter_clearkey_capabilities(
    requested: &[MediaKeySystemMediaCapability],
    expected_type: &str,
) -> Option<Vec<SelectedMediaCapability>> {
    if requested.is_empty() {
        return Some(Vec::new());
    }

    let mut supported = Vec::new();
    for cap in requested {
        let content_type = cap.contentType.str();
        if content_type.is_empty() || !is_supported_clearkey_mime(&content_type, expected_type) {
            continue;
        }
        // ClearKey does not support non-empty hardware robustness levels.
        if !cap.robustness.is_empty() {
            continue;
        }
        // Validate optional encryptionScheme if specified.
        let encryption_scheme = cap.encryptionScheme.as_ref().map(|s| s.to_string());
        if let Some(ref scheme) = encryption_scheme
            && !matches!(scheme.as_str(), "cenc" | "cbcs" | "cbcs-1-9")
        {
            continue;
        }
        supported.push(SelectedMediaCapability {
            content_type: content_type.to_string(),
            encryption_scheme,
            robustness: String::new(),
        });
    }

    if supported.is_empty() {
        None
    } else {
        Some(supported)
    }
}

/// <https://w3c.github.io/encrypted-media/#get-supported-configuration>
fn select_clearkey_configuration(
    candidate: &MediaKeySystemConfiguration,
) -> Option<SelectedKeySystemConfiguration> {
    // ClearKey never uses a distinctive identifier or persistent state.
    if candidate.distinctiveIdentifier == MediaKeysRequirement::Required
        || candidate.persistentState == MediaKeysRequirement::Required
    {
        return None;
    }

    // Session types: default to ["temporary"] when omitted; reject unsupported types.
    let session_types = match candidate.sessionTypes {
        Some(ref requested_types) if !requested_types.is_empty() => {
            let mut accumulated = Vec::new();
            for st in requested_types {
                let st_str = st.str();
                if st_str != "temporary" {
                    return None;
                }
                if !accumulated
                    .iter()
                    .any(|existing: &String| existing == "temporary")
                {
                    accumulated.push("temporary".to_owned());
                }
            }
            accumulated
        },
        _ => vec!["temporary".to_owned()],
    };

    // Init data types: if specified, keep supported ones; fail if none survive.
    let init_data_types = if candidate.initDataTypes.is_empty() {
        Vec::new()
    } else {
        let mut supported = Vec::new();
        for init_type in &candidate.initDataTypes {
            let init_str = init_type.str();
            if SUPPORTED_INIT_DATA_TYPES.contains(&&*init_str)
                && !supported.iter().any(|s: &String| s == &*init_str)
            {
                supported.push(init_str.to_string());
            }
        }
        if supported.is_empty() {
            return None;
        }
        supported
    };

    let audio_capabilities = filter_clearkey_capabilities(&candidate.audioCapabilities, "audio")?;
    let video_capabilities = filter_clearkey_capabilities(&candidate.videoCapabilities, "video")?;

    // Per W3C EME §3.1.1, at least one capability or initDataType/config must be satisfiable.
    // Note that empty audioCapabilities and videoCapabilities are allowed when initDataTypes
    // or default configuration is requested.
    Some(SelectedKeySystemConfiguration {
        label: candidate.label.to_string(),
        init_data_types,
        audio_capabilities,
        video_capabilities,
        distinctive_identifier: MediaKeysRequirement::Not_allowed,
        persistent_state: MediaKeysRequirement::Not_allowed,
        session_types,
    })
}

/// <https://w3c.github.io/encrypted-media/#dom-navigator-requestmediakeysystemaccess>
pub(crate) fn request_media_key_system_access(
    realm: &mut CurrentRealm,
    global: &GlobalScope,
    key_system: DOMString,
    supported_configurations: Vec<MediaKeySystemConfiguration>,
) -> RootedPromise {
    let promise = Promise::new_in_realm(realm);

    // Step 1-2: Reject with TypeError if keySystem or supportedConfigurations is empty.
    let key_system_str = key_system.str();
    if key_system_str.is_empty() {
        promise.reject_error(
            realm,
            Error::Type(c"keySystem must not be empty".to_owned()),
        );
        return promise;
    }
    if supported_configurations.is_empty() {
        promise.reject_error(
            realm,
            Error::Type(c"supportedConfigurations must not be empty".to_owned()),
        );
        return promise;
    }

    // Only W3C ClearKey ("org.w3.clearkey") is supported natively.
    // Unknown or proprietary key systems (such as "com.widevine.alpha") MUST reject honestly
    // with NotSupportedError per W3C EME §3.1.
    if &*key_system_str != CLEARKEY_KEY_SYSTEM {
        promise.reject_error(
            realm,
            Error::NotSupported(Some(format!(
                "Key system '{}' is not supported",
                &*key_system_str
            ))),
        );
        return promise;
    }

    for candidate in &supported_configurations {
        if let Some(selected) = select_clearkey_configuration(candidate) {
            let access =
                MediaKeySystemAccess::new(realm, global, CLEARKEY_KEY_SYSTEM.to_owned(), selected);
            promise.resolve_native(realm, &access);
            return promise;
        }
    }

    promise.reject_error(
        realm,
        Error::NotSupported(Some(
            "None of the requested configurations were supported".into(),
        )),
    );
    promise
}
