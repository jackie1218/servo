/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use dom_struct::dom_struct;
use js::context::JSContext;
use js::realm::CurrentRealm;
use script_bindings::reflector::{Reflector, reflect_dom_object};

use crate::dom::bindings::buffer_source::get_buffer_source_copy;
use crate::dom::bindings::codegen::Bindings::MediaKeyStatusMapBinding::MediaKeyStatus;
use crate::dom::bindings::codegen::Bindings::MediaKeySystemAccessBinding::MediaKeySessionType;
use crate::dom::bindings::codegen::Bindings::MediaKeysBinding::{
    MediaKeysMethods, MediaKeysPolicy,
};
use crate::dom::bindings::codegen::UnionTypes::ArrayBufferViewOrArrayBuffer;
use crate::dom::bindings::error::{Error, Fallible};
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::DomRoot;
use crate::dom::globalscope::GlobalScope;
use crate::dom::media::eme::mediakeysession::MediaKeySession;
use crate::dom::promise::{Promise, RootedPromise};

/// <https://w3c.github.io/encrypted-media/#mediakeys-interface>
#[dom_struct]
pub(crate) struct MediaKeys {
    reflector_: Reflector,
    key_system: String,
    supported_session_types: Vec<String>,
}

impl MediaKeys {
    fn new_inherited(key_system: String, supported_session_types: Vec<String>) -> Self {
        Self {
            reflector_: Reflector::new(),
            key_system,
            supported_session_types,
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        key_system: String,
        supported_session_types: Vec<String>,
    ) -> DomRoot<Self> {
        reflect_dom_object(
            cx,
            Box::new(Self::new_inherited(key_system, supported_session_types)),
            global,
        )
    }
}

impl MediaKeysMethods<crate::DomTypeHolder> for MediaKeys {
    /// <https://w3c.github.io/encrypted-media/#dom-mediakeys-createsession>
    fn CreateSession(
        &self,
        cx: &mut JSContext,
        session_type: MediaKeySessionType,
    ) -> Fallible<DomRoot<MediaKeySession>> {
        let session_type_str = match session_type {
            MediaKeySessionType::Temporary => "temporary",
            MediaKeySessionType::Persistent_license => "persistent-license",
        };
        if !self
            .supported_session_types
            .iter()
            .any(|supported| supported == session_type_str)
        {
            return Err(Error::NotSupported(Some(format!(
                "Key system '{}' does not support session type '{session_type_str}'",
                self.key_system
            ))));
        }

        Ok(MediaKeySession::new(cx, &self.global(), session_type))
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeys-setservercertificate>
    fn SetServerCertificate(
        &self,
        realm: &mut CurrentRealm,
        server_certificate: ArrayBufferViewOrArrayBuffer,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(realm);
        let bytes = get_buffer_source_copy((&server_certificate).into());
        if bytes.is_empty() {
            promise.reject_error(
                realm,
                Error::Type(c"serverCertificate must not be empty".to_owned()),
            );
            return promise;
        }

        // ClearKey does not support server certificates; resolve with false per W3C EME §5.1.
        promise.resolve_native(realm, &false);
        promise
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeys-getstatusforpolicy>
    fn GetStatusForPolicy(
        &self,
        realm: &mut CurrentRealm,
        policy: &MediaKeysPolicy,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(realm);
        let status = if policy.minHdcpVersion.is_empty() {
            MediaKeyStatus::Usable
        } else {
            MediaKeyStatus::Output_restricted
        };
        promise.resolve_native(realm, &status);
        promise
    }
}
