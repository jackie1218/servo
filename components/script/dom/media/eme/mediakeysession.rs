/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::Cell;

use dom_struct::dom_struct;
use js::context::JSContext;
use js::realm::CurrentRealm;
use script_bindings::cell::DomRefCell;
use script_bindings::reflector::reflect_dom_object;
use stylo_atoms::Atom;
use uuid::Uuid;

use crate::dom::bindings::buffer_source::get_buffer_source_copy;
use crate::dom::bindings::codegen::Bindings::MediaKeyMessageEventBinding::MediaKeyMessageType;
use crate::dom::bindings::codegen::Bindings::MediaKeySessionBinding::MediaKeySessionMethods;
use crate::dom::bindings::codegen::Bindings::MediaKeyStatusMapBinding::MediaKeyStatus;
use crate::dom::bindings::codegen::Bindings::MediaKeySystemAccessBinding::MediaKeySessionType;
use crate::dom::bindings::codegen::UnionTypes::ArrayBufferViewOrArrayBuffer;
use crate::dom::bindings::error::Error;
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::refcounted::Trusted;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::DOMString;
use crate::dom::event::{Event, EventBubbles, EventCancelable};
use crate::dom::eventtarget::EventTarget;
use crate::dom::globalscope::GlobalScope;
use crate::dom::media::eme::mediakeymessageevent::MediaKeyMessageEvent;
use crate::dom::media::eme::mediakeystatusmap::MediaKeyStatusMap;
use crate::dom::media::eme::{
    build_clearkey_license_request, parse_clearkey_init_data, parse_clearkey_license_response,
};
use crate::dom::promise::{Promise, RootedPromise, TracedPromise};

/// <https://w3c.github.io/encrypted-media/#mediakeysession-interface>
#[dom_struct]
pub(crate) struct MediaKeySession {
    eventtarget: EventTarget,
    session_type: MediaKeySessionType,
    session_id: DomRefCell<String>,
    expiration: Cell<f64>,
    closed: TracedPromise,
    is_closed: Cell<bool>,
    uninitialized: Cell<bool>,
    callable: Cell<bool>,
    key_statuses: Dom<MediaKeyStatusMap>,
    stored_keys: DomRefCell<Vec<(Vec<u8>, Vec<u8>)>>,
}

impl MediaKeySession {
    fn new_inherited(
        session_type: MediaKeySessionType,
        closed: TracedPromise,
        key_statuses: &MediaKeyStatusMap,
    ) -> Self {
        Self {
            eventtarget: EventTarget::new_inherited(),
            session_type,
            session_id: DomRefCell::new(String::new()),
            expiration: Cell::new(f64::NAN),
            closed,
            is_closed: Cell::new(false),
            uninitialized: Cell::new(true),
            callable: Cell::new(false),
            key_statuses: Dom::from_ref(key_statuses),
            stored_keys: DomRefCell::new(Vec::new()),
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        session_type: MediaKeySessionType,
    ) -> DomRoot<Self> {
        let closed = Promise::new(cx, global);
        let key_statuses = MediaKeyStatusMap::new(cx, global);
        reflect_dom_object(
            cx,
            Box::new(Self::new_inherited(
                session_type,
                closed.to_traced(),
                &key_statuses,
            )),
            global,
        )
    }

    fn queue_message_event(&self, message_type: MediaKeyMessageType, message_bytes: Vec<u8>) {
        let this = Trusted::new(self);
        self.global()
            .task_manager()
            .media_element_task_source()
            .queue(task!(eme_fire_message_event: move |cx| {
                let this = this.root();
                let global = this.global();
                let event = MediaKeyMessageEvent::new_from_bytes(
                    cx,
                    &global,
                    atom!("message"),
                    message_type,
                    &message_bytes,
                );
                event.upcast::<Event>().fire(cx, this.upcast());
            }));
    }

    fn queue_keystatuseschange_event(&self) {
        let this = Trusted::new(self);
        self.global()
            .task_manager()
            .media_element_task_source()
            .queue(task!(eme_fire_keystatuseschange_event: move |cx| {
                let this = this.root();
                let global = this.global();
                let event = Event::new(
                    cx,
                    &global,
                    Atom::from("keystatuseschange"),
                    EventBubbles::DoesNotBubble,
                    EventCancelable::NotCancelable,
                );
                event.fire(cx, this.upcast());
            }));
    }
}

impl MediaKeySessionMethods<crate::DomTypeHolder> for MediaKeySession {
    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysession-sessionid>
    fn SessionId(&self) -> DOMString {
        DOMString::from(self.session_id.borrow().clone())
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysession-expiration>
    fn Expiration(&self) -> f64 {
        self.expiration.get()
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysession-closed>
    fn Closed(&self, cx: &JSContext) -> RootedPromise {
        self.closed.root(cx)
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysession-keystatuses>
    fn KeyStatuses(&self) -> DomRoot<MediaKeyStatusMap> {
        DomRoot::from_ref(&*self.key_statuses)
    }

    // https://w3c.github.io/encrypted-media/#dom-mediakeysession-onkeystatuseschange
    event_handler!(
        keystatuseschange,
        GetOnkeystatuseschange,
        SetOnkeystatuseschange
    );

    // https://w3c.github.io/encrypted-media/#dom-mediakeysession-onmessage
    event_handler!(message, GetOnmessage, SetOnmessage);

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysession-generaterequest>
    fn GenerateRequest(
        &self,
        realm: &mut CurrentRealm,
        init_data_type: DOMString,
        init_data: ArrayBufferViewOrArrayBuffer,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(realm);

        // Step 3: If this object's uninitialized value is false, return a promise rejected with InvalidStateError.
        if !self.uninitialized.get() {
            promise.reject_error(
                realm,
                Error::InvalidState(Some("MediaKeySession is already initialized".into())),
            );
            return promise;
        }

        // Step 5: If initDataType is the empty string, return a promise rejected with TypeError.
        let init_data_type_str = init_data_type.str();
        if init_data_type_str.is_empty() {
            promise.reject_error(
                realm,
                Error::Type(c"initDataType must not be empty".to_owned()),
            );
            return promise;
        }

        // Step 6: Copy initData; if empty, reject with TypeError.
        let init_data_bytes = get_buffer_source_copy((&init_data).into());
        if init_data_bytes.is_empty() {
            promise.reject_error(realm, Error::Type(c"initData must not be empty".to_owned()));
            return promise;
        }

        // Parse ClearKey initData ("keyids", "cenc", or "webm").
        let kids = match parse_clearkey_init_data(&init_data_type_str, &init_data_bytes) {
            Ok(kids) => kids,
            Err(error) => {
                promise.reject_error(realm, error);
                return promise;
            },
        };

        // Mark initialized & callable, assign unique sessionId.
        self.uninitialized.set(false);
        self.callable.set(true);
        *self.session_id.borrow_mut() = Uuid::new_v4().to_string();

        // Queue a task to fire the "message" MediaKeyMessageEvent with the ClearKey license request.
        let message_bytes = build_clearkey_license_request(&kids, self.session_type);
        self.queue_message_event(MediaKeyMessageType::License_request, message_bytes);

        promise.resolve_native(realm, &());
        promise
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysession-load>
    fn Load(&self, realm: &mut CurrentRealm, session_id: DOMString) -> RootedPromise {
        let promise = Promise::new_in_realm(realm);

        if !self.uninitialized.get() {
            promise.reject_error(
                realm,
                Error::InvalidState(Some("MediaKeySession is already initialized".into())),
            );
            return promise;
        }
        if session_id.is_empty() {
            promise.reject_error(
                realm,
                Error::Type(c"sessionId must not be empty".to_owned()),
            );
            return promise;
        }
        if self.session_type == MediaKeySessionType::Temporary {
            promise.reject_error(
                realm,
                Error::Type(c"Temporary MediaKeySession cannot be loaded".to_owned()),
            );
            return promise;
        }

        promise.resolve_native(realm, &false);
        promise
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysession-update>
    fn Update(
        &self,
        realm: &mut CurrentRealm,
        response: ArrayBufferViewOrArrayBuffer,
    ) -> RootedPromise {
        let promise = Promise::new_in_realm(realm);

        if !self.callable.get() || self.is_closed.get() {
            promise.reject_error(
                realm,
                Error::InvalidState(Some("MediaKeySession is not callable".into())),
            );
            return promise;
        }

        let response_bytes = get_buffer_source_copy((&response).into());
        if response_bytes.is_empty() {
            promise.reject_error(realm, Error::Type(c"response must not be empty".to_owned()));
            return promise;
        }

        let keys = match parse_clearkey_license_response(&response_bytes, self.session_type) {
            Ok(keys) => keys,
            Err(error) => {
                promise.reject_error(realm, error);
                return promise;
            },
        };

        {
            let mut stored = self.stored_keys.borrow_mut();
            for (kid, key) in keys {
                self.key_statuses
                    .set_status(kid.clone(), MediaKeyStatus::Usable);
                if let Some(existing) = stored.iter_mut().find(|(id, _)| *id == kid) {
                    existing.1 = key;
                } else {
                    stored.push((kid, key));
                }
            }
        }

        self.queue_keystatuseschange_event();
        promise.resolve_native(realm, &());
        promise
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysession-close>
    fn Close(&self, realm: &mut CurrentRealm) -> RootedPromise {
        let promise = Promise::new_in_realm(realm);

        if self.is_closed.get() {
            promise.resolve_native(realm, &());
            return promise;
        }

        if !self.callable.get() {
            promise.reject_error(
                realm,
                Error::InvalidState(Some("MediaKeySession is not callable".into())),
            );
            return promise;
        }

        self.callable.set(false);
        self.is_closed.set(true);
        self.stored_keys.borrow_mut().clear();
        if self.key_statuses.clear() {
            self.queue_keystatuseschange_event();
        }
        self.closed.root(realm).resolve_native(realm, &());
        promise.resolve_native(realm, &());
        promise
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeysession-remove>
    fn Remove(&self, realm: &mut CurrentRealm) -> RootedPromise {
        let promise = Promise::new_in_realm(realm);

        if !self.callable.get() || self.is_closed.get() {
            promise.reject_error(
                realm,
                Error::InvalidState(Some("MediaKeySession is not callable".into())),
            );
            return promise;
        }

        self.stored_keys.borrow_mut().clear();
        if self.key_statuses.clear() {
            self.queue_keystatuseschange_event();
        }
        promise.resolve_native(realm, &());
        promise
    }
}
