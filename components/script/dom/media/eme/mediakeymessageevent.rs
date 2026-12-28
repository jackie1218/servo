/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::ptr;

use dom_struct::dom_struct;
use js::context::JSContext;
use js::jsapi::JSObject;
use js::rust::HandleObject;
use js::typedarray::{ArrayBufferU8, HeapArrayBuffer};
use script_bindings::reflector::reflect_dom_object_with_proto;
use script_bindings::trace::RootedTraceableBox;
use stylo_atoms::Atom;

use crate::dom::bindings::buffer_source::{HeapBufferSource, create_buffer_source};
use crate::dom::bindings::codegen::Bindings::EventBinding::EventMethods;
use crate::dom::bindings::codegen::Bindings::MediaKeyMessageEventBinding::{
    MediaKeyMessageEventInit, MediaKeyMessageEventMethods, MediaKeyMessageType,
};
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::root::DomRoot;
use crate::dom::bindings::str::DOMString;
use crate::dom::event::Event;
use crate::dom::globalscope::GlobalScope;
use crate::dom::window::Window;

/// <https://w3c.github.io/encrypted-media/#mediakeymessageevent>
#[dom_struct]
pub(crate) struct MediaKeyMessageEvent {
    event: Event,
    message_type: MediaKeyMessageType,
    #[ignore_malloc_size_of = "mozjs"]
    message: HeapBufferSource<ArrayBufferU8>,
}

impl MediaKeyMessageEvent {
    #[expect(clippy::too_many_arguments)]
    fn new_with_proto(
        cx: &mut JSContext,
        global: &GlobalScope,
        proto: Option<HandleObject>,
        type_: Atom,
        bubbles: bool,
        cancelable: bool,
        message_type: MediaKeyMessageType,
        message: RootedTraceableBox<HeapBufferSource<ArrayBufferU8>>,
    ) -> DomRoot<Self> {
        let ev = reflect_dom_object_with_proto(
            cx,
            Box::new(Self {
                event: Event::new_inherited(),
                message_type,
                message: *message.into_box(),
            }),
            global,
            proto,
        );
        ev.upcast::<Event>().init_event(type_, bubbles, cancelable);
        ev
    }

    pub(crate) fn new_from_bytes(
        cx: &mut JSContext,
        global: &GlobalScope,
        type_: Atom,
        message_type: MediaKeyMessageType,
        bytes: &[u8],
    ) -> DomRoot<Self> {
        rooted!(&in(cx) let mut array_buffer = ptr::null_mut::<JSObject>());
        create_buffer_source::<ArrayBufferU8>(cx, bytes, array_buffer.handle_mut())
            .expect("Failed to allocate ArrayBuffer for MediaKeyMessageEvent");
        let message = RootedTraceableBox::new(HeapBufferSource::<ArrayBufferU8>::new(
            array_buffer.handle(),
        ));
        Self::new_with_proto(cx, global, None, type_, false, false, message_type, message)
    }
}

impl MediaKeyMessageEventMethods<crate::DomTypeHolder> for MediaKeyMessageEvent {
    /// <https://w3c.github.io/encrypted-media/#dom-mediakeymessageevent-constructor>
    #[expect(unsafe_code)]
    fn Constructor(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
        type_: DOMString,
        init: &MediaKeyMessageEventInit,
    ) -> DomRoot<Self> {
        rooted!(&in(cx) let obj = unsafe { *init.message.underlying_object() });
        let message = RootedTraceableBox::new(HeapBufferSource::<ArrayBufferU8>::new(obj.handle()));
        Self::new_with_proto(
            cx,
            window.as_global_scope(),
            proto,
            Atom::from(type_),
            init.parent.bubbles,
            init.parent.cancelable,
            init.messageType,
            message,
        )
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeymessageevent-messagetype>
    fn MessageType(&self) -> MediaKeyMessageType {
        self.message_type
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeymessageevent-message>
    fn Message(&self) -> RootedTraceableBox<HeapArrayBuffer> {
        self.message
            .get_typed_array()
            .expect("MediaKeyMessageEvent message is always an ArrayBuffer")
    }

    /// <https://dom.spec.whatwg.org/#dom-event-istrusted>
    fn IsTrusted(&self) -> bool {
        self.upcast::<Event>().IsTrusted()
    }
}
