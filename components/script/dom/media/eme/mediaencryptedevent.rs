/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use dom_struct::dom_struct;
use js::context::JSContext;
use js::rust::HandleObject;
use js::typedarray::{ArrayBufferU8, HeapArrayBuffer};
use script_bindings::domstring::TracedDOMString;
use script_bindings::reflector::reflect_dom_object_with_proto;
use script_bindings::trace::RootedTraceableBox;
use stylo_atoms::Atom;

use crate::dom::bindings::buffer_source::HeapBufferSource;
use crate::dom::bindings::codegen::Bindings::EventBinding::EventMethods;
use crate::dom::bindings::codegen::Bindings::MediaEncryptedEventBinding::{
    MediaEncryptedEventInit, MediaEncryptedEventMethods,
};
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::root::DomRoot;
use crate::dom::bindings::str::DOMString;
use crate::dom::event::Event;
use crate::dom::globalscope::GlobalScope;
use crate::dom::window::Window;

/// <https://w3c.github.io/encrypted-media/#mediaencryptedevent>
#[dom_struct]
pub(crate) struct MediaEncryptedEvent {
    event: Event,
    init_data_type: TracedDOMString,
    #[ignore_malloc_size_of = "mozjs"]
    init_data: Option<HeapBufferSource<ArrayBufferU8>>,
}

impl MediaEncryptedEvent {
    #[expect(clippy::too_many_arguments)]
    fn new_with_proto(
        cx: &mut JSContext,
        global: &GlobalScope,
        proto: Option<HandleObject>,
        type_: Atom,
        bubbles: bool,
        cancelable: bool,
        init_data_type: DOMString,
        init_data: Option<RootedTraceableBox<HeapBufferSource<ArrayBufferU8>>>,
    ) -> DomRoot<Self> {
        let ev = reflect_dom_object_with_proto(
            cx,
            Box::new(Self {
                event: Event::new_inherited(),
                init_data_type: init_data_type.traced(),
                init_data: init_data.map(|buffer| *buffer.into_box()),
            }),
            global,
            proto,
        );
        ev.upcast::<Event>().init_event(type_, bubbles, cancelable);
        ev
    }
}

impl MediaEncryptedEventMethods<crate::DomTypeHolder> for MediaEncryptedEvent {
    /// <https://w3c.github.io/encrypted-media/#dom-mediaencryptedevent-constructor>
    #[expect(unsafe_code)]
    fn Constructor(
        cx: &mut JSContext,
        window: &Window,
        proto: Option<HandleObject>,
        type_: DOMString,
        init: &MediaEncryptedEventInit,
    ) -> DomRoot<Self> {
        let init_data = init.initData.as_ref().map(|buffer| {
            rooted!(&in(cx) let obj = unsafe { *buffer.underlying_object() });
            RootedTraceableBox::new(HeapBufferSource::<ArrayBufferU8>::new(obj.handle()))
        });
        Self::new_with_proto(
            cx,
            window.as_global_scope(),
            proto,
            Atom::from(type_),
            init.parent.bubbles,
            init.parent.cancelable,
            init.initDataType.clone(),
            init_data,
        )
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediaencryptedevent-initdatatype>
    fn InitDataType(&self) -> DOMString {
        self.init_data_type.clone().root()
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediaencryptedevent-initdata>
    fn GetInitData(&self) -> Option<RootedTraceableBox<HeapArrayBuffer>> {
        self.init_data
            .as_ref()
            .and_then(|buffer| buffer.typed_array_to_option())
    }

    /// <https://dom.spec.whatwg.org/#dom-event-istrusted>
    fn IsTrusted(&self) -> bool {
        self.upcast::<Event>().IsTrusted()
    }
}
