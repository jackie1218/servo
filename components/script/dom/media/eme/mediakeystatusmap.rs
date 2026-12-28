/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::ptr;

use dom_struct::dom_struct;
use js::context::JSContext;
use js::conversions::ToJSValConvertible;
use js::jsapi::JSObject;
use js::jsval::UndefinedValue;
use js::rust::MutableHandleValue;
use js::typedarray::{ArrayBufferU8, HeapArrayBuffer};
use script_bindings::cell::DomRefCell;
use script_bindings::reflector::{Reflector, reflect_dom_object};
use script_bindings::trace::RootedTraceableBox;

use crate::dom::bindings::buffer_source::{create_buffer_source, get_buffer_source_copy};
use crate::dom::bindings::codegen::Bindings::MediaKeyStatusMapBinding::{
    MediaKeyStatus, MediaKeyStatusMapMethods,
};
use crate::dom::bindings::codegen::UnionTypes::ArrayBufferViewOrArrayBuffer;
use crate::dom::bindings::iterable::Iterable;
use crate::dom::bindings::root::DomRoot;
use crate::dom::globalscope::GlobalScope;

/// <https://w3c.github.io/encrypted-media/#mediakeystatusmap-interface>
#[dom_struct]
pub(crate) struct MediaKeyStatusMap {
    reflector_: Reflector,
    entries: DomRefCell<Vec<(Vec<u8>, MediaKeyStatus)>>,
}

impl MediaKeyStatusMap {
    fn new_inherited() -> Self {
        Self {
            reflector_: Reflector::new(),
            entries: DomRefCell::new(Vec::new()),
        }
    }

    pub(crate) fn new(cx: &mut JSContext, global: &GlobalScope) -> DomRoot<Self> {
        reflect_dom_object(cx, Box::new(Self::new_inherited()), global)
    }

    pub(crate) fn set_status(&self, key_id: Vec<u8>, status: MediaKeyStatus) {
        let mut entries = self.entries.borrow_mut();
        if let Some(existing) = entries.iter_mut().find(|(id, _)| *id == key_id) {
            existing.1 = status;
        } else {
            entries.push((key_id, status));
        }
    }

    /// Clear all key status entries, returning `true` if the map was previously non-empty.
    pub(crate) fn clear(&self) -> bool {
        let mut entries = self.entries.borrow_mut();
        let had_entries = !entries.is_empty();
        entries.clear();
        had_entries
    }
}

impl MediaKeyStatusMapMethods<crate::DomTypeHolder> for MediaKeyStatusMap {
    /// <https://w3c.github.io/encrypted-media/#dom-mediakeystatusmap-size>
    fn Size(&self) -> u32 {
        self.entries.borrow().len() as u32
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeystatusmap-has>
    fn Has(&self, key_id: ArrayBufferViewOrArrayBuffer) -> bool {
        let bytes = get_buffer_source_copy((&key_id).into());
        self.entries.borrow().iter().any(|(id, _)| *id == bytes)
    }

    /// <https://w3c.github.io/encrypted-media/#dom-mediakeystatusmap-get>
    fn Get(
        &self,
        cx: &mut JSContext,
        key_id: ArrayBufferViewOrArrayBuffer,
        mut retval: MutableHandleValue,
    ) {
        let bytes = get_buffer_source_copy((&key_id).into());
        if let Some((_, status)) = self.entries.borrow().iter().find(|(id, _)| *id == bytes) {
            status.to_jsval(cx, retval);
        } else {
            retval.set(UndefinedValue());
        }
    }
}

impl Iterable for MediaKeyStatusMap {
    type Key = RootedTraceableBox<HeapArrayBuffer>;
    type Value = MediaKeyStatus;

    fn get_iterable_length(&self, _cx: &mut JSContext) -> u32 {
        self.entries.borrow().len() as u32
    }

    fn get_value_at_index(&self, _cx: &mut JSContext, index: u32) -> Self::Value {
        self.entries.borrow()[index as usize].1
    }

    fn get_key_at_index(&self, cx: &mut JSContext, index: u32) -> Self::Key {
        let key_bytes = &self.entries.borrow()[index as usize].0;
        rooted!(&in(cx) let mut array_buffer = ptr::null_mut::<JSObject>());
        create_buffer_source::<ArrayBufferU8>(cx, key_bytes, array_buffer.handle_mut())
            .expect("Failed to allocate ArrayBuffer for MediaKeyStatusMap key")
    }
}
