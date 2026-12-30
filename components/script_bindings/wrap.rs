/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */
use std::ffi::c_void;
use std::ptr;

use js::{JSCLASS_IS_GLOBAL, JSCLASS_RESERVED_SLOTS_MASK};
use js::context::JSContext;
use js::gc::{HandleObject, MutableHandleObject};
use js::glue::SetProxyReservedSlot;
use js::jsapi::{
    JS_SetReservedSlot, JSAutoRealm, JSCLASS_DELAY_METADATA_BUILDER, JSCLASS_EMULATES_UNDEFINED,
    JSCLASS_IS_PROXY, JSCLASS_RESERVED_SLOTS_SHIFT, JSClass, JSClass_NON_NATIVE, JSObject,
    ProxyClassExtension, ProxyClassOps, ProxyObjectOps,
};
use js::jsval::{PrivateValue, UndefinedValue};
use js::rust::wrappers2::{
    JS_InitializePropertiesFromCompatibleNativeObject, JS_WrapObject, NewProxyObject,
};
use js::rust::{Handle, get_context_realm, get_object_class, get_object_realm};

use crate::conversions::DOM_OBJECT_SLOT;
use crate::import::module::JS_GetReservedSlot;
use crate::js::JS_NewObjectWithGivenProto;
use crate::proxyhandler::ensure_expando_object;
use crate::root::{DomRoot, MaybeUnreflectedDom, Root};
use crate::utils::DOM_PROTO_UNFORGEABLE_HOLDER_SLOT;
use crate::{DomObject, DomTypes, MutDomObject};

/// Custom proxy `JSClass` with `JSCLASS_EMULATES_UNDEFINED` (`[[IsHTMLDDA]]` semantics) for
/// `HTMLAllCollection` (`document.all`). Mirrors SpiderMonkey's `PROXY_CLASS_DEF` macro
/// with `SwappableProxyReservedSlots` (2) reserved slots.
pub(crate) static EMULATES_UNDEFINED_PROXY_CLASS: JSClass = JSClass {
    name: c"HTMLAllCollection".as_ptr(),
    flags: JSClass_NON_NATIVE |
        JSCLASS_IS_PROXY |
        JSCLASS_DELAY_METADATA_BUILDER |
        JSCLASS_EMULATES_UNDEFINED |
        ((2 & JSCLASS_RESERVED_SLOTS_MASK) << JSCLASS_RESERVED_SLOTS_SHIFT),
    cOps: &raw const ProxyClassOps,
    spec: ptr::null(),
    ext: &raw const ProxyClassExtension,
    oOps: &raw const ProxyObjectOps,
};

type ProtoObjectFn = fn(&mut js::context::JSContext, HandleObject, MutableHandleObject);

/// TODO: unforgeable is missing
pub(crate) struct WrapConfig {
    pub(crate) is_maybe_cross_origin_object: bool,
    pub(crate) is_proxy: bool,
    pub(crate) proxy_handler: Option<*const c_void>,
    pub(crate) class: Option<&'static JSClass>,
    // this function has to be more general because we do not have the correct type for globalscope.
    pub(crate) proto_object_fn: ProtoObjectFn,
    pub(crate) has_legacy_unforgeable_members: bool,
}

#[cfg_attr(crown, allow(crown::unrooted_must_root))]
pub(crate) unsafe fn wrap<T: MutDomObject, D: DomTypes>(
    cx: &mut JSContext,
    scope: &D::GlobalScope,
    given_proto: Option<js::rust::Handle<*mut JSObject>>,
    raw: Root<MaybeUnreflectedDom<T>>,
    config: WrapConfig,
) -> DomRoot<T> {
    unsafe {
        rooted!(&in(cx) let mut obj = ptr::null_mut::<JSObject>());
        wrap_object(
            cx,
            &scope.reflector().get_jsobject(),
            given_proto,
            raw.as_ptr() as *const c_void,
            &config,
            obj.handle_mut(),
        );
        raw.reflect_with(obj.get())
    }
}

// `wrap` is instantiated many times, so we move most of the code into this non-generic helper.
unsafe fn wrap_object(
    cx: &mut JSContext,
    scope: &HandleObject,
    given_proto: Option<js::rust::Handle<*mut JSObject>>,
    raw: *const c_void,
    config: &WrapConfig,
    mut rval: MutableHandleObject,
) {
    unsafe {
        assert!(!scope.get().is_null());
        assert!(((*get_object_class(scope.get())).flags & JSCLASS_IS_GLOBAL) != 0);
        let _ac = if get_context_realm(cx.raw_cx()) != get_object_realm(scope.get()) {
            Some(JSAutoRealm::new(cx.raw_cx(), scope.get()))
        } else {
            None
        };

        rooted!(&in(cx) let mut canonical_proto = ptr::null_mut::<JSObject>());
        (config.proto_object_fn)(cx, *scope, canonical_proto.handle_mut());
        assert!(!canonical_proto.is_null());

        if config.is_proxy {
            let handler: *const libc::c_void = config.proxy_handler.unwrap();
            let class = config.class.map_or(ptr::null(), |c| c as *const JSClass);

            if config.is_maybe_cross_origin_object {
                rval.set(NewProxyObject(
                    cx,
                    handler,
                    Handle::undefined(),
                    ptr::null_mut(),
                    class,
                    true,
                ));
            } else {
                rval.set(NewProxyObject(
                    cx,
                    handler,
                    Handle::undefined(),
                    canonical_proto.get(),
                    class,
                    false,
                ));
            };

            assert!(!rval.is_null());
            SetProxyReservedSlot(rval.get(), 0, &PrivateValue(raw));
        } else if let Some(given) = given_proto {
            if get_context_realm(cx.raw_cx()) != get_object_realm(*given) {
                rooted!(&in(cx) let mut wrapped_proto = *given);
                assert!(JS_WrapObject(cx, wrapped_proto.handle_mut()));
                rval.set(JS_NewObjectWithGivenProto(
                    cx,
                    Some(config.class.unwrap()),
                    wrapped_proto.handle(),
                ));
            } else {
                rval.set(JS_NewObjectWithGivenProto(
                    cx,
                    Some(config.class.unwrap()),
                    given,
                ));
            }
            assert!(!rval.is_null());
            JS_SetReservedSlot(rval.get(), DOM_OBJECT_SLOT, &PrivateValue(raw));
        } else {
            rval.set(JS_NewObjectWithGivenProto(
                cx,
                Some(config.class.unwrap()),
                canonical_proto.handle(),
            ));
            assert!(!rval.is_null());
            JS_SetReservedSlot(rval.get(), DOM_OBJECT_SLOT, &PrivateValue(raw));
        };

        // From here on we copy the legacy unforgeable properties to instance which was originally in a different function.
        if config.has_legacy_unforgeable_members {
            rooted!(&in(cx) let mut expando = ptr::null_mut::<JSObject>());
            if config.is_proxy {
                ensure_expando_object(cx, rval.handle(), expando.handle_mut());
            }

            let copy_fn = JS_InitializePropertiesFromCompatibleNativeObject;

            let mut slot = UndefinedValue();
            JS_GetReservedSlot(
                canonical_proto.get(),
                DOM_PROTO_UNFORGEABLE_HOLDER_SLOT,
                &mut slot,
            );
            rooted!(&in(cx) let mut unforgeable_holder = ptr::null_mut::<JSObject>());
            unforgeable_holder.handle_mut().set(slot.to_object());
            if config.is_proxy {
                assert!(copy_fn(cx, expando.handle(), unforgeable_holder.handle()));
            } else {
                assert!(copy_fn(cx, rval.handle(), unforgeable_holder.handle()));
            }
        }
    }
}
