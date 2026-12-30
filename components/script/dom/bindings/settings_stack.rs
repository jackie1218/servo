/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::RefCell;

use js::jsapi::{
    GetScriptedCallerGlobal, HideScriptedCaller, JSContext as RawJSContext, JSObject, JSTracer,
    UnhideScriptedCaller,
};
use js::rust::Runtime;
use script_bindings::reflector::DomObject;
use script_bindings::settings_stack::*;

// use script_bindings::interfaces::{DomHelpers, GlobalScopeHelpers};
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::trace::JSTraceable;
use crate::dom::globalscope::GlobalScope;

thread_local!(pub(super) static STACK: RefCell<Vec<StackEntry<crate::DomTypeHolder>>> = const {
    RefCell::new(Vec::new())
});

/// Traces the script settings stack.
pub(crate) unsafe fn trace(tracer: *mut JSTracer) {
    STACK.with(|stack| {
        unsafe { stack.borrow().trace(tracer) };
    })
}

pub(crate) fn is_execution_stack_empty() -> bool {
    STACK.with(|stack| stack.borrow().is_empty())
}

/// Returns the ["entry"] global object.
/// Panics if there is no valid entry object on the stack.
///
/// ["entry"]: https://html.spec.whatwg.org/multipage/#entry
pub(crate) fn entry_global() -> DomRoot<GlobalScope> {
    maybe_entry_global().unwrap()
}

/// Returns the ["entry"] global object, if it exists.
///
/// ["entry"]: https://html.spec.whatwg.org/multipage/#entry
pub(crate) fn maybe_entry_global() -> Option<DomRoot<GlobalScope>> {
    STACK.with(|stack| {
        stack
            .borrow()
            .iter()
            .rev()
            .find(|entry| entry.kind == StackEntryKind::Entry)
            .map(|entry| DomRoot::from_ref(&*entry.global))
    })
}

/// Returns the ["incumbent"] global object.
///
/// ["incumbent"]: https://html.spec.whatwg.org/multipage/#incumbent
pub(crate) fn incumbent_global() -> Option<DomRoot<GlobalScope>> {
    // https://html.spec.whatwg.org/multipage/#incumbent-settings-object

    // Step 1, 3: See what the JS engine has to say. If we've got a scripted
    // caller override in place, the JS engine will lie to us and pretend that
    // there's nothing on the JS stack, which will cause us to check the
    // incumbent script stack below.
    unsafe {
        let Some(cx) = Runtime::get() else {
            // It's not meaningful to return a global object if the runtime
            // no longer exists.
            return None;
        };
        let global = GetScriptedCallerGlobal(cx.as_ptr());
        if !global.is_null() {
            return Some(GlobalScope::from_object(global));
        }
    }

    // Step 2: nothing from the JS engine. Let's use whatever's on the explicit stack.
    STACK.with(|stack| {
        stack
            .borrow()
            .last()
            .map(|entry| DomRoot::from_ref(&*entry.global))
    })
}

/// Returns the raw global `JSObject` pointer from the top of the explicit settings
/// stack without constructing or rooting a `DomRoot<GlobalScope>`.
#[inline]
pub(crate) fn incumbent_global_jsobject_from_stack() -> *mut JSObject {
    STACK.with(|stack| {
        stack.borrow().last().map_or(std::ptr::null_mut(), |entry| {
            entry.global.reflector().get_jsobject().get()
        })
    })
}

/// RAII guard for a coalesced batch of consecutive JS microtasks sharing the same
/// `(execution_global, incumbent_global)` pair during a microtask checkpoint.
///
/// Mirrors `script_bindings::settings_stack::{run_a_script, run_a_callback}`
/// without triggering a redundant re-entrant `perform_a_microtask_checkpoint`
/// while `job_queue_microtask_checkpoint` is already draining.
pub(crate) struct MicrotaskSettingsGuard {
    cx: *mut RawJSContext,
    exec_global: *const GlobalScope,
    incumbent_global: Option<*const GlobalScope>,
    #[cfg(feature = "tracing")]
    _span: Option<tracing::span::EnteredSpan>,
}

impl Drop for MicrotaskSettingsGuard {
    fn drop(&mut self) {
        STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            if let Some(incumbent_ptr) = self.incumbent_global {
                let entry = stack.pop().unwrap();
                assert_eq!(
                    &*entry.global as *const GlobalScope, incumbent_ptr,
                    "Dropped AutoIncumbentScript out of order."
                );
                assert_eq!(entry.kind, StackEntryKind::Incumbent);
                trace!(
                    "Clean up after running a callback with {:p}",
                    &*entry.global
                );
            }
            let entry = stack.pop().unwrap();
            assert_eq!(
                &*entry.global as *const GlobalScope, self.exec_global,
                "Dropped AutoEntryScript out of order."
            );
            assert_eq!(entry.kind, StackEntryKind::Entry);
            trace!("Clean up after running script with {:p}", &*entry.global);
        });
        if self.incumbent_global.is_some() {
            unsafe {
                UnhideScriptedCaller(self.cx);
            }
        }
    }
}

/// Push a single `(Entry, optional Incumbent)` settings-stack frame (plus
/// `HideScriptedCaller` when `incumbent_global` is non-null) for a coalesced
/// batch of consecutive JS microtasks.
///
/// # Safety
/// `cx` must be the current thread's `JSContext`. `execution_global` must be a
/// non-null rooted `GlobalScope` `JSObject`, and `incumbent_global` must be
/// either null or a rooted `GlobalScope` `JSObject`.
pub(crate) unsafe fn enter_microtask_settings_scope(
    cx: *mut RawJSContext,
    execution_global: *mut JSObject,
    incumbent_global: *mut JSObject,
) -> MicrotaskSettingsGuard {
    let exec_scope = unsafe { GlobalScope::from_object(execution_global) };
    let exec_ptr: *const GlobalScope = &*exec_scope;

    let (inc_scope_owned, inc_ptr) = if incumbent_global.is_null() {
        (None, None)
    } else if incumbent_global == execution_global {
        (None, Some(exec_ptr))
    } else {
        let scope = unsafe { GlobalScope::from_object(incumbent_global) };
        let ptr: *const GlobalScope = &*scope;
        (Some(scope), Some(ptr))
    };

    #[cfg(feature = "tracing")]
    let _span = if tracing::enabled!(tracing::Level::INFO) {
        Some(
            tracing::info_span!(
                "ScriptEvaluate",
                servo_profiling = true,
                url = %exec_scope.get_url(),
            )
            .entered(),
        )
    } else {
        None
    };

    STACK.with(|stack| {
        trace!("Prepare to run script with {:p}", exec_ptr);
        let mut stack = stack.borrow_mut();
        stack.push(StackEntry {
            global: Dom::from_ref(&*exec_scope),
            kind: StackEntryKind::Entry,
        });
        if let Some(inc_ref) = inc_scope_owned
            .as_deref()
            .or_else(|| inc_ptr.map(|_| &*exec_scope))
        {
            trace!("Prepare to run a callback with {:p}", inc_ref);
            stack.push(StackEntry {
                global: Dom::from_ref(inc_ref),
                kind: StackEntryKind::Incumbent,
            });
        }
    });

    if inc_ptr.is_some() {
        unsafe {
            HideScriptedCaller(cx);
        }
    }

    MicrotaskSettingsGuard {
        cx,
        exec_global: exec_ptr,
        incumbent_global: inc_ptr,
        #[cfg(feature = "tracing")]
        _span,
    }
}
