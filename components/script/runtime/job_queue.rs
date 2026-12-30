/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Implementation of [microtasks](https://html.spec.whatwg.org/multipage/#microtask) and
//! microtask queues. It is up to implementations of event loops to store a queue and
//! perform checkpoints at appropriate times, as well as enqueue microtasks as required.

use std::ffi::c_void;
use std::ptr::NonNull;

use js::context::JSContext;
use js::glue::{CreateJobQueue, DeleteJobQueue, JobQueueTraps, RustJobQueue};
use js::jsapi::{
    GetExecutionGlobalFromJSMicroTask, GetPromiseUserInputEventHandlingState,
    GetScriptedCallerGlobal, IsJSMicroTask, JSContext as RawJSContext, JSTracer,
    MaybeGetPromiseFromJSMicroTask, MutableHandleObject, PromiseUserInputEventHandlingState,
    ToMaybeWrappedJSMicroTask,
};
use js::jsval::{JSVal, PrivateValue};
use js::panic::wrap_panic;
use js::realm::AutoRealm;
use js::rust::wrappers2::{
    EnqueueMicroTask, GetJobQueue, HasAnyMicroTasks, JS_DequeueNextMicroTask, JobQueueIsEmpty,
    JobQueueMayNotBeEmpty, MaybeGetHostDefinedDataFromJSMicroTask, RunJSMicroTask, SetJobQueue,
};
use malloc_size_of::MallocSizeOf;
use script_bindings::callback::TracedCallback;
use script_bindings::root::Dom;

use crate::dom::bindings::callback::ExceptionHandling;
use crate::dom::bindings::codegen::Bindings::VoidFunctionBinding::VoidFunction;
use crate::dom::bindings::root::DomRoot;
use crate::dom::bindings::settings_stack;
use crate::dom::globalscope::GlobalScope;
use crate::event_loop::script_thread::ScriptThread;
use crate::realms::enter_auto_realm;
use crate::runtime::script_runtime::notify_about_rejected_promises;
use crate::JSTraceable;

pub(crate) static JOB_QUEUE_TRAPS: JobQueueTraps = JobQueueTraps {
    getHostDefinedData: Some(get_host_defined_data),
    getHostDefinedGlobal: Some(get_host_defined_global),
    runJobs: Some(run_jobs),
    traceNonGCThingMicroTask: Some(trace_non_gc_things_micro_task),
};

pub(crate) struct JobQueue(*mut RustJobQueue);

#[expect(unsafe_code)]
unsafe impl JSTraceable for JobQueue {
    unsafe fn trace(&self, _trc: *mut JSTracer) {
        // RustJobQueue does not contain any GC things.
    }
}

impl MallocSizeOf for JobQueue {
    fn size_of(&self, _ops: &mut malloc_size_of::MallocSizeOfOps) -> usize {
        // TODO: measure size of all enqueued microtasks
        0
    }
}

impl JobQueue {
    #[expect(unsafe_code)]
    pub(crate) fn new() -> Self {
        JobQueue(unsafe { CreateJobQueue(&JOB_QUEUE_TRAPS) })
    }

    #[expect(unsafe_code)]
    pub(crate) fn set_on_context(&self, cx: &JSContext) {
        unsafe { SetJobQueue(cx, self.0 as *mut _) };
    }
}

impl Drop for JobQueue {
    #[expect(unsafe_code)]
    fn drop(&mut self) {
        unsafe {
            DeleteJobQueue(self.0);
        }
    }
}

/// <https://searchfox.org/firefox-main/rev/446c6e609dbd7c355c2fb27209dfe4833211991f/xpcom/base/CycleCollectedJSContext.cpp#229>
#[expect(unsafe_code)]
unsafe extern "C" fn get_host_defined_data(
    cx: *mut RawJSContext,
    incumbent_global: MutableHandleObject,
    data: MutableHandleObject,
) -> bool {
    incumbent_global.set(std::ptr::null_mut());
    data.set(std::ptr::null_mut());
    if !unsafe { get_host_defined_global(cx, incumbent_global) } {
        return false;
    }

    if incumbent_global.is_null() {
        return true;
    }

    // we have no schedulingState

    true
}

#[allow(unsafe_code)]
/// <https://searchfox.org/firefox-main/rev/446c6e609dbd7c355c2fb27209dfe4833211991f/xpcom/base/CycleCollectedJSContext.cpp#199>
unsafe extern "C" fn get_host_defined_global(
    cx: *mut RawJSContext,
    out: MutableHandleObject,
) -> bool {
    let global = unsafe { GetScriptedCallerGlobal(cx) };
    if !global.is_null() {
        out.set(global);
        return true;
    }

    wrap_panic(&mut || {
        let global = settings_stack::incumbent_global_jsobject_from_stack();
        if !global.is_null() {
            out.set(global);
        }
    });

    true
}

#[expect(unsafe_code)]
unsafe extern "C" fn run_jobs(cx: *mut RawJSContext) {
    let mut cx = unsafe {
        // SAFETY: We are in SM hook
        JSContext::from_ptr(NonNull::new(cx).expect("JSContext should not be null in SM hook"))
    };
    wrap_panic(&mut || {
        // TODO: run Promise- and User-variant Microtasks, and do #notify-about-rejected-promises.
        // Those will require real `globalscopes` values.
        job_queue_microtask_checkpoint(&mut cx, vec![]);
    });
}

#[derive(JSTraceable, MallocSizeOf)]
pub struct NotifyMutationObserversMicrotask;

impl NotifyMutationObserversMicrotask {
    pub(crate) fn new() -> Self {
        Self
    }
}

impl MicrotaskRunnable for NotifyMutationObserversMicrotask {
    fn handler(&self, cx: &mut JSContext) {
        ScriptThread::mutation_observers().notify_mutation_observers(cx);
    }
}

#[derive(JSTraceable, MallocSizeOf)]
pub struct CustomElementReactionMicrotask;

impl CustomElementReactionMicrotask {
    pub(crate) fn new() -> Self {
        Self
    }
}

impl MicrotaskRunnable for CustomElementReactionMicrotask {
    fn handler(&self, cx: &mut JSContext) {
        ScriptThread::invoke_backup_element_queue(cx);
    }
}

pub(crate) trait MicrotaskRunnable: JSTraceable + MallocSizeOf {
    // must also take care of entering the realm
    fn handler(&self, _cx: &mut JSContext) {}
}

/// A microtask that comes from a queueMicrotask() Javascript call
#[derive(JSTraceable, MallocSizeOf)]
#[cfg_attr(crown, crown::unrooted_must_root_lint::must_root)]
pub(crate) struct UserMicrotask {
    pub(crate) callback: TracedCallback<VoidFunction>,
    pub(crate) global: Dom<GlobalScope>,
}

impl MicrotaskRunnable for UserMicrotask {
    fn handler(&self, cx: &mut JSContext) {
        let mut realm = enter_auto_realm(cx, &*self.global);
        let cx = &mut realm;
        let _ = self
            .callback
            .Call_(cx, &*self.global, ExceptionHandling::Report);
    }
}

fn microtask_from_jsval(val: JSVal) -> *mut Box<dyn MicrotaskRunnable> {
    val.to_private() as *const Box<dyn MicrotaskRunnable> as *mut Box<dyn MicrotaskRunnable>
}

/// Add a new microtask to this queue. It will be invoked as part of the next
/// microtask checkpoint.
#[expect(unsafe_code)]
pub(crate) fn enqueue(cx: &JSContext, task: Box<dyn MicrotaskRunnable>) {
    let task = Box::new(task);
    let raw = Box::into_raw(task);
    unsafe { JobQueueMayNotBeEmpty(cx) };
    assert!(unsafe { EnqueueMicroTask(cx, &PrivateValue(raw as *const c_void)) });
}

/// <https://html.spec.whatwg.org/multipage/#perform-a-microtask-checkpoint>
/// Perform a microtask checkpoint, executing all queued microtasks until the queue is empty.
#[expect(unsafe_code)]
pub(crate) fn job_queue_microtask_checkpoint(
    cx: &mut JSContext,
    globalscopes: Vec<DomRoot<GlobalScope>>,
) {
    struct DrainingGuard(*mut RustJobQueue);
    impl Drop for DrainingGuard {
        fn drop(&mut self) {
            // Step 7. Set the event loop's performing a microtask checkpoint to false.
            unsafe {
                (*self.0).draining = false;
            }
        }
    }

    let job_queue: *mut RustJobQueue = unsafe { GetJobQueue(cx) } as _;
    // Step 1. If the event loop's performing a microtask checkpoint is true, then return.
    if unsafe { (*job_queue).draining } {
        return;
    }

    // Step 2. Set the event loop's performing a microtask checkpoint to true.
    unsafe {
        (*job_queue).draining = true;
    }
    let _draining_guard = DrainingGuard(job_queue);

    debug!("Now performing a microtask checkpoint");

    rooted!(&in(cx) let mut generic_task: js::jsapi::GenericMicroTask);
    rooted!(&in(cx) let mut js_micro_task: *mut js::jsapi::JSMicroTask);
    rooted!(&in(cx) let mut execution_global: *mut js::jsapi::JSObject);
    rooted!(&in(cx) let mut incumbent_global: *mut js::jsapi::JSObject);
    rooted!(&in(cx) let mut batch_execution_global: *mut js::jsapi::JSObject);
    rooted!(&in(cx) let mut batch_incumbent_global: *mut js::jsapi::JSObject);
    rooted!(&in(cx) let mut data: *mut js::jsapi::JSObject);

    let mut has_dequeued_task = false;

    // Step 3. While the event loop's microtask queue is not empty:
    // based on https://spidermonkey.dev/blog/2026/01/15/job-responsibility.html#running-micro-tasks
    // and https://searchfox.org/firefox-main/rev/7ae92e67d094086cd3e09918ec94b6278a948535/xpcom/base/CycleCollectedJSContext.cpp#1176
    // and its helper functions
    loop {
        if !has_dequeued_task {
            if !unsafe { HasAnyMicroTasks(cx) } {
                break;
            }
            unsafe { JS_DequeueNextMicroTask(cx, generic_task.handle_mut()) };

            // Notify the JS engine if the queue is now empty, enabling optimizations
            // like skipping await microtask creation for resolved promises.
            if !unsafe { HasAnyMicroTasks(cx) } {
                unsafe { JobQueueIsEmpty(cx) };
            }
        }
        has_dequeued_task = false;

        // https://searchfox.org/firefox-main/rev/50691777d300fffc7d1f7844b59769109bc76f3e/xpcom/base/CycleCollectedJSContext.cpp#916
        if !unsafe { IsJSMicroTask(generic_task.as_ptr()) } {
            rooted!(&in(cx) let task = unsafe {
                Box::from_raw(
                    microtask_from_jsval(*generic_task),
                )
            });
            task.handler(cx);
            continue;
        }

        js_micro_task.set(unsafe { ToMaybeWrappedJSMicroTask(generic_task.as_ptr()) });
        execution_global.set(unsafe { GetExecutionGlobalFromJSMicroTask(js_micro_task.get()) });
        if execution_global.get().is_null() {
            continue;
        }
        if !unsafe {
            MaybeGetHostDefinedDataFromJSMicroTask(
                js_micro_task.get(),
                incumbent_global.handle_mut(),
                data.handle_mut(),
            )
        } {
            continue;
        }

        batch_execution_global.set(execution_global.get());
        batch_incumbent_global.set(incumbent_global.get());

        // Coalesce consecutive JS microtasks sharing the same
        // `(execution_global, incumbent_global)` pair into one `SETTINGS_STACK`
        // scope and one `AutoRealm` (avoiding per-microtask `DomRoot` rooting,
        // realm enter/leave, `HideScriptedCaller`/`UnhideScriptedCaller`, and
        // redundant re-entrant checkpoint checks).
        {
            let _settings_guard = unsafe {
                settings_stack::enter_microtask_settings_scope(
                    cx.raw_cx(),
                    batch_execution_global.get(),
                    batch_incumbent_global.get(),
                )
            };
            let mut realm = AutoRealm::new_from_handle(cx, batch_execution_global.handle());

            loop {
                {
                    let interaction = if let Some(promise) = NonNull::new(unsafe {
                        MaybeGetPromiseFromJSMicroTask(js_micro_task.get())
                    }) {
                        unsafe { GetPromiseUserInputEventHandlingState(promise.as_ptr()) }
                    } else {
                        PromiseUserInputEventHandlingState::DontCare
                    };
                    let _maybe_user_interacting_guard = if interaction ==
                        PromiseUserInputEventHandlingState::HadUserInteractionAtCreation
                    {
                        Some(ScriptThread::user_interacting_guard())
                    } else {
                        None
                    };
                    let _ = unsafe { RunJSMicroTask(&mut realm, js_micro_task.handle()) };
                }

                let next_matches = loop {
                    if !unsafe { HasAnyMicroTasks(&realm) } {
                        break false;
                    }
                    unsafe { JS_DequeueNextMicroTask(&realm, generic_task.handle_mut()) };
                    if !unsafe { HasAnyMicroTasks(&realm) } {
                        unsafe { JobQueueIsEmpty(&realm) };
                    }

                    if !unsafe { IsJSMicroTask(generic_task.as_ptr()) } {
                        has_dequeued_task = true;
                        break false;
                    }

                    js_micro_task
                        .set(unsafe { ToMaybeWrappedJSMicroTask(generic_task.as_ptr()) });
                    execution_global
                        .set(unsafe { GetExecutionGlobalFromJSMicroTask(js_micro_task.get()) });
                    if execution_global.get().is_null() {
                        continue;
                    }
                    if !unsafe {
                        MaybeGetHostDefinedDataFromJSMicroTask(
                            js_micro_task.get(),
                            incumbent_global.handle_mut(),
                            data.handle_mut(),
                        )
                    } {
                        continue;
                    }

                    if execution_global.get() == batch_execution_global.get() &&
                        incumbent_global.get() == batch_incumbent_global.get()
                    {
                        break true;
                    }

                    has_dequeued_task = true;
                    break false;
                };

                if !next_matches {
                    break;
                }
            }
        }
    }

    // Step 4. For each environment settings object settingsObject whose responsible
    // event loop is this event loop, notify about rejected promises given
    // settingsObject's global object.
    for global in &globalscopes {
        notify_about_rejected_promises(cx, global);
    }

    // https://html.spec.whatwg.org/multipage/#perform-a-microtask-checkpoint
    // Step 5. Cleanup Indexed Database transactions.
    // https://w3c.github.io/IndexedDB/#cleanup-indexed-database-transactions
    // “These steps are invoked by [HTML]. They ensure that transactions created by a script call
    // to transaction() are deactivated once the task that invoked the script has completed.”
    for global in globalscopes.iter() {
        if let Some(factory) = global.indexeddb_factory() {
            let _ = factory.cleanup_indexeddb_transactions(cx);
        }
    }

    // Step 6. Perform ClearKeptObjects().
    unsafe { js::rust::wrappers2::ClearKeptObjects(cx) };

    // Step 7 is performed by `_draining_guard` on drop.
    // TODO: Step 8. Record timing info for microtask checkpoint.
}

#[expect(unsafe_code)]
pub(crate) fn job_queue_clear(cx: &JSContext) {
    rooted!(&in(cx) let mut generic_task: js::jsapi::GenericMicroTask);
    while unsafe { HasAnyMicroTasks(cx) } {
        unsafe { JS_DequeueNextMicroTask(cx, generic_task.handle_mut()) };
        if !unsafe { IsJSMicroTask(generic_task.as_ptr()) } {
            let task = unsafe { Box::from_raw(microtask_from_jsval(*generic_task)) };
            drop(task);
        }
    }
}

#[expect(unsafe_code)]
unsafe extern "C" fn trace_non_gc_things_micro_task(trc: *mut JSTracer, val: *mut JSVal) {
    wrap_panic(&mut || {
        let task = microtask_from_jsval(unsafe { *val });
        unsafe { (**task).trace(trc) };
    })
}
