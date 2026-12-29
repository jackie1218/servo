/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::RefCell;
use std::rc::Rc;
use std::str::FromStr;

use bytes::Bytes;
use data_url::mime::Mime;
use dom_struct::dom_struct;
use embedder_traits::EmbedderMsg;
use js::context::JSContext;
use js::realm::CurrentRealm;
use js::rust::HandleValue as SafeHandleValue;
use script_bindings::reflector::reflect_dom_object;
use servo_constellation_traits::BlobImpl;

use super::clipboarditem::{ClipboardItem, Representation};
use crate::dom::bindings::codegen::Bindings::ClipboardBinding::{
    ClipboardMethods, PresentationStyle,
};
use crate::dom::bindings::codegen::Bindings::PermissionStatusBinding::{
    PermissionName, PermissionState,
};
use crate::dom::bindings::conversions::{
    ConversionResult, FromJSValConvertible, StringificationBehavior,
};
use crate::dom::bindings::error::Error;
use crate::dom::bindings::refcounted::TrustedPromise;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::DomRoot;
use crate::dom::bindings::str::DOMString;
use crate::dom::blob::Blob;
use crate::dom::eventtarget::EventTarget;
use crate::dom::globalscope::GlobalScope;
use crate::dom::permissions::descriptor_permission_state;
use crate::dom::promise::{Promise, RootedPromise, TracedPromise};
use crate::dom::promisenativehandler::{Callback, PromiseNativeHandler};
use crate::dom::window::Window;
use crate::realms::enter_auto_realm;
use crate::routed_promise::{RoutedPromiseListener, callback_promise};

/// Supported MIME essence priority for `Clipboard::Write` text extraction.
/// Returns a lower rank for preferred formats (`text/plain` > `application/json` > `text/csv`).
fn supported_write_mime_priority(mime: &Mime) -> Option<u8> {
    if mime.type_.eq_ignore_ascii_case("text") && mime.subtype.eq_ignore_ascii_case("plain") {
        Some(0)
    } else if mime.type_.eq_ignore_ascii_case("application") &&
        mime.subtype.eq_ignore_ascii_case("json")
    {
        Some(1)
    } else if mime.type_.eq_ignore_ascii_case("text") && mime.subtype.eq_ignore_ascii_case("csv") {
        Some(2)
    } else {
        None
    }
}

struct ClipboardWriteState {
    remaining: usize,
    settled: bool,
    presentation_style: PresentationStyle,
    resolved_payloads: Vec<Option<(Bytes, String)>>,
}

#[derive(Clone, JSTraceable, MallocSizeOf)]
#[cfg_attr(crown, crown::unrooted_must_root_lint::must_root)]
struct ClipboardWriteFulfillmentHandler {
    promise: TracedPromise,
    index: usize,
    mime_type: String,
    #[no_trace]
    #[ignore_malloc_size_of = "Rc"]
    state: Rc<RefCell<ClipboardWriteState>>,
}

impl js::gc::Rootable for ClipboardWriteFulfillmentHandler {}

impl Callback for ClipboardWriteFulfillmentHandler {
    fn callback(&self, cx: &mut CurrentRealm, v: SafeHandleValue) {
        if self.state.borrow().settled {
            return;
        }

        let bytes = if v.get().is_string() {
            match DOMString::from_jsval(cx, v, StringificationBehavior::Default) {
                Ok(ConversionResult::Success(s)) => {
                    Bytes::from_owner(s.as_bytes(cx.no_gc()).to_owned())
                },
                _ => {
                    self.state.borrow_mut().settled = true;
                    self.promise.reject_error(
                        cx,
                        Error::Type(c"Failed to convert ClipboardItem string data".to_owned()),
                    );
                    return;
                },
            }
        } else if let Ok(ConversionResult::Success(blob)) = DomRoot::<Blob>::from_jsval(cx, v, ()) {
            match blob.get_bytes() {
                Ok(bytes) => bytes,
                Err(_) => {
                    self.state.borrow_mut().settled = true;
                    self.promise.reject_error(cx, Error::Data(None));
                    return;
                },
            }
        } else {
            self.state.borrow_mut().settled = true;
            self.promise.reject_error(
                cx,
                Error::Type(c"ClipboardItem data must resolve to a DOMString or Blob".to_owned()),
            );
            return;
        };

        let ready_to_write = {
            let mut state = self.state.borrow_mut();
            if state.settled {
                return;
            }
            state.resolved_payloads[self.index] = Some((bytes, self.mime_type.clone()));
            state.remaining = state.remaining.saturating_sub(1);
            if state.remaining == 0 {
                state.settled = true;
                let payloads: Vec<(Bytes, String)> = state
                    .resolved_payloads
                    .iter_mut()
                    .filter_map(Option::take)
                    .collect();
                Some((payloads, state.presentation_style))
            } else {
                None
            }
        };

        if let Some((payloads, presentation_style)) = ready_to_write {
            let promise = self.promise.root(cx);
            let global = promise.global();
            let trusted_promise = TrustedPromise::from(&promise);
            global.task_manager().clipboard_task_source().queue(
                task!(write_clipboard_items_to_system_clipboard: move |cx| {
                    let promise = trusted_promise.root(cx);
                    let global = promise.global();
                    let blobs: Vec<DomRoot<Blob>> = payloads
                        .into_iter()
                        .map(|(bytes, mime_type)| {
                            Blob::new(
                                cx,
                                &global,
                                BlobImpl::new_from_bytes(bytes, mime_type),
                            )
                        })
                        .collect();
                    write_blobs_and_option_to_the_clipboard(
                        global.as_window(),
                        blobs,
                        presentation_style,
                    );
                    promise.resolve_native(cx, &());
                }),
            );
        }
    }
}

#[derive(Clone, JSTraceable, MallocSizeOf)]
#[cfg_attr(crown, crown::unrooted_must_root_lint::must_root)]
struct ClipboardWriteRejectionHandler {
    promise: TracedPromise,
    #[no_trace]
    #[ignore_malloc_size_of = "Rc"]
    state: Rc<RefCell<ClipboardWriteState>>,
}

impl js::gc::Rootable for ClipboardWriteRejectionHandler {}

impl Callback for ClipboardWriteRejectionHandler {
    fn callback(&self, cx: &mut CurrentRealm, _v: SafeHandleValue) {
        let mut state = self.state.borrow_mut();
        if state.settled {
            return;
        }
        state.settled = true;
        drop(state);
        self.promise.reject_error(
            cx,
            Error::NotAllowed(Some("ClipboardItem representation promise rejected".into())),
        );
    }
}

/// The fulfillment handler for the reacting to representationDataPromise part of
/// <https://w3c.github.io/clipboard-apis/#dom-clipboard-readtext>.
#[derive(Clone, JSTraceable, MallocSizeOf)]
#[cfg_attr(crown, crown::unrooted_must_root_lint::must_root)]
struct RepresentationDataPromiseFulfillmentHandler {
    promise: TracedPromise,
}

impl js::gc::Rootable for RepresentationDataPromiseFulfillmentHandler {}

impl Callback for RepresentationDataPromiseFulfillmentHandler {
    /// The fulfillment case of Step 3.4.1.1.4.3 of
    /// <https://w3c.github.io/clipboard-apis/#dom-clipboard-readtext>.
    fn callback(&self, cx: &mut CurrentRealm, v: SafeHandleValue) {
        // If v is a DOMString, then follow the below steps:
        // Resolve p with v.
        // Return p.
        self.promise.resolve(cx, v);

        // NOTE: Since we ask text from arboard, v can't be a Blob
        // If v is a Blob, then follow the below steps:
        // Let string be the result of UTF-8 decoding v’s underlying byte sequence.
        // Resolve p with string.
        // Return p.
    }
}

/// The rejection handler for the reacting to representationDataPromise part of
/// <https://w3c.github.io/clipboard-apis/#dom-clipboard-readtext>.
#[derive(Clone, JSTraceable, MallocSizeOf)]
#[cfg_attr(crown, crown::unrooted_must_root_lint::must_root)]
struct RepresentationDataPromiseRejectionHandler {
    promise: TracedPromise,
}

impl js::gc::Rootable for RepresentationDataPromiseRejectionHandler {}

impl Callback for RepresentationDataPromiseRejectionHandler {
    /// The rejection case of Step 3.4.1.1.4.3 of
    /// <https://w3c.github.io/clipboard-apis/#dom-clipboard-readtext>.
    fn callback(&self, cx: &mut CurrentRealm, _v: SafeHandleValue) {
        // Reject p with "NotFoundError" DOMException in realm.
        // Return p.
        self.promise.reject_error(cx, Error::NotFound(None));
    }
}

#[dom_struct]
pub(crate) struct Clipboard {
    event_target: EventTarget,
}

impl Clipboard {
    fn new_inherited() -> Clipboard {
        Clipboard {
            event_target: EventTarget::new_inherited(),
        }
    }

    pub(crate) fn new(cx: &mut JSContext, global: &GlobalScope) -> DomRoot<Clipboard> {
        reflect_dom_object(cx, Box::new(Clipboard::new_inherited()), global)
    }
}

impl ClipboardMethods<crate::DomTypeHolder> for Clipboard {
    /// <https://w3c.github.io/clipboard-apis/#dom-clipboard-readtext>
    fn ReadText(&self, realm: &mut CurrentRealm) -> RootedPromise {
        // Step 1 Let realm be this's relevant realm.
        let global = self.global();

        // Step 2 Let p be a new promise in realm.
        let p = Promise::new_in_realm(realm);

        // Step 3 Run the following steps in parallel:
        // Step 3.1 Let r be the result of running check clipboard read permission.
        // Require transient user activation and a non-denied "clipboard-read" permission
        // state so websites cannot silently exfiltrate OS clipboard contents.
        let window = global.as_window();
        let permission_state =
            descriptor_permission_state(PermissionName::Clipboard_read, Some(&global));
        if !window.has_transient_activation() || permission_state == PermissionState::Denied {
            // Step 3.2 If r is false, reject p with "NotAllowedError" DOMException in realm.
            p.reject_error(
                realm,
                Error::NotAllowed(Some(
                    "Clipboard read requires transient user activation".into(),
                )),
            );
            return p;
        }

        // Step 3.3 Let data be a copy of the system clipboard data.
        let callback = callback_promise(&p, self, global.task_manager().clipboard_task_source());
        window.send_to_embedder(EmbedderMsg::GetClipboardText(window.webview_id(), callback));

        // Step 3.4 Queue a global task on the clipboard task source,
        // given realm’s global object, to perform the below steps:
        // NOTE: We queue the task inside route_promise and perform the steps inside handle_response

        p
    }

    /// <https://w3c.github.io/clipboard-apis/#dom-clipboard-write>
    fn Write(&self, realm: &mut CurrentRealm, data: Vec<DomRoot<ClipboardItem>>) -> RootedPromise {
        // Step 1 Let realm be this's relevant realm.
        let global = self.global();

        // Step 2 Let p be a new promise in realm.
        let p = Promise::new_in_realm(realm);

        // Step 3 Check clipboard write permission state.
        if descriptor_permission_state(PermissionName::Clipboard_write, Some(&global)) ==
            PermissionState::Denied
        {
            p.reject_error(
                realm,
                Error::NotAllowed(Some("Clipboard write permission denied".into())),
            );
            return p;
        }

        if data.is_empty() {
            p.resolve_native(realm, &());
            return p;
        }

        // Select the best supported text representation (`text/plain`, `application/json`,
        // or `text/csv`) for each `ClipboardItem`.
        let mut selected: Vec<(RootedPromise, String)> = Vec::with_capacity(data.len());
        let mut presentation_style = PresentationStyle::Unspecified;
        for item in &data {
            presentation_style = item.presentation_style();
            let representations = item.representations();
            let best = representations
                .iter()
                .filter(|rep| !rep.is_custom)
                .filter_map(|rep| {
                    supported_write_mime_priority(&rep.mime_type).map(|prio| (prio, rep))
                })
                .min_by_key(|(prio, _)| *prio);
            let Some((_, rep)) = best else {
                p.reject_error(
                    realm,
                    Error::NotAllowed(Some(
                        "Unsupported MIME type in ClipboardItem".into(),
                    )),
                );
                return p;
            };
            selected.push((rep.data.root(realm), rep.mime_type.to_string()));
        }

        let state = Rc::new(RefCell::new(ClipboardWriteState {
            remaining: selected.len(),
            settled: false,
            presentation_style,
            resolved_payloads: vec![None; selected.len()],
        }));

        for (index, (rep_promise, mime_type)) in selected.into_iter().enumerate() {
            rooted!(&in(realm) let mut fulfillment_handler = Some(ClipboardWriteFulfillmentHandler {
                promise: p.to_traced(),
                index,
                mime_type,
                state: state.clone(),
            }));
            rooted!(&in(realm) let mut rejection_handler = Some(ClipboardWriteRejectionHandler {
                promise: p.to_traced(),
                state: state.clone(),
            }));
            let handler = PromiseNativeHandler::new(
                realm,
                &global,
                fulfillment_handler
                    .take()
                    .map(|handler| Box::new(handler) as Box<dyn Callback>),
                rejection_handler
                    .take()
                    .map(|handler| Box::new(handler) as Box<dyn Callback>),
            );
            rep_promise.append_native_handler(realm, &handler);
        }

        p
    }

    /// <https://w3c.github.io/clipboard-apis/#dom-clipboard-writetext>
    fn WriteText(&self, realm: &mut CurrentRealm, data: DOMString) -> RootedPromise {
        // Step 1 Let realm be this's relevant realm.
        let global = self.global();
        // Step 2 Let p be a new promise in realm.
        let p = Promise::new_in_realm(realm);

        // Step 3 Run the following steps in parallel:
        // Step 3.1 Check clipboard write permission state.
        if descriptor_permission_state(PermissionName::Clipboard_write, Some(&global)) ==
            PermissionState::Denied
        {
            p.reject_error(
                realm,
                Error::NotAllowed(Some("Clipboard write permission denied".into())),
            );
            return p;
        }

        let trusted_promise = TrustedPromise::from(&p);
        let bytes = Vec::from(data);

        // Step 3.3 Queue a global task on the clipboard task source,
        // given realm’s global object, to perform the below steps:
        global.task_manager().clipboard_task_source().queue(
            task!(write_to_system_clipboard: move |cx| {
                let promise = trusted_promise.root(cx);
                let global = promise.global();

                // Step 3.3.1 Let itemList be an empty sequence<Blob>.
                let mut item_list = Vec::new();

                // Step 3.3.2 Let textBlob be a new Blob created with: type attribute set to "text/plain;charset=utf-8",
                // and its underlying byte sequence set to the UTF-8 encoding of data.
                let text_blob = Blob::new(
                    cx,
                    &global,
                    BlobImpl::new_from_bytes(Bytes::from_owner(bytes), "text/plain;charset=utf-8".into()),
                );

                // Step 3.3.3 Add textBlob to itemList.
                item_list.push(text_blob);

                // Step 3.3.4 Let option be set to "unspecified".
                let option = PresentationStyle::Unspecified;

                // Step 3.3.5 Write blobs and option to the clipboard with itemList and option.
                write_blobs_and_option_to_the_clipboard(global.as_window(), item_list, option);

                // Step 3.3.6 Resolve p.
                promise.resolve_native(cx, &());
            }),
        );

        // Step 3.4 Return p.
        p
    }
}

impl RoutedPromiseListener<crate::DomTypeHolder, Result<String, String>> for Clipboard {
    fn handle_response(
        &self,
        cx: &mut js::context::JSContext,
        response: Result<String, String>,
        promise: &RootedPromise,
    ) {
        let global = self.global();
        let text = response.unwrap_or_default();

        // Step 3.4.1 For each systemClipboardItem in data:
        // Step 3.4.1.1 For each systemClipboardRepresentation in systemClipboardItem:
        // TODO: Arboard provide the first item that has a String representation

        // Step 3.4.1.1.1 Let mimeType be the result of running the
        // well-known mime type from os specific format algorithm given systemClipboardRepresentation’s name.
        // Note: This is done by arboard, so we just convert the format to a MIME
        let mime_type = Mime::from_str("text/plain").unwrap();

        // Step 3.4.1.1.2 If mimeType is null, continue this loop.
        // Note: Since the previous step is infallible, we don't need to handle this case

        // Step 3.4.1.1.3 Let representation be a new representation.
        rooted!(&in(cx) let representation = Representation {
            mime_type,
            is_custom: false,
            data: Promise::new_resolved(cx, &global, DOMString::from(text)).to_traced(),
        });

        // Step 3.4.1.1.4 If representation’s MIME type essence is "text/plain", then:

        // Step 3.4.1.1.4.1 Set representation’s MIME type to mimeType.
        // Note: Done when creating a new representation

        // Step 3.4.1.1.4.2 Let representationDataPromise be the representation’s data.
        // Step 3.4.1.1.4.3 React to representationDataPromise:
        rooted!(&in(cx) let mut fulfillment_handler = Some(RepresentationDataPromiseFulfillmentHandler {
            promise: promise.to_traced(),
        }));
        rooted!(&in(cx) let mut rejection_handler = Some(RepresentationDataPromiseRejectionHandler {
            promise: promise.to_traced(),
        }));
        let handler = PromiseNativeHandler::new(
            cx,
            &global,
            fulfillment_handler
                .take()
                .map(|handler| Box::new(handler) as Box<dyn Callback>),
            rejection_handler
                .take()
                .map(|handler| Box::new(handler) as Box<dyn Callback>),
        );
        let mut realm = enter_auto_realm(cx, &*global);
        let cx = &mut realm.current_realm();
        representation.data.append_native_handler(cx, &handler);

        // Step 3.4.2 Reject p with "NotFoundError" DOMException in realm.
        // Step 3.4.3 Return p.
        // NOTE: We follow the same behaviour of Gecko by doing nothing if no text is available instead of rejecting p
    }
}

/// <https://w3c.github.io/clipboard-apis/#write-blobs-and-option-to-the-clipboard>
fn write_blobs_and_option_to_the_clipboard(
    window: &Window,
    items: Vec<DomRoot<Blob>>,
    _presentation_style: PresentationStyle,
) {
    // TODO Step 1 Let webCustomFormats be a sequence<Blob>.

    // Step 2 For each item in items:
    for item in items {
        // TODO support more formats than just text/plain
        // Step 2.1 Let formatString be the result of running os specific well-known format given item’s type.

        // Step 2.2 If formatString is empty then follow the below steps:

        // Step 2.2.1 Let webCustomFormatString be the item’s type.
        // Step 2.2.2 Let webCustomFormat be an empty type.
        // Step 2.2.3 If webCustomFormatString starts with "web " prefix,
        // then remove the "web " prefix and store the remaining string in webMimeTypeString.
        // Step 2.2.4 Let webMimeType be the result of parsing a MIME type given webMimeTypeString.
        // Step 2.2.5 If webMimeType is failure, then abort all steps.
        // Step 2.2.6 Let webCustomFormat’s type's essence equal to webMimeType.
        // Step 2.2.7 Set item’s type to webCustomFormat.
        // Step 2.2.8 Append webCustomFormat to webCustomFormats.

        // Step 2.3 Let payload be the result of UTF-8 decoding item’s underlying byte sequence.
        // Step 2.4 Insert payload and presentationStyle into the system clipboard
        // using formatString as the native clipboard format.
        let Ok(bytes) = item.get_bytes() else {
            continue;
        };
        let payload = String::from_utf8_lossy(&bytes).into_owned();
        window.send_to_embedder(EmbedderMsg::SetClipboardText(window.webview_id(), payload));
    }

    // TODO Step 3 Write web custom formats given webCustomFormats.
    // Needs support to arbitrary formats inside arboard
}
