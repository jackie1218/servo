/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::sync::LazyLock;

use data_url::mime::Mime;
use dom_struct::dom_struct;
use js::rust::HandleObject;
use script_bindings::reflector::{Reflector, reflect_dom_object_with_proto};
use script_traits::DocumentActivity;

use crate::dom::bindings::codegen::Bindings::DOMParserBinding;
use crate::dom::bindings::codegen::Bindings::DOMParserBinding::DOMParserMethods;
use crate::dom::bindings::codegen::Bindings::DOMParserBinding::SupportedType::{
    Application_xhtml_xml, Application_xml, Image_svg_xml, Text_html, Text_xml,
};
use crate::dom::bindings::codegen::Bindings::DocumentBinding::DocumentReadyState;
use crate::dom::bindings::codegen::Bindings::WindowBinding::WindowMethods;
use crate::dom::bindings::codegen::UnionTypes::TrustedHTMLOrString;
use crate::dom::bindings::error::Fallible;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::document::{Document, HasBrowsingContext, IsHTMLDocument};
use crate::dom::servoparser::ServoParser;
use crate::dom::trustedtypes::trustedhtml::TrustedHTML;
use crate::dom::window::Window;
use crate::event_loop::document_loader::DocumentLoader;

static TEXT_HTML_MIME: LazyLock<Mime> = LazyLock::new(|| "text/html".parse().unwrap());
static TEXT_XML_MIME: LazyLock<Mime> = LazyLock::new(|| "text/xml".parse().unwrap());
static APPLICATION_XML_MIME: LazyLock<Mime> = LazyLock::new(|| "application/xml".parse().unwrap());
static APPLICATION_XHTML_XML_MIME: LazyLock<Mime> =
    LazyLock::new(|| "application/xhtml+xml".parse().unwrap());
static IMAGE_SVG_XML_MIME: LazyLock<Mime> = LazyLock::new(|| "image/svg+xml".parse().unwrap());

#[dom_struct]
pub(crate) struct DOMParser {
    reflector_: Reflector,
    window: Dom<Window>, // XXXjdm Document instead?
}

impl DOMParser {
    fn new_inherited(window: &Window) -> DOMParser {
        DOMParser {
            reflector_: Reflector::new(),
            window: Dom::from_ref(window),
        }
    }

    fn new(
        cx: &mut js::context::JSContext,
        window: &Window,
        proto: Option<HandleObject>,
    ) -> DomRoot<DOMParser> {
        reflect_dom_object_with_proto(
            cx,
            Box::new(DOMParser::new_inherited(window)),
            window,
            proto,
        )
    }
}

impl DOMParserMethods<crate::DomTypeHolder> for DOMParser {
    /// <https://html.spec.whatwg.org/multipage/#dom-domparser-constructor>
    fn Constructor(
        cx: &mut js::context::JSContext,
        window: &Window,
        proto: Option<HandleObject>,
    ) -> Fallible<DomRoot<DOMParser>> {
        Ok(DOMParser::new(cx, window, proto))
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-domparser-parsefromstring>
    fn ParseFromString(
        &self,
        cx: &mut js::context::JSContext,
        s: TrustedHTMLOrString,
        ty: DOMParserBinding::SupportedType,
    ) -> Fallible<DomRoot<Document>> {
        // Step 1. Let compliantString be the result of invoking the
        // Get Trusted Type compliant string algorithm with TrustedHTML,
        // this's relevant global object, string, "DOMParser parseFromString", and "script".
        let compliant_string = TrustedHTML::get_trusted_type_compliant_string(
            cx,
            self.window.as_global_scope(),
            s,
            "DOMParser parseFromString",
        )?;
        let url = self.window.get_url();
        let content_type = match ty {
            Text_html => TEXT_HTML_MIME.clone(),
            Text_xml => TEXT_XML_MIME.clone(),
            Application_xml => APPLICATION_XML_MIME.clone(),
            Application_xhtml_xml => APPLICATION_XHTML_XML_MIME.clone(),
            Image_svg_xml => IMAGE_SVG_XML_MIME.clone(),
        };
        let doc = self.window.Document();
        let loader = DocumentLoader::new(&doc.loader());
        // Step 3. Switch on type:
        let document = match ty {
            Text_html => {
                // Step 2. Let document be a new Document, whose content type is type
                // and URL is this's relevant global object's associated Document's URL.
                let document = Document::new(
                    cx,
                    &self.window,
                    HasBrowsingContext::No,
                    Some(url.clone()),
                    None,
                    doc.origin().clone(),
                    None,
                    IsHTMLDocument::HTMLDocument,
                    Some(content_type),
                    None,
                    DocumentActivity::Inactive,
                    loader,
                    None,
                    None,
                    false,
                    false,
                    Some(doc.insecure_requests_policy()),
                    doc.has_trustworthy_ancestor_or_current_origin(),
                    doc.custom_element_reaction_stack(),
                    doc.creation_sandboxing_flag_set(),
                    doc.pipeline_id(),
                    doc.image_cache(),
                );
                // Step switch-1. Parse HTML from a string given document and compliantString.
                if !ServoParser::try_parse_html_document_fast(cx, &document, &compliant_string) {
                    ServoParser::parse_html_document(
                        cx,
                        &document,
                        Some(compliant_string),
                        url,
                        None,
                        None,
                    );
                }
                document
            },
            Text_xml | Application_xml | Application_xhtml_xml | Image_svg_xml => {
                // Step 2. Let document be a new Document, whose content type is type
                // and URL is this's relevant global object's associated Document's URL.
                let document = Document::new(
                    cx,
                    &self.window,
                    HasBrowsingContext::No,
                    Some(url.clone()),
                    None,
                    doc.origin().clone(),
                    None,
                    IsHTMLDocument::NonHTMLDocument,
                    Some(content_type),
                    None,
                    DocumentActivity::Inactive,
                    loader,
                    None,
                    None,
                    false,
                    false,
                    Some(doc.insecure_requests_policy()),
                    doc.has_trustworthy_ancestor_or_current_origin(),
                    doc.custom_element_reaction_stack(),
                    doc.creation_sandboxing_flag_set(),
                    doc.pipeline_id(),
                    doc.image_cache(),
                );
                // Step switch-1. Create an XML parser parser, associated with document,
                // and with XML scripting support disabled.
                ServoParser::parse_xml_document(cx, &document, Some(compliant_string), url, None);
                document.update_the_current_document_readiness(cx, DocumentReadyState::Complete);
                document
            },
        };
        // Step 4. Return document.
        Ok(document)
    }
}
