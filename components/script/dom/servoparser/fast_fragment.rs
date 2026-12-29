/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Single-pass zero-copy fast-path HTML fragment parser modeled after Blink's
//! `HTMLFastPathParser`.
//!
//! Handles well-formed, balanced HTML fragments composed of common standard HTML
//! elements (`div`, `span`, `p`, `a`, `ul`, `ol`, `li`, `label`, `button`, `input`,
//! `strong`, `em`, `b`, `i`, `small`, `code`, `section`, `header`, `footer`, `nav`,
//! `article`, `aside`, `main`, `h1`..`h6`, `br`, `hr`) directly from `&[u8]` without
//! allocating `StrTendril`, `BufferQueue`, `html5ever::Tokenizer`, `TreeBuilder`, or
//! intermediate `Vec<Attribute>`.
//!
//! Any construct with subtle HTML5 parsing rules (mismatched or unclosed tags,
//! foster parenting, adoption agency, rawtext/RCDATA, comments/DOCTYPE/PI, `\0`/`\r`,
//! custom elements, `is` attributes, duplicate attributes, `<img>` / `<input type=image>`,
//! non-trivial character references, or form ancestors) immediately returns `false`
//! with zero side effects on `target` or `document`, falling back seamlessly to
//! `html5ever`.

use std::borrow::Cow;
use std::cell::RefCell;

use hashlink::lru_cache::LruCache;
use html5ever::{LocalName, QualName, local_name, ns};
use js::context::JSContext;
use rustc_hash::FxBuildHasher;
use smallvec::SmallVec;

use style::context::QuirksMode;

use crate::dom::bindings::codegen::Bindings::HTMLTemplateElementBinding::HTMLTemplateElementMethods;
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::root::{Dom, DomRoot, DomSlice};
use crate::dom::bindings::str::DOMString;
use crate::dom::characterdata::CharacterData;
use crate::dom::document::Document;
use crate::dom::element::Element;
use crate::dom::html::htmlanchorelement::HTMLAnchorElement;
use crate::dom::html::htmlbodyelement::HTMLBodyElement;
use crate::dom::html::htmlbrelement::HTMLBRElement;
use crate::dom::html::htmlbuttonelement::HTMLButtonElement;
use crate::dom::html::htmldivelement::HTMLDivElement;
use crate::dom::html::htmlelement::HTMLElement;
use crate::dom::html::htmlformelement::HTMLFormElement;
use crate::dom::html::htmlheadelement::HTMLHeadElement;
use crate::dom::html::htmlheadingelement::{HTMLHeadingElement, HeadingLevel};
use crate::dom::html::htmlhrelement::HTMLHRElement;
use crate::dom::html::htmlhtmlelement::HTMLHtmlElement;
use crate::dom::html::htmlinputelement::HTMLInputElement;
use crate::dom::html::htmllabelelement::HTMLLabelElement;
use crate::dom::html::htmllielement::HTMLLIElement;
use crate::dom::html::htmlolistelement::HTMLOListElement;
use crate::dom::html::htmlparagraphelement::HTMLParagraphElement;
use crate::dom::html::htmlspanelement::HTMLSpanElement;
use crate::dom::html::htmltemplateelement::HTMLTemplateElement;
use crate::dom::html::htmlulistelement::HTMLUListElement;
use crate::dom::node::Node;
use crate::dom::text::Text;

const MAX_NESTING_DEPTH: usize = 64;
const MAX_FAST_ATTRS: usize = 12;
const ATTR_NAME_CACHE_CAPACITY: usize = 128;

thread_local! {
    /// Thread-local cache for non-static HTML attribute names (e.g. `data-id`, `data-priority`)
    /// to avoid repeated global `string_cache` lookups during fast fragment parsing.
    static ATTR_NAME_CACHE: RefCell<LruCache<String, LocalName, FxBuildHasher>> =
        RefCell::new(LruCache::with_hasher(ATTR_NAME_CACHE_CAPACITY, FxBuildHasher));
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum FastTag {
    Div,
    Span,
    P,
    A,
    Ul,
    Ol,
    Li,
    Label,
    Button,
    Input,
    Strong,
    Em,
    B,
    I,
    Small,
    Code,
    Section,
    Header,
    Footer,
    Nav,
    Article,
    Aside,
    Main,
    H1,
    H2,
    H3,
    H4,
    H5,
    H6,
    Br,
    Hr,
}

impl FastTag {
    #[inline]
    fn from_ascii_bytes(bytes: &[u8]) -> Option<Self> {
        let len = bytes.len();
        if len == 0 || len > 7 {
            return None;
        }
        let mut buf = [0u8; 7];
        for (dst, &b) in buf[..len].iter_mut().zip(bytes) {
            if !b.is_ascii_alphanumeric() {
                return None;
            }
            *dst = b.to_ascii_lowercase();
        }
        Some(match &buf[..len] {
            b"li" => Self::Li,
            b"div" => Self::Div,
            b"input" => Self::Input,
            b"label" => Self::Label,
            b"button" => Self::Button,
            b"span" => Self::Span,
            b"a" => Self::A,
            b"ul" => Self::Ul,
            b"ol" => Self::Ol,
            b"p" => Self::P,
            b"strong" => Self::Strong,
            b"em" => Self::Em,
            b"b" => Self::B,
            b"i" => Self::I,
            b"small" => Self::Small,
            b"code" => Self::Code,
            b"section" => Self::Section,
            b"header" => Self::Header,
            b"footer" => Self::Footer,
            b"nav" => Self::Nav,
            b"article" => Self::Article,
            b"aside" => Self::Aside,
            b"main" => Self::Main,
            b"h1" => Self::H1,
            b"h2" => Self::H2,
            b"h3" => Self::H3,
            b"h4" => Self::H4,
            b"h5" => Self::H5,
            b"h6" => Self::H6,
            b"br" => Self::Br,
            b"hr" => Self::Hr,
            _ => return None,
        })
    }

    #[inline]
    fn is_void(self) -> bool {
        matches!(self, Self::Input | Self::Br | Self::Hr)
    }

    #[inline]
    fn closes_open_p(self) -> bool {
        matches!(
            self,
            Self::Div |
                Self::P |
                Self::Ul |
                Self::Ol |
                Self::Li |
                Self::Section |
                Self::Header |
                Self::Footer |
                Self::Nav |
                Self::Article |
                Self::Aside |
                Self::Main |
                Self::H1 |
                Self::H2 |
                Self::H3 |
                Self::H4 |
                Self::H5 |
                Self::H6 |
                Self::Hr
        )
    }

    #[inline]
    fn is_heading(self) -> bool {
        matches!(
            self,
            Self::H1 | Self::H2 | Self::H3 | Self::H4 | Self::H5 | Self::H6
        )
    }

    #[inline]
    fn create_element(self, cx: &mut JSContext, document: &Document) -> DomRoot<Element> {
        match self {
            Self::Li => DomRoot::upcast(HTMLLIElement::new(
                cx,
                local_name!("li"),
                None,
                document,
                None,
            )),
            Self::Div => DomRoot::upcast(HTMLDivElement::new(
                cx,
                local_name!("div"),
                None,
                document,
                None,
            )),
            Self::Input => DomRoot::upcast(HTMLInputElement::new(
                cx,
                local_name!("input"),
                None,
                document,
                None,
            )),
            Self::Label => DomRoot::upcast(HTMLLabelElement::new(
                cx,
                local_name!("label"),
                None,
                document,
                None,
            )),
            Self::Button => DomRoot::upcast(HTMLButtonElement::new(
                cx,
                local_name!("button"),
                None,
                document,
                None,
            )),
            Self::Span => DomRoot::upcast(HTMLSpanElement::new(
                cx,
                local_name!("span"),
                None,
                document,
                None,
            )),
            Self::A => DomRoot::upcast(HTMLAnchorElement::new(
                cx,
                local_name!("a"),
                None,
                document,
                None,
            )),
            Self::Ul => DomRoot::upcast(HTMLUListElement::new(
                cx,
                local_name!("ul"),
                None,
                document,
                None,
            )),
            Self::Ol => DomRoot::upcast(HTMLOListElement::new(
                cx,
                local_name!("ol"),
                None,
                document,
                None,
            )),
            Self::P => DomRoot::upcast(HTMLParagraphElement::new(
                cx,
                local_name!("p"),
                None,
                document,
                None,
            )),
            Self::Strong => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("strong"),
                None,
                document,
                None,
            )),
            Self::Em => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("em"),
                None,
                document,
                None,
            )),
            Self::B => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("b"),
                None,
                document,
                None,
            )),
            Self::I => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("i"),
                None,
                document,
                None,
            )),
            Self::Small => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("small"),
                None,
                document,
                None,
            )),
            Self::Code => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("code"),
                None,
                document,
                None,
            )),
            Self::Section => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("section"),
                None,
                document,
                None,
            )),
            Self::Header => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("header"),
                None,
                document,
                None,
            )),
            Self::Footer => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("footer"),
                None,
                document,
                None,
            )),
            Self::Nav => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("nav"),
                None,
                document,
                None,
            )),
            Self::Article => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("article"),
                None,
                document,
                None,
            )),
            Self::Aside => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("aside"),
                None,
                document,
                None,
            )),
            Self::Main => DomRoot::upcast(HTMLElement::new(
                cx,
                local_name!("main"),
                None,
                document,
                None,
            )),
            Self::H1 => DomRoot::upcast(HTMLHeadingElement::new(
                cx,
                local_name!("h1"),
                None,
                document,
                None,
                HeadingLevel::Heading1,
            )),
            Self::H2 => DomRoot::upcast(HTMLHeadingElement::new(
                cx,
                local_name!("h2"),
                None,
                document,
                None,
                HeadingLevel::Heading2,
            )),
            Self::H3 => DomRoot::upcast(HTMLHeadingElement::new(
                cx,
                local_name!("h3"),
                None,
                document,
                None,
                HeadingLevel::Heading3,
            )),
            Self::H4 => DomRoot::upcast(HTMLHeadingElement::new(
                cx,
                local_name!("h4"),
                None,
                document,
                None,
                HeadingLevel::Heading4,
            )),
            Self::H5 => DomRoot::upcast(HTMLHeadingElement::new(
                cx,
                local_name!("h5"),
                None,
                document,
                None,
                HeadingLevel::Heading5,
            )),
            Self::H6 => DomRoot::upcast(HTMLHeadingElement::new(
                cx,
                local_name!("h6"),
                None,
                document,
                None,
                HeadingLevel::Heading6,
            )),
            Self::Br => DomRoot::upcast(HTMLBRElement::new(
                cx,
                local_name!("br"),
                None,
                document,
                None,
            )),
            Self::Hr => DomRoot::upcast(HTMLHRElement::new(
                cx,
                local_name!("hr"),
                None,
                document,
                None,
            )),
        }
    }
}

#[inline]
fn is_html_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\x0c')
}

#[inline]
fn is_fast_context_element(context: &Element) -> bool {
    if *context.namespace() != ns!(html) {
        return false;
    }
    matches!(
        *context.local_name(),
        local_name!("ul") |
            local_name!("ol") |
            local_name!("div") |
            local_name!("li") |
            local_name!("section") |
            local_name!("header") |
            local_name!("footer") |
            local_name!("main") |
            local_name!("nav") |
            local_name!("article") |
            local_name!("aside") |
            local_name!("span") |
            local_name!("td") |
            local_name!("th") |
            local_name!("dd") |
            local_name!("dt") |
            local_name!("blockquote") |
            local_name!("figure") |
            local_name!("figcaption") |
            local_name!("h1") |
            local_name!("h2") |
            local_name!("h3") |
            local_name!("h4") |
            local_name!("h5") |
            local_name!("h6") |
            local_name!("body")
    )
}

#[inline]
fn intern_attr_name_fast(lower_name: &str) -> LocalName {
    match lower_name {
        "class" => local_name!("class"),
        "id" => local_name!("id"),
        "type" => local_name!("type"),
        "value" => local_name!("value"),
        "checked" => local_name!("checked"),
        "href" => local_name!("href"),
        "style" => local_name!("style"),
        "name" => local_name!("name"),
        "title" => local_name!("title"),
        "placeholder" => local_name!("placeholder"),
        "disabled" => local_name!("disabled"),
        "for" => local_name!("for"),
        "role" => local_name!("role"),
        "tabindex" => local_name!("tabindex"),
        "hidden" => local_name!("hidden"),
        "target" => local_name!("target"),
        "rel" => local_name!("rel"),
        other => ATTR_NAME_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            if let Some(atom) = cache.get(other) {
                return atom.clone();
            }
            let atom = LocalName::from(other);
            cache.insert(other.to_owned(), atom.clone());
            atom
        }),
    }
}

/// Decode a single HTML character reference starting right after `&`, advancing `*pos`
/// past the trailing `;`. Returns `None` to bail out to `html5ever` on any non-trivial
/// or ambiguous reference.
fn decode_simple_entity(bytes: &[u8], pos: &mut usize) -> Option<char> {
    let start = *pos;
    let remaining = &bytes[start..];
    let semi = remaining.iter().take(12).position(|&b| b == b';')?;
    let entity = &remaining[..semi];
    let decoded = match entity {
        b"amp" => '&',
        b"lt" => '<',
        b"gt" => '>',
        b"quot" => '"',
        b"apos" => '\'',
        _ if entity.starts_with(b"#") => {
            let num_bytes = &entity[1..];
            let code_point = if let Some(hex) = num_bytes
                .strip_prefix(b"x")
                .or_else(|| num_bytes.strip_prefix(b"X"))
            {
                if hex.is_empty() || hex.len() > 6 {
                    return None;
                }
                let s = std::str::from_utf8(hex).ok()?;
                u32::from_str_radix(s, 16).ok()?
            } else {
                if num_bytes.is_empty() || num_bytes.len() > 7 {
                    return None;
                }
                let s = std::str::from_utf8(num_bytes).ok()?;
                s.parse::<u32>().ok()?
            };
            // Bail on NUL, C1 Windows-1252 remapped range, surrogates, or out-of-range values.
            if code_point == 0 || (0x80..=0x9F).contains(&code_point) {
                return None;
            }
            char::from_u32(code_point)?
        },
        _ => return None,
    };
    *pos = start + semi + 1;
    Some(decoded)
}

/// Scan text (or quoted attribute value) stopping at `stop_byte` (`b'<'` for text, or
/// quote char for attribute values). Returns `None` to bail out to `html5ever`.
fn scan_text_or_attr<'a>(
    input: &'a str,
    pos: &mut usize,
    stop_byte: u8,
) -> Option<Cow<'a, str>> {
    let bytes = input.as_bytes();
    let start = *pos;
    let mut i = start;
    let mut owned: Option<String> = None;
    let mut chunk_start = start;

    while i < bytes.len() {
        let b = bytes[i];
        if b == stop_byte {
            break;
        }
        if b == b'\0' || b == b'\r' {
            return None;
        }
        if b == b'&' {
            let buf = owned.get_or_insert_with(|| String::with_capacity(i - start + 16));
            buf.push_str(&input[chunk_start..i]);
            i += 1;
            let ch = decode_simple_entity(bytes, &mut i)?;
            buf.push(ch);
            chunk_start = i;
            continue;
        }
        i += 1;
    }

    *pos = i;
    match owned {
        None => Some(Cow::Borrowed(&input[start..i])),
        Some(mut buf) => {
            buf.push_str(&input[chunk_start..i]);
            Some(Cow::Owned(buf))
        },
    }
}

/// Attempt to parse `input` as a well-formed HTML fragment and splice the resulting nodes
/// directly into `target` (replacing all existing children of `target`).
///
/// Returns `true` if the fast path succeeded, or `false` if any unsupported construct was
/// encountered (leaving `target` and `document` completely untouched so the caller can fall
/// back to `html5ever`).
pub(super) fn try_replace_all_html_fragment_fast(
    cx: &mut JSContext,
    context: &Element,
    input: &DOMString,
    target: &Node,
) -> bool {
    if !is_fast_context_element(context) {
        return false;
    }

    let context_node = context.upcast::<Node>();
    let context_document = context_node.owner_doc();
    let has_form_ancestor = (!context_node.is_in_a_document_tree() ||
        context_document.form_element_count() > 0) &&
        context_node
            .inclusive_ancestors_unrooted(cx.no_gc(), crate::dom::iterators::ShadowIncluding::No)
            .any(|node| node.is::<HTMLFormElement>());
    if has_form_ancestor {
        return false;
    }

    let target_document = if let Some(template) = context.downcast::<HTMLTemplateElement>() {
        template.Content(cx).upcast::<Node>().owner_doc()
    } else {
        context_document
    };

    let input_str = input.str();
    let src: &str = &input_str;

    rooted_vec!(let mut top_level);
    if !parse_fast_html_nodes(cx, &target_document, src, &mut top_level) {
        return false;
    }

    Node::replace_all_from_detached_nodes(cx, top_level.as_ref_slice(), target);
    true
}

/// Attempt single-pass zero-copy fast-path parsing for `DOMParser::ParseFromString(..., "text/html")`
/// on an inactive `Document` when `input` contains only well-formed body content (no `<!DOCTYPE>`,
/// `<html>`, `<head>`, `<body>`, `<script>`, `<style>`, `<title>`, `<meta>`, `<link>`, `<frameset>`,
/// or other non-fast tags).
///
/// Returns `true` if the fast path succeeded, or `false` leaving `document` untouched so the
/// caller can fall back to `ServoParser::parse_html_document`.
pub(super) fn try_parse_html_document_fast(
    cx: &mut JSContext,
    document: &Document,
    input: &DOMString,
) -> bool {
    let input_str = input.str();
    let src: &str = &input_str;
    let bytes = src.as_bytes();

    // HTML5 Initial / BeforeHtml / BeforeHead modes ignore leading ASCII whitespace before
    // implicitly creating `<html><head></head><body>`. Bail on `\r`/`\0` or leading `&`
    // character references (e.g. `&#32;`) so `html5ever` handles them identically.
    let mut start = 0usize;
    while start < bytes.len() {
        let b = bytes[start];
        if is_html_space(b) {
            start += 1;
        } else if b == b'\r' || b == b'\0' || b == b'&' {
            return false;
        } else {
            break;
        }
    }
    let body_src = &src[start..];

    rooted_vec!(let mut top_level);
    if !parse_fast_html_nodes(cx, document, body_src, &mut top_level) {
        return false;
    }

    // Without a `<!DOCTYPE ...>` declaration, HTML5 sets quirks mode.
    document.set_quirks_mode(QuirksMode::Quirks);

    let html = HTMLHtmlElement::new(cx, local_name!("html"), None, document, None);
    let head = HTMLHeadElement::new(cx, local_name!("head"), None, document, None);
    let body = HTMLBodyElement::new(cx, local_name!("body"), None, document, None);

    let html_node = html.upcast::<Node>();
    let body_node = body.upcast::<Node>();
    html_node.append_detached_child_unchecked(head.upcast());
    html_node.append_detached_child_unchecked(body_node);
    for child in top_level.as_ref_slice() {
        body_node.append_detached_child_unchecked(child);
    }

    Node::insert_detached_document_root_for_parser(cx, document, html_node);
    document.mark_ready_for_post_load_tasks();
    true
}

#[inline]
fn is_input_constraint_attr(local_name: &LocalName) -> bool {
    matches!(
        *local_name,
        local_name!("required") |
            local_name!("disabled") |
            local_name!("readonly") |
            local_name!("pattern") |
            local_name!("minlength") |
            local_name!("maxlength") |
            local_name!("min") |
            local_name!("max") |
            local_name!("step") |
            local_name!("form")
    )
}

#[inline]
fn fast_attr_dom_string(attr_val: Cow<'_, str>) -> DOMString {
    match attr_val {
        Cow::Borrowed("") => DOMString::new(),
        Cow::Borrowed("checkbox") => DOMString::from_static("checkbox"),
        Cow::Borrowed("text") => DOMString::from_static("text"),
        Cow::Borrowed("radio") => DOMString::from_static("radio"),
        Cow::Borrowed("button") => DOMString::from_static("button"),
        Cow::Borrowed("submit") => DOMString::from_static("submit"),
        Cow::Borrowed("hidden") => DOMString::from_static("hidden"),
        Cow::Borrowed("password") => DOMString::from_static("password"),
        Cow::Borrowed("email") => DOMString::from_static("email"),
        Cow::Borrowed("number") => DOMString::from_static("number"),
        Cow::Borrowed("search") => DOMString::from_static("search"),
        Cow::Borrowed("tel") => DOMString::from_static("tel"),
        Cow::Borrowed("url") => DOMString::from_static("url"),
        Cow::Borrowed("range") => DOMString::from_static("range"),
        Cow::Borrowed("file") => DOMString::from_static("file"),
        Cow::Borrowed("color") => DOMString::from_static("color"),
        Cow::Borrowed("reset") => DOMString::from_static("reset"),
        Cow::Borrowed(s) => DOMString::from(s),
        Cow::Owned(s) => DOMString::from(s),
    }
}

#[cfg_attr(crown, allow(crown::unrooted_must_root))]
fn parse_fast_html_nodes(
    cx: &mut JSContext,
    target_document: &Document,
    src: &str,
    top_level: &mut Vec<Dom<Node>>,
) -> bool {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;

    rooted_vec!(let mut open_nodes);
    let mut open_tags: SmallVec<[FastTag; 16]> = SmallVec::new();
    let mut attrs_buf: SmallVec<[(LocalName, Cow<'_, str>); 8]> = SmallVec::new();

    while pos < len {
        if bytes[pos] != b'<' {
            let Some(text_cow) = scan_text_or_attr(src, &mut pos, b'<') else {
                return false;
            };
            if !text_cow.is_empty() {
                if let Some(parent) = open_nodes.last() {
                    let parent: &Dom<Node> = parent;
                    let no_gc = cx.no_gc();
                    if let Some(last) = parent.get_last_child_unrooted(no_gc) &&
                        let Some(text_node) = last.downcast::<Text>()
                    {
                        text_node
                            .upcast::<CharacterData>()
                            .append_data_unobserved(no_gc, &text_cow);
                    } else {
                        let text_node = match text_cow {
                            Cow::Borrowed(s) => Text::new_from_str(cx, s, target_document),
                            Cow::Owned(s) => Text::new_from_string(cx, s, target_document),
                        };
                        parent.append_detached_child_unchecked(text_node.upcast());
                    }
                } else {
                    if let Some(last) = top_level.last() {
                        let last: &Dom<Node> = last;
                        if let Some(text_node) = last.downcast::<Text>() {
                            text_node
                                .upcast::<CharacterData>()
                                .append_data_unobserved(cx.no_gc(), &text_cow);
                            continue;
                        }
                    }
                    let text_node = match text_cow {
                        Cow::Borrowed(s) => Text::new_from_str(cx, s, target_document),
                        Cow::Owned(s) => Text::new_from_string(cx, s, target_document),
                    };
                    top_level.push(Dom::from_ref(text_node.upcast()));
                }
            }
            continue;
        }

        // Starts with '<'
        pos += 1;
        if pos >= len {
            return false;
        }

        // End tag: `</tag>`
        if bytes[pos] == b'/' {
            pos += 1;
            let name_start = pos;
            while pos < len && bytes[pos].is_ascii_alphanumeric() {
                pos += 1;
            }
            let Some(tag) = FastTag::from_ascii_bytes(&bytes[name_start..pos]) else {
                return false;
            };
            while pos < len && is_html_space(bytes[pos]) {
                pos += 1;
            }
            if pos >= len || bytes[pos] != b'>' {
                return false;
            }
            pos += 1;

            if open_tags.pop() != Some(tag) {
                return false;
            }
            open_nodes.pop();
            continue;
        }

        // Start tag: `<tag ...>`
        if !bytes[pos].is_ascii_alphabetic() {
            return false;
        }
        let name_start = pos;
        while pos < len && bytes[pos].is_ascii_alphanumeric() {
            pos += 1;
        }
        let Some(tag) = FastTag::from_ascii_bytes(&bytes[name_start..pos]) else {
            return false;
        };

        // Check HTML5 implicit-close / nesting constraints before proceeding.
        if !open_tags.is_empty() {
            if open_tags.len() >= MAX_NESTING_DEPTH {
                return false;
            }
            match tag {
                FastTag::A => {
                    if open_tags.contains(&FastTag::A) {
                        return false;
                    }
                },
                FastTag::Button => {
                    if open_tags.contains(&FastTag::Button) {
                        return false;
                    }
                },
                FastTag::Li => {
                    for &ancestor in open_tags.iter().rev() {
                        if ancestor == FastTag::Li {
                            return false;
                        }
                        if matches!(ancestor, FastTag::Ul | FastTag::Ol) {
                            break;
                        }
                    }
                },
                t if t.is_heading() => {
                    if open_tags.iter().any(|t| t.is_heading()) {
                        return false;
                    }
                },
                _ => {},
            }
            if tag.closes_open_p() && open_tags.contains(&FastTag::P) {
                return false;
            }
        }

        // Parse attributes into `attrs_buf` before allocating the element so any bail is
        // completely side-effect-free.
        attrs_buf.clear();
        let mut self_closing = false;
        loop {
            while pos < len && is_html_space(bytes[pos]) {
                pos += 1;
            }
            if pos >= len {
                return false;
            }
            let b = bytes[pos];
            if b == b'>' {
                pos += 1;
                break;
            }
            if b == b'/' {
                pos += 1;
                if pos < len && bytes[pos] == b'>' {
                    self_closing = true;
                    pos += 1;
                    break;
                }
                return false;
            }

            // Attribute name: restrict to simple ASCII `[A-Za-z0-9_-]+` starting with ASCII alpha.
            if !b.is_ascii_alphabetic() || attrs_buf.len() >= MAX_FAST_ATTRS {
                return false;
            }
            let attr_start = pos;
            let mut has_upper = false;
            while pos < len {
                let c = bytes[pos];
                if c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-' || c == b'_' {
                    pos += 1;
                } else if c.is_ascii_uppercase() {
                    has_upper = true;
                    pos += 1;
                } else {
                    break;
                }
            }
            let raw_attr_name = &src[attr_start..pos];
            let lower_owned;
            let lower_name = if has_upper {
                lower_owned = raw_attr_name.to_ascii_lowercase();
                lower_owned.as_str()
            } else {
                raw_attr_name
            };
            // Bail on customized built-in elements (`is="..."`).
            if lower_name == "is" {
                return false;
            }
            let attr_local = intern_attr_name_fast(lower_name);
            // Bail on duplicate attributes (let html5ever record `had_duplicate_attributes`).
            if attrs_buf.iter().any(|(existing, _)| *existing == attr_local) {
                return false;
            }

            while pos < len && is_html_space(bytes[pos]) {
                pos += 1;
            }
            let attr_value = if pos < len && bytes[pos] == b'=' {
                pos += 1;
                while pos < len && is_html_space(bytes[pos]) {
                    pos += 1;
                }
                if pos >= len {
                    return false;
                }
                let q = bytes[pos];
                if q == b'"' || q == b'\'' {
                    pos += 1;
                    let Some(val) = scan_text_or_attr(src, &mut pos, q) else {
                        return false;
                    };
                    if pos >= len || bytes[pos] != q {
                        return false;
                    }
                    pos += 1;
                    val
                } else {
                    // Unquoted attribute value
                    let val_start = pos;
                    while pos < len {
                        let c = bytes[pos];
                        if is_html_space(c) || c == b'>' {
                            break;
                        }
                        if matches!(c, b'"' | b'\'' | b'<' | b'=' | b'`' | b'\0' | b'\r' | b'&') {
                            return false;
                        }
                        pos += 1;
                    }
                    if pos == val_start {
                        return false;
                    }
                    Cow::Borrowed(&src[val_start..pos])
                }
            } else {
                Cow::Borrowed("")
            };

            // `<input type="image">` initiates eager image fetches via its UA shadow tree;
            // bail so a later mid-fragment fallback cannot leave speculative loads behind.
            if tag == FastTag::Input &&
                attr_local == local_name!("type") &&
                attr_value.eq_ignore_ascii_case("image")
            {
                return false;
            }

            attrs_buf.push((attr_local, attr_value));
        }

        // In HTML5, `/>` on a non-void element does NOT close it; bail to html5ever.
        if self_closing && !tag.is_void() {
            return false;
        }

        let element = tag.create_element(cx, target_document);
        if !attrs_buf.is_empty() {
            element.attrs().reserve_exact(attrs_buf.len());
            if tag == FastTag::Input {
                let input = element.downcast::<HTMLInputElement>().unwrap();
                let mut has_value_attr = false;
                let mut has_checked_attr = false;
                let mut has_constraint_attr = false;
                input.set_parser_creating(true);
                for (attr_local, attr_val) in attrs_buf.drain(..) {
                    if attr_local == local_name!("class") {
                        element.set_class_attribute_from_parser_fresh_str(&attr_val);
                    } else {
                        if attr_local == local_name!("value") {
                            has_value_attr = true;
                        } else if attr_local == local_name!("checked") {
                            has_checked_attr = true;
                        } else if is_input_constraint_attr(&attr_local) {
                            has_constraint_attr = true;
                        }
                        element.set_attribute_from_parser_fresh(
                            cx,
                            QualName::new(None, ns!(), attr_local),
                            fast_attr_dom_string(attr_val),
                            false,
                        );
                    }
                }
                input.set_parser_creating(false);
                input.finish_parser_creation_detached(
                    cx,
                    has_value_attr,
                    has_checked_attr,
                    has_constraint_attr,
                );
            } else {
                for (attr_local, attr_val) in attrs_buf.drain(..) {
                    if attr_local == local_name!("class") {
                        element.set_class_attribute_from_parser_fresh_str(&attr_val);
                    } else {
                        element.set_attribute_from_parser_fresh(
                            cx,
                            QualName::new(None, ns!(), attr_local),
                            fast_attr_dom_string(attr_val),
                            false,
                        );
                    }
                }
            }
        } else if tag == FastTag::Input {
            element
                .downcast::<HTMLInputElement>()
                .unwrap()
                .finish_parser_creation_detached(cx, false, false, false);
        }

        let node = element.upcast::<Node>();
        if let Some(parent) = open_nodes.last() {
            parent.append_detached_child_unchecked(node);
        } else {
            top_level.push(Dom::from_ref(node));
        }

        if !tag.is_void() {
            open_tags.push(tag);
            open_nodes.push(Dom::from_ref(node));
        }
    }

    // All opened tags must be cleanly closed at EOF.
    open_tags.is_empty()
}
