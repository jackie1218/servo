/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::io::Read as _;
use std::rc::Rc;
use std::sync::Arc;

use atomic_refcell::AtomicRefCell;
use base64::Engine as _;
use bytes::Bytes;
use cssparser::Parser;
use dom_struct::dom_struct;
use euclid::default::Transform3D;
use flate2::read::GzDecoder;
use html5ever::{LocalName, Namespace, Prefix, local_name, ns};
use js::context::{JSContext, NoGC};
use js::rust::HandleObject;
use layout_api::{BoxAreaType, SVGElementData};
use net_traits::request::{Destination, InternalRequest, RequestBuilder, RequestId, RequestMode};
use net_traits::{FetchMetadata, NetworkError, ResourceFetchTiming};
use resvg::usvg::roxmltree;
use rustc_hash::FxHashMap;
use script_bindings::cell::DomRefCell;
use servo_url::{ImmutableOrigin, ServoUrl};
use style::Atom;
use style::attr::{AttrValue, parse_double};
use style::color::{AbsoluteColor, ColorSpace};
use style::parser::ParserContext;
use style::properties::ComputedValues;
use style::properties::longhands::visibility::computed_value::T as Visibility;
use style::str::char_is_whitespace;
use style::stylesheets::Origin;
use style::values::computed::length_percentage::Unpacked as UnpackedLengthPercentage;
use style::values::computed::{
    DominantBaseline, FontStyle, FontWeight, FontWidth, SVGPaint as ComputedSVGPaint,
    SVGPaintOrder, TextAnchor,
};
use style::values::generics::length::GenericSize;
use style::values::generics::svg::{
    SVGOpacity, SVGPaintFallback, SVGPaintKind, SVGStrokeDashArray,
};
use style::values::specified::LengthPercentage;
use style_traits::{ParsingMode, ToCss};
use uuid::Uuid;

use crate::dom::bindings::codegen::Bindings::DOMMatrixBinding::DOMMatrix2DInit;
use crate::dom::bindings::codegen::Bindings::SVGSVGElementBinding::SVGSVGElementMethods;
use crate::dom::bindings::error::Fallible;
use crate::dom::bindings::inheritance::{Castable, CharacterDataTypeId, NodeTypeId};
use crate::dom::bindings::refcounted::Trusted;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{DomRoot, LayoutDom};
use crate::dom::bindings::str::DOMString;
use crate::dom::characterdata::CharacterData;
use crate::dom::console::Console;
use crate::dom::csp::{GlobalCspReporting, Violation};
use crate::dom::document::Document;
use crate::dom::dommatrix::DOMMatrix;
use crate::dom::dommatrixreadonly::dommatrix2dinit_to_matrix;
use crate::dom::element::attributes::storage::AttrRef;
use crate::dom::element::{AttributeMutation, Element};
use crate::dom::globalscope::GlobalScope;
use crate::dom::iterators::ShadowIncluding;
use crate::dom::node::virtualmethods::VirtualMethods;
use crate::dom::node::{
    ChildrenMutation, CloneChildrenFlag, Node, NodeDamage, NodeTraits, UnbindContext,
};
use crate::dom::performance::performanceresourcetiming::InitiatorType;
use crate::dom::processinginstruction::ProcessingInstruction;
use crate::dom::svg::svggraphicselement::SVGGraphicsElement;
use crate::dom::svg::svgtransform::SVGTransform;
use crate::event_loop::document_loader::LoadType;
use crate::fetch::fetch::RequestWithGlobalScope;
use crate::fetch::network_listener::{self, FetchResponseListener, ResourceTimingListener};
use crate::url::ensure_blob_referenced_by_url_is_kept_alive;

const INLINE_COLOR: u32 = 1 << 0;
const INLINE_FILL: u32 = 1 << 1;
const INLINE_FILL_OPACITY: u32 = 1 << 2;
const INLINE_FILL_RULE: u32 = 1 << 3;
const INLINE_CLIP_RULE: u32 = 1 << 4;
const INLINE_STROKE: u32 = 1 << 5;
const INLINE_STROKE_OPACITY: u32 = 1 << 6;
const INLINE_STROKE_WIDTH: u32 = 1 << 7;
const INLINE_PAINT_ORDER: u32 = 1 << 8;
const INLINE_FONT_FAMILY: u32 = 1 << 9;
const INLINE_FONT_SIZE: u32 = 1 << 10;
const INLINE_FONT_WEIGHT: u32 = 1 << 11;
const INLINE_FONT_STYLE: u32 = 1 << 12;
const INLINE_FONT_STRETCH: u32 = 1 << 13;
const INLINE_DOMINANT_BASELINE: u32 = 1 << 14;
const INLINE_TEXT_ANCHOR: u32 = 1 << 15;
const INLINE_LETTER_SPACING: u32 = 1 << 16;
const INLINE_WORD_SPACING: u32 = 1 << 17;
const INLINE_DISPLAY: u32 = 1 << 18;
const INLINE_OPACITY: u32 = 1 << 19;
const INLINE_ALL_FONT: u32 = INLINE_FONT_FAMILY |
    INLINE_FONT_SIZE |
    INLINE_FONT_WEIGHT |
    INLINE_FONT_STYLE |
    INLINE_FONT_STRETCH;
const INLINE_ALL_PROPS: u32 = (1 << 20) - 1;

/// Scan inline `style="..."` declaration names into a compact bitmask in one allocation-free pass.
fn parse_inline_style_flags(style: &str) -> u32 {
    let mut flags = 0u32;
    for decl in style.split(';') {
        let Some((name, _)) = decl.split_once(':') else {
            continue;
        };
        let name = name.trim();
        if name.eq_ignore_ascii_case("color") {
            flags |= INLINE_COLOR;
        } else if name.eq_ignore_ascii_case("fill") {
            flags |= INLINE_FILL;
        } else if name.eq_ignore_ascii_case("fill-opacity") {
            flags |= INLINE_FILL_OPACITY;
        } else if name.eq_ignore_ascii_case("fill-rule") {
            flags |= INLINE_FILL_RULE;
        } else if name.eq_ignore_ascii_case("clip-rule") {
            flags |= INLINE_CLIP_RULE;
        } else if name.eq_ignore_ascii_case("stroke") {
            flags |= INLINE_STROKE;
        } else if name.eq_ignore_ascii_case("stroke-opacity") {
            flags |= INLINE_STROKE_OPACITY;
        } else if name.eq_ignore_ascii_case("stroke-width") {
            flags |= INLINE_STROKE_WIDTH;
        } else if name.eq_ignore_ascii_case("paint-order") {
            flags |= INLINE_PAINT_ORDER;
        } else if name.eq_ignore_ascii_case("font") {
            flags |= INLINE_ALL_FONT;
        } else if name.eq_ignore_ascii_case("font-family") {
            flags |= INLINE_FONT_FAMILY;
        } else if name.eq_ignore_ascii_case("font-size") {
            flags |= INLINE_FONT_SIZE;
        } else if name.eq_ignore_ascii_case("font-weight") {
            flags |= INLINE_FONT_WEIGHT;
        } else if name.eq_ignore_ascii_case("font-style") {
            flags |= INLINE_FONT_STYLE;
        } else if name.eq_ignore_ascii_case("font-stretch") {
            flags |= INLINE_FONT_STRETCH;
        } else if name.eq_ignore_ascii_case("dominant-baseline") {
            flags |= INLINE_DOMINANT_BASELINE;
        } else if name.eq_ignore_ascii_case("text-anchor") {
            flags |= INLINE_TEXT_ANCHOR;
        } else if name.eq_ignore_ascii_case("letter-spacing") {
            flags |= INLINE_LETTER_SPACING;
        } else if name.eq_ignore_ascii_case("word-spacing") {
            flags |= INLINE_WORD_SPACING;
        } else if name.eq_ignore_ascii_case("display") {
            flags |= INLINE_DISPLAY;
        } else if name.eq_ignore_ascii_case("opacity") {
            flags |= INLINE_OPACITY;
        } else if name.eq_ignore_ascii_case("all") {
            flags |= INLINE_ALL_PROPS;
        }
    }
    flags
}

fn strip_px_number(token: &str) -> Option<&str> {
    let trimmed = token.trim();
    let num_part = if trimmed.len() >= 2 && trimmed[trimmed.len() - 2..].eq_ignore_ascii_case("px") {
        trimmed[..trimmed.len() - 2].trim_end()
    } else {
        trimmed
    };
    if num_part.is_empty() {
        return None;
    }
    let val = num_part.parse::<f64>().ok()?;
    val.is_finite().then_some(num_part)
}

fn is_zero_css_length(token: &str) -> bool {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return false;
    }
    let num_end = trimmed
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '+' | '-' | '.' | 'e' | 'E')))
        .unwrap_or(trimmed.len());
    let (num_part, unit_part) = trimmed.split_at(num_end);
    let unit_ok = unit_part.is_empty() ||
        unit_part.bytes().all(|b| b.is_ascii_alphabetic() || b == b'%');
    if !unit_ok || num_part.is_empty() {
        return false;
    }
    num_part.parse::<f64>().is_ok_and(|v| v == 0.0)
}

/// Convert 2D-equivalent `translate3d(x, y, 0px)` calls into `translate(x, y)` (unitless px)
/// so `usvg` parses Lottie and CSS-animated SVG transforms cleanly without warnings.
fn normalize_translate3d_2d(input: &str) -> Cow<'_, str> {
    const NEEDLE: &[u8] = b"translate3d(";
    let bytes = input.as_bytes();
    if bytes.len() < NEEDLE.len() {
        return Cow::Borrowed(input);
    }

    let mut out: Option<String> = None;
    let mut last_copied = 0usize;
    let mut i = 0usize;

    while i + NEEDLE.len() <= bytes.len() {
        if bytes[i..i + NEEDLE.len()].eq_ignore_ascii_case(NEEDLE) &&
            (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'-' || bytes[i - 1] == b'_'))
        {
            let args_start = i + NEEDLE.len();
            let mut depth = 1usize;
            let mut j = args_start;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {},
                }
                j += 1;
            }
            if depth == 0 {
                let args_str = &input[args_start..j - 1];
                let mut parts = [""; 3];
                let mut part_count = 0usize;
                let mut seg_start = 0usize;
                let mut paren_depth = 0usize;
                let mut too_many = false;
                for (idx, b) in args_str.bytes().enumerate() {
                    match b {
                        b'(' => paren_depth += 1,
                        b')' => paren_depth = paren_depth.saturating_sub(1),
                        b',' if paren_depth == 0 => {
                            if part_count < 3 {
                                parts[part_count] = &args_str[seg_start..idx];
                                part_count += 1;
                                seg_start = idx + 1;
                            } else {
                                too_many = true;
                                break;
                            }
                        },
                        _ => {},
                    }
                }
                if !too_many && part_count == 2 {
                    parts[2] = &args_str[seg_start..];
                    part_count = 3;
                }
                if !too_many &&
                    part_count == 3 &&
                    is_zero_css_length(parts[2]) &&
                    let (Some(tx), Some(ty)) = (strip_px_number(parts[0]), strip_px_number(parts[1]))
                {
                    let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
                    buf.push_str(&input[last_copied..i]);
                    let _ = write!(buf, "translate({tx}, {ty})");
                    last_copied = j;
                    i = j;
                    continue;
                }
            }
        }
        i += 1;
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&input[last_copied..]);
            Cow::Owned(buf)
        },
        None => Cow::Borrowed(input),
    }
}

const ATTR_VIEWBOX: u32 = 1 << 20;
const ATTR_WIDTH: u32 = 1 << 21;
const ATTR_HEIGHT: u32 = 1 << 22;

fn write_xml_escaped_attr(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut last = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            b'"' => "&quot;",
            _ => continue,
        };
        if i > last {
            out.push_str(&s[last..i]);
        }
        out.push_str(esc);
        last = i + 1;
    }
    if last < bytes.len() {
        out.push_str(&s[last..]);
    }
}

fn write_xml_escaped_text(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut last = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            _ => continue,
        };
        if i > last {
            out.push_str(&s[last..i]);
        }
        out.push_str(esc);
        last = i + 1;
    }
    if last < bytes.len() {
        out.push_str(&s[last..]);
    }
}

fn write_svg_color(out: &mut String, color: &AbsoluteColor) {
    let srgb = color.to_color_space(ColorSpace::Srgb);
    let r = (srgb.components.0.clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (srgb.components.1.clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (srgb.components.2.clamp(0.0, 1.0) * 255.0).round() as u8;
    let a = (srgb.alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    if a == 255 {
        let _ = write!(out, "#{r:02x}{g:02x}{b:02x}");
    } else {
        let _ = write!(out, "#{r:02x}{g:02x}{b:02x}{a:02x}");
    }
}

fn format_svg_color(color: &AbsoluteColor) -> String {
    let mut out = String::with_capacity(9);
    write_svg_color(&mut out, color);
    out
}

fn format_svg_paint(paint: &ComputedSVGPaint, current_color: &AbsoluteColor) -> Option<String> {
    let mut out = match &paint.kind {
        SVGPaintKind::None => "none".to_string(),
        SVGPaintKind::Color(color) => {
            format_svg_color(&color.resolve_to_absolute(current_color))
        },
        SVGPaintKind::PaintServer(url) => {
            let fragment = url.url().and_then(|u| u.fragment())?;
            format!("url(#{fragment})")
        },
        SVGPaintKind::ContextFill => "context-fill".to_string(),
        SVGPaintKind::ContextStroke => "context-stroke".to_string(),
    };
    match &paint.fallback {
        SVGPaintFallback::Unset => {},
        SVGPaintFallback::None => out.push_str(" none"),
        SVGPaintFallback::Color(color) => {
            out.push(' ');
            write_svg_color(&mut out, &color.resolve_to_absolute(current_color));
        },
    }
    Some(out)
}

fn write_svg_opacity(out: &mut String, opacity: &SVGOpacity<f32>) {
    match opacity {
        SVGOpacity::Opacity(value) => {
            let _ = write!(out, "{value}");
        },
        SVGOpacity::ContextFillOpacity => out.push_str("context-fill-opacity"),
        SVGOpacity::ContextStrokeOpacity => out.push_str("context-stroke-opacity"),
    }
}

fn format_svg_font_style(style: FontStyle) -> &'static str {
    if style == FontStyle::NORMAL {
        "normal"
    } else if style == FontStyle::ITALIC {
        "italic"
    } else {
        "oblique"
    }
}

fn format_svg_font_stretch(width: FontWidth) -> &'static str {
    let pct = width.to_percentage().0 * 100.0;
    if pct <= 56.25 {
        "ultra-condensed"
    } else if pct <= 68.75 {
        "extra-condensed"
    } else if pct <= 81.25 {
        "condensed"
    } else if pct <= 93.75 {
        "semi-condensed"
    } else if pct < 106.25 {
        "normal"
    } else if pct < 118.75 {
        "semi-expanded"
    } else if pct < 137.5 {
        "expanded"
    } else if pct < 175.0 {
        "extra-expanded"
    } else {
        "ultra-expanded"
    }
}

fn format_svg_dominant_baseline(baseline: DominantBaseline) -> &'static str {
    match baseline {
        DominantBaseline::Auto => "auto",
        DominantBaseline::TextBottom => "text-after-edge",
        DominantBaseline::Alphabetic => "alphabetic",
        DominantBaseline::Ideographic => "ideographic",
        DominantBaseline::Middle => "middle",
        DominantBaseline::Central => "central",
        DominantBaseline::Mathematical => "mathematical",
        DominantBaseline::Hanging => "hanging",
        DominantBaseline::TextTop => "text-before-edge",
    }
}

fn svg_attr_flag(name: &str) -> u32 {
    match name {
        "color" => INLINE_COLOR,
        "fill" => INLINE_FILL,
        "fill-opacity" => INLINE_FILL_OPACITY,
        "fill-rule" => INLINE_FILL_RULE,
        "clip-rule" => INLINE_CLIP_RULE,
        "stroke" => INLINE_STROKE,
        "stroke-opacity" => INLINE_STROKE_OPACITY,
        "stroke-width" => INLINE_STROKE_WIDTH,
        "paint-order" => INLINE_PAINT_ORDER,
        "font-family" => INLINE_FONT_FAMILY,
        "font-size" => INLINE_FONT_SIZE,
        "font-weight" => INLINE_FONT_WEIGHT,
        "font-style" => INLINE_FONT_STYLE,
        "font-stretch" => INLINE_FONT_STRETCH,
        "dominant-baseline" => INLINE_DOMINANT_BASELINE,
        "text-anchor" => INLINE_TEXT_ANCHOR,
        "letter-spacing" => INLINE_LETTER_SPACING,
        "word-spacing" => INLINE_WORD_SPACING,
        "display" => INLINE_DISPLAY,
        "opacity" => INLINE_OPACITY,
        "viewBox" => ATTR_VIEWBOX,
        "width" => ATTR_WIDTH,
        "height" => ATTR_HEIGHT,
        _ => 0,
    }
}

const MAX_EXTERNAL_SVG_CACHE_ENTRIES: usize = 128;
const MAX_EXTERNAL_SVG_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone)]
struct CachedExternalFragment {
    tag_name: String,
    attrs_without_id: String,
    inner_xml: String,
    defs_xml: Option<String>,
}

struct CachedExternalSvgDoc {
    xml: String,
    extracted_fragments: RefCell<FxHashMap<String, Option<CachedExternalFragment>>>,
}

impl CachedExternalSvgDoc {
    fn extract_fragment(&self, fragment: &str) -> Option<CachedExternalFragment> {
        if let Some(cached) = self.extracted_fragments.borrow().get(fragment) {
            return cached.clone();
        }
        let extracted = extract_external_svg_fragment(&self.xml, fragment);
        self.extracted_fragments
            .borrow_mut()
            .insert(fragment.to_owned(), extracted.clone());
        extracted
    }
}

enum ExternalSvgCacheEntry {
    Pending {
        waiters: Vec<(Uuid, Trusted<SVGSVGElement>)>,
    },
    Loaded(Arc<CachedExternalSvgDoc>),
    Failed,
}

thread_local! {
    static EXTERNAL_SVG_USE_CACHE: RefCell<FxHashMap<(ImmutableOrigin, ServoUrl), ExternalSvgCacheEntry>> =
        RefCell::new(FxHashMap::default());
}

fn write_roxml_attr(out: &mut String, attr: roxmltree::Attribute<'_, '_>, skip_id: bool) {
    let name = attr.name();
    let ns = attr.namespace();
    if ns.is_none() && ((skip_id && name == "id") || name == "xmlns") {
        return;
    }
    match ns {
        Some("http://www.w3.org/2000/xmlns/") => return,
        Some("http://www.w3.org/1999/xlink") => {
            out.push_str(" xlink:");
            out.push_str(name);
        },
        Some("http://www.w3.org/XML/1998/namespace") => {
            out.push_str(" xml:");
            out.push_str(name);
        },
        Some(_) => return,
        None => {
            out.push(' ');
            out.push_str(name);
        },
    }
    out.push_str("=\"");
    write_xml_escaped_attr(out, attr.value());
    out.push('"');
}

fn write_roxml_node(node: roxmltree::Node<'_, '_>, out: &mut String) {
    if node.is_element() {
        let tag = node.tag_name().name();
        out.push('<');
        out.push_str(tag);
        for attr in node.attributes() {
            write_roxml_attr(out, attr, false);
        }
        let mut children = node.children().peekable();
        if children.peek().is_none() {
            out.push_str("/>");
            return;
        }
        out.push('>');
        for child in children {
            write_roxml_node(child, out);
        }
        out.push_str("</");
        out.push_str(tag);
        out.push('>');
    } else if node.is_text() &&
        let Some(text) = node.text()
    {
        write_xml_escaped_text(out, text);
    }
}

fn extract_external_svg_fragment(xml: &str, fragment: &str) -> Option<CachedExternalFragment> {
    let xml_opt = roxmltree::ParsingOptions {
        allow_dtd: true,
        ..Default::default()
    };
    let doc = roxmltree::Document::parse_with_options(xml, xml_opt).ok()?;
    let target = doc
        .descendants()
        .find(|n| n.is_element() && n.attribute("id") == Some(fragment))?;

    let tag_name = target.tag_name().name().to_owned();
    let mut attrs_without_id = String::new();
    for attr in target.attributes() {
        write_roxml_attr(&mut attrs_without_id, attr, true);
    }

    let mut inner_xml = String::new();
    for child in target.children() {
        write_roxml_node(child, &mut inner_xml);
    }

    // If the extracted fragment references internal IDs (e.g. `url(#grad)` or `#part`), also
    // pull in `<defs>` children from the external SVG document.
    let defs_xml = if inner_xml.contains('#') || attrs_without_id.contains('#') {
        let mut defs_buf = String::new();
        for node in doc.descendants() {
            if node.is_element() && node.tag_name().name() == "defs" {
                for child in node.children() {
                    if child != target {
                        write_roxml_node(child, &mut defs_buf);
                    }
                }
            }
        }
        if defs_buf.is_empty() {
            None
        } else {
            Some(defs_buf)
        }
    } else {
        None
    };

    Some(CachedExternalFragment {
        tag_name,
        attrs_without_id,
        inner_xml,
        defs_xml,
    })
}

struct ExternalSvgUseFetchContext {
    cache_key: (ImmutableOrigin, ServoUrl),
    doc: Trusted<Document>,
    url: ServoUrl,
    bytes: Vec<u8>,
    ok: bool,
}

impl FetchResponseListener for ExternalSvgUseFetchContext {
    fn process_request_body(&mut self, _: &GlobalScope, _: RequestId) {}

    fn process_response(
        &mut self,
        _: &mut JSContext,
        _: &GlobalScope,
        _: RequestId,
        metadata: Result<FetchMetadata, NetworkError>,
    ) {
        match metadata {
            Ok(fetch_metadata) => {
                let meta = fetch_metadata.metadata();
                let same_origin = meta.final_url.origin() == self.cache_key.0 ||
                    meta.final_url.scheme() == "data";
                if !meta.status.is_success() || !same_origin {
                    self.ok = false;
                }
            },
            Err(_) => {
                self.ok = false;
            },
        }
    }

    fn process_response_chunk(
        &mut self,
        _: &mut JSContext,
        _: &GlobalScope,
        _: RequestId,
        payload: Bytes,
    ) {
        if !self.ok {
            return;
        }
        if self.bytes.len().saturating_add(payload.len()) > MAX_EXTERNAL_SVG_BYTES {
            self.ok = false;
            self.bytes.clear();
            return;
        }
        self.bytes.extend_from_slice(&payload);
    }

    fn process_response_eof(
        mut self,
        cx: &mut JSContext,
        global: &GlobalScope,
        _: RequestId,
        response: Result<(), NetworkError>,
        timing: ResourceFetchTiming,
    ) {
        let raw_bytes = std::mem::take(&mut self.bytes);
        let parsed_doc = if self.ok && response.is_ok() && !raw_bytes.is_empty() {
            let decoded_bytes = if raw_bytes.starts_with(&[0x1f, 0x8b]) {
                let mut decoder = GzDecoder::new(raw_bytes.as_slice());
                let mut out = Vec::new();
                decoder.read_to_end(&mut out).ok().map(|_| out)
            } else {
                Some(raw_bytes)
            };
            decoded_bytes
                .and_then(|raw| String::from_utf8(raw).ok())
                .and_then(|text| {
                    let xml = text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned();
                    let xml_opt = roxmltree::ParsingOptions {
                        allow_dtd: true,
                        ..Default::default()
                    };
                    roxmltree::Document::parse_with_options(&xml, xml_opt).ok()?;
                    Some(Arc::new(CachedExternalSvgDoc {
                        xml,
                        extracted_fragments: RefCell::new(FxHashMap::default()),
                    }))
                })
        } else {
            None
        };

        let waiters = EXTERNAL_SVG_USE_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            let new_entry = match parsed_doc {
                Some(doc) => ExternalSvgCacheEntry::Loaded(doc),
                None => ExternalSvgCacheEntry::Failed,
            };
            match cache.insert(self.cache_key.clone(), new_entry) {
                Some(ExternalSvgCacheEntry::Pending { waiters }) => waiters,
                _ => Vec::new(),
            }
        });

        let no_gc = cx.no_gc();
        for (_, waiter) in waiters {
            let svg = waiter.root();
            if svg.upcast::<Node>().is_connected() {
                svg.mark_subtree_dirty(no_gc);
            }
        }

        network_listener::submit_timing(cx, global, &self, &response, &timing);
        self.doc.root().finish_load(LoadType::Image(self.url), cx);
    }

    fn process_csp_violations(
        &mut self,
        cx: &mut JSContext,
        global: &GlobalScope,
        _request_id: RequestId,
        violations: Vec<Violation>,
    ) {
        global.report_csp_violations(cx, violations, None, None);
    }

    fn process_content_length(&mut self, _: RequestId, size: usize) {
        if size <= MAX_EXTERNAL_SVG_BYTES {
            self.bytes.reserve(size.saturating_sub(self.bytes.len()));
        } else {
            self.ok = false;
        }
    }
}

impl ResourceTimingListener for ExternalSvgUseFetchContext {
    fn resource_timing_information(&self) -> (InitiatorType, ServoUrl) {
        (InitiatorType::LocalName(local_name!("use")), self.url.clone())
    }
}

fn start_external_svg_use_fetch(
    document: &Document,
    origin: ImmutableOrigin,
    doc_url: ServoUrl,
) {
    let global = document.global();
    let url_with_claim = ensure_blob_referenced_by_url_is_kept_alive(&global, doc_url.clone());
    let mut request = RequestBuilder::new(
        Some(document.webview_id()),
        url_with_claim,
        global.get_referrer(),
    )
    .destination(Destination::Image)
    .is_internal_request(InternalRequest::Yes)
    .with_global_scope(&global);

    if doc_url.scheme() != "data" {
        request = request.mode(RequestMode::SameOrigin);
    }

    let context = ExternalSvgUseFetchContext {
        cache_key: (origin, doc_url.clone()),
        doc: Trusted::new(document),
        url: doc_url.clone(),
        bytes: Vec::new(),
        ok: true,
    };

    document.fetch_blocking(LoadType::Image(doc_url), request, context);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UseHrefAttrKind {
    Href,
    XlinkHref,
}

struct ExternalInlineEntry {
    key: (ServoUrl, String),
    synthetic_id: String,
    fragment: CachedExternalFragment,
}

struct SvgSerializeContext<'a> {
    root_svg: &'a SVGSVGElement,
    document: &'a Document,
    saw_text: bool,
    root_layout_content_size: Option<(f32, f32)>,
    root_synthetic_width: Option<f32>,
    root_synthetic_height: Option<f32>,
    use_targets: Vec<DomRoot<Node>>,
    external_inlines: Vec<ExternalInlineEntry>,
    decls_buf: String,
}

#[dom_struct]
pub(crate) struct SVGSVGElement {
    svggraphicselement: SVGGraphicsElement,
    #[no_trace]
    uuid: Cell<Uuid>,
    /// Monotonically incremented per distinct serialization to form compact synthetic
    /// `about:servo-inline-svg/<uuid>/<gen>` URLs for direct `ImageCache` insertion.
    serialization_generation: Cell<u64>,
    viewbox_ratio: Cell<Option<f32>>,
    /// Set when the `<svg>` or any SVG descendant has mutated since the last serialization.
    /// Kept separate from `cached_serialized_data_url` so layout keeps rendering the previous
    /// rasterized frame while re-serialization and re-rasterization proceed.
    dirty_for_serialization: Cell<bool>,
    /// Set when root sizing/viewport attributes (`width`, `height`, `viewBox`,
    /// `preserveAspectRatio`) change so serialization bypasses the in-place pixel-only fast
    /// path and refreshes `VectorImage.metadata` and layout's DPR-scaled rasterization size.
    needs_metadata_refresh: Cell<bool>,
    /// Synthetic root `width`/`height` last emitted for viewBox-less CSS-sized `<svg>` roots,
    /// tracked so CSS/layout box resizes trigger a metadata refresh.
    last_root_synthetic_width: Cell<Option<f32>>,
    last_root_synthetic_height: Cell<Option<f32>>,
    /// Tracks whether the subtree may contain `<text>`/`<tspan>`/`<textPath>` elements so
    /// non-text SVGs skip font property formatting during single-pass serialization.
    subtree_may_have_text: Cell<bool>,
    /// Byte length of the most recent serialized XML payload to pre-size the output buffer in O(1).
    last_serialized_len: Cell<usize>,
    // The serialized source URL for the subtree rooted at this SVG element (either a compact
    // `about:servo-inline-svg/...` URL pre-populated in `ImageCache` or a fallback `data:` URL).
    // This is cached to avoid recomputation on each layout and must be invalidated when the
    // subtree changes.
    #[no_trace]
    cached_serialized_data_url: AtomicRefCell<Option<Result<ServoUrl, ()>>>,
    /// Last serialized raw XML string so unchanged re-serializations skip image updates
    /// and a second reflow.
    last_serialized_xml: DomRefCell<Option<String>>,
}

impl SVGSVGElement {
    fn new_inherited(
        local_name: LocalName,
        prefix: Option<Prefix>,
        document: &Document,
    ) -> SVGSVGElement {
        SVGSVGElement {
            svggraphicselement: SVGGraphicsElement::new_inherited(local_name, prefix, document),
            uuid: Cell::new(Uuid::new_v4()),
            serialization_generation: Cell::new(0),
            viewbox_ratio: Default::default(),
            dirty_for_serialization: Cell::new(false),
            needs_metadata_refresh: Cell::new(false),
            last_root_synthetic_width: Cell::new(None),
            last_root_synthetic_height: Cell::new(None),
            subtree_may_have_text: Cell::new(true),
            last_serialized_len: Cell::new(256),
            cached_serialized_data_url: Default::default(),
            last_serialized_xml: Default::default(),
        }
    }

    #[cfg_attr(crown, allow(crown::unrooted_must_root))]
    pub(crate) fn new(
        cx: &mut js::context::JSContext,
        local_name: LocalName,
        prefix: Option<Prefix>,
        document: &Document,
        proto: Option<HandleObject>,
    ) -> DomRoot<SVGSVGElement> {
        Node::reflect_weak_referenceable_node_with_proto(
            cx,
            Rc::new(SVGSVGElement::new_inherited(local_name, prefix, document)),
            document,
            proto,
        )
    }

    /// Mark this `<svg>` dirty for re-serialization on the next rendering pass without evicting
    /// its currently displayed rasterized image. O(1) when already marked dirty.
    pub(crate) fn mark_subtree_dirty(&self, no_gc: &NoGC) {
        if self.dirty_for_serialization.replace(true) {
            return;
        }
        self.upcast::<Node>().dirty(no_gc, NodeDamage::Other);
    }

    pub(crate) fn mark_subtree_may_have_text(&self) {
        self.subtree_may_have_text.set(true);
    }

    fn resolve_cross_svg_use_target_by_id(
        &self,
        no_gc: &NoGC,
        document: &Document,
        id: &str,
    ) -> Option<DomRoot<Node>> {
        if id.is_empty() {
            return None;
        }
        let id_atom = Atom::from(id);
        let referenced_element = document
            .id_map()
            .get(no_gc, document.upcast(), &id_atom)?;
        let referenced_node = referenced_element.upcast::<Node>();

        // Don't use this node if it doesn't have an `<svg>` ancestor.
        if !referenced_node
            .inclusive_ancestors_unrooted(no_gc, ShadowIncluding::No)
            .any(|ancestor| ancestor.is::<SVGSVGElement>())
        {
            return None;
        }

        // Don't use this node if it already exists within the same `<svg>` element.
        if referenced_node
            .inclusive_ancestors_unrooted(no_gc, ShadowIncluding::No)
            .any(|ancestor| *ancestor == self.upcast())
        {
            return None;
        }

        Some(DomRoot::from_ref(referenced_node))
    }

    fn resolve_use_reference(
        &self,
        no_gc: &NoGC,
        use_element: &Element,
        ctx: &mut SvgSerializeContext<'_>,
    ) -> Option<(UseHrefAttrKind, String)> {
        let (attr_kind, raw_href) = {
            let attrs = use_element.attrs().borrow();
            let mut null_ns_href: Option<String> = None;
            let mut xlink_href: Option<String> = None;
            for attr in attrs.iter() {
                if attr.local_name() == &local_name!("href") {
                    if attr.namespace() == &ns!() {
                        let attr_val = attr.value();
                        let v: &str = &**attr_val;
                        if !v.is_empty() {
                            null_ns_href = Some(v.to_owned());
                            break;
                        }
                    } else if attr.namespace() == &ns!(xlink) {
                        let attr_val = attr.value();
                        let v: &str = &**attr_val;
                        if !v.is_empty() {
                            xlink_href = Some(v.to_owned());
                        }
                    }
                }
            }
            if let Some(v) = null_ns_href {
                (UseHrefAttrKind::Href, v)
            } else if let Some(v) = xlink_href {
                (UseHrefAttrKind::XlinkHref, v)
            } else {
                return None;
            }
        };

        // Case 1: Same-document fragment `#id`.
        if let Some(fragment) = raw_href.strip_prefix('#') {
            if let Some(target) = self.resolve_cross_svg_use_target_by_id(no_gc, ctx.document, fragment) {
                let target_ref: &Node = &target;
                if !ctx.use_targets.iter().any(|existing| &**existing == target_ref) {
                    ctx.use_targets.push(target);
                }
            }
            return None;
        }

        // Case 2: External (or explicit same-document URL) `url#fragment`.
        let (url_part, fragment) = raw_href.split_once('#')?;
        if url_part.is_empty() || fragment.is_empty() {
            return None;
        }

        let resolved_url = ctx.document.base_url().join(url_part).ok()?;
        let doc_url_current = ctx.document.url();
        if resolved_url.is_equal_excluding_fragments(&doc_url_current) {
            if let Some(target) =
                self.resolve_cross_svg_use_target_by_id(no_gc, ctx.document, fragment)
            {
                let target_ref: &Node = &target;
                if !ctx.use_targets.iter().any(|existing| &**existing == target_ref) {
                    ctx.use_targets.push(target);
                }
            }
            return Some((attr_kind, format!("#{fragment}")));
        }

        let mut doc_url = resolved_url;
        doc_url.set_fragment(None);
        let doc_origin = ctx.document.origin().immutable().clone();
        if doc_url.origin() != doc_origin && doc_url.scheme() != "data" {
            return None;
        }

        enum LookupOutcome {
            Ready(Arc<CachedExternalSvgDoc>),
            NeedFetch,
            WaitingOrFailed,
        }

        let cache_key = (doc_origin.clone(), doc_url.clone());
        let outcome = EXTERNAL_SVG_USE_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            if let Some(entry) = cache.get_mut(&cache_key) {
                match entry {
                    ExternalSvgCacheEntry::Loaded(doc) => LookupOutcome::Ready(doc.clone()),
                    ExternalSvgCacheEntry::Pending { waiters } => {
                        let svg_id = self.uuid.get();
                        if !waiters.iter().any(|(id, _)| *id == svg_id) {
                            waiters.push((svg_id, Trusted::new(self)));
                        }
                        LookupOutcome::WaitingOrFailed
                    },
                    ExternalSvgCacheEntry::Failed => LookupOutcome::WaitingOrFailed,
                }
            } else {
                if cache.len() >= MAX_EXTERNAL_SVG_CACHE_ENTRIES {
                    cache.retain(|_, v| matches!(v, ExternalSvgCacheEntry::Pending { .. }));
                }
                cache.insert(
                    cache_key.clone(),
                    ExternalSvgCacheEntry::Pending {
                        waiters: vec![(self.uuid.get(), Trusted::new(self))],
                    },
                );
                LookupOutcome::NeedFetch
            }
        });

        match outcome {
            LookupOutcome::NeedFetch => {
                start_external_svg_use_fetch(ctx.document, doc_origin, doc_url);
                None
            },
            LookupOutcome::WaitingOrFailed => None,
            LookupOutcome::Ready(cached_doc) => {
                if let Some(existing) = ctx
                    .external_inlines
                    .iter()
                    .find(|entry| entry.key.0 == doc_url && entry.key.1 == fragment)
                {
                    return Some((attr_kind, format!("#{}", existing.synthetic_id)));
                }
                let frag = cached_doc.extract_fragment(fragment)?;
                let synthetic_id = format!("__servo_ext_use_{}", ctx.external_inlines.len());
                let href_out = format!("#{synthetic_id}");
                ctx.external_inlines.push(ExternalInlineEntry {
                    key: (doc_url, fragment.to_owned()),
                    synthetic_id,
                    fragment: frag,
                });
                Some((attr_kind, href_out))
            },
        }
    }

    /// Serialize the live SVG subtree directly into XML in a single pass, register it directly
    /// with `ImageCache::insert_inline_svg` under a compact synthetic URL (falling back to a
    /// base64 `data:image/svg+xml` URL only if `insert_inline_svg` returns `false`), and cache
    /// the resulting URL.
    /// Returns `true` if the cached URL changed and layout needs to be dirtied.
    pub(crate) fn serialize_and_cache_subtree(&self, cx: &mut js::context::JSContext) -> bool {
        self.dirty_for_serialization.set(false);

        let no_gc = cx.no_gc();
        let root_node = self.upcast::<Node>();
        let root_el = self.upcast::<Element>();
        let document = root_node.owner_doc_unrooted(no_gc);
        let owner_window = self.owner_window();

        let (root_has_xlink_ns, root_has_viewbox, root_has_width, root_has_height) = {
            let attrs = root_el.attrs().borrow();
            let mut has_xlink = false;
            let mut has_viewbox = false;
            let mut has_width = false;
            let mut has_height = false;
            for attr in attrs.iter() {
                let attr_ns = attr.namespace();
                let local = attr.local_name();
                if *attr_ns == ns!(xmlns) && *local == local_name!("xlink") {
                    has_xlink = true;
                } else if *attr_ns == ns!() {
                    if *local == local_name!("viewBox") {
                        has_viewbox = true;
                    } else if *local == local_name!("width") {
                        has_width = true;
                    } else if *local == local_name!("height") {
                        has_height = true;
                    }
                }
            }
            (has_xlink, has_viewbox, has_width, has_height)
        };
        let add_xlink_ns = !root_has_xlink_ns;
        let has_text = self.subtree_may_have_text.get();
        let root_layout_content_size = if !root_has_viewbox && (!root_has_width || !root_has_height)
        {
            owner_window
                .box_area_query_without_reflow(root_node, BoxAreaType::Content, true)
                .map(|rect| (rect.size.width.to_f32_px(), rect.size.height.to_f32_px()))
        } else {
            None
        };

        let prev_len = self.last_serialized_len.get();
        let mut xml_source =
            String::with_capacity(prev_len.saturating_add(prev_len / 8).saturating_add(256));
        let mut ctx = SvgSerializeContext {
            root_svg: self,
            document: &document,
            saw_text: false,
            root_layout_content_size,
            root_synthetic_width: None,
            root_synthetic_height: None,
            use_targets: Vec::new(),
            external_inlines: Vec::new(),
            decls_buf: String::with_capacity(128),
        };

        Self::write_svg_node_xml(
            no_gc,
            root_node,
            true,
            None,
            has_text,
            &ns!(),
            add_xlink_ns,
            &mut ctx,
            &mut xml_source,
        );

        self.subtree_may_have_text.set(ctx.saw_text);
        self.last_serialized_len.set(xml_source.len());

        let synthetic_size_changed = ctx.root_synthetic_width != self.last_root_synthetic_width.get() ||
            ctx.root_synthetic_height != self.last_root_synthetic_height.get();
        let needs_metadata_refresh = self.needs_metadata_refresh.get() || synthetic_size_changed;

        if !needs_metadata_refresh &&
            self.cached_serialized_data_url
                .borrow()
                .as_ref()
                .is_some_and(Result::is_ok) &&
            self.last_serialized_xml.borrow().as_deref() == Some(xml_source.as_str())
        {
            return false;
        }

        let generation = self.serialization_generation.get().wrapping_add(1);
        self.serialization_generation.set(generation);
        let svg_uuid = self.uuid.get();
        let inline_url_str = format!("about:servo-inline-svg/{svg_uuid}/{generation}");

        let origin = owner_window.origin().immutable().clone();
        let prev_url = self
            .cached_serialized_data_url
            .borrow()
            .as_ref()
            .and_then(|res| res.as_ref().ok())
            .cloned();

        // Fast path for animated / repeatedly-mutated inline `<svg>` elements that already
        // have an established persistent WebRender `ImageKey`: offload both `usvg` XML parsing
        // and `resvg` rasterization to the ImageCache background pool and update the texture in
        // place without blocking `ScriptThread`, churning URLs, or triggering extra reflows.
        // Bypass this fast path whenever root sizing/viewport metadata changed so `VectorImage`
        // metadata and layout's DPR-scaled rasterization size refresh cleanly.
        if !needs_metadata_refresh &&
            prev_url
                .as_ref()
                .is_some_and(|url| url.scheme() == "about") &&
            owner_window
                .image_cache()
                .update_inline_svg_in_place(svg_uuid, xml_source.as_bytes().to_vec())
        {
            *self.last_serialized_xml.borrow_mut() = Some(xml_source);
            return false;
        }

        // Insert the new inline SVG payload WITHOUT evicting the persistent WebRender ImageKey
        // for `svg_uuid` so animated SVGs keep displaying the previous rasterized frame while
        // the new generation rasterizes in place.
        if let Ok(inline_url) = ServoUrl::parse(&inline_url_str) &&
            owner_window.image_cache().insert_inline_svg(
                inline_url.clone(),
                origin.clone(),
                svg_uuid,
                xml_source.as_bytes().to_vec(),
            )
        {
            if let Some(old_url) = prev_url &&
                old_url != inline_url
            {
                owner_window.layout_mut().remove_cached_image(&old_url);
                owner_window
                    .image_cache()
                    .evict_completed_image(&old_url, &origin, &None);
            }
            self.needs_metadata_refresh.set(false);
            self.last_root_synthetic_width.set(ctx.root_synthetic_width);
            self.last_root_synthetic_height
                .set(ctx.root_synthetic_height);
            *self.cached_serialized_data_url.borrow_mut() = Some(Ok(inline_url));
            *self.last_serialized_xml.borrow_mut() = Some(xml_source);
            return true;
        }

        // Fallback to `data:image/svg+xml;base64,...` if direct `ImageCache::insert_inline_svg`
        // declined the SVG (e.g., stub cache or unparseable markup).
        self.evict_cached_image_entries();
        let base64_encoded_source = base64::engine::general_purpose::STANDARD.encode(&xml_source);
        let data_url = format!("data:image/svg+xml;base64,{base64_encoded_source}");
        match ServoUrl::parse(&data_url) {
            Ok(url) => {
                self.needs_metadata_refresh.set(false);
                self.last_root_synthetic_width.set(ctx.root_synthetic_width);
                self.last_root_synthetic_height
                    .set(ctx.root_synthetic_height);
                *self.cached_serialized_data_url.borrow_mut() = Some(Ok(url));
                *self.last_serialized_xml.borrow_mut() = Some(xml_source);
                true
            },
            Err(error) => {
                error!("Unable to parse serialized SVG data url: {error}");
                self.needs_metadata_refresh.set(false);
                self.last_root_synthetic_width.set(None);
                self.last_root_synthetic_height.set(None);
                *self.cached_serialized_data_url.borrow_mut() = Some(Err(()));
                *self.last_serialized_xml.borrow_mut() = None;
                false
            },
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn write_svg_node_xml(
        no_gc: &NoGC,
        node: &Node,
        is_root_svg: bool,
        parent_style: Option<&ComputedValues>,
        has_text: bool,
        current_default_ns: &Namespace,
        add_xlink_ns: bool,
        ctx: &mut SvgSerializeContext<'_>,
        out: &mut String,
    ) {
        match node.type_id() {
            NodeTypeId::Element(_) => {
                let el = node.downcast::<Element>().unwrap();
                let is_svg = el.namespace() == &ns!(svg);
                if is_svg && matches!(el.local_name().as_ref(), "text" | "tspan" | "textPath") {
                    ctx.saw_text = true;
                }
                let rewritten_use_href = if is_svg && el.local_name() == &local_name!("use") {
                    ctx.root_svg.resolve_use_reference(no_gc, el, ctx)
                } else {
                    None
                };

                let current_style = if is_svg {
                    el.style_without_reflow()
                } else {
                    None
                };

                // Open tag name
                out.push('<');
                let el_prefix = el.prefix();
                let has_prefix = el_prefix.as_ref().is_some_and(|p| !p.is_empty());
                if let Some(ref prefix) = *el_prefix &&
                    !prefix.is_empty()
                {
                    out.push_str(prefix);
                    out.push(':');
                }
                out.push_str(el.local_name());

                // Default namespace declaration when changing default namespace
                let next_default_ns = if !has_prefix {
                    if el.namespace() != current_default_ns {
                        out.push_str(" xmlns=\"");
                        write_xml_escaped_attr(out, el.namespace());
                        out.push('"');
                    }
                    el.namespace()
                } else {
                    current_default_ns
                };

                if is_root_svg && add_xlink_ns {
                    out.push_str(" xmlns:xlink=\"http://www.w3.org/1999/xlink\"");
                }

                // Compute style declarations and optional synthetic root width/height in a single
                // borrow of `el.attrs()`.
                ctx.decls_buf.clear();
                let mut synthetic_width: Option<f32> = None;
                let mut synthetic_height: Option<f32> = None;
                {
                    let attrs = el.attrs().borrow();
                    if let Some(ref style) = current_style {
                        let mut attr_flags = 0u32;
                        let mut inline_flags = 0u32;
                        for attr in attrs.iter() {
                            if attr.namespace() == &ns!() {
                                let name = attr.local_name().as_ref();
                                if name == "style" {
                                    let attr_val = attr.value();
                                    inline_flags = parse_inline_style_flags(&**attr_val);
                                } else {
                                    attr_flags |= svg_attr_flag(name);
                                }
                            }
                        }
                        let (w, h) = Self::collect_computed_svg_style_decls(
                            el,
                            style,
                            is_root_svg,
                            parent_style,
                            has_text,
                            attr_flags,
                            inline_flags,
                            ctx.root_layout_content_size,
                            &mut ctx.decls_buf,
                        );
                        synthetic_width = w;
                        synthetic_height = h;
                        if is_root_svg {
                            ctx.root_synthetic_width = w;
                            ctx.root_synthetic_height = h;
                        }
                    }

                    let mut wrote_style_attr = false;
                    for attr in attrs.iter() {
                        let prefix = attr.prefix().filter(|p| !p.is_empty());
                        // Match `HtmlSerialize`: skip unprefixed `xmlns` on namespaced elements
                        // because default `xmlns="..."` is emitted from `el.namespace()`.
                        if prefix.is_none() &&
                            attr.local_name() == &local_name!("xmlns") &&
                            !el.namespace().is_empty()
                        {
                            continue;
                        }

                        let attr_ns = attr.namespace();
                        let local = attr.local_name();
                        // If null-ns `href` was rewritten for an external `<use>`, drop any
                        // superseded `xlink:href` so `usvg` resolves only the rewritten fragment.
                        if matches!(rewritten_use_href, Some((UseHrefAttrKind::Href, _))) &&
                            *attr_ns == ns!(xlink) &&
                            *local == local_name!("href")
                        {
                            continue;
                        }

                        out.push(' ');
                        if *attr_ns == ns!(xmlns) {
                            if let Some(p) = prefix {
                                out.push_str(p);
                                out.push(':');
                                out.push_str(local);
                            } else if *local == local_name!("xmlns") {
                                out.push_str("xmlns");
                            } else {
                                out.push_str("xmlns:");
                                out.push_str(local);
                            }
                        } else if *attr_ns == ns!(xlink) {
                            if let Some(p) = prefix {
                                out.push_str(p);
                            } else {
                                out.push_str("xlink");
                            }
                            out.push(':');
                            out.push_str(local);
                        } else if *attr_ns == ns!(xml) {
                            out.push_str("xml:");
                            out.push_str(local);
                        } else {
                            if let Some(p) = prefix {
                                out.push_str(p);
                                out.push(':');
                            }
                            out.push_str(local);
                        }

                        out.push_str("=\"");
                        let attr_val = attr.value();
                        let raw_val: &str = &**attr_val;
                        if let Some((kind, ref new_href)) = rewritten_use_href &&
                            *local == local_name!("href") &&
                            ((kind == UseHrefAttrKind::Href && *attr_ns == ns!()) ||
                                (kind == UseHrefAttrKind::XlinkHref && *attr_ns == ns!(xlink)))
                        {
                            write_xml_escaped_attr(out, new_href);
                        } else if is_svg && *attr_ns == ns!() && *local == local_name!("style") {
                            wrote_style_attr = true;
                            let normalized = normalize_translate3d_2d(raw_val);
                            let trimmed: &str = normalized.as_ref();
                            if ctx.decls_buf.is_empty() {
                                write_xml_escaped_attr(out, trimmed);
                            } else if trimmed.is_empty() {
                                write_xml_escaped_attr(out, &ctx.decls_buf);
                            } else {
                                write_xml_escaped_attr(out, trimmed);
                                if !trimmed.trim_end().ends_with(';') {
                                    out.push(';');
                                }
                                write_xml_escaped_attr(out, &ctx.decls_buf);
                            }
                        } else if is_svg && *attr_ns == ns!() && *local == local_name!("transform")
                        {
                            let normalized = normalize_translate3d_2d(raw_val);
                            write_xml_escaped_attr(out, normalized.as_ref());
                        } else {
                            write_xml_escaped_attr(out, raw_val);
                        }
                        out.push('"');
                    }

                    if !wrote_style_attr && !ctx.decls_buf.is_empty() {
                        out.push_str(" style=\"");
                        write_xml_escaped_attr(out, &ctx.decls_buf);
                        out.push('"');
                    }
                    if let Some(w) = synthetic_width {
                        let _ = write!(out, " width=\"{w}\"");
                    }
                    if let Some(h) = synthetic_height {
                        let _ = write!(out, " height=\"{h}\"");
                    }
                }

                let has_children = node.get_first_child_unrooted(no_gc).is_some();
                if !has_children {
                    out.push_str("/>");
                    return;
                }

                out.push('>');
                let next_parent = current_style.as_deref().or(parent_style);
                for child in node.children_unrooted(no_gc) {
                    Self::write_svg_node_xml(
                        no_gc,
                        &child,
                        false,
                        next_parent,
                        has_text,
                        next_default_ns,
                        false,
                        ctx,
                        out,
                    );
                }

                if is_root_svg {
                    let mut target_idx = 0usize;
                    while target_idx < ctx.use_targets.len() {
                        let target_node = DomRoot::from_ref(&*ctx.use_targets[target_idx]);
                        Self::write_svg_node_xml(
                            no_gc,
                            &target_node,
                            false,
                            None,
                            true,
                            next_default_ns,
                            false,
                            ctx,
                            out,
                        );
                        target_idx += 1;
                    }

                    if !ctx.external_inlines.is_empty() {
                        out.push_str("<defs>");
                        let mut emitted_defs_urls: Vec<&ServoUrl> = Vec::new();
                        for entry in &ctx.external_inlines {
                            if let Some(ref defs_xml) = entry.fragment.defs_xml &&
                                !emitted_defs_urls.contains(&&entry.key.0)
                            {
                                emitted_defs_urls.push(&entry.key.0);
                                out.push_str(defs_xml);
                            }
                        }
                        for entry in &ctx.external_inlines {
                            out.push('<');
                            out.push_str(&entry.fragment.tag_name);
                            out.push_str(" id=\"");
                            write_xml_escaped_attr(out, &entry.synthetic_id);
                            out.push('"');
                            out.push_str(&entry.fragment.attrs_without_id);
                            if entry.fragment.inner_xml.is_empty() {
                                out.push_str("/>");
                            } else {
                                out.push('>');
                                out.push_str(&entry.fragment.inner_xml);
                                out.push_str("</");
                                out.push_str(&entry.fragment.tag_name);
                                out.push('>');
                            }
                        }
                        out.push_str("</defs>");
                    }
                }

                out.push_str("</");
                if let Some(ref prefix) = *el_prefix &&
                    !prefix.is_empty()
                {
                    out.push_str(prefix);
                    out.push(':');
                }
                out.push_str(el.local_name());
                out.push('>');
            },
            NodeTypeId::CharacterData(CharacterDataTypeId::Text(_)) => {
                let cdata = node.downcast::<CharacterData>().unwrap();
                write_xml_escaped_text(out, &cdata.data());
            },
            NodeTypeId::CharacterData(CharacterDataTypeId::ProcessingInstruction) => {
                let pi = node.downcast::<ProcessingInstruction>().unwrap();
                let data = pi.upcast::<CharacterData>().data();
                out.push_str("<?");
                out.push_str(&pi.target().str());
                out.push(' ');
                out.push_str(&data);
                out.push_str("?>");
            },
            _ => {},
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn collect_computed_svg_style_decls(
        orig_el: &Element,
        style: &ComputedValues,
        is_root_svg: bool,
        parent_style: Option<&ComputedValues>,
        has_text: bool,
        attr_flags: u32,
        inline_flags: u32,
        root_layout_content_size: Option<(f32, f32)>,
        decls: &mut String,
    ) -> (Option<f32>, Option<f32>) {
        let current_color = style.slow_clone_color();
        let parent_color = parent_style.map(|p| p.slow_clone_color());
        let same_color = parent_color.as_ref() == Some(&current_color);
        let inherited = style.get_inherited_svg();
        let parent_inherited = parent_style.map(|p| p.get_inherited_svg());

        // `color`
        let has_inline_color = (inline_flags & INLINE_COLOR) != 0;
        let has_attr_color = (attr_flags & INLINE_COLOR) != 0;
        let is_symbol_without_explicit_color = orig_el.local_name() == &local_name!("symbol") &&
            !has_inline_color &&
            !has_attr_color;
        let emit_color = !is_symbol_without_explicit_color &&
            match parent_color {
                Some(_) => !same_color || has_inline_color || has_attr_color,
                None => {
                    current_color != AbsoluteColor::BLACK || has_inline_color || has_attr_color
                },
            };
        if emit_color {
            decls.push_str("color:");
            write_svg_color(decls, &current_color);
            decls.push(';');
        }

        // `fill`
        let has_inline_fill = (inline_flags & INLINE_FILL) != 0;
        let has_attr_fill = (attr_flags & INLINE_FILL) != 0;
        let skip_unchanged_fill = !has_inline_fill &&
            !has_attr_fill &&
            same_color &&
            parent_inherited.is_some_and(|p| p.fill == inherited.fill);
        if !skip_unchanged_fill {
            let fill_str = format_svg_paint(&inherited.fill, &current_color);
            let parent_fill_str = parent_inherited
                .zip(parent_color.as_ref())
                .and_then(|(p_inh, p_col)| format_svg_paint(&p_inh.fill, p_col));
            let emit_fill = match (&fill_str, &parent_fill_str) {
                (Some(f), Some(pf)) => f != pf || has_inline_fill || has_attr_fill,
                (Some(f), None) => f != "#000000" || has_inline_fill || has_attr_fill,
                _ => false,
            };
            if emit_fill && let Some(ref f) = fill_str {
                decls.push_str("fill:");
                decls.push_str(f);
                decls.push(';');
            }
        }

        // `fill-opacity`
        let has_inline_fill_opacity = (inline_flags & INLINE_FILL_OPACITY) != 0;
        let has_attr_fill_opacity = (attr_flags & INLINE_FILL_OPACITY) != 0;
        let emit_fill_opacity = match parent_inherited {
            Some(p) => {
                p.fill_opacity != inherited.fill_opacity ||
                    has_inline_fill_opacity ||
                    has_attr_fill_opacity
            },
            None => {
                inherited.fill_opacity != SVGOpacity::Opacity(1.0) ||
                    has_inline_fill_opacity ||
                    has_attr_fill_opacity
            },
        };
        if emit_fill_opacity {
            decls.push_str("fill-opacity:");
            write_svg_opacity(decls, &inherited.fill_opacity);
            decls.push(';');
        }

        // `fill-rule`
        let has_inline_fill_rule = (inline_flags & INLINE_FILL_RULE) != 0;
        let has_attr_fill_rule = (attr_flags & INLINE_FILL_RULE) != 0;
        let emit_fill_rule = match parent_inherited {
            Some(p) => {
                p.fill_rule != inherited.fill_rule || has_inline_fill_rule || has_attr_fill_rule
            },
            None => {
                inherited.fill_rule != Default::default() ||
                    has_inline_fill_rule ||
                    has_attr_fill_rule
            },
        };
        if emit_fill_rule {
            let _ = write!(decls, "fill-rule:{};", inherited.fill_rule.to_css_string());
        }

        // `clip-rule`
        let has_inline_clip_rule = (inline_flags & INLINE_CLIP_RULE) != 0;
        let has_attr_clip_rule = (attr_flags & INLINE_CLIP_RULE) != 0;
        let emit_clip_rule = match parent_inherited {
            Some(p) => {
                p.clip_rule != inherited.clip_rule || has_inline_clip_rule || has_attr_clip_rule
            },
            None => {
                inherited.clip_rule != Default::default() ||
                    has_inline_clip_rule ||
                    has_attr_clip_rule
            },
        };
        if emit_clip_rule {
            let _ = write!(decls, "clip-rule:{};", inherited.clip_rule.to_css_string());
        }

        // `stroke`
        let has_inline_stroke = (inline_flags & INLINE_STROKE) != 0;
        let has_attr_stroke = (attr_flags & INLINE_STROKE) != 0;
        let skip_unchanged_stroke = !has_inline_stroke &&
            !has_attr_stroke &&
            same_color &&
            parent_inherited.is_some_and(|p| p.stroke == inherited.stroke);
        if !skip_unchanged_stroke {
            let stroke_str = format_svg_paint(&inherited.stroke, &current_color);
            let parent_stroke_str = parent_inherited
                .zip(parent_color.as_ref())
                .and_then(|(p_inh, p_col)| format_svg_paint(&p_inh.stroke, p_col));
            let emit_stroke = match (&stroke_str, &parent_stroke_str) {
                (Some(s), Some(ps)) => s != ps || has_inline_stroke || has_attr_stroke,
                (Some(s), None) => s != "none" || has_inline_stroke || has_attr_stroke,
                _ => false,
            };
            if emit_stroke && let Some(ref s) = stroke_str {
                decls.push_str("stroke:");
                decls.push_str(s);
                decls.push(';');
            }
        }

        // `stroke-opacity`
        let has_inline_stroke_opacity = (inline_flags & INLINE_STROKE_OPACITY) != 0;
        let has_attr_stroke_opacity = (attr_flags & INLINE_STROKE_OPACITY) != 0;
        let emit_stroke_opacity = match parent_inherited {
            Some(p) => {
                p.stroke_opacity != inherited.stroke_opacity ||
                    has_inline_stroke_opacity ||
                    has_attr_stroke_opacity
            },
            None => {
                inherited.stroke_opacity != SVGOpacity::Opacity(1.0) ||
                    has_inline_stroke_opacity ||
                    has_attr_stroke_opacity
            },
        };
        if emit_stroke_opacity {
            decls.push_str("stroke-opacity:");
            write_svg_opacity(decls, &inherited.stroke_opacity);
            decls.push(';');
        }

        // `stroke-width`
        let has_inline_stroke_width = (inline_flags & INLINE_STROKE_WIDTH) != 0;
        let has_attr_stroke_width = (attr_flags & INLINE_STROKE_WIDTH) != 0;
        let emit_stroke_width = match parent_inherited {
            Some(p) => {
                p.stroke_width != inherited.stroke_width ||
                    has_inline_stroke_width ||
                    has_attr_stroke_width
            },
            None => {
                inherited.stroke_width != style::values::computed::SVGWidth::one() ||
                    has_inline_stroke_width ||
                    has_attr_stroke_width
            },
        };
        if emit_stroke_width {
            let _ = write!(
                decls,
                "stroke-width:{};",
                inherited.stroke_width.to_css_string()
            );
        }

        // `stroke-linecap`, `stroke-linejoin`, `stroke-miterlimit`
        let emit_linecap = match parent_inherited {
            Some(p) => p.stroke_linecap != inherited.stroke_linecap,
            None => inherited.stroke_linecap != style::values::computed::StrokeLinecap::Butt,
        };
        if emit_linecap {
            let _ = write!(
                decls,
                "stroke-linecap:{};",
                inherited.stroke_linecap.to_css_string()
            );
        }
        let emit_linejoin = match parent_inherited {
            Some(p) => p.stroke_linejoin != inherited.stroke_linejoin,
            None => inherited.stroke_linejoin != style::values::computed::StrokeLinejoin::Miter,
        };
        if emit_linejoin {
            let _ = write!(
                decls,
                "stroke-linejoin:{};",
                inherited.stroke_linejoin.to_css_string()
            );
        }
        let emit_miterlimit = match parent_inherited {
            Some(p) => p.stroke_miterlimit != inherited.stroke_miterlimit,
            None => (inherited.stroke_miterlimit.0 - 4.0).abs() > f32::EPSILON,
        };
        if emit_miterlimit {
            let _ = write!(decls, "stroke-miterlimit:{};", inherited.stroke_miterlimit.0);
        }

        // `stroke-dasharray`, `stroke-dashoffset`
        let emit_dasharray = match parent_inherited {
            Some(p) => p.stroke_dasharray != inherited.stroke_dasharray,
            None => {
                !matches!(&inherited.stroke_dasharray, SVGStrokeDashArray::Values(v) if v.is_empty())
            },
        };
        if emit_dasharray {
            let _ = write!(
                decls,
                "stroke-dasharray:{};",
                inherited.stroke_dasharray.to_css_string()
            );
        }
        let emit_dashoffset = match parent_inherited {
            Some(p) => p.stroke_dashoffset != inherited.stroke_dashoffset,
            None => inherited.stroke_dashoffset != style::values::computed::SVGLength::zero(),
        };
        if emit_dashoffset {
            let _ = write!(
                decls,
                "stroke-dashoffset:{};",
                inherited.stroke_dashoffset.to_css_string()
            );
        }

        // `paint-order`
        let has_inline_paint_order = (inline_flags & INLINE_PAINT_ORDER) != 0;
        let has_attr_paint_order = (attr_flags & INLINE_PAINT_ORDER) != 0;
        let emit_paint_order = match parent_inherited {
            Some(p) => {
                p.paint_order != inherited.paint_order ||
                    has_inline_paint_order ||
                    has_attr_paint_order
            },
            None => {
                inherited.paint_order != SVGPaintOrder::normal() ||
                    has_inline_paint_order ||
                    has_attr_paint_order
            },
        };
        if emit_paint_order {
            let _ = write!(
                decls,
                "paint-order:{};",
                inherited.paint_order.to_css_string()
            );
        }

        // Font & text properties (skipped entirely when the SVG subtree contains no text elements).
        if has_text {
            // Guarded by `is_root_svg` for root defaults so cross-SVG `<use>`
            // clones with `is_root_svg = false, parent_style = None` do not stamp host-body defaults.
            let font = style.get_font();
            let parent_font = parent_style.map(|p| p.get_font());

            // `font-family`
            let emit_font_family = is_root_svg ||
                (inline_flags & INLINE_FONT_FAMILY) != 0 ||
                (attr_flags & INLINE_FONT_FAMILY) != 0 ||
                parent_font.is_some_and(|pf| pf.font_family != font.font_family);
            if emit_font_family {
                let font_family_css = font.font_family.to_css_string();
                if !font_family_css.is_empty() {
                    let _ = write!(decls, "font-family:{font_family_css};");
                }
            }

            // `font-size`
            let font_size_px = font.font_size.computed_size().px();
            let parent_font_size_px = parent_font.map(|pf| pf.font_size.computed_size().px());
            let emit_font_size = is_root_svg ||
                (inline_flags & INLINE_FONT_SIZE) != 0 ||
                (attr_flags & INLINE_FONT_SIZE) != 0 ||
                parent_font_size_px.is_some_and(|ppx| (ppx - font_size_px).abs() > f32::EPSILON);
            if emit_font_size && font_size_px.is_finite() && font_size_px >= 0.0 {
                let _ = write!(decls, "font-size:{font_size_px}px;");
            }

            // `font-weight`
            let has_inline_font_weight = (inline_flags & INLINE_FONT_WEIGHT) != 0;
            let has_attr_font_weight = (attr_flags & INLINE_FONT_WEIGHT) != 0;
            let emit_font_weight = match parent_font {
                Some(pf) => {
                    pf.font_weight != font.font_weight ||
                        has_inline_font_weight ||
                        has_attr_font_weight
                },
                None => {
                    (is_root_svg && font.font_weight != FontWeight::NORMAL) ||
                        has_inline_font_weight ||
                        has_attr_font_weight
                },
            };
            if emit_font_weight {
                let _ = write!(decls, "font-weight:{};", font.font_weight.value());
            }

            // `font-style`
            let has_inline_font_style = (inline_flags & INLINE_FONT_STYLE) != 0;
            let has_attr_font_style = (attr_flags & INLINE_FONT_STYLE) != 0;
            let font_style_str = format_svg_font_style(font.font_style);
            let emit_font_style = match parent_font {
                Some(pf) => {
                    format_svg_font_style(pf.font_style) != font_style_str ||
                        has_inline_font_style ||
                        has_attr_font_style
                },
                None => {
                    (is_root_svg && font.font_style != FontStyle::NORMAL) ||
                        has_inline_font_style ||
                        has_attr_font_style
                },
            };
            if emit_font_style {
                let _ = write!(decls, "font-style:{font_style_str};");
            }

            // `font-stretch` (Stylo `font_width` mapped to usvg keywords)
            let has_inline_font_stretch = (inline_flags & INLINE_FONT_STRETCH) != 0;
            let has_attr_font_stretch = (attr_flags & INLINE_FONT_STRETCH) != 0;
            let font_stretch_str = format_svg_font_stretch(font.font_width);
            let emit_font_stretch = match parent_font {
                Some(pf) => {
                    format_svg_font_stretch(pf.font_width) != font_stretch_str ||
                        has_inline_font_stretch ||
                        has_attr_font_stretch
                },
                None => {
                    (is_root_svg && font_stretch_str != "normal") ||
                        has_inline_font_stretch ||
                        has_attr_font_stretch
                },
            };
            if emit_font_stretch {
                let _ = write!(decls, "font-stretch:{font_stretch_str};");
            }

            // `dominant-baseline`
            let has_inline_dominant_baseline = (inline_flags & INLINE_DOMINANT_BASELINE) != 0;
            let has_attr_dominant_baseline = (attr_flags & INLINE_DOMINANT_BASELINE) != 0;
            let dominant_baseline = style.get_inherited_box().dominant_baseline;
            let parent_dominant_baseline =
                parent_style.map(|p| p.get_inherited_box().dominant_baseline);
            let emit_dominant_baseline = match parent_dominant_baseline {
                Some(pb) => {
                    pb != dominant_baseline ||
                        has_inline_dominant_baseline ||
                        has_attr_dominant_baseline
                },
                None => {
                    dominant_baseline != DominantBaseline::Auto ||
                        has_inline_dominant_baseline ||
                        has_attr_dominant_baseline
                },
            };
            if emit_dominant_baseline {
                let _ = write!(
                    decls,
                    "dominant-baseline:{};",
                    format_svg_dominant_baseline(dominant_baseline)
                );
            }

            // `text-anchor`
            let has_inline_text_anchor = (inline_flags & INLINE_TEXT_ANCHOR) != 0;
            let has_attr_text_anchor = (attr_flags & INLINE_TEXT_ANCHOR) != 0;
            let emit_text_anchor = match parent_inherited {
                Some(p) => {
                    p.text_anchor != inherited.text_anchor ||
                        has_inline_text_anchor ||
                        has_attr_text_anchor
                },
                None => {
                    inherited.text_anchor != TextAnchor::Start ||
                        has_inline_text_anchor ||
                        has_attr_text_anchor
                },
            };
            if emit_text_anchor {
                let _ = write!(decls, "text-anchor:{};", inherited.text_anchor.to_css_string());
            }

            // `letter-spacing` & `word-spacing`
            let inherited_text = style.get_inherited_text();
            let parent_inherited_text = parent_style.map(|p| p.get_inherited_text());

            let has_inline_letter_spacing = (inline_flags & INLINE_LETTER_SPACING) != 0;
            let has_attr_letter_spacing = (attr_flags & INLINE_LETTER_SPACING) != 0;
            let letter_spacing_px = inherited_text
                .letter_spacing
                .0
                .resolve(font.font_size.computed_size())
                .px();
            let parent_letter_spacing_px = parent_inherited_text.zip(parent_font).map(|(pt, pf)| {
                pt.letter_spacing
                    .0
                    .resolve(pf.font_size.computed_size())
                    .px()
            });
            let emit_letter_spacing = match parent_letter_spacing_px {
                Some(p) => {
                    (p - letter_spacing_px).abs() > f32::EPSILON ||
                        has_inline_letter_spacing ||
                        has_attr_letter_spacing
                },
                None => {
                    (is_root_svg && letter_spacing_px.abs() > f32::EPSILON) ||
                        has_inline_letter_spacing ||
                        has_attr_letter_spacing
                },
            };
            if emit_letter_spacing && letter_spacing_px.is_finite() {
                let _ = write!(decls, "letter-spacing:{letter_spacing_px}px;");
            }

            let has_inline_word_spacing = (inline_flags & INLINE_WORD_SPACING) != 0;
            let has_attr_word_spacing = (attr_flags & INLINE_WORD_SPACING) != 0;
            let word_spacing_px = inherited_text
                .word_spacing
                .resolve(font.font_size.computed_size())
                .px();
            let parent_word_spacing_px = parent_inherited_text.zip(parent_font).map(|(pt, pf)| {
                pt.word_spacing.resolve(pf.font_size.computed_size()).px()
            });
            let emit_word_spacing = match parent_word_spacing_px {
                Some(p) => {
                    (p - word_spacing_px).abs() > f32::EPSILON ||
                        has_inline_word_spacing ||
                        has_attr_word_spacing
                },
                None => {
                    (is_root_svg && word_spacing_px.abs() > f32::EPSILON) ||
                        has_inline_word_spacing ||
                        has_attr_word_spacing
                },
            };
            if emit_word_spacing && word_spacing_px.is_finite() {
                let _ = write!(decls, "word-spacing:{word_spacing_px}px;");
            }
        }

        let mut synthetic_width = None;
        let mut synthetic_height = None;

        if is_root_svg {
            // If the root `<svg>` has no `viewBox` and gets its size from CSS `width`/`height`
            // (e.g. `<svg class="icon"><use href="#id"/></svg>` or `#stage { width: 100%; height: 100% }`),
            // propagate definite computed pixel dimensions — or the laid-out CSS content box when
            // CSS uses percentages/`auto` — onto the serialized root so `usvg` uses the CSS
            // viewport instead of its 100x100 default size.
            if (attr_flags & ATTR_VIEWBOX) == 0 {
                let position = style.get_position();
                if (attr_flags & ATTR_WIDTH) == 0 {
                    if let GenericSize::LengthPercentage(ref lp) = position.width &&
                        let UnpackedLengthPercentage::Length(len) = lp.0.unpack() &&
                        len.px().is_finite() &&
                        len.px() > 0.0
                    {
                        synthetic_width = Some(len.px());
                    } else if let Some((w, _)) = root_layout_content_size &&
                        w.is_finite() &&
                        w > 0.0
                    {
                        synthetic_width = Some(w);
                    }
                }
                if (attr_flags & ATTR_HEIGHT) == 0 {
                    if let GenericSize::LengthPercentage(ref lp) = position.height &&
                        let UnpackedLengthPercentage::Length(len) = lp.0.unpack() &&
                        len.px().is_finite() &&
                        len.px() > 0.0
                    {
                        synthetic_height = Some(len.px());
                    } else if let Some((_, h)) = root_layout_content_size &&
                        h.is_finite() &&
                        h > 0.0
                    {
                        synthetic_height = Some(h);
                    }
                }
            }
            // Servo's outer display list already applies CSS `opacity` on the root `<svg>`
            // fragment; avoid double-applying an inline `opacity` inside `usvg`.
            if (inline_flags & INLINE_OPACITY) != 0 || (attr_flags & INLINE_OPACITY) != 0 {
                decls.push_str("opacity:1;");
            }
        } else {
            if style.get_box().display.is_none() {
                decls.push_str("display:none;");
            } else if (inline_flags & INLINE_DISPLAY) != 0 || (attr_flags & INLINE_DISPLAY) != 0 {
                decls.push_str("display:inline;");
            }
            let opacity = style.get_effects().opacity;
            if (opacity - 1.0).abs() > f32::EPSILON ||
                (inline_flags & INLINE_OPACITY) != 0 ||
                (attr_flags & INLINE_OPACITY) != 0
            {
                let _ = write!(decls, "opacity:{opacity};");
            }
            let visibility = style.get_inherited_box().visibility;
            let parent_visibility = parent_style.map(|p| p.get_inherited_box().visibility);
            if parent_visibility.map_or(visibility != Visibility::Visible, |pv| pv != visibility) {
                let _ = write!(decls, "visibility:{};", visibility.to_css_string());
            }
            if orig_el.local_name() == &local_name!("stop") {
                let svg = style.get_svg();
                decls.push_str("stop-color:");
                write_svg_color(decls, &svg.stop_color.resolve_to_absolute(&current_color));
                let _ = write!(decls, ";stop-opacity:{};", svg.stop_opacity);
            }
        }

        (synthetic_width, synthetic_height)
    }

    fn evict_cached_image_entries(&self) {
        let owner_window = self.owner_window();
        owner_window.clear_pending_images_for_node(self.upcast());
        owner_window
            .image_cache()
            .evict_rasterized_image(&self.uuid.get());
        if let Some(Ok(url)) = &*self.cached_serialized_data_url.borrow() {
            owner_window.layout_mut().remove_cached_image(url);
            owner_window.image_cache().evict_completed_image(
                url,
                owner_window.origin().immutable(),
                &None,
            );
        }
    }

    fn invalidate_cached_serialized_subtree_and_rasterization_result(&self, no_gc: &NoGC) {
        self.dirty_for_serialization.set(false);
        self.needs_metadata_refresh.set(false);
        self.last_root_synthetic_width.set(None);
        self.last_root_synthetic_height.set(None);
        if self.cached_serialized_data_url.borrow().is_some() {
            self.evict_cached_image_entries();
            *self.cached_serialized_data_url.borrow_mut() = None;
            *self.last_serialized_xml.borrow_mut() = None;
            self.uuid.set(Uuid::new_v4());
        }
        self.upcast::<Node>().dirty(no_gc, NodeDamage::Other);
    }

    /// <https://www.w3.org/TR/SVG11/coords.html#ViewBoxAttribute>
    pub fn ratio_from_view_box(&self, view_box: Option<&DOMString>) -> Option<f32> {
        let view_box = view_box?;

        let view_box_str = view_box.str();
        let mut iter = view_box_str
            .split(|c| char_is_whitespace(c) || c == ',')
            .filter(|part| !part.is_empty());
        let _min_x = iter.next().and_then(|string| parse_double(string).ok())?;
        let _min_y = iter.next().and_then(|string| parse_double(string).ok())?;

        let width = iter.next().and_then(|string| parse_double(string).ok())?;
        if width == 0f64 {
            return None;
        }
        let height = iter.next().and_then(|string| parse_double(string).ok())?;
        if height == 0f64 {
            return None;
        }
        if width < 0f64 || height < 0f64 {
            Console::error_to_console(
                &self.global(),
                "ViewBox does not have valid dimension".into(),
            );
            return None;
        }

        if iter.next().is_none() {
            Some(width as f32 / height as f32)
        } else {
            None
        }
    }
}

impl SVGSVGElementMethods<crate::DomTypeHolder> for SVGSVGElement {
    /// <https://svgwg.org/svg2-draft/struct.html#__svg__SVGSVGElement__createSVGMatrix>
    fn CreateSVGMatrix(&self) -> DomRoot<DOMMatrix> {
        #[expect(unsafe_code)]
        let mut cx = unsafe {
            JSContext::get_from_thread()
                .expect("SVGSVGElement::CreateSVGMatrix called without active JSContext")
        };
        DOMMatrix::new(&mut cx, &self.global(), true, Transform3D::identity())
    }

    /// <https://svgwg.org/svg2-draft/struct.html#__svg__SVGSVGElement__createSVGTransform>
    fn CreateSVGTransform(&self) -> DomRoot<SVGTransform> {
        #[expect(unsafe_code)]
        let mut cx = unsafe {
            JSContext::get_from_thread()
                .expect("SVGSVGElement::CreateSVGTransform called without active JSContext")
        };
        SVGTransform::new(&mut cx, &self.global())
    }

    /// <https://svgwg.org/svg2-draft/struct.html#__svg__SVGSVGElement__createSVGTransformFromMatrix>
    fn CreateSVGTransformFromMatrix(
        &self,
        matrix: &DOMMatrix2DInit,
    ) -> Fallible<DomRoot<SVGTransform>> {
        let m = dommatrix2dinit_to_matrix(matrix)?;
        #[expect(unsafe_code)]
        let mut cx = unsafe {
            JSContext::get_from_thread().expect(
                "SVGSVGElement::CreateSVGTransformFromMatrix called without active JSContext",
            )
        };
        Ok(SVGTransform::new_from_transform_2d(
            &mut cx,
            &self.global(),
            m,
        ))
    }
}

impl<'dom> LayoutDom<'dom, SVGSVGElement> {
    pub(crate) fn data(self) -> SVGElementData<'dom> {
        let svg = self.unsafe_get();
        let svg_id = svg.uuid.get();
        let element = self.upcast::<Element>();
        let width = element.get_attr_for_layout(&ns!(), &local_name!("width"));
        let height = element.get_attr_for_layout(&ns!(), &local_name!("height"));
        let view_box_ratio = svg.viewbox_ratio.get();
        let mut source = svg.cached_serialized_data_url.borrow().clone();
        if svg.dirty_for_serialization.get() {
            source = match source {
                Some(Ok(mut url)) if url.scheme() == "about" => {
                    url.set_fragment(Some("dirty"));
                    Some(Ok(url))
                },
                _ => None,
            };
        }
        SVGElementData {
            source,
            width,
            height,
            view_box_ratio,
            svg_id,
        }
    }
}

impl VirtualMethods for SVGSVGElement {
    fn super_type(&self) -> Option<&dyn VirtualMethods> {
        Some(self.upcast::<SVGGraphicsElement>() as &dyn VirtualMethods)
    }

    fn attribute_mutated(
        &self,
        cx: &mut js::context::JSContext,
        attr: AttrRef<'_>,
        mutation: AttributeMutation,
    ) {
        self.super_type()
            .unwrap()
            .attribute_mutated(cx, attr, mutation);

        let unchanged = matches!(
            mutation,
            AttributeMutation::Set(Some(old_value)) if &**old_value == &**attr.value()
        );
        if unchanged {
            return;
        }

        if attr.namespace() == &ns!() &&
            matches!(
                attr.local_name().as_ref(),
                "width" | "height" | "viewBox" | "preserveAspectRatio"
            )
        {
            self.needs_metadata_refresh.set(true);
        }

        if attr.namespace() == &ns!() && attr.local_name() == &local_name!("viewBox") {
            let ratio = match mutation {
                AttributeMutation::Set(_) => {
                    let value = DOMString::from(&**attr.value());
                    self.ratio_from_view_box(Some(&value))
                },
                AttributeMutation::Removed => None,
            };
            self.viewbox_ratio.set(ratio);
        }

        self.mark_subtree_dirty(cx.no_gc());
    }

    fn attribute_affects_presentational_hints(&self, attr: AttrRef<'_>) -> bool {
        match attr.local_name() {
            &local_name!("width") | &local_name!("height") => true,
            _ => self
                .super_type()
                .unwrap()
                .attribute_affects_presentational_hints(attr),
        }
    }

    fn parse_plain_attribute(&self, name: &LocalName, value: DOMString) -> AttrValue {
        match *name {
            local_name!("width") | local_name!("height") => {
                let value = &value.str();
                let parser = &mut Parser::new(value);
                let doc = self.owner_document();
                let url = doc.url().into_url().into();
                let context = ParserContext::new(
                    Origin::Author,
                    &url,
                    None,
                    ParsingMode::ALLOW_UNITLESS_LENGTH,
                    doc.quirks_mode(),
                    /* namespaces = */ Default::default(),
                    None,
                    None,
                    /* attr_taint = */ Default::default(),
                );
                let val = LengthPercentage::parse_quirky(
                    &context,
                    parser,
                    style::values::specified::AllowQuirks::Always,
                );
                AttrValue::LengthPercentage(value.to_string(), val.ok())
            },

            local_name!("viewBox") => {
                let viewbox_ratio = self.ratio_from_view_box(Some(&value));
                self.viewbox_ratio.set(viewbox_ratio);
                self.super_type()
                    .unwrap()
                    .parse_plain_attribute(name, value)
            },
            _ => self
                .super_type()
                .unwrap()
                .parse_plain_attribute(name, value),
        }
    }

    fn children_changed(&self, cx: &mut JSContext, mutation: &ChildrenMutation) {
        if let Some(super_type) = self.super_type() {
            super_type.children_changed(cx, mutation);
        }

        self.mark_subtree_dirty(cx.no_gc());
    }

    fn unbind_from_tree(&self, cx: &mut js::context::JSContext, context: &UnbindContext<'_>) {
        if let Some(s) = self.super_type() {
            s.unbind_from_tree(cx, context);
        }

        self.invalidate_cached_serialized_subtree_and_rasterization_result(cx.no_gc());
    }

    fn cloning_steps(
        &self,
        cx: &mut JSContext,
        copy: &Node,
        maybe_doc: Option<&Document>,
        clone_children: CloneChildrenFlag,
    ) {
        if let Some(s) = self.super_type() {
            s.cloning_steps(cx, copy, maybe_doc, clone_children);
        }
        if let Some(copy_svg) = copy.downcast::<SVGSVGElement>() {
            copy_svg.viewbox_ratio.set(self.viewbox_ratio.get());
        }
    }
}
