/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::io::Read as _;
use std::rc::Rc;
use std::sync::{Arc, LazyLock, OnceLock};

use atomic_refcell::AtomicRefCell;
use base64::Engine as _;
use bytes::Bytes;
use cssparser::Parser;
use dom_struct::dom_struct;
use euclid::default::{Size2D, Transform3D};
use flate2::read::GzDecoder;
use html5ever::{LocalName, Namespace, Prefix, local_name, ns};
use js::context::{JSContext, NoGC};
use js::rust::HandleObject;
use layout_api::{BoxAreaType, SVGElementData};
use net_traits::request::{Destination, InternalRequest, RequestBuilder, RequestId, RequestMode};
use net_traits::svg_scene::{
    InlineSvgClip, InlineSvgDrawItem, InlineSvgFill, InlineSvgGradientStop, InlineSvgScene,
    InlineSvgShape, compute_linear_gradient_affine, hash_shape_bytes, transform_rect_bbox,
    union_rect,
};
use net_traits::{FetchMetadata, NetworkError, ResourceFetchTiming};
use resvg::tiny_skia::{
    FillRule as TinyFillRule, Path as TinyPath, PathBuilder as TinyPathBuilder,
    PathSegment as TinyPathSegment, Rect as TinyRect, SpreadMode, Transform as TinyTransform,
};
use resvg::usvg::roxmltree;
use rustc_hash::{FxHashMap, FxHashSet};
use script_bindings::cell::DomRefCell;
use servo_base::Epoch;
use servo_base::generic_channel::{self, GenericSender};
use servo_canvas_traits::canvas::{
    CanvasCommand, CanvasId, CanvasMsg, GpuSvgDrawItem, GpuSvgScene, GpuSvgShape,
};
use servo_constellation_traits::ScriptToConstellationMessage;
use servo_url::{ImmutableOrigin, ServoUrl};
use style::Atom;
use style::attr::{AttrValue, parse_double};
use style::color::{AbsoluteColor, ColorSpace};
use style::computed_values::mix_blend_mode::T as ComputedMixBlendMode;
use style::parser::ParserContext;
use style::properties::ComputedValues;
use style::properties::longhands::visibility::computed_value::T as Visibility;
use style::str::char_is_whitespace;
use style::stylesheets::Origin;
use style::values::computed::basic_shape::ClipPath as ComputedClipPath;
use style::values::computed::length_percentage::Unpacked as UnpackedLengthPercentage;
use style::values::computed::{
    DominantBaseline, FontStyle, FontWeight, FontWidth, SVGPaint as ComputedSVGPaint,
    SVGPaintOrder, TextAnchor,
};
use style::values::generics::basic_shape::FillRule as StyleFillRule;
use style::values::generics::length::GenericSize;
use style::values::generics::svg::{
    SVGOpacity, SVGPaintFallback, SVGPaintKind, SVGStrokeDashArray,
};
use style::values::specified::LengthPercentage;
use style_traits::{ParsingMode, ToCss};
use uuid::Uuid;
use webrender_api::ImageKey;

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

/// Outcome of flushing a dirty inline `<svg>` element during rendering.
pub(crate) enum SvgFlushOutcome {
    /// Updated asynchronously in place via `ImageCache` (or unchanged): no layout reflow
    /// needed and no outer WebRender `generate_frame` from `ScriptThread`.
    UpdatedAsync,
    /// Cached URL or root sizing metadata changed: layout must be dirtied to re-resolve.
    NeedsLayoutReflow,
    /// Rendered on a GPU `CanvasPaintThread` target for the current rendering epoch:
    /// caller must register `ImageKey` with `delay_new_frame_for_canvas` and emit a frame.
    GpuRendered(ImageKey),
}

enum SvgGpuState {
    Unprobed,
    Unavailable,
    Active {
        sender: GenericSender<CanvasMsg>,
        canvas_id: CanvasId,
        uploaded_shapes: FxHashSet<(u64, u8)>,
    },
}

impl Drop for SvgGpuState {
    fn drop(&mut self) {
        if let SvgGpuState::Active {
            sender, canvas_id, ..
        } = self
        {
            let _ = sender.send((*canvas_id, CanvasCommand::Destroy));
        }
    }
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
    /// Optional GPU `CanvasPaintThread` instanced SVG swap-chain handle (zero-copy `ExternalImage`).
    #[no_trace]
    #[ignore_malloc_size_of = "GPU SVG IPC handle"]
    gpu_svg_state: RefCell<SvgGpuState>,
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
            gpu_svg_state: RefCell::new(SvgGpuState::Unprobed),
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

    fn can_use_in_place_dirty_flush(&self) -> bool {
        self.upcast::<Node>().is_connected() &&
            !self.needs_metadata_refresh.get() &&
            self.cached_serialized_data_url
                .borrow()
                .as_ref()
                .is_some_and(|res| res.as_ref().is_ok_and(|url| url.scheme() == "about"))
    }

    /// Mark this `<svg>` dirty for re-serialization on the next rendering pass without evicting
    /// its currently displayed rasterized image. O(1) when already marked dirty.
    pub(crate) fn mark_subtree_dirty(&self, no_gc: &NoGC) {
        if self.dirty_for_serialization.get() && !self.needs_metadata_refresh.get() {
            return;
        }
        self.dirty_for_serialization.set(true);
        if self.can_use_in_place_dirty_flush() {
            self.upcast::<Node>()
                .owner_doc_unrooted(no_gc)
                .window()
                .queue_dirty_inline_svg(self);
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

    /// Serialize or fast-extract the live SVG subtree and submit it to the GPU SVG renderer
    /// (Phase 3A), the parallel CPU scene rasterizer (Phase 3B), or the full XML + `resvg`
    /// fallback path.
    pub(crate) fn serialize_and_cache_subtree(
        &self,
        cx: &mut js::context::JSContext,
        rendering_epoch: Option<Epoch>,
    ) -> SvgFlushOutcome {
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

        // Direct DOM -> `InlineSvgScene` fast path for already-established animated inline
        // `<svg>` elements: bypasses XML string formatting, `roxmltree`, and `usvg::Tree`
        // completely and feeds either the hardware GPU instanced renderer (Phase 3A) or the
        // fast parallel CPU rasterizer (Phase 3B). Falls through cleanly to the full XML +
        // `resvg` path on any unsupported SVG feature or root size change.
        let has_cached_about_url = self
            .cached_serialized_data_url
            .borrow()
            .as_ref()
            .is_some_and(|res| res.as_ref().is_ok_and(|url| url.scheme() == "about"));
        if !self.needs_metadata_refresh.get() &&
            has_cached_about_url &&
            let Some((scene, synth_w, synth_h)) =
                self.try_extract_fast_scene(no_gc, root_layout_content_size)
        {
            let synthetic_size_changed = synth_w != self.last_root_synthetic_width.get() ||
                synth_h != self.last_root_synthetic_height.get();
            if !synthetic_size_changed {
                if let Some(image_key) =
                    self.try_render_scene_gpu(&owner_window, &scene, rendering_epoch)
                {
                    *self.last_serialized_xml.borrow_mut() = None;
                    return SvgFlushOutcome::GpuRendered(image_key);
                }
                if owner_window
                    .image_cache()
                    .update_inline_svg_scene_in_place(self.uuid.get(), scene)
                {
                    // Invalidate cached XML snapshot so any subsequent fallback to the XML
                    // path does not mistakenly treat the old pre-fast-path XML as unchanged.
                    *self.last_serialized_xml.borrow_mut() = None;
                    return SvgFlushOutcome::UpdatedAsync;
                }
            }
        }

        // Falling back to XML serialization / metadata refresh: release any GPU SVG swap chain
        // so `ImageCache` cleanly owns the persistent `WebRenderImageKey` with `ImageData::Raw`.
        self.release_gpu_svg_target();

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
            return SvgFlushOutcome::UpdatedAsync;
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
            return SvgFlushOutcome::UpdatedAsync;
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
            return SvgFlushOutcome::NeedsLayoutReflow;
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
                SvgFlushOutcome::NeedsLayoutReflow
            },
            Err(error) => {
                error!("Unable to parse serialized SVG data url: {error}");
                self.needs_metadata_refresh.set(false);
                self.last_root_synthetic_width.set(None);
                self.last_root_synthetic_height.set(None);
                *self.cached_serialized_data_url.borrow_mut() = Some(Err(()));
                *self.last_serialized_xml.borrow_mut() = None;
                SvgFlushOutcome::UpdatedAsync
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
        self.release_gpu_svg_target();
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

// ============================================================================
// Direct DOM -> InlineSvgScene fast-path extractor (bypasses XML/roxmltree/usvg)
// ============================================================================

const MAX_FAST_PATH_CACHE_ENTRIES: usize = 512;

static UNIT_RECT_SHAPE: LazyLock<Arc<InlineSvgShape>> = LazyLock::new(|| {
    let rect = TinyRect::from_xywh(0.0, 0.0, 1.0, 1.0).expect("valid unit rect");
    let path = TinyPathBuilder::from_rect(rect);
    let bounds = path.bounds();
    Arc::new(InlineSvgShape {
        id: hash_shape_bytes(b'R', b"unit_rect"),
        path,
        bounds,
    })
});

static UNIT_CIRCLE_SHAPE: LazyLock<Arc<InlineSvgShape>> = LazyLock::new(|| {
    let path = TinyPathBuilder::from_circle(0.0, 0.0, 1.0).expect("valid unit circle");
    let bounds = path.bounds();
    Arc::new(InlineSvgShape {
        id: hash_shape_bytes(b'C', b"unit_circle"),
        path,
        bounds,
    })
});

thread_local! {
    static SVG_FAST_PATH_CACHE: RefCell<FxHashMap<String, Option<Arc<InlineSvgShape>>>> =
        RefCell::new(FxHashMap::default());
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum SvgUnits {
    UserSpaceOnUse,
    ObjectBoundingBox,
}

#[derive(Clone)]
enum ParsedGradientKind {
    Linear {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
    },
    Radial {
        cx: f32,
        cy: f32,
        r: f32,
        fx: f32,
        fy: f32,
        fr: f32,
    },
}

#[derive(Clone)]
struct ParsedGradientDef {
    kind: ParsedGradientKind,
    units: SvgUnits,
    transform: TinyTransform,
    spread_method: SpreadMode,
    stops_start: u32,
    stops_len: u32,
}

#[derive(Clone)]
struct ParsedClipPathDef {
    units: SvgUnits,
    transform: TinyTransform,
    child_shape: Arc<InlineSvgShape>,
    child_transform: TinyTransform,
    clip_rule: TinyFillRule,
}

struct SvgNumberScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SvgNumberScanner<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn skip_ws_comma(&mut self) {
        self.skip_ws();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b',' {
            self.pos += 1;
            self.skip_ws();
        }
    }

    fn is_at_end(&mut self) -> bool {
        self.skip_ws();
        self.pos >= self.bytes.len()
    }

    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn has_next_number(&mut self) -> bool {
        self.skip_ws_comma();
        matches!(
            self.peek_byte(),
            Some(b'0'..=b'9' | b'+' | b'-' | b'.')
        )
    }

    fn next_f32(&mut self) -> Option<f32> {
        self.skip_ws_comma();
        let start = self.pos;
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
            self.pos += 1;
        }
        let mut saw_digit = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            saw_digit = true;
            self.pos += 1;
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                saw_digit = true;
                self.pos += 1;
            }
        }
        if !saw_digit {
            self.pos = start;
            return None;
        }
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
            let exp_start = self.pos;
            self.pos += 1;
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let mut saw_exp_digit = false;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                saw_exp_digit = true;
                self.pos += 1;
            }
            if !saw_exp_digit {
                self.pos = exp_start;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        let val = slice.parse::<f64>().ok()?;
        val.is_finite().then_some(val as f32)
    }
}

fn parse_svg_path_d(d: &str) -> Option<TinyPath> {
    let mut sc = SvgNumberScanner::new(d);
    let mut pb = TinyPathBuilder::new();

    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let mut last_cubic_ctrl: Option<(f32, f32)> = None;
    let mut last_quad_ctrl: Option<(f32, f32)> = None;
    let mut cmd = 0u8;

    loop {
        sc.skip_ws_comma();
        let Some(b) = sc.peek_byte() else {
            break;
        };
        if b.is_ascii_alphabetic() {
            cmd = b;
            sc.pos += 1;
        } else if cmd == 0 {
            return None;
        }

        match cmd {
            b'M' | b'm' => {
                let is_rel = cmd == b'm';
                let x = sc.next_f32()?;
                let y = sc.next_f32()?;
                let (nx, ny) = if is_rel { (cx + x, cy + y) } else { (x, y) };
                pb.move_to(nx, ny);
                cx = nx;
                cy = ny;
                sx = nx;
                sy = ny;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                // Subsequent coordinate pairs after M/m are implicit L/l.
                cmd = if is_rel { b'l' } else { b'L' };
            },
            b'L' | b'l' => {
                let is_rel = cmd == b'l';
                let x = sc.next_f32()?;
                let y = sc.next_f32()?;
                let (nx, ny) = if is_rel { (cx + x, cy + y) } else { (x, y) };
                pb.line_to(nx, ny);
                cx = nx;
                cy = ny;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            },
            b'H' | b'h' => {
                let is_rel = cmd == b'h';
                let x = sc.next_f32()?;
                let nx = if is_rel { cx + x } else { x };
                pb.line_to(nx, cy);
                cx = nx;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            },
            b'V' | b'v' => {
                let is_rel = cmd == b'v';
                let y = sc.next_f32()?;
                let ny = if is_rel { cy + y } else { y };
                pb.line_to(cx, ny);
                cy = ny;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            },
            b'C' | b'c' => {
                let is_rel = cmd == b'c';
                let x1 = sc.next_f32()?;
                let y1 = sc.next_f32()?;
                let x2 = sc.next_f32()?;
                let y2 = sc.next_f32()?;
                let x = sc.next_f32()?;
                let y = sc.next_f32()?;
                let (ax1, ay1, ax2, ay2, ax, ay) = if is_rel {
                    (cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y)
                } else {
                    (x1, y1, x2, y2, x, y)
                };
                pb.cubic_to(ax1, ay1, ax2, ay2, ax, ay);
                last_cubic_ctrl = Some((ax2, ay2));
                last_quad_ctrl = None;
                cx = ax;
                cy = ay;
            },
            b'S' | b's' => {
                let is_rel = cmd == b's';
                let (ax1, ay1) = match last_cubic_ctrl {
                    Some((px, py)) => (2.0 * cx - px, 2.0 * cy - py),
                    None => (cx, cy),
                };
                let x2 = sc.next_f32()?;
                let y2 = sc.next_f32()?;
                let x = sc.next_f32()?;
                let y = sc.next_f32()?;
                let (ax2, ay2, ax, ay) = if is_rel {
                    (cx + x2, cy + y2, cx + x, cy + y)
                } else {
                    (x2, y2, x, y)
                };
                pb.cubic_to(ax1, ay1, ax2, ay2, ax, ay);
                last_cubic_ctrl = Some((ax2, ay2));
                last_quad_ctrl = None;
                cx = ax;
                cy = ay;
            },
            b'Q' | b'q' => {
                let is_rel = cmd == b'q';
                let x1 = sc.next_f32()?;
                let y1 = sc.next_f32()?;
                let x = sc.next_f32()?;
                let y = sc.next_f32()?;
                let (ax1, ay1, ax, ay) = if is_rel {
                    (cx + x1, cy + y1, cx + x, cy + y)
                } else {
                    (x1, y1, x, y)
                };
                pb.quad_to(ax1, ay1, ax, ay);
                last_quad_ctrl = Some((ax1, ay1));
                last_cubic_ctrl = None;
                cx = ax;
                cy = ay;
            },
            b'T' | b't' => {
                let is_rel = cmd == b't';
                let (ax1, ay1) = match last_quad_ctrl {
                    Some((px, py)) => (2.0 * cx - px, 2.0 * cy - py),
                    None => (cx, cy),
                };
                let x = sc.next_f32()?;
                let y = sc.next_f32()?;
                let (ax, ay) = if is_rel { (cx + x, cy + y) } else { (x, y) };
                pb.quad_to(ax1, ay1, ax, ay);
                last_quad_ctrl = Some((ax1, ay1));
                last_cubic_ctrl = None;
                cx = ax;
                cy = ay;
            },
            b'Z' | b'z' => {
                pb.close();
                cx = sx;
                cy = sy;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                cmd = 0;
            },
            // Elliptical arcs (`A`/`a`) and unknown commands fall back to `usvg`.
            _ => return None,
        }
    }

    pb.finish()
}

fn cached_path_shape(d: &str) -> Option<Arc<InlineSvgShape>> {
    SVG_FAST_PATH_CACHE.with(|cache| {
        let mut map = cache.borrow_mut();
        if let Some(entry) = map.get(d) {
            return entry.clone();
        }
        let parsed = parse_svg_path_d(d).and_then(|path| {
            let bounds = path.bounds();
            if !bounds.left().is_finite() ||
                !bounds.top().is_finite() ||
                !bounds.right().is_finite() ||
                !bounds.bottom().is_finite()
            {
                return None;
            }
            Some(Arc::new(InlineSvgShape {
                id: hash_shape_bytes(b'P', d.as_bytes()),
                path,
                bounds,
            }))
        });
        if map.len() >= MAX_FAST_PATH_CACHE_ENTRIES {
            map.clear();
        }
        map.insert(d.to_owned(), parsed.clone());
        parsed
    })
}

fn parse_svg_points_shape(points_str: &str, closed: bool) -> Option<Arc<InlineSvgShape>> {
    let mut sc = SvgNumberScanner::new(points_str);
    let mut pb = TinyPathBuilder::new();
    let mut count = 0usize;
    while sc.has_next_number() {
        let x = sc.next_f32()?;
        let y = sc.next_f32()?;
        if count == 0 {
            pb.move_to(x, y);
        } else {
            pb.line_to(x, y);
        }
        count += 1;
    }
    if !sc.is_at_end() || count < 2 {
        return None;
    }
    if closed {
        pb.close();
    }
    let path = pb.finish()?;
    let bounds = path.bounds();
    Some(Arc::new(InlineSvgShape {
        id: hash_shape_bytes(if closed { b'G' } else { b'L' }, points_str.as_bytes()),
        path,
        bounds,
    }))
}

fn parse_svg_transform_attr(raw: &str) -> Option<TinyTransform> {
    let mut acc = TinyTransform::identity();
    let bytes = raw.as_bytes();
    let mut pos = 0usize;

    while pos < bytes.len() {
        while pos < bytes.len() && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b',') {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let name_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_alphabetic() {
            pos += 1;
        }
        let fn_name = std::str::from_utf8(&bytes[name_start..pos]).ok()?;
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() || bytes[pos] != b'(' {
            return None;
        }
        pos += 1;
        let args_start = pos;
        while pos < bytes.len() && bytes[pos] != b')' {
            pos += 1;
        }
        if pos >= bytes.len() {
            return None;
        }
        let args_str = std::str::from_utf8(&bytes[args_start..pos]).ok()?;
        pos += 1;

        let mut sc = SvgNumberScanner::new(args_str);
        let mut args = [0.0f32; 6];
        let mut argc = 0usize;
        while sc.has_next_number() {
            if argc >= 6 {
                return None;
            }
            args[argc] = sc.next_f32()?;
            argc += 1;
        }
        if !sc.is_at_end() {
            return None;
        }

        let ts = match fn_name {
            "matrix" if argc == 6 => {
                TinyTransform::from_row(args[0], args[1], args[2], args[3], args[4], args[5])
            },
            "translate" if argc == 1 => TinyTransform::from_translate(args[0], 0.0),
            "translate" if argc == 2 => TinyTransform::from_translate(args[0], args[1]),
            "scale" if argc == 1 => TinyTransform::from_scale(args[0], args[0]),
            "scale" if argc == 2 => TinyTransform::from_scale(args[0], args[1]),
            "rotate" if argc == 1 => TinyTransform::from_rotate(args[0]),
            "rotate" if argc == 3 => TinyTransform::from_rotate_at(args[0], args[1], args[2]),
            "skewX" if argc == 1 => {
                let tan = (args[0] as f64).to_radians().tan() as f32;
                if !tan.is_finite() {
                    return None;
                }
                TinyTransform::from_skew(tan, 0.0)
            },
            "skewY" if argc == 1 => {
                let tan = (args[0] as f64).to_radians().tan() as f32;
                if !tan.is_finite() {
                    return None;
                }
                TinyTransform::from_skew(0.0, tan)
            },
            _ => return None,
        };
        acc = acc.pre_concat(ts);
    }

    acc.is_finite().then_some(acc)
}

fn parse_svg_length_px_or_pct(raw: &str, ref_len: f32) -> Option<f32> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(num) = s.strip_suffix('%') {
        let v = num.trim_end().parse::<f64>().ok()?;
        let out = (v / 100.0) as f32 * ref_len;
        return out.is_finite().then_some(out);
    }
    let num = if s.len() >= 2 && s[s.len() - 2..].eq_ignore_ascii_case("px") {
        s[..s.len() - 2].trim_end()
    } else {
        s
    };
    let v = num.parse::<f64>().ok()?;
    let out = v as f32;
    out.is_finite().then_some(out)
}

fn parse_svg_abs_length_px(raw: &str) -> Option<f32> {
    let s = raw.trim();
    if s.is_empty() || s.ends_with('%') {
        return None;
    }
    parse_svg_length_px_or_pct(s, 1.0)
}

fn parse_svg_stop_offset(raw: &str) -> Option<f32> {
    let s = raw.trim();
    if let Some(num) = s.strip_suffix('%') {
        let v = num.trim_end().parse::<f64>().ok()?;
        return v.is_finite().then_some((v as f32 / 100.0).clamp(0.0, 1.0));
    }
    let v = s.parse::<f64>().ok()?;
    v.is_finite().then_some((v as f32).clamp(0.0, 1.0))
}

fn parse_url_fragment(raw: &str) -> Option<&str> {
    let s = raw.trim();
    let inner = s
        .strip_prefix("url(")
        .and_then(|rest| rest.strip_suffix(')'))?
        .trim();
    let unquoted = inner
        .strip_prefix('"')
        .and_then(|r| r.strip_suffix('"'))
        .or_else(|| inner.strip_prefix('\'').and_then(|r| r.strip_suffix('\'')))
        .unwrap_or(inner)
        .trim();
    let frag = unquoted.strip_prefix('#')?;
    (!frag.is_empty()).then_some(frag)
}

fn parse_viewbox_and_aspect(
    viewbox_raw: &str,
    aspect_raw: Option<&str>,
    vp_w: f32,
    vp_h: f32,
) -> Option<([f32; 4], TinyTransform)> {
    let mut sc = SvgNumberScanner::new(viewbox_raw);
    let vb_x = sc.next_f32()?;
    let vb_y = sc.next_f32()?;
    let vb_w = sc.next_f32()?;
    let vb_h = sc.next_f32()?;
    if !sc.is_at_end() || vb_w <= 0.0 || vb_h <= 0.0 {
        return None;
    }

    let sx = vp_w / vb_w;
    let sy = vp_h / vb_h;
    if !sx.is_finite() || !sy.is_finite() {
        return None;
    }

    let mut tokens = aspect_raw.unwrap_or("xMidYMid meet").split_whitespace();
    let mut align = tokens.next().unwrap_or("xMidYMid");
    if align == "defer" {
        align = tokens.next().unwrap_or("xMidYMid");
    }
    let meet_or_slice = tokens.next().unwrap_or("meet");
    if tokens.next().is_some() {
        return None;
    }

    if align == "none" {
        let ts = TinyTransform::from_scale(sx, sy).pre_translate(-vb_x, -vb_y);
        return Some(([vb_x, vb_y, vb_w, vb_h], ts));
    }

    let scale = match meet_or_slice {
        "meet" => sx.min(sy),
        "slice" => sx.max(sy),
        _ => return None,
    };

    let (ax, ay) = match align {
        "xMinYMin" => (0.0, 0.0),
        "xMidYMin" => (0.5, 0.0),
        "xMaxYMin" => (1.0, 0.0),
        "xMinYMid" => (0.0, 0.5),
        "xMidYMid" => (0.5, 0.5),
        "xMaxYMid" => (1.0, 0.5),
        "xMinYMax" => (0.0, 1.0),
        "xMidYMax" => (0.5, 1.0),
        "xMaxYMax" => (1.0, 1.0),
        _ => return None,
    };

    let tx = (vp_w - vb_w * scale) * ax;
    let ty = (vp_h - vb_h * scale) * ay;
    let ts = TinyTransform::from_translate(tx, ty)
        .pre_scale(scale, scale)
        .pre_translate(-vb_x, -vb_y);
    Some(([vb_x, vb_y, vb_w, vb_h], ts))
}

#[inline]
fn abs_color_to_rgba_f32(color: &AbsoluteColor, opacity_mul: f32) -> [f32; 4] {
    let srgb = color.to_color_space(ColorSpace::Srgb);
    [
        srgb.components.0.clamp(0.0, 1.0),
        srgb.components.1.clamp(0.0, 1.0),
        srgb.components.2.clamp(0.0, 1.0),
        (srgb.alpha.clamp(0.0, 1.0) * opacity_mul.clamp(0.0, 1.0)).clamp(0.0, 1.0),
    ]
}

#[inline]
fn style_fill_rule_to_tiny(rule: StyleFillRule) -> TinyFillRule {
    match rule {
        StyleFillRule::Nonzero => TinyFillRule::Winding,
        StyleFillRule::Evenodd => TinyFillRule::EvenOdd,
    }
}

fn build_rounded_rect_shape(x: f32, y: f32, w: f32, h: f32, rx: f32, ry: f32) -> Option<Arc<InlineSvgShape>> {
    let rx = rx.min(w * 0.5);
    let ry = ry.min(h * 0.5);
    const KAPPA: f32 = 0.552_284_8;
    let kx = rx * KAPPA;
    let ky = ry * KAPPA;
    let x0 = x;
    let y0 = y;
    let x1 = x + w;
    let y1 = y + h;

    let mut pb = TinyPathBuilder::new();
    pb.move_to(x0 + rx, y0);
    pb.line_to(x1 - rx, y0);
    pb.cubic_to(x1 - rx + kx, y0, x1, y0 + ry - ky, x1, y0 + ry);
    pb.line_to(x1, y1 - ry);
    pb.cubic_to(x1, y1 - ry + ky, x1 - rx + kx, y1, x1 - rx, y1);
    pb.line_to(x0 + rx, y1);
    pb.cubic_to(x0 + rx - kx, y1, x0, y1 - ry + ky, x0, y1 - ry);
    pb.line_to(x0, y0 + ry);
    pb.cubic_to(x0, y0 + ry - ky, x0 + rx - kx, y0, x0 + rx, y0);
    pb.close();

    let path = pb.finish()?;
    let bounds = path.bounds();
    let mut key_bytes = [0u8; 24];
    key_bytes[0..4].copy_from_slice(&x.to_bits().to_le_bytes());
    key_bytes[4..8].copy_from_slice(&y.to_bits().to_le_bytes());
    key_bytes[8..12].copy_from_slice(&w.to_bits().to_le_bytes());
    key_bytes[12..16].copy_from_slice(&h.to_bits().to_le_bytes());
    key_bytes[16..20].copy_from_slice(&rx.to_bits().to_le_bytes());
    key_bytes[20..24].copy_from_slice(&ry.to_bits().to_le_bytes());
    Some(Arc::new(InlineSvgShape {
        id: hash_shape_bytes(b'U', &key_bytes),
        path,
        bounds,
    }))
}

/// Resolved geometry for an SVG leaf shape element in element-local coordinates.
enum ExtractedShape {
    /// Element produces no visible filled area (e.g. zero-sized rect/circle or unstroked `<line>`).
    Empty,
    Geometry {
        shape: Arc<InlineSvgShape>,
        /// Transform from `shape`'s coordinate space into the element's local coordinate space.
        shape_to_elem: TinyTransform,
        /// Element's `objectBoundingBox` in element-local coordinates.
        elem_bbox: TinyRect,
        /// True for an unrounded `<rect>` (`rx == 0 && ry == 0`), enabling exact geometric
        /// `<clipPath clipPathUnits="objectBoundingBox">` collapse.
        is_unrounded_rect: bool,
    },
}

fn extract_element_shape(
    el: &Element,
    tag: &str,
    vb_w: f32,
    vb_h: f32,
) -> Option<ExtractedShape> {
    let attrs = el.attrs().borrow();
    let get_attr = |name: &str| -> Option<String> {
        attrs
            .iter()
            .find(|a| a.namespace() == &ns!() && &**a.local_name() == name)
            .map(|a| (**a.value()).to_owned())
    };
    let diag = ((vb_w * vb_w + vb_h * vb_h) * 0.5).sqrt();

    match tag {
        "rect" => {
            let x = match get_attr("x") {
                Some(v) => parse_svg_length_px_or_pct(&v, vb_w)?,
                None => 0.0,
            };
            let y = match get_attr("y") {
                Some(v) => parse_svg_length_px_or_pct(&v, vb_h)?,
                None => 0.0,
            };
            let w = match get_attr("width") {
                Some(v) => parse_svg_length_px_or_pct(&v, vb_w)?,
                None => 0.0,
            };
            let h = match get_attr("height") {
                Some(v) => parse_svg_length_px_or_pct(&v, vb_h)?,
                None => 0.0,
            };
            if w <= 0.0 || h <= 0.0 {
                return Some(ExtractedShape::Empty);
            }
            let rx_attr = match get_attr("rx") {
                Some(v) => Some(parse_svg_length_px_or_pct(&v, vb_w)?),
                None => None,
            };
            let ry_attr = match get_attr("ry") {
                Some(v) => Some(parse_svg_length_px_or_pct(&v, vb_h)?),
                None => None,
            };
            let (rx, ry) = match (rx_attr, ry_attr) {
                (Some(rx), Some(ry)) => (rx.max(0.0), ry.max(0.0)),
                (Some(rx), None) => (rx.max(0.0), rx.max(0.0)),
                (None, Some(ry)) => (ry.max(0.0), ry.max(0.0)),
                (None, None) => (0.0, 0.0),
            };
            let elem_bbox = TinyRect::from_xywh(x, y, w, h)?;
            if rx == 0.0 || ry == 0.0 {
                let shape_to_elem = TinyTransform::from_translate(x, y).pre_scale(w, h);
                Some(ExtractedShape::Geometry {
                    shape: UNIT_RECT_SHAPE.clone(),
                    shape_to_elem,
                    elem_bbox,
                    is_unrounded_rect: true,
                })
            } else {
                let shape = build_rounded_rect_shape(x, y, w, h, rx, ry)?;
                Some(ExtractedShape::Geometry {
                    shape,
                    shape_to_elem: TinyTransform::identity(),
                    elem_bbox,
                    is_unrounded_rect: false,
                })
            }
        },
        "circle" => {
            let cx = match get_attr("cx") {
                Some(v) => parse_svg_length_px_or_pct(&v, vb_w)?,
                None => 0.0,
            };
            let cy = match get_attr("cy") {
                Some(v) => parse_svg_length_px_or_pct(&v, vb_h)?,
                None => 0.0,
            };
            let r = match get_attr("r") {
                Some(v) => parse_svg_length_px_or_pct(&v, diag)?,
                None => 0.0,
            };
            if r <= 0.0 {
                return Some(ExtractedShape::Empty);
            }
            let elem_bbox = TinyRect::from_xywh(cx - r, cy - r, r * 2.0, r * 2.0)?;
            let shape_to_elem = TinyTransform::from_translate(cx, cy).pre_scale(r, r);
            Some(ExtractedShape::Geometry {
                shape: UNIT_CIRCLE_SHAPE.clone(),
                shape_to_elem,
                elem_bbox,
                is_unrounded_rect: false,
            })
        },
        "ellipse" => {
            let cx = match get_attr("cx") {
                Some(v) => parse_svg_length_px_or_pct(&v, vb_w)?,
                None => 0.0,
            };
            let cy = match get_attr("cy") {
                Some(v) => parse_svg_length_px_or_pct(&v, vb_h)?,
                None => 0.0,
            };
            let rx = match get_attr("rx") {
                Some(v) => parse_svg_length_px_or_pct(&v, vb_w)?,
                None => 0.0,
            };
            let ry = match get_attr("ry") {
                Some(v) => parse_svg_length_px_or_pct(&v, vb_h)?,
                None => 0.0,
            };
            if rx <= 0.0 || ry <= 0.0 {
                return Some(ExtractedShape::Empty);
            }
            let elem_bbox = TinyRect::from_xywh(cx - rx, cy - ry, rx * 2.0, ry * 2.0)?;
            let shape_to_elem = TinyTransform::from_translate(cx, cy).pre_scale(rx, ry);
            Some(ExtractedShape::Geometry {
                shape: UNIT_CIRCLE_SHAPE.clone(),
                shape_to_elem,
                elem_bbox,
                is_unrounded_rect: false,
            })
        },
        "path" => {
            let Some(d) = get_attr("d") else {
                return Some(ExtractedShape::Empty);
            };
            if d.trim().is_empty() {
                return Some(ExtractedShape::Empty);
            }
            let shape = cached_path_shape(&d)?;
            let elem_bbox = shape.bounds;
            Some(ExtractedShape::Geometry {
                shape,
                shape_to_elem: TinyTransform::identity(),
                elem_bbox,
                is_unrounded_rect: false,
            })
        },
        "polygon" | "polyline" => {
            let Some(pts) = get_attr("points") else {
                return Some(ExtractedShape::Empty);
            };
            if pts.trim().is_empty() {
                return Some(ExtractedShape::Empty);
            }
            let shape = parse_svg_points_shape(&pts, tag == "polygon")?;
            let elem_bbox = shape.bounds;
            Some(ExtractedShape::Geometry {
                shape,
                shape_to_elem: TinyTransform::identity(),
                elem_bbox,
                is_unrounded_rect: false,
            })
        },
        "line" => Some(ExtractedShape::Empty),
        _ => None,
    }
}

fn element_has_unsupported_svg_attrs(el: &Element) -> bool {
    let attrs = el.attrs().borrow();
    for attr in attrs.iter() {
        if attr.namespace() != &ns!() {
            continue;
        }
        match attr.local_name().as_ref() {
            "filter" | "mask" | "marker" | "marker-start" | "marker-mid" | "marker-end" => {
                let val = attr.value();
                if !val.trim().eq_ignore_ascii_case("none") && !val.trim().is_empty() {
                    return true;
                }
            },
            "color-interpolation" => {
                if attr.value().trim().eq_ignore_ascii_case("linearRGB") {
                    return true;
                }
            },
            "shape-rendering" => {
                let val = attr.value();
                let t = val.trim();
                if !t.is_empty() && !t.eq_ignore_ascii_case("auto") && !t.eq_ignore_ascii_case("geometricPrecision") {
                    return true;
                }
            },
            _ => {},
        }
    }
    false
}

struct FastSvgExtractContext {
    vb_w: f32,
    vb_h: f32,
    gradients: FxHashMap<String, ParsedGradientDef>,
    clip_paths: FxHashMap<String, ParsedClipPathDef>,
    gradient_stops: Vec<InlineSvgGradientStop>,
    shapes: Vec<Arc<InlineSvgShape>>,
    shape_index_map: FxHashMap<net_traits::svg_scene::SvgShapeId, u32>,
    items: Vec<InlineSvgDrawItem>,
    content_bbox: Option<TinyRect>,
}

impl FastSvgExtractContext {
    fn intern_shape(&mut self, shape: Arc<InlineSvgShape>) -> u32 {
        if let Some(&idx) = self.shape_index_map.get(&shape.id) {
            return idx;
        }
        let idx = self.shapes.len() as u32;
        self.shape_index_map.insert(shape.id, idx);
        self.shapes.push(shape);
        idx
    }

    fn index_definitions(&mut self, no_gc: &NoGC, node: &Node) -> Option<()> {
        for child in node.children_unrooted(no_gc) {
            let Some(el) = child.downcast::<Element>() else {
                continue;
            };
            if el.namespace() != &ns!(svg) {
                return None;
            }
            let tag = el.local_name().as_ref();
            match tag {
                "title" | "desc" | "metadata" => continue,
                "defs" | "g" => {
                    self.index_definitions(no_gc, &child)?;
                },
                "linearGradient" => {
                    self.index_linear_gradient(no_gc, el)?;
                },
                "radialGradient" => {
                    self.index_radial_gradient(no_gc, el)?;
                },
                "clipPath" => {
                    self.index_clip_path(no_gc, el)?;
                },
                "rect" | "circle" | "ellipse" | "line" | "polyline" | "polygon" | "path" => {
                    // Leaf shapes cannot contain supported definitions; bail if they hold children
                    // other than non-rendering metadata (`<title>`/`<desc>`/`<metadata>`).
                    for sub in child.children_unrooted(no_gc) {
                        if let Some(sub_el) = sub.downcast::<Element>() &&
                            (sub_el.namespace() != &ns!(svg) ||
                                !matches!(
                                    sub_el.local_name().as_ref(),
                                    "title" | "desc" | "metadata"
                                ))
                        {
                            return None;
                        }
                    }
                },
                // Any unsupported SVG element (`text`, `use`, `image`, `filter`, `mask`,
                // `pattern`, `style`, nested `svg`, `foreignObject`, `switch`, `symbol`,
                // `marker`, SMIL `animate*`, etc.) triggers seamless fallback to `resvg`.
                _ => return None,
            }
        }
        Some(())
    }

    fn parse_gradient_common(
        &mut self,
        no_gc: &NoGC,
        el: &Element,
    ) -> Option<(String, SvgUnits, TinyTransform, SpreadMode, u32, u32)> {
        let mut id: Option<String> = None;
        let mut units = SvgUnits::ObjectBoundingBox;
        let mut transform = TinyTransform::identity();
        let mut spread_method = SpreadMode::Pad;

        {
            let attrs = el.attrs().borrow();
            for attr in attrs.iter() {
                let name = attr.local_name().as_ref();
                if name == "href" {
                    // Gradient `href`/`xlink:href` inheritance chains fall back to `usvg`.
                    return None;
                }
                if attr.namespace() != &ns!() {
                    continue;
                }
                match name {
                    "id" => {
                        let v = attr.value();
                        if !v.is_empty() {
                            id = Some((**v).to_owned());
                        }
                    },
                    "gradientUnits" => match attr.value().trim() {
                        "objectBoundingBox" => units = SvgUnits::ObjectBoundingBox,
                        "userSpaceOnUse" => units = SvgUnits::UserSpaceOnUse,
                        _ => return None,
                    },
                    "gradientTransform" => {
                        transform = parse_svg_transform_attr(&attr.value())?;
                    },
                    "spreadMethod" => match attr.value().trim() {
                        "pad" => spread_method = SpreadMode::Pad,
                        "reflect" => spread_method = SpreadMode::Reflect,
                        "repeat" => spread_method = SpreadMode::Repeat,
                        _ => return None,
                    },
                    "color-interpolation" => {
                        if attr.value().trim().eq_ignore_ascii_case("linearRGB") {
                            return None;
                        }
                    },
                    _ => {},
                }
            }
        }

        let id = id.unwrap_or_default();
        let stops_start = self.gradient_stops.len() as u32;
        let mut prev_offset = 0.0f32;
        for child in el.upcast::<Node>().children_unrooted(no_gc) {
            let Some(stop_el) = child.downcast::<Element>() else {
                continue;
            };
            if stop_el.namespace() != &ns!(svg) {
                return None;
            }
            match stop_el.local_name().as_ref() {
                "title" | "desc" | "metadata" => continue,
                "stop" => {},
                _ => return None,
            }

            let offset = {
                let attrs = stop_el.attrs().borrow();
                attrs
                    .iter()
                    .find(|a| a.namespace() == &ns!() && a.local_name() == &local_name!("offset"))
                    .and_then(|a| parse_svg_stop_offset(&a.value()))
                    .unwrap_or(0.0)
            };
            let clamped_offset = offset.clamp(prev_offset, 1.0);
            prev_offset = clamped_offset;

            // Read Stylo-computed `stop-color` and `stop-opacity` (handles hsl(), rgb(),
            // hex, named colors, currentColor, CSS variables, and stylesheets).
            let style = stop_el.style_without_reflow()?;
            let current_color = style.slow_clone_color();
            let svg_style = style.get_svg();
            let abs_color = svg_style.stop_color.resolve_to_absolute(&current_color);
            let rgba = abs_color_to_rgba_f32(&abs_color, svg_style.stop_opacity);
            self.gradient_stops.push(InlineSvgGradientStop {
                offset: clamped_offset,
                color: rgba,
            });
        }
        let stops_len = (self.gradient_stops.len() as u32).saturating_sub(stops_start);
        Some((id, units, transform, spread_method, stops_start, stops_len))
    }

    fn index_linear_gradient(&mut self, no_gc: &NoGC, el: &Element) -> Option<()> {
        let (id, units, transform, spread_method, stops_start, stops_len) =
            self.parse_gradient_common(no_gc, el)?;
        if id.is_empty() {
            return Some(());
        }

        let (rx, ry) = match units {
            SvgUnits::ObjectBoundingBox => (1.0, 1.0),
            SvgUnits::UserSpaceOnUse => (self.vb_w, self.vb_h),
        };
        let mut x1 = 0.0f32;
        let mut y1 = 0.0f32;
        let mut x2 = rx;
        let mut y2 = 0.0f32;

        {
            let attrs = el.attrs().borrow();
            for attr in attrs.iter() {
                if attr.namespace() != &ns!() {
                    continue;
                }
                match attr.local_name().as_ref() {
                    "x1" => x1 = parse_svg_length_px_or_pct(&attr.value(), rx)?,
                    "y1" => y1 = parse_svg_length_px_or_pct(&attr.value(), ry)?,
                    "x2" => x2 = parse_svg_length_px_or_pct(&attr.value(), rx)?,
                    "y2" => y2 = parse_svg_length_px_or_pct(&attr.value(), ry)?,
                    _ => {},
                }
            }
        }

        self.gradients.entry(id).or_insert(ParsedGradientDef {
            kind: ParsedGradientKind::Linear { x1, y1, x2, y2 },
            units,
            transform,
            spread_method,
            stops_start,
            stops_len,
        });
        Some(())
    }

    fn index_radial_gradient(&mut self, no_gc: &NoGC, el: &Element) -> Option<()> {
        let (id, units, transform, spread_method, stops_start, stops_len) =
            self.parse_gradient_common(no_gc, el)?;
        if id.is_empty() {
            return Some(());
        }

        let (rx, ry, rr) = match units {
            SvgUnits::ObjectBoundingBox => (1.0, 1.0, 1.0),
            SvgUnits::UserSpaceOnUse => (
                self.vb_w,
                self.vb_h,
                ((self.vb_w * self.vb_w + self.vb_h * self.vb_h) * 0.5).sqrt(),
            ),
        };
        let mut cx = 0.5 * rx;
        let mut cy = 0.5 * ry;
        let mut r = 0.5 * rr;
        let mut fx: Option<f32> = None;
        let mut fy: Option<f32> = None;
        let mut fr = 0.0f32;

        {
            let attrs = el.attrs().borrow();
            for attr in attrs.iter() {
                if attr.namespace() != &ns!() {
                    continue;
                }
                match attr.local_name().as_ref() {
                    "cx" => cx = parse_svg_length_px_or_pct(&attr.value(), rx)?,
                    "cy" => cy = parse_svg_length_px_or_pct(&attr.value(), ry)?,
                    "r" => r = parse_svg_length_px_or_pct(&attr.value(), rr)?,
                    "fx" => fx = Some(parse_svg_length_px_or_pct(&attr.value(), rx)?),
                    "fy" => fy = Some(parse_svg_length_px_or_pct(&attr.value(), ry)?),
                    "fr" => fr = parse_svg_length_px_or_pct(&attr.value(), rr)?,
                    _ => {},
                }
            }
        }
        let fx = fx.unwrap_or(cx);
        let fy = fy.unwrap_or(cy);
        if r < 0.0 || fr < 0.0 {
            return None;
        }
        // Focal point outside the outer circle requires SVG 2 focal clamping -> fall back to `usvg`.
        let fdx = fx - cx;
        let fdy = fy - cy;
        if r > 0.0 && (fdx * fdx + fdy * fdy) >= r * r * 0.999 {
            return None;
        }

        self.gradients.entry(id).or_insert(ParsedGradientDef {
            kind: ParsedGradientKind::Radial {
                cx,
                cy,
                r,
                fx,
                fy,
                fr,
            },
            units,
            transform,
            spread_method,
            stops_start,
            stops_len,
        });
        Some(())
    }

    fn index_clip_path(&mut self, no_gc: &NoGC, el: &Element) -> Option<()> {
        if let Some(style) = el.style_without_reflow() &&
            (style.get_box().display.is_none() ||
                style.get_svg().clip_path != ComputedClipPath::None)
        {
            return None;
        }
        let mut id: Option<String> = None;
        let mut units = SvgUnits::UserSpaceOnUse;
        let mut transform = TinyTransform::identity();

        {
            let attrs = el.attrs().borrow();
            for attr in attrs.iter() {
                if attr.namespace() != &ns!() {
                    continue;
                }
                match attr.local_name().as_ref() {
                    "id" => {
                        let v = attr.value();
                        if !v.is_empty() {
                            id = Some((**v).to_owned());
                        }
                    },
                    "clipPathUnits" => match attr.value().trim() {
                        "objectBoundingBox" => units = SvgUnits::ObjectBoundingBox,
                        "userSpaceOnUse" => units = SvgUnits::UserSpaceOnUse,
                        _ => return None,
                    },
                    "transform" => {
                        transform = parse_svg_transform_attr(&attr.value())?;
                    },
                    "clip-path" => {
                        let v = attr.value();
                        if !v.trim().is_empty() && !v.trim().eq_ignore_ascii_case("none") {
                            // Nested clipPath falls back to `usvg`.
                            return None;
                        }
                    },
                    _ => {},
                }
            }
        }

        let id = id.unwrap_or_default();
        if id.is_empty() {
            return Some(());
        }

        let mut single_child: Option<(Arc<InlineSvgShape>, TinyTransform, TinyFillRule)> = None;
        for child in el.upcast::<Node>().children_unrooted(no_gc) {
            let Some(child_el) = child.downcast::<Element>() else {
                continue;
            };
            if child_el.namespace() != &ns!(svg) {
                return None;
            }
            let child_tag = child_el.local_name().as_ref();
            if matches!(child_tag, "title" | "desc" | "metadata") {
                continue;
            }
            if single_child.is_some() {
                // Multi-shape union `<clipPath>` falls back to `resvg`.
                return None;
            }
            let child_style = child_el.style_without_reflow()?;
            if child_style.get_box().display.is_none() ||
                child_style.get_inherited_box().visibility != Visibility::Visible ||
                child_style.get_svg().clip_path != ComputedClipPath::None ||
                !child_style.get_box().transform.0.is_empty()
            {
                return None;
            }
            let child_ts = {
                let attrs = child_el.attrs().borrow();
                let mut ts = TinyTransform::identity();
                for attr in attrs.iter() {
                    if attr.namespace() != &ns!() {
                        continue;
                    }
                    if attr.local_name() == &local_name!("transform") {
                        ts = parse_svg_transform_attr(&attr.value())?;
                    } else if attr.local_name() == &local_name!("clip-path") &&
                        !attr.value().trim().eq_ignore_ascii_case("none") &&
                        !attr.value().trim().is_empty()
                    {
                        return None;
                    }
                }
                ts
            };
            let (ref_w, ref_h) = match units {
                SvgUnits::ObjectBoundingBox => (1.0, 1.0),
                SvgUnits::UserSpaceOnUse => (self.vb_w, self.vb_h),
            };
            let ExtractedShape::Geometry {
                shape,
                shape_to_elem,
                ..
            } = extract_element_shape(child_el, child_tag, ref_w, ref_h)?
            else {
                return None;
            };
            let clip_rule = style_fill_rule_to_tiny(child_style.get_inherited_svg().clip_rule);
            single_child = Some((shape, child_ts.pre_concat(shape_to_elem), clip_rule));
        }

        let (child_shape, child_transform, clip_rule) = single_child?;
        self.clip_paths.entry(id).or_insert(ParsedClipPathDef {
            units,
            transform,
            child_shape,
            child_transform,
            clip_rule,
        });
        Some(())
    }

    fn collect_draw_items(
        &mut self,
        no_gc: &NoGC,
        parent: &Node,
        parent_ts: TinyTransform,
        parent_opacity: f32,
    ) -> Option<()> {
        for child in parent.children_unrooted(no_gc) {
            let Some(el) = child.downcast::<Element>() else {
                continue;
            };
            let tag = el.local_name().as_ref();
            if matches!(
                tag,
                "defs" | "linearGradient" | "radialGradient" | "stop" | "clipPath" | "title" |
                    "desc" | "metadata"
            ) {
                continue;
            }

            let style = el.style_without_reflow()?;
            if style.get_box().display.is_none() {
                continue;
            }
            if !style.get_box().transform.0.is_empty() {
                return None;
            }
            let effects = style.get_effects();
            if !effects.filter.0.is_empty() ||
                effects.mix_blend_mode != ComputedMixBlendMode::Normal
            {
                return None;
            }
            if style.get_svg().clip_path != ComputedClipPath::None {
                return None;
            }
            if element_has_unsupported_svg_attrs(el) {
                return None;
            }

            let (elem_ts, clip_path_attr) = {
                let attrs = el.attrs().borrow();
                let mut ts = TinyTransform::identity();
                let mut cp: Option<String> = None;
                for attr in attrs.iter() {
                    if attr.namespace() != &ns!() {
                        continue;
                    }
                    match attr.local_name().as_ref() {
                        "transform" => {
                            ts = parse_svg_transform_attr(&attr.value())?;
                        },
                        "clip-path" => {
                            let val = attr.value();
                            let trimmed = val.trim();
                            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("none") {
                                cp = Some(trimmed.to_owned());
                            }
                        },
                        _ => {},
                    }
                }
                (ts, cp)
            };
            if !elem_ts.is_valid() {
                continue;
            }

            let elem_opacity = effects.opacity.clamp(0.0, 1.0);
            if elem_opacity == 0.0 {
                continue;
            }

            if tag == "g" {
                if clip_path_attr.is_some() {
                    return None;
                }
                let items_before = self.items.len();
                let next_ts = parent_ts.pre_concat(elem_ts);
                self.collect_draw_items(no_gc, &child, next_ts, parent_opacity * elem_opacity)?;
                // Group opacity < 1.0 with multiple rendered descendants requires isolated
                // group compositing per SVG 2 spec -> fall back to `resvg`.
                if elem_opacity < 1.0 && self.items.len().saturating_sub(items_before) > 1 {
                    return None;
                }
                continue;
            }

            if style.get_inherited_box().visibility != Visibility::Visible {
                continue;
            }
            let inherited_svg = style.get_inherited_svg();
            if inherited_svg.stroke.kind != SVGPaintKind::None {
                return None;
            }
            if matches!(inherited_svg.fill.kind, SVGPaintKind::None) {
                continue;
            }

            let fill_opacity = match inherited_svg.fill_opacity {
                SVGOpacity::Opacity(v) => v.clamp(0.0, 1.0),
                SVGOpacity::ContextFillOpacity | SVGOpacity::ContextStrokeOpacity => return None,
            };
            if fill_opacity == 0.0 {
                continue;
            }

            let ExtractedShape::Geometry {
                mut shape,
                mut shape_to_elem,
                elem_bbox,
                is_unrounded_rect,
            } = extract_element_shape(el, tag, self.vb_w, self.vb_h)?
            else {
                continue;
            };

            let mut fill_rule = style_fill_rule_to_tiny(inherited_svg.fill_rule);
            let mut item_clip: Option<InlineSvgClip> = None;

            if let Some(cp_raw) = clip_path_attr {
                let cp_id = parse_url_fragment(&cp_raw)?;
                let cp = self.clip_paths.get(cp_id)?.clone();
                let cp_local = cp.transform.pre_concat(cp.child_transform);
                let mut collapsed = false;

                if is_unrounded_rect &&
                    cp.units == SvgUnits::ObjectBoundingBox &&
                    let Some(cp_obb_bbox) = transform_rect_bbox(cp.child_shape.bounds, cp_local) &&
                    cp_obb_bbox.left() >= -1e-5 &&
                    cp_obb_bbox.top() >= -1e-5 &&
                    cp_obb_bbox.right() <= 1.0 + 1e-5 &&
                    cp_obb_bbox.bottom() <= 1.0 + 1e-5 &&
                    let Some(nz_rect) = elem_bbox.to_non_zero_rect()
                {
                    let clip_to_rect = TinyTransform::from_bbox(nz_rect).pre_concat(cp_local);
                    if clip_to_rect.invert().is_some() {
                        shape = cp.child_shape.clone();
                        shape_to_elem = clip_to_rect;
                        fill_rule = cp.clip_rule;
                        collapsed = true;
                    }
                }

                if !collapsed {
                    let clip_to_elem = match cp.units {
                        SvgUnits::ObjectBoundingBox => {
                            let nz_bbox = elem_bbox.to_non_zero_rect()?;
                            TinyTransform::from_bbox(nz_bbox).pre_concat(cp_local)
                        },
                        SvgUnits::UserSpaceOnUse => cp_local,
                    };
                    let clip_to_shape = shape_to_elem.invert()?.pre_concat(clip_to_elem);
                    let clip_shape_idx = self.intern_shape(cp.child_shape);
                    item_clip = Some(InlineSvgClip::Path {
                        shape_index: clip_shape_idx,
                        clip_to_local: clip_to_shape,
                        fill_rule: cp.clip_rule,
                    });
                }
            }

            let fill = self.resolve_fill_paint(
                &inherited_svg.fill,
                &style.slow_clone_color(),
                fill_opacity,
                elem_bbox,
                shape_to_elem,
            )?;
            let Some(fill) = fill else {
                continue;
            };

            let item_ts = parent_ts.pre_concat(elem_ts).pre_concat(shape_to_elem);
            if !item_ts.is_valid() {
                continue;
            }
            let viewport_bbox = transform_rect_bbox(shape.bounds, item_ts)?;
            let shape_index = self.intern_shape(shape);
            self.content_bbox = union_rect(self.content_bbox, viewport_bbox);
            self.items.push(InlineSvgDrawItem {
                shape_index,
                transform: item_ts,
                fill,
                fill_rule,
                opacity: (parent_opacity * elem_opacity).clamp(0.0, 1.0),
                viewport_bbox,
                clip: item_clip,
            });
        }

        Some(())
    }

    /// Returns `Some(Some(fill))` on success, `Some(None)` if the paint produces no output,
    /// or `None` if an unsupported paint server requires falling back to `resvg`.
    fn resolve_fill_paint(
        &self,
        paint: &ComputedSVGPaint,
        current_color: &AbsoluteColor,
        fill_opacity: f32,
        elem_bbox: TinyRect,
        shape_to_elem: TinyTransform,
    ) -> Option<Option<InlineSvgFill>> {
        match &paint.kind {
            SVGPaintKind::None => Some(None),
            SVGPaintKind::Color(c) => {
                let abs = c.resolve_to_absolute(current_color);
                Some(Some(InlineSvgFill::Solid(abs_color_to_rgba_f32(
                    &abs,
                    fill_opacity,
                ))))
            },
            SVGPaintKind::PaintServer(url) => {
                let frag = url.url().and_then(|u| u.fragment())?;
                let Some(grad) = self.gradients.get(frag) else {
                    return match &paint.fallback {
                        SVGPaintFallback::Color(c) => {
                            let abs = c.resolve_to_absolute(current_color);
                            Some(Some(InlineSvgFill::Solid(abs_color_to_rgba_f32(
                                &abs,
                                fill_opacity,
                            ))))
                        },
                        SVGPaintFallback::None => Some(None),
                        SVGPaintFallback::Unset => None,
                    };
                };

                if grad.stops_len == 0 {
                    return Some(None);
                }
                if grad.stops_len == 1 {
                    let stop = self.gradient_stops[grad.stops_start as usize];
                    let mut rgba = stop.color;
                    rgba[3] = (rgba[3] * fill_opacity).clamp(0.0, 1.0);
                    return Some(Some(InlineSvgFill::Solid(rgba)));
                }

                let grad_to_elem = match grad.units {
                    SvgUnits::ObjectBoundingBox => {
                        let Some(nz) = elem_bbox.to_non_zero_rect() else {
                            return Some(None);
                        };
                        TinyTransform::from_bbox(nz).pre_concat(grad.transform)
                    },
                    SvgUnits::UserSpaceOnUse => grad.transform,
                };
                let grad_to_shape = shape_to_elem.invert()?.pre_concat(grad_to_elem);
                if grad_to_shape.invert().is_none() {
                    return Some(None);
                }

                match grad.kind {
                    ParsedGradientKind::Linear { x1, y1, x2, y2 } => {
                        let p0 = [x1, y1];
                        let p1 = [x2, y2];
                        let Some((g_local, g_off)) =
                            compute_linear_gradient_affine(p0, p1, grad_to_shape)
                        else {
                            // Degenerate zero-length linear gradient renders as last stop (Pad)
                            // or falls back for Repeat/Reflect.
                            if grad.spread_method == SpreadMode::Pad {
                                let last = self.gradient_stops
                                    [(grad.stops_start + grad.stops_len - 1) as usize];
                                let mut rgba = last.color;
                                rgba[3] = (rgba[3] * fill_opacity).clamp(0.0, 1.0);
                                return Some(Some(InlineSvgFill::Solid(rgba)));
                            }
                            return None;
                        };
                        Some(Some(InlineSvgFill::LinearGradient {
                            p0,
                            p1,
                            gradient_to_local: grad_to_shape,
                            g_local,
                            g_off,
                            stops_start: grad.stops_start,
                            stops_len: grad.stops_len,
                            spread_method: grad.spread_method,
                            opacity: fill_opacity,
                        }))
                    },
                    ParsedGradientKind::Radial {
                        cx,
                        cy,
                        r,
                        fx,
                        fy,
                        fr,
                    } => {
                        if r <= 0.0 {
                            let last = self.gradient_stops
                                [(grad.stops_start + grad.stops_len - 1) as usize];
                            let mut rgba = last.color;
                            rgba[3] = (rgba[3] * fill_opacity).clamp(0.0, 1.0);
                            return Some(Some(InlineSvgFill::Solid(rgba)));
                        }
                        Some(Some(InlineSvgFill::RadialGradient {
                            fx,
                            fy,
                            fr,
                            cx,
                            cy,
                            r,
                            gradient_to_local: grad_to_shape,
                            stops_start: grad.stops_start,
                            stops_len: grad.stops_len,
                            spread_method: grad.spread_method,
                            opacity: fill_opacity,
                        }))
                    },
                }
            },
            SVGPaintKind::ContextFill | SVGPaintKind::ContextStroke => None,
        }
    }
}

impl SVGSVGElement {
    /// Attempt to extract a compact [`InlineSvgScene`] directly from the live SVG DOM without
    /// XML serialization, `roxmltree`, or `usvg::Tree::from_xmltree`.
    ///
    /// Returns `Some((scene, synthetic_width, synthetic_height))` when the entire SVG subtree
    /// uses strictly supported features, or `None` to fall back seamlessly to the full XML +
    /// `resvg` pipeline.
    fn try_extract_fast_scene(
        &self,
        no_gc: &NoGC,
        root_layout_content_size: Option<(f32, f32)>,
    ) -> Option<(InlineSvgScene, Option<f32>, Option<f32>)> {
        let root_node = self.upcast::<Node>();
        let root_el = self.upcast::<Element>();
        let root_style = root_el.style_without_reflow()?;
        if root_style.get_box().display.is_none() ||
            !root_style.get_box().transform.0.is_empty() ||
            !root_style.get_effects().filter.0.is_empty() ||
            root_style.get_effects().mix_blend_mode != ComputedMixBlendMode::Normal ||
            root_style.get_svg().clip_path != ComputedClipPath::None ||
            element_has_unsupported_svg_attrs(root_el)
        {
            return None;
        }

        let mut width_attr: Option<String> = None;
        let mut height_attr: Option<String> = None;
        let mut viewbox_attr: Option<String> = None;
        let mut aspect_attr: Option<String> = None;
        let mut root_extra_ts = TinyTransform::identity();

        {
            let attrs = root_el.attrs().borrow();
            for attr in attrs.iter() {
                if attr.namespace() != &ns!() {
                    continue;
                }
                match attr.local_name().as_ref() {
                    "width" => width_attr = Some((**attr.value()).to_owned()),
                    "height" => height_attr = Some((**attr.value()).to_owned()),
                    "viewBox" => viewbox_attr = Some((**attr.value()).to_owned()),
                    "preserveAspectRatio" => aspect_attr = Some((**attr.value()).to_owned()),
                    "transform" => {
                        root_extra_ts = parse_svg_transform_attr(&attr.value())?;
                    },
                    "clip-path" => {
                        let v = attr.value();
                        if !v.trim().is_empty() && !v.trim().eq_ignore_ascii_case("none") {
                            return None;
                        }
                    },
                    _ => {},
                }
            }
        }

        // Compute synthetic width/height matching `collect_computed_svg_style_decls` when
        // root `<svg>` has no `viewBox` and lacks `width`/`height` attributes.
        let mut synthetic_width: Option<f32> = None;
        let mut synthetic_height: Option<f32> = None;
        if viewbox_attr.is_none() {
            let position = root_style.get_position();
            if width_attr.is_none() {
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
            if height_attr.is_none() {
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

        let vp_w = match width_attr.as_deref() {
            Some(v) => parse_svg_abs_length_px(v)?,
            None => synthetic_width?,
        };
        let vp_h = match height_attr.as_deref() {
            Some(v) => parse_svg_abs_length_px(v)?,
            None => synthetic_height?,
        };
        if !vp_w.is_finite() || !vp_h.is_finite() || vp_w <= 0.0 || vp_h <= 0.0 {
            return None;
        }

        let (vb_w, vb_h, viewbox_ts) = if let Some(ref vb_raw) = viewbox_attr {
            let (vb, ts) = parse_viewbox_and_aspect(vb_raw, aspect_attr.as_deref(), vp_w, vp_h)?;
            (vb[2], vb[3], ts)
        } else {
            (vp_w, vp_h, TinyTransform::identity())
        };
        let root_transform = root_extra_ts.pre_concat(viewbox_ts);
        if !root_transform.is_valid() {
            return None;
        }

        let mut extract = FastSvgExtractContext {
            vb_w,
            vb_h,
            gradients: FxHashMap::default(),
            clip_paths: FxHashMap::default(),
            gradient_stops: Vec::new(),
            shapes: Vec::new(),
            shape_index_map: FxHashMap::default(),
            items: Vec::new(),
            content_bbox: None,
        };

        extract.index_definitions(no_gc, root_node)?;
        extract.collect_draw_items(no_gc, root_node, root_transform, 1.0)?;

        Some((
            InlineSvgScene {
                viewport_size: [vp_w, vp_h],
                root_transform,
                background: None,
                shapes: extract.shapes,
                gradient_stops: extract.gradient_stops,
                items: extract.items,
                content_bbox: extract.content_bbox,
            },
            synthetic_width,
            synthetic_height,
        ))
    }

    /// Release any active GPU `CanvasPaintThread` swap-chain target, retiring VRAM cleanly.
    fn release_gpu_svg_target(&self) {
        let mut state = self.gpu_svg_state.borrow_mut();
        if matches!(*state, SvgGpuState::Active { .. }) {
            // Replacing `Active` runs `Drop for SvgGpuState`, sending `CanvasCommand::Destroy`.
            *state = SvgGpuState::Unprobed;
        }
    }

    /// Attempt to render `scene` on the hardware GPU instanced `SvgGlRenderer` via
    /// `CanvasPaintThread`, publishing zero-copy `ExternalImage` updates onto `ImageCache`'s
    /// persistent `ImageKey` synchronized with `rendering_epoch`.
    fn try_render_scene_gpu(
        &self,
        owner_window: &crate::dom::window::Window,
        scene: &InlineSvgScene,
        rendering_epoch: Option<Epoch>,
    ) -> Option<ImageKey> {
        const GPU_SVG_MAX_UNIQUE_SHAPES: usize = 64;
        const GPU_SVG_MAX_DEVICE_DIM: f32 = 384.0;

        let min_items = if force_gpu_svg_env() { 1 } else { 16 };
        if scene.items.len() < min_items || owner_window.is_svg_gpu_unavailable() {
            if scene.items.len() < min_items {
                self.release_gpu_svg_target();
            }
            return None;
        }
        if matches!(*self.gpu_svg_state.borrow(), SvgGpuState::Unavailable) {
            return None;
        }

        // Claim the established persistent `ImageKey` and DPR-scaled `DeviceIntSize` from
        // `ImageCache` (returns `None` if layout hasn't supplied a size yet or a CPU raster
        // job is still in flight).
        let (image_key, device_size) = owner_window
            .image_cache()
            .claim_inline_svg_for_gpu(self.uuid.get())?;
        let target_w = u32::try_from(device_size.width).ok()?;
        let target_h = u32::try_from(device_size.height).ok()?;
        if target_w == 0 || target_h == 0 {
            return None;
        }
        let target_size = Size2D::new(target_w, target_h);

        // Quick eligibility pre-check before probing/allocating a GL swap-chain target.
        let vw = scene.viewport_size[0];
        let vh = scene.viewport_size[1];
        if !vw.is_finite() || !vh.is_finite() || vw <= 0.0 || vh <= 0.0 {
            self.release_gpu_svg_target();
            return None;
        }
        let scale_x = target_w as f32 / vw;
        let scale_y = target_h as f32 / vh;

        let mut unique_shapes: FxHashSet<(u64, u8)> = FxHashSet::default();
        let mut gpu_items = Vec::with_capacity(scene.items.len());
        let mut shapes_to_encode: Vec<(usize, u8)> = Vec::new();

        for item in &scene.items {
            if item.clip.is_some() {
                self.release_gpu_svg_target();
                return None;
            }
            let dev_w = item.viewport_bbox.width() * scale_x;
            let dev_h = item.viewport_bbox.height() * scale_y;
            if !dev_w.is_finite() ||
                !dev_h.is_finite() ||
                dev_w > GPU_SVG_MAX_DEVICE_DIM ||
                dev_h > GPU_SVG_MAX_DEVICE_DIM
            {
                self.release_gpu_svg_target();
                return None;
            }
            let shape = scene.shapes.get(item.shape_index as usize)?;
            let fill_rule_u8 = match item.fill_rule {
                TinyFillRule::Winding => 0u8,
                TinyFillRule::EvenOdd => 1u8,
            };
            let shape_key = (shape.id.0, fill_rule_u8);
            if unique_shapes.insert(shape_key) {
                if unique_shapes.len() > GPU_SVG_MAX_UNIQUE_SHAPES {
                    self.release_gpu_svg_target();
                    return None;
                }
                shapes_to_encode.push((item.shape_index as usize, fill_rule_u8));
            }

            let (g_local, g_off, spread_mode, color0, color1, opacity) = match &item.fill {
                InlineSvgFill::Solid(rgba) => {
                    let premul = premultiply_rgba(*rgba);
                    ([0.0, 0.0], 0.0, 0u8, premul, premul, item.opacity)
                },
                InlineSvgFill::LinearGradient {
                    g_local,
                    g_off,
                    stops_start,
                    stops_len,
                    spread_method,
                    opacity: fill_opacity,
                    ..
                } => {
                    let stops = scene.stops_slice(*stops_start, *stops_len);
                    match stops.len() {
                        0 => continue,
                        1 => {
                            let premul = premultiply_rgba(stops[0].color);
                            (
                                [0.0, 0.0],
                                0.0,
                                0u8,
                                premul,
                                premul,
                                (item.opacity * *fill_opacity).clamp(0.0, 1.0),
                            )
                        },
                        2 => {
                            let s0 = stops[0];
                            let s1 = stops[1];
                            let spread_u8 = match spread_method {
                                SpreadMode::Pad => 0u8,
                                SpreadMode::Reflect => 1u8,
                                SpreadMode::Repeat => 2u8,
                            };
                            if spread_u8 != 0 && (s0.offset > 1e-5 || s1.offset < 1.0 - 1e-5) {
                                // Sub-range Repeat/Reflect gradients require >2 stop intervals.
                                self.release_gpu_svg_target();
                                return None;
                            }
                            let eff_opacity = (item.opacity * *fill_opacity).clamp(0.0, 1.0);
                            let span = s1.offset - s0.offset;
                            if span <= 1e-6 {
                                let premul = premultiply_rgba(s1.color);
                                ([0.0, 0.0], 0.0, 0u8, premul, premul, eff_opacity)
                            } else {
                                let inv_span = 1.0 / span;
                                let adj_g = [g_local[0] * inv_span, g_local[1] * inv_span];
                                let adj_off = (*g_off - s0.offset) * inv_span;
                                (
                                    adj_g,
                                    adj_off,
                                    spread_u8,
                                    premultiply_rgba(s0.color),
                                    premultiply_rgba(s1.color),
                                    eff_opacity,
                                )
                            }
                        },
                        _ => {
                            // 3+ stop gradients stay on Phase 3B CPU vector rasterizer.
                            self.release_gpu_svg_target();
                            return None;
                        },
                    }
                },
                InlineSvgFill::RadialGradient { .. } => {
                    self.release_gpu_svg_target();
                    return None;
                },
            };

            let b = shape.bounds;
            let ts = item.transform;
            gpu_items.push(GpuSvgDrawItem {
                shape_id: shape.id.0,
                fill_rule: fill_rule_u8,
                spread_mode,
                shape_bounds: [b.left(), b.top(), b.right(), b.bottom()],
                transform: [ts.sx, ts.ky, ts.kx, ts.sy, ts.tx, ts.ty],
                g_local,
                g_off,
                color0,
                color1,
                opacity,
            });
        }

        // Lazily acquire a GPU `SvgGlTarget` on `CanvasPaintThread` via the existing
        // `CreateCanvasPaintThread` constellation handshake.
        let mut state = self.gpu_svg_state.borrow_mut();
        if matches!(*state, SvgGpuState::Unprobed) {
            let global = owner_window.as_global_scope();
            let (create_tx, create_rx) =
                profile_traits::generic_channel::channel(global.time_profiler_chan().clone())?;
            if global
                .script_to_constellation_chan()
                .send(ScriptToConstellationMessage::CreateCanvasPaintThread(
                    Size2D::new(1, 1),
                    create_tx,
                ))
                .is_err()
            {
                *state = SvgGpuState::Unavailable;
                owner_window.set_svg_gpu_unavailable();
                return None;
            }
            let Some((canvas_sender, canvas_id)) = create_rx.recv().ok().flatten() else {
                *state = SvgGpuState::Unavailable;
                owner_window.set_svg_gpu_unavailable();
                return None;
            };
            let (init_tx, init_rx) = generic_channel::channel()?;
            if canvas_sender
                .send((canvas_id, CanvasCommand::InitSvgGpuTarget(init_tx)))
                .is_err() ||
                !init_rx.recv().unwrap_or(false)
            {
                *state = SvgGpuState::Unavailable;
                owner_window.set_svg_gpu_unavailable();
                return None;
            }
            *state = SvgGpuState::Active {
                sender: canvas_sender,
                canvas_id,
                uploaded_shapes: FxHashSet::default(),
            };
        }

        let SvgGpuState::Active {
            sender,
            canvas_id,
            uploaded_shapes,
        } = &mut *state
        else {
            return None;
        };

        let mut new_shapes = Vec::new();
        for (shape_idx, fill_rule_u8) in shapes_to_encode {
            let shape = &scene.shapes[shape_idx];
            let key = (shape.id.0, fill_rule_u8);
            if uploaded_shapes.insert(key) {
                new_shapes.push(encode_gpu_svg_shape(shape, fill_rule_u8));
            }
        }

        let gpu_scene = GpuSvgScene {
            viewport_size: scene.viewport_size,
            background: scene.background,
            new_shapes,
            items: gpu_items,
        };
        if sender
            .send((
                *canvas_id,
                CanvasCommand::RenderInlineSvg {
                    image_key,
                    target_size,
                    scene: gpu_scene,
                    canvas_epoch: rendering_epoch,
                },
            ))
            .is_err()
        {
            *state = SvgGpuState::Unprobed;
            return None;
        }
        Some(image_key)
    }
}

fn force_gpu_svg_env() -> bool {
    static FORCE: OnceLock<bool> = OnceLock::new();
    *FORCE.get_or_init(|| {
        std::env::var("ASTRALIS_FORCE_GPU_SVG")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

#[inline]
fn premultiply_rgba(rgba: [f32; 4]) -> [f32; 4] {
    let a = rgba[3].clamp(0.0, 1.0);
    [
        rgba[0].clamp(0.0, 1.0) * a,
        rgba[1].clamp(0.0, 1.0) * a,
        rgba[2].clamp(0.0, 1.0) * a,
        a,
    ]
}

fn encode_gpu_svg_shape(shape: &InlineSvgShape, fill_rule: u8) -> GpuSvgShape {
    let mut verbs = Vec::new();
    let mut coords = Vec::new();
    for seg in shape.path.segments() {
        match seg {
            TinyPathSegment::MoveTo(p) => {
                verbs.push(0);
                coords.extend_from_slice(&[p.x, p.y]);
            },
            TinyPathSegment::LineTo(p) => {
                verbs.push(1);
                coords.extend_from_slice(&[p.x, p.y]);
            },
            TinyPathSegment::QuadTo(p1, p) => {
                verbs.push(2);
                coords.extend_from_slice(&[p1.x, p1.y, p.x, p.y]);
            },
            TinyPathSegment::CubicTo(p1, p2, p) => {
                verbs.push(3);
                coords.extend_from_slice(&[p1.x, p1.y, p2.x, p2.y, p.x, p.y]);
            },
            TinyPathSegment::Close => verbs.push(4),
        }
    }
    let b = shape.bounds;
    GpuSvgShape {
        id: shape.id.0,
        fill_rule,
        bounds: [b.left(), b.top(), b.right(), b.bottom()],
        verbs,
        coords,
    }
}
