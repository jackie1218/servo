/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::Cell;
use std::fmt::Write as _;
use std::rc::Rc;

use atomic_refcell::AtomicRefCell;
use base64::Engine as _;
use cssparser::Parser;
use dom_struct::dom_struct;
use html5ever::{LocalName, Prefix, local_name, ns};
use js::context::{JSContext, NoGC};
use js::rust::HandleObject;
use layout_api::SVGElementData;
use servo_url::ServoUrl;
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
use xml5ever::serialize::TraversalScope;

use crate::dom::bindings::codegen::Bindings::DocumentBinding::DocumentMethods;
use crate::dom::bindings::codegen::Bindings::NodeBinding::NodeMethods;
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{DomRoot, LayoutDom};
use crate::dom::bindings::str::DOMString;
use crate::dom::console::Console;
use crate::dom::document::Document;
use crate::dom::element::attributes::storage::AttrRef;
use crate::dom::element::{AttributeMutation, Element};
use crate::dom::iterators::ShadowIncluding;
use crate::dom::node::virtualmethods::VirtualMethods;
use crate::dom::node::{
    ChildrenMutation, CloneChildrenFlag, Node, NodeDamage, NodeTraits, UnbindContext,
};
use crate::dom::svg::svggraphicselement::SVGGraphicsElement;

fn format_svg_color(color: &AbsoluteColor) -> String {
    let srgb = color.to_color_space(ColorSpace::Srgb);
    let r = (srgb.components.0.clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (srgb.components.1.clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (srgb.components.2.clamp(0.0, 1.0) * 255.0).round() as u8;
    let a = (srgb.alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    if a == 255 {
        format!("#{r:02x}{g:02x}{b:02x}")
    } else {
        format!("#{r:02x}{g:02x}{b:02x}{a:02x}")
    }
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
            let resolved = format_svg_color(&color.resolve_to_absolute(current_color));
            let _ = write!(out, " {resolved}");
        },
    }
    Some(out)
}

fn format_svg_opacity(opacity: &SVGOpacity<f32>) -> String {
    match opacity {
        SVGOpacity::Opacity(value) => format!("{value}"),
        SVGOpacity::ContextFillOpacity => "context-fill-opacity".to_string(),
        SVGOpacity::ContextStrokeOpacity => "context-stroke-opacity".to_string(),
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

#[dom_struct]
pub(crate) struct SVGSVGElement {
    svggraphicselement: SVGGraphicsElement,
    #[no_trace]
    uuid: Uuid,
    viewbox_ratio: Cell<Option<f32>>,
    // The XML source of subtree rooted at this SVG element, serialized into
    // a base64 encoded `data:` url. This is cached to avoid recomputation
    // on each layout and must be invalidated when the subtree changes.
    #[no_trace]
    cached_serialized_data_url: AtomicRefCell<Option<Result<ServoUrl, ()>>>,
}

impl SVGSVGElement {
    fn new_inherited(
        local_name: LocalName,
        prefix: Option<Prefix>,
        document: &Document,
    ) -> SVGSVGElement {
        SVGSVGElement {
            svggraphicselement: SVGGraphicsElement::new_inherited(local_name, prefix, document),
            uuid: Uuid::new_v4(),
            viewbox_ratio: Default::default(),
            cached_serialized_data_url: Default::default(),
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

    /// Serialize the SVG subtree into a base64 `data:image/svg+xml` URL and cache it.
    /// Returns `true` if the cached URL changed and layout needs to be dirtied.
    pub(crate) fn serialize_and_cache_subtree(&self, cx: &mut js::context::JSContext) -> bool {
        let document_fragment = self.owner_document().CreateDocumentFragment(cx);
        let cloned_node = Node::clone(
            cx,
            self.upcast(),
            None,
            CloneChildrenFlag::CloneChildren,
            None,
        );
        if document_fragment
            .upcast::<Node>()
            .AppendChild(cx, &cloned_node)
            .is_err()
        {
            error!("Unable to clone SVG tree");
            *self.cached_serialized_data_url.borrow_mut() = Some(Err(()));
            return false;
        }

        // Propagate Stylo's computed CSS SVG styles (including inherited `fill`, `stroke`,
        // `color`, custom properties, and stylesheet rules) into the standalone cloned tree
        // before `<use>` targets are appended.
        Self::apply_computed_styles_recursive(cx, self.upcast(), &cloned_node, true, None);

        self.process_use_elements(cx, &cloned_node);

        // If any descendant uses `xlink:*` attributes (common in HTML5 inline SVGs without
        // an explicit `xmlns:xlink` declaration), add `xmlns:xlink` on the cloned root so
        // strict XML parsing in `usvg` succeeds.
        Self::ensure_xlink_namespace_if_needed(cx, &cloned_node);

        let Ok(xml_source) = cloned_node.xml_serialize(TraversalScope::IncludeNode) else {
            *self.cached_serialized_data_url.borrow_mut() = Some(Err(()));
            return false;
        };

        let xml_source: String = xml_source.into();
        let base64_encoded_source = base64::engine::general_purpose::STANDARD.encode(xml_source);
        let data_url = format!("data:image/svg+xml;base64,{base64_encoded_source}");
        match ServoUrl::parse(&data_url) {
            Ok(url) => {
                let is_unchanged = matches!(
                    &*self.cached_serialized_data_url.borrow(),
                    Some(Ok(existing)) if *existing == url
                );
                if is_unchanged {
                    return false;
                }
                self.evict_cached_image_entries();
                *self.cached_serialized_data_url.borrow_mut() = Some(Ok(url));
                true
            },
            Err(error) => {
                error!("Unable to parse serialized SVG data url: {error}");
                false
            },
        }
    }

    fn apply_computed_styles_recursive(
        cx: &mut JSContext,
        orig_node: &Node,
        cloned_node: &Node,
        is_root_svg: bool,
        parent_style: Option<&ComputedValues>,
    ) {
        let mut current_style = None;
        if let (Some(orig_el), Some(cloned_el)) = (
            orig_node.downcast::<Element>(),
            cloned_node.downcast::<Element>(),
        ) && orig_el.namespace() == &ns!(svg)
        {
            if let Some(style) = orig_el.style_without_reflow() {
                Self::apply_computed_style_to_cloned_element(
                    cx,
                    orig_el,
                    cloned_el,
                    &style,
                    is_root_svg,
                    parent_style,
                );
                current_style = Some(style);
            }
        }

        let next_parent = current_style.as_deref().or(parent_style);
        for (orig_child, cloned_child) in orig_node.children().zip(cloned_node.children()) {
            Self::apply_computed_styles_recursive(cx, &orig_child, &cloned_child, false, next_parent);
        }
    }

    fn apply_computed_style_to_cloned_element(
        cx: &mut JSContext,
        orig_el: &Element,
        cloned_el: &Element,
        style: &ComputedValues,
        is_root_svg: bool,
        parent_style: Option<&ComputedValues>,
    ) {
        let mut decls = String::new();
        let has_inline_style = orig_el.has_attribute(&local_name!("style"));
        let current_color = style.slow_clone_color();
        let parent_color = parent_style.map(|p| p.slow_clone_color());
        let inherited = style.get_inherited_svg();
        let parent_inherited = parent_style.map(|p| p.get_inherited_svg());

        // `color`
        let is_symbol_without_explicit_color = orig_el.local_name() == &local_name!("symbol") &&
            !has_inline_style &&
            !orig_el.has_attribute(&local_name!("color"));
        let emit_color = !is_symbol_without_explicit_color &&
            match parent_color {
                Some(ref p) => {
                    *p != current_color ||
                        has_inline_style ||
                        orig_el.has_attribute(&local_name!("color"))
                },
                None => {
                    current_color != AbsoluteColor::BLACK ||
                        has_inline_style ||
                        orig_el.has_attribute(&local_name!("color"))
                },
            };
        if emit_color {
            let _ = write!(decls, "color:{};", format_svg_color(&current_color));
        }

        // `fill`
        let fill_str = format_svg_paint(&inherited.fill, &current_color);
        let parent_fill_str = parent_inherited
            .zip(parent_color.as_ref())
            .and_then(|(p_inh, p_col)| format_svg_paint(&p_inh.fill, p_col));
        let emit_fill = match (&fill_str, &parent_fill_str) {
            (Some(f), Some(pf)) => f != pf || has_inline_style || orig_el.has_attribute(&local_name!("fill")),
            (Some(f), None) => f != "#000000" || has_inline_style || orig_el.has_attribute(&local_name!("fill")),
            _ => false,
        };
        if emit_fill && let Some(ref f) = fill_str {
            let _ = write!(decls, "fill:{f};");
        }

        // `fill-opacity`
        let emit_fill_opacity = match parent_inherited {
            Some(p) => p.fill_opacity != inherited.fill_opacity || has_inline_style || orig_el.has_attribute(&local_name!("fill-opacity")),
            None => inherited.fill_opacity != SVGOpacity::Opacity(1.0) || has_inline_style || orig_el.has_attribute(&local_name!("fill-opacity")),
        };
        if emit_fill_opacity {
            let _ = write!(decls, "fill-opacity:{};", format_svg_opacity(&inherited.fill_opacity));
        }

        // `fill-rule`
        let emit_fill_rule = match parent_inherited {
            Some(p) => p.fill_rule != inherited.fill_rule || has_inline_style || orig_el.has_attribute(&local_name!("fill-rule")),
            None => inherited.fill_rule != Default::default() || has_inline_style || orig_el.has_attribute(&local_name!("fill-rule")),
        };
        if emit_fill_rule {
            let _ = write!(decls, "fill-rule:{};", inherited.fill_rule.to_css_string());
        }

        // `clip-rule`
        let emit_clip_rule = match parent_inherited {
            Some(p) => p.clip_rule != inherited.clip_rule || has_inline_style || orig_el.has_attribute(&local_name!("clip-rule")),
            None => inherited.clip_rule != Default::default() || has_inline_style || orig_el.has_attribute(&local_name!("clip-rule")),
        };
        if emit_clip_rule {
            let _ = write!(decls, "clip-rule:{};", inherited.clip_rule.to_css_string());
        }

        // `stroke`
        let stroke_str = format_svg_paint(&inherited.stroke, &current_color);
        let parent_stroke_str = parent_inherited
            .zip(parent_color.as_ref())
            .and_then(|(p_inh, p_col)| format_svg_paint(&p_inh.stroke, p_col));
        let emit_stroke = match (&stroke_str, &parent_stroke_str) {
            (Some(s), Some(ps)) => s != ps || has_inline_style || orig_el.has_attribute(&local_name!("stroke")),
            (Some(s), None) => s != "none" || has_inline_style || orig_el.has_attribute(&local_name!("stroke")),
            _ => false,
        };
        if emit_stroke && let Some(ref s) = stroke_str {
            let _ = write!(decls, "stroke:{s};");
        }

        // `stroke-opacity`
        let emit_stroke_opacity = match parent_inherited {
            Some(p) => p.stroke_opacity != inherited.stroke_opacity || has_inline_style || orig_el.has_attribute(&local_name!("stroke-opacity")),
            None => inherited.stroke_opacity != SVGOpacity::Opacity(1.0) || has_inline_style || orig_el.has_attribute(&local_name!("stroke-opacity")),
        };
        if emit_stroke_opacity {
            let _ = write!(decls, "stroke-opacity:{};", format_svg_opacity(&inherited.stroke_opacity));
        }

        // `stroke-width`
        let emit_stroke_width = match parent_inherited {
            Some(p) => p.stroke_width != inherited.stroke_width || has_inline_style || orig_el.has_attribute(&local_name!("stroke-width")),
            None => inherited.stroke_width != style::values::computed::SVGWidth::one() || has_inline_style || orig_el.has_attribute(&local_name!("stroke-width")),
        };
        if emit_stroke_width {
            let _ = write!(decls, "stroke-width:{};", inherited.stroke_width.to_css_string());
        }

        // `stroke-linecap`, `stroke-linejoin`, `stroke-miterlimit`
        let emit_linecap = match parent_inherited {
            Some(p) => p.stroke_linecap != inherited.stroke_linecap,
            None => inherited.stroke_linecap != style::values::computed::StrokeLinecap::Butt,
        };
        if emit_linecap {
            let _ = write!(decls, "stroke-linecap:{};", inherited.stroke_linecap.to_css_string());
        }
        let emit_linejoin = match parent_inherited {
            Some(p) => p.stroke_linejoin != inherited.stroke_linejoin,
            None => inherited.stroke_linejoin != style::values::computed::StrokeLinejoin::Miter,
        };
        if emit_linejoin {
            let _ = write!(decls, "stroke-linejoin:{};", inherited.stroke_linejoin.to_css_string());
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
            None => !matches!(&inherited.stroke_dasharray, SVGStrokeDashArray::Values(v) if v.is_empty()),
        };
        if emit_dasharray {
            let _ = write!(decls, "stroke-dasharray:{};", inherited.stroke_dasharray.to_css_string());
        }
        let emit_dashoffset = match parent_inherited {
            Some(p) => p.stroke_dashoffset != inherited.stroke_dashoffset,
            None => inherited.stroke_dashoffset != style::values::computed::SVGLength::zero(),
        };
        if emit_dashoffset {
            let _ = write!(decls, "stroke-dashoffset:{};", inherited.stroke_dashoffset.to_css_string());
        }

        // `paint-order`
        let emit_paint_order = match parent_inherited {
            Some(p) => {
                p.paint_order != inherited.paint_order ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("paint-order"))
            },
            None => {
                inherited.paint_order != SVGPaintOrder::normal() ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("paint-order"))
            },
        };
        if emit_paint_order {
            let _ = write!(decls, "paint-order:{};", inherited.paint_order.to_css_string());
        }

        // Font & text properties (guarded by `is_root_svg` for root defaults so cross-SVG `<use>`
        // clones with `is_root_svg = false, parent_style = None` do not stamp host-body defaults).
        let font = style.get_font();
        let parent_font = parent_style.map(|p| p.get_font());

        // `font-family`
        let emit_font_family = is_root_svg ||
            has_inline_style ||
            orig_el.has_attribute(&local_name!("font-family")) ||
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
            has_inline_style ||
            orig_el.has_attribute(&local_name!("font-size")) ||
            parent_font_size_px.is_some_and(|ppx| (ppx - font_size_px).abs() > f32::EPSILON);
        if emit_font_size && font_size_px.is_finite() && font_size_px >= 0.0 {
            let _ = write!(decls, "font-size:{font_size_px}px;");
        }

        // `font-weight`
        let emit_font_weight = match parent_font {
            Some(pf) => {
                pf.font_weight != font.font_weight ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("font-weight"))
            },
            None => {
                (is_root_svg && font.font_weight != FontWeight::NORMAL) ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("font-weight"))
            },
        };
        if emit_font_weight {
            let _ = write!(decls, "font-weight:{};", font.font_weight.value());
        }

        // `font-style`
        let font_style_str = format_svg_font_style(font.font_style);
        let emit_font_style = match parent_font {
            Some(pf) => {
                format_svg_font_style(pf.font_style) != font_style_str ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("font-style"))
            },
            None => {
                (is_root_svg && font.font_style != FontStyle::NORMAL) ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("font-style"))
            },
        };
        if emit_font_style {
            let _ = write!(decls, "font-style:{font_style_str};");
        }

        // `font-stretch` (Stylo `font_width` mapped to usvg keywords)
        let font_stretch_str = format_svg_font_stretch(font.font_width);
        let emit_font_stretch = match parent_font {
            Some(pf) => {
                format_svg_font_stretch(pf.font_width) != font_stretch_str ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("font-stretch"))
            },
            None => {
                (is_root_svg && font_stretch_str != "normal") ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("font-stretch"))
            },
        };
        if emit_font_stretch {
            let _ = write!(decls, "font-stretch:{font_stretch_str};");
        }

        // `dominant-baseline`
        let dominant_baseline = style.get_inherited_box().dominant_baseline;
        let parent_dominant_baseline =
            parent_style.map(|p| p.get_inherited_box().dominant_baseline);
        let emit_dominant_baseline = match parent_dominant_baseline {
            Some(pb) => {
                pb != dominant_baseline ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("dominant-baseline"))
            },
            None => {
                dominant_baseline != DominantBaseline::Auto ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("dominant-baseline"))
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
        let emit_text_anchor = match parent_inherited {
            Some(p) => {
                p.text_anchor != inherited.text_anchor ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("text-anchor"))
            },
            None => {
                inherited.text_anchor != TextAnchor::Start ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("text-anchor"))
            },
        };
        if emit_text_anchor {
            let _ = write!(decls, "text-anchor:{};", inherited.text_anchor.to_css_string());
        }

        // `letter-spacing` & `word-spacing`
        let inherited_text = style.get_inherited_text();
        let parent_inherited_text = parent_style.map(|p| p.get_inherited_text());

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
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("letter-spacing"))
            },
            None => {
                (is_root_svg && letter_spacing_px.abs() > f32::EPSILON) ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("letter-spacing"))
            },
        };
        if emit_letter_spacing && letter_spacing_px.is_finite() {
            let _ = write!(decls, "letter-spacing:{letter_spacing_px}px;");
        }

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
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("word-spacing"))
            },
            None => {
                (is_root_svg && word_spacing_px.abs() > f32::EPSILON) ||
                    has_inline_style ||
                    orig_el.has_attribute(&local_name!("word-spacing"))
            },
        };
        if emit_word_spacing && word_spacing_px.is_finite() {
            let _ = write!(decls, "word-spacing:{word_spacing_px}px;");
        }

        if is_root_svg {
            // If the root `<svg>` has no `viewBox` and gets its size from CSS `width`/`height`
            // (e.g. `<svg class="icon"><use href="#id"/></svg>`), propagate definite computed
            // pixel dimensions onto the cloned root so `usvg` resolves percentage `<use>`/`<symbol>`
            // viewports against the CSS box instead of its 100x100 default size.
            let has_viewbox = orig_el
                .attrs()
                .borrow()
                .iter()
                .any(|attr| attr.namespace() == &ns!() && attr.local_name() == &local_name!("viewBox"));
            if !has_viewbox {
                let position = style.get_position();
                if !orig_el.has_attribute(&local_name!("width")) &&
                    let GenericSize::LengthPercentage(ref lp) = position.width &&
                    let UnpackedLengthPercentage::Length(len) = lp.0.unpack() &&
                    len.px().is_finite() &&
                    len.px() > 0.0
                {
                    cloned_el.set_attribute(
                        cx,
                        &local_name!("width"),
                        AttrValue::String(format!("{}", len.px())),
                    );
                }
                if !orig_el.has_attribute(&local_name!("height")) &&
                    let GenericSize::LengthPercentage(ref lp) = position.height &&
                    let UnpackedLengthPercentage::Length(len) = lp.0.unpack() &&
                    len.px().is_finite() &&
                    len.px() > 0.0
                {
                    cloned_el.set_attribute(
                        cx,
                        &local_name!("height"),
                        AttrValue::String(format!("{}", len.px())),
                    );
                }
            }
            // Servo's outer display list already applies CSS `opacity` on the root `<svg>`
            // fragment; avoid double-applying an inline `opacity` inside `usvg`.
            if has_inline_style || orig_el.has_attribute(&local_name!("opacity")) {
                decls.push_str("opacity:1;");
            }
        } else {
            if style.get_box().display.is_none() {
                decls.push_str("display:none;");
            } else if has_inline_style || orig_el.has_attribute(&local_name!("display")) {
                decls.push_str("display:inline;");
            }
            let opacity = style.get_effects().opacity;
            if (opacity - 1.0).abs() > f32::EPSILON || has_inline_style || orig_el.has_attribute(&local_name!("opacity")) {
                let _ = write!(decls, "opacity:{opacity};");
            }
            let visibility = style.get_inherited_box().visibility;
            let parent_visibility = parent_style.map(|p| p.get_inherited_box().visibility);
            if parent_visibility.map_or(visibility != Visibility::Visible, |pv| pv != visibility) {
                let _ = write!(decls, "visibility:{};", visibility.to_css_string());
            }
            if orig_el.local_name() == &local_name!("stop") {
                let svg = style.get_svg();
                let stop_color = format_svg_color(&svg.stop_color.resolve_to_absolute(&current_color));
                let _ = write!(decls, "stop-color:{stop_color};stop-opacity:{};", svg.stop_opacity);
            }
        }

        if !decls.is_empty() {
            let existing = cloned_el.get_string_attribute(&local_name!("style"));
            let merged = if existing.is_empty() {
                decls
            } else {
                let existing_view = existing.str();
                let trimmed: &str = &existing_view;
                if trimmed.trim_end().ends_with(';') {
                    format!("{trimmed}{decls}")
                } else {
                    format!("{trimmed};{decls}")
                }
            };
            cloned_el.set_attribute(cx, &local_name!("style"), AttrValue::String(merged));
        }
    }

    fn ensure_xlink_namespace_if_needed(cx: &mut JSContext, root_node: &Node) {
        let Some(root_el) = root_node.downcast::<Element>() else {
            return;
        };
        let has_xlink_ns = root_el.attrs().borrow().iter().any(|attr| {
            attr.namespace() == &ns!(xmlns) && attr.local_name() == &local_name!("xlink")
        });
        if has_xlink_ns {
            return;
        }
        let uses_xlink = root_node.traverse_preorder(ShadowIncluding::No).any(|node| {
            node.downcast::<Element>().is_some_and(|el| {
                el.attrs()
                    .borrow()
                    .iter()
                    .any(|attr| attr.namespace() == &ns!(xlink))
            })
        });
        if uses_xlink {
            root_el.set_attribute_with_namespace(
                cx,
                local_name!("xlink"),
                AttrValue::String("http://www.w3.org/1999/xlink".to_string()),
                LocalName::from("xmlns:xlink"),
                ns!(xmlns),
                Some(Prefix::from("xmlns")),
            );
        }
    }

    fn process_use_elements(&self, cx: &mut JSContext, root_node: &Node) {
        for node in root_node.traverse_preorder(ShadowIncluding::No) {
            if let Some(element) = node.downcast::<Element>() &&
                element.local_name() == &local_name!("use")
            {
                self.process_single_use_element(cx, element, root_node)
            }
        }
    }

    fn process_single_use_element(
        &self,
        cx: &mut JSContext,
        use_element: &Element,
        root_node: &Node,
    ) {
        let href = {
            let direct = use_element.get_string_attribute(&local_name!("href"));
            if !direct.is_empty() {
                direct
            } else {
                use_element
                    .get_attribute_string_value_with_namespace(&ns!(xlink), &local_name!("href"))
                    .map(DOMString::from)
                    .unwrap_or_default()
            }
        };
        let Some(id_string) = href.str().strip_prefix("#").map(DOMString::from) else {
            return;
        };

        let document = self.upcast::<Node>().owner_doc();
        let Some(referenced_element) = document.GetElementById(cx, id_string) else {
            return;
        };
        let referenced_node = referenced_element.upcast::<Node>();

        // Don't use this node if it doesn't have an `<svg>` ancestor.
        if !referenced_node
            .inclusive_ancestors_unrooted(cx.no_gc(), ShadowIncluding::No)
            .any(|ancestor| ancestor.is::<SVGSVGElement>())
        {
            return;
        };

        // Don't use this node if it already exists within the same `<svg>` element.
        if referenced_node
            .inclusive_ancestors_unrooted(cx.no_gc(), ShadowIncluding::No)
            .any(|ancestor| *ancestor == self.upcast())
        {
            return;
        };

        let cloned_node = Node::clone(
            cx,
            referenced_node,
            None,
            CloneChildrenFlag::CloneChildren,
            None,
        );
        Self::apply_computed_styles_recursive(cx, referenced_node, &cloned_node, false, None);
        let _ = root_node.AppendChild(cx, &cloned_node);
    }

    fn evict_cached_image_entries(&self) {
        let owner_window = self.owner_window();
        owner_window
            .image_cache()
            .evict_rasterized_image(&self.uuid);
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
        self.evict_cached_image_entries();
        *self.cached_serialized_data_url.borrow_mut() = None;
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

impl<'dom> LayoutDom<'dom, SVGSVGElement> {
    pub(crate) fn data(self) -> SVGElementData<'dom> {
        let svg_id = self.unsafe_get().uuid;
        let element = self.upcast::<Element>();
        let width = element.get_attr_for_layout(&ns!(), &local_name!("width"));
        let height = element.get_attr_for_layout(&ns!(), &local_name!("height"));
        let view_box_ratio = self.unsafe_get().viewbox_ratio.get();
        SVGElementData {
            source: self
                .unsafe_get()
                .cached_serialized_data_url
                .borrow()
                .clone(),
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

        if attr.local_name() == &local_name!("viewBox") {
            let ratio = match mutation {
                AttributeMutation::Set(_) => {
                    let value = DOMString::from(&**attr.value());
                    self.ratio_from_view_box(Some(&value))
                },
                AttributeMutation::Removed => None,
            };
            self.viewbox_ratio.set(ratio);
        }

        self.invalidate_cached_serialized_subtree_and_rasterization_result(cx.no_gc());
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

        self.invalidate_cached_serialized_subtree_and_rasterization_result(cx.no_gc());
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
