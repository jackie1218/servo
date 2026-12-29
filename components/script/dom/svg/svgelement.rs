/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::rc::Rc;

use dom_struct::dom_struct;
use html5ever::{LocalName, Prefix, local_name, ns};
use js::context::{JSContext, NoGC};
use js::rust::HandleObject;
use script_bindings::str::DOMString;
use style::parser::ParserContext;
use style::properties::{PropertyDeclaration, longhands};
use style::stylesheets::{CssRuleType, Origin, UrlExtraData};
use style::values::generics::NonNegative;
use style::values::specified;
use style_traits::ParsingMode;
use stylo_dom::ElementState;

use crate::dom::bindings::codegen::Bindings::HTMLOrSVGOrMathMLElementBinding::FocusOptions;
use crate::dom::bindings::codegen::Bindings::SVGElementBinding::SVGElementMethods;
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::root::{Dom, DomRoot, LayoutDom, MutNullableDom};
use crate::dom::css::cssstyledeclaration::{CSSModificationAccess, CSSStyleOwner};
use crate::dom::css::cssstyleproperties::CSSStyleProperties;
use crate::dom::document::Document;
use crate::dom::domstringmap::DOMStringMap;
use crate::dom::element::attributes::storage::AttrRef;
use crate::dom::element::{AttributeMutation, Element};
use crate::dom::node::focus::FocusTrigger;
use crate::dom::node::virtualmethods::VirtualMethods;
use crate::dom::node::{Node, NodeTraits};
use crate::dom::svg::svgcircleelement::SVGCircleElement;
use crate::dom::svg::svgellipseelement::SVGEllipseElement;
use crate::dom::svg::svgimageelement::SVGImageElement;
use crate::dom::svg::svgpathelement::SVGPathElement;
use crate::dom::svg::svgrectelement::SVGRectElement;
use crate::dom::svg::svgsvgelement::SVGSVGElement;

#[dom_struct]
pub(crate) struct SVGElement {
    element: Element,
    style_decl: MutNullableDom<CSSStyleProperties>,
    dataset: MutNullableDom<DOMStringMap>,
}

impl SVGElement {
    fn new_inherited(
        tag_name: LocalName,
        prefix: Option<Prefix>,
        document: &Document,
    ) -> SVGElement {
        SVGElement::new_inherited_with_state(ElementState::empty(), tag_name, prefix, document)
    }

    pub(crate) fn new_inherited_with_state(
        state: ElementState,
        tag_name: LocalName,
        prefix: Option<Prefix>,
        document: &Document,
    ) -> SVGElement {
        SVGElement {
            element: Element::new_inherited_with_state(state, tag_name, ns!(svg), prefix, document),
            style_decl: Default::default(),
            dataset: Default::default(),
        }
    }

    pub(crate) fn new(
        cx: &mut js::context::JSContext,
        tag_name: LocalName,
        prefix: Option<Prefix>,
        document: &Document,
        proto: Option<HandleObject>,
    ) -> DomRoot<SVGElement> {
        Node::reflect_weak_referenceable_node_with_proto(
            cx,
            Rc::new(SVGElement::new_inherited(tag_name, prefix, document)),
            document,
            proto,
        )
    }

    fn as_element(&self) -> &Element {
        self.upcast::<Element>()
    }
}

impl VirtualMethods for SVGElement {
    fn super_type(&self) -> Option<&dyn VirtualMethods> {
        Some(self.as_element() as &dyn VirtualMethods)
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
        let element = self.as_element();
        if let (&local_name!("nonce"), mutation) = (attr.local_name(), mutation) {
            match mutation {
                AttributeMutation::Set(_) => {
                    let nonce = &**attr.value();
                    element.update_nonce_internal_slot(nonce.to_owned(), cx.no_gc());
                },
                AttributeMutation::Removed => {
                    element.update_nonce_internal_slot(String::new(), cx.no_gc());
                },
            }
        }
    }

    fn attribute_affects_presentational_hints(&self, attr: AttrRef<'_>) -> bool {
        matches!(
            attr.local_name(),
            &local_name!("color") |
                &local_name!("fill") |
                &local_name!("fill-opacity") |
                &local_name!("fill-rule") |
                &local_name!("clip-rule") |
                &local_name!("stroke") |
                &local_name!("stroke-width") |
                &local_name!("stroke-linecap") |
                &local_name!("stroke-linejoin") |
                &local_name!("stroke-dasharray") |
                &local_name!("stroke-dashoffset") |
                &local_name!("stroke-miterlimit") |
                &local_name!("stroke-opacity") |
                &local_name!("stop-color") |
                &local_name!("stop-opacity") |
                &local_name!("paint-order") |
                &local_name!("font-family") |
                &local_name!("font-size") |
                &local_name!("font-weight") |
                &local_name!("font-style") |
                &local_name!("font-stretch") |
                &local_name!("dominant-baseline") |
                &local_name!("text-anchor") |
                &local_name!("letter-spacing") |
                &local_name!("word-spacing") |
                &local_name!("display") |
                &local_name!("visibility") |
                &local_name!("opacity") |
                &local_name!("cx") |
                &local_name!("cy") |
                &local_name!("r") |
                &local_name!("rx") |
                &local_name!("ry") |
                &local_name!("x") |
                &local_name!("y") |
                &local_name!("width") |
                &local_name!("height") |
                &local_name!("d")
        ) || self
            .super_type()
            .unwrap()
            .attribute_affects_presentational_hints(attr)
    }
}

impl SVGElementMethods<crate::DomTypeHolder> for SVGElement {
    /// <https://html.spec.whatwg.org/multipage/#the-style-attribute>
    fn Style(&self, cx: &mut JSContext) -> DomRoot<CSSStyleProperties> {
        self.style_decl.or_init(|| {
            let global = self.owner_window();
            CSSStyleProperties::new(
                cx,
                &global,
                CSSStyleOwner::Element(Dom::from_ref(self.upcast())),
                None,
                CSSModificationAccess::ReadWrite,
            )
        })
    }

    // https://html.spec.whatwg.org/multipage/#globaleventhandlers
    global_event_handlers!();

    /// <https://html.spec.whatwg.org/multipage/#dom-dataset>
    fn Dataset(&self, cx: &mut JSContext) -> DomRoot<DOMStringMap> {
        self.dataset
            .or_init(|| DOMStringMap::new(cx, self.upcast()))
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-noncedelement-nonce>
    fn Nonce(&self) -> DOMString {
        self.as_element().nonce_value().into()
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGElement__ownerSVGElement>
    fn GetOwnerSVGElement(&self, no_gc: &NoGC) -> Option<DomRoot<SVGSVGElement>> {
        let mut ancestor = self
            .upcast::<Node>()
            .parent_in_flat_tree(no_gc)
            .into_parent();
        while let Some(node) = ancestor {
            let element = node.downcast::<Element>()?;
            if element.namespace() != &ns!(svg) ||
                element.local_name() == &local_name!("foreignObject")
            {
                return None;
            }
            if let Some(svg) = node.downcast::<SVGSVGElement>() {
                return Some(DomRoot::from_ref(svg));
            }
            ancestor = node.parent_in_flat_tree(no_gc).into_parent();
        }
        None
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-noncedelement-nonce>
    fn SetNonce(&self, cx: &mut JSContext, value: DOMString) {
        self.as_element()
            .update_nonce_internal_slot(String::from(value), cx.no_gc())
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-fe-autofocus>
    fn Autofocus(&self) -> bool {
        self.element.has_attribute(&local_name!("autofocus"))
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-fe-autofocus>
    fn SetAutofocus(&self, cx: &mut JSContext, autofocus: bool) {
        self.element
            .set_bool_attribute(cx, &local_name!("autofocus"), autofocus);
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-focus>
    fn Focus(&self, cx: &mut js::context::JSContext, options: &FocusOptions) {
        self.upcast::<Element>()
            .focus(cx, options, FocusTrigger::Script);
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-blur>
    fn Blur(&self, cx: &mut js::context::JSContext) {
        self.upcast::<Element>().blur(cx);
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-tabindex>
    fn TabIndex(&self) -> i32 {
        self.element.tab_index()
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-tabindex>
    fn SetTabIndex(&self, cx: &mut JSContext, tab_index: i32) {
        self.element
            .set_attribute(cx, &local_name!("tabindex"), tab_index.into());
    }
}

impl<'dom> LayoutDom<'dom, SVGElement> {
    pub(crate) fn synthesize_presentational_hints(
        self,
        document: LayoutDom<'dom, Document>,
        push: &mut impl FnMut(PropertyDeclaration),
    ) {
        let element = self.upcast::<Element>();
        let is_svg_root = element.is::<SVGSVGElement>();
        let is_circle = !is_svg_root && element.downcast::<SVGCircleElement>().is_some();
        let is_ellipse = !is_svg_root && !is_circle && element.downcast::<SVGEllipseElement>().is_some();
        let is_rect = !is_svg_root && !is_circle && !is_ellipse && element.downcast::<SVGRectElement>().is_some();
        let is_image = !is_svg_root && !is_circle && !is_ellipse && !is_rect && element.downcast::<SVGImageElement>().is_some();
        let is_path = !is_svg_root && !is_circle && !is_ellipse && !is_rect && !is_image && element.downcast::<SVGPathElement>().is_some();

        let mut url_data_slot: Option<UrlExtraData> = None;
        let quirks_mode = document.quirks_mode();

        element.each_null_ns_attr_for_layout(|local_name, attr_val| {
            let name = local_name.as_ref();

            if is_svg_root {
                match name {
                    "width" => {
                        if let Some(width) = attr_val.as_length_percentage() {
                            push(PropertyDeclaration::Width(
                                specified::Size::LengthPercentage(NonNegative(width.clone())),
                            ));
                        }
                        return;
                    },
                    "height" => {
                        if let Some(height) = attr_val.as_length_percentage() {
                            push(PropertyDeclaration::Height(
                                specified::Size::LengthPercentage(NonNegative(height.clone())),
                            ));
                        }
                        return;
                    },
                    _ => {},
                }
            }

            if is_path && name == "d" {
                let value: &str = attr_val;
                let url_data = url_data_slot
                    .get_or_insert_with(|| UrlExtraData(document.url_for_layout().get_arc()));
                let parser_context = ParserContext::new(
                    Origin::Author,
                    url_data,
                    Some(CssRuleType::Style),
                    ParsingMode::ALLOW_UNITLESS_LENGTH | ParsingMode::ALLOW_ALL_NUMERIC_VALUES,
                    quirks_mode,
                    Default::default(),
                    None,
                    None,
                    Default::default(),
                );
                if value.eq_ignore_ascii_case("none") {
                    let mut parser = cssparser::Parser::new(value);
                    if let Ok(property) =
                        parser.parse_entirely(|i| longhands::d::parse_declared(&parser_context, i))
                    {
                        push(property);
                    }
                } else {
                    let wrapped = format!("path(\"{}\")", value);
                    let mut parser = cssparser::Parser::new(&wrapped);
                    if let Ok(property) = parser.parse_entirely(|parse_input| {
                        longhands::d::parse_declared(&parser_context, parse_input)
                    }) {
                        push(property);
                    }
                }
                return;
            }

            type ParseFn = for<'i> fn(
                &ParserContext,
                &mut cssparser::Parser<'i>,
            ) -> Result<PropertyDeclaration, style_traits::ParseError>;

            let parse_fn: Option<ParseFn> = match name {
                "color" => Some(longhands::color::parse_declared),
                "fill" => Some(longhands::fill::parse_declared),
                "fill-opacity" => Some(longhands::fill_opacity::parse_declared),
                "fill-rule" => Some(longhands::fill_rule::parse_declared),
                "clip-rule" => Some(longhands::clip_rule::parse_declared),
                "stroke" => Some(longhands::stroke::parse_declared),
                "stroke-width" => Some(longhands::stroke_width::parse_declared),
                "stroke-linecap" => Some(longhands::stroke_linecap::parse_declared),
                "stroke-linejoin" => Some(longhands::stroke_linejoin::parse_declared),
                "stroke-dasharray" => Some(longhands::stroke_dasharray::parse_declared),
                "stroke-dashoffset" => Some(longhands::stroke_dashoffset::parse_declared),
                "stroke-miterlimit" => Some(longhands::stroke_miterlimit::parse_declared),
                "stroke-opacity" => Some(longhands::stroke_opacity::parse_declared),
                "stop-color" => Some(longhands::stop_color::parse_declared),
                "stop-opacity" => Some(longhands::stop_opacity::parse_declared),
                "paint-order" => Some(longhands::paint_order::parse_declared),
                "font-family" => Some(longhands::font_family::parse_declared),
                "font-size" => Some(longhands::font_size::parse_declared),
                "font-weight" => Some(longhands::font_weight::parse_declared),
                "font-style" => Some(longhands::font_style::parse_declared),
                "font-stretch" => Some(longhands::font_width::parse_declared),
                "dominant-baseline" => Some(longhands::dominant_baseline::parse_declared),
                "text-anchor" => Some(longhands::text_anchor::parse_declared),
                "letter-spacing" => Some(longhands::letter_spacing::parse_declared),
                "word-spacing" => Some(longhands::word_spacing::parse_declared),
                "display" => Some(longhands::display::parse_declared),
                "visibility" => Some(longhands::visibility::parse_declared),
                "opacity" => Some(longhands::opacity::parse_declared),
                "cx" if is_circle || is_ellipse => Some(longhands::cx::parse_declared),
                "cy" if is_circle || is_ellipse => Some(longhands::cy::parse_declared),
                "r" if is_circle => Some(longhands::r::parse_declared),
                "rx" if is_ellipse || is_rect => Some(longhands::rx::parse_declared),
                "ry" if is_ellipse || is_rect => Some(longhands::ry::parse_declared),
                "x" if is_rect || is_image => Some(longhands::x::parse_declared),
                "y" if is_rect || is_image => Some(longhands::y::parse_declared),
                "width" if is_rect || is_image => Some(longhands::width::parse_declared),
                "height" if is_rect || is_image => Some(longhands::height::parse_declared),
                _ => None,
            };

            let Some(parse) = parse_fn else {
                return;
            };

            let url_data = url_data_slot
                .get_or_insert_with(|| UrlExtraData(document.url_for_layout().get_arc()));
            let parser_context = ParserContext::new(
                Origin::Author,
                url_data,
                Some(CssRuleType::Style),
                ParsingMode::ALLOW_UNITLESS_LENGTH | ParsingMode::ALLOW_ALL_NUMERIC_VALUES,
                quirks_mode,
                Default::default(),
                None,
                None,
                Default::default(),
            );
            let value: &str = attr_val;
            let mut parser = cssparser::Parser::new(value);
            if let Ok(property) =
                parser.parse_entirely(|parse_input| parse(&parser_context, parse_input))
            {
                push(property);
            }
        });
    }
}
