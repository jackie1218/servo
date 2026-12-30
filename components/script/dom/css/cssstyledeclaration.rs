/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::RefCell;
use std::cmp::Ordering;
use std::sync::LazyLock;

use dom_struct::dom_struct;
use html5ever::local_name;
use js::context::{JSContext, NoGC};
use script_bindings::domstring::EncodedBytes;
use script_bindings::reflector::Reflector;
use servo_arc::Arc;
use servo_url::ServoUrl;
use style::OwnedSlice;
use style::attr::AttrValue;
use style::color::{AbsoluteColor, ColorFlags, ColorSpace};
use style::font_face::FontFaceRule;
use style::properties::{
    Importance, LonghandId, PropertyDeclaration, PropertyDeclarationBlock, PropertyDeclarationId,
    PropertyId, ShorthandId, SourcePropertyDeclaration, longhands, parse_one_declaration_into,
    parse_style_attribute,
};
use style::selector_parser::PseudoElement;
use style::shared_lock::Locked;
use style::stylesheets::{CssRuleType, CssRuleTypes, Origin, StylesheetInDocument, UrlExtraData};
use style::values::computed::ToComputedValue;
use style::values::generics::effects::GenericFilter;
use style::values::generics::transform::{GenericMatrix, GenericTransform};
use style::values::specified::angle::{Angle, AngleUnit, NoCalcAngle};
use style::values::specified::color::{Color as SpecifiedColor, ColorPropertyValue};
use style::values::specified::length::NoCalcLength;
use style::values::specified::percentage::NoCalcPercentage;
use style::values::specified::transform::{Transform, TransformOperation};
use style::values::specified::{
    Display, Length, LengthPercentage, NonNegativeLength, Number, Opacity,
};
use style_traits::{ParsingMode, ToCss};

use super::cssrule::CSSRule;
use crate::dom::bindings::codegen::Bindings::CSSStyleDeclarationBinding::CSSStyleDeclarationMethods;
use crate::dom::bindings::codegen::Bindings::WindowBinding::WindowMethods;
use crate::dom::bindings::error::{Error, ErrorResult, Fallible};
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::{BorrowedDOMString, DOMString};
use crate::dom::element::Element;
use crate::dom::htmloptgroupelement::HTMLOptGroupElement;
use crate::dom::htmloptionelement::HTMLOptionElement;
use crate::dom::node::{Node, NodeTraits};
use crate::dom::types::CSSFontFaceDescriptors;
use crate::dom::window::Window;

// http://dev.w3.org/csswg/cssom/#the-cssstyledeclaration-interface
#[dom_struct]
pub(crate) struct CSSStyleDeclaration {
    reflector_: Reflector,
    owner: CSSStyleOwner,
    /// Whether or not this is a read only style declaration. Read only declarations
    /// are used for `getComputedStyle`, while writable ones are used for the `style`
    /// accessors.
    readonly: bool,
    #[no_trace]
    pseudo: Option<PseudoElement>,
}

#[derive(JSTraceable, MallocSizeOf)]
#[cfg_attr(crown, crown::unrooted_must_root_lint::must_root)]
pub(crate) enum CSSStyleOwner {
    /// Used when calling `getComputedStyle()` with an invalid pseudo-element selector.
    /// See <https://drafts.csswg.org/cssom/#dom-window-getcomputedstyle>
    Null,
    Element(Dom<Element>),
    CSSRule(
        Dom<CSSRule>,
        #[ignore_malloc_size_of = "Stylo"]
        #[no_trace]
        RefCell<CSSPropertyDeclarationBlock>,
    ),
}

pub(crate) enum CSSPropertyDeclarationBlock {
    PropertyDeclarationBlock(Arc<Locked<PropertyDeclarationBlock>>),
    FontFaceRule(Arc<Locked<FontFaceRule>>),
}

pub(crate) enum CSSPropertyDeclarationBlockRef<'a> {
    PropertyDeclarationBlock(&'a PropertyDeclarationBlock),
    FontFaceRule(&'a FontFaceRule),
}

impl CSSStyleOwner {
    // Mutate the declaration block associated to this style owner, and
    // optionally indicate if it has changed (assumed to be true).
    fn mutate_associated_block<F, R>(&self, cx: &mut JSContext, f: F) -> R
    where
        F: FnOnce(&mut PropertyDeclarationBlock, &mut bool) -> R,
    {
        // TODO(emilio): This has some duplication just to avoid dummy clones.
        //
        // This is somewhat complex but the complexity is encapsulated.
        let mut changed = true;
        match *self {
            CSSStyleOwner::Null => unreachable!(
                "CSSStyleDeclaration should always be read-only when CSSStyleOwner is Null"
            ),
            CSSStyleOwner::Element(ref element) => {
                let preserve_existing = element.needs_preserved_style_attribute_after_change();
                let (attribute_pdb, result, can_finish_in_place) = {
                    let document = element.owner_document_unrooted(cx.no_gc());
                    let shared_lock = document.style_shared_author_lock();
                    let mut attribute_pdb =
                        element.style_attribute().safe_borrow_mut(cx.no_gc()).take();
                    let existed_uncloned = attribute_pdb.is_some() && !preserve_existing;

                    // When there are mutation observers, the old PDB and the new PDB need to
                    // co-exist so that both attribute values can be serialized and sent to
                    // the observer. In that case, first clone the block and mutate that instead
                    // of mutating the existing one.
                    if preserve_existing {
                        attribute_pdb = attribute_pdb.map(|attribute_pdb| {
                            let new_pdb = attribute_pdb.read_with(&shared_lock.read()).clone();
                            Arc::new(shared_lock.wrap(new_pdb))
                        });
                    }

                    if let Some(attribute_pdb) = attribute_pdb {
                        let mut guard = shared_lock.write();
                        let writable_pdb = attribute_pdb.write_with(&mut guard);
                        let result = f(writable_pdb, &mut changed);
                        (attribute_pdb, result, existed_uncloned)
                    } else {
                        let mut new_pdb = PropertyDeclarationBlock::new();
                        let result = f(&mut new_pdb, &mut changed);

                        changed = !new_pdb.declarations().is_empty();
                        if !changed {
                            return result;
                        }

                        (Arc::new(shared_lock.wrap(new_pdb)), result, false)
                    }
                };

                // If nothing changed, replace the unchanged PDB in the attribute and just
                // return. Note that there's no need to remove the attribute here if the
                // declaration block is empty (see
                // https://github.com/whatwg/html/issues/2306).
                if !changed {
                    *element.style_attribute().safe_borrow_mut(cx.no_gc()) = Some(attribute_pdb);
                    return result;
                }

                let attribute_pdb = if can_finish_in_place {
                    match element.try_finish_in_place_style_mutation(cx, attribute_pdb) {
                        Ok(()) => return result,
                        Err(pdb) => pdb,
                    }
                } else {
                    attribute_pdb
                };

                let shared_lock = element
                    .owner_document_unrooted(cx.no_gc())
                    .style_shared_author_lock()
                    .clone();
                element.set_attribute(
                    cx,
                    &local_name!("style"),
                    AttrValue::from_declaration(attribute_pdb, shared_lock),
                );
                result
            },
            CSSStyleOwner::CSSRule(ref rule, ref block) => {
                rule.parent_stylesheet().will_modify(cx.no_gc());
                let result = {
                    let CSSPropertyDeclarationBlock::PropertyDeclarationBlock(ref pdb) =
                        *block.borrow()
                    else {
                        unreachable!("CSSFontFaceDescriptor is currently read-only");
                    };
                    let mut guard = rule.shared_lock().write();
                    f(&mut *pdb.write_with(&mut guard), &mut changed)
                };
                if changed {
                    rule.parent_stylesheet().notify_invalidations(cx.no_gc());
                }
                result
            },
        }
    }

    fn with_block<F, R>(&self, f: F) -> R
    where
        F: FnOnce(CSSPropertyDeclarationBlockRef) -> R,
    {
        match *self {
            CSSStyleOwner::Null => {
                unreachable!("Should never call with_block for CSStyleOwner::Null")
            },
            CSSStyleOwner::Element(ref el) => match *el.style_attribute().borrow() {
                Some(ref pdb) => {
                    let document = el.owner_document();
                    let guard = document.style_shared_author_lock().read();
                    f(CSSPropertyDeclarationBlockRef::PropertyDeclarationBlock(
                        pdb.read_with(&guard),
                    ))
                },
                None => {
                    let pdb = PropertyDeclarationBlock::new();
                    f(CSSPropertyDeclarationBlockRef::PropertyDeclarationBlock(
                        &pdb,
                    ))
                },
            },
            CSSStyleOwner::CSSRule(ref rule, ref block) => match *block.borrow() {
                CSSPropertyDeclarationBlock::PropertyDeclarationBlock(ref pdb) => {
                    let guard = rule.shared_lock().read();
                    f(CSSPropertyDeclarationBlockRef::PropertyDeclarationBlock(
                        pdb.read_with(&guard),
                    ))
                },
                CSSPropertyDeclarationBlock::FontFaceRule(ref pdb) => {
                    let guard = rule.shared_lock().read();
                    f(CSSPropertyDeclarationBlockRef::FontFaceRule(
                        pdb.read_with(&guard),
                    ))
                },
            },
        }
    }

    fn window(&self) -> DomRoot<Window> {
        match *self {
            CSSStyleOwner::Null => {
                unreachable!("Should never try to access window of CSStyleOwner::Null")
            },
            CSSStyleOwner::Element(ref el) => el.owner_window(),
            CSSStyleOwner::CSSRule(ref rule, _) => DomRoot::from_ref(rule.global().as_window()),
        }
    }

    fn base_url(&self) -> ServoUrl {
        match *self {
            CSSStyleOwner::Null => {
                unreachable!("Should never try to access base URL of CSStyleOwner::Null")
            },
            CSSStyleOwner::Element(ref el) => el.owner_document().base_url(),
            CSSStyleOwner::CSSRule(ref rule, _) => ServoUrl::from({
                let guard = rule.shared_lock().read();
                rule.parent_stylesheet()
                    .style_stylesheet()
                    .contents(&guard)
                    .url_data
                    .0
                    .clone()
            }),
        }
    }
}

#[derive(MallocSizeOf, PartialEq)]
pub(crate) enum CSSModificationAccess {
    ReadWrite,
    Readonly,
}

fn remove_property(decls: &mut PropertyDeclarationBlock, id: &PropertyId) -> bool {
    let first_declaration = decls.first_declaration_to_remove(id);
    let first_declaration = match first_declaration {
        Some(i) => i,
        None => return false,
    };
    decls.remove_property(id, first_declaration);
    true
}

impl CSSStyleDeclaration {
    #[cfg_attr(crown, expect(crown::unrooted_must_root))]
    pub(crate) fn new_inherited(
        owner: CSSStyleOwner,
        pseudo: Option<PseudoElement>,
        modification_access: CSSModificationAccess,
    ) -> CSSStyleDeclaration {
        // If creating a CSSStyleDeclaration with CSSSStyleOwner::Null, this should always
        // be in read-only mode.
        assert!(
            !matches!(owner, CSSStyleOwner::Null) ||
                modification_access == CSSModificationAccess::Readonly
        );

        CSSStyleDeclaration {
            reflector_: Reflector::new(),
            owner,
            readonly: modification_access == CSSModificationAccess::Readonly,
            pseudo,
        }
    }

    fn is_empty(&self, no_gc: &NoGC) -> bool {
        match &self.owner {
            CSSStyleOwner::Null => true,
            CSSStyleOwner::Element(element) => {
                if !self.readonly {
                    return false;
                }
                let node = element.upcast::<Node>();
                if node.is_in_flat_tree(no_gc) {
                    return false;
                }
                // This is a workaround for https://github.com/servo/servo/issues/50248.
                // `<option>` and `<optgroup>` are always considered part of the tree
                // for `getComputedStyle` when they are connected.
                !node.is_connected() ||
                    (!node.is::<HTMLOptionElement>() && !node.is::<HTMLOptGroupElement>())
            },
            CSSStyleOwner::CSSRule(..) => false,
        }
    }

    pub(crate) fn update_property_declaration_block(&self, pdb: CSSPropertyDeclarationBlock) {
        if let CSSStyleOwner::CSSRule(_, block) = &self.owner {
            *block.borrow_mut() = pdb;
        } else {
            panic!("update_rule called on CSSStyleDeclaration with a Element owner");
        }
    }

    fn is_computed_style(&self) -> bool {
        self.readonly && !matches!(self.owner, CSSStyleOwner::CSSRule(..))
    }

    fn get_computed_style(&self, cx: &mut JSContext, property: PropertyId) -> DOMString {
        match self.owner {
            CSSStyleOwner::CSSRule(..) => {
                panic!("get_computed_style called on CSSStyleDeclaration with a CSSRule owner")
            },
            CSSStyleOwner::Element(ref element) => {
                if self.is_empty(cx.no_gc()) {
                    return DOMString::new();
                }
                let node = element.upcast::<Node>();
                let addr = node.to_trusted_node_address();
                node.owner_window()
                    .resolved_style_query(cx, addr, self.pseudo, property)
            },
            CSSStyleOwner::Null => DOMString::new(),
        }
    }

    pub(crate) fn get_property_value(&self, cx: &mut JSContext, id: PropertyId) -> DOMString {
        if matches!(self.owner, CSSStyleOwner::Null) {
            return DOMString::new();
        }

        if self.is_computed_style() {
            // Readonly style declarations are used for getComputedStyle.
            return self.get_computed_style(cx, id);
        }

        let mut string = String::new();

        self.owner.with_block(|pdb| {
            if let CSSPropertyDeclarationBlockRef::PropertyDeclarationBlock(pdb_inner) = pdb {
                pdb_inner
                    .property_value_to_css(&id, &mut string)
                    .expect("Must always be able to get property value")
            } else {
                unreachable!("CSSFontFaceDescriptor cannot be accessed via PropertyId")
            }
        });

        DOMString::from(string)
    }

    /// <https://drafts.csswg.org/cssom/#dom-cssstyledeclaration-setproperty>
    pub(crate) fn set_property(
        &self,
        cx: &mut JSContext,
        id: PropertyId,
        value: DOMString,
        priority: DOMString,
    ) -> ErrorResult {
        self.set_property_inner(cx, PotentiallyParsedPropertyId::Parsed(id), value, priority)
    }

    pub(crate) fn with_declaration_block<F, R>(&self, f: F) -> R
    where
        F: FnOnce(CSSPropertyDeclarationBlockRef) -> R,
    {
        self.owner.with_block(f)
    }

    fn rule_type(&self) -> CssRuleType {
        match &self.owner {
            CSSStyleOwner::CSSRule(rule, _)
                if CssRuleTypes::from(rule.rule_type()).allows_declarations() =>
            {
                rule.rule_type()
            },
            CSSStyleOwner::CSSRule(_, _) | CSSStyleOwner::Element(_) | CSSStyleOwner::Null => {
                CssRuleType::Style
            },
        }
    }
}

/// Calls `f` with a `&str` view of `s`, avoiding heap allocation when `s` is an
/// ASCII Latin1 JSString or already UTF-8.
#[inline]
#[expect(unsafe_code)]
fn with_domstring_str<R>(s: &DOMString, no_gc: &NoGC, f: impl FnOnce(&str) -> R) -> R {
    match s.encoded_bytes(no_gc) {
        EncodedBytes::Latin1(bytes) => {
            if bytes.1.is_ascii() {
                // SAFETY: All bytes are ASCII, so they are valid UTF-8.
                return f(unsafe { std::str::from_utf8_unchecked(&bytes.1) });
            }
        },
        EncodedBytes::Utf8(bytes) => {
            // SAFETY: `EncodedBytes::Utf8` guarantees valid UTF-8.
            return f(unsafe { std::str::from_utf8_unchecked(&bytes.1) });
        },
    }
    f(&s.str())
}

#[inline]
fn parse_common_display_keyword(value: &str) -> Option<Display> {
    let trimmed = value.trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0c'));
    if trimmed.eq_ignore_ascii_case("none") {
        Some(Display::None)
    } else if trimmed.eq_ignore_ascii_case("block") {
        Some(Display::Block)
    } else if trimmed.eq_ignore_ascii_case("inline") {
        Some(Display::Inline)
    } else if trimmed.eq_ignore_ascii_case("inline-block") {
        Some(Display::InlineBlock)
    } else if trimmed.eq_ignore_ascii_case("flex") {
        Some(Display::Flex)
    } else if trimmed.eq_ignore_ascii_case("inline-flex") {
        Some(Display::InlineFlex)
    } else if trimmed.eq_ignore_ascii_case("grid") {
        Some(Display::Grid)
    } else if trimmed.eq_ignore_ascii_case("inline-grid") {
        Some(Display::InlineGrid)
    } else if trimmed.eq_ignore_ascii_case("table") {
        Some(Display::Table)
    } else if trimmed.eq_ignore_ascii_case("contents") {
        Some(Display::Contents)
    } else if trimmed.eq_ignore_ascii_case("flow-root") {
        Some(Display::FlowRoot)
    } else {
        None
    }
}

#[inline]
fn is_css_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C)
}

#[inline]
fn trim_css_ws(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if is_css_ws(first) {
            bytes = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = bytes.split_last() {
        if is_css_ws(last) {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

/// Strictly parse a CSS `<number-token>` prefix from ASCII bytes without invoking `cssparser`.
#[inline]
fn parse_css_f32_prefix(bytes: &[u8]) -> Option<(f32, &[u8])> {
    let len = bytes.len();
    if len == 0 {
        return None;
    }

    let mut i = 0;
    let neg = match bytes[0] {
        b'-' => {
            i = 1;
            true
        },
        b'+' => {
            i = 1;
            false
        },
        _ => false,
    };

    let mut int_val: u64 = 0;
    let mut int_digits: usize = 0;
    while i < len && bytes[i].is_ascii_digit() {
        if int_digits < 15 {
            int_val = int_val * 10 + (bytes[i] - b'0') as u64;
        }
        int_digits += 1;
        i += 1;
    }

    let mut frac_digits: usize = 0;
    if i + 1 < len && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        i += 1;
        while i < len && bytes[i].is_ascii_digit() {
            if int_digits + frac_digits < 15 {
                int_val = int_val * 10 + (bytes[i] - b'0') as u64;
            }
            frac_digits += 1;
            i += 1;
        }
    }

    if int_digits == 0 && frac_digits == 0 {
        return None;
    }

    let mut has_exp = false;
    if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut exp_i = i + 1;
        if exp_i < len && (bytes[exp_i] == b'+' || bytes[exp_i] == b'-') {
            exp_i += 1;
        }
        if exp_i < len && bytes[exp_i].is_ascii_digit() {
            has_exp = true;
            i = exp_i + 1;
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
    }

    let value = if !has_exp && int_digits + frac_digits <= 7 {
        const POW10: [f64; 8] = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7];
        let v = (int_val as f64 / POW10[frac_digits]) as f32;
        if neg { -v } else { v }
    } else {
        let s = std::str::from_utf8(&bytes[..i]).ok()?;
        s.parse::<f32>().ok()?
    };

    if !value.is_finite() {
        return None;
    }
    Some((value, &bytes[i..]))
}

#[inline]
fn parse_fast_opacity(value: &str) -> Option<Opacity> {
    let bytes = trim_css_ws(value.as_bytes());
    let (val, rest) = parse_css_f32_prefix(bytes)?;
    let num = if rest.is_empty() {
        val
    } else if rest == b"%" {
        let scaled = val / 100.0;
        if !scaled.is_finite() {
            return None;
        }
        scaled
    } else {
        return None;
    };
    Some(Opacity::from_computed_value(&num))
}

#[inline]
fn parse_fast_px_or_zero(bytes: &[u8]) -> Option<f32> {
    let (val, rest) = parse_css_f32_prefix(trim_css_ws(bytes))?;
    if rest.eq_ignore_ascii_case(b"px") || (rest.is_empty() && val == 0.0) {
        Some(val)
    } else {
        None
    }
}

#[inline]
fn parse_fast_length_percentage(bytes: &[u8]) -> Option<LengthPercentage> {
    let (val, rest) = parse_css_f32_prefix(trim_css_ws(bytes))?;
    if rest.eq_ignore_ascii_case(b"px") || (rest.is_empty() && val == 0.0) {
        Some(LengthPercentage::Length(NoCalcLength::from_px(val)))
    } else if rest == b"%" {
        let frac = val / 100.0;
        if !frac.is_finite() {
            return None;
        }
        Some(LengthPercentage::Percentage(NoCalcPercentage::new(frac)))
    } else {
        None
    }
}

#[inline]
fn parse_fast_angle(bytes: &[u8]) -> Option<Angle> {
    let (val, rest) = parse_css_f32_prefix(trim_css_ws(bytes))?;
    if rest.is_empty() && val == 0.0 {
        Some(Angle::from_degrees(0.0))
    } else if rest.eq_ignore_ascii_case(b"deg") {
        Some(Angle::new(NoCalcAngle::new(AngleUnit::Deg, val)))
    } else if rest.eq_ignore_ascii_case(b"rad") {
        Some(Angle::new(NoCalcAngle::new(AngleUnit::Rad, val)))
    } else if rest.eq_ignore_ascii_case(b"grad") {
        Some(Angle::new(NoCalcAngle::new(AngleUnit::Grad, val)))
    } else if rest.eq_ignore_ascii_case(b"turn") {
        Some(Angle::new(NoCalcAngle::new(AngleUnit::Turn, val)))
    } else {
        None
    }
}

#[inline]
fn parse_fast_scale_factor(bytes: &[u8]) -> Option<Number> {
    let (val, rest) = parse_css_f32_prefix(trim_css_ws(bytes))?;
    if rest.is_empty() {
        Some(Number::new(val))
    } else if rest == b"%" {
        let scaled = val / 100.0;
        if !scaled.is_finite() {
            return None;
        }
        Some(Number::new(scaled))
    } else {
        None
    }
}

#[inline]
fn parse_fast_plain_number(bytes: &[u8]) -> Option<Number> {
    let (val, rest) = parse_css_f32_prefix(trim_css_ws(bytes))?;
    if rest.is_empty() {
        Some(Number::new(val))
    } else {
        None
    }
}

fn split_comma_args<'a, const N: usize>(
    args: &'a [u8],
    out: &mut [&'a [u8]; N],
) -> Option<usize> {
    let mut count = 0;
    let mut start = 0;
    for (idx, &b) in args.iter().enumerate() {
        if b == b',' {
            if count >= N {
                return None;
            }
            out[count] = &args[start..idx];
            count += 1;
            start = idx + 1;
        }
    }
    if count >= N {
        return None;
    }
    out[count] = &args[start..];
    Some(count + 1)
}

fn parse_fast_transform(value: &str) -> Option<Transform> {
    let mut bytes = trim_css_ws(value.as_bytes());
    if bytes.is_empty() {
        return None;
    }
    if bytes.eq_ignore_ascii_case(b"none") {
        return Some(GenericTransform(OwnedSlice::default()));
    }

    let mut ops = Vec::with_capacity(2);
    while !bytes.is_empty() {
        let lparen = bytes.iter().position(|&b| b == b'(')?;
        let func_name = &bytes[..lparen];
        if func_name.is_empty() || !func_name.iter().all(|b| b.is_ascii_alphanumeric()) {
            return None;
        }
        let after_lparen = &bytes[lparen + 1..];
        let rparen = after_lparen.iter().position(|&b| b == b')')?;
        let args = &after_lparen[..rparen];
        // Bail out on nested functions such as `calc(...)` or `var(...)`.
        if args.contains(&b'(') {
            return None;
        }

        let op = if func_name.eq_ignore_ascii_case(b"translate") {
            let mut parts = [&[][..]; 2];
            match split_comma_args(args, &mut parts)? {
                1 => TransformOperation::Translate(
                    parse_fast_length_percentage(parts[0])?,
                    LengthPercentage::Length(NoCalcLength::from_px(0.0)),
                ),
                2 => TransformOperation::Translate(
                    parse_fast_length_percentage(parts[0])?,
                    parse_fast_length_percentage(parts[1])?,
                ),
                _ => return None,
            }
        } else if func_name.eq_ignore_ascii_case(b"translatex") {
            if args.contains(&b',') {
                return None;
            }
            TransformOperation::TranslateX(parse_fast_length_percentage(args)?)
        } else if func_name.eq_ignore_ascii_case(b"translatey") {
            if args.contains(&b',') {
                return None;
            }
            TransformOperation::TranslateY(parse_fast_length_percentage(args)?)
        } else if func_name.eq_ignore_ascii_case(b"translatez") {
            if args.contains(&b',') {
                return None;
            }
            TransformOperation::TranslateZ(Length::from_px(parse_fast_px_or_zero(args)?))
        } else if func_name.eq_ignore_ascii_case(b"translate3d") {
            let mut parts = [&[][..]; 3];
            if split_comma_args(args, &mut parts)? != 3 {
                return None;
            }
            TransformOperation::Translate3D(
                parse_fast_length_percentage(parts[0])?,
                parse_fast_length_percentage(parts[1])?,
                Length::from_px(parse_fast_px_or_zero(parts[2])?),
            )
        } else if func_name.eq_ignore_ascii_case(b"rotate") {
            if args.contains(&b',') {
                return None;
            }
            TransformOperation::Rotate(parse_fast_angle(args)?)
        } else if func_name.eq_ignore_ascii_case(b"rotatez") {
            if args.contains(&b',') {
                return None;
            }
            TransformOperation::RotateZ(parse_fast_angle(args)?)
        } else if func_name.eq_ignore_ascii_case(b"rotatex") {
            if args.contains(&b',') {
                return None;
            }
            TransformOperation::RotateX(parse_fast_angle(args)?)
        } else if func_name.eq_ignore_ascii_case(b"rotatey") {
            if args.contains(&b',') {
                return None;
            }
            TransformOperation::RotateY(parse_fast_angle(args)?)
        } else if func_name.eq_ignore_ascii_case(b"scale") {
            let mut parts = [&[][..]; 2];
            match split_comma_args(args, &mut parts)? {
                1 => {
                    let s = parse_fast_scale_factor(parts[0])?;
                    TransformOperation::Scale(s.clone(), s)
                },
                2 => TransformOperation::Scale(
                    parse_fast_scale_factor(parts[0])?,
                    parse_fast_scale_factor(parts[1])?,
                ),
                _ => return None,
            }
        } else if func_name.eq_ignore_ascii_case(b"scalex") {
            if args.contains(&b',') {
                return None;
            }
            TransformOperation::ScaleX(parse_fast_scale_factor(args)?)
        } else if func_name.eq_ignore_ascii_case(b"scaley") {
            if args.contains(&b',') {
                return None;
            }
            TransformOperation::ScaleY(parse_fast_scale_factor(args)?)
        } else if func_name.eq_ignore_ascii_case(b"scalez") {
            if args.contains(&b',') {
                return None;
            }
            TransformOperation::ScaleZ(parse_fast_scale_factor(args)?)
        } else if func_name.eq_ignore_ascii_case(b"scale3d") {
            let mut parts = [&[][..]; 3];
            if split_comma_args(args, &mut parts)? != 3 {
                return None;
            }
            TransformOperation::Scale3D(
                parse_fast_scale_factor(parts[0])?,
                parse_fast_scale_factor(parts[1])?,
                parse_fast_scale_factor(parts[2])?,
            )
        } else if func_name.eq_ignore_ascii_case(b"matrix") {
            let mut parts = [&[][..]; 6];
            if split_comma_args(args, &mut parts)? != 6 {
                return None;
            }
            TransformOperation::Matrix(GenericMatrix {
                a: parse_fast_plain_number(parts[0])?,
                b: parse_fast_plain_number(parts[1])?,
                c: parse_fast_plain_number(parts[2])?,
                d: parse_fast_plain_number(parts[3])?,
                e: parse_fast_plain_number(parts[4])?,
                f: parse_fast_plain_number(parts[5])?,
            })
        } else {
            return None;
        };

        ops.push(op);
        bytes = trim_css_ws(&after_lparen[rparen + 1..]);
    }

    if ops.is_empty() {
        return None;
    }
    Some(GenericTransform(OwnedSlice::from(ops)))
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn clamp_rgb_channel_u8(val: f32) -> u8 {
    // Matches Stylo / cssparser's `clamp_floor_256_f32` rounding for legacy sRGB channels.
    (val.clamp(0.0, 255.0) + 0.5).floor().min(255.0) as u8
}

#[inline]
fn parse_fast_color_alpha(bytes: &[u8]) -> Option<f32> {
    let (val, rest) = parse_css_f32_prefix(trim_css_ws(bytes))?;
    let alpha = if rest.is_empty() {
        val
    } else if rest == b"%" {
        val / 100.0
    } else {
        return None;
    };
    if !alpha.is_finite() {
        return None;
    }
    Some(alpha.clamp(0.0, 1.0))
}

#[inline]
fn parse_fast_rgb_channel(bytes: &[u8]) -> Option<(u8, bool)> {
    let (val, rest) = parse_css_f32_prefix(trim_css_ws(bytes))?;
    if rest.is_empty() {
        Some((clamp_rgb_channel_u8(val), false))
    } else if rest == b"%" {
        Some((clamp_rgb_channel_u8(val * 2.55), true))
    } else {
        None
    }
}

#[inline]
fn parse_fast_hsl_hue(bytes: &[u8]) -> Option<f32> {
    let (val, rest) = parse_css_f32_prefix(trim_css_ws(bytes))?;
    let deg = if rest.is_empty() || rest.eq_ignore_ascii_case(b"deg") {
        val
    } else if rest.eq_ignore_ascii_case(b"rad") {
        val * (180.0 / std::f32::consts::PI)
    } else if rest.eq_ignore_ascii_case(b"grad") {
        val * 0.9
    } else if rest.eq_ignore_ascii_case(b"turn") {
        val * 360.0
    } else {
        return None;
    };
    if !deg.is_finite() {
        return None;
    }
    let normalized = deg.rem_euclid(360.0);
    Some(if normalized >= 360.0 || normalized == 0.0 {
        0.0
    } else {
        normalized
    })
}

#[inline]
fn parse_fast_percent_0_100(bytes: &[u8]) -> Option<f32> {
    let (val, rest) = parse_css_f32_prefix(trim_css_ws(bytes))?;
    if rest == b"%" {
        Some(val.clamp(0.0, 100.0))
    } else {
        None
    }
}

fn parse_fast_color(value: &str) -> Option<SpecifiedColor> {
    let bytes = trim_css_ws(value.as_bytes());
    if bytes.is_empty() {
        return None;
    }

    if bytes[0] == b'#' {
        let hex = &bytes[1..];
        let (r, g, b, a) = match hex.len() {
            3 => {
                let r = hex_nibble(hex[0])?;
                let g = hex_nibble(hex[1])?;
                let b = hex_nibble(hex[2])?;
                (r * 17, g * 17, b * 17, 1.0)
            },
            4 => {
                let r = hex_nibble(hex[0])?;
                let g = hex_nibble(hex[1])?;
                let b = hex_nibble(hex[2])?;
                let a = hex_nibble(hex[3])?;
                (r * 17, g * 17, b * 17, (a * 17) as f32 / 255.0)
            },
            6 => {
                let r = (hex_nibble(hex[0])? << 4) | hex_nibble(hex[1])?;
                let g = (hex_nibble(hex[2])? << 4) | hex_nibble(hex[3])?;
                let b = (hex_nibble(hex[4])? << 4) | hex_nibble(hex[5])?;
                (r, g, b, 1.0)
            },
            8 => {
                let r = (hex_nibble(hex[0])? << 4) | hex_nibble(hex[1])?;
                let g = (hex_nibble(hex[2])? << 4) | hex_nibble(hex[3])?;
                let b = (hex_nibble(hex[4])? << 4) | hex_nibble(hex[5])?;
                let a = (hex_nibble(hex[6])? << 4) | hex_nibble(hex[7])?;
                (r, g, b, a as f32 / 255.0)
            },
            _ => return None,
        };
        return Some(SpecifiedColor::from_absolute_color(
            AbsoluteColor::srgb_legacy(r, g, b, a),
        ));
    }

    if bytes.eq_ignore_ascii_case(b"transparent") {
        return Some(SpecifiedColor::from_absolute_color(
            AbsoluteColor::srgb_legacy(0, 0, 0, 0.0),
        ));
    }
    if bytes.eq_ignore_ascii_case(b"currentcolor") {
        return Some(SpecifiedColor::CurrentColor);
    }

    if bytes[bytes.len() - 1] != b')' {
        return None;
    }
    let lparen = bytes.iter().position(|&b| b == b'(')?;
    let func_name = &bytes[..lparen];
    let args = &bytes[lparen + 1..bytes.len() - 1];
    if args.contains(&b'(') {
        return None;
    }

    if func_name.eq_ignore_ascii_case(b"rgb") || func_name.eq_ignore_ascii_case(b"rgba") {
        let mut parts = [&[][..]; 4];
        let count = split_comma_args(args, &mut parts)?;
        if count != 3 && count != 4 {
            return None;
        }
        let (r, r_pct) = parse_fast_rgb_channel(parts[0])?;
        let (g, g_pct) = parse_fast_rgb_channel(parts[1])?;
        let (b, b_pct) = parse_fast_rgb_channel(parts[2])?;
        // Legacy comma-separated `rgb()`/`rgba()` forbids mixing percentages and numbers.
        if r_pct != g_pct || g_pct != b_pct {
            return None;
        }
        let a = if count == 4 {
            parse_fast_color_alpha(parts[3])?
        } else {
            1.0
        };
        return Some(SpecifiedColor::from_absolute_color(
            AbsoluteColor::srgb_legacy(r, g, b, a),
        ));
    }

    if func_name.eq_ignore_ascii_case(b"hsl") || func_name.eq_ignore_ascii_case(b"hsla") {
        let mut parts = [&[][..]; 4];
        let count = split_comma_args(args, &mut parts)?;
        if count != 3 && count != 4 {
            return None;
        }
        let h = parse_fast_hsl_hue(parts[0])?;
        let s = parse_fast_percent_0_100(parts[1])?;
        let l = parse_fast_percent_0_100(parts[2])?;
        let a = if count == 4 {
            parse_fast_color_alpha(parts[3])?
        } else {
            1.0
        };
        let mut color = AbsoluteColor::new(ColorSpace::Hsl, h, s, l, a);
        color.flags.insert(ColorFlags::IS_LEGACY_SRGB);
        return Some(SpecifiedColor::from_absolute_color(color));
    }

    None
}

fn parse_fast_filter(value: &str) -> Option<longhands::filter::SpecifiedValue> {
    let bytes = trim_css_ws(value.as_bytes());
    if bytes.is_empty() {
        return None;
    }
    if bytes.eq_ignore_ascii_case(b"none") {
        return Some(longhands::filter::SpecifiedValue(Default::default()));
    }
    if bytes.len() > 5 &&
        bytes[bytes.len() - 1] == b')' &&
        bytes[..5].eq_ignore_ascii_case(b"blur(")
    {
        let args = &bytes[5..bytes.len() - 1];
        if args.contains(&b'(') || args.contains(&b')') || args.contains(&b',') {
            return None;
        }
        let px = parse_fast_px_or_zero(args)?;
        if px < 0.0 {
            return None;
        }
        return Some(longhands::filter::SpecifiedValue(OwnedSlice::from(vec![
            GenericFilter::Blur(NonNegativeLength::from_px(px)),
        ])));
    }
    None
}

#[inline]
fn try_parse_fast_longhand(longhand: LonghandId, value: &str) -> Option<PropertyDeclaration> {
    match longhand {
        LonghandId::Display => {
            parse_common_display_keyword(value).map(PropertyDeclaration::Display)
        },
        LonghandId::Opacity => parse_fast_opacity(value).map(PropertyDeclaration::Opacity),
        LonghandId::Transform => parse_fast_transform(value).map(PropertyDeclaration::Transform),
        LonghandId::BackgroundColor => {
            parse_fast_color(value).map(PropertyDeclaration::BackgroundColor)
        },
        LonghandId::Color => {
            parse_fast_color(value).map(|c| PropertyDeclaration::Color(ColorPropertyValue(c)))
        },
        LonghandId::Filter => parse_fast_filter(value).map(PropertyDeclaration::Filter),
        _ => None,
    }
}

impl CSSStyleDeclaration {
    fn set_declaration_fast(
        &self,
        cx: &mut JSContext,
        longhand: LonghandId,
        decl: PropertyDeclaration,
        importance: Importance,
    ) {
        let decl_id = PropertyDeclarationId::Longhand(longhand);
        let unchanged = match self.owner {
            CSSStyleOwner::Element(ref element) => {
                if let Some(ref pdb) = *element.style_attribute().borrow() {
                    let document = element.owner_document_unrooted(cx.no_gc());
                    let guard = document.style_shared_author_lock().read();
                    matches!(
                        pdb.read_with(&guard).get(decl_id),
                        Some((existing, existing_importance))
                            if *existing == decl && existing_importance == importance
                    )
                } else {
                    false
                }
            },
            CSSStyleOwner::CSSRule(ref rule, ref block) => {
                if let CSSPropertyDeclarationBlock::PropertyDeclarationBlock(ref pdb) =
                    *block.borrow()
                {
                    let guard = rule.shared_lock().read();
                    matches!(
                        pdb.read_with(&guard).get(decl_id),
                        Some((existing, existing_importance))
                            if *existing == decl && existing_importance == importance
                    )
                } else {
                    false
                }
            },
            CSSStyleOwner::Null => false,
        };
        if unchanged {
            return;
        }

        let mut declarations = SourcePropertyDeclaration::with_one(decl);
        self.owner.mutate_associated_block(cx, |pdb, changed| {
            let mut updates = Default::default();
            *changed = pdb.prepare_for_update(&declarations, importance, &mut updates);

            if !*changed {
                return;
            }

            // Step 7
            // Step 8
            pdb.update(declarations.drain(), importance, &mut updates);
        });
    }

    /// <https://drafts.csswg.org/cssom/#dom-cssstyledeclaration-setproperty>
    ///
    /// This function receives a `PotentiallyParsedPropertyId` instead of a `DOMString` in case
    /// the caller already has a parsed property ID.
    fn set_property_inner(
        &self,
        cx: &mut JSContext,
        id: PotentiallyParsedPropertyId,
        value: DOMString,
        priority: DOMString,
    ) -> ErrorResult {
        // Step 1. If the readonly flag is set, then throw a NoModificationAllowedError exception.
        if self.readonly {
            return Err(Error::NoModificationAllowed(Some(
                "This CSS style declaration is read-only".into(),
            )));
        }

        let id = match id {
            PotentiallyParsedPropertyId::Parsed(id) => {
                if !id.enabled_for_all_content() {
                    return Ok(());
                }

                id
            },
            PotentiallyParsedPropertyId::NotParsed(unparsed) => {
                match with_domstring_str(&unparsed, cx.no_gc(), |s| {
                    PropertyId::parse_enabled_for_all_content(s)
                }) {
                    Ok(id) => id,
                    Err(..) => return Ok(()),
                }
            },
        };

        // Ignore properties that are not allowed in the specific rule type
        if !id.allowed_in_rule(self.rule_type().into()) {
            return Ok(());
        }

        // Step 3. If value is the empty string, invoke removeProperty()
        // with property as argument and return.
        if value.is_empty() {
            self.owner.mutate_associated_block(cx, |pdb, changed| {
                *changed = remove_property(pdb, &id);
            });
            return Ok(());
        }

        // Step 4. If priority is not the empty string and is not an ASCII case-insensitive
        // match for the string "important", then return.
        let importance = if priority.is_empty() {
            Importance::Normal
        } else if priority.eq_ignore_ascii_case("important") {
            Importance::Important
        } else {
            return Ok(());
        };

        if let Some(longhand) = id.longhand_id() {
            let fast_decl = with_domstring_str(&value, cx.no_gc(), |s| {
                try_parse_fast_longhand(longhand, s)
            });
            if let Some(decl) = fast_decl {
                self.set_declaration_fast(cx, longhand, decl, importance);
                return Ok(());
            }
        }

        // Step 5.
        let window = self.owner.window();
        let quirks_mode = window.Document().quirks_mode();
        let base_url = UrlExtraData(self.owner.base_url().get_arc());
        let mut declarations = SourcePropertyDeclaration::default();
        let result = with_domstring_str(&value, cx.no_gc(), |value_str| {
            parse_one_declaration_into(
                &mut declarations,
                id,
                value_str,
                Origin::Author,
                &base_url,
                Some(window.css_error_reporter()),
                ParsingMode::DEFAULT,
                quirks_mode,
                self.rule_type(),
            )
        });

        // Step 6.
        if result.is_err() {
            return Ok(());
        }

        self.owner.mutate_associated_block(cx, |pdb, changed| {
            let mut updates = Default::default();
            *changed = pdb.prepare_for_update(&declarations, importance, &mut updates);

            if !*changed {
                return;
            }

            // Step 7
            // Step 8
            pdb.update(declarations.drain(), importance, &mut updates);
        });

        Ok(())
    }

    fn set_property_borrowed(
        &self,
        cx: &mut JSContext,
        id: PropertyId,
        value: &BorrowedDOMString<'_>,
        priority: &BorrowedDOMString<'_>,
    ) -> ErrorResult {
        // Step 1. If the readonly flag is set, then throw a NoModificationAllowedError exception.
        if self.readonly {
            return Err(Error::NoModificationAllowed(Some(
                "This CSS style declaration is read-only".into(),
            )));
        }

        // Ignore properties that are not allowed in the specific rule type
        if !id.allowed_in_rule(self.rule_type().into()) {
            return Ok(());
        }

        // Step 3. If value is the empty string, invoke removeProperty()
        // with property as argument and return.
        if value.as_str(cx.no_gc()).is_empty() {
            self.owner.mutate_associated_block(cx, |pdb, changed| {
                *changed = remove_property(pdb, &id);
            });
            return Ok(());
        }

        // Step 4. If priority is not the empty string and is not an ASCII case-insensitive
        // match for the string "important", then return.
        let importance = {
            let priority_str = priority.as_str(cx.no_gc());
            if priority_str.is_empty() {
                Importance::Normal
            } else if priority_str.eq_ignore_ascii_case("important") {
                Importance::Important
            } else {
                return Ok(());
            }
        };

        if let Some(longhand) = id.longhand_id() {
            if let Some(decl) = try_parse_fast_longhand(longhand, value.as_str(cx.no_gc())) {
                self.set_declaration_fast(cx, longhand, decl, importance);
                return Ok(());
            }
        }

        // Step 5.
        let window = self.owner.window();
        let quirks_mode = window.Document().quirks_mode();
        let base_url = UrlExtraData(self.owner.base_url().get_arc());
        let mut declarations = SourcePropertyDeclaration::default();
        let result = parse_one_declaration_into(
            &mut declarations,
            id,
            value.as_str(cx.no_gc()),
            Origin::Author,
            &base_url,
            Some(window.css_error_reporter()),
            ParsingMode::DEFAULT,
            quirks_mode,
            self.rule_type(),
        );

        // Step 6.
        if result.is_err() {
            return Ok(());
        }

        self.owner.mutate_associated_block(cx, |pdb, changed| {
            let mut updates = Default::default();
            *changed = pdb.prepare_for_update(&declarations, importance, &mut updates);

            if !*changed {
                return;
            }

            // Step 7
            // Step 8
            pdb.update(declarations.drain(), importance, &mut updates);
        });

        Ok(())
    }

    fn get_property_priority_str(&self, property: &str) -> DOMString {
        if self.is::<CSSFontFaceDescriptors>() {
            // Font face descriptors do not have priorities.
            // https://searchfox.org/firefox-main/rev/91c8ca3faa6ccbb72d65d89401fd31fd3313afc4/layout/style/CSSFontFaceRule.cpp#84-89
            return DOMString::new();
        }

        if self.readonly {
            // Readonly style declarations are used for getComputedStyle.
            return DOMString::new();
        }
        let id = match PropertyId::parse_enabled_for_all_content(property) {
            Ok(id) => id,
            Err(..) => return DOMString::new(),
        };

        self.owner.with_block(|pdb| {
            if let CSSPropertyDeclarationBlockRef::PropertyDeclarationBlock(pdb_inner) = pdb {
                // Step 2. If property is a case-sensitive match for a property name
                // of a CSS declaration in the declarations that has the important flag set,
                // return the string "important".
                if pdb_inner.property_priority(&id).important() {
                    DOMString::from_static("important")
                } else {
                    // Step 3. Return the empty string.
                    DOMString::new()
                }
            } else {
                unreachable!("CSSFontFaceDescriptors do not have priority")
            }
        })
    }
}

pub(crate) static ENABLED_LONGHAND_PROPERTIES: LazyLock<Vec<LonghandId>> = LazyLock::new(|| {
    // The 'all' shorthand contains all the enabled longhands with 2 exceptions:
    // 'direction' and 'unicode-bidi', so these must be added afterward.
    let mut enabled_longhands: Vec<LonghandId> = ShorthandId::All.longhands().collect();
    if PropertyId::NonCustom(LonghandId::Direction.into()).enabled_for_all_content() {
        enabled_longhands.push(LonghandId::Direction);
    }
    if PropertyId::NonCustom(LonghandId::UnicodeBidi.into()).enabled_for_all_content() {
        enabled_longhands.push(LonghandId::UnicodeBidi);
    }

    // Sort lexicographically, but with vendor-prefixed properties after standard ones.
    enabled_longhands.sort_unstable_by(|a, b| {
        let a = a.name();
        let b = b.name();
        let is_a_vendor_prefixed = a.starts_with('-');
        let is_b_vendor_prefixed = b.starts_with('-');
        if is_a_vendor_prefixed == is_b_vendor_prefixed {
            a.partial_cmp(b).unwrap()
        } else if is_b_vendor_prefixed {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    });
    enabled_longhands
});

enum PotentiallyParsedPropertyId {
    Parsed(PropertyId),
    NotParsed(DOMString),
}

impl CSSStyleDeclarationMethods<crate::DomTypeHolder> for CSSStyleDeclaration {
    /// <https://dev.w3.org/csswg/cssom/#dom-cssstyledeclaration-length>
    fn Length(&self, no_gc: &NoGC) -> u32 {
        if self.is_empty(no_gc) {
            return 0;
        }

        if self.is_computed_style() {
            // Readonly style declarations are used for getComputedStyle.
            // TODO: include custom properties whose computed value is not the guaranteed-invalid value.
            return ENABLED_LONGHAND_PROPERTIES.len() as u32;
        }
        self.owner.with_block(|pdb| match pdb {
            CSSPropertyDeclarationBlockRef::PropertyDeclarationBlock(pdb_inner) => {
                pdb_inner.declarations().len() as u32
            },
            CSSPropertyDeclarationBlockRef::FontFaceRule(rule_inner) => {
                rule_inner.descriptors.len() as u32
            },
        })
    }

    /// <https://dev.w3.org/csswg/cssom/#dom-cssstyledeclaration-item>
    fn Item(&self, no_gc: &NoGC, index: u32) -> DOMString {
        self.IndexedGetter(no_gc, index).unwrap_or_default()
    }

    /// <https://dev.w3.org/csswg/cssom/#dom-cssstyledeclaration-getpropertyvalue>
    fn GetPropertyValue(&self, cx: &mut JSContext, property: DOMString) -> DOMString {
        if let Some(css_font_face_descriptors) = self.downcast::<CSSFontFaceDescriptors>() {
            with_domstring_str(&property, cx.no_gc(), |s| {
                css_font_face_descriptors.get_property_value(s)
            })
        } else {
            let Ok(id) = with_domstring_str(&property, cx.no_gc(), |s| {
                PropertyId::parse_enabled_for_all_content(s)
            }) else {
                return DOMString::new();
            };
            self.get_property_value(cx, id)
        }
    }

    /// <https://dev.w3.org/csswg/cssom/#dom-cssstyledeclaration-getpropertyvalue>
    fn GetPropertyValueBorrowed(
        &self,
        cx: &mut JSContext,
        property: BorrowedDOMString<'_>,
    ) -> DOMString {
        if let Some(css_font_face_descriptors) = self.downcast::<CSSFontFaceDescriptors>() {
            css_font_face_descriptors.get_property_value(property.as_str(cx.no_gc()))
        } else {
            let Ok(id) = PropertyId::parse_enabled_for_all_content(property.as_str(cx.no_gc()))
            else {
                return DOMString::new();
            };
            self.get_property_value(cx, id)
        }
    }

    /// <https://dev.w3.org/csswg/cssom/#dom-cssstyledeclaration-getpropertypriority>
    fn GetPropertyPriority(&self, property: DOMString) -> DOMString {
        self.get_property_priority_str(&property.str())
    }

    /// <https://dev.w3.org/csswg/cssom/#dom-cssstyledeclaration-getpropertypriority>
    fn GetPropertyPriorityBorrowed(
        &self,
        no_gc: &NoGC,
        property: BorrowedDOMString<'_>,
    ) -> DOMString {
        self.get_property_priority_str(property.as_str(no_gc))
    }

    /// <https://dev.w3.org/csswg/cssom/#dom-cssstyledeclaration-setproperty>
    fn SetProperty(
        &self,
        cx: &mut JSContext,
        property: DOMString,
        value: DOMString,
        priority: DOMString,
    ) -> ErrorResult {
        self.set_property_inner(
            cx,
            PotentiallyParsedPropertyId::NotParsed(property),
            value,
            priority,
        )
    }

    /// <https://dev.w3.org/csswg/cssom/#dom-cssstyledeclaration-setproperty>
    fn SetPropertyBorrowed(
        &self,
        cx: &mut JSContext,
        property: BorrowedDOMString<'_>,
        value: BorrowedDOMString<'_>,
        priority: BorrowedDOMString<'_>,
    ) -> ErrorResult {
        if self.readonly {
            return Err(Error::NoModificationAllowed(Some(
                "This CSS style declaration is read-only".into(),
            )));
        }
        let Ok(id) = PropertyId::parse_enabled_for_all_content(property.as_str(cx.no_gc())) else {
            return Ok(());
        };
        self.set_property_borrowed(cx, id, &value, &priority)
    }

    /// <https://dev.w3.org/csswg/cssom/#dom-cssstyledeclaration-removeproperty>
    fn RemoveProperty(&self, cx: &mut JSContext, property: DOMString) -> Fallible<DOMString> {
        // Step 1
        if self.readonly {
            return Err(Error::NoModificationAllowed(Some(
                "This CSS style declaration is read-only".into(),
            )));
        }

        let id = match with_domstring_str(&property, cx.no_gc(), |s| {
            PropertyId::parse_enabled_for_all_content(s)
        }) {
            Ok(id) => id,
            Err(..) => return Ok(DOMString::new()),
        };

        let mut string = String::new();
        self.owner.mutate_associated_block(cx, |pdb, changed| {
            pdb.property_value_to_css(&id, &mut string).unwrap();
            *changed = remove_property(pdb, &id);
        });

        // Step 6
        Ok(DOMString::from(string))
    }

    /// <https://dev.w3.org/csswg/cssom/#dom-cssstyledeclaration-removeproperty>
    fn RemovePropertyBorrowed(
        &self,
        cx: &mut JSContext,
        property: BorrowedDOMString<'_>,
    ) -> Fallible<DOMString> {
        // Step 1
        if self.readonly {
            return Err(Error::NoModificationAllowed(Some(
                "This CSS style declaration is read-only".into(),
            )));
        }

        let id = match PropertyId::parse_enabled_for_all_content(property.as_str(cx.no_gc())) {
            Ok(id) => id,
            Err(..) => return Ok(DOMString::new()),
        };

        let mut string = String::new();
        self.owner.mutate_associated_block(cx, |pdb, changed| {
            pdb.property_value_to_css(&id, &mut string).unwrap();
            *changed = remove_property(pdb, &id);
        });

        // Step 6
        Ok(DOMString::from(string))
    }

    /// <https://drafts.csswg.org/cssom/#dom-cssstyledeclaration-parentrule>
    fn GetParentRule(&self, _: &NoGC) -> Option<DomRoot<CSSRule>> {
        if let CSSStyleOwner::CSSRule(rule, _) = &self.owner {
            Some(rule.as_rooted())
        } else {
            None
        }
    }

    /// <https://drafts.csswg.org/cssom/#dom-cssstyledeclaration-item>
    fn IndexedGetter(&self, no_gc: &NoGC, index: u32) -> Option<DOMString> {
        // > The item(index) method must return the property name of
        // > the CSS declaration at position index. If there is no indexth object
        // > in the collection, then the method must return the empty string.
        if self.is_empty(no_gc) {
            return None;
        }
        if self.is_computed_style() {
            // Readonly style declarations are used for getComputedStyle.
            // TODO: include custom properties whose computed value is not the guaranteed-invalid value.
            let longhand = ENABLED_LONGHAND_PROPERTIES.get(index as usize)?;
            return Some(DOMString::from(longhand.name()));
        }
        self.owner.with_block(|pdb| match pdb {
            CSSPropertyDeclarationBlockRef::PropertyDeclarationBlock(pdb_inner) => {
                let declaration = pdb_inner.declarations().get(index as usize)?;
                Some(DOMString::from(declaration.id().name()))
            },
            CSSPropertyDeclarationBlockRef::FontFaceRule(rule_inner) => {
                let descriptor_id_at_index = rule_inner.descriptors.at(index as usize)?;
                Some(descriptor_id_at_index.name().into())
            },
        })
    }

    /// <https://drafts.csswg.org/cssom/#dom-cssstyledeclaration-csstext>
    fn CssText(&self, _: &NoGC) -> DOMString {
        // Step 1. If the computed flag is set, then return the empty string.
        if self.is_computed_style() {
            // Readonly style declarations are used for getComputedStyle.
            return DOMString::new();
        }
        // Step 2. Return the result of serializing the declarations.
        self.owner.with_block(|pdb| match pdb {
            CSSPropertyDeclarationBlockRef::PropertyDeclarationBlock(pdb_inner) => {
                let mut serialization = String::new();
                pdb_inner.to_css(&mut serialization).unwrap();
                DOMString::from(serialization)
            },
            CSSPropertyDeclarationBlockRef::FontFaceRule(rule_inner) => {
                rule_inner.descriptors.to_css_string().trim_end().into()
            },
        })
    }

    /// <https://drafts.csswg.org/cssom/#dom-cssstyledeclaration-csstext>
    fn SetCssText(&self, cx: &mut JSContext, value: BorrowedDOMString<'_>) -> ErrorResult {
        // Step 1. If the readonly flag is set, then throw a NoModificationAllowedError exception.
        if self.readonly {
            return Err(Error::NoModificationAllowed(Some(
                "This CSS style declaration is read-only".into(),
            )));
        }

        let window = self.owner.window();
        let quirks_mode = window.Document().quirks_mode();
        let base_url = UrlExtraData(self.owner.base_url().get_arc());
        let parsed = parse_style_attribute(
            value.as_str(cx.no_gc()),
            &base_url,
            Some(window.css_error_reporter()),
            quirks_mode,
            self.rule_type(),
        );
        self.owner.mutate_associated_block(cx, |pdb, _changed| {
            // Step 3
            *pdb = parsed;
        });

        Ok(())
    }
}
