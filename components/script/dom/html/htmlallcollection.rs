/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use dom_struct::dom_struct;
use html5ever::{local_name, ns};
use js::context::{JSContext, NoGC};
use rustc_hash::FxHashSet;
use script_bindings::domstring::TracedDOMString;
use script_bindings::reflector::{Reflector, reflect_dom_object};
use stylo_atoms::Atom;

use crate::dom::bindings::codegen::Bindings::HTMLAllCollectionBinding::HTMLAllCollectionMethods;
use crate::dom::bindings::codegen::Bindings::HTMLCollectionBinding::HTMLCollectionMethods;
use crate::dom::bindings::codegen::UnionTypes::HTMLCollectionOrElement;
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::DOMString;
use crate::dom::document::Document;
use crate::dom::element::Element;
use crate::dom::html::htmlcollection::{CollectionFilter, HTMLCollection};
use crate::dom::node::Node;

/// <https://html.spec.whatwg.org/multipage/#all-named-elements>
fn is_all_named_element(elem: &Element) -> bool {
    *elem.namespace() == ns!(html) &&
        matches!(
            *elem.local_name(),
            local_name!("a") |
                local_name!("button") |
                local_name!("embed") |
                local_name!("form") |
                local_name!("frame") |
                local_name!("frameset") |
                local_name!("iframe") |
                local_name!("img") |
                local_name!("input") |
                local_name!("map") |
                local_name!("meta") |
                local_name!("object") |
                local_name!("select") |
                local_name!("textarea")
        )
}

fn matches_all_named(elem: &Element, key: &Atom) -> bool {
    elem.get_id().is_some_and(|id| id == *key) ||
        (is_all_named_element(elem) && elem.get_name().is_some_and(|name| name == *key))
}

/// <https://webidl.spec.whatwg.org/#array-index>
fn parse_array_index(s: &str) -> Option<u32> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    if !bytes.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let index = s.parse::<u32>().ok()?;
    if index == u32::MAX {
        return None;
    }
    Some(index)
}

/// <https://html.spec.whatwg.org/multipage/#the-htmlallcollection-interface>
#[dom_struct]
pub(crate) struct HTMLAllCollection {
    reflector_: Reflector,
    collection: Dom<HTMLCollection>,
}

impl HTMLAllCollection {
    pub(crate) fn new(cx: &mut JSContext, document: &Document) -> DomRoot<HTMLAllCollection> {
        let window = document.window();
        let collection =
            HTMLCollection::by_qualified_name(cx, window, document.upcast(), local_name!("*"));
        reflect_dom_object(
            cx,
            Box::new(HTMLAllCollection {
                reflector_: Reflector::new(),
                collection: Dom::from_ref(&collection),
            }),
            window,
        )
    }
}

impl HTMLAllCollectionMethods<crate::DomTypeHolder> for HTMLAllCollection {
    /// <https://html.spec.whatwg.org/multipage/#dom-htmlallcollection-length>
    fn Length(&self, cx: &JSContext) -> u32 {
        self.collection.Length(cx)
    }

    /// <https://html.spec.whatwg.org/multipage/#the-htmlallcollection-interface:supported-property-indices>
    fn IndexedGetter(&self, cx: &JSContext, index: u32) -> Option<DomRoot<Element>> {
        self.collection.IndexedGetter(cx, index)
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-htmlallcollection-nameditem>
    fn NamedItem(&self, cx: &mut JSContext, name: DOMString) -> Option<HTMLCollectionOrElement> {
        // Step 1. If name is the empty string, return null and stop the algorithm.
        if name.is_empty() {
            return None;
        }

        let key = Atom::from(name);
        {
            let mut matches = self
                .collection
                .elements_iter(cx.no_gc())
                .filter(|elem| matches_all_named(elem, &key))
                .peekable();

            let first = matches.next()?;
            if matches.peek().is_none() {
                return Some(HTMLCollectionOrElement::Element(first.as_rooted()));
            }
        }

        #[derive(JSTraceable, MallocSizeOf)]
        struct AllNamedFilter {
            #[no_trace]
            key: Atom,
        }
        impl CollectionFilter for AllNamedFilter {
            fn filter(&self, elem: &Element, _root: &Node) -> bool {
                matches_all_named(elem, &self.key)
            }
        }

        let global = self.global();
        let window = global.as_window();
        let root = self.collection.root_node();
        Some(HTMLCollectionOrElement::HTMLCollection(
            HTMLCollection::create(cx, window, &root, Box::new(AllNamedFilter { key })),
        ))
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-htmlallcollection-nameditem>
    fn NamedGetter(&self, cx: &mut JSContext, name: DOMString) -> Option<HTMLCollectionOrElement> {
        self.NamedItem(cx, name)
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-htmlallcollection-item>
    fn Item(
        &self,
        cx: &mut JSContext,
        name_or_index: Option<DOMString>,
    ) -> Option<HTMLCollectionOrElement> {
        // https://html.spec.whatwg.org/multipage/#concept-get-all-indexed-or-named
        let name_or_index = name_or_index?;
        if let Some(index) = parse_array_index(&name_or_index.str()) {
            return self
                .IndexedGetter(cx, index)
                .map(HTMLCollectionOrElement::Element);
        }
        self.NamedItem(cx, name_or_index)
    }

    /// <https://html.spec.whatwg.org/multipage/#htmlallcollection-call>
    fn LegacyCall(
        &self,
        cx: &mut JSContext,
        name_or_index: Option<DOMString>,
    ) -> Option<HTMLCollectionOrElement> {
        self.Item(cx, name_or_index)
    }

    /// <https://html.spec.whatwg.org/multipage/#the-htmlallcollection-interface:supported-property-names>
    fn SupportedPropertyNames(&self, no_gc: &NoGC) -> Vec<DOMString> {
        let mut seen = FxHashSet::default();
        let mut result = vec![];

        for elem in self.collection.elements_iter(no_gc) {
            if let Some(id_atom) = elem.get_id() {
                if seen.insert(id_atom.clone()) {
                    let id_str = TracedDOMString::from(id_atom).root();
                    if !id_str.is_empty() {
                        result.push(id_str);
                    }
                }
            }
            if is_all_named_element(&elem) {
                if let Some(name_atom) = elem.get_name() {
                    if seen.insert(name_atom.clone()) {
                        let name_str = TracedDOMString::from(name_atom).root();
                        if !name_str.is_empty() {
                            result.push(name_str);
                        }
                    }
                }
            }
        }

        result
    }
}
