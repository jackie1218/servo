/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use dom_struct::dom_struct;
use html5ever::{LocalName, ns};
use js::context::JSContext;
use script_bindings::reflector::{Reflector, reflect_dom_object};
use stylo_atoms::Atom;

use crate::dom::bindings::codegen::Bindings::DOMTokenListBinding::DOMTokenListMethods;
use crate::dom::bindings::error::{Error, ErrorResult, Fallible};
use crate::dom::bindings::root::{Dom, DomRoot};
use crate::dom::bindings::str::DOMString;
use crate::dom::element::Element;
use crate::dom::node::NodeTraits;

#[dom_struct]
pub(crate) struct DOMTokenList {
    reflector_: Reflector,
    element: Dom<Element>,
    #[no_trace]
    local_name: LocalName,
    #[no_trace]
    supported_tokens: Option<Vec<Atom>>,
}

impl DOMTokenList {
    pub(crate) fn new_inherited(
        element: &Element,
        local_name: LocalName,
        supported_tokens: Option<Vec<Atom>>,
    ) -> DOMTokenList {
        DOMTokenList {
            reflector_: Reflector::new(),
            element: Dom::from_ref(element),
            local_name,
            supported_tokens,
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        element: &Element,
        local_name: &LocalName,
        supported_tokens: Option<Vec<Atom>>,
    ) -> DomRoot<DOMTokenList> {
        reflect_dom_object(
            cx,
            Box::new(DOMTokenList::new_inherited(
                element,
                local_name.clone(),
                supported_tokens,
            )),
            &*element.owner_window(),
        )
    }

    fn check_token_exceptions(&self, token: DOMString) -> Fallible<Atom> {
        if token.is_empty() {
            return Err(Error::Syntax(Some("Token is empty".into())));
        }
        if token.contains_html_space_characters() {
            return Err(Error::InvalidCharacter(Some(
                "Token contains whitespace".into(),
            )));
        }
        Ok(Atom::from(token))
    }

    /// Returns `true` when skipping a no-op attribute write is 100% indistinguishable from
    /// running the update steps: no `MutationObserver` is active on the window, the element is
    /// not a custom element, and either the attribute is absent (with an empty token set) or its
    /// raw value is already equal to the ordered-set serialization of its tokens.
    fn can_skip_noop_update(&self) -> bool {
        if self.element.is_custom() || self.element.owner_window().get_exists_mut_observer() {
            return false;
        }
        self.element
            .with_attribute(&ns!(), &self.local_name, |attr| {
                let value = attr.value();
                let raw: &str = value.as_ref();
                let tokens = value.as_tokens();
                let mut expected_len = 0usize;
                for (i, token) in tokens.iter().enumerate() {
                    if i > 0 {
                        expected_len += 1;
                    }
                    expected_len += token.len();
                }
                if raw.len() != expected_len {
                    return false;
                }
                let mut rest = raw;
                for (i, token) in tokens.iter().enumerate() {
                    if i > 0 {
                        let Some(after_space) = rest.strip_prefix(' ') else {
                            return false;
                        };
                        rest = after_space;
                    }
                    let Some(after_token) = rest.strip_prefix(&**token) else {
                        return false;
                    };
                    rest = after_token;
                }
                rest.is_empty()
            })
            .unwrap_or(true)
    }

    /// <https://dom.spec.whatwg.org/#concept-dtl-update>
    fn perform_update_steps(&self, cx: &mut JSContext, atoms: Vec<Atom>) {
        // Step 1
        if !self.element.has_attribute(&self.local_name) && atoms.is_empty() {
            return;
        }
        // step 2
        self.element
            .set_attribute(cx, &self.local_name, atoms.into())
    }

    /// <https://dom.spec.whatwg.org/#concept-domtokenlist-validation>
    fn validation_steps(&self, token: DOMString) -> Fallible<bool> {
        match &self.supported_tokens {
            None => Err(Error::Type(
                c"This attribute has no supported tokens".to_owned(),
            )),
            Some(supported_tokens) => {
                let token = Atom::from(token).to_ascii_lowercase();
                Ok(supported_tokens.contains(&token))
            },
        }
    }
}

/// <https://dom.spec.whatwg.org/#domtokenlist>
impl DOMTokenListMethods<crate::DomTypeHolder> for DOMTokenList {
    /// <https://dom.spec.whatwg.org/#dom-domtokenlist-length>
    fn Length(&self) -> u32 {
        self.element
            .with_tokenlist_attribute(&self.local_name, |tokens| tokens.len() as u32)
            .unwrap_or(0)
    }

    /// <https://dom.spec.whatwg.org/#dom-domtokenlist-item>
    fn Item(&self, index: u32) -> Option<DOMString> {
        self.element
            .with_tokenlist_attribute(&self.local_name, |tokens| {
                tokens
                    .get(index as usize)
                    .map(|token| DOMString::from(&**token))
            })
            .flatten()
    }

    /// <https://dom.spec.whatwg.org/#dom-domtokenlist-contains>
    fn Contains(&self, token: DOMString) -> bool {
        self.element
            .any_tokenlist_attribute(&self.local_name, |atom| **atom == *token)
    }

    /// <https://dom.spec.whatwg.org/#dom-domtokenlist-add>
    fn Add(&self, cx: &mut JSContext, tokens: Vec<DOMString>) -> ErrorResult {
        if tokens.len() == 1 {
            let token = self.check_token_exceptions(tokens.into_iter().next().unwrap())?;
            if self
                .element
                .any_tokenlist_attribute(&self.local_name, |atom| *atom == token) &&
                self.can_skip_noop_update()
            {
                return Ok(());
            }
            let mut atoms = self.element.get_tokenlist_attribute(&self.local_name);
            if !atoms.contains(&token) {
                atoms.push(token);
            }
            self.perform_update_steps(cx, atoms);
            return Ok(());
        }

        let mut atoms = self.element.get_tokenlist_attribute(&self.local_name);
        let mut changed = false;
        for token in tokens {
            let token = self.check_token_exceptions(token)?;
            if !atoms.contains(&token) {
                atoms.push(token);
                changed = true;
            }
        }
        if !changed && self.can_skip_noop_update() {
            return Ok(());
        }
        self.perform_update_steps(cx, atoms);
        Ok(())
    }

    /// <https://dom.spec.whatwg.org/#dom-domtokenlist-remove>
    fn Remove(&self, cx: &mut JSContext, tokens: Vec<DOMString>) -> ErrorResult {
        if tokens.len() == 1 {
            let token = self.check_token_exceptions(tokens.into_iter().next().unwrap())?;
            if !self
                .element
                .any_tokenlist_attribute(&self.local_name, |atom| *atom == token) &&
                self.can_skip_noop_update()
            {
                return Ok(());
            }
            let mut atoms = self.element.get_tokenlist_attribute(&self.local_name);
            if let Some(index) = atoms.iter().position(|atom| *atom == token) {
                atoms.remove(index);
            }
            self.perform_update_steps(cx, atoms);
            return Ok(());
        }

        let mut atoms = self.element.get_tokenlist_attribute(&self.local_name);
        let mut changed = false;
        for token in tokens {
            let token = self.check_token_exceptions(token)?;
            if let Some(index) = atoms.iter().position(|atom| *atom == token) {
                atoms.remove(index);
                changed = true;
            }
        }
        if !changed && self.can_skip_noop_update() {
            return Ok(());
        }
        self.perform_update_steps(cx, atoms);
        Ok(())
    }

    /// <https://dom.spec.whatwg.org/#dom-domtokenlist-toggle>
    fn Toggle(&self, cx: &mut JSContext, token: DOMString, force: Option<bool>) -> Fallible<bool> {
        let token = self.check_token_exceptions(token)?;
        let mut atoms = self.element.get_tokenlist_attribute(&self.local_name);
        match atoms.iter().position(|atom| *atom == token) {
            Some(index) => match force {
                Some(true) => Ok(true),
                _ => {
                    atoms.remove(index);
                    self.perform_update_steps(cx, atoms);
                    Ok(false)
                },
            },
            None => match force {
                Some(false) => Ok(false),
                _ => {
                    atoms.push(token);
                    self.perform_update_steps(cx, atoms);
                    Ok(true)
                },
            },
        }
    }

    /// <https://dom.spec.whatwg.org/#dom-domtokenlist-value>
    fn Value(&self) -> DOMString {
        self.element.get_string_attribute(&self.local_name)
    }

    /// <https://dom.spec.whatwg.org/#dom-domtokenlist-value>
    fn SetValue(&self, cx: &mut JSContext, value: DOMString) {
        self.element
            .set_tokenlist_attribute(cx, &self.local_name, value);
    }

    /// <https://dom.spec.whatwg.org/#dom-domtokenlist-replace>
    fn Replace(
        &self,
        cx: &mut JSContext,
        token: DOMString,
        new_token: DOMString,
    ) -> Fallible<bool> {
        if token.is_empty() || new_token.is_empty() {
            // Step 1.
            return Err(Error::Syntax(Some("Token is empty".into())));
        }
        if token.contains_html_space_characters() || new_token.contains_html_space_characters() {
            // Step 2.
            return Err(Error::InvalidCharacter(Some(
                "Token contains whitespace".into(),
            )));
        }
        // Steps 3-4.
        let token = Atom::from(token);
        let new_token = Atom::from(new_token);
        let mut atoms = self.element.get_tokenlist_attribute(&self.local_name);
        let mut result = false;
        if let Some(pos) = atoms.iter().position(|atom| *atom == token) {
            match atoms.iter().position(|atom| *atom == new_token) {
                Some(redundant_pos) if redundant_pos > pos => {
                    // The replacement is already in the list, later,
                    // so we perform the replacement and remove the
                    // later copy.
                    atoms[pos] = new_token;
                    atoms.remove(redundant_pos);
                },
                Some(redundant_pos) if redundant_pos < pos => {
                    // The replacement is already in the list, earlier,
                    // so we remove the index where we'd be putting the
                    // later copy.
                    atoms.remove(pos);
                },
                Some(_) => {
                    // Else we are replacing the token with itself, nothing to change
                },
                None => {
                    // The replacement is not in the list already
                    atoms[pos] = new_token;
                },
            }

            // Step 5.
            self.perform_update_steps(cx, atoms);
            result = true;
        }
        Ok(result)
    }

    /// <https://dom.spec.whatwg.org/#dom-domtokenlist-supports>
    fn Supports(&self, token: DOMString) -> Fallible<bool> {
        self.validation_steps(token)
    }

    // check-tidy: no specs after this line
    fn IndexedGetter(&self, index: u32) -> Option<DOMString> {
        self.Item(index)
    }
}
