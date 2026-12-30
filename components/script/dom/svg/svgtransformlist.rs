/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::Cell;

use dom_struct::dom_struct;
use euclid::default::{Transform2D, Transform3D};
use html5ever::{LocalName, ns};
use js::context::JSContext;
use script_bindings::cell::DomRefCell;
use script_bindings::reflector::{Reflector, reflect_dom_object};
use style::attr::AttrValue;

use crate::dom::bindings::codegen::Bindings::DOMMatrixBinding::DOMMatrix2DInit;
use crate::dom::bindings::codegen::Bindings::SVGTransformListBinding::SVGTransformListMethods;
use crate::dom::bindings::error::{Error, ErrorResult, Fallible};
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{Dom, DomRoot, MutNullableDom};
use crate::dom::dommatrixreadonly::dommatrix2dinit_to_matrix;
use crate::dom::element::Element;
use crate::dom::globalscope::GlobalScope;
use crate::dom::svg::svgtransform::{SVGTransform, parse_svg_transform_list};

/// <https://svgwg.org/svg2-draft/coords.html#InterfaceSVGTransformList>
#[dom_struct]
pub(crate) struct SVGTransformList {
    reflector_: Reflector,
    owner_element: MutNullableDom<Element>,
    #[no_trace]
    attr_name: LocalName,
    read_only: bool,
    items: DomRefCell<Vec<Dom<SVGTransform>>>,
    syncing: Cell<bool>,
    anim_peer: MutNullableDom<SVGTransformList>,
}

impl SVGTransformList {
    fn new_inherited(
        owner_element: Option<&Element>,
        attr_name: LocalName,
        read_only: bool,
    ) -> Self {
        Self {
            reflector_: Reflector::new(),
            owner_element: MutNullableDom::new(owner_element),
            attr_name,
            read_only,
            items: DomRefCell::new(Vec::new()),
            syncing: Cell::new(false),
            anim_peer: Default::default(),
        }
    }

    pub(crate) fn new(
        cx: &mut JSContext,
        global: &GlobalScope,
        owner_element: Option<&Element>,
        attr_name: LocalName,
        read_only: bool,
    ) -> DomRoot<Self> {
        let list = reflect_dom_object(
            cx,
            Box::new(Self::new_inherited(owner_element, attr_name, read_only)),
            global,
        );
        if let Some(element) = owner_element {
            let existing =
                element.get_attribute_string_value_with_namespace(&ns!(), &list.attr_name);
            if let Some(val) = existing {
                list.sync_from_attribute(cx, Some(&val));
            }
        }
        list
    }

    pub(crate) fn set_anim_peer(&self, peer: &SVGTransformList) {
        self.anim_peer.set(Some(peer));
    }

    pub(crate) fn is_syncing(&self) -> bool {
        self.syncing.get()
    }

    fn detach_all_items(&self) {
        let mut items = self.items.borrow_mut();
        for item in items.drain(..) {
            item.set_owner_list(None);
        }
    }

    fn remove_item_ref(&self, target: &SVGTransform) {
        let mut items = self.items.borrow_mut();
        if let Some(pos) = items.iter().position(|item| &**item == target) {
            items.remove(pos);
            target.set_owner_list(None);
        }
    }

    /// Detach `item` from any previous list (or clone if read-only) so it can be inserted into
    /// `self` per SVG 2 list insertion semantics.
    fn prepare_item_for_insertion(&self, item: &SVGTransform) -> DomRoot<SVGTransform> {
        if item.is_read_only() {
            #[expect(unsafe_code)]
            let mut cx = unsafe {
                JSContext::get_from_thread()
                    .expect("SVGTransformList mutation called without active JSContext")
            };
            return item.clone_detached(&mut cx, &self.global(), false);
        }

        if let Some(prev_list) = item.owner_list() {
            prev_list.remove_item_ref(item);
            if &*prev_list != self {
                prev_list.sync_to_attribute();
            }
        }

        DomRoot::from_ref(item)
    }

    pub(crate) fn sync_from_attribute(&self, cx: &mut JSContext, value: Option<&str>) {
        if self.syncing.get() {
            return;
        }
        self.detach_all_items();
        if let Some(text) = value &&
            !text.trim().is_empty()
        {
            let parsed = parse_svg_transform_list(cx, &self.global(), text, self.read_only);
            let mut items = self.items.borrow_mut();
            for item in parsed {
                item.set_owner_list(Some(self));
                items.push(Dom::from_ref(&*item));
            }
        }
    }

    fn sync_anim_peer(&self, cx: &mut JSContext) {
        let Some(anim) = self.anim_peer.get() else {
            return;
        };
        anim.detach_all_items();
        let global = anim.global();
        let source_items: Vec<DomRoot<SVGTransform>> = self
            .items
            .borrow()
            .iter()
            .map(|item| DomRoot::from_ref(&**item))
            .collect();
        let copies: Vec<DomRoot<SVGTransform>> = source_items
            .into_iter()
            .map(|src| {
                let copy = src.clone_detached(cx, &global, true);
                copy.set_owner_list(Some(&anim));
                copy
            })
            .collect();
        let mut anim_items = anim.items.borrow_mut();
        for copy in copies {
            anim_items.push(Dom::from_ref(&*copy));
        }
    }

    pub(crate) fn sync_to_attribute(&self) {
        if self.read_only {
            return;
        }

        #[expect(unsafe_code)]
        let mut cx = unsafe {
            JSContext::get_from_thread()
                .expect("SVGTransformList::sync_to_attribute called without active JSContext")
        };

        self.sync_anim_peer(&mut cx);

        let Some(element) = self.owner_element.get() else {
            return;
        };

        let serialized = {
            let items = self.items.borrow();
            let mut buf = String::with_capacity(items.len().saturating_mul(24));
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    buf.push(' ');
                }
                item.serialize(&mut buf);
            }
            buf
        };

        self.syncing.set(true);
        element.set_attribute_with_namespace(
            &mut cx,
            self.attr_name.clone(),
            AttrValue::String(serialized),
            self.attr_name.clone(),
            ns!(),
            None,
        );
        self.syncing.set(false);
    }
}

impl SVGTransformListMethods<crate::DomTypeHolder> for SVGTransformList {
    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__length>
    fn Length(&self) -> u32 {
        self.items.borrow().len() as u32
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__numberOfItems>
    fn NumberOfItems(&self) -> u32 {
        self.items.borrow().len() as u32
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__clear>
    fn Clear(&self) -> ErrorResult {
        if self.read_only {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransformList is read-only".into(),
            )));
        }
        self.detach_all_items();
        self.sync_to_attribute();
        Ok(())
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__initialize>
    fn Initialize(&self, new_item: &SVGTransform) -> Fallible<DomRoot<SVGTransform>> {
        if self.read_only {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransformList is read-only".into(),
            )));
        }
        let item = self.prepare_item_for_insertion(new_item);
        self.detach_all_items();
        item.set_owner_list(Some(self));
        self.items.borrow_mut().push(Dom::from_ref(&*item));
        self.sync_to_attribute();
        Ok(item)
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__getItem>
    fn GetItem(&self, index: u32) -> Fallible<DomRoot<SVGTransform>> {
        let items = self.items.borrow();
        items
            .get(index as usize)
            .map(|item| DomRoot::from_ref(&**item))
            .ok_or(Error::IndexSize(None))
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__insertItemBefore>
    fn InsertItemBefore(
        &self,
        new_item: &SVGTransform,
        index: u32,
    ) -> Fallible<DomRoot<SVGTransform>> {
        if self.read_only {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransformList is read-only".into(),
            )));
        }
        let item = self.prepare_item_for_insertion(new_item);
        {
            let mut items = self.items.borrow_mut();
            let pos = (index as usize).min(items.len());
            item.set_owner_list(Some(self));
            items.insert(pos, Dom::from_ref(&*item));
        }
        self.sync_to_attribute();
        Ok(item)
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__replaceItem>
    fn ReplaceItem(
        &self,
        new_item: &SVGTransform,
        index: u32,
    ) -> Fallible<DomRoot<SVGTransform>> {
        if self.read_only {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransformList is read-only".into(),
            )));
        }
        let mut idx = index as usize;
        {
            let items = self.items.borrow();
            if idx >= items.len() {
                return Err(Error::IndexSize(None));
            }
            if let Some(existing_pos) = items.iter().position(|item| &**item == new_item) {
                if existing_pos == idx {
                    return Ok(DomRoot::from_ref(new_item));
                }
                if existing_pos < idx {
                    idx -= 1;
                }
            }
        }
        let item = self.prepare_item_for_insertion(new_item);
        {
            let mut items = self.items.borrow_mut();
            if idx >= items.len() {
                return Err(Error::IndexSize(None));
            }
            let old = std::mem::replace(&mut items[idx], Dom::from_ref(&*item));
            old.set_owner_list(None);
            item.set_owner_list(Some(self));
        }
        self.sync_to_attribute();
        Ok(item)
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__removeItem>
    fn RemoveItem(&self, index: u32) -> Fallible<DomRoot<SVGTransform>> {
        if self.read_only {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransformList is read-only".into(),
            )));
        }
        let removed = {
            let mut items = self.items.borrow_mut();
            let idx = index as usize;
            if idx >= items.len() {
                return Err(Error::IndexSize(None));
            }
            let removed = DomRoot::from_ref(&*items.remove(idx));
            removed.set_owner_list(None);
            removed
        };
        self.sync_to_attribute();
        Ok(removed)
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__appendItem>
    fn AppendItem(&self, new_item: &SVGTransform) -> Fallible<DomRoot<SVGTransform>> {
        if self.read_only {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransformList is read-only".into(),
            )));
        }
        let item = self.prepare_item_for_insertion(new_item);
        item.set_owner_list(Some(self));
        self.items.borrow_mut().push(Dom::from_ref(&*item));
        self.sync_to_attribute();
        Ok(item)
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__getItem>
    fn IndexedGetter(&self, index: u32) -> Option<DomRoot<SVGTransform>> {
        self.items
            .borrow()
            .get(index as usize)
            .map(|item| DomRoot::from_ref(&**item))
    }

    /// <https://svgwg.org/svg2-draft/types.html#__svg__SVGNameList__replaceItem>
    fn IndexedSetter(&self, index: u32, new_item: &SVGTransform) -> ErrorResult {
        self.ReplaceItem(new_item, index).map(|_| ())
    }

    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransformList__createSVGTransformFromMatrix>
    fn CreateSVGTransformFromMatrix(
        &self,
        matrix: &DOMMatrix2DInit,
    ) -> Fallible<DomRoot<SVGTransform>> {
        let m = dommatrix2dinit_to_matrix(matrix)?;
        #[expect(unsafe_code)]
        let mut cx = unsafe {
            JSContext::get_from_thread().expect(
                "SVGTransformList::CreateSVGTransformFromMatrix called without active JSContext",
            )
        };
        Ok(SVGTransform::new_from_transform_2d(
            &mut cx,
            &self.global(),
            m,
        ))
    }

    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransformList__consolidate>
    fn Consolidate(&self) -> Fallible<Option<DomRoot<SVGTransform>>> {
        if self.read_only {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransformList is read-only".into(),
            )));
        }
        let len = self.items.borrow().len();
        if len == 0 {
            return Ok(None);
        }
        if len == 1 {
            let item = DomRoot::from_ref(&*self.items.borrow()[0]);
            return Ok(Some(item));
        }

        let combined = {
            let items = self.items.borrow();
            let mut acc = Transform3D::identity();
            for item in items.iter() {
                acc = item.to_transform_3d().then(&acc);
            }
            Transform2D::new(acc.m11, acc.m12, acc.m21, acc.m22, acc.m41, acc.m42)
        };

        #[expect(unsafe_code)]
        let mut cx = unsafe {
            JSContext::get_from_thread()
                .expect("SVGTransformList::Consolidate called without active JSContext")
        };
        let consolidated = SVGTransform::new_from_transform_2d(&mut cx, &self.global(), combined);
        self.detach_all_items();
        consolidated.set_owner_list(Some(self));
        self.items.borrow_mut().push(Dom::from_ref(&*consolidated));
        self.sync_to_attribute();
        Ok(Some(consolidated))
    }
}
