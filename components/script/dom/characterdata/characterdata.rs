/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! DOM bindings for `CharacterData`.
use std::cell::LazyCell;

use atomic_refcell::{AtomicRef, AtomicRefCell};
use dom_struct::dom_struct;
use js::context::JSContext;
use malloc_size_of::{MallocSizeOf, MallocSizeOfOps};
use script_bindings::codegen::InheritTypes::{CharacterDataTypeId, NodeTypeId, TextTypeId};
use servo_base::text::{AssumeUnder4GB, RangeAny, Utf16CodeUnits, Utf32CodeUnits};

use crate::dom::bindings::cell::AtomicSafeBorrowMut;
use crate::dom::bindings::codegen::Bindings::CharacterDataBinding::CharacterDataMethods;
use crate::dom::bindings::codegen::Bindings::NodeBinding::Node_Binding::NodeMethods;
use crate::dom::bindings::codegen::Bindings::ProcessingInstructionBinding::ProcessingInstructionMethods;
use crate::dom::bindings::codegen::UnionTypes::NodeOrString;
use crate::dom::bindings::error::{Error, ErrorResult, Fallible};
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::root::{DomRoot, LayoutDom};
use crate::dom::bindings::str::{BorrowedDOMString, DOMString};
use crate::dom::cdatasection::CDATASection;
use crate::dom::comment::Comment;
use crate::dom::document::Document;
use crate::dom::element::Element;
use crate::dom::mutationobserver::{Mutation, MutationObserver};
use crate::dom::node::virtualmethods::vtable_for;
use crate::dom::node::{ChildrenMutation, Node, NodeDamage};
use crate::dom::processinginstruction::ProcessingInstruction;
use crate::dom::text::Text;

const SMALL_CHAR_DATA_INLINE_CAP: usize = 22;

/// 24-byte small-string-optimized storage for [`CharacterData::data`].
///
/// - Strings up to 22 UTF-8 bytes are stored inline with zero heap allocation and zero drop work.
/// - Longer immutable strings use a single-allocation `Box<str>`.
/// - Strings mutated via append/replace or accessed through [`CharacterData::data`] promote lazily
///   to `Box<String>` for amortized O(1) growth and `&String` compatibility.
#[derive(Clone, Debug)]
enum SmallCharData {
    Inline {
        len: u8,
        buf: [u8; SMALL_CHAR_DATA_INLINE_CAP],
    },
    Heap(Box<str>),
    Mutable(Box<String>),
}

const _: () = assert!(std::mem::size_of::<SmallCharData>() == 24);

impl SmallCharData {
    #[inline]
    fn from_str(s: &str) -> Self {
        if s.len() <= SMALL_CHAR_DATA_INLINE_CAP {
            let mut buf = [0u8; SMALL_CHAR_DATA_INLINE_CAP];
            buf[..s.len()].copy_from_slice(s.as_bytes());
            Self::Inline {
                len: s.len() as u8,
                buf,
            }
        } else {
            Self::Heap(s.into())
        }
    }

    #[inline]
    fn from_string(s: String) -> Self {
        if s.len() <= SMALL_CHAR_DATA_INLINE_CAP {
            Self::from_str(&s)
        } else {
            Self::Heap(s.into_boxed_str())
        }
    }

    #[inline]
    fn from_dom_string(data: DOMString) -> Self {
        if usize::from(data.len_utf8()) <= SMALL_CHAR_DATA_INLINE_CAP {
            Self::from_str(&data.str())
        } else {
            Self::from_string(String::from(data))
        }
    }

    #[inline]
    #[expect(unsafe_code)]
    fn as_str(&self) -> &str {
        match self {
            Self::Inline { len, buf } => {
                // SAFETY: `Inline` is only constructed and mutated from valid `&str` slices
                // with `usize::from(*len) <= SMALL_CHAR_DATA_INLINE_CAP`.
                unsafe { std::str::from_utf8_unchecked(&buf[..usize::from(*len)]) }
            },
            Self::Heap(s) => s,
            Self::Mutable(s) => s.as_str(),
        }
    }

    #[inline]
    fn push_str(&mut self, extra: &str) {
        if extra.is_empty() {
            return;
        }
        match self {
            Self::Inline { len, buf } => {
                let cur_len = usize::from(*len);
                if let Some(new_len) = cur_len.checked_add(extra.len()) &&
                    new_len <= SMALL_CHAR_DATA_INLINE_CAP
                {
                    buf[cur_len..new_len].copy_from_slice(extra.as_bytes());
                    *len = new_len as u8;
                } else {
                    let mut owned = String::with_capacity(cur_len + extra.len());
                    #[expect(unsafe_code)]
                    let cur_str = unsafe { std::str::from_utf8_unchecked(&buf[..cur_len]) };
                    owned.push_str(cur_str);
                    owned.push_str(extra);
                    *self = Self::Mutable(Box::new(owned));
                }
            },
            Self::Heap(_) => {
                let old = std::mem::replace(
                    self,
                    Self::Inline {
                        len: 0,
                        buf: [0; SMALL_CHAR_DATA_INLINE_CAP],
                    },
                );
                let Self::Heap(boxed) = old else {
                    unreachable!();
                };
                let mut owned = String::from(boxed);
                owned.push_str(extra);
                *self = Self::Mutable(Box::new(owned));
            },
            Self::Mutable(s) => s.push_str(extra),
        }
    }

    #[inline]
    fn set_str(&mut self, data_str: &str) {
        match self {
            Self::Mutable(s) => {
                if s.capacity() > 1024 && data_str.len() < s.capacity() / 4 {
                    *self = Self::from_str(data_str);
                } else {
                    s.clear();
                    s.push_str(data_str);
                }
            },
            Self::Inline { len, buf } if data_str.len() <= SMALL_CHAR_DATA_INLINE_CAP => {
                buf[..data_str.len()].copy_from_slice(data_str.as_bytes());
                *len = data_str.len() as u8;
            },
            _ => {
                if data_str.len() <= SMALL_CHAR_DATA_INLINE_CAP {
                    *self = Self::from_str(data_str);
                } else {
                    *self = Self::Mutable(Box::new(data_str.to_owned()));
                }
            },
        }
    }

    #[inline]
    fn is_mutable(&self) -> bool {
        matches!(self, Self::Mutable(_))
    }

    fn promote_to_mutable(&mut self) {
        if matches!(self, Self::Mutable(_)) {
            return;
        }
        let old = std::mem::replace(
            self,
            Self::Inline {
                len: 0,
                buf: [0; SMALL_CHAR_DATA_INLINE_CAP],
            },
        );
        let owned = match old {
            Self::Inline { .. } => old.as_str().to_owned(),
            Self::Heap(boxed) => String::from(boxed),
            Self::Mutable(_) => unreachable!(),
        };
        *self = Self::Mutable(Box::new(owned));
    }

    #[inline]
    fn as_string(&self) -> &String {
        match self {
            Self::Mutable(s) => s,
            _ => unreachable!("promote_to_mutable must be called before as_string"),
        }
    }
}

impl MallocSizeOf for SmallCharData {
    fn size_of(&self, ops: &mut MallocSizeOfOps) -> usize {
        match self {
            Self::Inline { .. } => 0,
            Self::Heap(s) => s.size_of(ops),
            Self::Mutable(s) => s.size_of(ops),
        }
    }
}

// https://dom.spec.whatwg.org/#characterdata
#[dom_struct]
pub(crate) struct CharacterData {
    node: Node,
    #[no_trace]
    data: AtomicRefCell<SmallCharData>,
}

impl CharacterData {
    pub(crate) fn new_inherited(data: DOMString, document: &Document) -> CharacterData {
        CharacterData {
            node: Node::new_inherited(document),
            data: AtomicRefCell::new(SmallCharData::from_dom_string(data)),
        }
    }

    pub(crate) fn new_inherited_string(data: String, document: &Document) -> CharacterData {
        CharacterData {
            node: Node::new_inherited(document),
            data: AtomicRefCell::new(SmallCharData::from_string(data)),
        }
    }

    #[inline]
    pub(crate) fn new_inherited_str(data: &str, document: &Document) -> CharacterData {
        CharacterData {
            node: Node::new_inherited(document),
            data: AtomicRefCell::new(SmallCharData::from_str(data)),
        }
    }

    pub(crate) fn clone_with_data(
        &self,
        cx: &mut js::context::JSContext,
        data: DOMString,
        document: &Document,
    ) -> DomRoot<Node> {
        match self.upcast::<Node>().type_id() {
            NodeTypeId::CharacterData(CharacterDataTypeId::Comment) => {
                DomRoot::upcast(Comment::new(cx, data, document, None))
            },
            NodeTypeId::CharacterData(CharacterDataTypeId::ProcessingInstruction) => {
                let pi = self.downcast::<ProcessingInstruction>().unwrap();
                DomRoot::upcast(ProcessingInstruction::new(cx, pi.Target(), data, document))
            },
            NodeTypeId::CharacterData(CharacterDataTypeId::Text(TextTypeId::CDATASection)) => {
                DomRoot::upcast(CDATASection::new(cx, data, document))
            },
            NodeTypeId::CharacterData(CharacterDataTypeId::Text(TextTypeId::Text)) => {
                DomRoot::upcast(Text::new(cx, data, document))
            },
            _ => unreachable!(),
        }
    }

    #[inline]
    pub(crate) fn data(&self) -> AtomicRef<'_, String> {
        if !self.data.borrow().is_mutable() {
            self.data.borrow_mut().promote_to_mutable();
        }
        AtomicRef::map(self.data.borrow(), SmallCharData::as_string)
    }

    #[inline]
    pub(crate) fn data_str(&self) -> AtomicRef<'_, str> {
        AtomicRef::map(self.data.borrow(), SmallCharData::as_str)
    }

    #[inline]
    pub(crate) fn append_data(&self, cx: &mut JSContext, data: &str) {
        self.queue_mutation_record(cx);
        self.data.safe_borrow_mut(cx.no_gc()).push_str(data);
        self.content_changed(cx);
    }

    /// Append text directly to a freshly-created detached `Text` node during HTML fragment
    /// parsing, where no observers, live ranges, or layout state can exist yet.
    #[inline]
    pub(crate) fn append_data_unobserved(&self, no_gc: &js::context::NoGC, data: &str) {
        self.data.safe_borrow_mut(no_gc).push_str(data);
    }

    fn content_changed(&self, cx: &mut JSContext) {
        let node = self.upcast::<Node>();
        node.dirty(cx.no_gc(), NodeDamage::Other);

        // If this is a Text node, we might need to re-parse (say, if our parent
        // is a <style> element.) We don't need to if this is a Comment or
        // ProcessingInstruction.
        if self.is::<Text>() &&
            let Some(parent_node) = node.GetParentNode()
        {
            let mutation = ChildrenMutation::ChangeText;
            vtable_for(&parent_node).children_changed(cx, &mutation);
        }
    }

    // Queue a MutationObserver record before changing the content.
    fn queue_mutation_record(&self, cx: &mut JSContext) {
        let mutation = LazyCell::new(|| Mutation::CharacterData {
            old_value: self.data(),
        });
        MutationObserver::queue_a_mutation_record(cx, self.upcast::<Node>(), mutation);
    }

    /// Returns whether `new_range` was successfully set on an existing text run
    pub(crate) fn set_text_run_selection(
        &self,
        new_range: Option<RangeAny<Utf32CodeUnits>>,
        new_paints_caret: bool,
    ) -> bool {
        self.upcast::<Node>()
            .layout_data()
            .borrow()
            .as_ref()
            .is_some_and(|layout_data| {
                layout_data.set_text_run_selection(new_range, new_paints_caret)
            })
    }

    /// Returns the rendered text for this [`CharacterData`].
    pub(crate) fn rendered_text(&self, range: RangeAny<Utf32CodeUnits>) -> Option<String> {
        self.upcast::<Node>()
            .layout_data()
            .borrow()
            .as_ref()
            .and_then(|layout_data| layout_data.rendered_text(range))
    }

    fn finish_set_data(&self, cx: &mut JSContext, old_length: u32) {
        self.content_changed(cx);

        let mut utf16_length = None;
        // TODO: ensure that DOMString’s are under 4 GiB?
        let mut lazy_length = move || {
            *utf16_length.get_or_insert_with(|| {
                Utf16CodeUnits::length_of(AssumeUnder4GB, self.data.borrow().as_str()).0
            })
        };

        let node: &Node = self.upcast();
        let document = node.owner_doc_unrooted(cx.no_gc());
        if let Some(selection) = document.selection() {
            selection.replace_data_steps(node, 0, old_length, &mut lazy_length);
        }
        document.live_range_replace_data_steps(cx.no_gc(), node, 0, old_length, &mut lazy_length);
    }
}

impl CharacterDataMethods<crate::DomTypeHolder> for CharacterData {
    /// <https://dom.spec.whatwg.org/#dom-characterdata-data>
    fn Data(&self) -> DOMString {
        let data = self.data.borrow();
        let s = data.as_str();
        if s.is_empty() {
            DOMString::new()
        } else {
            DOMString::from(s)
        }
    }

    /// <https://dom.spec.whatwg.org/#dom-characterdata-data>
    fn SetData(&self, cx: &mut JSContext, data: DOMString) {
        self.queue_mutation_record(cx);
        let old_length = self.Length();
        *self.data.safe_borrow_mut(cx.no_gc()) = SmallCharData::from_dom_string(data);
        self.finish_set_data(cx, old_length);
    }

    /// <https://dom.spec.whatwg.org/#dom-characterdata-data>
    fn SetDataBorrowed(&self, cx: &mut JSContext, data: BorrowedDOMString<'_>) {
        self.queue_mutation_record(cx);
        let old_length = self.Length();
        {
            let no_gc = cx.no_gc();
            let data_str = data.as_str(no_gc);
            self.data.safe_borrow_mut(no_gc).set_str(data_str);
        }
        self.finish_set_data(cx, old_length);
    }

    /// <https://dom.spec.whatwg.org/#dom-characterdata-length>
    fn Length(&self) -> u32 {
        // TODO: ensure that DOMString’s are under 4 GiB?
        Utf16CodeUnits::length_of(AssumeUnder4GB, self.data.borrow().as_str()).0
    }

    /// <https://dom.spec.whatwg.org/#dom-characterdata-substringdata>
    fn SubstringData(&self, offset: u32, count: u32) -> Fallible<DOMString> {
        let data = self.data.borrow();
        // Step 1.
        let mut substring = String::new();
        let remaining = match split_at_utf16_code_unit_offset(data.as_str(), offset) {
            Ok((_, astral, s)) => {
                // As if we had split the UTF-16 surrogate pair in half
                // and then transcoded that to UTF-8 lossily,
                // since our DOMString is currently strict UTF-8.
                if astral.is_some() {
                    substring += "\u{FFFD}";
                }
                s
            },
            // Step 2.
            Err(()) => {
                return Err(Error::IndexSize(Some(
                    "Offset is greater than the node's length".into(),
                )));
            },
        };
        match split_at_utf16_code_unit_offset(remaining, count) {
            // Steps 3.
            Err(()) => substring += remaining,
            // Steps 4.
            Ok((s, astral, _)) => {
                substring += s;
                // As if we had split the UTF-16 surrogate pair in half
                // and then transcoded that to UTF-8 lossily,
                // since our DOMString is currently strict UTF-8.
                if astral.is_some() {
                    substring += "\u{FFFD}";
                }
            },
        };
        Ok(DOMString::from(substring))
    }

    /// <https://dom.spec.whatwg.org/#dom-characterdata-appenddata>
    fn AppendData(&self, cx: &mut JSContext, data: DOMString) {
        // > The appendData(data) method steps are to replace data of this with this’s length, 0, and data.
        //
        // FIXME(ajeffrey): Efficient append on DOMStrings?
        self.append_data(cx, &data.str());
    }

    /// <https://dom.spec.whatwg.org/#dom-characterdata-insertdata>
    fn InsertData(&self, cx: &mut JSContext, offset: u32, arg: DOMString) -> ErrorResult {
        // > The insertData(offset, data) method steps are to replace data of this with offset, 0, and data.
        self.ReplaceData(cx, offset, 0, arg)
    }

    /// <https://dom.spec.whatwg.org/#dom-characterdata-deletedata>
    fn DeleteData(&self, cx: &mut JSContext, offset: u32, count: u32) -> ErrorResult {
        // > The deleteData(offset, count) method steps are to replace data of this with offset, count, and the empty string.
        self.ReplaceData(cx, offset, count, DOMString::new())
    }

    /// <https://dom.spec.whatwg.org/#dom-characterdata-replacedata>
    fn ReplaceData(
        &self,
        cx: &mut JSContext,
        offset: u32,
        count: u32,
        arg: DOMString,
    ) -> ErrorResult {
        let new_data = {
            let data = self.data.borrow();

            let (prefix, replacement_before, remaining) =
                match split_at_utf16_code_unit_offset(data.as_str(), offset) {
                    Ok((prefix, astral, remaining)) => {
                        // As if we had split the UTF-16 surrogate pair in half
                        // and then transcoded that to UTF-8 lossily,
                        // since our DOMString is currently strict UTF-8.
                        let replacement_before = if astral.is_some() { "\u{FFFD}" } else { "" };
                        (prefix, replacement_before, remaining)
                    },
                    // Step 2.
                    Err(()) => {
                        return Err(Error::IndexSize(Some(
                            "Offset is greater than the node's length".into(),
                        )));
                    },
                };

            let (replacement_after, suffix) =
                match split_at_utf16_code_unit_offset(remaining, count) {
                    // Steps 3.
                    Err(()) => ("", ""),
                    Ok((_, astral, suffix)) => {
                        // As if we had split the UTF-16 surrogate pair in half
                        // and then transcoded that to UTF-8 lossily,
                        // since our DOMString is currently strict UTF-8.
                        let replacement_after = if astral.is_some() { "\u{FFFD}" } else { "" };
                        (replacement_after, suffix)
                    },
                };

            // Step 5 to 7.
            let arg_str = arg.str();
            let total_len = prefix.len() +
                replacement_before.len() +
                arg_str.len() +
                replacement_after.len() +
                suffix.len();
            if total_len <= SMALL_CHAR_DATA_INLINE_CAP {
                let mut buf = [0u8; SMALL_CHAR_DATA_INLINE_CAP];
                let mut cursor = 0;
                for part in [
                    prefix,
                    replacement_before,
                    &*arg_str,
                    replacement_after,
                    suffix,
                ] {
                    let end = cursor + part.len();
                    buf[cursor..end].copy_from_slice(part.as_bytes());
                    cursor = end;
                }
                SmallCharData::Inline {
                    len: cursor as u8,
                    buf,
                }
            } else {
                let mut new_data = String::with_capacity(total_len);
                new_data.push_str(prefix);
                new_data.push_str(replacement_before);
                new_data.push_str(&arg_str);
                new_data.push_str(replacement_after);
                new_data.push_str(suffix);
                SmallCharData::Heap(new_data.into_boxed_str())
            }
        };
        // Step 4: Mutation observers (queued after dropping `self.data.borrow()` above so
        // `queue_mutation_record` can lazily promote `SmallCharData` if an observer is active).
        self.queue_mutation_record(cx);
        *self.data.safe_borrow_mut(cx.no_gc()) = new_data;
        self.content_changed(cx);

        let node = self.upcast::<Node>();

        let mut utf16_length = None;
        // TODO: ensure that DOMString’s are under 4 GiB?
        let mut lazy_length = move || {
            *utf16_length
                .get_or_insert_with(|| Utf16CodeUnits::length_of(AssumeUnder4GB, &arg.str()).0)
        };

        let document = node.owner_doc_unrooted(cx.no_gc());
        if let Some(selection) = document.selection() {
            selection.replace_data_steps(node, offset, count, &mut lazy_length);
        }
        document.live_range_replace_data_steps(cx.no_gc(), node, offset, count, &mut lazy_length);

        // Step 12: If node is a ProcessingInstruction node and piAttributesAlreadyUpdated
        // is false, then update attributes from data given node.
        // TODO: Implement this.

        // Step 13: If node’s parent is non-null, then run the children changed steps for
        // node’s parent.
        // TODO: This is handled above, but it should be handled here.

        Ok(())
    }

    /// <https://dom.spec.whatwg.org/#dom-childnode-before>
    fn Before(&self, cx: &mut JSContext, nodes: Vec<NodeOrString>) -> ErrorResult {
        self.upcast::<Node>().before(cx, nodes)
    }

    /// <https://dom.spec.whatwg.org/#dom-childnode-after>
    fn After(&self, cx: &mut JSContext, nodes: Vec<NodeOrString>) -> ErrorResult {
        self.upcast::<Node>().after(cx, nodes)
    }

    /// <https://dom.spec.whatwg.org/#dom-childnode-replacewith>
    fn ReplaceWith(&self, cx: &mut JSContext, nodes: Vec<NodeOrString>) -> ErrorResult {
        self.upcast::<Node>().replace_with(cx, nodes)
    }

    /// <https://dom.spec.whatwg.org/#dom-childnode-remove>
    fn Remove(&self, cx: &mut JSContext) {
        self.upcast::<Node>().remove_self(cx);
    }

    /// <https://dom.spec.whatwg.org/#dom-nondocumenttypechildnode-previouselementsibling>
    fn GetPreviousElementSibling(&self) -> Option<DomRoot<Element>> {
        self.upcast::<Node>()
            .preceding_siblings()
            .find_map(DomRoot::downcast)
    }

    /// <https://dom.spec.whatwg.org/#dom-nondocumenttypechildnode-nextelementsibling>
    fn GetNextElementSibling(&self) -> Option<DomRoot<Element>> {
        self.upcast::<Node>()
            .following_siblings()
            .find_map(DomRoot::downcast)
    }
}

impl<'dom> LayoutDom<'dom, CharacterData> {
    #[inline]
    pub(crate) fn data_for_layout(self) -> AtomicRef<'dom, str> {
        AtomicRef::map(self.unsafe_get().data.borrow(), SmallCharData::as_str)
    }
}

/// Split the given string at the given position measured in UTF-16 code units from the start.
///
/// * `Err(())` indicates that `offset` if after the end of the string
/// * `Ok((before, None, after))` indicates that `offset` is between Unicode code points.
///   The two string slices are such that:
///   `before == s.to_utf16()[..offset].to_utf8()` and
///   `after == s.to_utf16()[offset..].to_utf8()`
/// * `Ok((before, Some(ch), after))` indicates that `offset` is "in the middle"
///   of a single Unicode code point that would be represented in UTF-16 by a surrogate pair
///   of two 16-bit code units.
///   `ch` is that code point.
///   The two string slices are such that:
///   `before == s.to_utf16()[..offset - 1].to_utf8()` and
///   `after == s.to_utf16()[offset + 1..].to_utf8()`
fn split_at_utf16_code_unit_offset(s: &str, offset: u32) -> Result<(&str, Option<char>, &str), ()> {
    let mut code_units = 0;
    for (i, c) in s.char_indices() {
        if code_units == offset {
            let (a, b) = s.split_at(i);
            return Ok((a, None, b));
        }
        code_units += 1;
        if c > '\u{FFFF}' {
            if code_units == offset {
                debug_assert_eq!(c.len_utf8(), 4);
                warn!("Splitting a surrogate pair in CharacterData API.");
                return Ok((&s[..i], Some(c), &s[i + c.len_utf8()..]));
            }
            code_units += 1;
        }
    }
    if code_units == offset {
        Ok((s, None, ""))
    } else {
        Err(())
    }
}
