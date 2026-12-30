/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::Cell;
use std::fmt::Write as _;

use dom_struct::dom_struct;
use euclid::default::{Transform2D, Transform3D};
use js::context::JSContext;
use script_bindings::reflector::{Reflector, reflect_dom_object};

use crate::dom::bindings::codegen::Bindings::DOMMatrixBinding::DOMMatrix2DInit;
use crate::dom::bindings::codegen::Bindings::SVGTransformBinding::{
    SVGTransformConstants, SVGTransformMethods,
};
use crate::dom::bindings::error::{Error, ErrorResult};
use crate::dom::bindings::inheritance::Castable;
use crate::dom::bindings::num::Finite;
use crate::dom::bindings::reflector::DomGlobal;
use crate::dom::bindings::root::{DomRoot, MutNullableDom};
use crate::dom::dommatrix::DOMMatrix;
use crate::dom::dommatrixreadonly::{DOMMatrixReadOnly, dommatrix2dinit_to_matrix};
use crate::dom::globalscope::GlobalScope;
use crate::dom::svg::svgtransformlist::SVGTransformList;

/// <https://svgwg.org/svg2-draft/coords.html#InterfaceSVGTransform>
#[dom_struct]
pub(crate) struct SVGTransform {
    reflector_: Reflector,
    transform_type: Cell<u16>,
    angle: Cell<f32>,
    cx: Cell<f32>,
    cy: Cell<f32>,
    a: Cell<f64>,
    b: Cell<f64>,
    c: Cell<f64>,
    d: Cell<f64>,
    e: Cell<f64>,
    f: Cell<f64>,
    matrix: MutNullableDom<DOMMatrix>,
    owner_list: MutNullableDom<SVGTransformList>,
    read_only: Cell<bool>,
}

impl SVGTransform {
    fn new_inherited() -> Self {
        Self {
            reflector_: Reflector::new(),
            transform_type: Cell::new(SVGTransformConstants::SVG_TRANSFORM_MATRIX),
            angle: Cell::new(0.0),
            cx: Cell::new(0.0),
            cy: Cell::new(0.0),
            a: Cell::new(1.0),
            b: Cell::new(0.0),
            c: Cell::new(0.0),
            d: Cell::new(1.0),
            e: Cell::new(0.0),
            f: Cell::new(0.0),
            matrix: Default::default(),
            owner_list: Default::default(),
            read_only: Cell::new(false),
        }
    }

    pub(crate) fn new(cx: &mut JSContext, global: &GlobalScope) -> DomRoot<Self> {
        reflect_dom_object(cx, Box::new(Self::new_inherited()), global)
    }

    pub(crate) fn new_from_transform_2d(
        cx: &mut JSContext,
        global: &GlobalScope,
        m: Transform2D<f64>,
    ) -> DomRoot<Self> {
        let transform = Self::new(cx, global);
        transform.apply_matrix_2d(
            SVGTransformConstants::SVG_TRANSFORM_MATRIX,
            0.0,
            0.0,
            0.0,
            m.m11,
            m.m12,
            m.m21,
            m.m22,
            m.m31,
            m.m32,
        );
        transform
    }

    pub(crate) fn clone_detached(
        &self,
        cx: &mut JSContext,
        global: &GlobalScope,
        read_only: bool,
    ) -> DomRoot<Self> {
        let copy = Self::new(cx, global);
        let (a, b, c, d, e, f, is_mutated_matrix) = self.live_matrix_components();
        let kind = if is_mutated_matrix {
            SVGTransformConstants::SVG_TRANSFORM_MATRIX
        } else {
            self.transform_type.get()
        };
        let angle = if is_mutated_matrix {
            0.0
        } else {
            self.angle.get()
        };
        let cx_val = if is_mutated_matrix {
            0.0
        } else {
            self.cx.get()
        };
        let cy_val = if is_mutated_matrix {
            0.0
        } else {
            self.cy.get()
        };
        copy.apply_matrix_2d(kind, angle, cx_val, cy_val, a, b, c, d, e, f);
        copy.read_only.set(read_only);
        copy
    }

    pub(crate) fn set_read_only(&self, read_only: bool) {
        self.read_only.set(read_only);
    }

    pub(crate) fn is_read_only(&self) -> bool {
        self.read_only.get()
    }

    pub(crate) fn owner_list(&self) -> Option<DomRoot<SVGTransformList>> {
        self.owner_list.get()
    }

    pub(crate) fn set_owner_list(&self, list: Option<&SVGTransformList>) {
        self.owner_list.set(list);
    }

    #[expect(clippy::too_many_arguments)]
    fn apply_matrix_2d(
        &self,
        kind: u16,
        angle: f32,
        cx: f32,
        cy: f32,
        a: f64,
        b: f64,
        c: f64,
        d: f64,
        e: f64,
        f: f64,
    ) {
        self.transform_type.set(kind);
        self.angle.set(angle);
        self.cx.set(cx);
        self.cy.set(cy);
        self.a.set(a);
        self.b.set(b);
        self.c.set(c);
        self.d.set(d);
        self.e.set(e);
        self.f.set(f);

        if let Some(matrix_obj) = self.matrix.get() {
            let ro = matrix_obj.upcast::<DOMMatrixReadOnly>();
            ro.set_matrix(Transform3D::new_2d(a, b, c, d, e, f));
            ro.set_is2D(true);
        }
    }

    fn live_matrix_components(&self) -> (f64, f64, f64, f64, f64, f64, bool) {
        if let Some(matrix_obj) = self.matrix.get() {
            let ro = matrix_obj.upcast::<DOMMatrixReadOnly>();
            let m = ro.matrix();
            let changed = m.m11 != self.a.get() ||
                m.m12 != self.b.get() ||
                m.m21 != self.c.get() ||
                m.m22 != self.d.get() ||
                m.m41 != self.e.get() ||
                m.m42 != self.f.get();
            (m.m11, m.m12, m.m21, m.m22, m.m41, m.m42, changed)
        } else {
            (
                self.a.get(),
                self.b.get(),
                self.c.get(),
                self.d.get(),
                self.e.get(),
                self.f.get(),
                false,
            )
        }
    }

    pub(crate) fn to_transform_3d(&self) -> Transform3D<f64> {
        let (a, b, c, d, e, f, _) = self.live_matrix_components();
        Transform3D::new_2d(a, b, c, d, e, f)
    }

    fn notify_owner_list(&self) {
        if let Some(list) = self.owner_list.get() {
            list.sync_to_attribute();
        }
    }

    pub(crate) fn serialize(&self, out: &mut String) {
        let (a, b, c, d, e, f, is_mutated_matrix) = self.live_matrix_components();
        let kind = if is_mutated_matrix {
            SVGTransformConstants::SVG_TRANSFORM_MATRIX
        } else {
            self.transform_type.get()
        };

        match kind {
            SVGTransformConstants::SVG_TRANSFORM_TRANSLATE => {
                if f == 0.0 {
                    let _ = write!(out, "translate({e})");
                } else {
                    let _ = write!(out, "translate({e}, {f})");
                }
            },
            SVGTransformConstants::SVG_TRANSFORM_SCALE => {
                if a == d {
                    let _ = write!(out, "scale({a})");
                } else {
                    let _ = write!(out, "scale({a}, {d})");
                }
            },
            SVGTransformConstants::SVG_TRANSFORM_ROTATE => {
                let angle = self.angle.get();
                let cx = self.cx.get();
                let cy = self.cy.get();
                if cx == 0.0 && cy == 0.0 {
                    let _ = write!(out, "rotate({angle})");
                } else {
                    let _ = write!(out, "rotate({angle}, {cx}, {cy})");
                }
            },
            SVGTransformConstants::SVG_TRANSFORM_SKEWX => {
                let angle = self.angle.get();
                let _ = write!(out, "skewX({angle})");
            },
            SVGTransformConstants::SVG_TRANSFORM_SKEWY => {
                let angle = self.angle.get();
                let _ = write!(out, "skewY({angle})");
            },
            _ => {
                let _ = write!(out, "matrix({a}, {b}, {c}, {d}, {e}, {f})");
            },
        }
    }

    fn set_rotate_internal(&self, angle: f32, cx: f32, cy: f32) {
        let rad = (angle as f64).to_radians();
        let cos = rad.cos();
        let sin = rad.sin();
        let cx64 = cx as f64;
        let cy64 = cy as f64;
        let e = cx64 * (1.0 - cos) + cy64 * sin;
        let f = cy64 * (1.0 - cos) - cx64 * sin;
        self.apply_matrix_2d(
            SVGTransformConstants::SVG_TRANSFORM_ROTATE,
            angle,
            cx,
            cy,
            cos,
            sin,
            -sin,
            cos,
            e,
            f,
        );
    }

    fn set_translate_internal(&self, tx: f32, ty: f32) {
        self.apply_matrix_2d(
            SVGTransformConstants::SVG_TRANSFORM_TRANSLATE,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            tx as f64,
            ty as f64,
        );
    }

    fn set_scale_internal(&self, sx: f32, sy: f32) {
        self.apply_matrix_2d(
            SVGTransformConstants::SVG_TRANSFORM_SCALE,
            0.0,
            0.0,
            0.0,
            sx as f64,
            0.0,
            0.0,
            sy as f64,
            0.0,
            0.0,
        );
    }

    fn set_skew_x_internal(&self, angle: f32) -> ErrorResult {
        let rem = (angle as f64).rem_euclid(180.0);
        if (rem - 90.0).abs() < 1e-6 {
            return Err(Error::InvalidAccess(Some(
                "skewX angle cannot be an odd multiple of 90 degrees".into(),
            )));
        }
        let tan = (angle as f64).to_radians().tan();
        if !tan.is_finite() {
            return Err(Error::InvalidAccess(Some(
                "skewX angle produced non-finite tangent".into(),
            )));
        }
        self.apply_matrix_2d(
            SVGTransformConstants::SVG_TRANSFORM_SKEWX,
            angle,
            0.0,
            0.0,
            1.0,
            0.0,
            tan,
            1.0,
            0.0,
            0.0,
        );
        Ok(())
    }

    fn set_skew_y_internal(&self, angle: f32) -> ErrorResult {
        let rem = (angle as f64).rem_euclid(180.0);
        if (rem - 90.0).abs() < 1e-6 {
            return Err(Error::InvalidAccess(Some(
                "skewY angle cannot be an odd multiple of 90 degrees".into(),
            )));
        }
        let tan = (angle as f64).to_radians().tan();
        if !tan.is_finite() {
            return Err(Error::InvalidAccess(Some(
                "skewY angle produced non-finite tangent".into(),
            )));
        }
        self.apply_matrix_2d(
            SVGTransformConstants::SVG_TRANSFORM_SKEWY,
            angle,
            0.0,
            0.0,
            1.0,
            tan,
            0.0,
            1.0,
            0.0,
            0.0,
        );
        Ok(())
    }
}

impl SVGTransformMethods<crate::DomTypeHolder> for SVGTransform {
    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransform__type>
    fn Type(&self) -> u16 {
        let (_, _, _, _, _, _, is_mutated_matrix) = self.live_matrix_components();
        if is_mutated_matrix {
            SVGTransformConstants::SVG_TRANSFORM_MATRIX
        } else {
            self.transform_type.get()
        }
    }

    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransform__matrix>
    fn Matrix(&self) -> DomRoot<DOMMatrix> {
        self.matrix.or_init(|| {
            #[expect(unsafe_code)]
            let mut cx = unsafe {
                JSContext::get_from_thread()
                    .expect("SVGTransform::Matrix called without active JSContext")
            };
            let matrix = Transform3D::new_2d(
                self.a.get(),
                self.b.get(),
                self.c.get(),
                self.d.get(),
                self.e.get(),
                self.f.get(),
            );
            DOMMatrix::new(&mut cx, &self.global(), true, matrix)
        })
    }

    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransform__angle>
    fn Angle(&self) -> Finite<f32> {
        let (_, _, _, _, _, _, is_mutated_matrix) = self.live_matrix_components();
        let angle = if is_mutated_matrix {
            0.0
        } else {
            self.angle.get()
        };
        Finite::wrap(angle)
    }

    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransform__setMatrix>
    fn SetMatrix(&self, matrix: &DOMMatrix2DInit) -> ErrorResult {
        if self.read_only.get() {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransform is read-only".into(),
            )));
        }
        let m = dommatrix2dinit_to_matrix(matrix)?;
        self.apply_matrix_2d(
            SVGTransformConstants::SVG_TRANSFORM_MATRIX,
            0.0,
            0.0,
            0.0,
            m.m11,
            m.m12,
            m.m21,
            m.m22,
            m.m31,
            m.m32,
        );
        self.notify_owner_list();
        Ok(())
    }

    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransform__setTranslate>
    fn SetTranslate(&self, tx: Finite<f32>, ty: Finite<f32>) -> ErrorResult {
        if self.read_only.get() {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransform is read-only".into(),
            )));
        }
        self.set_translate_internal(*tx, *ty);
        self.notify_owner_list();
        Ok(())
    }

    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransform__setScale>
    fn SetScale(&self, sx: Finite<f32>, sy: Finite<f32>) -> ErrorResult {
        if self.read_only.get() {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransform is read-only".into(),
            )));
        }
        self.set_scale_internal(*sx, *sy);
        self.notify_owner_list();
        Ok(())
    }

    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransform__setRotate>
    fn SetRotate(&self, angle: Finite<f32>, cx: Finite<f32>, cy: Finite<f32>) -> ErrorResult {
        if self.read_only.get() {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransform is read-only".into(),
            )));
        }
        self.set_rotate_internal(*angle, *cx, *cy);
        self.notify_owner_list();
        Ok(())
    }

    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransform__setSkewX>
    fn SetSkewX(&self, angle: Finite<f32>) -> ErrorResult {
        if self.read_only.get() {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransform is read-only".into(),
            )));
        }
        self.set_skew_x_internal(*angle)?;
        self.notify_owner_list();
        Ok(())
    }

    /// <https://svgwg.org/svg2-draft/coords.html#__svg__SVGTransform__setSkewY>
    fn SetSkewY(&self, angle: Finite<f32>) -> ErrorResult {
        if self.read_only.get() {
            return Err(Error::NoModificationAllowed(Some(
                "SVGTransform is read-only".into(),
            )));
        }
        self.set_skew_y_internal(*angle)?;
        self.notify_owner_list();
        Ok(())
    }
}

/// Parse an SVG transform list attribute string (e.g. `"translate(10, 20) rotate(45)"`) into
/// `SVGTransform` items.
pub(crate) fn parse_svg_transform_list(
    cx: &mut JSContext,
    global: &GlobalScope,
    input: &str,
    read_only: bool,
) -> Vec<DomRoot<SVGTransform>> {
    let mut results = Vec::new();
    let mut rest = input.trim();

    while !rest.is_empty() {
        rest = rest.trim_start_matches(|c: char| c.is_ascii_whitespace() || c == ',');
        if rest.is_empty() {
            break;
        }
        let Some(open_paren) = rest.find('(') else {
            break;
        };
        let fn_name = rest[..open_paren].trim();
        let after_open = &rest[open_paren + 1..];
        let Some(close_paren) = after_open.find(')') else {
            break;
        };
        let args_str = &after_open[..close_paren];
        rest = &after_open[close_paren + 1..];

        let mut args = Vec::with_capacity(6);
        let mut parse_ok = true;
        for token in args_str
            .split(|c: char| c.is_ascii_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
        {
            match token.parse::<f64>() {
                Ok(v) if v.is_finite() => args.push(v),
                _ => {
                    parse_ok = false;
                    break;
                },
            }
        }
        if !parse_ok {
            break;
        }

        let item = SVGTransform::new(cx, global);
        let valid = match fn_name {
            "matrix" if args.len() == 6 => {
                item.apply_matrix_2d(
                    SVGTransformConstants::SVG_TRANSFORM_MATRIX,
                    0.0,
                    0.0,
                    0.0,
                    args[0],
                    args[1],
                    args[2],
                    args[3],
                    args[4],
                    args[5],
                );
                true
            },
            "translate" if args.len() == 1 || args.len() == 2 => {
                let tx = args[0] as f32;
                let ty = args.get(1).copied().unwrap_or(0.0) as f32;
                item.set_translate_internal(tx, ty);
                true
            },
            "scale" if args.len() == 1 || args.len() == 2 => {
                let sx = args[0] as f32;
                let sy = args.get(1).copied().unwrap_or(args[0]) as f32;
                item.set_scale_internal(sx, sy);
                true
            },
            "rotate" if args.len() == 1 || args.len() == 3 => {
                let angle = args[0] as f32;
                let cx_val = args.get(1).copied().unwrap_or(0.0) as f32;
                let cy_val = args.get(2).copied().unwrap_or(0.0) as f32;
                item.set_rotate_internal(angle, cx_val, cy_val);
                true
            },
            "skewX" if args.len() == 1 => item.set_skew_x_internal(args[0] as f32).is_ok(),
            "skewY" if args.len() == 1 => item.set_skew_y_internal(args[0] as f32).is_ok(),
            _ => false,
        };
        if !valid {
            break;
        }
        item.set_read_only(read_only);
        results.push(item);
    }

    results
}
