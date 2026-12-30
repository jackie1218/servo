/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::collections::HashMap;
use std::default::Default;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::str::FromStr;
use std::sync::{Arc, LazyLock, Mutex};

use euclid::Angle;
use euclid::approxeq::ApproxEq;
use euclid::default::{Point2D, Rect, Size2D, Transform2D};
use fonts_traits::{FontDataAndIndex, FontIdentifier};
use kurbo::{BezPath, ParamCurveNearest as _, PathEl, Point, Shape, Triangle};
use malloc_size_of::MallocSizeOf;
use malloc_size_of_derive::MallocSizeOf;
use pixels::SharedSnapshot;
use serde::{Deserialize, Serialize};
use servo_base::Epoch;
use servo_base::generic_channel::GenericSender;
use strum::{Display, EnumString};
use style::color::AbsoluteColor;
use webrender_api::ImageKey;

/// Cubic Bézier control point distance factor `4 * (sqrt(2) - 1) / 3` for a quarter circle.
const CIRCLE_KAPPA: f64 = 0.5522847498307936;

/// Shared empty [`BezPath`] sentinel so [`Path::new`] and [`Path::clear`] (when shared)
/// perform zero heap allocations.
static EMPTY_BEZ_PATH: LazyLock<Arc<BezPath>> = LazyLock::new(|| Arc::new(BezPath::new()));

/// Lightweight analytic primitive hint tracked alongside [`Path`]'s [`BezPath`].
///
/// Enables both the GPU Canvas 2D backend (instanced analytic SDF shaders) and the CPU
/// `vello_cpu` backend (analytic circular ring expansion bypassing `kurbo::stroke_with`)
/// to recognize single lines, circular arcs, and pie wedges in O(1). Cleared automatically
/// on any non-matching path mutation.
#[derive(Clone, Copy, Debug, Deserialize, MallocSizeOf, PartialEq, Serialize)]
pub enum SimplePathHint {
    /// A single straight line segment: `moveTo(x0, y0); lineTo(x1, y1)`.
    Line {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
    },
    /// A single unclosed circular arc built on an empty path (`radius > 0`, `rotation == 0`,
    /// `start_angle` normalized to `[0, TAU)`, `sweep` signed in `[-TAU, TAU]`).
    CircularArc {
        cx: f64,
        cy: f64,
        radius: f64,
        start_angle: f64,
        sweep: f64,
    },
    /// A single circular pie wedge (`moveTo(cx, cy); arc(cx, cy, r, ...); [lineTo(cx, cy);] [closePath]`
    /// or `arc(cx, cy, r, ...); lineTo(cx, cy); [closePath]`). Only valid for `fill()`!
    PieWedge {
        cx: f64,
        cy: f64,
        radius: f64,
        start_angle: f64,
        sweep: f64,
    },
}

#[derive(Clone, Debug)]
pub struct Path(pub Arc<BezPath>, Option<SimplePathHint>);

impl Default for Path {
    fn default() -> Self {
        Self::new()
    }
}

impl Serialize for Path {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (self.0.as_ref(), self.1).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Path {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (bez, hint) = <(BezPath, Option<SimplePathHint>)>::deserialize(deserializer)?;
        if bez.is_empty() {
            Ok(Self::new())
        } else {
            Ok(Self(Arc::new(bez), hint))
        }
    }
}

impl MallocSizeOf for Path {
    fn size_of(&self, ops: &mut malloc_size_of::MallocSizeOfOps) -> usize {
        if ops.have_seen_ptr(Arc::as_ptr(&self.0)) {
            0
        } else {
            std::mem::size_of_val(self.0.elements())
        }
    }
}

#[derive(Debug)]
pub struct IndexSizeError;

#[derive(Clone, Copy, Debug)]
pub struct RoundRectRadius {
    pub x: f64,
    pub y: f64,
}

pub enum RangeError {
    /// `radii` was not a list of size one, two, three, or four.
    InvalidSize,
    /// A radius was negative.
    NegativeRadius,
}

impl Path {
    pub fn new() -> Self {
        Self(Arc::clone(&EMPTY_BEZ_PATH), None)
    }

    pub fn from_svg(s: &str) -> Self {
        let bez = BezPath::from_svg(s).unwrap_or_default();
        if bez.is_empty() {
            Self::new()
        } else {
            Self(Arc::new(bez), None)
        }
    }

    #[inline]
    pub fn as_bez_path(&self) -> &BezPath {
        &self.0
    }

    #[inline]
    pub fn simple_hint(&self) -> Option<SimplePathHint> {
        self.1
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Clear all elements from this path, reusing the underlying allocation when uniquely owned
    /// and avoiding cloning shared elements when referenced by queued canvas commands.
    #[inline]
    pub fn clear(&mut self) {
        self.1 = None;
        if let Some(bez) = Arc::get_mut(&mut self.0) {
            bez.truncate(0);
        } else {
            self.0 = Arc::clone(&EMPTY_BEZ_PATH);
        }
    }

    pub fn extend_from_path(&mut self, other: &Path) {
        if other.is_empty() {
            return;
        }
        let was_empty = self.is_empty();
        let bez = self.make_mut_with_capacity(other.0.elements().len());
        bez.extend(other.0.elements().iter().copied());
        self.1 = if was_empty { other.1 } else { None };
    }

    #[inline]
    fn make_mut(&mut self) -> &mut BezPath {
        if self.0.elements().is_empty() && Arc::strong_count(&self.0) > 1 {
            self.0 = Arc::new(BezPath::new());
            return Arc::get_mut(&mut self.0).unwrap();
        }
        Arc::make_mut(&mut self.0)
    }

    #[inline]
    fn make_mut_with_capacity(&mut self, capacity: usize) -> &mut BezPath {
        if self.0.elements().is_empty() && Arc::strong_count(&self.0) > 1 {
            self.0 = Arc::new(BezPath::with_capacity(capacity));
            return Arc::get_mut(&mut self.0).unwrap();
        }
        Arc::make_mut(&mut self.0)
    }

    pub fn transform(&mut self, transform: Transform2D<f64>) {
        if self.0.elements().is_empty() {
            return;
        }
        self.1 = None;
        self.make_mut().apply_affine(transform.into());
    }

    /// <https://html.spec.whatwg.org/multipage/#ensure-there-is-a-subpath>
    pub fn ensure_there_is_a_subpath(&mut self, x: f64, y: f64) {
        // The user agent must check to see if the path has its need new subpath flag set.
        if self.0.elements().is_empty() {
            // If it does, then the user agent must create a new subpath with the point (x, y)
            // as its first (and only) point,
            // as if the moveTo() method had been called,
            // and must then unset the path's need new subpath flag.
            self.1 = None;
            self.make_mut().move_to((x, y));
        }
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-closepath>
    pub fn close_path(&mut self) {
        // must do nothing if the object's path has no subpaths
        if matches!(self.0.elements().last(), None | Some(PathEl::ClosePath)) {
            return;
        }
        // Closing a PieWedge preserves its filled sector geometry; any other primitive
        // (e.g. a bare CircularArc, whose closePath adds a chord) clears the hint.
        if !matches!(self.1, Some(SimplePathHint::PieWedge { .. })) {
            self.1 = None;
        }
        // Otherwise, it must mark the last subpath as closed,
        // create a new subpath whose first point is the same as the previous subpath's first point,
        // and finally add this new subpath to the path.
        self.make_mut().close_path();
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-moveto>
    pub fn move_to(&mut self, x: f64, y: f64) {
        // Step 1. If either of the arguments are infinite or NaN, then return.
        if !(x.is_finite() && y.is_finite()) {
            return;
        }

        // Step 2. Create a new subpath with the specified point as its first (and only) point.
        self.1 = None;
        self.make_mut().move_to((x, y));
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-lineto>
    pub fn line_to(&mut self, x: f64, y: f64) {
        // Step 1. If either of the arguments are infinite or NaN, then return.
        if !(x.is_finite() && y.is_finite()) {
            return;
        }

        // Step 2. If the object's path has no subpaths, then ensure there is a subpath for (x, y).
        if self.0.elements().is_empty() {
            self.move_to(x, y);
            return;
        }

        let next_hint = match (self.0.elements(), self.1) {
            ([PathEl::MoveTo(p0)], None) => Some(SimplePathHint::Line {
                x0: p0.x,
                y0: p0.y,
                x1: x,
                y1: y,
            }),
            (
                _,
                Some(SimplePathHint::CircularArc {
                    cx,
                    cy,
                    radius,
                    start_angle,
                    sweep,
                }),
            ) if (x - cx).abs() < 1e-6 && (y - cy).abs() < 1e-6 => {
                Some(SimplePathHint::PieWedge {
                    cx,
                    cy,
                    radius,
                    start_angle,
                    sweep,
                })
            },
            (
                _,
                Some(
                    wedge @ SimplePathHint::PieWedge {
                        cx,
                        cy,
                        ..
                    },
                ),
            ) if (x - cx).abs() < 1e-6 && (y - cy).abs() < 1e-6 => Some(wedge),
            _ => None,
        };

        // Step 3. Otherwise, connect the last point in the subpath to the given point (x, y) using a straight line,
        // and then add the given point (x, y) to the subpath.
        self.make_mut().line_to((x, y));
        self.1 = next_hint;
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-quadraticcurveto>
    pub fn quadratic_curve_to(&mut self, cpx: f64, cpy: f64, x: f64, y: f64) {
        // Step 1. If any of the arguments are infinite or NaN, then return.
        if !(cpx.is_finite() && cpy.is_finite() && x.is_finite() && y.is_finite()) {
            return;
        }

        // Step 2. Ensure there is a subpath for (cpx, cpy).
        self.ensure_there_is_a_subpath(cpx, cpy);

        // 3. Connect the last point in the subpath to the given point (x, y)
        // using a quadratic Bézier curve with control point (cpx, cpy). [BEZIER]
        // 4. Add the given point (x, y) to the subpath.
        self.1 = None;
        self.make_mut().quad_to((cpx, cpy), (x, y));
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-beziercurveto>
    pub fn bezier_curve_to(&mut self, cp1x: f64, cp1y: f64, cp2x: f64, cp2y: f64, x: f64, y: f64) {
        // Step 1. If any of the arguments are infinite or NaN, then return.
        if !(cp1x.is_finite() &&
            cp1y.is_finite() &&
            cp2x.is_finite() &&
            cp2y.is_finite() &&
            x.is_finite() &&
            y.is_finite())
        {
            return;
        }

        // Step 2. Ensure there is a subpath for (cp1x, cp1y).
        self.ensure_there_is_a_subpath(cp1x, cp1y);

        // Step 3. Connect the last point in the subpath to the given point (x, y)
        // using a cubic Bézier curve with control points (cp1x, cp1y) and (cp2x, cp2y). [BEZIER]
        // Step 4. Add the point (x, y) to the subpath.
        self.1 = None;
        self.make_mut().curve_to((cp1x, cp1y), (cp2x, cp2y), (x, y));
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-arcto>
    pub fn arc_to(
        &mut self,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        radius: f64,
    ) -> Result<(), IndexSizeError> {
        // Step 1. If any of the arguments are infinite or NaN, then return.
        if !(x1.is_finite() &&
            y1.is_finite() &&
            x2.is_finite() &&
            y2.is_finite() &&
            radius.is_finite())
        {
            return Ok(());
        }

        // Step 2. Ensure there is a subpath for (x1, y1).
        self.ensure_there_is_a_subpath(x1, y1);

        // Step 3. If either radius is negative, then throw an "IndexSizeError" DOMException.
        if radius < 0.0 {
            return Err(IndexSizeError);
        }

        // Step 4. Let the point (x0, y0) be the last point in the subpath.
        let Point { x: x0, y: y0 } = self.last_point().unwrap();

        // Step 5. If the point (x0, y0) is equal to the point (x1, y1),
        // or if the point (x1, y1) is equal to the point (x2, y2),
        // or if radius is zero, then add the point (x1, y1) to the subpath,
        // and connect that point to the previous point (x0, y0) by a straight line.
        if ((x0, y0) == (x1, y1)) || ((x1, y1) == (x2, y2)) || radius.approx_eq(&0.0) {
            self.1 = None;
            self.make_mut().line_to((x1, y1));
            return Ok(());
        }

        // Step 6. Otherwise, if the points (x0, y0), (x1, y1), and (x2, y2)
        // all lie on a single straight line, then add the point (x1, y1) to the subpath,
        // and connect that point to the previous point (x0, y0) by a straight line.
        let direction = Triangle::from_coords((x0, y0), (x1, y1), (x2, y2)).area();
        if direction.approx_eq(&0.0) {
            self.1 = None;
            self.make_mut().line_to((x1, y1));
            return Ok(());
        }

        // Step 7. Otherwise, let The Arc be the shortest arc given by circumference of the circle
        // that has radius radius, and that has one point tangent to the half-infinite line
        // that crosses the point (x0, y0) and ends at the point (x1, y1),
        // and that has a different point tangent to the half-infinite line that ends at the point (x1, y1)
        // and crosses the point (x2, y2).
        // The points at which this circle touches these two lines are called the start
        // and end tangent points respectively.
        // Connect the point (x0, y0) to the start tangent point by a straight line,
        // adding the start tangent point to the subpath,
        // and then connect the start tangent point to the end tangent point by The Arc,
        // adding the end tangent point to the subpath.

        let a2 = (x0 - x1).powi(2) + (y0 - y1).powi(2);
        let b2 = (x1 - x2).powi(2) + (y1 - y2).powi(2);
        let d = {
            let c2 = (x0 - x2).powi(2) + (y0 - y2).powi(2);
            let cosx = (a2 + b2 - c2) / (2.0 * (a2 * b2).sqrt());
            let sinx = (1.0 - cosx.powi(2)).sqrt();
            radius / ((1.0 - cosx) / sinx)
        };

        // first tangent point
        let anx = (x1 - x0) / a2.sqrt();
        let any = (y1 - y0) / a2.sqrt();
        let tp1 = Point2D::new(x1 - anx * d, y1 - any * d);

        // second tangent point
        let bnx = (x1 - x2) / b2.sqrt();
        let bny = (y1 - y2) / b2.sqrt();
        let tp2 = Point2D::new(x1 - bnx * d, y1 - bny * d);

        // arc center and angles
        let anticlockwise = direction < 0.0;
        let cx = tp1.x + any * radius * if anticlockwise { 1.0 } else { -1.0 };
        let cy = tp1.y - anx * radius * if anticlockwise { 1.0 } else { -1.0 };
        let angle_start = (tp1.y - cy).atan2(tp1.x - cx);
        let angle_end = (tp2.y - cy).atan2(tp2.x - cx);

        self.1 = None;
        self.make_mut().line_to((tp1.x, tp1.y));

        self.arc(cx, cy, radius, angle_start, angle_end, anticlockwise)
    }

    pub fn last_point(&mut self) -> Option<Point> {
        self.0.current_position()
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-arc>
    pub fn arc(
        &mut self,
        x: f64,
        y: f64,
        radius: f64,
        start_angle: f64,
        end_angle: f64,
        counterclockwise: bool,
    ) -> Result<(), IndexSizeError> {
        // Fast path for the overwhelmingly common full-circle `arc(x, y, r, 0, 2*PI)` call
        // with zero trig and zero Angle normalization overhead.
        if x.is_finite() &&
            y.is_finite() &&
            radius.is_finite() &&
            start_angle.is_finite() &&
            end_angle.is_finite()
        {
            if radius < 0.0 {
                return Err(IndexSizeError);
            }
            if radius > 0.0 && start_angle == 0.0 && !counterclockwise && end_angle >= TAU - 1e-6 {
                self.append_full_circle((x, y), radius, 0.0, false);
                return Ok(());
            }
        }

        // ellipse() with both radii are equal and rotation is 0.
        self.ellipse(
            x,
            y,
            radius,
            radius,
            0.,
            start_angle,
            end_angle,
            counterclockwise,
        )
    }

    #[expect(clippy::too_many_arguments)]
    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-ellipse>
    pub fn ellipse(
        &mut self,
        x: f64,
        y: f64,
        radius_x: f64,
        radius_y: f64,
        rotation_angle: f64,
        start_angle: f64,
        end_angle: f64,
        counterclockwise: bool,
    ) -> Result<(), IndexSizeError> {
        // Step 1. If any of the arguments are infinite or NaN, then return.
        if !(x.is_finite() &&
            y.is_finite() &&
            radius_x.is_finite() &&
            radius_y.is_finite() &&
            rotation_angle.is_finite() &&
            start_angle.is_finite() &&
            end_angle.is_finite())
        {
            return Ok(());
        }

        // Step 2. If either radiusX or radiusY are negative, then throw an "IndexSizeError" DOMException.
        if radius_x < 0.0 || radius_y < 0.0 {
            return Err(IndexSizeError);
        }

        let start = Angle::radians(start_angle);
        let end = Angle::radians(end_angle);

        // The total sweep angle, positive in the given direction
        let dir_sweep = if counterclockwise {
            start - end
        } else {
            end - start
        };

        // Find the positive sweep angle in the given direction, in range [0, 2*PI].
        let wrapped_sweep = if dir_sweep >= Angle::two_pi() {
            Angle::two_pi()
        } else if dir_sweep >= Angle::zero() {
            dir_sweep
        } else if dir_sweep.positive() != Angle::zero() {
            // Wrap negative values that aren't exact multiples of -2*PI.
            dir_sweep.positive()
        } else {
            Angle::two_pi()
        };

        // Wrap `start` and convert `wrapped_sweep` to clockwise-positive.
        let start = start.positive();
        let sweep = if counterclockwise {
            -wrapped_sweep
        } else {
            wrapped_sweep
        };

        self.append_ellipse_arc(
            (x, y),
            (radius_x, radius_y),
            start.radians,
            sweep.radians,
            rotation_angle,
        );

        Ok(())
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-rect>
    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        // Step 1. If any of the arguments are infinite or NaN, then return.
        if !(x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite()) {
            return;
        }

        self.1 = None;
        let bez = self.make_mut_with_capacity(6);
        // Step 2. Create a new subpath containing just the four points
        // (x, y), (x+w, y), (x+w, y+h), (x, y+h), in that order,
        // with those four points connected by straight lines.
        bez.move_to((x, y));
        bez.line_to((x + w, y));
        bez.line_to((x + w, y + h));
        bez.line_to((x, y + h));

        // Step 3. Mark the subpath as closed.
        bez.close_path();

        // Step 4. Create a new subpath with the point (x, y) as the only point in the subpath.
        bez.move_to((x, y));
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-roundrect>
    pub fn round_rect(
        &mut self,
        mut x: f64,
        mut y: f64,
        mut w: f64,
        mut h: f64,
        radii: &[RoundRectRadius],
    ) -> Result<(), RangeError> {
        // Step 1. If any of x, y, w, or h are infinite or NaN, then return.
        if !(x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite()) {
            return Ok(());
        }

        // Step 3. If radii is not a list of size one, two, three, or four, then throw a
        // RangeError.
        if radii.is_empty() || radii.len() > 4 {
            return Err(RangeError::InvalidSize);
        }

        // Steps 4 - 5. If any radius is infinite or NaN, then return; if any radius is negative,
        // then throw a RangeError.
        for radius in radii {
            if !(radius.x.is_finite() && radius.y.is_finite()) {
                return Ok(());
            }
            if radius.x < 0.0 || radius.y < 0.0 {
                return Err(RangeError::NegativeRadius);
            }
        }
        // From now on, radii is called normalizedRadii in spec.
        let normalized_radii = radii;
        // Steps 6 - 10. Assign upperLeft, upperRight, lowerRight and lowerLeft.
        let (mut upper_left, mut upper_right, mut lower_right, mut lower_left) =
            match normalized_radii {
                // If normalizedRadii's size is 1, then set upperLeft, upperRight, lowerRight,
                // and lowerLeft to normalizedRadii[0].
                [a] => (*a, *a, *a, *a),
                // If normalizedRadii's size is 2, then set upperLeft and lowerRight to
                // normalizedRadii[0] and set upperRight and lowerLeft to normalizedRadii[1].
                [a, b] => (*a, *b, *a, *b),
                // If normalizedRadii's size is 3, then set upperLeft to normalizedRadii[0],
                // set upperRight and lowerLeft to normalizedRadii[1],
                // and set lowerRight to normalizedRadii[2].
                [a, b, c] => (*a, *b, *c, *b),
                // If normalizedRadii's size is 4, then set upperLeft to normalizedRadii[0],
                // set upperRight to normalizedRadii[1], set lowerRight to normalizedRadii[2],
                // and set lowerLeft to normalizedRadii[3].
                [a, b, c, d] => (*a, *b, *c, *d),
                _ => unreachable!(),
            };

        // Not explicitly stated in steps. See non-normative part of `roundRect` in
        // <https://html.spec.whatwg.org/multipage/#building-paths>
        // When w is negative, the rounded rectangle is flipped horizontally, which means that
        // the radius values that normally apply to the left corners are used on the right and
        // vice versa. Similarly, when h is negative, the rounded rect is flipped vertically.
        let (orig_x, orig_y) = (x, y);
        let counterclockwise = (w < 0.0) != (h < 0.0);
        use std::mem::swap;
        if w < 0.0 {
            swap(&mut upper_left, &mut upper_right);
            swap(&mut lower_left, &mut lower_right);
            x += w;
            w = -w;
        }
        if h < 0.0 {
            swap(&mut upper_left, &mut lower_left);
            swap(&mut upper_right, &mut lower_right);
            y += h;
            h = -h;
        }

        // Step 11. Corner curves must not overlap. Scale all radii to prevent this.
        let top = upper_left.x + upper_right.x;
        let right = upper_right.y + lower_right.y;
        let bottom = lower_right.x + lower_left.x;
        let left = upper_left.y + lower_left.y;
        let scale = (w / top).min(h / right).min(w / bottom).min(h / left);
        if scale < 1.0 {
            upper_left.x *= scale;
            upper_left.y *= scale;
            upper_right.x *= scale;
            upper_right.y *= scale;
            lower_right.x *= scale;
            lower_right.y *= scale;
            lower_left.x *= scale;
            lower_left.y *= scale;
        }

        // Step 12. Create a new subpath.
        let mut subpath = Path::new();
        // Step 12.1. Move to the point (x + upperLeft["x"], y).
        subpath.make_mut().move_to((x + upper_left.x, y));
        // Step 12.2. Draw a straight line to the point (x + w − upperRight["x"], y).
        subpath.make_mut().line_to((x + w - upper_right.x, y));
        // Step 12.3. Draw an arc to the point (x + w, y + upperRight["y"]).
        subpath.round_rect_arc(
            x + w - upper_right.x,
            y + upper_right.y,
            upper_right.x,
            upper_right.y,
            -FRAC_PI_2,
        );
        // Step 12.4. Draw a straight line to the point (x + w, y + h − lowerRight["y"]).
        subpath.make_mut().line_to((x + w, y + h - lower_right.y));
        // Step 12.5. Draw an arc to the point (x + w − lowerRight["x"], y + h).
        subpath.round_rect_arc(
            x + w - lower_right.x,
            y + h - lower_right.y,
            lower_right.x,
            lower_right.y,
            0.0,
        );
        // Step 12.6. Draw a straight line to the point (x + lowerLeft["x"], y + h).
        subpath.make_mut().line_to((x + lower_left.x, y + h));
        // Step 12.7. Draw an arc to the point (x, y + h − lowerLeft["y"]).
        subpath.round_rect_arc(
            x + lower_left.x,
            y + h - lower_left.y,
            lower_left.x,
            lower_left.y,
            FRAC_PI_2,
        );
        // Step 12.8. Draw a straight line to the point (x, y + upperLeft["y"]).
        subpath.make_mut().line_to((x, y + upper_left.y));
        // Step 12.9. Draw an arc to the point (x + upperLeft["x"], y).
        subpath.round_rect_arc(
            x + upper_left.x,
            y + upper_left.y,
            upper_left.x,
            upper_left.y,
            PI,
        );

        // Step 13. Mark the subpath as closed.
        subpath.make_mut().close_path();

        if counterclockwise {
            *subpath.make_mut() = subpath.0.reverse_subpaths();
        }
        self.1 = None;
        let bez = self.make_mut();
        bez.extend(subpath.0.elements().iter().copied());

        // Step 14. Create a new subpath with the original point (x, y) as the only point in the
        // subpath.
        bez.move_to((orig_x, orig_y));

        Ok(())
    }

    /// Compute the [`SimplePathHint`] for a circular arc appended onto the current path elements.
    #[inline]
    fn circular_arc_hint(
        &self,
        cx: f64,
        cy: f64,
        radius: f64,
        start_angle: f64,
        sweep: f64,
    ) -> Option<SimplePathHint> {
        match self.0.elements() {
            [] => Some(SimplePathHint::CircularArc {
                cx,
                cy,
                radius,
                start_angle,
                sweep,
            }),
            [PathEl::MoveTo(p)] if (p.x - cx).abs() < 1e-6 && (p.y - cy).abs() < 1e-6 => {
                Some(SimplePathHint::PieWedge {
                    cx,
                    cy,
                    radius,
                    start_angle,
                    sweep,
                })
            },
            _ => None,
        }
    }

    /// Append a full circle as 4 cubic Bézier quarter-arcs using [`CIRCLE_KAPPA`].
    /// Uses zero trig calls when `start_angle == 0.0`.
    fn append_full_circle(
        &mut self,
        center: (f64, f64),
        radius: f64,
        start_angle: f64,
        counterclockwise: bool,
    ) {
        let (cx, cy) = center;
        let sweep = if counterclockwise { -TAU } else { TAU };
        let next_hint = self.circular_arc_hint(cx, cy, radius, start_angle, sweep);
        let (sin, cos) = if start_angle == 0.0 {
            (0.0, 1.0)
        } else {
            start_angle.sin_cos()
        };
        let dir = if counterclockwise { -1.0 } else { 1.0 };
        let ux = radius * cos;
        let uy = radius * sin;
        let vx = -dir * uy;
        let vy = dir * ux;
        let kux = ux * CIRCLE_KAPPA;
        let kuy = uy * CIRCLE_KAPPA;
        let kvx = vx * CIRCLE_KAPPA;
        let kvy = vy * CIRCLE_KAPPA;

        let was_empty = self.0.elements().is_empty();
        let bez = self.make_mut_with_capacity(5);
        if was_empty {
            bez.move_to((cx + ux, cy + uy));
        } else {
            bez.line_to((cx + ux, cy + uy));
        }
        bez.curve_to(
            (cx + ux + kvx, cy + uy + kvy),
            (cx + vx + kux, cy + vy + kuy),
            (cx + vx, cy + vy),
        );
        bez.curve_to(
            (cx + vx - kux, cy + vy - kuy),
            (cx - ux + kvx, cy - uy + kvy),
            (cx - ux, cy - uy),
        );
        bez.curve_to(
            (cx - ux - kvx, cy - uy - kvy),
            (cx - vx - kux, cy - vy - kuy),
            (cx - vx, cy - vy),
        );
        bez.curve_to(
            (cx - vx + kux, cy - vy + kuy),
            (cx + ux - kvx, cy + uy - kvy),
            (cx + ux, cy + uy),
        );
        self.1 = next_hint;
    }

    /// Append a partial circular arc directly using minimal trig calls (at most 2 `sin_cos` + 1 `tan`)
    /// and a tight 0.1px cubic radial error budget (1..4 cubics for all radii <= 366px).
    fn append_circular_arc(
        &mut self,
        center: (f64, f64),
        radius: f64,
        start_angle: f64,
        sweep: f64,
    ) {
        let (cx, cy) = center;
        let next_hint = self.circular_arc_hint(cx, cy, radius, start_angle, sweep);
        let abs_sweep = sweep.abs();
        let n_quad = (abs_sweep / FRAC_PI_2).ceil().max(1.0);
        // For r <= 366px, <= 90 deg quarter-arcs already have radial error <= 0.1px
        // (2.5x tighter than vello's 0.25px flattening tolerance). For larger radii,
        // increase subdivision count to maintain <= 0.1px radial accuracy.
        let n = if radius <= 366.0 {
            n_quad as usize
        } else {
            let n_err = ((radius / 0.1) * 1.1163).powf(1.0 / 6.0);
            let n_tol = (n_err * abs_sweep * (1.0 / TAU)).ceil();
            n_quad.max(n_tol) as usize
        };
        let angle_step = sweep / (n as f64);
        let arm_len = (4.0 / 3.0) * (0.25 * angle_step).tan();
        let (sin0, cos0) = start_angle.sin_cos();
        let (sin_step, cos_step) = angle_step.sin_cos();

        let mut ux = radius * cos0;
        let mut uy = radius * sin0;

        let was_empty = self.0.elements().is_empty();
        let bez = self.make_mut_with_capacity(n + 1);
        if was_empty {
            bez.move_to((cx + ux, cy + uy));
        } else {
            bez.line_to((cx + ux, cy + uy));
        }
        for _ in 0..n {
            let nx = ux * cos_step - uy * sin_step;
            let ny = ux * sin_step + uy * cos_step;
            bez.curve_to(
                (cx + ux - arm_len * uy, cy + uy + arm_len * ux),
                (cx + nx + arm_len * ny, cy + ny - arm_len * nx),
                (cx + nx, cy + ny),
            );
            ux = nx;
            uy = ny;
        }
        self.1 = next_hint;
    }

    fn append_ellipse_arc(
        &mut self,
        center: (f64, f64),
        radii: (f64, f64),
        start_angle: f64,
        sweep: f64,
        rotation: f64,
    ) {
        if rotation == 0.0 && radii.0 == radii.1 && radii.0 > 0.0 && sweep.abs() > 1e-3 {
            if sweep.abs() >= TAU - 1e-6 {
                self.append_full_circle(center, radii.0, start_angle, sweep < 0.0);
            } else {
                self.append_circular_arc(center, radii.0, start_angle, sweep);
            }
            return;
        }

        let arc = kurbo::Arc::new(center, radii, start_angle, sweep, rotation);
        let mut iter = arc.path_elements(0.1);

        let Some(PathEl::MoveTo(start_point)) = iter.next() else {
            unreachable!()
        };
        self.line_to(start_point.x, start_point.y);
        self.1 = None;
        if sweep.abs() > 1e-3 {
            self.make_mut().extend(iter);
        }
    }

    /// Appends a quarter arc, sweeping clockwise by [`FRAC_PI_2`], for a `roundRect` corner.
    #[inline]
    fn round_rect_arc(&mut self, cx: f64, cy: f64, rx: f64, ry: f64, start_angle: f64) {
        self.append_ellipse_arc((cx, cy), (rx, ry), start_angle, FRAC_PI_2, 0.0);
    }

    /// <https://html.spec.whatwg.org/multipage/#dom-context-2d-ispointinpath>
    pub fn is_point_in_path(&self, x: f64, y: f64, fill_rule: FillRule) -> bool {
        let p = Point::new(x, y);
        // Step 1. If x or y are infinite or NaN, then return false.
        if !p.is_finite() {
            return false;
        }

        // Step 2. If the point given by the x and y coordinates,
        // when treated as coordinates in the canvas coordinate space unaffected by the current transformation,
        // is inside the intended path for path as determined by the fill rule indicated by fillRule,
        // then return true.
        // Open subpaths must be implicitly closed when computing the area inside the path,
        // without affecting the actual subpaths.
        let mut path = self.clone();
        path.close_path();
        let winding = path.0.winding(p);
        let is_inside = match fill_rule {
            FillRule::Nonzero => winding != 0,
            FillRule::Evenodd => (winding % 2) != 0,
        };
        if is_inside {
            return true;
        }
        // Points on the path itself must be considered to be inside the path.
        path.0
            .segments()
            .any(|seg| seg.nearest(p, 0.00001).distance_sq < 0.00001)
    }

    pub fn bounding_box(&self) -> Rect<f64> {
        self.0.control_box().into()
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, MallocSizeOf)]
pub enum FillRule {
    Nonzero,
    Evenodd,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, MallocSizeOf, PartialEq, Serialize)]
pub struct CanvasId(pub u64);

#[derive(Default)]
struct Canvas2DSwapChainLockState {
    locks: usize,
    retired: bool,
}

/// Thread-safe lock/retire tracker shared between `Canvas2DExternalImages` (Paint thread)
/// and `CanvasPaintThread` so GPU Canvas 2D swap chains are never destroyed while WebRender
/// still holds a locked front-buffer surface (preventing `surfman::Surface::drop` panics).
#[derive(Clone, Default)]
pub struct Canvas2DBusyMap(Arc<Mutex<HashMap<CanvasId, Canvas2DSwapChainLockState>>>);

impl Canvas2DBusyMap {
    /// Register a newly created GPU Canvas 2D swap chain so consumers may lock it.
    pub fn register(&self, id: CanvasId) {
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(
            id,
            Canvas2DSwapChainLockState {
                locks: 0,
                retired: false,
            },
        );
    }

    /// Atomically acquire a consumer lock for `id` if it is registered and not retired.
    /// Returns `false` if `id` is unknown or already retired (caller must treat it as invalid).
    pub fn try_lock(&self, id: CanvasId) -> bool {
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = map.get_mut(&id) else {
            return false;
        };
        if state.retired {
            return false;
        }
        state.locks += 1;
        true
    }

    /// Release a previously acquired consumer lock for `id`.
    pub fn unlock(&self, id: CanvasId) {
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = map.get_mut(&id) {
            state.locks = state.locks.saturating_sub(1);
        }
    }

    /// Atomically mark `id` as retired so no future `try_lock` can succeed.
    /// Returns `true` if `locks == 0` right now (caller may destroy the swap chain immediately);
    /// returns `false` if a consumer still holds a locked surface (caller must defer destruction
    /// until [`Self::take_ready_to_destroy`] returns `true`).
    pub fn retire(&self, id: CanvasId) -> bool {
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = map.get_mut(&id) else {
            return true;
        };
        state.retired = true;
        if state.locks == 0 {
            map.remove(&id);
            true
        } else {
            false
        }
    }

    /// Returns `true` if a previously retired `id` now has zero active locks, removing its entry.
    pub fn take_ready_to_destroy(&self, id: CanvasId) -> bool {
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match map.get(&id) {
            Some(state) if state.retired && state.locks == 0 => {
                map.remove(&id);
                true
            },
            None => true,
            _ => false,
        }
    }

    /// Returns `true` if `id` is unregistered (already removed) or has been marked retired.
    pub fn is_retired(&self, id: CanvasId) -> bool {
        let map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&id).is_none_or(|state| state.retired)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, MallocSizeOf, Serialize)]
pub struct CompositionOptions {
    pub alpha: f64,
    pub composition_operation: CompositionOrBlending,
}

#[derive(Debug, Deserialize, MallocSizeOf, Serialize)]
pub struct ShadowOptions {
    pub offset_x: f64,
    pub offset_y: f64,
    pub blur: f64,
    pub color: AbsoluteColor,
}

impl ShadowOptions {
    /// <https://html.spec.whatwg.org/multipage/#when-shadows-are-drawn>
    pub fn need_to_draw_shadow(&self) -> bool {
        // Shadows are only drawn if the opacity component of the alpha component of the shadow color is nonzero
        self.color.alpha != 0.0 &&
        // and either the shadowBlur is nonzero, or the shadowOffsetX is nonzero, or the shadowOffsetY is nonzero.
            (self.offset_x != 0.0 ||
                self.offset_y != 0.0 ||
                self.blur != 0.0)
    }
}

#[derive(Debug, Deserialize, MallocSizeOf, Serialize)]
pub struct LineOptions {
    pub width: f64,
    pub cap_style: LineCapStyle,
    pub join_style: LineJoinStyle,
    pub miter_limit: f64,
    pub dash: Vec<f32>,
    pub dash_offset: f64,
}

pub type CanvasMsg = (CanvasId, CanvasCommand);

#[derive(Debug, Deserialize, Serialize, Display, MallocSizeOf)]
pub enum CanvasCommand {
    /// This is used for resizing (when size is provided) or just clearing the canvas (when size is `None`).
    Recreate(Option<Size2D<u64>>),
    /// Destroy the canvas (its id will be invalidated).
    Destroy,
    SetImageKey(ImageKey),
    /// Propagate `CanvasRenderingContext2DSettings.willReadFrequently` so `CanvasPaintThread`
    /// keeps readback-heavy canvases on the CPU backend.
    SetWillReadFrequently(bool),
    DrawImage(
        SharedSnapshot,
        Rect<f64>,
        Rect<f64>,
        bool,
        ShadowOptions,
        CompositionOptions,
        Transform2D<f64>,
    ),
    DrawEmptyImage(
        Size2D<u32>,
        Rect<f64>,
        Rect<f64>,
        ShadowOptions,
        CompositionOptions,
        Transform2D<f64>,
    ),
    DrawImageInOther(
        CanvasId,
        Rect<f64>,
        Rect<f64>,
        bool,
        ShadowOptions,
        CompositionOptions,
        Transform2D<f64>,
    ),
    ClearRect(Rect<f32>, Transform2D<f64>),
    ClipPath(Path, FillRule, Transform2D<f64>),
    PopClips(usize),
    FillPath(
        FillOrStrokeStyle,
        Path,
        FillRule,
        ShadowOptions,
        CompositionOptions,
        Transform2D<f64>,
    ),
    FillText(
        Rect<f64>,
        Vec<TextRun>,
        FillOrStrokeStyle,
        ShadowOptions,
        CompositionOptions,
        Transform2D<f64>,
    ),
    StrokeText(
        Rect<f64>,
        Vec<TextRun>,
        FillOrStrokeStyle,
        LineOptions,
        ShadowOptions,
        CompositionOptions,
        Transform2D<f64>,
    ),
    FillRect(
        Rect<f32>,
        FillOrStrokeStyle,
        ShadowOptions,
        CompositionOptions,
        Transform2D<f64>,
    ),
    GetImageData(Option<Rect<u32>>, GenericSender<SharedSnapshot>),
    PutImageData(Rect<u32>, SharedSnapshot),
    StrokeRect(
        Rect<f32>,
        FillOrStrokeStyle,
        LineOptions,
        ShadowOptions,
        CompositionOptions,
        Transform2D<f64>,
    ),
    StrokePath(
        Path,
        FillOrStrokeStyle,
        LineOptions,
        ShadowOptions,
        CompositionOptions,
        Transform2D<f64>,
    ),
    UpdateImage(Option<Epoch>),
    ProcessBatchMessages(Vec<CanvasCommand>),
    /// Promote this `CanvasId` entry into a GPU inline `<svg>` swap-chain target when hardware
    /// GL (or `ASTRALIS_FORCE_GPU_SVG=1`) is available, replying with `true` on success.
    /// Otherwise destroys the temporary canvas entry and replies `false`.
    InitSvgGpuTarget(GenericSender<bool>),
    /// Render a compact [`GpuSvgScene`] onto this GPU inline `<svg>` swap-chain target at
    /// `target_size` device pixels and publish it zero-copy to WebRender's `image_key`
    /// (borrowed from `ImageCache`; never deleted when this target is destroyed).
    RenderInlineSvg {
        image_key: ImageKey,
        target_size: Size2D<u32>,
        scene: GpuSvgScene,
        canvas_epoch: Option<Epoch>,
    },
}

/// Compact path-verb encoding for uploading a unique normalized vector shape once to the
/// GPU SVG shape-mask `GL_TEXTURE_2D_ARRAY` cache.
#[derive(Clone, Debug, Deserialize, MallocSizeOf, Serialize)]
pub struct GpuSvgShape {
    /// Content-addressed shape identifier (matches `net_traits::svg_scene::SvgShapeId`).
    pub id: u64,
    /// Fill rule (`0 = Winding/NonZero`, `1 = EvenOdd`).
    pub fill_rule: u8,
    /// Tight local path bounding box `[min_x, min_y, max_x, max_y]`.
    #[ignore_malloc_size_of = "inline fixed array"]
    pub bounds: [f32; 4],
    /// Compact verbs: `0 = MoveTo(2)`, `1 = LineTo(2)`, `2 = QuadTo(4)`, `3 = CubicTo(6)`, `4 = Close(0)`.
    pub verbs: Vec<u8>,
    /// Flat f32 coordinates corresponding to `verbs`.
    pub coords: Vec<f32>,
}

/// Compact per-instance draw item for single-draw-call instanced GPU SVG rendering.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct GpuSvgDrawItem {
    /// Content-addressed shape identifier (matches [`GpuSvgShape::id`]).
    pub shape_id: u64,
    /// Fill rule (`0 = Winding/NonZero`, `1 = EvenOdd`).
    pub fill_rule: u8,
    /// Spread mode (`0 = Pad`, `1 = Reflect`, `2 = Repeat`).
    pub spread_mode: u8,
    /// Tight local bounding box of the referenced shape `[min_x, min_y, max_x, max_y]`.
    pub shape_bounds: [f32; 4],
    /// 2D affine matrix mapping shape-local `(x, y)` -> logical SVG viewport CSS px:
    /// `[sx, ky, kx, sy, tx, ty]`, matching `tiny_skia::Transform`:
    /// `vx = sx * x + kx * y + tx`, `vy = ky * x + sy * y + ty`.
    pub transform: [f32; 6],
    /// Exact affine linear gradient projection in shape-local space:
    /// `t(x, y) = x * g_local[0] + y * g_local[1] + g_off`.
    /// For solid fills: `g_local = [0.0, 0.0]`, `g_off = 0.0`, `color0 == color1`.
    pub g_local: [f32; 2],
    pub g_off: f32,
    /// Premultiplied sRGB RGBA color at stop 0 (`0.0..=1.0`).
    pub color0: [f32; 4],
    /// Premultiplied sRGB RGBA color at stop 1 (`0.0..=1.0`).
    pub color1: [f32; 4],
    /// Combined element/fill opacity (`0.0..=1.0`).
    pub opacity: f32,
}
malloc_size_of::malloc_size_of_is_0!(GpuSvgDrawItem);

/// Compact GPU-eligible inline `<svg>` frame payload sent to `CanvasPaintThread`.
#[derive(Clone, Debug, Deserialize, MallocSizeOf, Serialize)]
pub struct GpuSvgScene {
    /// Logical SVG viewport size `[width, height]` in CSS px.
    #[ignore_malloc_size_of = "inline fixed array"]
    pub viewport_size: [f32; 2],
    /// Optional straight sRGB RGBA background fill.
    #[ignore_malloc_size_of = "inline fixed array"]
    pub background: Option<[f32; 4]>,
    /// Newly encountered shapes not yet known to be uploaded to this target's GPU mask cache.
    pub new_shapes: Vec<GpuSvgShape>,
    /// Draw items in back-to-front painter's order.
    pub items: Vec<GpuSvgDrawItem>,
}

#[derive(Clone, Debug, Deserialize, MallocSizeOf, Serialize)]
pub struct CanvasGradientStop {
    pub offset: f64,
    pub color: AbsoluteColor,
}

#[derive(Clone, Debug, Deserialize, MallocSizeOf, Serialize)]
pub struct LinearGradientStyle {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub stops: Vec<CanvasGradientStop>,
}

impl LinearGradientStyle {
    pub fn new(
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        stops: Vec<CanvasGradientStop>,
    ) -> LinearGradientStyle {
        LinearGradientStyle {
            x0,
            y0,
            x1,
            y1,
            stops,
        }
    }
}

#[derive(Clone, Debug, Deserialize, MallocSizeOf, Serialize)]
pub struct RadialGradientStyle {
    pub x0: f64,
    pub y0: f64,
    pub r0: f64,
    pub x1: f64,
    pub y1: f64,
    pub r1: f64,
    pub stops: Vec<CanvasGradientStop>,
}

impl RadialGradientStyle {
    pub fn new(
        x0: f64,
        y0: f64,
        r0: f64,
        x1: f64,
        y1: f64,
        r1: f64,
        stops: Vec<CanvasGradientStop>,
    ) -> RadialGradientStyle {
        RadialGradientStyle {
            x0,
            y0,
            r0,
            x1,
            y1,
            r1,
            stops,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, MallocSizeOf)]
pub struct SurfaceStyle {
    pub surface_data: SharedSnapshot,
    pub surface_size: Size2D<u32>,
    pub repeat_x: bool,
    pub repeat_y: bool,
    pub transform: Transform2D<f32>,
}

impl SurfaceStyle {
    pub fn new(
        surface_data: SharedSnapshot,
        surface_size: Size2D<u32>,
        repeat_x: bool,
        repeat_y: bool,
        transform: Transform2D<f32>,
    ) -> Self {
        Self {
            surface_data,
            surface_size,
            repeat_x,
            repeat_y,
            transform,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, MallocSizeOf)]
pub enum FillOrStrokeStyle {
    Color(AbsoluteColor),
    LinearGradient(LinearGradientStyle),
    RadialGradient(RadialGradientStyle),
    Surface(SurfaceStyle),
}

impl FillOrStrokeStyle {
    pub fn is_zero_size_gradient(&self) -> bool {
        match self {
            Self::RadialGradient(pattern) => {
                let centers_equal = (pattern.x0, pattern.y0) == (pattern.x1, pattern.y1);
                let radii_equal = pattern.r0 == pattern.r1;
                (centers_equal && radii_equal) || pattern.stops.is_empty()
            },
            Self::LinearGradient(pattern) => {
                (pattern.x0, pattern.y0) == (pattern.x1, pattern.y1) || pattern.stops.is_empty()
            },
            Self::Color(..) | Self::Surface(..) => false,
        }
    }

    pub fn x_bound(&self) -> Option<u32> {
        match self {
            Self::Surface(pattern) => {
                if pattern.repeat_x {
                    None
                } else {
                    Some(pattern.surface_size.width)
                }
            },
            Self::Color(..) | Self::LinearGradient(..) | Self::RadialGradient(..) => None,
        }
    }

    pub fn y_bound(&self) -> Option<u32> {
        match self {
            Self::Surface(pattern) => {
                if pattern.repeat_y {
                    None
                } else {
                    Some(pattern.surface_size.height)
                }
            },
            Self::Color(..) | Self::LinearGradient(..) | Self::RadialGradient(..) => None,
        }
    }
}

#[derive(
    Clone, Copy, Debug, Display, Deserialize, EnumString, MallocSizeOf, PartialEq, Serialize,
)]
pub enum LineCapStyle {
    Butt = 0,
    Round = 1,
    Square = 2,
}

#[derive(
    Clone, Copy, Debug, Deserialize, Display, EnumString, MallocSizeOf, PartialEq, Serialize,
)]
pub enum LineJoinStyle {
    Round = 0,
    Bevel = 1,
    Miter = 2,
}

#[derive(Clone, Copy, Debug, Deserialize, Display, EnumString, PartialEq, Serialize)]
#[strum(serialize_all = "kebab-case")]
pub enum RepetitionStyle {
    Repeat,
    RepeatX,
    RepeatY,
    NoRepeat,
}

/// <https://drafts.csswg.org/compositing/#compositemode>
#[derive(
    Clone, Copy, Debug, Deserialize, Display, EnumString, MallocSizeOf, PartialEq, Serialize,
)]
#[strum(serialize_all = "kebab-case")]
pub enum CompositionStyle {
    Clear,
    Copy,
    SourceOver,
    DestinationOver,
    SourceIn,
    DestinationIn,
    SourceOut,
    DestinationOut,
    SourceAtop,
    DestinationAtop,
    Xor,
    Lighter,
    // PlusDarker,
    // PlusLighter,
}

/// <https://drafts.csswg.org/compositing/#ltblendmodegt>
#[derive(
    Clone, Copy, Debug, Deserialize, Display, EnumString, MallocSizeOf, PartialEq, Serialize,
)]
#[strum(serialize_all = "kebab-case")]
pub enum BlendingStyle {
    // Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

#[derive(Clone, Copy, Debug, Deserialize, MallocSizeOf, PartialEq, Serialize)]
pub enum CompositionOrBlending {
    Composition(CompositionStyle),
    Blending(BlendingStyle),
}

impl Default for CompositionOrBlending {
    fn default() -> CompositionOrBlending {
        CompositionOrBlending::Composition(CompositionStyle::SourceOver)
    }
}

impl FromStr for CompositionOrBlending {
    type Err = ();

    fn from_str(string: &str) -> Result<CompositionOrBlending, ()> {
        if let Ok(op) = CompositionStyle::from_str(string) {
            return Ok(CompositionOrBlending::Composition(op));
        }

        if let Ok(op) = BlendingStyle::from_str(string) {
            return Ok(CompositionOrBlending::Blending(op));
        }

        Err(())
    }
}

#[derive(Debug, Deserialize, Serialize, MallocSizeOf)]
pub struct GlyphAndPosition {
    pub id: u32,
    pub point: Point2D<f32>,
}

#[derive(Deserialize, Serialize, MallocSizeOf)]
pub struct CanvasFont {
    /// A [`FontIdentifier`] for this [`CanvasFont`], maybe either `Local` or `Web`.
    pub identifier: FontIdentifier,
    /// If this font is a web font, this field contains the data for the font. If
    /// the font is a local font, it will be `None`.
    pub data: Option<FontDataAndIndex>,
}

impl CanvasFont {
    pub fn font_data_and_index(&self) -> Option<FontDataAndIndex> {
        match &self.identifier {
            FontIdentifier::Local(local_font_identifier) => {
                local_font_identifier.font_data_and_index()
            },
            FontIdentifier::Web(_) => self.data.clone(),
            FontIdentifier::ArrayBuffer(_) => self.data.clone(),
        }
    }
}

#[derive(Deserialize, Serialize, MallocSizeOf)]
pub struct TextRun {
    pub font: CanvasFont,
    pub pt_size: f32,
    pub glyphs_and_positions: Vec<GlyphAndPosition>,
    pub advance: f32,
    pub bounds: Rect<f64>,
}

impl std::fmt::Debug for TextRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextRun")
            .field("glyphs_and_positions", &self.glyphs_and_positions)
            .field("size", &self.bounds)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    use std::sync::Arc;

    use kurbo::{ParamCurve, PathEl, PathSeg, Point, Shape};
    use serde::{Deserialize, Serialize};

    use super::{Canvas2DBusyMap, CanvasId, FillRule, Path, SimplePathHint};

    #[test]
    fn path_implements_serde() {
        fn assert_serde<T: Serialize + for<'de> Deserialize<'de>>() {}
        assert_serde::<Path>();
    }

    #[test]
    fn path_cow_shares_allocation_and_clones_on_mutation() {
        let mut p1 = Path::new();
        assert!(p1.is_empty());
        p1.move_to(0.0, 0.0);
        p1.line_to(10.0, 20.0);

        let p2 = p1.clone();
        assert!(Arc::ptr_eq(&p1.0, &p2.0));

        // Mutating p1 triggers Copy-on-Write without affecting p2.
        p1.line_to(30.0, 40.0);
        assert!(!Arc::ptr_eq(&p1.0, &p2.0));
        assert_eq!(p2.as_bez_path().elements().len(), 2);
        assert_eq!(p1.as_bez_path().elements().len(), 3);
    }

    #[test]
    fn path_clear_reuses_unique_and_detaches_shared() {
        let mut p = Path::new();
        p.arc(10.0, 20.0, 5.0, 0.0, TAU, false).unwrap();
        let orig_ptr = Arc::as_ptr(&p.0);

        // Unique clear preserves Arc allocation.
        p.clear();
        assert!(p.is_empty());
        assert_eq!(Arc::as_ptr(&p.0), orig_ptr);

        // Shared clear detaches cleanly without mutating the clone.
        p.arc(10.0, 20.0, 5.0, 0.0, TAU, false).unwrap();
        let queued = p.clone();
        assert!(Arc::ptr_eq(&p.0, &queued.0));

        p.clear();
        assert!(p.is_empty());
        assert_eq!(queued.as_bez_path().elements().len(), 5);
    }

    #[test]
    fn full_circle_kappa_fast_path_geometry_and_winding() {
        let (cx, cy, r) = (100.0, 50.0, 25.0);
        let mut cw = Path::new();
        cw.arc(cx, cy, r, 0.0, TAU, false).unwrap();

        // Must be MoveTo + 4 CurveTo = 5 elements.
        let els = cw.as_bez_path().elements();
        assert_eq!(els.len(), 5);
        assert!(matches!(els[0], PathEl::MoveTo(p) if (p.x - (cx + r)).abs() < 1e-12 && (p.y - cy).abs() < 1e-12));
        for el in &els[1..] {
            assert!(matches!(el, PathEl::CurveTo(..)));
        }

        // Sample all 4 cubic segments and check radial accuracy (< 0.03% of radius).
        let max_err = r * 0.0003;
        for seg in cw.as_bez_path().segments() {
            let PathSeg::Cubic(cubic) = seg else {
                panic!("expected cubic segment");
            };
            for step in 0..=16 {
                let t = step as f64 / 16.0;
                let pt = cubic.eval(t);
                let dist = ((pt.x - cx).powi(2) + (pt.y - cy).powi(2)).sqrt();
                assert!(
                    (dist - r).abs() <= max_err,
                    "radial error too large: dist={dist}, r={r}"
                );
            }
        }

        // Bounding box matches [cx - r, cx + r] x [cy - r, cy + r].
        let bbox = cw.as_bez_path().bounding_box();
        assert!((bbox.x0 - (cx - r)).abs() < 1e-9);
        assert!((bbox.x1 - (cx + r)).abs() < 1e-9);
        assert!((bbox.y0 - (cy - r)).abs() < 1e-9);
        assert!((bbox.y1 - (cy + r)).abs() < 1e-9);

        // Winding: CW circle has +1, CCW circle has -1, both contain center and exclude outside.
        assert_eq!(cw.as_bez_path().winding(Point::new(cx, cy)), 1);
        assert!(cw.is_point_in_path(cx, cy, FillRule::Nonzero));
        assert!(!cw.is_point_in_path(cx + r + 1.0, cy, FillRule::Nonzero));

        let mut ccw = Path::new();
        ccw.arc(cx, cy, r, 0.0, TAU, true).unwrap();
        assert_eq!(ccw.as_bez_path().elements().len(), 5);
        assert_eq!(ccw.as_bez_path().winding(Point::new(cx, cy)), -1);
        assert!(ccw.is_point_in_path(cx, cy, FillRule::Nonzero));
    }

    #[test]
    fn full_circle_kappa_nonzero_start_and_existing_subpath() {
        let (cx, cy, r) = (10.0, 20.0, 8.0);
        let mut p = Path::new();
        p.move_to(0.0, 0.0);
        p.arc(cx, cy, r, FRAC_PI_2, FRAC_PI_2 + TAU, false).unwrap();

        let els = p.as_bez_path().elements();
        // MoveTo(0, 0) + LineTo(cx, cy + r) + 4 CurveTo = 6 elements.
        assert_eq!(els.len(), 6);
        assert!(matches!(
            els[1],
            PathEl::LineTo(pt) if (pt.x - cx).abs() < 1e-12 && (pt.y - (cy + r)).abs() < 1e-12
        ));
        assert!(p.is_point_in_path(cx, cy, FillRule::Nonzero));

        // Partial arc still uses general arc path (not a full circle).
        let mut partial = Path::new();
        partial.arc(0.0, 0.0, 10.0, 0.0, PI, false).unwrap();
        assert!(partial.is_point_in_path(0.0, 5.0, FillRule::Nonzero));
        assert!(!partial.is_point_in_path(0.0, -5.0, FillRule::Nonzero));
    }

    #[test]
    fn simple_path_hint_tracks_line_arc_pie_wedge_and_invalidates_cleanly() {
        // 1. Single line segment.
        let mut line = Path::new();
        assert_eq!(line.simple_hint(), None);
        line.move_to(1.0, 2.0);
        assert_eq!(line.simple_hint(), None);
        line.line_to(11.0, 22.0);
        assert_eq!(
            line.simple_hint(),
            Some(SimplePathHint::Line {
                x0: 1.0,
                y0: 2.0,
                x1: 11.0,
                y1: 22.0,
            })
        );
        // Second line_to invalidates single-line hint.
        line.line_to(30.0, 40.0);
        assert_eq!(line.simple_hint(), None);

        // 2. Standalone circular arc (partial CW and CCW).
        let mut arc = Path::new();
        arc.arc(50.0, 60.0, 20.0, 0.5, 2.0, false).unwrap();
        assert!(matches!(
            arc.simple_hint(),
            Some(SimplePathHint::CircularArc { cx, cy, radius, start_angle, sweep })
                if (cx - 50.0).abs() < 1e-12
                && (cy - 60.0).abs() < 1e-12
                && (radius - 20.0).abs() < 1e-12
                && (start_angle - 0.5).abs() < 1e-12
                && (sweep - 1.5).abs() < 1e-12
        ));
        // Closing a bare arc creates a chord, so it must clear CircularArc hint.
        let mut closed_arc = arc.clone();
        closed_arc.close_path();
        assert_eq!(closed_arc.simple_hint(), None);

        // 3. Pie wedge pattern A: moveTo(cx, cy); arc(cx, cy, r, ...); [lineTo(cx, cy);] closePath()
        let mut wedge_a = Path::new();
        wedge_a.move_to(50.0, 60.0);
        wedge_a.arc(50.0, 60.0, 20.0, 0.25, 1.75, false).unwrap();
        assert!(matches!(
            wedge_a.simple_hint(),
            Some(SimplePathHint::PieWedge { cx, cy, radius, .. })
                if (cx - 50.0).abs() < 1e-12 && (cy - 60.0).abs() < 1e-12 && (radius - 20.0).abs() < 1e-12
        ));
        wedge_a.line_to(50.0, 60.0);
        assert!(matches!(wedge_a.simple_hint(), Some(SimplePathHint::PieWedge { .. })));
        wedge_a.close_path();
        assert!(matches!(wedge_a.simple_hint(), Some(SimplePathHint::PieWedge { .. })));

        // 4. Pie wedge pattern B: arc(cx, cy, r, ...); lineTo(cx, cy); closePath()
        let mut wedge_b = Path::new();
        wedge_b.arc(10.0, 20.0, 15.0, 0.0, FRAC_PI_2, false).unwrap();
        assert!(matches!(wedge_b.simple_hint(), Some(SimplePathHint::CircularArc { .. })));
        wedge_b.line_to(10.0, 20.0);
        assert!(matches!(wedge_b.simple_hint(), Some(SimplePathHint::PieWedge { .. })));
        wedge_b.close_path();
        assert!(matches!(wedge_b.simple_hint(), Some(SimplePathHint::PieWedge { .. })));

        // Extra line_to away from center invalidates PieWedge.
        wedge_b.line_to(99.0, 99.0);
        assert_eq!(wedge_b.simple_hint(), None);

        // 4b. Pie wedge pattern C (MotionMark `Canvas Arcs`):
        //     beginPath(); lineTo(cx, cy); arc(cx, cy, r, start, end, ccw); lineTo(cx, cy);
        for (ccw, start, end, expected_sweep) in [
            (false, 0.25, 1.75, 1.5),
            (true, 1.75, 0.25, -1.5),
            (false, 0.5, 5.8, 5.3),
            (true, 0.5, 5.8, -(TAU - 5.3)),
        ] {
            let mut wedge_c = Path::new();
            wedge_c.line_to(80.0, 90.0);
            assert_eq!(wedge_c.as_bez_path().elements().len(), 1);
            assert_eq!(wedge_c.simple_hint(), None);
            wedge_c.arc(80.0, 90.0, 35.0, start, end, ccw).unwrap();
            assert!(
                matches!(
                    wedge_c.simple_hint(),
                    Some(SimplePathHint::PieWedge { cx, cy, radius, sweep, .. })
                        if (cx - 80.0).abs() < 1e-12
                        && (cy - 90.0).abs() < 1e-12
                        && (radius - 35.0).abs() < 1e-12
                        && (sweep - expected_sweep).abs() < 1e-6
                ),
                "expected PieWedge after arc (ccw={ccw}), got {:?}",
                wedge_c.simple_hint()
            );
            wedge_c.line_to(80.0, 90.0);
            assert!(
                matches!(wedge_c.simple_hint(), Some(SimplePathHint::PieWedge { .. })),
                "expected PieWedge after closing line_to (ccw={ccw}), got {:?}",
                wedge_c.simple_hint()
            );
        }

        // Empty-path lineTo followed by second lineTo produces SimplePathHint::Line.
        let mut line_from_empty = Path::new();
        line_from_empty.line_to(3.0, 4.0);
        line_from_empty.line_to(13.0, 24.0);
        assert_eq!(
            line_from_empty.simple_hint(),
            Some(SimplePathHint::Line {
                x0: 3.0,
                y0: 4.0,
                x1: 13.0,
                y1: 24.0,
            })
        );

        // 5. Partial circular arc cubic radial accuracy (< 0.1px even at large radii).
        let (cx, cy, r) = (100.0, 100.0, 250.0);
        let mut big_arc = Path::new();
        big_arc.arc(cx, cy, r, 0.3, 4.1, false).unwrap();
        // 3.8 rad <= 3*PI/2 (4.71 rad) -> at most 3 cubics + 1 MoveTo = 4 elements.
        assert_eq!(big_arc.as_bez_path().elements().len(), 4);
        for seg in big_arc.as_bez_path().segments() {
            let PathSeg::Cubic(cubic) = seg else {
                panic!("expected cubic segment");
            };
            for step in 0..=16 {
                let pt = cubic.eval(step as f64 / 16.0);
                let dist = ((pt.x - cx).powi(2) + (pt.y - cy).powi(2)).sqrt();
                assert!((dist - r).abs() <= 0.1, "radial error too large: dist={dist}, r={r}");
            }
        }
    }

    #[test]
    fn canvas2d_busy_map_lock_retire_state_machine() {
        let map = Canvas2DBusyMap::default();
        let id = CanvasId(42);

        // Unregistered id cannot be locked and reports as retired.
        assert!(map.is_retired(id));
        assert!(!map.try_lock(id));

        // Registered id locks and defers retirement until unlocked.
        map.register(id);
        assert!(!map.is_retired(id));
        assert!(map.try_lock(id));
        assert!(!map.is_retired(id));
        assert!(!map.retire(id));
        // Once retired, is_retired is true and no new locks can succeed.
        assert!(map.is_retired(id));
        assert!(!map.try_lock(id));
        assert!(!map.take_ready_to_destroy(id));
        // Unlocking makes it ready to destroy.
        map.unlock(id);
        assert!(map.take_ready_to_destroy(id));
        assert!(map.is_retired(id));

        // Retiring an idle registered id succeeds immediately and blocks future locks.
        let id2 = CanvasId(43);
        map.register(id2);
        assert!(!map.is_retired(id2));
        assert!(map.retire(id2));
        assert!(map.is_retired(id2));
        assert!(!map.try_lock(id2));
    }
}
