/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

#![deny(unsafe_code)]
#![expect(clippy::too_many_arguments)]

mod backend;
pub mod canvas_data;
pub mod canvas_paint_thread;
#[allow(unsafe_code)]
mod gl_backend;
mod peniko_conversions;
#[allow(unsafe_code)]
mod svg_gl_renderer;
mod vello_cpu_backend;

pub use crate::gl_backend::Canvas2DSwapChains;
