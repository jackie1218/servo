/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::collections::VecDeque;

use euclid::Scale;
use paint_api::display_list::{PaintTimingInfo, ScrollTree, ScrollbarPaintInfo};
use paint_api::{CompositionPipeline, PipelineExitSource};
use rustc_hash::FxHashMap;
use servo_base::Epoch;
use servo_base::id::{ContainerTimingID, LCPCandidateID, PipelineId, ScrollTreeNodeId};
use style_traits::CSSPixel;
use webrender_api::units::{DevicePixel, LayoutRect, LayoutTransform};
use webrender_api::{
    ColorF, DynamicProperties, Epoch as WebRenderEpoch, PipelineId as WebRenderPipelineId,
    PropertyBindingId, PropertyBindingKey, PropertyValue,
};

use crate::painter::PaintMetricState;
use crate::web_content_animation::PipelineAnimations;

/// Per-pipeline WebRender dynamic property overrides updated via
/// `PaintMessage::UpdateDynamicProperties` without rebuilding display lists.
#[derive(Default)]
pub(crate) struct PipelineDynamicProperties {
    transforms: FxHashMap<PropertyBindingId, (PropertyBindingKey<LayoutTransform>, LayoutTransform)>,
    floats: FxHashMap<PropertyBindingId, (PropertyBindingKey<f32>, f32)>,
    colors: FxHashMap<PropertyBindingId, (PropertyBindingKey<ColorF>, ColorF)>,
}

impl PipelineDynamicProperties {
    pub(crate) fn clear(&mut self) {
        self.transforms.clear();
        self.floats.clear();
        self.colors.clear();
    }

    pub(crate) fn merge(&mut self, updates: DynamicProperties) {
        for property in updates.transforms {
            self.transforms
                .insert(property.key.id, (property.key, property.value));
        }
        for property in updates.floats {
            self.floats
                .insert(property.key.id, (property.key, property.value));
        }
        for property in updates.colors {
            self.colors
                .insert(property.key.id, (property.key, property.value));
        }
    }

    pub(crate) fn collect_into(
        &self,
        transforms: &mut Vec<PropertyValue<LayoutTransform>>,
        floats: &mut Vec<PropertyValue<f32>>,
        colors: &mut Vec<PropertyValue<ColorF>>,
    ) {
        transforms.reserve(self.transforms.len());
        for &(key, value) in self.transforms.values() {
            transforms.push(PropertyValue { key, value });
        }
        floats.reserve(self.floats.len());
        for &(key, value) in self.floats.values() {
            floats.push(PropertyValue { key, value });
        }
        colors.reserve(self.colors.len());
        for &(key, value) in self.colors.values() {
            colors.push(PropertyValue { key, value });
        }
    }
}

pub(crate) struct PipelineDetails {
    /// The pipeline associated with this PipelineDetails object.
    pub pipeline: Option<CompositionPipeline>,

    /// The id of the parent pipeline, if any.
    pub parent_pipeline_id: Option<PipelineId>,

    /// The ids of the child pipelines for this pipeline.
    pub children: Vec<PipelineId>,

    /// A map of `<iframe>` [`PipelineId`]s to their rectangle and containing [`ScrollTreeNodeId`].
    /// This can be used to translate from coordinates within an `<iframe>` to root WebView
    /// coordinates.
    pub iframes: FxHashMap<WebRenderPipelineId, (ScrollTreeNodeId, LayoutRect)>,

    /// Whether animations are running
    pub animations_running: bool,

    /// Whether there are animation callbacks
    pub animation_callbacks_running: bool,

    /// Whether to use less resources by stopping animations.
    pub throttled: bool,

    /// The `Paint`-side [ScrollTree]. This is used to allow finding and scrolling
    /// nodes in `Paint` before forwarding new offsets to WebRender.
    pub scroll_tree: ScrollTree,

    /// Native overlay scrollbars emitted into this pipeline's latest display list.
    pub scrollbars: Vec<ScrollbarPaintInfo>,

    /// The paint metric status of the first paint.
    pub first_paint_metric: PaintMetricState,

    /// The paint metric status of the first contentful paint.
    pub first_contentful_paint_metric: PaintMetricState,

    /// LCP candidates waiting to be presented, in order by [WebRenderEpoch]
    pub lcp_candidates: VecDeque<(WebRenderEpoch, (LCPCandidateID, usize), PaintTimingInfo)>,

    /// Container Timing updates waiting to be presented, in order by [WebRenderEpoch].
    pub container_timing_candidates: VecDeque<(WebRenderEpoch, Vec<ContainerTimingID>)>,

    /// The CSS pixel to device pixel scale of the viewport of this pipeline, including
    /// page zoom, but not including any pinch zoom amount. This is used to detect
    /// situations where the current display list is for an old scale.
    pub viewport_scale: Option<Scale<f32, CSSPixel, DevicePixel>>,

    /// Which parts of Servo have reported that this `Pipeline` has exited. Only when all
    /// have done so will it be discarded.
    pub exited: PipelineExitSource,

    /// The [`Epoch`] of the latest display list received for this `Pipeline` or `None` if no
    /// display list has been received.
    pub display_list_epoch: Option<Epoch>,

    /// Paint-driven animations associated with this [`PipelineDetails`]. Currently only text caret
    /// is handled this way.
    ///
    /// Note: This does not manage animations and transitions from CSS or for user input
    /// interaction.
    pub animations: PipelineAnimations,

    /// Dynamic property overrides (transform, opacity, background-color) applied on top
    /// of the latest display list without triggering a display list or scene rebuild.
    pub dynamic_properties: PipelineDynamicProperties,
}

impl PipelineDetails {
    pub(crate) fn animation_callbacks_running(&self) -> bool {
        self.animation_callbacks_running
    }

    pub(crate) fn animating(&self) -> bool {
        !self.throttled && (self.animation_callbacks_running || self.animations_running)
    }
}

impl PipelineDetails {
    pub(crate) fn new() -> PipelineDetails {
        PipelineDetails {
            pipeline: None,
            parent_pipeline_id: None,
            children: Default::default(),
            iframes: Default::default(),
            viewport_scale: None,
            animations_running: false,
            animation_callbacks_running: false,
            throttled: false,
            scroll_tree: ScrollTree::default(),
            scrollbars: Vec::new(),
            first_paint_metric: PaintMetricState::Waiting,
            first_contentful_paint_metric: PaintMetricState::Waiting,
            lcp_candidates: VecDeque::new(),
            container_timing_candidates: VecDeque::new(),
            exited: PipelineExitSource::empty(),
            display_list_epoch: None,
            animations: Default::default(),
            dynamic_properties: PipelineDynamicProperties::default(),
        }
    }

    pub(crate) fn install_new_scroll_tree_and_iframes(
        &mut self,
        new_scroll_tree: ScrollTree,
        iframes: FxHashMap<WebRenderPipelineId, (ScrollTreeNodeId, LayoutRect)>,
        scrollbars: Vec<ScrollbarPaintInfo>,
    ) {
        let old_scroll_offsets = self.scroll_tree.scroll_offsets();
        self.scroll_tree = new_scroll_tree;
        self.scroll_tree.set_all_scroll_offsets(&old_scroll_offsets);
        self.iframes = iframes;
        self.scrollbars = scrollbars;
    }
}
