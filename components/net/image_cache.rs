/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::cell::{Cell, OnceCell};
use std::collections::hash_map::Entry::{Occupied, Vacant};
use std::collections::{HashMap, HashSet, VecDeque};
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::{mem, thread_local};

use embedder_traits::resources::ResourceBytes;
use imsz::imsz_from_reader;
use log::{debug, error, warn};
use malloc_size_of::{MallocConditionalSizeOf, MallocSizeOf as MallocSizeOfTrait, MallocSizeOfOps};
use malloc_size_of_derive::MallocSizeOf;
use mime::Mime;
use net_traits::image_cache::{
    FontResolver, Image, ImageCache, ImageCacheFactory, ImageCacheResponseCallback,
    ImageCacheResponseMessage, ImageCacheResult, ImageLoadListener, ImageOrMetadataAvailable,
    ImageResponse, PendingImageId, RasterizationCompleteResponse, RasterizationResult, VectorImage,
};
use net_traits::request::CorsSettings;
use net_traits::svg_scene::InlineSvgScene;
use net_traits::{FetchResponseMsg, Metadata, NetworkError};
use paint_api::{CrossProcessPaintApi, ImageUpdate, SerializableImageData};
use parking_lot::Mutex;
use pixels::{
    CorsStatus, DecodedRasterImage, ImageCodec, ImageFrame, ImageMetadata, PixelFormat,
    RasterImage, load_from_memory,
};
use profile_traits::mem::{Report, ReportKind};
use profile_traits::path;
use resvg::tiny_skia;
use resvg::usvg::{self};
use rustc_hash::{FxHashMap, FxHashSet};
use servo_base::cross_process_instant::CrossProcessInstant;
use servo_base::id::{PipelineId, WebViewId};
use servo_base::threadpool::ThreadPool;
use servo_url::{ImmutableOrigin, ServoUrl};
use uuid::Uuid;
use webrender_api::ImageKey as WebRenderImageKey;
use webrender_api::units::DeviceIntSize;

use crate::svg_fast_raster::{
    SvgPixelBufferPool, compute_scene_raster_size, render_inline_svg_scene_cpu,
};

const MAX_SVG_DEPTH: u32 = 500;
const KEY_CACHE_LOW_WATER_MARK: usize = 4;

thread_local! {
    pub static SUPPRESS_ABORT_IN_PANIC_HOOK: Cell<bool> = const { Cell::new(false) };
}

/// Returns `true` if embedder's custom panic hook handler should *not* treat the panic
/// as a fatal error that requires termination of the engine.
///
/// This is needed to catch and silence panics in `resvg` crate. `servoshell
/// registers a custom panic hook that aborts the process in `hard_fail` mode
/// even when using `catch_unwind`.
pub fn should_panic_hook_suppress_termination() -> bool {
    SUPPRESS_ABORT_IN_PANIC_HOOK.get()
}

// We bake in rippy.png as a fallback, in case the embedder does not provide a broken
// image icon resource. This version is 229 bytes, so don't exchange it against
// something of higher resolution.
const FALLBACK_RIPPY: &[u8] = include_bytes!("resources/rippy.png");

/// The current SVG stack relies on `resvg` to provide the natural dimensions of
/// the SVG, which it automatically infers from the width/height/viewBox properties
/// of the SVG. Since these can be arbitrarily large, this can cause us to allocate
/// a pixmap with very large dimensions leading to the process being killed due to
/// memory exhaustion. For example, the `/css/css-transforms/perspective-svg-001.html`
/// test uses very large values for viewBox. Hence, we just clamp the maximum
/// width/height of the pixmap allocated for rasterization.
const MAX_SVG_PIXMAP_DIMENSION: u32 = 5000;

//
// TODO(gw): Remaining work on image cache:
//     * Make use of the prefetch support in various parts of the code.
//     * Profile time in GetImageIfAvailable - might be worth caching these
//       results per paint / layout.
//
// MAYBE(Yoric):
//     * For faster lookups, it might be useful to store the LoadKey in the
//       DOM once we have performed a first load.

// ======================================================================
// Helper functions.
// ======================================================================

fn has_absolute_svg_length_attr(svg_node: usvg::roxmltree::Node, attr_name: &str) -> bool {
    let Some(raw) = svg_node.attribute(attr_name) else {
        return false;
    };
    let s = raw.trim();
    if s.is_empty() {
        return false;
    }
    // Per SVG 2 / CSS Images 3, only literal numbers or absolute CSS length units
    // establish a natural width/height on an `<svg>` image (percentages like `100%`,
    // relative units, or `auto` do not).
    let lower = s.to_ascii_lowercase();
    let number_part = lower
        .strip_suffix("px")
        .or_else(|| lower.strip_suffix("in"))
        .or_else(|| lower.strip_suffix("cm"))
        .or_else(|| lower.strip_suffix("mm"))
        .or_else(|| lower.strip_suffix("pt"))
        .or_else(|| lower.strip_suffix("pc"))
        .or_else(|| lower.strip_suffix('q'))
        .unwrap_or(&lower)
        .trim();
    number_part
        .parse::<f64>()
        .is_ok_and(|value| value.is_finite() && value >= 0.0)
}

fn parse_svg_viewbox_ratio(svg_node: usvg::roxmltree::Node) -> Option<f32> {
    let view_box = svg_node.attribute("viewBox")?;
    let mut iter = view_box
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|part| !part.is_empty());
    let _min_x = iter.next()?.parse::<f64>().ok()?;
    let _min_y = iter.next()?.parse::<f64>().ok()?;
    let width = iter.next()?.parse::<f64>().ok()?;
    let height = iter.next()?.parse::<f64>().ok()?;
    if iter.next().is_some() {
        return None;
    }
    if width > 0.0 && height > 0.0 && width.is_finite() && height.is_finite() {
        Some((width / height) as f32)
    } else {
        None
    }
}

struct ParsedSvgDocument {
    svg_tree: usvg::Tree,
    natural_width: Option<f32>,
    natural_height: Option<f32>,
    natural_ratio: Option<f32>,
}

fn parse_svg_document_in_memory(
    bytes: &[u8],
    usvg_options: Arc<usvg::Options>,
    font_resolver: Arc<dyn FontResolver>,
) -> Result<ParsedSvgDocument, &'static str> {
    let image_string_href_resolver =
        Box::new(move |_: &str, _: &usvg::Options, _: &usvg::Resolvers| {
            // Do not try to load `href` in <image> as local file path.
            None
        });
    let resolvers = usvg::Resolvers {
        image_href: usvg::ImageHrefResolver {
            resolve_data: usvg::ImageHrefResolver::default_data_resolver(),
            resolve_string: image_string_href_resolver,
        },
        font: font_resolver.as_ref(),
    };

    // For uncompressed UTF-8 SVG, parse XML once via `roxmltree` so we can inspect
    // the root `<svg>` attributes for natural dimensions before handing off to `usvg`.
    if !bytes.starts_with(&[0x1f, 0x8b]) {
        if let Ok(text) = std::str::from_utf8(bytes) {
            let xml_opt = usvg::roxmltree::ParsingOptions {
                allow_dtd: true,
                ..Default::default()
            };
            let xml = usvg::roxmltree::Document::parse_with_options(text, xml_opt)
                .map_err(usvg::Error::ParsingFailed)
                .inspect_err(|error| {
                    warn!("Error when parsing SVG data: {error}");
                })
                .map_err(|_| "Not a valid SVG document")?;

            let root = xml.root_element();
            let has_width = has_absolute_svg_length_attr(root, "width");
            let has_height = has_absolute_svg_length_attr(root, "height");
            let viewbox_ratio = parse_svg_viewbox_ratio(root);

            let svg_tree = usvg::Tree::from_xmltree(&xml, &usvg_options, &resolvers)
                .inspect_err(|error| {
                    warn!("Error when parsing SVG data: {error}");
                })
                .map_err(|_| "Not a valid SVG document")?;

            let tree_size = svg_tree.size();
            let natural_width = has_width.then_some(tree_size.width());
            let natural_height = has_height.then_some(tree_size.height());
            let natural_ratio = match (natural_width, natural_height) {
                (Some(w), Some(h)) if w > 0.0 && h > 0.0 => Some(w / h),
                _ => viewbox_ratio,
            };

            return Ok(ParsedSvgDocument {
                svg_tree,
                natural_width,
                natural_height,
                natural_ratio,
            });
        }
    }

    let svg_tree = usvg::Tree::from_data(bytes, &usvg_options, &resolvers)
        .inspect_err(|error| {
            warn!("Error when parsing SVG data: {error}");
        })
        .map_err(|_| "Not a valid SVG document")?;
    let tree_size = svg_tree.size();
    let natural_ratio = (tree_size.width() > 0.0 && tree_size.height() > 0.0)
        .then_some(tree_size.width() / tree_size.height());
    Ok(ParsedSvgDocument {
        svg_tree,
        natural_width: Some(tree_size.width()),
        natural_height: Some(tree_size.height()),
        natural_ratio,
    })
}

fn decode_bytes_sync(
    image_decoder: &dyn ImageCodec,
    key: LoadKey,
    bytes: &[u8],
    cors: CorsStatus,
    content_type: Option<Mime>,
    usvg_options: Arc<usvg::Options>,
    font_resolver: Arc<dyn FontResolver>,
) -> DecoderMsg {
    let is_svg_document = content_type.is_some_and(|content_type| {
        (
            content_type.type_(),
            content_type.subtype(),
            content_type.suffix(),
        ) == (mime::IMAGE, mime::SVG, Some(mime::XML))
    });

    let image = if is_svg_document {
        parse_svg_document_in_memory(bytes, usvg_options, font_resolver)
            .ok()
            .map(|parsed| {
                RasterOrVectorImage::Vector(VectorImageData {
                    svg_tree: Arc::new(parsed.svg_tree),
                    natural_width: parsed.natural_width,
                    natural_height: parsed.natural_height,
                    natural_ratio: parsed.natural_ratio,
                    cors_status: cors,
                })
            })
    } else {
        load_from_memory(image_decoder, bytes, cors).map(RasterOrVectorImage::Raster)
    };

    DecoderMsg { key, image }
}

fn set_webrender_image_key(
    paint_api: &CrossProcessPaintApi,
    image: &mut RasterImage,
    image_key: WebRenderImageKey,
) {
    if image.id.is_some() {
        return;
    }

    let (descriptor, ipc_shared_memory, should_be_cached) =
        image.webrender_image_descriptor_and_data_for_frame(0);
    let data = SerializableImageData::Raw(ipc_shared_memory);

    paint_api.add_image(image_key, descriptor, data, should_be_cached);
    image.id = Some(image_key);
}

/// Sentinel UUID used by `HTMLImageElement::get_raster_image_data` to request synchronous,
/// size-keyed cached rasterization without allocating a WebRender `ImageKey`.
/// Real inline `<svg>` elements always use `Uuid::new_v4()`, which can never equal `Uuid::nil()`.
const SYNC_VECTOR_RASTERIZE_SENTINEL: Uuid = Uuid::nil();

fn update_webrender_image_in_place(
    paint_api: &CrossProcessPaintApi,
    webview_id: WebViewId,
    image: &mut RasterImage,
    image_key: WebRenderImageKey,
) {
    let (descriptor, ipc_shared_memory, _should_be_cached) =
        image.webrender_image_descriptor_and_data_for_frame(0);
    let data = SerializableImageData::Raw(ipc_shared_memory);

    paint_api.update_images(
        webview_id.into(),
        vec![ImageUpdate::UpdateImage(image_key, descriptor, data, None)].into(),
    );
    image.id = Some(image_key);
}

fn compute_svg_raster_size(
    vector_image: &VectorImageData,
    requested_size: DeviceIntSize,
) -> Option<tiny_skia::IntSize> {
    let natural_size = vector_image.svg_tree.size().to_int_size();
    let natural_tinyskia_size = {
        let width = natural_size.width().min(MAX_SVG_PIXMAP_DIMENSION);
        let height = natural_size.height().min(MAX_SVG_PIXMAP_DIMENSION);
        tiny_skia::IntSize::from_wh(width, height)
    };
    let tinyskia_requested_size = {
        let width = requested_size
            .width
            .try_into()
            .unwrap_or(0)
            .min(MAX_SVG_PIXMAP_DIMENSION);
        let height = requested_size
            .height
            .try_into()
            .unwrap_or(0)
            .min(MAX_SVG_PIXMAP_DIMENSION);
        tiny_skia::IntSize::from_wh(width, height).or(natural_tinyskia_size)
    };
    if natural_tinyskia_size.is_none() {
        debug!("SVG natural size has zero dimension. Not returning image");
        return None;
    }
    if tinyskia_requested_size.is_none() {
        debug!(
            "Asked for requested size {:?} which has zero size, and natural size {:?} has zero dimension. Not returning image",
            requested_size, natural_size
        );
    }
    tinyskia_requested_size
}

fn render_svg_to_raster_image(
    vector_image: &VectorImageData,
    tinyskia_requested_size: tiny_skia::IntSize,
) -> Result<RasterImage, ()> {
    let svg_size = vector_image.svg_tree.size();
    let transform = tiny_skia::Transform::from_scale(
        tinyskia_requested_size.width() as f32 / svg_size.width(),
        tinyskia_requested_size.height() as f32 / svg_size.height(),
    );
    let mut pixmap = tiny_skia::Pixmap::new(
        tinyskia_requested_size.width(),
        tinyskia_requested_size.height(),
    )
    .ok_or(())?;

    // Some SVG documents, primarily ones created by fuzzers, can cause resvg to fail
    // assertions and panic. We catch any panics in `resvg::render` here so that we don't
    // crash the whole engine for such cases. In case of a panic, the completion listeners
    // added for this request will never get called.
    //
    // We also need to set `SUPPRESS_ABORT_IN_PANIC_HOOK` for the duration of the call
    // because servoshell registers a custom hook that intercepts the panic and crashes
    // the process when run in hard_fail mode.
    //
    // `AssertUnwindSafe` should be safe here since we remove the `vector_image` from
    // `store.vector_images` on error and won't use it again.
    SUPPRESS_ABORT_IN_PANIC_HOOK.set(true);
    let resvg_result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        resvg::render(&vector_image.svg_tree, transform, &mut pixmap.as_mut());

        let bytes = pixmap.take();
        let frame = ImageFrame {
            delay: None,
            byte_range: 0..bytes.len(),
            width: tinyskia_requested_size.width(),
            height: tinyskia_requested_size.height(),
        };

        RasterImage {
            metadata: ImageMetadata {
                width: tinyskia_requested_size.width(),
                height: tinyskia_requested_size.height(),
            },
            format: PixelFormat::RGBA8,
            frames: vec![frame],
            bytes: Arc::new(bytes),
            id: None,
            cors_status: vector_image.cors_status,
            load_time: None,
            is_opaque: false,
            loop_count: None,
        }
    }));
    SUPPRESS_ABORT_IN_PANIC_HOOK.set(false);
    resvg_result.map_err(|_| ())
}

struct PendingSvgRasterJob {
    image_id: PendingImageId,
    vector_image: VectorImageData,
    inline_scene: Option<InlineSvgScene>,
    requested_size: DeviceIntSize,
    tinyskia_requested_size: tiny_skia::IntSize,
    svg_id: Option<Uuid>,
}

struct PendingAsyncSvgXml {
    xml_bytes: Vec<u8>,
    usvg_options: Arc<usvg::Options>,
    font_resolver: Arc<dyn FontResolver>,
}

enum PendingAsyncSvgUpdate {
    Xml(PendingAsyncSvgXml),
    Scene(InlineSvgScene),
}

fn render_inline_svg_scene_catching_panics(
    scene: &InlineSvgScene,
    ts_size: tiny_skia::IntSize,
    pool: Option<&mut SvgPixelBufferPool>,
) -> Result<RasterImage, ()> {
    SUPPRESS_ABORT_IN_PANIC_HOOK.set(true);
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        render_inline_svg_scene_cpu(scene, ts_size, pool)
    }));
    SUPPRESS_ABORT_IN_PANIC_HOOK.set(false);
    match result {
        Ok(inner) => inner,
        Err(_) => Err(()),
    }
}

fn spawn_async_inline_svg_update(
    store: Arc<Mutex<ImageCacheStore>>,
    thread_pool: Arc<ThreadPool>,
    svg_id: Uuid,
    initial_update: PendingAsyncSvgUpdate,
) {
    let pool_for_next = thread_pool.clone();
    thread_pool.spawn(move || {
        let mut current = initial_update;
        let mut pixel_pool = {
            let mut store_guard = store.lock();
            store_guard
                .svg_raster_flight
                .get_mut(&svg_id)
                .and_then(|flight| flight.pixel_pool.take())
                .unwrap_or_default()
        };
        loop {
            let (persistent_key, target_size) = {
                let mut store_guard = store.lock();
                if !store_guard.svg_raster_flight.contains_key(&svg_id) {
                    return;
                }
                match store_guard.svg_persistent_images.get(&svg_id) {
                    Some(persistent) if !persistent.needs_layout_size => {
                        (persistent.image_key, persistent.target_size)
                    },
                    _ => {
                        if let Some(flight) = store_guard.svg_raster_flight.get_mut(&svg_id) {
                            flight.pixel_pool = Some(pixel_pool);
                        }
                        if let Some(next_job) = store_guard.take_next_svg_flight_job(svg_id) {
                            drop(store_guard);
                            spawn_svg_rasterization(store.clone(), pool_for_next.clone(), next_job);
                        }
                        return;
                    },
                }
            };

            // Parse (`usvg`) + rasterize (`resvg`) OR fast-rasterize an already-extracted
            // `InlineSvgScene` entirely off `ScriptThread` and outside `store.lock()`, then
            // prepare the WebRender payload before reacquiring the lock for the lightweight IPC send.
            let mut retry_at_new_size = false;
            enum RenderedUpdate {
                Xml {
                    vector_image_data: VectorImageData,
                    descriptor: webrender_api::ImageDescriptor,
                    data: SerializableImageData,
                },
                Scene {
                    descriptor: webrender_api::ImageDescriptor,
                    data: SerializableImageData,
                },
            }

            let rendered = match &current {
                PendingAsyncSvgUpdate::Xml(xml) => {
                    parse_svg_document_in_memory(
                        &xml.xml_bytes,
                        xml.usvg_options.clone(),
                        xml.font_resolver.clone(),
                    )
                    .ok()
                    .and_then(|parsed| {
                        let vector_image_data = VectorImageData {
                            svg_tree: Arc::new(parsed.svg_tree),
                            natural_width: parsed.natural_width,
                            natural_height: parsed.natural_height,
                            natural_ratio: parsed.natural_ratio,
                            cors_status: CorsStatus::Safe,
                        };
                        let ts_size = compute_svg_raster_size(&vector_image_data, target_size)?;
                        let rasterized_image =
                            render_svg_to_raster_image(&vector_image_data, ts_size).ok()?;
                        let (descriptor, ipc_shared_memory, _should_be_cached) =
                            rasterized_image.webrender_image_descriptor_and_data_for_frame(0);
                        Some(RenderedUpdate::Xml {
                            vector_image_data,
                            descriptor,
                            data: SerializableImageData::Raw(ipc_shared_memory),
                        })
                    })
                },
                PendingAsyncSvgUpdate::Scene(scene) => {
                    compute_scene_raster_size(
                        scene.viewport_size,
                        target_size,
                        MAX_SVG_PIXMAP_DIMENSION,
                    )
                    .and_then(|ts_size| {
                        let rasterized_image = render_inline_svg_scene_catching_panics(
                            scene,
                            ts_size,
                            Some(&mut pixel_pool),
                        )
                        .ok()?;
                        let (descriptor, ipc_shared_memory, _should_be_cached) =
                            rasterized_image.webrender_image_descriptor_and_data_for_frame(0);
                        Some(RenderedUpdate::Scene {
                            descriptor,
                            data: SerializableImageData::Raw(ipc_shared_memory),
                        })
                    })
                },
            };

            if let Some(rendered) = rendered {
                let mut store_guard = store.lock();
                if store_guard.svg_raster_flight.contains_key(&svg_id) {
                    let persistent_state =
                        store_guard.svg_persistent_images.get(&svg_id).map(|p| {
                            (
                                p.image_key,
                                p.target_size,
                                p.needs_layout_size,
                                p.last_uploaded_id,
                            )
                        });
                    if let Some((
                        current_key,
                        latest_target_size,
                        needs_layout_size,
                        current_image_id,
                    )) = persistent_state &&
                        current_key == persistent_key &&
                        !needs_layout_size
                    {
                        let (descriptor, data) = match rendered {
                            RenderedUpdate::Xml {
                                vector_image_data,
                                descriptor,
                                data,
                            } => {
                                // Keep `vector_images` up to date with the latest parsed SVG tree so
                                // any subsequent window/CSS resize or DPR change re-rasterizes the
                                // current frame rather than reverting to Frame 1.
                                if let Some(entry) =
                                    store_guard.vector_images.get_mut(&current_image_id)
                                {
                                    *entry = vector_image_data;
                                }
                                if let Some(persistent_mut) =
                                    store_guard.svg_persistent_images.get_mut(&svg_id)
                                {
                                    persistent_mut.latest_inline_scene = None;
                                }
                                (descriptor, data)
                            },
                            RenderedUpdate::Scene { descriptor, data } => {
                                if let PendingAsyncSvgUpdate::Scene(ref scene) = current &&
                                    let Some(persistent_mut) =
                                        store_guard.svg_persistent_images.get_mut(&svg_id)
                                {
                                    persistent_mut.latest_inline_scene = Some(scene.clone());
                                }
                                (descriptor, data)
                            },
                        };
                        if latest_target_size != target_size {
                            // Layout resized this SVG while we were rasterizing at the old
                            // `target_size`; skip uploading the stale size and immediately
                            // re-rasterize at the latest DPR-scaled size.
                            retry_at_new_size = true;
                        } else {
                            let webview_id = store_guard.webview_id;
                            store_guard.paint_api.update_images(
                                webview_id.into(),
                                vec![ImageUpdate::UpdateImage(
                                    persistent_key,
                                    descriptor,
                                    data,
                                    None,
                                )]
                                .into(),
                            );
                            store_guard
                                .paint_api
                                .generate_frame(vec![webview_id.into()]);
                            if let Some(persistent_mut) =
                                store_guard.svg_persistent_images.get_mut(&svg_id)
                            {
                                persistent_mut.uploaded_size = target_size;
                            }
                        }
                    }
                }
            }

            let next_job = {
                let mut store_guard = store.lock();
                if let Some(job) = store_guard.take_next_svg_flight_job(svg_id) {
                    if let Some(flight) = store_guard.svg_raster_flight.get_mut(&svg_id) {
                        flight.pixel_pool = Some(pixel_pool);
                    }
                    Some(job)
                } else {
                    let can_run_async = store_guard
                        .svg_persistent_images
                        .get(&svg_id)
                        .is_some_and(|p| !p.needs_layout_size);
                    if can_run_async &&
                        let Some(flight) = store_guard.svg_raster_flight.get_mut(&svg_id)
                    {
                        if let Some(next_update) = flight.pending_latest_update.take() {
                            flight.in_flight = true;
                            current = next_update;
                            continue;
                        }
                        if retry_at_new_size {
                            flight.in_flight = true;
                            continue;
                        }
                    }
                    if let Some(flight) = store_guard.svg_raster_flight.get_mut(&svg_id) {
                        flight.pixel_pool = Some(pixel_pool);
                    }
                    None
                }
            };

            if let Some(job) = next_job {
                spawn_svg_rasterization(store.clone(), pool_for_next.clone(), job);
            }
            return;
        }
    });
}

fn spawn_svg_rasterization(
    store: Arc<Mutex<ImageCacheStore>>,
    thread_pool: Arc<ThreadPool>,
    job: PendingSvgRasterJob,
) {
    let pool_for_next = thread_pool.clone();
    thread_pool.spawn(move || {
        let PendingSvgRasterJob {
            image_id,
            vector_image,
            inline_scene,
            requested_size,
            tinyskia_requested_size,
            svg_id,
        } = job;

        let mut next_async_update: Option<(Uuid, PendingAsyncSvgUpdate)> = None;
        let render_result = if let Some(ref scene) = inline_scene {
            render_inline_svg_scene_catching_panics(scene, tinyskia_requested_size, None)
                .or_else(|()| render_svg_to_raster_image(&vector_image, tinyskia_requested_size))
        } else {
            render_svg_to_raster_image(&vector_image, tinyskia_requested_size)
        };
        let next_jobs = match render_result {
            Ok(mut rasterized_image) => {
                let mut store_guard = store.lock();
                if let Some(u) = svg_id {
                    if !store_guard.svg_raster_flight.contains_key(&u) {
                        // Inline SVG was evicted/unbound while rasterizing; discard.
                        store_guard
                            .svg_rasterization_task_store
                            .remove_being_rasterized(image_id, requested_size);
                        Vec::new()
                    } else if let Some(persistent) = store_guard.svg_persistent_images.get(&u) {
                        let persistent_key = persistent.image_key;
                        let should_upload = image_id.0 >= persistent.last_uploaded_id.0 &&
                            !persistent.needs_layout_size;
                        if should_upload {
                            update_webrender_image_in_place(
                                &store_guard.paint_api,
                                store_guard.webview_id,
                                &mut rasterized_image,
                                persistent_key,
                            );
                            if let Some(persistent_mut) =
                                store_guard.svg_persistent_images.get_mut(&u)
                            {
                                persistent_mut.uploaded_size = requested_size;
                                persistent_mut.last_uploaded_id = image_id;
                            }
                        } else {
                            rasterized_image.id = Some(persistent_key);
                        }
                        store_guard
                            .svg_rasterization_task_store
                            .remove_being_rasterized(image_id, requested_size);
                        store_guard.complete_load_svg(
                            rasterized_image,
                            image_id,
                            requested_size,
                        );
                        let next_raster_jobs: Vec<PendingSvgRasterJob> = store_guard
                            .take_next_svg_flight_job(u)
                            .into_iter()
                            .collect();
                        let can_run_async = next_raster_jobs.is_empty() &&
                            store_guard
                                .svg_persistent_images
                                .get(&u)
                                .is_some_and(|p| !p.needs_layout_size);
                        if can_run_async &&
                            let Some(flight) = store_guard.svg_raster_flight.get_mut(&u) &&
                            let Some(pending_update) = flight.pending_latest_update.take()
                        {
                            flight.in_flight = true;
                            next_async_update = Some((u, pending_update));
                        }
                        next_raster_jobs
                    } else {
                        // First rasterization for this inline `<svg>`: obtain a persistent
                        // `WebRenderImageKey` via the key cache.
                        store_guard.load_image_with_keycache(PendingKey::Svg((
                            image_id,
                            rasterized_image,
                            requested_size,
                            Some(u),
                        )))
                    }
                } else {
                    store_guard.load_image_with_keycache(PendingKey::Svg((
                        image_id,
                        rasterized_image,
                        requested_size,
                        None,
                    )))
                }
            },
            Err(()) => {
                warn!(
                    "resvg panicked while rasterizing SVG image {image_id:?} at {requested_size:?}"
                );
                let mut store_guard = store.lock();
                store_guard
                    .svg_rasterization_task_store
                    .remove_being_rasterized(image_id, requested_size);
                store_guard
                    .rasterized_vector_images
                    .remove(&(image_id, requested_size));
                store_guard.vector_images.remove(&image_id);
                if let Some(u) = svg_id {
                    let next_raster_jobs: Vec<PendingSvgRasterJob> = store_guard
                        .take_next_svg_flight_job(u)
                        .into_iter()
                        .collect();
                    let can_run_async = next_raster_jobs.is_empty() &&
                        store_guard
                            .svg_persistent_images
                            .get(&u)
                            .is_some_and(|p| !p.needs_layout_size);
                    if can_run_async &&
                        let Some(flight) = store_guard.svg_raster_flight.get_mut(&u) &&
                        let Some(pending_update) = flight.pending_latest_update.take()
                    {
                        flight.in_flight = true;
                        next_async_update = Some((u, pending_update));
                    }
                    next_raster_jobs
                } else {
                    Vec::new()
                }
            },
        };

        if let Some((u, pending_update)) = next_async_update {
            spawn_async_inline_svg_update(store.clone(), pool_for_next.clone(), u, pending_update);
        }
        for next_job in next_jobs {
            spawn_svg_rasterization(store.clone(), pool_for_next.clone(), next_job);
        }
    });
}

// ======================================================================
// Aux structs and enums.
// ======================================================================

/// <https://html.spec.whatwg.org/multipage/#list-of-available-images>
type ImageKey = (ServoUrl, ImmutableOrigin, Option<CorsSettings>);

// Represents all the currently pending loads/decodings. For
// performance reasons, loads are indexed by a dedicated load key.
#[derive(Default, MallocSizeOf)]
struct AllPendingLoads {
    // The loads, indexed by a load key. Used during most operations,
    // for performance reasons.
    loads: FxHashMap<LoadKey, PendingLoad>,

    // Get a load key from its url and requesting origin. Used ony when starting and
    // finishing a load or when adding a new listener.
    url_to_load_key: HashMap<ImageKey, LoadKey>,

    // A counter used to generate instances of LoadKey
    keygen: LoadKeyGenerator,
}

impl AllPendingLoads {
    fn new() -> AllPendingLoads {
        AllPendingLoads {
            loads: FxHashMap::default(),
            url_to_load_key: HashMap::default(),
            keygen: LoadKeyGenerator::new(),
        }
    }

    fn next_id(&mut self) -> LoadKey {
        self.keygen.next()
    }

    // get a PendingLoad from its LoadKey.
    fn get_by_key_mut(&mut self, key: &LoadKey) -> Option<&mut PendingLoad> {
        self.loads.get_mut(key)
    }

    fn remove(&mut self, key: &LoadKey) -> Option<PendingLoad> {
        self.loads.remove(key).inspect(|pending_load| {
            self.url_to_load_key
                .remove(&(
                    pending_load.url.clone(),
                    pending_load.load_origin.clone(),
                    pending_load.cors_setting,
                ))
                .unwrap();
        })
    }

    fn get_cached(
        &mut self,
        url: ServoUrl,
        origin: &ImmutableOrigin,
        cors_status: Option<CorsSettings>,
    ) -> CacheResult<'_> {
        match self
            .url_to_load_key
            .entry((url.clone(), origin.clone(), cors_status))
        {
            Occupied(url_entry) => {
                let load_key = url_entry.get();
                CacheResult::Hit(*load_key, self.loads.get_mut(load_key).unwrap())
            },
            Vacant(url_entry) => {
                let load_key = self.keygen.next();
                url_entry.insert(load_key);

                let pending_load = PendingLoad::new(url, origin.clone(), cors_status);
                match self.loads.entry(load_key) {
                    Occupied(_) => unreachable!(),
                    Vacant(load_entry) => {
                        let mut_load = load_entry.insert(pending_load);
                        CacheResult::Miss(Some((load_key, mut_load)))
                    },
                }
            },
        }
    }
}

/// Result of accessing a cache.
enum CacheResult<'a> {
    /// The value was in the cache.
    Hit(LoadKey, &'a mut PendingLoad),
    /// The value was not in the cache and needed to be regenerated.
    Miss(Option<(LoadKey, &'a mut PendingLoad)>),
}

/// Represents an image that has completed loading.
/// Images that fail to load (due to network or decode
/// failure) are still stored here, so that they aren't
/// fetched again.
#[derive(MallocSizeOf)]
struct CompletedLoad {
    image_response: ImageResponse,
    id: PendingImageId,
}

impl CompletedLoad {
    fn new(image_response: ImageResponse, id: PendingImageId) -> CompletedLoad {
        CompletedLoad { image_response, id }
    }
}

#[derive(Clone, MallocSizeOf)]
struct VectorImageData {
    #[conditional_malloc_size_of]
    svg_tree: Arc<usvg::Tree>,
    natural_width: Option<f32>,
    natural_height: Option<f32>,
    natural_ratio: Option<f32>,
    cors_status: CorsStatus,
}

impl std::fmt::Debug for VectorImageData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorImageData").finish()
    }
}

enum RasterOrVectorImage {
    Raster(RasterImage),
    Vector(VectorImageData),
}

/// Message that the decoder worker threads send to the image cache.
struct DecoderMsg {
    key: LoadKey,
    image: Option<RasterOrVectorImage>,
}

#[derive(MallocSizeOf)]
enum ImageBytes {
    InProgress(Vec<u8>),
    Complete(#[conditional_malloc_size_of] Arc<Vec<u8>>),
}

impl ImageBytes {
    fn extend_from_slice(&mut self, data: &[u8]) {
        match *self {
            ImageBytes::InProgress(ref mut bytes) => bytes.extend_from_slice(data),
            ImageBytes::Complete(_) => panic!("attempted modification of complete image bytes"),
        }
    }

    fn mark_complete(&mut self) -> Arc<Vec<u8>> {
        let mut bytes = {
            let own_bytes = match *self {
                ImageBytes::InProgress(ref mut bytes) => bytes,
                ImageBytes::Complete(_) => panic!("attempted modification of complete image bytes"),
            };
            mem::take(own_bytes)
        };
        bytes.shrink_to_fit();
        let bytes = Arc::new(bytes);
        *self = ImageBytes::Complete(bytes.clone());
        bytes
    }

    fn as_slice(&self) -> &[u8] {
        match *self {
            ImageBytes::InProgress(ref bytes) => bytes,
            ImageBytes::Complete(ref bytes) => bytes,
        }
    }

    fn set_capacity(&mut self, size: usize) {
        match self {
            ImageBytes::InProgress(items) => items.reserve(size.saturating_sub(items.len())),
            ImageBytes::Complete(_) => error!("Want to set capacity on already completed image."),
        }
    }
}

// A key used to communicate during loading.
type LoadKey = PendingImageId;

#[derive(Default, MallocSizeOf)]
struct LoadKeyGenerator {
    counter: u64,
}

impl LoadKeyGenerator {
    fn new() -> LoadKeyGenerator {
        LoadKeyGenerator { counter: 0 }
    }
    fn next(&mut self) -> PendingImageId {
        self.counter += 1;
        PendingImageId(self.counter)
    }
}

#[derive(Debug)]
enum LoadResult {
    LoadedRasterImage(RasterImage),
    LoadedVectorImage(VectorImageData),
    FailedToLoadOrDecode,
}

/// Represents an image that is either being loaded
/// by the resource thread, or decoded by a worker thread.
#[derive(MallocSizeOf)]
struct PendingLoad {
    /// The bytes loaded so far. Reset to an empty vector once loading
    /// is complete and the buffer has been transmitted to the decoder.
    bytes: ImageBytes,

    /// Image metadata, if available.
    metadata: Option<ImageMetadata>,

    /// Once loading is complete, the result of the operation.
    result: Option<Result<(), NetworkError>>,

    /// The time when the response finished loading.
    response_end: Option<CrossProcessInstant>,

    /// The listeners that are waiting for this response to complete.
    listeners: Vec<ImageLoadListener>,

    /// The url being loaded. Do not forget that this may be several Mb
    /// if we are loading a data: url.
    url: ServoUrl,

    /// The origin that requested this load.
    load_origin: ImmutableOrigin,

    /// The CORS attribute setting for the requesting
    cors_setting: Option<CorsSettings>,

    /// The CORS status of this image response.
    cors_status: CorsStatus,

    /// The URL of the final response that contains a body.
    final_url: Option<ServoUrl>,

    /// The MIME type from the `Content-type` header of the HTTP response, if any.
    content_type: Option<Mime>,
}

impl PendingLoad {
    fn new(
        url: ServoUrl,
        load_origin: ImmutableOrigin,
        cors_setting: Option<CorsSettings>,
    ) -> PendingLoad {
        PendingLoad {
            bytes: ImageBytes::InProgress(vec![]),
            metadata: None,
            result: None,
            response_end: None,
            listeners: vec![],
            url,
            load_origin,
            final_url: None,
            cors_setting,
            cors_status: CorsStatus::Unsafe,
            content_type: None,
        }
    }

    fn add_listener(&mut self, listener: ImageLoadListener) {
        self.listeners.push(listener);
    }
}

#[derive(Default, MallocSizeOf)]
struct RasterizationTask {
    #[ignore_malloc_size_of = "Fn is difficult to measure"]
    listeners: Vec<(PipelineId, ImageCacheResponseCallback)>,
    result: Option<RasterImage>,
}

/// Used for storing images that do not have a `WebRenderImageKey` yet.
#[derive(Debug, MallocSizeOf)]
enum PendingKey {
    RasterImage((LoadKey, RasterImage)),
    Svg((LoadKey, RasterImage, DeviceIntSize, Option<Uuid>)),
}

/// Persistent WebRender image registration for an inline `<svg>` element so animations update
/// pixels in place via `ImageUpdate::UpdateImage` without deleting or churning keys.
#[derive(MallocSizeOf)]
struct PersistentSvgImage {
    image_key: WebRenderImageKey,
    /// Layout-authoritative target rasterization size in device pixels (includes DPR).
    /// Always updated synchronously when layout requests rasterization.
    target_size: DeviceIntSize,
    /// Actual device-pixel size most recently uploaded to `image_key` in WebRender.
    uploaded_size: DeviceIntSize,
    /// True after `insert_inline_svg` refreshes inline SVG metadata/sizing until layout
    /// supplies the recomputed DPR-scaled `target_size` via `rasterize_vector_image`.
    needs_layout_size: bool,
    last_uploaded_id: PendingImageId,
    /// Latest extracted fast-path scene so subsequent window/CSS resizes or DPR changes
    /// re-rasterize the current frame rather than reverting to an older XML snapshot.
    #[ignore_malloc_size_of = "latest fast inline SVG scene"]
    latest_inline_scene: Option<InlineSvgScene>,
}

/// Single-flight rasterization state for an inline `<svg>` UUID so continuous animations
/// never pile up concurrent `resvg` jobs or cancel in-flight renders.
#[derive(Default, MallocSizeOf)]
struct SvgRasterFlight {
    in_flight: bool,
    pending_latest: Option<(PendingImageId, DeviceIntSize)>,
    #[ignore_malloc_size_of = "transient async inline SVG update"]
    pending_latest_update: Option<PendingAsyncSvgUpdate>,
    #[ignore_malloc_size_of = "reusable inline SVG pixel buffer pool"]
    pixel_pool: Option<SvgPixelBufferPool>,
}

/// As getting new keys takes a round trip over the constellation, we keep a small cache of them.
/// Additionally, this cache will store image resources that do not have a key yet because those
/// are needed to complete the load.
#[derive(MallocSizeOf)]
struct KeyCache {
    /// Available `WebRenderImageKey`s ready for immediate use.
    keys: Vec<WebRenderImageKey>,
    /// Whether an async key-batch request is currently in flight or being applied.
    batch_in_flight: bool,
    /// We will not process any images anymore because the pipeline is shut down.
    pipeline_closed: bool,
    /// These images are loaded but have no key assigned to yet.
    images_pending_keys: VecDeque<PendingKey>,
    /// A set of `LoadKey` and image size pairs which have been evicted
    /// but are either being rasterized or are in images_pending_key
    evicted_images: HashSet<(LoadKey, DeviceIntSize)>,
}

impl Default for KeyCache {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            batch_in_flight: false,
            pipeline_closed: true,
            images_pending_keys: VecDeque::new(),
            evicted_images: HashSet::new(),
        }
    }
}

impl KeyCache {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            batch_in_flight: false,
            pipeline_closed: false,
            images_pending_keys: VecDeque::new(),
            evicted_images: HashSet::new(),
        }
    }
}

#[derive(Debug, Default, MallocSizeOf)]
/// A structure that stores if a current SVG element with a PendingImageId and a DeviceIntSize is already being rasterized.
struct SvgRasterizationTaskStore(FxHashSet<(PendingImageId, DeviceIntSize)>);

impl SvgRasterizationTaskStore {
    /// Returns true if it is already being rasterized, otherwise false and sets it.
    fn is_or_set_being_rasterized(
        &mut self,
        pending_image_id: PendingImageId,
        size: DeviceIntSize,
    ) -> bool {
        !self.0.insert((pending_image_id, size))
    }

    /// Removes the task
    fn remove_being_rasterized(&mut self, pending_image_id: PendingImageId, size: DeviceIntSize) {
        self.0.remove(&(pending_image_id, size));
    }

    fn remove_all_for_id(&mut self, pending_image_id: PendingImageId) {
        self.0.retain(|(id, _size)| *id != pending_image_id);
    }
}

/// ## Image cache implementation.
#[derive(MallocSizeOf)]
struct ImageCacheStore {
    /// Images that are loading over network, or decoding.
    pending_loads: AllPendingLoads,

    /// Images that have finished loading (successful or not)
    completed_loads: HashMap<ImageKey, CompletedLoad>,

    /// Vector (e.g. SVG) images that have been sucessfully loaded and parsed
    /// but are yet to be rasterized. Since the same SVG data can be used for
    /// rasterizing at different sizes, we use this hasmap to share the data.
    vector_images: FxHashMap<PendingImageId, VectorImageData>,

    /// Vector images for which rasterization at a particular size has started
    /// or completed. If completed, the `result` member of `RasterizationTask`
    /// contains the rasterized image.
    rasterized_vector_images: FxHashMap<(PendingImageId, DeviceIntSize), RasterizationTask>,

    /// Synchronously rasterized vector images cached by `(image_id, size)` for Canvas 2D
    /// `drawImage` / `createPattern` / `createImageBitmap` / WebGL / WebGPU without allocating
    /// WebRender `ImageKey`s.
    sync_rasterized_vector_images: FxHashMap<(PendingImageId, DeviceIntSize), RasterImage>,

    /// Persistent `WebRenderImageKey` per inline `<svg>` UUID for zero-flicker in-place updates.
    svg_persistent_images: FxHashMap<Uuid, PersistentSvgImage>,

    /// Single-flight rasterization state per inline `<svg>` UUID.
    svg_raster_flight: FxHashMap<Uuid, SvgRasterFlight>,

    /// Maps a pending image id to a set of sizes for which that image was requested
    svg_rasterization_task_store: SvgRasterizationTaskStore,

    /// The [`RasterImage`] used for the broken image icon, initialized lazily, only when necessary.
    #[conditional_malloc_size_of]
    broken_image_icon_image: OnceCell<Option<Arc<RasterImage>>>,

    /// Cross-process `Paint` API instance.
    paint_api: CrossProcessPaintApi,

    /// The [`WebView`] of the `Webview` associated with this [`ImageCache`].
    webview_id: WebViewId,

    /// The [`PipelineId`] of the `Pipeline` associated with this [`ImageCache`].
    pipeline_id: PipelineId,

    /// Main struct to handle the cache of `WebRenderImageKey` and
    /// images that do not have a key yet.
    key_cache: KeyCache,
}

impl ImageCacheStore {
    #[cfg(feature = "test-util")]
    fn number_of_rasterize_tasks(&self) -> usize {
        self.svg_rasterization_task_store.0.len()
    }

    fn take_next_svg_flight_job(&mut self, svg_id: Uuid) -> Option<PendingSvgRasterJob> {
        loop {
            let next = {
                let flight = self.svg_raster_flight.get_mut(&svg_id)?;
                match flight.pending_latest.take() {
                    Some(pair) => pair,
                    None => {
                        flight.in_flight = false;
                        return None;
                    },
                }
            };
            let (next_id, next_size) = next;
            let Some(vector_image) = self.vector_images.get(&next_id).cloned() else {
                continue;
            };
            let Some(tinyskia_requested_size) = compute_svg_raster_size(&vector_image, next_size)
            else {
                continue;
            };
            let inline_scene = self
                .svg_persistent_images
                .get_mut(&svg_id)
                .and_then(|persistent| {
                    persistent.target_size = next_size;
                    persistent.needs_layout_size = false;
                    persistent.latest_inline_scene.clone()
                });
            self.rasterized_vector_images
                .entry((next_id, next_size))
                .or_default();
            self.svg_rasterization_task_store
                .is_or_set_being_rasterized(next_id, next_size);
            return Some(PendingSvgRasterJob {
                image_id: next_id,
                vector_image,
                inline_scene,
                requested_size: next_size,
                tinyskia_requested_size,
                svg_id: Some(svg_id),
            });
        }
    }

    /// Finishes loading the image by setting the WebRenderImageKey and calling `complete_load` or `complete_load_svg`.
    fn set_key_and_finish_load(
        &mut self,
        pending_image: PendingKey,
        image_key: WebRenderImageKey,
    ) -> Option<PendingSvgRasterJob> {
        match pending_image {
            PendingKey::RasterImage((pending_id, mut raster_image)) => {
                // We can have concurrent sync and async loads for the same image, so if it's
                // not pending anymore we early return since the async result will be ignored in that case.
                if self.pending_loads.get_by_key_mut(&pending_id).is_none() {
                    return None;
                }
                set_webrender_image_key(&self.paint_api, &mut raster_image, image_key);
                self.complete_load(pending_id, LoadResult::LoadedRasterImage(raster_image));
                None
            },
            PendingKey::Svg((pending_id, mut raster_image, requested_size, svg_id)) => {
                if let Some(u) = svg_id {
                    if !self.svg_raster_flight.contains_key(&u) {
                        self.svg_rasterization_task_store
                            .remove_being_rasterized(pending_id, requested_size);
                        return None;
                    }
                    if let Some(persistent) = self.svg_persistent_images.get(&u) {
                        // A persistent key was already registered; update it in place and return
                        // the unused `image_key` to the cache.
                        let existing_key = persistent.image_key;
                        let should_upload = pending_id.0 >= persistent.last_uploaded_id.0 &&
                            !persistent.needs_layout_size;
                        self.key_cache.keys.push(image_key);
                        if should_upload {
                            update_webrender_image_in_place(
                                &self.paint_api,
                                self.webview_id,
                                &mut raster_image,
                                existing_key,
                            );
                            if let Some(persistent_mut) = self.svg_persistent_images.get_mut(&u) {
                                persistent_mut.uploaded_size = requested_size;
                                persistent_mut.last_uploaded_id = pending_id;
                            }
                        } else {
                            raster_image.id = Some(existing_key);
                        }
                    } else {
                        // If a newer `insert_inline_svg` generation already superseded `pending_id`
                        // before this first key arrived, mark `needs_layout_size` so in-place
                        // updates wait until layout supplies the new generation's DPR-scaled size.
                        let needs_layout_size = !self.vector_images.contains_key(&pending_id);
                        set_webrender_image_key(&self.paint_api, &mut raster_image, image_key);
                        self.svg_persistent_images.insert(
                            u,
                            PersistentSvgImage {
                                image_key,
                                target_size: requested_size,
                                uploaded_size: requested_size,
                                needs_layout_size,
                                last_uploaded_id: pending_id,
                                latest_inline_scene: None,
                            },
                        );
                    }
                    self.svg_rasterization_task_store
                        .remove_being_rasterized(pending_id, requested_size);
                    self.complete_load_svg(raster_image, pending_id, requested_size);
                    return self.take_next_svg_flight_job(u);
                }

                // Non-inline SVG (`<img>` / CSS `background-image`):
                if !self
                    .rasterized_vector_images
                    .contains_key(&(pending_id, requested_size))
                {
                    return None;
                }
                set_webrender_image_key(&self.paint_api, &mut raster_image, image_key);
                self.svg_rasterization_task_store
                    .remove_being_rasterized(pending_id, requested_size);
                self.complete_load_svg(raster_image, pending_id, requested_size);
                None
            },
        }
    }

    /// If a key is available the image will be immediately loaded, otherwise it will load when the next batch of
    /// keys is received. Only call this if the image does not have a `LoadKey` yet.
    fn load_image_with_keycache(&mut self, pending_image: PendingKey) -> Vec<PendingSvgRasterJob> {
        if let PendingKey::Svg((pending_id, ref _raster_image, requested_size, svg_id)) =
            pending_image &&
            self.key_cache
                .evicted_images
                .remove(&(pending_id, requested_size))
        {
            self.svg_rasterization_task_store
                .remove_being_rasterized(pending_id, requested_size);
            return svg_id
                .and_then(|u| self.take_next_svg_flight_job(u))
                .into_iter()
                .collect();
        }
        if self.key_cache.pipeline_closed {
            return Vec::new();
        }
        if let Some(image_key) = self.key_cache.keys.pop() {
            if self.key_cache.keys.len() <= KEY_CACHE_LOW_WATER_MARK {
                self.fetch_more_image_keys();
            }
            self.set_key_and_finish_load(pending_image, image_key)
                .into_iter()
                .collect()
        } else {
            self.key_cache.images_pending_keys.push_back(pending_image);
            self.fetch_more_image_keys();
            Vec::new()
        }
    }

    fn evict_image_from_keycache(
        &mut self,
        image_id: &PendingImageId,
        requested_size: &DeviceIntSize,
    ) {
        self.key_cache
            .evicted_images
            .insert((*image_id, *requested_size));
    }

    fn fetch_more_image_keys(&mut self) {
        if self.key_cache.pipeline_closed || self.key_cache.batch_in_flight {
            return;
        }
        self.key_cache.batch_in_flight = true;
        self.paint_api
            .generate_image_key_async(self.webview_id, self.pipeline_id);
    }

    /// Insert received keys into the cache and complete the loading of images.
    fn insert_keys_and_load_images(
        &mut self,
        image_keys: Vec<WebRenderImageKey>,
    ) -> Vec<PendingSvgRasterJob> {
        if self.key_cache.pipeline_closed {
            return Vec::new();
        }
        self.key_cache.batch_in_flight = false;
        self.key_cache.keys.extend(image_keys);
        let mut next_jobs = Vec::new();
        while !self.key_cache.keys.is_empty() {
            let Some(pending_image) = self.key_cache.images_pending_keys.pop_front() else {
                break;
            };
            next_jobs.extend(self.load_image_with_keycache(pending_image));
        }
        // It is important to fetch new image keys if pending images remain or the cache is low.
        if !self.key_cache.images_pending_keys.is_empty() ||
            self.key_cache.keys.len() <= KEY_CACHE_LOW_WATER_MARK
        {
            self.fetch_more_image_keys();
        }
        next_jobs
    }

    /// Complete the loading the of the rasterized svg image. This needs the `RasterImage` to
    /// already have a `WebRenderImageKey`.
    fn complete_load_svg(
        &mut self,
        rasterized_image: RasterImage,
        pending_image_id: PendingImageId,
        requested_size: DeviceIntSize,
    ) {
        let listeners = {
            self.rasterized_vector_images
                .get_mut(&(pending_image_id, requested_size))
                .map(|task| {
                    task.result = Some(rasterized_image);
                    std::mem::take(&mut task.listeners)
                })
                .unwrap_or_default()
        };

        for (pipeline_id, callback) in listeners {
            callback(ImageCacheResponseMessage::VectorImageRasterizationComplete(
                RasterizationCompleteResponse {
                    pipeline_id,
                    image_id: pending_image_id,
                    requested_size,
                },
            ));
        }
    }

    /// The rest of complete load. This requires that images have a valid `WebRenderImageKey`.
    fn complete_load(&mut self, key: LoadKey, load_result: LoadResult) {
        debug!("Completed decoding for {:?}", load_result);
        let pending_load = match self.pending_loads.remove(&key) {
            Some(load) => load,
            None => return,
        };
        let url = pending_load.final_url;
        let image_response = match load_result {
            LoadResult::LoadedRasterImage(mut raster_image) => {
                assert!(raster_image.id.is_some());
                raster_image.load_time = pending_load.response_end;
                ImageResponse::Loaded(Image::Raster(Arc::new(raster_image)), url.unwrap())
            },
            LoadResult::LoadedVectorImage(vector_image) => {
                self.vector_images.insert(key, vector_image.clone());
                let natural_dimensions = vector_image.svg_tree.size().to_int_size();
                let metadata = ImageMetadata {
                    width: natural_dimensions.width(),
                    height: natural_dimensions.height(),
                };

                let vector_image = VectorImage {
                    id: key,
                    svg_id: None,
                    metadata,
                    natural_width: vector_image.natural_width,
                    natural_height: vector_image.natural_height,
                    natural_ratio: vector_image.natural_ratio,
                    cors_status: vector_image.cors_status,
                    load_time: pending_load.response_end,
                };
                ImageResponse::Loaded(Image::Vector(vector_image), url.unwrap())
            },
            LoadResult::FailedToLoadOrDecode => ImageResponse::FailedToLoadOrDecode,
        };

        let completed_load = CompletedLoad::new(image_response.clone(), key);
        self.completed_loads.insert(
            (
                pending_load.url,
                pending_load.load_origin,
                pending_load.cors_setting,
            ),
            completed_load,
        );

        for listener in pending_load.listeners {
            listener.respond(image_response.clone());
        }
    }

    fn remove_loaded_image(
        &mut self,
        url: &ServoUrl,
        origin: &ImmutableOrigin,
        cors_setting: &Option<CorsSettings>,
    ) {
        if let Some(loaded_image) =
            self.completed_loads
                .remove(&(url.clone(), origin.clone(), *cors_setting)) &&
            let ImageResponse::Loaded(Image::Raster(image), _) = loaded_image.image_response &&
            let Some(id) = image.id
        {
            self.paint_api.update_images(
                self.webview_id.into(),
                vec![ImageUpdate::DeleteImage(id)].into(),
            );
        }
    }

    fn remove_rasterized_vector_image_preserving_persistent(
        &mut self,
        image_id: &PendingImageId,
        device_size: &DeviceIntSize,
        preserve_key: Option<WebRenderImageKey>,
        evict_from_keycache: bool,
    ) -> Vec<(PipelineId, ImageCacheResponseCallback)> {
        if let Some(entry) = self
            .rasterized_vector_images
            .remove(&(*image_id, *device_size))
        {
            if let Some(result) = entry.result {
                if let Some(wr_key) = result.id &&
                    Some(wr_key) != preserve_key
                {
                    self.paint_api.update_images(
                        self.webview_id.into(),
                        vec![ImageUpdate::DeleteImage(wr_key)].into(),
                    );
                }
            } else if evict_from_keycache {
                self.evict_image_from_keycache(image_id, device_size);
            }
            entry.listeners
        } else {
            if evict_from_keycache {
                self.evict_image_from_keycache(image_id, device_size);
            }
            Vec::new()
        }
    }

    /// Return a completed image if it exists, or None if there is no complete load
    /// or the complete load is not fully decoded or is unavailable.
    fn get_completed_image_if_available(
        &self,
        url: ServoUrl,
        origin: ImmutableOrigin,
        cors_setting: Option<CorsSettings>,
    ) -> Option<Result<(Image, ServoUrl), ()>> {
        self.completed_loads
            .get(&(url, origin, cors_setting))
            .map(|completed_load| match &completed_load.image_response {
                ImageResponse::Loaded(image, url) => Ok((image.clone(), url.clone())),
                ImageResponse::FailedToLoadOrDecode | ImageResponse::MetadataLoaded(_) => Err(()),
            })
    }

    /// Handle a message from one of the decoder worker threads or from a sync
    /// decoding operation.
    fn handle_decoder(&mut self, msg: DecoderMsg) {
        let image = match msg.image {
            None => LoadResult::FailedToLoadOrDecode,
            Some(RasterOrVectorImage::Raster(raster_image)) => {
                self.load_image_with_keycache(PendingKey::RasterImage((msg.key, raster_image)));
                return;
            },
            Some(RasterOrVectorImage::Vector(vector_image_data)) => {
                LoadResult::LoadedVectorImage(vector_image_data)
            },
        };
        self.complete_load(msg.key, image);
    }
}

pub struct ImageCacheFactoryImpl {
    /// The data to use for the broken image icon used when images cannot load.
    broken_image_icon_data: Arc<ResourceBytes>,
    /// Thread pool for image decoding
    thread_pool: Arc<ThreadPool>,
    /// The image codec to use for image caches created with this factory.
    image_decoder: Arc<dyn ImageCodec>,
}

impl ImageCacheFactoryImpl {
    pub fn new(image_decoder: Arc<dyn ImageCodec>, broken_image_icon_data: ResourceBytes) -> Self {
        debug!("Creating new ImageCacheFactoryImpl");

        Self {
            broken_image_icon_data: Arc::new(broken_image_icon_data),
            thread_pool: ThreadPool::global(),
            image_decoder,
        }
    }

    pub fn codec(&self) -> Arc<dyn ImageCodec> {
        self.image_decoder.clone()
    }
}

impl ImageCacheFactory for ImageCacheFactoryImpl {
    fn create(
        &self,
        webview_id: WebViewId,
        pipeline_id: PipelineId,
        paint_api: &CrossProcessPaintApi,
        font_resolver: Arc<dyn FontResolver>,
    ) -> Arc<dyn ImageCache> {
        let opt = usvg::Options {
            max_depth: MAX_SVG_DEPTH,
            ..usvg::Options::default()
        };

        let mut store = ImageCacheStore {
            pending_loads: AllPendingLoads::new(),
            completed_loads: HashMap::new(),
            vector_images: FxHashMap::default(),
            rasterized_vector_images: FxHashMap::default(),
            sync_rasterized_vector_images: FxHashMap::default(),
            svg_persistent_images: FxHashMap::default(),
            svg_raster_flight: FxHashMap::default(),
            broken_image_icon_image: OnceCell::new(),
            paint_api: paint_api.clone(),
            pipeline_id,
            webview_id,
            key_cache: KeyCache::new(),
            svg_rasterization_task_store: SvgRasterizationTaskStore::default(),
        };
        // Pre-seed the image key cache asynchronously so early `<canvas>` contexts and images
        // do not block `ScriptThread` on synchronous `generate_image_key_blocking` IPC.
        store.fetch_more_image_keys();

        Arc::new(ImageCacheImpl {
            store: Arc::new(Mutex::new(store)),
            svg_id_image_id_map: Arc::new(Mutex::new(FxHashMap::default())),
            broken_image_icon_data: self.broken_image_icon_data.clone(),
            thread_pool: self.thread_pool.clone(),
            usvg_options: Arc::new(opt),
            usvg_font_resolver: font_resolver,
            image_codec: self.image_decoder.clone(),
        })
    }
}

pub struct ImageCacheImpl {
    /// Per-[`ImageCache`] data.
    store: Arc<Mutex<ImageCacheStore>>,
    /// Maps an SVGElement uuid to a pending image id in the store
    svg_id_image_id_map: Arc<Mutex<FxHashMap<Uuid, PendingImageId>>>,
    /// The data to use for the broken image icon used when images cannot load.
    broken_image_icon_data: Arc<ResourceBytes>,
    /// Thread pool for image decoding. This is shared with other [`ImageCache`]s in the
    /// same process.
    thread_pool: Arc<ThreadPool>,
    /// The options for usvg. Contains a fontdb::Database and fontresolver.
    usvg_options: Arc<usvg::Options>,
    /// A font resolve used for resolving fonts when rasterizing SVGs.
    ///
    /// This is only used inside `usvg::Options` but is here so we can measure it.
    usvg_font_resolver: Arc<dyn FontResolver>,
    /// The [`ImageCodec`] instance we will use to decode and encode images.
    image_codec: Arc<dyn ImageCodec>,
}

impl ImageCache for ImageCacheImpl {
    fn memory_reports(&self, prefix: &str, ops: &mut MallocSizeOfOps) -> Vec<Report> {
        let store_size = self.store.lock().size_of(ops);
        let fontdb_size = self.usvg_options.conditional_size_of(ops);
        let broken_image_size = self.broken_image_icon_data.conditional_size_of(ops);
        let svg_id_map = self.svg_id_image_id_map.conditional_size_of(ops);
        let svg_font_resolver = self.usvg_font_resolver.size_of(ops);
        vec![
            Report {
                path: path![prefix, "image-cache", "cache"],
                kind: ReportKind::ExplicitSystemHeapSize,
                size: store_size,
            },
            Report {
                path: path![prefix, "image-cache", "svg_id_map"],
                kind: ReportKind::ExplicitSystemHeapSize,
                size: svg_id_map,
            },
            Report {
                path: path![prefix, "image-cache", "broken_image_icon"],
                kind: ReportKind::ExplicitSystemHeapSize,
                size: broken_image_size,
            },
            Report {
                path: path![prefix, "image-cache", "svg_font_resolver"],
                kind: ReportKind::ExplicitSystemHeapSize,
                size: svg_font_resolver,
            },
            Report {
                path: path![prefix, "image-cache", "usvg_options"],
                kind: ReportKind::ExplicitSystemHeapSize,
                size: fontdb_size,
            },
        ]
    }

    #[cfg(feature = "test-util")]
    fn number_of_rasterize_tasks(&self) -> usize {
        self.store.lock().number_of_rasterize_tasks()
    }

    fn get_image_key(&self) -> Option<WebRenderImageKey> {
        let (paint_api, webview_id) = {
            let mut store = self.store.lock();
            if let Some(image_key) = store.key_cache.keys.pop() {
                if store.key_cache.keys.len() <= KEY_CACHE_LOW_WATER_MARK {
                    store.fetch_more_image_keys();
                }
                return Some(image_key);
            }

            store.fetch_more_image_keys();
            (store.paint_api.clone(), store.webview_id)
        };

        paint_api.generate_image_key_blocking(webview_id)
    }

    fn get_image(
        &self,
        url: ServoUrl,
        origin: ImmutableOrigin,
        cors_setting: Option<CorsSettings>,
    ) -> Option<Image> {
        let store = self.store.lock();
        let result = store.get_completed_image_if_available(url, origin, cors_setting);
        match result {
            Some(Ok((img, _))) => Some(img),
            _ => None,
        }
    }

    fn get_cached_image_status(
        &self,
        url: ServoUrl,
        origin: &ImmutableOrigin,
        cors_setting: Option<CorsSettings>,
    ) -> ImageCacheResult {
        let mut store = self.store.lock();
        if let Some(result) =
            store.get_completed_image_if_available(url.clone(), origin.clone(), cors_setting)
        {
            match result {
                Ok((image, image_url)) => {
                    debug!("{} is available", url);
                    return ImageCacheResult::Available(ImageOrMetadataAvailable::ImageAvailable {
                        image,
                        url: image_url,
                    });
                },
                Err(()) => {
                    debug!("{} is not available", url);
                    return ImageCacheResult::FailedToLoadOrDecode;
                },
            }
        }

        let result = store
            .pending_loads
            .get_cached(url.clone(), origin, cors_setting);
        match result {
            CacheResult::Hit(key, pl) => match (&pl.result, &pl.metadata) {
                (&Some(Ok(_)), _) => ImageCacheResult::Pending(key),
                (&None, Some(meta)) => {
                    debug!("Metadata available for {} ({:?})", url, key);
                    ImageCacheResult::Available(ImageOrMetadataAvailable::MetadataAvailable(
                        *meta, key,
                    ))
                },
                (&Some(Err(_)), _) | (&None, &None) => {
                    debug!("{} ({:?}) is still pending", url, key);
                    ImageCacheResult::Pending(key)
                },
            },
            CacheResult::Miss(Some((key, _pl))) => {
                debug!("Should be requesting {} ({:?})", url, key);
                ImageCacheResult::ReadyForRequest(key)
            },
            CacheResult::Miss(None) => {
                debug!("Couldn't find an entry for {}", url);
                ImageCacheResult::FailedToLoadOrDecode
            },
        }
    }

    fn add_rasterization_complete_listener(
        &self,
        pipeline_id: PipelineId,
        image_id: PendingImageId,
        requested_size: DeviceIntSize,
        callback: ImageCacheResponseCallback,
    ) {
        {
            let mut store = self.store.lock();
            let key = (image_id, requested_size);
            if !store.vector_images.contains_key(&image_id) {
                warn!("Unknown image requested for rasterization for key {key:?}");
                return;
            };

            let Some(task) = store.rasterized_vector_images.get_mut(&key) else {
                warn!("Image rasterization task not found in the cache for key {key:?}");
                return;
            };

            // If `result` is `None`, the task is still pending.
            if task.result.is_none() {
                task.listeners.push((pipeline_id, callback));
                return;
            }
        }

        callback(ImageCacheResponseMessage::VectorImageRasterizationComplete(
            RasterizationCompleteResponse {
                pipeline_id,
                image_id,
                requested_size,
            },
        ));
    }

    fn rasterize_vector_image(
        &self,
        image_id: PendingImageId,
        requested_size: DeviceIntSize,
        svg_id: Option<Uuid>,
    ) -> RasterizationResult {
        // Synchronous, size-keyed cached rasterization path used by Canvas 2D `drawImage`,
        // `createPattern`, `createImageBitmap`, WebGL, and WebGPU for `HTMLImageElement` SVGs.
        if svg_id == Some(SYNC_VECTOR_RASTERIZE_SENTINEL) {
            let vector_image = {
                let store = self.store.lock();
                if let Some(result) = store
                    .rasterized_vector_images
                    .get(&(image_id, requested_size))
                    .and_then(|task| task.result.as_ref())
                {
                    return RasterizationResult::Image(result.clone());
                }
                if let Some(cached) = store
                    .sync_rasterized_vector_images
                    .get(&(image_id, requested_size))
                {
                    return RasterizationResult::Image(cached.clone());
                }
                let Some(vector_image) = store.vector_images.get(&image_id).cloned() else {
                    warn!("Unknown image id {image_id:?} requested for synchronous rasterization");
                    return RasterizationResult::InvalidSvgParameters;
                };
                vector_image
            };

            let Some(tinyskia_requested_size) =
                compute_svg_raster_size(&vector_image, requested_size)
            else {
                return RasterizationResult::InvalidSvgParameters;
            };

            return match render_svg_to_raster_image(&vector_image, tinyskia_requested_size) {
                Ok(rasterized_image) => {
                    let mut store = self.store.lock();
                    store
                        .sync_rasterized_vector_images
                        .insert((image_id, requested_size), rasterized_image.clone());
                    RasterizationResult::Image(rasterized_image)
                },
                Err(()) => {
                    warn!(
                        "resvg panicked while synchronously rasterizing SVG image {image_id:?} at {requested_size:?}"
                    );
                    self.store.lock().vector_images.remove(&image_id);
                    RasterizationResult::InvalidSvgParameters
                },
            };
        }

        let job = {
            let mut store = self.store.lock();
            let Some(vector_image) = store.vector_images.get(&image_id).cloned() else {
                warn!("Unknown image id {image_id:?} requested for rasterization");
                return RasterizationResult::InvalidSvgParameters;
            };

            let Some(tinyskia_requested_size) =
                compute_svg_raster_size(&vector_image, requested_size)
            else {
                return RasterizationResult::InvalidSvgParameters;
            };

            let mut force_rerasterize_for_size_change = false;
            if let Some(u) = svg_id &&
                let Some(persistent) = store.svg_persistent_images.get_mut(&u)
            {
                persistent.target_size = requested_size;
                persistent.needs_layout_size = false;
                if persistent.uploaded_size != requested_size {
                    force_rerasterize_for_size_change = true;
                }
            }

            // This early return relies on the fact that the result of image rasterization cannot
            // ever be `None`. If that were the case we would need to check whether the entry
            // in the `HashMap` was `Occupied` or not.
            let entry = store
                .rasterized_vector_images
                .entry((image_id, requested_size))
                .or_default();
            if !force_rerasterize_for_size_change &&
                let Some(result) = entry.result.as_ref()
            {
                return RasterizationResult::Image(result.clone());
            }
            if force_rerasterize_for_size_change {
                entry.result = None;
            }

            if let Some(u) = svg_id &&
                let Some(old_mapped_image_id) =
                    self.svg_id_image_id_map.lock().insert(u, image_id) &&
                old_mapped_image_id != image_id
            {
                let preserve_key = store.svg_persistent_images.get(&u).map(|p| p.image_key);
                store.vector_images.remove(&old_mapped_image_id);
                let old_entries = store
                    .rasterized_vector_images
                    .keys()
                    .filter(|(id, _)| *id == old_mapped_image_id)
                    .cloned()
                    .collect::<Vec<_>>();
                for (id, sz) in old_entries {
                    store.remove_rasterized_vector_image_preserving_persistent(
                        &id,
                        &sz,
                        preserve_key,
                        false,
                    );
                }
                store
                    .svg_rasterization_task_store
                    .remove_all_for_id(old_mapped_image_id);
            }

            if store
                .svg_rasterization_task_store
                .is_or_set_being_rasterized(image_id, requested_size)
            {
                return RasterizationResult::PendingRasterization;
            }

            if let Some(u) = svg_id {
                let flight = store.svg_raster_flight.entry(u).or_default();
                if flight.in_flight {
                    flight.pending_latest = Some((image_id, requested_size));
                    store
                        .svg_rasterization_task_store
                        .remove_being_rasterized(image_id, requested_size);
                    return RasterizationResult::PendingRasterization;
                }
                flight.in_flight = true;
            }

            let inline_scene = svg_id.and_then(|u| {
                store
                    .svg_persistent_images
                    .get(&u)
                    .and_then(|p| p.latest_inline_scene.clone())
            });
            PendingSvgRasterJob {
                image_id,
                vector_image,
                inline_scene,
                requested_size,
                tinyskia_requested_size,
                svg_id,
            }
        };

        spawn_svg_rasterization(self.store.clone(), self.thread_pool.clone(), job);
        RasterizationResult::PendingRasterization
    }

    /// Add a new listener for the given pending image id. If the image is already present,
    /// the responder will still receive the expected response.
    fn add_listener(&self, listener: ImageLoadListener) {
        let mut store = self.store.lock();
        self.add_listener_with_store(&mut store, listener);
    }

    fn evict_completed_image(
        &self,
        url: &ServoUrl,
        origin: &ImmutableOrigin,
        cors_setting: &Option<CorsSettings>,
    ) {
        let mut store = self.store.lock();
        store.remove_loaded_image(url, origin, cors_setting);
    }

    fn evict_rasterized_image(&self, svg_id: &Uuid) {
        let mut evicted_load_listeners = Vec::new();
        let mut evicted_raster_listeners = Vec::new();
        {
            let mut store = self.store.lock();
            store.svg_raster_flight.remove(svg_id);
            let persistent_key = store
                .svg_persistent_images
                .remove(svg_id)
                .map(|persistent| persistent.image_key);

            if let Some(mapped_image_id) = self.svg_id_image_id_map.lock().remove(svg_id) {
                if let Some(pending_load) = store.pending_loads.remove(&mapped_image_id) {
                    evicted_load_listeners = pending_load.listeners;
                }
                store.vector_images.remove(&mapped_image_id);
                store
                    .sync_rasterized_vector_images
                    .retain(|(id, _), _| *id != mapped_image_id);
                store
                    .svg_rasterization_task_store
                    .remove_all_for_id(mapped_image_id);
                let images_to_remove = store
                    .rasterized_vector_images
                    .keys()
                    .filter(|(id, _size)| *id == mapped_image_id)
                    .cloned()
                    .collect::<Vec<_>>();
                for (id, requested_size) in images_to_remove {
                    let listeners = store.remove_rasterized_vector_image_preserving_persistent(
                        &id,
                        &requested_size,
                        persistent_key,
                        true,
                    );
                    if !listeners.is_empty() {
                        evicted_raster_listeners.push((id, requested_size, listeners));
                    }
                }
            }

            if let Some(key) = persistent_key {
                store.paint_api.update_images(
                    store.webview_id.into(),
                    vec![ImageUpdate::DeleteImage(key)].into(),
                );
            }
        }
        for listener in evicted_load_listeners {
            listener.respond(ImageResponse::FailedToLoadOrDecode);
        }
        for (image_id, requested_size, listeners) in evicted_raster_listeners {
            for (pipeline_id, callback) in listeners {
                callback(ImageCacheResponseMessage::VectorImageRasterizationComplete(
                    RasterizationCompleteResponse {
                        pipeline_id,
                        image_id,
                        requested_size,
                    },
                ));
            }
        }
    }

    fn insert_inline_svg(
        &self,
        url: ServoUrl,
        origin: ImmutableOrigin,
        svg_id: Uuid,
        xml_bytes: Vec<u8>,
    ) -> bool {
        let Ok(parsed) = parse_svg_document_in_memory(
            &xml_bytes,
            self.usvg_options.clone(),
            self.usvg_font_resolver.clone(),
        ) else {
            return false;
        };

        let vector_image_data = VectorImageData {
            svg_tree: Arc::new(parsed.svg_tree),
            natural_width: parsed.natural_width,
            natural_height: parsed.natural_height,
            natural_ratio: parsed.natural_ratio,
            cors_status: CorsStatus::Safe,
        };
        let natural_dimensions = vector_image_data.svg_tree.size().to_int_size();
        let metadata = ImageMetadata {
            width: natural_dimensions.width(),
            height: natural_dimensions.height(),
        };

        let mut evicted_load_listeners = Vec::new();
        let mut evicted_raster_listeners = Vec::new();
        {
            let mut store = self.store.lock();
            let key = store.pending_loads.next_id();
            let preserve_key = store.svg_persistent_images.get(&svg_id).map(|p| p.image_key);

            let vector_image = VectorImage {
                id: key,
                svg_id: Some(svg_id),
                metadata,
                natural_width: vector_image_data.natural_width,
                natural_height: vector_image_data.natural_height,
                natural_ratio: vector_image_data.natural_ratio,
                cors_status: vector_image_data.cors_status,
                load_time: Some(CrossProcessInstant::now()),
            };

            store.vector_images.insert(key, vector_image_data);
            let image_response = ImageResponse::Loaded(Image::Vector(vector_image), url.clone());
            let completed_load = CompletedLoad::new(image_response, key);
            if let Some(previous_completed) = store
                .completed_loads
                .insert((url, origin, None), completed_load)
            {
                let old_id = previous_completed.id;
                if old_id != key {
                    store.vector_images.remove(&old_id);
                    store.svg_rasterization_task_store.remove_all_for_id(old_id);
                    let images_to_remove = store
                        .rasterized_vector_images
                        .keys()
                        .filter(|(id, _size)| *id == old_id)
                        .cloned()
                        .collect::<Vec<_>>();
                    for (id, requested_size) in images_to_remove {
                        let listeners = store.remove_rasterized_vector_image_preserving_persistent(
                            &id,
                            &requested_size,
                            preserve_key,
                            false,
                        );
                        if !listeners.is_empty() {
                            evicted_raster_listeners.push((id, requested_size, listeners));
                        }
                    }
                }
            }

            if let Some(old_mapped_image_id) = self.svg_id_image_id_map.lock().insert(svg_id, key) &&
                old_mapped_image_id != key
            {
                if let Some(pending_load) = store.pending_loads.remove(&old_mapped_image_id) {
                    evicted_load_listeners = pending_load.listeners;
                }
                store.vector_images.remove(&old_mapped_image_id);
                store
                    .svg_rasterization_task_store
                    .remove_all_for_id(old_mapped_image_id);
                let images_to_remove = store
                    .rasterized_vector_images
                    .keys()
                    .filter(|(id, _size)| *id == old_mapped_image_id)
                    .cloned()
                    .collect::<Vec<_>>();
                for (id, requested_size) in images_to_remove {
                    let listeners = store.remove_rasterized_vector_image_preserving_persistent(
                        &id,
                        &requested_size,
                        preserve_key,
                        false,
                    );
                    if !listeners.is_empty() {
                        evicted_raster_listeners.push((id, requested_size, listeners));
                    }
                }
            }

            // When this inline `<svg>` already has a persistent `WebRenderImageKey`, we enter
            // `insert_inline_svg` on a root sizing/viewport metadata refresh. Hold off on
            // in-place updates and discard stale queued renders until the upcoming layout pass
            // supplies the recomputed DPR-scaled `target_size` via `rasterize_vector_image`.
            if let Some(persistent) = store.svg_persistent_images.get_mut(&svg_id) {
                persistent.needs_layout_size = true;
                persistent.latest_inline_scene = None;
                if let Some(flight) = store.svg_raster_flight.get_mut(&svg_id) {
                    flight.pending_latest = None;
                    flight.pending_latest_update = None;
                }
            }
        }

        for listener in evicted_load_listeners {
            listener.respond(ImageResponse::FailedToLoadOrDecode);
        }
        for (image_id, requested_size, listeners) in evicted_raster_listeners {
            for (pipeline_id, callback) in listeners {
                callback(ImageCacheResponseMessage::VectorImageRasterizationComplete(
                    RasterizationCompleteResponse {
                        pipeline_id,
                        image_id,
                        requested_size,
                    },
                ));
            }
        }

        true
    }

    fn update_inline_svg_in_place(&self, svg_id: Uuid, xml_bytes: Vec<u8>) -> bool {
        let should_spawn = {
            let mut store = self.store.lock();
            if !store
                .svg_persistent_images
                .get(&svg_id)
                .is_some_and(|p| !p.needs_layout_size)
            {
                return false;
            }
            let pending = PendingAsyncSvgUpdate::Xml(PendingAsyncSvgXml {
                xml_bytes,
                usvg_options: self.usvg_options.clone(),
                font_resolver: self.usvg_font_resolver.clone(),
            });
            let flight = store.svg_raster_flight.entry(svg_id).or_default();
            if flight.in_flight {
                flight.pending_latest_update = Some(pending);
                None
            } else {
                flight.in_flight = true;
                Some(pending)
            }
        };

        if let Some(pending) = should_spawn {
            spawn_async_inline_svg_update(
                self.store.clone(),
                self.thread_pool.clone(),
                svg_id,
                pending,
            );
        }

        true
    }

    fn update_inline_svg_scene_in_place(&self, svg_id: Uuid, scene: InlineSvgScene) -> bool {
        let should_spawn = {
            let mut store = self.store.lock();
            if !store
                .svg_persistent_images
                .get(&svg_id)
                .is_some_and(|p| !p.needs_layout_size)
            {
                return false;
            }
            let pending = PendingAsyncSvgUpdate::Scene(scene);
            let flight = store.svg_raster_flight.entry(svg_id).or_default();
            if flight.in_flight {
                flight.pending_latest_update = Some(pending);
                None
            } else {
                flight.in_flight = true;
                Some(pending)
            }
        };

        if let Some(pending) = should_spawn {
            spawn_async_inline_svg_update(
                self.store.clone(),
                self.thread_pool.clone(),
                svg_id,
                pending,
            );
        }

        true
    }

    fn claim_inline_svg_for_gpu(
        &self,
        svg_id: Uuid,
    ) -> Option<(WebRenderImageKey, DeviceIntSize)> {
        let mut store = self.store.lock();
        let (image_key, target_size) = {
            let persistent = store.svg_persistent_images.get(&svg_id)?;
            if persistent.needs_layout_size ||
                persistent.target_size.width <= 0 ||
                persistent.target_size.height <= 0
            {
                return None;
            }
            (persistent.image_key, persistent.target_size)
        };
        if let Some(flight) = store.svg_raster_flight.get_mut(&svg_id) {
            if flight.in_flight {
                // Let the active CPU rasterization complete first so it cannot overwrite
                // a newer GPU `ExternalImage` update out of order.
                return None;
            }
            flight.pending_latest_update = None;
        }
        Some((image_key, target_size))
    }

    /// Inform the image cache about a response for a pending request.
    fn notify_pending_response(&self, id: PendingImageId, action: FetchResponseMsg) {
        match (action, id) {
            (FetchResponseMsg::ProcessRequestBody(..), _) |
            (FetchResponseMsg::ProcessCspViolations(..), _) => (),
            (FetchResponseMsg::ProcessResponse(_, response), _) => {
                debug!("Received {:?} for {:?}", response.as_ref().map(|_| ()), id);
                let mut store = self.store.lock();
                if let Some(pending_load) = store.pending_loads.get_by_key_mut(&id) {
                    let (cors_status, metadata): (_, Option<Metadata>) = match response {
                        Ok(fetch_metadata) => {
                            (fetch_metadata.cors_status(), Some(fetch_metadata.into()))
                        },
                        Err(_) => (CorsStatus::Unsafe, None),
                    };
                    let (final_url, content_type) = metadata.map_or((None, None), |metadata| {
                        (
                            Some(metadata.final_url),
                            metadata
                                .content_type
                                .map(|content_type| content_type.into_inner().into()),
                        )
                    });
                    pending_load.final_url = final_url;
                    pending_load.content_type = content_type;
                    pending_load.cors_status = cors_status;
                } else {
                    debug!("Pending load for id {:?} already evicted from cache", id);
                }
            },
            (FetchResponseMsg::ProcessResponseChunk(_, data), _) => {
                debug!("Got some data for {:?}", id);
                let mut store = self.store.lock();
                if let Some(pending_load) = store.pending_loads.get_by_key_mut(&id) {
                    pending_load.bytes.extend_from_slice(&data);

                    // jmr0 TODO: possibly move to another task?
                    if pending_load.metadata.is_none() {
                        let mut reader = std::io::Cursor::new(pending_load.bytes.as_slice());
                        if let Ok(info) = imsz_from_reader(&mut reader) {
                            let img_metadata = ImageMetadata {
                                width: info.width as u32,
                                height: info.height as u32,
                            };
                            for listener in &pending_load.listeners {
                                listener.respond(ImageResponse::MetadataLoaded(img_metadata));
                            }
                            pending_load.metadata = Some(img_metadata);
                        }
                    }
                } else {
                    debug!("Pending load for id {:?} already evicted from cache", id);
                }
            },
            (FetchResponseMsg::ProcessResponseEOF(_, result, timing), key) => {
                debug!("Received EOF for {:?}", key);
                match result {
                    Ok(_) => {
                        let (bytes, cors_status, content_type) = {
                            let mut store = self.store.lock();
                            if let Some(pending_load) = store.pending_loads.get_by_key_mut(&id) {
                                pending_load.result = Some(Ok(()));
                                pending_load.response_end = Some(
                                    timing.response_end.unwrap_or_else(CrossProcessInstant::now),
                                );
                                debug!("Async decoding {} ({:?})", pending_load.url, key);
                                (
                                    pending_load.bytes.mark_complete(),
                                    pending_load.cors_status,
                                    pending_load.content_type.clone(),
                                )
                            } else {
                                debug!("Pending load for id {:?} already evicted from cache", id);
                                return;
                            }
                        };

                        let local_store = self.store.clone();
                        let usvg_options = self.usvg_options.clone();
                        let image_decoder = self.image_codec.clone();
                        let font_resolver = self.usvg_font_resolver.clone();
                        self.thread_pool.spawn(move || {
                            let msg = decode_bytes_sync(
                                image_decoder.as_ref(),
                                key,
                                &bytes,
                                cors_status,
                                content_type,
                                usvg_options,
                                font_resolver,
                            );
                            local_store.lock().handle_decoder(msg);
                        });
                    },
                    Err(error) => {
                        debug!("Processing error for {key:?}: {error:?}");
                        let mut store = self.store.lock();
                        store.complete_load(id, LoadResult::FailedToLoadOrDecode)
                    },
                }
            },
            (FetchResponseMsg::ProcessContentLength(_response_id, size), _key) => {
                let mut store = self.store.lock();
                if let Some(pending_load) = store.pending_loads.get_by_key_mut(&id) {
                    pending_load.bytes.set_capacity(size);
                }
            },
        }
    }

    /// This method does not block
    fn dispatch_fill_key_cache_with_batch_of_keys(&self, image_keys: Vec<WebRenderImageKey>) {
        {
            let mut store = self.store.lock();
            if store.key_cache.pipeline_closed {
                return;
            }
            // Fast path: when no decoded images are queued waiting for keys (e.g. initial
            // pre-seed or proactive canvas refill), populate the key cache synchronously so
            // immediately following `get_image_key()` calls on ScriptThread hit the cache
            // without racing a thread-pool task wakeup.
            if store.key_cache.images_pending_keys.is_empty() {
                store.key_cache.keys.extend(image_keys);
                store.key_cache.batch_in_flight = false;
                return;
            }
        }

        let store = self.store.clone();
        let pool_for_next = self.thread_pool.clone();
        self.thread_pool.spawn(move || {
            let next_jobs = store.lock().insert_keys_and_load_images(image_keys);
            for next_job in next_jobs {
                spawn_svg_rasterization(store.clone(), pool_for_next.clone(), next_job);
            }
        });
    }

    fn clear(&self) {
        self.store.lock().clear();
        *self.svg_id_image_id_map.lock() = Default::default();
    }

    fn get_broken_image_icon(&self) -> Option<Arc<RasterImage>> {
        let store = self.store.lock();
        store
            .broken_image_icon_image
            .get_or_init(|| {
                let mut image = load_from_memory(
                    self.image_codec.as_ref(),
                    self.broken_image_icon_data.as_ref().as_ref(),
                    CorsStatus::Unsafe,
                )
                .or_else(|| {
                    load_from_memory(
                        self.image_codec.as_ref(),
                        FALLBACK_RIPPY,
                        CorsStatus::Unsafe,
                    )
                })?;
                let image_key = store
                    .paint_api
                    .generate_image_key_blocking(store.webview_id)
                    .expect("Could not generate image key for broken image icon");
                set_webrender_image_key(&store.paint_api, &mut image, image_key);
                Some(Arc::new(image))
            })
            .clone()
    }

    fn decode_image(&self, buffer: &[u8]) -> Option<DecodedRasterImage> {
        if buffer.is_empty() {
            return None;
        }
        self.image_codec.decode_image(buffer)
    }

    fn codec(&self) -> Arc<dyn ImageCodec> {
        self.image_codec.clone()
    }
}

impl ImageCacheStore {
    /// Clear the image cache.
    // Webrender currently does not care about keys that are loaded but do not have an image attached to it.
    fn clear(&mut self) {
        let mut keys_to_delete: FxHashSet<WebRenderImageKey> = FxHashSet::default();
        for load in self.completed_loads.values() {
            if let ImageResponse::Loaded(Image::Raster(image), _) = &load.image_response &&
                let Some(id) = image.id
            {
                keys_to_delete.insert(id);
            }
        }
        for task in self.rasterized_vector_images.values() {
            if let Some(id) = task.result.as_ref().and_then(|r| r.id) {
                keys_to_delete.insert(id);
            }
        }
        for persistent in self.svg_persistent_images.values() {
            keys_to_delete.insert(persistent.image_key);
        }
        if let Some(id) = self
            .broken_image_icon_image
            .get()
            .and_then(|icon| icon.as_ref())
            .and_then(|icon| icon.id)
        {
            keys_to_delete.insert(id);
        }
        let deletions: smallvec::SmallVec<_> = keys_to_delete
            .into_iter()
            .map(ImageUpdate::DeleteImage)
            .collect();
        if !deletions.is_empty() {
            self.paint_api
                .update_images(self.webview_id.into(), deletions);
        }
        // Clear these fields, since `clear()` will be called multiple times,
        // explicitly on pipeline close, and again on Drop (as a safeguard,
        // since we could forget to explicitly clear).
        self.completed_loads = Default::default();
        self.vector_images = Default::default();
        self.rasterized_vector_images = Default::default();
        self.sync_rasterized_vector_images = Default::default();
        self.svg_persistent_images = Default::default();
        self.svg_raster_flight = Default::default();
        self.svg_rasterization_task_store = Default::default();
        self.pending_loads = Default::default();
        self.key_cache = Default::default();

        let _ = self.broken_image_icon_image.take();
    }
}

impl Drop for ImageCacheStore {
    fn drop(&mut self) {
        self.clear();
    }
}

impl ImageCacheImpl {
    /// Require self.store.lock() before calling.
    fn add_listener_with_store(&self, store: &mut ImageCacheStore, listener: ImageLoadListener) {
        let id = listener.id;
        if let Some(load) = store.pending_loads.get_by_key_mut(&id) {
            if let Some(ref metadata) = load.metadata {
                listener.respond(ImageResponse::MetadataLoaded(*metadata));
            }
            load.add_listener(listener);
            return;
        }
        if let Some(load) = store.completed_loads.values().find(|l| l.id == id) {
            listener.respond(load.image_response.clone());
            return;
        }
        warn!("Couldn't find cached entry for listener {:?}", id);
    }
}
