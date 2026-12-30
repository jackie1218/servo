/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::sync::Arc;
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender, unbounded};
use embedder_traits::resources::ResourceBytes;
use malloc_size_of_derive::MallocSizeOf;
use net::image_cache::ImageCacheFactoryImpl;
use net_traits::image_cache::{
    FontResolver, ImageCache, ImageCacheFactory, ImageCacheResponseMessage, ImageCacheResult,
    ImageLoadListener, ImageOrMetadataAvailable, ImageResponse, PendingImageId,
    PendingImageResponse, RasterizationResult,
};
use net_traits::request::RequestId;
use net_traits::{
    FetchMetadata, FetchResponseMsg, FilteredMetadata, Metadata, NetworkError, ResourceFetchTiming,
    ResourceTimingType,
};
use paint_api::{CrossProcessPaintApi, PaintMessage};
use pixels::DefaultImageCodec;
// For dummy Font Resolver
use resvg::usvg::Font;
use servo_base::id::{PipelineId, TEST_PIPELINE_ID, TEST_WEBVIEW_ID};
use servo_url::ServoUrl;
use uuid::Uuid;
use webrender_api::ImageKey;

use crate::mock_origin;

#[derive(MallocSizeOf)]
struct DummyFontResolver(
    #[ignore_malloc_size_of = "Only for tests"] Arc<resvg::usvg::FontdbResolver>,
);

impl DummyFontResolver {
    fn new() -> Self {
        DummyFontResolver(Arc::new(resvg::usvg::FontdbResolver::system()))
    }
}

impl FontResolver for DummyFontResolver {}
impl resvg::usvg::FontResolver for DummyFontResolver {
    fn select_font(&self, font: &Font) -> Option<resvg::usvg::FontKey> {
        self.0.select_font(font)
    }

    fn select_fallback(
        &self,
        c: char,
        font: &Font,
        used: &[resvg::usvg::FontKey],
    ) -> Option<resvg::usvg::FontKey> {
        self.0.select_fallback(c, font, used)
    }

    fn load(&self, key: resvg::usvg::FontKey) -> Option<resvg::usvg::FontData> {
        self.0.load(key)
    }
}

fn create_test_image_cache() -> (Arc<dyn ImageCache>, Receiver<PipelineId>) {
    let (sender, receiver) = unbounded();
    let paint_api = CrossProcessPaintApi::dummy_with_callback(Some(Box::new(move |msg| {
        if let PaintMessage::GenerateImageKeysForPipeline(_, pipeline_id) = msg {
            let _ = sender.send(pipeline_id);
        }
    })));
    let dummy_resolver = Arc::new(DummyFontResolver::new());
    let image_decoder = Arc::new(DefaultImageCodec::default());

    let factory = ImageCacheFactoryImpl::new(image_decoder, ResourceBytes::from_vec(vec![]));
    let cache = factory.create(
        TEST_WEBVIEW_ID,
        TEST_PIPELINE_ID,
        &paint_api,
        dummy_resolver.clone(),
    );
    (cache, receiver)
}

fn handle_pending_key_requests(cache: &Arc<dyn ImageCache>, receiver: &Receiver<PipelineId>) {
    while let Ok(_pipeline_id) = receiver.try_recv() {
        let keys: Vec<_> = (0..10)
            .map(|i| ImageKey::new(webrender_api::IdNamespace(42), i as u32))
            .collect();
        cache.dispatch_fill_key_cache_with_batch_of_keys(keys);
    }
}

fn create_test_listener(id: PendingImageId, sender: Sender<ImageResponse>) -> ImageLoadListener {
    let callback = Box::new(move |msg: ImageCacheResponseMessage| {
        if let ImageCacheResponseMessage::NotifyPendingImageLoadStatus(PendingImageResponse {
            response,
            ..
        }) = msg
        {
            let _ = sender.send(response);
        }
    });
    ImageLoadListener::new(callback, TEST_PIPELINE_ID, id)
}

fn jpeg_image_bytes() -> Vec<u8> {
    include_bytes!("test.jpeg").to_vec()
}

fn svg_image_bytes() -> Vec<u8> {
    br#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
    <circle cx="50" cy="50" r="40" fill="red"/>
</svg>"#
        .to_vec()
}

fn create_test_metadata(mime_type: Option<mime::Mime>) -> FetchMetadata {
    let url = ServoUrl::parse("http://example.com").unwrap();
    let mut metadata = Metadata::default(url);
    metadata.set_content_type(mime_type.as_ref());
    FetchMetadata::Filtered {
        filtered: FilteredMetadata::Opaque,
        unsafe_: metadata,
    }
}

fn create_request_id() -> RequestId {
    RequestId(Uuid::nil())
}

fn create_timing() -> ResourceFetchTiming {
    ResourceFetchTiming::new(ResourceTimingType::Resource)
}

#[test]
fn test_get_cached_image_status_before_request() {
    let (cache, _key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.png").unwrap();
    let origin = mock_origin();

    let result = cache.get_cached_image_status(url, &origin, None);

    match result {
        ImageCacheResult::ReadyForRequest(id) => {
            assert!(id.0 > 0);
        },
        _ => panic!("Expected ReadyForRequest"),
    }
}

#[test]
fn test_get_cached_image_status_no_response_data() {
    let (cache, _key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.png").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    let result = cache.get_cached_image_status(url, &origin, None);

    match result {
        ImageCacheResult::Pending(pending_id) => {
            assert_eq!(id, pending_id);
        },
        _ => panic!("Expected Pending after initial request"),
    }
}

#[test]
fn test_notify_pending_response_with_headers() {
    let (cache, _key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.png").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(create_request_id(), Ok(create_test_metadata(None))),
    );

    let result = cache.get_cached_image_status(url, &origin, None);

    match result {
        ImageCacheResult::Pending(pending_id) => {
            assert_eq!(id, pending_id);
        },
        _ => panic!("Expected Pending after headers received"),
    }
}

#[test]
fn test_notify_pending_response_with_partial_chunk() {
    let (cache, _key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.png").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(create_request_id(), Ok(create_test_metadata(None))),
    );

    let small_chunk = vec![0u8; 10];
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), small_chunk.into()),
    );

    let result = cache.get_cached_image_status(url, &origin, None);

    match result {
        ImageCacheResult::Pending(pending_id) => {
            assert_eq!(id, pending_id);
        },
        _ => panic!("Expected Pending with insufficient data"),
    }
}

#[test]
fn test_notify_pending_response_with_metadata_chunk() {
    let (cache, _key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/test.jpeg").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(create_request_id(), Ok(create_test_metadata(None))),
    );

    let jpeg_bytes = jpeg_image_bytes();
    let metadata_chunk = jpeg_bytes[..200.min(jpeg_bytes.len())].to_vec();
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), metadata_chunk.into()),
    );

    let result = cache.get_cached_image_status(url, &origin, None);

    match result {
        ImageCacheResult::Available(ImageOrMetadataAvailable::MetadataAvailable(metadata, _)) => {
            assert!(metadata.width > 0);
            assert!(metadata.height > 0);
        },
        ImageCacheResult::Pending(_) => {},
        _ => panic!("Expected MetadataAvailable or Pending"),
    }
}

#[test]
fn test_notify_pending_response_complete() {
    let (cache, key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/test.jpeg").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(create_request_id(), Ok(create_test_metadata(None))),
    );

    let jpeg_bytes = jpeg_image_bytes();
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), jpeg_bytes.into()),
    );

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseEOF(create_request_id(), Ok(()), create_timing()),
    );

    loop {
        handle_pending_key_requests(&cache, &key_receiver);
        std::thread::sleep(std::time::Duration::from_millis(10));
        let result = cache.get_cached_image_status(url.clone(), &origin, None);
        if matches!(
            result,
            ImageCacheResult::Available(ImageOrMetadataAvailable::ImageAvailable { .. })
        ) {
            break;
        }
    }

    let image = cache.get_image(url, origin, None);
    assert!(image.is_some());
    assert!(image.unwrap().as_raster_image().is_some());
}

#[test]
fn test_notify_pending_response_network_error() {
    let (cache, _key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.png").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(create_request_id(), Err(NetworkError::InvalidMethod)),
    );

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseEOF(
            create_request_id(),
            Err(NetworkError::InvalidMethod),
            create_timing(),
        ),
    );

    let result = cache.get_cached_image_status(url, &origin, None);
    assert!(matches!(result, ImageCacheResult::FailedToLoadOrDecode));
}

#[test]
fn test_image_listener_on_complete_response() {
    let (cache, key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/test.jpeg").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    let (sender, receiver) = unbounded();
    let listener = create_test_listener(id, sender);

    cache.add_listener(listener);

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(create_request_id(), Ok(create_test_metadata(None))),
    );

    let jpeg_bytes = jpeg_image_bytes();
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), jpeg_bytes.into()),
    );

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseEOF(create_request_id(), Ok(()), create_timing()),
    );

    loop {
        handle_pending_key_requests(&cache, &key_receiver);
        match receiver.recv_timeout(Duration::from_millis(10)) {
            Ok(response) => match response {
                ImageResponse::Loaded(..) | ImageResponse::MetadataLoaded(..) => break,
                _ => {},
            },
            Err(_) => {},
        }
    }
}

#[test]
fn test_image_listener_on_network_error() {
    let (cache, _key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.png").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    let (sender, receiver) = unbounded();
    let listener = create_test_listener(id, sender);

    cache.add_listener(listener);

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(create_request_id(), Err(NetworkError::InvalidMethod)),
    );

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseEOF(
            create_request_id(),
            Err(NetworkError::InvalidMethod),
            create_timing(),
        ),
    );

    match receiver.recv_timeout(std::time::Duration::from_millis(100)) {
        Ok(ImageResponse::FailedToLoadOrDecode) => {},
        Ok(_) => panic!("Expected FailedToLoadOrDecode response"),
        Err(_) => panic!("Expected to receive error response"),
    }
}

#[test]
fn test_image_listener_on_metadata_available() {
    let (cache, _key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/test.jpeg").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    let (sender, receiver) = unbounded();
    let listener = create_test_listener(id, sender);

    cache.add_listener(listener);

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(create_request_id(), Ok(create_test_metadata(None))),
    );

    let jpeg_bytes = jpeg_image_bytes();
    let metadata_chunk = jpeg_bytes[..200.min(jpeg_bytes.len())].to_vec();
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), metadata_chunk.into()),
    );

    match receiver.recv_timeout(std::time::Duration::from_millis(100)) {
        Ok(ImageResponse::MetadataLoaded(metadata)) => {
            assert!(metadata.width > 0);
            assert!(metadata.height > 0);
        },
        Ok(_) => {},
        Err(_) => {},
    }
}

#[test]
fn test_get_image_returns_none_when_not_loaded() {
    let (cache, _key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.png").unwrap();
    let origin = mock_origin();

    let image = cache.get_image(url, origin, None);
    assert!(image.is_none());
}

#[test]
fn test_multiple_listeners_same_image() {
    let (cache, key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/test.jpeg").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    let (sender1, receiver1) = unbounded();
    let listener1 = create_test_listener(id, sender1);

    let (sender2, receiver2) = unbounded();
    let listener2 = create_test_listener(id, sender2);

    cache.add_listener(listener1);
    cache.add_listener(listener2);

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(create_request_id(), Ok(create_test_metadata(None))),
    );

    let jpeg_bytes = jpeg_image_bytes();
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), jpeg_bytes.into()),
    );

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseEOF(create_request_id(), Ok(()), create_timing()),
    );

    loop {
        handle_pending_key_requests(&cache, &key_receiver);
        match receiver1.recv_timeout(Duration::from_millis(10)) {
            Ok(ImageResponse::Loaded(..) | ImageResponse::MetadataLoaded(..)) => break,
            Ok(_) => {},
            Err(_) => {},
        }
    }

    loop {
        handle_pending_key_requests(&cache, &key_receiver);
        match receiver2.recv_timeout(Duration::from_millis(10)) {
            Ok(ImageResponse::Loaded(..) | ImageResponse::MetadataLoaded(..)) => break,
            Ok(_) => {},
            Err(_) => {},
        }
    }
}

#[test]
fn test_cached_image_reuse() {
    let (cache, key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/test.jpeg").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(create_request_id(), Ok(create_test_metadata(None))),
    );

    let jpeg_bytes = jpeg_image_bytes();
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), jpeg_bytes.into()),
    );

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseEOF(create_request_id(), Ok(()), create_timing()),
    );

    loop {
        handle_pending_key_requests(&cache, &key_receiver);
        std::thread::sleep(std::time::Duration::from_millis(10));
        let result = cache.get_cached_image_status(url.clone(), &origin, None);
        if matches!(result, ImageCacheResult::Available(_)) {
            break;
        }
    }
}

#[test]
fn test_svg_rasterization() {
    let (cache, key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.svg").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(
            create_request_id(),
            Ok(create_test_metadata(Some(mime::IMAGE_SVG))),
        ),
    );

    let svg_bytes = svg_image_bytes();
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), svg_bytes.into()),
    );

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseEOF(create_request_id(), Ok(()), create_timing()),
    );

    let vec_img = loop {
        handle_pending_key_requests(&cache, &key_receiver);
        std::thread::sleep(std::time::Duration::from_millis(10));
        let result = cache.get_cached_image_status(url.clone(), &origin, None);
        let ImageCacheResult::Available(ImageOrMetadataAvailable::ImageAvailable { image, .. }) =
            result
        else {
            continue;
        };

        let net_traits::image_cache::Image::Vector(vec_img) = image else {
            panic!("Expected vector image");
        };
        break vec_img;
    };

    let size = webrender_api::units::DeviceIntSize::new(100, 100);
    cache.rasterize_vector_image(vec_img.id, size, None);
}

#[test]
fn test_rasterization_listener() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let (cache, key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.svg").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(
            create_request_id(),
            Ok(create_test_metadata(Some(mime::IMAGE_SVG))),
        ),
    );

    let svg_bytes = svg_image_bytes();
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), svg_bytes.into()),
    );

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseEOF(create_request_id(), Ok(()), create_timing()),
    );

    let vec_img = loop {
        handle_pending_key_requests(&cache, &key_receiver);
        std::thread::sleep(std::time::Duration::from_millis(10));
        let result = cache.get_cached_image_status(url.clone(), &origin, None);
        let ImageCacheResult::Available(ImageOrMetadataAvailable::ImageAvailable { image, .. }) =
            result
        else {
            continue;
        };

        let net_traits::image_cache::Image::Vector(vec_img) = image else {
            panic!("Expected vector image");
        };
        break vec_img;
    };

    let size = webrender_api::units::DeviceIntSize::new(100, 100);
    let notified = Arc::new(AtomicBool::new(false));
    let notified_clone = notified.clone();

    let callback = Box::new(move |msg: ImageCacheResponseMessage| {
        if let ImageCacheResponseMessage::VectorImageRasterizationComplete(_) = msg {
            notified_clone.store(true, Ordering::SeqCst);
        }
    });

    cache.rasterize_vector_image(vec_img.id, size, None);

    cache.add_rasterization_complete_listener(TEST_PIPELINE_ID, vec_img.id, size, callback);

    loop {
        handle_pending_key_requests(&cache, &key_receiver);
        if notified.load(Ordering::SeqCst) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

#[test]
/// Test if multiple rasterization requests rasterize the svg only once.
fn test_svg_rasterization_do_not_double_rasterize() {
    let (cache, _key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.svg").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(
            create_request_id(),
            Ok(create_test_metadata(Some(mime::IMAGE_SVG))),
        ),
    );

    let svg_bytes = svg_image_bytes();
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), svg_bytes.into()),
    );

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseEOF(create_request_id(), Ok(()), create_timing()),
    );

    let vec_img = loop {
        std::thread::sleep(std::time::Duration::from_millis(10));
        let result = cache.get_cached_image_status(url.clone(), &origin, None);
        let ImageCacheResult::Available(ImageOrMetadataAvailable::ImageAvailable { image, .. }) =
            result
        else {
            continue;
        };

        let net_traits::image_cache::Image::Vector(vec_img) = image else {
            panic!("Expected vector image");
        };
        break vec_img;
    };

    let size = webrender_api::units::DeviceIntSize::new(100, 100);
    // Because we do not set image keys yet, the rasterization task will never finish, so we know the added tasks will stay in the queue.
    assert!(matches!(
        cache.rasterize_vector_image(vec_img.id, size, None),
        RasterizationResult::PendingRasterization
    ));
    assert!(matches!(
        cache.rasterize_vector_image(vec_img.id, size, None),
        RasterizationResult::PendingRasterization
    ));
    assert_eq!(cache.number_of_rasterize_tasks(), 1);
}

#[test]
fn test_svg_rasterize_zero_size_fallback() {
    let (cache, key_receiver) = create_test_image_cache();
    let url = ServoUrl::parse("http://example.com/image.svg").unwrap();
    let origin = mock_origin();

    let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
        ImageCacheResult::ReadyForRequest(id) => id,
        _ => panic!("Expected ReadyForRequest"),
    };

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponse(
            create_request_id(),
            Ok(create_test_metadata(Some(mime::IMAGE_SVG))),
        ),
    );

    let svg_bytes = svg_image_bytes();
    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseChunk(create_request_id(), svg_bytes.into()),
    );

    cache.notify_pending_response(
        id,
        FetchResponseMsg::ProcessResponseEOF(create_request_id(), Ok(()), create_timing()),
    );

    let vec_img = loop {
        handle_pending_key_requests(&cache, &key_receiver);
        std::thread::sleep(std::time::Duration::from_millis(10));
        let result = cache.get_cached_image_status(url.clone(), &origin, None);
        let ImageCacheResult::Available(ImageOrMetadataAvailable::ImageAvailable { image, .. }) =
            result
        else {
            continue;
        };

        let net_traits::image_cache::Image::Vector(vec_img) = image else {
            panic!("Expected vector image");
        };
        break vec_img;
    };

    let size = webrender_api::units::DeviceIntSize::new(0, 100);
    assert!(matches!(
        cache.rasterize_vector_image(vec_img.id, size, None),
        RasterizationResult::PendingRasterization
    ));
    let size = webrender_api::units::DeviceIntSize::new(100, 0);
    assert!(matches!(
        cache.rasterize_vector_image(vec_img.id, size, None),
        RasterizationResult::PendingRasterization
    ));
    let size = webrender_api::units::DeviceIntSize::new(0, 0);
    assert!(matches!(
        cache.rasterize_vector_image(vec_img.id, size, None),
        RasterizationResult::PendingRasterization
    ));

    assert!(matches!(
        cache.rasterize_vector_image(net_traits::image_cache::PendingImageId(99999), size, None),
        RasterizationResult::InvalidSvgParameters
    ));
}

#[test]
fn test_svg_natural_dimensions_extraction() {
    let load_svg = |url_str: &str, svg_xml: &str| {
        let (cache, key_receiver) = create_test_image_cache();
        let url = ServoUrl::parse(url_str).unwrap();
        let origin = mock_origin();

        let id = match cache.get_cached_image_status(url.clone(), &origin, None) {
            ImageCacheResult::ReadyForRequest(id) => id,
            _ => panic!("Expected ReadyForRequest"),
        };

        cache.notify_pending_response(
            id,
            FetchResponseMsg::ProcessResponse(
                create_request_id(),
                Ok(create_test_metadata(Some(mime::IMAGE_SVG))),
            ),
        );
        cache.notify_pending_response(
            id,
            FetchResponseMsg::ProcessResponseChunk(
                create_request_id(),
                svg_xml.as_bytes().to_vec().into(),
            ),
        );
        cache.notify_pending_response(
            id,
            FetchResponseMsg::ProcessResponseEOF(create_request_id(), Ok(()), create_timing()),
        );

        loop {
            handle_pending_key_requests(&cache, &key_receiver);
            std::thread::sleep(std::time::Duration::from_millis(10));
            let result = cache.get_cached_image_status(url.clone(), &origin, None);
            let ImageCacheResult::Available(ImageOrMetadataAvailable::ImageAvailable {
                image,
                ..
            }) = result
            else {
                continue;
            };
            let net_traits::image_cache::Image::Vector(vec_img) = image else {
                panic!("Expected vector image");
            };
            return vec_img;
        }
    };

    // viewBox-only SVG (no width/height): no natural width/height, only natural aspect ratio.
    let viewbox_only = load_svg(
        "http://example.com/firefox.svg",
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><rect width="512" height="512"/></svg>"#,
    );
    assert_eq!(viewbox_only.natural_width, None);
    assert_eq!(viewbox_only.natural_height, None);
    assert_eq!(viewbox_only.natural_ratio, Some(1.0));

    // Negative viewBox (e.g. Material icons / webassembly.org external.svg).
    let negative_viewbox = load_svg(
        "http://example.com/external.svg",
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 -960 960 960"><path d="M0-960h960v960H0z"/></svg>"#,
    );
    assert_eq!(negative_viewbox.natural_width, None);
    assert_eq!(negative_viewbox.natural_height, None);
    assert_eq!(negative_viewbox.natural_ratio, Some(1.0));

    // Percentage width/height + viewBox: percentages do not create natural dimensions.
    let pct_svg = load_svg(
        "http://example.com/pct.svg",
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%" viewBox="0 0 200 100"><rect width="200" height="100"/></svg>"#,
    );
    assert_eq!(pct_svg.natural_width, None);
    assert_eq!(pct_svg.natural_height, None);
    assert_eq!(pct_svg.natural_ratio, Some(2.0));

    // Explicit absolute width and height.
    let explicit_svg = load_svg(
        "http://example.com/explicit.svg",
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="64"><rect width="32" height="64"/></svg>"#,
    );
    assert_eq!(explicit_svg.natural_width, Some(32.0));
    assert_eq!(explicit_svg.natural_height, Some(64.0));
    assert_eq!(explicit_svg.natural_ratio, Some(0.5));

    // Single explicit dimension + viewBox.
    let single_dim_svg = load_svg(
        "http://example.com/single.svg",
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="100px" viewBox="0 0 200 100"><rect width="200" height="100"/></svg>"#,
    );
    assert_eq!(single_dim_svg.natural_width, Some(100.0));
    assert_eq!(single_dim_svg.natural_height, None);
    assert_eq!(single_dim_svg.natural_ratio, Some(2.0));
}

#[test]
fn test_svg_fast_raster_matches_resvg_suits_clip_rects_and_paths_dpr1_and_dpr2() {
    use net::svg_fast_raster::{SvgPixelBufferPool, render_inline_svg_scene_cpu};
    use net_traits::svg_scene::{
        InlineSvgDrawItem, InlineSvgFill, InlineSvgGradientStop, InlineSvgScene, InlineSvgShape,
        compute_linear_gradient_affine, hash_shape_bytes, transform_rect_bbox, union_rect,
    };
    use resvg::tiny_skia::{
        FillRule, IntSize, PathBuilder, Pixmap, Rect, SpreadMode, Transform,
    };

    const SUIT_SHAPES: [&str; 4] = [
        "M0.5,0.214 C0.466,0.164 0.369,0.09 0.267,0.092 C0.137,0.093 -0,0.186 -0,0.345 C-0,0.659 0.395,0.655 0.5,0.938 C0.605,0.655 1,0.659 1,0.345 C1,0.186 0.863,0.093 0.733,0.092 C0.631,0.09 0.534,0.164 0.5,0.214 z",
        "M0.5,0.018 C0.62,0.018 0.718,0.115 0.718,0.235 C0.718,0.31 0.679,0.377 0.618,0.418 C0.657,0.393 0.703,0.382 0.749,0.381 C0.869,0.381 0.967,0.468 0.967,0.588 C0.967,0.709 0.869,0.806 0.749,0.806 C0.664,0.805 0.578,0.756 0.542,0.677 C0.538,0.799 0.605,0.918 0.708,0.982 C0.593,0.941 0.407,0.941 0.292,0.982 C0.397,0.917 0.461,0.799 0.459,0.676 C0.422,0.756 0.337,0.804 0.251,0.806 C0.131,0.806 0.033,0.709 0.033,0.588 C0.033,0.468 0.131,0.381 0.251,0.381 C0.298,0.38 0.342,0.395 0.382,0.418 C0.319,0.378 0.284,0.309 0.282,0.235 C0.282,0.115 0.38,0.018 0.5,0.018 z",
        "M0.301,0.982 C0.374,0.941 0.469,0.804 0.469,0.72 C0.374,0.857 0.039,0.825 0.049,0.563 C0.059,0.28 0.406,0.269 0.5,0.018 C0.594,0.269 0.941,0.28 0.951,0.563 C0.961,0.825 0.626,0.857 0.531,0.72 C0.531,0.804 0.626,0.941 0.699,0.982 C0.584,0.941 0.416,0.941 0.301,0.982",
        "M0.495,0 C0.424,0.153 0.199,0.439 0.128,0.5 C0.199,0.561 0.424,0.847 0.495,1 C0.566,0.847 0.791,0.561 0.862,0.5 C0.791,0.439 0.566,0.153 0.495,0 z",
    ];

    // Parse the 4 canonical suit shapes via usvg to construct exact reference InlineSvgShape values.
    let mut shapes = Vec::with_capacity(4);
    for (i, d) in SUIT_SHAPES.iter().enumerate() {
        let single_svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"><path d="{d}"/></svg>"#
        );
        let tree = resvg::usvg::Tree::from_str(
            &single_svg,
            &resvg::usvg::Options::default(),
            &resvg::usvg::Resolvers::default(),
        )
        .expect("valid suit shape");
        let path = match &tree.root().children()[0] {
            resvg::usvg::Node::Path(p) => p.data().clone(),
            _ => panic!("expected Path node for suit shape {i}"),
        };
        let bounds = path.bounds();
        shapes.push(Arc::new(InlineSvgShape {
            id: hash_shape_bytes(b'P', d.as_bytes()),
            path,
            bounds,
        }));
    }

    // Build a 40-particle Suits scene (20 collapsed clip-path rects + 20 direct paths, >= 32
    // so the Rayon parallel horizontal strip rasterizer is exercised) alongside exact XML.
    let vw = 400u32;
    let vh = 300u32;
    let mut xml = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{vw}" height="{vh}"><defs id="gradients">"#
    );
    let mut stops = Vec::new();
    let mut items = Vec::new();
    let mut content_bbox: Option<Rect> = None;

    for i in 0..40usize {
        let rot = ((i * 37) % 360) as f32;
        let r0 = ((i * 53 + 40) % 210) as u8;
        let g0 = ((i * 97 + 30) % 210) as u8;
        let b0 = ((i * 131 + 20) % 210) as u8;
        let r1 = ((i * 71 + 80) % 240) as u8;
        let g1 = ((i * 43 + 90) % 240) as u8;
        let b1 = ((i * 29 + 110) % 240) as u8;
        xml.push_str(&format!(
            r##"<linearGradient id="g{i}" gradientTransform="rotate({rot})"><stop offset="0%" stop-color="#{r0:02x}{g0:02x}{b0:02x}"/><stop offset="100%" stop-color="#{r1:02x}{g1:02x}{b1:02x}"/></linearGradient>"##
        ));
    }
    xml.push_str(r#"</defs><defs id="shapes">"#);
    for (idx, d) in SUIT_SHAPES.iter().enumerate() {
        let k = idx + 1;
        xml.push_str(&format!(
            r#"<clipPath id="s{k}" clipPathUnits="objectBoundingBox"><path d="{d}"/></clipPath>"#
        ));
    }
    xml.push_str("</defs>");

    for i in 0..40usize {
        let shape_idx = i % 4;
        let sz = 32.0 + ((i * 7) % 28) as f32;
        let x = 35.0 + ((i % 8) as f32) * 46.0;
        let y = 35.0 + ((i / 8) as f32) * 56.0;
        let angle = ((i * 29) % 360) as f32;
        let rot = ((i * 37) % 360) as f32;
        let r0 = ((i * 53 + 40) % 210) as f32 / 255.0;
        let g0 = ((i * 97 + 30) % 210) as f32 / 255.0;
        let b0 = ((i * 131 + 20) % 210) as f32 / 255.0;
        let r1 = ((i * 71 + 80) % 240) as f32 / 255.0;
        let g1 = ((i * 43 + 90) % 240) as f32 / 255.0;
        let b1 = ((i * 29 + 110) % 240) as f32 / 255.0;

        let stops_start = stops.len() as u32;
        stops.push(InlineSvgGradientStop {
            offset: 0.0,
            color: [r0, g0, b0, 1.0],
        });
        stops.push(InlineSvgGradientStop {
            offset: 1.0,
            color: [r1, g1, b1, 1.0],
        });
        let grad_ts = Transform::from_rotate(rot);

        let is_clip_rect = i % 2 == 1;
        let (item_ts, grad_to_shape) = if is_clip_rect {
            let half = sz * 0.5;
            xml.push_str(&format!(
                r#"<rect x="0" y="0" width="{sz}" height="{sz}" clip-path="url(#s{})" fill="url(#g{i})" transform="translate({x},{y}) rotate({angle},0,0) translate(-{half},-{half})"/>"#,
                shape_idx + 1
            ));
            let elem_ts = Transform::from_translate(x, y)
                .pre_rotate(angle)
                .pre_translate(-half, -half);
            let rect_bbox = Rect::from_xywh(0.0, 0.0, sz, sz)
                .unwrap()
                .to_non_zero_rect()
                .unwrap();
            let clip_to_rect = Transform::from_bbox(rect_bbox);
            // Collapsed rect + objectBoundingBox clipPath: gradient_to_shape == grad_ts.
            let g_to_shape = clip_to_rect
                .invert()
                .unwrap()
                .pre_concat(Transform::from_bbox(rect_bbox).pre_concat(grad_ts));
            (elem_ts.pre_concat(clip_to_rect), g_to_shape)
        } else {
            xml.push_str(&format!(
                r#"<path d="{}" fill="url(#g{i})" transform="translate({x},{y}) rotate({angle},0,0) scale({sz}) translate(-0.5,-0.5)"/>"#,
                SUIT_SHAPES[shape_idx]
            ));
            let elem_ts = Transform::from_translate(x, y)
                .pre_rotate(angle)
                .pre_scale(sz, sz)
                .pre_translate(-0.5, -0.5);
            let path_bbox = shapes[shape_idx].bounds.to_non_zero_rect().unwrap();
            (elem_ts, Transform::from_bbox(path_bbox).pre_concat(grad_ts))
        };

        let (g_local, g_off) =
            compute_linear_gradient_affine([0.0, 0.0], [1.0, 0.0], grad_to_shape).unwrap();
        let viewport_bbox = transform_rect_bbox(shapes[shape_idx].bounds, item_ts).unwrap();
        content_bbox = union_rect(content_bbox, viewport_bbox);
        items.push(InlineSvgDrawItem {
            shape_index: shape_idx as u32,
            transform: item_ts,
            fill: InlineSvgFill::LinearGradient {
                p0: [0.0, 0.0],
                p1: [1.0, 0.0],
                gradient_to_local: grad_to_shape,
                g_local,
                g_off,
                stops_start,
                stops_len: 2,
                spread_method: SpreadMode::Pad,
                opacity: 1.0,
            },
            fill_rule: FillRule::Winding,
            opacity: 1.0,
            viewport_bbox,
            clip: None,
        });
    }
    xml.push_str("</svg>");

    let scene = InlineSvgScene {
        viewport_size: [vw as f32, vh as f32],
        root_transform: Transform::identity(),
        background: None,
        shapes,
        gradient_stops: stops,
        items,
        content_bbox,
    };

    let ref_tree = resvg::usvg::Tree::from_str(
        &xml,
        &resvg::usvg::Options::default(),
        &resvg::usvg::Resolvers::default(),
    )
    .expect("valid xml");

    // Verify at both DPR=1 (400x300) and DPR=2 (800x600) using SvgPixelBufferPool.
    let mut pool = SvgPixelBufferPool::new();
    for &(rw, rh) in &[(400u32, 300u32), (800u32, 600u32)] {
        let mut ref_pm = Pixmap::new(rw, rh).unwrap();
        let ts = Transform::from_scale(rw as f32 / vw as f32, rh as f32 / vh as f32);
        resvg::render(&ref_tree, ts, &mut ref_pm.as_mut());

        let fast_img =
            render_inline_svg_scene_cpu(&scene, IntSize::from_wh(rw, rh).unwrap(), Some(&mut pool))
                .expect("fast raster succeeded");
        let fast_bytes = &fast_img.bytes;
        let ref_bytes = ref_pm.data();
        assert_eq!(fast_bytes.len(), ref_bytes.len());

        let mut total_abs_diff = 0u64;
        let mut large_diff_pixels = 0usize;
        let mut non_zero_pixels = 0usize;
        for (a, b) in fast_bytes.chunks_exact(4).zip(ref_bytes.chunks_exact(4)) {
            if b[3] > 0 {
                non_zero_pixels += 1;
            }
            let px_max = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| x.abs_diff(y))
                .max()
                .unwrap_or(0);
            total_abs_diff += u64::from(px_max);
            // Clipped rects differ from resvg's sub-pixmap bilinear resample only on subpixel AA edges.
            if px_max > 8 {
                large_diff_pixels += 1;
            }
        }
        let total_px = (rw as usize) * (rh as usize);
        assert!(non_zero_pixels > total_px / 10, "expected substantial painted ink");
        let mean_diff = total_abs_diff as f64 / total_px as f64;
        let large_diff_ratio = large_diff_pixels as f64 / non_zero_pixels as f64;
        assert!(
            mean_diff < 0.35,
            "DPR raster ({rw}x{rh}) diverged too much from resvg: mean_diff={mean_diff:.4}"
        );
        assert!(
            large_diff_ratio < 0.04,
            "DPR raster ({rw}x{rh}) had too many >8-diff pixels ({large_diff_pixels}/{non_zero_pixels} = {large_diff_ratio:.4})"
        );
    }

    // Verify SvgPixelBufferPool dirty-row clearing leaves zero ghost pixels when particles move.
    let unit_rect = Arc::new(InlineSvgShape {
        id: hash_shape_bytes(b'R', b"rect_ghost_test"),
        path: PathBuilder::from_rect(Rect::from_xywh(0.0, 0.0, 1.0, 1.0).unwrap()),
        bounds: Rect::from_xywh(0.0, 0.0, 1.0, 1.0).unwrap(),
    });
    let make_rect_scene = |y: f32| InlineSvgScene {
        viewport_size: [200.0, 200.0],
        root_transform: Transform::identity(),
        background: None,
        shapes: vec![unit_rect.clone()],
        gradient_stops: Vec::new(),
        items: vec![InlineSvgDrawItem {
            shape_index: 0,
            transform: Transform::from_translate(20.0, y).pre_scale(40.0, 40.0),
            fill: InlineSvgFill::Solid([1.0, 0.0, 0.0, 1.0]),
            fill_rule: FillRule::Winding,
            opacity: 1.0,
            viewport_bbox: Rect::from_xywh(20.0, y, 40.0, 40.0).unwrap(),
            clip: None,
        }],
        content_bbox: Some(Rect::from_xywh(20.0, y, 40.0, 40.0).unwrap()),
    };
    let mut reuse_pool = SvgPixelBufferPool::new();
    let frame1 = render_inline_svg_scene_cpu(
        &make_rect_scene(10.0),
        IntSize::from_wh(200, 200).unwrap(),
        Some(&mut reuse_pool),
    )
    .unwrap();
    drop(frame1); // Release sole Arc so frame2 reuses the exact pooled buffer!
    let frame2 = render_inline_svg_scene_cpu(
        &make_rect_scene(140.0),
        IntSize::from_wh(200, 200).unwrap(),
        Some(&mut reuse_pool),
    )
    .unwrap();
    // Top half (rows 0..100) must be 100% transparent zero with no ghost from frame1.
    assert!(
        frame2.bytes[..(100 * 200 * 4)].iter().all(|&b| b == 0),
        "SvgPixelBufferPool left stale ghost pixels in vacated rows"
    );
    // Bottom rect (pixel (40, 160)) must be opaque red.
    let px = (160 * 200 + 40) * 4;
    assert_eq!(&frame2.bytes[px..px + 4], &[255, 0, 0, 255]);
}

#[test]
fn test_svg_fast_raster_matches_resvg_multistop_user_space_viewbox_and_radial() {
    use net::svg_fast_raster::render_inline_svg_scene_cpu;
    use net_traits::svg_scene::{
        InlineSvgClip, InlineSvgDrawItem, InlineSvgFill, InlineSvgGradientStop, InlineSvgScene,
        InlineSvgShape, compute_linear_gradient_affine, hash_shape_bytes, transform_rect_bbox,
    };
    use resvg::tiny_skia::{
        FillRule, IntSize, PathBuilder, Pixmap, Point, Rect, SpreadMode, Transform,
    };

    // 1. Verify exact affine linear gradient projection under non-uniform scale + rotation + shear.
    let grad_to_local = Transform::from_translate(12.0, -7.0)
        .pre_scale(3.5, 0.75)
        .pre_rotate(37.0)
        .pre_concat(Transform::from_skew(0.4, -0.2));
    let p0 = [0.15f32, 0.25];
    let p1 = [0.85f32, 0.65];
    let (g_local, g_off) = compute_linear_gradient_affine(p0, p1, grad_to_local).unwrap();
    let inv = grad_to_local.invert().unwrap();
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len_sq = dx * dx + dy * dy;
    for &(lx, ly) in &[(0.0, 0.0), (10.0, 5.0), (-4.0, 18.0), (50.0, 25.0)] {
        let mut gp = Point::from_xy(lx, ly);
        inv.map_point(&mut gp);
        let t_expected = ((gp.x - p0[0]) * dx + (gp.y - p0[1]) * dy) / len_sq;
        let t_affine = lx * g_local[0] + ly * g_local[1] + g_off;
        assert!(
            (t_expected - t_affine).abs() < 1e-4,
            "affine gradient mismatch at ({lx},{ly}): expected {t_expected}, got {t_affine}"
        );
    }

    // 2. Compare multi-stop userSpaceOnUse + objectBoundingBox linear gradients, radial gradient,
    //    viewBox + preserveAspectRatio="xMidYMid meet", and uncollapsed clipPath against resvg.
    let xml = r##"<svg xmlns="http://www.w3.org/2000/svg" width="300" height="200" viewBox="10 20 200 100" preserveAspectRatio="xMidYMid meet">
        <defs>
            <linearGradient id="lin_user" gradientUnits="userSpaceOnUse" x1="20" y1="30" x2="120" y2="90" spreadMethod="reflect">
                <stop offset="0%" stop-color="#ff2200"/>
                <stop offset="35%" stop-color="#ffee00"/>
                <stop offset="70%" stop-color="#00cc88"/>
                <stop offset="100%" stop-color="#1133ff"/>
            </linearGradient>
            <radialGradient id="rad_obb" cx="50%" cy="50%" r="50%" fx="35%" fy="35%">
                <stop offset="0%" stop-color="#ffffff"/>
                <stop offset="100%" stop-color="#2244aa"/>
            </radialGradient>
            <clipPath id="cp_user" clipPathUnits="userSpaceOnUse">
                <circle cx="155" cy="70" r="28"/>
            </clipPath>
        </defs>
        <rect x="20" y="30" width="90" height="70" fill="url(#lin_user)"/>
        <rect x="120" y="30" width="70" height="75" fill="url(#rad_obb)" clip-path="url(#cp_user)"/>
    </svg>"##;

    let ref_tree = resvg::usvg::Tree::from_str(
        xml,
        &resvg::usvg::Options::default(),
        &resvg::usvg::Resolvers::default(),
    )
    .expect("valid xml");
    let mut ref_pm = Pixmap::new(300, 200).unwrap();
    resvg::render(&ref_tree, Transform::identity(), &mut ref_pm.as_mut());

    // ViewBox (10, 20, 200, 100) into (300, 200) with xMidYMid meet => scale=1.5, tx=0, ty=25.
    let vb_ts = Transform::from_translate(0.0, 25.0)
        .pre_scale(1.5, 1.5)
        .pre_translate(-10.0, -20.0);

    let unit_rect = Arc::new(InlineSvgShape {
        id: hash_shape_bytes(b'R', b"u_rect"),
        path: PathBuilder::from_rect(Rect::from_xywh(0.0, 0.0, 1.0, 1.0).unwrap()),
        bounds: Rect::from_xywh(0.0, 0.0, 1.0, 1.0).unwrap(),
    });
    let unit_circle = Arc::new(InlineSvgShape {
        id: hash_shape_bytes(b'C', b"u_circle"),
        path: PathBuilder::from_circle(0.0, 0.0, 1.0).unwrap(),
        bounds: Rect::from_xywh(-1.0, -1.0, 2.0, 2.0).unwrap(),
    });

    let stops = vec![
        InlineSvgGradientStop { offset: 0.0, color: [1.0, 0x22 as f32 / 255.0, 0.0, 1.0] },
        InlineSvgGradientStop { offset: 0.35, color: [1.0, 0xee as f32 / 255.0, 0.0, 1.0] },
        InlineSvgGradientStop { offset: 0.70, color: [0.0, 0xcc as f32 / 255.0, 0x88 as f32 / 255.0, 1.0] },
        InlineSvgGradientStop { offset: 1.0, color: [0x11 as f32 / 255.0, 0x33 as f32 / 255.0, 1.0, 1.0] },
        InlineSvgGradientStop { offset: 0.0, color: [1.0, 1.0, 1.0, 1.0] },
        InlineSvgGradientStop { offset: 1.0, color: [0x22 as f32 / 255.0, 0x44 as f32 / 255.0, 0xaa as f32 / 255.0, 1.0] },
    ];

    let r1_to_elem = Transform::from_translate(20.0, 30.0).pre_scale(90.0, 70.0);
    let r1_grad_to_shape = r1_to_elem.invert().unwrap();
    let (g1_local, g1_off) =
        compute_linear_gradient_affine([20.0, 30.0], [120.0, 90.0], r1_grad_to_shape).unwrap();
    let item1_ts = vb_ts.pre_concat(r1_to_elem);

    let r2_to_elem = Transform::from_translate(120.0, 30.0).pre_scale(70.0, 75.0);
    let r2_grad_to_shape = Transform::identity();
    let clip_circle_to_elem = Transform::from_translate(155.0, 70.0).pre_scale(28.0, 28.0);
    let clip_to_r2_shape = r2_to_elem.invert().unwrap().pre_concat(clip_circle_to_elem);
    let item2_ts = vb_ts.pre_concat(r2_to_elem);

    let scene = InlineSvgScene {
        viewport_size: [300.0, 200.0],
        root_transform: vb_ts,
        background: None,
        shapes: vec![unit_rect.clone(), unit_circle],
        gradient_stops: stops,
        items: vec![
            InlineSvgDrawItem {
                shape_index: 0,
                transform: item1_ts,
                fill: InlineSvgFill::LinearGradient {
                    p0: [20.0, 30.0],
                    p1: [120.0, 90.0],
                    gradient_to_local: r1_grad_to_shape,
                    g_local: g1_local,
                    g_off: g1_off,
                    stops_start: 0,
                    stops_len: 4,
                    spread_method: SpreadMode::Reflect,
                    opacity: 1.0,
                },
                fill_rule: FillRule::Winding,
                opacity: 1.0,
                viewport_bbox: transform_rect_bbox(unit_rect.bounds, item1_ts).unwrap(),
                clip: None,
            },
            InlineSvgDrawItem {
                shape_index: 0,
                transform: item2_ts,
                fill: InlineSvgFill::RadialGradient {
                    fx: 0.35,
                    fy: 0.35,
                    fr: 0.0,
                    cx: 0.5,
                    cy: 0.5,
                    r: 0.5,
                    gradient_to_local: r2_grad_to_shape,
                    stops_start: 4,
                    stops_len: 2,
                    spread_method: SpreadMode::Pad,
                    opacity: 1.0,
                },
                fill_rule: FillRule::Winding,
                opacity: 1.0,
                viewport_bbox: transform_rect_bbox(unit_rect.bounds, item2_ts).unwrap(),
                clip: Some(InlineSvgClip::Path {
                    shape_index: 1,
                    clip_to_local: clip_to_r2_shape,
                    fill_rule: FillRule::Winding,
                }),
            },
        ],
        content_bbox: None,
    };

    let fast_img =
        render_inline_svg_scene_cpu(&scene, IntSize::from_wh(300, 200).unwrap(), None).unwrap();
    let mut left_max_diff = 0u8;
    let mut right_total_diff = 0u64;
    let mut right_large_diff = 0usize;
    let mut right_ink = 0usize;
    for y in 0..200usize {
        for x in 0..300usize {
            let off = (y * 300 + x) * 4;
            let a = &fast_img.bytes[off..off + 4];
            let b = &ref_pm.data()[off..off + 4];
            let d = a
                .iter()
                .zip(b.iter())
                .map(|(&p, &q)| p.abs_diff(q))
                .max()
                .unwrap_or(0);
            if x < 160 {
                left_max_diff = left_max_diff.max(d);
            } else {
                if b[3] > 0 {
                    right_ink += 1;
                }
                right_total_diff += u64::from(d);
                if d > 2 {
                    right_large_diff += 1;
                }
            }
        }
    }
    assert!(
        left_max_diff <= 2,
        "multi-stop userSpaceOnUse reflect gradient + viewBox differed from resvg by {left_max_diff}"
    );
    let right_mean = right_total_diff as f64 / (140.0 * 200.0);
    assert!(right_ink > 3000, "expected radial clipped circle ink");
    assert!(
        right_mean < 0.25 && (right_large_diff as f64 / right_ink as f64) < 0.06,
        "clipped radial gradient differed from resvg: mean={right_mean:.4}, large={right_large_diff}/{right_ink}"
    );
}

#[test]
fn test_image_cache_update_inline_svg_scene_in_place_and_fallback() {
    use net_traits::svg_scene::{
        InlineSvgDrawItem, InlineSvgFill, InlineSvgScene, InlineSvgShape, hash_shape_bytes,
    };
    use resvg::tiny_skia::{FillRule, PathBuilder, Rect, Transform};
    use webrender_api::units::DeviceIntSize;

    let (cache, key_receiver) = create_test_image_cache();
    let origin = mock_origin();
    let svg_id = Uuid::new_v4();
    let url = ServoUrl::parse(&format!("about:servo-inline-svg/{svg_id}/1")).unwrap();
    let initial_xml = br#"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" fill="red"/></svg>"#.to_vec();

    // Before first rasterization establishes the persistent WebRenderImageKey,
    // `update_inline_svg_scene_in_place` must return `false`.
    let rect_shape = Arc::new(InlineSvgShape {
        id: hash_shape_bytes(b'R', b"green_box"),
        path: PathBuilder::from_rect(Rect::from_xywh(0.0, 0.0, 1.0, 1.0).unwrap()),
        bounds: Rect::from_xywh(0.0, 0.0, 1.0, 1.0).unwrap(),
    });
    let green_scene = InlineSvgScene {
        viewport_size: [64.0, 64.0],
        root_transform: Transform::identity(),
        background: None,
        shapes: vec![rect_shape],
        gradient_stops: Vec::new(),
        items: vec![InlineSvgDrawItem {
            shape_index: 0,
            transform: Transform::from_scale(64.0, 64.0),
            fill: InlineSvgFill::Solid([0.0, 1.0, 0.0, 1.0]),
            fill_rule: FillRule::Winding,
            opacity: 1.0,
            viewport_bbox: Rect::from_xywh(0.0, 0.0, 64.0, 64.0).unwrap(),
            clip: None,
        }],
        content_bbox: Some(Rect::from_xywh(0.0, 0.0, 64.0, 64.0).unwrap()),
    };
    assert!(!cache.update_inline_svg_scene_in_place(svg_id, green_scene.clone()));

    assert!(cache.insert_inline_svg(url.clone(), origin.clone(), svg_id, initial_xml));
    let vec_img = match cache.get_cached_image_status(url, &origin, None) {
        ImageCacheResult::Available(ImageOrMetadataAvailable::ImageAvailable {
            image: net_traits::image_cache::Image::Vector(v),
            ..
        }) => v,
        _ => panic!("expected available VectorImage"),
    };

    // Rasterize Frame 1 at 64x64 to establish the persistent key.
    let size1 = DeviceIntSize::new(64, 64);
    let _ = cache.rasterize_vector_image(vec_img.id, size1, Some(svg_id));
    let mut established = false;
    for _ in 0..100 {
        handle_pending_key_requests(&cache, &key_receiver);
        if matches!(
            cache.rasterize_vector_image(vec_img.id, size1, Some(svg_id)),
            RasterizationResult::Image(_)
        ) {
            established = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(established, "initial inline SVG rasterization did not complete");

    // Once established, `update_inline_svg_scene_in_place` accepts the scene and updates in place.
    assert!(cache.update_inline_svg_scene_in_place(svg_id, green_scene));

    // Wait briefly for the async scene update to finish, then trigger a DPR=2 resize
    // (128x128) and confirm it renders the updated green scene rather than reverting to Frame 1 red.
    std::thread::sleep(Duration::from_millis(80));
    let size2 = DeviceIntSize::new(128, 128);
    let _ = cache.rasterize_vector_image(vec_img.id, size2, Some(svg_id));
    let mut resized_img = None;
    for _ in 0..100 {
        handle_pending_key_requests(&cache, &key_receiver);
        if let RasterizationResult::Image(img) =
            cache.rasterize_vector_image(vec_img.id, size2, Some(svg_id))
        {
            resized_img = Some(img);
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let resized_img = resized_img.expect("DPR=2 resize rasterization did not complete");
    let center = (64 * 128 + 64) * 4;
    assert_eq!(
        &resized_img.bytes[center..center + 4],
        &[0, 255, 0, 255],
        "resize after scene update must preserve latest green InlineSvgScene"
    );

    // Seamless XML fallback (e.g. when stroke/text/filter is added dynamically).
    let stroked_xml = br#"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect x="4" y="4" width="56" height="56" fill="blue" stroke="yellow" stroke-width="4"/></svg>"#.to_vec();
    assert!(cache.update_inline_svg_in_place(svg_id, stroked_xml));
}

