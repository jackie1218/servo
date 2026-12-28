/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde_json::{Value, json};

use crate::dom::bindings::codegen::Bindings::MediaKeySystemAccessBinding::MediaKeySessionType;
use crate::dom::bindings::error::Error;

pub(crate) mod mediaencryptedevent;
pub(crate) mod mediakeymessageevent;
pub(crate) mod mediakeys;
pub(crate) mod mediakeysession;
pub(crate) mod mediakeystatusmap;
pub(crate) mod mediakeysystemaccess;

/// W3C EME ClearKey key system identifier.
/// <https://w3c.github.io/encrypted-media/#clear-key>
pub(crate) const CLEARKEY_KEY_SYSTEM: &str = "org.w3.clearkey";

/// Supported initialization data types for W3C ClearKey.
pub(crate) const SUPPORTED_INIT_DATA_TYPES: &[&str] = &["keyids", "cenc", "webm"];

/// Parse initialization data for W3C ClearKey (`"keyids"`, `"cenc"`, or `"webm"`),
/// returning the list of raw Key ID byte vectors.
pub(crate) fn parse_clearkey_init_data(
    init_data_type: &str,
    init_data: &[u8],
) -> Result<Vec<Vec<u8>>, Error> {
    if init_data.is_empty() {
        return Err(Error::Type(c"initData must not be empty".to_owned()));
    }

    match init_data_type {
        "keyids" => parse_keyids_init_data(init_data),
        "cenc" => parse_cenc_pssh_init_data(init_data),
        "webm" => Ok(vec![init_data.to_vec()]),
        _ => Err(Error::NotSupported(Some(format!(
            "Unsupported initDataType '{init_data_type}'"
        )))),
    }
}

/// Parse W3C `"keyids"` Initialization Data Format: `{"kids": ["<base64url>", ...]}`.
/// <https://w3c.github.io/encrypted-media/format-registry/initdata/keyids.html>
fn parse_keyids_init_data(init_data: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
    let text = std::str::from_utf8(init_data)
        .map_err(|_| Error::Type(c"keyids initData must be valid UTF-8".to_owned()))?;
    let parsed: Value = serde_json::from_str(text)
        .map_err(|_| Error::Type(c"keyids initData must be valid JSON".to_owned()))?;
    let kids_array = parsed
        .as_object()
        .and_then(|obj| obj.get("kids"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            Error::Type(c"keyids initData must be an object with a 'kids' array".to_owned())
        })?;
    if kids_array.is_empty() {
        return Err(Error::Type(
            c"keyids initData 'kids' array must not be empty".to_owned(),
        ));
    }

    let mut kids = Vec::with_capacity(kids_array.len());
    for item in kids_array {
        let encoded = item
            .as_str()
            .ok_or_else(|| Error::Type(c"Each entry in 'kids' must be a string".to_owned()))?;
        let decoded = URL_SAFE_NO_PAD
            .decode(encoded)
            .map_err(|_| Error::Type(c"Invalid base64url key ID in 'kids'".to_owned()))?;
        if decoded.is_empty() {
            return Err(Error::Type(c"Key ID must not be empty".to_owned()));
        }
        if !kids.contains(&decoded) {
            kids.push(decoded);
        }
    }
    Ok(kids)
}

/// Parse W3C `"cenc"` Initialization Data Format (concatenated ISOBMFF `pssh` boxes) and extract
/// 16-byte KIDs from `pssh` version 1 boxes.
/// <https://w3c.github.io/encrypted-media/format-registry/initdata/cenc.html>
fn parse_cenc_pssh_init_data(init_data: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
    let mut offset = 0usize;
    let mut box_count = 0usize;
    let mut kids: Vec<Vec<u8>> = Vec::new();

    while offset < init_data.len() {
        if init_data.len() - offset < 8 {
            return Err(Error::Type(
                c"Truncated ISOBMFF box header in cenc initData".to_owned(),
            ));
        }
        let raw_size = u32::from_be_bytes([
            init_data[offset],
            init_data[offset + 1],
            init_data[offset + 2],
            init_data[offset + 3],
        ]);
        let box_type = &init_data[offset + 4..offset + 8];
        if box_type != b"pssh" {
            return Err(Error::Type(
                c"cenc initData must contain only 'pssh' boxes".to_owned(),
            ));
        }

        let (header_len, box_size) = if raw_size == 1 {
            if init_data.len() - offset < 16 {
                return Err(Error::Type(
                    c"Truncated 64-bit box size in cenc pssh box".to_owned(),
                ));
            }
            let large_size = u64::from_be_bytes([
                init_data[offset + 8],
                init_data[offset + 9],
                init_data[offset + 10],
                init_data[offset + 11],
                init_data[offset + 12],
                init_data[offset + 13],
                init_data[offset + 14],
                init_data[offset + 15],
            ]);
            let large_size = usize::try_from(large_size)
                .map_err(|_| Error::Type(c"Oversized pssh box in cenc initData".to_owned()))?;
            (16usize, large_size)
        } else if raw_size == 0 {
            (8usize, init_data.len() - offset)
        } else {
            (8usize, raw_size as usize)
        };

        // Minimum pssh box: header + version(1) + flags(3) + system_id(16) + data_size(4).
        if box_size < header_len + 24 || box_size > init_data.len() - offset {
            return Err(Error::Type(
                c"Invalid pssh box length in cenc initData".to_owned(),
            ));
        }

        let box_end = offset + box_size;
        let fullbox = offset + header_len;
        let version = init_data[fullbox];
        let flags = &init_data[fullbox + 1..fullbox + 4];
        if flags != [0, 0, 0] || version > 1 {
            return Err(Error::Type(
                c"Unsupported pssh version or non-zero flags in cenc initData".to_owned(),
            ));
        }

        // Skip version(1) + flags(3) + system_id(16) = 20 bytes.
        let mut cursor = fullbox + 20;
        if version == 1 {
            if box_end - cursor < 4 {
                return Err(Error::Type(
                    c"Truncated KID count in cenc pssh v1 box".to_owned(),
                ));
            }
            let kid_count = u32::from_be_bytes([
                init_data[cursor],
                init_data[cursor + 1],
                init_data[cursor + 2],
                init_data[cursor + 3],
            ]) as usize;
            cursor += 4;
            let kids_bytes = kid_count
                .checked_mul(16)
                .ok_or_else(|| Error::Type(c"KID count overflow in cenc pssh v1 box".to_owned()))?;
            if box_end - cursor < kids_bytes + 4 {
                return Err(Error::Type(
                    c"Truncated KID list in cenc pssh v1 box".to_owned(),
                ));
            }
            for i in 0..kid_count {
                let start = cursor + i * 16;
                let kid = init_data[start..start + 16].to_vec();
                if !kids.contains(&kid) {
                    kids.push(kid);
                }
            }
            cursor += kids_bytes;
        }

        // Validate data_size matches remaining bytes in the box.
        if box_end - cursor < 4 {
            return Err(Error::Type(
                c"Truncated data_size in cenc pssh box".to_owned(),
            ));
        }
        let data_size = u32::from_be_bytes([
            init_data[cursor],
            init_data[cursor + 1],
            init_data[cursor + 2],
            init_data[cursor + 3],
        ]) as usize;
        cursor += 4;
        if cursor + data_size != box_end {
            return Err(Error::Type(
                c"Mismatched data_size in cenc pssh box".to_owned(),
            ));
        }

        box_count += 1;
        offset = box_end;
    }

    if box_count == 0 || kids.is_empty() {
        return Err(Error::Type(
            c"cenc initData did not contain any ClearKey KIDs".to_owned(),
        ));
    }

    Ok(kids)
}

/// Build W3C ClearKey JSON License Request payload:
/// `{"kids":["<base64url>",...],"type":"temporary"}`.
/// <https://w3c.github.io/encrypted-media/#clear-key-request-format>
pub(crate) fn build_clearkey_license_request(
    kids: &[Vec<u8>],
    session_type: MediaKeySessionType,
) -> Vec<u8> {
    let encoded_kids: Vec<String> = kids.iter().map(|kid| URL_SAFE_NO_PAD.encode(kid)).collect();
    let session_type_str = match session_type {
        MediaKeySessionType::Temporary => "temporary",
        MediaKeySessionType::Persistent_license => "persistent-license",
    };
    json!({
        "kids": encoded_kids,
        "type": session_type_str,
    })
    .to_string()
    .into_bytes()
}

/// Parse W3C ClearKey JWK Set License Response:
/// `{"keys":[{"kty":"oct","kid":"<base64url>","k":"<base64url>"}]}`.
/// <https://w3c.github.io/encrypted-media/#clear-key-license-format>
pub(crate) fn parse_clearkey_license_response(
    response: &[u8],
    expected_session_type: MediaKeySessionType,
) -> Result<Vec<(Vec<u8>, Vec<u8>)>, Error> {
    let text = std::str::from_utf8(response)
        .map_err(|_| Error::Type(c"ClearKey license response must be valid UTF-8".to_owned()))?;
    let parsed: Value = serde_json::from_str(text)
        .map_err(|_| Error::Type(c"ClearKey license response must be valid JSON".to_owned()))?;
    let obj = parsed.as_object().ok_or_else(|| {
        Error::Type(c"ClearKey license response must be a JSON object".to_owned())
    })?;

    if let Some(resp_type) = obj.get("type") {
        let resp_type = resp_type
            .as_str()
            .ok_or_else(|| Error::Type(c"License 'type' member must be a string".to_owned()))?;
        let expected = match expected_session_type {
            MediaKeySessionType::Temporary => "temporary",
            MediaKeySessionType::Persistent_license => "persistent-license",
        };
        if resp_type != expected {
            return Err(Error::Type(
                c"License 'type' does not match session type".to_owned(),
            ));
        }
    }

    let keys_array = obj.get("keys").and_then(Value::as_array).ok_or_else(|| {
        Error::Type(c"ClearKey license response must include a 'keys' array".to_owned())
    })?;

    let mut pairs = Vec::with_capacity(keys_array.len());
    for entry in keys_array {
        let key_obj = entry
            .as_object()
            .ok_or_else(|| Error::Type(c"Each JWK entry must be a JSON object".to_owned()))?;
        let kty = key_obj
            .get("kty")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Type(c"JWK entry missing 'kty'".to_owned()))?;
        if kty != "oct" {
            return Err(Error::Type(c"ClearKey JWK 'kty' must be 'oct'".to_owned()));
        }
        let kid_b64 = key_obj
            .get("kid")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Type(c"JWK entry missing 'kid'".to_owned()))?;
        let k_b64 = key_obj
            .get("k")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Type(c"JWK entry missing 'k'".to_owned()))?;

        let kid = URL_SAFE_NO_PAD
            .decode(kid_b64)
            .map_err(|_| Error::Type(c"Invalid base64url 'kid' in ClearKey JWK".to_owned()))?;
        let key = URL_SAFE_NO_PAD
            .decode(k_b64)
            .map_err(|_| Error::Type(c"Invalid base64url 'k' in ClearKey JWK".to_owned()))?;
        if kid.is_empty() || key.is_empty() {
            return Err(Error::Type(
                c"ClearKey JWK 'kid' and 'k' must not be empty".to_owned(),
            ));
        }
        pairs.push((kid, key));
    }

    Ok(pairs)
}
