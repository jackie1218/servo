/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

#![deny(unsafe_code)]

mod font;
mod font_context;
pub mod font_feature_values;
mod font_store;
mod glyph;
#[expect(unsafe_code)]
pub mod platform; // Public because integration tests need this
mod shapers;
mod system_font_service;
mod system_font_service_proxy;

// These items are not meant to be part of the public API but are used for integration tests
pub use font::{
    BaselineSet, Font, FontFamilyDescriptor, FontGroup, FontMetrics, FontRef, FontSearchScope,
    LAST_RESORT_GLYPH_ADVANCE, PlatformFontMethods, ShapingFlags, ShapingOptions, TypographicMode,
};
pub use font_context::{
    CspViolationHandler, FinishedWebFontLoad, FontContext, FontContextWebFontMethods,
    NetworkTimingHandler, WebFontDocumentContext,
};
pub use font_store::FontTemplates;
pub use fonts_traits::*;
pub(crate) use glyph::*;
pub use glyph::{GlyphInfo, ShapedText, ShapedTextSlice, ShapedTextSlicer, TrailingWhiteSpace};
use icu_locale_core::subtags::Language;
use malloc_size_of_derive::MallocSizeOf;
pub use platform::font_list::fallback_font_families;
pub(crate) use shapers::*;
pub use system_font_service::SystemFontService;
pub use system_font_service_proxy::SystemFontServiceProxy;
use unicode_properties::{EmojiStatus, UnicodeEmoji, emoji};

/// Whether or not font fallback selection prefers the emoji or text representation
/// of a character. If `None` then either presentation is acceptable.
#[derive(Clone, Copy, Debug, Eq, Hash, MallocSizeOf, PartialEq)]
pub(crate) enum EmojiPresentationPreference {
    None,
    Text,
    Emoji,
}

#[derive(Clone, Debug)]
pub struct FallbackFontSelectionOptions {
    pub(crate) character: char,
    pub(crate) presentation_preference: EmojiPresentationPreference,
    pub(crate) language: Language,
}

impl Default for FallbackFontSelectionOptions {
    fn default() -> Self {
        Self {
            character: ' ',
            presentation_preference: EmojiPresentationPreference::None,
            language: Language::UNKNOWN,
        }
    }
}

impl FallbackFontSelectionOptions {
    #[inline]
    pub fn new(character: char, next_character: Option<char>, language: Language) -> Self {
        let presentation_preference = match next_character {
            Some(next_character) if emoji::is_emoji_presentation_selector(next_character) => {
                EmojiPresentationPreference::Emoji
            },
            Some(next_character) if emoji::is_text_presentation_selector(next_character) => {
                EmojiPresentationPreference::Text
            },
            // Fast O(1) path for Latin-1 (`U+0000..=U+00FF`). No Latin-1 codepoint has
            // `Emoji_Presentation=Yes`, and only `#`, `*`, `0`..=`9`, `©` (U+00A9), and
            // `®` (U+00AE) have `Emoji=Yes` (default text presentation).
            _ if character <= '\u{FF}' => match character {
                '#' | '*' | '0'..='9' | '\u{A9}' | '\u{AE}' => EmojiPresentationPreference::Text,
                _ => EmojiPresentationPreference::None,
            },
            // We don't want to select emoji presentation for any possible character that might be an emoji, because
            // that includes characters such as '0' that are also used outside of emoji clusters. Instead, only
            // select the emoji font for characters that explicitly have an emoji presentation (in the absence
            // of the emoji presentation selectors above).
            _ => match character.emoji_status() {
                EmojiStatus::EmojiPresentation |
                EmojiStatus::EmojiPresentationAndModifierBase |
                EmojiStatus::EmojiPresentationAndEmojiComponent |
                EmojiStatus::EmojiPresentationAndModifierAndEmojiComponent => {
                    EmojiPresentationPreference::Emoji
                },
                EmojiStatus::NonEmoji | EmojiStatus::NonEmojiButEmojiComponent => {
                    EmojiPresentationPreference::None
                },
                _ => EmojiPresentationPreference::Text,
            },
        };
        Self {
            character,
            presentation_preference,
            language,
        }
    }
}

pub(crate) fn float_to_fixed(before: usize, f: f64) -> i32 {
    ((1i32 << before) as f64 * f) as i32
}

pub(crate) fn fixed_to_float(before: usize, f: i32) -> f64 {
    f as f64 * 1.0f64 / ((1i32 << before) as f64)
}

#[cfg(test)]
mod tests {
    use icu_locale_core::subtags::Language;
    use unicode_properties::{EmojiStatus, UnicodeEmoji, emoji};

    use super::{EmojiPresentationPreference, FallbackFontSelectionOptions};

    fn reference_presentation_preference(
        character: char,
        next_character: Option<char>,
    ) -> EmojiPresentationPreference {
        match next_character {
            Some(next_character) if emoji::is_emoji_presentation_selector(next_character) => {
                EmojiPresentationPreference::Emoji
            },
            Some(next_character) if emoji::is_text_presentation_selector(next_character) => {
                EmojiPresentationPreference::Text
            },
            _ if matches!(
                character.emoji_status(),
                EmojiStatus::EmojiPresentation |
                    EmojiStatus::EmojiPresentationAndModifierBase |
                    EmojiStatus::EmojiPresentationAndEmojiComponent |
                    EmojiStatus::EmojiPresentationAndModifierAndEmojiComponent
            ) =>
            {
                EmojiPresentationPreference::Emoji
            },
            _ if character.is_emoji_char() => EmojiPresentationPreference::Text,
            _ => EmojiPresentationPreference::None,
        }
    }

    #[test]
    fn fallback_font_selection_options_matches_reference_for_latin1_and_emoji() {
        let next_candidates = [None, Some('a'), Some('\u{FE0E}'), Some('\u{FE0F}')];
        for byte in 0u8..=255 {
            let ch = char::from(byte);
            for next in next_candidates {
                let actual =
                    FallbackFontSelectionOptions::new(ch, next, Language::UNKNOWN);
                let expected = reference_presentation_preference(ch, next);
                assert_eq!(
                    actual.presentation_preference, expected,
                    "Mismatch for U+{:04X} next={next:?}",
                    ch as u32
                );
            }
        }

        // Also check non-Latin-1 BMP symbols, emoji components, and SMP emojis.
        let extra_chars = [
            '\u{200D}', '\u{203C}', '\u{2049}', '\u{20E3}', '\u{2122}', '\u{231A}', '\u{2600}',
            '\u{2764}', '\u{1F1E6}', '\u{1F3FB}', '\u{1F600}', '\u{1F9B0}',
        ];
        for ch in extra_chars {
            for next in next_candidates {
                let actual =
                    FallbackFontSelectionOptions::new(ch, next, Language::UNKNOWN);
                let expected = reference_presentation_preference(ch, next);
                assert_eq!(
                    actual.presentation_preference, expected,
                    "Mismatch for U+{:04X} next={next:?}",
                    ch as u32
                );
            }
        }
    }
}
