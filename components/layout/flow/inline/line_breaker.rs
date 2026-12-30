/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::ops::Range;
use std::sync::LazyLock;

use icu_locale_core::subtags::{Language, language};
use icu_segmenter::options::{LineBreakOptions, LineBreakStrictness, LineBreakWordOption};
use icu_segmenter::{LineSegmenter, LineSegmenterBorrowed};
use servo_base::text::Utf8CodeUnits;

static DEFAULT_LINE_SEGMENTER: LazyLock<LineSegmenterBorrowed<'static>> =
    LazyLock::new(|| LineSegmenter::new_auto(LineBreakOptions::default()));

static NORMAL_LINE_SEGMENTER: LazyLock<LineSegmenterBorrowed<'static>> = LazyLock::new(|| {
    let mut options = LineBreakOptions::default();
    options.strictness = Some(LineBreakStrictness::Normal);
    LineSegmenter::new_auto(options)
});

const JA_LANGUAGE: Language = language!("ja");
const ZH_LANGUAGE: Language = language!("zh");

// Dense UAX#14 line-break classes for `\t`, `\n`, and all printable ASCII (`0x20..=0x7E`),
// verified against `icu_segmenter` 2.1.2's baked `SegmenterBreakLineV1` state table.
const CLASS_AL: u8 = 0;
const CLASS_NU: u8 = 1;
const CLASS_SP: u8 = 2;
const CLASS_OP: u8 = 7;
const STATE_OP_SP: u8 = 15;
const CLASS_INVALID: u8 = 0xFF;

#[rustfmt::skip]
const ASCII_CLASS: [u8; 128] = [
    // 0x00..=0x0F (0x09 = \t -> BA=11, 0x0A = \n -> LF=14)
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,   11,   14, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    // 0x10..=0x1F
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    // 0x20..=0x2F: ' ' ! " # $ % & ' ( ) * + , - . /
       2,    4,    5,    0,   13,   12,    0,    5,    7,    8,    0,   13,    3,    6,    3,   10,
    // 0x30..=0x3F: 0-9 : ; < = > ?
       1,    1,    1,    1,    1,    1,    1,    1,    1,    1,    3,    3,    0,    0,    0,    4,
    // 0x40..=0x4F: @ A-O
       0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,
    // 0x50..=0x5F: P-Z [ \ ] ^ _
       0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    7,   13,    8,    0,    0,
    // 0x60..=0x6F: ` a-o
       0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,
    // 0x70..=0x7F: p-z { | } ~ DEL
       0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    7,   11,    9,    0, 0xFF,
];

/// Bit `right_class` of `BREAK_MASK[prev_state]` is 1 iff UAX#14 (`icu_segmenter` 2.1.2)
/// allows a break between `prev_state` and `right_class`.
/// `STATE_OP_SP` (15) tracks `OP SP+` (LB14: never break after opening bracket + spaces).
const BREAK_MASK: [u16; 16] = [
    0x0000, //  0: AL
    0x0000, //  1: NU
    0x38E3, //  2: SP
    0x3080, //  3: IS
    0x3083, //  4: EX
    0x0000, //  5: QU
    0x3081, //  6: HY
    0x0000, //  7: OP
    0x0080, //  8: CP
    0x0083, //  9: CL
    0x3081, // 10: SY
    0x3083, // 11: BA
    0x3000, // 12: PO
    0x3000, // 13: PR
    0x7FFF, // 14: LF
    0x0000, // 15: OP_SP
];

fn resolve_line_segmenter(options: LineBreakOptions<'_>) -> LineSegmenterBorrowed<'static> {
    let normal_word_option = matches!(
        options.word_option,
        None | Some(LineBreakWordOption::Normal)
    );
    let is_ja_or_zh = options
        .content_locale
        .is_some_and(|locale| matches!(locale.language, JA_LANGUAGE | ZH_LANGUAGE));

    if !is_ja_or_zh && normal_word_option {
        match options.strictness {
            None | Some(LineBreakStrictness::Strict) => *DEFAULT_LINE_SEGMENTER,
            Some(LineBreakStrictness::Normal) => *NORMAL_LINE_SEGMENTER,
            _ => LineSegmenter::new_auto(options),
        }
    } else {
        LineSegmenter::new_auto(options)
    }
}

/// UAX#14-exact fast path for printable ASCII (`0x20..=0x7E`, `\t`, `\n`) under
/// `word-break: normal` and `line-break: strict | normal | loose`.
///
/// If a non-ASCII or control byte is encountered mid-string, only the minimal window
/// bounded by clean `(AL|NU) SP (AL|NU)` synchronization points (which reset all UAX#14
/// multi-character states in `icu_segmenter` 2.1.2) is delegated to ICU4X, and ASCII
/// scanning resumes immediately afterward.
fn collect_ascii_or_hybrid_linebreaks(
    string: &str,
    options: LineBreakOptions<'_>,
) -> Vec<Utf8CodeUnits> {
    let bytes = string.as_bytes();
    let len = bytes.len();
    if len == 0 {
        return Vec::new();
    }

    let mut linebreaks = Vec::with_capacity(len / 6 + 2);
    let mut segmenter: Option<LineSegmenterBorrowed<'static>> = None;
    let mut i = 0usize;

    while i < len {
        let mut last_sync = i;
        let mut last_sync_len = linebreaks.len();
        let b0 = bytes[i];
        let cls0 = if b0 < 128 {
            ASCII_CLASS[b0 as usize]
        } else {
            CLASS_INVALID
        };

        let (chunk_start, scan_from) = if cls0 != CLASS_INVALID {
            let mut prev = cls0;
            let mut prev_was_alnum_sp = false;
            let mut j = i + 1;
            let mut hit_invalid = false;

            while j < len {
                let bj = bytes[j];
                let cls = if bj < 128 {
                    ASCII_CLASS[bj as usize]
                } else {
                    CLASS_INVALID
                };
                if cls == CLASS_INVALID {
                    hit_invalid = true;
                    break;
                }
                if (BREAK_MASK[prev as usize] >> cls) & 1 != 0 {
                    linebreaks.push(Utf8CodeUnits(j as u32));
                }
                if prev_was_alnum_sp && (cls == CLASS_AL || cls == CLASS_NU) {
                    last_sync = j;
                    last_sync_len = linebreaks.len();
                }
                prev_was_alnum_sp = (prev == CLASS_AL || prev == CLASS_NU) && cls == CLASS_SP;
                prev = if cls == CLASS_SP && (prev == CLASS_OP || prev == STATE_OP_SP) {
                    STATE_OP_SP
                } else {
                    cls
                };
                j += 1;
            }

            if !hit_invalid {
                linebreaks.push(Utf8CodeUnits(len as u32));
                return linebreaks;
            }

            linebreaks.truncate(last_sync_len);
            (last_sync, j + 1)
        } else {
            (i, i + 1)
        };

        let mut chunk_end = len;
        let mut k = scan_from;
        while k + 2 < len {
            if bytes[k].is_ascii_alphanumeric() &&
                bytes[k + 1] == b' ' &&
                bytes[k + 2].is_ascii_alphanumeric()
            {
                chunk_end = k + 2;
                break;
            }
            k += 1;
        }

        let line_segmenter = *segmenter.get_or_insert_with(|| resolve_line_segmenter(options));
        let sub = &string[chunk_start..chunk_end];
        if sub.is_ascii() {
            linebreaks.extend(
                line_segmenter
                    .segment_latin1(sub.as_bytes())
                    .skip(1)
                    .map(|offset| Utf8CodeUnits((chunk_start + offset) as u32)),
            );
        } else {
            linebreaks.extend(
                line_segmenter
                    .segment_str(sub)
                    .skip(1)
                    .map(|offset| Utf8CodeUnits((chunk_start + offset) as u32)),
            );
        }
        i = chunk_end;
    }

    linebreaks
}

pub(crate) struct LineBreaker {
    linebreaks: Vec<Utf8CodeUnits>,
    current_linebreak_offset: usize,
    /// Whether or not the line breaker should include a break at this starting index.
    additional_break_at_start: Option<Utf8CodeUnits>,
}

impl LineBreaker {
    pub(crate) fn new(string: &str, options: LineBreakOptions<'_>) -> Self {
        let normal_word_option = matches!(
            options.word_option,
            None | Some(LineBreakWordOption::Normal)
        );

        let linebreaks = if normal_word_option &&
            matches!(
                options.strictness,
                None |
                    Some(
                        LineBreakStrictness::Strict |
                            LineBreakStrictness::Normal |
                            LineBreakStrictness::Loose
                    )
            )
        {
            collect_ascii_or_hybrid_linebreaks(string, options)
        } else {
            let line_segmenter = resolve_line_segmenter(options);

            // From https://docs.rs/icu_segmenter/1.5.0/icu_segmenter/struct.LineSegmenter.html
            // > For consistency with the grapheme, word, and sentence segmenters, there is always a
            // > breakpoint returned at index 0, but this breakpoint is not a meaningful line break
            // > opportunity.
            //
            // Skip this first line break opportunity, as it isn't interesting to us.
            let mut linebreaks = Vec::with_capacity(string.len() / 6 + 2);
            if string.is_ascii() {
                linebreaks.extend(
                    line_segmenter
                        .segment_latin1(string.as_bytes())
                        .skip(1)
                        .map(|offset| Utf8CodeUnits(offset as u32)),
                );
            } else {
                linebreaks.extend(
                    line_segmenter
                        .segment_str(string)
                        .skip(1)
                        .map(|offset| Utf8CodeUnits(offset as u32)),
                );
            }
            linebreaks
        };

        Self {
            linebreaks,
            current_linebreak_offset: 0,
            additional_break_at_start: None,
        }
    }

    pub(crate) fn advance_to_linebreaks_in_range(
        &mut self,
        text_range: Range<Utf8CodeUnits>,
    ) -> &[Utf8CodeUnits] {
        let linebreaks_in_range = self.linebreaks_in_range_after_current_offset(text_range);
        self.current_linebreak_offset = linebreaks_in_range.end;
        &self.linebreaks[linebreaks_in_range]
    }

    fn linebreaks_in_range_after_current_offset(
        &self,
        text_range: Range<Utf8CodeUnits>,
    ) -> Range<usize> {
        assert!(text_range.start <= text_range.end);

        let mut linebreaks_range = self.current_linebreak_offset..self.linebreaks.len();

        while self.linebreaks[linebreaks_range.start] < text_range.start &&
            linebreaks_range.len() > 1
        {
            linebreaks_range.start += 1;
        }

        let mut ending_linebreak_index = linebreaks_range.start;
        while self.linebreaks[ending_linebreak_index] < text_range.end &&
            ending_linebreak_index < self.linebreaks.len() - 1
        {
            ending_linebreak_index += 1;
        }
        linebreaks_range.end = ending_linebreak_index;
        linebreaks_range
    }

    pub(crate) fn set_additional_break_at_start(&mut self, index: Utf8CodeUnits) {
        debug_assert!(self.additional_break_at_start.is_none());
        self.additional_break_at_start = Some(index);
    }

    pub(crate) fn take_additional_break_at_start(&mut self) -> Option<Utf8CodeUnits> {
        self.additional_break_at_start.take()
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn linebreaks_in_range_after_current_offset(
        linebreaker: &LineBreaker,
        range: Range<u32>,
    ) -> Range<usize> {
        linebreaker.linebreaks_in_range_after_current_offset(
            Utf8CodeUnits(range.start)..Utf8CodeUnits(range.end),
        )
    }

    #[test]
    fn test_linebreaker_ranges() {
        let linebreaker = LineBreaker::new("abc def", LineBreakOptions::default());
        assert_eq!(linebreaker.linebreaks, [Utf8CodeUnits(4), Utf8CodeUnits(7)]);
        assert_eq!(
            linebreaks_in_range_after_current_offset(&linebreaker, 0..5),
            0..1
        );
        // The last linebreak should not be included for the text range we are interested in.
        assert_eq!(
            linebreaks_in_range_after_current_offset(&linebreaker, 0..7),
            0..1
        );

        let linebreaker = LineBreaker::new("abc d def", LineBreakOptions::default());
        assert_eq!(
            linebreaker.linebreaks,
            [Utf8CodeUnits(4), Utf8CodeUnits(6), Utf8CodeUnits(9)]
        );
        assert_eq!(
            linebreaks_in_range_after_current_offset(&linebreaker, 0..5),
            0..1
        );
        assert_eq!(
            linebreaks_in_range_after_current_offset(&linebreaker, 0..7),
            0..2
        );
        assert_eq!(
            linebreaks_in_range_after_current_offset(&linebreaker, 0..9),
            0..2
        );

        assert_eq!(
            linebreaks_in_range_after_current_offset(&linebreaker, 4..9),
            0..2
        );

        std::panic::catch_unwind(|| {
            let linebreaker = LineBreaker::new("abc def", LineBreakOptions::default());
            linebreaks_in_range_after_current_offset(&linebreaker, 5..2);
        })
        .expect_err("Reversed range should cause an assertion failure.");
    }

    fn advance_to_linebreaks_in_range(
        linebreaker: &mut LineBreaker,
        range: Range<u32>,
    ) -> &[Utf8CodeUnits] {
        linebreaker
            .advance_to_linebreaks_in_range(Utf8CodeUnits(range.start)..Utf8CodeUnits(range.end))
    }

    #[test]
    fn test_linebreaker_stateful_advance() {
        let mut linebreaker = LineBreaker::new("abc d def", LineBreakOptions::default());
        assert_eq!(
            linebreaker.linebreaks,
            [Utf8CodeUnits(4), Utf8CodeUnits(6), Utf8CodeUnits(9)]
        );
        assert!(
            advance_to_linebreaks_in_range(&mut linebreaker, 0..7) ==
                &[Utf8CodeUnits(4), Utf8CodeUnits(6)]
        );
        assert!(advance_to_linebreaks_in_range(&mut linebreaker, 8..9).is_empty());

        // We've already advanced, so a range from the beginning shouldn't affect things.
        assert!(advance_to_linebreaks_in_range(&mut linebreaker, 0..9).is_empty());

        linebreaker.current_linebreak_offset = 0;

        // Sending a value out of range shouldn't break things.
        assert!(
            advance_to_linebreaks_in_range(&mut linebreaker, 0..999) ==
                &[Utf8CodeUnits(4), Utf8CodeUnits(6)]
        );

        linebreaker.current_linebreak_offset = 0;

        std::panic::catch_unwind(|| {
            let mut linebreaker = LineBreaker::new("abc d def", LineBreakOptions::default());
            advance_to_linebreaks_in_range(&mut linebreaker, 2..0);
        })
        .expect_err("Reversed range should cause an assertion failure.");
    }

    #[test]
    fn test_ascii_and_hybrid_linebreaker_matches_icu() {
        let samples = [
            "",
            "a",
            "Hello, world! How's \"it\" going? (fine) [  abc def] {a|b}",
            "foo-bar -123 $10.50 100% a/b/c https://example.com/a-b_c?x=1&y=2",
            "abc\"  (def) (  (  ghi) )))!!!???",
            "line1\nline2\n\tindented\ttext",
            "Don\u{2019}t stop \u{2014} \u{201C}quoted\u{201D} words and ASCII prose after.",
            "Prefix \u{00AB} miaou \u{00BB} suffix a\u{0301}b c d",
            "Emoji \u{1F3F3}\u{FE0F}\u{200D}\u{1F308} mixed with (parentheses) and hyphens-here.",
        ];

        let options = LineBreakOptions::default();
        for sample in samples {
            let fast = LineBreaker::new(sample, options).linebreaks;
            let expected: Vec<Utf8CodeUnits> = DEFAULT_LINE_SEGMENTER
                .segment_str(sample)
                .skip(1)
                .map(|offset| Utf8CodeUnits(offset as u32))
                .collect();
            assert_eq!(fast, expected, "Mismatch for sample: {sample:?}");
        }
    }
}
