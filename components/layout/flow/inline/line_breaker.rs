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

/// UAX#14-exact fast path for plain ASCII prose under default `word-break: normal` and
/// non-`anywhere` `line-break` rules. Returns `None` if any byte requires full ICU4X state
/// machine handling.
fn try_collect_simple_ascii_linebreaks(bytes: &[u8]) -> Option<Vec<Utf8CodeUnits>> {
    if bytes.is_empty() {
        return Some(Vec::new());
    }

    const CLASS_ALNUM: u8 = 0;
    const CLASS_SPACE: u8 = 1;
    const CLASS_IS: u8 = 2;
    const CLASS_EX: u8 = 3;

    let mut linebreaks = Vec::with_capacity(bytes.len() / 6 + 2);
    let mut prev_class = 0u8;

    for (i, &byte) in bytes.iter().enumerate() {
        let class = match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' => CLASS_ALNUM,
            b' ' => CLASS_SPACE,
            b',' | b'.' | b':' | b';' => CLASS_IS,
            b'!' | b'?' => CLASS_EX,
            _ => return None,
        };

        if i > 0 {
            if prev_class == CLASS_SPACE && class == CLASS_ALNUM {
                // LB18: Break after spaces (SP ÷ AL|NU; SP × SP by LB7, SP × IS|EX by LB13).
                linebreaks.push(Utf8CodeUnits(i as u32));
            } else if (prev_class == CLASS_IS && byte.is_ascii_digit()) ||
                (prev_class == CLASS_EX && class == CLASS_ALNUM)
            {
                // Defer Unicode 15.1 LB25 (IS -> NU) and EX -> ALNUM to ICU4X.
                return None;
            }
        }

        prev_class = class;
    }

    linebreaks.push(Utf8CodeUnits(bytes.len() as u32));
    Some(linebreaks)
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
            ) &&
            let Some(fast_linebreaks) = try_collect_simple_ascii_linebreaks(string.as_bytes())
        {
            fast_linebreaks
        } else {
            let is_ja_or_zh = options
                .content_locale
                .is_some_and(|locale| matches!(locale.language, JA_LANGUAGE | ZH_LANGUAGE));

            let line_segmenter = if !is_ja_or_zh && normal_word_option {
                match options.strictness {
                    None | Some(LineBreakStrictness::Strict) => *DEFAULT_LINE_SEGMENTER,
                    Some(LineBreakStrictness::Normal) => *NORMAL_LINE_SEGMENTER,
                    _ => LineSegmenter::new_auto(options),
                }
            } else {
                LineSegmenter::new_auto(options)
            };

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
}
