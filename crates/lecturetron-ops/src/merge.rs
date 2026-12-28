//! Reassembles chunk transcripts on the source timeline and removes context duplicates.

use lecturetron_audio::PlannedChunk;
use lecturetron_domain::{Segment, Word};
use std::collections::BTreeMap;
use unicode_normalization::UnicodeNormalization;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct MergeReport {
    pub chunks: usize,
    pub segments_in: usize,
    pub segments_out: usize,
    pub words_in: usize,
    pub words_out: usize,
    pub dropped_padding: usize,
    pub dropped_duplicates: usize,
    pub dropped_empty: usize,
}

pub(super) fn merge_chunk_results(
    results: &BTreeMap<u32, Vec<Segment>>,
    plan: &[PlannedChunk],
    overlap_budget: usize,
) -> (Vec<Segment>, MergeReport) {
    let mut report = MergeReport::default();
    let mut merged = Vec::new();
    let mut previous_chunk: Option<PlannedChunk> = None;

    for chunk in plan {
        let segments = results.get(&chunk.ordinal).cloned().unwrap_or_default();
        report.chunks += 1;
        report.segments_in += segments.len();
        report.words_in += segments
            .iter()
            .map(|segment| words_of(segment).len())
            .sum::<usize>();

        let mut kept = Vec::new();
        for segment in segments {
            match clip_to_core(segment, chunk, 0.35) {
                Some(clipped) if !clipped.text.trim().is_empty() => kept.push(clipped),
                Some(_) => report.dropped_empty += 1,
                None => report.dropped_padding += 1,
            }
        }
        kept.sort_by(|left, right| {
            midpoint(left)
                .total_cmp(&midpoint(right))
                .then_with(|| left.start_seconds.total_cmp(&right.start_seconds))
        });
        if kept.is_empty() {
            continue;
        }

        if let Some(previous) = previous_chunk {
            let seam_gap = chunk.core_start_seconds - previous.core_end_seconds;
            let overlap_before = chunk.core_start_seconds - chunk.audio_start_seconds;
            if seam_gap >= 0.0 && seam_gap <= overlap_before + 0.5 {
                let dropped = dedupe_seam(&mut merged, &mut kept, overlap_budget, 0.35);
                report.dropped_duplicates += dropped;
                blend_seam(&mut merged, &mut kept);
            }
        }
        merged.extend(kept);
        previous_chunk = Some(*chunk);
    }

    merged.sort_by(|left, right| {
        left.start_seconds
            .total_cmp(&right.start_seconds)
            .then_with(|| left.end_seconds.total_cmp(&right.end_seconds))
    });
    report.segments_out = merged.len();
    report.words_out = merged.iter().map(|segment| words_of(segment).len()).sum();
    (merged, report)
}

fn midpoint(segment: &Segment) -> f64 {
    (segment.start_seconds + segment.end_seconds) / 2.0
}

fn words_of(segment: &Segment) -> Vec<Word> {
    if !segment.words.is_empty() {
        return segment.words.clone();
    }
    let tokens: Vec<_> = segment.text.split_whitespace().collect();
    if tokens.is_empty() || segment.end_seconds <= segment.start_seconds {
        return Vec::new();
    }
    if tokens.len() == 1 {
        return vec![Word {
            text: tokens[0].to_owned(),
            start_seconds: segment.start_seconds,
            end_seconds: segment.end_seconds,
            confidence: None,
        }];
    }
    let weights: Vec<_> = tokens
        .iter()
        .map(|token| token.chars().count().max(1))
        .collect();
    let total = weights.iter().sum::<usize>() as f64;
    let span = segment.end_seconds - segment.start_seconds;
    let mut cursor = segment.start_seconds;
    tokens
        .iter()
        .zip(weights)
        .enumerate()
        .map(|(index, (token, weight))| {
            let end = if index + 1 == tokens.len() {
                segment.end_seconds
            } else {
                cursor + span * weight as f64 / total
            };
            let word = Word {
                text: (*token).to_owned(),
                start_seconds: cursor,
                end_seconds: end,
                confidence: None,
            };
            cursor = end;
            word
        })
        .collect()
}

fn clip_to_core(segment: Segment, chunk: &PlannedChunk, tolerance: f64) -> Option<Segment> {
    let start = (chunk.core_start_seconds - tolerance).max(0.0);
    let end = chunk.core_end_seconds + tolerance;
    if start >= segment.end_seconds || end <= segment.start_seconds {
        return None;
    }
    let had_word_timings = !segment.words.is_empty();
    let clipped_start = segment.start_seconds.max(start);
    let clipped_end = segment.end_seconds.min(end);
    if !had_word_timings {
        let mut clipped = segment;
        clipped.start_seconds = clipped_start;
        clipped.end_seconds = clipped_end;
        return Some(clipped);
    }
    let words: Vec<_> = segment
        .words
        .iter()
        .filter(|word| word.end_seconds > start && word.start_seconds < end)
        .cloned()
        .collect();
    if words.is_empty() {
        return None;
    }
    let mut clipped = segment;
    clipped.text = join_words(words.iter().map(|word| word.text.as_str()));
    clipped.start_seconds = clipped_start;
    clipped.end_seconds = clipped_end;
    clipped.words = words;
    Some(clipped)
}

fn join_words<'a>(words: impl IntoIterator<Item = &'a str>) -> String {
    let mut output = String::new();
    for token in words
        .into_iter()
        .map(str::trim)
        .filter(|token| !token.is_empty())
    {
        let no_space_before = token
            .chars()
            .next()
            .is_some_and(|character| "،؛؟!.,:;)]}»…%".contains(character));
        let no_space_after = output
            .chars()
            .last()
            .is_some_and(|character| "([{«".contains(character));
        if !output.is_empty() && !no_space_before && !no_space_after {
            output.push(' ');
        }
        output.push_str(token);
    }
    output
}

fn compare_key(text: &str) -> String {
    text.nfkc()
        .flat_map(char::to_lowercase)
        .filter_map(|character| {
            let mapped = match character {
                'ي' | 'ى' | 'ئ' => 'ی',
                'ك' => 'ک',
                'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
                'ة' | 'ۀ' => 'ه',
                'ؤ' => 'و',
                '۱' | '١' => '1',
                '۲' | '٢' => '2',
                '۳' | '٣' => '3',
                '۴' | '٤' => '4',
                '۵' | '٥' => '5',
                '۶' | '٦' => '6',
                '۷' | '٧' => '7',
                '۸' | '٨' => '8',
                '۹' | '٩' => '9',
                '٠' => '0',
                other => other,
            };
            if mapped == '\u{200c}'
                || mapped == '\u{0640}'
                || ('\u{064b}'..='\u{0655}').contains(&mapped)
                || mapped == '\u{0670}'
            {
                None
            } else if mapped.is_alphanumeric() {
                Some(mapped)
            } else {
                None
            }
        })
        .collect()
}

fn dedupe_seam(
    left: &mut [Segment],
    right: &mut Vec<Segment>,
    budget: usize,
    tolerance: f64,
) -> usize {
    if budget == 0 || left.is_empty() || right.is_empty() {
        return 0;
    }
    let Some(left_segment) = left
        .iter()
        .rev()
        .find(|segment| !segment.text.trim().is_empty())
    else {
        return 0;
    };
    let Some(right_segment) = right.iter().find(|segment| !segment.text.trim().is_empty()) else {
        return 0;
    };
    let left_words = words_of(left_segment);
    let right_words = words_of(right_segment);
    let left_keyed: Vec<_> = left_words
        .iter()
        .filter_map(|word| {
            let key = compare_key(&word.text);
            (!key.is_empty()).then_some((key, word))
        })
        .collect();
    let right_keyed: Vec<_> = right_words
        .iter()
        .enumerate()
        .filter_map(|(index, word)| {
            let key = compare_key(&word.text);
            (!key.is_empty()).then_some((index, key, word))
        })
        .collect();
    let left_keys: Vec<_> = left_keyed.iter().map(|(key, _)| key).collect();
    let right_keys: Vec<_> = right_keyed.iter().map(|(_, key, _)| key).collect();
    let limit = budget.min(left_keys.len()).min(right_keys.len());
    let mut best = (0usize, f64::INFINITY);
    for count in 1..=limit {
        let left_slice = &left_keys[left_keys.len() - count..];
        let right_slice = &right_keys[..count];
        if left_slice != right_slice {
            continue;
        }
        let drift = left_keyed[left_keyed.len() - count..]
            .iter()
            .zip(&right_keyed[..count])
            .map(|((_, left), (_, _, right))| (left.start_seconds - right.start_seconds).abs())
            .collect::<Vec<_>>();
        if drift.iter().any(|value| *value > tolerance * 5.0) {
            continue;
        }
        let average = drift.iter().sum::<f64>() / count as f64;
        if average < best.1 - 1e-6 || ((average - best.1).abs() <= 1e-6 && count > best.0) {
            best = (count, average);
        }
    }
    if best.0 == 0 {
        return 0;
    }

    let target = right_keyed[best.0 - 1].0 + 1;
    let mut remaining = target;
    let mut dropped = 0;
    while remaining > 0 && !right.is_empty() {
        let words = words_of(&right[0]);
        if words.is_empty() {
            right.remove(0);
            continue;
        }
        let count = remaining.min(words.len());
        dropped += count;
        remaining -= count;
        if count == words.len() {
            right.remove(0);
        } else {
            replace_with_words(&mut right[0], words[count..].to_vec());
            break;
        }
    }
    dropped
}

fn replace_with_words(segment: &mut Segment, words: Vec<Word>) {
    if words.is_empty() {
        segment.text.clear();
        segment.words.clear();
        return;
    }
    segment.text = join_words(words.iter().map(|word| word.text.as_str()));
    segment.start_seconds = words[0].start_seconds;
    segment.end_seconds = words
        .last()
        .map_or(segment.start_seconds, |word| word.end_seconds);
    if !segment.words.is_empty() {
        segment.words = words;
    }
}

fn blend_seam(left: &mut [Segment], right: &mut Vec<Segment>) {
    let (Some(last), Some(first)) = (left.last(), right.first()) else {
        return;
    };
    let punctuation_ends = last
        .text
        .trim()
        .chars()
        .last()
        .is_some_and(|character| "،,؛;:-–—".contains(character));
    if !punctuation_ends || last.words.is_empty() != first.words.is_empty() {
        return;
    }
    let first = right.remove(0);
    let last = left.last_mut().expect("left segment was checked");
    last.text = join_words([last.text.as_str(), first.text.as_str()]);
    last.end_seconds = last.end_seconds.max(first.end_seconds);
    last.words.extend(first.words);
}

#[cfg(test)]
mod tests {
    use super::*;
    use lecturetron_domain::SegmentId;

    fn segment(id: &str, start: f64, end: f64, text: &str) -> Segment {
        Segment {
            id: SegmentId::new(id).expect("segment ID is valid"),
            start_seconds: start,
            end_seconds: end,
            text: text.to_owned(),
            language_tag: Some("fa".to_owned()),
            speaker: None,
            confidence: None,
            words: Vec::new(),
        }
    }

    fn timed_segment(id: &str, start: f64, end: f64, words: &[&str]) -> Segment {
        let width = (end - start) / words.len() as f64;
        let timed_words = words
            .iter()
            .enumerate()
            .map(|(index, text)| Word {
                text: (*text).to_owned(),
                start_seconds: start + index as f64 * width,
                end_seconds: if index + 1 == words.len() {
                    end
                } else {
                    start + (index + 1) as f64 * width
                },
                confidence: None,
            })
            .collect();
        let mut result = segment(id, start, end, &words.join(" "));
        result.words = timed_words;
        result
    }

    fn chunk(ordinal: u32, core: (f64, f64), audio: (f64, f64)) -> PlannedChunk {
        PlannedChunk {
            ordinal,
            core_start_seconds: core.0,
            core_end_seconds: core.1,
            audio_start_seconds: audio.0,
            audio_end_seconds: audio.1,
        }
    }

    #[test]
    fn clips_padding_and_deduplicates_persian_context() {
        let plan = [
            chunk(0, (0.0, 30.0), (0.0, 32.0)),
            chunk(1, (30.0, 60.0), (28.0, 60.0)),
        ];
        let results = BTreeMap::from([
            (
                0,
                vec![
                    segment("left-early", 0.0, 28.0, "درس"),
                    timed_segment("left-shared", 29.8, 30.2, &["می‌رود", "کتاب"]),
                ],
            ),
            (
                1,
                vec![
                    timed_segment("right-shared", 29.8, 30.2, &["میرود", "کتاب"]),
                    segment("right-later", 31.0, 32.0, "ادامه"),
                ],
            ),
        ]);

        let (merged, report) = merge_chunk_results(&results, &plan, 8);

        assert_eq!(merged.len(), 3);
        assert_eq!(merged[1].text, "می‌رود کتاب");
        assert_eq!(merged[2].text, "ادامه");
        assert_eq!(report.dropped_padding, 0);
        assert!(report.dropped_duplicates > 0);
    }

    #[test]
    fn leaves_repeated_text_when_timestamps_do_not_align() {
        let plan = [
            chunk(0, (0.0, 30.0), (0.0, 32.0)),
            chunk(1, (30.0, 60.0), (28.0, 60.0)),
        ];
        let results = BTreeMap::from([
            (0, vec![segment("left", 0.0, 32.0, "alpha shared")]),
            (1, vec![segment("right", 28.0, 60.0, "shared later")]),
        ]);
        let (merged, report) = merge_chunk_results(&results, &plan, 8);
        assert_eq!(merged.len(), 2);
        assert_eq!(report.dropped_duplicates, 0);
    }

    #[test]
    fn shared_python_chunk_merge_goldens_match_rust() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../testdata/chunk-merge-golden-v1.json"))
                .expect("shared merge fixture is valid JSON");
        assert_eq!(fixture["schema_version"].as_u64(), Some(1));

        for case in fixture["cases"].as_array().expect("fixture cases") {
            let name = case["name"].as_str().expect("case name");
            let plan: Vec<_> = case["chunks"]
                .as_array()
                .expect("planned chunks")
                .iter()
                .map(|value| {
                    let core = value["core"].as_array().expect("core span");
                    let audio = value["audio"].as_array().expect("audio span");
                    PlannedChunk {
                        ordinal: value["ordinal"].as_u64().expect("ordinal") as u32,
                        core_start_seconds: core[0].as_f64().expect("core start"),
                        core_end_seconds: core[1].as_f64().expect("core end"),
                        audio_start_seconds: audio[0].as_f64().expect("audio start"),
                        audio_end_seconds: audio[1].as_f64().expect("audio end"),
                    }
                })
                .collect();
            let mut results = BTreeMap::new();
            for (ordinal, segments) in case["results"].as_object().expect("chunk outputs") {
                let segments = segments
                    .as_array()
                    .expect("segment list")
                    .iter()
                    .map(|value| {
                        let words = value["words"]
                            .as_array()
                            .expect("word list")
                            .iter()
                            .map(|word| Word {
                                text: word["text"].as_str().expect("word text").to_owned(),
                                start_seconds: word["start"].as_f64().expect("word start"),
                                end_seconds: word["end"].as_f64().expect("word end"),
                                confidence: None,
                            })
                            .collect();
                        Segment {
                            id: SegmentId::new(value["id"].as_str().expect("segment identifier"))
                                .expect("fixture segment ID is valid"),
                            start_seconds: value["start"].as_f64().expect("segment start"),
                            end_seconds: value["end"].as_f64().expect("segment end"),
                            text: value["text"].as_str().expect("segment text").to_owned(),
                            language_tag: None,
                            speaker: None,
                            confidence: None,
                            words,
                        }
                    })
                    .collect();
                results.insert(ordinal.parse::<u32>().expect("chunk ordinal key"), segments);
            }
            let overlap_budget = case["overlap_budget"].as_u64().expect("overlap budget") as usize;
            let (merged, report) = merge_chunk_results(&results, &plan, overlap_budget);
            let expected = case["expected"]["segments"]
                .as_array()
                .expect("expected merged segments");

            assert_eq!(merged.len(), expected.len(), "{name}");
            for (actual, expected) in merged.iter().zip(expected) {
                assert_eq!(
                    actual.text,
                    expected["text"].as_str().expect("expected text"),
                    "{name}"
                );
                assert!(
                    (actual.start_seconds - expected["start"].as_f64().expect("expected start"))
                        .abs()
                        < 1e-8,
                    "{name}: unexpected start {}",
                    actual.start_seconds
                );
                assert!(
                    (actual.end_seconds - expected["end"].as_f64().expect("expected end")).abs()
                        < 1e-8,
                    "{name}: unexpected end {}",
                    actual.end_seconds
                );
            }
            assert_eq!(
                report.dropped_duplicates,
                case["expected"]["dropped_duplicates"]
                    .as_u64()
                    .expect("duplicate count") as usize,
                "{name}"
            );
        }
    }
}
