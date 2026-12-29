use super::*;

impl Workspace {
    pub(super) fn transcript_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(project_path) = self.selected.as_ref() else {
            return self
                .placeholder_page(
                    c,
                    "Transcript",
                    "Choose a project to review its transcript.",
                )
                .into_any_element();
        };
        let Some(transcript) = &self.transcript else {
            return self
                .placeholder_page(
                    c,
                    "Transcript",
                    "No transcript revision is available yet. Run transcription to create engine output.",
                )
                .into_any_element();
        };
        let project_path = project_path.clone();
        let revision_id = transcript.revision.id.as_str().to_owned();
        let is_draft = transcript.revision.status == "draft";
        let draft_name = format!("{} review", transcript.revision.name);
        let engine_revision_id = self
            .revisions
            .iter()
            .find(|revision| revision.status == "engine")
            .map(|revision| revision.id.as_str().to_owned());
        let visible_limit = 200;
        let review_candidate_count = transcript
            .segments
            .iter()
            .filter(|segment| {
                let overlaps_range = self.transcript_range_filter.is_none_or(|(start, end)| {
                    segment.end_seconds > start && segment.start_seconds < end
                });
                overlaps_range && segment.confidence.is_none_or(|value| value < 0.7)
            })
            .count();
        let stale_alignment_segment_ids: HashSet<String> = self
            .review_items
            .iter()
            .filter(|item| item.kind == "alignment_stale")
            .map(|item| item.segment_id.as_str().to_owned())
            .collect();
        let doubtful_word_count = transcript
            .segments
            .iter()
            .filter(|segment| !stale_alignment_segment_ids.contains(segment.id.as_str()))
            .flat_map(|segment| segment.words.iter())
            .filter(|word| word.confidence.is_some_and(|value| value < 0.5))
            .count();
        let flagged_segment_ids: HashSet<String> = self
            .review_items
            .iter()
            .filter(|item| item.kind == "flag")
            .map(|item| item.segment_id.as_str().to_owned())
            .collect();
        let unresolved_segment_ids: HashSet<String> = self
            .review_items
            .iter()
            .filter(|item| !item.resolved)
            .map(|item| item.segment_id.as_str().to_owned())
            .collect();
        let mut speakers: Vec<String> = transcript
            .segments
            .iter()
            .filter_map(|segment| segment.speaker.clone())
            .collect();
        speakers.sort_unstable();
        speakers.dedup();
        let speaker_filter = self
            .transcript_speaker_filter
            .as_deref()
            .filter(|speaker| speakers.iter().any(|candidate| candidate == speaker));
        let speaker_filter_active = speaker_filter.is_some();
        let speaker_filter_label = speaker_filter.unwrap_or("All").to_owned();
        let has_speakers = !speakers.is_empty();
        let keyboard_speakers = speakers.clone();
        let transcript_filter = TranscriptFilter::new(
            &self.transcript_search_query,
            TranscriptFilterOptions {
                low_confidence: self.transcript_review_filter,
                doubtful_words: self.transcript_doubtful_word_filter,
                flagged: self.transcript_flagged_filter,
                unresolved: self.transcript_unresolved_filter,
                speaker: speaker_filter,
            },
            &flagged_segment_ids,
            &unresolved_segment_ids,
        );
        let filtered_segments: Vec<_> = transcript
            .segments
            .iter()
            .filter(|segment| {
                let overlaps_range = self.transcript_range_filter.is_none_or(|(start, end)| {
                    segment.end_seconds > start && segment.start_seconds < end
                });
                overlaps_range
                    && transcript_filter.matches(
                        segment.id.as_str(),
                        &segment.text,
                        segment.confidence,
                        segment.speaker.as_deref(),
                        !stale_alignment_segment_ids.contains(segment.id.as_str())
                            && segment
                                .words
                                .iter()
                                .any(|word| word.confidence.is_some_and(|value| value < 0.5)),
                    )
            })
            .collect();
        let segment_start = self.segment_offset.min(filtered_segments.len());
        let segment_end = segment_start
            .saturating_add(visible_limit)
            .min(filtered_segments.len());
        div()
            .id("transcript-workspace")
            .size_full()
            .flex()
            .flex_col()
            .min_h_0()
            .child(
                div()
                    .p(px(18.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(SPACE_TIGHT))
                            .child(
                                div()
                                    .text_size(px(21.))
                                    .font_weight(FontWeight::BOLD)
                                    .child("Transcript"),
                            )
                            .child(div().text_color(rgb(c.muted)).child(format!(
                                "{} · {} · {} segments",
                                transcript.revision.name,
                                transcript.revision.status,
                                transcript.segments.len()
                            ))),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(8.))
                            .when(is_draft, |this| {
                                let path = project_path.clone();
                                let id = revision_id.clone();
                                let key_path = path.clone();
                                let key_id = id.clone();
                                this.child(
                                    div()
                                        .id("publish-revision")
                                        .px(px(10.))
                                        .py(px(6.))
                                        .bg(rgb(c.teal))
                                        .hover(|style| style.bg(rgb(c.hover)))
                                        .text_color(rgb(c.on_accent))
                                        .cursor_pointer()
                                        .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                        .aria_label("Publish selected transcript revision")
                                        .on_click(cx.listener(move |this, _, _, cx| this.publish_transcript_revision(&path, &id, cx)))
                                        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.publish_transcript_revision(&key_path, &key_id, cx);
                                            }
                                        }))
                                        .child("Publish revision"),
                                )
                            })
                            .when(!is_draft, |this| {
                                let path = project_path.clone();
                                let id = revision_id.clone();
                                let key_path = path.clone();
                                let key_id = id.clone();
                                let name = draft_name.clone();
                                let key_name = name.clone();
                                this.child(
                                    div()
                                        .id("create-draft-revision")
                                        .px(px(10.))
                                        .py(px(6.))
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .cursor_pointer()
                                        .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                        .aria_label("Create a draft from the selected transcript revision")
                                        .on_click(cx.listener(move |this, _, _, cx| this.create_transcript_draft(&path, &id, &name, cx)))
                                        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.create_transcript_draft(&key_path, &key_id, &key_name, cx);
                                            }
                                        }))
                                        .child("Create draft"),
                                )
                            })
                            .when_some(
                                engine_revision_id
                                    .as_ref()
                                    .filter(|engine_id| **engine_id != revision_id),
                                |this, engine_id| {
                                    let path = project_path.clone();
                                    let id = engine_id.clone();
                                    let key_path = path.clone();
                                    let key_id = id.clone();
                                    this.child(
                                        div()
                                            .id("revert-revision-to-engine")
                                            .px(px(10.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Create a review draft from immutable engine output")
                                            .on_click(cx.listener(move |this, _, _, cx| this.create_transcript_draft(&path, &id, "Engine output review", cx)))
                                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.create_transcript_draft(&key_path, &key_id, "Engine output review", cx);
                                                }
                                            }))
                                            .child("Revert to engine output"),
                                    )
                                },
                            ),
                    ),
            )
            .child(
                div()
                    .id("transcript-revisions")
                    .flex()
                    .flex_row()
                    .gap(px(SPACE_LABEL))
                    .px(px(14.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .children(self.revisions.iter().map(|revision| {
                        let path = project_path.clone();
                        let id = revision.id.as_str().to_owned();
                        let key_path = path.clone();
                        let key_id = id.clone();
                        let accessible_name = format!("Open revision {}, {}", revision.name, revision.status);
                        let active = revision.id.as_str() == revision_id;
                        div()
                            .id(format!("revision-{}", revision.id.as_str()))
                            .px(px(10.))
                            .py(px(5.))
                            .cursor_pointer()
                            .bg(rgb(if active { c.selected } else { c.pane }))
                            .text_color(rgb(if active { c.blue } else { c.ink }))
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(accessible_name)
                            .on_click(cx.listener(move |this, _, _, cx| this.select_transcript_revision(&path, &id, cx)))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.select_transcript_revision(&key_path, &key_id, cx);
                                }
                            }))
                            .child(format!("{} · {}", revision.name, revision.status))
                    })),
            )
            .when_some(
                engine_revision_id
                    .as_ref()
                    .filter(|engine_id| **engine_id != revision_id),
                |this, engine_id| {
                    let path = project_path.clone();
                    let base_id = engine_id.clone();
                    let target_id = revision_id.clone();
                    let key_path = path.clone();
                    let key_base_id = base_id.clone();
                    let key_target_id = target_id.clone();
                    this.child(
                        div()
                            .id("compare-engine-revision")
                            .px(px(14.))
                            .py(px(7.))
                            .border_b_1()
                            .border_color(rgb(c.line))
                            .flex()
                            .flex_row()
                            .justify_between()
                            .items_center()
                            .child(
                                div()
                                    .text_size(px(TYPE_MICRO))
                                    .text_color(rgb(c.muted))
                                    .child("Compare the selected revision with immutable engine output."),
                            )
                            .child(
                                div()
                                    .id("compare-with-engine-action")
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label("Compare selected revision with engine output")
                                    .on_click(cx.listener(move |this, _, _, cx| this.compare_transcript_revisions(&path, &base_id, &target_id, cx)))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.compare_transcript_revisions(&key_path, &key_base_id, &key_target_id, cx);
                                        }
                                    }))
                                    .child("Compare with engine"),
                            ),
                    )
                },
            )
            .when_some(self.revision_diff.as_ref(), |this, diff| {
                this.child(
                    div()
                        .id("revision-diff-summary")
                        .px(px(14.))
                        .py(px(8.))
                        .bg(rgb(c.pane))
                        .border_b_1()
                        .border_color(rgb(c.line))
                        .child(format!(
                            "Revision changes · {} added · {} removed · {} edited",
                            diff.added, diff.removed, diff.edited
                        ))
                        .children(diff.changes.iter().take(40).map(|change| {
                            let before = compact_diff_text(change.before_text.as_deref());
                            let after = compact_diff_text(change.after_text.as_deref());
                            let content = format!("{before} → {after}");
                            div()
                                .mt(px(4.))
                                .text_size(px(TYPE_MICRO))
                                .when(is_rtl_text(&content, None), |this| this.text_right())
                                .child(format!(
                                    "{} · {:?} · {}{}{}{}",
                                    change.segment_id,
                                    change.kind,
                                    isolate_rtl_text(&content, None),
                                    if change.timing_changed { " · timing" } else { "" },
                                    if change.word_alignment_changed {
                                        " · word alignment"
                                    } else {
                                        ""
                                    },
                                    if change.metadata_changed { " · metadata" } else { "" }
                                ))
                        })),
                )
            })
            .child(
                div()
                    .id("transcript-search-bar")
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(10.))
                    .px(px(14.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child("Search transcript"),
                    )
                    .child(
                        div()
                            .w(px(300.))
                            .h(px(CONTROL_HEIGHT))
                            .px(px(8.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .bg(rgb(c.paper))
                            .child(Input::new(&self.transcript_search_input)),
                    )
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child(format!("{} matching segments", filtered_segments.len())),
                    ),
            )
            .child(
                div()
                    .id("transcript-review-filter")
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .px(px(14.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child(format!(
                                "{} low-confidence candidates · {} flagged · {} unresolved",
                                review_candidate_count,
                                flagged_segment_ids.len(),
                                unresolved_segment_ids.len()
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(6.))
                            .child(
                                div()
                                    .id("transcript-filter-low-confidence")
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(if self.transcript_review_filter { c.blue } else { c.line }))
                                    .bg(rgb(if self.transcript_review_filter { c.selected } else { c.paper }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(if self.transcript_review_filter { "Disable low-confidence filter" } else { "Filter to low-confidence segments" })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.transcript_review_filter = !this.transcript_review_filter;
                                        this.segment_offset = 0;
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.transcript_review_filter = !this.transcript_review_filter;
                                            this.segment_offset = 0;
                                            cx.notify();
                                        }
                                    }))
                                    .child("Low confidence"),
                            )
                    .child(
                        div()
                            .id("transcript-filter-doubtful-words")
                            .px(px(9.))
                            .py(px(5.))
                            .border_1()
                            .border_color(rgb(if self.transcript_doubtful_word_filter { c.blue } else { c.line }))
                            .bg(rgb(if self.transcript_doubtful_word_filter { c.selected } else { c.paper }))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(if self.transcript_doubtful_word_filter { "Disable doubtful-word filter" } else { "Filter to segments containing non-stale words below 50% confidence" })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.transcript_doubtful_word_filter = !this.transcript_doubtful_word_filter;
                                this.segment_offset = 0;
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.transcript_doubtful_word_filter = !this.transcript_doubtful_word_filter;
                                    this.segment_offset = 0;
                                    cx.notify();
                                }
                            }))
                            .child(format!("Doubtful words ({doubtful_word_count})")),
                    )
                            .child(
                                div()
                                    .id("transcript-filter-flagged")
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(if self.transcript_flagged_filter { c.blue } else { c.line }))
                                    .bg(rgb(if self.transcript_flagged_filter { c.selected } else { c.paper }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(if self.transcript_flagged_filter { "Disable flagged-segment filter" } else { "Filter to flagged segments" })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.transcript_flagged_filter = !this.transcript_flagged_filter;
                                        this.segment_offset = 0;
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.transcript_flagged_filter = !this.transcript_flagged_filter;
                                            this.segment_offset = 0;
                                            cx.notify();
                                        }
                                    }))
                                    .child("Flagged"),
                            )
                            .child(
                                div()
                                    .id("transcript-filter-unresolved")
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(if self.transcript_unresolved_filter { c.blue } else { c.line }))
                                    .bg(rgb(if self.transcript_unresolved_filter { c.selected } else { c.paper }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(if self.transcript_unresolved_filter { "Disable unresolved-review filter" } else { "Filter to segments with unresolved review items" })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.transcript_unresolved_filter = !this.transcript_unresolved_filter;
                                        this.segment_offset = 0;
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.transcript_unresolved_filter = !this.transcript_unresolved_filter;
                                            this.segment_offset = 0;
                                            cx.notify();
                                        }
                                    }))
                                    .child("Unresolved"),
                            )
                            .child(
                                div()
                                    .id("transcript-filter-speaker")
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(if speaker_filter_active { c.blue } else { c.line }))
                                    .bg(rgb(if speaker_filter_active { c.selected } else { c.paper }))
                                    .aria_label(if !has_speakers {
                                        "Speaker filter unavailable; transcript has no speaker labels"
                                    } else {
                                        "Cycle transcript speaker filter"
                                    })
                                    .when(has_speakers, |this| {
                                        this.cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.transcript_speaker_filter = next_speaker_filter(
                                                    this.transcript_speaker_filter.as_deref(),
                                                    &speakers,
                                                );
                                                this.segment_offset = 0;
                                                cx.notify();
                                            }))
                                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.transcript_speaker_filter = next_speaker_filter(
                                                        this.transcript_speaker_filter.as_deref(),
                                                        &keyboard_speakers,
                                                    );
                                                    this.segment_offset = 0;
                                                    cx.notify();
                                                }
                                            }))
                                    })
                                    .child(format!("Speaker: {speaker_filter_label}")),
                            ),
                    ),
            )
            .when_some(self.transcript_range_filter, |this, (start, end)| {
                this.child(
                    div()
                        .id("transcript-range-filter")
                        .px(px(14.))
                        .py(px(7.))
                        .flex()
                        .flex_row()
                        .justify_between()
                        .items_center()
                        .bg(rgb(c.selected))
                        .child(format!(
                            "Reviewing audio range {}–{}",
                            format_timestamp(start),
                            format_timestamp(end)
                        ))
                        .child(
                            div()
                                .id("clear-transcript-range-filter")
                                .px(px(8.))
                                .py(px(4.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Clear the selected audio range filter")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.transcript_range_filter = None;
                                    this.segment_offset = 0;
                                    cx.notify();
                                }))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if is_activation_key(&event.keystroke.key) {
                                        this.transcript_range_filter = None;
                                        this.segment_offset = 0;
                                        cx.notify();
                                    }
                                }))
                                .child("Clear range filter"),
                        ),
                )
            })
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .px(px(14.))
                    .py(px(6.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child(format!(
                                "Segments {}–{} of {}",
                                if transcript.segments.is_empty() {
                                    0
                                } else {
                                    segment_start + 1
                                },
                                segment_end,
                                filtered_segments.len()
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(SPACE_LABEL))
                            .when(segment_start > 0, |this| {
                                this.child(
                                    div()
                                        .id("transcript-page-previous")
                                        .px(px(8.))
                                        .py(px(4.))
                                        .cursor_pointer()
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                        .aria_label("Show previous transcript segments")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.segment_offset =
                                                this.segment_offset.saturating_sub(200);
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.segment_offset = this.segment_offset.saturating_sub(200);
                                                cx.notify();
                                            }
                                        }))
                                        .child("Previous"),
                                )
                            })
                            .when(segment_end < filtered_segments.len(), |this| {
                                this.child(
                                    div()
                                        .id("transcript-page-next")
                                        .px(px(8.))
                                        .py(px(4.))
                                        .cursor_pointer()
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                        .aria_label("Show next transcript segments")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.segment_offset =
                                                this.segment_offset.saturating_add(200);
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.segment_offset = this.segment_offset.saturating_add(200);
                                                cx.notify();
                                            }
                                        }))
                                        .child("Next"),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .id("transcript-segments")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .children(
                        filtered_segments
                            .iter()
                            .skip(segment_start)
                            .take(visible_limit)
                            .map(|segment| {
                                let selected = self.selected_segment_id.as_deref()
                                    == Some(segment.id.as_str());
                                let segment_id = segment.id.as_str().to_owned();
                                let debug_id = format!("transcript-segment-{}", segment.id.as_str());
                                let key_segment_id = segment_id.clone();
                                let start_seconds = segment.start_seconds;
                                div()
                                    .id(format!("segment-{}", segment.id.as_str()))
                                    .debug_selector(move || debug_id.clone())
                                    .flex()
                                    .flex_row()
                                    .gap(px(12.))
                                    .px(px(14.))
                                    .py(px(10.))
                                    .border_b_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .bg(rgb(if selected { c.selected } else { c.paper }))
                                    .when(!selected, |this| {
                                        this.hover(|style| style.bg(rgb(c.hover)))
                                    })
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!(
                                        "Select transcript segment at {}, {}",
                                        format_timestamp(segment.start_seconds),
                                        compact_diff_text(Some(&segment.text))
                                    ))
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.select_transcript_segment(&segment_id, start_seconds, window, cx);
                                    }))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, window, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.select_transcript_segment(&key_segment_id, start_seconds, window, cx);
                                        }
                                    }))
                                    .child(
                                        div()
                                            .w(px(88.))
                                            .flex_none()
                                            .text_size(px(TYPE_MICRO))
                                            .text_color(rgb(c.muted))
                                            .child(format!(
                                                "{} – {}",
                                                format_timestamp(segment.start_seconds),
                                                format_timestamp(segment.end_seconds)
                                            )),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .text_size(px(TYPE_READING))
                                            .when(
                                                is_rtl_text(
                                                    &segment.text,
                                                    segment.language_tag.as_deref(),
                                                ),
                                                |this| this.text_right().font_family("Vazirmatn"),
                                            )
                                            .child(isolate_rtl_text(
                                                &segment.text,
                                                segment.language_tag.as_deref(),
                                            )),
                                    )
                                    .child(
                                        div()
                                            .w(px(48.))
                                            .text_size(px(TYPE_MICRO))
                                            .text_color(rgb(c.muted))
                                            .child(segment.confidence.map_or_else(
                                                || "—".to_owned(),
                                                |value| {
                                                    format!("{value:.0}%", value = value * 100.)
                                                },
                                            )),
                                    )
                            }),
                    ),
            )
            .into_any_element()
    }

    pub(super) fn publish_transcript_revision(
        &mut self,
        path: &std::path::Path,
        id: &str,
        cx: &mut Context<Self>,
    ) {
        match publish_revision(path, id) {
            Ok(()) => {
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not publish revision: {error}")),
        }
        cx.notify();
    }

    fn create_transcript_draft(
        &mut self,
        path: &std::path::Path,
        source_revision_id: &str,
        name: &str,
        cx: &mut Context<Self>,
    ) {
        match create_draft_revision(path, source_revision_id, name, "Local user") {
            Ok(_) => {
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not create draft: {error}")),
        }
        cx.notify();
    }

    pub(super) fn select_transcript_revision(
        &mut self,
        path: &std::path::Path,
        id: &str,
        cx: &mut Context<Self>,
    ) {
        match revision_snapshot(path, id) {
            Ok(snapshot) => {
                self.transcript = Some(snapshot);
                self.revision_diff = None;
                self.error = None;
                match revision_review_items(path, id) {
                    Ok(items) => self.review_items = items,
                    Err(error) => {
                        self.error = Some(format!("Could not load review notes: {error}"))
                    }
                }
                self.selected_segment_id = None;
                self.segment_offset = 0;
                self.edit_buffer = None;
                self.selected_run = None;
                self.refresh_edit_history(path, id);
            }
            Err(error) => self.error = Some(format!("Could not load revision: {error}")),
        }
        cx.notify();
    }

    fn compare_transcript_revisions(
        &mut self,
        path: &std::path::Path,
        base_id: &str,
        target_id: &str,
        cx: &mut Context<Self>,
    ) {
        match compare_revisions(path, base_id, target_id) {
            Ok(diff) => {
                self.revision_diff = Some(diff);
                self.error = None;
            }
            Err(error) => self.error = Some(format!("Could not compare revisions: {error}")),
        }
        cx.notify();
    }

    pub(super) fn select_transcript_segment(
        &mut self,
        segment_id: &str,
        start_seconds: f64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.selected_segment_id = Some(segment_id.to_owned());
        self.select_audio_position(start_seconds, window, cx);
    }
}
