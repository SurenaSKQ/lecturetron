use super::*;

impl Workspace {
    pub(super) fn overview_page(
        &self,
        c: Palette,
        layout: WorkspaceLayout,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let Some(snapshot) = &self.snapshot else {
            return self
                .placeholder_page(
                    c,
                    "Project overview",
                    "Choose a project to see its health, latest run, review queue, and next step.",
                )
                .into_any_element();
        };
        let duration = snapshot
            .sources
            .iter()
            .filter_map(|source| source.duration_ms)
            .sum::<i64>();
        let speech_ratio_label = self
            .speech_ratio
            .map_or_else(|| "—".to_owned(), |ratio| format!("{:.1}%", ratio * 100.0));
        let speech_analysis_message = if self.speech_ratio_loading {
            format!(
                "Estimating speech across {} audio source(s) in the background.",
                snapshot.sources.len()
            )
        } else if let Some(error) = &self.speech_ratio_error {
            format!("Could not estimate speech ratio: {error}")
        } else if snapshot.sources.is_empty() {
            "Add audio to estimate the speech ratio.".to_owned()
        } else if self.speech_ratio.is_some() {
            "Duration-weighted estimate using the current energy VAD settings.".to_owned()
        } else {
            "Unavailable with the current VAD settings.".to_owned()
        };
        let unavailable_sources = snapshot.unavailable_source_ids.len();
        let ready_sources = snapshot.sources.len().saturating_sub(unavailable_sources);
        let source_health = if snapshot.sources.is_empty() {
            "No audio sources".to_owned()
        } else if unavailable_sources == 0 {
            format!("{} ready", snapshot.sources.len())
        } else {
            format!("{ready_sources} ready · {unavailable_sources} missing")
        };
        let preparation_health = self.effective_config.as_ref().map_or_else(
            || "Configuration unavailable".to_owned(),
            |config| {
                if config.denoise.enabled {
                    "Denoise on · applied per run".to_owned()
                } else {
                    "Denoise off · resampled per run".to_owned()
                }
            },
        );
        let transcript_health = snapshot.latest_revision.as_ref().map_or_else(
            || "No transcript revision".to_owned(),
            |revision| format!("{} · {}", revision.name, revision.status),
        );
        let run_health = snapshot.latest_run.as_ref().map_or_else(
            || "No transcription run".to_owned(),
            |run| run.state.clone(),
        );
        let action = format!("Next: {}", format_action(snapshot.next_action));
        let latest_run = if let Some(run) = &snapshot.latest_run {
            let model = run.model_id.as_deref().unwrap_or("model not recorded");
            let profile = run.profile.as_deref().unwrap_or("custom profile");
            let device = run_device_label(run.actual_device_json.as_deref());
            let elapsed = run
                .elapsed_ms
                .map_or_else(|| "in progress".to_owned(), format_millis);
            let factor = run_realtime_factor(
                run.elapsed_ms,
                run.range_ms,
                &run.source_digest,
                &snapshot.sources,
            )
            .map_or_else(|| "—".to_owned(), |factor| format!("{factor:.2}×"));
            div()
                .flex()
                .flex_col()
                .gap(px(8.))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .justify_between()
                        .child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(format!("{} · {} · {}", model, profile, device)),
                        )
                        .child(status_badge(&run.state, c)),
                )
                .child(div().text_color(rgb(c.muted)).child(format!(
                    "{} chunks · {} failed · {} cached · {} elapsed · {} realtime",
                    run.chunks_done, run.chunks_failed, run.cache_reused, elapsed, factor
                )))
                .when_some(run.error.as_ref(), |this, error| {
                    this.child(div().text_color(rgb(c.red)).child(error.clone()))
                })
        } else {
            div()
                .text_color(rgb(c.muted))
                .child("No transcription run has been recorded for this project.")
        };
        let revision_line = snapshot.latest_revision.as_ref().map_or_else(
            || "No transcript revision yet".to_owned(),
            |revision| {
                format!(
                    "{} · {} · {}",
                    revision.name, revision.status, revision.author_label
                )
            },
        );
        let exports = if snapshot.recent_exports.is_empty() {
            div().text_color(rgb(c.muted)).child("No exports yet")
        } else {
            div()
                .flex()
                .flex_col()
                .gap(px(5.))
                .children(snapshot.recent_exports.iter().map(|export| {
                    div()
                        .flex()
                        .flex_row()
                        .justify_between()
                        .gap(px(8.))
                        .child(div().child(format!(
                            "{} · {}",
                            export.formats.join(", "),
                            export.state
                        )))
                        .child(
                            div()
                                .text_size(px(TYPE_MICRO))
                                .text_color(rgb(c.muted))
                                .child(export.output_dir.clone()),
                        )
                }))
        };
        let activity = if snapshot.recent_activity.is_empty() {
            div()
                .text_color(rgb(c.muted))
                .child("Project activity will appear here after a run or export.")
        } else {
            div()
                .flex()
                .flex_col()
                .gap(px(7.))
                .children(snapshot.recent_activity.iter().map(|item| {
                    div()
                        .flex()
                        .flex_row()
                        .justify_between()
                        .gap(px(12.))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(item.summary.clone())
                                .child(
                                    div()
                                        .text_size(px(TYPE_MICRO))
                                        .text_color(rgb(c.muted))
                                        .child(format!(
                                        "{} · {}",
                                        match item.kind {
                                            lecturetron_ops::WorkspaceActivityKind::Source => {
                                                "Source"
                                            }
                                            lecturetron_ops::WorkspaceActivityKind::Revision => {
                                                "Revision"
                                            }
                                            lecturetron_ops::WorkspaceActivityKind::Run => "Run",
                                            lecturetron_ops::WorkspaceActivityKind::Export =>
                                                "Export",
                                        },
                                        item.state
                                    )),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(TYPE_MICRO))
                                .text_color(rgb(c.muted))
                                .child(format_activity_age(item.timestamp)),
                        )
                }))
        };
        div()
            .id("overview-scroll")
            .size_full()
            .flex()
            .flex_col()
            .gap(px(14.))
            .p(px(SPACE_PAGE))
            .overflow_y_scroll()
            .child(
                div()
                    .text_size(px(TYPE_SECTION))
                    .font_weight(FontWeight::BOLD)
                    .child(snapshot.project.title.clone()),
            )
            .child(div().text_color(rgb(c.muted)).child(format!(
                "{} source files · project {}",
                snapshot.sources.len(),
                snapshot.project.state
            )))
            .child(
                div()
                    .p(px(16.))
                    .border_1()
                    .border_color(rgb(c.line))
                    .bg(rgb(c.white))
                    .child(
                        div()
                            .text_size(px(16.))
                            .text_color(rgb(c.teal))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(action),
                    ),
            )
            .child(section_card(
                "PROJECT HEALTH",
                div().grid().grid_cols(2).gap(px(8.)).children([
                    stat_card("Sources", source_health, c),
                    stat_card("Audio preparation", preparation_health, c),
                    stat_card("Transcript", transcript_health, c),
                    stat_card("Latest run", run_health, c),
                ]),
                c,
            ))
            .when(unavailable_sources > 0, |this| {
                this.child(section_card(
                    "MISSING AUDIO SOURCES",
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.))
                        .child(
                            div()
                                .text_color(rgb(c.muted))
                                .child("Select byte-identical audio to restore each source and preserve its transcript and run links."),
                        )
                        .children(
                            snapshot
                                .sources
                                .iter()
                                .filter(|source| {
                                    snapshot
                                        .unavailable_source_ids
                                        .iter()
                                        .any(|id| id == source.id.as_str())
                                })
                                .map(|source| {
                                    let source_id = source.id.as_str().to_owned();
                                    let click_id = source_id.clone();
                                    let key_id = source_id;
                                    div()
                                        .flex()
                                        .flex_row()
                                        .justify_between()
                                        .items_center()
                                        .gap(px(10.))
                                        .child(source.original_name.clone())
                                        .child(
                                            div()
                                                .id(format!("relink-source-{click_id}"))
                                                .px(px(10.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| {
                                                    style.border_2().border_color(rgb(c.blue))
                                                })
                                                .aria_label(format!(
                                                    "Locate audio for {}",
                                                    source.original_name
                                                ))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.relink_missing_source(
                                                        click_id.clone(),
                                                        cx,
                                                    );
                                                }))
                                                .on_key_down(cx.listener(
                                                    move |this, event: &KeyDownEvent, _, cx| {
                                                        if is_activation_key(&event.keystroke.key) {
                                                            this.relink_missing_source(
                                                                key_id.clone(),
                                                                cx,
                                                            );
                                                        }
                                                    },
                                                ))
                                                .child("Locate file"),
                                        )
                                }),
                        ),
                    c,
                ))
            })
            .child(
                div()
                    .grid()
                    .grid_cols(layout.overview_columns)
                    .gap(px(10.))
                    .children([
                        stat_card("Audio duration", format_duration(duration), c),
                        stat_card("Speech ratio", speech_ratio_label, c),
                        stat_card("Sources", snapshot.sources.len().to_string(), c),
                        stat_card(
                            "Review items",
                            snapshot.unresolved_review_items.len().to_string(),
                            c,
                        ),
                        stat_card(
                            "Doubtful segments",
                            snapshot.doubtful_segments.to_string(),
                            c,
                        ),
                        stat_card(
                            "Low confidence words",
                            snapshot.low_confidence_words.to_string(),
                            c,
                        ),
                    ]),
            )
            .child(
                div()
                    .p(px(14.))
                    .border_1()
                    .border_color(rgb(c.line))
                    .bg(rgb(c.white))
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(
                                div()
                                    .text_size(px(TYPE_MICRO))
                                    .text_color(rgb(c.muted))
                                    .child("AUDIO ANALYSIS"),
                            )
                            .child(
                                div()
                                    .when(self.speech_ratio_error.is_some(), |this| {
                                        this.text_color(rgb(c.red))
                                    })
                                    .child(speech_analysis_message),
                            ),
                    )
                    .when(
                        !self.speech_ratio_loading && !snapshot.sources.is_empty(),
                        |this| {
                            this.child(
                                div()
                                    .id("analyze-speech-ratio")
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label("Analyze project speech ratio")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.analyze_speech_ratio(cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.analyze_speech_ratio(cx);
                                            }
                                        },
                                    ))
                                    .child(if self.speech_ratio.is_some() {
                                        "Re-analyze"
                                    } else {
                                        "Analyze speech"
                                    }),
                            )
                        },
                    ),
            )
            .child(
                div()
                    .p(px(14.))
                    .border_1()
                    .border_color(rgb(c.line))
                    .bg(rgb(c.white))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child(
                        div()
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.muted))
                            .child("LATEST RUN"),
                    )
                    .child(latest_run),
            )
            .child(
                div()
                    .flex()
                    .when(layout.stack_overview_sections, |this| this.flex_col())
                    .when(!layout.stack_overview_sections, |this| this.flex_row())
                    .gap(px(10.))
                    .child(section_card(
                        "CURRENT TRANSCRIPT",
                        div().child(revision_line),
                        c,
                    ))
                    .child(section_card("RECENT EXPORTS", exports, c)),
            )
            .child(section_card("RECENT ACTIVITY", activity, c))
            .into_any_element()
    }
}
