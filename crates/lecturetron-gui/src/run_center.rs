use super::*;

impl Workspace {
    pub(super) fn runs_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(project_path) = self.selected.as_ref() else {
            return self
                .placeholder_page(c, "Run center", "Choose a project to inspect its runs.")
                .into_any_element();
        };
        let project_path = project_path.clone();
        let filtered_runs: Vec<_> = self
            .runs
            .iter()
            .filter(|run| self.run_filter.matches(&run.state))
            .collect();
        let resumable_run = self
            .runs
            .iter()
            .find(|run| matches!(run.state.as_str(), "failed" | "paused" | "cancelled"))
            .map(|run| {
                (
                    run.id.as_str().to_owned(),
                    run.state.clone(),
                    run.chunks_failed,
                    run.engine_id.clone(),
                )
            });
        let active_run = self
            .runs
            .iter()
            .find(|run| run.state == "running")
            .map(|run| {
                (
                    run.state.clone(),
                    run.chunks_done,
                    run.chunks_total,
                    run.chunks_failed,
                )
            });
        let run_comparison = self
            .run_compare_id
            .as_ref()
            .and_then(|id| self.runs.iter().find(|run| run.id.as_str() == id))
            .zip(self.selected_run.as_ref().map(|detail| &detail.run))
            .filter(|(baseline, current)| baseline.id != current.id)
            .map(|(baseline, current)| (baseline.clone(), current.clone()));
        div()
            .id("runs-scroll")
            .size_full()
            .flex()
            .flex_col()
            .gap(px(12.))
            .p(px(SPACE_PAGE))
            .overflow_y_scroll()
            .child(
                div()
                    .text_size(px(TYPE_SECTION))
                    .font_weight(FontWeight::BOLD)
                    .child("Run center"),
            )
            .child(
                div()
                    .text_color(rgb(c.muted))
                    .child("Persisted run history · select a run to inspect its chunk diagnostics"),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .id("start-run-action")
                            .px(px(12.))
                            .py(px(8.))
                            .bg(rgb(if self.run_active { c.line } else { c.blue }))
                            .text_color(rgb(c.on_accent))
                            .aria_label(if self.run_active {
                                "A transcription run is already active"
                            } else if self
                                .effective_config
                                .as_ref()
                                .is_some_and(|config| config.model.runtime == Runtime::Http)
                            {
                                "Start a remote transcription run with the configured server model"
                            } else {
                                "Start a transcription run and choose a model"
                            })
                            .when(!self.run_active, |this| {
                                this.cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.pick_model_and_start_run(None, None, cx)
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.pick_model_and_start_run(None, None, cx);
                                            }
                                        },
                                    ))
                            })
                            .child(if self.run_active {
                                "Run active"
                            } else if self
                                .effective_config
                                .as_ref()
                                .is_some_and(|config| config.model.runtime == Runtime::Http)
                            {
                                "Start remote run"
                            } else {
                                "Start run · choose model"
                            }),
                    )
                    .when(self.run_active, |this| {
                        this.child(
                            div()
                                .id("pause-run-action")
                                .px(px(10.))
                                .py(px(8.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable()
                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Pause the active run after its current chunk")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pause_active_run(cx);
                                }))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if is_activation_key(&event.keystroke.key) {
                                        this.pause_active_run(cx);
                                    }
                                }))
                                .child("Pause after chunk"),
                        )
                        .child(
                            div()
                                .id("cancel-run-action")
                                .px(px(10.))
                                .py(px(8.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable()
                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label(
                                    "Cancel the active run at the adapter's next checkpoint",
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cancel_active_run(cx);
                                }))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if is_activation_key(&event.keystroke.key) {
                                        this.cancel_active_run(cx);
                                    }
                                }))
                                .child("Cancel run"),
                        )
                    })
                    .when(self.run_active, |this| {
                        this.child(
                            div()
                                .text_color(rgb(c.muted))
                                .child("Preparing model and audio…"),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .child(div().text_color(rgb(c.muted)).child(format!(
                        "Showing {} of {} runs",
                        filtered_runs.len(),
                        self.runs.len()
                    )))
                    .child(
                        div()
                            .id("run-history-filter")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!(
                                "Cycle run history filter; current filter is {}",
                                self.run_filter.label()
                            ))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.run_filter = this.run_filter.next();
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.run_filter = this.run_filter.next();
                                    cx.notify();
                                }
                            }))
                            .child(format!(
                                "Filter: {} · click to change",
                                self.run_filter.label()
                            )),
                    ),
            )
            .when_some(self.selected_run.as_ref(), |this, detail| {
                let run_id = detail.run.id.as_str().to_owned();
                let keyboard_run_id = run_id.clone();
                this.child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.))
                        .child(
                            div()
                                .id("set-run-comparison-baseline")
                                .px(px(9.))
                                .py(px(6.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable()
                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Use the selected run as the comparison baseline")
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.run_compare_id = Some(run_id.clone());
                                    cx.notify();
                                }))
                                .on_key_down(cx.listener(
                                    move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.run_compare_id = Some(keyboard_run_id.clone());
                                            cx.notify();
                                        }
                                    },
                                ))
                                .child("Use selected run as comparison baseline"),
                        )
                        .when_some(self.run_compare_id.as_ref(), |this, baseline| {
                            let short_id = &baseline[..8.min(baseline.len())];
                            this.child(
                                div()
                                    .id("clear-run-comparison-baseline")
                                    .px(px(9.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label("Clear the run comparison baseline")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.run_compare_id = None;
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(
                                        |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.run_compare_id = None;
                                                cx.notify();
                                            }
                                        },
                                    ))
                                    .child(format!("Clear baseline {short_id}")),
                            )
                        }),
                )
            })
            .when_some(active_run, |this, (state, done, total, failed)| {
                this.child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(10.))
                        .p(px(12.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.line))
                        .child(status_badge(&state, c))
                        .child(format!("{done} / {total} chunks · {failed} failed")),
                )
            })
            .when_some(resumable_run, |this, (run_id, state, failed, engine_id)| {
                let click_run_id = run_id.clone();
                let keyboard_run_id = run_id.clone();
                let remote = run_uses_http_asr(Runtime::Auto, engine_id.as_deref());
                let action_label = if remote && failed > 0 {
                    "Retry failed chunks · remote"
                } else if remote {
                    "Resume remote run"
                } else if failed > 0 {
                    "Retry failed chunks · choose model"
                } else {
                    "Resume · choose model"
                };
                this.child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.))
                        .child(
                            div()
                                .text_color(rgb(c.muted))
                                .child(format!("Latest resumable run: {state}")),
                        )
                        .child(
                            div()
                                .id("resume-run-action")
                                .px(px(10.))
                                .py(px(7.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable()
                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label(action_label)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.pick_model_and_start_run(
                                        Some(click_run_id.clone()),
                                        None,
                                        cx,
                                    )
                                }))
                                .on_key_down(cx.listener(
                                    move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.pick_model_and_start_run(
                                                Some(keyboard_run_id.clone()),
                                                None,
                                                cx,
                                            );
                                        }
                                    },
                                ))
                                .child(action_label),
                        ),
                )
                .child(
                    div()
                        .text_size(px(TYPE_MICRO))
                        .text_color(rgb(c.muted))
                        .child(
                            "Completed chunks are reused; failed and incomplete chunks run again.",
                        ),
                )
            })
            .when_some(run_comparison, |this, (baseline, current)| {
                let device_label = |run: &RunSummary| {
                    run.actual_device_json
                        .as_deref()
                        .unwrap_or("unknown")
                        .to_owned()
                };
                let revision_label = |run: &RunSummary| {
                    run.output_revision_id
                        .as_ref()
                        .map_or_else(|| "none".to_owned(), |id| id.as_str().to_owned())
                };
                let fields = [
                    (
                        "Model",
                        baseline.model_id.as_deref().unwrap_or("unknown").to_owned(),
                        current.model_id.as_deref().unwrap_or("unknown").to_owned(),
                    ),
                    (
                        "Artifact SHA-256",
                        artifact_digest_summary(baseline.model_artifact_digest.as_deref()),
                        artifact_digest_summary(current.model_artifact_digest.as_deref()),
                    ),
                    (
                        "Profile",
                        baseline.profile.as_deref().unwrap_or("custom").to_owned(),
                        current.profile.as_deref().unwrap_or("custom").to_owned(),
                    ),
                    (
                        "Engine",
                        baseline
                            .engine_id
                            .as_deref()
                            .unwrap_or("unknown")
                            .to_owned(),
                        current.engine_id.as_deref().unwrap_or("unknown").to_owned(),
                    ),
                    ("Device", device_label(&baseline), device_label(&current)),
                    (
                        "Elapsed",
                        baseline
                            .elapsed_ms
                            .map_or_else(|| "—".to_owned(), format_millis),
                        current
                            .elapsed_ms
                            .map_or_else(|| "—".to_owned(), format_millis),
                    ),
                    (
                        "Range",
                        format_run_range(baseline.range_ms),
                        format_run_range(current.range_ms),
                    ),
                    (
                        "Cache reused",
                        baseline.cache_reused.to_string(),
                        current.cache_reused.to_string(),
                    ),
                    (
                        "Failed chunks",
                        baseline.chunks_failed.to_string(),
                        current.chunks_failed.to_string(),
                    ),
                    (
                        "Output revision",
                        revision_label(&baseline),
                        revision_label(&current),
                    ),
                ];
                let baseline_short = &baseline.id.as_str()[..8.min(baseline.id.as_str().len())];
                let current_short = &current.id.as_str()[..8.min(current.id.as_str().len())];
                this.child(
                    div()
                        .id("run-comparison")
                        .p(px(12.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.blue))
                        .child(format!(
                            "Run comparison · {baseline_short} → {current_short}"
                        ))
                        .children(fields.into_iter().map(|(label, baseline, current)| {
                            div()
                                .mt(px(5.))
                                .flex()
                                .flex_row()
                                .justify_between()
                                .gap(px(12.))
                                .child(label)
                                .child(format!("{baseline}   →   {current}"))
                        })),
                )
            })
            .when(self.runs.is_empty(), |this| {
                this.child(
                    div()
                        .text_color(rgb(c.muted))
                        .child("No transcription runs have been recorded for this project."),
                )
            })
            .when(!self.runs.is_empty() && filtered_runs.is_empty(), |this| {
                this.child(
                    div()
                        .p(px(14.))
                        .text_color(rgb(c.muted))
                        .child("No runs match the selected state filter."),
                )
            })
            .children(filtered_runs.into_iter().map(|run| {
                let project_path = project_path.clone();
                let run_id = run.id.as_str().to_owned();
                let keyboard_project_path = project_path.clone();
                let keyboard_run_id = run_id.clone();
                let active = self
                    .selected_run
                    .as_ref()
                    .is_some_and(|detail| detail.run.id == run.id);
                let model = run.model_id.as_deref().unwrap_or("model not recorded");
                let profile = run.profile.as_deref().unwrap_or("custom profile");
                let elapsed = run
                    .elapsed_ms
                    .map_or_else(|| "in progress".to_owned(), format_millis);
                let range = format_run_range(run.range_ms);
                div()
                    .id(format!("run-{}", run.id.as_str()))
                    .w_full()
                    .p(px(14.))
                    .border_1()
                    .border_color(rgb(if active { c.blue } else { c.line }))
                    .bg(rgb(c.white))
                    .cursor_pointer()
                    .focusable()
                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                    .aria_label(format!("Inspect run {} · {}", run.id.as_str(), run.state))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.inspect_run(&project_path, &run_id, cx);
                    }))
                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                        if is_activation_key(&event.keystroke.key) {
                            this.inspect_run(&keyboard_project_path, &keyboard_run_id, cx);
                        }
                    }))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(format!("{} · {}", model, profile)),
                            )
                            .child(status_badge(&run.state, c)),
                    )
                    .child(div().mt(px(6.)).text_color(rgb(c.muted)).child(format!(
                        "{} / {} chunks · {} failed · {} reused · {} elapsed",
                        run.chunks_done,
                        run.chunks_total,
                        run.chunks_failed,
                        run.cache_reused,
                        elapsed
                    )))
                    .child(div().mt(px(4.)).text_color(rgb(c.muted)).child(range))
                    .child(div().mt(px(4.)).text_color(rgb(c.muted)).child(
                        artifact_digest_summary(run.model_artifact_digest.as_deref()),
                    ))
                    .child(div().mt(px(4.)).text_color(rgb(c.muted)).child(
                        engine_settings_summary(run.engine_capabilities_json.as_deref()),
                    ))
                    .when_some(
                        ignored_run_settings(
                            run.engine_capabilities_json.as_deref(),
                            &run.effective_config_json,
                        ),
                        |this, warning| {
                            this.child(div().mt(px(4.)).text_color(rgb(c.amber)).child(warning))
                        },
                    )
            }))
            .into_any_element()
    }
}
