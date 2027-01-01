use super::models_page::{
    language_label, language_labels, language_summary, local_model_artifact,
    preferred_tinyasr_variant_id,
};
use super::*;

fn persisted_run_is_recoverable(state: &str, local_run_active: bool) -> bool {
    matches!(state, "failed" | "paused" | "cancelled") || (state == "running" && !local_run_active)
}

impl Workspace {
    pub(super) fn runs_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(project_path) = self.selected.as_ref() else {
            return self
                .placeholder_page(c, "Run center", "Choose a project to inspect its runs.")
                .into_any_element();
        };
        let project_path = project_path.clone();
        let selected_model_id = self
            .effective_config
            .as_ref()
            .and_then(|config| config.model.model_id.clone());
        let device_compatible_model_ids: HashSet<_> = self
            .effective_config
            .as_ref()
            .map_or_else(Vec::new, |_| model_variants_for_device(&self.global_device))
            .into_iter()
            .map(|variant| variant.id)
            .collect();
        let selected_model_compatible = selected_model_id.as_ref().is_some_and(|model_id| {
            self.model_catalog.as_ref().is_some_and(|catalog| {
                catalog.variants.iter().any(|variant| {
                    variant.id == *model_id
                        && self.global_engine.matches_adapter(variant.adapter)
                        && device_compatible_model_ids.contains(model_id)
                })
            })
        });
        let show_model_picker = self.global_engine != InferenceEngineChoice::Http
            && (self.run_model_picker_open || !selected_model_compatible);
        let model_language = self
            .effective_config
            .as_ref()
            .and_then(|config| config.model.language.clone());
        let translate = self.effective_config.as_ref().is_some_and(|config| {
            config.model.task == lecturetron_config::Task::TranslateToEnglish
        });
        let catalog_variants = self
            .model_catalog
            .as_ref()
            .map_or_else(Vec::new, |catalog| {
                catalog
                    .variants
                    .iter()
                    .filter(|variant| self.global_engine.matches_adapter(variant.adapter))
                    .cloned()
                    .collect()
            });
        let tinyasr_variants: Vec<_> = catalog_variants
            .iter()
            .filter(|variant| variant.adapter == ModelAdapter::TinyAsr)
            .cloned()
            .collect();
        let non_tinyasr_variants: Vec<_> = catalog_variants
            .iter()
            .filter(|variant| variant.adapter != ModelAdapter::TinyAsr)
            .cloned()
            .collect();
        let preferred_tinyasr_id = preferred_tinyasr_variant_id(
            &tinyasr_variants,
            model_language.as_deref(),
            selected_model_id.as_deref(),
        );
        let catalog_runtimes = self
            .model_catalog
            .as_ref()
            .map_or_else(Vec::new, |catalog| catalog.runtimes.clone());
        let audio_sources = self
            .snapshot
            .as_ref()
            .map_or_else(Vec::new, |snapshot| snapshot.sources.clone());
        let filtered_runs: Vec<_> = self
            .runs
            .iter()
            .filter(|run| self.run_filter.matches(&run.state))
            .collect();
        let resumable_run = self
            .runs
            .iter()
            .find(|run| persisted_run_is_recoverable(&run.state, self.run_active))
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
        let batch_progress = self
            .run_file_status
            .iter()
            .position(|(_, _, status)| status == "Processing")
            .map(|index| {
                format!(
                    "Processing file {} of {} · {}",
                    index + 1,
                    self.run_file_status.len(),
                    self.run_file_status[index].1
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
                    .child(format!("Select project audio files, then run them with the global {} engine on {}. Each file keeps its own resumable run history.", self.global_engine.label(), device_preference_label(&self.global_device))),
            )
            .child(
                div()
                    .p(px(14.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child(format!("Project audio · {} selected of {}", self.run_source_selection.len(), audio_sources.len())))
                    .children(audio_sources.iter().map(|source| {
                        let id = source.id.as_str().to_owned();
                        let keyboard_id = id.clone();
                        let selected = self.run_source_selection.contains(&id);
                        let status = self.run_file_status.iter().find(|(source_id, _, _)| source_id == &id).map(|(_, _, status)| status.clone());
                        let duration = source.duration_ms.map_or_else(|| "duration unknown".to_owned(), |ms| format!("{}:{:02}", ms / 60_000, (ms / 1_000) % 60));
                        div()
                            .id(format!("run-source-{}", source.id.as_str()))
                            .mt(px(6.))
                            .p(px(9.))
                            .border_1()
                            .border_color(rgb(if selected { c.blue } else { c.line }))
                            .bg(rgb(if selected { c.selected } else { c.white }))
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(10.))
                            .when(!self.run_active, |this| this.cursor_pointer().focusable()
                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label(format!("{} audio file {}", if selected { "Deselect" } else { "Select" }, source.original_name))
                                .on_click(cx.listener(move |this, _, _, cx| this.toggle_run_source(&id, cx)))
                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                    if is_activation_key(&event.keystroke.key) { this.toggle_run_source(&keyboard_id, cx); }
                                })))
                            .child(div().flex().flex_col().gap(px(2.))
                                .child(div().font_weight(FontWeight::SEMIBOLD).child(source.original_name.clone()))
                            .child(div().text_size(px(TYPE_META)).text_color(rgb(c.muted)).child(format!("{duration} · {:.1} MB", source.size_bytes as f64 / 1_000_000.0))))
                            .child(status.unwrap_or_else(|| if selected { "Selected".to_owned() } else { "Not selected".to_owned() }))
                    }))
            )
            .when(!self.run_active, |this| {
                this.child(
                    div()
                        .p(px(14.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.line))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .justify_between()
                                .gap(px(10.))
                                .child(
                                    div()
                                        .text_size(px(TYPE_BODY))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .child("Project model"),
                                )
                                .child(
                                    div()
                                        .id("run-model-picker-toggle")
                                        .px(px(10.))
                                        .py(px(6.))
                                        .border_1()
                                        .border_color(rgb(c.blue))
                                        .cursor_pointer()
                                        .focusable()
                                        .focus_visible(|style| {
                                            style.border_2().border_color(rgb(c.blue))
                                        })
                                        .aria_label(if show_model_picker {
                                            "Hide model choices"
                                        } else {
                                            "Change the model for this project"
                                        })
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_run_model_picker(cx);
                                        }))
                                        .on_key_down(cx.listener(
                                            |this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.toggle_run_model_picker(cx);
                                                }
                                            },
                                        ))
                                        .child(if show_model_picker {
                                            "Hide choices"
                                        } else {
                                            "Change model"
                                        }),
                                ),
                        )
                        .child(
                            div()
                                .mt(px(4.))
                                .text_size(px(TYPE_META))
                                .text_color(rgb(c.muted))
                                .child(selected_model_id.as_deref().map_or_else(
                                    || "No model selected. Choose a compatible model below or start with a local model file.".to_owned(),
                                    |model_id| format!("Selected for this project: {model_id}"),
                                )),
                        )
                        .when(self.global_engine == InferenceEngineChoice::Http, |this| {
                            this.child(div().mt(px(7.)).text_color(rgb(c.muted)).child(
                                "HTTP ASR is selected globally. Configure the server endpoint and model in Settings.",
                            ))
                        })
                        .when(show_model_picker, |this| {
                            this.when(catalog_variants.is_empty(), |this| this.child(
                                div().mt(px(8.)).text_color(rgb(c.muted)).child("No catalog models match this global engine. Check the engine build in Doctor or change the global engine in Settings."),
                            ))
                            .children(non_tinyasr_variants.iter().map(|variant| {
                                let model_id = variant.id.clone();
                                let keyboard_model_id = model_id.clone();
                                let selected = selected_model_id.as_deref() == Some(variant.id.as_str());
                                let runtime_ready = catalog_runtimes
                                    .iter()
                                    .find(|runtime| runtime.adapter == variant.adapter)
                                    .is_some_and(|runtime| runtime.build_enabled);
                                let device_ok = device_compatible_model_ids.contains(&variant.id);
                                let language_ok = supports_language(variant, model_language.as_deref());
                                let task_ok = supports_requested_task(variant, translate);
                                let selectable = runtime_ready && device_ok && language_ok && task_ok;
                                let languages = language_labels(variant);
                                let downloaded = local_model_artifact(&variant.id)
                                    .is_some_and(|path| path.is_file());
                                div()
                                    .mt(px(8.))
                                    .p(px(10.))
                                    .border_1()
                                    .border_color(rgb(if selected { c.blue } else { c.line }))
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(10.))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap(px(3.))
                                            .child(
                                                div()
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .child(variant.id.clone()),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(TYPE_META))
                                                    .text_color(rgb(c.muted))
                                                    .child(format!(
                                                        "{} · {} · {} MB",
                                                        variant.adapter.as_str(),
                                                        variant.quantization.as_deref().unwrap_or("default precision"),
                                                        variant.artifact_bytes.div_ceil(1_000_000),
                                                    )),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_row()
                                                    .flex_wrap()
                                                    .items_center()
                                                    .gap(px(4.))
                                                    .child(
                                                        div()
                                                            .text_size(px(TYPE_META))
                                                            .text_color(rgb(c.muted))
                                                            .child("Languages:"),
                                                    )
                                                    .children(languages.iter().map(|language| {
                                                        div()
                                                            .px(px(6.))
                                                            .py(px(2.))
                                                            .bg(rgb(c.selected))
                                                            .text_size(px(TYPE_MICRO))
                                                            .child(language.clone())
                                                    }))
                                                    .child(
                                                        div()
                                                            .ml(px(5.))
                                                            .text_size(px(TYPE_MICRO))
                                                            .text_color(rgb(c.muted))
                                                            .child(if downloaded {
                                                                "Downloaded"
                                                            } else {
                                                                "Downloads on first run"
                                                            }),
                                                    ),
                                            ),
                                    )
                                    .when(selectable, |this| {
                                        this.child(
                                            div()
                                                .id(format!("run-model-select-{}", variant.id))
                                                .px(px(10.))
                                                .py(px(6.))
                                                .bg(rgb(if selected { c.selected } else { c.blue }))
                                                .text_color(rgb(if selected { c.ink } else { c.on_accent }))
                                                .cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| {
                                                    style.border_2().border_color(rgb(c.blue))
                                                })
                                                .aria_label(if selected {
                                                    format!("{} is selected for this project", variant.id)
                                                } else {
                                                    format!("Select {} for this project", variant.id)
                                                })
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.select_project_model(&model_id, cx);
                                                }))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.select_project_model(&keyboard_model_id, cx);
                                                    }
                                                }))
                                                .child(if selected { "Selected" } else { "Use model" }),
                                        )
                                    })
                                    .when(!selectable, |this| {
                                        this.child(
                                            div()
                                                .text_size(px(TYPE_META))
                                                .text_color(rgb(c.muted))
                                                .child(if !runtime_ready {
                                                    "Runtime unavailable"
                                                } else if !device_ok {
                                                    "Backend unavailable"
                                                } else if !language_ok {
                                                    "Language unsupported"
                                                } else {
                                                    "Translation unsupported"
                                                }),
                                        )
                                    })
                            }))
                            .when(!tinyasr_variants.is_empty(), |this| {
                                this.child(self.render_tinyasr_model_picker(
                                    &tinyasr_variants,
                                    selected_model_id.as_deref(),
                                    preferred_tinyasr_id.as_deref(),
                                    model_language.as_deref(),
                                    translate,
                                    &device_compatible_model_ids,
                                    &catalog_runtimes,
                                    c,
                                    cx,
                                ))
                            })
                        }),
                )
            })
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
                                "Start a run with the selected project model or choose a local model file"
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
                                "Run active".to_owned()
                            } else if self
                                .effective_config
                                .as_ref()
                                .is_some_and(|config| config.model.runtime == Runtime::Http)
                            {
                                format!("Start remote run · {} files", self.run_source_selection.len())
                            } else {
                                format!("Start run · {} files", self.run_source_selection.len())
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
                let source_label = self.snapshot.as_ref()
                    .and_then(|snapshot| source_for_run(&snapshot.sources, &detail.run.source_digest))
                    .map(|source| source.original_name.clone())
                    .unwrap_or_else(|| "Source file is no longer in this project".to_owned());
                let run_id = detail.run.id.as_str().to_owned();
                let keyboard_run_id = run_id.clone();
                this.child(
                    div()
                        .id("run-inspector-source")
                        .p(px(12.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.blue))
                        .child(div().text_size(px(TYPE_META)).text_color(rgb(c.muted)).child("Audio processed by this run"))
                        .child(div().mt(px(4.)).font_weight(FontWeight::SEMIBOLD).child(source_label)),
                )
                .child(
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
                        .child(format!("{done} / {total} chunks · {failed} failed"))
                        .when_some(batch_progress, |this, progress| this.child(progress)),
                )
            })
            .when_some(resumable_run, |this, (run_id, state, failed, engine_id)| {
                let click_run_id = run_id.clone();
                let keyboard_run_id = run_id.clone();
                let remote = run_uses_http_asr(Runtime::Auto, engine_id.as_deref());
                let action_label = if state == "running" {
                    if remote {
                        "Recover interrupted run · remote"
                    } else {
                        "Recover interrupted run · choose model"
                    }
                } else if remote && failed > 0 {
                    "Retry failed chunks for this file · remote"
                } else if remote {
                    "Resume this file run · remote"
                } else if failed > 0 {
                    "Retry failed chunks for this file · choose model"
                } else {
                    "Resume this file run · choose model"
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
                                .child(if state == "running" {
                                    "A persisted run is available to recover after an interruption."
                                } else {
                                    "Latest resumable run:"
                                }),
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
                let source_name = self.snapshot.as_ref()
                    .and_then(|snapshot| source_for_run(&snapshot.sources, &run.source_digest))
                    .map(|source| source.original_name.as_str())
                    .unwrap_or("Source file missing");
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
                    .child(div().mt(px(4.)).font_weight(FontWeight::MEDIUM).child(format!("Audio file · {source_name}")))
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

    #[allow(clippy::too_many_arguments)]
    fn render_tinyasr_model_picker(
        &self,
        variants: &[ModelVariant],
        selected_model_id: Option<&str>,
        preferred_model_id: Option<&str>,
        language: Option<&str>,
        translate: bool,
        device_compatible_model_ids: &HashSet<String>,
        runtimes: &[lecturetron_models::RuntimeCapability],
        c: Palette,
        cx: &mut Context<Workspace>,
    ) -> impl IntoElement {
        let runtime_ready = runtimes
            .iter()
            .any(|runtime| runtime.adapter == ModelAdapter::TinyAsr && runtime.build_enabled);
        let selected_variant = selected_model_id
            .and_then(|id| variants.iter().find(|variant| variant.id == id))
            .or_else(|| {
                preferred_model_id.and_then(|id| variants.iter().find(|variant| variant.id == id))
            });
        let selected_label = selected_variant.map_or_else(
            || "No TinyASR package selected".to_owned(),
            |variant| format!("{} · {}", variant.id, language_summary(variant)),
        );
        let detected_language = language
            .filter(|value| !value.trim().is_empty())
            .map(language_label)
            .unwrap_or_else(|| "Persian (default profile)".to_owned());
        let use_detected_id = preferred_model_id.map(str::to_owned);
        div()
            .id("run-tinyasr-model-card")
            .p(px(12.))
            .mt(px(8.))
            .border_1()
            .border_color(rgb(
                if selected_model_id
                    .is_some_and(|id| variants.iter().any(|variant| variant.id == id))
                {
                    c.blue
                } else {
                    c.line
                },
            ))
            .bg(rgb(c.paper))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("TinyASR"))
                    .child(
                        div()
                            .px(px(7.))
                            .py(px(3.))
                            .border_1()
                            .border_color(rgb(c.teal))
                            .text_color(rgb(c.teal))
                            .text_size(px(TYPE_MICRO))
                            .child("CPU only"),
                    ),
            )
            .child(
                div()
                    .mt(px(5.))
                    .text_size(px(TYPE_META))
                    .text_color(rgb(c.muted))
                    .child(format!(
                        "Detected project language: {detected_language} · package: {selected_label}"
                    )),
            )
            .child(
                div()
                    .mt(px(7.))
                    .text_size(px(TYPE_META))
                    .text_color(rgb(c.muted))
                    .child(if !runtime_ready {
                        "TinyASR runtime is unavailable in this build."
                    } else if translate {
                        "TinyASR does not support translation to English."
                    } else {
                        "Choose a language package; the detected package is recommended."
                    }),
            )
            .when_some(use_detected_id, |this, id| {
                let click_id = id.clone();
                let key_id = id.clone();
                let already_selected = selected_model_id == Some(id.as_str());
                this.child(
                    div()
                        .mt(px(8.))
                        .id("run-tinyasr-use-detected")
                        .px(px(10.))
                        .py(px(6.))
                        .bg(rgb(if already_selected { c.selected } else { c.blue }))
                        .text_color(rgb(if already_selected { c.ink } else { c.on_accent }))
                        .cursor_pointer()
                        .focusable()
                        .aria_label(if already_selected {
                            "Detected TinyASR language package is selected"
                        } else {
                            "Use the detected TinyASR language package"
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.select_project_model(&click_id, cx);
                        }))
                        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                            if is_activation_key(&event.keystroke.key) {
                                this.select_project_model(&key_id, cx);
                            }
                        }))
                        .child(if already_selected {
                            "Detected package selected"
                        } else {
                            "Use detected package"
                        }),
                )
            })
            .children(variants.iter().map(|variant| {
                let variant_id = variant.id.clone();
                let keyboard_variant_id = variant_id.clone();
                let selected = selected_model_id == Some(variant.id.as_str());
                let recommended = preferred_model_id == Some(variant.id.as_str());
                let language_ok = supports_language(variant, language);
                let selectable = runtime_ready
                    && !translate
                    && device_compatible_model_ids.contains(&variant.id)
                    && language_ok;
                div()
                    .id(format!("run-tinyasr-variant-{}", variant.id))
                    .mt(px(6.))
                    .p(px(8.))
                    .border_1()
                    .border_color(rgb(if selected { c.blue } else { c.line }))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(variant.id.clone()),
                            )
                            .child(
                                div()
                                    .text_size(px(TYPE_META))
                                    .text_color(rgb(c.muted))
                                    .child(format!(
                                        "{} · {} MB{}",
                                        language_labels(variant).join(", "),
                                        variant.artifact_bytes.div_ceil(1_000_000),
                                        if recommended { " · recommended" } else { "" },
                                    )),
                            ),
                    )
                    .child(if selectable {
                        div()
                            .id(format!("run-tinyasr-select-{}", variant.id))
                            .px(px(9.))
                            .py(px(5.))
                            .bg(rgb(if selected { c.selected } else { c.blue }))
                            .text_color(rgb(if selected { c.ink } else { c.on_accent }))
                            .cursor_pointer()
                            .focusable()
                            .aria_label(if selected {
                                format!("{} TinyASR package is selected", variant.id)
                            } else {
                                format!("Select TinyASR package {}", variant.id)
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.select_project_model(&variant_id, cx);
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.select_project_model(&keyboard_variant_id, cx);
                                }
                            }))
                            .child(if selected { "Selected" } else { "Use package" })
                            .into_any_element()
                    } else {
                        div()
                            .text_size(px(TYPE_META))
                            .text_color(rgb(c.muted))
                            .child(if !runtime_ready {
                                "Runtime unavailable"
                            } else if translate {
                                "Translation unsupported"
                            } else if !language_ok {
                                "Language mismatch"
                            } else {
                                "CPU required"
                            })
                            .into_any_element()
                    })
            }))
    }
}

#[cfg(test)]
mod tests {
    use super::persisted_run_is_recoverable;

    #[test]
    fn persisted_running_run_is_recoverable_only_after_local_worker_stops() {
        assert!(persisted_run_is_recoverable("running", false));
        assert!(!persisted_run_is_recoverable("running", true));
        assert!(persisted_run_is_recoverable("failed", true));
        assert!(persisted_run_is_recoverable("paused", true));
        assert!(persisted_run_is_recoverable("cancelled", true));
        assert!(!persisted_run_is_recoverable("complete", false));
    }
}
