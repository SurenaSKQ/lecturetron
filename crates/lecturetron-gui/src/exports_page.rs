use super::*;

impl Workspace {
    fn export_revision_for_source(&self, source_id: &str) -> Option<String> {
        let source = self
            .snapshot
            .as_ref()?
            .sources
            .iter()
            .find(|source| source.id.as_str() == source_id)?;
        let engine_revision = self.revisions.iter().find(|revision| {
            revision.status == "engine"
                && revision.source_run_id.as_ref().is_some_and(|run_id| {
                    self.runs
                        .iter()
                        .any(|run| run.id == *run_id && run.source_digest == source.digest)
                })
        })?;
        self.revisions
            .iter()
            .filter(|revision| {
                revision.id == engine_revision.id
                    || revision.source_revision_id.as_ref() == Some(&engine_revision.id)
            })
            .max_by_key(|revision| {
                (
                    revision.created_at,
                    revision.status != "engine",
                    revision.id.as_str(),
                )
            })
            .map(|revision| revision.id.as_str().to_owned())
    }

    fn toggle_export_source(&mut self, source_id: &str, cx: &mut Context<Self>) {
        let mut selected = self.export_source_selection.clone().unwrap_or_else(|| {
            self.snapshot
                .as_ref()
                .into_iter()
                .flat_map(|snapshot| snapshot.sources.iter())
                .filter(|source| {
                    self.export_revision_for_source(source.id.as_str())
                        .is_some()
                })
                .map(|source| source.id.as_str().to_owned())
                .collect()
        });
        if !selected.remove(source_id) {
            selected.insert(source_id.to_owned());
        }
        self.export_source_selection = Some(selected);
        cx.notify();
    }

    pub(super) fn exports_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(project_path) = self.selected.clone() else {
            return self
                .placeholder_page(
                    c,
                    "Export center",
                    "Choose a project to export its transcript.",
                )
                .into_any_element();
        };
        let formats = [
            (ExportFormat::Text, "TXT", 0),
            (ExportFormat::Srt, "SRT", 1),
            (ExportFormat::Vtt, "VTT", 2),
            (ExportFormat::Json, "JSON", 3),
            (ExportFormat::Markdown, "Markdown", 4),
            (ExportFormat::Docx, "DOCX", 5),
        ];
        let eligible_sources: Vec<_> = self
            .snapshot
            .as_ref()
            .into_iter()
            .flat_map(|snapshot| snapshot.sources.iter())
            .filter_map(|source| {
                self.export_revision_for_source(source.id.as_str())
                    .map(|revision_id| (source, revision_id))
            })
            .collect();
        let selected_source_ids: HashSet<String> =
            self.export_source_selection.clone().unwrap_or_else(|| {
                eligible_sources
                    .iter()
                    .map(|(source, _)| source.id.as_str().to_owned())
                    .collect()
            });
        let revision_ids: Vec<String> = eligible_sources
            .iter()
            .filter(|(source, _)| selected_source_ids.contains(source.id.as_str()))
            .map(|(_, revision_id)| revision_id.clone())
            .collect();
        let export_directory = self
            .export_output_dir
            .clone()
            .unwrap_or_else(|| project_path.join("exports"));
        let export_project_path = project_path.clone();
        let range_ms = self.selected_range_ms();
        let export_active = self.export_active;
        let can_export = can_start_export(
            export_active,
            !revision_ids.is_empty(),
            self.export_formats.iter().any(|enabled| *enabled),
        );
        let click_revision_ids = revision_ids.clone();
        let key_revision_ids = revision_ids.clone();
        let click_project_path = export_project_path.clone();
        let key_project_path = export_project_path.clone();
        let click_output_dir = export_directory.clone();
        let key_output_dir = export_directory.clone();
        let click_captions = self
            .project_config
            .as_ref()
            .map(|config| config.export.clone())
            .unwrap_or_default();
        let key_captions = click_captions.clone();
        div()
            .id("exports-workspace")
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
                    .child("Export center"),
            )
            .child(
                div()
                    .text_color(rgb(c.muted))
                    .child("Export a saved transcript revision and keep each generated job in project history."),
            )
            .child(
                div()
                    .p(px(16.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("Audio files to include"))
                    .child(div().text_size(px(TYPE_META)).text_color(rgb(c.muted)).child(
                        "Selected files are combined in list order. Each uses its latest saved transcript revision.",
                    ))
                    .when(eligible_sources.is_empty(), |this| {
                        this.child(div().text_color(rgb(c.muted)).child("No audio files have a transcript revision yet."))
                    })
                    .children(eligible_sources.iter().map(|(source, revision_id)| {
                        let source_id = source.id.as_str().to_owned();
                        let key_source_id = source_id.clone();
                        let selected = selected_source_ids.contains(&source_id);
                        let revision_name = self.revisions.iter()
                            .find(|revision| revision.id.as_str() == revision_id)
                            .map(|revision| revision.name.as_str())
                            .unwrap_or("Transcript");
                        div()
                            .id(format!("export-source-{source_id}"))
                            .flex()
                            .flex_row()
                            .justify_between()
                            .items_center()
                            .gap(px(10.))
                            .px(px(10.))
                            .py(px(8.))
                            .bg(rgb(if selected { c.selected } else { c.white }))
                            .border_1()
                            .border_color(rgb(if selected { c.blue } else { c.line }))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!("{} audio file, {}", source.original_name, if selected { "included" } else { "excluded" }))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.toggle_export_source(&source_id, cx);
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.toggle_export_source(&key_source_id, cx);
                                }
                            }))
                            .child(format!("{} {}", if selected { "☑" } else { "☐" }, source.original_name))
                            .child(div().text_size(px(TYPE_MICRO)).text_color(rgb(c.muted)).child(revision_name.to_owned()))
                    }))
                    .child(div().text_size(px(TYPE_META)).text_color(rgb(c.muted)).child(format!(
                        "{} of {} files selected",
                        selected_source_ids.len(), eligible_sources.len()
                    ))),
            )
            .when_some(self.export_status.as_ref(), |this, status| {
                this.child(
                    div()
                        .px(px(10.))
                        .py(px(8.))
                        .bg(rgb(if export_active { c.selected } else { c.warn_bg }))
                        .border_1()
                        .border_color(rgb(if export_active { c.blue } else { c.line }))
                        .child(status.clone()),
                )
            })
            .child(
                div()
                    .p(px(16.))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .mt(px(6.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("Formats"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(8.))
                            .children(formats.into_iter().map(|(_, label, index)| {
                                let enabled = self.export_formats[index];
                                div()
                                    .id(format!("export-format-{label}"))
                                    .px(px(12.))
                                    .py(px(7.))
                                    .border_1()
                                    .border_color(rgb(if enabled { c.blue } else { c.line }))
                                    .bg(rgb(if enabled { c.selected } else { c.white }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!(
                                        "{} export format, {}",
                                        label,
                                        if enabled { "selected" } else { "not selected" }
                                    ))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.export_formats[index] = !this.export_formats[index];
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                            this.export_formats[index] = !this.export_formats[index];
                                            cx.notify();
                                        }
                                    }))
                                    .child(label)
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(SPACE_CONTROL))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .text_size(px(TYPE_META))
                                    .text_color(rgb(c.muted))
                                    .child(format!("Output folder: {}", export_directory.display())),
                            )
                            .child(
                                div()
                                    .id("choose-export-folder")
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .aria_label("Choose export output folder")
                                    .when(!export_active, |this| {
                                        this.cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.pick_export_output_dir(cx);
                                            }))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.pick_export_output_dir(cx);
                                                }
                                            }))
                                    })
                                    .child("Browse…"),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(TYPE_META))
                            .text_color(rgb(c.muted))
                            .child(range_ms.map_or_else(
                                || "Range: full transcript".to_owned(),
                                |(start, end)| format!(
                                    "Range: {} – {}",
                                    format_timestamp(start as f64 / 1000.0),
                                    format_timestamp(end as f64 / 1000.0)
                                ),
                            )),
                    )
                    .child(
                        div()
                            .id("export-selected-revision")
                            .debug_selector(|| "export-selected-revision".to_owned())
                            .mt(px(4.))
                            .px(px(12.))
                            .py(px(8.))
                            .bg(rgb(if can_export { c.blue } else { c.line }))
                            .text_color(rgb(c.white))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Export selected transcript revision")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.perform_export(
                                    &click_project_path,
                                    &click_output_dir,
                                    &click_revision_ids,
                                    range_ms,
                                    click_captions.clone(),
                                    cx,
                                );
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.perform_export(
                                        &key_project_path,
                                        &key_output_dir,
                                        &key_revision_ids,
                                        range_ms,
                                        key_captions.clone(),
                                        cx,
                                    );
                                }
                            }))
                            .child("Export revision"),
                    ),
            )
            .child(
                div()
                    .mt(px(4.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Export history"),
            )
            .when(self.exports.is_empty(), |this| {
                this.child(div().text_color(rgb(c.muted)).child("No exports yet."))
            })
            .children(self.exports.iter().map(|export| {
                let project_path = project_path.clone();
                let export_id = export.id.as_str().to_owned();
                let reveal_target = export_action_path(&export.files, &export.output_dir);
                let copy_path = reveal_target.display().to_string();
                let keyboard_copy_path = copy_path.clone();
                let key_reveal_target = reveal_target.clone();
                let reexport_project_path = project_path.clone();
                let reexport_id = export_id.clone();
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .gap(px(12.))
                    .p(px(12.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(px(SPACE_TIGHT))
                            .child(format!("{} · {}", export.state, export.formats.join(", ")))
                            .child(div().text_size(px(TYPE_MICRO)).text_color(rgb(c.muted)).child(format!(
                                "Revision {} · {} file(s) · {}",
                                export.revision_id.as_str(),
                                export.files.len(),
                                export.output_dir
                            )))
                            .child(div().text_size(px(TYPE_MICRO)).text_color(rgb(c.muted)).child(format!(
                                "{} · {}",
                                export_range_summary(export.start_ms, export.end_ms),
                                export_caption_summary(&export.settings_json)
                            )))
                            .when_some(export.error.as_ref(), |this, error| {
                                this.child(div().text_color(rgb(c.teal)).child(error.clone()))
                            }),
                    )
                    .child(
                        div()
                            .id(format!("copy-export-path-{}", export.id.as_str()))
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!("Copy export path for job {}", export.id.as_str()))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(copy_path.clone()));
                                this.export_status = Some("Export path copied to clipboard.".to_owned());
                                cx.notify();
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    cx.write_to_clipboard(ClipboardItem::new_string(
                                        keyboard_copy_path.clone(),
                                    ));
                                    this.export_status =
                                        Some("Export path copied to clipboard.".to_owned());
                                    cx.notify();
                                }
                            }))
                            .child("Copy path"),
                    )
                    .child(
                        div()
                            .id(format!("reveal-export-{}", export.id.as_str()))
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!("Reveal export {} in file explorer", export.id.as_str()))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Err(error) = reveal_path(&reveal_target) {
                                    this.error = Some(format!("Could not reveal export path: {error}"));
                                    cx.notify();
                                }
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space")
                                    && let Err(error) = reveal_path(&key_reveal_target)
                                {
                                    this.error = Some(format!("Could not reveal export path: {error}"));
                                    cx.notify();
                                }
                            }))
                            .child("Reveal file"),
                    )
                    .child(
                        div()
                            .id(format!("reexport-{}", export.id.as_str()))
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!("Re-export job {}", export.id.as_str()))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.start_reexport(&project_path, &export_id, cx);
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.start_reexport(&reexport_project_path, &reexport_id, cx);
                                }
                            }))
                            .child("Re-export"),
                    )
            }))
            .into_any_element()
    }

    fn perform_export(
        &mut self,
        project_path: &std::path::Path,
        output_dir: &std::path::Path,
        revision_ids: &[String],
        range_ms: Option<(i64, i64)>,
        captions: ExportSettings,
        cx: &mut Context<Self>,
    ) {
        let Some(revision_id) = revision_ids.first() else {
            self.error =
                Some("Create or import a transcript revision before exporting.".to_owned());
            cx.notify();
            return;
        };
        if self.export_active {
            return;
        }
        let formats: Vec<_> = [
            ExportFormat::Text,
            ExportFormat::Srt,
            ExportFormat::Vtt,
            ExportFormat::Json,
            ExportFormat::Markdown,
            ExportFormat::Docx,
        ]
        .into_iter()
        .zip(self.export_formats)
        .filter_map(|(format, enabled)| enabled.then_some(format))
        .collect();
        if formats.is_empty() {
            self.error = Some("Select at least one export format.".to_owned());
            cx.notify();
            return;
        }
        let project_path = project_path.to_owned();
        let output_dir = output_dir.to_owned();
        let revision_id = revision_id.clone();
        let revision_ids = revision_ids.to_vec();
        self.export_active = true;
        self.export_status = Some("Writing transcript files…".to_owned());
        self.error = None;
        let status_project_path = project_path.clone();
        cx.notify();
        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_spawn(async move {
                    let execution = export_revisions(
                        ExportRequest {
                            project_path: &project_path,
                            revision_id: &revision_id,
                            output_dir: &output_dir,
                            formats: &formats,
                            range_ms,
                            captions,
                        },
                        &revision_ids,
                    )
                    .map_err(|error| format!("Export failed: {error}"))?;
                    let exports = export_history(&project_path).map_err(|error| {
                        format!("Export completed but history refresh failed: {error}")
                    })?;
                    Ok::<_, String>((exports, execution.files.len(), execution.segment_count))
                })
                .await;
            this.update(cx, |workspace, cx| {
                workspace.export_active = false;
                if workspace.selected.as_ref() != Some(&status_project_path) {
                    cx.notify();
                    return;
                }
                match outcome {
                    Ok((exports, file_count, segment_count)) => {
                        workspace.exports = exports;
                        workspace.export_status = Some(format!(
                            "Export complete · {file_count} file(s) · {segment_count} segment(s)"
                        ));
                    }
                    Err(error) => workspace.export_status = Some(error),
                }
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }

    fn start_reexport(&mut self, project_path: &Path, export_id: &str, cx: &mut Context<Self>) {
        if self.export_active {
            return;
        }
        let project_path = project_path.to_owned();
        let export_id = export_id.to_owned();
        self.export_active = true;
        self.export_status = Some("Re-exporting saved job…".to_owned());
        self.error = None;
        let status_project_path = project_path.clone();
        cx.notify();
        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_spawn(async move {
                    let execution = reexport(&project_path, &export_id)
                        .map_err(|error| format!("Could not repeat export: {error}"))?;
                    let exports = export_history(&project_path).map_err(|error| {
                        format!("Export completed but history refresh failed: {error}")
                    })?;
                    Ok::<_, String>((exports, execution.files.len(), execution.segment_count))
                })
                .await;
            this.update(cx, |workspace, cx| {
                workspace.export_active = false;
                if workspace.selected.as_ref() != Some(&status_project_path) {
                    cx.notify();
                    return;
                }
                match outcome {
                    Ok((exports, file_count, segment_count)) => {
                        workspace.exports = exports;
                        workspace.export_status = Some(format!(
                            "Re-export complete · {file_count} file(s) · {segment_count} segment(s)"
                        ));
                    }
                    Err(error) => workspace.export_status = Some(error),
                }
                cx.notify();
            })?;
            Ok::<(), gpui::private::anyhow::Error>(())
        })
        .detach_and_log_err(cx);
    }
}

pub(super) fn export_caption_summary(settings_json: &str) -> String {
    let Some(captions) = serde_json::from_str::<serde_json::Value>(settings_json)
        .ok()
        .and_then(|value| value.get("captions").cloned())
    else {
        return "Caption settings not recorded".to_owned();
    };
    let width = captions
        .get("max_chars_per_line")
        .and_then(serde_json::Value::as_u64);
    let lines = captions
        .get("max_lines_per_caption")
        .and_then(serde_json::Value::as_u64);
    let duration = captions
        .get("min_caption_duration_seconds")
        .and_then(serde_json::Value::as_f64);
    match (width, lines, duration) {
        (Some(width), Some(lines), Some(duration)) => {
            format!("Captions {width} chars · {lines} lines · {duration:.1}s minimum")
        }
        _ => "Caption settings not recorded".to_owned(),
    }
}

pub(super) fn export_range_summary(start_ms: Option<i64>, end_ms: Option<i64>) -> String {
    match (start_ms, end_ms) {
        (Some(start), Some(end)) => format!(
            "Range {}–{}",
            format_timestamp(start as f64 / 1000.0),
            format_timestamp(end as f64 / 1000.0)
        ),
        (None, None) => "Full transcript".to_owned(),
        _ => "Range unavailable".to_owned(),
    }
}
