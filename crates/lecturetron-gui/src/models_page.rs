use super::*;

impl Workspace {
    pub(super) fn models_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let config = self.effective_config.as_ref();
        let selected_id = config.and_then(|config| config.model.model_id.as_deref());
        let language = config.and_then(|config| config.model.language.as_deref());
        let translate = config.is_some_and(|config| {
            config.model.task == lecturetron_config::Task::TranslateToEnglish
        });
        let Some(catalog) = self.model_catalog.as_ref() else {
            return self
                .placeholder_page(c, "Models Hub", "The model catalog is loading.")
                .into_any_element();
        };
        let variants = catalog.variants.clone();
        div()
            .id("models-hub-scroll")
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
                    .child("Models Hub"),
            )
            .child(div().text_color(rgb(c.muted)).child(
                "Choose the model this project will use. Pinned catalog checksums are verified before a run starts; when a source has no published checksum, LectureTron records the downloaded file digest instead.",
            ))
            .when(self.selected.is_some() && selected_id.is_some() && !self.run_active, |this| {
                this.child(
                    div()
                        .id("models-hub-start-run")
                        .w(px(240.))
                        .px(px(12.))
                        .py(px(9.))
                        .bg(rgb(c.blue))
                        .text_color(rgb(c.on_accent))
                        .cursor_pointer()
                        .focusable()
                        .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                        .aria_label("Start a run with the selected project model")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.pick_model_and_start_run(None, None, cx);
                        }))
                        .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                            if is_activation_key(&event.keystroke.key) {
                                this.pick_model_and_start_run(None, None, cx);
                            }
                        }))
                        .child("Start run with selected model"),
                )
            })
            .when(self.selected.is_none(), |this| {
                this.child(section_card(
                    "Select a project",
                    "You can browse and download models now. Select a project to save a model choice and start a run.",
                    c,
                ))
            })
            .when_some(self.model_fetch_status.as_ref(), |this, status| {
                this.child(
                    div()
                        .p(px(12.))
                        .bg(rgb(c.selected))
                        .border_1()
                        .border_color(rgb(c.blue))
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .child(status.clone())
                        .when(self.model_fetch_active, |this| {
                            this.child(
                                div()
                                    .id("cancel-model-download")
                                    .ml(px(12.))
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .aria_label("Cancel model download")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.cancel_model_fetch(cx);
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.cancel_model_fetch(cx);
                                        }
                                    }))
                                    .child("Cancel download"),
                            )
                        }),
                )
            })
            .children(variants.iter().map(|variant| {
                let variant_id = variant.id.clone();
                let keyboard_variant_id = variant.id.clone();
                let is_selected = selected_id == Some(variant.id.as_str());
                let runtime = catalog
                    .runtimes
                    .iter()
                    .find(|runtime| runtime.adapter == variant.adapter);
                let runtime_ready = runtime.is_some_and(|runtime| runtime.build_enabled);
                let language_ok = supports_language(variant, language);
                let task_ok = supports_requested_task(variant, translate);
                let usable = runtime_ready && language_ok && task_ok;
                let local_path = PathBuf::from("models")
                    .join(&variant.id)
                    .join(&variant.file_name);
                let installed = local_path.is_file();
                let memory_fit = self.diagnostics.as_ref().map_or_else(
                    || "VRAM fit unknown".to_owned(),
                    |diagnostics| {
                        model_memory_status(
                            variant,
                            &diagnostics.devices,
                            config.and_then(|config| config.model.max_vram_gb),
                        )
                    },
                );
                let details = format!(
                    "{} · {} · {} MB · {} · {} · {} · {} · {}",
                    variant.adapter.as_str(),
                    variant.quantization.as_deref().unwrap_or("default precision"),
                    variant.artifact_bytes.div_ceil(1_000_000),
                    if runtime_ready { "runtime available" } else { "runtime unavailable in this build" },
                    if language_ok { "language ready" } else { "language mismatch" },
                    memory_fit,
                    variant.license.as_deref().unwrap_or("license not listed"),
                    if variant.source_sha256.is_some() {
                        "pinned SHA-256"
                    } else {
                        "no pinned SHA-256"
                    },
                );
                let select_id = variant.id.clone();
                let select_key_id = variant.id.clone();
                div()
                    .p(px(14.))
                    .bg(rgb(if is_selected { c.selected } else { c.white }))
                    .border_1()
                    .border_color(rgb(if is_selected { c.blue } else { c.line }))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(TYPE_BODY))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(variant.id.clone()),
                            )
                            .child(
                                div()
                                    .px(px(8.))
                                    .py(px(3.))
                                    .border_1()
                                    .border_color(rgb(if is_selected || installed { c.teal } else { c.blue }))
                                    .text_color(rgb(if is_selected || installed { c.teal } else { c.blue }))
                                    .text_size(px(TYPE_MICRO))
                                    .child(if is_selected { "Selected for project" } else if installed { "Local artifact found" } else { "Available to download" }),
                            ),
                    )
                    .child(div().mt(px(6.)).text_color(rgb(c.muted)).child(details))
                    .child(
                        div()
                            .mt(px(5.))
                            .text_size(px(TYPE_META))
                            .text_color(rgb(c.muted))
                            .child(format!(
                                "{} · {:?} qualification · {:?} · {} timing · languages {}",
                                variant.maker,
                                variant.qualification,
                                variant.artifact_format,
                                if variant.word_timing { "word" } else { "segment" },
                                if variant.language_tags.is_empty() { "runtime detected".to_owned() } else { variant.language_tags.join(", ") },
                            )),
                    )
                    .child(
                        div()
                            .mt(px(10.))
                            .flex()
                            .flex_row()
                            .gap(px(8.))
                            .when(self.selected.is_some() && usable, |this| {
                                this.child(
                                    div()
                                        .id(format!("hub-select-{}", variant.id))
                                        .px(px(11.))
                                        .py(px(7.))
                                        .border_1()
                                        .border_color(rgb(c.blue))
                                        .cursor_pointer()
                                        .focusable()
                                        .aria_label(format!("Use {} for this project", variant.id))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.select_project_model(&select_id, cx);
                                        }))
                                        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.select_project_model(&select_key_id, cx);
                                            }
                                        }))
                                        .child(if is_selected { "Selected" } else { "Use for project" }),
                                )
                            })
                            .when(runtime_ready && usable && !self.model_fetch_active, |this| {
                                this.child(
                                    div()
                                        .id(format!("hub-download-{}", variant.id))
                                        .px(px(11.))
                                        .py(px(7.))
                                        .bg(rgb(c.blue))
                                        .text_color(rgb(c.on_accent))
                                        .cursor_pointer()
                                        .focusable()
                                        .aria_label(format!("Verify or download {}", variant.id))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.fetch_model(variant_id.clone(), cx);
                                        }))
                                        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.fetch_model(keyboard_variant_id.clone(), cx);
                                            }
                                        }))
                                        .child(if installed { "Verify model" } else { "Download model" }),
                                )
                            })
                    )
            }))
            .into_any_element()
    }
}
