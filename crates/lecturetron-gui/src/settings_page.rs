use super::*;

impl Workspace {
    pub(super) fn settings_page(
        &mut self,
        c: Palette,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let Some(project_path) = self.selected.clone() else {
            return self
                .placeholder_page(
                    c,
                    "Settings and diagnostics",
                    "Choose a project to inspect its settings.",
                )
                .into_any_element();
        };
        let Some(diagnostics) = self.diagnostics.as_ref() else {
            return self
                .placeholder_page(
                    c,
                    "Machine diagnostics",
                    "Diagnostics are not available yet.",
                )
                .into_any_element();
        };
        let Some(config) = self.effective_config.as_ref() else {
            return self
                .placeholder_page(
                    c,
                    "Effective configuration",
                    "The saved project configuration could not be resolved.",
                )
                .into_any_element();
        };
        if self.remote_settings_project.as_ref() != Some(&project_path)
            && let Some(saved) = self.project_config.as_ref()
        {
            self.remote_model_discovery_status = None;
            self.remote_models.clear();
            let base_url = saved.model.base_url.clone();
            let model_id = saved.model.model_id.clone().unwrap_or_default();
            let api_key_env = saved.model.api_key_env.clone();
            self.http_response_format = saved.model.response_format;
            self.http_base_url_input
                .update(cx, |state, cx| state.set_value(base_url, window, cx));
            self.http_model_input
                .update(cx, |state, cx| state.set_value(model_id, window, cx));
            self.http_api_key_env_input
                .update(cx, |state, cx| state.set_value(api_key_env, window, cx));
            self.remote_settings_project = Some(project_path.clone());
        }
        let mut devices = diagnostics.devices.clone();
        sort_diagnostic_devices(&mut devices, self.diagnostic_sort);
        let device_compatible_model_ids: Vec<_> = model_variants_for_device(&config.model.device)
            .into_iter()
            .map(|variant| variant.id)
            .collect();
        let translate_to_english =
            config.model.task == lecturetron_config::Task::TranslateToEnglish;
        let compatible_model_ids: Vec<_> = model_variants_for_request(
            &config.model.device,
            config.model.language.as_deref(),
            translate_to_english,
        )
        .into_iter()
        .map(|variant| variant.id)
        .collect();
        let model_name = config.model.model_id.as_deref().unwrap_or("Automatic");
        let selected_variant = self.model_catalog.as_ref().and_then(|catalog| {
            config.model.model_id.as_deref().and_then(|model_id| {
                catalog
                    .variants
                    .iter()
                    .find(|variant| variant.id == model_id)
            })
        });
        let selected_adapter = selected_variant.map(|variant| variant.adapter);
        let word_timing_support = selected_variant.map(|variant| variant.word_timing);
        let unsupported_settings = unsupported_configured_settings(config, selected_adapter);
        let memory_recommendation = measured_model_budget_recommendation(
            config.model.runtime,
            self.model_catalog.as_ref(),
            &compatible_model_ids,
            &diagnostics.devices,
            config.model.max_vram_gb,
        );
        let device_name = format!("{:?}", config.model.device);
        let profile_name = self
            .selected_profile
            .as_deref()
            .unwrap_or("Project defaults");
        let global_defaults = self.global_defaults.as_ref();
        let editing_enabled = self.selected_profile.is_none();
        let mut device_choices = vec![DevicePreference::Auto, DevicePreference::Cpu];
        if self.model_catalog.as_ref().is_some_and(|catalog| {
            catalog.runtimes.iter().any(|runtime| {
                runtime.build_enabled
                    && runtime
                        .compute_apis
                        .iter()
                        .any(|api| api.to_ascii_lowercase().contains("vulkan"))
            })
        }) {
            device_choices.push(DevicePreference::Vulkan { adapter_id: None });
        }
        if self.model_catalog.as_ref().is_some_and(|catalog| {
            catalog.runtimes.iter().any(|runtime| {
                runtime.build_enabled
                    && runtime
                        .compute_apis
                        .iter()
                        .any(|api| api.to_ascii_lowercase().contains("cuda"))
            })
        }) {
            device_choices.push(DevicePreference::Cuda { device_index: 0 });
        }
        div()
            .id("settings-workspace")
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
                    .child("Settings and diagnostics"),
            )
            .child(
                div()
                    .text_color(rgb(c.muted))
                    .child("Project overrides are loaded from this project. Select a profile to preview the configuration for the next run."),
            )
            .child(
                div()
                    .p(px(14.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("Profile preview"))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .gap(px(8.))
                            .mt(px(8.))
                            .children(self.profiles.iter().map(|profile| {
                                let name = profile.name.clone();
                                let key_name = name.clone();
                                let active = self.selected_profile.as_deref() == Some(profile.name.as_str());
                                let project_path = project_path.clone();
                                let key_project_path = project_path.clone();
                                div()
                                    .id(format!("settings-profile-{}", profile.name))
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(if active { c.blue } else { c.line }))
                                    .bg(rgb(if active { c.selected } else { c.white }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!("Preview {} profile", profile.name))
                                    .on_click(cx.listener(move |this, _, _, cx| this.toggle_profile_preview(&project_path, &name, cx)))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.toggle_profile_preview(&key_project_path, &key_name, cx);
                                        }
                                    }))
                                    .child(profile.name.clone())
                            }))
                            .child({
                                let key_project_path = project_path.clone();
                                div()
                                    .id("settings-profile-default")
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(if self.selected_profile.is_none() { c.blue } else { c.line }))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label("Show project defaults and enable editing")
                                    .on_click(cx.listener(move |this, _, _, cx| this.show_project_defaults(&project_path, cx)))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.show_project_defaults(&key_project_path, cx);
                                        }
                                    }))
                                    .child("Project defaults")
                            }),
                    ),
            )
            .child(
                div()
                    .p(px(14.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("Effective configuration"))
                    .child(div().mt(px(6.)).child(format!("Profile: {profile_name}")))
                    .when_some(global_defaults, |this, global| {
                        this.child(div().mt(px(3.)).text_color(rgb(c.muted)).child(format!(
                            "Global defaults: model {} · device {:?} · chunk target {:.0}s · parallel {}",
                            global.model.model_id.as_deref().unwrap_or("automatic"),
                            global.model.device,
                            global.chunking.target_seconds,
                            global.chunking.parallel_chunks
                        )))
                    })
                    .child(div().mt(px(3.)).child(format!("Model: {model_name} · Runtime: {:?} · Device: {device_name}", config.model.runtime)))
                    .child(div().mt(px(3.)).child(format!("Quantization: {} · Precision: {:?} · VRAM budget: {}", config.model.quantization.as_deref().unwrap_or("automatic"), config.model.dtype, config.model.max_vram_gb.map(|budget| format!("{budget:.1} GB")).unwrap_or_else(|| "automatic".to_owned()))))
                    .child(div().mt(px(3.)).child(format!("Batch {} · Beam {} · Word timestamps {} · VAD filter {}", config.model.batch_size, config.model.beam_size, config.model.word_timestamps, config.model.vad_filter)))
                    .child(div().mt(px(6.)).text_color(rgb(c.muted)).child(settings_support_preview(config.model.runtime, selected_adapter, word_timing_support)))
                    .when(!unsupported_settings.is_empty(), |this| {
                        this.child(
                            div()
                                .mt(px(6.))
                                .text_color(rgb(c.amber))
                                .child(format!(
                                    "Configured values not used by this backend: {}",
                                    unsupported_settings.join(", ")
                                )),
                        )
                    })
                    .child(div().mt(px(3.)).text_color(rgb(c.muted)).child(memory_recommendation))
                    .child(div().mt(px(3.)).child(format!("Chunk target {:.0}s · max {:.0}s · parallel {} · VAD {:?}", config.chunking.target_seconds, config.chunking.max_seconds, config.chunking.parallel_chunks, config.chunking.vad_backend)))
                    .child(div().mt(px(3.)).child(format!("Denoise {} · method {:?} · loudness {:?}", config.denoise.enabled, config.denoise.method, config.denoise.loudness)))
                    .child(div().mt(px(3.)).child(format!("Persian normalization {} · digits {} · half-space {} · cache {}", config.postprocess.persian_normalize, config.postprocess.persian_digits, config.postprocess.fix_half_space, config.use_cache)))
                    .when_some(self.project_config.as_ref(), |this, project_config| {
                        let persian = project_config.postprocess.persian_normalize;
                        let word_timestamps = project_config.model.word_timestamps;
                        let chunk_target = project_config.chunking.target_seconds;
                        let parallel = project_config.chunking.parallel_chunks;
                        let selected_device = format!("{:?}", project_config.model.device);
                        let device_choices = device_choices.clone();
                        this.child(div().mt(px(12.)).font_weight(FontWeight::SEMIBOLD).child("Project overrides · saved immediately"))
                            .when(editing_enabled, |this| {
                                let key_device_choices = device_choices.clone();
                                this.child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .flex_wrap()
                                        .gap(px(7.))
                                        .mt(px(7.))
                                        .child(
                                            div()
                                                .id("setting-persian-normalization-toggle")
                                                .px(px(9.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Persian normalization")
                                                .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::PersianNormalization, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::PersianNormalization, cx);
                                                }
                                            }))
                                            .child(format!("Persian normalization: {}", if persian { "On" } else { "Off" })),
                                        )
                                        .child(
                                            div()
                                                .id("setting-word-timestamps-toggle")
                                                .px(px(9.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Word timestamps")
                                                .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::WordTimestamps, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::WordTimestamps, cx);
                                                }
                                            }))
                                            .child(format!("Word timestamps: {}", if word_timestamps { "On" } else { "Off" })),
                                        )
                                        .child(
                                            div()
                                                .id("setting-chunk-target-cycle")
                                                .px(px(9.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Chunk target")
                                                .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::ChunkTarget, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::ChunkTarget, cx);
                                                }
                                            }))
                                            .child(format!("Chunk target: {:.0}s", chunk_target)),
                                        )
                                        .child(
                                            div()
                                                .id("setting-parallelism-cycle")
                                                .px(px(9.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Parallel chunks")
                                                .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Parallelism, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Parallelism, cx);
                                                }
                                            }))
                                            .child(format!("Parallel chunks: {parallel}")),
                                        )
                                        .child(
                                            div()
                                                .id("setting-device-cycle")
                                                .px(px(9.))
                                                .py(px(6.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                                .aria_label("Device preference")
                                                .on_click(cx.listener(move |this, _, _, cx| this.activate_device_setting(&device_choices, cx)))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.activate_device_setting(&key_device_choices, cx);
                                                    }
                                                }))
                                                .child(format!("Device: {selected_device}")),
                                        ),
                                )
                            })
                            .when(!editing_enabled, |this| {
                                this.child(div().mt(px(5.)).text_color(rgb(c.muted)).child("Select Project defaults to edit saved overrides; named profiles stay as previews."))
                            })
                    }),
            )
            .when_some(self.project_config.as_ref(), |this, project_config| {
                let denoise_enabled = project_config.denoise.enabled;
                let denoise_method = project_config.denoise.method;
                let denoise_strength = project_config.denoise.noise_reduction_strength;
                let loudness = project_config.denoise.loudness;
                let vad_backend = project_config.chunking.vad_backend;
                let language = project_config.model.language.clone();
                let task = project_config.model.task;
                this.child(
                    div()
                        .p(px(14.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.line))
                        .child(div().font_weight(FontWeight::SEMIBOLD).child("Audio preparation"))
                        .child(div().mt(px(4.)).text_color(rgb(c.muted)).child("These project overrides apply to the next run. Prepared source audio remains unchanged."))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .flex_wrap()
                                .gap(px(7.))
                                .mt(px(8.))
                                .when(editing_enabled, |this| {
                                    this.child(
                                        div()
                                            .id("setting-denoise-method")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Denoise")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Denoise, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Denoise, cx);
                                                }
                                            }))
                                            .child(format!("Denoise: {} · {:?}", if denoise_enabled { "On" } else { "Off" }, denoise_method)),
                                    )
                                    .child(
                                        div()
                                            .id("setting-denoise-strength")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Noise reduction")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::DenoiseStrength, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::DenoiseStrength, cx);
                                                }
                                            }))
                                            .child(format!("Noise reduction: {:.0}%", denoise_strength * 100.)),
                                    )
                                    .child(
                                        div()
                                            .id("setting-loudness")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Loudness")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Loudness, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Loudness, cx);
                                                }
                                            }))
                                            .child(format!("Loudness: {loudness:?}")),
                                    )
                                    .child(
                                        div()
                                            .id("setting-vad-backend")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Chunk speech detection")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::VadBackend, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::VadBackend, cx);
                                                }
                                            }))
                                            .child(format!("Chunk speech detection: {vad_backend:?}")),
                                    )
                                })
                                .when(!editing_enabled, |this| {
                                    this.child(div().text_color(rgb(c.muted)).child("Select Project defaults to edit these values."))
                                }),
                        ),
                )
                .child(
                    div()
                        .p(px(14.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.line))
                        .child(div().font_weight(FontWeight::SEMIBOLD).child("Language and transcript processing"))
                        .child(div().mt(px(4.)).text_color(rgb(c.muted)).child("Language hints guide recognition; Persian cleanup stays explicit and reversible."))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .flex_wrap()
                                .gap(px(7.))
                                .mt(px(8.))
                                .when(editing_enabled, |this| {
                                    this.child(
                                        div()
                                            .id("setting-language-hint")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Language hint")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Language, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Language, cx);
                                                }
                                            }))
                                            .child(format!("Language hint: {}", language.as_deref().unwrap_or("Automatic"))),
                                    )
                                    .child(
                                        div()
                                            .id("setting-task")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Task")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Task, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Task, cx);
                                                }
                                            }))
                                            .child(format!("Task: {task:?}")),
                                    )
                                    .child(
                                        div()
                                            .id("setting-filler-removal")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Remove fillers")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Fillers, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Fillers, cx);
                                                }
                                            }))
                                            .child(format!("Remove fillers: {}", if project_config.postprocess.remove_fillers { "On" } else { "Off" })),
                                    )
                                    .child(
                                        div()
                                            .id("setting-repeat-collapse")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Collapse repeats")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::Repeats, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::Repeats, cx);
                                                }
                                            }))
                                            .child(format!("Collapse repeats: {}", if project_config.postprocess.collapse_repeats { "On" } else { "Off" })),
                                    )
                                    .child(
                                        div()
                                            .id("setting-persian-digits")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Persian digits")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::PersianDigits, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::PersianDigits, cx);
                                                }
                                            }))
                                            .child(format!("Persian digits: {}", if project_config.postprocess.persian_digits { "On" } else { "Off" })),
                                    )
                                    .child(
                                        div()
                                            .id("setting-half-space")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Persian half-space")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::HalfSpace, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::HalfSpace, cx);
                                                }
                                            }))
                                            .child(format!("Persian half-space: {}", if project_config.postprocess.fix_half_space { "On" } else { "Off" })),
                                    )
                                })
                                .when(!editing_enabled, |this| {
                                    this.child(div().text_color(rgb(c.muted)).child("Select Project defaults to edit these values."))
                                }),
                        ),
                )
            })
            .when_some(self.project_config.as_ref(), |this, project_config| {
                let export = project_config.export.clone();
                this.child(
                    div()
                        .p(px(14.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.line))
                        .child(div().font_weight(FontWeight::SEMIBOLD).child("Export defaults"))
                        .child(div().mt(px(4.)).text_color(rgb(c.muted)).child("Caption layout is saved with project overrides and recorded on each export."))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .flex_wrap()
                                .gap(px(7.))
                                .mt(px(8.))
                                .when(editing_enabled, |this| {
                                    this.child(
                                        div()
                                            .id("setting-caption-width")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Maximum caption characters per line")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::CaptionWidth, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::CaptionWidth, cx);
                                                }
                                            }))
                                            .child(format!("Caption width: {} characters", export.max_chars_per_line)),
                                    )
                                    .child(
                                        div()
                                            .id("setting-caption-lines")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Maximum caption lines")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::CaptionLines, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::CaptionLines, cx);
                                                }
                                            }))
                                            .child(format!("Caption lines: {}", export.max_lines_per_caption)),
                                    )
                                    .child(
                                        div()
                                            .id("setting-caption-duration")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Minimum caption duration")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::CaptionDuration, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::CaptionDuration, cx);
                                                }
                                            }))
                                            .child(format!("Minimum duration: {:.1}s", export.min_caption_duration_seconds)),
                                    )
                                    .child(
                                        div()
                                            .id("setting-caption-gap")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Gap between captions")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::CaptionGap, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::CaptionGap, cx);
                                                }
                                            }))
                                            .child(format!("Caption gap: {:.2}s", export.gap_seconds)),
                                    )
                                    .child(
                                        div()
                                            .id("setting-caption-both-ends")
                                            .px(px(9.))
                                            .py(px(6.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Caption overflow elision")
                                            .on_click(cx.listener(|this, _, _, cx| this.activate_project_setting(ProjectSettingAction::CaptionBothEnds, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.activate_project_setting(ProjectSettingAction::CaptionBothEnds, cx);
                                                }
                                            }))
                                            .child(if export.write_both_ends { "Overflow: preserve both ends" } else { "Overflow: keep full text" }),
                                    )
                                })
                                .when(!editing_enabled, |this| {
                                    this.child(div().text_color(rgb(c.muted)).child("Select Project defaults to change export settings."))
                                }),
                        ),
                )
            })
            .child(
                div()
                    .p(px(14.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("Remote ASR endpoint"))
                    .child(
                        div()
                            .mt(px(4.))
                            .text_color(rgb(c.muted))
                            .child("Connect to an OpenAI-compatible audio transcription server. The API key stays in the named environment variable."),
                    )
                    .when(editing_enabled, |this| {
                        this.child(div().mt(px(10.)).mb(px(4.)).child("Base URL"))
                            .child(Input::new(&self.http_base_url_input))
                            .child(div().mt(px(8.)).mb(px(4.)).child("Server model name"))
                            .child(Input::new(&self.http_model_input))
                            .child(div().mt(px(8.)).mb(px(4.)).child("API key environment variable (optional)"))
                            .child(Input::new(&self.http_api_key_env_input))
                            .child(
                                div()
                                    .id("toggle-http-response-format")
                                    .mt(px(8.))
                                    .px(px(9.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!(
                                        "Switch remote ASR response format; current format is {:?}",
                                        self.http_response_format
                                    ))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.toggle_http_response_format(cx)
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.toggle_http_response_format(cx);
                                        }
                                    }))
                                    .child(match self.http_response_format {
                                        ResponseFormat::Json => {
                                            "Response: JSON · use for text-only ASR models"
                                        }
                                        ResponseFormat::VerboseJson => {
                                            "Response: Verbose JSON · request timestamps when supported"
                                        }
                                    }),
                            )
                            .child(
                                div()
                                    .id("discover-remote-asr-models")
                                    .mt(px(9.))
                                    .px(px(10.))
                                    .py(px(7.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label("Check the remote ASR server and discover model names")
                                    .on_click(cx.listener(|this, _, _, cx| this.discover_remote_asr_models(cx)))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.discover_remote_asr_models(cx);
                                        }
                                    }))
                                    .child(if self.remote_model_discovery_active {
                                        "Checking server…"
                                    } else {
                                        "Check server and discover models"
                                    }),
                            )
                            .when(self.remote_model_discovery_status.is_some(), |this| {
                                this.child(
                                    div()
                                        .mt(px(6.))
                                        .text_color(rgb(c.muted))
                                        .child(self.remote_model_discovery_status.clone().unwrap_or_default()),
                                )
                            })
                            .when(!self.remote_models.is_empty(), |this| {
                                this.child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .flex_wrap()
                                        .gap(px(6.))
                                        .mt(px(6.))
                                        .children(self.remote_models.iter().map(|model| {
                                            let click_model_id = model.clone();
                                            let key_model_id = model.clone();
                                            let button_id = format!("remote-asr-model-{model}");
                                            div()
                                                .id(SharedString::from(button_id))
                                                .px(px(8.))
                                                .py(px(5.))
                                                .border_1()
                                                .border_color(rgb(c.line))
                                                .cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                                .aria_label(format!("Use remote model {model}"))
                                                .on_click(cx.listener(move |this, _, window, cx| {
                                                    this.http_model_input.update(cx, |state, cx| {
                                                        state.set_value(click_model_id.clone(), window, cx)
                                                    });
                                                    cx.notify();
                                                }))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, window, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.http_model_input.update(cx, |state, cx| {
                                                            state.set_value(key_model_id.clone(), window, cx)
                                                        });
                                                        cx.notify();
                                                    }
                                                }))
                                                .child(model.clone())
                                        })),
                                )
                            })
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .flex_wrap()
                                    .gap(px(8.))
                                    .mt(px(10.))
                                    .child(
                                        div()
                                            .id("save-remote-asr-settings")
                                            .px(px(10.))
                                            .py(px(7.))
                                            .bg(rgb(c.blue))
                                            .hover(|style| style.bg(rgb(c.blue_hover)))
                                            .text_color(rgb(c.on_accent))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Save remote ASR settings")
                                            .on_click(cx.listener(|this, _, _, cx| this.save_remote_asr_settings(false, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.save_remote_asr_settings(false, cx);
                                                }
                                            }))
                                            .child("Save remote settings"),
                                    )
                                    .child(
                                        div()
                                            .id("save-and-run-remote-asr")
                                            .px(px(10.))
                                            .py(px(7.))
                                            .border_1()
                                            .border_color(rgb(c.blue))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Save remote settings and start a run")
                                            .on_click(cx.listener(|this, _, _, cx| this.save_remote_asr_settings(true, cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.save_remote_asr_settings(true, cx);
                                                }
                                            }))
                                            .child("Save and run"),
                                    )
                                    .child(
                                        div()
                                            .id("use-local-asr-runtime")
                                            .px(px(10.))
                                            .py(px(7.))
                                            .border_1()
                                            .border_color(rgb(c.line))
                                            .cursor_pointer()
                                            .focusable()
                                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                            .aria_label("Use a local ASR runtime")
                                            .on_click(cx.listener(|this, _, _, cx| this.use_local_asr_runtime(cx)))
                                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.use_local_asr_runtime(cx);
                                                }
                                            }))
                                            .child("Use local runtime"),
                                    ),
                            )
                    })
                    .when(!editing_enabled, |this| {
                        this.child(div().mt(px(8.)).text_color(rgb(c.muted)).child("Select Project defaults to change the remote endpoint."))
                    })
                    .child(div().mt(px(8.)).text_color(rgb(c.muted)).child(format!("Effective runtime: {:?} · endpoint {} · model {}", config.model.runtime, config.model.base_url, config.model.model_id.as_deref().unwrap_or("not selected")))),
            )
            .child(
                div()
                    .p(px(14.))
                    .bg(rgb(c.white))
                    .border_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .items_center()
                            .child(div().font_weight(FontWeight::SEMIBOLD).child("Machine diagnostics"))
                            .child(
                                div()
                                    .id("diagnostic-sort")
                                    .px(px(9.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!("Sort diagnostic devices by {}", self.diagnostic_sort.next().label()))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.diagnostic_sort = this.diagnostic_sort.next();
                                        cx.notify();
                                    }))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                            this.diagnostic_sort = this.diagnostic_sort.next();
                                            cx.notify();
                                        }
                                    }))
                                    .child(format!("Sort: {}", self.diagnostic_sort.label())),
                            ),
                    )
                    .child(div().mt(px(6.)).child(format!("{} · {} · CPU inference {}", diagnostics.operating_system, diagnostics.architecture, if diagnostics.cpu_available { "available" } else { "unavailable" })))
                    .when_some(diagnostics.device_probe_error.as_ref(), |this, error| {
                        this.child(div().mt(px(4.)).text_color(rgb(c.red)).child(format!("Device probe: {error}")))
                    })
                    .when(diagnostics.devices.is_empty(), |this| {
                        this.child(div().mt(px(4.)).text_color(rgb(c.muted)).child("No GPU runtime reported a usable device."))
                    })
                    .children(devices.iter().map(|device| {
                        let memory = device.total_memory_bytes.map(|bytes| format!("{:.1} GB", bytes as f64 / 1_000_000_000.0)).unwrap_or_else(|| "memory unknown".to_owned());
                        let free_memory = device.free_memory_bytes.map(|bytes| format!("{:.1} GB free", bytes as f64 / 1_000_000_000.0)).unwrap_or_else(|| "free memory unknown".to_owned());
                        let used_memory = device.used_memory_bytes.map(|bytes| format!("{:.1} GB used", bytes as f64 / 1_000_000_000.0)).unwrap_or_else(|| "usage unknown".to_owned());
                        let remediation = device_remediation(device, self.model_catalog.as_ref());
                        div()
                            .mt(px(6.))
                            .px(px(9.))
                            .py(px(7.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .child(div().child(format!("{} · {:?} · {:?} · {} · {} · {} · {}", device.name, device.kind, device.api, memory, free_memory, used_memory, device.driver)))
                            .child(div().mt(px(3.)).text_color(rgb(c.muted)).child(remediation))
                    })),
            )
            .when_some(self.model_catalog.as_ref(), |this, catalog| {
                this.child(
                    div()
                        .p(px(14.))
                        .bg(rgb(c.white))
                        .border_1()
                        .border_color(rgb(c.line))
                        .child(div().font_weight(FontWeight::SEMIBOLD).child("Model and backend catalog"))
                        .child(div().mt(px(4.)).text_color(rgb(c.muted)).child(format!("{} model variants · runtime build capability and qualification are shown separately", catalog.variants.len())))
                        .when_some(self.model_fetch_status.as_ref(), |this, status| {
                            this.child(
                                div()
                                    .mt(px(8.))
                                    .px(px(9.))
                                    .py(px(7.))
                                    .bg(rgb(c.selected))
                                    .flex()
                                    .flex_row()
                                    .justify_between()
                                    .items_center()
                                    .child(status.clone())
                                    .when_some(self.downloaded_model.as_ref(), |this, (_, path)| {
                                        let path = path.clone();
                                        let keyboard_path = path.clone();
                                        this.child(
                                            div()
                                                .id("start-downloaded-model")
                                                .ml(px(12.))
                                                .px(px(9.))
                                                .py(px(5.))
                                                .bg(rgb(c.blue))
                                                .hover(|style| style.bg(rgb(c.blue_hover)))
                                                .active(|style| style.bg(rgb(c.blue_active)))
                                                .text_color(rgb(c.on_accent))
                                                .cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                                .aria_label("Start a transcription run with the downloaded model")
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.start_run(path.clone(), None, None, cx);
                                                }))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.start_run(keyboard_path.clone(), None, None, cx);
                                                    }
                                                }))
                                                .child("Start run with this model"),
                                        )
                                    }),
                            )
                        })
                        .children(catalog.runtimes.iter().map(|runtime| {
                            div()
                                .mt(px(5.))
                                .child(format!("{:?} · APIs {} · build {} · hardware qualified {}", runtime.adapter, runtime.compute_apis.join(", "), runtime.build_enabled, runtime.hardware_qualified))
                        }))
                        .children(catalog.variants.iter().take(48).map(|variant| {
                            let variant_id = variant.id.clone();
                            let keyboard_variant_id = variant.id.clone();
                            let selected_model_id = variant.id.clone();
                            let keyboard_model_id = variant.id.clone();
                            let selected = config.model.model_id.as_deref() == Some(&variant.id);
                            let device_compatible = device_compatible_model_ids
                                .iter()
                                .any(|id| id == &variant.id);
                            let language_compatible =
                                supports_language(variant, config.model.language.as_deref());
                            let task_compatible =
                                supports_requested_task(variant, translate_to_english);
                            let selectable =
                                device_compatible && language_compatible && task_compatible;
                            let runtime = catalog
                                .runtimes
                                .iter()
                                .find(|runtime| runtime.adapter == variant.adapter);
                            let runtime_state = runtime.map_or("runtime unavailable", |runtime| {
                                if runtime.build_enabled {
                                    "runtime built"
                                } else {
                                    "runtime not built"
                                }
                            });
                            let runtime_apis = runtime
                                .map(|runtime| runtime.compute_apis.join("/") )
                                .unwrap_or_else(|| "no APIs".to_owned());
                            let fit_state = model_memory_status(
                                variant,
                                &diagnostics.devices,
                                config.model.max_vram_gb,
                            );
                            let language_state = if language_compatible {
                                "language supported"
                            } else {
                                "language unsupported"
                            };
                            let task_state = match supports_translation(variant) {
                                Some(true) => "translation supported",
                                Some(false) => "transcription only",
                                None if translate_to_english => "translation checked at load",
                                None => "task checked at load",
                            };
                            let license_state = variant
                                .license
                                .as_deref()
                                .map_or_else(String::new, |license| format!(" · license {license}"));
                            let language_tags = variant.language_tags.join("/");
                            div()
                                .flex()
                                .flex_row()
                                .justify_between()
                                .items_center()
                                .mt(px(5.))
                                .px(px(9.))
                                .py(px(5.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .child(format!(
                                    "{} · {:?} · {:?} · {:?} · {} MB · {} ({}) · {} · {} · {} · {}{}",
                                    variant.id,
                                    variant.adapter,
                                    variant.qualification,
                                    variant.artifact_format,
                                    variant.artifact_bytes / 1_000_000,
                                    runtime_state,
                                    runtime_apis,
                                    fit_state,
                                    language_state,
                                    language_tags,
                                    task_state,
                                    license_state,
                                ))
                                .child(
                                    div()
                                        .id(format!("select-model-{}", variant.id))
                                        .ml(px(10.))
                                        .px(px(9.))
                                        .py(px(5.))
                                        .border_1()
                                        .border_color(rgb(if selected { c.teal } else { c.line }))
                                        .aria_label(format!("Select {} as the project model", variant.id))
                                        .when(editing_enabled && selectable, |this| {
                                            this.cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| {
                                                    style.border_2().border_color(rgb(c.blue))
                                                })
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.select_project_model(&selected_model_id, cx);
                                                }))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.select_project_model(&keyboard_model_id, cx);
                                                    }
                                                }))
                                        })
                                        .child(if selected && !device_compatible {
                                            "Selected · unavailable for device"
                                        } else if selected && !language_compatible {
                                            "Selected · language unsupported"
                                        } else if selected && !task_compatible {
                                            "Selected · task unsupported"
                                        } else if selected {
                                            "Selected"
                                        } else if !editing_enabled {
                                            "Preview only"
                                        } else if !device_compatible {
                                            "Unavailable for device"
                                        } else if !language_compatible {
                                            "Unavailable for language"
                                        } else if !task_compatible {
                                            "Unavailable for task"
                                        } else {
                                            "Select"
                                        }),
                                )
                                .child(
                                    div()
                                        .id(format!("fetch-model-{}", variant.id))
                                        .ml(px(10.))
                                        .px(px(9.))
                                        .py(px(5.))
                                        .border_1()
                                        .border_color(rgb(c.blue))
                                        .when(self.model_fetch_active, |this| this.text_color(rgb(c.muted)))
                                        .aria_label(format!("Download model {}", variant.id))
                                        .when(selectable && runtime.is_some_and(|runtime| runtime.build_enabled), |this| {
                                            this.cursor_pointer()
                                                .focusable()
                                                .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.fetch_model(variant_id.clone(), cx);
                                                }))
                                                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                                    if is_activation_key(&event.keystroke.key) {
                                                        this.fetch_model(keyboard_variant_id.clone(), cx);
                                                    }
                                                }))
                                        })
                                        .child(if self.model_fetch_active {
                                            "Busy"
                                        } else if selectable && runtime.is_some_and(|runtime| runtime.build_enabled) {
                                            "Download"
                                        } else {
                                            "Unavailable"
                                        }),
                                )
                        })),
                )
            })
            .into_any_element()
    }
}
