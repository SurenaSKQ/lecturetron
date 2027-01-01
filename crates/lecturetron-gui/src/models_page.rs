use super::*;
use std::path::{Path, PathBuf};

pub(super) fn local_model_artifact(variant_id: &str) -> Option<PathBuf> {
    let default_directory = default_models_directory();
    [default_directory, PathBuf::from("models")]
        .into_iter()
        .filter(|directory| directory != Path::new("models"))
        .chain(std::iter::once(PathBuf::from("models")))
        .find_map(|directory| {
            find_local_model_artifact(variant_id, directory)
                .ok()
                .flatten()
        })
}

/// Chooses the TinyASR package that best matches a project's language.
///
/// A previously selected package is treated as an explicit choice. When no
/// package has been selected, exact language tags and smaller bundles win over
/// broad multilingual packages. Persian remains the default for an automatic
/// or unset language because it is LectureTron's default profile language.
pub(super) fn preferred_tinyasr_variant_id(
    variants: &[ModelVariant],
    language: Option<&str>,
    current: Option<&str>,
) -> Option<String> {
    if let Some(current) = current
        && variants
            .iter()
            .any(|variant| variant.id == current && variant.adapter == ModelAdapter::TinyAsr)
    {
        return Some(current.to_owned());
    }

    let tinyasr = variants
        .iter()
        .filter(|variant| variant.adapter == ModelAdapter::TinyAsr)
        .collect::<Vec<_>>();
    if tinyasr.is_empty() {
        return None;
    }
    let requested = language
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| value.to_ascii_lowercase());
    let mut candidates = tinyasr
        .iter()
        .copied()
        .filter(|variant| supports_language(variant, language))
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        candidates = tinyasr;
    }
    candidates.sort_by_key(|variant| {
        let exact = requested.as_deref().is_some_and(|requested| {
            let base = requested.split(['-', '_']).next().unwrap_or_default();
            variant.language_tags.iter().any(|tag| {
                tag.split(['-', '_'])
                    .next()
                    .is_some_and(|tag| tag.eq_ignore_ascii_case(base))
            })
        });
        let default_persian = requested
            .as_deref()
            .is_none_or(|value| value == "auto" || value == "multilingual")
            && variant.id == "tinyasr-fa";
        (
            !default_persian,
            !exact,
            variant.language_tags.len(),
            variant.artifact_bytes,
        )
    });
    candidates.first().map(|variant| variant.id.clone())
}

impl Workspace {
    fn cycle_model_adapter_filter(&mut self, cx: &mut Context<Self>) {
        self.model_filter_adapter = match self.model_filter_adapter {
            None => Some(ModelAdapter::Wavo),
            Some(ModelAdapter::Wavo) => Some(ModelAdapter::WhisperCpp),
            Some(ModelAdapter::WhisperCpp) => Some(ModelAdapter::TranscribeCpp),
            Some(ModelAdapter::TranscribeCpp) => Some(ModelAdapter::TinyAsr),
            Some(ModelAdapter::TinyAsr) => None,
        };
        cx.notify();
    }

    fn cycle_model_language_filter(&mut self, cx: &mut Context<Self>) {
        self.model_filter_language = match self.model_filter_language.as_deref() {
            None => Some("fa".to_owned()),
            Some("fa") => Some("en".to_owned()),
            Some("en") => Some("multilingual".to_owned()),
            _ => None,
        };
        cx.notify();
    }

    fn cycle_model_fit_filter(&mut self, cx: &mut Context<Self>) {
        self.model_filter_fit = match self.model_filter_fit {
            ModelFitFilter::Any => ModelFitFilter::Fits,
            ModelFitFilter::Fits => ModelFitFilter::Tight,
            ModelFitFilter::Tight => ModelFitFilter::DoesNotFit,
            ModelFitFilter::DoesNotFit => ModelFitFilter::Unknown,
            ModelFitFilter::Unknown => ModelFitFilter::Any,
        };
        cx.notify();
    }

    fn clear_model_filters(&mut self, cx: &mut Context<Self>) {
        self.model_filter_adapter = None;
        self.model_filter_language = None;
        self.model_filter_downloaded = false;
        self.model_filter_word_timing = false;
        self.model_filter_fit = ModelFitFilter::Any;
        cx.notify();
    }

    fn toggle_model_languages(&mut self, variant_id: String, cx: &mut Context<Self>) {
        if !self.expanded_model_languages.remove(&variant_id) {
            self.expanded_model_languages.insert(variant_id);
        }
        cx.notify();
    }

    fn model_matches_hub_filters(
        &self,
        variant: &ModelVariant,
        installed: bool,
        runtime_ready: bool,
        memory_fit: &str,
    ) -> bool {
        self.model_filter_adapter
            .is_none_or(|adapter| variant.adapter == adapter)
            && self
                .model_filter_language
                .as_deref()
                .is_none_or(|language| {
                    if language == "multilingual" {
                        variant
                            .language_tags
                            .iter()
                            .any(|tag| tag == "multilingual")
                            || variant.language_tags.len() > 8
                    } else {
                        variant.language_tags.iter().any(|tag| tag == language)
                    }
                })
            && (!self.model_filter_downloaded || installed)
            && (!self.model_filter_word_timing || variant.word_timing)
            && match self.model_filter_fit {
                ModelFitFilter::Any => true,
                ModelFitFilter::Fits => memory_fit.contains("fits current free memory"),
                ModelFitFilter::Tight => memory_fit.contains("tight against"),
                ModelFitFilter::DoesNotFit => memory_fit.contains("exceeds current free memory"),
                ModelFitFilter::Unknown => {
                    memory_fit.contains("unknown") || memory_fit.contains("unmeasured")
                }
            }
            && (runtime_ready || self.model_filter_fit == ModelFitFilter::Any)
    }

    fn model_matches_search(&self, variant: &ModelVariant, query: &str) -> bool {
        if query.is_empty() {
            return true;
        }
        let query = query.to_ascii_lowercase();
        variant.id.to_ascii_lowercase().contains(&query)
            || variant.family.to_ascii_lowercase().contains(&query)
            || variant.maker.to_ascii_lowercase().contains(&query)
            || variant
                .adapter
                .as_str()
                .to_ascii_lowercase()
                .contains(&query)
            || variant
                .quantization
                .as_deref()
                .is_some_and(|value| value.to_ascii_lowercase().contains(&query))
            || variant
                .language_tags
                .iter()
                .any(|tag| tag.to_ascii_lowercase().contains(&query))
            || all_language_labels(variant)
                .iter()
                .any(|label| label.to_ascii_lowercase().contains(&query))
    }
    fn queue_visible_models(&mut self, cx: &mut Context<Self>) {
        let Some(catalog) = self.model_catalog.as_ref() else {
            return;
        };
        let ids: Vec<_> = catalog
            .variants
            .iter()
            .filter_map(|variant| {
                let installed = self.model_is_installed(&variant.id);
                let runtime_ready = catalog
                    .runtimes
                    .iter()
                    .find(|runtime| runtime.adapter == variant.adapter)
                    .is_some_and(|runtime| runtime.build_enabled);
                let memory_fit = self.diagnostics.as_ref().map_or_else(
                    || "VRAM fit unknown".to_owned(),
                    |diagnostics| model_memory_status(variant, &diagnostics.devices, None),
                );
                self.model_matches_hub_filters(variant, installed, runtime_ready, &memory_fit)
                    .then(|| variant.id.clone())
            })
            .collect();
        for id in ids {
            self.enqueue_model_download(id, None, cx);
        }
    }

    pub(super) fn models_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(catalog) = self.model_catalog.as_ref() else {
            return self
                .placeholder_page(c, "Models Hub", "The model catalog is loading.")
                .into_any_element();
        };
        let variants = &catalog.variants;
        let runtimes = &catalog.runtimes;
        let search_query = self.models_search_query.trim().to_ascii_lowercase();
        let visible_variants: Vec<_> = variants
            .iter()
            .filter(|variant| {
                let installed = self.model_is_installed(&variant.id);
                let runtime_ready = runtimes
                    .iter()
                    .find(|runtime| runtime.adapter == variant.adapter)
                    .is_some_and(|runtime| runtime.build_enabled);
                let memory_fit = self.diagnostics.as_ref().map_or_else(
                    || "VRAM fit unknown".to_owned(),
                    |diagnostics| model_memory_status(variant, &diagnostics.devices, None),
                );
                self.model_matches_hub_filters(variant, installed, runtime_ready, &memory_fit)
                    && self.model_matches_search(variant, &search_query)
            })
            .collect();
        let visible_tinyasr_variants: Vec<_> = visible_variants
            .iter()
            .filter(|variant| variant.adapter == ModelAdapter::TinyAsr)
            .map(|variant| (*variant).clone())
            .collect();
        let visible_variants: Vec<_> = visible_variants
            .into_iter()
            .filter(|variant| variant.adapter != ModelAdapter::TinyAsr)
            .collect();
        let total_card_count = variants
            .iter()
            .filter(|variant| variant.adapter != ModelAdapter::TinyAsr)
            .count()
            + usize::from(
                variants
                    .iter()
                    .any(|variant| variant.adapter == ModelAdapter::TinyAsr),
            );
        let visible_card_count =
            visible_variants.len() + usize::from(!visible_tinyasr_variants.is_empty());
        let adapter_label = self
            .model_filter_adapter
            .map_or("All adapters", ModelAdapter::as_str);
        let language_label = self
            .model_filter_language
            .as_deref()
            .map(language_label)
            .unwrap_or_else(|| "All languages".to_owned());
        let fit_label = match self.model_filter_fit {
            ModelFitFilter::Any => "Any VRAM fit",
            ModelFitFilter::Fits => "Fits current VRAM",
            ModelFitFilter::Tight => "Tight VRAM fit",
            ModelFitFilter::DoesNotFit => "Over VRAM",
            ModelFitFilter::Unknown => "VRAM unknown",
        };
        let content = div()
            .id("models-hub-scroll")
            .flex_1()
            .min_h_0()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(12.))
            .p(px(SPACE_PAGE))
            .scrollbar_width(px(10.))
            .overflow_y_scroll()
            .track_scroll(&self.models_scroll_handle)
            .child(
                div()
                    .text_size(px(TYPE_SECTION))
                    .font_weight(FontWeight::BOLD)
                    .child("Models Hub"),
            )
            .child(div().text_color(rgb(c.muted)).child(
                "Discover models and manage local downloads. Choose which model a project uses from its Run Center.",
            ))
            .child(
                div()
                    .id("models-hub-search")
                    .p(px(8.))
                    .border_1()
                    .border_color(rgb(c.line))
                    .bg(rgb(c.white))
                    .child(Input::new(&self.models_search_input)),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_wrap()
                    .items_center()
                    .gap(px(7.))
                    .child(model_filter_button("hub-filter-adapter", adapter_label, c, cx, |this, cx| this.cycle_model_adapter_filter(cx)))
                    .child(model_filter_button("hub-filter-language", language_label, c, cx, |this, cx| this.cycle_model_language_filter(cx)))
                    .child(model_filter_button("hub-filter-fit", fit_label, c, cx, |this, cx| this.cycle_model_fit_filter(cx)))
                    .child(model_toggle_button("hub-filter-downloaded", "Downloaded only", self.model_filter_downloaded, c, cx, |this, cx| { this.model_filter_downloaded = !this.model_filter_downloaded; cx.notify(); }))
                    .child(model_toggle_button("hub-filter-timing", "Word timing", self.model_filter_word_timing, c, cx, |this, cx| { this.model_filter_word_timing = !this.model_filter_word_timing; cx.notify(); }))
                    .child(model_filter_button("hub-filter-clear", "Clear filters", c, cx, |this, cx| this.clear_model_filters(cx)))
                    .child(model_filter_button("hub-queue-visible", "Queue visible models", c, cx, |this, cx| this.queue_visible_models(cx)))
                    .child(div().text_size(px(TYPE_MICRO)).text_color(rgb(c.muted)).child(format!("{} of {} models", visible_card_count, total_card_count))),
            )
            .children(visible_variants.iter().map(|variant| {
                let variant_id = variant.id.clone();
                let keyboard_variant_id = variant.id.clone();
                let installed = self.model_is_installed(&variant.id);
                let runtime_ready = runtimes
                    .iter()
                    .find(|runtime| runtime.adapter == variant.adapter)
                    .is_some_and(|runtime| runtime.build_enabled);
                let memory_fit = self.diagnostics.as_ref().map_or_else(
                    || "VRAM fit unknown".to_owned(),
                    |diagnostics| model_memory_status(variant, &diagnostics.devices, None),
                );
                let all_languages = all_language_labels(variant);
                let languages_expanded = self.expanded_model_languages.contains(&variant.id);
                let languages = if languages_expanded {
                    all_languages.clone()
                } else {
                    compact_language_labels(&all_languages)
                };
                let language_toggle_id = variant.id.clone();
                let language_toggle_key = variant.id.clone();
                let details = format!(
                    "{} · {} · {} MB · {} · {:?} qualification · {} timing",
                    variant.adapter.as_str(),
                    variant.quantization.as_deref().unwrap_or("default precision"),
                    variant.artifact_bytes.div_ceil(1_000_000),
                    if runtime_ready {
                        "runtime available"
                    } else {
                        "runtime unavailable in this build"
                    },
                    variant.qualification,
                    if variant.word_timing { "word" } else { "segment" },
                );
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
                                    .child(variant.id.clone()),
                            )
                            .child(
                                div()
                                    .px(px(8.))
                                    .py(px(3.))
                                    .border_1()
                                    .border_color(rgb(if installed { c.teal } else { c.blue }))
                                    .text_color(rgb(if installed { c.teal } else { c.blue }))
                                    .text_size(px(TYPE_MICRO))
                                    .child(if installed {
                                        "Downloaded"
                                    } else {
                                        "Available to download"
                                    }),
                            ),
                    )
                    .child(div().mt(px(6.)).text_color(rgb(c.muted)).child(details))
                    .child(
                        div()
                            .mt(px(4.))
                            .text_size(px(TYPE_META))
                            .text_color(rgb(c.muted))
                            .child(memory_fit),
                    )
                    .child(
                        div()
                            .mt(px(9.))
                            .text_size(px(TYPE_META))
                            .text_color(rgb(c.muted))
                            .child(format!("Supported languages · {}", language_summary(variant))),
                    )
                    .child(
                        div()
                            .mt(px(4.))
                            .id(format!("hub-languages-{}", variant.id))
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .gap(px(5.))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_1().border_color(rgb(c.blue)))
                            .aria_label(if languages_expanded {
                                format!("Collapse languages for {}", variant.id)
                            } else {
                                format!("Show all languages for {}", variant.id)
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.toggle_model_languages(language_toggle_id.clone(), cx);
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.toggle_model_languages(language_toggle_key.clone(), cx);
                                }
                            }))
                            .children(languages.iter().map(|language| {
                                div()
                                    .px(px(7.))
                                    .py(px(3.))
                                    .bg(rgb(c.selected))
                                    .text_size(px(TYPE_MICRO))
                                    .child(language.clone())
                            }))
                            .child(
                                div()
                                    .px(px(7.))
                                    .py(px(3.))
                                    .text_size(px(TYPE_MICRO))
                                    .text_color(rgb(c.blue))
                                    .child(if languages_expanded {
                                        "Show fewer"
                                    } else if all_languages.len() > languages.len() {
                                        "Show all"
                                    } else {
                                        ""
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .mt(px(8.))
                            .text_size(px(TYPE_META))
                            .text_color(rgb(c.muted))
                            .child(format!(
                                "{} · {:?} · {} · {}",
                                variant.maker,
                                variant.artifact_format,
                                variant.license.as_deref().unwrap_or("license not listed"),
                                if variant.source_sha256.is_some() {
                                    "pinned SHA-256"
                                } else {
                                    "download digest recorded locally"
                                },
                            )),
                    )
                    .child(
                            div()
                                .mt(px(10.))
                                .id(format!("hub-download-{}", variant.id))
                                .px(px(11.))
                                .py(px(7.))
                                .bg(rgb(c.blue))
                                .text_color(rgb(c.on_accent))
                                .cursor_pointer()
                                .focusable()
                                .aria_label(if self.model_download_queue.iter().any(|item| item.variant_id == variant.id && item.state == ModelQueueState::Active) {
                                    format!("Downloading model {}", variant.id)
                                } else if self.model_download_queue.iter().any(|item| item.variant_id == variant.id && item.state == ModelQueueState::Queued) {
                                    format!("Model {} is queued for download", variant.id)
                                } else if installed {
                                    format!("Verify downloaded model {}", variant.id)
                                } else {
                                    format!("Download model {}", variant.id)
                                })
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.fetch_model(variant_id.clone(), cx);
                                }))
                                .on_key_down(cx.listener(
                                    move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.fetch_model(keyboard_variant_id.clone(), cx);
                                        }
                                    },
                                ))
                                .child(if self.model_download_queue.iter().any(|item| item.variant_id == variant.id && item.state == ModelQueueState::Active) {
                                    "Downloading…"
                                } else if self.model_download_queue.iter().any(|item| item.variant_id == variant.id && item.state == ModelQueueState::Queued) {
                                    "Queued"
                                } else if installed {
                                    "Verify download"
                                } else {
                                    "Download model"
                                }),
                        )
            }))
            .when(!visible_tinyasr_variants.is_empty(), |this| {
                this.child(self.tinyasr_model_card(&visible_tinyasr_variants, c, cx))
            })
            .into_any_element();
        div()
            .relative()
            .flex_1()
            .min_h_0()
            .min_w_0()
            .child(content)
            .into_any_element()
    }

    fn tinyasr_model_card(
        &self,
        visible_variants: &[ModelVariant],
        c: Palette,
        cx: &mut Context<Workspace>,
    ) -> impl IntoElement {
        let all_variants = self
            .model_catalog
            .as_ref()
            .map(|catalog| {
                catalog
                    .variants
                    .iter()
                    .filter(|variant| variant.adapter == ModelAdapter::TinyAsr)
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let language = self
            .effective_config
            .as_ref()
            .and_then(|config| config.model.language.as_deref());
        let current = self
            .effective_config
            .as_ref()
            .and_then(|config| config.model.model_id.as_deref());
        let preferred_id = preferred_tinyasr_variant_id(&all_variants, language, current)
            .or_else(|| visible_variants.first().map(|variant| variant.id.clone()));
        let preferred = preferred_id
            .as_deref()
            .and_then(|id| all_variants.iter().find(|variant| variant.id == id));
        let installed_count = all_variants
            .iter()
            .filter(|variant| self.model_is_installed(&variant.id))
            .count();
        let runtime_ready = self.model_catalog.as_ref().is_some_and(|catalog| {
            catalog
                .runtimes
                .iter()
                .any(|runtime| runtime.adapter == ModelAdapter::TinyAsr && runtime.build_enabled)
        });
        let memory_fit = preferred.map_or_else(
            || "CPU backend; VRAM is not required".to_owned(),
            |variant| {
                self.diagnostics.as_ref().map_or_else(
                    || "CPU backend; VRAM is not required".to_owned(),
                    |diagnostics| model_memory_status(variant, &diagnostics.devices, None),
                )
            },
        );
        let mut all_languages = all_variants
            .iter()
            .flat_map(all_language_labels)
            .collect::<Vec<_>>();
        all_languages.sort();
        all_languages.dedup();
        let languages_expanded = self.expanded_model_languages.contains("tinyasr");
        let languages = if languages_expanded {
            all_languages.clone()
        } else {
            compact_language_labels(&all_languages)
        };
        let detected_language = language
            .filter(|value| !value.trim().is_empty())
            .map(language_label)
            .unwrap_or_else(|| "Persian (default profile)".to_owned());
        let preferred_id_for_download_click = preferred_id.clone();
        let preferred_id_for_download_key = preferred_id.clone();
        let package_rows = if languages_expanded {
            visible_variants
                .iter()
                .map(|variant| {
                    let variant_id = variant.id.clone();
                    let keyboard_variant_id = variant_id.clone();
                    let installed = self.model_is_installed(&variant.id);
                    let queue_state = self
                        .model_download_queue
                        .iter()
                        .find(|item| item.variant_id == variant.id)
                        .map(|item| item.state);
                    div()
                        .id(format!("hub-tinyasr-package-{}", variant.id))
                        .mt(px(5.))
                        .p(px(8.))
                        .border_1()
                        .border_color(rgb(c.line))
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
                                            "{} · {} MB",
                                            language_summary(variant),
                                            variant.artifact_bytes.div_ceil(1_000_000),
                                        )),
                                ),
                        )
                        .child(
                            div()
                                .id(format!("hub-tinyasr-download-{}", variant.id))
                                .px(px(9.))
                                .py(px(5.))
                                .bg(rgb(c.blue))
                                .text_color(rgb(c.on_accent))
                                .cursor_pointer()
                                .focusable()
                                .aria_label(
                                    if matches!(queue_state, Some(ModelQueueState::Active)) {
                                        format!("Downloading TinyASR package {}", variant.id)
                                    } else if matches!(queue_state, Some(ModelQueueState::Queued)) {
                                        format!("TinyASR package {} is queued", variant.id)
                                    } else if installed {
                                        format!("Verify TinyASR package {}", variant.id)
                                    } else {
                                        format!("Download TinyASR package {}", variant.id)
                                    },
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.fetch_model(variant_id.clone(), cx);
                                }))
                                .on_key_down(cx.listener(
                                    move |this, event: &KeyDownEvent, _, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.fetch_model(keyboard_variant_id.clone(), cx);
                                        }
                                    },
                                ))
                                .child(if matches!(queue_state, Some(ModelQueueState::Active)) {
                                    "Downloading…"
                                } else if matches!(queue_state, Some(ModelQueueState::Queued)) {
                                    "Queued"
                                } else if installed {
                                    "Verify"
                                } else {
                                    "Download"
                                }),
                        )
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        div()
            .id("hub-model-tinyasr")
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
                            .child("TinyASR"),
                    )
                    .child(
                        div()
                            .px(px(8.))
                            .py(px(3.))
                            .border_1()
                            .border_color(rgb(if installed_count > 0 { c.teal } else { c.blue }))
                            .text_color(rgb(if installed_count > 0 { c.teal } else { c.blue }))
                            .text_size(px(TYPE_MICRO))
                            .child(format!(
                                "{installed_count}/{} packages downloaded",
                                all_variants.len()
                            )),
                    ),
            )
            .child(div().mt(px(6.)).text_color(rgb(c.muted)).child(format!(
                "CPU-only · {} language packages · word timing · {}",
                all_variants.len(),
                if runtime_ready {
                    "runtime available"
                } else {
                    "runtime unavailable in this build"
                },
            )))
            .child(
                div()
                    .mt(px(4.))
                    .text_size(px(TYPE_META))
                    .text_color(rgb(c.muted))
                    .child(memory_fit),
            )
            .child(
                div()
                    .mt(px(9.))
                    .text_size(px(TYPE_META))
                    .text_color(rgb(c.muted))
                    .child(format!("Supported languages · {}", all_languages.len())),
            )
            .child(
                div()
                    .mt(px(4.))
                    .id("hub-languages-tinyasr")
                    .flex()
                    .flex_row()
                    .flex_wrap()
                    .gap(px(5.))
                    .cursor_pointer()
                    .focusable()
                    .focus_visible(|style| style.border_1().border_color(rgb(c.blue)))
                    .aria_label(if languages_expanded {
                        "Collapse TinyASR languages"
                    } else {
                        "Show all TinyASR languages"
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.toggle_model_languages("tinyasr".to_owned(), cx);
                    }))
                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                        if is_activation_key(&event.keystroke.key) {
                            this.toggle_model_languages("tinyasr".to_owned(), cx);
                        }
                    }))
                    .children(languages.iter().map(|language| {
                        div()
                            .px(px(7.))
                            .py(px(3.))
                            .bg(rgb(c.selected))
                            .text_size(px(TYPE_MICRO))
                            .child(language.clone())
                    }))
                    .child(
                        div()
                            .px(px(7.))
                            .py(px(3.))
                            .text_size(px(TYPE_MICRO))
                            .text_color(rgb(c.blue))
                            .child(if languages_expanded {
                                "Show fewer"
                            } else if all_languages.len() > languages.len() {
                                "Show all"
                            } else {
                                ""
                            }),
                    ),
            )
            .child(
                div()
                    .mt(px(8.))
                    .text_size(px(TYPE_META))
                    .text_color(rgb(c.muted))
                    .child(format!("Detected project language: {detected_language}")),
            )
            .child(
                div()
                    .mt(px(8.))
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .id("hub-tinyasr-download-recommended")
                            .px(px(11.))
                            .py(px(7.))
                            .bg(rgb(c.blue))
                            .text_color(rgb(c.on_accent))
                            .cursor_pointer()
                            .focusable()
                            .aria_label("Download the recommended TinyASR language package")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(id) = preferred_id_for_download_click.clone() {
                                    this.fetch_model(id, cx);
                                }
                            }))
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key)
                                    && let Some(id) = preferred_id_for_download_key.clone()
                                {
                                    this.fetch_model(id, cx);
                                }
                            }))
                            .child(preferred.as_ref().map_or_else(
                                || "Download package".to_owned(),
                                |variant| format!("Download {} package", variant.id),
                            )),
                    )
                    .child(
                        div()
                            .text_size(px(TYPE_META))
                            .text_color(rgb(c.muted))
                            .child("Choose a different package in Run Center."),
                    ),
            )
            .children(package_rows)
    }
}

fn model_filter_button(
    id: &'static str,
    label: impl Into<SharedString>,
    c: Palette,
    cx: &mut Context<Workspace>,
    action: impl Fn(&mut Workspace, &mut Context<Workspace>) + Clone + 'static,
) -> impl IntoElement {
    let keyboard_action = action.clone();
    div()
        .id(id)
        .px(px(9.))
        .py(px(6.))
        .border_1()
        .border_color(rgb(c.line))
        .bg(rgb(c.paper))
        .cursor_pointer()
        .focusable()
        .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
        .on_click(cx.listener(move |this, _, _, cx| action(this, cx)))
        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
            if is_activation_key(&event.keystroke.key) {
                keyboard_action(this, cx);
            }
        }))
        .child(label.into())
}

fn model_toggle_button(
    id: &'static str,
    label: &'static str,
    active: bool,
    c: Palette,
    cx: &mut Context<Workspace>,
    action: impl Fn(&mut Workspace, &mut Context<Workspace>) + Clone + 'static,
) -> impl IntoElement {
    let keyboard_action = action.clone();
    div()
        .id(id)
        .px(px(9.))
        .py(px(6.))
        .border_1()
        .border_color(rgb(if active { c.blue } else { c.line }))
        .bg(rgb(if active { c.selected } else { c.paper }))
        .cursor_pointer()
        .focusable()
        .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
        .on_click(cx.listener(move |this, _, _, cx| action(this, cx)))
        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
            if is_activation_key(&event.keystroke.key) {
                keyboard_action(this, cx);
            }
        }))
        .child(label)
}

pub(super) fn language_labels(variant: &ModelVariant) -> Vec<String> {
    compact_language_labels(&all_language_labels(variant))
}

fn all_language_labels(variant: &ModelVariant) -> Vec<String> {
    if variant.language_tags.is_empty() {
        return vec!["Runtime detected".to_owned()];
    }
    let mut tags: Vec<_> = variant
        .language_tags
        .iter()
        .filter(|tag| tag.as_str() != "multilingual")
        .cloned()
        .collect();
    tags.sort_by_key(|tag| match tag.as_str() {
        "fa" => 0,
        "en" => 1,
        "ar" => 2,
        _ => 3,
    });
    tags.dedup();
    if tags.is_empty() {
        return vec!["Multilingual".to_owned()];
    }
    tags.iter().map(|tag| language_label(tag)).collect()
}

fn compact_language_labels(labels: &[String]) -> Vec<String> {
    if labels.len() <= 8 {
        return labels.to_vec();
    }
    let mut compact = labels[..8].to_vec();
    compact.push(format!("+{} more", labels.len() - 8));
    compact
}

pub(super) fn language_summary(variant: &ModelVariant) -> String {
    if variant.language_tags.is_empty() {
        return "runtime detected".to_owned();
    }
    if variant
        .language_tags
        .iter()
        .any(|tag| tag == "multilingual")
    {
        let count = variant
            .language_tags
            .iter()
            .filter(|tag| tag.as_str() != "multilingual")
            .count();
        return if count == 0 {
            "multilingual".to_owned()
        } else {
            format!("{count} languages")
        };
    }
    format!("{} languages", variant.language_tags.len())
}

pub(super) fn language_label(tag: &str) -> String {
    match tag {
        "ar-EG" => "Arabic (Egyptian)".to_owned(),
        "ar-Levantine" => "Arabic (Levantine)".to_owned(),
        "ar-Gulf" => "Arabic (Gulf)".to_owned(),
        "ar-IQ" => "Arabic (Iraqi)".to_owned(),
        "ar-MA" => "Arabic (Moroccan)".to_owned(),
        "ar-DZ" => "Arabic (Algerian)".to_owned(),
        "ar-TN" => "Arabic (Tunisian)".to_owned(),
        "ar-LY" => "Arabic (Libyan)".to_owned(),
        "ar-SD" => "Arabic (Sudanese)".to_owned(),
        "ar-YE" => "Arabic (Yemeni)".to_owned(),
        "ar-MR" => "Arabic (Mauritanian)".to_owned(),
        "sr_latn" => "Serbian (Latin)".to_owned(),
        "or" => "Odia".to_owned(),
        "hi-Deva" => "Hindi (Devanagari)".to_owned(),
        "mr-Deva" => "Marathi (Devanagari)".to_owned(),
        "ja-Hira" => "Japanese (Hiragana)".to_owned(),
        "ja-Kana" => "Japanese (Katakana)".to_owned(),
        "ku-Kurmanji" => "Kurdish (Kurmanji)".to_owned(),
        "ku-Sorani" => "Kurdish (Sorani)".to_owned(),
        "no-Bokmål" => "Norwegian (Bokmål)".to_owned(),
        "no-Nynorsk" => "Norwegian (Nynorsk)".to_owned(),
        "uz-Latn" => "Uzbek (Latin)".to_owned(),
        "uz-Latin-Russian" => "Uzbek (Latin/Russian)".to_owned(),
        "uz-Cyrl" => "Uzbek (Cyrillic)".to_owned(),
        "zh-Hans" => "Chinese (Simplified)".to_owned(),
        "zh-Hant" => "Chinese (Traditional)".to_owned(),
        "af" => "Afrikaans".to_owned(),
        "am" => "Amharic".to_owned(),
        "as" => "Assamese".to_owned(),
        "az" => "Azerbaijani".to_owned(),
        "ba" => "Bashkir".to_owned(),
        "be" => "Belarusian".to_owned(),
        "bg" => "Bulgarian".to_owned(),
        "bn" => "Bengali".to_owned(),
        "bo" => "Tibetan".to_owned(),
        "br" => "Breton".to_owned(),
        "bs" => "Bosnian".to_owned(),
        "ca" => "Catalan".to_owned(),
        "cs" => "Czech".to_owned(),
        "cy" => "Welsh".to_owned(),
        "da" => "Danish".to_owned(),
        "el" => "Greek".to_owned(),
        "fa" => "Persian".to_owned(),
        "en" => "English".to_owned(),
        "ar" => "Arabic".to_owned(),
        "et" => "Estonian".to_owned(),
        "eu" => "Basque".to_owned(),
        "fi" => "Finnish".to_owned(),
        "fil" => "Filipino".to_owned(),
        "fo" => "Faroese".to_owned(),
        "fy" => "Frisian".to_owned(),
        "zh" => "Chinese".to_owned(),
        "yue" => "Cantonese".to_owned(),
        "hi" => "Hindi".to_owned(),
        "ur" => "Urdu".to_owned(),
        "es" => "Spanish".to_owned(),
        "fr" => "French".to_owned(),
        "de" => "German".to_owned(),
        "gl" => "Galician".to_owned(),
        "ga" => "Irish".to_owned(),
        "gd" => "Scottish Gaelic".to_owned(),
        "gn" => "Guarani".to_owned(),
        "gu" => "Gujarati".to_owned(),
        "ha" => "Hausa".to_owned(),
        "haw" => "Hawaiian".to_owned(),
        "he" => "Hebrew".to_owned(),
        "hr" => "Croatian".to_owned(),
        "ht" => "Haitian Creole".to_owned(),
        "hu" => "Hungarian".to_owned(),
        "hy" => "Armenian".to_owned(),
        "is" => "Icelandic".to_owned(),
        "ru" => "Russian".to_owned(),
        "ja" => "Japanese".to_owned(),
        "ko" => "Korean".to_owned(),
        "pt" => "Portuguese".to_owned(),
        "id" => "Indonesian".to_owned(),
        "it" => "Italian".to_owned(),
        "tr" => "Turkish".to_owned(),
        "nl" => "Dutch".to_owned(),
        "pl" => "Polish".to_owned(),
        "uk" => "Ukrainian".to_owned(),
        "vi" => "Vietnamese".to_owned(),
        "th" => "Thai".to_owned(),
        "jv" => "Javanese".to_owned(),
        "jw" => "Javanese".to_owned(),
        "ka" => "Georgian".to_owned(),
        "kk" => "Kazakh".to_owned(),
        "ky" => "Kyrgyz".to_owned(),
        "km" => "Khmer".to_owned(),
        "kn" => "Kannada".to_owned(),
        "la" => "Latin".to_owned(),
        "lb" => "Luxembourgish".to_owned(),
        "ln" => "Lingala".to_owned(),
        "lo" => "Lao".to_owned(),
        "lt" => "Lithuanian".to_owned(),
        "lv" => "Latvian".to_owned(),
        "mg" => "Malagasy".to_owned(),
        "mi" => "Maori".to_owned(),
        "mk" => "Macedonian".to_owned(),
        "ml" => "Malayalam".to_owned(),
        "mn" => "Mongolian".to_owned(),
        "mr" => "Marathi".to_owned(),
        "ms" => "Malay".to_owned(),
        "mt" => "Maltese".to_owned(),
        "my" => "Myanmar".to_owned(),
        "ne" => "Nepali".to_owned(),
        "nn" => "Nynorsk".to_owned(),
        "no" => "Norwegian".to_owned(),
        "oc" => "Occitan".to_owned(),
        "pa" => "Punjabi".to_owned(),
        "ps" => "Pashto".to_owned(),
        "ro" => "Romanian".to_owned(),
        "sa" => "Sanskrit".to_owned(),
        "sd" => "Sindhi".to_owned(),
        "si" => "Sinhala".to_owned(),
        "sk" => "Slovak".to_owned(),
        "sl" => "Slovenian".to_owned(),
        "sn" => "Shona".to_owned(),
        "so" => "Somali".to_owned(),
        "sq" => "Albanian".to_owned(),
        "sr" => "Serbian".to_owned(),
        "su" => "Sundanese".to_owned(),
        "sv" => "Swedish".to_owned(),
        "sw" => "Swahili".to_owned(),
        "ta" => "Tamil".to_owned(),
        "te" => "Telugu".to_owned(),
        "tg" => "Tajik".to_owned(),
        "tk" => "Turkmen".to_owned(),
        "tl" => "Tagalog".to_owned(),
        "tt" => "Tatar".to_owned(),
        "ug" => "Uyghur".to_owned(),
        "uz" => "Uzbek".to_owned(),
        "yi" => "Yiddish".to_owned(),
        "yo" => "Yoruba".to_owned(),
        code => {
            let base = code.split(['-', '_']).next().unwrap_or(code);
            if base != code {
                language_label(base)
            } else {
                format!("Unknown language ({})", code.to_uppercase())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_labels_put_persian_first_and_collapse_large_catalogs() {
        let variant = model_catalog()
            .variants
            .into_iter()
            .find(|variant| variant.id == "transcribe-qwen3-asr-0.6b-q8_0")
            .expect("Qwen catalog variant");
        let labels = language_labels(&variant);

        assert_eq!(labels.first().map(String::as_str), Some("Persian"));
        assert!(labels.contains(&"English".to_owned()));
        assert!(labels.last().is_some_and(|label| label.ends_with("more")));
        assert_eq!(labels.len(), 9);
    }

    #[test]
    fn every_catalog_language_tag_has_a_human_readable_label() {
        let unknown = model_catalog()
            .variants
            .into_iter()
            .flat_map(|variant| variant.language_tags)
            .filter(|tag| tag != "multilingual")
            .filter(|tag| language_label(tag).starts_with("Unknown language"))
            .collect::<Vec<_>>();

        assert!(
            unknown.is_empty(),
            "unmapped catalog languages: {unknown:?}"
        );
    }

    #[test]
    fn tinyasr_language_detection_prefers_a_matching_package() {
        let variants = model_catalog().variants;
        assert_eq!(
            preferred_tinyasr_variant_id(&variants, Some("fa-IR"), None).as_deref(),
            Some("tinyasr-fa")
        );
        assert_eq!(
            preferred_tinyasr_variant_id(&variants, Some("en-US"), None).as_deref(),
            Some("tinyasr-en-fa")
        );
    }

    #[test]
    fn tinyasr_explicit_variant_selection_wins_over_language_detection() {
        let variants = model_catalog().variants;
        assert_eq!(
            preferred_tinyasr_variant_id(&variants, Some("fa"), Some("tinyasr-en-fa")).as_deref(),
            Some("tinyasr-en-fa")
        );
    }

    #[test]
    fn locale_language_labels_use_the_base_language_name() {
        assert_eq!(language_label("fa-IR"), "Persian");
        assert_eq!(language_label("en_US"), "English");
    }
}
