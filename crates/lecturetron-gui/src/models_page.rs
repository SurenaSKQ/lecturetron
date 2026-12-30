use super::*;

impl Workspace {
    pub(super) fn models_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(catalog) = self.model_catalog.as_ref() else {
            return self
                .placeholder_page(c, "Models Hub", "The model catalog is loading.")
                .into_any_element();
        };
        let variants = catalog.variants.clone();
        let runtimes = catalog.runtimes.clone();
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
                "Discover models and manage local downloads. Choose which model a project uses from its Run Center.",
            ))
            .children(variants.iter().map(|variant| {
                let variant_id = variant.id.clone();
                let keyboard_variant_id = variant.id.clone();
                let installed = find_local_model_artifact(&variant.id, "models")
                    .ok()
                    .flatten()
                    .is_some_and(|path| path.is_file());
                let runtime_ready = runtimes
                    .iter()
                    .find(|runtime| runtime.adapter == variant.adapter)
                    .is_some_and(|runtime| runtime.build_enabled);
                let memory_fit = self.diagnostics.as_ref().map_or_else(
                    || "VRAM fit unknown".to_owned(),
                    |diagnostics| model_memory_status(variant, &diagnostics.devices, None),
                );
                let languages = language_labels(variant);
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
                            .child("Supported languages"),
                    )
                    .child(
                        div()
                            .mt(px(4.))
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .gap(px(5.))
                            .children(languages.iter().map(|language| {
                                div()
                                    .px(px(7.))
                                    .py(px(3.))
                                    .bg(rgb(c.selected))
                                    .text_size(px(TYPE_MICRO))
                                    .child(language.clone())
                            })),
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
                    .when(!self.model_fetch_active, |this| {
                        this.child(
                            div()
                                .mt(px(10.))
                                .id(format!("hub-download-{}", variant.id))
                                .px(px(11.))
                                .py(px(7.))
                                .bg(rgb(c.blue))
                                .text_color(rgb(c.on_accent))
                                .cursor_pointer()
                                .focusable()
                                .aria_label(if installed {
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
                                .child(if installed {
                                    "Verify download"
                                } else {
                                    "Download model"
                                }),
                        )
                    })
            }))
            .into_any_element()
    }
}

pub(super) fn language_labels(variant: &ModelVariant) -> Vec<String> {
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
    let labels: Vec<_> = tags.iter().take(6).map(|tag| language_label(tag)).collect();
    if tags.len() <= 6 {
        return if labels.is_empty() {
            vec!["Multilingual".to_owned()]
        } else {
            labels
        };
    }
    let mut labels = labels;
    labels.push(format!("+{} more", tags.len() - 6));
    labels
}

fn language_label(tag: &str) -> String {
    match tag {
        "fa" => "Persian".to_owned(),
        "en" => "English".to_owned(),
        "ar" => "Arabic".to_owned(),
        "zh" => "Chinese".to_owned(),
        "yue" => "Cantonese".to_owned(),
        "hi" => "Hindi".to_owned(),
        "ur" => "Urdu".to_owned(),
        "es" => "Spanish".to_owned(),
        "fr" => "French".to_owned(),
        "de" => "German".to_owned(),
        "ru" => "Russian".to_owned(),
        "ja" => "Japanese".to_owned(),
        "ko" => "Korean".to_owned(),
        code => code.to_uppercase(),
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
        assert_eq!(labels.len(), 7);
    }
}
