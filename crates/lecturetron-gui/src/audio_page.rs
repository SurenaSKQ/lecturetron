use super::*;

impl Workspace {
    fn audio_source_selector(
        &self,
        snapshot: &WorkspaceSnapshot,
        selected_source_id: &str,
        c: Palette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(7.))
            .min_w_0()
            .px(px(16.))
            .py(px(8.))
            .border_b_1()
            .border_color(rgb(c.line))
            .child(div().text_color(rgb(c.muted)).child("Audio source"))
            .child(
                div()
                    .id("audio-source-list")
                    .flex_1()
                    .min_w_0()
                    .overflow_x_scroll()
                    .child(
                        div()
                            .flex_none()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(7.))
                            .children(snapshot.sources.iter().map(|item| {
                                let source_id = item.id.as_str().to_owned();
                                let keyboard_source_id = source_id.clone();
                                let selected = item.id.as_str() == selected_source_id;
                                div()
                                    .id(format!("select-audio-source-{}", item.id.as_str()))
                                    .flex_shrink_0()
                                    .px(px(9.))
                                    .py(px(5.))
                                    .border_1()
                                    .border_color(rgb(if selected { c.blue } else { c.line }))
                                    .bg(rgb(if selected { c.selected } else { c.paper }))
                                    .when(!selected, |this| {
                                        this.hover(|style| style.bg(rgb(c.hover)))
                                    })
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| {
                                        style.border_2().border_color(rgb(c.blue))
                                    })
                                    .aria_label(format!(
                                        "Select audio source {}{}",
                                        item.original_name,
                                        if selected { ", selected" } else { "" }
                                    ))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.select_audio_source(&source_id, cx);
                                    }))
                                    .on_key_down(cx.listener(
                                        move |this, event: &KeyDownEvent, _, cx| {
                                            if is_activation_key(&event.keystroke.key) {
                                                this.select_audio_source(&keyboard_source_id, cx);
                                            }
                                        },
                                    ))
                                    .child(item.original_name.clone())
                            })),
                    ),
            )
    }

    pub(super) fn audio_page(&self, c: Palette, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(snapshot) = self.snapshot.as_ref() else {
            return self
                .placeholder_page(
                    c,
                    "Audio workspace",
                    "Choose a project to inspect its audio.",
                )
                .into_any_element();
        };
        let Some(source) = self.current_source() else {
            return self
                .placeholder_page(
                    c,
                    "Audio workspace",
                    "Add an audio source before opening the timeline.",
                )
                .into_any_element();
        };
        let Some(waveform) = self.waveform.as_ref() else {
            let message = if self.waveform_loading {
                "Analyzing project audio files one by one in the background…"
            } else {
                "Waveform is not available. Retry the analysis from this page."
            };
            let selected_source_id = source.id.as_str().to_owned();
            return div()
                .id("audio-waveform-loading-workspace")
                .size_full()
                .flex()
                .flex_col()
                .min_h_0()
                .child(
                    div()
                        .p(px(20.))
                        .border_b_1()
                        .border_color(rgb(c.line))
                        .flex()
                        .flex_col()
                        .gap(px(SPACE_TIGHT))
                        .child(
                            div()
                                .text_size(px(TYPE_SECTION))
                                .font_weight(FontWeight::BOLD)
                                .child("Audio workspace"),
                        )
                        .child(
                            div()
                                .text_color(rgb(c.muted))
                                .child(format!("{} · waveform loading", source.original_name)),
                        ),
                )
                .when(snapshot.sources.len() > 1, |this| {
                    this.child(self.audio_source_selector(snapshot, &selected_source_id, c, cx))
                })
                .child(
                    div()
                        .px(px(16.))
                        .py(px(10.))
                        .text_size(px(TYPE_META))
                        .text_color(rgb(c.muted))
                        .child(message),
                )
                .when(self.waveform_loading, |this| {
                    this.child(
                        div()
                            .id("waveform-loading-skeleton")
                            .mx(px(16.))
                            .mt(px(4.))
                            .h(px(92.))
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(2.))
                            .p(px(10.))
                            .bg(rgb(c.white))
                            .border_1()
                            .border_color(rgb(c.line))
                            .children((0..96).map(|index| {
                                let height = 10. + ((index * 37 % 53) as f32);
                                div().flex_1().h(px(height)).bg(rgb(if index % 4 == 0 {
                                    c.hover
                                } else {
                                    c.line
                                }))
                            })),
                    )
                })
                .when(!self.waveform_loading, |this| {
                    this.child(
                        div()
                            .id("retry-waveform-load")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Retry waveform analysis")
                            .on_click(cx.listener(|this, _, _, cx| this.load_waveform(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if is_activation_key(&event.keystroke.key) {
                                    this.load_waveform(cx);
                                }
                            }))
                            .child("Retry waveform"),
                    )
                })
                .into_any_element();
        };
        let duration = waveform.duration_seconds;
        let stride = (waveform.buckets.len().saturating_add(799) / 800).max(1);
        let transcript = self.transcript.as_ref();
        let segment_total = transcript.map_or(0, |item| item.segments.len());
        let segment_start = self.segment_offset.min(segment_total);
        let segment_end = segment_start
            .saturating_add(AUDIO_SEGMENT_PAGE_SIZE)
            .min(segment_total);
        let range_ms = self.selected_range_ms();
        let is_playing = self
            .playback
            .as_ref()
            .is_some_and(AudioPlayback::is_playing);
        let selected_source_id = source.id.as_str().to_owned();
        div()
            .id("audio-workspace")
            .size_full()
            .flex()
            .flex_col()
            .min_h_0()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .p(px(20.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(SPACE_TIGHT))
                            .child(
                                div()
                                    .text_size(px(21.))
                                    .font_weight(FontWeight::BOLD)
                                    .child("Audio & timeline"),
                            )
                            .child(div().text_color(rgb(c.muted)).child(format!(
                                "{} · {} segments",
                                source.original_name,
                                transcript.map_or(0, |item| item.segments.len())
                            ))),
                    )
                    .child(div().font_weight(FontWeight::SEMIBOLD).child(format!(
                        "{} / {}",
                        format_timestamp(self.playhead_seconds),
                        format_timestamp(duration)
                    ))),
            )
            .when(snapshot.sources.len() > 1, |this| {
                this.child(self.audio_source_selector(snapshot, &selected_source_id, c, cx))
            })
            .when(self.waveform_loading, |this| {
                this.child(
                    div()
                        .px(px(16.))
                        .py(px(5.))
                        .text_size(px(TYPE_META))
                        .text_color(rgb(c.muted))
                        .child("Preparing waveforms for the remaining project audio in the background…"),
                )
            })
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.))
                    .px(px(16.))
                    .py(px(9.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .id("audio-play-toggle")
                            .px(px(12.))
                            .py(px(6.))
                            .bg(rgb(c.blue))
                            .text_color(rgb(c.white))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(if is_playing { "Pause audio" } else { "Play audio" })
                            .on_click(cx.listener(|this, _, _, cx| this.toggle_playback(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.toggle_playback(cx);
                                }
                            }))
                            .child(if is_playing { "Pause" } else { "Play" }),
                    )
                    .child(
                        div()
                            .id("audio-seek-back")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Seek backward five seconds")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.select_audio_position(this.playhead_seconds - 5.0, window, cx)
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.select_audio_position(this.playhead_seconds - 5.0, window, cx);
                                }
                            }))
                            .child("−5s"),
                    )
                    .child(
                        div()
                            .id("audio-seek-forward")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Seek forward five seconds")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.select_audio_position(this.playhead_seconds + 5.0, window, cx)
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.select_audio_position(this.playhead_seconds + 5.0, window, cx);
                                }
                            }))
                            .child("+5s"),
                    )
                    .child(
                        div()
                            .id("audio-playback-speed")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!("Playback speed {} times; activate to change", self.playback_speed))
                            .on_click(cx.listener(|this, _, _, cx| this.cycle_playback_speed(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.cycle_playback_speed(cx);
                                }
                            }))
                            .child(format!("{}×", self.playback_speed)),
                    )
                    .child(
                        div()
                            .id("audio-range-in")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Mark audio range start at playhead")
                            .on_click(cx.listener(|this, _, _, cx| this.mark_range_start(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.mark_range_start(cx);
                                }
                            }))
                            .child("Mark in"),
                    )
                    .child(
                        div()
                            .id("audio-range-out")
                            .px(px(10.))
                            .py(px(6.))
                            .border_1()
                            .border_color(rgb(c.line))
                            .cursor_pointer()
                            .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label("Mark audio range end at playhead")
                            .on_click(cx.listener(|this, _, _, cx| this.mark_range_end(cx)))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                    this.mark_range_end(cx);
                                }
                            }))
                            .child("Mark out"),
                    )
                    .when(range_ms.is_some(), |this| {
                        this.child(
                            div()
                                .id("audio-export-range")
                                .px(px(10.))
                                .py(px(6.))
                                .bg(rgb(c.violet))
                                .text_color(rgb(c.white))
                                .cursor_pointer()
                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Export the selected audio range")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.page = Page::Exports;
                                    cx.notify();
                                }))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                        this.page = Page::Exports;
                                        cx.notify();
                                    }
                                }))
                                .child("Export range"),
                        )
                    })
                    .when(range_ms.is_some(), |this| {
                        this.child(
                            div()
                                .id("audio-loop-range")
                                .px(px(10.))
                                .py(px(6.))
                                .border_1()
                                .border_color(rgb(if self.loop_range_enabled {
                                    c.blue
                                } else {
                                    c.line
                                }))
                                .bg(rgb(if self.loop_range_enabled {
                                    c.selected
                                } else {
                                    c.paper
                                }))
                                .cursor_pointer()
                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label(if self.loop_range_enabled {
                                    "Stop looping selected range"
                                } else {
                                    "Loop selected range"
                                })
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.toggle_range_loop(cx);
                                }))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                        this.toggle_range_loop(cx);
                                    }
                                }))
                                .child(if self.loop_range_enabled {
                                    "Stop range loop"
                                } else {
                                    "Loop range"
                                }),
                        )
                    })
                    .when(range_ms.is_some(), |this| {
                        this.child(
                            div()
                                .id("audio-review-range")
                                .px(px(10.))
                                .py(px(6.))
                                .border_1()
                                .border_color(rgb(c.line))
                                .cursor_pointer()
                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Review transcript segments in selected range")
                                .on_click(cx.listener(|this, _, _, cx| this.review_audio_range(cx)))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                        this.review_audio_range(cx);
                                    }
                                }))
                                .child("Review range"),
                        )
                        .child(
                            div()
                                .id("transcribe-selected-range")
                                .px(px(10.))
                                .py(px(6.))
                                .bg(rgb(c.violet))
                                .text_color(rgb(c.white))
                                .cursor_pointer()
                                .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                .aria_label("Transcribe selected audio range")
                                .on_click(cx.listener(|this, _, _, cx| this.start_audio_range_run(cx)))
                                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                    if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                        this.start_audio_range_run(cx);
                                    }
                                }))
                                .child("Transcribe range"),
                        )
                    })
                    .when(
                        self.range_start_seconds.is_some() || self.range_end_seconds.is_some(),
                        |this| {
                            this.child(
                                div()
                                    .id("audio-range-clear")
                                    .px(px(10.))
                                    .py(px(6.))
                                    .border_1()
                                    .border_color(rgb(c.line))
                                    .cursor_pointer()
                                    .focusable().focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label("Clear selected audio range")
                                    .on_click(cx.listener(|this, _, _, cx| this.clear_audio_range(cx)))
                                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                        if matches!(event.keystroke.key.as_str(), "enter" | "space") {
                                            this.clear_audio_range(cx);
                                        }
                                    }))
                                    .child("Clear range"),
                            )
                        },
                    ),
            )
            .child(
                div()
                    .px(px(16.))
                    .py(px(4.))
                    .text_size(px(10.))
                    .text_color(rgb(c.muted))
                    .child("Space play/pause · ←/→ seek 5s · Home/End jump · [ / ] speed · L loop range"),
            )
            .child(
                div()
                    .p(px(16.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .child(
                        div()
                            .id("waveform-timeline")
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(1.))
                            .h(px(92.))
                            .p(px(8.))
                            .bg(rgb(c.white))
                            .border_1()
                            .border_color(rgb(c.line))
                            .focusable()
                            .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                            .aria_label(format!(
                                "Audio waveform at {}; use left and right arrows to seek five seconds, Home and End to jump",
                                format_timestamp(self.playhead_seconds)
                            ))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                                let duration = this
                                    .waveform
                                    .as_ref()
                                    .map_or(0.0, |waveform| waveform.duration_seconds);
                                if let Some(seconds) = audio_seek_target(
                                    event.keystroke.key.as_str(),
                                    this.playhead_seconds,
                                    duration,
                                ) {
                                    cx.stop_propagation();
                                    this.select_audio_position(seconds, window, cx);
                                }
                            }))
                            .children(waveform.buckets.chunks(stride).enumerate().map(
                                |(index, buckets)| {
                                    let amplitude = buckets
                                        .iter()
                                        .map(|bucket| bucket.max.abs().max(bucket.min.abs()))
                                        .fold(0.0_f32, f32::max);
                                    let seek_to = buckets.first().map_or(0.0, |bucket| {
                                        bucket.start_seconds + bucket.duration_seconds / 2.0
                                    });
                                    let height = px(8. + amplitude.clamp(0.0, 1.0) * 66.0);
                                    let active = self.playhead_seconds
                                        >= buckets
                                            .first()
                                            .map_or(0.0, |bucket| bucket.start_seconds)
                                        && self.playhead_seconds
                                            < buckets.last().map_or(0.0, |bucket| {
                                                bucket.start_seconds + bucket.duration_seconds
                                            });
                                    let bucket_start =
                                        buckets.first().map_or(0.0, |bucket| bucket.start_seconds);
                                    let bucket_end = buckets.last().map_or(0.0, |bucket| {
                                        bucket.start_seconds + bucket.duration_seconds
                                    });
                                    let in_range = range_ms.is_some_and(|(start, end)| {
                                        start as f64 / 1000.0 < bucket_end
                                            && end as f64 / 1000.0 > bucket_start
                                    });
                                    div()
                                        .id(format!("waveform-column-{index}"))
                                        .flex_1()
                                        .h(height)
                                        .bg(rgb(if in_range {
                                            c.violet
                                        } else if active {
                                            c.blue
                                        } else if amplitude > 0.01 {
                                            c.wave_speech
                                        } else {
                                            c.wave_silence
                                        }))
                                        .cursor_pointer()
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            this.select_audio_position(seek_to, window, cx);
                                        }))
                                },
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .mt(px(5.))
                            .text_size(px(10.))
                            .text_color(rgb(c.muted))
                            .child("00:00:00")
                            .child(format_timestamp(duration)),
                    ),
            )
            .child(
                div()
                    .px(px(16.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(rgb(c.line))
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .child(if segment_total == 0 {
                        "No transcript segments".to_owned()
                    } else {
                        format!(
                            "Transcript segments {}–{} of {}",
                            segment_start + 1,
                            segment_end,
                            segment_total
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(SPACE_LABEL))
                            .when(segment_start > 0, |this| {
                                this.child(
                                    div()
                                        .id("audio-segments-previous")
                                        .px(px(9.))
                                        .py(px(5.))
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .cursor_pointer()
                                        .focusable()
                                        .focus_visible(|style| {
                                            style.border_2().border_color(rgb(c.blue))
                                        })
                                        .aria_label("Show previous transcript segment page")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.segment_offset = this
                                                .segment_offset
                                                .saturating_sub(AUDIO_SEGMENT_PAGE_SIZE);
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(
                                            |this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.segment_offset = this
                                                        .segment_offset
                                                        .saturating_sub(AUDIO_SEGMENT_PAGE_SIZE);
                                                    cx.notify();
                                                }
                                            },
                                        ))
                                        .child("Previous"),
                                )
                            })
                            .when(segment_end < segment_total, |this| {
                                this.child(
                                    div()
                                        .id("audio-segments-next")
                                        .px(px(9.))
                                        .py(px(5.))
                                        .border_1()
                                        .border_color(rgb(c.line))
                                        .cursor_pointer()
                                        .focusable()
                                        .focus_visible(|style| {
                                            style.border_2().border_color(rgb(c.blue))
                                        })
                                        .aria_label("Show next transcript segment page")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.segment_offset = this
                                                .segment_offset
                                                .saturating_add(AUDIO_SEGMENT_PAGE_SIZE);
                                            cx.notify();
                                        }))
                                        .on_key_down(cx.listener(
                                            |this, event: &KeyDownEvent, _, cx| {
                                                if is_activation_key(&event.keystroke.key) {
                                                    this.segment_offset = this
                                                        .segment_offset
                                                        .saturating_add(AUDIO_SEGMENT_PAGE_SIZE);
                                                    cx.notify();
                                                }
                                            },
                                        ))
                                        .child("Next"),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .id("audio-segment-list")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .scrollbar_width(px(12.))
                    .children(
                        transcript
                            .into_iter()
                            .flat_map(|snapshot| {
                                snapshot
                                    .segments
                                    .iter()
                                    .skip(segment_start)
                                    .take(AUDIO_SEGMENT_PAGE_SIZE)
                            })
                            .map(|segment| {
                                let selected = self.selected_segment_id.as_deref()
                                    == Some(segment.id.as_str());
                                let seek_to = segment.start_seconds;
                                let segment_id = segment.id.as_str().to_owned();
                                let key_segment_id = segment_id.clone();
                                div()
                                    .id(format!("audio-segment-{}", segment.id.as_str()))
                                    .flex()
                                    .flex_row()
                                    .items_start()
                                    .gap(px(10.))
                                    .px(px(14.))
                                    .py(px(7.))
                                    .border_b_1()
                                    .border_color(rgb(c.line))
                                    .bg(rgb(if selected { c.selected } else { c.paper }))
                                    .when(!selected, |this| {
                                        this.hover(|style| style.bg(rgb(c.hover)))
                                    })
                                    .cursor_pointer()
                                    .focusable()
                                    .focus_visible(|style| style.border_2().border_color(rgb(c.blue)))
                                    .aria_label(format!(
                                        "Select audio segment at {}, {}",
                                        format_timestamp(seek_to),
                                        compact_diff_text(Some(&segment.text))
                                    ))
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.select_transcript_segment(&segment_id, seek_to, window, cx);
                                    }))
                                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, window, cx| {
                                        if is_activation_key(&event.keystroke.key) {
                                            this.select_transcript_segment(&key_segment_id, seek_to, window, cx);
                                        }
                                    }))
                                    .child(
                                        div()
                                            .w(px(88.))
                                            .flex_shrink_0()
                                            .text_size(px(TYPE_MICRO))
                                            .text_color(rgb(c.muted))
                                            .child(format_timestamp(segment.start_seconds)),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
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
                            }),
                    ),
            )
            .into_any_element()
    }
}
