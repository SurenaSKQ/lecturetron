//! Reusable visual tokens and compact workspace components.

use gpui::prelude::*;
use gpui::{FontWeight, div, px, rgb};

pub(super) const SPACE_TIGHT: f32 = 4.0;
pub(super) const SPACE_LABEL: f32 = 6.0;
pub(super) const SPACE_CONTROL: f32 = 8.0;
pub(super) const SPACE_CONTENT: f32 = 12.0;
pub(super) const SPACE_PANEL: f32 = 14.0;
pub(super) const SPACE_PAGE: f32 = 24.0;
pub(super) const CONTROL_SMALL_HEIGHT: f32 = 24.0;
pub(super) const CONTROL_HEIGHT: f32 = 28.0;
pub(super) const CONTROL_LARGE_HEIGHT: f32 = 48.0;
pub(super) const ROW_HEIGHT: f32 = 30.0;
pub(super) const RAIL_WIDTH: f32 = 64.0;
pub(super) const EXPLORER_WIDTH: f32 = 232.0;
pub(super) const INSPECTOR_WIDTH: f32 = 284.0;
pub(super) const COMPACT_INSPECTOR_WIDTH: f32 = 244.0;
pub(super) const BAR_HEIGHT: f32 = 42.0;
pub(super) const FOOTER_HEIGHT: f32 = 28.0;
pub(super) const TYPE_MICRO: f32 = 11.0;
pub(super) const TYPE_META: f32 = 12.0;
pub(super) const TYPE_BODY: f32 = 13.5;
pub(super) const TYPE_READING: f32 = 15.0;
pub(super) const TYPE_SECTION: f32 = 17.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct WorkspaceLayout {
    pub(super) compact: bool,
    pub(super) overview_columns: u16,
    pub(super) inspector_width: f32,
    pub(super) stack_overview_sections: bool,
}

impl WorkspaceLayout {
    pub(super) fn for_width(width: f32) -> Self {
        let compact = width <= 820.0;
        let narrow = width <= 1080.0;
        Self {
            compact,
            overview_columns: if narrow { 2 } else { 5 },
            inspector_width: if narrow {
                COMPACT_INSPECTOR_WIDTH
            } else {
                INSPECTOR_WIDTH
            },
            stack_overview_sections: narrow,
        }
    }
}

/// Semantic colors for the Partow-inspired light and dark workspace themes.
#[derive(Clone, Copy)]
pub(super) struct Palette {
    pub(super) chrome: u32,
    pub(super) pane: u32,
    pub(super) paper: u32,
    pub(super) rail: u32,
    pub(super) line: u32,
    pub(super) rule: u32,
    pub(super) control: u32,
    pub(super) hover: u32,
    pub(super) ink: u32,
    pub(super) muted: u32,
    pub(super) blue: u32,
    pub(super) blue_hover: u32,
    pub(super) blue_active: u32,
    pub(super) selected: u32,
    pub(super) teal: u32,
    pub(super) violet: u32,
    pub(super) white: u32,
    pub(super) red: u32,
    pub(super) amber: u32,
    pub(super) green: u32,
    pub(super) error_bg: u32,
    pub(super) warn_bg: u32,
    pub(super) surface_field: u32,
    pub(super) wave_silence: u32,
    pub(super) wave_speech: u32,
    pub(super) on_accent: u32,
}

impl Palette {
    pub(super) fn light() -> Self {
        Self {
            chrome: 0xe0e0e0,
            pane: 0xebebeb,
            paper: 0xf3f3f0,
            rail: 0xd9dad8,
            line: 0xbbbfbb,
            rule: 0xd3d5d1,
            control: 0x777c78,
            hover: 0xdddfdc,
            ink: 0x242925,
            muted: 0x555d58,
            blue: 0x185887,
            blue_hover: 0x124b76,
            blue_active: 0x0d3859,
            selected: 0xdae5ec,
            teal: 0x086861,
            violet: 0x674b87,
            white: 0xffffff,
            red: 0x992f31,
            amber: 0x87500c,
            green: 0x356247,
            error_bg: 0xf1dede,
            warn_bg: 0xf4e7cc,
            surface_field: 0xffffff,
            wave_silence: 0xd3d5d1,
            wave_speech: 0x555d58,
            on_accent: 0xffffff,
        }
    }

    pub(super) fn dark() -> Self {
        Self {
            chrome: 0x222729,
            pane: 0x2a3032,
            paper: 0x191d1f,
            rail: 0x1f2426,
            line: 0x4b5356,
            rule: 0x343c3f,
            control: 0x838e91,
            hover: 0x353d40,
            ink: 0xe4e8e6,
            muted: 0xabb5b4,
            blue: 0x91c9f0,
            blue_hover: 0xadd9f6,
            blue_active: 0x77b7e5,
            selected: 0x293f50,
            teal: 0x86cec0,
            violet: 0xc7b1e5,
            white: 0x1f2426,
            red: 0xf5a3a0,
            amber: 0xe9bc76,
            green: 0x9bcdad,
            error_bg: 0x432c2d,
            warn_bg: 0x3b3124,
            surface_field: 0x1f2426,
            wave_silence: 0x343c3f,
            wave_speech: 0x838e91,
            on_accent: 0x16212a,
        }
    }
}

pub(super) fn stat_card(label: &'static str, value: String, c: Palette) -> impl IntoElement {
    div()
        .p(px(SPACE_CONTENT))
        .border_1()
        .border_color(rgb(c.line))
        .bg(rgb(c.white))
        .child(
            div()
                .text_size(px(TYPE_MICRO))
                .text_color(rgb(c.muted))
                .child(label),
        )
        .child(
            div()
                .mt(px(SPACE_LABEL))
                .text_size(px(18.))
                .font_weight(FontWeight::SEMIBOLD)
                .child(value),
        )
}

pub(super) fn section_card(
    content_title: &'static str,
    content: impl IntoElement,
    c: Palette,
) -> impl IntoElement {
    div()
        .flex_1()
        .min_w_0()
        .p(px(SPACE_PANEL))
        .border_1()
        .border_color(rgb(c.line))
        .bg(rgb(c.white))
        .flex()
        .flex_col()
        .gap(px(SPACE_CONTENT))
        .child(
            div()
                .text_size(px(TYPE_MICRO))
                .text_color(rgb(c.muted))
                .child(content_title),
        )
        .child(content)
}

pub(super) fn status_badge(state: &str, c: Palette) -> impl IntoElement {
    let (color, background, label) = match state {
        "complete" => (c.green, c.white, "Complete".to_owned()),
        "running" => (c.blue, c.selected, "Running".to_owned()),
        "paused" => (c.amber, c.warn_bg, "Paused".to_owned()),
        "cancelled" => (c.muted, c.pane, "Cancelled".to_owned()),
        "failed" => (c.red, c.error_bg, "Failed".to_owned()),
        _ => (c.muted, c.pane, state.to_owned()),
    };
    div()
        .px(px(SPACE_CONTROL))
        .py(px(3.))
        .border_1()
        .border_color(rgb(color))
        .bg(rgb(background))
        .text_color(rgb(color))
        .text_size(px(TYPE_MICRO))
        .child(label)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_palette_colors_match_the_partow_light_and_dark_tokens() {
        let light = Palette::light();
        let dark = Palette::dark();

        assert_eq!(
            [
                light.hover,
                light.rule,
                light.control,
                light.blue_hover,
                light.blue_active,
                light.warn_bg,
                light.surface_field,
                light.wave_silence,
                light.wave_speech,
            ],
            [
                0xdddfdc, 0xd3d5d1, 0x777c78, 0x124b76, 0x0d3859, 0xf4e7cc, 0xffffff, 0xd3d5d1,
                0x555d58,
            ]
        );
        assert_eq!(
            [
                dark.hover,
                dark.rule,
                dark.control,
                dark.blue_hover,
                dark.blue_active,
                dark.warn_bg,
                dark.surface_field,
                dark.wave_silence,
                dark.wave_speech,
            ],
            [
                0x353d40, 0x343c3f, 0x838e91, 0xadd9f6, 0x77b7e5, 0x3b3124, 0x1f2426, 0x343c3f,
                0x838e91,
            ]
        );
    }
}
