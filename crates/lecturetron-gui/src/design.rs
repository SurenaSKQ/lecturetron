//! Reusable visual tokens and compact workspace components.

use gpui::prelude::*;
use gpui::{FontWeight, div, px, rgb};

/// Semantic colors for the Partow-inspired light and dark workspace themes.
#[derive(Clone, Copy)]
pub(super) struct Palette {
    pub(super) chrome: u32,
    pub(super) pane: u32,
    pub(super) paper: u32,
    pub(super) rail: u32,
    pub(super) line: u32,
    pub(super) ink: u32,
    pub(super) muted: u32,
    pub(super) blue: u32,
    pub(super) selected: u32,
    pub(super) teal: u32,
    pub(super) violet: u32,
    pub(super) white: u32,
    pub(super) red: u32,
    pub(super) amber: u32,
    pub(super) green: u32,
    pub(super) error_bg: u32,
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
            ink: 0x242925,
            muted: 0x555d58,
            blue: 0x185887,
            selected: 0xdae5ec,
            teal: 0x086861,
            violet: 0x674b87,
            white: 0xffffff,
            red: 0x992f31,
            amber: 0x87500c,
            green: 0x356247,
            error_bg: 0xf1dede,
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
            ink: 0xe4e8e6,
            muted: 0xabb5b4,
            blue: 0x91c9f0,
            selected: 0x293f50,
            teal: 0x86cec0,
            violet: 0xc7b1e5,
            white: 0x1f2426,
            red: 0xf5a3a0,
            amber: 0xe9bc76,
            green: 0x9bcdad,
            error_bg: 0x432c2d,
            on_accent: 0x16212a,
        }
    }
}

pub(super) fn stat_card(label: &'static str, value: String, c: Palette) -> impl IntoElement {
    div()
        .p(px(12.))
        .border_1()
        .border_color(rgb(c.line))
        .bg(rgb(c.white))
        .child(
            div()
                .text_size(px(11.))
                .text_color(rgb(c.muted))
                .child(label),
        )
        .child(
            div()
                .mt(px(6.))
                .text_size(px(18.))
                .font_weight(FontWeight::SEMIBOLD)
                .child(value),
        )
}

pub(super) fn status_badge(state: &str, c: Palette) -> impl IntoElement {
    let (color, label) = match state {
        "complete" => (c.green, "Complete".to_owned()),
        "running" => (c.blue, "Running".to_owned()),
        "paused" => (c.amber, "Paused".to_owned()),
        "cancelled" => (c.muted, "Cancelled".to_owned()),
        "failed" => (c.red, "Failed".to_owned()),
        _ => (c.muted, state.to_owned()),
    };
    div()
        .px(px(8.))
        .py(px(3.))
        .bg(rgb(color))
        .text_color(rgb(c.on_accent))
        .text_size(px(11.))
        .child(label)
}
