//! Private tests of the drawn weight of signs and of the nabla glyph.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{register_faces, weight_signs};
use resvg::{tiny_skia, usvg};

/// White halo of a label, as the stage views draw it.
const HALO: &str = " stroke=\"#ffffff\" stroke-width=\"2.5\" paint-order=\"stroke\"";

/// Return the darkest gray value (0 black, 255 white) in the pixel columns `[from, to)` em of one
/// line of `text` at 11 px with the text attributes `extra`, drawn at 2 raster pixels per pixel
/// from x = 2 px.
fn darkest(text: &str, extra: &str, from: f64, to: f64) -> u8 {
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"60\" height=\"24\">\
         <text x=\"2\" y=\"16\" font-family=\"'CMU Serif'\" font-size=\"11\" fill=\"#000000\"{extra}>{text}</text></svg>"
    );
    let mut options = usvg::Options::default();
    register_faces(options.fontdb_mut());
    let tree = usvg::Tree::from_str(&weight_signs(svg), &options).expect("the test SVG parses");
    let mut pixmap = tiny_skia::Pixmap::new(120, 48).expect("the raster has a size");
    pixmap.fill(tiny_skia::Color::WHITE);
    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(2.0, 2.0),
        &mut pixmap.as_mut(),
    );
    let columns = ((2.0 + from * 11.0) * 2.0) as u32..((2.0 + to * 11.0) * 2.0) as u32;
    (0..48)
        .flat_map(|y| columns.clone().map(move |x| (x, y)))
        .map(|(x, y)| pixmap.pixel(x, y).expect("inside the raster").green())
        .min()
        .unwrap_or(255)
}

/// A minus sign at a small text size draws near black, as its digits do.
#[test]
fn minus_sign_draws_as_dark_as_its_digits() {
    // The minus rule spans 0.057 to 0.719 em; "5" follows at 0.778 em.
    let sign = darkest("\u{2212}5", "", 0.15, 0.65);
    let digit = darkest("\u{2212}5", "", 0.8, 1.2);
    assert!(sign <= 100, "minus sign gray {sign}, digit gray {digit}");
}

/// A minus sign of a label with a white halo draws as dark as without the halo (issue 157).
#[test]
fn minus_sign_with_a_halo_draws_dark() {
    let plain = darkest("\u{2212}5", "", 0.15, 0.65);
    let halo = darkest("\u{2212}5", HALO, 0.15, 0.65);
    assert!(
        halo <= plain + 10,
        "halo minus gray {halo}, plain minus gray {plain}"
    );
}

/// A nabla stays the character U+2207 and draws with the bundled glyph.
#[test]
fn nabla_keeps_its_character_and_draws() {
    let markup = crate::label_markup("\u{2207}$f$", crate::TextInterpreter::Tex);
    assert!(
        markup.contains('\u{2207}') && !markup.contains('\u{394}'),
        "{markup}"
    );
    assert!(
        darkest("\u{2207}", "", 0.1, 0.75) < 64,
        "the nabla draws no ink"
    );
}
