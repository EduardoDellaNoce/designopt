//! Private tests of the text measurement with the bundled CMU Serif faces.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{register_faces, text_width};
use resvg::usvg;

/// Return the width in pixels that the renderer gives one line of text markup at 14 pixels.
fn rendered_width(markup: &str) -> f64 {
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"800\" height=\"40\">\
         <text x=\"0\" y=\"30\" font-family=\"'CMU Serif'\" font-size=\"14\">{markup}</text></svg>"
    );
    let mut options = usvg::Options::default();
    register_faces(options.fontdb_mut());
    let tree = usvg::Tree::from_str(&svg, &options).expect("the test SVG parses");
    let bounds = tree.root().abs_bounding_box().expect("the text is drawn");
    f64::from(bounds.width())
}

/// The measured width of Roman, italic, and subscript text matches the drawn width within 2 %.
#[test]
fn measured_width_matches_the_drawn_width_of_the_bundled_faces() {
    for markup in [
        "Solution box: 33 of 256 good",
        "<tspan font-style=\"italic\">V</tspan><tspan baseline-shift=\"sub\" font-size=\"85%\">ds</tspan> / volume (\u{2212}1.5 \u{00D7} 10)",
    ] {
        let (measured, drawn) = (text_width(markup, 14.0), rendered_width(markup));
        // The drawn box spans the ink of the glyphs; their side bearings and the kerning of the
        // font move it by a few tenths of a pixel.
        assert!(
            (measured - drawn).abs() <= 0.02 * drawn,
            "{markup:?}: measured {measured:.2} px, drawn {drawn:.2} px"
        );
    }
}
