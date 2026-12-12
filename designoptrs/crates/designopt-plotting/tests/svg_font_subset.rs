//! Behavior of the embedded CMU Serif subset of an SVG figure.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::SvgPlot;

/// Return the bytes of standard base64 text with padding.
fn decode_base64(text: &str) -> Vec<u8> {
    let digit = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => panic!("not a base64 digit: {c}"),
    };
    let mut bytes = Vec::new();
    for chunk in text.as_bytes().chunks(4) {
        let digits: Vec<u8> = chunk
            .iter()
            .filter(|&&c| c != b'=')
            .map(|&c| digit(c))
            .collect();
        let value = digits.iter().enumerate().fold(0_u32, |value, (index, d)| {
            value | u32::from(*d) << (18 - 6 * index)
        });
        bytes.extend_from_slice(&value.to_be_bytes()[1..digits.len()]);
    }
    bytes
}

/// The embedded faces map every drawn character, including one above U+FFFF, and keep the figure.
#[test]
fn embedded_subset_maps_every_drawn_character_of_its_face() {
    let svg = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"300\" height=\"60\">\
        <g font-family=\"'CMU Serif'\"><text x=\"4\" y=\"20\">Good &amp; bad: 12 \u{2212}3 \u{1D703}<title>hover</title></text>\
        <text x=\"4\" y=\"40\"><tspan font-style=\"italic\">x</tspan><tspan baseline-shift=\"sub\" font-size=\"85%\">r1</tspan></text></g></svg>";
    let plot = SvgPlot {
        svg: svg.into(),
        plotted: 3,
        skipped: 1,
        hidden_back_faces: 0,
    };
    let embedded = plot.with_embedded_font().unwrap();
    assert_eq!((embedded.plotted, embedded.skipped), (3, 1));
    let fonts: Vec<(String, Vec<u8>)> = embedded
        .svg
        .split("font-style:")
        .skip(1)
        .map(|rule| {
            let style = rule.split(';').next().unwrap().to_string();
            let data = rule
                .split_once("base64,")
                .and_then(|(_, rest)| rest.split_once(')'))
                .unwrap()
                .0;
            (style, decode_base64(data))
        })
        .collect();
    assert_eq!(
        fonts
            .iter()
            .map(|(style, _)| style.as_str())
            .collect::<Vec<_>>(),
        ["normal", "italic"]
    );
    for (style, font) in &fonts {
        let face = ttf_parser::Face::parse(font, 0).expect("the subset is an OpenType font");
        // The mixed element puts all its characters in both faces.
        let drawn = if style == "italic" {
            "xr1"
        } else {
            "Good& bad:12\u{2212}3\u{1D703}xr1"
        };
        for character in drawn.chars() {
            let glyph = face.glyph_index(character);
            assert!(glyph.is_some(), "{style} subset lacks {character:?}");
            assert!(face.glyph_hor_advance(glyph.unwrap()).unwrap() > 0 || character == ' ');
        }
        // The hover text is not drawn, so its letters are not embedded.
        assert!(style == "italic" || face.glyph_index('v').is_none());
    }
    // Removing the inserted definitions gives back the figure.
    let start = embedded.svg.find("<defs><style>@font-face").unwrap();
    let end = embedded.svg[start..].find("</defs>").unwrap() + start + "</defs>".len();
    assert_eq!(
        format!("{}{}", &embedded.svg[..start], &embedded.svg[end..]),
        svg
    );
}

/// A lowercase Greek variable in a math span is math italic, and the embedded font draws it.
#[test]
fn greek_variable_is_math_italic_and_embedded() {
    let axes = designopt_plotting::AxesOptions {
        x_label: "step size $α$".into(),
        y_label: "Δ objective".into(),
        ..designopt_plotting::AxesOptions::default()
    };
    let plot = designopt_plotting::history_svg(
        &[1.0, 0.5],
        &designopt_plotting::FigureOptions::default(),
        &axes,
    )
    .unwrap();
    // The variable becomes the mathematical italic small alpha; the capital delta stays upright.
    assert!(plot.svg.contains("step size \u{1D6FC}"));
    assert!(plot.svg.contains("Δ objective"));
    let embedded = plot.with_embedded_font().unwrap();
    let rule = embedded
        .svg
        .split("@font-face{")
        .find(|rule| rule.starts_with("font-family:'DesignOpt Math Italic'"))
        .expect("the math italic face is embedded");
    let data = rule
        .split_once("base64,")
        .and_then(|(_, rest)| rest.split_once(')'))
        .unwrap()
        .0;
    let font = decode_base64(data);
    let face = ttf_parser::Face::parse(&font, 0).expect("the subset is an OpenType font");
    assert!(face.glyph_index('\u{1D6FC}').is_some());
}
