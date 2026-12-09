//! Bundled Computer Modern text faces and the text measurement of the figure layout.
//!
//! The figures write their text in the font stack [`crate::style::FONT_FAMILY`], with CMU Serif
//! first. CMU Serif (Computer Modern Unicode) is the Unicode version of Computer Modern, the
//! default font of LaTeX documents, so a figure and the text of a LaTeX paper share one typeface.
//! The crate bundles two faces of it, Roman and Italic, under the SIL Open Font License 1.1 (the
//! files and the license are in the `fonts` folder of the crate). The faces serve three purposes:
//!
//! - Layout measures text with their glyph advance widths ([`text_width`]), so the room that a
//!   figure reserves for a label is the width that the label takes in CMU Serif.
//! - The PNG writer (`FigureExporter`) and the GIF writer register them with the renderer, so a
//!   raster copy draws CMU Serif on every machine, also without installed fonts.
//! - [`crate::SvgPlot::with_embedded_font`] embeds the glyphs that an SVG uses, so the SVG shows
//!   CMU Serif in every viewer.
//!
//! An SVG without the embedded font names the font only. A viewer without CMU Serif takes the
//! next font of the stack. Latin Modern Roman has the same widths. The Times-like fallbacks are
//! narrower, so text never runs past the room that layout reserved for it.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::OnceLock;
use ttf_parser::Face;

/// CMU Serif Roman (`cmunrm.otf` of the cm-unicode 0.7.0 release on CTAN), OpenType with
/// compact font format (CFF) outlines.
pub(crate) const SERIF_ROMAN: &[u8] = include_bytes!("../fonts/cmunrm.otf");

/// CMU Serif Italic (`cmunti.otf` of the same release).
pub(crate) const SERIF_ITALIC: &[u8] = include_bytes!("../fonts/cmunti.otf");

/// Advance width in em of a character that the bundled face does not have.
///
/// A viewer draws such a character from a fallback font. 0.8 em is at least the advance of the
/// usual cases (≤, ≥, ∞, and the Unicode subscript and superscript digits) in Times New Roman,
/// Liberation Serif, and Latin Modern Roman, so layout keeps enough room for it.
pub(crate) const FALLBACK_ADVANCE: f64 = 0.8;

/// Return the parsed Roman face (`italic` false) or Italic face (`italic` true).
fn face(italic: bool) -> &'static Face<'static> {
    static ROMAN: OnceLock<Face<'static>> = OnceLock::new();
    static ITALIC: OnceLock<Face<'static>> = OnceLock::new();
    if italic {
        ITALIC.get_or_init(|| Face::parse(SERIF_ITALIC, 0).expect("the bundled italic face parses"))
    } else {
        ROMAN.get_or_init(|| Face::parse(SERIF_ROMAN, 0).expect("the bundled roman face parses"))
    }
}

/// Return the advance width of `character` in em: its glyph advance in the Roman or Italic face
/// divided by the units per em of the face. A format character without width, such as the word
/// joiner U+2060, gives 0; a character without a glyph gives [`FALLBACK_ADVANCE`].
pub(crate) fn advance(character: char, italic: bool) -> f64 {
    if matches!(character, '\u{200B}'..='\u{200F}' | '\u{2060}'..='\u{2064}' | '\u{FEFF}') {
        return 0.0;
    }
    let face = face(italic);
    face.glyph_index(character)
        .and_then(|glyph| face.glyph_hor_advance(glyph))
        .map_or(FALLBACK_ADVANCE, |units| {
            f64::from(units) / f64::from(face.units_per_em())
        })
}

/// Return the character of an XML entity body (the text between `&` and `;`), such as `amp`,
/// `#8722`, or `#x2212`; `None` for another name.
fn entity_character(body: &str) -> Option<char> {
    match body {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ => {
            let number = body.strip_prefix('#')?;
            let code = match number.strip_prefix(['x', 'X']) {
                Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                None => number.parse().ok()?,
            };
            char::from_u32(code)
        }
    }
}

/// Call `visit(character, italic, factor)` for every visible character of SVG text markup.
///
/// `factor` is the product of the relative sizes (`font-size="85%"`) of the open `tspan`
/// elements, and `italic` tells whether an open `tspan` sets `font-style="italic"`. Entities are
/// decoded. The text of a `<title>` element, which a viewer shows only on hover, is skipped.
pub(crate) fn visit_text(markup: &str, mut visit: impl FnMut(char, bool, f64)) {
    // (italic, factor) of the base text and of each open tspan.
    let mut spans = vec![(false, 1.0)];
    let mut in_title = false;
    let mut rest = markup;
    while let Some(c) = rest.chars().next() {
        if c == '<' {
            let end = rest.find('>').map_or(rest.len(), |e| e + 1);
            let tag = &rest[..end];
            let (italic, factor) = *spans.last().expect("the base span stays");
            if tag.starts_with("</tspan") {
                if spans.len() > 1 {
                    spans.pop();
                }
            } else if tag.starts_with("<tspan") {
                let relative = attribute(tag, "font-size")
                    .and_then(|value| value.strip_suffix('%'))
                    .and_then(|percent| percent.parse::<f64>().ok())
                    .map_or(1.0, |percent| percent / 100.0);
                let style = attribute(tag, "font-style");
                let italic = style.map_or(italic, |style| style == "italic");
                spans.push((italic, factor * relative));
            } else if tag.starts_with("<title") {
                in_title = true;
            } else if tag.starts_with("</title") {
                in_title = false;
            }
            rest = &rest[end..];
            continue;
        }
        let (character, length) = match rest.strip_prefix('&').and_then(|body| {
            let end = body.find(';')?;
            Some((entity_character(&body[..end])?, end + 2))
        }) {
            Some(decoded) => decoded,
            None => (c, c.len_utf8()),
        };
        if !in_title {
            let (italic, factor) = *spans.last().expect("the base span stays");
            visit(character, italic, factor);
        }
        rest = &rest[length..];
    }
}

/// Return the value of the attribute `name` of an XML start tag, without its quotes.
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let start = tag.find(&format!(" {name}=\""))? + name.len() + 3;
    let length = tag[start..].find('"')?;
    Some(&tag[start..start + length])
}

/// Return the drawn width in pixels of SVG text markup at `size` pixels, in CMU Serif.
///
/// The width is the sum of the glyph advance widths of the bundled Roman face, or of the Italic
/// face inside a `tspan` with `font-style="italic"`. A `tspan` with a relative `font-size` (a
/// subscript or superscript) counts at that smaller size. Tags, entities, and `<title>` text count
/// as [`visit_text`] reads them. A character without a glyph takes [`FALLBACK_ADVANCE`].
///
/// The renderer also applies the kerning pairs of the font, which the sum leaves out. Kerning
/// changes the width of a label by about one percent; most pairs narrow it.
pub(crate) fn text_width(markup: &str, size: f64) -> f64 {
    let mut em = 0.0;
    visit_text(markup, |character, italic, factor| {
        em += factor * advance(character, italic);
    });
    em * size
}

/// Register the bundled Roman and Italic faces with the font database of the renderer.
///
/// The faces are added beside the system fonts, which still serve the characters that CMU Serif
/// does not have. The database shares the bytes of the faces; it copies nothing.
#[cfg(any(feature = "figure-export", feature = "gif-export"))]
pub(crate) fn register_faces(database: &mut resvg::usvg::fontdb::Database) {
    for face in [SERIF_ROMAN, SERIF_ITALIC] {
        database.load_font_source(resvg::usvg::fontdb::Source::Binary(std::sync::Arc::new(
            face,
        )));
    }
}

#[cfg(all(test, feature = "figure-export"))]
#[path = "../tests/private/text_measurement.rs"]
mod text_measurement;
