//! Bundled Computer Modern text faces and the text measurement of the figure layout.
//!
//! The figures write their text in the font stack [`crate::style::FONT_FAMILY`], with CMU Serif
//! first. CMU Serif (Computer Modern Unicode) is the Unicode version of Computer Modern, the
//! default font of LaTeX documents, so a figure and the text of a LaTeX paper share one typeface.
//! The crate bundles two faces of it, Roman and Italic, under the SIL Open Font License 1.1 (the
//! files and the license are in the `fonts` folder of the crate).
//!
//! CMU Serif has no mathematics italic face, and its text italic α reads as the letter a. A Greek
//! variable is therefore a mathematical italic letter (U+1D6FC to U+1D71B), which the third bundled
//! face draws: "DesignOpt Math Italic", the Greek math italic letters of Latin Modern Math, under
//! the GUST Font License. Latin Modern Math continues Computer Modern, so the letters are those of
//! TeX. The faces serve three purposes:
//!
//! - Layout measures text with their glyph advance widths ([`text_width`]), so the room that a
//!   figure reserves for a label is the width that the label takes in these faces.
//! - The PNG writer (`FigureExporter`) and the GIF writer register them with the renderer, so a
//!   raster copy draws them on every machine, also without installed fonts.
//! - [`crate::SvgPlot::with_embedded_font`] embeds the glyphs that an SVG uses, so the SVG shows
//!   these faces in every viewer.
//!
//! An SVG without the embedded font names the font only. A viewer without CMU Serif takes the
//! next font of the stack. Latin Modern Roman has the same widths. The Times-like fallbacks are
//! narrower, so text never runs past the room that layout reserved for it. A viewer without the
//! math italic face draws a mathematical italic letter from a mathematics font of the system, such
//! as Cambria Math.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::OnceLock;
use ttf_parser::Face;

/// CMU Serif Roman (`cmunrm.otf` of the cm-unicode 0.7.0 release on CTAN), OpenType with
/// compact font format (CFF) outlines.
pub(crate) const SERIF_ROMAN: &[u8] = include_bytes!("../fonts/cmunrm.otf");

/// CMU Serif Italic (`cmunti.otf` of the same release).
pub(crate) const SERIF_ITALIC: &[u8] = include_bytes!("../fonts/cmunti.otf");

/// The Greek mathematical italic letters of Latin Modern Math 1.959, OpenType with compact font
/// format (CFF) outlines (see the `fonts/README.md` file of the crate).
pub(crate) const MATH_ITALIC: &[u8] = include_bytes!("../fonts/DesignOptMathItalic-Regular.otf");

/// Family name of the math italic face ([`MATH_ITALIC`]), a name of [`crate::style::FONT_FAMILY`].
pub(crate) const MATH_ITALIC_FAMILY: &str = "DesignOpt Math Italic";

/// Return the mathematical italic letter of a lowercase Greek letter or Greek symbol variant, such
/// as U+1D6FC "𝛼" for "α"; `None` for another character, such as a capital Greek letter, which
/// TeX keeps upright.
pub(crate) fn math_italic(character: char) -> Option<char> {
    let code = match character {
        'α'..='ω' => 0x1D6FC + (u32::from(character) - u32::from('α')),
        'ϵ' => 0x1D716,
        'ϑ' => 0x1D717,
        'ϰ' => 0x1D718,
        'ϕ' => 0x1D719,
        'ϱ' => 0x1D71A,
        'ϖ' => 0x1D71B,
        _ => return None,
    };
    char::from_u32(code)
}

/// Return true for a character that the math italic face draws: a letter from U+1D6FC to U+1D71B
/// that the Roman face lacks. The Roman face has the italic theta U+1D703, which comes first in the
/// font stack, so a viewer draws it from CMU Serif.
fn is_math_italic(character: char) -> bool {
    ('\u{1D6FC}'..='\u{1D71B}').contains(&character) && face(false).glyph_index(character).is_none()
}

/// Return the parsed math italic face.
fn math_face() -> &'static Face<'static> {
    static MATH: OnceLock<Face<'static>> = OnceLock::new();
    MATH.get_or_init(|| Face::parse(MATH_ITALIC, 0).expect("the bundled math italic face parses"))
}

/// Advance width in em of a character that the bundled face does not have.
///
/// A viewer draws such a character from a fallback font. 0.8 em is at least the advance of the
/// usual cases (≤, ≥, ∞, and the Unicode subscript and superscript digits) in Times New Roman,
/// Liberation Serif, and Latin Modern Roman, so layout keeps enough room for it.
pub(crate) const FALLBACK_ADVANCE: f64 = 0.8;

/// Return the italic correction of `character` in em: how far its Italic glyph reaches past its
/// advance, or 0 for a glyph within its advance or a character without a glyph.
///
/// TeX adds this space after an italic letter that an upright character follows, so the slanted
/// top of the letter does not touch the next glyph.
pub(crate) fn italic_correction(character: char) -> f64 {
    let face = face(true);
    face.glyph_index(character)
        .and_then(|glyph| {
            Some((
                face.glyph_bounding_box(glyph)?,
                face.glyph_hor_advance(glyph)?,
            ))
        })
        .map_or(0.0, |(bounds, advance)| {
            (f64::from(bounds.x_max) - f64::from(advance)).max(0.0) / f64::from(face.units_per_em())
        })
}

/// Return how much wider the left side bearing of the Italic glyph of `character` is than that of
/// its Roman glyph, in em; 0 when the Italic bearing is not wider or a glyph is missing.
///
/// CMU Serif Italic is a text face: its letters start further right than the letters of a
/// mathematics italic face, so an italic letter after an upright symbol, such as the slash of
/// "V_j/V", stands apart from it.
pub(crate) fn italic_extra_bearing(character: char) -> f64 {
    let bearing = |italic: bool| {
        let face = face(italic);
        face.glyph_index(character)
            .and_then(|glyph| face.glyph_bounding_box(glyph))
            .map(|bounds| f64::from(bounds.x_min) / f64::from(face.units_per_em()))
    };
    match (bearing(true), bearing(false)) {
        (Some(italic), Some(roman)) => (italic - roman).max(0.0),
        _ => 0.0,
    }
}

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

/// Family name of the nabla face ([`nabla_face`]), the second name of [`crate::style::FONT_FAMILY`].
pub(crate) const NABLA_FAMILY: &str = "DesignOpt Nabla";

/// Return a TrueType font with one glyph: the nabla "∇" (U+2207), drawn as the capital delta of
/// the bundled Roman face turned by 180 degrees.
///
/// CMU Serif has no nabla, and the Computer Modern nabla is the turned delta. A text keeps the
/// character U+2207, so a screen reader, a search, and a copy read "∇"; this face draws it. The
/// renderer takes it as the fallback face of that one character (see [`register_faces`]), and an
/// embedded SVG font names it after CMU Serif in the font stack. The face is a Modified Version of
/// CMU Serif under the SIL Open Font License 1.1, so it carries another family name ([`NABLA_FAMILY`]),
/// the copyright of CMU Serif, and the license.
///
/// TrueType outlines are quadratic. Each cubic segment of the delta becomes four quadratic
/// segments, each through the start, middle, and end points of its part of the cubic; the corners
/// of the delta are small, so the difference is below one font unit.
pub(crate) fn nabla_face() -> &'static [u8] {
    static FACE: OnceLock<Vec<u8>> = OnceLock::new();
    FACE.get_or_init(build_nabla_face)
}

/// Collects the contours of a glyph outline as TrueType points (x, y, on curve).
#[derive(Default)]
struct Contours {
    contours: Vec<Vec<(f64, f64, bool)>>,
}

impl Contours {
    fn last(&self) -> (f64, f64) {
        self.contours
            .last()
            .and_then(|c| c.last())
            .map_or((0.0, 0.0), |p| (p.0, p.1))
    }
}

impl ttf_parser::OutlineBuilder for Contours {
    fn move_to(&mut self, x: f32, y: f32) {
        self.contours.push(vec![(f64::from(x), f64::from(y), true)]);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        if let Some(contour) = self.contours.last_mut() {
            contour.push((f64::from(x), f64::from(y), true));
        }
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        if let Some(contour) = self.contours.last_mut() {
            contour.push((f64::from(x1), f64::from(y1), false));
            contour.push((f64::from(x), f64::from(y), true));
        }
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let p0 = self.last();
        let p = [
            p0,
            (f64::from(x1), f64::from(y1)),
            (f64::from(x2), f64::from(y2)),
            (f64::from(x), f64::from(y)),
        ];
        let at = |t: f64| {
            let s = 1.0 - t;
            let w = [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t];
            (
                (0..4).map(|i| w[i] * p[i].0).sum::<f64>(),
                (0..4).map(|i| w[i] * p[i].1).sum::<f64>(),
            )
        };
        if let Some(contour) = self.contours.last_mut() {
            for part in 0..4 {
                let (t0, t1) = (f64::from(part) / 4.0, f64::from(part + 1) / 4.0);
                let (a, m, b) = (at(t0), at(0.5 * (t0 + t1)), at(t1));
                // The control point of the quadratic through a, m (at its middle), and b.
                contour.push((
                    2.0 * m.0 - 0.5 * (a.0 + b.0),
                    2.0 * m.1 - 0.5 * (a.1 + b.1),
                    false,
                ));
                contour.push((b.0, b.1, true));
            }
        }
    }
    fn close(&mut self) {}
}

/// Build the font of [`nabla_face`].
fn build_nabla_face() -> Vec<u8> {
    let roman = face(false);
    let raw = roman.raw_face();
    let table = |tag: &[u8; 4]| {
        raw.table(ttf_parser::Tag::from_bytes(tag))
            .expect("the bundled roman face has the table")
            .to_vec()
    };
    let delta = roman
        .glyph_index('\u{394}')
        .expect("CMU Serif has a capital delta");
    let advance = roman
        .glyph_hor_advance(delta)
        .expect("the delta has an advance");
    let bounds = roman.glyph_bounding_box(delta).expect("the delta has ink");
    let mut outline = Contours::default();
    roman.outline_glyph(delta, &mut outline);
    // The turn by 180 degrees maps the delta box onto itself: x to advance - x, y to height - y.
    let height = f64::from(bounds.y_max) + f64::from(bounds.y_min);
    let points: Vec<Vec<(i16, i16, bool)>> = outline
        .contours
        .iter()
        .map(|contour| {
            let mut points: Vec<(i16, i16, bool)> = contour
                .iter()
                .map(|&(x, y, on)| {
                    (
                        (f64::from(advance) - x).round() as i16,
                        (height - y).round() as i16,
                        on,
                    )
                })
                .collect();
            if points.len() > 1 && points.first() == points.last() {
                points.pop();
            }
            points
        })
        .collect();
    let all = points.iter().flatten();
    let x_min = all.clone().map(|p| p.0).min().unwrap_or(0);
    let x_max = all.clone().map(|p| p.0).max().unwrap_or(0);
    let y_min = all.clone().map(|p| p.1).min().unwrap_or(0);
    let y_max = all.clone().map(|p| p.1).max().unwrap_or(0);
    let count = all.count();

    let be16 = |v: i16| v.to_be_bytes();
    let mut glyph = Vec::new();
    for value in [points.len() as i16, x_min, y_min, x_max, y_max] {
        glyph.extend_from_slice(&be16(value));
    }
    let mut end = -1_i32;
    for contour in &points {
        end += contour.len() as i32;
        glyph.extend_from_slice(&(end as u16).to_be_bytes());
    }
    glyph.extend_from_slice(&0_u16.to_be_bytes()); // no instructions
    // Flags: bit 0 marks an on-curve point; the other bits zero mean 16-bit coordinate deltas.
    glyph.extend(points.iter().flatten().map(|p| u8::from(p.2)));
    for axis in 0..2 {
        let mut previous = 0_i16;
        for p in points.iter().flatten() {
            let value = if axis == 0 { p.0 } else { p.1 };
            glyph.extend_from_slice(&be16(value - previous));
            previous = value;
        }
    }
    glyph.resize(glyph.len().next_multiple_of(4), 0);

    // Glyph 0 (.notdef) is empty; glyph 1 is the nabla. Long offsets.
    let mut loca = Vec::new();
    for offset in [0_u32, 0, glyph.len() as u32] {
        loca.extend_from_slice(&offset.to_be_bytes());
    }
    let mut head = table(b"head");
    for (at, value) in [(36, x_min), (38, y_min), (40, x_max), (42, y_max)] {
        head[at..at + 2].copy_from_slice(&be16(value));
    }
    head[50..52].copy_from_slice(&1_i16.to_be_bytes()); // indexToLocFormat: long
    head[52..54].copy_from_slice(&0_i16.to_be_bytes()); // glyphDataFormat
    let mut hhea = table(b"hhea");
    let advance_i16 = advance as i16;
    for (at, value) in [
        (10, advance_i16),         // advanceWidthMax
        (12, 0),                   // minLeftSideBearing (the empty .notdef)
        (14, advance_i16 - x_max), // minRightSideBearing
        (16, x_max),               // xMaxExtent
        (34, 2),                   // numberOfHMetrics
    ] {
        hhea[at..at + 2].copy_from_slice(&be16(value));
    }
    let mut hmtx = Vec::new();
    for value in [advance_i16 / 2, 0, advance_i16, x_min] {
        hmtx.extend_from_slice(&be16(value));
    }
    // maxp version 1.0, which TrueType outlines need: two glyphs, no hinting programs.
    let mut maxp = 0x0001_0000_u32.to_be_bytes().to_vec();
    for value in [
        2_u16,
        count as u16,
        points.len() as u16,
        0,
        0,
        2,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ] {
        maxp.extend_from_slice(&value.to_be_bytes());
    }
    let mut post = table(b"post")[..32].to_vec();
    post[..4].copy_from_slice(&0x0003_0000_u32.to_be_bytes()); // no glyph names
    let copyright = roman
        .names()
        .into_iter()
        .find(|name| name.name_id == ttf_parser::name_id::COPYRIGHT_NOTICE)
        .and_then(|name| name.to_string())
        .unwrap_or_default();
    let name = name_table(&[
        (0, copyright.as_str()),
        (1, NABLA_FAMILY),
        (2, "Regular"),
        (3, "DesignOpt Nabla Regular"),
        (4, NABLA_FAMILY),
        (5, "Version 1.0"),
        (6, "DesignOptNabla-Regular"),
        (
            13,
            "This Font Software is licensed under the SIL Open Font License, Version 1.1.",
        ),
        (14, "https://openfontlicense.org"),
    ]);
    write_font(
        &0x0001_0000_u32.to_be_bytes(),
        vec![
            (*b"OS/2", table(b"OS/2")),
            (*b"cmap", character_map(&[(0x2207, 1)])),
            (*b"glyf", glyph),
            (*b"head", head),
            (*b"hhea", hhea),
            (*b"hmtx", hmtx),
            (*b"loca", loca),
            (*b"maxp", maxp),
            (*b"name", name),
            (*b"post", post),
        ],
    )
}

/// Return a name table (format 0) with one Windows English record per (name id, text).
fn name_table(records: &[(u16, &str)]) -> Vec<u8> {
    let mut table = Vec::new();
    let mut strings = Vec::new();
    for value in [0, records.len() as u16, 6 + 12 * records.len() as u16] {
        table.extend_from_slice(&value.to_be_bytes());
    }
    for &(id, text) in records {
        let bytes: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
        // Windows platform, Unicode BMP encoding, English (United States).
        for value in [3, 1, 0x0409, id, bytes.len() as u16, strings.len() as u16] {
            table.extend_from_slice(&value.to_be_bytes());
        }
        strings.extend(bytes);
    }
    table.extend(strings);
    table
}

/// Stroke width in em that [`weight_signs`] draws around a sign.
///
/// CMU Serif draws the minus sign and the bars of the plus and equals signs as rules 0.023 em
/// thick, about half the rule of the TeX symbol font (0.04 em) that Matplotlib draws. A renderer
/// without hinting, such as resvg, spreads so thin a rule over two pixel rows at text sizes, so
/// the sign turns light gray beside black digits and "−5" can read as "5". The stroke brings the
/// rule to 0.05 em, which stays dark without hinting.
#[cfg(any(feature = "figure-export", feature = "gif-export"))]
const SIGN_STROKE: f64 = 0.027;

/// Return `svg` with each minus, plus, and equals sign of its text drawn with a heavier rule.
///
/// The PNG and GIF exports rasterize this copy; the SVG files keep the plain text, which a browser
/// draws with its own font rendering. Each such character of a `<text>` element moves into a
/// `tspan` with a stroke of [`SIGN_STROKE`] em in the fill color that the character inherits, so
/// the text keeps one character per sign. A label with a halo (a stroke painted first,
/// `paint-order="stroke"`) first splits into its halo and its fill ([`split_halos`]), so its signs
/// take the heavier rule too. Other text with a stroke of its own (such as a sign that the pass
/// already wrapped) and text whose fill is not a plain color stay unchanged. `<title>`, `<desc>`,
/// `<style>`, and `<script>` text is not drawn and stays unchanged.
#[cfg(any(feature = "figure-export", feature = "gif-export"))]
pub(crate) fn weight_signs(svg: String) -> String {
    let svg = split_halos(&svg);
    /// Paint state of one open element: (fill, fill opacity, has a stroke, inside text, hidden).
    type State<'a> = (Option<&'a str>, Option<&'a str>, bool, bool, bool);
    let mut out = String::with_capacity(svg.len() + svg.len() / 16);
    let mut stack: Vec<State<'_>> = vec![(Some("#000000"), None, false, false, false)];
    let mut rest = svg.as_str();
    while !rest.is_empty() {
        if rest.starts_with('<') {
            let close = if rest.starts_with("<!--") {
                "-->"
            } else if rest.starts_with("<![CDATA[") {
                "]]>"
            } else {
                ">"
            };
            let end = rest.find(close).map_or(rest.len(), |e| e + close.len());
            let tag = &rest[..end];
            if tag.starts_with("</") {
                if stack.len() > 1 {
                    stack.pop();
                }
            } else if !tag.starts_with("<!") && !tag.starts_with("<?") && !tag.ends_with("/>") {
                let name = tag[1..]
                    .split(|c: char| c.is_whitespace() || c == '>' || c == '/')
                    .next()
                    .unwrap_or("");
                let parent = *stack.last().expect("the document state stays");
                stack.push((
                    attribute(tag, "fill").or(parent.0),
                    attribute(tag, "fill-opacity").or(parent.1),
                    parent.2 || attribute(tag, "stroke").is_some_and(|s| s != "none"),
                    parent.3 || name == "text",
                    parent.4 || matches!(name, "title" | "desc" | "style" | "script"),
                ));
            }
            out.push_str(tag);
            rest = &rest[end..];
            continue;
        }
        let end = rest.find('<').unwrap_or(rest.len());
        let data = &rest[..end];
        let (fill, opacity, stroked, in_text, hidden) =
            *stack.last().expect("the document state stays");
        match fill {
            Some(fill)
                if in_text
                    && !hidden
                    && !stroked
                    && fill != "none"
                    && !fill.starts_with("url(") =>
            {
                let opacity = opacity
                    .map(|o| format!(" stroke-opacity=\"{o}\""))
                    .unwrap_or_default();
                for c in data.chars() {
                    if matches!(c, '\u{2212}' | '+' | '=') {
                        out.push_str(&format!(
                            "<tspan stroke=\"{fill}\" stroke-width=\"{SIGN_STROKE}em\"{opacity}>{c}</tspan>"
                        ));
                    } else {
                        out.push(c);
                    }
                }
            }
            _ => out.push_str(data),
        }
        rest = &rest[end..];
    }
    out
}

/// Return `svg` with each `<text>` element that paints a stroke first (`paint-order="stroke"`, a
/// halo) written as two elements: the halo alone (`fill="none"`), then the text alone
/// (`stroke="none"`).
///
/// The pair draws as the one element does: every stroke under every fill. The text alone has no
/// stroke of its own, so [`weight_signs`] can give its signs a stroke in the fill color; inside the
/// halo element, that stroke would replace the halo of the sign.
#[cfg(any(feature = "figure-export", feature = "gif-export"))]
fn split_halos(svg: &str) -> String {
    let mut out = String::with_capacity(svg.len() + svg.len() / 8);
    let mut rest = svg;
    while let Some(start) = rest.find("<text ") {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let tag_end = rest.find('>').map_or(rest.len(), |e| e + 1);
        let tag = &rest[..tag_end];
        let halo = !tag.ends_with("/>")
            && attribute(tag, "paint-order").is_some_and(|order| order.starts_with("stroke"))
            && attribute(tag, "stroke").is_some_and(|stroke| stroke != "none");
        // Text elements do not nest, so the first end tag closes this one.
        let end = rest.find("</text>").map(|e| e + "</text>".len());
        match end {
            Some(end) if halo => {
                let body = &rest[tag_end..end];
                out.push_str(&with_attribute(tag, "fill", "none"));
                out.push_str(body);
                out.push_str(&with_attribute(tag, "stroke", "none"));
                out.push_str(body);
                rest = &rest[end..];
            }
            _ => {
                out.push_str(tag);
                rest = &rest[tag_end..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Return the XML start tag `tag` with the attribute `name` set to `value`: replaced when the tag
/// has it, added before the closing `>` otherwise.
#[cfg(any(feature = "figure-export", feature = "gif-export"))]
fn with_attribute(tag: &str, name: &str, value: &str) -> String {
    let key = format!(" {name}=\"");
    match tag.find(&key) {
        Some(at) => {
            let start = at + key.len();
            let length = tag[start..].find('"').unwrap_or(0);
            format!("{}{value}{}", &tag[..start], &tag[start + length..])
        }
        None => {
            let close = tag.len() - 1;
            format!("{} {name}=\"{value}\"{}", &tag[..close], &tag[close..])
        }
    }
}

/// Return the advance width of `character` in em: its glyph advance in the Roman or Italic face
/// divided by the units per em of the face. A format character without width, such as the word
/// joiner U+2060, gives 0; the nabla "∇" takes the advance of the capital delta ([`nabla_face`]);
/// a mathematical italic Greek letter takes its advance in the math italic face; another character
/// without a glyph gives [`FALLBACK_ADVANCE`].
pub(crate) fn advance(character: char, italic: bool) -> f64 {
    if matches!(character, '\u{200B}'..='\u{200F}' | '\u{2060}'..='\u{2064}' | '\u{FEFF}') {
        return 0.0;
    }
    if character == '\u{2207}' {
        return advance('\u{394}', false);
    }
    let face = if is_math_italic(character) {
        math_face()
    } else {
        face(italic)
    };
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

/// Call `visit(character, italic, factor)` for every visible character of SVG text markup whose
/// base text is italic when `italic` is true.
///
/// `factor` is the product of the relative sizes (`font-size="70%"`) of the open `tspan`
/// elements, and `italic` tells whether the base text or an open `tspan` sets
/// `font-style="italic"`. Entities are decoded. The text of a `<title>` element, which a viewer
/// shows only on hover, is skipped. A `tspan` with a horizontal shift in em (`dx="0.05em"`) calls
/// `shift(em)` with the shift in em of the base size.
fn visit_text(
    markup: &str,
    italic: bool,
    mut visit: impl FnMut(char, bool, f64),
    mut shift: impl FnMut(f64),
) {
    // (italic, factor) of the base text and of each open tspan.
    let mut spans = vec![(italic, 1.0)];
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
                if let Some(em) = attribute(tag, "dx")
                    .and_then(|value| value.strip_suffix("em"))
                    .and_then(|value| value.parse::<f64>().ok())
                {
                    shift(em * factor * relative);
                }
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
/// subscript or superscript) counts at that smaller size, and a shift in em (`dx`) counts too.
/// Tags, entities, and `<title>` text count as [`visit_text`] reads them. A character without a
/// glyph takes [`FALLBACK_ADVANCE`].
///
/// The renderer also applies the kerning pairs of the font, which the sum leaves out. Kerning
/// changes the width of a label by about one percent; most pairs narrow it.
pub(crate) fn text_width(markup: &str, size: f64) -> f64 {
    let mut em = 0.0;
    let mut shifted = 0.0;
    visit_text(
        markup,
        false,
        |character, italic, factor| em += factor * advance(character, italic),
        |offset| shifted += offset,
    );
    (em + shifted) * size
}

/// Register the bundled Roman and Italic faces, the nabla face, and the math italic face with the
/// font database of the renderer.
///
/// The faces are added before the system fonts, which still serve the characters that CMU Serif
/// does not have. The renderer takes the first face that has a missing character as its fallback,
/// so the nabla face draws "∇" and the math italic face the Greek variables. The database shares
/// the bytes of the faces; it copies nothing.
#[cfg(any(feature = "figure-export", feature = "gif-export"))]
pub(crate) fn register_faces(database: &mut resvg::usvg::fontdb::Database) {
    for face in [SERIF_ROMAN, SERIF_ITALIC, nabla_face(), MATH_ITALIC] {
        database.load_font_source(resvg::usvg::fontdb::Source::Binary(std::sync::Arc::new(
            face,
        )));
    }
}

/// Return `svg` with the glyphs that its text uses from the bundled faces embedded as two
/// `@font-face` rules (see [`crate::SvgPlot::with_embedded_font`]).
///
/// The characters of a `<text>` element in one style go to the subset of that style: Italic inside
/// an italic `<text>` or `tspan`, Roman otherwise. An element with both styles puts all its
/// characters in both subsets, because renderers such as resvg shape a whole element with the
/// face of each span and replace every glyph when another face covers the element. A face without
/// characters is left out, and so is a character without a glyph, which a viewer draws from a
/// fallback font. A nabla "∇" adds the whole [`nabla_face`] as a third rule, and a mathematical
/// italic Greek letter adds a subset of the math italic face. The rules go into a `<defs>` element
/// after the root start tag and its `<title>` and `<desc>`, so the accessible name stays the first
/// child of the root, where [`crate::SvgPlot::with_description`] finds it.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] when `svg` does not start with an `<svg` element, or
/// when the subset of a face cannot be built.
pub(crate) fn embed_font_subset(svg: &str) -> crate::Result<String> {
    let root_end = svg
        .find('>')
        .filter(|_| svg.starts_with("<svg"))
        .ok_or_else(|| crate::invalid("the plot is not a generated SVG document"))?
        + 1;
    let mut used = [
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
    ];
    let mut rest = &svg[root_end..];
    while let Some(start) = rest.find("<text") {
        let element = &rest[start..];
        let open_end = element.find('>').map_or(element.len(), |e| e + 1);
        let close = element.find("</text>").unwrap_or(element.len());
        let italic = attribute(&element[..open_end], "font-style") == Some("italic");
        let content = &element[open_end.min(close)..close];
        let mut characters = Vec::new();
        visit_text(
            content,
            italic,
            |character, italic, _| characters.push((character, italic)),
            |_| {},
        );
        let mixed = characters.iter().any(|c| c.1) && characters.iter().any(|c| !c.1);
        for (character, italic) in characters {
            if mixed {
                used[0].insert(character);
                used[1].insert(character);
            } else {
                used[usize::from(italic)].insert(character);
            }
        }
        rest = &element[close..];
    }
    let mut rules = String::new();
    for (italic, characters) in [false, true].into_iter().zip(&used) {
        if characters.is_empty() {
            continue;
        }
        let (data, face) = if italic {
            (SERIF_ITALIC, face(true))
        } else {
            (SERIF_ROMAN, face(false))
        };
        let font = subset_face(data, face, characters)?;
        let style = if italic { "italic" } else { "normal" };
        rules.push_str(&format!(
            "@font-face{{font-family:'CMU Serif';font-style:{style};\
             src:url(data:font/otf;base64,{}) format('opentype');}}",
            base64(&font)
        ));
    }
    if used
        .iter()
        .any(|characters| characters.contains(&'\u{2207}'))
    {
        rules.push_str(&format!(
            "@font-face{{font-family:'{NABLA_FAMILY}';src:url(data:font/ttf;base64,{}) format('truetype');}}",
            base64(nabla_face())
        ));
    }
    let math: std::collections::BTreeSet<char> = used
        .iter()
        .flatten()
        .copied()
        .filter(|&character| is_math_italic(character))
        .collect();
    if !math.is_empty() {
        rules.push_str(&format!(
            "@font-face{{font-family:'{MATH_ITALIC_FAMILY}';\
             src:url(data:font/otf;base64,{}) format('opentype');}}",
            base64(&subset_face(MATH_ITALIC, math_face(), &math)?)
        ));
    }
    if rules.is_empty() {
        return Ok(svg.to_string());
    }
    let mut insert = root_end;
    for (open, close) in [("<title>", "</title>"), ("<desc ", "</desc>")] {
        if svg[insert..].starts_with(open)
            && let Some(end) = svg[insert..].find(close)
        {
            insert += end + close.len();
        }
    }
    Ok(format!(
        "{}<defs><style>{rules}</style></defs>{}",
        &svg[..insert],
        &svg[insert..]
    ))
}

/// Return an OpenType font with the glyphs of `characters` from the bundled font `data`, parsed as
/// `face`.
///
/// The `subsetter` crate keeps the outlines (compact font format, CFF) and the head, hhea, hmtx,
/// maxp, name, and post tables of the used glyphs, with new glyph numbers. It writes no
/// character map (cmap) and no OS/2 table, because a PDF file does not need them. A browser needs
/// both, so this function adds a cmap that maps each character to its new glyph and the OS/2
/// table of the full face, whose values describe the whole face and stay valid for a subset.
fn subset_face(
    data: &[u8],
    face: &Face<'_>,
    characters: &std::collections::BTreeSet<char>,
) -> crate::Result<Vec<u8>> {
    let mut remapper = subsetter::GlyphRemapper::new();
    // The first glyph of every font is the .notdef glyph.
    remapper.remap(0);
    let mut map: Vec<(u32, u16)> = Vec::new();
    for &character in characters {
        if let Some(glyph) = face.glyph_index(character) {
            map.push((u32::from(character), remapper.remap(glyph.0)));
        }
    }
    let subset = subsetter::subset(data, 0, &remapper)
        .map_err(|error| crate::invalid(&format!("the font subset cannot be built: {error}")))?;
    let mut tables = read_tables(&subset)
        .ok_or_else(|| crate::invalid("the font subset has no valid table directory"))?;
    let os2 = face
        .raw_face()
        .table(ttf_parser::Tag::from_bytes(b"OS/2"))
        .ok_or_else(|| crate::invalid("the bundled face has no OS/2 table"))?;
    tables.push((*b"OS/2", os2.to_vec()));
    tables.push((*b"cmap", character_map(&map)));
    Ok(write_font(&subset[..4], tables))
}

/// Return the tables of an OpenType font as (tag, bytes), or `None` for a truncated directory.
fn read_tables(font: &[u8]) -> Option<Vec<([u8; 4], Vec<u8>)>> {
    let read_u32 = |at: usize| Some(u32::from_be_bytes(font.get(at..at + 4)?.try_into().ok()?));
    let count = usize::from(u16::from_be_bytes(font.get(4..6)?.try_into().ok()?));
    (0..count)
        .map(|index| {
            let record = 12 + 16 * index;
            let tag: [u8; 4] = font.get(record..record + 4)?.try_into().ok()?;
            let offset = read_u32(record + 8)? as usize;
            let length = read_u32(record + 12)? as usize;
            Some((tag, font.get(offset..offset + length)?.to_vec()))
        })
        .collect()
}

/// Return a cmap table that maps each (character code, glyph) pair of `map`, sorted by code.
///
/// The table has two Windows-platform subtables. Format 4 (Unicode BMP encoding) holds the codes
/// up to U+FFFF, for readers that know only this format. Format 12 (Unicode full encoding) holds
/// all codes, including mathematical letters such as U+1D703 above U+FFFF, which format 4 cannot
/// express. Each character gets a segment or group of its own.
fn character_map(map: &[(u32, u16)]) -> Vec<u8> {
    let mut map: Vec<(u32, u16)> = map.to_vec();
    map.sort_unstable();
    let push = |value: u16, bytes: &mut Vec<u8>| bytes.extend_from_slice(&value.to_be_bytes());
    let push32 = |value: u32, bytes: &mut Vec<u8>| bytes.extend_from_slice(&value.to_be_bytes());

    // Format 4: each BMP code is a segment with the glyph as an offset (idDelta) from the code;
    // the closing segment at U+FFFF that the format requires follows.
    let mut segments: Vec<(u16, u16)> = map
        .iter()
        .filter_map(|&(code, glyph)| Some((u16::try_from(code).ok()?, glyph)))
        .collect();
    segments.push((0xFFFF, 0));
    let count = segments.len() as u16;
    let entry_selector = 15 - count.leading_zeros() as u16;
    let search_range = 2 * (1 << entry_selector);
    let mut basic: Vec<u8> = Vec::new();
    let length = 16 + 8 * usize::from(count);
    for value in [
        4,
        length as u16,
        0,
        2 * count,
        search_range,
        entry_selector,
        2 * count - search_range,
    ] {
        push(value, &mut basic);
    }
    for &(code, _) in &segments {
        push(code, &mut basic); // endCode
    }
    push(0, &mut basic); // reservedPad
    for &(code, _) in &segments {
        push(code, &mut basic); // startCode
    }
    for &(code, glyph) in &segments {
        // idDelta: glyph = (code + delta) mod 65536; the closing segment maps to glyph 0.
        let delta = if code == 0xFFFF {
            1
        } else {
            glyph.wrapping_sub(code)
        };
        push(delta, &mut basic);
    }
    for _ in &segments {
        push(0, &mut basic); // idRangeOffset
    }

    // Format 12: each code is a group of one (start code, end code, start glyph).
    let mut full: Vec<u8> = Vec::new();
    push(12, &mut full);
    push(0, &mut full); // reserved
    push32((16 + 12 * map.len()) as u32, &mut full); // length
    push32(0, &mut full); // language
    push32(map.len() as u32, &mut full);
    for &(code, glyph) in &map {
        push32(code, &mut full);
        push32(code, &mut full);
        push32(u32::from(glyph), &mut full);
    }

    let mut table = Vec::new();
    push(0, &mut table); // version
    push(2, &mut table); // two subtables, sorted by platform and encoding
    let header = 4 + 2 * 8;
    for (encoding, offset) in [(1_u16, header), (10, header + basic.len())] {
        push(3, &mut table); // Windows platform
        push(encoding, &mut table);
        push32(offset as u32, &mut table);
    }
    table.extend_from_slice(&basic);
    table.extend_from_slice(&full);
    table
}

/// Return the sum of the big-endian 32-bit words of `bytes`, zero-padded, as OpenType checksums do.
fn checksum(bytes: &[u8]) -> u32 {
    bytes.chunks(4).fold(0_u32, |sum, chunk| {
        let mut word = [0_u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        sum.wrapping_add(u32::from_be_bytes(word))
    })
}

/// Return an OpenType font of `tables` with the scaler type `flavor` (the first four bytes of the
/// font): a sorted table directory, 4-byte aligned tables, and the checksums of the format.
fn write_font(flavor: &[u8], mut tables: Vec<([u8; 4], Vec<u8>)>) -> Vec<u8> {
    tables.sort_by_key(|(tag, _)| *tag);
    let count = tables.len() as u16;
    let entry_selector = 15 - count.leading_zeros() as u16;
    let search_range = 16 * (1_u16 << entry_selector);
    let mut font = flavor.to_vec();
    for value in [
        count,
        search_range,
        entry_selector,
        16 * count - search_range,
    ] {
        font.extend_from_slice(&value.to_be_bytes());
    }
    let mut offset = 12 + 16 * tables.len();
    let mut head_offset = None;
    for (tag, data) in &mut tables {
        if tag == b"head" {
            // The checksum adjustment is written after the whole font is summed.
            data[8..12].fill(0);
            head_offset = Some(offset);
        }
        font.extend_from_slice(tag);
        font.extend_from_slice(&checksum(data).to_be_bytes());
        font.extend_from_slice(&(offset as u32).to_be_bytes());
        font.extend_from_slice(&(data.len() as u32).to_be_bytes());
        offset += data.len().next_multiple_of(4);
    }
    for (_, data) in &tables {
        font.extend_from_slice(data);
        font.resize(font.len().next_multiple_of(4), 0);
    }
    if let Some(head) = head_offset {
        let adjustment = 0xB1B0_AFBA_u32.wrapping_sub(checksum(&font));
        font[head + 8..head + 12].copy_from_slice(&adjustment.to_be_bytes());
    }
    font
}

/// Return the standard base64 text (RFC 4648, with padding) of `bytes`.
fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let value = chunk
            .iter()
            .enumerate()
            .fold(0_u32, |value, (index, byte)| {
                value | u32::from(*byte) << (16 - 8 * index)
            });
        for index in 0..4 {
            if index <= chunk.len() {
                text.push(char::from(
                    DIGITS[(value >> (18 - 6 * index) & 63) as usize],
                ));
            } else {
                text.push('=');
            }
        }
    }
    text
}

#[cfg(all(test, feature = "figure-export"))]
#[path = "../tests/private/text_measurement.rs"]
mod text_measurement;

#[cfg(all(test, feature = "figure-export"))]
#[path = "../tests/private/sign_glyphs.rs"]
mod sign_glyphs;
