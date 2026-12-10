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

/// Return the SVG text markup of a nabla "∇" drawn with the bundled Roman face.
///
/// CMU Serif has no nabla glyph (U+2207), and a missing glyph makes renderers such as resvg draw
/// the whole text span in a fallback face. The Computer Modern nabla is the capital delta turned
/// by 180 degrees, so the markup draws "Δ" with `rotate="180"`. A glyph turns about its origin on
/// the baseline, so the delta starts one advance and one glyph height further on (`dx`, `dy`), and
/// a zero-width space after it moves the text position back. Layout counts the advance of one
/// delta, as [`text_width`] measures it.
pub(crate) fn nabla_markup() -> &'static str {
    static MARKUP: OnceLock<String> = OnceLock::new();
    MARKUP.get_or_init(|| {
        let face = face(false);
        let em = f64::from(face.units_per_em());
        let glyph = face
            .glyph_index('\u{394}')
            .expect("CMU Serif has a capital delta");
        let advance = face.glyph_hor_advance(glyph).map_or(0.0, f64::from) / em;
        let height = face
            .glyph_bounding_box(glyph)
            .map_or(0.0, |b| f64::from(b.y_max) + f64::from(b.y_min))
            / em;
        format!(
            "<tspan font-style=\"normal\" dx=\"{advance:.3}em\" dy=\"{:.3}em\" rotate=\"180\">\u{394}</tspan>\
             <tspan dx=\"{:.3}em\" dy=\"{height:.3}em\">\u{200B}</tspan>",
            -height, -advance
        )
    })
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

/// Return `svg` with the glyphs that its text uses from the bundled faces embedded as two
/// `@font-face` rules (see [`crate::SvgPlot::with_embedded_font`]).
///
/// The characters of a `<text>` element in one style go to the subset of that style: Italic inside
/// an italic `<text>` or `tspan`, Roman otherwise. An element with both styles puts all its
/// characters in both subsets, because renderers such as resvg shape a whole element with the
/// face of each span and replace every glyph when another face covers the element. A face without
/// characters is left out, and so is a character without a glyph, which a viewer draws from a
/// fallback font. The rules go into a `<defs>` element right after the root start tag.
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
        let font = subset_face(italic, characters)?;
        let style = if italic { "italic" } else { "normal" };
        rules.push_str(&format!(
            "@font-face{{font-family:'CMU Serif';font-style:{style};\
             src:url(data:font/otf;base64,{}) format('opentype');}}",
            base64(&font)
        ));
    }
    if rules.is_empty() {
        return Ok(svg.to_string());
    }
    Ok(format!(
        "{}<defs><style>{rules}</style></defs>{}",
        &svg[..root_end],
        &svg[root_end..]
    ))
}

/// Return an OpenType font with the glyphs of `characters` from the Roman or Italic face.
///
/// The `subsetter` crate keeps the outlines (compact font format, CFF) and the head, hhea, hmtx,
/// maxp, name, and post tables of the used glyphs, with new glyph numbers. It writes no
/// character map (cmap) and no OS/2 table, because a PDF file does not need them. A browser needs
/// both, so this function adds a cmap that maps each character to its new glyph and the OS/2
/// table of the full face, whose values describe the whole face and stay valid for a subset.
fn subset_face(
    italic: bool,
    characters: &std::collections::BTreeSet<char>,
) -> crate::Result<Vec<u8>> {
    let data = if italic { SERIF_ITALIC } else { SERIF_ROMAN };
    let face = face(italic);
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
