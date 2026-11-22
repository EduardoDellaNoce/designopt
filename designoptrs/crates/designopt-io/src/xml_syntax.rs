//! XML 1.0 syntax checks for the parts that the OpenDocument preflight reads.
//!
//! Each function checks the raw text of one piece of markup, as the streaming reader of `crate::opendocument`
//! returns it, and answers whether that piece is well-formed. The reader calls them in document order and checks
//! the order of the pieces itself (one root element, the XML declaration first).
//!
//! Behavior:
//!
//! - Characters. Every character is an XML 1.0 character: no control character other than tab, line feed, and
//!   carriage return, and not U+FFFE or U+FFFF. A character reference must name such a character.
//! - Names. A name starts with a letter, `_`, or `:` and continues with letters, digits, combining characters,
//!   extenders, `.`, `-`, `_`, and `:`. The letters, digits, combining characters, and extenders are the classes
//!   of XML 1.0 (fourth edition) Appendix B. Namespace prefixes are not resolved, so `a:b:c` is one name.
//! - Tags. A start tag or an empty-element tag holds a name, then attributes, each after white space:
//!   a name, `=` with optional white space around it, and a value in matching quotes. A value holds no `<`, and
//!   each `&` in it starts a valid reference. No attribute name repeats in one tag. An end tag holds a name and
//!   optional trailing white space.
//! - References. `&amp;`, `&lt;`, `&gt;`, `&apos;`, `&quot;`, `&#` decimal digits `;`, and `&#x` hexadecimal
//!   digits `;` are valid. Any other entity is undefined, because the reader rejects every document type
//!   declaration, which is the only place that can define one.
//! - Character data holds no `]]>`. A comment holds no `--` and does not end with `-`. A processing instruction
//!   has a name other than `xml` in any letter case, then white space before its data, if any.
//! - The XML declaration holds `version`, then optionally `encoding`, then optionally `standalone`, in this
//!   order, each after white space, with optional white space at the end. The version value holds only ASCII
//!   letters, digits, `.`, `_`, and `-`. The encoding is an XML encoding name: `UTF-8` in any letter case, or,
//!   for a part of ASCII bytes only, an ASCII-compatible encoding that DesignOptPy knows (`reads_ascii_unchanged`),
//!   because the reader reads every part as UTF-8 text. The standalone value is `yes` or `no`.
//! - A document type declaration starts with `<!DOCTYPE`, white space, a name, an optional external identifier
//!   (`SYSTEM` and a literal, or `PUBLIC`, a public identifier literal, and a literal), optional white space, and
//!   then `[` or `>`. The reader rejects every document type declaration; this check only decides whether the
//!   declaration is recognized as one, or is a syntax error.
//!
//! Theory: these are the well-formedness rules of XML 1.0 that apply to a document without a document type
//! declaration. They are the rules of Expat, the XML parser of DesignOptPy, with namespace processing off, as
//! DesignOptPy runs it: Expat takes the name classes of Appendix B (fourth edition) and not the wider classes of
//! the fifth edition, and it accepts any version value of the listed characters. With the same rules, both readers
//! reject the same UTF-8 parts. A parser with namespace processing would differ: it rejects a prefix without a
//! namespace declaration, which both readers accept. The checks need no document tree, so the preflight still
//! streams each part. The reader reads every part as UTF-8, so a part in another encoding, or a part with bytes
//! above 127 that declares another encoding, fails here; DesignOptPy can decode some of these, such as UTF-16 or a
//! declared ISO-8859-1. A part of ASCII bytes gives the same text in both readers, so it may declare an
//! ASCII-compatible encoding.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cmp::Ordering;
use std::collections::BTreeSet;

/// The letters of XML 1.0 (fourth edition) Appendix B: `BaseChar` and `Ideographic` (productions 85 and 86), as
/// sorted inclusive ranges of code points, with adjacent ranges merged.
#[rustfmt::skip]
const LETTERS: [(u16, u16); 204] = [
    (0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x00D6), (0x00D8, 0x00F6), (0x00F8, 0x0131), (0x0134, 0x013E),
    (0x0141, 0x0148), (0x014A, 0x017E), (0x0180, 0x01C3), (0x01CD, 0x01F0), (0x01F4, 0x01F5), (0x01FA, 0x0217),
    (0x0250, 0x02A8), (0x02BB, 0x02C1), (0x0386, 0x0386), (0x0388, 0x038A), (0x038C, 0x038C), (0x038E, 0x03A1),
    (0x03A3, 0x03CE), (0x03D0, 0x03D6), (0x03DA, 0x03DA), (0x03DC, 0x03DC), (0x03DE, 0x03DE), (0x03E0, 0x03E0),
    (0x03E2, 0x03F3), (0x0401, 0x040C), (0x040E, 0x044F), (0x0451, 0x045C), (0x045E, 0x0481), (0x0490, 0x04C4),
    (0x04C7, 0x04C8), (0x04CB, 0x04CC), (0x04D0, 0x04EB), (0x04EE, 0x04F5), (0x04F8, 0x04F9), (0x0531, 0x0556),
    (0x0559, 0x0559), (0x0561, 0x0586), (0x05D0, 0x05EA), (0x05F0, 0x05F2), (0x0621, 0x063A), (0x0641, 0x064A),
    (0x0671, 0x06B7), (0x06BA, 0x06BE), (0x06C0, 0x06CE), (0x06D0, 0x06D3), (0x06D5, 0x06D5), (0x06E5, 0x06E6),
    (0x0905, 0x0939), (0x093D, 0x093D), (0x0958, 0x0961), (0x0985, 0x098C), (0x098F, 0x0990), (0x0993, 0x09A8),
    (0x09AA, 0x09B0), (0x09B2, 0x09B2), (0x09B6, 0x09B9), (0x09DC, 0x09DD), (0x09DF, 0x09E1), (0x09F0, 0x09F1),
    (0x0A05, 0x0A0A), (0x0A0F, 0x0A10), (0x0A13, 0x0A28), (0x0A2A, 0x0A30), (0x0A32, 0x0A33), (0x0A35, 0x0A36),
    (0x0A38, 0x0A39), (0x0A59, 0x0A5C), (0x0A5E, 0x0A5E), (0x0A72, 0x0A74), (0x0A85, 0x0A8B), (0x0A8D, 0x0A8D),
    (0x0A8F, 0x0A91), (0x0A93, 0x0AA8), (0x0AAA, 0x0AB0), (0x0AB2, 0x0AB3), (0x0AB5, 0x0AB9), (0x0ABD, 0x0ABD),
    (0x0AE0, 0x0AE0), (0x0B05, 0x0B0C), (0x0B0F, 0x0B10), (0x0B13, 0x0B28), (0x0B2A, 0x0B30), (0x0B32, 0x0B33),
    (0x0B36, 0x0B39), (0x0B3D, 0x0B3D), (0x0B5C, 0x0B5D), (0x0B5F, 0x0B61), (0x0B85, 0x0B8A), (0x0B8E, 0x0B90),
    (0x0B92, 0x0B95), (0x0B99, 0x0B9A), (0x0B9C, 0x0B9C), (0x0B9E, 0x0B9F), (0x0BA3, 0x0BA4), (0x0BA8, 0x0BAA),
    (0x0BAE, 0x0BB5), (0x0BB7, 0x0BB9), (0x0C05, 0x0C0C), (0x0C0E, 0x0C10), (0x0C12, 0x0C28), (0x0C2A, 0x0C33),
    (0x0C35, 0x0C39), (0x0C60, 0x0C61), (0x0C85, 0x0C8C), (0x0C8E, 0x0C90), (0x0C92, 0x0CA8), (0x0CAA, 0x0CB3),
    (0x0CB5, 0x0CB9), (0x0CDE, 0x0CDE), (0x0CE0, 0x0CE1), (0x0D05, 0x0D0C), (0x0D0E, 0x0D10), (0x0D12, 0x0D28),
    (0x0D2A, 0x0D39), (0x0D60, 0x0D61), (0x0E01, 0x0E2E), (0x0E30, 0x0E30), (0x0E32, 0x0E33), (0x0E40, 0x0E45),
    (0x0E81, 0x0E82), (0x0E84, 0x0E84), (0x0E87, 0x0E88), (0x0E8A, 0x0E8A), (0x0E8D, 0x0E8D), (0x0E94, 0x0E97),
    (0x0E99, 0x0E9F), (0x0EA1, 0x0EA3), (0x0EA5, 0x0EA5), (0x0EA7, 0x0EA7), (0x0EAA, 0x0EAB), (0x0EAD, 0x0EAE),
    (0x0EB0, 0x0EB0), (0x0EB2, 0x0EB3), (0x0EBD, 0x0EBD), (0x0EC0, 0x0EC4), (0x0F40, 0x0F47), (0x0F49, 0x0F69),
    (0x10A0, 0x10C5), (0x10D0, 0x10F6), (0x1100, 0x1100), (0x1102, 0x1103), (0x1105, 0x1107), (0x1109, 0x1109),
    (0x110B, 0x110C), (0x110E, 0x1112), (0x113C, 0x113C), (0x113E, 0x113E), (0x1140, 0x1140), (0x114C, 0x114C),
    (0x114E, 0x114E), (0x1150, 0x1150), (0x1154, 0x1155), (0x1159, 0x1159), (0x115F, 0x1161), (0x1163, 0x1163),
    (0x1165, 0x1165), (0x1167, 0x1167), (0x1169, 0x1169), (0x116D, 0x116E), (0x1172, 0x1173), (0x1175, 0x1175),
    (0x119E, 0x119E), (0x11A8, 0x11A8), (0x11AB, 0x11AB), (0x11AE, 0x11AF), (0x11B7, 0x11B8), (0x11BA, 0x11BA),
    (0x11BC, 0x11C2), (0x11EB, 0x11EB), (0x11F0, 0x11F0), (0x11F9, 0x11F9), (0x1E00, 0x1E9B), (0x1EA0, 0x1EF9),
    (0x1F00, 0x1F15), (0x1F18, 0x1F1D), (0x1F20, 0x1F45), (0x1F48, 0x1F4D), (0x1F50, 0x1F57), (0x1F59, 0x1F59),
    (0x1F5B, 0x1F5B), (0x1F5D, 0x1F5D), (0x1F5F, 0x1F7D), (0x1F80, 0x1FB4), (0x1FB6, 0x1FBC), (0x1FBE, 0x1FBE),
    (0x1FC2, 0x1FC4), (0x1FC6, 0x1FCC), (0x1FD0, 0x1FD3), (0x1FD6, 0x1FDB), (0x1FE0, 0x1FEC), (0x1FF2, 0x1FF4),
    (0x1FF6, 0x1FFC), (0x2126, 0x2126), (0x212A, 0x212B), (0x212E, 0x212E), (0x2180, 0x2182), (0x3007, 0x3007),
    (0x3021, 0x3029), (0x3041, 0x3094), (0x30A1, 0x30FA), (0x3105, 0x312C), (0x4E00, 0x9FA5), (0xAC00, 0xD7A3),
];

/// The other name characters of XML 1.0 (fourth edition) Appendix B: `CombiningChar`, `Digit`, and `Extender`
/// (productions 87 to 89), as sorted inclusive ranges of code points, with adjacent ranges merged.
#[rustfmt::skip]
const MARKS: [(u16, u16); 109] = [
    (0x0030, 0x0039), (0x00B7, 0x00B7), (0x02D0, 0x02D1), (0x0300, 0x0345), (0x0360, 0x0361), (0x0387, 0x0387),
    (0x0483, 0x0486), (0x0591, 0x05A1), (0x05A3, 0x05B9), (0x05BB, 0x05BD), (0x05BF, 0x05BF), (0x05C1, 0x05C2),
    (0x05C4, 0x05C4), (0x0640, 0x0640), (0x064B, 0x0652), (0x0660, 0x0669), (0x0670, 0x0670), (0x06D6, 0x06E4),
    (0x06E7, 0x06E8), (0x06EA, 0x06ED), (0x06F0, 0x06F9), (0x0901, 0x0903), (0x093C, 0x093C), (0x093E, 0x094D),
    (0x0951, 0x0954), (0x0962, 0x0963), (0x0966, 0x096F), (0x0981, 0x0983), (0x09BC, 0x09BC), (0x09BE, 0x09C4),
    (0x09C7, 0x09C8), (0x09CB, 0x09CD), (0x09D7, 0x09D7), (0x09E2, 0x09E3), (0x09E6, 0x09EF), (0x0A02, 0x0A02),
    (0x0A3C, 0x0A3C), (0x0A3E, 0x0A42), (0x0A47, 0x0A48), (0x0A4B, 0x0A4D), (0x0A66, 0x0A71), (0x0A81, 0x0A83),
    (0x0ABC, 0x0ABC), (0x0ABE, 0x0AC5), (0x0AC7, 0x0AC9), (0x0ACB, 0x0ACD), (0x0AE6, 0x0AEF), (0x0B01, 0x0B03),
    (0x0B3C, 0x0B3C), (0x0B3E, 0x0B43), (0x0B47, 0x0B48), (0x0B4B, 0x0B4D), (0x0B56, 0x0B57), (0x0B66, 0x0B6F),
    (0x0B82, 0x0B83), (0x0BBE, 0x0BC2), (0x0BC6, 0x0BC8), (0x0BCA, 0x0BCD), (0x0BD7, 0x0BD7), (0x0BE7, 0x0BEF),
    (0x0C01, 0x0C03), (0x0C3E, 0x0C44), (0x0C46, 0x0C48), (0x0C4A, 0x0C4D), (0x0C55, 0x0C56), (0x0C66, 0x0C6F),
    (0x0C82, 0x0C83), (0x0CBE, 0x0CC4), (0x0CC6, 0x0CC8), (0x0CCA, 0x0CCD), (0x0CD5, 0x0CD6), (0x0CE6, 0x0CEF),
    (0x0D02, 0x0D03), (0x0D3E, 0x0D43), (0x0D46, 0x0D48), (0x0D4A, 0x0D4D), (0x0D57, 0x0D57), (0x0D66, 0x0D6F),
    (0x0E31, 0x0E31), (0x0E34, 0x0E3A), (0x0E46, 0x0E4E), (0x0E50, 0x0E59), (0x0EB1, 0x0EB1), (0x0EB4, 0x0EB9),
    (0x0EBB, 0x0EBC), (0x0EC6, 0x0EC6), (0x0EC8, 0x0ECD), (0x0ED0, 0x0ED9), (0x0F18, 0x0F19), (0x0F20, 0x0F29),
    (0x0F35, 0x0F35), (0x0F37, 0x0F37), (0x0F39, 0x0F39), (0x0F3E, 0x0F3F), (0x0F71, 0x0F84), (0x0F86, 0x0F8B),
    (0x0F90, 0x0F95), (0x0F97, 0x0F97), (0x0F99, 0x0FAD), (0x0FB1, 0x0FB7), (0x0FB9, 0x0FB9), (0x20D0, 0x20DC),
    (0x20E1, 0x20E1), (0x3005, 0x3005), (0x302A, 0x302F), (0x3031, 0x3035), (0x3099, 0x309A), (0x309D, 0x309E),
    (0x30FC, 0x30FE),
];

/// Return whether `character` is an XML 1.0 character (production 2).
///
/// Input: any `char`. Output: false for a control character other than tab, line feed, and carriage return, and
/// for U+FFFE and U+FFFF. A Rust `char` is never a surrogate, so this covers every other exclusion.
pub(crate) fn is_xml_character(character: char) -> bool {
    !matches!(
        character,
        '\u{0}'..='\u{8}' | '\u{B}' | '\u{C}' | '\u{E}'..='\u{1F}' | '\u{FFFE}' | '\u{FFFF}'
    )
}

/// Return whether `byte` is XML white space: space, tab, carriage return, or line feed (production 3).
pub(crate) fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n')
}

/// Return whether `character` lies in one of the sorted inclusive `ranges`. A character above U+FFFF lies in none.
fn in_ranges(character: char, ranges: &[(u16, u16)]) -> bool {
    let Ok(code) = u16::try_from(u32::from(character)) else {
        return false;
    };
    ranges
        .binary_search_by(|&(low, high)| {
            if high < code {
                Ordering::Less
            } else if low > code {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

/// Return whether `character` can start a name: a letter, `_`, or `:`.
fn is_name_start(character: char) -> bool {
    character == '_' || character == ':' || in_ranges(character, &LETTERS)
}

/// Return whether `character` can continue a name: a name start, a digit, a combining character, an extender,
/// `.`, or `-`.
fn is_name_character(character: char) -> bool {
    is_name_start(character) || character == '.' || character == '-' || in_ranges(character, &MARKS)
}

/// A position in the text of one piece of markup.
struct Cursor<'t> {
    /// The text after the position.
    rest: &'t str,
}

impl<'t> Cursor<'t> {
    /// Skip XML white space and return whether there was any.
    fn space(&mut self) -> bool {
        let trimmed = self.rest.trim_start_matches([' ', '\t', '\r', '\n']);
        let skipped = trimmed.len() < self.rest.len();
        self.rest = trimmed;
        skipped
    }

    /// Consume `text` when the rest starts with it, and return whether it did.
    fn literal(&mut self, text: &str) -> bool {
        match self.rest.strip_prefix(text) {
            Some(rest) => {
                self.rest = rest;
                true
            }
            None => false,
        }
    }

    /// Consume a name and return it, or `None` when the rest does not start with a name.
    fn name(&mut self) -> Option<&'t str> {
        if !self.rest.starts_with(is_name_start) {
            return None;
        }
        let length = self
            .rest
            .find(|character| !is_name_character(character))
            .unwrap_or(self.rest.len());
        let (name, rest) = self.rest.split_at(length);
        self.rest = rest;
        Some(name)
    }

    /// Consume a value in matching single or double quotes and return the text between them.
    fn quoted(&mut self) -> Option<&'t str> {
        let quote = self
            .rest
            .chars()
            .next()
            .filter(|&quote| quote == '"' || quote == '\'')?;
        let (value, rest) = self.rest[1..].split_once(quote)?;
        self.rest = rest;
        Some(value)
    }

    /// Consume `S name S? = S? value` of the XML declaration and return the value. Keep the position when the
    /// rest does not start with it.
    fn pseudo_attribute(&mut self, name: &str) -> Option<&'t str> {
        let start = self.rest;
        let mut value = None;
        if self.space() && self.literal(name) {
            self.space();
            if self.literal("=") {
                self.space();
                value = self.quoted();
            }
        }
        if value.is_none() {
            self.rest = start;
        }
        value
    }
}

/// Return the UTF-8 length of the character that a reference names, or `None` when it is not valid.
///
/// Input: the text between `&` and `;`, such as `amp`, `#60`, or `#x3C`. Output: the length of the predefined
/// entity text or of the referenced character. A character reference has at least one digit, a lowercase `x`
/// for hexadecimal digits, and names an XML character. Any other entity name is undefined.
pub(crate) fn reference_length(reference: &str) -> Option<usize> {
    let (digits, radix) = if let Some(digits) = reference.strip_prefix("#x") {
        (digits, 16)
    } else if let Some(digits) = reference.strip_prefix('#') {
        (digits, 10)
    } else {
        return matches!(reference, "amp" | "lt" | "gt" | "apos" | "quot").then_some(1);
    };
    if digits.is_empty() || !digits.chars().all(|digit| digit.is_digit(radix)) {
        return None;
    }
    let code = u32::from_str_radix(digits, radix).ok()?;
    char::from_u32(code)
        .filter(|&character| is_xml_character(character))
        .map(char::len_utf8)
}

/// Return whether an attribute value holds no `<` and only valid references.
fn attribute_value_is_well_formed(value: &str) -> bool {
    if value.contains('<') {
        return false;
    }
    let mut rest = value;
    while let Some(at) = rest.find('&') {
        let Some((reference, after)) = rest[at + 1..].split_once(';') else {
            return false;
        };
        if reference_length(reference).is_none() {
            return false;
        }
        rest = after;
    }
    true
}

/// Return whether a start tag or an empty-element tag is well-formed.
///
/// Input: the whole tag, such as `<table:table-cell office:value="1"/>`. Output: true for a name followed by
/// attributes, each after white space, with valid values and no repeated name, and optional white space at the end.
pub(crate) fn tag_is_well_formed(markup: &str) -> bool {
    let Some(content) = markup
        .strip_prefix('<')
        .and_then(|rest| rest.strip_suffix("/>").or_else(|| rest.strip_suffix('>')))
    else {
        return false;
    };
    let mut cursor = Cursor { rest: content };
    if cursor.name().is_none() {
        return false;
    }
    let mut names = BTreeSet::new();
    loop {
        let spaced = cursor.space();
        if cursor.rest.is_empty() {
            return true;
        }
        if !spaced {
            return false;
        }
        let Some(name) = cursor.name() else {
            return false;
        };
        cursor.space();
        if !cursor.literal("=") {
            return false;
        }
        cursor.space();
        let Some(value) = cursor.quoted() else {
            return false;
        };
        if !names.insert(name) || !attribute_value_is_well_formed(value) {
            return false;
        }
    }
}

/// Return whether an end tag, such as `</table:table >`, holds a name and only white space after it.
pub(crate) fn end_tag_is_well_formed(markup: &str) -> bool {
    let Some(content) = markup
        .strip_prefix("</")
        .and_then(|rest| rest.strip_suffix('>'))
    else {
        return false;
    };
    let mut cursor = Cursor { rest: content };
    let named = cursor.name().is_some();
    cursor.space();
    named && cursor.rest.is_empty()
}

/// Return whether character data, outside markup and references, holds no `]]>`.
pub(crate) fn text_is_well_formed(text: &str) -> bool {
    !text.contains("]]>")
}

/// Return whether a comment, such as `<!-- note -->`, holds no `--` and does not end with `-`.
pub(crate) fn comment_is_well_formed(markup: &str) -> bool {
    markup
        .strip_prefix("<!--")
        .and_then(|rest| rest.strip_suffix("-->"))
        .is_some_and(|content| !content.contains("--") && !content.ends_with('-'))
}

/// Return whether a processing instruction, such as `<?target data?>`, has a valid name other than `xml` in any
/// letter case, followed by the end or by white space.
pub(crate) fn processing_instruction_is_well_formed(markup: &str) -> bool {
    let Some(content) = markup
        .strip_prefix("<?")
        .and_then(|rest| rest.strip_suffix("?>"))
    else {
        return false;
    };
    let mut cursor = Cursor { rest: content };
    cursor
        .name()
        .is_some_and(|target| !target.eq_ignore_ascii_case("xml"))
        && (cursor.rest.is_empty() || cursor.space())
}

/// Return whether `name` is an encoding name of XML 1.0 (production `EncName`): an ASCII letter, then ASCII letters,
/// digits, `.`, `_`, and `-`.
fn is_encoding_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

/// The Python codecs that read a part of ASCII bytes as the same text, by module name.
///
/// These are the codecs of Python 3.13 that Expat, through the codec handler of DesignOptPy, accepts for such a part:
/// UTF-8 (`utf_8`, `utf_8_sig`), ASCII, Latin-1, the ISO-8859, Windows, DOS, Mac, and KOI8 code pages, and the
/// seven-bit ISO-2022-JP codecs. Left out, although Python can accept them: `mbcs` and `oem`, which exist only on
/// Windows; `hz`, which reads `~` as an escape; and `unicode_escape` and `raw_unicode_escape`, which read `\` as an
/// escape.
const ASCII_COMPATIBLE_CODECS: &str = "\
    ascii charmap cp1006 cp1125 cp1250 cp1251 cp1252 cp1253 cp1254 cp1255 cp1256 cp1257 cp1258 cp437 \
    cp720 cp737 cp775 cp850 cp852 cp855 cp856 cp857 cp858 cp860 cp861 cp862 cp863 cp865 cp866 cp869 \
    cp874 hp_roman8 iso2022_jp iso2022_jp_1 iso2022_jp_2 iso2022_jp_2004 iso2022_jp_3 iso2022_jp_ext \
    iso8859_10 iso8859_11 iso8859_13 iso8859_14 iso8859_15 iso8859_16 iso8859_2 iso8859_3 iso8859_4 \
    iso8859_5 iso8859_6 iso8859_7 iso8859_8 iso8859_9 koi8_r koi8_t koi8_u kz1048 latin_1 mac_croatian \
    mac_cyrillic mac_greek mac_iceland mac_latin2 mac_roman mac_romanian mac_turkish palmos ptcp154 \
    tis_620 utf_8 utf_8_sig";

/// The keys of `encodings.aliases.aliases` (Python 3.13) whose codec is in `ASCII_COMPATIBLE_CODECS`.
///
/// Keys that start with a digit are left out, because an XML encoding name starts with a letter.
const ASCII_COMPATIBLE_ALIASES: &str = "\
    ansi_x3.4_1968 ansi_x3.4_1986 ansi_x3_4_1968 arabic asmo_708 cp1051 cp154 cp367 cp65001 cp819 \
    cp866u cp_gr cp_is csHPRoman8 csascii csibm855 csibm857 csibm858 csibm860 csibm861 csibm863 \
    csibm865 csibm866 csibm869 csiso2022jp csisolatin1 csisolatin2 csisolatin3 csisolatin4 csisolatin5 \
    csisolatin6 csisolatinarabic csisolatincyrillic csisolatingreek csisolatinhebrew cskoi8r \
    cspc775baltic cspc850multilingual cspc862latinhebrew cspc8codepage437 cspcp852 csptcp154 cyrillic \
    cyrillic_asian ecma_114 ecma_118 elot_928 greek greek8 hebrew ibm1051 ibm1125 ibm367 ibm437 ibm775 \
    ibm819 ibm850 ibm852 ibm855 ibm857 ibm858 ibm860 ibm861 ibm862 ibm863 ibm865 ibm866 ibm869 \
    iso2022jp iso2022jp_1 iso2022jp_2 iso2022jp_2004 iso2022jp_3 iso2022jp_ext iso646_us iso8859 \
    iso8859_1 iso_2022_jp iso_2022_jp_1 iso_2022_jp_2 iso_2022_jp_2004 iso_2022_jp_3 iso_2022_jp_ext \
    iso_646.irv_1991 iso_8859_1 iso_8859_10 iso_8859_10_1992 iso_8859_11 iso_8859_11_2001 iso_8859_13 \
    iso_8859_14 iso_8859_14_1998 iso_8859_15 iso_8859_16 iso_8859_16_2001 iso_8859_1_1987 iso_8859_2 \
    iso_8859_2_1987 iso_8859_3 iso_8859_3_1988 iso_8859_4 iso_8859_4_1988 iso_8859_5 iso_8859_5_1988 \
    iso_8859_6 iso_8859_6_1987 iso_8859_7 iso_8859_7_1987 iso_8859_8 iso_8859_8_1988 iso_8859_9 \
    iso_8859_9_1989 iso_celtic iso_ir_100 iso_ir_101 iso_ir_109 iso_ir_110 iso_ir_126 iso_ir_127 \
    iso_ir_138 iso_ir_144 iso_ir_148 iso_ir_157 iso_ir_166 iso_ir_199 iso_ir_226 iso_ir_6 kz_1048 l1 \
    l10 l2 l3 l4 l5 l6 l7 l8 l9 latin latin1 latin10 latin2 latin3 latin4 latin5 latin6 latin7 latin8 \
    latin9 mac_centeuro maccentraleurope maccyrillic macgreek maciceland macintosh maclatin2 macroman \
    macturkish pt154 r8 rk1048 roman8 ruscii strk1048_2002 thai tis620 tis_620_0 tis_620_2529_0 \
    tis_620_2529_1 u8 us us_ascii utf utf8 utf8_ucs2 utf8_ucs4 windows_1250 windows_1251 windows_1252 \
    windows_1253 windows_1254 windows_1255 windows_1256 windows_1257 windows_1258";

/// Return the key under which Python looks up the codec of `name`.
///
/// Output: `name` in lowercase, with each run of characters other than ASCII letters, digits, and `.` replaced by one
/// `_`, and no `_` at the start or the end. This is `encodings.normalize_encoding` after the lowercase step of
/// `codecs.lookup`, so `UTF--8`, `utf__8`, and `utf_8` give the same key.
fn python_codec_key(name: &str) -> String {
    let mut key = String::with_capacity(name.len());
    let mut separator = false;
    for character in name.chars() {
        if character.is_ascii_alphanumeric() || character == '.' {
            if separator && !key.is_empty() {
                key.push('_');
            }
            key.push(character.to_ascii_lowercase());
            separator = false;
        } else {
            separator = true;
        }
    }
    key
}

/// Return whether DesignOptPy reads a part of ASCII bytes that declares the encoding `name` as the same text.
///
/// Input: a valid encoding name. Output: true when Python resolves `name` to a codec of `ASCII_COMPATIBLE_CODECS`,
/// as `encodings.search_function` does: the normalized key (`python_codec_key`), or that key with `.` replaced by
/// `_`, is an alias of `ASCII_COMPATIBLE_ALIASES`, or the key itself, without a `.`, is a codec module name.
///
/// Theory: Expat decodes a part that declares another encoding than UTF-8 through a Python codec, one byte at a
/// time, and Expat accepts only a codec that maps the ASCII characters of XML to themselves. A part of ASCII bytes
/// therefore gives the same text in these codecs as when it is read as UTF-8. Python rejects a declared UTF-8 alias
/// (such as `UTF8`) or ASCII for any byte above 127, and decodes a single-byte code page to other characters than
/// UTF-8 does, so this reader accepts these names only for ASCII parts. A name that Python does not know, such as
/// `latin01`, raises an error there, and this reader rejects it too.
fn reads_ascii_unchanged(name: &str) -> bool {
    let key = python_codec_key(name);
    let listed = |list: &str, candidate: &str| {
        list.split_ascii_whitespace()
            .any(|entry| entry == candidate)
    };
    listed(ASCII_COMPATIBLE_ALIASES, &key)
        || listed(ASCII_COMPATIBLE_ALIASES, &key.replace('.', "_"))
        || (!key.contains('.') && listed(ASCII_COMPATIBLE_CODECS, &key))
}

/// Return whether the XML declaration, such as `<?xml version="1.0" encoding="UTF-8"?>`, is well-formed for
/// this reader.
///
/// Inputs: the declaration text, and whether every byte of the part is ASCII. Output: true for `version`, then the
/// optional `encoding` and `standalone`, in this order, with the values of the module documentation, and optional
/// white space at the end.
pub(crate) fn declaration_is_well_formed(markup: &str, ascii_part: bool) -> bool {
    let Some(content) = markup
        .strip_prefix("<?xml")
        .and_then(|rest| rest.strip_suffix("?>"))
    else {
        return false;
    };
    let mut cursor = Cursor { rest: content };
    let version = cursor.pseudo_attribute("version").is_some_and(|value| {
        value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    });
    let encoding = cursor.pseudo_attribute("encoding").is_none_or(|value| {
        is_encoding_name(value)
            && (value.eq_ignore_ascii_case("UTF-8") || (ascii_part && reads_ascii_unchanged(value)))
    });
    let standalone = cursor
        .pseudo_attribute("standalone")
        .is_none_or(|value| value == "yes" || value == "no");
    cursor.space();
    version && encoding && standalone && cursor.rest.is_empty()
}

/// Return whether `markup` starts with the valid head of a document type declaration, up to its `[` or `>`.
///
/// Input: the text from `<!DOCTYPE` to the end of the part. Output: true for `<!DOCTYPE`, white space, a name, an
/// optional `SYSTEM` or `PUBLIC` external identifier, optional white space, and then `[` or `>`.
pub(crate) fn doctype_head_is_well_formed(markup: &str) -> bool {
    let Some(rest) = markup.strip_prefix("<!DOCTYPE") else {
        return false;
    };
    let literal = |value: &str| value.chars().all(is_xml_character);
    let public = |value: &str| {
        value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b" \r\n-'()+,./:=?;!*#@$_%".contains(&byte))
    };
    let mut cursor = Cursor { rest };
    if !cursor.space() || cursor.name().is_none() {
        return false;
    }
    if cursor.space() {
        let external = if cursor.literal("SYSTEM") {
            Some(cursor.space() && cursor.quoted().is_some_and(literal))
        } else if cursor.literal("PUBLIC") {
            Some(
                cursor.space()
                    && cursor.quoted().is_some_and(public)
                    && cursor.space()
                    && cursor.quoted().is_some_and(literal),
            )
        } else {
            None
        };
        if external == Some(false) {
            return false;
        }
        cursor.space();
    }
    cursor.rest.starts_with(['[', '>'])
}
