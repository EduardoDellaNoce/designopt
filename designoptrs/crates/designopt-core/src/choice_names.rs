//! Choice names: one matching rule for the user-supplied names of a fixed set of choices.
//!
//! Behavior: a choice option takes one name from a fixed set of valid names, for example a solver,
//! a sampler, a distance metric, a plot style, or a file format. Every DesignOptRs parser of such a
//! name, the `from_name` functions and the binding argument parsers included, applies one rule, the
//! choice-name rule:
//!
//! - A user-supplied name matches a valid name when both are equal after one normalization.
//! - The normalization lowers the ASCII letters `A` to `Z` to `a` to `z` and reads `_` as `-`.
//!   No other character changes.
//! - The rule does not trim spaces and does not remove characters. Letters outside ASCII keep their
//!   case, so `"Ä"` does not match `"ä"`.
//!
//! For example, `"Two_Point"` and `"TWO-POINT"` both match the valid name `"two-point"`, while
//! `" two-point"` and `"twopoint"` match nothing. The parsed value is always the canonical choice,
//! the valid name as the library spells it. Records, logs, result files, `Display` text, and error
//! messages show the canonical name, never the spelling of the caller. DesignOptPy applies the same
//! rule (`designoptpy.core.choices`).
//!
//! Theory: the normalization maps each text to a comparison key, here called the choice key. Two
//! texts are equivalent when their keys are equal, so each valid name stands for one class of
//! equivalent spellings, and the valid name is the canonical representative of its class. Matching
//! is unambiguous only when no two valid names of one set have the same key. This condition is the
//! collision check. [`check_choice_names`] is a `const fn`, so a choice set can be checked when the
//! program is compiled: [`assert_choice_names!`](crate::assert_choice_names) checks the `ALL` list of
//! an enumeration, and [`choice!`](crate::choice) checks an inline list. A collision fails the
//! build with a message that names both names. The rule changes single bytes of the UTF-8 text and
//! leaves every byte of a non-ASCII character unchanged, so the key has the length of the text and
//! the comparison needs no allocation. Unicode case folding is not used: it is language dependent
//! and can map one character to several (`"ß"` folds to `"ss"`).
//!
//! Column and field names in data files and workbooks, option keys, file paths, and free-text labels
//! are not choice names. Their readers keep their own rules.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Return the choice-key byte of one UTF-8 byte: `A`-`Z` lowered, `_` read as `-`, others unchanged.
///
/// Input: any byte of a UTF-8 text. Output: the same byte, except an ASCII capital letter becomes its
/// lowercase letter and `_` becomes `-`. A byte of a multibyte character is at least `0x80`, so it
/// is never changed.
const fn choice_key_byte(byte: u8) -> u8 {
    match byte {
        b'A'..=b'Z' => byte + (b'a' - b'A'),
        b'_' => b'-',
        _ => byte,
    }
}

/// Return the choice key of a name: the ASCII letters `A`-`Z` lowered and each `_` replaced by `-`.
///
/// Input: any text. Output: a new text of the same length in bytes; every other character, spaces and
/// non-ASCII letters included, is unchanged. Two names match under the choice-name rule exactly when
/// their keys are equal.
pub fn choice_key(name: &str) -> String {
    name.chars()
        .map(|character| match character {
            'A'..='Z' => character.to_ascii_lowercase(),
            '_' => '-',
            _ => character,
        })
        .collect()
}

/// Return `true` when `given` names `valid` under the choice-name rule.
///
/// Inputs: the user-supplied text and one valid name. Output: `true` when both have the same choice
/// key ([`choice_key`]), compared byte by byte without allocation. The function is a `const fn`, so a
/// collision check can run when the program is compiled.
pub const fn choice_name_matches(given: &str, valid: &str) -> bool {
    let given = given.as_bytes();
    let valid = valid.as_bytes();
    if given.len() != valid.len() {
        return false;
    }
    let mut index = 0;
    while index < given.len() {
        if choice_key_byte(given[index]) != choice_key_byte(valid[index]) {
            return false;
        }
        index += 1;
    }
    true
}

/// Return the valid name that `given` names under the choice-name rule, or `None`.
///
/// Inputs: the user-supplied text and the valid names in their canonical spelling. Output: the first
/// valid name with the choice key of `given`. A set without collisions (see [`check_choice_names`])
/// has at most one such name. The result is the canonical spelling, never `given`.
pub fn canonical_choice<'a>(given: &str, valid: &[&'a str]) -> Option<&'a str> {
    valid
        .iter()
        .copied()
        .find(|name| choice_name_matches(given, name))
}

/// Return the valid names as error-message text: each name in single quotes, separated by commas.
///
/// Input: the valid names in their canonical spelling. Output: for example `'two-point', 'three-point'`,
/// the form that DesignOptPy error messages use.
pub fn choice_list(valid: &[&str]) -> String {
    valid
        .iter()
        .map(|name| format!("'{name}'"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Append `text` to `buffer` from position `at`, and return the position after it.
///
/// Inputs: the message buffer, the next free position, and the text. Output: the next free position.
/// Bytes beyond the buffer end are dropped, so a long name shortens the message instead of failing.
const fn push_text(buffer: &mut [u8; 240], mut at: usize, text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() && at < buffer.len() {
        buffer[at] = bytes[index];
        at += 1;
        index += 1;
    }
    at
}

/// Panic with a message that names both colliding names.
///
/// Inputs: two valid names of one set with one choice key. The function builds the message in a
/// fixed buffer, because a `const fn` cannot format text. When the buffer cuts a multibyte
/// character, the message falls back to a text without the names.
const fn collision(first: &str, second: &str) -> ! {
    let mut buffer = [b' '; 240];
    let mut at = push_text(&mut buffer, 0, "choice names '");
    at = push_text(&mut buffer, at, first);
    at = push_text(&mut buffer, at, "' and '");
    at = push_text(&mut buffer, at, second);
    at = push_text(&mut buffer, at, "' have the same choice key");
    let (message, _) = buffer.split_at(at);
    match core::str::from_utf8(message) {
        Ok(text) => panic!("{}", text),
        Err(_) => panic!("two choice names of one set have the same choice key"),
    }
}

/// Check that no two valid names of one choice set have the same choice key.
///
/// Input: the valid names of one set. Output: none; the function returns normally for a set without
/// collisions. Errors: it panics with a message that names both names when two names have one key,
/// also when one name occurs twice. In a `const` item the panic fails the build, so the check runs
/// when the program is compiled; [`assert_choice_names!`](crate::assert_choice_names) and
/// [`choice!`](crate::choice) use it that way.
pub const fn check_choice_names(names: &[&str]) {
    let mut first = 0;
    while first < names.len() {
        let mut second = first + 1;
        while second < names.len() {
            if choice_name_matches(names[first], names[second]) {
                collision(names[first], names[second]);
            }
            second += 1;
        }
        first += 1;
    }
}

/// Check at compile time that the choice names of an enumeration are distinct.
///
/// Input: an enumeration type with an associated `const ALL: [Self; N]` that lists every choice and
/// a `const fn as_str(self) -> &'static str` that returns its canonical name; a second argument
/// names another `const fn` of that signature, such as `name`. Output: an anonymous `const` item.
/// Errors: the build fails with a message that names both names when two choices have one choice
/// key. Place the macro beside the `impl` block that defines `ALL` and the name function.
#[macro_export]
macro_rules! assert_choice_names {
    ($choice:ty) => {
        $crate::assert_choice_names!($choice, as_str);
    };
    ($choice:ty, $name:ident) => {
        const _: () = {
            let all = <$choice>::ALL;
            let mut names = [""; <$choice>::ALL.len()];
            let mut index = 0;
            while index < all.len() {
                names[index] = all[index].$name();
                index += 1;
            }
            $crate::choice_names::check_choice_names(&names);
        };
    };
}

/// Return the canonical name from an inline list that a user-supplied text names, or `None`.
///
/// Inputs: an expression of type `&str` and a bracketed list of string literals, the valid names in
/// their canonical spelling. Output: `Option<&'static str>`, the canonical name or `None`. The macro
/// checks the list for collisions when the program is compiled, so an inline choice set at a parse
/// site has the same check as an enumeration. Match on the result with the canonical names:
///
/// ```
/// let mode = match designopt_core::choice!("Two_Point", ["two-point", "three-point"]) {
///     Some("two-point") => 2,
///     Some("three-point") => 3,
///     _ => 0,
/// };
/// assert_eq!(mode, 2);
/// ```
#[macro_export]
macro_rules! choice {
    ($given:expr, [$($name:literal),+ $(,)?]) => {{
        const NAMES: &[&str] = &[$($name),+];
        const _: () = $crate::choice_names::check_choice_names(NAMES);
        $crate::choice_names::canonical_choice($given, NAMES)
    }};
}
