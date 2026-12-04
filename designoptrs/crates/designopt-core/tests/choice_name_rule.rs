//! Protects the choice-name rule: ASCII case folding, `_` read as `-`, and nothing else.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::choice_names::{
    canonical_choice, check_choice_names, choice_key, choice_list, choice_name_matches,
};

const STENCILS: &[&str] = &["two-point", "three-point"];

/// Spellings that differ only in ASCII letter case or in `_` against `-` select the canonical name.
#[test]
fn case_and_underscore_spellings_select_the_canonical_name() {
    for given in ["two-point", "Two-Point", "TWO_POINT", "two_point"] {
        assert_eq!(
            canonical_choice(given, STENCILS),
            Some("two-point"),
            "{given}"
        );
    }
    assert_eq!(choice_key("Max_Distance"), "max-distance");
}

/// Letters outside ASCII keep their case and never fold to an ASCII letter.
#[test]
fn non_ascii_letters_do_not_fold() {
    assert!(!choice_name_matches("ä", "Ä"));
    // Unicode case folding maps the long s (U+017F) to `s`.
    assert!(!choice_name_matches("\u{17f}ingle", "single"));
    assert_eq!(choice_key("Ä_x"), "Ä-x");
}

/// A space, a removed separator, or a repeated separator names no choice, and the error list keeps set order.
#[test]
fn a_near_miss_names_nothing() {
    // The rule trims and removes nothing, so the keys of these near misses differ from `two-point`.
    for given in [" two-point", "twopoint", "two point", "two--point"] {
        assert_eq!(canonical_choice(given, STENCILS), None, "{given}");
    }
    assert_eq!(choice_list(STENCILS), "'two-point', 'three-point'");
}

/// The inline macro returns the canonical name for a match arm and `None` for a near miss.
#[test]
fn the_inline_choice_macro_returns_the_canonical_name() {
    // The macro checks the set for collisions when the test compiles.
    assert_eq!(
        designopt_core::choice!("PROJECTION", ["refit", "projection"]),
        Some("projection")
    );
    assert_eq!(
        designopt_core::choice!("re fit", ["refit", "projection"]),
        None
    );
}

/// A set with two names of one choice key fails with a message that names both names.
#[test]
#[should_panic(
    expected = "choice names 'max-distance' and 'Max_Distance' have the same choice key"
)]
fn two_names_with_one_key_fail_with_both_names() {
    // The same function fails the build in a `const` item, so this run-time call shows the compile-time message.
    check_choice_names(&["random", "max-distance", "Max_Distance"]);
}
