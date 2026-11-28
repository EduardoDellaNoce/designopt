//! Protects the palette tables and the DesignOptPy selection rules.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::DesignOptError;
use designopt_plotting::palettes::{
    ColorChoice, IBM, OKABE_ITO, PaletteColor, TolPalette, color_palette_ibm,
    color_palette_okabe_ito, color_palette_tol,
};
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Convert byte rows into the float rows of DesignOptPy: each channel divided by 255.
fn float_rows(rows: &[[u8; 3]]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| row.iter().map(|&byte| f64::from(byte) / 255.0).collect())
        .collect()
}

/// Convert a JSON list of rows into float rows.
fn json_rows(value: &Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .expect("row list")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row")
                .iter()
                .map(|v| v.as_f64().expect("channel"))
                .collect()
        })
        .collect()
}

/// Return the stored table of one vector case: IBM, Okabe-Ito, or the named Tol palette.
fn table(case: &Value) -> &'static [PaletteColor] {
    match case["function"].as_str().expect("function") {
        "color_palette_ibm" => &IBM,
        "color_palette_okabe_ito" => &OKABE_ITO,
        "color_palette_tol" => {
            TolPalette::from_name(case["palette_type"].as_str().expect("palette type"))
                .expect("known Tol palette")
                .colors()
        }
        other => panic!("unknown palette function {other}"),
    }
}

/// The stored tables equal the DesignOptPy tables: for IBM, Okabe-Ito, and every Tol palette, the
/// color names (or no names) and the rows, compared as `byte / 255` with the stored floats.
///
/// Fixture: `G190-palette-tables.json`. Tolerance: exact; the floats read back bit for bit.
/// Regression: a mistyped channel, a missing row, or a wrong name in a copied table.
#[test]
fn palette_tables_match_the_reference_vector() {
    let vector = reference_vector("G190-palette-tables.json");
    let cases = vector["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 2 + TolPalette::ALL.len());
    let tol_names: Vec<&str> = cases[2..]
        .iter()
        .map(|case| case["palette_type"].as_str().expect("palette type"))
        .collect();
    let all: Vec<&str> = TolPalette::ALL.iter().map(|p| p.as_str()).collect();
    assert_eq!(tol_names, all, "Tol palette order");
    for case in cases {
        let colors = table(case);
        let context = format!("{} {}", case["function"], case["palette_type"]);
        let rgb: Vec<[u8; 3]> = colors.iter().map(|color| color.rgb).collect();
        assert_eq!(float_rows(&rgb), json_rows(&case["rgb"]), "{context}");
        let names: Option<Vec<&str>> = case["names"].as_array().map(|names| {
            names
                .iter()
                .map(|name| name.as_str().expect("name"))
                .collect()
        });
        match names {
            Some(names) => {
                let stored: Vec<Option<&str>> = colors.iter().map(|color| color.name).collect();
                let wanted: Vec<Option<&str>> = names.into_iter().map(Some).collect();
                assert_eq!(stored, wanted, "{context}");
            }
            None => assert!(colors.iter().all(|color| color.name.is_none()), "{context}"),
        }
    }
}

/// Each selection of the vector file gives the DesignOptPy rows, or an input error where
/// DesignOptPy raises `ValueError`: request order and repetitions, ASCII case-insensitive names,
/// cyclic Tol indices of both signs, bounded IBM indices, and names on unnamed Tol palettes.
///
/// Fixture: `G190-palette-selection.json`; integers become `ColorChoice::Index`, strings
/// `ColorChoice::Name`, and `null` selects every color. Tolerance: exact.
/// Regression: wrong cyclic arithmetic for negative Tol indices, case-sensitive names,
/// out-of-range indices accepted, or names accepted by unnamed palettes.
#[test]
fn palette_selection_matches_the_reference_vector() {
    let vector = reference_vector("G190-palette-selection.json");
    for case in vector["cases"].as_array().expect("cases") {
        let requests: Option<Vec<ColorChoice<'_>>> = case["index"].as_array().map(|items| {
            items
                .iter()
                .map(|item| match item {
                    Value::String(name) => ColorChoice::Name(name),
                    number => ColorChoice::Index(number.as_i64().expect("integer index")),
                })
                .collect()
        });
        let selection = requests.as_deref();
        let result = match case["function"].as_str().expect("function") {
            "color_palette_ibm" => color_palette_ibm(selection),
            "color_palette_okabe_ito" => color_palette_okabe_ito(selection),
            "color_palette_tol" => color_palette_tol(
                selection,
                TolPalette::from_name(case["palette_type"].as_str().expect("palette type"))
                    .expect("known Tol palette"),
            ),
            other => panic!("unknown palette function {other}"),
        };
        let context = format!(
            "{} {} {}",
            case["function"], case["palette_type"], case["index"]
        );
        if case.get("error").is_some() {
            assert!(
                matches!(result, Err(DesignOptError::InvalidInput(_))),
                "{context}: {result:?}"
            );
        } else {
            let rows = result.unwrap_or_else(|error| panic!("{context}: {error}"));
            assert_eq!(float_rows(&rows), json_rows(&case["expected"]), "{context}");
        }
    }
}

/// Every Tol palette name reads back to its palette under the choice-name rule, and no alias applies.
///
/// Fixture: `TolPalette::ALL`, plus `"BRIGHT"` and `"Discrete_Rainbow"`, which name `bright` and
/// `discrete-rainbow`, and the near miss `"discreterainbow"`.
/// Regression: a shared palette name that differs from DesignOptPy.
#[test]
fn tol_palette_names_round_trip() {
    for palette in TolPalette::ALL {
        assert_eq!(TolPalette::from_name(palette.as_str()), Some(palette));
    }
    assert_eq!(TolPalette::from_name("BRIGHT"), Some(TolPalette::Bright));
    assert_eq!(
        TolPalette::from_name("Discrete_Rainbow").map(TolPalette::as_str),
        Some("discrete-rainbow")
    );
    assert_eq!(TolPalette::from_name("discreterainbow"), None);
    assert_eq!(TolPalette::default(), TolPalette::Bright);
}
