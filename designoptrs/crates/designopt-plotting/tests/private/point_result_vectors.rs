//! Protects the arithmetic of the point-result views against the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use ndarray::Array2;
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of this crate.
fn reference_vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Decode a number, including the tagged nonfinite form of the reference vectors.
fn value(item: &Value) -> f64 {
    if let Some(number) = item.as_f64() {
        return number;
    }
    assert_eq!(item["state"], "nonfinite", "not a number: {item}");
    match item["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other:?}"),
    }
}

/// Decode a list of numbers.
fn vector(item: &Value) -> Vec<f64> {
    item.as_array().expect("a list").iter().map(value).collect()
}

/// Decode a list of rows into a matrix.
fn matrix(item: &Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = item.as_array().expect("rows").iter().map(vector).collect();
    let columns = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), columns), rows.concat()).expect("rectangular rows")
}

/// Decode a list of indices.
fn indices(item: &Value) -> Vec<usize> {
    item.as_array()
        .expect("a list")
        .iter()
        .map(|i| i.as_u64().expect("an index") as usize)
        .collect()
}

/// Assert that two numbers agree within an absolute tolerance.
fn assert_close(actual: f64, expected: f64, tolerance: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{context}: {actual} differs from {expected}"
    );
}

/// The normalized panels match DesignOptPy for finite bounds, one infinite bound, equal bounds,
/// and a constant unbounded history, including the "history range" flags and the final-minus-current
/// differences.
///
/// Fixture: `G122-design-normalization.json`. Tolerance: absolute `1e-12`; flags compare exactly.
/// Regression: drift from the DesignOptPy normalization, for example a fixed coordinate that is
/// not mapped to zero or a history range used for a bounded coordinate.
#[test]
fn normalized_histories_match_the_reference_vectors() {
    let vectors = reference_vectors("G122-design-normalization.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let designs = matrix(&case["designs"]);
        let (normalized, flags) = normalized_histories(
            designs.view(),
            &vector(&case["lower_bounds"]),
            &vector(&case["upper_bounds"]),
        );
        let error = final_minus_current(normalized.view());
        let expected = &case["expected"];
        for (actual, wanted) in normalized
            .iter()
            .zip(matrix(&expected["normalized"]).iter())
        {
            assert_close(*actual, *wanted, 1e-12, name);
        }
        for (actual, wanted) in error
            .iter()
            .zip(matrix(&expected["normalized_error"]).iter())
        {
            assert_close(*actual, *wanted, 1e-12, name);
        }
        let wanted_flags: Vec<bool> = expected["history_range"]
            .as_array()
            .unwrap()
            .iter()
            .map(|flag| flag.as_bool().unwrap())
            .collect();
        assert_eq!(flags, wanted_flags, "{name}");
    }
}

/// The display limits of one design coordinate match DesignOptPy `_design_limits` (bounds first,
/// padded history extremes for infinite bounds, widened equal limits).
///
/// Fixture: `G122-display-limits.json`. Tolerance: relative `1e-12`.
/// Regression: a design axis built from an infinite bound or a collapsed range.
#[test]
fn display_limits_match_the_reference_vectors() {
    let vectors = reference_vectors("G122-display-limits.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (low, high) = design_limits(
            value(&case["lower_bound"]),
            value(&case["upper_bound"]),
            &vector(&case["history"]),
            true,
        )
        .unwrap();
        let expected = vector(&case["expected"]);
        for (actual, wanted) in [(low, expected[0]), (high, expected[1])] {
            assert_close(actual, wanted, 1e-12 * wanted.abs().max(1.0), name);
        }
    }
}

/// The contour levels match DesignOptPy `_contour_levels`: quantile levels when the rule gives at
/// least two, otherwise the count fallback; explicit levels stay unchanged. Exact decimal ties round
/// to even, as Python does (`[0, 1, 1.25, 4]` with three levels gives `[0.75, 1.12, 1.94]`).
///
/// Fixture: `G122-quantile-contour-levels.json`. Comparison: exact (three significant digits).
/// Regression: drift from the quantile rule, or a "levels at quantiles" key without quantile levels.
#[test]
fn quantile_levels_match_the_reference_vectors() {
    let vectors = reference_vectors("G122-quantile-contour-levels.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let values = matrix(&case["values"]);
        let (low, high) = crate::frame::data_range(values.iter().copied()).unwrap();
        let requested = match case["levels"].as_u64() {
            Some(count) => ContourLevels::Count(count as usize),
            None => ContourLevels::Values(vector(&case["levels"])),
        };
        match (&requested, &case["expected"]) {
            (ContourLevels::Count(count), Value::String(kind)) => {
                assert_eq!(kind, "count");
                assert_eq!(
                    quantile_levels(values.iter().copied(), *count),
                    None,
                    "{name}"
                );
                if high > low {
                    assert!(!resolve_levels(values.view(), &requested, low, high).quantile);
                }
            }
            (ContourLevels::Count(count), expected) => {
                let levels = quantile_levels(values.iter().copied(), *count);
                assert_eq!(levels, Some(vector(expected)), "{name}");
                assert!(resolve_levels(values.view(), &requested, low, high).quantile);
            }
            (ContourLevels::Values(levels), expected) => {
                let resolved = resolve_levels(values.view(), &requested, low, high);
                assert_eq!(&resolved.levels, levels, "{name}");
                assert_eq!(resolved.levels, vector(expected), "{name}");
                assert!(!resolved.quantile);
            }
        }
    }
    assert_eq!(
        quantile_levels([0.0, 1.0, 1.25, 4.0].into_iter(), 3),
        Some(vec![0.75, 1.12, 1.94])
    );
}

/// The arrow displacements match DesignOptPy: scaled by the grid spans, shortened at the grid
/// edge, and zero for a zero gradient or a zero scale.
///
/// Fixture: `G122-gradient-arrow-displacement.json`. Tolerance: absolute `1e-12`.
/// Regression: an arrow head outside the grid, or a displacement that ignores the spans.
#[test]
fn arrow_displacements_match_the_reference_vectors() {
    let vectors = reference_vectors("G122-gradient-arrow-displacement.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let pair = |key: &str| {
            let v = vector(&case[key]);
            [v[0], v[1]]
        };
        let displacement = arrow_displacement(
            pair("origin"),
            pair("gradient"),
            pair("grid_low"),
            pair("grid_span"),
            value(&case["scale"]),
        );
        let expected = vector(&case["expected"]);
        for (actual, wanted) in displacement.iter().zip(&expected) {
            assert_close(*actual, *wanted, 1e-12, name);
        }
    }
}

/// Assert that two matrices agree within an absolute tolerance, where a NaN expectation requires
/// NaN.
fn assert_matrix_close(actual: &Array2<f64>, expected: &Array2<f64>, context: &str) {
    assert_eq!(actual.dim(), expected.dim(), "{context}");
    for (a, e) in actual.iter().zip(expected.iter()) {
        if e.is_nan() {
            assert!(a.is_nan(), "{context}: {a} differs from NaN");
        } else {
            assert_close(*a, *e, 1e-12, context);
        }
    }
}

/// The scalarized-objective columns match DesignOptPy `_scalarized_columns`: masked `+inf`,
/// final-minus-current differences, scaled normalization, and normalized differences.
///
/// Fixture: `G124-scalarized-objective-views.json` (a constant column and a masked entry, a final
/// row with an unavailable value, a column without a finite value, and a range below the smallest
/// normal double next to a range at the `1e307` magnitude limit). Tolerance: absolute `1e-12`; a
/// NaN expectation requires NaN.
/// Regression: overflow or a lost range in normalization, an infinite difference from an
/// unavailable final value, or a masked value drawn.
#[test]
fn scalarized_columns_match_the_reference_vectors() {
    let vectors = reference_vectors("G124-scalarized-objective-views.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let rows = matrix(&case["base_objectives"]);
        let columns = scalarized_columns(rows.view());
        let expected = &case["expected"];
        for (key, actual) in [
            ("masked", &columns.masked),
            ("differences", &columns.differences),
            ("normalized", &columns.normalized),
            ("normalized_differences", &columns.normalized_differences),
        ] {
            assert_matrix_close(actual, &matrix(&expected[key]), &format!("{name}: {key}"));
        }
    }
}

/// The arrow of the retained gradient policy has the DesignOptPy displacement.
///
/// Fixture: the selected record of `G132-retained-gradient-selection.json` (origin `[0.2, -0.4]`,
/// gradient `[3, 4]`, grid box `[-1, 1]^2`, scale 0.25). The case without a usable record has no
/// displacement and is skipped here (the selection is tested in `designopt-point`). Tolerance:
/// absolute `1e-12`.
/// Regression: a retained arrow drawn with another length or direction than DesignOptPy draws.
#[test]
fn retained_arrow_displacement_matches_the_reference_vectors() {
    let vectors = reference_vectors("G132-retained-gradient-selection.json");
    let mut checked = 0;
    for case in vectors["cases"].as_array().unwrap() {
        let expected = &case["expected"];
        if expected["displacement"]["state"] == "unavailable" {
            continue;
        }
        let pair = |item: &Value| {
            let v = vector(item);
            [v[0], v[1]]
        };
        let (low, high) = (pair(&case["grid_low"]), pair(&case["grid_high"]));
        let displacement = arrow_displacement(
            pair(&expected["origin"]),
            pair(&expected["gradient"]),
            low,
            [high[0] - low[0], high[1] - low[1]],
            value(&case["scale"]),
        );
        for (actual, wanted) in displacement.iter().zip(vector(&expected["displacement"])) {
            assert_close(*actual, wanted, 1e-12, case["name"].as_str().unwrap());
        }
        checked += 1;
    }
    assert_eq!(checked, 1);
}

/// The history tick rule matches DesignOptPy `_history_ticks`: every unique coordinate up to the
/// cap, otherwise evenly spread positions that keep both ends, with halves rounded up.
///
/// Fixture: `G133-history-ticks.json` (sparse history, the half-way case `0..5` with cap 3, a cap
/// above the count, even steps, one coordinate). Comparison: exact.
/// Regression: invented iteration labels, a lost endpoint, or halves rounded to even.
#[test]
fn history_ticks_match_the_reference_vectors() {
    let vectors = reference_vectors("G133-history-ticks.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let maximum = case["maximum"].as_u64().unwrap() as usize;
        assert_eq!(
            history_ticks(&vector(&case["iterations"]), maximum),
            vector(&case["expected"]),
            "{name}"
        );
    }
}

/// The Pareto view orders the archive stably by the first objective, rings exactly the population
/// rows that equal no archive row, colors over the DesignOptPy value range, and states the
/// magnification of fitted axes with the DesignOptPy panel heading.
///
/// Fixture: `G125-pareto-archive-order.json`. Comparison: exact for order and membership; relative
/// `1e-12` for the value range and the ratio. Each line of the DesignOptPy design-panel title appears
/// in the native note.
/// Regression: an unsorted front, a ringed archive member, or a wrong magnification note.
#[test]
fn pareto_archive_rules_match_the_reference_vectors() {
    let vectors = reference_vectors("G125-pareto-archive-order.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let designs = matrix(&case["pareto_designs"]);
        let objectives = matrix(&case["pareto_objectives"]);
        let population = matrix(&case["final_population_objectives"]);
        let expected = &case["expected"];
        assert_eq!(
            archive_order(objectives.view()),
            indices(&expected["order"]),
            "{name}"
        );
        assert_eq!(
            ringed_rows(population.view(), objectives.view()).0,
            indices(&expected["ringed_population_rows"]),
            "{name}"
        );
        let (low, high) = value_range(objectives.column(0));
        let range = vector(&expected["value_range"]);
        assert_close(low, range[0], 1e-12 * range[0].abs().max(1.0), name);
        assert_close(high, range[1], 1e-12 * range[1].abs().max(1.0), name);
        match (magnification(designs.view()), &expected["magnification"]) {
            (None, Value::Null) => {}
            (Some((narrow, wide, ratio)), wanted) if !wanted.is_null() => {
                assert_eq!(narrow as u64, wanted["narrow"].as_u64().unwrap(), "{name}");
                assert_eq!(wide as u64, wanted["wide"].as_u64().unwrap(), "{name}");
                let wanted_ratio = value(&wanted["ratio"]);
                assert_close(ratio, wanted_ratio, 1e-12 * wanted_ratio, name);
            }
            (actual, wanted) => panic!("{name}: magnification {actual:?} differs from {wanted}"),
        }
        let infinite = vec![f64::NEG_INFINITY; designs.ncols()];
        let plot = pareto_archive_svg(
            &ParetoArchiveData {
                pareto_designs: designs.view(),
                pareto_objectives: objectives.view(),
                final_population_objectives: Some(population.view()),
                lower_bounds: &infinite,
                upper_bounds: &vec![f64::INFINITY; designs.ncols()],
            },
            &ParetoArchivePlotOptions::default(),
            &PlotOptions::default(),
        )
        .unwrap();
        for line in expected["design_title"].as_str().unwrap().split('\n') {
            assert!(plot.svg.contains(line), "{name}: note lacks {line:?}");
        }
    }
}

/// The field band assignment gives no band to a cell with an unavailable corner: on a 3 by 3
/// landscape `x + y` on nodes `0, 1, 2` with `+inf` at the center node, all four cells touch the
/// center and stay unshaded; with `+inf` at the corner node `(0, 0)` only cell `[0, 0]` stays
/// unshaded, and the three others keep the band of their finite corner mean. A cell of large finite
/// corners whose sum overflows keeps the band of its mean.
///
/// Fixture: band edges `[0, 2, 4]`, and edges `[0, 5e307, 1e308]` for the 2 by 2 landscape
/// `[[5e307, 5.2e307], [5.4e307, 5.6e307]]` (mean `5.3e307`, band 1). Exact comparison (band
/// indices).
/// Regression: an unavailable value shaded as a band of the field, for example the darkest band of
/// an infinite corner mean, which reads as a high value at a rejected design; or a finite cell left
/// unshaded because its corner sum overflowed.
#[test]
fn field_bands_leave_cells_with_unavailable_corners_unshaded() {
    let edges = [0.0, 2.0, 4.0];
    let mut values = Array2::from_shape_fn((3, 3), |(j, i)| (i + j) as f64);
    values[[1, 1]] = f64::INFINITY;
    let bands = cell_bands(values.view(), &edges);
    assert!(bands.iter().all(Option::is_none), "{bands:?}");
    let mut values = Array2::from_shape_fn((3, 3), |(j, i)| (i + j) as f64);
    values[[0, 0]] = f64::INFINITY;
    let bands = cell_bands(values.view(), &edges);
    assert_eq!(bands[[0, 0]], None);
    // Corner means: cells [0, 1] and [1, 0] have (1 + 2 + 2 + 3) / 4 = 2, cell [1, 1] has 3.
    assert_eq!(bands[[0, 1]], Some(1));
    assert_eq!(bands[[1, 0]], Some(1));
    assert_eq!(bands[[1, 1]], Some(1));
    let large = ndarray::array![[5e307, 5.2e307], [5.4e307, 5.6e307]];
    let bands = cell_bands(large.view(), &[0.0, 5e307, 1e308]);
    assert_eq!(bands[[0, 0]], Some(1));
}
