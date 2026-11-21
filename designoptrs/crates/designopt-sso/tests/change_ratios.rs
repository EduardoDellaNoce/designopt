//! Protect the change ratios of postprocessed box and component metrics after a zero or nonfinite predecessor.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::batch::{postprocess_box, postprocess_components};
use designopt_sso::components::{
    ComponentLayout, ComponentOptimizationResult, ComponentRegionKind, ComponentSsoOptions,
    initialize_component_regions, optimize_components_seeded,
};
use designopt_sso::{BoxOptimizationResult, BoxSsoOptions, optimize_box_seeded};
use ndarray::{Array1, Array2, ArrayView2, Axis, array};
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

/// Read a number, or a nonfinite value tagged `{"state": "nonfinite", "value": ...}`.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    match value["value"].as_str().expect("nonfinite tag") {
        "nan" => f64::NAN,
        "positive_infinity" => f64::INFINITY,
        "negative_infinity" => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite tag {other}"),
    }
}

/// Read the series of a case as rows with one or more columns: a scalar series gives one column.
fn rows(value: &Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .expect("series")
        .iter()
        .map(|row| match row.as_array() {
            Some(columns) => columns.iter().map(number).collect(),
            None => vec![number(row)],
        })
        .collect()
}

/// Return whether a box ratio equals the expected ratio exactly, with NaN equal to NaN.
fn same(actual: f64, expected: f64) -> bool {
    (actual.is_nan() && expected.is_nan()) || actual == expected
}

/// Return whether a component ratio equals the expected ratio within relative `tolerance`, with `None` where the
/// expected ratio is NaN.
fn same_optional(actual: Option<f64>, expected: f64, tolerance: f64) -> bool {
    match actual {
        None => expected.is_nan(),
        Some(value) => (value - expected).abs() <= tolerance * expected.abs(),
    }
}

/// Return the disk performance deficit `x1^2 + x2^2 - 0.5` without physical requirements.
fn disk(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = samples.map_axis(Axis(1), |row| row.dot(&row) - 0.5);
    DesignEvaluation::new(
        deficits.insert_axis(Axis(1)),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Return a seeded box run and a seeded two-component run of the disk fixture, each with three retained iterations.
fn disk_runs() -> Result<(BoxOptimizationResult, ComponentOptimizationResult)> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let seed = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let box_options = BoxSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(0),
        ..BoxSsoOptions::default()
    };
    let box_result = optimize_box_seeded(&mut disk, &seed, &domain, &box_options, 4)?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let regions = initialize_component_regions(
        &seed,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    let component_options = ComponentSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(0),
        ..ComponentSsoOptions::default()
    };
    let component_result =
        optimize_components_seeded(&mut disk, &regions, &domain, &layout, &component_options, 4)?;
    assert_eq!(box_result.iterations.len(), 3);
    assert_eq!(component_result.iterations.len(), 3);
    Ok((box_result, component_result))
}

/// Postprocessed change ratios follow the DesignOptPy rule of the G007 vector: NaN in box metrics and `None` in
/// component metrics where the predecessor is zero, NaN, or infinite, or where the quotient is not finite.
///
/// The test replaces the measures of real records with each vector series. A scalar series replaces the box measures
/// before and after the trim, and the measures of the first component (the second component keeps the measure 1, so
/// the product equals the series value). A NaN entry becomes an unavailable component measure. The matrix case
/// replaces the two box side lengths and the two component measures. Tolerance: exact, except relative `1e-12` for
/// the component totals, whose product runs in logarithms.
/// Regression: `+inf` reads as a measured, unbounded growth in ratio plots.
#[test]
fn change_ratios_are_undefined_after_a_zero_or_nonfinite_predecessor() -> Result<()> {
    let vector = reference_vector("G007-change-ratios.json");
    let cases = vector["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 6);
    let (box_run, component_run) = disk_runs()?;
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let series = rows(&case["series"]);
        let expected = rows(&case["ratio"]);
        let columns = series[0].len();

        let mut result = box_run.clone();
        result.iterations.truncate(series.len());
        for (record, values) in result.iterations.iter_mut().zip(&series) {
            if columns == 1 {
                record.measure_before = values[0];
                record.measure_after = values[0];
            } else {
                record.interval_size_before_trim = Array1::from(values.clone());
                record.interval_size_after_trim = Array1::from(values.clone());
            }
        }
        let history = postprocess_box(&result)?.history.expect("history");
        for (row, wanted) in history.iter().zip(&expected) {
            if columns == 1 {
                for actual in [
                    row.ratio_measure_change_before_trim,
                    row.ratio_measure_change_after_trim,
                ] {
                    assert!(same(actual, wanted[0]), "{name}: {actual} != {wanted:?}");
                }
            } else {
                for actual in [
                    &row.ratio_interval_size_change_before_trim,
                    &row.ratio_interval_size_change_after_trim,
                ] {
                    assert!(
                        actual.iter().zip(wanted).all(|(a, b)| same(*a, *b)),
                        "{name}: {actual:?} != {wanted:?}"
                    );
                }
            }
        }

        let mut result = component_run.clone();
        result.iterations.truncate(series.len());
        for (record, values) in result.iterations.iter_mut().zip(&series) {
            for measures in [&mut record.measures_before, &mut record.measures_after] {
                for (component, estimate) in measures.iter_mut().enumerate() {
                    let value = values.get(component).copied().unwrap_or(1.0);
                    estimate.value = (!value.is_nan()).then_some(value);
                }
            }
        }
        let history = postprocess_components(&result)?.history.expect("history");
        for (row, wanted) in history.iter().zip(&expected) {
            for actual in [
                &row.ratio_component_measure_change_before_trim,
                &row.ratio_component_measure_change_after_trim,
            ] {
                assert!(
                    actual
                        .iter()
                        .zip(wanted)
                        .all(|(a, b)| same_optional(*a, *b, 0.0)),
                    "{name}: {actual:?} != {wanted:?}"
                );
            }
            if columns == 1 {
                for actual in [
                    row.ratio_measure_change_before_trim,
                    row.ratio_measure_change_after_trim,
                ] {
                    assert!(
                        same_optional(actual, wanted[0], 1e-12),
                        "{name}: {actual:?} != {wanted:?}"
                    );
                }
            }
        }
    }
    Ok(())
}
