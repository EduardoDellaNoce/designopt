//! Check the deterministic tool-demo computations against the DesignOptPy reference vectors.
//!
//! Each test recomputes the outputs of one lesson from the inputs of its vector file with the library calls of
//! the lesson binary: the Runge-Kutta oscillator, the noise-free signal filters, the five truss cases, and the
//! score grid. Random lessons have no vector.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::{
    BadScorePolicy, DeficitConversionPolicy, DeficitScoringPolicy, FilterKind, FilterOptions,
    FilterState, FilterTimeConstantPolicy, GoodScorePolicy, IntegrationOptions, RungeKuttaMethod,
    SignalSpacing, filter_first_order, measure_to_deficit, score_deficits_with_policy,
    signal_derivative, spencer_smoothing,
};
use designopt_truss::{
    TrussModel, analyze_truss, prescribed_displacements_from_mask, truss_strain, truss_stress,
};
use ndarray::{Array1, Array2, ArrayView1, Axis, Slice, array, concatenate};
use serde_json::Value;

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return a JSON array of numbers as an `f64` vector.
fn floats(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_f64().unwrap())
        .collect()
}

/// Return a JSON array of equally long rows of `T` values as a matrix, reading each entry with `read`.
fn matrix<T: Clone>(value: &Value, read: impl Fn(&Value) -> T) -> Array2<T> {
    let rows = value.as_array().unwrap();
    let columns = rows[0].as_array().unwrap().len();
    let entries: Vec<T> = rows
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(&read))
        .collect();
    Array2::from_shape_vec((rows.len(), columns), entries).unwrap()
}

/// Return a JSON matrix of numbers as an `f64` matrix.
fn float_matrix(value: &Value) -> Array2<f64> {
    matrix(value, |entry| entry.as_f64().unwrap())
}

/// Assert that every entry of `actual` lies within `tolerance` of `expected`, with equal shapes.
fn assert_close<'a>(
    actual: impl IntoIterator<Item = &'a f64>,
    expected: impl IntoIterator<Item = &'a f64>,
    tolerance: f64,
    what: &str,
) {
    let actual: Vec<f64> = actual.into_iter().copied().collect();
    let expected: Vec<f64> = expected.into_iter().copied().collect();
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (value, wanted)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (value - wanted).abs() <= tolerance,
            "{what}[{index}]: {value} differs from {wanted} by more than {tolerance}"
        );
    }
}

/// Return the lesson grid `k * time_step` for `k = 0, ..., floor(end_time / time_step + 1e-9)`.
fn time_grid(time_step: f64, end_time: f64) -> Array1<f64> {
    let last = (end_time / time_step + 1e-9).floor() as usize;
    (0..=last).map(|k| k as f64 * time_step).collect()
}

/// The fourth-order and Forward Euler trajectories of the oscillator and its analytic states equal the
/// DesignOptPy values.
///
/// Fixture: `G177-runge-kutta-oscillator.json`, `time_step` 0.05, `end_time` 1, unit mass and stiffness, initial
/// state `[1, 0]`, 21 times. The derivative is `[v, -(omega * omega) * x]` with `omega = sqrt(k) / sqrt(m)`, as in
/// the lesson. Tolerance: absolute `1e-12` per time and state; the times compare within the same tolerance.
///
/// Regression: a port difference in the integrator composition, such as a wrong derivative sign, a method
/// mix-up, a shifted time grid, or an analytic solution with another phase.
#[test]
fn oscillator_trajectories_match_the_reference_vector() {
    let vectors = reference_vector("G177-runge-kutta-oscillator.json");
    let case = &vectors["cases"][0];
    let inputs = &case["inputs"];
    let expected = &case["expected"];
    let times = time_grid(
        inputs["time_step"].as_f64().unwrap(),
        inputs["end_time"].as_f64().unwrap(),
    );
    assert_close(&times, &floats(&expected["times"]), 1e-12, "times");
    let omega = inputs["spring_stiffness"].as_f64().unwrap().sqrt()
        / inputs["mass"].as_f64().unwrap().sqrt();
    let initial_state = floats(&inputs["initial_state"]);
    let mut derivative = |state: ArrayView1<'_, f64>, _input: ArrayView1<'_, f64>, _time: f64| {
        Ok(array![state[1], -(omega * omega) * state[0]])
    };
    for name in inputs["methods"].as_array().unwrap() {
        let name = name.as_str().unwrap();
        let method = match name {
            "4thOrder" => RungeKuttaMethod::FourthOrder,
            "ForwardEuler" => RungeKuttaMethod::ForwardEuler,
            other => panic!("the fixture names the unexpected method {other}"),
        };
        let states = designopt_core::integrate_ode_runge_kutta(
            &mut derivative,
            times.view(),
            initial_state.view(),
            None,
            &IntegrationOptions {
                method,
                ..Default::default()
            },
        )
        .unwrap()
        .states;
        let wanted = float_matrix(&expected["states"][name]);
        assert_eq!(states.dim(), wanted.dim(), "{name}: states shape");
        assert_close(&states, &wanted, 1e-12, name);
    }
    let exact = Array2::from_shape_fn((times.len(), 2), |(row, column)| {
        let phase = omega * times[row];
        if column == 0 {
            phase.cos()
        } else {
            -omega * phase.sin()
        }
    });
    assert_close(
        &exact,
        &float_matrix(&expected["exact_states"]),
        1e-12,
        "exact_states",
    );
}

/// Assert that a filter state has the four DesignOptPy fields of `expected` within `tolerance`.
/// The Rust field `kind` has no DesignOptPy counterpart and is not compared.
fn assert_state(state: &FilterState, expected: &Value, tolerance: f64, what: &str) {
    for (value, key) in [
        (state.value, "value"),
        (state.signal_value, "signal_value"),
        (state.time, "time"),
        (state.time_constant, "time_constant"),
    ] {
        let wanted = expected[key].as_f64().unwrap();
        assert!(
            (value - wanted).abs() <= tolerance,
            "{what}.{key}: {value} differs from {wanted}"
        );
    }
}

/// Spencer smoothing, both first-order filters, the seven-point derivative, the chunked continuation, and the
/// clamp policy give the DesignOptPy values on the noise-free signal.
///
/// Fixture: `G178-signal-filtering-noise-free.json`, `sin(t)` on 26 times with `time_step` 0.25,
/// `filter_time_constant` 0.5, and the clamp request 0.025; no noise is drawn. Tolerance: absolute `1e-10` per
/// value and per filter-state field.
///
/// Regression: a port difference in the filter composition, such as a continuation that restarts the
/// recurrence, a chunk that requests another time constant, or a clamp that does not reach the largest interval.
#[test]
fn noise_free_signal_filtering_matches_the_reference_vector() {
    let vectors = reference_vector("G178-signal-filtering-noise-free.json");
    let case = &vectors["cases"][0];
    let inputs = &case["inputs"];
    let expected = &case["expected"];
    let tolerance = 1e-10;
    let times = time_grid(
        inputs["time_step"].as_f64().unwrap(),
        inputs["end_time"].as_f64().unwrap(),
    );
    assert_eq!(inputs["noise_standard_deviation"].as_f64(), Some(0.0));
    let signal = times.mapv(f64::sin);
    let time_constant = inputs["filter_time_constant"].as_f64().unwrap();
    assert_close(&times, &floats(&expected["times"]), tolerance, "times");
    assert_close(&signal, &floats(&expected["signal"]), tolerance, "signal");
    let smoothed = spencer_smoothing(signal.view()).unwrap();
    assert_close(
        &smoothed,
        &floats(&expected["smoothed_signal"]),
        tolerance,
        "smoothed_signal",
    );
    let low_pass =
        |values: ArrayView1<'_, f64>, at: ArrayView1<'_, f64>, options: FilterOptions| {
            filter_first_order(values, at, FilterKind::LowPass, &options).unwrap()
        };
    let filtered = low_pass(
        signal.view(),
        times.view(),
        FilterOptions {
            time_constant,
            ..Default::default()
        },
    );
    assert_close(
        &filtered.values,
        &floats(&expected["filtered_signal"]),
        tolerance,
        "filtered_signal",
    );
    assert_state(
        &filtered.state,
        &expected["filter_state"],
        tolerance,
        "filter_state",
    );
    let raw = signal_derivative(
        signal.view(),
        &SignalSpacing::Coordinates(times.clone()),
        1,
        7,
    )
    .unwrap()
    .values;
    assert_close(
        &raw,
        &floats(&expected["raw_derivative"]),
        tolerance,
        "raw_derivative",
    );
    let derivative = filter_first_order(
        signal.view(),
        times.view(),
        FilterKind::Derivative,
        &FilterOptions {
            time_constant,
            ..Default::default()
        },
    )
    .unwrap();
    assert_close(
        &derivative.values,
        &floats(&expected["filtered_derivative"]),
        tolerance,
        "filtered_derivative",
    );
    assert_state(
        &derivative.state,
        &expected["derivative_state"],
        tolerance,
        "derivative_state",
    );
    let split = times.len() / 2;
    let head = |values: &Array1<f64>| values.slice_axis(Axis(0), Slice::from(..split)).to_owned();
    let tail = |values: &Array1<f64>| values.slice_axis(Axis(0), Slice::from(split..)).to_owned();
    let first = low_pass(
        head(&signal).view(),
        head(&times).view(),
        FilterOptions {
            time_constant: filtered.state.time_constant,
            ..Default::default()
        },
    );
    let second = low_pass(
        tail(&signal).view(),
        tail(&times).view(),
        FilterOptions {
            time_constant: filtered.state.time_constant,
            continuation_state: Some(first.state),
            ..Default::default()
        },
    );
    let chunked = concatenate(Axis(0), &[first.values.view(), second.values.view()]).unwrap();
    assert_close(
        &chunked,
        &floats(&expected["chunked_filtered_signal"]),
        tolerance,
        "chunked_filtered_signal",
    );
    let clamped = low_pass(
        signal.view(),
        times.view(),
        FilterOptions {
            time_constant: inputs["clamp_request"].as_f64().unwrap(),
            time_constant_policy: FilterTimeConstantPolicy::Clamp,
            ..Default::default()
        },
    );
    let wanted = expected["clamped_time_constant"].as_f64().unwrap();
    assert!(
        (clamped.state.time_constant - wanted).abs() <= tolerance,
        "clamped_time_constant: {} differs from {wanted}",
        clamped.state.time_constant
    );
}

/// The displacements, reactions, axial forces, geometric strains, and stresses of the five trusses equal the
/// DesignOptPy values.
///
/// Fixture: `G184-truss-cases.json`, the five shared cases (two planar, three spatial) in mm, N, and MPa, with
/// the area 100 mm^2, Young's modulus 210000 MPa, and the Boolean support masks. Tolerance per array:
/// `|rust - python| <= 1e-9 * max(|python array|)`; an array of zeros compares with an absolute floor of
/// `1e-300`, so it must be zero up to underflow.
///
/// Regression: a port difference in the truss composition, such as a wrong support mask conversion, a unit
/// error in a case definition, or a geometric strain from linearized instead of exact lengths.
#[test]
fn truss_case_responses_match_the_reference_vector() {
    let vectors = reference_vector("G184-truss-cases.json");
    let cases = vectors["cases"].as_array().unwrap();
    let names: Vec<&str> = cases
        .iter()
        .map(|case| case["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "two-bar-planar",
            "six-bar-planar",
            "three-bar-spatial",
            "twelve-bar-spatial",
            "six-bar-spatial"
        ]
    );
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let inputs = &case["inputs"];
        let expected = &case["expected"];
        let positions = float_matrix(&inputs["node_positions"]);
        let fixed = matrix(&inputs["fixed"], |entry| entry.as_bool().unwrap());
        let connectivity = matrix(&inputs["connectivity"], |entry| {
            usize::try_from(entry.as_u64().unwrap()).unwrap()
        });
        let area = inputs["area"].as_f64().unwrap();
        let model = TrussModel::new(
            positions.clone(),
            connectivity.clone(),
            area,
            inputs["youngs_modulus"].as_f64().unwrap(),
            float_matrix(&inputs["node_forces"]),
            prescribed_displacements_from_mask(fixed.view()),
        )
        .unwrap();
        let result = analyze_truss(&model, None).unwrap();
        let strain = truss_strain(
            positions.view(),
            result.displacements.view(),
            connectivity.view(),
        )
        .unwrap();
        let stress = truss_stress(result.axial_force.view(), area).unwrap();
        let arrays: [(&str, Vec<f64>); 5] = [
            (
                "displacements",
                result.displacements.iter().copied().collect(),
            ),
            ("reactions", result.reactions.iter().copied().collect()),
            ("axial_force", result.axial_force.to_vec()),
            ("geometric_strain", strain.to_vec()),
            ("stress", stress.to_vec()),
        ];
        for (key, actual) in arrays {
            let wanted: Vec<f64> = match expected[key].as_array().unwrap()[0] {
                Value::Array(_) => float_matrix(&expected[key]).iter().copied().collect(),
                _ => floats(&expected[key]).to_vec(),
            };
            let scale = wanted
                .iter()
                .fold(0.0_f64, |largest, value| largest.max(value.abs()));
            assert_close(
                &actual,
                &wanted,
                (1e-9 * scale).max(1e-300),
                &format!("{name}.{key}"),
            );
        }
    }
}

/// The measures, deficits, labels, and scores of the grid equal the DesignOptPy values under both policies.
///
/// Fixture: `G195-score-grid.json`, a 7-by-7 grid of `linspace(1, 4, 7)` with the limits `[2, 3]`, once with
/// `geometric-mean` and `euclidean-norm` and once with `worst-case` for both. The row order is
/// `[c[r / 7], c[r % 7]]`. Tolerance: labels exact; measures, deficits, and scores absolute `1e-12`.
///
/// Regression: a port difference in the scoring composition, such as a transposed grid, a scoring policy that
/// changes labels, or another automatic normalization factor.
#[test]
fn score_grid_labels_and_scores_match_the_reference_vector() {
    let vectors = reference_vector("G195-score-grid.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let inputs = &case["inputs"];
        let expected = &case["expected"];
        let n = usize::try_from(inputs["grid_size"].as_u64().unwrap()).unwrap();
        let step = 3.0 / (n - 1) as f64;
        let mut coordinates: Vec<f64> = (0..n).map(|k| k as f64 * step + 1.0).collect();
        coordinates[n - 1] = 4.0;
        let measures = Array2::from_shape_fn((n * n, 2), |(row, column)| {
            if column == 0 {
                coordinates[row / n]
            } else {
                coordinates[row % n]
            }
        });
        assert_close(
            &measures,
            &float_matrix(&expected["measures"]),
            1e-12,
            &format!("{name}.measures"),
        );
        let (deficits, _) = measure_to_deficit(
            measures.view(),
            &DeficitConversionPolicy {
                lower_limit: Some(floats(&inputs["lower_limit"])),
                upper_limit: Some(floats(&inputs["upper_limit"])),
                ..Default::default()
            },
        )
        .unwrap();
        assert_close(
            &deficits,
            &float_matrix(&expected["deficits"]),
            1e-12,
            &format!("{name}.deficits"),
        );
        let policy = DeficitScoringPolicy {
            good: GoodScorePolicy::from_name(inputs["score_good"].as_str().unwrap()).unwrap(),
            bad: BadScorePolicy::from_name(inputs["score_bad"].as_str().unwrap()).unwrap(),
        };
        let (labels, scores) = score_deficits_with_policy(deficits.view(), None, &policy).unwrap();
        let wanted_labels: Vec<bool> = expected["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|label| label.as_bool().unwrap())
            .collect();
        assert_eq!(labels.to_vec(), wanted_labels, "{name}: labels");
        assert_close(
            &scores,
            &floats(&expected["scores"]),
            1e-12,
            &format!("{name}.scores"),
        );
    }
}
