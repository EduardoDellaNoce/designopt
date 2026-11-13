//! Check analytic benchmark minima, nonzero reference values, and input/output validation.
//!
//! Inputs are sample-major finite design matrices. These anchors protect mathematical behavior
//! without prescribing implementation structure or a stochastic optimization trajectory.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::*;
use ndarray::{Array1, Array2, ArrayView2, array};

type ScalarBenchmark = fn(ArrayView2<'_, f64>) -> Result<Array1<f64>>;

/// Published coefficient defaults stay fixed while explicit coefficients change the benchmark landscape.
#[test]
fn ackley_and_branin_accept_finite_configurable_coefficients() {
    let ackley_value = ackley_with_parameters(
        array![[1.0, 1.0]].view(),
        &AckleyParameters {
            a: 10.0,
            ..Default::default()
        },
    )
    .unwrap()[0];
    assert!((ackley_value - 1.8126924692201816).abs() < 1e-13);
    let branin_value = branin_with_parameters(
        array![[0.0, 0.0]].view(),
        &BraninParameters {
            a: 2.0,
            ..Default::default()
        },
    )
    .unwrap()[0];
    assert!((branin_value - 91.60211264227026).abs() < 1e-12);
    assert!(
        ackley_with_parameters(
            array![[1.0]].view(),
            &AckleyParameters {
                c: f64::INFINITY,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        branin_with_parameters(
            array![[0.0, 0.0]].view(),
            &BraninParameters {
                r: f64::NAN,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        ackley_with_parameters(
            array![[1.0]].view(),
            &AckleyParameters {
                a: -1.0,
                ..Default::default()
            }
        )
        .is_ok()
    );
}

#[test]
/// Registry metadata retains study limits, output meanings, and regimes without changing formulas.
/// The checks protect all-good task labels and physical actuator units from becoming implicit.
fn registry_metadata_preserves_limits_roles_and_direct_evaluation() {
    for definition in BENCHMARK_REGISTRY.iter() {
        definition.validate().unwrap();
    }
    let sphere_study = get_benchmark("Sphere-2").unwrap();
    assert_eq!(
        sphere_study.design_space_lower_bound,
        ndarray::array![-10.0, -10.0]
    );
    assert_eq!(
        sphere_study.desired_output_lower_limit,
        ndarray::array![50.0]
    );
    assert_eq!(
        sphere_study.desired_output_upper_limit,
        ndarray::array![100.0]
    );
    assert_eq!(sphere_study.compensation_is_a_space, vec![true, false]);
    assert_eq!(
        sphere_study.regime,
        BenchmarkRegime::RequirementClassification
    );
    assert_eq!(sphere_study.output_names, vec!["Output 1"]);
    assert_eq!(sphere_study.output_units, vec!["dimensionless"]);
    let levy_study = get_benchmark("Levy-2").unwrap();
    assert_eq!(levy_study.regime, BenchmarkRegime::AllGoodShapeOnly);
    assert!(levy_study.desired_output_upper_limit[0].is_finite());
    assert_eq!(levy_study.regime.as_str(), "all-good-shape-only");
    assert_eq!(
        get_benchmark("Powell-4").unwrap().regime,
        BenchmarkRegime::AllGoodShapeOnly
    );
    assert_eq!(
        sphere_study
            .function
            .evaluate(ndarray::array![[20.0, 0.0]].view())
            .unwrap(),
        ndarray::array![[400.0]]
    );
    let mixed = get_benchmark("TridZakharov").unwrap();
    assert_eq!(
        mixed
            .function
            .evaluate(ndarray::array![[0.0, 0.0]].view())
            .unwrap(),
        ndarray::array![[2.0, 0.0]]
    );
    let actuator = get_benchmark("MicroActuator4D").unwrap();
    assert_eq!(
        actuator.compensation_is_a_space,
        vec![true, true, false, false]
    );
    assert_eq!(
        actuator.desired_output_lower_limit,
        ndarray::array![1.0, f64::NEG_INFINITY]
    );
    for key in ["MicroActuator3D", "MicroActuator4D"] {
        let actuator_study = get_benchmark(key).unwrap();
        assert_eq!(
            actuator_study.output_names,
            vec!["Pull-in displacement", "Pull-in voltage"]
        );
        assert_eq!(actuator_study.output_units, vec!["micrometer", "V"]);
    }
    assert!(get_benchmark("sphere-2").is_err());
    let mut local_copy = sphere_study.clone();
    local_copy.compensation_is_a_space.pop();
    assert!(local_copy.validate().is_err());
    assert_eq!(sphere_study.compensation_is_a_space.len(), 2);
    let mut local_copy = sphere_study.clone();
    local_copy.output_units.clear();
    assert!(local_copy.validate().is_err());
    assert_eq!(sphere_study.output_units, vec!["dimensionless"]);
    let x = ndarray::array![[1.0f64, 1.2]];
    let expected = -x
        .row(0)
        .iter()
        .enumerate()
        .map(|(i, &x)| x.sin() * (((i + 1) as f64 * x * x / std::f64::consts::PI).sin()).powf(1.5))
        .sum::<f64>();
    assert!((michalewicz_with_steepness(x.view(), 0.75).unwrap()[0] - expected).abs() < 1e-14);
    assert!(michalewicz_with_steepness(ndarray::array![[4.0]].view(), 0.75).is_err());
}

#[test]
/// Hartman output normalization and Shekel well depths retain the Python source conventions.
fn localized_well_benchmarks_preserve_reference_scales() {
    assert!(
        (hartman6(array![[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]].view()).unwrap()[0]
            - (-0.00508911288366444))
            .abs()
            < 2e-15
    );
    assert!(
        (hartman4(array![[0.0, 0.0, 0.0, 0.0]].view()).unwrap()[0] - 0.31329145594344693).abs()
            < 2e-14
    );
    let actual = shekel(
        array![
            [4.0, 4.0, 4.0, 4.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0]
        ]
        .view(),
    )
    .unwrap();
    for (&actual, expected) in
        actual
            .iter()
            .zip([-10.153195850979, -5.055195641291981, -0.27311533579304])
    {
        assert!((actual - expected).abs() < 2e-12);
    }
    assert!(perm0db(array![[1.0, 0.5, 1.0 / 3.0]].view(), 10.0).unwrap()[0].abs() < 1e-25);
    assert_eq!(permdb(array![[1.0, 2.0, 3.0]].view(), 0.5).unwrap()[0], 0.0);
    assert_eq!(
        power_sum(array![[1.0, 2.0, 2.0, 3.0]].view(), None).unwrap()[0],
        0.0
    );
    let known_langermann = langermann(array![[2.00299219, 1.00609698]].view()).unwrap()[0];
    assert!((known_langermann - 5.162126159945923).abs() < 1e-12);
    let langermann_minimum =
        langermann(array![[2.7934022368560685, 1.5972324915356961]].view()).unwrap()[0];
    assert!((langermann_minimum + 4.155809291847726).abs() < 1e-12);
}

#[test]
/// Physical benchmark units and positive-domain validation agree for explicit vacuum permittivity.
fn micro_actuator_units_and_positive_domain_are_explicit() {
    let implicit =
        electrostatic_parallel_plate_micro_actuator_model(array![[3.0, 1000.0, 1.0]].view())
            .unwrap();
    let explicit = electrostatic_parallel_plate_micro_actuator_model(
        array![[3.0, 1000.0, 1.0, 8.8541878128]].view(),
    )
    .unwrap();
    assert_eq!(implicit[(0, 0)], 1.0);
    assert!((implicit[(0, 1)] - explicit[(0, 1)]).abs() < 1e-12);
    let expected = (8.0f64 / 27.0 * 1.0 * (3e-6f64).powi(3) / (8.8541878128e-12 * 1000e-12)).sqrt();
    assert!((implicit[(0, 1)] - expected).abs() < 1e-10);
    assert!(
        electrostatic_parallel_plate_micro_actuator_model(array![[0.0, 1000.0, 1.0]].view())
            .is_err()
    );
    assert!(
        electrostatic_parallel_plate_micro_actuator_model(array![[3.0, 1000.0, -1.0]].view())
            .is_err()
    );
}

#[test]
/// Analytic zero minima remain zero across representative separable and coupled benchmarks.
fn benchmark_analytic_minima_match_reference_values() {
    let cases: Vec<(ScalarBenchmark, Array2<f64>, f64)> = vec![
        (sphere, array![[0.0, 0.0]], 0.0),
        (rosenbrock, array![[1.0, 1.0]], 0.0),
        (rastrigin, array![[0.0, 0.0]], 0.0),
        (ackley, array![[0.0, 0.0]], 0.0),
        (griewank, array![[0.0, 0.0]], 0.0),
        (levy, array![[1.0, 1.0]], 0.0),
        (sum_squares, array![[0.0, 0.0]], 0.0),
        (sum_of_different_powers, array![[0.0, 0.0]], 0.0),
        (rotated_hyper_ellipsoid, array![[0.0, 0.0]], 0.0),
        (zakharov, array![[0.0, 0.0]], 0.0),
        (trid, array![[2.0, 2.0]], -2.0),
        (powell, array![[0.0, 0.0, 0.0, 0.0]], 0.0),
        (beale, array![[3.0, 0.5]], 0.0),
        (booth, array![[1.0, 3.0]], 0.0),
        (matyas, array![[0.0, 0.0]], 0.0),
        (three_hump_camel, array![[0.0, 0.0]], 0.0),
        (goldstein_price, array![[0.0, -1.0]], 3.0),
        (
            easom,
            array![[std::f64::consts::PI, std::f64::consts::PI]],
            -1.0,
        ),
        (drop_wave, array![[0.0, 0.0]], -1.0),
        (schaffer_2, array![[0.0, 0.0]], 0.0),
        (bukin_6, array![[-10.0, 1.0]], 0.0),
        (bohachevsky_1, array![[0.0, 0.0]], 0.0),
        (bohachevsky_2, array![[0.0, 0.0]], 0.0),
        (bohachevsky_3, array![[0.0, 0.0]], 0.0),
        (levy_13, array![[1.0, 1.0]], 0.0),
        (colville, array![[1.0, 1.0, 1.0, 1.0]], 0.0),
    ];
    for (index, (function, point, expected)) in cases.into_iter().enumerate() {
        let actual = function(point.view()).unwrap()[0];
        assert!(
            (actual - expected).abs() < 1e-12,
            "benchmark case {index}: {actual} != {expected}"
        );
    }
}

#[test]
/// Distinct non-minimal rows detect changed coordinate weights and composite column order.
fn benchmark_rows_and_composites_preserve_values_and_order() {
    let points = array![[1.0, 2.0], [3.0, 4.0]];
    assert_eq!(sphere(points.view()).unwrap(), array![5.0, 25.0]);
    assert_eq!(sum_squares(points.view()).unwrap(), array![9.0, 41.0]);
    assert_eq!(
        rotated_hyper_ellipsoid(points.view()).unwrap(),
        array![6.0, 34.0]
    );
    assert_eq!(rosenbrock(points.view()).unwrap(), array![100.0, 2504.0]);
    let composite = trid_zakharov(points.view()).unwrap();
    assert_eq!(composite.column(0), trid(points.view()).unwrap().view());
    assert_eq!(composite.column(1), zakharov(points.view()).unwrap().view());
    assert!(
        (gramacy_lee_2012(array![[0.0]].view()).unwrap()[0] - (5.0 * std::f64::consts::PI + 1.0))
            .abs()
            < 1e-14
    );
}

#[test]
/// Benchmarks reject invalid domains and unrepresentable outputs while accepting empty row batches.
fn benchmark_validation_is_explicit() {
    assert!(sphere(array![[f64::NAN]].view()).is_err());
    assert!(rosenbrock(array![[1.0]].view()).is_err());
    assert!(beale(array![[1.0, 2.0, 3.0]].view()).is_err());
    assert!(powell(array![[1.0, 2.0]].view()).is_err());
    assert!(sphere(array![[f64::MAX]].view()).is_err());
    assert!(
        sphere(Array2::<f64>::zeros((0, 2)).view())
            .unwrap()
            .is_empty()
    );
    assert!(sphere(Array2::<f64>::zeros((1, 0)).view()).is_err());
    assert!(michalewicz(array![[1.0, 1.0]].view(), 0).is_err());
}

/// The log10-voltage actuator entry keeps the good designs of the volt entry.
///
/// It protects against a regression where the log entry changes the limit, the domain, or the
/// displacement column, so that the two entries no longer describe the same requirement problem.
#[test]
fn log10_voltage_actuator_keeps_the_good_designs() {
    use rand::{Rng, SeedableRng};
    let volt = get_benchmark("MicroActuator3D").unwrap();
    let log = get_benchmark("MicroActuator3D-Log10Voltage").unwrap();
    log.validate().unwrap();
    assert_eq!(log.design_space_lower_bound, volt.design_space_lower_bound);
    assert_eq!(log.design_space_upper_bound, volt.design_space_upper_bound);
    assert_eq!(log.compensation_is_a_space, volt.compensation_is_a_space);
    assert_eq!(log.output_units, vec!["micrometer", "log10(V)"]);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(2000);
    let lower = &volt.design_space_lower_bound;
    let upper = &volt.design_space_upper_bound;
    let designs = Array2::from_shape_fn((2000, 3), |(_, j)| {
        lower[j] + (upper[j] - lower[j]) * rng.random::<f64>()
    });
    let volt_outputs = volt.function.evaluate(designs.view()).unwrap();
    let log_outputs = log.function.evaluate(designs.view()).unwrap();
    assert_eq!(log_outputs.column(0), volt_outputs.column(0));
    let label = |definition: &BenchmarkDefinition, outputs: &Array2<f64>, row: usize| {
        (0..2).all(|column| {
            definition.desired_output_lower_limit[column] <= outputs[[row, column]]
                && outputs[[row, column]] <= definition.desired_output_upper_limit[column]
        })
    };
    let mut good = 0;
    for row in 0..designs.nrows() {
        assert_eq!(log_outputs[[row, 1]], volt_outputs[[row, 1]].log10());
        let volt_label = label(volt, &volt_outputs, row);
        assert_eq!(label(log, &log_outputs, row), volt_label);
        good += usize::from(volt_label);
    }
    assert!(
        good > 0 && good < designs.nrows(),
        "both classes must be present"
    );
}
