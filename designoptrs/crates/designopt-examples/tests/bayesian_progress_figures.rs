//! Protect the conversion of retained one-variable Bayesian runs into progress frames: names,
//! chronology, objective work, acquisition choice, and input errors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::bayesian_progress::{
    BayesianProgressFigure, BayesianProgressOptions, ObjectiveCurve, bayesian_progress_1d,
};
use designopt_plotting::PlotOptions;
use designopt_point::bayesian::{
    AcquisitionFunction, BayesianIteration, BayesianOptimizationResult, GaussianProcessPrediction,
    SurrogateModel, UncertaintyKind,
};
use designopt_point::{EvaluationCounts, Objective, OptimizationStatus, RowBatchObjective};
use ndarray::{Array1, Array2, ArrayView2, array};
use serde_json::Value;

/// Read one reference vector of this crate.
fn vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Return a JSON list of numbers.
fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("numbers")
        .iter()
        .map(|v| v.as_f64().expect("number"))
        .collect()
}

/// Return a JSON list of `[x, y]` pairs.
fn pairs(value: &Value) -> Vec<[f64; 2]> {
    value
        .as_array()
        .expect("pairs")
        .iter()
        .map(|p| [p[0].as_f64().expect("x"), p[1].as_f64().expect("y")])
        .collect()
}

/// Assert that two lists agree within absolute `1e-12`.
fn assert_close(actual: &[f64], expected: &[f64], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= 1e-12, "{what}: {a} differs from {e}");
    }
}

/// Assert that two pair lists agree within absolute `1e-12`.
fn assert_pairs_close(actual: &[[f64; 2]], expected: &[[f64; 2]], what: &str) {
    let flat = |list: &[[f64; 2]]| list.iter().flatten().copied().collect::<Vec<f64>>();
    assert_close(&flat(actual), &flat(expected), what);
}

/// A model that predicts one constant mean and one constant standard deviation at every design
/// and records the uncertainty kind of each call (the DesignOptPy fixture `ControlledSurrogate`
/// has mean 0 and deviation 1).
struct ConstantSurrogate {
    mean: f64,
    standard_deviation: f64,
    kinds: RefCell<Vec<UncertaintyKind>>,
}

impl ConstantSurrogate {
    /// Return the model with the given mean and deviation as a shared model.
    fn shared(mean: f64, standard_deviation: f64) -> Rc<ConstantSurrogate> {
        Rc::new(Self {
            mean,
            standard_deviation,
            kinds: RefCell::new(Vec::new()),
        })
    }
}

impl SurrogateModel for ConstantSurrogate {
    /// Return the constant prediction for every row with the requested uncertainty kind.
    fn predict(
        &self,
        points: ArrayView2<'_, f64>,
        uncertainty_kind: UncertaintyKind,
    ) -> Result<GaussianProcessPrediction> {
        self.kinds.borrow_mut().push(uncertainty_kind);
        GaussianProcessPrediction::new(
            Array1::from_elem(points.nrows(), self.mean),
            Array1::from_elem(points.nrows(), self.standard_deviation),
            uncertainty_kind,
        )
    }
}

/// Return the result of the DesignOptPy fixture `bayesian_stage_result` with one record per
/// entry of `iterations`.
///
/// The run minimizes `(x - 0.25)^2` on `[-1, 1]`. The initial designs are `-0.5, 0, 0.5`. Record
/// `k` (zero-based) has the evaluation offset `3 + k`, evaluates one new design (`0.25`, `0.125`,
/// `0.375`, `-0.25` in turn), uses the exploration `0.2`, and has the previous best value `0.0625`
/// for `k = 0` and `0` after it. Every model of the result and of its records is `model`. This is
/// the one struct literal of the tests, so a later field of the result changes one place.
fn stage_result(iterations: &[usize], model: Rc<dyn SurrogateModel>) -> BayesianOptimizationResult {
    let designs = [-0.5, 0.0, 0.5, 0.25, 0.125, 0.375, -0.25];
    let count = 3 + iterations.len();
    let points = Array2::from_shape_fn((count, 1), |(row, _)| designs[row]);
    let objectives = points.column(0).mapv(|x| (x - 0.25) * (x - 0.25));
    let history = iterations
        .iter()
        .enumerate()
        .map(|(k, &iteration)| {
            let offset = 3 + k;
            let row = points.row(offset).insert_axis(ndarray::Axis(0)).to_owned();
            BayesianIteration {
                iteration,
                point: array![0.25],
                objective_value: 0.0,
                exploration: 0.2,
                trial_points: array![[-0.25], [0.75]],
                candidate_points: row.clone(),
                predicted_improvement: array![0.4],
                acquisition_optimizer_outputs: Vec::new(),
                evaluated_points: row,
                evaluated_objectives: array![objectives[offset]],
                surrogate: Some(model.clone()),
                previous_surrogate: Some(model.clone()),
                previous_best_value: if k == 0 { 0.0625 } else { 0.0 },
                evaluation_offset: offset,
                acquisition_uncertainty_kind: Some(UncertaintyKind::Latent),
                training_sample_count: Some(offset + 1),
            }
        })
        .collect();
    BayesianOptimizationResult {
        point: array![0.25],
        objective_value: Some(0.0),
        initial_point: array![0.0],
        initial_objective_value: Some(0.0625),
        status: OptimizationStatus::MaxIterations,
        solver_status: OptimizationStatus::MaxIterations,
        success: false,
        useful_completion: true,
        feasible: Some(true),
        constraint_violation: Some(0.0),
        message: "controlled trace".into(),
        n_iterations: iterations.iter().copied().max().unwrap_or(0),
        counts: EvaluationCounts::default(),
        elapsed_seconds: 0.0,
        history,
        initial_points: Some(
            points
                .slice_axis(ndarray::Axis(0), ndarray::Slice::from(0..3))
                .to_owned(),
        ),
        evaluated_points: points,
        evaluated_objectives: objectives,
        evaluated_constraints: Vec::new(),
        constraint_tolerances: None,
        selected_observation_index: Some(3),
        surrogate: Some(model.clone()),
        initial_surrogate: Some(model),
        objective_threshold: f64::NEG_INFINITY,
        constraint_tolerance: None,
        training_sample_count: Some(count),
        final_reevaluated: None,
        initial_rng_state: None,
    }
}

/// The design box of the fixture: one variable on `[-1, 1]`.
fn interval() -> DesignBox {
    DesignBox::new(array![-1.0], array![1.0]).expect("valid box")
}

/// Return the fixture objective `(x - 0.25)^2` as a row-batch objective that records the row
/// count of every call in `calls`.
fn counting_objective(
    calls: &RefCell<Vec<usize>>,
) -> RowBatchObjective<impl FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>> + '_> {
    RowBatchObjective::new(move |rows: ArrayView2<'_, f64>| {
        calls.borrow_mut().push(rows.nrows());
        Ok(rows.column(0).mapv(|x| (x - 0.25) * (x - 0.25)))
    })
}

/// Return the frame options of the tests: a five-point grid and the given objective curve.
fn five_points(objective_curve: ObjectiveCurve) -> BayesianProgressOptions {
    BayesianProgressOptions {
        number_evaluation_points: 5,
        objective_curve,
        ..BayesianProgressOptions::default()
    }
}

/// Return the file stems of the figures.
fn names(figures: &[BayesianProgressFigure]) -> Vec<&str> {
    figures.iter().map(|f| f.name.as_str()).collect()
}

/// Stub models give the frame names, titles, predictions, earlier and new designs, and
/// expected-improvement values of DesignOptPy, with one objective call for the whole grid.
///
/// Fixture: `G103-bayesian-frames.json` and the fixture chronology of `stage_result` (records at
/// iterations 1 and 2) on a five-point grid. Each case uses constant models with the mean and the
/// deviation of its first frame: `0` and `1`, `10` and `1e-3` (expected improvement zero), and
/// `-0.1305` and `1e-3` (a tiny positive value below the zero test). The initial model, the models
/// before the iterations, and the updated models are separate instances: the bands must ask the
/// initial and updated models for response uncertainty, and only the acquisition may ask the
/// previous model, with latent uncertainty. Values compare with absolute tolerance `1e-12`;
/// names, texts, flags, and call counts exactly.
///
/// Regression: frames that draw the acquisition of the updated model, misplaced earlier or new
/// designs, unpadded or renumbered names, or one objective evaluation per frame.
#[test]
fn stub_models_give_the_reference_frame_names_and_splits() -> Result<()> {
    let bounds = interval();
    for case in vector("G103-bayesian-frames.json")["cases"]
        .as_array()
        .expect("cases")
    {
        let frames = case["frames"].as_array().expect("frames");
        let mean = frames[0]["mean"][0].as_f64().expect("mean");
        let deviation = frames[0]["standard_deviation"][0]
            .as_f64()
            .expect("deviation");
        let (initial, previous, updated) = (
            ConstantSurrogate::shared(mean, deviation),
            ConstantSurrogate::shared(mean, deviation),
            ConstantSurrogate::shared(mean, deviation),
        );
        let mut result = stage_result(&[1, 2], updated.clone());
        result.initial_surrogate = Some(initial.clone());
        for record in &mut result.history {
            record.previous_surrogate = Some(previous.clone());
        }
        let calls = RefCell::new(Vec::new());
        let mut objective = counting_objective(&calls);
        let figures = bayesian_progress_1d(
            &result,
            &bounds,
            Some(&mut objective),
            &mut AcquisitionFunction::default(),
            &five_points(ObjectiveCurve::Evaluate),
            &PlotOptions::default(),
        )?;
        let what = case["name"].as_str().expect("name");
        assert_eq!(*calls.borrow(), [5], "{what}: one call with every grid row");
        assert_eq!(
            names(&figures),
            ["InitialData", "Iteration-1", "Iteration-2"]
        );
        for (figure, expected) in figures.iter().zip(frames) {
            let frame = &figure.frame;
            let what = format!("{what}, {}", figure.name);
            assert_eq!(frame.title, expected["title"].as_str().unwrap(), "{what}");
            assert_eq!(frame.mean_label, expected["mean_label"].as_str().unwrap());
            assert_eq!(
                frame.earlier_label,
                expected["earlier_label"].as_str().unwrap()
            );
            let design = numbers(&expected["design"]);
            assert_close(&frame.design, &design, &what);
            assert_close(&frame.mean, &numbers(&expected["mean"]), &what);
            assert_close(
                &frame.standard_deviation,
                &numbers(&expected["standard_deviation"]),
                &what,
            );
            let curve = frame.objective_curve.as_ref().expect("evaluated curve");
            assert_eq!(curve.label, "objective (true)");
            let objective: Vec<[f64; 2]> = design
                .iter()
                .zip(numbers(&expected["objective"]))
                .map(|(&x, y)| [x, y])
                .collect();
            assert_pairs_close(&curve.points, &objective, &what);
            assert_pairs_close(
                &frame.earlier_designs,
                &pairs(&expected["earlier_designs"]),
                &what,
            );
            assert_pairs_close(&frame.new_designs, &pairs(&expected["new_designs"]), &what);
            let acquisition = &frame.acquisition;
            match expected["acquisition_values"].as_array() {
                None => assert!(acquisition.values.is_none(), "{what}"),
                Some(_) => assert_close(
                    acquisition.values.as_deref().expect("values"),
                    &numbers(&expected["acquisition_values"]),
                    &what,
                ),
            }
            let zero_test = acquisition.zero_test.as_ref().expect("zero test");
            assert_close(
                &[zero_test.scale],
                &[expected["objective_scale"].as_f64().unwrap()],
                &what,
            );
            assert_eq!(
                acquisition.is_numerically_zero(),
                expected["numerically_zero"].as_bool().unwrap(),
                "{what}"
            );
            assert!(
                figure.plot.svg.contains(&format!(">{}<", frame.title)),
                "{what}"
            );
        }
        let kinds = |model: &ConstantSurrogate| model.kinds.borrow().clone();
        assert_eq!(kinds(&initial), [UncertaintyKind::Response]);
        assert_eq!(kinds(&updated), [UncertaintyKind::Response; 2]);
        assert_eq!(kinds(&previous), [UncertaintyKind::Latent; 2]);
    }
    Ok(())
}

/// Missing models and evidence, another dimension, and an objective that the curve source does
/// not match are input errors before any objective call; a record that the stride skips needs
/// no model.
///
/// Fixture: the fixture chronology of `stage_result` with records at iterations 1, 2, and 3 and
/// unit models, a five-point grid, and a counting objective. Each failing case changes one
/// input: no initial model, no updated or previous model of a drawn record, no initial points, a
/// two-variable box, two-column evaluated points, `Evaluate` without an objective, and an
/// objective with `Omit`. With `frame_stride = 2`, the frames draw records 1 and 3, so record 2
/// may lack its models.
///
/// Regression: a frame drawn without its model (or with another record's model), a silently
/// ignored objective, or objective work before the inputs are known to be complete.
#[test]
fn missing_models_are_input_errors() -> Result<()> {
    let model: Rc<dyn SurrogateModel> = ConstantSurrogate::shared(0.0, 1.0);
    let base = stage_result(&[1, 2, 3], model);
    let calls = RefCell::new(Vec::new());
    let mut objective = counting_objective(&calls);
    let plot = PlotOptions::default();
    let mut cases: Vec<(
        &str,
        BayesianOptimizationResult,
        DesignBox,
        ObjectiveCurve,
        bool,
    )> = Vec::new();
    let mut changed = |what, change: fn(&mut BayesianOptimizationResult)| {
        let mut result = base.clone();
        change(&mut result);
        cases.push((what, result, interval(), ObjectiveCurve::Evaluate, true));
    };
    changed("no initial model", |r| r.initial_surrogate = None);
    changed("no updated model", |r| r.history[2].surrogate = None);
    changed("no previous model", |r| {
        r.history[0].previous_surrogate = None
    });
    changed("no initial points", |r| r.initial_points = None);
    changed("two-column points", |r| {
        r.evaluated_points = Array2::zeros((6, 2));
    });
    let square = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    cases.push((
        "two variables",
        base.clone(),
        square,
        ObjectiveCurve::Evaluate,
        true,
    ));
    cases.push((
        "no objective",
        base.clone(),
        interval(),
        ObjectiveCurve::Evaluate,
        false,
    ));
    cases.push((
        "unused objective",
        base.clone(),
        interval(),
        ObjectiveCurve::Omit,
        true,
    ));
    for (what, result, bounds, curve, with_objective) in &cases {
        let passed: Option<&mut dyn Objective> = if *with_objective {
            Some(&mut objective)
        } else {
            None
        };
        let drawn = bayesian_progress_1d(
            result,
            bounds,
            passed,
            &mut AcquisitionFunction::default(),
            &five_points(curve.clone()),
            &plot,
        );
        assert!(
            matches!(drawn, Err(DesignOptError::InvalidInput(_))),
            "{what}: {:?}",
            drawn.map(|figures| figures.len())
        );
        assert!(calls.borrow().is_empty(), "{what}: no objective call");
    }
    let mut sparse = base.clone();
    sparse.history[1].surrogate = None;
    sparse.history[1].previous_surrogate = None;
    let figures = bayesian_progress_1d(
        &sparse,
        &interval(),
        Some(&mut objective),
        &mut AcquisitionFunction::default(),
        &BayesianProgressOptions {
            frame_stride: 2,
            ..five_points(ObjectiveCurve::Evaluate)
        },
        &plot,
    )?;
    assert_eq!(
        names(&figures),
        ["InitialData", "Iteration-1", "Iteration-3"]
    );
    Ok(())
}
