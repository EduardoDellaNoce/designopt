//! Protect the progress figures of top-down learning: the round selection, the missing-snapshot fallback, the
//! figure budget, the prediction batches, and the limit and snapshot signals of the figures.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_plotting::{
    DesignOptError, ProgressHistory, ProgressPlotOptions, ProgressRound, ProgressSnapshot, Result,
    top_down_iteration_progress_svg,
};
use ndarray::{Array1, Array2, ArrayView2, array};
use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::path::Path;

/// Prediction closure of a snapshot.
type Model<'a> = Box<dyn FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>> + 'a>;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Convert a JSON list of number lists into a matrix with `columns` columns; `[]` gives a `(0, columns)` matrix.
fn matrix(value: &Value, columns: usize) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value
        .as_array()
        .expect("list of rows")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row")
                .iter()
                .map(|item| item.as_f64().expect("number"))
                .collect()
        })
        .collect();
    Array2::from_shape_vec((rows.len(), columns), rows.concat()).expect("rectangular matrix")
}

/// Return a model that predicts the coordinate sum of each query row in every one of `measures` columns.
fn coordinate_sum<'a>(measures: usize) -> Model<'a> {
    Box::new(move |query: ArrayView2<'_, f64>| {
        Ok(Array2::from_shape_fn(
            (query.nrows(), measures),
            |(row, _)| query.row(row).sum(),
        ))
    })
}

/// Return the unit box of `dimension` design variables.
fn unit_box(dimension: usize) -> DesignBox {
    DesignBox::new(Array1::zeros(dimension), Array1::ones(dimension)).expect("valid box")
}

/// The figures of every case of the reference vector equal those of DesignOptPy `plot_top_down_iteration_progress`:
/// the sequence of measure index, iteration number, and model availability, the drawn design count of each figure
/// (training or observed designs plus selected designs), and the iterations without a snapshot (the iterations
/// that DesignOptPy names in its warning). The history has rounds with and without snapshots and designs; the
/// cases are the default selection, explicit iterations, and two measures with and without `measure_indices`.
/// Tolerance: exact.
///
/// Regression: a default selection that draws empty rounds or drops snapshot rounds, an explicit selection that
/// skips a round, observed designs that miss the initial designs or the designs of an earlier round, or figures in
/// another order.
#[test]
fn progress_selection_matches_the_reference_vector() -> Result<()> {
    let vector = reference_vector("G137-progress-selection.json");
    let space = DesignBox::new(
        Array1::from(numbers(&vector["design_space"]["lower"])),
        Array1::from(numbers(&vector["design_space"]["upper"])),
    )?;
    let initial = matrix(&vector["initial_designs"], 2);
    for case in vector["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let measure_count = case["measure_count"].as_u64().expect("count") as usize;
        let lower: Vec<f64> = numbers(&case["lower_limits"]);
        let upper: Vec<f64> = numbers(&case["upper_limits"]);
        let records = case["rounds"].as_array().expect("rounds");
        let selected: Vec<Array2<f64>> = records
            .iter()
            .map(|round| matrix(&round["selected_designs"], 2))
            .collect();
        let snapshots: Vec<Option<(Array2<f64>, Array2<f64>)>> = records
            .iter()
            .map(|round| {
                round["snapshot_training_designs"].as_array().map(|_| {
                    (
                        matrix(&round["snapshot_training_designs"], 2),
                        matrix(&round["snapshot_training_measures"], measure_count),
                    )
                })
            })
            .collect();
        let mut models: Vec<Model<'_>> = (0..records.len())
            .map(|_| coordinate_sum(measure_count))
            .collect();
        let rounds = records
            .iter()
            .zip(&selected)
            .zip(&snapshots)
            .zip(models.iter_mut())
            .map(|(((round, designs), snapshot), model)| ProgressRound {
                iteration: round["iteration"].as_u64().expect("iteration") as usize,
                selected_designs: designs.view(),
                snapshot: snapshot
                    .as_ref()
                    .map(|(training, measures)| ProgressSnapshot {
                        training_designs: training.view(),
                        training_measures: Some(measures.view()),
                        predict: model.as_mut(),
                    }),
            })
            .collect();
        let mut history = ProgressHistory {
            design_space: &space,
            lower_limits: &lower,
            upper_limits: &upper,
            initial_designs: Some(initial.view()),
            rounds,
        };
        let indices = |key: &str| {
            case[key].as_array().map(|items| {
                items
                    .iter()
                    .map(|item| item.as_u64().expect("index") as usize)
                    .collect()
            })
        };
        let options = ProgressPlotOptions {
            measure_indices: indices("measure_indices"),
            iterations: indices("iterations"),
            interpolation_points: 9,
            ..Default::default()
        };
        let figures = top_down_iteration_progress_svg(&mut history, &options)?;
        let expected = case["figures"].as_array().expect("figures");
        assert_eq!(figures.len(), expected.len(), "{name}: figure count");
        for (figure, wanted) in figures.iter().zip(expected) {
            let observed = (
                figure.measure_index,
                figure.iteration,
                figure.model_available,
                figure.plot.plotted,
            );
            let target = (
                wanted["measure_index"].as_u64().expect("index") as usize,
                wanted["iteration"].as_u64().expect("iteration") as usize,
                wanted["model_available"].as_bool().expect("flag"),
                wanted["drawn_designs"].as_u64().expect("count") as usize,
            );
            assert_eq!(observed, target, "{name}");
        }
        let mut missing: Vec<usize> = figures
            .iter()
            .filter(|figure| !figure.model_available)
            .map(|figure| figure.iteration)
            .collect();
        missing.sort_unstable();
        missing.dedup();
        let warned: Vec<usize> = case["warned_iterations"]
            .as_array()
            .expect("warned")
            .iter()
            .map(|item| item.as_u64().expect("iteration") as usize)
            .collect();
        assert_eq!(missing, warned, "{name}: iterations without a snapshot");
    }
    Ok(())
}

/// Read a JSON list of numbers.
fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|item| item.as_f64().expect("number"))
        .collect()
}

/// A selection of more figures than `maximum_figures` returns `InvalidInput` with the shared text before any
/// prediction. Fixture: two rounds whose snapshots share one counting model, one measure, `maximum_figures = 1`.
///
/// Regression: a budget checked after the first prediction or after figures were drawn.
#[test]
fn progress_budget_is_checked_before_any_prediction() {
    let space = unit_box(2);
    let designs = array![[0.0, 0.0], [1.0, 1.0]];
    let selected = array![[0.5, 0.5]];
    let calls = Cell::new(0);
    let mut first = |query: ArrayView2<'_, f64>| {
        calls.set(calls.get() + 1);
        Ok(Array2::zeros((query.nrows(), 1)))
    };
    let mut second = |query: ArrayView2<'_, f64>| {
        calls.set(calls.get() + 1);
        Ok(Array2::zeros((query.nrows(), 1)))
    };
    let mut history = ProgressHistory {
        design_space: &space,
        lower_limits: &[0.5],
        upper_limits: &[1.5],
        initial_designs: None,
        rounds: vec![
            ProgressRound {
                iteration: 1,
                selected_designs: selected.view(),
                snapshot: Some(ProgressSnapshot {
                    training_designs: designs.view(),
                    training_measures: None,
                    predict: &mut first,
                }),
            },
            ProgressRound {
                iteration: 2,
                selected_designs: selected.view(),
                snapshot: Some(ProgressSnapshot {
                    training_designs: designs.view(),
                    training_measures: None,
                    predict: &mut second,
                }),
            },
        ],
    };
    let options = ProgressPlotOptions {
        maximum_figures: 1,
        ..Default::default()
    };
    let result = top_down_iteration_progress_svg(&mut history, &options);
    assert!(
        matches!(&result, Err(DesignOptError::InvalidInput(message)) if message == "the selection requests 2 figures, more than maximum_figures (1); select fewer iterations or measure_indices, or raise maximum_figures"),
        "{result:?}"
    );
    assert_eq!(calls.get(), 0);
}

/// The model receives consecutive grid rows in calls of at most `prediction_batch_size` rows: a two-variable map
/// with five nodes per axis and batches of ten rows makes calls of 10, 10, and 5 rows. The call sizes also equal
/// the cases of the shared batch reference vector whose row count is the node count of a progress grid (`n²` for
/// a map, `n³` for the volume view); the other cases have no grid of that size.
/// Tolerance: exact call sizes.
///
/// Regression: a grid predicted in one unbounded call, or batches out of row order or of the wrong size.
#[test]
fn progress_predictions_use_bounded_batches() -> Result<()> {
    let record = |dimension: usize, points: usize, batch: Option<usize>| -> Result<Vec<usize>> {
        let space = unit_box(dimension);
        let designs = Array2::from_shape_fn((2, dimension), |(row, _)| row as f64);
        let selected = Array2::zeros((0, dimension));
        let sizes = RefCell::new(Vec::new());
        let mut predict = |query: ArrayView2<'_, f64>| {
            sizes.borrow_mut().push(query.nrows());
            Ok(query
                .sum_axis(ndarray::Axis(1))
                .insert_axis(ndarray::Axis(1)))
        };
        let mut history = ProgressHistory {
            design_space: &space,
            lower_limits: &[0.5],
            upper_limits: &[1.5],
            initial_designs: None,
            rounds: vec![ProgressRound {
                iteration: 1,
                selected_designs: selected.view(),
                snapshot: Some(ProgressSnapshot {
                    training_designs: designs.view(),
                    training_measures: None,
                    predict: &mut predict,
                }),
            }],
        };
        let options = ProgressPlotOptions {
            interpolation_points: points,
            isosurface_points: points,
            prediction_batch_size: batch,
            ..Default::default()
        };
        top_down_iteration_progress_svg(&mut history, &options)?;
        drop(history);
        Ok(sizes.into_inner())
    };
    assert_eq!(record(2, 5, Some(10))?, [10, 10, 5]);
    let vector = reference_vector("G151-prediction-batches.json");
    let mut checked = 0;
    for case in vector["cases"].as_array().expect("cases") {
        let rows = case["rows"].as_u64().expect("rows") as usize;
        let batch = case["batch_size"].as_u64().map(|size| size as usize);
        let expected: Vec<usize> = case["call_sizes"]
            .as_array()
            .expect("sizes")
            .iter()
            .map(|size| size.as_u64().expect("size") as usize)
            .collect();
        let root = |power: u32| {
            (2..=rows)
                .find(|n| n.pow(power) >= rows)
                .filter(|n| n.pow(power) == rows)
        };
        let sizes = if let Some(n) = root(2) {
            record(2, n, batch)?
        } else if let Some(n) = root(3) {
            record(3, n, batch)?
        } else {
            continue;
        };
        assert_eq!(sizes, expected, "{rows} rows, batch {batch:?}");
        checked += 1;
    }
    assert_eq!(checked, 4);
    Ok(())
}

/// The figure of a round with a snapshot names both limits in its legend, also with one finite limit pair on the
/// unit box, and states that it shows the model before the update. The figure of a round without a snapshot states
/// that the snapshot is unavailable and greys the box with its own key. Fixture: the affine model `x1 + x2`, limits
/// 0.5 and 1.5.
///
/// Regression: a missing limit key, a missing title signal, or an observation-only figure that looks predicted.
#[test]
fn progress_figures_name_limits_and_missing_snapshots() -> Result<()> {
    let space = unit_box(2);
    let training = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.9]];
    let measures = array![[0.0], [2.0], [1.1]];
    let selected = array![[0.25, 0.5]];
    let later = array![[0.75, 0.5]];
    let mut model = coordinate_sum(1);
    let mut history = ProgressHistory {
        design_space: &space,
        lower_limits: &[0.5],
        upper_limits: &[1.5],
        initial_designs: Some(training.view()),
        rounds: vec![
            ProgressRound {
                iteration: 1,
                selected_designs: selected.view(),
                snapshot: Some(ProgressSnapshot {
                    training_designs: training.view(),
                    training_measures: Some(measures.view()),
                    predict: model.as_mut(),
                }),
            },
            ProgressRound {
                iteration: 2,
                selected_designs: later.view(),
                snapshot: None,
            },
        ],
    };
    let figures = top_down_iteration_progress_svg(&mut history, &ProgressPlotOptions::default())?;
    assert_eq!(figures.len(), 2);
    let predicted = &figures[0].plot.svg;
    for text in [
        "predicted f1 = 0.5 (lower)",
        "predicted f1 = 1.5 (upper)",
        "model before the update",
        "predicted f1 violation (bad)",
        "observed f1 violation (bad)",
        "3 training designs, 2 with an observed violation",
    ] {
        assert!(predicted.contains(text), "missing {text}");
    }
    let observed = &figures[1].plot.svg;
    assert!(!figures[1].model_available);
    for text in [
        "model snapshot unavailable",
        "not predicted (no model snapshot)",
        "4 observed designs from the initial data and earlier rounds",
    ] {
        assert!(observed.contains(text), "missing {text}");
    }
    assert!(!observed.contains("(lower)"));
    assert_eq!(figures[1].plot.plotted, 5);
    Ok(())
}

/// Three design variables: the volume view draws the limit isosurfaces with their legend and counts the designs;
/// a slice figure counts the designs of its slabs; an observation-only volume view states that no boundary is
/// predicted. Fixture: the unit cube, the model `x1 + x2 + x3`, limits 0.5 and 1.5, and one design below the box
/// in the third variable, which no slab holds.
///
/// Regression: a volume or slice route that fails, draws no surface, or counts designs that no panel shows.
#[test]
fn three_variable_progress_draws_volumes_and_slices() -> Result<()> {
    let space = unit_box(3);
    let training = array![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, -0.5]];
    let selected = array![[0.25, 0.5, 0.75]];
    let draw = |slices: Option<usize>, snapshot: bool| -> Result<(usize, String)> {
        let mut model = coordinate_sum(1);
        let mut history = ProgressHistory {
            design_space: &space,
            lower_limits: &[0.5],
            upper_limits: &[1.5],
            initial_designs: Some(training.view()),
            rounds: vec![ProgressRound {
                iteration: 1,
                selected_designs: selected.view(),
                snapshot: snapshot.then(|| ProgressSnapshot {
                    training_designs: training.view(),
                    training_measures: None,
                    predict: model.as_mut(),
                }),
            }],
        };
        let options = ProgressPlotOptions {
            slices,
            isosurface_points: 6,
            interpolation_points: 6,
            plot_domain: designopt_plotting::PlotDomain::DesignSpace,
            ..Default::default()
        };
        let figures = top_down_iteration_progress_svg(&mut history, &options)?;
        assert_eq!(figures.len(), 1);
        Ok((figures[0].plot.plotted, figures[0].plot.svg.clone()))
    };
    let (plotted, svg) = draw(None, true)?;
    assert_eq!(plotted, 4);
    assert!(
        svg.contains("violated where f1 &lt; 0.5") && svg.contains("violated where f1 &gt; 1.5")
    );
    assert!(svg.contains("designs shown: 4; omitted as nonfinite: 0"));
    let (plotted, svg) = draw(Some(2), true)?;
    assert_eq!(plotted, 3);
    assert!(svg.contains("designs shown: 3; omitted as nonfinite: 0"));
    let (_, svg) = draw(None, false)?;
    assert!(svg.contains("no model snapshot: no predicted boundary"));
    Ok(())
}
