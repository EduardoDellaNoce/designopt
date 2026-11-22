//! Behavior of objective landscapes: the evaluation cap and batches, the grid nodes, the value
//! rules, the quantile levels, the masking of unavailable values, and the reuse of a prepared grid.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    DesignOptError, FieldLimits, LandscapeGrid, LandscapeOptions, PlotOptions, PointHistoryData,
    PointResultData, PointResultPlotOptions, PopulationFrame, PopulationProgressData,
    PopulationProgressOptions, ResultPanel, check_landscape_budget, design_limits,
    objective_landscape, point_optimization_results_svg, population_progress_svg,
};
use ndarray::{Array1, Array2, ArrayView2, array};
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of the crate.
fn vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode one number, including the nonfinite tags of the plan files.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("not a number: {other:?}"),
    }
}

/// Decode a list of numbers.
fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

/// Decode an optional count: `{"state": "unavailable"}` is `None`.
fn optional_count(value: &Value) -> Option<usize> {
    value.as_u64().map(|v| v as usize)
}

/// Decode a list of rows into a matrix.
fn matrix(value: &Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value.as_array().unwrap().iter().map(numbers).collect();
    Array2::from_shape_fn((rows.len(), rows[0].len()), |(j, i)| rows[j][i])
}

/// Return the number of descendant elements `<g class="{class}">` of an SVG document.
fn class_groups(svg: &str, class: &str) -> usize {
    svg.matches(&format!("<g class=\"{class}\"")).count()
}

/// Return the number of SVG elements that open in the groups of one class (direct and nested).
fn class_marks(svg: &str, class: &str) -> usize {
    let open = format!("<g class=\"{class}\">");
    let mut count = 0;
    for (start, _) in svg.match_indices(&open) {
        let body = &svg[start + open.len()..];
        let end = body.find("</g>").unwrap();
        count += body[..end].matches('<').count();
    }
    count
}

/// Evaluate `x0 + x1` on rows of designs.
fn plane(designs: ArrayView2<'_, f64>) -> designopt_plotting::Result<Array1<f64>> {
    Ok(designs
        .rows()
        .into_iter()
        .map(|row| row[0] + row[1])
        .collect())
}

/// A view whose grid needs more points than the cap fails before the first call: resolution 11 and
/// cap 100 need 121 points, and the counting closure sees no call. The same holds for one grid of
/// a three-pair view checked with `check_landscape_budget(3, ..)` at resolution 6 (108 points).
///
/// Fixture: a two-variable fixed design `(0, 0)` in `[-1, 1]^2`.
/// Regression: grid work that starts before its size is checked.
#[test]
fn landscape_budget_is_checked_before_the_first_call() {
    let options = LandscapeOptions {
        resolution: 11,
        max_evaluations: Some(100),
        ..LandscapeOptions::default()
    };
    let (design, lower, upper) = (array![0.0, 0.0], array![-1.0, -1.0], array![1.0, 1.0]);
    let mut calls = 0usize;
    let result = objective_landscape(
        design.view(),
        0,
        1,
        (-1.0, 1.0),
        (-1.0, 1.0),
        lower.view(),
        upper.view(),
        &options,
        |designs| {
            calls += 1;
            plane(designs)
        },
    );
    let Err(DesignOptError::InvalidInput(message)) = result else {
        panic!("the cap must reject the grid");
    };
    assert_eq!(calls, 0);
    assert_eq!(
        message,
        "objective landscape needs 121 grid points, more than max_evaluations (100); lower resolution or raise the limit"
    );
    let pairs = LandscapeOptions {
        resolution: 6,
        ..options
    };
    let Err(DesignOptError::InvalidInput(message)) = check_landscape_budget(3, &pairs) else {
        panic!("the cap must reject three pairs");
    };
    assert!(message.ends_with("lower resolution, show fewer pairs, or raise the limit"));
}

/// Every budget case of `G131-landscape-budget.json` gives the recorded needed points and decision
/// through `check_landscape_budget`, and every batch case gives the recorded row counts per call of
/// `objective_landscape` (25 rows: resolution 5; 100 rows: resolution 10), with values equal to one
/// unbatched call.
///
/// Fixture: the cases of the file and the plane `x0 + x1` on `[0, 1]^2`. Exact comparison.
/// Regression: a cap that counts other points than DesignOptPy, or batches that lose, reorder, or
/// change rows.
#[test]
fn landscape_batches_follow_reference_vectors() {
    let file = vectors("G131-landscape-budget.json");
    for case in file["budget_cases"].as_array().unwrap() {
        let options = LandscapeOptions {
            resolution: case["resolution"].as_u64().unwrap() as usize,
            max_evaluations: optional_count(&case["max_evaluations"]),
            batch_size: None,
        };
        let grids = case["grid_count"].as_u64().unwrap() as usize;
        let result = check_landscape_budget(grids, &options);
        if case["accepted"].as_bool().unwrap() {
            assert_eq!(
                result.unwrap() as u64,
                case["needed"].as_u64().unwrap(),
                "{case}"
            );
        } else {
            let Err(DesignOptError::InvalidInput(message)) = result else {
                panic!("{case}: must reject");
            };
            let needed = case["needed"].as_u64().unwrap();
            assert!(
                message.contains(&format!("needs {needed} grid points")),
                "{message}"
            );
        }
    }
    let (design, lower, upper) = (array![0.0, 0.0], array![0.0, 0.0], array![1.0, 1.0]);
    let evaluate = |rows: usize, batch_size: Option<usize>| {
        let resolution = (rows as f64).sqrt() as usize;
        let options = LandscapeOptions {
            resolution,
            batch_size,
            ..LandscapeOptions::default()
        };
        let mut sizes = Vec::new();
        let grid = objective_landscape(
            design.view(),
            0,
            1,
            (0.0, 1.0),
            (0.0, 1.0),
            lower.view(),
            upper.view(),
            &options,
            |designs| {
                sizes.push(designs.nrows());
                plane(designs)
            },
        )
        .unwrap();
        (sizes, grid.values)
    };
    for case in file["batch_cases"].as_array().unwrap() {
        let rows = case["rows"].as_u64().unwrap() as usize;
        let batch_size = optional_count(&case["batch_size"]);
        let (sizes, values) = evaluate(rows, batch_size);
        let expected: Vec<usize> = case["batch_rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(sizes, expected, "{case}");
        assert_eq!(values, evaluate(rows, None).1, "{case}");
    }
}

/// Every case of `G131-landscape-grid-nodes.json` gives the recorded nodes of coordinate 0 of
/// `objective_landscape`, with the limits of `design_limits` from the bounds and the history of
/// the case.
///
/// Fixture: the cases of the file; coordinate 1 on `[0, 1]`. Relative tolerance `1e-12` (absolute
/// `1e-12` near zero).
/// Regression: nodes that leave the bounds, miss a clipped bound, or differ from the NumPy
/// `linspace` placement.
#[test]
fn landscape_nodes_follow_reference_vectors() {
    let file = vectors("G131-landscape-grid-nodes.json");
    for case in file["cases"].as_array().unwrap() {
        let (low, high) = (number(&case["lower"]), number(&case["upper"]));
        let history = numbers(&case["history"]);
        let limits = design_limits(
            low,
            high,
            &history,
            case["use_design_space_limits"].as_bool().unwrap(),
        )
        .unwrap();
        let options = LandscapeOptions {
            resolution: case["resolution"].as_u64().unwrap() as usize,
            ..LandscapeOptions::default()
        };
        let (lower, upper) = (array![low, 0.0], array![high, 1.0]);
        let design = array![history[0], 0.5];
        let grid = objective_landscape(
            design.view(),
            0,
            1,
            limits,
            (0.0, 1.0),
            lower.view(),
            upper.view(),
            &options,
            plane,
        )
        .unwrap();
        let expected = numbers(&case["nodes"]);
        assert_eq!(grid.x.len(), expected.len(), "{case}");
        for (actual, wanted) in grid.x.iter().zip(&expected) {
            assert!(
                (actual - wanted).abs() <= 1e-12 * wanted.abs().max(1.0),
                "{}: {actual} differs from {wanted}",
                case["name"]
            );
        }
    }
}

/// Limits `(-1e308, 1e308)` are finite and increasing, but their span `high - low` overflows, so
/// the node formula has no finite value. `objective_landscape` returns the span error before the
/// first call.
///
/// Fixture: resolution 5, bounds equal to the limits in both coordinates, and a counting closure
/// that returns zeros.
/// Regression: NaN and infinite nodes of an overflowed span that the clip to the bounds turned into
/// repeated bounds (`[-1e308, 1e308, 1e308, 1e308, 1e308]`), returned as a successful grid.
#[test]
fn landscape_limits_with_an_overflowing_span_are_rejected() {
    let limits = (-1e308, 1e308);
    let (design, bound) = (array![0.0, 0.0], array![1e308, 1e308]);
    let lower = -&bound;
    let options = LandscapeOptions {
        resolution: 5,
        ..LandscapeOptions::default()
    };
    let mut calls = 0usize;
    let result = objective_landscape(
        design.view(),
        0,
        1,
        limits,
        limits,
        lower.view(),
        bound.view(),
        &options,
        |designs| {
            calls += 1;
            Ok(Array1::zeros(designs.nrows()))
        },
    );
    let Err(DesignOptError::InvalidInput(message)) = result else {
        panic!("an overflowing span must be an input error, got {result:?}");
    };
    assert_eq!(calls, 0);
    assert_eq!(
        message,
        "the span of x_limits or y_limits exceeds the floating-point range"
    );
}

/// Every case of `G131-landscape-values.json` gives the recorded outcome of
/// `LandscapeGrid::from_values` and, for an accepted grid, the recorded count of unavailable
/// values.
///
/// Fixture: the cases of the file. Exact comparison.
/// Regression: NaN or `-inf` accepted as values, `+inf` rejected, or a landscape without a finite
/// value accepted.
#[test]
fn landscape_values_follow_reference_vectors() {
    let file = vectors("G131-landscape-values.json");
    for case in file["cases"].as_array().unwrap() {
        let result = LandscapeGrid::from_values(
            0,
            1,
            numbers(&case["x"]),
            numbers(&case["y"]),
            matrix(&case["values"]),
        );
        match case["outcome"].as_str().unwrap() {
            "ok" => assert_eq!(
                result.unwrap().unavailable_points() as u64,
                case["unavailable_points"].as_u64().unwrap(),
                "{case}"
            ),
            "nan-or-negative-infinity" => {
                let Err(DesignOptError::InvalidInput(message)) = result else {
                    panic!("{case}: must reject");
                };
                assert!(message.contains("must not be NaN or negative infinity"));
            }
            "no-finite-value" => {
                let Err(DesignOptError::InvalidInput(message)) = result else {
                    panic!("{case}: must reject");
                };
                assert_eq!(message, "objective landscape has no finite value");
            }
            other => panic!("unknown outcome {other}"),
        }
    }
}

/// Every case of `G131-contour-quantile-levels.json` gives the recorded levels of
/// `LandscapeGrid::quantile_levels`, or `None` where DesignOptPy falls back to automatic levels.
/// The values of a case fill a square grid in row order.
///
/// Fixture: the cases of the file, including the decimal tie `0, 1, 1.25, 4` (count 3, levels
/// `[0.75, 1.12, 1.94]`) and a field with unavailable values. Relative tolerance `1e-12`.
/// Regression: levels from unavailable values, a rounding that differs from Python, or quantile
/// levels claimed where DesignOptPy uses automatic ones.
#[test]
fn quantile_levels_follow_reference_vectors() {
    let file = vectors("G131-contour-quantile-levels.json");
    for case in file["cases"].as_array().unwrap() {
        let values = numbers(&case["values"]);
        let side = (values.len() as f64).sqrt() as usize;
        assert_eq!(side * side, values.len(), "square fixture");
        let nodes: Vec<f64> = (0..side).map(|k| k as f64).collect();
        let grid = LandscapeGrid::from_values(
            0,
            1,
            nodes.clone(),
            nodes,
            Array2::from_shape_vec((side, side), values).unwrap(),
        )
        .unwrap();
        let levels = grid.quantile_levels(case["count"].as_u64().unwrap() as usize);
        if case["levels"].is_array() {
            let expected = numbers(&case["levels"]);
            let levels = levels.unwrap_or_else(|| panic!("{case}: levels expected"));
            assert_eq!(levels.len(), expected.len(), "{case}");
            for (actual, wanted) in levels.iter().zip(&expected) {
                assert!((actual - wanted).abs() <= 1e-12 * wanted.abs(), "{case}");
            }
        } else {
            assert_eq!(levels, None, "{case}");
        }
    }
}

/// An unavailable value omits every contour cell that has it as a corner: `+inf` at the center
/// node of a 3 by 3 grid on nodes `0, 1, 2` omits all four cells, and `+inf` at the corner node
/// `(0, 0)` omits the one cell `[[0, 0], [1, 1]]`.
///
/// Fixture: values `x + y`, levels `[1.5, 2.5]`. Exact comparison of the cells.
/// Regression: an unavailable point drawn as a value, or a hatch that misses or exceeds its cells.
#[test]
fn unavailable_points_become_omitted_contour_cells() {
    let nodes = vec![0.0, 1.0, 2.0];
    let values = Array2::from_shape_fn((3, 3), |(j, i)| (i + j) as f64);
    let mut center = values.clone();
    center[[1, 1]] = f64::INFINITY;
    let grid = LandscapeGrid::from_values(0, 1, nodes.clone(), nodes.clone(), center).unwrap();
    assert_eq!(grid.unavailable_points(), 1);
    let contours = grid.contours(&[1.5, 2.5], &FieldLimits::default()).unwrap();
    assert_eq!(
        contours.omitted_cells,
        vec![
            [[0.0, 0.0], [1.0, 1.0]],
            [[1.0, 0.0], [2.0, 1.0]],
            [[0.0, 1.0], [1.0, 2.0]],
            [[1.0, 1.0], [2.0, 2.0]],
        ]
    );
    assert!(contours.segments.is_empty());
    let mut corner = values;
    corner[[0, 0]] = f64::INFINITY;
    let grid = LandscapeGrid::from_values(0, 1, nodes.clone(), nodes, corner).unwrap();
    let contours = grid.contours(&[1.5, 2.5], &FieldLimits::default()).unwrap();
    assert_eq!(contours.omitted_cells, vec![[[0.0, 0.0], [1.0, 1.0]]]);
}

/// Repeated nodes merge before the contours: nodes `x = [0, 1, 1]` (a bound reached twice after
/// clipping) and `y = [0, 1, 2]` with values `x + y` give the segments of the grid without the
/// repeated column, and a grid whose `x` nodes are all equal (a fixed coordinate) gives no data.
///
/// Fixture: levels `[0.5, 1.5, 2.5]`. Exact comparison of the segment endpoints.
/// Regression: an input error or zero-width cells from clipped nodes.
#[test]
fn repeated_landscape_nodes_are_merged() {
    let y = vec![0.0, 1.0, 2.0];
    let values = |x: &[f64]| Array2::from_shape_fn((3, x.len()), |(j, i)| x[i] + y[j]);
    let levels = [0.5, 1.5, 2.5];
    let repeated = vec![0.0, 1.0, 1.0];
    let merged = vec![0.0, 1.0];
    let with = LandscapeGrid::from_values(0, 1, repeated.clone(), y.clone(), values(&repeated))
        .unwrap()
        .contours(&levels, &FieldLimits::default())
        .unwrap();
    let without = LandscapeGrid::from_values(0, 1, merged.clone(), y.clone(), values(&merged))
        .unwrap()
        .contours(&levels, &FieldLimits::default())
        .unwrap();
    let points = |data: &designopt_plotting::ContourData| -> Vec<[[f64; 2]; 2]> {
        data.segments.iter().map(|s| s.points).collect()
    };
    assert!(!without.segments.is_empty());
    assert_eq!(points(&with), points(&without));
    let fixed = vec![0.5, 0.5];
    let flat = LandscapeGrid::from_values(0, 1, fixed.clone(), y.clone(), values(&fixed))
        .unwrap()
        .contours(&levels, &FieldLimits::default())
        .unwrap();
    assert!(flat.segments.is_empty() && flat.omitted_cells.is_empty());
}

/// A prepared grid with an unavailable center value feeds the point-result dashboard through
/// `LandscapeGrid::data`: the dashboard draws the contour and the surface, hatches the four cells
/// around the center in one `objective-unavailable` group, and names them once in the legend. The
/// same landscape data with one NaN value is an input error.
///
/// Fixture: nodes `0, 1, 2` in both coordinates, values `x + y`, `+inf` at the center node; a
/// two-row history inside the grid with bounds `[0, 2]^2`.
/// Regression: a prepared grid with unavailable values rejected by the dashboard, or unavailable
/// values shaded as low values.
#[test]
fn prepared_landscape_feeds_the_dashboard_and_masks_unavailable_values() {
    let nodes = vec![0.0, 1.0, 2.0];
    let mut values = Array2::from_shape_fn((3, 3), |(j, i)| (i + j) as f64);
    values[[1, 1]] = f64::INFINITY;
    let grid = LandscapeGrid::from_values(0, 1, nodes.clone(), nodes, values).unwrap();
    let designs = array![[1.8, 1.6], [0.4, 0.2]];
    let history = PointHistoryData {
        iterations: &[0.0, 1.0],
        designs: designs.view(),
        objective_values: &[3.4, 0.6],
        lower_bounds: &[0.0, 0.0],
        upper_bounds: &[2.0, 2.0],
        feasible: None,
    };
    let data = PointResultData {
        history: history.clone(),
        landscape: Some(grid.data()),
        gradient: None,
    };
    let result = point_optimization_results_svg(
        &data,
        &PointResultPlotOptions::default(),
        &PlotOptions::default(),
    )
    .unwrap();
    assert!(result.panels.contains(&ResultPanel::Contour));
    assert!(result.panels.contains(&ResultPanel::Surface));
    let svg = &result.figure.svg;
    assert_eq!(class_groups(svg, "objective-unavailable"), 1);
    assert_eq!(
        class_marks(svg, "objective-unavailable"),
        1,
        "one path of four cells"
    );
    assert_eq!(svg.matches(">objective unavailable<").count(), 1);
    let mut broken = grid.values.clone();
    broken[[0, 2]] = f64::NAN;
    let mut landscape = grid.data();
    landscape.objective = Some(broken.view());
    let data = PointResultData {
        history,
        landscape: Some(landscape),
        gradient: None,
    };
    assert!(matches!(
        point_optimization_results_svg(
            &data,
            &PointResultPlotOptions::default(),
            &PlotOptions::default()
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// A dashboard landscape of large finite values has no unavailable cell, also when the sum of the
/// corners of a cell exceeds the floating-point range: no `objective-unavailable` group, no legend
/// entry "objective unavailable", and the same counts (with the two surface triangles of the cell)
/// as the same landscape at small values.
///
/// Fixture: nodes `0, 1` in both coordinates, values `[[5e307, 5.2e307], [5.4e307, 5.6e307]]`
/// (corner sum about `2.1e308`) and `[[5, 5.2], [5.4, 5.6]]`; a two-row history inside `[0, 1]^2`.
/// Regression: a cell of finite values marked unavailable because its corner sum overflowed, so the
/// dashboard hatched it, named it in the legend, and left out its surface triangles.
#[test]
fn large_finite_landscape_values_stay_available_in_the_dashboard() {
    let designs = array![[0.2, 0.3], [0.7, 0.6]];
    let draw = |values: Array2<f64>| {
        let grid =
            LandscapeGrid::from_values(0, 1, vec![0.0, 1.0], vec![0.0, 1.0], values).unwrap();
        assert_eq!(grid.unavailable_points(), 0);
        let data = PointResultData {
            history: PointHistoryData {
                iterations: &[0.0, 1.0],
                designs: designs.view(),
                objective_values: &[5.5, 5.1],
                lower_bounds: &[0.0, 0.0],
                upper_bounds: &[1.0, 1.0],
                feasible: None,
            },
            landscape: Some(grid.data()),
            gradient: None,
        };
        point_optimization_results_svg(
            &data,
            &PointResultPlotOptions::default(),
            &PlotOptions::default(),
        )
        .unwrap()
        .figure
    };
    let large = draw(array![[5e307, 5.2e307], [5.4e307, 5.6e307]]);
    let small = draw(array![[5.0, 5.2], [5.4, 5.6]]);
    assert_eq!(class_groups(&large.svg, "objective-unavailable"), 0);
    assert_eq!(large.svg.matches(">objective unavailable<").count(), 0);
    assert_eq!(
        (large.plotted, large.skipped),
        (small.plotted, small.skipped)
    );
}

/// A population view whose background comes from a prepared grid with one unavailable value
/// hatches the omitted cells in one `objective-unavailable` group and names them once in its
/// legend, "objective unavailable", as DesignOptPy does.
///
/// Fixture: nodes `0, 1, 2` in both coordinates, values `x + y` with `+inf` at the center node,
/// levels from `quantile_levels(6)`; one generation of three members in `[0, 2]^2`.
/// Regression: a hatched area without a legend entry, which a reader takes for a low value.
#[test]
fn population_progress_names_unavailable_objective_values() {
    let nodes = vec![0.0, 1.0, 2.0];
    let mut values = Array2::from_shape_fn((3, 3), |(j, i)| (i + j) as f64);
    values[[1, 1]] = f64::INFINITY;
    let grid = LandscapeGrid::from_values(0, 1, nodes.clone(), nodes, values).unwrap();
    let levels = grid.quantile_levels(6).unwrap_or_else(|| vec![1.5, 2.5]);
    let contour = grid.contours(&levels, &FieldLimits::default()).unwrap();
    let current = array![[0.2, 0.3], [1.7, 0.4], [1.2, 1.8]];
    let next = current.mapv(|v| 0.5 * v + 0.5);
    let frames = [PopulationFrame {
        iteration: 1,
        current: current.view(),
        next: next.view(),
    }];
    let (lower, upper) = (array![0.0, 0.0], array![2.0, 2.0]);
    let data = PopulationProgressData {
        frames: &frames,
        initial_population: current.view(),
        lower: lower.view(),
        upper: upper.view(),
        method: "Differential evolution",
        contour: Some(&contour),
    };
    let plot = population_progress_svg(
        &data,
        Some(0),
        &PopulationProgressOptions::default(),
        &PlotOptions::default(),
    )
    .unwrap();
    assert_eq!(class_groups(&plot.svg, "objective-unavailable"), 1);
    assert_eq!(plot.svg.matches(">objective unavailable<").count(), 1);
}
