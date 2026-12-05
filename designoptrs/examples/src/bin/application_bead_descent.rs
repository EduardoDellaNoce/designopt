//! Optimize functional nodal heights for frictionless bead descent and compare with a refined cycloid reference.
//!
//! A bead slides from rest along a curve from `(0, 1)` to `(1, 0)`, in metres. The lesson first prints
//! the exact times of the straight line and the cycloid, the fastest curve, and shows how the time of a
//! sampled cycloid polyline approaches the exact time as the node count grows. Then a pattern search
//! moves five interior heights of a linear interpolation curve to minimize the travel time. Its time lies
//! between the cycloid time and the straight-line time: five fixed support locations cannot recover the
//! smooth optimum. The node energy check prints the largest error of the energy balance, near zero.
//!
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_bead_descent -- --diagnostics`.
//!
//! A plain run saves `Console Output.txt` and two SVG figures into a new run folder
//! `RESULTS/application_bead_descent/YYYY-MM-DD_HH-MM-SS` below the current folder, then opens the figure index.
//! `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY`
//! replaces `RESULTS` as the parent of the run folder. `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    BottomUpMapping, ContinuousVariableMapping, DesignBox, FunctionalVariable, InterpolationCurve,
    InterpolationMethod, MappingResponse, Result,
};
use designopt_examples::{
    Capabilities, RunOptions,
    bead::{bead_curve_time, bead_polyline_time, solve_cycloid},
    say,
};
use designopt_plotting::{AxesOptions, FigureOptions, scatter_svg};
use designopt_point::{PatternSearchOptions, pattern_search};
use ndarray::{Array1, Array2, ArrayView1, array};

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str = "Optimize functional nodal heights for frictionless \
     bead descent and compare with a refined cycloid reference.";

/// Optimize five nodal heights, in metres, with gravity 9.80 m/s^2, print the travel times in seconds,
/// and save the optimized curve and the cycloid reference as SVG figures.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let gravity = 9.80;
    let reference = solve_cycloid(1.0, 1.0)?;
    let exact = reference.travel_time(gravity)?;
    let straight = bead_polyline_time(array![0.0, 1.0].view(), array![1.0, 0.0].view(), gravity)?;
    say!(
        out,
        "Analytic straight descent time: {straight:.10} seconds"
    );
    say!(
        out,
        "Cycloid radius {:.10} m; angle {:.10} rad; analytic time {exact:.10} seconds",
        reference.radius,
        reference.angle
    );
    for count in [9, 33, 129, 513] {
        let polyline = reference.sample(count)?;
        let time = bead_polyline_time(polyline.column(0), polyline.column(1), gravity)?;
        say!(
            out,
            "Cycloid refinement: {count} nodes, time {time:.10} seconds, absolute error {:.3e}",
            (time - exact).abs()
        );
    }
    let locations = Array1::from_iter((1..6).map(|index| (index as f64 / 6.0).powi(2)));
    let variable = FunctionalVariable::new(locations.clone(), array![0.0, 1.0], array![1.0, 0.0])?;
    let mut mapping = ContinuousVariableMapping::new(
        |functions: &[Vec<InterpolationCurve>]| {
            let mut times = Array2::zeros((functions.len(), 1));
            for (row, curves) in functions.iter().enumerate() {
                times[(row, 0)] = bead_curve_time(&curves[0], 16, gravity)?;
            }
            MappingResponse::new(times, Array2::zeros((functions.len(), 0)))
        },
        vec![variable],
    )?;
    mapping.set_method(InterpolationMethod::Linear);
    // Preserve all knots and query the actual interpolation rule. Cubic alternatives need a separate refinement study.
    mapping.set_extrapolate(false);
    let initial = locations.mapv(|x| 1.0 - x);
    // Keep every adjustable height below launch. This prevents an unreachable rest-to-flat launch segment.
    let bounds = DesignBox::new(Array1::zeros(5), Array1::from_elem(5, 1.0 - 1e-6))?;
    let result = {
        let mut objective = |heights: ArrayView1<'_, f64>| {
            Ok(mapping
                .map(heights.insert_axis(ndarray::Axis(0)))?
                .performance_measure()[(0, 0)])
        };
        pattern_search(
            &mut objective,
            initial.view(),
            &bounds,
            &PatternSearchOptions {
                max_iterations: 200,
                max_evaluations: Some(3000),
                complete_poll: true,
                retain_history: out.diagnostics(),
                ..Default::default()
            },
            None,
        )?
    };
    say!(
        out,
        "Nodal search status {}; feasible box {:?}; calls {}; time {:?} seconds",
        result.status.as_str(),
        result.feasible,
        result.counts.objective,
        result.objective_value
    );
    say!(out, "Selected nodal heights [m]: {}", result.point);
    let functions = mapping.build_functions(result.point.view().insert_axis(ndarray::Axis(0)))?;
    let curve = &functions[0][0];
    let maximum_energy_error = curve
        .values()
        .iter()
        .map(|height| {
            let speed = (2.0 * gravity * (1.0 - height)).sqrt();
            (0.5 * speed * speed + gravity * height - gravity).abs()
        })
        .fold(0.0_f64, f64::max);
    say!(
        out,
        "Node energy consistency error: {maximum_energy_error:.3e} J/kg; final speed {:.8} m/s",
        (2.0 * gravity).sqrt()
    );
    say!(
        out,
        "The segment time is exact for each chosen polyline. Smooth-curve interpolation and support refinement are separate errors."
    );
    if out.folder().is_some() {
        let query = Array1::linspace(0.0, 1.0, 201);
        let heights = curve.evaluate(query.view())?;
        let optimized = Array2::from_shape_fn((query.len(), 2), |(row, column)| {
            if column == 0 {
                query[row]
            } else {
                heights[row]
            }
        });
        let options = FigureOptions {
            title: "Optimized linear functional curve".into(),
            ..FigureOptions::default()
        };
        let options_axes = AxesOptions {
            x_label: "Horizontal distance [m]".into(),
            y_label: "Height [m]".into(),
            ..AxesOptions::default()
        };
        out.write_svg(
            "bead_optimized.svg",
            &scatter_svg(optimized.view(), None, &options, &options_axes)?,
        )?;
        out.write_svg(
            "bead_cycloid.svg",
            &scatter_svg(
                reference.sample(513)?.view(),
                None,
                &FigureOptions {
                    title: "Analytic frictionless cycloid reference".into(),
                    ..options
                },
                &options_axes,
            )?,
        )?;
    }
    out.finish()
}
