//! Generate the README animation of the plotting crate: `designoptrs/media/gradient_progress.gif`.
//!
//! Run `cargo run -p designopt-plotting --features gif-export --example readme_media` from
//! `designoptrs`.
//!
//! The example runs conjugate gradients on the Rosenbrock function
//! `f(x) = (1 - x1)^2 + 100 (x2 - x1^2)^2` in `[-2, 2]^2` from `(-1.5, 1.5)`. Its curved valley
//! makes the search directions turn at every step. The example converts the retained steps into
//! the plain records of `gradient_progress_svg` and writes one GIF frame per step. Each frame
//! shows the gradient and the search direction of one step beside the design path in the whole
//! design space.
//!
//! The file replaces an earlier copy. Keep it under 2 MB: Git keeps every version of a binary file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;

use designopt_plotting::animation::{GifOptions, write_gif};
use designopt_plotting::{
    DesignOptError, FieldLimits, FigureOptions, GradientProgressData, GradientProgressOptions,
    GradientStep, LandscapeOptions, Result, design_limits, gradient_progress_svg,
    objective_landscape,
};
use designopt_point::PointBounds;
use designopt_point::gradient_methods::{
    ConjugateGradientOptions, GradientCallbacks, conjugate_gradient,
};
use ndarray::{ArrayView1, array};

/// Return the Rosenbrock function `(1 - x1)^2 + 100 (x2 - x1^2)^2` of one design; its minimum is 0 at `(1, 1)`.
fn rosenbrock(x: ArrayView1<'_, f64>) -> f64 {
    (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2)
}

/// Run the optimization and write the GIF file into `designoptrs/media`.
fn main() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let start = array![-1.5, 1.5];

    // Background: the objective on a grid of the display limits, with ten quantile levels.
    let limits = |k: usize| design_limits(bounds.lower()[k], bounds.upper()[k], &[start[k]], true);
    let landscape = objective_landscape(
        start.view(),
        0,
        1,
        limits(0)?,
        limits(1)?,
        bounds.lower().view(),
        bounds.upper().view(),
        &LandscapeOptions {
            resolution: 41,
            ..LandscapeOptions::default()
        },
        |designs| Ok(designs.rows().into_iter().map(rosenbrock).collect()),
    )?;
    let levels = landscape
        .quantile_levels(10)
        .unwrap_or_else(|| vec![0.5, 2.0, 5.0, 10.0, 20.0, 40.0]);
    let contour = landscape.background(&levels, &FieldLimits::default())?;

    // Conjugate gradients with retained steps and derivatives (the defaults).
    let mut objective = |point: ArrayView1<'_, f64>| Ok(rosenbrock(point));
    let run = conjugate_gradient(
        &mut objective,
        start.view(),
        &bounds,
        &ConjugateGradientOptions::default(),
        GradientCallbacks::default(),
        None,
    )?;
    let steps = run
        .history
        .iter()
        .map(
            |record| match (&record.gradient, &record.search_direction) {
                (Some(gradient), Some(direction)) => Ok(GradientStep {
                    iteration: record.iteration,
                    starting_point: record.starting_point.view(),
                    point: record.point.view(),
                    gradient: gradient.view(),
                    search_direction: direction.view(),
                }),
                _ => Err(DesignOptError::InvalidInput(
                    "gradient and search_direction evidence was not retained for this plot".into(),
                )),
            },
        )
        .collect::<Result<Vec<_>>>()?;
    let data = GradientProgressData {
        initial_point: run.initial_point.view(),
        steps: &steps,
        lower: bounds.lower().view(),
        upper: bounds.upper().view(),
        contour: Some(&contour),
    };
    let options = GradientProgressOptions::default();
    let plot = FigureOptions::default();

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../media/gradient_progress.gif");
    let folder = path.parent().expect("the media path has a parent folder");
    std::fs::create_dir_all(folder)
        .map_err(|error| DesignOptError::Io(format!("create {}: {error}", folder.display())))?;
    let summary = write_gif(
        &path,
        data.frame_count(),
        3.0,
        &GifOptions {
            scale: Some(0.85),
            ..GifOptions::default()
        },
        |k| gradient_progress_svg(&data, Some(k), &options, &plot),
    )?;
    println!(
        "Wrote {} ({} frames, {} font faces)",
        path.display(),
        summary.frame_count,
        summary.font_faces
    );
    Ok(())
}
