//! Which compromise does a weighted sum select?
//!
//! Each x from zero to one trades off the two squared distances to the endpoints.
//! Give the distance to zero three times the weight. The linear score becomes
//! 3x² + (1 - x)² = 4(x - 1/4)² + 3/4. It has its minimum at x = 1/4.
//! Quadratic aggregation squares the weighted terms. Worst-case aggregation
//! takes their maximum. Compare three candidates before minimizing the sum.
//! Reverse the weights. Which cost improves?
//!
//! Run `cargo run -p designopt-examples --bin scalarization` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};

use designopt_point::{
    PointBounds,
    nelder_mead::{NelderMeadOptions, nelder_mead},
    scalarization::{
        ScalarizationOptions, scalarize_linear, scalarize_quadratic, scalarize_worst_case,
    },
    trajectory::RetainedTrajectory,
};
use ndarray::{Array2, ArrayView1, array};

fn costs(x: f64) -> [f64; 2] {
    [x * x, (1. - x).powi(2)]
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Which compromise does a weighted sum select?")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let weights = array![3., 1.];
    let settings = ScalarizationOptions {
        weights: Some(weights.clone()),
        ..Default::default()
    };
    explain_steps(&out, &weights, &settings)?;

    let bounds = PointBounds::new(array![0.], array![1.])?;
    let objective = |x: ArrayView1<'_, f64>| {
        let [a, b] = costs(x[0]);
        weights[0] * a + weights[1] * b
    };
    let result = nelder_mead(
        &mut |x: ArrayView1<'_, f64>| Ok(objective(x)),
        array![0.85].view(),
        &bounds,
        None,
        &NelderMeadOptions::default(),
        None,
    )?;
    let target = weights[1] / weights.sum();
    let minimum = weights[0] * target;
    say!(
        out,
        "{}   {} objective rows   x = {}   exact {target}   minimum {minimum}",
        result.status.as_str(),
        result.counts.objective,
        result.point[0]
    );
    if !result.success
        || (result.point[0] - target).abs() > 1e-4
        || (objective(result.point.view()) - minimum).abs() > 1e-7
    {
        return Err(DesignOptError::Numerical(
            "The weighted sum missed its minimum.".into(),
        ));
    }
    let path = result.trajectory();
    designopt_examples::gradient_views::show_path(
        &out,
        "Weighted sum",
        &path,
        &bounds,
        objective,
        &[],
    )?;

    if out.folder().is_some() {
        let raw = Array2::from_shape_fn((path.points.nrows(), 2), |(i, j)| {
            costs(path.points[[i, 0]])[j]
        });
        let scalar: Vec<_> = path
            .objective_values
            .iter()
            .map(|x| x.unwrap_or(f64::NAN))
            .collect();
        let view = designopt_plotting::scalarized_objectives_svg(
            &designopt_plotting::ScalarizedObjectiveData {
                iterations: &path.iterations,
                base_objectives: raw.view(),
                scalar_objectives: &scalar,
            },
            &Default::default(),
            &designopt_plotting::FigureOptions {
                width: 640,
                height: 440,
                ..Default::default()
            },
        )?;
        out.write_svg("objectives.svg", &view)?;
    }

    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    weights: &ndarray::Array1<f64>,
    settings: &ScalarizationOptions,
) -> Result<()> {
    let x = [0.25, 0.325, 0.375];
    let values = Array2::from_shape_fn((x.len(), 2), |(i, j)| costs(x[i])[j]);
    let linear = scalarize_linear(values.view(), Some(settings))?;
    let squared = scalarize_quadratic(values.view(), Some(settings))?;
    let worst = scalarize_worst_case(values.view(), Some(settings))?;
    for (i, pair) in values.rows().into_iter().enumerate() {
        let a = weights[0] * pair[0];
        let b = weights[1] * pair[1];
        if (linear[i] - a - b).abs() > 1e-12
            || (squared[i] - a * a - b * b).abs() > 1e-12
            || worst[i] != a.max(b)
        {
            return Err(DesignOptError::Numerical(
                "Check the weighted terms.".into(),
            ));
        }
        say!(
            out,
            "x = {}   sum {:.6}   sum of squares {:.6}   maximum {:.6}",
            x[i],
            linear[i],
            squared[i],
            worst[i]
        );
    }
    Ok(())
}
