//! Compare the first steps of two models in the method of moving asymptotes (MMA).
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin quadratic_approximation`.
//! A plain run saves `Console Output.txt` and `quadratic_approximation.svg` below `RESULTS`
//! and opens the figure index. Use `--no-show` to keep it closed. Use `--no-save` to
//! check the calculation without writing files.
//!
//! Minimize `x² / 2 - x` on [0, 4] with `x <= 1.2`. Both runs start at zero with
//! asymptotes at -1 and 1 and curvature parameter ρ = 1.6. Both models match
//! the objective value and slope there. Equal ρ gives different second derivatives.
//!
//! The reciprocal term `0.401 / (1 - x)` rises rapidly near the upper asymptote.
//! The separable quadratic model adds a squared step for each coordinate. Here
//! the asymptote distance is one, so the added term is `ρ x² / 2`. Its slope
//! increases at a constant rate. The constraint and move bounds leave both
//! model minima in the interior. Each first step thus ends at zero model slope.
//! Both runs stop after that step. See [`designopt_point::constrained`] for
//! the conservative acceptance rule.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedOptions, ConstraintJacobians, ConstraintResiduals,
    ConstraintTolerances, MmaApproximation, MmaGlobalization, MovingAsymptotesOptions,
    NonlinearConstraints, method_of_moving_asymptotes_with_callbacks,
};
use ndarray::{Array2, ArrayView1, array};

/// Evaluate the original objective.
fn objective(x: f64) -> f64 {
    x.powi(2) / 2.0 - x
}

/// Objective row at the common start with unit asymptote distances.
enum Model {
    Reciprocal { p: f64, q: f64, constant: f64 },
    Quadratic { gradient: f64, rho: f64 },
}

impl Model {
    /// Return the predicted value and its derivative at x.
    fn value_and_slope(&self, x: f64) -> (f64, f64) {
        match *self {
            Self::Reciprocal { p, q, constant } => (
                p / (1.0 - x) + q / (1.0 + x) + constant,
                p / (1.0 - x).powi(2) - q / (1.0 + x).powi(2),
            ),
            Self::Quadratic { gradient, rho } => {
                (gradient * x + rho * x.powi(2) / 2.0, gradient + rho * x)
            }
        }
    }
}

/// Pair the retained objective model with the accepted design and measured objective.
struct Step {
    model: Model,
    x: f64,
    measured: f64,
}

/// Change only the model family. Check the displayed formulas and the interior minima.
fn first_step(approximation: MmaApproximation) -> Result<Step> {
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.2], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let result = method_of_moving_asymptotes_with_callbacks(
        &mut |x: ArrayView1<'_, f64>| Ok(objective(x[0])),
        array![0.0].view(),
        &PointBounds::new(array![0.0], array![4.0])?,
        &mut constraints,
        &MovingAsymptotesOptions {
            approximation,
            globalization: MmaGlobalization::Conservative,
            initial_asymptote_fraction: 0.25,
            raa0: 1.6,
            common: ConstrainedOptions {
                max_iterations: 1,
                ..Default::default()
            },
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |x: ArrayView1<'_, f64>| Ok(array![x[0] - 1.0])),
            jacobian: Some(&mut |_: ArrayView1<'_, f64>| {
                Ok(ConstraintJacobians {
                    inequality: array![[1.0]],
                    equality: Array2::zeros((0, 1)),
                })
            }),
            ..Default::default()
        },
        None,
    )?;
    let record = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;
    let (Some(step), Some(derivatives), Some(solve)) = (
        &record.moving_asymptotes,
        &record.linearization,
        &record.approximation_result,
    ) else {
        return Err(DesignOptError::Numerical(
            "Missing first-step evidence.".into(),
        ));
    };
    let Some(rho) = &step.rho else {
        return Err(DesignOptError::Numerical(
            "Missing conservative curvature.".into(),
        ));
    };
    if !(step.inner_iterations == 0
        && rho[(0, 0)] == 1.6
        && step.matching_point[0] == 0.0
        && step.lower_poles[0] == -1.0
        && step.upper_poles[0] == 1.0)
    {
        return Err(DesignOptError::Numerical(
            "The first trial must use unit asymptote distances and ρ = 1.6.".into(),
        ));
    }
    let model = match (
        approximation,
        &step.positive_coefficients,
        &step.negative_coefficients,
    ) {
        (MmaApproximation::Mma, Some(p), Some(q))
            if (p[(0, 0)] - 0.401).abs() < 1e-12
                && (q[(0, 0)] - 1.401).abs() < 1e-12
                && (step.constant[0] + 1.802).abs() < 1e-12 =>
        {
            Model::Reciprocal {
                p: p[(0, 0)],
                q: q[(0, 0)],
                constant: step.constant[0],
            }
        }
        (MmaApproximation::Quadratic, None, None) if step.constant[0] == 0.0 => Model::Quadratic {
            gradient: derivatives.objective_gradient[0],
            rho: rho[(0, 0)],
        },
        _ => {
            return Err(DesignOptError::Numerical(
                "The displayed formula must match the retained objective model.".into(),
            ));
        }
    };
    let x = record.point[0];
    let (start, initial_slope) = model.value_and_slope(0.0);
    let (minimum, slope) = model.value_and_slope(x);
    if !(step.feasible
        && solve.success == Some(true)
        && solve
            .multipliers
            .as_ref()
            .is_some_and(|m| m[0].abs() < 1e-6)
        && step.move_lower[0] < x
        && x < step.move_upper[0]
        && start.abs() < 1e-12
        && (initial_slope + 1.0).abs() < 1e-12
        && slope.abs() < 1e-6
        && minimum >= record.objective_value)
    {
        return Err(DesignOptError::Numerical(
            "The accepted trial must minimize its model in the interior.".into(),
        ));
    }
    Ok(Step {
        model,
        x,
        measured: record.objective_value,
    })
}

/// Report the first accepted step for each conservative model.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare the first steps of the reciprocal and quadratic models.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let reciprocal = first_step(MmaApproximation::Mma)?;
    let quadratic = first_step(MmaApproximation::Quadratic)?;
    if reciprocal.x >= quadratic.x {
        return Err(DesignOptError::Numerical(
            "The reciprocal model must turn upward first.".into(),
        ));
    }
    say!(
        out,
        "Minimize x^2 / 2 - x on [0, 4] with x <= 1.2. Both runs start at zero."
    );
    for (name, step) in [("Reciprocal", &reciprocal), ("Quadratic", &quadratic)] {
        let (minimum, slope) = step.model.value_and_slope(step.x);
        say!(
            out,
            "{name} model  x = {:.6}  model slope = {slope:.3e}  model = {minimum:.6}  objective = {:.6}",
            step.x,
            step.measured
        );
    }
    out.write_svg(
        "quadratic_approximation.svg",
        &comparison(&reciprocal, &quadratic),
    )?;
    out.finish()
}

/// Draw the two objective models and mark the original values at their minima.
fn comparison(reciprocal: &Step, quadratic: &Step) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let navy = hex(darker_color(item_color(0), 0.77));
    let purple = hex(darker_color(item_color(3), 0.83));
    let horizontal = |x: f64| 100.0 + 1080.0 * x;
    let vertical = |value: f64| 289.0 - 490.0 * value;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="674" viewBox="0 0 900 674">
<title>The reciprocal model turns upward sooner</title>
<desc>The two models share the initial value and slope. The reciprocal model reaches zero slope at a smaller x. Both models lie above the objective at their accepted designs.</desc>
<rect width="900" height="674" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="17" fill="#142f46">
<text x="450" y="32" font-size="25">The reciprocal model turns upward sooner</text>
<text x="450" y="60" font-size="18" fill="#354861">Both models start at zero with slope <tspan stroke="#354861" stroke-width="0.65">−</tspan>1. The reciprocal model has an asymptote at x <tspan stroke="#354861" stroke-width="0.65">=</tspan> 1.</text>
<text transform="translate(24 303) rotate(-90)" font-size="19">Objective or model value</text>
<text x="478" y="595" font-size="19">Design variable x</text>
<text x="450" y="632" fill="#354861">The method of moving asymptotes can use either model.<tspan x="450" dy="24">Filled colored markers show model minima. Open markers show the objective at the same x.</tspan></text>"##
    );
    for tick in 0..=7 {
        let x = f64::from(tick) / 10.0;
        write!(svg, r#"<text x="{}" y="564">{x:.1}</text>"#, horizontal(x)).unwrap();
    }
    for tick in -2..=2 {
        let y = f64::from(tick) / 5.0;
        let at = vertical(y);
        let grid = if tick == 0 { "#a6b1c0" } else { "#e0e5eb" };
        let label = format!("{y:.1}").replace(
            '-',
            r##"<tspan stroke="#142f46" stroke-width="0.4">−</tspan>"##,
        );
        write!(svg, r#"<path d="M92 {at}H866" stroke="{grid}"/><text x="80" y="{}" text-anchor="end">{label}</text>"#, at + 5.5).unwrap();
    }
    let mut actual = String::new();
    let mut reciprocal_curve = String::new();
    let mut quadratic_curve = String::new();
    for pixel in 0..=756 {
        let x = f64::from(pixel) / 1080.0;
        for (curve, value) in [
            (&mut actual, objective(x)),
            (&mut reciprocal_curve, reciprocal.model.value_and_slope(x).0),
            (&mut quadratic_curve, quadratic.model.value_and_slope(x).0),
        ] {
            write!(curve, "{},{:.3} ", pixel + 100, vertical(value)).unwrap();
        }
    }
    write!(svg, r##"<g fill="none" stroke-width="3.6">
<polyline points="{reciprocal_curve}" stroke="{blue}"/>
<polyline points="{quadratic_curve}" stroke="{purple}"/>
<polyline points="{actual}" stroke="#142f46" stroke-width="2.6" stroke-dasharray="9 6"/>
</g>
<circle cx="100" cy="289" r="6"/><text x="134" y="273">Start</text>
<g font-size="19">
<path d="M680 143L{} {}" stroke="{blue}" stroke-width="1.7"/>
<text x="668" y="149" text-anchor="end" fill="{navy}">Reciprocal model r(x) <tspan stroke="{navy}" stroke-width="0.65">=</tspan> 0.401 / (1 <tspan stroke="{navy}" stroke-width="0.65">−</tspan> x) + 1.401 / (1 + x) <tspan stroke="{navy}" stroke-width="0.65">−</tspan> 1.802</text>
<path d="M652 378L{} {}" stroke="{purple}" stroke-width="1.7"/>
<text x="853" y="370" font-size="18" text-anchor="end" fill="{purple}">Quadratic model q(x) <tspan stroke="{purple}" stroke-width="0.65">=</tspan> <tspan stroke="{purple}" stroke-width="0.65">−</tspan>x + 0.8x<tspan dy="-7" font-size="14">2</tspan></text>
<path d="M318 455L{} {}" stroke="#142f46" stroke-width="1.7"/>
<text x="309" y="462" text-anchor="end">Objective f(x) <tspan stroke="#142f46" stroke-width="0.65">=</tspan> x<tspan dy="-7" font-size="14">2</tspan><tspan dy="7"> / 2 <tspan stroke="#142f46" stroke-width="0.65">−</tspan> x</tspan></text>
</g>"##, horizontal(0.665), vertical(reciprocal.model.value_and_slope(0.665).0),
horizontal(0.54), vertical(quadratic.model.value_and_slope(0.54).0),
horizontal(0.25), vertical(objective(0.25))).unwrap();
    for (step, color, label, marker) in [
        (reciprocal, &blue, &navy, r#"<circle r="7.5"/>"#),
        (
            quadratic,
            &purple,
            &purple,
            r#"<path d="M0 -9L9 0 0 9 -9 0Z"/>"#,
        ),
    ] {
        let x = horizontal(step.x);
        let y = vertical(step.model.value_and_slope(step.x).0);
        let measured = vertical(step.measured);
        let value = format!("{:.3}", step.measured).replace(
            '-',
            &format!(r#"<tspan stroke="{label}" stroke-width="0.65">−</tspan>"#),
        );
        write!(svg, r#"<path d="M{x} {y}V{measured}" stroke="{color}" stroke-width="2.6" stroke-dasharray="3 4"/>
<g transform="translate({x} {y})" stroke="white" stroke-width="2" fill="{color}">{marker}</g>
<g transform="translate({x} {measured})" stroke="{color}" stroke-width="2.8" fill="white">{marker}</g>
<text x="{x}" y="{}" fill="{label}" font-size="19">x <tspan stroke="{label}" stroke-width="0.65">=</tspan> {:.3}</text>
<text x="{}" y="{}" fill="{label}" font-size="18">f <tspan stroke="{label}" stroke-width="0.65">=</tspan> {value}</text>"#, y - 21.0, step.x, x - 15.0, measured + 31.0).unwrap();
    }
    svg.push_str("</g></svg>");
    SvgPlot {
        svg,
        plotted: 3,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
