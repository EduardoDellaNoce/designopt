//! Compare three ways to choose a tradeoff on the Zitzler-Deb-Thiele problem 1 (ZDT1).
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin scalarized_pareto_front`.
//! A plain run saves `Console Output.txt` and `scalarized_pareto_front.svg` below
//! `RESULTS` and opens the figure index. Use `--no-show` to keep it closed.
//! Use `--no-save` to check the calculation without writing files.
//!
//! Both objectives decrease toward the ideal point (0, 0), which no design reaches.
//! On the reference front, `f2 = 1 - sqrt(f1)`. Lowering either objective raises
//! the other. Minimizing each alone gives the two rows of the payoff table.
//!
//! Scalarization turns a tradeoff into one scalar optimization problem.
//! Each grid has two intervals. Compare the middle choices on the three grids.
//!
//! * The epsilon constraint limits f2 to 0.5. The smallest attainable f1
//!   within the limit is `(1 - 0.5)^2`. The area below the curve is unattainable.
//! * Equal Chebyshev weights bound both 0.5 f1 and 0.5 f2 by t. Minimizing t
//!   finds the smallest square of side 2t that touches the front. Its corner
//!   has equal objective values. Zero augmentation isolates this maximum.
//! * Achievement scalarization divides deviations from (0.25, 0) by the weights.
//!   At equal weights the deviations tie at f1 - 0.25 = f2.
//!
//! The curve comes from the benchmark formula. The markers come from local
//! solves. The driver checks dominance among observed feasible points.
//! See [`designopt_point::scalarized_pareto_front`] for the archive rules.
//!
//! A small initial bound can violate both inequalities. Check feasibility before comparing costs.
//! The middle solves minimize f1 for epsilon constraints and the auxiliary bound t otherwise.
//! Try four partitions. Which points enter each archive?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::benchmarks::zdt;
use designopt_point::scalarized_pareto_front::{
    ScalarizationMethod, ScalarizedParetoFrontOptions, ScalarizedParetoFrontResult, VectorProblem,
    scalarized_pareto_front,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, Axis, array};

/// Evaluate the original design coordinates. The optional third coordinate is the scalar bound.
fn costs(x: ArrayView1<'_, f64>) -> Result<ndarray::Array1<f64>> {
    let point = x.slice_axis(Axis(0), ndarray::Slice::from(..2));
    Ok(zdt(point.insert_axis(Axis(0)), 1)?.row(0).to_owned())
}

/// Run all three grids on the same pair of minimized objectives.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare epsilon constraints and equal Chebyshev weights on the ZDT1 front.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut objective = costs;
    let bounds = PointBounds::new(array![0., 0.], array![1., 1.])?;
    let mut problem = VectorProblem::new(&mut objective, bounds, array![0.5, 0.].view());
    let mut options = ScalarizedParetoFrontOptions {
        method: ScalarizationMethod::EpsilonConstraint,
        partitions: 2,
        augmentation: 0.,
        ..Default::default()
    };
    let epsilon = scalarized_pareto_front(&mut problem, &options, None)?;
    let (limited, cap) = selection(&epsilon, options.method)?;
    options.method = ScalarizationMethod::Chebyshev;
    let chebyshev = scalarized_pareto_front(&mut problem, &options, None)?;
    let (balanced, side) = selection(&chebyshev, options.method)?;
    options.method = ScalarizationMethod::Achievement;
    options.reference = Some(array![0.25, 0.]);
    let achievement = scalarized_pareto_front(&mut problem, &options, None)?;
    explain_steps(&out, &achievement, &epsilon, limited, cap, balanced, side)?;

    if out.folder().is_some() {
        let figure = tradeoffs_svg(&epsilon.payoff_table, limited, cap, balanced, side);
        out.write_svg("scalarized_pareto_front.svg", &figure)?;
    }

    for (method, study) in [
        (ScalarizationMethod::EpsilonConstraint, &epsilon),
        (ScalarizationMethod::Chebyshev, &chebyshev),
        (ScalarizationMethod::Achievement, &achievement),
    ] {
        show_middle(&out, method, study, &options)?;
    }
    out.finish()
}

fn show_middle(
    out: &designopt_examples::RunOutput,
    method: ScalarizationMethod,
    study: &ScalarizedParetoFrontResult,
    options: &ScalarizedParetoFrontOptions,
) -> Result<()> {
    let name = method.as_str();
    say!(
        out,
        "{name}   {}   {} objective rows",
        study.status.as_str(),
        study.counts.objective
    );
    let middle = study
        .subproblems
        .iter()
        .find(|r| r.method == Some(method) && r.parameters.iter().all(|v| (*v - 0.5).abs() < 1e-6))
        .ok_or_else(|| DesignOptError::Numerical("Missing middle grid point.".into()))?;

    if out.folder().is_some() {
        let side = designopt_examples::PANEL_SIZE[0] / 2;
        let front = designopt_plotting::pareto_archive_svg(
            &designopt_plotting::ParetoArchiveData {
                pareto_designs: study.pareto_designs.view(),
                pareto_objectives: study.pareto_objectives.view(),
                final_population_objectives: None,
                lower_bounds: &[0., 0.],
                upper_bounds: &[1., 1.],
            },
            &Default::default(),
            &designopt_plotting::FigureOptions {
                width: side,
                height: side,
                ..Default::default()
            },
        )?;
        out.write_svg(&format!("{name}_front.svg"), &front)?;
    }

    let scalar = &middle.result;
    let designopt_point::workflow::SolverDetails::Constrained(local) = &scalar.details else {
        return Err(DesignOptError::Numerical(
            "Expected a constrained local search.".into(),
        ));
    };
    let path = designopt_examples::gradient_views::recorded_path(
        scalar.initial_point.view(),
        scalar.initial_objective_value,
        local
            .history
            .iter()
            .map(|r| (r.iteration, r.point.view(), r.objective_value)),
    );

    let bounded = method == ScalarizationMethod::EpsilonConstraint;
    let limits = if bounded {
        PointBounds::new(array![0., 0.], array![1., 1.])?
    } else {
        PointBounds::new(
            array![0., 0., f64::NEG_INFINITY],
            array![1., 1., f64::INFINITY],
        )?
    };
    use designopt_point::constrained::{
        ConstraintResiduals, ConstraintTolerances, DEFAULT_CONSTRAINT_TOLERANCE,
    };
    // Evaluate the middle grid's inequalities at the start and on the two-dimensional slice.
    // Each stored step already includes its own residuals.
    let residuals = |x: ArrayView1<'_, f64>| {
        let f = costs(x)?;
        let weights = &middle.parameters;
        let inequality = match method {
            ScalarizationMethod::EpsilonConstraint => array![f[1] - weights[0]],
            ScalarizationMethod::Chebyshev => {
                (f - study.ideal.as_ref().expect("checked ideal")) * weights - x[2]
            }
            ScalarizationMethod::Achievement => {
                (f - options.reference.as_ref().expect("specified aspiration")) / weights - x[2]
            }
            ScalarizationMethod::NormalBoundaryIntersection => unreachable!("separate lesson"),
        };
        ConstraintResiduals::new(inequality, array![])
    };
    designopt_examples::gradient_views::show_named_constrained(
        out,
        &format!("{name}_"),
        name,
        local,
        scalar.initial_point.view(),
        &limits,
        |x| if bounded { x[0] } else { x[2] },
        residuals,
        &ConstraintTolerances::uniform(
            if bounded { 1 } else { 2 },
            0,
            DEFAULT_CONSTRAINT_TOLERANCE,
        )?,
    )?;

    if out.folder().is_some() {
        let raw = zdt(
            path.points.slice_axis(Axis(1), ndarray::Slice::from(..2)),
            1,
        )?;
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
        out.write_svg(&format!("{name}_objectives.svg"), &view)?;
    }
    Ok(())
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    achievement: &ScalarizedParetoFrontResult,
    epsilon: &ScalarizedParetoFrontResult,
    limited: [f64; 2],
    cap: f64,
    balanced: [f64; 2],
    side: f64,
) -> Result<()> {
    let (shifted, deviation) = selection(achievement, ScalarizationMethod::Achievement)?;
    say!(
        out,
        "The cap predicts f1 = 0.25. Equal Chebyshev weights predict f1 = {:.6}.",
        (3. - 5_f64.sqrt()) / 2.
    );
    say!(
        out,
        "Aspiration (0.25, 0) gives {shifted:.6?} with equal deviations {deviation:.6}."
    );

    say!(
        out,
        "The two payoff endpoints are\n{:.6}",
        epsilon.payoff_table
    );
    say!(
        out,
        "Limiting the second objective to {cap:.2} gives ({:.6}, {:.6}).",
        limited[0],
        limited[1]
    );
    say!(
        out,
        "Equal weights give ({:.6}, {:.6}) with square side {side:.6}.",
        balanced[0],
        balanced[1]
    );
    Ok(())
}

/// Check the payoff table and recover the middle grid point from the feasible archive.
fn selection(
    front: &ScalarizedParetoFrontResult,
    method: ScalarizationMethod,
) -> Result<([f64; 2], f64)> {
    let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
    if front.status != OptimizationStatus::EvaluationsCompleted
        || !front
            .ideal
            .as_ref()
            .is_some_and(|v| v.iter().all(|&x| close(x, 0.)))
        || !(&front.payoff_table - array![[0., 1.], [1., 0.]])
            .iter()
            .all(|&x| close(x, 0.))
    {
        return Err(DesignOptError::Numerical(
            "The figure requires a completed grid and both ZDT1 endpoints.".into(),
        ));
    }
    for &index in &front.archive_indices {
        let run = &front.subproblems[index];
        if run.method != Some(method) || !run.parameters.iter().all(|&p| close(p, 0.5)) {
            continue;
        }
        let Some(values) = run.objectives.as_ref() else {
            break;
        };
        let (first, second) = (values[0], values[1]);
        if run.result.feasible != Some(true) || !close(second, 1. - first.sqrt()) {
            break;
        }
        // The extra coordinate in the Chebyshev solve is the weighted bound t.
        let limit = match method {
            ScalarizationMethod::EpsilonConstraint => run.parameters[0],
            ScalarizationMethod::Chebyshev => {
                let side = run.result.point[2] / run.parameters[0];
                if !close(first, side) {
                    break;
                }
                side
            }
            ScalarizationMethod::Achievement => {
                let deviation = run.result.point[2] * run.parameters[0];
                if !close(first - 0.25, deviation) {
                    break;
                }
                deviation
            }
            ScalarizationMethod::NormalBoundaryIntersection => unreachable!("separate lesson"),
        };
        if close(second, limit) {
            return Ok(([first, second], limit));
        }
    }
    Err(DesignOptError::Numerical(format!(
        "The {} archive lacks the expected middle grid point.",
        method.as_str()
    )))
}

const SIZE: f64 = 340.;
const INK: &str = "#12283d";

/// Draw the same square axes and reference geometry behind both choices.
fn front_axes(svg: &mut String, endpoints: &Array2<f64>) {
    // At parameter u, this quadratic Bézier curve gives (u², 1 - u).
    write!(
        svg,
        r##"<path d="M0 0V340H340" fill="none" stroke="#90a3b6" stroke-width="1.5"/>
<path d="M0 0Q0 170 340 340" fill="none" stroke="{INK}" stroke-width="3.6"/>
<text x="170" y="399">First objective</text>
<text transform="translate(-62 170) rotate(-90)">Second objective</text>
<g fill="#465971" font-size="16">"##
    )
    .unwrap();
    for tick in [0., 0.25, 0.5, 0.75, 1.] {
        write!(
            svg,
            r#"<text x="{}" y="369">{tick}</text>
<text x="-16" y="{}" text-anchor="end">{tick}</text>"#,
            SIZE * tick,
            SIZE * (1. - tick) + 5.
        )
        .unwrap();
    }
    svg.push_str("</g>");
    for point in endpoints.rows() {
        write!(svg, r#"<rect x="{}" y="{}" width="13" height="13" fill="white" stroke="{INK}" stroke-width="2.6"/>"#, SIZE*point[0]-6.5, SIZE*(1.-point[1])-6.5).unwrap();
    }
}

/// Show the active limit on the left and the smallest touching square on the right.
fn tradeoffs_svg(
    endpoints: &Array2<f64>,
    limited: [f64; 2],
    cap: f64,
    balanced: [f64; 2],
    side: f64,
) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(item_color(0), 0.8));
    let purple = hex(item_color(3));
    let title = "Two ways to choose a tradeoff on the ZDT1 front";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="960" height="650" viewBox="0 0 960 650">
<title>{title}</title>
<desc>The epsilon constraint selects ({:.2}, {:.2}). Equal Chebyshev weights select ({:.3}, {:.3}). Both points lie on the same reference front.</desc>
<rect width="960" height="650" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{INK}" font-size="18">
<text x="480" y="36" font-size="27">{title}</text>
<text x="480" y="68" fill="#465971">The dark curve is the reference front. Open squares mark the individual minima.</text>
<g transform="translate(90 145)">"##,
        limited[0], limited[1], balanced[0], balanced[1]
    );

    // The part of the curve below the limit starts at u = 1 - cap.
    let x = SIZE * limited[0];
    let y = SIZE * (1. - cap);
    write!(
        svg,
        r##"<path d="M{x} {y}Q{y} {} 340 340V{y}Z" fill="#d9ecf8"/>"##,
        (SIZE + y) / 2.
    )
    .unwrap();
    front_axes(&mut svg, endpoints);
    write!(svg, r#"<g fill="{blue}">
<text x="170" y="-28" font-size="22">Epsilon constraint</text>
<path d="M0 {y}H{x}" stroke="{blue}" stroke-width="2.2" stroke-dasharray="8 5"/>
<path d="M340 {y}H{}" stroke="{blue}" stroke-width="3"/>
<path transform="translate({} {y})" d="M0 0L17 -7V7Z"/>
<text x="222" y="151" font-size="17">Second objective at most {cap:.2}</text>
<text x="250" y="215">Attainable and<tspan x="250" dy="22">within the limit</tspan></text>
<text x="118" y="65" font-size="21">({:.2}, {:.2})</text>
<path d="M112 75L{} {}" stroke="{blue}" stroke-width="1.7"/>
<circle cx="{x}" cy="{y}" r="10" stroke="white" stroke-width="2"/>
</g>
<text x="170" y="450">Move left along the limit to find<tspan x="170" dy="25">the smallest attainable first objective.</tspan></text>
</g>
<g transform="translate(570 145)">"#, x+29., x+14., limited[0], limited[1], x+8., y-12.).unwrap();

    front_axes(&mut svg, endpoints);
    let edge = SIZE * side;
    let x = SIZE * balanced[0];
    let y = SIZE * (1. - balanced[1]);
    write!(svg, r##"<g fill="{purple}">
<text x="170" y="-28" font-size="22">Chebyshev with equal weights</text>
<rect x="0" y="{}" width="{edge}" height="{edge}" fill="#fbe4f0" stroke="{purple}" stroke-width="2.5"/>
<path d="M0 340L{} {}" stroke="{purple}" stroke-width="3"/>
<path transform="translate({} {}) rotate(-45)" d="M0 0L-17 -7V7Z"/>
<text x="245" y="147">Minimize the larger<tspan x="245" dy="23">of the two objectives</tspan></text>
<text x="176" y="65" font-size="21">({:.3}, {:.3})</text>
<path d="M173 75L{} {}" stroke="{purple}" stroke-width="1.7"/>
<path transform="translate({x} {y})" d="M0 -13L13 0L0 13L-13 0Z" stroke="white" stroke-width="2"/>
</g>
<circle cx="0" cy="340" r="5.5"/>
<text x="54" y="330" font-size="17">Ideal</text>
<text x="170" y="450">Grow a square from the ideal point.<tspan x="170" dy="25">Stop when its corner touches the front.</tspan></text>
</g></g></svg>"##, SIZE-edge, x-23., y+23., x-12., y+12., balanced[0], balanced[1], x+5., y-15.).unwrap();
    SvgPlot {
        svg,
        plotted: 6,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
