//! See why normal boundary intersection can return a dominated design.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin normal_boundary_intersection`.
//! A plain run saves the console output and a figure under `RESULTS` and opens the figure index.
//! Use `--no-show` to keep it closed. Use `--no-save` to check the solve without writing files.
//!
//! Minimize x + p and 1 − x + p on the unit interval. Both objectives include the penalty
//! p = 3 x (1 − x). Minimizing each objective separately gives an endpoint of the payoff
//! segment. Equal weights select its midpoint M.
//!
//! Normal boundary intersection maximizes a signed step t along a line through M.
//! Here the quasi-normal direction (−1, −1) points toward the ideal point. It is
//! perpendicular to the segment because the two payoff columns have equal ranges.
//! The line requires equal objectives. Their difference is 2 x − 1, so only x = 0.5
//! works. Reaching that intersection requires a negative step.
//!
//! Both endpoints improve both objectives at the intersection. The driver keeps the
//! local result but excludes it from the archive. See [`designopt_point::normal_boundary_intersection`].

//!
//! The local solve minimizes -t. The objectives view follows both raw costs at each step.
//! Try four partitions. Which intersections survive the dominance check?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::scalarized_pareto_front::{
    ScalarizationMethod, ScalarizedParetoFrontOptions, VectorProblem, scalarized_pareto_front,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1, Axis, array};

/// Add a common penalty to the two opposing linear objectives.
fn objectives(x: f64) -> Array1<f64> {
    let penalty = 3.0 * x * (1.0 - x);
    array![x + penalty, 1.0 - x + penalty]
}

/// Solve three line problems and check the midpoint result against both archived endpoints.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect a dominated intersection on a line through the payoff midpoint.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut model = |x: ArrayView1<'_, f64>| Ok(objectives(x[0]));
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem = VectorProblem::new(&mut model, bounds, array![0.5].view());
    let options = ScalarizedParetoFrontOptions {
        method: ScalarizationMethod::NormalBoundaryIntersection,
        partitions: 2,
        ..Default::default()
    };
    let front = scalarized_pareto_front(&mut problem, &options, None)?;
    if front.status != OptimizationStatus::EvaluationsCompleted {
        return Err(DesignOptError::Numerical(front.message));
    }

    let (index, midpoint, direction) = explain_steps(&out, &options, &front)?;
    let middle = &front.subproblems[index];

    if out.folder().is_some() {
        let side = designopt_examples::PANEL_SIZE[0] / 2;
        let front = designopt_plotting::pareto_archive_svg(
            &designopt_plotting::ParetoArchiveData {
                pareto_designs: front.pareto_designs.view(),
                pareto_objectives: front.pareto_objectives.view(),
                final_population_objectives: None,
                lower_bounds: &[0.],
                upper_bounds: &[1.],
            },
            &Default::default(),
            &designopt_plotting::FigureOptions {
                width: side,
                height: side,
                ..Default::default()
            },
        )?;
        out.write_svg("front.svg", &front)?;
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

    let limits = PointBounds::new(array![0., f64::NEG_INFINITY], array![1., f64::INFINITY])?;
    use designopt_point::constrained::{
        ConstraintResiduals, ConstraintTolerances, DEFAULT_CONSTRAINT_TOLERANCE,
    };
    // At the midpoint, each objective must equal 0.5 - t.
    designopt_examples::gradient_views::show_constrained(
        &out,
        "Normal boundary intersection",
        local,
        scalar.initial_point.view(),
        &limits,
        |x| -x[1],
        |x| ConstraintResiduals::new(array![], objectives(x[0]) - (&midpoint + &direction * x[1])),
        &ConstraintTolerances::uniform(0, 2, DEFAULT_CONSTRAINT_TOLERANCE)?,
    )?;

    if out.folder().is_some() {
        let raw = ndarray::Array2::from_shape_fn((path.points.nrows(), 2), |(i, j)| {
            objectives(path.points[[i, 0]])[j]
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
    options: &ScalarizedParetoFrontOptions,
    front: &designopt_point::scalarized_pareto_front::ScalarizedParetoFrontResult,
) -> Result<(usize, ndarray::Array1<f64>, ndarray::Array1<f64>)> {
    let (index, middle) = front
        .subproblems
        .iter()
        .enumerate()
        .find(|(_, row)| row.method == Some(options.method) && row.parameters == array![0.5, 0.5])
        .ok_or_else(|| DesignOptError::Numerical("Missing midpoint solve.".into()))?;
    let (Some(hit), Some(ideal)) = (&middle.objectives, &front.ideal) else {
        return Err(DesignOptError::Numerical(
            "Missing intersection or payoff data.".into(),
        ));
    };
    let table = &front.payoff_table;
    let a = table.row(0);
    let b = table.row(1);
    let midpoint = middle.parameters.dot(table);
    let direction = -(table - ideal).sum_axis(Axis(0));
    let x = middle.result.point[0];
    let t = middle.result.point[1];
    let on_line = &midpoint + &direction * t;
    let close = |u: f64, v: f64| (u - v).abs() <= 1e-6;
    let endpoints = [a, b].iter().all(|endpoint| {
        front
            .pareto_objectives
            .rows()
            .into_iter()
            .any(|row| row == *endpoint)
            && endpoint.iter().zip(hit).all(|(value, other)| value < other)
    });
    if !(endpoints
        && front.pareto_objectives.nrows() == 2
        && middle.dominated_by_archive
        && !front.archive_indices.contains(&index)
        && close(a[0], 0.)
        && close(a[1], 1.)
        && close(b[0], 1.)
        && close(b[1], 0.)
        && direction.iter().all(|&d| close(d, -1.))
        && close(direction.dot(&(&b - &a)), 0.)
        && close(x, 0.5)
        && close(t, -0.75)
        && hit.iter().zip(on_line).all(|(&f, target)| close(f, target))
        && hit
            .iter()
            .zip(objectives(x))
            .all(|(&f, value)| close(f, value)))
    {
        return Err(DesignOptError::Numerical(
            "The midpoint intersection must lie on the normal and both archived endpoints must dominate it.".into()
        ));
    }
    say!(out, "The payoff endpoints are A = {a:.2} and B = {b:.2}.");
    say!(
        out,
        "The line through M = {midpoint:.2} meets the curve at x = {x:.2}."
    );
    say!(out, "The signed step t = {t:.2} gives C = {hit:.2}.");
    say!(out, "Both endpoints dominate C. The archive keeps A and B.");
    if out.folder().is_some() {
        out.write_svg(
            "normal_boundary_intersection.svg",
            &intersection_svg([a, b, hit.view()], midpoint.view(), t),
        )?;
    }
    Ok((index, midpoint, direction))
}

/// Show the line and the objective pairs on the same scale along both axes.
fn intersection_svg(
    points: [ArrayView1<'_, f64>; 3],
    midpoint: ArrayView1<'_, f64>,
    t: f64,
) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#465971";
    let blue = "#006795";
    let purple = "#742a7b";
    let orange = "#a63e14";
    let x = |v: f64| 110.0 + 328.0 * v;
    let y = |v: f64| 602.0 - 328.0 * v;
    let title = "A boundary point can be dominated";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="720" viewBox="0 0 1080 720">
<title>{title}</title>
<desc>The line through the payoff midpoint M meets the feasible curve only at C. The archive excludes C because each endpoint improves both objectives.</desc>
<rect width="1080" height="720" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="540" y="46" font-size="30">{title}</text>
<text x="540" y="84" fill="{gray}">Normal boundary intersection searches one line at a time. Lower values are better for both objectives.</text>
<text x="350" y="675" font-size="20">First objective f<tspan dy="4" font-size="14">1</tspan></text>
<text transform="translate(27 368) rotate(-90)" font-size="20">Second objective f<tspan dy="4" font-size="14">2</tspan></text>
<g fill="{gray}" font-size="16">"##
    );
    for tick in [0.0, 0.5, 1.0, 1.25] {
        let (u, v) = (x(tick), y(tick));
        write!(
            svg,
            r##"<path d="M{u} 114V622M90 {v}H598" stroke="#dce3eb" stroke-width="1.2"/>
<text x="{u}" y="643">{tick:.2}</text>
<text x="82" y="{}" text-anchor="end">{tick:.2}</text>"##,
            v + 5.0
        )
        .unwrap();
    }
    write!(
        svg,
        r#"</g><polyline fill="none" stroke="{ink}" stroke-width="3.6" points=""#
    )
    .unwrap();
    for i in 0..=400 {
        let row = objectives(f64::from(i) / 400.0);
        write!(svg, "{:.2},{:.2} ", x(row[0]), y(row[1])).unwrap();
    }
    let label = objectives(0.13);
    let [a, b, c] = points;
    let (mx, my) = (x(midpoint[0]), y(midpoint[1]));
    let step = format!("{t:.2}").replace('-', "−");
    write!(
        svg,
        r#""/>
<text x="182" y="148">Feasible curve</text>
<path d="M201 156L{} {}" stroke="{ink}" stroke-width="1.7"/>
<path d="M{} {}L{} {}" stroke="{blue}" stroke-width="2.8"/>
<text transform="translate(200 333) rotate(45)" fill="{blue}">Payoff segment</text>
<path d="M{mx} {my}L{} {}" stroke="{purple}" stroke-width="2.8" stroke-dasharray="10 6" stroke-dashoffset="3"/>
<g transform="translate({mx} {my})">
<path d="M-16 -16L0 -32L16 -16" stroke="{gray}" stroke-width="1.7" fill="none"/>
<path d="M0 0L-146 146" stroke="{purple}" stroke-width="2.8"/>
<path d="M-148 148L-141 130L-130 141Z" fill="{purple}"/>
<circle r="7" stroke="{purple}" stroke-width="2.8" fill="white"/>
<text x="14" y="44" fill="{purple}" font-size="20">M</text>
</g>
<g fill="{purple}">
<text transform="translate(186 569) rotate(-45)">Larger t</text>
<text transform="translate(372 303) rotate(-45)">Normal through M</text>
<text transform="translate(394 359) rotate(-45)">C at t <tspan stroke="{purple}" stroke-width="0.5">=</tspan> {step}</text>
</g>
<g text-anchor="start">
<text x="640" y="159" fill="{blue}" font-size="22">1. Join the individual minima</text>
<text x="640" y="202">A minimizes f<tspan dy="4" font-size="14">1</tspan><tspan dy="-4">. B minimizes</tspan> f<tspan dy="4" font-size="14">2</tspan><tspan dy="-4">.</tspan></text>
<text x="640" y="230">Equal weights give M = ({:.2}, {:.2}).</text>
<text x="640" y="292" fill="{purple}" font-size="22">2. Maximize t on the line</text>
<text x="640" y="335">(f<tspan dy="4" font-size="14">1</tspan><tspan dy="-4">, f</tspan><tspan dy="4" font-size="14">2</tspan><tspan dy="-4">) = M + t (−1, −1)</tspan></text>
<text x="640" y="363">Here the line is perpendicular to AB.</text>
<text x="640" y="391">Only C lies on the line and curve. Max t = {step}.</text>
<text x="640" y="454" font-size="22">3. Compare the objective pairs</text>
<text x="640" y="666" fill="{orange}">A and B each dominate C. Both objectives are lower.</text>
</g>
<g fill="{gray}">
<text x="663" y="500">Point</text>
<text x="763" y="500">f<tspan dy="4" font-size="14">1</tspan></text>
<text x="853" y="500">f<tspan dy="4" font-size="14">2</tspan></text>
<text x="958" y="500">Pareto archive</text>
</g>"#,
        x(label[0]), y(label[1]),
        x(a[0]), y(a[1]), x(b[0]), y(b[1]),
        x(c[0]), y(c[1]), midpoint[0], midpoint[1]
    ).unwrap();
    for (i, (name, pair)) in ["A", "B", "C"].into_iter().zip(points).enumerate() {
        let (u, v) = (x(pair[0]), y(pair[1]));
        let (color, marker, decision) = if name == "C" {
            (
                orange,
                r#"<rect x="-15" y="-15" width="30" height="30"/>"#,
                "Excluded",
            )
        } else {
            (blue, r#"<circle r="15"/>"#, "Kept")
        };
        let baseline = 536 + 37 * i;
        write!(
            svg,
            r#"<g transform="translate({u} {v})" fill="{color}" stroke="white" stroke-width="2">
{marker}<text y="6" fill="white" stroke="none">{name}</text></g>
<g transform="translate(0 {baseline})">
<text x="663" fill="{color}">{name}</text>
<text x="763">{:.2}</text>
<text x="853">{:.2}</text>
<text x="958" fill="{color}">{decision}</text>
</g>"#,
            pair[0], pair[1]
        )
        .unwrap();
    }
    svg.push_str("</g></svg>");
    SvgPlot {
        svg,
        plotted: points.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
