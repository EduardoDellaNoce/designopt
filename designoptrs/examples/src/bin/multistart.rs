//! See which samples launch a local search in the first multistart batch.
//!
//! The Branin function has three equal minima in this box. Each policy sees the
//! same nine samples. Each path joins its start and the best vertex after each
//! Nelder-Mead iteration. Several paths can end at the same minimum. Open
//! diamonds mark known minima that no run reached in this batch.
//!
//! Multi-level single linkage skips a sample if a lower-cost sample lies within
//! the critical distance. Here `sigma = 0.8` separates the three groups. The
//! circle shows the test around the best sample. Later batches can release
//! skipped samples as the critical distance shrinks.
//!
//! Scatter search starts at the best sample in this batch. Later batches
//! combine reference points and apply merit and distance filters. The comparison
//! stops before the policies generate different samples. No policy certifies
//! global optimality. A four-batch linkage run follows. See [`designopt_point::multistart`] for the selection rules.
//!
//! Compare the starts in the later batches. Which skipped samples return?
//! Run `cargo run -p designopt-examples --bin multistart` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::PI;
use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{
    RunOptions,
    gradient_views::{recorded_path, show_path},
    population_views::check_best,
    say,
};
use designopt_plotting::style::FONT_FAMILY;
use designopt_plotting::{FieldLimits, SvgPlot, contours_2d};
use designopt_point::benchmarks::branin;
use designopt_point::multistart::{
    MultistartOptions, MultistartResult, StartSelection, multistart,
};
use designopt_point::workflow::{PointProblem, SolverDetails};
use designopt_point::{PointBounds, RowBatchObjective};
use ndarray::{Array1, Array2, ArrayView1, array};

const MINIMA: [[f64; 2]; 3] = [[-PI, 12.275], [PI, 2.275], [3.0 * PI, 2.475]];

const POLICIES: [&str; 3] = [
    "All samples",
    "Multi-level single linkage",
    "Scatter search",
];

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare three multistart selection rules on the Branin function.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let samples = array![
        [-4.2, 9.3],
        [-1.3, 13.7],
        [-2.2, 10.2],
        [1.0, 2.4],
        [3.3, 4.0],
        [5.1, 1.7],
        [7.6, 2.8],
        [8.0, 1.2],
        [8.8, 4.7],
    ];
    let mut objective = RowBatchObjective::new(branin);
    let bounds = PointBounds::new(array![-5.0, 0.0], array![10.0, 15.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, samples.row(0));
    problem.initial_design = samples.clone();
    let mut solve = |start_selection, max_iterations| {
        let options = MultistartOptions {
            start_selection,
            batch_size: samples.nrows(),
            max_iterations,
            sigma: 0.8,
            candidate_tolerance: 1e-4,
            seed: 3,
            ..Default::default()
        };
        multistart(&mut problem, &options, None)
    };
    let results = [
        solve(StartSelection::All, 1)?,
        solve(StartSelection::Mlsl, 1)?,
        solve(StartSelection::ScatterSearch, 1)?,
    ];
    let best = check(&samples, &results)?;
    for (name, result) in POLICIES.iter().zip(&results) {
        say!(
            out,
            "{name} used {} and {} objective rows to reach {}.",
            starts(result),
            result.counts.objective,
            coverage(result)
        );
    }
    let distance = results[1].history[0]
        .critical_distance
        .expect("checked distance");
    say!(
        out,
        "A lower-cost sample within {distance:.2} units blocks a start under multi-level single linkage."
    );
    if out.folder().is_some() {
        out.write_svg("multistart.svg", &comparison(&results, best)?)?;
    }
    let result = solve(StartSelection::Mlsl, 4)?;
    if result.status != designopt_point::OptimizationStatus::MaxIterations || result.success {
        return Err(DesignOptError::Numerical(result.message));
    }
    explain_steps(&out, &result)?;

    let evaluate = |x: ArrayView1<'_, f64>| {
        (x[1] - 5.1 * x[0].powi(2) / (4. * PI.powi(2)) + 5. * x[0] / PI - 6.).powi(2)
            + 10. * (1. - 1. / (8. * PI)) * x[0].cos()
            + 10.
    };
    check_best(
        &out,
        result.point.view(),
        result.objective_value,
        evaluate,
        10. / (8. * PI),
    )?;
    say!(
        out,
        "Stop {} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    let history = recorded_path(
        result.initial_point.view(),
        result.initial_objective_value,
        result
            .history
            .iter()
            .map(|row| (row.iteration, row.point.view(), row.objective_value)),
    );
    show_path(&out, "Multistart", &history, &problem.bounds, evaluate, &[])?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput, result: &MultistartResult) -> Result<()> {
    for batch in &result.history {
        say!(
            out,
            "Linkage batch {} starts {} local searches.",
            batch.iteration,
            batch.starts.nrows()
        );
    }
    Ok(())
}

fn starts(result: &MultistartResult) -> String {
    match result.local_runs.len() {
        1 => "1 start".into(),
        n => format!("{n} starts"),
    }
}

fn coverage(result: &MultistartResult) -> String {
    match result.candidates().len() {
        1 => "1 minimum".into(),
        n => format!("{n} minima"),
    }
}

fn minimum_index(point: &Array1<f64>) -> Option<usize> {
    MINIMA
        .iter()
        .position(|[x, y]| (point[0] - x).hypot(point[1] - y) < 1e-4)
}

/// Check the screening decisions, the highlighted circle and the known minima.
fn check(samples: &Array2<f64>, results: &[MultistartResult; 3]) -> Result<usize> {
    let costs = branin(samples.view())?;
    let best = (0..costs.len())
        .min_by(|&a, &b| costs[a].total_cmp(&costs[b]))
        .unwrap();
    let radius = results[1]
        .history
        .first()
        .and_then(|step| step.critical_distance)
        .ok_or_else(|| DesignOptError::Numerical("Missing linkage distance.".into()))?;
    let nearby = |i: usize, j: usize| {
        (samples[[i, 0]] - samples[[j, 0]]).hypot(samples[[i, 1]] - samples[[j, 1]]) <= radius
    };
    let blocked = |i| (0..costs.len()).any(|j| costs[j] < costs[i] && nearby(i, j));
    if (0..costs.len())
        .filter(|&i| nearby(i, best) && costs[best] < costs[i])
        .count()
        != 2
    {
        return Err(DesignOptError::Numerical(
            "The center must block two samples in the circle.".into(),
        ));
    }
    for (policy, result) in results.iter().enumerate() {
        let [step] = result.history.as_slice() else {
            return Err(DesignOptError::Numerical(result.message.clone()));
        };
        if step.samples != *samples
            || step.starts.nrows() != result.local_runs.len()
            || result.local_runs.len() != [9, 3, 1][policy]
        {
            return Err(DesignOptError::Numerical(
                "The batch differs from the supplied samples or runs.".into(),
            ));
        }
        for (i, sample) in samples.outer_iter().enumerate() {
            let expected = match policy {
                0 => true,
                1 => !blocked(i),
                _ => i == best,
            };
            if step.starts.outer_iter().any(|point| point == sample) != expected {
                return Err(DesignOptError::Numerical(
                    "A start disagrees with its selection rule.".into(),
                ));
            }
        }
        let mut reached = [false; 3];
        for (start, local) in step.starts.outer_iter().zip(&result.local_runs) {
            let Some(index) = minimum_index(&local.result.point) else {
                return Err(DesignOptError::Numerical(
                    "A local run missed the known Branin minima.".into(),
                ));
            };
            if start != local.start || !local.result.success {
                return Err(DesignOptError::Numerical(
                    "A selected start lacks a successful local run.".into(),
                ));
            }
            reached[index] = true;
        }
        if reached.iter().filter(|&&hit| hit).count() != result.candidates().len()
            || result.candidates().len() != [3, 3, 1][policy]
        {
            return Err(DesignOptError::Numerical(
                "The distinct endpoints do not match the expected coverage.".into(),
            ));
        }
    }
    Ok(best)
}

// Equal scales keep a distance in the design space circular on the page.
const SCALE: f64 = 340.0 / 15.0;

fn x(value: f64) -> f64 {
    SCALE * (value + 5.0)
}

fn y(value: f64) -> f64 {
    SCALE * (15.0 - value)
}

/// Sample the objective only for the background. These rows do not enter the solver counts.
fn contour_path() -> Result<String> {
    let ys: Vec<_> = (0..=150).map(|i| f64::from(i) / 10.0).collect();
    let xs: Vec<_> = ys.iter().map(|v| v - 5.0).collect();
    let n = xs.len();
    let grid = Array2::from_shape_fn(
        (n * n, 2),
        |(i, column)| {
            if column == 0 { xs[i % n] } else { ys[i / n] }
        },
    );
    let values = branin(grid.view())?;
    let field = Array2::from_shape_fn((n, n), |(i, j)| values[i * n + j]);
    let levels = [2.0, 6.0, 12.0, 21.0, 33.0, 50.0, 75.0, 110.0, 160.0, 230.0];
    let contours = contours_2d(&xs, &ys, field.view(), &levels, &FieldLimits::default())?;
    let mut path = String::new();
    for segment in contours.segments {
        let [[a, b], [c, d]] = segment.points;
        write!(path, "M{:.2} {:.2}L{:.2} {:.2}", x(a), y(b), x(c), y(d)).unwrap();
    }
    Ok(path)
}

/// Compare each policy on the same coordinate grid and cost contours.
fn comparison(results: &[MultistartResult; 3], best: usize) -> Result<SvgPlot> {
    let title = "Three starts reach the same Branin minima as nine";
    let contours = contour_path()?;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1200" height="820" viewBox="0 0 1200 820">
<title>{title}</title>
<desc>Nine samples start nine local searches without screening. Multi-level single linkage selects three and finds all three minima. Scatter search starts once in the first batch.</desc>
<defs>
<path id="contours" d="{contours}" fill="none" stroke="#a8b8c9" stroke-linecap="round" stroke-width="1.25"/>
<circle id="start" r="7" stroke="white" stroke-width="1.8" fill="#206294"/>
<path id="endpoint" d="M0 -9L9 0L0 9L-9 0Z" fill="#942062" stroke="white" stroke-width="2.3"/>
<path id="missed" d="M0 -7L7 0L0 7L-7 0Z" fill="white" stroke="#942062" stroke-width="2.4"/>
<g id="skipped">
<path d="M-6 -6L6 6M6 -6L-6 6" stroke="white" stroke-width="5.4"/>
<path d="M-6 -6L6 6M6 -6L-6 6" stroke="#646f7c" stroke-width="3"/>
</g></defs>
<rect width="1200" height="820" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="#42566e" font-size="18">
<text x="600" y="40" fill="#12283d" font-size="30">{title}</text>
<text x="600" y="76" font-size="20">Each policy sees the same nine samples in its first batch. Gray contours connect points of equal cost.</text>
<g text-anchor="start" fill="#12283d" font-size="20">
<use xlink:href="#start" x="125" y="113"/><text x="143" y="119">Local start</text>
<use xlink:href="#skipped" x="288" y="113"/><text x="306" y="119">Skipped sample</text>
<path d="M495 113h35" stroke="#206294" stroke-width="2.25" opacity="0.8"/><text x="539" y="119">Nelder-Mead path</text>
<use xlink:href="#endpoint" x="752" y="113"/><text x="770" y="119">Minimum reached</text>
<use xlink:href="#missed" x="974" y="113"/><text x="992" y="119">Missed minimum</text>
</g>
<text x="16" y="370" font-style="italic">y</text>"##
    );
    let notes: [&[&str]; 3] = [
        &[
            "Every sample starts a run.",
            "Several paths meet at each",
            "of the three minima.",
        ],
        &[
            "The center costs less than both",
            "crosses inside the circle, so",
            "neither cross starts a run.",
        ],
        &[
            "Only the best sample starts a run.",
            "Scatter search misses two",
            "minima in this first batch.",
        ],
    ];
    for (i, result) in results.iter().enumerate() {
        let step = &result.history[0];
        write!(
            svg,
            r##"<g transform="translate({} 194)">
<text x="170" y="-24" fill="#12283d" font-size="22">{}</text>
<use xlink:href="#contours"/>
<rect width="340" height="340" stroke="#b8c5d0" fill="none"/>
<g font-size="17">"##,
            70 + 382 * i,
            POLICIES[i]
        )
        .unwrap();
        svg.push_str(r##"<text x="0" y="366"><tspan stroke="#42566e" stroke-width="0.65">−</tspan>5</text>"##);
        for tick in [0, 5, 10] {
            write!(
                svg,
                r#"<text x="{}" y="366">{tick}</text>"#,
                x(f64::from(tick))
            )
            .unwrap();
        }
        if i == 0 {
            for tick in [0, 5, 10, 15] {
                write!(
                    svg,
                    r#"<text x="-12" text-anchor="end" y="{}">{tick}</text>"#,
                    y(f64::from(tick)) + 6.0
                )
                .unwrap();
            }
        }
        svg.push_str(r#"</g><text x="170" y="392" font-style="italic">x</text>"#);
        if let Some(distance) = step.critical_distance {
            let cx = x(step.samples[[best, 0]]);
            let cy = y(step.samples[[best, 1]]);
            let radius = SCALE * distance;
            write!(svg, r##"<circle cx="{cx}" cy="{cy}" r="{radius}" fill="#206294" fill-opacity="0.08" stroke="#206294" stroke-width="2" stroke-dasharray="7 5"/>
<path d="M222 114L{cx} {}" stroke="#206294" stroke-width="1.6"/>
<g fill="#206294" stroke="white" stroke-width="5" paint-order="stroke">
<rect x="142" y="57" width="160" height="26" fill="white" stroke="none"/>
<rect x="199" y="83" width="51" height="27" fill="white" stroke="none"/>
<text x="222" y="77">Critical distance</text><text x="222" y="105">{distance:.2}</text></g>"##, cy - radius).unwrap();
        }

        for local in &result.local_runs {
            let SolverDetails::NelderMead(details) = &local.result.details else {
                return Err(DesignOptError::Numerical(
                    "Missing Nelder-Mead path.".into(),
                ));
            };
            write!(svg, r##"<polyline fill="none" stroke="#206294" stroke-width="2.25" stroke-linejoin="round" opacity="0.8" points="{:.2},{:.2}"##, x(local.start[0]), y(local.start[1])).unwrap();
            for record in &details.history {
                write!(svg, " {:.2},{:.2}", x(record.point[0]), y(record.point[1])).unwrap();
            }
            svg.push_str(r#""/>"#);
        }
        for sample in step.samples.outer_iter() {
            let marker = if step.starts.outer_iter().any(|point| point == sample) {
                "start"
            } else {
                "skipped"
            };
            write!(
                svg,
                r##"<use xlink:href="#{marker}" x="{}" y="{}"/>"##,
                x(sample[0]),
                y(sample[1])
            )
            .unwrap();
        }
        for endpoint in result.candidates() {
            let point = &endpoint.result.point;
            write!(
                svg,
                r##"<use xlink:href="#endpoint" x="{}" y="{}"/>"##,
                x(point[0]),
                y(point[1])
            )
            .unwrap();
        }
        for (index, [a, b]) in MINIMA.into_iter().enumerate() {
            let reached = result
                .candidates()
                .any(|local| minimum_index(&local.result.point) == Some(index));
            if !reached {
                write!(
                    svg,
                    r##"<use xlink:href="#missed" x="{}" y="{}"/>"##,
                    x(a),
                    y(b)
                )
                .unwrap();
            }
        }
        write!(
            svg,
            r##"<text x="170" y="438" fill="#12283d" font-size="22" font-weight="bold">{} → {}</text>
<text x="170" y="469" fill="#12283d" font-size="20">{} objective evaluations</text>"##,
            starts(result),
            coverage(result),
            result.counts.objective
        )
        .unwrap();
        for (line, note) in notes[i].iter().enumerate() {
            write!(
                svg,
                r#"<text x="170" y="{}" font-size="20">{note}</text>"#,
                510 + 28 * line
            )
            .unwrap();
        }
        svg.push_str("</g>");
    }
    svg.push_str("</g></svg>");
    Ok(SvgPlot {
        svg,
        plotted: results.iter().map(|r| r.local_runs.len()).sum(),
        skipped: 0,
        hidden_back_faces: 0,
    })
}
