//! See how dividing rectangles (DIRECT) balances refinement and exploration.
//!
//! The objective is the distance to (0.54, 0.48) in a unit square. Each rectangle
//! has one sample at its center. Its value f measures the distance to the target.
//! The distance d from that center to a corner measures room to explore.
//!
//! Before the third update, plot each pair (d, f). Slide a line of slope K up
//! from below the points. Its intercept at first contact gives the smallest
//! prediction f − K d. Varying K traces the lower hull for positive slopes. DIRECT
//! also requires enough predicted improvement over the best value so far.
//!
//! The three slopes illustrate why DIRECT divides three rectangles in one update.
//! The solver considers all positive slopes without a slope input. The iteration
//! limit ends this run without a global certificate. See
//! [`designopt_point::dividing_rectangles`] for the selection and stopping rules.
//!
//! Inspect the next update. Does a wide rectangle still qualify for division?
//! Run `cargo run -p designopt-examples --bin dividing_rectangles` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{
    RunOptions,
    gradient_views::{recorded_path, show_path},
    population_views::check_best,
    say,
};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::dividing_rectangles::{
    DividingRectanglesOptions, DividingRectanglesResult, dividing_rectangles,
};
use designopt_point::workflow::PointProblem;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

const SLOPES: [f64; 3] = [0.1, 0.6, 1.2];

/// Run three updates and inspect the decision before the third set of cuts.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("See why DIRECT divides three rectangles in one update.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut distance = |p: ArrayView1<'_, f64>| Ok((p[0] - 0.54).hypot(p[1] - 0.48));
    let mut problem = PointProblem::new(
        &mut distance,
        PointBounds::new(array![0., 0.], array![1., 1.])?,
        array![0.5, 0.5].view(),
    );
    let options = DividingRectanglesOptions {
        max_iterations: 18,
        retain_trials: true,
        ..Default::default()
    };
    let result = dividing_rectangles(&mut problem, &options, None)?;
    if result.status != OptimizationStatus::MaxIterations || result.history.len() < 3 {
        return Err(DesignOptError::Numerical(result.message));
    }
    explain_steps(&out, &options, &result)?;

    let evaluate = |x: ArrayView1<'_, f64>| (x[0] - 0.54).hypot(x[1] - 0.48);
    check_best(
        &out,
        result.point.view(),
        result.objective_value,
        evaluate,
        0.,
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
    show_path(
        &out,
        "Dividing rectangles",
        &history,
        &problem.bounds,
        evaluate,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    options: &DividingRectanglesOptions,
    result: &DividingRectanglesResult,
) -> Result<()> {
    let cells = partition(result)?;
    let selected = selection(&cells, result, options.epsilon)?;
    for (i, &index) in selected.iter().enumerate() {
        let c = cells[index];
        say!(
            out,
            "Rectangle {} at ({:.3}, {:.3}) has f = {:.3} and d = {:.3}. It minimizes f - K d for K = {}.",
            i + 1,
            c.x,
            c.y,
            c.value,
            c.size(),
            SLOPES[i]
        );
    }
    say!(
        out,
        "The iteration limit stops the search. The best sampled distance is {:.4e}.",
        result.objective_value.expect("three complete updates")
    );
    if out.folder().is_some() {
        out.write_svg("dividing_rectangles.svg", &selection_svg(&cells, selected))?;
    }
    Ok(())
}

/// A rectangle with its measured center value.
#[derive(Clone, Copy)]
struct Cell {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    value: f64,
}

impl Cell {
    fn size(self) -> f64 {
        self.width.hypot(self.height) / 2.0
    }

    fn prediction(self, slope: f64) -> f64 {
        self.value - slope * self.size()
    }

    fn contains(self, point: ArrayView1<'_, f64>) -> bool {
        (point[0] - self.x).abs() < self.width / 2.0
            && (point[1] - self.y).abs() < self.height / 2.0
    }
}

/// Match the diagram to all samples from the first two updates and the initial center.
fn partition(result: &DividingRectanglesResult) -> Result<Vec<Cell>> {
    let mut observations = vec![(
        result.initial_point.view(),
        result.initial_objective_value.expect("observed center"),
    )];
    for update in &result.history[..2] {
        let points = update.trial_points.as_ref().expect("retained samples");
        let values = update.trial_objectives.as_ref().expect("retained values");
        observations.extend(points.rows().into_iter().zip(values.iter().copied()));
    }
    // Give each lower-left corner, width and height in ninths of the unit length.
    let boxes = [
        [0, 0, 3, 9],
        [3, 0, 3, 3],
        [3, 3, 1, 3],
        [4, 3, 1, 1],
        [4, 4, 1, 1],
        [4, 5, 1, 1],
        [5, 3, 1, 3],
        [3, 6, 3, 3],
        [6, 0, 3, 3],
        [6, 3, 3, 3],
        [6, 6, 3, 3],
    ];
    let mut coverage = [[0; 9]; 9];
    let mut cells = Vec::new();
    for [left, bottom, w, h] in boxes {
        for row in &mut coverage[bottom..bottom + h] {
            for count in &mut row[left..left + w] {
                *count += 1;
            }
        }
        let x = (2 * left + w) as f64 / 18.;
        let y = (2 * bottom + h) as f64 / 18.;
        let Some(index) = observations
            .iter()
            .position(|(p, _)| (p[0] - x).abs() < 1e-12 && (p[1] - y).abs() < 1e-12)
        else {
            return Err(DesignOptError::Numerical(
                "Each rectangle must have an observed center.".into(),
            ));
        };
        let (_, value) = observations.swap_remove(index);
        cells.push(Cell {
            x,
            y,
            width: w as f64 / 9.,
            height: h as f64 / 9.,
            value,
        });
    }
    if coverage != [[1; 9]; 9] || !observations.is_empty() {
        return Err(DesignOptError::Numerical(
            "The rectangles must tile the square with one sample each.".into(),
        ));
    }
    Ok(cells)
}

/// Check each illustrated slope against the selection and the next probes.
fn selection(
    cells: &[Cell],
    result: &DividingRectanglesResult,
    epsilon: f64,
) -> Result<[usize; 3]> {
    let third = &result.history[2];
    let centers = &third.potentially_optimal_centers;
    let sizes = &third.potentially_optimal_sizes;
    let probes = third.trial_points.as_ref().expect("retained probes");
    let best = result.history[1].objective_value;
    let mut selected = [0; 3];
    let mut visited = 0;
    for (k, slope) in SLOPES.into_iter().enumerate() {
        let scores: Vec<_> = cells.iter().map(|c| c.prediction(slope)).collect();
        let (index, &score) = scores
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .expect("nonempty partition");
        let c = cells[index];
        let recorded = centers.rows().into_iter().zip(sizes).any(|(p, d)| {
            (p[0] - c.x).abs() < 1e-12
                && (p[1] - c.y).abs() < 1e-12
                && (*d - c.size()).abs() < 1e-12
        });
        let count = probes.rows().into_iter().filter(|p| c.contains(*p)).count();
        if !recorded
            || count == 0
            || score > best - epsilon * best.abs()
            || scores.iter().filter(|&&s| s == score).count() != 1
            || selected[..k].contains(&index)
        {
            return Err(DesignOptError::Numerical(
                "Each slope must select a distinct rectangle that DIRECT divides.".into(),
            ));
        }
        selected[k] = index;
        visited += count;
    }
    if sizes.len() != selected.len() || visited != probes.nrows() {
        return Err(DesignOptError::Numerical(
            "Only the three numbered rectangles may receive probes.".into(),
        ));
    }
    Ok(selected)
}

/// Link each selected rectangle to its point on the lower hull.
fn selection_svg(cells: &[Cell], selected: [usize; 3]) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#465971";
    let colors = ["#006795", "#a63e14", "#742a7b"];
    let fills = ["#c1e6f4", "#ffe4ca", "#f0dff2"];
    let title = "Why DIRECT splits three rectangles at once";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="736" viewBox="0 0 1100 736">
<title>{title}</title>
<desc>Numbered rectangles in a unit square match three points on the lower hull. A dashed line touches each point from below.</desc>
<rect width="1100" height="736" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="20">
<text x="550" y="39" font-size="30">{title}</text>
<text x="550" y="73" fill="{gray}">Small slopes <tspan font-style="italic">K</tspan> favor low values <tspan font-style="italic">f</tspan>. Larger slopes favor larger rectangles, where more remains unexplored.</text>
<text x="278" y="116" font-size="23">11 rectangles before iteration 3</text>
<text x="852" y="116" font-size="23">Three centers on the lower hull</text>
<text x="278" y="594" font-style="italic">x</text>
<text x="24" y="342" font-style="italic">y</text>
<text x="852" y="594">Size <tspan font-style="italic">d</tspan> (center to corner)</text>
<text transform="translate(559 336) rotate(-90)">Center value <tspan font-style="italic">f</tspan></text>
<g fill="{gray}" font-size="18">"##
    );
    let x = |p: f64| 80. + 396. * p;
    let y = |p: f64| 534. - 396. * p;
    let size = |d: f64| 635. + 435. * d / 0.58;
    let value = |f: f64| 138. + 396. * (0.50 - f) / 0.54;
    for tick in [0., 0.5, 1.] {
        write!(
            svg,
            r#"<text x="{}" y="563">{tick}</text>
<text x="65" y="{}" text-anchor="end">{tick}</text>"#,
            x(tick),
            y(tick) + 6.
        )
        .unwrap();
    }
    for i in 0..=5 {
        let tick = f64::from(i) / 10.;
        write!(
            svg,
            r##"<path d="M635 {}h435" stroke="#dce3eb" stroke-width="1.2"/>
<text x="618" y="{}" text-anchor="end">{tick:.1}</text>
<text x="{}" y="563">{tick:.1}</text>"##,
            value(tick),
            value(tick) + 6.,
            size(tick)
        )
        .unwrap();
    }
    svg.push_str("</g>");
    let draw_cell = |svg: &mut String, c: Cell, fill: &str, stroke: &str, width: f64| {
        write!(svg, r#"<rect x="{}" y="{}" width="{}" height="{}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>"#,
            x(c.x - c.width / 2.), y(c.y + c.height / 2.), 396. * c.width, 396. * c.height).unwrap();
    };
    for &c in cells {
        draw_cell(&mut svg, c, "#f9fbfd", "#8393a4", 1.5);
    }
    let chosen = selected.map(|i| cells[i]);
    for (i, &c) in chosen.iter().enumerate() {
        draw_cell(&mut svg, c, fills[i], colors[i], 2.7);
    }
    let wide = chosen[2];
    write!(
        svg,
        r#"<path d="M{} {}L{} {}" stroke="{}" stroke-dasharray="3 5" stroke-width="2.6"/>
<text x="159" y="229" font-size="26" font-style="italic" fill="{}">d</text>
<text x="947" y="167" fill="{gray}" font-size="18">Gray dots mark<tspan x="947" dy="23">other centers</tspan></text>"#,
        x(wide.x),
        y(wide.y),
        x(wide.x + wide.width / 2.),
        y(wide.y + wide.height / 2.),
        colors[2],
        colors[2]
    )
    .unwrap();
    let markers = |c: Cell| [(x(c.x), y(c.y)), (size(c.size()), value(c.value))];
    for (index, &c) in cells.iter().enumerate() {
        if !selected.contains(&index) {
            for (cx, cy) in markers(c) {
                write!(
                    svg,
                    r##"<circle cx="{cx}" cy="{cy}" r="5.2" fill="#67798f"/>"##
                )
                .unwrap();
            }
        }
    }
    write!(
        svg,
        r#"<polyline stroke="{ink}" stroke-width="3.3" fill="none" points=""#
    )
    .unwrap();
    for c in chosen {
        write!(svg, "{},{} ", size(c.size()), value(c.value)).unwrap();
    }
    let t = (0.34 - chosen[1].size()) / (wide.size() - chosen[1].size());
    let contact = value((1. - t) * chosen[1].value + t * wide.value);
    write!(
        svg,
        r#""/>
<text x="906" y="264">Lower hull</text>
<path d="M904 276L{} {contact}" stroke="{ink}" stroke-width="1.7"/>"#,
        size(0.34)
    )
    .unwrap();

    let segments = [(0., 0.29), (0.03, 0.34), (0.39, 0.572)];
    let labels = [(825, 498, 0), (881, 413, -31), (1008, 311, -50)];
    let actions = ["Refine", "Balance", "Explore"];
    for (i, &c) in chosen.iter().enumerate() {
        let color = colors[i];
        let slope = SLOPES[i];
        let intercept = c.prediction(slope);
        let (a, b) = segments[i];
        let (tx, ty, angle) = labels[i];
        let n = i + 1;
        write!(svg, r#"<path d="M{} {}L{} {}" stroke="{color}" stroke-width="2.5" stroke-dasharray="9 5"/>
<text transform="translate({tx} {ty}) rotate({angle})" fill="{color}" font-size="20.9"><tspan font-style="italic">K</tspan> = {slope}</text>
<text x="{}" y="710" fill="{color}" font-size="22">{n} &#160; {}</text>"#,
            size(a), value(intercept + slope*a), size(b), value(intercept + slope*b), 210 + 340 * i, actions[i]
        ).unwrap();
    }
    for (i, &c) in chosen.iter().enumerate() {
        for ((cx, cy), radius) in markers(c).into_iter().zip([16, 13]) {
            write!(svg, r#"<circle cx="{cx}" cy="{cy}" r="{radius}" fill="{}" stroke="white" stroke-width="2"/>
<text x="{cx}" y="{}" fill="white" font-size="18">{}</text>"#, colors[i], cy+6., i+1).unwrap();
        }
    }
    svg.push_str(r#"<text x="550" y="635">Raise a line from below. First contact minimizes <tspan font-style="italic">f</tspan> − <tspan font-style="italic">K d</tspan>. The slopes are examples. DIRECT needs no slope input.</text>
<text x="550" y="664">DIRECT selects a rectangle if it minimizes <tspan font-style="italic">f</tspan> − <tspan font-style="italic">K d</tspan> for some positive <tspan font-style="italic">K</tspan> and predicts enough improvement.</text>
</g></svg>"#);
    SvgPlot {
        svg,
        plotted: cells.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
