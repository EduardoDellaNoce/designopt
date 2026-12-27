//! See how refining a triangulation changes the starts for local search.
//!
//! Simplicial homology global optimization (SHGO) compares each grid vertex
//! with its neighbors along triangle edges. The diagonal of each square runs
//! from lower left to upper right. This gives an interior vertex six neighbors.
//! Each vertex cheaper than all its neighbors enters the minimizer pool and
//! starts a local run.
//!
//! The cost `2(x² − 1)² + (3y − x)²` vanishes at (1, 1/3) and (−1, −1/3).
//! The center costs 2. On the first grid all six neighbors cost more.
//! Bisection adds two neighbors that cost 1. They replace the center in
//! the pool. Nelder-Mead now approaches both minima.
//!
//! Two further refinements leave the pool size unchanged. This stop is
//! heuristic. The sum of squares proves the minimum cost is zero here.
//! See [`designopt_point::simplicial_homology_global_optimization`] for the method.
//!
//! Compare the last two grids. Does the vertex count grow while the pool stays fixed?
//! Run `cargo run -p designopt-examples --bin simplicial_homology_global_optimization` from DesignOptRs.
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
use designopt_plotting::SvgPlot;
use designopt_plotting::style::FONT_FAMILY;
use designopt_point::simplicial_homology_global_optimization::{
    SimplicialHomologyIteration, SimplicialHomologyResult,
};
use designopt_point::workflow::{
    ObjectiveLog, PointProblem, PointSolver, SolverDetails, SolverSelection, WorkflowOptions, solve,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare local starts on two triangulations of the same box.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut cost = |point: ArrayView1<'_, f64>| {
        let (x, y) = (point[0], point[1]);
        Ok(2.0 * (x.powi(2) - 1.0).powi(2) + (3.0 * y - x).powi(2))
    };
    let bounds = PointBounds::new(array![-2., -2.], array![2., 2.])?;
    let mut problem = PointProblem::new(&mut cost, bounds, array![0., 0.].view());
    let solver = PointSolver::SimplicialHomology(Default::default());
    let options = WorkflowOptions {
        log_evaluations: true,
        ..Default::default()
    };
    let result = solve(&mut problem, SolverSelection::Native(&solver), &options)?;
    let search = explain_steps(&out, &result)?;

    let evaluate =
        |x: ArrayView1<'_, f64>| 2. * (x[0].powi(2) - 1.).powi(2) + (3. * x[1] - x[0]).powi(2);
    check_best(
        &out,
        search.point.view(),
        search.objective_value,
        evaluate,
        0.,
    )?;
    say!(
        out,
        "Stop {} after {} iterations and {} objective evaluations.",
        search.status.as_str(),
        search.n_iterations,
        search.counts.objective
    );
    let history = recorded_path(
        search.initial_point.view(),
        search.initial_objective_value,
        search
            .history
            .iter()
            .map(|row| (row.iteration, row.point.view(), row.objective_value)),
    );
    show_path(
        &out,
        "Simplicial homology",
        &history,
        &problem.bounds,
        evaluate,
        &[],
    )?;
    out.finish()
}

fn explain_steps<'a>(
    out: &designopt_examples::RunOutput,
    result: &'a designopt_point::workflow::SolveResult,
) -> Result<&'a SimplicialHomologyResult> {
    let (SolverDetails::SimplicialHomology(search), Some(log)) =
        (&result.details, &result.objective_log)
    else {
        return Err(DesignOptError::Numerical(
            "Missing grid or objective log.".into(),
        ));
    };
    check_runs(search)?;
    let grids = [
        triangulation(log, &search.history[0])?,
        triangulation(log, &search.history[1])?,
    ];
    for grid in &search.history {
        let starts = grid
            .starts
            .outer_iter()
            .map(|p| format!("({}, {})", p[0], p[1]))
            .collect::<Vec<_>>()
            .join(", ");
        say!(
            out,
            "Grid {} has {} vertices. Local starts are {starts}.",
            grid.iteration,
            grid.vertex_count
        );
    }
    for candidate in search.candidates() {
        let local = &candidate.result;
        say!(
            out,
            "Endpoint ({:.6}, {:.6}) has cost {:.3e}. Local status is {}.",
            local.point[0],
            local.point[1],
            local.objective_value.expect("finite candidate"),
            local.status.as_str()
        );
    }
    say!(
        out,
        "The search stopped with {} after {} grids.",
        result.status.as_str(),
        search.n_iterations
    );
    say!(out, "The sum of squares proves the minimum cost is zero.");
    if out.folder().is_some() {
        out.write_svg(
            "simplicial_homology_global_optimization.svg",
            &comparison(search, &grids),
        )?;
    }
    Ok(search)
}

/// Check the reported stopping rule and the endpoints named in the figure.
fn check_runs(search: &SimplicialHomologyResult) -> Result<()> {
    let starts = search
        .history
        .iter()
        .flat_map(|grid| grid.starts.outer_iter());
    if search.status != OptimizationStatus::PoolSizeStable
        || search.success
        || search.history.iter().map(|g| g.pool_size).ne([1, 2, 2, 2])
        || search.candidates().len() != 2
        || !starts.eq(search.local_runs.iter().map(|run| run.start.view()))
    {
        return Err(DesignOptError::Numerical(
            "Expected one start, then two on each refinement before the pool size stop.".into(),
        ));
    }
    for run in search.local_runs.iter().take(3) {
        let side = if run.start[0] < 0.0 { -1.0 } else { 1.0 };
        let point = &run.result.point;
        if run.result.status != OptimizationStatus::Converged
            || (point[0] - side).hypot(point[1] - side / 3.0) > 1e-5
        {
            return Err(DesignOptError::Numerical(
                "The displayed local runs must reach the known minima.".into(),
            ));
        }
    }
    Ok(())
}

struct Vertex {
    x: f64,
    y: f64,
    cost: f64,
    start: bool,
}

struct Grid {
    ticks: Vec<f64>,
    vertices: Vec<Vertex>,
    edges: Vec<(usize, usize)>,
}

/// Recover costs from the log and verify each selected vertex against its neighbors.
fn triangulation(log: &ObjectiveLog, record: &SimplicialHomologyIteration) -> Result<Grid> {
    let samples = log.samples();
    let costs = log.objectives();
    let step = 4.0 / record.subdivisions as f64;
    let ticks: Vec<_> = (0..=record.subdivisions)
        .map(|i| -2.0 + step * i as f64)
        .collect();
    let mut vertices = Vec::new();
    for &x in &ticks {
        for &y in &ticks {
            let row = samples
                .outer_iter()
                .position(|p| p[0] == x && p[1] == y)
                .ok_or_else(|| DesignOptError::Numerical("Missing grid observation.".into()))?;
            vertices.push(Vertex {
                x,
                y,
                cost: costs[row],
                start: true,
            });
        }
    }
    // Each edge goes right, up or diagonally to the upper right.
    // A tie disqualifies both ends as strict minima.
    let mut edges = Vec::new();
    for i in 0..vertices.len() {
        for j in i + 1..vertices.len() {
            let dx = vertices[j].x - vertices[i].x;
            let dy = vertices[j].y - vertices[i].y;
            if (0.0..=step).contains(&dx) && (0.0..=step).contains(&dy) {
                edges.push((i, j));
                let (a, b) = (vertices[i].cost, vertices[j].cost);
                vertices[i].start &= a < b;
                vertices[j].start &= b < a;
            }
        }
    }
    if vertices.len() != record.vertex_count
        || vertices.iter().filter(|v| v.start).count() != record.pool_size
        || record.starts.nrows() != record.pool_size
        || vertices.iter().any(|v| {
            v.start
                != record
                    .starts
                    .outer_iter()
                    .any(|p| p[0] == v.x && p[1] == v.y)
        })
    {
        return Err(DesignOptError::Numerical(
            "The local starts must match the strict graph minima.".into(),
        ));
    }
    Ok(Grid {
        ticks,
        vertices,
        edges,
    })
}

/// Use identical scales to show which edges change when the grid spacing halves.
fn comparison(search: &SimplicialHomologyResult, grids: &[Grid; 2]) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#465971";
    let blue = "#135d90";
    let purple = "#8a2b77";
    let title = "How simplicial homology global optimization (SHGO) selects starts";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="946" viewBox="0 0 1200 946">
<title>{title}</title>
<desc>Grid 1 selects the center. Grid 2 replaces it with two cheaper neighbors. The local runs then approach both minima.</desc>
<rect width="1200" height="946" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="600" y="46" font-size="32">{title}</text>
<text x="600" y="87" fill="{gray}">Each circle shows the cost 2(<tspan font-style="italic">x</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> − 1)</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> + (3</tspan><tspan font-style="italic">y</tspan> − <tspan font-style="italic">x</tspan>)<tspan dy="-8" font-size="15">2</tspan><tspan dy="8">. Each start costs less than all its neighbors.</tspan></text>
<g text-anchor="start" font-size="20">
<path d="M133 125h38" stroke="{blue}" stroke-width="3"/><text x="182" y="131">Edge to a neighbor</text>
<circle cx="413" cy="125" r="10" fill="{blue}"/><text x="433" y="131">Local start</text>
<path d="M591 114l11 11 -11 11 -11 -11Z" fill="{purple}"/><text x="613" y="131">Nelder-Mead endpoint</text>
<path d="M862 125h44" stroke="{purple}" stroke-width="3" stroke-dasharray="8 5"/><text x="917" y="131">Start to endpoint</text>
</g>"##
    );
    let scale = 108.0;
    let mut runs = search.local_runs.iter();
    for (index, grid) in grids.iter().enumerate() {
        let record = &search.history[index];
        let center = [310, 890][index];
        write!(
            svg,
            r#"<g transform="translate({center} 442)">
<text y="-260" font-size="25">Grid {} with {} vertices</text>
<g font-style="italic" font-size="23"><text x="-281" y="6">y</text><text y="290">x</text></g>"#,
            record.iteration, record.vertex_count
        )
        .unwrap();
        for &tick in &grid.ticks {
            let p = tick * scale;
            let label = tick.to_string().replace('-', "−");
            write!(
                svg,
                r#"<g fill="{gray}" font-size="20">
<text x="{p}" y="258">{label}</text><text x="-249" y="{}" text-anchor="end">{label}</text></g>"#,
                6.0 - p
            )
            .unwrap();
        }
        for &(i, j) in &grid.edges {
            let (a, b) = (&grid.vertices[i], &grid.vertices[j]);
            let (color, width) = if a.start || b.start {
                (blue, 3.0)
            } else {
                ("#8595a6", 1.7)
            };
            write!(
                svg,
                r#"<path d="M{} {}L{} {}" stroke="{color}" stroke-width="{width}"/>"#,
                scale * a.x,
                -scale * a.y,
                scale * b.x,
                -scale * b.y
            )
            .unwrap();
        }
        for local in runs.by_ref().take(record.pool_size) {
            let x = scale * local.result.point[0];
            let y = -scale * local.result.point[1];
            let start_x = scale * local.start[0];
            let start_y = -scale * local.start[1];
            // On the refined grid the endpoint lies on a comparison edge.
            // Curve its connector away from the edge to keep the two marks distinct.
            let offset = if index == 0 {
                0.0
            } else {
                -76.0 * local.start[0]
            };
            let mid_x = (start_x + x) / 2.0 + offset;
            let mid_y = (start_y + y) / 2.0;
            write!(svg, r#"<path d="M{start_x} {start_y}Q{mid_x} {mid_y} {x} {y}" fill="none" stroke="{purple}" stroke-width="3" stroke-dasharray="6 4"/>"#).unwrap();
            write!(svg, r#"<path transform="translate({x} {y})" d="M0 -11L11 0L0 11L-11 0Z" fill="{purple}" stroke="white" stroke-width="2.5"/>"#).unwrap();
        }
        for v in &grid.vertices {
            let (fill, text) = if v.start {
                (blue, "white")
            } else {
                ("#e9eff5", ink)
            };
            write!(
                svg,
                r#"<g transform="translate({} {})">
<circle r="20" fill="{fill}" stroke="white" stroke-width="2"/>
<text y="7" fill="{text}">{}</text></g>"#,
                scale * v.x,
                -scale * v.y,
                v.cost
            )
            .unwrap();
        }
        let (selection, outcome) = if index == 0 {
            (
                "The center costs 2. Its six neighbors cost at least 22.",
                "The local run approaches the minimum at (1, 1/3).",
            )
        } else {
            (
                "Two new vertices cost 1. They replace the center as starts.",
                "The runs approach the minima at (−1, −1/3) and (1, 1/3).",
            )
        };
        write!(
            svg,
            r#"<text y="340">{selection}</text><text y="370">{outcome}</text></g>"#
        )
        .unwrap();
    }
    let sizes = search
        .history
        .iter()
        .map(|g| g.starts.nrows().to_string())
        .collect::<Vec<_>>()
        .join(" → ");
    write!(svg, r#"<text x="600" y="868" fill="{blue}" font-size="24">Local starts on grids 1–4<tspan dx="16">{sizes}</tspan></text>
<text x="600" y="908">SHGO stops because the count stays at two on grids 3 and 4, even as the starts move.</text>
</g></svg>"#).unwrap();
    SvgPlot {
        svg,
        plotted: grids.iter().map(|g| g.vertices.len()).sum(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
