//! See how one Gomory cut can prove an integer optimum at the root.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin branch_and_bound`.
//! Add `-- --no-show` to save the figures without opening them.
//! Add `-- --diagnostics` to stop a second plain search after the first child.
//! Can it rule out a better design? Compare the gap with `decision.svg`.
//! In `constraints.svg`, the start is (0, 0). The root has no incumbent,
//! so the next marker is the first checked integer design at node 2.
//! The shading shows the original linear inequality. Only lattice points
//! in the unshaded region can be incumbents.
//!
//! Minimize `-x - y` over integer pairs in `[-3, 4] × [-2, 6]` with `3x + 3y <= 17`.
//! The points with integer coordinates form a lattice. This example checks
//! every lattice point in the box.
//!
//! The root relaxation allows fractional coordinates. Its minimum occurs
//! everywhere on the segment `x + y = 17/3` inside the box. At one end,
//! `y = 6` and `x = -1/3`. Splitting x there creates the branches `x <= -1`
//! and `x >= 0`. The first includes the optimal pair (-1, 6). The second
//! still contains part of the minimizing segment. Finding the integer
//! optimum can therefore take fewer nodes than proving it.
//!
//! The slack `s = 17 - 3x - 3y` measures unused allowance. Each integer
//! pair uses a multiple of three. A feasible pair leaves at least two
//! units unused. The Gomory mixed-integer cut `s >= 2` becomes `x + y <= 5`.
//! It removes the entire minimizing segment and raises the lower bound
//! on cost to -5. The cut requires another linear program at the root.
//! Node counts alone cannot measure running time.
//! See [`designopt_point::branch_and_bound`] for the method.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_constraint_replay};
use designopt_examples::progress_views::ConstraintReplay;
use designopt_examples::{RunOptions, say};
use designopt_plotting::style::{BLUE, FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_plotting::{ConstraintRecord, SvgPlot};
use designopt_point::branch_and_bound::{
    BranchAndBoundIteration, BranchAndBoundOptions, Cuts, branch_and_bound,
};
use designopt_point::constrained::ConstraintResiduals;
use designopt_point::programming::{LinearProgram, ProgramBounds};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

fn residuals(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![3. * p[0] + 3. * p[1] - 17.], array![])
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Compare ordinary branching with a Gomory cut.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = ProgramBounds::new(array![-3., -2.], array![4., 6.])?;
    let mut model = LinearProgram::new(array![-1., -1.], bounds)?;
    model.constraints.inequality_matrix = array![[3., 3.]];
    model.constraints.inequality_rhs = array![17.];
    model.integer_variables = vec![0, 1];
    // At the upper endpoint of the minimizing segment y = 6.
    let x = 17.0_f64 / 3. - 6.;
    say!(
        out,
        "The root gives x = {x:.4} at y = 6. Split at x <= {} and x >= {}.",
        x.floor(),
        x.floor() + 1.
    );
    let plain = branch_and_bound(&model, &BranchAndBoundOptions::default())?;
    let cut = branch_and_bound(
        &model,
        &BranchAndBoundOptions {
            cuts: Cuts::Gomory,
            ..Default::default()
        },
    )?;

    // Check both the cut and the optimum independently of the search trees.
    let (pairs, optimum) = explain_steps(&out, &plain, &cut)?;

    for (name, result) in [("Branch-and-bound", &plain), ("Branch-and-cut", &cut)] {
        let count = result.n_iterations;
        let unit = if count == 1 { "node" } else { "nodes" };
        say!(
            out,
            "{name} visited {count} {unit} and solved {} linear programs. Status {}. The final gap is {}.",
            result.counts.subproblems,
            result.status.as_str(),
            result.absolute_gap.expect("checked final gap")
        );
    }
    say!(
        out,
        "The cut gives cost >= {}. No branch can improve on that cost once we reach it.",
        -(17 / 3)
    );
    if out.diagnostics() {
        let short = branch_and_bound(
            &model,
            &BranchAndBoundOptions {
                max_nodes: 2,
                ..Default::default()
            },
        )?;
        say!(
            out,
            "{} after {} nodes. Incumbent {}   cost {:?}   lower bound {:?}   gap {:?}.",
            short.status.as_str(),
            short.n_iterations,
            short.point,
            short.objective_value,
            short.lower_bound,
            short.absolute_gap
        );
        if short.status != OptimizationStatus::MaxIterations
            || short.feasible != Some(true)
            || short.objective_value != Some(optimum)
            || !short
                .absolute_gap
                .is_some_and(|gap| (gap - 2. / 3.).abs() < 1e-12)
        {
            return Err(DesignOptError::Numerical(
                "The first child must leave a gap of 2/3.".into(),
            ));
        }
    }
    show_search(&out, &model, &plain, &cut, &pairs)?;
    out.finish()
}

fn show_search(
    out: &designopt_examples::RunOutput,
    model: &designopt_point::programming::LinearProgram,
    plain: &designopt_point::branch_and_bound::BranchAndBoundResult,
    cut: &designopt_point::branch_and_bound::BranchAndBoundResult,
    pairs: &[(i32, i32)],
) -> Result<()> {
    let nodes = &plain.history;
    let splits = nodes.iter().filter(|s| s.branch_variable.is_some()).count();
    if out.folder().is_some() {
        out.write_svg(
            "decision.svg",
            &search_svg(pairs, nodes, &cut.history[0], splits),
        )?;
    }
    let bounds = PointBounds::new(model.bounds.lower.clone(), model.bounds.upper.clone())?;
    let path = recorded_path(
        plain.initial_point.view(),
        plain.initial_objective_value,
        // A node without an incumbent repeats the start as a placeholder.
        nodes.iter().filter_map(|s| {
            s.incumbent
                .map(|value| (s.iteration, s.point.view(), value))
        }),
    );
    let mut records = Vec::new();
    for (path_row, p) in path.points.rows().into_iter().enumerate() {
        let violation = residuals(p)?.violation();
        let feasible = violation == 0.
            && pairs
                .iter()
                .any(|&(x, y)| p[0] == f64::from(x) && p[1] == f64::from(y));
        if !feasible || path.objective_values[path_row] != Some(-p.sum()) {
            return Err(DesignOptError::Numerical(
                "Each plotted design must be a feasible integer pair with its recorded cost."
                    .into(),
            ));
        }
        records.push(ConstraintRecord {
            path_row,
            violation,
            feasible,
        });
    }
    let replay = ConstraintReplay {
        iterations: path.iterations.iter().map(|&k| k as usize).collect(),
        objective: path.points.rows().into_iter().map(|p| -p.sum()).collect(),
        path: path.points,
        records,
        tolerance: Some(0.),
    };
    show_constraint_replay(
        out,
        "Branch-and-bound without cuts",
        &replay,
        &bounds,
        |p| -p.sum(),
        residuals,
    )?;
    Ok(())
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    plain: &designopt_point::branch_and_bound::BranchAndBoundResult,
    cut: &designopt_point::branch_and_bound::BranchAndBoundResult,
) -> Result<(Vec<(i32, i32)>, f64)> {
    let mut pairs = Vec::new();
    for x in -3..=4 {
        for y in -2..=6 {
            let feasible = 3 * x + 3 * y <= 17;
            if feasible != (x + y <= 5) {
                return Err(DesignOptError::Numerical(
                    "The cut must preserve every feasible integer pair.".into(),
                ));
            }
            if feasible {
                pairs.push((x, y));
            }
        }
    }
    let optimum = f64::from(
        pairs
            .iter()
            .map(|&(x, y)| -x - y)
            .min()
            .expect("the origin is feasible"),
    );
    for result in [plain, cut] {
        if result.status != OptimizationStatus::Optimal
            || result.feasible != Some(true)
            || result.objective_value != Some(optimum)
            || result.lower_bound != Some(optimum)
            || result.absolute_gap != Some(0.)
            || result.history.len() != result.n_iterations
            || !pairs
                .iter()
                .any(|&(x, y)| result.point == array![f64::from(x), f64::from(y)])
            || -result.point.sum() != optimum
        {
            return Err(DesignOptError::Numerical(
                "Each search must close the gap at the enumerated optimum.".into(),
            ));
        }
    }
    let nodes = &plain.history;
    let splits = nodes
        .iter()
        .filter(|step| step.branch_variable.is_some())
        .count();
    if cut.history.len() != 1
        || cut.history[0].global_cuts != 1
        || cut.history[0].branch_variable.is_some()
        || cut.history[0].incumbent != Some(optimum)
        || cut.history[0].lower_bound != Some(optimum)
        || splits == 0
        || nodes.len() != 2 * splits + 1
        || nodes[0].branch_variable != Some(0)
        || nodes[1].point != array![-1., 6.]
        || nodes[0].incumbent.is_some()
        || nodes[0].point != plain.initial_point
        || nodes.iter().any(|s| s.objective_value != s.incumbent)
        || nodes[1..]
            .iter()
            .any(|step| step.incumbent != Some(optimum))
        || nodes[..nodes.len() - 1]
            .iter()
            .any(|step| step.lower_bound != Some(-17. / 3.))
        || nodes.last().and_then(|step| step.lower_bound) != Some(optimum)
    {
        return Err(DesignOptError::Numerical(
            "The node histories must show when each gap closes.".into(),
        ));
    }
    say!(
        out,
        "The cut x + y <= 5 keeps all {} feasible integer pairs.",
        pairs.len()
    );
    say!(
        out,
        "After branching on x, node {} finds {} at cost {optimum}.",
        nodes[1].iteration,
        nodes[1].point
    );
    say!(
        out,
        "The global lower bound stays at -17/3 until node {}.",
        nodes.len()
    );
    Ok((pairs, optimum))
}

/// Compare the strip excluded by the cut with the cost gap left by branching.
fn search_svg(
    pairs: &[(i32, i32)],
    nodes: &[BranchAndBoundIteration],
    root: &BranchAndBoundIteration,
    splits: usize,
) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let purple = "#833978";
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(BLUE, 0.75));
    let green = hex(darker_color(GOOD_COLOR, 0.75));
    let x = r#"<tspan font-style="italic">x</tspan>"#;
    let y = r#"<tspan font-style="italic">y</tspan>"#;
    let first = root.iteration;
    let last = nodes.last().expect("checked node history").iteration;
    let title = format!("How can one Gomory cut replace {splits} splits?");
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1340" height="770" viewBox="0 0 1340 770">
<title>{title}</title>
<desc>The hatched strip has no feasible integer pair. The cost gap closes at node {first} with the cut and at node {last} without it.</desc>
<defs><pattern id="strip" patternUnits="userSpaceOnUse" width="12" height="12">
<rect width="12" height="12" fill="#efd6e8"/>
<path d="M-1 1L1 -1M-1 13L13 -1M11 13L13 11" stroke="{purple}" stroke-width="1.6"/>
</pattern></defs>
<rect width="1340" height="770" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="20">
<text x="670" y="49" font-size="33">{title}</text>
<text x="670" y="99" font-size="23" fill="{gray}">Minimize −{x} − {y} for integers {x} in [−3, 4] and {y} in [−2, 6]. The sum 3{x} + 3{y} can be at most 17.</text>
<g font-size="25">
<text x="339" y="164">The cut removes the hatched strip</text>
<text x="1006" y="164">When does each search close the gap?</text>
</g>
<path d="M115 514V210H243L563 400V514Z" fill="#ecf3f9"/>
<path d="M243 210H285.667L563 374.667V400Z" fill="url(#strip)"/>
<path d="M285.667 210L563 374.667" stroke="{purple}" stroke-width="3" stroke-dasharray="10 5"/>
<path d="M243 210L563 400" stroke="{green}" stroke-width="3.5"/>
<g fill="{purple}">
<text x="480" y="213">Relaxed optima</text>
<text x="480" y="239">{x} + {y} = 17/3</text>
<path d="M417 247L383 264L390 254M383 264L396 265" stroke="{purple}" stroke-width="2.1" fill="none"/>
</g>
<text x="339" y="576" font-size="22">{x}</text>
<text transform="translate(43 362) rotate(-90)" font-size="22">{y}</text>
<g fill="{gray}">"##
    );
    let px = |x: i32| 307 + 64 * x;
    let py = |y: i32| 438 - 38 * y;
    for tick in -3..=4 {
        write!(
            svg,
            r#"<text x="{}" y="548">{}</text>"#,
            px(tick),
            tick.to_string().replace('-', "−")
        )
        .unwrap();
    }
    for tick in -2..=6 {
        write!(
            svg,
            r#"<text x="82" y="{}">{}</text>"#,
            py(tick) + 7,
            tick.to_string().replace('-', "−")
        )
        .unwrap();
    }
    svg.push_str("</g>");
    let mut best = 0;
    for &(a, b) in pairs {
        let (color, radius) = if a + b == 5 {
            best += 1;
            (&green, 8.)
        } else {
            (&blue, 5.)
        };
        write!(svg, r#"<circle cx="{}" cy="{}" r="{radius}" fill="{color}" stroke="white" stroke-width="1.6"/>"#, px(a), py(b)).unwrap();
    }

    let visit = |i: usize| 756. + 500. * (i - 1) as f64 / (last - 1) as f64;
    let cost = |f: f64| 262. - (f + 5.) * 285.;
    write!(
        svg,
        r#"<text transform="translate(651 357) rotate(-90)" font-size="22">Cost</text>
<text x="1006" y="576" font-size="22">Nodes visited</text>
<g fill="{gray}">
<text x="727" y="269" text-anchor="end">−5</text>
<text x="727" y="459" text-anchor="end">−17/3</text>"#
    )
    .unwrap();
    for tick in [1, 5, 10, 15]
        .into_iter()
        .filter(|&i| i < last)
        .chain([last])
    {
        write!(svg, r#"<text x="{}" y="548">{tick}</text>"#, visit(tick)).unwrap();
    }
    svg.push_str("</g>");
    let mut previous = None;
    for node in nodes {
        let cx = visit(node.iteration);
        let cy = cost(node.lower_bound.expect("checked bound"));
        let incumbent = node.incumbent.map(cost);
        if let Some((prev_x, prev_y, prev_best)) = previous {
            write!(svg,r#"<path d="M{prev_x} {prev_y}H{cx}V{cy}" fill="none" stroke="{blue}" stroke-width="3.6"/>"#).unwrap();
            if let (Some(a), Some(b)) = (prev_best, incumbent) {
                write!(
                    svg,
                    r#"<path d="M{prev_x} {a}L{cx} {b}" stroke="{green}" stroke-width="3.6"/>"#
                )
                .unwrap();
            }
        }
        write!(
            svg,
            r#"<circle cx="{cx}" cy="{cy}" r="4.3" fill="{blue}"/>"#
        )
        .unwrap();
        if let Some(best_y) = incumbent {
            write!(
                svg,
                r#"<circle cx="{cx}" cy="{best_y}" r="4.3" fill="{green}"/>"#
            )
            .unwrap();
        }
        previous = Some((cx, cy, incumbent));
    }
    write!(svg,r#"<text x="1006" y="231" fill="{green}">Best integer cost without cut</text>
<text x="1006" y="498" fill="{blue}">Global lower bound without cut</text>
<path d="M991 272V442M986 282L991 272L996 282M986 432L991 442L996 432" stroke="{gray}" fill="none" stroke-width="2.4"/>
<text x="1009" y="365" text-anchor="start">Gap  2/3</text>"#).unwrap();
    for (node, label, offset, color) in [
        (root, "With cut", 72., purple),
        (&nodes[last - 1], "Without cut", -72., ink),
    ] {
        let cx = visit(node.iteration);
        let cy = cost(node.incumbent.expect("checked incumbent"));
        let label_x = cx + offset;
        let leader = cx + offset * 0.57;
        write!(svg,r#"<g fill="{color}">
<path d="M{cx} {cy}L{leader} 297" stroke="{color}" stroke-width="1.6"/>
<path transform="translate({cx} {cy})" d="M0 -12L12 0L0 12L-12 0Z" stroke="white" stroke-width="1.7"/>
<text x="{label_x}" y="320">{label}</text>
<text x="{label_x}" y="345">Node {}</text>
</g>"#,node.iteration).unwrap();
    }
    write!(svg,r#"<text x="339" y="631">The largest multiple of 3 up to 17 is 15, so {x} + {y} is at most 5.</text>
<text x="339" y="660">All {} integer solutions remain. The {best} large dots have {x} + {y} = 5.</text>
<text x="1006" y="631">Node {} finds cost −5. Node {last} proves it optimal.</text>
<text x="1006" y="660">One root plus two children per split gives 1 + 2 × {splits} = {last} nodes.</text>
<text x="670" y="734" font-size="23">With the cut, the lower bound and best integer cost agree at node {first}. Both are −5.</text>
</g></svg>"#,pairs.len(),nodes[1].iteration).unwrap();
    SvgPlot {
        svg,
        plotted: pairs.len() + nodes.len() + 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
