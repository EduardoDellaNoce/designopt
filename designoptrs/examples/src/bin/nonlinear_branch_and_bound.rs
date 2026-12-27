//! See why finding the best integer design still leaves a branch to check.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin nonlinear_branch_and_bound`.
//! Add `-- --no-show` to save the figures without opening them.
//! Add `-- --diagnostics` to repeat the search without the convexity assumption.
//! Which bound in `decision.svg` can the solver still certify?
//!
//! Choose x from 1 or 2 and y from the interval [0, 3]. Minimize
//! `(x - 1.4)^2 + (y - x)^2`. The root relaxation allows fractional x.
//! Its minimum at (1.4, 1.4) costs zero. Rounding x to 1 gives a feasible
//! design that costs 0.32. This cost bounds the minimum from above.
//!
//! The incumbent is the best feasible design found so far. The first child
//! fixes x at 1 and adjusts y. The incumbent improves to (1, 1) at cost 0.16.
//! The second child still inherits the root lower bound, near zero.
//!
//! Both squared terms are convex. The tangent at each local solution therefore
//! underestimates the cost throughout its box. The lowest corner of that plane
//! gives a lower bound. This check needs the convexity assumption and an exact
//! gradient. A local stopping test alone supplies no bound.
//!
//! At x = 2 the new bound is about 0.36. The smaller of the two child bounds
//! then agrees with the incumbent cost within tolerance. The difference is
//! the global gap. See [`designopt_point::nonlinear_branch_and_bound`].

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_path;
use designopt_examples::{RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{BLUE, FONT_FAMILY, GOOD_COLOR, darker_color};
use designopt_point::constrained::ConstrainedCallbacks;
use designopt_point::nonlinear_branch_and_bound::{
    NonlinearBranchAndBoundOptions, NonlinearBranchAndBoundResult,
    nonlinear_branch_and_bound_with_callbacks,
};
use designopt_point::trajectory::RetainedTrajectory;
use designopt_point::workflow::PointProblem;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

fn cost(x: f64, y: f64) -> f64 {
    (x - 1.4).powi(2) + (y - x).powi(2)
}

fn gradient(x: f64, y: f64) -> [f64; 2] {
    [2. * (x - 1.4 + (x - y)), 2. * (y - x)]
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Check the global gap after one integer split.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut objective = |p: ArrayView1<'_, f64>| Ok(cost(p[0], p[1]));
    let bounds = PointBounds::new(array![1., 0.], array![2., 3.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![1., 0.].view());
    problem.integer_variables = vec![0];
    let mut derivative = |p: ArrayView1<'_, f64>| {
        let [dx, dy] = gradient(p[0], p[1]);
        Ok(array![dx, dy])
    };
    let mut callbacks = ConstrainedCallbacks {
        gradient: Some(&mut derivative),
        ..Default::default()
    };
    let options = NonlinearBranchAndBoundOptions {
        assume_convex: true,
        absolute_gap: 1e-7,
        relative_gap: 0.,
        ..Default::default()
    };
    let result =
        nonlinear_branch_and_bound_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
    let nodes = explain_steps(&out, &result)?;

    if out.diagnostics() {
        let local = nonlinear_branch_and_bound_with_callbacks(
            &mut problem,
            &NonlinearBranchAndBoundOptions {
                assume_convex: false,
                ..options
            },
            &mut callbacks,
            None,
        )?;
        say!(
            out,
            "Without convexity the solver reports {} at {}. Lower bound {:?}   gap {:?}.",
            local.status.as_str(),
            local.point,
            local.lower_bound,
            local.absolute_gap
        );
        if local.status == OptimizationStatus::Optimal
            || local.lower_bound.is_some()
            || local.absolute_gap.is_some()
        {
            return Err(DesignOptError::Numerical(
                "A local stop alone cannot certify this gap.".into(),
            ));
        }
    }
    if out.folder().is_some() {
        out.write_svg("decision.svg", &decision_svg(&nodes))?;
    }
    show_path(
        &out,
        "Nonlinear branch-and-bound",
        &result.trajectory(),
        &problem.bounds,
        |p| cost(p[0], p[1]),
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &NonlinearBranchAndBoundResult,
) -> Result<[Node; 3]> {
    let nodes = check(result)?;
    for x in [1.0_f64, 2.] {
        say!(
            out,
            "At x = {x} the least possible cost is {:.2} at y = {x}.",
            (x - 1.4).powi(2)
        );
    }
    for node in &nodes {
        say!(
            out,
            "{} gives ({:.6}, {:.6}) with a checked lower bound of {:.6}. The incumbent ({:.6}, {:.6}) costs {:.6}. The global lower bound is {:.6}.",
            node.name,
            node.x,
            node.y,
            display_bound(node.bound),
            node.best_x,
            node.best_y,
            node.upper,
            display_bound(node.lower)
        );
    }
    say!(
        out,
        "{} after {} nodes and {} objective evaluations. The final absolute gap is {:.3e}.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective,
        result.absolute_gap.expect("checked gap")
    );
    say!(
        out,
        "Prune x = 2 because its lower bound {:.3} exceeds the incumbent cost {:.3}.",
        nodes[2].bound,
        nodes[1].upper
    );
    Ok(nodes)
}

/// Avoid negative zero when printing the root bound to six or fewer decimal places.
fn display_bound(value: f64) -> f64 {
    if value.abs() < 0.5e-6 { 0. } else { value }
}

/// Keep the local relaxation and the global incumbent side by side.
struct Node {
    name: &'static str,
    x: f64,
    y: f64,
    value: f64,
    bound: f64,
    best_x: f64,
    best_y: f64,
    upper: f64,
    lower: f64,
}

/// Compare each recorded bound with the lowest corner of its supporting plane.
fn check(result: &NonlinearBranchAndBoundResult) -> Result<[Node; 3]> {
    if result.status != OptimizationStatus::Optimal
        || result.local_runs.len() != 3
        || result.history.len() != 3
    {
        return Err(DesignOptError::Numerical(format!(
            "The lesson needs a root and two children with a closed gap. {}",
            result.message
        )));
    }
    let visit = |i: usize, name: &'static str, ends: [f64; 2]| -> Result<Node> {
        let local = &result.local_runs[i].result;
        let step = &result.history[i];
        let (Some(value), Some(bound), Some(lower)) =
            (local.objective_value, step.node_bound, step.lower_bound)
        else {
            return Err(DesignOptError::Numerical(format!(
                "Missing cost or bound at {name}."
            )));
        };
        let (x, y) = (local.point[0], local.point[1]);
        let [dx, dy] = gradient(x, y);
        let mut lowest = f64::INFINITY;
        for a in ends {
            for b in [0., 3.] {
                lowest = lowest.min(value + dx * (a - x) + dy * (b - y));
            }
        }
        if (bound - lowest).abs() > 1e-12 {
            return Err(DesignOptError::Numerical(format!(
                "The bound at {name} differs from the lowest tangent value."
            )));
        }
        Ok(Node {
            name,
            x,
            y,
            value,
            bound,
            best_x: step.point[0],
            best_y: step.point[1],
            upper: step.objective_value,
            lower,
        })
    };
    let root = visit(0, "Root", [1., 2.])?;
    let first = visit(1, "x = 1", [1., 1.])?;
    let second = visit(2, "x = 2", [2., 2.])?;
    // Matching y to each allowed x eliminates the second square.
    let optimum = cost(1., 1.).min(cost(2., 2.));
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-7;
    for (node, x, best_y, lower) in [
        (&root, 1.4, 1.4, 0.),
        (&first, 1., 1., 0.),
        (&second, 2., 1., optimum),
    ] {
        if !(close(node.x, x)
            && close(node.y, x)
            && close(node.value, cost(x, x))
            && node.best_x == 1.
            && close(node.best_y, best_y)
            && close(node.upper, cost(1., best_y))
            && close(node.lower, lower))
        {
            return Err(DesignOptError::Numerical(format!(
                "The recorded designs or costs disagree with the minima at {}.",
                node.name
            )));
        }
    }
    if result.feasible != Some(true)
        || second.bound <= first.upper
        || !close(result.point[0], 1.)
        || !close(result.point[1], 1.)
        || !result.objective_value.is_some_and(|v| close(v, optimum))
        || !result
            .absolute_gap
            .is_some_and(|gap| (0.0..=1e-7).contains(&gap))
    {
        return Err(DesignOptError::Numerical(
            "The final gap must close at the lower integer cost.".into(),
        ));
    }
    Ok([root, first, second])
}

/// Show how each feasible improvement and checked bound narrows the global range.
fn decision_svg(nodes: &[Node; 3]) -> SvgPlot {
    let [root, first, second] = nodes;
    let ink = "#12283d";
    let gray = "#42566e";
    let gold = "#956300";
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(BLUE);
    let green = hex(darker_color(GOOD_COLOR, 0.75));
    let title = "Why check the second branch?";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1340" height="760" viewBox="0 0 1340 760">
<title>{title}</title>
<desc>Rounding the fractional optimum gives a feasible design. Adjusting y improves it. The second branch raises the global lower bound to the best feasible cost within tolerance.</desc>
<defs><clipPath id="window"><rect x="105" y="198" width="510" height="290"/></clipPath></defs>
<rect width="1340" height="760" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="670" y="50" font-size="33">{title}</text>
<text x="670" y="102" font-size="23" fill="{gray}">Minimize (<tspan font-style="italic">x</tspan> − 1.4)<tspan dy="-9" font-size="16">2</tspan><tspan dy="9"> + (</tspan><tspan font-style="italic">y</tspan> − <tspan font-style="italic">x</tspan>)<tspan dy="-9" font-size="16">2</tspan><tspan dy="9"> with </tspan><tspan font-style="italic">x</tspan> = 1 or 2 and <tspan font-style="italic">y</tspan> in [0, 3].</text>
<g font-size="25">
<text x="360" y="169">Rounding leaves room to improve</text>
<text x="995" y="169">Both children determine the global bound</text>
</g>
<text transform="translate(33 338) rotate(-90)" font-size="22">Cost</text>
<text x="360" y="572" font-size="22">Continuous setting <tspan font-style="italic">y</tspan></text>
<g fill="{gray}" font-size="20">"##
    );
    let px = |y: f64| 105. + 510. * (y - 0.6) / 1.8;
    let py = |value: f64| 478. - 280. * value / 0.64;
    for tick in [0., 0.16, 0.32, 0.48, 0.64] {
        let cy = py(tick);
        write!(
            svg,
            r##"<path d="M105 {cy}H615" stroke="#e1e9f0" stroke-width="1.5"/>
<text x="93" y="{}" text-anchor="end">{tick:.2}</text>"##,
            cy + 7.
        )
        .unwrap();
    }
    for tick in [0.6, 1., 1.4, 2., 2.4] {
        write!(svg, r#"<text x="{}" y="541">{tick:.1}</text>"#, px(tick)).unwrap();
    }
    svg.push_str(r#"</g><g clip-path="url(#window)" fill="none" stroke-width="3.8">"#);
    for (fixed, color) in [
        (None, blue.as_str()),
        (Some(first.x), green.as_str()),
        (Some(second.x), gold),
    ] {
        let dash = if fixed.is_none() {
            r#" stroke-dasharray="14 7""#
        } else {
            ""
        };
        write!(svg, r#"<polyline stroke="{color}"{dash} points=""#).unwrap();
        for i in 0..=300 {
            let y = 0.6 + 1.8 * f64::from(i) / 300.;
            // For a fixed y in the displayed interval the relaxed minimum has x = (1.4 + y)/2.
            let x = fixed.unwrap_or((1.4 + y) / 2.);
            write!(svg, "{:.2},{:.2} ", px(y), py(cost(x, y))).unwrap();
        }
        svg.push_str(r#""/>"#);
    }
    svg.push_str("</g>");
    for (node, color) in [(first, green.as_str()), (second, gold)] {
        let cx = px(node.y);
        let cy = py(node.value);
        write!(
            svg,
            r#"<g fill="{color}" transform="translate({cx} {cy})">
<rect x="-8.5" y="-8.5" width="17" height="17" stroke="white" stroke-width="2"/>
<text y="-29"><tspan font-style="italic">x</tspan> = {:.0}</text></g>"#,
            node.x
        )
        .unwrap();
    }
    let cx = px(root.y);
    let relaxed = py(root.value);
    let rounded = py(root.upper);
    let label = cx + 15.;
    write!(
        svg,
        r#"<path d="M169 450L{} {}" stroke="{blue}" stroke-width="1.8"/>
<text x="170" y="471" fill="{blue}" font-size="20">Relaxed cost</text>
<g transform="translate({cx} 0)">
<path d="M0 {}V{}l-5 9m5 -9l5 9" stroke="{ink}" stroke-width="2.6" fill="none"/>
<path transform="translate(0 {relaxed})" d="M-10 -9H10L0 11Z" fill="{blue}" stroke="white" stroke-width="2"/>
<rect x="-8.5" y="{}" width="17" height="17" stroke="white" stroke-width="2"/>
</g>
<g text-anchor="start">
<text x="{label}" y="396">Round <tspan font-style="italic">x</tspan></text>
<text x="{label}" y="421">to {:.0}</text>
<text x="{label}" y="504" font-size="20" fill="{blue}">Minimum at fractional <tspan font-style="italic">x</tspan> = {:.1}</text>
</g>
<g fill="{gray}" font-size="20">
<text x="727" y="214">Node</text>
<text x="845" y="214">Its bound</text>
<text x="1104" y="214">Global range after this node</text>
</g>"#,
        px(0.85),
        py(cost((1.4 + 0.85) / 2., 0.85)),
        relaxed - 12.,
        rounded + 14.,
        rounded - 8.5,
        root.best_x,
        root.x
    )
    .unwrap();

    let position = |value: f64| 966. + 276. * value / root.upper;
    let markers = |low: f64, high: f64| {
        format!(
            r#"<circle cx="{low}" cy="0" r="13.5" stroke="{blue}" stroke-width="3.6" fill="white"/>
<path transform="translate({high} 0)" d="M0 -10L10 0L0 10L-10 0Z" fill="{green}" stroke="white" stroke-width="1.5"/>"#
        )
    };
    for (node, row) in nodes.iter().zip([274, 365, 456]) {
        let low = position(node.lower);
        let high = position(node.upper);
        write!(
            svg,
            r##"<g transform="translate(0 {row})">
<text x="727" y="7">{}</text>
<text x="845" y="7">{:.2}</text>
<path d="M{low} 0H{high}" stroke="#bfcede" stroke-width="10" stroke-linecap="round"/>
{}"##,
            node.name
                .replace('x', r#"<tspan font-style="italic">x</tspan>"#),
            display_bound(node.bound),
            markers(low, high)
        )
        .unwrap();
        if node.upper - node.lower > 1e-7 {
            write!(
                svg,
                r#"<text x="{low}" y="37" fill="{blue}">{:.2}</text>
<text x="{high}" y="37" fill="{green}">{:.2}</text>"#,
                display_bound(node.lower),
                node.upper
            )
            .unwrap();
        } else {
            write!(
                svg,
                r#"<text x="{high}" y="37">Bounds meet at {:.2}</text>"#,
                node.upper
            )
            .unwrap();
        }
        svg.push_str("</g>");
    }
    write!(
        svg,
        r#"<g transform="translate(0 538)" text-anchor="start">
{}
<text x="743" y="7">Global lower bound</text>
<text x="1055" y="7">Best feasible cost</text>
</g>
<text x="350" y="619">The dashed curve uses the best continuous <tspan font-style="italic">x</tspan> at each <tspan font-style="italic">y</tspan>.</text>
<text x="350" y="650">At <tspan font-style="italic">x</tspan> = 1, adjusting <tspan font-style="italic">y</tspan> cuts the cost from {:.2} to {:.2}.</text>
<text x="995" y="619">Until we check <tspan font-style="italic">x</tspan> = 2, its bound still allows zero cost.</text>
<text x="995" y="650">Its new bound of {:.2} rules out a cheaper design.</text>
<text x="670" y="728" font-size="23">The smaller child bound matches the best feasible cost of {:.2} within 10<tspan dy="-9" font-size="16">−7</tspan><tspan dy="9">.</tspan></text>
</g></svg>"#,
        markers(716., 1035.),
        root.upper,
        first.upper,
        second.bound,
        second.upper
    )
    .unwrap();
    SvgPlot {
        svg,
        plotted: nodes.len() + 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
