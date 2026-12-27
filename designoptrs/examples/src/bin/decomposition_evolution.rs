//! See how a new ideal point changes the outcome of a neighborhood comparison.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin decomposition_evolution`.
//! A plain run saves the console output and `decomposition_evolution.svg` below
//! `RESULTS` and opens the figure index. Use `--no-show` to keep it closed.
//! Use `--no-save` to check the calculation without writing files.
//!
//! The multiobjective evolutionary algorithm based on decomposition (MOEA/D)
//! gives each population slot a pair of objective weights. Here the objectives
//! are the design coordinates. Both should be small, but their sum must reach two.
//!
//! The figure follows the first child. Slot A uses the three nearest weight
//! pairs, including its own. B and C are equally far from A in weight space.
//! D lies farther away. Differential variation gives A + (B − C) = (0, 2).
//!
//! The child lowers the smallest observed first objective to zero. The ideal
//! point combines the two observed minima. Here it violates the constraint.
//! It serves as a reference for the Tchebycheff score, the larger of the two
//! weighted distances from the ideal point. Each neighbor compares both
//! designs under its own weights. A lower score wins.
//!
//! Inspect `generation.parents` and `generation.replacements` to follow later
//! children. Rows zero through three correspond to A through D. Unused entries
//! hold −1. See [`designopt_point::population::decomposition_evolution()`].

//!
//! Next, minimize the squared distances to (0, 0) and (1, 0). At each x, y = 0
//! minimizes both costs. Along the segment, reducing one cost increases the other.
//! The exact front satisfies sqrt(f1) + sqrt(f2) = 1. Its dominated area up to (1, 1)
//! is the integral of 2 sqrt(u) - u from zero to one, or 5/6. The area detects gaps.
//! Try ten neighbors. How far do replacements spread?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::{
    DecompositionEvolutionOptions, DecompositionVariation, ParetoProblem, decomposition_evolution,
};
use ndarray::{Array1, Array2, ArrayView1, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Compare the current design and the child using the same weights and ideal point.
struct Comparison {
    current: f64,
    child: f64,
    replaced: bool,
}

/// Reconstruct the first update and check the scores against the recorded replacements.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Inspect the first neighborhood update in decomposition evolution.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    explain_steps(&out)?;

    // Let the solver sample its own initial population for the full search.
    let domain = DesignBox::new(array![0., -0.5], array![1., 0.5])?;
    let mut distances = |x: ArrayView1<'_, f64>| {
        Ok(designopt_examples::pareto_search_demo::distance_objectives(
            x,
        ))
    };
    let mut search = designopt_point::population::ParetoProblem::new(&mut distances, &domain);
    let controls = DecompositionEvolutionOptions {
        population_size: Some(20),
        neighborhood_size: Some(4),
        max_iterations: 25,
        ..Default::default()
    };
    let full = designopt_point::population::decomposition_evolution(
        &mut search,
        None,
        &mut ChaCha8Rng::seed_from_u64(7),
        &controls,
        None,
    )?;
    designopt_examples::pareto_search_demo::show_distance_archive(&out, &full)?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput) -> Result<()> {
    let initial = array![[3., 1.], [2., 1.], [5., 0.], [4., 3.]];
    let bounds = DesignBox::new(array![0., 0.], array![5., 4.])?;
    let mut objective = |point: ArrayView1<'_, f64>| Ok(point.to_owned());
    let mut residual =
        |point: ArrayView1<'_, f64>| ConstraintResiduals::new(array![2. - point.sum()], array![]);
    let mut constraint =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.)?)?;
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraint);
    let options = DecompositionEvolutionOptions {
        weights: Some(array![[2., 2.], [1., 3.], [3., 1.], [4., 0.]]),
        neighborhood_size: Some(3),
        neighborhood_probability: 1.,
        variation: DecompositionVariation::Differential,
        differential_weight: Some(1.),
        mutation_rate: Some(0.),
        max_iterations: 1,
        ..Default::default()
    };
    // This seed selects B first and C second for the differential step.
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let result =
        decomposition_evolution(&mut problem, Some(initial.view()), &mut rng, &options, None)?;
    let [generation] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Expected one full generation.".into(),
        ));
    };
    let weights = generation.weights.as_ref().expect("retained weights");
    let parents = generation.parents.as_ref().expect("retained parents");
    let changes = generation
        .replacements
        .as_ref()
        .expect("retained replacements");
    let first = &generation.offspring.as_ref().expect("retained children")[0];
    let child = first.objectives.as_ref().expect("evaluated objectives");
    let old_ideal = initial.fold_axis(Axis(0), f64::INFINITY, |a, b| a.min(*b));
    let ideal = Array1::from_shape_fn(2, |j| old_ideal[j].min(child[j]));
    let distance = |i| {
        let delta = &weights.row(i) - &weights.row(0);
        delta.dot(&delta)
    };
    if !(distance(1) == distance(2)
        && distance(2) < distance(3)
        && parents.row(0) == array![1, 2]
        && first.physically_feasible
        && child.view() == &initial.row(0) + &initial.row(1) - initial.row(2)
        && old_ideal == array![2., 0.]
        && ideal == array![0., 0.]
        && generation.ideal_point.as_ref() == Some(&ideal))
    {
        return Err(DesignOptError::Numerical(
            "The first child must use B and C and move the ideal point to the origin.".into(),
        ));
    }
    let score = |slot: usize, point: ArrayView1<'_, f64>, reference: &Array1<f64>| {
        (weights[[slot, 0]] * (point[0] - reference[0]))
            .max(weights[[slot, 1]] * (point[1] - reference[1]))
    };
    let old_score = score(0, initial.row(0), &old_ideal);
    let scores: [Comparison; 3] = std::array::from_fn(|i| Comparison {
        current: score(i, initial.row(i), &ideal),
        child: score(i, child.view(), &ideal),
        replaced: changes.row(0).iter().any(|&slot| slot == i as i64),
    });
    if !(scores.iter().all(|s| s.replaced == (s.child < s.current))
        && scores[0].replaced
        && !scores[1].replaced
        && scores[2].replaced
        && old_score < scores[0].child)
    {
        return Err(DesignOptError::Numerical(
            "Updating the ideal point must make the child win A and C.".into(),
        ));
    }

    say!(
        out,
        "The first child {child} moves the ideal point from {old_ideal} to {ideal}."
    );
    say!(
        out,
        "Slot A had score {old_score:.2} at the old ideal point."
    );
    for (i, slot) in ["A", "B", "C"].iter().enumerate() {
        say!(
            out,
            "Slot {slot} weights {}   Current score {:.2}   Child score {:.2}",
            weights.row(i),
            scores[i].current,
            scores[i].child
        );
    }
    say!(
        out,
        "The child replaces A and C. D is outside the neighborhood."
    );
    say!(
        out,
        "After one generation the archive contains {} designs.",
        result.archive.len()
    );
    if out.folder().is_some() {
        let figure = neighborhood_svg(
            &initial, weights, child, &old_ideal, &ideal, old_score, &scores,
        );
        out.write_svg("decomposition_evolution.svg", &figure)?;
    }
    Ok(())
}

/// Place the objective plane and the three score comparisons on separate scales.
fn neighborhood_svg(
    initial: &Array2<f64>,
    weights: &Array2<f64>,
    child: &Array1<f64>,
    old_ideal: &Array1<f64>,
    ideal: &Array1<f64>,
    old_score: f64,
    scores: &[Comparison; 3],
) -> SvgPlot {
    let x = |v: f64| 100. + 79. * v;
    let y = |v: f64| 491. - 79. * v;
    let score_x = |s: f64| 710. + 71. * s;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(item_color(0), 0.84));
    let purple = hex(darker_color(item_color(3), 0.9));
    let ink = "#12283d";
    let gray = "#42566e";
    let title = "One child replaces two designs in MOEA/D";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="680" viewBox="0 0 1100 680">
<title>{title}</title>
<desc>The child lowers the first objective minimum to zero. A’s score increases above the child’s score. The child replaces A and C. B keeps its design and D lies outside the neighborhood.</desc>
<rect width="1100" height="680" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="550" y="42" font-size="28">{title}</text>
<text x="550" y="79" fill="{gray}" font-size="19">Minimize both objectives while keeping their sum at least 2. The child for A competes only in slots A, B and C.</text>
<g font-size="23">
<text x="280" y="143">1. Update the ideal point</text>
<text x="818" y="143">2. Compare scores at the new ideal point</text>
</g>
<g fill="{gray}">
<text x="280" y="179">Take the lowest value seen for each objective.</text>
<text x="818" y="179">s = max{{w<tspan dy="5" font-size="15">1</tspan><tspan dy="-5">(f</tspan><tspan dy="5" font-size="15">1</tspan><tspan dy="-5"> − z</tspan><tspan dy="5" font-size="15">1</tspan><tspan dy="-5">), w</tspan><tspan dy="5" font-size="15">2</tspan><tspan dy="-5">(f</tspan><tspan dy="5" font-size="15">2</tspan><tspan dy="-5"> − z</tspan><tspan dy="5" font-size="15">2</tspan><tspan dy="-5">)}}. Lower scores win.</tspan></text>
</g>
<g font-size="16">"##
    );
    for tick in 0..=5 {
        let u = x(f64::from(tick));
        write!(
            svg,
            r##"<path d="M{u} 216V491" stroke="#e1e6eb"/>
<text x="{u}" y="553">{tick}</text>"##
        )
        .unwrap();
    }
    for tick in 0..=3 {
        let v = y(f64::from(tick));
        write!(
            svg,
            r##"<path d="M79 {v}H517" stroke="#e1e6eb"/>
<text x="65" y="{}">{tick}</text>"##,
            v + 5.
        )
        .unwrap();
    }
    for tick in 0..=4 {
        let u = score_x(f64::from(tick));
        write!(
            svg,
            r##"<path d="M{u} 304V529" stroke="#e1e6eb"/>
<text x="{u}" y="553">{tick}</text>"##
        )
        .unwrap();
    }
    let (a, b) = (x(old_ideal[0]), x(ideal[0]));
    let baseline = y(ideal[1]);
    let (cx, cy) = (x(child[0]), y(child[1]));
    write!(
        svg,
        r##"</g>
<text x="298" y="584">First objective f<tspan dy="5" font-size="15">1</tspan></text>
<text transform="translate(30 367) rotate(-90)">Second objective f<tspan dy="5" font-size="15">2</tspan></text>
<text x="852" y="584">Tchebycheff score</text>
<path d="M{b} {baseline}V{cy}L{a} {baseline}Z" fill="#eff3f7"/>
<path d="M{cx} {cy}L{a} {baseline}" stroke="#8193a6" stroke-dasharray="7 5" stroke-width="2"/>
<text x="144" y="440" fill="{gray}" font-size="17">Sum<tspan x="144" dy="21">below 2</tspan></text>
<path d="M{a} {baseline}H{}" stroke="{ink}" stroke-width="3"/>
<path transform="translate({b} {baseline})" d="M10 0L23 -6V6Z"/>
<g fill="white" stroke="{ink}" stroke-width="2.5">
<rect x="-7" y="-7" width="14" height="14" transform="translate({a} {baseline})"/>
<rect x="-7" y="-7" width="14" height="14" transform="translate({b} {baseline})"/>
</g>
<g font-size="17">
<text x="{a}" y="518">Old ideal</text>
<text x="{b}" y="518">New ideal z</text>
<path transform="translate({cx} {cy})" d="M0 -11L11 0L0 11L-11 0Z" fill="{purple}"/>
<text x="{}" y="{}" text-anchor="start" fill="{purple}" font-size="19">Child for A</text>
</g>
<g stroke="white" stroke-width="4" paint-order="stroke" fill="{gray}" font-size="17">
<text x="392" y="288" font-size="19">Weights ({}, {})</text>
<text x="392" y="311">Outside A’s neighborhood</text>
</g>"##,
        b + 20.,
        cx + 17.,
        cy - 7.,
        weights[[3, 0]],
        weights[[3, 1]]
    )
    .unwrap();
    for (i, label) in ["A", "B", "C", "D"].iter().enumerate() {
        let (u, v) = (x(initial[[i, 0]]), y(initial[[i, 1]]));
        let fill = if i == 3 { gray } else { blue.as_str() };
        write!(
            svg,
            r#"<circle cx="{u}" cy="{v}" r="9" fill="{fill}"/>
<text x="{u}" y="{}" fill="{fill}" font-size="20" stroke="white" stroke-width="4" paint-order="stroke">{label}</text>"#,
            v - 17.
        )
        .unwrap();
    }

    write!(
        svg,
        r##"<text x="615" y="241" font-size="19" fill="{gray}">Weights (w<tspan dy="5" font-size="15">1</tspan><tspan dy="-5">, w</tspan><tspan dy="5" font-size="15">2</tspan><tspan dy="-5">)</tspan></text>
<path d="M540 255H690" stroke="#aebdcb" stroke-width="1.5"/>
<circle cx="744" cy="235" r="7" fill="{blue}"/>
<path transform="translate(924 235)" d="M0 -10L10 0L0 10L-10 0Z" fill="{purple}"/>
<g text-anchor="start">
<text x="761" y="241">Current design</text>
<text x="942" y="241">Child for A</text>
</g>"##
    )
    .unwrap();
    for (i, label) in ["A", "B", "C"].iter().enumerate() {
        let v = 323 + i * 86;
        let s = &scores[i];
        let (current, candidate) = (score_x(s.current), score_x(s.child));
        let (decision, color) = if s.replaced {
            ("Replace", &purple)
        } else {
            ("Keep", &blue)
        };
        write!(
            svg,
            r##"<g transform="translate(0 {v})">
<text x="615" y="-6" font-size="20">Slot {label}</text>
<text x="615" y="19" fill="{gray}" font-size="19">({:.2}, {:.2})</text>
<path d="M{current} 0H{candidate}" stroke="#aebdcb" stroke-width="3"/>
<circle cx="{current}" cy="0" r="7" fill="{blue}"/>
<path transform="translate({candidate} 0)" d="M0 -10L10 0L0 10L-10 0Z" fill="{purple}"/>
<text x="{candidate}" y="28" fill="{purple}" font-size="17" stroke="white" stroke-width="4" paint-order="stroke">{:.2}</text>
<text x="1041" y="6" fill="{color}">{decision}</text>"##,
            weights[[i, 0]],
            weights[[i, 1]],
            s.child
        )
        .unwrap();
        if i == 0 {
            let old = score_x(old_score);
            write!(svg,r#"<g fill="{blue}" font-size="18">
<circle cx="{old}" cy="0" r="7" fill="white" stroke="{blue}" stroke-width="2.5"/>
<path transform="translate({old} 0)" d="M6 -6Q35 -35 61 -9" fill="none" stroke="{blue}" stroke-width="2.2"/>
<path transform="translate({current} 0)" d="M-7 -6L-19 -9L-12 -17Z"/>
<text x="{old}" dx="-12" y="-34">old {old_score:.2}</text>
<text x="{current}" dx="12" y="-34">new {:.2}</text>
</g>"#,s.current).unwrap();
        } else {
            write!(
                svg,
                r#"<text x="{current}" y="-16" fill="{blue}" font-size="17">{:.2}</text>"#,
                s.current
            )
            .unwrap();
        }
        svg.push_str("</g>");
    }
    write!(svg,r#"<text x="550" y="628" font-size="19">Moving the ideal point raises A’s score from {old_score:.2} to {:.2}. The child scores {:.2} in A.</text>
<text x="550" y="656" font-size="19">The child replaces the designs in A and C. B keeps its design.</text>
</g></svg>"#,scores[0].current,scores[0].child).unwrap();
    SvgPlot {
        svg,
        plotted: initial.nrows() + 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
