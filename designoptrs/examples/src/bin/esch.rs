//! See how one Cauchy mutation lets a child beat both parents.
//!
//! The evolutionary strategy with Cauchy distribution (ESCH) minimizes
//! `f(x, y, z) = x² + y² + z²` over integers from −5 to 5.
//! Each generation makes one child from two parents. The two designs with the
//! lowest costs survive. The figure follows the first generation.
//!
//! Single-point recombination cuts after y. The child copies x and y from
//! parent A (1, −4, 2) and z from parent B (2, 2, 3). The formula gives
//! the child (1, −4, 3) a cost of 26. Without mutation both parents would
//! survive. The solver evaluates the child only after mutation.
//!
//! Mutation replaces y with a fresh draw centered at the interval midpoint.
//! The Cauchy scale is one tenth of the interval width, so it equals 1 here.
//! On [−5, 5] the density is proportional to `1 / (1 + y²)`. Draws near zero
//! are most likely, but the tails still give distant values a chance.
//! The solver rounds the draw to the nearest integer. The area from 0.5
//! to 1.5 gives the probability of replacing y with 1.
//!
//! Replaying the saved random state recovers the draw before rounding.
//! It is about 0.62, so the new y is 1. This changes the contribution of
//! y from 16 to 1. The child wins with cost 11. Parent B survives at 17
//! and parent A leaves at 21. See [`designopt_point::population::esch()`].
//!
//! Does the winning child stay in the population in the next generation?
//! Run `cargo run -p designopt-examples --bin esch` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, population_views::show_domain, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::OptimizationStatus;
use designopt_point::population::{
    EschIteration, EschOptions, PopulationDetails, PopulationProblem, esch,
};
use ndarray::{ArrayView1, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Check one child's inheritance, Cauchy replacement and final rank.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Follow a child through one ESCH generation.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut sphere = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
    let bounds = DesignBox::new(array![-5., -5., -5.], array![5., 5., 5.])?;
    let mut problem = PopulationProblem::new(&mut sphere, &bounds);
    problem.integer_variables = vec![0, 1, 2];
    let starts = array![[1., -4., 2.], [2., 2., 3.]];
    let options = EschOptions {
        population_size: 2,
        offspring_count: 1,
        mutation_count: Some(1),
        max_iterations: 40,
        ..Default::default()
    };
    let result = esch(
        &mut problem,
        Some(starts.view()),
        &mut ChaCha8Rng::seed_from_u64(96_880),
        &options,
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    explain_steps(&out, &bounds, &starts, &options, &result)?;

    show_domain(&out, "ESCH", &result, |x| x.dot(&x), 0., None)?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    bounds: &DesignBox,
    starts: &ndarray::Array2<f64>,
    options: &EschOptions,
    result: &designopt_point::population::FeasiblePopulationResult,
) -> Result<()> {
    if result.public_status() != OptimizationStatus::MaxIterations
        || result.success
        || result.counts.objective
            != options.population_size + options.max_iterations * options.offspring_count
        || result.history.len() != options.max_iterations
    {
        return Err(DesignOptError::Numerical(
            "The run must evaluate two parents and one child per generation.".into(),
        ));
    }
    let (Some(PopulationDetails::Esch(step)), Some(mut replay)) =
        (&result.history[0].details, result.initial_rng_state.clone())
    else {
        return Err(DesignOptError::Numerical(
            "Missing ESCH generation or random state.".into(),
        ));
    };

    // Both parents were supplied. Replay the parent, cut and mutation choices
    // to recover the uniform probability that generated the replacement.
    let first = replay.random_range(0..options.population_size);
    let second = replay.random_range(0..options.population_size);
    let cut = replay.random_range(1..=bounds.dimension());
    let row = replay.random_range(0..options.offspring_count);
    let column = replay.random_range(0..bounds.dimension());
    let draw = ((2. * replay.random::<f64>() - 1.) * 5_f64.atan()).tan();
    // Integrating 1 / (1 + y²) gives atan(y). Normalize by the area on [−5, 5].
    let probability = (1.5_f64.atan() - 0.5_f64.atan()) / (2. * 5_f64.atan());
    if !((first, second, cut, row, column) == (0, 1, 2, 0, 1)
        && step.starting_population == starts
        && step.parent_indices == array![[first, second]]
        && step.crossover_points == [cut]
        && step.offspring == array![[1., -4., 3.]]
        && step.mutation_indices == array![[row, column]]
        && draw > 0.5
        && draw < 1.5
        && step.mutation_values == [draw.round_ties_even()]
        && step.mutated == array![[1., 1., 3.]])
    {
        return Err(DesignOptError::Numerical(
            "The cut must follow y, and the Cauchy draw must round to 1.".into(),
        ));
    }

    let (Some([a, b]), Some([winner, runner_up]), &[child_cost]) = (
        result.initial_population.as_deref(),
        result.history[0].population.as_deref(),
        step.offspring_objectives.as_slice(),
    ) else {
        return Err(DesignOptError::Numerical(
            "Missing parents, child or survivors.".into(),
        ));
    };
    let (Some(a_cost), Some(b_cost)) = (a.objective_value, b.objective_value) else {
        return Err(DesignOptError::Numerical("Missing parent costs.".into()));
    };
    let before = step.offspring.row(0).mapv(|v| v * v).sum();
    let costs = [a_cost, b_cost, child_cost];
    let mut order = [0_usize, 1, 2];
    order.sort_by(|&i, &j| costs[i].total_cmp(&costs[j]));
    if !(before == 26.
        && costs == [21., 17., 11.]
        && step.survivor_indices == order[..2]
        && winner.point == step.mutated.row(0)
        && runner_up.point == b.point
        && result.history[0].best_feasible.as_ref().is_some_and(|row| {
            row.point == winner.point && row.objective_value == Some(child_cost)
        }))
    {
        return Err(DesignOptError::Numerical(
            "The child and parent B must survive in that order.".into(),
        ));
    }
    say!(out, "Parent A costs {a_cost}. Parent B costs {b_cost}.");
    say!(
        out,
        "The cut after y gives (1, -4, 3). Its cost would be {before}."
    );
    say!(out, "Without mutation, both parents would survive.");
    say!(
        out,
        "The Cauchy draw {draw:.3} rounds to 1. The chance of 1 is {:.1}%.",
        100. * probability
    );
    say!(
        out,
        "Replacing -4 with 1 gives (1, 1, 3) with cost {child_cost}."
    );
    say!(out, "The child and parent B survive the first generation.");
    if out.folder().is_some() {
        out.write_svg(
            "esch.svg",
            &selection_svg(step, costs, before, draw, probability),
        )?;
    }
    Ok(())
}

/// Compare the inherited coordinates with the replacement and its probability.
fn selection_svg(
    step: &EschIteration,
    costs: [f64; 3],
    before: f64,
    draw: f64,
    probability: f64,
) -> SvgPlot {
    let [a, b, child] = costs;
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#205d94";
    let gold = "#895700";
    let green = "#146340";
    let title = "How can one ESCH mutation move a child from last to first?";
    let percent = 100. * probability;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="800" viewBox="0 0 1400 800">
<title>{title}</title>
<desc>The child inherits x and y from A and z from B. A draw of {draw:.2} replaces −4 with 1. Its cost falls from a calculated {before} to an observed {child}. The child and parent B survive.</desc>
<rect width="1400" height="800" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="700" y="51" font-size="32">{title}</text>
<text x="700" y="108" fill="{gray}" font-size="22">Minimize <tspan font-style="italic">x</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> + </tspan><tspan font-style="italic">y</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> + </tspan><tspan font-style="italic">z</tspan><tspan dy="-8" font-size="15">2</tspan><tspan dy="8"> over integers from −5 to 5. The two lowest costs survive.</tspan></text>
<g font-size="25">
<text x="370" y="187">Crossover, mutation and selection</text>
<text x="1095" y="187">Replace <tspan font-style="italic">y</tspan> with a truncated Cauchy draw</text>
</g>
<g fill="{gray}" font-size="22">
<text x="42" y="243" text-anchor="start">Design</text>
<text x="236" y="243" font-style="italic">x</text>
<text x="303" y="243" font-style="italic">y</text>
<text x="350" y="223" font-size="20">Cut</text>
<text x="396" y="243" font-style="italic">z</text>
<text x="486" y="243">Cost</text>
<text x="620" y="243">Selection</text>
</g>
<path d="M35 270H704M35 406H704" stroke="#b6c6d3" stroke-width="1.6"/>
<path d="M350 241V493" stroke="{gray}" stroke-width="2.2" stroke-dasharray="9 4"/>
<g text-anchor="start" font-size="22">
<text x="42" y="312">Parent A</text>
<text x="42" y="377">Parent B</text>
<text x="42" y="452">Child before<tspan x="42" dy="22">mutation</tspan></text>
<text x="42" y="531">Child after<tspan x="42" dy="22">mutation</tspan></text>
</g>"##
    );
    for (y, point, cost, colors, index) in [
        (
            305,
            step.starting_population.row(0),
            a,
            [blue, blue, ink],
            Some(0),
        ),
        (
            370,
            step.starting_population.row(1),
            b,
            [ink, ink, gold],
            Some(1),
        ),
        (456, step.offspring.row(0), before, [blue, blue, gold], None),
        (
            535,
            step.mutated.row(0),
            child,
            [blue, green, gold],
            Some(2),
        ),
    ] {
        for ((x, value), color) in [236, 303, 396].into_iter().zip(point).zip(colors) {
            let fill = if color == blue {
                "#e1edf8"
            } else if color == gold {
                "#fff0ce"
            } else if color == green {
                "#c5ecd8"
            } else {
                "white"
            };
            let label = value.to_string().replace('-', "−");
            write!(
                svg,
                r#"<rect x="{}" y="{}" width="59" height="53" fill="{fill}"/>
<text x="{x}" y="{}" fill="{color}" font-size="25">{label}</text>"#,
                x - 30,
                y - 26,
                y + 7
            )
            .unwrap();
        }
        let (verdict, color) = match index {
            None => ("Not evaluated", gray),
            Some(i) if step.survivor_indices.contains(&i) => {
                write!(
                    svg,
                    r##"<rect x="573" y="{}" width="94" height="33" fill="#e9eef4"/>"##,
                    y - 16
                )
                .unwrap();
                ("Survives", ink)
            }
            Some(_) => ("Removed", ink),
        };
        let cost_y = if index.is_none() {
            write!(
                svg,
                r#"<text x="486" y="{}" font-size="18" fill="{gray}">Would be</text>"#,
                y - 7
            )
            .unwrap();
            y + 20
        } else {
            y + 7
        };
        write!(
            svg,
            r#"<text x="486" y="{}" font-size="25" fill="{color}">{cost}</text>
<text x="620" y="{}" fill="{color}">{verdict}</text>"#,
            cost_y,
            y + 6
        )
        .unwrap();
    }

    let x = |v: f64| 1095. + 51. * v;
    let y = |density: f64| 560. - 830. * density;
    let density = |v: f64| 1. / (2. * 5_f64.atan() * (1. + v * v));
    let mut curve = String::new();
    let mut area = String::new();
    for i in -500..=500 {
        let v = f64::from(i) / 100.;
        let point = format!("{:.2},{:.2} ", x(v), y(density(v)));
        curve.push_str(&point);
        if (0.5..=1.5).contains(&v) {
            area.push_str(&point);
        }
    }
    let px = x(draw);
    let py = y(density(draw));
    let left = x(0.5);
    let right = x(1.5);
    let arrow_x = px + 10.;
    let arrow_y = py - 5.;
    write!(svg, r##"<polygon points="{left},560 {area}{right},560" fill="#a6dfc3"/>
<polyline points="{curve}" stroke="{ink}" stroke-width="3.8" fill="none" stroke-linejoin="round"/>
<path d="M840 560H1350" stroke="{gray}" stroke-width="1.7"/>
<text x="1095" y="618" font-size="22">Draw before rounding</text>
<text transform="translate(773 386) rotate(-90)" font-size="22">Probability density</text>
<text x="943" y="285" fill="{ink}">Range [−5, 5]<tspan x="943" dy="25">Midpoint 0</tspan><tspan x="943" dy="25">Scale 1 (10% of width)</tspan></text>
<circle cx="{px}" cy="{py}" r="8" fill="{green}" stroke="white" stroke-width="2"/>
<text x="1254" y="274" fill="{green}">Draw {draw:.2}<tspan x="1254" dy="25">rounds to 1</tspan></text>
<path d="M1197 308L{arrow_x} {arrow_y}m6 -9l-6 9l11 1" fill="none" stroke="{green}" stroke-width="2.2"/>
<g fill="{gray}" font-size="20">"##).unwrap();
    for tick in -5..=5 {
        let label = tick.to_string().replace('-', "−");
        write!(
            svg,
            r#"<text x="{}" y="591">{label}</text>"#,
            x(f64::from(tick))
        )
        .unwrap();
    }
    for tick in 0..=4 {
        let value = f64::from(tick) / 10.;
        write!(
            svg,
            r#"<text x="824" y="{}" text-anchor="end">{value:.1}</text>"#,
            y(value) + 7.
        )
        .unwrap();
    }
    write!(svg, r#"</g>
<text x="370" y="665">The child inherits <tspan font-style="italic">x</tspan> and <tspan font-style="italic">y</tspan> from A and <tspan font-style="italic">z</tspan> from B.</text>
<text x="370" y="691">Without mutation, both parents would survive.</text>
<text x="1095" y="665">Draws between 0.5 and 1.5 round to 1.</text>
<text x="1095" y="691">The shaded area gives their probability of {percent:.1}%.</text>
<text x="700" y="772" font-size="26" fill="{green}">The child wins with cost {child} and replaces parent A ({a}). Parent B survives at {b}.</text>
</g></svg>"#).unwrap();
    SvgPlot {
        svg,
        plotted: 3,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
