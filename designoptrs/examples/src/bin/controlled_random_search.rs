//! See how controlled random search uses a rejected reflection.
//!
//! Four designs compete to minimize the squared distance to the origin.
//! The best member and two random members form a triangle, the simplex in two dimensions.
//! Reflecting one vertex through the midpoint of the opposite edge gives the first trial.
//! It falls outside the circle through the worst member, so its objective is too high.
//!
//! Local mutation starts at the best member and moves away from the rejected reflection.
//! Each coordinate uses an independent random fraction of the displacement.
//! The shaded rectangle shows the range of possible mutations. The recorded mutation
//! replaces the worst member while the best member keeps its lead.
//! See [`designopt_point::population::controlled_random_search()`] for the selection rule.
//!
//! Find a later reflection that succeeds without local mutation.
//! Run `cargo run -p designopt-examples --bin controlled_random_search` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, population_views::show_domain, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, darker_color, item_color};
use designopt_point::population::{
    ControlledRandomSearchIteration, ControlledRandomSearchOptions, PopulationDetails,
    PopulationProblem, controlled_random_search,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Follow the first iteration and check the strict replacement decision.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false).read_env(
        "Compare a simplex reflection and a local mutation in controlled random search.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![-5., -5.], array![5., 5.])?;
    let initial = array![[1., 0.], [1., 2.], [-2., 1.], [-2., -2.]];
    let options = ControlledRandomSearchOptions {
        population_size: Some(initial.nrows()),
        max_iterations: 60,
        ..Default::default()
    };
    let mut sphere = |point: ArrayView1<'_, f64>| Ok(point.dot(&point));
    let result = controlled_random_search(
        &mut PopulationProblem::new(&mut sphere, &bounds),
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(56),
        &options,
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    explain_steps(&out, &initial, &result)?;

    show_domain(
        &out,
        "Controlled random search",
        &result,
        |x| x.dot(&x),
        0.,
        None,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    initial: &ndarray::Array2<f64>,
    result: &designopt_point::population::FeasiblePopulationResult,
) -> Result<()> {
    let sphere = |point: ArrayView1<'_, f64>| point.dot(&point);
    let [record, ..] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Expected one completed iteration.".into(),
        ));
    };
    let Some(PopulationDetails::ControlledRandomSearch(step)) = &record.details else {
        return Err(DesignOptError::Numerical(
            "Missing simplex and trial history.".into(),
        ));
    };
    if step.simplex_indices != [0, 1, 2] || step.trials.nrows() != 2 {
        return Err(DesignOptError::Numerical(
            "Expected the sampled triangle to give a rejected reflection.".into(),
        ));
    }

    let best = initial.row(0);
    let cutoff = sphere(initial.row(step.worst_index));
    let reflection = step.trials.row(0);
    let mutation = step.trials.row(1);
    let factors = (&mutation - &best) / (&best - &reflection);
    let failed = step.trial_objectives[0];
    let accepted = step.trial_objectives[1];
    if !(reflection == &best + &initial.row(1) - initial.row(2)
        && factors.iter().all(|u| (0.0..1.0).contains(u))
        && failed == sphere(reflection)
        && accepted == sphere(mutation)
        && failed > cutoff
        && cutoff > accepted
        && accepted > sphere(best)
        && step.accepted
        && record
            .population
            .as_ref()
            .is_some_and(|rows| rows[step.worst_index].point == mutation)
        && record
            .best_feasible
            .as_ref()
            .is_some_and(|row| row.point == best))
    {
        return Err(DesignOptError::Numerical(
            "Only the mutation should beat the worst member and replace it.".into(),
        ));
    }

    say!(
        out,
        "The reflection at {reflection} gives {failed}. It must beat {cutoff} to replace the worst member."
    );
    say!(
        out,
        "From the best member at {best}, scale the displacement away from the reflection by {:.3} in x and {:.3} in y.",
        factors[0],
        factors[1]
    );
    say!(
        out,
        "The mutation at {mutation:.3} gives {accepted:.3}. It replaces the worst member."
    );
    say!(
        out,
        "The best member stays at {best} after the first iteration."
    );
    if out.folder().is_some() {
        out.write_svg("controlled_random_search.svg", &trials_svg(step, cutoff))?;
    }
    Ok(())
}

/// Draw the replacement circle, the sampled simplex and both trials at the same scale.
fn trials_svg(step: &ControlledRandomSearchIteration, cutoff: f64) -> SvgPlot {
    let screen = |x: f64, y: f64| (466.0 + 96.0 * x, 390.0 - 96.0 * y);
    let point = |p: ArrayView1<'_, f64>| screen(p[0], p[1]);
    let [best, other, vertex] =
        [0, 1, 2].map(|i| step.starting_population.row(step.simplex_indices[i]));
    let (bx, by) = point(best);
    let (ox, oy) = point(other);
    let (vx, vy) = point(vertex);
    let (wx, wy) = point(step.starting_population.row(step.worst_index));
    let (cx, cy) = point(((&best + &other) / 2.0).view());
    let (rx, ry) = point(step.trials.row(0));
    let (mx, my) = point(step.trials.row(1));
    let radius = cutoff.sqrt() * 96.0;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let green = hex(GOOD_COLOR);
    let green_text = hex(darker_color(GOOD_COLOR, 0.70));
    let ink = "#12283d";
    let gray = "#425872";
    let title = "Controlled random search tries local mutation after reflection fails";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="750" viewBox="0 0 1060 750">
<title>{title}</title>
<desc>The reflected vertex lies outside the circle through the worst member. The local mutation falls inside and replaces that member.</desc>
<rect width="1060" height="750" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="530" y="37" font-size="26">{title}</text>
<text x="530" y="69" fill="{gray}" font-size="19">For <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>, <tspan font-style="italic">y</tspan>) <tspan stroke="{gray}" stroke-width="0.6">=</tspan> <tspan font-style="italic">x</tspan><tspan dy="-7" font-size="14">2</tspan><tspan dy="7" stroke="{gray}" stroke-width="0.6"> + </tspan><tspan font-style="italic">y</tspan><tspan dy="-7" font-size="14">2</tspan><tspan dy="7">, only trials inside the circle beat the worst member (<tspan font-style="italic">f</tspan> <tspan stroke="{gray}" stroke-width="0.6">=</tspan> {cutoff}).</tspan></text>
<rect x="74" y="96" width="968" height="588" fill="none" stroke="#cdd8e3"/>
<circle cx="466" cy="390" r="{radius}" stroke="#8798ab" fill="#f7f9fc" stroke-width="2"/>
<path d="M{bx} {by}L{ox} {oy}L{vx} {vy}Z" fill="#dbeaf6" stroke="{blue}" stroke-width="2.5"/>
<rect x="{}" y="{by}" width="{}" height="{}" fill="#e1f3e7" stroke="{green}" stroke-width="2.5" stroke-dasharray="4 4"/>
<path d="M{rx} {ry}L{bx} {by}" fill="none" stroke="{gray}" stroke-width="2" stroke-dasharray="8 6"/>"##,
        2.0 * bx - rx,
        rx - bx,
        by - ry
    );
    for (x, y, end_x, end_y, gap, color) in [
        (vx, vy, rx, ry, 29., &purple),
        (bx, by, mx, my, 17., &green),
    ] {
        let angle = (end_y - y).atan2(end_x - x).to_degrees();
        let length = (end_y - y).hypot(end_x - x) - gap;
        write!(
            svg,
            r#"<g transform="translate({x} {y}) rotate({angle})">
<path d="M0 0H{}" stroke="{color}" stroke-width="4"/>
<path transform="translate({length} 0)" d="M0 0L-18 8L-18 -8Z" fill="{color}"/></g>"#,
            length - 10.
        )
        .unwrap();
    }
    for (x, y, color) in [
        (vx, vy, blue.as_str()),
        (bx, by, &blue),
        (ox, oy, &blue),
        (wx, wy, gray),
    ] {
        write!(
            svg,
            r#"<circle cx="{x}" cy="{y}" r="9" stroke="white" fill="{color}" stroke-width="2"/>"#
        )
        .unwrap();
    }
    write!(svg, r##"<g stroke="white" stroke-width="2">
<rect x="{}" y="{}" width="16" height="16" fill="{ink}"/>
<path transform="translate({mx} {my})" d="M0 -12L12 0L0 12L-12 0Z" fill="{green}"/>
<path transform="translate({rx} {ry})" d="M-10 -10L10 10M-10 10L10 -10" stroke-width="10"/>
<path transform="translate({rx} {ry})" d="M-10 -10L10 10M-10 10L10 -10" stroke="{purple}" stroke-width="6"/>
</g>
<path d="M214 253L{vx} {}" fill="none" stroke="{blue}" stroke-width="1.5"/>
<g fill="#265c90">
<text x="225" y="243" text-anchor="end">Vertex to reflect</text>
<text x="551" y="179" text-anchor="end">Second vertex on the edge</text>
<text x="580" y="411" text-anchor="start">Best member<tspan x="580" dy="24"><tspan font-style="italic">f</tspan> <tspan stroke="#265c90" stroke-width="0.6">=</tspan> {}</tspan></text>
</g>
<text x="578" y="273" text-anchor="start">Edge midpoint</text>
<text x="254" y="579" text-anchor="end" fill="{gray}">Worst member<tspan x="254" dy="24"><tspan font-style="italic">f</tspan> <tspan stroke="{gray}" stroke-width="0.6">=</tspan> {cutoff}</tspan></text>
<text x="850" y="222" fill="{purple}" font-size="20">Step 1. Rejected reflection<tspan x="850" dy="27"><tspan font-style="italic">f</tspan> <tspan stroke="{purple}" stroke-width="0.6">=</tspan> {} &gt; {cutoff}</tspan></text>
<text x="465" y="462" fill="{green_text}">Mutation range</text>
<path d="M{mx} {}V501L345 526" fill="none" stroke="{green_text}" stroke-width="1.5"/>
<text x="434" y="533" fill="{green_text}" font-size="20">Accepted mutation<tspan x="434" dy="26"><tspan font-style="italic">f</tspan> <tspan stroke="{green_text}" stroke-width="0.6">=</tspan> {:.3} &lt; {cutoff}</tspan>
<tspan x="434" dy="26" font-size="18">It replaces the worst member.</tspan></text>
<text x="886" y="406" fill="{green_text}" font-size="20">Step 2. Local mutation</text>
<text x="886" y="438" fill="{gray}">From the best member,
<tspan x="886" dy="25">move away from the reflection</tspan>
<tspan x="886" dy="25">along each axis.</tspan>
<tspan x="886" dy="33">Scale each dashed-line</tspan>
<tspan x="886" dy="25">component by an independent</tspan>
<tspan x="886" dy="25">random fraction in [0, 1).</tspan></text>
<g fill="{gray}" font-size="16">"##,
        cx - 8.0, cy - 8.0, vy - 10.0, best.dot(&best), step.trial_objectives[0], my + 13.0, step.trial_objectives[1]
    ).unwrap();
    for tick in -3..=5 {
        let (x, y) = screen(f64::from(tick), f64::from(tick));
        let label = tick.to_string().replace(
            '-',
            &format!(r#"<tspan stroke="{gray}" stroke-width="0.65">−</tspan>"#),
        );
        write!(svg, r#"<text x="{x}" y="705">{label}</text>"#).unwrap();
        if tick <= 3 {
            write!(svg, r#"<text x="48" y="{}">{label}</text>"#, y + 6.0).unwrap();
        }
    }
    svg.push_str(r#"</g><text x="562" y="735" font-style="italic">x</text><text x="18" y="396" font-style="italic">y</text></g></svg>"#);
    SvgPlot {
        svg,
        plotted: step.starting_population.nrows() + step.trials.nrows(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
