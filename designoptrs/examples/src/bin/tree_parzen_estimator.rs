//! See why the largest probability ratio wins a Parzen search step.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin tree_parzen_estimator`.
//! A plain run saves `Console Output.txt` and `tree_parzen_estimator.svg` below
//! `RESULTS` and opens the figure index. Use `--no-show` to keep it closed.
//! Use `--no-save` to check the calculation without writing files.
//!
//! The tree-structured Parzen estimator minimizes `f(x) = (x - 4)^2` over
//! integers from 0 to 8. The initial designs 0, 1, 2 and 7 cost 16, 9, 4 and 9.
//! The lowest-cost quarter contains only x = 2. The solver draws five
//! candidates from the model of that quarter. It evaluates the draw with
//! the largest probability ratio between this model and the model of the rest.
//!
//! Each model averages Gaussian kernels at its observations and a broad
//! kernel at 4 with standard deviation 9. The integer bins span [-0.5, 8.5].
//! Each observation uses its larger gap to a neighboring center as its standard
//! deviation, with a floor of `9 / (number of kernels + 1)`.
//! For the lower group, the gap from 2 to 4 is 2. The floor raises it to 3.
//! For the rest, the centers 0, 1 and 7 have gaps 1, 3 and 3. The floor is 1.8.
//! This lesson integrates each kernel over the candidate bins and checks the
//! ratios against the scores from [`designopt_point::tree_parzen_estimator`].

//!
//! The full search minimizes (2x - 1.25)² on [0, 1]. Its minimum is zero at 0.625.
//! Only selected trials add observations. The dashboard follows the best measured cost.
//! Try gamma = 0.4. How many observations enter the lower group?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::tree_parzen_estimator::{TreeParzenEstimatorOptions, tree_parzen_estimator};
use designopt_point::workflow::PointProblem;
use designopt_point::{OptimizationStatus, PointBounds};
use designopt_surrogate::normal_cdf;
use ndarray::{ArrayView1, array};

struct Draw {
    x: f64,
    lower: f64,
    rest: f64,
    ratio: f64,
}

/// Divide the Gaussian mass in one unit bin by the mass of all admissible bins.
fn bin_probability(x: f64, center: f64, deviation: f64) -> f64 {
    let cumulative = |edge: f64| normal_cdf((edge - center) / deviation);
    (cumulative(x + 0.5) - cumulative(x - 0.5)) / (cumulative(8.5) - cumulative(-0.5))
}

/// Compare five recorded scores with the two mixtures for this initial design.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect one Parzen probability ratio decision.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    explain_steps(&out)?;

    use designopt_point::trajectory::RetainedTrajectory;
    let domain = PointBounds::new(array![0.], array![1.])?;
    let bowl = |x: ArrayView1<'_, f64>| (2. * x[0] - 1.25).powi(2);
    let mut measure = |x: ArrayView1<'_, f64>| Ok(bowl(x));
    let mut search = PointProblem::new(&mut measure, domain.clone(), array![0.].view());
    search.initial_design = array![[0.], [0.5], [1.]];
    let controls = TreeParzenEstimatorOptions {
        n_startup: 3,
        seed: 19,
        max_evaluations: 18,
        ..Default::default()
    };
    let full = tree_parzen_estimator(&mut search, &controls, None)?;
    let measured = bowl(full.point.view());
    let best = full
        .observed_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if full.objective_value != Some(best) || measured != best || best >= 0.0625 {
        return Err(DesignOptError::Numerical(
            "The best observation must improve the starting cost.".into(),
        ));
    }
    say!(
        out,
        "Full search {}   {} evaluations   {} model fits   {} scored candidates",
        full.status.as_str(),
        full.counts.objective,
        full.model_fits,
        full.acquisition_rows
    );
    say!(
        out,
        "Best observed x = {:.6} with cost {best:.6}. Distance to 0.625 = {:.5}.",
        full.point[0],
        (full.point[0] - 0.625).abs()
    );
    designopt_examples::gradient_views::show_path(
        &out,
        "Tree-structured Parzen estimator",
        &full.trajectory(),
        &domain,
        bowl,
        &[],
    )?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput) -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] - 4.).powi(2));
    let bounds = PointBounds::new(array![0.], array![8.])?;
    let mut problem = PointProblem::new(&mut cost, bounds, array![0.].view());
    problem.initial_design = array![[0.], [1.], [2.], [7.]];
    problem.integer_variables = vec![0];
    let options = TreeParzenEstimatorOptions {
        gamma: 0.25,
        n_startup: 4,
        n_candidates: 5,
        max_iterations: 1,
        seed: 318,
        ..Default::default()
    };
    let result = tree_parzen_estimator(&mut problem, &options, None)?;
    let [step] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Expected one Parzen trial.".into(),
        ));
    };
    let (Some(points), Some(scores)) = (&step.candidate_points, &step.log_ratios) else {
        return Err(DesignOptError::Numerical(
            "Missing candidate scores.".into(),
        ));
    };
    let ranked: Vec<_> = step
        .ranked_indices
        .iter()
        .map(|&i| result.observed_points[[i, 0]])
        .collect();
    if step.split_index != 1 || ranked != [2., 1., 7., 0.] {
        return Err(DesignOptError::Numerical(
            "Only x = 2 should enter the lowest quarter.".into(),
        ));
    }

    let mut draws = Vec::new();
    for (&x, &score) in points.column(0).iter().zip(scores) {
        let prior = bin_probability(x, 4., 9.);
        let lower = (bin_probability(x, 2., 3.) + prior) / 2.;
        let rest = (bin_probability(x, 0., 1.8)
            + bin_probability(x, 1., 3.)
            + bin_probability(x, 7., 3.)
            + prior)
            / 4.;
        draws.push(Draw {
            x,
            lower,
            rest,
            ratio: score.exp(),
        });
    }
    let choice = &draws[step.trial_index];
    let peak = draws
        .iter()
        .max_by(|a, b| a.lower.total_cmp(&b.lower))
        .unwrap();
    if !(draws.len() == 5
        && draws
            .iter()
            .all(|d| (d.lower / d.rest - d.ratio).abs() < 1e-12 && d.ratio <= choice.ratio)
        && peak.x == 2.
        && choice.x == 4.
        && step.trial_point[0] == choice.x
        && step.trial_value == 0.
        && result.counts.objective == 5
        && result.status == OptimizationStatus::MaxIterations)
    {
        return Err(DesignOptError::Numerical(
            "The probability ratio must select x = 4 for the fifth evaluation.".into(),
        ));
    }
    say!(
        out,
        "The lowest-cost quarter contains x = {}. The rest are {:?}.",
        ranked[0],
        &ranked[1..]
    );
    say!(out, "  x     Lower      Rest     Ratio");
    for d in &draws {
        say!(
            out,
            "{:3}  {:7.2}%  {:7.2}%  {:8.3}",
            d.x,
            100. * d.lower,
            100. * d.rest,
            d.ratio
        );
    }
    say!(
        out,
        "The largest ratio selects x = {}. Its cost is {}.",
        choice.x,
        step.trial_value
    );
    say!(out, "The run stops at its iteration limit.");
    if out.folder().is_some() {
        out.write_svg(
            "tree_parzen_estimator.svg",
            &comparison_svg(&draws, step.trial_index, step.trial_value),
        )?;
    }
    Ok(())
}

/// Keep the same candidate order in both panels and highlight the evaluated draw.
fn comparison_svg(draws: &[Draw], trial_index: usize, trial_value: f64) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#23649b";
    let green = "#147456";
    let x = r#"<tspan font-style="italic">x</tspan>"#;
    let l = r#"<tspan font-style="italic">l</tspan>"#;
    let g = r#"<tspan font-style="italic">g</tspan>"#;
    let choice = &draws[trial_index];
    let mut order: Vec<_> = (0..draws.len()).collect();
    order.sort_by(|&a, &b| draws[a].x.total_cmp(&draws[b].x));
    let winner = order.iter().position(|&i| i == trial_index).unwrap();
    let title = "Parzen search selects the draw with the largest ratio";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="750" viewBox="0 0 1240 750">
<title>{title}</title>
<desc>The lower model gives x = 2 the most probability. Dividing by the other model's probability moves the largest score to x = {winner_x}.</desc>
<defs>
<pattern id="rest" width="9" height="9" patternUnits="userSpaceOnUse">
<rect width="9" height="9" fill="#bb5c1e"/>
<path d="M-1 1L1 -1M-1 10L10 -1M8 10L10 8" stroke="white" stroke-width="1.5"/>
</pattern>
</defs>
<rect width="1240" height="750" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="21">
<text x="620" y="52" font-size="33">{title}</text>
<g fill="{gray}">
<text x="620" y="99">Minimize <tspan font-style="italic">f</tspan>({x}) = ({x} − 4)<tspan dy="-8" font-size="16">2</tspan><tspan dy="8"> over integers</tspan> from 0 to 8. The starting costs are 16 at 0, 9 at 1, 4 at 2 and 9 at 7.</text>
<text x="620" y="131">The solver fits {l} to the lowest-cost quarter ({x} = 2) and {g} to the rest. Both charts show the five draws from {l}.</text>
</g>
<g font-size="25">
<text x="360" y="187">Compare the two models</text>
<text x="942" y="187">Rank the draws by {l}({x}) / {g}({x})</text>
</g>
<g font-size="19" text-anchor="start">
<rect x="193" y="209" width="30" height="19" fill="{blue}"/>
<text x="234" y="225">Lowest-cost quarter {l}</text>
<rect x="436" y="209" width="30" height="19" fill="url(#rest)"/>
<text x="477" y="225">Rest {g}</text>
<path d="M744 219h37" stroke="{ink}" stroke-width="2" stroke-dasharray="8 5"/>
<text x="792" y="225">Equal probabilities</text>
<rect x="985" y="209" width="30" height="19" fill="{green}"/>
<text x="1026" y="225">Selected draw</text>
</g>
<text transform="translate(36 405) rotate(-90)">Probability of drawing {x}</text>"##,
        winner_x = choice.x
    );
    for left in [110, 692] {
        write!(
            svg,
            r##"<g transform="translate({left} 0)">
<rect x="{}" y="255" width="106" height="295" fill="#dff2e9"/>
<text x="250" y="614">Candidate {x}</text>"##,
            winner as f64 * 100. - 3.
        )
        .unwrap();
        for tick in 0..=3 {
            let (y, label) = if left == 110 {
                (550 - 80 * tick, format!("{}%", 5 * tick))
            } else {
                (550 - 95 * tick, format!("{:.1}", f64::from(tick) / 2.))
            };
            write!(
                svg,
                r##"<path d="M0 {y}h500" stroke="#d7e1eb" stroke-width="1.5"/>
<text x="-13" y="{}" text-anchor="end" fill="{gray}" font-size="19">{label}</text>"##,
                y + 6
            )
            .unwrap();
        }
        for (position, &index) in order.iter().enumerate() {
            let d = &draws[index];
            let selected = index == trial_index;
            write!(
                svg,
                r#"<g transform="translate({} 0)">
<text y="579" fill="{gray}">{}</text>"#,
                50 + 100 * position,
                d.x
            )
            .unwrap();
            if left == 110 {
                for (offset, p, color, label) in [
                    (-22, d.lower, blue, blue),
                    (22, d.rest, "url(#rest)", "#994410"),
                ] {
                    let height = 1600. * p;
                    write!(
                        svg,
                        r#"<rect x="{}" y="{}" width="36" height="{height}" fill="{color}"/>"#,
                        offset - 18,
                        550. - height
                    )
                    .unwrap();
                    if selected {
                        write!(svg, r#"<text x="{offset}" y="{}" fill="{label}" font-size="19">{:.1}%</text>"#, 539. - height, 100. * p).unwrap();
                    }
                }
            } else {
                let height = 190. * d.ratio;
                let color = if selected { green } else { "#7890ab" };
                write!(
                    svg,
                    r#"<rect x="-32" y="{}" width="64" height="{height}" fill="{color}"/>
<text y="{}">{:.2}</text>"#,
                    550. - height,
                    539. - height,
                    d.ratio
                )
                .unwrap();
            }
            svg.push_str("</g>");
        }
        svg.push_str("</g>");
    }
    write!(
        svg,
        r#"<path d="M692 360h500" stroke="white" stroke-width="5"/>
<path d="M692 360h500" stroke="{ink}" stroke-width="2" stroke-dasharray="8 5"/>
<text x="360" y="671">At {x} = 2, {l} peaks, but {g} is nearly as large.</text>
<text x="360" y="703">At {x} = 4, {g} falls more than {l} does.</text>
<text x="942" y="671">At {x} = {}, {:.2}% / {:.2}% gives {:.2}.</text>
<text x="942" y="703">The solver evaluates only this draw. Its cost is {trial_value}.</text>
</g></svg>"#,
        choice.x,
        choice.lower * 100.,
        choice.rest * 100.,
        choice.ratio
    )
    .unwrap();
    SvgPlot {
        svg,
        plotted: draws.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
