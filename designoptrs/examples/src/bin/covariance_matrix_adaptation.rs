//! See how covariance changes the directions sampled by an evolution strategy.
//!
//! The covariance matrix adaptation evolution strategy (CMA-ES) ranks samples by
//! `f(x) = (x1 + x2/2)^2 + 36 (x2 - x1/2)^2`. Both squares vanish at the origin.
//! The objective rises slowly along the line x2 = x1/2 and steeply across it.
//! Full covariance can rotate the sampling ellipse along this valley. Diagonal covariance
//! learns only the coordinate variances. It costs less per sample but cannot rotate.
//!
//! Both runs use the same starting point and random seed. Each panel shows the offspring
//! and the Gaussian that generated them, before reflection at the bounds. Its ellipse
//! extends one standard deviation along each principal axis. Samples can lie outside it.
//! The history stores the starting mean in design coordinates and the covariance C in
//! normalized coordinates. For the diagonal matrix D of box widths, the covariance in
//! design coordinates is `sigma^2 D C D`. The updated distribution would describe the
//! next generation. This snapshot does not establish which run converges faster.
//!
//! Next compare two restart policies. The objective `(x1² - 1)² + (x2² - 1)²` has four minima. Each coordinate there is either -1 or 1.
//! Both searches start at (0.3, 0.3) with the same random seed. Each restart draws a new mean
//! uniformly in the box `[-2, 2] × [-2, 2]`.
//!
//! The increasing population strategy (IPOP) doubles the population at each restart.
//! The bi-population strategy (BIPOP) also tries small populations with random initial step sizes.
//! It selects a small run when small runs have used fewer evaluations than large runs.
//! Each small run can spend up to half the evaluations spent on large runs so far.
//! The initial run counts toward the overall budget only. In this example, the first two
//! small runs each reach their limit. Together they cost as much as the first large run.
//!
//! Each block spans the evaluations of one run, including the starting design in the first block.
//! A new generation must fit in the remaining budget. The console lists each local stop separately.
//! Local convergence tests the sampling scale and the objective spread. These two searches show how
//! the policies allocate work. They cannot establish which policy usually finds better designs.
//!
//! Which small runs stop at half the cost of the earlier large runs?
//! Run `cargo run -p designopt-examples --bin covariance_matrix_adaptation` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, RunOutput, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, NEUTRAL_COLOR, item_color};
use designopt_point::OptimizationStatus;
use designopt_point::population::{
    CmaRegime, CmaRestarts, CovarianceMatrixAdaptationOptions, CovarianceMode, PopulationDetails,
    PopulationResult, covariance_matrix_adaptation,
};
use ndarray::{Array1, Array2, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const GENERATION: usize = 12;

/// One Gaussian in design coordinates and its observed offspring.
struct Sample {
    mean: Array1<f64>,
    radii: [f64; 2],
    angle: f64,
    offspring: Array2<f64>,
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare full and diagonal CMA-ES sampling in a tilted valley.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![-4., -3.], array![4., 3.])?;
    explain_steps(&out, &bounds)?;

    let bounds = DesignBox::new(array![-2., -2.], array![2., 2.])?;
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        Ok((x[0].powi(2) - 1.).powi(2) + (x[1].powi(2) - 1.).powi(2))
    };
    let mut search = |policy: CmaRestarts| -> Result<PopulationResult> {
        let options = CovarianceMatrixAdaptationOptions {
            restarts: policy,
            max_evaluations: BUDGET,
            max_iterations: 1200,
            ..Default::default()
        };
        let name = policy.as_str().to_uppercase();
        say!(
            out,
            "{name} has a budget of {BUDGET} objective evaluations."
        );
        let result = covariance_matrix_adaptation(
            &mut objective,
            &bounds,
            array![0.3, 0.3].view(),
            &mut ChaCha8Rng::seed_from_u64(1),
            &options,
            None,
        )?;
        report_restarts(&out, &name, &result)?;
        Ok(result)
    };
    let ipop = search(CmaRestarts::Ipop)?;
    let bipop = search(CmaRestarts::Bipop)?;
    check_restarts(&ipop, &bipop)?;
    designopt_examples::population_views::show_population(
        &out,
        "CMA-ES",
        &bipop,
        &bounds,
        |x| (x[0].powi(2) - 1.).powi(2) + (x[1].powi(2) - 1.).powi(2),
        0.,
    )?;

    if out.folder().is_some() {
        out.write_svg("cma_restarts.svg", &budget_svg(&ipop, &bipop))?;
    }
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput, bounds: &DesignBox) -> Result<()> {
    let valley_angle = 0.5_f64.atan().to_degrees();
    say!(
        out,
        "The valley rises at {valley_angle:.1} degrees from the first coordinate axis."
    );
    let full = sample(bounds, CovarianceMode::Full, out)?;
    let diagonal = sample(bounds, CovarianceMode::Diagonal, out)?;
    if (full.angle - valley_angle).abs() >= valley_angle || diagonal.angle % 90. != 0. {
        return Err(DesignOptError::Numerical(
            "The full ellipse must align more closely with the valley than either coordinate axis."
                .into(),
        ));
    }
    if out.folder().is_some() {
        out.write_svg(
            "cma_covariance.svg",
            &comparison(&full, &diagonal, valley_angle),
        )?;
    }
    Ok(())
}

/// Recover the distribution that generated the last population of a seeded run.
fn sample(bounds: &DesignBox, mode: CovarianceMode, out: &RunOutput) -> Result<Sample> {
    let quadratic =
        |x: ArrayView1<'_, f64>| (x[0] + x[1] / 2.).powi(2) + 36. * (x[1] - x[0] / 2.).powi(2);
    let options = CovarianceMatrixAdaptationOptions {
        covariance: mode,
        max_iterations: GENERATION,
        population_size: Some(12),
        initial_step_size: 0.16,
        ..Default::default()
    };
    let mut result = covariance_matrix_adaptation(
        &mut |x: ArrayView1<'_, f64>| Ok(quadratic(x)),
        bounds,
        array![1., 0.5].view(),
        &mut ChaCha8Rng::seed_from_u64(91),
        &options,
        None,
    )?;
    let record = result
        .history
        .pop()
        .filter(|row| row.iteration == GENERATION)
        .ok_or_else(|| DesignOptError::Numerical(format!("{} stopped early.", mode.as_str())))?;
    let Some(PopulationDetails::CovarianceMatrixAdaptation {
        starting_mean,
        starting_covariance,
        starting_step_size,
        ..
    }) = record.details
    else {
        return Err(DesignOptError::Numerical(
            "Missing sampling distribution.".into(),
        ));
    };
    let offspring = record
        .population
        .ok_or_else(|| DesignOptError::Numerical("Missing offspring.".into()))?
        .points;
    let Some(point) = result.point else {
        return Err(DesignOptError::Numerical("Missing incumbent.".into()));
    };
    let value = quadratic(point.view());
    if result.objective_value != Some(value) {
        return Err(DesignOptError::Numerical(
            "Inconsistent objective value.".into(),
        ));
    }

    // Diagonal mode stores just the variances, in coordinate order.
    let c = starting_covariance;
    let (a, b, d) = match mode {
        CovarianceMode::Full => (c[[0, 0]], c[[0, 1]], c[[1, 1]]),
        CovarianceMode::Diagonal => (c[0], 0., c[1]),
    };
    let scale = bounds.lengths() * starting_step_size;
    let xx = a * scale[0].powi(2);
    let xy = b * scale[0] * scale[1];
    let yy = d * scale[1].powi(2);
    // The eigenvalues of this symmetric two-by-two matrix are the squared radii.
    let gap = (xx - yy).hypot(2. * xy);
    let radii = [((xx + yy + gap) / 2.).sqrt(), ((xx + yy - gap) / 2.).sqrt()];
    let angle = 0.5 * (2. * xy).atan2(xx - yy).to_degrees();
    if radii.iter().any(|r| !r.is_finite() || *r <= 0.) || !angle.is_finite() {
        return Err(DesignOptError::Numerical(
            "Invalid sampling ellipse.".into(),
        ));
    }
    say!(
        out,
        "{} covariance at the start of generation {GENERATION}",
        mode.as_str()
    );
    say!(
        out,
        "  Mean {starting_mean:.5} and covariance [[{xx:.6}, {xy:.6}], [{xy:.6}, {yy:.6}]] in design coordinates"
    );
    say!(
        out,
        "  Long axis at {angle:.1} degrees. Best value after sampling is {value:.6} ({}).",
        result.status.status().as_str()
    );
    Ok(Sample {
        mean: starting_mean,
        radii,
        angle,
        offspring,
    })
}

/// Place both distributions over identical analytic contours with equal units on both axes.
fn comparison(full: &Sample, diagonal: &Sample, valley_angle: f64) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    // Match the scale of the panels and leave room for every offspring and both ellipses.
    let mut extent = 0_f64;
    for sample in [full, diagonal] {
        for row in sample.offspring.rows() {
            extent = extent.max(row[0].abs()).max(row[1].abs() * 4. / 3.);
        }
        extent = extent
            .max(sample.mean[0].abs() + sample.radii[0])
            .max((sample.mean[1].abs() + sample.radii[0]) * 4. / 3.);
    }
    let step = (extent * 10.).ceil() / 20.;
    let scale = 72. / step;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="800" height="420" viewBox="0 0 800 420">
<title>CMA-ES sampling in a tilted valley</title>
<desc>Full covariance turns the ellipse toward the valley. Diagonal covariance keeps it aligned with the coordinate axes.</desc>
<rect width="800" height="420" fill="white"/>
<defs><clipPath id="frame"><rect x="-160" y="-120" width="320" height="240"/></clipPath></defs>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="14">
<text x="400" y="25" font-size="19">Full CMA-ES covariance can rotate with the {valley_angle:.1}° valley</text>"##
    );
    for (sample, heading, left) in [
        (full, "Full covariance", 221),
        (diagonal, "Diagonal covariance", 619),
    ] {
        let [rx, ry] = sample.radii.map(|r| r * scale);
        let (cx, cy) = (sample.mean[0] * scale, -sample.mean[1] * scale);
        let angle = sample.angle;
        write!(
            svg,
            r##"<g transform="translate({left} 207)">
<text y="-149" font-size="17">{heading}</text>
<text y="-129" fill="#273240">Generation {GENERATION} long axis at {angle:.1}°</text>
<g clip-path="url(#frame)" stroke="#738296" stroke-width="1" fill="none">"##
        )
        .unwrap();
        // The directions (1, 1/2) and (-1/2, 1) are perpendicular. For a fixed
        // objective value, the two radii have ratio sqrt(36) = 6.
        for radius in [51., 96., 157., 247., 377., 555., 802., 1140.] {
            write!(
                svg,
                r#"<ellipse rx="{radius}" ry="{}" transform="rotate({})"/>"#,
                radius / 6.,
                -valley_angle
            )
            .unwrap();
        }
        write!(svg,r##"</g>
<rect x="-160" y="-120" width="320" height="240" fill="none" stroke="#b9c4d2"/>
<ellipse rx="{rx:.3}" ry="{ry:.3}" transform="translate({cx:.3} {cy:.3}) rotate({})" stroke="{blue}" stroke-width="2.8" fill="{blue}" fill-opacity="0.10"/>
<g fill="{purple}" stroke="white" stroke-width="1.2">"##,-angle).unwrap();
        for row in sample.offspring.rows() {
            write!(
                svg,
                r#"<circle cx="{:.3}" cy="{:.3}" r="4.3"/>"#,
                scale * row[0],
                -scale * row[1]
            )
            .unwrap();
        }
        write!(svg,r##"</g><path transform="translate({cx:.3} {cy:.3})" d="M-5 -5L5 5M-5 5L5 -5" stroke="#182c47" stroke-width="3"/>"##).unwrap();
        for tick in -2..=2 {
            let value = f64::from(tick) * step;
            write!(svg, r#"<text x="{}" y="140">{value:.2}</text>"#, 72 * tick).unwrap();
            if (-1..=1).contains(&tick) {
                write!(
                    svg,
                    r#"<text x="-168" y="{}" text-anchor="end">{value:.2}</text>"#,
                    5 - 72 * tick
                )
                .unwrap();
            }
        }
        svg.push_str(r#"<text y="161" font-size="15">Design variable x<tspan dy="3" font-size="12">1</tspan></text>
<text x="-186" y="-129" font-size="15">x<tspan dy="3" font-size="12">2</tspan></text></g>"#);
    }
    write!(svg,r##"<g text-anchor="start" font-size="15">
<path d="M80 395h26" stroke="{blue}" stroke-width="2.8"/><text x="114" y="400">Sampling ellipse (1σ)</text>
<path d="M286 390l10 10M286 400l10 -10" stroke="#182c47" stroke-width="3"/><text x="305" y="400">Sampling mean</text>
<circle cx="451" cy="395" r="4.3" fill="{purple}"/><text x="464" y="400">Offspring</text>
<path d="M563 395h26" stroke="#738296"/><text x="597" y="400">Objective contours</text>
</g></g></svg>"##).unwrap();
    SvgPlot {
        svg,
        plotted: full.offspring.nrows() + diagonal.offspring.nrows(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}

/// Both policies can evaluate this many designs across the initial run and all restarts.
const BUDGET: usize = 4_500;

fn report_restarts(out: &RunOutput, name: &str, result: &PopulationResult) -> Result<()> {
    say!(
        out,
        "Run  Regime   Population  Initial sigma  Generations  Evaluations  Best value  Local stop"
    );
    let mut total = 0;
    for (index, run) in result.restart_summaries.iter().enumerate() {
        let best = run
            .best_value
            .map_or_else(|| "unavailable".into(), |value| format!("{value:.3e}"));
        say!(
            out,
            "{index:3}  {:7}  {:10}  {:13.5}  {:11}  {:11}  {best:>10}  {}",
            run.regime.as_str(),
            run.population_size,
            run.initial_step_size,
            run.n_iterations,
            run.evaluations,
            run.status.as_str()
        );
        total += run.evaluations;
    }
    let best = result
        .objective_value
        .ok_or_else(|| DesignOptError::Numerical(format!("{name} returned no objective value")))?;
    say!(
        out,
        "{name} used {} evaluations. Overall stop = {}. Best value = {best:.3e}.",
        result.counts.objective,
        result.public_status().as_str()
    );
    if total != result.counts.objective
        || total > BUDGET
        || result.public_status() != OptimizationStatus::MaxEvaluations
        || result.success
    {
        return Err(DesignOptError::Numerical(format!(
            "{name} did not account for a budget stop"
        )));
    }
    Ok(())
}

/// Verify that the two policies diverged after the same first doubling.
fn check_restarts(ipop: &PopulationResult, bipop: &PopulationResult) -> Result<()> {
    let increasing = &ipop.restart_summaries;
    let mixed = &bipop.restart_summaries;
    if increasing.len() < 3
        || mixed.len() < 4
        || increasing[..2] != mixed[..2]
        || !increasing
            .windows(2)
            .all(|pair| pair[1].population_size == 2 * pair[0].population_size)
        || mixed[1].regime != CmaRegime::Large
        || !mixed[2..4].iter().all(|run| {
            run.regime == CmaRegime::Small
                && run.status == OptimizationStatus::MaxEvaluations
                && 2 * run.evaluations == mixed[1].evaluations
        })
    {
        return Err(DesignOptError::Numerical(
            "Expected two small BIPOP runs after the first large run".into(),
        ));
    }
    Ok(())
}

/// Group thousands in counts up to the lesson budget.
fn count(value: usize) -> String {
    if value < 1000 {
        value.to_string()
    } else {
        format!("{},{:03}", value / 1000, value % 1000)
    }
}

/// Place both rows on one cumulative evaluation axis. Hatch runs stopped by a row limit.
fn budget_svg(ipop: &PopulationResult, bipop: &PopulationResult) -> SvgPlot {
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let initial = hex(NEUTRAL_COLOR);
    let large = hex(item_color(0));
    let small = hex(item_color(3));
    let x = |used: usize| 116. + 774. * used as f64 / BUDGET as f64;
    let title = format!(
        "How does CMA-ES spend a budget of {} evaluations?",
        count(BUDGET)
    );
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="920" height="464" viewBox="0 0 920 464">
<title>{title}</title><desc>IPOP doubles the population at each restart. BIPOP also tries smaller populations.</desc>
<defs><pattern id="limit" width="12" height="12" patternUnits="userSpaceOnUse">
<path d="M0 12L12 0" stroke="white" stroke-width="1.4" opacity="0.7"/></pattern></defs>
<rect width="920" height="464" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="15" fill="#273240">
<text x="460" y="27" font-size="21">{title}</text>
<text x="460" y="53" font-size="16">Numbers inside blocks show population size. IPOP increases it. BIPOP mixes large and small restarts.</text>"##
    );
    for tick in (0..=BUDGET).step_by(500) {
        let at = x(tick);
        write!(
            svg,
            r##"<path d="M{at} 70v205" stroke="#d7dee6"/>
<text x="{at}" y="295">{}</text>"##,
            count(tick)
        )
        .unwrap();
    }
    let mut plotted = 0;
    for (name, top, result) in [("IPOP", 80, ipop), ("BIPOP", 184, bipop)] {
        write!(
            svg,
            r#"<g transform="translate(0 {top})">
<g text-anchor="end"><text x="102" y="34" font-size="19">{name}</text>
<text x="102" y="77">Evaluations</text></g>"#
        )
        .unwrap();
        let mut start = 0;
        for run in &result.restart_summaries {
            let left = x(start);
            start += run.evaluations;
            let width = x(start) - left;
            let center = left + width / 2.;
            let color = match run.regime {
                CmaRegime::Initial => &initial,
                CmaRegime::Large => &large,
                CmaRegime::Small => &small,
            };
            write!(svg, r#"<rect x="{left:.2}" width="{width:.2}" height="56" fill="{color}" stroke="white" stroke-width="2"/>"#).unwrap();
            if run.status == OptimizationStatus::MaxEvaluations {
                write!(
                    svg,
                    r#"<rect x="{left:.2}" width="{width:.2}" height="56" fill="url(#limit)"/>"#
                )
                .unwrap();
            }
            write!(
                svg,
                r#"<g transform="translate({center:.2} 0)">
<rect x="-13" y="16" width="26" height="26" fill="{color}"/>
<text y="36" font-size="20" fill="white">{}</text>
<rect x="-22" y="61" width="44" height="21" fill="white"/>
<text y="77">{}</text>"#,
                run.population_size,
                count(run.evaluations)
            )
            .unwrap();
            if run.regime == CmaRegime::Small {
                write!(
                    svg,
                    r#"<path d="M-6 6h12L0 15Z" fill="white" stroke="{small}"/>"#
                )
                .unwrap();
            }
            svg.push_str("</g>");
            plotted += 1;
        }
        svg.push_str("</g>");
    }
    let mixed = &bipop.restart_summaries;
    write!(svg, r##"<text x="503" y="319" font-size="16">Cumulative objective evaluations</text>
<g text-anchor="start" transform="translate(0 345)">
<rect x="115" width="26" height="14" fill="{initial}"/><text x="148" y="12">Initial run</text>
<rect x="251" width="26" height="14" fill="{large}"/><text x="284" y="12">Large restart</text>
<rect x="415" width="26" height="14" fill="{small}"/><path d="M423 3h10l-5 8Z" fill="white"/>
<text x="448" y="12">Small restart</text>
<rect x="582" width="26" height="14" fill="{initial}"/><rect x="582" width="26" height="14" fill="url(#limit)"/>
<text x="615" y="12">Run or budget limit reached</text></g>
<text x="460" y="391">BIPOP picks a small run when small restarts have used fewer evaluations than large restarts.</text>
<text x="460" y="416">Each small run can use up to half the evaluations spent on large restarts so far. The first limit is {} / 2 = {}.</text>
<text x="460" y="441" fill="#43556b">The final runs cannot fit another generation. IPOP leaves {} evaluations unused and BIPOP leaves {}.</text>
</g></svg>"##, count(mixed[1].evaluations), count(mixed[2].evaluations), BUDGET-ipop.counts.objective, BUDGET-bipop.counts.objective).unwrap();
    SvgPlot {
        svg,
        plotted,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
