//! Compare how two restart policies spend the same evaluation budget.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin cma_restarts`.
//! The run saves the console output and `cma_restarts.svg` below `RESULTS` and opens the figure index.
//! Add `--no-show` to keep the viewer closed or `--no-save` to check the lesson without writing files.
//!
//! The covariance matrix adaptation evolution strategy (CMA-ES) samples a population each generation.
//! The objective `(x1² - 1)² + (x2² - 1)²` has four minima. Each coordinate there is either -1 or 1.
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

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, NEUTRAL_COLOR, item_color};
use designopt_point::OptimizationStatus;
use designopt_point::population::{
    CmaRegime, CmaRestarts, CovarianceMatrixAdaptationOptions, PopulationResult,
    covariance_matrix_adaptation,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Both policies can evaluate this many designs across the initial run and all restarts.
const BUDGET: usize = 4_500;

/// Search the four basins and report the evidence from every run.
fn search(out: &RunOutput, policy: CmaRestarts) -> Result<PopulationResult> {
    let bounds = DesignBox::new(array![-2., -2.], array![2., 2.])?;
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        Ok((x[0].powi(2) - 1.).powi(2) + (x[1].powi(2) - 1.).powi(2))
    };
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
    Ok(result)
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

/// Compare both policies and check their evaluation counts even without a run folder.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare how two restart policies spend the same evaluation budget.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let ipop = search(&out, CmaRestarts::Ipop)?;
    let bipop = search(&out, CmaRestarts::Bipop)?;
    check_restarts(&ipop, &bipop)?;
    out.write_svg("cma_restarts.svg", &budget_svg(&ipop, &bipop))?;
    out.finish()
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
