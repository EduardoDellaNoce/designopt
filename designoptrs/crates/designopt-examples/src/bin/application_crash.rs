//! Convert a constant-force crash model to a sampled two-force solution space.
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_crash -- --diagnostics`.
//!
//! A plain run saves `Console Output.txt` and the validation figure (SVG) into a new run folder
//! `RESULTS/application_crash/YYYY-MM-DD_HH-MM-SS` below the current folder, then opens the figure index.
//! `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY`
//! replaces `RESULTS` as the parent of the run folder.
//!
//! The good designs form a triangle in the plane of the two collapse forces F1 and F2.
//! Its tip on the line `F1 = F2` is the good design with the lowest peak acceleration:
//! there the two structures together just absorb the energy.
//! The box search starts at that tip, rounded down to `[4.05e5, 4.05e5] N`.
//! This start absorbs 360 J too little, so it is a bad design, and the box grows from that corner.
//! The example then compares the box with the analytic geometry: its area relative to the largest
//! good box, and the exact share of its area that holds good designs (the purity of the box).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignEvaluator, FixedVariableMapping,
    MappedDesignEvaluator, Result, sample_box, score_deficits,
};
use designopt_examples::crash_xray::{car_crash_good_geometry, good_area_fraction};
use designopt_examples::{Capabilities, RunOptions, crash_measures, say};
use designopt_plotting::{PlotOptions, scatter_svg};
use designopt_sso::{BoxSsoOptions, optimize_box_seeded};
use ndarray::{ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Search collapse forces in `[1e5, 1e6] N` at mass 2000 kg, two 0.3 m strokes, and speed 15.6 m/s.
/// Require sufficient absorption, peak acceleration at most 320 m/s^2, and first-force no greater than second-force.
/// Start at the bad tip design `[4.05e5, 4.05e5] N` and print the box, its area relative to the
/// largest analytic good box, its exact good share, and an independent sampled purity.
/// A sampled candidate supports design exploration. It does not establish time-resolved occupant or structural safety.
/// Save the labeled validation samples as an SVG figure in the run folder.
fn main() -> Result<()> {
    let out = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
    )?
    .start()?;
    let geometry = car_crash_good_geometry([2000.0, 0.3, 0.3, 15.6], 320.0)?;
    say!(
        out,
        "Analytic largest good force box [N]: {} to {}",
        geometry.bounds.lower(),
        geometry.bounds.upper()
    );
    // The tip of the good triangle is F1 = F2 = E/(d1+d2) = 405600 N. Round it down to a bad start.
    let start = array![[4.05e5, 4.05e5, 2000.0, 0.3, 0.3]];
    say!(
        out,
        "Start response [energy J, acceleration m/s^2, order N]: {}",
        crash_measures(start.view(), 15.6)?.performance_measure()
    );
    say!(
        out,
        "Analytic start response: [360, 202.5, 0]; the positive energy balance makes the start a bad design"
    );
    let fixed = FixedVariableMapping::new(
        |samples: ArrayView2<'_, f64>| crash_measures(samples, 15.6),
        vec![None, None, Some(2000.0), Some(0.3), Some(0.3)],
    )?;
    let mut evaluator = MappedDesignEvaluator::new(
        fixed,
        DeficitConversionPolicy {
            upper_limit: Some(array![0.0, 320.0, 0.0]),
            normalization_factor: Some(array![243360.0, 320.0, 1e6]),
            ..Default::default()
        },
        DeficitConversionPolicy::default(),
    )?;
    evaluator.set_diagnostics(out.diagnostics());
    let domain = DesignBox::new(array![1e5, 1e5], array![1e6, 1e6])?;
    let initial = DesignBox::new(array![4.05e5, 4.05e5], array![4.05e5, 4.05e5])?;
    let result = optimize_box_seeded(
        &mut evaluator,
        &initial,
        &domain,
        &BoxSsoOptions {
            maximum_iterations: Some(25),
            number_samples: 150,
            retain_history: out.diagnostics(),
            ..Default::default()
        },
        22,
    )?;
    say!(
        out,
        "Termination: {:?}; search rows: {}; force bounds [N]: {} to {}",
        result.termination_reason,
        result.evaluated_rows,
        result.candidate_box.lower(),
        result.candidate_box.upper()
    );
    let reference_area = geometry.bounds.volume();
    say!(
        out,
        "Box area relative to the largest analytic good box: {:.1} percent",
        100.0 * result.candidate_box.volume() / reference_area
    );
    match good_area_fraction(&geometry, &result.candidate_box)? {
        Some(share) => say!(
            out,
            "Exact good share of the box area (box purity): {:.2} percent",
            100.0 * share
        ),
        None => {
            say!(
                out,
                "Exact good share of the box area: unavailable, because the box has no area"
            )
        }
    }
    let validation = sample_box(
        &result.candidate_box,
        2000,
        &mut ChaCha8Rng::seed_from_u64(922),
    )?;
    let labels = score_deficits(
        evaluator
            .evaluate(validation.view())?
            .performance_deficit()
            .view(),
        None,
    )?
    .0;
    say!(
        out,
        "Independent sampled purity: {}/2000",
        labels.iter().filter(|label| **label).count()
    );
    if let Some(diagnostics) = evaluator.diagnostics() {
        say!(
            out,
            "Mapping diagnostics include search and validation: {} rows in {:.6} seconds",
            diagnostics.samples,
            diagnostics.elapsed_seconds
        );
    }
    if out.folder().is_some() {
        out.write_svg(
            "crash_validation.svg",
            &scatter_svg(
                validation.view(),
                Some(&labels.to_vec()),
                &PlotOptions {
                    title: "Independent crash-model validation".into(),
                    x_label: "First collapse force [N]".into(),
                    y_label: "Second collapse force [N]".into(),
                    ..Default::default()
                },
            )?,
        )?;
    }
    out.finish()
}
