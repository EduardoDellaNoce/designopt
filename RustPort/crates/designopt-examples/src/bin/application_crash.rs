//! Convert a constant-force crash model to a sampled two-force solution space.
//! From `RustPort`: `cargo run -p designopt-examples --bin application_crash -- --diagnostics --output YOUR_DIRECTORY`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignEvaluator, FixedVariableMapping,
    MappedDesignEvaluator, Result, sample_box, score_deficits,
};
use designopt_examples::crash_xray::car_crash_feasible_geometry;
use designopt_examples::{LessonOptions, crash_measures};
use designopt_plotting::{PlotOptions, scatter_svg};
use designopt_sso::{BoxSsoOptions, optimize_box_seeded};
use ndarray::{ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Search collapse forces in `[1e5, 1e6] N` at mass 2000 kg, two 0.3 m strokes, and speed 15.6 m/s.
/// Require sufficient absorption, peak acceleration at most 320 m/s^2, and first-force no greater than second-force.
/// A sampled candidate supports design exploration. It does not establish time-resolved occupant or structural safety.
fn main() -> Result<()> {
    let command = LessonOptions::from_env()?;
    let geometry = car_crash_feasible_geometry([2000.0, 0.3, 0.3, 15.6], 320.0)?;
    println!(
        "Analytic largest feasible force box [N]: {} to {}; center {}",
        geometry.bounds.lower(),
        geometry.bounds.upper(),
        geometry.seed
    );
    let known = array![[350e3, 500e3, 2000.0, 0.3, 0.3]];
    println!(
        "Reference response [energy J, acceleration m/s^2, order N]: {}",
        crash_measures(known.view(), 15.6)?.performance_measure()
    );
    println!("Analytic reference: [-11640, 250, -150000]");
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
    evaluator.set_diagnostics(command.diagnostics);
    let domain = DesignBox::new(array![1e5, 1e5], array![1e6, 1e6])?;
    let initial = DesignBox::new(array![350e3, 500e3], array![350e3, 500e3])?;
    let result = optimize_box_seeded(
        &mut evaluator,
        &initial,
        &domain,
        &BoxSsoOptions {
            maximum_iterations: Some(25),
            number_samples: 150,
            retain_history: command.diagnostics,
            ..Default::default()
        },
        22,
    )?;
    println!(
        "Termination: {:?}; search rows: {}; force bounds [N]: {} to {}",
        result.termination_reason,
        result.evaluated_rows,
        result.candidate_box.lower(),
        result.candidate_box.upper()
    );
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
    println!(
        "Independent sampled purity: {}/2000",
        labels.iter().filter(|label| **label).count()
    );
    if let Some(diagnostics) = evaluator.diagnostics() {
        println!(
            "Mapping diagnostics include search and validation: {} rows in {:.6} seconds",
            diagnostics.samples, diagnostics.elapsed_seconds
        );
    }
    if command.output_directory.is_some() {
        command.write_svg(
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
    Ok(())
}
