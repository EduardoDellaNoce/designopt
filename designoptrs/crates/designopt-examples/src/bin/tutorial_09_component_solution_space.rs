//! Grow separate component regions and evaluate their combined designs against system requirements.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_09_component_solution_space -- --diagnostics`.
//! A plain run saves its console lines and `component_validation.svg` in a new run folder below `RESULTS`,
//! then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result, score_deficits};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::{PlotOptions, scatter_svg};
use designopt_regions::{GeometryWorkPolicy, RegionSamplingOptions, sample_rejection};
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, initialize_component_regions,
    optimize_components_seeded,
};
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return deficits for finite dimensionless rows under `|x| <= 1` and `|y| <= 0.5`.
/// There are no physical-feasibility channels. The exact component lengths are two and one.
fn rectangular_requirements(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = Array2::from_shape_fn((samples.nrows(), 2), |(row, column)| {
        samples[(row, column)].abs() - if column == 0 { 1.0 } else { 0.5 }
    });
    DesignEvaluation::new(deficits, Array2::zeros((samples.nrows(), 0)))
}

/// Search two one-variable components, using a planar region and a corner-removal region.
/// Print measured component lengths, model work, and independent combined-design sampled purity.
/// Report the product measure as unavailable if the initial geometry measurement could not complete.
/// Sampling cannot certify all combinations. In one dimension both cut types remove interval ends.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut run = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
    )?;
    // The DesignOptPy counterpart displays INFO records, so the SSO iteration records appear live here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let domain = DesignBox::new(array![-1.5, -0.9], array![1.5, 0.9])?;
    let initial = DesignBox::new(array![0.0, 0.0], array![0.0, 0.0])?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let regions = initialize_component_regions(
        &initial,
        &domain,
        &layout,
        &[
            ComponentRegionKind::Planar,
            ComponentRegionKind::CornerRemoval,
        ],
        &GeometryWorkPolicy::default(),
    )?;
    let mut options = ComponentSsoOptions {
        number_samples: 100,
        maximum_exploration_iterations: Some(5),
        maximum_consolidation_iterations: Some(3),
        retain_iterations: out.diagnostics(),
        retain_samples: out.diagnostics(),
        retain_evaluations: out.diagnostics(),
        retain_regions: out.diagnostics(),
        ..Default::default()
    };
    // The lesson keeps the full cut-direction and anchor search and the library measure settings.
    options.trimming.retain_diagnostics = out.diagnostics();
    say!(
        out,
        "Lesson workload: 100 model rows per iteration, 5 growth iterations, 3 consolidation iterations"
    );
    let result = optimize_components_seeded(
        &mut rectangular_requirements,
        &regions,
        &domain,
        &layout,
        &options,
        19,
    )?;
    say!(
        out,
        "Termination: {:?}; iterations: {}; actual model rows: {}",
        result.termination_reason,
        result.n_iterations,
        result.evaluated_rows
    );
    say!(
        out,
        "Analytic component lengths: [2, 1]; analytic product measure: 2"
    );
    match result.final_measure {
        Some(measure) => say!(out, "Returned product measure: {measure:.6}"),
        None => say!(
            out,
            "Returned product measure: unavailable (geometry measurement did not complete)"
        ),
    }
    for (index, measure) in result.final_component_measures.iter().enumerate() {
        say!(
            out,
            "Component {index}: measure {:?}, exact {}, standard error {:?}",
            measure.value,
            measure.exact,
            measure.standard_error
        );
    }

    // Draw fresh rows in each actual geometry. Bounding boxes alone can include points removed by cuts.
    let mut rng = ChaCha8Rng::seed_from_u64(919);
    let mut validation = Array2::zeros((1000, 2));
    // Rejection sampling returns exactly 1000 rows or raises an error if the region is too small to fill them.
    // The default limit is 1000 proposal batches. A partial sample is never returned.
    let sampling = RegionSamplingOptions::default();
    for (component, region) in result.candidate_regions.iter().enumerate() {
        let sampled = sample_rejection(region, 1000, &mut rng, &sampling)?;
        validation
            .column_mut(component)
            .assign(&sampled.samples.column(0));
    }
    let labels = score_deficits(
        rectangular_requirements(validation.view())?
            .performance_deficit()
            .view(),
        None,
    )?
    .0;
    say!(
        out,
        "Independent combined-design sampled purity: {}/1000",
        labels.iter().filter(|label| **label).count()
    );
    for record in &result.iterations {
        say!(
            out,
            "{:?} {}: purity {:.4}, rollback {}",
            record.phase,
            record.iteration,
            record.purity,
            record.rolled_back
        );
    }
    if out.folder().is_some() {
        out.write_svg(
            "component_validation.svg",
            &scatter_svg(
                validation.view(),
                Some(&labels.to_vec()),
                &PlotOptions {
                    title: "Independent combined-design validation".into(),
                    ..Default::default()
                },
            )?,
        )?;
    }
    say!(
        out,
        "For a geometric extension, assign two variables to one component and compare oblique planar cuts with axis-aligned corner cuts."
    );
    out.finish()?;
    Ok(())
}
