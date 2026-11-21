//! Behavior tests of the SSO figure adapters: the run-history conversion feeds every view, and
//! the component-evolution figures are named, report missing evidence, reuse grids, and sort
//! samples as DesignOptPy does.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_examples::sso_figures::{
    ComponentEvolutionOptions, EvolutionLayout, MissingEvidencePolicy, box_run_history,
    component_evolution, component_metrics_history, component_run_history,
    evolution_sample_classes,
};
use designopt_plotting::{
    CandidatePlotOptions, SsoComparisonOptions, SsoComparisonRun, SsoMetricOptions, SsoRunKind,
    sso_comparison_views, sso_metric_views,
};
use designopt_regions::{BoundingBoxRegion, GeometryWorkPolicy, Region};
use designopt_sso::batch::postprocess_components;
use designopt_sso::components::{
    ComponentLayout, ComponentOptimizationResult, ComponentRegionKind, ComponentSsoOptions,
    initialize_component_regions, optimize_components_seeded,
};
use designopt_sso::{BoxSsoOptions, optimize_box};
use ndarray::{Array2, ArrayView2, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::Path;

/// The disk fixture: one deficit `x1^2 + x2^2 - 0.5` and no physical requirement.
fn disk(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = samples.map_axis(Axis(1), |row| row.dot(&row) - 0.5);
    DesignEvaluation::new(
        deficits.insert_axis(Axis(1)),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Return the design space `[-1, 1]^2` and the start box `[-0.1, 0.1]^2`.
fn spaces() -> Result<(DesignBox, DesignBox)> {
    Ok((
        DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?,
        DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?,
    ))
}

/// Run a seeded component SSO on the disk with a layout, iteration counts, and retention.
fn component_run(
    layout: Vec<Vec<usize>>,
    exploration: usize,
    consolidation: usize,
    retain_regions: bool,
) -> Result<ComponentOptimizationResult> {
    let (domain, seed) = spaces()?;
    let layout = ComponentLayout::new(layout, 2)?;
    let kinds = vec![ComponentRegionKind::Planar; layout.n_components()];
    let initial = initialize_component_regions(
        &seed,
        &domain,
        &layout,
        &kinds,
        &GeometryWorkPolicy::default(),
    )?;
    let options = ComponentSsoOptions {
        number_samples: 20,
        maximum_exploration_iterations: Some(exploration),
        maximum_consolidation_iterations: Some(consolidation),
        retain_regions,
        retain_samples: true,
        retain_evaluations: true,
        ..ComponentSsoOptions::default()
    };
    optimize_components_seeded(&mut disk, &initial, &domain, &layout, &options, 5)
}

/// A seeded box run on the disk with both candidate boxes retained converts into a history that
/// feeds the ten box views. Fixture: `ChaCha8Rng::seed_from_u64(5)`, design space `[-1, 1]^2`,
/// start box `[-0.1, 0.1]^2`, 3 exploration and 2 consolidation iterations, 20 samples.
///
/// Regression: an adapter that drops a recorded series.
#[test]
fn box_run_history_feeds_every_box_view() -> Result<()> {
    let (domain, seed) = spaces()?;
    let options = BoxSsoOptions {
        number_samples: 20,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(2),
        save_candidate_box_before_trim: true,
        save_candidate_box_after_trim: true,
        ..BoxSsoOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let result = optimize_box(&mut disk, &seed, &domain, &options, &mut rng)?;
    let history = box_run_history(&result)?;
    assert_eq!(history.iterations(), 5);
    let views = sso_metric_views(&history, &SsoMetricOptions::default())?;
    let names: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "TotalMeasure",
            "IntervalSizeNormalized",
            "IntervalBounds",
            "GrowthRate",
            "NumberLabelSamplePoints",
            "TotalMeasureRelativeChange",
            "NormalizedMeasureSample",
            "TimeElapsed",
            "CumulativeTimeElapsed",
            "TotalTimeElapsed",
        ]
    );
    Ok(())
}

/// A seeded component run on the disk with two one-coordinate components converts into a
/// history that feeds the ten component views. Fixture: as the box test, layout `[[0], [1]]`.
///
/// Regression: an adapter that drops a recorded series.
#[test]
fn component_run_history_feeds_every_component_view() -> Result<()> {
    let result = component_run(vec![vec![0], vec![1]], 3, 2, false)?;
    let history = component_run_history(&result)?;
    assert_eq!(history.iterations(), result.iterations.len());
    let views = sso_metric_views(&history, &SsoMetricOptions::default())?;
    let names: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "TotalMeasure",
            "ComponentMeasures",
            "GrowthRate",
            "NumberLabelSamplePoints",
            "TotalMeasureRelativeChange",
            "NormalizedMeasureSample",
            "PaddingRatio",
            "TimeElapsed",
            "CumulativeTimeElapsed",
            "TotalTimeElapsed",
        ]
    );
    Ok(())
}

/// Component metrics without a retained history (`retain_iterations = false`) convert into an
/// empty component history, which a comparison accepts among the component runs and draws no
/// figure for. Fixture: the metrics of a component run on the disk with the history removed.
///
/// Regression: the empty history had the box kind, so the comparison rejected it as a box history
/// among the component runs.
#[test]
fn component_metrics_without_history_stay_a_component_history() -> Result<()> {
    let result = component_run(vec![vec![0], vec![1]], 1, 1, false)?;
    let mut metrics = postprocess_components(&result)?;
    metrics.history = None;
    let history = component_metrics_history(&metrics)?;
    assert_eq!(history.kind, SsoRunKind::Component);
    assert_eq!(history.iterations(), 0);
    let run = SsoComparisonRun {
        history,
        ..SsoComparisonRun::default()
    };
    let views = sso_comparison_views(&[], &[run], &SsoComparisonOptions::default())?;
    assert!(views.is_empty());
    Ok(())
}

/// Evolution options with a coarse grid (step 0.05), so the tests stay fast.
fn coarse(layout: EvolutionLayout) -> ComponentEvolutionOptions {
    ComponentEvolutionOptions {
        layout,
        grid: CandidatePlotOptions {
            step_size: Some(0.05),
            ..CandidatePlotOptions::default()
        },
        ..ComponentEvolutionOptions::default()
    }
}

/// Separate figures are named per component and iteration; a series names one figure per
/// component. Fixture: a component run with layout `[[0, 1]]`, 2 + 1 iterations, every
/// retention switch on.
///
/// Regression: lost or misnamed figures.
#[test]
fn evolution_names_each_component_and_iteration() -> Result<()> {
    let result = component_run(vec![vec![0, 1]], 2, 1, true)?;
    let separate = component_evolution(&result, &coarse(EvolutionLayout::Separate))?;
    let names: Vec<&str> = separate.plots.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "Component0/Iteration0",
            "Component0/Iteration1",
            "Component0/Iteration2"
        ]
    );
    assert!(separate.missing_evidence.is_empty());
    let series = component_evolution(&result, &coarse(EvolutionLayout::Series))?;
    let names: Vec<&str> = series.plots.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["Component0/Iterations"]);
    Ok(())
}

/// Without retained regions, the error policy fails before any classification, and the partial
/// policy lists the missing evidence and draws the samples only. Fixture: the run of
/// [`evolution_names_each_component_and_iteration`] without `retain_regions`.
///
/// Regression: figures drawn from absent evidence without notice.
#[test]
fn evolution_missing_evidence_fails_before_classification() -> Result<()> {
    let result = component_run(vec![vec![0, 1]], 2, 1, false)?;
    let error = component_evolution(&result, &coarse(EvolutionLayout::Separate)).unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message.starts_with("missing retained evidence: ")),
        "{error}"
    );
    let partial = component_evolution(
        &result,
        &ComponentEvolutionOptions {
            missing_evidence_policy: MissingEvidencePolicy::Partial,
            ..coarse(EvolutionLayout::Separate)
        },
    )?;
    assert!(
        partial
            .missing_evidence
            .contains(&"iteration 0: candidate regions".to_string())
    );
    assert_eq!(partial.plots.len(), 3);
    assert_eq!(partial.query_count, 0, "no region was classified");
    assert!(partial.plots.iter().all(|p| p.plot.plotted == 20));
    Ok(())
}

/// Under the partial policy, an iteration that lacks its regions before trimming still draws its
/// trimmed region and reports the missing regions. Fixture: the run of
/// [`evolution_names_each_component_and_iteration`] with the regions before trimming of
/// iteration 0 removed, iteration 0 only.
///
/// Regression: one missing region state discarded every region state of the iteration.
#[test]
fn partial_evolution_draws_each_available_region_state() -> Result<()> {
    let mut result = component_run(vec![vec![0, 1]], 2, 1, true)?;
    result.iterations[0].regions_before = None;
    let partial = component_evolution(
        &result,
        &ComponentEvolutionOptions {
            iteration_indices: Some(vec![0]),
            missing_evidence_policy: MissingEvidencePolicy::Partial,
            ..coarse(EvolutionLayout::Separate)
        },
    )?;
    assert_eq!(partial.missing_evidence, ["iteration 0: candidate regions"]);
    assert!(
        partial.query_count > 0,
        "the trimmed region was not classified"
    );
    let svg = &partial.plots[0].plot.svg;
    assert!(svg.contains("region after trimming"));
    assert!(!svg.contains("region after growth"));
    Ok(())
}

/// Three-coordinate evolution figures carry the requested titles: the separate figure names the
/// component, iteration, and phase, and each series panel names its iteration and phase. Fixture:
/// a component run on the ball `x . x <= 0.5` in `[-1, 1]^3` with layout `[[0, 1, 2]]`, 1 + 1
/// iterations, grid step 0.1.
///
/// Regression: the scene renders dropped the title that `plot_title` asks for.
#[test]
fn three_coordinate_evolution_writes_the_titles() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0, -1.0], array![1.0, 1.0, 1.0])?;
    let seed = DesignBox::new(array![-0.1, -0.1, -0.1], array![0.1, 0.1, 0.1])?;
    let layout = ComponentLayout::new(vec![vec![0, 1, 2]], 3)?;
    let initial = initialize_component_regions(
        &seed,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    let options = ComponentSsoOptions {
        number_samples: 20,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(1),
        retain_regions: true,
        retain_samples: true,
        retain_evaluations: true,
        ..ComponentSsoOptions::default()
    };
    let result = optimize_components_seeded(&mut disk, &initial, &domain, &layout, &options, 5)?;
    let grid = |layout: EvolutionLayout| ComponentEvolutionOptions {
        grid: CandidatePlotOptions {
            step_size: Some(0.1),
            ..CandidatePlotOptions::default()
        },
        ..coarse(layout)
    };
    let separate = component_evolution(&result, &grid(EvolutionLayout::Separate))?;
    assert!(
        separate.plots[0]
            .plot
            .svg
            .contains("component 1, iteration k = 1, exploration")
    );
    let series = component_evolution(&result, &grid(EvolutionLayout::Series))?;
    let svg = &series.plots[0].plot.svg;
    assert!(svg.contains("iteration k = 1, exploration"));
    assert!(svg.contains("iteration k = 2, consolidation"));
    Ok(())
}

/// Reusing the trimmed grid of iteration 0 as the start region of iteration 1 gives the same SVG
/// text with fewer classifier rows. Fixture: the run of
/// [`evolution_names_each_component_and_iteration`], iterations `[0, 1]`.
///
/// Regression: a reuse that changes geometry, or no reuse.
#[test]
fn evolution_reuses_the_trimmed_grid() -> Result<()> {
    let result = component_run(vec![vec![0, 1]], 2, 1, true)?;
    let options = |reuse: bool| ComponentEvolutionOptions {
        iteration_indices: Some(vec![0, 1]),
        reuse_trimmed_grid: reuse,
        ..coarse(EvolutionLayout::Separate)
    };
    let with = component_evolution(&result, &options(true))?;
    let without = component_evolution(&result, &options(false))?;
    for (a, b) in with.plots.iter().zip(&without.plots) {
        assert_eq!(a.plot.svg, b.plot.svg);
    }
    assert!(with.query_count < without.query_count);
    Ok(())
}

/// The sample classes of two one-coordinate components with box-shaped trimmed regions equal
/// those of DesignOptPy (`G017-evolution-classes.json`, exact).
///
/// Regression: a sample sorted into the wrong class.
#[test]
fn evolution_sample_classes_match_the_reference_vectors() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G017-evolution-classes.json");
    let vectors: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = &vectors["cases"][0];
    let floats = |value: &serde_json::Value| -> Vec<f64> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let rows: Vec<Vec<f64>> = case["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(floats)
        .collect();
    let samples = Array2::from_shape_fn((rows.len(), 2), |(r, c)| rows[r][c]);
    let acceptable: Vec<bool> = case["is_acceptable"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_bool().unwrap())
        .collect();
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let unit = DesignBox::new(array![0.0], array![1.0])?;
    let regions: Vec<Region> = (0..2)
        .map(|c| {
            let lower = floats(&case["trimmed_lower"][c]);
            let upper = floats(&case["trimmed_upper"][c]);
            let candidate = DesignBox::new(lower.into(), upper.into()).unwrap();
            Region::BoundingBox(BoundingBoxRegion::from_box(unit.clone(), candidate).unwrap())
        })
        .collect();
    for component in 0..2 {
        let classes = evolution_sample_classes(
            samples.view(),
            &acceptable,
            Some(&regions),
            &layout,
            component,
        )?;
        let names: Vec<&str> = classes.iter().map(|c| c.as_str()).collect();
        let expected: Vec<&str> = case["classes"][component.to_string()]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(names, expected, "component {component}");
    }
    Ok(())
}
