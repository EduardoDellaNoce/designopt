//! Behavior tests of the SSO (solution space optimization) figure adapters: run histories,
//! component-evolution figures, and the region figure helpers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_examples::sso_figures::{
    ComponentEvolutionOptions, EvolutionLayout, MissingEvidencePolicy, box_run_history,
    component_evolution, component_metrics_history, component_run_history,
    evolution_sample_classes, region_outline_2d, region_slice,
};
use designopt_plotting::{
    CandidatePlotOptions, SsoComparisonOptions, SsoComparisonRun, SsoMetricOptions, SsoRunKind,
    SsoStage, sso_comparison_views, sso_metric_views,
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

/// A seeded box run with both candidate boxes retained converts into a history that feeds the ten box views.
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

/// A seeded run with two one-coordinate components converts into a history that feeds the ten component views.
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

/// A stage that did not run in an iteration has NaN seconds, not zero, and a stage that ran keeps its seconds.
#[test]
fn stage_times_mark_stages_that_did_not_run_as_unavailable() -> Result<()> {
    let (domain, seed) = spaces()?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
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
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(2),
        // Without a shape policy, `shape` never runs; consolidation iterations do not grow.
        shape_exploration: None,
        shape_consolidation: None,
        ..ComponentSsoOptions::default()
    };
    let result = optimize_components_seeded(&mut disk, &initial, &domain, &layout, &options, 5)?;
    let history = component_run_history(&result)?;
    let series = |stage: SsoStage| {
        history
            .stage_times
            .iter()
            .find(|series| series.stage == stage)
            .map(|series| series.seconds.clone())
            .expect("the component stage table has the stage")
    };
    assert!(result.iterations.iter().all(|r| r.timings.shape.is_none()));
    assert!(series(SsoStage::Shape).iter().all(|v| v.is_nan()));
    for (record, (grow, generate)) in result.iterations.iter().zip(
        series(SsoStage::Grow)
            .into_iter()
            .zip(series(SsoStage::Generate)),
    ) {
        match record.timings.grow {
            Some(seconds) => assert_eq!(grow, seconds),
            None => assert!(grow.is_nan(), "a stage that did not run is unavailable"),
        }
        assert_eq!(Some(generate), record.timings.generate);
    }
    assert!(
        result
            .iterations
            .iter()
            .any(|record| record.timings.grow.is_none()),
        "the fixture has iterations without growth"
    );
    Ok(())
}

/// Component metrics without a history convert into an empty component history that a comparison accepts.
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

/// Separate figures are named per component and iteration; a series names one figure per component.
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

/// Without retained regions, the error policy fails, and the partial policy reports the missing evidence.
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

/// Under the partial policy, one missing region state does not discard the other states of the iteration.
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

/// Run a seeded one-component SSO on the ball `x . x <= 0.5` in `[-1, 1]^2 x [-z, z]` with
/// `explorations` exploration iterations and one consolidation iteration.
fn ball_run(z: f64, explorations: usize) -> Result<ComponentOptimizationResult> {
    let domain = DesignBox::new(array![-1.0, -1.0, -z], array![1.0, 1.0, z])?;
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
        maximum_exploration_iterations: Some(explorations),
        maximum_consolidation_iterations: Some(1),
        retain_regions: true,
        retain_samples: true,
        retain_evaluations: true,
        ..ComponentSsoOptions::default()
    };
    optimize_components_seeded(&mut disk, &initial, &domain, &layout, &options, 5)
}

/// Evolution options with grid step 0.1, for the three-coordinate tests.
fn grid(layout: EvolutionLayout) -> ComponentEvolutionOptions {
    ComponentEvolutionOptions {
        grid: CandidatePlotOptions {
            step_size: Some(0.1),
            ..CandidatePlotOptions::default()
        },
        ..coarse(layout)
    }
}

/// Return the screen vectors of the three edges of each 3D box of an SVG figure, one per axis.
fn box_frames(svg: &str) -> Vec<[(f64, f64); 3]> {
    // The open box draws three back panes, in axis order: pane `i` spans axes `i + 1` and
    // `i + 2` (modulo 3) as the closed path `a b c d` with `b - a` along the first of them and
    // `d - a` along the second. Panes are the closed four-corner paths with a 0.8-pixel outline.
    let panes: Vec<[(f64, f64); 4]> = svg
        .split("<path d=\"")
        .skip(1)
        .filter_map(|rest| {
            let (d, attributes) = rest.split_once('"')?;
            let attributes = attributes.split("/>").next()?;
            if !attributes.contains("stroke-width=\"0.8\" stroke-linejoin=\"round\"")
                || !d.ends_with('Z')
            {
                return None;
            }
            let points: Vec<(f64, f64)> = d
                .trim_end_matches('Z')
                .split(['M', 'L'])
                .filter(|point| !point.is_empty())
                .map(|point| {
                    let (x, y) = point.split_once(',').unwrap();
                    (x.parse().unwrap(), y.parse().unwrap())
                })
                .collect();
            points.try_into().ok()
        })
        .collect();
    let vector = |a: (f64, f64), b: (f64, f64)| (b.0 - a.0, b.1 - a.1);
    let (boxes, _) = panes.as_chunks::<3>();
    boxes
        .iter()
        .map(|[first, second, _]| {
            [
                vector(second[0], second[3]),
                vector(first[0], first[1]),
                vector(first[0], first[3]),
            ]
        })
        .collect()
}

/// Return the rows `(r0, r1)` of the screen vectors of the three box edges of a frame.
fn edge_rows(frame: &[(f64, f64); 3]) -> ([f64; 3], [f64; 3]) {
    // An orthographic view of a cube of edge `s` maps its edges by `s P`, where the rows of `P`
    // are orthonormal, so `r0` and `r1` are orthogonal and of equal length `s`.
    let [a, b, c] = *frame;
    ([a.0, b.0, c.0], [a.1, b.1, c.1])
}

/// Return the dot product of two rows.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Three-coordinate evolution figures carry the requested titles on separate figures and series panels.
#[test]
fn three_coordinate_evolution_writes_the_titles() -> Result<()> {
    let result = ball_run(1.0, 1)?;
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

/// A three-coordinate evolution figure draws the design-space box as a cube also for unequal ranges.
#[test]
fn three_coordinate_evolution_draws_a_cube() -> Result<()> {
    let result = ball_run(3.0, 1)?;
    let figures = component_evolution(
        &result,
        &ComponentEvolutionOptions {
            iteration_indices: Some(vec![0]),
            plot_legend: false,
            slice_panels: false,
            ..grid(EvolutionLayout::Separate)
        },
    )?;
    let frames = box_frames(&figures.plots[0].plot.svg);
    assert_eq!(frames.len(), 1);
    let (r0, r1) = edge_rows(&frames[0]);
    // The relative tolerance of 1 % covers the two decimals of the SVG coordinates.
    let scale = dot(r0, r0);
    assert!(
        (dot(r1, r1) - scale).abs() <= 0.01 * scale && dot(r0, r1).abs() <= 0.01 * scale,
        "the box is not a cube: rows {r0:?} and {r1:?}"
    );
    Ok(())
}

/// A three-coordinate figure classifies only the region states that its scene draws.
#[test]
fn three_coordinate_evolution_classifies_only_drawn_states() -> Result<()> {
    let result = ball_run(1.0, 1)?;
    let count = |reuse: bool| -> Result<usize> {
        let figures = component_evolution(
            &result,
            &ComponentEvolutionOptions {
                iteration_indices: Some(vec![0, 1]),
                reuse_trimmed_grid: reuse,
                slice_panels: false,
                ..grid(EvolutionLayout::Separate)
            },
        )?;
        Ok(figures.query_count)
    };
    // The scene draws no start region, so grid reuse saves no work there, as in DesignOptPy.
    let reused = count(true)?;
    assert!(reused > 0);
    assert_eq!(reused, count(false)?);
    Ok(())
}

/// In a three-coordinate series, the legend panel writes every legend line and keeps a full-size box.
#[test]
fn three_coordinate_series_legend_fits_its_panel() -> Result<()> {
    let result = ball_run(1.0, 1)?;
    let series = component_evolution(&result, &grid(EvolutionLayout::Series))?;
    let svg = &series.plots[0].plot.svg;
    for line in [
        "component 1",
        "acceptable (the label that drives trimming):",
        "meets every performance requirement",
    ] {
        assert!(
            svg.contains(&format!(">{line}</text>")),
            "no legend line {line}"
        );
    }
    let frames = box_frames(svg);
    assert_eq!(frames.len(), 2);
    let size = |frame: &[(f64, f64); 3]| {
        let (r0, r1) = edge_rows(frame);
        (dot(r0, r0) + dot(r1, r1)).sqrt()
    };
    assert!(
        size(&frames[0]) >= 0.99 * size(&frames[1]),
        "legend panel box {} < other box {}",
        size(&frames[0]),
        size(&frames[1])
    );
    Ok(())
}

/// A three-coordinate series of three panels asked for in three columns takes the two columns that fit.
#[test]
fn three_coordinate_series_takes_the_columns_that_fit() -> Result<()> {
    let result = ball_run(1.0, 2)?;
    let options = ComponentEvolutionOptions {
        columns: 3,
        slice_panels: false,
        ..grid(EvolutionLayout::Series)
    };
    let series = component_evolution(&result, &options)?;
    assert_eq!(box_frames(&series.plots[0].plot.svg).len(), 3);
    Ok(())
}

/// Return the `width` or `height` of the data area (clip rectangle) of each series panel, in grid order.
fn panel_data_sizes(svg: &str, attribute: &str) -> Vec<f64> {
    (0..)
        .map_while(|index| {
            let rect = svg
                .split(&format!("<clipPath id=\"panel-{index}\"><rect "))
                .nth(1)?;
            rect.split(&format!(" {attribute}=\""))
                .nth(1)?
                .split('"')
                .next()?
                .parse()
                .ok()
        })
        .collect()
}

/// In a two-coordinate series, every panel below the shared legend has the same data width.
#[test]
fn two_coordinate_series_panels_share_one_data_width() -> Result<()> {
    let result = component_run(vec![vec![0, 1]], 2, 1, true)?;
    let series = component_evolution(&result, &coarse(EvolutionLayout::Series))?;
    let svg = &series.plots[0].plot.svg;
    assert!(svg.contains(">region before trimming</text>"));
    assert!(!svg.contains("region after growth"));
    // Widths compare within 0.01 pixels, because the SVG writes two decimals.
    let widths = panel_data_sizes(svg, "width");
    assert_eq!(widths.len(), 3);
    assert!(
        widths.iter().all(|width| (width - widths[1]).abs() < 0.01),
        "data area widths {widths:?}"
    );
    Ok(())
}

/// In a one-coordinate series, every panel below the shared legend has the same data height.
#[test]
fn one_coordinate_series_panels_share_one_data_height() -> Result<()> {
    let result = component_run(vec![vec![0], vec![1]], 2, 1, true)?;
    let series = component_evolution(&result, &coarse(EvolutionLayout::Series))?;
    assert_eq!(series.plots.len(), 2);
    for figure in &series.plots {
        let svg = &figure.plot.svg;
        assert!(svg.contains(">acceptable sample</text>"), "{}", figure.name);
        let heights = panel_data_sizes(svg, "height");
        assert_eq!(heights.len(), 3, "{}", figure.name);
        assert!(
            heights
                .iter()
                .all(|height| (height - heights[1]).abs() <= 1.0),
            "{}: data area heights {heights:?}",
            figure.name
        );
    }
    Ok(())
}

/// Reusing the trimmed grid as the next start region gives the same SVG text with fewer classifier rows.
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

/// The sample classes of two one-coordinate box-shaped components equal those of DesignOptPy exactly.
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

/// The outline of a two-coordinate box region is one closed polyline on the box boundary.
#[test]
fn box_region_outline_is_its_rectangle() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, -1.0], array![2.0, 3.0])?;
    let candidate = DesignBox::new(array![0.0, 0.0], array![1.0, 2.0])?;
    let region = Region::BoundingBox(BoundingBoxRegion::from_box(bounds, candidate).unwrap());
    let polylines = region_outline_2d(&region, 0.1)?;
    assert_eq!(polylines.len(), 1);
    let outline = &polylines[0];
    assert!(outline.len() > 4);
    assert_eq!(outline.first(), outline.last());
    // Every point lies within one grid step of the rectangle: 0.1 along `x1` and 0.2 along `x2`.
    for &[x, y] in outline {
        assert!(
            (-0.1..=1.1).contains(&x) && (-0.2..=2.2).contains(&y),
            "{x}, {y}"
        );
        let near_side = x.abs().min((x - 1.0).abs()) <= 0.1;
        let near_end = y.abs().min((y - 2.0).abs()) <= 0.2;
        assert!(near_side || near_end, "{x}, {y} is far from the boundary");
    }
    Ok(())
}

/// A positive step too small for the grid limit gives an input error, not a panic.
#[test]
fn tiny_outline_step_is_an_input_error() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, -1.0], array![2.0, 2.0])?;
    let candidate = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let region = Region::BoundingBox(BoundingBoxRegion::from_box(bounds, candidate).unwrap());
    // A grid above the limit, a segment count above `usize::MAX`, and an infinite reciprocal.
    for step in [1e-5, 1e-30, f64::from_bits(1)] {
        assert!(
            matches!(
                region_outline_2d(&region, step),
                Err(DesignOptError::InvalidInput(_))
            ),
            "step {step}"
        );
    }
    Ok(())
}

/// The slice of a one-coordinate box region is one interval at the box bounds.
#[test]
fn box_region_interval_is_its_bounds() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let candidate = DesignBox::new(array![0.25], array![0.75])?;
    let region = Region::BoundingBox(BoundingBoxRegion::from_box(bounds, candidate).unwrap());
    let intervals = region_slice(&region, None, 0.001)?.intervals;
    assert_eq!(intervals.len(), 1);
    // Each end lies within one grid step (0.0005) of its bound.
    assert!((intervals[0][0] - 0.25).abs() <= 0.0005);
    assert!((intervals[0][1] - 0.75).abs() <= 0.0005);
    Ok(())
}
