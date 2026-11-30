//! Search coupled component regions `{[x1, x3], x2}` inside a sphere of good designs and compare their product with
//! the analytic disk-times-interval product.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_09_component_solution_space`.
//! A plain run saves its console lines, `components.svg`, the convergence views in `metrics/`, the evolution of the
//! first component in `evolution/`, and `Results.json` in a new run folder below `RESULTS`, then opens the figure
//! index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file. Add `--fast-first-run` for 100
//! samples and 5 iterations per phase instead of 300 and 20: the default search takes minutes in the debug build, so
//! start with the fast first run or add `--release`. `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_examples::lesson_records::{
    comparison_record, component_reason_text, component_search_record, reference_comparison,
    say_reference_comparisons,
};
use designopt_examples::run_results::number;
use designopt_examples::sso_figures::{
    ComponentEvolutionOptions, EvolutionLayout, component_evolution, component_run_history,
    region_slice,
};
use designopt_examples::{Capabilities, PANEL_SIZE, RunOptions, say};
use designopt_plotting::style::{MarkerShape, NEUTRAL_COLOR, item_color};
use designopt_plotting::{
    CandidatePlotOptions, LinePattern, OverlayGeometry, OverlayLayer, OverlayOptions, PlotOptions,
    SsoMetricOptions, SvgPlot, candidate_slice_svg, overlay_svg, sso_metric_views, svg_grid,
};
use designopt_regions::{CandidateRegion, GeometryWorkPolicy, Region};
use designopt_sso::PurityRegion;
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, initialize_component_regions,
    optimize_components_seeded,
};
use designopt_sso::estimate_solution_space_purity;
use ndarray::{Array1, Array2, ArrayView2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::json;

/// Seed of the component search. Native seeds do not reproduce NumPy samples.
const SEED: u64 = 19;
/// Seed of the independent validation generator.
const VALIDATION_SEED: u64 = 919;
/// Uniform validation designs of the component product.
const VALIDATION_SAMPLES: usize = 10_000;
/// Draw the evolution of the first component region in a saved run. It makes the search retain the regions,
/// samples, and labels of every iteration; retention does not change the search.
const PLOT_EVOLUTION: bool = true;
/// Radius of the ball of good designs.
const SPHERE_RADIUS: f64 = 5.0;

/// Return the deficit `(distance - 5) / 5` of each finite three-column design row.
///
/// The distance from the origin couples `x1`, `x2`, and `x3`, so no component can be judged alone. A design is good
/// when its deficit is at most zero. The division by the limit magnitude 5 is the normalization of the DesignOptPy
/// `MappingEvaluator`. There is no physical feasibility requirement.
fn sphere_distance(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        (samples.row(row).dot(&samples.row(row)).sqrt() - SPHERE_RADIUS) / SPHERE_RADIUS
    });
    DesignEvaluation::new(deficits, Array2::zeros((samples.nrows(), 0)))
}

/// Read the command words: `--fast-first-run`, `--help`, and the common options of [`RunOptions::accept`].
///
/// Output: the run options and the fast-first-run choice, or `None` after `--help`, which prints the options before
/// any run starts. Errors: an input error for an unknown word and the errors of `RunOptions::accept`.
fn arguments() -> Result<Option<(RunOptions, bool)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
    );
    let mut fast_first_run = false;
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let mut inputs = std::env::args_os().skip(1);
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        match flag.as_str() {
            "--fast-first-run" => fast_first_run = true,
            "--help" | "-h" => {
                println!(
                    "Tutorial 09: coupled component regions\n\n\
                     --fast-first-run   100 samples and 5 iterations per phase instead of 300 and 20\n\
                     --diagnostics      Print the iteration records of the search\n\
                     --no-show          Save the run folder, but do not open the figure index\n\
                     --no-save          Write no file\n\
                     --output DIRECTORY Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown argument {flag:?}; this lesson accepts --fast-first-run, --help, {}",
                    run.accepted_options()
                )));
            }
        }
    }
    Ok(Some((run, fast_first_run)))
}

/// Search the coupled components `{[x1, x3], x2}` in the radius-5 sphere and compare their product with the best
/// disk-times-interval product.
///
/// A design `[x1, x2, x3]` is good when its distance from the origin is at most 5. A component is a group of design
/// variables that one team or one part owns; each component region holds the values of its own variables. The
/// combined designs are all combinations of one design from each region, their Cartesian product. The product
/// condition asks that every combined design is good; then each team can choose any design of its region without
/// checking the others, which supports separate component design. The distance couples the variables, so the regions
/// depend on each other: a longer interval for `x2` leaves a smaller disk for `[x1, x3]`.
///
/// The search starts at `[0, 0, 0]` in `[-6, 6]^3` with 300 samples and 20 + 20 fixed iterations from the seed 19.
/// Planar trimming (slack 0.5, stated explicitly) cuts the two-variable component: it keeps the side of a plane
/// supported by kept samples, and the slack places the cut halfway through the displacement that the evidence
/// allows. Corner removal cuts the one-variable component; in one dimension both kinds trim interval ends.
///
/// Analytic product: a disk of radius `r` in `[x1, x3]` times `[-h, h]` in `x2` stays in the ball when
/// `r^2 + h^2 = 25`. Maximizing `2 * pi * r^2 * h = 2 * pi * (25 - h^2) * h` gives `25 - 3 * h^2 = 0`, so
/// `h = 5/sqrt(3) = 2.8868`, `r = 5 * sqrt(2/3) = 4.0825`, the disk area 52.3599, the interval length 5.7735, and the
/// volume 302.2999. The planar region is a polygon, not a disk, so its best possible area differs slightly.
///
/// The product volume multiplies the two component measures. Component `i` (zero-based) estimates its Monte Carlo
/// measure with the seed `trimming.measure.seed + i`, so the two estimates are independent and their product has no
/// bias from a shared random stream (`E[XY] = E[X] E[Y]` for independent estimates). Unless both component measures
/// are exact (`MeasureEstimate::exact`, printed with each standard error), the product is an estimate with sampling
/// error. A ratio above one then proves nothing: only an exact product volume above the reference would prove that
/// the product holds bad designs. Sampled purity draws 10000 designs, each component uniformly inside its region,
/// from their own generator (seed 919); it is a Monte Carlo estimate, and a purity of one does not prove that every
/// combined design is good. Native seeds do not reproduce the NumPy samples of the DesignOptPy lesson.
///
/// A saved run draws both component regions with their definition samples and the analytic disk and interval, the
/// convergence views, and the evolution of the first component (up to six evenly spaced iterations): growth expands
/// the region, and trimming removes the parts with bad samples. The evolution needs the regions and samples of every
/// iteration (about 2 MB for 20 + 20 iterations of 300 samples); retention does not change the search. Each drawn
/// region is classified on a grid of 101 x 101 nodes instead of the library default of the step 0.001 (about one
/// million nodes), so the view classifies about one percent of the nodes; the grid changes only the drawn boundary
/// detail.
fn main() -> Result<()> {
    let started = Instant::now();
    let Some((mut run, fast_first_run)) = arguments()? else {
        return Ok(());
    };
    // The DesignOptPy counterpart displays INFO records, so the SSO iteration records appear live here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let (number_samples, iterations) = if fast_first_run { (100, 5) } else { (300, 20) };
    let disk_radius = SPHERE_RADIUS * (2.0_f64 / 3.0).sqrt();
    let interval_half_width = SPHERE_RADIUS / 3.0_f64.sqrt();
    let product_volume = 2.0 * std::f64::consts::PI * disk_radius.powi(2) * interval_half_width;

    let domain = DesignBox::new(Array1::from_elem(3, -6.0), Array1::from_elem(3, 6.0))?;
    let origin = DesignBox::new(Array1::zeros(3), Array1::zeros(3))?;
    // Zero-based design variables of each component: [x1, x3] and x2.
    let layout = ComponentLayout::new(vec![vec![0, 2], vec![1]], 3)?;
    let regions = initialize_component_regions(
        &origin,
        &domain,
        &layout,
        &[
            ComponentRegionKind::Planar,
            ComponentRegionKind::CornerRemoval,
        ],
        &GeometryWorkPolicy::default(),
    )?;
    // The search record of `Results.json` and the convergence views need the iteration metrics; the evolution view
    // also needs the regions, samples, and labels of every iteration.
    let retain = out.diagnostics() || out.folder().is_some();
    let evolution = out.diagnostics() || (out.folder().is_some() && PLOT_EVOLUTION);
    let mut options = ComponentSsoOptions {
        number_samples,
        maximum_exploration_iterations: Some(iterations),
        maximum_consolidation_iterations: Some(iterations),
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        retain_iterations: retain,
        retain_samples: evolution,
        retain_evaluations: evolution,
        retain_regions: evolution,
        ..Default::default()
    };
    // The explicit slack keeps the lesson equal to DesignOptPy if a library default changes.
    options.trimming.planar.trimming_slack = 0.5;
    say!(
        out,
        "Lesson workload: {number_samples} samples per iteration, {iterations} exploration and {iterations} consolidation iterations"
    );
    if out.folder().is_some() && PLOT_EVOLUTION {
        say!(
            out,
            "The search saves the regions and samples of every iteration for the evolution view (about 2 MB for 20 + 20 iterations of 300 samples). Saving does not change the search."
        );
    }
    let result = optimize_components_seeded(
        &mut sphere_distance,
        &regions,
        &domain,
        &layout,
        &options,
        SEED,
    )?;
    say!(
        out,
        "Component search: {}, {} iterations",
        component_reason_text(result.termination_reason),
        result.n_iterations
    );
    // A missing estimate (the initial measurement was unavailable) stays unavailable, never zero.
    let measures: Vec<Option<f64>> = (0..layout.n_components())
        .map(|component| {
            result
                .final_component_measures
                .get(component)
                .and_then(|estimate| estimate.value)
                .filter(|value| value.is_finite())
        })
        .collect();
    let text = |value: Option<f64>| {
        value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}"))
    };
    say!(
        out,
        "Component measures: [x1, x3] {} (analytic disk area {:.4}), x2 {} (analytic interval length {:.4})",
        text(measures[0]),
        std::f64::consts::PI * disk_radius.powi(2),
        text(measures[1]),
        2.0 * interval_half_width
    );
    // An exact measure has no sampling error; an estimate carries its binomial standard error.
    for (component, estimate) in result.final_component_measures.iter().enumerate() {
        say!(
            out,
            "  Component {} measure: exact {}, standard error {}",
            component + 1,
            estimate.exact,
            text(estimate.standard_error)
        );
    }
    if out.diagnostics() {
        for record in &result.iterations {
            say!(
                out,
                "  {} {}: purity {:.4}, rollback {}",
                record.phase.as_str(),
                record.iteration,
                record.purity,
                record.rolled_back
            );
        }
    }

    // Independent validation: each component drawn uniformly inside its region, from its own generator.
    let estimate = estimate_solution_space_purity(
        &mut sphere_distance,
        PurityRegion::Components {
            regions: &result.candidate_regions,
            layout: &layout,
        },
        VALIDATION_SAMPLES,
        &mut ChaCha8Rng::seed_from_u64(VALIDATION_SEED),
    )?
    // A positive sample count always gives an estimate, so `None` signals a library defect.
    .ok_or_else(|| DesignOptError::Numerical("the validation drew no design".into()))?;
    // An unsampled component region gives no labels, so the purity is unavailable under the requested count.
    let comparison = reference_comparison(
        "Component product",
        measures[0]
            .zip(measures[1])
            .map(|(disk, interval)| disk * interval),
        Some(product_volume),
        &estimate.labels.to_vec(),
        VALIDATION_SAMPLES,
        None,
    )?;
    say_reference_comparisons(&out, std::slice::from_ref(&comparison))?;
    say!(
        out,
        "Analytic product: disk radius {disk_radius:.4}, interval half-width {interval_half_width:.4}, volume {product_volume:.4}"
    );

    if out.folder().is_some() {
        out.write_svg(
            "components.svg",
            &components_figure(&result.candidate_regions, disk_radius, interval_half_width)?,
        )?;
        let views = sso_metric_views(
            &component_run_history(&result)?,
            &SsoMetricOptions {
                reference_measure: Some(product_volume),
                reference_label: "largest disk-and-interval product".into(),
                ..Default::default()
            },
        )?;
        for view in &views {
            out.write_svg(&format!("metrics/{}.svg", view.name), &view.plot)?;
        }
        let count = result.iterations.len();
        if PLOT_EVOLUTION && count > 0 {
            let figures = component_evolution(
                &result,
                &ComponentEvolutionOptions {
                    component_indices: Some(vec![0]),
                    iteration_indices: Some(evenly_spaced(count)),
                    layout: EvolutionLayout::Series,
                    // One name per design variable: the view indexes the names with full-design indices.
                    variable_names: Some(vec!["x1".into(), "x2".into(), "x3".into()]),
                    // A grid of 101 x 101 nodes per drawn region. The default step 0.001 classifies about one
                    // million nodes per region; the coarser grid changes only the detail of the drawn boundary,
                    // not the search.
                    grid: CandidatePlotOptions {
                        step_size: Some(0.01),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )?;
            for figure in &figures.plots {
                out.write_svg(&format!("evolution/{}.svg", figure.name), &figure.plot)?;
            }
        }
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    if out.folder().is_some() {
        out.write_results(
            json!({
                "seed": SEED,
                "plot_evolution": PLOT_EVOLUTION,
                "validation_samples": VALIDATION_SAMPLES,
            }),
            json!({
                "search": component_search_record(&result)?,
                "reference": {
                    "disk_radius": number(disk_radius),
                    "interval_half_width": number(interval_half_width),
                    "volume": number(product_volume),
                },
                "comparison": comparison_record(&comparison),
            }),
        )?;
    }
    out.finish()
}

/// Return up to six evenly spaced zero-based iterations of `count` retained iterations.
///
/// The positions are `round(linspace(0, count - 1, min(6, count)))` without repeats, the selection of the DesignOptPy
/// lesson. With at most six positions, `t * (count - 1) / (k - 1)` never ends in one half, so the rounding rule does
/// not matter. Input: a positive count. Output: increasing indices that start at 0 and end at `count - 1`.
fn evenly_spaced(count: usize) -> Vec<usize> {
    let positions = count.min(6);
    let mut indices: Vec<usize> = (0..positions)
        .map(|step| {
            if positions == 1 {
                0
            } else {
                (step as f64 * (count - 1) as f64 / (positions - 1) as f64).round() as usize
            }
        })
        .collect();
    indices.dedup();
    indices
}

/// Draw both component regions, their definition samples, and the analytic disk and interval.
///
/// Inputs: the two returned regions (`[x1, x3]` and `x2`), the analytic disk radius, and the interval half-width.
/// Output: a grid of two columns, one row per component. The left panel draws the region from a grid over `[-5, 5]`
/// in each coordinate of the component (`region_slice`, classified by the region itself). The right panel draws the
/// definition samples of the region (inside as blue dots, outside as neutral crosses; inside and outside the region
/// are not good and bad designs) and the analytic reference as dashed neutral lines: the circle of the analytic disk
/// for component 1, the interval ends for component 2. Component 1 uses one scale on both axes, so the disk stays
/// round; the vertical axis of component 2 has no meaning, and its samples lie at height 0. A region without a
/// definition draws no samples. Errors: the classification and drawing errors.
fn components_figure(
    regions: &[Region],
    disk_radius: f64,
    interval_half_width: f64,
) -> Result<SvgPlot> {
    let inside_label = "definition samples inside the region";
    let outside_label = "definition samples outside the region";
    let reference_label = "largest disk and interval of the analytic product";
    let mut plots = Vec::new();
    for (component, region) in regions.iter().enumerate() {
        let dimension = region.bounds().dimension();
        let envelope = DesignBox::new(
            Array1::from_elem(dimension, -5.0),
            Array1::from_elem(dimension, 5.0),
        )?;
        // The grid steps of DesignOptPy: a finer grid for one coordinate.
        let step = if dimension == 1 { 0.001 } else { 0.01 };
        let (title, x_label, y_label) = if component == 0 {
            ("component 1: [x1, x3]", "x1", "x3")
        } else {
            ("component 2: x2", "x2", "")
        };
        plots.push(candidate_slice_svg(
            &region_slice(region, Some(&envelope), step)?,
            &[],
            &PlotOptions {
                title: title.into(),
                x_label: x_label.into(),
                y_label: y_label.into(),
                equal_aspect: (component == 0).then_some(true),
                // The tile grid keeps its panel size: the panel count sets the frame.
                width: PANEL_SIZE[0],
                height: PANEL_SIZE[1],
                ..Default::default()
            },
        )?);
        let mut layers = Vec::new();
        if let Some(definition) = region.definition() {
            let samples = definition.samples();
            // One-variable samples lie on the horizontal axis at height 0.
            let point = |row: usize| {
                [
                    samples[(row, 0)],
                    if dimension > 1 {
                        samples[(row, 1)]
                    } else {
                        0.0
                    },
                ]
            };
            let (inside, outside): (Vec<usize>, Vec<usize>) =
                (0..samples.nrows()).partition(|&row| definition.is_inside()[row]);
            layers.push(OverlayLayer {
                label: inside_label.into(),
                color: item_color(0),
                geometry: OverlayGeometry::Markers {
                    points: inside.into_iter().map(point).collect(),
                    shape: MarkerShape::Dot,
                    size: 4.0,
                },
            });
            layers.push(OverlayLayer {
                label: outside_label.into(),
                color: NEUTRAL_COLOR,
                geometry: OverlayGeometry::Markers {
                    points: outside.into_iter().map(point).collect(),
                    shape: MarkerShape::Cross,
                    size: 6.0,
                },
            });
        }
        let references: Vec<Vec<[f64; 2]>> = if component == 0 {
            vec![
                (0..=360)
                    .map(|degree| {
                        let angle = f64::from(degree).to_radians();
                        [disk_radius * angle.cos(), disk_radius * angle.sin()]
                    })
                    .collect(),
            ]
        } else {
            [-interval_half_width, interval_half_width]
                .map(|end| vec![[end, -1.0], [end, 1.0]])
                .to_vec()
        };
        for (index, points) in references.into_iter().enumerate() {
            layers.push(OverlayLayer {
                // One legend entry names both interval ends.
                label: if index == 0 {
                    reference_label.into()
                } else {
                    String::new()
                },
                color: NEUTRAL_COLOR,
                geometry: OverlayGeometry::Polyline {
                    points,
                    pattern: LinePattern::Dashed,
                    line_width: 1.5,
                },
            });
        }
        let options = if component == 0 {
            PlotOptions {
                title: "component 1: definition samples and analytic disk".into(),
                x_label: "x1".into(),
                y_label: "x3".into(),
                equal_aspect: Some(true),
                x_limits: Some((-5.0, 5.0)),
                y_limits: Some((-5.0, 5.0)),
                width: PANEL_SIZE[0],
                height: PANEL_SIZE[1],
                ..Default::default()
            }
        } else {
            PlotOptions {
                title: "component 2: definition samples and analytic interval".into(),
                x_label: "x2".into(),
                y_label: "no meaning (one-variable component)".into(),
                x_limits: Some((-5.0, 5.0)),
                y_limits: Some((-1.0, 1.0)),
                width: PANEL_SIZE[0],
                height: PANEL_SIZE[1],
                ..Default::default()
            }
        };
        plots.push(overlay_svg(&layers, &OverlayOptions::default(), &options)?);
    }
    svg_grid(&plots, 2)
}
