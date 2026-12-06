//! Search coupled component regions `{[x1, x3], x2}` inside a sphere of good designs and compare their product with
//! the analytic disk-times-interval product.
//!
//! A design `[x1, x2, x3]` is good when its distance from the origin is at most 5. A component is a group of design
//! variables that one team or one part owns; each component region holds the values of its own variables. The
//! combined designs are all combinations of one design from each region, their Cartesian product. The product
//! condition asks that every combined design is good. Then each team can choose any design of its region without
//! checking the others, which supports separate component design. The distance couples the variables, so the regions
//! depend on each other: a longer interval for `x2` leaves a smaller disk for `[x1, x3]`.
//!
//! The search starts at `[0, 0, 0]` in `[-6, 6]^3` with 300 samples and 20 + 20 fixed iterations from the seed 19.
//! Planar trimming (slack 0.5) cuts the two-variable component: it keeps the side of a plane supported by kept
//! samples, and the slack places the cut halfway through the displacement that the evidence allows. Corner removal
//! cuts the one-variable component; in one dimension both kinds trim interval ends.
//!
//! Analytic product: a disk of radius `r` in `[x1, x3]` times `[-h, h]` in `x2` stays in the ball when
//! `r^2 + h^2 = 25`. Maximizing `2 * pi * r^2 * h = 2 * pi * (25 - h^2) * h` gives `25 - 3 * h^2 = 0`, so
//! `h = 5/sqrt(3) = 2.8868`, `r = 5 * sqrt(2/3) = 4.0825`, the disk area 52.3599, the interval length 5.7735, and the
//! volume 302.2999. The planar region is a polygon, not a disk, so its best possible area differs slightly.
//!
//! The product volume multiplies the two component measures. Component `i` (zero-based) estimates its Monte Carlo
//! measure with the seed `trimming.measure.seed + i`, so the two estimates are independent and their product has no
//! bias from a shared random stream (`E[XY] = E[X] E[Y]` for independent estimates). Unless both component measures
//! are exact (`MeasureEstimate::exact`, printed with each standard error), the product is an estimate with sampling
//! error. A ratio above one then proves nothing: only an exact product volume above the reference would prove that
//! the product holds bad designs. Sampled purity draws 10000 designs, each component uniformly inside its region,
//! from their own generator (seed 919). It is a Monte Carlo estimate, and a purity of one does not prove that every
//! combined design is good.
//!
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_09_component_solution_space`.
//! Add `--fast-first-run` for 100 samples and 5 iterations per phase instead of 300 and 20: the default search takes
//! minutes in the debug build, so start with the fast first run or add `--release`. `--help` lists the options.
//!
//! A plain run saves its console lines, the figures, and `Results.json` in a new run folder below `RESULTS`, then
//! opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//! `components.svg` draws both component regions with their definition samples and the analytic disk and interval.
//! `metrics/` holds the convergence views. `evolution/` shows the first component at up to six evenly spaced
//! iterations: growth expands the region, and trimming removes the parts with bad samples. The evolution needs the
//! regions and samples of every iteration (about 2 MB for 20 + 20 iterations of 300 samples); retention does not
//! change the search. Each drawn region is
//! classified on a grid of 101 x 101 nodes; the grid changes only the drawn boundary detail.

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
    region_slice, variable_name,
};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{BLUE, MarkerShape, NEUTRAL_COLOR, darker_color};
use designopt_plotting::{
    AxesOptions, CandidatePlotOptions, CandidateSliceData, FigureOptions, LinePattern,
    OverlayGeometry, OverlayLayer, SsoMetricOptions, SvgPlot, sso_metric_views,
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

/// Seed of the component search.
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
/// when its deficit is at most zero. The division by the limit magnitude 5 normalizes the deficit. There is no
/// physical feasibility requirement.
fn sphere_distance(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        (samples.row(row).dot(&samples.row(row)).sqrt() - SPHERE_RADIUS) / SPHERE_RADIUS
    });
    DesignEvaluation::new(deficits, Array2::zeros((samples.nrows(), 0)))
}

/// Read the command words: `--fast-first-run`, `--help`, and the common options of [`RunOptions::accept`].
///
/// Returns the run options and the fast-first-run choice, or `None` after `--help`, which prints the options before
/// any run starts.
///
/// # Errors
///
/// `InvalidInput` for an unknown word, and the errors of [`RunOptions::accept`].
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

/// Run the component search, compare it with the analytic product, and save the figures.
fn main() -> Result<()> {
    let started = Instant::now();
    let Some((mut run, fast_first_run)) = arguments()? else {
        return Ok(());
    };
    // Show INFO records, so the SSO iteration records appear live.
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
    // The explicit slack keeps the lesson unchanged if a library default changes.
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
                    variable_names: Some((0..3).map(variable_name).collect()),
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
/// The positions are `round(linspace(0, count - 1, min(6, count)))` without repeats. With at most six positions,
/// `t * (count - 1) / (k - 1)` never ends in one half, so the rounding rule does not matter. `count` is positive.
/// The result holds increasing indices that start at 0 and end at `count - 1`.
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
/// `regions` holds the two returned regions (`[x1, x3]` and `x2`). The result is one row of two square panels below
/// one legend, 960 by 593 pixels in all (golden landscape), as the Python tutorial draws them. Each panel draws its
/// component region in blue, classified by the region itself on a grid over `[-5, 5]` in each coordinate of the
/// component (`region_slice`), and on top the definition samples of the region (inside as dark-blue dots, outside as
/// neutral crosses; inside and outside the region are not good and bad designs) and the components of the analytic
/// optimum as a dashed neutral line: the disk and the interval of the maximum-volume product of a disk and an
/// interval inside the sphere. Component 1 uses one scale on both axes, so the disk stays round. Component 2 names
/// its rows instead of a vertical axis: the samples, the region bar, and the analytic interval with solid end ticks.
/// The axes span `[-5.4, 5.4]`, so a sample at the edge of the grid stays whole. A region without a definition draws
/// no samples.
///
/// # Errors
///
/// The classification and drawing errors.
fn components_figure(
    regions: &[Region],
    disk_radius: f64,
    interval_half_width: f64,
) -> Result<SvgPlot> {
    // One-variable rows: the samples above the region bar, the analytic interval below it.
    let (sample_row, reference_row) = (0.5, -0.5);
    let mut slices = Vec::new();
    let mut panel_layers = Vec::new();
    let mut titles = Vec::new();
    let mut axes = Vec::new();
    for (component, region) in regions.iter().enumerate() {
        let dimension = region.bounds().dimension();
        let envelope = DesignBox::new(
            Array1::from_elem(dimension, -5.0),
            Array1::from_elem(dimension, 5.0),
        )?;
        // A finer grid for one coordinate.
        let step = if dimension == 1 { 0.001 } else { 0.01 };
        let mut slice = region_slice(region, Some(&envelope), step)?;
        // The axes show the classified area; a frame around it would add no information.
        slice.envelope.clear();
        slices.push(slice);
        let mut layers = Vec::new();
        if let Some(definition) = region.definition() {
            let samples = definition.samples();
            let point = |row: usize| {
                [
                    samples[(row, 0)],
                    if dimension > 1 {
                        samples[(row, 1)]
                    } else {
                        sample_row
                    },
                ]
            };
            let (inside, outside): (Vec<usize>, Vec<usize>) =
                (0..samples.nrows()).partition(|&row| definition.is_inside()[row]);
            layers.push(OverlayLayer {
                label: "definition samples inside the region".into(),
                color: darker_color(BLUE, 0.6),
                geometry: OverlayGeometry::Markers {
                    points: inside.into_iter().map(point).collect(),
                    shape: MarkerShape::Circle,
                    size: 5.0,
                },
            });
            layers.push(OverlayLayer {
                label: "definition samples outside the region".into(),
                color: NEUTRAL_COLOR,
                geometry: OverlayGeometry::Markers {
                    points: outside.into_iter().map(point).collect(),
                    shape: MarkerShape::Cross,
                    // The cross of DesignOptPy (scatter size 12): a span of 3.5 points.
                    size: 6.0,
                },
            });
        }
        // One legend entry names both components of the analytic optimum.
        let reference_label = "analytic optimum: maximum-volume disk × interval in the sphere";
        let dashed = |points: Vec<[f64; 2]>, label: &str| OverlayLayer {
            label: label.into(),
            color: NEUTRAL_COLOR,
            geometry: OverlayGeometry::Polyline {
                points,
                pattern: LinePattern::Dashed,
                line_width: 1.5,
            },
        };
        if component == 0 {
            titles.push(format!(
                "component 1: [{}, {}]",
                variable_name(0),
                variable_name(2)
            ));
            layers.push(dashed(
                (0..=360)
                    .map(|degree| {
                        let angle = f64::from(degree).to_radians();
                        [disk_radius * angle.cos(), disk_radius * angle.sin()]
                    })
                    .collect(),
                reference_label,
            ));
        } else {
            titles.push(format!("component 2: {}", variable_name(1)));
            layers.push(dashed(
                vec![
                    [-interval_half_width, reference_row],
                    [interval_half_width, reference_row],
                ],
                reference_label,
            ));
            for end in [-interval_half_width, interval_half_width] {
                layers.push(OverlayLayer {
                    label: String::new(),
                    color: NEUTRAL_COLOR,
                    geometry: OverlayGeometry::Polyline {
                        points: vec![[end, reference_row - 0.15], [end, reference_row + 0.15]],
                        pattern: LinePattern::Solid,
                        line_width: 1.5,
                    },
                });
            }
        }
        panel_layers.push(layers);
        let (x_label, y_label) = if component == 0 {
            (variable_name(0), variable_name(2))
        } else {
            (variable_name(1), String::new())
        };
        axes.push(AxesOptions {
            x_label,
            y_label,
            x_limits: Some((-5.4, 5.4)),
            y_limits: Some((-5.4, 5.4)),
            ..AxesOptions::default()
        });
    }
    let panels: Vec<_> = slices
        .iter()
        .zip(&panel_layers)
        .zip(&titles)
        .zip(&axes)
        .map(|(((slice, layers), title), axes)| (slice, layers.as_slice(), title.as_str(), axes))
        .collect();
    CandidateSliceData::layered_row_svg(
        &panels,
        &[
            (sample_row, "samples".into()),
            (0.0, "region".into()),
            (reference_row, "analytic interval".into()),
        ],
        "component region",
        &FigureOptions {
            width: 960,
            height: 480,
            ..Default::default()
        },
    )
}
