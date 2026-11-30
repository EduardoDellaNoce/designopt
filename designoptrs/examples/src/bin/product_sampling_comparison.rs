//! Compare the individual and the all-feasible sampler of a product of component regions.
//! From `designoptrs`: `cargo run -p designopt-examples --bin product_sampling_comparison`.
//!
//! Problem. A component solution space is a Cartesian product of component regions: a full design is inside when
//! each component region holds the coordinates of its component. This lesson samples such a product with the two
//! samplers of `designopt_sso::components` and counts their work. Three analytic component regions
//! (`designopt_regions::analytical_region` with a score provider) split four full-design variables with the layout
//! `[[0, 1], [2], [3]]`:
//!
//! - component 0: the disk of radius 0.3 at `(0.5, 0.5)` in `[0, 1]^2`, with the score `|x - c|^2 - 0.3^2`.
//!   Proposals come from the box `[0.2, 0.8]^2`, which also bounds the region, so a proposal is accepted with the
//!   probability `pi * 0.09 / 0.36 = pi/4`;
//! - component 1: the interval `[0, 0.4]` in `[0, 1]`, with the score `x - 0.4`; acceptance 0.4;
//! - component 2: the interval `[0.5, 1]` in `[0, 1]`, with the score `0.5 - x`; acceptance 0.5.
//!
//! Steps. From one `ChaCha8Rng` with seed 4, the lesson draws 200 full designs with `sample_individual_feasible` and
//! then with `sample_all_feasible`. No padding rows are kept (`RegionSamplingOptions::maximum_padding` 0, the
//! default). It reports the proposal and membership-test counts of each sampler beside their expectations.
//!
//! Theory. Both samplers use rejection sampling: they draw uniform proposals in a box and keep those inside the
//! region. Kept uniform proposals are uniform samples of the region. Both samplers therefore return uniform samples
//! of the same product region.
//!
//! - The all-feasible sampler, or joint sampler, proposes complete designs and keeps one only if every component
//!   accepts it. Its acceptance probability is the product `p1 p2 p3 = pi/4 * 0.4 * 0.5 = 0.157`, so it needs about
//!   `N / (p1 p2 p3)` proposals (1273 for `N = 200`), and every component tests every proposal (3820 tests).
//! - The individual sampler fills each component separately. Component `i` needs about `N / p_i` proposals and tests
//!   only itself: `200 (4/pi + 2.5 + 2) = 1155` tests in total. The product of independent uniform component samples
//!   is a uniform sample of the product.
//! - With many components, the product of the acceptance probabilities decays quickly. This is why component
//!   solution space optimization (SSO) uses the individual sampler by default. The joint sampler stays the simplest
//!   correct sampler. Use it, with its own generator, to draw an independent validation sample of a returned
//!   component solution space.
//! - "Feasible" in both sampler names means inside every component region. The samplers evaluate no requirement.
//!
//! A sampler counts every proposal of a batch, also the proposals after the last needed acceptance, so a measured
//! count can differ from its expectation. `sample_individual_feasible` draws batches of the requested count of
//! component proposals, so its count exceeds the expectation. `sample_all_feasible` sizes each batch by the missing
//! designs, so its count varies around the expectation. DesignOptPy uses the same batch rules; only the random
//! streams can make the counts differ.
//!
//! A plain run prints the regions, the measured counts of each sampler, and the expected counts. It saves
//! `Console Output.txt` and the figure `product_sampling_comparison.svg` (both samples of component 0 over the disk,
//! and both samples of components 1 and 2 over their product box) in a new run folder
//! `RESULTS/product_sampling_comparison/YYYY-MM-DD_HH-MM-SS` below the current folder, then opens the figure index.
//! Options: `--no-show` saves without opening the index; `--no-save` writes no file; `--output DIRECTORY` replaces
//! `RESULTS`. `--help` lists the options.
//!
//! Interactive path. Change `NUMBER_SAMPLES` or `SEED` and compare the measured counts with the expected counts.
//! Build regions with a smaller acceptance and watch the joint count grow with the product of the acceptance
//! probabilities.
//!
//! Figure. The individual sample is drawn in blue and the joint sample in purple; samples are neither good nor bad
//! designs, so they use item colors. The DesignOptPy figure draws the joint sample as open circles; here each sample
//! takes the marker shape of its series, the same in both panels. The disk is the exact circle, not a grid
//! classification. Each panel has its own legend.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::style::{BLUE, NEUTRAL_COLOR, PURPLE};
use designopt_plotting::{
    CoordinateOrder, PlotOptions, Series2d, SeriesStyle, SvgPlot, diagnostic_svg, svg_grid,
};
use designopt_regions::{
    AnalyticalScoreProvider, CandidateRegion, Region, RegionDescriptor, RegionError, RegionResult,
    RegionSamplingOptions, RegionSamplingResult, RegionSamplingTermination, analytical_region,
};
use designopt_sso::components::{ComponentLayout, sample_all_feasible, sample_individual_feasible};
use ndarray::{Array1, ArrayView2, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::json;

/// Probability that one uniform proposal of each component region is accepted: `pi/4`, 0.4, and 0.5.
const ACCEPTANCE_PROBABILITIES: [f64; 3] = [std::f64::consts::FRAC_PI_4, 0.4, 0.5];

/// Requested complete designs of each sample.
const NUMBER_SAMPLES: usize = 200;

/// Seed of the one generator of both samplers. The joint sampler continues its stream after the individual sampler.
const SEED: u64 = 4;

/// Center of the disk of component 0.
const DISK_CENTER: [f64; 2] = [0.5, 0.5];

/// Radius of the disk of component 0.
const DISK_RADIUS: f64 = 0.3;

/// The disk score `|x - c|^2 - r^2` of component 0.
#[derive(Clone)]
struct DiskScore {
    /// Disk center.
    center: [f64; 2],
    /// Positive disk radius.
    radius: f64,
}

impl AnalyticalScoreProvider for DiskScore {
    /// Return an independent copy; the score has no mutable state.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        Ok(Box::new(self.clone()))
    }

    /// Return one score per two-column row. A score at or below zero marks a point inside the disk.
    /// Errors: an input error for another column count.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        if samples.ncols() != 2 {
            return Err(RegionError::InvalidInput(
                "the disk score needs two columns".into(),
            ));
        }
        Ok(samples
            .rows()
            .into_iter()
            .map(|row| {
                (row[0] - self.center[0]).powi(2) + (row[1] - self.center[1]).powi(2)
                    - self.radius.powi(2)
            })
            .collect())
    }
}

/// The score of a half-line in one coordinate: `x - limit` keeps `x <= limit`, and `limit - x` keeps `x >= limit`.
#[derive(Clone)]
struct HalfLineScore {
    /// Finite boundary of the half-line.
    limit: f64,
    /// True keeps the points at or below the limit; false keeps the points at or above it.
    keep_below: bool,
}

impl AnalyticalScoreProvider for HalfLineScore {
    /// Return an independent copy; the score has no mutable state.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        Ok(Box::new(self.clone()))
    }

    /// Return one score per one-column row. A score at or below zero marks a point on the kept side.
    /// Errors: an input error for another column count.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        if samples.ncols() != 1 {
            return Err(RegionError::InvalidInput(
                "the half-line score needs one column".into(),
            ));
        }
        Ok(samples
            .column(0)
            .iter()
            .map(|&x| {
                if self.keep_below {
                    x - self.limit
                } else {
                    self.limit - x
                }
            })
            .collect())
    }
}

/// Both samples of the product region and the work of each sampler. The field names equal those of the DesignOptPy
/// record `ProductSamplingComparison`.
struct ProductSamplingComparison {
    /// The three component regions.
    regions: Vec<Region>,
    /// Layout `[[0, 1], [2], [3]]` of the four full-design variables.
    layout: ComponentLayout,
    /// Analytic acceptance probability of one proposal of each component: `(pi/4, 0.4, 0.5)`.
    acceptance_probabilities: [f64; 3],
    /// Result of `sample_individual_feasible`.
    individual: RegionSamplingResult,
    /// Result of `sample_all_feasible`.
    all_feasible: RegionSamplingResult,
    /// Component rows that the individual sampler proposed, `individual.attempted_count`.
    individual_proposals: usize,
    /// Complete designs that the joint sampler proposed, `all_feasible.attempted_count / 3`.
    all_feasible_proposals: usize,
    /// Component membership tests of the individual sampler, equal to its proposals: each component row is tested
    /// by its own component only.
    individual_membership_tests: usize,
    /// Component membership tests of the joint sampler, `all_feasible.attempted_count`: each of the three components
    /// tests every complete design.
    all_feasible_membership_tests: usize,
}

/// Convert a region error into the error type of this lesson.
///
/// Input: an error of a `designopt-regions` function. Output: `InvalidInput` for an input error, and `Numerical`
/// with the error text for every other variant (unavailable geometry, a sampling limit, a callback failure).
fn region_error(error: RegionError) -> DesignOptError {
    match error {
        RegionError::InvalidInput(message) => DesignOptError::InvalidInput(message),
        other => DesignOptError::Numerical(other.to_string()),
    }
}

/// Return the three analytic component regions and their layout.
///
/// Output: the disk region of component 0, proposed and bounded in `[0.2, 0.8]^2`; the interval regions of
/// components 1 and 2, whose scores alone decide membership (`consider_sampling_box` false); and the layout
/// `[[0, 1], [2], [3]]` of four full-design variables. Each region has a data-only descriptor with its parameters.
/// Errors: the input errors of the descriptors, boxes, regions, and layout.
fn component_regions() -> Result<(Vec<Region>, ComponentLayout)> {
    let unit_line = DesignBox::new(array![0.0], array![1.0])?;
    let half_line = |limit: f64, keep_below: bool| -> Result<Region> {
        let descriptor = RegionDescriptor::new(
            "designopt-examples.half-line",
            1,
            json!({"limit": limit, "keep_below": keep_below}),
        )
        .map_err(region_error)?;
        Ok(Region::Dynamic(
            analytical_region(
                descriptor,
                unit_line.clone(),
                None,
                false,
                Some(Box::new(HalfLineScore { limit, keep_below })),
            )
            .map_err(region_error)?,
        ))
    };
    let disk = analytical_region(
        RegionDescriptor::new(
            "designopt-examples.disk",
            1,
            json!({"center": DISK_CENTER, "radius": DISK_RADIUS}),
        )
        .map_err(region_error)?,
        DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?,
        Some(DesignBox::new(array![0.2, 0.2], array![0.8, 0.8])?),
        true,
        Some(Box::new(DiskScore {
            center: DISK_CENTER,
            radius: DISK_RADIUS,
        })),
    )
    .map_err(region_error)?;
    let regions = vec![
        Region::Dynamic(disk),
        half_line(0.4, true)?,
        half_line(0.5, false)?,
    ];
    let layout = ComponentLayout::new(vec![vec![0, 1], vec![2], vec![3]], 4)?;
    Ok((regions, layout))
}

/// Return an error unless a sampler result is complete.
///
/// Inputs: the sampler name and its result. Errors: a `Numerical` error that names the sampler and its termination.
fn require_complete(name: &str, result: &RegionSamplingResult) -> Result<()> {
    if result.termination == RegionSamplingTermination::Complete {
        return Ok(());
    }
    Err(DesignOptError::Numerical(format!(
        "{name} stopped with the termination {:?} before it filled the sample",
        result.termination
    )))
}

/// Sample the product region with the individual and the all-feasible sampler.
///
/// The function prints the component regions and the requested count. It then draws [`NUMBER_SAMPLES`] complete
/// designs with `sample_individual_feasible` and then with `sample_all_feasible`, from one generator seeded with
/// [`SEED`], and prints one line with the counts, batches, and seconds of each sampler when it finishes. Both use
/// `RegionSamplingOptions::default()`, which keeps no padding row, so the individual count holds component proposals
/// only.
///
/// Output: the comparison record. Errors: the errors of the regions and the samplers, and a `Numerical` error when a
/// sampler stops before it fills the sample.
fn compare_product_samplers(out: &RunOutput) -> Result<ProductSamplingComparison> {
    let (regions, layout) = component_regions()?;
    let probabilities = ACCEPTANCE_PROBABILITIES;
    say!(
        out,
        "Component regions: disk of radius 0.3 at (0.5, 0.5) proposed in [0.2, 0.8]^2 (acceptance pi/4 = {:.3}); \
         interval [0, 0.4] in [0, 1] (acceptance {}); interval [0.5, 1] in [0, 1] (acceptance {})",
        probabilities[0],
        probabilities[1],
        probabilities[2]
    );
    say!(out, "Requested complete designs: {NUMBER_SAMPLES}");
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let options = RegionSamplingOptions::default();
    let started = Instant::now();
    let individual =
        sample_individual_feasible(&regions, &layout, NUMBER_SAMPLES, &mut rng, &options)?;
    require_complete("sample_individual_feasible", &individual)?;
    say!(
        out,
        "sample_individual_feasible: {} component proposals, {} membership tests, {} batches, {:.2} s",
        individual.attempted_count,
        individual.attempted_count,
        individual.batches,
        started.elapsed().as_secs_f64()
    );
    let started = Instant::now();
    let all_feasible = sample_all_feasible(&regions, &layout, NUMBER_SAMPLES, &mut rng, &options)?;
    require_complete("sample_all_feasible", &all_feasible)?;
    let components = regions.len();
    say!(
        out,
        "sample_all_feasible: {} complete-design proposals, {} membership tests, {} batches, {:.2} s",
        all_feasible.attempted_count / components,
        all_feasible.attempted_count,
        all_feasible.batches,
        started.elapsed().as_secs_f64()
    );
    Ok(ProductSamplingComparison {
        individual_proposals: individual.attempted_count,
        all_feasible_proposals: all_feasible.attempted_count / components,
        individual_membership_tests: individual.attempted_count,
        all_feasible_membership_tests: all_feasible.attempted_count,
        regions,
        layout,
        acceptance_probabilities: probabilities,
        individual,
        all_feasible,
    })
}

/// Return a number with three significant digits in fixed notation, without trailing zeros or a trailing point.
///
/// Input: a finite number. Output: the text of Python `{:.3g}` for magnitudes in `[1e-4, 999.5)`, for example
/// `0.157`, `0.785`, and `0.4`; outside that range Python switches to an exponent, which this helper never writes.
/// Zero gives `0`, and a nonfinite value its Rust text.
fn three_significant(value: f64) -> String {
    if value == 0.0 || !value.is_finite() {
        return if value == 0.0 {
            "0".into()
        } else {
            value.to_string()
        };
    }
    let decimals = (2 - value.abs().log10().floor() as i32).max(0) as usize;
    let text = format!("{value:.decimals$}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text
    }
}

/// Print the expected counts of both samplers, the count sentence, and the joint acceptance probability.
///
/// Theory: component `i` needs about `N / p_i` proposals to accept `N` of them, so the individual sampler needs about
/// `N * sum(1 / p_i)`. The joint sampler needs about `N / prod(p_i)` complete designs, and each one costs one test per
/// component.
fn print_expectations(out: &RunOutput, comparison: &ProductSamplingComparison) {
    let count = comparison.individual.samples.nrows() as f64;
    let probabilities = comparison.acceptance_probabilities;
    let individual: f64 = count * probabilities.iter().map(|p| 1.0 / p).sum::<f64>();
    let joint_probability: f64 = probabilities.iter().product();
    let joint = count / joint_probability;
    say!(
        out,
        "Expected proposals until the last needed acceptance: sample_individual_feasible about {individual:.0} \
         component proposals; sample_all_feasible about {joint:.0} complete designs ({:.0} membership tests)",
        probabilities.len() as f64 * joint
    );
    say!(
        out,
        "A sampler counts every proposal of a batch, also the proposals after the last needed acceptance, so a \
         measured count can differ from the expectation."
    );
    let factors: Vec<String> = probabilities
        .iter()
        .map(|&p| three_significant(p))
        .collect();
    say!(
        out,
        "Joint acceptance probability {} = {}",
        three_significant(joint_probability),
        factors.join(" x ")
    );
}

/// Check the invariants of the comparison and return a `Numerical` error that names the first failed one.
///
/// The checks: both samples have [`NUMBER_SAMPLES`] rows; every row is inside every component region (the region's
/// `inside_labels` on the columns of its component); the joint membership tests equal the component count times the
/// complete proposals (each complete proposal costs one test per component, so the joint `attempted_count` is a
/// multiple of the component count); and the individual membership tests equal the individual proposals.
fn check_comparison(comparison: &ProductSamplingComparison) -> Result<()> {
    for (name, result) in [
        ("sample_individual_feasible", &comparison.individual),
        ("sample_all_feasible", &comparison.all_feasible),
    ] {
        if result.samples.nrows() != NUMBER_SAMPLES {
            return Err(DesignOptError::Numerical(format!(
                "{name} returned {} rows instead of {NUMBER_SAMPLES}",
                result.samples.nrows()
            )));
        }
        for (index, (region, columns)) in comparison
            .regions
            .iter()
            .zip(comparison.layout.indices())
            .enumerate()
        {
            let local = result.samples.select(Axis(1), columns);
            let inside = region.inside_labels(local.view()).map_err(region_error)?;
            if inside.iter().any(|&label| !label) {
                return Err(DesignOptError::Numerical(format!(
                    "{name} returned a row outside component region {index}"
                )));
            }
        }
    }
    let components = comparison.regions.len();
    if comparison.all_feasible_membership_tests != components * comparison.all_feasible_proposals
        || comparison.individual_membership_tests != comparison.individual_proposals
    {
        return Err(DesignOptError::Numerical(
            "the joint membership-test count is not a multiple of the component count, or the individual \
             proposal and test counts differ"
                .into(),
        ));
    }
    Ok(())
}

/// Return the samples of `result` on two full-design columns as points.
fn sample_points(result: &RegionSamplingResult, columns: [usize; 2]) -> Vec<[f64; 2]> {
    result
        .samples
        .rows()
        .into_iter()
        .map(|row| [row[columns[0]], row[columns[1]]])
        .collect()
}

/// Draw both samples over component 0 and over the product of components 1 and 2.
///
/// The left panel draws the disk boundary of component 0 (200 points, a line) and both samples on `x1` and `x2`. The
/// right panel draws the box `[0, 0.4] x [0.5, 1]` of components 1 and 2 as a dashed closed outline and both samples
/// on `x3` and `x4`. Both panels have one screen scale on `[0, 1]^2`, and each sample is the same series index in
/// both, so it keeps its color and marker shape. Errors: the errors of `diagnostic_svg` and `svg_grid`.
fn draw_comparison(comparison: &ProductSamplingComparison) -> Result<SvgPlot> {
    let samples = |columns: [usize; 2]| {
        [
            Series2d {
                label: "sample_individual_feasible".into(),
                points: sample_points(&comparison.individual, columns),
                color: BLUE,
                style: SeriesStyle::Scatter,
                dashed: false,
            },
            Series2d {
                label: "sample_all_feasible".into(),
                points: sample_points(&comparison.all_feasible, columns),
                color: PURPLE,
                style: SeriesStyle::Scatter,
                dashed: false,
            },
        ]
    };
    let options = |title: String, x_label: &str, y_label: &str| PlotOptions {
        title,
        x_label: x_label.into(),
        y_label: y_label.into(),
        x_limits: Some((0.0, 1.0)),
        y_limits: Some((0.0, 1.0)),
        equal_aspect: Some(true),
        width: 480,
        height: 500,
        ..Default::default()
    };
    let mut disk = vec![Series2d {
        label: "disk boundary".into(),
        points: (0..200)
            .map(|k| {
                let angle = 2.0 * std::f64::consts::PI * k as f64 / 199.0;
                [
                    DISK_CENTER[0] + DISK_RADIUS * angle.cos(),
                    DISK_CENTER[1] + DISK_RADIUS * angle.sin(),
                ]
            })
            .collect(),
        color: NEUTRAL_COLOR,
        style: SeriesStyle::Line(CoordinateOrder::AsProvided),
        dashed: false,
    }];
    disk.extend(samples([0, 1]));
    let mut product = vec![Series2d {
        label: "product of components 1 and 2".into(),
        points: vec![[0.0, 0.5], [0.4, 0.5], [0.4, 1.0], [0.0, 1.0], [0.0, 0.5]],
        color: NEUTRAL_COLOR,
        style: SeriesStyle::Line(CoordinateOrder::AsProvided),
        dashed: true,
    }];
    product.extend(samples([2, 3]));
    let disk_panel = diagnostic_svg(
        &disk,
        &[],
        &[],
        &options("Component 0: disk".into(), "x1", "x2"),
    )?;
    let product_panel = diagnostic_svg(
        &product,
        &[],
        &[],
        &options(
            format!(
                "Components 1 and 2: membership tests {} vs {}",
                comparison.individual_membership_tests, comparison.all_feasible_membership_tests
            ),
            "x3",
            "x4",
        ),
    )?;
    svg_grid(&[disk_panel, product_panel], 2)
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Compare the individual and the all-feasible sampler of a product of component regions.";

/// Compare the two product samplers, print their counts, check them, and save one figure.
///
/// Reference results: the expected work for 200 designs is about 1155 component proposals (and as many membership
/// tests) for the individual sampler, and about 1273 complete designs with 3820 membership tests for the joint
/// sampler; the joint acceptance probability is `pi/4 * 0.4 * 0.5 = 0.157`. The DesignOptPy lesson (seed 4) measures
/// 1600 individual tests in 8 batches and 1164 joint designs with 3492 tests in 39 batches. The native seeds do not
/// reproduce the NumPy draws, so the native counts can differ, with the same pattern. The individual counts are whole
/// batches of 200 component proposals, so they take few values and can agree: the native default run also measures
/// 1600 tests in 8 batches.
///
/// Limits: the samplers classify points only and evaluate no requirement. Errors: the errors of the regions, the
/// samplers, and the figure; a `Numerical` error when a sampler stops early or a self-check of `check_comparison`
/// fails.
fn main() -> Result<()> {
    let Some(mut run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    // The DesignOptPy counterpart displays INFO records. No library call of this lesson writes one today.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let comparison = compare_product_samplers(&out)?;
    print_expectations(&out, &comparison);
    check_comparison(&comparison)?;
    if out.folder().is_some() {
        out.write_svg(
            "product_sampling_comparison.svg",
            &draw_comparison(&comparison)?,
        )?;
    }
    out.finish()
}
