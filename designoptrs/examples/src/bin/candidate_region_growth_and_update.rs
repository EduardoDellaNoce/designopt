//! Fit, grow, and update candidate regions from labeled samples, one step at a time.
//! From `designoptrs`: `cargo run -p designopt-examples --bin candidate_region_growth_and_update`.
//!
//! A candidate region is the geometry that component solution space optimization (SSO) keeps for one group of design
//! variables. Each SSO iteration grows the regions and then trims them with a new labeled sample batch. This lesson
//! shows these steps alone, on small problems with known answers. It compares two convex representations of a region:
//!
//! - `"planar-trimming"`: a `PlanarRegion`. It starts as the domain box, and component trimming
//!   (`designopt_sso::components::trim_components`) adds planar cuts. Each cut keeps one side of a line (a
//!   half-plane) and removes one rejected sample with as few acceptable samples as possible.
//! - `"convex-hull"`: a `ConvexHullRegion`, the convex hull of the acceptable samples. The convex hull is the set of
//!   every convex combination of the samples: weighted sums with nonnegative weights that sum to one.
//!
//! The three lessons:
//!
//! - `fit_and_grow`. One thousand uniform samples in `[0, 1]^2` are acceptable when their distance `r` from
//!   `(0.5, 0.5)` lies in `[0.2, 0.4]`: an annulus, the region between two concentric circles. The accepted samples
//!   surround the rejected center, so the accepted region is not convex. Planar trimming excludes every rejected
//!   sample, the center included, so it keeps only a part of the ring. It uses `TrimmingPasses::Single`, because it is
//!   fast; component SSO uses `Reduced` by default, which can keep slightly more acceptable samples. The convex hull
//!   keeps every acceptable sample, but it also holds the rejected center. Expansion then moves the region outward by
//!   the growth rate 0.1 times the domain width and stays inside the domain: every cut and every face of the envelope
//!   box of a planar region moves outward, and a hull moves its vertices away from their centroid and refits. The
//!   grown region contains the fitted region and can hold rejected designs again; SSO trims it with the next batch.
//! - `fit_and_update`. A first batch is acceptable for `r` in `[0.15, 0.3]`, a second batch from the same stream for
//!   `r` in `[0.15, 0.25]`. The second batch rejects the designs between the radii 0.25 and 0.3, which the first batch
//!   accepted. Planar trimming only adds cuts, so the updated region lies inside the fitted region and excludes the
//!   rejected samples of both batches. The hull update (`ConvexHullRegion::refit`) first removes the earlier
//!   acceptable samples that the new outside labels contradict, then refits; the hull can still hold the rejected
//!   center, and it gives no subset guarantee.
//! - `trim_grow_trim`. Full designs have three variables in `[-6, 6]^3`. The component layout `[[0, 2], [1]]` gives
//!   two components: `[x1, x3]` and `[x2]`. Each component starts as an undefined corner-removal region
//!   (`CornerRemovalRegion::new` without cuts): a constructed region without evidence, whose membership is only its
//!   declared domain and whose measure is unavailable. Fifty Latin hypercube samples in `[-3, 3]^3` are acceptable
//!   within distance 4 of the origin. Component trimming (default `Reduced` passes and default corner settings)
//!   selects cuts that exclude rejected full designs; a full design is inside the product when every component region
//!   holds its coordinates. The first trimming attaches the samples as evidence, so an undefined region takes the box
//!   of its evidence instead of the whole domain. Expansion by the growth rate 0.01 (0.12 of the width 12) moves the
//!   corner anchors and the envelope outward. A second batch then trims the grown regions again. A not acceptable
//!   sample can lie inside the drawn component region when the other component excludes it, because the product, not
//!   one component, decides membership. The acceptance radius is 4, not 5: only 0.024 percent of `[-3, 3]^3` lies
//!   outside the ball of radius 5, so a batch of 50 samples holds about 0.012 rejected samples, and the lesson would
//!   almost never trim, which is its subject. With radius 4, 7.9 percent of the cube lies outside the ball, about
//!   four rejected samples per batch.
//!
//! Every result is sampled evidence. A count of acceptable samples inside a region describes the drawn samples, not
//! the whole region. A planar measure is a repeatable Monte Carlo estimate; hull and corner measures are exact when
//! the library can compute them. An unavailable measure prints `unavailable`, never zero.
//!
//! The convex-hull lessons need enough acceptable samples: a two-dimensional hull with an area needs three acceptable
//! samples that do not lie on one line (three noncollinear points). The update also needs three such points among the
//! acceptable second-batch samples when the second batch also holds not acceptable samples, because the hull of these
//! points restricts the earlier evidence, and the refit needs three such points in the merged evidence. Otherwise the
//! hull fit fails and the run stops with an error: an input error when no sample is acceptable, and a `Numerical`
//! error for degenerate geometry (one or two acceptable samples, or samples on one line). This depends on the drawn
//! samples, so it happens after the run folder opens, and a small `--samples` value can fail.
//!
//! A plain run prints one block for each lesson and representation: the sample counts, the shape of each region (cuts
//! or vertices), the samples that it keeps and holds, and its measure. It saves `Console Output.txt` and three
//! figures, `fit_and_grow.svg`, `fit_and_update.svg`, and `trim_grow_trim.svg`, in a new run folder
//! `RESULTS/candidate_region_growth_and_update/YYYY-MM-DD_HH-MM-SS` below the current folder, then opens the figure
//! index. Each figure shows the stages of one lesson, with one row for each representation. Options: `--samples N`
//! sets the samples of each annulus batch (default 1000, at least 4); `--no-show` saves without opening the index;
//! `--no-save` writes no file; `--output DIRECTORY` replaces `RESULTS`; `--help` lists the options.
//!
//! Interactive path. Change `GROWTH_RATE` and watch how many rejected samples the grown region holds. Change `PASSES`
//! to `TrimmingPasses::Reduced` and compare the acceptable samples that planar trimming keeps. Set
//! `ACCEPTANCE_RADIUS` to 5.0 and watch the trimming find almost no rejected sample.
//!
//! Figures. Each panel shows a region with its labeled samples: acceptable samples as green circles, not acceptable
//! samples as red crosses, and the region with a blue fill and a darker outline, from a grid of 251 nodes per axis of
//! the region's envelope. Both axes have one screen scale. The panel title names the region; the legend of each
//! figure, on its first panel, names the sample classes and states the label rule.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{
    DesignBox, DesignOptError, LatinHypercubeOptions, Result, sample_latin_hypercube_with_options,
};
use designopt_examples::sso_figures::{evolution_grid_height, region_slice, variable_name};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::style::{BAD_COLOR, BLUE, GOOD_COLOR, darker_color};
use designopt_plotting::{
    EvolutionLegend, EvolutionPanel, EvolutionRegion, EvolutionSampleClass, FigureOptions,
    RegionState, RegionStyle, SsoPhase, SvgPlot,
};
use designopt_regions::{
    CandidateRegion, ConvexHullRegion, CornerRemovalRegion, GeometryWorkPolicy, MeasureOptions,
    PlanarRegion, Region, RegionError, estimate_measure,
};
use designopt_sso::TrimmingPasses;
use designopt_sso::components::{
    ComponentLayout, ComponentTrimResult, ComponentTrimmingOptions, trim_components,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Samples of each annulus batch without `--samples`.
const DEFAULT_SAMPLES: usize = 1000;

/// Seed of every lesson call. Each call starts a new generator with it, so both representations of one lesson see the
/// same samples.
const SEED: u64 = 4;

/// Trimming passes of planar trimming in the annulus lessons: fast, and enough to exclude every rejected sample.
const PASSES: TrimmingPasses = TrimmingPasses::Single;

/// Growth rate of the fit-and-grow lesson, a fraction of the domain width.
const GROWTH_RATE: f64 = 0.1;

/// Samples of each batch of the trim, grow, and trim-again lesson.
const CORNER_SAMPLES: usize = 50;

/// Growth rate of the trim, grow, and trim-again lesson, a fraction of the domain width (0.01 of 12 is 0.12).
const CORNER_GROWTH_RATE: f64 = 0.01;

/// Acceptance radius of the trim, grow, and trim-again lesson. The radius 5 almost never trims (see the module
/// documentation).
const ACCEPTANCE_RADIUS: f64 = 4.0;

/// Grid step of the region panels, a fraction of each axis of the drawn region: 251 nodes per axis, 63,001 nodes per
/// region.
const STAGE_STEP: f64 = 0.004;

/// Center coordinate of the annulus of the two annulus lessons, on both axes.
const ANNULUS_CENTER: f64 = 0.5;

/// A candidate-region representation of the annulus lessons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CandidateMethod {
    /// A planar region, trimmed from the domain box.
    PlanarTrimming,
    /// The convex hull of the acceptable samples.
    ConvexHull,
}

impl CandidateMethod {
    /// Both representations, in run order.
    const ALL: [Self; 2] = [Self::PlanarTrimming, Self::ConvexHull];

    /// Return the exact name: `"planar-trimming"` or `"convex-hull"`.
    const fn as_str(self) -> &'static str {
        match self {
            Self::PlanarTrimming => "planar-trimming",
            Self::ConvexHull => "convex-hull",
        }
    }
}

/// The fit-and-grow lesson of one representation.
struct GrowthLesson {
    /// Representation of the regions.
    candidate_method: CandidateMethod,
    /// Uniform samples of shape `(n, 2)` in `[0, 1)^2`.
    samples: Array2<f64>,
    /// Acceptance labels: true when the distance from `(0.5, 0.5)` lies in `[0.2, 0.4]`.
    labels: Array1<bool>,
    /// Fitted region.
    candidate: Region,
    /// Fitted region expanded by the growth rate.
    grown_candidate: Region,
    /// Component trimming result of the planar fit; `None` for the convex hull, which needs no trimming.
    fit_trim: Option<ComponentTrimResult>,
    /// Executed growth rate, a nonnegative fraction of the domain width.
    growth_rate: f64,
}

/// The fit-and-update lesson of one representation.
struct UpdateLesson {
    /// Representation of the regions.
    candidate_method: CandidateMethod,
    /// First batch of shape `(n, 2)` in `[0, 1)^2`.
    samples: Array2<f64>,
    /// First-batch labels: true when the distance from `(0.5, 0.5)` lies in `[0.15, 0.3]`.
    labels: Array1<bool>,
    /// Second batch of shape `(n, 2)`, drawn after the first batch from the same stream.
    new_samples: Array2<f64>,
    /// Second-batch labels: true when the distance lies in `[0.15, 0.25]`.
    new_labels: Array1<bool>,
    /// Region fitted to the first batch.
    candidate: Region,
    /// Fitted region updated with the second batch.
    updated_candidate: Region,
    /// Planar trimming result of the first batch; `None` for the convex hull.
    fit_trim: Option<ComponentTrimResult>,
    /// Planar trimming result of the second batch; `None` for the convex hull.
    update_trim: Option<ComponentTrimResult>,
}

/// The trim, grow, and trim-again lesson of the corner-removal components.
struct GrowthUpdateLesson {
    /// Component layout `[[0, 2], [1]]` of the three full-design variables.
    layout: ComponentLayout,
    /// First Latin hypercube batch of shape `(n, 3)` in `[-3, 3]^3`.
    samples: Array2<f64>,
    /// First-batch labels: true when the distance from the origin is at most the acceptance radius.
    labels: Array1<bool>,
    /// Second batch of shape `(n, 3)`, drawn after the first batch from the same stream.
    new_samples: Array2<f64>,
    /// Second-batch labels.
    new_labels: Array1<bool>,
    /// Component regions trimmed with the first batch, in layout order.
    candidates: Vec<Region>,
    /// Trimmed regions expanded by the growth rate.
    grown_candidates: Vec<Region>,
    /// Grown regions trimmed again with the second batch.
    trimmed_candidates: Vec<Region>,
    /// Component trimming result of the first batch.
    first_trim: ComponentTrimResult,
    /// Component trimming result of the second batch.
    second_trim: ComponentTrimResult,
    /// Executed growth rate, a nonnegative fraction of the domain width.
    growth_rate: f64,
    /// Executed positive acceptance radius.
    acceptance_radius: f64,
}

/// Convert a region error into the error type of this lesson.
///
/// Input: an error of a `designopt-regions` function. Output: `InvalidInput` for an input error, and `Numerical`
/// with the error text for every other variant (unavailable or degenerate geometry, a sampling limit, a callback
/// failure).
fn region_error(error: RegionError) -> DesignOptError {
    match error {
        RegionError::InvalidInput(message) => DesignOptError::InvalidInput(message),
        other => DesignOptError::Numerical(other.to_string()),
    }
}

/// Return an input error unless `count` is at least 4.
fn check_count(count: usize, name: &str) -> Result<()> {
    if count < 4 {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be at least 4"
        )));
    }
    Ok(())
}

/// Return an input error unless `value` is finite and nonnegative, or positive when `positive` is true.
fn check_real(value: f64, name: &str, positive: bool) -> Result<()> {
    if !value.is_finite() || value < 0.0 || (positive && value == 0.0) {
        let requirement = if positive { "positive" } else { "nonnegative" };
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be finite and {requirement}"
        )));
    }
    Ok(())
}

/// Return the unit design domain `[0, 1]^2` of the annulus lessons.
fn unit_domain() -> Result<DesignBox> {
    DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])
}

/// Draw `count` uniform samples in `[0, 1)^2`, one row per sample, filled row by row from `rng`.
fn uniform_samples(count: usize, rng: &mut ChaCha8Rng) -> Array2<f64> {
    Array2::from_shape_simple_fn((count, 2), || rng.random::<f64>())
}

/// Return the annulus labels and violations of two-coordinate samples.
///
/// Inputs: samples of shape `(n, 2)` and radii with `0 <= inner < outer` around `(0.5, 0.5)`. Output: labels, true
/// for `inner <= r <= outer`, and the violation `max(inner - r, r - outer)`, which is positive exactly for the
/// rejected samples.
fn annulus(samples: &Array2<f64>, inner: f64, outer: f64) -> (Array1<bool>, Array1<f64>) {
    let radius: Array1<f64> = samples
        .rows()
        .into_iter()
        .map(|row| (row[0] - ANNULUS_CENTER).hypot(row[1] - ANNULUS_CENTER))
        .collect();
    let labels = radius.mapv(|r| inner <= r && r <= outer);
    let violation = radius.mapv(|r| (inner - r).max(r - outer));
    (labels, violation)
}

/// Trim planar regions until they exclude every rejected sample, and return the trimming result.
///
/// Inputs: the samples, their labels (the acceptable samples are the viable rows; every row is useful), the
/// violation of every row, the regions to trim, their layout, the passes, and the lesson generator. Output: the
/// trimming result. `trim_components` orders the rejected rows by their violation with the default order mode,
/// ascending then descending. The generator is drawn from only for random
/// orders, which this lesson does not use. Errors: the errors of `trim_components`.
fn trim(
    samples: &Array2<f64>,
    labels: &Array1<bool>,
    scores: &Array1<f64>,
    regions: &[Region],
    layout: &ComponentLayout,
    passes: TrimmingPasses,
    rng: &mut ChaCha8Rng,
) -> Result<ComponentTrimResult> {
    trim_components(
        regions,
        layout,
        samples.view(),
        labels.view(),
        Array1::from_elem(samples.nrows(), true).view(),
        scores.view(),
        &ComponentTrimmingOptions {
            passes,
            ..Default::default()
        },
        rng,
    )
}

/// Return the domain box of `[0, 1]^2` as a planar region without cuts, ready for trimming.
fn planar_start() -> Result<Region> {
    Ok(Region::Planar(
        PlanarRegion::from_box(unit_domain()?, unit_domain()?, Vec::new()).map_err(region_error)?,
    ))
}

/// Fit a candidate region to annulus samples and grow it once.
///
/// The function draws `number_samples` uniform samples in `[0, 1)^2` from a new `ChaCha8Rng` with `seed` and labels a
/// sample acceptable when its distance `r` from `(0.5, 0.5)` lies in `[0.2, 0.4]`. Planar trimming trims the domain
/// box with one component that holds both variables; the violation `max(0.2 - r, r - 0.4)` orders the rejected
/// samples. The convex hull is fitted to the acceptable samples. The fitted region is then expanded by `growth_rate`.
///
/// Inputs: the representation, at least 4 samples, a finite nonnegative growth rate, the trimming passes of planar
/// trimming (the hull ignores them), and the seed. Output: the lesson record.
/// Errors: an input error for fewer than 4 samples or an invalid growth rate (checked before the draw); the errors of
/// trimming, fitting, and growth. For the convex hull, an input error when no sample is acceptable, and a `Numerical`
/// error when the acceptable samples hold fewer than three noncollinear points, so the hull has no area.
fn fit_and_grow(
    candidate_method: CandidateMethod,
    number_samples: usize,
    growth_rate: f64,
    passes: TrimmingPasses,
    seed: u64,
) -> Result<GrowthLesson> {
    check_count(number_samples, "number_samples")?;
    check_real(growth_rate, "growth_rate", false)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let samples = uniform_samples(number_samples, &mut rng);
    let (labels, violation) = annulus(&samples, 0.2, 0.4);
    let policy = GeometryWorkPolicy::default();
    let (candidate, fit_trim) = match candidate_method {
        CandidateMethod::PlanarTrimming => {
            let layout = ComponentLayout::new(vec![vec![0, 1]], 2)?;
            let result = trim(
                &samples,
                &labels,
                &violation,
                &[planar_start()?],
                &layout,
                passes,
                &mut rng,
            )?;
            (result.candidate_regions[0].clone(), Some(result))
        }
        CandidateMethod::ConvexHull => (
            Region::ConvexHull(
                ConvexHullRegion::fit(unit_domain()?, samples.view(), labels.view(), &policy)
                    .map_err(region_error)?,
            ),
            None,
        ),
    };
    let grown_candidate = candidate
        .expanded(growth_rate, &policy)
        .map_err(region_error)?;
    Ok(GrowthLesson {
        candidate_method,
        samples,
        labels,
        candidate,
        grown_candidate,
        fit_trim,
        growth_rate,
    })
}

/// Fit a candidate region to one annulus batch and update it with a narrower batch.
///
/// The function draws two batches of `number_samples` uniform samples in `[0, 1)^2` from one new `ChaCha8Rng` with
/// `seed`, both before any trimming, so the second batch follows the first batch directly in the stream. The first
/// batch is acceptable for a distance `r` from `(0.5, 0.5)` in `[0.15, 0.3]`, the second for `r` in `[0.15, 0.25]`.
/// Planar trimming trims the domain box with the first batch and the fitted region again with the second batch. The
/// convex hull is fitted to the first batch and updated with the second batch (`ConvexHullRegion::refit`).
///
/// Inputs: the representation, at least 4 samples per batch, the trimming passes of both planar trims, and the seed.
/// Output: the lesson record. Errors: an input error for fewer than 4 samples (checked before the draw); the errors of
/// trimming and fitting. For the convex hull, an error when a hull has no area (an input error when its evidence holds
/// no acceptable sample, else a `Numerical` error for degenerate geometry): the first fit needs three noncollinear
/// acceptable first-batch samples, the update needs three among the acceptable second-batch samples when the second
/// batch also holds not acceptable samples, and the refit needs three in the merged acceptable evidence.
fn fit_and_update(
    candidate_method: CandidateMethod,
    number_samples: usize,
    passes: TrimmingPasses,
    seed: u64,
) -> Result<UpdateLesson> {
    check_count(number_samples, "number_samples")?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let samples = uniform_samples(number_samples, &mut rng);
    let new_samples = uniform_samples(number_samples, &mut rng);
    let (labels, violation) = annulus(&samples, 0.15, 0.3);
    let (new_labels, new_violation) = annulus(&new_samples, 0.15, 0.25);
    let policy = GeometryWorkPolicy::default();
    let (candidate, updated_candidate, fit_trim, update_trim) = match candidate_method {
        CandidateMethod::PlanarTrimming => {
            let layout = ComponentLayout::new(vec![vec![0, 1]], 2)?;
            let first = trim(
                &samples,
                &labels,
                &violation,
                &[planar_start()?],
                &layout,
                passes,
                &mut rng,
            )?;
            let fitted = first.candidate_regions[0].clone();
            // Planar trimming only adds cuts to the fitted region.
            let second = trim(
                &new_samples,
                &new_labels,
                &new_violation,
                std::slice::from_ref(&fitted),
                &layout,
                passes,
                &mut rng,
            )?;
            let updated = second.candidate_regions[0].clone();
            (fitted, updated, Some(first), Some(second))
        }
        CandidateMethod::ConvexHull => {
            let hull =
                ConvexHullRegion::fit(unit_domain()?, samples.view(), labels.view(), &policy)
                    .map_err(region_error)?;
            let updated = hull
                .refit(new_samples.view(), new_labels.view(), &policy)
                .map_err(region_error)?;
            (
                Region::ConvexHull(hull),
                Region::ConvexHull(updated),
                None,
                None,
            )
        }
    };
    Ok(UpdateLesson {
        candidate_method,
        samples,
        labels,
        new_samples,
        new_labels,
        candidate,
        updated_candidate,
        fit_trim,
        update_trim,
    })
}

/// Trim corner-removal components, grow them, and trim them again with a second batch.
///
/// The function builds two undefined corner-removal regions for the layout `[[0, 2], [1]]` in `[-6, 6]^3`. From one
/// new `ChaCha8Rng` with `seed` it draws two batches of `number_samples` Latin hypercube samples in `[-3, 3]^3`, both
/// before any trimming. A sample is acceptable when its distance from the origin is at most `acceptance_radius`; the
/// score `distance - acceptance_radius` orders the rejected samples. Component trimming (default options: `Reduced`
/// passes, all corner orientations, slack 0.5, normalization on) trims the regions with the first batch. Each trimmed
/// region is then expanded by `growth_rate`, and the second batch trims the grown regions again.
///
/// Inputs: at least 4 samples per batch, a finite nonnegative growth rate, a finite positive acceptance radius, and
/// the seed. Output: the lesson record. Errors: an input error for an invalid input (checked before the draw); the
/// errors of sampling, trimming, and growth.
fn trim_grow_trim(
    number_samples: usize,
    growth_rate: f64,
    acceptance_radius: f64,
    seed: u64,
) -> Result<GrowthUpdateLesson> {
    check_count(number_samples, "number_samples")?;
    check_real(growth_rate, "growth_rate", false)?;
    check_real(acceptance_radius, "acceptance_radius", true)?;
    let layout = ComponentLayout::new(vec![vec![0, 2], vec![1]], 3)?;
    let regions = vec![
        Region::CornerRemoval(
            CornerRemovalRegion::new(
                DesignBox::new(array![-6.0, -6.0], array![6.0, 6.0])?,
                Vec::new(),
            )
            .map_err(region_error)?,
        ),
        Region::CornerRemoval(
            CornerRemovalRegion::new(DesignBox::new(array![-6.0], array![6.0])?, Vec::new())
                .map_err(region_error)?,
        ),
    ];
    let sample_box = DesignBox::new(array![-3.0, -3.0, -3.0], array![3.0, 3.0, 3.0])?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut batch = || {
        sample_latin_hypercube_with_options(
            &sample_box,
            number_samples,
            &mut rng,
            &LatinHypercubeOptions::default(),
        )
        .map(|result| result.samples)
    };
    let samples = batch()?;
    let new_samples = batch()?;
    let score = |rows: &Array2<f64>| -> Array1<f64> {
        rows.rows()
            .into_iter()
            .map(|row| row.dot(&row).sqrt() - acceptance_radius)
            .collect()
    };
    let (first_score, second_score) = (score(&samples), score(&new_samples));
    let labels = first_score.mapv(|value| value <= 0.0);
    let new_labels = second_score.mapv(|value| value <= 0.0);
    let options = ComponentTrimmingOptions::default();
    let all_useful = Array1::from_elem(number_samples, true);
    let first_trim = trim_components(
        &regions,
        &layout,
        samples.view(),
        labels.view(),
        all_useful.view(),
        first_score.view(),
        &options,
        &mut rng,
    )?;
    let candidates = first_trim.candidate_regions.clone();
    let policy = GeometryWorkPolicy::default();
    let grown_candidates = candidates
        .iter()
        .map(|region| region.expanded(growth_rate, &policy))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(region_error)?;
    let second_trim = trim_components(
        &grown_candidates,
        &layout,
        new_samples.view(),
        new_labels.view(),
        all_useful.view(),
        second_score.view(),
        &options,
        &mut rng,
    )?;
    let trimmed_candidates = second_trim.candidate_regions.clone();
    Ok(GrowthUpdateLesson {
        layout,
        samples,
        labels,
        new_samples,
        new_labels,
        candidates,
        grown_candidates,
        trimmed_candidates,
        first_trim,
        second_trim,
        growth_rate,
        acceptance_radius,
    })
}

/// Return a region measure with four significant digits in fixed notation, trailing zeros kept.
///
/// Input: a measure, or `None` when it is unavailable. Output: `unavailable` for `None`, `0.000` for zero, and
/// otherwise `d` decimals with `d = max(0, 3 - floor(log10(|value|)))`, for example `5.900` and `0.06935`. A `%g`
/// format would drop the trailing zeros.
fn measure_text(value: Option<f64>) -> String {
    let Some(value) = value else {
        return "unavailable".into();
    };
    if value == 0.0 {
        return "0.000".into();
    }
    if !value.is_finite() {
        return value.to_string();
    }
    let decimals = (3 - value.abs().log10().floor() as i32).max(0) as usize;
    format!("{value:.decimals$}")
}

/// Return the measure of a region: exact when the library computes one, else a repeatable Monte Carlo estimate with
/// the default measure options, or `None` when the measure is unavailable. Errors: the errors of `estimate_measure`.
fn region_measure(region: &Region) -> Result<Option<f64>> {
    Ok(estimate_measure(
        region,
        &MeasureOptions::default(),
        &GeometryWorkPolicy::default(),
    )
    .map_err(region_error)?
    .value)
}

/// Return `"<count> <noun>"` with an `s` for every count but one, for example `1 corner cut` or `3 corner cuts`.
fn plural(count: usize, noun: &str) -> String {
    if count == 1 {
        format!("{count} {noun}")
    } else {
        format!("{count} {noun}s")
    }
}

/// Return the size of a region's definition: `<k> cuts` for a planar region, `convex hull with <k> vertices` for a
/// hull, and `<k> corner cuts` for a corner-removal region. Errors: a `Numerical` error for another region type,
/// which this lesson never builds.
fn shape_text(region: &Region) -> Result<String> {
    match region {
        Region::Planar(planar) => Ok(plural(planar.cuts().len(), "cut")),
        Region::ConvexHull(hull) => Ok(format!(
            "convex hull with {} vertices",
            hull.vertices().nrows()
        )),
        Region::CornerRemoval(corner) => Ok(plural(corner.cuts().len(), "corner cut")),
        _ => Err(DesignOptError::Numerical(
            "the lesson region is neither planar, a hull, nor a corner removal".into(),
        )),
    }
}

/// Return which rows a region classifies as inside. Errors: the classification errors of the region.
fn inside(region: &Region, rows: ArrayView2<'_, f64>) -> Result<Array1<bool>> {
    region.inside_labels(rows).map_err(region_error)
}

/// Return the number of rows where both labels are true.
fn count_both(first: &Array1<bool>, second: impl Iterator<Item = bool>) -> usize {
    first.iter().zip(second).filter(|&(&a, b)| a && b).count()
}

/// Return `yes` or `no`.
fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

/// Print the counts and measures of one fit-and-grow lesson.
///
/// Inputs: the run output, the lesson, the executed passes (printed for planar trimming only), and the elapsed seconds
/// of the lesson call (sampling, fitting, and growing). "Keeps" and "holds" count the samples that the region
/// classifies as inside. Errors: the classification and measure errors of the regions.
fn print_growth(
    out: &RunOutput,
    lesson: &GrowthLesson,
    passes: TrimmingPasses,
    seconds: f64,
) -> Result<()> {
    let labels = &lesson.labels;
    let accepted = labels.iter().filter(|&&label| label).count();
    let passes_text = if lesson.fit_trim.is_some() {
        format!("; trimming passes {}", passes.as_str())
    } else {
        String::new()
    };
    say!(
        out,
        "Fit and grow, {}: {} samples in [0, 1]^2, {accepted} acceptable (distance from (0.5, 0.5) in [0.2, 0.4]){passes_text}",
        lesson.candidate_method.as_str(),
        labels.len()
    );
    let fitted = inside(&lesson.candidate, lesson.samples.view())?;
    let search = lesson.fit_trim.as_ref().map_or(String::new(), |result| {
        format!(
            "; {} passes, search complete: {}",
            result.passes_completed,
            yes_no(result.search_complete)
        )
    });
    say!(
        out,
        "  fitted region: {}; keeps {} of {accepted} acceptable samples; holds {} not acceptable samples; measure {}{search}; {seconds:.2} s",
        shape_text(&lesson.candidate)?,
        count_both(&fitted, labels.iter().copied()),
        count_both(&fitted, labels.iter().map(|label| !label)),
        measure_text(region_measure(&lesson.candidate)?)
    );
    let grown = inside(&lesson.grown_candidate, lesson.samples.view())?;
    say!(
        out,
        "  grown region (growth rate {}): holds {} acceptable and {} not acceptable samples; measure {}",
        lesson.growth_rate,
        count_both(&grown, labels.iter().copied()),
        count_both(&grown, labels.iter().map(|label| !label)),
        measure_text(region_measure(&lesson.grown_candidate)?)
    );
    Ok(())
}

/// Return the rows of both batches of an update lesson, first batch first.
fn both_batches(first: &Array2<f64>, second: &Array2<f64>) -> Result<Array2<f64>> {
    ndarray::concatenate(Axis(0), &[first.view(), second.view()])
        .map_err(|error| DesignOptError::Numerical(format!("stack both batches: {error}")))
}

/// Return whether every row of `rows` that `inner` holds is inside `outer` (the subset relation at these rows).
fn holds_subset(inner: &Region, outer: &Region, rows: ArrayView2<'_, f64>) -> Result<bool> {
    let inner_labels = inside(inner, rows)?;
    let outer_labels = inside(outer, rows)?;
    Ok(inner_labels
        .iter()
        .zip(&outer_labels)
        .all(|(&is_inner, &is_outer)| !is_inner || is_outer))
}

/// Print the counts and measures of one fit-and-update lesson.
///
/// Inputs: the run output, the lesson, and the elapsed seconds of the lesson call. The last line checks the subset
/// relation at the samples of both batches only: planar trimming guarantees it; the hull update does not, so the line
/// can print `no` there. Errors: the classification and measure errors of the regions.
fn print_update(out: &RunOutput, lesson: &UpdateLesson, seconds: f64) -> Result<()> {
    let (labels, new_labels) = (&lesson.labels, &lesson.new_labels);
    let accepted = labels.iter().filter(|&&label| label).count();
    let new_accepted = new_labels.iter().filter(|&&label| label).count();
    say!(
        out,
        "Fit and update, {}: first batch {} samples, {accepted} acceptable (distance in [0.15, 0.3]); second batch {} samples, {new_accepted} acceptable (distance in [0.15, 0.25])",
        lesson.candidate_method.as_str(),
        labels.len(),
        new_labels.len()
    );
    let fitted = inside(&lesson.candidate, lesson.samples.view())?;
    say!(
        out,
        "  fitted region (first batch): {}; keeps {} of {accepted} acceptable first-batch samples; holds {} not acceptable first-batch samples; measure {}; {seconds:.2} s",
        shape_text(&lesson.candidate)?,
        count_both(&fitted, labels.iter().copied()),
        count_both(&fitted, labels.iter().map(|label| !label)),
        measure_text(region_measure(&lesson.candidate)?)
    );
    let updated = inside(&lesson.updated_candidate, lesson.new_samples.view())?;
    say!(
        out,
        "  updated region (second batch): {}; keeps {} of {new_accepted} acceptable second-batch samples; holds {} not acceptable second-batch samples; measure {}",
        shape_text(&lesson.updated_candidate)?,
        count_both(&updated, new_labels.iter().copied()),
        count_both(&updated, new_labels.iter().map(|label| !label)),
        measure_text(region_measure(&lesson.updated_candidate)?)
    );
    let rows = both_batches(&lesson.samples, &lesson.new_samples)?;
    say!(
        out,
        "  updated region inside the fitted region at every sample of both batches: {}",
        yes_no(holds_subset(
            &lesson.updated_candidate,
            &lesson.candidate,
            rows.view()
        )?)
    );
    Ok(())
}

/// Print the counts and measures of the trim, grow, and trim-again lesson.
///
/// "Left inside the product" is `ComponentTrimResult::residual_exclusions`: the rejected samples that every
/// component region still holds. Errors: the measure errors of the regions.
fn print_growth_update(out: &RunOutput, lesson: &GrowthUpdateLesson) -> Result<()> {
    let trimmed = |regions: &[Region], result: &ComponentTrimResult| -> Result<String> {
        let mut items = Vec::new();
        for (index, region) in regions.iter().enumerate() {
            items.push(format!(
                "component {index}: {}, measure {}",
                shape_text(region)?,
                measure_text(region_measure(region)?)
            ));
        }
        Ok(format!(
            "{}; not acceptable samples left inside the product: {}",
            items.join("; "),
            result.residual_exclusions
        ))
    };
    let batch = |labels: &Array1<bool>| {
        let accepted = labels.iter().filter(|&&label| label).count();
        format!(
            "{accepted} acceptable, {} not acceptable",
            labels.len() - accepted
        )
    };
    let components: Vec<String> = lesson
        .layout
        .indices()
        .iter()
        .enumerate()
        .map(|(index, columns)| {
            let names: Vec<String> = columns
                .iter()
                .map(|column| format!("x{}", column + 1))
                .collect();
            format!("{index} [{}]", names.join(", "))
        })
        .collect();
    say!(
        out,
        "Trim, grow, trim again: corner-removal components {} in [-6, 6]^3; {} Latin hypercube samples per batch in [-3, 3]^3; acceptable when the distance from the origin is at most {}",
        components.join(" and "),
        lesson.labels.len(),
        lesson.acceptance_radius
    );
    say!(out, "  first batch: {}", batch(&lesson.labels));
    say!(
        out,
        "  trimmed: {}",
        trimmed(&lesson.candidates, &lesson.first_trim)?
    );
    let mut grown = Vec::new();
    for (index, region) in lesson.grown_candidates.iter().enumerate() {
        grown.push(format!(
            "component {index} measure {}",
            measure_text(region_measure(region)?)
        ));
    }
    say!(
        out,
        "  grown (growth rate {}): {}",
        lesson.growth_rate,
        grown.join("; ")
    );
    say!(out, "  second batch: {}", batch(&lesson.new_labels));
    say!(
        out,
        "  trimmed again: {}",
        trimmed(&lesson.trimmed_candidates, &lesson.second_trim)?
    );
    Ok(())
}

/// Check the invariants of the three lessons and return a `Numerical` error that names the first failed one.
///
/// The checks: every sample inside a fitted region is inside its grown region; the fitted convex hull holds every
/// acceptable sample; every sample of both batches inside an updated planar region is inside the fitted region
/// (planar trimming only adds cuts); each planar trim of the update lesson reports as residual exclusions exactly the
/// not acceptable samples of its batch that its region holds; and for each corner-removal component, every projected
/// sample of both batches inside the trimmed region, or inside the region trimmed again, is inside the grown region.
fn check_lessons(
    growth: &[GrowthLesson],
    update: &[UpdateLesson],
    growth_update: &GrowthUpdateLesson,
) -> Result<()> {
    let failure = |text: String| Err(DesignOptError::Numerical(text));
    for lesson in growth {
        let method = lesson.candidate_method.as_str();
        if !holds_subset(
            &lesson.candidate,
            &lesson.grown_candidate,
            lesson.samples.view(),
        )? {
            return failure(format!(
                "a sample inside the fitted {method} region is outside the grown region"
            ));
        }
        if lesson.candidate_method == CandidateMethod::ConvexHull {
            let fitted = inside(&lesson.candidate, lesson.samples.view())?;
            if fitted
                .iter()
                .zip(&lesson.labels)
                .any(|(&is_inside, &label)| label && !is_inside)
            {
                return failure("the fitted convex hull misses an acceptable sample".into());
            }
        }
    }
    for lesson in update {
        let rows = both_batches(&lesson.samples, &lesson.new_samples)?;
        if lesson.candidate_method == CandidateMethod::PlanarTrimming
            && !holds_subset(&lesson.updated_candidate, &lesson.candidate, rows.view())?
        {
            return failure(
                "a sample inside the updated planar region is outside the fitted region".into(),
            );
        }
        for (result, region, samples, labels) in [
            (
                &lesson.fit_trim,
                &lesson.candidate,
                &lesson.samples,
                &lesson.labels,
            ),
            (
                &lesson.update_trim,
                &lesson.updated_candidate,
                &lesson.new_samples,
                &lesson.new_labels,
            ),
        ] {
            let Some(result) = result else {
                continue;
            };
            let held = count_both(
                &inside(region, samples.view())?,
                labels.iter().map(|label| !label),
            );
            if held != result.residual_exclusions {
                return failure(format!(
                    "the trimmed planar region holds {held} not acceptable samples, but its trimming reports {}",
                    result.residual_exclusions
                ));
            }
        }
    }
    let rows = both_batches(&growth_update.samples, &growth_update.new_samples)?;
    for (index, columns) in growth_update.layout.indices().iter().enumerate() {
        let local = rows.select(Axis(1), columns);
        let grown = &growth_update.grown_candidates[index];
        if !holds_subset(&growth_update.candidates[index], grown, local.view())?
            || !holds_subset(
                &growth_update.trimmed_candidates[index],
                grown,
                local.view(),
            )?
        {
            return failure(format!(
                "a sample inside a trimmed region of component {index} is outside its grown region"
            ));
        }
    }
    Ok(())
}

/// One stage panel: classified samples on the displayed coordinates, an optional region with its state, and a title.
struct Stage<'a> {
    /// Samples on the two displayed coordinates, one row per sample.
    points: Array2<f64>,
    /// Class of each sample: acceptable or not acceptable, and in a component figure the classes of
    /// [`component_classes`].
    classes: Vec<EvolutionSampleClass>,
    /// The region drawn under the samples with its state, or `None` for a samples-only panel. The state only selects
    /// a legend key, which these figures hide.
    region: Option<(&'a Region, RegionState)>,
    /// The region of the stage before, drawn as a dashed outline, or `None`. A small change, such as a growth step,
    /// is then visible inside one panel.
    previous: Option<&'a Region>,
    /// Panel title; it names the region.
    title: String,
}

/// Draw a grid of stage panels with three columns below one legend of the region and the sample classes.
///
/// Inputs: the stages in row order (three per row), the two axis labels, the limits of both axes, the note below
/// the panels, which states the label rule, and legend labels that replace the default label of a class. Each region is classified on a grid of its plot envelope with step [`STAGE_STEP`]
/// (`region_slice`) and drawn as a blue fill at opacity 0.25 with a darker blue edge of width 1; the region of the
/// stage before is a dashed darker blue outline without fill, keyed "previous stage". Acceptable samples
/// are green circles, not acceptable samples red crosses, in the marker of their class. The legend names the region
/// once as "candidate region", because the same figure shows fitted, grown, trimmed, and updated regions and the panel
/// titles name the stage, and it names only the sample classes that the figure draws. The figure is 1020 pixels wide, and its height is the
/// nearest figure shape (`evolution_grid_height`). Errors: the errors of `region_slice` and of
/// `EvolutionPanel::grid_svg`.
fn stage_figure(
    stages: &[Stage<'_>],
    axis_labels: [&str; 2],
    limits: [f64; 2],
    note: &str,
    class_labels: Vec<(EvolutionSampleClass, String)>,
) -> Result<SvgPlot> {
    let style = RegionStyle {
        fill: BLUE,
        fill_alpha: 0.25,
        edge: darker_color(BLUE, 0.7),
        edge_width: 1.0,
        dashed: false,
    };
    let classes: Vec<EvolutionSampleClass> = EvolutionSampleClass::ALL
        .into_iter()
        .filter(|class| stages.iter().any(|stage| stage.classes.contains(class)))
        .collect();
    let previous_style = RegionStyle {
        fill_alpha: 0.0,
        edge_width: 0.8,
        dashed: true,
        ..style.clone()
    };
    let mut panels = Vec::new();
    for stage in stages {
        let mut regions = match stage.region {
            Some((region, state)) => vec![EvolutionRegion {
                state,
                slice: region_slice(region, None, STAGE_STEP)?,
                style: style.clone(),
            }],
            None => Vec::new(),
        };
        if let Some(region) = stage.previous {
            regions.push(EvolutionRegion {
                state: RegionState::Trimmed,
                slice: region_slice(region, None, STAGE_STEP)?,
                style: previous_style.clone(),
            });
        }
        panels.push(EvolutionPanel {
            title: stage.title.clone(),
            axis_labels: axis_labels
                .iter()
                .map(|label| (*label).to_owned())
                .collect(),
            limits: vec![limits; 2],
            regions,
            sample_points: stage.points.clone(),
            sample_classes: stage.classes.clone(),
            sample_colors: stage
                .classes
                .iter()
                .map(|&class| {
                    if class == EvolutionSampleClass::Acceptable {
                        GOOD_COLOR
                    } else {
                        BAD_COLOR
                    }
                })
                .collect(),
            point_size: 8.0,
            phase: SsoPhase::Exploration,
            first_iteration: false,
        });
    }
    let legend = EvolutionLegend {
        show: true,
        title: String::new(),
        states: Some(Vec::new()),
        classes: Some(classes),
        region_labels: vec!["candidate region".into(), "previous stage".into()],
        class_labels,
        // The note style of the figure, as in DesignOptPy: the rule is not a legend entry.
        notes: vec![note.to_owned()],
    };
    let columns = stages.len().clamp(1, 3);
    let width = 1020;
    let height = evolution_grid_height(&panels[0], &legend, panels.len(), columns, width)?;
    EvolutionPanel::grid_svg(
        &panels,
        columns,
        &legend,
        &FigureOptions {
            width,
            height,
            ..FigureOptions::default()
        },
    )
}

/// Return the class of each sample of acceptance labels: acceptable or not acceptable.
fn label_classes(labels: &Array1<bool>) -> Vec<EvolutionSampleClass> {
    labels
        .iter()
        .map(|&label| {
            if label {
                EvolutionSampleClass::Acceptable
            } else {
                EvolutionSampleClass::NotAcceptable
            }
        })
        .collect()
}

/// Return the class of each sample of a component stage. A not acceptable sample inside the drawn region is
/// `ExcludedByOtherComponent` when another component region excludes it and `InsideEveryTrimmed` when every component
/// region holds it; the other samples take the classes of [`label_classes`]. Inputs: the full designs, their labels,
/// the component regions of the stage, and the columns of each component (the first is drawn). Errors: the
/// classification errors of the regions.
fn component_classes(
    samples: &Array2<f64>,
    labels: &Array1<bool>,
    regions: &[Region],
    columns: &[Vec<usize>],
) -> Result<Vec<EvolutionSampleClass>> {
    let drawn = inside(&regions[0], samples.select(Axis(1), &columns[0]).view())?;
    let mut others = Array1::from_elem(samples.nrows(), true);
    for (region, columns) in regions.iter().zip(columns).skip(1) {
        others &= &inside(region, samples.select(Axis(1), columns).view())?;
    }
    Ok(label_classes(labels)
        .into_iter()
        .zip(drawn.iter().zip(&others))
        .map(|(class, (&in_drawn, &in_others))| match class {
            EvolutionSampleClass::NotAcceptable if in_drawn && in_others => {
                EvolutionSampleClass::InsideEveryTrimmed
            }
            EvolutionSampleClass::NotAcceptable if in_drawn => {
                EvolutionSampleClass::ExcludedByOtherComponent
            }
            other => other,
        })
        .collect())
}

/// Return the first two columns of two-coordinate samples, or the columns of a component, as stage points.
fn columns_of(samples: &Array2<f64>, columns: &[usize]) -> Array2<f64> {
    samples.select(Axis(1), columns)
}

/// Draw the fit-and-grow stages, one row per lesson: the labeled samples, the fitted region, and the grown region.
fn draw_growth(lessons: &[GrowthLesson]) -> Result<SvgPlot> {
    let mut stages = Vec::new();
    for item in lessons {
        let method = item.candidate_method.as_str();
        let points = columns_of(&item.samples, &[0, 1]);
        stages.push(Stage {
            points: points.clone(),
            classes: label_classes(&item.labels),
            region: None,
            previous: None,
            title: format!("{method}: labeled samples"),
        });
        stages.push(Stage {
            points: points.clone(),
            classes: label_classes(&item.labels),
            region: Some((&item.candidate, RegionState::Trimmed)),
            previous: None,
            title: format!("{method}: fitted region"),
        });
        stages.push(Stage {
            points,
            classes: label_classes(&item.labels),
            region: Some((&item.grown_candidate, RegionState::Grown)),
            previous: None,
            title: format!("{method}: grown by {}", short_number(item.growth_rate)),
        });
    }
    // The panels of a row show one set of samples again, so the count note counts marks; the note
    // names the samples once.
    let shared = lessons
        .iter()
        .all(|item| item.samples == lessons[0].samples);
    let count = lessons.first().map_or(0, |item| item.samples.nrows());
    let mut note = format!(
        "acceptable: distance from (0.5, 0.5) in [0.2, 0.4]; the same {count} samples in {}",
        if shared { "every panel" } else { "each row" }
    );
    if let Some(first) = lessons.first()
        && lessons
            .iter()
            .all(|item| item.growth_rate == first.growth_rate)
    {
        note.push('\n');
        note.push_str(&growth_note(first.growth_rate, 0.0, 1.0));
    }
    stage_figure(
        &stages,
        ["$x_{1}$", "$x_{2}$"],
        [0.0, 1.0],
        &note,
        Vec::new(),
    )
}

/// Return a number for a figure text with at most six decimals and without trailing zeros, so a product such as
/// `0.01 * 12` reads 0.12.
fn short_number(value: f64) -> String {
    let text = format!("{value:.6}");
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// Return the note line that states the growth distance of `rate` (a nonnegative fraction of the design-space width)
/// for the design-space interval `[lower, upper]` of the drawn coordinates: the distance in axis units, the rate as a
/// percentage of the width, and the interval (the axes can show less of it). The panel titles give the distance
/// alone, so a reader can read it against the axes.
fn growth_note(rate: f64, lower: f64, upper: f64) -> String {
    let width = upper - lower;
    format!(
        "grown by {}: {} % of the design-space width, from ${}$ to ${}$",
        short_number(rate * width),
        short_number(100.0 * rate),
        short_number(lower),
        short_number(upper)
    )
}

/// Draw the fit-and-update stages, one row per lesson: the first batch, the region fitted to it, and the updated
/// region with the second batch.
fn draw_update(lessons: &[UpdateLesson]) -> Result<SvgPlot> {
    let mut stages = Vec::new();
    for item in lessons {
        let method = item.candidate_method.as_str();
        let points = columns_of(&item.samples, &[0, 1]);
        stages.push(Stage {
            points: points.clone(),
            classes: label_classes(&item.labels),
            region: None,
            previous: None,
            title: format!("{method}: first batch"),
        });
        stages.push(Stage {
            points,
            classes: label_classes(&item.labels),
            region: Some((&item.candidate, RegionState::Trimmed)),
            previous: None,
            title: format!("{method}: fitted to the first batch"),
        });
        stages.push(Stage {
            points: columns_of(&item.new_samples, &[0, 1]),
            classes: label_classes(&item.new_labels),
            region: Some((&item.updated_candidate, RegionState::Trimmed)),
            previous: None,
            title: format!("{method}: updated with the second batch"),
        });
    }
    stage_figure(
        &stages,
        ["$x_{1}$", "$x_{2}$"],
        [0.0, 1.0],
        "acceptable: distance from (0.5, 0.5) in [0.15, 0.3] (first batch), [0.15, 0.25] (second batch)",
        Vec::new(),
    )
}

/// Draw the first component (zero-based index 0, named "component 1" in the titles) at the three stages of the trim,
/// grow, and trim-again lesson: trimmed with the first batch, grown, and trimmed again with the second batch. The
/// samples are projected on the full-design columns of that component (`x1` and `x3`), and the axes span `[-4, 4]^2`.
/// A projected not acceptable sample can lie inside the drawn region when the region of component 2 of the same stage
/// excludes it: the product of the component regions decides membership. Such a sample is an open triangle, and a not
/// acceptable sample that both regions hold is a square. The note gives the count of each class in each panel, only
/// for a class that a panel shows. Errors: the classification errors of the regions.
fn draw_growth_update(lesson: &GrowthUpdateLesson) -> Result<SvgPlot> {
    let indices = lesson.layout.indices();
    let columns = &indices[0];
    // The growth rate is a fraction of the design-space width of the component.
    let bounds = lesson.candidates[0].bounds();
    let (lower, upper) = (bounds.lower()[0], bounds.upper()[0]);
    let width = upper - lower;
    let mut stages = Vec::new();
    // Each later panel draws the outline of the stage before, so the growth step of 1 % of the width shows.
    for (samples, labels, regions, state, previous, title) in [
        (
            &lesson.samples,
            &lesson.labels,
            &lesson.candidates,
            RegionState::Trimmed,
            None,
            "component 1: trimmed with batch 1".to_owned(),
        ),
        (
            &lesson.samples,
            &lesson.labels,
            &lesson.grown_candidates,
            RegionState::Grown,
            Some(&lesson.candidates[0]),
            format!(
                "component 1: grown by {}, batch 1",
                short_number(lesson.growth_rate * width)
            ),
        ),
        (
            &lesson.new_samples,
            &lesson.new_labels,
            &lesson.trimmed_candidates,
            RegionState::Trimmed,
            Some(&lesson.grown_candidates[0]),
            "component 1: trimmed with batch 2".to_owned(),
        ),
    ] {
        stages.push(Stage {
            points: columns_of(samples, columns),
            classes: component_classes(samples, labels, regions, indices)?,
            region: Some((&regions[0], state)),
            previous,
            title,
        });
    }
    let names: Vec<String> = columns
        .iter()
        .map(|&column| variable_name(column))
        .collect();
    // Not acceptable samples inside the drawn component-1 region, split by component 2.
    let count = |class: EvolutionSampleClass| -> Vec<usize> {
        stages
            .iter()
            .map(|stage| stage.classes.iter().filter(|&&c| c == class).count())
            .collect()
    };
    let panel_counts = |counts: &[usize]| -> String {
        counts
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };
    let excluded = count(EvolutionSampleClass::ExcludedByOtherComponent);
    let held = count(EvolutionSampleClass::InsideEveryTrimmed);
    let mut membership = String::from(
        "The markers classify full designs. The product region holds a design only when every component region \
         holds it",
    );
    if excluded.iter().any(|&count| count > 0) {
        membership.push_str(&format!(
            ",\nso component 2 ($x_{{2}}$) excludes the not acceptable samples inside the drawn region (triangles; \
             count by panel, left to right: {}).",
            panel_counts(&excluded)
        ));
    } else {
        membership.push('.');
    }
    if held.iter().any(|&count| count > 0) {
        membership.push_str(&format!(
            "\nThe product region holds not acceptable samples (squares; count by panel, left to right: {}).",
            panel_counts(&held)
        ));
    }
    stage_figure(
        &stages,
        [names[0].as_str(), names[1].as_str()],
        [-4.0, 4.0],
        &format!(
            "acceptable: distance of ($x_{{1}}$, $x_{{2}}$, $x_{{3}}$) from the origin at most {}\n{}\n{membership}",
            lesson.acceptance_radius,
            growth_note(lesson.growth_rate, lower, upper)
        ),
        vec![
            (
                EvolutionSampleClass::ExcludedByOtherComponent,
                "not acceptable, inside the drawn region,\nexcluded by another component".into(),
            ),
            (
                EvolutionSampleClass::InsideEveryTrimmed,
                "not acceptable, inside every component region".into(),
            ),
        ],
    )
}

/// Read the command line: the common options, `--samples N`, and `--help`.
///
/// Output: the run options and the samples of each annulus batch (default 1000), or `None` after `--help`, which prints
/// the options. Errors: an input error for an unknown option, a missing or unreadable value, fewer than 4 samples, and
/// the errors of `RunOptions::accept`. Reading creates no file.
fn arguments() -> Result<Option<(RunOptions, usize)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut samples = DEFAULT_SAMPLES;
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
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Candidate region growth and update\n\n\
                     --samples N          Samples of each annulus batch, at least 4 (default {DEFAULT_SAMPLES}). The convex hull\n\
                     \x20                    needs three acceptable samples that do not lie on one line (for the update, also\n\
                     \x20                    among the acceptable second-batch samples when that batch is mixed, and in the\n\
                     \x20                    merged evidence); otherwise the run stops with an error after the run folder\n\
                     \x20                    opens (an input error without any acceptable sample, else a numerical error),\n\
                     \x20                    so a small value can fail\n\
                     --no-show            Save the run folder, but do not open the figure index\n\
                     --no-save            Write no file\n\
                     --output DIRECTORY   Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--samples" => {
                let value = inputs
                    .next()
                    .map(|value| value.to_string_lossy().into_owned())
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput("--samples requires a value".into())
                    })?;
                samples = value.parse().map_err(|_| {
                    DesignOptError::InvalidInput(format!(
                        "--samples cannot read the value {value:?}"
                    ))
                })?;
                if samples < 4 {
                    return Err(DesignOptError::InvalidInput(
                        "--samples must be at least 4".into(),
                    ));
                }
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some((run, samples)))
}

/// Run the three candidate-region lessons, print their results, check them, and save their stage figures.
///
/// Reference results: planar trimming keeps a part of the acceptable annulus samples and holds no not acceptable
/// sample; the convex hull keeps every acceptable sample and also holds the not acceptable samples of the rejected
/// center. The planar update stays inside the fitted region. The counts depend on the draws; the self-checks of
/// `check_lessons` hold for every draw.
///
/// Limits: every count describes the drawn samples, not the whole region; a planar measure is a Monte Carlo estimate.
/// The convex-hull lessons need three noncollinear acceptable samples (for the update, also among the acceptable
/// second-batch samples when that batch is mixed, and in the merged evidence); otherwise the run stops with an error
/// after the run folder opens (an input error when the hull evidence holds no acceptable sample, else a `Numerical`
/// error for degenerate geometry), so a small `--samples` value can fail. Errors: an input error for an invalid option;
/// the errors of the lessons and figures; a `Numerical` error when a self-check fails.
fn main() -> Result<()> {
    let Some((mut run, number_samples)) = arguments()? else {
        return Ok(());
    };
    // Show library INFO records live, although no library call of this lesson writes one.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let mut growth = Vec::new();
    for method in CandidateMethod::ALL {
        let started = Instant::now();
        let lesson = fit_and_grow(method, number_samples, GROWTH_RATE, PASSES, SEED)?;
        print_growth(&out, &lesson, PASSES, started.elapsed().as_secs_f64())?;
        growth.push(lesson);
    }
    let mut update = Vec::new();
    for method in CandidateMethod::ALL {
        let started = Instant::now();
        let lesson = fit_and_update(method, number_samples, PASSES, SEED)?;
        print_update(&out, &lesson, started.elapsed().as_secs_f64())?;
        update.push(lesson);
    }
    let growth_update =
        trim_grow_trim(CORNER_SAMPLES, CORNER_GROWTH_RATE, ACCEPTANCE_RADIUS, SEED)?;
    print_growth_update(&out, &growth_update)?;
    check_lessons(&growth, &update, &growth_update)?;
    if out.folder().is_some() {
        out.write_svg("fit_and_grow.svg", &draw_growth(&growth)?)?;
        out.write_svg("fit_and_update.svg", &draw_update(&update)?)?;
        out.write_svg("trim_grow_trim.svg", &draw_growth_update(&growth_update)?)?;
    }
    out.finish()
}
