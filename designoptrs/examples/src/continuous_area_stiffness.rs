//! Parallel-bar stiffness from sampled cross-sectional areas, and a batch study that compares
//! box, planar, and corner solution spaces.
//!
//! # Model
//!
//! Two bars carry one axial load side by side. Each bar has a cross-sectional area `A(x)` that varies along its
//! length, given by area values at equally spaced locations. Piecewise cubic Hermite interpolation (PCHIP) joins the
//! values and preserves their shape. Under the axial force `F`, a section of length `dx` extends by
//! `F*dx/(E*A(x))`. The integral of `1/(E*A(x))` over the bar is its
//! compliance, the extension per unit force, and its reciprocal is the stiffness. Parallel bars share one extension,
//! so their stiffnesses add. The trapezoidal rule integrates the compliance with second-order grid error for smooth
//! distributions. Ordinary engineering magnitudes are supported. A numerical range failure is an error, never a
//! zero stiffness.
//!
//! # Study
//!
//! The study runs every combination of a division count (area values per bar), a sample count, and a seed. The
//! design holds the areas of both bars, and the areas of one bar form one component. The stiffness of the midpoint
//! design sets the performance requirement, a band around it. The model has no physical feasibility requirement, so
//! every good design is also valid. Each run searches a box and two component solution spaces: planar trimming and
//! corner removal. Every method starts a new generator from the run seed, so all methods of a run see the same
//! random numbers (common random numbers), and their differences come from the methods, not from the draws.
//!
//! Each returned region is checked with independent designs drawn uniformly inside it. The empirical purity is the
//! fraction of good draws, with a Wilson confidence interval. A finite sample estimates the purity; it does not
//! certify every design in the region. With fixed iteration counts, a termination reason describes only the last
//! consolidation batch: a batch of `n` designs at purity `p` is all good with probability `p^n`, so the reason can
//! change with the seed. The region is returned either way.
//!
//! A component solution space is the Cartesian product of its component regions, so [`case_figures`] can show the
//! region of one bar in its own area variables, without a cut through the other bar. A region figure shows the
//! classifier labels at the grid nodes; it does not certify the designs between nodes.
//!
//! The plot functions turn the runs into SVG figures, and [`results_settings`] and [`results_record`] build the
//! `settings` and `results` values of `Results.json`; none of them writes a file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::parallel::WorkerCount;
use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignOptError, InterpolationCurve, InterpolationMethod,
    MappedDesignEvaluator, MappingResponse, Result, format_general, sample_box,
};
use designopt_plotting::style::{BLUE, CYAN, NEUTRAL_COLOR, PHASE_COLOR, PURPLE};
use designopt_plotting::{
    AxesOptions, ComponentPlotOptions, CoordinateOrder, FigureOptions, NamedPlot, Series2d,
    SeriesStyle, SsoComparisonOptions, SsoComparisonRun, SsoMetricOptions, SvgPlot,
    component_regions_svg, diagnostic_svg, sso_comparison_views, sso_metric_views,
};
use designopt_regions::{
    CandidateRegion, CornerRegionOptions, CornerTrimmingOptions, GeometryWorkPolicy,
    PlanarRegionOptions, PlanarTrimmingOptions, Region, RegionError, RegionSamplingOptions,
    sample_region,
};
use designopt_sso::components::{
    ComponentIterationRecord, ComponentLayout, ComponentOptimizationResult, ComponentRegionKind,
    ComponentShapeType, ComponentSsoOptions, ComponentTrimmingOptions,
    initialize_component_regions, optimize_components_with,
};
use designopt_sso::purity::{
    PurityRegion, SolutionSpacePurityEstimate, estimate_solution_space_purity,
};
use designopt_sso::{
    BoxIterationRecord, BoxOptimizationResult, BoxSsoCallbacks, BoxSsoOptions, LeannessPolicy,
    RandomProvenance, TrimOptions, TrimmingOrderMode, TrimmingPasses, optimize_box_with,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, Slice};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

use crate::lesson_records::bounds_record;
use crate::progress_blocks::{ProgressEvent, for_each_with_progress};
use crate::run_results::{number, numbers, optional_count, optional_number};
use crate::sso_figures::{box_run_history, component_run_history, region_slice};

/// The validation generator of a run starts from `(seed + 104729) mod 2^32`, apart from the search draws.
const VALIDATION_SEED_OFFSET: u64 = 104_729;

/// Validated lengths, Young's moduli, and trapezoidal integration resolution of two parallel bars.
#[derive(Debug, Clone)]
pub struct ContinuousAreaConfig {
    lengths: [f64; 2],
    young_moduli: [f64; 2],
    integration_points: usize,
}

impl ContinuousAreaConfig {
    /// Validate positive finite lengths and Young's moduli, and at least two integration points per bar.
    ///
    /// Use consistent units: metres and pascals produce stiffness in newtons per metre.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when a length or modulus is not positive and finite, or when `integration_points` is below 2.
    pub fn new(
        lengths: [f64; 2],
        young_moduli: [f64; 2],
        integration_points: usize,
    ) -> Result<Self> {
        if lengths
            .iter()
            .chain(&young_moduli)
            .any(|value| !value.is_finite() || *value <= 0.0)
            || integration_points < 2
        {
            return Err(DesignOptError::InvalidInput(
                "continuous-area bars require positive finite lengths/moduli and at least two integration points".into(),
            ));
        }
        Ok(Self {
            lengths,
            young_moduli,
            integration_points,
        })
    }

    /// Return the number of equally spaced integration points, including both endpoints of each bar.
    pub fn integration_points(&self) -> usize {
        self.integration_points
    }
}

/// Return one total axial stiffness per design row, including an empty batch (the [module model](self#model)).
///
/// Each row holds positive finite areas: the first half samples bar one, the second half bar two, at equally spaced
/// locations along each bar. One value per bar defines a constant section; more values use PCHIP. Increase
/// [`ContinuousAreaConfig::integration_points`] to assess the convergence of the trapezoidal compliance.
///
/// # Errors
///
/// `InvalidInput` for an odd column count, fewer than two columns, or an area that is not positive and finite.
/// A numerical error for an unrepresentable compliance or stiffness.
pub fn two_bar_continuous_area_stiffness(
    designs: ArrayView2<'_, f64>,
    config: &ContinuousAreaConfig,
) -> Result<Array1<f64>> {
    if designs.ncols() < 2
        || !designs.ncols().is_multiple_of(2)
        || designs
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(DesignOptError::InvalidInput(
            "designs require an even positive number of positive finite area columns".into(),
        ));
    }
    let divisions = designs.ncols() / 2;
    // Area samples sit on the support grid. The trapezoidal rule integrates on the quadrature grid.
    let support: [Array1<f64>; 2] =
        std::array::from_fn(|bar| Array1::linspace(0.0, config.lengths[bar], divisions));
    let locations: [Array1<f64>; 2] = std::array::from_fn(|bar| {
        Array1::linspace(0.0, config.lengths[bar], config.integration_points)
    });
    let mut flexibility = Array1::<f64>::zeros(config.integration_points);
    let mut total = Array1::<f64>::zeros(designs.nrows());
    for (sample, design) in designs.rows().into_iter().enumerate() {
        for bar in 0..2 {
            let areas =
                design.slice_axis(Axis(0), Slice::from(bar * divisions..(bar + 1) * divisions));
            let curve = InterpolationCurve::new(
                support[bar].clone(),
                areas.to_owned(),
                InterpolationMethod::Pchip,
                false,
            )?;
            let fine_areas = curve.evaluate(locations[bar].view())?;
            // Axial flexibility per unit length, 1/(E*A), at each quadrature node.
            // It is computed once per node; each interior node serves two trapezoid segments.
            for (node, area) in fine_areas.iter().enumerate() {
                flexibility[node] = 1.0 / (config.young_moduli[bar] * area);
            }
            let mut compliance = 0.0;
            for segment in 0..config.integration_points - 1 {
                let first = flexibility[segment];
                let second = flexibility[segment + 1];
                compliance += (locations[bar][segment + 1] - locations[bar][segment])
                    * (first + second)
                    / 2.0;
            }
            if !compliance.is_finite() || compliance <= 0.0 {
                return Err(DesignOptError::Numerical(
                    "bar compliance is outside the positive finite double range".into(),
                ));
            }
            total[sample] += 1.0 / compliance;
        }
        if !total[sample].is_finite() {
            return Err(DesignOptError::Numerical(
                "total stiffness is outside the finite double range".into(),
            ));
        }
    }
    Ok(total)
}

/// Solution-space method of the study.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContinuousAreaMethod {
    /// One interval for each area variable.
    Box,
    /// One planar-trimming region for each bar.
    Planar,
    /// One corner-removal region for each bar.
    Corner,
}

impl ContinuousAreaMethod {
    /// Every method, in the default run order.
    pub const ALL: [Self; 3] = [Self::Box, Self::Planar, Self::Corner];

    /// Return the stable short name: `box`, `planar`, or `corner`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Planar => "planar",
            Self::Corner => "corner",
        }
    }

    /// Return the figure label of the method.
    pub fn label(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Planar => "Planar trimming",
            Self::Corner => "Corner removal",
        }
    }

    /// Return the red, green, and blue figure color: one item color per method, never the
    /// green or red of good and bad designs.
    fn color(self) -> [u8; 3] {
        match self {
            Self::Box => BLUE,
            Self::Planar => PURPLE,
            Self::Corner => CYAN,
        }
    }

    /// Return whether the method's figure lines are dashed. The box is the reference before
    /// trimming, so its line is dashed; the trimming methods have solid lines.
    fn dashed(self) -> bool {
        self == Self::Box
    }

    /// Return the case subfolder of the method's metric views: `ResultsBox`,
    /// `ResultsPlanarTrimming`, or `ResultsCornerRemoval`.
    fn results_folder(self) -> &'static str {
        match self {
            Self::Box => "ResultsBox",
            Self::Planar => "ResultsPlanarTrimming",
            Self::Corner => "ResultsCornerRemoval",
        }
    }

    /// Read a short name under the choice-name rule of `designopt_core::choice_names`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for any text that names no method.
    pub fn from_name(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|method| designopt_core::choice_names::choice_name_matches(name, method.name()))
            .ok_or_else(|| {
                DesignOptError::InvalidInput(format!(
                    "unknown method {name:?}; use box, planar, or corner"
                ))
            })
    }
}
designopt_core::assert_choice_names!(ContinuousAreaMethod, name);

/// Iteration records that the study reports through its progress callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IterationLogLevel {
    /// No iteration record.
    Off,
    /// One record per iteration: its purity and measure.
    Info,
    /// Two records per iteration: the label counts, then the purity and measure.
    All,
}

/// Study controls of the continuous-area example.
///
/// `Default::default()` is the full study: four division counts and five sample counts give 20 runs,
/// each with 50 exploration and 50 consolidation iterations per method. It is a long run.
/// [`ContinuousAreaStudyOptions::fast_first_run`] gives small budgets for a first look.
#[derive(Debug, Clone)]
pub struct ContinuousAreaStudyOptions {
    /// Nonempty seeds of the search generators, one run for each seed, each below `2^32`. Default `[4]`.
    pub seeds: Vec<u64>,
    /// Nonempty positive counts of area values per bar, one run for each value. Default 1 to 4.
    pub divisions: Vec<usize>,
    /// Positive finite lengths of bar 1 and bar 2, in metres. Default one metre each.
    pub bar_lengths: [f64; 2],
    /// Positive finite Young's moduli of bar 1 and bar 2, in pascals. Default 45 GPa each.
    pub young_moduli: [f64; 2],
    /// Positive finite increasing lower and upper bound of every area, in square metres. Default `[0.001, 1]`.
    pub area_bounds: [f64; 2],
    /// At least two quadrature points per bar. Default 1000.
    pub integration_points: usize,
    /// Nonnegative finite lower stiffness limit as a fraction of the initial stiffness. Default 0.9.
    pub stiffness_lower_factor: f64,
    /// Positive finite upper stiffness limit as a fraction of the initial stiffness. Default 1.1.
    pub stiffness_upper_factor: f64,
    /// Nonempty selection of unique methods, run in the given order. Default box, planar, corner.
    pub methods: Vec<ContinuousAreaMethod>,
    /// Nonempty positive samples per iteration, one run for each value. Default 100 to 500 in steps of 100.
    pub sample_counts: Vec<usize>,
    /// Fixed iterations of each phase, exploration and consolidation. Default 50. More iterations cost more time and
    /// can give other regions: in one measurement with 4 divisions and 500 samples, 200 iterations took about 3 times
    /// as long and returned smaller regions with higher validation purity (corner removal: 0.995 against 0.990).
    pub iterations_per_phase: usize,
    /// Nonnegative finite initial growth rate. Default 0.02.
    pub growth_rate: f64,
    /// Fewest padding rows of each component iteration. Default 1000.
    pub minimum_padding: usize,
    /// Most padding rows of each component iteration, at least `minimum_padding`. Default 10000.
    pub maximum_padding: usize,
    /// Independent validation draws per returned region. Zero skips validation. Default 1000.
    pub validation_samples: usize,
    /// Trusses drawn for the area figure of each division count. Zero skips it. Default 1000.
    pub random_truss_count: usize,
    /// Iteration records sent to the progress callback. Default `All`.
    pub iteration_log: IterationLogLevel,
    /// Retain search histories and numerical evidence. The metric and comparison views of
    /// [`case_figures`] need them; without them a run gives only its region figures. Default true.
    pub keep_diagnostics: bool,
    /// Threads of the study. Default one worker: the serial loop, which reports each progress event as it occurs.
    ///
    /// One work item is one method of one run: its search and its validation. With more workers, the items run on
    /// scoped threads. Every item builds its own problem, evaluator, and generators from its run, so the results
    /// (regions, measures, statuses, counts, histories, and validations) do not depend on the worker count. The
    /// progress events keep their order and text, but the events of an item arrive only when that item and every
    /// earlier item have ended. Measured seconds then include the wait for a processor, so compare them only within
    /// one worker count.
    pub workers: WorkerCount,
}

impl Default for ContinuousAreaStudyOptions {
    /// Return the full study configuration ([`ContinuousAreaStudyOptions`] states its cost).
    fn default() -> Self {
        Self {
            seeds: vec![4],
            divisions: vec![1, 2, 3, 4],
            bar_lengths: [1.0, 1.0],
            young_moduli: [45e9, 45e9],
            area_bounds: [0.001, 1.0],
            integration_points: 1000,
            stiffness_lower_factor: 0.9,
            stiffness_upper_factor: 1.1,
            methods: ContinuousAreaMethod::ALL.to_vec(),
            sample_counts: vec![100, 200, 300, 400, 500],
            iterations_per_phase: 50,
            growth_rate: 0.02,
            minimum_padding: 1000,
            maximum_padding: 10_000,
            validation_samples: 1000,
            random_truss_count: 1000,
            iteration_log: IterationLogLevel::All,
            keep_diagnostics: true,
            workers: WorkerCount::ONE,
        }
    }
}

impl ContinuousAreaStudyOptions {
    /// Return the small budgets of a fast first run: one and two area values per bar, 100 samples per
    /// iteration, 10 iterations per phase, 100 to 1000 padding rows, 200 validation draws, and 100 drawn
    /// trusses. The other settings keep their defaults. Smaller budgets can give smaller, less pure regions.
    pub fn fast_first_run() -> Self {
        Self {
            divisions: vec![1, 2],
            sample_counts: vec![100],
            iterations_per_phase: 10,
            minimum_padding: 100,
            maximum_padding: 1000,
            validation_samples: 200,
            random_truss_count: 100,
            ..Self::default()
        }
    }

    /// Check every setting against its documented domain.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for the first violation.
    pub fn validate(&self) -> Result<()> {
        let invalid = |message: &str| Err(DesignOptError::InvalidInput(message.into()));
        if self.seeds.is_empty() || self.seeds.iter().any(|seed| *seed >= 1 << 32) {
            return invalid("seeds must hold values below 2^32");
        }
        if self.divisions.is_empty()
            || self
                .divisions
                .iter()
                .any(|value| *value == 0 || value.checked_mul(2).is_none())
        {
            return invalid("divisions must hold positive representable counts");
        }
        if self.sample_counts.is_empty() || self.sample_counts.contains(&0) {
            return invalid("sample counts must be positive");
        }
        if self
            .bar_lengths
            .iter()
            .chain(&self.young_moduli)
            .chain(&self.area_bounds)
            .any(|value| !value.is_finite() || *value <= 0.0)
            || self.area_bounds[0] >= self.area_bounds[1]
        {
            return invalid(
                "bar lengths, moduli, and area bounds must be positive and finite, with increasing area bounds",
            );
        }
        if self.integration_points < 2 {
            return invalid("integration points must be at least two");
        }
        if !self.stiffness_lower_factor.is_finite()
            || self.stiffness_lower_factor < 0.0
            || !self.stiffness_upper_factor.is_finite()
            || self.stiffness_upper_factor <= 0.0
            || !self.growth_rate.is_finite()
            || self.growth_rate < 0.0
        {
            return invalid(
                "stiffness factors and growth rate must be finite; the upper factor positive, the others nonnegative",
            );
        }
        let unique = self
            .methods
            .iter()
            .enumerate()
            .all(|(index, method)| !self.methods[..index].contains(method));
        if self.methods.is_empty() || !unique {
            return invalid("methods must be a nonempty selection of unique methods");
        }
        if self.minimum_padding > self.maximum_padding {
            return invalid("minimum padding must not exceed maximum padding");
        }
        Ok(())
    }
}

/// Search algorithm and its complete returned result.
///
/// Each variant owns the full library result, so the study keeps every number of the search for inspection.
#[derive(Debug, Clone)]
#[allow(
    clippy::large_enum_variant,
    reason = "Cold study records retain direct educational evidence and preserve the public enum."
)]
pub enum ContinuousAreaSearchResult {
    /// Box solution-space search.
    Box(BoxOptimizationResult),
    /// Product of component regions from planar trimming or corner removal.
    Components(ComponentOptimizationResult),
}

impl ContinuousAreaSearchResult {
    /// Return the termination reason in the kebab-case form of the result records, such as `iteration-limit`.
    pub fn status(&self) -> String {
        kebab_case(&match self {
            Self::Box(result) => format!("{:?}", result.termination_reason),
            Self::Components(result) => format!("{:?}", result.termination_reason),
        })
    }
}

/// One returned region, its normalized measure, and independent quality evidence.
#[derive(Debug, Clone)]
pub struct ContinuousAreaSearch {
    /// Method of the search.
    pub method: ContinuousAreaMethod,
    /// Full native result, including termination, actual work, and selected history.
    pub result: ContinuousAreaSearchResult,
    /// Region measure divided by design-space volume, in `[0,1]`. None retains an unavailable measure.
    pub normalized_measure: Option<f64>,
    /// Independent purity estimate. None means validation was disabled.
    pub validation: Option<SolutionSpacePurityEstimate>,
    /// Wall-clock seconds of the search and its validation. Compare it only within one study.
    pub elapsed_seconds: f64,
}

/// One run: one division count, one sample count, and one seed.
#[derive(Debug, Clone)]
pub struct ContinuousAreaRun {
    /// Positive area values per bar. The design has twice this many variables.
    pub divisions: usize,
    /// Positive samples per iteration in both phases.
    pub samples: usize,
    /// Seed of the search generator of every method.
    pub seed: u64,
    /// One search for each selected method, in the selected order.
    pub methods: Vec<ContinuousAreaSearch>,
}

impl ContinuousAreaRun {
    /// Return the component layout of the run: the first `divisions` columns for bar 1, then bar 2.
    pub fn layout(&self) -> Result<ComponentLayout> {
        component_layout(self.divisions)
    }
}

/// The complete study.
#[derive(Debug, Clone)]
pub struct ContinuousAreaStudy {
    /// One run for each division count, sample count, and seed, ordered by division count, then sample count, then
    /// seed.
    pub runs: Vec<ContinuousAreaRun>,
    /// Wall-clock seconds of all runs.
    pub elapsed_seconds: f64,
}

/// One progress event of the study.
#[derive(Debug, Clone, Copy)]
pub enum ContinuousAreaProgress<'a> {
    /// One iteration record of a search, already formatted as a line.
    Iteration(&'a str),
    /// A completed run with its one-based position, the run count, and its wall-clock seconds.
    Run {
        /// One-based position of the run.
        index: usize,
        /// Number of runs of the study.
        count: usize,
        /// The completed run.
        run: &'a ContinuousAreaRun,
        /// Wall-clock seconds of the run: the sum of the seconds of its methods.
        seconds: f64,
    },
}

/// Run the study without progress output, as [`run_continuous_area_study_with_progress`] does.
pub fn run_continuous_area_study(
    options: &ContinuousAreaStudyOptions,
) -> Result<ContinuousAreaStudy> {
    run_continuous_area_study_with_progress(options, &mut |_| Ok(()))
}

/// Compare box, planar-trimming, and corner-removal solution spaces over a batch of runs.
///
/// For each division count, sample count, and seed, run every selected method and check each returned region with
/// `validation_samples` designs drawn inside it (the [study principle](self#study)). Send each iteration record (see
/// `iteration_log`) and each completed run to `progress`. The design has `2 * divisions` area variables in
/// `area_bounds`. The initial design is the midpoint, and its stiffness `k0` sets the limits: a design is good when
/// `stiffness_lower_factor * k0 <= k <= stiffness_upper_factor * k0`.
///
/// Selected policies, not calibrated optima: all methods use uniform sampling, fixed iteration counts,
/// adaptive growth with a target accepted fraction of 0.8, one trimming pass (`TrimmingPasses::Single`)
/// in ascending score order (`TrimmingOrderMode::ScoreAscending`), and no leanness. Component methods draw
/// each component inside its region, use the advanced shape construction in both phases, trim in
/// normalized variables with slack 0.5, and estimate measures with twice their definition rows
/// (`measure_estimation_factor = 2`). Corner removal runs its exact redundancy proof at every 20th
/// cut-adding update. The single pass and the cadence 20 do less work than the library defaults and
/// can return other regions; the factor 2 gives noisier measure estimates than the default 10.
///
/// Each method starts a new ChaCha8 generator from the run seed. Validation draws come from a generator seeded with
/// `(seed + 104729) mod 2^32`, a component product one component at a time by rejection sampling. The empirical
/// purity has a 95 percent Wilson interval. The consolidation
/// purity target is 1, so `ConsolidationComplete` means that the last batch held no bad design and `IterationLimit`
/// that it held one. A batch of 100 designs at purity 0.99 is all good with probability about 0.37.
///
/// One work item is one method of one run, in run order and then method order. [`ContinuousAreaStudyOptions::workers`]
/// describes the threads and the progress events.
///
/// # Errors
///
/// The errors of [`ContinuousAreaStudyOptions::validate`], of the searches and the validations, and the first
/// error of `progress`, which stops the study.
pub fn run_continuous_area_study_with_progress(
    options: &ContinuousAreaStudyOptions,
    progress: &mut dyn FnMut(ContinuousAreaProgress<'_>) -> Result<()>,
) -> Result<ContinuousAreaStudy> {
    options.validate()?;
    let started = Instant::now();
    let mut cases = Vec::new();
    for &divisions in &options.divisions {
        for &samples in &options.sample_counts {
            for &seed in &options.seeds {
                cases.push((divisions, samples, seed));
            }
        }
    }
    // The work items in run order, then method order: (run index, method).
    let items: Vec<(usize, ContinuousAreaMethod)> = (0..cases.len())
        .flat_map(|case| options.methods.iter().map(move |&method| (case, method)))
        .collect();
    let mut runs: Vec<ContinuousAreaRun> = Vec::with_capacity(cases.len());
    // Each item builds its own problem, evaluator, and generators from its run, so the items are independent.
    for_each_with_progress(
        options.workers,
        items.len(),
        |item, lines| {
            let (case, method) = items[item];
            let (divisions, samples, seed) = cases[case];
            run_method(options, divisions, samples, seed, method, lines)
        },
        &mut |event| match event {
            ProgressEvent::Line(line) => progress(ContinuousAreaProgress::Iteration(line)),
            ProgressEvent::Finished(item, search) => {
                let case = items[item].0;
                if runs.len() == case {
                    let (divisions, samples, seed) = cases[case];
                    runs.push(ContinuousAreaRun {
                        divisions,
                        samples,
                        seed,
                        methods: Vec::with_capacity(options.methods.len()),
                    });
                }
                let run = &mut runs[case];
                run.methods.push(search);
                if run.methods.len() < options.methods.len() {
                    return Ok(());
                }
                // The last method of the run has ended: report the complete run.
                progress(ContinuousAreaProgress::Run {
                    index: case + 1,
                    count: cases.len(),
                    run,
                    seconds: run
                        .methods
                        .iter()
                        .map(|search| search.elapsed_seconds)
                        .sum(),
                })
            }
        },
    )?;
    Ok(ContinuousAreaStudy {
        runs,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Run one method for one division count, sample count, and seed, and validate its region.
///
/// The method builds its own problem, evaluator, and generators, so it reads nothing of another
/// method or run. It sends its iteration lines to `progress`. An error from `progress` stops the
/// search after that iteration and is returned. The result keeps the complete library result of
/// the search, which can move to the calling thread.
fn run_method(
    options: &ContinuousAreaStudyOptions,
    divisions: usize,
    samples: usize,
    seed: u64,
    method: ContinuousAreaMethod,
    progress: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<ContinuousAreaSearch> {
    // Define the design space and the requirement.
    let dimension = 2 * divisions;
    let config = ContinuousAreaConfig::new(
        options.bar_lengths,
        options.young_moduli,
        options.integration_points,
    )?;
    let domain = DesignBox::new(
        Array1::from_elem(dimension, options.area_bounds[0]),
        Array1::from_elem(dimension, options.area_bounds[1]),
    )?;
    let center = (domain.lower() + domain.upper()) * 0.5;
    let initial = DesignBox::new(center.clone(), center.clone())?;
    let stiffness =
        two_bar_continuous_area_stiffness(center.insert_axis(Axis(0)).view(), &config)?[0];
    let volume = domain.volume();
    if !volume.is_finite() || volume <= 0.0 {
        return Err(DesignOptError::Numerical(
            "study domain volume is outside the positive finite range".into(),
        ));
    }
    let mapping = |designs: ArrayView2<'_, f64>| {
        MappingResponse::new(
            two_bar_continuous_area_stiffness(designs, &config)?.insert_axis(Axis(1)),
            Array2::zeros((designs.nrows(), 0)),
        )
    };
    let mut evaluator = MappedDesignEvaluator::new(
        mapping,
        DeficitConversionPolicy {
            lower_limit: Some(Array1::from_elem(
                1,
                options.stiffness_lower_factor * stiffness,
            )),
            upper_limit: Some(Array1::from_elem(
                1,
                options.stiffness_upper_factor * stiffness,
            )),
            ..Default::default()
        },
        DeficitConversionPolicy::default(),
    )?;
    let layout = component_layout(divisions)?;

    // Both phases run a fixed number of iterations, so every method uses the same budget.
    // Adaptive growth aims at 80 percent accepted exploration samples. One trimming pass trims the
    // rejected samples in the order of the lowest score first. Leanness is off: the comparison shows
    // growth and trimming only.
    let box_options = BoxSsoOptions {
        number_samples: samples,
        maximum_exploration_iterations: Some(options.iterations_per_phase),
        maximum_consolidation_iterations: Some(options.iterations_per_phase),
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        growth_rate: options.growth_rate,
        adaptive_growth: true,
        target_accepted_fraction: 0.8,
        apply_leanness: LeannessPolicy::Never,
        trimming_order: TrimmingOrderMode::ScoreAscending,
        trimming: TrimOptions {
            passes: TrimmingPasses::Single,
            ..Default::default()
        },
        retain_history: options.keep_diagnostics,
        ..Default::default()
    };
    // Each component is drawn inside its own region. Padding supplies extra component rows for the
    // shape construction and trimming. The advanced shape construction is used in both phases. Both
    // region types trim in normalized variables and keep half of the gap to the kept designs.
    let component_options = ComponentSsoOptions {
        number_samples: samples,
        maximum_exploration_iterations: Some(options.iterations_per_phase),
        maximum_consolidation_iterations: Some(options.iterations_per_phase),
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        growth_rate: options.growth_rate,
        adaptive_growth: true,
        target_accepted_fraction: 0.8,
        apply_leanness: LeannessPolicy::Never,
        minimum_padding: options.minimum_padding,
        maximum_padding: Some(options.maximum_padding),
        shape_exploration: Some(ComponentShapeType::Advanced),
        shape_consolidation: Some(ComponentShapeType::Advanced),
        trimming: ComponentTrimmingOptions {
            passes: TrimmingPasses::Single,
            order: TrimmingOrderMode::ScoreAscending,
            planar: PlanarTrimmingOptions {
                normalize_variables: true,
                trimming_slack: 0.5,
                ..Default::default()
            },
            corner: CornerTrimmingOptions {
                normalize_variables: true,
                trimming_slack: 0.5,
                ..Default::default()
            },
            ..Default::default()
        },
        retain_iterations: options.keep_diagnostics,
        ..Default::default()
    };

    // Run the method from the common random state of the run and check its region.
    let validation_seed = (seed + VALIDATION_SEED_OFFSET) % (1_u64 << 32);
    let method_started = Instant::now();
    // Common random numbers: every method of a run starts a new generator from the same seed.
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let provenance = RandomProvenance {
        algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        seed,
    };
    let mut failure = None;
    let (result, normalized_measure) = if method == ContinuousAreaMethod::Box {
        let mut observe = |record: &BoxIterationRecord| {
            report_iteration(
                "box",
                options.iteration_log,
                &IterationLine::from_box(record),
                progress,
                &mut failure,
            )
        };
        let mut result = optimize_box_with(
            &mut evaluator,
            &initial,
            &domain,
            &box_options,
            &mut rng,
            &mut BoxSsoCallbacks {
                progress: Some(&mut observe),
                ..Default::default()
            },
        )?;
        result.random_provenance = Some(provenance);
        let measure = Some(result.final_measure / volume);
        (ContinuousAreaSearchResult::Box(result), measure)
    } else {
        let kind = if method == ContinuousAreaMethod::Planar {
            ComponentRegionKind::Planar
        } else {
            ComponentRegionKind::CornerRemoval
        };
        let initial_regions = study_regions(initialize_component_regions(
            &initial,
            &domain,
            &layout,
            &[kind, kind],
            &GeometryWorkPolicy::default(),
        )?)?;
        let mut observe = |record: &ComponentIterationRecord| {
            report_iteration(
                "component",
                options.iteration_log,
                &IterationLine::from_component(record),
                progress,
                &mut failure,
            )
        };
        let mut result = optimize_components_with(
            &mut evaluator,
            &initial_regions,
            &domain,
            &layout,
            &component_options,
            &mut rng,
            Some(&mut observe),
        )?;
        result.random_provenance = Some(provenance);
        let measure = result.final_measure.map(|value| value / volume);
        (ContinuousAreaSearchResult::Components(result), measure)
    };
    if let Some(error) = failure {
        return Err(error);
    }
    let purity_region = match &result {
        ContinuousAreaSearchResult::Box(result) => PurityRegion::Box(&result.candidate_box),
        ContinuousAreaSearchResult::Components(result) => PurityRegion::Components {
            regions: &result.candidate_regions,
            layout: &layout,
        },
    };
    let validation = estimate_solution_space_purity(
        &mut evaluator,
        purity_region,
        options.validation_samples,
        &mut ChaCha8Rng::seed_from_u64(validation_seed),
    )?;
    Ok(ContinuousAreaSearch {
        method,
        result,
        normalized_measure,
        validation,
        elapsed_seconds: method_started.elapsed().as_secs_f64(),
    })
}

/// Apply the study region options: measures from twice the definition rows, and for corner removal an
/// exact redundancy proof at every 20th cut-adding update. Other region types pass unchanged.
fn study_regions(regions: Vec<Region>) -> Result<Vec<Region>> {
    let region_error = |error: RegionError| DesignOptError::InvalidInput(error.to_string());
    regions
        .into_iter()
        .map(|region| match region {
            Region::Planar(planar) => planar
                .with_options(PlanarRegionOptions {
                    measure_estimation_factor: 2,
                    ..Default::default()
                })
                .map(Region::Planar)
                .map_err(region_error),
            Region::CornerRemoval(corner) => corner
                .with_options(CornerRegionOptions {
                    measure_estimation_factor: 2,
                    check_redundancy_cadence: 20,
                    ..Default::default()
                })
                .map(Region::CornerRemoval)
                .map_err(region_error),
            other => Ok(other),
        })
        .collect()
}

/// Values of one iteration record that the progress lines print.
pub(crate) struct IterationLine {
    phase: String,
    iteration: usize,
    samples: usize,
    good: usize,
    physically_feasible: usize,
    acceptable: usize,
    useful: usize,
    joint: usize,
    purity: f64,
    measure: Option<f64>,
}

impl IterationLine {
    /// Read a box iteration record. The measure is the box measure after trimming.
    pub(crate) fn from_box(record: &BoxIterationRecord) -> Self {
        Self {
            phase: kebab_case(&format!("{:?}", record.phase)),
            iteration: record.iteration,
            samples: record.number_samples,
            good: record.number_good,
            physically_feasible: record.number_physically_feasible,
            acceptable: record.number_acceptable,
            useful: record.number_useful,
            joint: record.number_joint,
            purity: record.purity,
            measure: Some(record.measure_after),
        }
    }

    /// Read a component iteration record. The measure is the product of the component measures after trimming.
    pub(crate) fn from_component(record: &ComponentIterationRecord) -> Self {
        Self {
            phase: kebab_case(&format!("{:?}", record.phase)),
            iteration: record.iteration,
            samples: record.number_samples,
            good: record.number_good,
            physically_feasible: record.number_physically_feasible,
            acceptable: record.number_acceptable,
            useful: record.number_useful,
            joint: record.number_joint,
            purity: record.purity,
            measure: record
                .measures_after
                .iter()
                .map(|estimate| estimate.value)
                .product(),
        }
    }
}

/// Send the iteration lines of one record to the progress callback, as `iteration_log` selects.
/// Keep the first callback error in `failure` and return true, which stops the search after this iteration.
pub(crate) fn report_iteration(
    kind: &str,
    level: IterationLogLevel,
    line: &IterationLine,
    progress: &mut dyn FnMut(&str) -> Result<()>,
    failure: &mut Option<DesignOptError>,
) -> bool {
    let mut lines = Vec::new();
    if level == IterationLogLevel::All {
        lines.push(format!(
            "{kind} SSO {} iteration {} counts: samples={} good={} physically_feasible={} acceptable={} useful={} joint={}",
            line.phase,
            line.iteration,
            line.samples,
            line.good,
            line.physically_feasible,
            line.acceptable,
            line.useful,
            line.joint
        ));
    }
    if level != IterationLogLevel::Off {
        let measure = line
            .measure
            .map_or("unavailable".to_string(), |value| format_general(value, 6));
        lines.push(format!(
            "{kind} SSO {} iteration {}: purity={} measure={measure}",
            line.phase,
            line.iteration,
            format_general(line.purity, 6)
        ));
    }
    for text in lines {
        if let Err(error) = progress(&text) {
            *failure = Some(error);
            return true;
        }
    }
    false
}

/// Return the two-bar component layout: the first `divisions` columns, then the next `divisions` columns.
fn component_layout(divisions: usize) -> Result<ComponentLayout> {
    ComponentLayout::new(
        vec![
            (0..divisions).collect(),
            (divisions..2 * divisions).collect(),
        ],
        2 * divisions,
    )
}

/// Return the summary lines of one run: one line for each method with its normalized measure, its
/// termination reason, and, with validation, the good draws, the purity, and its 95 percent Wilson interval.
/// An unavailable measure prints as `unavailable`. A region that could not be sampled prints as unavailable.
pub fn run_summary_lines(run: &ContinuousAreaRun) -> Vec<String> {
    run.methods
        .iter()
        .map(|search| {
            let measure = search
                .normalized_measure
                .map_or("unavailable".to_string(), |value| format_general(value, 4));
            let mut line = format!(
                "  {:<6} normalized measure {measure}, status {}",
                search.method.name(),
                search.result.status()
            );
            if let Some(validation) = &search.validation {
                match (validation.empirical_purity, validation.purity_interval) {
                    (Some(purity), Some((lower, upper))) => line.push_str(&format!(
                        ", validation {} of {} draws good, purity {purity:.4}, 95% interval [{lower:.4}, {upper:.4}]",
                        validation.accepted_count, validation.draw_count
                    )),
                    _ => line.push_str(", validation unavailable (the region could not be sampled)"),
                }
            }
            line.push('.');
            line
        })
        .collect()
}

/// Return the comma-separated summary table: one row for each method of each run.
/// Columns: divisions, samples, seed, method, normalized measure, status, validation draws, good draws,
/// purity, Wilson bounds, and the method's seconds. An unavailable value is an empty field.
pub fn summary_table(runs: &[ContinuousAreaRun]) -> String {
    let mut table = String::from(
        "divisions,samples,seed,method,normalized_measure,status,validation_draws,validation_good,purity,purity_lower,purity_upper,elapsed_seconds\n",
    );
    let optional = |value: Option<f64>| value.map_or(String::new(), |value| format!("{value:e}"));
    for run in runs {
        for search in &run.methods {
            let validation = search.validation.as_ref();
            let interval = validation.and_then(|item| item.purity_interval);
            table.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{},{:.3}\n",
                run.divisions,
                run.samples,
                run.seed,
                search.method.name(),
                optional(search.normalized_measure),
                search.result.status(),
                validation.map_or(String::new(), |item| item.draw_count.to_string()),
                validation.map_or(String::new(), |item| item.accepted_count.to_string()),
                optional(validation.and_then(|item| item.empirical_purity)),
                optional(interval.map(|bounds| bounds.0)),
                optional(interval.map(|bounds| bounds.1)),
                search.elapsed_seconds
            ));
        }
    }
    table
}

/// Return the `settings` object of the run results file ([`crate::run_results`]).
///
/// `case_figures` is the resolved case-figure choice of the binary: the flag, and false without a run folder.
/// The result is an object with 18 keys: `seeds`, `divisions`, and `sample_counts` (lists of integers in the given
/// order), `bar_lengths` (m), `youngs_moduli` (Pa), and `area_bounds` (m^2) (lists of two floats),
/// `interpolation_points`, `stiffness_lower_factor` and `stiffness_upper_factor` (floats), `methods` (names in run
/// order), `iterations`, `growth_rate` (float), `minimum_padding`, `maximum_padding`, `validation_samples`,
/// `random_truss_count` (integers), `case_figures` (Boolean), and `workers` (integer, the thread count; the results
/// do not depend on it). A real quantity is a float also when it is whole, and a count is an integer, so the file
/// keeps the two kinds apart.
///
/// Three keys differ from the field names: `young_moduli` is written as `youngs_moduli`, `integration_points` as
/// `interpolation_points`, and `iterations_per_phase` as `iterations`. `iteration_log`, `keep_diagnostics`, and the
/// derived validation seed of each run are not written. The function writes no file and cannot fail.
pub fn results_settings(options: &ContinuousAreaStudyOptions, case_figures: bool) -> Value {
    let methods: Vec<&str> = options.methods.iter().map(|method| method.name()).collect();
    json!({
        "seeds": options.seeds,
        "divisions": options.divisions,
        "bar_lengths": numbers(options.bar_lengths),
        "youngs_moduli": numbers(options.young_moduli),
        "area_bounds": numbers(options.area_bounds),
        "interpolation_points": options.integration_points,
        "stiffness_lower_factor": number(options.stiffness_lower_factor),
        "stiffness_upper_factor": number(options.stiffness_upper_factor),
        "methods": methods,
        "sample_counts": options.sample_counts,
        "iterations": options.iterations_per_phase,
        "growth_rate": number(options.growth_rate),
        "minimum_padding": options.minimum_padding,
        "maximum_padding": options.maximum_padding,
        "validation_samples": options.validation_samples,
        "random_truss_count": options.random_truss_count,
        "case_figures": case_figures,
        "workers": options.workers.get(),
    })
}

/// Return the `results` object of the run results file: one object per run, with one object per method.
///
/// The result is `{"runs": [...]}` with one object per run in record order (division count,
/// then sample count, then seed). A run object holds `divisions`, `samples`, and `seed` (integers) and `methods`,
/// one object per search in the method order of the run. A method object holds the values of its
/// [`summary_table`] row under the column names, without `divisions`, `samples`, and `seed`: `method`,
/// `normalized_measure`, `status`, `validation_draws` and `validation_good` (integers), `purity`, `purity_lower`,
/// `purity_upper`, and `elapsed_seconds` (full precision). It adds `iterations` (completed iterations, counted
/// also without retained records) and, for the method `box`, `box` (the bounds of the returned box, m^2).
///
/// Value rules: a value that the record holds as unavailable stays unavailable (`{"state": "unavailable"}`):
/// every validation value without validation draws, and the purity values of a component region that could not be
/// sampled, whose draw counts are 0, as `Summary.csv` writes `0,0,,,`. A nonfinite normalized measure is
/// unavailable too. The file holds numbers, text, and Booleans only; the returned study keeps the regions, the
/// search results, and the validation designs. The function writes no file and cannot fail.
pub fn results_record(study: &ContinuousAreaStudy) -> Value {
    let runs: Vec<Value> = study
        .runs
        .iter()
        .map(|run| {
            let methods: Vec<Value> = run
                .methods
                .iter()
                .map(|search| {
                    let validation = search.validation.as_ref();
                    let interval = validation.and_then(|item| item.purity_interval);
                    let iterations = match &search.result {
                        ContinuousAreaSearchResult::Box(result) => result.n_iterations,
                        ContinuousAreaSearchResult::Components(result) => result.n_iterations,
                    };
                    let mut method = json!({
                        "method": search.method.name(),
                        "normalized_measure": optional_number(
                            search.normalized_measure.filter(|value| value.is_finite())
                        ),
                        "status": search.result.status(),
                        "validation_draws": optional_count(validation.map(|item| item.draw_count)),
                        "validation_good": optional_count(validation.map(|item| item.accepted_count)),
                        "purity": optional_number(validation.and_then(|item| item.empirical_purity)),
                        "purity_lower": optional_number(interval.map(|bounds| bounds.0)),
                        "purity_upper": optional_number(interval.map(|bounds| bounds.1)),
                        "elapsed_seconds": number(search.elapsed_seconds),
                        "iterations": iterations,
                    });
                    if let ContinuousAreaSearchResult::Box(result) = &search.result {
                        method["box"] = bounds_record(&result.candidate_box);
                    }
                    method
                })
                .collect();
            json!({
                "divisions": run.divisions,
                "samples": run.samples,
                "seed": run.seed,
                "methods": methods,
            })
        })
        .collect();
    json!({ "runs": runs })
}

/// Draw `count` designs uniformly inside the returned region of one search, with a caller-owned generator.
///
/// A box is sampled directly. A component product is sampled one component at a time inside each region by
/// rejection sampling, with at most 1000 proposal batches per component. The result holds one design per row, or
/// `None` when a component region cannot be filled within that limit.
///
/// # Errors
///
/// The errors of box sampling, and `Evaluation` for a region sampling failure other than the batch limit.
pub fn draw_region_designs(
    search: &ContinuousAreaSearch,
    count: usize,
    rng: &mut ChaCha8Rng,
) -> Result<Option<Array2<f64>>> {
    match &search.result {
        ContinuousAreaSearchResult::Box(result) => {
            Ok(Some(sample_box(&result.candidate_box, count, rng)?))
        }
        ContinuousAreaSearchResult::Components(result) => {
            let layout = &result.component_layout;
            let mut designs = Array2::zeros((count, layout.dimension()));
            for (region, indices) in result.candidate_regions.iter().zip(layout.indices()) {
                match sample_region(region, count, rng, &RegionSamplingOptions::default()) {
                    Ok(draws) => {
                        for (local, &global) in indices.iter().enumerate() {
                            designs
                                .column_mut(global)
                                .assign(&draws.samples.column(local));
                        }
                    }
                    Err(RegionError::SamplingLimit { .. }) => return Ok(None),
                    Err(error) => {
                        return Err(DesignOptError::Evaluation(format!(
                            "region sampling failed: {error}"
                        )));
                    }
                }
            }
            Ok(Some(designs))
        }
    }
}

/// Summary figures of a study.
#[derive(Debug, Clone)]
pub struct MeasureFigures {
    /// One measure figure for each division count, with that count.
    pub measures: Vec<(usize, SvgPlot)>,
    /// The tendency figure; None for fewer than two division counts.
    pub tendency: Option<SvgPlot>,
}

/// Return one measure figure for each division count, in the order of first appearance, and the tendency
/// figure for two or more division counts.
///
/// A measure figure has one line for each method and seed: the base-10 logarithm of the normalized measure
/// of each run against its sample count. The tendency figure has one line for each component method: for
/// each division count, the base-10 logarithm of its largest normalized measure divided by the largest
/// normalized measure of the box. The SVG axes are linear, so the logarithm is plotted directly; the
/// methods can differ by orders of magnitude. The two maxima can come from different runs. A ratio is
/// unavailable, and not drawn, when the box did not run or its largest measure is not positive.
/// Unavailable measures and measures of zero are skipped; the count note of the figure counts them.
pub fn normalized_measure_plots(runs: &[ContinuousAreaRun]) -> Result<MeasureFigures> {
    let mut division_counts: Vec<usize> = Vec::new();
    let mut seeds: Vec<u64> = Vec::new();
    for run in runs {
        if !division_counts.contains(&run.divisions) {
            division_counts.push(run.divisions);
        }
        if !seeds.contains(&run.seed) {
            seeds.push(run.seed);
        }
    }
    let methods = ContinuousAreaMethod::ALL;
    // largest[division][method] stays None until the method has a positive measure.
    let mut largest = vec![[None::<f64>; 3]; division_counts.len()];
    let mut measure_plots = Vec::new();
    for (division_index, &divisions) in division_counts.iter().enumerate() {
        let mut series = Vec::new();
        for (method_index, &method) in methods.iter().enumerate() {
            for &seed in &seeds {
                let mut points: Vec<[f64; 2]> = runs
                    .iter()
                    .filter(|run| run.divisions == divisions && run.seed == seed)
                    .flat_map(|run| {
                        run.methods
                            .iter()
                            .filter(move |search| search.method == method)
                            .map(move |search| {
                                [
                                    run.samples as f64,
                                    search.normalized_measure.unwrap_or(f64::NAN),
                                ]
                            })
                    })
                    .collect();
                if points.is_empty() {
                    continue;
                }
                points.sort_by(|left, right| left[0].total_cmp(&right[0]));
                for point in &points {
                    if point[1] > 0.0 {
                        let entry = &mut largest[division_index][method_index];
                        *entry = Some(entry.map_or(point[1], |value: f64| value.max(point[1])));
                    }
                }
                let label = if seeds.len() > 1 {
                    format!("{}, seed {seed}", method.label())
                } else {
                    method.label().to_string()
                };
                series.push(Series2d {
                    label,
                    points: points
                        .iter()
                        .map(|point| [point[0], log10_or_nan(point[1])])
                        .collect(),
                    color: method.color(),
                    style: SeriesStyle::LineAndMarkers(CoordinateOrder::Nondecreasing),
                    dashed: method.dashed(),
                });
            }
        }
        measure_plots.push((
            divisions,
            diagnostic_svg(
                &series,
                &[],
                &[],
                &FigureOptions {
                    title: format!("Two-bar continuous truss, {divisions} divisions"),
                    ..FigureOptions::default()
                },
                &AxesOptions {
                    x_label: "Number of evaluated samples per iteration".into(),
                    y_label: "log10 of normalized measure V/V_ds".into(),
                    ..AxesOptions::default()
                },
            )?,
        ));
    }
    // One division count gives one point, which shows no tendency.
    if division_counts.len() < 2 {
        return Ok(MeasureFigures {
            measures: measure_plots,
            tendency: None,
        });
    }
    let mut series = Vec::new();
    for (method_index, &method) in methods.iter().enumerate().skip(1) {
        if largest.iter().all(|row| row[method_index].is_none()) {
            continue;
        }
        series.push(Series2d {
            label: method.label().into(),
            points: division_counts
                .iter()
                .zip(&largest)
                .map(|(&divisions, row)| {
                    let ratio = match (row[method_index], row[0]) {
                        (Some(measure), Some(reference)) => measure / reference,
                        _ => f64::NAN,
                    };
                    [divisions as f64, log10_or_nan(ratio)]
                })
                .collect(),
            color: method.color(),
            style: SeriesStyle::LineAndMarkers(CoordinateOrder::AsProvided),
            dashed: method.dashed(),
        });
    }
    let tendency = diagnostic_svg(
        &series,
        &[],
        &[],
        &FigureOptions {
            title: "Two-bar continuous truss, tendency over the divisions".into(),
            ..FigureOptions::default()
        },
        &AxesOptions {
            x_label: "Number of divisions".into(),
            y_label: "log10 of normalized measure $V/V_{box}$".into(),
            ..AxesOptions::default()
        },
    )?;
    Ok(MeasureFigures {
        measures: measure_plots,
        tendency: Some(tendency),
    })
}

/// Draw the area distributions of `truss_count + 1` trusses sampled inside one region of a run.
///
/// The region is the corner-removal region, or the planar region and then the box when that method did
/// not run. The draws come from a new ChaCha8 generator with the seed of the run, so the figure repeats.
/// The sketch places bar 1 on `[0, 0.5]` and bar 2 on `[0.5, 1]`, whatever the bar lengths are. The heights
/// are areas scaled by `0.2 / area_bounds[1]`, so the upper bound reaches one fifth of the truss width.
/// Thin lines show the first `truss_count` designs; the last design is drawn with markers. Straight lines
/// join the division values; the model interpolates them with PCHIP, so the lines sketch the distribution.
/// Return `None` when the region cannot be sampled. The SVG plot has no text labels at the division points.
pub fn area_distribution_plot(
    run: &ContinuousAreaRun,
    area_bounds: [f64; 2],
    truss_count: usize,
) -> Result<Option<SvgPlot>> {
    let Some(search) = [
        ContinuousAreaMethod::Corner,
        ContinuousAreaMethod::Planar,
        ContinuousAreaMethod::Box,
    ]
    .iter()
    .find_map(|method| {
        run.methods
            .iter()
            .rev()
            .find(|search| search.method == *method)
    }) else {
        return Ok(None);
    };
    let mut rng = ChaCha8Rng::seed_from_u64(run.seed);
    let Some(designs) = draw_region_designs(search, truss_count + 1, &mut rng)? else {
        return Ok(None);
    };
    let divisions = run.divisions;
    let scale = 0.2 / area_bounds[1];
    let positions = |bar: usize| -> Vec<f64> {
        let start = 0.5 * bar as f64;
        if divisions == 1 {
            vec![start, start + 0.5]
        } else {
            (0..divisions)
                .map(|index| start + 0.5 * index as f64 / (divisions - 1) as f64)
                .collect()
        }
    };
    let heights = |row: usize, bar: usize| -> Vec<f64> {
        if divisions == 1 {
            vec![scale * designs[(row, bar)]; 2]
        } else {
            (0..divisions)
                .map(|index| scale * designs[(row, bar * divisions + index)])
                .collect()
        }
    };
    let sample_color = ContinuousAreaMethod::Corner.color();
    let grey = PHASE_COLOR;
    let mut series = Vec::new();
    // A NaN record after each design breaks the line, so one series holds all designs of one bar.
    for bar in 0..2 {
        let mut points = Vec::new();
        for row in 0..truss_count {
            points.extend(
                positions(bar)
                    .into_iter()
                    .zip(heights(row, bar))
                    .map(|(position, height)| [position, height]),
            );
            points.push([positions(bar)[0], f64::NAN]);
        }
        series.push(Series2d {
            label: if bar == 0 {
                format!("{truss_count} sampled trusses")
            } else {
                String::new()
            },
            points,
            color: sample_color,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        });
    }
    for bar in 0..2 {
        series.push(Series2d {
            label: if bar == 0 {
                "Last draw".into()
            } else {
                String::new()
            },
            points: positions(bar)
                .into_iter()
                .zip(heights(truss_count, bar))
                .map(|(position, height)| [position, height])
                .collect(),
            color: BLUE,
            style: SeriesStyle::LineAndMarkers(CoordinateOrder::AsProvided),
            dashed: false,
        });
    }
    // The bars, the nodes, the walls, and the load of the truss sketch.
    let mut sketch = |label: &str, points: Vec<[f64; 2]>, color: [u8; 3]| {
        series.push(Series2d {
            label: label.into(),
            points,
            color,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        });
    };
    sketch("Bars 1 and 2", vec![[0.0, 0.0], [1.0, 0.0]], grey);
    let mut nodes = Vec::new();
    for node in [0.0, 0.5, 1.0] {
        nodes.extend([[node, 0.2], [node, -0.01], [node, f64::NAN]]);
    }
    sketch("Nodes", nodes, NEUTRAL_COLOR);
    sketch("Load", vec![[0.5, -0.01], [0.7, -0.01]], PURPLE);
    let interior: Vec<[f64; 2]> = (0..2)
        .flat_map(|bar| {
            let values = positions(bar);
            let inner = values[1..values.len() - 1].to_vec();
            inner
                .into_iter()
                .flat_map(|value| [[value, 0.2], [value, 0.0], [value, f64::NAN]])
        })
        .collect();
    if !interior.is_empty() {
        sketch("Division points", interior, grey);
    }
    let plot = diagnostic_svg(
        &series,
        &[],
        &[],
        &FigureOptions {
            title: format!(
                "{}, divisions = {divisions}, {truss_count} sampled trusses",
                search.method.label()
            ),
            ..FigureOptions::default()
        },
        &AxesOptions {
            x_label: "Position along the truss, bar 1 then bar 2".into(),
            y_label: format!("Area scaled by 0.2/{}", area_bounds[1]),
            x_limits: Some((0.0, 1.0)),
            y_limits: Some((-0.02, 0.2)),
            ..AxesOptions::default()
        },
    )?;
    Ok(Some(plot))
}

/// Return the case figures of one run, named relative to the run's case folder.
///
/// The figures come in this order:
///
/// 1. For a run with at least one component method and at most three divisions, one region figure
///    per bar: `ComponentSolutionSpace1` and `ComponentSolutionSpace2`. The figure of bar `b` has
///    one panel per component method, in run order, titled `"Bar {b}, {method label}"`. Each panel
///    shows the candidate region of bar `b` in its own area variables, labeled `A(b)k (m^2)` for
///    division `k`: an interval row for one division, a filled region for two, and a surface in a
///    3D view for three. [`region_slice`] classifies every region on one grid over a shared
///    envelope: the smallest box that holds the plot envelopes of the bar's regions of all
///    component methods, so all panels share their axes. The grid step is 0.001 of the envelope
///    width for one division, 0.01 for two, and 0.05 for three. `component_regions_svg` draws the
///    panels in one row.
/// 2. When every method of the run has at least one retained iteration, the metric views of each
///    method, in run order: `sso_metric_views` of [`box_run_history`] or
///    [`component_run_history`], named `ResultsBox/<view>`, `ResultsPlanarTrimming/<view>`, or
///    `ResultsCornerRemoval/<view>`, such as `ResultsBox/TotalMeasure`.
/// 3. Then the comparison views of all methods of the run: `sso_comparison_views`, named
///    `ResultsComparison/<view>`, such as `ResultsComparison/Measure`. Each run carries its method
///    label ("Box", "Planar trimming", "Corner removal") and color. Markers and dash patterns are
///    the defaults of the box and component families (box: square marker, dashed line;
///    components: circle and triangle-up markers, solid and dotted lines).
///
/// `run` is a run of [`run_continuous_area_study`]. The result holds the named figures. A name can hold `/`
/// for a subfolder; the caller saves each figure below the case folder, for example with
/// [`RunOutput::write_svg`](crate::RunOutput::write_svg). The function writes no file. Retained iterations need
/// [`ContinuousAreaStudyOptions::keep_diagnostics`]. Without them, or when a method ran no iteration, the run gives
/// only the region figures. A run with more than three divisions or without a component method gives no region
/// figure. Each panel has the green fill of `candidate_slice_svg` (green means "holds accepted designs"), so the
/// methods get one panel each instead of one overlay; the shared envelope keeps the panels comparable. The surfaces
/// of three divisions have the opacity 0.25.
///
/// # Errors
///
/// The errors of the history adapters, of `sso_metric_views` and `sso_comparison_views`,
/// of [`region_slice`], and of `component_regions_svg`.
pub fn case_figures(run: &ContinuousAreaRun) -> Result<Vec<NamedPlot>> {
    let mut figures = Vec::new();

    // Plot the component regions of each bar.
    let components: Vec<(ContinuousAreaMethod, &ComponentOptimizationResult)> = run
        .methods
        .iter()
        .filter_map(|search| match &search.result {
            ContinuousAreaSearchResult::Components(result) => Some((search.method, result)),
            ContinuousAreaSearchResult::Box(_) => None,
        })
        .collect();
    if !components.is_empty() && run.divisions <= 3 {
        for bar in 0..2 {
            figures.push(NamedPlot {
                name: format!("ComponentSolutionSpace{}", bar + 1),
                plot: bar_region_figure(run.divisions, bar, &components)?,
            });
        }
    }

    // Plot the metric views of each method, then compare the methods of the run. A run without
    // retained iterations has no history to draw.
    let retained = |search: &ContinuousAreaSearch| match &search.result {
        ContinuousAreaSearchResult::Box(result) => !result.iterations.is_empty(),
        ContinuousAreaSearchResult::Components(result) => !result.iterations.is_empty(),
    };
    if !run.methods.iter().all(retained) {
        return Ok(figures);
    }
    let mut box_runs = Vec::new();
    let mut component_runs = Vec::new();
    for search in &run.methods {
        let history = match &search.result {
            ContinuousAreaSearchResult::Box(result) => box_run_history(result)?,
            ContinuousAreaSearchResult::Components(result) => component_run_history(result)?,
        };
        let folder = search.method.results_folder();
        for view in sso_metric_views(&history, &SsoMetricOptions::default())? {
            figures.push(NamedPlot {
                name: format!("{folder}/{}", view.name),
                plot: view.plot,
            });
        }
        let comparison_run = SsoComparisonRun {
            history,
            label: Some(search.method.label().into()),
            color: Some(search.method.color()),
            marker: None,
            line_dash: None,
        };
        match search.result {
            ContinuousAreaSearchResult::Box(_) => box_runs.push(comparison_run),
            ContinuousAreaSearchResult::Components(_) => component_runs.push(comparison_run),
        }
    }
    for view in sso_comparison_views(&box_runs, &component_runs, &SsoComparisonOptions::default())?
    {
        figures.push(NamedPlot {
            name: format!("ResultsComparison/{}", view.name),
            plot: view.plot,
        });
    }
    Ok(figures)
}

/// Draw the region figure of one bar: one panel per component method over one shared envelope.
///
/// `divisions` is one to three area values per bar; `bar` is the zero-based bar; `components` holds the nonempty
/// component methods of the run with their results, in run order. The result holds the panels of
/// [`case_figures`], step 1, composed in one row.
///
/// # Errors
///
/// A result without a region for `bar`, and the errors of [`region_slice`] and `component_regions_svg`.
fn bar_region_figure(
    divisions: usize,
    bar: usize,
    components: &[(ContinuousAreaMethod, &ComponentOptimizationResult)],
) -> Result<SvgPlot> {
    let regions: Vec<&Region> = components
        .iter()
        .map(|(_, result)| {
            result.candidate_regions.get(bar).ok_or_else(|| {
                DesignOptError::InvalidInput(
                    "a component result must hold one region for each bar".into(),
                )
            })
        })
        .collect::<Result<_>>()?;
    // The smallest box that holds the plot envelope of every region, so all panels share their axes.
    let first = regions[0].plot_envelope();
    let mut lower = first.lower().to_owned();
    let mut upper = first.upper().to_owned();
    for region in &regions[1..] {
        let envelope = region.plot_envelope();
        lower.zip_mut_with(envelope.lower(), |low, &value| *low = low.min(value));
        upper.zip_mut_with(envelope.upper(), |high, &value| *high = high.max(value));
    }
    let envelope = DesignBox::new(lower, upper)?;
    // Finer grids for fewer displayed coordinates.
    let step_size = match divisions {
        1 => 0.001,
        2 => 0.01,
        _ => 0.05,
    };
    let slices = regions
        .iter()
        .map(|region| region_slice(region, Some(&envelope), step_size))
        .collect::<Result<Vec<_>>>()?;
    let names: Vec<String> = (1..=divisions)
        .map(|division| format!("A({}){division} (m^2)", bar + 1))
        .collect();
    let style = ComponentPlotOptions {
        titles: components
            .iter()
            .map(|(method, _)| format!("Bar {}, {}", bar + 1, method.label()))
            .collect(),
        // One-coordinate strips stack in one column; side by side they would be about 4:1.
        columns: Some(if divisions == 1 { 1 } else { slices.len() }),
        ..ComponentPlotOptions::default()
    };
    // Two-coordinate region panels stand side by side; square panels make a 2:1 figure. A
    // one-coordinate strip takes the nearest figure shape below its requested height.
    component_regions_svg(
        &slices,
        &vec![names; slices.len()],
        &style,
        &FigureOptions {
            width: crate::PANEL_SIZE[0],
            height: crate::PANEL_SIZE[0],
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
    )
}

/// Return the base-10 logarithm of a positive finite value, and NaN otherwise, so plots skip it.
fn log10_or_nan(value: f64) -> f64 {
    if value > 0.0 && value.is_finite() {
        value.log10()
    } else {
        f64::NAN
    }
}

/// Convert a `CamelCase` variant name to kebab case, such as `IterationLimit` to `iteration-limit`.
pub(crate) fn kebab_case(name: &str) -> String {
    let mut text = String::with_capacity(name.len() + 4);
    for (index, character) in name.chars().enumerate() {
        if character.is_uppercase() {
            if index > 0 {
                text.push('-');
            }
            text.extend(character.to_lowercase());
        } else {
            text.push(character);
        }
    }
    text
}
