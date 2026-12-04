//! Grow, sample, evaluate, and trim a Cartesian product of component regions.
//!
//! Component solution spaces split the design variables into components. A component uses an ordered
//! subset of full-design coordinates ([`ComponentLayout`]), and the components form a disjoint complete
//! partition. The candidate solution space is the Cartesian product of one region per component, here
//! called the product. Every model design combines one feasible local sample from each region.
//! A viable row is acceptable and useful.
//! Trimming removes a rejected full-design row by changing one component. Finite sampled purity does
//! not certify feasibility between sampled designs or over every Cartesian combination.
//!
//! Each iteration runs these steps:
//!
//! 1. Check that the complete next batch fits its row budgets. During exploration, grow each region.
//! 2. Measure the regions. Rejection-sample feasible local rows in each region and combine them into full designs.
//! 3. Evaluate the designs and label them good, physically feasible, acceptable, and useful.
//!    An exploration batch without jointly acceptable and useful rows rolls back to the prior regions.
//! 4. Add the configured reused, shape, and padding rows, and trim the rejected rows ([`trim_components`]).
//!    Shape rows are unevaluated designs on the region boundaries; padding rows are rejected sampler
//!    proposals outside the regions.
//! 5. Apply the configured leanness, record diagnostics, and test convergence.
//!
//! Trimming is a greedy search. For each rejected row, it tries the configured cut directions of every
//! component and checks the actual membership after each fit, because a box or hull refit can keep a row
//! that the proposal removed. Anchored passes protect one viable row each. A greedy pass is not a global
//! optimum over every cut sequence, and inclusive boundaries can leave residual exclusions.
//! Shape and padding rows are synthetic: their fixed labels state geometric preferences, not model
//! evidence, so they never protect a leanness cut. Leanness removes sampled non-useful rows while it
//! keeps every protected evaluated row. It tries the union of safe cuts first, then the first safe cut.
//!
//! Volume growth adaptation treats the prior regions as acceptable. For grown measure `G`, prior measure
//! `P`, and clipped purity `p`, the acceptable fraction of the added measure is `max(G p - P, 0) / (G - P)`.
//! This is a sampled heuristic, not a continuous-feasibility guarantee.
//! Exploration convergence compares successive regions with [`component_geometry_change`]. For convex sets it
//! is the symmetric L-infinity Hausdorff distance: the largest coordinate difference to the nearest point of
//! the other set, in either direction.
//!
//! Work limits and unavailable geometry keep the last accepted regions. A dropped proposal or a work limit
//! makes the trim incomplete, which blocks convergence. [`ComponentTerminationReason`] states why a run stopped.
//! [`crate::component_strategies`] holds the trimming search and its custom strategies.
//!
//! The run writes progress records through the `log` facade with the target `designopt_sso::components`.
//! `PHASE` is `exploration` or `consolidation`, `N` is the one-based iteration of the phase, and numbers use
//! `designopt_core::format_general`. The records change no decision, count, result, or seeded draw.
//! - `Debug`, after labeling: `component SSO PHASE iteration N counts: samples=S padding=D good=G physically_feasible=F acceptable=A useful=U joint=J`.
//! - `Warn`, when a sampler stops at its proposal or batch cap: `component SSO PHASE iteration N stopped at a
//!   sampling limit: candidate-region sampling limit reached before filling the sample`.
//! - `Warn`, on a rollback or an invalid consolidation batch: `component SSO PHASE iteration N kept the prior
//!   regions because the sample was unsuitable for trimming`, with `; the growth rate is reduced to RATE` when the rate fell.
//! - `Info`, after the iteration record: `component SSO PHASE iteration N: purity=P measure=M`, where `M` is the
//!   product of the kept component measures, or `unavailable`.
//! - `Warn`, once at the end of a `NoValidSample` run without any acceptable row: `component SSO found no
//!   acceptable sampled design in any iteration; check that the initial design satisfies the requirements`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::{
    FinalizationTimings, GrowthRateUpdate, IterationTimings, SsoOperationSummary,
    SsoTerminationReason, TerminationFacts, TrimmingTimings,
};
use crate::{
    BoxGrowthAdaptation, BoxOrdering, BoxSampler, DesignLabels, GrowthAdaptation, LeannessPolicy,
    OptimizationPhase, PerformanceScorers, RandomProvenance, RequirementSpace, TrimmingOrderMode,
    TrimmingPasses, growth_rate_multiplier, label_evaluation_with_callbacks, trimming_order_with,
};
use designopt_core::parallel::{WorkerCount, map_ordered};
use designopt_core::{
    DeficitScore, DeficitScoringPolicy, DesignBox, DesignEvaluation, DesignEvaluator,
    DesignOptError, EvaluationMetadata, Result, format_general, sample_box,
};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, ConvexHullRegion, CornerRemovalRegion,
    CornerTrimmingOptions, DynamicWorkEvidence, GeometryMetric, GeometryStatus, GeometryWorkPolicy,
    MeasureEstimate, MeasureOptions, PlanarRegion, PlanarTrimmingOptions, Region, RegionCut,
    RegionError, RegionResult, RegionSamplingOptions, RegionSamplingResult,
    RegionSamplingTermination, TrialMembershipRule, estimate_measure, sample_region,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::{collections::HashSet, time::Instant};

/// A disjoint partition of zero-based full-design column indices.
///
/// [`ComponentLayout::new`] requires a complete partition: every column belongs to exactly one component.
/// [`ComponentLayout::new_partial`] also accepts columns that no component covers. Only
/// [`sample_individual_feasible_with`] accepts such a partial layout; every other function that takes a layout
/// refuses it with an input error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ComponentLayout {
    indices: Vec<Vec<usize>>,
    dimension: usize,
    /// True for a layout from `new`, false for a layout from `new_partial`.
    require_complete: bool,
}

impl ComponentLayout {
    /// Build a complete partition: nonempty components that cover every column of `0..dimension` exactly once.
    ///
    /// Each component keeps its coordinate order.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a zero dimension, no component, an empty component, an index outside
    /// `0..dimension`, an index in two components, or a column that no component covers.
    pub fn new(indices: Vec<Vec<usize>>, dimension: usize) -> Result<Self> {
        let layout = Self::new_partial(indices, dimension)?;
        if !layout.covers_every_column() {
            return Err(DesignOptError::InvalidInput(
                "component layout must cover every design variable".into(),
            ));
        }
        Ok(Self {
            require_complete: true,
            ..layout
        })
    }
    /// Build a partial partition: nonempty, in-range, disjoint components that need not cover every column.
    ///
    /// The layout has `require_complete() == false`. Only [`sample_individual_feasible_with`] with
    /// `require_complete_component_partition = false` accepts it; it leaves the uncovered columns NaN.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a zero dimension, no component, an empty component, an index outside `0..dimension`,
    /// or an index in two components.
    pub fn new_partial(indices: Vec<Vec<usize>>, dimension: usize) -> Result<Self> {
        if dimension == 0 || indices.is_empty() || indices.iter().any(Vec::is_empty) {
            return Err(DesignOptError::InvalidInput(
                "component layout needs positive dimension and nonempty components".into(),
            ));
        }
        let mut covered = vec![false; dimension];
        for component in &indices {
            for &j in component {
                if j >= dimension || covered[j] {
                    return Err(DesignOptError::InvalidInput(
                        "component indices must be in range and disjoint".into(),
                    ));
                }
                covered[j] = true;
            }
        }
        Ok(Self {
            indices,
            dimension,
            require_complete: false,
        })
    }
    /// Return true for a layout from `new` (a complete partition is required) and false for one from `new_partial`.
    pub fn require_complete(&self) -> bool {
        self.require_complete
    }
    /// Return whether the components cover every column from zero through `dimension - 1`.
    fn covers_every_column(&self) -> bool {
        self.indices.iter().map(Vec::len).sum::<usize>() == self.dimension
    }
    /// Return each component's ordered zero-based full-design indices.
    pub fn indices(&self) -> &[Vec<usize>] {
        &self.indices
    }
    /// Return the number of full-design coordinates. A layout from `new` covers each exactly once;
    /// a layout from `new_partial` can leave some uncovered.
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    /// Return the positive number of components.
    pub fn n_components(&self) -> usize {
        self.indices.len()
    }
    /// Project a finite design box to the ordered coordinates of one component.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the box dimension differs from the layout or `component` is out of range.
    pub fn project_box(&self, bounds: &DesignBox, component: usize) -> Result<DesignBox> {
        if bounds.dimension() != self.dimension || component >= self.indices.len() {
            return Err(DesignOptError::InvalidInput(
                "box dimension or component index differs from the layout".into(),
            ));
        }
        DesignBox::new(
            bounds.lower().select(Axis(0), &self.indices[component]),
            bounds.upper().select(Axis(0), &self.indices[component]),
        )
    }
}

/// Native region type of one component, used when regions are initialized from local boxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentRegionKind {
    /// Inclusive axis-aligned region.
    BoundingBox,
    /// Full-dimensional convex hull of every local box corner.
    ConvexHull,
    /// Local envelope with initially no half-space cuts.
    Planar,
    /// Local envelope with initially no strict corner cuts.
    CornerRemoval,
}

/// Initialize one region per component from a full-design seed box inside `domain`.
///
/// Each component region gets the projection of `domain` as its declared domain and the projection of `initial`
/// as its starting geometry. A hull seed needs positive width and a complete corner enumeration under `policy`.
/// Fixed coordinates remain valid seeds of the other region types.
///
/// # Errors
///
/// `InvalidInput` for a partial layout, a `kinds` length other than the component count, or a box dimension
/// other than the layout dimension; and the construction errors of each region, such as a seed outside `domain`.
pub fn initialize_component_regions(
    initial: &DesignBox,
    domain: &DesignBox,
    layout: &ComponentLayout,
    kinds: &[ComponentRegionKind],
    policy: &GeometryWorkPolicy,
) -> Result<Vec<Region>> {
    require_complete_layout(layout)?;
    if kinds.len() != layout.n_components()
        || initial.dimension() != layout.dimension
        || domain.dimension() != layout.dimension
    {
        return Err(DesignOptError::InvalidInput(
            "initial boxes, region kinds, and layout must agree".into(),
        ));
    }
    let mut regions = Vec::new();
    for (component, kind) in kinds.iter().enumerate() {
        let bounds = layout.project_box(domain, component)?;
        let envelope = layout.project_box(initial, component)?;
        regions.push(match kind {
            ComponentRegionKind::BoundingBox => Region::BoundingBox(
                BoundingBoxRegion::from_box(bounds, envelope).map_err(region_error)?,
            ),
            ComponentRegionKind::ConvexHull => Region::ConvexHull(
                ConvexHullRegion::from_box(bounds, envelope, policy).map_err(region_error)?,
            ),
            ComponentRegionKind::Planar => Region::Planar(
                PlanarRegion::from_box(bounds, envelope, Vec::new()).map_err(region_error)?,
            ),
            ComponentRegionKind::CornerRemoval => Region::CornerRemoval(
                CornerRemovalRegion::from_box(bounds, envelope, Vec::new())
                    .map_err(region_error)?,
            ),
        });
    }
    Ok(regions)
}

/// Constructor of a native or dynamic region for one local declared domain.
pub trait ComponentRegionFactory {
    /// Return a new region whose declared domain is exactly `bounds`.
    ///
    /// The initializer then sets its starting geometry from the seed box.
    ///
    /// # Errors
    ///
    /// Any construction error of the factory.
    fn create(&mut self, bounds: &DesignBox) -> RegionResult<Region>;
}

impl<F> ComponentRegionFactory for F
where
    F: FnMut(&DesignBox) -> RegionResult<Region>,
{
    /// Call the closure.
    fn create(&mut self, bounds: &DesignBox) -> RegionResult<Region> {
        self(bounds)
    }
}

/// Initialize component regions through one shared factory or one factory per component.
///
/// Each factory builds its own region type, native or dynamic, for the projected domain. Its region then
/// starts from the projected seed box. No native geometry replaces a failed factory.
///
/// # Errors
///
/// `InvalidInput` for a partial layout, a factory count other than one or the component count, a box
/// dimension other than the layout dimension, a seed outside `domain`, or a region whose domain differs from
/// its projected domain; and every factory, snapshot, and initialization error.
pub fn initialize_component_regions_with_factories(
    initial: &DesignBox,
    domain: &DesignBox,
    layout: &ComponentLayout,
    factories: &mut [&mut dyn ComponentRegionFactory],
    policy: &GeometryWorkPolicy,
) -> Result<Vec<Region>> {
    require_complete_layout(layout)?;
    if initial.dimension() != layout.dimension
        || domain.dimension() != layout.dimension
        || (factories.len() != 1 && factories.len() != layout.n_components())
    {
        return Err(DesignOptError::InvalidInput(
            "component factories and initial/domain boxes must match the layout".into(),
        ));
    }
    let shared = factories.len() == 1;
    let mut regions = Vec::new();
    for component in 0..layout.n_components() {
        let bounds = layout.project_box(domain, component)?;
        let seed = layout.project_box(initial, component)?;
        if (0..bounds.dimension())
            .any(|j| seed.lower()[j] < bounds.lower()[j] || seed.upper()[j] > bounds.upper()[j])
        {
            return Err(DesignOptError::InvalidInput(
                "initial component box must be inside its declared domain".into(),
            ));
        }
        let configured = factories[if shared { 0 } else { component }]
            .create(&bounds)
            .map_err(region_error)?;
        if configured.bounds() != &bounds {
            return Err(DesignOptError::InvalidInput(
                "component factory changed its supplied local domain".into(),
            ));
        }
        regions.push(
            configured
                .initialize_from_box(&seed, policy)
                .map_err(region_error)?,
        );
    }
    Ok(regions)
}

/// Controls of the greedy component trimming search and of leanness.
///
/// A restricted search can select a smaller retained solution space.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentTrimmingOptions {
    /// Cut ranking. Default `SampleCounts`, which needs no trial measure.
    pub ranking: ComponentCutRanking,
    /// Anchor search, the batch-table column `trimming_passes`. Default `Reduced`: an anchor group runs only for a viable row that no best pass retained.
    /// `Full` runs one group per initial viable row. It costs more passes and can select other regions, without a certificate of a better one.
    pub passes: TrimmingPasses,
    /// Exclusion ordering. Default `ScoreAscendingThenDescending`, which examines ascending and descending
    /// scores as two independent orders.
    pub order: TrimmingOrderMode,
    /// Removal order of leanness, independent of `order`. Default `ScoreAscending` (lowest score first).
    ///
    /// Iteration leanness and final leanness visit the evaluated rows that are not useful in this order.
    /// `ScoreDescending` visits the highest score first, and `Random` draws a permutation from the run generator, so
    /// every later draw of the run changes. Sorts are stable. Leanness takes one order, so
    /// `ScoreAscendingThenDescending` is an input error. A `leanness_ordering` callback takes precedence over it.
    pub leanness_order: TrimmingOrderMode,
    /// Cap on complete order and anchor passes. Default `None`, which runs the configured search.
    /// A stopped search reports `search_complete = false`.
    pub maximum_passes: Option<usize>,
    /// Planar proposal settings used by boxes, hulls, and half-space regions. Default: `PlanarTrimmingOptions::default()`.
    pub planar: PlanarTrimmingOptions,
    /// Corner proposal settings. Default: `CornerTrimmingOptions::default()`, which tests all corners.
    pub corner: CornerTrimmingOptions,
    /// Geometry enumeration limits. A reached limit makes the search incomplete. Default `GeometryWorkPolicy::default()`.
    pub geometry_work: GeometryWorkPolicy,
    /// Region measure policy. Planar trial measures use a deterministic local Monte Carlo estimate.
    /// `seed` is the seed of component 0: component `i` (zero-based) estimates with `seed + i` (wrapping addition), so
    /// the components draw independent estimates. The product of independent unbiased estimates is unbiased; one
    /// shared seed would correlate them and bias the product. Default `MeasureOptions::default()`.
    /// Every other field passes unchanged to the estimate of each component, also `evaluation_batch_size`, which
    /// bounds the rows drawn and classified per batch and changes no estimate. A zero count or batch size is an input
    /// error of the run, before any model call.
    pub measure: MeasureOptions,
    /// Retain one diagnostic record per selected cut. Default `false`.
    pub retain_diagnostics: bool,
    /// Defer the region updates of exact-mask components in leanness to one combined update. Default `false`.
    ///
    /// With `false`, leanness applies the update of every accepted exclusion at once: one update per exclusion and
    /// component (per-removal updates). With `true`, a component with exact proposal masks (a planar region, or a
    /// corner region with zero detach tolerance) takes its membership from the masks during the exclusions and
    /// applies all its accepted cuts in one combined update after the last exclusion. A check requires that the
    /// update is available and that the starting members inside the updated region are exactly the rows that the
    /// masks keep. A failed check repeats the exclusions with per-removal updates (the fallback). Boxes, hulls, and
    /// dynamic regions always use per-removal updates. Retained cut diagnostics (`retain_diagnostics`) need the
    /// measure after each exclusion, so they keep per-removal updates also with `true`.
    ///
    /// Tradeoff: the combined update replaces one region update per exclusion with one per component, so it saves
    /// most of the leanness time when many rows are not useful. Each per-removal update of an exact-mask component
    /// applies all accepted cuts to the starting region, so both paths give the same regions while every
    /// per-exclusion update is available. They differ in `combined_updates`, `per_removal_updates`,
    /// `candidates_evaluated`, and time.
    pub defer_leanness_updates: bool,
    /// Threads for the hull trials of one target in component trimming and leanness. Default `WorkerCount::ONE`.
    /// More than one worker refits the distinct proposal masks of a convex hull on scoped threads. It applies
    /// without a custom cut ranker and without `fast_trial_membership`. Results, counts, statuses, and records are
    /// the same for every worker count; only the `rank` time of `TrimmingTimings` and the leanness time change.
    /// `planar.workers` controls the proposal threads separately. The value is a run-time control, so it is not serialized.
    #[serde(skip)]
    pub workers: WorkerCount,
}

impl Default for ComponentTrimmingOptions {
    /// Return the defaults that each field documents.
    fn default() -> Self {
        Self {
            ranking: ComponentCutRanking::SampleCounts,
            passes: TrimmingPasses::Reduced,
            order: TrimmingOrderMode::ScoreAscendingThenDescending,
            leanness_order: crate::models::default_leanness_order(),
            maximum_passes: None,
            planar: PlanarTrimmingOptions::default(),
            corner: CornerTrimmingOptions::default(),
            geometry_work: GeometryWorkPolicy::default(),
            measure: MeasureOptions::default(),
            retain_diagnostics: false,
            defer_leanness_updates: false,
            workers: WorkerCount::ONE,
        }
    }
}

/// Cut ranking policy. Both choices examine the same configured directions and order and anchor passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentCutRanking {
    /// Prefer global viable retention, global exclusion removal, then component-local counts.
    /// This needs no trial measure calculation.
    SampleCounts,
    /// Prefer global viable retention, then usefulness-weighted measure, then exclusion removal.
    /// This costs more geometry work and can select different cuts.
    ViableThenMeasure,
}

/// Completion signal of the finite component trimming search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentTrimStatus {
    /// Validated opaque geometry without an external completion certificate.
    /// Separate strategy work distinguishes unknown completion from reported incomplete search.
    CompletionUnavailable,
    /// Every configured order/anchor pass completed. Residual exclusions can still remain.
    Complete,
    /// A pass cap or a geometry work limit interrupted the configured search. The selected regions remain valid.
    WorkLimit,
    /// A proposal or a measure was unavailable, so the search is incomplete and the selected regions remain valid.
    /// Whole-trimmer output that could not be validated also gives this status, and the input regions then remain.
    GeometryUnavailable,
}

/// One selected cut with actual full-product evidence after applying the concrete region rule.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentCutRecord {
    /// Zero-based component changed by this cut.
    pub component: usize,
    /// Zero-based rejected full-design row targeted by this cut.
    pub target: usize,
    /// Protected full-design row for this pass, or None for its unanchored pass.
    pub anchor: Option<usize>,
    /// Jointly acceptable/useful rows retained in the product after the cut.
    pub retained_viable: usize,
    /// Rejected full-design rows still inside after the cut.
    pub residual_exclusions: usize,
    /// Product measure after the cut, weighted by sampled usefulness. None means an optional measure was unavailable.
    pub weighted_measure: Option<f64>,
    /// Viable bounding-box volume weighted by its sampled viable fraction.
    pub viable_volume: Option<f64>,
    /// Unavailable optional diagnostic measure. This does not change the count-ranked search.
    pub measure_status: Option<GeometryStatus>,
}

/// Finite trimming outcome. Valid geometry and search completion are separate signals.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentTrimResult {
    /// Native cut-search durations, independent of diagnostics. None means internal times are unavailable.
    /// Trial construction and requested trial measures belong to rank. Selected updates belong to apply.
    pub timings: Option<TrimmingTimings>,
    /// Selected concrete regions. Each selected change is contained in the input geometry.
    pub candidate_regions: Vec<Region>,
    /// Actual product-membership label for every supplied sample row.
    pub is_inside: Array1<bool>,
    /// Product measure multiplied by sampled usefulness. None means the selected measure was unavailable.
    pub measure: Option<f64>,
    /// Jointly acceptable/useful rows retained by the selected product.
    pub retained_viable: usize,
    /// Sample-weighted bounding-box volume of retained viable rows.
    pub viable_volume: Option<f64>,
    /// Rejected sample rows still inside, including rows on retained boundaries.
    pub residual_exclusions: usize,
    /// Zero-based rows of the trimming input that `residual_exclusions` counts, in ascending order: the rows inside the
    /// selected product that are not acceptable. A row is inside the product when every component region contains its
    /// coordinates. The rows are those of the trimming input in the order the trimmer received them, so a component run
    /// numbers its evaluated, reused, shape, and padding rows together. Its length equals `residual_exclusions`.
    pub residual_exclusion_indices: Vec<usize>,
    /// Actual complete order/anchor passes executed.
    pub passes_completed: usize,
    /// Actual trial and selected region constructions attempted. Exact masks need no trial.
    pub candidates_evaluated: usize,
    /// True when every configured pass completed and no proposal was dropped.
    /// A pass cap, a geometry work limit, or a dropped proposal makes it false. A false value blocks convergence.
    /// A rejected rank-deficient trial is not a dropped proposal, so it keeps this value true.
    pub search_complete: bool,
    /// Whether `maximum_passes` refused a further requested pass, so the search ended at the pass cap.
    ///
    /// The built-in search gives `Some(true)` only then, and `Some(false)` otherwise: also when the search used exactly
    /// the allowed passes, or stopped only because geometry was unavailable. A whole trimmer gives `None`, because the
    /// run cannot observe its passes. `search_complete = false` alone does not tell a pass-cap stop from unavailable
    /// geometry, so component SSO reads this field for [`SsoOperationSummary::trimming_search_incomplete`](crate::SsoOperationSummary::trimming_search_incomplete).
    pub stopped_at_pass_cap: Option<bool>,
    /// Search outcome. The variants state their meaning.
    pub status: ComponentTrimStatus,
    /// First unavailable geometry status, if any. This is a record: the selected regions stay in use.
    pub geometry_status: Option<GeometryStatus>,
    /// Proposals dropped because their trial geometry was unavailable.
    pub unavailable_trials: usize,
    /// Trials whose hull membership came from a `fast_trial_membership` shortcut without the full update.
    /// The shortcuts skip fits, and failures of skipped fits are not recorded. A positive count with
    /// `search_complete=true` therefore states that the completion relies on the shortcuts. Zero without the option.
    pub shortcut_trials: usize,
    /// Hull trials rejected because their inside rows cannot span a full-dimensional hull: at most `dimension`
    /// rows, or rows that fail the rank test of a hull fit. Their geometry has zero measure, so they can never be
    /// the best proposal. They are not unavailable trials, and they keep the search complete.
    /// The count holds executed trial attempts. A repeated mask that trimming skips before its trial adds nothing;
    /// a custom cut ranker turns that skip off, and then each repeat counts.
    pub rank_deficient_trials: usize,
    /// Selected-cut records from the winning pass, or None when disabled.
    pub diagnostics: Option<Vec<ComponentCutRecord>>,
}

impl ComponentTrimResult {
    /// Return whether no requested exclusion remains inside the selected product: `residual_exclusion_indices` is empty.
    pub fn all_requested_exclusions_removed(&self) -> bool {
        self.residual_exclusion_indices.is_empty()
    }
}

/// Trim a region product with full-design labels and component-local cut proposals.
///
/// `samples` holds one finite full-design row per sample, and `acceptable`, `useful`, and `scores` align with
/// those rows. Viable rows supply the evidence to keep, and rejected rows request exclusions. For each score
/// order and optional viable anchor, the search tries the configured cut directions of every component.
/// Planar and corner regions rank from their masks, boxes and hulls use a membership helper, and other
/// regions use a trial. `options.ranking` selects the cut ranking. The search is greedy, not a global
/// geometric optimum. A pass cap returns valid selected geometry with `search_complete = false`.
///
/// # Errors
///
/// - `InvalidInput` for a partial layout, regions that do not match the layout, misaligned or nonfinite
///   evidence, NaN scores, and invalid trim controls.
/// - `Numerical` when the initial membership is unavailable, and when applied cuts do not remove exactly
///   the rows of their proposal masks.
/// - Every provider error of a dynamic region, unchanged.
#[allow(clippy::too_many_arguments)] // Keep aligned sample labels and the algorithm's region inputs explicit.
pub fn trim_components(
    regions: &[Region],
    layout: &ComponentLayout,
    samples: ArrayView2<'_, f64>,
    acceptable: ArrayView1<'_, bool>,
    useful: ArrayView1<'_, bool>,
    scores: ArrayView1<'_, f64>,
    options: &ComponentTrimmingOptions,
    rng: &mut impl Rng,
) -> Result<ComponentTrimResult> {
    trim_components_with_ordering(
        regions, layout, samples, acceptable, useful, scores, options, rng, None,
    )
}

/// Run [`trim_components`] with checked custom exclusion orders, or the configured built-in orders.
///
/// `ordering` receives the scores of the rejected rows and returns complete local permutations (see
/// [`trimming_order_with`]). `None` uses `options.order`.
///
/// # Errors
///
/// The errors of [`trim_components`], and the errors of [`trimming_order_with`].
#[allow(clippy::too_many_arguments)]
pub fn trim_components_with_ordering(
    regions: &[Region],
    layout: &ComponentLayout,
    samples: ArrayView2<'_, f64>,
    acceptable: ArrayView1<'_, bool>,
    useful: ArrayView1<'_, bool>,
    scores: ArrayView1<'_, f64>,
    options: &ComponentTrimmingOptions,
    rng: &mut impl Rng,
    ordering: Option<&mut dyn BoxOrdering>,
) -> Result<ComponentTrimResult> {
    validate_regions(regions, layout, None)?;
    validate_samples(samples, layout.dimension)?;
    let outcome = crate::component_strategies::trim_components_with_strategies(
        crate::component_strategies::ComponentTrimmingInput {
            regions,
            layout,
            samples,
            acceptable,
            useful,
            scores,
            protected: None,
        },
        options,
        rng,
        ordering,
        &mut crate::component_strategies::ComponentTrimmingStrategies::default(),
    )?;
    let status = outcome.work.unavailable.first().copied();
    outcome.trimming.ok_or_else(|| {
        DesignOptError::Numerical(format!(
            "initial component membership is unavailable: {status:?}"
        ))
    })
}

/// Choices of the independent component sampler that are not shared work caps.
///
/// The work caps (`maximum_evaluations`, `maximum_batches`, `maximum_refill_batch_size`, `adaptive_batch_size`, `maximum_padding`)
/// stay in `RegionSamplingOptions`. A custom base sampler is the `base_sampler` argument of
/// [`sample_individual_feasible_with`].
#[derive(Debug, Clone, Serialize)]
pub struct IndividualSamplingOptions {
    /// Propose in the outer `bounds` of each region instead of its `sampling_box`. Default `false`.
    /// Fresh padding fillers use the same box. Region membership still decides acceptance, so a larger box
    /// only lowers the acceptance rate; it also serves a region whose sampling box misses part of the region.
    pub sample_design_space: bool,
    /// Additional cap on the membership rows of one component, in the unit of `maximum_evaluations`
    /// (one membership test of one local row; one fresh padding filler row also counts one). Default `None`, no cap.
    /// A component that reaches it stops the request with `RegionSamplingTermination::ProposalLimit`.
    /// Zero is an input error.
    pub maximum_evaluations_per_component: Option<usize>,
    /// Require the layout to cover every design column. Default `true`.
    /// False accepts a layout from `ComponentLayout::new_partial` that leaves columns uncovered;
    /// those columns are NaN in `samples` and `padding_samples`.
    pub require_complete_component_partition: bool,
}

impl Default for IndividualSamplingOptions {
    /// Return the defaults that each field documents: the behavior of [`sample_individual_feasible`].
    fn default() -> Self {
        Self {
            sample_design_space: false,
            maximum_evaluations_per_component: None,
            require_complete_component_partition: true,
        }
    }
}

impl IndividualSamplingOptions {
    /// Check the options.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `maximum_evaluations_per_component` is `Some(0)`.
    pub fn validate(&self) -> Result<()> {
        if self.maximum_evaluations_per_component == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "maximum_evaluations_per_component must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Rejection-sample every component independently and combine the local rows into complete designs.
///
/// Rejected local rows supply optional padding, and fresh box rows fill missing padding coordinates. The
/// proposal cap counts local membership rows and fresh local padding fillers, across all components. The batch
/// cap counts per component: a later component does not inherit the batches of an earlier one. Optional padding
/// uses the largest prefix that fits the remaining proposal cap. An exhausted sampler reports `BatchLimit` or
/// `ProposalLimit` in `termination`, with the attempted work and no full rows; it never exposes unfilled
/// coordinates. [`optimize_components`] then stops with `WorkLimit` and keeps its last accepted regions.
/// This is [`sample_individual_feasible_with`] with `IndividualSamplingOptions::default()` and no base sampler.
///
/// # Errors
///
/// The errors of [`sample_individual_feasible_with`].
pub fn sample_individual_feasible(
    regions: &[Region],
    layout: &ComponentLayout,
    count: usize,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
) -> Result<RegionSamplingResult> {
    sample_individual_feasible_with(
        regions,
        layout,
        count,
        rng,
        options,
        &IndividualSamplingOptions::default(),
        None,
    )
}

/// Rejection-sample every component independently with the choices of [`IndividualSamplingOptions`] and an
/// optional custom base sampler, then combine the local rows into `count` complete designs.
///
/// - Each component fills `count` local rows by rejection sampling, as [`sample_individual_feasible`] describes.
///   Without a base sampler and with `sample_design_space` false, a component draws through `sample_region`,
///   which also serves dynamic regions with a direct sampler. Otherwise it runs the same rejection rules
///   (batch sizes, the needed prefix, padding, history, and limits) in its proposal box: the region `bounds` with
///   `sample_design_space`, else its `sampling_box`. A dynamic region needs the rejection-sampling capability there.
/// - `base_sampler(box, n, rng)` draws the proposal rows instead of the uniform sampler. The sampler decides the
///   proposal distribution: rejection keeps its distribution restricted to the region, so only a uniform sampler
///   gives uniform samples. Fresh padding fillers use the same box and the same sampler.
/// - `maximum_evaluations_per_component` caps the membership rows of each component in addition to the total cap:
///   the local cap of a component is `min(remaining total, per-component cap)`. Its exhaustion is
///   `ProposalLimit`. The padding prefix also keeps the filler work of each component within that cap.
/// - With `require_complete_component_partition` false, the uncovered columns of a partial layout are NaN in
///   `samples` and `padding_samples`.
///
/// The output holds the work of every component.
///
/// # Errors
///
/// - `InvalidInput` for invalid options, regions that do not match the layout, and a partial layout with
///   `require_complete_component_partition` true.
/// - `InvalidInput` for base sampler output with another shape, nonfinite values, or a row outside the
///   proposal box (faces belong to the box).
/// - Every base sampler error and region error.
pub fn sample_individual_feasible_with(
    regions: &[Region],
    layout: &ComponentLayout,
    count: usize,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
    individual: &IndividualSamplingOptions,
    mut base_sampler: Option<&mut dyn BoxSampler>,
) -> Result<RegionSamplingResult> {
    individual.validate()?;
    validate_region_widths(regions, layout, None)?;
    if individual.require_complete_component_partition && !layout.covers_every_column() {
        return Err(DesignOptError::InvalidInput(
            "components must form a complete zero-based partition".into(),
        ));
    }
    let start = Instant::now();
    let minimum = count
        .checked_mul(regions.len())
        .ok_or_else(|| DesignOptError::InvalidInput("minimum sampling work overflowed".into()))?;
    let mut result = RegionSamplingResult {
        samples: Array2::zeros((0, layout.dimension)),
        padding_samples: Array2::zeros((0, layout.dimension)),
        requested: count,
        attempted_count: 0,
        batches: 0,
        direction_draws: 0,
        termination: RegionSamplingTermination::Complete,
        history: options.retain_history.then(Vec::new),
        elapsed_seconds: 0.0,
    };
    if options.maximum_evaluations.is_some_and(|cap| minimum > cap) {
        result.termination = RegionSamplingTermination::ProposalLimit;
        return Ok(result);
    }
    // Without a base sampler and without design-space proposals, every component keeps the `sample_region` path.
    let custom_proposals = base_sampler.is_some() || individual.sample_design_space;
    let mut local_samples = Vec::new();
    let mut local_padding = Vec::new();
    let mut local_work = Vec::new();
    for region in regions {
        let remaining = options
            .maximum_evaluations
            .map(|cap| cap.saturating_sub(result.attempted_count));
        let local_options = RegionSamplingOptions {
            maximum_evaluations: match (remaining, individual.maximum_evaluations_per_component) {
                (Some(total), Some(local)) => Some(total.min(local)),
                (total, local) => total.or(local),
            },
            ..options.clone()
        };
        let local = if custom_proposals {
            let proposal = if individual.sample_design_space {
                region.bounds()
            } else {
                region.sampling_box()
            };
            sample_component_rejection(
                region,
                proposal,
                count,
                rng,
                &local_options,
                base_sampler.as_deref_mut(),
            )?
        } else {
            match sample_region(region, count, rng, &local_options) {
                Ok(value) => value,
                Err(RegionError::SamplingLimit {
                    limit,
                    attempted_count,
                    batches,
                    ..
                }) => {
                    result.attempted_count += attempted_count;
                    result.batches += batches;
                    result.termination = limit;
                    break;
                }
                Err(error) => return Err(region_error(error)),
            }
        };
        result.attempted_count += local.attempted_count;
        result.batches += local.batches;
        if local.termination != RegionSamplingTermination::Complete {
            result.termination = local.termination;
        }
        local_work.push(local.attempted_count);
        local_samples.push(local.samples);
        local_padding.push(local.padding_samples);
        if result.termination != RegionSamplingTermination::Complete {
            break;
        }
    }
    if result.termination == RegionSamplingTermination::Complete && options.maximum_padding > 0 {
        let mut low = 0usize;
        let mut high = local_padding
            .iter()
            .map(|points| points.nrows())
            .max()
            .unwrap_or(0)
            .min(options.maximum_padding);
        // Padding is optional. Choose the largest prefix whose fresh local fillers fit the proposal cap.
        while low < high {
            let trial = low + (high - low).div_ceil(2);
            let missing: Vec<usize> = local_padding
                .iter()
                .map(|points| trial.saturating_sub(points.nrows()))
                .collect();
            let total = missing
                .iter()
                .try_fold(0usize, |sum, &value| sum.checked_add(value));
            let work_ok = total.is_some_and(|extra| {
                options
                    .maximum_evaluations
                    .is_none_or(|cap| extra <= cap.saturating_sub(result.attempted_count))
            });
            let component_work_ok =
                individual
                    .maximum_evaluations_per_component
                    .is_none_or(|cap| {
                        local_work.iter().zip(&missing).all(|(used, extra)| {
                            used.checked_add(*extra).is_some_and(|work| work <= cap)
                        })
                    });
            if work_ok && component_work_ok {
                low = trial;
            } else {
                high = trial - 1;
            }
        }
        // Uncovered columns of a partial layout stay NaN. A complete layout writes every column.
        result.padding_samples = Array2::from_elem((low, layout.dimension), f64::NAN);
        for (component, rejected) in local_padding.iter().enumerate() {
            let retained = rejected.nrows().min(low);
            let missing = low - retained;
            let filler_box = if individual.sample_design_space {
                regions[component].bounds()
            } else {
                regions[component].sampling_box()
            };
            let filler = draw_proposals(filler_box, missing, rng, base_sampler.as_deref_mut())?;
            result.attempted_count += missing;
            result.batches += usize::from(missing > 0);
            for (j, &column) in layout.indices[component].iter().enumerate() {
                for i in 0..retained {
                    result.padding_samples[[i, column]] = rejected[[i, j]];
                }
                for i in 0..missing {
                    result.padding_samples[[i + retained, column]] = filler[[i, j]];
                }
            }
        }
    }
    if local_samples.len() == regions.len() {
        let rows = local_samples
            .iter()
            .map(|points| points.nrows())
            .min()
            .unwrap_or(0);
        // Uncovered columns of a partial layout stay NaN. A complete layout writes every column.
        result.samples = Array2::from_elem((rows, layout.dimension), f64::NAN);
        for (component, points) in local_samples.iter().enumerate() {
            for (j, &column) in layout.indices[component].iter().enumerate() {
                for i in 0..rows {
                    result.samples[[i, column]] = points[[i, j]];
                }
            }
        }
    }
    if let Some(history) = &mut result.history {
        history.push(designopt_regions::RegionSamplingRecord {
            accepted: result.samples.nrows(),
            proposals: result.attempted_count,
            batches: result.batches,
        });
    }
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

/// Rejection-sample one component region in a chosen proposal box, optionally through a custom base sampler.
///
/// `proposal` is the `bounds` or the `sampling_box` of the region, and `options` holds the local proposal cap of
/// this component. The rules are those of `designopt_regions::sample_rejection`. Each batch holds `min(count, maximum_refill_batch_size, remaining
/// proposals)` rows, or the `need_sized_batch` rows with `adaptive_batch_size` after an accepted row. Rows after the
/// last needed accepted row are unused; rejected rows before it become padding up to `maximum_padding`.
/// At `maximum_batches` or the proposal cap, the result holds no rows, the limit in `termination`, and the
/// attempted work. Errors: a dynamic region without the rejection-sampling capability (unavailable geometry), a zero batch size,
/// base sampler errors and invalid output, and membership errors.
fn sample_component_rejection(
    region: &Region,
    proposal: &DesignBox,
    count: usize,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
    mut base_sampler: Option<&mut (dyn BoxSampler + '_)>,
) -> Result<RegionSamplingResult> {
    if region
        .as_dynamic()
        .is_some_and(|dynamic| !dynamic.capabilities().rejection_sampling)
    {
        return Err(region_error(RegionError::GeometryUnavailable {
            status: GeometryStatus::CapabilityUnavailable,
            message: "dynamic region does not declare proposal-restricted rejection sampling"
                .into(),
        }));
    }
    if options.maximum_refill_batch_size == Some(0) {
        return Err(DesignOptError::InvalidInput(
            "sampling maximum_refill_batch_size must be positive".into(),
        ));
    }
    let start = Instant::now();
    let dimension = region.bounds().dimension();
    let mut samples = Vec::new();
    let mut padding = Vec::new();
    let mut accepted = 0;
    let mut proposals = 0usize;
    let mut batches = 0usize;
    let mut history = options.retain_history.then(Vec::new);
    let mut termination = RegionSamplingTermination::Complete;
    while accepted < count {
        if options.maximum_batches.is_some_and(|cap| batches >= cap) {
            termination = RegionSamplingTermination::BatchLimit;
            break;
        }
        if options
            .maximum_evaluations
            .is_some_and(|cap| proposals >= cap)
        {
            termination = RegionSamplingTermination::ProposalLimit;
            break;
        }
        let remaining = options
            .maximum_evaluations
            .map_or(usize::MAX, |cap| cap - proposals);
        let full_batch = options
            .maximum_refill_batch_size
            .unwrap_or(count)
            .min(count);
        let batch_count = if options.adaptive_batch_size && accepted > 0 {
            designopt_core::need_sized_batch(count - accepted, proposals, accepted, full_batch)
        } else {
            full_batch
        }
        .min(remaining);
        let points = draw_proposals(proposal, batch_count, rng, base_sampler.as_deref_mut())?;
        let labels = region.inside_labels(points.view()).map_err(region_error)?;
        proposals = proposals.checked_add(batch_count).ok_or_else(|| {
            DesignOptError::InvalidInput("sampler work counter overflowed".into())
        })?;
        batches += 1;
        for (i, row) in points.rows().into_iter().enumerate() {
            if accepted == count {
                break;
            }
            if labels[i] {
                samples.extend(row.iter().copied());
                accepted += 1;
            } else if padding.len() / dimension < options.maximum_padding {
                padding.extend(row.iter().copied());
            }
        }
        if let Some(history) = &mut history {
            history.push(designopt_regions::RegionSamplingRecord {
                accepted,
                proposals,
                batches,
            });
        }
    }
    let complete = termination == RegionSamplingTermination::Complete;
    let rows = |values: Vec<f64>| {
        let values = if complete { values } else { Vec::new() };
        Array2::from_shape_vec((values.len() / dimension, dimension), values)
            .map_err(|error| DesignOptError::InvalidInput(error.to_string()))
    };
    Ok(RegionSamplingResult {
        samples: rows(samples)?,
        padding_samples: rows(padding)?,
        requested: count,
        attempted_count: proposals,
        batches,
        direction_draws: 0,
        termination,
        history,
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// Draw `count` proposal rows in `proposal` with the base sampler, or uniformly without one.
///
/// The output is a `(count, box width)` matrix. The uniform draw is `designopt_core::sample_box` and needs no check.
/// Errors: a base sampler error, and `InvalidInput` for sampler output with another shape, nonfinite values, or a
/// row outside the box (the faces belong to the box).
fn draw_proposals(
    proposal: &DesignBox,
    count: usize,
    rng: &mut impl Rng,
    base_sampler: Option<&mut (dyn BoxSampler + '_)>,
) -> Result<Array2<f64>> {
    let Some(sampler) = base_sampler else {
        return sample_box(proposal, count, rng);
    };
    let points = sampler.sample(proposal, count, rng)?;
    if points.dim() != (count, proposal.dimension()) || points.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "sampler must return finite samples with the requested shape".into(),
        ));
    }
    if proposal
        .contains(points.view())?
        .iter()
        .any(|inside| !inside)
    {
        return Err(DesignOptError::InvalidInput(
            "sampler samples must lie within the proposal box".into(),
        ));
    }
    Ok(points)
}

/// Choices of the joint product sampler that are not shared work caps.
///
/// The work caps stay in `RegionSamplingOptions`. A custom base sampler is the `base_sampler` argument of
/// [`sample_all_feasible_with`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct JointSamplingOptions {
    /// Propose in the outer `bounds` of each region instead of its `sampling_box`. Default `false`.
    /// Membership still decides acceptance; the larger box lowers the acceptance rate.
    pub sample_design_space: bool,
}

/// Rejection-sample complete designs that lie inside every component region, with the default choices.
///
/// This is [`sample_all_feasible_with`] with `JointSamplingOptions::default()` and no base sampler.
///
/// # Errors
///
/// The errors of [`sample_all_feasible_with`].
pub fn sample_all_feasible(
    regions: &[Region],
    layout: &ComponentLayout,
    count: usize,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
) -> Result<RegionSamplingResult> {
    sample_all_feasible_with(
        regions,
        layout,
        count,
        rng,
        options,
        &JointSamplingOptions::default(),
        None,
    )
}

/// Rejection-sample complete designs that lie inside every component region (the joint product sampler).
///
/// This is rejection sampling. With independent uniform proposals, the accepted designs are independent and
/// uniform in the product of the component regions within the proposal box. The acceptance rate is the
/// product of the component acceptance rates, so this sampler needs more proposals than
/// [`sample_individual_feasible`], which fills each component separately. Its designs are joint draws, so it
/// serves as an independent validation sampler of the product. "Feasible" means inside every component region:
/// no requirement is evaluated, so the sampler says nothing about good or valid designs.
///
/// The proposal box places the `sampling_box` of each component (its `bounds` with `sample_design_space`) at
/// its layout columns. Each batch draws complete designs in this box and accepts a design only when every
/// region accepts it. A batch holds `min(missing, maximum_refill_batch_size, remaining proposals / k)` designs,
/// with `k` the component count. With `adaptive_batch_size`, a batch after an accepted design holds
/// `need_sized_batch(missing, proposed, accepted, min(count, maximum_refill_batch_size))` designs, then the
/// proposal cap applies. The kept rows end at the last needed accepted design; rejected designs before it become
/// padding, in stream order, up to `maximum_padding`. A `base_sampler` draws the batches instead of the uniform
/// sampler.
///
/// Each proposed design costs `k` membership tests, so `attempted_count = k * proposed designs`, and each draw
/// is one batch. `direction_draws` is 0. With `retain_history`, one `RegionSamplingRecord` follows each batch.
/// At `maximum_batches`, or when the proposal cap admits no further design, the result holds the limit in
/// `termination` (`BatchLimit` or `ProposalLimit`), the attempted work and batches, and no sample or padding row.
/// A partial sample is never `Complete`. A request with `count * k > maximum_evaluations` can never fill, so it
/// returns `ProposalLimit` at once with zero work.
///
/// # Errors
///
/// - `InvalidInput` for a region count or width that differs from the layout, a partial layout,
///   `maximum_refill_batch_size == Some(0)`, and base sampler output with another shape than
///   `(n, layout.dimension())`, nonfinite values, or a row outside the proposal box.
/// - `Numerical` with the status `CapabilityUnavailable`, before any proposal, for a dynamic region without
///   the `rejection_sampling` capability.
/// - Every base sampler error and region membership error.
///
/// Component SSO can use this sampler through `ComponentSsoCallbacks::sampler` with a closure. Component SSO checks
/// that the padding lies inside the combined sampling boxes, so keep `sample_design_space` false there when the run
/// requests padding:
///
/// ```
/// use designopt_regions::{Region, RegionSamplingOptions, RegionSamplingResult};
/// use designopt_sso::components::{
///     ComponentLayout, ComponentSsoCallbacks, JointSamplingOptions, sample_all_feasible_with,
/// };
/// use rand::RngCore;
///
/// let mut joint = |regions: &[Region],
///                  layout: &ComponentLayout,
///                  count: usize,
///                  mut rng: &mut dyn RngCore,
///                  controls: &RegionSamplingOptions|
///  -> designopt_core::Result<RegionSamplingResult> {
///     let choices = JointSamplingOptions { sample_design_space: false };
///     sample_all_feasible_with(regions, layout, count, &mut rng, controls, &choices, None)
/// };
/// let callbacks = ComponentSsoCallbacks {
///     sampler: Some(&mut joint),
///     ..Default::default()
/// };
/// # drop(callbacks);
/// ```
pub fn sample_all_feasible_with(
    regions: &[Region],
    layout: &ComponentLayout,
    count: usize,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
    joint: &JointSamplingOptions,
    mut base_sampler: Option<&mut dyn BoxSampler>,
) -> Result<RegionSamplingResult> {
    validate_region_widths(regions, layout, None)?;
    if !layout.require_complete() {
        return Err(DesignOptError::InvalidInput(
            "all-feasible sampling requires a complete component partition".into(),
        ));
    }
    // Uniform proposals are valid for a dynamic region only when its provider permits them,
    // as in `sample_component_rejection`.
    if regions.iter().any(|region| {
        region
            .as_dynamic()
            .is_some_and(|dynamic| !dynamic.capabilities().rejection_sampling)
    }) {
        return Err(region_error(RegionError::GeometryUnavailable {
            status: GeometryStatus::CapabilityUnavailable,
            message: "dynamic region does not declare proposal-restricted rejection sampling"
                .into(),
        }));
    }
    if options.maximum_refill_batch_size == Some(0) {
        return Err(DesignOptError::InvalidInput(
            "sampling maximum_refill_batch_size must be positive".into(),
        ));
    }
    let start = Instant::now();
    let dimension = layout.dimension;
    let components = regions.len();
    let mut result = RegionSamplingResult {
        samples: Array2::zeros((0, dimension)),
        padding_samples: Array2::zeros((0, dimension)),
        requested: count,
        attempted_count: 0,
        batches: 0,
        direction_draws: 0,
        termination: RegionSamplingTermination::Complete,
        history: options.retain_history.then(Vec::new),
        elapsed_seconds: 0.0,
    };
    let minimum = count
        .checked_mul(components)
        .ok_or_else(|| DesignOptError::InvalidInput("minimum sampling work overflowed".into()))?;
    if options.maximum_evaluations.is_some_and(|cap| minimum > cap) {
        result.termination = RegionSamplingTermination::ProposalLimit;
        result.elapsed_seconds = start.elapsed().as_secs_f64();
        return Ok(result);
    }
    count.checked_mul(dimension).ok_or_else(|| {
        DesignOptError::InvalidInput("sample matrix exceeds addressable memory".into())
    })?;
    let mut lower = Array1::zeros(dimension);
    let mut upper = Array1::zeros(dimension);
    for (region, indices) in regions.iter().zip(&layout.indices) {
        let local = if joint.sample_design_space {
            region.bounds()
        } else {
            region.sampling_box()
        };
        for (j, &column) in indices.iter().enumerate() {
            lower[column] = local.lower()[j];
            upper[column] = local.upper()[j];
        }
    }
    let proposal = DesignBox::new(lower, upper)?;
    // The first batch and the largest batch of the adaptive rule: the refill cap, at most the count.
    let full_batch = options
        .maximum_refill_batch_size
        .unwrap_or(count)
        .min(count);
    let mut samples = Vec::new();
    let mut padding = Vec::new();
    let mut accepted = 0;
    let mut designs = 0usize;
    while accepted < count {
        if options
            .maximum_batches
            .is_some_and(|cap| result.batches >= cap)
        {
            result.termination = RegionSamplingTermination::BatchLimit;
            break;
        }
        let missing = count - accepted;
        let mut batch_count = if options.adaptive_batch_size && accepted > 0 {
            designopt_core::need_sized_batch(missing, designs, accepted, full_batch)
        } else {
            missing.min(full_batch)
        };
        if let Some(cap) = options.maximum_evaluations {
            // One design costs one membership test in each of the k component regions.
            batch_count = batch_count.min((cap - result.attempted_count) / components);
        }
        if batch_count == 0 {
            result.termination = RegionSamplingTermination::ProposalLimit;
            break;
        }
        let points = draw_proposals(&proposal, batch_count, rng, base_sampler.as_deref_mut())?;
        let mut inside = Array1::from_elem(batch_count, true);
        for (region, indices) in regions.iter().zip(&layout.indices) {
            let labels = region
                .inside_labels(points.select(Axis(1), indices).view())
                .map_err(region_error)?;
            inside.zip_mut_with(&labels, |joint_label, &label| *joint_label &= label);
        }
        designs += batch_count;
        result.attempted_count = batch_count
            .checked_mul(components)
            .and_then(|tests| result.attempted_count.checked_add(tests))
            .ok_or_else(|| {
                DesignOptError::InvalidInput("sampler work counter overflowed".into())
            })?;
        result.batches += 1;
        for (i, row) in points.rows().into_iter().enumerate() {
            if accepted == count {
                break;
            }
            if inside[i] {
                samples.extend(row.iter().copied());
                accepted += 1;
            } else if padding.len() / dimension < options.maximum_padding {
                padding.extend(row.iter().copied());
            }
        }
        if let Some(history) = &mut result.history {
            history.push(designopt_regions::RegionSamplingRecord {
                accepted,
                proposals: result.attempted_count,
                batches: result.batches,
            });
        }
    }
    if result.termination == RegionSamplingTermination::Complete {
        let rows = |values: Vec<f64>| {
            Array2::from_shape_vec((values.len() / dimension, dimension), values)
                .map_err(|error| DesignOptError::InvalidInput(error.to_string()))
        };
        result.samples = rows(samples)?;
        result.padding_samples = rows(padding)?;
    }
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

/// How shape rows complete the coordinates of the other components.
///
/// A shape row is an unevaluated full design built from the retained boundary evidence of one component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentShapeType {
    /// Share rows within inside/outside evidence groups and fill missing local coordinates uniformly from envelopes.
    Simple,
    /// Insert each component's boundary coordinates into independently feasible full-design complement rows.
    Advanced,
}

/// Assemble finite full-design shape rows from retained component boundary evidence.
///
/// Shape rows receive no model evaluations. `Simple` groups inside and outside shape evidence separately;
/// it uses the largest local row count per group and fills absent coordinates from proposal boxes.
/// `Advanced` draws feasible full designs, then inserts the boundary coordinates of one component per block.
/// Its complements remain region-feasible; inserted outside evidence can make the full row outside.
/// Counts include uniform local fillers and feasible-complement proposals. A reached limit returns incomplete
/// output, not an error.
///
/// # Errors
///
/// `InvalidInput` for a partial layout or regions that do not match the layout, and the sampling and region
/// errors of the complements.
pub fn sample_component_shapes(
    regions: &[Region],
    layout: &ComponentLayout,
    shape_type: ComponentShapeType,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
) -> Result<RegionSamplingResult> {
    sample_component_shapes_with_sampler(regions, layout, shape_type, rng, options, &mut None)
}

/// Run [`sample_component_shapes`] with checked custom feasible complements.
///
/// All counts include complement sampling. The proposal cap applies across every component block. The batch
/// cap applies per component in each block.
///
/// # Errors
///
/// The errors of [`sample_component_shapes`], every error of the custom sampler, and the input errors of the
/// checks of its returned rows and work counts.
pub fn sample_component_shapes_with_sampler(
    regions: &[Region],
    layout: &ComponentLayout,
    shape_type: ComponentShapeType,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
    sampler: &mut Option<&mut dyn ComponentSampler>,
) -> Result<RegionSamplingResult> {
    validate_regions(regions, layout, None)?;
    let start = Instant::now();
    // Simple reads the inside and the outside shape rows. Advanced reads all shape rows.
    let selection: &[Option<bool>] = if shape_type == ComponentShapeType::Simple {
        &[Some(true), Some(false)]
    } else {
        &[None]
    };
    let groups = shape_evidence(regions, selection)?;
    let boundary = &groups[0];
    let requested = if shape_type == ComponentShapeType::Simple {
        groups
            .iter()
            .map(|group| group.iter().map(|points| points.nrows()).max().unwrap_or(0))
            .sum()
    } else {
        boundary.iter().map(|points| points.nrows()).sum()
    };
    let mut result = RegionSamplingResult {
        samples: Array2::zeros((0, layout.dimension)),
        padding_samples: Array2::zeros((0, layout.dimension)),
        requested,
        attempted_count: 0,
        batches: 0,
        direction_draws: 0,
        termination: RegionSamplingTermination::Complete,
        history: None,
        elapsed_seconds: 0.0,
    };
    if shape_type == ComponentShapeType::Simple {
        let work: usize = groups
            .iter()
            .map(|group| {
                let count = group.iter().map(|points| points.nrows()).max().unwrap_or(0);
                group
                    .iter()
                    .map(|points| count - points.nrows())
                    .sum::<usize>()
            })
            .sum();
        let batches = groups
            .iter()
            .map(|group| {
                let count = group.iter().map(|points| points.nrows()).max().unwrap_or(0);
                group.iter().filter(|points| points.nrows() < count).count()
            })
            .sum();
        if options.maximum_evaluations.is_some_and(|cap| work > cap) {
            result.termination = RegionSamplingTermination::ProposalLimit;
            return Ok(result);
        }
        for group in groups {
            let count = group.iter().map(|points| points.nrows()).max().unwrap_or(0);
            let mut rows = Array2::zeros((count, layout.dimension));
            for (component, points) in group.iter().enumerate() {
                let missing = count - points.nrows();
                let filler = sample_box(regions[component].sampling_box(), missing, rng)?;
                for (j, &column) in layout.indices[component].iter().enumerate() {
                    for i in 0..points.nrows() {
                        rows[[i, column]] = points[[i, j]];
                    }
                    for i in 0..missing {
                        rows[[i + points.nrows(), column]] = filler[[i, j]];
                    }
                }
            }
            result.samples = append_rows(&result.samples, rows.view())?;
        }
        result.attempted_count = work;
        result.batches = batches;
    } else if sampler.is_none()
        && options.maximum_evaluations.is_none()
        && options.maximum_batches.is_none()
        && regions
            .iter()
            .all(|region| !matches!(region, Region::Dynamic(_)))
    {
        // Independent native complements can be drawn together. A component needs draws
        // only when at least one other component contributes shape rows.
        // Capped and custom sampling keeps its observable per-component call schedule.
        let nonempty = boundary.iter().filter(|points| points.nrows() > 0).count();
        let selected: Vec<usize> = boundary
            .iter()
            .enumerate()
            .filter(|(_, points)| nonempty > usize::from(points.nrows() > 0))
            .map(|(component, _)| component)
            .collect();
        result.samples = Array2::zeros((requested, layout.dimension));
        if !selected.is_empty() {
            let mut offset = 0usize;
            let mut local_indices = Vec::new();
            let mut full_columns = Vec::new();
            for &component in &selected {
                let width = layout.indices[component].len();
                local_indices.push((offset..offset + width).collect());
                full_columns.extend_from_slice(&layout.indices[component]);
                offset += width;
            }
            let local_layout = ComponentLayout::new(local_indices, offset)?;
            let local_regions: Vec<Region> = selected.iter().map(|&i| regions[i].clone()).collect();
            let controls = RegionSamplingOptions {
                maximum_padding: 0,
                ..options.clone()
            };
            let contexts = sample_individual_feasible(
                &local_regions,
                &local_layout,
                requested,
                rng,
                &controls,
            )?;
            result.attempted_count = contexts.attempted_count;
            result.batches = contexts.batches;
            result.direction_draws = contexts.direction_draws;
            result.termination = contexts.termination;
            if result.termination != RegionSamplingTermination::Complete {
                result.samples = Array2::zeros((0, layout.dimension));
                result.elapsed_seconds = start.elapsed().as_secs_f64();
                return Ok(result);
            }
            for (local_column, &full_column) in full_columns.iter().enumerate() {
                result
                    .samples
                    .column_mut(full_column)
                    .assign(&contexts.samples.column(local_column));
            }
        }
        let mut offset = 0usize;
        for (component, points) in boundary.iter().enumerate() {
            for (local_column, &full_column) in layout.indices[component].iter().enumerate() {
                for row in 0..points.nrows() {
                    result.samples[[offset + row, full_column]] = points[[row, local_column]];
                }
            }
            offset += points.nrows();
        }
    } else {
        for (component, points) in boundary.iter().enumerate() {
            if points.nrows() == 0 {
                continue;
            }
            let controls = RegionSamplingOptions {
                maximum_padding: 0,
                maximum_evaluations: options
                    .maximum_evaluations
                    .map(|cap| cap.saturating_sub(result.attempted_count)),
                ..options.clone()
            };
            let mut complements = sample_components_checked(
                regions,
                layout,
                points.nrows(),
                rng,
                &controls,
                sampler,
            )?;
            result.attempted_count += complements.attempted_count;
            result.batches += complements.batches;
            if complements.termination != RegionSamplingTermination::Complete {
                result.termination = complements.termination;
                result.elapsed_seconds = start.elapsed().as_secs_f64();
                return Ok(result);
            }
            for (j, &column) in layout.indices[component].iter().enumerate() {
                for i in 0..points.nrows() {
                    complements.samples[[i, column]] = points[[i, j]];
                }
            }
            result.samples = append_rows(&result.samples, complements.samples.view())?;
        }
    }
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

/// Aligned trimming evidence. Synthetic shape and padding rows stay marked apart from evaluated model evidence.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentTrimData {
    /// Finite full-design rows, including any reused or synthetic rows.
    pub samples: Array2<f64>,
    /// Requirement acceptability labels. Synthetic rows use true without claiming model evaluation.
    pub acceptable: Array1<bool>,
    /// Usefulness labels. Padding uses false; shape usefulness follows its explicit phase policy.
    pub useful: Array1<bool>,
    /// Aligned ranking scores. Shape rows use zero; padding rows use -1.
    pub score: Array1<f64>,
    /// True for synthetic shape or padding rows. They never protect leanness or request leanness removal.
    pub is_auxiliary: Array1<bool>,
}

/// Result of [`make_components_lean`].
#[derive(Debug, Clone, Serialize)]
pub struct ComponentLeannessResult {
    /// Valid selected native regions, each obtained from actual checked geometric cuts or refits.
    pub candidate_regions: Vec<Region>,
    /// Actual final full-product membership for the supplied evidence rows.
    pub is_inside: Array1<bool>,
    /// Initially retained evaluated acceptable/useful rows protected by every applied cut.
    pub protected_rows: usize,
    /// Non-useful evaluated rows still inside the final product.
    pub residual_removals: usize,
    /// Actual individual and combined region constructions. Exact masks need no trial.
    pub candidates_evaluated: usize,
    /// Number of accepted defining cuts, including descriptions later made redundant by another cut.
    pub cuts_applied: usize,
    /// Proposals dropped because their trial geometry was unavailable.
    pub unavailable_trials: usize,
    /// Proposals whose hull membership came from a `fast_trial_membership` shortcut without the full update.
    /// A positive count with `search_complete=true` states that the completion relies on the shortcuts.
    pub shortcut_trials: usize,
    /// Proposals rejected because their hull trial's inside rows cannot span a full-dimensional hull.
    /// Their geometry has zero measure. They are not unavailable trials, and they keep the search complete.
    /// A box or hull proposal that repeats the removal mask of an earlier proposal for the same target and
    /// component runs no trial, so it adds to no count: trial, shortcut, unavailable, rank-deficient, or applied cut.
    pub rank_deficient_trials: usize,
    /// Combined updates that ran after the last exclusion: one per planar or corner component with accepted cuts,
    /// in component order, including an update whose check failed. The first failed check stops these updates.
    /// After a fallback, the count holds the updates of the discarded pass.
    pub combined_updates: usize,
    /// Per-removal updates that ran at an exclusion: one per exclusion and component whose safe proposals were
    /// combined, whatever the outcome of that update. The application of the first safe proposal after a failed
    /// combination adds nothing. Every box and hull exclusion counts, and every planar or corner exclusion when
    /// leanness does not combine their cuts. After a fallback, the count holds the discarded and the repeated pass.
    pub per_removal_updates: usize,
    /// 1 when a combined update was unavailable or failed its containment check, so leanness repeated the
    /// exclusions with one update per exclusion and returned that result; otherwise 0. After a fallback,
    /// `candidates_evaluated`, `combined_updates`, and `per_removal_updates` state the work of the whole call; the
    /// regions, the shortcut, rank-deficient, and unavailable trial counts, the applied cuts, and the search
    /// completion come from the repeated pass only.
    pub combined_update_fallbacks: usize,
    /// False when a proposal was dropped, or when the leaner regions could not be measured.
    /// A rejected rank-deficient proposal is not a dropped proposal.
    pub search_complete: bool,
    /// Ordinary completion, work limit, or unavailable geometry.
    pub status: ComponentTrimStatus,
    /// First unavailable geometric calculation, if any.
    pub geometry_status: Option<GeometryStatus>,
    /// Product of final component measures. None means this measure was unavailable.
    pub measure: Option<f64>,
    /// Optional applied-cut history. These records protect evaluated rows only.
    pub diagnostics: Option<Vec<ComponentCutRecord>>,
    /// Complete leanness duration in seconds.
    pub elapsed_seconds: f64,
    /// A geometry work limit (status `WorkLimit`) made this leanness incomplete. `status` and `geometry_status` keep
    /// only the priority and the first status, so unavailable geometry can hide the work limit there. The component
    /// run reads this fact for `SsoOperationSummary::trimming_search_incomplete`. It is crate state, not serialized.
    #[serde(skip)]
    pub(crate) work_limit_reached: bool,
}

/// Remove non-useful evaluated rows while every protected row stays inside every component.
///
/// Leanness shrinks the regions where no evaluated row supports them. It protects every evaluated viable row
/// that is initially inside the product. Auxiliary shape and padding rows are neither protected nor requested
/// for removal. The guarantee covers the supplied protected rows; it does not certify unsampled performance.
///
/// The steps are:
///
/// 1. Refresh each region with the rows, so that the trials and the output start from the same regions.
/// 2. Offer the non-useful targets, in the order of `options.leanness_order`, to every component.
/// 3. Judge a proposal safe by its final-update membership: a mask, a box or hull helper, or a `trial=false`
///    update gives it. Combine all safe proposals that remove an unprotected row in one update. If the
///    combination loses a protected row, keeps the target, or is unavailable, use the first safe proposal.
/// 4. Keep the update that measured a proposal. A mask or a helper membership must match its update.
///
/// A rank-deficient hull update is rejected, counted in `rank_deficient_trials`, and keeps the search complete
/// (see [`crate::component_strategies`]). Other unavailable proposal updates are dropped, counted in
/// `unavailable_trials`, and make the search incomplete. A box or hull trial depends only on the retained
/// labels, so a proposal that repeats an earlier removal mask of the same target and component is skipped.
///
/// With `options.defer_leanness_updates`, a planar region and a corner region with zero detach tolerance take
/// their memberships from the exact proposal masks and apply all accepted cuts in one combined update after the
/// last exclusion. The region of a set of cuts is the envelope intersected with the side that each cut keeps,
/// so this update gives the region of the last per-exclusion update whenever each per-exclusion update is
/// available. A check requires that the combined update is available and keeps exactly the rows that the masks
/// keep. A failed check repeats the exclusions with one update per exclusion (`combined_update_fallbacks = 1`).
///
/// # Errors
///
/// - `InvalidInput` for a partial layout, regions that do not match the layout, invalid or misaligned trimming
///   data, invalid planar or corner options, and `leanness_order` `ScoreAscendingThenDescending`.
/// - `Numerical` when the evidence refresh is unavailable, and when a mask or helper membership does not match
///   its update.
/// - Every provider error of a dynamic region, unchanged.
pub fn make_components_lean(
    regions: &[Region],
    layout: &ComponentLayout,
    data: &ComponentTrimData,
    options: &ComponentTrimmingOptions,
) -> Result<ComponentLeannessResult> {
    make_components_lean_with_ordering(
        regions,
        layout,
        data,
        options,
        &mut ChaCha8Rng::seed_from_u64(0),
        None,
    )
}

/// One usable leanness proposal: its cut, its labels, and its actual membership among the rows.
struct LeannessTrial {
    cut: RegionCut,
    labels: Array1<bool>,
    membership: Array1<bool>,
    /// The final update that gave the membership. `None` means that a mask or a helper gave it, so a later update must confirm it.
    applied: Option<Region>,
}

/// Run [`make_components_lean`] with a checked custom exclusion order, or with `options.leanness_order`.
///
/// `ordering` takes precedence and must return one complete local permutation, because leanness takes one
/// order. An empty selection requests no removal. The `Random` leanness order draws from `rng`;
/// [`make_components_lean`] passes a fixed seed-0 generator. The score orders draw nothing.
///
/// # Errors
///
/// The errors of [`make_components_lean`], and `InvalidInput` when `ordering` returns other than one complete
/// permutation.
pub fn make_components_lean_with_ordering(
    regions: &[Region],
    layout: &ComponentLayout,
    data: &ComponentTrimData,
    options: &ComponentTrimmingOptions,
    rng: &mut impl Rng,
    ordering: Option<&mut dyn BoxOrdering>,
) -> Result<ComponentLeannessResult> {
    validate_regions(regions, layout, None)?;
    validate_trim_data(data, layout.dimension)?;
    options.planar.validate().map_err(region_error)?;
    options.corner.validate().map_err(region_error)?;
    crate::models::validate_leanness_order(options.leanness_order)?;
    let start = Instant::now();
    let rows = data.samples.nrows();
    // A region without a first envelope keeps its box: the rows attach as evidence, and no refit happens.
    let regions = regions
        .iter()
        .enumerate()
        .map(|(component, region)| {
            if region.needs_initial_evidence() {
                let local = data.samples.select(Axis(1), &layout.indices[component]);
                region.with_evidence(local.view()).map_err(region_error)
            } else {
                Ok(region.clone())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let regions = regions.as_slice();
    let membership =
        component_membership(regions, layout, data.samples.view()).map_err(region_error)?;
    let mut tracker = crate::component_strategies::Tracker::new(options);
    let keep_labels = Array1::from_shape_fn(rows, |i| {
        data.acceptable[i] && data.useful[i] && !data.is_auxiliary[i]
    });
    let refresh_input = crate::component_strategies::ComponentTrimmingInput {
        regions,
        layout,
        samples: data.samples.view(),
        acceptable: keep_labels.view(),
        useful: keep_labels.view(),
        scores: data.score.view(),
        protected: None,
    };
    let starting = crate::component_strategies::refresh_evidence(
        regions,
        refresh_input,
        &membership,
        &mut tracker,
    )
    .map_err(|error| match error {
        crate::component_strategies::ComponentStrategyError::Callback(error) => error,
        crate::component_strategies::ComponentStrategyError::GeometryUnavailable(status) => {
            DesignOptError::Numerical(format!("leanness refresh unavailable: {status:?}"))
        }
    })?;
    let initial_inside = intersect_membership(&membership, rows);
    let protected = Array1::from_shape_fn(rows, |i| initial_inside[i] && keep_labels[i]);
    let remove = Array1::from_shape_fn(rows, |i| !data.useful[i] && !data.is_auxiliary[i]);
    let orders = trimming_order_with(
        remove.view(),
        data.score.view(),
        options.leanness_order,
        rng,
        ordering,
    )?;
    if orders.len() > 1 {
        return Err(DesignOptError::InvalidInput(
            "a leanness ordering must return one order".into(),
        ));
    }
    let order = orders.into_iter().next().unwrap_or_default();
    // Every complete exclusion sequence sets the final regions, so the template holds none.
    let template = ComponentLeannessResult {
        candidate_regions: Vec::new(),
        is_inside: initial_inside,
        protected_rows: protected.iter().filter(|v| **v).count(),
        residual_removals: 0,
        candidates_evaluated: 0,
        cuts_applied: 0,
        unavailable_trials: 0,
        shortcut_trials: 0,
        rank_deficient_trials: 0,
        combined_updates: 0,
        per_removal_updates: 0,
        combined_update_fallbacks: 0,
        search_complete: true,
        status: ComponentTrimStatus::Complete,
        geometry_status: None,
        measure: None,
        diagnostics: options.retain_diagnostics.then(Vec::new),
        elapsed_seconds: 0.0,
        work_limit_reached: false,
    };
    let local_points: Vec<Array2<f64>> = layout
        .indices
        .iter()
        .map(|indices| data.samples.select(Axis(1), indices))
        .collect();
    let setup = LeannessSetup {
        local_points: &local_points,
        data,
        options,
        starting: &starting,
        membership: &membership,
        protected: &protected,
        remove: &remove,
        keep_labels: &keep_labels,
        template: &template,
    };
    // The combined update is opt-in. Retained cut diagnostics need the measure after each exclusion, so they
    // keep one update per exclusion.
    let combine = options.defer_leanness_updates
        && !options.retain_diagnostics
        && starting.iter().any(Region::has_exact_proposal_masks);
    let (mut result, combined_ok) = run_leanness_exclusions(&setup, &order, combine)?;
    if !combined_ok {
        // The failed attempt built real regions and ran real updates, so its work counts stay in the totals:
        // constructions, combined updates (the failed one included), and per-removal updates. Every other field,
        // the regions and the trial and search signals, comes from the repeated pass.
        let discarded = result;
        (result, _) = run_leanness_exclusions(&setup, &order, false)?;
        result.candidates_evaluated += discarded.candidates_evaluated;
        result.combined_updates += discarded.combined_updates;
        result.per_removal_updates += discarded.per_removal_updates;
        result.combined_update_fallbacks = 1;
    }
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

/// Totals of the leanness update counts across the leanness calls of one run. None until leanness runs.
#[derive(Default)]
struct LeannessUpdateTotals {
    combined: Option<usize>,
    per_removal: Option<usize>,
    fallbacks: Option<usize>,
}

impl LeannessUpdateTotals {
    /// Add the update counts of one leanness call.
    fn add(&mut self, lean: &ComponentLeannessResult) {
        *self.combined.get_or_insert(0) += lean.combined_updates;
        *self.per_removal.get_or_insert(0) += lean.per_removal_updates;
        *self.fallbacks.get_or_insert(0) += lean.combined_update_fallbacks;
    }
}

/// Shared inputs of one leanness exclusion sequence, which can run twice: combined, then per exclusion.
struct LeannessSetup<'a> {
    /// Local coordinates of every row, one matrix per component. The rows do not change during leanness.
    local_points: &'a [Array2<f64>],
    data: &'a ComponentTrimData,
    options: &'a ComponentTrimmingOptions,
    /// Refreshed starting regions. Exact-mask components apply their accepted cuts to these regions.
    starting: &'a [Region],
    /// Starting component membership of every row.
    membership: &'a [Array1<bool>],
    protected: &'a Array1<bool>,
    remove: &'a Array1<bool>,
    keep_labels: &'a Array1<bool>,
    /// Result fields before any exclusion.
    template: &'a ComponentLeannessResult,
}

/// Run the leanness exclusions in `order` and return the result with `true`, or the partial result with
/// `false` when a combined update was unavailable or failed its containment check.
/// With `combine_exact` false, every accepted exclusion applies its update at once.
fn run_leanness_exclusions(
    setup: &LeannessSetup<'_>,
    order: &[usize],
    combine_exact: bool,
) -> Result<(ComponentLeannessResult, bool)> {
    let LeannessSetup {
        local_points,
        data,
        options,
        starting,
        protected,
        remove,
        keep_labels,
        ..
    } = *setup;
    let rows = data.samples.nrows();
    let mut membership = setup.membership.to_vec();
    let mut current = starting.to_vec();
    let mut accepted_cuts: Vec<Vec<RegionCut>> = vec![Vec::new(); current.len()];
    let mut pending = vec![false; current.len()];
    let mut result = setup.template.clone();
    for &target in order {
        if !result.is_inside[target] {
            continue;
        }
        for component in 0..current.len() {
            if !membership[component][target] {
                continue;
            }
            let local_all = &local_points[component];
            let indices: Vec<usize> = (0..rows).filter(|&i| membership[component][i]).collect();
            let position = indices.iter().position(|&i| i == target).ok_or_else(|| {
                DesignOptError::Numerical("leanness target lost local alignment".into())
            })?;
            let local = local_all.select(Axis(0), &indices);
            let keep = protected.select(Axis(0), &indices);
            let proposals = match current[component].propose_trimming(
                local.view(),
                position,
                keep.view(),
                &options.planar,
                &options.corner,
                &options.geometry_work,
            ) {
                Ok(value) => value,
                Err(RegionError::GeometryUnavailable { status, .. }) => {
                    note_leanness_unavailable(&mut result, status);
                    continue;
                }
                Err(error) => return Err(region_error(error)),
            };
            // A planar or corner mask gives the membership exactly. Other regions need a helper or a trial.
            let exact = current[component].has_exact_proposal_masks();
            if exact && combine_exact {
                // The safety rule on the masks themselves: a safe proposal removes at least one unprotected
                // member and no protected member. A mask removes exactly its member rows, so this is the row
                // rule below without building the rows of each proposal.
                let mut retained = membership[component].clone();
                let mut safe_count = 0usize;
                for proposal in proposals {
                    if !proposal.removal[position] {
                        continue;
                    }
                    let removes_unprotected =
                        (0..indices.len()).any(|j| proposal.removal[j] && !keep[j]);
                    let removes_protected =
                        (0..indices.len()).any(|j| proposal.removal[j] && keep[j]);
                    if !removes_unprotected || removes_protected {
                        continue;
                    }
                    for (j, &row) in indices.iter().enumerate() {
                        retained[row] &= !proposal.removal[j];
                    }
                    accepted_cuts[component].push(proposal.cut);
                    safe_count += 1;
                }
                if safe_count == 0 {
                    continue;
                }
                // The masks give the exact membership. The cuts apply once, after the last exclusion.
                membership[component] = retained;
                pending[component] = true;
                result.is_inside = intersect_membership(&membership, rows);
                result.cuts_applied += safe_count;
                continue;
            }
            let members = membership[component].clone();
            let mut trials: Vec<LeannessTrial> = Vec::new();
            // A box or hull trial refits the retained labels, and equal removal masks give equal labels.
            // A repeated mask therefore repeats the outcome of its first proposal, so leanness skips it before its trial.
            // A provider can give a different outcome for each call, so dynamic regions keep every trial.
            let skips_repeated_masks = matches!(
                current[component],
                Region::BoundingBox(_) | Region::ConvexHull(_)
            );
            let mut tried_masks: HashSet<Array1<bool>> = HashSet::new();
            // Every trial of this target updates the same region with the same rows, so a hull prepares the
            // label-independent part of these updates once (see `PreparedTrimmingTrials`).
            let prepared = current[component].prepare_trimming_trials(local_all.view());
            // With several workers, the hull updates of this target run first on scoped threads.
            // The loop below takes each result at its proposal, so it counts and decides in proposal order.
            let mut computed = parallel_leanness_trials(
                options, &prepared, &proposals, position, &members, &indices,
            );
            for (proposal_index, proposal) in proposals.into_iter().enumerate() {
                if !proposal.removal[position] {
                    continue;
                }
                if skips_repeated_masks && !tried_masks.insert(proposal.removal.clone()) {
                    continue;
                }
                let mut labels = members.clone();
                for (i, &global) in indices.iter().enumerate() {
                    labels[global] &= !proposal.removal[i];
                }
                if exact {
                    trials.push(LeannessTrial {
                        cut: proposal.cut,
                        membership: labels.clone(),
                        labels,
                        applied: None,
                    });
                    continue;
                }
                let helper =
                    prepared.trimming_trial_membership(labels.view(), &options.geometry_work);
                let observed = match helper {
                    Ok(Some(trial)) => {
                        // A hull shortcut skips fits of the full update. The single fit is one construction.
                        let shortcut = trial.rule != TrialMembershipRule::BoxBounds;
                        result.shortcut_trials += usize::from(shortcut);
                        result.candidates_evaluated +=
                            usize::from(trial.rule == TrialMembershipRule::HullSingleFit);
                        Ok((trial.is_inside, None))
                    }
                    Ok(None) => {
                        // The safety decision needs the membership of the final update, so this is not a trial=true update.
                        result.candidates_evaluated += 1;
                        match computed
                            .as_mut()
                            .and_then(|trials| trials[proposal_index].take())
                        {
                            // A worker thread ran this update (see `parallel_leanness_trials`).
                            Some(update) => update
                                .map(|(inside, hull)| (inside, Some(Region::ConvexHull(hull)))),
                            None => prepared
                                .apply_trimming(
                                    labels.view(),
                                    &proposal.cut,
                                    &options.geometry_work,
                                )
                                .and_then(|region| {
                                    let inside = region.inside_labels(local_all.view())?;
                                    Ok((inside, Some(region)))
                                }),
                        }
                    }
                    Err(error) => Err(error),
                };
                let (actual, applied) = match observed {
                    Ok(value) => value,
                    Err(RegionError::GeometryUnavailable { status, .. }) => {
                        // A rank-deficient hull trial has zero measure. It is rejected, not unavailable.
                        if crate::component_strategies::failed_trial_is_rank_deficient(
                            status,
                            &current[component],
                            local_all.view(),
                            labels.view(),
                            &options.geometry_work,
                        ) {
                            result.rank_deficient_trials += 1;
                        } else {
                            note_leanness_unavailable(&mut result, status);
                        }
                        continue;
                    }
                    Err(error) => return Err(region_error(error)),
                };
                if actual[target] {
                    continue;
                }
                trials.push(LeannessTrial {
                    cut: proposal.cut,
                    labels,
                    membership: &members & &actual,
                    applied,
                });
            }
            // A safe proposal removes at least one unprotected row and no protected row.
            let safe: Vec<&LeannessTrial> = trials
                .iter()
                .filter(|trial| {
                    let removes = |i: usize| members[i] && !trial.membership[i];
                    (0..rows).any(|i| removes(i) && !protected[i])
                        && !(0..rows).any(|i| removes(i) && protected[i])
                })
                .collect();
            if safe.is_empty() {
                continue;
            }
            let retained = Array1::from_shape_fn(rows, |i| {
                members[i] && safe.iter().all(|trial| trial.membership[i])
            });
            let source = if exact {
                &starting[component]
            } else {
                &current[component]
            };
            let earlier: &[RegionCut] = if exact {
                &accepted_cuts[component]
            } else {
                &[]
            };
            let combined_cuts: Vec<RegionCut> = earlier
                .iter()
                .cloned()
                .chain(safe.iter().map(|trial| trial.cut.clone()))
                .collect();
            result.candidates_evaluated += 1;
            let combined = source.apply_trimmings(
                local_all.view(),
                retained.view(),
                &combined_cuts,
                &options.geometry_work,
            );
            // The per-removal update of this exclusion and component ran, whatever its outcome. The application
            // of the first safe proposal below, after a failed combination, is part of it and adds nothing.
            result.per_removal_updates += 1;
            let mut accepted = None;
            match combined {
                Ok(value) => {
                    let actual = value
                        .inside_labels(local_all.view())
                        .map_err(region_error)?;
                    if !actual[target] && !(0..rows).any(|i| protected[i] && !actual[i]) {
                        accepted = Some((value, actual, safe.len(), combined_cuts));
                    }
                }
                // Combining safe descriptions is optional. The first safe proposal remains available.
                Err(RegionError::GeometryUnavailable { .. }) => (),
                Err(error) => return Err(region_error(error)),
            }
            if accepted.is_none() {
                let first = safe[0];
                let first_cuts: Vec<RegionCut> = earlier
                    .iter()
                    .cloned()
                    .chain(std::iter::once(first.cut.clone()))
                    .collect();
                if let Some(region) = &first.applied {
                    // A second update could differ from the one that this proposal's safety was proven on.
                    accepted = Some((region.clone(), first.membership.clone(), 1, first_cuts));
                } else {
                    result.candidates_evaluated += 1;
                    let region = match source.apply_trimmings(
                        local_all.view(),
                        first.labels.view(),
                        &first_cuts,
                        &options.geometry_work,
                    ) {
                        Ok(value) => value,
                        Err(RegionError::GeometryUnavailable { status, .. }) => {
                            note_leanness_unavailable(&mut result, status);
                            continue;
                        }
                        Err(error) => return Err(region_error(error)),
                    };
                    let actual = region
                        .inside_labels(local_all.view())
                        .map_err(region_error)?;
                    if (&members & &actual) != first.membership {
                        return Err(DesignOptError::Numerical(
                            "an applied leanness cut must remove exactly the rows of its proposal"
                                .into(),
                        ));
                    }
                    accepted = Some((region, actual, 1, first_cuts));
                }
            }
            let (region, actual, applied, cuts) = accepted.expect("a proposal was accepted");
            for i in 0..rows {
                membership[component][i] &= actual[i];
            }
            current[component] = region;
            if exact {
                accepted_cuts[component] = cuts;
            }
            result.is_inside = intersect_membership(&membership, rows);
            result.cuts_applied += applied;
            if let Some(diagnostics) = &mut result.diagnostics {
                let (measure, status) =
                    match measure_regions(&current, &options.measure, &options.geometry_work) {
                        Ok(values) => (Some(product_measure(&values).map_err(region_error)?), None),
                        Err(RegionError::GeometryUnavailable { status, .. }) => {
                            (None, Some(status))
                        }
                        Err(error) => return Err(region_error(error)),
                    };
                diagnostics.push(ComponentCutRecord {
                    component,
                    target,
                    anchor: None,
                    retained_viable: result.protected_rows,
                    residual_exclusions: (0..remove.len())
                        .filter(|&i| remove[i] && result.is_inside[i])
                        .count(),
                    viable_volume: Some(viable_box_volume(
                        data.samples.view(),
                        &Array1::from_shape_fn(rows, |row| {
                            result.is_inside[row] && keep_labels[row]
                        }),
                    )?),
                    weighted_measure: measure,
                    measure_status: status,
                });
            }
        }
    }
    // One combined update per exact-mask component, checked against the rows that its masks keep.
    for component in 0..current.len() {
        if !pending[component] {
            continue;
        }
        let local_all = &local_points[component];
        result.candidates_evaluated += 1;
        result.combined_updates += 1;
        let updated = match starting[component].apply_trimmings(
            local_all.view(),
            membership[component].view(),
            &accepted_cuts[component],
            &options.geometry_work,
        ) {
            Ok(region) => region,
            Err(RegionError::GeometryUnavailable { .. }) => return Ok((result, false)),
            Err(error) => return Err(region_error(error)),
        };
        let actual = updated
            .inside_labels(local_all.view())
            .map_err(region_error)?;
        if (&setup.membership[component] & &actual) != membership[component] {
            return Ok((result, false));
        }
        current[component] = updated;
    }
    result.residual_removals = (0..remove.len())
        .filter(|&i| remove[i] && result.is_inside[i])
        .count();
    result.candidate_regions = current;
    match measure_regions(
        &result.candidate_regions,
        &options.measure,
        &options.geometry_work,
    )
    .and_then(|values| product_measure(&values))
    {
        Ok(value) => result.measure = Some(value),
        Err(RegionError::GeometryUnavailable { status, .. }) => {
            result.geometry_status.get_or_insert(status);
        }
        Err(error) => return Err(region_error(error)),
    }
    Ok((result, true))
}

/// A leanness hull update that a worker thread ran: the membership of every row and the updated hull, or its error.
type ComputedLeannessUpdate = RegionResult<(Array1<bool>, ConvexHullRegion)>;

/// Run the hull updates of one leanness target on scoped threads, before the serial proposal loop takes them.
///
/// The output is `None` when the serial loop runs the updates itself, else one entry per proposal. An entry holds the
/// update of each proposal that the loop tries: it removes the target, and its mask occurs for the first time.
///
/// The updates run only for a hull without `fast_trial_membership`, with more than one worker
/// (`ComponentTrimmingOptions::workers`), and with at least two updates. Step 1 (serial) selects the proposals
/// that the loop tries, with their retained labels and planar cuts. Step 2 (parallel) applies each cut with
/// `trial=false` and classifies every row. The loop then counts and decides in proposal order, so every count,
/// status, and region is the same as without threads.
/// The updates of one target change the same prepared hull with the same rows, and only the retained
/// labels differ, so they are independent. A dropped update adds no count, because the loop counts at use.
fn parallel_leanness_trials(
    options: &ComponentTrimmingOptions,
    prepared: &designopt_regions::PreparedTrimmingTrials<'_>,
    proposals: &[designopt_regions::TrimmingProposal],
    position: usize,
    members: &Array1<bool>,
    indices: &[usize],
) -> Option<Vec<Option<ComputedLeannessUpdate>>> {
    if options.workers.is_serial() {
        return None;
    }
    let Region::ConvexHull(hull) = prepared.region() else {
        return None;
    };
    if hull.options().fast_trial_membership {
        return None;
    }
    let shared = prepared.shared_hull_trials()?;
    let rows = prepared.samples();
    // Step 1: the proposals that the serial loop tries. A `RegionCut` can hold a provider description that must
    // stay on this thread, so the workers receive the planar cut itself; any other cut stays serial.
    let mut seen: HashSet<&Array1<bool>> = HashSet::new();
    let mut selected: Vec<(usize, Array1<bool>, designopt_regions::PlanarCut)> = Vec::new();
    for (index, proposal) in proposals.iter().enumerate() {
        if !proposal.removal[position] || !seen.insert(&proposal.removal) {
            continue;
        }
        let RegionCut::Planar(cut) = &proposal.cut else {
            return None;
        };
        let mut labels = members.clone();
        for (i, &global) in indices.iter().enumerate() {
            labels[global] &= !proposal.removal[i];
        }
        selected.push((index, labels, cut.clone()));
    }
    if selected.len() < 2 {
        return None;
    }
    // Step 2: each update reads only the shared prepared hull, its own labels and cut, and the rows.
    let outcomes = map_ordered(options.workers, &selected, |_, (_, labels, cut)| {
        let cut = RegionCut::Planar(cut.clone());
        let hull = shared.apply_trimming(labels.view(), &cut, &options.geometry_work)?;
        let inside = hull.inside_labels(rows)?;
        Ok((inside, hull))
    });
    let mut computed: Vec<Option<ComputedLeannessUpdate>> =
        (0..proposals.len()).map(|_| None).collect();
    for ((index, _, _), outcome) in selected.iter().zip(outcomes) {
        computed[*index] = Some(outcome);
    }
    Some(computed)
}

/// A finite count schedule indexed by zero-based phase iteration. The last entry repeats.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentCountSchedule {
    /// Use the same nonnegative count at every iteration.
    Fixed(usize),
    /// Use a nonempty sequence and repeat its final entry.
    Values(Vec<usize>),
}

impl ComponentCountSchedule {
    /// Return the count of a zero-based phase iteration. An iteration past the end reads the last entry.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an empty `Values` sequence.
    pub fn value(&self, iteration: usize) -> Result<usize> {
        match self {
            Self::Fixed(value) => Ok(*value),
            Self::Values(values) if !values.is_empty() => {
                Ok(values[iteration.min(values.len() - 1)])
            }
            Self::Values(_) => Err(DesignOptError::InvalidInput(
                "count schedules must be nonempty".into(),
            )),
        }
    }

    /// Return the finite schedule length for validation; fixed schedules contain one entry.
    fn len(&self) -> usize {
        match self {
            Self::Fixed(_) => 1,
            Self::Values(values) => values.len(),
        }
    }
}

/// Availability of a bounded geometry-convergence comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentGeometryChangeStatus {
    /// The selected normalized set or corner-face comparison completed.
    Complete,
    /// A reconstruction, linear-program count, or simplex pivot cap prevented completion.
    WorkLimit,
    /// The requested representation could not establish the needed dimension.
    Degenerate,
    /// Arithmetic or an uncertified linear-program endpoint prevented completion.
    ArithmeticUnavailable,
    /// Reconstructed geometry failed its consistency checks.
    HullConsistency,
    /// An optional custom comparison has no provider or no supported proof.
    CapabilityUnavailable,
    /// Positive membership tolerance changes the accepted set beyond its nominal boundary description.
    MembershipTolerance,
}

/// Result of one geometry comparison, with its actual work and without dense solver histories.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentGeometryEvidence {
    /// Finite nonnegative normalized change, or None when unavailable.
    pub change: Option<f64>,
    /// True only for a completed selected comparison.
    pub complete: bool,
    /// Availability independently of sampled purity.
    pub status: ComponentGeometryChangeStatus,
    /// Exact box, convex Hausdorff, canonical corner-face, or explicit empty-set comparison.
    pub metric: designopt_regions::GeometryMetric,
    /// Number of planned convex-distance solves for the whole comparison.
    pub planned_linear_programs: usize,
    /// Actual solver calls, including an unsuccessful final call.
    pub linear_programs: usize,
    /// Actual completed simplex pivots.
    pub linear_program_iterations: usize,
    /// Reconstructed vertices/intersections and partition pieces examined.
    pub geometry_cells: usize,
    /// Feasibility and optimality tolerance of convex-distance solves.
    pub numerical_tolerance: Option<f64>,
    /// False for provider-defined comparisons. Zero native counts then indicate no native solver was invoked.
    pub native_work_applicable: bool,
    /// Provider-defined metric name, otherwise None.
    pub provider_metric: Option<String>,
    /// Provider-reported work. Missing counts remain unknown, never fabricated zeros.
    pub provider_work: Option<DynamicWorkEvidence>,
}

/// Compare two regions of one domain under `GeometryWorkPolicy::default()`.
///
/// Boxes compare normalized endpoints. Convex sets solve nearest-set linear programs. Corner regions compare
/// canonical exposed faces. A numerical or work failure gives unavailable evidence, never a false zero change.
///
/// # Errors
///
/// The errors of [`component_geometry_change_with_policy`].
pub fn component_geometry_change(
    prior: &Region,
    current: &Region,
) -> Result<ComponentGeometryEvidence> {
    component_geometry_change_with_policy(prior, current, &GeometryWorkPolicy::default())
}

/// Compare two regions of one domain under the supplied reconstruction, solve-count, and pivot limits.
///
/// The result holds the change or its unavailable status, with the actual work.
///
/// # Errors
///
/// `InvalidInput` for regions with different domains and for a corner region compared with a convex region.
pub fn component_geometry_change_with_policy(
    prior: &Region,
    current: &Region,
    policy: &GeometryWorkPolicy,
) -> Result<ComponentGeometryEvidence> {
    let evidence = designopt_regions::geometry_change_evidence(prior, current, policy)
        .map_err(region_error)?;
    let status = match evidence.status {
        None => ComponentGeometryChangeStatus::Complete,
        Some(GeometryStatus::WorkLimit) => ComponentGeometryChangeStatus::WorkLimit,
        Some(GeometryStatus::Degenerate) => ComponentGeometryChangeStatus::Degenerate,
        Some(GeometryStatus::ArithmeticUnavailable) => {
            ComponentGeometryChangeStatus::ArithmeticUnavailable
        }
        Some(GeometryStatus::HullConsistency) => ComponentGeometryChangeStatus::HullConsistency,
        Some(GeometryStatus::CapabilityUnavailable) => {
            ComponentGeometryChangeStatus::CapabilityUnavailable
        }
        Some(GeometryStatus::MembershipTolerance) => {
            ComponentGeometryChangeStatus::MembershipTolerance
        }
    };
    Ok(ComponentGeometryEvidence {
        change: evidence.change,
        complete: evidence.complete,
        status,
        metric: evidence.metric,
        planned_linear_programs: evidence.planned_linear_programs,
        linear_programs: evidence.linear_programs,
        linear_program_iterations: evidence.linear_program_iterations,
        geometry_cells: evidence.geometry_cells,
        numerical_tolerance: evidence.numerical_tolerance,
        native_work_applicable: evidence.native_work_applicable,
        provider_metric: evidence.provider_metric,
        provider_work: evidence.provider_work,
    })
}

/// Options of [`optimize_components`].
///
/// Fixed phase counts remain explicit. Sampled purity never certifies continuous feasibility.
/// [`ComponentSsoOptions::effective_options`] states the options that a run executes.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentSsoOptions {
    /// Repeat-last sample schedule of both phases. It overrides `number_samples`. Default `None`.
    pub sample_schedule: Option<ComponentCountSchedule>,
    /// Exploration sample schedule. It overrides `sample_schedule`. Default `None`.
    pub exploration_samples: Option<ComponentCountSchedule>,
    /// Consolidation sample schedule. It overrides `sample_schedule`. Default `None`.
    pub consolidation_samples: Option<ComponentCountSchedule>,
    /// Repeat-last minimum padding schedule, indexed separately within each phase. Default `None`, which uses
    /// `minimum_padding`.
    pub minimum_padding_schedule: Option<ComponentCountSchedule>,
    /// Repeat-last maximum padding schedule. Default `None`, which uses `maximum_padding`.
    pub maximum_padding_schedule: Option<ComponentCountSchedule>,
    /// Additional row cap of exploration. Default `None`, no cap.
    pub maximum_exploration_evaluations: Option<usize>,
    /// Additional row cap of consolidation. Default `None`, no cap.
    pub maximum_consolidation_evaluations: Option<usize>,
    /// Run every exploration iteration without the sampled convergence test. Default `true`.
    pub fixed_exploration_iterations: bool,
    /// Run every consolidation iteration without the sampled early stop. Default `true`.
    pub fixed_consolidation_iterations: bool,
    /// Retain exploration geometry comparisons also under fixed iteration counts. Default `false`.
    pub save_geometry_change: bool,
    /// Purity in `[0, 1]` at which a consolidation batch is accepted before trimming. Default `1.0`.
    pub consolidation_purity: f64,
    /// Sampled purity in `[0, 1]` that exploration convergence requires. Default `0.95`.
    pub exploration_purity: f64,
    /// Largest complete normalized geometry change of exploration convergence. Default `0.01`.
    pub exploration_geometry_tolerance: f64,
    /// Keep the current growth rate at full purity, before clipping. Default `true`.
    pub do_not_adapt_on_full_purity: bool,
    /// Lower clip of the purity that growth adaptation reads. Default `0.001`.
    pub minimum_purity_for_adaptation: f64,
    /// Upper clip of the purity that growth adaptation reads, below one. Default `0.999`.
    pub maximum_purity_for_adaptation: f64,
    /// Smallest multiplicative growth factor of one adaptation. Default `0.2`.
    pub minimum_growth_factor: f64,
    /// Largest multiplicative growth factor of one adaptation. Default `1.5`.
    pub maximum_growth_factor: f64,
    /// Growth adaptation policy. Default `Volume`.
    pub growth_adaptation: GrowthAdaptation,
    /// Lower endpoint `m` of the effective exponent `n - (n - m) * f` of the two volume policies. Default `1.0`.
    /// Finite and positive, normally at most the full design dimension `n`. `f` is the acceptable fraction of the
    /// added product measure. `Linear` and a custom growth callback ignore it. See [`BoxSsoOptions::minimum_growth_exponent`](crate::BoxSsoOptions::minimum_growth_exponent).
    pub minimum_growth_exponent: f64,
    /// When leanness removes unsupported non-useful evaluated rows. Default `Always`.
    pub apply_leanness: LeannessPolicy,
    /// Include generated padding as acceptable, non-useful auxiliary rows. Default `true`.
    pub use_padding: bool,
    /// Minimum full-design padding rows per iteration, supplemented uniformly from the combined proposal box.
    /// Default `0`.
    pub minimum_padding: usize,
    /// Maximum retained full-design padding rows. Default `None`, which keeps every available rejected row.
    pub maximum_padding: Option<usize>,
    /// Shape type of exploration. `None` disables shape rows. Default `Advanced`.
    pub shape_exploration: Option<ComponentShapeType>,
    /// Shape type of consolidation. `None` disables shape rows. Default `Simple`.
    pub shape_consolidation: Option<ComponentShapeType>,
    /// Let exploration shape rows serve as viable anchors of trimming. They never protect leanness. Default `false`.
    pub shape_samples_useful_exploration: bool,
    /// Let consolidation shape rows serve as viable anchors of trimming. They never protect leanness. Default `false`.
    pub shape_samples_useful_consolidation: bool,
    /// Use earlier evaluated rows in consolidation trimming without reevaluation. Default `false`.
    /// The first consolidation batch receives the last accepted exploration rows.
    /// The reused rows accumulate: each consolidation iteration appends its batch to them.
    pub reuse_previous_samples: bool,
    /// Largest number of reused rows that one consolidation iteration keeps. Default None (no cap).
    ///
    /// Applies only with `reuse_previous_samples`. With `Some(k)`, consolidation keeps only the newest
    /// `k` reused rows before it appends the batch of the iteration, so trimming and leanness read at most
    /// `k` plus the batch rows. Without a cap, they read every row since the start of consolidation, and
    /// the cost of each trim grows with the iteration index. `Some(0)` keeps no reused row.
    /// Tradeoff: a cap removes evidence from trimming, leanness, and the useful-witness check, so each cut
    /// has less support. The regions, the record counts, and the final status can then differ from the
    /// uncapped run. The random stream does not change.
    pub maximum_reused_samples: Option<usize>,
    /// Retain generated padding arrays in iteration records. Default `false`.
    pub retain_padding_samples: bool,
    /// Retain generated shape arrays in iteration records. Default `false`.
    pub retain_shape_samples: bool,
    /// Retain the aligned current, reused, shape, and padding trimming input arrays. Default `false`.
    pub retain_trimming_samples: bool,
    /// Combination of performance and physical feasibility labels. Default `Omega2`.
    pub requirement_space: RequirementSpace,
    /// Built-in ranking policy of performance deficits. Labels still use the original deficit signs.
    /// A physical row gets only its physical feasibility label from its deficit signs and no score,
    /// so the options hold no physical policy and no physical weights. Default `DeficitScoringPolicy::default()`.
    pub performance_scoring: DeficitScoringPolicy,
    /// Finite positive performance weights, expanded against the evaluator requirement columns.
    /// Default `None`, which weighs every requirement equally.
    pub performance_weights: Option<Array1<f64>>,
    /// Full-design samples per iteration, at least 1. Default `100`.
    pub number_samples: usize,
    /// Total iteration allowance. Default `None`, which resolves to 40 when a phase limit is missing.
    pub maximum_iterations: Option<usize>,
    /// Exploration iterations, each with growth. Default `None`, which allocates the count from the total.
    pub maximum_exploration_iterations: Option<usize>,
    /// Consolidation iterations without growth. Default `None`, which allocates the count from the total.
    pub maximum_consolidation_iterations: Option<usize>,
    /// Row cap of all model batches together. Default `None`, no cap.
    pub maximum_function_evaluations: Option<usize>,
    /// Initial region growth fraction, scaled by the domain. Default `0.1`.
    pub growth_rate: f64,
    /// Adapt the next exploration rate after each outcome with `growth_adaptation`. Default `true`.
    pub adaptive_growth: bool,
    /// Smallest adapted growth rate. Default `0.0`.
    pub minimum_growth_rate: f64,
    /// Largest adapted growth rate. Default `0.2`.
    pub maximum_growth_rate: f64,
    /// Purity target in `[0, 1]`. Adaptive growth needs a positive value. Default `0.7`.
    pub target_accepted_fraction: f64,
    /// Acceptable fraction below which an adaptive exploration batch rolls back. Default `0.15`.
    pub minimum_purity_reset: f64,
    /// Component sampler controls. Default `RegionSamplingOptions::default()`: 1000 batches per component and
    /// no proposal cap. An exhausted sampler stops the run with `WorkLimit`, charges the attempted work, and
    /// keeps the last accepted regions.
    pub sampling: RegionSamplingOptions,
    /// Trimming search, leanness, and geometry and measure work controls. Default `ComponentTrimmingOptions::default()`.
    pub trimming: ComponentTrimmingOptions,
    /// Retain iteration records. Default `true`.
    pub retain_iterations: bool,
    /// Retain sampled arrays in iteration records. Default `false`.
    pub retain_samples: bool,
    /// Retain model deficits and labels in iteration records. Default `false`. The retained evaluation carries
    /// the evaluator metadata, and the record also keeps it in `evaluation_metadata`.
    pub retain_evaluations: bool,
    /// Retain the evaluator metadata of each batch in [`ComponentIterationRecord::evaluation_metadata`]. Default
    /// `false`. The value is shared with the evaluation, not copied, and not serialized. The name is the batch-table
    /// column name.
    pub save_evaluation_metadata: bool,
    /// Retain independent before and after region copies in iteration records. Default `false`.
    pub retain_regions: bool,
    /// Retain complete trimming results in iteration records. Default `false`; summary signals remain available.
    pub retain_trimming: bool,
}

impl Default for ComponentSsoOptions {
    /// Return the defaults that each field documents.
    fn default() -> Self {
        Self {
            sample_schedule: None,
            exploration_samples: None,
            consolidation_samples: None,
            minimum_padding_schedule: None,
            maximum_padding_schedule: None,
            maximum_exploration_evaluations: None,
            maximum_consolidation_evaluations: None,
            fixed_exploration_iterations: true,
            fixed_consolidation_iterations: true,
            save_geometry_change: false,
            consolidation_purity: 1.0,
            exploration_purity: 0.95,
            exploration_geometry_tolerance: 0.01,
            do_not_adapt_on_full_purity: true,
            minimum_purity_for_adaptation: 0.001,
            maximum_purity_for_adaptation: 0.999,
            minimum_growth_factor: 0.2,
            maximum_growth_factor: 1.5,
            growth_adaptation: GrowthAdaptation::Volume,
            minimum_growth_exponent: 1.0,
            apply_leanness: LeannessPolicy::Always,
            use_padding: true,
            minimum_padding: 0,
            maximum_padding: None,
            shape_exploration: Some(ComponentShapeType::Advanced),
            shape_consolidation: Some(ComponentShapeType::Simple),
            shape_samples_useful_exploration: false,
            shape_samples_useful_consolidation: false,
            reuse_previous_samples: false,
            maximum_reused_samples: None,
            retain_padding_samples: false,
            retain_shape_samples: false,
            retain_trimming_samples: false,
            requirement_space: RequirementSpace::Omega2,
            performance_scoring: DeficitScoringPolicy::default(),
            performance_weights: None,
            number_samples: 100,
            maximum_iterations: None,
            maximum_exploration_iterations: None,
            maximum_consolidation_iterations: None,
            maximum_function_evaluations: None,
            growth_rate: 0.1,
            adaptive_growth: true,
            minimum_growth_rate: 0.0,
            maximum_growth_rate: 0.2,
            target_accepted_fraction: 0.7,
            minimum_purity_reset: 0.15,
            sampling: RegionSamplingOptions::default(),
            trimming: ComponentTrimmingOptions::default(),
            retain_iterations: true,
            retain_samples: false,
            retain_evaluations: false,
            save_evaluation_metadata: false,
            retain_regions: false,
            retain_trimming: false,
        }
    }
}

impl ComponentSsoOptions {
    /// Return the sample count of one zero-based phase iteration.
    ///
    /// The count comes from the phase schedule, else `sample_schedule`, else `number_samples`. A schedule repeats
    /// its last entry.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an empty schedule and for a zero count.
    pub fn sample_count(&self, phase: OptimizationPhase, iteration: usize) -> Result<usize> {
        let value = match self.phase_schedule(phase) {
            Some(schedule) => schedule.value(iteration)?,
            None => self.number_samples,
        };
        if value == 0 {
            return Err(DesignOptError::InvalidInput(
                "sample schedules must be positive".into(),
            ));
        }
        Ok(value)
    }

    /// Return the exploration and consolidation iteration counts.
    ///
    /// Two explicit phase limits take precedence. Otherwise the total is `maximum_iterations`, or 40 when it is
    /// `None`. One explicit phase leaves `max(0, total - explicit)` to the other phase; without explicit phases,
    /// exploration gets `total / 2` and consolidation the rest. Evaluation caps never allocate phase counts.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::validate`].
    pub fn phase_iterations(&self) -> Result<(usize, usize)> {
        self.validate()?;
        let (exploration, consolidation) = (
            self.maximum_exploration_iterations,
            self.maximum_consolidation_iterations,
        );
        if let (Some(first), Some(second)) = (exploration, consolidation) {
            return Ok((first, second));
        }
        let total = self.maximum_iterations.unwrap_or(40);
        Ok(match (exploration, consolidation) {
            (None, None) => (total / 2, total - total / 2),
            (Some(first), None) => (first, total.saturating_sub(first)),
            (None, Some(second)) => (total.saturating_sub(second), second),
            _ => unreachable!(),
        })
    }

    /// Return the options that a run executes: the effective options.
    ///
    /// The output is a validated copy with these rules applied:
    ///
    /// 1. The phase limits come from `phase_iterations`. Two explicit limits stay as given. Otherwise the total
    ///    (`maximum_iterations`, default 40) gives `total / 2` to exploration and the rest to consolidation
    ///    without explicit limits, and `max(0, total - explicit)` to the other phase with one explicit limit.
    /// 2. `maximum_iterations` becomes the sum of the two phase limits.
    /// 3. `exploration_samples` and `consolidation_samples` become the executed phase schedules: the phase
    ///    schedule, else `sample_schedule`, else `ComponentCountSchedule::Fixed(number_samples)`.
    /// 4. When both phase schedules state one constant count `c` (`Fixed(c)` or `Values(vec![c])`),
    ///    `number_samples` becomes `c` and `sample_schedule` becomes `None`, so the generic schedule states `c`.
    ///    Otherwise both keep their values.
    /// 5. With `adaptive_growth`, `growth_rate` is clipped to `[minimum_growth_rate, maximum_growth_rate]`.
    ///
    /// Every other field keeps its value. A set shape type needs no step: `shape_exploration` and
    /// `shape_consolidation` already state the executed shape policies. The rules are idempotent. The record states
    /// what ran. It is not a template for a new run: its explicit phase fields take precedence over a later edit of
    /// `maximum_iterations`, `sample_schedule`, or `number_samples`.
    ///
    /// # Errors
    ///
    /// The input errors of [`Self::validate`].
    pub fn effective_options(&self) -> Result<ComponentSsoOptions> {
        let (exploration, consolidation) = self.phase_iterations()?;
        let resolved = |phase| {
            self.phase_schedule(phase)
                .cloned()
                .unwrap_or(ComponentCountSchedule::Fixed(self.number_samples))
        };
        let mut effective = self.clone();
        effective.maximum_exploration_iterations = Some(exploration);
        effective.maximum_consolidation_iterations = Some(consolidation);
        effective.maximum_iterations = Some(exploration.saturating_add(consolidation));
        effective.exploration_samples = Some(resolved(OptimizationPhase::Exploration));
        effective.consolidation_samples = Some(resolved(OptimizationPhase::Consolidation));
        // A schedule states one constant count when it is `Fixed(c)` or holds the single entry `c`.
        let constant = |schedule: &Option<ComponentCountSchedule>| match schedule {
            Some(ComponentCountSchedule::Fixed(count)) => Some(*count),
            Some(ComponentCountSchedule::Values(values)) if values.len() == 1 => Some(values[0]),
            _ => None,
        };
        if let (Some(first), Some(second)) = (
            constant(&effective.exploration_samples),
            constant(&effective.consolidation_samples),
        ) && first == second
        {
            effective.number_samples = first;
            effective.sample_schedule = None;
        }
        if self.adaptive_growth {
            effective.growth_rate = self
                .growth_rate
                .clamp(self.minimum_growth_rate, self.maximum_growth_rate);
        }
        Ok(effective)
    }

    /// Select the phase override, then the common schedule. `None` uses the fixed `number_samples` count.
    fn phase_schedule(&self, phase: OptimizationPhase) -> Option<&ComponentCountSchedule> {
        (if phase == OptimizationPhase::Exploration {
            &self.exploration_samples
        } else {
            &self.consolidation_samples
        })
        .as_ref()
        .or(self.sample_schedule.as_ref())
    }

    /// Return the minimum and the optional maximum padding of a zero-based phase iteration.
    ///
    /// Each limit comes from its schedule, else from `minimum_padding` or `maximum_padding`. A maximum of `None`
    /// means no cap.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an empty schedule and for a minimum above the maximum.
    pub fn padding_limits(&self, iteration: usize) -> Result<(usize, Option<usize>)> {
        let minimum = match &self.minimum_padding_schedule {
            Some(schedule) => schedule.value(iteration)?,
            None => self.minimum_padding,
        };
        let maximum = match &self.maximum_padding_schedule {
            Some(schedule) => Some(schedule.value(iteration)?),
            None => self.maximum_padding,
        };
        if maximum.is_some_and(|maximum| minimum > maximum) {
            return Err(DesignOptError::InvalidInput(
                "minimum padding must not exceed maximum padding".into(),
            ));
        }
        Ok((minimum, maximum))
    }

    /// Check the options before any model work.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for:
    /// - performance weights that are not finite and positive;
    /// - an empty or zero sample schedule, an empty padding schedule, or a minimum padding above the maximum;
    /// - a zero `number_samples`, `sampling.maximum_refill_batch_size`, `trimming.maximum_passes`, measure sample
    ///   count, or measure batch size;
    /// - a purity, `target_accepted_fraction`, or `minimum_purity_reset` outside `[0, 1]`, unordered adaptation
    ///   purities, and, with `adaptive_growth`, a maximum adaptation purity of 1 or a zero target;
    /// - negative, nonfinite, or unordered growth rates and growth factors, and a negative or nonfinite
    ///   `exploration_geometry_tolerance`;
    /// - a minimum growth exponent that is not finite and positive, and a `trimming.leanness_order` with two orders;
    /// - invalid planar or corner trimming options.
    pub fn validate(&self) -> Result<()> {
        crate::models::validate_minimum_growth_exponent(self.minimum_growth_exponent)?;
        crate::models::validate_leanness_order(self.trimming.leanness_order)?;
        if self
            .performance_weights
            .iter()
            .flat_map(|values| values.iter())
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "ranking weights must be finite and positive".into(),
            ));
        }
        self.trimming.planar.validate().map_err(region_error)?;
        self.trimming.corner.validate().map_err(region_error)?;
        for schedule in [
            &self.sample_schedule,
            &self.exploration_samples,
            &self.consolidation_samples,
        ]
        .into_iter()
        .flatten()
        {
            if schedule.len() == 0
                || (0..schedule.len())
                    .any(|index| !matches!(schedule.value(index), Ok(value) if value > 0))
            {
                return Err(DesignOptError::InvalidInput(
                    "sample schedules must be nonempty and positive".into(),
                ));
            }
        }
        let padding_entries = [
            &self.minimum_padding_schedule,
            &self.maximum_padding_schedule,
        ]
        .into_iter()
        .flatten()
        .map(ComponentCountSchedule::len)
        .max()
        .unwrap_or(1);
        if padding_entries == 0 {
            return Err(DesignOptError::InvalidInput(
                "padding schedules must be nonempty".into(),
            ));
        }
        for iteration in 0..padding_entries {
            self.padding_limits(iteration)?;
        }
        if [
            self.consolidation_purity,
            self.exploration_purity,
            self.minimum_purity_for_adaptation,
            self.maximum_purity_for_adaptation,
        ]
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
            || self.minimum_purity_for_adaptation > self.maximum_purity_for_adaptation
            || (self.adaptive_growth && self.maximum_purity_for_adaptation >= 1.0)
            || (self.adaptive_growth && self.target_accepted_fraction == 0.0)
            || !self.minimum_growth_factor.is_finite()
            || self.minimum_growth_factor < 0.0
            || !self.maximum_growth_factor.is_finite()
            || self.maximum_growth_factor < self.minimum_growth_factor
            || !self.exploration_geometry_tolerance.is_finite()
            || self.exploration_geometry_tolerance < 0.0
        {
            return Err(DesignOptError::InvalidInput(
                "component convergence or adaptation controls are invalid".into(),
            ));
        }
        if self.number_samples == 0
            || self.sampling.maximum_refill_batch_size == Some(0)
            || !self.growth_rate.is_finite()
            || self.growth_rate < 0.0
            || !self.minimum_growth_rate.is_finite()
            || self.minimum_growth_rate < 0.0
            || !self.maximum_growth_rate.is_finite()
            || self.maximum_growth_rate < self.minimum_growth_rate
            || !self.target_accepted_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.target_accepted_fraction)
            || !self.minimum_purity_reset.is_finite()
            || !(0.0..=1.0).contains(&self.minimum_purity_reset)
            || self.trimming.maximum_passes == Some(0)
            || self.trimming.measure.number_samples == Some(0)
            || self.trimming.measure.evaluation_batch_size == Some(0)
        {
            return Err(DesignOptError::InvalidInput(
                "component SSO sample counts, growth bounds, or purity controls are invalid".into(),
            ));
        }
        Ok(())
    }
}

/// Why a component run stopped.
///
/// No reason certifies feasibility at unsampled designs. Geometry availability and sampled convergence are
/// separate reasons. [`ComponentOptimizationResult::termination_reasons`] lists every applicable reason in
/// priority order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentTerminationReason {
    /// No evaluator batch completed.
    NotRun,
    /// No useful accepted evaluated witness remains, or consolidation was invalid.
    NoValidSample,
    /// The last consolidation batch met its purity target.
    ConsolidationComplete,
    /// Exploration converged without a configured consolidation phase.
    ExplorationConverged,
    /// A model, sampler, trimming, or geometry work cap stopped requested work.
    WorkLimit,
    /// Required geometry was unavailable.
    GeometryUnavailable,
    /// The last attempted nonfixed exploration convergence comparison was unavailable.
    GeometryIncomplete,
    /// The total evaluator row cap was reached or refused a batch.
    EvaluationLimit,
    /// The consolidation evaluator cap was reached or refused a batch.
    ConsolidationEvaluationLimit,
    /// The exploration-only evaluator cap was reached or refused a batch.
    ExplorationEvaluationLimit,
    /// No higher-priority stopping fact applies.
    IterationLimit,
    /// A native progress callback stopped the run.
    Stopped,
}

/// Completed iteration evidence with independently optional retained arrays.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentIterationRecord {
    /// Native cut-search durations, retained even when full trimming history is disabled.
    /// None means no trim ran or a whole-trimmer callback did not expose internal durations.
    /// Per-iteration leanness has its own clock and is excluded from these durations.
    pub trimming_timings: Option<TrimmingTimings>,
    /// Native strategy work and optional external facts. None when ordinary built-in dispatch ran.
    pub trimming_strategy_work: Option<crate::component_strategies::ComponentStrategyWork>,
    /// Whether this iteration satisfied the active phase's configured sampled stopping criterion.
    pub phase_converged: bool,
    /// Per-component complete/unavailable comparisons. Empty when no exploration check was requested.
    pub geometry_evidence: Vec<ComponentGeometryEvidence>,
    /// Full-design padding rows generated without model evaluation.
    pub generated_padding: usize,
    /// Padding rows included in this iteration's trimming evidence.
    pub used_padding: usize,
    /// Constructed full-design shape rows included without model evaluation.
    pub shape_samples_count: usize,
    /// Earlier evaluated consolidation rows included without reevaluation.
    pub reused_samples: usize,
    /// Optional generated padding designs, including rows unused by an unsuitable iteration.
    pub padding_samples: Option<Array2<f64>>,
    /// Optional generated full-design shape rows. None when shape preparation did not run or retention is disabled.
    pub shape_samples: Option<Array2<f64>>,
    /// Optional aligned trimming input, including source labels and auxiliary masks.
    pub trimming_data: Option<ComponentTrimData>,
    /// Per-iteration leanness completion, independent of full-result retention.
    pub leanness_search_complete: Option<bool>,
    /// Per-iteration leanness candidate count.
    pub leanness_candidates: usize,
    /// Per-iteration leanness accepted cut count.
    pub leanness_cuts: usize,
    /// Per-iteration leanness proposals whose hull membership came from a `fast_trial_membership` shortcut.
    pub leanness_shortcut_trials: usize,
    /// Per-iteration leanness proposals rejected because their hull trial's inside rows cannot span a full-dimensional hull.
    pub leanness_rank_deficient_trials: usize,
    /// Per-iteration combined leanness updates of planar and corner components. None when leanness did not run.
    pub leanness_combined_updates: Option<usize>,
    /// Per-iteration leanness updates applied right after one exclusion. None when leanness did not run.
    pub leanness_per_removal_updates: Option<usize>,
    /// Per-iteration fallbacks (0 or 1) from a failed combined leanness update. None when leanness did not run.
    pub leanness_combined_update_fallbacks: Option<usize>,
    /// Optional complete per-iteration leanness result, controlled by `retain_trimming`.
    pub leanness: Option<ComponentLeannessResult>,
    /// One-based phase iteration number.
    pub iteration: usize,
    /// Exploration grows regions; consolidation leaves their pre-trim geometry unchanged.
    pub phase: OptimizationPhase,
    /// Actual full-design model rows evaluated.
    pub number_samples: usize,
    /// Actual acceptable row count.
    pub number_acceptable: usize,
    /// Sampled count of designs that meet all performance requirements.
    pub number_good: usize,
    /// Sampled count of designs that meet all physical feasibility requirements.
    pub number_physically_feasible: usize,
    /// Actual useful row count.
    pub number_useful: usize,
    /// Actual jointly acceptable/useful row count.
    pub number_joint: usize,
    /// Acceptable row count divided by sample count.
    pub purity: f64,
    /// Domain-scaled growth rate, or None for consolidation.
    pub growth_rate: Option<f64>,
    /// Next exploration-rate decision; None during consolidation.
    pub growth_rate_update: Option<GrowthRateUpdate>,
    /// Reduced next rate after rollback, otherwise None.
    pub growth_rate_after_rollback: Option<f64>,
    /// True when insufficient sampled evidence kept the prior accepted regions.
    pub rolled_back: bool,
    /// Per-component pre-trim exact/estimated measures, including estimation uncertainty.
    pub measures_before: Vec<MeasureEstimate>,
    /// Per-component accepted post-trim measures.
    pub measures_after: Vec<MeasureEstimate>,
    /// Optional independent pre-trim regions.
    pub regions_before: Option<Vec<Region>>,
    /// Optional independent accepted post-trim regions.
    pub regions_after: Option<Vec<Region>>,
    /// Optional sampled full-design rows.
    pub samples: Option<Array2<f64>>,
    /// Optional model deficit arrays.
    pub evaluation: Option<DesignEvaluation>,
    /// Evaluator metadata of this batch when `save_evaluation_metadata` or `retain_evaluations` is true; otherwise
    /// `None`, also when the evaluator attached none. The value is shared with the evaluation and not serialized.
    #[serde(skip)]
    pub evaluation_metadata: Option<EvaluationMetadata>,
    /// Optional row labels and scores.
    pub labels: Option<DesignLabels>,
    /// Optional actual trimming outcome. None for rollback or threshold-accepted consolidation.
    pub trimming: Option<ComponentTrimResult>,
    /// Summary trimming status, independent of full trimming-result retention.
    pub trimming_status: Option<ComponentTrimStatus>,
    /// Whether the configured trim search completed. None when trimming did not run.
    pub trimming_search_complete: Option<bool>,
    /// Rejected sample rows remaining inside after the attempted trim. None when trimming did not run.
    pub residual_exclusions: Option<usize>,
    /// Zero-based trimming-input rows that `residual_exclusions` counts, ascending. None when trimming did not run.
    /// Like the count, they describe the trim, before iteration leanness.
    pub residual_exclusion_indices: Option<Vec<usize>>,
    /// Actual complete order/anchor passes of this iteration.
    pub trimming_passes: usize,
    /// Actual trial and selected region constructions attempted by this iteration.
    pub trimming_candidates: usize,
    /// Trials of this iteration whose hull membership came from a `fast_trial_membership` shortcut.
    /// A positive count with `trimming_search_complete=Some(true)` states that the completion relies on the shortcuts.
    pub trimming_shortcut_trials: usize,
    /// Trials of this iteration rejected because their hull inside rows cannot span a full-dimensional hull.
    /// They are not unavailable trials, and they keep `trimming_search_complete` true.
    pub trimming_rank_deficient_trials: usize,
    /// Local proposal/filler rows plus full-design minimum-padding supplements used during this iteration.
    pub sampler_proposals: usize,
    /// Measured stage durations, with the stage definitions of `IterationTimings`.
    /// Component trimming measures its selected regions inside `trim` when `retain_trimming` keeps the trim,
    /// when leanness does not follow every trim, or when a custom trimmer runs. Otherwise `measure` holds them.
    pub timings: IterationTimings,
}

impl ComponentIterationRecord {
    /// Return whether the trim of this iteration removed every requested exclusion: `Some(true)` when
    /// `residual_exclusion_indices` is empty, `Some(false)` when a row remains, and `None` when trimming did not run.
    pub fn all_requested_exclusions_removed(&self) -> Option<bool> {
        self.residual_exclusion_indices.as_ref().map(Vec::is_empty)
    }
}

/// Result of a component run: the last accepted regions and all requested run evidence.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentOptimizationResult {
    /// Every custom strategy invocation, including interrupted validation, independent of history retention.
    pub trimming_strategy_work: Vec<crate::component_strategies::ComponentStrategyWork>,
    /// Completion signal of final leanness after any ordinary run termination, when configured and evidence exists.
    pub final_leanness_status: Option<ComponentTrimStatus>,
    /// Optional complete final leanness result, controlled by `retain_trimming`.
    pub final_leanness: Option<ComponentLeannessResult>,
    /// Actual convex geometry-comparison solver calls, independent of retained iterations.
    pub geometry_linear_programs: usize,
    /// One provider-work observation per custom geometry comparison, independent of history retention.
    /// None records a provider comparison without work evidence. Its missing counters remain unknown.
    pub provider_geometry_work: Vec<Option<DynamicWorkEvidence>>,
    /// Actual completed geometry-comparison simplex pivots.
    pub geometry_linear_program_iterations: usize,
    /// Actual reconstructed comparison vertices/intersections and partition pieces examined.
    pub geometry_cells: usize,
    /// Actual individual/combined leanness trials across iteration and final passes.
    pub leanness_candidates: usize,
    /// Accepted leanness cut descriptions across iteration and final passes.
    pub leanness_cuts: usize,
    /// Combined leanness updates across iteration and final passes. None when leanness never ran.
    pub leanness_combined_updates: Option<usize>,
    /// Leanness updates applied right after one exclusion, across iteration and final passes. None when leanness never ran.
    pub leanness_per_removal_updates: Option<usize>,
    /// Fallbacks from failed combined leanness updates, across iteration and final passes. None when leanness never ran.
    pub leanness_combined_update_fallbacks: Option<usize>,
    /// Initial regions copied before growth.
    pub initial_regions: Vec<Region>,
    /// Outer full-design domain.
    pub design_space: DesignBox,
    /// Ordered complete coordinate partition.
    pub component_layout: ComponentLayout,
    /// Last accepted concrete region product.
    pub candidate_regions: Vec<Region>,
    /// Requested run controls, copied before the run. They can configure a new run, where an edit of a generic field,
    /// such as `maximum_iterations`, takes effect.
    pub options: ComponentSsoOptions,
    /// Effective run controls: the settings that the run executed, from `options.effective_options()`. They state the
    /// allocated phase limits, the executed sample schedules, and the clipped initial growth rate. They are a record,
    /// not a template: their explicit phase fields take precedence over a later edit of `maximum_iterations`.
    pub effective_options: ComponentSsoOptions,
    /// Value of `DesignEvaluator::snapshot`, taken once after the input checks and before the first batch, also when
    /// no batch runs. `None` when the evaluator supplies no snapshot, as closures do. The value is not serialized.
    #[serde(skip)]
    pub evaluator_snapshot: Option<EvaluationMetadata>,
    /// Optional retained completed iteration records.
    pub iterations: Vec<ComponentIterationRecord>,
    /// Actual completed model iterations, independent of retention.
    pub n_iterations: usize,
    /// Actual full-design evaluator rows, including unsuitable samples.
    pub evaluated_rows: usize,
    /// Actual evaluator calls.
    pub evaluation_batches: usize,
    /// Actual local proposal/filler rows and minimum-padding supplements, including interrupted sampling work.
    pub sampler_proposals: usize,
    /// Run stop reason. The variants of [`ComponentTerminationReason`] state their meaning.
    pub termination_reason: ComponentTerminationReason,
    /// All applicable stopping facts in priority order. The first entry is `termination_reason`, with one
    /// exception given at the end. The order is stopped, not-run, no-valid-sample, consolidation-complete, exploration-converged, work and
    /// geometry facts, then row caps: the total cap, then the consolidation cap, or the exploration cap of a run
    /// without consolidation. `IterationLimit` applies when no other fact does. `GeometryIncomplete` comes last,
    /// and it replaces a sole `IterationLimit` as `termination_reason`.
    pub termination_reasons: Vec<ComponentTerminationReason>,
    /// Work counts and independent run facts: evaluated rows and batches per phase, exhausted caps and limits,
    /// purity, convergence, the last batch, and incomplete trimming searches. Filled also without retained iterations.
    pub operation_summary: SsoOperationSummary,
    /// A useful accepted evaluated row remains inside every returned region.
    pub has_useful_retained_evidence: bool,
    /// Retained unavailable geometry status, including incomplete searches that allowed later iterations.
    pub geometry_status: Option<GeometryStatus>,
    /// Product of defined final component measures. None means geometry or its measure remains unavailable.
    pub final_measure: Option<f64>,
    /// Per-component final measure estimates and uncertainty. Empty when initial measurement was unavailable.
    /// Estimate `i` used the seed `trimming.measure.seed + i` (its `seed` field), so `estimate_measure` of
    /// `candidate_regions[i]` with that seed and the same sample count reproduces it.
    pub final_component_measures: Vec<MeasureEstimate>,
    /// Complete run elapsed seconds, from after the input checks until the result is built.
    pub elapsed_seconds: f64,
    /// Seconds of the final processing after the phase loops, and of the final leanness within it. The final
    /// leanness time includes the measure of the lean regions. It is available also without `retain_trimming`.
    pub finalization_timings: FinalizationTimings,
    /// Explicit generator seed/algorithm for the seeded entry point, otherwise None.
    pub random_provenance: Option<RandomProvenance>,
    /// Copy of the run generator after option and input validation and before the first draw.
    /// `None` when the generator is not a `ChaCha8Rng`, because the run cannot copy an unknown generator's state.
    /// Replay: passing `result.initial_rng_state.clone()` as the generator, with the same inputs, options,
    /// callbacks, and a deterministic evaluator, repeats the run. The component measure estimates never draw from
    /// the run generator: component `i` estimates with the seed `trimming.measure.seed + i`, which the copied options
    /// and `MeasureEstimate::seed` record.
    pub initial_rng_state: Option<ChaCha8Rng>,
}

/// Replace full-design candidate sampling while keeping row alignment, membership, and bounded work explicit.
pub trait ComponentSampler {
    /// Return finite full-design rows and optional padding under the supplied proposal and batch caps.
    /// Complete output has exactly `count` product-member rows. Limited output may contain a shorter valid prefix.
    fn sample(
        &mut self,
        regions: &[Region],
        layout: &ComponentLayout,
        count: usize,
        rng: &mut dyn RngCore,
        controls: &RegionSamplingOptions,
    ) -> Result<RegionSamplingResult>;
}

impl<F> ComponentSampler for F
where
    F: FnMut(
        &[Region],
        &ComponentLayout,
        usize,
        &mut dyn RngCore,
        &RegionSamplingOptions,
    ) -> Result<RegionSamplingResult>,
{
    /// Invoke the mutable sampling closure with the active product and local work controls.
    fn sample(
        &mut self,
        regions: &[Region],
        layout: &ComponentLayout,
        count: usize,
        rng: &mut dyn RngCore,
        controls: &RegionSamplingOptions,
    ) -> Result<RegionSamplingResult> {
        self(regions, layout, count, rng, controls)
    }
}

/// Checked candidate-complement sampling available to custom boundary-shape strategies.
pub struct ComponentShapeControls<'a> {
    /// Applicable proposal and batch caps. Boundary shape output never includes padding.
    pub sampling: &'a RegionSamplingOptions,
    sampler: &'a mut Option<&'a mut dyn ComponentSampler>,
}

impl ComponentShapeControls<'_> {
    /// Draw `count` full product-member rows through the selected candidate sampler, with no padding.
    /// This applies the mandatory minimum-work precheck and validates every returned row and count.
    pub fn sample_complements(
        &mut self,
        regions: &[Region],
        layout: &ComponentLayout,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<RegionSamplingResult> {
        let controls = RegionSamplingOptions {
            maximum_padding: 0,
            ..self.sampling.clone()
        };
        let mut borrowed_rng = rng;
        sample_components_checked(
            regions,
            layout,
            count,
            &mut borrowed_rng,
            &controls,
            self.sampler,
        )
    }
}

/// Replace unevaluated boundary-shape construction. Inserted shape rows need not belong to the current region.
pub trait ComponentShapeSampler {
    /// Return finite full-design rows inside the combined proposal box, with no padding and explicit work counts.
    /// Use `controls.sample_complements` when feasible complement coordinates are needed.
    fn sample(
        &mut self,
        regions: &[Region],
        layout: &ComponentLayout,
        shape_type: ComponentShapeType,
        rng: &mut dyn RngCore,
        controls: &mut ComponentShapeControls<'_>,
    ) -> Result<RegionSamplingResult>;
}

impl<F> ComponentShapeSampler for F
where
    F: FnMut(
        &[Region],
        &ComponentLayout,
        ComponentShapeType,
        &mut dyn RngCore,
        &mut ComponentShapeControls<'_>,
    ) -> Result<RegionSamplingResult>,
{
    /// Invoke the boundary-shape closure with checked candidate-complement controls.
    fn sample(
        &mut self,
        regions: &[Region],
        layout: &ComponentLayout,
        shape_type: ComponentShapeType,
        rng: &mut dyn RngCore,
        controls: &mut ComponentShapeControls<'_>,
    ) -> Result<RegionSamplingResult> {
        self(regions, layout, shape_type, rng, controls)
    }
}

/// Custom strategies of a component run. A `None` field keeps the built-in behavior.
///
/// The run checks the output of every callback before it uses it.
#[derive(Default)]
pub struct ComponentSsoCallbacks<'a> {
    /// Whole trimmer and cut, component, and pass rankings. The run checks their output and counts the work.
    pub trimming: crate::component_strategies::ComponentTrimmingStrategies<'a>,
    /// Observe each completed iteration, also without history retention.
    pub progress: Option<&'a mut ComponentProgress<'a>>,
    /// Replace candidate sampling. The run checks product membership and the returned work counts.
    pub sampler: Option<&'a mut dyn ComponentSampler>,
    /// Replace fresh padding from the combined proposal box. Output must contain the exact requested finite rows.
    pub padding_sampler: Option<&'a mut dyn BoxSampler>,
    /// Replace full-design boundary shapes. The run checks proposal-box membership and excludes padding.
    pub shape_sampler: Option<&'a mut dyn ComponentShapeSampler>,
    /// Replace the built-in growth multiplier. The configured purity, multiplier, and growth bounds still apply.
    pub growth_adaptation: Option<&'a mut BoxGrowthAdaptation<'a>>,
    /// Replace the performance good/bad ranking functions independently. Labels remain deficit-based.
    /// Physical rows get no score, so the run takes no physical scorer.
    pub scorers: PerformanceScorers<'a>,
    /// Replace complete local exclusion permutations in the greedy trimmer.
    pub ordering: Option<&'a mut dyn BoxOrdering>,
    /// Replace the leanness order, independently of `ordering`. It must return one order. `None` uses
    /// `options.trimming.leanness_order`.
    pub leanness_ordering: Option<&'a mut dyn BoxOrdering>,
    /// Replace the exploration geometry comparison with a custom function.
    /// It receives the previous and the trimmed regions, and it must return a finite nonnegative value.
    pub geometry_change: Option<&'a mut ComponentGeometryChange<'a>>,
}

/// Mutable comparison of the previous and the trimmed component regions. It returns one finite nonnegative change.
pub type ComponentGeometryChange<'a> = dyn FnMut(&[Region], &[Region]) -> Result<f64> + 'a;

/// Validate callback result arrays and applicable caps before any evaluator call.
fn validate_component_sample(
    result: &RegionSamplingResult,
    layout: &ComponentLayout,
    controls: &RegionSamplingOptions,
) -> Result<()> {
    validate_samples(result.samples.view(), layout.dimension)?;
    validate_samples(result.padding_samples.view(), layout.dimension)?;
    if !result.elapsed_seconds.is_finite()
        || result.elapsed_seconds < 0.0
        || result.samples.nrows() > result.requested
        || (result.termination == RegionSamplingTermination::Complete
            && result.samples.nrows() != result.requested)
        || result.padding_samples.nrows() > controls.maximum_padding
        || controls
            .maximum_evaluations
            .is_some_and(|cap| result.attempted_count > cap)
    {
        return Err(DesignOptError::InvalidInput(
            "component sampler output violates counts, duration, or work caps".into(),
        ));
    }
    Ok(())
}

/// Apply mandatory preflight work checks, call the selected candidate sampler, and verify its actual geometry labels.
fn sample_components_checked(
    regions: &[Region],
    layout: &ComponentLayout,
    count: usize,
    rng: &mut impl Rng,
    controls: &RegionSamplingOptions,
    sampler: &mut Option<&mut dyn ComponentSampler>,
) -> Result<RegionSamplingResult> {
    let minimum = count
        .checked_mul(regions.len())
        .ok_or_else(|| DesignOptError::InvalidInput("minimum sampling work overflowed".into()))?;
    if controls
        .maximum_evaluations
        .is_some_and(|cap| minimum > cap)
    {
        return Ok(RegionSamplingResult {
            samples: Array2::zeros((0, layout.dimension)),
            padding_samples: Array2::zeros((0, layout.dimension)),
            requested: count,
            attempted_count: 0,
            batches: 0,
            direction_draws: 0,
            termination: RegionSamplingTermination::ProposalLimit,
            history: None,
            elapsed_seconds: 0.0,
        });
    }
    let native_membership_checked = sampler.is_none()
        && regions
            .iter()
            .all(|region| !matches!(region, Region::Dynamic(_)));
    let result = if let Some(sampler) = sampler.as_mut() {
        sampler.sample(regions, layout, count, rng, controls)?
    } else {
        sample_individual_feasible(regions, layout, count, rng, controls)?
    };
    validate_component_sample(&result, layout, controls)?;
    if result.requested != count {
        return Err(DesignOptError::InvalidInput(
            "candidate sampler requested count must match its input".into(),
        ));
    }
    for (component, region) in regions.iter().enumerate() {
        let local = result.samples.select(Axis(1), &layout.indices[component]);
        if region
            .bounds()
            .contains(local.view())?
            .iter()
            .any(|inside| !inside)
        {
            return Err(DesignOptError::InvalidInput(
                "candidate sampler returned a design outside its declared component domain".into(),
            ));
        }
    }
    if (!native_membership_checked
        && intersect_membership(
            &component_membership(regions, layout, result.samples.view()).map_err(region_error)?,
            result.samples.nrows(),
        )
        .iter()
        .any(|inside| !inside))
        || combined_sampling_box(regions, layout)?
            .contains(result.padding_samples.view())?
            .iter()
            .any(|inside| !inside)
    {
        return Err(DesignOptError::InvalidInput(
            "candidate sampler returned an outside design or padding outside its proposal box"
                .into(),
        ));
    }
    Ok(result)
}

/// Observe one completed iteration. Return true to stop normally after retaining its accepted geometry.
pub type ComponentProgress<'a> = dyn FnMut(&ComponentIterationRecord) -> bool + 'a;

/// Optimize a product of component regions with a caller-owned random generator.
///
/// The [module documentation](self) describes one iteration. The result holds the last accepted regions, the
/// termination signals, the work counts, and the requested diagnostics. A budget stop is no error: it keeps the
/// last accepted regions. The generator type must own its state (`'static`). After the input checks and before
/// the first draw, the run copies a `ChaCha8Rng` generator into `initial_rng_state`; another generator type
/// gives `None`. Then it records `options.effective_options()` in `effective_options` and calls
/// `evaluator.snapshot()` once for `evaluator_snapshot`, also when no batch runs.
///
/// # Errors
///
/// - `InvalidInput` for a partial layout, regions whose domains do not match the projected `design_space`,
///   and invalid `options`.
/// - Every error of the evaluator and of its snapshot, and every provider error of a dynamic region.
pub fn optimize_components(
    evaluator: &mut impl DesignEvaluator,
    initial_regions: &[Region],
    design_space: &DesignBox,
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    rng: &mut (impl Rng + 'static),
) -> Result<ComponentOptimizationResult> {
    optimize_components_with(
        evaluator,
        initial_regions,
        design_space,
        layout,
        options,
        rng,
        None,
    )
}

/// Run [`optimize_components`] with the generator `ChaCha8Rng::seed_from_u64(seed)`.
///
/// The same seed, inputs, and deterministic evaluator repeat the run. `random_provenance` records the seed.
///
/// # Errors
///
/// The errors of [`optimize_components`].
pub fn optimize_components_seeded(
    evaluator: &mut impl DesignEvaluator,
    initial_regions: &[Region],
    design_space: &DesignBox,
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    seed: u64,
) -> Result<ComponentOptimizationResult> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut result = optimize_components(
        evaluator,
        initial_regions,
        design_space,
        layout,
        options,
        &mut rng,
    )?;
    result.random_provenance = Some(RandomProvenance {
        algorithm: "ChaCha8Rng".into(),
        seed,
    });
    Ok(result)
}

/// Run [`optimize_components`] and call an optional progress callback after each completed iteration.
///
/// The callback can stop the run (see [`ComponentProgress`]). Stored arrays and work counters do not depend on
/// the callback. An unavailable initial measure returns a typed stop, unchanged regions, no final measure, and
/// zero work counts.
///
/// # Errors
///
/// The errors of [`optimize_components`].
pub fn optimize_components_with(
    evaluator: &mut impl DesignEvaluator,
    initial_regions: &[Region],
    design_space: &DesignBox,
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    rng: &mut (impl Rng + 'static),
    mut progress: Option<&mut ComponentProgress<'_>>,
) -> Result<ComponentOptimizationResult> {
    let mut observe = |record: &ComponentIterationRecord| {
        progress.as_mut().is_some_and(|callback| callback(record))
    };
    let mut callbacks = ComponentSsoCallbacks {
        progress: Some(&mut observe),
        ..ComponentSsoCallbacks::default()
    };
    optimize_components_with_callbacks(
        evaluator,
        initial_regions,
        design_space,
        layout,
        options,
        rng,
        &mut callbacks,
    )
}

/// Run [`optimize_components`] with the custom strategies of [`ComponentSsoCallbacks`].
///
/// The run checks the output of every callback. The result signals are those of [`optimize_components`].
///
/// # Errors
///
/// The errors of [`optimize_components`], every callback error, and `InvalidInput` for callback output that
/// fails its checks.
pub fn optimize_components_with_callbacks(
    evaluator: &mut impl DesignEvaluator,
    initial_regions: &[Region],
    design_space: &DesignBox,
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    rng: &mut (impl Rng + 'static),
    callbacks: &mut ComponentSsoCallbacks<'_>,
) -> Result<ComponentOptimizationResult> {
    run_components(
        evaluator,
        initial_regions,
        true,
        design_space,
        layout,
        options,
        rng,
        callbacks,
    )
}

/// Optimize component regions from one numeric seed box.
///
/// `initial` is a finite full-design box inside `design_space`, and `kinds` holds one region type per component.
/// A zero-width interval needs a positive effective growth rate when exploration runs.
/// The seed defines no earlier solution space, so the first accepted batch makes no geometry comparison and cannot converge.
/// The result signals are those of [`optimize_components`].
///
/// # Errors
///
/// The errors of [`initialize_component_regions`] and [`optimize_components_with_callbacks`], and
/// `InvalidInput` for a zero-width seed interval without a positive effective growth rate.
#[allow(
    clippy::too_many_arguments,
    reason = "The seed, the domain, the layout, the region kinds, and the callbacks are independent inputs."
)]
pub fn optimize_components_from_box(
    evaluator: &mut impl DesignEvaluator,
    initial: &DesignBox,
    design_space: &DesignBox,
    layout: &ComponentLayout,
    kinds: &[ComponentRegionKind],
    options: &ComponentSsoOptions,
    rng: &mut (impl Rng + 'static),
    callbacks: &mut ComponentSsoCallbacks<'_>,
) -> Result<ComponentOptimizationResult> {
    options.validate_numeric_seed(initial)?;
    let regions = initialize_component_regions(
        initial,
        design_space,
        layout,
        kinds,
        &options.trimming.geometry_work,
    )?;
    run_components(
        evaluator,
        &regions,
        false,
        design_space,
        layout,
        options,
        rng,
        callbacks,
    )
}

/// Detail text of the record that a component run writes when a sampler stops at its proposal or batch cap.
const SAMPLING_LIMIT_TEXT: &str =
    "candidate-region sampling limit reached before filling the sample";

/// Run the component workflow. `seed_defined` is false for a numeric seed, which is not yet a solution space.
#[allow(
    clippy::too_many_arguments,
    reason = "The seed state joins the inputs of the public entry points."
)]
fn run_components(
    evaluator: &mut impl DesignEvaluator,
    initial_regions: &[Region],
    seed_defined: bool,
    design_space: &DesignBox,
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    rng: &mut (impl Rng + 'static),
    callbacks: &mut ComponentSsoCallbacks<'_>,
) -> Result<ComponentOptimizationResult> {
    options.validate()?;
    validate_regions(initial_regions, layout, Some(design_space))?;
    for region in initial_regions {
        if let Some(dynamic) = region.as_dynamic() {
            dynamic
                .require_component_capabilities()
                .map_err(|error| match error {
                    RegionError::GeometryUnavailable {
                        status: GeometryStatus::CapabilityUnavailable,
                        message,
                    } => DesignOptError::InvalidInput(message),
                    other => region_error(other),
                })?;
            if callbacks.sampler.is_none()
                && !dynamic.capabilities().sampling
                && !dynamic.capabilities().rejection_sampling
            {
                return Err(DesignOptError::InvalidInput(
                    "dynamic component has no default sampling capability or custom sampler".into(),
                ));
            }
        }
    }
    // The checks above draw nothing, so this copy is the state before the first draw of the run.
    let initial_rng_state = crate::models::initial_generator_state(rng);
    let start = Instant::now();
    // The run record states the executed options next to the requested ones.
    let effective_options = options.effective_options()?;
    // The snapshot records evaluator values before the first batch, also when no batch runs.
    let evaluator_snapshot = evaluator.snapshot()?;
    // Iteration limits come only from the iteration options; evaluation caps only cap.
    let (exploration_iterations, consolidation_iterations) = options.phase_iterations()?;
    // The operation summary compares the run facts with the caps and the effective phase limits.
    let summarize = |facts: &TerminationFacts| {
        facts.summary(
            options.maximum_function_evaluations,
            [
                options.maximum_exploration_evaluations,
                options.maximum_consolidation_evaluations,
            ],
            (exploration_iterations, consolidation_iterations),
        )
    };
    let mut regions = initial_regions.to_vec();
    let mut iterations = Vec::new();
    let initial_measurement = measure_checked(
        &regions,
        &options.trimming.measure,
        &options.trimming.geometry_work,
    );
    let mut measures = match initial_measurement {
        Ok(value) => value,
        Err(RegionError::GeometryUnavailable { status, .. }) => {
            // No batch runs. Final processing is the time from the failed measurement to the record.
            let finalization_start = Instant::now();
            return Ok(ComponentOptimizationResult {
                trimming_strategy_work: Vec::new(),
                final_leanness_status: None,
                final_leanness: None,
                leanness_candidates: 0,
                geometry_linear_programs: 0,
                provider_geometry_work: Vec::new(),
                geometry_linear_program_iterations: 0,
                geometry_cells: 0,
                leanness_cuts: 0,
                leanness_combined_updates: None,
                leanness_per_removal_updates: None,
                leanness_combined_update_fallbacks: None,
                initial_regions: initial_regions.to_vec(),
                design_space: design_space.clone(),
                component_layout: layout.clone(),
                candidate_regions: regions,
                options: options.clone(),
                effective_options,
                evaluator_snapshot,
                iterations,
                n_iterations: 0,
                evaluated_rows: 0,
                evaluation_batches: 0,
                sampler_proposals: 0,
                termination_reason: ComponentTerminationReason::NotRun,
                termination_reasons: vec![
                    ComponentTerminationReason::NotRun,
                    geometry_termination(status),
                ],
                // No batch ran, so every count is zero and only a zero limit or a zero cap is exhausted.
                operation_summary: summarize(&TerminationFacts::default()),
                has_useful_retained_evidence: false,
                geometry_status: Some(status),
                final_measure: None,
                final_component_measures: Vec::new(),
                // The finalization time is read first, so it stays within the run time read next.
                finalization_timings: FinalizationTimings {
                    leanness: None,
                    total: finalization_start.elapsed().as_secs_f64(),
                },
                elapsed_seconds: start.elapsed().as_secs_f64(),
                random_provenance: None,
                initial_rng_state,
            });
        }
        Err(error) => return Err(region_error(error)),
    };
    let mut evaluated_rows = 0usize;
    let mut calls = 0usize;
    let mut sampler_proposals = 0usize;
    let mut n_iterations = 0usize;
    let mut termination = ComponentTerminationReason::NotRun;
    let mut geometry_status = None;
    let mut rate = if options.adaptive_growth {
        options
            .growth_rate
            .clamp(options.minimum_growth_rate, options.maximum_growth_rate)
    } else {
        options.growth_rate
    };
    let mut facts = TerminationFacts::default();

    // Accepted state: whether the regions are defined, earlier evaluated rows for reuse, and the latest evaluated rows.
    let mut regions_defined = seed_defined;
    let mut previous_evaluated: Option<ComponentTrimData> = None;
    let mut last_trimming_data: Option<ComponentTrimData> = None;
    let mut geometry_linear_programs = 0usize;
    let mut provider_geometry_work = Vec::new();
    let mut trimming_strategy_work = Vec::new();
    let mut geometry_linear_program_iterations = 0usize;
    let mut geometry_cells = 0usize;
    let mut leanness_candidates = 0usize;
    let mut leanness_cuts = 0usize;
    let mut leanness_updates = LeannessUpdateTotals::default();
    // Whether any completed iteration had an acceptable row. It decides the final warning, also without history.
    let mut any_acceptable = false;
    facts.has_consolidation = consolidation_iterations > 0;
    'phases: for (phase, maximum) in [
        (OptimizationPhase::Exploration, exploration_iterations),
        (OptimizationPhase::Consolidation, consolidation_iterations),
    ] {
        if phase == OptimizationPhase::Consolidation && options.reuse_previous_samples {
            // Consolidation starts from the last accepted exploration rows.
            previous_evaluated = last_trimming_data.clone();
        }
        let mut phase_evaluations = 0usize;
        let phase_cap = if phase == OptimizationPhase::Exploration {
            options.maximum_exploration_evaluations
        } else {
            options.maximum_consolidation_evaluations
        };
        let phase_index = if phase == OptimizationPhase::Exploration {
            0
        } else {
            1
        };
        for iteration in 0..maximum {
            let executed_rate = rate;
            let requested = options.sample_count(phase, iteration)?;
            let (minimum_padding, maximum_padding) = options.padding_limits(iteration)?;
            // Whole-batch admission: the batch runs only when it fits every remaining cap. Both caps are tested,
            // so the classification and the summary know each cap that refused it.
            let phase_refused =
                phase_cap.is_some_and(|cap| requested > cap.saturating_sub(phase_evaluations));
            let total_refused = options
                .maximum_function_evaluations
                .is_some_and(|cap| requested > cap.saturating_sub(evaluated_rows));
            if phase_refused || total_refused {
                facts.phase_refused[phase_index] |= phase_refused;
                facts.total_refused |= total_refused;
                break;
            }
            let prior_regions = regions.clone();
            let pre_growth_measure =
                proposal_product_measure(&regions, &measures).map_err(region_error)?;
            let iteration_start = Instant::now();
            let mut timings = IterationTimings::default();
            let stage = Instant::now();
            let before = if phase == OptimizationPhase::Exploration {
                match regions
                    .iter()
                    .map(|region| region.expanded(rate, &options.trimming.geometry_work))
                    .collect::<RegionResult<Vec<_>>>()
                {
                    Ok(value) => value,
                    Err(RegionError::GeometryUnavailable { status, .. }) => {
                        termination = geometry_termination(status);
                        geometry_status = Some(status);
                        break 'phases;
                    }
                    Err(error) => return Err(region_error(error)),
                }
            } else {
                regions.clone()
            };
            // The grown regions are measured inside `grow`. Consolidation does not grow, so its pre-trim
            // measure belongs to `measure`.
            let measure_stage = Instant::now();
            // In consolidation `before` is a copy of `regions`, and `measures` holds their checked measures from
            // the same controls. An exact native measure gives the same estimate, bit for bit, on a new call,
            // so it is reused. A Monte Carlo estimate or a dynamic measure is requested again, as before.
            let reuse_measures = phase == OptimizationPhase::Consolidation
                && regions
                    .iter()
                    .zip(&measures)
                    .all(|(region, measure)| measure.exact && !region.is_dynamic());
            let measured_before = if reuse_measures {
                Ok(measures.clone())
            } else {
                measure_checked(
                    &before,
                    &options.trimming.measure,
                    &options.trimming.geometry_work,
                )
            };
            let measures_before = match measured_before {
                Ok(value) => value,
                Err(RegionError::GeometryUnavailable { status, .. }) => {
                    termination = geometry_termination(status);
                    geometry_status = Some(status);
                    break 'phases;
                }
                Err(error) => return Err(region_error(error)),
            };
            if phase == OptimizationPhase::Exploration {
                timings.grow = Some(stage.elapsed().as_secs_f64());
            } else {
                timings.measure = Some(measure_stage.elapsed().as_secs_f64());
            }
            let stage = Instant::now();
            let sampling_controls = RegionSamplingOptions {
                maximum_padding: if options.use_padding {
                    maximum_padding.unwrap_or(usize::MAX)
                } else {
                    0
                },
                ..options.sampling.clone()
            };
            let mut sampled = sample_components_checked(
                &before,
                layout,
                requested,
                rng,
                &sampling_controls,
                &mut callbacks.sampler,
            )?;
            sampler_proposals += sampled.attempted_count;
            if sampled.termination != RegionSamplingTermination::Complete
                || sampled.samples.nrows() != requested
            {
                log::warn!(
                    "component SSO {} iteration {} stopped at a sampling limit: {SAMPLING_LIMIT_TEXT}",
                    phase.as_str(),
                    iteration + 1
                );
                termination = ComponentTerminationReason::WorkLimit;
                break 'phases;
            }
            if options.use_padding && sampled.padding_samples.nrows() < minimum_padding {
                let missing = minimum_padding - sampled.padding_samples.nrows();
                if sampling_controls
                    .maximum_evaluations
                    .is_some_and(|cap| missing > cap.saturating_sub(sampled.attempted_count))
                {
                    termination = ComponentTerminationReason::WorkLimit;
                    break 'phases;
                }
                let bounds = combined_sampling_box(&before, layout)?;
                let supplement = if let Some(sampler) = callbacks.padding_sampler.as_mut() {
                    sampler.sample(&bounds, missing, rng)?
                } else {
                    sample_box(&bounds, missing, rng)?
                };
                validate_samples(supplement.view(), layout.dimension)?;
                if supplement.nrows() != missing
                    || bounds
                        .contains(supplement.view())?
                        .iter()
                        .any(|inside| !inside)
                {
                    return Err(DesignOptError::InvalidInput(
                        "padding sampler must return the requested rows inside the proposal box"
                            .into(),
                    ));
                }
                sampled.batches += 1;
                sampled.padding_samples = append_rows(&sampled.padding_samples, supplement.view())?;
                sampled.attempted_count += missing;
                sampler_proposals += missing;
            }
            timings.generate = Some(stage.elapsed().as_secs_f64());
            let mut iteration_proposals = sampled.attempted_count;
            let stage = Instant::now();
            let evaluation = evaluator.evaluate(sampled.samples.view())?;
            evaluated_rows += sampled.samples.nrows();
            phase_evaluations += sampled.samples.nrows();
            facts.phase_rows[phase_index] = phase_evaluations;
            // The batch reached the evaluator, so it is an evaluated batch of its phase, also when a later
            // sampling or trimming limit stops the iteration before its record.
            facts.phase_iterations[phase_index] += 1;
            calls += 1;
            if evaluation.n_samples() != sampled.samples.nrows() {
                return Err(DesignOptError::Evaluation(
                    "component evaluator must return one row per design".into(),
                ));
            }
            timings.evaluate = Some(stage.elapsed().as_secs_f64());
            let stage = Instant::now();
            let labels = label_evaluation_with_callbacks(
                &evaluation,
                options.requirement_space,
                &options.performance_scoring,
                options
                    .performance_weights
                    .as_ref()
                    .map(|weights| weights.view()),
                callbacks
                    .scorers
                    .performance_good
                    .as_mut()
                    .map(|callback| &mut **callback as &mut dyn DeficitScore),
                callbacks
                    .scorers
                    .performance_bad
                    .as_mut()
                    .map(|callback| &mut **callback as &mut dyn DeficitScore),
            )?;
            timings.label = Some(stage.elapsed().as_secs_f64());
            let stage = Instant::now();
            let good = labels.is_good_performance.iter().filter(|v| **v).count();
            let physically_feasible = labels.is_physically_feasible.iter().filter(|v| **v).count();
            let acceptable = labels.is_acceptable.iter().filter(|v| **v).count();
            let useful = labels.is_useful.iter().filter(|v| **v).count();
            let jointly = labels
                .is_acceptable
                .iter()
                .zip(&labels.is_useful)
                .filter(|(a, u)| **a && **u)
                .count();
            let purity = acceptable as f64 / sampled.samples.nrows() as f64;
            timings.count = Some(stage.elapsed().as_secs_f64());
            facts.last_batch_invalid = jointly == 0;
            log::debug!(
                "component SSO {} iteration {} counts: samples={} padding={} good={good} physically_feasible={physically_feasible} acceptable={acceptable} useful={useful} joint={jointly}",
                phase.as_str(),
                iteration + 1,
                sampled.samples.nrows(),
                sampled.padding_samples.nrows()
            );
            let rollback = jointly == 0
                || (phase == OptimizationPhase::Exploration
                    && options.adaptive_growth
                    && purity < options.minimum_purity_reset);
            let mut trim = None;
            let mut iteration_strategy_work = None;
            let mut lean_result = None;
            let mut preparation: Option<PreparedComponentEvidence> = None;
            let mut stop_after = false;
            let mut phase_converged = false;
            // Facts of `SsoOperationSummary::trimming_search_incomplete`: the trim stopped at the pass cap, or a
            // geometry work limit occurred in the trim.
            let mut trim_pass_cap = false;
            let mut trim_work_limit = false;
            let purity_satisfied = phase == OptimizationPhase::Consolidation
                && !rollback
                && purity >= options.consolidation_purity;
            if phase == OptimizationPhase::Consolidation {
                facts.consolidation_pure = purity_satisfied;
            }
            let mut next_rate = rate;
            let mut growth_rate_update = None;
            let mut growth_rate_after_rollback = None;
            if phase == OptimizationPhase::Exploration {
                let stage = Instant::now();
                let grown =
                    proposal_product_measure(&before, &measures_before).map_err(region_error)?;
                let (next, update) = update_component_growth(
                    rate,
                    rollback,
                    purity,
                    grown,
                    pre_growth_measure,
                    layout.dimension,
                    options,
                    &mut callbacks.growth_adaptation,
                )?;
                next_rate = next;
                growth_rate_update = Some(update);
                if update == GrowthRateUpdate::ReducedAfterRollback {
                    growth_rate_after_rollback = Some(next);
                }
                timings.adapt_growth_rate = Some(stage.elapsed().as_secs_f64());
            }
            if rollback {
                log::warn!(
                    "component SSO {} iteration {} kept the prior regions because the sample was unsuitable for trimming{}",
                    phase.as_str(),
                    iteration + 1,
                    crate::workflow::rollback_rate_text(growth_rate_after_rollback)
                );
            }
            let mut pure_reused = 0;

            if rollback {
                if phase == OptimizationPhase::Consolidation {
                    facts.invalid_sample = true;
                    stop_after = true;
                }
            } else if purity_satisfied {
                regions = before.clone();
                measures = measures_before.clone();
                let fresh = evaluated_evidence(sampled.samples.view(), &labels);
                let considered = if options.reuse_previous_samples
                    && let Some(previous) = &previous_evaluated
                {
                    append_reused_rows(previous, &fresh, options.maximum_reused_samples)?
                } else {
                    fresh
                };
                pure_reused = considered.samples.nrows() - sampled.samples.nrows();
                if options.reuse_previous_samples {
                    previous_evaluated = Some(considered.clone());
                }
                let considered = &*last_trimming_data.insert(considered);
                if options.apply_leanness == LeannessPolicy::Always {
                    let stage = Instant::now();
                    let (lean, measure_seconds) = apply_component_leanness(
                        &mut regions,
                        &mut measures,
                        layout,
                        considered,
                        &options.trimming,
                        rng,
                        callbacks
                            .leanness_ordering
                            .as_mut()
                            .map(|ordering| &mut **ordering as &mut dyn BoxOrdering),
                    )?;
                    leanness_candidates += lean.candidates_evaluated;
                    leanness_cuts += lean.cuts_applied;
                    leanness_updates.add(&lean);
                    if !lean.search_complete {
                        note_incomplete_trim(&mut facts, lean.status);
                    }
                    geometry_status = geometry_status.or(lean.geometry_status);
                    timings.leanness =
                        Some((stage.elapsed().as_secs_f64() - measure_seconds).max(0.0));
                    *timings.measure.get_or_insert(0.0) += measure_seconds;
                    lean_result = Some(lean);
                }
                phase_converged = !options.fixed_consolidation_iterations;
                if phase_converged {
                    termination = if phase == OptimizationPhase::Consolidation {
                        ComponentTerminationReason::ConsolidationComplete
                    } else {
                        ComponentTerminationReason::ExplorationConverged
                    };
                }
            } else {
                let stage = Instant::now();
                let mut prepared = prepare_component_evidence(
                    phase,
                    sampled.samples.view(),
                    &labels,
                    sampled.padding_samples.view(),
                    &before,
                    layout,
                    options,
                    rng,
                    previous_evaluated.as_ref(),
                    callbacks,
                )?;
                sampler_proposals += prepared.sampler_proposals;
                iteration_proposals += prepared.sampler_proposals;
                // The shape stage is `None` when the phase has no shape policy, so the shape sampler did not run.
                timings.shape = prepared.shape_seconds;
                timings.prepare = Some(
                    (stage.elapsed().as_secs_f64() - prepared.shape_seconds.unwrap_or(0.0))
                        .max(0.0),
                );
                if !prepared.complete {
                    log::warn!(
                        "component SSO {} iteration {} stopped at a sampling limit: {SAMPLING_LIMIT_TEXT}",
                        phase.as_str(),
                        iteration + 1
                    );
                    termination = ComponentTerminationReason::WorkLimit;
                    break 'phases;
                }
                let stage = Instant::now();
                let configured = callbacks.trimming.is_configured();
                // Leanness replaces the trimmed regions when it runs after every trim, and no retained
                // record shows the trim measure. The native trim then skips that measure, the largest
                // estimate of the iteration, and the run measures the trimmed regions only as a fallback.
                let defer_trim_measure = callbacks.trimming.trimmer.is_none()
                    && options.apply_leanness == LeannessPolicy::Always
                    && !options.retain_trimming;
                let (outcome, order_seconds) =
                    crate::component_strategies::trim_components_measured(
                        crate::component_strategies::ComponentTrimmingInput {
                            regions: &before,
                            layout,
                            samples: prepared.data.samples.view(),
                            acceptable: prepared.data.acceptable.view(),
                            useful: prepared.data.useful.view(),
                            scores: prepared.data.score.view(),
                            protected: None,
                        },
                        &options.trimming,
                        rng,
                        callbacks
                            .ordering
                            .as_mut()
                            .map(|ordering| &mut **ordering as &mut dyn BoxOrdering),
                        &mut callbacks.trimming,
                        !defer_trim_measure,
                    )?;
                if configured {
                    iteration_strategy_work = Some(outcome.work.clone());
                    trimming_strategy_work.push(outcome.work.clone());
                }
                let strategy_component_measures = outcome.component_measures;
                // A whole trimmer reports no stop at the pass cap. Its incomplete search counts as stopped there
                // when it reports at least the allowed passes.
                let external_at_cap = outcome.work.external.as_ref().is_some_and(|work| {
                    work.search_complete == Some(false)
                        && options.trimming.maximum_passes.is_some_and(|cap| {
                            work.passes_completed.is_some_and(|passes| passes >= cap)
                        })
                });
                trim_work_limit = outcome
                    .work
                    .unavailable
                    .contains(&GeometryStatus::WorkLimit);
                let Some(mut selected) = outcome.trimming else {
                    geometry_status = outcome.work.unavailable.first().copied();
                    termination =
                        geometry_termination(geometry_status.unwrap_or(GeometryStatus::WorkLimit));
                    break 'phases;
                };
                trim_pass_cap = selected.stopped_at_pass_cap.unwrap_or(external_at_cap);
                timings.trimming_order = Some(order_seconds);
                timings.trim = Some((stage.elapsed().as_secs_f64() - order_seconds).max(0.0));
                // Shape and padding rows exist only during this trim. Leanness and later iterations use evaluated rows.
                let considered = prepared
                    .considered
                    .take()
                    .expect("prepared evidence holds its evaluated rows");
                if phase == OptimizationPhase::Consolidation && options.reuse_previous_samples {
                    previous_evaluated = Some(considered.clone());
                }
                let considered = &*last_trimming_data.insert(considered);
                // A dropped proposal keeps the trim and blocks convergence. The regions and the evidence stay valid, so leanness still runs.
                geometry_status = geometry_status.or(selected.geometry_status);
                // Accept the trimmed regions, or their lean regions, only with an available measure.
                // `trim_unavailable` holds the status when the trimmed regions have no measure.
                // The measures of the trimmed and the lean regions, also a deferred fallback measure, belong to `measure`.
                let mut stage = Instant::now();
                let mut trim_unavailable = None;
                let mut lean_measure_seconds = 0.0;
                let leanness_order = callbacks
                    .leanness_ordering
                    .as_mut()
                    .map(|ordering| &mut **ordering as &mut dyn BoxOrdering);
                let lean = if defer_trim_measure {
                    let (lean, unavailable, measure_seconds) = lean_deferred_trim(
                        &selected.candidate_regions,
                        &mut regions,
                        &mut measures,
                        layout,
                        considered,
                        &options.trimming,
                        rng,
                        leanness_order,
                    )?;
                    trim_unavailable = unavailable;
                    lean_measure_seconds = measure_seconds;
                    Some(lean)
                } else {
                    let trimmed_measures = match strategy_component_measures {
                        Some(values) => {
                            proposal_product_measure(&selected.candidate_regions, &values)
                                .map(|_| values)
                        }
                        None => measure_checked(
                            &selected.candidate_regions,
                            &options.trimming.measure,
                            &options.trimming.geometry_work,
                        ),
                    };
                    *timings.measure.get_or_insert(0.0) += stage.elapsed().as_secs_f64();
                    match trimmed_measures {
                        Ok(values) => {
                            regions = selected.candidate_regions.clone();
                            measures = values;
                            if options.apply_leanness == LeannessPolicy::Always {
                                stage = Instant::now();
                                let (lean, measure_seconds) = apply_component_leanness(
                                    &mut regions,
                                    &mut measures,
                                    layout,
                                    considered,
                                    &options.trimming,
                                    rng,
                                    leanness_order,
                                )?;
                                lean_measure_seconds = measure_seconds;
                                Some(lean)
                            } else {
                                None
                            }
                        }
                        Err(RegionError::GeometryUnavailable { status, .. }) => {
                            trim_unavailable = Some(status);
                            None
                        }
                        Err(error) => return Err(region_error(error)),
                    }
                };
                if let Some(lean) = lean {
                    leanness_candidates += lean.candidates_evaluated;
                    leanness_cuts += lean.cuts_applied;
                    leanness_updates.add(&lean);
                    if !lean.search_complete {
                        mark_trim_incomplete(&mut selected, lean.status);
                        selected.geometry_status =
                            selected.geometry_status.or(lean.geometry_status);
                    }
                    geometry_status = geometry_status.or(lean.geometry_status);
                    timings.leanness =
                        Some((stage.elapsed().as_secs_f64() - lean_measure_seconds).max(0.0));
                    *timings.measure.get_or_insert(0.0) += lean_measure_seconds;
                    lean_result = Some(lean);
                }
                // A trimmed region without an available measure keeps the last accepted regions, and the run continues.
                // Without deferral, leanness has no new regions to work on and does not run.
                if let Some(status) = trim_unavailable {
                    trim_work_limit |= status == GeometryStatus::WorkLimit;
                    mark_trim_incomplete(&mut selected, trim_status(status));
                    selected.geometry_status = selected.geometry_status.or(Some(status));
                    geometry_status = geometry_status.or(Some(status));
                    let local =
                        component_membership(&regions, layout, prepared.data.samples.view())
                            .map_err(region_error)?;
                    selected.is_inside =
                        intersect_membership(&local, prepared.data.samples.nrows());
                    let inside = |row: &usize| selected.is_inside[*row];
                    let rows = 0..selected.is_inside.len();
                    selected.retained_viable = rows
                        .clone()
                        .filter(inside)
                        .filter(|&i| prepared.data.acceptable[i] && prepared.data.useful[i])
                        .count();
                    selected.residual_exclusion_indices = rows
                        .filter(inside)
                        .filter(|&i| !prepared.data.acceptable[i])
                        .collect();
                    selected.residual_exclusions = selected.residual_exclusion_indices.len();
                    selected.candidate_regions = regions.clone();
                    selected.measure = None;
                    selected.viable_volume = None;
                    selected.diagnostics = selected.diagnostics.take().map(|_| Vec::new());
                }
                if !selected.search_complete {
                    note_incomplete_trim(&mut facts, selected.status);
                }
                preparation = Some(prepared);
                trim = Some(selected);
            }
            let stage = Instant::now();
            // Only a batch that passes every other test can converge. A numeric seed defines no earlier regions to compare.
            let can_converge = !options.fixed_exploration_iterations
                && !stop_after
                && regions_defined
                && trim.as_ref().is_some_and(|value| value.search_complete)
                && purity >= options.exploration_purity;
            let geometry_evidence = if phase == OptimizationPhase::Exploration
                && trim.is_some()
                && regions_defined
                && (options.save_geometry_change || can_converge)
            {
                if let Some(callback) = callbacks.geometry_change.as_mut() {
                    let change = callback(&prior_regions, &regions)?;
                    if !change.is_finite() || change < 0.0 {
                        return Err(DesignOptError::InvalidInput(
                            "geometry_change must return a finite nonnegative scalar".into(),
                        ));
                    }
                    vec![custom_geometry_evidence(change)]
                } else {
                    prior_regions
                        .iter()
                        .zip(&regions)
                        .map(|(prior, current)| {
                            component_geometry_change_with_policy(
                                prior,
                                current,
                                &options.trimming.geometry_work,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?
                }
            } else {
                Vec::new()
            };
            for evidence in &geometry_evidence {
                if !evidence.native_work_applicable {
                    provider_geometry_work.push(evidence.provider_work.clone());
                }
                geometry_linear_programs += evidence.linear_programs;
                geometry_linear_program_iterations += evidence.linear_program_iterations;
                geometry_cells += evidence.geometry_cells;
            }
            if can_converge && !geometry_evidence.is_empty() {
                facts.geometry_incomplete = geometry_evidence.iter().any(|value| !value.complete);
            }
            if can_converge
                && !geometry_evidence.is_empty()
                && geometry_evidence.iter().all(|value| {
                    value.complete
                        && value
                            .change
                            .is_some_and(|change| change <= options.exploration_geometry_tolerance)
                })
            {
                phase_converged = true;
                termination = if phase == OptimizationPhase::Consolidation {
                    ComponentTerminationReason::ConsolidationComplete
                } else {
                    ComponentTerminationReason::ExplorationConverged
                };
            }
            // A rolled-back or invalid batch has no trim, so it runs no convergence test, and its time stays `None`.
            if !rollback {
                timings.convergence = Some(stage.elapsed().as_secs_f64());
            }
            regions_defined |= !rollback;
            rate = next_rate;
            // Each phase sets only its own fact, before the progress callback can stop the run.
            if phase_converged {
                match phase {
                    OptimizationPhase::Exploration => facts.exploration_converged = true,
                    OptimizationPhase::Consolidation => facts.consolidation_converged = true,
                }
            }
            let lean_work_limit = lean_result
                .as_ref()
                .is_some_and(|lean| lean.work_limit_reached);
            n_iterations += 1;
            if !stop_after && !phase_converged {
                termination = ComponentTerminationReason::IterationLimit;
            }
            timings.total = iteration_start.elapsed().as_secs_f64();
            let record = ComponentIterationRecord {
                trimming_timings: trim.as_ref().and_then(|value| value.timings.clone()),
                trimming_strategy_work: iteration_strategy_work.clone(),
                phase_converged,
                geometry_evidence,
                generated_padding: sampled.padding_samples.nrows(),
                used_padding: preparation.as_ref().map_or(0, |value| value.padding_used),
                shape_samples_count: preparation.as_ref().map_or(0, |value| value.shapes.nrows()),
                reused_samples: preparation
                    .as_ref()
                    .map_or(pure_reused, |value| value.reused),
                padding_samples: options
                    .retain_padding_samples
                    .then_some(sampled.padding_samples),
                shape_samples: if options.retain_shape_samples {
                    preparation.as_ref().map(|value| value.shapes.clone())
                } else {
                    None
                },
                trimming_data: if options.retain_trimming_samples {
                    preparation.as_ref().map(|value| value.data.clone())
                } else {
                    None
                },
                leanness_search_complete: lean_result.as_ref().map(|value| value.search_complete),
                leanness_candidates: lean_result
                    .as_ref()
                    .map_or(0, |value| value.candidates_evaluated),
                leanness_cuts: lean_result.as_ref().map_or(0, |value| value.cuts_applied),
                leanness_shortcut_trials: lean_result
                    .as_ref()
                    .map_or(0, |value| value.shortcut_trials),
                leanness_rank_deficient_trials: lean_result
                    .as_ref()
                    .map_or(0, |value| value.rank_deficient_trials),
                leanness_combined_updates: lean_result.as_ref().map(|value| value.combined_updates),
                leanness_per_removal_updates: lean_result
                    .as_ref()
                    .map(|value| value.per_removal_updates),
                leanness_combined_update_fallbacks: lean_result
                    .as_ref()
                    .map(|value| value.combined_update_fallbacks),
                leanness: if options.retain_trimming {
                    lean_result
                } else {
                    None
                },
                iteration: iteration + 1,
                phase,
                number_samples: sampled.samples.nrows(),
                number_good: good,
                number_physically_feasible: physically_feasible,
                number_acceptable: acceptable,
                number_useful: useful,
                number_joint: jointly,
                purity,
                growth_rate: (phase == OptimizationPhase::Exploration).then_some(executed_rate),
                growth_rate_update,
                growth_rate_after_rollback,
                rolled_back: rollback,
                measures_before,
                measures_after: measures.clone(),
                regions_before: options.retain_regions.then(|| before.clone()),
                regions_after: options.retain_regions.then(|| regions.clone()),
                samples: options.retain_samples.then_some(sampled.samples),
                evaluation_metadata: (options.save_evaluation_metadata
                    || options.retain_evaluations)
                    .then(|| evaluation.metadata().cloned())
                    .flatten(),
                evaluation: options.retain_evaluations.then_some(evaluation),
                labels: options.retain_evaluations.then_some(labels),
                trimming_status: trim.as_ref().map(|value| value.status),
                trimming_search_complete: trim.as_ref().and_then(|value| {
                    if value.status == ComponentTrimStatus::CompletionUnavailable {
                        iteration_strategy_work
                            .as_ref()
                            .and_then(|work| work.external.as_ref())
                            .and_then(|work| work.search_complete)
                    } else {
                        Some(value.search_complete)
                    }
                }),
                residual_exclusions: trim.as_ref().map(|value| value.residual_exclusions),
                residual_exclusion_indices: trim
                    .as_ref()
                    .map(|value| value.residual_exclusion_indices.clone()),
                trimming_passes: trim.as_ref().map_or(0, |value| value.passes_completed),
                trimming_candidates: trim.as_ref().map_or(0, |value| value.candidates_evaluated),
                trimming_shortcut_trials: trim.as_ref().map_or(0, |value| value.shortcut_trials),
                trimming_rank_deficient_trials: trim
                    .as_ref()
                    .map_or(0, |value| value.rank_deficient_trials),
                trimming: if options.retain_trimming { trim } else { None },
                sampler_proposals: iteration_proposals,
                timings,
            };
            // An incomplete search stopped at a work limit when the pass cap refused a further requested pass, or
            // when a geometry work limit occurred in the trim or in the iteration leanness. Unavailable geometry
            // alone is not a work limit. A pure consolidation batch has no trim, so its leanness decides.
            let search_incomplete = record.trimming_search_complete == Some(false)
                || (record.trimming_status.is_none()
                    && record.leanness_search_complete == Some(false));
            if search_incomplete && (trim_pass_cap || trim_work_limit || lean_work_limit) {
                facts.trimming_search_incomplete = true;
            }
            any_acceptable |= acceptable > 0;
            log::info!(
                "component SSO {} iteration {}: purity={} measure={}",
                record.phase.as_str(),
                record.iteration,
                format_general(record.purity, 6),
                product_measure(&record.measures_after).map_or_else(
                    |_| "unavailable".to_owned(),
                    |value| format_general(value, 6)
                )
            );
            let callback_stop = callbacks
                .progress
                .as_mut()
                .is_some_and(|callback| callback(&record));
            if options.retain_iterations {
                iterations.push(record);
            }
            if callback_stop {
                termination = ComponentTerminationReason::Stopped;
                break 'phases;
            }
            if stop_after {
                break 'phases;
            }
            if phase_converged {
                break;
            }
        }
    }
    // Final processing: final leanness, the witness check, the stop classification, and the final measure.
    // `FinalizationTimings` keeps its seconds apart from the iteration records.
    let finalization_start = Instant::now();
    let mut final_leanness_seconds = None;
    // A callback stop stays a stop, also when final leanness is incomplete.
    facts.stopped = termination == ComponentTerminationReason::Stopped;
    let mut final_leanness = None;
    if options.apply_leanness != LeannessPolicy::Never
        && let Some(data) = &last_trimming_data
    {
        // The final leanness time covers the whole call, also the measure of the lean regions.
        let stage = Instant::now();
        let (lean, _) = apply_component_leanness(
            &mut regions,
            &mut measures,
            layout,
            data,
            &options.trimming,
            rng,
            callbacks
                .leanness_ordering
                .as_mut()
                .map(|ordering| &mut **ordering as &mut dyn BoxOrdering),
        )?;
        final_leanness_seconds = Some(stage.elapsed().as_secs_f64());
        leanness_candidates += lean.candidates_evaluated;
        leanness_cuts += lean.cuts_applied;
        leanness_updates.add(&lean);
        if !lean.search_complete {
            termination = leanness_termination(termination, &lean);
        }
        geometry_status = geometry_status.or(lean.geometry_status);
        final_leanness = Some(lean);
    }
    if let Some(data) = &last_trimming_data {
        let local =
            component_membership(&regions, layout, data.samples.view()).map_err(region_error)?;
        let inside = intersect_membership(&local, data.samples.nrows());
        facts.useful_witness = (0..inside.len()).any(|row| {
            inside[row] && data.acceptable[row] && data.useful[row] && !data.is_auxiliary[row]
        });
    }
    facts.work_stop = match termination {
        ComponentTerminationReason::WorkLimit => Some(SsoTerminationReason::WorkLimit),
        ComponentTerminationReason::GeometryUnavailable => {
            Some(SsoTerminationReason::GeometryUnavailable)
        }
        _ => None,
    };
    let status_reasons = facts.classify(
        options.maximum_function_evaluations,
        [
            options.maximum_exploration_evaluations,
            options.maximum_consolidation_evaluations,
        ],
    );
    let termination_reasons: Vec<ComponentTerminationReason> = status_reasons
        .iter()
        .copied()
        .map(component_stop_reason)
        .collect();
    let termination_reason = component_stop_reason(TerminationFacts::primary(&status_reasons));
    let operation_summary = summarize(&facts);
    if termination_reason == ComponentTerminationReason::NoValidSample && !any_acceptable {
        log::warn!(
            "component SSO found no acceptable sampled design in any iteration; check that the initial design satisfies the requirements"
        );
    }
    // A summary failure keeps the completed run. The measure is then unavailable.
    let final_measure = match product_measure(&measures) {
        Ok(value) => Some(value),
        Err(RegionError::GeometryUnavailable { .. }) => None,
        Err(error) => return Err(region_error(error)),
    };
    let finalization_timings = FinalizationTimings {
        leanness: final_leanness_seconds,
        total: finalization_start.elapsed().as_secs_f64(),
    };
    Ok(ComponentOptimizationResult {
        trimming_strategy_work,
        final_leanness_status: final_leanness.as_ref().map(|value| value.status),
        final_leanness: if options.retain_trimming {
            final_leanness
        } else {
            None
        },
        leanness_candidates,
        geometry_linear_programs,
        provider_geometry_work,
        geometry_linear_program_iterations,
        geometry_cells,
        leanness_cuts,
        leanness_combined_updates: leanness_updates.combined,
        leanness_per_removal_updates: leanness_updates.per_removal,
        leanness_combined_update_fallbacks: leanness_updates.fallbacks,
        initial_regions: initial_regions.to_vec(),
        design_space: design_space.clone(),
        component_layout: layout.clone(),
        candidate_regions: regions,
        options: options.clone(),
        effective_options,
        evaluator_snapshot,
        iterations,
        n_iterations,
        evaluated_rows,
        evaluation_batches: calls,
        sampler_proposals,
        termination_reason,
        termination_reasons,
        operation_summary,
        has_useful_retained_evidence: facts.useful_witness,
        geometry_status,
        final_measure,
        final_component_measures: measures,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        finalization_timings,
        random_provenance: None,
        initial_rng_state,
    })
}

/// Return the next exploration growth rate from the purity of a batch and the grown and previous measures.
///
/// `rate` is finite and nonnegative, `purity` is in `[0, 1]`, `grown` and `previous` are finite nonnegative
/// product measures, and `dimension` is positive. The clipping order is purity, then the growth factor, then
/// the rate. The input rate returns unchanged at full purity with `do_not_adapt_on_full_purity`, and when the
/// grown measure is not larger than the previous one. The acceptable fraction of the added measure follows
/// the [module documentation](self).
///
/// # Errors
///
/// `InvalidInput` for an input outside its domain and for invalid `options`.
pub fn adapt_component_growth(
    rate: f64,
    purity: f64,
    grown: f64,
    previous: f64,
    dimension: usize,
    options: &ComponentSsoOptions,
) -> Result<f64> {
    adapt_component_growth_with(rate, purity, grown, previous, dimension, options, &mut None)
}

/// Run [`adapt_component_growth`] with an optional custom multiplier and the same clipping and bypass rules.
///
/// The callback receives the clipped purity, the target, the positive dimension, and the acceptable fraction of
/// the added measure. It returns a finite nonnegative multiplier.
///
/// # Errors
///
/// The errors of [`adapt_component_growth`], every callback error, and `InvalidInput` for a multiplier that is
/// not finite and nonnegative.
pub fn adapt_component_growth_with(
    rate: f64,
    purity: f64,
    grown: f64,
    previous: f64,
    dimension: usize,
    options: &ComponentSsoOptions,
    custom: &mut Option<&mut BoxGrowthAdaptation<'_>>,
) -> Result<f64> {
    options.validate()?;
    if !rate.is_finite()
        || rate < 0.0
        || !purity.is_finite()
        || !(0.0..=1.0).contains(&purity)
        || !grown.is_finite()
        || grown < 0.0
        || !previous.is_finite()
        || previous < 0.0
        || dimension == 0
    {
        return Err(DesignOptError::InvalidInput(
            "component adaptation inputs must be finite in their declared nonnegative domains"
                .into(),
        ));
    }
    if purity >= 1.0 && options.do_not_adapt_on_full_purity {
        return Ok(rate);
    }
    let clipped = purity.clamp(
        options.minimum_purity_for_adaptation,
        options.maximum_purity_for_adaptation,
    );
    let increase = grown - previous;
    if increase <= 0.0 {
        return Ok(rate);
    }
    let accepted = (grown * clipped - previous).max(0.0) / increase;
    let factor = if let Some(callback) = custom.as_mut() {
        callback(
            clipped,
            options.target_accepted_fraction,
            dimension,
            accepted,
        )?
    } else {
        growth_rate_multiplier(
            clipped,
            options.target_accepted_fraction,
            dimension,
            accepted,
            options.growth_adaptation,
            options.minimum_growth_exponent,
        )?
    };
    if !factor.is_finite() || factor < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "custom component growth must return a finite nonnegative multiplier".into(),
        ));
    }
    Ok(
        (rate * factor.clamp(options.minimum_growth_factor, options.maximum_growth_factor))
            .clamp(options.minimum_growth_rate, options.maximum_growth_rate),
    )
}

/// Assembled evaluated and auxiliary evidence for one completed preparation request.
struct PreparedComponentEvidence {
    data: ComponentTrimData,
    /// Evaluated rows of this iteration, reused rows included. The run takes them once for leanness and later iterations.
    considered: Option<ComponentTrimData>,
    shapes: Array2<f64>,
    /// Nonnegative seconds spent building and checking the boundary-shape rows. `None` when the phase has no shape
    /// policy, so the shape sampler did not run; a run that returned no row is timed.
    shape_seconds: Option<f64>,
    padding_used: usize,
    reused: usize,
    sampler_proposals: usize,
    complete: bool,
}

/// Copy evaluated rows and model-derived labels into trimming evidence with no auxiliary rows.
fn evaluated_evidence(samples: ArrayView2<'_, f64>, labels: &DesignLabels) -> ComponentTrimData {
    ComponentTrimData {
        samples: samples.to_owned(),
        acceptable: labels.is_acceptable.clone(),
        useful: labels.is_useful.clone(),
        score: labels.score.clone(),
        is_auxiliary: Array1::from_elem(samples.nrows(), false),
    }
}

/// Concatenate aligned trimming evidence while preserving all model labels and auxiliary flags.
fn append_trim_data(
    first: &ComponentTrimData,
    second: &ComponentTrimData,
) -> Result<ComponentTrimData> {
    let join_bool =
        |a: &Array1<bool>, b: &Array1<bool>| Array1::from_iter(a.iter().chain(b).copied());
    Ok(ComponentTrimData {
        samples: append_rows(&first.samples, second.samples.view())?,
        acceptable: join_bool(&first.acceptable, &second.acceptable),
        useful: join_bool(&first.useful, &second.useful),
        score: Array1::from_iter(first.score.iter().chain(&second.score).copied()),
        is_auxiliary: join_bool(&first.is_auxiliary, &second.is_auxiliary),
    })
}

/// Append the fresh evaluated rows of one consolidation iteration to the reused rows, reused rows first.
///
/// `previous` holds the reused rows, oldest first. With `Some(cap)` and more than `cap` reused rows, only the newest `cap` reused rows stay, so the
/// evidence holds at most `cap` plus the fresh rows. Without a cap, every reused row stays.
fn append_reused_rows(
    previous: &ComponentTrimData,
    fresh: &ComponentTrimData,
    cap: Option<usize>,
) -> Result<ComponentTrimData> {
    let rows = previous.samples.nrows();
    let Some(cap) = cap.filter(|&cap| cap < rows) else {
        return append_trim_data(previous, fresh);
    };
    // The reused rows are in append order, so the newest rows are the last ones.
    let newest = ndarray::Slice::from(rows - cap..);
    let kept = ComponentTrimData {
        samples: previous.samples.slice_axis(Axis(0), newest).to_owned(),
        acceptable: previous.acceptable.slice_axis(Axis(0), newest).to_owned(),
        useful: previous.useful.slice_axis(Axis(0), newest).to_owned(),
        score: previous.score.slice_axis(Axis(0), newest).to_owned(),
        is_auxiliary: previous.is_auxiliary.slice_axis(Axis(0), newest).to_owned(),
    };
    append_trim_data(&kept, fresh)
}

/// Construct the containing full-design proposal box from ordered local component boxes.
fn combined_sampling_box(regions: &[Region], layout: &ComponentLayout) -> Result<DesignBox> {
    let mut lower = Array1::zeros(layout.dimension);
    let mut upper = Array1::zeros(layout.dimension);
    for (component, region) in regions.iter().enumerate() {
        for (j, &column) in layout.indices[component].iter().enumerate() {
            lower[column] = region.sampling_box().lower()[j];
            upper[column] = region.sampling_box().upper()[j];
        }
    }
    DesignBox::new(lower, upper)
}

/// Combine current and reused evaluated evidence, then unevaluated shapes and padding with their fixed labels.
/// Reuse holds evaluated evidence only. Shape and padding rows belong to one trim and never reach leanness.
#[allow(clippy::too_many_arguments)]
fn prepare_component_evidence(
    phase: OptimizationPhase,
    samples: ArrayView2<'_, f64>,
    labels: &DesignLabels,
    padding: ArrayView2<'_, f64>,
    regions: &[Region],
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    rng: &mut impl Rng,
    previous: Option<&ComponentTrimData>,
    callbacks: &mut ComponentSsoCallbacks<'_>,
) -> Result<PreparedComponentEvidence> {
    let fresh = evaluated_evidence(samples, labels);
    let considered = if phase == OptimizationPhase::Consolidation && options.reuse_previous_samples
    {
        if let Some(previous) = previous {
            append_reused_rows(previous, &fresh, options.maximum_reused_samples)?
        } else {
            fresh
        }
    } else {
        fresh
    };
    let mut result = PreparedComponentEvidence {
        reused: considered.samples.nrows() - samples.nrows(),
        data: considered.clone(),
        considered: Some(considered),
        shapes: Array2::zeros((0, layout.dimension)),
        shape_seconds: None,
        padding_used: 0,
        sampler_proposals: 0,
        complete: true,
    };
    let policy = if phase == OptimizationPhase::Exploration {
        options.shape_exploration
    } else {
        options.shape_consolidation
    };
    if let Some(policy) = policy {
        let shape_start = Instant::now();
        let controls = RegionSamplingOptions {
            maximum_padding: 0,
            ..options.sampling.clone()
        };
        let shaped = if let Some(shape_sampler) = callbacks.shape_sampler.as_mut() {
            let mut candidate = callbacks
                .sampler
                .as_mut()
                .map(|sampler| &mut **sampler as &mut dyn ComponentSampler);
            let mut shape_controls = ComponentShapeControls {
                sampling: &controls,
                sampler: &mut candidate,
            };
            shape_sampler.sample(regions, layout, policy, rng, &mut shape_controls)?
        } else {
            sample_component_shapes_with_sampler(
                regions,
                layout,
                policy,
                rng,
                &controls,
                &mut callbacks.sampler,
            )?
        };
        validate_component_sample(&shaped, layout, &controls)?;
        if shaped.padding_samples.nrows() != 0
            || combined_sampling_box(regions, layout)?
                .contains(shaped.samples.view())?
                .iter()
                .any(|inside| !inside)
        {
            return Err(DesignOptError::InvalidInput(
                "shape sampler must return no padding and keep rows inside the proposal box".into(),
            ));
        }
        result.sampler_proposals = shaped.attempted_count;
        result.shapes = shaped.samples;
        result.shape_seconds = Some(shape_start.elapsed().as_secs_f64());
        if shaped.termination != RegionSamplingTermination::Complete {
            result.complete = false;
            return Ok(result);
        }
        let useful = if phase == OptimizationPhase::Exploration {
            options.shape_samples_useful_exploration
        } else {
            options.shape_samples_useful_consolidation
        };
        let count = result.shapes.nrows();
        let shape_data = ComponentTrimData {
            samples: result.shapes.clone(),
            acceptable: Array1::from_elem(count, true),
            useful: Array1::from_elem(count, useful),
            score: Array1::zeros(count),
            is_auxiliary: Array1::from_elem(count, true),
        };
        result.data = append_trim_data(&result.data, &shape_data)?;
    }
    if options.use_padding && padding.nrows() > 0 {
        let count = padding.nrows();
        let padding_data = ComponentTrimData {
            samples: padding.to_owned(),
            acceptable: Array1::from_elem(count, true),
            useful: Array1::from_elem(count, false),
            score: Array1::from_elem(count, -1.0),
            is_auxiliary: Array1::from_elem(count, true),
        };
        result.data = append_trim_data(&result.data, &padding_data)?;
        result.padding_used = count;
    }
    Ok(result)
}

/// Preserve an existing numerical-geometry stop when a later work-limited final leanness pass also stops.
fn leanness_termination(
    previous: ComponentTerminationReason,
    lean: &ComponentLeannessResult,
) -> ComponentTerminationReason {
    if previous == ComponentTerminationReason::GeometryUnavailable {
        previous
    } else if lean.status == ComponentTrimStatus::WorkLimit {
        ComponentTerminationReason::WorkLimit
    } else {
        ComponentTerminationReason::GeometryUnavailable
    }
}

/// Stack equal-width sample matrices, preserving their row order. Return an input error for shape mismatch.
fn append_rows(first: &Array2<f64>, second: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    ndarray::concatenate(Axis(0), &[first.view(), second])
        .map_err(|error| DesignOptError::InvalidInput(error.to_string()))
}

/// Copy unique eligible shape rows from each region in stable lexicographic coordinate order.
///
/// In `groups`, `Some(true)` selects inside shape rows, `Some(false)` outside shape rows, and `None` all shape
/// rows. The output holds one entry per requested group, in request order, and in each entry one matrix per region. Only retained shape evidence inside the current
/// proposal box can become synthetic full-design evidence.
/// Each group keeps the first row of every set of equal rows. Equal means equal coordinates under `==`,
/// so the two signed zeros are equal. A set of row keys finds a repeat in one lookup: the keys are the
/// coordinate bit patterns with negative zero mapped to positive zero. All groups fill in one pass over the evidence.
fn shape_evidence(regions: &[Region], groups: &[Option<bool>]) -> Result<Vec<Vec<Array2<f64>>>> {
    let mut grouped: Vec<Vec<Array2<f64>>> = vec![Vec::with_capacity(regions.len()); groups.len()];
    for region in regions {
        let mut rows: Vec<Vec<Array1<f64>>> = vec![Vec::new(); groups.len()];
        let mut seen: Vec<HashSet<Vec<u64>>> = vec![HashSet::new(); groups.len()];
        if let Some(definition) = region.definition() {
            let eligible = region
                .sampling_box()
                .contains(definition.samples().view())?;
            for (i, row) in definition.samples().rows().into_iter().enumerate() {
                if !definition.is_shape()[i] || !eligible[i] {
                    continue;
                }
                let key: Vec<u64> = row
                    .iter()
                    .map(|&value| if value == 0.0 { 0 } else { value.to_bits() })
                    .collect();
                for (group, inside) in groups.iter().enumerate() {
                    if inside.is_none_or(|inside| definition.is_inside()[i] == inside)
                        && seen[group].insert(key.clone())
                    {
                        rows[group].push(row.to_owned());
                    }
                }
            }
        }
        for (group, mut rows) in rows.into_iter().enumerate() {
            rows.sort_by(|a, b| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| x.total_cmp(y))
                    .find(|order| !order.is_eq())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut points = Array2::zeros((rows.len(), region.bounds().dimension()));
            for (i, row) in rows.iter().enumerate() {
                points.row_mut(i).assign(row);
            }
            grouped[group].push(points);
        }
    }
    Ok(grouped)
}

/// Validate finite full-design trimming rows and aligned masks/scores. Infinite scores are valid; NaN is not.
fn validate_trim_data(data: &ComponentTrimData, dimension: usize) -> Result<()> {
    validate_samples(data.samples.view(), dimension)?;
    let rows = data.samples.nrows();
    if data.acceptable.len() != rows
        || data.useful.len() != rows
        || data.score.len() != rows
        || data.is_auxiliary.len() != rows
        || data.score.iter().any(|value| value.is_nan())
    {
        return Err(DesignOptError::InvalidInput(
            "component trimming labels and scores must align with finite design rows".into(),
        ));
    }
    Ok(())
}

/// Record one dropped leanness proposal. A dropped proposal makes the search incomplete.
fn note_leanness_unavailable(result: &mut ComponentLeannessResult, status: GeometryStatus) {
    result.unavailable_trials += 1;
    mark_leanness_incomplete(result, status);
}

/// Make a leanness result incomplete. Unavailable geometry has priority over a work limit in `status`, and
/// `work_limit_reached` keeps a work limit also behind that priority.
fn mark_leanness_incomplete(result: &mut ComponentLeannessResult, status: GeometryStatus) {
    result.geometry_status.get_or_insert(status);
    result.search_complete = false;
    result.work_limit_reached |= status == GeometryStatus::WorkLimit;
    if status != GeometryStatus::WorkLimit {
        result.status = ComponentTrimStatus::GeometryUnavailable;
    } else if result.status != ComponentTrimStatus::GeometryUnavailable {
        result.status = ComponentTrimStatus::WorkLimit;
    }
}

/// Make a selected trim incomplete, because a later step that followed it was unavailable.
fn mark_trim_incomplete(result: &mut ComponentTrimResult, status: ComponentTrimStatus) {
    result.search_complete = false;
    if result.status != ComponentTrimStatus::GeometryUnavailable {
        result.status = status;
    }
}

/// Record one more incomplete trim in the run facts. Unavailable geometry has priority over a work limit.
fn note_incomplete_trim(facts: &mut TerminationFacts, status: ComponentTrimStatus) {
    let failure = if status == ComponentTrimStatus::WorkLimit {
        SsoTerminationReason::WorkLimit
    } else {
        SsoTerminationReason::GeometryUnavailable
    };
    if facts.incomplete_trim != Some(SsoTerminationReason::GeometryUnavailable) {
        facts.incomplete_trim = Some(failure);
    }
}

/// Measure regions and check that their product stays representable. Accepted regions need both,
/// because the growth update and the final measure read that product.
fn measure_checked(
    regions: &[Region],
    options: &MeasureOptions,
    policy: &GeometryWorkPolicy,
) -> RegionResult<Vec<MeasureEstimate>> {
    let values = measure_regions(regions, options, policy)?;
    proposal_product_measure(regions, &values)?;
    Ok(values)
}

/// Run one leanness pass on the accepted `regions`, and accept its regions only when they can be measured.
///
/// On return, `regions` and `measures` hold the regions to keep.
/// A leaner region without an available measure keeps the input regions and their measures, and the result reports an incomplete search.
/// The evidence and the input regions stay valid, so the run continues.
/// The second output is the seconds spent measuring the lean regions, which the iteration timings report in
/// `measure` instead of `leanness`.
fn apply_component_leanness(
    regions: &mut Vec<Region>,
    measures: &mut Vec<MeasureEstimate>,
    layout: &ComponentLayout,
    data: &ComponentTrimData,
    options: &ComponentTrimmingOptions,
    rng: &mut impl Rng,
    ordering: Option<&mut dyn BoxOrdering>,
) -> Result<(ComponentLeannessResult, f64)> {
    let mut lean =
        make_components_lean_with_ordering(regions, layout, data, options, rng, ordering)?;
    let stage = Instant::now();
    let measured = measure_checked(
        &lean.candidate_regions,
        &options.measure,
        &options.geometry_work,
    );
    let measure_seconds = stage.elapsed().as_secs_f64();
    match measured {
        Ok(values) => {
            *regions = lean.candidate_regions.clone();
            *measures = values;
        }
        Err(RegionError::GeometryUnavailable { status, .. }) => {
            keep_leanness_input(&mut lean, regions, layout, data, status)?;
        }
        Err(error) => return Err(region_error(error)),
    }
    Ok((lean, measure_seconds))
}

/// Run leanness on trimmed regions whose measure was deferred, and measure the trimmed regions only as the fallback.
///
/// The steps, in order:
/// 1. Leanness runs on the trimmed regions, as it would after a measured trim.
/// 2. Lean regions with an available measure become the accepted regions with their measures.
/// 3. Otherwise the leanness result keeps the trimmed regions (an incomplete search), and the trimmed regions
///    are measured. With an available measure they become the accepted regions.
/// 4. Otherwise `regions` and `measures` stay unchanged, and the second output holds the status of the
///    unavailable trimmed measure. The caller then rejects the trim, as for an unavailable measure before leanness.
///
/// The third output holds the nonnegative seconds of the lean and the fallback measures, which the iteration
/// timings report in `measure` instead of `leanness`.
///
/// Leanness replaces the trimmed regions whenever it can measure its own regions, so the measure
/// of the trimmed regions is needed only in steps 3 and 4. Steps 2 and 3 accept the regions and measures that
/// measuring first would accept. The order changes only when the trimmed regions have no available
/// measure: leanness has then already run, and its measurable regions are accepted in step 2.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the trimmed regions, the accepted state, the evidence, and the leanness controls explicit."
)]
fn lean_deferred_trim(
    trimmed: &[Region],
    regions: &mut Vec<Region>,
    measures: &mut Vec<MeasureEstimate>,
    layout: &ComponentLayout,
    data: &ComponentTrimData,
    options: &ComponentTrimmingOptions,
    rng: &mut impl Rng,
    ordering: Option<&mut dyn BoxOrdering>,
) -> Result<(ComponentLeannessResult, Option<GeometryStatus>, f64)> {
    let mut lean =
        make_components_lean_with_ordering(trimmed, layout, data, options, rng, ordering)?;
    let stage = Instant::now();
    let measured = measure_checked(
        &lean.candidate_regions,
        &options.measure,
        &options.geometry_work,
    );
    let mut measure_seconds = stage.elapsed().as_secs_f64();
    let lean_status = match measured {
        Ok(values) => {
            *regions = lean.candidate_regions.clone();
            *measures = values;
            return Ok((lean, None, measure_seconds));
        }
        Err(RegionError::GeometryUnavailable { status, .. }) => status,
        Err(error) => return Err(region_error(error)),
    };
    keep_leanness_input(&mut lean, trimmed, layout, data, lean_status)?;
    let stage = Instant::now();
    let measured = measure_checked(trimmed, &options.measure, &options.geometry_work);
    measure_seconds += stage.elapsed().as_secs_f64();
    match measured {
        Ok(values) => {
            *regions = trimmed.to_vec();
            *measures = values;
            Ok((lean, None, measure_seconds))
        }
        Err(RegionError::GeometryUnavailable { status, .. }) => {
            Ok((lean, Some(status), measure_seconds))
        }
        Err(error) => Err(region_error(error)),
    }
}

/// Record that the lean regions have no available measure, so leanness keeps its input regions `kept`.
/// The result then reports an incomplete search with `status`, no applied cut, and the memberships of `kept`.
fn keep_leanness_input(
    lean: &mut ComponentLeannessResult,
    kept: &[Region],
    layout: &ComponentLayout,
    data: &ComponentTrimData,
    status: GeometryStatus,
) -> Result<()> {
    mark_leanness_incomplete(lean, status);
    let local = component_membership(kept, layout, data.samples.view()).map_err(region_error)?;
    lean.is_inside = intersect_membership(&local, data.samples.nrows());
    lean.residual_removals = (0..lean.is_inside.len())
        .filter(|&i| lean.is_inside[i] && !data.useful[i] && !data.is_auxiliary[i])
        .count();
    lean.candidate_regions = kept.to_vec();
    lean.cuts_applied = 0;
    lean.measure = None;
    lean.diagnostics = lean.diagnostics.take().map(|_| Vec::new());
    Ok(())
}

/// Return the compact evidence of one custom geometry comparison. The provider metric names its origin.
fn custom_geometry_evidence(change: f64) -> ComponentGeometryEvidence {
    ComponentGeometryEvidence {
        change: Some(change),
        complete: true,
        status: ComponentGeometryChangeStatus::Complete,
        metric: GeometryMetric::ProviderDefined,
        planned_linear_programs: 0,
        linear_programs: 0,
        linear_program_iterations: 0,
        geometry_cells: 0,
        numerical_tolerance: None,
        native_work_applicable: false,
        provider_metric: Some("custom".into()),
        provider_work: None,
    }
}

/// Compute full-product membership by intersecting all local component labels.
fn component_membership(
    regions: &[Region],
    layout: &ComponentLayout,
    samples: ArrayView2<'_, f64>,
) -> RegionResult<Vec<Array1<bool>>> {
    let mut inside = Vec::new();
    for (component, region) in regions.iter().enumerate() {
        let local = samples.select(Axis(1), &layout.indices[component]);
        let labels = region.inside_labels(local.view())?;
        inside.push(labels);
    }
    Ok(inside)
}

/// Intersect one membership vector per component into aligned full-product labels.
fn intersect_membership(components: &[Array1<bool>], rows: usize) -> Array1<bool> {
    Array1::from_shape_fn(rows, |i| components.iter().all(|inside| inside[i]))
}

/// Measure each concrete region with complete work limits and one deterministic estimate seed per component.
///
/// The output holds one estimate per region. Region `i` estimates with `component_measure_options(options, i)`, so its seed is
/// `options.seed + i`. Every caller passes the full component list, so the list position is the component index.
fn measure_regions(
    regions: &[Region],
    options: &MeasureOptions,
    policy: &GeometryWorkPolicy,
) -> RegionResult<Vec<MeasureEstimate>> {
    regions
        .iter()
        .enumerate()
        .map(|(component, region)| {
            estimate_measure(
                region,
                &component_measure_options(options, component),
                policy,
            )
        })
        .collect()
}

/// Return the measure options of component `component`: a copy whose seed is `options.seed + component`.
///
/// The seed is `options.seed.wrapping_add(component)`; every other field passes through. The addition wraps at
/// `2^64`, so the components of one run keep distinct seeds.
///
/// Each component draws its Monte Carlo estimate from its own generator, `ChaCha8Rng::seed_from_u64`,
/// and restarts it for every estimate, so all estimates of one component in a run use the same draws. A region with an
/// exact measure draws nothing, and its estimate still records the component seed. `MeasureEstimate::seed` states the
/// seed, so `estimate_measure` with that seed and the same sample count reproduces the estimate.
///
/// The product region is a Cartesian product, so its measure is the product of the component measures. For
/// independent component estimates `X` and `Y`, `E[XY] = E[X] E[Y]`, so unbiased component estimates give an unbiased
/// product. One shared seed makes every component transform the same uniform numbers, so the estimates are correlated,
/// and `E[XY] = E[X] E[Y] + Cov(X, Y)` adds a bias. Within one component, the repeated draws are common random numbers:
/// they reduce the variance of the difference of two estimates, `Var(X - Y) = Var(X) + Var(Y) - 2 Cov(X, Y)`, so the
/// growth and trimming comparisons see less sampling noise. The generator hashes the integer seed into its state, so
/// neighboring seeds give unrelated sequences. The function derives a seed, not a stream (as
/// `designopt_core::parallel::item_stream` does), because `estimate_measure` takes a seed and a seed alone reproduces
/// the estimate. Limit: two runs whose measure seeds differ by less than the number of components share some
/// component seeds; the seeds inside one run are distinct.
pub(crate) fn component_measure_options(
    options: &MeasureOptions,
    component: usize,
) -> MeasureOptions {
    MeasureOptions {
        seed: options.seed.wrapping_add(component as u64),
        ..options.clone()
    }
}

/// Multiply nonnegative component measures in logarithmic coordinates and reject unrepresentable positive products.
pub(crate) fn product_measure(measures: &[MeasureEstimate]) -> RegionResult<f64> {
    let values = measures
        .iter()
        .map(|estimate| {
            estimate
                .value
                .ok_or_else(|| RegionError::GeometryUnavailable {
                    status: GeometryStatus::CapabilityUnavailable,
                    message: "component measure is unavailable".into(),
                })
        })
        .collect::<RegionResult<Vec<_>>>()?;
    if values
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            message: "component measure is invalid".into(),
        });
    }
    if values.contains(&0.0) {
        return Ok(0.0);
    }
    let product = values.iter().map(|value| value.ln()).sum::<f64>().exp();
    if !product.is_finite() || product <= 0.0 {
        return Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            message: "component product measure is unrepresentable".into(),
        });
    }
    Ok(product)
}

/// Check region dimensions, complete layout, and optional exact correspondence to the projected outer domain.
fn validate_regions(
    regions: &[Region],
    layout: &ComponentLayout,
    domain: Option<&DesignBox>,
) -> Result<()> {
    require_complete_layout(layout)?;
    validate_region_widths(regions, layout, domain)
}

/// Refuse a layout built with `ComponentLayout::new_partial`.
///
/// Errors: `InvalidInput` for a layout from `ComponentLayout::new_partial`. Every component function except
/// `sample_individual_feasible_with` needs every design column, so it calls this check before any region or random work.
pub(crate) fn require_complete_layout(layout: &ComponentLayout) -> Result<()> {
    if !layout.require_complete() {
        return Err(DesignOptError::InvalidInput(
            "component layout must cover every design variable".into(),
        ));
    }
    Ok(())
}

/// Validate region counts and widths against a layout, and optional projected outer bounds, without the
/// complete-partition check of `validate_regions`. The independent sampler uses it, because it accepts partial layouts.
fn validate_region_widths(
    regions: &[Region],
    layout: &ComponentLayout,
    domain: Option<&DesignBox>,
) -> Result<()> {
    if regions.len() != layout.n_components()
        || domain.is_some_and(|bounds| bounds.dimension() != layout.dimension)
    {
        return Err(DesignOptError::InvalidInput(
            "component region count and full-domain dimension must match the layout".into(),
        ));
    }
    for (component, region) in regions.iter().enumerate() {
        if region.bounds().dimension() != layout.indices[component].len() {
            return Err(DesignOptError::InvalidInput(
                "region width differs from its component layout".into(),
            ));
        }
        if let Some(bounds) = domain
            && *region.bounds() != layout.project_box(bounds, component)?
        {
            return Err(DesignOptError::InvalidInput(
                "region outer bounds differ from the projected design domain".into(),
            ));
        }
    }
    Ok(())
}

/// Validate finite sample-major full designs of the declared positive dimension.
fn validate_samples(samples: ArrayView2<'_, f64>, dimension: usize) -> Result<()> {
    if samples.ncols() != dimension || samples.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "component samples must be finite full-design rows".into(),
        ));
    }
    Ok(())
}

/// Convert a region error into the shared core error type at public component boundaries.
fn region_error(error: RegionError) -> DesignOptError {
    match error {
        RegionError::InvalidInput(message) => DesignOptError::InvalidInput(message),
        RegionError::CallbackFailure { operation, message } => {
            DesignOptError::Evaluation(format!("region callback {operation} failed: {message}"))
        }
        other => DesignOptError::Numerical(other.to_string()),
    }
}

/// Map an unavailable geometry status to the matching incomplete-trim status.
fn trim_status(status: GeometryStatus) -> ComponentTrimStatus {
    if status == GeometryStatus::WorkLimit {
        ComponentTrimStatus::WorkLimit
    } else {
        ComponentTrimStatus::GeometryUnavailable
    }
}

/// Map unavailable geometry to an ordinary workflow stop, preserving work caps separately.
fn geometry_termination(status: GeometryStatus) -> ComponentTerminationReason {
    if status == GeometryStatus::WorkLimit {
        ComponentTerminationReason::WorkLimit
    } else {
        ComponentTerminationReason::GeometryUnavailable
    }
}

/// Convert shared stopping facts into the component result enum without losing any reason.
fn component_stop_reason(reason: SsoTerminationReason) -> ComponentTerminationReason {
    match reason {
        SsoTerminationReason::NotRun => ComponentTerminationReason::NotRun,
        SsoTerminationReason::NoValidSample => ComponentTerminationReason::NoValidSample,
        SsoTerminationReason::ConsolidationComplete => {
            ComponentTerminationReason::ConsolidationComplete
        }
        SsoTerminationReason::ExplorationConverged => {
            ComponentTerminationReason::ExplorationConverged
        }
        SsoTerminationReason::WorkLimit => ComponentTerminationReason::WorkLimit,
        SsoTerminationReason::GeometryUnavailable => {
            ComponentTerminationReason::GeometryUnavailable
        }
        SsoTerminationReason::GeometryIncomplete => ComponentTerminationReason::GeometryIncomplete,
        SsoTerminationReason::EvaluationLimit => ComponentTerminationReason::EvaluationLimit,
        SsoTerminationReason::ConsolidationEvaluationLimit => {
            ComponentTerminationReason::ConsolidationEvaluationLimit
        }
        SsoTerminationReason::ExplorationEvaluationLimit => {
            ComponentTerminationReason::ExplorationEvaluationLimit
        }
        SsoTerminationReason::IterationLimit => ComponentTerminationReason::IterationLimit,
        SsoTerminationReason::Stopped => ComponentTerminationReason::Stopped,
    }
}

/// Update component growth from rollback, purity, and measured product increase.
/// Inputs have the same domains as `adapt_component_growth_with`; output includes its decision.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep rollback, purity, measured product sizes, dimension, and the mutable growth policy explicit."
)]
fn update_component_growth(
    rate: f64,
    rollback: bool,
    purity: f64,
    grown: f64,
    previous: f64,
    dimension: usize,
    options: &ComponentSsoOptions,
    custom: &mut Option<&mut BoxGrowthAdaptation<'_>>,
) -> Result<(f64, GrowthRateUpdate)> {
    if !options.adaptive_growth {
        return Ok((rate, GrowthRateUpdate::NotAdaptive));
    }
    if rollback {
        return Ok((
            (rate * crate::workflow::rollback_growth_factor(options.minimum_growth_factor))
                .clamp(options.minimum_growth_rate, options.maximum_growth_rate),
            GrowthRateUpdate::ReducedAfterRollback,
        ));
    }
    if purity >= 1.0 && options.do_not_adapt_on_full_purity {
        return Ok((rate, GrowthRateUpdate::SkippedFullPurity));
    }
    if !(grown - previous).is_finite() {
        return Ok((rate, GrowthRateUpdate::SkippedUnavailableMeasure));
    }
    if grown <= previous {
        return Ok((rate, GrowthRateUpdate::SkippedNoMeasuredIncrease));
    }
    Ok((
        adapt_component_growth_with(rate, purity, grown, previous, dimension, options, custom)?,
        GrowthRateUpdate::Adapted,
    ))
}

impl ComponentSsoOptions {
    /// Check a numeric seed box before it becomes regions, as [`optimize_components_from_box`] does.
    ///
    /// A seed with a zero-width interval needs a positive effective growth rate when exploration runs, because
    /// otherwise the regions can never grow. The effective rate is `growth_rate`, clipped to the growth-rate
    /// bounds with `adaptive_growth`. Explicit initial regions are not checked here.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::phase_iterations`], and `InvalidInput` for a zero-width interval with a zero effective
    /// growth rate while exploration runs.
    pub fn validate_numeric_seed(&self, initial: &DesignBox) -> Result<()> {
        let (exploration, _) = self.phase_iterations()?;
        let rate = if self.adaptive_growth {
            self.growth_rate
                .clamp(self.minimum_growth_rate, self.maximum_growth_rate)
        } else {
            self.growth_rate
        };
        if exploration > 0
            && rate == 0.0
            && initial
                .lower()
                .iter()
                .zip(initial.upper())
                .any(|(lower, upper)| lower == upper)
        {
            return Err(DesignOptError::InvalidInput("a numeric initial design with a zero-width interval needs positive effective growth".into()));
        }
        Ok(())
    }
}

/// Estimate viable volume from a retained full-design sample mask.
/// Return viable count divided by all rows in their bounding box, times its volume.
/// Empty or single-point viable sets have zero volume. The core measure can return final overflow or underflow.
pub(crate) fn viable_box_volume(
    samples: ArrayView2<'_, f64>,
    retained: &Array1<bool>,
) -> Result<f64> {
    if retained.len() != samples.nrows() {
        return Err(DesignOptError::InvalidInput(
            "viable volume mask must align with samples".into(),
        ));
    }
    let indices: Vec<usize> = retained
        .iter()
        .enumerate()
        .filter_map(|(row, keep)| keep.then_some(row))
        .collect();
    if indices.is_empty() {
        return Ok(0.0);
    }
    let mut lower = samples.row(indices[0]).to_owned();
    let mut upper = lower.clone();
    for &row in &indices[1..] {
        for column in 0..samples.ncols() {
            lower[column] = lower[column].min(samples[[row, column]]);
            upper[column] = upper[column].max(samples[[row, column]]);
        }
    }
    let bounds = DesignBox::new(lower, upper)?;
    let count = bounds
        .contains(samples)?
        .iter()
        .filter(|inside| **inside)
        .count();
    designopt_core::box_measure(&bounds, indices.len() as f64 / count as f64, None, None)
}

/// Size optimizer proposals using actual measures or the explicit sampling-box convention.
/// Missing geometric estimates stay None in retained records. This temporary numeric size
/// supports growth and sampling only; it does not assert a measured or certified region volume.
fn proposal_product_measure(regions: &[Region], measures: &[MeasureEstimate]) -> RegionResult<f64> {
    let mut sizing = Vec::with_capacity(measures.len());
    for (region, estimate) in regions.iter().zip(measures) {
        let mut temporary = estimate.clone();
        if temporary.value.is_none() {
            temporary.value = Some(
                designopt_core::box_measure(region.sampling_box(), 1.0, None, None)
                    .map_err(|error| RegionError::InvalidInput(error.to_string()))?,
            );
        }
        sizing.push(temporary);
    }
    product_measure(&sizing)
}
