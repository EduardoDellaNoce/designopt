//! Shared sample-major numerical contracts for DesignOptRs.
//! Each sample occupies one matrix row. Numerical values use double precision.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// RBT-01 (Rust Basics Teaching): Find crate and module boundaries.
// This package builds a library. Rust calls that compiled library a crate.
// Cargo.toml groups packages into a workspace; lib.rs starts this crate.
// mod typed_mapping loads a child module from typed_mapping.rs.
// use makes a path available here. pub use also exposes that item to callers.
// crate:: starts at this crate's root. super:: starts at the parent module.
// The package name designopt-core becomes designopt_core in Rust imports.

pub use ndarray;

mod typed_mapping;
pub use typed_mapping::{
    CallableMapping, CallableMappingMetadata, CallableMappingResponseMetadata, FeasibilityFunction,
    MappingPrediction, MappingPredictor, MappingResult, MeasureOutput, SurrogateMapping,
    SurrogateMappingMetadata,
};
mod region_distances;
pub use region_distances::{
    DistanceFunction, DistanceMetricSource, PointDistanceOptions, RegionDistanceOptions,
    prepare_distance_metric,
};
mod boundary_selection;
pub use boundary_selection::{
    BoundarySelectionOptions, BoundarySelectionResult, boundary_samples, boundary_samples_with,
    closest_points_with_different_labels, closest_points_with_different_labels_with,
    validate_boundary_inputs,
};
mod point_selection;
pub use point_selection::{
    DistancePathResult, SelectMaxDistanceResult, select_max_distance, select_max_distance_with,
    sort_min_distance, sort_min_distance_with,
};
mod region_line_search;
pub use region_line_search::{
    RegionLineSearchHistory, RegionLineSearchOptions, RegionLineSearchPhase,
    RegionLineSearchResult, RegionLineSearchTermination, region_limit_line_search,
};
mod region_growth;
pub use region_growth::{RegionGrowthResult, grow_positive_label_region};
mod box_region_sampling;
pub use box_region_sampling::{
    BoxRegionCriterion, BoxRegionSamplingOptions, BoxRegionSamplingResult, BoxSamplingMethod,
    need_sized_batch, sample_box_region,
};
mod classification_membership;
mod conversion;
mod evaluation_metadata;
pub use evaluation_metadata::EvaluationMetadata;
mod function_evaluation;
pub use classification_membership::{
    ClassificationEvaluationArrays, classification_membership_metrics,
};
pub use function_evaluation::{
    FunctionEvaluation, SampleEvaluationMode, evaluate_samples, evaluate_samples_per_row,
};
// SHA-256 digests of byte messages.
mod digest;
pub use digest::{Sha256, sha256_hex};
mod derivative_reuse;
pub use derivative_reuse::gradient_from_function_values;
mod differentiation;
mod finite_difference_diagnostics;
pub use finite_difference_diagnostics::{
    FiniteDifferenceCoefficientResult, finite_differences_coefficients_with_diagnostics,
};
mod signal_differentiation;
pub use signal_differentiation::{SignalDerivativeResult, SignalSpacing, signal_derivative};
mod distance;
pub use differentiation::{
    DerivativeDiagnostics, DerivativeOrder, DifferentiationOptions, DifferentiationResult,
    DifferentiationTermination, differentiate, finite_differences_coefficients,
    finite_differences_derivative,
};
pub use distance::{
    DistanceMetric, PreparedDistanceMetric, StatisticalDistance, pairwise_distances,
    pairwise_distances_with_workers,
};
mod geometry;
mod grid;
pub use grid::{DesignSpaceGridData, GridResponse, compute_design_space_grid_value};
mod hit_and_run;
pub use hit_and_run::{
    HitAndRunHistory, HitAndRunOptions, HitAndRunProposal, HitAndRunResult, HitAndRunTermination,
    HitAndRunThinning, HitAndRunTransition, RaySearchStrategy, sample_hit_and_run,
};
mod indexing;
pub use indexing::{IndexBaseConversion, IndexBaseDirection, IndexQuery, convert_index_base};
mod latin;
pub use latin::{
    LatinCandidateDiagnostics, LatinHypercubeCriterion, LatinHypercubeOptions,
    LatinHypercubeResult, LatinHypercubeStrength, LatinOptimization, LloydGeometryDiagnostics,
    LloydIteration, LloydOptions, LloydResult, LloydTermination, LloydVoronoiMode, LloydWork,
    relax_lloyd_unit, sample_latin_hypercube_with_options,
};
mod metrics;
pub use metrics::{
    ClassificationCounts, ClassificationMetrics, ConfusionMatrix,
    classification_evaluation_metrics, classification_metrics, confusion_matrix,
};
mod functional_factory;
mod functional_setup;
pub use functional_factory::{ContinuousVariableMappingWithFactory, FunctionalCurve};
mod integration;
mod interpolation;
pub use conversion::{
    DeficitConversion, DeficitConversionPolicy, PreparedDeficitConversion, finite_solver_residuals,
    measure_normalization_factors, measure_to_deficit,
};
pub use functional_setup::{ContinuousMappingOptions, ContinuousMappingSetup};
pub use geometry::{
    Ellipsoid, bounding_boxes, box_measure, box_relative_change, box_volumes, circle_2d,
    compute_affine_rank, ellipse_2d, ellipsoid_3d, sphere_3d,
};
pub use integration::{
    AuxiliaryOutputPolicy, IntegrationOptions, IntegrationResult, IntegrationStage, OdeEvaluation,
    RungeKuttaMethod, RungeKuttaTableau, integrate_ode_runge_kutta,
    integrate_ode_runge_kutta_with_outputs,
};
pub use interpolation::{
    ContinuousVariableMapping, FunctionalMapping, FunctionalVariable, InterpolationCurve,
    InterpolationMethod,
};
mod mapping;
mod number_format;
// The choice-name rule of every parser of a named choice. Callers name it as
// `designopt_core::choice_names`.
pub mod choice_names;
pub use number_format::format_general;
// Opt-in parallel loops with results in input order. Callers name it as `designopt_core::parallel`.
pub mod parallel;
mod sampling;
mod scoring_policy;
// Rename staged output onto its destination, with a short retry of a rename that Windows refuses.
mod staged_rename;
pub use staged_rename::{rename_staged, retry_staged_rename};
mod signal;
mod stencil_differentiation;
pub use mapping::{
    BottomUpMapping, FixedVariableDesignData, FixedVariableMapping, MappedDesignEvaluator,
    MappingDiagnostics, MappingResponse,
};
pub use sampling::{
    SamplingHistory, SamplingResult, sample_full_factorial, sample_latin_hypercube,
};
pub use scoring_policy::{
    BadScorePolicy, DeficitScore, DeficitScoringPolicy, GoodScorePolicy,
    score_deficits_with_callbacks, score_deficits_with_policy,
};
pub use signal::{
    FilterKind, FilterOptions, FilterResult, FilterState, FilterTimeConstantPolicy,
    derivative_with_low_pass_filter, filter_first_order, low_pass_filter_first_order,
    spencer_smoothing,
};
pub use stencil_differentiation::{
    FittedCoordinateStencil, StencilDerivativeResult, StencilDifferentiationOptions,
    StencilDifferentiationPlan, StencilEvaluationAdapter, StencilFunction, StencilSampleLayout,
    StencilStepSize, differentiate_stencil,
};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::Rng;

// RBT-02: Read a typed failure.
// A failure selects one named alternative and its String message. These alternatives form an enum.
// String owns text. The .into() calls below convert quoted text into the required String.
// Result<T> holds either Ok(T) or Err(DesignOptError); T names the returned value's type.
// #[...] attaches information to the next item. Rust calls this an attribute.
// derive generates implementations for the listed traits. thiserror::Error supplies the error interface.
// format! builds a message. The ! marks a macro call, which expands code during compilation.
// An Ok value can still hold incomplete work. Read the method's result fields.

/// A typed failure in configuration, numerical arithmetic, evaluation, or input/output.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DesignOptError {
    /// An input does not satisfy the public contract.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// A required numerical result cannot be represented or calculated reliably.
    #[error("numerical failure: {0}")]
    Numerical(String),
    /// A user model or callback could not evaluate its inputs.
    #[error("evaluation failure: {0}")]
    Evaluation(String),
    /// A file or another input/output resource could not be accessed.
    #[error("input/output failure: {0}")]
    Io(String),
}

/// A successful value of type `T`, or a typed DesignOptRs failure.
pub type Result<T> = std::result::Result<T, DesignOptError>;

// RBT-03: Construct an owned record.
// The lower and upper fields form one record, called a struct.
// Private fields keep construction inside this crate.
// impl attaches functions to this type. Self names DesignBox within that implementation.
// fn declares a function. In new, lower: Array1<f64> gives a parameter's name and type.
// -> Result<Self> gives its return type.
// f64 stores 64-bit floating-point values. Array1<f64> owns a one-axis array of those values.
// Passing these arrays by value transfers their ownership into this call.
// Moving them into Self transfers their buffers without cloning them.
// The final expression has no semicolon, so its value becomes the function result.

/// A nonempty axis-aligned box with finite, inclusive, ordered coordinate bounds.
/// A coordinate can be fixed by setting both bounds to the same value.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct DesignBox {
    lower: Array1<f64>,
    upper: Array1<f64>,
}

impl DesignBox {
    /// Construct a box from equally sized, nonempty finite bound vectors.
    /// Return an input error if any lower bound exceeds its upper bound.
    pub fn new(lower: Array1<f64>, upper: Array1<f64>) -> Result<Self> {
        if lower.is_empty() || lower.len() != upper.len() {
            return Err(DesignOptError::InvalidInput(
                "box bounds must be nonempty and have equal dimensions".into(),
            ));
        }
        for (index, (&low, &high)) in lower.iter().zip(upper.iter()).enumerate() {
            if !low.is_finite() || !high.is_finite() || low > high {
                return Err(DesignOptError::InvalidInput(format!(
                    "box coordinate {index} requires finite bounds with lower <= upper"
                )));
            }
        }
        Ok(Self { lower, upper })
    }

    // RBT-04: Borrow stored arrays.
    // The accessors lend their arrays instead of transferring ownership.
    // &self and the returned &Array1 are shared references.
    // Their use must end before the borrowed box becomes invalid. This bound is a reference's lifetime.
    // contains below accepts ArrayView2<'_, f64>, a two-axis borrowed array view.
    // '_ asks the compiler to infer that view's lifetime. Strides may separate adjacent entries.
    // contains returns one bool per row: true or false. Array indices start at zero.

    /// Return the finite lower coordinate bounds without copying them.
    pub fn lower(&self) -> &Array1<f64> {
        &self.lower
    }

    /// Return the finite upper coordinate bounds without copying them.
    pub fn upper(&self) -> &Array1<f64> {
        &self.upper
    }

    /// Return the positive number of design coordinates.
    pub fn dimension(&self) -> usize {
        self.lower.len()
    }

    /// Return upper minus lower per coordinate. A length can overflow to positive infinity.
    pub fn lengths(&self) -> Array1<f64> {
        &self.upper - &self.lower
    }

    /// Return the ambient-dimensional volume, or zero when a coordinate is fixed.
    /// Binary scaling preserves compensating widths. Only the final result may overflow or underflow.
    pub fn volume(&self) -> f64 {
        box_measure(self, 1.0, None, None)
            .expect("checked box bounds and unit measure options are valid")
    }

    /// Test sample rows against inclusive bounds and return one Boolean per row.
    /// Sample width must match the box dimension. Nonfinite coordinates are outside.
    pub fn contains(&self, samples: ArrayView2<'_, f64>) -> Result<Array1<bool>> {
        if samples.ncols() != self.dimension() {
            return Err(DesignOptError::InvalidInput(
                "sample width must match box dimension".into(),
            ));
        }
        Ok(Array1::from_iter(samples.rows().into_iter().map(|row| {
            row.iter().enumerate().all(|(index, &value)| {
                value.is_finite() && self.lower[index] <= value && value <= self.upper[index]
            })
        })))
    }

    /// Expand both faces by `rate` times each domain length, then clip to `domain`.
    /// The rate must be finite and nonnegative. Boxes must have equal dimensions.
    /// Return an error if the expanded box does not intersect the domain.
    pub fn grow(&self, domain: &Self, rate: f64) -> Result<Self> {
        if self.dimension() != domain.dimension() || !rate.is_finite() || rate < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "growth requires equal dimensions and a finite nonnegative rate".into(),
            ));
        }
        // RBT-05: Change local buffers.
        // A local name cannot be reassigned unless its binding is mutable: let mut.
        // clone creates separate owned arrays here. Updating them leaves self's bound arrays intact.
        // f64 implements Copy, so scalar assignment copies a value without moving an array buffer.
        // for visits 0..self.dimension(); this range excludes its upper endpoint.
        // The if ... else expression produces the value assigned to step.

        let mut lower = self.lower.clone();
        let mut upper = self.upper.clone();
        for index in 0..self.dimension() {
            let width = domain.upper[index] - domain.lower[index];
            let step = if rate == 0.0 {
                0.0
            } else if width.is_finite() {
                rate * width
            } else {
                // Scale first when the unscaled domain length overflows.
                rate * domain.upper[index] - rate * domain.lower[index]
            };
            lower[index] = (self.lower[index] - step).max(domain.lower[index]);
            upper[index] = (self.upper[index] + step).min(domain.upper[index]);
        }
        Self::new(lower, upper)
    }
}

/// Requirement deficits with one design per row and two separate requirement groups.
///
/// An evaluation can also carry the optional `EvaluationMetadata` of its evaluator call, such as the cost of a
/// composite evaluator. The metadata is shared, not copied, and serialization skips it.
/// Two evaluations are equal when their deficits are equal and both have no metadata, or both share one
/// metadata value (`EvaluationMetadata::ptr_eq`). Two separately created metadata values are never equal,
/// which is the identity rule of DesignOptPy for opaque metadata.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DesignEvaluation {
    performance_deficit: Array2<f64>,
    physical_feasibility_deficit: Array2<f64>,
    /// Optional evaluator metadata of this batch. Serde skips it.
    #[serde(skip)]
    metadata: Option<EvaluationMetadata>,
}

impl PartialEq for DesignEvaluation {
    /// Compare both deficit matrices, and the metadata by identity: both absent, or both share one value.
    fn eq(&self, other: &Self) -> bool {
        self.performance_deficit == other.performance_deficit
            && self.physical_feasibility_deficit == other.physical_feasibility_deficit
            && match (&self.metadata, &other.metadata) {
                (None, None) => true,
                (Some(first), Some(second)) => first.ptr_eq(second),
                _ => false,
            }
    }
}

impl DesignEvaluation {
    /// Construct an evaluation from two deficit matrices with equal row counts.
    /// Zero-column groups are valid. Reject NaN and preserve signed infinity.
    /// Nonpositive deficits satisfy requirements. Positive infinity explicitly rejects a design.
    /// The evaluation has no metadata; `with_metadata` attaches it.
    pub fn new(
        performance_deficit: Array2<f64>,
        physical_feasibility_deficit: Array2<f64>,
    ) -> Result<Self> {
        if performance_deficit.nrows() != physical_feasibility_deficit.nrows() {
            return Err(DesignOptError::InvalidInput(
                "deficit groups require equal row counts".into(),
            ));
        }
        // RBT-06: Visit entries with a closure.
        // iter visits borrowed entries one at a time. This visiting mechanism is an iterator.
        // chain visits both groups without joining their array storage. any stops at the first true result.
        // |x| x.is_nan() supplies a small callable expression, called a closure.
        // In DesignBox::new, zip pairs entries and enumerate adds each zero-based index.
        // Its (index, (&low, &high)) pattern extracts names and copied values from the nested tuple.

        if performance_deficit
            .iter()
            .chain(physical_feasibility_deficit.iter())
            .any(|x| x.is_nan())
        {
            return Err(DesignOptError::InvalidInput(
                "deficits must not contain NaN".into(),
            ));
        }
        Ok(Self {
            performance_deficit,
            physical_feasibility_deficit,
            metadata: None,
        })
    }

    /// Return this evaluation with `metadata` attached, replacing any earlier metadata. `None` removes it.
    ///
    /// Input: the evaluation, by value, and the optional shared metadata of the evaluator call that produced it.
    /// Output: the same deficits with that metadata. Nothing is copied: the deficits move and the metadata is shared.
    pub fn with_metadata(mut self, metadata: Option<EvaluationMetadata>) -> Self {
        self.metadata = metadata;
        self
    }

    /// Return the evaluator metadata of this evaluation, or `None` when the evaluator attached none.
    pub fn metadata(&self) -> Option<&EvaluationMetadata> {
        self.metadata.as_ref()
    }

    /// Return sample-major performance deficits without copying them.
    pub fn performance_deficit(&self) -> &Array2<f64> {
        &self.performance_deficit
    }

    /// Return sample-major physical feasibility deficits without copying them.
    pub fn physical_feasibility_deficit(&self) -> &Array2<f64> {
        &self.physical_feasibility_deficit
    }

    /// Return the shared sample row count of both deficit groups.
    pub fn n_samples(&self) -> usize {
        self.performance_deficit.nrows()
    }

    /// Give back both deficit matrices without a copy: the performance deficits first, then the
    /// physical feasibility deficits.
    ///
    /// Input: the evaluation, by value. Output: the two matrices that `new` received, unchanged.
    /// A caller that labels owned deficits uses this to keep them after the labels exist, so the
    /// labels need no copy of the matrices. The metadata is dropped; read `metadata` first to keep it.
    pub fn into_parts(self) -> (Array2<f64>, Array2<f64>) {
        (self.performance_deficit, self.physical_feasibility_deficit)
    }
}

// RBT-10: Share a callable interface.
// Models supply evaluate through a common interface. Rust calls this interface a trait.
// impl<F> ... for F supplies that method for every callable type F satisfying the where requirements.
// F stands for a concrete type chosen during compilation. These requirements are generic trait bounds.
// FnMut permits a callable to update captured state, such as a counter. The wrapper calls it directly.
// RBT-12 explains for<'a>. sample_box below uses the same compile-time type selection through impl Rng.

/// Evaluate design rows with a mutable model or closure, without thread-safety requirements.
pub trait DesignEvaluator {
    /// Evaluate finite sample rows and return both deficit groups or a typed failure.
    /// Return one deficit row per input row. The implementation defines the design dimension.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation>;

    /// Return a caller-defined copy of evaluator values for a run record, or `None`.
    ///
    /// Input: the evaluator, read only. Output: `Ok(Some(value))` with any value that the implementation chooses, for
    /// example its call count or its model parameters, or `Ok(None)` when it has nothing to record. The default
    /// returns `Ok(None)`, and the closure implementation keeps the default. An error propagates to the caller of the run.
    ///
    /// Solution space optimization (SSO) calls it once per run, after its input checks and before the first batch,
    /// also when no batch runs. The run stores the value unchanged in `evaluator_snapshot`; it copies no other
    /// evaluator state. The method takes `&self`, so the run can call it while it holds the evaluator. A callback
    /// stored in the run options could not borrow the evaluator that the run holds mutably, so the evaluator itself
    /// supplies the snapshot. DesignOptPy passes the same function as the option `evaluator_snapshot`.
    fn snapshot(&self) -> Result<Option<EvaluationMetadata>> {
        Ok(None)
    }
}

impl<F> DesignEvaluator for F
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<DesignEvaluation>,
{
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        self(samples)
    }
}

/// Draw `count` independent uniform design rows, using the caller-owned random number generator.
/// Return a finite `count` by dimension matrix. Fixed coordinates retain their exact bound.
/// Zero count returns a zero-row matrix. Convex interpolation avoids overflowing opposite-bound differences.
pub fn sample_box(bounds: &DesignBox, count: usize, rng: &mut impl Rng) -> Result<Array2<f64>> {
    if count
        .checked_mul(bounds.dimension())
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "sample matrix dimensions exceed addressable memory".into(),
        ));
    }
    let mut samples = Array2::zeros((count, bounds.dimension()));
    for mut row in samples.rows_mut() {
        for (index, value) in row.iter_mut().enumerate() {
            let lower = bounds.lower()[index];
            let upper = bounds.upper()[index];
            *value = if lower == upper {
                lower
            } else {
                let fraction: f64 = rng.random();
                (lower * (1.0 - fraction) + upper * fraction).clamp(lower, upper)
            };
        }
    }
    Ok(samples)
}

/// Label deficit rows by their signs alone, without a score.
///
/// Input: a deficit matrix with one row per design and one column per requirement. Deficits must not
/// contain NaN; every other value, also an infinity, is accepted. Output: one label per row. A row is
/// true when every deficit of the row is nonpositive. Negative infinity disables a requirement, and
/// positive infinity rejects the row. An empty row is true.
///
/// The labels equal the labels of `score_deficits`, `score_deficits_with_policy`, and
/// `score_deficits_with_callbacks`, because those labels also depend on the deficit signs only.
/// Weights, score policies, and score callbacks change the scores, never the labels, so this
/// function takes none of them. It also computes no logarithm, exponential, or norm. Use it when
/// a caller needs the labels and would drop the scores.
pub fn label_deficits(deficits: ArrayView2<'_, f64>) -> Result<Array1<bool>> {
    if deficits.iter().any(|value| value.is_nan()) {
        return Err(DesignOptError::InvalidInput(
            "deficits must not contain NaN".into(),
        ));
    }
    Ok(Array1::from_iter(
        deficits
            .rows()
            .into_iter()
            .map(|row| row.iter().all(|value| *value <= 0.0)),
    ))
}

/// Label deficit rows and return one default score per row.
///
/// Deficits must not contain NaN. Optional weights are positive finite scalars or requirement-width vectors.
/// Labels depend only on deficits: every nonpositive deficit satisfies its requirement.
/// Positive infinity rejects a row with score infinity. Negative infinity disables a requirement.
/// Empty or all-inactive rows are good with score -1. Any active zero margin gives score zero.
///
/// Scores of good rows are negative geometric means, using weights as normalized active exponents.
/// Scores of bad rows use stable Euclidean norms of weighted positive deficits.
/// Finite inputs that produce unrepresentable violation scores return numerical errors.
pub fn score_deficits(
    deficits: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<(Array1<bool>, Array1<f64>)> {
    if deficits.iter().any(|value| value.is_nan()) {
        return Err(DesignOptError::InvalidInput(
            "deficits must not contain NaN".into(),
        ));
    }
    if let Some(weights) = weights
        && ((weights.len() != 1 && weights.len() != deficits.ncols())
            || weights
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0))
    {
        return Err(DesignOptError::InvalidInput(
            "weights must be positive finite values with scalar or requirement width".into(),
        ));
    }
    let weight_at = |index: usize| -> f64 {
        weights.map_or(1.0, |weights| {
            weights[if weights.len() == 1 { 0 } else { index }]
        })
    };
    let mut labels = Array1::from_elem(deficits.nrows(), true);
    let mut scores = Array1::from_elem(deficits.nrows(), -1.0);
    for (row_index, row) in deficits.rows().into_iter().enumerate() {
        let good = row.iter().all(|value| *value <= 0.0);
        labels[row_index] = good;
        if row.iter().any(|value| *value == f64::INFINITY) {
            scores[row_index] = f64::INFINITY;
        } else if !good {
            let mut norm: f64 = 0.0;
            for (index, &value) in row.iter().enumerate() {
                if value > 0.0 {
                    let weighted = value * weight_at(index);
                    if !weighted.is_finite() || weighted == 0.0 {
                        return Err(DesignOptError::Numerical(
                            "weighted positive deficit is unrepresentable".into(),
                        ));
                    }
                    norm = norm.hypot(weighted);
                }
            }
            if !norm.is_finite() {
                return Err(DesignOptError::Numerical(
                    "violation norm overflowed".into(),
                ));
            }
            scores[row_index] = norm;
        } else if row.iter().any(|value| *value == 0.0) {
            scores[row_index] = 0.0;
        } else {
            let largest_weight = row
                .iter()
                .enumerate()
                .filter(|(_, value)| value.is_finite())
                .map(|(index, _)| weight_at(index))
                .fold(0.0, f64::max);
            if largest_weight == 0.0 {
                continue;
            }
            let total: f64 = row
                .iter()
                .enumerate()
                .filter(|(_, value)| value.is_finite())
                .map(|(index, _)| weight_at(index) / largest_weight)
                .sum();
            let mut log_mean = 0.0;
            let mut correction = 0.0;
            let mut min_log = f64::INFINITY;
            let mut max_log = f64::NEG_INFINITY;
            for (index, &value) in row.iter().enumerate() {
                if value.is_finite() {
                    let log_margin = (-value).ln();
                    min_log = min_log.min(log_margin);
                    max_log = max_log.max(log_margin);
                    // Compensated addition reduces cancellation between extreme logarithms.
                    let term = ((weight_at(index) / largest_weight) / total) * log_margin;
                    let adjusted = term - correction;
                    let updated = log_mean + adjusted;
                    correction = (updated - log_mean) - adjusted;
                    log_mean = updated;
                }
            }
            scores[row_index] = -log_mean.clamp(min_log, max_log).exp();
            if !scores[row_index].is_finite() || scores[row_index] == 0.0 {
                return Err(DesignOptError::Numerical(
                    "geometric margin is unrepresentable".into(),
                ));
            }
        }
    }
    Ok((labels, scores))
}
