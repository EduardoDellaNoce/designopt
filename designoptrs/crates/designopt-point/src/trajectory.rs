//! Plain trajectories of point-optimization results, for result figures.
//!
//! Behavior: [`RetainedTrajectory::trajectory`] copies the initial design of a result and every
//! retained record into one [`PointTrajectory`] of plain arrays. Row 0 is the initial design at
//! iteration 0; row `k` is record `k - 1` with its own one-based iteration number. The method copies
//! the recorded designs, scalars, retained gradients, and feasibility verdicts. It makes no model
//! call and changes no count. A result without retained records gives one row, the initial design.
//!
//! Theory: a solver can keep a sparse history, for example every second record
//! (`history_stride: 2`). The retained iteration numbers then have gaps, such as 1, 2, 4, 6.
//! The trajectory keeps these numbers unchanged. Renumbering the rows 0, 1, 2, 3 would compress the
//! solver work between retained records and would draw the progress per iteration wrongly.
//!
//! An unavailable value is `None` (the crate rule), never NaN or zero: the initial scalar is
//! `None` when the solver could not evaluate the initial design. The figures of
//! `designopt-plotting` take plain `f64` slices, in which a nonfinite value marks a missing value.
//! Convert at that boundary:
//!
//! ```
//! # use designopt_point::trajectory::PointTrajectory;
//! # fn convert(trajectory: &PointTrajectory) -> Vec<f64> {
//! let objective_values: Vec<f64> =
//!     trajectory.objective_values.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
//! # objective_values
//! # }
//! ```
//!
//! These result types implement [`RetainedTrajectory`]:
//!
//! | Result type | Retained gradient of record `k` | Feasibility of record `k` |
//! | --- | --- | --- |
//! | [`GradientOptimizationResult`] (steepest descent, conjugate gradients, quasi-Newton, modified Newton) | `record.gradient` at `record.starting_point`, when retained | `None` |
//! | [`OptimizationResult`] (projected limited-memory BFGS) | `record.gradient` at `record.starting_point` | `None` |
//! | [`TrustRegionResult`], [`TruncatedNewtonResult`], [`SpectralProjectedGradientResult`], reflective and dogbox fits | `record.gradient` at `record.starting_point`, when retained | `None` |
//! | [`LeastSquaresResult`] (Gauss-Newton, Levenberg-Marquardt) | `record.gradient` at `record.starting_point` | `None` |
//! | [`NelderMeadResult`], [`PowellConjugateDirectionsResult`], [`SubplexResult`], [`ImplicitFilteringResult`] | `None` | `None` |
//! | [`PatternSearchResult`] | `None` | `None` |
//! | [`InterpolationResult`](crate::interpolation::InterpolationResult) | `None` | `None` |
//! | [`ConstrainedPatternSearchResult`] | `None` | `Some(record.feasible)` |
//!
//! The initial row has no retained gradient and no recorded verdict (`None`). A caller of another
//! result type (population, constrained, or programming methods) builds a [`PointTrajectory`] from
//! the public fields of that result.
//!
//! Gradient arrows: [`summary_gradient`] resolves the schematic gradient arrow of a result figure
//! under a [`GradientPolicy`]. The plotting crate draws the returned [`SummaryGradient`] and calls
//! no model itself. A retained gradient is the derivative of the solver's evaluator scalar at the
//! record's `starting_point`; a least-squares record keeps `J^T r`, the gradient of half the
//! residual sum of squares. It matches a figure background only when the background shows that
//! scalar, or a positive multiple of it, which gives the same direction. An origin outside the
//! plotted region would place the arrow at an undrawn design, so such a record is skipped.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::differentiation::{
    CoordinateControl, DEFAULT_GRADIENT_STEP, FirstDerivativeStencil, counted_stencil_gradient,
};
use crate::dogbox::DogboxIteration;
use crate::gradient_methods::GradientOptimizationResult;
use crate::implicit_filtering::ImplicitFilteringResult;
use crate::least_squares::LeastSquaresResult;
use crate::nelder_mead::NelderMeadResult;
use crate::powell_conjugate_directions::PowellConjugateDirectionsResult;
use crate::spectral_projected_gradient::SpectralProjectedGradientResult;
use crate::subplex::SubplexResult;
use crate::truncated_newton::TruncatedNewtonResult;
use crate::trust_region::TrustRegionResult;
use crate::trust_region_reflective::TrustRegionReflectiveIteration;
use crate::{
    ConstrainedPatternSearchResult, Objective, OptimizationResult, PatternSearchResult, PointBounds,
};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1};
use serde::{Deserialize, Serialize};

/// One retained gradient and the design at which the solver evaluated it.
#[derive(Clone, Debug)]
pub struct RetainedGradient {
    /// Design before the step (the record's `starting_point`), shape (n,).
    pub origin: Array1<f64>,
    /// Gradient of the solver scalar at `origin`, shape (n,). A least-squares record stores the
    /// gradient of its sum-of-squares objective, `J^T r`.
    pub gradient: Array1<f64>,
}

/// Initial design followed by every retained record, as plain arrays for figures.
///
/// All vectors have one entry per row of `points`.
#[derive(Clone, Debug)]
pub struct PointTrajectory {
    /// 0 for the initial design, then each record's one-based iteration number. Strictly
    /// increasing for the implementing solver results. Retained numbers keep their gaps.
    pub iterations: Vec<f64>,
    /// Initial design, then each record's design; one row per entry of `iterations`, shape
    /// (rows, n).
    pub points: Array2<f64>,
    /// Recorded scalar per row. `None` marks an unavailable value (the result's
    /// `initial_objective_value: None`).
    pub objective_values: Vec<Option<f64>>,
    /// Retained gradient per row; `None` for the initial row and when the record keeps no
    /// gradient (for example with `retain_derivatives: false`).
    pub gradients: Vec<Option<RetainedGradient>>,
    /// Recorded feasibility verdict per row; `None` when the result records none. The initial row
    /// is always `None`: no record holds a verdict of the initial design.
    pub feasible: Vec<Option<bool>>,
}

/// Results that can list their retained trajectory.
pub trait RetainedTrajectory {
    /// Return the initial design followed by every retained record. Makes no model call.
    ///
    /// Output: a [`PointTrajectory`] with `1 + history.len()` rows. The iteration numbers, designs,
    /// and scalars are copied unchanged from the result.
    fn trajectory(&self) -> PointTrajectory;
}

/// One record as the trajectory reads it: iteration number, design, scalar, retained gradient,
/// and feasibility verdict.
type RecordRow<'a> = (
    usize,
    ArrayView1<'a, f64>,
    f64,
    Option<RetainedGradient>,
    Option<bool>,
);

/// Build a trajectory from the initial design and the records in order.
///
/// Inputs: the initial design (shape (n,)), its scalar (`None` when unavailable), and the records.
/// Output: the trajectory with the initial row first. The function copies values only.
fn build<'a>(
    initial_point: ArrayView1<'_, f64>,
    initial_objective_value: Option<f64>,
    records: impl ExactSizeIterator<Item = RecordRow<'a>>,
) -> PointTrajectory {
    let rows = records.len() + 1;
    let mut points = Array2::zeros((rows, initial_point.len()));
    points.row_mut(0).assign(&initial_point);
    let mut iterations = Vec::with_capacity(rows);
    let mut objective_values = Vec::with_capacity(rows);
    let mut gradients = Vec::with_capacity(rows);
    let mut feasible = Vec::with_capacity(rows);
    iterations.push(0.0);
    objective_values.push(initial_objective_value);
    gradients.push(None);
    feasible.push(None);
    for (row, (iteration, point, value, gradient, verdict)) in records.enumerate() {
        points.row_mut(row + 1).assign(&point);
        iterations.push(iteration as f64);
        objective_values.push(Some(value));
        gradients.push(gradient);
        feasible.push(verdict);
    }
    PointTrajectory {
        iterations,
        points,
        objective_values,
        gradients,
        feasible,
    }
}

/// Pair a retained gradient with the design at which it was evaluated.
fn retained(origin: &Array1<f64>, gradient: &Array1<f64>) -> RetainedGradient {
    RetainedGradient {
        origin: origin.clone(),
        gradient: gradient.clone(),
    }
}

impl RetainedTrajectory for GradientOptimizationResult {
    /// Copy the records of a gradient method. A record keeps its gradient only when the run
    /// retained derivatives.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    record
                        .gradient
                        .as_ref()
                        .map(|gradient| retained(&record.starting_point, gradient)),
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for OptimizationResult {
    /// Copy the records of projected limited-memory BFGS. Every record holds its starting gradient.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    Some(retained(&record.starting_point, &record.gradient)),
                    None,
                )
            }),
        )
    }
}

// These solvers keep the accepted point after each iteration. Only the gradient methods
// retain a derivative in physical coordinates at the start of the step.
macro_rules! accepted_trajectory {
    ($result:ty, $record:ident => $gradient:expr) => {
        impl RetainedTrajectory for $result {
            fn trajectory(&self) -> PointTrajectory {
                build(
                    self.initial_point.view(),
                    self.initial_objective_value,
                    self.history.iter().map(|$record| {
                        (
                            $record.iteration,
                            $record.point.view(),
                            $record.objective_value,
                            $gradient,
                            None,
                        )
                    }),
                )
            }
        }
    };
}

accepted_trajectory!(PowellConjugateDirectionsResult, record => None);
accepted_trajectory!(SubplexResult, record => None);
accepted_trajectory!(crate::cobyla::CobylaResult, record => None);
accepted_trajectory!(crate::uobyqa::UobyqaResult, record => None);
accepted_trajectory!(crate::newuoa::NewuoaResult, record => None);
accepted_trajectory!(crate::bobyqa::BobyqaResult, record => None);
accepted_trajectory!(crate::lincoa::LincoaResult, record => None);
accepted_trajectory!(ImplicitFilteringResult, record => None);
accepted_trajectory!(crate::nonlinear_branch_and_bound::NonlinearBranchAndBoundResult, record => None);
accepted_trajectory!(crate::outer_approximation::OuterApproximationResult, record => None);
accepted_trajectory!(crate::spatial_branch_and_bound::SpatialBranchAndBoundResult, record => None);
accepted_trajectory!(crate::dividing_rectangles::DividingRectanglesResult, record => None);
accepted_trajectory!(crate::simplicial_homology_global_optimization::SimplicialHomologyResult, record => None);
accepted_trajectory!(crate::sequential_model::SequentialModelResult<crate::radial_basis_optimization::RadialBasisIteration>, record => None);
accepted_trajectory!(crate::sequential_model::SequentialModelResult<crate::tree_parzen_estimator::TreeParzenEstimatorIteration>, record => None);
accepted_trajectory!(crate::sequential_model::SequentialModelResult<crate::random_forest_optimization::RandomForestIteration>, record => None);
accepted_trajectory!(crate::simulated_annealing::SimulatedAnnealingResult, record => None);
accepted_trajectory!(crate::basin_hopping::BasinHoppingResult, record => None);
accepted_trajectory!(crate::stogo::StogoResult, record => None);
accepted_trajectory!(crate::multistart::MultistartResult, record => None);

macro_rules! optional_gradient_trajectory {
    ($result:ty) => {
        accepted_trajectory!($result, record => record.gradient.as_ref().map(|g| retained(&record.starting_point, g)));
    };
}

optional_gradient_trajectory!(TruncatedNewtonResult);
optional_gradient_trajectory!(SpectralProjectedGradientResult);
optional_gradient_trajectory!(LeastSquaresResult<TrustRegionReflectiveIteration>);
optional_gradient_trajectory!(LeastSquaresResult<DogboxIteration>);

impl RetainedTrajectory for TrustRegionResult {
    /// Copy the records of the trust-region method. A record keeps its gradient only when the run
    /// retained derivatives.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    record
                        .gradient
                        .as_ref()
                        .map(|gradient| retained(&record.starting_point, gradient)),
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for LeastSquaresResult {
    /// Copy the records of a least-squares method. Every record holds the gradient `J^T r` of its
    /// sum-of-squares objective at the starting design.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    Some(retained(&record.starting_point, &record.gradient)),
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for NelderMeadResult {
    /// Copy the best vertex of each Nelder-Mead record. The method uses no gradient.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    None,
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for PatternSearchResult {
    /// Copy the incumbent of each pattern-search record. The method uses no gradient.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    None,
                    None,
                )
            }),
        )
    }
}

impl RetainedTrajectory for ConstrainedPatternSearchResult {
    /// Copy the incumbent of each constrained pattern-search record with its feasibility verdict.
    /// The initial row has no verdict, also when the result holds initial constraint values.
    fn trajectory(&self) -> PointTrajectory {
        build(
            self.initial_point.view(),
            self.initial_objective_value,
            self.history.iter().map(|record| {
                (
                    record.iteration,
                    record.point.view(),
                    record.objective_value,
                    None,
                    Some(record.feasible),
                )
            }),
        )
    }
}

/// Source of the schematic gradient arrow of a result figure.
///
/// The names are `"retained"`, `"reference"`, and `"none"` ([`GradientPolicy::as_str`]). Write
/// `GradientPolicy::None` with its enum path; a glob import of the variants would shadow
/// `Option::None`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GradientPolicy {
    /// The first retained gradient whose origin lies in the plotted region. It makes no
    /// objective call: it shows the derivative that the solver saved at the design where it
    /// evaluated it.
    Retained,
    /// A finite-difference gradient of the plotted scalar at the start design, clipped to the
    /// plotted region. Default.
    #[default]
    Reference,
    /// No arrow and no objective call.
    None,
}

impl GradientPolicy {
    /// Return the name: `"retained"`, `"reference"`, or `"none"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Retained => "retained",
            Self::Reference => "reference",
            Self::None => "none",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 3] = [Self::Retained, Self::Reference, Self::None];

    /// Return the policy that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|policy| designopt_core::choice_names::choice_name_matches(name, policy.as_str()))
    }
}
designopt_core::assert_choice_names!(GradientPolicy);

/// Finite-difference controls of the reference gradient arrow ([`GradientPolicy::Reference`]).
///
/// [`summary_gradient`] passes them, with the plotted region as the bounds, to the nominal
/// first-derivative sweep of [`crate::differentiation`], so every probe design stays inside the
/// drawn region. The sweep sends its probe rows in one `evaluate_rows` call when the objective
/// returns true from [`Objective::accepts_row_batches`].
#[derive(Clone, Debug)]
pub struct ReferenceGradientOptions {
    /// Positive finite relative step, one value for all coordinates or one per coordinate.
    /// Coordinate `i` starts with the step `relative_step[i] * max(|x_i|, typical_x[i])`.
    /// Default: `Scalar(`[`DEFAULT_GRADIENT_STEP`]`)`, the cube root of the machine epsilon (about
    /// `6.06e-6`).
    pub relative_step: CoordinateControl,
    /// Positive finite typical magnitude of the design coordinates, one value or one per
    /// coordinate. It sets the step scale where `|x_i|` is smaller. Default: `Scalar(1.0)`.
    pub typical_x: CoordinateControl,
    /// First-derivative stencil. Default: `Central`.
    ///
    /// `Forward` uses one probe per coordinate instead of two, plus the value at the origin.
    /// Tradeoff: its truncation error grows from `O(h^2)` to `O(h)`. For a unit-scale design and
    /// unit-scale derivatives, its relative error at the default step is near `6e-6`, against
    /// about `4e-11` for the central stencil. Pair it with
    /// [`DEFAULT_FORWARD_GRADIENT_STEP`](crate::differentiation::DEFAULT_FORWARD_GRADIENT_STEP),
    /// the square root of the machine epsilon, for a relative error near `1e-8` in that case.
    /// Larger derivatives, poor scaling, and noise give larger errors.
    pub stencil: FirstDerivativeStencil,
}

impl Default for ReferenceGradientOptions {
    /// Return the defaults that each field states.
    fn default() -> Self {
        Self {
            relative_step: CoordinateControl::Scalar(DEFAULT_GRADIENT_STEP),
            typical_x: CoordinateControl::Scalar(1.0),
            stencil: FirstDerivativeStencil::Central,
        }
    }
}

impl ReferenceGradientOptions {
    /// Check that the step and the typical magnitudes are positive and finite.
    ///
    /// The vector lengths are checked when the gradient is computed, because the options do not
    /// know the dimension.
    ///
    /// # Errors
    ///
    /// `InvalidInput`: the errors of [`CoordinateControl::validate`].
    pub fn validate(&self) -> Result<()> {
        self.relative_step.validate("relative_step")?;
        self.typical_x.validate("typical_x")
    }
}

/// The gradient arrow of a result figure: its policy, its origin, its gradient, and its cost.
#[derive(Clone, Debug)]
pub struct SummaryGradient {
    /// `Retained` or `Reference`; `summary_gradient` returns no arrow for `GradientPolicy::None`.
    pub policy: GradientPolicy,
    /// The iteration number of the selected record for `Retained`; `None` for `Reference`.
    pub iteration: Option<usize>,
    /// The design at which the gradient was evaluated, shape (2,).
    pub origin: Array1<f64>,
    /// The gradient of the plotted scalar at `origin`, shape (2,), finite.
    pub gradient: Array1<f64>,
    /// The objective rows that this crate evaluated for the arrow: 0 for `Retained`.
    pub evaluations: usize,
}

impl SummaryGradient {
    /// Return the legend name of the arrow: `"retained gradient, iteration {k}"` for a retained
    /// gradient, and `"gradient at the start"` for the reference gradient. The result figure
    /// adds the drawn direction (ascent or descent) to it.
    pub fn legend_label(&self) -> String {
        match self.iteration {
            Some(k) => format!("retained gradient, iteration {k}"),
            None => "gradient at the start".into(),
        }
    }
}

/// Resolve the gradient arrow of a result figure under a policy.
///
/// Inputs: `trajectory` of a two-variable result; `policy`; `region`, the plotted grid box (two
/// finite intervals with `lower < upper`); `objective`, the plotted scalar for `Reference` only
/// (the objective, or the merit when the figure background shows the merit); and `options`, the
/// finite-difference controls for `Reference` only (`None` gives the defaults).
///
/// Output: `Ok(None)` for `GradientPolicy::None`, and for `Retained` without a usable record.
/// `Retained` takes the first row after the initial row whose retained gradient and origin both
/// have two finite entries, whose gradient is not zero, and whose origin lies in `region` (bounds
/// included). A gradient of another size, such as an empty one, is unavailable evidence, not a
/// zero gradient, so it is skipped. `Retained` makes no objective call (`evaluations` 0).
/// `Reference` clips the start design (row 0) to `region` and differentiates `objective` there,
/// with `region` as the bounds of the sweep, so every probe stays in the drawn region.
/// `evaluations` counts the rows that this call evaluated: inside the region, the central stencil
/// evaluates two probes per coordinate and no center (4 rows), and the forward stencil evaluates
/// the center and one probe per coordinate (3 rows).
///
/// Convert the result for `designopt_plotting::point_optimization_results_svg` as
/// `GradientArrow { origin: [g.origin[0], g.origin[1]], gradient: [g.gradient[0], g.gradient[1]],
/// label: g.legend_label() }`. Compute the reference arrow only when the figure draws the
/// objective contour. The retained arrow needs no contour.
///
/// # Errors
///
/// `InvalidInput` for:
/// - `options` with a policy other than `Reference`;
/// - an objective with `Retained` or `GradientPolicy::None`, or no objective with `Reference`;
/// - invalid `options`;
/// - a trajectory with other than two design columns, without a row, or with another number of
///   iterations or gradient entries than rows;
/// - a region that is not two finite intervals with `lower < upper`;
/// - a selected record whose iteration is not a whole number in `usize` range (the legend prints
///   it).
///
/// Errors of the objective and of the finite-difference sweep (`Evaluation`, `Numerical`) pass
/// through.
pub fn summary_gradient(
    trajectory: &PointTrajectory,
    policy: GradientPolicy,
    region: &PointBounds,
    objective: Option<&mut dyn Objective>,
    options: Option<&ReferenceGradientOptions>,
) -> Result<Option<SummaryGradient>> {
    let reference = policy == GradientPolicy::Reference;
    if options.is_some() && !reference {
        return Err(invalid(
            "reference gradient options require the reference gradient policy",
        ));
    }
    if objective.is_some() && !reference {
        return Err(invalid(
            "the retained and none gradient policies make no objective call: pass no objective",
        ));
    }
    if reference && objective.is_none() {
        return Err(invalid("the reference gradient policy needs an objective"));
    }
    let defaults = ReferenceGradientOptions::default();
    let options = options.unwrap_or(&defaults);
    options.validate()?;
    let rows = trajectory.points.nrows();
    if trajectory.points.ncols() != 2 {
        return Err(invalid("summary gradients need a two-variable trajectory"));
    }
    if rows == 0 || trajectory.iterations.len() != rows || trajectory.gradients.len() != rows {
        return Err(invalid(
            "the trajectory needs at least one row and one iteration and one gradient entry per row",
        ));
    }
    if region.dimension() != 2
        || (0..2).any(|i| {
            let (low, high) = (region.lower()[i], region.upper()[i]);
            !(low.is_finite() && high.is_finite() && low < high)
        })
    {
        return Err(invalid(
            "the gradient region must be two finite intervals with lower < upper",
        ));
    }
    match policy {
        GradientPolicy::None => Ok(None),
        GradientPolicy::Retained => {
            let usable = |retained: &RetainedGradient| {
                let (g, o) = (&retained.gradient, &retained.origin);
                g.len() == 2
                    && o.len() == 2
                    && g.iter().chain(o.iter()).all(|v| v.is_finite())
                    && g[0].hypot(g[1]) > 0.0
                    && region.contains(o.view())
            };
            let Some((row, retained)) =
                trajectory
                    .gradients
                    .iter()
                    .enumerate()
                    .skip(1)
                    .find_map(|(row, gradient)| {
                        gradient.as_ref().filter(|g| usable(g)).map(|g| (row, g))
                    })
            else {
                return Ok(None);
            };
            let iteration = trajectory.iterations[row];
            // `usize::MAX as f64` rounds up to 2^64, so the bound is exclusive.
            if !(iteration >= 0.0 && iteration.fract() == 0.0 && iteration < usize::MAX as f64) {
                return Err(invalid(
                    "the iteration of the selected retained gradient must be a whole number",
                ));
            }
            Ok(Some(SummaryGradient {
                policy,
                iteration: Some(iteration as usize),
                origin: retained.origin.clone(),
                gradient: retained.gradient.clone(),
                evaluations: 0,
            }))
        }
        GradientPolicy::Reference => {
            let objective = objective.expect("checked: the reference policy has an objective");
            let origin = region.clip(trajectory.points.row(0))?;
            let (gradient, evaluations) = counted_stencil_gradient(
                objective,
                origin.view(),
                Some(region),
                &options.relative_step,
                &options.typical_x,
                options.stencil,
                None,
            )?;
            Ok(Some(SummaryGradient {
                policy,
                iteration: None,
                origin,
                gradient,
                evaluations,
            }))
        }
    }
}

/// Return a typed invalid-input error.
fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}
