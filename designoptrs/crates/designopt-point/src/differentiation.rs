//! Approximate bounded derivatives and share stable projected-gradient numerical operations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

use crate::PointBounds;
use crate::evaluation::{CountedObjective, CountedScalar};
use crate::{Gradient, Objective};

/// Evaluate a finite symmetric Hessian of the complete objective scalar at one bounded design.
pub trait Hessian {
    /// Return a finite symmetric matrix with one row and column per input coordinate.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array2<f64>>;

    /// Return a Hessian with optional probes of the actual solver scalar under its objective budget.
    /// The default preserves existing point-only analytic callbacks.
    fn evaluate_with_objective(
        &mut self,
        _objective: &mut dyn Objective,
        point: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>> {
        self.evaluate(point)
    }
}

/// Adapt a mutable `(scalar, point) -> Hessian` callback to native Newton and trust methods.
/// Return a finite symmetric matrix with one row and column per coordinate.
/// Callback probes use the solver's objective budget; the callback owns their domain and stencil.
/// Direct point-only `evaluate` cannot supply that scalar and returns `InvalidInput`.
pub struct ObjectiveHessian<F> {
    callback: F,
}

impl<F> ObjectiveHessian<F> {
    /// Own a stateful callback receiving the actual solver scalar and finite design vector.
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> Hessian for ObjectiveHessian<F>
where
    F: FnMut(&mut dyn Objective, ArrayView1<'_, f64>) -> Result<Array2<f64>>,
{
    /// Reject missing scalar context instead of supplying a fabricated model.
    fn evaluate(&mut self, _point: ArrayView1<'_, f64>) -> Result<Array2<f64>> {
        Err(DesignOptError::InvalidInput(
            "ObjectiveHessian requires evaluate_with_objective or a solver Hessian context".into(),
        ))
    }

    /// Invoke the callback with the actual counted scalar and return its symmetric Hessian.
    fn evaluate_with_objective(
        &mut self,
        objective: &mut dyn Objective,
        point: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>> {
        (self.callback)(objective, point)
    }
}

impl<F> Hessian for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Array2<f64>>,
{
    /// Invoke the stateful analytic-Hessian closure at the supplied finite design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array2<f64>> {
        self(point)
    }
}

/// Relative step balancing truncation and rounding in a three-point first derivative.
///
/// The value is the cube root of the double-precision machine epsilon, `f64::EPSILON.cbrt()`.
/// The literal is the correctly rounded cube root, the value that DesignOptPy also uses. The compiler
/// cannot evaluate `cbrt` in a constant, so a test checks the literal against `cbrt`.
pub const DEFAULT_GRADIENT_STEP: f64 = 6.055454452393339e-6;
/// Relative step balancing truncation and rounding in a three-point second derivative.
pub const DEFAULT_HESSIAN_STEP: f64 = 1e-4;
/// Relative step balancing truncation and rounding in a two-point forward first derivative.
///
/// The value is the square root of the double-precision machine epsilon. It is exactly 2^-26.
/// Use it as the gradient step together with `FirstDerivativeStencil::Forward`.
pub const DEFAULT_FORWARD_GRADIENT_STEP: f64 = 1.4901161193847656e-8;

/// Select the difference formula of a numerical gradient or Jacobian.
///
/// `Central` evaluates two probes per free coordinate, x-h and x+h. Its truncation error is O(h^2).
/// Near a face it uses three one-sided probes, and then the known center value also enters the sum.
/// `Forward` evaluates one probe per free coordinate and reuses the known center value.
/// It uses x+h, or x-h when the upper face leaves less room than h. This form is a backward difference.
/// Its truncation error is O(h), so it needs the smaller step `DEFAULT_FORWARD_GRADIENT_STEP`.
/// Even with that step, a forward derivative keeps a relative error near 1e-8. On a badly scaled
/// problem, this error can prevent a stationarity test near 1e-6 from passing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FirstDerivativeStencil {
    /// Use central differences inside the interval and three-point one-sided differences near a face.
    #[default]
    Central,
    /// Use one-sided two-point differences with the known center. This halves the probe rows.
    Forward,
}

/// Select how a Newton-type solver forms a numerical Hessian when no Hessian callback is supplied.
///
/// A supplied Hessian callback always takes precedence over this choice.
/// `ObjectiveFourProbe` evaluates 2n axial and 2n(n-1) mixed objective rows for n free coordinates.
/// `ObjectiveTwoProbe` evaluates the same axial rows but only n(n-1) mixed rows. For a pair (i, j)
/// of central stencils, with f_pp = f(x+h_i e_i+h_j e_j), f_mm = f(x-h_i e_i-h_j e_j), and the
/// axial samples f_i+, f_i-, f_j+, f_j-, it uses
/// `H_ij = (f_pp + f_mm - f_i+ - f_i- - f_j+ - f_j- + 2 f(x)) / (2 h_i h_j)`.
/// Both objective formulas are second-order accurate. In the two-probe formula, the pure fourth
/// derivatives cancel against the axial samples. Its truncation error has the extra mixed term
/// h_i h_j f_iijj / 4. It also sums seven values instead of four, so rounding noise is larger.
/// Pairs with a one-sided stencil near a face keep the four-probe formula.
/// `GradientDifferences` differences the supplied gradient callback instead of the objective.
/// Column j is the central difference of the gradient along coordinate j, and the matrix is averaged
/// with its transpose. One Hessian then costs 2n gradient calls and no objective row of its own.
/// Its truncation and rounding errors differ from the objective formulas, so iterates can differ.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum HessianDifferences {
    /// Use four mixed objective probes per coordinate pair. This is the default.
    #[default]
    ObjectiveFourProbe,
    /// Use two mixed objective probes per pair of central stencils and reuse the axial samples.
    ObjectiveTwoProbe,
    /// Use central differences of the gradient callback. The solver requires a gradient callback.
    GradientDifferences,
}

/// Specify one numerical control for all coordinates, or a distinct control per coordinate.
#[derive(Clone, Debug, PartialEq)]
pub enum CoordinateControl {
    /// Repeat this positive finite scalar over all design coordinates.
    Scalar(f64),
    /// Use one positive finite value per design coordinate.
    PerCoordinate(Array1<f64>),
}
impl From<f64> for CoordinateControl {
    /// Store a scalar. Numerical boundaries validate it before model work.
    fn from(value: f64) -> Self {
        Self::Scalar(value)
    }
}
impl CoordinateControl {
    /// Expand a positive finite scalar/vector to exactly `size` coordinates.
    ///
    /// Return an owned vector, or InvalidInput for an empty dimension or invalid entries/width.
    pub fn expand(&self, size: usize, name: &str) -> Result<Array1<f64>> {
        let values = match self {
            Self::Scalar(value) => Array1::from_elem(size, *value),
            Self::PerCoordinate(values) if values.len() == size => values.clone(),
            Self::PerCoordinate(_) => {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must have one value per design variable"
                )));
            }
        };
        if size == 0
            || values
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} must contain positive finite values"
            )));
        }
        Ok(values)
    }
    /// Validate values before a design is known. Numerical boundaries also check vector width.
    pub fn validate(&self, name: &str) -> Result<()> {
        let size = match self {
            Self::Scalar(_) => 1,
            Self::PerCoordinate(values) => values.len(),
        };
        self.expand(size, name).map(|_| ())
    }
}

/// Validate a finite nonempty design and optional interval domain before numerical work.
pub(crate) fn validate_domain(
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
) -> Result<()> {
    if point.is_empty() || point.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "point must be a nonempty finite vector".into(),
        ));
    }
    if let Some(bounds) = bounds
        && (point.len() != bounds.dimension()
            || point
                .iter()
                .enumerate()
                .any(|(i, &x)| x < bounds.lower()[i] || x > bounds.upper()[i]))
    {
        return Err(DesignOptError::InvalidInput(
            "point must lie inside matching bounds".into(),
        ));
    }
    Ok(())
}

/// Keep represented probes, nominal dimensionless weights, and their physical coordinate step.
///
/// Forward stencils leave one outer slot at the center with zero weights. Their second-derivative
/// weights are zero, so only gradient and Jacobian sweeps use them.
#[derive(Clone, Copy, Debug)]
struct Stencil {
    probes: [f64; 3],
    first: [f64; 3],
    second: [f64; 3],
    step: f64,
}

impl Stencil {
    /// Report a central interior stencil: probes x-h and x+h, with zero weight at the center.
    fn is_central(&self) -> bool {
        self.step != 0.0 && self.first == [-0.5, 0.0, 0.5]
    }
}

/// Prepare every bounded stencil before any objective evaluation.
///
/// Coordinate i uses h = relative_step[i] * max(abs(x[i]), typical_x[i]).
/// Central stencils use central probes inside the interval and the side with more room near a face.
/// Forward stencils use x+h, or x-h when the upper face is closer than h and the lower face is not.
/// When both faces are closer than h, they use the side with more room and shorten h to that room.
/// Upper-side ties select forward probes. Fixed coordinates use zero weights.
/// Nominal weights require represented offsets within relative 1e-6 of nominal offsets.
fn prepare_stencils(
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    kind: FirstDerivativeStencil,
) -> Result<Vec<Stencil>> {
    validate_domain(point, bounds)?;
    let steps = relative_step.expand(point.len(), "relative_step")?;
    let typical = typical_x.expand(point.len(), "typical_x")?;
    (0..point.len()).map(|i| {
        let x = point[i];
        let lower = bounds.map_or(f64::NEG_INFINITY, |b| b.lower()[i]) - x;
        let upper = bounds.map_or(f64::INFINITY, |b| b.upper()[i]) - x;
        if lower == upper {
            return Ok(Stencil { probes: [x;3], first:[0.0;3], second:[0.0;3], step:0.0 });
        }
        let mut h = steps[i] * x.abs().max(typical[i]);
        let (nominal, first, second):([f64;3],[f64;3],[f64;3]) = match kind {
            FirstDerivativeStencil::Central => {
                let (nominal, first) = if lower <= -h && upper >= h {
                    ([-1.0,0.0,1.0],[-0.5,0.0,0.5])
                } else if upper >= -lower {
                    h = h.min(upper / 2.0);
                    ([0.0,1.0,2.0],[-1.5,2.0,-0.5])
                } else {
                    h = h.min(-lower / 2.0);
                    ([-2.0,-1.0,0.0],[0.5,-2.0,1.5])
                };
                (nominal, first, [1.0,-2.0,1.0])
            }
            FirstDerivativeStencil::Forward => {
                if upper >= h || (-lower < h && upper >= -lower) {
                    h = h.min(upper);
                    ([0.0,0.0,1.0],[0.0,-1.0,1.0],[0.0;3])
                } else {
                    h = h.min(-lower);
                    ([-1.0,0.0,0.0],[-1.0,1.0,0.0],[0.0;3])
                }
            }
        };
        let probes = nominal.map(|o| x + o*h);
        // Slots with different nominal offsets must give different represented probes.
        let collapsed = (0..3).any(|a| (a+1..3).any(|b| nominal[a] != nominal[b] && probes[a] == probes[b]));
        if !h.is_finite() || h <= 0.0 || probes.iter().any(|p| !p.is_finite()) || collapsed {
            let count = if kind == FirstDerivativeStencil::Central { "three" } else { "two" };
            return Err(DesignOptError::Numerical(format!(
                "relative_step={} cannot place {count} distinct finite probes for design variable {i}", steps[i])));
        }
        let spacing = if nominal.iter().any(|o| o.abs() == 2.0) {
            2.0_f64.next_up()-2.0
        } else { 1.0_f64.next_up()-1.0 };
        for j in 0..3 {
            let represented = (probes[j]-x)/h;
            let tolerance = (1e-6*nominal[j].abs()).max(32.0*spacing);
            if !represented.is_finite() || (represented-nominal[j]).abs() > tolerance {
                return Err(DesignOptError::Numerical(format!(
                    "relative_step={} distorts a nominal probe for design variable {i}; choose a larger representable step", steps[i])));
            }
        }
        Ok(Stencil { probes, first, second, step:h })
    }).collect()
}

/// Approximate a scalar gradient with bounded nominal three-point differences.
///
/// Inputs are a finite nonempty point, optional bounds, positive scalar/vector controls, and an optional known scalar.
/// Return one finite derivative per coordinate. Fixed coordinates return zero.
/// Preflight all probes before objective work. Sum differences, then divide by h.
/// An omitted center value is evaluated only when a one-sided stencil near a face weights it,
/// or when no coordinate has a probe. Central probes give the center zero weight, so the sum then
/// uses the probe values directly. A supplied center value is always subtracted from each probe.
/// The formula is exact for quadratics. Smoothness controls truncation error; callback noise limits useful small steps.
pub fn finite_difference_gradient(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    value_at_point: Option<f64>,
) -> Result<Array1<f64>> {
    let stencils = prepare_stencils(
        point,
        bounds,
        relative_step,
        typical_x,
        FirstDerivativeStencil::Central,
    )?;
    let mut calls = CountedObjective::new(objective, None);
    let point = point.to_owned();
    let value = if value_at_point.is_some() || center_is_weighted(&point, &stencils) {
        center_value(&mut calls, &point, value_at_point)?
    } else {
        0.0
    };
    gradient_sweep(&mut calls, &point, value, bounds, &stencils)?.ok_or_else(|| {
        DesignOptError::Numerical("unexpected unlimited derivative budget stop".into())
    })
}

/// Report whether a first-derivative sum needs the center value.
///
/// The weights of each stencil sum to zero. The center therefore enters the sum only through the
/// probes that are not at the center. A central stencil gives the center zero weight, so its
/// evaluated weights also sum to zero and the center cancels. A one-sided stencil weights the
/// center. A sweep without probes keeps one center call, which checks the callback at the design.
fn center_is_weighted(point: &Array1<f64>, stencils: &[Stencil]) -> bool {
    first_derivative_probes(point, stencils).is_empty()
        || stencils.iter().enumerate().any(|(i, stencil)| {
            stencil.step != 0.0
                && (0..3).any(|a| stencil.first[a] != 0.0 && stencil.probes[a] == point[i])
        })
}

/// Approximate a symmetric scalar Hessian, reusing known center and axial values.
///
/// Inputs follow finite_difference_gradient. Return a finite square matrix with zero fixed-coordinate rows/columns.
/// Sum weighted differences before dividing twice by h. Mixed entries divide by the smaller step first.
/// This avoids forming h squared, so narrow representable intervals remain usable.
pub fn finite_difference_hessian(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    value_at_point: Option<f64>,
) -> Result<Array2<f64>> {
    let stencils = prepare_stencils(
        point,
        bounds,
        relative_step,
        typical_x,
        FirstDerivativeStencil::Central,
    )?;
    let mut calls = CountedObjective::new(objective, None);
    let point = point.to_owned();
    let value = center_value(&mut calls, &point, value_at_point)?;
    second_order_sweep(
        &mut calls,
        &point,
        value,
        bounds,
        &stencils,
        HessianDifferences::ObjectiveFourProbe,
    )?
    .map(|(_, hessian)| hessian)
    .ok_or_else(|| DesignOptError::Numerical("unexpected unlimited derivative budget stop".into()))
}

/// Return a gradient and symmetric Hessian from one common second-order probe sweep.
///
/// Inputs follow finite_difference_gradient. The returned gradient uses the supplied second-order step.
/// No additional objective call is needed beyond the Hessian sweep. Both outputs must remain finite.
pub fn finite_difference_gradient_and_hessian(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    value_at_point: Option<f64>,
) -> Result<(Array1<f64>, Array2<f64>)> {
    let stencils = prepare_stencils(
        point,
        bounds,
        relative_step,
        typical_x,
        FirstDerivativeStencil::Central,
    )?;
    let mut calls = CountedObjective::new(objective, None);
    let point = point.to_owned();
    let value = center_value(&mut calls, &point, value_at_point)?;
    let (gradient, hessian) = second_order_sweep(
        &mut calls,
        &point,
        value,
        bounds,
        &stencils,
        HessianDifferences::ObjectiveFourProbe,
    )?
    .ok_or_else(|| {
        DesignOptError::Numerical("unexpected unlimited derivative budget stop".into())
    })?;
    if let Some(i) = gradient.iter().position(|g| !g.is_finite()) {
        return Err(DesignOptError::Numerical(format!(
            "finite-difference gradient entry {i} is not finite"
        )));
    }
    Ok((gradient, hessian))
}

/// Use a supplied finite center value, or evaluate it once through the counted objective.
fn center_value(
    calls: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    known: Option<f64>,
) -> Result<f64> {
    match known {
        Some(value) if value.is_finite() => Ok(value),
        Some(_) => Err(DesignOptError::InvalidInput(
            "value_at_point must be finite".into(),
        )),
        None => calls.evaluate(point.view())?.ok_or_else(|| {
            DesignOptError::Numerical("unexpected unlimited center budget stop".into())
        }),
    }
}

/// Zero components whose negative-gradient motion is blocked at an exact bound.
///
/// Return the projected vector and a Boolean blocked-coordinate mask.
/// This first-order stationarity test is independent of the width of the box.
pub(crate) fn projected_gradient(
    point: &Array1<f64>,
    gradient: &Array1<f64>,
    bounds: &PointBounds,
) -> (Array1<f64>, Vec<bool>) {
    let blocked = (0..point.len())
        .map(|i| {
            (point[i] <= bounds.lower()[i] && gradient[i] > 0.0)
                || (point[i] >= bounds.upper()[i] && gradient[i] < 0.0)
        })
        .collect::<Vec<_>>();
    let projected =
        Array1::from_iter((0..point.len()).map(|i| if blocked[i] { 0.0 } else { gradient[i] }));
    (projected, blocked)
}

/// Return the infinity norm of the feasible first-order gradient.
///
/// Inputs are matching finite point/gradient vectors and inclusive bounds. Return a nonnegative norm.
/// Only an exactly active bound blocks a component. A narrow interior interval does not imply stationarity.
pub fn projected_gradient_norm(
    point: ArrayView1<'_, f64>,
    gradient: ArrayView1<'_, f64>,
    bounds: &PointBounds,
) -> Result<f64> {
    validate_domain(point, Some(bounds))?;
    if gradient.len() != point.len() || gradient.iter().any(|g| !g.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "gradient must match the finite point dimension".into(),
        ));
    }
    let (projected, _) = projected_gradient(&point.to_owned(), &gradient.to_owned(), bounds);
    Ok(projected
        .iter()
        .fold(0.0_f64, |norm, value| norm.max(value.abs())))
}

/// Name why an inverse BFGS update kept the input matrix.
///
/// The update checks the reasons in the order of the variants. DesignOptPy uses the same names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BfgsSkipReason {
    /// Every entry of the step, or every entry of the gradient change, is zero.
    NoChange,
    /// The secant curvature `s^T y` is not above `curvature_tolerance * |s| |y|`, or not above
    /// `f64::MIN_POSITIVE`, or the norm product `|s| |y|` is not finite.
    Curvature,
    /// The curvature `s^T y`, an intermediate product of the update, or the updated matrix is not finite.
    Nonfinite,
}

impl BfgsSkipReason {
    /// Return the hyphenated record name: `no-change`, `curvature`, or `nonfinite`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoChange => "no-change",
            Self::Curvature => "curvature",
            Self::Nonfinite => "nonfinite",
        }
    }

    /// Return the reason with this exact record name, or `None`. No case folding and no aliases.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "no-change" => Some(Self::NoChange),
            "curvature" => Some(Self::Curvature),
            "nonfinite" => Some(Self::Nonfinite),
            _ => None,
        }
    }
}

/// Explain one inverse BFGS update: its decision, its curvature test, and optionally its terms.
///
/// The update is `first_term + second_term - third_term`, then symmetrized, with `u = s / (s^T y)`,
/// `p = H y`, and `c = 1 + (y^T p) / (s^T y)`. The terms are diagnostics: the returned matrix uses an
/// equal form in exact arithmetic, so a sum of the terms can differ from it by rounding.
#[derive(Clone, Debug)]
pub struct BfgsInverseUpdateRecord {
    /// True when the returned matrix is the updated one.
    pub applied: bool,
    /// Reason of a skipped update. `None` when `applied` is true.
    pub skip_reason: Option<BfgsSkipReason>,
    /// Secant curvature `s^T y`, also when it is not finite.
    pub curvature: f64,
    /// Curvature threshold `curvature_tolerance * (|s| |y|)`, also when it is not finite.
    pub curvature_threshold: f64,
    /// Copy of the input matrix `H`. `None` when terms were not requested or the update arithmetic did not run.
    pub first_term: Option<Array2<f64>>,
    /// `c * u s^T`, entry `c * u_i * s_j`. Present under the same rule as `first_term`.
    pub second_term: Option<Array2<f64>>,
    /// `u p^T + p u^T`, entry `u_i p_j + p_i u_j`. Present under the same rule as `first_term`.
    pub third_term: Option<Array2<f64>>,
}

/// Update a finite symmetric inverse Hessian when a secant pair has usable positive curvature.
///
/// Supply a square matrix and equally sized finite displacement `step` and gradient change.
/// Return an owned matrix and whether the update passed the relative curvature and arithmetic guards.
/// Invalid dimensions or controls return `InvalidInput`. A rejected update returns an unchanged copy.
/// BFGS means Broyden-Fletcher-Goldfarb-Shanno. Its inverse secant condition is `H_new*y = step`.
/// Positive secant curvature preserves positive definiteness in exact arithmetic.
/// [`bfgs_inverse_update_with_record`] returns the same matrix and flag with the skip reason.
pub fn bfgs_inverse_update(
    inverse: &Array2<f64>,
    step: ArrayView1<'_, f64>,
    change: ArrayView1<'_, f64>,
    curvature_tolerance: f64,
) -> Result<(Array2<f64>, bool)> {
    bfgs_inverse_update_with_record(inverse, step, change, curvature_tolerance, false)
        .map(|(matrix, record)| (matrix, record.applied))
}

/// Update a finite symmetric inverse Hessian and explain the decision in a record.
///
/// Inputs: a finite symmetric square matrix `inverse` (`H`), a finite `step` (`s`) and gradient change
/// (`y`) of the same length, a finite nonnegative `curvature_tolerance` (`t`; the solvers use `1e-12`),
/// and `include_terms`. Output: the next matrix and a [`BfgsInverseUpdateRecord`]. The matrix and the
/// `applied` flag equal those of [`bfgs_inverse_update`] bit for bit. A skipped update returns a copy
/// of `H`.
///
/// Checks, in this order:
/// 1. `NoChange`: every entry of `s` or of `y` is zero.
/// 2. `Nonfinite`: the curvature `s^T y` is not finite.
/// 3. `Curvature`: `s^T y <= t * (|s| |y|)`, `s^T y <= f64::MIN_POSITIVE`, or `|s| |y|` is not finite.
/// 4. `Nonfinite`: `y^T H y`, `s / (s^T y)`, or an entry of the updated matrix is not finite.
///
/// `curvature` and `curvature_threshold` hold their computed values in every record. With
/// `include_terms`, the record holds the three terms whenever the update arithmetic ran: for an
/// applied update and for a `Nonfinite` skip of check 4. The terms of a `Nonfinite` skip can hold
/// nonfinite entries. Checks 1 to 3 run no update arithmetic, so their terms are `None`, which means
/// unavailable, not zero.
///
/// Errors: `InvalidInput` for an empty or mismatched dimension, a nonfinite input entry, an invalid
/// tolerance, or a matrix that is not symmetric within `1e-12 + 1e-8 * max(|H_ij|, |H_ji|)`.
///
/// Tradeoff: `include_terms = true` stores three `n x n` matrices and costs `O(n^2)` extra work.
///
/// Limits: `f64::MIN_POSITIVE` is a native guard. A positive subnormal curvature is `Curvature` here;
/// DesignOptPy can report it as `nonfinite` after its update arithmetic overflows. An overflowing
/// curvature is `Nonfinite` in both implementations, before the curvature test: the overflow is an
/// arithmetic failure, not a curvature verdict. DesignOptPy has the same function name and record fields.
pub fn bfgs_inverse_update_with_record(
    inverse: &Array2<f64>,
    step: ArrayView1<'_, f64>,
    change: ArrayView1<'_, f64>,
    curvature_tolerance: f64,
    include_terms: bool,
) -> Result<(Array2<f64>, BfgsInverseUpdateRecord)> {
    let n = step.len();
    if n == 0
        || change.len() != n
        || inverse.dim() != (n, n)
        || inverse
            .iter()
            .chain(step.iter())
            .chain(change.iter())
            .any(|x| !x.is_finite())
        || !curvature_tolerance.is_finite()
        || curvature_tolerance < 0.0
    {
        return Err(DesignOptError::InvalidInput(
            "BFGS update requires matching finite dimensions and a finite nonnegative curvature_tolerance"
                .into(),
        ));
    }
    let curvature = step.dot(&change);
    for i in 0..n {
        for j in i + 1..n {
            if (inverse[(i, j)] - inverse[(j, i)]).abs()
                > 1e-12 + 1e-8 * inverse[(i, j)].abs().max(inverse[(j, i)].abs())
            {
                return Err(DesignOptError::InvalidInput(
                    "BFGS inverse matrix must be symmetric".into(),
                ));
            }
        }
    }
    let scale = stable_norm(&step.to_owned()) * stable_norm(&change.to_owned());
    let mut record = BfgsInverseUpdateRecord {
        applied: false,
        skip_reason: None,
        curvature,
        curvature_threshold: curvature_tolerance * scale,
        first_term: None,
        second_term: None,
        third_term: None,
    };
    let skip = |mut record: BfgsInverseUpdateRecord, reason: BfgsSkipReason| {
        record.skip_reason = Some(reason);
        Ok((inverse.clone(), record))
    };
    if step.iter().all(|&v| v == 0.0) || change.iter().all(|&v| v == 0.0) {
        return skip(record, BfgsSkipReason::NoChange);
    }
    if !curvature.is_finite() {
        return skip(record, BfgsSkipReason::Nonfinite);
    }
    if !scale.is_finite()
        || curvature <= record.curvature_threshold
        || curvature <= f64::MIN_POSITIVE
    {
        return skip(record, BfgsSkipReason::Curvature);
    }
    let product = inverse.dot(&change);
    let yhy = change.dot(&product);
    let u = step.to_owned() / curvature;
    if include_terms {
        let coefficient = 1.0 + yhy / curvature;
        record.first_term = Some(inverse.clone());
        record.second_term = Some(Array2::from_shape_fn((n, n), |(i, j)| {
            coefficient * u[i] * step[j]
        }));
        record.third_term = Some(Array2::from_shape_fn((n, n), |(i, j)| {
            u[i] * product[j] + product[i] * u[j]
        }));
    }
    if !yhy.is_finite() || u.iter().any(|x| !x.is_finite()) {
        return skip(record, BfgsSkipReason::Nonfinite);
    }
    let mut updated = inverse.clone();
    for i in 0..n {
        for j in 0..n {
            updated[(i, j)] = inverse[(i, j)] - u[i] * product[j] - product[i] * u[j]
                + (curvature + yhy) * u[i] * u[j];
        }
    }
    if updated.iter().any(|x| !x.is_finite()) {
        return skip(record, BfgsSkipReason::Nonfinite);
    }
    for i in 0..n {
        for j in i + 1..n {
            let symmetric = 0.5 * updated[(i, j)] + 0.5 * updated[(j, i)];
            updated[(i, j)] = symmetric;
            updated[(j, i)] = symmetric;
        }
    }
    record.applied = true;
    Ok((updated, record))
}

/// Explain a Powell-damped direct Broyden-Fletcher-Goldfarb-Shanno (BFGS) update.
#[derive(Clone, Copy, Debug)]
pub struct BfgsUpdateRecord {
    /// True when the step is zero or the model curvature is not positive.
    pub skipped: bool,
    /// Mixing factor theta for y and B*s. One means no damping.
    pub damping: f64,
    /// Secant curvature s^T*y.
    pub curvature: f64,
    /// Model curvature s^T*B*s.
    pub model_curvature: f64,
}

/// Update a symmetric Hessian using Powell damping when secant curvature is weak or negative.
///
/// Supply a finite square matrix and matching finite step/gradient-change vectors.
/// Return an owned matrix and diagnostic record. Zero steps or nonpositive model curvature are skipped.
/// If s^T*y < 0.2*s^T*B*s, mix y with B*s so the new curvature is 0.2*s^T*B*s.
/// Positive model curvature preserves positive definiteness in exact arithmetic.
/// Nonfinite update arithmetic returns Numerical instead of claiming an ordinary skipped update.
pub fn damped_bfgs_hessian_update(
    hessian: &Array2<f64>,
    step: ArrayView1<'_, f64>,
    change: ArrayView1<'_, f64>,
) -> Result<(Array2<f64>, BfgsUpdateRecord)> {
    let n = step.len();
    if n == 0
        || change.len() != n
        || hessian.dim() != (n, n)
        || hessian
            .iter()
            .chain(step.iter())
            .chain(change.iter())
            .any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "damped BFGS needs matching finite nonempty dimensions".into(),
        ));
    }
    let symmetry_scale = hessian
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    for i in 0..n {
        for j in i + 1..n {
            if (hessian[(i, j)] - hessian[(j, i)]).abs() > 1e-8 * symmetry_scale {
                return Err(DesignOptError::InvalidInput(
                    "damped BFGS Hessian must be symmetric".into(),
                ));
            }
        }
    }
    let product = hessian.dot(&step);
    let model_curvature = step.dot(&product);
    let curvature = step.dot(&change);
    let mut record = BfgsUpdateRecord {
        skipped: true,
        damping: 1.0,
        curvature,
        model_curvature,
    };
    if step.iter().all(|s| *s == 0.0)
        || model_curvature.partial_cmp(&0.0) != Some(Ordering::Greater)
    {
        return Ok((hessian.clone(), record));
    }
    if curvature < 0.2 * model_curvature {
        record.damping = 0.8 * model_curvature / (model_curvature - curvature);
    }
    let damped = &change * record.damping + &product * (1.0 - record.damping);
    let damped_curvature = step.dot(&damped);
    // Normalize rank-one vectors before outer products to avoid avoidable raw-square overflow.
    let removal = product.mapv(|v| v / model_curvature.sqrt());
    let addition = damped.mapv(|v| v / damped_curvature.sqrt());
    let mut updated = hessian.clone();
    for i in 0..n {
        for j in 0..n {
            updated[(i, j)] = hessian[(i, j)] - removal[i] * removal[j] + addition[i] * addition[j];
        }
    }
    for i in 0..n {
        for j in i..n {
            let symmetric = 0.5 * updated[(i, j)] + 0.5 * updated[(j, i)];
            updated[(i, j)] = symmetric;
            updated[(j, i)] = symmetric;
        }
    }
    if updated.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "damped BFGS update produced a nonfinite Hessian".into(),
        ));
    }
    record.skipped = false;
    Ok((updated, record))
}

/// Classify a displacement using ten floating-point spacings of each reference coordinate.
///
/// Supply a finite step and finite reference rows with one column per step coordinate.
/// Return (negligible, Euclidean step norm, per-coordinate tolerances).
/// Empty reference rows use the spacing at zero. Every coordinate must satisfy its own tolerance.
/// A large coordinate therefore cannot hide meaningful motion in a small coordinate.
pub fn is_negligible_step(
    step: ArrayView1<'_, f64>,
    reference: ArrayView2<'_, f64>,
) -> Result<(bool, f64, Array1<f64>)> {
    if reference.ncols() != step.len()
        || step.iter().chain(reference.iter()).any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "reference rows must match the finite step width".into(),
        ));
    }
    let tolerance = Array1::from_iter((0..step.len()).map(|i| {
        let scale = reference
            .column(i)
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        10.0 * (scale.next_up() - scale)
    }));
    let negligible = step.iter().zip(&tolerance).all(|(s, t)| s.abs() <= *t);
    Ok((negligible, stable_norm(&step.to_owned()), tolerance))
}

/// Validate a finite symmetric analytic Hessian and average its two triangle values.
///
/// Symmetry uses the global relative tolerance 1e-8*max(abs(H)), with no absolute floor.
fn validated_hessian(mut matrix: Array2<f64>, n: usize) -> Result<Array2<f64>> {
    if matrix.dim() != (n, n) || matrix.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "Hessian must be a finite square variable matrix".into(),
        ));
    }
    let scale = matrix.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for i in 0..n {
        for j in i + 1..n {
            if matches!(
                (matrix[(i, j)] - matrix[(j, i)])
                    .abs()
                    .partial_cmp(&(1e-8 * scale)),
                None | Some(Ordering::Greater)
            ) {
                return Err(DesignOptError::Evaluation(
                    "Hessian must be symmetric".into(),
                ));
            }
            let value = 0.5 * matrix[(i, j)] + 0.5 * matrix[(j, i)];
            matrix[(i, j)] = value;
            matrix[(j, i)] = value;
        }
    }
    Ok(matrix)
}

/// Calculate a complete analytic or numerical Hessian with the default four-probe objective formula.
///
/// Inputs and output follow `calculate_solver_hessian`. None indicates a denied objective row.
/// The constrained methods use this entry point. Their Lagrangian scalar has no gradient callback.
pub(crate) fn calculate_hessian(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &PointBounds,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    analytic: &mut Option<&mut dyn Hessian>,
) -> Result<Option<Array2<f64>>> {
    let controls = HessianControls {
        relative_step,
        typical_x,
        differences: HessianDifferences::ObjectiveFourProbe,
    };
    calculate_solver_hessian(
        objective, point, value, None, bounds, &controls, analytic, &mut None,
    )
}

/// Name the numerical Hessian controls of a Newton-type solver.
pub(crate) struct HessianControls<'a> {
    /// Positive relative step of the Hessian stencils.
    pub(crate) relative_step: &'a CoordinateControl,
    /// Positive coordinate scale used near zero.
    pub(crate) typical_x: &'a CoordinateControl,
    /// Difference formula used when no Hessian callback is supplied.
    pub(crate) differences: HessianDifferences,
}

/// Calculate a complete analytic or numerical Hessian. None indicates a denied objective row.
///
/// Inputs are the counted objective, a finite bounded point, its finite scalar value, the gradient
/// at that point when known, the bounds, the numerical controls, and the optional callbacks.
/// A Hessian callback takes precedence. Without it, `GradientDifferences` differences the gradient
/// callback around the supplied gradient. Otherwise an objective sweep with the selected mixed
/// formula runs. Return a finite symmetric matrix, and count one completed Hessian.
/// `GradientDifferences` without a gradient callback or a known gradient returns `InvalidInput`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn calculate_solver_hessian(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    gradient: Option<&Array1<f64>>,
    bounds: &PointBounds,
    controls: &HessianControls<'_>,
    analytic: &mut Option<&mut dyn Hessian>,
    gradient_callback: &mut Option<&mut dyn Gradient>,
) -> Result<Option<Array2<f64>>> {
    let result = if let Some(callback) = analytic.as_mut() {
        *objective.counts.analytic_hessian.get_or_insert(0) += 1;
        let mut scalar = CountedScalar::new(objective, point.len());
        let computed = callback.evaluate_with_objective(&mut scalar, point.view());
        if scalar.exhausted() {
            return Ok(None);
        }
        Some(validated_hessian(computed?, point.len())?)
    } else {
        let stencils = prepare_stencils(
            point.view(),
            Some(bounds),
            controls.relative_step,
            controls.typical_x,
            FirstDerivativeStencil::Central,
        )?;
        if controls.differences == HessianDifferences::GradientDifferences {
            let (Some(callback), Some(center)) = (gradient_callback.as_mut(), gradient) else {
                return Err(DesignOptError::InvalidInput(
                    "GradientDifferences Hessians require a gradient callback".into(),
                ));
            };
            gradient_difference_hessian(objective, point, center, bounds, &stencils, *callback)?
        } else {
            second_order_sweep(
                objective,
                point,
                value,
                Some(bounds),
                &stencils,
                controls.differences,
            )?
            .map(|(_, h)| h)
        }
    };
    if result.is_some() {
        objective.counts.hessian += 1;
    }
    Ok(result)
}

/// Calculate a complete finite gradient. None indicates a denied objective probe.
///
/// An analytic callback takes precedence. Otherwise the selected stencil differences the objective
/// around the known center value. Count one completed gradient.
#[allow(clippy::too_many_arguments)]
pub(crate) fn calculate_gradient(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &PointBounds,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    stencil: FirstDerivativeStencil,
    analytic: &mut Option<&mut dyn Gradient>,
) -> Result<Option<Array1<f64>>> {
    let result = if let Some(callback) = analytic.as_mut() {
        evaluate_gradient_callback(objective, point.view(), *callback)?
    } else {
        let stencils = prepare_stencils(
            point.view(),
            Some(bounds),
            relative_step,
            typical_x,
            stencil,
        )?;
        gradient_sweep(objective, point, value, Some(bounds), &stencils)?
    };
    if result.is_some() {
        objective.counts.gradient += 1;
    }
    Ok(result)
}

/// Invoke a gradient callback once through the counted scalar and validate its result.
///
/// Count one analytic gradient attempt before the call. Return None when a scalar probe of the
/// callback crossed the budget. Return `Evaluation` for a wrong length or a nonfinite entry.
fn evaluate_gradient_callback(
    objective: &mut CountedObjective<'_>,
    point: ArrayView1<'_, f64>,
    callback: &mut dyn Gradient,
) -> Result<Option<Array1<f64>>> {
    *objective.counts.analytic_gradient.get_or_insert(0) += 1;
    let mut scalar = CountedScalar::new(objective, point.len());
    let computed = callback.evaluate_with_objective(&mut scalar, point);
    if scalar.exhausted() {
        return Ok(None);
    }
    let gradient = computed?;
    if gradient.len() != point.len() || gradient.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "gradient must return one finite value per variable".into(),
        ));
    }
    Ok(Some(gradient))
}

/// Form a symmetric Hessian from central differences of a gradient callback.
///
/// Column j sums w_a * (g(x + o_a h_j e_j) - g(x)) over the stencil of coordinate j and divides
/// by h_j. This is the Jacobian of the gradient, formed like `finite_difference_jacobian`.
/// Rows and columns of fixed coordinates stay zero. Averaging with the transpose removes the
/// asymmetry that the differences leave. Each probe is one analytic gradient attempt. The probes
/// add no completed gradient to the counts. Return None when a callback probe crossed the budget.
fn gradient_difference_hessian(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    center: &Array1<f64>,
    bounds: &PointBounds,
    stencils: &[Stencil],
    callback: &mut dyn Gradient,
) -> Result<Option<Array2<f64>>> {
    let n = point.len();
    let probes = first_derivative_probes(point, stencils);
    let designs = probe_matrix(point, Some(bounds), stencils, &probes);
    let mut matrix = Array2::<f64>::zeros((n, n));
    for (row, probe) in probes.iter().enumerate() {
        let Some(probe_gradient) =
            evaluate_gradient_callback(objective, designs.row(row), callback)?
        else {
            return Ok(None);
        };
        let weight = stencils[probe.coordinate].first[probe.sample];
        for i in 0..n {
            if stencils[i].step != 0.0 {
                matrix[(i, probe.coordinate)] += weight * (probe_gradient[i] - center[i]);
            }
        }
    }
    for (j, stencil) in stencils.iter().enumerate() {
        if stencil.step != 0.0 {
            matrix
                .column_mut(j)
                .mapv_inplace(|value| value / stencil.step);
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            let value = 0.5 * matrix[(i, j)] + 0.5 * matrix[(j, i)];
            matrix[(i, j)] = value;
            matrix[(j, i)] = value;
        }
    }
    if let Some(index) = matrix.iter().position(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(format!(
            "gradient-difference Hessian entry ({},{}) is not finite",
            index / n,
            index % n
        )));
    }
    Ok(Some(matrix))
}

/// Keep the axial samples of a second-order sweep for a later mixed stage at the same design.
///
/// The axial stage gives the gradient and the Hessian diagonal. A solver can test stationarity
/// with that gradient before it pays for the mixed probes of the off-diagonal entries.
pub(crate) struct AxialStage {
    stencils: Vec<Stencil>,
    center: f64,
    samples: Vec<[f64; 3]>,
    diagonal: Array2<f64>,
    /// Central or one-sided gradient from the axial samples.
    pub(crate) gradient: Array1<f64>,
}

/// Evaluate the axial probes of a second-order sweep as one batch and count one gradient.
///
/// Inputs are a finite bounded point, its finite scalar value, and the Hessian stencil controls.
/// Return the gradient with the stored samples, or None when the batch was denied.
/// The gradient and diagonal use the same arithmetic as `finite_difference_gradient_and_hessian`.
/// A nonfinite gradient entry returns `Numerical`.
pub(crate) fn calculate_axial_stage(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &PointBounds,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
) -> Result<Option<AxialStage>> {
    let stencils = prepare_stencils(
        point.view(),
        Some(bounds),
        relative_step,
        typical_x,
        FirstDerivativeStencil::Central,
    )?;
    let (probes, indices) = axial_probes(point, &stencils);
    let Some(values) = evaluate_probes(objective, point, Some(bounds), &stencils, &probes)? else {
        return Ok(None);
    };
    let samples = axial_samples(value, &indices, values.view());
    let (gradient, diagonal) = axial_derivatives(&stencils, value, &samples);
    if let Some(i) = gradient.iter().position(|g| !g.is_finite()) {
        return Err(DesignOptError::Numerical(format!(
            "finite-difference gradient entry {i} is not finite"
        )));
    }
    objective.counts.gradient += 1;
    Ok(Some(AxialStage {
        stencils,
        center: value,
        samples,
        diagonal,
        gradient,
    }))
}

/// Evaluate the mixed probes of an axial stage as one batch and count one Hessian.
///
/// Inputs are the counted objective, the design of the stage, its bounds, the stage, and the
/// mixed formula. Return the complete finite symmetric Hessian, or None when the batch was denied.
/// The matrix equals the one that a single complete sweep with the same formula returns.
/// `GradientDifferences` is not an objective formula and returns `InvalidInput`.
pub(crate) fn complete_axial_hessian(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    bounds: &PointBounds,
    stage: AxialStage,
    differences: HessianDifferences,
) -> Result<Option<Array2<f64>>> {
    if differences == HessianDifferences::GradientDifferences {
        return Err(DesignOptError::InvalidInput(
            "an axial stage completes only an objective Hessian formula".into(),
        ));
    }
    let probes = mixed_probes(point, &stage.stencils, differences);
    let Some(values) = evaluate_probes(objective, point, Some(bounds), &stage.stencils, &probes)?
    else {
        return Ok(None);
    };
    let mut hessian = stage.diagonal;
    mixed_entries(
        &mut hessian,
        point,
        &stage.stencils,
        stage.center,
        &stage.samples,
        values.view(),
        differences,
    );
    finite_hessian(&hessian)?;
    objective.counts.hessian += 1;
    Ok(Some(hessian))
}

/// Identify an axial probe or a mixed probe without copying its complete design.
struct NumericalProbe {
    coordinate: usize,
    sample: usize,
    cross: Option<(usize, usize)>,
}

/// Materialize every planned finite-difference row in the existing probe order.
/// Return one design per row. Bounds remove only last-bit endpoint excursions.
fn probe_matrix(
    point: &Array1<f64>,
    bounds: Option<&PointBounds>,
    stencils: &[Stencil],
    probes: &[NumericalProbe],
) -> Array2<f64> {
    Array2::from_shape_fn((probes.len(), point.len()), |(row, column)| {
        let probe = &probes[row];
        let value = if column == probe.coordinate {
            stencils[column].probes[probe.sample]
        } else if let Some((coordinate, sample)) = probe.cross {
            if column == coordinate {
                stencils[column].probes[sample]
            } else {
                point[column]
            }
        } else {
            point[column]
        };
        bounds.map_or(value, |domain| {
            value.clamp(domain.lower()[column], domain.upper()[column])
        })
    })
}

/// List the first-derivative probes: each nonzero-weight sample that is not the center design.
fn first_derivative_probes(point: &Array1<f64>, stencils: &[Stencil]) -> Vec<NumericalProbe> {
    let mut probes = Vec::new();
    for (i, stencil) in stencils.iter().enumerate() {
        for a in 0..3 {
            if stencil.step != 0.0 && stencil.first[a] != 0.0 && stencil.probes[a] != point[i] {
                probes.push(NumericalProbe {
                    coordinate: i,
                    sample: a,
                    cross: None,
                });
            }
        }
    }
    probes
}

/// Admit all planned probe rows as one objective batch. An empty plan invokes nothing.
/// Return one value per probe row, or None when the batch was denied.
fn evaluate_probes(
    calls: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    bounds: Option<&PointBounds>,
    stencils: &[Stencil],
    probes: &[NumericalProbe],
) -> Result<Option<Array1<f64>>> {
    if probes.is_empty() {
        return Ok(Some(Array1::zeros(0)));
    }
    calls.evaluate_batch(probe_matrix(point, bounds, stencils, probes).view())
}

/// Sum nominal first-derivative differences, then divide by the coordinate step.
/// Admit the complete explicit probe batch before its first callback.
fn gradient_sweep(
    calls: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    center: f64,
    bounds: Option<&PointBounds>,
    stencils: &[Stencil],
) -> Result<Option<Array1<f64>>> {
    let probes = first_derivative_probes(point, stencils);
    let Some(values) = evaluate_probes(calls, point, bounds, stencils, &probes)? else {
        return Ok(None);
    };
    let mut gradient = Array1::<f64>::zeros(point.len());
    for (probe, value) in probes.iter().zip(values.iter()) {
        gradient[probe.coordinate] +=
            stencils[probe.coordinate].first[probe.sample] * (value - center);
    }
    for (i, stencil) in stencils.iter().enumerate() {
        if stencil.step != 0.0 {
            gradient[i] /= stencil.step;
        }
        if !gradient[i].is_finite() {
            return Err(DesignOptError::Numerical(format!(
                "finite-difference derivative of output 0 with respect to design variable {i} is not finite"
            )));
        }
    }
    Ok(Some(gradient))
}

/// Reuse axial samples in tensor-product derivatives while admitting all explicit probes as one batch.
/// Keep the original weighted-sum order and divide after each sum, without forming h squared.
///
/// The sweep has two stages that share one batch here. The axial stage samples each coordinate
/// alone and gives the gradient and the Hessian diagonal. The mixed stage samples coordinate
/// pairs with the selected formula and gives the off-diagonal entries from those samples and the
/// axial samples. `calculate_axial_stage` and `complete_axial_hessian` run the two stages as two
/// batches with the same arithmetic.
fn second_order_sweep(
    calls: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    center: f64,
    bounds: Option<&PointBounds>,
    stencils: &[Stencil],
    differences: HessianDifferences,
) -> Result<Option<(Array1<f64>, Array2<f64>)>> {
    let (mut probes, indices) = axial_probes(point, stencils);
    let axial_count = probes.len();
    probes.extend(mixed_probes(point, stencils, differences));
    let Some(values) = evaluate_probes(calls, point, bounds, stencils, &probes)? else {
        return Ok(None);
    };
    let (axial_values, mixed_values) = values.view().split_at(ndarray::Axis(0), axial_count);
    let samples = axial_samples(center, &indices, axial_values);
    let (gradient, mut hessian) = axial_derivatives(stencils, center, &samples);
    mixed_entries(
        &mut hessian,
        point,
        stencils,
        center,
        &samples,
        mixed_values,
        differences,
    );
    finite_hessian(&hessian)?;
    Ok(Some((gradient, hessian)))
}

/// Plan the axial probes: every stencil sample of a free coordinate that is not the center.
/// Return the probes and, per coordinate and sample, the probe row of that sample.
fn axial_probes(
    point: &Array1<f64>,
    stencils: &[Stencil],
) -> (Vec<NumericalProbe>, Vec<[Option<usize>; 3]>) {
    let mut probes = Vec::new();
    let mut indices = vec![[None; 3]; point.len()];
    for i in 0..point.len() {
        if stencils[i].step == 0.0 {
            continue;
        }
        for (a, index) in indices[i].iter_mut().enumerate() {
            if stencils[i].probes[a] != point[i] {
                *index = Some(probes.len());
                probes.push(NumericalProbe {
                    coordinate: i,
                    sample: a,
                    cross: None,
                });
            }
        }
    }
    (probes, indices)
}

/// Report whether a coordinate pair uses the two-probe mixed formula.
fn uses_two_probes(differences: HessianDifferences, a: &Stencil, b: &Stencil) -> bool {
    differences == HessianDifferences::ObjectiveTwoProbe && a.is_central() && b.is_central()
}

/// Plan the mixed probes that each coordinate pair needs beyond its axial samples.
///
/// The order matches the reading order of `mixed_entries`. The four-probe formula places every
/// nonzero tensor-product sample off both axes. The two-probe formula places x+h_i e_i+h_j e_j
/// and x-h_i e_i-h_j e_j for a pair of central stencils.
fn mixed_probes(
    point: &Array1<f64>,
    stencils: &[Stencil],
    differences: HessianDifferences,
) -> Vec<NumericalProbe> {
    let mut probes = Vec::new();
    for i in 0..point.len() {
        if stencils[i].step == 0.0 {
            continue;
        }
        for j in i + 1..point.len() {
            if stencils[j].step == 0.0 {
                continue;
            }
            if uses_two_probes(differences, &stencils[i], &stencils[j]) {
                for sample in [2, 0] {
                    probes.push(NumericalProbe {
                        coordinate: i,
                        sample,
                        cross: Some((j, sample)),
                    });
                }
                continue;
            }
            for a in 0..3 {
                for b in 0..3 {
                    if stencils[i].first[a] * stencils[j].first[b] != 0.0
                        && stencils[i].probes[a] != point[i]
                        && stencils[j].probes[b] != point[j]
                    {
                        probes.push(NumericalProbe {
                            coordinate: i,
                            sample: a,
                            cross: Some((j, b)),
                        });
                    }
                }
            }
        }
    }
    probes
}

/// Collect the three axial sample values per coordinate. Center samples hold the center value.
fn axial_samples(
    center: f64,
    indices: &[[Option<usize>; 3]],
    values: ArrayView1<'_, f64>,
) -> Vec<[f64; 3]> {
    indices
        .iter()
        .map(|row| row.map(|index| index.map_or(center, |index| values[index])))
        .collect()
}

/// Form the gradient and the Hessian diagonal from the axial samples. Other entries stay zero.
fn axial_derivatives(
    stencils: &[Stencil],
    center: f64,
    samples: &[[f64; 3]],
) -> (Array1<f64>, Array2<f64>) {
    let n = stencils.len();
    let mut gradient = Array1::<f64>::zeros(n);
    let mut hessian = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        let stencil = stencils[i];
        if stencil.step == 0.0 {
            continue;
        }
        let mut first = 0.0;
        let mut second = 0.0;
        for (a, sample) in samples[i].iter().enumerate() {
            first += stencil.first[a] * (sample - center);
            second += stencil.second[a] * (sample - center);
        }
        gradient[i] = first / stencil.step;
        hessian[(i, i)] = (second / stencil.step) / stencil.step;
    }
    (gradient, hessian)
}

/// Fill the off-diagonal Hessian entries from the axial samples and the planned mixed values.
///
/// The four-probe formula sums the tensor product of the two first-derivative stencils. A sample on
/// an axis reads its axial value. The two-probe formula sums
/// (f_pp - c) + (f_mm - c) - (f_i+ - c) - (f_i- - c) - (f_j+ - c) - (f_j- - c), which is 2 h_i h_j H_ij.
/// Both divide by the smaller step first, then by the larger step, so h_i h_j is never formed.
fn mixed_entries(
    hessian: &mut Array2<f64>,
    point: &Array1<f64>,
    stencils: &[Stencil],
    center: f64,
    samples: &[[f64; 3]],
    values: ArrayView1<'_, f64>,
    differences: HessianDifferences,
) {
    let mut mixed_index = 0;
    for i in 0..point.len() {
        let a_stencil = stencils[i];
        if a_stencil.step == 0.0 {
            continue;
        }
        for j in i + 1..point.len() {
            let b_stencil = stencils[j];
            if b_stencil.step == 0.0 {
                continue;
            }
            let mut sum = 0.0;
            if uses_two_probes(differences, &a_stencil, &b_stencil) {
                let plus = values[mixed_index];
                let minus = values[mixed_index + 1];
                mixed_index += 2;
                sum += 0.5 * (plus - center);
                sum += 0.5 * (minus - center);
                for value in [samples[i][2], samples[i][0], samples[j][2], samples[j][0]] {
                    sum -= 0.5 * (value - center);
                }
            } else {
                for a in 0..3 {
                    for b in 0..3 {
                        let weight = a_stencil.first[a] * b_stencil.first[b];
                        if weight == 0.0 {
                            continue;
                        }
                        let value = if a_stencil.probes[a] == point[i] {
                            samples[j][b]
                        } else if b_stencil.probes[b] == point[j] {
                            samples[i][a]
                        } else {
                            let value = values[mixed_index];
                            mixed_index += 1;
                            value
                        };
                        sum += weight * (value - center);
                    }
                }
            }
            let smaller = a_stencil.step.min(b_stencil.step);
            let larger = a_stencil.step.max(b_stencil.step);
            hessian[(i, j)] = (sum / smaller) / larger;
            hessian[(j, i)] = hessian[(i, j)];
        }
    }
}

/// Return `Numerical` for the first nonfinite entry of a finite-difference Hessian.
fn finite_hessian(hessian: &Array2<f64>) -> Result<()> {
    for ((i, j), value) in hessian.indexed_iter() {
        if !value.is_finite() {
            return Err(DesignOptError::Numerical(format!(
                "finite-difference Hessian entry ({i},{j}) is not finite"
            )));
        }
    }
    Ok(())
}

/// Remove outward components only at exact active bounds.
pub(crate) fn project_direction(
    direction: &mut Array1<f64>,
    point: &Array1<f64>,
    bounds: &PointBounds,
) {
    for i in 0..point.len() {
        if (point[i] <= bounds.lower()[i] && direction[i] < 0.0)
            || (point[i] >= bounds.upper()[i] && direction[i] > 0.0)
        {
            direction[i] = 0.0;
        }
    }
}

/// Test the target's plain floating-point directional derivative.
///
/// Underflow to zero and NaN provide no descent evidence. Negative infinity still satisfies the test.
pub(crate) fn is_descent(direction: &Array1<f64>, gradient: &Array1<f64>) -> bool {
    direction
        .iter()
        .chain(gradient.iter())
        .all(|v| v.is_finite())
        && direction.dot(gradient) < 0.0
}

/// Compute a Euclidean norm with scaled squares, preserving finite extreme magnitudes where possible.
pub(crate) fn stable_norm(vector: &Array1<f64>) -> f64 {
    let scale = vector.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if scale == 0.0 {
        0.0
    } else {
        scale
            * vector
                .iter()
                .map(|v| (v / scale).powi(2))
                .sum::<f64>()
                .sqrt()
    }
}

/// Return the largest nonnegative feasible multiplier, including infinity for an unrestricted ray.
pub(crate) fn maximum_step(
    point: &Array1<f64>,
    direction: &Array1<f64>,
    bounds: &PointBounds,
) -> f64 {
    bounds
        .maximum_step(point.view(), direction.view())
        .expect("validated finite point and direction")
}

/// Clip an endpoint and snap reached finite faces within four rounding units.
///
/// The stored endpoint is the evaluated design. Snapping never moves opposite the proposed direction.
pub(crate) fn bounded_step_point(
    point: &Array1<f64>,
    step: f64,
    direction: &Array1<f64>,
    bounds: &PointBounds,
) -> Array1<f64> {
    let mut trial = point + &(direction * step);
    for i in 0..point.len() {
        trial[i] = trial[i].clamp(bounds.lower()[i], bounds.upper()[i]);
        if step > 0.0 {
            let lo = bounds.lower()[i];
            let hi = bounds.upper()[i];
            if direction[i] < 0.0
                && lo.is_finite()
                && trial[i] - lo <= 4.0 * f64::EPSILON * point[i].abs().max(lo.abs())
            {
                trial[i] = lo;
            }
            if direction[i] > 0.0
                && hi.is_finite()
                && hi - trial[i] <= 4.0 * f64::EPSILON * point[i].abs().max(hi.abs())
            {
                trial[i] = hi;
            }
        }
    }
    trial
}

/// Normalize a finite nonzero direction without overflowing its raw squared norm.
pub(crate) fn normalize_direction(direction: &mut Array1<f64>) {
    let scale = direction.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if scale != 0.0 {
        *direction /= scale;
        let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        *direction /= norm;
    }
}

/// Evaluate one finite vector response at one finite design. Responses keep a constant width.
pub trait VectorFunction {
    /// Return the response. Empty vectors are valid for general numerical differentiation.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>>;

    /// Evaluate response rows for a complete finite design matrix.
    /// The default invokes one callback per row. Counted adapters can preflight the complete batch.
    fn evaluate_batch(&mut self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let mut rows = Vec::with_capacity(points.nrows());
        let mut width = None;
        for point in points.rows() {
            let values = self.evaluate(point)?;
            if values.iter().any(|value| !value.is_finite())
                || width.is_some_and(|size| values.len() != size)
            {
                return Err(DesignOptError::Evaluation(
                    "vector responses must keep their finite output width".into(),
                ));
            }
            width = Some(values.len());
            rows.push(values);
        }
        Ok(Array2::from_shape_fn(
            (points.nrows(), width.unwrap_or(0)),
            |(i, j)| rows[i][j],
        ))
    }
}
impl<F> VectorFunction for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Array1<f64>>,
{
    /// Invoke the mutable vector callback with the supplied finite design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self(point)
    }
}

/// Approximate a vector Jacobian with bounded nominal three-point differences.
///
/// Inputs follow finite_difference_gradient. A known center response avoids its callback.
/// An omitted center response is evaluated only when a one-sided stencil weights it, or when no
/// coordinate has a probe. The response width then comes from the center or from the probe rows.
/// Return one response per row and one variable per column. Responses must remain finite and keep their width.
/// Preflight all stencils, sum differences, then divide by h. Fixed coordinates produce zero columns.
pub fn finite_difference_jacobian(
    function: &mut dyn VectorFunction,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    value_at_point: Option<ArrayView1<'_, f64>>,
) -> Result<Array2<f64>> {
    jacobian_sweep(
        function,
        point,
        bounds,
        relative_step,
        typical_x,
        value_at_point,
        FirstDerivativeStencil::Central,
    )
}

/// Approximate a vector Jacobian with the selected first-derivative stencil.
///
/// Inputs and output follow `finite_difference_jacobian`, plus the stencil choice.
/// Without a known center, central probes give the center zero weight, so the sum uses the probe
/// responses directly. One-sided and forward stencils evaluate the center first.
pub(crate) fn jacobian_sweep(
    function: &mut dyn VectorFunction,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    value_at_point: Option<ArrayView1<'_, f64>>,
    kind: FirstDerivativeStencil,
) -> Result<Array2<f64>> {
    let stencils = prepare_stencils(point, bounds, relative_step, typical_x, kind)?;
    let center_point = point.to_owned();
    let center = match value_at_point {
        Some(v) => Some(v.to_owned()),
        None if center_is_weighted(&center_point, &stencils) => Some(function.evaluate(point)?),
        None => None,
    };
    if center
        .as_ref()
        .is_some_and(|center| center.iter().any(|v| !v.is_finite()))
    {
        return Err(DesignOptError::Evaluation(
            "vector center must be finite".into(),
        ));
    }
    let point = center_point;
    let probes = first_derivative_probes(&point, &stencils);
    let values = if probes.is_empty() {
        None
    } else {
        Some(function.evaluate_batch(probe_matrix(&point, bounds, &stencils, &probes).view())?)
    };
    let width = center.as_ref().map_or_else(
        || values.as_ref().map_or(0, |values| values.ncols()),
        |center| center.len(),
    );
    let mut matrix = Array2::<f64>::zeros((width, point.len()));
    if let Some(values) = values {
        if values.dim() != (probes.len(), width) || values.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "vector responses must keep their finite output width".into(),
            ));
        }
        for (row, probe) in probes.iter().enumerate() {
            let weight = stencils[probe.coordinate].first[probe.sample];
            for i in 0..width {
                let difference = match &center {
                    Some(center) => values[(row, i)] - center[i],
                    None => values[(row, i)],
                };
                matrix[(i, probe.coordinate)] += weight * difference;
            }
        }
    }
    for (j, stencil) in stencils.iter().enumerate() {
        if stencil.step == 0.0 {
            continue;
        }
        for i in 0..width {
            matrix[(i, j)] /= stencil.step;
            if !matrix[(i, j)].is_finite() {
                return Err(DesignOptError::Numerical(format!(
                    "finite-difference derivative of output {i} with respect to design variable {j} is not finite"
                )));
            }
        }
    }
    Ok(matrix)
}
