//! Approximate bounded derivatives and share stable projected-gradient numerical operations.
//!
//! Numerical derivatives use three-point formulas (a stencil is the set of probe offsets and
//! weights of one coordinate): central where room exists, or one-sided near a face (the side
//! with more room, with `h` shortened to fit two probes). The step of coordinate `i` is
//! `h = step_i * max(|x_i|, typical_x_i)` (relative step), or `step_i` (absolute step). Every
//! probe stays inside the bounds, and fixed coordinates have zero derivatives. Each stencil is
//! checked before any call: its probes must be finite, distinct, and close to their nominal
//! offsets, or the call returns an error instead of using other weights.
//!
//! The step balances two errors. A central difference has `O(h^2)` truncation error and a forward
//! difference has `O(h)`. Rounding error grows as `h` shrinks. A relative step near
//! `cbrt(EPSILON)` ([`DEFAULT_GRADIENT_STEP`]) balances them for a central difference, and one
//! near `sqrt(EPSILON)` ([`DEFAULT_FORWARD_GRADIENT_STEP`]) for a forward difference. Weighted
//! differences are summed before the division by `h`, and second derivatives divide by `h` twice,
//! so a narrow interval whose `h^2` underflows still works. Noise and rounding limit useful small
//! steps; smoothness limits the truncation error.
//!
//! A Hessian-vector product is the directional derivative of the gradient. A single step
//! length must fit every moving coordinate. Clipping each component independently would
//! change the direction. At a corner, neither sign of the direction may enter the box.
//! An analytic product can still give the curvature.
//!
//! Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates build curvature from secant pairs: a step `s`
//! and its gradient change `y`. Positive curvature `s^T y` keeps the matrix positive definite in
//! exact arithmetic. The inverse update ([`bfgs_inverse_update`]) skips a pair without usable
//! curvature. The direct update ([`damped_bfgs_hessian_update`]) mixes `y` with `B s` when
//! `s^T y < 0.2 s^T B s` (Powell damping), so the model curvature stays positive.
//!
//! The Davidon-Fletcher-Powell (DFP) inverse update also fits the secant pair.
//! With `v = H y`, it forms `H_new = H - v v^T / (y^T v) + s s^T / (y^T s)`.
//! The first two terms cancel the old response to `y`. The last term maps `y` to `s`.
//! For symmetric positive definite `H`, the first two terms equal `P H P^T` with
//! `P = I - v y^T / (y^T v)`. That product is positive semidefinite with null space
//! spanned by `y`. Positive curvature makes the sum positive definite in exact arithmetic.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DerivativeOrder, DesignOptError, Result, StencilDerivativeResult,
    StencilDifferentiationOptions, StencilDifferentiationPlan, StencilStepSize,
    finite_differences_coefficients_with_diagnostics,
};
use ndarray::{Array1, Array2, Array3, Array4, ArrayView1, ArrayView2, Axis, Slice};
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
    ///
    /// The default implementation ignores `objective` and calls [`Hessian::evaluate`].
    fn evaluate_with_objective(
        &mut self,
        _objective: &mut dyn Objective,
        point: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>> {
        self.evaluate(point)
    }
}

/// Adapt a mutable `(scalar, point) -> Hessian` callback to native Newton and trust methods.
///
/// The callback returns a finite symmetric matrix with one row and column per coordinate. Its
/// probes of the scalar use the objective budget of the solver; the callback owns their domain
/// and stencil. The point-only [`Hessian::evaluate`] cannot supply the scalar and returns
/// `InvalidInput`.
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
    /// Return `InvalidInput`, because this adapter needs the solver scalar.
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
/// The value is the correctly rounded cube root of the double-precision machine epsilon,
/// `f64::EPSILON.cbrt()`. It is a literal because `cbrt` is not available in a constant.
pub const DEFAULT_GRADIENT_STEP: f64 = 6.055454452393339e-6;
/// Relative step balancing truncation and rounding in a central three-point second derivative.
pub const DEFAULT_HESSIAN_STEP: f64 = 1e-4;
/// Relative step balancing truncation and rounding in a two-point forward first derivative.
///
/// The value is the square root of the double-precision machine epsilon. It is exactly 2^-26.
/// Use it as the gradient step together with [`FirstDerivativeStencil::Forward`].
pub const DEFAULT_FORWARD_GRADIENT_STEP: f64 = 1.4901161193847656e-8;

/// Select the difference formula of a numerical gradient or Jacobian.
///
/// `Central` evaluates two probes per free coordinate, x-h and x+h. Its truncation error is O(h^2).
/// Near a face it uses three one-sided probes, and then the known center value also enters the sum.
/// `Forward` evaluates one probe per free coordinate and reuses the known center value.
/// It uses x+h, or x-h when the upper face leaves less room than h. This form is a backward difference.
/// Its truncation error is O(h), so it needs the smaller step [`DEFAULT_FORWARD_GRADIENT_STEP`].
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

impl HessianDifferences {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 3] = [
        Self::ObjectiveFourProbe,
        Self::ObjectiveTwoProbe,
        Self::GradientDifferences,
    ];

    /// Return the interface name: `objective-four-probe`, `objective-two-probe`, or
    /// `gradient-differences`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ObjectiveFourProbe => "objective-four-probe",
            Self::ObjectiveTwoProbe => "objective-two-probe",
            Self::GradientDifferences => "gradient-differences",
        }
    }

    /// Parse a name under the rule of [`designopt_core::choice_names`]; return `None` for an
    /// unknown name. No aliases exist.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(HessianDifferences);

/// Return the finite product of the scalar Hessian at `point` with `vector`, one entry per variable.
pub type HessianVectorFunction<'a> =
    dyn FnMut(ArrayView1<'_, f64>, ArrayView1<'_, f64>) -> Result<Array1<f64>> + 'a;

/// Select the directional gradient stencil of [`hessian_vector_product`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HessianVectorDifference {
    /// Reuse the gradient at the design and take one feasible probe.
    #[default]
    OneSided,
    /// Use two opposite probes to reduce truncation error when both full steps fit.
    Central,
}

impl HessianVectorDifference {
    /// All stencil choices in declaration order.
    pub const ALL: [Self; 2] = [Self::OneSided, Self::Central];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OneSided => "one-sided",
            Self::Central => "central",
        }
    }

    /// Parse the shared option name, or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(HessianVectorDifference);

/// Apply the Hessian to a vector without forming the matrix.
///
/// Supply matching finite vectors and exactly one of `hessian_vector_function` and `gradient`.
/// The latter takes a point and returns one finite derivative per variable. A known
/// `gradient_at_point` saves one call in a one-sided difference. The nominal step along
/// the vector is `sqrt(EPSILON) * (1 + norm(point)) / norm(vector)`. The step can reverse
/// or shrink to stay in `bounds`. Set held components of `vector` to zero in a reduced solve.
/// A zero vector gives zero without a callback.
///
/// # Errors
///
/// `InvalidInput` for invalid arguments, `Evaluation` for invalid callback outputs, or
/// `Numerical` for an unusable stencil or nonfinite product. Callback errors propagate.
pub fn hessian_vector_product(
    point: ArrayView1<'_, f64>,
    vector: ArrayView1<'_, f64>,
    hessian_vector_function: Option<&mut HessianVectorFunction<'_>>,
    gradient: Option<&mut dyn Gradient>,
    gradient_at_point: Option<ArrayView1<'_, f64>>,
    bounds: Option<&PointBounds>,
    difference: HessianVectorDifference,
) -> Result<Array1<f64>> {
    validate_domain(point, bounds)?;
    let matches_point =
        |v: ArrayView1<'_, f64>| v.len() == point.len() && v.iter().all(|x| x.is_finite());
    if !matches_point(vector) || gradient_at_point.is_some_and(|g| !matches_point(g)) {
        return Err(DesignOptError::InvalidInput(
            "vector and gradient_at_point must be finite and match point".into(),
        ));
    }
    if gradient.is_some() == hessian_vector_function.is_some()
        || gradient.is_none()
            && (gradient_at_point.is_some() || difference == HessianVectorDifference::Central)
    {
        return Err(DesignOptError::InvalidInput(
            "Supply either hessian_vector_function alone or gradient with its difference controls."
                .into(),
        ));
    }
    let scale = vector.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    if scale == 0.0 {
        return Ok(Array1::zeros(point.len()));
    }
    if let Some(callback) = hessian_vector_function {
        let value = callback(point, vector)?;
        if !matches_point(value.view()) {
            return Err(DesignOptError::Evaluation(
                "hessian_vector_function must return a finite vector matching point".into(),
            ));
        }
        return Ok(value);
    }

    // Scale before both norms. The point norm can overflow even when the probe fits.
    let direction = &vector / scale;
    let scaled_norm = point.iter().fold(0.0_f64, |norm, x| {
        norm.hypot(DEFAULT_FORWARD_GRADIENT_STEP * x)
    });
    let step = (DEFAULT_FORWARD_GRADIENT_STEP + scaled_norm) / direction.dot(&direction).sqrt();
    let (forward, backward) = match bounds {
        None => (step, step),
        Some(domain) => (
            step.min(domain.maximum_step(point, direction.view())?),
            step.min(domain.maximum_step(point, (-&direction).view())?),
        ),
    };
    let central =
        difference == HessianVectorDifference::Central && forward == step && backward == step;
    let (mut length, opposite) = if forward >= backward {
        (forward, -backward)
    } else {
        (-backward, forward)
    };
    let probe = |distance: f64| {
        if distance == 0.0 {
            return None;
        }
        let mut trial = point.to_owned();
        for i in 0..point.len() {
            let offset = distance * direction[i];
            trial[i] += offset;
            if let Some(domain) = bounds {
                trial[i] = trial[i].clamp(domain.lower()[i], domain.upper()[i]);
            }
            let error = ((trial[i] - point[i]) - offset).abs();
            if !error.is_finite() || error > 1e-6 * distance.abs() {
                return None;
            }
        }
        Some(trial)
    };
    // Rounding can spoil only one sign. Validate the stencil before the first call.
    let (first, second) = if let Some(first) = probe(length) {
        (first, if central { probe(opposite) } else { None })
    } else if let Some(reverse) = probe(opposite) {
        length = opposite;
        (reverse, None)
    } else {
        return Err(DesignOptError::Numerical(
            "No usable gradient stencil. Supply hessian_vector_function.".into(),
        ));
    };
    let callback = gradient.expect("gradient required without analytic product");
    let mut evaluate = |x: ArrayView1<'_, f64>| {
        let value = callback.evaluate(x)?;
        if !matches_point(value.view()) {
            return Err(DesignOptError::Evaluation(
                "gradient must return a finite vector matching point".into(),
            ));
        }
        Ok(value)
    };
    let (base, divisor) = if let Some(second) = second {
        (evaluate(second.view())?, 2.0 * length)
    } else if let Some(base) = gradient_at_point {
        (base.to_owned(), length)
    } else {
        (evaluate(point)?, length)
    };
    let product = (evaluate(first.view())? - base) / divisor * scale;
    if !matches_point(product.view()) {
        return Err(DesignOptError::Numerical(
            "The Hessian-vector product is not finite.".into(),
        ));
    }
    Ok(product)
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
    /// Expand a positive finite scalar or vector to an owned vector of exactly `size` entries.
    ///
    /// `name` labels the control in error messages.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `size` is zero, a vector has another width, or an entry is not positive
    /// and finite.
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
    /// Check that every value is positive and finite, before the design dimension is known.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an empty vector or an entry that is not positive and finite. The vector
    /// width is checked later by [`CoordinateControl::expand`].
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
    /// Nominal offsets of the three slots in units of `step`. A forward stencil repeats offset zero.
    nominal: [f64; 3],
    probes: [f64; 3],
    first: [f64; 3],
    second: [f64; 3],
    step: f64,
}

/// Validate optional general stencil offsets of a solver derivative before model work.
///
/// Inputs: the offsets or None, the field name for the message, and the smallest number of offsets
/// (2 for gradients and Jacobians, 3 for Hessians). Output: `Ok` for None or for at least `minimum`
/// distinct finite integer values; otherwise `InvalidInput`. Moment and representability checks
/// run later in the core plan, at the design.
pub(crate) fn validate_relative_points(
    points: Option<&Array1<f64>>,
    name: &str,
    minimum: usize,
) -> Result<()> {
    let Some(points) = points else {
        return Ok(());
    };
    let distinct = (0..points.len()).all(|i| (i + 1..points.len()).all(|j| points[i] != points[j]));
    if points.len() < minimum
        || !distinct
        || points
            .iter()
            .any(|value| !value.is_finite() || value.fract() != 0.0)
    {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must hold at least {minimum} distinct finite integer offsets"
        )));
    }
    Ok(())
}

/// Validate optional gradient or Jacobian offsets and their conflict with the forward stencil.
///
/// Output: `Ok` for None, or for at least two distinct finite integers with the central stencil;
/// otherwise `InvalidInput`. A general stencil replaces the nominal one, so a forward choice would
/// be an unused input.
pub(crate) fn validate_first_derivative_points(
    points: Option<&Array1<f64>>,
    name: &str,
    stencil: FirstDerivativeStencil,
) -> Result<()> {
    validate_relative_points(points, name, 2)?;
    if points.is_some() && stencil == FirstDerivativeStencil::Forward {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} requires the central first-derivative stencil"
        )));
    }
    Ok(())
}

/// Validate optional Hessian offsets and their conflict with the other numerical Hessian formulas.
///
/// Output: `Ok` for None, or for at least three distinct finite integers with
/// `HessianDifferences::ObjectiveFourProbe`; otherwise `InvalidInput`.
pub(crate) fn validate_hessian_points(
    points: Option<&Array1<f64>>,
    differences: HessianDifferences,
) -> Result<()> {
    validate_relative_points(points, "hessian_relative_points", 3)?;
    if points.is_some() && differences != HessianDifferences::ObjectiveFourProbe {
        return Err(DesignOptError::InvalidInput(
            "hessian_relative_points requires HessianDifferences::ObjectiveFourProbe".into(),
        ));
    }
    Ok(())
}

/// Validate an optional row cap per objective batch: None, or a positive count.
pub(crate) fn validate_evaluation_batch_size(size: Option<usize>) -> Result<()> {
    if size == Some(0) {
        return Err(DesignOptError::InvalidInput(
            "evaluation_batch_size must be positive when supplied".into(),
        ));
    }
    Ok(())
}

/// Name the numerical controls of one solver derivative: step, step mode, stencil, row cap, and record.
///
/// Behavior: `relative_points == None` keeps the nominal stencils of this module. Offsets select a
/// general stencil of the core plan `designopt_core::StencilDifferentiationPlan`, fitted inside the
/// bounds, with the known value at the design as its base value. The physical step of coordinate i
/// is `step_i * max(|x_i|, typical_x_i)` with `use_relative_step_size`, else `step_i`.
/// `evaluation_batch_size == None` admits one sweep as one counted batch; `Some(k)` admits and
/// evaluates each consecutive chunk of at most k rows separately.
#[derive(Clone, Copy)]
pub(crate) struct DerivativeControls<'a> {
    /// Positive finite base step: relative, or absolute when `use_relative_step_size` is false.
    pub(crate) step: &'a CoordinateControl,
    /// Positive finite coordinate magnitude of relative steps. Unused for absolute steps.
    pub(crate) typical_x: &'a CoordinateControl,
    /// True scales the step by `max(|x_i|, typical_x_i)`; false uses it as the physical step.
    pub(crate) use_relative_step_size: bool,
    /// Distinct integer offsets of a general stencil, or None for the nominal stencil.
    pub(crate) relative_points: Option<&'a Array1<f64>>,
    /// Largest number of rows in one counted objective batch, or None for one batch per sweep.
    pub(crate) evaluation_batch_size: Option<usize>,
    /// Keep the finite-difference record of the derivative.
    pub(crate) retain_record: bool,
}

impl<'a> DerivativeControls<'a> {
    /// Return the controls of the nominal stencil with relative steps, one batch, and no record.
    pub(crate) fn nominal(step: &'a CoordinateControl, typical_x: &'a CoordinateControl) -> Self {
        Self {
            step,
            typical_x,
            use_relative_step_size: true,
            relative_points: None,
            evaluation_batch_size: None,
            retain_record: false,
        }
    }

    /// Return the requested physical step of every coordinate, before bound fitting.
    ///
    /// The value is `step_i * max(|x_i|, typical_x_i)` in the relative mode and `step_i` in the
    /// absolute mode, for every coordinate, a fixed one included. Records keep these steps.
    pub(crate) fn requested_steps(&self, point: &Array1<f64>) -> Result<Array1<f64>> {
        let steps = self
            .step
            .expand(point.len(), step_name(self.use_relative_step_size))?;
        if !self.use_relative_step_size {
            return Ok(steps);
        }
        let typical = self.typical_x.expand(point.len(), "typical_x")?;
        Ok(Array1::from_iter(
            (0..point.len()).map(|i| steps[i] * point[i].abs().max(typical[i])),
        ))
    }
}

/// Name the step control of a sweep in messages: `relative_step` or `absolute step`.
fn step_name(use_relative_step_size: bool) -> &'static str {
    if use_relative_step_size {
        "relative_step"
    } else {
        "absolute step"
    }
}

/// A counted row evaluator of the derivative sweeps: one output row per design row, or None
/// when the evaluation budget denied the batch.
pub(crate) type RowEvaluator<'a> =
    dyn FnMut(ArrayView2<'_, f64>) -> Result<Option<Array2<f64>>> + 'a;

/// A gradient and a symmetric Hessian with its optional record, from one second-order sweep.
type GradientAndHessian = (Array1<f64>, RecordedDerivative<Array2<f64>>);

/// A completed solver derivative with its optional finite-difference record.
pub(crate) struct RecordedDerivative<T> {
    /// The derivative: a gradient vector, a Jacobian, or a symmetric Hessian.
    pub(crate) value: T,
    /// The record of its probes, or None without record retention or for an analytic derivative.
    pub(crate) record: Option<StencilDerivativeResult>,
}

/// Evaluate design rows through a counted row evaluator, in one call or in chunks of at most `batch` rows.
///
/// Inputs: a nonempty design matrix, the optional row cap, and the evaluator, which returns one
/// output row per design or None for a denied batch. Output: the stacked outputs in row order, or
/// None as soon as one chunk is denied. Chunks evaluated before a denial stay counted.
pub(crate) fn evaluate_in_chunks(
    points: ArrayView2<'_, f64>,
    batch: Option<usize>,
    evaluate: &mut RowEvaluator<'_>,
) -> Result<Option<Array2<f64>>> {
    let size = batch.unwrap_or(points.nrows()).max(1);
    if size >= points.nrows() {
        return evaluate(points);
    }
    let mut parts = Vec::new();
    let mut start = 0;
    while start < points.nrows() {
        let end = (start + size).min(points.nrows());
        let Some(values) = evaluate(points.slice_axis(Axis(0), Slice::from(start..end)))? else {
            return Ok(None);
        };
        if values.nrows() != end - start
            || parts
                .first()
                .is_some_and(|first: &Array2<f64>| first.ncols() != values.ncols())
        {
            return Err(DesignOptError::Evaluation(
                "derivative batches must keep one output row per design and a fixed width".into(),
            ));
        }
        parts.push(values);
        start = end;
    }
    let views: Vec<_> = parts.iter().map(|part| part.view()).collect();
    Ok(Some(
        ndarray::concatenate(Axis(0), &views).expect("chunks share their width"),
    ))
}

/// Differentiate a solver callback at one design with a general stencil of the core plan.
///
/// Inputs: the finite design inside `bounds`, the derivative order, the controls with their
/// offsets, the known finite output row at the design (its base value), and the counted row
/// evaluator. The plan fits the offsets inside the bounds and replaces its base row with the known
/// row. Its rows go to the evaluator in one call, or in chunks of `evaluation_batch_size` rows. A
/// plan without rows (no free coordinate) makes no call and assembles from an empty matrix.
/// Output: the core result of the single design, whose trace is kept only with `retain_record`,
/// or None when the evaluator denied a chunk. Its `batch_metadata` is empty: solver callbacks
/// supply no call metadata. Errors: the plan rejects the offsets or the steps, or the outputs are
/// not finite.
pub(crate) fn general_stencil_derivative(
    point: &Array1<f64>,
    bounds: Option<&PointBounds>,
    order: DerivativeOrder,
    controls: &DerivativeControls<'_>,
    offsets: &Array1<f64>,
    known: Array1<f64>,
    evaluate: &mut RowEvaluator<'_>,
) -> Result<Option<StencilDerivativeResult>> {
    validate_domain(point.view(), bounds)?;
    let width = known.len();
    let options = StencilDifferentiationOptions {
        relative_points: offsets.clone(),
        step_size: StencilStepSize::Fixed(
            controls
                .step
                .expand(point.len(), step_name(controls.use_relative_step_size))?,
        ),
        use_relative_step_size: controls.use_relative_step_size,
        typical_x: Some(controls.typical_x.expand(point.len(), "typical_x")?),
        lower_bound: bounds.map(|domain| domain.lower().to_owned()),
        upper_bound: bounds.map(|domain| domain.upper().to_owned()),
        retain_evaluation_trace: controls.retain_record,
        base_value: Some(vec![known]),
        ..Default::default()
    };
    let plan = StencilDifferentiationPlan::new(point.view().insert_axis(Axis(0)), order, &options)?;
    let points = plan.evaluation_points();
    let values = if points.nrows() == 0 {
        Array2::zeros((0, width))
    } else {
        let Some(values) =
            evaluate_in_chunks(points.view(), controls.evaluation_batch_size, evaluate)?
        else {
            return Ok(None);
        };
        values
    };
    plan.from_function_values(values.view()).map(Some)
}

/// Build the record of a nominal sweep: probes, outputs, requested offsets and steps, and conditioning.
///
/// Inputs: the design, its stencils, the controls, the stencil kind, the evaluated probe designs and
/// their outputs (one row per probe, a known center adds no row), and the derivatives with shapes
/// `(1, outputs, n)` and optionally `(1, 1, n, n)`. The requested offsets are `[0, 1]` for the
/// forward stencil and `[-1, 0, 1]` otherwise. The reciprocal condition is the smallest estimate of
/// `finite_differences_coefficients_with_diagnostics` (order 1, threshold 1e-12) over the applied
/// nominal offsets of the free coordinates, or one without a free coordinate.
#[allow(clippy::too_many_arguments)]
fn nominal_record(
    point: &Array1<f64>,
    stencils: &[Stencil],
    controls: &DerivativeControls<'_>,
    kind: FirstDerivativeStencil,
    evaluation_points: Array2<f64>,
    function_values: Array2<f64>,
    jacobian: Array3<f64>,
    hessian: Option<Array4<f64>>,
) -> Result<StencilDerivativeResult> {
    let mut reciprocal_condition = 1.0_f64;
    for stencil in stencils.iter().filter(|stencil| stencil.step != 0.0) {
        let mut offsets: Vec<f64> = Vec::with_capacity(3);
        for offset in stencil.nominal {
            if !offsets.contains(&offset) {
                offsets.push(offset);
            }
        }
        let diagnostic = finite_differences_coefficients_with_diagnostics(
            ArrayView1::from(offsets.as_slice()),
            1,
            1e-12,
        )?;
        reciprocal_condition = reciprocal_condition.min(diagnostic.reciprocal_condition);
    }
    let steps = controls.requested_steps(point)?;
    Ok(StencilDerivativeResult {
        jacobian,
        hessian,
        evaluations: evaluation_points.nrows(),
        evaluation_points,
        function_values,
        relative_points: if kind == FirstDerivativeStencil::Forward {
            Array1::from_vec(vec![0.0, 1.0])
        } else {
            Array1::from_vec(vec![-1.0, 0.0, 1.0])
        },
        step_sizes: steps.insert_axis(Axis(0)),
        reciprocal_condition,
        ill_conditioned: reciprocal_condition < 1e-12,
        batch_metadata: Vec::new(),
    })
}

impl Stencil {
    /// Report a central interior stencil: probes x-h and x+h, with zero weight at the center.
    fn is_central(&self) -> bool {
        self.step != 0.0 && self.first == [-0.5, 0.0, 0.5]
    }
}

/// Prepare every bounded stencil before any objective evaluation.
///
/// Coordinate i uses h = relative_step[i] * max(abs(x[i]), typical_x[i]) when
/// `use_relative_step_size` is true, and the absolute step h = relative_step[i] otherwise.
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
    use_relative_step_size: bool,
) -> Result<Vec<Stencil>> {
    validate_domain(point, bounds)?;
    let name = step_name(use_relative_step_size);
    let steps = relative_step.expand(point.len(), name)?;
    let typical = typical_x.expand(point.len(), "typical_x")?;
    (0..point.len()).map(|i| {
        let x = point[i];
        let lower = bounds.map_or(f64::NEG_INFINITY, |b| b.lower()[i]) - x;
        let upper = bounds.map_or(f64::INFINITY, |b| b.upper()[i]) - x;
        if lower == upper {
            return Ok(Stencil { nominal: [0.0;3], probes: [x;3], first:[0.0;3], second:[0.0;3], step:0.0 });
        }
        let mut h = if use_relative_step_size { steps[i] * x.abs().max(typical[i]) } else { steps[i] };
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
                "{name}={} cannot place {count} distinct finite probes for design variable {i}", steps[i])));
        }
        let spacing = if nominal.iter().any(|o| o.abs() == 2.0) {
            2.0_f64.next_up()-2.0
        } else { 1.0_f64.next_up()-1.0 };
        for j in 0..3 {
            let represented = (probes[j]-x)/h;
            let tolerance = (1e-6*nominal[j].abs()).max(32.0*spacing);
            if !represented.is_finite() || (represented-nominal[j]).abs() > tolerance {
                return Err(DesignOptError::Numerical(format!(
                    "{name}={} distorts a nominal probe for design variable {i}; choose a larger representable step", steps[i])));
            }
        }
        Ok(Stencil { nominal, probes, first, second, step:h })
    }).collect()
}

/// Approximate a scalar gradient with bounded nominal three-point differences.
///
/// `point` is a finite nonempty design inside `bounds` (`None`: unbounded). `relative_step` and
/// `typical_x` are positive finite controls, one scalar or one value per coordinate. The step is
/// always relative; for absolute steps or general stencils, use
/// `designopt_core::differentiate_stencil`. `value_at_point` is the known finite objective value
/// at `point`. Without it, the center is evaluated only when a one-sided stencil near a face
/// weights it, or when no coordinate has a probe; central probes give the center zero weight. A
/// supplied center value is always subtracted from each probe. The output has one finite
/// derivative per coordinate, zero for fixed coordinates. The formula is exact for quadratics.
///
/// # Errors
///
/// - `InvalidInput`: an empty or nonfinite `point`, a point outside `bounds` or of another
///   dimension, an invalid control (see [`CoordinateControl::expand`]), or a nonfinite
///   `value_at_point`.
/// - `Numerical`: a step that cannot place distinct finite probes or that distorts a nominal
///   offset, checked before any call, or a nonfinite derivative.
/// - Every error of `objective`.
pub fn finite_difference_gradient(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    value_at_point: Option<f64>,
) -> Result<Array1<f64>> {
    counted_stencil_gradient(
        objective,
        point,
        bounds,
        relative_step,
        typical_x,
        FirstDerivativeStencil::Central,
        value_at_point,
    )
    .map(|(gradient, _)| gradient)
}

/// Approximate a scalar gradient with a nominal first-derivative stencil and count its rows.
///
/// Inputs follow [`finite_difference_gradient`], plus the stencil: `Central` (two probes per free
/// coordinate inside the interval) or `Forward` (one probe per free coordinate and the center).
/// The step is relative. Output: one finite derivative per coordinate (fixed coordinates give zero)
/// and the number of objective rows evaluated. An omitted center value is evaluated only when the
/// stencil weights it, as [`finite_difference_gradient`] states; the probe rows go to the objective
/// as one batch, in one `evaluate_rows` call when the objective accepts row batches.
/// Errors: those of [`finite_difference_gradient`].
pub(crate) fn counted_stencil_gradient(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    relative_step: &CoordinateControl,
    typical_x: &CoordinateControl,
    stencil: FirstDerivativeStencil,
    value_at_point: Option<f64>,
) -> Result<(Array1<f64>, usize)> {
    let stencils = prepare_stencils(point, bounds, relative_step, typical_x, stencil, true)?;
    let mut calls = CountedObjective::new(objective, None);
    let point = point.to_owned();
    let value = if value_at_point.is_some() || center_is_weighted(&point, &stencils) {
        center_value(&mut calls, &point, value_at_point)?
    } else {
        0.0
    };
    let controls = DerivativeControls::nominal(relative_step, typical_x);
    let gradient = gradient_sweep(
        &mut calls, &point, value, bounds, &stencils, &controls, stencil,
    )?
    .map(|gradient| gradient.value)
    .ok_or_else(|| {
        DesignOptError::Numerical("unexpected unlimited derivative budget stop".into())
    })?;
    Ok((gradient, calls.refresh_counts().objective))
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
/// Inputs and errors follow [`finite_difference_gradient`]; a missing `value_at_point` is always
/// evaluated. The output is a finite symmetric matrix with zero rows and columns for fixed
/// coordinates. Mixed entries use four probes per coordinate pair and divide by the smaller step
/// first, so `h` squared is never formed.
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
        true,
    )?;
    let mut calls = CountedObjective::new(objective, None);
    let point = point.to_owned();
    let value = center_value(&mut calls, &point, value_at_point)?;
    let controls = DerivativeControls::nominal(relative_step, typical_x);
    second_order_sweep(
        &mut calls,
        &point,
        value,
        bounds,
        &stencils,
        HessianDifferences::ObjectiveFourProbe,
        &controls,
    )?
    .map(|(_, hessian)| hessian.value)
    .ok_or_else(|| DesignOptError::Numerical("unexpected unlimited derivative budget stop".into()))
}

/// Return a gradient and symmetric Hessian from one common second-order probe sweep.
///
/// Inputs and errors follow [`finite_difference_hessian`]. The gradient comes from the axial
/// probes of the Hessian sweep, so it uses the supplied second-order step and costs no extra call.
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
        true,
    )?;
    let mut calls = CountedObjective::new(objective, None);
    let point = point.to_owned();
    let value = center_value(&mut calls, &point, value_at_point)?;
    let controls = DerivativeControls::nominal(relative_step, typical_x);
    let (gradient, hessian) = second_order_sweep(
        &mut calls,
        &point,
        value,
        bounds,
        &stencils,
        HessianDifferences::ObjectiveFourProbe,
        &controls,
    )?
    .map(|(gradient, hessian)| (gradient, hessian.value))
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

/// Return the infinity norm of the projected gradient, a first-order stationarity measure.
///
/// A component is zeroed only when its descent direction is blocked by an exactly active bound.
/// A narrow interior interval therefore does not imply stationarity. The output is nonnegative.
///
/// # Errors
///
/// `InvalidInput` for an empty or nonfinite `point`, a point outside `bounds`, or a `gradient`
/// that is not finite or has another length.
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

/// Select the arithmetic of an inverse Hessian update.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InverseUpdateForm {
    /// Project the matrix from both sides with two dense products. This costs cubic work.
    #[default]
    Product,
    /// Expand the products into outer products. Tradeoff: quadratic work, but cancellation
    /// can destroy positive definiteness through rounding.
    RankTwo,
}

impl InverseUpdateForm {
    /// All arithmetic choices in declaration order.
    pub const ALL: [Self; 2] = [Self::Product, Self::RankTwo];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Product => "product",
            Self::RankTwo => "rank-two",
        }
    }

    /// Parse a choice name or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(InverseUpdateForm);

/// Name why an inverse BFGS update kept the input matrix.
///
/// The update checks, in order: no change, a nonfinite curvature, the curvature guard, and then
/// nonfinite update arithmetic.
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

    /// Return the reason that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["no-change", "curvature", "nonfinite"]) {
            Some("no-change") => Some(Self::NoChange),
            Some("curvature") => Some(Self::Curvature),
            Some("nonfinite") => Some(Self::Nonfinite),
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
/// The updated matrix satisfies the inverse secant condition `H_new y = step`. The output is the
/// owned next matrix and `true` when the update was applied; a skipped update returns an
/// unchanged copy. [`bfgs_inverse_update_with_record`] states the inputs, the skip rules, and the
/// errors, and also returns the skip reason.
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
/// Tradeoff: `include_terms = true` stores three `n x n` matrices and costs `O(n^2)` extra work.
///
/// The `f64::MIN_POSITIVE` guard makes a positive subnormal curvature a `Curvature` skip. An
/// overflowing curvature is `Nonfinite`, before the curvature test, because the overflow is an
/// arithmetic failure, not a curvature verdict.
///
/// # Errors
///
/// `InvalidInput` for an empty or mismatched dimension, a nonfinite input entry, an invalid
/// tolerance, or a matrix that is not symmetric within `1e-12 + 1e-8 * max(|H_ij|, |H_ji|)`.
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

/// Apply a guarded Davidon-Fletcher-Powell (DFP) inverse Hessian update.
///
/// `inverse` is a symmetric positive definite matrix `H`. Its dimension matches the length
/// of the design step `s` and gradient change `y`. Both forms require finite curvature
/// `s^T y > curvature_tolerance * |s| |y|` and finite positive model curvature `y^T H y`.
/// Returns the symmetric matrix and `true`. Failed guards or nonfinite results return an
/// unchanged copy and `false`.
///
/// # Errors
///
/// `InvalidInput` for mismatched dimensions or a negative or nonfinite tolerance.
///
/// # Examples
///
/// ```
/// use designopt_point::differentiation::{InverseUpdateForm, dfp_inverse_update};
/// use ndarray::{Array2, array};
/// let s = array![1., 1.];
/// let y = array![0., 1.];
/// let (h, applied) = dfp_inverse_update(
///     &Array2::eye(2), s.view(), y.view(), 1e-12, InverseUpdateForm::Product,
/// )?;
/// assert!(applied);
/// assert_eq!(h.dot(&y), s);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn dfp_inverse_update(
    inverse: &Array2<f64>,
    step: ArrayView1<'_, f64>,
    change: ArrayView1<'_, f64>,
    curvature_tolerance: f64,
    form: InverseUpdateForm,
) -> Result<(Array2<f64>, bool)> {
    let n = step.len();
    if change.len() != n || inverse.dim() != (n, n) {
        return Err(DesignOptError::InvalidInput(
            "inverse_hessian, step and gradient_change must have the same dimension".into(),
        ));
    }
    if !curvature_tolerance.is_finite() || curvature_tolerance < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "curvature_tolerance must be finite and nonnegative".into(),
        ));
    }
    let curvature = change.dot(&step);
    let scale = change.dot(&change).sqrt() * step.dot(&step).sqrt();
    let threshold = curvature_tolerance * scale;
    if !curvature.is_finite() || !threshold.is_finite() || curvature <= threshold {
        return Ok((inverse.clone(), false));
    }
    let v = inverse.dot(&change);
    let model_curvature = change.dot(&v);
    if !model_curvature.is_finite() || model_curvature <= 0.0 {
        return Ok((inverse.clone(), false));
    }
    // Remove the old response to y, then impose H_new y = s.
    let mut updated = match form {
        InverseUpdateForm::Product => {
            let projection = Array2::<f64>::eye(n)
                - Array2::from_shape_fn((n, n), |(i, j)| v[i] / model_curvature * change[j]);
            projection.dot(inverse).dot(&projection.t())
        }
        InverseUpdateForm::RankTwo => Array2::from_shape_fn((n, n), |(i, j)| {
            inverse[(i, j)] - v[i] / model_curvature * v[j]
        }),
    };
    for ((i, j), value) in updated.indexed_iter_mut() {
        *value += step[i] / curvature * step[j];
    }
    Ok(symmetric_inverse_update(inverse, updated))
}

/// Evaluate the BFGS projection explicitly when the solver requests the product form.
pub(crate) fn bfgs_product_update(
    inverse: &Array2<f64>,
    step: &Array1<f64>,
    change: &Array1<f64>,
    curvature_tolerance: f64,
) -> (Array2<f64>, bool) {
    let curvature = change.dot(step);
    let scale = change.dot(change).sqrt() * step.dot(step).sqrt();
    let threshold = curvature_tolerance * scale;
    if !curvature.is_finite() || !threshold.is_finite() || curvature <= threshold {
        return (inverse.clone(), false);
    }
    let rho = curvature.recip();
    let n = step.len();
    let projection =
        Array2::<f64>::eye(n) - Array2::from_shape_fn((n, n), |(i, j)| rho * (step[i] * change[j]));
    let mut updated = projection.dot(inverse).dot(&projection.t());
    for ((i, j), value) in updated.indexed_iter_mut() {
        *value += rho * (step[i] * step[j]);
    }
    symmetric_inverse_update(inverse, updated)
}

/// Halve both entries before adding so a finite pair cannot overflow.
fn symmetric_inverse_update(inverse: &Array2<f64>, updated: Array2<f64>) -> (Array2<f64>, bool) {
    let symmetric = Array2::from_shape_fn(updated.dim(), |(i, j)| {
        0.5 * updated[(i, j)] + 0.5 * updated[(j, i)]
    });
    if symmetric.iter().all(|value| value.is_finite()) {
        (symmetric, true)
    } else {
        (inverse.clone(), false)
    }
}

/// Explain a Powell-damped direct Broyden-Fletcher-Goldfarb-Shanno (BFGS) update.
#[derive(Clone, Copy, Debug, serde::Serialize)]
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
/// `hessian` (`B`) is a finite symmetric square matrix; `step` (`s`) and `change` (`y`) are finite
/// vectors of the same size. If `s^T y < 0.2 s^T B s`, the update mixes `y` with `B s` so the new
/// curvature is `0.2 s^T B s`. The output is the owned next matrix and its record. A zero step or a
/// nonpositive model curvature `s^T B s` skips the update and returns an unchanged copy.
///
/// # Errors
///
/// - `InvalidInput` for an empty or mismatched dimension, a nonfinite entry, or a matrix that is
///   not symmetric within `1e-8 * max(|B|)`.
/// - `Numerical` when the updated matrix is not finite. This is an arithmetic failure, not a skip.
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
/// The tolerance of coordinate `i` is ten spacings at the largest `|reference[.., i]|`; an empty
/// reference uses the spacing at zero. The step is negligible when every coordinate meets its own
/// tolerance, so a large coordinate cannot hide meaningful motion in a small coordinate. The output
/// is `(negligible, Euclidean step norm, per-coordinate tolerances)`.
///
/// # Errors
///
/// `InvalidInput` when `reference` has another column count than `step` has entries, or when an
/// entry is not finite.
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
    controls: DerivativeControls<'_>,
    analytic: &mut Option<&mut dyn Hessian>,
) -> Result<Option<RecordedDerivative<Array2<f64>>>> {
    let controls = HessianControls {
        derivative: controls,
        differences: HessianDifferences::ObjectiveFourProbe,
    };
    calculate_solver_hessian(
        objective, point, value, None, bounds, &controls, analytic, &mut None,
    )
}

/// Name the numerical Hessian controls of a Newton-type solver.
pub(crate) struct HessianControls<'a> {
    /// Step, step mode, optional general offsets, row cap, and record switch of the Hessian.
    pub(crate) derivative: DerivativeControls<'a>,
    /// Difference formula used when no Hessian callback is supplied.
    /// General offsets require `ObjectiveFourProbe`; the options validation checks this.
    pub(crate) differences: HessianDifferences,
}

/// Calculate a complete analytic or numerical Hessian. None indicates a denied objective row.
///
/// Inputs are the counted objective, a finite bounded point, its finite scalar value, the gradient
/// at that point when known, the bounds, the numerical controls, and the optional callbacks.
/// A Hessian callback takes precedence. Without it, `GradientDifferences` differences the gradient
/// callback around the supplied gradient. Otherwise general offsets run the core Hessian plan, or
/// the nominal objective sweep with the selected mixed formula runs. Return a finite symmetric
/// matrix, and count one completed Hessian. Only the objective sweeps keep a record, and only with
/// `retain_record`. `GradientDifferences` without a gradient callback or a known gradient returns
/// `InvalidInput`.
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
) -> Result<Option<RecordedDerivative<Array2<f64>>>> {
    let derivative = &controls.derivative;
    let result = if let Some(callback) = analytic.as_mut() {
        *objective.counts.analytic_hessian.get_or_insert(0) += 1;
        let mut scalar = CountedScalar::new(objective, point.len());
        let computed = callback.evaluate_with_objective(&mut scalar, point.view());
        if scalar.exhausted() {
            return Ok(None);
        }
        Some(RecordedDerivative {
            value: validated_hessian(computed?, point.len())?,
            record: None,
        })
    } else if let Some(offsets) = derivative.relative_points {
        general_objective_derivative(
            objective,
            point,
            value,
            bounds,
            derivative,
            offsets,
            DerivativeOrder::Hessian,
        )?
        .map(|record| RecordedDerivative {
            value: record
                .hessian
                .as_ref()
                .expect("a Hessian plan returns second derivatives")
                .index_axis(Axis(0), 0)
                .index_axis(Axis(0), 0)
                .to_owned(),
            record: derivative.retain_record.then_some(record),
        })
    } else {
        let stencils = prepare_stencils(
            point.view(),
            Some(bounds),
            derivative.step,
            derivative.typical_x,
            FirstDerivativeStencil::Central,
            derivative.use_relative_step_size,
        )?;
        if controls.differences == HessianDifferences::GradientDifferences {
            let (Some(callback), Some(center)) = (gradient_callback.as_mut(), gradient) else {
                return Err(DesignOptError::InvalidInput(
                    "GradientDifferences Hessians require a gradient callback".into(),
                ));
            };
            gradient_difference_hessian(objective, point, center, bounds, &stencils, *callback)?
                .map(|value| RecordedDerivative {
                    value,
                    record: None,
                })
        } else {
            second_order_sweep(
                objective,
                point,
                value,
                Some(bounds),
                &stencils,
                controls.differences,
                derivative,
            )?
            .map(|(_, h)| h)
        }
    };
    if result.is_some() {
        objective.counts.hessian += 1;
    }
    Ok(result)
}

/// Differentiate the counted objective at one design with general offsets of the core plan.
///
/// Inputs: the counted objective, the finite design, its known finite value (the base value of the
/// plan), the bounds, the controls, the offsets, and the order. Each chunk of rows is one counted
/// objective batch. Output: the core result, with the trace only under `retain_record`, or None
/// for a denied batch. The caller counts the completed derivative.
pub(crate) fn general_objective_derivative(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
    offsets: &Array1<f64>,
    order: DerivativeOrder,
) -> Result<Option<StencilDerivativeResult>> {
    general_stencil_derivative(
        point,
        Some(bounds),
        order,
        controls,
        offsets,
        Array1::from_elem(1, value),
        &mut |points| {
            Ok(objective
                .evaluate_batch(points)?
                .map(|values| values.insert_axis(Axis(1))))
        },
    )
}

/// Calculate a complete finite gradient. None indicates a denied objective probe.
///
/// An analytic callback takes precedence and keeps no record. Otherwise general offsets run the
/// core plan, or the selected nominal stencil differences the objective around the known center
/// value. A custom search can request a gradient before the scalar. Only a numerical gradient
/// then requires a center observation. Count one completed gradient.
pub(crate) fn calculate_gradient(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: impl Into<Option<f64>>,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
    stencil: FirstDerivativeStencil,
    analytic: &mut Option<&mut dyn Gradient>,
) -> Result<Option<RecordedDerivative<Array1<f64>>>> {
    let result = if let Some(callback) = analytic.as_mut() {
        evaluate_gradient_callback(objective, point.view(), *callback)?.map(|value| {
            RecordedDerivative {
                value,
                record: None,
            }
        })
    } else {
        let value = match value.into() {
            Some(value) => value,
            None => {
                let Some(center) = objective.evaluate(point.view())? else {
                    return Ok(None);
                };
                center
            }
        };
        if let Some(offsets) = controls.relative_points {
            general_objective_derivative(
                objective,
                point,
                value,
                bounds,
                controls,
                offsets,
                DerivativeOrder::Jacobian,
            )?
            .map(|record| RecordedDerivative {
                value: record.jacobian.iter().copied().collect(),
                record: controls.retain_record.then_some(record),
            })
        } else {
            let stencils = prepare_stencils(
                point.view(),
                Some(bounds),
                controls.step,
                controls.typical_x,
                stencil,
                controls.use_relative_step_size,
            )?;
            gradient_sweep(
                objective,
                point,
                value,
                Some(bounds),
                &stencils,
                controls,
                stencil,
            )?
        }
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
    /// Evaluated axial probe designs and their values, kept only for a record.
    probes: Option<(Array2<f64>, Array1<f64>)>,
    /// Central or one-sided gradient from the axial samples.
    pub(crate) gradient: Array1<f64>,
}

/// Evaluate the axial probes of a second-order sweep and count one gradient.
///
/// Inputs are a finite bounded point, its finite scalar value, and the nominal Hessian controls
/// (step, step mode, row cap, and record switch; the offsets are None). Return the gradient with
/// the stored samples, or None when a batch was denied.
/// The gradient and diagonal use the same arithmetic as `finite_difference_gradient_and_hessian`.
/// A nonfinite gradient entry returns `Numerical`.
pub(crate) fn calculate_axial_stage(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
) -> Result<Option<AxialStage>> {
    let stencils = prepare_stencils(
        point.view(),
        Some(bounds),
        controls.step,
        controls.typical_x,
        FirstDerivativeStencil::Central,
        controls.use_relative_step_size,
    )?;
    let (probes, indices) = axial_probes(point, &stencils);
    let Some((designs, values)) = evaluate_probes(
        objective,
        point,
        Some(bounds),
        &stencils,
        &probes,
        controls.evaluation_batch_size,
    )?
    else {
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
        probes: controls.retain_record.then_some((designs, values)),
        gradient,
    }))
}

/// Evaluate the mixed probes of an axial stage and count one Hessian.
///
/// Inputs are the counted objective, the design of the stage, its bounds, the stage, the mixed
/// formula, and the controls of the stage. Return the complete finite symmetric Hessian, or None
/// when a batch was denied. With a record, it holds the axial probes, then the mixed probes, the
/// axial gradient, and the Hessian.
/// The matrix equals the one that a single complete sweep with the same formula returns.
/// `GradientDifferences` is not an objective formula and returns `InvalidInput`.
pub(crate) fn complete_axial_hessian(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    bounds: &PointBounds,
    stage: AxialStage,
    differences: HessianDifferences,
    controls: &DerivativeControls<'_>,
) -> Result<Option<RecordedDerivative<Array2<f64>>>> {
    if differences == HessianDifferences::GradientDifferences {
        return Err(DesignOptError::InvalidInput(
            "an axial stage completes only an objective Hessian formula".into(),
        ));
    }
    let probes = mixed_probes(point, &stage.stencils, differences);
    let Some((designs, values)) = evaluate_probes(
        objective,
        point,
        Some(bounds),
        &stage.stencils,
        &probes,
        controls.evaluation_batch_size,
    )?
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
    let record = match stage.probes {
        Some((axial_designs, axial_values)) => Some(hessian_record(
            point,
            &stage.stencils,
            controls,
            [axial_designs, designs],
            [axial_values, values],
            &stage.gradient,
            &hessian,
        )?),
        None => None,
    };
    Ok(Some(RecordedDerivative {
        value: hessian,
        record,
    }))
}

/// Build the record of a nominal Hessian sweep from its probe stages, in evaluation order.
///
/// Inputs: the design, its stencils, the controls, the probe designs and values of each stage,
/// the axial gradient, and the Hessian. Output: a record with the gradient as `jacobian`
/// (shape `(1, 1, n)`) and the Hessian as `hessian` (shape `(1, 1, n, n)`).
fn hessian_record<const STAGES: usize>(
    point: &Array1<f64>,
    stencils: &[Stencil],
    controls: &DerivativeControls<'_>,
    designs: [Array2<f64>; STAGES],
    values: [Array1<f64>; STAGES],
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
) -> Result<StencilDerivativeResult> {
    let design_views: Vec<_> = designs.iter().map(|design| design.view()).collect();
    let value_views: Vec<_> = values.iter().map(|value| value.view()).collect();
    let n = point.len();
    nominal_record(
        point,
        stencils,
        controls,
        FirstDerivativeStencil::Central,
        ndarray::concatenate(Axis(0), &design_views).expect("probe stages share their width"),
        ndarray::concatenate(Axis(0), &value_views)
            .expect("probe values are vectors")
            .insert_axis(Axis(1)),
        gradient
            .clone()
            .into_shape_with_order((1, 1, n))
            .expect("one sample and one output"),
        Some(
            hessian
                .clone()
                .into_shape_with_order((1, 1, n, n))
                .expect("one sample and one output"),
        ),
    )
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

/// Admit the planned probe rows as one objective batch, or as chunks of at most `batch` rows.
/// An empty plan invokes nothing.
/// Return the probe designs and one value per probe row, or None when a batch was denied.
fn evaluate_probes(
    calls: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    bounds: Option<&PointBounds>,
    stencils: &[Stencil],
    probes: &[NumericalProbe],
    batch: Option<usize>,
) -> Result<Option<(Array2<f64>, Array1<f64>)>> {
    let designs = probe_matrix(point, bounds, stencils, probes);
    if probes.is_empty() {
        return Ok(Some((designs, Array1::zeros(0))));
    }
    let values = evaluate_in_chunks(designs.view(), batch, &mut |rows| {
        Ok(calls
            .evaluate_batch(rows)?
            .map(|values| values.insert_axis(Axis(1))))
    })?;
    Ok(values.map(|values| (designs, values.column(0).to_owned())))
}

/// Sum nominal first-derivative differences, then divide by the coordinate step.
/// Admit each probe batch before its first callback. With `retain_record`, also return the record.
fn gradient_sweep(
    calls: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    center: f64,
    bounds: Option<&PointBounds>,
    stencils: &[Stencil],
    controls: &DerivativeControls<'_>,
    kind: FirstDerivativeStencil,
) -> Result<Option<RecordedDerivative<Array1<f64>>>> {
    let probes = first_derivative_probes(point, stencils);
    let Some((designs, values)) = evaluate_probes(
        calls,
        point,
        bounds,
        stencils,
        &probes,
        controls.evaluation_batch_size,
    )?
    else {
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
    let record = if controls.retain_record {
        let n = point.len();
        Some(nominal_record(
            point,
            stencils,
            controls,
            kind,
            designs,
            values.insert_axis(Axis(1)),
            gradient
                .clone()
                .into_shape_with_order((1, 1, n))
                .expect("one sample and one output"),
            None,
        )?)
    } else {
        None
    };
    Ok(Some(RecordedDerivative {
        value: gradient,
        record,
    }))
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
    controls: &DerivativeControls<'_>,
) -> Result<Option<GradientAndHessian>> {
    let (mut probes, indices) = axial_probes(point, stencils);
    let axial_count = probes.len();
    probes.extend(mixed_probes(point, stencils, differences));
    let Some((designs, values)) = evaluate_probes(
        calls,
        point,
        bounds,
        stencils,
        &probes,
        controls.evaluation_batch_size,
    )?
    else {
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
    let record = if controls.retain_record {
        Some(hessian_record(
            point,
            stencils,
            controls,
            [designs],
            [values],
            &gradient,
            &hessian,
        )?)
    } else {
        None
    };
    Ok(Some((
        gradient,
        RecordedDerivative {
            value: hessian,
            record,
        },
    )))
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
    /// Return the response. An empty vector is valid for general numerical differentiation.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>>;

    /// Evaluate response rows for a complete finite design matrix.
    ///
    /// The default implementation calls [`VectorFunction::evaluate`] once per row. An
    /// implementation can check or evaluate the complete batch at once.
    ///
    /// # Errors
    ///
    /// The default returns `Evaluation` when a response is not finite or changes width, and
    /// passes through the errors of `evaluate`.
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
/// Inputs follow [`finite_difference_gradient`]; `value_at_point` is the known response at
/// `point`, and the center rule is the same. Without a known center, the response width comes
/// from the probe rows. The output has one row per response and one column per design variable,
/// with zero columns for fixed coordinates.
///
/// # Errors
///
/// The errors of [`finite_difference_gradient`], except that a nonfinite `value_at_point` is an
/// `Evaluation` error, and `Evaluation` when a response is not finite or changes width.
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
        &DerivativeControls::nominal(relative_step, typical_x),
        value_at_point,
        FirstDerivativeStencil::Central,
    )
    .map(|jacobian| jacobian.value)
}

/// Approximate a vector Jacobian with the selected first-derivative stencil or general offsets.
///
/// Inputs follow `finite_difference_jacobian`, with the solver controls and the stencil choice.
/// Without a known center, central probes give the center zero weight, so the sum uses the probe
/// responses directly. One-sided and forward stencils evaluate the center first.
/// General offsets require the known center, which is the base value of the core plan.
/// Probe rows go to `evaluate_batch` in one call, or in chunks of `evaluation_batch_size` rows.
/// With `retain_record`, the output also holds the record of the evaluated probes.
pub(crate) fn jacobian_sweep(
    function: &mut dyn VectorFunction,
    point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    controls: &DerivativeControls<'_>,
    value_at_point: Option<ArrayView1<'_, f64>>,
    kind: FirstDerivativeStencil,
) -> Result<RecordedDerivative<Array2<f64>>> {
    if let Some(offsets) = controls.relative_points {
        let Some(center) = value_at_point else {
            return Err(DesignOptError::InvalidInput(
                "general Jacobian stencils require the known center response".into(),
            ));
        };
        if center.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "vector center must be finite".into(),
            ));
        }
        let record = general_stencil_derivative(
            &point.to_owned(),
            bounds,
            DerivativeOrder::Jacobian,
            controls,
            offsets,
            center.to_owned(),
            &mut |rows| function.evaluate_batch(rows).map(Some),
        )?
        .expect("vector functions report denial as an error");
        let (_, outputs, n) = record.jacobian.dim();
        return Ok(RecordedDerivative {
            value: record
                .jacobian
                .clone()
                .into_shape_with_order((outputs, n))
                .expect("one sample"),
            record: controls.retain_record.then_some(record),
        });
    }
    let stencils = prepare_stencils(
        point,
        bounds,
        controls.step,
        controls.typical_x,
        kind,
        controls.use_relative_step_size,
    )?;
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
    let designs = probe_matrix(&point, bounds, &stencils, &probes);
    let values = if probes.is_empty() {
        None
    } else {
        evaluate_in_chunks(
            designs.view(),
            controls.evaluation_batch_size,
            &mut |rows| function.evaluate_batch(rows).map(Some),
        )?
    };
    let width = center.as_ref().map_or_else(
        || values.as_ref().map_or(0, |values| values.ncols()),
        |center| center.len(),
    );
    let mut matrix = Array2::<f64>::zeros((width, point.len()));
    if let Some(values) = &values {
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
    let record = if controls.retain_record {
        // The evaluated rows in call order: the center first when the sweep evaluated it.
        let (rows, outputs) = match (&center, value_at_point) {
            (Some(center), None) => {
                let mut rows = Array2::zeros((designs.nrows() + 1, point.len()));
                rows.row_mut(0).assign(&point);
                rows.slice_axis_mut(Axis(0), Slice::from(1..))
                    .assign(&designs);
                let mut outputs = Array2::zeros((designs.nrows() + 1, width));
                outputs.row_mut(0).assign(center);
                if let Some(values) = &values {
                    outputs
                        .slice_axis_mut(Axis(0), Slice::from(1..))
                        .assign(values);
                }
                (rows, outputs)
            }
            _ => (
                designs,
                values.clone().unwrap_or_else(|| Array2::zeros((0, width))),
            ),
        };
        Some(nominal_record(
            &point,
            &stencils,
            controls,
            kind,
            rows,
            outputs,
            matrix
                .clone()
                .into_shape_with_order((1, width, point.len()))
                .expect("one sample"),
            None,
        )?)
    } else {
        None
    };
    Ok(RecordedDerivative {
        value: matrix,
        record,
    })
}
