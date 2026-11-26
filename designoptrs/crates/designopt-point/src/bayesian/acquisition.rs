//! Improvement acquisitions, the per-start acquisition search record, and the default search.
//!
//! Behavior: expected improvement (EI) and probability of improvement (PI) score designs from the
//! latent prediction of a surrogate. One acquisition search per trial start minimizes the negative
//! acquisition and returns an `AcquisitionOptimizerOutput`. The default search is the native
//! sequential quadratic programming (SQP) method of this crate.
//!
//! Theory: EI averages the positive improvement over the Gaussian predicted-value distribution;
//! PI is the probability of beating the improvement target. Latent uncertainty excludes the
//! observation noise, because a new evaluation can improve only the underlying function.
//!
//! `FeasibilityModel` gives the probability of feasibility (PF) of modeled feasibility from one model
//! per inequality column.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;
use std::rc::Rc;

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2};

use super::gaussian_process::{GaussianProcessPrediction, SurrogateModel, UncertaintyKind};
use crate::PointBounds;
use crate::constrained::{
    ConstrainedOptions, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    SequentialOptions, sequential_quadratic_programming,
};

/// Return the latent prediction of `model` at `points` and check one value per query row.
///
/// Errors: the model error, or `Evaluation` when the prediction holds another number of values.
fn latent_prediction(
    points: ArrayView2<'_, f64>,
    model: &dyn SurrogateModel,
) -> Result<GaussianProcessPrediction> {
    let prediction = model.predict(points, UncertaintyKind::Latent)?;
    if prediction.mean().len() != points.nrows() {
        return Err(DesignOptError::Evaluation(
            "surrogate model prediction must hold one value per query row".into(),
        ));
    }
    Ok(prediction)
}

/// Return the standard normal distribution function `Phi(z) = 0.5 erfc(-z / sqrt(2))`.
///
/// `erfc` keeps full relative accuracy in both tails, so no cancellation from `1 - Phi(-z)`
/// occurs. Every real value is valid; `z = -inf` gives 0 and `z = +inf` gives 1.
fn standard_normal_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z / std::f64::consts::SQRT_2)
}

/// Give the probability of feasibility from one model per inequality constraint column.
///
/// Behavior: the record bundles the inequality models that modeled feasibility fits at the start of an
/// iteration (`BayesianOptions::modeled_feasibility`) and their column tolerances. `probability` returns
/// the probability of feasibility `PF` of design rows, in `[0, 1]`. The solver computes `PF` only through
/// this record, so the acquisition search, the iteration record (`BayesianIteration::predicted_feasibility`),
/// and the progress frames use one formula.
///
/// Theory: for column `j` with latent mean `mu_j(x)`, latent deviation `sigma_j(x)`, and tolerance `t_j`, the
/// column probability is `Phi((t_j - mu_j) / sigma_j)`, with the standard normal distribution function
/// `Phi`. A zero deviation gives the indicator `mu_j <= t_j`. `PF` is the product of the column
/// probabilities, which assumes conditionally independent columns; correlated constraints make the product
/// too small or too large. The probability guides a search; it does not certify feasibility.
/// DesignOptPy `FeasibilityModel` has the same fields and rule.
#[derive(Clone)]
pub struct FeasibilityModel {
    /// One fitted model per inequality column, in column order; at least one. The models are shared, not
    /// copied.
    pub inequality_models: Vec<Rc<dyn SurrogateModel>>,
    /// Finite nonnegative acceptance tolerance of each column, one per model: a column residual `r` is
    /// feasible when `r <= tolerance`.
    pub tolerances: Array1<f64>,
}

impl FeasibilityModel {
    /// Check and own the models and their tolerances.
    ///
    /// Inputs: one model per inequality column and one tolerance per model. Output: the record.
    /// Errors (`InvalidInput`): `"FeasibilityModel needs at least one inequality model"` without a model;
    /// `"tolerances must hold one finite nonnegative value per inequality model"` for another tolerance count,
    /// a nonfinite tolerance, or a negative tolerance.
    pub fn new(
        inequality_models: Vec<Rc<dyn SurrogateModel>>,
        tolerances: Array1<f64>,
    ) -> Result<Self> {
        if inequality_models.is_empty() {
            return Err(DesignOptError::InvalidInput(
                "FeasibilityModel needs at least one inequality model".into(),
            ));
        }
        if tolerances.len() != inequality_models.len()
            || tolerances
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "tolerances must hold one finite nonnegative value per inequality model".into(),
            ));
        }
        Ok(Self {
            inequality_models,
            tolerances,
        })
    }

    /// Return the probability of feasibility of each design row.
    ///
    /// Input: design rows `(n, d)`. Output: `PF` of each row, shape `(n,)`, values in `[0, 1]`: the product
    /// over the columns of `Phi((t_j - mu_j) / sigma_j)` with the latent prediction of each column model, and
    /// the indicator `mu_j <= t_j` for a zero deviation.
    /// Errors: a model error, or `Evaluation("feasibility models must predict one finite mean and one finite
    /// nonnegative deviation per row")` for a prediction of another length. A `GaussianProcessPrediction`
    /// already holds finite means and finite nonnegative deviations.
    pub fn probability(&self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let mut probability = Array1::ones(points.nrows());
        for (model, &tolerance) in self.inequality_models.iter().zip(&self.tolerances) {
            let prediction = model.predict(points, UncertaintyKind::Latent)?;
            if prediction.mean().len() != points.nrows()
                || prediction.standard_deviation().len() != points.nrows()
            {
                return Err(DesignOptError::Evaluation(
                    "feasibility models must predict one finite mean and one finite nonnegative deviation per row"
                        .into(),
                ));
            }
            for ((value, &mean), &deviation) in probability
                .iter_mut()
                .zip(prediction.mean())
                .zip(prediction.standard_deviation())
            {
                // A zero deviation leaves no uncertainty: the column is feasible exactly when its mean
                // meets the tolerance.
                *value *= if deviation > 0.0 {
                    standard_normal_cdf((tolerance - mean) / deviation)
                } else if mean <= tolerance {
                    1.0
                } else {
                    0.0
                };
            }
        }
        Ok(probability)
    }
}

impl fmt::Debug for FeasibilityModel {
    /// Format the model count and the tolerances without the models, which need not implement `Debug`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FeasibilityModel")
            .field("inequality_models", &self.inequality_models.len())
            .field("tolerances", &self.tolerances)
            .finish()
    }
}

/// Return the standard normal density `phi(z) = exp(-z^2 / 2) / sqrt(2 pi)`.
///
/// For `|z|` above about 38.6 the density underflows to zero, which is also the correct limit.
fn standard_normal_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Return expected improvement (EI) for minimization at each query row.
///
/// # Inputs and outputs
///
/// `points` holds one design per row, `model` predicts them with latent uncertainty,
/// `current_best` is the improvement reference (the incumbent objective), and `exploration` is
/// the improvement-target offset (the solver requires it finite and nonnegative). The output holds
/// one nonnegative score per row in objective units.
///
/// # Algorithm
///
/// With the improvement `I = current_best - mean - exploration` and the latent deviation `s`:
/// `EI = max(I Phi(I / s) + s phi(I / s), 0)` for `s > 0`, and `EI = max(I, 0)` for `s = 0`. A
/// tiny deviation gives `z = +-inf`; then `Phi` is 0 or 1 and `phi` is 0, so the formula reaches
/// the deterministic limit without NaN. No absolute cutoff in objective units is used, because
/// such a cutoff would depend on the objective scale.
///
/// The clamp at zero is exact. For `z = I / s` below about -37, the two terms are subnormal
/// numbers of almost equal size and opposite sign, and the exact value is smaller than their
/// rounding error: at `z = -38.4` their sum is `-1.24e-322`. The true value is nonnegative, so
/// only a result below the rounding error of the two terms changes, and it becomes zero. A NaN
/// score stays NaN, so the solver check still reports it. The expected improvement of
/// `designopt_surrogate::expected_improvement` uses the same clamp.
///
/// # Errors
///
/// The model error, or `Evaluation` when the prediction does not hold one value per row.
pub fn expected_improvement(
    points: ArrayView2<'_, f64>,
    model: &dyn SurrogateModel,
    current_best: f64,
    exploration: f64,
) -> Result<Array1<f64>> {
    let prediction = latent_prediction(points, model)?;
    Ok(Array1::from_iter(
        prediction
            .mean()
            .iter()
            .zip(prediction.standard_deviation())
            .map(|(&mean, &deviation)| {
                let improvement = current_best - mean - exploration;
                if deviation > 0.0 {
                    let z = improvement / deviation;
                    let value =
                        improvement * standard_normal_cdf(z) + deviation * standard_normal_pdf(z);
                    // The exact value is nonnegative; this removes a negative rounding residue of
                    // the far tail. `f64::max` would also turn NaN into zero.
                    if value < 0.0 { 0.0 } else { value }
                } else {
                    improvement.max(0.0)
                }
            }),
    ))
}

/// Return probability of improvement (PI) for minimization at each query row.
///
/// Inputs and outputs follow `expected_improvement`; each score lies in `[0, 1]`.
/// With `I = current_best - mean - exploration` and the latent deviation `s`:
/// `PI = Phi(I / s)` for `s > 0`. For `s = 0`, `PI = 1` when `I > 0` and 0 otherwise.
/// A tiny deviation gives `Phi(+-inf)`, the deterministic limit. Zero improvement gives one half.
/// Errors: the model error, or `Evaluation` when the prediction does not hold one value per row.
pub fn probability_of_improvement(
    points: ArrayView2<'_, f64>,
    model: &dyn SurrogateModel,
    current_best: f64,
    exploration: f64,
) -> Result<Array1<f64>> {
    let prediction = latent_prediction(points, model)?;
    Ok(Array1::from_iter(
        prediction
            .mean()
            .iter()
            .zip(prediction.standard_deviation())
            .map(|(&mean, &deviation)| {
                let improvement = current_best - mean - exploration;
                if deviation > 0.0 {
                    standard_normal_cdf(improvement / deviation)
                } else if improvement > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }),
    ))
}

/// Store the evidence of one acquisition search from one trial start.
///
/// # Behavior
///
/// The record holds the design that the acquisition optimizer returned for one trial start and
/// the evidence that the optimizer reported about its search. `None` marks evidence that the
/// optimizer did not report; a design-only optimizer (`design_only`) reports none. The default
/// SQP search reports every field. A custom `acquisition_optimizer` returns this record.
///
/// # Theory
///
/// Convergence of this local search is separate from the acquisition score that the solver
/// stores. The solver clips `design` to the bounds and scores the clipped candidate again, so
/// `BayesianIteration::predicted_improvement` can differ from `-negative_acquisition` when the
/// optimizer left the bounds. Missing evidence stays unavailable: it is never converted into
/// convergence or zero work.
#[derive(Clone, Debug, PartialEq)]
pub struct AcquisitionOptimizerOutput {
    /// The optimizer's design before clipping; the solver requires one finite value per variable.
    pub design: Array1<f64>,
    /// Finite value of the minimized negative acquisition at `design`, or `None` when not reported.
    pub negative_acquisition: Option<f64>,
    /// The optimizer's own convergence report, or `None` when not reported. For the default SQP
    /// it includes constraint satisfaction at the SQP tolerance.
    pub converged: Option<bool>,
    /// The optimizer's termination text, or `None` when not reported. The default SQP reports the
    /// status name (`OptimizationStatus::as_str`).
    pub termination: Option<String>,
    /// Number of optimizer iterations, or `None` when not reported.
    pub iterations: Option<usize>,
    /// Number of negative-acquisition calls made by the optimizer, or `None` when not reported.
    pub acquisition_evaluations: Option<usize>,
}

impl AcquisitionOptimizerOutput {
    /// Return a record of `design` without evidence: every evidence field is `None`.
    pub fn design_only(design: Array1<f64>) -> Self {
        Self {
            design,
            negative_acquisition: None,
            converged: None,
            termination: None,
            iterations: None,
            acquisition_evaluations: None,
        }
    }

    /// Check the record when a caller builds it directly.
    ///
    /// Errors: `InvalidInput("design must be a finite design vector")` for an empty or nonfinite
    /// design, and `InvalidInput("negative_acquisition must be finite when supplied")` for a
    /// nonfinite reported value. The solver checks the design length separately and returns
    /// `Evaluation` for an invalid record from a callback.
    pub fn validate(&self) -> Result<()> {
        if self.design.is_empty() || self.design.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "design must be a finite design vector".into(),
            ));
        }
        if self
            .negative_acquisition
            .is_some_and(|value| !value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "negative_acquisition must be finite when supplied".into(),
            ));
        }
        Ok(())
    }
}

/// Describe one acquisition search: the scalar to minimize, its start, the box, and constraints.
///
/// Constraint residuals use the DesignOpt signs: inequalities `c <= 0` and equalities `h = 0`.
/// In direct mode (the default) each `constraints` call evaluates the problem's constraint
/// callback for one design and reserves one constraint row of the run budget first. A denied row
/// returns an error and ends the run with `MaxEvaluations`. In surrogate mode each call returns
/// the predicted means of the constraint models and uses no budget row.
pub struct AcquisitionProblem<'a> {
    /// Negative acquisition at one design; minimize it. The solver checks each score later.
    pub negative_acquisition: &'a mut dyn FnMut(ArrayView1<'_, f64>) -> Result<f64>,
    /// Trial start, a finite design inside `bounds`.
    pub start: ArrayView1<'a, f64>,
    /// Finite design box. The solver clips the returned design to it.
    pub bounds: &'a DesignBox,
    /// Residuals at one design, or `None` when the problem has no constraint residual.
    #[allow(
        clippy::type_complexity,
        reason = "The spelled-out closure type shows the residual contract at the field."
    )]
    pub constraints: Option<&'a mut dyn FnMut(ArrayView1<'_, f64>) -> Result<ConstraintResiduals>>,
    /// Feasibility tolerances of the run, `Some` exactly when `constraints` is `Some`: the uniform
    /// `constraint_tolerance` when that option is set, else the tolerances of the problem's
    /// constraints. An optimizer can build `NonlinearConstraints` from them without other state.
    pub constraint_tolerances: Option<&'a ConstraintTolerances>,
}

/// Minimize the negative acquisition from one start with the native SQP method.
///
/// Inputs: the acquisition problem and the positive iteration limit
/// (`BayesianOptions::acquisition_max_iterations`). Output: the SQP endpoint with its evidence:
/// `design = point`, `negative_acquisition` (only when finite), `converged`, `termination =
/// status.as_str()`, `iterations = n_iterations`, and `acquisition_evaluations =
/// counts.objective`. The native SQP always reports these four, so they are `Some`.
/// Constraints use `NonlinearConstraints::new` with the run tolerances; without constraints a
/// bound-only channel returns two empty residual vectors and uses no run budget row.
/// Errors: the SQP error, including a constraint or acquisition callback error.
///
/// This is the native analog of SciPy SLSQP (sequential least squares programming), the default
/// of DesignOptPy: both are gradient-based constrained local solvers. It does not reproduce SLSQP
/// trajectories, and seeded runs differ from DesignOptPy anyway (ChaCha8 is not NumPy).
pub(super) fn sequential_quadratic_search(
    problem: &mut AcquisitionProblem<'_>,
    max_iterations: usize,
) -> Result<AcquisitionOptimizerOutput> {
    let bounds = PointBounds::new(
        problem.bounds.lower().clone(),
        problem.bounds.upper().clone(),
    )?;
    let options = SequentialOptions {
        common: ConstrainedOptions {
            max_iterations,
            retain_history: false,
            ..ConstrainedOptions::default()
        },
        ..SequentialOptions::default()
    };
    let negative_acquisition = &mut *problem.negative_acquisition;
    let mut objective = |point: ArrayView1<'_, f64>| negative_acquisition(point);
    let result = match (
        problem.constraints.as_deref_mut(),
        problem.constraint_tolerances,
    ) {
        (Some(residuals), Some(tolerances)) => {
            let mut callback = |point: ArrayView1<'_, f64>| residuals(point);
            let mut constraints = NonlinearConstraints::new(&mut callback, tolerances.clone())?;
            sequential_quadratic_programming(
                &mut objective,
                problem.start,
                &bounds,
                &mut constraints,
                &options,
                None,
            )?
        }
        _ => {
            let mut empty = |_: ArrayView1<'_, f64>| {
                ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0))
            };
            let mut constraints = NonlinearConstraints::bound_only(&mut empty);
            sequential_quadratic_programming(
                &mut objective,
                problem.start,
                &bounds,
                &mut constraints,
                &options,
                None,
            )?
        }
    };
    Ok(AcquisitionOptimizerOutput {
        design: result.point,
        negative_acquisition: result.objective_value.filter(|value| value.is_finite()),
        converged: Some(result.converged),
        termination: Some(result.status.as_str().to_owned()),
        iterations: Some(result.n_iterations),
        acquisition_evaluations: Some(result.counts.objective),
    })
}
