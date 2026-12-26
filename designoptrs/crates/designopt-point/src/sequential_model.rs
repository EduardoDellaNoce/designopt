//! Observations shared by the sequential scalar searches.
//!
//! The initial batch uses supplied designs first. Each subsequent model ranks proposals,
//! but only an observed merit can replace the incumbent. Its measured residuals stay with it.
//! Nonfinite rejections use the same budget as other rows and never enter the training set.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result, sample_box};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::constrained::ConstraintResiduals;
use crate::population::{IntegerDomain, IntegerProjection};
use crate::workflow::PointProblem;
use crate::{
    EvaluationCounts, EvaluationOptions, ObjectiveEvaluator, ObservationWitness,
    OptimizationStatus, QualificationEvidence, qualify_result,
};

/// Best observed merit and the data available to a sequential model.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SequentialModelResult<I> {
    /// Best observed design. The first proposed row if the budget denied every observation.
    pub point: Array1<f64>,
    /// Merit of the returned design, absent before the first observation.
    pub objective_value: Option<f64>,
    /// First proposed design after projection.
    pub initial_point: Array1<f64>,
    /// Merit of the first design, absent if its evaluation was denied.
    pub initial_objective_value: Option<f64>,
    /// Residuals from the accepted observation, absent without constraints or observations.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Rows with finite merits, including repeats, in evaluation order.
    pub observed_points: Array2<f64>,
    /// One finite merit per row of `observed_points`.
    pub observed_values: Array1<f64>,
    /// Verified termination reason. A budget stop makes no optimality claim.
    pub status: OptimizationStatus,
    /// Termination reason before feasibility qualification.
    pub solver_status: OptimizationStatus,
    /// Whether the solver certified a feasible solution. These searches give no certificate.
    pub success: bool,
    /// Whether a row or iteration limit stopped the search.
    pub budget_exhausted: bool,
    /// Feasibility at the returned observation, unknown if no evaluation was possible.
    pub feasible: Option<bool>,
    /// Largest violation at that observation, absent without one.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stop.
    pub message: String,
    /// Completed trials after initialization, independent of history retention.
    pub n_iterations: usize,
    /// Callback work. Each fit attempt counts as a subproblem.
    pub counts: EvaluationCounts,
    /// Number of model fits attempted, including unavailable models.
    pub model_fits: usize,
    /// Candidate rows scored during trial selection.
    pub acquisition_rows: usize,
    /// Seconds since initialization began.
    pub elapsed_seconds: f64,
    /// Retained trial records in iteration order.
    pub history: Vec<I>,
    /// Generator before sampling the first design.
    pub initial_rng_state: ChaCha8Rng,
}

/// Reject a matrix whose storage cannot be addressed on this platform.
pub(crate) fn validate_batch(name: &str, rows: usize, columns: usize) -> Result<()> {
    if std::alloc::Layout::array::<f64>(rows.saturating_mul(columns)).is_err() {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} is too large for {columns} columns"
        )));
    }
    Ok(())
}

/// A scalar objective supplies no vector to reduce.
pub(crate) fn validate_evaluation(evaluation: &EvaluationOptions) -> Result<()> {
    evaluation.validate()?;
    if evaluation.scalarizer.is_some() {
        return Err(DesignOptError::InvalidInput(
            "sequential search takes a scalar objective and cannot use a scalarizer".into(),
        ));
    }
    Ok(())
}

pub(crate) struct SequentialSearch {
    pub(crate) bounds: DesignBox,
    pub(crate) domain: IntegerDomain,
    pub(crate) points: Array2<f64>,
    pub(crate) values: Array1<f64>,
    pub(crate) point: Array1<f64>,
    pub(crate) value: f64,
    pub(crate) rng: ChaCha8Rng,
    pub(crate) remaining: usize,
    pub(crate) status: Option<OptimizationStatus>,
    initial_rng_state: ChaCha8Rng,
    initial_point: Array1<f64>,
    initial_value: Option<f64>,
    constraints: Option<ConstraintResiduals>,
    evaluation: EvaluationOptions,
    work: EvaluationCounts,
    started: Instant,
}

impl SequentialSearch {
    pub(crate) fn new(
        problem: &mut PointProblem<'_, '_>,
        initial_evaluations: usize,
        max_evaluations: usize,
        seed: u64,
        evaluation: &EvaluationOptions,
    ) -> Result<Self> {
        let started = Instant::now();
        validate_evaluation(evaluation)?;
        let bounds = problem.bounds.finite_box()?;
        let d = bounds.dimension();
        if problem.bounds.lengths().iter().any(|w| !w.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "model search requires finite box widths".into(),
            ));
        }
        let supplied = &problem.initial_design;
        if initial_evaluations == 0
            || supplied.ncols() != d
            || supplied.nrows() > initial_evaluations
            || supplied.iter().any(|x| !x.is_finite())
        {
            return Err(DesignOptError::InvalidInput("initial_design must contain finite rows matching the dimension and fit the initial batch".into()));
        }
        let domain = IntegerDomain::from_parts(
            &bounds,
            &problem.integer_variables,
            IntegerProjection::TiesToEven,
        )?;
        // Each design must fit both its objective and its constraint callback.
        let row_cost = 1 + usize::from(problem.constraints.is_some());
        let remaining =
            max_evaluations.min(problem.evaluation_budget.total.unwrap_or(usize::MAX)) / row_cost;
        let initial_rng_state = ChaCha8Rng::seed_from_u64(seed);
        let mut rng = initial_rng_state.clone();
        let size = initial_evaluations.min(remaining).max(1);
        validate_batch("initial batch", size, d)?;
        let given = size.min(supplied.nrows());
        let samples = sample_box(&bounds, size - given, &mut rng)?;
        let mut initial = Array2::zeros((size, d));
        for (mut dest, row) in initial.rows_mut().into_iter().zip(
            supplied
                .rows()
                .into_iter()
                .take(given)
                .chain(samples.rows()),
        ) {
            dest.assign(&domain.project(row, &bounds)?);
        }
        let point = initial.row(0).to_owned();
        let mut search = Self {
            bounds,
            domain,
            points: Array2::zeros((0, d)),
            values: Array1::zeros(0),
            initial_point: point.clone(),
            point,
            value: f64::NAN,
            rng,
            remaining,
            status: None,
            initial_rng_state,
            initial_value: None,
            constraints: None,
            evaluation: evaluation.clone(),
            work: EvaluationCounts::default(),
            started,
        };
        if remaining == 0 {
            search.status = Some(OptimizationStatus::MaxEvaluations);
        } else {
            search.initial_value = Some(search.evaluate(problem, initial.view())?);
            if search.values.is_empty() && search.status.is_none() {
                search.status = Some(OptimizationStatus::NoFiniteCandidate);
            }
        }
        Ok(search)
    }

    /// Evaluate one affordable batch and return the first merit, even if it is infinite.
    fn evaluate(
        &mut self,
        problem: &mut PointProblem<'_, '_>,
        rows: ArrayView2<'_, f64>,
    ) -> Result<f64> {
        debug_assert!((1..=self.remaining).contains(&rows.nrows()));
        let constrained = problem.constraints.is_some();
        let mut evaluator = ObjectiveEvaluator::new(
            problem.objective,
            problem.constraints.as_deref_mut(),
            self.evaluation.clone(),
        )?;
        let (values, residuals) = evaluator.values_and_constraints(rows)?;
        let used = evaluator.counts();
        self.work.objective += used.objective;
        self.work.objective_batches += used.objective_batches;
        self.work.constraints += used.constraints;
        self.work.constraint_batches += used.constraint_batches;
        for ((row, &value), residual) in rows.rows().into_iter().zip(&values).zip(residuals) {
            if self.value.is_nan() || value < self.value {
                self.value = value;
                self.point.assign(&row);
                self.constraints = constrained.then_some(residual);
            }
            if value.is_finite() {
                self.points
                    .push_row(row)
                    .expect("validated observation dimension");
                self.values
                    .push(Axis(0), ndarray::arr0(value).view())
                    .expect("one scalar merit");
            }
        }
        self.remaining -= rows.nrows();
        if self.remaining == 0 {
            self.status = Some(OptimizationStatus::MaxEvaluations);
        }
        Ok(values[0])
    }

    pub(crate) fn observe(
        &mut self,
        problem: &mut PointProblem<'_, '_>,
        trial: ArrayView1<'_, f64>,
    ) -> Result<f64> {
        if self.remaining == 0 || !self.domain.contains(trial, &self.bounds) {
            return Err(DesignOptError::Numerical(
                "trial requires an affordable design inside the domain".into(),
            ));
        }
        self.evaluate(problem, trial.insert_axis(Axis(0)))
    }

    pub(crate) fn counts(&self, model_fits: usize) -> EvaluationCounts {
        EvaluationCounts {
            subproblems: model_fits,
            ..self.work
        }
    }

    pub(crate) fn elapsed_seconds(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub(crate) fn finish<I>(
        self,
        problem: &PointProblem<'_, '_>,
        history: VecDeque<I>,
        n_iterations: usize,
        model_fits: usize,
        acquisition_rows: usize,
    ) -> Result<SequentialModelResult<I>> {
        let status = self.status.unwrap_or(OptimizationStatus::MaxIterations);
        let objective_value = self.initial_value.map(|_| self.value);
        let witness = if objective_value.is_some() {
            let feasible = match (&problem.constraints, &self.constraints) {
                (Some(source), Some(residual)) => residual.feasible(&source.tolerances)?,
                (None, None) => true,
                _ => {
                    return Err(DesignOptError::Numerical(
                        "missing observed constraints".into(),
                    ));
                }
            };
            Some(ObservationWitness::new(
                self.point.clone(),
                objective_value,
                feasible,
                Some(
                    self.constraints
                        .as_ref()
                        .map_or(0.0, ConstraintResiduals::violation),
                ),
            )?)
        } else {
            None
        };
        let evidence = witness
            .as_ref()
            .map_or(QualificationEvidence::BudgetDenied, |w| {
                QualificationEvidence::Known(w.feasible)
            });
        let verdict = qualify_result(
            status,
            false,
            evidence,
            status == OptimizationStatus::MaxEvaluations,
        );
        let message = match verdict.status {
            OptimizationStatus::MaxIterations => "The model search reached its iteration limit.",
            OptimizationStatus::MaxEvaluations => "The evaluation budget limits the observations.",
            OptimizationStatus::Stopped => "The callback stopped the model search.",
            OptimizationStatus::NoFiniteCandidate => "No initial design had a finite merit.",
            OptimizationStatus::NumericalError => "The model search could not score a trial.",
            OptimizationStatus::NoFeasibleStep => "The candidate set supplied no new design.",
            OptimizationStatus::EvaluationsCompleted => "The fixed design was evaluated.",
            _ => unreachable!("no other model search stops"),
        };
        Ok(SequentialModelResult {
            counts: self.counts(model_fits),
            elapsed_seconds: self.elapsed_seconds(),
            point: self.point,
            objective_value,
            initial_point: self.initial_point,
            initial_objective_value: self.initial_value,
            final_constraints: self.constraints,
            observed_points: self.points,
            observed_values: self.values,
            status: verdict.status,
            solver_status: verdict.solver_status,
            success: verdict.success,
            budget_exhausted: matches!(
                verdict.status,
                OptimizationStatus::MaxIterations | OptimizationStatus::MaxEvaluations
            ),
            feasible: verdict.feasible,
            constraint_violation: witness.and_then(|w| w.constraint_violation),
            message: message.into(),
            n_iterations,
            model_fits,
            acquisition_rows,
            history: history.into(),
            initial_rng_state: self.initial_rng_state,
        })
    }
}
