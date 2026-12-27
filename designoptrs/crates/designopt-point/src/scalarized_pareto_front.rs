//! Estimate a tradeoff front with a sequence of scalar optimizations.
//!
//! Minimize each objective separately. The resulting objective vectors form the payoff
//! table. Column minima estimate the ideal. Maxima over nondominated rows estimate the
//! nadir. Either estimate can be biased by a local minimum.
//!
//! Epsilon constraints limit all objectives except the one to minimize. Chebyshev
//! scalarization minimizes the largest weighted deviation from the ideal. Achievement
//! scalarization divides deviations from aspiration levels by the weights. Both use an
//! epigraph. A free coordinate t bounds all scaled deviations from above, so a tie
//! preserves smoothness. Augmentation rewards improvement in the other objectives.
//!
//! An exact global minimum for epsilon constraints or positive-weight Chebyshev is
//! weakly Pareto optimal. No feasible design improves all objectives strictly.
//! Positive weights and positive Chebyshev augmentation bound the tradeoff ratios,
//! giving proper Pareto optimality. Local runs establish neither theorem. Even a
//! normal boundary intersection can be dominated. The archive compares observed
//! feasible designs only.
//!
//! Each scalarization keeps the original bounds and nonlinear constraints. Original
//! objective calls inside transformed constraints count against the model budget.
//! A local run separately counts the transformed rows its own solver requests.
//!
//! References: Haimes, Lasdon and Wismer (1971), Steuer and Choo (1983),
//! Wierzbicki (1980), and Miettinen (1999), Nonlinear Multiobjective Optimization.
//!
//! ```
//! use designopt_point::{PointBounds, scalarized_pareto_front::*};
//! use ndarray::{ArrayView1, array};
//! let mut f = |x: ArrayView1<'_, f64>| Ok(array![x[0], 1.0 - x[0]]);
//! let bounds = PointBounds::new(array![0.0], array![1.0])?;
//! let mut problem = VectorProblem::new(&mut f, bounds, array![0.2].view());
//! let options = ScalarizedParetoFrontOptions { partitions: 2, ..Default::default() };
//! let front = scalarized_pareto_front(&mut problem, &options, None)?;
//! assert!(front.pareto_designs.column(0).iter().any(|x| (x - 0.5).abs() < 1e-6));
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice, concatenate};

use crate::constrained::{
    ConstraintResiduals, ConstraintTolerances, DEFAULT_CONSTRAINT_TOLERANCE, NonlinearConstraints,
    RowBatchConstraints,
};
use crate::goal_attainment::goal_residuals;
use crate::local_run::{denied_local_run, run_local, validate_local_solver};
use crate::multiobjective::{ideal_point, nadir_estimate, reference_directions};
use crate::normal_boundary_intersection::{
    intersection_residuals, normal_boundary_intersection_problem,
};
use crate::population::MultiObjective;
use crate::results::retain_record;
use crate::workflow::{PointProblem, PointSolver, SolveResult};
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, OptimizationStatus, PointBounds,
    RowBatchObjective,
};

/// Continuous vector minimization with one start and optional nonlinear constraints.
pub struct VectorProblem<'model, 'constraint> {
    /// Deterministic finite objective vector with at least two columns.
    pub objective: &'model mut dyn MultiObjective,
    /// Optional original residuals with their tolerances.
    pub constraints: Option<&'model mut NonlinearConstraints<'constraint>>,
    /// Inclusive design bounds.
    pub bounds: PointBounds,
    /// One finite start in the box.
    pub initial_point: Array1<f64>,
    /// Total objective and nonlinear constraint rows. Default unlimited.
    pub evaluation_budget: EvaluationBudget,
}

impl<'model, 'constraint> VectorProblem<'model, 'constraint> {
    /// Bind one vector objective without constraints or a row limit.
    pub fn new(
        objective: &'model mut dyn MultiObjective,
        bounds: PointBounds,
        initial_point: ArrayView1<'_, f64>,
    ) -> Self {
        Self {
            objective,
            constraints: None,
            bounds,
            initial_point: initial_point.to_owned(),
            evaluation_budget: EvaluationBudget::default(),
        }
    }

    fn validate(&self) -> Result<()> {
        if !self.bounds.contains(self.initial_point.view()) {
            return Err(DesignOptError::InvalidInput(
                "initial_point must contain one finite coordinate per variable inside its bounds"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// A validated transformation. Bind it to a model using [`Self::with_problem`].
#[derive(Clone, Debug)]
pub struct ScalarizedProblem {
    pub(crate) kind: Scalarization,
}

#[derive(Clone, Debug)]
pub(crate) enum Scalarization {
    Payoff {
        primary: usize,
        count: usize,
    },
    Epsilon {
        primary: usize,
        epsilon: Array1<f64>,
    },
    Weighted {
        reference: Array1<f64>,
        weights: Array1<f64>,
        augmentation: f64,
        achievement: bool,
    },
    NormalBoundaryIntersection {
        ideal: Array1<f64>,
        origin: Array1<f64>,
        direction: Array1<f64>,
    },
    GoalAttainment {
        goals: Array1<f64>,
        weights: Array1<f64>,
    },
    Minimax,
}

/// Minimize the zero-based `primary` column and upper-bound all others in column order.
///
/// Returns `InvalidInput` for an empty or nonfinite vector or an index beyond `epsilon.len()`.
/// Evaluation checks that the objective count equals the number of limits plus one.
pub fn epsilon_constraint_problem(
    epsilon: ArrayView1<'_, f64>,
    primary: usize,
) -> Result<ScalarizedProblem> {
    if epsilon.is_empty() || epsilon.iter().any(|v| !v.is_finite()) || primary > epsilon.len() {
        return Err(DesignOptError::InvalidInput(
            "epsilon requires finite limits for every column except a valid primary index".into(),
        ));
    }
    Ok(ScalarizedProblem {
        kind: Scalarization::Epsilon {
            primary,
            epsilon: epsilon.to_owned(),
        },
    })
}

/// Minimize `t + augmentation * sum(weights * F)` with `weights * (F - ideal) <= t`.
///
/// Returns `InvalidInput` unless the ideal has at least two finite values, one positive
/// finite multiplier for each, and a finite nonnegative augmentation.
pub fn chebyshev_problem(
    ideal: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    augmentation: f64,
) -> Result<ScalarizedProblem> {
    weighted_problem(ideal, weights, augmentation, false)
}

/// Minimize `t + augmentation * sum(d)` with `d = (F - reference) / weights <= t`.
///
/// Returns `InvalidInput` unless the reference has at least two finite aspiration levels,
/// one positive finite divisor for each, and a finite nonnegative augmentation.
pub fn achievement_problem(
    reference: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    augmentation: f64,
) -> Result<ScalarizedProblem> {
    weighted_problem(reference, weights, augmentation, true)
}

fn weighted_problem(
    reference: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    augmentation: f64,
    achievement: bool,
) -> Result<ScalarizedProblem> {
    if reference.len() < 2 || reference.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "ideal or reference requires at least two finite values".into(),
        ));
    }
    if weights.len() != reference.len() || weights.iter().any(|w| !w.is_finite() || *w <= 0.) {
        return Err(DesignOptError::InvalidInput(
            "weights requires one finite positive value per objective".into(),
        ));
    }
    if !augmentation.is_finite() || augmentation < 0. {
        return Err(DesignOptError::InvalidInput(
            "augmentation must be finite and nonnegative".into(),
        ));
    }
    Ok(ScalarizedProblem {
        kind: Scalarization::Weighted {
            reference: reference.to_owned(),
            weights: weights.to_owned(),
            augmentation,
            achievement,
        },
    })
}

impl Scalarization {
    fn width(&self) -> Option<usize> {
        match self {
            Self::Payoff { count, .. } => Some(*count),
            Self::Epsilon { epsilon, .. } => Some(epsilon.len() + 1),
            Self::Weighted { reference, .. } => Some(reference.len()),
            Self::NormalBoundaryIntersection { ideal, .. } => Some(ideal.len()),
            Self::GoalAttainment { goals, .. } => Some(goals.len()),
            Self::Minimax => None,
        }
    }

    fn auxiliary(&self) -> bool {
        !matches!(self, Self::Payoff { .. } | Self::Epsilon { .. })
    }

    fn equality(&self) -> bool {
        matches!(self, Self::NormalBoundaryIntersection { .. })
    }

    fn score(
        &self,
        points: ArrayView2<'_, f64>,
        objectives: Option<&Array2<f64>>,
    ) -> Result<Array1<f64>> {
        let scores = match self {
            Self::Payoff { primary, .. } | Self::Epsilon { primary, .. } => objectives
                .expect("the primary column was evaluated")
                .column(*primary)
                .to_owned(),
            Self::NormalBoundaryIntersection { .. } => -&points.column(points.ncols() - 1),
            Self::Weighted {
                reference,
                weights,
                augmentation,
                achievement,
            } if *augmentation != 0. => {
                let mut scores = points.column(points.ncols() - 1).to_owned();
                for (score, values) in scores.iter_mut().zip(
                    objectives
                        .expect("augmentation needs the objective vector")
                        .rows(),
                ) {
                    let terms = if *achievement {
                        (&values - reference) / weights
                    } else {
                        &values * weights
                    };
                    *score += *augmentation * terms.sum();
                }
                scores
            }
            _ => points.column(points.ncols() - 1).to_owned(),
        };
        if scores.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Numerical(
                "scalar objective exceeds f64 range".into(),
            ));
        }
        Ok(scores)
    }

    fn residuals(&self, values: ArrayView1<'_, f64>, t: f64) -> Result<Array1<f64>> {
        let extra = match self {
            Self::Epsilon { primary, epsilon } => {
                Array1::from_iter(
                    values
                        .iter()
                        .enumerate()
                        .filter_map(|(i, v)| (i != *primary).then_some(*v)),
                ) - epsilon
            }
            Self::Weighted {
                reference,
                weights,
                achievement,
                ..
            } => {
                let deviation = &values - reference;
                if *achievement {
                    deviation / weights - t
                } else {
                    deviation * weights - t
                }
            }
            Self::NormalBoundaryIntersection {
                ideal,
                origin,
                direction,
            } => intersection_residuals(values, t, ideal.view(), origin.view(), direction.view()),
            Self::GoalAttainment { goals, weights } => {
                goal_residuals(values, t, goals.view(), weights.view())
            }
            Self::Minimax => &values - t,
            Self::Payoff { .. } => unreachable!("payoff has no extra constraints"),
        };
        if extra.iter().any(|v| !v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "scalarization residual exceeds f64 range".into(),
            ));
        }
        Ok(extra)
    }
}

fn values(
    callback: &mut dyn MultiObjective,
    points: ArrayView2<'_, f64>,
    expected: Option<usize>,
    ledger: &EvaluationLedger,
) -> Result<Array2<f64>> {
    let n = points.nrows();
    let mut reservation = ledger
        .reserve(n, 0)
        .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
    let rows = if callback.accepts_row_batches() {
        reservation.begin_objective(n)?;
        callback.evaluate_rows(points)?
    } else {
        let mut rows = Array2::zeros((0, expected.unwrap_or(0)));
        for (i, point) in points.rows().into_iter().enumerate() {
            reservation.begin_objective(1)?;
            let row = callback.evaluate(point)?;
            if i == 0 {
                rows = Array2::zeros((n, row.len()));
            }
            if row.len() != rows.ncols() {
                return Err(DesignOptError::Evaluation("objective width changed".into()));
            }
            rows.row_mut(i).assign(&row);
        }
        rows
    };
    if rows.nrows() != n
        || rows.ncols() < 2
        || expected.is_some_and(|m| m != rows.ncols())
        || rows.iter().any(|v| !v.is_finite())
    {
        return Err(DesignOptError::Evaluation(
            "expected one finite vector of fixed width per design and at least two objectives"
                .into(),
        ));
    }
    Ok(rows)
}

fn original_residuals(
    source: Option<&mut NonlinearConstraints<'_>>,
    points: ArrayView2<'_, f64>,
    ledger: &EvaluationLedger,
) -> Result<Vec<ConstraintResiduals>> {
    let Some(source) = source else {
        return Ok(vec![
            ConstraintResiduals::new(
                Array1::zeros(0),
                Array1::zeros(0)
            )?;
            points.nrows()
        ]);
    };
    let mut reservation = ledger
        .reserve(0, points.nrows())
        .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
    source.evaluate_channel(points, &mut reservation)
}

fn extend(column: &Array1<f64>, tail: ArrayView1<'_, f64>) -> Array1<f64> {
    concatenate![Axis(0), column.view(), tail]
}

impl ScalarizedProblem {
    /// Call `run` with the scalar [`PointProblem`] built from a vector model.
    ///
    /// An auxiliary coordinate is unbounded and starts at zero. Original constraints retain
    /// their tolerances. New residuals use the smallest original tolerance or the default.
    /// The standalone solver counts transformed rows. For a minimax model with unequal
    /// tolerances, one initial model row sizes the new constraint group when a row is available.
    ///
    /// Returns input errors for invalid starts and propagates model and solver errors.
    pub fn with_problem<R>(
        &self,
        problem: &mut VectorProblem<'_, '_>,
        run: impl FnOnce(&mut PointProblem<'_, '_>) -> Result<R>,
    ) -> Result<R> {
        problem.validate()?;
        let ledger = EvaluationLedger::new(problem.evaluation_budget);
        self.bind(problem, &ledger, true, run)
    }

    fn bind<R>(
        &self,
        problem: &mut VectorProblem<'_, '_>,
        ledger: &EvaluationLedger,
        standalone: bool,
        run: impl FnOnce(&mut PointProblem<'_, '_>) -> Result<R>,
    ) -> Result<R> {
        let kind = &self.kind;
        let width = problem.bounds.dimension();
        let mut start = problem.initial_point.clone();
        let mut bounds = problem.bounds.clone();
        if kind.auxiliary() {
            start = extend(&start, ArrayView1::from(&[0.]));
            bounds = PointBounds::new(
                extend(bounds.lower(), ArrayView1::from(&[f64::NEG_INFINITY])),
                extend(bounds.upper(), ArrayView1::from(&[f64::INFINITY])),
            )?;
        }
        let source = problem.constraints.as_deref();
        let payoff = matches!(kind, Scalarization::Payoff { .. });
        let settings = source.map(NonlinearConstraints::settings);
        let mut tol =
            source
                .map(|s| s.tolerances.clone())
                .unwrap_or(ConstraintTolerances::uniform(
                    0,
                    0,
                    DEFAULT_CONSTRAINT_TOLERANCE,
                )?);
        let tolerance = tol
            .inequality
            .iter()
            .chain(&tol.equality)
            .copied()
            .reduce(f64::min)
            .unwrap_or(DEFAULT_CONSTRAINT_TOLERANCE);
        let mut expected = kind.width();
        if expected.is_none()
            && ledger.remaining() != Some(0)
            && tol
                .inequality
                .iter()
                .chain(&tol.equality)
                .any(|v| *v != tolerance)
        {
            expected = Some(
                values(
                    problem.objective,
                    problem.initial_point.view().insert_axis(Axis(0)),
                    None,
                    ledger,
                )?
                .ncols(),
            );
        }
        let pending = source.is_some_and(|s| !s.rows_known()) || expected.is_none();
        if let Some(count) = expected
            && !payoff
        {
            let n = if kind.auxiliary() { count } else { count - 1 };
            let add = if kind.equality() {
                &mut tol.equality
            } else {
                &mut tol.inequality
            };
            *add = extend(add, Array1::from_elem(n, tolerance).view());
        }

        // A standalone scalar solver owns its transformed budget. In the front driver,
        // each original callback instead charges the shared model ledger.
        let budget = if standalone {
            EvaluationBudget {
                total: ledger.remaining(),
            }
        } else {
            EvaluationBudget::default()
        };
        let unlimited = EvaluationLedger::new(EvaluationBudget::default());
        let model_ledger = if standalone { &unlimited } else { ledger };
        let callback = RefCell::new(&mut *problem.objective);
        let mut objective = RowBatchObjective::new(|points: ArrayView2<'_, f64>| {
            if points.ncols() != start.len() {
                return Err(DesignOptError::InvalidInput(
                    "wrong scalar design width".into(),
                ));
            }
            let needs_model = !kind.auxiliary()
                || matches!(kind, Scalarization::Weighted { augmentation, .. } if *augmentation != 0.);
            let rows = if needs_model {
                Some(values(
                    *callback.borrow_mut(),
                    points.slice_axis(Axis(1), Slice::from(..width)),
                    expected,
                    model_ledger,
                )?)
            } else {
                None
            };
            kind.score(points, rows.as_ref())
        });
        let mut residuals = RowBatchConstraints::new(|points: ArrayView2<'_, f64>| {
            if points.ncols() != start.len() {
                return Err(DesignOptError::InvalidInput(
                    "wrong scalar design width".into(),
                ));
            }
            let x = points.slice_axis(Axis(1), Slice::from(..width));
            let rows = if payoff {
                None
            } else {
                Some(values(*callback.borrow_mut(), x, expected, model_ledger)?)
            };
            let mut original =
                original_residuals(problem.constraints.as_deref_mut(), x, model_ledger)?;
            if let Some(rows) = rows {
                for (i, row) in original.iter_mut().enumerate() {
                    let t = if kind.auxiliary() {
                        points[[i, width]]
                    } else {
                        0.
                    };
                    let extra = kind.residuals(rows.row(i), t)?;
                    let group = if kind.equality() {
                        &mut row.equality
                    } else {
                        &mut row.inequality
                    };
                    *group = extend(group, extra.view());
                }
            }
            Ok(original)
        });
        let mut constraints = if payoff {
            settings.map(|s| s.bind(&mut residuals))
        } else if pending {
            let settings =
                NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?
                    .settings()
                    .tightened(tolerance)?;
            Some(settings.bind(&mut residuals))
        } else {
            Some(NonlinearConstraints::new(&mut residuals, tol)?)
        };
        let mut scalar = PointProblem::new(&mut objective, bounds, start.view());
        scalar.constraints = constraints.as_mut();
        scalar.evaluation_budget = budget;
        run(&mut scalar)
    }
}

/// Scalarization for the tradeoff grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScalarizationMethod {
    /// Minimize one objective subject to limits on the others.
    EpsilonConstraint,
    /// Minimize the largest weighted deviation from the estimated ideal.
    #[default]
    Chebyshev,
    /// Divide deviations from aspiration levels by positive weights.
    Achievement,
    /// Intersect lines through the hull of individual minima with the objective image.
    NormalBoundaryIntersection,
}

impl ScalarizationMethod {
    /// Available methods in declaration order.
    pub const ALL: [Self; 4] = [
        Self::EpsilonConstraint,
        Self::Chebyshev,
        Self::Achievement,
        Self::NormalBoundaryIntersection,
    ];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EpsilonConstraint => "epsilon-constraint",
            Self::Chebyshev => "chebyshev",
            Self::Achievement => "achievement",
            Self::NormalBoundaryIntersection => "normal-boundary-intersection",
        }
    }

    /// Parse a shared method name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|method| designopt_core::choice_names::choice_name_matches(name, method.as_str()))
    }
}
designopt_core::assert_choice_names!(ScalarizationMethod);

/// Configure the payoff runs, tradeoff grid and retained history.
#[derive(Clone, Debug)]
pub struct ScalarizedParetoFrontOptions {
    /// Grid transformation. Default Chebyshev.
    pub method: ScalarizationMethod,
    /// Local solver and its own options. Default sequential quadratic programming.
    pub local_solver: PointSolver,
    /// Positive intervals per epsilon axis or simplex edge. Default 8.
    /// Tradeoff: a coarser grid needs fewer solves and can miss tradeoffs.
    pub partitions: usize,
    /// Zero-based objective index to minimize with epsilon constraints. Default 0.
    pub primary: usize,
    /// Finite aspiration levels, one per objective. Default `None` uses the estimated ideal.
    pub reference: Option<Array1<f64>>,
    /// Minimum Chebyshev or achievement weight, strictly between zero and one. Default 1e-6.
    pub weight_floor: f64,
    /// Finite nonnegative multiplier of the augmentation term. Default 1e-4.
    pub augmentation: f64,
    /// Maximum number of local runs including the payoff table. Default `None` runs the whole grid.
    pub max_iterations: Option<usize>,
    /// Original model row limit, including objective rows inside constraints.
    /// Default `None` keeps the problem budget.
    pub max_evaluations: Option<usize>,
    /// Keep the first, latest and every k-th record, k positive. Default 1.
    pub history_stride: usize,
    /// Keep at most this many recent records, at least one. Default `None` keeps all.
    pub history_limit: Option<usize>,
}

impl Default for ScalarizedParetoFrontOptions {
    fn default() -> Self {
        Self {
            method: ScalarizationMethod::Chebyshev,
            local_solver: PointSolver::default(),
            partitions: 8,
            primary: 0,
            reference: None,
            weight_floor: 1e-6,
            augmentation: 1e-4,
            max_iterations: None,
            max_evaluations: None,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl ScalarizedParetoFrontOptions {
    /// Check the solver and grid before calling the model. Returns `InvalidInput` for invalid options.
    pub fn validate(&self) -> Result<()> {
        validate_local_solver(&self.local_solver)?;
        if self.partitions == 0 || self.history_stride == 0 || self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "partitions, history_stride and a supplied history_limit must be positive".into(),
            ));
        }
        if !(self.weight_floor > 0. && self.weight_floor < 1.) {
            return Err(DesignOptError::InvalidInput(
                "weight_floor must lie strictly between zero and one".into(),
            ));
        }
        if !self.augmentation.is_finite() || self.augmentation < 0. {
            return Err(DesignOptError::InvalidInput(
                "augmentation must be finite and nonnegative".into(),
            ));
        }
        if self
            .reference
            .as_ref()
            .is_some_and(|r| r.len() < 2 || r.iter().any(|v| !v.is_finite()))
        {
            return Err(DesignOptError::InvalidInput(
                "reference requires at least two finite values".into(),
            ));
        }
        Ok(())
    }
}

/// Local solver evidence and the original observation at the returned design.
#[derive(Clone, Debug)]
pub struct ScalarizedSubproblem {
    /// Grid method or `None` for a payoff run.
    pub method: Option<ScalarizationMethod>,
    /// One-hot payoff selector, epsilon limits, weights or simplex coordinates.
    pub parameters: Array1<f64>,
    /// Full local evidence. Its counts measure transformed callback rows.
    pub result: SolveResult,
    /// False if interruption left local derivative and internal subproblem counts unavailable.
    /// Transformed callback counts include the interrupted call.
    pub local_counts_complete: bool,
    /// Original objective vector or `None` without a complete feasible observation.
    pub objectives: Option<Array1<f64>>,
    /// Original constraint residuals paired with the objectives.
    pub constraints: Option<ConstraintResiduals>,
    /// True if an archive row dominates this feasible observation. Equal rows do not dominate.
    pub dominated_by_archive: bool,
    /// Certified scalar gap when available. Local point solvers provide no certificate.
    pub gap: Option<f64>,
}

/// One local run and the archive after its observation.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ScalarizedParetoIteration {
    /// Number of completed local attempts, starting at one.
    pub iteration: usize,
    /// Method or `None` during payoff estimation.
    pub method: Option<ScalarizationMethod>,
    /// Parameters of this subproblem.
    pub parameters: Array1<f64>,
    /// Local solver status.
    pub status: OptimizationStatus,
    /// Original design in one row, or zero rows without a feasible observation.
    pub offspring: Array2<f64>,
    /// Original objectives of the offspring.
    pub offspring_objectives: Array2<f64>,
    /// Nondominated archive designs. These rows also form the current population.
    pub pareto_designs: Array2<f64>,
    /// Objective vectors in archive order.
    pub pareto_objectives: Array2<f64>,
    /// Summed positive inequalities and absolute equalities per archive row.
    pub population_violations: Array1<f64>,
    /// Symmetric Hausdorff distance between successive objective sets.
    /// Infinity marks a size change or an empty previous set.
    pub front_change: f64,
    /// Work through this run, in original callback rows.
    pub counts: EvaluationCounts,
    /// False if derivative and internal subproblem totals exclude an interrupted local solve.
    /// Original callback counts remain exact.
    pub local_counts_complete: bool,
    /// Seconds since the driver started.
    pub elapsed_seconds: f64,
}

/// Receive each completed local attempt. Return true to stop the driver.
pub type ScalarizedParetoProgressCallback<'a> = dyn FnMut(&ScalarizedParetoIteration) -> bool + 'a;

/// Nondominated observations with local evidence, including unsuccessful and dominated runs.
#[derive(Clone, Debug)]
pub struct ScalarizedParetoFrontResult {
    /// Final archive designs. These rows are the final population.
    pub pareto_designs: Array2<f64>,
    /// Objective vectors in archive order.
    pub pareto_objectives: Array2<f64>,
    /// Original residuals in archive order, empty without a qualified observation.
    pub final_population_constraints: Vec<ConstraintResiduals>,
    /// Largest raw excess in the archive, or `None` for an empty archive.
    pub constraint_violation: Option<f64>,
    /// Whether a feasibility verdict was available.
    pub qualification_available: bool,
    /// True for a qualified nonempty archive. Unknown after an early budget denial.
    pub feasible: Option<bool>,
    /// Driver stop reason. An incomplete payoff table gives `Infeasible` with no
    /// feasible point or `NumericalError` with a partial table, unless interrupted.
    pub status: OptimizationStatus,
    /// Search termination before any external qualification.
    pub solver_status: OptimizationStatus,
    /// A fixed grid makes no optimality claim.
    pub success: bool,
    /// Description of the stop.
    pub message: String,
    /// Total number of local attempts.
    pub n_iterations: usize,
    /// Actual original model work and local derivative and subproblem counts.
    pub counts: EvaluationCounts,
    /// False if derivative and internal subproblem totals exclude an interrupted local solve.
    /// Original callback counts remain exact.
    pub local_counts_complete: bool,
    /// Seconds for the complete call.
    pub elapsed_seconds: f64,
    /// Retained local attempts in chronological order.
    pub history: Vec<ScalarizedParetoIteration>,
    /// Original start.
    pub initial_feasible_design: Array2<f64>,
    /// Square table in objective order. Missing rows contain NaN. Empty before the first probe.
    pub payoff_table: Array2<f64>,
    /// Column minima, unavailable before a complete table.
    pub ideal: Option<Array1<f64>>,
    /// Column maxima of nondominated payoff rows, unavailable before a complete table.
    pub nadir: Option<Array1<f64>>,
    /// All runs, payoff first.
    pub subproblems: Vec<ScalarizedSubproblem>,
    /// Zero-based indices of archive rows in `subproblems`. Exact duplicates keep their first row.
    pub archive_indices: Vec<usize>,
}

impl ScalarizedParetoFrontResult {
    /// True when a run or row cap ended the grid, including a tie with completion.
    pub fn budget_exhausted(&self) -> bool {
        matches!(
            self.status,
            OptimizationStatus::MaxIterations | OptimizationStatus::MaxEvaluations
        )
    }
}

fn dominates(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> bool {
    a.iter().zip(b).all(|(x, y)| x <= y) && a.iter().zip(b).any(|(x, y)| x < y)
}

fn archive_change(before: &Array2<f64>, after: &Array2<f64>) -> f64 {
    if before.is_empty() || before.dim() != after.dim() {
        return f64::INFINITY;
    }
    if before == after {
        return 0.;
    }
    let directed = |a: &Array2<f64>, b: &Array2<f64>| {
        a.rows()
            .into_iter()
            .map(|x| {
                b.rows()
                    .into_iter()
                    .map(|y| {
                        x.iter()
                            .zip(y)
                            .fold(0.0_f64, |norm, (a, b)| norm.hypot(a - b))
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0., f64::max)
    };
    directed(before, after).max(directed(after, before))
}

/// Recover only the original residual groups from the accepted observation.
/// Query the model when the local result contains no residual witness.
fn original_witness(
    model: &mut VectorProblem<'_, '_>,
    local: &SolveResult,
    ledger: &EvaluationLedger,
) -> Result<Option<ConstraintResiduals>> {
    let point = local
        .point
        .slice_axis(Axis(0), Slice::from(..model.bounds.dimension()));
    let Some(source) = model.constraints.as_deref_mut() else {
        return Ok(Some(ConstraintResiduals::new(
            Array1::zeros(0),
            Array1::zeros(0),
        )?));
    };
    let original = if let Some(witness) = &local.final_constraints {
        let n = source.tolerances.inequality.len();
        let m = source.tolerances.equality.len();
        if witness.inequality.len() < n || witness.equality.len() < m {
            return Err(DesignOptError::Evaluation(
                "local witness lacks original constraint columns".into(),
            ));
        }
        ConstraintResiduals::new(
            witness
                .inequality
                .slice_axis(Axis(0), Slice::from(..n))
                .to_owned(),
            witness
                .equality
                .slice_axis(Axis(0), Slice::from(..m))
                .to_owned(),
        )?
    } else {
        original_residuals(Some(source), point.insert_axis(Axis(0)), ledger)?.remove(0)
    };
    Ok(original.feasible(&source.tolerances)?.then_some(original))
}

struct Search {
    started: Instant,
    ledger: EvaluationLedger,
    counts: EvaluationCounts,
    runs: Vec<ScalarizedSubproblem>,
    history: VecDeque<ScalarizedParetoIteration>,
    indices: Vec<usize>,
    designs: Array2<f64>,
    objectives: Array2<f64>,
}

impl Search {
    fn insert(&mut self, point: ArrayView1<'_, f64>, row: ArrayView1<'_, f64>) -> Result<()> {
        // Old rows are mutually nondominated. Only the new row can eliminate them.
        for (i, old) in self.objectives.rows().into_iter().enumerate() {
            if dominates(old, row) || (old == row && self.designs.row(i) == point) {
                return Ok(());
            }
        }
        let keep: Vec<_> = self
            .objectives
            .rows()
            .into_iter()
            .enumerate()
            .filter_map(|(i, old)| (!dominates(row, old)).then_some(i))
            .collect();
        if keep.len() != self.indices.len() {
            self.indices = keep.iter().map(|&i| self.indices[i]).collect();
            self.objectives = self.objectives.select(Axis(0), &keep);
            self.designs = self.designs.select(Axis(0), &keep);
        }
        self.designs
            .push_row(point)
            .map_err(|e| DesignOptError::Evaluation(e.to_string()))?;
        self.objectives
            .push_row(row)
            .map_err(|e| DesignOptError::Evaluation(e.to_string()))?;
        self.indices.push(self.runs.len());
        Ok(())
    }

    fn attempt(
        &mut self,
        model: &mut VectorProblem<'_, '_>,
        options: &ScalarizedParetoFrontOptions,
        transform: ScalarizedProblem,
        parameters: Array1<f64>,
        progress: &mut Option<&mut ScalarizedParetoProgressCallback<'_>>,
    ) -> Result<Option<OptimizationStatus>> {
        let method =
            (!matches!(transform.kind, Scalarization::Payoff { .. })).then_some(options.method);
        let mut local_counts_complete = true;
        let local = transform.bind(model, &self.ledger, false, |local| {
            let start = local.initial_design.row(0).to_owned();
            let scratch = EvaluationLedger::new(EvaluationBudget::default());
            let started = Instant::now();
            let run = run_local(local, start.view(), &options.local_solver, &scratch);
            match run {
                Err(_) if self.ledger.exhausted() => {
                    local_counts_complete = false;
                    Ok(denied_local_run(
                        start.view(),
                        scratch.counts(),
                        started.elapsed().as_secs_f64(),
                    ))
                }
                other => other,
            }
        })?;
        let result = local.result;
        let point = result
            .point
            .slice_axis(Axis(0), Slice::from(..model.bounds.dimension()));
        let mut objectives = None;
        let mut constraints = None;
        let previous = self.objectives.clone();
        if result.feasible == Some(true)
            && result.objective_value.is_some_and(f64::is_finite)
            && model.bounds.contains(point)
            && !self.ledger.exhausted()
        {
            let observation = values(
                model.objective,
                point.insert_axis(Axis(0)),
                Some(self.objectives.ncols()),
                &self.ledger,
            )
            .and_then(|row| Ok((row, original_witness(model, &result, &self.ledger)?)));
            match observation {
                Ok((row, Some(witness))) => {
                    self.insert(point, row.row(0))?;
                    objectives = Some(row.row(0).to_owned());
                    constraints = Some(witness);
                }
                Ok((_, None)) => {}
                Err(_) if self.ledger.exhausted() => {}
                Err(error) => return Err(error),
            }
        }
        self.counts = EvaluationCounts {
            gradient: self.counts.gradient + local.counts.gradient,
            hessian: self.counts.hessian + local.counts.hessian,
            hessian_vector_products: self.counts.hessian_vector_products
                + local.counts.hessian_vector_products,
            subproblems: self.counts.subproblems + 1 + local.counts.subproblems,
            ..self.ledger.counts()
        };
        let status = result.status;
        let offspring = if objectives.is_some() {
            point.to_owned().insert_axis(Axis(0))
        } else {
            Array2::zeros((0, point.len()))
        };
        let offspring_objectives = objectives.as_ref().map_or_else(
            || Array2::zeros((0, self.objectives.ncols())),
            |row| row.clone().insert_axis(Axis(0)),
        );
        self.runs.push(ScalarizedSubproblem {
            method,
            parameters: parameters.clone(),
            result,
            local_counts_complete,
            objectives,
            constraints,
            dominated_by_archive: false,
            gap: None,
        });
        let population_violations = Array1::from_iter(self.indices.iter().map(|&i| {
            let witness = self.runs[i].constraints.as_ref().expect("archive witness");
            witness.inequality.iter().map(|x| x.max(0.)).sum::<f64>()
                + witness.equality.iter().map(|x| x.abs()).sum::<f64>()
        }));
        let record = ScalarizedParetoIteration {
            iteration: self.runs.len(),
            method,
            parameters,
            status,
            offspring,
            offspring_objectives,
            pareto_designs: self.designs.clone(),
            pareto_objectives: self.objectives.clone(),
            population_violations,
            front_change: archive_change(&previous, &self.objectives),
            counts: self.counts,
            local_counts_complete,
            elapsed_seconds: self.started.elapsed().as_secs_f64(),
        };
        retain_record(
            &mut self.history,
            record,
            options.history_stride,
            options.history_limit,
            |r| r.iteration,
        );
        if progress
            .as_mut()
            .is_some_and(|stop| stop(self.history.back().expect("latest run")))
        {
            return Ok(Some(OptimizationStatus::Stopped));
        }
        if self.ledger.exhausted() || status == OptimizationStatus::MaxEvaluations {
            return Ok(Some(OptimizationStatus::MaxEvaluations));
        }
        Ok(None)
    }
}

/// Generate Cartesian grid rows in objective order, varying the last coordinate fastest.
/// Constant axes contribute only one position. No product-size allocation is needed.
fn epsilon_grid(
    ideal: &Array1<f64>,
    nadir: &Array1<f64>,
    primary: usize,
    partitions: usize,
) -> impl Iterator<Item = Array1<f64>> {
    let mut digits = vec![0; ideal.len()];
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        let limits = Array1::from_iter((0..ideal.len()).filter(|&i| i != primary).map(|i| {
            let fraction = digits[i] as f64 / partitions as f64;
            (1. - fraction) * ideal[i] + fraction * nadir[i]
        }));
        done = true;
        for i in (0..ideal.len()).rev() {
            if i != primary && nadir[i] > ideal[i] && digits[i] < partitions {
                digits[i] += 1;
                done = false;
                break;
            }
            digits[i] = 0;
        }
        Some(limits)
    })
}

/// Estimate a nondominated archive from a payoff table and a grid of scalar subproblems.
///
/// Each local solve starts at the same design. A local status never certifies the front.
/// [`OptimizationStatus::EvaluationsCompleted`] reports completion below both limits.
/// On exact ties the row limit takes precedence over the run limit.
///
/// # Errors
///
/// Invalid starts, grid settings, solver choices or objective widths give errors.
/// Callback errors propagate. A denied model batch instead stops the driver.
pub fn scalarized_pareto_front(
    problem: &mut VectorProblem<'_, '_>,
    options: &ScalarizedParetoFrontOptions,
    mut progress: Option<&mut ScalarizedParetoProgressCallback<'_>>,
) -> Result<ScalarizedParetoFrontResult> {
    let started = Instant::now();
    problem.validate()?;
    options.validate()?;
    let total = problem
        .evaluation_budget
        .total
        .into_iter()
        .chain(options.max_evaluations)
        .min();
    let ledger = EvaluationLedger::new(EvaluationBudget { total });
    let count = if options.max_iterations == Some(0) || total == Some(0) {
        0
    } else {
        values(
            problem.objective,
            problem.initial_point.view().insert_axis(Axis(0)),
            None,
            &ledger,
        )?
        .ncols()
    };
    if count > 0
        && options.method == ScalarizationMethod::EpsilonConstraint
        && options.primary >= count
    {
        return Err(DesignOptError::InvalidInput(
            "primary exceeds the objective range".into(),
        ));
    }
    if count > 0
        && options.method == ScalarizationMethod::Achievement
        && options.reference.as_ref().is_some_and(|r| r.len() != count)
    {
        return Err(DesignOptError::InvalidInput(
            "reference requires one value per objective".into(),
        ));
    }
    let mut search = Search {
        started,
        counts: ledger.counts(),
        ledger,
        runs: Vec::new(),
        indices: Vec::new(),
        history: VecDeque::new(),
        designs: Array2::zeros((0, problem.bounds.dimension())),
        objectives: Array2::zeros((0, count)),
    };
    let mut table = Array2::from_elem((count, count), f64::NAN);
    let mut stop = None;
    for primary in 0..count {
        if options.max_iterations == Some(search.runs.len()) {
            stop = Some(OptimizationStatus::MaxIterations);
            break;
        }
        let transform = ScalarizedProblem {
            kind: Scalarization::Payoff { primary, count },
        };
        let mut selector = Array1::zeros(count);
        selector[primary] = 1.;
        stop = search.attempt(problem, options, transform, selector, &mut progress)?;
        if let Some(row) = &search.runs[primary].objectives {
            table.row_mut(primary).assign(row);
        }
        if stop.is_some() {
            break;
        }
    }

    let complete = count > 0 && table.iter().all(|v| v.is_finite());
    let ideal = complete.then(|| ideal_point(table.view())).transpose()?;
    let nadir = complete.then(|| nadir_estimate(table.view())).transpose()?;
    if count == 0 {
        stop = Some(if total == Some(0) {
            OptimizationStatus::MaxEvaluations
        } else {
            OptimizationStatus::MaxIterations
        });
    } else if stop.is_none() && !complete {
        stop = Some(if search.indices.is_empty() {
            OptimizationStatus::Infeasible
        } else {
            OptimizationStatus::NumericalError
        });
    }

    if stop.is_none() && options.max_iterations != Some(search.runs.len()) {
        let ideal = ideal.as_ref().expect("complete payoff table");
        let nadir = nadir.as_ref().expect("complete payoff table");
        let grid: Box<dyn Iterator<Item = Array1<f64>> + '_> =
            if options.method == ScalarizationMethod::EpsilonConstraint {
                Box::new(epsilon_grid(
                    ideal,
                    nadir,
                    options.primary,
                    options.partitions,
                ))
            } else {
                let directions = reference_directions(count, options.partitions, None)?;
                Box::new((0..directions.nrows()).map(move |i| directions.row(i).to_owned()))
            };
        for mut parameters in grid {
            if options.max_iterations == Some(search.runs.len()) {
                break;
            }
            let transform = match options.method {
                ScalarizationMethod::EpsilonConstraint => {
                    epsilon_constraint_problem(parameters.view(), options.primary)?
                }
                ScalarizationMethod::NormalBoundaryIntersection => {
                    match normal_boundary_intersection_problem(table.view(), parameters.view()) {
                        Err(DesignOptError::Numerical(_)) => {
                            stop = Some(OptimizationStatus::NumericalError);
                            break;
                        }
                        value => value?,
                    }
                }
                ScalarizationMethod::Chebyshev | ScalarizationMethod::Achievement => {
                    // A lattice direction can contain zeros. Positive coefficients are
                    // required here, but shifting an intersection would change its line.
                    parameters.mapv_inplace(|v| v.max(options.weight_floor));
                    if options.method == ScalarizationMethod::Chebyshev {
                        chebyshev_problem(ideal.view(), parameters.view(), options.augmentation)?
                    } else {
                        let target = options.reference.as_ref().unwrap_or(ideal);
                        achievement_problem(target.view(), parameters.view(), options.augmentation)?
                    }
                }
            };
            stop = search.attempt(problem, options, transform, parameters, &mut progress)?;
            if stop.is_some() {
                break;
            }
        }
    }

    let mut status = stop.unwrap_or(OptimizationStatus::EvaluationsCompleted);
    if stop.is_none() && options.max_iterations == Some(search.runs.len()) {
        status = OptimizationStatus::MaxIterations;
    }
    if search.ledger.remaining() == Some(0)
        && matches!(
            status,
            OptimizationStatus::MaxIterations | OptimizationStatus::EvaluationsCompleted
        )
    {
        status = OptimizationStatus::MaxEvaluations;
    }
    let message = match status {
        OptimizationStatus::MaxIterations => "Reached the local run limit.",
        OptimizationStatus::MaxEvaluations => "Reached an evaluation row limit.",
        OptimizationStatus::Stopped => "The progress callback stopped the grid.",
        OptimizationStatus::NumericalError if complete => {
            "The payoff table gives no finite nonzero intersection direction."
        }
        OptimizationStatus::Infeasible | OptimizationStatus::NumericalError => {
            "The payoff runs did not supply a feasible observation for every objective."
        }
        _ => "Completed the payoff table and scalarization grid.",
    };
    // Mark every copy of a displaced observation, including duplicates omitted at insertion.
    for run in &mut search.runs {
        if let Some(row) = &run.objectives {
            run.dominated_by_archive = !search
                .objectives
                .rows()
                .into_iter()
                .any(|kept| kept == *row);
        }
    }
    let constraints: Vec<_> = search
        .indices
        .iter()
        .map(|&i| search.runs[i].constraints.clone().expect("archive witness"))
        .collect();
    let qualification_available =
        !search.indices.is_empty() || status != OptimizationStatus::MaxEvaluations;
    Ok(ScalarizedParetoFrontResult {
        pareto_designs: search.designs,
        pareto_objectives: search.objectives,
        constraint_violation: constraints
            .iter()
            .map(ConstraintResiduals::violation)
            .reduce(f64::max),
        final_population_constraints: constraints,
        qualification_available,
        feasible: qualification_available.then_some(!search.indices.is_empty()),
        status,
        solver_status: status,
        success: false,
        message: message.into(),
        n_iterations: search.runs.len(),
        counts: search.counts,
        local_counts_complete: search.runs.iter().all(|run| run.local_counts_complete),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history: search.history.into(),
        initial_feasible_design: problem.initial_point.clone().insert_axis(Axis(0)),
        payoff_table: table,
        ideal,
        nadir,
        subproblems: search.runs,
        archive_indices: search.indices,
    })
}
