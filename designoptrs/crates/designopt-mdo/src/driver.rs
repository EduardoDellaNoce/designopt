//! Optimize one coordination subproblem in scaled, free coordinates.
//!
//! Each solver sees the same objective and residuals for a given physical
//! point. The cache lasts for one solve. Nested discipline optima can change
//! when the coordinator changes a target or a multiplier.
//!
//! Sequential quadratic programming (SQP) uses numerical derivatives.
//! Constrained optimization by quadratic approximations (COBYQA) interpolates
//! trial values. Neither method guarantees a global solution. A custom
//! solver can exploit structure known to the model author.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cell::RefCell, collections::BTreeMap, fmt, sync::Arc, time::Instant};

use designopt_core::{DesignOptError, Result};
use designopt_point::{
    OptimizationStatus, PointBounds,
    constrained::{
        ConstrainedOptions, ConstraintResiduals, ConstraintTolerances,
        DEFAULT_CONSTRAINT_TOLERANCE, NonlinearConstraints, SqpHessian, SqpOptions,
        StationarityCheck, StationarityOptions,
        cobyqa::{CobyqaOptions, cobyqa},
        sequential_quadratic_programming, verify_constrained_stationarity,
    },
};
use ndarray::{Array1, ArrayView1};
use serde::{Deserialize, Serialize};

use crate::HistoryOptions;
use crate::coordination::{Session, Values, Vector};

/// One subproblem in the free coordinates seen by a solver.
///
/// The solver coordinates are physical displacements divided by the positive
/// scales. The origin is zero or the initial point, depending on the method.
/// Fixed coordinates are absent. Call `evaluate` only inside the closed box.
pub struct Subproblem<'a> {
    /// Finite scaled initial point.
    pub start: &'a Array1<f64>,
    /// Scaled bounds. Either side can be unbounded.
    pub bounds: &'a PointBounds,
    /// Nonnegative residual tolerance, shared with the coordinator.
    pub tolerance: f64,
    /// Cost, inequalities (nonpositive) and equalities (zero) at a scaled point.
    pub evaluate: &'a mut dyn FnMut(&Array1<f64>) -> Result<Values>,
}

/// A driver recommendation before independent endpoint verification.
pub struct SubproblemOutcome {
    /// Finite free coordinates in solver units.
    pub point: Array1<f64>,
    /// True if the solver's stopping tests passed.
    pub success: bool,
    /// Nonempty explanation of the stop.
    pub status: String,
    /// Number of completed optimizer iterations.
    pub iterations: usize,
}

/// A reusable optimization policy for the coordinator or one discipline.
pub trait SubproblemDriver: Send + Sync {
    /// Return the proposed endpoint in the supplied solver coordinates.
    ///
    /// # Errors
    /// Propagate evaluation errors. Return an unsuccessful outcome for a numerical stop.
    fn solve(&self, problem: Subproblem<'_>) -> Result<SubproblemOutcome>;
}

impl<F> SubproblemDriver for F
where
    F: Fn(Subproblem<'_>) -> Result<SubproblemOutcome> + Send + Sync,
{
    fn solve(&self, problem: Subproblem<'_>) -> Result<SubproblemOutcome> {
        self(problem)
    }
}

/// A named callback. Archives retain its name only.
#[derive(Clone, Serialize, Deserialize)]
pub struct NamedDriver {
    name: String,
    #[serde(skip)]
    driver: Option<Arc<dyn SubproblemDriver>>,
}

impl fmt::Debug for NamedDriver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("NamedDriver").field(&self.name).finish()
    }
}

/// Choose the numerical method for one level of coordination.
///
/// The default uses sequential quadratic programming (SQP) with damped
/// Broyden–Fletcher–Goldfarb–Shanno updates. A tight absolute cost
/// tolerance limits noise when an outer solve differentiates a local optimum.
///
/// The solver decision contains its iteration count, uncached evaluations,
/// elapsed seconds, final cost, largest residual violation and acceptance flag.
/// If a feasible SQP or retry trial stops on a numerical error or cannot find a
/// step, a separate first-order test can still verify stationarity. It
/// tests for feasible descent above 1e-6 in scaled coordinates. The active
/// set uses the smaller of the residual tolerance and 1e-8. The status keeps
/// both outcomes. The stationarity record contains the descent measure,
/// threshold, and active set tolerance. No check can override a work limit.
///
/// A solver iteration records its number, cost and physical point. These
/// records follow the history settings. Custom drivers supply only an endpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubproblemSolver {
    /// Sequential quadratic programming with numerical first derivatives.
    Sqp {
        /// Maximum optimizer steps. Default 300.
        max_iterations: usize,
        /// Nonnegative absolute cost change tolerance. Default 1e-14.
        objective_tolerance: f64,
    },
    /// Retry after an SQP numerical error, stall, or failure to find a step.
    /// COBYQA starts at the failed endpoint. Both solves share the evaluation
    /// cache and the coordinator's work limits. The retry can cost many extra
    /// rows. It can find a different local minimum. A numerical failure during
    /// the retry uses the same independent first-order test as SQP.
    SqpWithRetry {
        /// Maximum steps for each solver.
        max_iterations: usize,
        /// Nonnegative absolute SQP cost change tolerance.
        objective_tolerance: f64,
        /// Positive finite COBYQA initial radius in solver coordinates.
        initial_radius: f64,
        /// Positive COBYQA resolution at most the initial radius.
        final_radius: f64,
    },
    /// Derivative-free constrained optimization by quadratic approximations.
    Cobyqa {
        /// Maximum steps after interpolation starts.
        max_iterations: usize,
        /// Positive finite initial radius in solver coordinates.
        initial_radius: f64,
        /// Positive resolution at most the initial radius.
        final_radius: f64,
    },
    /// A named solver installed through [Self::custom].
    Custom(NamedDriver),
}

const DEFAULT_STEPS: usize = 300;
const DEFAULT_COST_TOLERANCE: f64 = 1e-14;

impl Default for SubproblemSolver {
    fn default() -> Self {
        Self::Sqp {
            max_iterations: DEFAULT_STEPS,
            objective_tolerance: DEFAULT_COST_TOLERANCE,
        }
    }
}

fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

#[derive(Default)]
struct SolverTrace {
    points: Vec<Vector>,
    stationarity: Option<[f64; 3]>,
    retryable: bool,
}

impl SubproblemSolver {
    pub(crate) fn is_default(&self) -> bool {
        matches!(
            self,
            Self::Sqp {
                max_iterations: DEFAULT_STEPS,
                objective_tolerance: DEFAULT_COST_TOLERANCE
            }
        )
    }

    /// Install a named driver. Supply it again when reusing archived options.
    pub fn custom(name: &str, driver: impl SubproblemDriver + 'static) -> Self {
        Self::Custom(NamedDriver {
            name: name.into(),
            driver: Some(Arc::new(driver)),
        })
    }

    /// Check the controls before calling the model.
    ///
    /// # Errors
    /// Rejects invalid thresholds, empty names and unbound callbacks.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Sqp {
                objective_tolerance,
                ..
            }
            | Self::SqpWithRetry {
                objective_tolerance,
                ..
            } if !objective_tolerance.is_finite() || *objective_tolerance < 0. => {
                Err(invalid("Invalid SQP objective tolerance."))
            }
            Self::Cobyqa {
                initial_radius,
                final_radius,
                ..
            }
            | Self::SqpWithRetry {
                initial_radius,
                final_radius,
                ..
            } => CobyqaOptions {
                initial_radius: *initial_radius,
                final_radius: *final_radius,
                ..Default::default()
            }
            .validate(),
            Self::Custom(policy) if policy.name.trim().is_empty() || policy.driver.is_none() => {
                Err(invalid("Supply a named subproblem driver before solving."))
            }
            _ => Ok(()),
        }
    }

    /// Display name recorded alongside the solver's decisions.
    pub fn name(&self) -> &str {
        match self {
            Self::Sqp { .. } => "sqp",
            Self::SqpWithRetry { .. } => "sqp_with_retry",
            Self::Cobyqa { .. } => "cobyqa",
            Self::Custom(policy) => &policy.name,
        }
    }

    fn run(
        &self,
        problem: Subproblem<'_>,
        counts: (usize, usize),
        history: HistoryOptions,
        trace: &mut SolverTrace,
        coords: &Coordinates<'_>,
    ) -> Result<SubproblemOutcome> {
        if let Self::Custom(policy) = self {
            return policy
                .driver
                .as_ref()
                .ok_or_else(|| invalid("Missing driver."))?
                .solve(problem);
        }
        let retain_history = history.retain_evaluations && history.history_limit != Some(0);
        let history_stride = history.history_stride;
        let history_limit = history.history_limit.filter(|&n| n > 0);
        let eval = RefCell::new(problem.evaluate);
        let mut cost = |z: ArrayView1<'_, f64>| Ok(eval.borrow_mut()(&z.to_owned())?.cost);
        let mut residuals = |z: ArrayView1<'_, f64>| {
            let v = eval.borrow_mut()(&z.to_owned())?;
            ConstraintResiduals::new(v.inequalities, v.equalities)
        };
        let mut constraints = if counts == (0, 0) {
            NonlinearConstraints::bound_only(&mut residuals)
        } else {
            NonlinearConstraints::new(
                &mut residuals,
                ConstraintTolerances::uniform(counts.0, counts.1, problem.tolerance)?,
            )?
        };
        let result = match *self {
            Self::Sqp {
                max_iterations,
                objective_tolerance,
            } => {
                let opts = SqpOptions {
                    hessian: SqpHessian::DampedBfgs,
                    common: ConstrainedOptions {
                        max_iterations,
                        retain_history,
                        history_stride,
                        history_limit,
                        ..Default::default()
                    },
                    objective_tolerance,
                    ..Default::default()
                };
                sequential_quadratic_programming(
                    &mut cost,
                    problem.start.view(),
                    problem.bounds,
                    &mut constraints,
                    &opts,
                    None,
                )?
            }
            // The first attempt of the retry policy uses a standalone SQP driver.
            Self::SqpWithRetry {
                max_iterations,
                initial_radius,
                final_radius,
                ..
            }
            | Self::Cobyqa {
                max_iterations,
                initial_radius,
                final_radius,
            } => {
                let opts = CobyqaOptions {
                    max_iterations,
                    initial_radius,
                    final_radius,
                    retain_history,
                    history_stride,
                    history_limit,
                    ..Default::default()
                };
                cobyqa(
                    &mut cost,
                    problem.start.view(),
                    problem.bounds,
                    &mut constraints,
                    &opts,
                    None,
                )?
            }
            Self::Custom(_) => unreachable!(),
        };
        for step in result.history {
            let x = coords.physical(&step.point)?;
            trace.points.push(Array1::from_iter(
                [step.iteration as f64, step.objective_value]
                    .into_iter()
                    .chain(x),
            ));
        }
        let mut status = result.status.as_str().to_owned();
        let mut success = result.success && result.feasible == Some(true);
        trace.retryable = matches!(
            result.status,
            OptimizationStatus::Stalled
                | OptimizationStatus::NumericalError
                | OptimizationStatus::NoFeasibleStep
        );
        if let Some(evidence) = result.stationarity_evidence
            && let Some(measure) = evidence.measure
            && measure.is_finite()
            && evidence.threshold.is_finite()
        {
            let t = if counts == (0, 0) {
                DEFAULT_CONSTRAINT_TOLERANCE
            } else {
                problem.tolerance
            };
            trace.stationarity = Some([measure, evidence.threshold, t.max(1e-8)]);
        }
        if matches!(self, Self::Sqp { .. } | Self::SqpWithRetry { .. })
            && matches!(
                result.status,
                OptimizationStatus::NumericalError | OptimizationStatus::NoFeasibleStep
            )
            && result.feasible == Some(true)
        {
            // A singular step model does not imply a feasible descent direction.
            // Test the physical constraints in a fresh linearization at the endpoint.
            let active = problem.tolerance.min(1e-8);
            let options = StationarityOptions {
                tolerance: Some(1e-6),
                active_set_tolerance: Some(active),
                ..Default::default()
            };
            let check = verify_constrained_stationarity(
                &mut cost,
                result.point.view(),
                problem.bounds,
                &mut constraints,
                &options,
                &StationarityCheck::default(),
            );
            match check {
                Ok(evidence)
                    if evidence.measure.is_some_and(f64::is_finite)
                        && evidence.threshold.is_finite() =>
                {
                    trace.stationarity =
                        Some([evidence.measure.unwrap(), evidence.threshold, active]);
                    success = evidence.stationary;
                    status.push_str(if success {
                        "+stationary"
                    } else {
                        "+not_stationary"
                    });
                }
                Ok(_) | Err(DesignOptError::Numerical(_)) => {
                    status.push_str("+stationarity_unavailable")
                }
                Err(err) => return Err(err),
            }
        }
        Ok(SubproblemOutcome {
            point: result.point,
            success,
            status,
            iterations: result.n_iterations,
        })
    }
}

/// Map just the free coordinates, with exact restoration of the start and bounds.
struct Coordinates<'a> {
    initial: &'a Vector,
    lower: &'a Vector,
    upper: &'a Vector,
    scales: &'a Vector,
    centered: bool,
    free: Vec<usize>,
    start: Vector,
    bounds: PointBounds,
}

impl<'a> Coordinates<'a> {
    fn new(
        initial: &'a Vector,
        lower: &'a Vector,
        upper: &'a Vector,
        scales: &'a Vector,
        centered: bool,
    ) -> Result<Option<Self>> {
        let n = initial.len();
        if [lower, upper, scales].iter().any(|a| a.len() != n) {
            return Err(invalid("Inconsistent subproblem widths."));
        }
        let mut free = Vec::new();
        let mut start = Vec::new();
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        for i in 0..n {
            let (x, l, h, d) = (initial[i], lower[i], upper[i], scales[i]);
            if !x.is_finite() || !(l..=h).contains(&x) || !d.is_finite() || d <= 0. {
                return Err(invalid("Invalid subproblem start, bounds or scale."));
            }
            if l == h {
                continue;
            }
            let origin = if centered { x } else { 0. };
            let z = (x - origin) / d;
            let a = crate::scaled_difference(l, origin, d);
            let b = crate::scaled_difference(h, origin, d);
            if !z.is_finite()
                || (x != origin && z == 0.)
                || l.is_finite() && !a.is_finite()
                || h.is_finite() && !b.is_finite()
                || a >= b
                || (x != l && z == a)
                || (x != h && z == b)
            {
                return Err(invalid("Unrepresentable subproblem start or bounds."));
            }
            free.push(i);
            start.push(z);
            lo.push(a);
            hi.push(b);
        }
        if free.is_empty() {
            return Ok(None);
        }
        let bounds = PointBounds::new(lo.into(), hi.into())?;
        Ok(Some(Self {
            initial,
            lower,
            upper,
            scales,
            centered,
            free,
            start: start.into(),
            bounds,
        }))
    }

    fn physical(&self, z: &Vector) -> Result<Vector> {
        if z.len() != self.free.len() {
            return Err(invalid("Wrong driver point width."));
        }
        let mut x = self.initial.clone();
        for (i, &j) in self.free.iter().enumerate() {
            let l = self.bounds.lower()[i];
            let h = self.bounds.upper()[i];
            let u = z[i];
            if !u.is_finite() || !(l..=h).contains(&u) {
                return Err(invalid("Driver point outside the subproblem bounds."));
            }
            x[j] = if u == self.start[i] {
                self.initial[j]
            } else if u == l {
                self.lower[j]
            } else if u == h {
                self.upper[j]
            } else {
                let origin = if self.centered { self.initial[j] } else { 0. };
                u.mul_add(self.scales[j], origin)
            };
            if !x[j].is_finite() || !(self.lower[j]..=self.upper[j]).contains(&x[j]) {
                return Err(invalid(
                    "Driver point cannot be mapped to a physical value.",
                ));
            }
        }
        Ok(x)
    }
}

impl Session<'_> {
    pub(crate) fn optimize(
        &mut self,
        owner: Option<usize>,
        start: &Vector,
        lower: &Vector,
        upper: &Vector,
        scales: &Vector,
        f: impl FnMut(&mut Self, &Vector) -> Result<Values>,
    ) -> Result<Vector> {
        let (x, success) = self.optimize_trial(owner, start, lower, upper, scales, f)?;
        if success {
            Ok(x)
        } else {
            Err(self.fail("subproblem_failed"))
        }
    }

    pub(crate) fn optimize_centered(
        &mut self,
        owner: Option<usize>,
        start: &Vector,
        lower: &Vector,
        upper: &Vector,
        scales: &Vector,
        f: impl FnMut(&mut Self, &Vector) -> Result<Values>,
    ) -> Result<Vector> {
        let coords = Coordinates::new(start, lower, upper, scales, true)?;
        let (x, success) = self.solve_block(owner, start, coords, f)?;
        if success {
            Ok(x)
        } else {
            Err(self.fail("subproblem_failed"))
        }
    }

    pub(crate) fn optimize_trial(
        &mut self,
        owner: Option<usize>,
        start: &Vector,
        lower: &Vector,
        upper: &Vector,
        scales: &Vector,
        f: impl FnMut(&mut Self, &Vector) -> Result<Values>,
    ) -> Result<(Vector, bool)> {
        let coords = Coordinates::new(start, lower, upper, scales, false)?;
        self.solve_block(owner, start, coords, f)
    }

    fn solve_block(
        &mut self,
        owner: Option<usize>,
        start: &Vector,
        coords: Option<Coordinates<'_>>,
        mut f: impl FnMut(&mut Self, &Vector) -> Result<Values>,
    ) -> Result<(Vector, bool)> {
        let label = match owner {
            None => "system".to_owned(),
            Some(d) => self.p.disciplines[d].name.clone(),
        };
        let solver = if owner.is_none() {
            self.options.system_solver.clone()
        } else {
            self.options
                .discipline_solvers
                .get(&label)
                .cloned()
                .unwrap_or_default()
        };
        solver.validate()?;
        let mut cache = BTreeMap::new();
        if let SubproblemSolver::SqpWithRetry {
            max_iterations,
            objective_tolerance,
            ..
        } = solver
        {
            let sqp = SubproblemSolver::Sqp {
                max_iterations,
                objective_tolerance,
            };
            let (end, accepted, retry) =
                self.attempt(&label, &sqp, start, coords.as_ref(), &mut f, &mut cache)?;
            if accepted || !retry {
                return Ok((end, accepted));
            }
            let c = coords
                .as_ref()
                .expect("only a free subproblem can require a retry");
            let next = Coordinates::new(&end, c.lower, c.upper, c.scales, c.centered)?;
            let (x, success, _) =
                self.attempt(&label, &solver, &end, next.as_ref(), &mut f, &mut cache)?;
            Ok((x, success))
        } else {
            let (x, success, _) =
                self.attempt(&label, &solver, start, coords.as_ref(), &mut f, &mut cache)?;
            Ok((x, success))
        }
    }

    fn attempt(
        &mut self,
        label: &str,
        solver: &SubproblemSolver,
        start: &Vector,
        coords: Option<&Coordinates<'_>>,
        f: &mut impl FnMut(&mut Self, &Vector) -> Result<Values>,
        cache: &mut BTreeMap<Vec<u64>, Values>,
    ) -> Result<(Vector, bool, bool)> {
        let begin = Instant::now();
        let tolerance = self.tolerance;
        let mut trace = SolverTrace::default();
        let history = self.options.history_options;
        let before = cache.len();
        let mut at = |x: &Vector| -> Result<Values> {
            let key: Vec<_> = x.iter().map(|u| u.to_bits()).collect();
            if let Some(v) = cache.get(&key) {
                return Ok(v.clone());
            }
            let v = f(self, x)?;
            if !v.cost.is_finite()
                || v.inequalities
                    .iter()
                    .chain(&v.equalities)
                    .any(|e| !e.is_finite())
            {
                return Err(DesignOptError::Evaluation(
                    "Nonfinite subproblem value.".into(),
                ));
            }
            cache.insert(key, v.clone());
            Ok(v)
        };
        let first = at(start)?;
        let counts = (first.inequalities.len(), first.equalities.len());
        let (end, success, status, iterations, method) = if let Some(c) = &coords {
            let mut failed = None;
            let mut evaluate = |z: &Array1<f64>| {
                if failed.is_none() {
                    match c.physical(z).and_then(|x| at(&x)) {
                        Ok(v) if (v.inequalities.len(), v.equalities.len()) == counts => {
                            return Ok(v);
                        }
                        Ok(_) => {
                            failed = Some(invalid("The subproblem changed its constraint widths."))
                        }
                        Err(error) => failed = Some(error),
                    }
                }
                Err(DesignOptError::Evaluation(
                    "Subproblem callback failed.".into(),
                ))
            };
            let problem = Subproblem {
                start: &c.start,
                bounds: &c.bounds,
                tolerance,
                evaluate: &mut evaluate,
            };
            let outcome = solver.run(problem, counts, history, &mut trace, c);
            // Even a driver that catches callback errors cannot turn them into success.
            if let Some(err) = failed {
                return Err(err);
            }
            let outcome = outcome?;
            if outcome.status.trim().is_empty() {
                return Err(invalid("An optimizer must supply its status."));
            }
            let end = c.physical(&outcome.point)?;
            let method = if matches!(solver, SubproblemSolver::SqpWithRetry { .. }) {
                "cobyqa_retry"
            } else {
                solver.name()
            };
            (
                end,
                outcome.success,
                outcome.status,
                outcome.iterations,
                method,
            )
        } else {
            let feasible = first.violation() <= tolerance;
            (
                start.clone(),
                feasible,
                if feasible { "fixed" } else { "infeasible" }.to_owned(),
                0,
                "fixed",
            )
        };
        // This request can charge new rows when a driver returns an untested endpoint.
        let last = at(&end)?;
        if (last.inequalities.len(), last.equalities.len()) != counts {
            return Err(invalid("Inconsistent endpoint constraint widths."));
        }
        let accepted = success && last.violation() <= tolerance;
        self.note(
            &format!("{label} {method} {status}"),
            &[
                iterations as f64,
                (cache.len() - before) as f64,
                begin.elapsed().as_secs_f64(),
                last.cost,
                last.violation(),
                f64::from(accepted),
            ],
        );
        self.note("physical start", &start.to_vec());
        if let Some(evidence) = trace.stationarity {
            self.note("stationarity", &evidence);
        }
        for row in trace.points {
            self.note("solver iteration", &row.to_vec());
        }
        self.note("physical endpoint", &end.to_vec());
        if let Some(c) = coords {
            self.note("coordinate scales", &c.scales.to_vec());
            if c.centered {
                self.note("coordinate origin", &c.initial.to_vec());
            }
        }
        if !last.inequalities.is_empty() {
            self.note("inequalities", &last.inequalities.to_vec());
        }
        if !last.equalities.is_empty() {
            self.note("equalities", &last.equalities.to_vec());
        }
        Ok((end, accepted, trace.retryable))
    }
}
