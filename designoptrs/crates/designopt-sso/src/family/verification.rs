//! Verify bounded family subproblems independently of the selected solver.
//!
//! Inequalities use `c <= tolerance`. Equalities use `abs(h) <= tolerance`. Optional hard linear rows
//! `A x <= b` and `E x = e` use the same allowance, and a nonfinite linear residual rejects the design.
//! Bounds and membership stay exact. Solver observations do not select the returned design.
//! The feasibility test of each check always evaluates its callbacks again. With the cost reuse of
//! `VerificationModel::reuse_evaluated_costs`, a check takes its cost from an earlier cost evaluation
//! of the same solve at the same design bits.
//!
//! The local solver needs finite rows, so at the solver boundary only an inactive `-inf` inequality becomes `-1` and a rejecting
//! `+inf` becomes `+1`. The checks read the raw residuals, and an infinite equality rejects the design.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, SequentialOptions,
    sequential_quadratic_programming,
};
use std::cell::{Cell, RefCell};

/// Default absolute allowance for family inequality and equality residuals.
pub const DEFAULT_FEASIBILITY_TOLERANCE: f64 = 1e-6;

/// Source selected after independently checking the start and final proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckSource {
    /// The final proposal strictly improves the verified start, or the start failed.
    Candidate,
    /// The verified start wins, including an exact cost tie.
    Incumbent,
    /// Neither checked design is available and feasible.
    None,
}

/// First failed decision in physical verification, in evaluation order.
///
/// The checks run in this order: a finite design of the bound width, the exact bounds, the hard linear rows,
/// region membership, the nonlinear residuals, and a finite cost. The serialized names are the DesignOptPy
/// values (`"invalid-design"`, `"bounds"`, `"nonfinite-linear-residual"`, `"linear-inequality"`,
/// `"linear-equality"`, `"membership"`, `"invalid-nonlinear-residual"`, `"nonlinear-inequality"`,
/// `"nonlinear-equality"`, `"invalid-cost"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectionReason {
    /// No finite design was supplied.
    InvalidDesign,
    /// A coordinate lies outside an exact bound.
    Bounds,
    /// A hard linear residual `A x - b` or `E x - e` is NaN or infinite. A finite design inside finite bounds
    /// gives a nonfinite residual only when a product overflows, for example the row `[f64::MAX, -f64::MAX]` at
    /// `[2, 1.5]` gives `inf - inf = NaN`. The rule is conservative: a point whose residual overflows is not
    /// accepted.
    NonfiniteLinearResidual,
    /// A hard linear inequality residual `a x - b` exceeds the feasibility tolerance.
    LinearInequality,
    /// An absolute hard linear equality residual `|e_row x - e|` exceeds the feasibility tolerance.
    LinearEquality,
    /// A region rejects the design independently of its score magnitude.
    Membership,
    /// An equality residual is infinite.
    InvalidNonlinearResidual,
    /// A raw inequality exceeds the feasibility tolerance.
    NonlinearInequality,
    /// An absolute equality residual exceeds the feasibility tolerance.
    NonlinearEquality,
    /// The checked cost is not finite.
    InvalidCost,
}

/// One independently verified design and the physical evidence that was available.
/// Missing residuals mean an earlier decision prevented their evaluation.
#[derive(Debug, Clone, Serialize)]
pub struct SubproblemCheck {
    /// Finite checked vector, or the unavailable proposal.
    pub design: Option<Array1<f64>>,
    /// True exactly when all physical checks and the finite cost passed.
    pub accepted: bool,
    /// First rejection, absent for an accepted design.
    pub rejection_reason: Option<RejectionReason>,
    /// Finite cost, available only after acceptance. The check recomputes it, or recalls the cost
    /// that the same solve evaluated at the same design (`FamilyOptimizationOptions::reuse_evaluated_costs`).
    pub cost: Option<f64>,
    /// Raw inequality residuals. Signed infinities retain their physical meanings.
    pub inequality: Option<Vec<f64>>,
    /// Raw equality residuals, before taking absolute values.
    pub equality: Option<Vec<f64>>,
    /// Hard linear inequality residuals `A x - b`, without placeholders, when the subproblem has such rows and
    /// the check reached the linear step. None for a subproblem without inequality rows or a check that stopped
    /// earlier. A value at or below the feasibility tolerance passes.
    pub linear_inequality: Option<Vec<f64>>,
    /// Hard linear equality residuals `E x - e`, before taking absolute values, under the rule of
    /// `linear_inequality`.
    pub linear_equality: Option<Vec<f64>>,
}

/// Selection evidence that remains available without a solver history.
#[derive(Debug, Clone, Serialize)]
pub struct SubproblemEvidence {
    /// Selected checked source.
    pub source: CheckSource,
    /// Check of the final solver proposal.
    pub candidate: Option<SubproblemCheck>,
    /// Check of the supplied or prepared start.
    pub incumbent: Option<SubproblemCheck>,
    /// Group-preparation or ordinary stop explanation, when no pair of checks ran.
    pub reason: Option<SubproblemStopReason>,
}

/// Why a family subproblem has no complete pair of checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SubproblemStopReason {
    /// The caller cancelled the family search.
    Cancelled,
    /// The evaluation budget ended the family search.
    EvaluationBudget,
    /// A group of this assignment is certified infeasible.
    CertifiedInfeasibleGroup,
    /// The search found no design for a group. This does not prove infeasibility.
    SearchMissGroup,
}

impl SubproblemEvidence {
    /// Describe an unavailable solve without inventing a checked design or residual.
    pub fn unavailable(reason: SubproblemStopReason) -> Self {
        Self {
            source: CheckSource::None,
            candidate: None,
            incumbent: None,
            reason: Some(reason),
        }
    }
}

/// One completion vocabulary for discrete family operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FamilyStopReason {
    /// Every requested entry was processed. This does not prove global optimality.
    Completed,
    /// The explicit operation budget prevented the next entry.
    EvaluationBudget,
    /// A caller predicate stopped the operation.
    Cancelled,
}

/// Select the same ranking rule for retained witnesses and random sampled groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SampleRanking {
    /// Prefer the deepest worst member margin.
    #[default]
    WorstCase,
    /// Prefer the negative magnitude of the aggregate deficit score.
    Cumulative,
}

/// Mutable scalar objective on a finite local or packed design vector.
pub type FamilyObjective<'a> = dyn FnMut(ArrayView1<'_, f64>) -> Result<f64> + 'a;
/// Mutable inequality-only physical callback on one component design.
pub type VariantConstraint<'a> = dyn FnMut(ArrayView1<'_, f64>) -> Result<Vec<f64>> + 'a;
/// Mutable physical residual callback on the complete family design and its assignment.
pub type CompleteFamilyConstraint<'a> =
    dyn FnMut(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<FamilyConstraints> + 'a;
/// Mutable custom score on one sample-major batch. Return one non-NaN score per row.
pub type CommonScore<'a> = dyn FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>> + 'a;
/// Optional finite guidance residuals for a common-design solver.
pub type MembershipResidual<'a> =
    dyn FnMut(ArrayView1<'_, f64>, &[&dyn CandidateRegion]) -> Result<Vec<f64>> + 'a;

/// Callbacks for one bounded subproblem. Raw verification stays separate from solver views.
pub(super) struct VerificationModel<'a> {
    pub bounds: &'a DesignBox,
    pub tolerance: f64,
    /// Validated hard linear inequality rows `A x <= b` of the subproblem design, one column per coordinate.
    /// The solver receives them as residual columns after the raw ones (`solver_residuals`); the checks
    /// apply them with `tolerance` after the bounds.
    pub linear_inequalities: Option<&'a LinearInequalities>,
    /// Validated hard linear equality rows `E x = e`, under the rule of `linear_inequalities`.
    pub linear_equalities: Option<&'a LinearEqualities>,
    pub objective: &'a mut FamilyObjective<'a>,
    pub residuals: &'a mut SubproblemResidualFunction<'a>,
    pub membership: &'a mut dyn FnMut(ArrayView1<'_, f64>) -> Result<bool>,
    /// Called before each start and proposal check. The caller drops the point memos that serve the
    /// solver, so the feasibility test of each check observes the regions and the physical callbacks
    /// again and stays independent of the solver.
    pub fresh_check: &'a mut dyn FnMut(),
    /// Let the start and proposal checks take the cost of their design from `EvaluatedCosts`, the
    /// costs that this solve already evaluated at the same design bits. False evaluates the cost of
    /// each check again, so the checks are fully independent.
    pub reuse_evaluated_costs: bool,
}

/// Costs that one bounded solve evaluated, each with the exact bits of its design.
///
/// Behavior: when enabled, every cost evaluation of the solve adds one row: the solver requests, the
/// observations of an adapter or a native search, and the cost step of a check. `recall` returns the
/// newest stored cost of a design with the same bits, or None. When disabled, the memo stays empty.
///
/// Theory: the start and the final proposal are designs that the solver usually evaluated, and the
/// checks need the cost of exactly these two designs. A design matches only with the same bits, so for
/// a deterministic cost a stored value equals the value of a new call. The memo is a log of `d + 1`
/// numbers per cost evaluation for `d` coordinates. It lives for one solve, and each check scans it once.
struct EvaluatedCosts {
    enabled: bool,
    /// One row per stored cost: the `width` design coordinates, then the cost.
    rows: Vec<f64>,
    /// Number of coordinates of one design.
    width: usize,
}

impl EvaluatedCosts {
    /// Rows reserved at the first record, so that a short solve grows the log without new allocations.
    const FIRST_ROWS: usize = 64;

    /// Start an empty memo for designs of `width` coordinates. `enabled` false keeps it empty.
    fn new(enabled: bool, width: usize) -> Self {
        Self {
            enabled,
            rows: Vec::new(),
            width,
        }
    }

    /// Store the cost of one design of the memo width, when the memo is enabled.
    fn record(&mut self, design: ArrayView1<'_, f64>, cost: f64) {
        if !self.enabled || design.len() != self.width {
            return;
        }
        if self.rows.capacity() == 0 {
            self.rows.reserve(Self::FIRST_ROWS * (self.width + 1));
        }
        match design.as_slice() {
            Some(values) => self.rows.extend_from_slice(values),
            None => self.rows.extend(design.iter().copied()),
        }
        self.rows.push(cost);
    }

    /// Return the newest stored cost of a design with the same bits, or None.
    fn recall(&self, design: ArrayView1<'_, f64>) -> Option<f64> {
        if self.rows.is_empty() || design.len() != self.width {
            return None;
        }
        let key: Vec<u64> = design.iter().map(|value| value.to_bits()).collect();
        self.rows
            .chunks_exact(self.width + 1)
            .rev()
            .find(|row| {
                row[..self.width]
                    .iter()
                    .zip(&key)
                    .all(|(value, bits)| value.to_bits() == *bits)
            })
            .map(|row| row[self.width])
    }
}

/// Require a finite nonnegative absolute residual tolerance.
pub fn validate_feasibility_tolerance(tolerance: f64) -> Result<()> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "feasibility_tolerance must be finite and nonnegative".into(),
        ));
    }
    Ok(())
}

/// Reject NaN residuals while retaining inactive and rejected infinite inequalities.
pub(super) fn validate_residuals(values: &FamilyConstraints) -> Result<()> {
    if values
        .inequalities
        .iter()
        .chain(&values.equalities)
        .any(|value| value.is_nan())
    {
        return Err(DesignOptError::Evaluation(
            "family constraint residuals must not contain NaN".into(),
        ));
    }
    Ok(())
}

/// Return the linear residuals `matrix * x - rhs` of one design, without placeholders.
///
/// Input: validated rows with one column per design coordinate and a design of that width. Output: one
/// residual per row; a value at or below zero satisfies an inequality row. A finite design can give a
/// nonfinite residual when a product overflows; the value is returned as computed.
fn linear_residuals(
    matrix: &Array2<f64>,
    rhs: &Array1<f64>,
    point: ArrayView1<'_, f64>,
) -> Vec<f64> {
    matrix
        .dot(&point)
        .iter()
        .zip(rhs)
        .map(|(product, offset)| product - offset)
        .collect()
}

/// Check one design against optional hard linear rows and return the first failure and the residuals.
///
/// Inputs: a finite design of the row width, the optional inequality rows `A x <= b` and equality rows
/// `E x = e`, and the nonnegative feasibility tolerance. Output: None when the design passes, else
/// `NonfiniteLinearResidual` (a NaN or infinite residual), `LinearInequality` (an inequality residual above
/// the tolerance), or `LinearEquality` (an absolute equality residual above it), in this order; then the
/// inequality and the equality residuals, None for an absent group. Every family step applies this one rule,
/// so a design that one step accepts passes every later check of the same rows.
pub(super) fn linear_check(
    point: ArrayView1<'_, f64>,
    inequalities: Option<&LinearInequalities>,
    equalities: Option<&LinearEqualities>,
    tolerance: f64,
) -> (Option<RejectionReason>, Option<Vec<f64>>, Option<Vec<f64>>) {
    let inequality = inequalities.map(|rows| linear_residuals(&rows.matrix, &rows.rhs, point));
    let equality = equalities.map(|rows| linear_residuals(&rows.matrix, &rows.rhs, point));
    let all = || inequality.iter().chain(equality.iter()).flatten();
    let reason = if all().any(|value| !value.is_finite()) {
        Some(RejectionReason::NonfiniteLinearResidual)
    } else if inequality.iter().flatten().any(|&value| value > tolerance) {
        Some(RejectionReason::LinearInequality)
    } else if equality
        .iter()
        .flatten()
        .any(|value| value.abs() > tolerance)
    {
        Some(RejectionReason::LinearEquality)
    } else {
        None
    };
    (reason, inequality, equality)
}

/// Replace a nonfinite linear solver column by `+1.0`, a violated row.
///
/// The placeholder keeps the solver arithmetic finite, because the residual validation rejects NaN and the
/// sequential quadratic programming needs finite rows. It carries the conservative verdict of the check:
/// the check computes the residuals again without placeholders and rejects such a point with
/// `NonfiniteLinearResidual`.
fn finite_linear_column(value: f64) -> f64 {
    if value.is_finite() { value } else { 1.0 }
}

impl VerificationModel<'_> {
    /// Return the solver view of the residuals: the raw residuals, then the hard linear rows.
    ///
    /// Input: one design of the subproblem width. Output: the raw inequality residuals followed by the linear
    /// inequality residuals `A x - b`, and the raw equality residuals followed by `E x - e`. The raw columns
    /// keep their positions. A nonfinite linear column becomes `+1.0` (`finite_linear_column`). The width
    /// probe, the native sequential quadratic programming, and `observe` read this view, so every solver path
    /// sees the rows; `check` keeps the raw and the linear residuals apart.
    fn solver_residuals(&mut self, point: ArrayView1<'_, f64>) -> Result<FamilyConstraints> {
        let mut values = (self.residuals)(point)?;
        if let Some(rows) = self.linear_inequalities {
            values.inequalities.extend(
                linear_residuals(&rows.matrix, &rows.rhs, point)
                    .into_iter()
                    .map(finite_linear_column),
            );
        }
        if let Some(rows) = self.linear_equalities {
            values.equalities.extend(
                linear_residuals(&rows.matrix, &rows.rhs, point)
                    .into_iter()
                    .map(finite_linear_column),
            );
        }
        Ok(values)
    }

    /// Check exact bounds, the hard linear rows, and membership before raw residuals, then take the true cost.
    ///
    /// Input: the design to check, or None for an unavailable proposal, and the costs of this solve.
    /// Output: the check record with the first rejection reason, or the accepted cost.
    /// The order is a finite design, the exact bounds, the linear rows (`linear_check`), membership, the raw
    /// residuals, and the cost. Every check that reaches the linear step records the linear residuals.
    /// The point memos of the caller are dropped first, so the feasibility test (bounds, linear rows,
    /// membership, and residuals) reuses no stored solver observation. The cost comes from `costs` when it
    /// holds the design; otherwise the cost function runs, and its value is stored for a later check.
    fn check(
        &mut self,
        point: Option<&Array1<f64>>,
        costs: &mut EvaluatedCosts,
    ) -> Result<SubproblemCheck> {
        (self.fresh_check)();
        let mut checked = SubproblemCheck {
            design: point.cloned(),
            accepted: false,
            rejection_reason: Some(RejectionReason::InvalidDesign),
            cost: None,
            inequality: None,
            equality: None,
            linear_inequality: None,
            linear_equality: None,
        };
        let Some(point) = point else {
            return Ok(checked);
        };
        if point.len() != self.bounds.dimension() {
            return Err(DesignOptError::InvalidInput(
                "optimizer design width does not match the subproblem".into(),
            ));
        }
        if point.iter().any(|value| !value.is_finite()) {
            return Ok(checked);
        }
        if point
            .iter()
            .enumerate()
            .any(|(i, &value)| value < self.bounds.lower()[i] || value > self.bounds.upper()[i])
        {
            checked.rejection_reason = Some(RejectionReason::Bounds);
            return Ok(checked);
        }
        let (linear_rejection, linear_inequality, linear_equality) = linear_check(
            point.view(),
            self.linear_inequalities,
            self.linear_equalities,
            self.tolerance,
        );
        checked.linear_inequality = linear_inequality;
        checked.linear_equality = linear_equality;
        if linear_rejection.is_some() {
            checked.rejection_reason = linear_rejection;
            return Ok(checked);
        }
        if !(self.membership)(point.view())? {
            checked.rejection_reason = Some(RejectionReason::Membership);
            return Ok(checked);
        }
        let residuals = (self.residuals)(point.view())?;
        validate_residuals(&residuals)?;
        let rejection = if residuals.equalities.iter().any(|value| !value.is_finite()) {
            Some(RejectionReason::InvalidNonlinearResidual)
        } else if residuals
            .inequalities
            .iter()
            .any(|&value| value > self.tolerance)
        {
            Some(RejectionReason::NonlinearInequality)
        } else if residuals
            .equalities
            .iter()
            .any(|value| value.abs() > self.tolerance)
        {
            Some(RejectionReason::NonlinearEquality)
        } else {
            None
        };
        checked.inequality = Some(residuals.inequalities);
        checked.equality = Some(residuals.equalities);
        if rejection.is_some() {
            checked.rejection_reason = rejection;
            return Ok(checked);
        }
        let cost = match costs.recall(point.view()) {
            Some(cost) => cost,
            None => {
                let cost = (self.objective)(point.view())?;
                costs.record(point.view(), cost);
                cost
            }
        };
        if !cost.is_finite() {
            checked.rejection_reason = Some(RejectionReason::InvalidCost);
            return Ok(checked);
        }
        checked.accepted = true;
        checked.rejection_reason = None;
        checked.cost = Some(cost);
        Ok(checked)
    }

    /// Observe one solver query without choosing it as the returned design.
    /// Its checked cost goes into `costs`, so a later check of the same design can reuse it.
    /// The trial residuals are the solver view of `solver_residuals`, so its violation includes the hard
    /// linear rows.
    fn observe(&mut self, point: &Array1<f64>, costs: &mut EvaluatedCosts) -> Result<FamilyTrial> {
        if point.len() != self.bounds.dimension()
            || point.iter().enumerate().any(|(i, &value)| {
                !value.is_finite()
                    || value < self.bounds.lower()[i]
                    || value > self.bounds.upper()[i]
            })
        {
            return Err(DesignOptError::InvalidInput(
                "solver queries must be finite in-bound vectors of the subproblem width".into(),
            ));
        }
        let raw = self.solver_residuals(point.view())?;
        validate_residuals(&raw)?;
        let member = (self.membership)(point.view())?;
        let objective = (self.objective)(point.view())?;
        if objective.is_nan() || objective == f64::NEG_INFINITY {
            return Err(DesignOptError::Evaluation(
                "optimizer objective must not contain NaN or negative infinity".into(),
            ));
        }
        costs.record(point.view(), objective);
        let violation = constraint_violation(&raw, self.tolerance, self.tolerance)?;
        Ok(FamilyTrial {
            design: point.clone(),
            objective,
            feasible: member && violation == 0.0 && objective.is_finite(),
            violation: if member { violation } else { f64::INFINITY },
            inequality: raw.inequalities,
            equality: raw.equalities,
        })
    }
}

/// Independently checked subproblem result, including raw solver output and optional history.
pub(super) struct VerifiedSubproblem {
    pub design: Option<Array1<f64>>,
    pub cost: Option<f64>,
    pub evidence: SubproblemEvidence,
    pub search: ContinuousSearchResult,
    pub output: Option<ContinuousOptimizerOutput>,
}

/// Evaluations of an allowance that the final checks of the start and the proposal need.
const FINAL_CHECK_EVALUATIONS: usize = 2;

/// Solve one bounded subproblem, then verify only its start and final proposal.
/// Native derivative queries and adapter observations never become implicit final proposals.
///
/// With an evaluation allowance, the search stops `FINAL_CHECK_EVALUATIONS` evaluations early, and the
/// native searches receive that smaller allowance, so they return their own best design. The checks of
/// the start and the proposal then use the two reserved evaluations, also after the search reached its
/// share. A search that used its whole share therefore still leaves a checked design when it found one.
/// The termination stays `EvaluationLimit`, because the allowance cut the search short. Cancellation
/// skips the checks. An allowance below two checks the start only, or nothing.
///
/// Every solver path sees the hard linear rows of the model as residual columns after the raw ones
/// (`VerificationModel::solver_residuals`); the checks apply them with the tolerance, after the bounds.
///
/// The native sequential quadratic programming path first evaluates the residuals at the start to learn
/// the row counts. The solver's first residual request at that same start reuses these values; it is
/// still admitted and counted. The feasibility test of the start and proposal checks always evaluates
/// the membership and residual callbacks again.
///
/// With `model.reuse_evaluated_costs`, a check takes its cost from the costs that this solve already
/// evaluated at the same design bits (`EvaluatedCosts`), so it does not call the cost function again.
/// The check request is still admitted and counted, so `evaluations` and the termination do not change;
/// only the cost callback count drops. The reuse assumes a deterministic cost. Without the option, each
/// check evaluates the cost again, so the checks are fully independent of the solver observations.
pub(super) fn solve_subproblem<R: Rng>(
    model: VerificationModel<'_>,
    initial: &Array1<f64>,
    options: &ContinuousSearchOptions,
    rng: &mut R,
    mut adapter: Option<&mut dyn FamilyContinuousOptimizer>,
    cancellation: &mut Option<&mut dyn FnMut() -> bool>,
) -> Result<VerifiedSubproblem> {
    options.validate()?;
    validate_feasibility_tolerance(model.tolerance)?;
    if initial.len() != model.bounds.dimension()
        || initial.iter().enumerate().any(|(i, &value)| {
            !value.is_finite() || value < model.bounds.lower()[i] || value > model.bounds.upper()[i]
        })
    {
        return Err(DesignOptError::InvalidInput(
            "initial_design must be a finite vector inside the subproblem bounds".into(),
        ));
    }
    let bounds = model.bounds;
    let tolerance = model.tolerance;
    let mut costs = EvaluatedCosts::new(model.reuse_evaluated_costs, bounds.dimension());
    let calls = RefCell::new(model);
    let evaluated = Cell::new(0_usize);
    let stop = Cell::new(FamilyTermination::Complete);
    let cancel = RefCell::new(cancellation);
    let search_limit = options
        .maximum_evaluations
        .map(|limit| limit.saturating_sub(FINAL_CHECK_EVALUATIONS));
    let admit = || -> Result<()> {
        if cancel
            .borrow_mut()
            .as_mut()
            .is_some_and(|callback| callback())
        {
            stop.set(FamilyTermination::Cancelled);
        } else if search_limit.is_some_and(|limit| evaluated.get() >= limit) {
            stop.set(FamilyTermination::EvaluationLimit);
        }
        if stop.get() != FamilyTermination::Complete {
            return Err(DesignOptError::Evaluation(
                "family solver stopped before another callback".into(),
            ));
        }
        evaluated.set(
            evaluated
                .get()
                .checked_add(1)
                .ok_or_else(|| DesignOptError::Numerical("family solver count overflow".into()))?,
        );
        Ok(())
    };
    let mut history = options.retain_history.then(Vec::new);
    let mut iterations = 0;
    let mut output = None;
    let solved: Result<Option<Array1<f64>>> = if let Some(adapter) = adapter.as_mut() {
        let mut observe = |point: ArrayView1<'_, f64>| {
            if let Err(error) = admit() {
                if stop.get() != FamilyTermination::Complete {
                    return Ok(None);
                }
                return Err(error);
            }
            let trial = calls.borrow_mut().observe(&point.to_owned(), &mut costs)?;
            if let Some(history) = history.as_mut() {
                history.push(trial.clone());
            }
            Ok(Some(trial))
        };
        let result = adapter.optimize(
            ContinuousOptimizerRequest {
                bounds,
                initial_designs: std::slice::from_ref(initial),
                options,
                feasibility_tolerance: tolerance,
            },
            rng,
            &mut observe,
        );
        result.map(|raw| {
            let proposal = raw.proposal.clone();
            output = Some(raw);
            proposal
        })
    } else if options.method == ContinuousSearchMethod::SequentialQuadraticProgramming {
        (|| {
            if options.maximum_iterations == 0 || bounds.lower() == bounds.upper() {
                return Ok(Some(initial.clone()));
            }
            admit()?;
            // The width probe evaluates the residuals at the start. The solver's first residual request
            // at the same start reuses these values once: that request is still admitted and counted,
            // so `evaluations` and the termination do not change. The start and proposal checks below
            // evaluate again, so they stay independent of the solver observations.
            let probe = RefCell::new(Some(calls.borrow_mut().solver_residuals(initial.view())?));
            let widths = {
                let values = probe.borrow();
                let values = values.as_ref().expect("probe values exist");
                validate_residuals(values)?;
                (values.inequalities.len(), values.equalities.len())
            };
            let mut objective = |point: ArrayView1<'_, f64>| {
                admit()?;
                let value = (calls.borrow_mut().objective)(point)?;
                if value.is_nan() || value == f64::NEG_INFINITY {
                    return Err(DesignOptError::Evaluation(
                        "optimizer objective must not contain NaN or negative infinity".into(),
                    ));
                }
                costs.record(point, value);
                Ok(value)
            };
            let mut residuals = |point: ArrayView1<'_, f64>| {
                admit()?;
                let at_start = point
                    .iter()
                    .zip(initial)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                let reused = if at_start { probe.take() } else { None };
                let values = match reused {
                    Some(values) => values,
                    None => calls.borrow_mut().solver_residuals(point)?,
                };
                validate_residuals(&values)?;
                if (values.inequalities.len(), values.equalities.len()) != widths {
                    return Err(DesignOptError::Evaluation(
                        "family constraint widths changed during a solve".into(),
                    ));
                }
                let finite = values.inequalities.into_iter().map(|value| {
                    if value == f64::NEG_INFINITY {
                        -1.0
                    } else if value == f64::INFINITY {
                        1.0
                    } else {
                        value
                    }
                });
                ConstraintResiduals::new(
                    Array1::from_iter(finite),
                    Array1::from_vec(values.equalities),
                )
            };
            let mut constraints = if widths == (0, 0) {
                // A family with only exact box bounds has no nonlinear residual rows.
                // Keep the selected SQP algorithm and its actual objective unchanged.
                NonlinearConstraints::bound_only(&mut residuals)
            } else {
                NonlinearConstraints::new(
                    &mut residuals,
                    ConstraintTolerances::uniform(widths.0, widths.1, tolerance)?,
                )?
            }
            // A family model can reject a design with an infinite value. This adapter owns that signal.
            .with_rejection();
            // The solver's own row budget ends it with its accepted design before the share runs out.
            let settings = SequentialOptions {
                common: designopt_point::constrained::ConstrainedOptions {
                    max_iterations: options.maximum_iterations,
                    max_evaluations: search_limit
                        .map(|limit| limit.saturating_sub(evaluated.get())),
                    retain_history: options.retain_history,
                    ..Default::default()
                },
                ..Default::default()
            };
            // Copy the same finite endpoints into the point solver's broader bounds type.
            // Physical verification below still uses the original exact family bounds.
            let solver_bounds = PointBounds::from(bounds);
            let result = sequential_quadratic_programming(
                &mut objective,
                initial.view(),
                &solver_bounds,
                &mut constraints,
                &settings,
                None,
            )?;
            iterations = result.n_iterations;
            // A solver stopped by its row budget reached the search share of the allowance.
            if result.budget_exhausted {
                stop.set(FamilyTermination::EvaluationLimit);
            }
            output = Some(ContinuousOptimizerOutput {
                proposal: Some(result.point.clone()),
                reported_iterations: Some(result.n_iterations),
                detail: Some(result.message),
            });
            Ok(Some(result.point))
        })()
    } else {
        // The search's own row budget ends it with its best design before the share runs out.
        let mut native_options = options.clone();
        native_options.maximum_evaluations = search_limit;
        let result = search_bounded(
            bounds,
            std::slice::from_ref(initial),
            &native_options,
            rng,
            |point| {
                admit()?;
                let trial = calls.borrow_mut().observe(point, &mut costs)?;
                if let Some(history) = history.as_mut() {
                    history.push(trial.clone());
                }
                Ok((trial.objective, trial.feasible, trial.violation))
            },
            None,
        );
        result.map(|run| {
            iterations = run.iterations;
            // A search stopped by its row budget reached the search share of the allowance.
            if run.termination == FamilyTermination::EvaluationLimit {
                stop.set(FamilyTermination::EvaluationLimit);
            }
            run.best.or(run.best_proposal).map(|trial| trial.design)
        })
    };
    let proposal = match solved {
        Ok(proposal) => proposal,
        Err(_) if stop.get() != FamilyTermination::Complete => None,
        Err(error) => return Err(error),
    };
    if proposal
        .as_ref()
        .is_some_and(|point| point.len() != bounds.dimension())
    {
        return Err(DesignOptError::InvalidInput(
            "optimizer design width does not match the subproblem".into(),
        ));
    }
    let mut evidence = SubproblemEvidence::unavailable(match stop.get() {
        FamilyTermination::Cancelled => SubproblemStopReason::Cancelled,
        _ => SubproblemStopReason::EvaluationBudget,
    });
    // The checks use the complete allowance, which includes the two reserved evaluations.
    // A check whose cost comes from `costs` is still admitted here, so the count does not change.
    let admit_check = || -> Result<bool> {
        if cancel
            .borrow_mut()
            .as_mut()
            .is_some_and(|callback| callback())
        {
            stop.set(FamilyTermination::Cancelled);
            return Ok(false);
        }
        if options
            .maximum_evaluations
            .is_some_and(|limit| evaluated.get() >= limit)
        {
            stop.set(FamilyTermination::EvaluationLimit);
            return Ok(false);
        }
        evaluated.set(
            evaluated
                .get()
                .checked_add(1)
                .ok_or_else(|| DesignOptError::Numerical("family solver count overflow".into()))?,
        );
        Ok(true)
    };
    if stop.get() != FamilyTermination::Cancelled {
        let incumbent = if admit_check()? {
            Some(calls.borrow_mut().check(Some(initial), &mut costs)?)
        } else {
            None
        };
        let candidate = if proposal.is_none() {
            Some(calls.borrow_mut().check(None, &mut costs)?)
        } else if stop.get() != FamilyTermination::Cancelled && admit_check()? {
            Some(calls.borrow_mut().check(proposal.as_ref(), &mut costs)?)
        } else {
            None
        };
        evidence = SubproblemEvidence {
            source: CheckSource::None,
            incumbent,
            candidate,
            reason: match stop.get() {
                FamilyTermination::Complete => None,
                FamilyTermination::Cancelled => Some(SubproblemStopReason::Cancelled),
                _ => Some(SubproblemStopReason::EvaluationBudget),
            },
        };
        if evidence
            .incumbent
            .as_ref()
            .is_some_and(|check| check.accepted)
        {
            evidence.source = CheckSource::Incumbent;
        }
        if let Some(candidate) = evidence.candidate.as_ref().filter(|check| check.accepted) {
            let incumbent_cost = evidence
                .incumbent
                .as_ref()
                .and_then(|check| check.cost)
                .unwrap_or(f64::INFINITY);
            if candidate.cost.is_some_and(|cost| cost < incumbent_cost) {
                evidence.source = CheckSource::Candidate;
            }
        }
    }
    let selected = match evidence.source {
        CheckSource::Candidate => evidence.candidate.as_ref(),
        CheckSource::Incumbent => evidence.incumbent.as_ref(),
        CheckSource::None => None,
    };
    let design = selected.and_then(|check| check.design.clone());
    let cost = selected.and_then(|check| check.cost);
    let best = selected.map(|check| FamilyTrial {
        design: check.design.clone().expect("accepted design exists"),
        objective: check.cost.expect("accepted cost exists"),
        feasible: true,
        violation: 0.0,
        inequality: check.inequality.clone().unwrap_or_default(),
        equality: check.equality.clone().unwrap_or_default(),
    });
    Ok(VerifiedSubproblem {
        design,
        cost,
        evidence,
        output,
        search: ContinuousSearchResult {
            best,
            best_proposal: None,
            evaluations: evaluated.get(),
            iterations,
            termination: stop.get(),
            history,
        },
    })
}

impl Serialize for FamilyStopReason {
    /// Preserve the public hyphenated stop words without native enum-tag normalization.
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(match self {
            Self::Completed => "completed",
            Self::EvaluationBudget => "evaluation-budget",
            Self::Cancelled => "cancelled",
        })
    }
}

impl Serialize for RejectionReason {
    /// Preserve the documented rejection vocabulary in every evidence serializer.
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(match self {
            Self::InvalidDesign => "invalid-design",
            Self::Bounds => "bounds",
            Self::NonfiniteLinearResidual => "nonfinite-linear-residual",
            Self::LinearInequality => "linear-inequality",
            Self::LinearEquality => "linear-equality",
            Self::Membership => "membership",
            Self::InvalidNonlinearResidual => "invalid-nonlinear-residual",
            Self::NonlinearInequality => "nonlinear-inequality",
            Self::NonlinearEquality => "nonlinear-equality",
            Self::InvalidCost => "invalid-cost",
        })
    }
}
