//! Share scalar callback accounting and public-boundary validation between point methods.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2, Axis};

use crate::accounting::{EvaluationBudget, EvaluationLedger, EvaluationReservation};
use crate::{EvaluationCounts, PointBounds};

/// Evaluate one scalar objective at one finite design vector, or at a batch of design rows.
///
/// Implementations can hold mutable state, and every closure
/// `FnMut(ArrayView1<f64>) -> Result<f64>` is an `Objective`. Each `evaluate` call evaluates one
/// design. Return an error for a callback failure; the solver passes it through. The selected
/// method defines its accepted scalar domain: smooth local methods require finite values, and
/// other methods document their rejection and invalid-observation signals.
///
/// # Row batches
///
/// A solver often holds several independent designs at once: a population generation, the probes
/// of a finite-difference stencil, or a complete coordinate poll. By default the solver still calls
/// `evaluate` once per design, and each call is one counted objective batch with one row.
/// An implementation that returns true from `accepts_row_batches` receives each such batch in one
/// `evaluate_rows` call instead (a row-batch callback). That call is one counted objective batch
/// with all its rows. The callback can then evaluate the rows in one vectorized model call or on
/// threads of its own. The solvers stay single-threaded and keep their admission rules.
/// [`RowBatchObjective`] adapts a closure over design rows.
///
/// # Examples
///
/// ```
/// use designopt_point::Objective;
/// use ndarray::{ArrayView1, array};
///
/// let mut sphere = |x: ArrayView1<'_, f64>| -> designopt_core::Result<f64> { Ok(x.dot(&x)) };
/// assert_eq!(sphere.evaluate(array![1.0, 2.0].view())?, 5.0);
/// assert!(!sphere.accepts_row_batches());
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub trait Objective {
    /// Evaluate `point`, with one finite coordinate per design dimension, and return its scalar.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64>;

    /// Tell [`crate::ObjectiveEvaluator`] whether positive infinity marks a domain exclusion.
    ///
    /// The default is false for raw objectives. Return true only for validated values such
    /// as the sum from [`crate::CompositeProblem`]. NaN and negative infinity remain errors.
    fn allows_positive_infinity(&self) -> bool {
        false
    }

    /// Report whether solvers send complete batches of independent designs to `evaluate_rows`.
    ///
    /// The default `false` keeps one `evaluate` call and one counted objective batch per design.
    /// With `true`, the designs, the random stream, and the accepted values stay the same for a
    /// deterministic model. The batch counts (`objective_batches`) fall to one per batch. The whole
    /// batch runs before the solver checks any value, so a failing or nonfinite row does not stop
    /// the later rows of its batch, and those rows stay counted.
    fn accepts_row_batches(&self) -> bool {
        false
    }

    /// Evaluate each row of `points` as one design and return one scalar per row, in row order.
    ///
    /// Each row has one finite coordinate per design dimension. The default calls `evaluate` once
    /// per row and stops at the first error. Solvers call this method only when
    /// `accepts_row_batches` returns true, and they never send an empty matrix.
    /// A returned vector with another length is an evaluation error at the solver boundary.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let mut values = Array1::zeros(points.nrows());
        for (value, point) in values.iter_mut().zip(points.rows()) {
            *value = self.evaluate(point)?;
        }
        Ok(values)
    }
}

impl<F> Objective for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<f64>,
{
    /// Invoke the mutable scalar closure at the supplied design vector.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        self(point)
    }
}

/// Use a closure that evaluates a matrix of design rows as an objective that accepts row batches.
///
/// The closure receives one design per row and returns one scalar per row, in row order.
/// Solvers send each complete batch of independent designs in one call. A single design, such as
/// a starting point, arrives as a matrix with one row, so the closure has one contract for every
/// call.
///
/// # Examples
///
/// ```
/// use designopt_point::{Objective, RowBatchObjective};
/// use ndarray::{ArrayView2, Axis, array};
///
/// let mut sphere = RowBatchObjective::new(|rows: ArrayView2<'_, f64>| {
///     Ok(rows.map_axis(Axis(1), |row| row.dot(&row)))
/// });
/// assert!(sphere.accepts_row_batches());
/// let values = sphere.evaluate_rows(array![[1.0, 2.0], [0.0, 3.0]].view())?;
/// assert_eq!(values, array![5.0, 9.0]);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub struct RowBatchObjective<F> {
    callback: F,
}

impl<F> RowBatchObjective<F>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>>,
{
    /// Own a mutable `(design rows) -> one scalar per row` closure.
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> Objective for RowBatchObjective<F>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>>,
{
    /// Send `point` as a one-row matrix and return its only scalar.
    ///
    /// # Errors
    ///
    /// `Evaluation` when the closure does not return exactly one value. Errors of the closure
    /// pass through.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        let values = (self.callback)(point.insert_axis(Axis(0)))?;
        match values.as_slice() {
            Some([value]) => Ok(*value),
            _ => Err(DesignOptError::Evaluation(
                "row-batch objective must return one value per design row".into(),
            )),
        }
    }

    /// Return `true`: this adapter accepts complete row batches.
    fn accepts_row_batches(&self) -> bool {
        true
    }

    /// Send all rows to the closure in one call.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        (self.callback)(points)
    }
}

/// Invoke one row-batch objective call for every row of an admitted reservation.
///
/// The input is a nonempty matrix of design rows whose objective rows `reservation` holds.
/// Record one objective callback batch with all rows directly before the call. A callback that
/// fails still consumed all its rows. The output has one value per row, in row order.
/// Return an evaluation error for another length. Values are not checked for finiteness here,
/// because each solver applies its own nonfinite policy to each row.
pub(crate) fn call_objective_rows(
    objective: &mut dyn Objective,
    points: ArrayView2<'_, f64>,
    reservation: &mut EvaluationReservation,
) -> Result<Array1<f64>> {
    reservation.begin_objective(points.nrows())?;
    let values = objective.evaluate_rows(points)?;
    if values.len() != points.nrows() {
        return Err(DesignOptError::Evaluation(
            "row-batch objective must return one value per design row".into(),
        ));
    }
    Ok(values)
}

/// Evaluate finite transformed scalars for design rows through their physical callback coordinator.
/// Return one scalar per row, or `None` when the shared ledger denied a physical channel batch.
/// The closure owns physical admission and invocation order. This boundary never reserves physical rows.
pub(crate) type TransformedBatch<'a> =
    dyn FnMut(ArrayView2<'_, f64>) -> Result<Option<Array1<f64>>> + 'a;

/// Invoke the objective at every row of an admitted reservation, in the form the objective selects.
///
/// An objective that accepts row batches receives a nonempty matrix in one call, which is one
/// callback batch. Otherwise each row is one call and one batch, and the first error stops the
/// later rows. Return one unchecked value per row, in row order. Use this helper only where a
/// solver already evaluates a complete batch before it reads any value.
pub(crate) fn objective_channel(
    objective: &mut dyn Objective,
    points: ArrayView2<'_, f64>,
    reservation: &mut EvaluationReservation,
) -> Result<Array1<f64>> {
    if objective.accepts_row_batches() && points.nrows() > 0 {
        return call_objective_rows(objective, points, reservation);
    }
    let mut values = Array1::zeros(points.nrows());
    for (value, point) in values.iter_mut().zip(points.rows()) {
        reservation.begin_objective(1)?;
        *value = objective.evaluate(point)?;
    }
    Ok(values)
}

/// Select the accounting boundary without changing the physical user objective interface.
enum ScalarSource<'a> {
    /// The adapter admits and records each physical scalar objective invocation.
    Physical(&'a mut dyn Objective),
    /// The batch closure records physical work. This variant counts only its own merit invocations.
    Transformed {
        evaluate: &'a mut TransformedBatch<'a>,
        rows: usize,
        batches: usize,
        /// True when the physical callbacks behind the closure accept row batches.
        row_batches: bool,
        /// True when the closure may return `+inf` merits, which the boundary applies by call kind.
        infinite_merits: bool,
        /// True when `counts` reports the rows and batches of the shared physical ledger.
        physical_counts: bool,
    },
}

/// Count physical objective rows or inner merit-boundary rows in their separate result scopes.
/// Local derivative counters remain owned by the solver. A merit invocation never adds physical work itself.
pub(crate) struct CountedObjective<'a> {
    source: ScalarSource<'a>,
    /// Physical shared total, or the transformed solver's own merit-row limit. Use remaining for admission planning.
    pub(crate) limit: Option<usize>,
    pub(crate) counts: EvaluationCounts,
    ledger: EvaluationLedger,
}

impl<'a> CountedObjective<'a> {
    /// Start a scalar callback boundary with one shared total objective and constraint row limit.
    pub(crate) fn new(objective: &'a mut dyn Objective, limit: Option<usize>) -> Self {
        Self::with_ledger(
            objective,
            EvaluationLedger::new(EvaluationBudget { total: limit }),
        )
    }

    /// Join existing solver-call accounting, including sibling constraint callbacks and nested probes.
    pub(crate) fn with_ledger(objective: &'a mut dyn Objective, ledger: EvaluationLedger) -> Self {
        Self {
            source: ScalarSource::Physical(objective),
            limit: ledger.budget().total,
            counts: ledger.counts(),
            ledger,
        }
    }

    /// Join shared physical accounting with an independently limited transformed merit boundary.
    ///
    /// The callback accepts design rows and returns matching finite scalars or a physical budget denial.
    /// It owns objective-batch admission followed by constraint-batch admission through the model coordinator.
    /// `own_merit_limit` limits rows sent to this closure; it never marks the shared ledger denied.
    /// `row_batches` is true when the physical callbacks behind the closure accept row batches.
    /// Only then do inner solvers send complete merit batches where they otherwise send single rows.
    /// The inner result counts merit rows and batches. The outer result reads physical ledger counts.
    pub(crate) fn transformed(
        evaluate: &'a mut TransformedBatch<'a>,
        shared_ledger: EvaluationLedger,
        own_merit_limit: Option<usize>,
        row_batches: bool,
    ) -> Self {
        Self {
            source: ScalarSource::Transformed {
                evaluate,
                rows: 0,
                batches: 0,
                row_batches,
                infinite_merits: false,
                physical_counts: false,
            },
            limit: own_merit_limit,
            counts: EvaluationCounts::default(),
            ledger: shared_ledger,
        }
    }

    /// Let a transformed closure return `+inf` merits and apply them by call kind.
    ///
    /// Behavior: a single-row call ([`Self::evaluate`]) is a trial, such as a start, a line-search
    /// trial, a line endpoint, or a trust-region trial. Its `+inf` merit passes unchanged and marks a
    /// rejected design. A batch call ([`Self::evaluate_batch`]) holds finite-difference probes. Its
    /// `+inf` merit is an `Evaluation` error. Finite merits pass unchanged. NaN and `-inf` stay errors.
    ///
    /// Theory: a `+inf` merit is a valid saturated value (a barrier at or beyond its boundary, or a
    /// saturated penalty), so a trial there is only worse than every finite trial. `+inf` is the one
    /// value above every finite merit: `inf <= t` and `inf < t` are false for every finite threshold
    /// `t`, so the Armijo test, the golden-section decrease test, and the trust-region acceptance
    /// reject the trial whatever the finite merit magnitude. A finite stand-in cannot do this,
    /// because a finite merit can be larger than it. A difference quotient through an infinite value
    /// has no meaning, so a probe there cannot give a gradient. The local cores send trials through
    /// `evaluate` and probes through `evaluate_batch`. A callback that evaluates through
    /// `CountedScalar::evaluate` (a user gradient, Hessian, or line search) receives `+inf` instead
    /// of an error. A physical source ignores this mode.
    pub(crate) fn with_infinite_trial_merits(mut self) -> Self {
        if let ScalarSource::Transformed {
            infinite_merits, ..
        } = &mut self.source
        {
            *infinite_merits = true;
        }
        self
    }

    /// Report whether a single-row trial can return `+inf` (see [`Self::with_infinite_trial_merits`]).
    pub(crate) fn allows_infinite_trial_merits(&self) -> bool {
        matches!(
            self.source,
            ScalarSource::Transformed {
                infinite_merits: true,
                ..
            }
        )
    }

    /// Let a transformed boundary report the rows and batches of its shared physical ledger.
    ///
    /// By default a transformed boundary counts its own merit rows and reports zero constraint work,
    /// because an enclosing method reports the physical rows. A top-level merit run whose records
    /// must show the physical work selects this report instead: `counts` then holds the objective
    /// and constraint rows and batches of the ledger, which the closure admits. The own merit limit
    /// keeps its meaning. A physical source ignores this choice.
    pub(crate) fn with_physical_counts(mut self) -> Self {
        if let ScalarSource::Transformed {
            physical_counts, ..
        } = &mut self.source
        {
            *physical_counts = true;
        }
        self
    }

    /// Report whether solvers should send complete independent batches through `evaluate_batch`.
    ///
    /// A physical source follows `Objective::accepts_row_batches` of its callback. A transformed
    /// source follows the physical callbacks behind its closure. The default false keeps the
    /// single-row order of every solver, so the counts and the callback order stay unchanged.
    pub(crate) fn accepts_row_batches(&self) -> bool {
        match &self.source {
            ScalarSource::Physical(objective) => objective.accepts_row_batches(),
            ScalarSource::Transformed { row_batches, .. } => *row_batches,
        }
    }

    /// Borrow shared physical accounting, including the sticky physical-denial flag.
    /// Transformed closures own physical admission. Their local solvers must use evaluate_batch for complete sweeps.
    pub(crate) fn ledger(&self) -> &EvaluationLedger {
        &self.ledger
    }

    /// Return physical remaining rows, or only the transformed boundary's remaining own merit allowance.
    /// `None` means unlimited in the selected scope. Never divide physical capacity into assumed endpoint pairs.
    pub(crate) fn remaining(&self) -> Option<usize> {
        match &self.source {
            ScalarSource::Physical(_) => self.ledger.remaining(),
            ScalarSource::Transformed { rows, .. } => {
                self.limit.map(|limit| limit.saturating_sub(*rows))
            }
        }
    }

    /// Synchronize the selected boundary's rows and batches without changing local algorithm counters.
    /// Gradient, Hessian, subproblem, and optional analytic attempt counts remain unchanged.
    /// Physical sources report shared work. Transformed sources report their own rows/batches and zero constraint work,
    /// or the shared work after `with_physical_counts`.
    pub(crate) fn refresh_counts(&mut self) -> EvaluationCounts {
        match &self.source {
            ScalarSource::Physical(_) => {
                let shared = self.ledger.counts();
                self.counts.objective = shared.objective;
                self.counts.constraints = shared.constraints;
                self.counts.objective_batches = shared.objective_batches;
                self.counts.constraint_batches = shared.constraint_batches;
            }
            ScalarSource::Transformed {
                physical_counts: true,
                ..
            } => {
                let shared = self.ledger.counts();
                self.counts.objective = shared.objective;
                self.counts.constraints = shared.constraints;
                self.counts.objective_batches = shared.objective_batches;
                self.counts.constraint_batches = shared.constraint_batches;
            }
            ScalarSource::Transformed { rows, batches, .. } => {
                self.counts.objective = *rows;
                self.counts.objective_batches = *batches;
                self.counts.constraints = 0;
                self.counts.constraint_batches = 0;
            }
        }
        self.counts
    }

    /// Evaluate one finite scalar. A transformed source invokes its batch closure with exactly one design row.
    /// Return `None` for own-limit or physical-channel denial. Started callbacks stay counted when they fail.
    /// The design is borrowed, so no copy is made for the callback.
    pub(crate) fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Option<f64>> {
        if matches!(&self.source, ScalarSource::Transformed { .. }) {
            return self
                .evaluate_transformed(point.insert_axis(Axis(0)), true)
                .map(|values| values.map(|values| values[0]));
        }
        let Ok(mut reservation) = self.ledger.reserve(1, 0) else {
            self.refresh_counts();
            return Ok(None);
        };
        self.evaluate_reserved(point, &mut reservation).map(Some)
    }

    /// Evaluate one finite-difference probe at one design.
    ///
    /// A physical source behaves as [`Self::evaluate`]. A transformed source sends the row to its
    /// closure as a probe batch, so under [`Self::with_infinite_trial_merits`] a `+inf` merit is an
    /// `Evaluation` error instead of a rejected trial. Return `None` for a denial.
    pub(crate) fn evaluate_probe(&mut self, point: ArrayView1<'_, f64>) -> Result<Option<f64>> {
        if matches!(&self.source, ScalarSource::Transformed { .. }) {
            return self
                .evaluate_transformed(point.insert_axis(Axis(0)), false)
                .map(|values| values.map(|values| values[0]));
        }
        self.evaluate(point)
    }

    /// Evaluate one scalar using an existing complete-operation reservation without reserving twice.
    /// Consume one admitted objective row directly before invocation. Preserve failed callback work.
    /// A transformed source rejects this path before consuming rows because its closure owns physical admission.
    pub(crate) fn evaluate_reserved(
        &mut self,
        point: ArrayView1<'_, f64>,
        reservation: &mut EvaluationReservation,
    ) -> Result<f64> {
        if matches!(&self.source, ScalarSource::Transformed { .. }) {
            return Err(DesignOptError::InvalidInput(
                "transformed objectives own physical admission and cannot consume a physical reservation".into(),
            ));
        }
        if !reservation.belongs_to(&self.ledger) {
            return Err(DesignOptError::InvalidInput(
                "objective reservation must belong to the enclosing evaluation ledger".into(),
            ));
        }
        reservation.begin_objective(1)?;
        self.refresh_counts();
        let evaluated = match &mut self.source {
            ScalarSource::Physical(objective) => objective.evaluate(point),
            ScalarSource::Transformed { .. } => {
                unreachable!("transformed sources were rejected before admission")
            }
        };
        self.refresh_counts();
        let value = evaluated?;
        if !value.is_finite() {
            return Err(DesignOptError::Evaluation(
                "objective must return a finite scalar".into(),
            ));
        }
        Ok(value)
    }

    /// Evaluate a complete design matrix in the selected callback scope and return matching finite scalar rows.
    ///
    /// Physical sources admit all objective rows before the first callback. A callback that accepts
    /// row batches then receives the nonempty matrix in one call, recorded as one objective batch.
    /// Otherwise the scalar callback runs once per row, and the first error stops the later rows.
    /// On the row-batch path the whole batch runs before any value is checked.
    /// Transformed sources check only their own merit limit, then call the batch closure once without physical reservation.
    /// The closure admits physical objective rows before physical constraint rows; late denial keeps invoked work charged.
    /// Count transformed rows/batches when the closure starts, including errors or returned physical denial.
    /// Own-limit denial invokes nothing and leaves shared accounting untouched. Empty transformed batches still invoke the closure.
    pub(crate) fn evaluate_batch(
        &mut self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<Array1<f64>>> {
        if matches!(&self.source, ScalarSource::Transformed { .. }) {
            return self.evaluate_transformed(points, false);
        }
        let Ok(mut reservation) = self.ledger.reserve(points.nrows(), 0) else {
            self.refresh_counts();
            return Ok(None);
        };
        if self.accepts_row_batches() && points.nrows() > 0 {
            let ScalarSource::Physical(objective) = &mut self.source else {
                unreachable!("transformed sources returned above")
            };
            let evaluated = call_objective_rows(*objective, points, &mut reservation);
            self.refresh_counts();
            let values = evaluated?;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(DesignOptError::Evaluation(
                    "objective must return a finite scalar".into(),
                ));
            }
            return Ok(Some(values));
        }
        let mut values = Array1::zeros(points.nrows());
        for (index, point) in points.rows().into_iter().enumerate() {
            values[index] = self.evaluate_reserved(point, &mut reservation)?;
        }
        Ok(Some(values))
    }

    /// Evaluate design rows through a transformed closure, with `trial` true for one single-row trial.
    ///
    /// Check only the own merit limit, then call the closure once. Count its rows and batch when it
    /// starts, also for an error or a physical denial. Return `None` for a denial. Under
    /// [`Self::with_infinite_trial_merits`], a `+inf` value of a trial passes unchanged as a rejected
    /// design, and a `+inf` value of a probe batch is an `Evaluation` error. Every other value must
    /// be finite.
    fn evaluate_transformed(
        &mut self,
        points: ArrayView2<'_, f64>,
        trial: bool,
    ) -> Result<Option<Array1<f64>>> {
        if let ScalarSource::Transformed {
            evaluate,
            rows,
            batches,
            infinite_merits,
            ..
        } = &mut self.source
        {
            let infinite_merits = *infinite_merits;
            let row_count = points.nrows();
            if self
                .limit
                .is_some_and(|limit| row_count > limit.saturating_sub(*rows))
            {
                self.refresh_counts();
                return Ok(None);
            }
            let next_rows = rows.checked_add(row_count).ok_or_else(|| {
                DesignOptError::Numerical("transformed objective row count overflowed".into())
            })?;
            let next_batches = batches.checked_add(1).ok_or_else(|| {
                DesignOptError::Numerical("transformed objective batch count overflowed".into())
            })?;
            *rows = next_rows;
            *batches = next_batches;
            let evaluated = evaluate(points);
            self.refresh_counts();
            let Some(values) = evaluated? else {
                return Ok(None);
            };
            if values.len() != row_count {
                return Err(DesignOptError::Evaluation(
                    "transformed objective must return one finite scalar per design row".into(),
                ));
            }
            let has_infinite_merit = values.iter().any(|&value| value == f64::INFINITY);
            if infinite_merits && has_infinite_merit && !trial {
                return Err(DesignOptError::Evaluation(
                    "a finite-difference probe met a positive-infinite merit; the gradient is undefined there".into(),
                ));
            }
            // A `+inf` trial merit marks a rejected design and passes unchanged; see
            // `with_infinite_trial_merits`.
            let rejected_trial_allowed = infinite_merits && trial;
            if values.iter().any(|&value| {
                !value.is_finite() && !(rejected_trial_allowed && value == f64::INFINITY)
            }) {
                return Err(DesignOptError::Evaluation(
                    "transformed objective must return one finite scalar per design row".into(),
                ));
            }
            return Ok(Some(values));
        }
        unreachable!("callers pass only transformed sources")
    }
}

/// Expose finite dimension-matching scalar probes and remember hard-budget exhaustion.
/// The flag prevents a callback from certifying convergence after swallowing a budget error.
pub(crate) struct CountedScalar<'a, 'b> {
    calls: &'a mut CountedObjective<'b>,
    dimension: usize,
    exhausted: bool,
}

impl<'a, 'b> CountedScalar<'a, 'b> {
    /// Borrow the solver's objective ledger for probes with the supplied positive design dimension.
    pub(crate) fn new(calls: &'a mut CountedObjective<'b>, dimension: usize) -> Self {
        Self {
            calls,
            dimension,
            exhausted: false,
        }
    }

    /// Report whether any attempted scalar probe crossed the hard cap; rejected calls are not invoked.
    pub(crate) fn exhausted(&self) -> bool {
        self.exhausted || self.calls.ledger.exhausted()
    }
}

impl Objective for CountedScalar<'_, '_> {
    /// Return one finite scalar or an explicit input, model, or shared-budget error.
    /// Custom callbacks own their probe domain; this adapter checks finite matching coordinates.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        if point.len() != self.dimension || point.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "scalar callback probes require matching finite coordinates".into(),
            ));
        }
        match self.calls.evaluate(point)? {
            Some(value) => Ok(value),
            None => {
                self.exhausted = true;
                Err(DesignOptError::Evaluation(
                    "scalar callback probe exceeded the shared callback-row budget".into(),
                ))
            }
        }
    }

    /// Pass row batches on only when the counted callback scope accepts them.
    fn accepts_row_batches(&self) -> bool {
        self.calls.accepts_row_batches()
    }

    /// Check every row as `evaluate` does, then admit and evaluate the rows as one counted batch.
    /// A denied batch invokes nothing and returns the shared-budget error.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        if points.ncols() != self.dimension || points.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "scalar callback probes require matching finite coordinates".into(),
            ));
        }
        match self.calls.evaluate_batch(points)? {
            Some(values) => Ok(values),
            None => {
                self.exhausted = true;
                Err(DesignOptError::Evaluation(
                    "scalar callback probe exceeded the shared callback-row budget".into(),
                ))
            }
        }
    }
}

/// Validate one finite vector against the point domain, including any outward infinite bounds.
pub(crate) fn validate_point(point: ArrayView1<'_, f64>, bounds: &PointBounds) -> Result<()> {
    if point.len() != bounds.dimension() {
        return Err(DesignOptError::InvalidInput(
            "initial_point dimension must match the box".into(),
        ));
    }
    if !box_feasible(point, bounds) {
        return Err(DesignOptError::InvalidInput(
            "initial_point must be finite and inside the box".into(),
        ));
    }
    Ok(())
}

/// Check matching finite coordinates against inclusive bounds. Wrong dimensions return false.
pub(crate) fn box_feasible(point: ArrayView1<'_, f64>, bounds: &PointBounds) -> bool {
    bounds.contains(point)
}

/// Measure the gradient infinity norm after zeroing components blocked by active bounds.
///
/// At a lower bound, a positive derivative has no feasible descent in that coordinate.
/// At an upper bound, a negative derivative has no feasible descent in that coordinate.
/// Every other component keeps its full derivative, even just inside a narrow interval.
/// This is the projection onto feasible tangent directions and retains gradient units.
/// Direct sign and bound comparisons avoid subtracting a rounded gradient step at large designs.
/// Inputs must match the bounds and have finite coordinates and derivatives. Return NaN otherwise.
pub(crate) fn projected_gradient_norm(
    point: &Array1<f64>,
    gradient: &Array1<f64>,
    bounds: &PointBounds,
) -> f64 {
    if !bounds.contains(point.view())
        || gradient.len() != point.len()
        || gradient.iter().any(|value| !value.is_finite())
    {
        return f64::NAN;
    }
    point
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if (x <= bounds.lower()[i] && gradient[i] > 0.0)
                || (x >= bounds.upper()[i] && gradient[i] < 0.0)
            {
                0.0
            } else {
                gradient[i].abs()
            }
        })
        .fold(0.0_f64, f64::max)
}

#[cfg(test)]
#[path = "../tests/unit/shared_evaluation_behavior.rs"]
mod tests;
