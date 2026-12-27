//! One shared row budget for the objective and nonlinear constraint callbacks.
//!
//! A row is one design sent to one user callback. A batch is one call of a callback with one or
//! more rows. The objective and each constraint callback consume separate rows, so a design
//! evaluated by an objective and one constraint callback costs two rows.
//!
//! The accounting is admission control. A solver reserves all rows of an atomic operation (for
//! example a full simplex or a finite-difference stencil) with [`EvaluationLedger::reserve`]
//! before its first callback. Thus an operation either runs completely or does not start.
//! Each `begin_*` call on the [`EvaluationReservation`] records one batch directly before the
//! callback runs. Dropping the reservation releases the rows of callbacks that never started.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::{RefCell, RefMut};
use std::fmt;
use std::rc::Rc;

use designopt_core::{DesignOptError, Result};

use crate::EvaluationCounts;

/// Limit on the total number of callback rows charged to a solve.
///
/// Scalar solvers charge objective and constraint rows, including finite-difference probes.
/// They exclude analytic derivatives and coefficient arithmetic. A stochastic solver charges
/// one row per sample for each loss and gradient evaluation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EvaluationBudget {
    /// Maximum number of invoked rows. `None` sets no limit; `Some(0)` denies all nonempty work.
    /// Default: `None`.
    pub total: Option<usize>,
}

/// Error of a reservation that the budget denied. No callback of that operation started.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvaluationBudgetExceeded {
    /// Objective rows requested for this complete operation.
    pub objective_rows: usize,
    /// Nonlinear constraint rows requested for this complete operation.
    pub constraint_rows: usize,
    /// Invoked work at the denial, including callbacks that returned errors. Held rows are not
    /// included.
    pub counts: EvaluationCounts,
    /// Configured limit [`EvaluationBudget::total`]. With `None` (no limit), the only cause of a
    /// denial is a row total that overflows `usize`.
    pub total: Option<usize>,
}

impl fmt::Display for EvaluationBudgetExceeded {
    /// Describe the denied row request and the limit.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "evaluation budget denied {} objective and {} constraint rows (used {}, limit {:?})",
            self.objective_rows,
            self.constraint_rows,
            self.counts.total(),
            self.total
        )
    }
}

impl std::error::Error for EvaluationBudgetExceeded {}

/// Record of invoked rows and held reservations for one solver call.
///
/// Clones share the capacity, the counts, and the denial flag; give a nested probe a clone. A
/// denial stays visible in [`EvaluationLedger::exhausted`] even when a callback catches the
/// returned error. The ledger is single-threaded (it uses `Rc`) and holds no borrow while a user
/// callback runs.
#[derive(Clone, Debug)]
pub struct EvaluationLedger {
    state: Rc<RefCell<LedgerState>>,
}

#[derive(Debug)]
struct LedgerState {
    budget: EvaluationBudget,
    counts: EvaluationCounts,
    reserved: usize,
    denied: bool,
}

impl EvaluationLedger {
    /// Create an empty ledger with the given budget.
    pub fn new(budget: EvaluationBudget) -> Self {
        Self {
            state: Rc::new(RefCell::new(LedgerState {
                budget,
                counts: EvaluationCounts::default(),
                reserved: 0,
                denied: false,
            })),
        }
    }

    /// Return the invoked rows and batches. Reserved rows and analytic derivative calls are not
    /// included.
    pub fn counts(&self) -> EvaluationCounts {
        self.lock().counts
    }

    /// Return the budget, which all clones share.
    pub fn budget(&self) -> EvaluationBudget {
        self.lock().budget
    }

    /// Return the rows available to new reservations: the limit minus the invoked and held
    /// rows. `None` means no limit.
    pub fn remaining(&self) -> Option<usize> {
        let state = self.lock();
        state.budget.total.map(|total| {
            total
                .saturating_sub(state.counts.total())
                .saturating_sub(state.reserved)
        })
    }

    /// Return whether a reservation was denied, even if later smaller requests fit.
    ///
    /// Use of exactly all rows without a further request does not set this flag.
    pub fn exhausted(&self) -> bool {
        self.lock().denied
    }

    /// Hold `objective_rows` and `constraint_rows` for one atomic operation, before any of its
    /// callbacks runs.
    ///
    /// The inputs count designs, not scalar outputs. Use the same rule for initialization
    /// batches, nested probes, and required final checks.
    ///
    /// # Errors
    ///
    /// Returns [`EvaluationBudgetExceeded`] when the rows do not fit the remaining capacity or
    /// the row total overflows `usize`. The denial sets [`EvaluationLedger::exhausted`].
    #[allow(
        clippy::result_large_err,
        reason = "Cold denial evidence retains actual counts in the direct typed error contract."
    )]
    pub fn reserve(
        &self,
        objective_rows: usize,
        constraint_rows: usize,
    ) -> std::result::Result<EvaluationReservation, EvaluationBudgetExceeded> {
        let mut state = self.lock();
        let requested = objective_rows.checked_add(constraint_rows);
        let committed = state.counts.total().checked_add(state.reserved);
        let admitted = requested
            .zip(committed)
            .and_then(|(rows, used)| used.checked_add(rows));
        if admitted.is_none()
            || state
                .budget
                .total
                .is_some_and(|total| admitted.is_some_and(|used| used > total))
        {
            state.denied = true;
            return Err(EvaluationBudgetExceeded {
                objective_rows,
                constraint_rows,
                counts: state.counts,
                total: state.budget.total,
            });
        }
        // Admission proved that both additions fit the row counter.
        state.reserved += objective_rows + constraint_rows;
        Ok(EvaluationReservation {
            ledger: self.clone(),
            objective_rows,
            constraint_rows,
        })
    }

    /// Add the rows and batches that a solver with its own row cap already invoked.
    ///
    /// Invoked work always counts. The caller gives that solver a cap no larger than
    /// `remaining`, so the rows fit; rows above the limit also set the denial flag.
    pub(crate) fn charge(&self, counts: &EvaluationCounts) {
        let mut state = self.lock();
        state.counts.objective += counts.objective;
        state.counts.objective_batches += counts.objective_batches;
        state.counts.constraints += counts.constraints;
        state.counts.constraint_batches += counts.constraint_batches;
        if state
            .budget
            .total
            .is_some_and(|total| state.counts.total().saturating_add(state.reserved) > total)
        {
            state.denied = true;
        }
    }

    /// Borrow ledger state for a short accounting update.
    fn lock(&self) -> RefMut<'_, LedgerState> {
        self.state.borrow_mut()
    }
}

/// Admitted rows, held until their callbacks start or the reservation is dropped.
///
/// Call a `begin_*` method directly before each callback batch. A callback that returns an
/// error still consumed its rows. Rows of callbacks that never start return to the budget on
/// drop.
#[derive(Debug)]
pub struct EvaluationReservation {
    ledger: EvaluationLedger,
    objective_rows: usize,
    constraint_rows: usize,
}

impl EvaluationReservation {
    /// Return whether this reservation was made on `ledger` or one of its clones.
    pub(crate) fn belongs_to(&self, ledger: &EvaluationLedger) -> bool {
        Rc::ptr_eq(&self.ledger.state, &ledger.state)
    }

    /// Record one objective callback batch of `rows` designs. Call it before the callback.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] when the reservation holds fewer than `rows`
    /// objective rows, and [`DesignOptError::Numerical`] when the batch count overflows.
    pub fn begin_objective(&mut self, rows: usize) -> Result<()> {
        if rows > self.objective_rows {
            return Err(DesignOptError::InvalidInput(
                "objective callback rows exceed their reservation".into(),
            ));
        }
        let mut state = self.ledger.lock();
        let batches = state
            .counts
            .objective_batches
            .checked_add(1)
            .ok_or_else(|| {
                DesignOptError::Numerical("objective callback batch count overflowed".into())
            })?;
        state.counts.objective += rows;
        state.counts.objective_batches = batches;
        state.reserved -= rows;
        self.objective_rows -= rows;
        Ok(())
    }

    /// Record one nonlinear constraint callback batch of `rows` designs. Call it before the
    /// callback.
    ///
    /// The inequality and the equality callbacks are separate batches, so each needs its own call.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] when the reservation holds fewer than `rows`
    /// constraint rows, and [`DesignOptError::Numerical`] when the batch count overflows.
    pub fn begin_constraints(&mut self, rows: usize) -> Result<()> {
        if rows > self.constraint_rows {
            return Err(DesignOptError::InvalidInput(
                "constraint callback rows exceed their reservation".into(),
            ));
        }
        let mut state = self.ledger.lock();
        let batches = state
            .counts
            .constraint_batches
            .checked_add(1)
            .ok_or_else(|| {
                DesignOptError::Numerical("constraint callback batch count overflowed".into())
            })?;
        state.counts.constraints += rows;
        state.counts.constraint_batches = batches;
        state.reserved -= rows;
        self.constraint_rows -= rows;
        Ok(())
    }
}

impl Drop for EvaluationReservation {
    /// Release the held rows whose callbacks never started. Invoked counts stay.
    fn drop(&mut self) {
        self.ledger.lock().reserved -= self.objective_rows + self.constraint_rows;
    }
}
