//! Admit complete callback batches against one shared objective and constraint row budget.
//!
//! A row is one design sent to one user callback. Separate callbacks consume separate rows.
//! Reserve all rows of an atomic operation before its first callback. Record each actual callback
//! immediately before invocation. Dropping a reservation releases work that never started.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::{RefCell, RefMut};
use std::fmt;
use std::rc::Rc;

use designopt_core::{DesignOptError, Result};

use crate::EvaluationCounts;

/// Limit objective and nonlinear constraint callback rows together.
///
/// Derivative calculations consume this budget only through their user-model probes.
/// Coefficient arithmetic and analytic derivative callbacks do not consume callback rows.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EvaluationBudget {
    /// Maximum total invoked rows. `None` is unlimited; `Some(0)` denies nonempty work.
    pub total: Option<usize>,
}

/// Explain a complete reservation denied before any of its callbacks started.
///
/// Counts contain actual invocations, including callbacks that returned errors.
/// Held reservations consume capacity but never appear as invoked work.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvaluationBudgetExceeded {
    /// Objective rows requested for this complete operation.
    pub objective_rows: usize,
    /// Nonlinear constraint rows requested for this complete operation.
    pub constraint_rows: usize,
    /// Actual work when admission failed.
    pub counts: EvaluationCounts,
    /// Shared configured limit. `None` indicates an unrepresentable row count.
    pub total: Option<usize>,
}

impl fmt::Display for EvaluationBudgetExceeded {
    /// Describe the denied row request and the shared limit without claiming callback failure.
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

/// Keep invoked work and temporary reservations in one shared solver-call ledger.
///
/// Clones share capacity, counts, and the denial flag. Nested probes must use a clone.
/// A denial stays visible even when a custom callback catches its returned error.
/// No borrow is held during a user callback. The ledger is single-threaded, like the callbacks.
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
    /// Create an empty ledger with the supplied nonnegative total callback-row limit.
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

    /// Return invoked rows and batches. Reserved rows and solver derivative attempts are excluded.
    pub fn counts(&self) -> EvaluationCounts {
        self.lock().counts
    }

    /// Return the configured total limit. All ledger clones use this same budget.
    pub fn budget(&self) -> EvaluationBudget {
        self.lock().budget
    }

    /// Return capacity available to new reservations, or `None` for an unlimited budget.
    pub fn remaining(&self) -> Option<usize> {
        let state = self.lock();
        state.budget.total.map(|total| {
            total
                .saturating_sub(state.counts.total())
                .saturating_sub(state.reserved)
        })
    }

    /// Return whether any complete reservation was denied, even if later smaller requests fit.
    /// Reaching the exact limit without requesting more work does not set this flag.
    pub fn exhausted(&self) -> bool {
        self.lock().denied
    }

    /// Atomically hold both callback channels before invoking any part of an operation.
    ///
    /// Inputs count design rows, not scalar output entries. A failed reservation invokes nothing.
    /// Reserve initialization batches, nested probes, and required final checks by the same rule.
    /// Return a typed denial for insufficient capacity or an unrepresentable total row count.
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

    /// Record callback work that a solver with its own row cap already invoked.
    ///
    /// Input: the invoked objective and constraint rows and batches of that solver. They are
    /// actual work, so they always count. The caller gives the solver a cap no larger than
    /// `remaining`, so the rows fit; rows above the limit would also set the denial flag.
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

/// Hold admitted rows until their callbacks start or this reservation is dropped.
///
/// One `begin_*` call represents one actual callback batch. Record it directly before invocation.
/// A callback returning an error still consumed its rows. Unstarted callbacks consume no rows.
#[derive(Debug)]
pub struct EvaluationReservation {
    ledger: EvaluationLedger,
    objective_rows: usize,
    constraint_rows: usize,
}

impl EvaluationReservation {
    /// Check shared-ledger identity before a counted objective consumes this reservation.
    pub(crate) fn belongs_to(&self, ledger: &EvaluationLedger) -> bool {
        Rc::ptr_eq(&self.ledger.state, &ledger.state)
    }

    /// Record one objective callback batch containing `rows` designs before invoking it.
    /// Return an input error when this reservation does not hold enough objective rows.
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

    /// Record one nonlinear constraint callback batch containing `rows` designs before invocation.
    /// Separate inequality and equality callbacks each require their own call to this method.
    /// Return an input error when this reservation does not hold enough constraint rows.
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
    /// Release admitted rows whose callbacks never started. Preserve all invoked work counts.
    fn drop(&mut self) {
        self.ledger.lock().reserved -= self.objective_rows + self.constraint_rows;
    }
}
