//! Reduced evaluations solve for the private states and responses of each row.
//!
//! Powell's hybrid method starts every row at the declared initial point.
//! Multiple roots can make that start select a branch. A stationary residual
//! can still be nonzero. Only the residual test establishes a solution.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{Discipline, Problem, Work, scaled_difference};
use designopt_core::{DesignOptError, Result};
use designopt_point::{
    EquationProblem, PointBounds,
    powell_hybrid::{PowellHybridOptions, powell_hybrid},
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use serde::{Deserialize, Serialize};

/// Controls of the local Powell hybrid solve.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalSolveOptions {
    /// Finite initial values in local output order.
    pub initial_outputs: Array1<f64>,
    /// Nonnegative finite upper bound on the largest scaled residual. Default 1e-10.
    pub tolerance: f64,
    /// Maximum number of iterations per row. Default 100. Zero checks only the start.
    pub max_iterations: usize,
}
impl LocalSolveOptions {
    /// Supply initial values in local output order with default controls.
    pub fn new(initial_outputs: Array1<f64>) -> Self {
        Self {
            initial_outputs,
            tolerance: 1e-10,
            max_iterations: 100,
        }
    }
}

/// A local solve that returned without verifying its equations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalFailure {
    /// Discipline name.
    pub name: String,
    /// Zero-based row within the batch passed to the discipline.
    pub row: usize,
    /// Point termination reason.
    pub status: String,
    /// Explanation returned by the local equation solver.
    pub message: String,
    /// Local solve time in seconds.
    pub elapsed_seconds: f64,
    /// Final state and output vector.
    pub point: Array1<f64>,
    /// Final scaled equation residuals when available.
    pub residuals: Option<Array1<f64>>,
    /// Number of completed local iterations.
    pub iterations: usize,
}

impl Problem {
    fn response_solver<'a>(&self, d: &'a Discipline) -> Result<Option<&'a LocalSolveOptions>> {
        if d.residual_only {
            return d.local.as_ref().map(Some).ok_or_else(|| {
                DesignOptError::InvalidInput(format!(
                    "{} needs local_solve to compute responses.",
                    d.name
                ))
            });
        }
        if d.state_range
            .clone()
            .any(|i| self.state_lower[i].is_finite() || self.state_upper[i].is_finite())
        {
            return Err(DesignOptError::InvalidInput(format!(
                "{} returns only outputs and cannot verify private state bounds. Use implicit with local_solve or a full-state formulation.",
                d.name
            )));
        }
        Ok(None)
    }

    /// Check whether all disciplines can compute responses and enforce state bounds.
    ///
    /// # Errors
    /// A residual-only model lacks local controls or direct outputs omit a bounded state.
    pub fn require_responses(&self) -> Result<()> {
        for d in &self.disciplines {
            self.response_solver(d)?;
        }
        Ok(())
    }

    /// Evaluate one discipline at supplied physical inputs and charge every callback.
    ///
    /// Select a zero-based discipline index and supply complete design and response
    /// rows. Only selected columns need finite values. Accumulate the largest
    /// scaled final local error in each row of `local_error`, initially zero.
    /// Returned columns follow the selected discipline's output order.
    ///
    /// # Errors
    /// Invalid index or dimensions, missing local controls, unverifiable state bounds,
    /// exhausted budget, invalid response or failed local solution. See [Work::local_failure].
    pub fn evaluate_discipline(
        &self,
        index: usize,
        values: ArrayView2<'_, f64>,
        work: &mut Work,
        local_error: &mut Array1<f64>,
    ) -> Result<Array2<f64>> {
        let d = self
            .disciplines
            .get(index)
            .ok_or_else(|| DesignOptError::InvalidInput("Invalid discipline index.".into()))?;
        if values.ncols() != self.initial_design.len() + self.output_scales.len()
            || local_error.len() != values.nrows()
            || d.inputs
                .iter()
                .any(|&i| values.column(i).iter().any(|v| !v.is_finite()))
        {
            return Err(DesignOptError::InvalidInput(format!(
                "{} needs complete rows with finite model inputs and one error per row.",
                d.name
            )));
        }
        let Some(controls) = self.response_solver(d)? else {
            work.reserve(index, values.nrows())?;
            return d.evaluate(values);
        };
        let ns = d.state_range.len();
        let ny = d.outputs.len();
        let initial = Array1::from_iter(
            d.state_range
                .clone()
                .map(|j| self.initial_states[j])
                .chain(controls.initial_outputs.iter().copied()),
        );
        let bound = |state: &Array1<f64>, limit: f64| {
            Array1::from_iter(
                d.state_range
                    .clone()
                    .map(|j| state[j])
                    .chain(std::iter::repeat_n(limit, ny)),
            )
        };
        let bounds = PointBounds::new(
            bound(&self.state_lower, f64::NEG_INFINITY),
            bound(&self.state_upper, f64::INFINITY),
        )?;
        let mut options = PowellHybridOptions::default();
        options.common.residual_tolerance = controls.tolerance;
        // A small residual gradient alone cannot certify a perturbed equation.
        options.common.gradient_tolerance = 0.;
        options.common.max_iterations = controls.max_iterations;
        options.common.retain_derivatives = false;
        options.common.history_limit = Some(1);
        let mut output = Array2::zeros((values.nrows(), ny));
        for (row, source) in values.outer_iter().enumerate() {
            let mut residual = |unknowns: ArrayView1<'_, f64>| {
                work.reserve(index, 1)?;
                let packed = Array1::from_iter(
                    d.inputs
                        .iter()
                        .map(|&i| source[i])
                        .chain(unknowns.iter().copied()),
                );
                let raw = d.raw_residual(packed.view().insert_axis(Axis(0)))?;
                let scaled = Array1::from_iter(
                    raw.row(0)
                        .iter()
                        .zip(&d.residual_scales)
                        .map(|(&v, &s)| scaled_difference(v, 0., s)),
                );
                if scaled.iter().any(|v| !v.is_finite()) {
                    return Err(DesignOptError::Evaluation(format!(
                        "{} scaled equations overflowed.",
                        d.name
                    )));
                }
                Ok(scaled)
            };
            let mut problem = EquationProblem::new(
                &mut residual,
                initial.clone(),
                None,
                Some(bounds.clone()),
                Default::default(),
            )?;
            let result = powell_hybrid(&mut problem, &options, None)?;
            if !result.success {
                work.local_failure = Some(LocalFailure {
                    name: d.name.clone(),
                    row,
                    status: result.status.as_str().into(),
                    message: result.message.clone(),
                    elapsed_seconds: result.elapsed_seconds,
                    point: result.point,
                    residuals: result.final_residuals,
                    iterations: result.n_iterations,
                });
                return Err(DesignOptError::Numerical(format!(
                    "{} failed at row {row}: {}",
                    d.name, result.message
                )));
            }
            local_error[row] = local_error[row].max(result.residual_norm.unwrap_or(f64::INFINITY));
            output
                .row_mut(row)
                .assign(&result.point.slice_axis(Axis(0), Slice::from(ns..)));
        }
        Ok(output)
    }
}
