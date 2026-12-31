//! Acceleration in scaled response coordinates.
//!
//! With residual r = y - F(y), Newton solves Jp = -r. Broyden approximates
//! J by enforcing the most recent secant with minimum change to the matrix.
//! Anderson fits r with residual differences, then applies the same combination
//! to the relaxed response differences. Aitken instead adjusts one scalar weight.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector, linalg::SVD};
use ndarray::{Array2, Axis};

use super::{AnalysisMethod, Differentiation, Evaluator, scaled_difference};

pub(super) fn relax(old: f64, new: f64, weight: f64) -> f64 {
    if weight == 1.0 {
        new
    } else if old.is_sign_negative() == new.is_sign_negative() {
        old + weight * (new - old)
    } else {
        // Opposite signs can overflow before multiplication by the weight.
        (1.0 - weight) * old + weight * new
    }
}

pub(super) struct Iteration {
    weight: f64,
    previous: Option<DVector<f64>>,
    residual: Option<DVector<f64>>,
    matrix: Option<DMatrix<f64>>,
    steps: Vec<DVector<f64>>,
    changes: Vec<DVector<f64>>,
}

impl Iteration {
    pub(super) fn new(weight: f64) -> Self {
        Self {
            weight,
            previous: None,
            residual: None,
            matrix: None,
            steps: Vec::new(),
            changes: Vec::new(),
        }
    }

    fn aitken(&mut self, residual: DVector<f64>) -> f64 {
        if let Some(last) = &self.residual {
            let change = &residual - last;
            let norm = change.norm_squared();
            if norm > 0.0 && norm.is_finite() {
                let estimate = -self.weight * last.dot(&change) / norm;
                if estimate.is_finite() {
                    self.weight = estimate.clamp(1e-4, 1.0);
                }
            }
        }
        self.residual = Some(residual);
        self.weight
    }

    fn direction(
        &mut self,
        y: DVector<f64>,
        scales: &[f64],
        residual: DVector<f64>,
        depth: usize,
    ) -> Option<DVector<f64>> {
        let n = y.len();
        let previous = self.previous.replace(y.clone());
        let last = self.residual.replace(residual.clone());
        let (Some(previous), Some(last)) = (previous, last) else {
            // First step uses ordinary relaxation.
            if depth == 0 {
                self.matrix = Some(DMatrix::identity(n, n));
            }
            return None;
        };
        let step = (&y - previous).component_div(&DVector::from_column_slice(scales));
        let change = &residual - last;
        let direction = if !step.iter().chain(change.iter()).all(|v| v.is_finite()) {
            None
        } else if depth > 0 {
            self.anderson(step, change, &residual, depth)
        } else {
            self.broyden(step, change, &residual)
        };
        if direction.is_none() {
            *self = Self::new(self.weight);
        }
        direction
    }

    fn broyden(
        &mut self,
        step: DVector<f64>,
        change: DVector<f64>,
        residual: &DVector<f64>,
    ) -> Option<DVector<f64>> {
        let matrix = self.matrix.as_mut()?;
        let norm = step.norm_squared();
        if norm > 0.0 && norm.is_finite() {
            *matrix += (change - &*matrix * &step) * step.transpose() / norm;
        }
        solve(matrix.clone(), residual, self.weight)
    }

    fn anderson(
        &mut self,
        step: DVector<f64>,
        change: DVector<f64>,
        residual: &DVector<f64>,
        depth: usize,
    ) -> Option<DVector<f64>> {
        self.steps.push(step);
        self.changes.push(change);
        if self.steps.len() > depth {
            self.steps.remove(0);
            self.changes.remove(0);
        }
        let differences = DMatrix::from_columns(&self.changes);
        let images = DMatrix::from_columns(&self.steps) - self.weight * &differences;
        let cutoff = f64::EPSILON * differences.nrows().max(differences.ncols()) as f64;
        let svd = SVD::try_new_unordered(differences, true, true, f64::EPSILON, 1000)?;
        let threshold = cutoff * svd.singular_values.max();
        if !threshold.is_finite() {
            return None;
        }
        let coefficients = svd.solve(residual, threshold).ok()?;
        let direction = -self.weight * residual - images * coefficients;
        direction.iter().all(|v| v.is_finite()).then_some(direction)
    }
}

fn solve(matrix: DMatrix<f64>, residual: &DVector<f64>, weight: f64) -> Option<DVector<f64>> {
    if !matrix.iter().all(|v| v.is_finite()) {
        return None;
    }
    let direction = -weight * matrix.lu().solve(residual)?;
    direction.iter().all(|v| v.is_finite()).then_some(direction)
}

pub(super) struct FeedbackStep<'a> {
    pub group: usize,
    pub scales: &'a [f64],
    pub active: &'a [usize],
    pub current: &'a Array2<f64>,
    pub checked: &'a Array2<f64>,
}

impl Evaluator<'_, '_, '_> {
    pub(super) fn update(
        &mut self,
        step: FeedbackStep<'_>,
        candidate: &mut Array2<f64>,
        memory: &mut [Iteration],
    ) -> Result<()> {
        let feedback = &self.problem.groups[step.group].feedback;
        let options = self.options;
        let mut unresolved = Vec::new();
        let mut residuals = Vec::new();
        for i in 0..step.active.len() {
            for &j in feedback {
                candidate[[i, j]] = relax(
                    step.current[[i, j]],
                    step.checked[[i, j]],
                    options.relaxation,
                );
            }
            if options.method == AnalysisMethod::Jacobi && !options.adaptive_relaxation {
                continue;
            }
            let residual = DVector::from_iterator(
                feedback.len(),
                feedback.iter().enumerate().map(|(k, &j)| {
                    scaled_difference(step.current[[i, j]], step.checked[[i, j]], step.scales[k])
                }),
            );
            if residual.iter().all(|r| r.is_finite()) && residual.iter().any(|&r| r != 0.0) {
                unresolved.push(i);
                residuals.push(residual);
            }
        }
        if unresolved.is_empty() {
            return Ok(());
        }
        let matrices = if options.method == AnalysisMethod::Newton {
            self.jacobians(&step, &unresolved)?
        } else {
            Vec::new()
        };
        let mut matrices = matrices.into_iter();
        for (i, residual) in unresolved.into_iter().zip(residuals) {
            let row = step.active[i];
            if options.adaptive_relaxation {
                let weight = memory[row].aitken(residual);
                for &j in feedback {
                    candidate[[i, j]] = relax(step.current[[i, j]], step.checked[[i, j]], weight);
                }
                continue;
            }
            let y = DVector::from_iterator(
                feedback.len(),
                feedback.iter().map(|&j| step.current[[i, j]]),
            );
            let correction = if let Some(matrix) = matrices.next() {
                solve(matrix, &residual, options.relaxation)
            } else {
                let depth = if options.method == AnalysisMethod::Anderson {
                    options.anderson_depth
                } else {
                    0
                };
                memory[row].direction(y.clone(), step.scales, residual, depth)
            };
            if let Some(direction) = correction {
                let trial = y + direction.component_mul(&DVector::from_column_slice(step.scales));
                if trial.iter().all(|v| v.is_finite()) {
                    for (k, &j) in feedback.iter().enumerate() {
                        candidate[[i, j]] = trial[k];
                    }
                } else if !memory.is_empty() {
                    memory[row] = Iteration::new(options.relaxation);
                }
            }
        }
        Ok(())
    }

    fn jacobians(
        &mut self,
        step: &FeedbackStep<'_>,
        unresolved: &[usize],
    ) -> Result<Vec<DMatrix<f64>>> {
        let group = &self.problem.groups[step.group];
        let feedback = &group.feedback;
        let n = feedback.len();
        let mut matrices = vec![DMatrix::identity(n, n); unresolved.len()];
        if self.options.differentiation == Differentiation::Analytical {
            for &d in &group.disciplines {
                let discipline = &self.problem.disciplines[d];
                for (matrix, &i) in matrices.iter_mut().zip(unresolved) {
                    self.work.reserve(d, 1)?;
                    let block = discipline.derivative(step.current.row(i))?;
                    for (a, column) in discipline.outputs.iter().enumerate() {
                        let Some(r) = feedback.iter().position(|j| j == column) else {
                            continue;
                        };
                        for (b, input) in discipline.inputs.iter().enumerate() {
                            if let Some(c) = feedback.iter().position(|j| j == input) {
                                matrix[(r, c)] -= block[[a, b]] * (step.scales[c] / step.scales[r]);
                            }
                        }
                    }
                }
            }
            return Ok(matrices);
        }

        for (j, &column) in feedback.iter().enumerate() {
            let mut probe = step.current.select(Axis(0), unresolved);
            for item in probe.column_mut(column) {
                let old = *item;
                *item += self.options.difference_step * old.abs().max(step.scales[j]);
                if !item.is_finite() || *item <= old {
                    return Err(DesignOptError::Numerical(
                        "Newton probe cannot resolve a finite change. Adjust difference_step."
                            .into(),
                    ));
                }
            }
            let mut tested = probe.clone();
            self.simultaneous(&group.disciplines, &probe, &mut tested)?;
            for (k, &row) in unresolved.iter().enumerate() {
                let delta = probe[[k, column]] - step.current[[row, column]];
                for (r, &out) in feedback.iter().enumerate() {
                    let difference = tested[[k, out]] - step.checked[[row, out]];
                    matrices[k][(r, j)] -= (difference / delta) * (step.scales[j] / step.scales[r]);
                    // A unit slope can cancel the diagonal within response roundoff.
                    let rounding =
                        f64::EPSILON * tested[[k, out]].abs().max(step.checked[[row, out]].abs());
                    if r == j && (delta - difference).abs() <= rounding {
                        matrices[k][(r, j)] = 0.0;
                    }
                }
            }
        }
        Ok(matrices)
    }
}
