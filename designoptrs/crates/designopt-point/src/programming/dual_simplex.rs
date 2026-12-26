//! Basis exchange between the two-phase tableau and bounded dual simplex.
//!
//! The caller rows keep the original variables and one slack per row.
//! A warm start solves for those rows again, so a saved basis never supplies
//! stale coefficients, prices or evidence. The primal and dual checks use
//! the same unpivoted scaled model as a cold solve.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    InfeasibilityCertificate, LinearProgram, OptimizationStatus, PivotRule, ProgramIteration,
    ProgramResult, SimplexModel, SimplexOptions, SimplexRow, Tableau, TableauRules, basis_dual,
    compensated_dot, empty_result, invalid, mark_tight_program_rows, objective_value, pivot,
    pivot_floor, qualified_residuals, set_objective_row, short_multipliers,
    simplex_coordinate_scales, simplex_gap_closed, simplex_model, simplex_own_scale_violation,
    simplex_point_evidence, simplex_primal_residual, verified_contradiction,
};
use designopt_core::Result;
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2};
use std::collections::VecDeque;

/// Caller-coordinate basic columns and nonbasic bound choices for a simplex warm start.
///
/// A basis selects one column per row. Each inequality has a nonnegative slack.
/// Each equality has a slack fixed at zero so a redundant row can keep a basic column.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SimplexBasis {
    /// Distinct zero-based column indices. The design variables come first,
    /// followed by the inequality slacks and then the equality slacks.
    pub columns: Vec<usize>,
    /// One flag per design variable. True selects the upper bound.
    /// False selects the lower bound, or zero when that bound is infinite.
    /// Basic variables must have false flags.
    pub at_upper: Vec<bool>,
    /// Number of inequalities among the original rows, excluding variable bounds.
    pub inequality_count: usize,
}

impl SimplexBasis {
    /// Check the indices, bound flags and row count.
    ///
    /// # Errors
    /// Returns `InvalidInput` for repeated or invalid indices, inconsistent bound
    /// flags, no variables or more inequalities than rows.
    pub fn validate(&self) -> Result<()> {
        let n = self.at_upper.len();
        if n == 0 || self.inequality_count > self.columns.len() {
            return invalid("warm_start must have variables and a valid inequality_count");
        }
        let mut basic = vec![false; n + self.columns.len()];
        for &j in &self.columns {
            if j >= basic.len() || basic[j] {
                return invalid("warm_start columns must be distinct and in range");
            }
            if j < n && self.at_upper[j] {
                return invalid("warm_start at_upper must be false for basic columns");
            }
            basic[j] = true;
        }
        Ok(())
    }

    /// Keep old slacks in row order and give each appended inequality its own basic slack.
    fn extend(&self, program: &LinearProgram) -> Result<Self> {
        let n = program.linear.len();
        let count = program.constraints.inequality_rhs.len();
        if self.at_upper.len() != n
            || self.inequality_count > count
            || self.columns.len() - self.inequality_count != program.constraints.equality_rhs.len()
        {
            return invalid(
                "warm_start must match the variables, equalities and prior inequalities",
            );
        }
        let mut next = self.clone();
        for j in &mut next.columns {
            if *j >= n + self.inequality_count {
                *j += count - self.inequality_count;
            }
        }
        next.columns
            .extend((n + self.inequality_count)..(n + count));
        next.inequality_count = count;
        Ok(next)
    }
}

/// Remove split columns and upper-bound rows. A nonbasic bound slack makes
/// the corresponding design column a nonbasic variable at its upper bound.
pub(super) fn caller_basis(
    model: &SimplexModel,
    tableau: &Tableau,
    redundant_equalities: &[usize],
) -> Option<SimplexBasis> {
    let n = model.scale.len();
    let mut at_upper = vec![false; n];
    let mut count = 0;
    let mut basic = vec![false; model.first_artificial];
    for &j in &tableau.basis {
        *basic.get_mut(j)? = true;
    }
    for (i, location) in model.locations.iter().enumerate() {
        match *location {
            SimplexRow::Inequality(_) => count += 1,
            SimplexRow::Upper(j) => at_upper[j] = !basic[model.design_columns + i],
        }
    }
    let mut columns = Vec::new();
    for &j in &tableau.basis {
        if j < model.design_columns {
            let original = if j < n { j } else { model.free[j - n] };
            if !at_upper[original] {
                columns.push(original);
            }
        } else if let SimplexRow::Inequality(i) = model.locations[j - model.design_columns] {
            columns.push(n + i);
        }
    }
    columns.extend(redundant_equalities.iter().map(|&i| n + count + i));
    if columns.len() != count + model.rhs.len() - model.locations.len() {
        return None;
    }
    let basis = SimplexBasis {
        columns,
        at_upper,
        inequality_count: count,
    };
    basis.validate().ok()?;
    Some(basis)
}

/// Solve B times the tableau equals the augmented rows, before any bound substitution.
fn caller_rows(program: &LinearProgram, columns: &[usize]) -> Option<DMatrix<f64>> {
    let rows = &program.constraints;
    let n = program.linear.len();
    let count = rows.inequality_rhs.len();
    let m = columns.len();
    let mut augmented = DMatrix::zeros(m, n + m + 1);
    for i in 0..m {
        let (row, rhs) = if i < count {
            (rows.inequality_matrix.row(i), rows.inequality_rhs[i])
        } else {
            (
                rows.equality_matrix.row(i - count),
                rows.equality_rhs[i - count],
            )
        };
        for j in 0..n {
            augmented[(i, j)] = row[j];
        }
        augmented[(i, n + i)] = 1.0;
        augmented[(i, n + m)] = rhs;
    }
    if m == 0 {
        return Some(augmented);
    }
    let basis = DMatrix::from_fn(m, m, |i, j| augmented[(i, columns[j])]);
    let result = basis.lu().solve(&augmented)?;
    result.iter().all(|v| v.is_finite()).then_some(result)
}

/// Rebuild the final rows from the supplied model to avoid accumulated pivot error.
pub(super) fn retain_basis(
    result: &mut ProgramResult,
    program: &LinearProgram,
    options: &SimplexOptions,
    basis: SimplexBasis,
) {
    if options.retain_tableau {
        result.tableau = caller_rows(program, &basis.columns)
            .map(|rows| Array2::from_shape_fn(rows.shape(), |(i, j)| rows[(i, j)]));
    }
    result.basis = Some(basis);
}

/// Substitute the nonbasic bounds into the rows without accumulating pivot displacements.
fn bounded_values(tableau: &Tableau, at_upper: &[bool], lower: &[f64], upper: &[f64]) -> Vec<f64> {
    let mut values: Vec<_> = (0..lower.len())
        .map(|j| {
            if at_upper[j] {
                upper[j]
            } else if lower[j].is_finite() {
                lower[j]
            } else {
                0.0
            }
        })
        .collect();
    for &j in &tableau.basis {
        values[j] = 0.0;
    }
    let fixed = values.clone();
    for (i, &j) in tableau.basis.iter().enumerate() {
        values[j] = compensated_dot(
            fixed
                .iter()
                .enumerate()
                .filter(|&(_, &value)| value != 0.0)
                .map(|(k, &value)| (tableau.rows[(i, k)], -value))
                .chain(std::iter::once((tableau.rows[(i, fixed.len())], 1.0))),
        );
    }
    values
}

/// Check the reduced cost of each available direction on its own cancellation scale.
fn dual_feasible(
    tableau: &Tableau,
    cost: &DVector<f64>,
    increase: &[bool],
    decrease: &[bool],
    tolerance: f64,
) -> bool {
    (0..cost.len()).all(|j| {
        let size = cost[j].abs()
            + tableau
                .basis
                .iter()
                .enumerate()
                .map(|(i, &k)| (cost[k] * tableau.rows[(i, j)]).abs())
                .sum::<f64>();
        let reduced = -tableau.rows[(tableau.basis.len(), j)];
        let margin = tolerance * size;
        margin.is_finite()
            && reduced.is_finite()
            && !(increase[j] && reduced < -margin || decrease[j] && reduced > margin)
    })
}

/// A blocked row can prove infeasibility only after a check on the supplied coefficients.
fn blocked_row(
    tableau: &Tableau,
    program: &LinearProgram,
    row: usize,
    sign: f64,
) -> Option<InfeasibilityCertificate> {
    let n = program.linear.len();
    let count = program.constraints.inequality_rhs.len();
    let weight = |i| sign * tableau.rows[(row, n + i)];
    let inequality = Array1::from_iter((0..count).map(|i| weight(i).max(0.0)));
    let equality = Array1::from_iter((count..tableau.basis.len()).map(weight));
    let (mut short_a, mut short_e) = (inequality.clone(), equality.clone());
    short_multipliers([&mut short_a, &mut short_e]);
    for (inequality_multipliers, equality_multipliers) in
        [(short_a, short_e), (inequality, equality)]
    {
        let (verified, _) =
            verified_contradiction(&inequality_multipliers, &equality_multipliers, program);
        if let Some(contradiction) = verified {
            return Some(InfeasibilityCertificate {
                inequality_multipliers,
                equality_multipliers,
                contradiction,
            });
        }
    }
    None
}

/// Reinsert upper-bound rows and split negative free coordinates for the certificate.
fn certificate_columns(
    model: &SimplexModel,
    basis: &SimplexBasis,
    point: &Array1<f64>,
) -> (Vec<usize>, DVector<f64>) {
    let n = point.len();
    let mut columns = Vec::new();
    let mut values = DVector::zeros(model.design_columns);
    for j in 0..n {
        values[j] = point[j] / model.scale[j] - model.scaled_lower[j];
    }
    for (k, &j) in model.free.iter().enumerate() {
        values[j] = point[j].max(0.0);
        values[n + k] = (-point[j]).max(0.0);
    }
    // Either part of a free column gives the same dual equation up to a sign.
    for &j in &basis.columns {
        if j < n {
            columns.push(j);
        } else if j < n + basis.inequality_count {
            columns.push(model.design_columns + (j - n));
        }
    }
    for (i, location) in model.locations.iter().enumerate() {
        if let SimplexRow::Upper(j) = *location {
            columns.push(if basis.at_upper[j] {
                j
            } else {
                model.design_columns + i
            });
        }
    }
    (columns, values)
}

/// Qualify the bounded candidate with the same unpivoted rows as the two-phase solver.
fn certified(
    result: &mut ProgramResult,
    program: &LinearProgram,
    options: &SimplexOptions,
    basis: &SimplexBasis,
) -> Result<bool> {
    let model = simplex_model(program, TableauRules::Plain)?;
    let (columns, values) = certificate_columns(&model, basis, &result.point);
    let mut check = |dual: Option<&DVector<f64>>| {
        let bound = simplex_point_evidence(result, &model, program, options, &columns, dual);
        result.feasible = Some(result.evidence.primal_residual <= options.feasibility_tolerance);
        result.evidence.dual_lower_bound.is_some()
            && qualified_residuals(result, options.optimality_tolerance)
            && simplex_gap_closed(&model, &values, bound, options.optimality_tolerance)
            && simplex_own_scale_violation(&result.point, &program.constraints)
                <= options.feasibility_tolerance
    };
    let dual = basis_dual(&model, &columns, &model.cost);
    if check(dual.as_ref()) {
        return Ok(true);
    }
    // A least-squares solve can leave a tiny nonzero multiplier on a zero-cost
    // free column. A direct solve supplies a second candidate for the same checks.
    let m = model.rhs.len();
    if columns.len() == m && m != 0 {
        let transposed = DMatrix::from_fn(m, m, |i, j| model.matrix[(j, columns[i])]);
        let target = DVector::from_fn(m, |i, _| model.cost[columns[i]]);
        if let Some(candidate) = transposed.lu().solve(&target)
            && candidate.iter().all(|v| v.is_finite())
        {
            return Ok(check(Some(&candidate)));
        }
    }
    Ok(false)
}

/// Try dual pivots on the supplied box. `None` selects a cold solve before the first pivot.
pub(super) fn solve(
    program: &LinearProgram,
    options: &SimplexOptions,
    start: &SimplexBasis,
) -> Result<Option<ProgramResult>> {
    let n = program.linear.len();
    let basis = start.extend(program)?;
    let count = basis.inequality_count;
    let m = basis.columns.len();
    let Some(rows) = caller_rows(program, &basis.columns) else {
        return Ok(None);
    };
    let mut tableau = Tableau {
        rows: rows.insert_row(m, 0.0),
        basis: basis.columns,
        scratch: DMatrix::zeros(0, 0),
    };
    let mut lower = program.bounds.lower.to_vec();
    let mut upper = program.bounds.upper.to_vec();
    lower.resize(n + m, 0.0);
    upper.resize(n + count, f64::INFINITY);
    upper.resize(n + m, 0.0);
    let mut cost = DVector::zeros(n + m);
    let mut at_upper = basis.at_upper;
    at_upper.resize(n + m, false);
    for j in 0..n {
        cost[j] = program.linear[j];
        at_upper[j] =
            (at_upper[j] && upper[j].is_finite()) || (!lower[j].is_finite() && upper[j] < 0.0);
    }
    for &j in &tableau.basis {
        at_upper[j] = false;
    }
    set_objective_row(&mut tableau, &cost);
    let mut values = bounded_values(&tableau, &at_upper, &lower, &upper);
    if !tableau
        .rows
        .iter()
        .chain(&values)
        .all(|value| value.is_finite())
    {
        return Ok(None);
    }
    let scale = simplex_coordinate_scales(&program.bounds);
    let mut units = scale.to_vec();
    for matrix in [
        &program.constraints.inequality_matrix,
        &program.constraints.equality_matrix,
    ] {
        for row in matrix.rows() {
            units.push(row.iter().zip(&scale).map(|(&a, &s)| a.abs() * s).sum());
        }
    }
    if units.iter().any(|unit| !unit.is_finite()) {
        return Ok(None);
    }

    let mut result = empty_result(n, &program.constraints);
    result.initial_point = Array1::from_iter((0..n).map(|j| values[j].clamp(lower[j], upper[j])));
    let mut history = VecDeque::new();
    loop {
        result.point = Array1::from_vec(values[..n].to_vec());
        let mut increase: Vec<_> = (0..n + m).map(|j| values[j] < upper[j]).collect();
        let mut decrease: Vec<_> = (0..n + m).map(|j| values[j] > lower[j]).collect();
        for &j in &tableau.basis {
            increase[j] = false;
            decrease[j] = false;
        }
        if !dual_feasible(
            &tableau,
            &cost,
            &increase,
            &decrease,
            options.optimality_tolerance,
        ) {
            if result.n_iterations == 0 {
                return Ok(None);
            }
            result.message = "A dual simplex pivot lost dual feasibility.".into();
            break;
        }

        // Dantzig takes the largest violation. Bland takes the lowest basic column index.
        let mut leaving: Option<(usize, f64)> = None;
        for (i, &j) in tableau.basis.iter().enumerate() {
            let violation = (lower[j] - values[j]).max(values[j] - upper[j]);
            let allowance = options.feasibility_tolerance * units[j].max(values[j].abs());
            if violation > allowance
                && leaving.is_none_or(|(row, largest)| match options.pivot_rule {
                    PivotRule::Dantzig => violation > largest,
                    PivotRule::Bland => j < tableau.basis[row],
                })
            {
                leaving = Some((i, violation));
            }
        }
        let Some((row, _)) = leaving else {
            // A fixed nonbasic can use either bound. Choose the sign of its multiplier.
            for j in 0..n {
                if lower[j] == upper[j] && !tableau.basis.contains(&j) {
                    at_upper[j] = tableau.rows[(m, j)] > 0.0;
                }
            }
            let basis = SimplexBasis {
                columns: tableau.basis,
                at_upper: at_upper[..n].to_vec(),
                inequality_count: count,
            };
            if certified(&mut result, program, options, &basis)? {
                result.status = OptimizationStatus::Optimal;
                result.success = true;
                result.message =
                    "The bounded dual simplex restored feasibility and verified the dual bound."
                        .into();
                retain_basis(&mut result, program, options, basis);
            } else {
                result.message =
                    "The bounded simplex candidate failed the independent endpoint checks.".into();
            }
            break;
        };
        let departing = tableau.basis[row];
        let sign = if values[departing] < lower[departing] {
            1.0
        } else {
            -1.0
        };

        // The signed rate measures repair per unit increase. For a decrease,
        // both cost and rate reverse sign, so their ratio stays the same.
        let mut entering: Option<(usize, f64)> = None;
        for j in 0..n + m {
            let rate = -sign * tableau.rows[(row, j)];
            if (increase[j] && rate > 0.0) || (decrease[j] && rate < 0.0) {
                let ratio = (-tableau.rows[(m, j)] / rate).max(0.0);
                if entering.is_none_or(|(_, best)| ratio < best) {
                    entering = Some((j, ratio));
                }
            }
        }
        if entering.is_some() && result.n_iterations >= options.max_iterations {
            result.status = OptimizationStatus::MaxIterations;
            result.message = "The dual simplex pivot budget was exhausted.".into();
            break;
        }
        // A rounded zero can look like a repair direction. A first unsafe
        // pivot declines the warm start. Later pivots must keep their count.
        let tiny = entering.is_some_and(|(j, _)| {
            tableau.rows[(row, j)].abs() <= pivot_floor(&tableau, j, f64::EPSILON.sqrt())
        });
        if tiny && result.n_iterations == 0 {
            return Ok(None);
        }
        let Some((j, ratio)) = entering.filter(|_| !tiny) else {
            result.infeasibility_certificate = blocked_row(&tableau, program, row, sign);
            if result.infeasibility_certificate.is_some() {
                result.status = OptimizationStatus::Infeasible;
                result.message = "A blocked dual simplex row proved infeasibility.".into();
            } else {
                result.message =
                    "No reliable dual pivot or separating certificate was available.".into();
            }
            break;
        };
        if !ratio.is_finite() || !pivot(&mut tableau, row, j) {
            result.message = "The dual ratio or pivot exceeded finite precision.".into();
            break;
        }
        at_upper[departing] = sign < 0.0;
        at_upper[j] = false;
        // Reprice from the new basis so zero costs cannot keep old rounding errors.
        set_objective_row(&mut tableau, &cost);
        let old_value = values[j];
        values = bounded_values(&tableau, &at_upper, &lower, &upper);
        result.n_iterations += 1;
        if !values.iter().all(|v| v.is_finite()) {
            result.message = "The dual pivot produced a nonfinite basic value.".into();
            break;
        }
        if options.retain_history && options.history_limit != Some(0) {
            let point = Array1::from_vec(values[..n].to_vec());
            history.push_back(ProgramIteration {
                iteration: result.n_iterations,
                phase: 2,
                objective_value: objective_value(&point, &program.linear, program.constant, None),
                point,
                active_inequalities: Vec::new(),
                basis: tableau.basis.clone(),
                at_upper: Some(at_upper[..n].to_vec()),
                step_size: (values[j] - old_value).abs(),
                tableau: options.retain_tableau.then(|| {
                    Array2::from_shape_fn(tableau.rows.shape(), |(i, k)| tableau.rows[(i, k)])
                }),
                interior_point: None,
                admm: None,
            });
            if options
                .history_limit
                .is_some_and(|limit| history.len() > limit)
            {
                history.pop_front();
            }
        }
    }
    result.history = history.into();
    if result.feasible.is_none() {
        result.objective_value =
            objective_value(&result.point, &program.linear, program.constant, None);
        result.evidence.primal_residual =
            simplex_primal_residual(&result.point, &program.constraints, &program.bounds);
        result.feasible = Some(result.evidence.primal_residual <= options.feasibility_tolerance);
    }
    mark_tight_program_rows(
        &mut result,
        &program.constraints,
        &program.bounds,
        options.feasibility_tolerance,
    );
    Ok(Some(result))
}
