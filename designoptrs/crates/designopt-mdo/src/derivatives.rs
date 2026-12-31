//! Analytical derivatives of disciplines, governing equations and response terms.
//!
//! Write the equilibrium of all outputs as `y = F(x, y)`, with design `x`.
//! The direct method solves `(I - F_y) dy/dx = F_x`. For a response `r(x, y)`,
//! the adjoint method solves `(I - F_y)^T w = r_y^T` and forms `r_x + w^T F_x`.
//! Both methods assume a differentiable equilibrium with a nonsingular linearization.
//! When the optimizer controls outputs or targets, the chain rule applies to the
//! trial values directly, even away from equilibrium.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, Axis};
use serde::{Deserialize, Serialize};

use crate::{Architecture, Problem, Work, scaled_difference};

/// Linear system used to differentiate the coupled equilibrium.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DerivativeMode {
    /// Solve one linear system per design variable.
    Direct,
    /// Solve a transposed system per requested response, including the outputs.
    Adjoint,
}

impl DerivativeMode {
    /// Methods available for the equilibrium linearization.
    pub const ALL: [Self; 2] = [Self::Direct, Self::Adjoint];

    /// Name used by DesignOptPy and in saved results.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Adjoint => "adjoint",
        }
    }
}
designopt_core::choice_deserialize!(DerivativeMode);

/// Total derivatives at a coupled equilibrium, in physical units.
///
/// Each matrix has one row per component in declaration order and one column
/// per design component. An absent constraint group has zero rows.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TotalDerivatives {
    /// Equilibrium outputs.
    pub outputs: Array2<f64>,
    /// Individual objective terms, before summation.
    pub objectives: Array2<f64>,
    /// Inequality residuals.
    pub inequalities: Array2<f64>,
    /// Equality residuals.
    pub equalities: Array2<f64>,
    /// Ratio of largest to smallest singular value of the equilibrium linearization.
    pub condition: f64,
}

/// First derivatives with respect to the physical variables of a formulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Derivatives {
    /// Gradient of the sum of all objective terms.
    pub gradient: Array1<f64>,
    /// One row per inequality residual, one column per packed variable.
    pub inequalities: Array2<f64>,
    /// User equality rows followed by scaled governing and consistency rows, when present.
    pub equalities: Array2<f64>,
}

/// A constant has no input columns. Its derivative is known without a callback.
pub(crate) fn require_jacobians(problem: &Problem, full: bool) -> Result<()> {
    let mut terms = problem
        .objectives
        .iter()
        .chain(&problem.inequalities)
        .chain(&problem.equalities);
    if problem.disciplines.iter().any(|d| {
        if full && d.has_residual() {
            !d.has_residual_jacobian()
        } else {
            !d.inputs.is_empty() && !d.has_jacobian()
        }
    }) || terms.any(|term| !term.inputs.is_empty() && !term.has_jacobian())
    {
        return Err(DesignOptError::InvalidInput(
            "Provide each required Jacobian, including residual Jacobians for full-state equations.".into(),
        ));
    }
    Ok(())
}

/// Assemble global columns by adding each local input's contribution.
/// Two local input positions can refer to the same global component.
fn partials(
    problem: &Problem,
    full: bool,
    inputs: ArrayView1<'_, f64>,
    values: ArrayView1<'_, f64>,
    work: &mut Work,
) -> Result<(DMatrix<f64>, DMatrix<f64>)> {
    let n = problem.initial_design.len();
    let m = problem.output_scales.len();
    if values.len() != n + m || !values.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "Expected finite design and output components in declaration order.".into(),
        ));
    }
    require_jacobians(problem, full)?;
    let mut model = DMatrix::<f64>::zeros(m, n + m);
    for (index, discipline) in problem.disciplines.iter().enumerate() {
        if discipline.inputs.is_empty() || full && discipline.has_residual() {
            continue;
        }
        work.reserve(index, 1)?;
        let local = discipline.derivative(inputs)?;
        for ((i, j), &entry) in local.indexed_iter() {
            model[(discipline.outputs[i] - n, discipline.inputs[j])] += entry;
        }
    }

    let terms = problem
        .objectives
        .iter()
        .chain(&problem.inequalities)
        .chain(&problem.equalities);
    let mut responses = DMatrix::<f64>::zeros(terms.clone().map(|t| t.width).sum(), n + m);
    let mut start = 0;
    for term in terms {
        if !term.inputs.is_empty() {
            let local = term.derivative(values)?;
            for ((i, j), &entry) in local.indexed_iter() {
                responses[(start + i, term.inputs[j])] += entry;
            }
        }
        start += term.width;
    }
    if !model.iter().chain(responses.iter()).all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "Nonfinite assembled partial derivatives.".into(),
        ));
    }
    Ok((model, responses))
}

/// Copy a block without assuming that nalgebra and ndarray share a storage order.
fn rows(matrix: &DMatrix<f64>, start: usize, count: usize) -> Array2<f64> {
    Array2::from_shape_fn((count, matrix.ncols()), |(i, j)| matrix[(start + i, j)])
}

/// Differentiate the coupled outputs and all terms at a supplied equilibrium.
///
/// Pass one finite row of physical design and converged output values in `values`.
/// The caller checks convergence before this call. Each discipline Jacobian costs
/// one row in `work`. The two modes return the same matrices in [`TotalDerivatives`].
///
/// # Errors
///
/// Returns an error for invalid inputs, unavailable or invalid partials, exhausted work,
/// or a singular or ill-conditioned equilibrium. The smallest singular value must exceed
/// `sqrt(f64::EPSILON) * max(1, largest singular value)`.
pub fn total_derivatives(
    problem: &Problem,
    values: ArrayView1<'_, f64>,
    mode: DerivativeMode,
    work: &mut Work,
) -> Result<TotalDerivatives> {
    let n = problem.initial_design.len();
    let m = problem.output_scales.len();
    let (model, terms) = partials(problem, false, values, values, work)?;
    let forcing = model.columns(0, n);
    let feedback = DMatrix::identity(m, m) - model.columns(n, m);
    let singular =
        || DesignOptError::Numerical("Singular or ill-conditioned feedback linearization.".into());
    let condition = {
        let spectrum = feedback.clone().svd(false, false).singular_values;
        let largest = spectrum[0];
        let smallest = spectrum[m - 1];
        if !largest.is_finite()
            || !smallest.is_finite()
            || smallest <= f64::EPSILON.sqrt() * largest.max(1.0)
        {
            return Err(singular());
        }
        largest / smallest
    };
    let direct = terms.columns(0, n);
    let indirect = terms.columns(n, m);
    let (outputs, totals) = match mode {
        DerivativeMode::Direct => {
            let response = feedback.lu().solve(&forcing).ok_or_else(singular)?;
            let totals = direct + indirect * &response;
            (rows(&response, 0, m), totals)
        }
        DerivativeMode::Adjoint => {
            // The first m right-hand sides select the outputs themselves.
            let mut rhs = DMatrix::identity(m, m + terms.nrows());
            rhs.columns_mut(m, terms.nrows())
                .copy_from(&indirect.transpose());
            let weights = feedback.transpose().lu().solve(&rhs).ok_or_else(singular)?;
            let effect = weights.transpose() * forcing;
            (rows(&effect, 0, m), direct + effect.rows(m, terms.nrows()))
        }
    };
    if !outputs.iter().chain(totals.iter()).all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "Nonfinite total derivatives.".into(),
        ));
    }
    let costs = problem.objectives.len();
    let inequalities = problem.inequalities.iter().map(|t| t.width).sum();
    Ok(TotalDerivatives {
        outputs,
        objectives: rows(&totals, 0, costs),
        inequalities: rows(&totals, costs, inequalities),
        equalities: rows(
            &totals,
            costs + inequalities,
            totals.nrows() - costs - inequalities,
        ),
        condition,
    })
}

/// Differentiate the objective sum and all residual groups of one formulation trial.
///
/// `packed` holds physical designs, then any proposed outputs, states and coupling
/// targets. `values` holds the same design and the outputs read by the terms.
/// Use a converged analysis for [`Architecture::Mdf`]. Each discipline Jacobian
/// costs one row in `work`. The returned [`Derivatives`] exclude solver coordinate scaling.
///
/// # Errors
///
/// Returns an error for incompatible trial vectors, proposed outputs without
/// governing equations, missing or invalid derivatives,
/// exhausted work, unrepresentable results or unresolved feedback in a coupled analysis.
pub fn derivatives(
    problem: &Problem,
    architecture: Architecture,
    packed: ArrayView1<'_, f64>,
    values: ArrayView1<'_, f64>,
    work: &mut Work,
) -> Result<Derivatives> {
    let n = problem.initial_design.len();
    let m = problem.output_scales.len();
    let proposed = matches!(architecture, Architecture::Sand | Architecture::Aao);
    if proposed
        && problem
            .disciplines
            .iter()
            .any(|d| !d.algebraic && !d.has_residual())
    {
        return Err(DesignOptError::InvalidInput(
            "Proposed outputs require governing equations.".into(),
        ));
    }
    let coupled = if matches!(architecture, Architecture::Idf | Architecture::Aao) {
        problem.coupling_columns.as_slice()
    } else {
        &[]
    };
    let governing = if proposed {
        m + problem.initial_states.len()
    } else {
        0
    };
    let target_start = n + governing;
    let width = target_start + coupled.len();
    if packed.len() != width
        || values.len() != n + m
        || !packed.iter().all(|v| v.is_finite())
        || !values.iter().all(|v| v.is_finite())
        || packed
            .iter()
            .take(target_start.min(n + m))
            .ne(values.iter().take(target_start.min(n + m)))
    {
        return Err(DesignOptError::InvalidInput(
            "Incompatible packed trial and model values.".into(),
        ));
    }
    let result = if architecture == Architecture::Mdf {
        let totals = total_derivatives(problem, values, DerivativeMode::Direct, work)?;
        Derivatives {
            gradient: totals.objectives.sum_axis(Axis(0)),
            inequalities: totals.inequalities,
            equalities: totals.equalities,
        }
    } else {
        // Disciplines read targets while terms read predictions or proposed outputs.
        let mut inputs = values.to_owned();
        for (k, &column) in coupled.iter().enumerate() {
            inputs[column] = packed[target_start + k];
        }
        let (model, terms) = partials(problem, proposed, inputs.view(), values, work)?;
        let mut computed = DMatrix::zeros(m, width);
        computed.columns_mut(0, n).copy_from(&model.columns(0, n));
        if architecture == Architecture::Sand {
            computed.columns_mut(n, m).copy_from(&model.columns(n, m));
        }
        for (k, &column) in coupled.iter().enumerate() {
            computed.set_column(target_start + k, &model.column(column));
        }

        // Proposed outputs vary independently. Otherwise apply the discipline chain rule.
        let response = if proposed {
            let mut selector = DMatrix::zeros(m, width);
            selector.columns_mut(n, m).fill_with_identity();
            selector
        } else {
            computed.clone()
        };
        let mut totals = terms.columns(n, m) * &response;
        for i in 0..terms.nrows() {
            for j in 0..n {
                totals[(i, j)] += terms[(i, j)];
            }
        }
        let costs = problem.objectives.len();
        let inequalities: usize = problem.inequalities.iter().map(|t| t.width).sum();
        let user = totals.nrows() - costs - inequalities;
        let mut equalities = Array2::zeros((user + governing + coupled.len(), width));
        for i in 0..user {
            for j in 0..width {
                equalities[[i, j]] = totals[(costs + inequalities + i, j)];
            }
        }
        let mut row = user;
        if proposed {
            // In a governing equation only discipline inputs can be targets.
            // Private states and proposed outputs always read their own columns.
            for (index, d) in problem.disciplines.iter().enumerate() {
                if d.has_residual() {
                    work.reserve(index, 1)?;
                    let local = d.equation_inputs(inputs.view(), packed, n + m);
                    let block = d.raw_residual_jacobian(local.view())?;
                    let columns = d
                        .inputs
                        .iter()
                        .map(|&col| {
                            coupled
                                .binary_search(&col)
                                .map_or(col, |k| target_start + k)
                        })
                        .chain(d.state_range.clone().map(|j| n + m + j))
                        .chain(d.outputs.iter().copied());
                    for (j, column) in columns.enumerate() {
                        for (i, &v) in block.column(j).iter().enumerate() {
                            equalities[[row + i, column]] += v;
                        }
                    }
                    for (i, &scale) in d.residual_scales.iter().enumerate() {
                        equalities
                            .row_mut(row + i)
                            .mapv_inplace(|v| scaled_difference(v, 0., scale));
                    }
                } else {
                    for (i, &c) in d.outputs.iter().enumerate() {
                        for j in 0..width {
                            equalities[[row + i, j]] = scaled_difference(
                                response[(c - n, j)],
                                computed[(c - n, j)],
                                d.residual_scales[i],
                            );
                        }
                    }
                }
                row += d.residual_scales.len();
            }
        }
        for (k, &column) in coupled.iter().enumerate() {
            let output = column - n;
            for j in 0..width {
                let target = if j == target_start + k { 1. } else { 0. };
                equalities[[row + k, j]] =
                    scaled_difference(target, response[(output, j)], problem.output_scales[output]);
            }
        }
        Derivatives {
            gradient: rows(&totals, 0, costs).sum_axis(Axis(0)),
            inequalities: rows(&totals, costs, inequalities),
            equalities,
        }
    };
    if !result
        .gradient
        .iter()
        .chain(&result.inequalities)
        .chain(&result.equalities)
        .all(|v| v.is_finite())
    {
        return Err(DesignOptError::Numerical(
            "Nonfinite formulation derivative.".into(),
        ));
    }
    Ok(result)
}
