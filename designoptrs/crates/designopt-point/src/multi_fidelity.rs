//! Multi-fidelity minimization in a finite design box.
//!
//! The resource sets the effort per design, such as the number of simulation steps.
//! The objective at the largest resource defines the target. Cheaper evaluations
//! help select designs when they predict the target ranking. Rankings can reverse
//! as the resource increases, so each resource needs a separate comparison.
//!
//! # Example
//!
//! The preferred design changes when the simulation uses more resource.
//!
//! ```
//! use designopt_point::{MultiFidelityProblem, PointBounds};
//! use ndarray::{ArrayView2, array};
//!
//! let mut objective = |x: ArrayView2<'_, f64>, resource: f64| {
//!     Ok(x.column(0).mapv(|v| (v - 1. / resource).powi(2)))
//! };
//! let bounds = PointBounds::new(array![0.], array![1.])?;
//! let problem = MultiFidelityProblem::new(
//!     &mut objective, bounds, 1., 4., Default::default(), None,
//! )?;
//! let designs = array![[0.25], [1.]];
//! let (minimum, maximum) = (problem.min_resource(), problem.max_resource());
//! let low = (problem.objective)(designs.view(), minimum)?;
//! let high = (problem.objective)(designs.view(), maximum)?;
//! assert_eq!(low, array![0.5625, 0.]);
//! assert_eq!(high, array![0., 0.5625]);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView2};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

use crate::{EvaluationBudget, EvaluationCounts, PointBounds};

/// Return one finite objective value per design row in input order.
/// The second argument sets the same resource for every row in the batch.
pub type MultiFidelityObjective<'a> =
    dyn FnMut(ArrayView2<'_, f64>, f64) -> Result<Array1<f64>> + 'a;

/// A scalar objective with a range of evaluation costs per design.
///
/// Each solver call starts with fresh row and resource budgets.
/// A promotion evaluates a design again at a higher resource. It costs a new row
/// and the full higher resource. For example, three rows at resource 2 and one
/// promotion to resource 4 cost four rows and `3 * 2 + 4 = 10` resource units.
pub struct MultiFidelityProblem<'a> {
    /// Objective callback. Direct calls bypass the solver budgets.
    pub objective: &'a mut MultiFidelityObjective<'a>,
    bounds: PointBounds,
    min_resource: f64,
    max_resource: f64,
    evaluation_budget: EvaluationBudget,
    resource_budget: Option<f64>,
}

impl<'a> MultiFidelityProblem<'a> {
    /// Check the design and resource domains without calling the objective.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for infinite bounds, nonfinite amounts,
    /// a nonpositive minimum, a maximum below the minimum or a negative resource budget.
    pub fn new(
        objective: &'a mut MultiFidelityObjective<'a>,
        bounds: PointBounds,
        min_resource: f64,
        max_resource: f64,
        evaluation_budget: EvaluationBudget,
        resource_budget: Option<f64>,
    ) -> Result<Self> {
        if bounds
            .lower()
            .iter()
            .chain(bounds.upper())
            .any(|x| !x.is_finite())
        {
            return Err(DesignOptError::InvalidInput("bounds must be finite".into()));
        }
        if !min_resource.is_finite() || min_resource <= 0. {
            return Err(DesignOptError::InvalidInput(
                "min_resource must be positive and finite".into(),
            ));
        }
        if !max_resource.is_finite() || max_resource < min_resource {
            return Err(DesignOptError::InvalidInput(
                "max_resource must be finite and at least min_resource".into(),
            ));
        }
        if resource_budget.is_some_and(|budget| !budget.is_finite() || budget < 0.) {
            return Err(DesignOptError::InvalidInput(
                "resource_budget must be finite and nonnegative".into(),
            ));
        }
        Ok(Self {
            objective,
            bounds,
            min_resource,
            max_resource,
            evaluation_budget,
            resource_budget,
        })
    }

    /// Closed finite design box. Equal endpoints fix a variable.
    pub fn design_bounds(&self) -> &PointBounds {
        &self.bounds
    }

    /// Smallest resource per design, positive and finite.
    pub fn min_resource(&self) -> f64 {
        self.min_resource
    }

    /// Largest resource per design, finite and at least [`Self::min_resource`].
    pub fn max_resource(&self) -> f64 {
        self.max_resource
    }

    /// Cap on objective rows, including repeated designs. The default allows unlimited rows.
    pub fn evaluation_budget(&self) -> EvaluationBudget {
        self.evaluation_budget
    }

    /// Finite nonnegative cap on the exact sum of the floating-point charges.
    /// `None` sets no limit.
    pub fn resource_budget(&self) -> Option<f64> {
        self.resource_budget
    }
}

/// Objective work and resource spent in one solver call.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct MultiFidelityCounts {
    /// Rows and batches that reached the objective, including failed calls.
    #[serde(flatten)]
    pub evaluations: EvaluationCounts,
    /// Total resource rounded to `f64`. Positive infinity means the total overflowed.
    pub resource: f64,
}

impl std::ops::Deref for MultiFidelityCounts {
    type Target = EvaluationCounts;

    fn deref(&self) -> &EvaluationCounts {
        &self.evaluations
    }
}

fn exact(amount: f64) -> BigRational {
    BigRational::from_float(amount).expect("validated finite resource amount")
}

pub(crate) struct MultiFidelityEvaluator<'run, 'a> {
    pub(crate) problem: &'run mut MultiFidelityProblem<'a>,
    limit: Option<usize>,
    evaluations: EvaluationCounts,
    // Rounding after each batch can lose small charges after a large one.
    budget: Option<BigRational>,
    spent: BigRational,
}

impl<'run, 'a> MultiFidelityEvaluator<'run, 'a> {
    pub(crate) fn new(
        problem: &'run mut MultiFidelityProblem<'a>,
        max_evaluations: Option<usize>,
    ) -> Self {
        let limit = problem
            .evaluation_budget
            .total
            .into_iter()
            .chain(max_evaluations)
            .min();
        let budget = problem.resource_budget.map(exact);
        Self {
            problem,
            limit,
            evaluations: EvaluationCounts::default(),
            budget,
            spent: BigRational::zero(),
        }
    }

    pub(crate) fn counts(&self) -> MultiFidelityCounts {
        MultiFidelityCounts {
            evaluations: self.evaluations,
            resource: self.spent.to_f64().unwrap_or(f64::INFINITY),
        }
    }

    pub(crate) fn row_limit_reached(&self) -> bool {
        self.limit == Some(self.evaluations.objective)
    }

    pub(crate) fn resource_limit_reached(&self) -> bool {
        self.budget.as_ref() == Some(&self.spent)
    }

    /// Limit a rung before allocating or sampling its designs.
    pub(crate) fn affordable_rows(&self, requested: usize, resource: f64) -> Result<usize> {
        if !(self.problem.min_resource..=self.problem.max_resource).contains(&resource) {
            return Err(DesignOptError::InvalidInput(
                "resource must lie between min_resource and max_resource".into(),
            ));
        }
        let remaining = self.limit.unwrap_or(usize::MAX) - self.evaluations.objective;
        let mut size = requested.min(remaining);
        if let Some(budget) = &self.budget {
            let capacity = (budget - &self.spent) / exact(resource);
            // The nonnegative quotient truncates to whole rows. It can exceed usize::MAX.
            size = size.min(capacity.to_usize().unwrap_or(usize::MAX));
        }
        Ok(size)
    }

    /// Admit the entire batch or deny it without charging either budget.
    pub(crate) fn objective(
        &mut self,
        points: ArrayView2<'_, f64>,
        resource: f64,
    ) -> Result<Array1<f64>> {
        let bounds = &self.problem.bounds;
        if points.ncols() != bounds.dimension()
            || points.rows().into_iter().any(|row| !bounds.contains(row))
        {
            return Err(DesignOptError::InvalidInput(
                "points must match and lie inside bounds".into(),
            ));
        }
        let size = points.nrows();
        if self.affordable_rows(size, resource)? < size {
            return Err(DesignOptError::Evaluation(
                "objective batch exceeds the row or resource budget".into(),
            ));
        }
        if size == 0 {
            return Ok(Array1::zeros(0));
        }
        self.spent += exact(resource) * BigRational::from_integer(size.into());
        self.evaluations.objective += size;
        self.evaluations.objective_batches += 1;
        let values = (self.problem.objective)(points, resource)?;
        if values.len() != size || values.iter().any(|v| !v.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "objective must return one finite value per design".into(),
            ));
        }
        Ok(values)
    }
}

#[cfg(test)]
#[path = "../tests/unit/multi_fidelity.rs"]
mod tests;
