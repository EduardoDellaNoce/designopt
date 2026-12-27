//! Simplicial homology global optimization (SHGO) on a finite continuous box.
//!
//! The Freudenthal (Kuhn) triangulation splits each grid cell into simplices.
//! Each ordering of the free coordinates defines a path between opposite corners.
//! Each step increases one coordinate by one grid interval. The vertices along
//! the path form one simplex. Two distinct vertices share an edge exactly when
//! their index differences in one direction are all zero or one. This gives
//! the neighbor graph without listing the coordinate permutations.
//!
//! Each vertex ranked strictly better than every neighbor enters the minimizer
//! pool. Equal neighbors exclude each other. Each pool vertex starts a local run.
//! An empty pool starts one run at the best finite vertex. The outer search ranks
//! vertices and freshly evaluated endpoints under the same constraint and merit
//! policy. The local solver can use a different policy.
//!
//! Refinement bisects all intervals and reuses old observations. This assumes
//! deterministic, row-independent evaluations. Grid size grows exponentially
//! with the number of free coordinates.
//!
//! Pool size estimates how many separate regions appear as the objective
//! threshold rises. A stable count can miss basins between samples. The guarantee
//! in Endres, Sandrock and Focke (2018, theorem 5) assumes Lipschitz continuity,
//! finitely many local minima and adequate sampling. This solver cannot verify
//! these assumptions. A local stopping test need not prove a minimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView2, Axis};

use crate::constrained::ConstraintResiduals;
use crate::local_run::{LocalRunRecord, local_row_cap, run_local, validate_local_solver};
use crate::multistart::distinct;
use crate::population::{
    ConstraintSelection, PopulationFeasibilityOptions, physical_violation,
    validate_feasibility_options,
};
use crate::results::retain_record;
use crate::workflow::{PointProblem, PointSolver};
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, ObjectiveEvaluation,
    ObjectiveEvaluator, ObservationWitness, OptimizationStatus, PointBounds, QualificationEvidence,
    qualify_result,
};

/// Controls for [`simplicial_homology_global_optimization`].
#[derive(Clone, Debug)]
pub struct SimplicialHomologyOptions {
    /// Initial intervals per free coordinate, from 1 through min(2^53, usize::MAX - 1). Default 2.
    /// With d free coordinates the grid has `(initial_subdivisions + 1)^d` vertices.
    pub initial_subdivisions: usize,
    /// Positive count of consecutive refinements with unchanged pool size.
    /// Default `Some(2)`. A smaller count can miss narrow basins. None disables this stop.
    pub stable_iterations: Option<usize>,
    /// Positive grid limit, including the first grid. Default 6.
    pub max_iterations: usize,
    /// Total objective and constraint row cap, including local runs and endpoint scoring.
    /// Zero admits no observations. Default 100000.
    pub max_evaluations: usize,
    /// Local solver with its options. Default [`PointSolver::NelderMead`].
    pub local_solver: Box<PointSolver>,
    /// Finite nonnegative Euclidean distance for merging endpoints in design units. Default 1e-6.
    pub candidate_tolerance: f64,
    /// Compare constraint excess before merit or use merit alone.
    /// Default [`ConstraintSelection::FeasibleFirst`].
    pub constraint_selection: ConstraintSelection,
    /// Outer merit policy for the scalar objective. Default no constraint terms.
    /// Constraint terms require [`ConstraintSelection::ScalarMerit`].
    pub evaluation: EvaluationOptions,
    /// Keep completed grids in history. Default true. The result always keeps local runs.
    pub retain_history: bool,
    /// Keep the first, latest and every nth grid. Positive with default 1.
    pub history_stride: usize,
    /// Positive limit on recent retained records. Default None keeps all selected records.
    pub history_limit: Option<usize>,
    /// Keep the best merit decomposition per grid. Default false.
    /// This also runs penalty and barrier policies at zero weight.
    pub retain_evaluations: bool,
}

impl Default for SimplicialHomologyOptions {
    fn default() -> Self {
        Self {
            initial_subdivisions: 2,
            stable_iterations: Some(2),
            max_iterations: 6,
            max_evaluations: 100_000,
            local_solver: Box::new(PointSolver::NelderMead(Default::default())),
            candidate_tolerance: 1e-6,
            constraint_selection: ConstraintSelection::FeasibleFirst,
            evaluation: EvaluationOptions::default(),
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            retain_evaluations: false,
        }
    }
}

impl SimplicialHomologyOptions {
    /// Check grid settings, local solver and outer merit policy before sampling.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls or incompatible options.
    pub fn validate(&self) -> Result<()> {
        if self.initial_subdivisions == 0
            || self.initial_subdivisions == usize::MAX
            || self.initial_subdivisions as u64 > 1_u64 << 53
        {
            return Err(DesignOptError::InvalidInput(
                "initial_subdivisions must be positive, at most 2^53 and less than usize::MAX"
                    .into(),
            ));
        }
        if self.stable_iterations == Some(0)
            || self.max_iterations == 0
            || self.history_stride == 0
            || self.history_limit == Some(0)
        {
            return Err(DesignOptError::InvalidInput(
                "stable_iterations, max_iterations, history_stride and history_limit must be positive when supplied".into(),
            ));
        }
        if !self.candidate_tolerance.is_finite() || self.candidate_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "candidate_tolerance must be finite and nonnegative".into(),
            ));
        }
        validate_local_solver(&self.local_solver)?;
        validate_feasibility_options(
            &PopulationFeasibilityOptions {
                evaluation: self.evaluation.clone(),
                constraint_selection: self.constraint_selection,
                ..Default::default()
            },
            true,
        )
    }
}

/// One completed grid and the best outer observation so far.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SimplicialHomologyIteration {
    /// One-based grid number.
    pub iteration: usize,
    /// Best outer design through this grid.
    pub point: Array1<f64>,
    /// Outer merit at that observation.
    pub objective_value: f64,
    /// Optional merit decomposition of that observation.
    pub evaluation: Option<ObjectiveEvaluation>,
    /// Intervals per free coordinate.
    pub subdivisions: usize,
    /// All vertices, including those from previous grids.
    pub vertex_count: usize,
    /// Strict graph minima, excluding any fallback start.
    pub pool_size: usize,
    /// Consecutive refinements with unchanged pool size.
    pub stable_iterations: usize,
    /// Local starts in outer rank order, one row per run.
    pub starts: Array2<f64>,
    /// Cumulative work, including local solves.
    pub counts: EvaluationCounts,
    /// Wall time through this grid in seconds.
    pub elapsed_seconds: f64,
}

/// Return true to stop after a completed grid and its local runs, independently of history retention.
pub type SimplicialHomologyProgressCallback<'a> =
    dyn FnMut(&SimplicialHomologyIteration) -> bool + 'a;

/// Best outer observation and local evidence from the triangulations.
///
/// A fixed box needs only its single observation. Adjacent grid coordinates that
/// coincide in floating-point arithmetic stop refinement with `NoRepresentableProgress`.
#[derive(Clone, Debug)]
pub struct SimplicialHomologyResult {
    /// Best vertex or rescored endpoint, including observations on a partial grid.
    /// Without observations, the projected first supplied design or the lower corner.
    pub point: Array1<f64>,
    /// Outer merit. None without an observation.
    pub objective_value: Option<f64>,
    /// Lower corner if evaluated, otherwise the unevaluated placeholder.
    pub initial_point: Array1<f64>,
    /// Outer merit of the first observation. None when unavailable.
    pub initial_objective_value: Option<f64>,
    /// Residuals of the accepted observation. None without constraints or an observation.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Qualified stop status.
    pub status: OptimizationStatus,
    /// Solver stop status before workflow selection.
    pub solver_status: OptimizationStatus,
    /// Always false because the search has no global certificate.
    pub success: bool,
    /// Whether a row or grid limit stopped the search.
    pub budget_exhausted: bool,
    /// Feasibility of the returned design. None without an observation.
    pub feasible: Option<bool>,
    /// Largest raw constraint excess. None when feasibility is unavailable.
    pub constraint_violation: Option<f64>,
    /// Reason for stopping.
    pub message: String,
    /// Completed grids before history thinning.
    pub n_iterations: usize,
    /// Total work, counting each local solve as one subproblem in addition to its own.
    pub counts: EvaluationCounts,
    /// Wall time in seconds.
    pub elapsed_seconds: f64,
    /// Selected completed grids in order.
    pub history: Vec<SimplicialHomologyIteration>,
    /// Every attempted local solve with its own status, costs and evidence.
    pub local_runs: Vec<LocalRunRecord>,
    /// Indices of finite local endpoints with finite outer merits in outer rank order.
    /// Each lies beyond the candidate tolerance of all earlier representatives.
    pub candidate_indices: Vec<usize>,
}

impl SimplicialHomologyResult {
    /// Iterate over distinct candidates with their original local evidence.
    pub fn candidates(&self) -> impl ExactSizeIterator<Item = &LocalRunRecord> {
        self.candidate_indices
            .iter()
            .map(|&index| &self.local_runs[index])
    }
}

type Rank = (f64, f64);

struct Incumbent {
    rank: Rank,
    witness: ObservationWitness,
    constraints: Option<ConstraintResiduals>,
    evaluation: Option<ObjectiveEvaluation>,
}

/// Score an admitted batch of vertices or endpoints under the same outer policy.
fn observe(
    problem: &mut PointProblem<'_, '_>,
    options: &SimplicialHomologyOptions,
    ledger: &EvaluationLedger,
    points: ArrayView2<'_, f64>,
    best: &mut Option<Incumbent>,
) -> Result<Vec<Rank>> {
    let mut evaluator = ObjectiveEvaluator::new(
        problem.objective,
        problem.constraints.as_deref_mut(),
        options.evaluation.clone(),
    )?;
    let (values, residuals, records) = if options.retain_evaluations {
        let (values, records) = evaluator.evaluate(points)?;
        (values, None, Some(records))
    } else {
        let (values, residuals) = evaluator.values_and_constraints(points)?;
        (values, Some(residuals), None)
    };
    ledger.charge(&evaluator.counts());
    let mut ranks = Vec::with_capacity(points.nrows());
    for (row, &value) in values.iter().enumerate() {
        let evaluation = records.as_ref().map(|records| &records[row]);
        let constraints = problem.constraints.as_ref().map(|source| {
            let residual = match &residuals {
                Some(observed) => &observed[row],
                None => evaluation
                    .and_then(|record| record.constraints.as_ref())
                    .expect("constraint source has residuals"),
            };
            (residual, &source.tolerances)
        });
        let excess = constraints.map_or(0.0, |(r, t)| physical_violation(r, t));
        let rank = if !value.is_finite() {
            (f64::INFINITY, f64::INFINITY)
        } else if options.constraint_selection == ConstraintSelection::FeasibleFirst {
            (excess, value)
        } else {
            (0.0, value)
        };
        ranks.push(rank);
        if best.as_ref().is_none_or(|old| rank < old.rank) {
            let violation = constraints.map_or(0.0, |(r, _)| r.violation());
            *best = Some(Incumbent {
                rank,
                witness: ObservationWitness::new(
                    points.row(row).to_owned(),
                    Some(value),
                    excess == 0.0,
                    Some(violation),
                )?,
                constraints: constraints.map(|(r, _)| r.clone()),
                evaluation: evaluation.cloned(),
            });
        }
    }
    Ok(ranks)
}

/// Decode a prefix in lexicographic order and identify vertices added by bisection.
fn vertices(
    bounds: &PointBounds,
    free: &[usize],
    intervals: usize,
    prefix: usize,
) -> Option<(Array2<f64>, Vec<usize>)> {
    let mut points = Array2::zeros((prefix, bounds.dimension()));
    points.assign(bounds.lower());
    let mut new = Vec::new();
    for row in 0..prefix {
        let mut index = row;
        let mut fresh = false;
        let mut advances = row > 0;
        for &axis in free.iter().rev() {
            let coordinate = index % (intervals + 1);
            index /= intervals + 1;
            fresh |= !coordinate.is_multiple_of(2);
            let (lo, hi) = (bounds.lower()[axis], bounds.upper()[axis]);
            let value = if coordinate == intervals {
                hi
            } else {
                (lo + (hi - lo) * (coordinate as f64 / intervals as f64)).clamp(lo, hi)
            };
            // A rounded duplicate could remove a strict graph minimum.
            if advances && coordinate > 0 && value <= points[[row - 1, axis]] {
                return None;
            }
            // Only a rollover of every faster coordinate advances the next axis.
            advances &= coordinate == 0;
            points[[row, axis]] = value;
        }
        if fresh {
            new.push(row);
        }
    }
    Some((points, new))
}

/// Compare all nonempty subsets of axes, once in each direction.
fn minimizer_pool(ranks: &[Rank], side: usize) -> Vec<usize> {
    let mut strict = vec![true; ranks.len()];
    for forward in [true, false] {
        let mut best = ranks.to_vec();
        let mut stride = 1;
        while stride < ranks.len() {
            // The neighboring slice already includes minima over subsets of
            // earlier axes. Traverse toward it so that it still holds those minima.
            let block = side * stride;
            for base in (0..ranks.len()).step_by(block) {
                for offset in 0..block - stride {
                    let (here, neighbor) = if forward {
                        (base + offset, base + offset + stride)
                    } else {
                        (
                            base + block - 1 - offset,
                            base + block - 1 - offset - stride,
                        )
                    };
                    strict[here] &= ranks[here] < best[neighbor];
                    if best[neighbor] < best[here] {
                        best[here] = best[neighbor];
                    }
                }
            }
            stride = block;
        }
    }
    let mut pool: Vec<_> = (0..ranks.len()).filter(|&i| strict[i]).collect();
    pool.sort_by(|&a, &b| ranks[a].partial_cmp(&ranks[b]).expect("ordered merits"));
    pool
}

/// Refine a triangulation and solve locally from its graph minima.
///
/// The grid starts at the lower corner of a finite continuous box with finite
/// widths. Supplied designs do not affect sampling. Local starts may be infeasible.
/// The smaller problem or option row cap covers all grids, local runs and rescoring.
/// Progress receives each completed grid before the stability test.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds, problem data or a grid prefix too large
/// to address. Callback errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{PointBounds, workflow::PointProblem};
/// use designopt_point::simplicial_homology_global_optimization::{
///     SimplicialHomologyOptions, simplicial_homology_global_optimization,
/// };
/// use ndarray::{ArrayView1, array};
///
/// let mut wells = |x: ArrayView1<'_, f64>| Ok((x[0].powi(2) - 1.0).powi(2));
/// let bounds = PointBounds::new(array![-2.0], array![2.0])?;
/// let mut problem = PointProblem::new(&mut wells, bounds, array![0.0].view());
/// let options = SimplicialHomologyOptions {
///     initial_subdivisions: 4, max_iterations: 1, ..Default::default()
/// };
/// let result = simplicial_homology_global_optimization(&mut problem, &options, None)?;
/// assert_eq!(result.history[0].starts, array![[-1.0], [1.0]]);
/// assert_eq!(result.candidates().len(), 2);
/// assert!(!result.success);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn simplicial_homology_global_optimization(
    problem: &mut PointProblem<'_, '_>,
    options: &SimplicialHomologyOptions,
    mut progress: Option<&mut SimplicialHomologyProgressCallback<'_>>,
) -> Result<SimplicialHomologyResult> {
    let started = Instant::now();
    options.validate()?;
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "simplicial-homology requires continuous variables".into(),
        ));
    }
    let widths = problem.bounds.lengths();
    if widths.iter().any(|side| !side.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "simplicial-homology requires finite bounds and widths".into(),
        ));
    }
    if problem.initial_design.ncols() != widths.len()
        || problem.initial_design.iter().any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "initial_design must contain finite rows matching the box dimension".into(),
        ));
    }
    let free: Vec<_> = (0..widths.len())
        .filter(|&axis| widths[axis] > 0.0)
        .collect();
    let local_cap = local_row_cap(&options.local_solver)?;
    let cap = options
        .max_evaluations
        .min(problem.evaluation_budget.total.unwrap_or(usize::MAX));
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(cap) });
    let cost = 1 + usize::from(problem.constraints.is_some());
    let remaining = || ledger.remaining().expect("finite grid search cap");
    let mut nested = EvaluationCounts::default();
    let counts = |nested: EvaluationCounts| EvaluationCounts {
        gradient: nested.gradient,
        hessian: nested.hessian,
        hessian_vector_products: nested.hessian_vector_products,
        subproblems: nested.subproblems,
        ..ledger.counts()
    };
    let mut initial_point = if problem.initial_design.nrows() == 0 {
        problem.bounds.lower().clone()
    } else {
        problem.bounds.clip(problem.initial_design.row(0))?
    };
    let mut initial_objective_value = None;
    let mut best = None;
    let mut history = VecDeque::new();
    let mut runs = Vec::new();
    let mut endpoints = Vec::new();
    let mut grid: Vec<Rank> = Vec::new();
    let mut intervals = options.initial_subdivisions;
    let mut previous_size = None;
    let mut stable = 0;
    let mut n_iterations = 0;
    let mut status = OptimizationStatus::MaxIterations;

    'grids: for iteration in 1..=options.max_iterations {
        let allowance = remaining() / cost;
        if allowance == 0 {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        // Even when the full grid exceeds usize, at most grid.len() old
        // vertices can lie in the prefix needed to use the available rows.
        let size = (intervals + 1).saturating_pow(free.len() as u32);
        let prefix = size.min(grid.len().saturating_add(allowance));
        // Only the budgeted prefix needs storage, even if the full grid exceeds usize.
        crate::sequential_model::validate_batch("grid prefix", prefix, problem.bounds.dimension())?;
        if std::alloc::Layout::array::<Rank>(prefix).is_err() {
            return Err(DesignOptError::InvalidInput(
                "grid prefix has too many vertex ranks".into(),
            ));
        }
        let Some((points, new)) = vertices(&problem.bounds, &free, intervals, prefix) else {
            status = OptimizationStatus::NoRepresentableProgress;
            break;
        };
        if iteration == 1 {
            grid = observe(problem, options, &ledger, points.view(), &mut best)?;
            initial_point = points.row(0).to_owned();
            initial_objective_value = Some(grid[0].1);
        } else {
            let fresh = points.select(Axis(0), &new[..new.len().min(allowance)]);
            let observed = observe(problem, options, &ledger, fresh.view(), &mut best)?;
            if prefix == size {
                // All-even indices reproduce the old vertices in lexicographic order.
                let mut old = grid.into_iter();
                let mut additions = new.into_iter().zip(observed).peekable();
                grid = (0..size)
                    .map(|row| {
                        if let Some((_, rank)) = additions.next_if(|&(index, _)| index == row) {
                            rank
                        } else {
                            old.next().expect("all-even vertex belongs to the old grid")
                        }
                    })
                    .collect();
            }
        }
        if prefix < size {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }

        if !grid.iter().any(|rank| rank.1.is_finite()) {
            status = OptimizationStatus::NoFiniteCandidate;
            break;
        }
        if free.is_empty() {
            status = if remaining() == 0 {
                OptimizationStatus::MaxEvaluations
            } else {
                OptimizationStatus::EvaluationsCompleted
            };
            break;
        }

        let mut pool = minimizer_pool(&grid, intervals + 1);
        let pool_size = pool.len();
        stable = if previous_size == Some(pool_size) {
            stable + 1
        } else {
            0
        };
        previous_size = Some(pool_size);
        if pool.is_empty() {
            // A plateau gives one start but contributes no strict minimum.
            let first = (0..size)
                .min_by(|&a, &b| grid[a].partial_cmp(&grid[b]).expect("ordered merits"))
                .expect("nonempty grid");
            pool.push(first);
        }
        for &index in &pool {
            if remaining() < 2 * cost {
                status = OptimizationStatus::MaxEvaluations;
                break 'grids;
            }
            // Hold one observation to rescore the endpoint under the outer policy.
            let reserved = ledger.reserve(1, cost - 1).expect("one endpoint fits");
            let local_limit = remaining();
            let run = run_local(problem, points.row(index), &options.local_solver, &ledger)?;
            drop(reserved);
            nested.gradient += run.counts.gradient;
            nested.hessian += run.counts.hessian;
            nested.hessian_vector_products += run.counts.hessian_vector_products;
            nested.subproblems += 1 + run.counts.subproblems;
            let run_index = runs.len();
            runs.push(run);
            let local = &runs[run_index].result;
            if local.objective_value.is_some_and(f64::is_finite)
                && problem.bounds.contains(local.point.view())
            {
                let point = local.point.view().insert_axis(Axis(0));
                let rank = observe(problem, options, &ledger, point, &mut best)?[0];
                if rank.1.is_finite() {
                    endpoints.push((run_index, rank));
                }
            }
            if local.status == OptimizationStatus::MaxEvaluations
                && local_cap.is_none_or(|limit| limit >= local_limit)
            {
                status = OptimizationStatus::MaxEvaluations;
                break 'grids;
            }
        }
        n_iterations = iteration;
        if options.retain_history || progress.is_some() {
            let accepted = best.as_ref().expect("a completed grid has an observation");
            let record = SimplicialHomologyIteration {
                iteration,
                point: accepted.witness.point.clone(),
                objective_value: accepted.rank.1,
                evaluation: accepted.evaluation.clone(),
                subdivisions: intervals,
                vertex_count: size,
                pool_size,
                stable_iterations: stable,
                starts: points.select(Axis(0), &pool),
                counts: counts(nested),
                elapsed_seconds: started.elapsed().as_secs_f64(),
            };
            let stop = progress.as_mut().is_some_and(|callback| callback(&record));
            if options.retain_history {
                retain_record(
                    &mut history,
                    record,
                    options.history_stride,
                    options.history_limit,
                    |r| r.iteration,
                );
            }
            if stop {
                status = OptimizationStatus::Stopped;
                break;
            }
        }
        if remaining() == 0 {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        if options
            .stable_iterations
            .is_some_and(|limit| stable >= limit)
        {
            status = OptimizationStatus::PoolSizeStable;
            break;
        }
        if iteration < options.max_iterations {
            let Some(refined) = intervals.checked_mul(2) else {
                status = OptimizationStatus::NoRepresentableProgress;
                break;
            };
            intervals = refined;
        }
    }

    endpoints.sort_by(|a, b| a.1.partial_cmp(&b.1).expect("finite endpoint ranks"));
    let candidate_indices = distinct(
        &runs,
        endpoints.into_iter().map(|(index, _)| index),
        options.candidate_tolerance,
    );
    // Rounding can prevent even the first grid. There is then no verdict to qualify.
    let qualified = best.as_ref().map(|b| {
        qualify_result(
            status,
            false,
            QualificationEvidence::Known(b.witness.feasible),
            ledger.exhausted(),
        )
    });
    let message = match status {
        OptimizationStatus::MaxIterations => "Reached the grid limit.",
        OptimizationStatus::MaxEvaluations => "The row budget stopped the search.",
        OptimizationStatus::EvaluationsCompleted => "Evaluated the only design.",
        OptimizationStatus::Stopped => "The callback stopped the search.",
        OptimizationStatus::NoFiniteCandidate => "No vertex had a finite outer merit.",
        OptimizationStatus::NoRepresentableProgress => "The next grid cannot be represented.",
        OptimizationStatus::PoolSizeStable => "The minimizer pool size stayed constant.",
        _ => unreachable!("grid search cannot certify optimality"),
    };
    let final_status = qualified.map_or(status, |q| q.status);
    Ok(SimplicialHomologyResult {
        point: best
            .as_ref()
            .map_or_else(|| initial_point.clone(), |b| b.witness.point.clone()),
        objective_value: best.as_ref().and_then(|b| b.witness.objective_value),
        constraint_violation: best.as_ref().and_then(|b| b.witness.constraint_violation),
        final_constraints: best.and_then(|b| b.constraints),
        initial_point,
        initial_objective_value,
        status: final_status,
        budget_exhausted: matches!(
            final_status,
            OptimizationStatus::MaxIterations | OptimizationStatus::MaxEvaluations
        ),
        solver_status: status,
        success: false,
        feasible: qualified.and_then(|q| q.feasible),
        message: message.into(),
        n_iterations,
        counts: counts(nested),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history: history.into(),
        local_runs: runs,
        candidate_indices,
    })
}
