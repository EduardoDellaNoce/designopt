//! Branch-and-bound for mixed-integer linear programs.
//!
//! The root reduces each integer interval to its first and last integers.
//! Dropping integrality then gives a linear program (LP) containing every
//! feasible integer assignment. A fractional coordinate splits the interval
//! at its floor and ceiling. The two children cover every integer in the interval.
//! The parent basis often stays dual feasible, so the dual simplex can restore
//! primal feasibility. Pseudo-costs estimate how much a split raises the bound
//! per unit of movement from previous children. They only guide the search.
//!
//! A Gomory mixed-integer cut excludes a fractional point while preserving
//! all feasible integer assignments in the node. We reconstruct the basis row
//! exactly in the original coordinates and relax the cut for coefficient
//! rounding over the node box. Descendants inherit each accepted cut because
//! their boxes can only shrink. See Cook, Dash, Fukasawa and Goycoolea (2009).
//!
//! A weighted sum of row residuals with nonnegative inequality weights
//! never exceeds zero on feasible designs. Adding this sum to the objective
//! gives a lower bound after minimization over the box. A positive slope
//! selects the lower endpoint and a negative slope selects the upper endpoint.
//! A strictly positive minimum without the objective proves infeasibility
//! (a Farkas certificate). We check both claims in exact arithmetic on the
//! original binary coefficients.
//!
//! Rounding a design can violate a constraint. We fix its proposed integers,
//! solve again and check the original program. Nearly tied active rows can
//! disagree on the last bit of the cost. With one unfixed cost coordinate,
//! we can intersect the rows along it exactly. The smallest bound over
//! pending and completed leaves bounds the global minimum. Numerical errors
//! can leave a node unresolved. Infinite integer intervals can require
//! an infinite search. See Land and Doig (1960), Dakin (1965) and
//! Achterberg, Koch and Martin (2005).
//!
//! # Example
//!
//! ```
//! use designopt_point::branch_and_bound::branch_and_bound;
//! use designopt_point::programming::{LinearProgram, ProgramBounds};
//! use ndarray::array;
//!
//! let bounds = ProgramBounds::new(array![0., 0.], array![1., 1.])?;
//! let mut model = LinearProgram::new(array![-3., -2.], bounds)?;
//! model.constraints.inequality_matrix = array![[2., 2.]];
//! model.constraints.inequality_rhs = array![3.];
//! model.integer_variables = vec![0, 1];
//! let result = branch_and_bound(&model, &Default::default())?;
//! assert_eq!(result.point, array![1., 0.]);
//! assert_eq!(result.absolute_gap, Some(0.));
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod evidence;
mod gomory;
pub(crate) mod rational_basis;

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::time::Instant;

use designopt_core::choice_names::choice_name_matches;
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Axis, concatenate};
use serde::Serialize;

use crate::exact_bounds::checked_gaps;
use crate::programming::{
    LinearProgram, ProgramBounds, ProgramResult, SimplexBasis, SimplexOptions, solve_linear_program,
};
use crate::results::retain_record;
use crate::{EvaluationCounts, OptimizationStatus};

/// Order for visiting pending nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NodeSelection {
    /// Visit the smallest inherited bound first.
    #[default]
    BestBound,
    /// Visit the deepest node first.
    DepthFirst,
}

impl NodeSelection {
    /// Choices in declaration order.
    pub const ALL: [Self; 2] = [Self::BestBound, Self::DepthFirst];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BestBound => "best-bound",
            Self::DepthFirst => "depth-first",
        }
    }

    /// Parse the shared name, returning None for an unknown choice.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::choice_deserialize!(NodeSelection);

/// Rule for choosing the integer variable to split.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Branching {
    /// Select the variable farthest from an integer.
    #[default]
    MostFractional,
    /// Maximize the estimated improvement of the weaker child.
    PseudoCosts,
}

impl Branching {
    /// Choices in declaration order.
    pub const ALL: [Self; 2] = [Self::MostFractional, Self::PseudoCosts];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MostFractional => "most-fractional",
            Self::PseudoCosts => "pseudo-costs",
        }
    }

    /// Parse the shared name, returning None for an unknown choice.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::choice_deserialize!(Branching);

/// Inequalities to add before branching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Cuts {
    /// Solve the continuous relaxation without extra rows.
    #[default]
    None,
    /// Separate fractional solutions with Gomory mixed-integer cuts.
    Gomory,
}

impl Cuts {
    /// Choices in declaration order.
    pub const ALL: [Self; 2] = [Self::None, Self::Gomory];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Gomory => "gomory",
        }
    }

    /// Parse the shared name, returning None for an unknown choice.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::choice_deserialize!(Cuts);

/// Controls for [`branch_and_bound`].
#[derive(Clone, Debug)]
pub struct BranchAndBoundOptions {
    /// Node order. Defaults to [`NodeSelection::BestBound`].
    pub node_selection: NodeSelection,
    /// Split rule. Defaults to [`Branching::MostFractional`].
    pub branching: Branching,
    /// Optional cuts. Defaults to [`Cuts::None`].
    /// Tradeoff: cuts can save nodes but require additional LP solves per node.
    pub cuts: Cuts,
    /// Maximum cut trials per node. Defaults to 5. Zero disables cuts.
    /// A failed trial ends the rounds and leaves the previous relaxation in use.
    pub cut_rounds: usize,
    /// Finite nonnegative absolute gap limit. Defaults to 1e-9.
    /// Either gap limit can close the search.
    /// Tradeoff: larger limits can save nodes but allow a larger objective error.
    pub absolute_gap: f64,
    /// Finite nonnegative relative gap limit. Defaults to 1e-9.
    /// The same tradeoff applies as for [`Self::absolute_gap`].
    pub relative_gap: f64,
    /// Maximum number of visited nodes, including the root. Defaults to 10,000. Zero is valid.
    pub max_nodes: usize,
    /// Maximum simplex pivots per LP. Defaults to 1,000. Zero is valid.
    pub max_pivots: usize,
    /// Try a fixed assignment when each integer lies within this distance of its nearest
    /// integer. Must lie in `[0, 0.5)`. Defaults to 1e-9.
    pub integrality_tolerance: f64,
    /// Keep the first, latest and every such node. Positive, defaults to 1.
    pub history_stride: usize,
    /// Maximum retained nodes. None keeps all selected nodes, the default. Some(0) keeps none.
    pub history_limit: Option<usize>,
}

impl Default for BranchAndBoundOptions {
    fn default() -> Self {
        Self {
            node_selection: NodeSelection::BestBound,
            branching: Branching::MostFractional,
            cuts: Cuts::None,
            cut_rounds: 5,
            absolute_gap: 1e-9,
            relative_gap: 1e-9,
            max_nodes: 10_000,
            max_pivots: 1000,
            integrality_tolerance: 1e-9,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl BranchAndBoundOptions {
    /// Check the search controls.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for an invalid tolerance or a zero stride.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("absolute_gap", self.absolute_gap),
            ("relative_gap", self.relative_gap),
        ] {
            if !value.is_finite() || value < 0. {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and nonnegative"
                )));
            }
        }
        if !(0.0..0.5).contains(&self.integrality_tolerance) {
            return Err(DesignOptError::InvalidInput(
                "integrality_tolerance must lie in [0, 0.5)".into(),
            ));
        }
        if self.history_stride == 0 {
            return Err(DesignOptError::InvalidInput(
                "history_stride must be positive".into(),
            ));
        }
        Ok(())
    }

    fn within_gap(&self, upper: f64, lower: Option<f64>) -> bool {
        let (absolute, relative) = checked_gaps(upper, lower);
        absolute.is_some_and(|gap| gap <= self.absolute_gap)
            || relative.is_some_and(|gap| gap <= self.relative_gap)
    }
}

/// One processed node and the current incumbent, the best checked design so far.
#[derive(Clone, Debug, Serialize)]
pub struct BranchAndBoundIteration {
    /// One-based visit number.
    pub iteration: usize,
    /// Incumbent or the initial design before feasibility.
    pub point: Array1<f64>,
    /// Objective of the incumbent, when available.
    pub objective_value: Option<f64>,
    /// Number of splits from the root.
    pub depth: usize,
    /// Checked lower bound on this node, when available.
    pub node_bound: Option<f64>,
    /// Checked global lower bound, when available.
    pub lower_bound: Option<f64>,
    /// Best checked objective so far, when available.
    pub incumbent: Option<f64>,
    /// Pending and unresolved nodes.
    pub open_nodes: usize,
    /// Zero-based index of the split variable, if any.
    pub branch_variable: Option<usize>,
    /// Accepted cuts at the root on this visit. They apply globally.
    pub global_cuts: usize,
    /// Accepted cuts below the root on this visit. They only apply to this subtree.
    pub local_cuts: usize,
    /// Final LP status. None when an inherited bound suffices or LP setup fails.
    pub relaxation_status: Option<OptimizationStatus>,
    /// Cumulative work through this node.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the start of the search.
    pub elapsed_seconds: f64,
}

/// Observe each completed node. True stops the search before testing the gap.
pub type BranchAndBoundProgressCallback<'a> = dyn FnMut(&BranchAndBoundIteration) -> bool + 'a;

/// Best checked integer design and the evidence for the global gap.
///
/// `Optimal` requires a closed gap and no unresolved node. `Infeasible` requires a
/// checked Farkas certificate at every leaf. `MaxIterations` indicates the node
/// limit. `NumericalError` leaves a node without sufficient evidence.
/// `Unbounded` requires an improving ray and a verified integer origin.
/// `DualInfeasible` proves dual infeasibility of the relaxation alone.
#[derive(Clone, Debug, Serialize)]
pub struct BranchAndBoundResult {
    /// Incumbent rounded to f64. Without one the result keeps the initial design.
    pub point: Array1<f64>,
    /// Objective rounded upward from the exact witness. None before feasibility.
    pub objective_value: Option<f64>,
    /// Zero vector clipped to the tightened bounds.
    pub initial_point: Array1<f64>,
    /// Objective at the initial point, when finite.
    pub initial_objective_value: Option<f64>,
    /// Termination reason.
    pub status: OptimizationStatus,
    /// True only for a verified optimality gap.
    pub success: bool,
    /// True for a checked design, false for a proved empty tree, otherwise None.
    pub feasible: Option<bool>,
    /// Explanation of the numerical evidence or stop.
    pub message: String,
    /// Number of visited nodes, independent of history retention.
    pub n_iterations: usize,
    /// Subproblems count every LP solve, including rejected cut trials and fixed assignments.
    pub counts: EvaluationCounts,
    /// Wall-clock time of the search, including progress callbacks.
    pub elapsed_seconds: f64,
    /// Retained node records in visit order.
    pub history: Vec<BranchAndBoundIteration>,
    /// Global lower bound rounded downward, when finite.
    pub lower_bound: Option<f64>,
    /// Objective minus global bound rounded upward, when available.
    pub absolute_gap: Option<f64>,
    /// Absolute gap divided by the larger of one and the absolute objective, rounded upward.
    pub relative_gap: Option<f64>,
    /// Number of leaves with a verified Farkas certificate.
    pub infeasible_leaves: usize,
    /// Nodes lacking sufficient evidence to split or close.
    pub unresolved_nodes: usize,
    /// Pending and unresolved nodes.
    pub open_nodes: usize,
    /// Total accepted cuts at the root.
    pub global_cuts: usize,
    /// Total accepted cuts below the root.
    pub local_cuts: usize,
    /// Verified improving direction. Its rational entries admit a common integer
    /// multiple that preserves integrality.
    pub improving_ray: Option<Array1<f64>>,
}

/// A heap entry with a unique serial number to visit equal priorities in insertion order.
struct Node {
    priority: f64,
    serial: usize,
    program: LinearProgram,
    depth: usize,
    lower: f64,
    basis: Option<SimplexBasis>,
    split: Option<(usize, f64)>,
}

impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap pops the largest key. A smaller priority must come first.
        other
            .priority
            .partial_cmp(&self.priority)
            .expect("a bound or depth is never NaN")
            .then_with(|| other.serial.cmp(&self.serial))
    }
}
impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.serial == other.serial
    }
}
impl Eq for Node {}

#[derive(Clone, Copy)]
struct PseudoCost {
    mean: f64,
    observations: usize,
}

impl PseudoCost {
    fn update(&mut self, estimate: f64) {
        if estimate.is_finite() {
            self.observations += 1;
            self.mean += (estimate - self.mean) / self.observations as f64;
        }
    }
}

/// A zero estimate for every possible split falls back to the most fractional coordinate.
fn branch_variable(
    point: &Array1<f64>,
    integers: &[usize],
    costs: Option<&[[PseudoCost; 2]]>,
) -> Option<usize> {
    let (mut fractional, mut predicted) = (None, None);
    let (mut distance, mut gain) = (0., 0.);
    for &j in integers {
        let down = point[j] - point[j].floor();
        let up = point[j].ceil() - point[j];
        if down.min(up) > distance {
            distance = down.min(up);
            fractional = Some(j);
        }
        if let Some(costs) = costs {
            let estimate = (down * costs[j][0].mean).min(up * costs[j][1].mean);
            if estimate > gain {
                gain = estimate;
                predicted = Some(j);
            }
        }
    }
    predicted.or(fractional)
}

fn clip(point: &Array1<f64>, bounds: &ProgramBounds) -> Array1<f64> {
    Array1::from_shape_fn(point.len(), |j| {
        point[j].clamp(bounds.lower[j], bounds.upper[j])
    })
}

/// A setup failure leaves the node without a certificate.
fn solve(
    program: &LinearProgram,
    basis: Option<SimplexBasis>,
    max_pivots: usize,
    counts: &mut EvaluationCounts,
) -> Option<ProgramResult> {
    counts.subproblems += 1;
    let options = SimplexOptions {
        warm_start: basis,
        max_iterations: max_pivots,
        retain_history: false,
        retain_tableau: false,
        ..Default::default()
    };
    solve_linear_program(program, &options).ok()
}

/// Minimize a linear objective with integer and continuous variables.
///
/// Returns the best checked design and the global gap. Use
/// [`branch_and_bound_with_progress`] to inspect or stop the search after a node.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for an invalid model or options,
/// or if the program has no integer variables.
pub fn branch_and_bound(
    program: &LinearProgram,
    options: &BranchAndBoundOptions,
) -> Result<BranchAndBoundResult> {
    branch_and_bound_with_progress(program, options, None)
}

/// Run [`branch_and_bound`] with an optional callback after each node.
///
/// The callback sees every completed node, even when history retention is disabled.
/// A true return requests [`OptimizationStatus::Stopped`] before the gap test.
///
/// # Errors
///
/// The input checks are the same as for [`branch_and_bound`].
pub fn branch_and_bound_with_progress(
    program: &LinearProgram,
    options: &BranchAndBoundOptions,
    mut progress: Option<&mut BranchAndBoundProgressCallback<'_>>,
) -> Result<BranchAndBoundResult> {
    let started = Instant::now();
    program.validate()?;
    options.validate()?;
    if !program.has_integer_variables() {
        return Err(DesignOptError::InvalidInput(
            "branch_and_bound requires integer_variables".into(),
        ));
    }

    let integers = &program.integer_variables;
    let mut root = program.clone();
    root.integer_variables.clear();
    for &j in integers {
        root.bounds.lower[j] = root.bounds.lower[j].ceil();
        root.bounds.upper[j] = root.bounds.upper[j].floor();
    }
    let initial_point = clip(&Array1::zeros(root.linear.len()), &root.bounds);
    let initial_value = root.linear.dot(&initial_point) + root.constant;
    let mut best = initial_point.clone();
    let mut upper = f64::INFINITY;
    let mut lower = None;
    let mut ray = None;
    let mut pending = BinaryHeap::from([Node {
        priority: f64::NEG_INFINITY,
        serial: 0,
        program: root.clone(),
        depth: 0,
        lower: f64::NEG_INFINITY,
        basis: None,
        split: None,
    }]);
    let mut serial = 0;
    let mut completed = 0;
    let mut counts = EvaluationCounts::default();
    let mut unresolved = 0;
    let mut infeasible = 0;
    let mut global_cuts = 0;
    let mut local_cuts = 0;
    let cut_limit = match options.cuts {
        Cuts::Gomory => options.cut_rounds,
        Cuts::None => 0,
    };
    let tolerance = SimplexOptions::default().feasibility_tolerance;
    let mut finished_lower = f64::INFINITY;
    let mut history = VecDeque::new();
    let mut costs = (options.branching == Branching::PseudoCosts).then(|| {
        vec![
            [PseudoCost {
                mean: 1.,
                observations: 0
            }; 2];
            root.linear.len()
        ]
    });
    let mut status = OptimizationStatus::MaxIterations;
    let mut message = "The search reached the node limit.";

    while completed < options.max_nodes
        && let Some(node) = pending.pop()
    {
        let mut relaxation = node.program;
        let mut bound = node.lower;
        let mut closed = bound >= upper;
        let mut variable = None;
        let mut added = 0;
        let mut solved = if closed {
            None
        } else {
            solve(&relaxation, node.basis, options.max_pivots, &mut counts)
        };
        let mut excluded = solved.as_ref().is_some_and(|lp| {
            lp.status == OptimizationStatus::Infeasible && evidence::excludes(&relaxation, lp)
        });

        while let Some(lp) = &solved
            && lp.status == OptimizationStatus::Optimal
        {
            if let Some(verified) = evidence::lower_bound(&relaxation, lp) {
                bound = bound.max(verified);
            }
            if bound >= upper || added >= cut_limit {
                break;
            }
            let Some(basis) = &lp.basis else {
                break;
            };
            let Some((row, limit)) = gomory::gomory_cut(&relaxation, basis, &lp.point, integers)
            else {
                break;
            };
            let mut trial = relaxation.clone();
            let constraints = &mut trial.constraints;
            constraints
                .inequality_matrix
                .push_row(row.view())
                .expect("one cut coefficient per variable");
            constraints.inequality_rhs = concatenate![
                Axis(0),
                constraints.inequality_rhs,
                Array1::from_vec(vec![limit])
            ];
            let Some(strengthened) =
                solve(&trial, Some(basis.clone()), options.max_pivots, &mut counts)
            else {
                break;
            };
            // A failed optional trial supplies no evidence. The previous relaxation
            // still covers every assignment and can guide an ordinary split.
            if strengthened.status == OptimizationStatus::Infeasible {
                excluded = evidence::excludes(&trial, &strengthened);
            }
            if !excluded && strengthened.status != OptimizationStatus::Optimal {
                break;
            }
            relaxation = trial;
            solved = Some(strengthened);
            added += 1;
        }
        let root_cuts = if node.depth == 0 { added } else { 0 };
        global_cuts += root_cuts;
        local_cuts += added - root_cuts;

        if let Some(lp) = &solved
            && lp.status == OptimizationStatus::Unbounded
        {
            if let Some(direction) = &lp.unbounded_ray
                && evidence::improves(&relaxation, direction)
            {
                ray = Some(direction.clone());
                if let Some((point, value)) =
                    evidence::ray_origin(program, &relaxation, lp, tolerance)
                    && value < upper
                {
                    best = point;
                    upper = value;
                }
                closed = upper.is_finite();
            }
        } else if let Some(lp) = &solved
            && lp.status == OptimizationStatus::Optimal
        {
            if let Some(costs) = &mut costs
                && let Some((j, movement)) = node.split
                && node.lower.is_finite()
            {
                let side = usize::from(movement > 0.);
                costs[j][side].update((bound - node.lower) / movement.abs());
            }

            let point = clip(&lp.point, &relaxation.bounds);
            let near = integers.iter().all(|&j| {
                (point[j] - point[j].round_ties_even()).abs() <= options.integrality_tolerance
            });
            if bound < upper && near {
                // Fix integers in the original rows. Redundant cuts can give a
                // nearly tight basis that misses the true endpoint of the assignment.
                let mut fixed = root.clone();
                fixed.bounds = relaxation.bounds.clone();
                for &j in integers {
                    fixed.bounds.lower[j] = point[j].round_ties_even();
                    fixed.bounds.upper[j] = fixed.bounds.lower[j];
                }
                let basis = if relaxation.constraints.inequality_rhs.len()
                    == root.constraints.inequality_rhs.len()
                {
                    lp.basis.clone()
                } else {
                    None
                };
                if let Some(checked) = solve(&fixed, basis, options.max_pivots, &mut counts)
                    && let Some((candidate, value)) =
                        evidence::assignment(program, &fixed, &checked, tolerance)
                    && value < upper
                {
                    best = candidate;
                    upper = value;
                }
            }

            closed = bound >= upper || options.within_gap(upper, Some(bound));
            if !closed {
                variable = branch_variable(&point, integers, costs.as_deref());
                if let Some(j) = variable {
                    // Both children inherit the checked lower bound until a stronger one is available.
                    let depth = node.depth + 1;
                    let priority = match options.node_selection {
                        NodeSelection::BestBound => bound,
                        NodeSelection::DepthFirst => -(depth as f64),
                    };
                    for endpoint in [point[j].floor(), point[j].ceil()] {
                        let mut child = relaxation.clone();
                        if endpoint < point[j] {
                            child.bounds.upper[j] = endpoint;
                        } else {
                            child.bounds.lower[j] = endpoint;
                        }
                        serial += 1;
                        pending.push(Node {
                            priority,
                            serial,
                            program: child,
                            depth,
                            lower: bound,
                            basis: lp.basis.clone(),
                            split: Some((j, endpoint - point[j])),
                        });
                    }
                }
            }
        }

        // Every nonempty leaf contributes its lower bound. Missing evidence
        // acts as negative infinity, even when no pending node remains.
        if excluded {
            infeasible += 1;
        } else if variable.is_none() {
            finished_lower = finished_lower.min(bound);
            if !closed {
                unresolved += 1;
            }
        }
        let pending_lower = match options.node_selection {
            NodeSelection::BestBound => pending.peek().map_or(f64::INFINITY, |n| n.lower),
            NodeSelection::DepthFirst => pending
                .iter()
                .map(|n| n.lower)
                .fold(f64::INFINITY, f64::min),
        };
        let minimum = finished_lower.min(pending_lower);
        lower = (minimum.is_finite() && minimum <= upper).then_some(minimum);
        completed += 1;
        let incumbent = upper.is_finite().then_some(upper);
        let record = BranchAndBoundIteration {
            iteration: completed,
            point: best.clone(),
            objective_value: incumbent,
            depth: node.depth,
            node_bound: bound.is_finite().then_some(bound),
            lower_bound: lower,
            incumbent,
            open_nodes: pending.len() + unresolved,
            branch_variable: variable,
            global_cuts: root_cuts,
            local_cuts: added - root_cuts,
            relaxation_status: solved.as_ref().map(|lp| lp.status),
            counts,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        };
        if options.history_limit != Some(0) {
            retain_record(
                &mut history,
                record.clone(),
                options.history_stride,
                options.history_limit,
                |entry| entry.iteration,
            );
        }
        if progress.as_mut().is_some_and(|callback| callback(&record)) {
            status = OptimizationStatus::Stopped;
            message = "Stopped by callback.";
            break;
        }
        if ray.is_some() {
            if upper.is_finite() {
                status = OptimizationStatus::Unbounded;
                message = "A checked ray improves a feasible integer design without limit.";
            } else {
                status = OptimizationStatus::DualInfeasible;
                message = "A checked relaxation ray gives no proof of integer feasibility.";
            }
            break;
        }
        if unresolved == 0 && options.within_gap(upper, lower) {
            status = OptimizationStatus::Optimal;
            message = "The checked global gap meets the tolerance.";
            break;
        }
        if pending.is_empty() {
            if unresolved == 0 && finished_lower == f64::INFINITY {
                status = OptimizationStatus::Infeasible;
                message = "A Farkas certificate excludes every leaf.";
            } else {
                status = OptimizationStatus::NumericalError;
                message = "The search could not verify a closed tree or gap.";
            }
            break;
        }
    }

    let (absolute_gap, relative_gap) = checked_gaps(upper, lower);
    let feasible = if status == OptimizationStatus::Infeasible {
        Some(false)
    } else {
        upper.is_finite().then_some(true)
    };
    Ok(BranchAndBoundResult {
        point: best,
        objective_value: upper.is_finite().then_some(upper),
        initial_point,
        initial_objective_value: initial_value.is_finite().then_some(initial_value),
        status,
        success: status == OptimizationStatus::Optimal,
        feasible,
        message: message.into(),
        n_iterations: completed,
        counts,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history: history.into(),
        lower_bound: lower,
        absolute_gap,
        relative_gap,
        infeasible_leaves: infeasible,
        unresolved_nodes: unresolved,
        open_nodes: pending.len() + unresolved,
        global_cuts,
        local_cuts,
        improving_ray: ray,
    })
}
