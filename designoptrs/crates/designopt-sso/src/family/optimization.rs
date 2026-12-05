//! Optimize the shared component designs of a product family over its assignments.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::common::{
    VariantScoring, check_variant_weights, classify_common_rows, linear_rows_are_valid,
    member_weights, validate_variant_scoring,
};
use super::grouping::{SearchMemo, SubsetSearch};
use super::verification::{VerificationModel, solve_subproblem, validate_residuals};
use super::*;
use designopt_core::DeficitScoringPolicy;
use designopt_core::parallel::{WorkerCount, item_stream};
use std::cell::RefCell;
use std::collections::VecDeque;

mod parallel;
pub use parallel::*;

/// Geometry of the acceptable designs of one component type, one entry per product variant.
pub enum FamilyGeometry<'a> {
    /// Product boxes, projected onto the component coordinates. Group bounds are exact intersections.
    Boxes {
        /// One box per product variant, all of one dimension.
        boxes: &'a [DesignBox],
        /// Ordered, unique, nonempty component coordinates of the boxes.
        coordinates: &'a [usize],
    },
    /// Candidate regions. Group designs need a common-design search and the membership check.
    Components {
        /// One region per product variant, all of one dimension.
        regions: &'a [&'a dyn CandidateRegion],
    },
}

impl FamilyGeometry<'_> {
    /// Return the product count and component width after validating public geometry.
    fn dimensions(&self) -> Result<(usize, usize)> {
        match self {
            Self::Boxes { boxes, coordinates } => {
                let dimension = validate_boxes(boxes)?;
                validate_components(&[coordinates.to_vec()], dimension)?;
                Ok((boxes.len(), coordinates.len()))
            }
            Self::Components { regions } => Ok((regions.len(), validate_regions(regions)?)),
        }
    }
}

/// Controls of the built-in genetic search over canonical assignments.
///
/// The genetic search is a heuristic. More individuals or generations cost more assignment solves and can
/// find a better assignment. No setting certifies a global optimum.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssignmentGeneticOptions {
    /// Positive number of assignments in each generation. Default: `10`.
    pub population_size: usize,
    /// Maximum number of generations. Default: `100`.
    pub generations: usize,
    /// Fraction in `[0, 1]` of parent pairs that uniform crossover combines. The other pairs pass unchanged
    /// to mutation. Default: `0.8`.
    pub crossover_fraction: f64,
    /// Probability in `[0, 1]` of changing each assignment entry. `None` uses `1 / variants`, which keeps
    /// one expected change per assignment at every family size. Default: `None`.
    pub mutation_probability: Option<f64>,
    /// Positive number of assignments in each selection tournament. Default: `2`.
    pub tournament_size: usize,
    /// Number of best assignments copied directly to the next generation, below `population_size`.
    /// Default: `1`.
    pub elite_count: usize,
    /// Positive number of consecutive generations without progress that stops the search. A generation
    /// makes progress when its best cost improves on the best known cost by more than
    /// `function_tolerance`. `None` never stops early. Default: `None`.
    pub stall_generations: Option<usize>,
    /// Finite nonnegative cost improvement that counts as progress for `stall_generations`. Default: `0`.
    pub function_tolerance: f64,
}

impl Default for AssignmentGeneticOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            population_size: 10,
            generations: 100,
            crossover_fraction: 0.8,
            mutation_probability: None,
            tournament_size: 2,
            elite_count: 1,
            stall_generations: None,
            function_tolerance: 0.0,
        }
    }
}

impl AssignmentGeneticOptions {
    /// Check the domains of the controls.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when a control is outside the domain stated on its field.
    pub fn validate(&self) -> Result<()> {
        let unit = |value: f64| (0.0..=1.0).contains(&value);
        if self.population_size == 0
            || self.tournament_size == 0
            || !unit(self.crossover_fraction)
            || !self.mutation_probability.is_none_or(unit)
            || self.elite_count >= self.population_size
            || self.stall_generations == Some(0)
            || !self.function_tolerance.is_finite()
            || self.function_tolerance < 0.0
        {
            return Err(DesignOptError::InvalidInput("genetic assignment search needs positive population and tournament sizes, crossover and mutation probabilities in [0,1], fewer elites than individuals, a positive stall count, and a nonnegative finite function tolerance".into()));
        }
        Ok(())
    }
}

/// Outer search over the assignments of a family optimization.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum FamilyAssignmentSearch {
    /// Request every canonical assignment, or the explicit list, in order. This is the default.
    #[default]
    Exhaustive,
    /// Search canonical assignments with the built-in genetic heuristic.
    Genetic(AssignmentGeneticOptions),
    /// Search the assignment labels with the caller's [`FamilyExecution::metaheuristic`] (name `custom`).
    ///
    /// The metaheuristic proposes label vectors. The family call decodes each proposal to a canonical
    /// assignment and requests it through the same path as the genetic search: the evaluation budget,
    /// cancellation, the call-local memo, and `retain_candidates` apply. The nested common-design and cost
    /// solves stay. See [`AssignmentMetaheuristic`] for the objective, the bounds, and the label rules.
    Custom,
}

/// Selected labels and optional output of a caller outer assignment search.
#[derive(Debug, Clone, Default, Serialize)]
pub struct AssignmentMetaheuristicResult {
    /// Selected labels: `n - 1` reduced labels inside the bounds, or `n` full labels (`n` products).
    /// The family call decodes them with the rules of the objective.
    pub assignment_values: Vec<usize>,
    /// Optional caller text about the search, for example its iteration count. It controls nothing.
    pub output: Option<String>,
}

/// Caller outer search over the integer assignment labels of a family optimization.
///
/// With [`FamilyAssignmentSearch::Custom`], the family call runs `search` once. For `n` products,
/// `lower_bounds` holds `n - 1` zeros and `upper_bounds` holds `[1, 2, ..., n - 1]`. Entry `p - 1` bounds
/// the label of product `p` (zero-based); product 0 has the fixed label 0. The objective accepts reduced
/// labels (`n - 1` entries inside the bounds; the call adds the leading zero) or full labels (`n`
/// nonnegative entries). It relabels them by first appearance, so equivalent labelings name one
/// assignment and share one memo answer: reduced `[0, 2]` and full `[5, 5, 9]` both give `[0, 0, 1]`.
/// The objective returns the verified finite cost of the assignment, or `+inf` when the assignment has
/// no verified design (certified infeasible or a search miss). After a budget or cancellation stop, it
/// returns `+inf` at once and does no work. Invalid labels and model failures return an error. The
/// first such error is the result of the family call, also when `search` ignores it, and every later
/// objective call returns that error again without work.
///
/// After `search` returns, the call decodes `assignment_values` with the same rules and requests the
/// selected assignment once more (a memo answer when the search solved it conclusively). It reports the
/// assignment in [`FamilyOptimizationResult::selected_assignment`] and the output text in
/// [`FamilyOptimizationResult::metaheuristic_output`]. [`FamilyOptimizationResult::best`] keeps its
/// meaning: the cheapest verified candidate of every request, which can differ from the selection.
///
/// The implementer owns its settings and its randomness (struct fields or closure captures). It receives
/// no generator, because the assignment solves use the caller generator of the family call. A closure
/// with the signature of `search` implements the trait.
///
/// # Notes
///
/// A canonical assignment (restricted-growth string) gives product `p` a label of at most `p`,
/// because each new group takes the next label. The integer box of the bounds therefore holds every
/// canonical assignment. It also holds other labelings of the same partitions; first-appearance
/// relabeling maps each of them to its canonical assignment, so the box loses no partition and the memo
/// solves each partition once.
pub trait AssignmentMetaheuristic {
    /// Search the bounded labels with `objective` and return the selected labels.
    fn search(
        &mut self,
        objective: &mut dyn FnMut(&[usize]) -> Result<f64>,
        lower_bounds: &[usize],
        upper_bounds: &[usize],
    ) -> Result<AssignmentMetaheuristicResult>;
}

impl<F> AssignmentMetaheuristic for F
where
    F: FnMut(
        &mut dyn FnMut(&[usize]) -> Result<f64>,
        &[usize],
        &[usize],
    ) -> Result<AssignmentMetaheuristicResult>,
{
    /// Call the closure with the objective and the bounds.
    fn search(
        &mut self,
        objective: &mut dyn FnMut(&[usize]) -> Result<f64>,
        lower_bounds: &[usize],
        upper_bounds: &[usize],
    ) -> Result<AssignmentMetaheuristicResult> {
        self(objective, lower_bounds, upper_bounds)
    }
}

/// Return the canonical assignment of reduced or full outer-search labels for `variants` products.
///
/// Reduced labels have `variants - 1` entries, each at most its entry of `upper_bounds` (the lower bounds
/// are zero); a leading zero is added. Full labels have `variants` entries of any value. Both are relabeled
/// by first appearance. Reduced labels outside their bounds and another label count are input errors.
fn assignment_from_labels(
    labels: &[usize],
    variants: usize,
    upper_bounds: &[usize],
) -> Result<AssignmentScheme> {
    if labels.len() + 1 == variants {
        if labels
            .iter()
            .zip(upper_bounds)
            .any(|(label, upper)| label > upper)
        {
            return Err(DesignOptError::InvalidInput(
                "metaheuristic assignment is outside its integer bounds".into(),
            ));
        }
        let full: Vec<usize> = std::iter::once(0).chain(labels.iter().copied()).collect();
        Ok(AssignmentScheme::canonicalize(&full))
    } else if labels.len() == variants {
        Ok(AssignmentScheme::canonicalize(labels))
    } else {
        Err(DesignOptError::InvalidInput(
            "metaheuristic assignment has the wrong number of entries".into(),
        ))
    }
}

/// Return an input error unless `execution.metaheuristic` and the `Custom` search come together.
///
/// A metaheuristic with another search would be an unused input, and the `Custom` search has no
/// proposals without one. Both are rejected before any model work.
fn validate_metaheuristic_pairing(
    options: &FamilyOptimizationOptions,
    execution: &FamilyExecution<'_>,
) -> Result<()> {
    let custom = matches!(options.assignment_search, FamilyAssignmentSearch::Custom);
    match (custom, execution.metaheuristic.is_some()) {
        (true, false) => Err(DesignOptError::InvalidInput(
            "assignment_search custom needs FamilyExecution::metaheuristic".into(),
        )),
        (false, true) => Err(DesignOptError::InvalidInput(
            "FamilyExecution::metaheuristic needs assignment_search custom".into(),
        )),
        _ => Ok(()),
    }
}

/// Controls of a family optimization. One tolerance governs every residual check.
///
/// The group searches inherit the tolerance and the variant score of the family, so `common_design`
/// keeps their defaults ([`validate`](Self::validate)).
#[derive(Debug, Clone)]
pub struct FamilyOptimizationOptions {
    /// Outer search over the assignments. Default: [`FamilyAssignmentSearch::Exhaustive`].
    pub assignment_search: FamilyAssignmentSearch,
    /// Maximum number of requested assignment entries, memo answers included, so the budget admits a fixed
    /// prefix of the traversal. `None` sets no limit. Default: `None`.
    pub evaluation_budget: Option<usize>,
    /// Method and controls of the cost solve of each assignment. Default:
    /// [`ContinuousSearchMethod::SequentialQuadraticProgramming`] with the other defaults of
    /// [`ContinuousSearchOptions`].
    pub continuous: ContinuousSearchOptions,
    /// Controls of the group searches (component geometry). The family sets their tolerance and variant
    /// score, and they take no hard linear rows. Default: [`CommonDesignOptions::default`].
    pub common_design: CommonDesignOptions,
    /// Score the group coverage columns and the group searches with the variant score; `false` takes the
    /// largest region score. Default: `true`.
    pub use_variant_score: bool,
    /// Built-in rules of the variant score ([`component_cumulative_score_with_policy`]).
    /// Default: [`DeficitScoringPolicy::default`].
    ///
    /// A rule other than the default needs component geometry, `use_variant_score`, and no custom
    /// `execution.common.common.score`.
    pub variant_score_policy: DeficitScoringPolicy,
    /// Positive finite variant-score weights: one for every product variant, or one per product variant.
    /// `None` gives unit weights. Each group search and each group coverage column uses the weights of its
    /// members, in member order. The requirements of `variant_score_policy` apply. Default: `None`.
    pub variant_score_weights: Option<Array1<f64>>,
    /// Absolute allowance, finite and nonnegative, of every physical and linear residual of the family.
    /// Default: [`DEFAULT_FEASIBILITY_TOLERANCE`].
    pub feasibility_tolerance: f64,
    /// Keep every requested candidate in [`FamilyOptimizationResult::candidates`]. Default: `true`.
    pub retain_candidates: bool,
    /// Reuse search misses inside one call: a missed group search (as
    /// [`GroupingOptions::reuse_search_misses`]) and a missed assignment solve. Default: `false`.
    ///
    /// `false` solves a requested miss again, because a retry can succeed with random methods, a caller
    /// optimizer or finder, or stateful callbacks. `true` costs one memo lookup per repeated request, but
    /// it reduces search thoroughness. A reused assignment counts as a cache hit and stays out of
    /// `assignment_results`.
    pub reuse_search_misses: bool,
    /// Let an unchecked infeasibility claim of the caller finder of `execution.common`
    /// ([`SearchOutcome::FinderInfeasible`]) also decide the groups that contain the claimed subset, as
    /// [`GroupingOptions::trust_finder_infeasibility`]. Default: `false`.
    ///
    /// `false`: such a group is searched, and only an assignment with exactly the claimed group stops.
    /// `true`: such a group gets `FinderInfeasible` without a search, so its assignment stops too. `true`
    /// saves searches, but a wrong claim then removes feasible assignments.
    pub trust_finder_infeasibility: bool,
    /// Reuse the coverage score, the membership, and the physical residuals of one group block during one
    /// assignment solve, when the solver asks again for the same block values. Default: `true`.
    ///
    /// A derivative probe changes one coordinate, so every other group block keeps its values. Each group
    /// block then costs one classification and one physical call, instead of one per probe. For a
    /// deterministic constraint and deterministic variant scorers, the values are the same, so only
    /// `classification_cells` and `constraint_evaluations` change. Set `false` for a physical constraint or
    /// a variant scorer whose repeated calls at the same design can differ. The whole-family constraint
    /// runs at every point.
    pub reuse_group_evaluations: bool,
    /// Let the start and proposal checks of each assignment solve reuse a cost that the solve already
    /// evaluated at the same design bits. Default: `true`.
    ///
    /// The solver usually evaluates the cost at its start and at its final design, which are the two
    /// designs that the checks need. The feasibility test of a check (bounds, linear rows, membership, and
    /// residuals) still runs fresh, and each check still counts in `continuous.maximum_evaluations`, so the
    /// evaluations and the termination do not change. `objective_evaluations` drops by up to two per solve.
    /// Tradeoff: the reuse assumes a deterministic cost. Set `false` for a cost that can return another
    /// value at the same design; each check then calls the cost again, fully independent of the solver.
    /// The memo keeps `d + 1` numbers per cost request of a solve with `d` coordinates; for a cost that
    /// takes nanoseconds, this bookkeeping costs about as much time as the two saved calls.
    pub reuse_evaluated_costs: bool,
    /// Threads for the assignment solves of [`optimize_box_product_family_parallel`].
    /// Default: [`WorkerCount::ONE`].
    ///
    /// The other family functions take mutable callbacks, which run on the calling thread only, so they
    /// require one worker. A larger count there is an input error, never a silent serial run.
    pub workers: WorkerCount,
    /// Random generator of each assignment solve. Default: [`AssignmentStreams::Shared`].
    pub assignment_streams: AssignmentStreams,
}

/// Random generator that each assignment solve receives.
///
/// Only some solves draw random numbers: differential evolution, a custom optimizer, and, in component
/// geometry, the group searches. Sequential quadratic programming and coordinate polling draw nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AssignmentStreams {
    /// One caller generator serves all solves in traversal order. A solve that draws changes the draws
    /// of every later solve. This is the default.
    #[default]
    Shared,
    /// Each requested entry gets its own ChaCha8 stream: entry `k` (zero-based, in the order that
    /// `processed_assignments` counts) receives [`designopt_core::parallel::item_stream`]`(seed, k)`.
    ///
    /// The draws of one solve then depend on its position only, not on the draws of earlier solves,
    /// so the solves can run in any order or on several threads with the same results. The caller
    /// generator still serves the genetic selection and mutation, but no solve. The streams differ from
    /// the shared stream, so seeded results of a drawing method differ from `Shared` results.
    PerAssignment {
        /// Seed of the per-entry streams.
        seed: u64,
    },
}

impl Default for FamilyOptimizationOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            assignment_search: FamilyAssignmentSearch::Exhaustive,
            evaluation_budget: None,
            continuous: ContinuousSearchOptions {
                method: ContinuousSearchMethod::SequentialQuadraticProgramming,
                ..Default::default()
            },
            common_design: CommonDesignOptions::default(),
            use_variant_score: true,
            variant_score_policy: DeficitScoringPolicy::default(),
            variant_score_weights: None,
            feasibility_tolerance: DEFAULT_FEASIBILITY_TOLERANCE,
            retain_candidates: true,
            reuse_search_misses: false,
            trust_finder_infeasibility: false,
            reuse_group_evaluations: true,
            reuse_evaluated_costs: true,
            workers: WorkerCount::ONE,
            assignment_streams: AssignmentStreams::Shared,
        }
    }
}

impl FamilyOptimizationOptions {
    /// Check the controls that need no model, before any model or solver work.
    ///
    /// The group searches inherit the tolerance, `use_variant_score`, and the variant score of the family,
    /// so `common_design` must keep their defaults. `common_design` must also hold no hard linear rows:
    /// rows in the group search alone would let a certified infeasible group refer to rows that the cost
    /// check does not apply to the family design. One family therefore has one set of linear rows, those of
    /// each assignment ([`PreparedFamilyAssignment`]). The family calls check the geometry, the weight width,
    /// and the variant scorers of their execution record.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for invalid `continuous`, `common_design`, tolerance, weights, or genetic options; for
    /// a `common_design` with hard linear rows, a tolerance other than the default and the family tolerance,
    /// `use_variant_score = false`, or a custom variant score; and for a custom variant score with
    /// `use_variant_score = false`.
    pub fn validate(&self) -> Result<()> {
        self.continuous.validate()?;
        self.common_design.validate()?;
        validate_feasibility_tolerance(self.feasibility_tolerance)?;
        if self.common_design.linear_inequalities.is_some()
            || self.common_design.linear_equalities.is_some()
        {
            return Err(DesignOptError::InvalidInput(
                "set linear rows per assignment in PreparedFamilyAssignment; the common-design search of a family takes none".into(),
            ));
        }
        if self.common_design.feasibility_tolerance != DEFAULT_FEASIBILITY_TOLERANCE
            && self.common_design.feasibility_tolerance != self.feasibility_tolerance
        {
            return Err(DesignOptError::InvalidInput(
                "set feasibility_tolerance on the family; its common-design search inherits it"
                    .into(),
            ));
        }
        if !self.common_design.use_variant_score {
            return Err(DesignOptError::InvalidInput(
                "set use_variant_score on the family; its common-design search inherits it".into(),
            ));
        }
        if self.common_design.custom_variant_score() {
            return Err(DesignOptError::InvalidInput(
                "set variant_score_policy and variant_score_weights on the family; its common-design search inherits them".into(),
            ));
        }
        check_variant_weights(
            self.variant_score_weights
                .as_ref()
                .map(|weights| weights.view()),
            None,
        )?;
        if !self.use_variant_score && self.custom_variant_score() {
            return Err(DesignOptError::InvalidInput(
                "variant scoring requires use_variant_score".into(),
            ));
        }
        if let FamilyAssignmentSearch::Genetic(options) = &self.assignment_search {
            options.validate()?;
        }
        Ok(())
    }

    /// Return true when the variant-score rules or weights differ from the defaults.
    fn custom_variant_score(&self) -> bool {
        self.variant_score_policy != DeficitScoringPolicy::default()
            || self.variant_score_weights.is_some()
    }

    /// Return the options of the group searches: `common_design` with the family tolerance and the
    /// variant score of the family. The weights keep one entry per product variant; each group search
    /// selects the entries of its members.
    fn group_search_options(&self) -> CommonDesignOptions {
        let mut common = self.common_design.clone();
        common.feasibility_tolerance = self.feasibility_tolerance;
        common.use_variant_score = self.use_variant_score;
        common.variant_score_policy = self.variant_score_policy;
        common.variant_score_weights = self.variant_score_weights.clone();
        common
    }
}

/// Reject the variant-score inputs of a family call that its geometry or score would not use.
///
/// A custom rule, weights, or a variant scorer of `execution.common.common.variant_scorers` needs component
/// geometry, because box geometry tests membership directly and builds no coverage column. With component
/// geometry, the rules of `validate_variant_scoring` apply, and the weights need one entry or one entry per
/// product variant.
/// The checks need no region, so they also hold for an empty family. They run before any model work.
fn validate_family_variant_scoring(
    geometry: &FamilyGeometry<'_>,
    options: &FamilyOptimizationOptions,
    execution: &FamilyExecution<'_>,
) -> Result<()> {
    let scorers = execution.common.common.variant_scorers.is_supplied();
    match geometry {
        FamilyGeometry::Boxes { .. } => {
            if options.custom_variant_score() || scorers {
                return Err(DesignOptError::InvalidInput(
                    "variant scoring requires component geometry".into(),
                ));
            }
            Ok(())
        }
        FamilyGeometry::Components { regions } => {
            validate_variant_scoring(
                options.use_variant_score,
                options.custom_variant_score(),
                &execution.common.common,
            )?;
            check_variant_weights(
                options
                    .variant_score_weights
                    .as_ref()
                    .map(|weights| weights.view()),
                Some(regions.len()),
            )
        }
    }
}

/// Result of one requested assignment entry.
#[derive(Debug, Clone, Serialize)]
pub struct FamilyOptimizationCandidate {
    /// The canonical assignment.
    pub assignment: AssignmentScheme,
    /// Evidence status of the assignment.
    pub outcome: SearchOutcome,
    /// Verified packed design, or `None` when no design passed the checks.
    pub design: Option<Array1<f64>>,
    /// Checked cost of `design`. `None` means unavailable, never a zero cost. The check computes it, or,
    /// with `reuse_evaluated_costs`, recalls the cost that the solve evaluated at the same design.
    pub cost: Option<f64>,
    /// Bounds of the packed design, when the group searches gave them.
    pub bounds: Option<DesignBox>,
    /// Why the cost solve stopped.
    pub termination: FamilyTermination,
    /// Trials and counts of a built-in cost solve, when it ran.
    pub continuous: Option<ContinuousSearchResult>,
    /// Output of the caller or built-in local solver, when it ran.
    pub adapter_output: Option<ContinuousOptimizerOutput>,
    /// Checks of the start and the proposal, or the reason why no check ran.
    pub evidence: SubproblemEvidence,
    /// Work of the original solve, when this entry reuses an earlier answer.
    pub cached_solve_diagnostics: Option<FamilyDiagnostics>,
    /// New work of this entry. A memo answer reports no new solve work.
    pub diagnostics: FamilyDiagnostics,
}

/// Caller bounds, start, and hard linear rows of one canonical assignment.
///
/// Every field acts on the packed design of the assignment, so its width is the component width times
/// the number of groups. [`FamilyExecution::prepared_assignments`] is keyed by canonical assignment, so
/// one entry serves every search that requests the assignment.
#[derive(Debug, Clone, Default)]
pub struct PreparedFamilyAssignment {
    /// Bounds of the packed design, inside the natural bounds of the assignment. Default: `None`, the
    /// natural bounds.
    pub bounds: Option<DesignBox>,
    /// Finite start of the packed design. Default: `None`, a generated start.
    pub initial_design: Option<Array1<f64>>,
    /// Hard linear inequality rows `A x <= b` of the packed design, one column per packed coordinate.
    /// Default: `None`.
    ///
    /// The solver receives them as residual columns. The checks of the start and the proposal apply them
    /// after the exact bounds and before membership, with the family `feasibility_tolerance`; a failing
    /// point records [`RejectionReason::NonfiniteLinearResidual`] or [`RejectionReason::LinearInequality`]
    /// and the residuals in [`SubproblemCheck::linear_inequality`]. Rows that exclude every checked point
    /// give a search miss (no design, cost `+inf`), never a certificate.
    pub linear_inequalities: Option<LinearInequalities>,
    /// Hard linear equality rows `E x = e` of the packed design: `|e_row x - e| <= feasibility_tolerance`.
    /// Otherwise as `linear_inequalities` ([`RejectionReason::LinearEquality`],
    /// [`SubproblemCheck::linear_equality`]). Default: `None`.
    pub linear_equalities: Option<LinearEqualities>,
}

/// Request that a caller solver ([`FamilyContinuousOptimizer`]) receives for one bounded subproblem.
pub struct ContinuousOptimizerRequest<'a> {
    /// Exact bounds of the subproblem design.
    pub bounds: &'a DesignBox,
    /// Start designs. The family calls pass one start.
    pub initial_designs: &'a [Array1<f64>],
    /// Search controls of the call, for a solver that uses them.
    pub options: &'a ContinuousSearchOptions,
    /// Absolute residual allowance of the checks.
    pub feasibility_tolerance: f64,
}

/// Final proposal and caller diagnostics of a caller solver. A reported value never decides a check.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ContinuousOptimizerOutput {
    /// The proposed design, or `None` without a proposal. The call checks it independently.
    pub proposal: Option<Array1<f64>>,
    /// Iteration count that the solver reports, if any.
    pub reported_iterations: Option<usize>,
    /// Free caller text about the solve.
    pub detail: Option<String>,
}

/// Caller solver of a bounded family subproblem.
///
/// `evaluate` returns one trial with the cost and the raw inequality and equality residuals of a design.
pub trait FamilyContinuousOptimizer {
    /// Return one final proposal. Intermediate observations never select the returned family design.
    /// `evaluate` returns `None` at an ordinary stop (budget or cancellation); the solver then returns
    /// promptly without further model requests.
    fn optimize(
        &mut self,
        request: ContinuousOptimizerRequest<'_>,
        rng: &mut dyn RngCore,
        evaluate: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Option<FamilyTrial>>,
    ) -> Result<ContinuousOptimizerOutput>;

    /// Declare whether this optimizer is repeatable. The default implementation returns `false`.
    ///
    /// A repeatable optimizer draws nothing from `rng`, and it keeps no state between calls that
    /// changes its output. The same request with the same model answers then gives the same output.
    /// Return true only when both conditions hold.
    ///
    /// [`optimize_product_family_runs`] admits only a repeatable custom optimizer. It serves a repeated
    /// assignment from the answer of an earlier run and does not call the optimizer again. For a
    /// repeatable optimizer, that answer equals a new call. A skipped call of an optimizer that draws
    /// would also skip its draws, so the later draws of the run would change.
    fn is_repeatable(&self) -> bool {
        false
    }
}

/// Callbacks and prepared inputs of one family call. Nothing persists between calls.
#[derive(Default)]
pub struct FamilyExecution<'a> {
    /// Caller bounds, starts, and linear rows per canonical assignment. Default: empty.
    pub prepared_assignments: BTreeMap<AssignmentScheme, PreparedFamilyAssignment>,
    /// Caller solver of the cost solves. Default: none, the method of
    /// [`FamilyOptimizationOptions::continuous`].
    pub optimizer: Option<&'a mut dyn FamilyContinuousOptimizer>,
    /// Callbacks of the group searches (component geometry). Its `constraint` must stay empty, because
    /// the group searches use the physical constraint of the family call.
    pub common: GroupingExecution<'a>,
    /// Whole-family residuals on the packed design and its assignment, after the group coverage scores
    /// and the group physical inequalities. Default: none.
    pub family_constraint: Option<&'a mut CompleteFamilyConstraint<'a>>,
    /// Caller outer assignment search. Required with [`FamilyAssignmentSearch::Custom`], and an input
    /// error with every other search. Default: none.
    pub metaheuristic: Option<&'a mut dyn AssignmentMetaheuristic>,
}

/// Conclusive cost summary of one assignment.
#[derive(Debug, Clone, Serialize)]
pub struct AssignmentResult {
    /// The canonical assignment.
    pub assignment: AssignmentScheme,
    /// Verified cost, or `None` for an infeasible assignment.
    pub cost: Option<f64>,
    /// `Feasible`, `CertifiedInfeasible`, or `FinderInfeasible`.
    pub status: SearchOutcome,
}

/// Final status of a family search with [`FamilyAssignmentSearch::Genetic`] or `Custom`.
///
/// The names are those of [`SearchOutcome`] plus `empty-family`. The status describes the reported design:
/// - `Custom`: the outcome of the selected assignment, from its last evaluation in the call
///   (`SearchMiss` when the call stopped before any evaluation of it).
/// - `Genetic`: `Feasible` when `best` holds a verified candidate; `CertifiedInfeasible` when at least
///   one entry was processed and every processed entry was certified infeasible; `FinderInfeasible` when
///   every processed entry was certified or finder infeasible and at least one was finder infeasible;
///   `SearchMiss` otherwise. The result reports the cheapest verified candidate, not the genetic
///   selection, so this rule never claims more than the record shows.
/// - `EmptyFamily`: component geometry with zero product variants. No model callback runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FamilyFinalStatus {
    /// The reported design is a verified feasible design.
    Feasible,
    /// The reported assignment is certified infeasible: a group has no common design.
    CertifiedInfeasible,
    /// The reported assignment is infeasible by an unchecked finder claim
    /// ([`SearchOutcome::FinderInfeasible`]), not by a proof of the library.
    FinderInfeasible,
    /// The search found no verified design. This does not prove infeasibility.
    SearchMiss,
    /// The family has no product variant, so no assignment exists.
    EmptyFamily,
}

impl FamilyFinalStatus {
    /// Return the hyphenated name: `feasible`, `certified-infeasible`, `finder-infeasible`, `search-miss`,
    /// or `empty-family`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Feasible => "feasible",
            Self::CertifiedInfeasible => "certified-infeasible",
            Self::FinderInfeasible => "finder-infeasible",
            Self::SearchMiss => "search-miss",
            Self::EmptyFamily => "empty-family",
        }
    }

    /// Parse a name of [`as_str`](Self::as_str) under the rule of [`designopt_core::choice_names`].
    /// Return `None` for an unsupported name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(
            name,
            [
                "feasible",
                "certified-infeasible",
                "finder-infeasible",
                "search-miss",
                "empty-family"
            ]
        ) {
            Some("feasible") => Some(Self::Feasible),
            Some("certified-infeasible") => Some(Self::CertifiedInfeasible),
            Some("finder-infeasible") => Some(Self::FinderInfeasible),
            Some("search-miss") => Some(Self::SearchMiss),
            Some("empty-family") => Some(Self::EmptyFamily),
            _ => None,
        }
    }

    /// Return the status of one assignment outcome.
    fn from_outcome(outcome: SearchOutcome) -> Self {
        match outcome {
            SearchOutcome::Feasible => Self::Feasible,
            SearchOutcome::CertifiedInfeasible => Self::CertifiedInfeasible,
            SearchOutcome::FinderInfeasible => Self::FinderInfeasible,
            SearchOutcome::SearchMiss => Self::SearchMiss,
        }
    }
}

/// Result of a family optimization. The conclusive summaries are kept also without candidate history.
#[derive(Debug, Clone, Serialize)]
pub struct FamilyOptimizationResult {
    /// Cheapest verified candidate of every request. A cost tie keeps the earlier entry. `None` when no
    /// request gave a verified finite cost.
    pub best: Option<FamilyOptimizationCandidate>,
    /// Every requested entry in request order, when `retain_candidates` is set.
    pub candidates: Option<Vec<FamilyOptimizationCandidate>>,
    /// Every requested assignment was processed. This never proves a continuous global optimum.
    pub traversal_complete: bool,
    /// The outer search of the call.
    pub assignment_search: FamilyAssignmentSearch,
    /// Why the call stopped.
    pub termination: FamilyTermination,
    /// [`FamilyStopReason`] form of `termination`.
    pub stop_reason: FamilyStopReason,
    /// Admitted requested entries, memo answers included. `diagnostics.assignment_evaluations` counts
    /// the new solves only.
    pub processed_assignments: usize,
    /// Work of the call, counted also without history.
    pub diagnostics: FamilyDiagnostics,
    /// Conclusive group-subset answers of the group searches, in insertion order.
    pub subset_results: Vec<SubsetResult>,
    /// Conclusive assignment summaries, in first-request order.
    pub assignment_results: Vec<AssignmentResult>,
    /// Assignment that the `Custom` outer search selected, decoded from its `assignment_values`.
    /// It is set also when the call stopped before its last request. `None` for the built-in searches.
    pub selected_assignment: Option<AssignmentScheme>,
    /// Output text of the `Custom` outer search. `None` for the built-in searches, and when the
    /// metaheuristic returned no text.
    pub metaheuristic_output: Option<String>,
    /// Final status of a `Genetic` or `Custom` search, or `EmptyFamily` for component geometry without a
    /// product variant ([`FamilyFinalStatus`] holds the rules). `None` for the `Exhaustive` search.
    pub final_status: Option<FamilyFinalStatus>,
}

/// Build a truthful unavailable assignment record before any continuous work.
fn unavailable_assignment(
    assignment: &AssignmentScheme,
    outcome: SearchOutcome,
    reason: SubproblemStopReason,
) -> FamilyOptimizationCandidate {
    FamilyOptimizationCandidate {
        assignment: assignment.clone(),
        outcome,
        design: None,
        cost: None,
        bounds: None,
        termination: FamilyTermination::Complete,
        continuous: None,
        adapter_output: None,
        evidence: SubproblemEvidence::unavailable(reason),
        cached_solve_diagnostics: None,
        diagnostics: FamilyDiagnostics {
            assignment_evaluations: 1,
            ..Default::default()
        },
    }
}

/// Evaluations of one group block, stored for repeated solver requests with the same block values.
struct BlockEvaluation {
    block: Array1<f64>,
    /// Common membership and coverage score from one classification of the group regions.
    coverage: Option<(bool, f64)>,
    /// Raw physical residuals of the group design.
    physical: Option<Vec<f64>>,
}

/// Recent group-block evaluations of one assignment solve: one list per group, oldest first.
///
/// One list holds one derivative stencil of its group: the base block and two probes per coordinate.
/// A probe of the packed design changes one coordinate, so it changes one block, and every other group
/// finds its block in its list. A block matches only with the same bits, so a stored value equals the
/// value of a new call for a deterministic region and constraint.
struct GroupBlockMemo {
    groups: Vec<VecDeque<BlockEvaluation>>,
    capacity: usize,
    enabled: bool,
}

impl GroupBlockMemo {
    /// Create one empty list per group with room for one stencil of `width` coordinates.
    fn new(groups: usize, width: usize, enabled: bool) -> Self {
        Self {
            groups: (0..groups).map(|_| VecDeque::new()).collect(),
            capacity: width.saturating_mul(2).saturating_add(2),
            enabled,
        }
    }

    /// Return the stored entry of this block, adding an empty entry for a new block.
    /// Return None when reuse is disabled, so every request evaluates again.
    fn lookup(&mut self, group: usize, block: ArrayView1<'_, f64>) -> Option<&mut BlockEvaluation> {
        if !self.enabled {
            return None;
        }
        let list = &mut self.groups[group];
        let position = list.iter().position(|entry| {
            entry
                .block
                .iter()
                .zip(block)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        });
        let position = match position {
            Some(position) => position,
            None => {
                if list.len() >= self.capacity {
                    list.pop_front();
                }
                list.push_back(BlockEvaluation {
                    block: block.to_owned(),
                    coverage: None,
                    physical: None,
                });
                list.len() - 1
            }
        };
        list.get_mut(position)
    }

    /// Drop every stored block, so the next request of each block evaluates again.
    fn clear(&mut self) {
        for list in &mut self.groups {
            list.clear();
        }
    }
}

/// Return the design block of one group in a packed family design of `width` coordinates per group.
fn group_block(point: ArrayView1<'_, f64>, group: usize, width: usize) -> ArrayView1<'_, f64> {
    point.slice_axis_move(
        ndarray::Axis(0),
        ndarray::Slice::from(group * width..(group + 1) * width),
    )
}

/// Prepare and solve one assignment. Exhaustive misses continue from admissible midpoints.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep geometry, assignment, solver controls, callbacks, and call-local memo explicit in this solve."
)]
fn solve_assignment<R: Rng>(
    geometry: &FamilyGeometry<'_>,
    assignment: &AssignmentScheme,
    options: &FamilyOptimizationOptions,
    rng: &mut R,
    cost: &mut dyn FnMut(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<f64>,
    physical: &RefCell<Option<&mut VariantConstraint<'_>>>,
    cancellation: &mut Option<&mut dyn FnMut() -> bool>,
    memo: &mut SearchMemo,
    execution: &mut FamilyExecution<'_>,
) -> Result<FamilyOptimizationCandidate> {
    let (variants, width) = geometry.dimensions()?;
    if assignment.groups().len() != variants {
        return Err(DesignOptError::InvalidInput(
            "assignment width must match the product count".into(),
        ));
    }
    let started = Instant::now();
    let mut candidate = unavailable_assignment(
        assignment,
        SearchOutcome::SearchMiss,
        SubproblemStopReason::SearchMissGroup,
    );
    let prepared = execution
        .prepared_assignments
        .get(assignment)
        .cloned()
        .unwrap_or_default();
    let expected = width
        .checked_mul(assignment.number_of_groups())
        .ok_or_else(|| DesignOptError::InvalidInput("packed family width overflow".into()))?;
    let (bounds, generated) = if let Some(bounds) = prepared.bounds.as_ref() {
        if bounds.dimension() != expected {
            return Err(DesignOptError::InvalidInput(
                "prepared assignment bounds have the wrong width".into(),
            ));
        }
        if let FamilyGeometry::Boxes { boxes, coordinates } = geometry {
            let natural =
                box_assignment_bounds(boxes, coordinates, assignment)?.ok_or_else(|| {
                    DesignOptError::InvalidInput(
                        "prepared assignment bounds cannot replace disjoint variant intersections"
                            .into(),
                    )
                })?;
            if bounds
                .lower()
                .iter()
                .zip(natural.lower())
                .any(|(a, b)| a < b)
                || bounds
                    .upper()
                    .iter()
                    .zip(natural.upper())
                    .any(|(a, b)| a > b)
            {
                return Err(DesignOptError::InvalidInput(
                    "prepared assignment bounds must restrict variant intersections".into(),
                ));
            }
        }
        (bounds.clone(), midpoint(bounds))
    } else {
        match geometry {
            FamilyGeometry::Boxes { boxes, coordinates } => {
                let Some(bounds) = box_assignment_bounds(boxes, coordinates, assignment)? else {
                    candidate.outcome = SearchOutcome::CertifiedInfeasible;
                    candidate.evidence = SubproblemEvidence::unavailable(
                        SubproblemStopReason::CertifiedInfeasibleGroup,
                    );
                    return Ok(candidate);
                };
                let start = midpoint(&bounds);
                (bounds, start)
            }
            FamilyGeometry::Components { regions } => {
                let mut lower = Vec::new();
                let mut upper = Vec::new();
                let mut initial = Vec::new();
                // The group searches inherit the family tolerance and variant score. One copy serves every group.
                let common = options.group_search_options();
                let work = GroupingOptions {
                    reuse_search_misses: options.reuse_search_misses,
                    trust_finder_infeasibility: options.trust_finder_infeasibility,
                    ..GroupingOptions::default()
                };
                for members in assignment.memberships() {
                    let mut preparation_physical = |point: ArrayView1<'_, f64>| {
                        physical
                            .borrow_mut()
                            .as_mut()
                            .map_or_else(|| Ok(Vec::new()), |callback| callback(point))
                    };
                    let mut common_execution = GroupingExecution {
                        common: CommonDesignExecution {
                            constraint: Some(&mut preparation_physical),
                            score: execution
                                .common
                                .common
                                .score
                                .as_mut()
                                .map(|callback| &mut **callback as &mut CommonScore<'_>),
                            membership_residual: execution
                                .common
                                .common
                                .membership_residual
                                .as_mut()
                                .map(|callback| &mut **callback as &mut MembershipResidual<'_>),
                            optimizer: execution.common.common.optimizer.as_mut().map(|adapter| {
                                &mut **adapter as &mut dyn FamilyContinuousOptimizer
                            }),
                            variant_scorers: execution.common.common.variant_scorers.reborrow(),
                        },
                        finder: execution
                            .common
                            .finder
                            .as_mut()
                            .map(|finder| &mut **finder as &mut CommonDesignFinder<'_>),
                    };
                    let mut search = SubsetSearch {
                        regions,
                        common: &common,
                        options: &work,
                        execution: &mut common_execution,
                        rng: &mut *rng,
                        memo: std::mem::take(memo),
                        diagnostics: FamilyDiagnostics::default(),
                        termination: FamilyTermination::Complete,
                    };
                    let answer = search.evaluate(&members, cancellation);
                    *memo = std::mem::take(&mut search.memo);
                    merge_diagnostics(&mut candidate.diagnostics, &search.diagnostics)?;
                    let stopped = search.termination;
                    let Some(common_result) = answer? else {
                        candidate.termination = stopped;
                        return Ok(candidate);
                    };
                    let selected = members.iter().map(|&i| regions[i]).collect::<Vec<_>>();
                    let group_bounds = common_bounds(&selected)?;
                    if common_result.outcome == SearchOutcome::CertifiedInfeasible
                        || group_bounds.is_none()
                    {
                        candidate.outcome = SearchOutcome::CertifiedInfeasible;
                        candidate.evidence = SubproblemEvidence::unavailable(
                            SubproblemStopReason::CertifiedInfeasibleGroup,
                        );
                        return Ok(candidate);
                    }
                    if common_result.outcome == SearchOutcome::FinderInfeasible {
                        candidate.outcome = SearchOutcome::FinderInfeasible;
                        candidate.evidence = SubproblemEvidence::unavailable(
                            SubproblemStopReason::FinderInfeasibleGroup,
                        );
                        return Ok(candidate);
                    }
                    let group_bounds = group_bounds.expect("nonempty group bounds");
                    let point = if common_result.outcome == SearchOutcome::Feasible {
                        common_result.design.expect("verified witness exists")
                    } else if matches!(
                        options.assignment_search,
                        FamilyAssignmentSearch::Exhaustive
                    ) {
                        midpoint(&group_bounds)
                    } else {
                        candidate.evidence =
                            SubproblemEvidence::unavailable(SubproblemStopReason::SearchMissGroup);
                        return Ok(candidate);
                    };
                    lower.extend(group_bounds.lower().iter().copied());
                    upper.extend(group_bounds.upper().iter().copied());
                    initial.extend(point.iter().copied());
                }
                (
                    DesignBox::new(Array1::from_vec(lower), Array1::from_vec(upper))?,
                    Array1::from_vec(initial),
                )
            }
        }
    };
    let initial = prepared.initial_design.unwrap_or(generated);
    // The hard linear rows of this assignment, checked against the packed width before any solve.
    let linear_inequalities = prepared.linear_inequalities;
    let linear_equalities = prepared.linear_equalities;
    let diagnostics = RefCell::new(candidate.diagnostics);
    // The groups and their regions are fixed for this assignment, so they are built once.
    let memberships = assignment.memberships();
    let group_regions: Vec<Vec<&dyn CandidateRegion>> = match geometry {
        FamilyGeometry::Components { regions } => memberships
            .iter()
            .map(|members| members.iter().map(|&i| regions[i]).collect())
            .collect(),
        FamilyGeometry::Boxes { .. } => Vec::new(),
    };
    // The variant-score weights of each group: the family weights of its members, in member order.
    let group_weights: Vec<Option<Array1<f64>>> = memberships
        .iter()
        .map(|members| member_weights(options.variant_score_weights.as_ref(), members))
        .collect();
    let block_memo = RefCell::new(GroupBlockMemo::new(
        memberships.len(),
        width,
        options.reuse_group_evaluations,
    ));
    // The coverage columns share the variant scorers of the group searches. The memo stores their
    // values, so `reuse_group_evaluations` also assumes deterministic scorers.
    let variant_scorers = RefCell::new(execution.common.common.variant_scorers.reborrow());
    // Common membership and coverage score of one group block, from one classification.
    let group_coverage = |group: usize, block: ArrayView1<'_, f64>| -> Result<(bool, f64)> {
        let mut memo = block_memo.borrow_mut();
        let mut entry = memo.lookup(group, block);
        if let Some(value) = entry.as_ref().and_then(|entry| entry.coverage) {
            return Ok(value);
        }
        let (inside, scores) = classify_common_rows(
            block.insert_axis(ndarray::Axis(0)),
            &group_regions[group],
            &mut VariantScoring {
                use_variant_score: options.use_variant_score,
                policy: options.variant_score_policy,
                weights: group_weights[group].as_ref().map(|weights| weights.view()),
                scorers: &mut variant_scorers.borrow_mut(),
            },
        )?;
        add_count(
            &mut diagnostics.borrow_mut().classification_cells,
            group_regions[group].len(),
        )?;
        if let Some(entry) = entry.as_mut() {
            entry.coverage = Some((inside[0], scores[0]));
        }
        Ok((inside[0], scores[0]))
    };
    // Raw physical residuals of one group block. Call only with a physical callback.
    let group_physical = |group: usize, block: ArrayView1<'_, f64>| -> Result<Vec<f64>> {
        let mut memo = block_memo.borrow_mut();
        let mut entry = memo.lookup(group, block);
        if let Some(values) = entry.as_ref().and_then(|entry| entry.physical.clone()) {
            return Ok(values);
        }
        let values = match physical.borrow_mut().as_mut() {
            Some(callback) => callback(block)?,
            None => return Ok(Vec::new()),
        };
        add_count(&mut diagnostics.borrow_mut().constraint_evaluations, 1)?;
        if let Some(entry) = entry.as_mut() {
            entry.physical = Some(values.clone());
        }
        Ok(values)
    };
    let mut objective = |point: ArrayView1<'_, f64>| {
        let result = cost(point, assignment);
        add_count(&mut diagnostics.borrow_mut().objective_evaluations, 1)?;
        result
    };
    let mut membership = |point: ArrayView1<'_, f64>| {
        for (group, members) in memberships.iter().enumerate() {
            let block = group_block(point, group, width);
            match geometry {
                FamilyGeometry::Boxes { boxes, coordinates } => {
                    if members.iter().any(|&member| {
                        coordinates.iter().enumerate().any(|(i, &coordinate)| {
                            block[i] < boxes[member].lower()[coordinate]
                                || block[i] > boxes[member].upper()[coordinate]
                        })
                    }) {
                        return Ok(false);
                    }
                }
                FamilyGeometry::Components { .. } => {
                    if !group_coverage(group, block)?.0 {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    };
    let mut residuals = |point: ArrayView1<'_, f64>| {
        let mut coverage = Vec::new();
        let mut physical_parts = Vec::new();
        for group in 0..memberships.len() {
            let block = group_block(point, group, width);
            if let FamilyGeometry::Components { .. } = geometry {
                coverage.push(group_coverage(group, block)?.1);
            }
            if physical.borrow().is_some() {
                physical_parts.extend(group_physical(group, block)?);
            }
        }
        coverage.extend(physical_parts);
        let mut result = FamilyConstraints {
            inequalities: coverage,
            equalities: Vec::new(),
        };
        if let Some(callback) = execution.family_constraint.as_mut() {
            let complete = callback(point, assignment)?;
            add_count(&mut diagnostics.borrow_mut().constraint_evaluations, 1)?;
            result.inequalities.extend(complete.inequalities);
            result.equalities = complete.equalities;
        }
        validate_residuals(&result)?;
        Ok(result)
    };
    // The start and proposal checks observe the regions and the physical callback again.
    // With `reuse_evaluated_costs`, their cost comes from the costs that this solve already evaluated.
    let mut fresh_check = || block_memo.borrow_mut().clear();
    let refined = solve_subproblem(
        VerificationModel {
            bounds: &bounds,
            tolerance: options.feasibility_tolerance,
            linear_inequalities: linear_inequalities.as_ref(),
            linear_equalities: linear_equalities.as_ref(),
            objective: &mut objective,
            residuals: &mut residuals,
            membership: &mut membership,
            fresh_check: &mut fresh_check,
            reuse_evaluated_costs: options.reuse_evaluated_costs,
        },
        &initial,
        &options.continuous,
        rng,
        execution
            .optimizer
            .as_mut()
            .map(|adapter| &mut **adapter as &mut dyn FamilyContinuousOptimizer),
        cancellation,
    );
    let refined = refined?;
    let mut diagnostics = diagnostics.into_inner();
    diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(FamilyOptimizationCandidate {
        assignment: assignment.clone(),
        outcome: if refined.design.is_some() {
            SearchOutcome::Feasible
        } else {
            SearchOutcome::SearchMiss
        },
        design: refined.design,
        cost: refined.cost,
        bounds: Some(bounds),
        termination: refined.search.termination,
        continuous: Some(refined.search),
        adapter_output: refined.output,
        evidence: refined.evidence,
        cached_solve_diagnostics: None,
        diagnostics,
    })
}

/// Rank only verified finite costs. Unavailable candidates remain at positive infinity.
fn candidate_cost(candidate: &FamilyOptimizationCandidate) -> f64 {
    candidate
        .cost
        .filter(|cost| cost.is_finite())
        .unwrap_or(f64::INFINITY)
}

/// Answers of earlier assignment requests in one family call, and the conclusive summaries.
///
/// The lazy exhaustive stream yields each assignment once, so it keeps no complete answers
/// (`repeats_possible` is false). Explicit lists and the genetic search can repeat an assignment, so
/// they keep the complete answer of each conclusive solve, and of each search miss when misses are reused.
///
/// `optimize_product_family_runs` serves several runs from one set of answers. Each run has its own
/// summaries: `run` names the run that the answers serve now, and each conclusive answer remembers the
/// last run whose summaries list it. A run that reuses an answer of an earlier run lists it once, so
/// its summaries hold every conclusive assignment that the run requested, as an independent run would.
struct AssignmentAnswers {
    repeats_possible: bool,
    reuse_search_misses: bool,
    /// Complete conclusive answers, each with the last run whose summaries list it.
    conclusive: BTreeMap<AssignmentScheme, (FamilyOptimizationCandidate, usize)>,
    missed: BTreeMap<AssignmentScheme, FamilyOptimizationCandidate>,
    /// Zero-based run that the answers serve now. A single family call has only run 0.
    run: usize,
    /// Conclusive cost summaries of the current run in first-request order.
    results: Vec<AssignmentResult>,
}

impl AssignmentAnswers {
    /// Return empty answers for a traversal that can or cannot repeat an assignment.
    fn new(repeats_possible: bool, reuse_search_misses: bool) -> Self {
        Self {
            repeats_possible,
            reuse_search_misses,
            conclusive: BTreeMap::new(),
            missed: BTreeMap::new(),
            run: 0,
            results: Vec::new(),
        }
    }

    /// Serve the requests of run `run` from now on, with empty summaries. The stored answers stay.
    fn start_run(&mut self, run: usize) {
        self.run = run;
        self.results.clear();
    }

    /// Return true when an earlier request of `assignment` left an answer to reuse.
    fn answered(&self, assignment: &AssignmentScheme) -> bool {
        self.conclusive.contains_key(assignment) || self.missed.contains_key(assignment)
    }

    /// Return the answer of an earlier request of `assignment` as a new entry with no new work, or None.
    /// The entry keeps the original solve counts in `cached_solve_diagnostics` and counts one cache hit.
    /// A conclusive answer that the current run has not listed yet joins its summaries.
    fn reuse(&mut self, assignment: &AssignmentScheme) -> Option<FamilyOptimizationCandidate> {
        let previous = match self.conclusive.get_mut(assignment) {
            Some((candidate, listed)) => {
                if *listed != self.run {
                    *listed = self.run;
                    self.results.push(AssignmentResult {
                        assignment: assignment.clone(),
                        cost: candidate.cost,
                        status: candidate.outcome,
                    });
                }
                &*candidate
            }
            None => self.missed.get(assignment)?,
        };
        let mut reused = previous.clone();
        reused.cached_solve_diagnostics = Some(previous.diagnostics.clone());
        reused.diagnostics = FamilyDiagnostics {
            cache_hits: 1,
            ..Default::default()
        };
        Some(reused)
    }

    /// Keep the answer of a new solve of `assignment`. A cancelled solve is not an answer.
    /// A conclusive solve joins the summaries; a search miss is kept only when misses are reused.
    fn store(&mut self, assignment: &AssignmentScheme, candidate: &FamilyOptimizationCandidate) {
        if candidate.termination == FamilyTermination::Cancelled {
            return;
        }
        if candidate.outcome != SearchOutcome::SearchMiss {
            self.results.push(AssignmentResult {
                assignment: assignment.clone(),
                cost: candidate.cost,
                status: candidate.outcome,
            });
            if self.repeats_possible {
                self.conclusive
                    .insert(assignment.clone(), (candidate.clone(), self.run));
            }
        } else if self.repeats_possible && self.reuse_search_misses {
            self.missed.insert(assignment.clone(), candidate.clone());
        }
    }
}

/// Add the work of one requested entry to the family totals and keep the cheapest verified candidate.
/// Only a strictly lower cost replaces the best candidate, so a cost tie keeps the earlier entry.
fn account_entry(
    result: &mut FamilyOptimizationResult,
    candidate: &FamilyOptimizationCandidate,
) -> Result<()> {
    merge_diagnostics(&mut result.diagnostics, &candidate.diagnostics)?;
    if candidate.outcome == SearchOutcome::Feasible
        && result
            .best
            .as_ref()
            .is_none_or(|best| candidate_cost(candidate) < candidate_cost(best))
    {
        result.best = Some(candidate.clone());
    }
    if candidate.termination == FamilyTermination::Cancelled {
        result.termination = candidate.termination;
    }
    Ok(())
}

/// Return the family result before the first requested entry: no candidate, no work, complete termination.
fn new_family_result(options: &FamilyOptimizationOptions) -> FamilyOptimizationResult {
    FamilyOptimizationResult {
        best: None,
        candidates: options.retain_candidates.then(Vec::new),
        traversal_complete: false,
        assignment_search: options.assignment_search.clone(),
        termination: FamilyTermination::Complete,
        stop_reason: FamilyStopReason::Completed,
        processed_assignments: 0,
        diagnostics: FamilyDiagnostics::default(),
        subset_results: Vec::new(),
        assignment_results: Vec::new(),
        selected_assignment: None,
        metaheuristic_output: None,
        final_status: None,
    }
}

/// Return true for a metaheuristic search (`Genetic` or `Custom`) on component geometry without regions.
fn empty_metaheuristic_family(
    geometry: &FamilyGeometry<'_>,
    options: &FamilyOptimizationOptions,
) -> bool {
    matches!(geometry, FamilyGeometry::Components { regions } if regions.is_empty())
        && matches!(
            options.assignment_search,
            FamilyAssignmentSearch::Genetic(_) | FamilyAssignmentSearch::Custom
        )
}

/// Reject a group physical constraint in the nested common-design callbacks of a family call.
/// The group searches inherit the physical constraint of the family call.
fn validate_nested_constraint(execution: &FamilyExecution<'_>) -> Result<()> {
    if execution.common.common.constraint.is_some() {
        return Err(DesignOptError::InvalidInput(
            "set constraint_function on the family; common-design preparation inherits it".into(),
        ));
    }
    Ok(())
}

/// Return the result of a metaheuristic search on zero product variants: no candidate, no work, a complete
/// traversal, and the final status `EmptyFamily`. `started` is the start of the measured elapsed time.
/// The caller validated every input that needs no region; no model callback runs.
fn empty_family_result(
    options: &FamilyOptimizationOptions,
    started: Instant,
) -> FamilyOptimizationResult {
    let mut result = new_family_result(options);
    result.traversal_complete = true;
    result.final_status = Some(FamilyFinalStatus::EmptyFamily);
    result.diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    result
}

/// Check explicit assignments and prepared bounds, starts, and linear rows against `variants` products and
/// components of `width` coordinates. Explicit assignments require exhaustive traversal.
///
/// Prepared linear rows need finite coefficients and right-hand sides, one right-hand side per row, and one
/// column per packed coordinate (`width` times the number of groups). An empty family (`variants` zero)
/// skips the column check.
/// Every check runs before any solve or callback.
fn validate_assignment_inputs(
    assignments: Option<&[AssignmentScheme]>,
    options: &FamilyOptimizationOptions,
    prepared_assignments: &BTreeMap<AssignmentScheme, PreparedFamilyAssignment>,
    variants: usize,
    width: usize,
) -> Result<()> {
    if let Some(assignments) = assignments
        && (!matches!(
            options.assignment_search,
            FamilyAssignmentSearch::Exhaustive
        ) || assignments
            .iter()
            .any(|assignment| assignment.groups().len() != variants))
    {
        return Err(DesignOptError::InvalidInput(
            "explicit assignments require exhaustive traversal and matching product width".into(),
        ));
    }
    for (assignment, prepared) in prepared_assignments {
        let expected = width
            .checked_mul(assignment.number_of_groups())
            .ok_or_else(|| DesignOptError::InvalidInput("prepared width overflow".into()))?;
        if assignment.groups().len() != variants
            || prepared
                .bounds
                .as_ref()
                .is_some_and(|bounds| bounds.dimension() != expected)
            || prepared.initial_design.as_ref().is_some_and(|point| {
                point.len() != expected || point.iter().any(|value| !value.is_finite())
            })
        {
            return Err(DesignOptError::InvalidInput(
                "prepared assignment bounds and starts must have matching finite widths".into(),
            ));
        }
        let inequalities = prepared
            .linear_inequalities
            .as_ref()
            .map(|rows| (&rows.matrix, &rows.rhs));
        let equalities = prepared
            .linear_equalities
            .as_ref()
            .map(|rows| (&rows.matrix, &rows.rhs));
        if inequalities
            .into_iter()
            .chain(equalities)
            .any(|(matrix, rhs)| {
                !linear_rows_are_valid(matrix, rhs) || (variants > 0 && matrix.ncols() != expected)
            })
        {
            return Err(DesignOptError::InvalidInput(
                "prepared assignment linear rows need finite coefficients, one right-hand side per row, and one column per packed design coordinate".into(),
            ));
        }
    }
    Ok(())
}

/// Optimize the shared designs of one component type, without prepared inputs or caller solvers.
///
/// This is [`optimize_product_family_with_execution`] with an empty [`FamilyExecution`].
///
/// # Errors
///
/// The errors of [`optimize_product_family_with_execution`].
pub fn optimize_product_family<R: Rng>(
    geometry: FamilyGeometry<'_>,
    assignments: Option<&[AssignmentScheme]>,
    options: &FamilyOptimizationOptions,
    rng: &mut R,
    cost: impl FnMut(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<f64>,
    constraint: Option<&mut VariantConstraint<'_>>,
    cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<FamilyOptimizationResult> {
    optimize_product_family_with_execution(
        geometry,
        assignments,
        options,
        rng,
        cost,
        constraint,
        cancellation,
        &mut FamilyExecution::default(),
    )
}

/// Optimize the shared designs of one component type over its assignments.
///
/// The section [Family optimization](crate::family#family-optimization) describes the method. `cost`
/// receives the packed design and its canonical assignment. `constraint` returns the physical
/// inequalities of one group design. `assignments` gives an explicit list for the exhaustive search;
/// `None` requests every canonical assignment.
///
/// Each solved assignment runs one solve-and-verify step on its packed design. The solver starts from the
/// prepared or generated start and receives the raw inequality residuals as finite values, then the hard
/// linear rows of [`PreparedFamilyAssignment`] as residual columns. The checks then verify the start and
/// the proposal with the raw values, in the order of [`RejectionReason`]. The proposal replaces the start
/// only for a strictly lower cost. Without an accepted point, the entry is a search miss with cost `+inf`.
/// The linear rows never certify infeasibility, so they can turn an assignment into a search miss, never
/// into an infeasible one.
///
/// `options.assignment_streams` selects the generator of each solve: `rng` for all solves in traversal
/// order (the default), or one stream per requested entry. A `Genetic` or `Custom` search on component
/// geometry with zero regions returns the result with [`FamilyFinalStatus::EmptyFamily`], no candidate,
/// and no work, after the checks that need no region.
///
/// # Errors
///
/// `InvalidInput`, before any solve or callback, for invalid options, `options.workers` above one (the
/// callbacks are mutable; [`optimize_box_product_family_parallel`] takes thread-safe models), a
/// metaheuristic without the `Custom` search or the reverse, invalid geometry or variant-score inputs, a
/// constraint in `execution.common.common`, explicit assignments with a non-exhaustive search or another
/// width, and prepared inputs of the wrong width or with invalid linear rows. The exhaustive search and
/// box geometry need at least one product. Model and callback errors propagate.
#[allow(
    clippy::too_many_arguments,
    reason = "Geometry, traversal, numerical controls, generator, callbacks, and execution state are distinct inputs."
)]
pub fn optimize_product_family_with_execution<R: Rng>(
    geometry: FamilyGeometry<'_>,
    assignments: Option<&[AssignmentScheme]>,
    options: &FamilyOptimizationOptions,
    rng: &mut R,
    mut cost: impl FnMut(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<f64>,
    constraint: Option<&mut VariantConstraint<'_>>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
    execution: &mut FamilyExecution<'_>,
) -> Result<FamilyOptimizationResult> {
    options.validate()?;
    validate_metaheuristic_pairing(options, execution)?;
    if !options.workers.is_serial() {
        return Err(DesignOptError::InvalidInput(
            "workers above one need optimize_box_product_family_parallel, because these family callbacks are mutable and run on the calling thread only".into(),
        ));
    }
    validate_family_variant_scoring(&geometry, options, execution)?;
    if empty_metaheuristic_family(&geometry, options) {
        // Zero product variants: check the inputs that need no region, then return without model work.
        let started = Instant::now();
        validate_nested_constraint(execution)?;
        validate_assignment_inputs(assignments, options, &execution.prepared_assignments, 0, 0)?;
        return Ok(empty_family_result(options, started));
    }
    let (variants, width) = geometry.dimensions()?;
    validate_nested_constraint(execution)?;
    validate_assignment_inputs(
        assignments,
        options,
        &execution.prepared_assignments,
        variants,
        width,
    )?;
    // The lazy exhaustive stream yields each assignment once, so its solves never repeat. It keeps only
    // the summary of each conclusive answer, and the candidate list takes each solved candidate itself.
    // Explicit lists, the genetic search, and a custom outer search can repeat an assignment, so they
    // keep complete answers.
    let repeats_possible = assignments.is_some()
        || matches!(
            options.assignment_search,
            FamilyAssignmentSearch::Genetic(_) | FamilyAssignmentSearch::Custom
        );
    let mut answers = AssignmentAnswers::new(repeats_possible, options.reuse_search_misses);
    run_family_search(
        &geometry,
        variants,
        assignments,
        options,
        rng,
        &mut cost,
        &RefCell::new(constraint),
        &mut cancellation,
        execution,
        &mut answers,
    )
}

/// Run several genetic family searches of one component, and share their solved assignments.
///
/// Each run is the genetic search of [`optimize_product_family_with_execution`] with its own generator
/// from `generators`, its own `evaluation_budget`, its own subset memo, and its own result. One memo of
/// solved assignments, created by this call, serves every run. A run reuses the conclusive answers (and,
/// with `reuse_search_misses`, the search misses) of every earlier run. A reused answer counts as one cache
/// hit and no new solve work, and it still joins the `assignment_results` of the run that requests it.
/// `run_started` receives the zero-based run index before each run starts.
///
/// Returns one result per run, in run order. A cancelled run ends the call, so the list then ends with
/// that run. Component geometry with zero regions gives one empty-family result per run, without model
/// work; `run_started` still reports each run.
///
/// # Errors
///
/// `InvalidInput`, before any model work, when the search is not genetic, when `options.workers` is above
/// one, or when a solve is not repeatable. A repeatable solve draws no random number. The assignment solve
/// must use sequential quadratic programming or coordinate polling (`options.continuous.method`), or a
/// custom `execution.optimizer` that declares [`FamilyContinuousOptimizer::is_repeatable`]. With component
/// geometry and `common_design.check_score_optimization`, the group score search follows the same rule
/// with `common_design.search.method` and `execution.common.common.optimizer`. The other errors are those
/// of [`optimize_product_family_with_execution`].
///
/// # Notes
///
/// The caller's models (cost, constraints, scores, and finder) must be deterministic. A repeatable solve of
/// deterministic models then gives the same design and cost in every run, and draws nothing from the run
/// generator. A reused answer changes no draw and no cost, so the genetic decisions, the best designs, and
/// the costs are those of independent runs. A solve that draws breaks this: with
/// [`AssignmentStreams::Shared`], a reused answer shifts every later draw of the run, and with
/// [`AssignmentStreams::PerAssignment`], the answer depends on the entry position in the run that solved
/// it.
///
/// Later runs show fewer solves, more cache hits, fewer `subset_results`, and a smaller
/// `elapsed_seconds`, so their work records do not describe independent runs. Their subset memos can also
/// hold other certified infeasible subsets. An assignment with an empty group can then end as
/// `SearchMiss` in one form and `CertifiedInfeasible` in the other. Its cost is unavailable in both, so
/// the genetic decisions do not change, but its entry in `assignment_results` can differ.
#[allow(
    clippy::too_many_arguments,
    reason = "Geometry, numerical controls, generators, callbacks, execution state, and progress are distinct inputs."
)]
pub fn optimize_product_family_runs<R: Rng>(
    geometry: FamilyGeometry<'_>,
    options: &FamilyOptimizationOptions,
    generators: &mut [R],
    mut cost: impl FnMut(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<f64>,
    constraint: Option<&mut VariantConstraint<'_>>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
    execution: &mut FamilyExecution<'_>,
    mut run_started: Option<&mut dyn FnMut(usize)>,
) -> Result<Vec<FamilyOptimizationResult>> {
    options.validate()?;
    if !options.workers.is_serial() {
        return Err(DesignOptError::InvalidInput(
            "shared family runs run in order on the calling thread, so workers must be one".into(),
        ));
    }
    if !matches!(
        options.assignment_search,
        FamilyAssignmentSearch::Genetic(_)
    ) {
        return Err(DesignOptError::InvalidInput(
            "shared family runs need the genetic assignment search".into(),
        ));
    }
    validate_metaheuristic_pairing(options, execution)?;
    validate_repeatable_solves(&geometry, options, execution)?;
    validate_family_variant_scoring(&geometry, options, execution)?;
    if empty_metaheuristic_family(&geometry, options) {
        // Zero product variants: one empty result per run, without model work. The progress callback
        // still reports each run, and each run measures its own time after that report.
        validate_nested_constraint(execution)?;
        validate_assignment_inputs(None, options, &execution.prepared_assignments, 0, 0)?;
        let mut results = Vec::with_capacity(generators.len());
        for run in 0..generators.len() {
            if let Some(callback) = run_started.as_mut() {
                callback(run);
            }
            results.push(empty_family_result(options, Instant::now()));
        }
        return Ok(results);
    }
    let (variants, width) = geometry.dimensions()?;
    validate_nested_constraint(execution)?;
    validate_assignment_inputs(
        None,
        options,
        &execution.prepared_assignments,
        variants,
        width,
    )?;
    let physical = RefCell::new(constraint);
    // One memo of solved assignments for all runs. Each run starts with empty summaries.
    let mut answers = AssignmentAnswers::new(true, options.reuse_search_misses);
    let mut results = Vec::with_capacity(generators.len());
    for (run, rng) in generators.iter_mut().enumerate() {
        if let Some(callback) = run_started.as_mut() {
            callback(run);
        }
        answers.start_run(run);
        let result = run_family_search(
            &geometry,
            variants,
            None,
            options,
            rng,
            &mut cost,
            &physical,
            &mut cancellation,
            execution,
            &mut answers,
        )?;
        let cancelled = result.termination == FamilyTermination::Cancelled;
        results.push(result);
        if cancelled {
            break;
        }
    }
    Ok(results)
}

/// Return an input error unless every solve of shared family runs is repeatable.
///
/// The input error names the first solver role that can draw a random number. A role is repeatable when its
/// custom optimizer declares `FamilyContinuousOptimizer::is_repeatable`, or, without a custom optimizer,
/// when its built-in method is not differential evolution. Sequential quadratic
/// programming and coordinate polling draw nothing. The group score search is a role only with component
/// geometry and `check_score_optimization`, because box geometry and the other group-search steps draw nothing.
fn validate_repeatable_solves(
    geometry: &FamilyGeometry<'_>,
    options: &FamilyOptimizationOptions,
    execution: &FamilyExecution<'_>,
) -> Result<()> {
    let check = |role: &str,
                 method: ContinuousSearchMethod,
                 optimizer: Option<&dyn FamilyContinuousOptimizer>|
     -> Result<()> {
        match optimizer {
            Some(optimizer) if !optimizer.is_repeatable() => {
                Err(DesignOptError::InvalidInput(format!(
                    "shared family runs need repeatable solves; the custom optimizer of the {role} does not declare FamilyContinuousOptimizer::is_repeatable"
                )))
            }
            None if method == ContinuousSearchMethod::DifferentialEvolution => {
                Err(DesignOptError::InvalidInput(format!(
                    "shared family runs need repeatable solves; differential evolution draws random numbers, so select sequential quadratic programming or coordinate polling for the {role}"
                )))
            }
            _ => Ok(()),
        }
    };
    check(
        "assignment solve",
        options.continuous.method,
        execution.optimizer.as_deref(),
    )?;
    if matches!(geometry, FamilyGeometry::Components { .. })
        && options.common_design.check_score_optimization
    {
        check(
            "group score search",
            options.common_design.search.method,
            execution.common.common.optimizer.as_deref(),
        )?;
    }
    Ok(())
}

/// Run one family search with the stored answers `answers`, and return its result.
///
/// The caller validated the inputs; `variants` is the product count of `geometry`. The search requests
/// assignments in the order of `options.assignment_search` (or the explicit `assignments`), serves each
/// request from `answers` or a new solve, and keeps the cheapest verified candidate. The summaries of the
/// result are those of the current run of `answers`.
#[allow(
    clippy::too_many_arguments,
    reason = "Geometry, traversal, numerical controls, generator, callbacks, execution state, and answers are distinct inputs."
)]
fn run_family_search<R: Rng>(
    geometry: &FamilyGeometry<'_>,
    variants: usize,
    assignments: Option<&[AssignmentScheme]>,
    options: &FamilyOptimizationOptions,
    rng: &mut R,
    cost: &mut dyn FnMut(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<f64>,
    physical: &RefCell<Option<&mut VariantConstraint<'_>>>,
    cancellation: &mut Option<&mut dyn FnMut() -> bool>,
    execution: &mut FamilyExecution<'_>,
    answers: &mut AssignmentAnswers,
) -> Result<FamilyOptimizationResult> {
    let started = Instant::now();
    let mut result = new_family_result(options);
    let mut memo = SearchMemo::default();
    let mut candidates = options.retain_candidates.then(Vec::new);
    // Evidence of the final status: the processed entries that were certified or finder infeasible
    // (genetic rule), and the outcome of the last evaluation of each assignment (custom rule).
    let mut certified_entries = 0_usize;
    let mut finder_entries = 0_usize;
    let mut last_outcomes = matches!(options.assignment_search, FamilyAssignmentSearch::Custom)
        .then(BTreeMap::<AssignmentScheme, SearchOutcome>::new);
    // The request closure below borrows `execution` for the solves, so the outer search leaves it first.
    // It returns to `execution` before this function returns.
    let mut metaheuristic = execution.metaheuristic.take();
    let mut evaluate = |assignment: &AssignmentScheme,
                        rng: &mut R|
     -> Result<Option<FamilyOptimizationCandidate>> {
        if result.termination != FamilyTermination::Complete {
            return Ok(None);
        }
        if cancellation.as_mut().is_some_and(|callback| callback()) {
            result.termination = FamilyTermination::Cancelled;
            return Ok(None);
        }
        if options
            .evaluation_budget
            .is_some_and(|limit| result.processed_assignments >= limit)
        {
            result.termination = FamilyTermination::AssignmentLimit;
            return Ok(None);
        }
        let position = result.processed_assignments;
        add_count(&mut result.processed_assignments, 1)?;
        let candidate = if let Some(reused) = answers.reuse(assignment) {
            reused
        } else {
            // The shared generator serves the solves in traversal order. A per-assignment stream
            // depends on the position of the entry only.
            let mut entry_stream;
            let solve_rng: &mut dyn RngCore = match options.assignment_streams {
                AssignmentStreams::Shared => rng,
                AssignmentStreams::PerAssignment { seed } => {
                    entry_stream = item_stream(seed, position as u64);
                    &mut entry_stream
                }
            };
            let candidate = solve_assignment(
                geometry,
                assignment,
                options,
                &mut &mut *solve_rng,
                &mut *cost,
                physical,
                &mut *cancellation,
                &mut memo,
                execution,
            )?;
            answers.store(assignment, &candidate);
            candidate
        };
        account_entry(&mut result, &candidate)?;
        match candidate.outcome {
            SearchOutcome::CertifiedInfeasible => add_count(&mut certified_entries, 1)?,
            SearchOutcome::FinderInfeasible => add_count(&mut finder_entries, 1)?,
            SearchOutcome::Feasible | SearchOutcome::SearchMiss => {}
        }
        if let Some(outcomes) = last_outcomes.as_mut() {
            outcomes.insert(assignment.clone(), candidate.outcome);
        }
        Ok(Some(candidate))
    };
    // Each arm returns the selection of the custom outer search: its decoded assignment and output text.
    let selection: Result<Option<(AssignmentScheme, Option<String>)>> = match &options
        .assignment_search
    {
        FamilyAssignmentSearch::Exhaustive => {
            let stream: Box<dyn Iterator<Item = AssignmentScheme> + '_> = assignments.map_or_else(
                || {
                    Box::new(AssignmentIter::new(variants, AssignmentOrder::ByGroups))
                        as Box<dyn Iterator<Item = AssignmentScheme>>
                },
                |rows| Box::new(rows.iter().cloned()),
            );
            for assignment in stream {
                let Some(candidate) = evaluate(&assignment, rng)? else {
                    break;
                };
                if let Some(records) = candidates.as_mut() {
                    records.push(candidate);
                }
            }
            result.traversal_complete = result.termination == FamilyTermination::Complete;
            Ok(None)
        }
        FamilyAssignmentSearch::Genetic(genetic) => {
            let mut population = Vec::new();
            for index in 0..genetic.population_size {
                let assignment = if index == 0 {
                    AssignmentScheme::canonicalize(&vec![0; variants])
                } else if index == 1 {
                    AssignmentScheme::canonicalize(&(0..variants).collect::<Vec<_>>())
                } else {
                    AssignmentScheme::canonicalize(
                        &(0..variants)
                            .map(|_| rng.random_range(0..variants))
                            .collect::<Vec<_>>(),
                    )
                };
                let Some(candidate) = evaluate(&assignment, rng)? else {
                    break;
                };
                if let Some(records) = candidates.as_mut() {
                    records.push(candidate.clone());
                }
                population.push(candidate);
            }
            if population.len() == genetic.population_size {
                let lowest = |population: &[FamilyOptimizationCandidate]| {
                    population
                        .iter()
                        .map(candidate_cost)
                        .fold(f64::INFINITY, f64::min)
                };
                let mutation = genetic
                    .mutation_probability
                    .unwrap_or(1.0 / variants as f64);
                let mut best_cost = lowest(&population);
                let mut stalled = 0usize;
                'generations: for _ in 0..genetic.generations {
                    population.sort_by(|a, b| {
                        candidate_cost(a)
                            .total_cmp(&candidate_cost(b))
                            .then_with(|| a.assignment.cmp(&b.assignment))
                    });
                    let mut next: Vec<_> = population[..genetic.elite_count].to_vec();
                    while next.len() < genetic.population_size {
                        let tournament = |rng: &mut R| {
                            (0..genetic.tournament_size)
                                .map(|_| rng.random_range(0..population.len()))
                                .min_by(|&a, &b| {
                                    candidate_cost(&population[a])
                                        .total_cmp(&candidate_cost(&population[b]))
                                })
                                .expect("positive tournament size")
                        };
                        let first = &population[tournament(rng)].assignment.groups;
                        let second = &population[tournament(rng)].assignment.groups;
                        // Each parent pair gives two children, so uniform crossover loses no parent entry.
                        let mut children = [first.clone(), second.clone()];
                        if rng.random::<f64>() < genetic.crossover_fraction {
                            for position in 0..variants {
                                if rng.random::<bool>() {
                                    children[0][position] = second[position];
                                    children[1][position] = first[position];
                                }
                            }
                        }
                        for mut labels in children {
                            if next.len() >= genetic.population_size {
                                break;
                            }
                            for label in &mut labels {
                                if rng.random::<f64>() < mutation {
                                    *label = rng.random_range(0..variants);
                                }
                            }
                            let assignment = AssignmentScheme::canonicalize(&labels);
                            let Some(candidate) = evaluate(&assignment, rng)? else {
                                break 'generations;
                            };
                            if let Some(records) = candidates.as_mut() {
                                records.push(candidate.clone());
                            }
                            next.push(candidate);
                        }
                    }
                    population = next;
                    // The stall test runs after each generation. Any improvement updates the best cost.
                    // Only an improvement above the tolerance resets the stall count.
                    let generation_best = lowest(&population);
                    let improvement = best_cost - generation_best;
                    best_cost = best_cost.min(generation_best);
                    if improvement > genetic.function_tolerance {
                        stalled = 0;
                    } else {
                        stalled += 1;
                    }
                    if genetic
                        .stall_generations
                        .is_some_and(|limit| stalled >= limit)
                    {
                        break;
                    }
                }
            }
            Ok(None)
        }
        FamilyAssignmentSearch::Custom => {
            // Product 0 has the fixed label 0; product p (zero-based) has the labels 0..=p.
            let lower = vec![0; variants.saturating_sub(1)];
            let upper: Vec<usize> = (1..variants).collect();
            let mut first_error: Option<DesignOptError> = None;
            let searched = match metaheuristic.as_mut() {
                None => Err(DesignOptError::InvalidInput(
                    "assignment_search custom needs FamilyExecution::metaheuristic".into(),
                )),
                Some(search) => {
                    let mut objective = |labels: &[usize]| -> Result<f64> {
                        if let Some(error) = &first_error {
                            return Err(error.clone());
                        }
                        let requested = assignment_from_labels(labels, variants, &upper)
                            .and_then(|assignment| evaluate(&assignment, &mut *rng));
                        match requested {
                            Ok(Some(candidate)) => {
                                let value = candidate_cost(&candidate);
                                if let Some(records) = candidates.as_mut() {
                                    records.push(candidate);
                                }
                                Ok(value)
                            }
                            // A budget or cancellation stop: no work, and no cost.
                            Ok(None) => Ok(f64::INFINITY),
                            Err(error) => {
                                first_error = Some(error.clone());
                                Err(error)
                            }
                        }
                    };
                    search.search(&mut objective, &lower, &upper)
                }
            };
            // The first objective error is the result of the call, also when the search ignored it.
            match (first_error, searched) {
                (Some(error), _) | (None, Err(error)) => Err(error),
                (None, Ok(outer)) => {
                    assignment_from_labels(&outer.assignment_values, variants, &upper).and_then(
                        |assignment| {
                            // The selected assignment is requested once more; a stopped call does no work here.
                            if let Some(candidate) = evaluate(&assignment, &mut *rng)?
                                && let Some(records) = candidates.as_mut()
                            {
                                records.push(candidate);
                            }
                            Ok(Some((assignment, outer.output)))
                        },
                    )
                }
            }
        }
    };
    execution.metaheuristic = metaheuristic;
    if let Some((assignment, output)) = selection? {
        result.selected_assignment = Some(assignment);
        result.metaheuristic_output = output;
    }
    // See `FamilyFinalStatus` for the rules.
    result.final_status = match &options.assignment_search {
        FamilyAssignmentSearch::Exhaustive => None,
        FamilyAssignmentSearch::Genetic(_) => Some(if result.best.is_some() {
            FamilyFinalStatus::Feasible
        } else if result.processed_assignments > 0
            && certified_entries == result.processed_assignments
        {
            FamilyFinalStatus::CertifiedInfeasible
        } else if finder_entries > 0
            && certified_entries + finder_entries == result.processed_assignments
        {
            FamilyFinalStatus::FinderInfeasible
        } else {
            FamilyFinalStatus::SearchMiss
        }),
        FamilyAssignmentSearch::Custom => Some(
            result
                .selected_assignment
                .as_ref()
                .and_then(|assignment| last_outcomes.as_ref()?.get(assignment).copied())
                .map_or(
                    FamilyFinalStatus::SearchMiss,
                    FamilyFinalStatus::from_outcome,
                ),
        ),
    };
    result.stop_reason = stop_reason(result.termination);
    result.candidates = candidates;
    result.subset_results = memo.results();
    result.assignment_results = std::mem::take(&mut answers.results);
    result.diagnostics.cache_entries =
        result.subset_results.len() + result.assignment_results.len();
    result.diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Exhaustive results for independent box component types.
#[derive(Debug, Clone, Serialize)]
pub struct BoxExhaustiveResult {
    /// One result per component type, in the order of the `components` input.
    pub components: Vec<FamilyOptimizationResult>,
}

/// Optimize the box families of several independent component types under one shared budget.
///
/// `components[c]` lists the design coordinates of component type `c`, and `executions[c]` gives its
/// prepared bounds and starts. `assignments`, when given, holds one explicit list per component type.
/// The component types run in order with the exhaustive search of
/// [`optimize_product_family_with_execution`]. `options.evaluation_budget` counts the requested entries
/// of all component types. After a stop, every later component type gets an empty, incomplete result with
/// the same termination.
///
/// # Errors
///
/// `InvalidInput` for invalid boxes or coordinates, a search other than exhaustive, `executions` or
/// `assignments` of another length than `components`, and a variant-score rule, weights, or scorer (box
/// geometry builds no coverage column), also for an empty component list. These checks cover every
/// execution before any model work. The other errors are those of
/// [`optimize_product_family_with_execution`], raised when the loop reaches the component type.
#[allow(
    clippy::too_many_arguments,
    reason = "Box geometry, component traversal, numerical controls, callbacks, and per-component execution remain explicit."
)]
pub fn optimize_box_product_family_exhaustive<R: Rng>(
    boxes: &[DesignBox],
    components: &[Vec<usize>],
    assignments: Option<&[Vec<AssignmentScheme>]>,
    options: &FamilyOptimizationOptions,
    rng: &mut R,
    mut cost: impl FnMut(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<f64>,
    mut constraint: Option<&mut VariantConstraint<'_>>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
    executions: &mut [FamilyExecution<'_>],
) -> Result<BoxExhaustiveResult> {
    validate_components(components, validate_boxes(boxes)?)?;
    options.validate()?;
    if !matches!(
        options.assignment_search,
        FamilyAssignmentSearch::Exhaustive
    ) || executions.len() != components.len()
        || assignments.is_some_and(|rows| rows.len() != components.len())
    {
        return Err(DesignOptError::InvalidInput(
            "box exhaustive component inputs must align and use exhaustive traversal".into(),
        ));
    }
    // A later component is solved only after the earlier ones, or not at all after a stop, so every
    // execution is checked here, before any model work.
    for (execution, coordinates) in executions.iter().zip(components) {
        validate_metaheuristic_pairing(options, execution)?;
        validate_family_variant_scoring(
            &FamilyGeometry::Boxes { boxes, coordinates },
            options,
            execution,
        )?;
    }
    // An empty component list has no execution, so the loop above does not see the options. Box geometry
    // builds no coverage column, so a variant score is unused there too.
    if options.custom_variant_score() {
        return Err(DesignOptError::InvalidInput(
            "variant scoring requires component geometry".into(),
        ));
    }
    let mut completed = Vec::new();
    let mut processed = 0;
    let mut objective_evaluations = 0;
    let mut classification_cells = 0;
    let mut stopped = FamilyTermination::Complete;
    for (i, coordinates) in components.iter().enumerate() {
        let mut current = options.clone();
        current.evaluation_budget = options
            .evaluation_budget
            .map(|limit| limit.saturating_sub(processed));
        let mut result = if stopped == FamilyTermination::Complete {
            optimize_product_family_with_execution(
                FamilyGeometry::Boxes { boxes, coordinates },
                assignments.map(|rows| rows[i].as_slice()),
                &current,
                rng,
                &mut cost,
                constraint
                    .as_mut()
                    .map(|callback| &mut **callback as &mut VariantConstraint<'_>),
                cancellation
                    .as_mut()
                    .map(|callback| &mut **callback as &mut dyn FnMut() -> bool),
                &mut executions[i],
            )?
        } else {
            FamilyOptimizationResult {
                best: None,
                candidates: options.retain_candidates.then(Vec::new),
                traversal_complete: false,
                assignment_search: FamilyAssignmentSearch::Exhaustive,
                termination: stopped,
                stop_reason: stop_reason(stopped),
                processed_assignments: 0,
                diagnostics: FamilyDiagnostics::default(),
                subset_results: Vec::new(),
                assignment_results: Vec::new(),
                selected_assignment: None,
                metaheuristic_output: None,
                final_status: None,
            }
        };
        add_count(&mut processed, result.processed_assignments)?;
        add_count(
            &mut objective_evaluations,
            result.diagnostics.objective_evaluations,
        )?;
        add_count(
            &mut classification_cells,
            result.diagnostics.classification_cells,
        )?;
        if !result.traversal_complete {
            stopped = result.termination;
        }
        result.stop_reason = stop_reason(result.termination);
        completed.push(result);
    }
    Ok(BoxExhaustiveResult {
        components: completed,
    })
}
