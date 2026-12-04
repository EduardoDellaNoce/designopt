//! Solve the assignments of one box-family component on several threads.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use designopt_core::parallel::map_ordered;

/// Thread-safe cost on the packed family design and its canonical assignment.
pub type ParallelFamilyCost<'a> =
    dyn Fn(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<f64> + Sync + 'a;
/// Thread-safe inequality-only physical callback on one component design.
pub type ParallelVariantConstraint<'a> =
    dyn Fn(ArrayView1<'_, f64>) -> Result<Vec<f64>> + Sync + 'a;
/// Thread-safe physical residuals on the complete family design and its assignment.
pub type ParallelFamilyConstraint<'a> =
    dyn Fn(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<FamilyConstraints> + Sync + 'a;
/// Thread-safe factory of custom continuous optimizers. Each assignment solve receives a new optimizer.
pub type FamilyOptimizerFactory<'a> = dyn Fn() -> Box<dyn FamilyContinuousOptimizer> + Sync + 'a;

/// Thread-safe collaborators of [`optimize_box_product_family_parallel`], in the roles of [`FamilyExecution`].
#[derive(Default)]
pub struct ParallelFamilyExecution<'a> {
    /// Optional prepared bounds and start of each assignment, as in [`FamilyExecution`].
    pub prepared_assignments: BTreeMap<AssignmentScheme, PreparedFamilyAssignment>,
    /// Factory of the custom continuous optimizer. Each solve calls it once and uses a new optimizer,
    /// so the factory must give equivalent optimizers. `None` uses the built-in method of `options.continuous`.
    pub optimizer: Option<&'a FamilyOptimizerFactory<'a>>,
    /// Whole-family residuals on the packed vector and assignment, after the group inequalities.
    pub family_constraint: Option<&'a ParallelFamilyConstraint<'a>>,
}

/// Requested entries that the traversal reads from the assignment stream at a time.
/// The chunk bounds the memory of solved candidates that wait for their bookkeeping. It changes no result.
const CHUNK_ENTRIES: usize = 1024;

/// Optimize one box-family component with thread-safe models on up to `options.workers` threads.
///
/// This is the exhaustive search of [`optimize_product_family_with_execution`] with
/// [`FamilyGeometry::Boxes`], with thread-safe models (`Fn + Sync`) and without cancellation.
/// `assignments`, when given, is the explicit list; `None` requests every canonical assignment. The
/// continuous solves of distinct assignments run at the same time. With deterministic models, the result
/// equals that of the serial function for any worker count. Elapsed times can differ.
///
/// # Errors
///
/// - `InvalidInput` for invalid options, a search other than exhaustive, or a variant-score rule or
///   weights.
/// - `InvalidInput` with [`AssignmentStreams::Shared`] when a solve draws random numbers: differential
///   evolution or a custom optimizer. This function has no shared generator, so select
///   [`AssignmentStreams::PerAssignment`] for them. Both checks apply for every worker count.
/// - `InvalidInput` for invalid boxes, coordinates, explicit assignments, or prepared inputs.
/// - The first model or solve error in traversal order, for every worker count.
///
/// # Notes
///
/// In box geometry, one assignment solve reads only the product boxes, its own assignment, the options, its
/// own generator, and the models. The group bounds come from exact box intersections, so no solve reads
/// the answer of another solve. The function reads the assignment stream in chunks and solves the first
/// request of every admitted assignment of a chunk on the worker threads. It then records the entries of
/// the chunk in traversal order on the calling thread, with the budget, the reuse of repeated
/// assignments, and the best candidate of the serial traversal. A failed solve is kept, and its error
/// applies only when the traversal reaches its entry. The other solves of the chunk still run, and the
/// call drops their results.
///
/// The equality with the serial function needs deterministic models, because a solve can run before the
/// solves of earlier entries, and a repeated search miss can be solved again. It also needs optimizers
/// without state between solves: each solve receives a new optimizer from the factory, and the serial
/// function reuses one optimizer. Component geometry is not supported, because its group searches share
/// a call-local memo and a generator, and its regions hold single-thread caches.
pub fn optimize_box_product_family_parallel(
    boxes: &[DesignBox],
    coordinates: &[usize],
    assignments: Option<&[AssignmentScheme]>,
    options: &FamilyOptimizationOptions,
    cost: &ParallelFamilyCost<'_>,
    constraint: Option<&ParallelVariantConstraint<'_>>,
    execution: &ParallelFamilyExecution<'_>,
) -> Result<FamilyOptimizationResult> {
    options.validate()?;
    if !matches!(
        options.assignment_search,
        FamilyAssignmentSearch::Exhaustive
    ) {
        return Err(DesignOptError::InvalidInput(
            "the parallel box-family search supports exhaustive traversal only".into(),
        ));
    }
    // Box geometry tests membership directly and builds no coverage column, so a variant score is unused.
    if options.custom_variant_score() {
        return Err(DesignOptError::InvalidInput(
            "variant scoring requires component geometry".into(),
        ));
    }
    if options.assignment_streams == AssignmentStreams::Shared && solves_draw(options, execution) {
        return Err(DesignOptError::InvalidInput(
            "the parallel box-family search has no shared generator; with differential evolution or a custom optimizer, set assignment_streams to per-assignment".into(),
        ));
    }
    let (variants, width) = FamilyGeometry::Boxes { boxes, coordinates }.dimensions()?;
    validate_assignment_inputs(
        assignments,
        options,
        &execution.prepared_assignments,
        variants,
        width,
    )?;
    let started = Instant::now();
    let mut result = new_family_result(options);
    // Only an explicit list can repeat an assignment; the lazy stream yields each assignment once.
    let mut answers = AssignmentAnswers::new(assignments.is_some(), options.reuse_search_misses);
    let mut candidates = options.retain_candidates.then(Vec::new);
    let mut stream: Box<dyn Iterator<Item = AssignmentScheme> + '_> = match assignments {
        Some(rows) => Box::new(rows.iter().cloned()),
        None => Box::new(AssignmentIter::new(variants, AssignmentOrder::ByGroups)),
    };
    'traversal: loop {
        let chunk: Vec<AssignmentScheme> = stream.by_ref().take(CHUNK_ENTRIES).collect();
        if chunk.is_empty() {
            break;
        }
        // The budget admits a fixed prefix of the traversal, so the admitted entries are known now.
        let admitted = options.evaluation_budget.map_or(chunk.len(), |limit| {
            limit
                .saturating_sub(result.processed_assignments)
                .min(chunk.len())
        });
        // Solve the first request of each admitted assignment that no earlier entry answered.
        let mut first_requests = BTreeSet::new();
        let requests: Vec<(usize, &AssignmentScheme)> = chunk[..admitted]
            .iter()
            .enumerate()
            .filter(|(_, assignment)| {
                !answers.answered(assignment) && first_requests.insert(*assignment)
            })
            .map(|(offset, assignment)| (result.processed_assignments + offset, assignment))
            .collect();
        // Each solve reads only shared, immutable inputs and its own generator, so the solves are
        // independent and can run in any order. A failed solve stays a stored result: an entry
        // between two requests, such as a new solve of a repeated search miss, can fail first.
        let solved = map_ordered(options.workers, &requests, |_, &(position, assignment)| {
            solve_box_assignment(
                boxes,
                coordinates,
                assignment,
                position,
                options,
                cost,
                constraint,
                execution,
            )
        });
        let mut solved: BTreeMap<usize, Result<FamilyOptimizationCandidate>> = requests
            .iter()
            .map(|(position, _)| *position)
            .zip(solved)
            .collect();
        // Record the entries in traversal order with the bookkeeping of the serial traversal.
        for assignment in &chunk {
            if options
                .evaluation_budget
                .is_some_and(|limit| result.processed_assignments >= limit)
            {
                result.termination = FamilyTermination::AssignmentLimit;
                break 'traversal;
            }
            let position = result.processed_assignments;
            add_count(&mut result.processed_assignments, 1)?;
            let candidate = if let Some(reused) = answers.reuse(assignment) {
                reused
            } else {
                // A stored error applies only now, at its entry, so the first failing entry wins.
                // A repeat of a search miss that is not reused is solved again, as in the serial traversal.
                let candidate = match solved.remove(&position) {
                    Some(solved) => solved?,
                    None => solve_box_assignment(
                        boxes,
                        coordinates,
                        assignment,
                        position,
                        options,
                        cost,
                        constraint,
                        execution,
                    )?,
                };
                answers.store(assignment, &candidate);
                candidate
            };
            account_entry(&mut result, &candidate)?;
            if let Some(records) = candidates.as_mut() {
                records.push(candidate);
            }
        }
    }
    result.traversal_complete = result.termination == FamilyTermination::Complete;
    result.stop_reason = stop_reason(result.termination);
    result.candidates = candidates;
    // Box geometry runs no group search, so `subset_results` stays empty.
    result.assignment_results = answers.results;
    result.diagnostics.cache_entries =
        result.subset_results.len() + result.assignment_results.len();
    result.diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Return true when an assignment solve can draw random numbers.
/// A custom optimizer receives a generator, and differential evolution draws from it.
fn solves_draw(
    options: &FamilyOptimizationOptions,
    execution: &ParallelFamilyExecution<'_>,
) -> bool {
    execution.optimizer.is_some()
        || match options.continuous.method {
            ContinuousSearchMethod::SequentialQuadraticProgramming
            | ContinuousSearchMethod::CoordinatePoll => false,
            ContinuousSearchMethod::DifferentialEvolution => true,
        }
}

/// Solve one box-family assignment with thread-safe models and a private generator.
///
/// `position` is the zero-based entry of the assignment. The function wraps the models in the mutable forms
/// that `solve_assignment` takes. It creates a new optimizer and an empty group-search memo, which box
/// geometry does not use, and it solves with no cancellation. So the solve reads no state of any other solve.
#[allow(
    clippy::too_many_arguments,
    reason = "Geometry, entry, controls, and the three model roles are distinct inputs of one solve."
)]
fn solve_box_assignment(
    boxes: &[DesignBox],
    coordinates: &[usize],
    assignment: &AssignmentScheme,
    position: usize,
    options: &FamilyOptimizationOptions,
    cost: &ParallelFamilyCost<'_>,
    constraint: Option<&ParallelVariantConstraint<'_>>,
    execution: &ParallelFamilyExecution<'_>,
) -> Result<FamilyOptimizationCandidate> {
    // A per-assignment stream depends on the entry position only. With the shared choice, the entry
    // checks admit only solves that draw nothing, so this generator is never drawn from.
    let mut rng = match options.assignment_streams {
        AssignmentStreams::PerAssignment { seed } => item_stream(seed, position as u64),
        AssignmentStreams::Shared => item_stream(0, 0),
    };
    let mut cost =
        |point: ArrayView1<'_, f64>, assignment: &AssignmentScheme| cost(point, assignment);
    let mut variant = constraint.map(|callback| move |point: ArrayView1<'_, f64>| callback(point));
    let physical = RefCell::new(
        variant
            .as_mut()
            .map(|callback| callback as &mut VariantConstraint<'_>),
    );
    let mut whole = execution.family_constraint.map(|callback| {
        move |point: ArrayView1<'_, f64>, assignment: &AssignmentScheme| callback(point, assignment)
    });
    let mut optimizer = execution.optimizer.map(|factory| factory());
    let mut local = FamilyExecution {
        prepared_assignments: execution
            .prepared_assignments
            .get(assignment)
            .map(|prepared| BTreeMap::from([(assignment.clone(), prepared.clone())]))
            .unwrap_or_default(),
        optimizer: optimizer
            .as_mut()
            .map(|optimizer| &mut **optimizer as &mut dyn FamilyContinuousOptimizer),
        common: GroupingExecution::default(),
        family_constraint: whole
            .as_mut()
            .map(|callback| callback as &mut CompleteFamilyConstraint<'_>),
        metaheuristic: None,
    };
    solve_assignment(
        &FamilyGeometry::Boxes { boxes, coordinates },
        assignment,
        options,
        &mut rng,
        &mut cost,
        &physical,
        &mut None,
        &mut SearchMemo::default(),
        &mut local,
    )
}
