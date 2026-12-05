//! Native family options and operation handlers.

use super::components::prepared_regions;
use super::family_execution::{HostMetaheuristic, HostOptimizer, prepared_assignments};
use super::shared::*;
use crate::ops::evidence::{array_value, to_value};
use crate::*;
use designopt_core::DesignBox;
use designopt_regions::CandidateRegion;
use designopt_sso::family::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Read assignment_order inputs with strict typed values and unchanged native defaults.
fn assignment_order(name: &str) -> BridgeResult<AssignmentOrder> {
    match designopt_core::choice!(name, ["by-groups", "restricted-growth"]) {
        Some("by-groups") => Ok(AssignmentOrder::ByGroups),
        Some("restricted-growth") => Ok(AssignmentOrder::RestrictedGrowth),
        _ => Err(BridgeError::invalid(
            "order must be by-groups or restricted-growth",
        )),
    }
}

/// Canonical names of `continuous search method`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const CONTINUOUS_SEARCH_METHOD_NAMES: &[&str] = &[
    "sequential-quadratic-programming",
    "differential-evolution",
    "coordinate-poll",
];

/// Read continuous_options inputs with strict typed values and unchanged native defaults.
fn continuous_options(dictionary: Option<&Value>) -> BridgeResult<ContinuousSearchOptions> {
    let mut options = ContinuousSearchOptions {
        method: ContinuousSearchMethod::SequentialQuadraticProgramming,
        ..Default::default()
    };
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "method" => {
                    options.method = match designopt_core::choice!(
                        value.as_text()?,
                        CONTINUOUS_SEARCH_METHOD_NAMES
                    ) {
                        Some("sequential-quadratic-programming") => {
                            ContinuousSearchMethod::SequentialQuadraticProgramming
                        }
                        Some("differential-evolution") => {
                            ContinuousSearchMethod::DifferentialEvolution
                        }
                        Some("coordinate-poll") => ContinuousSearchMethod::CoordinatePoll,
                        _ => {
                            return Err(BridgeError::invalid(
                                designopt_core::choice_names::unknown_choice(
                                    "continuous search method",
                                    value.as_text()?,
                                    CONTINUOUS_SEARCH_METHOD_NAMES,
                                ),
                            ));
                        }
                    }
                }
                "maximum_iterations" => options.maximum_iterations = read(value)?,
                "maximum_evaluations" => options.maximum_evaluations = read(value)?,
                "population_per_dimension" => options.population_per_dimension = read(value)?,
                "mutation_factor" => options.mutation_factor = read(value)?,
                "crossover_probability" => options.crossover_probability = read(value)?,
                "initial_step" => options.initial_step = read(value)?,
                "minimum_step" => options.minimum_step = read(value)?,
                "step_contraction" => options.step_contraction = read(value)?,
                "stop_when_feasible" => options.stop_when_feasible = read(value)?,
                "retain_history" => options.retain_history = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown continuous_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read optional linear rows `{matrix, rhs}`: `matrix * x <= rhs` or `matrix * x = rhs`.
///
/// Input: the value of the option key `name`. None gives None (no rows). A record holds `matrix`, a real
/// matrix with one row per inequality or equality and one column per design coordinate, and `rhs`, a real
/// vector with one right-hand side per row. Output: the copied matrix and right-hand sides. The native
/// options check finiteness, the row count, and the column count before any search.
/// Errors: `InvalidInput("<name> needs matrix")` or `"<name> needs rhs"` for a missing or None field, and
/// the kind errors of a value that is not a real matrix or vector.
pub(super) fn linear_rows(
    value: &Value,
    name: &str,
) -> BridgeResult<Option<(Array2<f64>, Array1<f64>)>> {
    if matches!(value, Value::None) {
        return Ok(None);
    }
    let field = |key: &str| {
        setting(Some(value), key)?
            .ok_or_else(|| BridgeError::invalid(format!("{name} needs {key}")))
    };
    Ok(Some((read(field("matrix")?)?, vector(field("rhs")?)?)))
}

/// Read common_options inputs with strict typed values and unchanged native defaults.
///
/// `physical_linear_inequalities` describe the physical constraint for the linear program only.
/// `linear_inequalities` and `linear_equalities` are hard requirements of every witness within
/// `feasibility_tolerance` (see `linear_rows` for the record form).
fn common_options(dictionary: Option<&Value>) -> BridgeResult<CommonDesignOptions> {
    let mut options = CommonDesignOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "known_designs" => {
                    options.known_designs = value
                        .as_list()?
                        .iter()
                        .map(vector)
                        .collect::<BridgeResult<Vec<_>>>()?
                }
                "initial_design" => {
                    options.initial_design = if matches!(value, Value::None) {
                        None
                    } else {
                        Some(vector(value)?)
                    }
                }
                "stop_when_existing_feasible" => options.stop_when_existing_feasible = read(value)?,
                "check_score_optimization" => options.check_score_optimization = read(value)?,
                "existing_sample_ranking" => options.existing_sample_ranking = ranking(value)?,
                "score_function"
                | "membership_residual_function"
                | "membership_residual_options"
                | "score_optimizer"
                | "score_optimizer_options" => {}
                "check_existing_samples" => options.check_existing_samples = read(value)?,
                "use_variant_score" => options.use_variant_score = read(value)?,
                "variant_score_policy" => {
                    options.variant_score_policy = super::sso::scoring_from_value(value)?
                }
                "variant_score_weights" => options.variant_score_weights = scalar_vector(value)?,
                "feasibility_tolerance" => options.feasibility_tolerance = read(value)?,
                "search" => options.search = continuous_options(Some(value))?,
                "check_with_linear_program" => options.check_with_linear_program = read(value)?,
                "physical_linear_inequalities" => {
                    options.physical_linear_inequalities =
                        linear_rows(value, "physical_linear_inequalities")?
                            .map(|(matrix, rhs)| LinearInequalities { matrix, rhs })
                }
                "linear_inequalities" => {
                    options.linear_inequalities = linear_rows(value, "linear_inequalities")?
                        .map(|(matrix, rhs)| LinearInequalities { matrix, rhs })
                }
                "linear_equalities" => {
                    options.linear_equalities = linear_rows(value, "linear_equalities")?
                        .map(|(matrix, rhs)| LinearEqualities { matrix, rhs })
                }
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown common_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read grouping_options inputs with strict typed values and unchanged native defaults.
fn grouping_options(dictionary: Option<&Value>) -> BridgeResult<GroupingOptions> {
    let mut options = GroupingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "evaluation_budget" => options.evaluation_budget = read(value)?,
                "auto_repeat_search_maximum_variants" => {
                    options.auto_repeat_search_maximum_variants = read(value)?
                }
                "auto_depth_level_maximum_variants" => {
                    options.auto_depth_level_maximum_variants = read(value)?
                }
                "retain_history" => options.retain_history = read(value)?,
                "trust_finder_infeasibility" => options.trust_finder_infeasibility = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown grouping_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read random_options inputs with strict typed values and unchanged native defaults.
fn random_options(dictionary: Option<&Value>) -> BridgeResult<RandomGroupingOptions> {
    let mut options = RandomGroupingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "number_samples" => options.number_samples = read(value)?,
                "maximum_sampling_attempts" => options.maximum_sampling_attempts = read(value)?,
                "sample_ranking" => options.sample_ranking = ranking(value)?,
                "feasibility_tolerance" => options.feasibility_tolerance = read(value)?,
                "retain_history" => options.retain_history = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown random_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read genetic_options inputs with strict typed values and unchanged native defaults.
fn genetic_options(dictionary: Option<&Value>) -> BridgeResult<AssignmentGeneticOptions> {
    let mut options = AssignmentGeneticOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "population_size" => options.population_size = read(value)?,
                "generations" => options.generations = read(value)?,
                "crossover_fraction" => options.crossover_fraction = read(value)?,
                "mutation_probability" => options.mutation_probability = read(value)?,
                "tournament_size" => options.tournament_size = read(value)?,
                "elite_count" => options.elite_count = read(value)?,
                "stall_generations" => options.stall_generations = read(value)?,
                "function_tolerance" => options.function_tolerance = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown genetic_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read family_options inputs with strict typed values and unchanged native defaults.
fn family_options(dictionary: Option<&Value>) -> BridgeResult<FamilyOptimizationOptions> {
    let mut options = FamilyOptimizationOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "assignment_search" => {
                    options.assignment_search = if value
                        .as_text()
                        .is_ok_and(|name| name == "exhaustive")
                    {
                        FamilyAssignmentSearch::Exhaustive
                    } else if value.as_text().is_ok_and(|name| name == "custom") {
                        // The host `metaheuristic` callback proposes the labels.
                        FamilyAssignmentSearch::Custom
                    } else {
                        let dictionary = value;
                        if dictionary.as_record()?.len() != 1 {
                            return Err(BridgeError::invalid(
                                "assignment_search needs exactly genetic",
                            ));
                        }
                        let value = dictionary.field("genetic")?.ok_or_else(|| {
                            BridgeError::invalid("assignment_search needs exhaustive or genetic")
                        })?;
                        FamilyAssignmentSearch::Genetic(genetic_options(Some(value))?)
                    }
                }
                "evaluation_budget" => options.evaluation_budget = read(value)?,
                "continuous" => options.continuous = continuous_options(Some(value))?,
                "common_design" => options.common_design = common_options(Some(value))?,
                "feasibility_tolerance" => options.feasibility_tolerance = read(value)?,
                "use_variant_score" => options.use_variant_score = read(value)?,
                "variant_score_policy" => {
                    options.variant_score_policy = super::sso::scoring_from_value(value)?
                }
                "variant_score_weights" => options.variant_score_weights = scalar_vector(value)?,
                "retain_candidates" => options.retain_candidates = read(value)?,
                "reuse_evaluated_costs" => options.reuse_evaluated_costs = read(value)?,
                "trust_finder_infeasibility" => options.trust_finder_infeasibility = read(value)?,
                "assignment_streams" => options.assignment_streams = assignment_streams(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown family_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read the random generator policy of the assignment solves.
///
/// Input: the text `shared` (the default policy) or the record `{per-assignment: {seed: UInt}}`.
/// Output: `AssignmentStreams::Shared` or `AssignmentStreams::PerAssignment { seed }`.
/// With `per-assignment`, requested entry `k` solves with its own stream `item_stream(seed, k)`, so a
/// solve that draws does not change the draws of a later solve. It is a random-stream option: seeded
/// results of drawing methods (differential evolution, custom optimizers, component group searches)
/// differ from those of the shared stream.
fn assignment_streams(value: &Value) -> BridgeResult<AssignmentStreams> {
    if value.as_text().is_ok_and(|name| name == "shared") {
        return Ok(AssignmentStreams::Shared);
    }
    let invalid = || BridgeError::invalid("assignment_streams needs shared or per-assignment");
    let entries = value.as_record().map_err(|_| invalid())?;
    let [(name, policy)] = entries else {
        return Err(invalid());
    };
    if name != "per-assignment" {
        return Err(invalid());
    }
    let mut seed = None;
    for (key, value) in policy.as_record()? {
        match key.as_str() {
            "seed" => seed = Some(value.as_uint()?),
            name => {
                return Err(BridgeError::invalid(format!(
                    "unknown per-assignment option: {name}"
                )));
            }
        }
    }
    Ok(AssignmentStreams::PerAssignment {
        seed: seed.ok_or_else(|| BridgeError::invalid("per-assignment needs seed"))?,
    })
}

/// Read ranking inputs with strict typed values and unchanged native defaults.
fn ranking(value: &Value) -> BridgeResult<SampleRanking> {
    match designopt_core::choice!(value.as_text()?, ["worst-case", "cumulative"]) {
        Some("worst-case") => Ok(SampleRanking::WorstCase),
        Some("cumulative") => Ok(SampleRanking::Cumulative),
        _ => Err(BridgeError::invalid(
            "ranking must be worst-case or cumulative",
        )),
    }
}

/// Read one canonical native assignment or a strictly checked index sequence.
pub(super) fn assignment(value: &Value) -> BridgeResult<AssignmentScheme> {
    if matches!(value, Value::Object(_)) {
        cloned(value)
    } else {
        Ok(AssignmentScheme::new(read(value)?)?)
    }
}
/// Own a canonical native assignment in original variant order.
fn assignment_value(value: &AssignmentScheme) -> Value {
    Value::Object(ObjectCell::new("AssignmentScheme", value.clone()))
}
/// Reuse one host object for consecutive callback calls with the same assignment.
///
/// A family search evaluates many points for one assignment before it moves to the next one.
/// Each call would otherwise build a new object (a copy, an `Arc`, a `Mutex`, and a `Box`).
/// `AssignmentScheme` objects have getters only, so a shared object cannot change between calls.
#[derive(Default)]
struct AssignmentObjects(std::cell::RefCell<Option<(AssignmentScheme, Value)>>);
impl AssignmentObjects {
    /// Return a reference to the object of `assignment`. Build a new object only for a new assignment.
    fn value(&self, assignment: &AssignmentScheme) -> Value {
        let mut last = self.0.borrow_mut();
        if let Some((cached, value)) = last.as_ref()
            && cached == assignment
        {
            return value.clone();
        }
        let value = assignment_value(assignment);
        *last = Some((assignment.clone(), value.clone()));
        value
    }
}
/// Construct checked restricted-growth labels without silently canonicalizing invalid input.
fn assignment_new(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    Ok(assignment_value(&AssignmentScheme::new(read(
        args.required("groups")?,
    )?)?))
}
/// Relabel arbitrary nonnegative group identifiers by first appearance.
fn canonicalize(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    Ok(assignment_value(&AssignmentScheme::canonicalize(&read::<
        Vec<usize>,
    >(
        args.required("labels")?,
    )?)))
}
/// Return copied canonical group labels.
fn groups(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<AssignmentScheme, _>(|value| to_value(value.groups()))
}
/// Return the number of native nonempty sharing groups.
fn number_of_groups(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<AssignmentScheme, _>(|value| to_value(&value.number_of_groups()))
}
/// Return original zero-based variant memberships in canonical group order.
fn memberships(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<AssignmentScheme, _>(|value| to_value(&value.memberships()))
}
/// Construct a lazy native partition traversal. No complete enumeration occurs before the first next call.
fn iter_assignments(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let count = args.usize("n_variants")?;
    let order = assignment_order(
        args.optional("order")
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("by-groups"),
    )?;
    let iterator = if let Some(patterns) = args.optional("allowed_patterns") {
        AssignmentIter::restricted(count, &read::<Vec<Vec<bool>>>(patterns)?, order)?
    } else {
        AssignmentIter::new(count, order)
    };
    Ok(Value::Object(ObjectCell::new(
        "AssignmentIterator",
        iterator,
    )))
}
/// Return the same owner-thread lazy iterator object without collecting its remaining space.
fn iterator_self(
    object: &ObjectRef,
    _args: &Args,
    _context: &mut CallContext,
) -> BridgeResult<Value> {
    object.with::<AssignmentIter, _>(|_| Ok(Value::Object(object.clone())))
}
/// Return the next canonical assignment, or None after complete traversal.
fn iterator_next(
    object: &ObjectRef,
    _args: &Args,
    _context: &mut CallContext,
) -> BridgeResult<Value> {
    object.with_mut::<AssignmentIter, _>(|value| {
        Ok(value
            .next()
            .as_ref()
            .map(assignment_value)
            .unwrap_or(Value::None))
    })
}
/// Collect every canonical partition using the unchanged native enumeration policy.
fn assignments(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::List(
        all_assignment_schemes(
            args.usize("n_variants")?,
            assignment_order(
                args.optional("order")
                    .map(Value::as_text)
                    .transpose()?
                    .unwrap_or("by-groups"),
            )?,
        )?
        .iter()
        .map(assignment_value)
        .collect(),
    ))
}
/// Read a checked native box sequence in original variant order.
fn boxes(value: &Value) -> BridgeResult<Vec<DesignBox>> {
    value.as_list()?.iter().map(design_box).collect()
}
/// Copy exact box grouping with canonical assignment and reusable native shared boxes.
fn box_group_value(value: &BoxGrouping) -> BridgeResult<Value> {
    let mut output = to_value(value)?;
    set(
        &mut output,
        "assignment",
        assignment_value(&value.assignment),
    )?;
    set(
        &mut output,
        "shared_boxes",
        Value::List(value.shared_boxes.iter().map(box_value).collect()),
    )?;
    Ok(output)
}
/// Group ordered finite intervals using the native minimum-cardinality stabbing algorithm.
fn intervals(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let input = args.required("intervals")?;
    let intervals = if matches!(input, Value::RealArray { .. }) {
        let values = matrix(input)?;
        if values.ncols() != 2 {
            return Err(BridgeError::invalid(
                "intervals require two endpoints per row",
            ));
        }
        values
            .rows()
            .into_iter()
            .map(|row| [row[0], row[1]])
            .collect::<Vec<_>>()
    } else {
        input
            .as_list()?
            .iter()
            .map(|value| {
                let pair = if matches!(value, Value::RealArray { .. }) {
                    vector(value)?.to_vec()
                } else {
                    value
                        .as_list()?
                        .iter()
                        .map(Value::as_real)
                        .collect::<BridgeResult<Vec<_>>>()?
                };
                if pair.len() != 2 {
                    return Err(BridgeError::invalid("intervals require two endpoints"));
                }
                Ok([pair[0], pair[1]])
            })
            .collect::<BridgeResult<Vec<_>>>()?
    };
    box_group_value(&group_intervals(&intervals)?)
}
/// Greedily group boxes per ordered coordinate component. Only one-dimensional groups receive a minimum-count certificate.
fn box_groups(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let components = args
        .optional("component_indices")
        .map(read::<Vec<Vec<usize>>>)
        .transpose()?;
    Ok(Value::List(
        group_boxes(&boxes(args.required("boxes")?)?, components.as_deref())?
            .iter()
            .map(box_group_value)
            .collect::<BridgeResult<_>>()?,
    ))
}
/// Preserve optional configured callbacks or options. Explicit None remains unavailable.
fn setting<'a>(value: Option<&'a Value>, name: &str) -> BridgeResult<Option<&'a Value>> {
    Ok(value
        .map(|value| value.field(name))
        .transpose()?
        .flatten()
        .filter(|value| !matches!(value, Value::None)))
}
/// Flatten a strict real scalar or real array. Boolean and heterogeneous lists are not residual arrays.
fn flat(value: &Value) -> BridgeResult<Vec<f64>> {
    match value {
        Value::RealArray { data, .. } => Ok(data.clone()),
        _ => Ok(vec![value.as_real()?]),
    }
}
/// Invoke a callback. A supplied options record is appended as one more positional argument.
fn callback_value(
    callback: &Value,
    mut values: Vec<Value>,
    options: Option<&Value>,
    latch: &FailureLatch,
) -> BridgeResult<Value> {
    if let Some(options) = options {
        // Argument binding validated the whole input tree, so only the kind needs a check here.
        if !matches!(options, Value::Record(_)) {
            return Err(BridgeError::type_error("expected a record"));
        }
        values.push(options.clone());
    }
    invoke(callback.as_callback()?, values, latch)
}
/// Preserve callback conversion failures in the operation latch before crossing a native callback boundary.
fn callback_result<T>(result: BridgeResult<T>, latch: &FailureLatch) -> designopt_core::Result<T> {
    result.map_err(|error| {
        latch.capture(HostFailure::new(error.message.clone()));
        native_callback(error)
    })
}
/// Copy inequality-only physical residuals. Equalities belong to the separate complete-family channel.
fn physical(
    callback: &Value,
    options: Option<&Value>,
    point: ArrayView1<'_, f64>,
    latch: &FailureLatch,
) -> designopt_core::Result<Vec<f64>> {
    callback_result(
        callback_value(callback, vec![array_value(&point)], options, latch)
            .and_then(|value| flat(&value)),
        latch,
    )
}
/// Copy family inequality and signed equality channels independently.
fn complete_constraints(
    callback: &Value,
    options: Option<&Value>,
    point: ArrayView1<'_, f64>,
    assignment: Value,
    latch: &FailureLatch,
) -> designopt_core::Result<FamilyConstraints> {
    let result = (|| {
        let value = callback_value(
            callback,
            vec![array_value(&point), assignment],
            options,
            latch,
        )?;
        if let Value::List(channels) = &value {
            if channels.len() != 2 {
                return Err(BridgeError::invalid(
                    "family constraint tuple requires inequality and equality channels",
                ));
            }
            Ok(FamilyConstraints {
                inequalities: flat(&channels[0])?,
                equalities: flat(&channels[1])?,
            })
        } else {
            Ok(FamilyConstraints {
                inequalities: flat(&value)?,
                equalities: Vec::new(),
            })
        }
    })();
    callback_result(result, latch)
}
/// Stop before the next numerical request when a cancellation callback returns True or raises.
fn cancelled(callback: &Value, latch: &FailureLatch) -> bool {
    match callback_value(callback, Vec::new(), None, latch).and_then(|value| value.as_bool()) {
        Ok(stop) => stop,
        Err(error) => {
            latch.capture(HostFailure::new(error.message));
            true
        }
    }
}
/// Select exact original owning region objects for a native subset callback.
fn selected_objects(
    selected: &[&dyn CandidateRegion],
    all: &[&dyn CandidateRegion],
    objects: &[Value],
) -> BridgeResult<Value> {
    Ok(Value::List(
        selected
            .iter()
            .map(|region| {
                all.iter()
                    .position(|candidate| std::ptr::eq(*candidate, *region))
                    .map(|index| objects[index].clone())
                    .ok_or_else(|| {
                        BridgeError::invalid("subset callback received an unknown region")
                    })
            })
            .collect::<BridgeResult<_>>()?,
    ))
}

/// Canonical names of `finder outcome`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const FINDER_OUTCOME_NAMES: &[&str] = &[
    "feasible",
    "certified-infeasible",
    "finder-infeasible",
    "search-miss",
];

/// Copy a configured finder answer. Native code independently verifies every claimed witness. It cannot
/// check an infeasibility claim, so it treats `certified-infeasible` as `finder-infeasible`.
fn finder(
    callback: &Value,
    selected: &[&dyn CandidateRegion],
    all: &[&dyn CandidateRegion],
    objects: &[Value],
    latch: &FailureLatch,
) -> designopt_core::Result<CommonDesignResult> {
    let result = (|| {
        let value = callback_value(
            callback,
            vec![selected_objects(selected, all, objects)?],
            None,
            latch,
        )?;
        let outcome = match designopt_core::choice!(
            required(&value, "outcome")?.as_text()?,
            FINDER_OUTCOME_NAMES
        ) {
            Some("feasible") => SearchOutcome::Feasible,
            Some("certified-infeasible") => SearchOutcome::CertifiedInfeasible,
            Some("finder-infeasible") => SearchOutcome::FinderInfeasible,
            Some("search-miss") => SearchOutcome::SearchMiss,
            _ => {
                return Err(BridgeError::invalid(
                    designopt_core::choice_names::unknown_choice(
                        "finder outcome",
                        required(&value, "outcome")?.as_text()?,
                        FINDER_OUTCOME_NAMES,
                    ),
                ));
            }
        };
        let design = setting(Some(&value), "design")?.map(vector).transpose()?;
        let score = setting(Some(&value), "score")?.map(read).transpose()?;
        let evaluations = setting(Some(&value), "evaluations")?
            .map(read)
            .transpose()?
            .unwrap_or(0);
        Ok(CommonDesignResult {
            outcome,
            design,
            score,
            bounds: None,
            termination: FamilyTermination::Complete,
            diagnostics: FamilyDiagnostics {
                scored_rows: evaluations,
                ..Default::default()
            },
            search: None,
            adapter_output: None,
            evidence: None,
            reason: CommonDesignReason::ConfiguredFinder,
            linear_program: None,
        })
    })();
    callback_result(result, latch)
}
/// Copy common-design evidence and canonical immutable native bounds.
fn common_value(value: &CommonDesignResult) -> BridgeResult<Value> {
    let mut output = to_value(value)?;
    set(
        &mut output,
        "bounds",
        value.bounds.as_ref().map(box_value).unwrap_or(Value::None),
    )?;
    Ok(output)
}
/// Copy conclusive subset answers without exposing mutable native memo state.
fn subsets_value(values: &[SubsetResult]) -> BridgeResult<Value> {
    Ok(Value::List(
        values
            .iter()
            .map(|value| {
                Ok(Value::Record(vec![
                    ("members".into(), to_value(&value.members)?),
                    ("result".into(), common_value(&value.result)?),
                ]))
            })
            .collect::<BridgeResult<_>>()?,
    ))
}
/// Copy canonical groups, native witnesses, actual completion, and subset evidence together.
fn grouping_value(value: &GroupingResult) -> BridgeResult<Value> {
    let mut output = to_value(value)?;
    set(
        &mut output,
        "assignment",
        assignment_value(&value.assignment),
    )?;
    set(&mut output, "complete", Value::Bool(value.complete()))?;
    set(
        &mut output,
        "bounds",
        Value::List(
            value
                .bounds
                .iter()
                .map(|value| value.as_ref().map(box_value).unwrap_or(Value::None))
                .collect(),
        ),
    )?;
    set(
        &mut output,
        "subset_results",
        subsets_value(&value.subset_results)?,
    )?;
    set(
        &mut output,
        "history",
        value
            .history
            .as_ref()
            .map(|values| {
                Ok::<_, BridgeError>(Value::List(
                    values
                        .iter()
                        .map(common_value)
                        .collect::<BridgeResult<_>>()?,
                ))
            })
            .transpose()?
            .unwrap_or(Value::None),
    )?;
    Ok(output)
}
/// Select the native commonality workflow while sharing only its callback-conversion boundary.
#[derive(Clone, Copy)]
enum CommonWorkflow {
    Find,
    Group,
    Validate,
}

/// Canonical names of the `group_regions` methods (random coverage and the four clique searches), matched
/// under the choice-name rule of `designopt_core::choice_names`.
const GROUPING_METHOD_NAMES: &[&str] = &[
    "random",
    "clique-auto",
    "clique-repeat-search",
    "clique-depth-level",
    "clique-pure-backtracking",
];

/// Run native common-design, clique/random grouping, or cardinality-frontier commonality validation.
/// Each branch calls its owning native algorithm. No membership, optimization, or search mathematics is repeated here.
fn common_workflow(
    args: &Args,
    context: &mut CallContext,
    workflow: CommonWorkflow,
) -> BridgeResult<Value> {
    let owned = prepared_regions(args.required("regions")?, context)?;
    let refs = owned
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    let objects = args.list("regions")?;
    let options = if matches!(workflow, CommonWorkflow::Find) {
        args.optional("options")
    } else {
        args.optional("common_options")
    };
    let constraint = args.optional("constraint");
    let constraint_options = args.optional("constraint_options");
    let cancellation = args.optional("cancellation");
    let finder_callback = args.optional("finder");
    let sampler = args.optional("sampler");
    let score_callback = setting(options, "score_function")?;
    let guidance_callback = setting(options, "membership_residual_function")?;
    let guidance_options = setting(options, "membership_residual_options")?;
    let optimizer_callback = if matches!(workflow, CommonWorkflow::Find) {
        args.optional("optimizer")
            .or(setting(options, "score_optimizer")?)
    } else {
        setting(options, "score_optimizer")?
    };
    let mut optimizer = optimizer_callback
        .map(|value| {
            HostOptimizer::new(value, setting(options, "score_optimizer_options")?, context)
        })
        .transpose()?;
    let latch = context.failure_latch.clone();
    let mut physical_callback = |point: ArrayView1<'_, f64>| {
        physical(
            constraint.expect("supplied physical callback"),
            constraint_options,
            point,
            &latch,
        )
    };
    let mut cancel = || {
        cancelled(
            cancellation.expect("supplied cancellation callback"),
            &latch,
        )
    };
    let mut score = |points: ArrayView2<'_, f64>| {
        callback_result(
            callback_value(
                score_callback.expect("supplied score callback"),
                vec![array_value(&points)],
                None,
                &latch,
            )
            .and_then(|value| flat(&value))
            .map(Array1::from_vec),
            &latch,
        )
    };
    let mut guidance = |point: ArrayView1<'_, f64>, selected: &[&dyn CandidateRegion]| {
        callback_result(
            (|| {
                callback_value(
                    guidance_callback.expect("supplied guidance callback"),
                    vec![
                        array_value(&point.insert_axis(Axis(0))),
                        selected_objects(selected, &refs, objects)?,
                    ],
                    guidance_options,
                    &latch,
                )
                .and_then(|value| flat(&value))
            })(),
            &latch,
        )
    };
    let mut configured_finder = |selected: &[&dyn CandidateRegion]| {
        finder(
            finder_callback.expect("supplied finder callback"),
            selected,
            &refs,
            objects,
            &latch,
        )
    };
    let mut custom_sampler = |bounds: &DesignBox, count: usize, rng: &mut dyn RngCore| {
        callback_result(
            (|| {
                let value = callback_value(
                    sampler.expect("supplied sampler callback"),
                    vec![
                        to_value(bounds.lower())?,
                        to_value(bounds.upper())?,
                        Value::UInt(count as u64),
                        Value::UInt(rng.next_u64()),
                    ],
                    None,
                    &latch,
                )?;
                let samples = matrix(&value)?;
                if samples.dim() != (count, bounds.dimension()) {
                    return Err(BridgeError::invalid(
                        "sampler must return number_samples rows of the requested width",
                    ));
                }
                Ok(samples)
            })(),
            &latch,
        )
    };
    let mut rng = ChaCha8Rng::seed_from_u64(default(args, "seed", 0u64)?);
    // The canonical grouping method of `group_regions`; the other workflows have none.
    let grouping_method = if matches!(workflow, CommonWorkflow::Group) {
        let given = args
            .optional("method")
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("clique-auto");
        Some(
            designopt_core::choice!(given, GROUPING_METHOD_NAMES).ok_or_else(|| {
                BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                    "grouping method",
                    given,
                    GROUPING_METHOD_NAMES,
                ))
            })?,
        )
    } else {
        None
    };
    if grouping_method == Some("random") {
        if options.is_some() || finder_callback.is_some() {
            return Err(BridgeError::invalid(
                "random grouping accepts physical/ranking/sampler controls, not common-design controls",
            ));
        }
        let result = random_compatible_groups(
            &refs,
            &random_options(args.optional("options"))?,
            &mut rng,
            &mut RandomGroupingExecution {
                constraint: constraint
                    .map(|_| &mut physical_callback as &mut VariantConstraint<'_>),
                sampler: sampler.map(|_| &mut custom_sampler as &mut GroupingSampler<'_>),
            },
            cancellation.map(|_| &mut cancel as &mut dyn FnMut() -> bool),
        );
        latch.check()?;
        return grouping_value(&result?);
    }
    if sampler.is_some() {
        return Err(BridgeError::invalid(
            "sampler applies only to random grouping",
        ));
    }
    // Host variant scorers: [deficits, weights] -> one finite score per row.
    let variant_good_callback = args.optional("variant_good");
    let variant_bad_callback = args.optional("variant_bad");
    let mut variant_good = |deficits: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        callback_result(
            callback_value(
                variant_good_callback.expect("supplied variant_good callback"),
                vec![array_value(&deficits), array_value(&weights)],
                None,
                &latch,
            )
            .and_then(|value| vector(&value)),
            &latch,
        )
    };
    let mut variant_bad = |deficits: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        callback_result(
            callback_value(
                variant_bad_callback.expect("supplied variant_bad callback"),
                vec![array_value(&deficits), array_value(&weights)],
                None,
                &latch,
            )
            .and_then(|value| vector(&value)),
            &latch,
        )
    };
    let common = CommonDesignExecution {
        constraint: constraint.map(|_| &mut physical_callback as &mut VariantConstraint<'_>),
        score: score_callback.map(|_| &mut score as &mut CommonScore<'_>),
        membership_residual: guidance_callback
            .map(|_| &mut guidance as &mut MembershipResidual<'_>),
        optimizer: optimizer
            .as_mut()
            .map(|value| value as &mut dyn FamilyContinuousOptimizer),
        variant_scorers: designopt_sso::family::VariantScorers {
            variant_good: variant_good_callback
                .map(|_| &mut variant_good as &mut dyn designopt_core::DeficitScore),
            variant_bad: variant_bad_callback
                .map(|_| &mut variant_bad as &mut dyn designopt_core::DeficitScore),
        },
    };
    match workflow {
        CommonWorkflow::Find => {
            let mut common = common;
            let result = find_common_design_with_execution(
                &refs,
                &common_options(options)?,
                &mut rng,
                &mut common,
                cancellation.map(|_| &mut cancel as &mut dyn FnMut() -> bool),
            );
            latch.check()?;
            common_value(&result?)
        }
        CommonWorkflow::Group => {
            let method = match grouping_method {
                Some("clique-auto") => CliqueSelectionMethod::Auto,
                Some("clique-repeat-search") => CliqueSelectionMethod::RepeatSearch,
                Some("clique-depth-level") => CliqueSelectionMethod::DepthLevel,
                Some("clique-pure-backtracking") => CliqueSelectionMethod::PureBacktracking,
                _ => unreachable!("the grouping method is a validated canonical clique name"),
            };
            let mut execution = GroupingExecution {
                common,
                finder: finder_callback
                    .map(|_| &mut configured_finder as &mut CommonDesignFinder<'_>),
            };
            let result = clique_compatible_groups(
                &refs,
                method,
                &common_options(options)?,
                &grouping_options(args.optional("options"))?,
                &mut rng,
                &mut execution,
                cancellation.map(|_| &mut cancel as &mut dyn FnMut() -> bool),
            );
            latch.check()?;
            grouping_value(&result?)
        }
        CommonWorkflow::Validate => {
            let patterns = args
                .optional("patterns")
                .map(read::<Vec<Vec<bool>>>)
                .transpose()?;
            let mut execution = GroupingExecution {
                common,
                finder: finder_callback
                    .map(|_| &mut configured_finder as &mut CommonDesignFinder<'_>),
            };
            let result = validate_component_commonality(
                &refs,
                patterns.as_deref(),
                &common_options(options)?,
                &grouping_options(args.optional("options"))?,
                &mut rng,
                &mut execution,
                cancellation.map(|_| &mut cancel as &mut dyn FnMut() -> bool),
            );
            latch.check()?;
            let result = result?;
            let mut output = to_value(&result)?;
            set(
                &mut output,
                "subset_results",
                subsets_value(&result.subset_results)?,
            )?;
            set(
                &mut output,
                "entries",
                Value::List(
                    result
                        .entries
                        .iter()
                        .map(|entry| {
                            Ok(Value::Record(vec![
                                ("pattern".into(), to_value(&entry.pattern)?),
                                ("evidence".into(), common_value(&entry.evidence)?),
                            ]))
                        })
                        .collect::<BridgeResult<_>>()?,
                ),
            )?;
            Ok(output)
        }
    }
}
/// Intersect the declared bounds and membership boxes of native regions. None certifies no shared design.
fn common_box(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let owned = prepared_regions(args.required("regions")?, context)?;
    let refs = owned
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    Ok(common_bounds(&refs)?.map_or(Value::None, |bounds| box_value(&bounds)))
}
/// Find a shared design with authoritative membership, one tolerance, and native final verification.
fn find_common(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    common_workflow(args, context, CommonWorkflow::Find)
}
/// Group native regions with explicit clique search or physically filtered random coverage.
fn group_regions(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    common_workflow(args, context, CommonWorkflow::Group)
}
/// Validate native cardinality-frontier commonality patterns and retain unresolved/next-row evidence.
fn commonality(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    common_workflow(args, context, CommonWorkflow::Validate)
}
/// Copy a qualified assignment and its native bounds and evidence without inventing feasibility.
fn candidate_value(value: &FamilyOptimizationCandidate) -> BridgeResult<Value> {
    let mut output = to_value(value)?;
    set(
        &mut output,
        "assignment",
        assignment_value(&value.assignment),
    )?;
    set(
        &mut output,
        "bounds",
        value.bounds.as_ref().map(box_value).unwrap_or(Value::None),
    )?;
    Ok(output)
}
/// Optimize packed native family costs with separate physical inequalities and complete-family residual channels.
fn optimize_family(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let seed = default(args, "seed", 0u64)?;
    let mut results = family_search(args, context, FamilyRuns::Single(seed))?;
    Ok(results.remove(0))
}

/// Run one genetic family search per seed in one call, sharing the solved assignments, and return one result per run.
///
/// The operation takes no `optimizer`, `optimizer_options`, or `common_optimizer`: a host optimizer
/// receives a seed drawn from the native generator on every call, so it is never repeatable
/// (`FamilyContinuousOptimizer::is_repeatable`), and the native call would reject it. A `score_optimizer`
/// in `options.common_design` is rejected for the same reason when the group score search runs.
fn optimize_family_runs(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let seeds = read::<Vec<u64>>(args.required("seeds")?)?;
    Ok(Value::List(family_search(
        args,
        context,
        FamilyRuns::Shared(seeds),
    )?))
}

/// Generators of one family call: one seeded run, or several seeded runs that share solved assignments.
enum FamilyRuns {
    Single(u64),
    Shared(Vec<u64>),
}

/// Prepare the host callbacks of a family call, run it, and convert each result. Return one value per run.
fn family_search(
    args: &Args,
    context: &mut CallContext,
    runs: FamilyRuns,
) -> BridgeResult<Vec<Value>> {
    let box_input = args.optional("boxes");
    let region_input = args.optional("regions");
    if box_input.is_some() == region_input.is_some() {
        return Err(BridgeError::invalid(
            "supply exactly one of boxes or regions",
        ));
    }
    if region_input.is_some() && args.optional("coordinates").is_some() {
        return Err(BridgeError::invalid("coordinates applies only to boxes"));
    }
    let boxes = box_input.map(boxes).transpose()?;
    let owned = region_input
        .map(|value| prepared_regions(value, context))
        .transpose()?;
    let coordinates = args
        .optional("coordinates")
        .map(read::<Vec<usize>>)
        .transpose()?
        .unwrap_or_else(|| {
            boxes
                .as_ref()
                .and_then(|boxes| boxes.first())
                .map_or_else(Vec::new, |bounds| (0..bounds.dimension()).collect())
        });
    let refs = owned.as_ref().map_or_else(Vec::new, |regions| {
        regions
            .iter()
            .map(|region| region as &dyn CandidateRegion)
            .collect::<Vec<_>>()
    });
    let objects = region_input.map(Value::as_list).transpose()?.unwrap_or(&[]);
    let geometry = if let Some(boxes) = &boxes {
        FamilyGeometry::Boxes {
            boxes,
            coordinates: &coordinates,
        }
    } else {
        FamilyGeometry::Components { regions: &refs }
    };
    let assignments = args
        .optional("assignments")
        .map(|value| {
            value
                .as_list()?
                .iter()
                .map(assignment)
                .collect::<BridgeResult<Vec<_>>>()
        })
        .transpose()?;
    let options = args.optional("options");
    let nested = setting(options, "common_design")?;
    let score_callback = setting(nested, "score_function")?;
    let guidance_callback = setting(nested, "membership_residual_function")?;
    let guidance_options = setting(nested, "membership_residual_options")?;
    let mut optimizer = args
        .optional("optimizer")
        .map(|value| HostOptimizer::new(value, args.optional("optimizer_options"), context))
        .transpose()?;
    let mut common_optimizer = args
        .optional("common_optimizer")
        .or(setting(nested, "score_optimizer")?)
        .map(|value| {
            HostOptimizer::new(value, setting(nested, "score_optimizer_options")?, context)
        })
        .transpose()?;
    let mut metaheuristic = args
        .optional("metaheuristic")
        .map(|value| HostMetaheuristic::new(value, args.optional("metaheuristic_options"), context))
        .transpose()?;
    if metaheuristic.is_none() && args.optional("metaheuristic_options").is_some() {
        return Err(BridgeError::invalid(
            "metaheuristic_options needs a metaheuristic",
        ));
    }
    let cost = args.required("cost")?;
    let constraint = args.optional("constraint");
    let family_constraint = args.optional("family_constraint");
    let cancellation = args.optional("cancellation");
    let finder_callback = args.optional("finder");
    let latch = context.failure_latch.clone();
    let assignment_objects = AssignmentObjects::default();
    let mut objective = |point: ArrayView1<'_, f64>, assignment: &AssignmentScheme| {
        callback_result(
            callback_value(
                cost,
                vec![array_value(&point), assignment_objects.value(assignment)],
                None,
                &latch,
            )
            .and_then(|value| value.as_real()),
            &latch,
        )
    };
    let mut physical_callback = |point: ArrayView1<'_, f64>| {
        physical(
            constraint.expect("supplied physical callback"),
            args.optional("constraint_options"),
            point,
            &latch,
        )
    };
    let mut complete = |point: ArrayView1<'_, f64>, assignment: &AssignmentScheme| {
        complete_constraints(
            family_constraint.expect("supplied family callback"),
            args.optional("family_constraint_options"),
            point,
            assignment_objects.value(assignment),
            &latch,
        )
    };
    let mut score = |points: ArrayView2<'_, f64>| {
        callback_result(
            callback_value(
                score_callback.expect("supplied score callback"),
                vec![array_value(&points)],
                None,
                &latch,
            )
            .and_then(|value| flat(&value))
            .map(Array1::from_vec),
            &latch,
        )
    };
    let mut guidance = |point: ArrayView1<'_, f64>, selected: &[&dyn CandidateRegion]| {
        callback_result(
            (|| {
                callback_value(
                    guidance_callback.expect("supplied guidance callback"),
                    vec![
                        array_value(&point.insert_axis(Axis(0))),
                        selected_objects(selected, &refs, objects)?,
                    ],
                    guidance_options,
                    &latch,
                )
                .and_then(|value| flat(&value))
            })(),
            &latch,
        )
    };
    let mut configured_finder = |selected: &[&dyn CandidateRegion]| {
        finder(
            finder_callback.expect("supplied finder callback"),
            selected,
            &refs,
            objects,
            &latch,
        )
    };
    let mut cancel = || {
        cancelled(
            cancellation.expect("supplied cancellation callback"),
            &latch,
        )
    };
    // Host variant scorers: [deficits, weights] -> one finite score per row.
    let variant_good_callback = args.optional("variant_good");
    let variant_bad_callback = args.optional("variant_bad");
    let mut variant_good = |deficits: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        callback_result(
            callback_value(
                variant_good_callback.expect("supplied variant_good callback"),
                vec![array_value(&deficits), array_value(&weights)],
                None,
                &latch,
            )
            .and_then(|value| vector(&value)),
            &latch,
        )
    };
    let mut variant_bad = |deficits: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        callback_result(
            callback_value(
                variant_bad_callback.expect("supplied variant_bad callback"),
                vec![array_value(&deficits), array_value(&weights)],
                None,
                &latch,
            )
            .and_then(|value| vector(&value)),
            &latch,
        )
    };
    let mut execution = FamilyExecution {
        prepared_assignments: prepared_assignments(args.optional("prepared_assignments"))?,
        optimizer: optimizer
            .as_mut()
            .map(|value| value as &mut dyn FamilyContinuousOptimizer),
        family_constraint: family_constraint
            .map(|_| &mut complete as &mut CompleteFamilyConstraint<'_>),
        common: GroupingExecution {
            common: CommonDesignExecution {
                constraint: None,
                score: score_callback.map(|_| &mut score as &mut CommonScore<'_>),
                membership_residual: guidance_callback
                    .map(|_| &mut guidance as &mut MembershipResidual<'_>),
                optimizer: common_optimizer
                    .as_mut()
                    .map(|value| value as &mut dyn FamilyContinuousOptimizer),
                variant_scorers: designopt_sso::family::VariantScorers {
                    variant_good: variant_good_callback
                        .map(|_| &mut variant_good as &mut dyn designopt_core::DeficitScore),
                    variant_bad: variant_bad_callback
                        .map(|_| &mut variant_bad as &mut dyn designopt_core::DeficitScore),
                },
            },
            finder: finder_callback.map(|_| &mut configured_finder as &mut CommonDesignFinder<'_>),
        },
        metaheuristic: metaheuristic
            .as_mut()
            .map(|value| value as &mut dyn AssignmentMetaheuristic),
    };
    let mut family_options = family_options(options)?;
    // A host metaheuristic selects the custom search. Another explicit search
    // would leave the callback unused, and the custom search has no proposals without one.
    let custom = matches!(
        family_options.assignment_search,
        FamilyAssignmentSearch::Custom
    );
    match (
        execution.metaheuristic.is_some(),
        setting(options, "assignment_search")?.is_some(),
        custom,
    ) {
        (true, false, _) => family_options.assignment_search = FamilyAssignmentSearch::Custom,
        (true, true, false) => {
            return Err(BridgeError::invalid(
                "metaheuristic needs assignment_search custom",
            ));
        }
        (false, _, true) => {
            return Err(BridgeError::invalid(
                "assignment_search custom needs a metaheuristic",
            ));
        }
        _ => {}
    }
    let variant_constraint =
        constraint.map(|_| &mut physical_callback as &mut VariantConstraint<'_>);
    let cancellation_callback = cancellation.map(|_| &mut cancel as &mut dyn FnMut() -> bool);
    let results = match runs {
        FamilyRuns::Single(seed) => optimize_product_family_with_execution(
            geometry,
            assignments.as_deref(),
            &family_options,
            &mut ChaCha8Rng::seed_from_u64(seed),
            &mut objective,
            variant_constraint,
            cancellation_callback,
            &mut execution,
        )
        .map(|result| vec![result]),
        FamilyRuns::Shared(seeds) => {
            if assignments.is_some() {
                return Err(BridgeError::invalid(
                    "shared family runs use the genetic search and take no assignments",
                ));
            }
            let mut generators: Vec<ChaCha8Rng> =
                seeds.into_iter().map(ChaCha8Rng::seed_from_u64).collect();
            optimize_product_family_runs(
                geometry,
                &family_options,
                &mut generators,
                &mut objective,
                variant_constraint,
                cancellation_callback,
                &mut execution,
                None,
            )
        }
    };
    latch.check()?;
    results?.iter().map(family_result_value).collect()
}

/// Convert one family result, with host assignment values in the candidates and the summaries.
fn family_result_value(result: &FamilyOptimizationResult) -> BridgeResult<Value> {
    let mut output = to_value(result)?;
    set(
        &mut output,
        "best",
        result
            .best
            .as_ref()
            .map(candidate_value)
            .transpose()?
            .unwrap_or(Value::None),
    )?;
    set(
        &mut output,
        "candidates",
        result
            .candidates
            .as_ref()
            .map(|values| {
                Ok::<_, BridgeError>(Value::List(
                    values
                        .iter()
                        .map(candidate_value)
                        .collect::<BridgeResult<_>>()?,
                ))
            })
            .transpose()?
            .unwrap_or(Value::None),
    )?;
    set(
        &mut output,
        "subset_results",
        subsets_value(&result.subset_results)?,
    )?;
    // The custom search reports its selection as an assignment object, as `best.assignment` is.
    set(
        &mut output,
        "selected_assignment",
        result
            .selected_assignment
            .as_ref()
            .map_or(Value::None, assignment_value),
    )?;
    set(
        &mut output,
        "assignment_results",
        Value::List(
            result
                .assignment_results
                .iter()
                .map(|answer| {
                    let mut item = to_value(answer)?;
                    set(
                        &mut item,
                        "assignment",
                        assignment_value(&answer.assignment),
                    )?;
                    Ok(item)
                })
                .collect::<BridgeResult<_>>()?,
        ),
    )?;
    Ok(output)
}
/// Enumerate restricted component assignments under one shared admitted-state budget.
fn restricted(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    to_value(&restricted_assignment_schemes(
        &read::<Vec<usize>>(args.required("n_variants")?)?,
        &read::<Vec<Vec<Vec<bool>>>>(args.required("patterns_by_component")?)?,
        assignment_order(
            args.optional("order")
                .map(Value::as_text)
                .transpose()?
                .unwrap_or("by-groups"),
        )?,
        args.optional("evaluation_budget").map(read).transpose()?,
    )?)
}

/// Enumerate every set partition of `n_variants` variants in the selected order under an optional state budget.
fn enumerate(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    to_value(&enumerate_assignment_schemes(
        args.usize("n_variants")?,
        assignment_order(
            args.optional("order")
                .map(Value::as_text)
                .transpose()?
                .unwrap_or("by-groups"),
        )?,
        args.optional("evaluation_budget").map(read).transpose()?,
    )?)
}

/// Register the native assignment, common-design, grouping, and product-family operations.
pub(super) fn register(registry: &mut Registry) {
    use ParamKind::*;
    registry.register_class(const { Class{name:"AssignmentScheme",doc:"Canonical native product-variant sharing labels. Equal labels share a component design. Factory: AssignmentScheme.canonicalize for arbitrary identifiers.",constructor:Some(Operation{name:"AssignmentScheme",family:"sso_regions",doc:"Validate restricted-growth canonical group labels.",params:&[p("groups",Any)],run:assignment_new}),methods:&[],getters:&[Getter{name:"groups",doc:"Copied canonical labels.",get:groups},Getter{name:"number_of_groups",doc:"Native nonempty group count.",get:number_of_groups},Getter{name:"memberships",doc:"Original variant indices per group.",get:memberships}]} }).expect("unique assignment class");
    registry.register_class(const { Class{name:"AssignmentIterator",doc:"Lazy native partition traversal. Factory: iter_assignment_schemes. __next__ returns None after complete traversal.",constructor: Option::None,methods:&[Method{name:"__iter__",doc:"Return this iterator without collecting it.",params:&[],run:iterator_self},Method{name:"__next__",doc:"Return the next native assignment or None after exhaustion.",params:&[],run:iterator_next}],getters:&[]} }).expect("unique assignment iterator class");
    for operation in const {
        [
            Operation {
                name: "AssignmentScheme.canonicalize",
                family: "sso_regions",
                doc: "Relabel nonnegative identifiers by first appearance, preserving sharing.",
                params: &[p("labels", Any)],
                run: canonicalize,
            },
            Operation {
                name: "iter_assignment_schemes",
                family: "sso_regions",
                doc: "Iterate every canonical native partition lazily with optional complete-group Boolean restrictions.",
                params: &[
                    p("n_variants", UInt),
                    k("order", Text, "by-groups"),
                    k("allowed_patterns", Any, "None"),
                ],
                run: iter_assignments,
            },
            Operation {
                name: "assignment_schemes",
                family: "sso_regions",
                doc: "Collect every canonical native partition. Use iter_assignment_schemes for a prefix.",
                params: &[p("n_variants", UInt), k("order", Text, "by-groups")],
                run: assignments,
            },
            Operation {
                name: "group_intervals",
                family: "sso_regions",
                doc: "Group ordered finite intervals with native minimum-cardinality one-dimensional stabbing.",
                params: &[p("intervals", Any)],
                run: intervals,
            },
            Operation {
                name: "group_boxes",
                family: "sso_regions",
                doc: "Greedily group native boxes per ordered component. Only one-dimensional groups have a minimum-count certificate.",
                params: &[p("boxes", List), o("component_indices", Any, "None")],
                run: box_groups,
            },
            Operation {
                name: "common_bounds",
                family: "sso_regions",
                doc: "Return the box that contains every admissible shared design, or None when no shared design exists.",
                params: &[p("regions", List)],
                run: common_box,
            },
            Operation {
                name: "find_common_design",
                family: "sso_regions",
                doc: "Find a shared native design with authoritative membership and independent final verification. Callback options records append to positional callback arguments. Optimizer scope evaluate takes a raw sample matrix and returns trial records or None when admission stops. options.linear_inequalities and options.linear_equalities ({matrix, rhs}, default None; one column per design coordinate) are hard rows A x <= b and E x = e of every witness within feasibility_tolerance: they qualify the known designs and retained rows, reach the score solver as residual columns, decide each check after the bounds and before membership (rejection reasons nonfinite-linear-residual, linear-inequality, linear-equality; residuals in linear_inequality and linear_equality of the check record), and enter the linear program before physical_linear_inequalities, which only describe the physical constraint.",
                params: &[
                    p("regions", List),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                    k("constraint", Optional(&Callback), "None"),
                    k("constraint_options", Optional(&Record), "None"),
                    k("cancellation", Optional(&Callback), "None"),
                    k("variant_good", Optional(&Callback), "None"),
                    k("variant_bad", Optional(&Callback), "None"),
                    k("optimizer", Optional(&Callback), "None"),
                ],
                run: find_common,
            },
            Operation {
                name: "group_regions",
                family: "sso_regions",
                doc: "Group native regions by explicit clique search or random coverage. Random sampling can change grouping quality; native default clique search stays unchanged. common_options takes the options of find_common_design, with its hard linear rows; a finder witness that violates them is an evaluation error.",
                params: &[
                    p("regions", List),
                    k("method", Text, "clique-auto"),
                    k("common_options", Optional(&Record), "None"),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                    k("constraint", Optional(&Callback), "None"),
                    k("constraint_options", Optional(&Record), "None"),
                    k("cancellation", Optional(&Callback), "None"),
                    k("variant_good", Optional(&Callback), "None"),
                    k("variant_bad", Optional(&Callback), "None"),
                    k("finder", Optional(&Callback), "None"),
                    k("sampler", Optional(&Callback), "None"),
                ],
                run: group_regions,
            },
            Operation {
                name: "validate_component_commonality",
                family: "sso_regions",
                doc: "Validate cardinality-frontier native commonality patterns, retaining conclusive and unresolved evidence. common_options takes the options of find_common_design, with its hard linear rows.",
                params: &[
                    p("regions", List),
                    o("patterns", Any, "None"),
                    k("common_options", Optional(&Record), "None"),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                    k("constraint", Optional(&Callback), "None"),
                    k("constraint_options", Optional(&Record), "None"),
                    k("cancellation", Optional(&Callback), "None"),
                    k("variant_good", Optional(&Callback), "None"),
                    k("variant_bad", Optional(&Callback), "None"),
                    k("finder", Optional(&Callback), "None"),
                ],
                run: commonality,
            },
            Operation {
                name: "optimize_product_family",
                family: "sso_regions",
                doc: "Optimize native packed family costs with separate group inequalities and complete-family residual channels. High-level native local constrained defaults stay unchanged. Final native checks qualify every host proposal. options.assignment_search is exhaustive (default), {genetic: {...}}, or custom. A metaheuristic callback selects custom (another explicit search is an input error) and replaces the outer search: it is called once as metaheuristic(lower_bounds, upper_bounds[, metaheuristic_options]) with index arrays of n - 1 zeros and [1, ..., n - 1] for n products, asks for the cost of one label vector with the scope service sso_regions.assignment_cost(labels) -> real (n - 1 reduced labels inside the bounds or n full labels; +inf for an assignment without a verified design or after a budget or cancellation stop; invalid labels fail the request and the call), and returns {assignment_values, output=None}. The result then reports selected_assignment (an AssignmentScheme) and metaheuristic_output; both are None for the built-in searches. prepared_assignments entries are {assignment, bounds=None, initial_design=None, linear_inequalities=None, linear_equalities=None} on the packed design of the assignment (one block of component coordinates per group); the linear rows ({matrix, rhs}) are hard requirements A x <= b and E x = e of that assignment within the family feasibility_tolerance: the solver receives them, the start and proposal checks apply them after the bounds, and rows that exclude every checked point give a search miss (cost +inf), never a certificate. options.common_design must hold no linear rows (input error), so one family has one set of linear requirements.",
                params: &[
                    p("cost", Callback),
                    k("boxes", Optional(&List), "None"),
                    k("coordinates", Any, "None"),
                    k("regions", Optional(&List), "None"),
                    k("assignments", Optional(&List), "None"),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                    k("constraint", Optional(&Callback), "None"),
                    k("constraint_options", Optional(&Record), "None"),
                    k("family_constraint", Optional(&Callback), "None"),
                    k("family_constraint_options", Optional(&Record), "None"),
                    k("cancellation", Optional(&Callback), "None"),
                    k("variant_good", Optional(&Callback), "None"),
                    k("variant_bad", Optional(&Callback), "None"),
                    k("prepared_assignments", Optional(&List), "None"),
                    k("optimizer", Optional(&Callback), "None"),
                    k("optimizer_options", Optional(&Record), "None"),
                    k("common_optimizer", Optional(&Callback), "None"),
                    k("finder", Optional(&Callback), "None"),
                    k("metaheuristic", Optional(&Callback), "None"),
                    k("metaheuristic_options", Optional(&Record), "None"),
                ],
                run: optimize_family,
            },
            Operation {
                name: "optimize_product_family_runs",
                family: "sso_regions",
                doc: "Run one genetic family search per seed in one call. Later runs reuse the assignments that earlier runs solved, so they report fewer solves, more cache hits, and shorter times. Every solve must draw no random number: differential evolution and host optimizers, which receive a drawn seed, are input errors. prepared_assignments, with their linear rows, act as in optimize_product_family. Return one result per run.",
                params: &[
                    p("cost", Callback),
                    p("seeds", List),
                    k("boxes", Optional(&List), "None"),
                    k("coordinates", Any, "None"),
                    k("regions", Optional(&List), "None"),
                    k("options", Optional(&Record), "None"),
                    k("constraint", Optional(&Callback), "None"),
                    k("constraint_options", Optional(&Record), "None"),
                    k("family_constraint", Optional(&Callback), "None"),
                    k("family_constraint_options", Optional(&Record), "None"),
                    k("cancellation", Optional(&Callback), "None"),
                    k("variant_good", Optional(&Callback), "None"),
                    k("variant_bad", Optional(&Callback), "None"),
                    k("prepared_assignments", Optional(&List), "None"),
                    k("finder", Optional(&Callback), "None"),
                ],
                run: optimize_family_runs,
            },
            Operation {
                name: "enumerate_assignment_schemes",
                family: "sso_regions",
                doc: "Enumerate every set partition of n_variants variants (order by-groups or restricted-growth) as canonical assignments. Return {schemes, complete, stop_reason, visited_states}; with evaluation_budget (None: no limit) the search stops after that many entered states and keeps the prefix it found (complete false, stop_reason evaluation-budget).",
                params: &[
                    p("n_variants", UInt),
                    k("order", Text, "by-groups"),
                    k("evaluation_budget", Optional(&UInt), "None"),
                ],
                run: enumerate,
            },
            Operation {
                name: "restricted_assignment_schemes",
                family: "sso_regions",
                doc: "Enumerate native restricted component assignments under one authoritative admitted-state budget.",
                params: &[
                    p("n_variants", Any),
                    p("patterns_by_component", List),
                    k("order", Text, "by-groups"),
                    k("evaluation_budget", Optional(&UInt), "None"),
                ],
                run: restricted,
            },
        ]
    } {
        registry
            .register_operation(operation)
            .expect("unique native family operation");
    }
}
