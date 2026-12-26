//! Scalar and Pareto population workflows over physical and integer domains.

use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallbackRef, ParamKind as K, Registry, Value,
};
use designopt_core::DesignBox;
use designopt_point::population::*;
use ndarray::{Array1, Array2, ArrayView2};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

named_enum!(IntegerProjection { "ties-to-even" => TiesToEven, "ties-away-from-zero" => TiesAwayFromZero });
named_enum!(InfeasibleSpreadPolicy { "continue-search" => ContinueSearch, "stop-with-evidence" => StopWithEvidence });
named_enum!(SamplingOutsidePolicy { "reject" => Reject, "sweep" => Sweep });
named_enum!(InfeasibleObjectiveEvaluation { "evaluate" => Evaluate, "skip" => Skip });
option_record!(PopulationFeasibilityOptions, "population feasibility" { max_constraint_evaluations,
    integer_projection, infeasible_spread, infeasible_objective, reuse_equal_designs,
    constraint_selection, retain_evaluations });
option_record!(DirectSamplingOptions, "direct sampling control" { outside_points });

impl FromValue for ConstraintSelection {
    /// Read the name `feasible-first` (the default) or `scalar-merit` under the choice-name rule of `designopt_core::choice_names`.
    fn read(value: &Value) -> BridgeResult<Self> {
        ConstraintSelection::from_name(value.as_text()?).ok_or_else(|| {
            BridgeError::invalid("constraint_selection must be feasible-first or scalar-merit")
        })
    }
}

impl ToValue for ParetoViolationTies {
    fn value(&self) -> Value {
        match self {
            Self::Exact => Value::Record(vec![("kind".into(), "exact".value())]),
            Self::Relative { relative, absolute } => Value::Record(vec![
                ("kind".into(), "relative".value()),
                ("relative".into(), relative.value()),
                ("absolute".into(), absolute.value()),
            ]),
        }
    }
}
impl FromValue for ParetoViolationTies {
    /// Preserve exact ties or explicit relative/absolute controls without changing native tie defaults.
    fn read(value: &Value) -> BridgeResult<Self> {
        Args::options(value, "violation_ties", &["kind", "relative", "absolute"])?;
        match value
            .field("kind")?
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("relative")
        {
            "exact" => {
                if value.field("relative")?.is_some() || value.field("absolute")?.is_some() {
                    return Err(BridgeError::invalid(
                        "exact violation ties do not accept relative or absolute controls",
                    ));
                }
                Ok(Self::Exact)
            }
            "relative" => Ok(Self::Relative {
                relative: value
                    .field("relative")?
                    .map(Value::as_real)
                    .transpose()?
                    .unwrap_or(1e-5),
                absolute: value
                    .field("absolute")?
                    .map(Value::as_real)
                    .transpose()?
                    .unwrap_or(1e-8),
            }),
            _ => Err(BridgeError::invalid(
                "violation_ties.kind must be exact or relative",
            )),
        }
    }
}

/// Read one optional callback in an operator record, accepting explicit None as unavailable.
fn operator(value: Option<&Value>, name: &str) -> BridgeResult<Option<CallbackRef>> {
    value
        .map(|value| value.field(name))
        .transpose()?
        .flatten()
        .filter(|value| !matches!(value, Value::None))
        .map(|value| value.as_callback().cloned())
        .transpose()
}

/// Canonical names of the domain population methods, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const DOMAIN_POPULATION_METHOD_NAMES: &[&str] = &[
    "controlled-random-search",
    "esch",
    "stochastic-ranking-evolution-strategy",
    "natural-evolution-strategy",
    "artificial-bee-colony",
    "ant-colony",
    "covariance-matrix-adaptation",
    "genetic-algorithm",
    "sampling",
    "particle-swarm",
    "differential-evolution",
];

/// Run one native scalar physical-domain method, with all optional collaborators retained.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let method = args.text("method")?;
    let method =
        designopt_core::choice!(method, DOMAIN_POPULATION_METHOD_NAMES).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "domain population method",
                method,
                DOMAIN_POPULATION_METHOD_NAMES,
            ))
        })?;
    let initial = optional::<Array2<f64>>(args, "initial")?;
    let mean = optional::<Array1<f64>>(args, "initial_mean")?;
    if (method == "covariance-matrix-adaptation") != mean.is_some() {
        return Err(BridgeError::invalid(
            "initial_mean is required only for covariance-matrix-adaptation",
        ));
    }
    if method == "covariance-matrix-adaptation" && initial.is_some() {
        return Err(BridgeError::invalid(
            "CMA uses initial_mean rather than initial rows",
        ));
    }
    if method != "genetic-algorithm" && args.optional("operators").is_some() {
        return Err(BridgeError::invalid(
            "operators require method=genetic-algorithm",
        ));
    }
    if method != "sampling" && args.optional("direct").is_some() {
        return Err(BridgeError::invalid(
            "direct controls require method=sampling",
        ));
    }
    let objective = args.callback("objective")?;
    let constraints = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?;
    if constraints.is_none()
        && (args.optional("inequality_tolerances").is_some()
            || args.optional("equality_tolerances").is_some())
    {
        return Err(BridgeError::invalid(
            "residual tolerances require constraints",
        ));
    }
    let sampling = args
        .optional("sampling")
        .map(Value::as_callback)
        .transpose()?;
    let convergence = args
        .optional("convergence")
        .map(Value::as_callback)
        .transpose()?;
    let convergence_options = args.optional("convergence_options");
    if let Some(value) = convergence_options {
        value.as_record()?;
    }
    if matches!(
        method,
        "controlled-random-search"
            | "esch"
            | "stochastic-ranking-evolution-strategy"
            | "natural-evolution-strategy"
            | "artificial-bee-colony"
            | "ant-colony"
    ) {
        if convergence.is_some() || convergence_options.is_some() {
            return Err(BridgeError::invalid(format!(
                "{method} does not accept convergence or convergence_options"
            )));
        }
        if args.optional("velocity_sampling_options").is_some() {
            return Err(BridgeError::invalid(
                "velocity_sampling_options requires particle-swarm",
            ));
        }
    }
    if matches!(method, "ant-colony" | "esch") && sampling.is_some() {
        return Err(BridgeError::invalid(format!(
            "{method} does not accept a sampling callback"
        )));
    }
    if convergence_options.is_some() && method == "sampling" {
        return Err(BridgeError::invalid(
            "direct sampling uses threshold or exhaustion, not convergence_options",
        ));
    }
    if convergence_options.is_some()
        && convergence.is_none()
        && method == "covariance-matrix-adaptation"
    {
        return Err(BridgeError::invalid(
            "CMA default convergence uses point_tolerance and objective_tolerance",
        ));
    }
    let velocity = args
        .optional("velocity_sampling")
        .map(Value::as_callback)
        .transpose()?;
    if velocity.is_some() && method != "particle-swarm" {
        return Err(BridgeError::invalid(
            "velocity_sampling requires particle-swarm",
        ));
    }
    let velocity_payload = args
        .optional("velocity_sampling_options")
        .cloned()
        .unwrap_or_else(|| Value::Record(vec![]));
    velocity_payload.as_record()?;
    let operators = args.optional("operators");
    if let Some(value) = operators {
        Args::options(
            value,
            "genetic operators",
            &["fitness", "selection", "crossover", "mutation"],
        )?;
    }
    let fitness = operator(operators, "fitness")?;
    let selection = operator(operators, "selection")?;
    let crossover = operator(operators, "crossover")?;
    let mutation = operator(operators, "mutation")?;
    let domain = design_box(args.required("bounds")?)?;
    let (record, evaluation) = super::merit::split_evaluation(args.optional("feasibility"))?;
    let mut feasibility = record
        .as_ref()
        .map(PopulationFeasibilityOptions::read)
        .transpose()?
        .unwrap_or_default();
    let extension = optional::<DirectSamplingOptions>(args, "direct")?.unwrap_or_default();
    let scalar_method = matches!(
        method,
        "differential-evolution" | "particle-swarm" | "genetic-algorithm"
    );
    let (mut differential, mut swarm, mut genetic) = super::population::scalar_options(
        method,
        if scalar_method {
            args.optional("options")
        } else {
            None
        },
    )?;
    if convergence.is_none() && convergence_options.is_some() {
        let tolerance = super::population::convergence(convergence_options)?;
        differential.population.convergence_tolerance = tolerance;
        swarm.population.convergence_tolerance = tolerance;
        genetic.population.convergence_tolerance = tolerance;
    }
    let covariance = if method == "covariance-matrix-adaptation" {
        options::<CovarianceMatrixAdaptationOptions>(args)?
    } else {
        CovarianceMatrixAdaptationOptions::default()
    };
    let brute = if method == "sampling" {
        options::<BruteForceOptions>(args)?
    } else {
        BruteForceOptions::default()
    };
    let callbacks = std::rc::Rc::new(Callbacks::new(context));
    // The merit policy holds host callbacks, so it is read once the callback owner exists.
    feasibility.evaluation = super::merit::evaluation_options(evaluation.as_ref(), &callbacks)?;
    let rows = vectorized(args)?;
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: rows,
    };
    let mut residual = constraints.map(|callback| HostConstraints {
        callbacks: &callbacks,
        callback,
        vectorized: rows,
    });
    let integer_variables = optional::<Vec<usize>>(args, "integer_variables")?.unwrap_or_default();
    let mut nonlinear = if let Some(residual) = residual.as_mut() {
        Some(super::constrained::nonlinear_constraints(args, residual)?)
    } else {
        super::constrained::reject_unused_tolerances(args)?;
        None
    };
    let mut problem = PopulationProblem::new(&mut scalar, &domain);
    problem.constraints = nonlinear.as_mut();
    problem.integer_variables = integer_variables;
    let mut sampler = |bounds: &DesignBox, count: usize, rng: &mut dyn RngCore| {
        callbacks.call::<Array2<f64>>(
            sampling.expect("supplied sampler"),
            vec![
                bounds.lower().value(),
                bounds.upper().value(),
                count.value(),
                rng.next_u64().value(),
            ],
            None,
        )
    };
    let mut stop = |state: &PopulationConvergenceState<'_>| {
        callbacks.call::<bool>(
            convergence.expect("supplied convergence"),
            vec![
                state.value(),
                convergence_options
                    .cloned()
                    .unwrap_or_else(|| Value::Record(vec![])),
            ],
            None,
        )
    };
    let mut velocity_sampler = |bounds: &DesignBox, count: usize, rng: &mut dyn RngCore| {
        callbacks.call::<Array2<f64>>(
            velocity.expect("supplied velocity sampler"),
            vec![
                bounds.lower().value(),
                bounds.upper().value(),
                count.value(),
                rng.next_u64().value(),
                velocity_payload.clone(),
            ],
            None,
        )
    };
    let mut hooks = PopulationCallbacks {
        sampling: sampling.map(|_| &mut sampler as &mut PopulationSamplingCallback<'_>),
        convergence: convergence.map(|_| &mut stop as &mut PopulationConvergenceCallback<'_>),
        velocity_sampling: velocity
            .map(|_| &mut velocity_sampler as &mut PopulationSamplingCallback<'_>),
    };
    let mut fitness_callback = |values: &[Option<f64>]| {
        callbacks.call::<Vec<f64>>(
            fitness.as_ref().expect("supplied fitness"),
            vec![values.value()],
            None,
        )
    };
    let mut selection_callback = |values: &[f64], count: usize, rng: &mut dyn RngCore| {
        callbacks.call::<Vec<[usize; 2]>>(
            selection.as_ref().expect("supplied selection"),
            vec![values.value(), count.value(), rng.next_u64().value()],
            None,
        )
    };
    let mut crossover_callback = |one: ArrayView2<'_, f64>,
                                  two: ArrayView2<'_, f64>,
                                  first: &[f64],
                                  second: &[f64],
                                  rng: &mut dyn RngCore| {
        callbacks.call::<(Array2<f64>, Array2<f64>)>(
            crossover.as_ref().expect("supplied crossover"),
            vec![
                one.value(),
                two.value(),
                first.value(),
                second.value(),
                rng.next_u64().value(),
            ],
            None,
        )
    };
    let mut mutation_callback =
        |points: ArrayView2<'_, f64>, bounds: &DesignBox, rng: &mut dyn RngCore| {
            callbacks.call::<Array2<f64>>(
                mutation.as_ref().expect("supplied mutation"),
                vec![
                    points.value(),
                    bounds.lower().value(),
                    bounds.upper().value(),
                    rng.next_u64().value(),
                ],
                None,
            )
        };
    let mut genetic_operators = GeneticOperators {
        fitness: fitness
            .as_ref()
            .map(|_| &mut fitness_callback as &mut GeneticFitnessCallback<'_>),
        selection: selection
            .as_ref()
            .map(|_| &mut selection_callback as &mut GeneticSelectionCallback<'_>),
        crossover: crossover
            .as_ref()
            .map(|_| &mut crossover_callback as &mut GeneticCrossoverCallback<'_>),
        mutation: mutation
            .as_ref()
            .map(|_| &mut mutation_callback as &mut GeneticMutationCallback<'_>),
    };
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let mut observer = |record: &FeasiblePopulationIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let progress = progress.map(|_| &mut observer as &mut FeasiblePopulationProgressCallback<'_>);
    let seed = optional(args, "seed")?.unwrap_or(0);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = match method {
        "esch" => esch(
            &mut problem,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &options::<EschOptions>(args)?,
            &feasibility,
            &mut hooks,
            progress,
        ),
        "controlled-random-search" => controlled_random_search(
            &mut problem,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &options::<ControlledRandomSearchOptions>(args)?,
            &feasibility,
            &mut hooks,
            progress,
        ),
        "stochastic-ranking-evolution-strategy" => stochastic_ranking_evolution_strategy(
            &mut problem,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &options::<StochasticRankingEvolutionStrategyOptions>(args)?,
            &feasibility,
            &mut hooks,
            progress,
        ),
        "natural-evolution-strategy" => natural_evolution_strategy(
            &mut problem,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &options::<NaturalEvolutionStrategyOptions>(args)?,
            &feasibility,
            &mut hooks,
            progress,
        ),
        "artificial-bee-colony" => artificial_bee_colony(
            &mut problem,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &options::<ArtificialBeeColonyOptions>(args)?,
            &feasibility,
            &mut hooks,
            progress,
        ),
        "ant-colony" => ant_colony(
            &mut problem,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &options::<AntColonyOptions>(args)?,
            &feasibility,
            progress,
        ),
        "differential-evolution" => differential_evolution_with_callbacks(
            &mut problem,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &differential,
            &feasibility,
            &mut hooks,
            progress,
        ),
        "particle-swarm" => particle_swarm_with_callbacks(
            &mut problem,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &swarm,
            &feasibility,
            &mut hooks,
            progress,
        ),
        "genetic-algorithm" => genetic_algorithm_with_callbacks(
            &mut problem,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &genetic,
            &feasibility,
            &mut hooks,
            &mut genetic_operators,
            progress,
        ),
        "covariance-matrix-adaptation" => covariance_matrix_adaptation_with_callbacks(
            &mut problem,
            mean.as_ref().expect("validated mean").view(),
            &mut rng,
            &covariance,
            &feasibility,
            &mut hooks,
            progress,
        ),
        "sampling" => brute_force_sampling_with_callbacks(
            &mut problem,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &brute,
            &feasibility,
            &extension,
            &mut hooks,
            progress,
        ),
        _ => unreachable!("validated domain population method"),
    };
    Ok(super::population::result(
        callbacks.finish(result)?.value(),
        method,
        seed,
    ))
}

/// Run native physical-domain Pareto search and retain independent observed/archive verification evidence.
fn pareto(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let settings = options::<ParetoSearchOptions>(args)?;
    let (record, evaluation) = super::merit::split_evaluation(args.optional("feasibility"))?;
    let mut feasibility = record
        .as_ref()
        .map(PopulationFeasibilityOptions::read)
        .transpose()?
        .unwrap_or_default();
    let ties = optional::<ParetoViolationTies>(args, "violation_ties")?.unwrap_or_default();
    let bounds = design_box(args.required("bounds")?)?;
    let initial = optional::<Array2<f64>>(args, "initial")?;
    let objective = args.callback("objective")?;
    let constraints = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?;
    if constraints.is_none()
        && (args.optional("inequality_tolerances").is_some()
            || args.optional("equality_tolerances").is_some())
    {
        return Err(BridgeError::invalid(
            "residual tolerances require constraints",
        ));
    }
    let sampling = args
        .optional("sampling")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = std::rc::Rc::new(Callbacks::new(context));
    feasibility.evaluation = super::merit::evaluation_options(evaluation.as_ref(), &callbacks)?;
    let rows = vectorized(args)?;
    let mut vector = HostMultiObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: rows,
    };
    let mut residual = constraints.map(|callback| HostConstraints {
        callbacks: &callbacks,
        callback,
        vectorized: rows,
    });
    let integer_variables = optional::<Vec<usize>>(args, "integer_variables")?.unwrap_or_default();
    let mut nonlinear = if let Some(residual) = residual.as_mut() {
        Some(super::constrained::nonlinear_constraints(args, residual)?)
    } else {
        super::constrained::reject_unused_tolerances(args)?;
        None
    };
    let mut problem = ParetoProblem::new(&mut vector, &bounds);
    problem.constraints = nonlinear.as_mut();
    problem.integer_variables = integer_variables;
    problem.violation_ties = ties;
    let mut sampler = |bounds: &DesignBox, count: usize, rng: &mut dyn RngCore| {
        callbacks.call::<Array2<f64>>(
            sampling.expect("supplied sampler"),
            vec![
                bounds.lower().value(),
                bounds.upper().value(),
                count.value(),
                rng.next_u64().value(),
            ],
            None,
        )
    };
    let mut hooks = PopulationCallbacks {
        sampling: sampling.map(|_| &mut sampler as &mut PopulationSamplingCallback<'_>),
        convergence: None,
        velocity_sampling: None,
    };
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let mut observer = |record: &FeasibleParetoIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let seed = optional(args, "seed")?.unwrap_or(0);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = pareto_search_with_callbacks(
        &mut problem,
        initial.as_ref().map(|array| array.view()),
        &mut rng,
        &settings,
        &feasibility,
        &mut hooks,
        progress.map(|_| &mut observer as &mut FeasibleParetoProgressCallback<'_>),
    );
    Ok(super::population::result(
        callbacks.finish(result)?.value(),
        "pareto-search",
        seed,
    ))
}

/// Register native physical-domain scalar and Pareto workflows with every documented collaborator.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "optimize_population_domain",
        const {
            &[
                p("method", K::Text),
                p("objective", K::Callback),
                p("bounds", K::Object),
                k("initial", K::Any, "None"),
                k("initial_mean", K::Any, "None"),
                k("constraints", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("integer_variables", K::Any, "None"),
                k("seed", K::UInt, "0"),
                k("options", K::Any, "None"),
                k("feasibility", K::Any, "None"),
                k("sampling", K::Any, "None"),
                k("convergence", K::Any, "None"),
                k("convergence_options", K::Any, "None"),
                k("velocity_sampling", K::Any, "None"),
                k("velocity_sampling_options", K::Any, "None"),
                k("operators", K::Any, "None"),
                k("direct", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Run native scalar population methods with physical constraints and integer projection. Preserve objective-before-combined-constraint order, actual budgets, retained witnesses, unavailable qualification, and all histories. Custom convergence receives (state, options_record); custom samplers and operators receive native child seeds. With vectorized=True the objective and constraints receive one matrix of design rows per batch; the objective returns one value per row and the constraints return one residual reply per row. feasibility accepts constraint_selection (feasible-first, the default, or scalar-merit), evaluation (an EvaluationOptions merit record), and retain_evaluations. Candidates report merit and evaluation, iterations report best_merit and evaluation, and results report constraint_violation, best_merit, final_evaluation, and initial_rng_state.",
        solve,
    );
    add(
        registry,
        "pareto_search_domain",
        const {
            &[
                p("objective", K::Callback),
                p("bounds", K::Object),
                k("initial", K::Any, "None"),
                k("constraints", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("integer_variables", K::Any, "None"),
                k("seed", K::UInt, "0"),
                k("options", K::Any, "None"),
                k("feasibility", K::Any, "None"),
                k("violation_ties", K::Any, "None"),
                k("sampling", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Run native constrained Pareto search. Return selected archive, observed archive, verification completeness/rejections, exact counts, physical-domain evidence, and retained selection diagnostics. No global-optimality certificate. With vectorized=True the objective and constraints receive one matrix of design rows per batch; the objective returns one objective row per design and the constraints return one residual reply per row. feasibility accepts constraint_selection, evaluation, and retain_evaluations. Iterations report offspring, and results report constraint_violation and initial_rng_state.",
        pareto,
    );
}
