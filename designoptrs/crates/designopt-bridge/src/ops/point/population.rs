//! Seeded native scalar population optimization and strict method-specific controls.

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_core::DesignBox;
use designopt_point::population::*;
use designopt_point::{EvaluationBudget, EvaluationLedger};
use ndarray::{Array1, Array2};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

named_enum!(InvalidObjectivePolicy { "error" => Error, "positive-infinity" => PositiveInfinity, "reject" => Reject });
named_enum!(PopulationSampling { "uniform" => Uniform, "latin-hypercube" => LatinHypercube });
named_enum!(DifferentialCrossover { "whole-vector" => WholeVector, "binomial" => Binomial });
named_enum!(DifferentialEvolutionControl { "fixed" => Fixed, "jde" => Jde, "sade" => Sade });
named_enum!(SwarmCoefficients { "fixed" => Fixed, "signed-uniform" => SignedUniform, "positive-uniform" => PositiveUniform });
option_record!(LaplaceCrossoverOptions, "crossover_options" { location, scale, integer_scale });
option_record!(PowerMutationOptions, "mutation_options" { exponent, integer_exponent });
option_record!(PopulationHistoryOptions, "population history" { retain, stride, limit, populations, algorithm_details });

impl FromValue for EvaluationLedger {
    /// Own one native total-row ledger from a strict integer-or-None total field.
    fn read(value: &Value) -> BridgeResult<Self> {
        Args::options(value, "evaluation_budget", &["total"])?;
        let total = value
            .field("total")?
            .map(Option::<usize>::read)
            .transpose()?
            .flatten();
        Ok(Self::new(EvaluationBudget { total }))
    }
}
impl FromValue for VelocityBounds {
    /// Accept a real magnitude, rank-zero real array, coordinate vector, or explicit lower/upper record.
    fn read(value: &Value) -> BridgeResult<Self> {
        match value {
            Value::Record(_) => {
                Args::options(value, "velocity bounds", &["lower", "upper"])?;
                Ok(Self::Explicit {
                    lower: Array1::read(field(value, "lower")?)?,
                    upper: Array1::read(field(value, "upper")?)?,
                })
            }
            Value::RealArray { shape, data } if shape.is_empty() => Ok(Self::Magnitude(data[0])),
            Value::RealArray { .. } => Ok(Self::PerCoordinate(Array1::read(value)?)),
            _ => Ok(Self::Magnitude(value.as_real()?)),
        }
    }
}

/// Read only the default convergence tolerance. Reject unrelated fields before model work.
pub(super) fn convergence(value: Option<&Value>) -> BridgeResult<Option<f64>> {
    let Some(value) = value else {
        return Ok(None);
    };
    Args::options(value, "default convergence criterion", &["tolerance"])?;
    let tolerance = value.field("tolerance")?.map(Value::as_real).transpose()?;
    if tolerance.is_some_and(|value| !value.is_finite() || value < 0.0) {
        return Err(BridgeError::invalid(
            "convergence tolerance must be finite and nonnegative",
        ));
    }
    Ok(tolerance)
}

/// Override shared controls in the owning algorithm's native PopulationOptions defaults.
pub(super) fn population_options(
    value: &Value,
    options: &mut PopulationOptions,
) -> BridgeResult<()> {
    for (name, value) in Args::options(
        value,
        "population",
        &[
            "population_size",
            "max_iterations",
            "max_evaluations",
            "evaluation_budget",
            "convergence_options",
            "population_tolerance",
            "retain_populations",
            "invalid_objective",
            "sampling",
            "history",
            "objective_threshold",
        ],
    )? {
        match name.as_str() {
            "population_size" => options.population_size = usize::read(value)?,
            "max_iterations" => options.max_iterations = usize::read(value)?,
            "max_evaluations" => options.max_evaluations = Option::<usize>::read(value)?,
            "evaluation_budget" => {
                options.evaluation_ledger = Option::<EvaluationLedger>::read(value)?
            }
            "convergence_options" => options.convergence_tolerance = convergence(Some(value))?,
            "population_tolerance" => options.population_tolerance = Option::<f64>::read(value)?,
            "retain_populations" => options.retain_populations = bool::read(value)?,
            "invalid_objective" => options.invalid_objective = InvalidObjectivePolicy::read(value)?,
            "sampling" => options.sampling = PopulationSampling::read(value)?,
            "history" => options.history = PopulationHistoryOptions::read(value)?,
            "objective_threshold" => options.objective_threshold = Option::<f64>::read(value)?,
            _ => unreachable!("validated population control"),
        }
    }
    Ok(())
}

/// Parse all scalar method controls while preserving each method's native population-size default.
pub(super) fn scalar_options(
    method: &str,
    value: Option<&Value>,
) -> BridgeResult<(
    DifferentialEvolutionOptions,
    ParticleSwarmOptions,
    GeneticAlgorithmOptions,
)> {
    let mut differential = DifferentialEvolutionOptions::default();
    let mut swarm = ParticleSwarmOptions::default();
    let mut genetic = GeneticAlgorithmOptions::default();
    if let Some(value) = value {
        if value.field("mutation")?.is_some() && value.field("gaussian_mutation_scale")?.is_some() {
            return Err(BridgeError::invalid(
                "mutation and gaussian_mutation_scale select different mutation policies",
            ));
        }
        if value
            .field("rank_fitness")?
            .map(Value::as_bool)
            .transpose()?
            .unwrap_or(false)
            && value.field("fitness_exponent")?.is_some()
        {
            return Err(BridgeError::invalid(
                "rank_fitness=True and fitness_exponent select different fitness policies",
            ));
        }
        for (name, value) in value.as_record()? {
            match (method, name.as_str()) {
                (_, "population") => population_options(
                    value,
                    match designopt_core::choice!(
                        method,
                        ["differential-evolution", "particle-swarm"]
                    ) {
                        Some("differential-evolution") => &mut differential.population,
                        Some("particle-swarm") => &mut swarm.population,
                        _ => &mut genetic.population,
                    },
                )?,
                ("differential-evolution", "mutation_factor") => {
                    differential.mutation_factor = f64::read(value)?
                }
                ("differential-evolution", "crossover_probability") => {
                    differential.crossover_probability = f64::read(value)?
                }
                ("differential-evolution", "crossover") => {
                    differential.crossover = DifferentialCrossover::read(value)?
                }
                ("differential-evolution", "control") => {
                    differential.control = DifferentialEvolutionControl::read(value)?
                }
                ("differential-evolution", "learning_period") => {
                    differential.learning_period = usize::read(value)?
                }
                ("differential-evolution", "retain_adaptation") => {
                    differential.retain_adaptation = bool::read(value)?
                }
                ("particle-swarm", "inertia") => swarm.inertia = f64::read(value)?,
                ("particle-swarm", "cognitive") => swarm.cognitive = f64::read(value)?,
                ("particle-swarm", "social") => swarm.social = f64::read(value)?,
                ("particle-swarm", "coefficients") => {
                    swarm.coefficients = SwarmCoefficients::read(value)?
                }
                ("particle-swarm", "velocity_bounds") => {
                    swarm.velocity_bounds = VelocityBounds::read(value)?
                }
                ("genetic-algorithm", "crossover_rate") => {
                    genetic.crossover_rate = f64::read(value)?
                }
                ("genetic-algorithm", "mutation_rate") => genetic.mutation_rate = f64::read(value)?,
                ("genetic-algorithm", "maximum_population_age") => {
                    genetic.maximum_population_age = usize::read(value)?
                }
                ("genetic-algorithm", "reuse_equal_designs") => {
                    genetic.reuse_equal_designs = bool::read(value)?
                }
                ("genetic-algorithm", "fitness_exponent") => {
                    genetic.fitness = GeneticFitness::Normalized {
                        exponent: f64::read(value)?,
                    }
                }
                ("genetic-algorithm", "rank_fitness") => {
                    if bool::read(value)? {
                        genetic.fitness = GeneticFitness::Rank;
                    }
                }
                ("genetic-algorithm", "tournament_size") => {
                    genetic.selection = GeneticSelection::Tournament {
                        size: usize::read(value)?,
                    }
                }
                ("genetic-algorithm", "crossover") => {
                    genetic.crossover = match designopt_core::choice!(
                        value.as_text()?,
                        ["heuristic", "arithmetic", "variable-exchange", "laplace"]
                    ) {
                        Some("heuristic") => GeneticCrossover::Heuristic,
                        Some("arithmetic") => GeneticCrossover::Arithmetic,
                        Some("variable-exchange") => GeneticCrossover::VariableExchange,
                        Some("laplace") => {
                            GeneticCrossover::Laplace(LaplaceCrossoverOptions::default())
                        }
                        _ => {
                            return Err(BridgeError::invalid(
                                "genetic crossover must be heuristic, arithmetic, variable-exchange or laplace",
                            ));
                        }
                    };
                }
                ("genetic-algorithm", "mutation") => {
                    genetic.mutation =
                        match designopt_core::choice!(value.as_text()?, ["uniform", "power"]) {
                            Some("uniform") => GeneticMutation::UniformCoordinate,
                            Some("power") => {
                                GeneticMutation::Power(PowerMutationOptions::default())
                            }
                            _ => {
                                return Err(BridgeError::invalid(
                                    "mutation must be uniform or power",
                                ));
                            }
                        };
                }
                // Read operator parameters after the choices, independent of record order.
                ("genetic-algorithm", "crossover_options" | "mutation_options") => {}
                ("genetic-algorithm", "gaussian_mutation_scale") => {
                    genetic.mutation = GeneticMutation::Gaussian {
                        relative_scale: f64::read(value)?,
                    }
                }
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown {method} option: {name}"
                    )));
                }
            }
        }
        if let Some(parameters) = value.field("crossover_options")? {
            let GeneticCrossover::Laplace(options) = &mut genetic.crossover else {
                return Err(BridgeError::invalid(
                    "crossover_options requires laplace crossover",
                ));
            };
            *options = LaplaceCrossoverOptions::read(parameters)?;
        }
        if let Some(parameters) = value.field("mutation_options")? {
            let GeneticMutation::Power(options) = &mut genetic.mutation else {
                return Err(BridgeError::invalid(
                    "mutation_options requires power mutation",
                ));
            };
            *options = PowerMutationOptions::read(parameters)?;
        }
    }
    Ok((differential, swarm, genetic))
}

/// Add binding-owned seed provenance and preserve absent native qualification as feasible=None.
pub(super) fn result(value: Value, method: &str, seed: u64) -> Value {
    let Value::Record(mut entries) = value else {
        unreachable!("population result record")
    };
    let available = entries
        .iter()
        .find(|(key, _)| key == "qualification_available")
        .map(|(_, value)| matches!(value, Value::Bool(true)))
        .unwrap_or(false);
    if !available && let Some((_, feasible)) = entries.iter_mut().find(|(key, _)| key == "feasible")
    {
        *feasible = Value::None;
    }
    entries.push(("method".into(), method.value()));
    entries.push(("seed".into(), seed.value()));
    entries.push((
        "random_algorithm".into(),
        "ChaCha8Rng (rand_chacha 0.9)".value(),
    ));
    Value::Record(entries)
}

/// Run one native scalar population method with independent velocity sampling and progress.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let method = args.text("method")?;
    let method = designopt_core::choice!(
        method,
        [
            "particle-swarm",
            "differential-evolution",
            "genetic-algorithm"
        ]
    )
    .unwrap_or(method);
    if !matches!(
        method,
        "differential-evolution" | "particle-swarm" | "genetic-algorithm"
    ) {
        return Err(BridgeError::invalid(
            "method must be differential-evolution, particle-swarm, or genetic-algorithm",
        ));
    }
    let (mut differential, mut swarm, mut genetic) =
        scalar_options(method, args.optional("options"))?;
    if let Some(value) = args.optional("convergence_options") {
        let tolerance = convergence(Some(value))?;
        differential.population.convergence_tolerance = tolerance;
        swarm.population.convergence_tolerance = tolerance;
        genetic.population.convergence_tolerance = tolerance;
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
    let payload = args
        .optional("velocity_sampling_options")
        .cloned()
        .unwrap_or_else(|| Value::Record(vec![]));
    payload.as_record()?;
    let domain = design_box(args.required("bounds")?)?;
    let initial = optional::<Array2<f64>>(args, "initial")?;
    let seed = optional(args, "seed")?.unwrap_or(0);
    let objective = args.callback("objective")?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: vectorized(args)?,
    };
    let mut observer = |record: &PopulationIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let mut sampler = |limits: &DesignBox, count: usize, rng: &mut dyn RngCore| {
        callbacks.call::<Array2<f64>>(
            velocity.expect("supplied velocity sampler"),
            vec![
                limits.lower().value(),
                limits.upper().value(),
                count.value(),
                rng.next_u64().value(),
                payload.clone(),
            ],
            None,
        )
    };
    let progress = progress.map(|_| &mut observer as &mut PopulationProgressCallback<'_>);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let native = match designopt_core::choice!(method, ["differential-evolution", "particle-swarm"])
    {
        Some("differential-evolution") => differential_evolution(
            &mut scalar,
            &domain,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &differential,
            progress,
        ),
        Some("particle-swarm") => particle_swarm_with_velocity_sampling(
            &mut scalar,
            &domain,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &swarm,
            velocity.map(|_| &mut sampler as &mut PopulationSamplingCallback<'_>),
            progress,
        ),
        _ => genetic_algorithm(
            &mut scalar,
            &domain,
            initial.as_ref().map(|array| array.view()),
            &mut rng,
            &genetic,
            progress,
        ),
    };
    Ok(result(callbacks.finish(native)?.value(), method, seed))
}

/// Register explicit scalar population search. Spread convergence does not establish stationarity.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "optimize_population",
        const {
            &[
                p("method", K::Text),
                p("objective", K::Callback),
                p("bounds", K::Object),
                k("initial", K::Any, "None"),
                k("seed", K::UInt, "0"),
                k("options", K::Any, "None"),
                k("convergence_options", K::Any, "None"),
                k("velocity_sampling", K::Any, "None"),
                k("velocity_sampling_options", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Run native differential-evolution, particle-swarm, or genetic-algorithm with preserved method defaults. Return actual counts, seed provenance, optional populations and variation diagnostics. Velocity sampling receives lower, upper, count, child_seed, payload. With vectorized=True the objective receives one matrix of design rows per generation and returns one value per row. Population options accept objective_threshold (None disables it; the run stops when its best acceptable member reaches the target). Differential evolution accepts control ('fixed', 'jde', or 'sade'). Adaptive controls require binomial crossover. SaDE requires at least six members and default mutation and crossover parameters. It accepts a positive learning_period (default 50). Set retain_adaptation to keep trial controls and learning diagnostics with algorithm details. Differential-evolution details report base_vectors, difference_vectors, recombination_factors, and trial_evaluations. Genetic details report crossover_factors and mutation_factors. Results report initial_rng_state {seed, stream, word_pos}, the generator before the first draw.",
        solve,
    );
}
