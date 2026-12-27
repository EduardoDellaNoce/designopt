//! Native covariance adaptation, direct sampling, and vector-objective Pareto search.

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, Param, ParamKind as K, Registry, Value};
use designopt_core::parallel::WorkerCount;
use designopt_point::population::*;
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

named_enum!(CovarianceBoundaryRepair { "mirrored" => Mirrored, "clipped" => Clipped });
named_enum!(CovarianceMode { "full" => Full, "diagonal" => Diagonal });
named_enum!(CmaRestarts { "none" => None, "ipop" => Ipop, "bipop" => Bipop });
option_alias_record!(CovarianceMatrixAdaptationOptions, "covariance-adaptation" {
    "restarts" => restarts, "max_restarts" => max_restarts,
    "covariance" => covariance,
    "max_iterations" => max_iterations, "max_evaluations" => max_evaluations,
    "population_size" => population_size, "initial_step_size" => initial_step_size,
    "point_tolerance" => point_tolerance, "objective_tolerance" => objective_tolerance,
    "boundary_repair" => boundary_repair, "history" => history, "invalid_objective" => invalid_objective,
    "retain_populations" => retain_populations, "evaluation_budget" => evaluation_ledger });
option_alias_record!(BruteForceOptions, "brute-force" {
    "max_evaluations" => max_evaluations, "batch_size" => batch_size, "objective_threshold" => objective_threshold,
    "initial_designs" => initial_designs, "history" => history, "sampling" => sampling, "invalid_objective" => invalid_objective,
    "retain_populations" => retain_populations, "evaluation_budget" => evaluation_ledger,
    "lazy_sampling" => lazy_sampling });
named_enum!(ParetoSurvival {
    "crowding" => Crowding, "reference-directions" => ReferenceDirections,
    "reference-points" => ReferencePoints, "adaptive-geometry" => AdaptiveGeometry
});
option_alias_record!(ParetoSearchOptions, "Pareto" {
    "survival" => survival, "reference_directions" => reference_directions,
    "aspiration_points" => aspiration_points, "epsilon" => epsilon,
    "population_size" => population_size, "offspring_size" => offspring_size, "max_iterations" => max_iterations,
    "max_evaluations" => max_evaluations, "crossover_rate" => crossover_rate, "mutation_rate" => mutation_rate,
    "mutation_scale" => mutation_scale, "max_stall_iterations" => max_stall_iterations, "front_tolerance" => front_tolerance,
    "archive_size_limit" => archive_size_limit, "history" => history, "sampling" => sampling,
    "invalid_objective" => invalid_objective, "retain_populations" => retain_populations, "evaluation_budget" => evaluation_ledger,
    "hypervolume_target" => hypervolume_target, "hypervolume_options" => hypervolume_options });

impl FromValue for HypervolumeOptions {
    /// Read the optional hypervolume controls of a Pareto search. Omitted fields keep the defaults:
    /// no preprocessing, the exact slicing, and one worker. `workers` must be at least one.
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        for (name, value) in Args::options(
            value,
            "hypervolume",
            &[
                "remove_dominated_rows",
                "remove_contained_section_rows",
                "dimension_sweep",
                "workers",
            ],
        )? {
            match name.as_str() {
                "remove_dominated_rows" => options.remove_dominated_rows = bool::read(value)?,
                "remove_contained_section_rows" => {
                    options.remove_contained_section_rows = bool::read(value)?
                }
                "dimension_sweep" => options.dimension_sweep = bool::read(value)?,
                "workers" => {
                    options.workers = WorkerCount::new(value.as_usize()?).ok_or_else(|| {
                        BridgeError::invalid("hypervolume workers must be at least one")
                    })?
                }
                _ => unreachable!("validated hypervolume option"),
            }
        }
        Ok(options)
    }
}

impl FromValue for HypervolumeTarget {
    /// Read a record with exactly `reference_point` and `target`. Both are required, and the native
    /// search validates their domains.
    fn read(value: &Value) -> BridgeResult<Self> {
        let record = value.as_record()?;
        if record.len() != 2 {
            return Err(BridgeError::invalid(
                "hypervolume_target needs exactly reference_point and target",
            ));
        }
        let field = |name: &str| {
            value
                .field(name)?
                .ok_or_else(|| BridgeError::invalid(format!("hypervolume_target needs {name}")))
        };
        Ok(Self {
            reference_point: Array1::read(field("reference_point")?)?,
            target: field("target")?.as_real()?,
        })
    }
}
evidence_record!(HypervolumeTarget);

/// Adapt native covariance sampling without changing its distribution or repair defaults.
fn covariance(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let bounds = design_box(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_mean")?)?;
    let settings = options::<CovarianceMatrixAdaptationOptions>(args)?;
    let objective = args.callback("objective")?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let seed = optional(args, "seed")?.unwrap_or(0);
    let callbacks = Callbacks::new(context);
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: vectorized(args)?,
    };
    let mut observer = |record: &PopulationIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = covariance_matrix_adaptation(
        &mut scalar,
        &bounds,
        initial.view(),
        &mut rng,
        &settings,
        progress.map(|_| &mut observer as &mut PopulationProgressCallback<'_>),
    );
    Ok(super::population::result(
        callbacks.finish(result)?.value(),
        "covariance-matrix-adaptation",
        seed,
    ))
}

/// Adapt native direct sampling over explicit or generated points with threshold and actual-work evidence.
fn brute(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let bounds = design_box(args.required("bounds")?)?;
    let points = optional::<Array2<f64>>(args, "points")?;
    let settings = options::<BruteForceOptions>(args)?;
    let objective = args.callback("objective")?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let seed = optional(args, "seed")?.unwrap_or(0);
    let callbacks = Callbacks::new(context);
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: vectorized(args)?,
    };
    let mut observer = |record: &PopulationIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = brute_force_sampling(
        &mut scalar,
        &bounds,
        points.as_ref().map(|array| array.view()),
        &mut rng,
        &settings,
        progress.map(|_| &mut observer as &mut PopulationProgressCallback<'_>),
    );
    Ok(super::population::result(
        callbacks.finish(result)?.value(),
        "sampling",
        seed,
    ))
}

/// Adapt native vector objectives and preserve selected archive, qualification, counts, and histories.
fn pareto(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let bounds = design_box(args.required("bounds")?)?;
    let initial = optional::<Array2<f64>>(args, "initial")?;
    let settings = options::<ParetoSearchOptions>(args)?;
    let objective = args.callback("objective")?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let seed = optional(args, "seed")?.unwrap_or(0);
    let callbacks = Callbacks::new(context);
    let mut vector = HostMultiObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: vectorized(args)?,
    };
    let mut observer = |record: &ParetoIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = pareto_search(
        &mut vector,
        &bounds,
        initial.as_ref().map(|array| array.view()),
        &mut rng,
        &settings,
        progress.map(|_| &mut observer as &mut ParetoProgressCallback<'_>),
    );
    Ok(super::population::result(
        callbacks.finish(result)?.value(),
        "pareto-search",
        seed,
    ))
}

/// Compute the native nondominated mask for finite sample-major objective rows.
fn mask(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let objectives = Array2::read(args.required("objectives")?)?;
    Ok(nondominated_mask(
        objectives.view(),
        optional(args, "tolerance")?.unwrap_or(0.0),
    )?
    .value())
}

/// Register all native extra scalar and vector workflows, preserving their separate option domains.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "covariance_matrix_adaptation",
        const {
            &[
                p("objective", K::Callback),
                p("initial_mean", K::RealArray),
                p("bounds", K::Object),
                k("seed", K::UInt, "0"),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Run covariance adaptation with mirrored or clipped repair. The covariance option selects full (default) or diagonal. Diagonal adaptation stores one variance per free coordinate and cannot learn correlations. Return actual counts and optional distribution diagnostics. Small scale/spread does not prove stationarity. With vectorized=True the objective receives one matrix of design rows per generation and returns one value per row.",
        covariance,
    );
    add(
        registry,
        "sampling",
        const {
            &[
                p("objective", K::Callback),
                p("bounds", K::Object),
                k("points", K::Any, "None"),
                k("seed", K::UInt, "0"),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Run native direct sampling with square-root batch defaults, optional threshold, and explicit exhaustion status. With vectorized=True the objective receives one matrix of design rows per batch and returns one value per row. options.lazy_sampling (default false) draws the sample rows in batches as the run needs them instead of all at once.",
        brute,
    );
    add(
        registry,
        "pareto_search",
        const {
            &[
                p("objective", K::Callback),
                p("bounds", K::Object),
                k("initial", K::Any, "None"),
                k("seed", K::UInt, "0"),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Run native nondominated population search for vector minimization. Choose survival from crowding (default), reference-directions with optional reference_directions, reference-points with required aspiration_points and optional epsilon, or adaptive-geometry. Adaptive geometry fits the first front and uses proximity and diversity for survival and parent tournaments. Detailed history includes geometry_exponent and survival_scores. Return observed archive, qualification availability, counts, and optional survivor diagnostics. No global-optimality claim. With vectorized=True the objective receives one matrix of design rows per generation and returns one objective row per design. Iterations report offspring, and results report initial_rng_state.",
        pareto,
    );
    add(
        registry,
        "nondominated_mask",
        const {
            &[
                p("objectives", K::RealArray),
                Param {
                    name: "tolerance",
                    kind: K::Real,
                    required: false,
                    keyword_only: false,
                    default_doc: Some("0.0"),
                },
            ]
        },
        "Mark finite supplied objective rows not significantly dominated by another row. Tolerance is nonnegative in raw objective units.",
        mask,
    );
}
