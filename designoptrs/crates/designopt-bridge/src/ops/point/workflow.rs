//! The `solve` workflow and the mapped quantity workflows of the point family.

use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallbackRef, ParamKind as K, Registry, Value,
};
use designopt_core::{BadScorePolicy, BottomUpMapping, DesignEvaluation, GoodScorePolicy};
use designopt_core::{DesignEvaluator, MappingResponse};
use designopt_point::bayesian::BayesianOptions;
use designopt_point::constrained::{
    AugmentedLagrangianOptions, MovingAsymptotesOptions, SlpOptions, SqpOptions,
};
use designopt_point::gradient_methods::GradientMethodOptions;
use designopt_point::nelder_mead::NelderMeadOptions;
use designopt_point::population::{
    BruteForceOptions, CovarianceMatrixAdaptationOptions, DirectSamplingOptions,
    ParetoSearchOptions, PopulationFeasibilityOptions,
};
use designopt_point::trust_region::TrustRegionOptions;
use designopt_point::workflow::*;
use designopt_point::{
    ConstrainedPatternSearchOptions, EvaluationBudget, LimitedMemoryBfgsOptions,
};
use ndarray::{Array1, Array2, ArrayView2};
use std::rc::Rc;

value_name!(ReturnedPhase, ResponseRetention);
evidence_record!(ObjectiveLog);
evidence_record!(ConstraintLog, values);
impl ToValue for SolverDetails {
    /// Copy the native record of the solver as `{kind, result}`.
    ///
    /// `kind` is `constrained`, `pattern-search`, `unconstrained-pattern-search`, `nelder-mead`,
    /// `truncated-newton`, `spectral-projected-gradient`, `powell-conjugate-directions`, `subplex`, `cobyla`, `uobyqa`, `newuoa`, `bobyqa`, `lincoa`, `implicit-filtering`,
    /// `population`, `bayesian`, `gradient`, `limited-memory-bfgs`, `trust-region`, `sequential`
    /// (a two-phase solve; its phases are `search_result` and `refinement_result`), or `custom`.
    /// `result` is the native record, or None for `sequential` and `custom`.
    fn value(&self) -> Value {
        let (kind, result) = match self {
            Self::Constrained(record) => ("constrained", record.value()),
            Self::PatternSearch(record) => ("pattern-search", record.value()),
            Self::UnconstrainedPatternSearch(record) => {
                ("unconstrained-pattern-search", record.value())
            }
            Self::TruncatedNewton(record) => ("truncated-newton", record.value()),
            Self::SpectralProjectedGradient(record) => {
                ("spectral-projected-gradient", record.value())
            }
            Self::PowellConjugateDirections(record) => {
                ("powell-conjugate-directions", record.value())
            }
            Self::Subplex(record) => ("subplex", record.value()),
            Self::Cobyla(record) => ("cobyla", record.value()),
            Self::Uobyqa(record) => ("uobyqa", record.value()),
            Self::Newuoa(record) => ("newuoa", record.value()),
            Self::Bobyqa(record) => ("bobyqa", record.value()),
            Self::Lincoa(record) => ("lincoa", record.value()),
            Self::ImplicitFiltering(record) => ("implicit-filtering", record.value()),
            Self::NelderMead(record) => ("nelder-mead", record.value()),
            Self::NonlinearBranchAndBound(record) => ("nonlinear-branch-and-bound", record.value()),
            Self::OuterApproximation(record) => ("outer-approximation", record.value()),
            Self::SpatialBranchAndBound(record) => ("spatial-branch-and-bound", record.value()),
            Self::DividingRectangles(record) => ("dividing-rectangles", record.value()),
            Self::SimulatedAnnealing(record) => ("simulated-annealing", record.value()),
            Self::Stogo(record) => ("stogo", record.value()),
            Self::BasinHopping(record) => ("basin-hopping", record.value()),
            Self::SimplicialHomology(record) => ("simplicial-homology", record.value()),
            Self::RadialBasis(record) => ("radial-basis", record.value()),
            Self::TreeParzenEstimator(record) => ("tree-parzen", record.value()),
            Self::RandomForest(record) => ("random-forest", record.value()),
            Self::Multistart(record) => ("multistart", record.value()),
            Self::Population(record) => ("population", record.value()),
            Self::Bayesian(record) => ("bayesian", record.value()),
            Self::Gradient(record) => ("gradient", record.value()),
            Self::LimitedMemoryBfgs(record) => ("limited-memory-bfgs", record.value()),
            Self::TrustRegion(record) => ("trust-region", record.value()),
            Self::Sequential => ("sequential", Value::None),
            Self::Custom => ("custom", Value::None),
        };
        Value::Record(vec![
            ("kind".into(), kind.value()),
            ("result".into(), result),
        ])
    }
}
value_record!(SolveResult {
    point,
    objective_value,
    status,
    solver_status,
    success,
    feasible,
    constraint_violation,
    message,
    n_iterations,
    counts,
    initial_point,
    initial_objective_value,
    final_constraints,
    objective_threshold,
    elapsed_seconds,
    objective_log,
    constraint_log,
    search_result,
    refinement_result,
    returned_phase,
    feasibility_result,
    details
});
evidence_record!(ResponseRecord);
value_record!(MappedOptimizationResult {
    design,
    objective,
    optimization,
    evaluations,
    number_of_evaluations,
    response_retention,
    responses_truncated,
    final_evaluation
});
value_record!(MappedParetoResult {
    designs,
    objectives,
    rejected,
    final_feasible,
    status,
    success,
    feasible,
    final_hypervolume,
    message,
    optimization,
    evaluations,
    final_evaluation,
    number_of_evaluations,
    response_retention,
    responses_truncated
});

/// Read the fields of a wrapper options record: `options` and the policy and seed fields of a variant.
///
/// Input: None (every field omitted) or a record whose keys are in `allowed`. Output: the field values
/// by name. Error: `unknown <solver> solver option: <key>` for another key.
fn wrapper_fields<'v>(
    record: Option<&'v Value>,
    solver: &str,
    allowed: &[&str],
) -> BridgeResult<Vec<(&'v str, &'v Value)>> {
    let Some(record) = record else {
        return Ok(Vec::new());
    };
    Ok(Args::options(record, &format!("{solver} solver"), allowed)?
        .iter()
        .filter(|(_, value)| !matches!(value, Value::None))
        .map(|(name, value)| (name.as_str(), value))
        .collect())
}

/// Return one named field of a wrapper record, or None when it is omitted.
fn wrapper_field<'v>(fields: &[(&str, &'v Value)], name: &str) -> Option<&'v Value> {
    fields
        .iter()
        .find(|(key, _)| *key == name)
        .map(|(_, value)| *value)
}

/// Read a native options record, or its defaults when the record is omitted.
fn record_or_default<T: FromValue + Default>(value: Option<&Value>) -> BridgeResult<T> {
    value
        .map(T::read)
        .transpose()
        .map(Option::unwrap_or_default)
}

/// Read population domain policies with their optional `evaluation` merit record.
fn feasibility(
    value: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<PopulationFeasibilityOptions> {
    let (record, evaluation) = super::merit::split_evaluation(value)?;
    let mut feasibility: PopulationFeasibilityOptions = record_or_default(record.as_ref())?;
    feasibility.evaluation = super::merit::evaluation_options(evaluation.as_ref(), callbacks)?;
    Ok(feasibility)
}

/// Read the seed of a seeded variant: an unsigned integer, 0 when omitted.
fn seed(fields: &[(&str, &Value)]) -> BridgeResult<u64> {
    wrapper_field(fields, "seed")
        .map(Value::as_uint)
        .transpose()
        .map(|seed| seed.unwrap_or(0))
}

/// Canonical names of the point solvers (`PointSolver::as_str`), matched under the choice-name rule of
/// `designopt_core::choice_names`.
const SOLVER_NAMES: &[&str] = &[
    "sqp",
    "slp",
    "augmented-lagrangian",
    "mma",
    "pattern-search",
    "truncated-newton",
    "spectral-projected-gradient",
    "powell-conjugate-directions",
    "subplex",
    "cobyla",
    "uobyqa",
    "newuoa",
    "bobyqa",
    "lincoa",
    "implicit-filtering",
    "feasible-directions",
    "interior-point",
    "trust-region-sqp",
    "filter-sqp",
    "reduced-hessian-sqp",
    "generalized-reduced-gradient",
    "cobyqa",
    "gradient-projection",
    "nelder-mead",
    "nonlinear-branch-and-bound",
    "outer-approximation",
    "spatial-branch-and-bound",
    "dividing-rectangles",
    "simulated-annealing",
    "basin-hopping",
    "multistart",
    "simplicial-homology",
    "radial-basis",
    "tree-parzen",
    "random-forest",
    "controlled-random-search",
    "esch",
    "stogo",
    "stochastic-ranking-evolution-strategy",
    "natural-evolution-strategy",
    "artificial-bee-colony",
    "ant-colony",
    "differential-evolution",
    "particle-swarm",
    "genetic-algorithm",
    "covariance-matrix-adaptation",
    "sampling",
    "bayesian",
    "steepest-descent",
    "conjugate-gradient",
    "quasi-newton",
    "modified-newton",
    "limited-memory-bfgs",
    "trust-region",
];

/// Read the native solver of one `solve` name with its options record.
///
/// Inputs: the solver name (the names of `PointSolver::as_str`, under the choice-name rule), the
/// optional options record, and the callback owner of the call (merit policies hold host
/// callbacks). Output: the `PointSolver` variant. Errors: an unknown name (`solver must be one of
/// ...; got '<name>'`), an unknown key, and a wrong kind. Native validation runs in `solve`, before
/// any callback.
///
/// The options record mirrors the payload of the `PointSolver` variant, with one rule for every
/// name. `sqp`, `slp`, `augmented-lagrangian`, `mma`, `feasible-directions`, `gradient-projection`,
/// `interior-point`, `trust-region-sqp`, `filter-sqp`, `reduced-hessian-sqp`,
/// `generalized-reduced-gradient`, `cobyqa`, `pattern-search`, `powell-conjugate-directions`, `subplex`, `cobyla`, `uobyqa`, `newuoa`, `bobyqa`, `lincoa`, `implicit-filtering`, `nelder-mead`,
/// `dividing-rectangles`, `simulated-annealing`, `basin-hopping`, `stogo`, `multistart`, `simplicial-homology`, `radial-basis`, `tree-parzen` and `random-forest` take their
/// native options record directly. A `common` record of the first four starts from the common
/// defaults of that method, as in `optimize_constrained`. The seeded and policy-carrying variants
/// take a record of wrapper fields: `{options, feasibility, seed}` for `differential-evolution`,
/// `particle-swarm`, `genetic-algorithm`, `controlled-random-search`, `esch`, `stochastic-ranking-evolution-strategy`,
/// `natural-evolution-strategy`, `artificial-bee-colony`, `ant-colony` and `covariance-matrix-adaptation`; `{options, direct,
/// feasibility, points, seed}` for `sampling`; `{options, seed}` for `bayesian`; and
/// `{options, evaluation}` for the gradient-method names. Each inner `options` record is the
/// record of the matching standalone operation.
pub(super) fn point_solver(
    name: &str,
    options: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<PointSolver> {
    let name = designopt_core::choice!(name, SOLVER_NAMES).unwrap_or(name);
    let record = options.filter(|value| !matches!(value, Value::None));
    let population = ["options", "feasibility", "seed"];
    Ok(match designopt_core::choice!(name, SOLVER_NAMES) {
        // A supplied `common` record of a constrained method starts from that method's common defaults.
        Some("sqp") => PointSolver::Sqp(record_or_default::<SqpOptions>(record)?),
        Some("slp") => PointSolver::Slp(record_or_default::<SlpOptions>(record)?),
        Some("augmented-lagrangian") => PointSolver::AugmentedLagrangian(record_or_default::<
            AugmentedLagrangianOptions,
        >(record)?),
        Some("mma") => {
            PointSolver::MovingAsymptotes(record_or_default::<MovingAsymptotesOptions>(record)?)
        }
        Some("pattern-search") => PointSolver::PatternSearch(record_or_default::<
            ConstrainedPatternSearchOptions,
        >(record)?),
        Some("truncated-newton") => {
            let fields = wrapper_fields(record, name, &["options", "evaluation"])?;
            PointSolver::TruncatedNewton(GradientSolver {
                options: record_or_default::<
                    designopt_point::truncated_newton::TruncatedNewtonOptions,
                >(wrapper_field(&fields, "options"))?,
                evaluation: super::merit::evaluation_options(
                    wrapper_field(&fields, "evaluation"),
                    callbacks,
                )?,
            })
        }
        Some("spectral-projected-gradient") => {
            let fields = wrapper_fields(record, name, &["options", "evaluation"])?;
            PointSolver::SpectralProjectedGradient(GradientSolver {
                options: record_or_default::<
                    designopt_point::spectral_projected_gradient::SpectralProjectedGradientOptions,
                >(wrapper_field(&fields, "options"))?,
                evaluation: super::merit::evaluation_options(
                    wrapper_field(&fields, "evaluation"),
                    callbacks,
                )?,
            })
        }
        Some("powell-conjugate-directions") => PointSolver::PowellConjugateDirections(
            super::powell_conjugate_directions::read_options(record, callbacks)?,
        ),
        Some("subplex") => PointSolver::Subplex(super::subplex::read_options(record, callbacks)?),
        Some("cobyla") => PointSolver::Cobyla(super::subplex::options_from_value(
            record,
            callbacks,
            |options: &mut designopt_point::cobyla::CobylaOptions, evaluation| {
                options.evaluation = evaluation
            },
        )?),
        Some("uobyqa") => PointSolver::Uobyqa(super::subplex::options_from_value(
            record,
            callbacks,
            |options: &mut designopt_point::uobyqa::UobyqaOptions, evaluation| {
                options.evaluation = evaluation
            },
        )?),
        Some("newuoa") => PointSolver::Newuoa(super::subplex::options_from_value(
            record,
            callbacks,
            |options: &mut designopt_point::newuoa::NewuoaOptions, evaluation| {
                options.evaluation = evaluation
            },
        )?),
        Some("bobyqa") => PointSolver::Bobyqa(super::subplex::options_from_value(
            record,
            callbacks,
            |options: &mut designopt_point::bobyqa::BobyqaOptions, evaluation| {
                options.evaluation = evaluation
            },
        )?),
        Some("lincoa") => PointSolver::Lincoa(super::subplex::options_from_value(
            record,
            callbacks,
            |options: &mut designopt_point::lincoa::LincoaOptions, evaluation| {
                options.evaluation = evaluation
            },
        )?),
        Some("implicit-filtering") => PointSolver::ImplicitFiltering(
            super::implicit_filtering::options_from_value(record, callbacks)?,
        ),
        Some("feasible-directions") => PointSolver::FeasibleDirections(record_or_default::<
            designopt_point::feasible_directions::FeasibleDirectionsOptions,
        >(record)?),
        Some("interior-point") => PointSolver::InteriorPoint(record_or_default::<
            designopt_point::interior_point::InteriorPointOptions,
        >(record)?),
        Some("trust-region-sqp") => PointSolver::TrustRegionSqp(record_or_default::<
            designopt_point::trust_region_sqp::TrustRegionSqpOptions,
        >(record)?),
        Some("filter-sqp") => PointSolver::FilterSqp(record_or_default::<
            designopt_point::filter_sqp::FilterSqpOptions,
        >(record)?),
        Some("reduced-hessian-sqp") => PointSolver::ReducedHessianSqp(record_or_default::<
            designopt_point::reduced_hessian_sqp::ReducedHessianSqpOptions,
        >(record)?),
        Some("generalized-reduced-gradient") => {
            PointSolver::GeneralizedReducedGradient(record_or_default::<
                designopt_point::generalized_reduced_gradient::GeneralizedReducedGradientOptions,
            >(record)?)
        }
        Some("cobyqa") => PointSolver::Cobyqa(super::subplex::options_from_value(
            record,
            callbacks,
            |o: &mut designopt_point::cobyqa::CobyqaOptions, evaluation| o.evaluation = evaluation,
        )?),
        Some("gradient-projection") => PointSolver::GradientProjection(record_or_default::<
            designopt_point::gradient_projection::GradientProjectionOptions,
        >(record)?),
        Some("nelder-mead") => {
            PointSolver::NelderMead(record_or_default::<NelderMeadOptions>(record)?)
        }
        Some("nonlinear-branch-and-bound") => PointSolver::NonlinearBranchAndBound(
            super::integer_search::nonlinear_options(record, callbacks)?,
        ),
        Some("outer-approximation") => PointSolver::OuterApproximation(
            super::integer_search::outer_options(record, callbacks)?,
        ),
        Some("spatial-branch-and-bound") => PointSolver::SpatialBranchAndBound(
            super::integer_search::spatial_options(record, callbacks)?,
        ),
        Some("dividing-rectangles") => PointSolver::DividingRectangles(
            super::dividing_rectangles::options_from_value(record, callbacks)?,
        ),
        Some("simulated-annealing") => PointSolver::SimulatedAnnealing(
            super::simulated_annealing::options_from_value(record, callbacks)?,
        ),
        Some("basin-hopping") => {
            PointSolver::BasinHopping(super::basin_hopping::options_from_value(record, callbacks)?)
        }
        Some("simplicial-homology") => PointSolver::SimplicialHomology(
            super::simplicial_homology_global_optimization::options_from_value(record, callbacks)?,
        ),
        Some("radial-basis") => PointSolver::RadialBasis(
            super::sequential_model::radial_options_from_value(record, callbacks)?,
        ),
        Some("tree-parzen") => PointSolver::TreeParzenEstimator(
            super::sequential_model::parzen_options_from_value(record, callbacks)?,
        ),
        Some("random-forest") => PointSolver::RandomForest(
            super::sequential_model::forest_options_from_value(record, callbacks)?,
        ),
        Some("multistart") => {
            PointSolver::Multistart(super::multistart::options_from_value(record, callbacks)?)
        }
        Some("esch") => {
            let fields = wrapper_fields(record, name, &population)?;
            PointSolver::Esch(PopulationSolver {
                options: record_or_default(wrapper_field(&fields, "options"))?,
                feasibility: feasibility(wrapper_field(&fields, "feasibility"), callbacks)?,
                seed: seed(&fields)?,
            })
        }
        Some("stogo") => PointSolver::Stogo(super::stogo::options_from_value(record)?),
        Some("controlled-random-search") => {
            let fields = wrapper_fields(record, name, &population)?;
            PointSolver::ControlledRandomSearch(PopulationSolver {
                options: record_or_default(wrapper_field(&fields, "options"))?,
                feasibility: feasibility(wrapper_field(&fields, "feasibility"), callbacks)?,
                seed: seed(&fields)?,
            })
        }
        Some("stochastic-ranking-evolution-strategy") => {
            let fields = wrapper_fields(record, name, &population)?;
            PointSolver::StochasticRankingEvolutionStrategy(PopulationSolver {
                options: record_or_default(wrapper_field(&fields, "options"))?,
                feasibility: feasibility(wrapper_field(&fields, "feasibility"), callbacks)?,
                seed: seed(&fields)?,
            })
        }
        Some("natural-evolution-strategy") => {
            let fields = wrapper_fields(record, name, &population)?;
            PointSolver::NaturalEvolutionStrategy(PopulationSolver {
                options: record_or_default(wrapper_field(&fields, "options"))?,
                feasibility: feasibility(wrapper_field(&fields, "feasibility"), callbacks)?,
                seed: seed(&fields)?,
            })
        }
        Some("artificial-bee-colony") => {
            let fields = wrapper_fields(record, name, &population)?;
            PointSolver::ArtificialBeeColony(PopulationSolver {
                options: record_or_default(wrapper_field(&fields, "options"))?,
                feasibility: feasibility(wrapper_field(&fields, "feasibility"), callbacks)?,
                seed: seed(&fields)?,
            })
        }
        Some("ant-colony") => {
            let fields = wrapper_fields(record, name, &population)?;
            PointSolver::AntColony(PopulationSolver {
                options: record_or_default(wrapper_field(&fields, "options"))?,
                feasibility: feasibility(wrapper_field(&fields, "feasibility"), callbacks)?,
                seed: seed(&fields)?,
            })
        }
        Some("differential-evolution" | "particle-swarm" | "genetic-algorithm") => {
            let fields = wrapper_fields(record, name, &population)?;
            let (differential, swarm, genetic) =
                super::population::scalar_options(name, wrapper_field(&fields, "options"))?;
            let feasibility = feasibility(wrapper_field(&fields, "feasibility"), callbacks)?;
            let seed = seed(&fields)?;
            match designopt_core::choice!(name, ["differential-evolution", "particle-swarm"]) {
                Some("differential-evolution") => {
                    PointSolver::DifferentialEvolution(PopulationSolver {
                        options: differential,
                        feasibility,
                        seed,
                    })
                }
                Some("particle-swarm") => PointSolver::ParticleSwarm(PopulationSolver {
                    options: swarm,
                    feasibility,
                    seed,
                }),
                _ => PointSolver::GeneticAlgorithm(PopulationSolver {
                    options: genetic,
                    feasibility,
                    seed,
                }),
            }
        }
        Some("covariance-matrix-adaptation") => {
            let fields = wrapper_fields(record, name, &population)?;
            PointSolver::CovarianceMatrixAdaptation(PopulationSolver {
                options: record_or_default::<CovarianceMatrixAdaptationOptions>(wrapper_field(
                    &fields, "options",
                ))?,
                feasibility: feasibility(wrapper_field(&fields, "feasibility"), callbacks)?,
                seed: seed(&fields)?,
            })
        }
        Some("sampling") => {
            let fields = wrapper_fields(
                record,
                name,
                &["options", "direct", "feasibility", "points", "seed"],
            )?;
            PointSolver::Sampling(SamplingSolver {
                options: record_or_default::<BruteForceOptions>(wrapper_field(&fields, "options"))?,
                direct: record_or_default::<DirectSamplingOptions>(wrapper_field(
                    &fields, "direct",
                ))?,
                feasibility: feasibility(wrapper_field(&fields, "feasibility"), callbacks)?,
                points: wrapper_field(&fields, "points")
                    .map(Array2::read)
                    .transpose()?,
                seed: seed(&fields)?,
            })
        }
        Some("bayesian") => {
            let fields = wrapper_fields(record, name, &["options", "seed"])?;
            PointSolver::Bayesian(BayesianSolver {
                options: record_or_default::<BayesianOptions>(wrapper_field(&fields, "options"))?,
                seed: seed(&fields)?,
            })
        }
        Some(
            method @ ("steepest-descent" | "conjugate-gradient" | "quasi-newton"
            | "modified-newton"),
        ) => {
            let fields = wrapper_fields(record, name, &["options", "evaluation"])?;
            let options =
                super::gradient::method_options(method, wrapper_field(&fields, "options"))?;
            let evaluation =
                super::merit::evaluation_options(wrapper_field(&fields, "evaluation"), callbacks)?;
            match options {
                GradientMethodOptions::SteepestDescent(options) => {
                    PointSolver::SteepestDescent(GradientSolver {
                        options,
                        evaluation,
                    })
                }
                GradientMethodOptions::ConjugateGradient(options) => {
                    PointSolver::ConjugateGradient(GradientSolver {
                        options,
                        evaluation,
                    })
                }
                GradientMethodOptions::QuasiNewton(options) => {
                    PointSolver::QuasiNewton(GradientSolver {
                        options,
                        evaluation,
                    })
                }
                GradientMethodOptions::ModifiedNewton(options) => {
                    PointSolver::ModifiedNewton(GradientSolver {
                        options,
                        evaluation,
                    })
                }
            }
        }
        Some("limited-memory-bfgs") => {
            let fields = wrapper_fields(record, name, &["options", "evaluation"])?;
            PointSolver::LimitedMemoryBfgs(GradientSolver {
                options: record_or_default::<LimitedMemoryBfgsOptions>(wrapper_field(
                    &fields, "options",
                ))?,
                evaluation: super::merit::evaluation_options(
                    wrapper_field(&fields, "evaluation"),
                    callbacks,
                )?,
            })
        }
        Some("trust-region") => {
            let fields = wrapper_fields(record, name, &["options", "evaluation"])?;
            PointSolver::TrustRegion(GradientSolver {
                options: record_or_default::<TrustRegionOptions>(wrapper_field(
                    &fields, "options",
                ))?,
                evaluation: super::merit::evaluation_options(
                    wrapper_field(&fields, "evaluation"),
                    callbacks,
                )?,
            })
        }
        _ => {
            return Err(BridgeError::invalid(
                designopt_core::choice_names::unknown_choice("solver", name, SOLVER_NAMES),
            ));
        }
    })
}

/// Read the selected solver of an operation: the `solver` name (default `sqp`) and its `options`.
fn selected_solver(args: &Args, callbacks: &Rc<Callbacks>) -> BridgeResult<PointSolver> {
    let name = args
        .optional("solver")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("sqp");
    point_solver(name, args.optional("options"), callbacks)
}

/// Read start rows: one design vector (one row) or a matrix with one design per row.
pub(super) fn design_rows(value: &Value) -> BridgeResult<Array2<f64>> {
    let (shape, _) = value.as_real_array()?;
    if shape.len() == 1 {
        Ok(Array1::read(value)?.insert_axis(ndarray::Axis(0)))
    } else {
        Array2::read(value)
    }
}

/// Read an optional total row budget: None (unlimited) or an unsigned row count.
fn budget(args: &Args) -> BridgeResult<EvaluationBudget> {
    Ok(EvaluationBudget {
        total: optional::<usize>(args, "evaluation_budget")?,
    })
}

/// Read the workflow policies of `solve`. An omitted key keeps its default.
fn workflow_options(args: &Args, callbacks: &Rc<Callbacks>) -> BridgeResult<WorkflowOptions> {
    let refinement = args
        .optional("refinement")
        .map(|name| {
            point_solver(
                name.as_text()?,
                args.optional("refinement_options"),
                callbacks,
            )
        })
        .transpose()?;
    if refinement.is_none() && args.optional("refinement_options").is_some() {
        return Err(BridgeError::invalid(
            "refinement_options needs a refinement solver",
        ));
    }
    Ok(WorkflowOptions {
        log_evaluations: optional(args, "log_evaluations")?.unwrap_or(false),
        log_history_limit: optional(args, "log_history_limit")?,
        return_best_feasible: optional(args, "return_best_feasible")?.unwrap_or(false),
        reuse_history_residuals: optional(args, "reuse_history_residuals")?.unwrap_or(true),
        refinement,
        feasible_start: args
            .optional("feasible_start")
            .map(|value| super::constrained::feasible_start_options(Some(value)))
            .transpose()?,
        return_constraint_tolerance: optional(args, "return_constraint_tolerance")?,
        constraint_backoff: optional(args, "constraint_backoff")?.unwrap_or(0.0),
        backoff_tolerance: optional(args, "backoff_tolerance")?,
    })
}

/// Run `solve` on a host objective, bounds, start rows, and optional host constraints.
///
/// The selected solver runs with the workflow policies: logs, best-feasible selection, refinement,
/// feasible-start recovery, the returned-design tolerance, and the constraint back-off. The native
/// workflow keeps the result record and the feasibility verdict of each solver and copies their
/// shared fields into one `SolveResult` envelope. The bridge copies that envelope and keeps the
/// native record in `details`, so no evidence is lost and no verdict is recomputed.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let callbacks = Rc::new(Callbacks::new(context));
    let solver = selected_solver(args, &callbacks)?;
    let workflow = workflow_options(args, &callbacks)?;
    let domain = bounds(args.required("bounds")?)?;
    let initial = design_rows(args.required("initial_design")?)?;
    let integer_variables = optional::<Vec<usize>>(args, "integer_variables")?.unwrap_or_default();
    let rows = vectorized(args)?;
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: args.callback("objective")?,
        vectorized: rows,
    };
    let constraint = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?;
    let mut residual = constraint.map(|callback| HostConstraints {
        callbacks: &callbacks,
        callback,
        vectorized: rows,
    });
    let mut linear = super::interpolation::linear_rows(args, domain.dimension())?;
    let mut nonlinear = if let Some(rows) = &mut linear {
        Some(super::interpolation::bind_linear(args, rows)?)
    } else if let Some(residual) = residual.as_mut() {
        Some(super::constrained::nonlinear_constraints(args, residual)?)
    } else {
        super::constrained::reject_unused_tolerances(args)?;
        None
    };
    let mut problem = PointProblem {
        objective: &mut scalar,
        constraints: nonlinear.as_mut(),
        bounds: domain,
        initial_design: initial,
        integer_variables,
        evaluation_budget: budget(args)?,
    };
    let result =
        designopt_point::workflow::solve(&mut problem, SolverSelection::Native(&solver), &workflow);
    Ok(callbacks.finish(result)?.value())
}

/// Read a mapper reply: a matrix, a vector (one column), a scalar for one row, or None for an absent group.
///
/// Inputs: the host reply, the number of usable rows of the call, and whether None (an absent
/// constraint group) is allowed. Output: one row per usable row. A one-dimensional reply is one
/// value per row, and a scalar serves a one-row call.
fn mapper_rows(value: &Value, rows: usize, absent: bool) -> BridgeResult<Array2<f64>> {
    match value {
        Value::None if absent => Ok(Array2::zeros((rows, 0))),
        Value::RealArray { shape, data } if shape.is_empty() && rows == 1 => {
            Ok(Array2::from_elem((1, 1), data[0]))
        }
        Value::RealArray { shape, .. } if shape.len() == 1 => {
            Ok(Array1::read(value)?.insert_axis(ndarray::Axis(1)))
        }
        Value::RealArray { .. } => Array2::read(value),
        _ if rows == 1 => Ok(Array2::from_elem((1, 1), value.as_real()?)),
        _ => Err(BridgeError::type_error(
            "a mapper must return a real matrix with one row per design",
        )),
    }
}

/// Call one host mapper with `[performance, physical]` and read its rows.
fn call_mapper(
    callbacks: &Callbacks,
    callback: &CallbackRef,
    performance: ArrayView2<'_, f64>,
    physical: ArrayView2<'_, f64>,
    absent: bool,
) -> designopt_core::Result<Array2<f64>> {
    let value =
        callbacks.call::<Value>(callback, vec![performance.value(), physical.value()], None)?;
    match mapper_rows(&value, performance.nrows(), absent) {
        Ok(rows) => Ok(rows),
        Err(error) => callbacks.fail(error),
    }
}

/// Host bottom-up mapping: full design rows -> a `MappingResponse` object.
struct HostMapping<'a> {
    callbacks: &'a Callbacks,
    callback: &'a CallbackRef,
}
impl BottomUpMapping for HostMapping<'_> {
    /// Send the design rows in one call and copy the returned response.
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> designopt_core::Result<MappingResponse> {
        let value = self
            .callbacks
            .call::<Value>(self.callback, vec![samples.value()], None)?;
        match value
            .as_object()
            .and_then(|object| object.with::<MappingResponse, _>(|response| Ok(response.clone())))
        {
            Ok(response) => Ok(response),
            Err(error) => self.callbacks.fail(error),
        }
    }
}

/// Read the shared options of the mapped workflows.
fn mapped_options(args: &Args) -> BridgeResult<MappedOptions> {
    let retention = match args.optional("response_retention") {
        None => ResponseRetention::default(),
        Some(value) => {
            let name = value.as_text()?;
            ResponseRetention::from_name(name).ok_or_else(|| {
                BridgeError::invalid(format!(
                    "response_retention must be none, metrics, or all, not {name}"
                ))
            })?
        }
    };
    Ok(MappedOptions {
        fixed_variables: optional::<Vec<bool>>(args, "fixed_variables")?,
        response_retention: retention,
        maximum_response_records: optional(args, "maximum_response_records")?,
        evaluation_budget: budget(args)?,
        noisy_repeat_evaluations: optional(args, "noisy_repeat_evaluations")?.unwrap_or(false),
        response_cache_size: optional(args, "response_cache_size")?.unwrap_or(1),
    })
}

/// Run one mapped quantity workflow (scalar or Pareto) with host mappers.
fn quantities(args: &Args, context: &mut CallContext, pareto: bool) -> BridgeResult<Value> {
    let callbacks = Rc::new(Callbacks::new(context));
    let initial = design_rows(args.required("initial_design")?)?;
    let lower = Array1::read(args.required("lower")?)?;
    let upper = Array1::read(args.required("upper")?)?;
    let mapped = mapped_options(args)?;
    let constraint_tolerance = optional::<f64>(args, "constraint_tolerance")?;
    let callback = |name: &str| args.optional(name).map(Value::as_callback).transpose();
    let objective = args.callback("objective")?;
    let inequality = callback("inequality")?;
    let equality = callback("equality")?;
    let combined = callback("combined")?;
    let mut mapping = HostMapping {
        callbacks: &callbacks,
        callback: args.callback("mapping")?,
    };
    let mut objective_mapper = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        call_mapper(&callbacks, objective, performance, physical, false)
    };
    let mut inequality_mapper = |performance: ArrayView2<'_, f64>,
                                 physical: ArrayView2<'_, f64>| {
        call_mapper(
            &callbacks,
            inequality.expect("supplied inequality"),
            performance,
            physical,
            true,
        )
    };
    let mut equality_mapper = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        call_mapper(
            &callbacks,
            equality.expect("supplied equality"),
            performance,
            physical,
            true,
        )
    };
    // Combined: [performance, physical] -> [inequality, equality]; None is an absent group.
    let mut combined_mapper = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        let value = callbacks.call::<Value>(
            combined.expect("supplied combined"),
            vec![performance.value(), physical.value()],
            None,
        )?;
        let rows = performance.nrows();
        let groups = value.as_list().and_then(|groups| {
            if groups.len() != 2 {
                return Err(BridgeError::invalid(
                    "a combined mapper must return [inequality, equality]",
                ));
            }
            Ok((
                mapper_rows(&groups[0], rows, true)?,
                mapper_rows(&groups[1], rows, true)?,
            ))
        });
        match groups {
            Ok(groups) => Ok(groups),
            Err(error) => callbacks.fail(error),
        }
    };
    let mut mappers = QuantityMappers {
        objective: &mut objective_mapper,
        inequality: inequality.map(|_| &mut inequality_mapper as &mut QuantityMapper<'_>),
        equality: equality.map(|_| &mut equality_mapper as &mut QuantityMapper<'_>),
        combined: combined.map(|_| &mut combined_mapper as &mut CombinedQuantityMapper<'_>),
    };
    if pareto {
        let fields = wrapper_fields(
            args.optional("options"),
            "pareto-search",
            &["options", "feasibility", "seed"],
        )?;
        let options = ParetoQuantityOptions {
            mapped,
            constraint_tolerance,
            pareto: ParetoSolver {
                options: record_or_default::<ParetoSearchOptions>(wrapper_field(
                    &fields, "options",
                ))?,
                feasibility: feasibility(wrapper_field(&fields, "feasibility"), &callbacks)?,
                seed: seed(&fields)?,
            },
        };
        let result = optimize_quantities_of_interest_pareto(
            &mut mapping,
            initial.view(),
            lower.view(),
            upper.view(),
            &mut mappers,
            &options,
        );
        return Ok(callbacks.finish(result)?.value());
    }
    let solver = selected_solver(args, &callbacks)?;
    let options = QuantityOptions {
        mapped,
        constraint_tolerance,
        evaluation: super::merit::evaluation_options(args.optional("evaluation"), &callbacks)?,
    };
    let result = optimize_quantities_of_interest(
        &mut mapping,
        initial.view(),
        lower.view(),
        upper.view(),
        &mut mappers,
        SolverSelection::Native(&solver),
        &options,
    );
    Ok(callbacks.finish(result)?.value())
}

/// Run `optimize_quantities_of_interest`.
fn optimize_quantities(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    quantities(args, context, false)
}

/// Run `optimize_quantities_of_interest_pareto`.
fn optimize_quantities_pareto(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    quantities(args, context, true)
}

/// Host evaluator of the performance-score workflow: design rows -> a `DesignEvaluation` object.
struct HostEvaluator<'a> {
    callbacks: &'a Callbacks,
    callback: &'a CallbackRef,
}
impl DesignEvaluator for HostEvaluator<'_> {
    /// Send the design rows in one call and copy the returned evaluation.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<DesignEvaluation> {
        let value = self
            .callbacks
            .call::<Value>(self.callback, vec![samples.value()], None)?;
        match value.as_object().and_then(|object| {
            object.with::<DesignEvaluation, _>(|evaluation| Ok(evaluation.clone()))
        }) {
            Ok(evaluation) => Ok(evaluation),
            Err(error) => self.callbacks.fail(error),
        }
    }
}

/// Read a positive weight scalar or vector of the performance-score workflow (default 1).
fn weights(args: &Args, name: &str) -> BridgeResult<Array1<f64>> {
    match args.optional(name) {
        None => Ok(Array1::from_elem(1, 1.0)),
        Some(value @ Value::RealArray { .. }) => Array1::read(value),
        Some(value) => Ok(Array1::from_elem(1, value.as_real()?)),
    }
}

/// Run `optimize_performance_score` with a host evaluator and optional host scorers.
fn optimize_score(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let callbacks = Rc::new(Callbacks::new(context));
    let initial = design_rows(args.required("initial_design")?)?;
    let lower = Array1::read(args.required("lower")?)?;
    let upper = Array1::read(args.required("upper")?)?;
    let solver = selected_solver(args, &callbacks)?;
    let mut options = PerformanceScoreOptions {
        mapped: mapped_options(args)?,
        performance_weight: weights(args, "performance_weight")?,
        physical_feasibility_weight: weights(args, "physical_feasibility_weight")?,
        evaluation: super::merit::evaluation_options(args.optional("evaluation"), &callbacks)?,
        ..PerformanceScoreOptions::default()
    };
    // A rule is a policy name or a host scorer [deficits, weights] -> one score per row.
    let mut good_callback = None;
    let mut bad_callback = None;
    if let Some(value) = args.optional("score_good") {
        match value {
            Value::Callback(callback) => good_callback = Some(callback),
            _ => {
                let name = value.as_text()?;
                options.score_good = GoodScorePolicy::from_name(name).ok_or_else(|| {
                    BridgeError::invalid(format!(
                        "score_good must be geometric-mean, worst-case, or a callback, not {name}"
                    ))
                })?;
            }
        }
    }
    if let Some(value) = args.optional("score_bad") {
        match value {
            Value::Callback(callback) => bad_callback = Some(callback),
            _ => {
                let name = value.as_text()?;
                options.score_bad = BadScorePolicy::from_name(name).ok_or_else(|| {
                    BridgeError::invalid(format!(
                        "score_bad must be euclidean-norm, worst-case, or a callback, not {name}"
                    ))
                })?;
            }
        }
    }
    let mut good = |deficits: ArrayView2<'_, f64>, weights: ndarray::ArrayView1<'_, f64>| {
        callbacks.call::<Array1<f64>>(
            good_callback.expect("supplied score_good"),
            vec![deficits.value(), weights.value()],
            None,
        )
    };
    let mut bad = |deficits: ArrayView2<'_, f64>, weights: ndarray::ArrayView1<'_, f64>| {
        callbacks.call::<Array1<f64>>(
            bad_callback.expect("supplied score_bad"),
            vec![deficits.value(), weights.value()],
            None,
        )
    };
    let scorers = PerformanceScorers {
        score_good: good_callback.map(|_| &mut good as &mut dyn designopt_core::DeficitScore),
        score_bad: bad_callback.map(|_| &mut bad as &mut dyn designopt_core::DeficitScore),
    };
    let mut evaluator = HostEvaluator {
        callbacks: &callbacks,
        callback: args.callback("evaluator")?,
    };
    let result = optimize_performance_score(
        &mut evaluator,
        initial.view(),
        lower.view(),
        upper.view(),
        SolverSelection::Native(&solver),
        &options,
        scorers,
    );
    Ok(callbacks.finish(result)?.value())
}

/// Expand to the shared documentation of the solver selection, for `concat!` in the operation docs.
macro_rules! solver_doc {
    () => {
        "solver is one native name (default sqp; DesignOptPy defaults to its SciPy adapter, which has no native analog): sqp, slp, augmented-lagrangian, mma, feasible-directions, gradient-projection, interior-point, trust-region-sqp, filter-sqp, reduced-hessian-sqp, generalized-reduced-gradient, cobyqa, pattern-search, nelder-mead, subplex, cobyla, uobyqa, newuoa, bobyqa, lincoa, implicit-filtering, powell-conjugate-directions, truncated-newton, spectral-projected-gradient, dividing-rectangles, simulated-annealing, basin-hopping, stogo, multistart, simplicial-homology, radial-basis, tree-parzen, random-forest, controlled-random-search, esch, stochastic-ranking-evolution-strategy, natural-evolution-strategy, artificial-bee-colony, ant-colony, differential-evolution, particle-swarm, genetic-algorithm, covariance-matrix-adaptation, sampling, bayesian, steepest-descent, conjugate-gradient, quasi-newton, modified-newton, limited-memory-bfgs, or trust-region. options mirrors the native variant: the options record itself for sqp, slp (sequential options), augmented-lagrangian, mma, feasible-directions, gradient-projection, interior-point, trust-region-sqp, filter-sqp, reduced-hessian-sqp, generalized-reduced-gradient, cobyqa, pattern-search (constrained pattern-search options), nelder-mead, powell-conjugate-directions, subplex, cobyla, uobyqa, newuoa, bobyqa, lincoa, implicit-filtering, dividing-rectangles, simulated-annealing, basin-hopping, stogo, multistart, simplicial-homology, radial-basis, tree-parzen, random-forest, where a common record of the constrained methods starts from the common defaults of that method (as in optimize_constrained); {options, feasibility, seed=0} for the population methods (options as in optimize_population_domain, feasibility as in optimize_population_domain, with its evaluation key); {options, direct, feasibility, points=None, seed=0} for sampling; {options, seed=0} for bayesian (options as in bayesian_optimization); {options, evaluation} for the gradient methods (options as in optimize_gradient, limited_memory_bfgs, truncated_newton, spectral_projected_gradient or trust_region without evaluation; evaluation an EvaluationOptions record). An options record may not carry an evaluation budget; the workflow owns it."
    };
}

/// Register the solve workflow and the mapped workflows.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "solve",
        const {
            &[
                p("objective", K::Callback),
                p("initial_design", K::RealArray),
                p("bounds", K::Object),
                k("solver", K::Text, "sqp"),
                k("options", K::Any, "None"),
                k("constraints", K::Any, "None"),
                k("linear_constraints", K::Any, "None"),
                k("linear_tolerance", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
                k("integer_variables", K::Any, "None"),
                k("evaluation_budget", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
                k("log_evaluations", K::Bool, "False"),
                k("log_history_limit", K::Any, "None"),
                k("return_best_feasible", K::Bool, "False"),
                k("reuse_history_residuals", K::Bool, "True"),
                k("refinement", K::Any, "None"),
                k("refinement_options", K::Any, "None"),
                k("feasible_start", K::Any, "None"),
                k("return_constraint_tolerance", K::Any, "None"),
                k("constraint_backoff", K::Real, "0.0"),
                k("backoff_tolerance", K::Any, "None"),
            ]
        },
        concat!(
            "Minimize a host objective on bounds (PointBounds or DesignBox) from initial_design (one vector or one design per row; local solvers, simulated-annealing, basin-hopping, stogo, natural-evolution-strategy and covariance-matrix-adaptation need exactly one row) with one native solver and the workflow policies, and return the native SolveResult record: point, objective_value (None without an evaluated design), status, solver_status, success (a successful solver status at a verified feasible design), feasible, constraint_violation (None exactly when feasible is None), message, n_iterations, counts, initial_point, initial_objective_value, final_constraints, objective_threshold, elapsed_seconds, objective_log and constraint_log ({inputs, values, number_of_calls, number_of_evaluations, truncated} with log_evaluations, else None), search_result and refinement_result (two-phase solve), returned_phase (search or refinement), feasibility_result (FeasibleStartResult of a recovery, else None), and details {kind, result} with the native record of the solver. linear_constraints supplies affine rows instead of a callback. linear_tolerance sets their absolute tolerance (default 1e-6). constraints returns ConstraintResiduals replies with physical tolerances and nonfinite_policy (error or reject) as in optimize_constrained. integer_variables (zero-based, differential-evolution, particle-swarm, genetic-algorithm, controlled-random-search, esch, artificial-bee-colony, sampling, tree-parzen, random-forest, nonlinear-branch-and-bound, outer-approximation and spatial-branch-and-bound only), evaluation_budget (None or the total objective-plus-constraint rows of the whole solve). Workflow keywords (DesignOptPy defaults): log_evaluations=False, log_history_limit=None (keeps every call), return_best_feasible=False (best feasible design among the start, the retained history, and the final design; a replacement reports best_feasible_selected), reuse_history_residuals=True (assumes a deterministic constraint model), refinement=None (a second solver name from the returned design) with refinement_options, feasible_start=None (a feasible-start options record as in find_feasible_start; recovery before each constrained phase), return_constraint_tolerance=None (one finite nonnegative residual tolerance for every returned-design decision, at most the smallest source tolerance), constraint_backoff=0.0 (finite nonnegative tightening of the inequalities and bounds of the solver phase), backoff_tolerance=None (tolerance of the tightened residuals; default the smallest back-off / 10; needs a positive back-off). A completed call does not certify success or a global optimum.",
            " ",
            solver_doc!()
        ),
        solve,
    );
    add(
        registry,
        "optimize_quantities_of_interest",
        const {
            &[
                p("mapping", K::Callback),
                p("initial_design", K::RealArray),
                p("lower", K::RealArray),
                p("upper", K::RealArray),
                p("objective", K::Callback),
                k("inequality", K::Any, "None"),
                k("equality", K::Any, "None"),
                k("combined", K::Any, "None"),
                k("fixed_variables", K::Any, "None"),
                k("solver", K::Text, "sqp"),
                k("options", K::Any, "None"),
                k("response_retention", K::Text, "metrics"),
                k("maximum_response_records", K::Any, "None"),
                k("evaluation_budget", K::Any, "None"),
                k("noisy_repeat_evaluations", K::Bool, "False"),
                k("constraint_tolerance", K::Any, "None"),
                k("response_cache_size", K::UInt, "1"),
                k("evaluation", K::Any, "None"),
            ]
        },
        concat!(
            "Minimize mapped quantities of a host bottom-up mapping (full design rows -> MappingResponse object) over the free variables. initial_design is one full design or zero rows; lower and upper cover every variable or the free ones; fixed_variables is one Boolean per variable (true keeps the initial value). Mappers receive [performance, physical] measure matrices of the usable rows and return one row per row: objective (one column or more, finite), inequality (<= 0 is feasible), equality (0 is feasible), or combined -> [inequality, equality] in one call (None or zero columns is an absent group; combined together with a separate constraint mapper is an input error). Rows that the model rejects (infinite measures) get the placeholders 1.0 (objective) and +1 (rejection column). response_retention none, metrics (default), or all; maximum_response_records caps all; evaluation_budget caps the solver callback rows; noisy_repeat_evaluations=False reuses responses through a cache of response_cache_size requests and qualifies the returned design from it; true qualifies it with one fresh observation. constraint_tolerance (None: the native default) judges the mapped residuals; evaluation is the merit EvaluationOptions record. Result: {design, objective, optimization (SolveResult), evaluations, number_of_evaluations, response_retention, responses_truncated, final_evaluation}; a rejected returned design gives rejected_design. Solver selection as in solve.",
            " ",
            solver_doc!()
        ),
        optimize_quantities,
    );
    add(
        registry,
        "optimize_performance_score",
        const {
            &[
                p("evaluator", K::Callback),
                p("initial_design", K::RealArray),
                p("lower", K::RealArray),
                p("upper", K::RealArray),
                k("performance_weight", K::Any, "1.0"),
                k("physical_feasibility_weight", K::Any, "1.0"),
                k("fixed_variables", K::Any, "None"),
                k("score_good", K::Any, "geometric-mean"),
                k("score_bad", K::Any, "euclidean-norm"),
                k("solver", K::Text, "sqp"),
                k("options", K::Any, "None"),
                k("response_retention", K::Text, "metrics"),
                k("maximum_response_records", K::Any, "None"),
                k("evaluation_budget", K::Any, "None"),
                k("noisy_repeat_evaluations", K::Bool, "False"),
                k("response_cache_size", K::UInt, "1"),
                k("evaluation", K::Any, "None"),
            ]
        },
        concat!(
            "Minimize the deficit score of a host evaluator (full design rows -> DesignEvaluation object) under its weighted physical-feasibility deficits. performance_weight and physical_feasibility_weight are positive finite scalars or vectors. score_good (geometric-mean or worst-case) and score_bad (euclidean-norm or worst-case) are rule names or host scorers [deficits, weights] -> one score per row. The other keywords and the result follow optimize_quantities_of_interest; the final check also requires every raw physical deficit of the qualifying observation to be <= 0 (else final_feasibility_failed).",
            " ",
            solver_doc!()
        ),
        optimize_score,
    );
    add(
        registry,
        "optimize_quantities_of_interest_pareto",
        const {
            &[
                p("mapping", K::Callback),
                p("initial_design", K::RealArray),
                p("lower", K::RealArray),
                p("upper", K::RealArray),
                p("objective", K::Callback),
                k("inequality", K::Any, "None"),
                k("equality", K::Any, "None"),
                k("combined", K::Any, "None"),
                k("fixed_variables", K::Any, "None"),
                k("options", K::Any, "None"),
                k("response_retention", K::Text, "metrics"),
                k("maximum_response_records", K::Any, "None"),
                k("evaluation_budget", K::Any, "None"),
                k("noisy_repeat_evaluations", K::Bool, "False"),
                k("constraint_tolerance", K::Any, "None"),
                k("response_cache_size", K::UInt, "1"),
            ]
        },
        "Run pareto-search on two or more mapped objective columns of a host bottom-up mapping and return the reconstructed archive: {designs, objectives, rejected, final_feasible, status, success, feasible, final_hypervolume, message, optimization (the native Pareto result), evaluations, final_evaluation, number_of_evaluations, response_retention, responses_truncated}. options is {options (as in pareto_search), feasibility (as in pareto_search_domain), seed=0}; the bounds must be finite. Mappers and the other keywords follow optimize_quantities_of_interest. Success does not certify a complete Pareto front.",
        optimize_quantities_pareto,
    );
}
