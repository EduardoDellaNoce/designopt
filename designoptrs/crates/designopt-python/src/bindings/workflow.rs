//! Bind the `solve` workflow and the mapped quantity workflows of the point family.

use super::constrained::PyConstraintResiduals;
use super::mapping::PyMappingResponse;
use super::{
    BooleanArray1, RealArray1, RealArray2, RealArrayDyn, callback_failure, counts_to_python,
    native_error,
};
use designopt_core::{
    BadScorePolicy, BottomUpMapping, DeficitScore, DesignOptError, GoodScorePolicy,
    MappingResponse, Result,
};
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::gradient_methods::GradientMethodOptions;
use designopt_point::merit::{EvaluationOptions, Scalarizer};
use designopt_point::workflow::{
    BayesianSolver, CombinedQuantityMapper, ConstraintLog, GradientSolver,
    MappedOptimizationResult, MappedOptions, MappedParetoResult, ObjectiveLog,
    ParetoQuantityOptions, ParetoSolver, PerformanceScoreOptions, PerformanceScorers, PointProblem,
    PointSolver, PopulationSolver, QuantityMapper, QuantityMappers, QuantityOptions,
    ResponseRecord, ResponseRetention, SamplingSolver, SolveResult, SolverDetails, SolverSelection,
    WorkflowOptions,
};
use designopt_point::{EvaluationBudget, LimitedMemoryBfgsOptions};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySequence};
use std::cell::RefCell;
use std::rc::Rc;

/// The first Python exception of a call, shared with the callables that outlive one borrow.
type ErrorSlot = Rc<RefCell<Option<PyErr>>>;

/// Check the keys of a wrapper options record and return the record.
///
/// Input: None (every field omitted) or a dictionary whose keys are in `allowed`. Error:
/// `ValueError("unknown <solver> solver option: <key>")` for another key.
fn wrapper<'py>(
    record: Option<&Bound<'py, PyDict>>,
    solver: &str,
    allowed: &[&str],
) -> PyResult<Option<Bound<'py, PyDict>>> {
    if let Some(record) = record {
        for key in record.keys() {
            let name: String = key.extract()?;
            if !allowed.contains(&name.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "unknown {solver} solver option: {name}"
                )));
            }
        }
    }
    Ok(record.cloned())
}

/// Return one wrapper field, or None when it is omitted or None.
fn field<'py>(
    record: Option<&Bound<'py, PyDict>>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(match record {
        Some(record) => record.get_item(name)?.filter(|value| !value.is_none()),
        None => None,
    })
}

/// Return one dictionary-valued wrapper field, or None when it is omitted.
fn dictionary_field<'py>(
    record: Option<&Bound<'py, PyDict>>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    field(record, name)?
        .map(|value| value.cast_into::<PyDict>().map_err(PyErr::from))
        .transpose()
}

/// Return the nonnegative integer seed of a seeded variant, 0 when omitted.
fn seed_field(record: Option<&Bound<'_, PyDict>>) -> PyResult<u64> {
    Ok(field(record, "seed")?
        .map(|value| super::scalars::checked_extract::<u64>(&value))
        .transpose()?
        .unwrap_or(0))
}

/// Return the merit policy of a gradient variant: the `evaluation` field, or the default without
/// terms.
fn evaluation_field(
    record: Option<&Bound<'_, PyDict>>,
    errors: &ErrorSlot,
) -> PyResult<EvaluationOptions> {
    Ok(field(record, "evaluation")?
        .map(|value| super::constrained::evaluation_options(&value, errors.clone()))
        .transpose()?
        .unwrap_or_default())
}

/// Canonical names of the point solvers (`PointSolver::as_str`), matched under the choice-name rule
/// of `designopt_core::choice_names`.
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
/// Inputs: a name of `SOLVER_NAMES`, the optional options record (layout on `solve`), and the error
/// slot of the call (merit transforms hold Python callables). Output: the `PointSolver` variant.
/// Errors: `ValueError` for an unknown name, an unknown key, or a field of the wrong kind. The
/// native workflow checks the values before any model call.
pub(super) fn point_solver(
    py: Python<'_>,
    name: &str,
    options: Option<&Bound<'_, PyDict>>,
    errors: &ErrorSlot,
) -> PyResult<PointSolver> {
    let population = ["options", "feasibility", "seed"];
    let gradient = ["options", "evaluation"];
    Ok(match designopt_core::choice!(name, SOLVER_NAMES) {
        Some("sqp") => PointSolver::Sqp(super::constrained::sqp_options(options)?),
        Some("slp") => PointSolver::Slp(super::constrained::slp_options(options)?),
        Some("augmented-lagrangian") => {
            PointSolver::AugmentedLagrangian(super::constrained::augmented_options(options)?)
        }
        Some("mma") => PointSolver::MovingAsymptotes(super::constrained::moving_options(options)?),
        Some("pattern-search") => {
            PointSolver::PatternSearch(super::pattern_constraints::options_from_python(options)?)
        }
        Some("truncated-newton") => {
            let record = wrapper(options, name, &gradient)?;
            PointSolver::TruncatedNewton(GradientSolver {
                options: super::truncated_newton::options(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                evaluation: evaluation_field(record.as_ref(), errors)?,
            })
        }
        Some("spectral-projected-gradient") => {
            let record = wrapper(options, name, &gradient)?;
            PointSolver::SpectralProjectedGradient(GradientSolver {
                options: super::spectral_projected_gradient::options(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                evaluation: evaluation_field(record.as_ref(), errors)?,
            })
        }
        Some("powell-conjugate-directions") => PointSolver::PowellConjugateDirections(
            super::powell_conjugate_directions::read_options(options, errors)?,
        ),
        Some("subplex") => PointSolver::Subplex(super::subplex::read_options(options, errors)?),
        Some("cobyla") => PointSolver::Cobyla(super::subplex::options_from_python(
            options,
            errors.clone(),
            super::interpolation::cobyla_options,
        )?),
        Some("uobyqa") => PointSolver::Uobyqa(super::subplex::options_from_python(
            options,
            errors.clone(),
            super::interpolation::uobyqa_options,
        )?),
        Some("newuoa") => PointSolver::Newuoa(super::subplex::options_from_python(
            options,
            errors.clone(),
            super::interpolation::newuoa_options,
        )?),
        Some("bobyqa") => PointSolver::Bobyqa(super::subplex::options_from_python(
            options,
            errors.clone(),
            super::interpolation::bobyqa_options,
        )?),
        Some("lincoa") => PointSolver::Lincoa(super::subplex::options_from_python(
            options,
            errors.clone(),
            super::interpolation::lincoa_options,
        )?),
        Some("implicit-filtering") => PointSolver::ImplicitFiltering(
            super::implicit_filtering::options_from_python(options, errors)?,
        ),
        Some("feasible-directions") => PointSolver::FeasibleDirections(
            super::constrained::feasible_directions_options(options)?,
        ),
        Some("interior-point") => {
            PointSolver::InteriorPoint(super::constrained::interior_point_options(options)?)
        }
        Some("trust-region-sqp") => {
            PointSolver::TrustRegionSqp(super::constrained::trust_region_sqp_options(options)?)
        }
        Some("filter-sqp") => {
            PointSolver::FilterSqp(super::constrained::filter_sqp_options(options)?)
        }
        Some("reduced-hessian-sqp") => PointSolver::ReducedHessianSqp(
            super::constrained::reduced_hessian_sqp_options(options)?,
        ),
        Some("generalized-reduced-gradient") => PointSolver::GeneralizedReducedGradient(
            super::constrained::generalized_reduced_gradient_options(options)?,
        ),
        Some("cobyqa") => PointSolver::Cobyqa(super::subplex::options_from_python(
            options,
            errors.clone(),
            super::interpolation::cobyqa_options,
        )?),
        Some("gradient-projection") => PointSolver::GradientProjection(
            super::constrained::gradient_projection_options(options)?,
        ),
        Some("nelder-mead") => {
            PointSolver::NelderMead(super::local_methods::simplex_options(options)?)
        }
        Some("nonlinear-branch-and-bound") => PointSolver::NonlinearBranchAndBound(
            super::integer_search::nonlinear_options(py, options, errors)?,
        ),
        Some("outer-approximation") => PointSolver::OuterApproximation(
            super::integer_search::outer_options(py, options, errors)?,
        ),
        Some("spatial-branch-and-bound") => PointSolver::SpatialBranchAndBound(
            super::integer_search::spatial_options(py, options, errors)?,
        ),
        Some("dividing-rectangles") => PointSolver::DividingRectangles(
            super::dividing_rectangles::options_from_python(py, options, errors)?,
        ),
        Some("simulated-annealing") => PointSolver::SimulatedAnnealing(
            super::simulated_annealing::options_from_python(py, options, errors)?,
        ),
        Some("basin-hopping") => PointSolver::BasinHopping(
            super::basin_hopping::options_from_python(py, options, errors)?,
        ),
        Some("simplicial-homology") => PointSolver::SimplicialHomology(
            super::simplicial_homology_global_optimization::options_from_python(
                py, options, errors,
            )?,
        ),
        Some("radial-basis") => PointSolver::RadialBasis(
            super::sequential_model::radial_options_from_python(py, options, errors)?,
        ),
        Some("tree-parzen") => PointSolver::TreeParzenEstimator(
            super::sequential_model::parzen_options_from_python(py, options, errors)?,
        ),
        Some("random-forest") => PointSolver::RandomForest(
            super::sequential_model::forest_options_from_python(py, options, errors)?,
        ),
        Some("multistart") => {
            PointSolver::Multistart(super::multistart::options_from_python(py, options, errors)?)
        }
        Some("esch") => {
            let record = wrapper(options, name, &population)?;
            PointSolver::Esch(PopulationSolver {
                options: super::esch::options(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                feasibility: super::population_domain::feasibility_options(
                    dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                    errors,
                )?,
                seed: seed_field(record.as_ref())?,
            })
        }
        Some("stogo") => PointSolver::Stogo(super::stogo::options_from_python(options)?),
        Some("controlled-random-search") => {
            let record = wrapper(options, name, &population)?;
            PointSolver::ControlledRandomSearch(PopulationSolver {
                options: super::controlled_random_search::options(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                feasibility: super::population_domain::feasibility_options(
                    dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                    errors,
                )?,
                seed: seed_field(record.as_ref())?,
            })
        }
        Some("stochastic-ranking-evolution-strategy") => {
            let record = wrapper(options, name, &population)?;
            PointSolver::StochasticRankingEvolutionStrategy(PopulationSolver {
                options: super::stochastic_ranking_evolution_strategy::options(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                feasibility: super::population_domain::feasibility_options(
                    dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                    errors,
                )?,
                seed: seed_field(record.as_ref())?,
            })
        }
        Some("natural-evolution-strategy") => {
            let record = wrapper(options, name, &population)?;
            PointSolver::NaturalEvolutionStrategy(PopulationSolver {
                options: super::natural_evolution_strategy::options(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                feasibility: super::population_domain::feasibility_options(
                    dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                    errors,
                )?,
                seed: seed_field(record.as_ref())?,
            })
        }
        Some("artificial-bee-colony") => {
            let record = wrapper(options, name, &population)?;
            PointSolver::ArtificialBeeColony(PopulationSolver {
                options: super::artificial_bee_colony::options(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                feasibility: super::population_domain::feasibility_options(
                    dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                    errors,
                )?,
                seed: seed_field(record.as_ref())?,
            })
        }
        Some("ant-colony") => {
            let record = wrapper(options, name, &population)?;
            PointSolver::AntColony(PopulationSolver {
                options: super::ant_colony::options(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                feasibility: super::population_domain::feasibility_options(
                    dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                    errors,
                )?,
                seed: seed_field(record.as_ref())?,
            })
        }
        Some("differential-evolution" | "particle-swarm" | "genetic-algorithm") => {
            let record = wrapper(options, name, &population)?;
            let (differential, swarm, genetic) = super::population::scalar_options(
                name,
                dictionary_field(record.as_ref(), "options")?.as_ref(),
            )?;
            let feasibility = super::population_domain::feasibility_options(
                dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                errors,
            )?;
            let seed = seed_field(record.as_ref())?;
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
            let record = wrapper(options, name, &population)?;
            PointSolver::CovarianceMatrixAdaptation(PopulationSolver {
                options: super::population_extra::covariance_options(
                    py,
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                feasibility: super::population_domain::feasibility_options(
                    dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                    errors,
                )?,
                seed: seed_field(record.as_ref())?,
            })
        }
        Some("sampling") => {
            let record = wrapper(
                options,
                name,
                &["options", "direct", "feasibility", "points", "seed"],
            )?;
            PointSolver::Sampling(SamplingSolver {
                options: super::population_extra::brute_options(
                    py,
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                direct: super::population_domain::direct_options(
                    dictionary_field(record.as_ref(), "direct")?.as_ref(),
                )?,
                feasibility: super::population_domain::feasibility_options(
                    dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                    errors,
                )?,
                points: field(record.as_ref(), "points")?
                    .map(|value| Ok::<_, PyErr>(value.extract::<RealArray2>()?.0))
                    .transpose()?,
                seed: seed_field(record.as_ref())?,
            })
        }
        Some("bayesian") => {
            let record = wrapper(options, name, &["options", "seed"])?;
            PointSolver::Bayesian(BayesianSolver {
                options: super::bayesian::bayesian_options(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                seed: seed_field(record.as_ref())?,
            })
        }
        Some(
            method @ ("steepest-descent" | "conjugate-gradient" | "quasi-newton"
            | "modified-newton"),
        ) => {
            let record = wrapper(options, name, &gradient)?;
            let options = super::gradient::method_options_onto(
                dictionary_field(record.as_ref(), "options")?.as_ref(),
                super::gradient::default_method_options(method),
            )?;
            let evaluation = evaluation_field(record.as_ref(), errors)?;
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
            let record = wrapper(options, name, &gradient)?;
            PointSolver::LimitedMemoryBfgs(GradientSolver {
                options: super::point::options_from_python(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                    LimitedMemoryBfgsOptions::default(),
                )?,
                evaluation: evaluation_field(record.as_ref(), errors)?,
            })
        }
        Some("trust-region") => {
            let record = wrapper(options, name, &gradient)?;
            PointSolver::TrustRegion(GradientSolver {
                options: super::local_methods::trust_options(
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?,
                evaluation: evaluation_field(record.as_ref(), errors)?,
            })
        }
        _ => {
            return Err(PyValueError::new_err(
                designopt_core::choice_names::unknown_choice("solver", name, SOLVER_NAMES),
            ));
        }
    })
}

/// Return the seed of a seeded native variant, or 0 for a solver without a random stream.
fn solver_seed(solver: &PointSolver) -> u64 {
    match solver {
        PointSolver::SimulatedAnnealing(solver) => solver.seed,
        PointSolver::Stogo(solver) => solver.seed,
        PointSolver::Esch(solver) => solver.seed,
        PointSolver::BasinHopping(solver) => solver.seed,
        PointSolver::RadialBasis(solver) => solver.seed,
        PointSolver::TreeParzenEstimator(solver) => solver.seed,
        PointSolver::RandomForest(solver) => solver.seed,
        PointSolver::Multistart(solver) => solver.seed,
        PointSolver::ControlledRandomSearch(solver) => solver.seed,
        PointSolver::StochasticRankingEvolutionStrategy(solver) => solver.seed,
        PointSolver::NaturalEvolutionStrategy(solver) => solver.seed,
        PointSolver::ArtificialBeeColony(solver) => solver.seed,
        PointSolver::AntColony(solver) => solver.seed,
        PointSolver::DifferentialEvolution(solver) => solver.seed,
        PointSolver::ParticleSwarm(solver) => solver.seed,
        PointSolver::GeneticAlgorithm(solver) => solver.seed,
        PointSolver::CovarianceMatrixAdaptation(solver) => solver.seed,
        PointSolver::Sampling(solver) => solver.seed,
        PointSolver::Bayesian(solver) => solver.seed,
        _ => 0,
    }
}

/// Read start rows: one design vector (one row) or a matrix with one design per row.
pub(super) fn design_rows(value: RealArrayDyn) -> PyResult<Array2<f64>> {
    match value.0.ndim() {
        1 => Ok(Array1::from_iter(value.0.iter().copied()).insert_axis(Axis(0))),
        2 => value
            .0
            .into_dimensionality()
            .map_err(|error| PyValueError::new_err(error.to_string())),
        _ => Err(PyValueError::new_err(
            "initial_design must be one design vector or a matrix with one design per row",
        )),
    }
}

/// Copy the objective calls of a solve log: one design matrix and one value vector per retained
/// call.
fn objective_log_to_python<'py>(
    py: Python<'py>,
    log: &ObjectiveLog,
) -> PyResult<Bound<'py, PyDict>> {
    super::point_records::record(py, log, &[])
}

/// Copy the constraint calls of a solve log: one design matrix and one residual list per retained
/// call.
fn constraint_log_to_python<'py>(
    py: Python<'py>,
    log: &ConstraintLog,
) -> PyResult<Bound<'py, PyDict>> {
    let item = super::point_records::record(py, log, &["values"])?;
    let values = PyList::empty(py);
    for records in &log.values {
        let call = PyList::empty(py);
        for record in records {
            call.append(PyConstraintResiduals {
                inner: record.clone(),
            })?;
        }
        values.append(call)?;
    }
    item.set_item("values", values)?;
    Ok(item)
}

/// Copy the native record of a solve phase as `{kind, result}`.
///
/// `kind` is `constrained`, `pattern-search`, `unconstrained-pattern-search`, `nelder-mead`,
/// `truncated-newton`, `spectral-projected-gradient`, `powell-conjugate-directions`, `subplex`, `implicit-filtering`,
/// `cobyla`, `uobyqa`, `newuoa`, `bobyqa`, `lincoa`,
/// `population`, `bayesian`, `gradient`, `limited-memory-bfgs`, `trust-region`, `sequential` (a
/// two-phase solve; its phases are `search_result` and `refinement_result`), or `custom`. `result`
/// is the record of the matching standalone function, or None for `sequential` and `custom`.
/// `solver` names a population record and gives its seed.
fn details_to_python<'py>(
    py: Python<'py>,
    details: &SolverDetails,
    solver: &PointSolver,
) -> PyResult<Bound<'py, PyDict>> {
    let (kind, record) = match details {
        SolverDetails::Constrained(record) => (
            "constrained",
            Some(super::constrained::result_to_python(py, record)?),
        ),
        SolverDetails::PatternSearch(record) => (
            "pattern-search",
            Some(super::pattern_constraints::result_to_python(py, record)?),
        ),
        SolverDetails::UnconstrainedPatternSearch(record) => (
            "unconstrained-pattern-search",
            Some(super::pattern::result_to_python(py, record)?),
        ),
        SolverDetails::TruncatedNewton(record) => (
            "truncated-newton",
            Some(super::truncated_newton::result(py, record)?),
        ),
        SolverDetails::SpectralProjectedGradient(record) => (
            "spectral-projected-gradient",
            Some(super::spectral_projected_gradient::result_to_python(
                py, record,
            )?),
        ),
        SolverDetails::PowellConjugateDirections(record) => (
            "powell-conjugate-directions",
            Some(super::powell_conjugate_directions::result(py, record)?),
        ),
        SolverDetails::Subplex(record) => (
            "subplex",
            Some(super::subplex::result_converter(py, record)?),
        ),
        SolverDetails::Cobyla(record) => {
            ("cobyla", Some(super::interpolation::result(py, record)?))
        }
        SolverDetails::Uobyqa(record) => {
            ("uobyqa", Some(super::interpolation::result(py, record)?))
        }
        SolverDetails::Newuoa(record) => {
            ("newuoa", Some(super::interpolation::result(py, record)?))
        }
        SolverDetails::Bobyqa(record) => {
            ("bobyqa", Some(super::interpolation::result(py, record)?))
        }
        SolverDetails::Lincoa(record) => {
            ("lincoa", Some(super::interpolation::result(py, record)?))
        }
        SolverDetails::ImplicitFiltering(record) => (
            "implicit-filtering",
            Some(super::implicit_filtering::result_to_python(py, record)?),
        ),
        SolverDetails::NelderMead(record) => (
            "nelder-mead",
            Some(super::local_methods::simplex_result(py, record)?),
        ),
        SolverDetails::NonlinearBranchAndBound(record) => {
            let PointSolver::NonlinearBranchAndBound(options) = solver else {
                return Err(PyValueError::new_err(
                    "expected nonlinear-branch-and-bound options for solver details",
                ));
            };
            (
                "nonlinear-branch-and-bound",
                Some(super::integer_search::nonlinear_result(
                    py, record, options,
                )?),
            )
        }
        SolverDetails::OuterApproximation(record) => {
            let PointSolver::OuterApproximation(options) = solver else {
                return Err(PyValueError::new_err(
                    "expected outer-approximation options for solver details",
                ));
            };
            (
                "outer-approximation",
                Some(super::integer_search::outer_result(py, record, options)?),
            )
        }
        SolverDetails::SpatialBranchAndBound(record) => {
            let PointSolver::SpatialBranchAndBound(options) = solver else {
                return Err(PyValueError::new_err(
                    "expected spatial-branch-and-bound options for solver details",
                ));
            };
            (
                "spatial-branch-and-bound",
                Some(super::integer_search::spatial_result(py, record, options)?),
            )
        }
        SolverDetails::DividingRectangles(record) => {
            let PointSolver::DividingRectangles(options) = solver else {
                return Err(PyValueError::new_err(
                    "expected dividing-rectangles options for solver details",
                ));
            };
            (
                "dividing-rectangles",
                Some(super::dividing_rectangles::result_to_python(
                    py, record, options,
                )?),
            )
        }
        SolverDetails::SimulatedAnnealing(record) => {
            let PointSolver::SimulatedAnnealing(options) = solver else {
                return Err(PyValueError::new_err(
                    "expected simulated-annealing options for solver details",
                ));
            };
            (
                "simulated-annealing",
                Some(super::simulated_annealing::result_to_python(
                    py, record, options,
                )?),
            )
        }
        SolverDetails::Stogo(record) => {
            ("stogo", Some(super::stogo::result_to_python(py, record)?))
        }
        SolverDetails::BasinHopping(record) => {
            let PointSolver::BasinHopping(options) = solver else {
                return Err(PyValueError::new_err(
                    "expected basin-hopping options for solver details",
                ));
            };
            (
                "basin-hopping",
                Some(super::basin_hopping::result_to_python(py, record, options)?),
            )
        }
        SolverDetails::SimplicialHomology(record) => {
            let PointSolver::SimplicialHomology(options) = solver else {
                return Err(PyValueError::new_err(
                    "expected simplicial-homology options for solver details",
                ));
            };
            (
                "simplicial-homology",
                Some(
                    super::simplicial_homology_global_optimization::result_to_python(
                        py, record, options,
                    )?,
                ),
            )
        }
        SolverDetails::RadialBasis(record) => (
            "radial-basis",
            Some(super::sequential_model::result_to_python(py, record)?),
        ),
        SolverDetails::TreeParzenEstimator(record) => (
            "tree-parzen",
            Some(super::sequential_model::result_to_python(py, record)?),
        ),
        SolverDetails::RandomForest(record) => (
            "random-forest",
            Some(super::sequential_model::result_to_python(py, record)?),
        ),
        SolverDetails::Multistart(record) => {
            let PointSolver::Multistart(options) = solver else {
                return Err(PyValueError::new_err(
                    "expected multistart options for solver details",
                ));
            };
            (
                "multistart",
                Some(super::multistart::result_to_python(py, record, options)?),
            )
        }
        SolverDetails::Population(record) => (
            "population",
            Some(super::population_domain::result_to_python(
                py,
                record,
                solver.as_str(),
                solver_seed(solver),
            )?),
        ),
        SolverDetails::Bayesian(record) => (
            "bayesian",
            Some(super::bayesian::result_to_python(
                py,
                record,
                &super::bayesian::ModelRegistry::default(),
            )?),
        ),
        SolverDetails::Gradient(record) => (
            "gradient",
            Some(super::gradient::result_to_python(py, (**record).clone())?),
        ),
        SolverDetails::LimitedMemoryBfgs(record) => (
            "limited-memory-bfgs",
            Some(super::point::result_to_python(py, record)?),
        ),
        SolverDetails::TrustRegion(record) => (
            "trust-region",
            Some(super::local_methods::trust_result(py, record)?),
        ),
        SolverDetails::Sequential => ("sequential", None),
        SolverDetails::Custom => ("custom", None),
    };
    let item = PyDict::new(py);
    item.set_item("kind", kind)?;
    item.set_item("result", record)?;
    Ok(item)
}

/// Copy one `SolveResult` envelope with its logs, phase results, recovery record, and native
/// details.
///
/// Inputs: the native envelope, the solver of its phase (or of the search phase of a two-phase
/// solve), and the refinement solver of a two-phase solve. Output: the `SolveResult` dictionary.
pub(super) fn solve_result_to_python<'py>(
    py: Python<'py>,
    result: &SolveResult,
    solver: &PointSolver,
    refinement: Option<&PointSolver>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", result.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", result.objective_value)?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("success", result.success)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item("message", &result.message)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item(
        "initial_point",
        result.initial_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("initial_objective_value", result.initial_objective_value)?;
    item.set_item(
        "final_constraints",
        result
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    item.set_item("objective_threshold", result.objective_threshold)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    item.set_item(
        "objective_log",
        result
            .objective_log
            .as_ref()
            .map(|log| objective_log_to_python(py, log))
            .transpose()?,
    )?;
    item.set_item(
        "constraint_log",
        result
            .constraint_log
            .as_ref()
            .map(|log| constraint_log_to_python(py, log))
            .transpose()?,
    )?;
    item.set_item(
        "search_result",
        result
            .search_result
            .as_ref()
            .map(|phase| solve_result_to_python(py, phase, solver, None))
            .transpose()?,
    )?;
    item.set_item(
        "refinement_result",
        result
            .refinement_result
            .as_ref()
            .map(|phase| solve_result_to_python(py, phase, refinement.unwrap_or(solver), None))
            .transpose()?,
    )?;
    item.set_item(
        "returned_phase",
        result.returned_phase.map(|phase| phase.as_str()),
    )?;
    item.set_item(
        "feasibility_result",
        result
            .feasibility_result
            .as_ref()
            .map(|record| {
                super::constrained::feasible_start_result_to_python(py, (**record).clone())
            })
            .transpose()?,
    )?;
    item.set_item("details", details_to_python(py, &result.details, solver)?)?;
    Ok(item)
}

/// Minimize a Python objective on bounds with one named solver and the workflow policies.
///
/// `solve` selects one native scalar solver by name, adds the workflow policies around it, and
/// returns one result envelope. The envelope copies the shared fields of the solver record and
/// keeps that record in `details`, so no evidence is lost and no verdict is computed again in
/// Python. `solve` checks the problem and the options of every phase before any callback. A
/// completed call does not certify a global optimum.
///
/// Parameters:
/// - `objective` (callable): `f(x) -> float`, or `f(rows) -> values` with `vectorized=True`.
/// - `initial_design` (1D or 2D array of float): one design, or one design per row. The local
///   solvers, "simulated-annealing", "basin-hopping", "stogo", "natural-evolution-strategy" and
///   "covariance-matrix-adaptation" need exactly one row.
/// - `bounds` (`PointBounds` or `DesignBox`).
/// - `solver` (str): one solver name (see Options records). Default "sqp", sequential quadratic
///   programming.
/// - `options` (dict or None): the options record of `solver`. Default None, the solver defaults.
/// - `constraints` (callable or None): returns `ConstraintResiduals`, or one per row with
///   `vectorized=True`. Default None.
/// - `nonfinite_policy`, `inequality_tolerances`, `equality_tolerances`: those of
///   `optimize_constrained`. The tolerances need `constraints`.
/// - `integer_variables` (list of int or None): zero-based integer coordinates, only for
///   "differential-evolution", "particle-swarm", "genetic-algorithm", "controlled-random-search",
///   "esch", "artificial-bee-colony", "sampling", "tree-parzen", "random-forest",
///   "nonlinear-branch-and-bound", "outer-approximation" and "spatial-branch-and-bound". Default None.
/// - `evaluation_budget` (int or None): maximum objective plus constraint rows of the whole solve.
///   Default None, no limit.
/// - `vectorized` (bool): the callbacks take a matrix of rows. Default False.
/// - `log_evaluations` (bool): keep every objective and constraint call in `objective_log` and
///   `constraint_log`. Default False.
/// - `log_history_limit` (int or None): retained calls per log. Default None, every call.
/// - `return_best_feasible` (bool): return the best feasible design among the start, the retained
///   history, and the final design; a replacement has status "best_feasible_selected". Default
///   False.
/// - `reuse_history_residuals` (bool): reuse the retained residuals in that selection; this assumes
///   a deterministic constraint model. Default True.
/// - `refinement` (str or None): a second solver that starts from the returned design. Default
///   None.
/// - `refinement_options` (dict or None): the options record of `refinement`. It needs
///   `refinement`.
/// - `feasible_start` (dict or None): `FeasibleStartOptions` keys; recover a feasible start before
///   each constrained phase and keep the record in `feasibility_result`. `{}` uses the defaults.
///   Default None, no recovery.
/// - `return_constraint_tolerance` (float or None): one finite nonnegative residual tolerance for
///   every returned-design decision, at most the smallest source tolerance. Default None, the
///   source tolerances.
/// - `constraint_backoff` (float): finite nonnegative margin that tightens the inequalities and
///   bounds of each solver phase. Default 0.
/// - `backoff_tolerance` (float or None): residual tolerance of the tightened problem. Default
///   None, the smallest back-off divided by 10. It needs a positive back-off.
///
/// Options records: `sqp`, `slp`, `augmented-lagrangian`, `mma`, `feasible-directions`,
/// `gradient-projection`, `interior-point`, `trust-region-sqp`, `filter-sqp`, `reduced-hessian-sqp`,
/// `generalized-reduced-gradient` and `cobyqa` take the options of
/// `optimize_constrained` (an optional `common` dictionary plus the method keys). `pattern-search`
/// takes the options of `pattern_search_with_constraints`. `nelder-mead`, `subplex`,
/// `cobyla`, `uobyqa`, `newuoa`, `bobyqa`, `lincoa`,
/// `nonlinear-branch-and-bound`, `outer-approximation`, `spatial-branch-and-bound`,
/// `implicit-filtering`, `powell-conjugate-directions`, `dividing-rectangles`, `simulated-annealing`,
/// `basin-hopping`, `stogo`, `multistart`, `simplicial-homology`, `radial-basis`, `tree-parzen` and `random-forest` take their standalone options. The other solvers take a record of wrapper fields, where each inner `options` is
/// the record of the matching standalone function and `seed` defaults to 0:
/// - `{options, feasibility, seed}` for `differential-evolution`, `particle-swarm`,
///   `genetic-algorithm`, `controlled-random-search`, `esch`, `stochastic-ranking-evolution-strategy`,
///   `natural-evolution-strategy`, `artificial-bee-colony`, `ant-colony` and `covariance-matrix-adaptation`;
/// - `{options, direct, feasibility, points, seed}` for `sampling`;
/// - `{options, seed}` for `bayesian`;
/// - `{options, evaluation}` for `steepest-descent`, `conjugate-gradient`, `quasi-newton`,
///   `modified-newton`, `limited-memory-bfgs`, `truncated-newton`, `spectral-projected-gradient` and `trust-region`.
///
/// Use `linear_constraints` instead of a callback for affine rows, as in `lincoa`.
/// The absolute `linear_tolerance` applies to all rows and defaults to 1e-6.
///
/// Returns a dictionary with the fields of the native `SolveResult` (designopt-point), which
/// documents each field and status: `point`, `objective_value`, `status`, `solver_status`,
/// `success`, `feasible`, `constraint_violation`, `message`, `n_iterations`, `counts`,
/// `initial_point`, `initial_objective_value`, `final_constraints`, `objective_threshold`,
/// `elapsed_seconds`, `objective_log`, `constraint_log`, `search_result`, `refinement_result`,
/// `returned_phase`, `feasibility_result`, and `details` (`{kind, result}` with the native record
/// of the solver). `success` is True only for a converged or threshold stop at a verified feasible
/// design. `constraint_violation` is None exactly when `feasible` is None.
///
/// Raises:
/// - `ValueError` for an unknown solver, an unknown options key, `refinement_options` without
///   `refinement`, tolerances without `constraints`, or another invalid input.
/// - The first exception of a Python callback, unchanged.
#[pyfunction(signature = (objective, initial_design, bounds, *, solver="sqp", options=None, constraints=None, linear_constraints=None, linear_tolerance=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, integer_variables=None, evaluation_budget=None, vectorized=false, log_evaluations=false, log_history_limit=None, return_best_feasible=false, reuse_history_residuals=true, refinement=None, refinement_options=None, feasible_start=None, return_constraint_tolerance=None, constraint_backoff=0.0, backoff_tolerance=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the problem, the solver selection, and every workflow policy as keywords."
)]
fn solve<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    bounds: &Bound<'py, PyAny>,
    solver: &str,
    options: Option<&Bound<'py, PyDict>>,
    constraints: Option<Bound<'py, PyAny>>,
    linear_constraints: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] linear_tolerance: Option<f64>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<Vec<usize>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] evaluation_budget: Option<usize>,
    vectorized: bool,
    log_evaluations: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] log_history_limit: Option<usize>,
    return_best_feasible: bool,
    reuse_history_residuals: bool,
    refinement: Option<&str>,
    refinement_options: Option<&Bound<'py, PyDict>>,
    feasible_start: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] return_constraint_tolerance: Option<
        f64,
    >,
    #[pyo3(from_py_with = super::scalars::checked_extract)] constraint_backoff: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] backoff_tolerance: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = super::extract_point_bounds(bounds)?;
    let errors: ErrorSlot = Rc::new(RefCell::new(None));
    let selected = point_solver(py, solver, options, &errors)?;
    if refinement.is_none() && refinement_options.is_some() {
        return Err(PyValueError::new_err(
            "refinement_options needs a refinement solver",
        ));
    }
    let workflow = WorkflowOptions {
        log_evaluations,
        log_history_limit,
        return_best_feasible,
        reuse_history_residuals,
        refinement: refinement
            .map(|name| point_solver(py, name, refinement_options, &errors))
            .transpose()?,
        feasible_start: feasible_start
            .map(|record| super::constrained::feasible_start_options(py, Some(record)))
            .transpose()?,
        return_constraint_tolerance,
        constraint_backoff,
        backoff_tolerance,
    };
    if constraints.is_none() && (inequality_tolerances.is_some() || equality_tolerances.is_some()) {
        return Err(PyValueError::new_err(
            "nonlinear tolerances require a constraints callback",
        ));
    }
    let initial = design_rows(initial_design)?;
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut residuals = constraints
        .as_ref()
        .map(|callable| super::point::PythonConstraints {
            py,
            callable,
            errors: &errors,
            vectorized,
        });
    let mut linear = super::interpolation::linear_rows(
        bounds.dimension(),
        linear_constraints,
        linear_tolerance,
        constraints.is_some(),
    )?;
    let mut nonlinear = if let Some(rows) = &mut linear {
        Some(super::interpolation::bind_linear(rows, linear_tolerance)?)
    } else {
        residuals
            .as_mut()
            .map(|residuals| {
                super::constrained::apply_nonfinite_policy(
                    NonlinearConstraints::with_optional_tolerances(
                        residuals,
                        inequality_tolerances.map(|array| array.0),
                        equality_tolerances.map(|array| array.0),
                    )
                    .map_err(native_error)?,
                    nonfinite_policy,
                )
            })
            .transpose()?
    };
    let mut problem = PointProblem {
        objective: &mut scalar,
        constraints: nonlinear.as_mut(),
        bounds,
        initial_design: initial,
        integer_variables: integer_variables.unwrap_or_default(),
        evaluation_budget: EvaluationBudget {
            total: evaluation_budget,
        },
    };
    let result = designopt_point::workflow::solve(
        &mut problem,
        SolverSelection::Native(&selected),
        &workflow,
    );
    drop(problem);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    solve_result_to_python(py, &result, &selected, workflow.refinement.as_ref())
}

/// Read a mapper reply: a matrix, a vector (one column), a scalar for one row, or None for an
/// absent group.
///
/// Inputs: the Python reply, the number of usable rows of the call, and whether None (an absent
/// constraint group) is allowed. Output: one row per usable row; the native workflow checks the row
/// count and values.
fn mapper_rows(value: &Bound<'_, PyAny>, rows: usize, absent: bool) -> PyResult<Array2<f64>> {
    if value.is_none() && absent {
        return Ok(Array2::zeros((rows, 0)));
    }
    let array = value.extract::<RealArrayDyn>()?.0;
    match array.ndim() {
        0 if rows == 1 => Ok(Array2::from_elem(
            (1, 1),
            array.iter().copied().next().unwrap_or(f64::NAN),
        )),
        1 => Ok(Array1::from_iter(array.iter().copied()).insert_axis(Axis(1))),
        2 => array
            .into_dimensionality()
            .map_err(|error| PyValueError::new_err(error.to_string())),
        _ => Err(PyValueError::new_err(
            "a mapper must return a real matrix with one row per design",
        )),
    }
}

/// Python bottom-up mapping: full design rows -> `MappingResponse`.
struct PythonMapping<'a, 'py> {
    py: Python<'py>,
    callable: &'a Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}

impl BottomUpMapping for PythonMapping<'_, '_> {
    /// Send copied design rows in one call and copy the returned response.
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        if self.errors.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        match self
            .callable
            .call1((samples.to_owned().into_pyarray(self.py),))
            .and_then(|value| {
                Ok(value
                    .extract::<PyRef<'_, PyMappingResponse>>()?
                    .inner
                    .clone())
            }) {
            Ok(response) => Ok(response),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Read the shared options of the mapped workflows.
fn mapped_options(
    fixed_variables: Option<BooleanArray1>,
    response_retention: &str,
    maximum_response_records: Option<usize>,
    evaluation_budget: Option<usize>,
    noisy_repeat_evaluations: bool,
    response_cache_size: usize,
) -> PyResult<MappedOptions> {
    let retention = ResponseRetention::from_name(response_retention).ok_or_else(|| {
        PyValueError::new_err(format!(
            "response_retention must be none, metrics, or all, not {response_retention}"
        ))
    })?;
    Ok(MappedOptions {
        fixed_variables: fixed_variables.map(|flags| flags.0.to_vec()),
        response_retention: retention,
        maximum_response_records,
        evaluation_budget: EvaluationBudget {
            total: evaluation_budget,
        },
        noisy_repeat_evaluations,
        response_cache_size,
    })
}

/// Read the merit record of `optimize_quantities_of_interest`, with the optional `scalarizer`
/// callable.
///
/// Input: None or an `EvaluationOptions` dictionary. A non-callable `scalarizer` raises
/// `ValueError`; the other keys follow `constrained::evaluation_options`. Output: the native merit
/// policy.
fn quantity_evaluation(
    value: Option<&Bound<'_, PyDict>>,
    errors: &ErrorSlot,
) -> PyResult<EvaluationOptions> {
    let Some(value) = value else {
        return Ok(EvaluationOptions::default());
    };
    let rest = value.copy()?;
    let scalarizer = rest.get_item("scalarizer")?.filter(|item| !item.is_none());
    if rest.contains("scalarizer")? {
        rest.del_item("scalarizer")?;
    }
    let mut options = super::constrained::evaluation_options(rest.as_any(), errors.clone())?;
    if let Some(callable) = scalarizer {
        if !callable.is_callable() {
            return Err(PyValueError::new_err("scalarizer must be callable"));
        }
        let callable = callable.unbind();
        let errors = errors.clone();
        options.scalarizer = Some(Scalarizer::new(move |values: ArrayView2<'_, f64>| {
            Python::attach(|py| {
                match callable
                    .bind(py)
                    .call1((values.to_owned().into_pyarray(py),))
                    .and_then(|reply| reply.extract::<RealArray1>())
                {
                    Ok(reply) => Ok(reply.0),
                    Err(error) => callback_failure(&errors, error),
                }
            })
        }));
    }
    Ok(options)
}

/// Copy one mapping record: the full designs and their performance and physical-feasibility
/// measures.
fn response_to_python<'py>(
    py: Python<'py>,
    record: &ResponseRecord,
) -> PyResult<Bound<'py, PyDict>> {
    super::point_records::record(py, record, &[])
}

/// Copy the retained mapping records in call order.
fn responses_to_python<'py>(
    py: Python<'py>,
    records: &[ResponseRecord],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for record in records {
        list.append(response_to_python(py, record)?)?;
    }
    Ok(list)
}

/// Copy a mapped scalar result: the full design, the objective, the solve envelope, and the
/// records.
fn mapped_result_to_python<'py>(
    py: Python<'py>,
    result: &MappedOptimizationResult,
    solver: &PointSolver,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("design", result.design.to_owned().into_pyarray(py))?;
    item.set_item("objective", result.objective)?;
    item.set_item(
        "optimization",
        solve_result_to_python(py, &result.optimization, solver, None)?,
    )?;
    item.set_item("evaluations", responses_to_python(py, &result.evaluations)?)?;
    item.set_item("number_of_evaluations", result.number_of_evaluations)?;
    item.set_item("response_retention", result.response_retention.as_str())?;
    item.set_item("responses_truncated", result.responses_truncated)?;
    item.set_item(
        "final_evaluation",
        result
            .final_evaluation
            .as_ref()
            .map(|record| response_to_python(py, record))
            .transpose()?,
    )?;
    Ok(item)
}

/// Copy a mapped Pareto result: the reconstructed archive, its verdicts, and the native Pareto
/// record.
fn mapped_pareto_to_python<'py>(
    py: Python<'py>,
    result: &MappedParetoResult,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("designs", result.designs.to_owned().into_pyarray(py))?;
    item.set_item("objectives", result.objectives.to_owned().into_pyarray(py))?;
    item.set_item("rejected", result.rejected.to_owned().into_pyarray(py))?;
    item.set_item(
        "final_feasible",
        result.final_feasible.to_owned().into_pyarray(py),
    )?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("success", result.success)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("final_hypervolume", result.final_hypervolume)?;
    item.set_item("message", &result.message)?;
    item.set_item(
        "optimization",
        super::population_domain::pareto_result_to_python(py, &result.optimization, seed)?,
    )?;
    item.set_item("evaluations", responses_to_python(py, &result.evaluations)?)?;
    item.set_item(
        "final_evaluation",
        result
            .final_evaluation
            .as_ref()
            .map(|record| response_to_python(py, record))
            .transpose()?,
    )?;
    item.set_item("number_of_evaluations", result.number_of_evaluations)?;
    item.set_item("response_retention", result.response_retention.as_str())?;
    item.set_item("responses_truncated", result.responses_truncated)?;
    Ok(item)
}

/// The Python mappers of one mapped quantity call.
struct PythonMappers<'a, 'py> {
    py: Python<'py>,
    errors: &'a RefCell<Option<PyErr>>,
    objective: &'a Bound<'py, PyAny>,
    inequality: Option<&'a Bound<'py, PyAny>>,
    equality: Option<&'a Bound<'py, PyAny>>,
    combined: Option<&'a Bound<'py, PyAny>>,
}

impl PythonMappers<'_, '_> {
    /// Call one mapper with copied `[performance, physical]` measures and read its rows.
    fn rows(
        &self,
        callable: &Bound<'_, PyAny>,
        performance: ArrayView2<'_, f64>,
        physical: ArrayView2<'_, f64>,
        absent: bool,
    ) -> Result<Array2<f64>> {
        if self.errors.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        let rows = performance.nrows();
        match callable
            .call1((
                performance.to_owned().into_pyarray(self.py),
                physical.to_owned().into_pyarray(self.py),
            ))
            .and_then(|value| mapper_rows(&value, rows, absent))
        {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(self.errors, error),
        }
    }

    /// Call the combined mapper and read `(inequality, equality)`; None or zero columns is an
    /// absent group.
    fn groups(
        &self,
        performance: ArrayView2<'_, f64>,
        physical: ArrayView2<'_, f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        if self.errors.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        let rows = performance.nrows();
        let reply = self
            .combined
            .expect("combined mapper supplied")
            .call1((
                performance.to_owned().into_pyarray(self.py),
                physical.to_owned().into_pyarray(self.py),
            ))
            .and_then(|value| {
                let groups = value.cast_into::<PySequence>()?;
                if groups.len()? != 2 {
                    return Err(PyValueError::new_err(
                        "a combined mapper must return (inequality, equality)",
                    ));
                }
                Ok((
                    mapper_rows(&groups.get_item(0)?, rows, true)?,
                    mapper_rows(&groups.get_item(1)?, rows, true)?,
                ))
            });
        match reply {
            Ok(groups) => Ok(groups),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Run one mapped quantity workflow (scalar or Pareto) after its inputs are read.
///
/// Inputs: the Python mapping and mappers, and a closure that runs the native workflow
/// with the native mappers. Output: the closure's result after the first Python exception check.
fn with_mappers<'py, T>(
    py: Python<'py>,
    mapping: &Bound<'py, PyAny>,
    callables: &PythonMappers<'_, 'py>,
    run: impl FnOnce(&mut dyn BottomUpMapping, &mut QuantityMappers<'_>) -> Result<T>,
) -> PyResult<T> {
    let mut native_mapping = PythonMapping {
        py,
        callable: mapping,
        errors: callables.errors,
    };
    let mut objective = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        callables.rows(callables.objective, performance, physical, false)
    };
    let mut inequality = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        callables.rows(
            callables.inequality.expect("inequality mapper supplied"),
            performance,
            physical,
            true,
        )
    };
    let mut equality = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        callables.rows(
            callables.equality.expect("equality mapper supplied"),
            performance,
            physical,
            true,
        )
    };
    let mut combined = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        callables.groups(performance, physical)
    };
    let mut mappers = QuantityMappers {
        objective: &mut objective,
        inequality: callables
            .inequality
            .map(|_| &mut inequality as &mut QuantityMapper<'_>),
        equality: callables
            .equality
            .map(|_| &mut equality as &mut QuantityMapper<'_>),
        combined: callables
            .combined
            .map(|_| &mut combined as &mut CombinedQuantityMapper<'_>),
    };
    let result = run(&mut native_mapping, &mut mappers);
    if let Some(error) = callables.errors.borrow_mut().take() {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Minimize mapped quantities of a Python bottom-up mapping over the free design coordinates.
///
/// A bottom-up mapping maps full design rows to performance and physical-feasibility measures.
/// Mappers turn the measures of each usable row into the solver objective and constraint residuals.
/// A row with `+inf` in a raw measure is rejected: the mappers do not see it, it gets the objective
/// placeholder 1.0, and an extra last inequality (the rejection column) is +1 for it and -1 for
/// other rows. A placeholder never makes a design feasible, because the final check reads the raw
/// response. Success does not certify a global optimum.
///
/// Parameters:
/// - `mapping` (callable): `mapping(designs) -> MappingResponse` for full design rows.
/// - `initial_design` (1D or 2D array of float): one full design, or zero rows.
/// - `lower`, `upper` (1D array of float): bounds of every variable or of the free variables only.
/// - `objective` (callable): `f(performance, physical) -> rows` with one finite column or more.
/// - `inequality`, `equality` (callable or None): `f(performance, physical) -> rows`; feasible when
///   `<= 0` and when 0. Default None.
/// - `combined` (callable or None): `f(performance, physical) -> (inequality, equality)` in one
///   call. It excludes `inequality` and `equality`. Default None.
/// - `fixed_variables` (1D array of bool or None): True keeps the initial value of that variable.
///   Default None.
/// - `solver`, `options`: the solver selection of `solve`. Default "sqp".
/// - `response_retention` (str): "none", "metrics" (the first and the most recent record), or
///   "all". Default "metrics".
/// - `maximum_response_records` (int or None): cap of the retained records. Default None.
/// - `evaluation_budget` (int or None): maximum solver callback rows. Default None.
/// - `noisy_repeat_evaluations` (bool): False reuses responses through a cache and qualifies the
///   returned design from it; True qualifies it with one fresh observation. Default False.
/// - `constraint_tolerance` (float or None): tolerance of the fresh-observation check. Default
///   None, the tolerance of the solver verdict.
/// - `response_cache_size` (int): positive number of cached requests. Default 1.
/// - `evaluation` (dict or None): the merit record of the solver objective (`EvaluationOptions`
///   keys). Its `scalarizer(objective_rows) -> values` reduces two or more objective columns; the
///   default is the finite row sum. Default None.
///
/// A mapper reply is a matrix with one row per usable row, a vector (one column), or a scalar for a
/// one-row call. None or zero columns is an absent constraint group.
///
/// Returns a dictionary:
/// - `design` (1D array of float) and `objective` (float): the returned full design and its
///   objective.
/// - `optimization` (dict): the `solve` result of the solver. A returned rejected design has status
///   "rejected_design"; a Bayesian result is qualified by its selected observation.
/// - `evaluations` (list of dict): the retained records `{designs, performance,
///   physical_feasibility}`.
/// - `number_of_evaluations` (int), `response_retention` (str), `responses_truncated` (bool), and
///   `final_evaluation` (dict or None).
///
/// Raises:
/// - `ValueError` for invalid input, `combined` together with a separate constraint mapper, or an
///   invalid mapper reply.
/// - The first exception of a Python callback, unchanged.
#[pyfunction(signature = (mapping, initial_design, lower, upper, objective, *, inequality=None, equality=None, combined=None, fixed_variables=None, solver="sqp", options=None, response_retention="metrics", maximum_response_records=None, evaluation_budget=None, noisy_repeat_evaluations=false, constraint_tolerance=None, response_cache_size=1, evaluation=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the mapping, the mappers, the solver selection, and the workflow controls."
)]
fn optimize_quantities_of_interest<'py>(
    py: Python<'py>,
    mapping: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    lower: RealArray1,
    upper: RealArray1,
    objective: Bound<'py, PyAny>,
    inequality: Option<Bound<'py, PyAny>>,
    equality: Option<Bound<'py, PyAny>>,
    combined: Option<Bound<'py, PyAny>>,
    fixed_variables: Option<BooleanArray1>,
    solver: &str,
    options: Option<&Bound<'py, PyDict>>,
    response_retention: &str,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_response_records: Option<usize>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] evaluation_budget: Option<usize>,
    noisy_repeat_evaluations: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] constraint_tolerance: Option<f64>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] response_cache_size: usize,
    evaluation: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let errors: ErrorSlot = Rc::new(RefCell::new(None));
    let selected = point_solver(py, solver, options, &errors)?;
    let settings = QuantityOptions {
        mapped: mapped_options(
            fixed_variables,
            response_retention,
            maximum_response_records,
            evaluation_budget,
            noisy_repeat_evaluations,
            response_cache_size,
        )?,
        constraint_tolerance,
        evaluation: quantity_evaluation(evaluation, &errors)?,
    };
    let initial = design_rows(initial_design)?;
    let callables = PythonMappers {
        py,
        errors: &errors,
        objective: &objective,
        inequality: inequality.as_ref(),
        equality: equality.as_ref(),
        combined: combined.as_ref(),
    };
    let result = with_mappers(py, &mapping, &callables, |native_mapping, mappers| {
        designopt_point::workflow::optimize_quantities_of_interest(
            native_mapping,
            initial.view(),
            lower.as_array(),
            upper.as_array(),
            mappers,
            SolverSelection::Native(&selected),
            &settings,
        )
    })?;
    mapped_result_to_python(py, &result, &selected)
}

/// Run Pareto search on two or more mapped objective columns of a Python bottom-up mapping.
///
/// The mapping, the mappers, and the shared keywords are those of
/// `optimize_quantities_of_interest`. The bounds must be finite. Success does not certify a
/// complete Pareto front.
///
/// Parameters:
/// - `options` (dict or None): `{options, feasibility, seed}`: the options of
///   `pareto_search_domain`, its feasibility record without merit terms, and the seed (default 0).
///   Default None.
/// - The other parameters are those of `optimize_quantities_of_interest`.
///
/// Returns a dictionary: `designs`, `objectives`, `rejected`, `final_feasible`, `status`,
/// `success`, `feasible`, `final_hypervolume`, `message`, `optimization` (the native Pareto
/// record), `evaluations`, `final_evaluation`, `number_of_evaluations`, `response_retention`, and
/// `responses_truncated`.
///
/// Raises the errors of `optimize_quantities_of_interest`.
#[pyfunction(signature = (mapping, initial_design, lower, upper, objective, *, inequality=None, equality=None, combined=None, fixed_variables=None, options=None, response_retention="metrics", maximum_response_records=None, evaluation_budget=None, noisy_repeat_evaluations=false, constraint_tolerance=None, response_cache_size=1))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the mapping, the mappers, and the workflow controls as keywords."
)]
fn optimize_quantities_of_interest_pareto<'py>(
    py: Python<'py>,
    mapping: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    lower: RealArray1,
    upper: RealArray1,
    objective: Bound<'py, PyAny>,
    inequality: Option<Bound<'py, PyAny>>,
    equality: Option<Bound<'py, PyAny>>,
    combined: Option<Bound<'py, PyAny>>,
    fixed_variables: Option<BooleanArray1>,
    options: Option<&Bound<'py, PyDict>>,
    response_retention: &str,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_response_records: Option<usize>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] evaluation_budget: Option<usize>,
    noisy_repeat_evaluations: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] constraint_tolerance: Option<f64>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] response_cache_size: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let errors: ErrorSlot = Rc::new(RefCell::new(None));
    let record = wrapper(
        options,
        "pareto-search",
        &["options", "feasibility", "seed"],
    )?;
    let seed = seed_field(record.as_ref())?;
    let settings = ParetoQuantityOptions {
        mapped: mapped_options(
            fixed_variables,
            response_retention,
            maximum_response_records,
            evaluation_budget,
            noisy_repeat_evaluations,
            response_cache_size,
        )?,
        constraint_tolerance,
        pareto: ParetoSolver {
            options: super::population_extra::pareto_options(
                py,
                dictionary_field(record.as_ref(), "options")?.as_ref(),
            )?,
            feasibility: super::population_domain::feasibility_options(
                dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                &errors,
            )?,
            seed,
        },
    };
    let initial = design_rows(initial_design)?;
    let callables = PythonMappers {
        py,
        errors: &errors,
        objective: &objective,
        inequality: inequality.as_ref(),
        equality: equality.as_ref(),
        combined: combined.as_ref(),
    };
    let result = with_mappers(py, &mapping, &callables, |native_mapping, mappers| {
        designopt_point::workflow::optimize_quantities_of_interest_pareto(
            native_mapping,
            initial.view(),
            lower.as_array(),
            upper.as_array(),
            mappers,
            &settings,
        )
    })?;
    mapped_pareto_to_python(py, &result, seed)
}

/// Read one score rule of the performance-score workflow: None (the default rule), a rule name, or
/// a callable.
///
/// Output: the rule name (None for a callable or the default) and the optional Python scorer.
fn score_rule<'py>(
    value: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Option<String>, Option<Bound<'py, PyAny>>)> {
    match value {
        None => Ok((None, None)),
        Some(value) if value.is_callable() => Ok((None, Some(value.clone()))),
        Some(value) => Ok((Some(value.extract::<String>()?), None)),
    }
}

/// Minimize the deficit score of a Python design evaluator under its weighted physical-feasibility
/// deficits.
///
/// The objective is the deficit score of the weighted performance deficits. The inequality
/// residuals are the physical-feasibility deficits multiplied by `physical_feasibility_weight`.
///
/// Parameters:
/// - `evaluator` (callable or `NativeEvaluator`): `evaluator(designs) -> DesignEvaluation` for full
///   design rows. A `NativeEvaluator` runs natively.
/// - `initial_design`, `lower`, `upper`, `fixed_variables`: those of
///   `optimize_quantities_of_interest`.
/// - `performance_weight`, `physical_feasibility_weight` (float or 1D array of float): positive
///   finite weights. Default 1.0.
/// - `score_good` (str, callable, or None): "geometric-mean" (default) or "worst-case", or
///   `f(deficits, weights) -> one score per row`.
/// - `score_bad` (str, callable, or None): "euclidean-norm" (default) or "worst-case", or a scorer
///   of the same form.
/// - `evaluation` (dict or None): the merit record of the solver objective, without `scalarizer`,
///   because the score is one column. Default None.
/// - The other parameters are those of `optimize_quantities_of_interest`.
///
/// Returns the dictionary of `optimize_quantities_of_interest`. The final check also requires every
/// raw physical-feasibility deficit of the qualifying observation to be `<= 0`; otherwise the
/// status is "final_feasibility_failed".
///
/// Raises `ValueError` for invalid input or an unknown score rule, `RuntimeError` for an evaluator
/// without a performance requirement, and the first exception of a Python callback, unchanged.
#[pyfunction(signature = (evaluator, initial_design, lower, upper, *, performance_weight=None, physical_feasibility_weight=None, fixed_variables=None, score_good=None, score_bad=None, solver="sqp", options=None, response_retention="metrics", maximum_response_records=None, evaluation_budget=None, noisy_repeat_evaluations=false, response_cache_size=1, evaluation=None), text_signature = "(evaluator, initial_design, lower, upper, *, performance_weight=1.0, physical_feasibility_weight=1.0, fixed_variables=None, score_good=None, score_bad=None, solver='sqp', options=None, response_retention='metrics', maximum_response_records=None, evaluation_budget=None, noisy_repeat_evaluations=False, response_cache_size=1, evaluation=None)")]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the evaluator, the score rules, the solver selection, and the workflow controls."
)]
fn optimize_performance_score<'py>(
    py: Python<'py>,
    evaluator: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    lower: RealArray1,
    upper: RealArray1,
    performance_weight: Option<RealArrayDyn>,
    physical_feasibility_weight: Option<RealArrayDyn>,
    fixed_variables: Option<BooleanArray1>,
    score_good: Option<Bound<'py, PyAny>>,
    score_bad: Option<Bound<'py, PyAny>>,
    solver: &str,
    options: Option<&Bound<'py, PyDict>>,
    response_retention: &str,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_response_records: Option<usize>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] evaluation_budget: Option<usize>,
    noisy_repeat_evaluations: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] response_cache_size: usize,
    evaluation: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let errors: ErrorSlot = Rc::new(RefCell::new(None));
    let selected = point_solver(py, solver, options, &errors)?;
    let (good_name, good_callable) = score_rule(score_good.as_ref())?;
    let (bad_name, bad_callable) = score_rule(score_bad.as_ref())?;
    let mut settings = PerformanceScoreOptions {
        mapped: mapped_options(
            fixed_variables,
            response_retention,
            maximum_response_records,
            evaluation_budget,
            noisy_repeat_evaluations,
            response_cache_size,
        )?,
        evaluation: evaluation
            .map(|value| super::constrained::evaluation_options(value, errors.clone()))
            .transpose()?
            .unwrap_or_default(),
        ..PerformanceScoreOptions::default()
    };
    if let Some(weight) = super::scalar_or_vector(performance_weight, "performance_weight")? {
        settings.performance_weight = weight;
    }
    if let Some(weight) =
        super::scalar_or_vector(physical_feasibility_weight, "physical_feasibility_weight")?
    {
        settings.physical_feasibility_weight = weight;
    }
    if let Some(name) = good_name {
        settings.score_good = GoodScorePolicy::from_name(&name).ok_or_else(|| {
            PyValueError::new_err(format!(
                "score_good must be geometric-mean, worst-case, or a callable, not {name}"
            ))
        })?;
    }
    if let Some(name) = bad_name {
        settings.score_bad = BadScorePolicy::from_name(&name).ok_or_else(|| {
            PyValueError::new_err(format!(
                "score_bad must be euclidean-norm, worst-case, or a callable, not {name}"
            ))
        })?;
    }
    let initial = design_rows(initial_design)?;
    let scorer = |callable: Option<Bound<'py, PyAny>>| {
        callable.map(|callable| super::evaluators::PythonScore {
            callback: callable.unbind(),
            errors: errors.clone(),
        })
    };
    let mut good = scorer(good_callable);
    let mut bad = scorer(bad_callable);
    let scorers = PerformanceScorers {
        score_good: good.as_mut().map(|score| score as &mut dyn DeficitScore),
        score_bad: bad.as_mut().map(|score| score as &mut dyn DeficitScore),
    };
    let mut native_evaluator = super::evaluators::PythonEvaluator::new(py, evaluator, &errors)?;
    let result = designopt_point::workflow::optimize_performance_score(
        &mut native_evaluator,
        initial.view(),
        lower.as_array(),
        upper.as_array(),
        SolverSelection::Native(&selected),
        &settings,
        scorers,
    );
    drop(native_evaluator);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    mapped_result_to_python(py, &result.map_err(native_error)?, &selected)
}

/// Register the solve workflow and the mapped workflows.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(solve, module)?)?;
    module.add_function(wrap_pyfunction!(optimize_quantities_of_interest, module)?)?;
    module.add_function(wrap_pyfunction!(
        optimize_quantities_of_interest_pareto,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(optimize_performance_score, module)?)?;
    Ok(())
}
