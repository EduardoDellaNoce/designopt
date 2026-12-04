//! Bind box stochastic solution space optimization (SSO), greedy box trimming, and the Python
//! sampler and trimmer adapters.

use super::evaluators::{PythonEvaluator, PythonScore};
use super::regions::to_python;
use super::{
    BooleanArray1, PyDesignBox, PyDesignEvaluation, RealArray2, RealArrayDyn, callback_failure,
    native_error, scalar_or_vector,
};
use designopt_core::{BadScorePolicy, DeficitScoringPolicy, GoodScorePolicy, Result};
use designopt_sso::{
    BoxIterationRecord, BoxOptimizationResult, BoxSampler, BoxSsoCallbacks, BoxSsoOptions,
    BoxTrimmer, DesignLabels, GrowthAdaptation, LeannessPolicy, OptimizationPhase,
    PerformanceScorers, RandomProvenance, RequirementSpace, TrimOptions, TrimResult,
    TrimmingOrderMode, TrimmingPasses, optimize_box_with, trim_box,
};
use ndarray::{ArrayView1, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::RngCore;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::{cell::RefCell, rc::Rc};

/// Return the `ValueError` for a text that names no choice; the message lists the accepted names.
fn invalid_choice(name: &str, value: &str, valid: &[&str]) -> PyErr {
    PyValueError::new_err(format!(
        "{name} must be one of {}; got '{value}'",
        designopt_core::choice_names::choice_list(valid)
    ))
}

/// Read a scoring policy mapping: `good` ("geometric-mean" or "worst-case") and `bad`
/// ("euclidean-norm" or "worst-case").
pub(super) fn scoring_from_python(
    dictionary: &Bound<'_, PyDict>,
) -> PyResult<DeficitScoringPolicy> {
    let mut policy = DeficitScoringPolicy::default();
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let choice: String = super::scalars::checked_extract(&value)?;
        match name.as_str() {
            "good" => {
                policy.good = GoodScorePolicy::from_name(&choice).ok_or_else(|| {
                    invalid_choice(
                        "good score policy",
                        &choice,
                        &["geometric-mean", "worst-case"],
                    )
                })?;
            }
            "bad" => {
                policy.bad = BadScorePolicy::from_name(&choice).ok_or_else(|| {
                    invalid_choice(
                        "bad score policy",
                        &choice,
                        &["euclidean-norm", "worst-case"],
                    )
                })?;
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown scoring option: {name}"
                )));
            }
        }
    }
    Ok(policy)
}

/// Return the names of both ranking policies of a scoring policy.
fn scoring_to_python<'py>(
    py: Python<'py>,
    policy: &DeficitScoringPolicy,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("good", policy.good.as_str())?;
    item.set_item("bad", policy.bad.as_str())?;
    Ok(item)
}

/// Read the `trimming` mapping of the box options; omitted keys keep the native defaults.
fn trim_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<TrimOptions> {
    let mut options = TrimOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "slack" => options.slack = super::scalars::checked_extract(&value)?,
                "maximum_passes" => {
                    options.maximum_passes = super::scalars::checked_extract(&value)?
                }
                "passes" => {
                    let choice = value.extract::<String>()?;
                    options.passes = TrimmingPasses::from_name(&choice).ok_or_else(|| {
                        invalid_choice("passes", &choice, &["single", "full", "reduced"])
                    })?;
                }
                "workers" => {
                    let count: usize = super::scalars::checked_extract(&value)?;
                    options.workers = designopt_core::parallel::WorkerCount::new(count)
                        .ok_or_else(|| {
                            PyValueError::new_err("trimming workers must be positive")
                        })?;
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown trimming option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read the `options` mapping of `optimize_box`; omitted keys keep the native defaults.
///
/// A box run keeps no physical score, so the mapping has no physical scoring keys. An unknown key
/// raises `ValueError`.
pub(super) fn sso_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<BoxSsoOptions> {
    let mut options = BoxSsoOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "requirement_space" => {
                    let choice = value.extract::<String>()?;
                    options.requirement_space =
                        RequirementSpace::from_name(&choice).ok_or_else(|| {
                            invalid_choice(
                                "requirement_space",
                                &choice,
                                &["Omega0", "Omega1", "Omega2", "Omega3"],
                            )
                        })?;
                }
                "number_samples" => {
                    options.number_samples = super::scalars::checked_extract(&value)?
                }
                "performance_scoring" => {
                    options.performance_scoring = scoring_from_python(value.cast::<PyDict>()?)?
                }
                "performance_weights" => {
                    options.performance_weights = if value.is_none() {
                        None
                    } else {
                        scalar_or_vector(Some(value.extract::<RealArrayDyn>()?), &name)?
                    }
                }
                "exploration_samples" => {
                    options.exploration_samples = super::scalars::checked_extract(&value)?
                }
                "consolidation_samples" => {
                    options.consolidation_samples = super::scalars::checked_extract(&value)?
                }
                "maximum_iterations" => {
                    options.maximum_iterations = super::scalars::checked_extract(&value)?
                }
                "maximum_exploration_iterations" => {
                    options.maximum_exploration_iterations =
                        super::scalars::checked_extract(&value)?
                }
                "maximum_consolidation_iterations" => {
                    options.maximum_consolidation_iterations =
                        super::scalars::checked_extract(&value)?
                }
                "maximum_function_evaluations" => {
                    options.maximum_function_evaluations = super::scalars::checked_extract(&value)?
                }
                "maximum_exploration_evaluations" => {
                    options.maximum_exploration_evaluations =
                        super::scalars::checked_extract(&value)?
                }
                "maximum_consolidation_evaluations" => {
                    options.maximum_consolidation_evaluations =
                        super::scalars::checked_extract(&value)?
                }
                "growth_rate" => options.growth_rate = super::scalars::checked_extract(&value)?,
                "adaptive_growth" => {
                    options.adaptive_growth = super::scalars::checked_extract(&value)?
                }
                "do_not_adapt_on_full_purity" => {
                    options.do_not_adapt_on_full_purity = super::scalars::checked_extract(&value)?
                }
                "minimum_growth_rate" => {
                    options.minimum_growth_rate = super::scalars::checked_extract(&value)?
                }
                "maximum_growth_rate" => {
                    options.maximum_growth_rate = super::scalars::checked_extract(&value)?
                }
                "minimum_purity_for_adaptation" => {
                    options.minimum_purity_for_adaptation = super::scalars::checked_extract(&value)?
                }
                "maximum_purity_for_adaptation" => {
                    options.maximum_purity_for_adaptation = super::scalars::checked_extract(&value)?
                }
                "minimum_growth_factor" => {
                    options.minimum_growth_factor = super::scalars::checked_extract(&value)?
                }
                "maximum_growth_factor" => {
                    options.maximum_growth_factor = super::scalars::checked_extract(&value)?
                }
                "target_accepted_fraction" => {
                    options.target_accepted_fraction = super::scalars::checked_extract(&value)?
                }
                "minimum_purity_reset" => {
                    options.minimum_purity_reset = super::scalars::checked_extract(&value)?
                }
                "growth_adaptation" => {
                    let choice = value.extract::<String>()?;
                    options.growth_adaptation =
                        GrowthAdaptation::from_name(&choice).ok_or_else(|| {
                            invalid_choice(
                                "growth_adaptation",
                                &choice,
                                &["linear", "volume", "volume-conservative"],
                            )
                        })?;
                }
                "minimum_growth_exponent" => {
                    options.minimum_growth_exponent = super::scalars::checked_extract(&value)?
                }
                "exploration_geometry_tolerance" => {
                    options.exploration_geometry_tolerance =
                        super::scalars::checked_extract(&value)?
                }
                "exploration_purity" => {
                    options.exploration_purity = super::scalars::checked_extract(&value)?
                }
                "consolidation_purity" => {
                    options.consolidation_purity = super::scalars::checked_extract(&value)?
                }
                "fixed_exploration_iterations" => {
                    options.fixed_exploration_iterations = super::scalars::checked_extract(&value)?
                }
                "fixed_consolidation_iterations" => {
                    options.fixed_consolidation_iterations =
                        super::scalars::checked_extract(&value)?
                }
                "trimming_order" => {
                    let choice = value.extract::<String>()?;
                    options.trimming_order =
                        TrimmingOrderMode::from_name(&choice).ok_or_else(|| {
                            invalid_choice(
                                "trimming_order",
                                &choice,
                                &[
                                    "score-ascending",
                                    "score-descending",
                                    "score-ascending-then-descending",
                                    "random",
                                ],
                            )
                        })?;
                }
                "leanness_order" => {
                    let choice = value.extract::<String>()?;
                    options.leanness_order =
                        TrimmingOrderMode::from_name(&choice).ok_or_else(|| {
                            invalid_choice(
                                "leanness_order",
                                &choice,
                                &[
                                    "score-ascending",
                                    "score-descending",
                                    "score-ascending-then-descending",
                                    "random",
                                ],
                            )
                        })?;
                }
                "trimming" => options.trimming = trim_options(Some(value.cast::<PyDict>()?))?,
                "apply_leanness" => {
                    let choice = value.extract::<String>()?;
                    options.apply_leanness =
                        LeannessPolicy::from_name(&choice).ok_or_else(|| {
                            invalid_choice(
                                "apply_leanness",
                                &choice,
                                &["always", "end-only", "never"],
                            )
                        })?;
                }
                "retain_history" => {
                    options.retain_history = super::scalars::checked_extract(&value)?
                }
                "save_evaluated_samples" => {
                    options.save_evaluated_samples = super::scalars::checked_extract(&value)?
                }
                "save_evaluation" => {
                    options.save_evaluation = super::scalars::checked_extract(&value)?
                }
                "save_evaluation_metadata" => {
                    options.save_evaluation_metadata = super::scalars::checked_extract(&value)?
                }
                "save_labels" => options.save_labels = super::scalars::checked_extract(&value)?,
                "save_geometry_change" => {
                    options.save_geometry_change = super::scalars::checked_extract(&value)?
                }
                "save_candidate_box_before_trim" => {
                    options.save_candidate_box_before_trim =
                        super::scalars::checked_extract(&value)?
                }
                "save_candidate_box_after_trim" => {
                    options.save_candidate_box_after_trim = super::scalars::checked_extract(&value)?
                }
                _ => return Err(PyValueError::new_err(format!("unknown box option: {name}"))),
            }
        }
    }
    Ok(options)
}

/// Copy the effective box options into a dictionary with lowercase choice names.
pub(super) fn options_to_python<'py>(
    py: Python<'py>,
    options: &BoxSsoOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("requirement_space", options.requirement_space.as_str())?;
    item.set_item("number_samples", options.number_samples)?;
    item.set_item(
        "performance_scoring",
        scoring_to_python(py, &options.performance_scoring)?,
    )?;
    item.set_item(
        "performance_weights",
        options
            .performance_weights
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item("exploration_samples", &options.exploration_samples)?;
    item.set_item("consolidation_samples", &options.consolidation_samples)?;
    item.set_item("maximum_iterations", options.maximum_iterations)?;
    item.set_item(
        "maximum_exploration_iterations",
        options.maximum_exploration_iterations,
    )?;
    item.set_item(
        "maximum_consolidation_iterations",
        options.maximum_consolidation_iterations,
    )?;
    item.set_item(
        "maximum_function_evaluations",
        options.maximum_function_evaluations,
    )?;
    item.set_item(
        "maximum_exploration_evaluations",
        options.maximum_exploration_evaluations,
    )?;
    item.set_item(
        "maximum_consolidation_evaluations",
        options.maximum_consolidation_evaluations,
    )?;
    item.set_item("growth_rate", options.growth_rate)?;
    item.set_item("save_geometry_change", options.save_geometry_change)?;
    item.set_item("adaptive_growth", options.adaptive_growth)?;
    item.set_item(
        "do_not_adapt_on_full_purity",
        options.do_not_adapt_on_full_purity,
    )?;
    item.set_item("minimum_growth_rate", options.minimum_growth_rate)?;
    item.set_item("maximum_growth_rate", options.maximum_growth_rate)?;
    item.set_item(
        "minimum_purity_for_adaptation",
        options.minimum_purity_for_adaptation,
    )?;
    item.set_item(
        "maximum_purity_for_adaptation",
        options.maximum_purity_for_adaptation,
    )?;
    item.set_item("minimum_growth_factor", options.minimum_growth_factor)?;
    item.set_item("maximum_growth_factor", options.maximum_growth_factor)?;
    item.set_item("target_accepted_fraction", options.target_accepted_fraction)?;
    item.set_item("minimum_purity_reset", options.minimum_purity_reset)?;
    item.set_item("growth_adaptation", options.growth_adaptation.as_str())?;
    item.set_item("minimum_growth_exponent", options.minimum_growth_exponent)?;
    item.set_item(
        "exploration_geometry_tolerance",
        options.exploration_geometry_tolerance,
    )?;
    item.set_item("exploration_purity", options.exploration_purity)?;
    item.set_item("consolidation_purity", options.consolidation_purity)?;
    item.set_item(
        "fixed_exploration_iterations",
        options.fixed_exploration_iterations,
    )?;
    item.set_item(
        "fixed_consolidation_iterations",
        options.fixed_consolidation_iterations,
    )?;
    item.set_item("trimming_order", options.trimming_order.as_str())?;
    item.set_item("leanness_order", options.leanness_order.as_str())?;
    let trimming = PyDict::new(py);
    trimming.set_item("slack", options.trimming.slack)?;
    trimming.set_item("maximum_passes", options.trimming.maximum_passes)?;
    trimming.set_item("passes", options.trimming.passes.as_str())?;
    trimming.set_item("workers", options.trimming.workers.get())?;
    item.set_item("trimming", trimming)?;
    item.set_item("apply_leanness", options.apply_leanness.as_str())?;
    item.set_item("retain_history", options.retain_history)?;
    item.set_item("save_evaluated_samples", options.save_evaluated_samples)?;
    item.set_item("save_evaluation", options.save_evaluation)?;
    item.set_item("save_evaluation_metadata", options.save_evaluation_metadata)?;
    item.set_item("save_labels", options.save_labels)?;
    item.set_item(
        "save_candidate_box_before_trim",
        options.save_candidate_box_before_trim,
    )?;
    item.set_item(
        "save_candidate_box_after_trim",
        options.save_candidate_box_after_trim,
    )?;
    Ok(item)
}

/// Return a new dictionary with the default options of `optimize_box`, including full greedy
/// trimming.
///
/// The keys are the fields of the native `BoxSsoOptions` (designopt-sso), which documents their
/// meanings: sample counts (`number_samples`, `exploration_samples`, `consolidation_samples`),
/// iteration and evaluation budgets, growth controls (`growth_rate`, `adaptive_growth`,
/// `growth_adaptation`, and their bounds), purity thresholds, `requirement_space` ("Omega0" to
/// "Omega3"), `performance_scoring` (`{"good": ..., "bad": ...}`), `performance_weights`,
/// `trimming_order` and `leanness_order` ("score-ascending", "score-descending",
/// "score-ascending-then-descending", or "random"), `apply_leanness` ("always", "end-only", or
/// "never"), `trimming` (`slack`, `maximum_passes`, `passes` ("single", "full", or "reduced"), and
/// `workers`), and the retention switches (`retain_history` and the `save_*` keys).
#[pyfunction]
fn box_sso_defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    options_to_python(py, &BoxSsoOptions::default())
}

/// Copy the trimmed box and its search-completeness record.
fn trim_to_python<'py>(py: Python<'py>, result: &TrimResult) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "candidate_box",
        PyDesignBox {
            inner: result.candidate_box.clone(),
        },
    )?;
    item.set_item("measure", result.measure)?;
    item.set_item("passes_completed", result.passes_completed)?;
    item.set_item("search_complete", result.search_complete)?;
    item.set_item("residual_exclusions", result.residual_exclusions)?;
    item.set_item(
        "residual_exclusion_indices",
        result.residual_exclusion_indices.clone(),
    )?;
    item.set_item(
        "all_requested_exclusions_removed",
        result.all_requested_exclusions_removed(),
    )?;
    Ok(item)
}

/// Copy one iteration; a record that was not requested stays None.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &BoxIterationRecord,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item(
        "phase",
        match record.phase {
            OptimizationPhase::Exploration => "exploration",
            OptimizationPhase::Consolidation => "consolidation",
        },
    )?;
    item.set_item("number_samples", record.number_samples)?;
    item.set_item("number_good", record.number_good)?;
    item.set_item(
        "number_physically_feasible",
        record.number_physically_feasible,
    )?;
    item.set_item("number_acceptable", record.number_acceptable)?;
    item.set_item("number_useful", record.number_useful)?;
    item.set_item("number_joint", record.number_joint)?;
    item.set_item("purity", record.purity)?;
    item.set_item("growth_rate", record.growth_rate)?;
    item.set_item(
        "growth_rate_update",
        to_python(py, &record.growth_rate_update)?,
    )?;
    item.set_item(
        "growth_rate_after_rollback",
        record.growth_rate_after_rollback,
    )?;
    item.set_item("geometry_change", record.geometry_change)?;
    item.set_item("rolled_back", record.rolled_back)?;
    item.set_item("measure_before", record.measure_before)?;
    item.set_item("measure_after", record.measure_after)?;
    item.set_item(
        "interval_size_before_trim",
        record.interval_size_before_trim.clone().into_pyarray(py),
    )?;
    item.set_item(
        "interval_size_after_trim",
        record.interval_size_after_trim.clone().into_pyarray(py),
    )?;
    // The shared stage record serializes directly: one entry per stage, None for a stage that did
    // not run.
    item.set_item("timings", to_python(py, &record.timings)?)?;
    item.set_item(
        "candidate_box_before_trim",
        record
            .candidate_box_before_trim
            .as_ref()
            .map(|inner| PyDesignBox {
                inner: inner.clone(),
            }),
    )?;
    item.set_item(
        "candidate_box_after_trim",
        record
            .candidate_box_after_trim
            .as_ref()
            .map(|inner| PyDesignBox {
                inner: inner.clone(),
            }),
    )?;
    item.set_item(
        "samples",
        record
            .samples
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "evaluation",
        record.evaluation.as_ref().map(|inner| PyDesignEvaluation {
            inner: inner.clone(),
        }),
    )?;
    item.set_item(
        "evaluation_metadata",
        super::metadata_to_python(py, record.evaluation_metadata.as_ref())?,
    )?;
    let labels = record
        .labels
        .as_ref()
        .map(|labels| labels_into_python(py, labels.clone()))
        .transpose()?;
    item.set_item("labels", labels)?;
    item.set_item(
        "trimming",
        record
            .trimming
            .as_ref()
            .map(|result| trim_to_python(py, result))
            .transpose()?,
    )?;
    Ok(item)
}

/// Move one row-aligned label record into a dictionary of five NumPy arrays without copying them.
fn labels_into_python<'py>(py: Python<'py>, labels: DesignLabels) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("score", labels.score.into_pyarray(py))?;
    dictionary.set_item(
        "is_good_performance",
        labels.is_good_performance.into_pyarray(py),
    )?;
    dictionary.set_item(
        "is_physically_feasible",
        labels.is_physically_feasible.into_pyarray(py),
    )?;
    dictionary.set_item("is_acceptable", labels.is_acceptable.into_pyarray(py))?;
    dictionary.set_item("is_useful", labels.is_useful.into_pyarray(py))?;
    Ok(dictionary)
}

/// Convert one finished iteration record and move its retained sample arrays into Python.
///
/// The output equals `iteration_to_python`, including the key order. The record is consumed, so the
/// samples, evaluation, and label arrays move into Python instead of being copied. A progress
/// callback observes a record that the solver still owns, so it uses `iteration_to_python`.
fn iteration_into_python<'py>(
    py: Python<'py>,
    mut record: BoxIterationRecord,
) -> PyResult<Bound<'py, PyDict>> {
    let samples = record.samples.take();
    let evaluation = record.evaluation.take();
    let labels = record.labels.take();
    // The taken fields are None here; the copy below sets their keys in the usual order.
    let item = iteration_to_python(py, &record)?;
    item.set_item("samples", samples.map(|array| array.into_pyarray(py)))?;
    item.set_item(
        "evaluation",
        evaluation.map(|inner| PyDesignEvaluation { inner }),
    )?;
    item.set_item(
        "labels",
        labels
            .map(|labels| labels_into_python(py, labels))
            .transpose()?,
    )?;
    Ok(item)
}

/// Convert a finished run result and move its retained iteration arrays into Python.
///
/// The output equals `result_to_python`, including the key order. Use it when the caller drops the
/// native result after the conversion; it halves the peak memory of a retained history.
fn result_into_python<'py>(
    py: Python<'py>,
    mut result: BoxOptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let records = std::mem::take(&mut result.iterations);
    let item = result_to_python(py, &result)?;
    let iterations = PyList::empty(py);
    for record in records {
        iterations.append(iteration_into_python(py, record)?)?;
    }
    item.set_item("iterations", iterations)?;
    Ok(item)
}

/// Copy a run result; no success flag is added.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &BoxOptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "initial_design",
        PyDesignBox {
            inner: result.initial_design.clone(),
        },
    )?;
    item.set_item(
        "design_space",
        PyDesignBox {
            inner: result.design_space.clone(),
        },
    )?;
    item.set_item(
        "candidate_box",
        PyDesignBox {
            inner: result.candidate_box.clone(),
        },
    )?;
    item.set_item("options", options_to_python(py, &result.options)?)?;
    item.set_item(
        "effective_options",
        options_to_python(py, &result.effective_options)?,
    )?;
    item.set_item(
        "evaluator_snapshot",
        super::metadata_to_python(py, result.evaluator_snapshot.as_ref())?,
    )?;
    let iterations = PyList::empty(py);
    for record in &result.iterations {
        iterations.append(iteration_to_python(py, record)?)?;
    }
    item.set_item("iterations", iterations)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("evaluated_rows", result.evaluated_rows)?;
    item.set_item("evaluation_batches", result.evaluation_batches)?;
    item.set_item(
        "termination_reason",
        to_python(py, &result.termination_reason)?,
    )?;
    item.set_item(
        "termination_reasons",
        to_python(py, &result.termination_reasons)?,
    )?;
    item.set_item(
        "operation_summary",
        to_python(py, &result.operation_summary)?,
    )?;
    item.set_item(
        "has_useful_retained_evidence",
        result.has_useful_retained_evidence,
    )?;
    item.set_item("final_measure", result.final_measure)?;
    item.set_item("domain_measure", result.domain_measure)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    item.set_item(
        "finalization_timings",
        to_python(py, &result.finalization_timings)?,
    )?;
    let provenance = result
        .random_provenance
        .as_ref()
        .map(|value| -> PyResult<_> {
            let dictionary = PyDict::new(py);
            dictionary.set_item("algorithm", &value.algorithm)?;
            dictionary.set_item("seed", value.seed)?;
            Ok(dictionary)
        })
        .transpose()?;
    item.set_item("random_provenance", provenance)?;
    item.set_item(
        "initial_rng_state",
        to_python(py, &result.initial_rng_state)?,
    )?;
    Ok(item)
}

/// Adapt a Python sampler: `sampler(bounds, count, seed)` returns `count` sample rows.
///
/// The callable receives a copied `DesignBox`, the requested count, and an int seed drawn from the
/// run stream. Native code checks the shape, the finite values, and the containment. The box SSO
/// and the component samplers use it.
pub(super) struct PythonSampler<'a, 'py> {
    pub(super) callback: Bound<'py, PyAny>,
    pub(super) errors: &'a RefCell<Option<PyErr>>,
}
impl BoxSampler for PythonSampler<'_, '_> {
    /// Pass the copied bounds, the count, and a seed; copy the returned rows.
    fn sample(
        &mut self,
        bounds: &designopt_core::DesignBox,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<ndarray::Array2<f64>> {
        match self
            .callback
            .call1((
                PyDesignBox {
                    inner: bounds.clone(),
                },
                count,
                rng.next_u64(),
            ))
            .and_then(|value| Ok(value.extract::<RealArray2>()?.0))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Adapt a Python trimmer; native code checks the containment and the returned record.
///
/// The box SSO workflows and the X-Ray stored trim use it with the same call protocol, which
/// `optimize_box` documents.
pub(super) struct PythonTrimmer<'a, 'py> {
    pub(super) py: Python<'py>,
    pub(super) callback: Bound<'py, PyAny>,
    pub(super) errors: &'a RefCell<Option<PyErr>>,
}
impl BoxTrimmer for PythonTrimmer<'_, '_> {
    /// Pass copies of the samples, labels, and orders, the candidate box, and the options; require
    /// every result field.
    fn trim(
        &mut self,
        samples: ArrayView2<'_, f64>,
        viable: ArrayView1<'_, bool>,
        orders: &[Vec<usize>],
        candidate: &designopt_core::DesignBox,
        options: &TrimOptions,
        _measure: &designopt_sso::BoxMeasure<'_>,
    ) -> Result<TrimResult> {
        let result = (|| -> PyResult<TrimResult> {
            let options = to_python(self.py, options)?;
            let result = self.callback.call1((
                samples.to_owned().into_pyarray(self.py),
                viable.to_owned().into_pyarray(self.py),
                orders.to_vec(),
                PyDesignBox {
                    inner: candidate.clone(),
                },
                options,
            ))?;
            let dictionary = result.cast::<PyDict>()?;
            let get = |name: &str| {
                dictionary.get_item(name)?.ok_or_else(|| {
                    PyValueError::new_err(format!("missing trim result field: {name}"))
                })
            };
            // The two residual-row keys of `trim_box` results are accepted and ignored: the
            // workflow recounts the residual rows for every trimmer, so a returned `trim_box`
            // result is a valid reply.
            for (key, _) in dictionary {
                if !matches!(
                    key.extract::<String>()?.as_str(),
                    "candidate_box"
                        | "measure"
                        | "passes_completed"
                        | "search_complete"
                        | "residual_exclusions"
                        | "residual_exclusion_indices"
                        | "all_requested_exclusions_removed"
                ) {
                    return Err(PyValueError::new_err("unknown trim result field"));
                }
            }
            Ok(TrimResult {
                candidate_box: get("candidate_box")?
                    .extract::<PyRef<'_, PyDesignBox>>()?
                    .inner
                    .clone(),
                measure: super::scalars::checked_extract(&get("measure")?)?,
                passes_completed: super::scalars::checked_extract(&get("passes_completed")?)?,
                search_complete: super::scalars::checked_extract(&get("search_complete")?)?,
                residual_exclusions: super::scalars::checked_extract(&get("residual_exclusions")?)?,
                // The workflow recounts the residual rows for every trimmer.
                residual_exclusion_indices: Vec::new(),
            })
        })();
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Approximate a box solution space with sampled evaluator batches.
///
/// The run alternates growth and trimming of a candidate box. Finite samples do not certify the box
/// between the samples, and a stop is not a global optimum.
///
/// Parameters:
/// - `evaluator` (callable or `NativeEvaluator`): takes a float64 sample matrix and returns a
///   `DesignEvaluation`. A `NativeEvaluator` runs without a Python call, with the same results and
///   errors.
/// - `initial` (`DesignBox`): the initial candidate box.
/// - `domain` (`DesignBox`): the design space.
/// - `options` (dict or None): overrides of `box_sso_defaults()`, which lists the keys.
/// - `seed` (int): the seed of an independent ChaCha8 stream. The draws do not reproduce NumPy.
///   Default 0.
/// - `progress` (callable or None): receives a copied iteration dictionary; True stops the run.
/// - `measure` (callable or None): `measure(box, useful_fraction)` returns a finite nonnegative
///   float; `useful_fraction` can be None. It runs on the calling thread, so it raises `ValueError`
///   together with more than one trimming worker.
/// - `sampler` (callable or None): `sampler(bounds, count, seed)` returns `count` rows inside the
///   `DesignBox` `bounds`.
/// - `trimmer` (callable or None): `trimmer(samples, viable, orders, candidate, options)` returns a
///   dictionary with every field of a `trim_box` result.
/// - `growth_adaptation` (callable or None): `growth_adaptation(purity, target, dimension,
///   added_fraction)` returns the new growth rate.
/// - `geometry_change` (callable or None): `geometry_change(previous, current)` takes two
///   `DesignBox` values and returns a finite nonnegative change. Set
///   `options["save_geometry_change"]` to retain it.
/// - `scorers` (dict or None): `performance_good` and `performance_bad`, callables `(deficits,
///   weights) -> scores` that replace the built-in performance scores. Another key raises
///   `ValueError`.
/// - `ordering` (callable or None): takes the scores of the local samples (1D array) and returns a
///   list of complete exclusion permutations (lists of int) for the trimming. It replaces
///   `options["trimming_order"]`.
/// - `leanness_ordering` (callable or None): as `ordering`, for the leanness step; it must return
///   one order. It replaces `options["leanness_order"]`.
/// - `evaluator_snapshot` (callable or None): called once as `evaluator_snapshot(evaluator)`, after
///   the input checks and before the first batch, also when no batch runs. The returned object (or
///   None) is the result key `evaluator_snapshot`, by identity.
///
/// Returns: a dictionary with the candidate box, the termination, the counts, the elapsed seconds,
/// the random-stream record, and the optional sampled records.
///
/// Raises:
/// - `ValueError`: invalid input or an unknown option key.
///
/// The first exception of a Python callable is raised unchanged; callbacks run attached to Python.
#[pyfunction(name = "optimize_box", signature = (evaluator, initial, domain, *, options=None, seed=0, progress=None, measure=None, sampler=None, trimmer=None, growth_adaptation=None, geometry_change=None, scorers=None, ordering=None, leanness_ordering=None, evaluator_snapshot=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python keyword controls expose distinct model, geometry, and callback inputs."
)]
fn py_optimize_box<'py>(
    py: Python<'py>,
    evaluator: Bound<'py, PyAny>,
    initial: &PyDesignBox,
    domain: &PyDesignBox,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    progress: Option<Bound<'py, PyAny>>,
    measure: Option<Bound<'py, PyAny>>,
    sampler: Option<Bound<'py, PyAny>>,
    trimmer: Option<Bound<'py, PyAny>>,
    growth_adaptation: Option<Bound<'py, PyAny>>,
    geometry_change: Option<Bound<'py, PyAny>>,
    scorers: Option<&Bound<'py, PyDict>>,
    ordering: Option<Bound<'py, PyAny>>,
    leanness_ordering: Option<Bound<'py, PyAny>>,
    evaluator_snapshot: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = sso_options(options)?;
    let errors = Rc::new(RefCell::new(None));
    // A NativeEvaluator runs natively; any other callable is called through Python.
    let mut evaluator =
        PythonEvaluator::new(py, evaluator, &errors)?.with_snapshot(evaluator_snapshot)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut progress_callback = |record: &BoxIterationRecord| {
        let observed = iteration_to_python(py, record)
            .and_then(|item| {
                progress
                    .as_ref()
                    .expect("progress adapter is used only when supplied")
                    .call1((item,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match observed {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let measure_callback = |bounds: &designopt_core::DesignBox, fraction: Option<f64>| {
        let result = measure
            .as_ref()
            .expect("measure adapter is used only when supplied")
            .call1((
                PyDesignBox {
                    inner: bounds.clone(),
                },
                fraction,
            ))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut sampling = sampler.as_ref().map(|callback| PythonSampler {
        callback: callback.clone(),
        errors: &errors,
    });
    let mut trimming = trimmer.as_ref().map(|callback| PythonTrimmer {
        py,
        callback: callback.clone(),
        errors: &errors,
    });
    let mut growth =
        |purity: f64, target: f64, dimension: usize, added_fraction: f64| match growth_adaptation
            .as_ref()
            .expect("supplied growth callback")
            .call1((purity, target, dimension, added_fraction))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        };
    let mut geometry = |previous: &designopt_core::DesignBox,
                        current: &designopt_core::DesignBox| {
        let observed = geometry_change
            .as_ref()
            .expect("supplied geometry-change callback")
            .call1((
                PyDesignBox {
                    inner: previous.clone(),
                },
                PyDesignBox {
                    inner: current.clone(),
                },
            ))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value));
        match observed {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut order = |scores: ArrayView1<'_, f64>| match ordering
        .as_ref()
        .expect("supplied ordering callback")
        .call1((scores.to_owned().into_pyarray(py),))
        .and_then(|value| super::scalars::checked_extract::<Vec<Vec<usize>>>(&value))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let mut leanness_order = |scores: ArrayView1<'_, f64>| match leanness_ordering
        .as_ref()
        .expect("supplied leanness ordering callback")
        .call1((scores.to_owned().into_pyarray(py),))
        .and_then(|value| super::scalars::checked_extract::<Vec<Vec<usize>>>(&value))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    // A box run keeps no physical score, so only the performance scorer keys exist here.
    let (mut performance_good, mut performance_bad) = (None, None);
    if let Some(scorers) = scorers {
        for (key, value) in scorers {
            let callback = if value.is_none() {
                None
            } else {
                Some(PythonScore {
                    callback: value.unbind(),
                    errors: errors.clone(),
                })
            };
            match key.extract::<String>()?.as_str() {
                "performance_good" => performance_good = callback,
                "performance_bad" => performance_bad = callback,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown scorer callback: {name}"
                    )));
                }
            }
        }
    }
    let mut callbacks = BoxSsoCallbacks {
        geometry_change: if geometry_change.is_some() {
            Some(&mut geometry)
        } else {
            None
        },
        progress: if progress.is_some() {
            Some(&mut progress_callback)
        } else {
            None
        },
        measure: if measure.is_some() {
            Some(&measure_callback)
        } else {
            None
        },
        sampler: sampling.as_mut().map(|value| value as &mut dyn BoxSampler),
        trimmer: trimming.as_mut().map(|value| value as &mut dyn BoxTrimmer),
        growth_adaptation: if growth_adaptation.is_some() {
            Some(&mut growth)
        } else {
            None
        },
        scorers: PerformanceScorers {
            performance_good: performance_good
                .as_mut()
                .map(|value| value as &mut dyn designopt_core::DeficitScore),
            performance_bad: performance_bad
                .as_mut()
                .map(|value| value as &mut dyn designopt_core::DeficitScore),
        },
        ordering: if ordering.is_some() {
            Some(&mut order)
        } else {
            None
        },
        leanness_ordering: if leanness_ordering.is_some() {
            Some(&mut leanness_order)
        } else {
            None
        },
    };
    let result = optimize_box_with(
        &mut evaluator,
        &initial.inner,
        &domain.inner,
        &options,
        &mut rng,
        &mut callbacks,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let mut result = result.map_err(native_error)?;
    result.random_provenance = Some(RandomProvenance {
        algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        seed,
    });
    result_into_python(py, result)
}

/// Greedily trim a candidate box so that it excludes the sample rows in the given orders.
///
/// Full trimming stays greedy and does not certify the unsampled designs. The pass caps and
/// conflicts on the inclusive boundary stay visible in the result. The trimming releases the global
/// interpreter lock (GIL), so other Python threads can run meanwhile.
///
/// Parameters:
/// - `samples` (2D array of float): finite designs, one per row.
/// - `viable` (1D array of bool): one label per row.
/// - `orders` (list of lists of int): each order lists zero-based rows to exclude.
/// - `candidate` (`DesignBox` or None): the start box. None starts from the strict bounding box of
///   all rows.
/// - `options` (dict or None): `slack`, `maximum_passes`, `passes` ("single", "full", or
///   "reduced"), and `workers` (positive). The native `TrimOptions` (designopt-sso) documents their
///   meanings and defaults.
///
/// Returns: `{candidate_box, measure, passes_completed, search_complete, residual_exclusions,
/// residual_exclusion_indices, all_requested_exclusions_removed}`.
#[pyfunction(name = "trim_box", signature = (samples, viable, orders, candidate=None, *, options=None))]
fn py_trim_box<'py>(
    py: Python<'py>,
    samples: RealArray2,
    viable: BooleanArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] orders: Vec<Vec<usize>>,
    candidate: Option<&PyDesignBox>,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = trim_options(options)?;
    let candidate = candidate.map(|bounds| bounds.inner.clone());
    let result = py
        .detach(|| {
            let start = match candidate {
                Some(bounds) => bounds,
                None => designopt_sso::trimming_bounding_box(samples.as_array())?,
            };
            trim_box(
                samples.as_array(),
                viable.0.view(),
                &orders,
                &start,
                &options,
            )
        })
        .map_err(native_error)?;
    trim_to_python(py, &result)
}

/// Register `optimize_box`, `trim_box`, and `box_sso_defaults`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_optimize_box, module)?)?;
    module.add_function(wrap_pyfunction!(py_trim_box, module)?)?;
    module.add_function(wrap_pyfunction!(box_sso_defaults, module)?)?;
    Ok(())
}
