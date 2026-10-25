//! Bind sampled box optimization with explicit candidate and termination evidence.

use super::model_work::{PyNativeEvaluator, PythonScore, partial_to_python, work_policy};
use super::regions::to_python;
use super::{
    BooleanArray1, PyDesignBox, PyDesignEvaluation, RealArray2, RealArrayDyn, callback_failure,
    native_error, scalar_or_vector,
};
use designopt_core::{
    BadScorePolicy, DeficitScoringPolicy, DesignEvaluation, DesignEvaluator, GoodScorePolicy,
    Result,
};
use designopt_sso::model_work::{LeafEvaluator, ModelWorkContext};
use designopt_sso::{
    BoxIterationRecord, BoxOptimizationResult, BoxSampler, BoxSsoCallbacks, BoxSsoOptions,
    BoxTrimmer, GrowthAdaptation, LabelScorers, LeannessPolicy, OptimizationPhase,
    RandomProvenance, RequirementSpace, TrimOptions, TrimResult, TrimmingOrderMode, TrimmingPasses,
    optimize_box_with, optimize_box_with_work, trim_box,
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

/// Parse a documented enumeration name, rejecting unsupported names.
fn invalid_choice(name: &str, value: &str) -> PyErr {
    PyValueError::new_err(format!("invalid {name}: {value}"))
}

/// Read independent feasible-margin and violation-ranking policies for one group.
pub(super) fn scoring_from_python(
    dictionary: &Bound<'_, PyDict>,
) -> PyResult<DeficitScoringPolicy> {
    let mut policy = DeficitScoringPolicy::default();
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let choice: String = super::scalars::checked_extract(&value)?;
        match name.as_str() {
            "good" => {
                policy.good = match choice.as_str() {
                    "geometric_mean" => GoodScorePolicy::GeometricMean,
                    "worst_case" => GoodScorePolicy::WorstCase,
                    other => return Err(invalid_choice("good score policy", other)),
                }
            }
            "bad" => {
                policy.bad = match choice.as_str() {
                    "euclidean_norm" => BadScorePolicy::EuclideanNorm,
                    "worst_case" => BadScorePolicy::WorstCase,
                    other => return Err(invalid_choice("bad score policy", other)),
                }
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

/// Return stable names for both independently selected native ranking policies.
fn scoring_to_python<'py>(
    py: Python<'py>,
    policy: &DeficitScoringPolicy,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "good",
        match policy.good {
            GoodScorePolicy::GeometricMean => "geometric_mean",
            GoodScorePolicy::WorstCase => "worst_case",
        },
    )?;
    item.set_item(
        "bad",
        match policy.bad {
            BadScorePolicy::EuclideanNorm => "euclidean_norm",
            BadScorePolicy::WorstCase => "worst_case",
        },
    )?;
    Ok(item)
}

/// Read greedy-trimming controls while retaining omitted native defaults.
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
                    options.passes = match value.extract::<String>()?.as_str() {
                        "full" => TrimmingPasses::Full,
                        "single" => TrimmingPasses::Single,
                        "reduced" => TrimmingPasses::Reduced,
                        other => return Err(invalid_choice("passes", other)),
                    }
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

/// Read box controls and nested trimming controls, retaining omitted native defaults.
pub(super) fn sso_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<BoxSsoOptions> {
    let mut options = BoxSsoOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "requirement_space" => {
                    options.requirement_space = match value.extract::<String>()?.as_str() {
                        "omega0" => RequirementSpace::Omega0,
                        "omega1" => RequirementSpace::Omega1,
                        "omega2" => RequirementSpace::Omega2,
                        "omega3" => RequirementSpace::Omega3,
                        other => return Err(invalid_choice("requirement_space", other)),
                    }
                }
                "number_samples" => {
                    options.number_samples = super::scalars::checked_extract(&value)?
                }
                "performance_scoring" => {
                    options.performance_scoring = scoring_from_python(value.cast::<PyDict>()?)?
                }
                "physical_scoring" => {
                    options.physical_scoring = scoring_from_python(value.cast::<PyDict>()?)?
                }
                "performance_weights" => {
                    options.performance_weights = if value.is_none() {
                        None
                    } else {
                        scalar_or_vector(Some(value.extract::<RealArrayDyn>()?), &name)?
                    }
                }
                "physical_weights" => {
                    options.physical_weights = if value.is_none() {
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
                    options.growth_adaptation = match value.extract::<String>()?.as_str() {
                        "linear" => GrowthAdaptation::Linear,
                        "volume" => GrowthAdaptation::Volume,
                        "volume_conservative" => GrowthAdaptation::VolumeConservative,
                        other => return Err(invalid_choice("growth_adaptation", other)),
                    }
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
                    options.trimming_order = match value.extract::<String>()?.as_str() {
                        "both" => TrimmingOrderMode::Both,
                        "low_to_high" => TrimmingOrderMode::LowToHigh,
                        "high_to_low" => TrimmingOrderMode::HighToLow,
                        "random" => TrimmingOrderMode::Random,
                        other => return Err(invalid_choice("trimming_order", other)),
                    }
                }
                "trimming" => options.trimming = trim_options(Some(value.cast::<PyDict>()?))?,
                "apply_leanness" => {
                    options.apply_leanness = match value.extract::<String>()?.as_str() {
                        "always" => LeannessPolicy::Always,
                        "end_only" => LeannessPolicy::EndOnly,
                        "never" => LeannessPolicy::Never,
                        other => return Err(invalid_choice("apply_leanness", other)),
                    }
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

/// Copy effective box options into a dictionary with stable lowercase enumeration names.
pub(super) fn options_to_python<'py>(
    py: Python<'py>,
    options: &BoxSsoOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "requirement_space",
        match options.requirement_space {
            RequirementSpace::Omega0 => "omega0",
            RequirementSpace::Omega1 => "omega1",
            RequirementSpace::Omega2 => "omega2",
            RequirementSpace::Omega3 => "omega3",
        },
    )?;
    item.set_item("number_samples", options.number_samples)?;
    item.set_item(
        "performance_scoring",
        scoring_to_python(py, &options.performance_scoring)?,
    )?;
    item.set_item(
        "physical_scoring",
        scoring_to_python(py, &options.physical_scoring)?,
    )?;
    item.set_item(
        "performance_weights",
        options
            .performance_weights
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "physical_weights",
        options
            .physical_weights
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
    item.set_item(
        "growth_adaptation",
        match options.growth_adaptation {
            GrowthAdaptation::Linear => "linear",
            GrowthAdaptation::Volume => "volume",
            GrowthAdaptation::VolumeConservative => "volume_conservative",
        },
    )?;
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
    item.set_item(
        "trimming_order",
        match options.trimming_order {
            TrimmingOrderMode::Both => "both",
            TrimmingOrderMode::LowToHigh => "low_to_high",
            TrimmingOrderMode::HighToLow => "high_to_low",
            TrimmingOrderMode::Random => "random",
        },
    )?;
    let trimming = PyDict::new(py);
    trimming.set_item("slack", options.trimming.slack)?;
    trimming.set_item("maximum_passes", options.trimming.maximum_passes)?;
    trimming.set_item(
        "passes",
        match options.trimming.passes {
            TrimmingPasses::Full => "full",
            TrimmingPasses::Single => "single",
            TrimmingPasses::Reduced => "reduced",
        },
    )?;
    item.set_item("trimming", trimming)?;
    item.set_item(
        "apply_leanness",
        match options.apply_leanness {
            LeannessPolicy::Always => "always",
            LeannessPolicy::EndOnly => "end_only",
            LeannessPolicy::Never => "never",
        },
    )?;
    item.set_item("retain_history", options.retain_history)?;
    item.set_item("save_evaluated_samples", options.save_evaluated_samples)?;
    item.set_item("save_evaluation", options.save_evaluation)?;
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

/// Return a new dictionary of native box defaults, including full greedy trimming.
#[pyfunction]
fn box_sso_defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    options_to_python(py, &BoxSsoOptions::default())
}

/// Copy selected trimming geometry and its search-completeness evidence.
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
    Ok(item)
}

/// Copy one iteration, preserving None for diagnostics that were not requested.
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
    let timings = PyDict::new(py);
    timings.set_item("generate", record.timings.generate)?;
    timings.set_item("adapt_growth", record.timings.adapt_growth)?;
    timings.set_item("evaluate", record.timings.evaluate)?;
    timings.set_item("label", record.timings.label)?;
    timings.set_item("trimming_order", record.timings.trimming_order)?;
    timings.set_item("trim", record.timings.trim)?;
    timings.set_item("leanness", record.timings.leanness)?;
    timings.set_item("measure", record.timings.measure)?;
    timings.set_item("total", record.timings.total)?;
    item.set_item("timings", timings)?;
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
    let labels = record
        .labels
        .as_ref()
        .map(|labels| -> PyResult<_> {
            let dictionary = PyDict::new(py);
            dictionary.set_item("score", labels.score.to_owned().into_pyarray(py))?;
            dictionary.set_item(
                "is_good_performance",
                labels.is_good_performance.to_owned().into_pyarray(py),
            )?;
            dictionary.set_item(
                "is_physically_feasible",
                labels.is_physically_feasible.to_owned().into_pyarray(py),
            )?;
            dictionary.set_item(
                "is_acceptable",
                labels.is_acceptable.to_owned().into_pyarray(py),
            )?;
            dictionary.set_item("is_useful", labels.is_useful.to_owned().into_pyarray(py))?;
            Ok(dictionary)
        })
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

/// Copy a candidate result and its measured evidence without inventing a success flag.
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
        "has_useful_retained_evidence",
        result.has_useful_retained_evidence,
    )?;
    item.set_item(
        "model_work",
        result
            .model_work
            .as_ref()
            .map(|value| to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "partial_evaluation",
        partial_to_python(py, &result.partial_evaluation)?,
    )?;
    item.set_item("final_measure", result.final_measure)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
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
    Ok(item)
}

/// Evaluate owned sample batches with a Python callable and retain its original exception.
struct PythonEvaluator<'a, 'py> {
    py: Python<'py>,
    callback: Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}

impl DesignEvaluator for PythonEvaluator<'_, '_> {
    /// Call Python with a copied sample matrix and copy the checked deficit record.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        let result = self
            .callback
            .call1((samples.to_owned().into_pyarray(self.py),))
            .and_then(|value| {
                let record = value.extract::<PyRef<'_, PyDesignEvaluation>>()?;
                Ok(record.inner.clone())
            });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Supply custom samples with an independent per-request seed drawn from the optimizer's explicit generator.
struct PythonSampler<'a, 'py> {
    callback: Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}
impl BoxSampler for PythonSampler<'_, '_> {
    /// Pass immutable copied bounds, requested count, and a u64 seed; copy returned real sample-major rows.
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

/// Adapt a custom geometric trimmer while native code checks containment and truthful trimming evidence.
struct PythonTrimmer<'a, 'py> {
    py: Python<'py>,
    callback: Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}
impl BoxTrimmer for PythonTrimmer<'_, '_> {
    /// Pass owned samples/labels/orders, immutable geometry, and native options; require every TrimResult field.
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
            for (key, _) in dictionary {
                if !matches!(
                    key.extract::<String>()?.as_str(),
                    "candidate_box"
                        | "measure"
                        | "passes_completed"
                        | "search_complete"
                        | "residual_exclusions"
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
            })
        })();
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Approximate an acceptable box from copied, sample-major evaluator batches.
///
/// The evaluator receives a float64 sample matrix and returns DesignEvaluation.
/// Options override box_sso_defaults(). The optional progress callback observes
/// copied iteration dictionaries; True requests a stop. A custom measure receives
/// (DesignBox, useful_fraction) and returns a finite nonnegative scalar.
/// Python exceptions propagate unchanged. Callbacks run attached to Python.
///
/// Return candidate geometry, logical termination, counts, elapsed seconds,
/// random provenance, and optional sampled diagnostics. Finite samples do not
/// certify feasibility between samples. A stop reason is not a global optimum.
/// The geometry_change callback receives copied prior/current boxes and returns finite nonnegative change.
/// Retain that optional exploration observation with save_geometry_change; no disabled diagnostic is fabricated.
#[pyfunction(name = "optimize_box", signature = (evaluator, initial, domain, *, options=None, seed=0, progress=None, measure=None, sampler=None, trimmer=None, growth_adaptation=None, geometry_change=None, scorers=None, ordering=None, model_work=None))]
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
    model_work: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = sso_options(options)?;
    let errors = Rc::new(RefCell::new(None));
    let mut contextual = if evaluator.is_instance_of::<PyNativeEvaluator>() {
        Some(
            evaluator
                .extract::<PyRef<'_, PyNativeEvaluator>>()?
                .shared(),
        )
    } else {
        None
    };
    let mut evaluator = PythonEvaluator {
        py,
        callback: evaluator,
        errors: &errors,
    };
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
    let measure_callback = |bounds: &designopt_core::DesignBox, fraction: f64| {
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
    let (mut performance_good, mut performance_bad, mut physical_good, mut physical_bad) =
        (None, None, None, None);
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
                "physical_good" => physical_good = callback,
                "physical_bad" => physical_bad = callback,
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
        scorers: LabelScorers {
            performance_good: performance_good
                .as_mut()
                .map(|value| value as &mut dyn designopt_core::DeficitScore),
            performance_bad: performance_bad
                .as_mut()
                .map(|value| value as &mut dyn designopt_core::DeficitScore),
            physical_good: physical_good
                .as_mut()
                .map(|value| value as &mut dyn designopt_core::DeficitScore),
            physical_bad: physical_bad
                .as_mut()
                .map(|value| value as &mut dyn designopt_core::DeficitScore),
        },
        ordering: if ordering.is_some() {
            Some(&mut order)
        } else {
            None
        },
    };
    let mut context = ModelWorkContext::new(work_policy(model_work)?);
    let result = if let Some(evaluator) = contextual.as_mut() {
        optimize_box_with_work(
            evaluator,
            &initial.inner,
            &domain.inner,
            &options,
            &mut rng,
            &mut context,
            &mut callbacks,
        )
    } else if model_work.is_some() {
        optimize_box_with_work(
            &mut LeafEvaluator::new(evaluator),
            &initial.inner,
            &domain.inner,
            &options,
            &mut rng,
            &mut context,
            &mut callbacks,
        )
    } else {
        optimize_box_with(
            &mut evaluator,
            &initial.inner,
            &domain.inner,
            &options,
            &mut rng,
            &mut callbacks,
        )
    };
    if let Some(error) = contextual.as_ref().and_then(|value| value.take_error()) {
        return Err(error);
    }
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let mut result = result.map_err(native_error)?;
    result.random_provenance = Some(RandomProvenance {
        algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        seed,
    });
    result_to_python(py, &result)
}

/// Greedily trim a finite sample matrix with explicit zero-based exclusion orders.
///
/// Viable is a row-aligned Boolean vector. Each order lists sample rows to exclude.
/// Return candidate_box, measure, passes_completed, search_complete, and
/// residual_exclusions. Full trimming remains greedy and does not certify
/// unsampled feasibility. Pass caps and inclusive-boundary conflicts remain visible.
#[pyfunction(name = "trim_box", signature = (samples, viable, orders, candidate, *, options=None))]
fn py_trim_box<'py>(
    py: Python<'py>,
    samples: RealArray2,
    viable: BooleanArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] orders: Vec<Vec<usize>>,
    candidate: &PyDesignBox,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = trim_box(
        samples.as_array(),
        viable.0.view(),
        &orders,
        &candidate.inner,
        &trim_options(options)?,
    )
    .map_err(native_error)?;
    trim_to_python(py, &result)
}

/// Register box optimization, trimming, and native default controls in the extension.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_optimize_box, module)?)?;
    module.add_function(wrap_pyfunction!(py_trim_box, module)?)?;
    module.add_function(wrap_pyfunction!(box_sso_defaults, module)?)?;
    Ok(())
}
