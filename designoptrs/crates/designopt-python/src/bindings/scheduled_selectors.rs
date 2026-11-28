//! Configure complete native regional selectors for scheduled requests without exporting borrowed predictors into Python.

use super::acquisition::{PyResponseLimits, optimizer_options};
use super::bayesian_learning::{require_callable, sample_box};
use super::learning_workflow::callback_result;
use super::scalars::checked_extract;
use super::surrogate::PyPrediction;
use super::surrogate_optimal_sampling::python_optimizer;
use super::surrogate_sampling::{line_options, pool_options};
use super::{RealArray1, RealArray2};
use designopt_core::{DesignBox, Result};
use designopt_surrogate::{
    LearningWorkflowSelection, LineSearchSamplingOptions, OptimalSamplingCallbacks,
    OptimalSamplingOptions, Prediction, RaySamplingCallbacks, RegionalPoolOptions,
    RegionalSamplingMode, ResponseLimits, SamplingAcquisitionProblem, SamplingNonconvergence,
    ScheduledRegionalRequest, ScheduledRegionalSelector,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::RngCore;
use std::{cell::RefCell, rc::Rc};

/// Keep distinct native algorithms and their own options visible; optimal sampling retains its native trial-count setting.
enum SelectorSettings {
    Random {
        candidate_count: Option<usize>,
        options: RegionalPoolOptions,
    },
    LineSearch {
        ray_count: Option<usize>,
        options: LineSearchSamplingOptions,
    },
    Optimal {
        options: OptimalSamplingOptions,
    },
}

/// Own a native selector configuration and optional Python collaborators without thread-transfer requirements.
#[pyclass(name = "ScheduledSelector", unsendable, module = "designoptrs")]
pub(super) struct PyScheduledSelector {
    settings: SelectorSettings,
    sampler: Option<Py<PyAny>>,
    start_selector: Option<Py<PyAny>>,
    direction_sampler: Option<Py<PyAny>>,
    acquisition: Option<Py<PyAny>>,
    optimizer: Option<Py<PyAny>>,
}

/// Parse optimal controls through the existing strict scalar boundary while preserving native defaults and explicit nonconvergence policy.
fn optimal_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<OptimalSamplingOptions> {
    let mut options = OptimalSamplingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "trial_count" => options.trial_count = checked_extract(&value)?,
                "exploration_factor" => options.exploration_factor = checked_extract(&value)?,
                "optimizer" => {
                    options.optimizer = optimizer_options(Some(value.cast::<PyDict>()?))?
                }
                "retain_candidates" => options.retain_candidates = checked_extract(&value)?,
                "nonconvergence" => {
                    options.nonconvergence = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["use-candidate", "error"]
                    ) {
                        Some("use-candidate") => SamplingNonconvergence::UseCandidate,
                        Some("error") => SamplingNonconvergence::Error,
                        _ => {
                            return Err(PyValueError::new_err(
                                "nonconvergence must be use_candidate or error",
                            ));
                        }
                    }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown optimal-sampling option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

#[pymethods]
impl PyScheduledSelector {
    /// Configure native random, two-ray line-search, or optimal acquisition sampling for future scheduled limit/exploration requests.
    /// Random and line search use dimension-based counts when omitted. Optimal keeps its separate trial-count default ten.
    /// An omitted ray count is the default pool count divided by 85 (limit) or 84 (exploration) rows per ray, at least one.
    /// Inputs use owned-copy callback protocols. Native numerical validation and actual work evidence remain with each selected algorithm.
    #[new]
    #[pyo3(signature=(method="random", *, candidate_count=None, ray_count=None, options=None, sampler=None, start_selector=None, direction_sampler=None, acquisition=None, optimizer=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Keep each native algorithm's distinct controls and optional collaborators visible."
    )]
    fn new(
        py: Python<'_>,
        method: &str,
        #[pyo3(from_py_with=checked_extract)] candidate_count: Option<usize>,
        #[pyo3(from_py_with=checked_extract)] ray_count: Option<usize>,
        options: Option<&Bound<'_, PyDict>>,
        sampler: Option<Py<PyAny>>,
        start_selector: Option<Py<PyAny>>,
        direction_sampler: Option<Py<PyAny>>,
        acquisition: Option<Py<PyAny>>,
        optimizer: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        for (name, callback) in [
            ("sampler", &sampler),
            ("start_selector", &start_selector),
            ("direction_sampler", &direction_sampler),
            ("acquisition", &acquisition),
            ("optimizer", &optimizer),
        ] {
            if let Some(callback) = callback {
                require_callable(callback.bind(py), name)?;
            }
        }
        let settings = match designopt_core::choice!(method, ["random", "line-search", "optimal"]) {
            Some("random") => {
                if ray_count.is_some()
                    || start_selector.is_some()
                    || direction_sampler.is_some()
                    || acquisition.is_some()
                    || optimizer.is_some()
                {
                    return Err(PyValueError::new_err(
                        "random selectors accept candidate_count, regional pool options, and sampler",
                    ));
                }
                SelectorSettings::Random {
                    candidate_count,
                    options: pool_options(options)?,
                }
            }
            Some("line-search") => {
                if candidate_count.is_some()
                    || sampler.is_some()
                    || acquisition.is_some()
                    || optimizer.is_some()
                {
                    return Err(PyValueError::new_err(
                        "line_search selectors accept ray_count, line-search options, start_selector, and direction_sampler",
                    ));
                }
                SelectorSettings::LineSearch {
                    ray_count,
                    options: line_options(options)?,
                }
            }
            Some("optimal") => {
                if candidate_count.is_some()
                    || ray_count.is_some()
                    || start_selector.is_some()
                    || direction_sampler.is_some()
                {
                    return Err(PyValueError::new_err(
                        "optimal selectors accept optimal options, sampler, acquisition, and optimizer",
                    ));
                }
                SelectorSettings::Optimal {
                    options: optimal_options(options)?,
                }
            }
            _ => {
                return Err(PyValueError::new_err(
                    "method must be random, line_search, or optimal",
                ));
            }
        };
        Ok(Self {
            settings,
            sampler,
            start_selector,
            direction_sampler,
            acquisition,
            optimizer,
        })
    }

    /// Return the configured native algorithm name without running prediction or sampling work.
    #[getter]
    fn method(&self) -> &'static str {
        match self.settings {
            SelectorSettings::Random { .. } => "random",
            SelectorSettings::LineSearch { .. } => "line-search",
            SelectorSettings::Optimal { .. } => "optimal",
        }
    }
}

impl PyScheduledSelector {
    /// Borrow a complete selector during one synchronous native workflow; callback failures share its first original Python error slot.
    pub(super) fn adapter(&self, errors: Rc<RefCell<Option<PyErr>>>) -> SelectorAdapter<'_> {
        SelectorAdapter {
            configuration: self,
            errors,
        }
    }
}

/// Borrow only owned configuration and Python handles; the native request predictor never escapes this adapter call.
pub(super) struct SelectorAdapter<'a> {
    configuration: &'a PyScheduledSelector,
    errors: Rc<RefCell<Option<PyErr>>>,
}

impl ScheduledRegionalSelector for SelectorAdapter<'_> {
    /// Run the configured native regional algorithm against the original counted CandidateRequest and retain its complete evidence.
    fn select(
        &mut self,
        request: &ScheduledRegionalRequest<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<LearningWorkflowSelection> {
        let configuration = self.configuration;
        let exploration = request.mode == RegionalSamplingMode::Exploration;
        match &configuration.settings {
            SelectorSettings::Random {
                candidate_count,
                options,
            } => {
                let mut sampler = |region: &DesignBox, count: usize, _rng: &mut dyn RngCore| {
                    callback_result(
                        &self.errors,
                        sample_box(
                            configuration.sampler.as_ref().expect("installed sampler"),
                            region,
                            count,
                        ),
                    )
                };
                let sampler = if configuration.sampler.is_some() {
                    Some(&mut sampler as &mut dyn designopt_surrogate::BoxSamplingFunction)
                } else {
                    None
                };
                let result = if exploration {
                    designopt_surrogate::sample_exploration_random(
                        request.base,
                        request.target,
                        *candidate_count,
                        options,
                        sampler,
                        rng,
                    )?
                } else {
                    designopt_surrogate::sample_limit_random(
                        request.base,
                        request.target,
                        *candidate_count,
                        options,
                        sampler,
                        rng,
                    )?
                };
                Ok(result.into())
            }
            SelectorSettings::LineSearch { ray_count, options } => {
                let mut starts = |available: usize, count: usize, _rng: &mut dyn RngCore| {
                    callback_result(
                        &self.errors,
                        Python::attach(|py| {
                            let value = configuration
                                .start_selector
                                .as_ref()
                                .expect("installed start selector")
                                .call1(py, (available, count))?;
                            checked_extract::<Vec<usize>>(value.bind(py))
                        }),
                    )
                };
                let mut directions = |count: usize, dimension: usize, _rng: &mut dyn RngCore| {
                    callback_result(
                        &self.errors,
                        Python::attach(|py| {
                            Ok(configuration
                                .direction_sampler
                                .as_ref()
                                .expect("installed direction sampler")
                                .call1(py, (count, dimension))?
                                .extract::<RealArray2>(py)?
                                .0)
                        }),
                    )
                };
                let mut callbacks = RaySamplingCallbacks {
                    start_selector: if configuration.start_selector.is_some() {
                        Some(&mut starts)
                    } else {
                        None
                    },
                    direction_sampler: if configuration.direction_sampler.is_some() {
                        Some(&mut directions)
                    } else {
                        None
                    },
                };
                let result = if exploration {
                    designopt_surrogate::sample_exploration_line_search(
                        request.base,
                        request.target,
                        *ray_count,
                        options,
                        Some(&mut callbacks),
                        rng,
                    )?
                } else {
                    designopt_surrogate::sample_limit_line_search(
                        request.base,
                        request.target,
                        *ray_count,
                        options,
                        Some(&mut callbacks),
                        rng,
                    )?
                };
                Ok(result.into())
            }
            SelectorSettings::Optimal { options } => {
                let mut sampler = |region: &DesignBox, count: usize, _rng: &mut dyn RngCore| {
                    callback_result(
                        &self.errors,
                        sample_box(
                            configuration.sampler.as_ref().expect("installed sampler"),
                            region,
                            count,
                        ),
                    )
                };
                let mut acquisition =
                    |prediction: &Prediction, limits: &ResponseLimits, factor: f64| {
                        callback_result(
                            &self.errors,
                            Python::attach(|py| {
                                Ok(configuration
                                    .acquisition
                                    .as_ref()
                                    .expect("installed acquisition")
                                    .call1(
                                        py,
                                        (
                                            PyPrediction {
                                                inner: prediction.clone(),
                                            },
                                            PyResponseLimits {
                                                inner: limits.clone(),
                                            },
                                            factor,
                                        ),
                                    )?
                                    .extract::<RealArray1>(py)?
                                    .0)
                            }),
                        )
                    };
                let mut optimizer = |problem: &mut SamplingAcquisitionProblem<'_>,
                                     _rng: &mut dyn RngCore| {
                    callback_result(
                        &self.errors,
                        Python::attach(|py| {
                            python_optimizer(
                                py,
                                configuration
                                    .optimizer
                                    .as_ref()
                                    .expect("installed optimizer"),
                                problem,
                            )
                        }),
                    )
                };
                let mut callbacks = OptimalSamplingCallbacks {
                    sampler: if configuration.sampler.is_some() {
                        Some(&mut sampler)
                    } else {
                        None
                    },
                    acquisition: if configuration.acquisition.is_some() {
                        Some(&mut acquisition)
                    } else {
                        None
                    },
                    optimizer: if configuration.optimizer.is_some() {
                        Some(&mut optimizer)
                    } else {
                        None
                    },
                };
                let result = if exploration {
                    designopt_surrogate::sample_exploration_optimal_acquisition(
                        request.base,
                        request.target,
                        options,
                        Some(&mut callbacks),
                        rng,
                    )?
                } else {
                    designopt_surrogate::sample_limit_optimal_acquisition(
                        request.base,
                        request.target,
                        options,
                        Some(&mut callbacks),
                        rng,
                    )?
                };
                Ok(result.into())
            }
        }
    }
}

/// Register the complete scheduled native selector configuration; the coordinator wires optional lifecycle keywords at the same boundary.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScheduledSelector>()?;
    Ok(())
}
