//! Bind `ScheduledSelector`, the regional sampler configuration of scheduled learning requests.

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

/// The selected regional algorithm and its options.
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

/// A regional sampler configuration for the scheduled limit and exploration requests of a learning
/// workflow.
///
/// The workflow runs the selected sampler for each request with the request's model, bounds, and
/// target. A selector stays on its creating thread.
///
/// Parameters:
/// - `method` (str): "random" (see `sample_limit_random`), "line-search" (see
///   `sample_limit_line_search`), or "optimal" (see `sample_limit_optimal_acquisition`). Default
///   "random".
/// - `candidate_count` (int or None): "random" only; None uses the dimension-based default.
/// - `ray_count` (int or None): "line-search" only. None uses the default pool count divided by 85
///   (limit) or 84 (exploration) rows per ray, at least one.
/// - `options` (dict or None): the options of the selected sampler.
/// - `sampler` (callable or None): "random" and "optimal" only.
/// - `start_selector`, `direction_sampler` (callable or None): "line-search" only.
/// - `acquisition`, `optimizer` (callable or None): "optimal" only.
///
/// Raises:
/// - `ValueError`: an unknown method, a control of another method, or an unknown option key.
/// - `TypeError`: a callback that is not callable.
#[pyclass(name = "ScheduledSelector", unsendable, module = "designoptrs")]
pub(super) struct PyScheduledSelector {
    settings: SelectorSettings,
    sampler: Option<Py<PyAny>>,
    start_selector: Option<Py<PyAny>>,
    direction_sampler: Option<Py<PyAny>>,
    acquisition: Option<Py<PyAny>>,
    optimizer: Option<Py<PyAny>>,
}

/// Read the options of the "optimal" method; `sample_limit_optimal_acquisition` documents the keys.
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
    /// Check the method, its controls, and the callables.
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

    /// The sampler method: "random", "line-search", or "optimal".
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
    /// Return the adapter of one workflow call; all callbacks share its first Python error slot.
    pub(super) fn adapter(&self, errors: Rc<RefCell<Option<PyErr>>>) -> SelectorAdapter<'_> {
        SelectorAdapter {
            configuration: self,
            errors,
        }
    }
}

/// A selector borrowed for one workflow call; the request predictor never reaches Python.
pub(super) struct SelectorAdapter<'a> {
    configuration: &'a PyScheduledSelector,
    errors: Rc<RefCell<Option<PyErr>>>,
}

impl ScheduledRegionalSelector for SelectorAdapter<'_> {
    /// Run the configured sampler for one scheduled request and keep its complete record.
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

/// Register `ScheduledSelector`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScheduledSelector>()?;
    Ok(())
}
