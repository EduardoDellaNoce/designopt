//! Owned request/reply adapters for native lazy component rankings and whole trimming strategies.
//!
//! No diagnostic or control handle crosses a callback boundary. A generator requests each lazy
//! observation explicitly. Native code owns geometry, work limits, validation, and selection.

use super::components::{
    PyComponentLayout, region_values, regions_to_python, trim_to_python, trimming_options,
};
use super::dynamic_regions::{finish_native, take_region_error};
use super::regions::to_python;
use super::scalars::checked_extract;
use super::{BooleanArray1, RealArray1, RealArray2, callback_failure};
use designopt_core::Result;
use designopt_regions::{DynamicWorkEvidence, Region, RegionCut};
use designopt_sso::component_strategies::*;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyStopIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::RngCore;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Require one protocol field. Missing evidence never becomes an invented count or completion flag.
fn required<'py>(value: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    value
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("component strategy result requires {name}")))
}

/// Reject unknown dictionary keys before extracting their independent checked values.
fn fields(value: &Bound<'_, PyDict>, names: &[&str]) -> PyResult<()> {
    for (key, _) in value {
        let name: String = key.extract()?;
        if !names.contains(&name.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown component strategy field: {name}"
            )));
        }
    }
    Ok(())
}

/// Preserve the first Python exception and return a native callback failure, never a geometry stop.
fn step<T>(value: PyResult<T>, errors: &RefCell<Option<PyErr>>) -> Result<T> {
    match value {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(errors, error),
    }
}

/// Parse optional observed provider counters. Omitted fields retain their native None values.
fn provider_work(value: &Bound<'_, PyAny>) -> PyResult<Option<DynamicWorkEvidence>> {
    if value.is_none() {
        return Ok(None);
    }
    let mut work = DynamicWorkEvidence::default();
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "geometry_cells" => work.geometry_cells = checked_extract(&value)?,
            "candidates" => work.candidates = checked_extract(&value)?,
            "membership_evaluations" => work.membership_evaluations = checked_extract(&value)?,
            "callback_calls" => work.callback_calls = checked_extract(&value)?,
            "elapsed_seconds" => work.elapsed_seconds = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown component provider work field: {name}"
                )));
            }
        }
    }
    Ok(Some(work))
}

/// Parse separate whole-trimmer work claims. Native code checks applicable caps and completion evidence.
fn external_work(value: &Bound<'_, PyAny>) -> PyResult<ComponentExternalWork> {
    let mut work = ComponentExternalWork::default();
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "passes_completed" => work.passes_completed = checked_extract(&value)?,
            "candidates_evaluated" => work.candidates_evaluated = checked_extract(&value)?,
            "search_complete" => work.search_complete = checked_extract(&value)?,
            "provider_work" => work.provider_work = provider_work(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown component external work field: {name}"
                )));
            }
        }
    }
    Ok(work)
}

/// Parse only proposed immutable geometry and optional external facts; authoritative membership is native.
fn trimmer_output(value: &Bound<'_, PyAny>) -> PyResult<ComponentTrimmerOutput> {
    let value = value.cast::<PyDict>()?;
    fields(value, &["candidate_regions", "work"])?;
    Ok(ComponentTrimmerOutput {
        candidate_regions: region_values(&required(value, "candidate_regions")?)?,
        work: value
            .get_item("work")?
            .map(|value| external_work(&value))
            .transpose()?
            .unwrap_or_default(),
    })
}

/// Copy a built-in delegation result with owning region wrappers and the actual optional external facts.
fn output_to_python<'py>(
    py: Python<'py>,
    value: &ComponentTrimmerOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item(
        "candidate_regions",
        regions_to_python(py, &value.candidate_regions)?,
    )?;
    output.set_item("work", to_python(py, &value.work)?)?;
    Ok(output)
}

/// Copy prepared evidence, frozen source wrappers, layout, and orders. No borrowed evaluator or control is exposed.
fn request_to_python<'py>(
    py: Python<'py>,
    request: &ComponentTrimmerRequest<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let input = request.input;
    let output = PyDict::new(py);
    output.set_item("regions", regions_to_python(py, input.regions)?)?;
    output.set_item(
        "layout",
        PyComponentLayout {
            inner: input.layout.clone(),
        },
    )?;
    output.set_item("samples", input.samples.to_owned().into_pyarray(py))?;
    output.set_item("acceptable", input.acceptable.to_owned().into_pyarray(py))?;
    output.set_item("useful", input.useful.to_owned().into_pyarray(py))?;
    output.set_item("scores", input.scores.to_owned().into_pyarray(py))?;
    output.set_item(
        "protected",
        input
            .protected
            .map(|values| values.to_owned().into_pyarray(py)),
    )?;
    output.set_item("orders", request.orders.to_vec())?;
    Ok(output)
}

/// Own one immutable native cut without retaining its diagnostic, controls, or lazy measurement closure.
#[pyclass(
    name = "ComponentStrategyCut",
    frozen,
    unsendable,
    module = "designopt_rust"
)]
struct PyComponentStrategyCut {
    inner: RegionCut,
}

#[pymethods]
impl PyComponentStrategyCut {
    /// Identify the native cut variant without invoking geometry or provider callbacks.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner {
            RegionCut::Planar(_) => "planar",
            RegionCut::Corner(_) => "corner",
            RegionCut::Dynamic(_) => "dynamic",
        }
    }

    /// Return a copied tagged description with owned arrays and data-only Dynamic metadata.
    /// The description supplies no executable callback, borrowed handle, or portable restoration promise.
    #[getter]
    fn description(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_python(py, &self.inner)
    }
}

/// Copy a cut's count evidence and own its frozen cut without reading any lazy measure.
fn cut_to_python<'py>(
    py: Python<'py>,
    value: &ComponentCutDiagnostic<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("component", value.component)?;
    output.set_item("target", value.target)?;
    output.set_item("anchor", value.anchor)?;
    output.set_item(
        "cut",
        PyComponentStrategyCut {
            inner: value.cut.clone(),
        },
    )?;
    output.set_item("viable_inside", value.viable_inside)?;
    output.set_item("excluded_inside", value.excluded_inside)?;
    output.set_item("excluded_removed", value.excluded_removed)?;
    output.set_item("nonexcluded_inside", value.nonexcluded_inside)?;
    output.set_item("component_viable_inside", value.component_viable_inside)?;
    output.set_item(
        "component_excluded_removed",
        value.component_excluded_removed,
    )?;
    output.set_item(
        "component_nonexcluded_inside",
        value.component_nonexcluded_inside,
    )?;
    Ok(output)
}

/// Own complete-pass geometry, accepted cuts, counts, and Boolean labels without requesting a lazy measure.
fn pass_to_python<'py>(
    py: Python<'py>,
    value: &ComponentPassDiagnostic<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("pass_index", value.pass)?;
    output.set_item("anchor", value.anchor)?;
    output.set_item("viable_inside", value.viable_inside)?;
    output.set_item("excluded_inside", value.excluded_inside)?;
    output.set_item("nonexcluded_inside", value.nonexcluded_inside)?;
    output.set_item("is_inside", value.is_inside.to_owned().into_pyarray(py))?;
    output.set_item("regions", regions_to_python(py, value.regions)?)?;
    let cuts = PyList::empty(py);
    for cut in value.cuts {
        let item = PyDict::new(py);
        item.set_item("component", cut.component)?;
        item.set_item("target", cut.target)?;
        item.set_item("anchor", cut.anchor)?;
        item.set_item(
            "cut",
            PyComponentStrategyCut {
                inner: cut.cut.clone(),
            },
        )?;
        cuts.append(item)?;
    }
    output.set_item("cuts", cuts)?;
    Ok(output)
}

/// Copy a numerical rank vector. Native code checks that it is nonempty and finite before selection.
fn rank_vector(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    Ok(value.extract::<RealArray1>()?.0.to_vec())
}

/// Drive explicit lazy measure requests and copy their replies within the current native diagnostic frame.
/// A missing geometric observation stays distinct from a Python exception or native callback failure.
fn rank(
    callback: &Bound<'_, PyAny>,
    diagnostic: Bound<'_, PyDict>,
    errors: &RefCell<Option<PyErr>>,
    mut measure: impl FnMut(&str) -> ComponentStrategyResult<f64>,
) -> ComponentStrategyResult<Vec<f64>> {
    let py = callback.py();
    let generator = step(callback.call1((diagnostic,)), errors)?;
    if !step(generator.hasattr("__next__"), errors)? {
        return Ok(step(rank_vector(&generator), errors)?);
    }
    let driven = (|| {
        let mut next = generator.call_method0("__next__");
        loop {
            let query = match next {
                Ok(value) => value,
                Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                    let value = step(error.value(py).getattr("value"), errors)?;
                    return Ok(step(rank_vector(&value), errors)?);
                }
                Err(error) => {
                    return step(Err(error), errors).map_err(ComponentStrategyError::Callback);
                }
            };
            let query: String = step(query.extract(), errors)?;
            let (value, status) = match measure(&query) {
                Ok(value) => (Some(value), None),
                Err(ComponentStrategyError::GeometryUnavailable(status)) => (None, Some(status)),
                Err(error) => return Err(error),
            };
            let reply = step(
                (|| -> PyResult<_> {
                    let reply = PyDict::new(py);
                    reply.set_item("value", value)?;
                    reply.set_item("status", to_python(py, &status)?)?;
                    Ok(reply)
                })(),
                errors,
            )?;
            next = generator.call_method1("send", (reply,));
        }
    })();
    if driven.is_err() {
        let _ = generator.call_method0("close");
    }
    driven
}

/// Run a cut or component ranker with only its explicitly requested cached native measures.
pub(super) fn cut_rank(
    callback: &Bound<'_, PyAny>,
    diagnostic: &mut ComponentCutDiagnostic<'_>,
    errors: &RefCell<Option<PyErr>>,
) -> ComponentStrategyResult<Vec<f64>> {
    let owned = step(cut_to_python(callback.py(), diagnostic), errors)?;
    rank(callback, owned, errors, |query| match query {
        "viable_volume" => diagnostic.viable_volume(),
        "component_measure" => diagnostic.component_measure(),
        "total_measure" => diagnostic.total_measure(),
        "weighted_measure" => diagnostic.weighted_measure(),
        _ => step(
            Err(PyValueError::new_err(
                "unknown lazy component measure request",
            )),
            errors,
        )
        .map_err(ComponentStrategyError::Callback),
    })
}

/// Run a pass ranker with cached viable volume or the concrete pass's cached total measure.
pub(super) fn pass_rank(
    callback: &Bound<'_, PyAny>,
    diagnostic: &mut ComponentPassDiagnostic<'_>,
    errors: &RefCell<Option<PyErr>>,
) -> ComponentStrategyResult<Vec<f64>> {
    let owned = step(pass_to_python(callback.py(), diagnostic), errors)?;
    rank(callback, owned, errors, |query| match query {
        "viable_volume" => diagnostic.viable_volume(),
        "total_measure" => diagnostic.total_measure(),
        _ => step(
            Err(PyValueError::new_err(
                "a pass supports only viable_volume or total_measure",
            )),
            errors,
        )
        .map_err(ComponentStrategyError::Callback),
    })
}

/// Whole-trimmer callbacks receive owned data and can request built-in execution without retaining controls.
pub(super) struct PythonWholeTrimmer<'py, 'errors> {
    pub(super) callback: Bound<'py, PyAny>,
    pub(super) errors: &'errors RefCell<Option<PyErr>>,
    /// Retain only frozen output holders for observational error recovery during mandatory native validation.
    pub(super) returned_regions: &'errors RefCell<Vec<Region>>,
}

impl ComponentWholeTrimmer for PythonWholeTrimmer<'_, '_> {
    /// Qualify proposals through native code after optional synchronous built-in delegation under the same ledger.
    fn trim(
        &mut self,
        request: &ComponentTrimmerRequest<'_>,
        controls: &mut ComponentTrimmingControls<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<ComponentTrimmerOutput> {
        let py = self.callback.py();
        let setup = (|| -> PyResult<_> {
            let owned_controls = PyDict::new(py);
            owned_controls.set_item("options", to_python(py, controls.options())?)?;
            owned_controls.set_item("limits", to_python(py, controls.limits())?)?;
            self.callback.call1((
                request_to_python(py, request)?,
                owned_controls,
                rng.next_u64(),
            ))
        })();
        let generator = step(setup, self.errors)?;
        if !step(generator.hasattr("__next__"), self.errors)? {
            let output = step(trimmer_output(&generator), self.errors)?;
            self.returned_regions
                .borrow_mut()
                .extend(output.candidate_regions.iter().cloned());
            return Ok(output);
        }
        let driven = (|| {
            let mut next = generator.call_method0("__next__");
            loop {
                let query = match next {
                    Ok(value) => value,
                    Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                        let value = step(error.value(py).getattr("value"), self.errors)?;
                        return step(trimmer_output(&value), self.errors);
                    }
                    Err(error) => return step(Err(error), self.errors),
                };
                if step(query.extract::<String>(), self.errors)? != "run_builtin" {
                    return step(
                        Err(PyValueError::new_err(
                            "whole trimmer supports only run_builtin requests",
                        )),
                        self.errors,
                    );
                }
                let output = controls.run_builtin(request, rng)?;
                let reply = step(output_to_python(py, &output), self.errors)?;
                next = generator.call_method1("send", (reply,));
            }
        })();
        if driven.is_err() {
            let _ = generator.call_method0("close");
        }
        if let Ok(output) = &driven {
            self.returned_regions
                .borrow_mut()
                .extend(output.candidate_regions.iter().cloned());
        }
        driven
    }
}

/// Parse additional operation-wide caps with strict integer controls and native None defaults.
pub(super) fn strategy_limits(
    value: Option<&Bound<'_, PyDict>>,
) -> PyResult<ComponentStrategyLimits> {
    let mut limits = ComponentStrategyLimits::default();
    if let Some(value) = value {
        for (key, value) in value {
            match key.extract::<String>()?.as_str() {
                "maximum_geometry_queries" => {
                    limits.maximum_geometry_queries = checked_extract(&value)?
                }
                "maximum_membership_evaluations" => {
                    limits.maximum_membership_evaluations = checked_extract(&value)?
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown component strategy limit: {name}"
                    )));
                }
            }
        }
    }
    Ok(limits)
}

/// Trim finite prepared full-design evidence using independent lazy rankers or a whole algorithm.
/// Original Boolean labels stay authoritative. Native validation retains protected rows and proves whole-set containment.
/// Return optional qualified trimming/current measures and separate actual native versus optional external work.
#[pyfunction(name = "trim_components_with_strategies", signature = (regions, layout, samples, acceptable, useful, scores, *, protected=None, options=None, seed=0, ordering=None, trimmer=None, cut_ranker=None, component_ranker=None, pass_ranker=None, limits=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Prepared evidence and distinct strategy choices have separate documented roles."
)]
fn py_trim_components_with_strategies<'py>(
    py: Python<'py>,
    regions: &Bound<'py, PyAny>,
    layout: &PyComponentLayout,
    samples: RealArray2,
    acceptable: BooleanArray1,
    useful: BooleanArray1,
    scores: RealArray1,
    protected: Option<BooleanArray1>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    ordering: Option<Bound<'py, PyAny>>,
    trimmer: Option<Bound<'py, PyAny>>,
    cut_ranker: Option<Bound<'py, PyAny>>,
    component_ranker: Option<Bound<'py, PyAny>>,
    pass_ranker: Option<Bound<'py, PyAny>>,
    limits: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let regions = region_values(regions)?;
    let options = trimming_options(options)?;
    let errors = RefCell::new(None);
    let returned_regions = RefCell::new(Vec::new());
    let mut whole = trimmer.map(|callback| PythonWholeTrimmer {
        callback,
        errors: &errors,
        returned_regions: &returned_regions,
    });
    let mut cut = |value: &mut ComponentCutDiagnostic<'_>| {
        cut_rank(
            cut_ranker.as_ref().expect("supplied cut ranker"),
            value,
            &errors,
        )
    };
    let mut component = |value: &mut ComponentCutDiagnostic<'_>| {
        cut_rank(
            component_ranker
                .as_ref()
                .expect("supplied component ranker"),
            value,
            &errors,
        )
    };
    let mut pass = |value: &mut ComponentPassDiagnostic<'_>| {
        pass_rank(
            pass_ranker.as_ref().expect("supplied pass ranker"),
            value,
            &errors,
        )
    };
    let mut order = |values: ndarray::ArrayView1<'_, f64>| {
        step(
            ordering
                .as_ref()
                .expect("supplied ordering callback")
                .call1((values.to_owned().into_pyarray(py),))
                .and_then(|value| checked_extract::<Vec<Vec<usize>>>(&value)),
            &errors,
        )
    };
    let mut strategies = ComponentTrimmingStrategies {
        trimmer: whole
            .as_mut()
            .map(|value| value as &mut dyn ComponentWholeTrimmer),
        rankings: ComponentRankingStrategies {
            cut: cut_ranker
                .as_ref()
                .map(|_| &mut cut as &mut ComponentCutRanker<'_>),
            component: component_ranker
                .as_ref()
                .map(|_| &mut component as &mut ComponentCutRanker<'_>),
            pass: pass_ranker
                .as_ref()
                .map(|_| &mut pass as &mut ComponentPassRanker<'_>),
        },
        limits: strategy_limits(limits)?,
    };
    let result = trim_components_with_strategies(
        ComponentTrimmingInput {
            regions: &regions,
            layout: &layout.inner,
            samples: samples.as_array(),
            acceptable: acceptable.0.view(),
            useful: useful.0.view(),
            scores: scores.as_array(),
            protected: protected.as_ref().map(|value| value.0.view()),
        },
        &options,
        &mut ChaCha8Rng::seed_from_u64(seed),
        ordering
            .as_ref()
            .map(|_| &mut order as &mut dyn designopt_sso::BoxOrdering),
        &mut strategies,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    if let Some(error) = take_region_error(returned_regions.borrow().iter()) {
        return Err(error);
    }
    let result = finish_native(result, &regions)?;
    // Keep native admissions, reservations, optional completion, and opaque provider work separate and unchanged.
    let output = to_python(py, &result)?
        .into_bound(py)
        .cast_into::<PyDict>()?;
    output.set_item(
        "trimming",
        result
            .trimming
            .as_ref()
            .map(|value| trim_to_python(py, value))
            .transpose()?,
    )?;
    Ok(output)
}

/// Register the complete standalone strategy workflow. Native promotion and central registration remain coordinated.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyComponentStrategyCut>()?;
    module.add_function(wrap_pyfunction!(
        py_trim_components_with_strategies,
        module
    )?)?;
    Ok(())
}
