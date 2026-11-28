//! Native surrogate models, acquisition, validation, and sequential learning.
//!
//! Matrices contain samples in rows. Missing uncertainty stays None.
//! Host callback failures use one latch per outer bridge call.

use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallScope, CallbackRef, Class, FailureLatch,
    Getter, HostFailure, Method, ObjectCell, ObjectRef, Operation, Param, ParamKind, Registry,
    ScopeServices, Value,
};
use construct::NativeFamily;
use designopt_core::{DistanceMetric, RaySearchStrategy};
use designopt_surrogate::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::{cell::RefCell, rc::Rc};
use value_conversion::*;

mod acquisition;
mod bayesian_learning;
// Boundary-band selection of the training designs near a requirement limit.
mod boundary_band;
mod callback_surrogate;
mod classifier;
mod classifier_learning;
mod construct;
mod gaussian_optimizer;
mod gaussian_options;
mod learning;
mod learning_options;
mod learning_results;
mod learning_workflow;
mod mapping_learning;
#[path = "surrogate.rs"]
mod model;
mod model_selection;
mod sampling_options;
mod scheduled_selectors;
mod surrogate_optimal_sampling;
mod surrogate_sampling;
mod surrogate_validation;
mod value_conversion;
mod workflow_options;
mod workflow_results;
use learning_workflow::{WorkflowModel, model_to_value};

pub(crate) use callback_surrogate::{
    ModelCallGuard, NativeModelState, model_template, with_prediction_model,
};

/// Register implemented surrogate operations. Static duplicates are programming errors.
pub(crate) fn register(registry: &mut Registry) {
    model::register(registry);
    callback_surrogate::register(registry);
    acquisition::register(registry);
    model_selection::register(registry);
    gaussian_optimizer::register(registry);
    surrogate_sampling::register(registry);
    surrogate_optimal_sampling::register(registry);
    classifier::register(registry);
    learning::register(registry);
    learning_workflow::register(registry);
    scheduled_selectors::register(registry);
    mapping_learning::register(registry);
    classifier_learning::register(registry);
    bayesian_learning::register(registry);
    surrogate_validation::register(registry);
    boundary_band::register(registry);
}

/// Describe one required positional argument in the typed public signature.
const fn required(name: &'static str, kind: ParamKind) -> Param {
    Param {
        name,
        kind,
        required: true,
        keyword_only: false,
        default_doc: None,
    }
}

/// Describe one optional positional argument. The handler owns the actual default.
const fn optional(name: &'static str, kind: ParamKind, default: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        keyword_only: false,
        default_doc: Some(default),
    }
}

/// Describe one optional keyword argument. None and omission remain separate during binding.
const fn keyword(name: &'static str, kind: ParamKind, default: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        keyword_only: true,
        default_doc: Some(default),
    }
}

/// Add one real handler with a complete typed signature.
fn operation(
    registry: &mut Registry,
    name: &'static str,
    doc: &'static str,
    params: &'static [Param],
    run: crate::registry::OperationFn,
) {
    registry
        .register_operation(Operation {
            name,
            family: "surrogate",
            doc,
            params,
            run,
        })
        .expect("surrogate operation names are unique");
}

/// Require a documented result-record field.
fn field<'a>(value: &'a Value, name: &str) -> BridgeResult<&'a Value> {
    value
        .field(name)?
        .ok_or_else(|| BridgeError::invalid(format!("missing field: {name}")))
}

/// Check exact report-field names. This keeps the owning conversion's error text separate from option-record errors.
fn checked_fields<'a>(
    value: &'a Value,
    description: &str,
    allowed: &[&str],
) -> BridgeResult<&'a [(String, Value)]> {
    let fields = value.as_record()?;
    for (name, _) in fields {
        if !allowed.contains(&name.as_str()) {
            return Err(BridgeError::invalid(format!(
                "unknown {description}: {name}"
            )));
        }
    }
    Ok(fields)
}

/// Bind callback output conversion failures to the first host failure for the entire call.
fn host_result<T>(latch: &FailureLatch, result: BridgeResult<T>) -> designopt_core::Result<T> {
    result.map_err(|error| {
        latch.capture(HostFailure::new(error.message.clone()));
        designopt_core::DesignOptError::Evaluation(error.message)
    })
}

/// Invoke a host with owned positional arguments and a scoped optional native service.
fn invoke_host(
    callback: &CallbackRef,
    latch: &FailureLatch,
    arguments: Vec<Value>,
    services: Option<&mut dyn ScopeServices>,
) -> BridgeResult<Value> {
    let mut scope = CallScope::new(latch.clone(), services);
    callback.call(Value::List(arguments), &mut scope)
}

/// Read a checked native DesignBox owned by the core family.
fn bounds_value(value: &Value) -> BridgeResult<designopt_core::DesignBox> {
    value
        .as_object()?
        .with::<designopt_core::DesignBox, _>(|bounds| Ok(bounds.clone()))
}

/// Wrap a detached prediction. Its public getters always copy their arrays.
fn prediction_object(prediction: Prediction) -> Value {
    Value::Object(ObjectCell::new("Prediction", prediction))
}

/// Borrow a checked prediction value. Callback adapters may return its equivalent typed record.
fn prediction_value(value: &Value) -> BridgeResult<Prediction> {
    if let Value::Object(object) = value {
        return object.with::<Prediction, _>(|prediction| Ok(prediction.clone()));
    }
    Args::options(
        value,
        "prediction",
        &["mean", "standard_deviation", "uncertainty_kind"],
    )?;
    let mean = matrix(field(value, "mean")?)?;
    let deviation = optional_matrix(value.field("standard_deviation")?)?;
    let kind = match value.field("uncertainty_kind")? {
        None | Some(Value::None) => None,
        Some(value) => Some(
            match designopt_core::choice!(value.as_text()?, ["latent", "response"]) {
                Some("latent") => UncertaintyKind::Latent,
                Some("response") => UncertaintyKind::Response,
                _ => {
                    return Err(BridgeError::invalid(
                        "uncertainty_kind must be latent, response, or None",
                    ));
                }
            },
        ),
    };
    Prediction::new(mean, deviation, kind).map_err(|error| BridgeError::invalid(error.to_string()))
}
