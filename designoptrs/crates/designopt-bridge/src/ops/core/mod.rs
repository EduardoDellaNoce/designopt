//! Native core bindings. Arrays use sample rows and copied, row-major storage.
//!
//! Every handler calls the same native routine as the corresponding Python binding.
//! Object states and callbacks stay on their owner thread. No numerical algorithm lives here.

mod auxiliary_integration;
pub(crate) mod conversion;
mod core_evaluation;
mod core_regions;
mod core_sampling;
mod distance;
mod filters;
mod functional_mapping;
mod geometry;
mod mapping;
mod mapping_facades;
mod measure_helpers;
mod numerics;
mod optimization_utilities;
mod sampling;
mod scalarization;
mod stencil;

use crate::ops::evidence::to_value as evidence;
use crate::registry::{GetterFn, MethodFn, OperationFn};
use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallbackRef, Class, Getter, HostFailure, Method,
    ObjectCell, Operation, Param, ParamKind, Registry, Value,
};
use designopt_core::{DesignBox, DesignEvaluation, DesignOptError};
use ndarray::{
    Array, Array1, Array2, ArrayBase, ArrayD, ArrayView, ArrayView1, ArrayView2, ArrayViewD, Data,
    Dimension, ErrorKind, IxDyn, ShapeError,
};

/// Register implemented core handlers. This function performs no numerical work.
pub(crate) fn register(registry: &mut Registry) {
    core_evaluation::register(registry);
    geometry::register(registry);
    distance::register(registry);
    conversion::register(registry);
    measure_helpers::register(registry);
    numerics::register(registry);
    auxiliary_integration::register(registry);
    filters::register(registry);
    stencil::register(registry);
    sampling::register(registry);
    core_sampling::register(registry);
    core_regions::register(registry);
    mapping::register(registry);
    mapping_facades::register(registry);
    functional_mapping::register(registry);
    scalarization::register(registry);
    optimization_utilities::register(registry);
}

/// Describe a required positional input. Domain checks remain in extraction and native validation.
const fn req(name: &'static str, kind: ParamKind) -> Param {
    Param {
        name,
        kind,
        required: true,
        keyword_only: false,
        default_doc: None,
    }
}

/// Describe an optional positional input and its documented default.
const fn opt(name: &'static str, kind: ParamKind, default: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        keyword_only: false,
        default_doc: Some(default),
    }
}

/// Describe an optional keyword-only input and its documented default.
const fn kw(name: &'static str, kind: ParamKind, default: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        keyword_only: true,
        default_doc: Some(default),
    }
}

/// Add one real handler with its public signature. Duplicate names indicate a source integration error.
fn add_op(
    registry: &mut Registry,
    name: &'static str,
    doc: &'static str,
    params: &'static [Param],
    run: OperationFn,
) {
    registry
        .register_operation(Operation {
            name,
            family: "core",
            doc,
            params,
            run,
        })
        .expect("unique static core operation");
}

/// Add one class with a checked native constructor, methods, and copied getters.
fn add_class(
    registry: &mut Registry,
    name: &'static str,
    doc: &'static str,
    params: &'static [Param],
    run: OperationFn,
    methods: &'static [Method],
    getters: &'static [Getter],
) {
    registry
        .register_class(Class {
            name,
            doc,
            constructor: Some(Operation {
                name,
                family: "core",
                doc,
                params,
                run,
            }),
            methods,
            getters,
        })
        .expect("unique static core class");
}

/// Describe a native method. Each method documents its numerical inputs and returned value.
const fn method(
    name: &'static str,
    doc: &'static str,
    params: &'static [Param],
    run: MethodFn,
) -> Method {
    Method {
        name,
        doc,
        params,
        run,
    }
}

/// Describe a copied getter, called with no arguments through the generic method API.
const fn getter(name: &'static str, doc: &'static str, get: GetterFn) -> Getter {
    Getter { name, doc, get }
}

/// Copy a typed real array of any rank. Numeric scalar inputs become rank-zero arrays; Boolean scalars fail.
fn arr(value: &Value) -> BridgeResult<ArrayD<f64>> {
    match value {
        Value::RealArray { shape, data } => ArrayD::from_shape_vec(IxDyn(shape), data.clone())
            .map_err(|error| BridgeError::invalid(error.to_string())),
        _ => Ok(ndarray::arr0(value.as_real()?).into_dyn()),
    }
}

/// Copy a real array of rank D. This rejects scalar inputs when the required rank is positive.
fn array<D: Dimension>(value: &Value) -> BridgeResult<Array<f64, D>> {
    arr(value)?
        .into_dimensionality::<D>()
        .map_err(|_| BridgeError::invalid("real array has the wrong rank"))
}

/// Copy one real vector. No scalar or matrix coercion is performed.
fn a1(value: &Value) -> BridgeResult<Array1<f64>> {
    array(value)
}

/// Copy one sample-major real matrix. The native routine validates its numerical domain.
fn a2(value: &Value) -> BridgeResult<Array2<f64>> {
    array(value)
}

/// Borrow a typed real array of positive rank D without copying its data.
///
/// Input: an argument value. Output: a row-major view of its data, valid while the argument
/// tree lives (the whole handler call, because `Args` borrows the input tree).
/// It accepts and rejects the same values as `array`, with the same errors in the same order:
/// a nonnumeric value fails as `as_real` fails, a numeric scalar has the wrong rank, a shape that
/// does not fit the data fails as `ArrayD::from_shape_vec` fails, and a typed array of another rank
/// has the wrong rank. Use it for natives that take views; the copy of `array` then is not needed.
fn view<D: Dimension>(value: &Value) -> BridgeResult<ArrayView<'_, f64, D>> {
    let Value::RealArray { shape, data } = value else {
        // `arr` turns a numeric scalar into a rank-zero array, which never has a positive rank.
        value.as_real()?;
        return Err(BridgeError::invalid("real array has the wrong rank"));
    };
    let view = ArrayViewD::from_shape(IxDyn(shape), data)
        .map_err(|error| BridgeError::invalid(error.to_string()))?;
    // A view accepts surplus data, which `from_shape_vec` rejects; keep that rejection.
    if view.len() != data.len() {
        return Err(BridgeError::invalid(
            ShapeError::from_kind(ErrorKind::IncompatibleShape).to_string(),
        ));
    }
    view.into_dimensionality::<D>()
        .map_err(|_| BridgeError::invalid("real array has the wrong rank"))
}

/// Borrow one real vector without copying it. Errors are those of `a1`.
fn v1(value: &Value) -> BridgeResult<ArrayView1<'_, f64>> {
    view(value)
}

/// Borrow one sample-major real matrix without copying it. Errors are those of `a2`.
fn v2(value: &Value) -> BridgeResult<ArrayView2<'_, f64>> {
    view(value)
}

/// Borrow a Boolean array without copying it. Errors are those of `bool_array`.
fn bool_view(value: &Value) -> BridgeResult<ArrayViewD<'_, bool>> {
    let (shape, data) = value.as_bool_array()?;
    let view = ArrayViewD::from_shape(IxDyn(shape), data)
        .map_err(|error| BridgeError::invalid(error.to_string()))?;
    // `as_bool_array` checks that the shape product equals the data length, so no surplus remains.
    Ok(view)
}

/// Copy a Boolean array without numeric coercion. Shape remains unchanged.
fn bool_array(value: &Value) -> BridgeResult<ArrayD<bool>> {
    let (shape, data) = value.as_bool_array()?;
    ArrayD::from_shape_vec(IxDyn(shape), data.to_vec())
        .map_err(|error| BridgeError::invalid(error.to_string()))
}

/// Copy a Boolean vector. Membership callbacks must return actual Boolean entries.
fn b1(value: &Value) -> BridgeResult<Array1<bool>> {
    bool_array(value)?
        .into_dimensionality()
        .map_err(|_| BridgeError::invalid("Boolean array must be one-dimensional"))
}

/// Convert a scalar or vector option into a native vector; None stays unavailable.
fn scalar_vector(value: Option<&Value>, name: &str) -> BridgeResult<Option<Array1<f64>>> {
    let Some(value) = value.filter(|v| !matches!(v, Value::None)) else {
        return Ok(None);
    };
    let values = arr(value)?;
    match values.ndim() {
        0 | 1 => Ok(Some(Array1::from_iter(values.iter().copied()))),
        _ => Err(BridgeError::invalid(format!(
            "{name} must be a real scalar or vector"
        ))),
    }
}

/// Copy a real ndarray into an array value. NaN, signed infinity, and empty axes stay unchanged.
fn real<S: Data<Elem = f64>, D: Dimension>(array: &ArrayBase<S, D>) -> Value {
    Value::RealArray {
        shape: array.shape().to_vec(),
        data: array.iter().copied().collect(),
    }
}

/// Copy a Boolean ndarray into a typed Boolean value.
fn boolean<S: Data<Elem = bool>, D: Dimension>(array: &ArrayBase<S, D>) -> Value {
    Value::BoolArray {
        shape: array.shape().to_vec(),
        data: array.iter().copied().collect(),
    }
}

/// Return an ordered typed record. Static field names cannot contain duplicates.
fn record<const N: usize>(fields: [(&str, Value); N]) -> Value {
    Value::Record(
        fields
            .into_iter()
            .map(|(name, value)| (name.to_owned(), value))
            .collect(),
    )
}

/// Return an unavailable value without replacing it with zero or an empty array.
fn maybe<T>(value: Option<T>, convert: impl FnOnce(T) -> Value) -> Value {
    value.map_or(Value::None, convert)
}

/// Copy an optional native object of the requested exact type.
fn native<T: Clone + 'static>(value: &Value) -> BridgeResult<T> {
    value.as_object()?.with::<T, _>(|state| Ok(state.clone()))
}

/// Read a real option or keep its native default. Explicit None is not a real value.
fn real_or(args: &Args, name: &str, default: f64) -> BridgeResult<f64> {
    args.get(name).map_or(Ok(default), Value::as_real)
}

/// Read a strict nonnegative integer or keep its native default. Fractional and Boolean values fail.
fn size_or(args: &Args, name: &str, default: usize) -> BridgeResult<usize> {
    args.get(name).map_or(Ok(default), Value::as_usize)
}

/// Read a Boolean option without numeric coercion.
fn bool_or(args: &Args, name: &str, default: bool) -> BridgeResult<bool> {
    args.get(name).map_or(Ok(default), Value::as_bool)
}

/// Read a text option without changing its spelling.
fn text_or<'a>(args: &'a Args, name: &str, default: &'a str) -> BridgeResult<&'a str> {
    args.get(name).map_or(Ok(default), Value::as_text)
}

/// Read a strict seed for a call-local random stream.
fn seed(args: &Args) -> BridgeResult<u64> {
    args.get("seed").map_or(Ok(0), Value::as_uint)
}

/// Read an optional options record, rejecting unknown keys with the owning Python family's message.
fn options<'a>(
    value: Option<&'a Value>,
    family: &str,
    allowed: &[&str],
) -> BridgeResult<&'a [(String, Value)]> {
    value
        .filter(|v| !matches!(v, Value::None))
        .map_or(Ok(&[]), |v| Args::options(v, family, allowed))
}

/// Invoke a synchronous host and latch extraction failures. Native code receives only its normal evaluation error.
fn invoke<T>(
    callback: &CallbackRef,
    args: Vec<Value>,
    context: &CallContext,
    convert: impl FnOnce(Value) -> BridgeResult<T>,
) -> designopt_core::Result<T> {
    let mut scope = context.callback_scope(None);
    let result = callback
        .call(Value::List(args), &mut scope)
        .and_then(convert);
    result.map_err(|error| {
        context
            .failure_latch
            .capture(HostFailure::new(error.message.clone()));
        DesignOptError::Evaluation(error.message)
    })
}

/// Read strict index values from a scalar, list, or typed index vector.
fn indices(value: &Value) -> BridgeResult<Vec<usize>> {
    match value {
        Value::IndexArray { shape, data } if shape.len() == 1 => data
            .iter()
            .map(|v| usize::try_from(*v).map_err(|_| BridgeError::invalid("index exceeds usize")))
            .collect(),
        Value::List(values) => values.iter().map(Value::as_usize).collect(),
        _ => Ok(vec![value.as_usize()?]),
    }
}

/// Copy optional prescribed coordinates. None consumes a free design coordinate.
fn coordinates(value: &Value) -> BridgeResult<Vec<Option<f64>>> {
    value
        .as_list()?
        .iter()
        .map(|v| {
            if matches!(v, Value::None) {
                Ok(None)
            } else {
                v.as_real().map(Some)
            }
        })
        .collect()
}

/// Return indices as a list, matching Python sequence fields rather than fabricating numeric observations.
fn index_list(values: &[usize]) -> Value {
    Value::List(values.iter().map(|v| Value::UInt(*v as u64)).collect())
}
