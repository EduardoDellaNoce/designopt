//! Strict point boundary conversions and synchronous callback plumbing.
//!
//! These helpers copy data and preserve errors. They perform no numerical work.

use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallScope, CallbackRef, FailureLatch, ObjectCell,
    Operation, Param, ParamKind, Registry, ScopeServices, Value,
};
use designopt_core::{DesignBox, DesignOptError};
use designopt_point::{CoordinateControl, EvaluationCounts, PointBounds};
use ndarray::{Array, Array1, ArrayBase, Data, Dimension, Ix1, Ix2, Ix3};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Copy a native value into a typed tree without JSON or floating-point serialization.
pub(super) trait ToValue {
    /// Return an independent value. Optional unavailable evidence becomes `None`.
    fn value(&self) -> Value;
}

/// Extract a strict typed value. Booleans are never numeric scalars.
pub(super) trait FromValue: Sized {
    /// Copy the input into this native type, or return a boundary error.
    fn read(value: &Value) -> BridgeResult<Self>;
}

macro_rules! scalar {
    ($ty:ty, $variant:ident, $read:ident) => {
        impl ToValue for $ty {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn value(&self) -> Value {
                Value::$variant(*self)
            }
        }
        impl FromValue for $ty {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn read(value: &Value) -> BridgeResult<Self> {
                value.$read()
            }
        }
    };
}
scalar!(f64, Real, as_real);
scalar!(bool, Bool, as_bool);
scalar!(u64, UInt, as_uint);
scalar!(i64, Int, as_int);

impl ToValue for usize {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::UInt(*self as u64)
    }
}
impl FromValue for usize {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        value.as_usize()
    }
}
impl ToValue for u8 {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::UInt(u64::from(*self))
    }
}
impl FromValue for u8 {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        u8::try_from(value.as_uint()?).map_err(|_| BridgeError::invalid("integer exceeds u8 range"))
    }
}
impl ToValue for String {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::Text(self.clone())
    }
}
impl ToValue for str {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::Text(self.into())
    }
}
impl FromValue for String {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        Ok(value.as_text()?.into())
    }
}
impl ToValue for Value {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        self.clone()
    }
}
impl FromValue for Value {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        Ok(value.clone())
    }
}
impl<T: ToValue> ToValue for Option<T> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        self.as_ref().map_or(Value::None, ToValue::value)
    }
}
impl<T: FromValue> FromValue for Option<T> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        if matches!(value, Value::None) {
            Ok(None)
        } else {
            T::read(value).map(Some)
        }
    }
}
impl<T: ToValue> ToValue for Vec<T> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::List(self.iter().map(ToValue::value).collect())
    }
}
impl<T: FromValue> FromValue for Vec<T> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        match value {
            Value::List(values) => values.iter().map(T::read).collect(),
            Value::RealArray { shape, data } if shape.len() == 1 => data
                .iter()
                .map(|value| T::read(&Value::Real(*value)))
                .collect(),
            Value::BoolArray { shape, data } if shape.len() == 1 => data
                .iter()
                .map(|value| T::read(&Value::Bool(*value)))
                .collect(),
            Value::IndexArray { shape, data } if shape.len() == 1 => data
                .iter()
                .map(|value| T::read(&Value::UInt(*value)))
                .collect(),
            Value::IndexArray { shape, data } if shape.len() == 2 => {
                let mut rows = Vec::with_capacity(shape[0]);
                for row in 0..shape[0] {
                    let values = data[row * shape[1]..(row + 1) * shape[1]]
                        .iter()
                        .map(|value| Value::UInt(*value))
                        .collect();
                    rows.push(T::read(&Value::List(values))?);
                }
                Ok(rows)
            }
            _ => Err(BridgeError::type_error(
                "expected a list, a typed vector, or index rows",
            )),
        }
    }
}
impl<T: ToValue> ToValue for [T] {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::List(self.iter().map(ToValue::value).collect())
    }
}
impl<T: ToValue, const N: usize> ToValue for [T; N] {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        self.as_slice().value()
    }
}
impl<T: FromValue, const N: usize> FromValue for [T; N] {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        Vec::<T>::read(value)?
            .try_into()
            .map_err(|_| BridgeError::invalid(format!("expected {N} items")))
    }
}
impl<T: ToValue + ?Sized> ToValue for &T {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        (*self).value()
    }
}
impl<T: ToValue> ToValue for Box<T> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        self.as_ref().value()
    }
}
impl<T: FromValue> FromValue for Box<T> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        T::read(value).map(Box::new)
    }
}
impl<R: ToValue, B: ToValue> ToValue for (R, B) {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::List(vec![self.0.value(), self.1.value()])
    }
}
impl<R: FromValue, B: FromValue> FromValue for (R, B) {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        let pair = value.as_list()?;
        if pair.len() != 2 {
            return Err(BridgeError::invalid("expected a pair"));
        }
        Ok((R::read(&pair[0])?, B::read(&pair[1])?))
    }
}
/// Copy one supported homogeneous array element type into its exact value tag.
pub(super) trait ArrayElement: Copy {
    /// Build an owned typed array with unchanged row-major elements.
    fn array(shape: Vec<usize>, data: Vec<Self>) -> Value;
}
impl ArrayElement for f64 {
    /// Own unchanged real elements and shape without scalar conversion.
    fn array(shape: Vec<usize>, data: Vec<Self>) -> Value {
        Value::RealArray { shape, data }
    }
}
impl ArrayElement for bool {
    /// Own unchanged Boolean elements and shape without numeric conversion.
    fn array(shape: Vec<usize>, data: Vec<Self>) -> Value {
        Value::BoolArray { shape, data }
    }
}
impl<T: ArrayElement, S: Data<Elem = T>, D: Dimension> ToValue for ArrayBase<S, D> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        T::array(self.shape().to_vec(), self.iter().copied().collect())
    }
}

macro_rules! array_read {
    ($dim:ty, $rank:literal) => {
        impl FromValue for Array<f64, $dim> {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn read(value: &Value) -> BridgeResult<Self> {
                let (shape, data) = value.as_real_array()?;
                if shape.len() != $rank {
                    return Err(BridgeError::type_error(concat!(
                        "expected rank ",
                        stringify!($rank),
                        " real array"
                    )));
                }
                Array::from_shape_vec(ndarray::IxDyn(shape), data.to_vec())
                    .map_err(|error| BridgeError::invalid(error.to_string()))?
                    .into_dimensionality::<$dim>()
                    .map_err(|error| BridgeError::invalid(error.to_string()))
            }
        }
    };
}
array_read!(Ix1, 1);
array_read!(Ix2, 2);
array_read!(Ix3, 3);

impl FromValue for Array1<bool> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        let (shape, data) = value.as_bool_array()?;
        if shape.len() != 1 {
            return Err(BridgeError::type_error("expected rank one Boolean array"));
        }
        Ok(Array1::from_vec(data.to_vec()))
    }
}

/// Declare a complete incoming evidence record. No missing field gets a fabricated default.
macro_rules! read_record {
    ($ty:ty { $($field:ident),* $(,)? }) => {
        impl FromValue for $ty {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn read(value: &Value) -> BridgeResult<Self> {
                Ok(Self { $($field: FromValue::read(field(value, stringify!($field))?)?),* })
            }
        }
    };
}

/// Register real no-argument native getters without a second object representation.
macro_rules! object_getter {
    ($function:ident, $ty:ty, $($field:ident).+) => {
        #[doc = concat!("Copy native ", stringify!($($field).+), " from a checked object into an owned value.")]
        fn $function(object: &crate::ObjectRef, _: &mut crate::CallContext) -> crate::BridgeResult<crate::Value> {
            object.with::<$ty, _>(|state| Ok(state.$($field).+.value()))
        }
    };
}

impl ToValue for BTreeMap<String, String> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::Record(
            self.iter()
                .map(|(key, value)| (key.clone(), value.value()))
                .collect(),
        )
    }
}
impl FromValue for BTreeMap<String, String> {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        value
            .as_record()?
            .iter()
            .map(|(key, value)| Ok((key.clone(), String::read(value)?)))
            .collect()
    }
}
impl ToValue for CoordinateControl {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        match self {
            Self::Scalar(value) => value.value(),
            Self::PerCoordinate(values) => values.value(),
        }
    }
}
impl FromValue for CoordinateControl {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        match value {
            Value::RealArray { shape, data } if shape.is_empty() => Ok(Self::Scalar(data[0])),
            Value::RealArray { .. } => Ok(Self::PerCoordinate(Array1::read(value)?)),
            _ => Ok(Self::Scalar(value.as_real()?)),
        }
    }
}

/// Declare copied fields. Native algorithms still own each field's meaning.
macro_rules! value_record {
    ($ty:ty { $($field:ident),* $(,)? }) => {
        impl ToValue for $ty {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn value(&self) -> Value {
                Value::Record(vec![$((stringify!($field).into(), self.$field.value())),*])
            }
        }
    };
}

/// Declare strict option overrides. Omitted fields keep their native defaults.
macro_rules! option_record {
    ($ty:ty, $family:literal { $($field:ident),* $(,)? }) => {
        impl FromValue for $ty {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn read(value: &Value) -> BridgeResult<Self> {
                let mut options = Self::default();
                for (name, value) in Args::options(value, $family, &[$(stringify!($field)),*])? {
                    match name.as_str() {
                        $(stringify!($field) => options.$field = FromValue::read(value)?,)*
                        _ => unreachable!("validated option name"),
                    }
                }
                Ok(options)
            }
        }
    };
}

/// Declare public option names that map directly to differently named native fields.
macro_rules! option_alias_record {
    ($ty:ty, $family:literal { $($key:literal => $field:ident),* $(,)? }) => {
        impl FromValue for $ty {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn read(value: &Value) -> BridgeResult<Self> {
                let mut options = Self::default();
                for (name, value) in Args::options(value, $family, &[$($key),*])? {
                    match name.as_str() { $($key => options.$field = FromValue::read(value)?,)*
                        _ => unreachable!("validated option alias"), }
                }
                Ok(options)
            }
        }
    };
}

/// Declare the public enum spellings of a choice without compatibility aliases. Reading matches a name
/// under the choice-name rule of `designopt_core::choice_names`; writing gives the canonical name.
macro_rules! named_enum {
    ($ty:ty { $($name:literal => $variant:ident),* $(,)? }) => {
        impl FromValue for $ty {
            /// Read a choice name under the choice-name rule. An unknown name fails with the canonical names.
            fn read(value: &Value) -> BridgeResult<Self> {
                const NAMES: &[&str] = &[$($name),*];
                let given = value.as_text()?;
                match designopt_core::choice!(given, NAMES) {
                    $(Some($name) => Ok(Self::$variant),)*
                    _ => Err(BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                        stringify!($ty),
                        given,
                        NAMES,
                    ))),
                }
            }
        }
        impl ToValue for $ty {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn value(&self) -> Value { match self { $(Self::$variant => $name.value(),)* } }
        }
    };
}

/// Declare an exact stable native enum name in result records.
macro_rules! value_name {
    ($($ty:ty),* $(,)?) => {$(
        impl ToValue for $ty {
            /// Convert between an owned typed boundary value and its exact native field domain.
            fn value(&self) -> Value { self.as_str().value() }
        }
    )*};
}

impl ToValue for designopt_core::StencilDerivativeResult {
    /// Copy a finite-difference record through the native serde fields, as the core stencil operations do.
    ///
    /// The record holds the derivative values, the stencil diagnostics, the evaluation count, and the
    /// optional trace. NaN, signed infinity, and absent values keep their bits and None.
    fn value(&self) -> Value {
        crate::ops::evidence::to_value(self)
            .expect("stencil records hold only real, Boolean, and index arrays")
    }
}

impl ToValue for rand_chacha::ChaCha8Rng {
    /// Copy a generator state in its serde form `{seed, stream, word_pos}`, the form of the SSO results.
    ///
    /// `seed` is the 32-byte key, `stream` the stream number, and `word_pos` the position in 32-bit words.
    /// Passing a generator built from these values to the same run with the same inputs repeats it.
    fn value(&self) -> Value {
        crate::ops::evidence::to_value(self)
            .expect("a ChaCha word position below 2^64 fits the bridge integer")
    }
}

impl ToValue for EvaluationCounts {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::Record(
            self.named_counts()
                .map(|(name, count)| (name.into(), count.value()))
                .collect(),
        )
    }
}
value_name!(
    designopt_point::OptimizationStatus,
    designopt_point::line_search::LineSearchPhase
);
value_record!(designopt_point::LineSearchIteration {
    iteration,
    phase,
    step_size,
    point,
    objective_value,
    working_interval
});
value_record!(designopt_point::LineSearchResult {
    step_size,
    converged,
    n_trials,
    iterations
});
value_record!(designopt_point::CurvaturePair {
    step,
    gradient_change
});
impl ToValue for designopt_point::ConvergenceState<'_> {
    /// Copy the state that a host convergence callback receives after one completed iteration.
    ///
    /// The record holds `iteration` (one-based), both designs (`starting_point`, `point`), both original
    /// objective values, the method `tolerance`, and `constraints` (the physical residuals at `point`, or None
    /// for an unconstrained gradient method).
    fn value(&self) -> Value {
        Value::Record(vec![
            ("iteration".into(), self.iteration.value()),
            ("point".into(), self.point.value()),
            ("starting_point".into(), self.starting_point.value()),
            ("objective_value".into(), self.objective_value.value()),
            (
                "starting_objective_value".into(),
                self.starting_objective_value.value(),
            ),
            ("tolerance".into(), self.tolerance.value()),
            ("constraints".into(), self.constraints.value()),
        ])
    }
}
value_record!(designopt_point::merit::ObjectiveEvaluation {
    point,
    base_objectives,
    unconstrained_objective,
    objective,
    constraints,
    inequality_penalty,
    equality_penalty,
    barrier,
    inequality_penalty_terms,
    equality_penalty_terms,
    barrier_terms
});

/// Read one named field. Missing required evidence is an input error.
pub(super) fn field<'a>(value: &'a Value, name: &str) -> BridgeResult<&'a Value> {
    value
        .field(name)?
        .ok_or_else(|| BridgeError::invalid(format!("required field: {name}")))
}

/// Read an omitted or explicit-None optional argument into a native value.
pub(super) fn optional<T: FromValue>(args: &Args, name: &str) -> BridgeResult<Option<T>> {
    args.optional(name).map(T::read).transpose()
}

/// Use native default options when the options record is omitted or None.
pub(super) fn options<T: FromValue + Default>(args: &Args) -> BridgeResult<T> {
    optional(args, "options").map(Option::unwrap_or_default)
}

/// Build positional parameter metadata. The handler supplies runtime defaults.
pub(super) const fn p(name: &'static str, kind: ParamKind) -> Param {
    Param {
        name,
        kind,
        required: true,
        keyword_only: false,
        default_doc: None,
    }
}

/// Build optional keyword metadata. Explicit None is accepted by the handler.
pub(super) const fn k(name: &'static str, kind: ParamKind, default: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        keyword_only: true,
        default_doc: Some(default),
    }
}

/// Register a concrete native operation with its exact signature and contract.
pub(super) fn add(
    registry: &mut Registry,
    name: &'static str,
    params: &'static [Param],
    doc: &'static str,
    run: crate::registry::OperationFn,
) {
    registry
        .register_operation(Operation {
            name,
            family: "point",
            doc,
            params,
            run,
        })
        .expect("unique static point operation");
}

/// Copy a finite DesignBox state owned by the core binding.
pub(super) fn design_box(value: &Value) -> BridgeResult<DesignBox> {
    value
        .as_object()?
        .with::<DesignBox, _>(|bounds| Ok(bounds.clone()))
}

/// Copy PointBounds or convert a finite DesignBox without changing its contract.
pub(super) fn bounds(value: &Value) -> BridgeResult<PointBounds> {
    let object = value.as_object()?;
    match object.class() {
        "PointBounds" => object.with::<PointBounds, _>(|bounds| Ok(bounds.clone())),
        "DesignBox" => design_box(value).map(|bounds| PointBounds::from(&bounds)),
        _ => Err(BridgeError::type_error(
            "bounds must be PointBounds or DesignBox",
        )),
    }
}

impl ToValue for DesignBox {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::Object(ObjectCell::new("DesignBox", self.clone()))
    }
}
impl ToValue for PointBounds {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn value(&self) -> Value {
        Value::Object(ObjectCell::new("PointBounds", self.clone()))
    }
}

/// Own a callback's first conversion error and the bridge's host-failure latch.
pub(super) struct Callbacks {
    latch: FailureLatch,
    error: RefCell<Option<BridgeError>>,
}

impl Callbacks {
    /// Share outer-call host failures. Keep conversion failures local to this native solve.
    pub(super) fn new(context: &CallContext) -> Self {
        Self {
            latch: context.failure_latch.clone(),
            error: RefCell::new(None),
        }
    }

    /// Convert a boundary error to a native callback failure while retaining its exact category.
    pub(super) fn fail<T>(&self, error: BridgeError) -> designopt_core::Result<T> {
        if self.error.borrow().is_none() {
            *self.error.borrow_mut() = Some(error.clone());
        }
        Err(DesignOptError::Evaluation(error.message))
    }

    /// Invoke one host callback with copied positional arguments and optional counted services.
    pub(super) fn call<T: FromValue>(
        &self,
        callback: &CallbackRef,
        args: Vec<Value>,
        services: Option<&mut dyn ScopeServices>,
    ) -> designopt_core::Result<T> {
        if self.error.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "host callback already failed".into(),
            ));
        }
        let mut scope = CallScope::new(self.latch.clone(), services);
        match callback
            .call(Value::List(args), &mut scope)
            .and_then(|value| T::read(&value))
        {
            Ok(value) => Ok(value),
            Err(error) => self.fail(error),
        }
    }

    /// Request a stop on callback failure. `finish` later returns the original error.
    pub(super) fn observe(&self, callback: &CallbackRef, record: Value) -> bool {
        self.call(callback, vec![record], None).unwrap_or(true)
    }

    /// Return callback failures before any native translation. Otherwise return native output.
    pub(super) fn finish<T>(&self, result: designopt_core::Result<T>) -> BridgeResult<T> {
        self.latch.check()?;
        if let Some(error) = self.error.borrow_mut().take() {
            return Err(error);
        }
        result.map_err(BridgeError::from)
    }
}

/// Read the optional `vectorized` switch of a point operation. Omitted or None is false.
pub(super) fn vectorized(args: &Args) -> BridgeResult<bool> {
    Ok(optional::<bool>(args, "vectorized")?.unwrap_or(false))
}

/// Adapt a host objective to the native scalar objective, one design or one matrix per call.
///
/// With `vectorized` false, each call passes one design vector and reads one real scalar.
/// With `vectorized` true, each call passes one real matrix with one design per row and reads
/// one real vector with one value per row. This is a vectorized objective. The native solvers then
/// send each complete batch of independent designs in one call: a population generation, a
/// derivative stencil, or a complete poll. A single design arrives as a one-row matrix.
pub(super) struct HostObjective<'a> {
    pub callbacks: &'a Callbacks,
    pub callback: &'a CallbackRef,
    pub vectorized: bool,
}

impl designopt_point::Objective for HostObjective<'_> {
    /// Return the host scalar of one design. A vectorized host receives a one-row matrix.
    fn evaluate(&mut self, point: ndarray::ArrayView1<'_, f64>) -> designopt_core::Result<f64> {
        if !self.vectorized {
            return self
                .callbacks
                .call(self.callback, vec![point.value()], None);
        }
        let values = self.evaluate_rows(point.insert_axis(ndarray::Axis(0)))?;
        match values.as_slice() {
            Some([value]) => Ok(*value),
            _ => Err(DesignOptError::Evaluation(
                "vectorized objective must return one value per design row".into(),
            )),
        }
    }

    /// Accept complete row batches only for a vectorized host.
    fn accepts_row_batches(&self) -> bool {
        self.vectorized
    }

    /// Send all rows to a vectorized host in one call, or call a scalar host once per row.
    fn evaluate_rows(
        &mut self,
        points: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<Array1<f64>> {
        if self.vectorized {
            return self
                .callbacks
                .call(self.callback, vec![points.value()], None);
        }
        points
            .rows()
            .into_iter()
            .map(|row| self.evaluate(row))
            .collect()
    }
}

/// Adapt a host vector objective to the native Pareto objective, one design or one matrix per call.
///
/// With `vectorized` true, each call passes one real matrix with one design per row and reads
/// one real matrix with one objective vector per row. A single design arrives as a one-row matrix.
pub(super) struct HostMultiObjective<'a> {
    pub callbacks: &'a Callbacks,
    pub callback: &'a CallbackRef,
    pub vectorized: bool,
}

impl designopt_point::population::MultiObjective for HostMultiObjective<'_> {
    /// Return the host objective vector of one design. A vectorized host receives a one-row matrix.
    fn evaluate(
        &mut self,
        point: ndarray::ArrayView1<'_, f64>,
    ) -> designopt_core::Result<Array1<f64>> {
        if !self.vectorized {
            return self
                .callbacks
                .call(self.callback, vec![point.value()], None);
        }
        let values = self.evaluate_rows(point.insert_axis(ndarray::Axis(0)))?;
        if values.nrows() != 1 {
            return Err(DesignOptError::Evaluation(
                "vectorized Pareto objective must return one row per design row".into(),
            ));
        }
        Ok(values.row(0).to_owned())
    }

    /// Accept complete row batches only for a vectorized host.
    fn accepts_row_batches(&self) -> bool {
        self.vectorized
    }

    /// Send all rows to a vectorized host in one call, or call a vector host once per row.
    fn evaluate_rows(
        &mut self,
        points: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<ndarray::Array2<f64>> {
        if self.vectorized {
            return self
                .callbacks
                .call(self.callback, vec![points.value()], None);
        }
        let rows = points
            .rows()
            .into_iter()
            .map(|row| self.evaluate(row))
            .collect::<designopt_core::Result<Vec<_>>>()?;
        let width = rows.first().map_or(0, Array1::len);
        let mut values = ndarray::Array2::zeros((rows.len(), width));
        for (mut target, row) in values.rows_mut().into_iter().zip(&rows) {
            if row.len() != width {
                return Err(DesignOptError::Evaluation(
                    "Pareto objective must return a constant vector length".into(),
                ));
            }
            target.assign(row);
        }
        Ok(values)
    }
}

/// Adapt a host residual callback to the native constraint callback, one design or one matrix per call.
///
/// With `vectorized` true, each call passes one real matrix with one design per row and reads a
/// list with one residual reply per row. Each reply has a form that the scalar callback accepts.
pub(super) struct HostConstraints<'a> {
    pub callbacks: &'a Callbacks,
    pub callback: &'a CallbackRef,
    pub vectorized: bool,
}

impl designopt_point::constrained::ConstraintCallback for HostConstraints<'_> {
    /// Return the host residuals of one design. A vectorized host receives a one-row matrix.
    fn evaluate(
        &mut self,
        point: ndarray::ArrayView1<'_, f64>,
    ) -> designopt_core::Result<designopt_point::constrained::ConstraintResiduals> {
        if !self.vectorized {
            return self
                .callbacks
                .call(self.callback, vec![point.value()], None);
        }
        let mut records = self.evaluate_rows(point.insert_axis(ndarray::Axis(0)))?;
        if records.len() != 1 {
            return Err(DesignOptError::Evaluation(
                "vectorized constraints must return one residual reply per design row".into(),
            ));
        }
        Ok(records.remove(0))
    }

    /// Accept complete row batches only for a vectorized host.
    fn accepts_row_batches(&self) -> bool {
        self.vectorized
    }

    /// Send all rows to a vectorized host in one call, or call a scalar host once per row.
    fn evaluate_rows(
        &mut self,
        points: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<Vec<designopt_point::constrained::ConstraintResiduals>> {
        if self.vectorized {
            return self
                .callbacks
                .call(self.callback, vec![points.value()], None);
        }
        points
            .rows()
            .into_iter()
            .map(|row| self.evaluate(row))
            .collect()
    }
}

/// Service one counted scalar probe through the exact native objective supplied by a solver.
pub(super) struct ScalarServices<'a> {
    pub objective: &'a mut dyn designopt_point::Objective,
    pub bounds: &'a PointBounds,
    pub successful: usize,
    pub failure: Option<DesignOptError>,
}

impl ScopeServices for ScalarServices<'_> {
    /// `point.objective` accepts a finite feasible vector. Return a scalar, or None after native denial/failure.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        if service != "point.objective" {
            return Err(BridgeError::invalid(format!(
                "unknown point scalar service: {service}"
            )));
        }
        if self.failure.is_some() {
            return Ok(Value::None);
        }
        let point = Array1::read(args)?;
        if !self.bounds.contains(point.view()) {
            return Err(BridgeError::invalid(
                "counted callback probes must be finite box-feasible vectors",
            ));
        }
        let value = match self.objective.evaluate(point.view()) {
            Ok(value) => value,
            Err(error) => {
                self.failure = Some(error);
                return Ok(Value::None);
            }
        };
        self.successful += 1;
        Ok(value.value())
    }
}

/// Invoke an analytic derivative with access to the solver's counted scalar probes.
pub(super) fn derivative<T: FromValue>(
    callbacks: &Callbacks,
    callback: &CallbackRef,
    objective: &mut dyn designopt_point::Objective,
    point: ndarray::ArrayView1<'_, f64>,
    bounds: &PointBounds,
) -> designopt_core::Result<T> {
    let mut services = ScalarServices {
        objective,
        bounds,
        successful: 0,
        failure: None,
    };
    let output = callbacks.call::<Value>(callback, vec![point.value()], Some(&mut services));
    if let Some(error) = services.failure {
        return Err(error);
    }
    match T::read(&output?) {
        Ok(value) => Ok(value),
        Err(error) => callbacks.fail(error),
    }
}

/// Canonical names of `optimization status`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const OPTIMIZATION_STATUS_NAMES: &[&str] = &[
    "converged",
    "optimal",
    "objective_threshold",
    "max_iterations",
    "max_evaluations",
    "evaluations_completed",
    "no_finite_candidate",
    "final_objective_threshold_failed",
    "rejected_design",
    "final_feasibility_failed",
    "best_feasible_selected",
    "infeasible",
    "unbounded",
    "no_feasible_step",
    "no_representable_progress",
    "stalled",
    "stopped",
    "numerical_error",
    "max_model_fits",
    "max_acquisition_rows",
];

impl FromValue for designopt_point::OptimizationStatus {
    /// Preserve every supported native termination name from a complete callback record.
    fn read(value: &Value) -> BridgeResult<Self> {
        match designopt_core::choice!(value.as_text()?, OPTIMIZATION_STATUS_NAMES) {
            Some("converged") => Ok(Self::Converged),
            Some("optimal") => Ok(Self::Optimal),
            Some("objective_threshold") => Ok(Self::ObjectiveThreshold),
            Some("max_iterations") => Ok(Self::MaxIterations),
            Some("max_evaluations") => Ok(Self::MaxEvaluations),
            Some("evaluations_completed") => Ok(Self::EvaluationsCompleted),
            Some("no_finite_candidate") => Ok(Self::NoFiniteCandidate),
            Some("final_objective_threshold_failed") => Ok(Self::FinalObjectiveThresholdFailed),
            Some("rejected_design") => Ok(Self::RejectedDesign),
            Some("final_feasibility_failed") => Ok(Self::FinalFeasibilityFailed),
            Some("best_feasible_selected") => Ok(Self::BestFeasibleSelected),
            Some("infeasible") => Ok(Self::Infeasible),
            Some("unbounded") => Ok(Self::Unbounded),
            Some("no_feasible_step") => Ok(Self::NoFeasibleStep),
            Some("no_representable_progress") => Ok(Self::NoRepresentableProgress),
            Some("stalled") => Ok(Self::Stalled),
            Some("stopped") => Ok(Self::Stopped),
            Some("numerical_error") => Ok(Self::NumericalError),
            Some("max_model_fits") => Ok(Self::MaxModelFits),
            Some("max_acquisition_rows") => Ok(Self::MaxAcquisitionRows),
            _ => Err(BridgeError::invalid(
                designopt_core::choice_names::unknown_choice(
                    "optimization status",
                    value.as_text()?,
                    OPTIMIZATION_STATUS_NAMES,
                ),
            )),
        }
    }
}
