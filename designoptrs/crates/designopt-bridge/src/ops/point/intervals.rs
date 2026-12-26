//! Preserve interval guarantees across scalar operations and Hessian callbacks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallbackRef, Class, Getter, Method, ObjectCell,
    ObjectRef, Operation, ParamKind as K, Registry, Value,
};
use designopt_point::intervals::{
    HessianBounds, Interval, estimate_hessian_bounds, hessian_eigenvalue_bounds,
};
use ndarray::{Array1, Array2, Axis};

value_record!(HessianBounds {
    lower,
    upper,
    bound_rigorous
});

impl ToValue for Interval {
    fn value(&self) -> Value {
        Value::Object(ObjectCell::new("Interval", *self))
    }
}

fn interval(object: &ObjectRef) -> BridgeResult<Interval> {
    object.with::<Interval, _>(|value| Ok(*value))
}

/// Check the conversion in a wider integer type so saturating casts cannot hide rounding.
fn scalar(value: &Value) -> BridgeResult<f64> {
    let number = value.as_real()?;
    let exact = match value {
        Value::Int(integer) => number as i128 == i128::from(*integer),
        Value::UInt(integer) => number as i128 == i128::from(*integer),
        _ => true,
    };
    if !exact {
        return Err(BridgeError::invalid(
            "an interval operand must be exactly representable in binary64",
        ));
    }
    Ok(number)
}

fn operand(args: &Args) -> BridgeResult<Interval> {
    match args.required("other")? {
        Value::Object(object) => interval(object),
        value => {
            let x = scalar(value)?;
            Ok(Interval::new(x, x)?)
        }
    }
}

fn new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(Interval::with_rigor(
        scalar(args.required("lower")?)?,
        scalar(args.required("upper")?)?,
        optional::<bool>(args, "bound_rigorous")?.unwrap_or(true),
    )?
    .value())
}

/// Matrices are lists of rows of Interval objects. A numeric matrix lacks the entry guarantees.
struct IntervalMatrix(Array2<Interval>);

impl FromValue for IntervalMatrix {
    fn read(value: &Value) -> BridgeResult<Self> {
        let rows = value.as_list()?;
        let n = rows.len();
        let mut entries = Vec::new();
        for row in rows {
            let columns = row.as_list()?;
            if columns.len() != n {
                return Err(BridgeError::invalid("hessian must be square"));
            }
            for entry in columns {
                entries.push(interval(entry.as_object()?)?);
            }
        }
        Array2::from_shape_vec((n, n), entries)
            .map(Self)
            .map_err(|error| BridgeError::invalid(error.to_string()))
    }
}

/// Give the host one interval per coordinate and read all returned matrices in order.
pub(super) fn call_interval_hessians(
    callbacks: &Callbacks,
    callback: &CallbackRef,
    coordinates: &[Interval],
) -> designopt_core::Result<Vec<Array2<Interval>>> {
    let matrices: Vec<IntervalMatrix> =
        callbacks.call(callback, vec![coordinates.value()], None)?;
    Ok(matrices.into_iter().map(|matrix| matrix.0).collect())
}

fn bounds(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let matrix = IntervalMatrix::read(args.required("hessian")?)?;
    Ok(hessian_eigenvalue_bounds(matrix.0.view(), optional(args, "dimension")?)?.value())
}

struct Responses(Array2<f64>);

impl FromValue for Responses {
    fn read(value: &Value) -> BridgeResult<Self> {
        if value.as_real_array()?.0.len() == 1 {
            Ok(Self(Array1::read(value)?.insert_axis(Axis(1))))
        } else {
            Ok(Self(Array2::read(value)?))
        }
    }
}

fn estimate(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let callback = args.required("values")?.as_callback()?;
    let lower = Array1::read(args.required("lower")?)?;
    let upper = Array1::read(args.required("upper")?)?;
    let callbacks = Callbacks::new(context);
    let result = estimate_hessian_bounds(
        |points| {
            Ok(callbacks
                .call::<Responses>(callback, vec![points.value()], None)?
                .0)
        },
        lower.view(),
        upper.view(),
    );
    Ok(callbacks.finish(result)?.value())
}

macro_rules! unary {
    ($name:literal, $doc:literal, $operation:expr) => {
        Method {
            name: $name,
            doc: $doc,
            params: &[],
            run: |object, _, _| Ok(($operation)(interval(object)?).value()),
        }
    };
}

macro_rules! binary {
    ($name:literal, $doc:literal, |$left:ident, $right:ident| $operation:expr) => {
        Method {
            name: $name,
            doc: $doc,
            params: const { &[p("other", K::Any)] },
            run: |object, args, _| {
                // Copy each operand separately so the same handle can appear twice.
                let $left = interval(object)?;
                let $right = operand(args)?;
                let result: Interval = $operation;
                Ok(result.value())
            },
        }
    };
}

/// Register interval arithmetic and the two Hessian evidence paths.
pub(super) fn register(registry: &mut Registry) {
    registry.register_class(Class {
        name: "Interval",
        doc: "Closed scalar range. Arithmetic accepts Interval objects and real scalars. A false guarantee propagates. Domain errors and overflow give an unverified range from negative to positive infinity.",
        constructor: Some(Operation {
            name: "Interval",
            family: "point",
            doc: "Supply ordered endpoints. Set bound_rigorous to false for an estimate.",
            params: const {
                &[p("lower", K::Real), p("upper", K::Real), k("bound_rigorous", K::Bool, "true")]
            },
            run: new,
        }),
        getters: &[
            Getter { name: "lower", doc: "Lower endpoint.", get: |object, _| Ok(interval(object)?.lower().value()) },
            Getter { name: "upper", doc: "Upper endpoint.", get: |object, _| Ok(interval(object)?.upper().value()) },
            Getter { name: "bound_rigorous", doc: "True for a guaranteed finite enclosure.", get: |object, _| Ok(interval(object)?.bound_rigorous().value()) },
        ],
        methods: const { &[
            unary!("neg", "Negate the interval.", std::ops::Neg::neg),
            binary!("add", "Add other to this interval.", |x, y| x + y),
            binary!("sub", "Subtract other from this interval.", |x, y| x - y),
            binary!("rsub", "Subtract this interval from other.", |x, y| y - x),
            binary!("mul", "Multiply by other.", |x, y| x * y),
            binary!("div", "Divide this interval by other.", |x, y| x / y),
            binary!("rdiv", "Divide other by this interval.", |x, y| y / x),
            Method {
                name: "pow",
                doc: "Raise to a finite real power. Fractional powers give estimates.",
                params: const { &[p("exponent", K::Real)] },
                run: |object, args, _| Ok(interval(object)?.powf(scalar(args.required("exponent")?)?)?.value()),
            },
            unary!("exp", "Estimate the exponential range.", Interval::exp),
            unary!("log", "Estimate the natural logarithm range.", Interval::log),
            unary!("sin", "Estimate the sine range in radians.", Interval::sin),
            unary!("cos", "Estimate the cosine range in radians.", Interval::cos),
            unary!("tan", "Estimate the tangent range in radians.", Interval::tan),
        ] },
    }).expect("unique Interval class");
    add(
        registry,
        "hessian_eigenvalue_bounds",
        const {
            &[
                p("hessian", K::List),
                k("dimension", K::Optional(&K::UInt), "None"),
            ]
        },
        "Bound eigenvalues from square rows of Interval objects. Return lower, upper and bound_rigorous. Symmetric entries must overlap.",
        bounds,
    );
    add(
        registry,
        "estimate_hessian_bounds",
        const {
            &[
                p("values", K::Callback),
                p("lower", K::RealArray),
                p("upper", K::RealArray),
            ]
        },
        "Call values once with design rows in a finite box. Return one unverified eigenvalue range per response column. A vector denotes one column.",
        estimate,
    );
}
