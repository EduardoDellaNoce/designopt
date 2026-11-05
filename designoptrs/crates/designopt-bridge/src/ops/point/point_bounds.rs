//! Closed point domains. Finite solver points can use outward infinite endpoints.

use super::support::*;
use crate::{
    Args, BridgeResult, CallContext, Class, Getter, Method, ObjectCell, ObjectRef, Operation,
    ParamKind as K, Registry, Value,
};
use designopt_point::PointBounds;
use ndarray::Array1;

/// Validate and own rank-one endpoints. Return an affine native PointBounds object.
fn new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Object(ObjectCell::new(
        "PointBounds",
        PointBounds::new(
            Array1::read(args.required("lower")?)?,
            Array1::read(args.required("upper")?)?,
        )?,
    )))
}

/// Create an unrestricted positive-dimensional domain from an integer coordinate count.
fn unbounded(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Object(ObjectCell::new(
        "PointBounds",
        PointBounds::unbounded(args.usize("dimension")?)?,
    )))
}

/// Copy lower endpoints, including negative infinity, from a checked native domain.
fn lower(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<PointBounds, _>(|bounds| Ok(bounds.lower().value()))
}
/// Copy upper endpoints, including positive infinity, from a checked native domain.
fn upper(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<PointBounds, _>(|bounds| Ok(bounds.upper().value()))
}
/// Return the positive native coordinate count.
fn dimension(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<PointBounds, _>(|bounds| Ok(bounds.dimension().value()))
}
/// Copy nonnegative native widths. Unbounded or overflowing widths remain infinity.
fn lengths(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<PointBounds, _>(|bounds| Ok(bounds.lengths().value()))
}
/// Test a copied rank-one finite point against inclusive native endpoints.
fn contains(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let point = Array1::read(args.required("point")?)?;
    object.with::<PointBounds, _>(|bounds| Ok(bounds.contains(point.view()).value()))
}
/// Project a rank-one vector with the native finite-projection validation.
fn clip(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let point = Array1::read(args.required("point")?)?;
    object.with::<PointBounds, _>(|bounds| Ok(bounds.clip(point.view())?.value()))
}
/// Return the native nonnegative feasible ray limit for matching finite vectors.
fn maximum_step(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let point = Array1::read(args.required("point")?)?;
    let direction = Array1::read(args.required("direction")?)?;
    object.with::<PointBounds, _>(|bounds| {
        Ok(bounds.maximum_step(point.view(), direction.view())?.value())
    })
}

/// Register the real domain constructor, methods, getters, and qualified unbounded factory.
pub(super) fn register(registry: &mut Registry) {
    registry.register_class(Class {
        name: "PointBounds", doc: "Closed ordered endpoints without NaN or inward infinity. Solver designs remain finite.",
        constructor: Some(Operation { name: "PointBounds", family: "point", doc: "Own nonempty matching rank-one endpoints.",
            params: const { &[p("lower", K::RealArray), p("upper", K::RealArray)] }, run: new }),
        getters: &[
            Getter { name: "lower", doc: "Copied lower endpoints.", get: lower },
            Getter { name: "upper", doc: "Copied upper endpoints.", get: upper },
            Getter { name: "dimension", doc: "Positive coordinate count.", get: dimension },
            Getter { name: "lengths", doc: "Nonnegative widths, possibly infinity.", get: lengths },
        ],
        methods: const { &[
            Method { name: "contains", doc: "Test finite inclusive membership.", params: const { &[p("point", K::RealArray)] }, run: contains },
            Method { name: "clip", doc: "Project a point; reject a nonfinite projected result.", params: const { &[p("point", K::RealArray)] }, run: clip },
            Method { name: "maximum_step", doc: "Feasible ray limit, possibly infinity.",
                params: const { &[p("point", K::RealArray), p("direction", K::RealArray)] }, run: maximum_step },
        ] },
    }).expect("unique PointBounds class");
    add(
        registry,
        "PointBounds.unbounded",
        const { &[p("dimension", K::UInt)] },
        "Return an unrestricted positive-dimensional PointBounds object.",
        unbounded,
    );
}
