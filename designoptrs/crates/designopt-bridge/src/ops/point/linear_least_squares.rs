//! Bind the two active-set linear least-squares fits and their coefficient model.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{
    Args, BridgeResult, CallContext, Class, Getter, Method, ObjectCell, ObjectRef, Operation,
    ParamKind as K, Registry, Value,
};
use designopt_point::linear_least_squares::{
    LinearLeastSquares, LinearLeastSquaresIteration, LinearLeastSquaresOptions,
    LinearLeastSquaresProgressCallback, LinearLeastSquaresResult, bounded_least_squares,
    nonnegative_least_squares,
};
use ndarray::{Array1, Array2, Axis};

const CLASS: &str = "LinearLeastSquares";

option_record!(LinearLeastSquaresOptions, "LinearLeastSquaresOptions" {
    max_iterations, tolerance, history_stride, history_limit
});
evidence_record!(LinearLeastSquaresIteration);
evidence_record!(LinearLeastSquaresResult, model);

impl ToValue for LinearLeastSquares {
    fn value(&self) -> Value {
        Value::Object(ObjectCell::new(CLASS, self.clone()))
    }
}

fn new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let model = LinearLeastSquares::new(
        Array2::read(args.required("matrix")?)?,
        Array1::read(args.required("rhs")?)?,
        bounds(args.required("bounds")?)?,
    )?;
    Ok(Value::Object(ObjectCell::new(CLASS, model)))
}

fn matrix(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<LinearLeastSquares, _>(|model| Ok(model.matrix().value()))
}

fn rhs(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<LinearLeastSquares, _>(|model| Ok(model.rhs().value()))
}

fn model_bounds(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<LinearLeastSquares, _>(|model| Ok(model.bounds().value()))
}

fn objective(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let input = args.required("points")?;
    let points = if input.as_real_array()?.0.len() == 1 {
        Array1::<f64>::read(input)?.insert_axis(Axis(0))
    } else {
        Array2::read(input)?
    };
    object.with::<LinearLeastSquares, _>(|model| Ok(model.objective(points.view())?.value()))
}

/// The bounded signature requires both limits. The nonnegative signature takes neither.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let matrix = Array2::read(args.required("A")?)?;
    let rhs = Array1::read(args.required("b")?)?;
    let settings = options::<LinearLeastSquaresOptions>(args)?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut observer = |step: &LinearLeastSquaresIteration| {
        callbacks.observe(progress.expect("supplied progress"), step.value())
    };
    let observer = progress.map(|_| &mut observer as &mut LinearLeastSquaresProgressCallback<'_>);
    let result = if let Some(lower) = args.get("lower") {
        bounded_least_squares(
            matrix.view(),
            rhs.view(),
            Array1::read(lower)?.view(),
            Array1::read(args.required("upper")?)?.view(),
            &settings,
            observer,
        )
    } else {
        nonnegative_least_squares(matrix.view(), rhs.view(), &settings, observer)
    };
    Ok(callbacks.finish(result)?.value())
}

/// Register the model, both solvers and their common iteration callback.
pub(super) fn register(registry: &mut Registry) {
    registry.register_class(Class {
        name: CLASS,
        doc: "Dense linear residuals with one interval per variable.",
        constructor: Some(Operation {
            name: CLASS, family: "point",
            doc: "Copy a finite matrix, a target per row and PointBounds or DesignBox bounds.",
            params: const { &[p("matrix", K::RealArray), p("rhs", K::RealArray), p("bounds", K::Object)] },
            run: new,
        }),
        getters: &[
            Getter { name: "matrix", doc: "One column per variable.", get: matrix },
            Getter { name: "rhs", doc: "One target per matrix row.", get: rhs },
            Getter { name: "bounds", doc: "Closed intervals as PointBounds.", get: model_bounds },
        ],
        methods: const { &[Method {
            name: "objective",
            doc: "Return half the squared residual norm per design row. A vector gives one row.",
            params: const { &[p("points", K::RealArray)] }, run: objective,
        }] },
    }).expect("unique LinearLeastSquares class");
    add(
        registry,
        "nonnegative_least_squares",
        const {
            &[
                p("A", K::RealArray),
                p("b", K::RealArray),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Fit A x to b for nonnegative x. Options are max_iterations, tolerance, history_stride and history_limit. True from progress(step) stops before the optimality test.",
        solve,
    );
    add(
        registry,
        "bounded_least_squares",
        const {
            &[
                p("A", K::RealArray),
                p("b", K::RealArray),
                p("lower", K::RealArray),
                p("upper", K::RealArray),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Fit A x to b between lower and upper. Equal bounds fix a variable. Outward infinities are allowed. Options and progress follow nonnegative_least_squares.",
        solve,
    );
}
