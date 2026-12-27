//! Expose reference solutions as records and their callable problem data as native objects.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{
    Args, BridgeResult, CallContext, Class, Getter, Method, ObjectCell, ObjectRef, ParamKind as K,
    Registry, Value,
};
use designopt_point::benchmarks::{self, ReferenceMinimum, ResidualBenchmark, ScalarBenchmark};
use ndarray::{Array1, Array2, Axis};

fn reference<T>(case: ReferenceMinimum<T>, problem: impl FnOnce(T) -> Value) -> Value {
    Value::Record(vec![
        ("problem".into(), problem(case.problem)),
        ("design".into(), case.design.value()),
        ("value".into(), case.value.value()),
        (
            "active_set".into(),
            Value::List(case.active_set.iter().map(|name| name.value()).collect()),
        ),
    ])
}

fn scalar(case: ReferenceMinimum<ScalarBenchmark>) -> Value {
    reference(case, |p| {
        Value::Object(ObjectCell::new("ScalarBenchmark", p))
    })
}

object_getter!(scalar_name, ScalarBenchmark, name);
object_getter!(scalar_start, ScalarBenchmark, initial_design);
object_getter!(bounds_get, ScalarBenchmark, bounds);
object_getter!(integer_variables, ScalarBenchmark, integer_variables);
object_getter!(linear_constraints, ScalarBenchmark, linear_constraints);
object_getter!(residual_name, ResidualBenchmark, name);
object_getter!(residual_start, ResidualBenchmark, initial_design);

fn objective(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let x = Array1::read(args.required("point")?)?;
    object.with::<ScalarBenchmark, _>(|p| Ok(p.objective(x.view())?.value()))
}

fn evaluate_constraints(
    object: &ObjectRef,
    args: &Args,
    _: &mut CallContext,
) -> BridgeResult<Value> {
    let x = Array1::read(args.required("point")?)?;
    object.with::<ScalarBenchmark, _>(|p| Ok(p.evaluate_constraints(x.view())?.value()))
}

fn residual_cost(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let x = Array1::read(args.required("point")?)?;
    object.with::<ResidualBenchmark, _>(|p| Ok(p.objective(x.view())?.value()))
}

fn residual(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let x = Array1::read(args.required("point")?)?;
    object.with::<ResidualBenchmark, _>(|p| Ok(p.residual(x.view())?.value()))
}

fn rows(value: &Value) -> BridgeResult<Array2<f64>> {
    if value.as_real_array()?.0.len() == 1 {
        Ok(Array1::read(value)?.insert_axis(Axis(0)))
    } else {
        Array2::read(value)
    }
}

/// Register benchmark constructors, single-design solver methods and matrix functions.
pub(super) fn register(registry: &mut Registry) {
    registry
        .register_class(Class {
            name: "ScalarBenchmark",
            doc: "A scalar problem with bounds and signed constraint residuals.",
            constructor: None,
            getters: &[
                Getter {
                    name: "name",
                    doc: "Problem name.",
                    get: scalar_name,
                },
                Getter {
                    name: "initial_design",
                    doc: "Starting vector.",
                    get: scalar_start,
                },
                Getter {
                    name: "bounds",
                    doc: "PointBounds including unbounded coordinates.",
                    get: bounds_get,
                },
                Getter {
                    name: "integer_variables",
                    doc: "Zero-based integer variable indices.",
                    get: integer_variables,
                },
                Getter {
                    name: "linear_constraints",
                    doc: "Affine coefficients and right sides.",
                    get: linear_constraints,
                },
            ],
            methods: const {
                &[
                    Method {
                        name: "objective",
                        doc: "Scalar cost at one finite point.",
                        params: &[p("point", K::RealArray)],
                        run: objective,
                    },
                    Method {
                        name: "evaluate_constraints",
                        doc: "ConstraintResiduals at one point. Linear rows come first.",
                        params: &[p("point", K::RealArray)],
                        run: evaluate_constraints,
                    },
                ]
            },
        })
        .expect("unique ScalarBenchmark");
    registry
        .register_class(Class {
            name: "ResidualBenchmark",
            doc: "An unconstrained residual problem with a starting vector.",
            constructor: None,
            getters: &[
                Getter {
                    name: "name",
                    doc: "Problem name.",
                    get: residual_name,
                },
                Getter {
                    name: "initial_design",
                    doc: "Starting vector.",
                    get: residual_start,
                },
            ],
            methods: const {
                &[
                    Method {
                        name: "objective",
                        doc: "Half the squared residual norm at one finite point.",
                        params: &[p("point", K::RealArray)],
                        run: residual_cost,
                    },
                    Method {
                        name: "residual",
                        doc: "Residual vector at one finite point.",
                        params: &[p("point", K::RealArray)],
                        run: residual,
                    },
                ]
            },
        })
        .expect("unique ResidualBenchmark");
    add(
        registry,
        "more_garbow_hillstrom",
        const { &[p("number", K::UInt)] },
        "Problem 1 to 35. Return problem (ResidualBenchmark), design, half sum of squares value and active_set.",
        |args, _| {
            Ok(reference(
                benchmarks::more_garbow_hillstrom(args.usize("number")?)?,
                |p| Value::Object(ObjectCell::new("ResidualBenchmark", p)),
            ))
        },
    );
    add(
        registry,
        "hock_schittkowski",
        const { &[p("number", K::UInt)] },
        "Problem 1, 3 to 10, 12, 14, 15, 18, 22, 24, 26, 28 to 30 or 37. Return problem (ScalarBenchmark), design, value and active_set.",
        |args, _| {
            Ok(scalar(benchmarks::hock_schittkowski(
                args.usize("number")?,
            )?))
        },
    );
    add(
        registry,
        "maros_meszaros",
        const { &[p("name", K::Text)] },
        "HS21, HS35 or HS51. Return problem (QuadraticProgram), design, value including offsets and active_set.",
        |args, _| {
            Ok(reference(
                benchmarks::maros_meszaros(args.text("name")?)?,
                |p| p.value(),
            ))
        },
    );
    add(
        registry,
        "mixed_integer_linear",
        &[],
        "Return a linear capacity problem, design, value and active_set.",
        |_, _| Ok(scalar(benchmarks::mixed_integer_linear()?)),
    );
    add(
        registry,
        "mixed_integer_nonlinear",
        &[],
        "Return a mixed-integer quarter disk problem, design, value and active_set.",
        |_, _| Ok(scalar(benchmarks::mixed_integer_nonlinear()?)),
    );
    add(
        registry,
        "minimum_enclosing_ball",
        &[],
        "Return the three-point disk problem, design, radius value and active_set.",
        |_, _| Ok(scalar(benchmarks::minimum_enclosing_ball()?)),
    );
    add(
        registry,
        "lovasz_theta_cycle",
        &[],
        "Return the five-cycle problem, design, negative theta value and active_set.",
        |_, _| Ok(scalar(benchmarks::lovasz_theta_cycle()?)),
    );
    add(
        registry,
        "zdt",
        const { &[p("points", K::RealArray), k("number", K::UInt, "1")] },
        "Two Zitzler-Deb-Thiele objectives per design row for problem 1 to 6. Problem 5 requires 80 bits.",
        |args, _| {
            Ok(benchmarks::zdt(
                rows(args.required("points")?)?.view(),
                optional(args, "number")?.unwrap_or(1),
            )?
            .value())
        },
    );
    add(
        registry,
        "dtlz",
        const {
            &[
                p("points", K::RealArray),
                k("number", K::UInt, "2"),
                k("objectives", K::UInt, "3"),
            ]
        },
        "Deb-Thiele-Laumanns-Zitzler problem 1 to 7. Return one objective row per design in the unit box.",
        |args, _| {
            Ok(benchmarks::dtlz(
                rows(args.required("points")?)?.view(),
                optional(args, "number")?.unwrap_or(2),
                optional(args, "objectives")?.unwrap_or(3),
            )?
            .value())
        },
    );
    add(
        registry,
        "wfg",
        const {
            &[
                p("points", K::RealArray),
                k("number", K::UInt, "4"),
                k("objectives", K::UInt, "3"),
                k("position_variables", K::Optional(&K::UInt), "None"),
            ]
        },
        "Walking Fish Group problem 4 or 5. Return one objective row per design. Coordinate i lies in [0, 2i] counting from one.",
        |args, _| {
            Ok(benchmarks::wfg(
                rows(args.required("points")?)?.view(),
                optional(args, "number")?.unwrap_or(4),
                optional(args, "objectives")?.unwrap_or(3),
                optional(args, "position_variables")?,
            )?
            .value())
        },
    );
    add(
        registry,
        "pareto_reference_front",
        const { &[p("name", K::Text), p("parameters", K::RealArray)] },
        "Return ZDT, DTLZ or WFG reference objectives for position rows. Gaps are invalid. DTLZ5 and DTLZ6 give the zero-cost curve only.",
        |args, _| {
            Ok(benchmarks::pareto_reference_front(
                args.text("name")?,
                rows(args.required("parameters")?)?.view(),
            )?
            .value())
        },
    );
}
