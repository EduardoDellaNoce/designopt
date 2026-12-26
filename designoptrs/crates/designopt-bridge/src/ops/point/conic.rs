//! Bind the conic coefficient model, its ordered cone blocks and the homogeneous solver.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, Class, Getter, Method, ObjectCell, ObjectRef,
    Operation, ParamKind as K, Registry, Value,
};
use designopt_point::conic_interior_point::{
    ConicInteriorPointIteration, ConicInteriorPointOptions, ConicProgrammingResult,
    solve_conic_program_with_progress,
};
use designopt_point::conic_program::{
    Cone, ConicProgram, NonnegativeCone, PositiveSemidefiniteCone, SecondOrderCone,
};
use ndarray::{Array1, Array2};

const NONNEGATIVE: &str = "NonnegativeCone";
const SECOND_ORDER: &str = "SecondOrderCone";
const SEMIDEFINITE: &str = "PositiveSemidefiniteCone";
const PROGRAM: &str = "ConicProgram";

option_record!(ConicInteriorPointOptions, "ConicInteriorPointOptions" {
    max_iterations, tolerance, step_fraction, history_stride, history_limit, retain_history,
    print_progress
});
evidence_record!(ConicInteriorPointIteration);
evidence_record!(ConicProgrammingResult);

impl ToValue for Cone {
    fn value(&self) -> Value {
        Value::Object(match self {
            Self::Nonnegative(cone) => ObjectCell::new(NONNEGATIVE, *cone),
            Self::SecondOrder(cone) => ObjectCell::new(SECOND_ORDER, *cone),
            Self::PositiveSemidefinite(cone) => ObjectCell::new(SEMIDEFINITE, *cone),
        })
    }
}

fn read_cone(object: &ObjectRef) -> BridgeResult<Cone> {
    match object.class() {
        NONNEGATIVE => object.with::<NonnegativeCone, _>(|cone| Ok((*cone).into())),
        SECOND_ORDER => object.with::<SecondOrderCone, _>(|cone| Ok((*cone).into())),
        SEMIDEFINITE => object.with::<PositiveSemidefiniteCone, _>(|cone| Ok((*cone).into())),
        _ => Err(BridgeError::type_error(
            "cones must contain only conic program blocks",
        )),
    }
}

fn dimension(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(read_cone(object)?.dimension().value())
}

fn pack(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let matrix = Array2::read(args.required("matrix")?)?;
    object.with::<PositiveSemidefiniteCone, _>(|cone| Ok(cone.pack(matrix.view())?.value()))
}

fn unpack(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let vector = Array1::read(args.required("vector")?)?;
    object.with::<PositiveSemidefiniteCone, _>(|cone| Ok(cone.unpack(vector.view())?.value()))
}

fn program(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let cones = args
        .required("cones")?
        .as_list()?
        .iter()
        .map(|value| read_cone(value.as_object()?))
        .collect::<BridgeResult<Vec<_>>>()?;
    let model = ConicProgram::new(
        Array1::read(args.required("c")?)?,
        Array2::read(args.required("A")?)?,
        Array1::read(args.required("b")?)?,
        Array2::read(args.required("G")?)?,
        Array1::read(args.required("h")?)?,
        cones,
    )?;
    Ok(Value::Object(ObjectCell::new(PROGRAM, model)))
}

fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    // Release the object before callbacks so that progress can inspect the original model.
    let program = args
        .required("program")?
        .as_object()?
        .with::<ConicProgram, _>(|model| Ok(model.clone()))?;
    let settings = options::<ConicInteriorPointOptions>(args)?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut observer = |step: &ConicInteriorPointIteration| {
        progress.is_some_and(|host| callbacks.observe(host, step.value()))
    };
    let result = solve_conic_program_with_progress(&program, &settings, &mut observer);
    Ok(callbacks.finish(result)?.value())
}

/// Register the three cone constructors, model and solver.
pub(super) fn register(registry: &mut Registry) {
    const DIMENSION: Getter = Getter {
        name: "dimension",
        doc: "Number of slack entries in this block.",
        get: dimension,
    };
    registry
        .register_class(Class {
            name: NONNEGATIVE,
            doc: "Each slack entry must be nonnegative.",
            constructor: Some(Operation {
                name: NONNEGATIVE,
                family: "point",
                doc: "Create a block with positive dimension.",
                params: const { &[p("dimension", K::UInt)] },
                run: |args, _| {
                    let size = args.required("dimension")?.as_usize()?;
                    Ok(Cone::from(NonnegativeCone::new(size)?).value())
                },
            }),
            getters: &[DIMENSION],
            methods: &[],
        })
        .expect("unique NonnegativeCone class");
    registry
        .register_class(Class {
            name: SECOND_ORDER,
            doc: "The first slack entry must equal or exceed the Euclidean norm of the others.",
            constructor: Some(Operation {
                name: SECOND_ORDER,
                family: "point",
                doc: "Create a block with at least two entries.",
                params: const { &[p("dimension", K::UInt)] },
                run: |args, _| {
                    let size = args.required("dimension")?.as_usize()?;
                    Ok(Cone::from(SecondOrderCone::new(size)?).value())
                },
            }),
            getters: &[DIMENSION],
            methods: &[],
        })
        .expect("unique SecondOrderCone class");
    registry.register_class(Class {
        name: SEMIDEFINITE,
        doc: "The packed slack matrix must have only nonnegative eigenvalues.",
        constructor: Some(Operation {
            name: SEMIDEFINITE,
            family: "point",
            doc: "Supply the positive order of the square matrix.",
            params: const { &[p("order", K::UInt)] },
            run: |args, _| {
                let order = args.required("order")?.as_usize()?;
                Ok(Cone::from(PositiveSemidefiniteCone::new(order)?).value())
            },
        }),
        getters: &[DIMENSION, Getter {
            name: "order",
            doc: "Number of matrix rows.",
            get: |object, _| {
                object.with::<PositiveSemidefiniteCone, _>(|cone| Ok(cone.order().value()))
            },
        }],
        methods: const { &[
            Method {
                name: "pack",
                doc: "Pack upper rows of a symmetric matrix. Scale off-diagonals by sqrt(2).",
                params: const { &[p("matrix", K::RealArray)] }, run: pack,
            },
            Method {
                name: "unpack", doc: "Recover the symmetric matrix from a packed vector.",
                params: const { &[p("vector", K::RealArray)] }, run: unpack,
            },
        ] },
    }).expect("unique PositiveSemidefiniteCone class");
    registry.register_class(Class {
        name: PROGRAM,
        doc: "Minimize c dot x with A x = b and h - G x in the product of cones.",
        constructor: Some(Operation {
            name: PROGRAM,
            family: "point",
            doc: "Supply finite arrays and ordered cones. Use zero rows for absent constraints.",
            params: const { &[
                p("c", K::RealArray), p("A", K::RealArray), p("b", K::RealArray),
                p("G", K::RealArray), p("h", K::RealArray), p("cones", K::List),
            ] },
            run: program,
        }),
        getters: &[
            Getter {
                name: "c", doc: "Linear objective coefficients.",
                get: |o, _| o.with::<ConicProgram, _>(|p| Ok(p.c().value())),
            },
            Getter {
                name: "A", doc: "Equality matrix.",
                get: |o, _| o.with::<ConicProgram, _>(|p| Ok(p.a().value())),
            },
            Getter {
                name: "b", doc: "Equality right-hand sides.",
                get: |o, _| o.with::<ConicProgram, _>(|p| Ok(p.b().value())),
            },
            Getter {
                name: "G", doc: "Cone coefficient matrix.",
                get: |o, _| o.with::<ConicProgram, _>(|p| Ok(p.g().value())),
            },
            Getter {
                name: "h", doc: "Cone right-hand sides.",
                get: |o, _| o.with::<ConicProgram, _>(|p| Ok(p.h().value())),
            },
            Getter {
                name: "cones", doc: "Cone blocks in row order.",
                get: |o, _| o.with::<ConicProgram, _>(|p| {
                    Ok(Value::List(p.cones().iter().map(ToValue::value).collect()))
                }),
            },
        ],
        methods: &[],
    }).expect("unique ConicProgram class");
    add(
        registry,
        "solve_conic_program",
        const {
            &[
                p("program", K::Object),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Solve a conic program. Only a verified gap gives success. True from progress(step) requests a stop even without retained history.",
        solve,
    );
}
