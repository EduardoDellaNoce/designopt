//! Expose a symmetric factorization as an owned object for repeated solves.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::{FromValue, ToValue, add, p};
use crate::{
    Args, BridgeResult, CallContext, Class, Getter, Method, ObjectCell, ObjectRef, ParamKind as K,
    Registry, Value,
};
use designopt_point::{BunchKaufmanFactorization, bunch_kaufman, trust_region_secular_equation};
use ndarray::{Array1, Array2};

const CLASS: &str = "BunchKaufmanFactorization";

fn factor(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let matrix = Array2::read(args.required("matrix")?)?;
    Ok(Value::Object(ObjectCell::new(
        CLASS,
        bunch_kaufman(matrix.view())?,
    )))
}

fn solve(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let rhs = args.required("rhs")?;
    object.with::<BunchKaufmanFactorization, _>(|factors| {
        if rhs.as_real_array()?.0.len() == 1 {
            Ok(factors.solve(Array1::read(rhs)?.view())?.value())
        } else {
            Ok(factors.solve_matrix(Array2::read(rhs)?.view())?.value())
        }
    })
}

fn permutation(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<BunchKaufmanFactorization, _>(|factors| {
        let p = factors.permutation();
        Value::index_array(vec![p.len()], p.iter().map(|&i| i as u64).collect())
    })
}

fn lower(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<BunchKaufmanFactorization, _>(|factors| Ok(factors.lower().value()))
}

fn block_diagonal(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<BunchKaufmanFactorization, _>(|factors| Ok(factors.block_diagonal().value()))
}

fn inertia(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<BunchKaufmanFactorization, _>(|factors| {
        let (positive, negative, zero) = factors.inertia();
        Ok(Value::List(vec![
            positive.value(),
            negative.value(),
            zero.value(),
        ]))
    })
}

fn secular(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let step = Array1::read(args.required("step")?)?;
    let lower = Array2::read(args.required("lower_cholesky")?)?;
    Ok(trust_region_secular_equation(step.view(), lower.view(), args.real("radius")?)?.value())
}

pub(super) fn register(registry: &mut Registry) {
    registry.register_class(Class {
        name: CLASS,
        constructor: None,
        doc: "Permuted symmetric factors returned by bunch_kaufman.",
        getters: &[
            Getter { name: "permutation", doc: "Original zero-based indices in elimination order.", get: permutation },
            Getter { name: "lower", doc: "Unit lower triangular factor.", get: lower },
            Getter { name: "block_diagonal", doc: "Symmetric factor with scalar and two-by-two pivots.", get: block_diagonal },
            Getter { name: "inertia", doc: "Positive, negative and zero eigenvalue counts of the computed pivots.", get: inertia },
        ],
        methods: const { &[Method {
            name: "solve",
            doc: "Solve for a finite vector or one right-hand side per column. A zero pivot gives a numerical error.",
            params: const { &[p("rhs", K::RealArray)] },
            run: solve,
        }] },
    }).expect("unique BunchKaufmanFactorization class");
    add(
        registry,
        "bunch_kaufman",
        const { &[p("matrix", K::RealArray)] },
        "Factor a finite nonempty symmetric matrix. Return a BunchKaufmanFactorization object.",
        factor,
    );
    add(
        registry,
        "trust_region_secular_equation",
        const {
            &[
                p("step", K::RealArray),
                p("lower_cholesky", K::RealArray),
                p("radius", K::Real),
            ]
        },
        "Return the reciprocal step norm minus the reciprocal radius and its shift derivative. Supply a finite nonzero step, a lower Cholesky factor and a positive finite radius.",
        secular,
    );
}
