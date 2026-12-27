//! Expose reference geometry and exclusive hypervolume for minimized objective rows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::{FromValue, ToValue, add, k, optional, p};
use crate::{Args, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::multiobjective as native;
use ndarray::{Array1, Array2};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn directions(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(native::reference_directions(
        usize::read(args.required("n_objectives")?)?,
        usize::read(args.required("partitions")?)?,
        optional(args, "inner_partitions")?,
    )?
    .value())
}

fn ideal(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(native::ideal_point(Array2::read(args.required("objectives")?)?.view())?.value())
}

fn nadir(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(native::nadir_estimate(Array2::read(args.required("objectives")?)?.view())?.value())
}

fn normalize(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(
        native::normalize_by_intercepts(Array2::read(args.required("objectives")?)?.view())?
            .value(),
    )
}

fn scores(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(native::achievement_scalarizing_function(
        Array2::read(args.required("objectives")?)?.view(),
        Array1::read(args.required("reference")?)?.view(),
        Array1::read(args.required("weights")?)?.view(),
        optional(args, "augmentation")?.unwrap_or(0.),
    )?
    .value())
}

fn contributions(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let mut rng = optional(args, "rng")?.map(ChaCha8Rng::seed_from_u64);
    Ok(native::hypervolume_contributions(
        Array2::read(args.required("front")?)?.view(),
        Array1::read(args.required("reference")?)?.view(),
        optional(args, "monte_carlo_samples")?,
        rng.as_mut().map(|stream| stream as &mut dyn RngCore),
    )?
    .value())
}

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "reference_directions",
        const {
            &[
                p("n_objectives", K::UInt),
                p("partitions", K::UInt),
                k("inner_partitions", K::Any, "None"),
            ]
        },
        "Return distinct simplex directions for at least two objectives and positive partition counts. The optional second lattice lies halfway toward the center.",
        directions,
    );
    add(
        registry,
        "ideal_point",
        const { &[p("objectives", K::RealArray)] },
        "Return the column minima of a nonempty finite objective matrix.",
        ideal,
    );
    add(
        registry,
        "nadir_estimate",
        const { &[p("objectives", K::RealArray)] },
        "Return the column maxima among the nondominated rows of a nonempty finite objective matrix.",
        nadir,
    );
    add(
        registry,
        "normalize_by_intercepts",
        const { &[p("objectives", K::RealArray)] },
        "Translate finite objective rows by their ideal point and scale by Deb-Jain intercepts. Degenerate fits use front and population ranges.",
        normalize,
    );
    add(
        registry,
        "achievement_scalarizing_function",
        const {
            &[
                p("objectives", K::RealArray),
                p("reference", K::RealArray),
                p("weights", K::RealArray),
                k("augmentation", K::Real, "0.0"),
            ]
        },
        "Score rows by max(d) + augmentation * sum(d) with d = (row - reference) / weights. Divisors must be positive and augmentation nonnegative.",
        scores,
    );
    add(
        registry,
        "hypervolume_contributions",
        const {
            &[
                p("front", K::RealArray),
                p("reference", K::RealArray),
                k("monte_carlo_samples", K::Any, "None"),
                k("rng", K::Any, "None"),
            ]
        },
        "Return exclusive volumes in input order or None outside numerical range. A positive sample count enables estimation with an optional unsigned rng seed. Sampling can miss small contributions.",
        contributions,
    );
}
