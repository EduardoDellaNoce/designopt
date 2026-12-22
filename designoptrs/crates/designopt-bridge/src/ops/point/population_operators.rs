//! Native standalone fitness, seeded selection, crossover, and mutation utilities.

use super::support::*;
use crate::{Args, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::population;
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Normalize finite minimization objectives and positive-infinity rejections into native fitness weights.
fn normalized(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let objectives = Array1::read(args.required("objectives")?)?;
    Ok(population::normalized_fitness(
        objectives.view(),
        optional(args, "exponent")?.unwrap_or(1.0),
    )?
    .value())
}
/// Return native scaled reciprocal weights for strictly positive finite objectives.
fn inverse(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let objectives = Array1::read(args.required("objectives")?)?;
    Ok(population::inverse_fitness(objectives.view())?.value())
}
/// Draw native distinct zero-based parent pairs from a local ChaCha8 stream.
fn selection(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let fitness = Array1::read(args.required("fitness")?)?;
    let mut rng = ChaCha8Rng::seed_from_u64(optional(args, "seed")?.unwrap_or(0));
    Ok(
        population::roulette_wheel_selection(fitness.view(), optional(args, "pairs")?, &mut rng)?
            .value(),
    )
}
/// Return native complementary convex parent averages from matching finite matrices.
fn arithmetic(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let one = Array2::read(args.required("one")?)?;
    let two = Array2::read(args.required("two")?)?;
    let mut rng = ChaCha8Rng::seed_from_u64(optional(args, "seed")?.unwrap_or(0));
    Ok(population::arithmetic_crossover(one.view(), two.view(), &mut rng)?.value())
}
/// Exchange native paired coordinates with one-half probability from a local seeded stream.
fn exchange(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let one = Array2::read(args.required("one")?)?;
    let two = Array2::read(args.required("two")?)?;
    let mut rng = ChaCha8Rng::seed_from_u64(optional(args, "seed")?.unwrap_or(0));
    Ok(population::variable_exchange_crossover(one.view(), two.view(), &mut rng)?.value())
}
/// Copy the fitter native parent and extrapolate a second child, preserving overflow validation.
fn heuristic(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let one = Array2::read(args.required("one")?)?;
    let two = Array2::read(args.required("two")?)?;
    let fitness_one = Array1::read(args.required("fitness_one")?)?;
    let fitness_two = Array1::read(args.required("fitness_two")?)?;
    let mut rng = ChaCha8Rng::seed_from_u64(optional(args, "seed")?.unwrap_or(0));
    Ok(population::heuristic_crossover(
        one.view(),
        two.view(),
        fitness_one.view(),
        fitness_two.view(),
        &mut rng,
    )?
    .value())
}
/// Apply a shared Laplace displacement to each pair of parent coordinates.
fn laplace(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let one = Array2::read(args.required("one")?)?;
    let two = Array2::read(args.required("two")?)?;
    let mut rng = ChaCha8Rng::seed_from_u64(optional(args, "seed")?.unwrap_or(0));
    let indices = optional::<Vec<usize>>(args, "integer_variables")?.unwrap_or_default();
    let options = population::LaplaceCrossoverOptions {
        location: optional(args, "location")?.unwrap_or(0.0),
        scale: optional(args, "scale")?.unwrap_or(0.15),
        integer_scale: optional(args, "integer_scale")?.unwrap_or(0.35),
    };
    Ok(population::laplace_crossover(
        one.view(),
        two.view(),
        &indices,
        optional(args, "truncate")?.unwrap_or(true),
        &options,
        &mut rng,
    )?
    .value())
}
/// Apply a bounded power step and truncate fractional integer coordinates.
fn power(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let parents = Array2::read(args.required("parents")?)?;
    let bounds = design_box(args.required("bounds")?)?;
    let mut rng = ChaCha8Rng::seed_from_u64(optional(args, "seed")?.unwrap_or(0));
    let indices = optional::<Vec<usize>>(args, "integer_variables")?.unwrap_or_default();
    let options = population::PowerMutationOptions {
        exponent: optional(args, "exponent")?.unwrap_or(10.0),
        integer_exponent: optional(args, "integer_exponent")?.unwrap_or(4.0),
    };
    Ok(population::power_mutation(parents.view(), &bounds, &indices, &options, &mut rng)?.value())
}
/// Replace one native coordinate per parent row with a uniform bounded value.
fn uniform(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let parents = Array2::read(args.required("parents")?)?;
    let bounds = design_box(args.required("bounds")?)?;
    let mut rng = ChaCha8Rng::seed_from_u64(optional(args, "seed")?.unwrap_or(0));
    Ok(population::uniform_mutation(parents.view(), &bounds, &mut rng)?.value())
}
/// Move one native coordinate per parent row to an equiprobable box endpoint.
fn boundary(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let parents = Array2::read(args.required("parents")?)?;
    let bounds = design_box(args.required("bounds")?)?;
    let mut rng = ChaCha8Rng::seed_from_u64(optional(args, "seed")?.unwrap_or(0));
    Ok(population::boundary_mutation(parents.view(), &bounds, &mut rng)?.value())
}

/// Register native operator functions. Randomness stays local and does not change host random state.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "normalized_fitness",
        const { &[p("objectives", K::RealArray), k("exponent", K::Real, "1.0")] },
        "Native normalized minimization fitness in [0,1]. Reject negative/nonfinite exponents. Positive infinity receives zero weight.",
        normalized,
    );
    add(
        registry,
        "inverse_fitness",
        const { &[p("objectives", K::RealArray)] },
        "Native scaled reciprocal fitness for finite strictly positive objectives.",
        inverse,
    );
    add(
        registry,
        "roulette_wheel_selection",
        const {
            &[
                p("fitness", K::RealArray),
                k("pairs", K::Any, "None"),
                k("seed", K::UInt, "0"),
            ]
        },
        "Draw zero-based distinct weighted parent pairs using native ChaCha8 randomness.",
        selection,
    );
    add(
        registry,
        "arithmetic_crossover",
        const {
            &[
                p("one", K::RealArray),
                p("two", K::RealArray),
                k("seed", K::UInt, "0"),
            ]
        },
        "Return two native complementary convex child matrices.",
        arithmetic,
    );
    add(
        registry,
        "variable_exchange_crossover",
        const {
            &[
                p("one", K::RealArray),
                p("two", K::RealArray),
                k("seed", K::UInt, "0"),
            ]
        },
        "Return two native coordinate-exchanged child matrices.",
        exchange,
    );
    add(
        registry,
        "heuristic_crossover",
        const {
            &[
                p("one", K::RealArray),
                p("two", K::RealArray),
                p("fitness_one", K::RealArray),
                p("fitness_two", K::RealArray),
                k("seed", K::UInt, "0"),
            ]
        },
        "Return the fitter parent and a native extrapolated child. Extrapolation can leave parental bounds.",
        heuristic,
    );
    add(
        registry,
        "laplace_crossover",
        const {
            &[
                p("one", K::RealArray),
                p("two", K::RealArray),
                k("seed", K::UInt, "0"),
                k("location", K::Real, "0.0"),
                k("scale", K::Real, "0.15"),
                k("integer_scale", K::Real, "0.35"),
                k("integer_variables", K::Any, "None"),
                k("truncate", K::Bool, "True"),
            ]
        },
        "Shift paired parent rows by a shared Laplace displacement per coordinate. Scales must be finite and positive. Set truncate=False to keep fractional values at the zero-based integer indices for power mutation.",
        laplace,
    );
    add(
        registry,
        "power_mutation",
        const {
            &[
                p("parents", K::RealArray),
                p("bounds", K::Object),
                k("seed", K::UInt, "0"),
                k("exponent", K::Real, "10.0"),
                k("integer_exponent", K::Real, "4.0"),
                k("integer_variables", K::Any, "None"),
            ]
        },
        "Move each coordinate toward a bound by a uniform fraction raised to a positive finite exponent. Choose floor or ceiling with equal probability at fractional zero-based integer coordinates and enforce the bounds.",
        power,
    );
    add(
        registry,
        "uniform_mutation",
        const {
            &[
                p("parents", K::RealArray),
                p("bounds", K::Object),
                k("seed", K::UInt, "0"),
            ]
        },
        "Replace one coordinate per native parent row with a uniform box value.",
        uniform,
    );
    add(
        registry,
        "boundary_mutation",
        const {
            &[
                p("parents", K::RealArray),
                p("bounds", K::Object),
                k("seed", K::UInt, "0"),
            ]
        },
        "Move one coordinate per native parent row to an equiprobable box endpoint.",
        boundary,
    );
}
