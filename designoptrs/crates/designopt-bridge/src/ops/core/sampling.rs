//! Native box designs and budgeted rejection sampling.

use super::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const SEQUENCE_PARAMETERS: &[Param] = &[
    req("design_box", ParamKind::Object),
    req("n_sample", ParamKind::UInt),
    kw("start_index", ParamKind::UInt, "0"),
    kw("scramble", ParamKind::Bool, "false"),
    kw("seed", ParamKind::UInt, "0"),
];

/// Read the same block controls for both sequences without narrowing the start index.
fn sequence_options(args: &Args) -> BridgeResult<designopt_core::LowDiscrepancyOptions> {
    Ok(designopt_core::LowDiscrepancyOptions {
        start_index: args.get("start_index").map_or(Ok(0), Value::as_uint)?,
        scramble: bool_or(args, "scramble", false)?,
    })
}

/// Register basic samplers. Each seed owns a local stream; callbacks return strict Boolean vectors.
pub(super) fn register(registry: &mut Registry) {
    add_op(
        registry,
        "halton_sample",
        "Return consecutive Halton rows in a box. Only free coordinates receive prime bases. Repeat the seed and advance start_index to extend a scrambled design.",
        SEQUENCE_PARAMETERS,
        |a, _| {
            Ok(real(&designopt_core::halton_sample(
                &native::<DesignBox>(a.required("design_box")?)?,
                a.usize("n_sample")?,
                &mut ChaCha8Rng::seed_from_u64(seed(a)?),
                &sequence_options(a)?,
            )?))
        },
    );
    add_op(
        registry,
        "sobol_sample",
        "Return consecutive Sobol rows in Gray code order for up to 21201 free coordinates. Repeat the seed and advance start_index to extend a scrambled design.",
        SEQUENCE_PARAMETERS,
        |a, _| {
            Ok(real(&designopt_core::sobol_sample(
                &native::<DesignBox>(a.required("design_box")?)?,
                a.usize("n_sample")?,
                &mut ChaCha8Rng::seed_from_u64(seed(a)?),
                &sequence_options(a)?,
            )?))
        },
    );
    add_op(
        registry,
        "sample_latin_hypercube",
        "Draw native randomized Latin rows. Each free coordinate visits every stratum once. No maximin refinement runs; fixed coordinates remain exact.",
        const {
            &[
                req("bounds", ParamKind::Object),
                req("count", ParamKind::UInt),
                kw("seed", ParamKind::UInt, "0"),
            ]
        },
        |a, _| {
            let b = native::<DesignBox>(a.required("bounds")?)?;
            let mut rng = ChaCha8Rng::seed_from_u64(seed(a)?);
            Ok(real(&designopt_core::sample_latin_hypercube(
                &b,
                a.usize("count")?,
                &mut rng,
            )?))
        },
    );
    add_op(
        registry,
        "sample_full_factorial",
        "Return every native coordinate-level combination. First coordinate changes fastest. One level uses midpoints; condensed levels exclude endpoints.",
        const {
            &[
                req("bounds", ParamKind::Object),
                req("levels", ParamKind::UInt),
                kw("condensed", ParamKind::Bool, "false"),
            ]
        },
        |a, _| {
            Ok(real(&designopt_core::sample_full_factorial(
                &native::<DesignBox>(a.required("bounds")?)?,
                a.usize("levels")?,
                bool_or(a, "condensed", false)?,
            )?))
        },
    );
    add_op(
        registry,
        "sample_rejection",
        "Draw native uniform proposals and retain Boolean-accepted rows. Return the exact sample count, proposal/batch counts, time, and optional proposal history. Exhausted limits raise errors.",
        const {
            &[
                req("bounds", ParamKind::Object),
                req("count", ParamKind::UInt),
                req("criterion", ParamKind::Callback),
                kw("seed", ParamKind::UInt, "0"),
                kw("max_iterations", ParamKind::UInt, "1000"),
                kw("max_proposals", ParamKind::UInt, "none"),
                kw("retain_history", ParamKind::Bool, "false"),
            ]
        },
        |a, c| {
            let o = designopt_core::BoxRegionSamplingOptions {
                max_iterations: size_or(a, "max_iterations", 1000)?,
                max_proposals: a
                    .optional("max_proposals")
                    .map(Value::as_usize)
                    .transpose()?,
                adaptive_batch_size: false,
                retain_history: bool_or(a, "retain_history", false)?,
            };
            let mut rng = ChaCha8Rng::seed_from_u64(seed(a)?);
            let mut criterion = |x: ndarray::ArrayView2<'_, f64>| {
                invoke(
                    a.callback("criterion").expect("bound callback"),
                    vec![real(&x)],
                    c,
                    |v| b1(&v),
                )
            };
            evidence(
                &designopt_core::sample_box_region(
                    &native::<DesignBox>(a.required("bounds")?)?,
                    a.usize("count")?,
                    &mut rng,
                    Some(&mut criterion),
                    &designopt_core::BoxSamplingMethod::Uniform,
                    &o,
                )?
                .sampling,
            )
        },
    );
}
