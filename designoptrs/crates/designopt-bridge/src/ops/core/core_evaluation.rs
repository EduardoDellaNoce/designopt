//! Checked native boxes, deficit records, sample evaluation, classification, and structured grids.

use super::*;
use designopt_core::{GridResponse, SampleEvaluationMode};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Keep checked grid groups and uninterpreted typed metadata. Arrays are independent copies.
#[derive(Clone)]
struct GridState {
    primary: Array2<f64>,
    secondary: Option<Array2<f64>>,
    metadata: Option<Value>,
}

/// Register core data objects and real numerical handlers with the Python argument order.
pub(super) fn register(registry: &mut Registry) {
    add_class(
        registry,
        "DesignBox",
        "Closed finite ordered bounds. Fixed coordinates are valid. Array properties return copies.",
        const {
            &[
                req("lower", ParamKind::RealArray),
                req("upper", ParamKind::RealArray),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "DesignBox",
                DesignBox::new(a1(a.required("lower")?)?, a1(a.required("upper")?)?)?,
            )))
        },
        const {
            &[
                method(
                    "contains",
                    "Return inclusive Boolean membership for finite sample rows.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, _| {
                        o.with::<DesignBox, _>(|s| {
                            Ok(boolean(&s.contains(v2(a.required("samples")?)?)?))
                        })
                    },
                ),
                method(
                    "interpolate",
                    "Map finite unit rows in [0,1] to physical rows. Preserve exact fixed values.",
                    const { &[req("unit_samples", ParamKind::RealArray)] },
                    |o, a, _| {
                        o.with::<DesignBox, _>(|s| {
                            Ok(real(&s.interpolate(v2(a.required("unit_samples")?)?)?))
                        })
                    },
                ),
                method(
                    "unit_coordinates",
                    "Map physical rows to unit rows. Mismatched fixed coordinates give infinity.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, _| {
                        o.with::<DesignBox, _>(|s| {
                            Ok(real(&s.unit_coordinates(v2(a.required("samples")?)?)?))
                        })
                    },
                ),
                method(
                    "classify",
                    "Return [membership, signed face score] for finite sample rows.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, _| {
                        o.with::<DesignBox, _>(|s| {
                            let (labels, scores) = s.classify(v2(a.required("samples")?)?)?;
                            Ok(Value::List(vec![boolean(&labels), real(&scores)]))
                        })
                    },
                ),
                method(
                    "as_array",
                    "Return two rows: lower bounds then upper bounds.",
                    &[],
                    |o, _, _| o.with::<DesignBox, _>(|s| Ok(real(&s.as_array()))),
                ),
                method(
                    "grow",
                    "Move faces by nonnegative rate times domain widths and clip to the domain. Return a new box.",
                    const {
                        &[
                            req("domain", ParamKind::Object),
                            req("rate", ParamKind::Real),
                        ]
                    },
                    |o, a, _| {
                        let domain = native::<DesignBox>(a.required("domain")?)?;
                        o.with::<DesignBox, _>(|s| {
                            Ok(Value::Object(ObjectCell::new(
                                "DesignBox",
                                s.grow(&domain, a.real("rate")?)?,
                            )))
                        })
                    },
                ),
            ]
        },
        const {
            &[
                getter("lower", "Copied finite lower bounds.", |o, _| {
                    o.with::<DesignBox, _>(|s| Ok(real(s.lower())))
                }),
                getter("upper", "Copied finite upper bounds.", |o, _| {
                    o.with::<DesignBox, _>(|s| Ok(real(s.upper())))
                }),
                getter("dimension", "Positive coordinate count.", |o, _| {
                    o.with::<DesignBox, _>(|s| Ok(Value::UInt(s.dimension() as u64)))
                }),
                getter("lengths", "Copied upper-minus-lower vector.", |o, _| {
                    o.with::<DesignBox, _>(|s| Ok(real(&s.lengths())))
                }),
                getter(
                    "volume",
                    "Native product of lengths. Overflow can give infinity.",
                    |o, _| o.with::<DesignBox, _>(|s| Ok(Value::Real(s.volume()))),
                ),
            ]
        },
    );
    add_class(
        registry,
        "DesignEvaluation",
        "Signed deficit matrices. Nonpositive deficits satisfy requirements. NaN is invalid; signed infinity is preserved. metadata (default None) is an evaluator metadata value of one batch: a plain tree of None, scalars, text, lists, records, and arrays, without objects or callbacks. Native workflows keep it unchanged and return it in the metadata getter, in evaluation_metadata of the SSO iteration records (with save_evaluation_metadata), and in the compensation base records.",
        const {
            &[
                req("performance_deficit", ParamKind::RealArray),
                opt("physical_feasibility_deficit", ParamKind::Any, "None"),
                kw("metadata", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let p = a2(a.required("performance_deficit")?)?;
            let f = a
                .optional("physical_feasibility_deficit")
                .map(a2)
                .transpose()?
                .unwrap_or_else(|| Array2::zeros((p.nrows(), 0)));
            let metadata = a
                .get("metadata")
                .map(crate::ops::metadata::from_host)
                .transpose()?
                .flatten();
            Ok(Value::Object(ObjectCell::new(
                "DesignEvaluation",
                DesignEvaluation::new(p, f)?.with_metadata(metadata),
            )))
        },
        &[],
        const {
            &[
                getter(
                    "performance_deficit",
                    "Copied sample-by-requirement performance deficits.",
                    |o, _| o.with::<DesignEvaluation, _>(|s| Ok(real(s.performance_deficit()))),
                ),
                getter(
                    "physical_feasibility_deficit",
                    "Copied physical deficits, including available zero-column groups.",
                    |o, _| {
                        o.with::<DesignEvaluation, _>(|s| {
                            Ok(real(s.physical_feasibility_deficit()))
                        })
                    },
                ),
                getter(
                    "n_samples",
                    "Actual evaluated row count, including zero.",
                    |o, _| o.with::<DesignEvaluation, _>(|s| Ok(Value::UInt(s.n_samples() as u64))),
                ),
                getter(
                    "metadata",
                    "Evaluator metadata of this evaluation: the plain tree that the host attached, the record of a multi-fidelity or compensation evaluator, or None when none was attached.",
                    |o, _| {
                        o.with::<DesignEvaluation, _>(|s| {
                            crate::ops::metadata::to_host(s.metadata())
                        })
                    },
                ),
            ]
        },
    );
    add_op(
        registry,
        "sample_box",
        "Draw count uniform rows with an independent ChaCha8 seed. Fixed coordinates stay exact.",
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
            Ok(real(&designopt_core::sample_box(
                &b,
                a.usize("count")?,
                &mut rng,
            )?))
        },
    );
    add_op(
        registry,
        "score_deficits",
        "Return [feasible, score]. Preserve native weighted margins, positive violations, infinity, and empty-group scores.",
        const {
            &[
                req("deficits", ParamKind::RealArray),
                opt("weights", ParamKind::Any, "None"),
                kw("good_policy", ParamKind::Text, "geometric-mean"),
                kw("bad_policy", ParamKind::Text, "euclidean-norm"),
            ]
        },
        |a, _| {
            let weights = scalar_vector(a.optional("weights"), "weights")?;
            let policy = designopt_core::DeficitScoringPolicy {
                good: {
                    let choice = text_or(a, "good_policy", "geometric-mean")?;
                    designopt_core::GoodScorePolicy::from_name(choice).ok_or_else(|| {
                        BridgeError::invalid("good_policy must be geometric-mean or worst-case")
                    })?
                },
                bad: {
                    let choice = text_or(a, "bad_policy", "euclidean-norm")?;
                    designopt_core::BadScorePolicy::from_name(choice).ok_or_else(|| {
                        BridgeError::invalid("bad_policy must be euclidean-norm or worst-case")
                    })?
                },
            };
            let (labels, scores) = designopt_core::score_deficits_with_policy(
                v2(a.required("deficits")?)?,
                weights.as_ref().map(|v| v.view()),
                &policy,
            )?;
            Ok(Value::List(vec![boolean(&labels), real(&scores)]))
        },
    );
    add_op(
        registry,
        "evaluate_samples",
        "Evaluate finite sample rows synchronously. Vectorized and per_row modes preserve declared trailing output axes.",
        const {
            &[
                req("function", ParamKind::Callback),
                req("samples", ParamKind::RealArray),
                kw("mode", ParamKind::Text, "vectorized"),
                kw("output_shape", ParamKind::Any, "None"),
            ]
        },
        |a, c| {
            let mode = match designopt_core::choice!(
                text_or(a, "mode", "vectorized")?,
                ["vectorized", "per-row"]
            ) {
                Some("vectorized") => SampleEvaluationMode::Vectorized,
                Some("per-row") => SampleEvaluationMode::PerRow,
                _ => return Err(BridgeError::invalid("mode must be vectorized or per_row")),
            };
            let shape = a.optional("output_shape").map(indices).transpose()?;
            let callback = a.callback("function")?;
            let mut function = |points: ndarray::ArrayViewD<'_, f64>| {
                invoke(callback, vec![real(&points)], c, |v| arr(&v))
            };
            Ok(real(&designopt_core::evaluate_samples(
                &mut function,
                v2(a.required("samples")?)?,
                mode,
                shape.as_deref(),
            )?))
        },
    );
    add_op(
        registry,
        "classification_metrics",
        "Aggregate equal-shape Boolean labels. Undefined ratios remain NaN.",
        const {
            &[
                req("expected", ParamKind::BoolArray),
                req("predicted", ParamKind::BoolArray),
            ]
        },
        |a, _| {
            Ok(metrics(designopt_core::classification_metrics(
                bool_view(a.required("expected")?)?,
                bool_view(a.required("predicted")?)?,
            )?))
        },
    );
    add_op(
        registry,
        "classification_evaluation_metrics",
        "Calculate ratios from finite nonnegative weighted counts. Zero denominators remain NaN.",
        const {
            &[
                req("false_positive", ParamKind::Real),
                req("false_negative", ParamKind::Real),
                req("true_positive", ParamKind::Real),
                req("true_negative", ParamKind::Real),
            ]
        },
        |a, _| {
            Ok(metrics(designopt_core::classification_evaluation_metrics(
                a.real("false_positive")?,
                a.real("false_negative")?,
                a.real("true_positive")?,
                a.real("true_negative")?,
            )?))
        },
    );
    add_op(
        registry,
        "confusion_matrix",
        "Return mutually exclusive Boolean masks and actual compared-entry counts.",
        const {
            &[
                req("expected", ParamKind::BoolArray),
                req("predicted", ParamKind::BoolArray),
            ]
        },
        |a, _| {
            let r = designopt_core::confusion_matrix(
                bool_view(a.required("expected")?)?,
                bool_view(a.required("predicted")?)?,
            )?;
            let counts = r.counts();
            Ok(record([
                ("sample_count", Value::UInt(r.sample_count() as u64)),
                ("true_positive", boolean(&r.true_positive)),
                ("true_positive_count", Value::Real(counts.true_positive())),
                ("true_negative", boolean(&r.true_negative)),
                ("true_negative_count", Value::Real(counts.true_negative())),
                ("false_positive", boolean(&r.false_positive)),
                ("false_positive_count", Value::Real(counts.false_positive())),
                ("false_negative", boolean(&r.false_negative)),
                ("false_negative_count", Value::Real(counts.false_negative())),
            ]))
        },
    );
    add_op(
        registry,
        "classification_membership_metrics",
        "Reduce equal-shape Boolean memberships over axis zero. Preserve every remaining test axis and undefined NaN ratio.",
        const {
            &[
                req("false_positive", ParamKind::BoolArray),
                req("false_negative", ParamKind::BoolArray),
                req("true_positive", ParamKind::BoolArray),
                req("true_negative", ParamKind::BoolArray),
            ]
        },
        |a, _| {
            let r = designopt_core::classification_membership_metrics(
                bool_view(a.required("false_positive")?)?,
                bool_view(a.required("false_negative")?)?,
                bool_view(a.required("true_positive")?)?,
                bool_view(a.required("true_negative")?)?,
            )?;
            Ok(record([
                ("accuracy", real(&r.accuracy)),
                ("precision", real(&r.precision)),
                ("recall", real(&r.recall)),
                ("specificity", real(&r.specificity)),
                ("f1_score", real(&r.f1_score)),
                ("balanced_accuracy", real(&r.balanced_accuracy)),
                ("false_positive_rate", real(&r.false_positive_rate)),
                ("false_negative_rate", real(&r.false_negative_rate)),
                ("matthews_correlation", real(&r.matthews_correlation)),
            ]))
        },
    );
    add_class(
        registry,
        "GridResponse",
        "Finite scalar grid response groups and opaque typed metadata.",
        const {
            &[
                req("primary", ParamKind::RealArray),
                opt("secondary", ParamKind::Any, "None"),
                opt("metadata", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let s = GridState {
                primary: a2(a.required("primary")?)?,
                secondary: a.optional("secondary").map(a2).transpose()?,
                metadata: a.optional("metadata").cloned(),
            };
            GridResponse::<Value>::new(s.primary.clone(), s.secondary.clone(), s.metadata.clone())?;
            Ok(Value::Object(ObjectCell::new("GridResponse", s)))
        },
        &[],
        const {
            &[
                getter("primary", "Copied finite primary column.", |o, _| {
                    o.with::<GridState, _>(|s| Ok(real(&s.primary)))
                }),
                getter(
                    "secondary",
                    "Copied secondary column group or None.",
                    |o, _| o.with::<GridState, _>(|s| Ok(maybe(s.secondary.as_ref(), real))),
                ),
                getter("metadata", "Opaque typed metadata or None.", |o, _| {
                    o.with::<GridState, _>(|s| Ok(s.metadata.clone().unwrap_or(Value::None)))
                }),
            ]
        },
    );
    add_op(
        registry,
        "compute_design_space_grid_value",
        "Evaluate one-to-three-coordinate native xy-indexed grids. Return paired arrays, metadata, grid shape, and elapsed seconds.",
        const {
            &[
                req("function", ParamKind::Callback),
                req("bounds", ParamKind::Object),
                req("number_points", ParamKind::Any),
                kw("fixed_variables", ParamKind::Any, "None"),
            ]
        },
        |a, c| {
            let bounds = native::<DesignBox>(a.required("bounds")?)?;
            let counts = indices(a.required("number_points")?)?;
            let fixed = a.optional("fixed_variables").map(a1).transpose()?;
            let mut function = |points: ndarray::ArrayView2<'_, f64>| {
                invoke(
                    a.callback("function").expect("bound callback"),
                    vec![real(&points)],
                    c,
                    |v| {
                        let s = native::<GridState>(&v)?;
                        Ok(GridResponse::new(s.primary, s.secondary, s.metadata)?)
                    },
                )
            };
            let r = designopt_core::compute_design_space_grid_value(
                &mut function,
                &bounds,
                &counts,
                fixed.as_ref().map(|v| v.view()),
            )?;
            Ok(record([
                ("points_evaluated", real(&r.points_evaluated)),
                ("function_values", real(&r.function_values)),
                ("primary_grid", real(&r.primary_grid)),
                (
                    "secondary_function_values",
                    maybe(r.secondary_function_values.as_ref(), real),
                ),
                ("secondary_grid", maybe(r.secondary_grid.as_ref(), real)),
                (
                    "function_metadata",
                    r.function_metadata.unwrap_or(Value::None),
                ),
                ("free_variables", index_list(&r.free_variables)),
                ("grid_shape", index_list(&r.grid_shape)),
                ("elapsed_seconds", Value::Real(r.elapsed_seconds)),
            ]))
        },
    );
}

/// Copy native scalar ratios, including every undefined denominator as NaN.
fn metrics(r: designopt_core::ClassificationMetrics) -> Value {
    record([
        ("accuracy", Value::Real(r.accuracy)),
        ("precision", Value::Real(r.precision)),
        ("recall", Value::Real(r.recall)),
        ("specificity", Value::Real(r.specificity)),
        ("f1_score", Value::Real(r.f1_score)),
        ("balanced_accuracy", Value::Real(r.balanced_accuracy)),
        ("false_positive_rate", Value::Real(r.false_positive_rate)),
        ("false_negative_rate", Value::Real(r.false_negative_rate)),
        ("matthews_correlation", Value::Real(r.matthews_correlation)),
    ])
}
