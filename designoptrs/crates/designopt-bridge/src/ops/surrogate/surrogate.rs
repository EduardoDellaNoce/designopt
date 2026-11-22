//! Mutable native model objects and detached prediction values.

use super::*;

/// Shared failure latch of one surrogate object's host callbacks.
type Session = Rc<RefCell<FailureLatch>>;

/// Wrap a host covariance `[left, right, length_scales] -> matrix` as a native covariance callback.
fn host_covariance(
    callback: CallbackRef,
    session: Session,
) -> impl Fn(
    ArrayView2<'_, f64>,
    ArrayView2<'_, f64>,
    ArrayView1<'_, f64>,
) -> designopt_core::Result<Array2<f64>>
+ 'static {
    move |left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>, scales: ArrayView1<'_, f64>| {
        let latch = session.borrow().clone();
        host_result(
            &latch,
            invoke_host(
                &callback,
                &latch,
                vec![left.to_value(), right.to_value(), scales.to_value()],
                None,
            )
            .and_then(owned_matrix),
        )
    }
}

/// Wrap a host trend `[samples] -> basis matrix` as a native trend callback.
fn host_trend(
    callback: CallbackRef,
    session: Session,
) -> impl Fn(ArrayView2<'_, f64>) -> designopt_core::Result<Array2<f64>> + 'static {
    move |samples: ArrayView2<'_, f64>| {
        let latch = session.borrow().clone();
        host_result(
            &latch,
            invoke_host(&callback, &latch, vec![samples.to_value()], None).and_then(owned_matrix),
        )
    }
}

/// Return a Gaussian candidate list of the options record when one of its entries is a host callback.
///
/// Input: the constructor options and the key `kernel_candidates` or `basis_candidates`. Output: the
/// list entries, or None when the key is absent, None, or holds built-in names only (the options
/// reader then sets the native list).
fn callback_candidates<'a>(
    options: Option<&'a Value>,
    key: &str,
) -> BridgeResult<Option<&'a [Value]>> {
    let Some(list) = options.map(|value| value.field(key)).transpose()?.flatten() else {
        return Ok(None);
    };
    if matches!(list, Value::None) {
        return Ok(None);
    }
    let entries = list.as_list()?;
    Ok(entries
        .iter()
        .any(|entry| matches!(entry, Value::Callback(_)))
        .then_some(entries))
}

/// Construct one native family and install explicit covariance, trend, or nonlinear callbacks.
///
/// `kernel_candidates` and `basis_candidates` of the gaussian-process options may mix built-in names
/// with host callbacks; callback entry `k` gets the name `python_covariance_<k>` or `python_trend_<k>`
/// (its list position). A fixed `covariance` or `trend` together with a callback list of its axis fails.
fn new(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let kind = args
        .get("kind")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("linear");
    let mut family = construct::construct(kind, args.optional("options"))?;
    let session = Rc::new(RefCell::new(context.failure_latch.clone()));
    let covariance = callback(args, "covariance")?;
    let trend = callback(args, "trend")?;
    let kernel_list = callback_candidates(args.optional("options"), "kernel_candidates")?;
    let basis_list = callback_candidates(args.optional("options"), "basis_candidates")?;
    if (covariance.is_some() && kernel_list.is_some()) || (trend.is_some() && basis_list.is_some())
    {
        return Err(BridgeError::invalid(
            "a fixed covariance or trend replaces a callback candidate list of its axis; supply one",
        ));
    }
    if let NativeFamily::Gaussian(model) = &mut family {
        if let Some(entries) = kernel_list {
            let candidates = entries
                .iter()
                .enumerate()
                .map(|(k, entry)| match entry {
                    Value::Callback(callback) => Ok(GaussianKernelCandidate::callback(
                        format!("python_covariance_{k}"),
                        host_covariance(callback.clone(), session.clone()),
                    )),
                    _ => Ok(GaussianKernelCandidate::Builtin(gaussian_options::kernel(
                        entry,
                    )?)),
                })
                .collect::<BridgeResult<Vec<_>>>()?;
            **model = (**model).clone().with_kernel_candidates(candidates)?;
        }
        if let Some(entries) = basis_list {
            let candidates = entries
                .iter()
                .enumerate()
                .map(|(k, entry)| match entry {
                    Value::Callback(callback) => Ok(GaussianBasisCandidate::callback(
                        format!("python_trend_{k}"),
                        host_trend(callback.clone(), session.clone()),
                    )),
                    _ => Ok(GaussianBasisCandidate::Builtin(gaussian_options::basis(
                        entry,
                    )?)),
                })
                .collect::<BridgeResult<Vec<_>>>()?;
            **model = (**model).clone().with_basis_candidates(candidates)?;
        }
    }
    if covariance.is_some() || trend.is_some() {
        let NativeFamily::Gaussian(model) = &mut family else {
            return Err(BridgeError::invalid(
                "covariance and trend require gaussian-process",
            ));
        };
        if let Some(callback) = covariance {
            **model = (**model).clone().with_covariance(
                "python_covariance",
                host_covariance(callback, session.clone()),
            )?;
        }
        if let Some(callback) = trend {
            **model = (**model)
                .clone()
                .with_trend("python_trend", host_trend(callback, session.clone()))?;
        }
    }
    let response = callback(args, "response")?;
    let jacobian = callback(args, "jacobian")?;
    if response.is_some() || jacobian.is_some() {
        let NativeFamily::Nonlinear(model) = &mut family else {
            return Err(BridgeError::invalid(
                "response and jacobian require nonlinear",
            ));
        };
        let callback =
            response.ok_or_else(|| BridgeError::invalid("jacobian requires response"))?;
        let response_session = session.clone();
        let response: NonlinearResponse = Rc::new(move |parameters, samples| {
            let latch = response_session.borrow().clone();
            host_result(
                &latch,
                invoke_host(
                    &callback,
                    &latch,
                    vec![parameters.to_value(), samples.to_value()],
                    None,
                )
                .and_then(|v| vector(&v)),
            )
        });
        let jacobian: Option<NonlinearJacobian> = jacobian.map(|callback| {
            let session = session.clone();
            Rc::new(
                move |parameters: ArrayView1<'_, f64>, samples: ArrayView2<'_, f64>| {
                    let latch = session.borrow().clone();
                    host_result(
                        &latch,
                        invoke_host(
                            &callback,
                            &latch,
                            vec![parameters.to_value(), samples.to_value()],
                            None,
                        )
                        .and_then(|v| matrix(&v)),
                    )
                },
            ) as NonlinearJacobian
        });
        *model = NonlinearSurrogate::with_response(model.options.clone(), response, jacobian)?;
    }
    Ok(Value::Object(ObjectCell::new(
        "Surrogate",
        NativeModelState::Native {
            family: Box::new(family),
            session,
        },
    )))
}

/// Fit paired sample-major matrices under the checked object lock. Failed fits preserve native accepted state.
pub(super) fn fit(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let x = matrix(args.required("samples")?)?;
    let y = matrix(args.required("measures")?)?;
    let weights = optional_vector(args.optional("weights"))?;
    object.with_mut::<NativeModelState, _>(|state| {
        let _call = state.scoped_latch(&context.failure_latch);
        state.fit_weighted(x.view(), y.view(), weights.as_ref().map(|v| v.view()))?;
        Ok(Value::None)
    })
}

/// Append paired observations and refit with optional weights for all retained and raw new rows.
pub(super) fn update(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let x = matrix(args.required("samples")?)?;
    let y = matrix(args.required("measures")?)?;
    let weights = optional_vector(args.optional("combined_weights"))?;
    object.with_mut::<NativeModelState, _>(|state| {
        let _call = state.scoped_latch(&context.failure_latch);
        match weights {
            Some(weights) => state.update_weighted(x.view(), y.view(), weights.view())?,
            None => state.update(x.view(), y.view())?,
        }
        Ok(Value::None)
    })
}

/// Predict finite rows. Latent and selected-output requests preserve the native ordering rules.
/// Inputs: query rows, `latent` (default false) for the latent convention, optional output indices, and
/// `uncertainty` (default true). Output: a Prediction with one column per requested output.
/// A selection conditions only the requested outputs when the model supports it.
/// `uncertainty=false` returns means without deviations and skips the deviation work when the model supports it.
/// Such a request does not raise deviation errors and does not call deviation-only callbacks.
pub(super) fn predict(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let latent = defaulted(args, "latent", false)?;
    let uncertainty = defaulted(args, "uncertainty", true)?;
    let outputs = args
        .optional("outputs")
        .map(checked_extract::<Vec<usize>>)
        .transpose()?;
    with_prediction_model(object, context, |model| {
        let x = samples.view();
        let result = match (uncertainty, latent, &outputs) {
            (true, true, Some(indices)) => model.predict_latent_selected(x, indices)?,
            (true, true, None) => model.predict_latent(x)?,
            (true, false, Some(indices)) => model.predict_selected(x, indices)?,
            (true, false, None) => model.predict(x)?,
            (false, true, Some(indices)) => {
                Prediction::new(model.predict_latent_mean_selected(x, indices)?, None, None)?
            }
            // A model that declares equal latent and ordinary means can skip the latent deviations.
            (false, true, None) => {
                let mean = if model.latent_mean_equals_mean() {
                    model.predict_mean(x)?
                } else {
                    model.predict_latent(x)?.mean
                };
                Prediction::new(mean, None, None)?
            }
            (false, false, Some(indices)) => {
                Prediction::new(model.predict_mean_selected(x, indices)?, None, None)?
            }
            (false, false, None) => Prediction::new(model.predict_mean(x)?, None, None)?,
        };
        Ok(prediction_object(result))
    })
}

/// Fit a direct quadratic residual matrix through the public linear-only method.
fn fit_generalized(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let x = matrix(args.required("samples")?)?;
    let y = matrix(args.required("measures")?)?;
    let w = matrix(args.required("weight_matrix")?)?;
    object.with_mut::<NativeModelState, _>(|state| {
        let _call = state.scoped_latch(&context.failure_latch);
        let NativeModelState::Native { family, .. } = state else {
            return Err(BridgeError::invalid(
                "generalized least squares requires kind=linear",
            ));
        };
        let NativeFamily::Linear(model) = family.as_mut() else {
            return Err(BridgeError::invalid(
                "generalized least squares requires kind=linear",
            ));
        };
        model.fit_generalized(x.view(), y.view(), w.view())?;
        Ok(Value::None)
    })
}

/// Copy retained training observations and the native raw-row filtering evidence.
pub(super) fn training_record(data: Option<&TrainingData>) -> BridgeResult<Value> {
    let Some(data) = data else {
        return Ok(Value::None);
    };
    let mut result = Record::new();
    result.set_item("samples", &data.samples)?;
    result.set_item("measures", &data.measures)?;
    result.set_item("sample_weights", &data.sample_weights)?;
    result.set_item("accepted_rows", &data.accepted_rows)?;
    result.set_item("discarded_rows", data.discarded_rows)?;
    Ok(result.finish())
}

/// Borrow training data under the object lock and return a detached record.
fn training_data(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<NativeModelState, _>(|state| training_record(state.training_data()))
}

/// Return the configured native family name without fitting or probing it.
pub(super) fn family_kind(family: &NativeFamily) -> &'static str {
    match family {
        NativeFamily::Linear(_) => "linear",
        NativeFamily::Polynomial(_) => "polynomial",
        NativeFamily::Gaussian(_) => "gaussian-process",
        NativeFamily::Radial(_) => "radial-basis",
        NativeFamily::Kernel(_) => "kernel-ridge",
        NativeFamily::SupportVector(_) => "support-vector-regression",
        NativeFamily::Tree(_) => "regression-tree",
        NativeFamily::Ensemble(_) => "ensemble-tree",
        NativeFamily::Neural(_) => "neural-network",
        NativeFamily::Nonlinear(_) => "nonlinear",
        NativeFamily::Stepwise(_) => "stepwise-linear",
        NativeFamily::RandomFeature(_) => "random-feature-kernel",
        NativeFamily::Factory(_) => "regression-factory",
    }
}

/// Return the native model's family name, or the explicit callback protocol name.
fn kind(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<NativeModelState, _>(|state| {
        Ok(match state {
            NativeModelState::Native { family, .. } => family_kind(family).to_value(),
            NativeModelState::Callback(_) => "callback".to_value(),
        })
    })
}

/// Convert available native family diagnostics without inventing counters or changing termination names.
fn diagnostics(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<NativeModelState, _>(|state| {
        let NativeModelState::Native { family, .. } = state else {
            return Ok(Value::None);
        };
        let mut item = Record::new();
        match family.as_ref() {
            NativeFamily::Linear(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(Value::None);
                };
                item.set_item("accepted_rows", record.accepted_rows)?;
                item.set_item("discarded_rows", record.discarded_rows)?;
                item.set_item("basis_terms", record.basis_terms)?;
                item.set_item("rank", record.rank)?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
            }
            NativeFamily::Polynomial(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(Value::None);
                };
                item.set_item("accepted_rows", record.accepted_rows)?;
                item.set_item("discarded_rows", record.discarded_rows)?;
                item.set_item("basis_terms", record.basis_terms)?;
                item.set_item("rank", record.rank)?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
            }
            NativeFamily::Radial(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(Value::None);
                };
                item.set_item("accepted_rows", record.accepted_rows)?;
                item.set_item("discarded_rows", record.discarded_rows)?;
                item.set_item("system_rank", record.system_rank)?;
                item.set_item("system_size", record.system_size)?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
            }
            NativeFamily::Gaussian(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(Value::None);
                };
                item.update(super::gaussian_optimizer::fit_diagnostics(record)?.into_value())?;
            }
            NativeFamily::Kernel(model) => {
                let Some(rank) = model.numerical_rank else {
                    return Ok(Value::None);
                };
                item.set_item("numerical_rank", rank)?;
            }
            NativeFamily::Tree(model) => {
                if model.training_data().is_none() {
                    return Ok(Value::None);
                }
                item.set_item("node_counts", &model.node_counts)?;
            }
            NativeFamily::Ensemble(model) => {
                if model.training_data().is_none() {
                    return Ok(Value::None);
                }
                item.set_item("trees_per_output", model.options.trees)?;
            }
            NativeFamily::SupportVector(model) => {
                if model.training_data().is_none() {
                    return Ok(Value::None);
                }
                item.set_item("outputs", evidence(&model.diagnostics)?)?;
            }
            NativeFamily::Neural(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(Value::None);
                };
                item.update(evidence(record)?)?;
            }
            NativeFamily::Nonlinear(model) => {
                if model.training_data().is_none() {
                    return Ok(Value::None);
                }
                item.set_item("outputs", evidence(&model.diagnostics)?)?;
                item.set_item("elapsed_seconds", model.elapsed_seconds)?;
            }
            NativeFamily::Stepwise(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(Value::None);
                };
                item.update(evidence(record)?)?;
            }
            NativeFamily::RandomFeature(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(Value::None);
                };
                item.set_item("accepted_rows", record.accepted_rows)?;
                item.set_item("discarded_rows", record.discarded_rows)?;
                item.set_item("positive_weight_rows", record.positive_weight_rows)?;
                item.set_item("n_components", record.n_components)?;
                item.set_item("center", &record.center)?;
                item.set_item("scale", &record.scale)?;
                item.set_item("outputs", evidence(&record.outputs)?)?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
            }
            NativeFamily::Factory(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(Value::None);
                };
                item.update(evidence(record)?)?;
            }
        }
        item.set_item("kind", family_kind(family))?;
        Ok(item.finish())
    })
}

macro_rules! native_getter {
    ($name:ident, $family:pat => $value:expr) => {
        /// Copy the named fitted evidence. Unavailable families or unfitted state return None.
        fn $name(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
            object.with::<NativeModelState, _>(|state| {
                let NativeModelState::Native { family, .. } = state else {
                    return Ok(Value::None);
                };
                match family.as_ref() {
                    $family => Ok(($value).to_value()),
                    _ => Ok(Value::None),
                }
            })
        }
    };
}
native_getter!(coefficients, NativeFamily::Linear(model) => model.coefficients().map(ToValue::to_value));
native_getter!(exponents, NativeFamily::Polynomial(model) => model.exponents().map(ToValue::to_value));
native_getter!(fitted_length_scales, NativeFamily::Gaussian(model) => model.fitted_length_scales());
native_getter!(fitted_signal_standard_deviation, NativeFamily::Gaussian(model) => model.fitted_signal_standard_deviation());
native_getter!(fitted_noise_standard_deviation, NativeFamily::Gaussian(model) => model.fitted_noise_standard_deviation());
native_getter!(fitted_noise_standard_deviation_lower_bound, NativeFamily::Gaussian(model) => model.fitted_noise_standard_deviation_lower_bound());
native_getter!(fitted_rational_quadratic_alpha, NativeFamily::Gaussian(model) => model.fitted_rational_quadratic_alpha());
native_getter!(fitted_log_marginal_likelihood, NativeFamily::Gaussian(model) => model.fitted_log_marginal_likelihood());

/// Copy Gaussian provenance. Configured and fitted component choices remain separate.
fn provenance(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<NativeModelState, _>(|state| {
        let NativeModelState::Native { family, .. } = state else {
            return Ok(Value::None);
        };
        let NativeFamily::Gaussian(model) = family.as_ref() else {
            return Ok(Value::None);
        };
        Ok(Value::Record(vec![
            (
                "configured".into(),
                evidence(&model.configured_provenance())?,
            ),
            (
                "fitted".into(),
                model
                    .fitted_provenance()
                    .map(|v| evidence(&v))
                    .transpose()?
                    .to_value(),
            ),
        ]))
    })
}

macro_rules! stepwise_getter {
    ($name:ident, $model:ident, $output:ident => $value:expr) => {
        /// Copy each fitted output's ordered stepwise evidence. Unavailable state remains None.
        fn $name(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
            object.with::<NativeModelState, _>(|state| {
                let NativeModelState::Native { family, .. } = state else {
                    return Ok(Value::None);
                };
                let NativeFamily::Stepwise($model) = family.as_ref() else {
                    return Ok(Value::None);
                };
                let Some(data) = $model.training_data() else {
                    return Ok(Value::None);
                };
                Ok(Value::List(
                    (0..data.measures.ncols())
                        .map(|$output| ($value).to_value())
                        .collect(),
                ))
            })
        }
    };
}
stepwise_getter!(selected_terms, model, output => model.selected_terms(output).unwrap_or(&[]));
stepwise_getter!(term_names, model, output => model.term_names(output).unwrap_or_default());
stepwise_getter!(term_coefficients, model, output => model.coefficients(output).expect("fitted stepwise output has coefficients"));

pub(super) const MODEL_METHODS: &[Method] = &[
    Method {
        name: "fit",
        doc: "Fit sample-major paired matrices with optional nonnegative observation weights.",
        params: &[
            required("samples", ParamKind::RealArray),
            required("measures", ParamKind::RealArray),
            keyword(
                "weights",
                ParamKind::Optional(&ParamKind::RealArray),
                "None",
            ),
        ],
        run: fit,
    },
    Method {
        name: "update",
        doc: "Append paired observations and refit transactionally. Weights cover retained then raw new rows.",
        params: &[
            required("samples", ParamKind::RealArray),
            required("measures", ParamKind::RealArray),
            keyword(
                "combined_weights",
                ParamKind::Optional(&ParamKind::RealArray),
                "None",
            ),
        ],
        run: update,
    },
    Method {
        name: "predict",
        doc: "Predict finite query rows. Optional outputs are strict zero-based integer indices. uncertainty=False returns means only and skips deviation work where the model supports it.",
        params: &[
            required("samples", ParamKind::RealArray),
            keyword("latent", ParamKind::Bool, "false"),
            keyword("outputs", ParamKind::Optional(&ParamKind::Any), "None"),
            keyword("uncertainty", ParamKind::Bool, "true"),
        ],
        run: predict,
    },
];
pub(super) const CALLBACK_GETTERS: &[Getter] = &[
    Getter {
        name: "training_data",
        doc: "Detached accepted observations and actual filtering evidence, or None.",
        get: training_data,
    },
    Getter {
        name: "n_predictors",
        doc: "Explicit predictor count or None.",
        get: n_predictors,
    },
];

/// Return callback predictor evidence without guessing degrees of freedom.
fn n_predictors(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<NativeModelState, _>(|state| Ok(state.n_predictors().to_value()))
}

/// Construct a checked immutable Prediction from finite sample-major means and optional aligned deviations.
fn prediction_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let value = Value::Record(vec![
        ("mean".into(), args.required("mean")?.clone()),
        (
            "standard_deviation".into(),
            args.get("standard_deviation")
                .cloned()
                .unwrap_or(Value::None),
        ),
        (
            "uncertainty_kind".into(),
            args.get("uncertainty_kind").cloned().unwrap_or(Value::None),
        ),
    ]);
    Ok(prediction_object(prediction_value(&value)?))
}

/// Copy selected output columns, including repetitions and an empty selection.
fn prediction_select(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let indices: Vec<usize> = checked_extract(args.required("indices")?)?;
    object.with::<Prediction, _>(|prediction| Ok(prediction_object(prediction.select(&indices)?)))
}

/// Copy prediction mean rows.
fn mean(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<Prediction, _>(|p| Ok(p.mean.to_value()))
}
/// Copy available prediction deviations. Missing uncertainty stays None.
fn standard_deviation(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<Prediction, _>(|p| Ok(p.standard_deviation.to_value()))
}
/// Return the exact available uncertainty convention.
fn uncertainty_kind(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<Prediction, _>(|p| {
        Ok(p.uncertainty_kind
            .map(|k| match k {
                UncertaintyKind::Latent => "latent",
                UncertaintyKind::Response => "response",
            })
            .to_value())
    })
}

/// Register native model constructors, transactional methods, and immutable prediction values.
pub(super) fn register(registry: &mut Registry) {
    const METHODS: &[Method] = &[
        MODEL_METHODS[0],
        MODEL_METHODS[1],
        MODEL_METHODS[2],
        Method {
            name: "fit_generalized",
            doc: "Fit linear generalized least squares with a direct quadratic residual weight matrix.",
            params: &[
                required("samples", ParamKind::RealArray),
                required("measures", ParamKind::RealArray),
                required("weight_matrix", ParamKind::RealArray),
            ],
            run: fit_generalized,
        },
    ];
    registry.register_class(const { Class { name: "Surrogate", doc: "Native multi-output regression. Native defaults and search budgets stay unchanged.", constructor: Some(Operation { name: "Surrogate", family: "surrogate", doc: "Construct an unfitted native regression family with exact named native options and optional explicit callbacks.", params: &[
        optional("kind", ParamKind::Text, "linear"), keyword("options", ParamKind::Optional(&ParamKind::Record), "None"), keyword("covariance", ParamKind::Optional(&ParamKind::Callback), "None"), keyword("trend", ParamKind::Optional(&ParamKind::Callback), "None"), keyword("response", ParamKind::Optional(&ParamKind::Callback), "None"), keyword("jacobian", ParamKind::Optional(&ParamKind::Callback), "None"),
    ], run: new }), methods: METHODS, getters: &[
        Getter { name: "kind", doc: "Configured native family.", get: kind }, Getter { name: "training_data", doc: "Detached accepted data and actual filtering evidence.", get: training_data },
        Getter { name: "coefficients", doc: "Fitted linear or polynomial coefficient matrix, or None.", get: all_coefficients }, Getter { name: "exponents", doc: "Polynomial powers, or None.", get: exponents },
        Getter { name: "selected_terms", doc: "Stepwise selected coordinate terms.", get: selected_terms }, Getter { name: "term_names", doc: "Stepwise term display names.", get: term_names }, Getter { name: "term_coefficients", doc: "Stepwise output coefficient vectors.", get: term_coefficients },
        Getter { name: "provenance", doc: "Configured and fitted Gaussian provenance.", get: provenance },
        Getter { name: "fitted_length_scales", doc: "Gaussian output-by-input lengths.", get: fitted_length_scales }, Getter { name: "fitted_signal_standard_deviation", doc: "Gaussian original-unit signal deviations.", get: fitted_signal_standard_deviation },
        Getter { name: "fitted_noise_standard_deviation", doc: "Gaussian original-unit noise deviations.", get: fitted_noise_standard_deviation }, Getter { name: "fitted_noise_standard_deviation_lower_bound", doc: "Gaussian original-unit noise bounds.", get: fitted_noise_standard_deviation_lower_bound },
        Getter { name: "fitted_rational_quadratic_alpha", doc: "Available Gaussian output shape values.", get: fitted_rational_quadratic_alpha }, Getter { name: "fitted_log_marginal_likelihood", doc: "Profiled output likelihoods.", get: fitted_log_marginal_likelihood }, Getter { name: "diagnostics", doc: "Native fit/search diagnostics, or None.", get: diagnostics },
    ] } }).expect("unique Surrogate class");
    registry
        .register_class(
            const {
                Class {
                    name: "Prediction",
                    doc: "Immutable finite means and optional aligned nonnegative uncertainty.",
                    constructor: Some(Operation {
                        name: "Prediction",
                        family: "surrogate",
                        doc: "Validate mean rows and optional uncertainty.",
                        params: &[
                            required("mean", ParamKind::RealArray),
                            optional(
                                "standard_deviation",
                                ParamKind::Optional(&ParamKind::RealArray),
                                "None",
                            ),
                            optional(
                                "uncertainty_kind",
                                ParamKind::Optional(&ParamKind::Text),
                                "None",
                            ),
                        ],
                        run: prediction_new,
                    }),
                    methods: &[Method {
                        name: "select",
                        doc: "Select zero-based output columns in the supplied order.",
                        params: &[required("indices", ParamKind::Any)],
                        run: prediction_select,
                    }],
                    getters: &[
                        Getter {
                            name: "mean",
                            doc: "Detached sample-major means.",
                            get: mean,
                        },
                        Getter {
                            name: "standard_deviation",
                            doc: "Detached available deviations, or None.",
                            get: standard_deviation,
                        },
                        Getter {
                            name: "uncertainty_kind",
                            doc: "latent, response, or None.",
                            get: uncertainty_kind,
                        },
                    ],
                }
            },
        )
        .expect("unique Prediction class");
}

/// Copy coefficients from either maintained coefficient-bearing family.
fn all_coefficients(object: &ObjectRef, context: &mut CallContext) -> BridgeResult<Value> {
    let result = coefficients(object, context)?;
    if !matches!(result, Value::None) {
        return Ok(result);
    }
    object.with::<NativeModelState, _>(|state| {
        if let NativeModelState::Native { family, .. } = state
            && let NativeFamily::Polynomial(model) = family.as_ref()
        {
            return Ok(model.coefficients().map(ToValue::to_value).to_value());
        }
        Ok(Value::None)
    })
}
