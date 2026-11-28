//! Native lifecycle initialization, fit policies, snapshots, and synchronous trace callbacks.
pub(super) use super::workflow_options::{strategy_options, workflow_options_from};
pub(super) use super::workflow_results::{iteration_with_state, workflow_with_state};
use super::*;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// The small checked object protocol shared by regression and classifier lifecycle models.
pub(super) trait WorkflowModel: SurrogateModel + Sized {
    /// Copy a working native model for a host collaborator without fitting it.
    fn copied(&self) -> designopt_core::Result<Self>;
    /// Copy independent retained state. Callback models must invoke their explicit snapshot provider.
    fn checkpoint(&self) -> designopt_core::Result<Self>;
    /// Move an owned model into its exact public bridge class.
    fn into_object(self) -> Value;
    /// Read an owned model from its exact public bridge class with the current failure latch.
    fn from_value(value: &Value, latch: &FailureLatch) -> BridgeResult<Self>;
}
impl WorkflowModel for NativeModelState {
    /// Copy native arrays and callback handles as the owning working-template contract requires.
    fn copied(&self) -> designopt_core::Result<Self> {
        Ok(self.clone())
    }
    /// Detach retained native or host model state.
    fn checkpoint(&self) -> designopt_core::Result<Self> {
        self.independent_snapshot()
    }
    /// Move into the matching mutable model class.
    fn into_object(self) -> Value {
        super::model_selection::model_object(self)
    }
    /// Extract only a checked native or explicit callback template.
    fn from_value(value: &Value, latch: &FailureLatch) -> BridgeResult<Self> {
        let context = CallContext {
            failure_latch: latch.clone(),
            warnings: Vec::new(),
        };
        model_template(value.as_object()?, &context)
    }
}

/// Move a model into a detached public object without changing its numerical state.
pub(super) fn model_to_value<M: WorkflowModel>(model: M, _: FailureLatch) -> BridgeResult<Value> {
    Ok(model.into_object())
}

/// Require side-effect collaborators to acknowledge completion with None.
pub(super) fn require_none(value: Value, name: &str) -> BridgeResult<()> {
    if matches!(value, Value::None) {
        Ok(())
    } else {
        Err(BridgeError::type_error(format!("{name} must return None")))
    }
}

/// Read exact optional callback names before any physical work.
fn collaborators(value: Option<&Value>) -> BridgeResult<Vec<(String, Option<CallbackRef>)>> {
    let names = [
        "initial_sampler",
        "fitter",
        "training_weight_function",
        "parameter_snapshotter",
        "model_snapshotter",
        "trace_sink",
    ];
    let mut result = Vec::new();
    if let Some(value) = value {
        for (name, value) in Args::options(value, "learning workflow callback", &names)? {
            result.push((
                name.clone(),
                if matches!(value, Value::None) {
                    None
                } else {
                    Some(value.as_callback()?.clone())
                },
            ));
        }
    }
    Ok(result)
}

/// Borrow host collaborators only during a native runner call. No borrowed native model or service escapes.
pub(super) fn with_callbacks<M: WorkflowModel, A, R>(
    args: &Args,
    context: &CallContext,
    options: &LearningWorkflowOptions,
    state_result: &impl Fn(&A) -> BridgeResult<Value>,
    run: impl FnOnce(&mut LearningWorkflowCallbacks<'_, M, Value, A>) -> BridgeResult<R>,
) -> BridgeResult<R> {
    let callbacks = collaborators(args.optional("callbacks"))?;
    let get = |name: &str| {
        callbacks
            .iter()
            .find(|(key, _)| key == name)
            .and_then(|(_, value)| value.as_ref())
    };
    let initial_sampler = get("initial_sampler");
    let fitter = get("fitter");
    let weight_function = get("training_weight_function");
    let parameters = get("parameter_snapshotter");
    let snapshot = get("model_snapshotter");
    let trace = get("trace_sink");
    let weight_limits = match weight_function {
        None => None,
        Some(_) if fitter.is_some() => {
            return Err(BridgeError::invalid(
                "training_weight_function and fitter both set observation weights; supply one",
            ));
        }
        Some(_) => Some(
            args.optional("limits")
                .map(super::acquisition::limits_value)
                .transpose()?
                .ok_or_else(|| BridgeError::invalid("training_weight_function requires limits"))?,
        ),
    };
    if initial_sampler.is_some()
        && args
            .get("initialization")
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("sample")
            != "sample"
    {
        return Err(BridgeError::invalid(
            "initial_sampler requires initialization=sample",
        ));
    }
    let latch = context.failure_latch.clone();
    let mut sample = |region: &designopt_core::DesignBox, count: usize, _: &mut dyn RngCore| {
        let bounds = ndarray::stack(
            ndarray::Axis(0),
            &[region.lower().view(), region.upper().view()],
        )
        .map_err(|e| designopt_core::DesignOptError::InvalidInput(e.to_string()))?;
        host_result(
            &latch,
            invoke_host(
                initial_sampler.expect("installed initial sampler"),
                &latch,
                vec![bounds.to_value(), count.to_value()],
                None,
            )
            .and_then(|v| matrix(&v)),
        )
    };
    let mut fit = |current: &mut M,
                   samples: ArrayView2<'_, f64>,
                   measures: ArrayView2<'_, f64>,
                   stage: LearningFitStage| {
        let wrapped = current.copied()?.into_object();
        let metadata = Value::Record(vec![
            (
                "operation".into(),
                match stage.operation {
                    LearningFitOperation::Initial => "initial",
                    LearningFitOperation::Replace => "replace",
                    LearningFitOperation::Append => "append",
                }
                .to_value(),
            ),
            ("iteration".into(), stage.iteration.to_value()),
        ]);
        let result = (|| {
            require_none(
                invoke_host(
                    fitter.expect("installed fitter"),
                    &latch,
                    vec![
                        wrapped.clone(),
                        samples.to_value(),
                        measures.to_value(),
                        metadata,
                    ],
                    None,
                )?,
                "fitter",
            )?;
            let fitted = M::from_value(&wrapped, &latch)?;
            if fitted.training_data().is_none() {
                return Err(BridgeError::invalid("fitter must leave a fitted model"));
            }
            Ok(fitted)
        })();
        *current = host_result(&latch, result)?;
        Ok(())
    };
    let mut parameter_snapshot = |current: &M| {
        let wrapped = current.copied()?.into_object();
        host_result(
            &latch,
            invoke_host(
                parameters.expect("installed parameter snapshotter"),
                &latch,
                vec![wrapped],
                None,
            )
            .and_then(|value| {
                value.as_real_array()?;
                Ok(value)
            }),
        )
    };
    let mut model_snapshot = |current: &M| {
        let Some(callback) = snapshot else {
            return current.checkpoint();
        };
        let wrapped = current.copied()?.into_object();
        let result = invoke_host(callback, &latch, vec![wrapped], None).and_then(|value| {
            let model = M::from_value(&value, &latch)?;
            if model.training_data().is_none() {
                return Err(BridgeError::invalid(
                    "model_snapshotter must return an independently fitted model checkpoint",
                ));
            }
            Ok(model)
        });
        host_result(&latch, result)
    };
    let mut trace_sink = |record: &LearningWorkflowIteration<M, Value, A>| {
        let result = iteration_with_state(record, latch.clone(), state_result)
            .and_then(|record| {
                invoke_host(
                    trace.expect("installed trace"),
                    &latch,
                    vec![record.into_value()],
                    None,
                )
            })
            .and_then(|value| require_none(value, "trace_sink"));
        host_result(&latch, result)
    };
    // Host weight rule: [measures, lower_limits, upper_limits] -> one weight per fit row.
    let mut weights = |measures: ArrayView2<'_, f64>, limits: &ResponseLimits| {
        host_result(
            &latch,
            invoke_host(
                weight_function.expect("installed training weight function"),
                &latch,
                vec![
                    measures.to_value(),
                    limits.lower.to_value(),
                    limits.upper.to_value(),
                ],
                None,
            )
            .and_then(|value| checked_extract::<Vec<f64>>(&value))
            .map(ndarray::Array1::from_vec),
        )
    };
    let mut weighted_fit =
        weight_limits.map(|limits| TrainingWeightFitter::new(limits, &mut weights));
    let mut callbacks = LearningWorkflowCallbacks::default();
    if initial_sampler.is_some() {
        callbacks.initial_sampler = Some(&mut sample);
    }
    if fitter.is_some() {
        callbacks.fitter = Some(&mut fit);
    } else if let Some(fitter) = &mut weighted_fit {
        callbacks.fitter = Some(fitter);
    }
    if parameters.is_some() {
        callbacks.parameter_snapshotter = Some(&mut parameter_snapshot);
    }
    if snapshot.is_some()
        || matches!(
            options.snapshot.mode,
            LearningSnapshotMode::FullModels | LearningSnapshotMode::Checkpoints
        )
    {
        callbacks.model_snapshotter = Some(&mut model_snapshot);
    }
    if trace.is_some() {
        callbacks.trace_sink = Some(&mut trace_sink);
    }
    run(&mut callbacks)
}

/// Resolve exactly one native initialization route. Historical observations may lie outside proposal bounds.
fn initialization(
    args: &Args,
    model: &NativeModelState,
) -> BridgeResult<LearningWorkflowInitialization<NativeModelState>> {
    let mode = args
        .get("initialization")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("sample");
    let x = optional_matrix(args.optional("initial_designs"))?;
    let y = optional_matrix(args.optional("initial_measures"))?;
    let region = args
        .optional("initial_region")
        .map(bounds_value)
        .transpose()?;
    match (mode, x, y, region) {
        ("sample", None, None, region) => Ok(LearningWorkflowInitialization::Sample { region }),
        ("model", None, None, None) => Ok(LearningWorkflowInitialization::Model(model.clone())),
        ("designs", Some(x), None, None) => Ok(LearningWorkflowInitialization::Designs(x)),
        ("observations", Some(samples), Some(measures), None) => {
            Ok(LearningWorkflowInitialization::Observations { samples, measures })
        }
        _ => Err(BridgeError::invalid(
            "initialization requires sample with optional region, model without arrays, designs with initial_designs, or observations with initial_designs and initial_measures",
        )),
    }
}

/// Build the exact native uncertainty, distance, or scheduled top-down strategy.
pub(super) fn with_strategy<R>(
    args: &Args,
    context: &CallContext,
    run: impl FnOnce(&mut dyn LearningWorkflowStrategy<RoundState = ()>) -> BridgeResult<R>,
) -> BridgeResult<R> {
    let strategy = args
        .get("strategy")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("uncertainty");
    let strategy =
        designopt_core::choice!(strategy, ["scheduled_top_down", "distance"]).unwrap_or(strategy);
    let settings = strategy_options(strategy, args.optional("strategy_options"))?;
    let limits = args
        .optional("limits")
        .map(super::acquisition::limits_value)
        .transpose()?;
    let mut limit_adapter = args
        .optional("limit_selector")
        .map(|v| super::scheduled_selectors::adapter(v, context))
        .transpose()?;
    let mut exploration_adapter = args
        .optional("exploration_selector")
        .map(|v| super::scheduled_selectors::adapter(v, context))
        .transpose()?;
    if strategy != "scheduled_top_down" {
        if limits.is_some() {
            return Err(BridgeError::invalid(
                "limits require strategy=scheduled_top_down",
            ));
        }
        if limit_adapter.is_some() || exploration_adapter.is_some() {
            return Err(BridgeError::invalid(
                "limit_selector and exploration_selector require strategy=scheduled_top_down",
            ));
        }
        let mut selected = ExplorationCandidateStrategy {
            mode: if strategy == "distance" {
                ExplorationMode::Distance
            } else {
                ExplorationMode::Uncertainty
            },
            region: settings.region,
            candidate_count: settings.candidate_count.unwrap_or(1000),
            retain_candidates: settings.retain_candidates,
        };
        return run(&mut selected);
    }
    // A model-type preset installs its default selector on each route that has no supplied selector.
    // The point-prediction pool takes its size from candidate_count.
    let preset = |kind: TopDownModelType| match kind {
        TopDownModelType::Gaussian => TopDownSelector::optimal(),
        TopDownModelType::PointPrediction => {
            TopDownSelector::regional_pool(settings.candidate_count)
        }
    };
    let mut limit_preset = settings
        .model_type
        .filter(|_| limit_adapter.is_none())
        .map(preset);
    let mut exploration_preset = settings
        .model_type
        .filter(|_| exploration_adapter.is_none())
        .map(preset);
    let mut selected = ScheduledTopDownStrategy::new(
        limits.ok_or_else(|| BridgeError::invalid("scheduled_top_down requires limits"))?,
    );
    selected.individual_limit_cadence = settings.individual_limit_cadence;
    selected.exploration_cadence = settings.exploration_cadence;
    selected.exploration_factor = settings.exploration_factor;
    selected.candidate_count = settings.candidate_count;
    selected.retain_candidates = settings.retain_candidates;
    if let Some(adapter) = &mut limit_adapter {
        selected.limit_selector = Some(adapter);
    } else if let Some(selector) = &mut limit_preset {
        selected.limit_selector = Some(selector);
    }
    if let Some(adapter) = &mut exploration_adapter {
        selected.exploration_selector = Some(adapter);
    } else if let Some(selector) = &mut exploration_preset {
        selected.exploration_selector = Some(selector);
    }
    run(&mut selected)
}

/// Run the native lifecycle runner with copied callbacks and independent retained model snapshots.
fn train_learning_workflow(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let model = model_template(args.object("model")?, context)?;
    let _model_call = model.scoped_latch(&context.failure_latch);
    let bounds = bounds_value(args.required("bounds")?)?;
    let callback = args.callback("evaluate")?.clone();
    let initial = initialization(args, &model)?;
    let strategy = args
        .get("strategy")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("uncertainty");
    let strategy = designopt_core::choice!(strategy, ["scheduled_top_down"]).unwrap_or(strategy);
    let options = workflow_options_from(
        if strategy == "scheduled_top_down" {
            LearningWorkflowOptions::top_down()
        } else {
            LearningWorkflowOptions::default()
        },
        args.optional("options"),
    )?;
    let latch = context.failure_latch.clone();
    let state = |_: &()| Ok(Value::None);
    let mut rng = ChaCha8Rng::seed_from_u64(defaulted(args, "seed", 0u64)?);
    let record = with_strategy(args, context, |selected| {
        with_callbacks(args, context, &options, &state, |callbacks| {
            Ok(designopt_surrogate::train_learning_workflow(
                || Ok(model.clone()),
                |samples| super::learning::evaluate(&callback, &latch, samples),
                &bounds,
                initial,
                selected,
                &options,
                callbacks,
                &mut rng,
            )?)
        })
    })?;
    Ok(workflow_with_state(record, latch, &state)?.into_value())
}
/// Return complete native lifecycle defaults for the selected scientific profile.
fn learning_workflow_defaults(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let options = match args
        .get("profile")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("default")
    {
        "default" => LearningWorkflowOptions::default(),
        "top-down" => LearningWorkflowOptions::top_down(),
        _ => return Err(BridgeError::invalid("profile must be default or top-down")),
    };
    Ok(super::workflow_results::options_result(&options)?.into_value())
}
pub(super) const WORKFLOW_PARAMS: &[Param] = &[
    required("model", ParamKind::Object),
    required("evaluate", ParamKind::Callback),
    required("bounds", ParamKind::Object),
    keyword("initialization", ParamKind::Text, "sample"),
    keyword(
        "initial_designs",
        ParamKind::Optional(&ParamKind::RealArray),
        "None",
    ),
    keyword(
        "initial_measures",
        ParamKind::Optional(&ParamKind::RealArray),
        "None",
    ),
    keyword(
        "initial_region",
        ParamKind::Optional(&ParamKind::Object),
        "None",
    ),
    keyword("strategy", ParamKind::Text, "uncertainty"),
    keyword("limits", ParamKind::Optional(&ParamKind::Object), "None"),
    keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
    keyword(
        "strategy_options",
        ParamKind::Optional(&ParamKind::Record),
        "None",
    ),
    keyword("callbacks", ParamKind::Optional(&ParamKind::Record), "None"),
    keyword(
        "limit_selector",
        ParamKind::Optional(&ParamKind::Object),
        "None",
    ),
    keyword(
        "exploration_selector",
        ParamKind::Optional(&ParamKind::Object),
        "None",
    ),
    keyword("seed", ParamKind::UInt, "0"),
];
/// Register real native lifecycle defaults and execution handlers.
pub(super) fn register(registry: &mut Registry) {
    operation(
        registry,
        "learning_workflow_defaults",
        "Complete native default or top-down lifecycle profile.",
        const { &[optional("profile", ParamKind::Text, "default")] },
        learning_workflow_defaults,
    );
    operation(
        registry,
        "train_learning_workflow",
        "Native lifecycle with explicit initialization, fit/batch policies, detached pre-update snapshots, and optional trace.",
        WORKFLOW_PARAMS,
        train_learning_workflow,
    );
}
