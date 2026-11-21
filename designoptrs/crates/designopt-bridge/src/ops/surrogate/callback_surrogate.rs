//! Checked native model templates and explicit transactional host fit/predict callbacks.

use super::*;

/// The one retained model state accepted by native learning and SSO consumers.
/// Native clones own their numerical arrays. Callback snapshots require an explicit copy provider.
#[derive(Clone)]
pub(crate) enum NativeModelState {
    Native {
        family: Box<NativeFamily>,
        session: Rc<RefCell<FailureLatch>>,
    },
    Callback(Box<CallbackModel>),
}

/// Explicit callback model protocol. Each factory result owns independent fit/predict callback state.
#[derive(Clone)]
pub(crate) struct CallbackModel {
    factory: CallbackRef,
    generalized_fit: Option<CallbackRef>,
    fitted: Option<Value>,
    claims: Rc<RefCell<Vec<std::sync::Weak<crate::host::CallbackCell>>>>,
    data: Option<TrainingData>,
    n_predictors: Option<usize>,
    pub(super) session: Rc<RefCell<FailureLatch>>,
}

/// Restore a model callback session after one synchronous native call, including unwinding.
pub(crate) struct ModelCallGuard {
    session: Rc<RefCell<FailureLatch>>,
    previous: FailureLatch,
}
impl ModelCallGuard {
    /// Replace one session latch and retain its enclosing call's latch for restoration.
    pub(super) fn new(session: Rc<RefCell<FailureLatch>>, latch: &FailureLatch) -> Self {
        let previous = session.replace(latch.clone());
        Self { session, previous }
    }
}
impl Drop for ModelCallGuard {
    /// Restore the enclosing session after nested host calls return or unwind.
    fn drop(&mut self) {
        self.session.replace(self.previous.clone());
    }
}

impl NativeModelState {
    /// Attach callbacks for one native call and restore the enclosing latch when the returned guard drops.
    /// Keep the guard alive across native work and callbacks. It owns no numerical state or borrowed model.
    pub(crate) fn scoped_latch(&self, latch: &FailureLatch) -> ModelCallGuard {
        let session = match self {
            Self::Native { session, .. } => session.clone(),
            Self::Callback(model) => model.session.clone(),
        };
        ModelCallGuard::new(session, latch)
    }
    /// Attach the outer call's first-failure latch before any native work or callback.
    pub(crate) fn activate(&self, context: &CallContext) {
        self.activate_latch(&context.failure_latch);
    }

    /// Attach a retained native consumer to the current outer call's first-failure latch.
    /// This changes callback routing only. It does not fit, clone, or mutate numerical model state.
    pub(crate) fn activate_latch(&self, latch: &FailureLatch) {
        match self {
            Self::Native { session, .. } => *session.borrow_mut() = latch.clone(),
            Self::Callback(model) => *model.session.borrow_mut() = latch.clone(),
        }
    }

    /// Copy a retained checkpoint. Host state requires a snapshot callback that returns independent callback handles.
    /// Failed snapshots propagate through the current outer call's first-failure latch.
    pub(crate) fn independent_snapshot(&self) -> designopt_core::Result<Self> {
        match self {
            Self::Native { .. } => Ok(self.clone()),
            Self::Callback(model) => {
                let mut copy = (**model).clone();
                if let Some(fitted) = &model.fitted {
                    let latch = model.session.borrow().clone();
                    let result = (|| {
                        let snapshot = field(fitted, "snapshot")?.as_callback()?;
                        let copy = invoke_host(snapshot, &latch, vec![], None)?;
                        model.validate_fitted(&copy)?;
                        model.claim(&copy)?;
                        Ok(copy)
                    })();
                    copy.fitted = Some(host_result(&latch, result)?);
                }
                Ok(Self::Callback(Box::new(copy)))
            }
        }
    }

    /// Borrow the same native model protocol used by the Python binding.
    pub(crate) fn model(&self) -> &dyn SurrogateModel {
        match self {
            Self::Native { family, .. } => family.model(),
            Self::Callback(model) => model.as_ref(),
        }
    }

    /// Borrow transactional fitting and retained training data without thread trait requirements.
    pub(crate) fn model_mut(&mut self) -> &mut dyn SurrogateModel {
        match self {
            Self::Native { family, .. } => family.model_mut(),
            Self::Callback(model) => model.as_mut(),
        }
    }
}

/// Copy an exact Surrogate or CallbackSurrogate template under its checked owner-thread lock.
/// SelectedSurrogate is deliberately excluded, as in the owning Python ModelTemplate conversion.
pub(crate) fn model_template(
    object: &ObjectRef,
    context: &CallContext,
) -> BridgeResult<NativeModelState> {
    context.failure_latch.check()?;
    if !matches!(object.class(), "Surrogate" | "CallbackSurrogate") {
        return Err(BridgeError::type_error(
            "model must be a native Surrogate or explicit CallbackSurrogate",
        ));
    }
    object.with::<NativeModelState, _>(|state| Ok(state.clone()))
}

/// Borrow a checked prediction interface during one synchronous consumer call.
/// The object stays locked during callbacks. Same-object reentry returns Busy.
pub(crate) fn with_prediction_model<R>(
    object: &ObjectRef,
    context: &CallContext,
    run: impl FnOnce(&dyn PredictionModel) -> BridgeResult<R>,
) -> BridgeResult<R> {
    match object.class() {
        "Surrogate" | "CallbackSurrogate" => object.with::<NativeModelState, _>(|state| {
            let _call = state.scoped_latch(&context.failure_latch);
            run(state)
        }),
        "SelectedSurrogate" => object.with::<super::model_selection::SelectedState, _>(|state| {
            let _calls = state
                .sessions
                .iter()
                .map(|session| ModelCallGuard::new(session.clone(), &context.failure_latch))
                .collect::<Vec<_>>();
            // Native trait-object upcasting supplies the prediction protocol without state duplication.
            run(state.model.as_ref())
        }),
        _ => Err(BridgeError::type_error(
            "object does not provide a native prediction model",
        )),
    }
}

/// Every method forwards to the retained model, so a native family keeps its specialized work saving.
/// A callback model uses the protocol defaults, which predict every output with uncertainty.
impl PredictionModel for NativeModelState {
    /// Predict finite sample-major means with the model's native uncertainty convention.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> designopt_core::Result<Prediction> {
        self.model().predict(samples)
    }
    /// Preserve a native latent prediction request.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> designopt_core::Result<Prediction> {
        self.model().predict_latent(samples)
    }
    /// Preserve specialized mean-only prediction.
    fn predict_mean(&self, samples: ArrayView2<'_, f64>) -> designopt_core::Result<Array2<f64>> {
        self.model().predict_mean(samples)
    }
    /// Preserve specialized selected-output prediction.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> designopt_core::Result<Prediction> {
        self.model().predict_selected(samples, indices)
    }
    /// Preserve specialized selected-output latent prediction.
    fn predict_latent_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> designopt_core::Result<Prediction> {
        self.model().predict_latent_selected(samples, indices)
    }
    /// Preserve specialized selected-output mean prediction.
    fn predict_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> designopt_core::Result<Array2<f64>> {
        self.model().predict_mean_selected(samples, indices)
    }
    /// Preserve specialized selected-output latent mean prediction.
    fn predict_latent_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> designopt_core::Result<Array2<f64>> {
        self.model().predict_latent_mean_selected(samples, indices)
    }
    /// Report the mean-equality capability of the retained model.
    fn latent_mean_equals_mean(&self) -> bool {
        self.model().latent_mean_equals_mean()
    }
}
impl TrainableModel for NativeModelState {
    /// Replace the fit using paired rows. Native implementations filter nonfinite pairs.
    fn fit(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<()> {
        self.model_mut().fit(x, y)
    }
    /// Preserve nonnegative observation weights or the native unsupported-weight error.
    fn fit_weighted(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        w: Option<ArrayView1<'_, f64>>,
    ) -> designopt_core::Result<()> {
        self.model_mut().fit_weighted(x, y, w)
    }
    /// Forward the weight capability of the wrapped native or callback model.
    fn supports_sample_weights(&self) -> bool {
        self.model().supports_sample_weights()
    }
    /// Forward the intact quadratic matrix. The native model owns capability and mathematical validation.
    fn fit_generalized(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        w: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<()> {
        self.model_mut().fit_generalized(x, y, w)
    }
    /// Preserve unavailable predictor-count evidence.
    fn n_predictors(&self) -> Option<usize> {
        self.model().n_predictors()
    }
}
impl SurrogateModel for NativeModelState {
    /// Borrow accepted finite paired rows from the actual fitted model.
    fn training_data(&self) -> Option<&TrainingData> {
        self.model().training_data()
    }
    /// Preserve model-specific native update behavior.
    fn update(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<()> {
        self.model_mut().update(x, y)
    }
    /// Preserve combined row weights and transactional updates.
    fn update_weighted(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        w: ArrayView1<'_, f64>,
    ) -> designopt_core::Result<()> {
        self.model_mut().update_weighted(x, y, w)
    }
    /// Carry a native family's refit schedule into a fresh template copy. Callback models carry nothing.
    fn carry_selection_from(&mut self, previous: &Self) {
        if let (
            Self::Native { family, .. },
            Self::Native {
                family: previous, ..
            },
        ) = (self, previous)
        {
            family.carry_selection_from(previous);
        }
    }
}

impl CallbackModel {
    /// Validate the explicit callback record. The optional snapshot is required only when retaining a checkpoint.
    fn validate_fitted(&self, value: &Value) -> BridgeResult<()> {
        Args::options(value, "callback model", &["fit", "predict", "snapshot"])?;
        if let Some(value) = value.field("fit")? {
            value.as_callback()?;
        }
        field(value, "predict")?.as_callback()?;
        if let Some(value) = value.field("snapshot")? {
            value.as_callback()?;
        }
        Ok(())
    }

    /// Reject reused prediction-state identity across accepted, retained, and in-flight fits.
    fn claim(&self, value: &Value) -> BridgeResult<()> {
        let predictor = field(value, "predict")?.as_callback()?;
        let mut claims = self.claims.borrow_mut();
        claims.retain(|claim| claim.strong_count() != 0);
        if claims
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .any(|claim| std::sync::Arc::ptr_eq(&claim, predictor))
        {
            return Err(BridgeError::type_error(
                "callback factory must return a fresh model; this instance belongs to an accepted or in-flight fit",
            ));
        }
        claims.push(std::sync::Arc::downgrade(predictor));
        Ok(())
    }

    /// Predict through the accepted host model. Require finite aligned native Prediction output.
    fn prediction(
        &self,
        samples: ArrayView2<'_, f64>,
        latent: bool,
    ) -> designopt_core::Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(|| {
            designopt_core::DesignOptError::InvalidInput(
                "callback surrogate requires a successful fit".into(),
            )
        })?;
        if samples.ncols() != data.samples.ncols() || !samples.iter().all(|v| v.is_finite()) {
            return Err(designopt_core::DesignOptError::InvalidInput(
                "callback query must have finite rows and the fitted coordinate width".into(),
            ));
        }
        let latch = self.session.borrow().clone();
        let result = (|| {
            let fitted = self.fitted.as_ref().ok_or_else(|| {
                BridgeError::invalid("callback surrogate requires a successful fit")
            })?;
            let callback = field(fitted, "predict")?.as_callback()?;
            let result = invoke_host(
                callback,
                &latch,
                vec![samples.to_value(), Value::Bool(latent)],
                None,
            )?;
            prediction_value(&result)
        })();
        let result = host_result(&latch, result)?;
        if result.mean.dim() != (samples.nrows(), data.measures.ncols()) {
            return Err(designopt_core::DesignOptError::Evaluation(
                "callback Prediction must align with query rows and fitted response columns".into(),
            ));
        }
        Ok(result)
    }
}
impl PredictionModel for CallbackModel {
    /// Request the host's ordinary uncertainty convention.
    fn predict(&self, x: ArrayView2<'_, f64>) -> designopt_core::Result<Prediction> {
        self.prediction(x, false)
    }
    /// Request the host's explicit latent convention.
    fn predict_latent(&self, x: ArrayView2<'_, f64>) -> designopt_core::Result<Prediction> {
        self.prediction(x, true)
    }
}
impl TrainableModel for CallbackModel {
    /// Fit a fresh host state to native-filtered paired rows.
    fn fit(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<()> {
        self.fit_weighted(x, y, None)
    }
    /// Commit fitted callbacks and accepted data only after successful host fitting.
    fn fit_weighted(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> designopt_core::Result<()> {
        let data = TrainingData::from_arrays(x, y, weights)?;
        let latch = self.session.borrow().clone();
        let result = (|| {
            let fitted = invoke_host(&self.factory, &latch, vec![], None)?;
            self.validate_fitted(&fitted)?;
            self.claim(&fitted)?;
            let fit = field(&fitted, "fit")?.as_callback()?;
            invoke_host(
                fit,
                &latch,
                vec![
                    data.samples.to_value(),
                    data.measures.to_value(),
                    data.sample_weights.to_value(),
                ],
                None,
            )?;
            Ok(fitted)
        })();
        self.fitted = Some(host_result(&latch, result)?);
        self.data = Some(data);
        Ok(())
    }
    /// Report true: the host `fit` callback receives the filtered observation weights and must apply them.
    ///
    /// The host contract of a weighted fit is that `fit(samples, measures, weights)` uses `weights` (one
    /// nonnegative value per accepted row, or None). A host that ignores them fits an unweighted model.
    fn supports_sample_weights(&self) -> bool {
        true
    }
    /// Dispatch native-prepared generalized weights through an explicit host provider.
    /// The provider validates positive semidefiniteness and applies r^T W r directly.
    fn fit_generalized(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        weights: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<()> {
        let provider = self.generalized_fit.as_ref().ok_or_else(|| designopt_core::DesignOptError::InvalidInput("callback surrogate requires an explicit generalized_fit provider for quadratic training weights".into()))?;
        let data = TrainingData::from_arrays(x, y, None)?;
        if data.discarded_rows != 0 || weights.dim() != (x.nrows(), x.nrows()) {
            return Err(designopt_core::DesignOptError::InvalidInput("generalized callback dispatch requires native-prepared finite paired rows and an aligned square matrix".into()));
        }
        let latch = self.session.borrow().clone();
        let result = (|| {
            let fitted = invoke_host(&self.factory, &latch, vec![], None)?;
            self.validate_fitted(&fitted)?;
            self.claim(&fitted)?;
            let returned = invoke_host(
                provider,
                &latch,
                vec![
                    fitted.clone(),
                    data.samples.to_value(),
                    data.measures.to_value(),
                    weights.to_value(),
                ],
                None,
            )?;
            if !matches!(returned, Value::None) {
                return Err(BridgeError::type_error("generalized_fit must return None"));
            }
            Ok(fitted)
        })();
        self.fitted = Some(host_result(&latch, result)?);
        self.data = Some(data);
        Ok(())
    }
    /// Return the explicitly declared count, or unavailable evidence.
    fn n_predictors(&self) -> Option<usize> {
        self.n_predictors
    }
}
impl SurrogateModel for CallbackModel {
    /// Borrow accepted native-filtered data independently of host state.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Construct the explicit callback protocol. Factory returns {fit, predict, snapshot?} callback handles.
fn new(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let state = CallbackModel {
        factory: args.callback("factory")?.clone(),
        generalized_fit: callback(args, "generalized_fit")?,
        fitted: None,
        claims: Rc::new(RefCell::new(Vec::new())),
        data: None,
        n_predictors: args
            .optional("n_predictors")
            .map(checked_extract)
            .transpose()?,
        session: Rc::new(RefCell::new(context.failure_latch.clone())),
    };
    Ok(Value::Object(ObjectCell::new(
        "CallbackSurrogate",
        NativeModelState::Callback(Box::new(state)),
    )))
}

/// Register only the explicit callback constructor and implemented model members.
pub(super) fn register(registry: &mut Registry) {
    registry.register_class(const { Class {
        name: "CallbackSurrogate", doc: "Transactional explicit host fit/predict factory. Predict returns Prediction; retained checkpoints require snapshot.",
        constructor: Some(Operation { name: "CallbackSurrogate", family: "surrogate", doc: "Factory() returns {fit, predict, snapshot?}. fit(samples,measures,weights); predict(samples,latent); snapshot() returns independent callbacks.", params: &[
            required("factory", ParamKind::Callback), keyword("n_predictors", ParamKind::Optional(&ParamKind::UInt), "None"), keyword("generalized_fit", ParamKind::Optional(&ParamKind::Callback), "None"),
        ], run: new }), methods: super::model::MODEL_METHODS, getters: super::model::CALLBACK_GETTERS,
    } }).expect("unique CallbackSurrogate class");
}
