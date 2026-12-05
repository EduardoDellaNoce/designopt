//! Native regression families and exact option controls.
use super::*;
/// Keep concrete models so their distinct fit evidence remains available.
#[derive(Clone)]
pub(crate) enum NativeFamily {
    Linear(LinearSurrogate),
    Polynomial(PolynomialSurrogate),
    Gaussian(Box<GaussianProcessSurrogate>),
    Radial(RadialBasisSurrogate),
    Kernel(KernelRidgeSurrogate),
    SupportVector(SupportVectorSurrogate),
    Tree(RegressionTreeSurrogate),
    Ensemble(EnsembleTreeSurrogate),
    Neural(Box<NeuralNetworkSurrogate>),
    Nonlinear(NonlinearSurrogate),
    Stepwise(StepwiseLinearSurrogate),
    RandomFeature(Box<RandomFeatureKernelSurrogate>),
    Factory(Box<RegressionFactorySurrogate>),
}

impl NativeFamily {
    /// Borrow the object-safe native training and prediction protocol.
    pub(crate) fn model(&self) -> &dyn SurrogateModel {
        match self {
            Self::Linear(model) => model,
            Self::Polynomial(model) => model,
            Self::Gaussian(model) => model.as_ref(),
            Self::Radial(model) => model,
            Self::Kernel(model) => model,
            Self::SupportVector(model) => model,
            Self::Tree(model) => model,
            Self::Ensemble(model) => model,
            Self::Neural(model) => model.as_ref(),
            Self::Nonlinear(model) => model,
            Self::Stepwise(model) => model,
            Self::RandomFeature(model) => model.as_ref(),
            Self::Factory(model) => model.as_ref(),
        }
    }
    /// Borrow the native model mutably for transactional fit or append-and-refit updates.
    pub(crate) fn model_mut(&mut self) -> &mut dyn SurrogateModel {
        match self {
            Self::Linear(model) => model,
            Self::Polynomial(model) => model,
            Self::Gaussian(model) => model.as_mut(),
            Self::Radial(model) => model,
            Self::Kernel(model) => model,
            Self::SupportVector(model) => model,
            Self::Tree(model) => model,
            Self::Ensemble(model) => model,
            Self::Neural(model) => model.as_mut(),
            Self::Nonlinear(model) => model,
            Self::Stepwise(model) => model,
            Self::RandomFeature(model) => model.as_mut(),
            Self::Factory(model) => model.as_mut(),
        }
    }

    /// Carry the refit schedule of `previous` into the next fit when both hold the same family.
    /// Each family applies `SurrogateModel::carry_selection_from`; different families carry nothing.
    /// Boxed families call the method on the concrete model, because a box keeps the no-op default.
    pub(crate) fn carry_selection_from(&mut self, previous: &Self) {
        match (self, previous) {
            (Self::Linear(model), Self::Linear(p)) => model.carry_selection_from(p),
            (Self::Polynomial(model), Self::Polynomial(p)) => model.carry_selection_from(p),
            (Self::Gaussian(model), Self::Gaussian(p)) => {
                model.as_mut().carry_selection_from(p.as_ref())
            }
            (Self::Radial(model), Self::Radial(p)) => model.carry_selection_from(p),
            (Self::Kernel(model), Self::Kernel(p)) => model.carry_selection_from(p),
            (Self::SupportVector(model), Self::SupportVector(p)) => model.carry_selection_from(p),
            (Self::Tree(model), Self::Tree(p)) => model.carry_selection_from(p),
            (Self::Ensemble(model), Self::Ensemble(p)) => model.carry_selection_from(p),
            (Self::Neural(model), Self::Neural(p)) => {
                model.as_mut().carry_selection_from(p.as_ref())
            }
            (Self::Nonlinear(model), Self::Nonlinear(p)) => model.carry_selection_from(p),
            (Self::Stepwise(model), Self::Stepwise(p)) => model.carry_selection_from(p),
            (Self::RandomFeature(model), Self::RandomFeature(p)) => {
                model.as_mut().carry_selection_from(p.as_ref())
            }
            (Self::Factory(model), Self::Factory(p)) => {
                model.as_mut().carry_selection_from(p.as_ref())
            }
            _ => {}
        }
    }
}

/// Canonical names of `neural connections`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const NEURAL_CONNECTIONS_NAMES: &[&str] = &["feed-forward", "cascade-forward"];

/// Canonical names of `neural activation`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const NEURAL_ACTIVATION_NAMES: &[&str] = &["tanh", "logistic", "relu", "identity"];

/// Canonical names of `radial basis`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const RADIAL_BASIS_NAMES: &[&str] = &[
    "gaussian",
    "inverse-multiquadric",
    "multiquadric",
    "linear",
    "cubic",
    "thin-plate-spline",
];

/// Canonical names of `radial polynomial tail`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const RADIAL_POLYNOMIAL_TAIL_NAMES: &[&str] = &["none", "constant", "linear"];

/// Canonical names of `surrogate kind`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const SURROGATE_KIND_NAMES: &[&str] = &[
    "linear",
    "polynomial",
    "gaussian-process",
    "radial-basis",
    "kernel-ridge",
    "support-vector-regression",
    "regression-tree",
    "neural-network",
    "nonlinear",
    "stepwise-linear",
    "random-feature-kernel",
    "regression-factory",
    "ensemble-tree",
];

/// Construct a native family with explicit named controls and unchanged native defaults.
pub(crate) fn construct(kind: &str, dictionary: Option<&Value>) -> BridgeResult<NativeFamily> {
    match designopt_core::choice!(kind, SURROGATE_KIND_NAMES) {
        Some("linear") => {
            let mut options = LinearOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "include_intercept" => options.include_intercept = checked_extract(value)?,
                        "ridge" => options.ridge = checked_extract(value)?,
                        "relative_tolerance" => {
                            options.relative_tolerance = checked_extract(value)?
                        }
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown linear option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeFamily::Linear(LinearSurrogate::new(options)))
        }
        Some("polynomial") => {
            let mut options = PolynomialOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "degree" => options.degree = checked_extract(value)?,
                        "maximum_terms" => options.maximum_terms = checked_extract(value)?,
                        "maximum_feature_bytes" => {
                            options.maximum_feature_bytes = checked_extract(value)?
                        }
                        "ridge" => options.ridge = checked_extract(value)?,
                        "relative_tolerance" => {
                            options.relative_tolerance = checked_extract(value)?
                        }
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown polynomial option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeFamily::Polynomial(PolynomialSurrogate::new(options)))
        }
        Some("gaussian-process") => super::gaussian_optimizer::construct_model(dictionary),
        Some("radial-basis") => {
            let mut options = RadialBasisOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "basis" => {
                            options.basis = match designopt_core::choice!(
                                checked_extract::<String>(value)?.as_str(),
                                RADIAL_BASIS_NAMES
                            ) {
                                Some("gaussian") => RadialBasis::Gaussian,
                                Some("inverse-multiquadric") => RadialBasis::InverseMultiquadric,
                                Some("multiquadric") => RadialBasis::Multiquadric,
                                Some("linear") => RadialBasis::Linear,
                                Some("cubic") => RadialBasis::Cubic,
                                Some("thin-plate-spline") => RadialBasis::ThinPlateSpline,
                                _ => {
                                    return Err(BridgeError::invalid(
                                        designopt_core::choice_names::unknown_choice(
                                            "radial basis",
                                            value.as_text()?,
                                            RADIAL_BASIS_NAMES,
                                        ),
                                    ));
                                }
                            }
                        }
                        "tail" => {
                            options.tail = match designopt_core::choice!(
                                checked_extract::<String>(value)?.as_str(),
                                RADIAL_POLYNOMIAL_TAIL_NAMES
                            ) {
                                Some("none") => RadialTail::None,
                                Some("constant") => RadialTail::Constant,
                                Some("linear") => RadialTail::Linear,
                                _ => {
                                    return Err(BridgeError::invalid(
                                        designopt_core::choice_names::unknown_choice(
                                            "radial polynomial tail",
                                            value.as_text()?,
                                            RADIAL_POLYNOMIAL_TAIL_NAMES,
                                        ),
                                    ));
                                }
                            }
                        }
                        "shape" => options.shape = checked_extract(value)?,
                        "smoothing" => options.smoothing = checked_extract(value)?,
                        "standardize" => options.standardize = checked_extract(value)?,
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown radial-basis option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeFamily::Radial(RadialBasisSurrogate::new(options)))
        }
        Some("kernel-ridge") => {
            let mut settings = KernelRidgeOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "alpha" => settings.alpha = checked_extract(value)?,
                        "gamma" => settings.gamma = checked_extract(value)?,
                        "degree" => settings.degree = checked_extract(value)?,
                        "coefficient" => settings.coefficient = checked_extract(value)?,
                        "standardize" => settings.standardize = checked_extract(value)?,
                        "kernel" => settings.kernel = parse_regression_kernel(value)?,
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown kernel_ridge option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeFamily::Kernel(KernelRidgeSurrogate::new(settings)))
        }
        Some("support-vector-regression") => {
            let mut settings = SupportVectorRegressionOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "c" => settings.c = checked_extract(value)?,
                        "epsilon" => settings.epsilon = checked_extract(value)?,
                        "gamma" => settings.gamma = checked_extract(value)?,
                        "degree" => settings.degree = checked_extract(value)?,
                        "coefficient" => settings.coefficient = checked_extract(value)?,
                        "standardize" => settings.standardize = checked_extract(value)?,
                        "maximum_iterations" => {
                            settings.maximum_iterations = checked_extract(value)?
                        }
                        "tolerance" => settings.tolerance = checked_extract(value)?,
                        "allow_nonconvergence" => {
                            settings.allow_nonconvergence = checked_extract(value)?
                        }
                        "retain_history" => settings.retain_history = checked_extract(value)?,
                        "kernel" => settings.kernel = parse_regression_kernel(value)?,
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown support_vector_regression option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeFamily::SupportVector(SupportVectorSurrogate::new(
                settings,
            )))
        }
        Some("regression-tree") => {
            let mut settings = RegressionTreeOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "seed" => settings.seed = checked_extract(value)?,
                        _ => {
                            if !tree_growth_option(&mut settings.tree, &name, value)? {
                                return Err(BridgeError::invalid(format!(
                                    "unknown regression_tree option: {name}"
                                )));
                            }
                        }
                    }
                }
            }
            Ok(NativeFamily::Tree(RegressionTreeSurrogate::new(settings)))
        }
        Some("neural-network") => {
            let mut settings = NeuralNetworkOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "hidden_layer_sizes" => {
                            settings.hidden_layer_sizes = checked_extract(value)?
                        }
                        "standardize_inputs" => {
                            settings.standardize_inputs = checked_extract(value)?
                        }
                        "standardize_outputs" => {
                            settings.standardize_outputs = checked_extract(value)?
                        }
                        "l2_regularization" => settings.l2_regularization = checked_extract(value)?,
                        "maximum_iterations" => {
                            settings.maximum_iterations = checked_extract(value)?
                        }
                        "gradient_tolerance" => {
                            settings.gradient_tolerance = checked_extract(value)?
                        }
                        "loss_tolerance" => settings.loss_tolerance = checked_extract(value)?,
                        "initial_weight_scale" => {
                            settings.initial_weight_scale = checked_extract(value)?
                        }
                        "seed" => settings.seed = checked_extract(value)?,
                        "memory" => settings.memory = checked_extract(value)?,
                        "initialize_output_least_squares" => {
                            settings.initialize_output_least_squares = checked_extract(value)?
                        }
                        "allow_nonconvergence" => {
                            settings.allow_nonconvergence = checked_extract(value)?
                        }
                        "retain_history" => settings.retain_history = checked_extract(value)?,
                        "validation_fraction" => {
                            settings.validation_fraction = checked_extract(value)?
                        }
                        "validation_patience" => {
                            settings.validation_patience = checked_extract(value)?
                        }
                        "activation" => {
                            settings.activation = match designopt_core::choice!(
                                checked_extract::<String>(value)?.as_str(),
                                NEURAL_ACTIVATION_NAMES
                            ) {
                                Some("tanh") => NeuralActivation::Tanh,
                                Some("logistic") => NeuralActivation::Logistic,
                                Some("relu") => NeuralActivation::Relu,
                                Some("identity") => NeuralActivation::Identity,
                                _ => {
                                    return Err(BridgeError::invalid(
                                        designopt_core::choice_names::unknown_choice(
                                            "neural activation",
                                            value.as_text()?,
                                            NEURAL_ACTIVATION_NAMES,
                                        ),
                                    ));
                                }
                            }
                        }
                        "connections" => {
                            settings.connections = match designopt_core::choice!(
                                value.as_text()?,
                                NEURAL_CONNECTIONS_NAMES
                            ) {
                                Some("feed-forward") => NeuralConnections::FeedForward,
                                Some("cascade-forward") => NeuralConnections::CascadeForward,
                                _ => {
                                    return Err(BridgeError::invalid(
                                        designopt_core::choice_names::unknown_choice(
                                            "neural connections",
                                            value.as_text()?,
                                            NEURAL_CONNECTIONS_NAMES,
                                        ),
                                    ));
                                }
                            }
                        }
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown neural_network option: {name}"
                            )));
                        }
                    }
                }
            }
            if settings.connections == NeuralConnections::CascadeForward
                && !dictionary
                    .map(|d| d.field("l2_regularization").map(|v| v.is_some()))
                    .transpose()?
                    .unwrap_or(false)
            {
                settings.l2_regularization = 0.0;
            }
            Ok(NativeFamily::Neural(Box::new(NeuralNetworkSurrogate::new(
                settings,
            ))))
        }
        Some("nonlinear") => {
            let mut settings = NonlinearOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "initial_parameters" => {
                            // A list of float lists gives one start per output. One float list: empty keeps
                            // the automatic start, a nonempty list is shared by every output.
                            let per_output = matches!(
                                value,
                                Value::List(items) if items.first().is_some_and(|item| {
                                    matches!(item, Value::List(_) | Value::RealArray { .. })
                                })
                            );
                            settings.initial_parameters = if per_output {
                                NonlinearInitialParameters::PerOutput(checked_extract(value)?)
                            } else {
                                let start: Vec<f64> = checked_extract(value)?;
                                if start.is_empty() {
                                    NonlinearInitialParameters::Automatic
                                } else {
                                    NonlinearInitialParameters::Shared(start)
                                }
                            };
                        }
                        "parameter_bounds" => settings.parameter_bounds = checked_extract(value)?,
                        "maximum_iterations" => {
                            settings.maximum_iterations = checked_extract(value)?
                        }
                        "gradient_tolerance" => {
                            settings.gradient_tolerance = checked_extract(value)?
                        }
                        "step_tolerance" => settings.step_tolerance = checked_extract(value)?,
                        "loss_tolerance" => settings.loss_tolerance = checked_extract(value)?,
                        "initial_damping" => settings.initial_damping = checked_extract(value)?,
                        "difference_step" => settings.difference_step = checked_extract(value)?,
                        "retain_history" => settings.retain_history = checked_extract(value)?,
                        "fit_failure_action" => {
                            settings.fit_failure_action = parse_failure_action(value)?
                        }
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown nonlinear option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeFamily::Nonlinear(NonlinearSurrogate::new(settings)))
        }
        Some("stepwise-linear") => {
            let mut settings = StepwiseLinearOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "p_enter" => settings.p_enter = checked_extract(value)?,
                        "p_remove" => settings.p_remove = checked_extract(value)?,
                        "retain_history" => settings.retain_history = checked_extract(value)?,
                        "workers" => settings.workers = worker_count(value)?,
                        "upper" => {
                            settings.upper = match designopt_core::choice!(
                                checked_extract::<String>(value)?.as_str(),
                                ["linear", "interactions"]
                            ) {
                                Some("linear") => StepwiseUpper::Linear,
                                Some("interactions") => StepwiseUpper::Interactions,
                                _ => {
                                    return Err(BridgeError::invalid(
                                        "upper must be linear or interactions",
                                    ));
                                }
                            }
                        }
                        "screening" => {
                            settings.screening = match designopt_core::choice!(
                                checked_extract::<String>(value)?.as_str(),
                                ["refit", "projection"]
                            ) {
                                Some("refit") => StepwiseScreening::Refit,
                                Some("projection") => StepwiseScreening::Projection,
                                _ => {
                                    return Err(BridgeError::invalid(
                                        "screening must be refit or projection",
                                    ));
                                }
                            }
                        }
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown stepwise_linear option: {name}"
                            )));
                        }
                    }
                }
            }
            if !(0.0 < settings.p_enter
                && settings.p_enter < settings.p_remove
                && settings.p_remove < 1.0)
            {
                return Err(BridgeError::invalid(
                    "stepwise thresholds require 0 < p_enter < p_remove < 1",
                ));
            }
            Ok(NativeFamily::Stepwise(StepwiseLinearSurrogate::new(
                settings,
            )))
        }
        Some("random-feature-kernel") => Ok(NativeFamily::RandomFeature(Box::new(
            RandomFeatureKernelSurrogate::new(random_feature_options(dictionary)?),
        ))),
        Some("regression-factory") => regression_factory(dictionary),
        Some("ensemble-tree") => {
            let mut settings = EnsembleTreeOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "trees" => settings.trees = checked_extract(value)?,
                        "bootstrap" => settings.bootstrap = checked_extract(value)?,
                        "seed" => settings.seed = checked_extract(value)?,
                        "workers" => settings.workers = worker_count(value)?,
                        "streams" => {
                            settings.streams = match designopt_core::choice!(
                                checked_extract::<String>(value)?.as_str(),
                                ["shared", "per-tree"]
                            ) {
                                Some("shared") => ForestStreams::Shared,
                                Some("per-tree") => ForestStreams::PerTree,
                                _ => {
                                    return Err(BridgeError::invalid(
                                        "forest streams must be shared or per-tree",
                                    ));
                                }
                            }
                        }
                        "tree" => {
                            // The forest draws from its own seed, so a tree has growth settings only.
                            for (name, value) in value.as_record()? {
                                if !tree_growth_option(&mut settings.tree, name, value)? {
                                    return Err(BridgeError::invalid(format!(
                                        "unknown ensemble_tree tree option: {name}"
                                    )));
                                }
                            }
                        }
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown ensemble_tree option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeFamily::Ensemble(EnsembleTreeSurrogate::new(settings)))
        }
        _ => Err(BridgeError::invalid(
            designopt_core::choice_names::unknown_choice(
                "surrogate kind",
                kind,
                SURROGATE_KIND_NAMES,
            ),
        )),
    }
}

/// Parse the distinct epsilon-insensitive random-feature learner, leaving kernel ridge options unchanged.
fn random_feature_options(dictionary: Option<&Value>) -> BridgeResult<RandomFeatureKernelOptions> {
    let mut settings = RandomFeatureKernelOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "kernel_scale" => settings.kernel_scale = checked_extract(value)?,
                "n_components" => settings.n_components = checked_extract(value)?,
                "regularization" => settings.regularization = checked_extract(value)?,
                "epsilon" => settings.epsilon = checked_extract(value)?,
                "maximum_iterations" => settings.maximum_iterations = checked_extract(value)?,
                "tolerance" => settings.tolerance = checked_extract(value)?,
                "seed" => settings.seed = checked_extract(value)?,
                "retain_history" => settings.retain_history = checked_extract(value)?,
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown random_feature_kernel option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Construct one supported factory base family from complete native estimator options.
fn factory_family(kind: &str, dictionary: Option<&Value>) -> BridgeResult<RegressionFactoryFamily> {
    let kind = designopt_core::choice!(
        kind,
        [
            "svm",
            "regression-tree",
            "ensemble-tree",
            "random-feature-kernel",
            "neural-network"
        ]
    )
    .unwrap_or(kind);
    if !matches!(
        kind,
        "regression-tree" | "ensemble-tree" | "random-feature-kernel" | "neural-network" | "svm"
    ) {
        return Err(BridgeError::invalid(
            "factory family must be regression-tree, ensemble-tree, random-feature-kernel, neural-network, or svm",
        ));
    }
    // The `svm` family holds the options of support-vector regression.
    let estimator = if kind == "svm" {
        "support-vector-regression"
    } else {
        kind
    };
    match construct(estimator, dictionary)? {
        NativeFamily::SupportVector(model) => Ok(RegressionFactoryFamily::Svm(model.options)),
        NativeFamily::Tree(model) => Ok(RegressionFactoryFamily::Tree(model.options)),
        NativeFamily::Ensemble(model) => Ok(RegressionFactoryFamily::Ensemble(model.options)),
        NativeFamily::RandomFeature(model) => Ok(RegressionFactoryFamily::Kernel(model.options)),
        NativeFamily::Neural(model) => Ok(RegressionFactoryFamily::Network(model.options)),
        _ => unreachable!("factory family names were checked before construction"),
    }
}

/// Parse automatic/default, explicit one-fit, or ordered-candidate factory policies.
/// Candidate dictionaries contain complete native settings for the chosen family; they are not sklearn parameter aliases.
fn regression_factory(dictionary: Option<&Value>) -> BridgeResult<NativeFamily> {
    let mut settings = RegressionFactoryOptions::default();
    let mut family = "regression-tree".to_owned();
    let mut estimator_options = None;
    let mut candidate_options = None;
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "family" => family = checked_extract(value)?,
                "search" => {
                    settings.search = match designopt_core::choice!(
                        checked_extract::<String>(value)?.as_str(),
                        ["auto", "none"]
                    ) {
                        Some("auto") => RegressionFactorySearch::Automatic,
                        Some("none") => RegressionFactorySearch::OneFit,
                        _ => {
                            return Err(BridgeError::invalid(
                                "factory search must be auto or none; use candidates for explicit ordered settings",
                            ));
                        }
                    }
                }
                "trials" => settings.trials = checked_extract(value)?,
                "folds" => settings.folds = checked_extract(value)?,
                "seed" => settings.seed = checked_extract(value)?,
                "retain_history" => settings.retain_history = checked_extract(value)?,
                "search_interval" => settings.search_interval = checked_extract(value)?,
                "workers" => settings.workers = worker_count(value)?,
                "estimator_options" => estimator_options = Some(value.clone()),
                "candidates" => candidate_options = Some(value),
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown regression-factory option: {name}"
                    )));
                }
            }
        }
    }
    settings.family = factory_family(&family, estimator_options.as_ref())?;
    if let Some(candidate_options) = candidate_options {
        if matches!(settings.search, RegressionFactorySearch::OneFit) {
            return Err(BridgeError::invalid(
                "factory candidates cannot be combined with search=none",
            ));
        }
        let mut candidates = Vec::new();
        for candidate in candidate_options.as_list()? {
            candidates.push(factory_family(&family, Some(candidate))?);
        }
        if candidates.is_empty() {
            return Err(BridgeError::invalid("factory candidates must be nonempty"));
        }
        settings.search = RegressionFactorySearch::Candidates(candidates);
    }
    Ok(NativeFamily::Factory(Box::new(
        RegressionFactorySurrogate::new(settings),
    )))
}

/// Parse the positive thread count of a native model option named `workers`. Zero is an input error.
pub(super) fn worker_count(value: &Value) -> BridgeResult<designopt_core::parallel::WorkerCount> {
    designopt_core::parallel::WorkerCount::new(checked_extract(value)?)
        .ok_or_else(|| BridgeError::invalid("workers must be a positive thread count"))
}

/// Canonical names of `regression kernel`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const REGRESSION_KERNEL_NAMES: &[&str] = &["linear", "radial-basis", "polynomial", "sigmoid"];

/// Parse a native regression kernel without changing kernel-specific numerical restrictions.
fn parse_regression_kernel(value: &Value) -> BridgeResult<RegressionKernel> {
    match designopt_core::choice!(
        checked_extract::<String>(value)?.as_str(),
        REGRESSION_KERNEL_NAMES
    ) {
        Some("linear") => Ok(RegressionKernel::Linear),
        Some("radial-basis") => Ok(RegressionKernel::RadialBasis),
        Some("polynomial") => Ok(RegressionKernel::Polynomial),
        Some("sigmoid") => Ok(RegressionKernel::Sigmoid),
        _ => Err(BridgeError::invalid(
            designopt_core::choice_names::unknown_choice(
                "regression kernel",
                value.as_text()?,
                REGRESSION_KERNEL_NAMES,
            ),
        )),
    }
}

/// Parse the explicit numerical recovery policy.
fn parse_failure_action(value: &Value) -> BridgeResult<FitFailureAction> {
    match designopt_core::choice!(
        checked_extract::<String>(value)?.as_str(),
        ["error", "fallback"]
    ) {
        Some("error") => Ok(FitFailureAction::Error),
        Some("fallback") => Ok(FitFailureAction::Fallback),
        _ => Err(BridgeError::invalid(
            "fit_failure_action must be error or fallback",
        )),
    }
}

/// Set one split or leaf option of a tree; return false for another name.
fn tree_growth_option(
    settings: &mut designopt_surrogate::TreeGrowthOptions,
    name: &str,
    value: &Value,
) -> BridgeResult<bool> {
    match name {
        "maximum_depth" => settings.maximum_depth = checked_extract(value)?,
        "minimum_samples_split" => settings.minimum_samples_split = checked_extract(value)?,
        "minimum_samples_leaf" => settings.minimum_samples_leaf = checked_extract(value)?,
        "maximum_features" => settings.maximum_features = checked_extract(value)?,
        "minimum_impurity_decrease" => settings.minimum_impurity_decrease = checked_extract(value)?,
        _ => return Ok(false),
    }
    Ok(true)
}
