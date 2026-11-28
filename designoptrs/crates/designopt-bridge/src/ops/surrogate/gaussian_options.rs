//! Gaussian-process options. Defaults and search budgets come from the native type.
use super::*;
use designopt_core::choice_names::unknown_choice;
/// Canonical names of the native covariance families.
const KERNEL_NAMES: &[&str] = &[
    "squared_exponential",
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
];
/// Canonical names of the native trend families.
const BASIS_NAMES: &[&str] = &["zero", "constant", "linear", "quadratic"];
/// Canonical text values of `optimize_hyperparameters`: the whole selections (`all`, `auto`, `none`,
/// `off`) and the continuous settings. The names match under the choice-name rule of
/// `designopt_core::choice_names`, so `LENGTH-SCALE` selects `length_scale`.
const OPTIMIZATION_NAMES: &[&str] = &[
    "all",
    "auto",
    "none",
    "off",
    "length_scale",
    "signal",
    "noise",
    "shape",
];

/// Parse a maintained native covariance family name. Unknown names are errors.
pub(super) fn kernel(value: &Value) -> BridgeResult<designopt_surrogate::GaussianKernel> {
    use designopt_surrogate::GaussianKernel as K;
    let text = checked_extract::<String>(value)?;
    match designopt_core::choice!(text.as_str(), KERNEL_NAMES) {
        Some("squared_exponential") => Ok(K::SquaredExponential),
        Some("exponential") => Ok(K::Exponential),
        Some("matern32") => Ok(K::Matern32),
        Some("matern52") => Ok(K::Matern52),
        Some("rational_quadratic") => Ok(K::RationalQuadratic),
        _ => Err(BridgeError::invalid(unknown_choice(
            "Gaussian kernel",
            &text,
            KERNEL_NAMES,
        ))),
    }
}

/// Parse a maintained native trend family. Quadratic contains pure squares and no cross products.
pub(super) fn basis(value: &Value) -> BridgeResult<designopt_surrogate::GaussianBasis> {
    use designopt_surrogate::GaussianBasis as B;
    let text = checked_extract::<String>(value)?;
    match designopt_core::choice!(text.as_str(), BASIS_NAMES) {
        Some("zero") => Ok(B::Zero),
        Some("constant") => Ok(B::Constant),
        Some("linear") => Ok(B::Linear),
        Some("quadratic") => Ok(B::Quadratic),
        _ => Err(BridgeError::invalid(unknown_choice(
            "Gaussian mean basis",
            &text,
            BASIS_NAMES,
        ))),
    }
}

/// Parse optional scalar or aligned vector lengths. None and an empty vector request data-based initialization.
fn lengths(value: &Value) -> BridgeResult<Vec<f64>> {
    match value {
        Value::None => Ok(Vec::new()),
        Value::RealArray { shape, data } if shape.len() <= 1 => Ok(data.clone()),
        Value::Real(_) | Value::Int(_) | Value::UInt(_) => Ok(vec![value.as_real()?]),
        _ => checked_extract(value),
    }
}

/// Parse a master bool or target continuous-setting names. Discrete choices require candidate controls.
fn optimization(
    value: &Value,
    options: &mut designopt_surrogate::GaussianProcessOptions,
) -> BridgeResult<()> {
    if let Ok(flag) = checked_extract::<bool>(value) {
        options.optimize_hyperparameters = flag;
        return Ok(());
    }
    let names = if let Ok(name) = checked_extract::<String>(value) {
        vec![name]
    } else {
        checked_extract::<Vec<String>>(value)?
    };
    options.optimize_hyperparameters = true;
    options.optimize_length_scales = false;
    options.optimize_signal = false;
    options.optimize_noise = false;
    options.optimize_shape = false;
    for name in names {
        match designopt_core::choice!(name.as_str(), OPTIMIZATION_NAMES) {
            Some("all" | "auto") => {
                options.optimize_length_scales = true;
                options.optimize_signal = true;
                options.optimize_noise = true;
                options.optimize_shape = true;
            }
            Some("none" | "off") => {}
            Some("length_scale") => options.optimize_length_scales = true,
            Some("signal") => options.optimize_signal = true,
            Some("noise") => options.optimize_noise = true,
            Some("shape") => options.optimize_shape = true,
            _ => {
                return Err(BridgeError::invalid(format!(
                    "{}; continuous optimization changes only these settings, so use kernel_candidates or basis_candidates for family choices",
                    unknown_choice("optimize_hyperparameters", &name, OPTIMIZATION_NAMES)
                )));
            }
        }
    }
    Ok(())
}

/// Parse the positive thread count of the native fitting and prediction loops. Zero is an input error.
/// The count changes only the schedule, never a result (see `GaussianProcessOptions::workers`).
fn workers(value: &Value) -> BridgeResult<designopt_core::parallel::WorkerCount> {
    designopt_core::parallel::WorkerCount::new(checked_extract::<usize>(value)?)
        .ok_or_else(|| BridgeError::invalid("Gaussian-process workers must be positive"))
}

/// Parse typed nonrecursive recovery settings. Shared standardization and recovery policy cannot be overridden.
fn fallback(dictionary: &Value) -> BridgeResult<designopt_surrogate::GaussianFallbackOptions> {
    let mut result = designopt_surrogate::GaussianFallbackOptions::default();
    for (key, value) in dictionary.as_record()? {
        let name = key.clone();
        match name.as_str() {
            "kernel" => result.kernel = kernel(value)?,
            "basis" => result.basis = basis(value)?,
            "length_scales" => result.length_scales = lengths(value)?,
            "signal_standard_deviation" => {
                result.signal_standard_deviation = checked_extract(value)?
            }
            "noise_standard_deviation" => result.noise_standard_deviation = checked_extract(value)?,
            "noise_standard_deviation_lower_bound" => {
                result.noise_standard_deviation_lower_bound = checked_extract(value)?
            }
            "rational_quadratic_alpha" => result.rational_quadratic_alpha = checked_extract(value)?,
            "optimize_hyperparameters" => {
                let mut flags = designopt_surrogate::GaussianProcessOptions::default();
                optimization(value, &mut flags)?;
                result.optimize_hyperparameters = flags.optimize_hyperparameters;
                result.optimize_length_scales = flags.optimize_length_scales;
                result.optimize_signal = flags.optimize_signal;
                result.optimize_noise = flags.optimize_noise;
                result.optimize_shape = flags.optimize_shape;
            }
            "optimize_length_scales" => result.optimize_length_scales = checked_extract(value)?,
            "optimize_signal" => result.optimize_signal = checked_extract(value)?,
            "optimize_noise" => result.optimize_noise = checked_extract(value)?,
            "optimize_shape" => result.optimize_shape = checked_extract(value)?,
            "optimizer_starts" => result.optimizer_starts = checked_extract(value)?,
            _ => {
                return Err(BridgeError::invalid(format!(
                    "unknown or nonrecursive Gaussian fallback option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Construct a Gaussian process with exact native option parsing. Removed variance and bound controls are rejected.
pub(super) fn construct_model(dictionary: Option<&Value>) -> BridgeResult<NativeFamily> {
    let mut options = designopt_surrogate::GaussianProcessOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "kernel" => options.kernel = kernel(value)?,
                "basis" => options.basis = basis(value)?,
                // A list with a host callback is installed by the Surrogate constructor instead.
                "kernel_candidates" | "basis_candidates"
                    if value.as_list().is_ok_and(|entries| {
                        entries.iter().any(|e| matches!(e, Value::Callback(_)))
                    }) => {}
                "kernel_candidates" => {
                    options.kernel_candidates = if matches!(value, Value::None) {
                        None
                    } else {
                        Some(
                            value
                                .as_list()?
                                .iter()
                                .map(kernel)
                                .collect::<BridgeResult<Vec<_>>>()?,
                        )
                    }
                }
                "basis_candidates" => {
                    options.basis_candidates = if matches!(value, Value::None) {
                        None
                    } else {
                        Some(
                            value
                                .as_list()?
                                .iter()
                                .map(basis)
                                .collect::<BridgeResult<Vec<_>>>()?,
                        )
                    }
                }
                "length_scales" => options.length_scales = lengths(value)?,
                "signal_standard_deviation" => {
                    options.signal_standard_deviation = checked_extract(value)?
                }
                "noise_standard_deviation" => {
                    options.noise_standard_deviation = checked_extract(value)?
                }
                "noise_standard_deviation_lower_bound" => {
                    options.noise_standard_deviation_lower_bound = checked_extract(value)?
                }
                "rational_quadratic_alpha" => {
                    options.rational_quadratic_alpha = checked_extract(value)?
                }
                "standardize" => options.standardize = checked_extract(value)?,
                "uncertainty_kind" => {
                    options.uncertainty_kind = match designopt_core::choice!(
                        checked_extract::<String>(value)?.as_str(),
                        ["latent", "response"]
                    ) {
                        Some("latent") => designopt_surrogate::UncertaintyKind::Latent,
                        Some("response") => designopt_surrogate::UncertaintyKind::Response,
                        _ => {
                            return Err(BridgeError::invalid(
                                "uncertainty_kind must be response or latent",
                            ));
                        }
                    }
                }
                "optimize_hyperparameters" => optimization(value, &mut options)?,
                "optimize_length_scales" => {
                    options.optimize_length_scales = checked_extract(value)?
                }
                "optimize_signal" => options.optimize_signal = checked_extract(value)?,
                "optimize_noise" => options.optimize_noise = checked_extract(value)?,
                "optimize_shape" => options.optimize_shape = checked_extract(value)?,
                "optimizer_starts" => options.optimizer_starts = checked_extract(value)?,
                "seed" => options.seed = checked_extract(value)?,
                "maximum_search_iterations" => {
                    options.maximum_search_iterations = checked_extract(value)?
                }
                "search_step_tolerance" => options.search_step_tolerance = checked_extract(value)?,
                "fit_failure_action" => {
                    options.fit_failure_action = match designopt_core::choice!(
                        checked_extract::<String>(value)?.as_str(),
                        ["error", "fallback"]
                    ) {
                        Some("error") => designopt_surrogate::FitFailureAction::Error,
                        Some("fallback") => designopt_surrogate::FitFailureAction::Fallback,
                        _ => {
                            return Err(BridgeError::invalid(
                                "fit_failure_action must be error or fallback",
                            ));
                        }
                    }
                }
                "fallback_options" => options.fallback_options = fallback(value)?,
                "model_selection_folds" => options.model_selection_folds = checked_extract(value)?,
                "maximum_model_selection_fits" => {
                    options.maximum_model_selection_fits = checked_extract(value)?
                }
                "model_selection_weights" => {
                    options.model_selection_weights = if matches!(value, Value::None) {
                        None
                    } else {
                        Some(vector(value)?)
                    }
                }
                "model_selection_plan" => {
                    options.model_selection_plan = if matches!(value, Value::None) {
                        None
                    } else {
                        Some(super::model_selection::plan_value(value)?)
                    };
                }
                "retain_history" => options.retain_history = checked_extract(value)?,
                "covariance_callback_rows" => {
                    options.covariance_callback_rows = checked_extract(value)?
                }
                "workers" => options.workers = workers(value)?,
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown Gaussian-process option: {name}"
                    )));
                }
            }
        }
    }
    Ok(NativeFamily::Gaussian(Box::new(
        designopt_surrogate::GaussianProcessSurrogate::new(options),
    )))
}
