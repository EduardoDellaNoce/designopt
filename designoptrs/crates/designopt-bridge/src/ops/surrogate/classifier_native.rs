//! Native classifier family options and unchanged native diagnostic fields.
use super::*;
#[derive(Clone)]
pub(in crate::ops::surrogate) enum NativeClassifier {
    Svm(Box<SvmClassifier>),
    Logistic(Box<LogisticClassifier>),
}

/// Read the SVM hyperparameter-search validation record.
///
/// Input: `{method: "k-fold", fold_count = 5, repartition = false}`, `{method: "holdout", fraction,
/// repartition = false}`, or `{method: "partition", folds}` with one zero-based fold per training row.
/// Output: the native validation; the native fit checks the domains (`fold_count >= 2`, `fraction`
/// in (0, 1), folds that each validate once). Errors: an unknown method, a key of another method, or
/// a missing required key.
fn search_validation(value: &Value) -> BridgeResult<SvmSearchValidation> {
    let method = value
        .field("method")?
        .map(checked_extract::<String>)
        .transpose()?
        .unwrap_or_else(|| "k-fold".into());
    let keys: &[&str] =
        match designopt_core::choice!(method.as_str(), ["k-fold", "holdout", "partition"]) {
            Some("k-fold") => &["method", "fold_count", "repartition"],
            Some("holdout") => &["method", "fraction", "repartition"],
            Some("partition") => &["method", "folds"],
            _ => {
                return Err(BridgeError::invalid(
                    "search_validation method must be k-fold, holdout, or partition",
                ));
            }
        };
    Args::options(value, "SVM search validation", keys)?;
    let required = |name: &str| {
        value.field(name)?.ok_or_else(|| {
            BridgeError::invalid(format!("{method} search_validation requires {name}"))
        })
    };
    let repartition = value
        .field("repartition")?
        .map(checked_extract::<bool>)
        .transpose()?
        .unwrap_or(false);
    Ok(
        match designopt_core::choice!(method.as_str(), ["k-fold", "holdout"]) {
            Some("k-fold") => SvmSearchValidation::KFold {
                fold_count: value
                    .field("fold_count")?
                    .map(checked_extract::<usize>)
                    .transpose()?
                    .unwrap_or(5),
                repartition,
            },
            Some("holdout") => SvmSearchValidation::Holdout {
                fraction: checked_extract(required("fraction")?)?,
                repartition,
            },
            _ => SvmSearchValidation::Partition {
                folds: ndarray::Array1::from_vec(checked_extract::<Vec<usize>>(required(
                    "folds",
                )?)?),
            },
        },
    )
}

/// Construct the chosen native classifier with exact family-specific controls.
pub(super) fn construct_classifier(
    kind: &str,
    options: Option<&Value>,
) -> BridgeResult<NativeClassifier> {
    let inner = match designopt_core::choice!(kind, ["svm", "logistic"]) {
        Some("svm") => {
            let mut settings = SvmClassifierOptions::default();
            if let Some(options) = options {
                for (key, value) in options.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "kernel" => {
                            settings.kernel = match designopt_core::choice!(
                                checked_extract::<String>(value)?.as_str(),
                                ["linear", "radial-basis", "polynomial"]
                            ) {
                                Some("linear") => RegressionKernel::Linear,
                                Some("radial-basis") => RegressionKernel::RadialBasis,
                                Some("polynomial") => RegressionKernel::Polynomial,
                                _ => {
                                    return Err(BridgeError::invalid(
                                        "SVM kernel must be linear, radial_basis, or polynomial",
                                    ));
                                }
                            }
                        }
                        "c" => settings.c = checked_extract(value)?,
                        "gamma" => settings.gamma = checked_extract(value)?,
                        "hyperparameter_trials" => {
                            settings.hyperparameter_trials = checked_extract(value)?
                        }
                        "search_seed" => settings.search_seed = checked_extract(value)?,
                        "degree" => settings.degree = checked_extract(value)?,
                        "coefficient" => settings.coefficient = checked_extract(value)?,
                        "standardize" => settings.standardize = checked_extract(value)?,
                        "balance_classes" => settings.balance_classes = checked_extract(value)?,
                        "nu" => settings.nu = checked_extract(value)?,
                        "tolerance" => settings.tolerance = checked_extract(value)?,
                        "maximum_iterations" => {
                            settings.maximum_iterations = checked_extract(value)?
                        }
                        "allow_nonconvergence" => {
                            settings.allow_nonconvergence = checked_extract(value)?
                        }
                        "retain_history" => settings.retain_history = checked_extract(value)?,
                        "workers" => settings.workers = super::construct::worker_count(value)?,
                        "search_validation" => {
                            settings.search_validation = search_validation(value)?
                        }
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown SVM classifier option: {name}"
                            )));
                        }
                    }
                }
            }
            NativeClassifier::Svm(Box::new(SvmClassifier::new(settings)))
        }
        Some("logistic") => {
            let mut settings = LogisticOptions::default();
            if let Some(options) = options {
                for (key, value) in options.as_record()? {
                    let name = key.clone();
                    match name.as_str() {
                        "ridge" => settings.ridge = checked_extract(value)?,
                        "maximum_iterations" => {
                            settings.maximum_iterations = checked_extract(value)?
                        }
                        "gradient_tolerance" => {
                            settings.gradient_tolerance = checked_extract(value)?
                        }
                        "standardize" => settings.standardize = checked_extract(value)?,
                        "balance_classes" => settings.balance_classes = checked_extract(value)?,
                        "retain_history" => settings.retain_history = checked_extract(value)?,
                        _ => {
                            return Err(BridgeError::invalid(format!(
                                "unknown logistic classifier option: {name}"
                            )));
                        }
                    }
                }
            }
            NativeClassifier::Logistic(Box::new(LogisticClassifier::new(settings)))
        }
        _ => {
            return Err(BridgeError::invalid(
                "classifier kind must be svm or logistic",
            ));
        }
    };
    Ok(inner)
}

/// Copy all native classifier fit evidence. Unfitted state remains None.
pub(super) fn diagnostics_native(model: &NativeClassifier) -> BridgeResult<Option<Record>> {
    let mut result = Record::new();
    match model {
        NativeClassifier::Svm(model) => {
            let Some(record) = &model.diagnostics else {
                return Ok(None);
            };
            result.set_item("kind", "svm")?;
            result.set_item("converged", record.converged)?;
            result.set_item("iterations", record.iterations)?;
            result.set_item("kkt_gap", record.kkt_gap)?;
            result.set_item("dual_objective", record.dual_objective)?;
            result.set_item("equality_residual", record.equality_residual)?;
            result.set_item("one_class_label", record.one_class_label)?;
            result.set_item("gap_history", record.gap_history.clone())?;
            result.set_item("support_vectors", record.support_vectors)?;
            result.set_item("box_constraint", record.box_constraint)?;
            result.set_item("kernel_scale", record.kernel_scale)?;
            result.set_item("search_score", record.search_score)?;
            result.set_item("training_score", record.training_score)?;
            result.set_item("search_trials", record.search_trials)?;
            result.set_item("estimator_fits", record.estimator_fits)?;
            result.set_item("folds", record.folds.as_ref().map(|folds| folds.to_value()))?;
        }
        NativeClassifier::Logistic(model) => {
            let Some(record) = &model.diagnostics else {
                return Ok(None);
            };
            result.set_item("kind", "logistic")?;
            result.set_item("converged", record.converged)?;
            result.set_item("iterations", record.iterations)?;
            result.set_item("gradient_norm", record.gradient_norm)?;
            result.set_item("objective_history", record.objective_history.clone())?;
            result.set_item("constant_class", record.constant_class)?;
        }
    }
    Ok(Some(result))
}
impl ClassifierModel for NativeClassifier {
    /// Classify finite sample-major designs through the selected native family.
    fn classify(
        &self,
        samples: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<designopt_surrogate::ClassificationPrediction> {
        match self {
            Self::Svm(model) => model.classify(samples),
            Self::Logistic(model) => model.classify(samples),
        }
    }
}

impl designopt_surrogate::TrainableClassifier for NativeClassifier {
    /// Fit Boolean labels and explicit weights without changing their native numerical semantics.
    fn fit_labels(
        &mut self,
        samples: ndarray::ArrayView2<'_, f64>,
        labels: ndarray::ArrayView1<'_, bool>,
        weights: Option<ndarray::ArrayView1<'_, f64>>,
    ) -> designopt_core::Result<()> {
        match self {
            Self::Svm(model) => model.fit(samples, labels, weights),
            Self::Logistic(model) => model.fit(samples, labels, weights),
        }
    }
}
