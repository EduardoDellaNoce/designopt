//! Scoped native Gaussian likelihood probes and host optimizer reports.
use super::*;
#[path = "gaussian_optimizer_results.rs"]
mod results;
pub(super) use super::gaussian_options::construct_model;
pub(super) use results::fit_diagnostics;

/// Parse exact provider status and optional evidence. Actual native likelihood counts remain independent.
fn solution(value: &Value) -> BridgeResult<GaussianCovarianceSolution> {
    let entries = checked_fields(
        value,
        "Gaussian optimizer report field",
        &[
            "status",
            "log_parameters",
            "reported_objective",
            "reported_objective_calls",
            "iterations",
            "message",
        ],
    )?;
    let status = match designopt_core::choice!(
        field(value, "status")?.as_text()?,
        ["converged", "line-search-stopped", "nonconverged"]
    ) {
        Some("converged") => GaussianOptimizerStatus::Converged,
        Some("line-search-stopped") => GaussianOptimizerStatus::LineSearchStopped,
        Some("nonconverged") => GaussianOptimizerStatus::Nonconverged,
        _ => {
            return Err(BridgeError::invalid(
                "Gaussian optimizer status must be converged, line_search_stopped, or nonconverged",
            ));
        }
    };
    let mut result = GaussianCovarianceSolution {
        status,
        log_parameters: None,
        reported_objective: None,
        reported_objective_calls: None,
        iterations: None,
        message: None,
    };
    for (name, value) in entries {
        match name.as_str() {
            "status" => {}
            "log_parameters" => result.log_parameters = optional_vector(Some(value))?,
            "reported_objective" => result.reported_objective = checked_extract(value)?,
            "reported_objective_calls" => result.reported_objective_calls = checked_extract(value)?,
            "iterations" => result.iterations = checked_extract(value)?,
            "message" => result.message = checked_extract(value)?,
            _ => unreachable!(),
        }
    }
    Ok(result)
}

/// Borrow the current native likelihood problem only while the host optimizer callback runs.
struct GaussianServices<'a, 'b> {
    problem: &'a mut GaussianCovarianceProblem<'b>,
}
impl ScopeServices for GaussianServices<'_, '_> {
    /// `likelihood` accepts a real log-parameter vector and returns a scalar.
    /// `likelihood_gradient` accepts {parameters,gradient?} and returns {value,gradient}; all probes use native counters.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        match service {
            "likelihood" => {
                let parameters = vector(args)?;
                Ok(Value::Real(
                    self.problem.objective.evaluate(parameters.view())?,
                ))
            }
            "likelihood_gradient" => {
                checked_fields(
                    args,
                    "Gaussian optimizer query field",
                    &["parameters", "gradient"],
                )?;
                let parameters = vector(field(args, "parameters")?)?;
                let value = self.problem.objective.evaluate(parameters.view())?;
                let wants_gradient = args
                    .field("gradient")?
                    .map(Value::as_bool)
                    .transpose()?
                    .unwrap_or(false);
                let gradient = if wants_gradient {
                    self.problem.objective.gradient(parameters.view())?
                } else {
                    None
                };
                Ok(Value::Record(vec![
                    ("value".into(), Value::Real(value)),
                    ("gradient".into(), gradient.to_value()),
                ]))
            }
            _ => Err(BridgeError::new(
                crate::ErrorKind::Unsupported,
                format!("unknown Gaussian optimizer service: {service}"),
            )),
        }
    }
}

/// Return a separately configured Gaussian model. The previous successful fit stays native and unchanged.
fn with_gaussian_covariance_optimizer(
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let mut state = model_template(args.object("model")?, context)?;
    let _model_call = state.scoped_latch(&context.failure_latch);
    let NativeModelState::Native { family, session } = &mut state else {
        return Err(BridgeError::invalid(
            "covariance optimizer requires a gaussian-process surrogate",
        ));
    };
    let NativeFamily::Gaussian(model) = family.as_mut() else {
        return Err(BridgeError::invalid(
            "covariance optimizer requires a gaussian-process surrogate",
        ));
    };
    let name = args
        .get("name")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("python_covariance_optimizer");
    **model = if let Some(callback) = callback(args, "optimizer")? {
        let session = session.clone();
        (**model).clone().with_covariance_optimizer(
            name,
            move |problem: &mut GaussianCovarianceProblem<'_>| {
                let latch = session.borrow().clone();
                let result = (|| {
                    let controls = results::problem_controls(problem)?.to_value();
                    let mut services = GaussianServices { problem };
                    let result =
                        invoke_host(&callback, &latch, vec![controls], Some(&mut services))?;
                    solution(&result)
                })();
                host_result(&latch, result)
            },
        )?
    } else {
        (**model).clone().use_builtin_covariance_optimizer()
    };
    Ok(Value::Object(ObjectCell::new("Surrogate", state)))
}

/// Configure a native GP selection loss with copied complete original-order held-out matrices.
fn with_gaussian_selection_loss(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let mut state = model_template(args.object("model")?, context)?;
    let _model_call = state.scoped_latch(&context.failure_latch);
    let NativeModelState::Native { family, session } = &mut state else {
        return Err(BridgeError::invalid(
            "selection loss requires gaussian-process",
        ));
    };
    let NativeFamily::Gaussian(model) = family.as_mut() else {
        return Err(BridgeError::invalid(
            "selection loss requires gaussian-process",
        ));
    };
    let callback = args.callback("loss")?.clone();
    let session = session.clone();
    let name = args
        .get("name")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("python_gaussian_selection_loss");
    **model = (**model).clone().with_selection_loss(
        name,
        move |truth: ArrayView2<'_, f64>, prediction: ArrayView2<'_, f64>| {
            let latch = session.borrow().clone();
            host_result(
                &latch,
                invoke_host(
                    &callback,
                    &latch,
                    vec![truth.to_value(), prediction.to_value()],
                    None,
                )
                .and_then(|v| v.as_real()),
            )
        },
    )?;
    Ok(Value::Object(ObjectCell::new("Surrogate", state)))
}

/// Register the Gaussian-process (GP) callback configurators. The host reads likelihoods through scoped probes.
pub(super) fn register(registry: &mut Registry) {
    operation(
        registry,
        "with_gaussian_covariance_optimizer",
        "Clone a GP with a custom optimizer. Callback(controls,scope) returns the exact optimizer report; scope offers likelihood and likelihood_gradient.",
        const {
            &[
                required("model", ParamKind::Object),
                optional(
                    "optimizer",
                    ParamKind::Optional(&ParamKind::Callback),
                    "None",
                ),
                keyword("name", ParamKind::Text, "python_covariance_optimizer"),
            ]
        },
        with_gaussian_covariance_optimizer,
    );
    operation(
        registry,
        "with_gaussian_selection_loss",
        "Clone a GP with an explicit finite selection loss over held-out truth and prediction matrices.",
        const {
            &[
                required("model", ParamKind::Object),
                required("loss", ParamKind::Callback),
                keyword("name", ParamKind::Text, "python_gaussian_selection_loss"),
            ]
        },
        with_gaussian_selection_loss,
    );
}
