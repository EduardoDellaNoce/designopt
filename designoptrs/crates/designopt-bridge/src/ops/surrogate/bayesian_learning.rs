//! Native per-output Bayesian uncertainty learning and scoped batch acquisition probes.
use super::*;
use designopt_core::choice_names::unknown_choice;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Canonical names of the `nonconvergence` option.
const NONCONVERGENCE: &[&str] = &["use-candidate", "error"];

#[path = "bayesian_learning_results.rs"]
mod results;

/// Parse complete native Bayesian strategy options. The default ten starts remains distinct from physical batch caps.
fn options(value: Option<&Value>) -> BridgeResult<BayesianWorkflowOptions> {
    let mut result = BayesianWorkflowOptions::default();
    if let Some(value) = value {
        for (name, value) in Args::options(
            value,
            "Bayesian strategy",
            &[
                "starts_per_output",
                "optimizer",
                "retain_diagnostics",
                "nonconvergence",
            ],
        )? {
            match name.as_str() {
                "starts_per_output" => result.starts_per_output = checked_extract(value)?,
                "optimizer" => {
                    result.optimizer = super::acquisition::optimizer_options(Some(value))?
                }
                "retain_diagnostics" => result.retain_diagnostics = checked_extract(value)?,
                "nonconvergence" => {
                    let given = value.as_text()?;
                    result.nonconvergence = match designopt_core::choice!(given, NONCONVERGENCE) {
                        Some("use-candidate") => SamplingNonconvergence::UseCandidate,
                        Some("error") => SamplingNonconvergence::Error,
                        _ => {
                            return Err(BridgeError::invalid(unknown_choice(
                                "nonconvergence",
                                given,
                                NONCONVERGENCE,
                            )));
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    Ok(result)
}
/// Parse an exact full-batch optimizer report. Missing convergence and reported work stay unavailable.
fn batch(value: &Value) -> BridgeResult<BayesianOptimizationBatch> {
    let entries = checked_fields(
        value,
        "Bayesian optimizer report field",
        &[
            "designs",
            "objective",
            "converged",
            "reported_query_rows",
            "iterations",
            "status_codes",
            "trials",
        ],
    )?;
    let mut result = BayesianOptimizationBatch::coordinates(matrix(field(value, "designs")?)?);
    for (name, value) in entries {
        match name.as_str() {
            "designs" => {}
            "objective" => result.objective = optional_vector(Some(value))?,
            "converged" => result.converged = checked_extract(value)?,
            "reported_query_rows" => result.reported_query_rows = checked_extract(value)?,
            "iterations" => result.iterations = checked_extract(value)?,
            "status_codes" => result.status_codes = checked_extract(value)?,
            "trials" => {
                result.trials = if matches!(value, Value::None) {
                    None
                } else {
                    Some(
                        value
                            .as_list()?
                            .iter()
                            .map(super::surrogate_optimal_sampling::trial_value)
                            .collect::<BridgeResult<_>>()?,
                    )
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(result)
}
struct BatchServices<'a, 'b> {
    problem: &'a mut BayesianOptimizationProblem<'b>,
}
impl ScopeServices for BatchServices<'_, '_> {
    /// Request `acquisition` with a real matrix. Return scores from the original native counted problem.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        if service != "acquisition" {
            return Err(BridgeError::invalid(
                "Bayesian optimizer scope supports acquisition",
            ));
        }
        let rows = matrix(args)?;
        Ok(self.problem.acquisition.evaluate(rows.view())?.into_value())
    }
}
/// Grow and clip a supplied initial region through the same native core geometry routine.
fn grown_initial_sampling_region(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let bounds = bounds_value(args.required("bounds")?)?;
    let region = args
        .optional("initial_region")
        .map(bounds_value)
        .transpose()?;
    Ok(Value::Object(ObjectCell::new(
        "DesignBox",
        designopt_surrogate::grown_initial_sampling_region(
            &bounds,
            region.as_ref(),
            defaulted(args, "growth", 0.1)?,
        )?,
    )))
}
/// Run the exact native Bayesian lifecycle with optional sampler and scoped full-batch optimizer.
fn train_bayesian_workflow(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let model = model_template(args.object("model")?, context)?;
    let _model_call = model.scoped_latch(&context.failure_latch);
    let evaluator = args.callback("evaluate")?.clone();
    let bounds = bounds_value(args.required("bounds")?)?;
    let settings = options(args.optional("strategy_options"))?;
    let options = super::workflow_options::workflow_options_from(
        settings.learning_options(),
        args.optional("options"),
    )?;
    let mode = args
        .get("initialization")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("sample");
    let mode = designopt_core::choice!(mode, ["sample"]).unwrap_or(mode);
    let x = optional_matrix(args.optional("initial_designs"))?;
    let y = optional_matrix(args.optional("initial_measures"))?;
    let region = args
        .optional("initial_region")
        .map(bounds_value)
        .transpose()?;
    let growth = args
        .optional("initial_region_growth")
        .map(Value::as_real)
        .transpose()?;
    if mode != "sample" && growth.is_some() {
        return Err(BridgeError::invalid(
            "initial_sampler and initial_region_growth require initialization=sample",
        ));
    }
    let initial = match (mode, x, y, region) {
        ("sample", None, None, region) => LearningWorkflowInitialization::Sample {
            region: Some(designopt_surrogate::grown_initial_sampling_region(
                &bounds,
                region.as_ref(),
                growth.unwrap_or(0.1),
            )?),
        },
        ("model", None, None, None) => LearningWorkflowInitialization::Model(model.clone()),
        ("designs", Some(x), None, None) => LearningWorkflowInitialization::Designs(x),
        ("observations", Some(samples), Some(measures), None) => {
            LearningWorkflowInitialization::Observations { samples, measures }
        }
        _ => {
            return Err(BridgeError::invalid(
                "initialization requires sample with optional region, model without arrays, designs with initial_designs, or observations with initial_designs and initial_measures",
            ));
        }
    };
    let sampler = callback(args, "sampler")?;
    let optimizer = callback(args, "optimizer")?;
    let latch = context.failure_latch.clone();
    let mut sample = |region: &designopt_core::DesignBox, count: usize, _: &mut dyn RngCore| {
        host_result(
            &latch,
            invoke_host(
                sampler.as_ref().expect("installed sampler"),
                &latch,
                vec![
                    Value::Object(ObjectCell::new("DesignBox", region.clone())),
                    count.to_value(),
                ],
                None,
            )
            .and_then(|v| matrix(&v)),
        )
    };
    let mut optimize = |problem: &mut BayesianOptimizationProblem<'_>, _: &mut dyn RngCore| {
        let result = (|| {
            let arguments = vec![
                problem.starts.to_value(),
                Value::Object(ObjectCell::new("DesignBox", problem.bounds.clone())),
                super::surrogate_optimal_sampling::optimizer_controls(problem.options)?.to_value(),
            ];
            let mut services = BatchServices { problem };
            batch(&invoke_host(
                optimizer.as_ref().expect("installed optimizer"),
                &latch,
                arguments,
                Some(&mut services),
            )?)
        })();
        host_result(&latch, result)
    };
    let mut strategy = BayesianWorkflowStrategy {
        options: settings,
        ..Default::default()
    };
    if sampler.is_some() {
        strategy.sampler = Some(&mut sample);
    }
    if optimizer.is_some() {
        strategy.optimizer = Some(&mut optimize);
    }
    let state = |records: &Vec<BayesianOutputSelection>| results::bayesian_state_result(records);
    let mut rng = ChaCha8Rng::seed_from_u64(defaulted(args, "seed", 0u64)?);
    let record =
        super::learning_workflow::with_callbacks(args, context, &options, &state, |callbacks| {
            Ok(designopt_surrogate::train_learning_workflow(
                || Ok(model.clone()),
                |rows| super::learning::evaluate(&evaluator, &latch, rows),
                &bounds,
                initial,
                &mut strategy,
                &options,
                callbacks,
                &mut rng,
            )?)
        })?;
    Ok(super::workflow_results::workflow_with_state(record, latch, &state)?.into_value())
}
/// Register the native Bayesian lifecycle and initial-region geometry handlers.
pub(super) fn register(registry: &mut Registry) {
    operation(
        registry,
        "grown_initial_sampling_region",
        "Grow each initial-region face by a nonnegative fraction of domain widths and clip natively.",
        const {
            &[
                required("bounds", ParamKind::Object),
                optional(
                    "initial_region",
                    ParamKind::Optional(&ParamKind::Object),
                    "None",
                ),
                optional("growth", ParamKind::Real, "0.1"),
            ]
        },
        grown_initial_sampling_region,
    );
    operation(
        registry,
        "train_bayesian_workflow",
        "Native per-output uncertainty lifecycle with full start batches, native refinement, optional collaborators, snapshots, and exact work evidence.",
        const {
            &[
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
                keyword(
                    "initial_region_growth",
                    ParamKind::Optional(&ParamKind::Real),
                    "None",
                ),
                keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword(
                    "strategy_options",
                    ParamKind::Optional(&ParamKind::Record),
                    "None",
                ),
                keyword("callbacks", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword("sampler", ParamKind::Optional(&ParamKind::Callback), "None"),
                keyword(
                    "optimizer",
                    ParamKind::Optional(&ParamKind::Callback),
                    "None",
                ),
                keyword("seed", ParamKind::UInt, "0"),
            ]
        },
        train_bayesian_workflow,
    );
}
