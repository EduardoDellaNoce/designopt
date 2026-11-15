//! Native comparison batches, actual executed options, and scientific summaries.
//!
//! The initial bridge scope excludes table IO. Every included batch executes native algorithms.

use super::components::{layout, prepared_regions};
use super::evaluators::Evaluator;
use super::regions::regions_value;
use super::shared::*;
use crate::ops::evidence::to_value;
use crate::*;
use designopt_sso::batch::*;
use designopt_sso::{BoxSsoOptions, components::ComponentSsoOptions};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Construct checked optional common limits. Zero iteration/evaluation caps remain valid native controls.
fn limits_new(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let limits = BatchCaseLimits {
        sample_count: args.optional("sample_count").map(read).transpose()?,
        maximum_iterations: args.optional("maximum_iterations").map(read).transpose()?,
        maximum_function_evaluations: args
            .optional("maximum_function_evaluations")
            .map(read)
            .transpose()?,
    };
    limits.validate()?;
    Ok(Value::Object(ObjectCell::new("BatchCaseLimits", limits)))
}
macro_rules! limit_getter {
    ($function:ident,$field:ident) => {
        /// Return a configured native common limit or None when disabled.
        fn $function(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
            object.with::<BatchCaseLimits, _>(|value| to_value(&value.$field))
        }
    };
}
limit_getter!(sample_count, sample_count);
limit_getter!(maximum_iterations, maximum_iterations);
limit_getter!(maximum_function_evaluations, maximum_function_evaluations);
/// Parse identity, optional reference, and options. Validate unknown fields before any model work.
fn case_fields(value: &Value) -> BridgeResult<(String, Option<String>, Option<&Value>)> {
    for (key, _) in value.as_record()? {
        if !["id", "reference_id", "options"].contains(&key.as_str()) {
            return Err(BridgeError::invalid("unknown batch case field"));
        }
    }
    Ok((
        read(required(value, "id")?)?,
        value
            .field("reference_id")?
            .map(read::<Option<String>>)
            .transpose()?
            .flatten(),
        value
            .field("options")?
            .filter(|value| !matches!(value, Value::None)),
    ))
}
/// Parse complete box options through the same strict standalone conversion boundary.
fn box_cases(value: &Value) -> BridgeResult<Vec<BatchCase<BoxSsoOptions>>> {
    value
        .as_list()?
        .iter()
        .map(|value| {
            let (id, reference, options) = case_fields(value)?;
            Ok(BatchCase::new(
                id,
                reference,
                super::sso::sso_options(options)?,
            )?)
        })
        .collect()
}
/// Parse complete component options through the same strict native phase-planning boundary.
fn component_cases(value: &Value) -> BridgeResult<Vec<BatchCase<ComponentSsoOptions>>> {
    value
        .as_list()?
        .iter()
        .map(|value| {
            let (id, reference, options) = case_fields(value)?;
            Ok(BatchCase::new(
                id,
                reference,
                super::components::sso_options(options)?,
            )?)
        })
        .collect()
}
/// Emit only native changed-setting and newly-equalized-case warning evidence.
/// Without case limits, both diagnostic lists are empty, so no warning is emitted.
fn warn_limits(context: &mut CallContext, diagnostics: &BatchCaseLimitDiagnostics) {
    if !diagnostics.changed_cases.is_empty() {
        context.warn("CaseLimitsWarning",format!("case_limits changed the executed settings of cases {}. executed_options records the settings that ran.",diagnostics.changed_cases.join(", ")));
    }
    if !diagnostics.equalized_cases.is_empty() {
        let pairs = diagnostics
            .equalized_cases
            .iter()
            .map(|(first, second)| format!("{first} and {second}"))
            .collect::<Vec<_>>()
            .join("; ");
        context.warn("CaseLimitsWarning",format!("case_limits made these cases execute equal settings: {pairs}. Their comparison cannot show the effect of their declared differences."));
    }
}
/// Preserve a failed native case's identity and its original typed error category.
fn batch_error(failure: BatchFailure) -> BridgeError {
    super::error_details::batch_error(failure)
}
/// Run native box cases from cloned generator starts in input order and retain actual executed options.
/// The case-limit warnings use the limit diagnostics of the native case stream, which prepares the
/// limits once. They come after the evaluator and initial-box checks and before the first case runs.
fn box_batch(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let cases = box_cases(args.required("cases")?)?;
    let initial = design_box(args.required("initial")?)?;
    let domain = design_box(args.required("domain")?)?;
    let limits = args
        .optional("case_limits")
        .map(cloned::<BatchCaseLimits>)
        .transpose()?;
    let mut evaluator = Evaluator::new(args.required("evaluator")?, context)?;
    let baseline = ChaCha8Rng::seed_from_u64(default(args, "seed", 0u64)?);
    let runs = iter_batch_box(
        &cases,
        &mut evaluator,
        &initial,
        &domain,
        &baseline,
        default(args, "retain_optimization_results", true)?,
        limits.as_ref(),
    )?;
    // The stream is lazy, so the warnings still come before the first case runs.
    warn_limits(context, &runs.limit_diagnostics);
    let mut output = Vec::new();
    for run in runs {
        context.failure_latch.check()?;
        let run = run.map_err(batch_error)?;
        let mut case = to_value(&run.case)?;
        set(
            &mut case,
            "options",
            super::sso::options_value(&run.case.options)?,
        )?;
        let result = Value::Record(vec![
            (
                "solution_space".into(),
                box_value(&run.result.solution_space),
            ),
            ("metrics".into(), to_value(&run.result.metrics)?),
            (
                "executed_options".into(),
                super::sso::options_value(&run.result.executed_options)?,
            ),
            (
                "optimization_result".into(),
                run.result
                    .optimization_result
                    .as_ref()
                    .map(super::sso::result_value)
                    .transpose()?
                    .unwrap_or(Value::None),
            ),
        ]);
        output.push(Value::Record(vec![
            ("case".into(), case),
            ("result".into(), result),
        ]));
    }
    Ok(Value::List(output))
}
/// Run native component cases with matched random starts and explicit metrics-only or trace retention.
/// The case-limit warnings use the limit diagnostics of the native case stream, which prepares the
/// limits once. They come after the evaluator check and before the first case runs.
fn component_batch(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let cases = component_cases(args.required("cases")?)?;
    let regions = prepared_regions(args.required("initial_regions")?, context)?;
    let domain = design_box(args.required("domain")?)?;
    let layout = layout(args.required("layout")?)?;
    let limits = args
        .optional("case_limits")
        .map(cloned::<BatchCaseLimits>)
        .transpose()?;
    let mut evaluator = Evaluator::new(args.required("evaluator")?, context)?;
    let baseline = ChaCha8Rng::seed_from_u64(default(args, "seed", 0u64)?);
    let runs = iter_batch_components(
        &cases,
        &mut evaluator,
        &regions,
        &domain,
        &layout,
        &baseline,
        default(args, "retain_optimization_results", true)?,
        limits.as_ref(),
    )?;
    // The stream is lazy, so the warnings still come before the first case runs.
    warn_limits(context, &runs.limit_diagnostics);
    let mut output = Vec::new();
    for run in runs {
        context.failure_latch.check()?;
        let run = run.map_err(batch_error)?;
        let result = Value::Record(vec![
            (
                "solution_space".into(),
                regions_value(&run.result.solution_space),
            ),
            ("metrics".into(), to_value(&run.result.metrics)?),
            (
                "executed_options".into(),
                to_value(&run.result.executed_options)?,
            ),
            (
                "optimization_result".into(),
                run.result
                    .optimization_result
                    .as_ref()
                    .map(super::components::result_value)
                    .transpose()?
                    .unwrap_or(Value::None),
            ),
        ]);
        output.push(Value::Record(vec![
            ("case".into(), to_value(&run.case)?),
            ("result".into(), result),
        ]));
    }
    Ok(Value::List(output))
}
/// Summarize optional finite observations through native stable mean and unbiased sample variance.
fn statistics(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    to_value(&descriptive_statistics(read::<Vec<Option<f64>>>(
        args.required("values")?,
    )?)?)
}
/// Summarize case-minus-reference pairs, preserving covariance from matched random starts.
fn paired(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    to_value(&paired_difference_statistics(read::<
        Vec<(Option<f64>, Option<f64>)>,
    >(
        args.required("pairs")?
    )?)?)
}
/// Register native batch execution and scientific summaries. File/table IO remains outside initial scope.
pub(super) fn register(registry: &mut Registry) {
    use ParamKind::*;
    registry.register_class(const { Class{name:"BatchCaseLimits",doc:"Checked native common batch limits. Sample count must be positive. Iteration and evaluation caps may be zero.",constructor:Some(Operation{name:"BatchCaseLimits",family:"sso_regions",doc:"Construct optional strict integer limits.",params:&[k("sample_count",Optional(&UInt),"None"),k("maximum_iterations",Optional(&UInt),"None"),k("maximum_function_evaluations",Optional(&UInt),"None")],run:limits_new}),methods:&[],getters:&[Getter{name:"sample_count",doc:"Common phase sample-count cap or None.",get:sample_count},Getter{name:"maximum_iterations",doc:"Resolved phase iteration cap or None.",get:maximum_iterations},Getter{name:"maximum_function_evaluations",doc:"Per-case model-row cap or None.",get:maximum_function_evaluations}]} }).expect("unique batch limits class");
    for operation in const {
        [
            Operation {
                name: "run_box_batch",
                family: "sso_regions",
                doc: "Validate all native box cases before model work. Run from cloned random starts in input order. Preserve candidate geometry, actual work, executed options, and requested traces.",
                params: &[
                    p("evaluator", Any),
                    p("initial", Object),
                    p("domain", Object),
                    p("cases", List),
                    k("seed", UInt, "0"),
                    k("retain_optimization_results", Bool, "true"),
                    k("case_limits", Optional(&Object), "None"),
                ],
                run: box_batch,
            },
            Operation {
                name: "run_component_batch",
                family: "sso_regions",
                doc: "Run native component cases with matched random starts, optional common limits, warning evidence, and explicit metric/trace retention.",
                params: &[
                    p("evaluator", Any),
                    p("initial_regions", List),
                    p("domain", Object),
                    p("layout", Object),
                    p("cases", List),
                    k("seed", UInt, "0"),
                    k("retain_optimization_results", Bool, "true"),
                    k("case_limits", Optional(&Object), "None"),
                ],
                run: component_batch,
            },
            Operation {
                name: "descriptive_statistics",
                family: "sso_regions",
                doc: "Summarize optional finite observations with native stable mean and unbiased variance. None is missing; one observation has unavailable variance and standard error.",
                params: &[p("values", List)],
                run: statistics,
            },
            Operation {
                name: "paired_difference_statistics",
                family: "sso_regions",
                doc: "Summarize native case-minus-reference differences. A pair with either observation missing counts as one missing difference.",
                params: &[p("pairs", List)],
                run: paired,
            },
        ]
    } {
        registry
            .register_operation(operation)
            .expect("unique native batch operation");
    }
}
