//! Finite-sample native uncertainty checks. An error-free sample does not certify unchecked designs.
use super::*;
use designopt_core::{BadScorePolicy, DeficitScoringPolicy, GoodScorePolicy};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[path = "uncertainty_results.rs"]
mod results;

/// Read independent native feasible-margin and violation-ranking policies.
fn scoring(value: Option<&Value>) -> BridgeResult<DeficitScoringPolicy> {
    let mut result = DeficitScoringPolicy::default();
    if let Some(value) = value {
        for (name, value) in Args::options(value, "scoring", &["good", "bad"])? {
            match name.as_str() {
                "good" => {
                    let choice = value.as_text()?;
                    result.good = GoodScorePolicy::from_name(choice).ok_or_else(|| {
                        BridgeError::invalid(format!(
                            "good score policy must be one of {}; got '{choice}'",
                            designopt_core::choice_names::choice_list(&[
                                "geometric-mean",
                                "worst-case"
                            ])
                        ))
                    })?;
                }
                "bad" => {
                    let choice = value.as_text()?;
                    result.bad = BadScorePolicy::from_name(choice).ok_or_else(|| {
                        BridgeError::invalid(format!(
                            "bad score policy must be one of {}; got '{choice}'",
                            designopt_core::choice_names::choice_list(&[
                                "euclidean-norm",
                                "worst-case"
                            ])
                        ))
                    })?;
                }
                _ => unreachable!(),
            }
        }
    }
    Ok(result)
}
/// Compare native prediction labels against observed responses with frozen observed-data normalization.
fn validate_uncertainty_threshold(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let model = model_template(args.object("model")?, context)?;
    let _model_call = model.scoped_latch(&context.failure_latch);
    let samples = matrix(args.required("samples")?)?;
    let observed = matrix(args.required("observed")?)?;
    let conversion = crate::ops::core::conversion::policy(args.optional("conversion"))?;
    let scoring = scoring(args.optional("scoring"))?;
    Ok(
        results::threshold_result(designopt_surrogate::validate_uncertainty_threshold(
            &model,
            samples.view(),
            observed.view(),
            &conversion,
            &scoring,
        )?)?
        .to_value(),
    )
}
/// Evaluate native score-stratified rows within the unchanged physical-evaluation budget.
fn find_uncertainty_score(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let model = model_template(args.object("model")?, context)?;
    let _model_call = model.scoped_latch(&context.failure_latch);
    let evaluator = args.callback("evaluate")?.clone();
    let bounds = bounds_value(args.required("bounds")?)?;
    let conversion = crate::ops::core::conversion::policy(args.optional("conversion"))?;
    let scoring = scoring(args.optional("scoring"))?;
    let mut options = UncertaintyScoreSearchOptions::default();
    if let Some(value) = args.optional("options") {
        for (name, value) in Args::options(
            value,
            "uncertainty-score search",
            &[
                "candidate_count",
                "evaluation_budget",
                "evaluation_batch_size",
                "retain_history",
                "measure_choice",
                "deficit_weight",
            ],
        )? {
            match name.as_str() {
                "candidate_count" => options.candidate_count = checked_extract(value)?,
                "evaluation_budget" => options.evaluation_budget = checked_extract(value)?,
                "evaluation_batch_size" => options.evaluation_batch_size = checked_extract(value)?,
                "retain_history" => options.retain_history = checked_extract(value)?,
                "measure_choice" => {
                    options.measure_choice = super::mapping_learning::response_choice(
                        &checked_extract::<String>(value)?,
                    )?
                }
                "deficit_weight" => {
                    options.deficit_weight =
                        checked_extract::<Option<Vec<f64>>>(value)?.map(ndarray::Array1::from_vec)
                }
                _ => unreachable!(),
            }
        }
    }
    let latch = context.failure_latch.clone();
    let mut rng = ChaCha8Rng::seed_from_u64(defaulted(args, "seed", 0u64)?);
    let result = designopt_surrogate::find_uncertainty_score(
        &model,
        |rows| super::learning::evaluate(&evaluator, &latch, rows),
        &bounds,
        &conversion,
        &scoring,
        &options,
        &mut rng,
    )?;
    Ok(results::search_result(result)?.into_value())
}
/// Register real uncertainty-validation operations with truthful finite-sample result signals.
pub(super) fn register(registry: &mut Registry) {
    operation(
        registry,
        "validate_uncertainty_threshold",
        "Observed disagreement threshold. None means no checked error; it is not a global guarantee.",
        const {
            &[
                required("model", ParamKind::Object),
                required("samples", ParamKind::RealArray),
                required("observed", ParamKind::RealArray),
                keyword(
                    "conversion",
                    ParamKind::Optional(&ParamKind::Record),
                    "None",
                ),
                keyword("scoring", ParamKind::Optional(&ParamKind::Record), "None"),
            ]
        },
        validate_uncertainty_threshold,
    );
    operation(
        registry,
        "find_uncertainty_score",
        "Native bounded score-stratified physical checks. Unchecked scores remain NaN and labels remain None.",
        const {
            &[
                required("model", ParamKind::Object),
                required("evaluate", ParamKind::Callback),
                required("bounds", ParamKind::Object),
                keyword(
                    "conversion",
                    ParamKind::Optional(&ParamKind::Record),
                    "None",
                ),
                keyword("scoring", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword("seed", ParamKind::UInt, "0"),
            ]
        },
        find_uncertainty_score,
    );
}
