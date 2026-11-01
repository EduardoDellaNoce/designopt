//! Independent training and diagnostic weights with pre-copy matrix budgets.
use super::*;

/// Parse independent weights. Check a quadratic matrix's raw shape and budget before copying it.
pub(super) fn weight_options(
    value: Option<&Value>,
    raw_rows: usize,
) -> BridgeResult<ValidationWeightOptions> {
    let mut options = ValidationWeightOptions::default();
    let Some(value) = value else {
        return Ok(options);
    };
    Args::options(
        value,
        "validation weight",
        &[
            "training_weights",
            "diagnostic_weights",
            "maximum_matrix_entries",
            "maximum_model_fits",
        ],
    )?;
    if let Some(value) = value.field("maximum_matrix_entries")? {
        options.maximum_matrix_entries = checked_extract(value)?;
    }
    if let Some(value) = value.field("maximum_model_fits")? {
        options.maximum_model_fits = checked_extract(value)?;
    }
    if let Some(value) = value.field("training_weights")?
        && !matches!(value, Value::None)
    {
        let (shape, _) = value.as_real_array()?;
        options.training_weights = Some(match shape {
            [rows] if *rows == raw_rows => ValidationTrainingWeights::Observation(vector(value)?),
            [rows, columns] if *rows == raw_rows && *columns == raw_rows => {
                let entries = raw_rows.checked_mul(raw_rows).ok_or_else(|| {
                    BridgeError::invalid("quadratic weight matrix entry count overflows")
                })?;
                if entries > options.maximum_matrix_entries {
                    return Err(BridgeError::invalid(
                        "quadratic weight matrix exceeds maximum_matrix_entries before native copying",
                    ));
                }
                ValidationTrainingWeights::QuadraticMatrix(matrix(value)?)
            }
            [_] => {
                return Err(BridgeError::invalid(
                    "weight vector must have one entry per raw observation",
                ));
            }
            [_, _] => {
                return Err(BridgeError::invalid(
                    "quadratic training weights must be square with one row and column per raw observation",
                ));
            }
            _ => {
                return Err(BridgeError::type_error(
                    "training_weights must be a vector or square matrix; scalar weights are not supported",
                ));
            }
        });
    }
    if let Some(value) = value.field("diagnostic_weights")?
        && !matches!(value, Value::None)
    {
        let (shape, _) = value.as_real_array()?;
        if shape != [raw_rows] {
            return Err(BridgeError::invalid(
                "weight vector must have one entry per raw observation",
            ));
        }
        options.diagnostic_weights = Some(vector(value)?);
    }
    Ok(options)
}
/// Validate with independent diagnostic and direct quadratic or observation training weights.
fn cross_validate_with_weights(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    super::model_selection::cross_validate_impl(args, context, true)
}
/// Select with independent diagnostic and direct quadratic or observation training weights.
fn select_model_with_weights(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    super::model_selection::select_impl(args, context, true)
}

/// Register real additive validation-weight operations.
pub(super) fn register(registry: &mut Registry) {
    operation(
        registry,
        "cross_validate_with_weights",
        "Native filtering aligns both quadratic matrix axes with each fold and the final fit.",
        const {
            &[
                required("model", ParamKind::Object),
                required("samples", ParamKind::RealArray),
                required("measures", ParamKind::RealArray),
                keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword("weights", ParamKind::Optional(&ParamKind::Record), "None"),
            ]
        },
        cross_validate_with_weights,
    );
    operation(
        registry,
        "select_model_with_weights",
        "Native selection with independent weights, literal folds, and optional finite host loss.",
        const {
            &[
                required("candidates", ParamKind::List),
                required("samples", ParamKind::RealArray),
                required("measures", ParamKind::RealArray),
                keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword("plan", ParamKind::Optional(&ParamKind::Object), "None"),
                keyword("loss", ParamKind::Optional(&ParamKind::Callback), "None"),
                keyword("weights", ParamKind::Optional(&ParamKind::Record), "None"),
            ]
        },
        select_model_with_weights,
    );
}
