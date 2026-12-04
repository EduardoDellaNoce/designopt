//! Evaluator metadata at the bridge boundary: plain host trees in, plain records out.

use crate::{BridgeError, BridgeResult, ErrorKind, PlainValue, Value};
use designopt_core::EvaluationMetadata;
use designopt_sso::evaluation::{CompensationDiagnostics, MultiFidelityEvaluationMetadata};

/// Convert a host metadata value into native evaluator metadata.
///
/// Input: a plain value tree, or None for no metadata. Output: `None` for None, else the shared
/// metadata that holds a copy of the tree. The native workflows never inspect the tree; clones of
/// `EvaluationMetadata` share one allocation, so the tree comes back unchanged. Errors: a `Type`
/// error for an object or a callback at any depth, and the validation errors of the tree
/// (duplicate record keys, wrong array sizes).
pub(crate) fn from_host(value: &Value) -> BridgeResult<Option<EvaluationMetadata>> {
    if matches!(value, Value::None) {
        return Ok(None);
    }
    Ok(Some(EvaluationMetadata::new(value.to_plain()?)))
}

/// Convert optional native evaluator metadata into a bridge value.
///
/// Input: the metadata of a record, or `None`. Output: None for `None`; the stored tree for host
/// metadata; a record for the metadata of the multi-fidelity and compensation evaluators. Error:
/// `Unsupported` for metadata of another native type, which no bridge evaluator attaches.
pub(crate) fn to_host(metadata: Option<&EvaluationMetadata>) -> BridgeResult<Value> {
    let Some(metadata) = metadata else {
        return Ok(Value::None);
    };
    if let Some(plain) = metadata.downcast_ref::<PlainValue>() {
        return Ok(Value::from(plain.clone()));
    }
    if let Some(record) = metadata.downcast_ref::<MultiFidelityEvaluationMetadata>() {
        return Ok(Value::Record(vec![
            (
                "is_uncertain".into(),
                crate::ops::evidence::array_value(&record.is_uncertain),
            ),
            (
                "low_fidelity_evaluation_metadata".into(),
                to_host(record.low_fidelity_evaluation_metadata.as_ref())?,
            ),
            (
                "high_fidelity_evaluation_metadata".into(),
                to_host(record.high_fidelity_evaluation_metadata.as_ref())?,
            ),
        ]));
    }
    if let Some(diagnostics) = metadata.downcast_ref::<CompensationDiagnostics>() {
        return crate::ops::sso_regions::compensation_diagnostics_value(diagnostics);
    }
    Err(BridgeError::new(
        ErrorKind::Unsupported,
        format!(
            "evaluation metadata of type {} has no bridge form",
            metadata.type_name()
        ),
    ))
}
