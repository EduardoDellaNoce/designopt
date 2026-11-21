//! Evaluator metadata at the bridge boundary: plain host trees in, plain records out.
//!
//! Behavior: a host attaches metadata to an evaluation as a plain value tree (None, Booleans,
//! integers, reals, text, lists, records, and arrays; no object and no callback). The bridge
//! stores the tree as a `PlainValue` in `EvaluationMetadata` and returns the same tree wherever a
//! native record keeps that metadata: the `metadata` getter of `DesignEvaluation`, the
//! `evaluation_metadata` of the SSO iteration records and of the compensation base records, and
//! `evaluator_snapshot`. The composite native evaluators attach their own records. A multi-fidelity
//! evaluation returns `{is_uncertain, low_fidelity_evaluation_metadata,
//! high_fidelity_evaluation_metadata}`, and a compensation evaluation returns its diagnostics record.
//!
//! Theory: native metadata must be `Send + Sync`, because run records can move between threads.
//! Host objects and callbacks stay on their creating thread, so they cannot be metadata. A plain
//! tree owns only data, so it is `Send + Sync` without `unsafe` code. The native workflows never
//! inspect the value: they share it (`EvaluationMetadata` clones share one allocation), so the tree
//! that comes back is the tree that went in, with every real bit pattern unchanged.

use crate::{BridgeError, BridgeResult, ErrorKind, PlainValue, Value};
use designopt_core::EvaluationMetadata;
use designopt_sso::evaluation::{CompensationDiagnostics, MultiFidelityEvaluationMetadata};

/// Convert a host metadata value into native evaluator metadata.
///
/// Input: a plain value tree, or None for no metadata. Output: `None` for None, else the shared
/// metadata that holds a copy of the tree. Errors: a `Type` error for an object or a callback at
/// any depth, and the validation errors of the tree (duplicate record keys, wrong array sizes).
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
