//! Structured SSO exception evidence for the approved unreleased plain-value transport.
//!
//! This module uses the checked BridgeError and FailureLatch helpers published in bridge API revision 3.
//! Error details contain no object or callback handles. Numerical arrays never pass through JSON.

use super::shared::LatchSlot;
use crate::ops::evidence::to_value;
use crate::{BridgeError, BridgeResult, ErrorKind, HostFailure, PlainValue, Value};
use designopt_regions::RegionError;
use designopt_sso::batch::BatchFailure;

/// Build the standard ordered detail record. Callers provide only actual native evidence fields.
fn details(fields: Vec<(String, PlainValue)>) -> PlainValue {
    let mut record = vec![(
        "schema".into(),
        PlainValue::Text("designopt.error-details/1".into()),
    )];
    record.extend(fields);
    PlainValue::Record(record)
}

/// Preserve region error category and exact native status or operation as checked plain evidence.
pub(super) fn region_error(error: RegionError) -> BridgeError {
    match error {
        RegionError::InvalidInput(message) => BridgeError::invalid(message),
        RegionError::CallbackFailure { operation, message } => {
            BridgeError::new(ErrorKind::Evaluation, message)
                .with_details(details(vec![(
                    "region_operation".into(),
                    PlainValue::Text(operation),
                )]))
                .unwrap_or_else(|error| error)
        }
        RegionError::GeometryUnavailable { status, message } => {
            BridgeError::new(ErrorKind::Numerical, message)
                .with_details(details(vec![(
                    "geometry_status".into(),
                    PlainValue::Text(match to_value(&status) {
                        Ok(Value::Text(name)) => name,
                        _ => format!("{status:?}"),
                    }),
                )]))
                .unwrap_or_else(|error| error)
        }
        // A sampling limit keeps the `work-limit` status of the bindings. Its counts stay in the message.
        error @ RegionError::SamplingLimit { .. } => {
            BridgeError::new(ErrorKind::Numerical, error.to_string())
                .with_details(details(vec![(
                    "geometry_status".into(),
                    PlainValue::Text("work-limit".into()),
                )]))
                .unwrap_or_else(|error| error)
        }
    }
}

/// Preserve native batch error category and failed case identity without flattening the identifier into its message.
pub(super) fn batch_error(failure: BatchFailure) -> BridgeError {
    BridgeError::from(failure.source)
        .with_details(details(vec![(
            "case_id".into(),
            PlainValue::Text(failure.case_id),
        )]))
        .unwrap_or_else(|error| error)
}

/// Capture provider parsing or host failure before native code converts its RegionError to text.
/// Merge keeps first evidence, first host message, and first host failure category unchanged.
pub(super) fn region_callback(
    slot: &LatchSlot,
    operation: &str,
    error: BridgeError,
) -> RegionError {
    let latch = slot.latch();
    let message = error.message.clone();
    latch.capture(HostFailure::new(message.clone()));
    let annotated = (|| -> BridgeResult<()> {
        if let Some(evidence) = error.details {
            latch.annotate_details(*evidence)?;
        }
        latch.annotate_details(details(vec![(
            "region_operation".into(),
            PlainValue::Text(operation.into()),
        )]))
    })();
    match annotated {
        Ok(()) => RegionError::CallbackFailure {
            operation: operation.into(),
            message,
        },
        Err(error) => RegionError::InvalidInput(error.message),
    }
}
