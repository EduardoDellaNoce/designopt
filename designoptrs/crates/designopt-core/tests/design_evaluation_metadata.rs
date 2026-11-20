//! Protect the shared, typed, and unserialized evaluator metadata of design evaluations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignEvaluation, EvaluationMetadata, Result};
use ndarray::array;

/// Return a one-row evaluation with one performance and one physical feasibility deficit.
fn evaluation() -> Result<DesignEvaluation> {
    DesignEvaluation::new(array![[-1.0]], array![[0.5]])
}

/// A clone of an evaluation shares its metadata, and typed access returns the value only for its own type.
///
/// Regression: a clone copies the metadata, or a wrong type reads the value.
#[test]
fn metadata_is_shared_not_copied() -> Result<()> {
    let metadata = EvaluationMetadata::new(7_usize);
    let first = evaluation()?.with_metadata(Some(metadata.clone()));
    let second = first.clone();
    let stored = second.metadata().expect("metadata");
    assert!(stored.ptr_eq(&metadata));
    assert_eq!(stored.downcast_ref::<usize>(), Some(&7));
    assert!(stored.downcast_ref::<u32>().is_none());
    assert!(stored.type_name().contains("usize"));
    assert!(evaluation()?.metadata().is_none());
    Ok(())
}

/// Equality compares the deficits and the metadata identity: equal values created separately are unequal.
///
/// Regression: equality ignores metadata, or it needs a comparison of opaque values.
#[test]
fn equality_compares_metadata_identity() -> Result<()> {
    let shared = EvaluationMetadata::new(3_u8);
    let first = evaluation()?.with_metadata(Some(shared.clone()));
    let same = evaluation()?.with_metadata(Some(shared));
    let separate = evaluation()?.with_metadata(Some(EvaluationMetadata::new(3_u8)));
    assert_eq!(first, same);
    assert_ne!(first, separate);
    assert_ne!(first, evaluation()?);
    assert_eq!(evaluation()?, evaluation()?);
    Ok(())
}

/// Serialization writes the deficits only, also when the evaluation holds metadata.
///
/// Regression: a serialized record holds an opaque value or fails because the value is not serializable.
#[test]
fn serialization_omits_metadata() -> Result<()> {
    let with = evaluation()?.with_metadata(Some(EvaluationMetadata::new(String::from("cost"))));
    let value = serde_json::to_value(&with).expect("serializable evaluation");
    let record = value.as_object().expect("record");
    assert!(record.contains_key("performance_deficit"));
    assert!(record.contains_key("physical_feasibility_deficit"));
    assert!(!record.contains_key("metadata"));
    assert_eq!(
        value,
        serde_json::to_value(evaluation()?).expect("serializable")
    );
    Ok(())
}
