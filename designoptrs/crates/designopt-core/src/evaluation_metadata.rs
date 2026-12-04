//! Caller-owned metadata that an evaluator attaches to one batch evaluation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::any::Any;
use std::sync::Arc;

/// A shared value of any type that an evaluator attaches to one batch evaluation.
///
/// An evaluator can return a value of its own type with a [`DesignEvaluation`](crate::DesignEvaluation),
/// for example its cost or a multi-fidelity selection mask. The workflows keep the value as returned: they do
/// not copy, inspect, or serialize it. Serde skips the metadata, so a serialized record holds only the deficits.
/// Read the value back with [`downcast_ref`](Self::downcast_ref); a wrong type gives `None`.
///
/// The workflows cannot know the value type at compile time. The handle stores the value behind a pointer to
/// `dyn Any`, which keeps only the run-time type identity. This mechanism is called type erasure.
/// `downcast_ref` compares that identity with the requested type, so the typed access is checked and needs no
/// `unsafe` code. The pointer is an atomically reference-counted `Arc`, and the value must be `Send + Sync`,
/// so records that hold metadata can move between threads.
///
/// `Clone` shares the value; it does not copy it. Equality of two handles is identity
/// ([`ptr_eq`](Self::ptr_eq)), because the value type need not support comparison.
/// `Debug` prints `EvaluationMetadata(<type name>)`.
///
/// # Examples
///
/// ```
/// use designopt_core::EvaluationMetadata;
///
/// let metadata = EvaluationMetadata::new(42_usize);
/// assert_eq!(metadata.downcast_ref::<usize>(), Some(&42));
/// assert!(metadata.downcast_ref::<f64>().is_none());
/// assert!(metadata.ptr_eq(&metadata.clone()));
/// ```
#[derive(Clone)]
pub struct EvaluationMetadata {
    /// The shared value behind its run-time type identity.
    value: Arc<dyn Any + Send + Sync>,
    /// The Rust type name of the value, for messages and `Debug`.
    type_name: &'static str,
}

impl EvaluationMetadata {
    /// Move one value of a thread-safe type that owns its data into a new shared allocation.
    pub fn new<T: Any + Send + Sync>(value: T) -> Self {
        Self::from_arc(Arc::new(value))
    }

    /// Wrap a value that the caller already shares, without a copy.
    ///
    /// The handle shares the caller's allocation, so `downcast_ref::<T>()` reads the value that the caller keeps.
    /// An evaluator uses this to return diagnostics that it also stores.
    pub fn from_arc<T: Any + Send + Sync>(value: Arc<T>) -> Self {
        Self {
            value,
            type_name: std::any::type_name::<T>(),
        }
    }

    /// Return the value as `T` when it has exactly that type, or `None` for another type.
    pub fn downcast_ref<T: Any>(&self) -> Option<&T> {
        self.value.downcast_ref::<T>()
    }

    /// Return the Rust type name of the value. The text is for messages; its exact form is not stable.
    pub fn type_name(&self) -> &'static str {
        self.type_name
    }

    /// Return true when both handles share one value. Two separately created values are never equal.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.value, &other.value)
    }
}

impl std::fmt::Debug for EvaluationMetadata {
    /// Write `EvaluationMetadata(<type name>)`. The value itself need not implement `Debug`.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "EvaluationMetadata({})", self.type_name)
    }
}
