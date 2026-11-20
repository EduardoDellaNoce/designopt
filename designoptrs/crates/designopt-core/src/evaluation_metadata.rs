//! Caller-owned metadata that an evaluator attaches to one batch evaluation.
//!
//! Behavior: an evaluator can return any value of its own type with a `DesignEvaluation`, for example its cost
//! (compensation evaluation counts) or its decisions (a multi-fidelity selection mask). The workflows keep the value
//! as it was returned. They do not copy it, inspect it, or serialize it. A clone of `EvaluationMetadata` shares the
//! same value, so a retained record and the evaluation that produced it point to one allocation. A caller reads the
//! value back by its type with `downcast_ref`; a wrong type gives `None`. Serde skips the metadata, so a serialized
//! record holds the deficits only.
//!
//! Theory: the workflows hold values whose types they cannot know at compile time. The value is stored behind a
//! pointer to `dyn Any`, which keeps only the run-time type identity of the value. This mechanism is called type
//! erasure. `Any::downcast_ref` compares that identity with the requested type, so the typed access is checked and
//! needs no `unsafe` code. The shared pointer is an atomically reference-counted `Arc`, and the value must be
//! `Send + Sync`, so records that hold metadata can move between threads.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::any::Any;
use std::sync::Arc;

/// A shared, type-erased value that an evaluator attaches to one batch evaluation.
///
/// `Clone` shares the value; it does not copy it. Equality of two metadata handles is identity (`ptr_eq`),
/// because the value type need not support comparison. `Debug` prints `EvaluationMetadata(<type name>)`.
#[derive(Clone)]
pub struct EvaluationMetadata {
    /// The shared value behind its run-time type identity.
    value: Arc<dyn Any + Send + Sync>,
    /// The Rust type name of the value, for messages and `Debug`.
    type_name: &'static str,
}

impl EvaluationMetadata {
    /// Wrap one value of any thread-safe type that owns its data.
    ///
    /// Input: the value, moved into one shared allocation. Output: a handle whose clones share that allocation.
    pub fn new<T: Any + Send + Sync>(value: T) -> Self {
        Self::from_arc(Arc::new(value))
    }

    /// Wrap a value that the caller already shares, without a copy.
    ///
    /// Input: a shared pointer to the value. Output: a handle whose clones share that same allocation, so
    /// `downcast_ref::<T>()` reads the value that the caller keeps. An evaluator uses this to return the
    /// diagnostics that it also stores.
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

    /// Return true when both handles share one value, false for two separately created values, also equal ones.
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
