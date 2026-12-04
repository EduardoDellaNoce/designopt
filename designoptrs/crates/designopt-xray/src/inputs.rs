//! Declared collaborator inputs and the freshness status of evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{Result, XRayError};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fmt, sync::Arc};

/// An owned, versioned declaration of the inputs of a model or a custom sampler that can change its results.
///
/// A configuration stamp covers the configuration only. A model can also hold coefficients that the configuration
/// does not name. A declaration copies these values into the stamp, so a later change makes evidence stale. The
/// declaration is a caller contract: X-Ray compares only what it declares, and undeclared state stays
/// unverifiable ([`ConfigurationStatus::provenance_verifiable`]). Leave out counters, caches, timers, and other
/// runtime state that cannot change a returned value.
///
/// Two snapshots are equal when the versions, the `complete` flags, and the input values are equal. Numbers compare
/// by their decimal text, so `-0.0` differs from `0.0`; object members compare without regard to order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputSnapshot {
    /// The declaration version, not blank. Change it when the meaning of the inputs changes.
    pub version: String,
    /// A JSON object of the input values: finite numbers, strings, Booleans, arrays, nested objects, and `null`
    /// for an unavailable value.
    pub inputs: Value,
    /// The author claims that `inputs` covers every input of the collaborator that can change its results.
    pub complete: bool,
}

impl PartialEq for InputSnapshot {
    /// Compare declared numerical values, preserving signed zero and ignoring object insertion order.
    fn eq(&self, other: &Self) -> bool {
        self.version == other.version
            && self.complete == other.complete
            && same_values(&self.inputs, &other.inputs)
    }
}
impl Eq for InputSnapshot {}

/// Compare finite JSON numbers by their round-trip decimal representation; signed zero can change model results.
fn same_values(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(left), Value::Number(right)) => left.to_string() == right.to_string(),
        (Value::Array(left), Value::Array(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(left, right)| same_values(left, right))
        }
        (Value::Object(left), Value::Object(right)) => {
            left.len() == right.len()
                && left.iter().all(|(name, left)| {
                    right
                        .get(name)
                        .is_some_and(|right| same_values(left, right))
                })
        }
        _ => left == right,
    }
}

impl InputSnapshot {
    /// Return a validated declaration.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when [`validate`](Self::validate) rejects the record.
    pub fn new(version: impl Into<String>, inputs: Value, complete: bool) -> Result<Self> {
        let snapshot = Self {
            version: version.into(),
            inputs,
            complete,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Check the form of the declaration. Completeness stays the claim of the collaborator author.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a blank version or for `inputs` that is not a JSON object.
    pub fn validate(&self) -> Result<()> {
        if self.version.trim().is_empty() || !self.inputs.is_object() {
            return Err(XRayError::InvalidInput(
                "input snapshots require a nonempty version and a JSON object of numerical inputs"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// A live observer that returns the current declared inputs of a collaborator.
///
/// The returned record is a copy; it must not share mutable model state. Background workers call the observer, so
/// it must be `Send` and `Sync`.
pub type InputProvider = Arc<dyn Fn() -> Result<InputSnapshot> + Send + Sync>;

/// The comparison of the producing inputs of evidence with the current inputs.
///
/// A match of the declared inputs does not verify undeclared state. Missing evidence is not stale evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigurationStatus {
    /// The evidence has a producing stamp. False means that no evidence exists, which is not stale evidence.
    pub producing_inputs_available: bool,
    /// The producing numerical inputs, including the declared collaborator inputs, equal the current ones.
    pub inputs_match: bool,
    /// A producing stamp exists and differs from the current inputs.
    pub inputs_changed: bool,
    /// The match can be verified: the evaluator and any custom sampler have live, complete declarations, both now
    /// and when the evidence was produced. Matching undeclared closures can stay current with this flag false.
    /// For stored observations, it equals a producing stamp that matches.
    pub provenance_verifiable: bool,
    /// The evaluator inputs have a live, complete declaration now and a complete one in the producing stamp.
    pub evaluator_inputs_verifiable: bool,
    /// The built-in sampler produced the evidence and is still selected, or a custom sampler has a live, complete
    /// declaration now and in the producing stamp.
    pub sampler_inputs_verifiable: bool,
    /// A producing stamp exists and differs from the current inputs, so the evidence describes earlier inputs.
    pub results_are_stale: bool,
}

/// Keep a live observer separate from a frozen, data-only snapshot.
#[derive(Clone, Default)]
pub(crate) enum InputSource {
    #[default]
    Undeclared,
    Live(InputProvider),
    Captured(Option<InputSnapshot>),
}

impl fmt::Debug for InputSource {
    /// Describe observation availability without invoking user code or exposing a closure's captured state.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Undeclared => formatter.write_str("Undeclared"),
            Self::Live(_) => formatter.write_str("LiveInputProvider"),
            Self::Captured(snapshot) => formatter
                .debug_tuple("CapturedInputs")
                .field(snapshot)
                .finish(),
        }
    }
}

impl InputSource {
    /// Copy the currently declared values; validate live declarations before returning them.
    pub(crate) fn capture(&self) -> Result<Option<InputSnapshot>> {
        let snapshot = match self {
            Self::Undeclared => None,
            Self::Live(provider) => Some(provider()?),
            Self::Captured(snapshot) => snapshot.clone(),
        };
        if let Some(snapshot) = &snapshot {
            snapshot.validate()?;
        }
        Ok(snapshot)
    }

    /// Report whether current collaborator values can be observed, rather than only read from an archived record.
    pub(crate) fn is_live(&self) -> bool {
        matches!(self, Self::Live(_))
    }
}
