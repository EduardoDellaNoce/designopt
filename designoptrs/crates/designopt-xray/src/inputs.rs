//! Declare result-affecting collaborator inputs without treating runtime counters or caches as configuration.
//! A declaration is a caller contract. Missing or incomplete declarations remain explicitly unverifiable.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{Result, XRayError};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fmt, sync::Arc};

/// An owned, versioned declaration of result-affecting model or sampler inputs.
/// `complete` is the author's explicit claim that this declaration covers that collaborator's numerical inputs.
/// Exclude counters, caches, timers, and other runtime state that cannot change returned numerical values.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputSnapshot {
    pub version: String,
    pub inputs: Value,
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
    /// Construct a versioned JSON object of declared inputs; reject blank versions or a non-object input record.
    /// JSON values represent finite numbers, strings, Booleans, arrays, nested objects, and explicit unavailable null values.
    pub fn new(version: impl Into<String>, inputs: Value, complete: bool) -> Result<Self> {
        let snapshot = Self {
            version: version.into(),
            inputs,
            complete,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Validate the declaration schema. Completeness remains the collaborator author's responsibility.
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

/// Observe current declared inputs. The returned owned record must not alias mutable model state.
/// Thread safety is required here because native workers retain the same live observation boundary.
pub type InputProvider = Arc<dyn Fn() -> Result<InputSnapshot> + Send + Sync>;

/// Compare retained producing inputs with currently observable numerical inputs.
/// Matching known inputs does not verify undeclared state. Missing evidence is distinct from stale evidence.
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
