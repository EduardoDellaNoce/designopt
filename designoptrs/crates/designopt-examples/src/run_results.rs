//! The structured results file of a run folder, `Results.json`, and the helpers that build its values.
//!
//! Behavior: a lesson that saves its run writes one strict JSON file, [`RUN_RESULTS_FILE`], into its
//! run folder with [`RunOutput::write_results`](crate::RunOutput::write_results). The file has a fixed
//! envelope: the keys `schema` ([`RUN_RESULTS_SCHEMA`]), `run_name`, `implementation` (`"DesignOptRs"`),
//! `elapsed_seconds`, `settings`, and `results`. A lesson builds `settings` and `results` as
//! `serde_json::Value` objects. It writes every count as a JSON integer (`Value::from(usize)`) and every
//! float through [`number`], [`optional_number`], [`numbers`], or [`matrix`]. A missing value is
//! [`unavailable`], never zero. [`run_results_document`] builds the envelope and checks the whole tree
//! before anything is written.
//!
//! Theory: JSON has no NaN, no infinity, and no separate marker for a missing value. The format therefore
//! writes them as tagged objects: `{"state": "unavailable"}` for a missing value, and
//! `{"state": "nonfinite", "value": "nan" | "positive_infinity" | "negative_infinity"}` for a NaN or an
//! infinity. A tagged value keeps NaN apart from an unavailable value, which strict JSON cannot do with
//! numbers alone. The key `state` is reserved for these two tags. Integers carry no fraction and floats
//! always carry a fraction or an exponent (`serde_json` writes the `f64` 1 as `1.0`), so a reader keeps
//! the two kinds apart; `serde_json::Value` equality also separates the integer `4` from the float `4.0`.
//! DesignOptPy writes the same format with `designoptpy.core.io.write_run_results`. The two writers need
//! not give the same bytes (DesignOptPy writes `1e-07` and escapes non-ASCII text, `serde_json` writes
//! `1e-7`); the contract is the equality of the parsed values.
//!
//! Pitfall: `serde_json` turns a nonfinite `f64` into `null` (`Value::from(f64::NAN)` and
//! `json!(f64::INFINITY)` both give `null`). The format has no `null`, so [`run_results_document`]
//! rejects it. Build every float with the helpers of this module.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::ArrayView2;
use serde_json::{Map, Number, Value};

/// File name of the structured results file inside a run folder.
pub const RUN_RESULTS_FILE: &str = "Results.json";

/// Schema name in the `schema` key of every results file of this format.
pub const RUN_RESULTS_SCHEMA: &str = "designopt.run-results/1";

/// Value of the `implementation` key of a file that DesignOptRs writes.
const IMPLEMENTATION: &str = "DesignOptRs";

/// The reserved key of the two tags.
const STATE_KEY: &str = "state";

/// Names of the three nonfinite values in a nonfinite tag.
const NONFINITE_NAMES: [&str; 3] = ["nan", "positive_infinity", "negative_infinity"];

/// Return one float as a results-file value.
///
/// Input: any `f64`. Output: a JSON number with the shortest round-trip text for a finite value, and the
/// nonfinite tag `{"state": "nonfinite", "value": "nan" | "positive_infinity" | "negative_infinity"}`
/// for NaN, positive infinity, and negative infinity. The function never returns `null`.
pub fn number(value: f64) -> Value {
    match Number::from_f64(value) {
        Some(finite) => Value::Number(finite),
        None => {
            let name = if value.is_nan() {
                NONFINITE_NAMES[0]
            } else if value > 0.0 {
                NONFINITE_NAMES[1]
            } else {
                NONFINITE_NAMES[2]
            };
            let mut tag = Map::new();
            tag.insert(STATE_KEY.into(), Value::from("nonfinite"));
            tag.insert("value".into(), Value::from(name));
            Value::Object(tag)
        }
    }
}

/// Return an optional float as a results-file value.
///
/// Input: `Some(value)` with any `f64`, or `None` for a missing value. Output: [`number`] of the value, or
/// the unavailable tag `{"state": "unavailable"}` for `None`. Zero never stands for a missing value.
pub fn optional_number(value: Option<f64>) -> Value {
    value.map_or_else(unavailable, number)
}

/// Return an optional count as a results-file value.
///
/// Input: `Some(count)` or `None` for a missing count. Output: the JSON integer of the count, or the
/// unavailable tag `{"state": "unavailable"}` for `None`.
pub fn optional_count(value: Option<usize>) -> Value {
    value.map_or_else(unavailable, Value::from)
}

/// Return the unavailable tag `{"state": "unavailable"}`, the results-file form of a missing value.
pub fn unavailable() -> Value {
    let mut tag = Map::new();
    tag.insert(STATE_KEY.into(), Value::from("unavailable"));
    Value::Object(tag)
}

/// Return floats as a results-file list.
///
/// Input: any floats, in order. Output: a JSON array with [`number`] of each value, so a NaN or an
/// infinity becomes its nonfinite tag.
pub fn numbers(values: impl IntoIterator<Item = f64>) -> Value {
    Value::Array(values.into_iter().map(number).collect())
}

/// Return a matrix as a results-file value: one nested list per row, in row-major order.
///
/// Input: a matrix of any shape, also with zero rows. Output: a JSON array that holds one array of
/// [`number`] values per row.
pub fn matrix(values: ArrayView2<'_, f64>) -> Value {
    Value::Array(
        values
            .rows()
            .into_iter()
            .map(|row| numbers(row.iter().copied()))
            .collect(),
    )
}

/// Build and check the document of a results file.
///
/// Inputs: `run_name`, the nonempty run name (by convention the binary name, which is also the name of the
/// run-folder parent); `elapsed_seconds`, the finite, nonnegative run time up to the write; `settings` and
/// `results`, two JSON objects that the lesson built with the helpers of this module.
///
/// Output: the envelope object with the keys `schema` ([`RUN_RESULTS_SCHEMA`]), `run_name`,
/// `implementation` (`"DesignOptRs"`), `elapsed_seconds` (a float), `settings`, and `results`. The objects
/// of `serde_json::Value` are sorted maps, so the written keys are sorted.
///
/// Errors (`InvalidInput`), checked before anything is written:
/// - an empty `run_name`; a negative or nonfinite `elapsed_seconds`;
/// - `settings` or `results` that is not an object;
/// - a `null` anywhere in `settings` or `results`
///   (`run results contain null at <path>; write floats with number() and missing values with unavailable()`),
///   where `<path>` is the key path, such as `results.values[1]`;
/// - an object with the key `state` that is not one of the two tags (the unavailable tag with only the key
///   `state`, or the nonfinite tag with the keys `state` and `value` and one of the three value names).
///
/// The checks keep the file truthful: `serde_json` writes a nonfinite `f64` as `null`, which would erase the
/// difference between NaN and a missing value.
pub fn run_results_document(
    run_name: &str,
    elapsed_seconds: f64,
    settings: Value,
    results: Value,
) -> Result<Value> {
    if run_name.is_empty() {
        return Err(invalid("run_name must not be empty".into()));
    }
    if !elapsed_seconds.is_finite() || elapsed_seconds < 0.0 {
        return Err(invalid(format!(
            "elapsed_seconds must be finite and nonnegative; received {elapsed_seconds}"
        )));
    }
    for (name, value) in [("settings", &settings), ("results", &results)] {
        if !value.is_object() {
            return Err(invalid(format!("{name} must be a JSON object")));
        }
        check_value(value, name)?;
    }
    let mut document = Map::new();
    document.insert("schema".into(), Value::from(RUN_RESULTS_SCHEMA));
    document.insert("run_name".into(), Value::from(run_name));
    document.insert("implementation".into(), Value::from(IMPLEMENTATION));
    document.insert("elapsed_seconds".into(), number(elapsed_seconds));
    document.insert("settings".into(), settings);
    document.insert("results".into(), results);
    Ok(Value::Object(document))
}

/// Return an input error with `message`.
fn invalid(message: String) -> DesignOptError {
    DesignOptError::InvalidInput(message)
}

/// Check one value of a results document and its children.
///
/// Inputs: the value and its key path, such as `results.sphere.box`. Output: `Ok` when the value holds no
/// `null` and every object with the key `state` is one of the two tags. A tag is a leaf, so its children
/// are not visited. Errors: the `InvalidInput` texts of [`run_results_document`].
fn check_value(value: &Value, path: &str) -> Result<()> {
    match value {
        Value::Null => Err(invalid(format!(
            "run results contain null at {path}; write floats with number() and missing values with unavailable()"
        ))),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .try_for_each(|(index, item)| check_value(item, &format!("{path}[{index}]"))),
        Value::Object(entries) if entries.contains_key(STATE_KEY) => {
            if is_tag(entries) {
                Ok(())
            } else {
                Err(invalid(format!(
                    "run results object at {path} uses the reserved key state outside the unavailable and nonfinite tags"
                )))
            }
        }
        Value::Object(entries) => entries
            .iter()
            .try_for_each(|(key, item)| check_value(item, &format!("{path}.{key}"))),
        Value::Bool(_) | Value::Number(_) | Value::String(_) => Ok(()),
    }
}

/// Return true when an object is the unavailable tag or a nonfinite tag of the format.
fn is_tag(entries: &Map<String, Value>) -> bool {
    match entries.get(STATE_KEY).and_then(Value::as_str) {
        Some("unavailable") => entries.len() == 1,
        Some("nonfinite") => {
            entries.len() == 2
                && entries
                    .get("value")
                    .and_then(Value::as_str)
                    .is_some_and(|name| NONFINITE_NAMES.contains(&name))
        }
        _ => false,
    }
}
