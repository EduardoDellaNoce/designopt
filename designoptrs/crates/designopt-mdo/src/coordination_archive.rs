//! Read distributed decisions without evaluating the original functions.
//!
//! The archive checks counts and recomputes feasibility from the retained
//! responses and residuals. It cannot certify the model equations without
//! the original callbacks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{CoordinationResult, CoordinationStep, scaled_difference};
use designopt_core::{DesignOptError, Result};
use serde::{Deserialize, Serialize};
use std::fs::{File, read};
use std::io::Write;
use std::path::Path;
const FORMAT: &str = "designopt-rs.coordination/1";

// JSON null would lose the distinction between an unavailable measure
// and missing data. Only nonnegative measures may use this representation.
pub(crate) mod measure {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Measure {
        Number(f64),
        Special(String),
    }
    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if *value == f64::INFINITY {
            serializer.serialize_str("+inf")
        } else {
            serializer.serialize_f64(*value)
        }
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<f64, D::Error> {
        match Measure::deserialize(de)? {
            Measure::Number(v) if v >= 0. && v.is_finite() => Ok(v),
            Measure::Special(v) if v == "+inf" => Ok(f64::INFINITY),
            _ => Err(D::Error::custom("Expected a nonnegative measure or +inf.")),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive<T> {
    format: String,
    result: T,
}

fn invalid() -> DesignOptError {
    DesignOptError::InvalidInput("Inconsistent distributed optimization record.".into())
}

impl CoordinationResult {
    fn verify_step(&self, t: &CoordinationStep) -> Result<()> {
        let nx = self.design_names.len();
        let ny = self.output_names.len();
        let width = |terms: &[crate::TermRecord]| {
            terms.iter().try_fold(0usize, |n, t| n.checked_add(t.width))
        };
        if width(&self.model.inequalities) != Some(t.inequalities.len())
            || width(&self.model.equalities) != Some(t.equalities.len())
            || t.design.len() != nx
            || t.outputs.len() != ny
            || t.responses.len() != ny
            || t.response_check.as_ref().is_some_and(|v| v.len() != ny)
            || t.discipline_rows > self.work.total()
            || t.number == 0
            || t.elapsed_seconds > self.elapsed_seconds
            || t.step < 0.
            || t.step.is_nan()
            || t.extra_error < 0.
            || t.local_error < 0.
            || !t.objective_value.is_finite()
            || t.elapsed_seconds < 0.
            || t.decisions
                .iter()
                .any(|d| d.discipline_rows > t.discipline_rows)
        {
            return Err(invalid());
        }
        let max_error = |a: &ndarray::Array1<f64>, b: &ndarray::Array1<f64>| {
            a.iter()
                .zip(b)
                .zip(&self.model.output_scales)
                .map(|((&x, &y), &u)| scaled_difference(x, y, u).abs())
                .fold(0., f64::max)
        };
        let mut error = max_error(&t.outputs, &t.responses)
            .max(t.extra_error)
            .max(t.local_error);
        if let Some(y) = &t.response_check {
            error = error.max(max_error(&t.responses, y));
        } else if error <= self.options.tolerance
            && self
                .model
                .coupling_columns
                .iter()
                .any(|&i| t.outputs[i - nx] != t.responses[i - nx])
        {
            return Err(invalid());
        }
        let violation = t
            .inequalities
            .iter()
            .copied()
            .chain(t.equalities.iter().map(|x| x.abs()))
            .fold(0., f64::max);
        let bounded = t
            .design
            .iter()
            .enumerate()
            .all(|(i, x)| (self.model.lower[i]..=self.model.upper[i]).contains(x));
        if error != t.scaled_error
            || violation != t.violation
            || t.feasible != (bounded && violation.max(error) <= self.options.tolerance)
        {
            return Err(invalid());
        }
        Ok(())
    }

    fn verify_archive(&self) -> Result<()> {
        let nx = self.design_names.len();
        let ny = self.output_names.len();
        let n = self.model.disciplines.len();
        let total = self
            .work
            .rows
            .iter()
            .try_fold(0usize, |x, &v| x.checked_add(v))
            .ok_or_else(invalid)?;
        let last = self.final_observation.as_ref();
        self.model.check_model(nx, ny, self.work.rows.len(), None)?;
        if let Some(failure) = &self.work.local_failure {
            self.model.check_local_failure(failure)?;
        }
        self.options.history_options.validate()?;
        self.options.analysis.validate()?;
        if self.options.max_iterations == 0
            || self.options.max_system_evaluations == 0
            || self.elapsed_seconds < 0.
            || self.options.step_tolerance < 0.
            || self.model.objectives.is_empty()
            || self
                .work
                .calls
                .iter()
                .zip(&self.work.rows)
                .any(|(c, r)| c > r)
            || self.pending.iter().any(|d| d.discipline_rows > total)
            || nx == 0
            || ny == 0
            || n == 0
            || self.work.rows.len() != n
            || self.work.calls.len() != n
            || self.design_scales.len() != nx
            || self.initial_outputs.len() != ny
            || self
                .design_scales
                .iter()
                .any(|&x| !x.is_finite() || x <= 0.)
            || self.options.tolerance < 0.
            || self.options.max_discipline_rows != self.work.max_discipline_rows
            || self.options.max_discipline_rows.is_some_and(|c| total > c)
            || self.system_evaluations > self.options.max_system_evaluations
            || self.work.exhausted != (self.status == "max_discipline_rows")
            || self.work.local_failure.is_some() != (self.status == "local_solve_failed")
            || self.status.is_empty()
            || self.feasible != last.map(|t| t.feasible)
            || self.success != (self.status == "converged")
            || self.success && self.feasible != Some(true)
            || self.first_feasible.is_some() != self.best_feasible.is_some()
            || self
                .history
                .windows(2)
                .any(|w| w[0].number >= w[1].number || w[0].discipline_rows > w[1].discipline_rows)
        {
            return Err(invalid());
        }
        for (owners, width) in [
            (&self.decomposition.designs, nx),
            (&self.decomposition.objectives, self.model.objectives.len()),
            (
                &self.decomposition.inequalities,
                self.model.inequalities.len(),
            ),
            (&self.decomposition.equalities, self.model.equalities.len()),
        ] {
            if owners.len() != width || owners.iter().flatten().any(|&d| d >= n) {
                return Err(invalid());
            }
        }
        let mut seen = std::collections::BTreeMap::new();
        for t in self
            .history
            .iter()
            .chain(last)
            .chain(&self.first_feasible)
            .chain(&self.best_feasible)
        {
            self.verify_step(t)?;
            // History and summary fields can reference the same check.
            if let Some(other) = seen.insert(t.number, t)
                && serde_json::to_vec(other).map_err(|_| invalid())?
                    != serde_json::to_vec(t).map_err(|_| invalid())?
            {
                return Err(invalid());
            }
            if last.is_none_or(|v| v.number < t.number || v.discipline_rows < t.discipline_rows)
                || t.feasible
                    && (self
                        .first_feasible
                        .as_ref()
                        .is_none_or(|v| !v.feasible || v.number > t.number)
                        || self
                            .best_feasible
                            .as_ref()
                            .is_none_or(|v| !v.feasible || v.objective_value > t.objective_value))
            {
                return Err(invalid());
            }
        }
        if self.first_feasible.as_ref().is_some_and(|v| !v.feasible)
            || self.best_feasible.as_ref().is_some_and(|v| !v.feasible)
        {
            return Err(invalid());
        }
        Ok(())
    }
}

/// Save a distributed solve at a new path.
///
/// # Errors
/// Invalid records, unsupported numerical values, an existing file or failed output.
pub fn write_coordination_results(
    path: impl AsRef<Path>,
    result: &CoordinationResult,
) -> Result<()> {
    result.verify_archive()?;
    let data = serde_json::to_vec(&Archive {
        format: FORMAT.to_owned(),
        result,
    })
    .map_err(|e| invalid_json(e.to_string()))?;
    let _: Archive<CoordinationResult> =
        serde_json::from_slice(&data).map_err(|e| invalid_json(e.to_string()))?;
    File::create_new(path)
        .and_then(|mut f| f.write_all(&data))
        .map_err(|e| DesignOptError::Io(e.to_string()))
}
fn invalid_json(reason: String) -> DesignOptError {
    DesignOptError::InvalidInput(reason)
}

/// Load distributed decisions without the model or any custom drivers.
///
/// # Errors
/// Missing file, incompatible format or contradictory verification data.
pub fn read_coordination_results(path: impl AsRef<Path>) -> Result<CoordinationResult> {
    let data = read(path).map_err(|e| DesignOptError::Io(e.to_string()))?;
    let record: Archive<CoordinationResult> =
        serde_json::from_slice(&data).map_err(|e| invalid_json(e.to_string()))?;
    if record.format != FORMAT {
        return Err(invalid());
    }
    record.result.verify_archive()?;
    Ok(record.result)
}
