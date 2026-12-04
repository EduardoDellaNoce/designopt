//! Apply common limits after validating and resolving every case in a batch.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::components::ComponentCountSchedule;

/// Common limits on executed settings. None leaves that setting uncapped.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchCaseLimits {
    /// Positive maximum phase-schedule entry after one common batch scaling factor.
    /// The factor is `min(1, sample_count / largest resolved phase entry of all cases)`, and each entry
    /// becomes `max(1, floor(entry * factor))`. One factor keeps the relative sample counts before rounding:
    /// a limit of 20 scales entries 80 and 20 to 20 and 5.
    pub sample_count: Option<usize>,
    /// Nonnegative cap applied independently to both resolved phase iteration counts.
    pub maximum_iterations: Option<usize>,
    /// Nonnegative cap on each case's total model row budget.
    pub maximum_function_evaluations: Option<usize>,
}

impl BatchCaseLimits {
    /// Require a positive optional sample limit. Integer iteration/evaluation caps can be zero.
    pub fn validate(&self) -> Result<()> {
        if self.sample_count == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "case_limits.sample_count must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Observable changes caused by common case limits, independent of optimization-result retention.
#[derive(Debug, Clone, Default, Serialize)]
pub struct BatchCaseLimitDiagnostics {
    /// IDs whose resolved settings changed.
    pub changed_cases: Vec<String>,
    /// Distinct declared cases that execute equal resolved settings after limiting.
    pub equalized_cases: Vec<(String, String)>,
}

/// Executed options in case order, together with explicit changed/equalized-case evidence.
#[derive(Debug, Clone)]
pub struct BatchCasePreparation<O> {
    pub executed_options: Vec<O>,
    pub diagnostics: BatchCaseLimitDiagnostics,
}

/// Scale a positive sample count, rounding down and retaining at least one row.
fn scaled(count: usize, factor: f64) -> usize {
    ((count as f64 * factor).floor() as usize).max(1)
}

/// Compare resolved settings before and after limits without maintaining a separate option inventory.
///
/// Inputs: the cases, their resolved options before the limits, and the executed options. Output: the
/// changed cases in case order, and the equalized pairs `(i, j)` with `i < j` in lexicographic order.
/// A pair is equalized when its declared snapshots differ and its executed snapshots are equal.
///
/// The cases are first grouped by equal executed snapshot: each case is compared with one
/// representative of each group. Snapshot equality is an equivalence relation (serialized options hold
/// no NaN), so two cases share a group exactly when their executed snapshots are equal. The declared
/// snapshots are then compared only inside one group. This gives the same pairs as a test of every pair,
/// with `n * groups` comparisons plus the pairs inside each group, instead of `n (n - 1) / 2` pairs.
fn changes<O: Serialize>(
    cases: &[BatchCase<O>],
    before: &[O],
    after: &[O],
) -> Result<BatchCaseLimitDiagnostics> {
    let snapshot = |options: &O| {
        serde_json::to_value(options).map_err(|error| {
            DesignOptError::InvalidInput(format!("batch options cannot be compared: {error}"))
        })
    };
    let previous = before.iter().map(snapshot).collect::<Result<Vec<_>>>()?;
    let executed = after.iter().map(snapshot).collect::<Result<Vec<_>>>()?;
    // Group the case indices by equal executed snapshot, in first-occurrence order.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_of = vec![0; cases.len()];
    for i in 0..cases.len() {
        match groups
            .iter()
            .position(|members| executed[members[0]] == executed[i])
        {
            Some(group) => {
                groups[group].push(i);
                group_of[i] = group;
            }
            None => {
                group_of[i] = groups.len();
                groups.push(vec![i]);
            }
        }
    }
    let mut result = BatchCaseLimitDiagnostics::default();
    for i in 0..cases.len() {
        if previous[i] != executed[i] {
            result.changed_cases.push(cases[i].id.clone());
        }
        // Later members of the same group, in ascending order, keep the lexicographic pair order.
        for &j in groups[group_of[i]].iter().filter(|&&j| j > i) {
            if previous[i] != previous[j] {
                result
                    .equalized_cases
                    .push((cases[i].id.clone(), cases[j].id.clone()));
            }
        }
    }
    Ok(result)
}

/// Resolve and limit every box case before model work.
/// One scale factor preserves relative sample sizes before flooring. Evaluation caps do not reallocate phase iterations.
pub fn prepare_box_case_limits(
    cases: &[BatchCase<BoxSsoOptions>],
    limits: Option<&BatchCaseLimits>,
) -> Result<BatchCasePreparation<BoxSsoOptions>> {
    validate_batch_cases(cases, BoxSsoOptions::validate)?;
    let mut effective = cases
        .iter()
        .map(|case| case.options.clone())
        .collect::<Vec<_>>();
    let Some(limits) = limits else {
        return Ok(BatchCasePreparation {
            executed_options: effective,
            diagnostics: BatchCaseLimitDiagnostics::default(),
        });
    };
    limits.validate()?;
    for options in &mut effective {
        let (exploration, consolidation) = options.phase_iterations()?;
        if options.exploration_samples.is_empty() {
            options.exploration_samples = vec![options.number_samples];
        }
        if options.consolidation_samples.is_empty() {
            options.consolidation_samples = vec![options.number_samples];
        }
        options.maximum_iterations = None;
        options.maximum_exploration_iterations = Some(exploration);
        options.maximum_consolidation_iterations = Some(consolidation);
    }
    let largest = effective
        .iter()
        .flat_map(|options| {
            options
                .exploration_samples
                .iter()
                .chain(&options.consolidation_samples)
        })
        .copied()
        .max()
        .unwrap_or(1);
    let factor = limits
        .sample_count
        .map_or(1.0, |count| (count as f64 / largest as f64).min(1.0));
    let mut executed = effective.clone();
    for options in &mut executed {
        if limits.sample_count.is_some() {
            options.number_samples = scaled(options.number_samples, factor);
            for count in options
                .exploration_samples
                .iter_mut()
                .chain(&mut options.consolidation_samples)
            {
                *count = scaled(*count, factor);
            }
        }
        if let Some(cap) = limits.maximum_iterations {
            options.maximum_exploration_iterations = options
                .maximum_exploration_iterations
                .map(|count| count.min(cap));
            options.maximum_consolidation_iterations = options
                .maximum_consolidation_iterations
                .map(|count| count.min(cap));
        }
        if let Some(cap) = limits.maximum_function_evaluations {
            options.maximum_function_evaluations = Some(
                options
                    .maximum_function_evaluations
                    .map_or(cap, |count| count.min(cap)),
            );
        }
        options.validate()?;
    }
    Ok(BatchCasePreparation {
        diagnostics: changes(cases, &effective, &executed)?,
        executed_options: executed,
    })
}

/// Resolve one component phase schedule without modifying the shared options implementation.
///
/// Output: the phase schedule, else the sample schedule, else `Fixed(number_samples)`. The sibling
/// module `comparison` reads it for the executed `exploration_samples` and `consolidation_samples`.
pub(super) fn resolved_schedule(
    options: &ComponentSsoOptions,
    phase: OptimizationPhase,
) -> ComponentCountSchedule {
    let phase = if phase == OptimizationPhase::Exploration {
        &options.exploration_samples
    } else {
        &options.consolidation_samples
    };
    phase
        .as_ref()
        .or(options.sample_schedule.as_ref())
        .cloned()
        .unwrap_or(ComponentCountSchedule::Fixed(options.number_samples))
}

/// Return the largest entry in a validated positive component schedule.
fn largest_entry(schedule: &ComponentCountSchedule) -> usize {
    match schedule {
        ComponentCountSchedule::Fixed(count) => *count,
        ComponentCountSchedule::Values(values) => values.iter().copied().max().unwrap_or(1),
    }
}

/// Preserve a schedule's scalar/vector form while applying the common factor.
fn scale_schedule(schedule: &mut ComponentCountSchedule, factor: f64) {
    match schedule {
        ComponentCountSchedule::Fixed(count) => *count = scaled(*count, factor),
        ComponentCountSchedule::Values(values) => {
            for count in values {
                *count = scaled(*count, factor);
            }
        }
    }
}

/// Resolve and limit every component case before model work.
/// Phase schedules become explicit before caps change, so evaluation and iteration limits remain independent.
pub fn prepare_component_case_limits(
    cases: &[BatchCase<ComponentSsoOptions>],
    limits: Option<&BatchCaseLimits>,
) -> Result<BatchCasePreparation<ComponentSsoOptions>> {
    validate_batch_cases(cases, ComponentSsoOptions::validate)?;
    let mut effective = cases
        .iter()
        .map(|case| case.options.clone())
        .collect::<Vec<_>>();
    let Some(limits) = limits else {
        return Ok(BatchCasePreparation {
            executed_options: effective,
            diagnostics: BatchCaseLimitDiagnostics::default(),
        });
    };
    limits.validate()?;
    for options in &mut effective {
        let (exploration, consolidation) = options.phase_iterations()?;
        options.exploration_samples =
            Some(resolved_schedule(options, OptimizationPhase::Exploration));
        options.consolidation_samples =
            Some(resolved_schedule(options, OptimizationPhase::Consolidation));
        options.maximum_iterations = None;
        options.maximum_exploration_iterations = Some(exploration);
        options.maximum_consolidation_iterations = Some(consolidation);
    }
    let largest = effective
        .iter()
        .flat_map(|options| [&options.exploration_samples, &options.consolidation_samples])
        .filter_map(Option::as_ref)
        .map(largest_entry)
        .max()
        .unwrap_or(1);
    let factor = limits
        .sample_count
        .map_or(1.0, |count| (count as f64 / largest as f64).min(1.0));
    let mut executed = effective.clone();
    for options in &mut executed {
        if limits.sample_count.is_some() {
            options.number_samples = scaled(options.number_samples, factor);
            for schedule in [
                &mut options.sample_schedule,
                &mut options.exploration_samples,
                &mut options.consolidation_samples,
            ]
            .into_iter()
            .flatten()
            {
                scale_schedule(schedule, factor);
            }
        }
        if let Some(cap) = limits.maximum_iterations {
            options.maximum_exploration_iterations = options
                .maximum_exploration_iterations
                .map(|count| count.min(cap));
            options.maximum_consolidation_iterations = options
                .maximum_consolidation_iterations
                .map(|count| count.min(cap));
        }
        if let Some(cap) = limits.maximum_function_evaluations {
            options.maximum_function_evaluations = Some(
                options
                    .maximum_function_evaluations
                    .map_or(cap, |count| count.min(cap)),
            );
        }
        options.validate()?;
    }
    Ok(BatchCasePreparation {
        diagnostics: changes(cases, &effective, &executed)?,
        executed_options: executed,
    })
}
