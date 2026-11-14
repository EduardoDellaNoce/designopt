//! Enumerate allowed complete sharing groups with an explicit search-state budget.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

/// Completed assignments and the exact admitted search-state count.
#[derive(Debug, Clone, Serialize)]
pub struct RestrictedAssignmentEnumeration {
    /// One assignment collection per independent component type.
    pub schemes_by_component: Vec<Vec<AssignmentScheme>>,
    /// True exactly when every component search ended naturally.
    pub complete: bool,
    /// Completion or the operation-wide state-budget stop.
    pub stop_reason: FamilyStopReason,
    /// New restricted-growth states entered. Resuming a frame costs no new state.
    pub visited_states: usize,
}

/// Enumerate allowed group patterns for independent component types.
/// Each component supplies Boolean rows of its declared variant width. Empty rows are ignored.
/// A group must match a complete allowed row; partial groups only require an allowed extension.
/// One optional nonnegative budget covers all components. Results retain the completed prefix.
pub fn restricted_assignment_schemes(
    n_variants: &[usize],
    patterns_by_component: &[Vec<Vec<bool>>],
    order: AssignmentOrder,
    evaluation_budget: Option<usize>,
) -> Result<RestrictedAssignmentEnumeration> {
    if n_variants.len() != patterns_by_component.len() {
        return Err(DesignOptError::InvalidInput(
            "variant counts must match component pattern collections".into(),
        ));
    }
    let mut result = RestrictedAssignmentEnumeration {
        schemes_by_component: Vec::new(),
        complete: true,
        stop_reason: FamilyStopReason::Completed,
        visited_states: 0,
    };
    for (&width, supplied) in n_variants.iter().zip(patterns_by_component) {
        if supplied.iter().any(|row| row.len() != width) {
            return Err(DesignOptError::InvalidInput(
                "allowed_patterns must have the declared variant width".into(),
            ));
        }
        let mut patterns = Vec::new();
        for row in supplied.iter().filter(|row| row.iter().any(|value| *value)) {
            if !patterns.contains(row) {
                patterns.push(row.clone());
            }
        }
        let mut schemes = Vec::new();
        if !result.complete
            || patterns.is_empty()
            || (0..width).any(|i| !patterns.iter().any(|row| row[i]))
        {
            result.schemes_by_component.push(schemes);
            continue;
        }
        // A partial group survives when some allowed row starts with its membership prefix.
        let prefixes = PatternPrefixes::new(&patterns);
        // One stack entry enters one new state. A saved continuation tries the next group.
        let mut labels = vec![0; width];
        let mut stack = vec![(1_usize, 1_usize, 0_usize)];
        while let Some((position, groups, next_group)) = stack.pop() {
            if next_group == 0 {
                if evaluation_budget.is_some_and(|limit| result.visited_states >= limit) {
                    result.complete = false;
                    result.stop_reason = FamilyStopReason::EvaluationBudget;
                    break;
                }
                add_count(&mut result.visited_states, 1)?;
            }
            if position == width {
                schemes.push(AssignmentScheme::new(labels.clone())?);
                continue;
            }
            if next_group > groups {
                continue;
            }
            stack.push((position, groups, next_group + 1));
            labels[position] = next_group;
            let new_groups = groups.max(next_group + 1);
            // The rule: each group has an allowed row with `row[i] == (labels[i] == group)` for every
            // assigned position `i`. One walk of the prefix tree tests it for one group.
            let extendable = (0..new_groups)
                .all(|group| prefixes.contains((0..=position).map(|i| labels[i] == group)));
            if extendable {
                stack.push((position + 1, new_groups, 0));
            }
        }
        if order == AssignmentOrder::ByGroups {
            schemes.sort_by(|a, b| {
                a.number_of_groups()
                    .cmp(&b.number_of_groups())
                    .then_with(|| a.cmp(b))
            });
        }
        result.schemes_by_component.push(schemes);
    }
    Ok(result)
}
