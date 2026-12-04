//! Enumerate set partitions and allowed sharing groups under a search-state budget.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

/// Set partitions from a budgeted enumeration, with the exact count of entered search states.
#[derive(Debug, Clone, Serialize)]
pub struct AssignmentEnumeration {
    /// Canonical assignments found, in the order of [`AssignmentIter`] with the same order. A stopped
    /// enumeration keeps the prefix that it found, without a checkpoint to resume from.
    pub schemes: Vec<AssignmentScheme>,
    /// True exactly when the enumeration ended naturally, so `schemes` holds every set partition.
    pub complete: bool,
    /// `Completed`, or `EvaluationBudget` when the state budget stopped the enumeration.
    pub stop_reason: FamilyStopReason,
    /// Entered search states: partial assignments of length at least one, each counted once. Zero
    /// variants have one state, the empty partition.
    pub visited_states: usize,
}

/// Enumerate every set partition of `n_variants` products, with an optional budget of search states.
///
/// A search state is a restricted-growth prefix of length `L >= 1`. The depth-first search counts a
/// state once, when it enters it; resuming a state to try its next label costs nothing.
///
/// - [`AssignmentOrder::RestrictedGrowth`]: one traversal from the root `(0)`. A state of length `L < n`
///   has the children `0, ..., max + 1` in increasing order. A complete run enters `B(1) + ... + B(n)`
///   states (Bell numbers).
/// - [`AssignmentOrder::ByGroups`]: one traversal for each target group count `t = 1, ..., n`. The search
///   enters a child only when its group count `g` satisfies `g <= t` and `g + (n - L) >= t`, because each
///   of the `n - L` open positions adds at most one group.
///
/// `evaluation_budget = None` sets no limit. Otherwise the search stops just before it would enter a
/// state beyond the budget, so a search that needs exactly `budget` states completes. Zero variants enter
/// one state, the empty partition, so a zero budget gives no assignment there. A complete run returns the
/// assignments of [`AssignmentIter`] with the same order; a stopped run returns a prefix of them.
///
/// # Errors
///
/// `Numerical` when the state counter overflows `usize`.
///
/// # Examples
///
/// ```
/// use designopt_sso::family::{AssignmentOrder, enumerate_assignment_schemes};
///
/// let full = enumerate_assignment_schemes(3, AssignmentOrder::RestrictedGrowth, None).unwrap();
/// assert_eq!((full.schemes.len(), full.visited_states), (5, 8));
/// let by_groups = enumerate_assignment_schemes(3, AssignmentOrder::ByGroups, None).unwrap();
/// assert_eq!(by_groups.visited_states, 12);
/// let stopped = enumerate_assignment_schemes(3, AssignmentOrder::RestrictedGrowth, Some(4)).unwrap();
/// assert!(!stopped.complete);
/// ```
pub fn enumerate_assignment_schemes(
    n_variants: usize,
    order: AssignmentOrder,
    evaluation_budget: Option<usize>,
) -> Result<AssignmentEnumeration> {
    let mut result = AssignmentEnumeration {
        schemes: Vec::new(),
        complete: true,
        stop_reason: FamilyStopReason::Completed,
        visited_states: 0,
    };
    // Enter one state, or stop when the budget is spent. Return whether the state was entered.
    let enter = |result: &mut AssignmentEnumeration| -> Result<bool> {
        if evaluation_budget.is_some_and(|limit| result.visited_states >= limit) {
            result.complete = false;
            result.stop_reason = FamilyStopReason::EvaluationBudget;
            return Ok(false);
        }
        add_count(&mut result.visited_states, 1)?;
        Ok(true)
    };
    if n_variants == 0 {
        if enter(&mut result)? {
            result.schemes.push(AssignmentScheme::new(Vec::new())?);
        }
        return Ok(result);
    }
    let targets: Vec<Option<usize>> = match order {
        AssignmentOrder::ByGroups => (1..=n_variants).map(Some).collect(),
        AssignmentOrder::RestrictedGrowth => vec![None],
    };
    let mut labels = vec![0; n_variants];
    for target in targets {
        // The root `(0)` meets every group-count test: g = 1 <= t and 1 + (n - 1) >= t.
        if !enter(&mut result)? {
            return Ok(result);
        }
        if n_variants == 1 {
            result.schemes.push(AssignmentScheme::new(labels.clone())?);
            continue;
        }
        // Frame: (assigned length L, largest label, next label to try at position L).
        let mut stack = vec![(1_usize, 0_usize, 0_usize)];
        while let Some((length, maximum, label)) = stack.pop() {
            if label > maximum + 1 {
                continue;
            }
            stack.push((length, maximum, label + 1));
            let child_maximum = maximum.max(label);
            let groups = child_maximum + 1;
            let child_length = length + 1;
            if target.is_some_and(|target| {
                groups > target || groups + (n_variants - child_length) < target
            }) {
                continue;
            }
            if !enter(&mut result)? {
                return Ok(result);
            }
            labels[length] = label;
            if child_length == n_variants {
                result.schemes.push(AssignmentScheme::new(labels.clone())?);
            } else {
                stack.push((child_length, child_maximum, 0));
            }
        }
    }
    Ok(result)
}

/// Completed assignments and the exact admitted search-state count.
#[derive(Debug, Clone, Serialize)]
pub struct RestrictedAssignmentEnumeration {
    /// The assignments of each component type, in component order.
    pub schemes_by_component: Vec<Vec<AssignmentScheme>>,
    /// True exactly when every component search ended naturally.
    pub complete: bool,
    /// `Completed`, or `EvaluationBudget` when the budget of the call stopped a search.
    pub stop_reason: FamilyStopReason,
    /// Entered search states of all components, as in [`AssignmentEnumeration::visited_states`].
    pub visited_states: usize,
}

/// Enumerate, for each component type, the assignments whose groups are all allowed patterns.
///
/// Component `c` has `n_variants[c]` variants and the allowed rows `patterns_by_component[c]`. Rows
/// without a `true` entry and repeated rows are ignored. A component with zero variants gets the empty
/// assignment after one state, as [`enumerate_assignment_schemes`] does. Another component whose rows
/// leave a variant uncovered, or that has no row, gets no assignment. The search prunes a partial group that no allowed
/// row can extend. One optional budget of search states covers all components. After a stop, the stopped
/// component keeps the assignments found, and every later component gets an empty list.
/// [`AssignmentOrder::ByGroups`] sorts each list by group count, then lexicographically.
///
/// # Errors
///
/// - `InvalidInput` when `n_variants` and `patterns_by_component` differ in length, or a row does not
///   have its declared width.
/// - `Numerical` when the state counter overflows `usize`.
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
        // Zero variants have one assignment, the empty one, whatever the rows hold (vacuous truth).
        if width == 0 && result.complete {
            if evaluation_budget.is_some_and(|limit| result.visited_states >= limit) {
                result.complete = false;
                result.stop_reason = FamilyStopReason::EvaluationBudget;
            } else {
                add_count(&mut result.visited_states, 1)?;
                schemes.push(AssignmentScheme::new(Vec::new())?);
            }
            result.schemes_by_component.push(schemes);
            continue;
        }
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
