//! Group product variants and optimize shared component designs in native Rust.
//!
//! An assignment is a set partition. Equal labels select variants that share one design.
//! A commonality pattern is a Boolean vector that selects one possible group.
//! Exact box intersections can prove emptiness. A finite search miss cannot prove emptiness.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, score_deficits};
use designopt_regions::CandidateRegion;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::{Rng, RngCore};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// Canonical labels of a set partition, stored in product-variant order.
/// The first label is zero. Each later label is at most the previous maximum plus one.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct AssignmentScheme {
    groups: Vec<usize>,
}

impl AssignmentScheme {
    /// Validate canonical nonnegative labels and return their owned assignment.
    /// Empty input describes the single partition of an empty variant set.
    pub fn new(groups: Vec<usize>) -> Result<Self> {
        let mut next_label = 0;
        for &group in &groups {
            if group > next_label {
                return Err(DesignOptError::InvalidInput(
                    "assignment labels must form a zero-based restricted-growth string".into(),
                ));
            }
            if group == next_label {
                next_label += 1;
            }
        }
        Ok(Self { groups })
    }

    /// Relabel arbitrary nonnegative identifiers in first-occurrence order.
    /// Return the same partition with unique canonical labels.
    pub fn canonicalize(labels: &[usize]) -> Self {
        let mut mapping = BTreeMap::new();
        let groups = labels
            .iter()
            .map(|label| {
                let next = mapping.len();
                *mapping.entry(*label).or_insert(next)
            })
            .collect();
        Self { groups }
    }

    /// Return one canonical group label per product variant.
    pub fn groups(&self) -> &[usize] {
        &self.groups
    }

    /// Return the number of nonempty groups, or zero for an empty partition.
    pub fn number_of_groups(&self) -> usize {
        self.groups.iter().max().map_or(0, |value| value + 1)
    }

    /// Return the variant indices of each group in canonical label order.
    pub fn memberships(&self) -> Vec<Vec<usize>> {
        let mut members = vec![Vec::new(); self.number_of_groups()];
        for (variant, &group) in self.groups.iter().enumerate() {
            members[group].push(variant);
        }
        members
    }
}

/// Repeatable ordering for lazy set-partition enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssignmentOrder {
    /// Increase group count first, then increase canonical labels lexicographically.
    ByGroups,
    /// Increase canonical labels lexicographically without sorting group counts.
    RestrictedGrowth,
}

/// One depth-first search frame for canonical assignment generation.
#[derive(Debug, Clone)]
struct AssignmentFrame {
    position: usize,
    maximum: usize,
    candidate: usize,
}

/// Lazy canonical partitions with memory proportional to variant count and supplied restrictions.
/// No Bell-number calculation or complete collection is required before the first result.
#[derive(Debug, Clone)]
pub struct AssignmentIter {
    labels: Vec<usize>,
    stack: Vec<AssignmentFrame>,
    order: AssignmentOrder,
    target_groups: usize,
    allowed: Option<Vec<Vec<bool>>>,
    empty_pending: bool,
}

impl AssignmentIter {
    /// Enumerate every partition of `n_variants` in the selected order.
    /// The empty set produces one empty assignment. Callers can stop after any prefix.
    pub fn new(n_variants: usize, order: AssignmentOrder) -> Self {
        Self {
            labels: vec![0; n_variants],
            stack: if n_variants == 0 {
                Vec::new()
            } else {
                vec![AssignmentFrame {
                    position: 1,
                    maximum: 0,
                    candidate: 0,
                }]
            },
            order,
            target_groups: 1,
            allowed: None,
            empty_pending: n_variants == 0,
        }
    }

    /// Enumerate partitions whose complete groups occur in `patterns`.
    /// Each nonempty Boolean row has `n_variants` entries. Empty pattern input admits no nonempty partition.
    /// Partial groups prune only when no allowed row can extend them without changing assigned labels.
    pub fn restricted(
        n_variants: usize,
        patterns: &[Vec<bool>],
        order: AssignmentOrder,
    ) -> Result<Self> {
        validate_patterns(patterns, n_variants)?;
        let mut iterator = Self::new(n_variants, order);
        iterator.allowed = Some(patterns.to_vec());
        Ok(iterator)
    }

    /// Check whether every prefix group can still become one supplied allowed pattern.
    /// Assigned variants cannot move groups. Unassigned variants remain available for extension.
    fn prefix_allowed(&self, position: usize, maximum: usize) -> bool {
        self.allowed.as_ref().is_none_or(|patterns| {
            (0..=maximum).all(|group| {
                patterns.iter().any(|pattern| {
                    (0..position).all(|index| pattern[index] == (self.labels[index] == group))
                })
            })
        })
    }
}

impl Iterator for AssignmentIter {
    type Item = AssignmentScheme;

    /// Return the next canonical partition, or `None` after complete traversal.
    /// Iterative depth-first search keeps the defining label decisions visible and avoids recursive stack growth.
    fn next(&mut self) -> Option<Self::Item> {
        if self.empty_pending {
            self.empty_pending = false;
            return Some(AssignmentScheme { groups: Vec::new() });
        }
        loop {
            while let Some(frame) = self.stack.pop() {
                let groups = frame.maximum + 1;
                if self.order == AssignmentOrder::ByGroups
                    && (groups > self.target_groups
                        || groups + self.labels.len() - frame.position < self.target_groups)
                {
                    continue;
                }
                if !self.prefix_allowed(frame.position, frame.maximum) {
                    continue;
                }
                if frame.position == self.labels.len() {
                    return Some(AssignmentScheme {
                        groups: self.labels.clone(),
                    });
                }
                if frame.candidate > frame.maximum + 1 {
                    continue;
                }
                self.stack.push(AssignmentFrame {
                    candidate: frame.candidate + 1,
                    ..frame.clone()
                });
                self.labels[frame.position] = frame.candidate;
                self.stack.push(AssignmentFrame {
                    position: frame.position + 1,
                    maximum: frame.maximum.max(frame.candidate),
                    candidate: 0,
                });
            }
            if self.order != AssignmentOrder::ByGroups || self.target_groups >= self.labels.len() {
                return None;
            }
            self.target_groups += 1;
            self.stack.push(AssignmentFrame {
                position: 1,
                maximum: 0,
                candidate: 0,
            });
        }
    }
}

/// Count partitions of `n_elements` into each possible group count using checked `u128` arithmetic.
/// Entry `k` is the Stirling number S(n,k). The empty set has S(0,0)=1.
/// The recurrence S(n,k)=k*S(n-1,k)+S(n-1,k-1) inserts the last element into an old or new group.
pub fn stirling_numbers(n_elements: usize) -> Result<Vec<u128>> {
    let mut row = vec![1_u128];
    for size in 1..=n_elements {
        let mut next = vec![0_u128; size + 1];
        for groups in 1..=size {
            next[groups] = row
                .get(groups)
                .copied()
                .unwrap_or(0)
                .checked_mul(groups as u128)
                .and_then(|value| value.checked_add(row[groups - 1]))
                .ok_or_else(|| DesignOptError::Numerical("Stirling count exceeds u128".into()))?;
        }
        row = next;
    }
    Ok(row)
}

/// Return the Bell number, the count of all set partitions of `n_elements`.
/// Checked `u128` arithmetic returns an error when the exact integer is not representable.
pub fn bell_number(n_elements: usize) -> Result<u128> {
    stirling_numbers(n_elements)?
        .into_iter()
        .try_fold(0_u128, |sum, value| {
            sum.checked_add(value)
                .ok_or_else(|| DesignOptError::Numerical("Bell count exceeds u128".into()))
        })
}

/// Collect every partition after checking its Bell count against the optional storage limit.
/// `None` removes the caller's item limit. Integer overflow still returns an explicit error.
pub fn all_assignment_schemes(
    n_variants: usize,
    order: AssignmentOrder,
    maximum_schemes: Option<usize>,
) -> Result<Vec<AssignmentScheme>> {
    let count = bell_number(n_variants)?;
    if maximum_schemes.is_some_and(|limit| count > limit as u128) {
        return Err(DesignOptError::InvalidInput(
            "assignment collection exceeds maximum_schemes".into(),
        ));
    }
    Ok(AssignmentIter::new(n_variants, order).collect())
}

/// Lazy index combinations in lexicographic order, without an integer bit-mask width limit.
#[derive(Debug, Clone)]
struct Combinations {
    n: usize,
    current: Option<Vec<usize>>,
}

impl Combinations {
    /// Initialize k-element combinations of indices 0 through n-1. Invalid k gives an empty stream.
    fn new(n: usize, k: usize) -> Self {
        Self {
            n,
            current: (k <= n).then(|| (0..k).collect()),
        }
    }
}

impl Iterator for Combinations {
    type Item = Vec<usize>;

    /// Yield the current combination, then increase its rightmost movable index.
    fn next(&mut self) -> Option<Self::Item> {
        let output = self.current.clone()?;
        let k = output.len();
        if let Some(position) = (0..k).rev().find(|&i| output[i] < self.n - k + i) {
            let next = self.current.as_mut().expect("current combination exists");
            next[position] += 1;
            for i in position + 1..k {
                next[i] = next[i - 1] + 1;
            }
        } else {
            self.current = None;
        }
        Some(output)
    }
}

/// Lazy Boolean vectors with an exact number of selected entries.
#[derive(Debug, Clone)]
pub struct BinaryVectorIter {
    n_elements: usize,
    combinations: Combinations,
}

impl BinaryVectorIter {
    /// Enumerate length-n Boolean vectors with k true entries in active-index lexicographic order.
    /// k greater than n produces no vectors. n=k=0 produces one empty vector.
    pub fn new(n_elements: usize, n_ones: usize) -> Self {
        Self {
            n_elements,
            combinations: Combinations::new(n_elements, n_ones),
        }
    }
}

impl Iterator for BinaryVectorIter {
    type Item = Vec<bool>;

    /// Return one independently owned Boolean vector, or `None` after the final combination.
    fn next(&mut self) -> Option<Self::Item> {
        self.combinations.next().map(|indices| {
            let mut pattern = vec![false; self.n_elements];
            for index in indices {
                pattern[index] = true;
            }
            pattern
        })
    }
}

/// Lazy nonempty sharing patterns, ordered by decreasing selected-member count.
/// Within a count, false entries increase lexicographically as in Boolean-product order.
#[derive(Debug, Clone)]
pub struct CommonalityPatternIter {
    n_variants: usize,
    minimum_members: usize,
    inactive_count: usize,
    combinations: Combinations,
}

impl CommonalityPatternIter {
    /// Enumerate every nonempty subset. Optionally omit one-variant subsets.
    /// Memory grows with n_variants. No power-of-two allocation or bit-width limit is required.
    pub fn new(n_variants: usize, exclude_singletons: bool) -> Self {
        Self {
            n_variants,
            minimum_members: if exclude_singletons { 2 } else { 1 },
            inactive_count: 0,
            combinations: Combinations::new(n_variants, 0),
        }
    }
}

impl Iterator for CommonalityPatternIter {
    type Item = Vec<bool>;

    /// Return the next pattern, or `None` after every requested cardinality.
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.inactive_count > self.n_variants.saturating_sub(self.minimum_members)
                || self.n_variants < self.minimum_members
            {
                return None;
            }
            if let Some(inactive) = self.combinations.next() {
                let mut pattern = vec![true; self.n_variants];
                for index in inactive {
                    pattern[index] = false;
                }
                return Some(pattern);
            }
            self.inactive_count += 1;
            self.combinations = Combinations::new(self.n_variants, self.inactive_count);
        }
    }
}

/// Collect all nonempty commonality patterns after checking the optional item limit.
/// Singleton exclusion removes n patterns. Counts that exceed `u128` return an error.
pub fn all_commonality_patterns(
    n_variants: usize,
    exclude_singletons: bool,
    maximum_patterns: Option<usize>,
) -> Result<Vec<Vec<bool>>> {
    let mut power = 1_u128;
    for _ in 0..n_variants {
        power = power
            .checked_mul(2)
            .ok_or_else(|| DesignOptError::Numerical("pattern count exceeds u128".into()))?;
    }
    let count = power
        - 1
        - if exclude_singletons {
            n_variants as u128
        } else {
            0
        };
    if maximum_patterns.is_some_and(|limit| count > limit as u128) {
        return Err(DesignOptError::InvalidInput(
            "pattern collection exceeds maximum_patterns".into(),
        ));
    }
    Ok(CommonalityPatternIter::new(n_variants, exclude_singletons).collect())
}

/// Add one selected member to each Boolean row, then remove duplicate rows.
/// Input rows have one common width. Output keeps lexicographic Boolean order.
pub fn increase_binary_cardinality(patterns: &[Vec<bool>]) -> Result<Vec<Vec<bool>>> {
    let width = patterns.first().map_or(0, Vec::len);
    if patterns.iter().any(|pattern| pattern.len() != width) {
        return Err(DesignOptError::InvalidInput(
            "binary vectors must have one common width".into(),
        ));
    }
    let mut output = BTreeSet::new();
    for pattern in patterns {
        for index in 0..width {
            if !pattern[index] {
                let mut extended = pattern.clone();
                extended[index] = true;
                output.insert(extended);
            }
        }
    }
    Ok(output.into_iter().collect())
}

/// Validate nonempty Boolean pattern rows against a declared variant width.
/// An empty pattern collection is valid and admits no groups.
fn validate_patterns(patterns: &[Vec<bool>], width: usize) -> Result<()> {
    if patterns
        .iter()
        .any(|pattern| pattern.len() != width || !pattern.iter().any(|value| *value))
    {
        Err(DesignOptError::InvalidInput(
            "patterns must be nonempty rows matching the variant count".into(),
        ))
    } else {
        Ok(())
    }
}

/// Logical termination of a family operation. Completion describes work, not global optimality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FamilyTermination {
    /// The requested discrete/native schedule ended, or a caller bounded algorithm returned normally.
    /// This does not certify numerical convergence or optimality.
    Complete,
    /// The explicit assignment limit prevented more work.
    AssignmentLimit,
    /// The explicit pattern-query limit prevented more work.
    PatternLimit,
    /// The explicit common-design search limit prevented another search.
    CommonDesignLimit,
    /// The explicit row-region classification limit prevented another classification.
    ClassificationLimit,
    /// The explicit candidate-evaluation limit prevented another evaluation.
    EvaluationLimit,
    /// A caller predicate requested termination before more work.
    Cancelled,
    /// A finite heuristic did not find another verified witness.
    SearchMiss,
    /// A requested verified witness was found before the full search schedule ended.
    WitnessFound,
}

/// Actual work performed by one operation, independent of diagnostic-history retention.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FamilyDiagnostics {
    /// Processed discrete assignment schemes, including exact infeasible schemes.
    pub assignment_evaluations: usize,
    /// Subset queries, including cache hits, or sampled pattern-selection batches in random grouping.
    pub pattern_checks: usize,
    /// Started common-design searches, excluding cache hits and exact subset pruning.
    pub common_design_searches: usize,
    /// Classified design-region pairs. A batch of n rows in m regions costs n*m cells.
    pub classification_cells: usize,
    /// Candidate rows scored during common-design search.
    pub scored_rows: usize,
    /// Family objective callback calls.
    pub objective_evaluations: usize,
    /// User constraint callback calls.
    pub constraint_evaluations: usize,
    /// Reused conclusive subset answers within the current operation.
    pub cache_hits: usize,
    /// Total elapsed wall time in seconds.
    pub elapsed_seconds: f64,
}

/// Checked work increment. Return a numerical error instead of wrapping a diagnostic counter.
fn add_count(counter: &mut usize, increment: usize) -> Result<()> {
    *counter = counter
        .checked_add(increment)
        .ok_or_else(|| DesignOptError::Numerical("family work counter overflow".into()))?;
    Ok(())
}

/// Exact intersection of nonempty finite boxes with one common dimension.
/// Return `None` exactly when a coordinate's maximum lower bound exceeds its minimum upper bound.
/// Inclusive faces retain touching and fixed-coordinate intersections.
pub fn intersect_boxes(boxes: &[DesignBox]) -> Result<Option<DesignBox>> {
    let dimension = validate_boxes(boxes)?;
    let mut lower = boxes[0].lower().clone();
    let mut upper = boxes[0].upper().clone();
    for bounds in &boxes[1..] {
        for coordinate in 0..dimension {
            lower[coordinate] = lower[coordinate].max(bounds.lower()[coordinate]);
            upper[coordinate] = upper[coordinate].min(bounds.upper()[coordinate]);
        }
    }
    if lower.iter().zip(&upper).any(|(a, b)| a > b) {
        Ok(None)
    } else {
        Ok(Some(DesignBox::new(lower, upper)?))
    }
}

/// Return the smallest axis-aligned box containing all nonempty input boxes.
/// Every box has the same positive dimension and finite ordered endpoints.
pub fn all_inclusive_bounds(boxes: &[DesignBox]) -> Result<DesignBox> {
    let dimension = validate_boxes(boxes)?;
    let mut lower = boxes[0].lower().clone();
    let mut upper = boxes[0].upper().clone();
    for bounds in &boxes[1..] {
        for coordinate in 0..dimension {
            lower[coordinate] = lower[coordinate].min(bounds.lower()[coordinate]);
            upper[coordinate] = upper[coordinate].max(bounds.upper()[coordinate]);
        }
    }
    DesignBox::new(lower, upper)
}

/// Require at least one box and one common dimension, then return that dimension.
fn validate_boxes(boxes: &[DesignBox]) -> Result<usize> {
    let Some(first) = boxes.first() else {
        return Err(DesignOptError::InvalidInput(
            "at least one product box is required".into(),
        ));
    };
    if boxes
        .iter()
        .any(|bounds| bounds.dimension() != first.dimension())
    {
        return Err(DesignOptError::InvalidInput(
            "product boxes must have one common dimension".into(),
        ));
    }
    Ok(first.dimension())
}

/// Validate component coordinate lists. Components can overlap, but each list is nonempty and contains no duplicates.
fn validate_components(components: &[Vec<usize>], dimension: usize) -> Result<()> {
    if components.iter().any(|component| {
        component.is_empty()
            || component.iter().any(|index| *index >= dimension)
            || component.iter().copied().collect::<BTreeSet<_>>().len() != component.len()
    }) {
        return Err(DesignOptError::InvalidInput(
            "component coordinates must be nonempty, unique, and in range".into(),
        ));
    }
    Ok(())
}

/// Project one box into a nonempty ordered list of coordinate indices.
fn project_box(bounds: &DesignBox, coordinates: &[usize]) -> Result<DesignBox> {
    DesignBox::new(
        Array1::from_iter(coordinates.iter().map(|&i| bounds.lower()[i])),
        Array1::from_iter(coordinates.iter().map(|&i| bounds.upper()[i])),
    )
}

/// A complete grouping and each group's exact intersection in canonical label order.
#[derive(Debug, Clone, Serialize)]
pub struct BoxGrouping {
    /// Group of each variant in original variant order.
    pub assignment: AssignmentScheme,
    /// Exact intersection of every group's projected boxes.
    pub shared_boxes: Vec<DesignBox>,
    /// True only for the one-dimensional greedy stabbing algorithm.
    pub minimum_group_count_certified: bool,
}

/// Group finite ordered intervals with the fewest shared designs.
/// Input holds one `[lower, upper]` pair per variant. Empty input returns an empty grouping.
/// Select the largest remaining lower endpoint and remove every interval that contains it.
/// Moving any required stabbing point to that endpoint preserves all intervals it previously hit.
/// Repeating this exchange argument proves the minimum group count in one dimension.
pub fn group_intervals(intervals: &[[f64; 2]]) -> Result<BoxGrouping> {
    if intervals
        .iter()
        .any(|[lower, upper]| !lower.is_finite() || !upper.is_finite() || lower > upper)
    {
        return Err(DesignOptError::InvalidInput(
            "interval endpoints must be finite and ordered".into(),
        ));
    }
    if intervals.is_empty() {
        return Ok(BoxGrouping {
            assignment: AssignmentScheme::canonicalize(&[]),
            shared_boxes: Vec::new(),
            minimum_group_count_certified: true,
        });
    }
    let boxes = intervals
        .iter()
        .map(|[a, b]| DesignBox::new(Array1::from_vec(vec![*a]), Array1::from_vec(vec![*b])))
        .collect::<Result<Vec<_>>>()?;
    Ok(group_boxes(&boxes, Some(&[vec![0]]))?.remove(0))
}

/// Greedily group product boxes independently for each requested component.
/// `None` or an empty coordinate list makes each coordinate a separate component.
/// Process coordinates in caller order. In each coordinate, retain boxes containing the largest selected lower endpoint.
/// Recompute exact intersections after selection because later coordinates can remove an earlier endpoint's owner.
/// The result minimizes group count for one-dimensional components only. Coordinate order can change multidimensional results.
pub fn group_boxes(
    boxes: &[DesignBox],
    component_indices: Option<&[Vec<usize>]>,
) -> Result<Vec<BoxGrouping>> {
    if boxes.is_empty() {
        return Ok(Vec::new());
    }
    let dimension = validate_boxes(boxes)?;
    let default_components: Vec<Vec<usize>> = (0..dimension).map(|i| vec![i]).collect();
    let components = component_indices
        .filter(|indices| !indices.is_empty())
        .unwrap_or(&default_components);
    validate_components(components, dimension)?;
    let mut output = Vec::new();
    for coordinates in components {
        let mut remaining: Vec<usize> = (0..boxes.len()).collect();
        let mut labels = vec![0; boxes.len()];
        let mut intersections = Vec::new();
        while !remaining.is_empty() {
            let mut selected = remaining.clone();
            for &coordinate in coordinates {
                let endpoint = selected
                    .iter()
                    .map(|&i| boxes[i].lower()[coordinate])
                    .fold(f64::NEG_INFINITY, f64::max);
                selected.retain(|&i| boxes[i].upper()[coordinate] >= endpoint);
            }
            let projected = selected
                .iter()
                .map(|&i| project_box(&boxes[i], coordinates))
                .collect::<Result<Vec<_>>>()?;
            let intersection = intersect_boxes(&projected)?.ok_or_else(|| {
                DesignOptError::Numerical(
                    "greedy box grouping lost its shared stabbing point".into(),
                )
            })?;
            for &variant in &selected {
                labels[variant] = intersections.len();
            }
            intersections.push(intersection);
            remaining.retain(|i| !selected.contains(i));
        }
        let assignment = AssignmentScheme::canonicalize(&labels);
        let mut order = Vec::new();
        for label in labels {
            if !order.contains(&label) {
                order.push(label);
            }
        }
        output.push(BoxGrouping {
            assignment,
            shared_boxes: order
                .into_iter()
                .map(|group| intersections[group].clone())
                .collect(),
            minimum_group_count_certified: coordinates.len() == 1,
        });
    }
    Ok(output)
}

/// A tested sharing pattern and its exact projected box intersection.
#[derive(Debug, Clone, Serialize)]
pub struct BoxCommonalityEntry {
    /// One selected-member flag per original variant.
    pub pattern: Vec<bool>,
    /// `None` certifies an empty intersection for this tested pattern.
    pub intersection: Option<DesignBox>,
}

/// Tested commonality entries. Untested patterns are absent, never marked infeasible.
#[derive(Debug, Clone, Serialize)]
pub struct BoxCommonalityResult {
    /// Coordinates in the component's local order.
    pub coordinates: Vec<usize>,
    /// All processed patterns, including proven empty intersections.
    pub entries: Vec<BoxCommonalityEntry>,
    /// Why traversal ended. Only Complete means every requested pattern was tested.
    pub termination: FamilyTermination,
    /// Actual pattern work and elapsed wall time.
    pub diagnostics: FamilyDiagnostics,
}

/// Test exact box commonality for each component with an optional operation-wide pattern budget.
/// `patterns=None` lazily enumerates all nonempty subsets. Explicit rows must match the variant count.
/// Count one processed pattern per component. A zero limit performs no intersection work.
/// A cancellation predicate runs before each pattern. The result retains tested entries and marks partial traversal.
pub fn box_commonality(
    boxes: &[DesignBox],
    component_indices: Option<&[Vec<usize>]>,
    patterns: Option<&[Vec<bool>]>,
    maximum_pattern_checks: Option<usize>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<Vec<BoxCommonalityResult>> {
    let dimension = validate_boxes(boxes)?;
    if let Some(rows) = patterns {
        validate_patterns(rows, boxes.len())?;
    }
    let default_components: Vec<Vec<usize>> = (0..dimension).map(|i| vec![i]).collect();
    let components = component_indices
        .filter(|indices| !indices.is_empty())
        .unwrap_or(&default_components);
    validate_components(components, dimension)?;
    let mut output = Vec::new();
    let mut processed = 0;
    let mut stopped = None;
    for coordinates in components {
        let started = Instant::now();
        let mut entries = Vec::new();
        let rows: Box<dyn Iterator<Item = Vec<bool>> + '_> = match patterns {
            Some(rows) => Box::new(rows.iter().cloned()),
            None => Box::new(CommonalityPatternIter::new(boxes.len(), false)),
        };
        let mut termination = stopped.unwrap_or(FamilyTermination::Complete);
        if stopped.is_none() {
            for pattern in rows {
                if cancellation.as_mut().is_some_and(|callback| callback()) {
                    termination = FamilyTermination::Cancelled;
                    break;
                }
                if maximum_pattern_checks.is_some_and(|limit| processed >= limit) {
                    termination = FamilyTermination::PatternLimit;
                    break;
                }
                let selected = boxes
                    .iter()
                    .zip(&pattern)
                    .filter(|(_, active)| **active)
                    .map(|(bounds, _)| project_box(bounds, coordinates))
                    .collect::<Result<Vec<_>>>()?;
                entries.push(BoxCommonalityEntry {
                    pattern,
                    intersection: intersect_boxes(&selected)?,
                });
                add_count(&mut processed, 1)?;
            }
        }
        if termination != FamilyTermination::Complete {
            stopped = Some(termination);
        }
        let diagnostics = FamilyDiagnostics {
            pattern_checks: entries.len(),
            elapsed_seconds: started.elapsed().as_secs_f64(),
            ..FamilyDiagnostics::default()
        };
        output.push(BoxCommonalityResult {
            coordinates: coordinates.clone(),
            entries,
            termination,
            diagnostics,
        });
    }
    Ok(output)
}

/// Return concatenated exact group intersections for one component assignment.
/// Blocks follow canonical group labels, then caller coordinate order. An empty group intersection returns `None`.
pub fn box_assignment_bounds(
    boxes: &[DesignBox],
    coordinates: &[usize],
    assignment: &AssignmentScheme,
) -> Result<Option<DesignBox>> {
    let dimension = validate_boxes(boxes)?;
    validate_components(&[coordinates.to_vec()], dimension)?;
    if assignment.groups.len() != boxes.len() {
        return Err(DesignOptError::InvalidInput(
            "assignment width must equal product box count".into(),
        ));
    }
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    for members in assignment.memberships() {
        for &coordinate in coordinates {
            let a = members
                .iter()
                .map(|&i| boxes[i].lower()[coordinate])
                .fold(f64::NEG_INFINITY, f64::max);
            let b = members
                .iter()
                .map(|&i| boxes[i].upper()[coordinate])
                .fold(f64::INFINITY, f64::min);
            if a > b {
                return Ok(None);
            }
            lower.push(a);
            upper.push(b);
        }
    }
    Ok(Some(DesignBox::new(
        Array1::from_vec(lower),
        Array1::from_vec(upper),
    )?))
}

/// Pack pattern-row values into canonical group blocks for one assignment.
/// `values` has one row per pattern. Each group must match one unique pattern exactly.
/// Return one row per assignment group with the same value columns.
pub fn vectors_for_assignment_scheme(
    assignment: &AssignmentScheme,
    patterns: &[Vec<bool>],
    values: ArrayView2<'_, f64>,
) -> Result<Array2<f64>> {
    validate_patterns(patterns, assignment.groups.len())?;
    if patterns.len() != values.nrows() {
        return Err(DesignOptError::InvalidInput(
            "values require one row per pattern".into(),
        ));
    }
    let mut output = Array2::zeros((assignment.number_of_groups(), values.ncols()));
    for group in 0..assignment.number_of_groups() {
        let matching: Vec<usize> = patterns
            .iter()
            .enumerate()
            .filter_map(|(index, pattern)| {
                pattern
                    .iter()
                    .enumerate()
                    .all(|(i, value)| *value == (assignment.groups[i] == group))
                    .then_some(index)
            })
            .collect();
        if matching.len() != 1 {
            return Err(DesignOptError::InvalidInput(
                "each assignment group requires exactly one matching pattern".into(),
            ));
        }
        output.row_mut(group).assign(&values.row(matching[0]));
    }
    Ok(output)
}

/// Evidence status of a common-design search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SearchOutcome {
    /// A finite design passed every membership and constraint check.
    Feasible,
    /// Certified outer membership boxes have an empty intersection.
    CertifiedInfeasible,
    /// Finite search found no verified design. Supersets remain eligible for search.
    SearchMiss,
}

/// Native continuous search strategy. Both methods are finite heuristics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContinuousSearchMethod {
    /// Differential evolution with random difference mutation and binomial crossover.
    DifferentialEvolution,
    /// Coordinate polling with shrinking domain-relative steps.
    CoordinatePoll,
}

/// Controls for finite native continuous search on a finite box.
/// The default differential-evolution schedule retains a thorough stochastic search choice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContinuousSearchOptions {
    /// Requested native method.
    pub method: ContinuousSearchMethod,
    /// Maximum complete mutation generations or coordinate-poll iterations.
    pub maximum_iterations: usize,
    /// Maximum candidate rows, including known candidates and the initial midpoint.
    pub maximum_evaluations: Option<usize>,
    /// Differential-evolution population multiplier per nonfixed coordinate; at least four members are used.
    pub population_per_dimension: usize,
    /// Differential-evolution difference scale in (0,2].
    pub mutation_factor: f64,
    /// Probability of accepting a mutant coordinate in `[0,1]`. One free coordinate always crosses over.
    pub crossover_probability: f64,
    /// Initial coordinate-poll step as a fraction of each box width.
    pub initial_step: f64,
    /// Coordinate-poll stopping threshold as a fraction of each box width.
    pub minimum_step: f64,
    /// Coordinate-poll step multiplier after an unsuccessful poll, in (0,1).
    pub step_contraction: f64,
    /// Stop at the first fully verified feasible row instead of optimizing its ranking score.
    pub stop_when_feasible: bool,
    /// Retain each actually evaluated trial, including infeasible proposals.
    pub retain_history: bool,
}

impl Default for ContinuousSearchOptions {
    /// Use differential evolution with 100 generations and 15 population members per free coordinate.
    fn default() -> Self {
        Self {
            method: ContinuousSearchMethod::DifferentialEvolution,
            maximum_iterations: 100,
            maximum_evaluations: None,
            population_per_dimension: 15,
            mutation_factor: 0.8,
            crossover_probability: 0.7,
            initial_step: 0.25,
            minimum_step: 1e-8,
            step_contraction: 0.5,
            stop_when_feasible: false,
            retain_history: false,
        }
    }
}

impl ContinuousSearchOptions {
    /// Validate finite step and mutation controls. Zero iterations or evaluations deliberately permit an unrun search.
    pub fn validate(&self) -> Result<()> {
        if self.population_per_dimension == 0
            || !self.mutation_factor.is_finite()
            || self.mutation_factor <= 0.0
            || self.mutation_factor > 2.0
            || !self.crossover_probability.is_finite()
            || !(0.0..=1.0).contains(&self.crossover_probability)
            || !self.initial_step.is_finite()
            || self.initial_step <= 0.0
            || self.initial_step > 1.0
            || !self.minimum_step.is_finite()
            || self.minimum_step <= 0.0
            || self.minimum_step > self.initial_step
            || !self.step_contraction.is_finite()
            || self.step_contraction <= 0.0
            || self.step_contraction >= 1.0
        {
            return Err(DesignOptError::InvalidInput(
                "invalid native continuous-search controls".into(),
            ));
        }
        Ok(())
    }
}

/// One actually evaluated continuous-search trial.
#[derive(Debug, Clone, Serialize)]
pub struct FamilyTrial {
    /// Finite candidate design in local coordinate order.
    pub design: Array1<f64>,
    /// Ranking objective. Positive infinity is an unavailable or rejected cost.
    pub objective: f64,
    /// True only after every authoritative membership and constraint check passed.
    pub feasible: bool,
    /// Nonnegative aggregate rejection measure. Zero alone does not establish membership.
    pub violation: f64,
}

/// Continuous-search output, retaining feasible incumbents independently from diagnostic proposals.
#[derive(Debug, Clone, Serialize)]
pub struct ContinuousSearchResult {
    /// Lowest-cost verified feasible trial, if any.
    pub best: Option<FamilyTrial>,
    /// Best ranking trial, useful when no feasible design was found.
    pub best_proposal: Option<FamilyTrial>,
    /// Actual evaluated candidate rows.
    pub evaluations: usize,
    /// Completed generations or polls. A stopped partial generation does not count as completed.
    pub iterations: usize,
    /// Logical stop reason. Complete does not certify a global optimum.
    pub termination: FamilyTermination,
    /// Optional chronological trial history, independent of work counts.
    pub history: Option<Vec<FamilyTrial>>,
}

/// Return whether one verified or diagnostic trial ranks before another.
/// Feasible rows always outrank infeasible rows. Among infeasible rows, violation precedes objective.
fn trial_better(candidate: &FamilyTrial, incumbent: &FamilyTrial) -> bool {
    match (candidate.feasible, incumbent.feasible) {
        (true, false) => true,
        (false, true) => false,
        (true, true) => candidate.objective < incumbent.objective,
        (false, false) => {
            candidate.violation < incumbent.violation
                || (candidate.violation == incumbent.violation
                    && candidate.objective < incumbent.objective)
        }
    }
}

/// Compute a finite midpoint without adding two potentially overflowing endpoints.
fn midpoint(bounds: &DesignBox) -> Array1<f64> {
    Array1::from_iter(
        bounds
            .lower()
            .iter()
            .zip(bounds.upper())
            .map(|(&a, &b)| a * 0.5 + b * 0.5),
    )
}

/// Draw one finite point from a finite box, including extreme endpoints and fixed coordinates.
/// Convex interpolation avoids computing a possibly overflowing interval width.
fn random_design<R: Rng>(bounds: &DesignBox, rng: &mut R) -> Array1<f64> {
    Array1::from_iter(bounds.lower().iter().zip(bounds.upper()).map(|(&a, &b)| {
        let fraction: f64 = rng.random();
        ((1.0 - fraction) * a + fraction * b).clamp(a, b)
    }))
}

/// Evaluate and retain one bounded trial after checking the row cap and cancellation predicate.
/// Callback output must be non-NaN and contain a finite unchanged design with a nonnegative violation.
fn evaluate_trial(
    design: Array1<f64>,
    options: &ContinuousSearchOptions,
    result: &mut ContinuousSearchResult,
    evaluator: &mut impl FnMut(&Array1<f64>) -> Result<(f64, bool, f64)>,
    cancellation: &mut Option<&mut dyn FnMut() -> bool>,
) -> Result<Option<FamilyTrial>> {
    if cancellation.as_mut().is_some_and(|callback| callback()) {
        result.termination = FamilyTermination::Cancelled;
        return Ok(None);
    }
    if options
        .maximum_evaluations
        .is_some_and(|limit| result.evaluations >= limit)
    {
        result.termination = FamilyTermination::EvaluationLimit;
        return Ok(None);
    }
    let (objective, feasible, violation) = evaluator(&design)?;
    if objective.is_nan()
        || violation.is_nan()
        || violation < 0.0
        || (feasible && (!objective.is_finite() || violation != 0.0))
    {
        return Err(DesignOptError::Evaluation(
            "trial scores must be non-NaN; feasible trials need finite cost and zero violation"
                .into(),
        ));
    }
    let trial = FamilyTrial {
        design,
        objective,
        feasible,
        violation,
    };
    add_count(&mut result.evaluations, 1)?;
    if result
        .best_proposal
        .as_ref()
        .is_none_or(|prior| trial_better(&trial, prior))
    {
        result.best_proposal = Some(trial.clone());
    }
    if trial.feasible
        && result
            .best
            .as_ref()
            .is_none_or(|prior| trial.objective < prior.objective)
    {
        result.best = Some(trial.clone());
    }
    if let Some(history) = result.history.as_mut() {
        history.push(trial.clone());
    }
    if trial.feasible && options.stop_when_feasible {
        result.termination = FamilyTermination::WitnessFound;
    }
    Ok(Some(trial))
}

/// Search a finite box using a native finite continuous heuristic and an explicit random generator.
/// `known_designs` contains finite in-box starts. Each callback returns `(objective, feasible, nonnegative_violation)`.
/// Known designs are evaluated first, then the midpoint, then the requested native search.
/// Feasibility ranks before cost. Search never replaces a verified incumbent with an unverified proposal.
/// Differential evolution uses DE/rand/1/bin. Coordinate polling can miss disconnected feasible sets and nonlocal improvements.
pub fn search_bounded<R: Rng>(
    bounds: &DesignBox,
    known_designs: &[Array1<f64>],
    options: &ContinuousSearchOptions,
    rng: &mut R,
    mut evaluator: impl FnMut(&Array1<f64>) -> Result<(f64, bool, f64)>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<ContinuousSearchResult> {
    options.validate()?;
    for design in known_designs {
        if design.len() != bounds.dimension()
            || design.iter().enumerate().any(|(i, value)| {
                !value.is_finite() || *value < bounds.lower()[i] || *value > bounds.upper()[i]
            })
        {
            return Err(DesignOptError::InvalidInput(
                "known designs must be finite in-box vectors of the search dimension".into(),
            ));
        }
    }
    let mut result = ContinuousSearchResult {
        best: None,
        best_proposal: None,
        evaluations: 0,
        iterations: 0,
        termination: FamilyTermination::Complete,
        history: options.retain_history.then(Vec::new),
    };
    let center = midpoint(bounds);
    let additional_center = (!known_designs.contains(&center)).then_some(center);
    for design in known_designs.iter().cloned().chain(additional_center) {
        let Some(_) = evaluate_trial(
            design,
            options,
            &mut result,
            &mut evaluator,
            &mut cancellation,
        )?
        else {
            return Ok(result);
        };
        if result.termination == FamilyTermination::WitnessFound {
            return Ok(result);
        }
    }
    let free: Vec<usize> = (0..bounds.dimension())
        .filter(|&i| bounds.lower()[i] < bounds.upper()[i])
        .collect();
    if free.is_empty() || options.maximum_iterations == 0 {
        return Ok(result);
    }
    match options.method {
        ContinuousSearchMethod::DifferentialEvolution => {
            let size = options
                .population_per_dimension
                .checked_mul(free.len())
                .ok_or_else(|| {
                    DesignOptError::InvalidInput(
                        "differential-evolution population size overflow".into(),
                    )
                })?
                .max(4);
            // Keep the best supplied start. Other population members explore the complete box.
            let mut population = vec![result.best_proposal.clone().expect("a start was evaluated")];
            while population.len() < size {
                let design = random_design(bounds, rng);
                let Some(trial) = evaluate_trial(
                    design,
                    options,
                    &mut result,
                    &mut evaluator,
                    &mut cancellation,
                )?
                else {
                    return Ok(result);
                };
                population.push(trial);
                if result.termination == FamilyTermination::WitnessFound {
                    return Ok(result);
                }
            }
            for _ in 0..options.maximum_iterations {
                // Deferred updates make a generation's donor population independent of target order.
                let mut next_population = population.clone();
                for target in 0..size {
                    let mut donors = Vec::with_capacity(3);
                    while donors.len() < 3 {
                        let index = rng.random_range(0..size);
                        if index != target && !donors.contains(&index) {
                            donors.push(index);
                        }
                    }
                    let forced = free[rng.random_range(0..free.len())];
                    let mut candidate = population[target].design.clone();
                    for &coordinate in &free {
                        if coordinate == forced
                            || rng.random::<f64>() < options.crossover_probability
                        {
                            // Mutate normalized coordinates to avoid subtracting extreme finite endpoints.
                            let a = bounds.lower()[coordinate];
                            let b = bounds.upper()[coordinate];
                            let scale = a.abs().max(b.abs()).max(f64::MIN_POSITIVE);
                            let low = a / scale;
                            let span = b / scale - low;
                            let value = |index: usize| {
                                (population[index].design[coordinate] / scale - low) / span
                            };
                            let fraction = value(donors[0])
                                + options.mutation_factor * (value(donors[1]) - value(donors[2]));
                            let fraction = if (0.0..=1.0).contains(&fraction) {
                                fraction
                            } else {
                                rng.random()
                            };
                            candidate[coordinate] = (1.0 - fraction) * a + fraction * b;
                        }
                    }
                    let Some(trial) = evaluate_trial(
                        candidate,
                        options,
                        &mut result,
                        &mut evaluator,
                        &mut cancellation,
                    )?
                    else {
                        return Ok(result);
                    };
                    if trial_better(&trial, &population[target]) {
                        next_population[target] = trial;
                    }
                    if result.termination == FamilyTermination::WitnessFound {
                        return Ok(result);
                    }
                }
                population = next_population;
                add_count(&mut result.iterations, 1)?;
            }
        }
        ContinuousSearchMethod::CoordinatePoll => {
            let mut current = result.best_proposal.clone().expect("a start was evaluated");
            let mut step = options.initial_step;
            for _ in 0..options.maximum_iterations {
                let mut improved = false;
                for &coordinate in &free {
                    for direction in [-1.0, 1.0] {
                        let mut candidate = current.design.clone();
                        let a = bounds.lower()[coordinate];
                        let b = bounds.upper()[coordinate];
                        let change = step * b - step * a;
                        candidate[coordinate] =
                            (candidate[coordinate] + direction * change).clamp(a, b);
                        if candidate[coordinate] == current.design[coordinate] {
                            continue;
                        }
                        let Some(trial) = evaluate_trial(
                            candidate,
                            options,
                            &mut result,
                            &mut evaluator,
                            &mut cancellation,
                        )?
                        else {
                            return Ok(result);
                        };
                        if trial_better(&trial, &current) {
                            current = trial;
                            improved = true;
                        }
                        if result.termination == FamilyTermination::WitnessFound {
                            return Ok(result);
                        }
                    }
                }
                add_count(&mut result.iterations, 1)?;
                if !improved {
                    step *= options.step_contraction;
                    if step < options.minimum_step {
                        break;
                    }
                }
            }
        }
    }
    Ok(result)
}

/// Constraint residuals for one design. Nonpositive inequalities satisfy their requirement.
/// Equality residuals satisfy their requirement within the selected absolute tolerance.
#[derive(Debug, Clone, Default)]
pub struct FamilyConstraints {
    /// Inequality residuals, including signed infinity but excluding NaN.
    pub inequalities: Vec<f64>,
    /// Equality residuals, including infinity but excluding NaN.
    pub equalities: Vec<f64>,
}

/// Mutable user constraint callback. Inputs are finite designs in the documented local block order.
pub type FamilyConstraint<'a> = dyn FnMut(ArrayView1<'_, f64>) -> Result<FamilyConstraints> + 'a;

/// Return stable Euclidean residual violation with explicit inequality and equality tolerances.
/// Negative infinity deactivates an inequality. Any infinite equality rejects the design.
fn constraint_violation(
    values: &FamilyConstraints,
    inequality_tolerance: f64,
    equality_tolerance: f64,
) -> Result<f64> {
    if values
        .inequalities
        .iter()
        .chain(&values.equalities)
        .any(|value| value.is_nan())
    {
        return Err(DesignOptError::Evaluation(
            "family constraint residuals cannot contain NaN".into(),
        ));
    }
    let mut violation = 0.0_f64;
    for value in &values.inequalities {
        violation = violation.hypot((value - inequality_tolerance).max(0.0));
    }
    for value in &values.equalities {
        violation = violation.hypot((value.abs() - equality_tolerance).max(0.0));
    }
    Ok(violation)
}

/// Check region dimensions and return their common positive width.
fn validate_regions(regions: &[&dyn CandidateRegion]) -> Result<usize> {
    let Some(first) = regions.first() else {
        return Err(DesignOptError::InvalidInput(
            "at least one component region is required".into(),
        ));
    };
    let dimension = first.bounds().dimension();
    if regions.iter().any(|region| {
        region.bounds().dimension() != dimension
            || region.sampling_box().dimension() != dimension
            || region
                .membership_box()
                .is_some_and(|bounds| bounds.dimension() != dimension)
    }) {
        return Err(DesignOptError::InvalidInput(
            "component regions must have one common dimension".into(),
        ));
    }
    Ok(dimension)
}

/// Certified outer intersection of available membership boxes. Absence of a certificate is not emptiness.
#[derive(Debug, Clone, Serialize)]
pub enum CertifiedCommonBounds {
    /// Available certificates have an empty intersection, proving no common design exists.
    Empty,
    /// Finite outer search bounds. A nonempty box does not prove actual shared membership.
    Bounded(DesignBox),
    /// No region supplies a finite containing certificate. Proposal boxes do not establish one.
    Unbounded,
}

/// Intersect only available certified containing boxes. One certificate can bound the entire common intersection.
/// Return Unbounded when all certificates are absent. Never substitute a declared domain or proposal box.
pub fn certified_common_bounds(regions: &[&dyn CandidateRegion]) -> Result<CertifiedCommonBounds> {
    validate_regions(regions)?;
    let certificates = regions
        .iter()
        .filter_map(|region| region.membership_box().cloned())
        .collect::<Vec<_>>();
    if certificates.is_empty() {
        return Ok(CertifiedCommonBounds::Unbounded);
    }
    Ok(match intersect_boxes(&certificates)? {
        Some(bounds) => CertifiedCommonBounds::Bounded(bounds),
        None => CertifiedCommonBounds::Empty,
    })
}

/// Return finite certified outer common bounds, or None only for a certified empty intersection.
/// All-absent certificates return an explicit unbounded-search input error. Nonempty bounds do not prove membership.
pub fn common_bounds(regions: &[&dyn CandidateRegion]) -> Result<Option<DesignBox>> {
    match certified_common_bounds(regions)? {
        CertifiedCommonBounds::Bounded(bounds) => Ok(Some(bounds)),
        CertifiedCommonBounds::Empty => Ok(None),
        CertifiedCommonBounds::Unbounded => Err(DesignOptError::InvalidInput(
            "unbounded common-design search: no region supplies a finite certified membership box"
                .into(),
        )),
    }
}

/// Snapshot complete declared callback dependencies for safe answer reuse.
/// Unknown custom queries are dynamic by default. Display descriptors, addresses, and bounds never replace a complete key.
fn region_cache_dependencies(regions: &[&dyn CandidateRegion]) -> Option<String> {
    let mut dependencies = String::new();
    for region in regions {
        if region.is_dynamic() {
            let key = region
                .cache_dependency_key()
                .filter(|key| !key.trim().is_empty())?;
            dependencies.push_str(&format!("dynamic={key:?};"));
        } else {
            dependencies.push_str("native;");
        }
    }
    Some(dependencies)
}

/// Classify finite design rows in every supplied region and combine authoritative membership with ranking scores.
/// False membership with a nonpositive score is changed to positive infinity before score aggregation.
/// `use_variant_score=true` uses core deficit scoring. False uses the maximum region score.
fn classify_common_rows(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    use_variant_score: bool,
) -> Result<(Array1<bool>, Array1<f64>)> {
    let dimension = validate_regions(regions)?;
    if designs.ncols() != dimension || designs.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "common designs require finite sample rows of the region dimension".into(),
        ));
    }
    let mut membership = Array1::from_elem(designs.nrows(), true);
    let mut deficits = Array2::zeros((designs.nrows(), regions.len()));
    for (column, region) in regions.iter().enumerate() {
        let classification = region
            .classify(designs)
            .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
        if classification.is_inside.len() != designs.nrows()
            || classification.score.len() != designs.nrows()
            || classification.score.iter().any(|score| score.is_nan())
        {
            return Err(DesignOptError::Evaluation(
                "region classification must return one non-NaN score and membership per row".into(),
            ));
        }
        for row in 0..designs.nrows() {
            membership[row] &= classification.is_inside[row];
            deficits[[row, column]] =
                if !classification.is_inside[row] && classification.score[row] <= 0.0 {
                    f64::INFINITY
                } else {
                    classification.score[row]
                };
        }
    }
    let score = if use_variant_score {
        score_deficits(deficits.view(), None)?.1
    } else {
        Array1::from_iter(
            deficits
                .rows()
                .into_iter()
                .map(|row| row.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        )
    };
    Ok((membership, score))
}

/// Return one aggregate signed region score per finite design row.
/// Positive scores reject rows. Authoritative membership rejection always remains positive, even with inconsistent custom scores.
/// Variant scoring uses positive-deficit Euclidean norm and satisfied-margin negative geometric mean.
pub fn component_cumulative_score(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    use_variant_score: bool,
) -> Result<Array1<f64>> {
    Ok(classify_common_rows(designs, regions, use_variant_score)?.1)
}

/// Return region-score and optional user-constraint residuals for component-family design rows.
/// Each design has one local-coordinate block per canonical assignment group.
/// Output starts with one aggregate region score per group, followed by each group's user residuals.
/// Inequalities stay strict. Equality residuals become `abs(value)-equality_tolerance`.
/// Membership rejection remains positive even when a custom region reports a nonpositive ranking score.
/// Every callback call must return the same residual width. Nonpositive output entries satisfy their requirement.
pub fn component_product_family_constraints(
    designs: ArrayView2<'_, f64>,
    regions: &[&dyn CandidateRegion],
    assignment: &AssignmentScheme,
    use_variant_score: bool,
    equality_tolerance: f64,
    mut constraint: Option<&mut FamilyConstraint<'_>>,
) -> Result<Array2<f64>> {
    let width = validate_regions(regions)?;
    let groups = assignment.number_of_groups();
    let expected = groups
        .checked_mul(width)
        .ok_or_else(|| DesignOptError::InvalidInput("family design width overflow".into()))?;
    if assignment.groups.len() != regions.len()
        || designs.ncols() != expected
        || designs.iter().any(|value| !value.is_finite())
        || !equality_tolerance.is_finite()
        || equality_tolerance < 0.0
    {
        return Err(DesignOptError::InvalidInput("component family constraints require finite aligned group blocks and a nonnegative equality tolerance".into()));
    }
    if designs.nrows() == 0 {
        if constraint.is_some() {
            return Err(DesignOptError::InvalidInput(
                "at least one design row is needed to determine user-constraint columns".into(),
            ));
        }
        return Ok(Array2::zeros((0, groups)));
    }
    let memberships = assignment.memberships();
    let mut rows = Vec::new();
    let mut constraint_width = None;
    for point in designs.rows() {
        let mut scores = Vec::new();
        let mut residuals = Vec::new();
        for (group, members) in memberships.iter().enumerate() {
            let block = point.slice_axis(
                ndarray::Axis(0),
                ndarray::Slice::from(group * width..(group + 1) * width),
            );
            let selected: Vec<&dyn CandidateRegion> =
                members.iter().map(|&index| regions[index]).collect();
            scores.push(
                classify_common_rows(
                    block.insert_axis(ndarray::Axis(0)),
                    &selected,
                    use_variant_score,
                )?
                .1[0],
            );
            if let Some(callback) = constraint.as_mut() {
                let values = callback(block)?;
                if values
                    .inequalities
                    .iter()
                    .chain(&values.equalities)
                    .any(|value| value.is_nan())
                {
                    return Err(DesignOptError::Evaluation(
                        "family constraint residuals cannot contain NaN".into(),
                    ));
                }
                let size = values
                    .inequalities
                    .len()
                    .checked_add(values.equalities.len())
                    .ok_or_else(|| {
                        DesignOptError::Evaluation("family constraint width overflow".into())
                    })?;
                if constraint_width.is_some_and(|prior| size != prior) {
                    return Err(DesignOptError::Evaluation(
                        "family constraint callback must return one consistent residual width"
                            .into(),
                    ));
                }
                constraint_width = Some(size);
                residuals.extend(values.inequalities);
                residuals.extend(
                    values
                        .equalities
                        .iter()
                        .map(|value| value.abs() - equality_tolerance),
                );
            }
        }
        scores.extend(residuals);
        rows.push(scores);
    }
    let columns = rows[0].len();
    Array2::from_shape_vec((rows.len(), columns), rows.into_iter().flatten().collect())
        .map_err(|error| DesignOptError::Numerical(error.to_string()))
}

/// Controls for a shared-design witness search across component regions.
#[derive(Debug, Clone)]
pub struct CommonDesignOptions {
    /// Finite known designs, checked before the midpoint and continuous search.
    pub known_designs: Vec<Array1<f64>>,
    /// Include retained inside evidence from each region as possible starts.
    pub check_existing_samples: bool,
    /// Aggregate signed region scores using the core variant score transform.
    pub use_variant_score: bool,
    /// Absolute equality-residual tolerance. Inequalities remain at most zero.
    pub equality_tolerance: f64,
    /// Real row-region classification cap, checked before every candidate row.
    pub maximum_classification_cells: Option<usize>,
    /// Native search schedule, candidate-row cap, and optional trial retention.
    pub search: ContinuousSearchOptions,
}

impl Default for CommonDesignOptions {
    /// Use retained evidence and the default native differential-evolution search with strict membership checks.
    fn default() -> Self {
        Self {
            known_designs: Vec::new(),
            check_existing_samples: true,
            use_variant_score: true,
            equality_tolerance: 1e-8,
            maximum_classification_cells: None,
            search: ContinuousSearchOptions::default(),
        }
    }
}

impl CommonDesignOptions {
    /// Validate equality tolerance and the complete continuous-search configuration before model work.
    pub fn validate(&self) -> Result<()> {
        if !self.equality_tolerance.is_finite() || self.equality_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "common-design equality tolerance must be finite and nonnegative".into(),
            ));
        }
        self.search.validate()
    }
}

/// A shared-design witness or an explicitly unresolved finite search result.
#[derive(Debug, Clone, Serialize)]
pub struct CommonDesignResult {
    /// Verified feasibility, certified box-intersection infeasibility, or an unresolved search miss.
    pub outcome: SearchOutcome,
    /// Verified witness only. A search miss never stores its proposal as a witness.
    pub design: Option<Array1<f64>>,
    /// Aggregate score at the verified witness, when available.
    pub score: Option<f64>,
    /// Certified outer membership intersection; this is not proof that every point is inside.
    pub bounds: Option<DesignBox>,
    /// Search stop reason. Feasible results can retain a work-limit reason when an incumbent survives.
    pub termination: FamilyTermination,
    /// Actual scored rows, region classifications, user-constraint calls, and elapsed time.
    pub diagnostics: FamilyDiagnostics,
    /// Optional continuous-search proposals and history.
    pub search: Option<ContinuousSearchResult>,
    /// Optional caller algorithm evidence, separate from authoritative qualification and work counts.
    pub adapter_output: Option<ContinuousOptimizerOutput>,
}

/// Seek one finite design inside all component regions and satisfying optional user constraints.
/// Use certified outer-box intersection first. Only disjoint outer boxes produce CertifiedInfeasible.
/// Check known and retained inside samples, the midpoint, and a native continuous search using caller-owned randomness.
/// Every retained witness passes membership, nonpositive region score, and constraint checks at its actual evaluated row.
/// Work caps count real candidate rows and row-region classifications. A miss never justifies infeasible-superset pruning.
pub fn find_common_design<R: Rng>(
    regions: &[&dyn CandidateRegion],
    options: &CommonDesignOptions,
    rng: &mut R,
    constraint: Option<&mut FamilyConstraint<'_>>,
    cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<CommonDesignResult> {
    find_common_design_with_optimizer(regions, options, rng, constraint, cancellation, None)
}

/// Seek a common design using an optional caller-owned bounded algorithm.
/// Inputs and strict membership/constraint rules match `find_common_design`. `None` selects its native search.
/// Adapter evaluations and returned proposals consume the same real score/classification budgets as native search.
/// Retain caller evidence separately from authoritative scored rows. Search misses never certify infeasibility.
pub fn find_common_design_with_optimizer<R: Rng>(
    regions: &[&dyn CandidateRegion],
    options: &CommonDesignOptions,
    rng: &mut R,
    mut constraint: Option<&mut FamilyConstraint<'_>>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
    optimizer: Option<&mut dyn FamilyContinuousOptimizer>,
) -> Result<CommonDesignResult> {
    options.validate()?;
    let dimension = validate_regions(regions)?;
    let started = Instant::now();
    let mut diagnostics = FamilyDiagnostics {
        common_design_searches: 1,
        ..FamilyDiagnostics::default()
    };
    let Some(bounds) = common_bounds(regions)? else {
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(CommonDesignResult {
            outcome: SearchOutcome::CertifiedInfeasible,
            design: None,
            score: None,
            bounds: None,
            termination: FamilyTermination::Complete,
            diagnostics,
            search: None,
            adapter_output: None,
        });
    };
    if options
        .known_designs
        .iter()
        .any(|point| point.len() != dimension || point.iter().any(|v| !v.is_finite()))
    {
        return Err(DesignOptError::InvalidInput(
            "known common designs must be finite vectors of the region dimension".into(),
        ));
    }
    let in_bounds = |point: &Array1<f64>| {
        point
            .iter()
            .enumerate()
            .all(|(i, value)| *value >= bounds.lower()[i] && *value <= bounds.upper()[i])
    };
    let mut known: Vec<Array1<f64>> = options
        .known_designs
        .iter()
        .filter(|point| in_bounds(point))
        .cloned()
        .collect();
    if options.check_existing_samples {
        for region in regions {
            if let Some(definition) = region.definition() {
                if definition.samples().ncols() != dimension
                    || definition.samples().nrows() != definition.is_inside().len()
                {
                    return Err(DesignOptError::Evaluation(
                        "region evidence dimensions do not match its membership box".into(),
                    ));
                }
                for (row, inside) in definition
                    .samples()
                    .rows()
                    .into_iter()
                    .zip(definition.is_inside())
                {
                    if *inside {
                        let point = row.to_owned();
                        if in_bounds(&point) && !known.contains(&point) {
                            known.push(point);
                        }
                    }
                }
            }
        }
    }
    let mut search_options = options.search.clone();
    let classification_rows = options
        .maximum_classification_cells
        .map(|cells| cells / regions.len());
    if let Some(rows) = classification_rows {
        search_options.maximum_evaluations = Some(
            search_options
                .maximum_evaluations
                .map_or(rows, |limit| limit.min(rows)),
        );
    }
    let evaluate = |point: &Array1<f64>| {
        let matrix = point.view().insert_axis(ndarray::Axis(0));
        let (inside, scores) = classify_common_rows(matrix, regions, options.use_variant_score)?;
        add_count(&mut diagnostics.classification_cells, regions.len())?;
        add_count(&mut diagnostics.scored_rows, 1)?;
        let mut violation = scores[0].max(0.0);
        if !inside[0] && violation == 0.0 {
            violation = f64::INFINITY;
        }
        if let Some(callback) = constraint.as_mut() {
            let residuals = callback(point.view())?;
            add_count(&mut diagnostics.constraint_evaluations, 1)?;
            violation = violation.hypot(constraint_violation(
                &residuals,
                0.0,
                options.equality_tolerance,
            )?);
        }
        let score = if scores[0] == f64::NEG_INFINITY {
            -1.0
        } else {
            scores[0]
        };
        Ok((
            score,
            inside[0] && scores[0] <= 0.0 && violation == 0.0,
            violation,
        ))
    };
    let (search, adapter_output) = match optimizer {
        Some(optimizer) => search_bounded_with_adapter(
            &bounds,
            &known,
            &search_options,
            rng,
            evaluate,
            cancellation.take(),
            optimizer,
        )?,
        None => (
            search_bounded(
                &bounds,
                &known,
                &search_options,
                rng,
                evaluate,
                cancellation.take(),
            )?,
            None,
        ),
    };
    let termination = if search.termination == FamilyTermination::EvaluationLimit
        && classification_rows.is_some_and(|limit| search.evaluations >= limit)
        && options
            .search
            .maximum_evaluations
            .is_none_or(|limit| classification_rows.unwrap_or(0) < limit)
    {
        FamilyTermination::ClassificationLimit
    } else {
        search.termination
    };
    let design = search.best.as_ref().map(|trial| trial.design.clone());
    let score = search.best.as_ref().map(|trial| trial.objective);
    diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(CommonDesignResult {
        outcome: if design.is_some() {
            SearchOutcome::Feasible
        } else {
            SearchOutcome::SearchMiss
        },
        design,
        score,
        bounds: Some(bounds),
        termination,
        diagnostics,
        search: Some(search),
        adapter_output,
    })
}

/// Score-guided group selection. Exhaustive subsets remain the default thorough choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ScoreGroupingMethod {
    /// Test all remaining subsets from largest to smallest until a verified group is found.
    #[default]
    Exhaustive,
    /// Retry after removing the region with the worst score at the latest proposal.
    /// This cheaper policy can produce more groups than exhaustive selection.
    WorstIncompatibleRemoval,
}

/// Selection methods for groups inside the pairwise compatibility graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CliqueSelectionMethod {
    /// Explicitly choose repeat search through eight variants, depth level through thirty, then backtracking.
    Auto,
    /// Try every pairwise-eligible remaining subset, largest first.
    RepeatSearch,
    /// Try largest-first subsets of one greedy clique while retaining its first member.
    DepthLevel,
    /// Try one greedy clique, then repeatedly remove its last-added member.
    PureBacktracking,
}

/// Operation-wide grouping work limits and optional accepted-group history.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GroupingOptions {
    /// Cap subset queries, or sampled pattern-selection batches in random grouping. Include cache hits.
    pub maximum_pattern_checks: Option<usize>,
    /// Cap actual common-design searches, excluding cache hits and certified-superset pruning.
    pub maximum_common_design_searches: Option<usize>,
    /// Cap actual design-region classification cells across the whole grouping operation.
    pub maximum_classification_cells: Option<usize>,
    /// Retain common-design evidence for each accepted group.
    pub retain_history: bool,
}

/// A verified group cover, which can be partial when work stops or a witness is unavailable.
#[derive(Debug, Clone, Serialize)]
pub struct GroupingResult {
    /// Canonical group labels for `variant_indices`, in that index order.
    pub assignment: AssignmentScheme,
    /// Original indices represented by the compact assignment.
    pub variant_indices: Vec<usize>,
    /// Original indices for which no group witness was established.
    pub unresolved_variants: Vec<usize>,
    /// One verified finite shared design per canonical group.
    pub designs: Vec<Array1<f64>>,
    /// Optional certified outer membership intersection per group. None means no finite certificate, never an empty group.
    pub bounds: Vec<Option<DesignBox>>,
    /// For random grouping, whether proposal envelopes cover all membership by certificate. None for other grouping methods.
    pub proposal_support_complete: Option<bool>,
    /// Stop reason. Complete means a full verified cover, without a minimum-group-count claim.
    pub termination: FamilyTermination,
    /// Actual operation-wide counts and elapsed wall time.
    pub diagnostics: FamilyDiagnostics,
    /// Optional witness-search evidence for each group in canonical group order.
    pub history: Option<Vec<CommonDesignResult>>,
}

impl GroupingResult {
    /// Return true when every original variant has a verified group witness.
    pub fn complete(&self) -> bool {
        self.unresolved_variants.is_empty()
    }
}

/// Reusable state for conclusive subset evidence within a single grouping operation.
/// Search misses are not cached or used to remove supersets.
struct SubsetSearch<'a, 'b, 'c, R> {
    regions: &'a [&'a dyn CandidateRegion],
    common_options: &'a CommonDesignOptions,
    options: &'a GroupingOptions,
    rng: &'b mut R,
    constraint: Option<&'c mut FamilyConstraint<'c>>,
    cache: BTreeMap<Vec<usize>, CommonDesignResult>,
    cache_dependencies: Option<String>,
    diagnostics: FamilyDiagnostics,
    termination: FamilyTermination,
}

impl<R: Rng> SubsetSearch<'_, '_, '_, R> {
    /// Query a subset after operation-wide admission checks, preserving only conclusive cached evidence.
    /// Return `None` when a work limit prevents the query. A search miss remains an ordinary typed result.
    fn evaluate(
        &mut self,
        members: &[usize],
        cancellation: &mut Option<&mut dyn FnMut() -> bool>,
    ) -> Result<Option<CommonDesignResult>> {
        if self.termination != FamilyTermination::Complete {
            return Ok(None);
        }
        if cancellation.as_mut().is_some_and(|callback| callback()) {
            self.termination = FamilyTermination::Cancelled;
            return Ok(None);
        }
        if self
            .options
            .maximum_pattern_checks
            .is_some_and(|limit| self.diagnostics.pattern_checks >= limit)
        {
            self.termination = FamilyTermination::PatternLimit;
            return Ok(None);
        }
        add_count(&mut self.diagnostics.pattern_checks, 1)?;
        let dependencies = region_cache_dependencies(self.regions);
        if self.cache_dependencies != dependencies {
            self.cache.clear();
            self.cache_dependencies = dependencies;
        }
        let reusable = self.cache_dependencies.is_some();
        if let Some(result) = self.cache.get(members) {
            add_count(&mut self.diagnostics.cache_hits, 1)?;
            return Ok(Some(result.clone()));
        }
        if self.cache.iter().any(|(prior, result)| {
            result.outcome == SearchOutcome::CertifiedInfeasible
                && prior.iter().all(|index| members.contains(index))
        }) {
            add_count(&mut self.diagnostics.cache_hits, 1)?;
            return Ok(Some(CommonDesignResult {
                outcome: SearchOutcome::CertifiedInfeasible,
                design: None,
                score: None,
                bounds: None,
                termination: FamilyTermination::Complete,
                diagnostics: FamilyDiagnostics::default(),
                search: None,
                adapter_output: None,
            }));
        }
        if self
            .options
            .maximum_common_design_searches
            .is_some_and(|limit| self.diagnostics.common_design_searches >= limit)
        {
            self.termination = FamilyTermination::CommonDesignLimit;
            return Ok(None);
        }
        let mut common_options = self.common_options.clone();
        if let Some(limit) = self.options.maximum_classification_cells {
            let remaining = limit.saturating_sub(self.diagnostics.classification_cells);
            if remaining < members.len() {
                self.termination = FamilyTermination::ClassificationLimit;
                return Ok(None);
            }
            common_options.maximum_classification_cells = Some(
                common_options
                    .maximum_classification_cells
                    .map_or(remaining, |cap| cap.min(remaining)),
            );
        }
        let selected: Vec<&dyn CandidateRegion> =
            members.iter().map(|&i| self.regions[i]).collect();
        let constraint = self
            .constraint
            .as_mut()
            .map(|callback| &mut **callback as &mut FamilyConstraint<'_>);
        let result = find_common_design(
            &selected,
            &common_options,
            self.rng,
            constraint,
            cancellation
                .as_mut()
                .map(|callback| &mut **callback as &mut dyn FnMut() -> bool),
        )?;
        add_count(
            &mut self.diagnostics.common_design_searches,
            result.diagnostics.common_design_searches,
        )?;
        add_count(
            &mut self.diagnostics.scored_rows,
            result.diagnostics.scored_rows,
        )?;
        add_count(
            &mut self.diagnostics.classification_cells,
            result.diagnostics.classification_cells,
        )?;
        add_count(
            &mut self.diagnostics.constraint_evaluations,
            result.diagnostics.constraint_evaluations,
        )?;
        if reusable
            && result.outcome != SearchOutcome::SearchMiss
            && result.termination != FamilyTermination::Cancelled
        {
            self.cache.insert(members.to_vec(), result.clone());
        }
        if result.termination == FamilyTermination::Cancelled {
            self.termination = FamilyTermination::Cancelled;
        }
        Ok(Some(result))
    }
}

/// Assemble compact canonical labels and reorder all group evidence consistently.
/// Only covered variants enter the assignment. Unresolved original indices remain explicit.
fn assemble_grouping(
    labels: &[Option<usize>],
    accepted: Vec<CommonDesignResult>,
    termination: FamilyTermination,
    diagnostics: FamilyDiagnostics,
    retain_history: bool,
) -> Result<GroupingResult> {
    let variant_indices: Vec<usize> = labels
        .iter()
        .enumerate()
        .filter_map(|(i, label)| label.map(|_| i))
        .collect();
    let unresolved_variants = labels
        .iter()
        .enumerate()
        .filter_map(|(i, label)| label.is_none().then_some(i))
        .collect();
    let raw: Vec<usize> = variant_indices
        .iter()
        .map(|&i| labels[i].expect("covered labels exist"))
        .collect();
    let assignment = AssignmentScheme::canonicalize(&raw);
    let mut order = Vec::new();
    for label in raw {
        if !order.contains(&label) {
            order.push(label);
        }
    }
    let mut designs = Vec::new();
    let mut bounds = Vec::new();
    let mut history = retain_history.then(Vec::new);
    for group in order {
        let evidence = &accepted[group];
        designs.push(evidence.design.clone().ok_or_else(|| {
            DesignOptError::Numerical("accepted group lacks a verified witness".into())
        })?);
        bounds.push(evidence.bounds.clone());
        if let Some(records) = history.as_mut() {
            records.push(evidence.clone());
        }
    }
    Ok(GroupingResult {
        assignment,
        variant_indices,
        unresolved_variants,
        designs,
        bounds,
        proposal_support_complete: None,
        termination,
        diagnostics,
        history,
    })
}

/// Choose verified shared groups by exhaustive subset search or explicit worst-score removal.
/// The exhaustive method tries largest remaining subsets first. It does not solve a global minimum-cover problem.
/// Worst-score removal retries fewer subsets and can return more groups or an unresolved singleton.
/// If exact disjoint bounds leave no diagnostic proposal, removal drops the last remaining member first.
/// Work limits count actual searches and classifications. Only certified empty intersections prune supersets.
pub fn score_compatible_groups<'a, R: Rng>(
    regions: &[&dyn CandidateRegion],
    method: ScoreGroupingMethod,
    common_options: &CommonDesignOptions,
    options: &GroupingOptions,
    rng: &mut R,
    constraint: Option<&'a mut FamilyConstraint<'a>>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<GroupingResult> {
    common_options.validate()?;
    if !regions.is_empty() {
        validate_regions(regions)?;
    }
    let started = Instant::now();
    let mut search = SubsetSearch {
        regions,
        common_options,
        options,
        rng,
        constraint,
        cache: BTreeMap::new(),
        cache_dependencies: None,
        diagnostics: FamilyDiagnostics::default(),
        termination: FamilyTermination::Complete,
    };
    let mut remaining: Vec<usize> = (0..regions.len()).collect();
    let mut labels = vec![None; regions.len()];
    let mut accepted = Vec::new();
    'cover: while !remaining.is_empty() {
        let mut found = None;
        match method {
            ScoreGroupingMethod::Exhaustive => {
                'sizes: for size in (1..=remaining.len()).rev() {
                    for local in Combinations::new(remaining.len(), size) {
                        let members: Vec<usize> = local.iter().map(|&i| remaining[i]).collect();
                        let Some(result) = search.evaluate(&members, &mut cancellation)? else {
                            break 'cover;
                        };
                        if result.outcome == SearchOutcome::Feasible {
                            found = Some((members, result));
                            break 'sizes;
                        }
                        if search.termination != FamilyTermination::Complete {
                            break 'cover;
                        }
                    }
                }
            }
            ScoreGroupingMethod::WorstIncompatibleRemoval => {
                let mut members = remaining.clone();
                while !members.is_empty() {
                    let Some(result) = search.evaluate(&members, &mut cancellation)? else {
                        break 'cover;
                    };
                    if result.outcome == SearchOutcome::Feasible {
                        found = Some((members, result));
                        break;
                    }
                    if search.termination != FamilyTermination::Complete {
                        break 'cover;
                    }
                    // Rank each member at the best evaluated proposal. Exact empty boxes have no proposal.
                    let point = result
                        .search
                        .as_ref()
                        .and_then(|run| run.best_proposal.as_ref())
                        .map(|trial| &trial.design);
                    let mut worst = members.len() - 1;
                    if let Some(point) = point {
                        if options.maximum_classification_cells.is_some_and(|limit| {
                            members.len()
                                > limit.saturating_sub(search.diagnostics.classification_cells)
                        }) {
                            search.termination = FamilyTermination::ClassificationLimit;
                            break 'cover;
                        }
                        let mut worst_score = f64::NEG_INFINITY;
                        for (position, &member) in members.iter().enumerate() {
                            let classification = regions[member]
                                .classify(point.view().insert_axis(ndarray::Axis(0)))
                                .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
                            if classification.score.len() != 1
                                || classification.is_inside.len() != 1
                                || classification.score[0].is_nan()
                            {
                                return Err(DesignOptError::Evaluation("worst-score removal requires one valid classification per member".into()));
                            }
                            add_count(&mut search.diagnostics.classification_cells, 1)?;
                            let score =
                                if !classification.is_inside[0] && classification.score[0] <= 0.0 {
                                    f64::INFINITY
                                } else {
                                    classification.score[0]
                                };
                            if score >= worst_score {
                                worst_score = score;
                                worst = position;
                            }
                        }
                    }
                    members.remove(worst);
                }
            }
        }
        let Some((members, result)) = found else {
            search.termination = FamilyTermination::SearchMiss;
            break;
        };
        for &member in &members {
            labels[member] = Some(accepted.len());
        }
        accepted.push(result);
        remaining.retain(|member| !members.contains(member));
        if search.termination != FamilyTermination::Complete {
            break;
        }
    }
    search.diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    assemble_grouping(
        &labels,
        accepted,
        search.termination,
        search.diagnostics,
        options.retain_history,
    )
}

/// Form a greedy pairwise-eligible clique, preferring verified edges over unresolved search misses.
/// A missing edge means certified pair infeasibility, so its endpoints cannot share a verified group.
fn greedy_clique(remaining: &[usize], compatibility: &[Vec<u8>]) -> Vec<usize> {
    let mut candidates = remaining.to_vec();
    let mut clique = Vec::new();
    while !candidates.is_empty() {
        let selected = *candidates
            .iter()
            .max_by_key(|&&member| {
                let witnessed = candidates
                    .iter()
                    .filter(|&&other| compatibility[member][other] == 2)
                    .count();
                let eligible = candidates
                    .iter()
                    .filter(|&&other| compatibility[member][other] > 0)
                    .count();
                (witnessed, eligible, std::cmp::Reverse(member))
            })
            .expect("nonempty candidate set");
        clique.push(selected);
        candidates.retain(|&member| member != selected && compatibility[member][selected] > 0);
    }
    clique
}

/// Group regions using pairwise evidence, then verify every proposed group as a whole.
/// Pairwise intersection does not imply a joint intersection. Unresolved pair searches remain eligible edges.
/// RepeatSearch examines the broadest subset set. DepthLevel and PureBacktracking save searches and can return more groups.
/// Auto uses documented thresholds of eight and thirty variants. Limits and cancellation return a verified partial cover.
pub fn clique_compatible_groups<'a, R: Rng>(
    regions: &[&dyn CandidateRegion],
    method: CliqueSelectionMethod,
    common_options: &CommonDesignOptions,
    options: &GroupingOptions,
    rng: &mut R,
    constraint: Option<&'a mut FamilyConstraint<'a>>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<GroupingResult> {
    common_options.validate()?;
    if !regions.is_empty() {
        validate_regions(regions)?;
    }
    let method = if method == CliqueSelectionMethod::Auto {
        if regions.len() <= 8 {
            CliqueSelectionMethod::RepeatSearch
        } else if regions.len() <= 30 {
            CliqueSelectionMethod::DepthLevel
        } else {
            CliqueSelectionMethod::PureBacktracking
        }
    } else {
        method
    };
    let started = Instant::now();
    let mut search = SubsetSearch {
        regions,
        common_options,
        options,
        rng,
        constraint,
        cache: BTreeMap::new(),
        cache_dependencies: None,
        diagnostics: FamilyDiagnostics::default(),
        termination: FamilyTermination::Complete,
    };
    let mut compatibility = vec![vec![0_u8; regions.len()]; regions.len()];
    let mut labels = vec![None; regions.len()];
    let mut accepted = Vec::new();
    'operation: {
        for (first, _) in regions.iter().enumerate() {
            for (second, _) in regions.iter().enumerate().skip(first + 1) {
                let Some(result) = search.evaluate(&[first, second], &mut cancellation)? else {
                    break 'operation;
                };
                let edge = match result.outcome {
                    SearchOutcome::Feasible => 2,
                    SearchOutcome::SearchMiss => 1,
                    SearchOutcome::CertifiedInfeasible => 0,
                };
                compatibility[first][second] = edge;
                compatibility[second][first] = edge;
                if search.termination != FamilyTermination::Complete {
                    break 'operation;
                }
            }
        }
        let mut remaining: Vec<usize> = (0..regions.len()).collect();
        while !remaining.is_empty() {
            let clique = greedy_clique(&remaining, &compatibility);
            let pool = if method == CliqueSelectionMethod::RepeatSearch {
                &remaining
            } else {
                &clique
            };
            let mut found = None;
            'sizes: for size in (1..=pool.len()).rev() {
                let combinations: Box<dyn Iterator<Item = Vec<usize>>> =
                    if method == CliqueSelectionMethod::PureBacktracking {
                        Box::new(std::iter::once((0..size).collect()))
                    } else {
                        Box::new(Combinations::new(pool.len(), size))
                    };
                for local in combinations {
                    if method == CliqueSelectionMethod::DepthLevel && !local.contains(&0) {
                        continue;
                    }
                    let mut members: Vec<usize> = local.iter().map(|&i| pool[i]).collect();
                    members.sort_unstable();
                    if members.iter().enumerate().any(|(i, &first)| {
                        members[i + 1..]
                            .iter()
                            .any(|&second| compatibility[first][second] == 0)
                    }) {
                        continue;
                    }
                    let Some(result) = search.evaluate(&members, &mut cancellation)? else {
                        break 'operation;
                    };
                    if result.outcome == SearchOutcome::Feasible {
                        found = Some((members, result));
                        break 'sizes;
                    }
                    if search.termination != FamilyTermination::Complete {
                        break 'operation;
                    }
                }
            }
            let Some((members, result)) = found else {
                search.termination = FamilyTermination::SearchMiss;
                break;
            };
            for &member in &members {
                labels[member] = Some(accepted.len());
            }
            accepted.push(result);
            remaining.retain(|member| !members.contains(member));
        }
    }
    search.diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    assemble_grouping(
        &labels,
        accepted,
        search.termination,
        search.diagnostics,
        options.retain_history,
    )
}

/// Sampling schedule for random maximum-coverage grouping.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomGroupingOptions {
    /// Uniform proposal rows per attempt. Each row is classified in every remaining region.
    pub number_samples: usize,
    /// Attempts before a missing group witness leaves the remaining cover unresolved.
    pub maximum_sampling_attempts: usize,
    /// Operation-wide classification cap and optional accepted-group evidence retention.
    pub work: GroupingOptions,
}

impl Default for RandomGroupingOptions {
    /// Use 10,000 samples per attempt and at most five attempts per remaining variant set.
    fn default() -> Self {
        Self {
            number_samples: 10_000,
            maximum_sampling_attempts: 5,
            work: GroupingOptions::default(),
        }
    }
}

/// Cover regions using observed membership patterns from uniform native samples.
/// Sample the envelope of remaining membership boxes. Rank patterns by member count, frequency, then best worst-member score.
/// This is a stochastic heuristic. Missing sampled witnesses do not prove infeasibility or a minimum group count.
/// Check the complete batch's row-region cost before classification. A denied batch performs no classification work.
pub fn random_compatible_groups<R: Rng>(
    regions: &[&dyn CandidateRegion],
    options: &RandomGroupingOptions,
    rng: &mut R,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<GroupingResult> {
    if options.number_samples == 0 || options.maximum_sampling_attempts == 0 {
        return Err(DesignOptError::InvalidInput(
            "random grouping requires positive sample and attempt counts".into(),
        ));
    }
    if !regions.is_empty() {
        validate_regions(regions)?;
    }
    let started = Instant::now();
    let mut diagnostics = FamilyDiagnostics::default();
    let mut termination = FamilyTermination::Complete;
    let mut labels = vec![None; regions.len()];
    let mut accepted = Vec::new();
    let mut remaining: Vec<usize> = (0..regions.len()).collect();
    'cover: while !remaining.is_empty() {
        let envelope = all_inclusive_bounds(
            &remaining
                .iter()
                .map(|&i| {
                    regions[i]
                        .membership_box()
                        .unwrap_or_else(|| regions[i].sampling_box())
                        .clone()
                })
                .collect::<Vec<_>>(),
        )?;
        let mut found = None;
        for _ in 0..options.maximum_sampling_attempts {
            if cancellation.as_mut().is_some_and(|callback| callback()) {
                termination = FamilyTermination::Cancelled;
                break 'cover;
            }
            if options
                .work
                .maximum_pattern_checks
                .is_some_and(|limit| diagnostics.pattern_checks >= limit)
            {
                termination = FamilyTermination::PatternLimit;
                break 'cover;
            }
            let cells = options
                .number_samples
                .checked_mul(remaining.len())
                .ok_or_else(|| {
                    DesignOptError::InvalidInput(
                        "random grouping classification batch size overflow".into(),
                    )
                })?;
            if options
                .work
                .maximum_classification_cells
                .is_some_and(|limit| cells > limit.saturating_sub(diagnostics.classification_cells))
            {
                termination = FamilyTermination::ClassificationLimit;
                break 'cover;
            }
            let mut samples = Array2::zeros((options.number_samples, envelope.dimension()));
            for mut row in samples.rows_mut() {
                row.assign(&random_design(&envelope, rng));
            }
            let mut inside = Array2::from_elem((options.number_samples, remaining.len()), false);
            let mut scores = Array2::zeros((options.number_samples, remaining.len()));
            for (column, &member) in remaining.iter().enumerate() {
                let classification = regions[member]
                    .classify(samples.view())
                    .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
                if classification.is_inside.len() != options.number_samples
                    || classification.score.len() != options.number_samples
                    || classification.score.iter().any(|value| value.is_nan())
                {
                    return Err(DesignOptError::Evaluation(
                        "random grouping requires aligned non-NaN region classifications".into(),
                    ));
                }
                for row in 0..options.number_samples {
                    inside[[row, column]] =
                        classification.is_inside[row] && classification.score[row] <= 0.0;
                    scores[[row, column]] = classification.score[row];
                }
                add_count(
                    &mut diagnostics.classification_cells,
                    options.number_samples,
                )?;
            }
            add_count(&mut diagnostics.pattern_checks, 1)?;
            // Each observed group stores its frequency and its best-scoring actual sample row.
            let mut patterns: BTreeMap<Vec<usize>, (usize, f64, usize)> = BTreeMap::new();
            for row in 0..options.number_samples {
                let local: Vec<usize> = (0..remaining.len())
                    .filter(|&column| inside[[row, column]])
                    .collect();
                if local.is_empty() {
                    continue;
                }
                let worst_score = local
                    .iter()
                    .map(|&column| scores[[row, column]])
                    .fold(f64::NEG_INFINITY, f64::max);
                let entry = patterns.entry(local).or_insert((0, worst_score, row));
                add_count(&mut entry.0, 1)?;
                if worst_score < entry.1 {
                    entry.1 = worst_score;
                    entry.2 = row;
                }
            }
            let mut best: Option<(Vec<usize>, usize, f64, usize)> = None;
            for (local, (frequency, score, row)) in patterns {
                let better =
                    best.as_ref()
                        .is_none_or(|(prior, prior_frequency, prior_score, _)| {
                            local.len() > prior.len()
                                || (local.len() == prior.len()
                                    && (frequency > *prior_frequency
                                        || (frequency == *prior_frequency && score < *prior_score)))
                        });
                if better {
                    best = Some((local, frequency, score, row));
                }
            }
            if let Some((local, _, score, row)) = best {
                let members: Vec<usize> = local.iter().map(|&i| remaining[i]).collect();
                let selected: Vec<&dyn CandidateRegion> =
                    members.iter().map(|&i| regions[i]).collect();
                let bounds = match certified_common_bounds(&selected)? {
                    CertifiedCommonBounds::Bounded(bounds) => Some(bounds),
                    CertifiedCommonBounds::Unbounded => None,
                    CertifiedCommonBounds::Empty => {
                        return Err(DesignOptError::Evaluation(
                            "sampled inside labels contradict certified membership bounds".into(),
                        ));
                    }
                };
                let point = samples.row(row).to_owned();
                if bounds.as_ref().is_some_and(|bounds| {
                    point
                        .iter()
                        .enumerate()
                        .any(|(i, value)| *value < bounds.lower()[i] || *value > bounds.upper()[i])
                }) {
                    return Err(DesignOptError::Evaluation(
                        "sampled inside labels contradict certified membership bounds".into(),
                    ));
                }
                found = Some((
                    members,
                    CommonDesignResult {
                        outcome: SearchOutcome::Feasible,
                        design: Some(point),
                        score: Some(if score.is_finite() { score } else { -1.0 }),
                        bounds,
                        termination: FamilyTermination::WitnessFound,
                        diagnostics: FamilyDiagnostics::default(),
                        search: None,
                        adapter_output: None,
                    },
                ));
                break;
            }
        }
        let Some((members, result)) = found else {
            termination = FamilyTermination::SearchMiss;
            break;
        };
        for &member in &members {
            labels[member] = Some(accepted.len());
        }
        accepted.push(result);
        remaining.retain(|member| !members.contains(member));
    }
    diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    let mut result = assemble_grouping(
        &labels,
        accepted,
        termination,
        diagnostics,
        options.work.retain_history,
    )?;
    result.proposal_support_complete = Some(
        regions
            .iter()
            .all(|region| region.membership_box().is_some()),
    );
    Ok(result)
}

/// One tested component commonality pattern with its verified, certified, or unresolved evidence.
#[derive(Debug, Clone, Serialize)]
pub struct CommonalityEntry {
    /// One selected flag per original product variant.
    pub pattern: Vec<bool>,
    /// Actual common-design outcome and optional diagnostic history.
    pub evidence: CommonDesignResult,
}

/// Partial or complete component commonality search. Missing entries were not tested.
#[derive(Debug, Clone, Serialize)]
pub struct CommonalityValidationResult {
    /// Requested patterns that received a conclusive or unresolved query result.
    pub entries: Vec<CommonalityEntry>,
    /// Stop reason. Complete means all requested patterns were queried, even if some searches missed.
    pub termination: FamilyTermination,
    /// Operation-wide actual work counts.
    pub diagnostics: FamilyDiagnostics,
}

/// Geometry of one component type across all product variants.
/// A family design concatenates one component-width block per canonical assignment group.
pub enum FamilyGeometry<'a> {
    /// Exact variant boxes projected into the listed component coordinates.
    Boxes {
        /// One finite box per variant.
        boxes: &'a [DesignBox],
        /// Nonempty unique coordinates, in component-local order.
        coordinates: &'a [usize],
    },
    /// General component regions with a common local coordinate order.
    Components {
        /// One region per product variant.
        regions: &'a [&'a dyn CandidateRegion],
    },
}

impl FamilyGeometry<'_> {
    /// Validate geometry and return `(variant_count, component_width)`.
    fn dimensions(&self) -> Result<(usize, usize)> {
        match self {
            Self::Boxes { boxes, coordinates } => {
                let dimension = validate_boxes(boxes)?;
                validate_components(&[coordinates.to_vec()], dimension)?;
                Ok((boxes.len(), coordinates.len()))
            }
            Self::Components { regions } => Ok((regions.len(), validate_regions(regions)?)),
        }
    }
}

/// Finite genetic search controls for discrete canonical assignments.
/// Genetic search can visit fewer partitions and miss a better sharing arrangement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssignmentGeneticOptions {
    /// Candidate assignments per generation, including duplicate proposals.
    pub population_size: usize,
    /// Maximum complete generations after population initialization.
    pub maximum_generations: usize,
    /// Per-variant label-mutation probability in `[0,1]`.
    pub mutation_probability: f64,
    /// Number of randomly selected candidates per parent tournament.
    pub tournament_size: usize,
}

impl Default for AssignmentGeneticOptions {
    /// Use 40 candidates and 100 generations with a 0.1 per-label mutation probability.
    fn default() -> Self {
        Self {
            population_size: 40,
            maximum_generations: 100,
            mutation_probability: 0.1,
            tournament_size: 3,
        }
    }
}

impl AssignmentGeneticOptions {
    /// Require a positive population and tournament size and a finite mutation probability.
    pub fn validate(&self) -> Result<()> {
        if self.population_size == 0
            || self.tournament_size == 0
            || !self.mutation_probability.is_finite()
            || !(0.0..=1.0).contains(&self.mutation_probability)
        {
            return Err(DesignOptError::InvalidInput(
                "invalid genetic assignment-search controls".into(),
            ));
        }
        Ok(())
    }
}

/// Discrete assignment policy. Exhaustive traversal remains the default.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub enum FamilyAssignmentSearch {
    /// Lazily visit every requested canonical assignment, increasing group count first.
    #[default]
    Exhaustive,
    /// Mutate and cross canonical group labels with cached assignment results.
    Genetic(AssignmentGeneticOptions),
}

/// Family optimization controls. All limits apply to actual work, independent of result retention.
#[derive(Debug, Clone)]
pub struct FamilyOptimizationOptions {
    /// Exhaustive assignment traversal or an explicitly cheaper genetic search.
    pub assignment_search: FamilyAssignmentSearch,
    /// Maximum distinct processed assignments. `None` removes the limit.
    pub maximum_assignments: Option<usize>,
    /// Operation-wide family objective callback cap. Common-design scores are counted separately.
    pub maximum_objective_evaluations: Option<usize>,
    /// Operation-wide row-region classification cap, including witness preparation and cost optimization.
    pub maximum_classification_cells: Option<usize>,
    /// Native continuous family-cost search. Its row cap also applies independently to each assignment.
    pub continuous: ContinuousSearchOptions,
    /// Native common-design witness preparation for component groups.
    /// Family inequality and equality tolerances override user-constraint thresholds during this preparation.
    pub common_design: CommonDesignOptions,
    /// Maximum positive inequality residual accepted during family-cost qualification.
    pub inequality_tolerance: f64,
    /// Maximum absolute equality residual accepted during family-cost qualification.
    pub equality_tolerance: f64,
    /// Retain every processed candidate. The best verified candidate is always retained.
    pub retain_candidates: bool,
}

impl Default for FamilyOptimizationOptions {
    /// Traverse every assignment and use default native differential evolution for continuous subproblems.
    fn default() -> Self {
        Self {
            assignment_search: FamilyAssignmentSearch::Exhaustive,
            maximum_assignments: None,
            maximum_objective_evaluations: None,
            maximum_classification_cells: None,
            continuous: ContinuousSearchOptions::default(),
            common_design: CommonDesignOptions::default(),
            inequality_tolerance: 1e-8,
            equality_tolerance: 1e-8,
            retain_candidates: true,
        }
    }
}

impl FamilyOptimizationOptions {
    /// Validate all continuous, discrete, and residual controls before geometry or callback work.
    pub fn validate(&self) -> Result<()> {
        self.continuous.validate()?;
        self.common_design.validate()?;
        if let FamilyAssignmentSearch::Genetic(options) = &self.assignment_search {
            options.validate()?;
        }
        if !self.inequality_tolerance.is_finite()
            || self.inequality_tolerance < 0.0
            || !self.equality_tolerance.is_finite()
            || self.equality_tolerance < 0.0
        {
            return Err(DesignOptError::InvalidInput(
                "family constraint tolerances must be finite and nonnegative".into(),
            ));
        }
        Ok(())
    }
}

/// One processed assignment with a verified design or an explicit unavailable outcome.
#[derive(Debug, Clone, Serialize)]
pub struct FamilyOptimizationCandidate {
    /// Canonical shared-component assignment.
    pub assignment: AssignmentScheme,
    /// Feasible, certified infeasible, or an unresolved finite-search miss.
    pub outcome: SearchOutcome,
    /// Verified family design in canonical group-block order.
    pub design: Option<Array1<f64>>,
    /// Finite objective at the verified design, or unavailable without a witness.
    pub cost: Option<f64>,
    /// Actual finite search box, supplied by the caller or derived from certified geometry bounds.
    /// Caller-supplied search bounds are not membership or global containment certificates.
    pub bounds: Option<DesignBox>,
    /// Reason the preparation or continuous subproblem stopped.
    pub termination: FamilyTermination,
    /// Continuous result, including optional trial history. Missing when preparation found no witness.
    pub continuous: Option<ContinuousSearchResult>,
    /// Caller-adapter output, when used. Its reported iterations are separate from observed work.
    pub adapter_output: Option<ContinuousOptimizerOutput>,
    /// Original solve counts on a cache hit. `diagnostics` counts only this invocation's new work.
    pub cached_solve_diagnostics: Option<FamilyDiagnostics>,
    /// Actual work for this assignment. Cached common groups contribute no new model work.
    pub diagnostics: FamilyDiagnostics,
}

/// Optional finite bounds and start for one assignment's concatenated group design.
/// Explicit bounds bypass component witness preparation. Every evaluated design still requires authoritative membership.
#[derive(Debug, Clone, Default)]
pub struct PreparedFamilyAssignment {
    /// Caller search box, with one local-width block per canonical group. `None` derives geometry bounds.
    pub bounds: Option<DesignBox>,
    /// Finite in-box start. `None` uses witnesses, or the midpoint when explicit bounds are present.
    pub initial_design: Option<Array1<f64>>,
}

/// Finite bounded inputs passed to a caller-owned continuous optimizer.
pub struct ContinuousOptimizerRequest<'a> {
    /// Finite ordered search bounds in canonical group-block order.
    pub bounds: &'a DesignBox,
    /// Finite in-box starts, already qualified through the controlled evaluator.
    pub initial_designs: &'a [Array1<f64>],
    /// Effective work limits and history policy, including operation-wide remaining work.
    pub options: &'a ContinuousSearchOptions,
}

/// Optional proposal and opaque textual evidence supplied by a continuous optimizer.
/// The workflow recomputes membership, constraints, and cost. It never accepts a reported cost as evidence.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ContinuousOptimizerOutput {
    /// Optional final proposal. It must be a finite vector of the requested width and lie inside the search box.
    pub proposal: Option<Array1<f64>>,
    /// Adapter-reported completed iterations. These are not observed model evaluations.
    pub reported_iterations: Option<usize>,
    /// Optional caller-defined termination text or numerical diagnostics.
    pub detail: Option<String>,
}

/// Adapter for a caller-owned continuous algorithm, with explicit randomness and controlled model access.
/// Call `evaluate` for each finite in-box proposal. Its result contains authoritative feasibility and raw cost.
/// `None` means cancellation, a work limit, or first-witness stopping. Return promptly after that signal.
/// Algorithms may capture typed settings and solver state. No Python process or universal thread-safety bound is required.
pub trait FamilyContinuousOptimizer {
    /// Propose bounded designs using `request`, `rng`, and the controlled evaluator.
    /// Return optional proposal/evidence. Internal adapter work is caller-owned; only evaluator calls consume model budgets.
    fn optimize(
        &mut self,
        request: ContinuousOptimizerRequest<'_>,
        rng: &mut dyn RngCore,
        evaluate: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Option<FamilyTrial>>,
    ) -> Result<ContinuousOptimizerOutput>;
}

/// Caller-owned reusable family answers. Only verified feasible candidates and certified infeasibility are retained.
/// A cache hit reuses an earlier heuristic result; it does not certify a global optimum or repeat model work.
/// Cache hits also skip the original random draws. Reset or change the problem revision for an independent stochastic restart.
#[derive(Debug, Default)]
pub struct FamilySearchCache {
    binding: Option<String>,
    common_designs: BTreeMap<Vec<usize>, CommonDesignResult>,
    assignments: BTreeMap<AssignmentScheme, (String, FamilyOptimizationCandidate)>,
    diagnostics: FamilyDiagnostics,
    invalidations: usize,
}

impl FamilySearchCache {
    /// Count retained common-design and assignment answers. Diagnostic histories belong to these retained answers.
    pub fn len(&self) -> usize {
        self.common_designs.len() + self.assignments.len()
    }

    /// Return whether no conclusive answers are retained.
    pub fn is_empty(&self) -> bool {
        self.common_designs.is_empty() && self.assignments.is_empty()
    }

    /// Return cumulative actual work and cache hits across completed invocations, including earlier bindings.
    pub fn diagnostics(&self) -> &FamilyDiagnostics {
        &self.diagnostics
    }

    /// Count automatic whole-problem and per-assignment invalidations. Explicit reset does not increment this counter.
    pub fn invalidations(&self) -> usize {
        self.invalidations
    }

    /// Discard answers and their binding while preserving cumulative work and invalidation evidence.
    pub fn reset(&mut self) {
        self.binding = None;
        self.common_designs.clear();
        self.assignments.clear();
    }

    /// Bind an exact configuration snapshot. Changed input values invalidate all retained answers.
    fn bind(&mut self, binding: String) -> Result<()> {
        if self.binding.as_ref().is_some_and(|prior| prior != &binding) {
            self.reset();
            add_count(&mut self.invalidations, 1)?;
        }
        self.binding = Some(binding);
        Ok(())
    }
}

/// Optional preparation, continuous adapter, and persistent cache for a family invocation.
#[derive(Default)]
pub struct FamilyExecution<'a> {
    /// Prepared inputs keyed by canonical assignment. Missing entries use geometry-derived preparation.
    pub prepared_assignments: BTreeMap<AssignmentScheme, PreparedFamilyAssignment>,
    /// Optional caller algorithm. `None` uses the native continuous method in family options.
    pub optimizer: Option<&'a mut dyn FamilyContinuousOptimizer>,
    /// Optional common-design score algorithm for component witness preparation. `None` selects its native search.
    pub common_optimizer: Option<&'a mut dyn FamilyContinuousOptimizer>,
    /// Caller-owned persistent answers. `None` uses an operation-local cache.
    pub cache: Option<&'a mut FamilySearchCache>,
    /// Required nonblank cache namespace/revision when `cache` is present.
    /// Change it after any opaque geometry, cost, constraint, adapter setting, or captured state changes.
    /// Reset the cache or change this revision to request an independent random restart.
    pub problem_revision: String,
    /// Optional explicit assertion of a complete geometry and external-dependency revision for every supplied region.
    /// Use only when it identifies all callback geometry and dependencies. Display metadata and function addresses are insufficient.
    /// Without complete native dependency keys or this complete revision, dynamic answers are not reused.
    pub complete_geometry_revision: Option<String>,
}

/// Snapshot visible geometry and numerical policies without a lossy hash.
/// Opaque classifier and callback state cannot be inspected. The caller revision explicitly identifies that state.
fn family_cache_binding(
    geometry: &FamilyGeometry<'_>,
    options: &FamilyOptimizationOptions,
    revision: &str,
    custom_optimizers: (bool, bool),
    has_constraint: bool,
    complete_geometry_revision: Option<&str>,
) -> Option<String> {
    let mut snapshot = format!(
        "{revision:?};{options:?};adapters={custom_optimizers:?};constraint={has_constraint};complete_geometry_revision={complete_geometry_revision:?};"
    );
    // ndarray's Debug output may abbreviate large arrays. Append every numerical bit to avoid false cache hits.
    for point in &options.common_design.known_designs {
        snapshot.push_str(&format!(
            "known={:?};",
            point
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        ));
    }
    match geometry {
        FamilyGeometry::Boxes { boxes, coordinates } => {
            snapshot.push_str(&format!("boxes;coordinates={coordinates:?};"));
            for bounds in *boxes {
                append_box_snapshot(&mut snapshot, bounds);
            }
        }
        FamilyGeometry::Components { regions } => {
            let dependencies = region_cache_dependencies(regions).or_else(|| {
                complete_geometry_revision
                    .filter(|revision| !revision.trim().is_empty())
                    .map(|revision| format!("complete_geometry_revision={revision:?}"))
            })?;
            snapshot.push_str(&dependencies);
            for region in *regions {
                snapshot.push_str("region;");
                append_box_snapshot(&mut snapshot, region.bounds());
                if let Some(bounds) = region.membership_box() {
                    append_box_snapshot(&mut snapshot, bounds);
                } else {
                    snapshot.push_str("membership=uncertified;");
                }
                append_box_snapshot(&mut snapshot, region.sampling_box());
                if let Some(definition) = region.definition() {
                    snapshot.push_str(&format!(
                        "samples_shape={:?};samples={:?};inside={:?};shape={:?};",
                        definition.samples().shape(),
                        definition
                            .samples()
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        definition.is_inside().to_vec(),
                        definition.is_shape().to_vec()
                    ));
                }
            }
        }
    }
    Some(snapshot)
}

/// Append every finite box endpoint bit, preserving dimensions, signed zero, and full array contents.
fn append_box_snapshot(snapshot: &mut String, bounds: &DesignBox) {
    snapshot.push_str(&format!(
        "box={:?}/{:?};",
        bounds
            .lower()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        bounds
            .upper()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    ));
}

/// Snapshot one assignment's optional prepared inputs. Different starts invalidate only that assignment's retained answer.
fn prepared_cache_key(prepared: Option<&PreparedFamilyAssignment>) -> String {
    let mut snapshot = String::new();
    if let Some(bounds) = prepared.and_then(|prepared| prepared.bounds.as_ref()) {
        append_box_snapshot(&mut snapshot, bounds);
    }
    if let Some(initial) = prepared.and_then(|prepared| prepared.initial_design.as_ref()) {
        snapshot.push_str(&format!(
            "initial={:?}",
            initial
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        ));
    }
    snapshot
}

/// Run a caller algorithm through the same checked trial evaluator as native search.
/// Starts are always evaluated first. The best verified observed trial survives an invalid-feasibility proposal or a work stop.
#[allow(clippy::too_many_arguments)]
fn search_bounded_with_adapter<R: Rng>(
    bounds: &DesignBox,
    starts: &[Array1<f64>],
    options: &ContinuousSearchOptions,
    rng: &mut R,
    mut evaluator: impl FnMut(&Array1<f64>) -> Result<(f64, bool, f64)>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
    adapter: &mut dyn FamilyContinuousOptimizer,
) -> Result<(ContinuousSearchResult, Option<ContinuousOptimizerOutput>)> {
    let mut qualified_starts = starts.to_vec();
    let center = midpoint(bounds);
    if !qualified_starts.contains(&center) {
        qualified_starts.push(center);
    }
    let start_options = ContinuousSearchOptions {
        maximum_iterations: 0,
        ..options.clone()
    };
    let mut result = search_bounded(
        bounds,
        &qualified_starts,
        &start_options,
        rng,
        &mut evaluator,
        cancellation
            .as_mut()
            .map(|callback| &mut **callback as &mut dyn FnMut() -> bool),
    )?;
    if result.termination != FamilyTermination::Complete {
        return Ok((result, None));
    }
    let mut evaluate = |point: ArrayView1<'_, f64>| -> Result<Option<FamilyTrial>> {
        let design = point.to_owned();
        if design.len() != bounds.dimension()
            || design.iter().enumerate().any(|(i, value)| {
                !value.is_finite() || *value < bounds.lower()[i] || *value > bounds.upper()[i]
            })
        {
            return Err(DesignOptError::InvalidInput("continuous adapter proposals must be finite in-box vectors of the search dimension".into()));
        }
        if result.termination != FamilyTermination::Complete {
            return Ok(None);
        }
        evaluate_trial(
            design,
            options,
            &mut result,
            &mut evaluator,
            &mut cancellation,
        )
    };
    let output = adapter.optimize(
        ContinuousOptimizerRequest {
            bounds,
            initial_designs: &qualified_starts,
            options,
        },
        rng,
        &mut evaluate,
    )?;
    if let Some(proposal) = &output.proposal {
        // A returned proposal is never trusted. Its qualification consumes real remaining work.
        let _ = evaluate(proposal.view())?;
    }
    Ok((result, Some(output)))
}

/// Product-family optimization result for one component type.
#[derive(Debug, Clone, Serialize)]
pub struct FamilyOptimizationResult {
    /// Lowest-cost verified candidate among processed assignments.
    pub best: Option<FamilyOptimizationCandidate>,
    /// Every processed candidate, or `None` when retention was disabled.
    pub candidates: Option<Vec<FamilyOptimizationCandidate>>,
    /// True only after complete exhaustive traversal of the requested assignment set.
    /// This does not certify any continuous subproblem's global optimum.
    pub traversal_complete: bool,
    /// Effective discrete search policy.
    pub assignment_search: FamilyAssignmentSearch,
    /// Stop reason of the outer search. Candidates retain inner work-limit reasons.
    pub termination: FamilyTermination,
    /// Actual operation-wide assignment, objective, constraint, and classification counts.
    pub diagnostics: FamilyDiagnostics,
}

/// Sum actual per-assignment work into an operation's diagnostics with checked counters.
fn merge_diagnostics(total: &mut FamilyDiagnostics, current: &FamilyDiagnostics) -> Result<()> {
    add_count(
        &mut total.assignment_evaluations,
        current.assignment_evaluations,
    )?;
    add_count(&mut total.pattern_checks, current.pattern_checks)?;
    add_count(
        &mut total.common_design_searches,
        current.common_design_searches,
    )?;
    add_count(
        &mut total.classification_cells,
        current.classification_cells,
    )?;
    add_count(&mut total.scored_rows, current.scored_rows)?;
    add_count(
        &mut total.objective_evaluations,
        current.objective_evaluations,
    )?;
    add_count(
        &mut total.constraint_evaluations,
        current.constraint_evaluations,
    )?;
    add_count(&mut total.cache_hits, current.cache_hits)?;
    Ok(())
}

/// Search one assignment's shared component blocks, qualifying every retained incumbent.
/// Exact boxes require no witness search. General regions require a verified witness per group first.
/// User constraints apply separately to each group block. Cost receives the complete concatenated design.
/// Preparation and final qualification use the same family residual tolerances. Public common-design inequalities stay strict.
#[allow(clippy::too_many_arguments)]
fn solve_family_assignment<R: Rng>(
    geometry: &FamilyGeometry<'_>,
    assignment: &AssignmentScheme,
    options: &FamilyOptimizationOptions,
    rng: &mut R,
    cost: &mut impl FnMut(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<f64>,
    constraint: &mut Option<&mut FamilyConstraint<'_>>,
    cancellation: &mut Option<&mut dyn FnMut() -> bool>,
    common_cache: &mut BTreeMap<Vec<usize>, CommonDesignResult>,
    prepared: Option<&PreparedFamilyAssignment>,
    adapter: &mut Option<&mut dyn FamilyContinuousOptimizer>,
    common_adapter: &mut Option<&mut dyn FamilyContinuousOptimizer>,
    reuse_common: bool,
) -> Result<FamilyOptimizationCandidate> {
    let (variants, width) = geometry.dimensions()?;
    if assignment.groups.len() != variants {
        return Err(DesignOptError::InvalidInput(
            "family assignment width must equal variant count".into(),
        ));
    }
    let started = Instant::now();
    let mut diagnostics = FamilyDiagnostics {
        assignment_evaluations: 1,
        ..FamilyDiagnostics::default()
    };
    let mut unavailable = FamilyOptimizationCandidate {
        assignment: assignment.clone(),
        outcome: SearchOutcome::SearchMiss,
        design: None,
        cost: None,
        bounds: None,
        termination: FamilyTermination::SearchMiss,
        continuous: None,
        adapter_output: None,
        cached_solve_diagnostics: None,
        diagnostics: FamilyDiagnostics::default(),
    };
    let (bounds, initial) = if let Some(bounds) =
        prepared.and_then(|prepared| prepared.bounds.as_ref())
    {
        (
            bounds.clone(),
            prepared
                .and_then(|prepared| prepared.initial_design.clone())
                .unwrap_or_else(|| midpoint(bounds)),
        )
    } else {
        match geometry {
            FamilyGeometry::Boxes { boxes, coordinates } => {
                let Some(bounds) = box_assignment_bounds(boxes, coordinates, assignment)? else {
                    unavailable.outcome = SearchOutcome::CertifiedInfeasible;
                    unavailable.termination = FamilyTermination::Complete;
                    diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
                    unavailable.diagnostics = diagnostics;
                    return Ok(unavailable);
                };
                let initial = midpoint(&bounds);
                (bounds, initial)
            }
            FamilyGeometry::Components { regions } => {
                let mut lower = Vec::new();
                let mut upper = Vec::new();
                let mut initial = Vec::new();
                for members in assignment.memberships() {
                    let evidence = if let Some(prior) = common_cache.get(&members) {
                        add_count(&mut diagnostics.cache_hits, 1)?;
                        prior.clone()
                    } else {
                        let mut common = options.common_design.clone();
                        // Preparation must accept exactly the family's user-constraint tolerances.
                        // The public common-design search keeps strict inequalities. Shift only this local callback.
                        common.equality_tolerance = options.equality_tolerance;
                        let mut preparation_constraint = constraint.as_mut().map(|callback| {
                            move |point: ArrayView1<'_, f64>| -> Result<FamilyConstraints> {
                                let mut residuals = callback(point)?;
                                for value in &mut residuals.inequalities {
                                    *value -= options.inequality_tolerance;
                                }
                                Ok(residuals)
                            }
                        });
                        if let Some(limit) = options.maximum_classification_cells {
                            let remaining = limit.saturating_sub(diagnostics.classification_cells);
                            common.maximum_classification_cells = Some(
                                common
                                    .maximum_classification_cells
                                    .map_or(remaining, |cap| cap.min(remaining)),
                            );
                        }
                        let selected: Vec<&dyn CandidateRegion> =
                            members.iter().map(|&i| regions[i]).collect();
                        let evidence = find_common_design_with_optimizer(
                            &selected,
                            &common,
                            rng,
                            preparation_constraint
                                .as_mut()
                                .map(|callback| callback as &mut FamilyConstraint<'_>),
                            cancellation
                                .as_mut()
                                .map(|callback| &mut **callback as &mut dyn FnMut() -> bool),
                            common_adapter.as_mut().map(|adapter| {
                                &mut **adapter as &mut dyn FamilyContinuousOptimizer
                            }),
                        )?;
                        merge_diagnostics(&mut diagnostics, &evidence.diagnostics)?;
                        if reuse_common
                            && evidence.outcome != SearchOutcome::SearchMiss
                            && evidence.termination != FamilyTermination::Cancelled
                        {
                            common_cache.insert(members.clone(), evidence.clone());
                        }
                        evidence
                    };
                    if evidence.outcome != SearchOutcome::Feasible {
                        unavailable.outcome = evidence.outcome;
                        unavailable.termination = evidence.termination;
                        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
                        unavailable.diagnostics = diagnostics;
                        return Ok(unavailable);
                    }
                    let group_bounds = evidence.bounds.as_ref().ok_or_else(|| {
                        DesignOptError::Evaluation(
                            "verified common-design result lacks bounds".into(),
                        )
                    })?;
                    let point = evidence.design.as_ref().ok_or_else(|| {
                        DesignOptError::Evaluation(
                            "verified common-design result lacks its witness".into(),
                        )
                    })?;
                    lower.extend(group_bounds.lower().iter().copied());
                    upper.extend(group_bounds.upper().iter().copied());
                    initial.extend(point.iter().copied());
                    if evidence.termination == FamilyTermination::Cancelled {
                        unavailable.termination = FamilyTermination::Cancelled;
                        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
                        unavailable.diagnostics = diagnostics;
                        return Ok(unavailable);
                    }
                }
                (
                    DesignBox::new(Array1::from_vec(lower), Array1::from_vec(upper))?,
                    Array1::from_vec(initial),
                )
            }
        }
    };
    let initial = prepared
        .and_then(|prepared| prepared.initial_design.clone())
        .unwrap_or(initial);
    let mut continuous = options.continuous.clone();
    if let Some(limit) = options.maximum_objective_evaluations {
        continuous.maximum_evaluations = Some(
            continuous
                .maximum_evaluations
                .map_or(limit, |cap| cap.min(limit)),
        );
    }
    let classification_rows = if matches!(geometry, FamilyGeometry::Components { .. }) {
        options
            .maximum_classification_cells
            .map(|limit| limit.saturating_sub(diagnostics.classification_cells) / variants)
    } else {
        None
    };
    if let Some(limit) = classification_rows {
        continuous.maximum_evaluations = Some(
            continuous
                .maximum_evaluations
                .map_or(limit, |cap| cap.min(limit)),
        );
    }
    let memberships = assignment.memberships();
    let evaluate = |point: &Array1<f64>| {
        let mut violation = 0.0_f64;
        let mut inside = true;
        for (group, members) in memberships.iter().enumerate() {
            let block = point.slice_axis(
                ndarray::Axis(0),
                ndarray::Slice::from(group * width..(group + 1) * width),
            );
            if let FamilyGeometry::Components { regions } = geometry {
                let selected: Vec<&dyn CandidateRegion> =
                    members.iter().map(|&i| regions[i]).collect();
                let (membership, score) = classify_common_rows(
                    block.insert_axis(ndarray::Axis(0)),
                    &selected,
                    options.common_design.use_variant_score,
                )?;
                add_count(&mut diagnostics.classification_cells, selected.len())?;
                inside &= membership[0];
                violation = violation.hypot(score[0].max(0.0));
                if !membership[0] && score[0] <= 0.0 {
                    violation = f64::INFINITY;
                }
            }
            if let FamilyGeometry::Boxes { boxes, coordinates } = geometry {
                // Caller bounds can be wider than the true group intersection. Membership remains authoritative.
                for &member in members {
                    for (local, &coordinate) in coordinates.iter().enumerate() {
                        let value = block[local];
                        if value < boxes[member].lower()[coordinate]
                            || value > boxes[member].upper()[coordinate]
                        {
                            inside = false;
                            violation = f64::INFINITY;
                        }
                    }
                }
            }
            if let Some(callback) = constraint.as_mut() {
                let residuals = callback(block)?;
                add_count(&mut diagnostics.constraint_evaluations, 1)?;
                violation = violation.hypot(constraint_violation(
                    &residuals,
                    options.inequality_tolerance,
                    options.equality_tolerance,
                )?);
            }
        }
        let objective = cost(point.view(), assignment)?;
        add_count(&mut diagnostics.objective_evaluations, 1)?;
        if objective.is_nan() || objective == f64::NEG_INFINITY {
            return Err(DesignOptError::Evaluation(
                "family cost must be finite or positive infinity for an unavailable proposal"
                    .into(),
            ));
        }
        Ok((
            objective,
            inside && violation == 0.0 && objective.is_finite(),
            violation,
        ))
    };
    let starts = [initial];
    let cancelled = cancellation
        .as_mut()
        .map(|callback| &mut **callback as &mut dyn FnMut() -> bool);
    let (search, adapter_output) = match adapter.as_mut() {
        Some(adapter) => search_bounded_with_adapter(
            &bounds,
            &starts,
            &continuous,
            rng,
            evaluate,
            cancelled,
            &mut **adapter,
        )?,
        None => (
            search_bounded(&bounds, &starts, &continuous, rng, evaluate, cancelled)?,
            None,
        ),
    };
    let termination = if search.termination == FamilyTermination::EvaluationLimit
        && classification_rows.is_some_and(|limit| search.evaluations >= limit)
        && options
            .maximum_objective_evaluations
            .is_none_or(|limit| classification_rows.unwrap_or(0) < limit)
        && options
            .continuous
            .maximum_evaluations
            .is_none_or(|limit| classification_rows.unwrap_or(0) < limit)
    {
        FamilyTermination::ClassificationLimit
    } else {
        search.termination
    };
    diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(FamilyOptimizationCandidate {
        assignment: assignment.clone(),
        outcome: if search.best.is_some() {
            SearchOutcome::Feasible
        } else {
            SearchOutcome::SearchMiss
        },
        design: search.best.as_ref().map(|trial| trial.design.clone()),
        cost: search.best.as_ref().map(|trial| trial.objective),
        bounds: Some(bounds),
        termination,
        continuous: Some(search),
        adapter_output,
        cached_solve_diagnostics: None,
        diagnostics,
    })
}

/// Return a candidate's finite verified cost, or positive infinity when no witness exists.
fn candidate_cost(candidate: &FamilyOptimizationCandidate) -> f64 {
    candidate.cost.unwrap_or(f64::INFINITY)
}

/// Optimize shared designs for one component type using exhaustive or explicitly genetic assignment search.
/// `cost(design, assignment)` receives one component-width block per canonical group.
/// Cost returns a finite scalar or positive infinity for an unavailable proposal. NaN and negative infinity are errors.
/// Optional user constraints receive one group block at a time. Every retained design passes membership and constraints.
/// Explicit assignments are accepted for exhaustive traversal only and are validated before any callback work.
/// Native continuous searches are heuristic. Complete traversal certifies neither global optimality nor search-miss infeasibility.
/// Operation-wide row and assignment caps return the best verified incumbent and typed partial results.
pub fn optimize_product_family<'a, R: Rng>(
    geometry: FamilyGeometry<'_>,
    assignments: Option<&[AssignmentScheme]>,
    options: &FamilyOptimizationOptions,
    rng: &mut R,
    cost: impl FnMut(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<f64>,
    constraint: Option<&'a mut FamilyConstraint<'a>>,
    cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<FamilyOptimizationResult> {
    optimize_product_family_with_execution(
        geometry,
        assignments,
        options,
        rng,
        cost,
        constraint,
        cancellation,
        &mut FamilyExecution::default(),
    )
}

/// Optimize a family with optional prepared assignments, a caller continuous algorithm, and reusable cache.
/// Inputs and numerical domains match `optimize_product_family`. Prepared boxes and starts must match each assignment's width.
/// Explicit bounds bypass component witness preparation. Actual region or box membership still qualifies every retained design.
/// Cache reuse requires a nonblank caller revision that identifies opaque geometry and callback state.
/// Visible geometry, numerical/search policies, and adapter presence invalidate the whole cache automatically.
/// Prepared input changes invalidate the corresponding assignment. Search misses are never persisted.
/// Cache hits report zero new solve work and retain original counts in `cached_solve_diagnostics`.
#[allow(clippy::too_many_arguments)]
pub fn optimize_product_family_with_execution<'a, R: Rng>(
    geometry: FamilyGeometry<'_>,
    assignments: Option<&[AssignmentScheme]>,
    options: &FamilyOptimizationOptions,
    rng: &mut R,
    mut cost: impl FnMut(ArrayView1<'_, f64>, &AssignmentScheme) -> Result<f64>,
    mut constraint: Option<&'a mut FamilyConstraint<'a>>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
    execution: &mut FamilyExecution<'_>,
) -> Result<FamilyOptimizationResult> {
    options.validate()?;
    let (variants, width) = geometry.dimensions()?;
    if execution.cache.is_some() && execution.problem_revision.trim().is_empty() {
        return Err(DesignOptError::InvalidInput(
            "persistent family cache requires a nonblank problem revision".into(),
        ));
    }
    if execution
        .complete_geometry_revision
        .as_ref()
        .is_some_and(|revision| revision.trim().is_empty())
    {
        return Err(DesignOptError::InvalidInput(
            "a complete geometry revision must be nonblank when supplied".into(),
        ));
    }
    for (assignment, prepared) in &execution.prepared_assignments {
        let expected = width
            .checked_mul(assignment.number_of_groups())
            .ok_or_else(|| {
                DesignOptError::InvalidInput("prepared family design width overflow".into())
            })?;
        if assignment.groups.len() != variants
            || prepared
                .bounds
                .as_ref()
                .is_some_and(|bounds| bounds.dimension() != expected)
            || prepared.initial_design.as_ref().is_some_and(|initial| {
                initial.len() != expected || initial.iter().any(|value| !value.is_finite())
            })
        {
            return Err(DesignOptError::InvalidInput("prepared family assignments must have matching finite bounds and initial-design widths".into()));
        }
        if let (Some(bounds), Some(initial)) = (&prepared.bounds, &prepared.initial_design)
            && initial
                .iter()
                .enumerate()
                .any(|(i, value)| *value < bounds.lower()[i] || *value > bounds.upper()[i])
        {
            return Err(DesignOptError::InvalidInput(
                "prepared family initial design must lie inside its bounds".into(),
            ));
        }
    }
    if let Some(assignments) = assignments {
        if assignments
            .iter()
            .any(|assignment| assignment.groups.len() != variants)
        {
            return Err(DesignOptError::InvalidInput(
                "every requested assignment must match the variant count".into(),
            ));
        }
        if !matches!(
            options.assignment_search,
            FamilyAssignmentSearch::Exhaustive
        ) {
            return Err(DesignOptError::InvalidInput(
                "explicit assignment lists require exhaustive traversal".into(),
            ));
        }
    }
    let started = Instant::now();
    let mut result = FamilyOptimizationResult {
        best: None,
        candidates: options.retain_candidates.then(Vec::new),
        traversal_complete: false,
        assignment_search: options.assignment_search.clone(),
        termination: FamilyTermination::Complete,
        diagnostics: FamilyDiagnostics::default(),
    };
    let binding = family_cache_binding(
        &geometry,
        options,
        &execution.problem_revision,
        (
            execution.optimizer.is_some(),
            execution.common_optimizer.is_some(),
        ),
        constraint.is_some(),
        execution.complete_geometry_revision.as_deref(),
    );
    let mut local_cache = FamilySearchCache::default();
    let cache = execution.cache.as_deref_mut().unwrap_or(&mut local_cache);
    let reusable = binding.is_some();
    match binding {
        Some(binding) => cache.bind(binding)?,
        None => {
            if cache.binding.is_some() || !cache.is_empty() {
                add_count(&mut cache.invalidations, 1)?;
            }
            cache.reset();
        }
    }
    let mut evaluate = |assignment: &AssignmentScheme,
                        rng: &mut R|
     -> Result<Option<FamilyOptimizationCandidate>> {
        if result.termination != FamilyTermination::Complete {
            return Ok(None);
        }
        if cancellation.as_mut().is_some_and(|callback| callback()) {
            result.termination = FamilyTermination::Cancelled;
            return Ok(None);
        }
        let prepared = execution.prepared_assignments.get(assignment);
        let prepared_key = prepared_cache_key(prepared);
        if cache
            .assignments
            .get(assignment)
            .is_some_and(|(prior_key, _)| prior_key != &prepared_key)
        {
            cache.assignments.remove(assignment);
            add_count(&mut cache.invalidations, 1)?;
        }
        if let Some((_, prior)) = cache.assignments.get(assignment) {
            let mut reused = prior.clone();
            reused.cached_solve_diagnostics = Some(prior.diagnostics.clone());
            reused.diagnostics = FamilyDiagnostics {
                cache_hits: 1,
                ..FamilyDiagnostics::default()
            };
            merge_diagnostics(&mut result.diagnostics, &reused.diagnostics)?;
            if reused.outcome == SearchOutcome::Feasible
                && result
                    .best
                    .as_ref()
                    .is_none_or(|best| candidate_cost(&reused) < candidate_cost(best))
            {
                result.best = Some(reused.clone());
            }
            if let Some(candidates) = result.candidates.as_mut() {
                candidates.push(reused.clone());
            }
            return Ok(Some(reused));
        }
        if options
            .maximum_assignments
            .is_some_and(|limit| result.diagnostics.assignment_evaluations >= limit)
        {
            result.termination = FamilyTermination::AssignmentLimit;
            return Ok(None);
        }
        if options
            .maximum_objective_evaluations
            .is_some_and(|limit| result.diagnostics.objective_evaluations >= limit)
        {
            result.termination = FamilyTermination::EvaluationLimit;
            return Ok(None);
        }
        if matches!(geometry, FamilyGeometry::Components { .. })
            && options
                .maximum_classification_cells
                .is_some_and(|limit| result.diagnostics.classification_cells >= limit)
        {
            result.termination = FamilyTermination::ClassificationLimit;
            return Ok(None);
        }
        let mut current_options = options.clone();
        current_options.maximum_objective_evaluations = options
            .maximum_objective_evaluations
            .map(|limit| limit.saturating_sub(result.diagnostics.objective_evaluations));
        current_options.maximum_classification_cells = options
            .maximum_classification_cells
            .map(|limit| limit.saturating_sub(result.diagnostics.classification_cells));
        let candidate = solve_family_assignment(
            &geometry,
            assignment,
            &current_options,
            rng,
            &mut cost,
            &mut constraint,
            &mut cancellation,
            &mut cache.common_designs,
            prepared,
            &mut execution.optimizer,
            &mut execution.common_optimizer,
            reusable,
        )?;
        merge_diagnostics(&mut result.diagnostics, &candidate.diagnostics)?;
        if candidate.outcome == SearchOutcome::Feasible
            && result
                .best
                .as_ref()
                .is_none_or(|prior| candidate_cost(&candidate) < candidate_cost(prior))
        {
            result.best = Some(candidate.clone());
        }
        if let Some(candidates) = result.candidates.as_mut() {
            candidates.push(candidate.clone());
        }
        if reusable
            && candidate.outcome != SearchOutcome::SearchMiss
            && candidate.termination != FamilyTermination::Cancelled
        {
            cache
                .assignments
                .insert(assignment.clone(), (prepared_key, candidate.clone()));
        }
        if candidate.termination == FamilyTermination::Cancelled {
            result.termination = FamilyTermination::Cancelled;
        }
        Ok(Some(candidate))
    };
    match &options.assignment_search {
        FamilyAssignmentSearch::Exhaustive => {
            let stream: Box<dyn Iterator<Item = AssignmentScheme> + '_> = match assignments {
                Some(assignments) => Box::new(assignments.iter().cloned()),
                None => Box::new(AssignmentIter::new(variants, AssignmentOrder::ByGroups)),
            };
            for assignment in stream {
                if evaluate(&assignment, rng)?.is_none() {
                    break;
                }
                // Admission on the next item preserves Complete when the final item uses the exact cap.
            }
            result.traversal_complete = result.termination == FamilyTermination::Complete;
        }
        FamilyAssignmentSearch::Genetic(genetic) => {
            let mut population = Vec::new();
            for index in 0..genetic.population_size {
                let assignment = if index == 0 {
                    AssignmentScheme::canonicalize(&vec![0; variants])
                } else if index == 1 {
                    AssignmentScheme::canonicalize(&(0..variants).collect::<Vec<_>>())
                } else {
                    AssignmentScheme::canonicalize(
                        &(0..variants)
                            .map(|_| rng.random_range(0..variants))
                            .collect::<Vec<_>>(),
                    )
                };
                let Some(candidate) = evaluate(&assignment, rng)? else {
                    break;
                };
                population.push(candidate);
            }
            if population.len() == genetic.population_size {
                'generations: for _ in 0..genetic.maximum_generations {
                    population.sort_by(|a, b| {
                        candidate_cost(a)
                            .total_cmp(&candidate_cost(b))
                            .then_with(|| a.assignment.cmp(&b.assignment))
                    });
                    let mut next = vec![population[0].clone()];
                    while next.len() < genetic.population_size {
                        let tournament = |rng: &mut R| {
                            (0..genetic.tournament_size)
                                .map(|_| rng.random_range(0..population.len()))
                                .min_by(|&a, &b| {
                                    candidate_cost(&population[a])
                                        .total_cmp(&candidate_cost(&population[b]))
                                })
                                .expect("positive tournament size")
                        };
                        let first = tournament(rng);
                        let second = tournament(rng);
                        let mut labels = Vec::with_capacity(variants);
                        for position in 0..variants {
                            let mut label = if rng.random::<bool>() {
                                population[first].assignment.groups[position]
                            } else {
                                population[second].assignment.groups[position]
                            };
                            if rng.random::<f64>() < genetic.mutation_probability {
                                label = rng.random_range(0..variants);
                            }
                            labels.push(label);
                        }
                        let assignment = AssignmentScheme::canonicalize(&labels);
                        let Some(candidate) = evaluate(&assignment, rng)? else {
                            break 'generations;
                        };
                        next.push(candidate);
                    }
                    population = next;
                }
            }
        }
    }
    result.diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    merge_diagnostics(&mut cache.diagnostics, &result.diagnostics)?;
    cache.diagnostics.elapsed_seconds += result.diagnostics.elapsed_seconds;
    Ok(result)
}

/// Search each supplied component-sharing pattern, or lazily enumerate all nonempty patterns.
/// Reuse conclusive witnesses and certified empty subsets within this operation.
/// Keep search misses eligible. A complete traversal does not convert unresolved patterns into infeasible patterns.
pub fn validate_component_commonality<'a, R: Rng>(
    regions: &[&dyn CandidateRegion],
    patterns: Option<&[Vec<bool>]>,
    common_options: &CommonDesignOptions,
    options: &GroupingOptions,
    rng: &mut R,
    constraint: Option<&'a mut FamilyConstraint<'a>>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<CommonalityValidationResult> {
    common_options.validate()?;
    validate_regions(regions)?;
    if let Some(patterns) = patterns {
        validate_patterns(patterns, regions.len())?;
    }
    let started = Instant::now();
    let mut search = SubsetSearch {
        regions,
        common_options,
        options,
        rng,
        constraint,
        cache: BTreeMap::new(),
        cache_dependencies: None,
        diagnostics: FamilyDiagnostics::default(),
        termination: FamilyTermination::Complete,
    };
    let rows: Box<dyn Iterator<Item = Vec<bool>> + '_> = match patterns {
        Some(rows) => Box::new(rows.iter().cloned()),
        None => Box::new(CommonalityPatternIter::new(regions.len(), false)),
    };
    let mut entries = Vec::new();
    for pattern in rows {
        let members: Vec<usize> = pattern
            .iter()
            .enumerate()
            .filter_map(|(i, &active)| active.then_some(i))
            .collect();
        let Some(evidence) = search.evaluate(&members, &mut cancellation)? else {
            break;
        };
        entries.push(CommonalityEntry { pattern, evidence });
        if search.termination != FamilyTermination::Complete {
            break;
        }
    }
    search.diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(CommonalityValidationResult {
        entries,
        termination: search.termination,
        diagnostics: search.diagnostics,
    })
}
