//! Group product variants and optimize shared component designs.
//!
//! A product family has several product variants. Each variant has its own region of acceptable designs
//! for one component. Variants that share one component design must all accept that design.
//!
//! # Terms
//!
//! - An *assignment* ([`AssignmentScheme`]) is a set partition of the variants. Equal labels select
//!   variants that share one design. The labels are a canonical *restricted-growth string*: the first
//!   label is zero, and each later label opens at most one new group. One partition then has one label
//!   vector, so a memo or a search visits each partition once.
//! - A *commonality pattern* is a Boolean vector that selects one candidate group of variants.
//! - A *witness* is a finite design that passes the independent check of the section
//!   [Verification](#verification).
//! - A *search miss* ends a search without a witness and without a proof of emptiness. It proves
//!   nothing, so a superset of a missed subset stays eligible. [`SearchOutcome`] names the four results.
//!
//! The number of partitions grows as the Bell numbers ([`compute_bell_number`]), so complete traversals
//! are practical only for small families. Use the lazy iterators ([`AssignmentIter`],
//! [`CommonalityPatternIter`]) or a budgeted enumeration ([`enumerate_assignment_schemes`]) otherwise.
//! A budget counts *search states*: one search state is one partial assignment, counted when the
//! depth-first search enters it. A budget stop keeps the assignments found and reports the list as
//! incomplete. With allowed patterns ([`restricted_assignment_schemes`]), a partial group survives only
//! if an allowed pattern can extend it, so the search prunes whole subtrees without an allowed assignment.
//!
//! # Box geometry
//!
//! Box geometry is exact. The shared bounds of a group are the intersection of its boxes, and an empty
//! intersection proves that the group has no common design. In one dimension, the greedy interval cover
//! of [`group_intervals`] gives a certified minimum group count.
//!
//! # Common-design search
//!
//! General regions need a search for a design that every region of a group accepts
//! ([`find_common_design_with_execution`]). Every region has a finite declared product domain, and the
//! design must lie inside it. The search has three steps, from cheap to expensive:
//!
//! 1. Rank the known designs and the retained inside samples that pass the bounds, the signed region
//!    scores, and the linear rows. Test the physical constraint in rank order and keep the first passing row.
//! 2. Refine with a score search. The solver minimizes the membership-signed score under the physical
//!    residuals and optional membership guidance. Guidance never replaces the membership check.
//! 3. When no witness exists and every region is planar or a box, run the linear-program test
//!    ([`polyhedral_intersection_with_equalities`]). It gives a witness candidate or a checked
//!    certificate of emptiness. [`LinearProgramPlacement`] can move this test before step 2.
//!
//! The *membership-signed score* ranks candidates. Actual classifier membership fixes its sign: a design
//! that every region accepts gets a nonpositive score, and any other design a strictly positive score.
//! The *variant score* sets its magnitude: it combines the region scores of one design as requirement
//! deficits ([`component_cumulative_score_with_policy`]). No rule or callback can make a rejected design a
//! witness. The magnitude still changes continuously near a smooth region boundary, so a gradient-based
//! solver receives a direction toward the shared region.
//!
//! A local constrained method, such as sequential quadratic programming, can miss a disconnected feasible
//! set that a more expensive global search finds.
//!
//! # Verification
//!
//! A witness must pass an independent check, in this order: a finite design of the bound width, the
//! exact bounds, the hard linear rows, region membership, the nonlinear residuals, and a finite cost
//! ([`RejectionReason`]). An inequality residual `c` passes when `c <= tolerance`, and an equality
//! residual `h` when `|h| <= tolerance`. The hard linear rows `A x <= b` and `E x = e` use the same
//! tolerance, and a nonfinite linear residual rejects the design. Bounds and membership stay exact.
//! Solver scores and solver observations never select the returned design.
//!
//! The local solver needs finite rows. At the solver boundary, an inactive `-inf` inequality becomes
//! `-1`, and a rejecting `+inf` inequality becomes `+1`. The checks read the raw residuals, and an
//! infinite equality residual rejects the design.
//!
//! # Grouping
//!
//! Clique grouping ([`clique_compatible_groups`]) records each pair of variants as witnessed, unresolved,
//! or certified impossible. Pairwise feasibility does not prove that a larger group is feasible, so every
//! accepted group needs a verified joint witness. Unresolved pairs stay eligible. The clique methods
//! ([`CliqueSelectionMethod`]) differ in how they retry after a failed joint search. None certifies a
//! minimum cover.
//!
//! Each grouping or family call keeps a memo of conclusive subsets. A verified witness or a certified
//! emptiness is reused. A certified empty subset also rejects every superset, because a superset of an
//! empty intersection is empty. An infeasibility claim of a caller finder is not checked, so by default it
//! decides only its own subset ([`SearchOutcome::FinderInfeasible`]).
//!
//! Random grouping ([`random_compatible_groups`]) samples the proposal envelope and counts which regions
//! accept each row after the domain and physical filters. The pattern with the largest coverage wins.
//! Commonality validation ([`validate_component_commonality`]) grows subsets in increasing cardinality,
//! so certified failures prune their supersets before they are searched.
//!
//! # Family optimization
//!
//! [`optimize_product_family_with_execution`] visits canonical assignments: every assignment, the
//! built-in genetic heuristic, or a caller metaheuristic ([`FamilyAssignmentSearch`]). For
//! each requested assignment, the group searches give the admissible bounds and starts. One bounded
//! continuous solve then minimizes the family cost of the *packed design*: one block of component
//! coordinates per group, in group-label order. The packed width depends on the assignment, so the
//! linear rows of the packed design are given per assignment ([`PreparedFamilyAssignment`]).
//!
//! A certified infeasible or finder-infeasible group skips the cost solve. Only a verified finite-cost design can become the
//! best candidate. The evaluation budget counts requested entries, memo answers included, so it admits a
//! fixed prefix of the traversal. A complete traversal does not prove a continuous global optimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, score_deficits};
use designopt_regions::CandidateRegion;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use rand::{Rng, RngCore};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// Canonical labels of a set partition, one label per product variant.
///
/// The first label is zero. Each later label is at most the previous maximum plus one.
///
/// # Examples
///
/// ```
/// use designopt_sso::family::AssignmentScheme;
///
/// let assignment = AssignmentScheme::canonicalize(&[7, 3, 7]);
/// assert_eq!(assignment.groups(), &[0, 1, 0]);
/// assert_eq!(assignment.memberships(), vec![vec![0, 2], vec![1]]);
/// assert!(AssignmentScheme::new(vec![1, 0]).is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct AssignmentScheme {
    groups: Vec<usize>,
}

impl AssignmentScheme {
    /// Take canonical labels and return their assignment.
    ///
    /// An empty vector describes the single partition of an empty variant set.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the labels are not a zero-based restricted-growth string.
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

    /// Relabel arbitrary identifiers in first-occurrence order and return the same partition.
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

/// Relabel group labels by first appearance and move the matching column blocks of companion matrices.
///
/// `labels` holds one group label per product variant; gapped labels are valid. Each companion matrix
/// in `arrays` holds equal-width column blocks, one block per distinct label, in ascending label order:
/// for `K` columns per label, the label of rank `j` (zero-based, ascending) owns the columns
/// `j K .. (j + 1) K`. Pass a one-dimensional companion as a one-row matrix. The function returns the
/// labels of [`AssignmentScheme::canonicalize`] and one matrix per companion, in input order and with the
/// input shape. Block `g` of a returned matrix is the input block of the label that becomes canonical
/// label `g`, so each group keeps its own values.
///
/// # Errors
///
/// `InvalidInput` when `labels` is empty, or when the column count of a companion is not a multiple of
/// the number of distinct labels.
///
/// # Examples
///
/// ```
/// use designopt_sso::family::canonicalize_assignment_with_arrays;
/// use ndarray::array;
///
/// // Label 5 owns columns 0 and 1; label 9 owns columns 2 and 3.
/// let companion = array![[50.0, 51.0, 90.0, 91.0]];
/// let (assignment, arrays) =
///     canonicalize_assignment_with_arrays(&[9, 5, 9], &[companion.view()]).unwrap();
/// assert_eq!(assignment.groups(), &[0, 1, 0]);
/// assert_eq!(arrays[0], array![[90.0, 91.0, 50.0, 51.0]]);
/// ```
///
/// # Notes
///
/// A set partition does not depend on the names of its labels, so canonical relabeling permutes the
/// names. The companion blocks follow the label ranks, so the same permutation must move the blocks, or
/// a group would read the values of another group.
pub fn canonicalize_assignment_with_arrays(
    labels: &[usize],
    arrays: &[ArrayView2<'_, f64>],
) -> Result<(AssignmentScheme, Vec<Array2<f64>>)> {
    if labels.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "groups must be a nonempty label vector".into(),
        ));
    }
    // Entry g is the original label of canonical group g (the first-appearance order).
    let mut seen = BTreeSet::new();
    let original: Vec<usize> = labels
        .iter()
        .copied()
        .filter(|label| seen.insert(*label))
        .collect();
    let groups = original.len();
    // Entry g is the rank of that label among the distinct labels in ascending order: its block.
    // `seen` iterates in ascending order, so the position of a label in it is its rank.
    let ascending: Vec<usize> = seen.into_iter().collect();
    let ranks: Vec<usize> = original
        .iter()
        .map(|label| {
            ascending
                .binary_search(label)
                .expect("each original label is a distinct label")
        })
        .collect();
    let mut reordered = Vec::with_capacity(arrays.len());
    for array in arrays {
        if array.ncols() % groups != 0 {
            return Err(DesignOptError::InvalidInput(
                "grouped array columns must divide evenly by the group count".into(),
            ));
        }
        let width = array.ncols() / groups;
        let mut output = Array2::zeros(array.raw_dim());
        for (group, &rank) in ranks.iter().enumerate() {
            output
                .slice_axis_mut(Axis(1), Slice::from(group * width..(group + 1) * width))
                .assign(&array.slice_axis(Axis(1), Slice::from(rank * width..(rank + 1) * width)));
        }
        reordered.push(output);
    }
    Ok((AssignmentScheme::canonicalize(labels), reordered))
}

/// Repeatable ordering for lazy set-partition enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AssignmentOrder {
    /// Increase group count first, then increase canonical labels lexicographically.
    ByGroups,
    /// Increase canonical labels lexicographically without sorting group counts.
    RestrictedGrowth,
}

impl AssignmentOrder {
    /// Return the hyphenated name: `by-groups` or `restricted-growth`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ByGroups => "by-groups",
            Self::RestrictedGrowth => "restricted-growth",
        }
    }

    /// Parse a name of [`as_str`](Self::as_str) under the rule of [`designopt_core::choice_names`].
    /// Return `None` for an unsupported name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["by-groups", "restricted-growth"]) {
            Some("by-groups") => Some(Self::ByGroups),
            Some("restricted-growth") => Some(Self::RestrictedGrowth),
            _ => None,
        }
    }
}

/// Prefix tree of allowed Boolean group patterns.
///
/// Each node stands for one distinct prefix of at least one pattern; the root is the empty prefix.
/// A partial group of an assignment can still become an allowed pattern exactly when its membership
/// prefix is a node of this tree. One lookup walks the prefix once, instead of comparing it with every
/// pattern. The tree holds at most one node per pattern and prefix length.
#[derive(Debug, Clone)]
struct PatternPrefixes {
    /// Child node for a false and for a true entry, per node.
    children: Vec<[Option<usize>; 2]>,
    /// False when no pattern was inserted; then no prefix, not even the empty one, is allowed.
    any_pattern: bool,
}

impl PatternPrefixes {
    /// Build the tree of every prefix of every pattern.
    fn new(patterns: &[Vec<bool>]) -> Self {
        let mut children: Vec<[Option<usize>; 2]> = vec![[None, None]];
        for pattern in patterns {
            let mut node = 0;
            for &entry in pattern {
                node = match children[node][usize::from(entry)] {
                    Some(child) => child,
                    None => {
                        children.push([None, None]);
                        let child = children.len() - 1;
                        children[node][usize::from(entry)] = Some(child);
                        child
                    }
                };
            }
        }
        Self {
            children,
            any_pattern: !patterns.is_empty(),
        }
    }

    /// Return whether some pattern starts with this prefix.
    fn contains(&self, prefix: impl Iterator<Item = bool>) -> bool {
        if !self.any_pattern {
            return false;
        }
        let mut node = 0;
        for entry in prefix {
            match self.children[node][usize::from(entry)] {
                Some(child) => node = child,
                None => return false,
            }
        }
        true
    }
}

/// One depth-first search frame for canonical assignment generation.
#[derive(Debug, Clone)]
struct AssignmentFrame {
    position: usize,
    maximum: usize,
    candidate: usize,
}

/// Lazy iterator over canonical set partitions.
///
/// Memory grows with the variant count and the supplied patterns only. The first partition needs no
/// Bell-number calculation and no complete collection.
#[derive(Debug, Clone)]
pub struct AssignmentIter {
    labels: Vec<usize>,
    stack: Vec<AssignmentFrame>,
    order: AssignmentOrder,
    target_groups: usize,
    allowed: Option<PatternPrefixes>,
    empty_pending: bool,
}

impl AssignmentIter {
    /// Enumerate every partition of `n_variants` in the selected order.
    ///
    /// Zero variants give one empty assignment. A caller can stop after any prefix.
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

    /// Enumerate the partitions whose groups all occur as rows of `patterns`.
    ///
    /// An empty `patterns` admits no nonempty partition. The search prunes a partial group only when no
    /// allowed row can extend it without changing an assigned label.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when a row does not have `n_variants` entries or has no `true` entry.
    pub fn restricted(
        n_variants: usize,
        patterns: &[Vec<bool>],
        order: AssignmentOrder,
    ) -> Result<Self> {
        validate_patterns(patterns, n_variants)?;
        let mut iterator = Self::new(n_variants, order);
        iterator.allowed = Some(PatternPrefixes::new(patterns));
        Ok(iterator)
    }

    /// Check whether every prefix group can still become one supplied allowed pattern.
    /// Assigned variants cannot move groups. Unassigned variants remain available for extension.
    /// The rule: for each group, some allowed pattern has `pattern[i] == (labels[i] == group)` for
    /// every assigned position `i`. The prefix tree tests this with one walk per group.
    fn prefix_allowed(&self, position: usize, maximum: usize) -> bool {
        self.allowed.as_ref().is_none_or(|prefixes| {
            (0..=maximum).all(|group| {
                prefixes.contains((0..position).map(|index| self.labels[index] == group))
            })
        })
    }
}

impl Iterator for AssignmentIter {
    type Item = AssignmentScheme;

    /// Return the next canonical partition, or `None` after complete traversal.
    /// An iterative depth-first search avoids recursive stack growth.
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
                // A continuation frame (candidate above zero) has the same assigned prefix as the entry
                // frame that pushed it, and that entry passed this test, so only an entry needs it.
                if frame.candidate == 0 && !self.prefix_allowed(frame.position, frame.maximum) {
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

/// Bell number of one set size, with its final Stirling row and the complete Stirling table.
///
/// A Bell number `B(n)` counts every set partition of `n` labeled elements. A Stirling number of the
/// second kind `S(n, k)` counts the partitions into exactly `k` nonempty groups, so `B(n)` is the sum of
/// the final row. Every count is an exact integer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BellNumberResult {
    /// `B(n)`, the number of set partitions of `n` elements. `B(0) = 1`.
    pub number: u128,
    /// `S(n, 1), ..., S(n, n)`. For `n = 0`, the single entry `S(0, 0) = 1`.
    pub stirling_row: Vec<u128>,
    /// `n` rows of `n` entries: entry `(i, j)` is `S(i + 1, j + 1)` for `j <= i` and zero above the
    /// diagonal (zero-based `i` and `j`). For `n = 0`, the one-entry table `[[1]]`.
    pub stirling_table: Vec<Vec<u128>>,
}

/// Return the Bell number of `n_elements`, its final Stirling row, and the complete Stirling table.
///
/// `n_elements` is the number of labeled elements; zero is valid. The table holds `n^2` exact integers,
/// one row per level of the recurrence `S(m, k) = k S(m - 1, k) + S(m - 1, k - 1)`: element `m` joins one
/// of the `k` existing groups of a partition of the first `m - 1` elements, or it opens a new group.
/// `S(0, 0) = 1` starts the recurrence.
///
/// # Errors
///
/// `Numerical` when an exact count does not fit `u128`. The Bell number fits up to `n_elements = 42`.
/// The function never rounds a count.
///
/// # Examples
///
/// ```
/// use designopt_sso::family::compute_bell_number;
///
/// let result = compute_bell_number(4).unwrap();
/// assert_eq!(result.number, 15);
/// assert_eq!(result.stirling_row, vec![1, 7, 6, 1]);
/// assert_eq!(result.stirling_table[2], vec![1, 3, 1, 0]);
/// assert_eq!(compute_bell_number(0).unwrap().stirling_table, vec![vec![1]]);
/// ```
pub fn compute_bell_number(n_elements: usize) -> Result<BellNumberResult> {
    if n_elements == 0 {
        return Ok(BellNumberResult {
            number: 1,
            stirling_row: vec![1],
            stirling_table: vec![vec![1]],
        });
    }
    let rows = stirling_rows(n_elements)?;
    let stirling_row = rows.last().expect("one row per element").clone();
    let number = stirling_row.iter().try_fold(0_u128, |sum, &value| {
        sum.checked_add(value)
            .ok_or_else(|| DesignOptError::Numerical("Bell count exceeds u128".into()))
    })?;
    // The rows are built only after every count fits, so a too-large request allocates no padded table.
    let stirling_table = rows
        .into_iter()
        .map(|mut row| {
            row.resize(n_elements, 0);
            row
        })
        .collect();
    Ok(BellNumberResult {
        number,
        stirling_row,
        stirling_table,
    })
}

/// Return `S(m, 1), ..., S(m, m)` for `m = 1, ..., n_elements`, with checked `u128` arithmetic.
/// Row `m` has `m` entries. Zero elements give no row. An entry that does not fit `u128` is a
/// `Numerical` error.
fn stirling_rows(n_elements: usize) -> Result<Vec<Vec<u128>>> {
    // `row` holds S(m, 0), ..., S(m, m) of the current size m; S(0, 0) = 1 starts the recurrence.
    let mut row = vec![1_u128];
    // No capacity from `n_elements`: a count overflows within a few dozen rows, so a huge request
    // returns its error before it allocates more.
    let mut rows = Vec::new();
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
        rows.push(next[1..].to_vec());
        row = next;
    }
    Ok(rows)
}

/// Return `S(n, 1), ..., S(n, n)`, the number of partitions of `n_elements` into each group count.
///
/// This is the `stirling_row` of [`compute_bell_number`]. Zero elements give the single entry
/// `S(0, 0) = 1`. Three elements give `[1, 3, 1]`. The row needs no Bell number, so it stays available
/// for a set size whose Bell number exceeds `u128`.
///
/// # Errors
///
/// `Numerical` when an entry does not fit `u128`.
pub fn stirling_numbers(n_elements: usize) -> Result<Vec<u128>> {
    if n_elements == 0 {
        return Ok(vec![1]);
    }
    Ok(stirling_rows(n_elements)?
        .pop()
        .expect("one row per element"))
}

/// Return the Bell number, the count of all set partitions of `n_elements`.
///
/// This is the `number` of [`compute_bell_number`].
///
/// # Errors
///
/// `Numerical` when the exact integer does not fit `u128` (above `n_elements = 42`).
pub fn bell_number(n_elements: usize) -> Result<u128> {
    Ok(compute_bell_number(n_elements)?.number)
}

/// Collect every canonical partition, without a work limit.
///
/// Use [`AssignmentIter`] when only a prefix is needed. [`enumerate_assignment_schemes`] bounds the work
/// with a search-state budget and reports completion.
pub fn all_assignment_schemes(
    n_variants: usize,
    order: AssignmentOrder,
) -> Result<Vec<AssignmentScheme>> {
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

/// Lazy iterator over Boolean vectors with an exact number of `true` entries.
#[derive(Debug, Clone)]
pub struct BinaryVectorIter {
    n_elements: usize,
    combinations: Combinations,
}

impl BinaryVectorIter {
    /// Enumerate the vectors of length `n_elements` with `n_ones` true entries.
    ///
    /// The order is lexicographic in the indices of the true entries. `n_ones > n_elements` gives no
    /// vector, and `n_elements = n_ones = 0` gives one empty vector.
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

/// Lazy iterator over the nonempty commonality patterns of a variant set.
///
/// [`CommonalityPatternIter::with_order`] defines the two orders. Memory grows with the variant count
/// only, and no order has a machine-word bit limit.
#[derive(Debug, Clone)]
pub struct CommonalityPatternIter {
    n_variants: usize,
    minimum_members: usize,
    order: PatternTraversal,
}

/// Traversal state of one pattern order.
#[derive(Debug, Clone)]
enum PatternTraversal {
    /// Decreasing selected count: the current number of inactive entries and their combinations.
    SharedCount {
        inactive_count: usize,
        combinations: Combinations,
    },
    /// Boolean-product order: the next odometer row (last position fastest), or `None` after the last row.
    BooleanProduct { next: Option<Vec<bool>> },
}

impl CommonalityPatternIter {
    /// Enumerate every nonempty pattern by decreasing selected count.
    ///
    /// This is [`with_order`](Self::with_order)`(n_variants, exclude_singletons, true)`.
    pub fn new(n_variants: usize, exclude_singletons: bool) -> Self {
        Self::with_order(n_variants, exclude_singletons, true)
    }

    /// Enumerate every nonempty pattern of width `n_variants` in the sorted or the unsorted order.
    ///
    /// `exclude_singletons` omits the rows that select one variant; the all-false row is always omitted.
    /// The iterator yields `2^n - 1` rows, or `2^n - 1 - n` without singletons, and both orders hold the
    /// same rows.
    ///
    /// - `sort_by_shared_count = true`: rows come by decreasing number of selected variants. Within one
    ///   count, the false entries increase lexicographically.
    /// - `false`: Boolean-product order, which counts in binary with the first position as the most
    ///   significant bit. The last position changes fastest, and the first row selects only the last variant.
    ///
    /// For `n_variants = 3`, the unsorted rows are `001, 010, 011, 100, 101, 110, 111` and the sorted rows
    /// are `111, 011, 101, 110, 001, 010, 100` (`1` selects a variant).
    pub fn with_order(
        n_variants: usize,
        exclude_singletons: bool,
        sort_by_shared_count: bool,
    ) -> Self {
        Self {
            n_variants,
            minimum_members: if exclude_singletons { 2 } else { 1 },
            order: if sort_by_shared_count {
                PatternTraversal::SharedCount {
                    inactive_count: 0,
                    combinations: Combinations::new(n_variants, 0),
                }
            } else {
                PatternTraversal::BooleanProduct {
                    next: Some(vec![false; n_variants]),
                }
            },
        }
    }
}

impl Iterator for CommonalityPatternIter {
    type Item = Vec<bool>;

    /// Return the next pattern, or `None` after every requested row.
    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.order {
            PatternTraversal::SharedCount {
                inactive_count,
                combinations,
            } => loop {
                if *inactive_count > self.n_variants.saturating_sub(self.minimum_members)
                    || self.n_variants < self.minimum_members
                {
                    return None;
                }
                if let Some(inactive) = combinations.next() {
                    let mut pattern = vec![true; self.n_variants];
                    for index in inactive {
                        pattern[index] = false;
                    }
                    return Some(pattern);
                }
                *inactive_count += 1;
                *combinations = Combinations::new(self.n_variants, *inactive_count);
            },
            PatternTraversal::BooleanProduct { next } => loop {
                let pattern = next.take()?;
                // Add one in binary: clear the trailing true entries, then set the last false entry.
                // A row of only true entries has no successor.
                let mut successor = pattern.clone();
                if let Some(position) = successor.iter().rposition(|value| !value) {
                    successor[position] = true;
                    for value in &mut successor[position + 1..] {
                        *value = false;
                    }
                    *next = Some(successor);
                }
                if pattern.iter().filter(|value| **value).count() >= self.minimum_members {
                    return Some(pattern);
                }
            },
        }
    }
}

/// Collect all nonempty commonality patterns by decreasing selected count, without a work limit.
///
/// This is [`all_commonality_patterns_with_order`]`(n_variants, exclude_singletons, true)`.
pub fn all_commonality_patterns(
    n_variants: usize,
    exclude_singletons: bool,
) -> Result<Vec<Vec<bool>>> {
    all_commonality_patterns_with_order(n_variants, exclude_singletons, true)
}

/// Collect all nonempty commonality patterns in the sorted or the unsorted order, without a work limit.
///
/// The inputs, the rows, and the orders are those of [`CommonalityPatternIter::with_order`].
pub fn all_commonality_patterns_with_order(
    n_variants: usize,
    exclude_singletons: bool,
    sort_by_shared_count: bool,
) -> Result<Vec<Vec<bool>>> {
    Ok(
        CommonalityPatternIter::with_order(n_variants, exclude_singletons, sort_by_shared_count)
            .collect(),
    )
}

/// Add one selected member to each Boolean row, then remove duplicate rows.
///
/// The input rows are one level of a commonality frontier: one common width and one common cardinality
/// (number of `true` entries). The output holds every row that turns one `false` entry of an input row
/// into `true`, once each, in descending lexicographic order (first entry most significant). A row with
/// only `true` entries adds nothing, and zero rows give zero rows.
///
/// # Errors
///
/// `InvalidInput`, checked in this order: the rows have different widths, or different cardinalities.
/// Rows of different cardinality would mix two levels, so the output would not be one level.
pub fn increase_binary_cardinality(patterns: &[Vec<bool>]) -> Result<Vec<Vec<bool>>> {
    let width = patterns.first().map_or(0, Vec::len);
    if patterns.iter().any(|pattern| pattern.len() != width) {
        return Err(DesignOptError::InvalidInput(
            "binary vectors must have one common width".into(),
        ));
    }
    let selected = |pattern: &Vec<bool>| pattern.iter().filter(|value| **value).count();
    let cardinality = patterns.first().map_or(0, selected);
    if patterns
        .iter()
        .any(|pattern| selected(pattern) != cardinality)
    {
        return Err(DesignOptError::InvalidInput(
            "binary vectors must have one common cardinality".into(),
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
    Ok(output.into_iter().rev().collect())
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

/// Why a family operation or a continuous search stopped.
///
/// Completion describes the work done, not global optimality. [`FamilyStopReason`] is the coarser
/// vocabulary of the discrete operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FamilyTermination {
    /// The requested schedule ended, or a caller algorithm returned normally.
    /// This does not certify numerical convergence or optimality.
    Complete,
    /// The explicit assignment limit prevented more work.
    AssignmentLimit,
    /// The explicit pattern-query limit prevented more work.
    PatternLimit,
    /// The explicit common-design search limit prevented another search.
    CommonDesignLimit,
    /// The explicit candidate-evaluation limit prevented another evaluation.
    EvaluationLimit,
    /// A caller predicate requested termination before more work.
    Cancelled,
    /// A requested verified witness was found before the full search schedule ended.
    WitnessFound,
    /// Random grouping found no accepted sample in a remaining region within its attempts.
    SamplingExhausted,
}

/// Actual work of one family operation, counted also when no history is kept.
///
/// `search_misses`, `pooled_rows`, `pooled_member_rows`, and `linear_program_reuses` read back as zero
/// from a saved record without them.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FamilyDiagnostics {
    /// Processed assignments, including assignments with an infeasible group.
    pub assignment_evaluations: usize,
    /// Subset queries, including cache hits, or sampled pattern-selection batches in random grouping.
    pub pattern_checks: usize,
    /// Started common-design searches, excluding cache hits and exact subset pruning.
    pub common_design_searches: usize,
    /// Common-design searches of this call that ended as a search miss, also when a cancellation stopped
    /// them without a witness. `common_design_searches` minus `search_misses` is the number of
    /// conclusive searches. A reused miss (`reuse_search_misses`) is a cache hit and does not count again.
    #[serde(default)]
    pub search_misses: usize,
    /// Classified design-region pairs. A batch of `n` rows in `m` regions costs `n * m` cells.
    /// A reused classification of the same point or retained row costs no cell.
    pub classification_cells: usize,
    /// Candidate rows scored during common-design search, including every scored solver point.
    pub scored_rows: usize,
    /// Rows that the retained-sample step of the common-design search scores: the known designs plus the
    /// retained inside samples. Zero when the step scores nothing: no regions, disjoint bounds, an empty
    /// pool, or cancellation.
    #[serde(default)]
    pub pooled_rows: usize,
    /// Pooled rows that are candidates of the physical check: inside the exact common bounds, with a
    /// membership-signed score of at most zero, and passing the hard linear rows of the options. Without
    /// a physical constraint, each of them is a verified witness. At most `pooled_rows`.
    #[serde(default)]
    pub pooled_member_rows: usize,
    /// Family objective callback calls.
    pub objective_evaluations: usize,
    /// User constraint callback calls.
    pub constraint_evaluations: usize,
    /// Reused subset or assignment answers within the current operation: conclusive answers, and
    /// search misses when `reuse_search_misses` is enabled. A reused miss counts here, not in `search_misses`.
    pub cache_hits: usize,
    /// Stored failed subsets that pruned a containing query: certified ones, and finder-infeasible ones with
    /// `trust_finder_infeasibility`.
    pub failed_superset_prunes: usize,
    /// Failed complete-group searches that caused clique backtracking.
    pub backtracking_steps: usize,
    /// Completed singleton fallback passes while several variants remained.
    pub singleton_fallbacks: usize,
    /// Retained conclusive subset and assignment records in this call.
    pub cache_entries: usize,
    /// Linear-program intersection tests of common-design searches.
    pub linear_program_tests: usize,
    /// Repeated searches of one subset in one call that reused its stored linear-program evidence
    /// instead of solving the same program again. These are not counted in `linear_program_tests`.
    #[serde(default)]
    pub linear_program_reuses: usize,
    /// Requested clique method, when applicable.
    pub requested_method: Option<CliqueSelectionMethod>,
    /// Resolved clique method. `None` means that no method applied, for example without regions.
    pub selected_method: Option<CliqueSelectionMethod>,
    /// Number of product variants of a clique grouping call. `None` for other operations.
    pub number_product_variants: Option<usize>,
    /// Number of accepted groups (component variants) of a clique grouping call. `None` for other operations.
    pub number_component_variants: Option<usize>,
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

/// Return the exact intersection of boxes of one common dimension, or `None` when it is empty.
///
/// The intersection is empty exactly when, in some coordinate, the largest lower bound exceeds the
/// smallest upper bound. Faces are inclusive, so touching boxes intersect in a box with a fixed coordinate.
///
/// # Errors
///
/// `InvalidInput` for an empty slice or boxes of different dimensions.
pub fn intersect_boxes(boxes: &[DesignBox]) -> Result<Option<DesignBox>> {
    validate_boxes(boxes)?;
    intersect_box_sequence(boxes.iter())
}

/// Intersect boxes of one already validated common dimension, in sequence order.
/// Return `None` exactly when a coordinate's maximum lower bound exceeds its minimum upper bound.
/// An empty sequence is an input error, as in `intersect_boxes`.
fn intersect_box_sequence<'a>(
    mut boxes: impl Iterator<Item = &'a DesignBox>,
) -> Result<Option<DesignBox>> {
    let Some(first) = boxes.next() else {
        return Err(DesignOptError::InvalidInput(
            "at least one product box is required".into(),
        ));
    };
    let mut lower = first.lower().clone();
    let mut upper = first.upper().clone();
    for bounds in boxes {
        for coordinate in 0..lower.len() {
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

/// Return the smallest axis-aligned box that contains every input box.
///
/// # Errors
///
/// `InvalidInput` for an empty slice or boxes of different dimensions.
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

/// A complete grouping of product boxes and the exact intersection of each group.
#[derive(Debug, Clone, Serialize)]
pub struct BoxGrouping {
    /// Group of each variant, in variant order.
    pub assignment: AssignmentScheme,
    /// Exact intersection of the projected boxes of each group, in canonical label order.
    pub shared_boxes: Vec<DesignBox>,
    /// True when the group count is a proven minimum: only for a one-dimensional component.
    pub minimum_group_count_certified: bool,
}

/// Group intervals with the fewest shared designs.
///
/// `intervals` holds one `[lower, upper]` pair per variant; an empty slice gives an empty grouping. The
/// greedy step selects the largest remaining lower endpoint and groups every interval that contains it.
/// The group count is a proven minimum: any point that stabs the interval of that endpoint can move to
/// the endpoint and still stab every remaining interval that it stabbed before.
///
/// # Errors
///
/// `InvalidInput` for a nonfinite or unordered pair.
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

/// Group product boxes greedily, independently for each component, and return one grouping per component.
///
/// A component is an ordered list of coordinates. `None` or an empty list makes each coordinate a
/// separate component; an empty `boxes` gives no grouping. Each greedy step visits the coordinates of the
/// component in the given order and keeps the boxes that contain the largest lower endpoint of the kept
/// boxes. The group count is a proven minimum for one-dimensional components only; for a larger component,
/// the coordinate order can change the result.
///
/// # Errors
///
/// `InvalidInput` for boxes of different dimensions, or for a component list that is empty, repeats a
/// coordinate, or names a coordinate out of range.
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

/// A tested commonality pattern and the exact intersection of its projected boxes.
#[derive(Debug, Clone, Serialize)]
pub struct BoxCommonalityEntry {
    /// One selected-member flag per variant.
    pub pattern: Vec<bool>,
    /// The intersection, or `None`, which certifies that the selected boxes share no design.
    pub intersection: Option<DesignBox>,
}

/// Tested commonality patterns of one component. An untested pattern is absent, never marked infeasible.
#[derive(Debug, Clone, Serialize)]
pub struct BoxCommonalityResult {
    /// Coordinates of the component, in its local order.
    pub coordinates: Vec<usize>,
    /// Every tested pattern, including the certified empty intersections.
    pub entries: Vec<BoxCommonalityEntry>,
    /// Why the traversal ended. Only `Complete` means that every requested pattern was tested.
    pub termination: FamilyTermination,
    /// Pattern count and elapsed wall time of this component.
    pub diagnostics: FamilyDiagnostics,
}

/// Test exact box commonality for each component, with an optional pattern budget for the whole call.
///
/// `component_indices` follows [`group_boxes`]. `patterns = None` enumerates every nonempty pattern
/// lazily. One tested pattern of one component costs one unit of `evaluation_budget`; a zero budget
/// tests nothing. `cancellation` runs before each pattern. After a stop, each later component returns no
/// entry and the same termination.
///
/// # Errors
///
/// `InvalidInput` for an empty `boxes`, boxes of different dimensions, an invalid component list, or a
/// pattern row of another width or without a `true` entry.
pub fn box_commonality(
    boxes: &[DesignBox],
    component_indices: Option<&[Vec<usize>]>,
    patterns: Option<&[Vec<bool>]>,
    evaluation_budget: Option<usize>,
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
            // Project each product box once per component, before the first tested pattern. A pattern
            // intersects the stored projections of its members in variant order, which gives the same
            // bounds as projecting them again.
            let mut projected: Option<Vec<DesignBox>> = None;
            for pattern in rows {
                if cancellation.as_mut().is_some_and(|callback| callback()) {
                    termination = FamilyTermination::Cancelled;
                    break;
                }
                if evaluation_budget.is_some_and(|limit| processed >= limit) {
                    termination = FamilyTermination::PatternLimit;
                    break;
                }
                if projected.is_none() {
                    projected = Some(
                        boxes
                            .iter()
                            .map(|bounds| project_box(bounds, coordinates))
                            .collect::<Result<Vec<_>>>()?,
                    );
                }
                let intersection = intersect_box_sequence(
                    projected
                        .as_ref()
                        .expect("projections exist after the first pattern")
                        .iter()
                        .zip(&pattern)
                        .filter(|(_, active)| **active)
                        .map(|(bounds, _)| bounds),
                )?;
                entries.push(BoxCommonalityEntry {
                    pattern,
                    intersection,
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

/// Return the exact group intersections of one assignment as one packed box, or `None` when a group is empty.
///
/// The packed box holds one block per group in canonical label order, and each block lists `coordinates`
/// in the given order.
///
/// # Errors
///
/// `InvalidInput` for an empty `boxes`, boxes of different dimensions, an invalid coordinate list, or an
/// assignment whose width differs from the box count.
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

/// Pack the pattern-row values of one assignment into one flat vector, in group-label order.
///
/// For each group of `assignment`, in canonical label order, the function finds the pattern row whose
/// true entries are exactly the group members, and it appends the matching row of `values`. A pattern row
/// is the indicator vector of one group, so a unique row identifies the values of a group. `patterns`
/// holds unique rows of the assignment width; an all-false row is valid and matches no group. `values`
/// has one row per pattern row, and the function copies its entries without interpretation. The result
/// has `groups * values.ncols()` entries.
///
/// # Errors
///
/// `InvalidInput`, checked in this order: a pattern row of another width, a repeated pattern row, a
/// `values` row count other than the pattern count, and a group without a matching pattern row.
///
/// # Examples
///
/// ```
/// use designopt_sso::family::{AssignmentScheme, vectors_for_assignment_scheme};
/// use ndarray::array;
///
/// let assignment = AssignmentScheme::new(vec![0, 0, 1]).unwrap();
/// let patterns = vec![vec![true, true, false], vec![false, false, true]];
/// let values = array![[10.0, 20.0], [30.0, 40.0]];
/// let packed = vectors_for_assignment_scheme(&assignment, &patterns, values.view()).unwrap();
/// assert_eq!(packed, array![10.0, 20.0, 30.0, 40.0]);
/// ```
pub fn vectors_for_assignment_scheme(
    assignment: &AssignmentScheme,
    patterns: &[Vec<bool>],
    values: ArrayView2<'_, f64>,
) -> Result<Array1<f64>> {
    check_assignment_width(patterns, assignment)?;
    let rows = pattern_rows(patterns)?;
    let inputs = [values];
    check_pattern_values(&inputs, patterns.len())?;
    Ok(pack_pattern_values(&rows, &inputs, assignment)?.remove(0))
}

/// Packed pattern-row values of the assignments of one component type.
#[derive(Debug, Clone, Serialize)]
pub struct AssignmentVectorization {
    /// Canonical assignments, in the order of `values_by_assignment`.
    pub assignments: Vec<AssignmentScheme>,
    /// `values_by_assignment[i][j]` is the packed vector of assignment `i` and value input `j`.
    /// Each inner list is empty when the call supplies no value input.
    pub values_by_assignment: Vec<Vec<Array1<f64>>>,
}

/// Pack several value inputs for the supplied or generated assignments of each component type.
///
/// Each value input (for example lower bounds, upper bounds, and starts) is packed per assignment as
/// [`vectors_for_assignment_scheme`] does, so all inputs share one group order.
///
/// - `n_variants[c]`: the variant count of component `c`. It is declared, because a component without a
///   pattern row has no row to give its width.
/// - `patterns_by_component[c]`: Boolean rows of width `n_variants[c]`. An all-false row matches no group.
/// - `values_by_input[j][c]`: the matrix of value input `j` for component `c`, with one row per pattern
///   row of `c`. An empty slice packs no vector.
/// - `assignments_by_component`: `None`, or one entry per component. `None`, a `None` entry, or an empty
///   list generates every assignment whose groups are all pattern rows, with
///   [`restricted_assignment_schemes`] in [`AssignmentOrder::ByGroups`] and without a work budget. The
///   number of such assignments can grow as the Bell numbers. To bound that work, run
///   [`restricted_assignment_schemes`] with a budget and pass its assignments.
///
/// The result has one [`AssignmentVectorization`] per component, in component order.
///
/// # Errors
///
/// `InvalidInput`, before any component work, when `n_variants`, `assignments_by_component`, or an entry
/// of `values_by_input` does not have one entry per component, or when a pattern row does not have its
/// declared width. Then, for each packed assignment, the errors of [`vectors_for_assignment_scheme`]; the
/// assignment width is compared with `n_variants[c]`. A component without an assignment checks neither
/// the uniqueness of its rows nor its value rows.
pub fn vectors_for_assignment_schemes(
    n_variants: &[usize],
    patterns_by_component: &[Vec<Vec<bool>>],
    values_by_input: &[Vec<ArrayView2<'_, f64>>],
    assignments_by_component: Option<&[Option<Vec<AssignmentScheme>>]>,
) -> Result<Vec<AssignmentVectorization>> {
    let components = patterns_by_component.len();
    if n_variants.len() != components {
        return Err(DesignOptError::InvalidInput(
            "variant counts must match component pattern collections".into(),
        ));
    }
    if assignments_by_component.is_some_and(|entries| entries.len() != components) {
        return Err(DesignOptError::InvalidInput(
            "assignment_schemes must contain one entry per component type".into(),
        ));
    }
    if values_by_input
        .iter()
        .any(|input| input.len() != components)
    {
        return Err(DesignOptError::InvalidInput(
            "pattern values must contain one matrix per component type".into(),
        ));
    }
    if n_variants
        .iter()
        .zip(patterns_by_component)
        .any(|(&width, patterns)| patterns.iter().any(|row| row.len() != width))
    {
        return Err(DesignOptError::InvalidInput(
            "patterns must have the declared variant width".into(),
        ));
    }
    let mut output = Vec::with_capacity(components);
    for (component, (&width, patterns)) in n_variants.iter().zip(patterns_by_component).enumerate()
    {
        let supplied = assignments_by_component
            .and_then(|entries| entries[component].as_ref())
            .filter(|assignments| !assignments.is_empty());
        let assignments = match supplied {
            Some(assignments) => assignments.clone(),
            None => restricted_assignment_schemes(
                &[width],
                std::slice::from_ref(patterns),
                AssignmentOrder::ByGroups,
                None,
            )?
            .schemes_by_component
            .remove(0),
        };
        let inputs: Vec<ArrayView2<'_, f64>> = values_by_input
            .iter()
            .map(|input| input[component])
            .collect();
        // The pattern lookup and the value check are the same for every assignment, so the first
        // assignment builds them. A component without an assignment checks neither.
        let mut rows = None;
        let mut values_by_assignment = Vec::with_capacity(assignments.len());
        for assignment in &assignments {
            // Every pattern row has the declared width, so the declared width also covers a
            // component without a pattern row, where a row check would see nothing.
            if assignment.groups.len() != width {
                return Err(DesignOptError::InvalidInput(
                    "patterns must be a binary matrix matching assignment width".into(),
                ));
            }
            if rows.is_none() {
                rows = Some(pattern_rows(patterns)?);
                check_pattern_values(&inputs, patterns.len())?;
            }
            values_by_assignment.push(pack_pattern_values(
                rows.as_ref()
                    .expect("the first assignment built the lookup"),
                &inputs,
                assignment,
            )?);
        }
        output.push(AssignmentVectorization {
            assignments,
            values_by_assignment,
        });
    }
    Ok(output)
}

/// Require that every pattern row has one entry per variant of `assignment`.
fn check_assignment_width(patterns: &[Vec<bool>], assignment: &AssignmentScheme) -> Result<()> {
    if patterns
        .iter()
        .any(|row| row.len() != assignment.groups.len())
    {
        return Err(DesignOptError::InvalidInput(
            "patterns must be a binary matrix matching assignment width".into(),
        ));
    }
    Ok(())
}

/// Return the row index of every pattern, keyed by the pattern, or an error for a repeated row.
fn pattern_rows(patterns: &[Vec<bool>]) -> Result<BTreeMap<&[bool], usize>> {
    let mut rows = BTreeMap::new();
    for (row, pattern) in patterns.iter().enumerate() {
        if rows.insert(pattern.as_slice(), row).is_some() {
            return Err(DesignOptError::InvalidInput(
                "patterns must be unique".into(),
            ));
        }
    }
    Ok(rows)
}

/// Require one value row per pattern row in every value input.
fn check_pattern_values(inputs: &[ArrayView2<'_, f64>], pattern_count: usize) -> Result<()> {
    if inputs.iter().any(|values| values.nrows() != pattern_count) {
        return Err(DesignOptError::InvalidInput(
            "pattern values must have one matrix row per pattern".into(),
        ));
    }
    Ok(())
}

/// Concatenate the value rows of the groups of `assignment`, in group-label order, for every value input.
/// Without a value input, return no vector and look up no membership.
fn pack_pattern_values(
    rows: &BTreeMap<&[bool], usize>,
    inputs: &[ArrayView2<'_, f64>],
    assignment: &AssignmentScheme,
) -> Result<Vec<Array1<f64>>> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let mut membership = vec![false; assignment.groups.len()];
    let mut selected = Vec::with_capacity(assignment.number_of_groups());
    for group in 0..assignment.number_of_groups() {
        for (member, &label) in membership.iter_mut().zip(&assignment.groups) {
            *member = label == group;
        }
        let row = rows.get(membership.as_slice()).ok_or_else(|| {
            DesignOptError::InvalidInput(
                "assignment membership is absent from the supplied patterns".into(),
            )
        })?;
        selected.push(*row);
    }
    Ok(inputs
        .iter()
        .map(|values| {
            selected
                .iter()
                .flat_map(|&row| values.row(row).into_iter().copied())
                .collect()
        })
        .collect())
}

/// Evidence status of a common-design search or an assignment solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SearchOutcome {
    /// A finite design passed every check of the section [Verification](crate::family#verification).
    Feasible,
    /// A proof of the library shows that no common design exists: an empty exact box intersection, a
    /// checked linear-program certificate, or a certified infeasible subset. Every superset is
    /// infeasible too, so the family searches prune it.
    CertifiedInfeasible,
    /// A caller finder ([`CommonDesignFinder`]) claimed that no common design exists, or a trusted claim
    /// pruned the group. The family searches cannot check the claim, so they relabel a finder
    /// `CertifiedInfeasible` answer to this outcome. It is the conclusive answer of its exact subset: an
    /// assignment with that group gets no cost, and the finder is not called again for the subset. Other
    /// subsets use it only with `trust_finder_infeasibility` ([`GroupingOptions`],
    /// [`FamilyOptimizationOptions`]); without it, they treat the claim as a search miss. The built-in
    /// search never returns it.
    FinderInfeasible,
    /// The finite search found no verified design. This proves nothing, so supersets stay eligible.
    SearchMiss,
}

/// Built-in continuous search method. Every method is a finite heuristic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ContinuousSearchMethod {
    /// One local sequential quadratic programming solve on the raw residuals of a family subproblem.
    /// [`search_bounded`] has no residuals, so it returns an input error when a search step would run.
    SequentialQuadraticProgramming,
    /// Differential evolution (DE/rand/1/bin): random difference mutation and binomial crossover.
    DifferentialEvolution,
    /// Coordinate polling with shrinking steps relative to the box widths. It can miss disconnected
    /// feasible sets and nonlocal improvements.
    CoordinatePoll,
}

/// Controls of a built-in continuous search on a finite box.
///
/// The defaults of this type select differential evolution for a direct [`search_bounded`] call. The
/// family options ([`CommonDesignOptions`], [`FamilyOptimizationOptions`]) select sequential quadratic
/// programming instead.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContinuousSearchOptions {
    /// Search method. Default: [`ContinuousSearchMethod::DifferentialEvolution`].
    pub method: ContinuousSearchMethod,
    /// Maximum complete generations (differential evolution) or polls (coordinate polling). Zero runs
    /// only the starts. Default: `100`.
    pub maximum_iterations: usize,
    /// Maximum evaluated candidate rows, including the known designs and the midpoint start. `None` sets
    /// no limit. Default: `None`.
    pub maximum_evaluations: Option<usize>,
    /// Differential-evolution population members per free coordinate, at least 1. The population has at
    /// least four members. Default: `15`.
    pub population_per_dimension: usize,
    /// Differential-evolution difference scale, in `(0, 2]`. Default: `0.8`.
    pub mutation_factor: f64,
    /// Probability in `[0, 1]` that a coordinate takes the mutant value. One random free coordinate always
    /// takes it. Default: `0.7`.
    pub crossover_probability: f64,
    /// Initial coordinate-poll step, as a fraction in `(0, 1]` of each box width. Default: `0.25`.
    pub initial_step: f64,
    /// Coordinate-poll step below which the search stops, as a fraction in `(0, initial_step]` of each
    /// box width. Default: `1e-8`.
    pub minimum_step: f64,
    /// Coordinate-poll step multiplier after a poll without improvement, in `(0, 1)`. Default: `0.5`.
    pub step_contraction: f64,
    /// Stop at the first verified feasible row instead of improving its cost. Faster, but the returned
    /// design is the first witness, not the best one found. Default: `false`.
    pub stop_when_feasible: bool,
    /// Keep every evaluated trial, infeasible ones included, in
    /// [`ContinuousSearchResult::history`]. Default: `false`.
    pub retain_history: bool,
}

impl Default for ContinuousSearchOptions {
    /// Return the defaults stated on each field.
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
    /// Check the domains of the controls. Zero iterations or evaluations are valid and run no search step.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when a control is outside the domain stated on its field.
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

/// One evaluated continuous-search trial.
#[derive(Debug, Clone, Serialize)]
pub struct FamilyTrial {
    /// Finite candidate design, in local coordinate order.
    pub design: Array1<f64>,
    /// Ranking cost. Positive infinity marks an unavailable or rejected cost.
    pub objective: f64,
    /// True only when every membership and constraint check passed.
    pub feasible: bool,
    /// Nonnegative aggregate violation that ranks infeasible trials. Zero alone does not establish
    /// membership.
    pub violation: f64,
    /// Raw inequality residuals. Empty for a trial of [`search_bounded`], whose callback returns none.
    pub inequality: Vec<f64>,
    /// Raw equality residuals, before absolute values and tolerance. Empty for [`search_bounded`].
    pub equality: Vec<f64>,
}

/// Result of a continuous search. Feasible trials and the best proposal are kept apart.
#[derive(Debug, Clone, Serialize)]
pub struct ContinuousSearchResult {
    /// Lowest-cost verified feasible trial, if any.
    pub best: Option<FamilyTrial>,
    /// Best trial of any kind, useful when no feasible design was found. A feasible trial ranks before an
    /// infeasible one. Feasible trials rank by cost, and infeasible trials by violation, then cost.
    pub best_proposal: Option<FamilyTrial>,
    /// Evaluated candidate rows.
    pub evaluations: usize,
    /// Completed generations or polls. A partial generation does not count.
    pub iterations: usize,
    /// Why the search stopped. `Complete` does not certify a global optimum.
    pub termination: FamilyTermination,
    /// Every evaluated trial in evaluation order, when `retain_history` is set.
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
        inequality: Vec::new(),
        equality: Vec::new(),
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

/// Search a finite box with a built-in heuristic and a caller-owned random generator.
///
/// The search evaluates the finite in-box `known_designs` first, then the box midpoint (unless it is a
/// known design), then the method of `options`. `evaluator` returns `(cost, feasible, violation)` for one
/// design. A feasible trial ranks before an infeasible one, so an unverified proposal never replaces a
/// verified incumbent. `cancellation` runs before each evaluation.
///
/// # Errors
///
/// - `InvalidInput` for invalid options, a known design outside the box or of another width, or a
///   population size overflow.
/// - `InvalidInput` for the method [`ContinuousSearchMethod::SequentialQuadraticProgramming`], before
///   any evaluation. This function has no raw residual channels; the high-level family subproblems run
///   that method.
/// - `Evaluation` when the evaluator returns a NaN value, a negative violation, or a feasible trial
///   without a finite cost and a zero violation. Evaluator errors propagate.
pub fn search_bounded<R: Rng>(
    bounds: &DesignBox,
    known_designs: &[Array1<f64>],
    options: &ContinuousSearchOptions,
    rng: &mut R,
    mut evaluator: impl FnMut(&Array1<f64>) -> Result<(f64, bool, f64)>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<ContinuousSearchResult> {
    options.validate()?;
    if options.method == ContinuousSearchMethod::SequentialQuadraticProgramming {
        return Err(DesignOptError::InvalidInput("sequential quadratic programming requires the raw residual channels of a high-level family subproblem".into()));
    }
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
        ContinuousSearchMethod::SequentialQuadraticProgramming => {
            unreachable!("search_bounded rejects this method at entry")
        }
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

/// Raw inequality and equality residuals of one family design.
///
/// An inequality residual `c` passes when `c <= tolerance`; `-inf` marks an inactive row, and `+inf`
/// rejects the design. An equality residual `h` passes when `|h| <= tolerance`; an infinite value rejects
/// the design. NaN is an evaluation error in both vectors.
#[derive(Debug, Clone, Default)]
pub struct FamilyConstraints {
    /// Inequality residuals. Signed infinities are valid; NaN is not.
    pub inequalities: Vec<f64>,
    /// Equality residuals. Infinities are valid and reject the design; NaN is not.
    pub equalities: Vec<f64>,
}

/// Internal residual callback on a finite local or packed subproblem vector.
pub(super) type SubproblemResidualFunction<'a> =
    dyn FnMut(ArrayView1<'_, f64>) -> Result<FamilyConstraints> + 'a;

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

/// Map a detailed termination to the coarser `FamilyStopReason`.
fn stop_reason(termination: FamilyTermination) -> FamilyStopReason {
    match termination {
        FamilyTermination::Complete | FamilyTermination::WitnessFound => {
            FamilyStopReason::Completed
        }
        FamilyTermination::Cancelled => FamilyStopReason::Cancelled,
        FamilyTermination::SamplingExhausted => FamilyStopReason::SamplingExhausted,
        _ => FamilyStopReason::EvaluationBudget,
    }
}

/// Add actual work and discrete decision counts without changing either algorithm's history policy.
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
    add_count(&mut total.search_misses, current.search_misses)?;
    add_count(
        &mut total.classification_cells,
        current.classification_cells,
    )?;
    add_count(&mut total.scored_rows, current.scored_rows)?;
    add_count(&mut total.pooled_rows, current.pooled_rows)?;
    add_count(&mut total.pooled_member_rows, current.pooled_member_rows)?;
    add_count(
        &mut total.objective_evaluations,
        current.objective_evaluations,
    )?;
    add_count(
        &mut total.constraint_evaluations,
        current.constraint_evaluations,
    )?;
    add_count(&mut total.cache_hits, current.cache_hits)?;
    add_count(
        &mut total.failed_superset_prunes,
        current.failed_superset_prunes,
    )?;
    add_count(&mut total.backtracking_steps, current.backtracking_steps)?;
    add_count(&mut total.singleton_fallbacks, current.singleton_fallbacks)?;
    add_count(
        &mut total.linear_program_tests,
        current.linear_program_tests,
    )?;
    add_count(
        &mut total.linear_program_reuses,
        current.linear_program_reuses,
    )?;
    Ok(())
}

mod common;
mod enumeration;
mod grouping;
mod optimization;
mod polyhedral;
mod verification;

pub use common::*;
pub use enumeration::*;
pub use grouping::*;
pub use optimization::*;
pub use polyhedral::*;
pub use verification::*;
