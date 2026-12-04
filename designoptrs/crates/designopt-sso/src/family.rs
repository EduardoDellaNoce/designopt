//! Group product variants and optimize shared component designs in native Rust.
//!
//! An assignment is a set partition. Equal labels select variants that share one design.
//! A commonality pattern is a Boolean vector that selects one possible group.
//! Exact box intersections can prove emptiness. A finite search miss cannot prove emptiness.
//!
//! `AssignmentScheme` holds canonical restricted-growth labels: the first label is zero, and each later
//! label opens at most one new group. One partition then has one label vector, so a memo or a search
//! visits each partition once. The number of partitions grows as the Bell numbers, so complete
//! traversals are practical only for small families. Use the lazy iterators or a budgeted enumeration otherwise.
//!
//! Box geometry is exact: the shared bounds of a group are the intersection of its boxes, and in one
//! dimension the greedy interval cover gives a certified minimum group count. General regions need a
//! search for a common design (`common`). Every search result is `Feasible` (a verified witness),
//! `CertifiedInfeasible` (a proof of emptiness), or a search miss, which proves nothing.
//!
//! Every region has a finite declared product domain, and family designs must lie inside it.
//! Actual classifier membership fixes the sign of a region score: accepted rows are nonpositive and
//! rejected rows strictly positive. The variant score combines the region scores of one design as
//! requirement deficits to rank candidates. No rule or callback can make a rejected row a witness.
//! Every returned design passes an independent check (`verification`).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, score_deficits};
use designopt_regions::CandidateRegion;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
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

/// Relabel group labels by first appearance and move the matching column blocks of companion matrices.
///
/// Behavior: `labels` holds one group label per product variant. The function returns the canonical
/// first-appearance labels of [`AssignmentScheme::canonicalize`]. Each companion matrix in `arrays` holds
/// equal-width column blocks, one block per distinct label, in ascending order of the distinct labels:
/// for `N` distinct labels and `K` columns per label, the label of rank `j` (zero-based, ascending) owns
/// the columns `j K .. (j + 1) K`. Gapped labels are valid, and a large label needs no large array.
/// The returned matrix keeps every row. Its block `g` is the input block of the label that becomes
/// canonical label `g`, so each group keeps its own values. Labels `[2, 0, 2, 1]` with the companion
/// `[[0, 1, 10, 11, 20, 21]]` give `[0, 1, 0, 2]` and `[[20, 21, 0, 1, 10, 11]]`. Labels `[9, 5, 9]` with
/// `[[50, 51, 90, 91]]` (label 5 owns columns 0 and 1, label 9 owns columns 2 and 3) give `[0, 1, 0]` and
/// `[[90, 91, 50, 51]]`. Labels `0..k` give the same blocks as a label-indexed layout, because their rank
/// equals their value.
///
/// Inputs: `labels`, a nonempty vector of nonnegative labels; `arrays`, zero or more matrices whose
/// column count is a multiple of the number `k` of distinct labels. Pass a one-dimensional companion
/// as a one-row matrix.
/// Output: the canonical assignment and one reordered matrix per companion, in input order, with the
/// input shapes.
/// Errors (`InvalidInput`): `"groups must be a nonempty label vector"` and
/// `"grouped array columns must divide evenly by the group count"`.
///
/// Theory: a set partition does not depend on the names of its labels. Canonical relabeling is a
/// permutation of the label names. The companion blocks are indexed by the label ranks, so the same
/// permutation must move the blocks, or a group would read the values of another group. The output
/// is therefore a block permutation of the columns of each companion.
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
    /// Return the hyphenated name that DesignOptPy also uses: `by-groups` or `restricted-growth`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ByGroups => "by-groups",
            Self::RestrictedGrowth => "restricted-growth",
        }
    }

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return None for an unsupported name.
    /// Accept `by-groups` and `restricted-growth`.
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

/// Lazy canonical partitions with memory proportional to variant count and supplied restrictions.
/// No Bell-number calculation or complete collection is required before the first result.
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
/// Inputs: `n_elements`, the number of labeled elements; zero is valid.
/// Output: a [`BellNumberResult`]. For four elements, the row is `[1, 7, 6, 1]`, the number is 15, and
/// the table rows are `[1, 0, 0, 0]`, `[1, 1, 0, 0]`, `[1, 3, 1, 0]`, and `[1, 7, 6, 1]`. Zero elements
/// give the number 1, the row `[1]`, and the table `[[1]]`.
/// Errors: `Numerical` when an exact count does not fit `u128`. The Bell number fits up to
/// `n_elements = 42`. The function never rounds a count.
///
/// Theory: the recurrence `S(m, k) = k S(m - 1, k) + S(m - 1, k - 1)` adds element `m` to a partition of
/// the first `m - 1` elements. The element joins one of the `k` existing groups, or it opens a new group.
/// `S(0, 0) = 1` starts the recurrence. Each table row is one level of this dynamic program, so a reader
/// can inspect every level. The table holds `n^2` integers.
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
/// `S(0, 0) = 1`. Three elements give `[1, 3, 1]`.
/// Errors: `Numerical` when an entry does not fit `u128`. The row needs no Bell number, so it stays
/// available for a set size whose Bell number exceeds `u128`.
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
/// This is the `number` of [`compute_bell_number`]. Checked `u128` arithmetic returns a `Numerical` error
/// when the exact integer is not representable (above `n_elements = 42`).
pub fn bell_number(n_elements: usize) -> Result<u128> {
    Ok(compute_bell_number(n_elements)?.number)
}

/// Collect every canonical partition without an item-count cap.
/// Use AssignmentIter when only a prefix is needed. Allocation failure is not a work-budget result.
/// `enumerate_assignment_schemes` bounds the work with a search-state budget and reports completion.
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

/// Lazy nonempty sharing patterns, by default ordered by decreasing selected-member count.
/// Within a count, false entries increase lexicographically as in Boolean-product order.
/// [`CommonalityPatternIter::with_order`] also offers the unsorted Boolean-product order.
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
    /// Enumerate every nonempty subset by decreasing selected count. Optionally omit one-variant subsets.
    /// Memory grows with n_variants. No power-of-two allocation or bit-width limit is required.
    /// This is `with_order(n_variants, exclude_singletons, true)`.
    pub fn new(n_variants: usize, exclude_singletons: bool) -> Self {
        Self::with_order(n_variants, exclude_singletons, true)
    }

    /// Enumerate every nonempty subset in the sorted or the unsorted order.
    ///
    /// Inputs: `n_variants`, the pattern width; `exclude_singletons`, which omits the rows that select
    /// one variant; `sort_by_shared_count`, which selects the order. The all-false row is always omitted.
    ///
    /// With `sort_by_shared_count = true` (the order of [`CommonalityPatternIter::new`]), rows come by
    /// decreasing number of selected variants. Within one count, false entries increase lexicographically,
    /// as in Boolean-product order. With `false`, rows come in Boolean-product order: the order of
    /// counting in binary with the first position as the most significant bit, so the last position
    /// changes fastest and the first row selects only the last variant. For `n_variants = 3`, the
    /// unsorted rows are `001, 010, 011, 100, 101, 110, 111` and the sorted rows are
    /// `111, 011, 101, 110, 001, 010, 100` (`1` selects a variant). DesignOptPy uses the same two orders.
    ///
    /// Output: an iterator of `2^n - 1` rows (`2^n - 1 - n` without singletons). Both orders hold the
    /// same rows. The unsorted iterator steps an odometer over one Boolean row, so neither order has a
    /// machine-word bit limit, and each keeps memory proportional to `n_variants`.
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

/// Collect all nonempty commonality patterns, sorted by decreasing selected count, without an item-count cap.
/// Singleton exclusion removes one-member rows. The lazy iterator avoids a machine-word bit-mask limit.
/// This is `all_commonality_patterns_with_order(n_variants, exclude_singletons, true)`.
pub fn all_commonality_patterns(
    n_variants: usize,
    exclude_singletons: bool,
) -> Result<Vec<Vec<bool>>> {
    all_commonality_patterns_with_order(n_variants, exclude_singletons, true)
}

/// Collect all nonempty commonality patterns in the sorted or the unsorted order, without an item-count cap.
///
/// Inputs and order: as [`CommonalityPatternIter::with_order`]. `sort_by_shared_count = false` gives
/// Boolean-product order, in which the last position changes fastest and the first row selects only the
/// last variant (`n_variants = 3`: `001, 010, 011, 100, 101, 110, 111`). `true` gives decreasing selected
/// count; within one count, false entries increase lexicographically.
/// Output: `2^n - 1` rows, or `2^n - 1 - n` without singletons. Allocation failure is not a work-budget result.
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
/// Input rows have one common width and one common cardinality (number of `true` entries): the rows of one level
/// of a commonality frontier. Zero rows give zero rows. Output: every row that turns one `false` entry of an input row
/// into `true`, once each, in descending lexicographic Boolean order (first entry most significant), as in
/// DesignOptPy. A budget stop then tests the same patterns in both implementations. A row with only `true` entries
/// adds nothing.
///
/// Errors (`InvalidInput`), checked in this order: `"binary vectors must have one common width"` and
/// `"binary vectors must have one common cardinality"`. Rows of different cardinality would mix two levels, so the
/// output would not be one level. DesignOptPy rejects them too.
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

/// Logical termination of a family operation. Completion describes work, not global optimality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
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
    /// The explicit candidate-evaluation limit prevented another evaluation.
    EvaluationLimit,
    /// A caller predicate requested termination before more work.
    Cancelled,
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
    /// Common-design searches of this call that ended as a search miss: neither a verified witness nor a
    /// proof of infeasibility. Counted with `common_design_searches`. A reused miss (`reuse_search_misses`)
    /// is a cache hit and does not count again. A search that a cancellation stopped without a witness
    /// counts here too, because it decided nothing. Each search of the call ends as a verified witness, a
    /// proof of infeasibility, or a search miss, so `common_design_searches` minus `search_misses` is the
    /// number of conclusive searches. DesignOptPy `SearchDiagnostics.search_misses` has the same meaning.
    /// Saved records without this field read back with the default 0.
    #[serde(default)]
    pub search_misses: usize,
    /// Classified design-region pairs. A batch of n rows in m regions costs n*m cells.
    /// A reused classification of the same point or retained row costs no cell.
    pub classification_cells: usize,
    /// Candidate rows scored during common-design search.
    pub scored_rows: usize,
    /// Rows that the retained-sample step of the common-design search scores: the known designs plus the
    /// retained inside samples. Only that step counts here; `scored_rows` also counts every scored solver
    /// point. Zero when the step scores nothing: no regions, disjoint bounds, an empty pool, or cancellation.
    #[serde(default)]
    pub pooled_rows: usize,
    /// Pooled rows inside the exact common bounds whose membership-signed score is at most zero and that pass
    /// the hard linear rows of the options (`CommonDesignOptions::linear_inequalities` and
    /// `linear_equalities`, when set), counted before the physical check. They are the candidates of that
    /// check, and without a physical constraint each of them is a verified witness. With the default score
    /// this means that every region accepts the row; a custom score must also be at most zero. Without
    /// linear rows the count is unchanged. At most `pooled_rows`.
    #[serde(default)]
    pub pooled_member_rows: usize,
    /// Family objective callback calls.
    pub objective_evaluations: usize,
    /// User constraint callback calls.
    pub constraint_evaluations: usize,
    /// Reused subset or assignment answers within the current operation: conclusive answers, and
    /// search misses when `reuse_search_misses` is enabled. A reused miss counts here, not in `search_misses`.
    pub cache_hits: usize,
    /// Certified failed subsets that pruned a containing query.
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
    /// Product and selected component variant counts, when applicable.
    pub number_product_variants: Option<usize>,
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

/// Exact intersection of nonempty finite boxes with one common dimension.
/// Return `None` exactly when a coordinate's maximum lower bound exceeds its minimum upper bound.
/// Inclusive faces retain touching and fixed-coordinate intersections.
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

/// Pack the pattern-row values of one assignment into one flat vector, in group-label order.
///
/// Behavior: for each group of `assignment`, in canonical label order, the function finds the pattern
/// row whose true entries are exactly the group members. It concatenates the matching rows of `values`.
/// The result has one block per group, so each shared design reads the values of its own group.
/// Patterns `[[1, 1, 0], [0, 0, 1]]`, assignment `[0, 0, 1]`, and values `[[10, 20], [30, 40]]` give
/// `[10, 20, 30, 40]`.
///
/// Inputs: `assignment`, the canonical labels of `n` variants; `patterns`, unique Boolean rows of
/// width `n`. An all-false row is valid and matches no group. `values` has one row per pattern row and
/// any finite or nonfinite entries; the function copies them without interpretation.
/// Output: a vector of `groups * values.ncols()` entries.
/// Errors (`InvalidInput`), checked in this order: `"patterns must be a binary matrix matching assignment width"`,
/// `"patterns must be unique"`, `"pattern values must have one matrix row per pattern"`, and
/// `"assignment membership is absent from the supplied patterns"`.
///
/// Theory: a group of an assignment is a set of variants, and a pattern row is the indicator vector of
/// one such set. Equal sets have equal indicator vectors, so a unique row identifies the values of a
/// group without ambiguity. A duplicate row would give two candidate value rows for one group.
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

/// Pack the pattern values of several value inputs for the supplied or generated assignments of each component type.
///
/// Behavior: for component `c`, the function takes the supplied assignments, or generates every
/// assignment whose groups all equal pattern rows. It then packs each value input for each assignment
/// as [`vectors_for_assignment_scheme`] does. Several value inputs (for example lower bounds, upper
/// bounds, and starts) are packed with the same group order.
///
/// Inputs:
/// - `n_variants[c]`: the variant count of component `c`. Rust pattern rows cannot carry a width when a
///   component has no row, so the width is declared, as for [`restricted_assignment_schemes`].
/// - `patterns_by_component[c]`: Boolean rows of width `n_variants[c]`. An all-false row is valid and
///   matches no group.
/// - `values_by_input[j][c]`: the matrix of value input `j` for component `c`, with one row per pattern
///   row of `c`. An empty slice packs no vector.
/// - `assignments_by_component`: `None`, or one entry per component. `None`, a `None` entry, or an empty
///   list generates the assignments of that component with the complete restricted enumeration
///   `restricted_assignment_schemes(.., AssignmentOrder::ByGroups, None)`, without a work budget.
///
/// Output: one [`AssignmentVectorization`] per component, in component order.
///
/// Errors (`InvalidInput`): `"variant counts must match component pattern collections"`,
/// `"assignment_schemes must contain one entry per component type"`,
/// `"pattern values must contain one matrix per component type"`, and
/// `"patterns must have the declared variant width"`, before any component work. Then, for each packed
/// assignment, the errors of [`vectors_for_assignment_scheme`]. The width error
/// `"patterns must be a binary matrix matching assignment width"` compares the assignment with the declared
/// `n_variants[c]`, so it also holds for a component without a pattern row. Uniqueness and the value rows are
/// checked only when a component packs at least one assignment, so a component without an assignment checks neither.
///
/// Theory: the generated assignments are the set partitions whose blocks are all allowed patterns.
/// The number of set partitions grows as the Bell numbers, so the complete generation can be large.
/// To bound that work, run [`restricted_assignment_schemes`] with an `evaluation_budget` and pass its
/// assignments.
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

/// Evidence status of a common-design search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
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
#[serde(rename_all = "kebab-case")]
pub enum ContinuousSearchMethod {
    /// One local native sequential quadratic programming solve; high-level APIs supply raw residual channels.
    SequentialQuadraticProgramming,
    /// Differential evolution with random difference mutation and binomial crossover.
    DifferentialEvolution,
    /// Coordinate polling with shrinking domain-relative steps.
    CoordinatePoll,
}

/// Controls for finite native continuous search on a finite box.
/// The default of this type is differential evolution, for a direct `search_bounded` call. High-level family options select sequential quadratic programming.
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
    /// Raw inequality residuals, separate from the aggregate violation.
    pub inequality: Vec<f64>,
    /// Raw equality residuals, before absolute values or tolerance.
    pub equality: Vec<f64>,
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
        ContinuousSearchMethod::SequentialQuadraticProgramming => {
            return Err(DesignOptError::InvalidInput("sequential quadratic programming requires the raw residual channels of a high-level family subproblem".into()));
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

/// Separate raw inequality and equality residual vectors for a complete family subproblem.
#[derive(Debug, Clone, Default)]
pub struct FamilyConstraints {
    /// Inequality residuals, including signed infinity but excluding NaN.
    pub inequalities: Vec<f64>,
    /// Equality residuals, including infinity but excluding NaN.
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

/// Map detailed native stopping evidence to the public family completion vocabulary.
fn stop_reason(termination: FamilyTermination) -> FamilyStopReason {
    match termination {
        FamilyTermination::Complete | FamilyTermination::WitnessFound => {
            FamilyStopReason::Completed
        }
        FamilyTermination::Cancelled => FamilyStopReason::Cancelled,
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
