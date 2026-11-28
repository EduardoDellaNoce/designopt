//! Positions in a full list and in its masked subset.
//!
//! Behavior: a Boolean mask over a full list selects a subset: its true entries, in their order. Each selected
//! entry has a position in the full list and a position in the subset. [`convert_index_base`] translates
//! zero-based positions from one list, the source, to the other, the destination. For the mask
//! `[true, false, true, false, true]`, the subset holds the full positions 0, 2, and 4:
//! [`IndexBaseDirection::SubsetToFull`] maps the subset positions `[0, 1, 2]` to `[0, 2, 4]`, and
//! [`IndexBaseDirection::FullToSubset`] maps the full positions `[0, 1, 2, 3, 4]` to
//! `[0, None, 1, None, 2]`. A full position outside the subset has no subset position.
//!
//! Theory: subset-to-full uses a lookup table: entry `k` is the full position of the `k`-th true entry.
//! Full-to-subset uses the running count of true entries, a prefix sum: the count minus one is the subset
//! position of every true entry, and a false entry has none. On the selected entries the two tables are inverse
//! maps, so a round trip returns the original positions. Each converted position is one table entry, so the
//! conversion is exact.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result};

/// Direction of a position conversion between a full list and its masked subset.
///
/// The shared option values are `"subset-to-full"` and `"full-to-subset"`. No default exists: a caller states
/// the direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IndexBaseDirection {
    /// Read subset positions and return full-list positions (`"subset-to-full"`).
    SubsetToFull,
    /// Read full-list positions and return subset positions (`"full-to-subset"`).
    FullToSubset,
}

impl IndexBaseDirection {
    /// Return the shared option value of this direction: `"subset-to-full"` or `"full-to-subset"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SubsetToFull => "subset-to-full",
            Self::FullToSubset => "full-to-subset",
        }
    }

    /// Return the direction that a name selects under the choice-name rule of `designopt_core::choice_names`, or None.
    pub fn from_name(name: &str) -> Option<Self> {
        match crate::choice!(name, ["subset-to-full", "full-to-subset"]) {
            Some("subset-to-full") => Some(Self::SubsetToFull),
            Some("full-to-subset") => Some(Self::FullToSubset),
            _ => None,
        }
    }
}

/// The positions that [`convert_index_base`] converts. Each column is one query.
#[derive(Debug, Clone, Copy)]
pub enum IndexQuery<'a> {
    /// Zero-based source positions in `[0, n_source)`, in any order and with repetitions. Each entry is
    /// converted on its own, so the shape, the order, and the repetitions stay. Each column is one query.
    Positions(ArrayView2<'a, usize>),
    /// A Boolean mask over the source list, with `n_source` rows. Each column is one query and selects the
    /// source positions of its true entries, in increasing order.
    Mask(ArrayView2<'a, bool>),
}

/// Destination positions and the destination mask of one position conversion.
#[derive(Debug, Clone, Serialize)]
pub struct IndexBaseConversion {
    /// Zero-based destination positions. None marks an unavailable position: a full position outside the
    /// subset, or the padding at the end of a shorter Boolean column. A position query of shape `(m, p)` keeps
    /// its shape. A Boolean query gives `(k, p)`, with `k` the largest true count of one column.
    pub positions: Array2<Option<usize>>,
    /// Destination mask of shape `(n_destination, p)`, true at every available converted position of each query
    /// column. A mask cannot show order or repetition.
    pub mask: Array2<bool>,
}

/// Translate zero-based positions between a full list and the subset that a Boolean mask selects.
///
/// Inputs: `is_in_subset`, a nonempty Boolean mask over the full list of length `n_full`, whose `n_subset` true
/// entries form the subset; `query`, the positions as [`IndexQuery::Positions`] or as an
/// [`IndexQuery::Mask`] over the source list, one query per column; and `direction`. The source length `n_source`
/// is `n_subset` for [`IndexBaseDirection::SubsetToFull`] and `n_full` for [`IndexBaseDirection::FullToSubset`].
/// The destination length `n_destination` is the other length.
/// Output: [`IndexBaseConversion`] with the destination positions (None where unavailable) and the destination
/// mask `(n_destination, p)`. A one-dimensional query is a single column `(m, 1)`.
///
/// Steps: build the destination table of the source list (the list of true positions for subset-to-full; the
/// running count of true entries minus one, None at the false entries, for full-to-subset). A position query
/// takes the table entry of every position. A Boolean query takes, for each column, the table entries of its
/// true rows in increasing order and pads shorter columns with None at the end. The mask marks every available
/// converted position. The module documentation gives the theory.
///
/// Errors: `InvalidInput` for an empty mask, for a position at or above `n_source`, and for a Boolean query
/// without `n_source` rows.
pub fn convert_index_base(
    is_in_subset: ArrayView1<'_, bool>,
    query: IndexQuery<'_>,
    direction: IndexBaseDirection,
) -> Result<IndexBaseConversion> {
    if is_in_subset.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "is_in_subset must be a nonempty one-dimensional Boolean mask".into(),
        ));
    }
    let subset_length = is_in_subset.iter().filter(|selected| **selected).count();
    let (table, destination_length): (Vec<Option<usize>>, usize) = match direction {
        // Lookup table: entry k is the full position of the k-th selected entry.
        IndexBaseDirection::SubsetToFull => (
            is_in_subset
                .iter()
                .enumerate()
                .filter_map(|(position, selected)| selected.then_some(Some(position)))
                .collect(),
            is_in_subset.len(),
        ),
        // Prefix sum: the running count of selected entries, minus one, is the subset position of each
        // selected entry. An entry outside the subset has no subset position.
        IndexBaseDirection::FullToSubset => {
            let mut count = 0;
            let table = is_in_subset
                .iter()
                .map(|selected| {
                    selected.then(|| {
                        count += 1;
                        count - 1
                    })
                })
                .collect();
            (table, subset_length)
        }
    };
    let source_length = table.len();
    let positions = match query {
        IndexQuery::Positions(source) => {
            if source.iter().any(|position| *position >= source_length) {
                return Err(DesignOptError::InvalidInput(
                    "index_query contains a position outside the source list".into(),
                ));
            }
            source.mapv(|position| table[position])
        }
        IndexQuery::Mask(columns) => {
            if columns.nrows() != source_length {
                return Err(DesignOptError::InvalidInput(format!(
                    "a Boolean index_query must have {source_length} rows for this direction"
                )));
            }
            // The longest column sets the row count; shorter columns end with None padding.
            let rows = columns
                .columns()
                .into_iter()
                .map(|column| column.iter().filter(|selected| **selected).count())
                .max()
                .unwrap_or(0);
            let mut positions = Array2::from_elem((rows, columns.ncols()), None);
            for (query_column, column) in columns.columns().into_iter().enumerate() {
                let selected_rows = column
                    .iter()
                    .enumerate()
                    .filter_map(|(row, selected)| selected.then_some(row));
                for (entry, source) in selected_rows.enumerate() {
                    positions[[entry, query_column]] = table[source];
                }
            }
            positions
        }
    };
    let mut mask = Array2::from_elem((destination_length, positions.ncols()), false);
    for ((_, query_column), position) in positions.indexed_iter() {
        if let Some(position) = position {
            mask[[*position, query_column]] = true;
        }
    }
    Ok(IndexBaseConversion { positions, mask })
}
