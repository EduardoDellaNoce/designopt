//! Integer bases for mesh adaptive direct search (MADS).
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;

use designopt_core::{DesignBox, LowDiscrepancyOptions, Result, halton_sample};
use ndarray::{Array1, Array2};
use rand::{Rng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

use super::PatternSearchPoll;

/// Keep the random anchors or the Halton index schedule across mesh changes.
pub(super) enum Directions {
    Coordinate,
    LowerTriangular(HashMap<i32, Vec<i64>>),
    Orthogonal {
        unit_box: DesignBox,
        start: u64,
        finest: i32,
        largest_index: u64,
    },
}

impl Directions {
    pub(super) fn new(poll: PatternSearchPoll, n: usize, rng: &mut ChaCha8Rng) -> Result<Self> {
        if n == 0 {
            return Ok(Self::Coordinate);
        }
        Ok(match poll {
            PatternSearchPoll::Coordinate => Self::Coordinate,
            PatternSearchPoll::Ltmads => Self::LowerTriangular(HashMap::new()),
            PatternSearchPoll::Orthomads => {
                let unit_box = DesignBox::new(Array1::zeros(n), Array1::ones(n))?;
                // Halton row one contains the reciprocals of the prime bases.
                let first = halton_sample(
                    &unit_box,
                    1,
                    rng,
                    &LowDiscrepancyOptions {
                        start_index: 1,
                        scramble: false,
                    },
                )?;
                let start = first[[0, n - 1]].recip().round() as u64;
                Self::Orthogonal {
                    unit_box,
                    start,
                    finest: 0,
                    largest_index: 0,
                }
            }
        })
    }

    /// Return one basis vector per column. Coordinate polls need no dense matrix.
    pub(super) fn basis(
        &mut self,
        n: usize,
        level: i32,
        rng: &mut ChaCha8Rng,
    ) -> Result<Option<Array2<i64>>> {
        let radius = 1_i64 << level.unsigned_abs();
        let basis = match self {
            Self::Coordinate => return Ok(None),
            Self::LowerTriangular(anchors) => {
                let anchor = anchors.entry(level).or_insert_with(|| {
                    let mut column: Vec<_> = (0..n)
                        .map(|_| rng.random_range(1 - radius..radius))
                        .collect();
                    column[rng.random_range(0..n)] = if rng.random() { radius } else { -radius };
                    column
                });
                // Only the saved column moves the pivot row. The remaining columns
                // have a triangular block with nonzero diagonal after permutations.
                let mut rows: Vec<_> = (0..n).filter(|&i| anchor[i].abs() < radius).collect();
                rows.shuffle(rng);
                let mut cols: Vec<_> = (0..n).collect();
                cols.shuffle(rng);
                let mut basis = Array2::zeros((n, n));
                for (i, &value) in anchor.iter().enumerate() {
                    basis[[i, cols[n - 1]]] = value;
                }
                for (i, &row) in rows.iter().enumerate() {
                    for &col in &cols[..i] {
                        basis[[row, col]] = rng.random_range(1 - radius..radius);
                    }
                    basis[[row, cols[i]]] = if rng.random() { radius } else { -radius };
                }
                basis
            }
            Self::Orthogonal {
                unit_box,
                start,
                finest,
                largest_index,
            } => {
                // Consecutive rows drive refinement. Coarser frames use fresh rows.
                let index = if level >= *finest {
                    *finest = level;
                    *start + level as u64
                } else {
                    *largest_index + 1
                };
                *largest_index = (*largest_index).max(index);
                let row = halton_sample(
                    unit_box,
                    1,
                    rng,
                    &LowDiscrepancyOptions {
                        start_index: index,
                        scramble: false,
                    },
                )?;
                let direction = row.row(0).mapv(|x| 2.0 * x - 1.0);
                let (q, squared_length) = adjusted_halton(&direction, radius);
                // Scaling the Householder reflection by qᵀq gives integer entries.
                Array2::from_shape_fn((n, n), |(i, j)| {
                    let diagonal = if i == j { squared_length } else { 0 };
                    diagonal - 2 * q[i] * q[j]
                })
            }
        };
        Ok(Some(basis))
    }
}

/// Follow a rounded ray up to the last step inside the sphere.
fn adjusted_halton(direction: &Array1<f64>, radius: i64) -> (Array1<i64>, i64) {
    let length = direction.dot(direction).sqrt();
    let unit = direction.mapv(|v| v.abs() / length);
    // Rounding can add at most sqrt(n)/2 to the length. Start that far inside.
    let scale = ((radius as f64).sqrt() - (direction.len() as f64).sqrt() / 2.0).max(0.0);
    let mut q = unit.mapv(|v| (scale * v + 0.5).floor() as i64);
    let mut squared_length = q.dot(&q);
    loop {
        // A zero component never rounds up. Ties use the first component.
        let threshold = |i: usize| (q[i] as f64 + 0.5) / unit[i];
        let index = (0..q.len())
            .min_by(|&a, &b| threshold(a).total_cmp(&threshold(b)))
            .expect("a free coordinate");
        let increase = 2 * q[index] + 1;
        if squared_length + increase > radius {
            break;
        }
        q[index] += 1;
        squared_length += increase;
    }
    for (value, &component) in q.iter_mut().zip(direction) {
        if component < 0.0 {
            *value = -*value;
        }
    }
    (q, squared_length)
}
