//! Construct bounded frames and update the relative mesh and frame sizes.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use ndarray::Array1;
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;

use super::{PatternSearchOptions, PatternSearchPoll, mads::Directions, poll_moves};
use crate::OptimizationStatus;

/// Preserve the linear storage of ordinary coordinate polls.
pub(super) enum Move {
    Coordinate(usize, f64),
    Design(Array1<f64>),
}

impl Move {
    pub(super) fn point(&self, center: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Coordinate(i, value) => {
                let mut point = center.clone();
                point[*i] = *value;
                point
            }
            Self::Design(point) => point.clone(),
        }
    }
}

pub(super) enum Poll {
    Ready { moves: Vec<Move>, lost_motion: bool },
    Stop(OptimizationStatus, &'static str),
}

pub(super) struct Mesh<'a> {
    pub size: f64,
    pub frame: f64,
    level: i32,
    options: &'a PatternSearchOptions,
    bounds: &'a DesignBox,
    widths: Array1<f64>,
    free: Vec<usize>,
    directions: Directions,
    rng: ChaCha8Rng,
}

impl<'a> Mesh<'a> {
    pub(super) fn new(
        options: &'a PatternSearchOptions,
        bounds: &'a DesignBox,
        widths: Array1<f64>,
    ) -> Result<Self> {
        let free: Vec<_> = (0..widths.len()).filter(|&i| widths[i] > 0.0).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(options.random_seed);
        let directions = Directions::new(options.poll, free.len(), &mut rng)?;
        Ok(Self {
            size: options.initial_mesh_size,
            frame: options.initial_mesh_size,
            level: 0,
            options,
            bounds,
            widths,
            free,
            directions,
            rng,
        })
    }

    /// Build one basis per poll and check each center before merging the frames.
    pub(super) fn poll(
        &mut self,
        current: &Array1<f64>,
        second: Option<&Array1<f64>>,
    ) -> Result<Poll> {
        use OptimizationStatus::{Converged, NoRepresentableProgress, NumericalError};
        if self.free.is_empty() {
            return Ok(Poll::Stop(
                Converged,
                "Every coordinate is fixed. No bounded design motion is available.",
            ));
        }
        if self.level.abs() > 53 {
            return Ok(Poll::Stop(
                NoRepresentableProgress,
                "The poll basis exceeds the exact integer range of f64.",
            ));
        }
        if self.options.adaptive() && self.widths.iter().any(|w| !(self.size * w).is_finite()) {
            return Ok(Poll::Stop(
                NumericalError,
                "The scaled mesh exceeds the finite range.",
            ));
        }
        let basis = self
            .directions
            .basis(self.free.len(), self.level, &mut self.rng)?;
        let mut moves = Vec::new();
        let mut lost_motion = false;
        let mut seen = HashSet::new();
        for center in std::iter::once(current).chain(second) {
            let mut moved = vec![false; center.len()];
            let mut add = |moves: &mut Vec<Move>, point: Array1<f64>| {
                // Both signed zeros compare equal when frames overlap.
                let key: Vec<_> = point
                    .iter()
                    .map(|&x| if x == 0.0 { 0 } else { x.to_bits() })
                    .collect();
                if seen.insert(key) {
                    moves.push(Move::Design(point));
                }
            };
            if let Some(basis) = &basis {
                for sign in [1.0, -1.0] {
                    for column in basis.columns() {
                        let mut point = center.clone();
                        for (&i, &entry) in self.free.iter().zip(column) {
                            let value =
                                center[i] + sign * entry as f64 * (self.size * self.widths[i]);
                            if !value.is_finite() {
                                return Ok(Poll::Stop(
                                    NumericalError,
                                    "A scaled poll point exceeds the finite range.",
                                ));
                            }
                            point[i] = value.clamp(self.bounds.lower()[i], self.bounds.upper()[i]);
                            moved[i] |= point[i] != center[i];
                        }
                        if point != *center {
                            add(&mut moves, point);
                        }
                    }
                }
            } else {
                for (i, value) in poll_moves(center, &self.widths, self.bounds, self.size) {
                    moved[i] = true;
                    if second.is_some() {
                        let mut point = center.clone();
                        point[i] = value;
                        add(&mut moves, point);
                    } else {
                        moves.push(Move::Coordinate(i, value));
                    }
                }
            }
            if !moved.iter().any(|&v| v) {
                return Ok(Poll::Stop(
                    NoRepresentableProgress,
                    "No different bounded poll point is representable.",
                ));
            }
            lost_motion |= self.options.adaptive() && self.free.iter().any(|&i| !moved[i]);
        }
        if self.options.randomize_poll {
            moves.shuffle(&mut self.rng);
        }
        Ok(Poll::Ready { moves, lost_motion })
    }

    /// A pure decrease in violation holds both sizes. Only complete failures refine.
    pub(super) fn update(
        &mut self,
        expand: bool,
        refine: bool,
    ) -> Option<(OptimizationStatus, &'static str)> {
        if self.options.poll == PatternSearchPoll::Coordinate {
            if expand {
                self.size *= self.options.mesh_expansion;
            } else if refine {
                self.size *= self.options.mesh_contraction;
            }
            self.frame = self.size;
        } else {
            if expand {
                self.level -= 1;
            } else if refine {
                self.level += 1;
            }
            self.size = self.options.initial_mesh_size * 2.0_f64.powi(-2 * self.level.max(0));
            self.frame = self.options.initial_mesh_size * 2.0_f64.powi(-self.level);
        }
        if self.options.adaptive() && (!self.frame.is_finite() || self.size == 0.0) {
            return Some((
                OptimizationStatus::NoRepresentableProgress,
                "The next mesh or frame size is outside the f64 range.",
            ));
        }
        if !self.size.is_finite() {
            return Some((
                OptimizationStatus::NumericalError,
                "Mesh expansion exceeded the finite range.",
            ));
        }
        if refine && self.size <= self.options.mesh_tolerance {
            return Some((
                OptimizationStatus::Converged,
                "A complete unsuccessful poll reduced the mesh to tolerance. This does not certify stationarity or global optimality.",
            ));
        }
        None
    }
}
