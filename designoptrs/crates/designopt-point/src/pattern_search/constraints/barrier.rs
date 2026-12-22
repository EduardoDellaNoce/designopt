//! Retain the best objective at each eligible violation, independent of history thinning.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::Observation;
use std::collections::HashMap;

/// The main loop keeps the feasible incumbent. This archive keeps infeasible witnesses.
pub(super) struct Barrier {
    pub h_max: f64,
    center: Option<u64>,
    archive: HashMap<u64, Entry>,
}

struct Entry {
    observation: Observation,
    // A row belongs to this poll only. Older observations may reappear as centers.
    row: Option<usize>,
}

impl Barrier {
    pub(super) fn new(initial: &Observation) -> Self {
        let mut archive = HashMap::new();
        let center = (!initial.feasible).then(|| {
            let key = initial.violation.to_bits();
            archive.insert(
                key,
                Entry {
                    observation: initial.clone(),
                    row: None,
                },
            );
            key
        });
        Self {
            h_max: f64::INFINITY,
            center,
            archive,
        }
    }

    pub(super) fn infeasible(&self) -> Option<&Observation> {
        self.center.map(|key| &self.archive[&key].observation)
    }

    /// Compare to the old center throughout the poll. Only exact violation ties use tolerance.
    pub(super) fn consider(
        &mut self,
        candidate: Observation,
        row: usize,
        old: Option<&Observation>,
        tolerance: f64,
    ) -> bool {
        let h = candidate.violation;
        if !h.is_finite() || h > self.h_max {
            return false;
        }
        if let Some(old) = old
            && (h > old.violation
                || (h == old.violation && candidate.objective >= old.objective - tolerance))
        {
            return false;
        }
        let key = h.to_bits();
        if self
            .archive
            .get(&key)
            .is_none_or(|entry| candidate.objective < entry.observation.objective)
        {
            self.archive.insert(
                key,
                Entry {
                    observation: candidate,
                    row: Some(row),
                },
            );
        }
        true
    }

    /// Return expansion, center change and the trial row of the next infeasible center.
    pub(super) fn update(&mut self, feasible_gain: bool) -> (bool, bool, Option<usize>) {
        let old = self.center;
        self.h_max = old.map_or(f64::INFINITY, f64::from_bits);
        self.archive
            .retain(|_, entry| entry.observation.violation <= self.h_max);
        let mut best = self.best();
        let dominates = feasible_gain
            || best != old
            || best.is_some_and(|key| self.archive[&key].row.is_some());
        // A smaller violation alone holds the frame. Exclude the old center, then
        // choose again from all witnesses that meet the tighter limit.
        if !dominates && self.archive.len() > 1 {
            self.archive
                .remove(&old.expect("an existing infeasible center"));
            self.h_max = self
                .archive
                .values()
                .map(|e| e.observation.violation)
                .fold(0.0, f64::max);
            best = self.best();
        }
        self.center = best;
        let row = best.and_then(|key| self.archive[&key].row);
        for entry in self.archive.values_mut() {
            entry.row = None;
        }
        (dominates, dominates || best != old, row)
    }

    fn best(&self) -> Option<u64> {
        self.archive
            .values()
            .map(|e| &e.observation)
            .min_by(|a, b| {
                a.objective
                    .partial_cmp(&b.objective)
                    .expect("checked objective")
                    .then_with(|| a.violation.total_cmp(&b.violation))
            })
            .map(|o| o.violation.to_bits())
    }
}
