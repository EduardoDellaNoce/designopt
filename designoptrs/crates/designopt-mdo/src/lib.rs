//! Multidisciplinary design optimization (MDO) with explicit and implicit disciplines.
//!
//! Declare model inputs by name and component. A discipline reads one row per
//! design. The same equations can be solved inside an analysis or imposed
//! as equality constraints on a Point optimizer. Use [solve] for a single
//! optimizer. Use [coordinate] with a [Decomposition] to assign designs
//! and terms to local optimizers. Compare verified costs and [Work] before
//! interpreting differences in iteration counts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use serde::{Deserialize, Serialize};

mod states;
pub use states::*;
mod analysis;
mod derivatives;
mod formulation;
mod results;
mod solve;
pub use analysis::*;
pub use derivatives::*;
pub use formulation::*;
pub use results::*;
pub use solve::solve;
mod problem;
pub use problem::*;

/// One of the four monolithic formulations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Architecture {
    /// Multidisciplinary feasible. Solve for agreement at every trial.
    Mdf,
    /// Individual discipline feasible. Match independent input targets to computed responses.
    Idf,
    /// Simultaneous analysis and design. Optimize responses subject to governing equations.
    Sand,
    /// All at once. Optimize both responses and coupling targets.
    Aao,
}
impl Architecture {
    /// All supported formulations in teaching order.
    pub const ALL: [Self; 4] = [Self::Mdf, Self::Idf, Self::Sand, Self::Aao];
    /// Stable spelling used in the numerical records.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mdf => "mdf",
            Self::Idf => "idf",
            Self::Sand => "sand",
            Self::Aao => "aao",
        }
    }
}
designopt_core::choice_deserialize!(Architecture);

/// Discipline calls and sample rows, including derivative probes and verification.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Work {
    /// Calls in discipline declaration order.
    pub calls: Vec<usize>,
    /// Samples in discipline declaration order.
    pub rows: Vec<usize>,
    /// Shared row limit. None leaves work unlimited.
    pub max_discipline_rows: Option<usize>,
    /// True if the next complete batch would have exceeded the limit.
    pub exhausted: bool,
    /// Unsuccessful local equation solve that interrupted evaluation, if any.
    pub local_failure: Option<LocalFailure>,
}
impl Work {
    /// Start a ledger with a shared cap for all disciplines.
    pub fn new(problem: &Problem, max_discipline_rows: Option<usize>) -> Self {
        let n = problem.disciplines.len();
        Self {
            calls: vec![0; n],
            rows: vec![0; n],
            max_discipline_rows,
            exhausted: false,
            local_failure: None,
        }
    }
    /// Total discipline rows across all calls.
    pub fn total(&self) -> usize {
        self.rows.iter().sum()
    }
    pub(crate) fn reserve(&mut self, discipline: usize, rows: usize) -> Result<()> {
        if self.exhausted
            || self
                .max_discipline_rows
                .is_some_and(|cap| rows > cap.saturating_sub(self.total()))
        {
            self.exhausted = true;
            return Err(DesignOptError::Evaluation(
                "discipline row limit reached".into(),
            ));
        }
        if discipline >= self.calls.len() || discipline >= self.rows.len() {
            return Err(DesignOptError::InvalidInput(
                "Work does not match the model".into(),
            ));
        }
        self.calls[discipline] += 1;
        self.rows[discipline] += rows;
        Ok(())
    }
}

/// Divide after subtraction unless opposite signs overflow the raw discrepancy.
/// Exact agreement must not follow from a division that rounds to zero.
pub(crate) fn scaled_difference(a: f64, b: f64, scale: f64) -> f64 {
    let raw = a - b;
    let scaled = if raw.is_infinite() {
        a / scale - b / scale
    } else {
        raw / scale
    };
    if scaled == 0. && raw != 0. {
        f64::from_bits(1).copysign(raw)
    } else {
        scaled
    }
}

mod coordination_archive;
pub use coordination_archive::{read_coordination_results, write_coordination_results};
mod dispatch;
pub use dispatch::Distributed;
mod coordination;
pub use coordination::*;
mod driver;
pub use driver::*;
mod atc;
pub use atc::*;
mod co;
pub use co::*;
mod mdois;
pub use mdois::*;
mod qsd;
pub use qsd::*;
mod penalty;
pub use penalty::*;
mod aso;
pub use aso::*;
mod bliss;
pub use bliss::*;
mod bliss2000;
pub use bliss2000::*;
mod eco;
pub use eco::*;
mod csso;
pub use csso::*;
mod fitting;
pub use fitting::*;
