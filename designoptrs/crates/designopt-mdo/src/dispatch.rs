//! Select the optimization and coordination sequence.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::coordination::Session;
use crate::*;
use serde::{Deserialize, Serialize};
/// Distributed architectures and their method-specific controls.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Distributed {
    /// Analytical target cascading.
    Atc(Atc),
    /// Collaborative optimization with signed residuals.
    Co1(Co1),
    /// Collaborative optimization with squared distances.
    Co2(Co2),
    /// Multidisciplinary design optimization of independent subspaces.
    Mdois(Mdois),
    /// Quasiseparable decomposition.
    Qsd(Qsd),
    /// Inexact penalty decomposition.
    Ipd(Ipd),
    /// Exact penalty decomposition.
    Epd(Epd),
    /// Asymmetric subspace optimization.
    Aso(Aso),
    /// Bilevel integrated system synthesis.
    Bliss(Bliss),
    /// Bilevel integrated system synthesis 2000.
    Bliss2000(Bliss2000),
    /// Enhanced collaborative optimization.
    Eco(Eco),
    /// Concurrent subspace optimization.
    Csso(Csso),
}
impl Distributed {
    /// Method identifier used by the lessons.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Atc(_) => "atc",
            Self::Co1(_) => "co1",
            Self::Co2(_) => "co2",
            Self::Mdois(_) => "mdois",
            Self::Qsd(_) => "qsd",
            Self::Ipd(_) => "ipd",
            Self::Epd(_) => "epd",
            Self::Aso(_) => "aso",
            Self::Bliss(_) => "bliss",
            Self::Bliss2000(_) => "bliss2000",
            Self::Eco(_) => "eco",
            Self::Csso(_) => "csso",
        }
    }
    pub(crate) fn run(&self, s: &mut Session<'_>) -> designopt_core::Result<()> {
        match self {
            Self::Atc(a) => atc::run(s, a),
            Self::Co1(a) => co::run_co1(s, a),
            Self::Co2(a) => co::run_co2(s, a),
            Self::Mdois(a) => mdois::run(s, a),
            Self::Qsd(a) => qsd::run(s, a),
            Self::Ipd(a) => penalty::run_ipd(s, a),
            Self::Epd(a) => penalty::run_epd(s, a),
            Self::Aso(a) => aso::run(s, a),
            Self::Bliss(a) => bliss::run(s, a),
            Self::Bliss2000(a) => bliss2000::run(s, a),
            Self::Eco(a) => eco::run(s, a),
            Self::Csso(a) => csso::run(s, a),
        }
    }
}
