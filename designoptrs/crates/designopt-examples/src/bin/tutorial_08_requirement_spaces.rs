//! Compare performance acceptance and physical usefulness under the four requirement-space rules.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_08_requirement_spaces`.
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignEvaluation, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_sso::{RequirementSpace, label_evaluation};
use ndarray::array;

/// Label four dimensionless rows containing every good-performance and physical-feasibility combination.
/// The output preserves row order: good/feasible, good/infeasible, bad/feasible, bad/infeasible.
/// Acceptance controls rejection. Usefulness determines which sampled designs support retained geometry.
fn main() -> Result<()> {
    let out = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    )?
    .start()?;
    let evaluation = DesignEvaluation::new(
        array![[-1.0], [-1.0], [1.0], [1.0]],
        array![[-1.0], [1.0], [-1.0], [1.0]],
    )?;
    say!(
        out,
        "Rows: good/feasible, good/infeasible, bad/feasible, bad/infeasible"
    );
    for space in [
        RequirementSpace::Omega0,
        RequirementSpace::Omega1,
        RequirementSpace::Omega2,
        RequirementSpace::Omega3,
    ] {
        let labels = label_evaluation(&evaluation, space)?;
        say!(
            out,
            "{space:?}: acceptable {}; useful {}",
            labels.is_acceptable,
            labels.is_useful
        );
    }
    say!(
        out,
        "Omega3 accepts physically infeasible rows so their performance does not force trimming."
    );
    say!(
        out,
        "Those rows remain not useful. The rule does not establish physical feasibility."
    );
    out.finish()
}
