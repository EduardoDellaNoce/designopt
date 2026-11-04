//! Compare performance acceptance and physical usefulness under the four requirement-space rules.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_08_requirement_spaces`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignEvaluation, Result};
use designopt_examples::LessonOptions;
use designopt_sso::{RequirementSpace, label_evaluation};
use ndarray::array;

/// Label four dimensionless rows containing every good-performance and physical-feasibility combination.
/// The output preserves row order: good/feasible, good/infeasible, bad/feasible, bad/infeasible.
/// Acceptance controls rejection. Usefulness determines which sampled designs support retained geometry.
fn main() -> Result<()> {
    LessonOptions::from_env_for(false, false)?;
    let evaluation = DesignEvaluation::new(
        array![[-1.0], [-1.0], [1.0], [1.0]],
        array![[-1.0], [1.0], [-1.0], [1.0]],
    )?;
    println!("Rows: good/feasible, good/infeasible, bad/feasible, bad/infeasible");
    for space in [
        RequirementSpace::Omega0,
        RequirementSpace::Omega1,
        RequirementSpace::Omega2,
        RequirementSpace::Omega3,
    ] {
        let labels = label_evaluation(&evaluation, space)?;
        println!(
            "{space:?}: acceptable {}; useful {}",
            labels.is_acceptable, labels.is_useful
        );
    }
    println!(
        "Omega3 accepts physically infeasible rows so their performance does not force trimming."
    );
    println!("Those rows remain not useful. The rule does not establish physical feasibility.");
    Ok(())
}
