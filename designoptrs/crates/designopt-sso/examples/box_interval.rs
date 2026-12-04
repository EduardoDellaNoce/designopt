//! Find a box solution space for one design variable with the requirement |x| <= 0.5.
//!
//! The example shows the smallest complete box workflow: an evaluator closure, a design domain, a start
//! box, and [`optimize_box_seeded`] with default options. The exact solution space is the interval
//! [-0.5, 0.5], so you can check the result by eye.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p designopt-sso --example box_interval --release
//! ```
//!
//! The output shows the termination reason, the lower and upper bounds of the candidate box (in the `ndarray`
//! debug format), the number of evaluated rows and evaluator calls (batches), and the run time in seconds.
//! The candidate box is close to, and inside, [-0.5, 0.5]. It is a sampled approximation: sampling does not
//! certify every interior point.
//! The fixed seed `7` makes the run repeatable.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_sso::{BoxSsoOptions, optimize_box_seeded};
use ndarray::{Array2, ArrayView2, array};

/// Evaluate a finite one-dimensional interval requirement and print the sampled candidate evidence.
fn main() -> Result<()> {
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let initial = DesignBox::new(array![0.0], array![0.0])?;
    let mut evaluator = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            samples.mapv(|x| x.abs() - 0.5),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let result = optimize_box_seeded(
        &mut evaluator,
        &initial,
        &domain,
        &BoxSsoOptions::default(),
        7,
    )?;
    println!("Termination: {:?}", result.termination_reason);
    println!(
        "Candidate: {:?} to {:?}",
        result.candidate_box.lower(),
        result.candidate_box.upper()
    );
    println!(
        "Evaluated rows: {}; batches: {}",
        result.evaluated_rows, result.evaluation_batches
    );
    println!("Elapsed seconds: {:.6}", result.elapsed_seconds);
    Ok(())
}
