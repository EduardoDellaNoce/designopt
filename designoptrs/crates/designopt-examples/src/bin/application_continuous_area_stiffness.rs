//! Compare box, planar, and corner solution spaces for continuous-area parallel bars.
//! From designoptrs, run `cargo run -p designopt-examples --bin application_continuous_area_stiffness`.
//! Each result includes independent sampled purity with a 95 percent Wilson interval.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_examples::continuous_area_stiffness::{
    ContinuousAreaStudyOptions, run_continuous_area_study_with_progress,
};

/// Run the target example defaults and print normalized region measures and independent validation evidence.
/// Areas lie in `[0.001,1]` square metres. Each bar is one metre long with Young's modulus 45 GPa.
/// The acceptable stiffness band is within ten percent of the center design. Sampled purity is an estimate, not a certificate.
fn main() -> Result<()> {
    let options = ContinuousAreaStudyOptions::default();
    println!(
        "Searching box, planar, and corner regions; 32 model rows per iteration, two iterations per phase."
    );
    println!("Each method receives 64 independent validation draws after its search.");
    for search in run_continuous_area_study_with_progress(
        &options,
        Some(&mut |message| println!("{message}")),
    )? {
        println!(
            "{}: normalized measure {:?}",
            search.method, search.normalized_measure
        );
        if let Some(validation) = search.validation {
            println!(
                "    validation draws {}; in-region {}; accepted {}; purity {:?}; 95 percent Wilson interval {:?}",
                validation.draw_count,
                validation.in_region_count,
                validation.accepted_count,
                validation.empirical_purity,
                validation.purity_interval,
            );
        } else {
            println!("    validation disabled");
        }
    }
    Ok(())
}
