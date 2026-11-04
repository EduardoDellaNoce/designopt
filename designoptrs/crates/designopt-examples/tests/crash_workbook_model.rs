//! Protect the shipped workbook's binding to actual native crash response channels.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_examples::crash_xray::{CRASH_EVALUATOR_ID, CRASH_EVALUATOR_VERSION, crash_registry};
use ndarray::array;

/// Read the packaged workbook and verify energy, peak-force acceleration, and collapse order through the registered evaluator.
#[test]
fn packaged_workbook_uses_the_compiled_crash_model() -> designopt_xray::Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/XRayInputCarCrash.xlsx");
    let config = designopt_xray::workbook::read_xray_workbook(
        path,
        CRASH_EVALUATOR_ID,
        CRASH_EVALUATOR_VERSION,
        &Default::default(),
        &Default::default(),
    )?;
    let mut evaluator = crash_registry()?.create(&config)?;
    let response = evaluator.evaluate(
        array![
            [350e3, 500e3, 2000.0, 0.3, 0.3],
            [500e3, 350e3, 2000.0, 0.3, 0.3]
        ]
        .view(),
        &config,
    )?;
    let measures = response
        .performance_measure
        .expect("registered native measure adapter must retain physical channels");
    assert_eq!(measures.dim(), (2, 3));
    assert!((measures[(0, 0)] + 17840.0).abs() < 1e-8);
    assert_eq!(measures[(0, 1)], 250.0);
    assert_eq!(measures[(0, 2)], -150_000.0);
    assert_eq!(measures[(1, 1)], 250.0);
    assert_eq!(measures[(1, 2)], 150_000.0);
    Ok(())
}
