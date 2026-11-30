//! Behavior test of the packaged case table of tutorial 07: the native batch reader reads the six sphere cases of
//! `data/batch_tutorial_sphere.xlsx` and prepares them as box SSO options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_sso::batch::{BatchTableOptions, prepare_box_batch_cases, read_batch_cases};
use designopt_sso::{BoxSsoOptions, LeannessPolicy};
use std::path::Path;

/// One expected case: ID, reference ID, `number_samples`, `growth_rate`, `consolidation_purity`, and
/// `maximum_iterations`.
type ExpectedCase = (&'static str, Option<&'static str>, usize, f64, f64, usize);

/// The packaged workbook holds the cases S001 to S006 in order, S001 without a reference and the others with the
/// reference S001. Over the fixed option `adaptive_growth: false` of the lesson, each case prepares to its declared
/// `number_samples`, `growth_rate`, `consolidation_purity`, and `maximum_iterations`, with the leanness policy
/// `never` from the quoted text cell `"never"`. Values compare exactly, because each cell holds a short decimal
/// that the reader parses to the nearest `f64`, as the literals here do.
///
/// Regression: the native reader rejects or misreads the packaged workbook (for example the quoted leanness
/// text), or a case of the packaged study is lost, renamed, or edited.
#[test]
fn packaged_batch_workbook_prepares_six_box_cases() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/batch_tutorial_sphere.xlsx");
    let cases = read_batch_cases(&path, &BatchTableOptions::default()).unwrap();
    let prepared = prepare_box_batch_cases(
        &cases,
        &BoxSsoOptions {
            adaptive_growth: false,
            ..Default::default()
        },
    )
    .unwrap();
    let expected: [ExpectedCase; 6] = [
        ("S001", None, 200, 0.2, 1.0, 40),
        ("S002", Some("S001"), 100, 0.2, 1.0, 40),
        ("S003", Some("S001"), 300, 0.2, 1.0, 40),
        ("S004", Some("S001"), 200, 0.1, 1.0, 40),
        ("S005", Some("S001"), 200, 0.2, 0.85, 40),
        ("S006", Some("S001"), 200, 0.2, 1.0, 20),
    ];
    assert_eq!(prepared.len(), expected.len());
    for (case, (id, reference, samples, growth, purity, iterations)) in
        prepared.iter().zip(expected)
    {
        assert_eq!(case.id, id);
        assert_eq!(case.reference_id.as_deref(), reference, "{id}");
        let options = &case.options;
        assert_eq!(options.number_samples, samples, "{id}");
        assert_eq!(options.growth_rate, growth, "{id}");
        assert_eq!(options.consolidation_purity, purity, "{id}");
        assert_eq!(options.maximum_iterations, Some(iterations), "{id}");
        assert_eq!(options.apply_leanness, LeannessPolicy::Never, "{id}");
        assert!(!options.adaptive_growth, "{id}");
    }
}
