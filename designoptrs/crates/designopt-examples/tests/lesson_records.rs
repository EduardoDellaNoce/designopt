//! Protect the reference comparison rows and table that the tutorial lessons share.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use designopt_core::DesignOptError;
use designopt_examples::lesson_records::{reference_comparison, say_reference_comparisons};
use designopt_examples::{CONSOLE_OUTPUT_FILE, Capabilities, RunOptions};

const TEXT_ONLY: Capabilities = Capabilities {
    diagnostics: false,
    figures: false,
};

/// The first of the two ratio lines that follow a table with a reference.
const EXACT_VOLUME_LINE: &str = "  Ratio is the volume divided by the analytical reference volume. For an exact volume, a ratio above 1 means that the region contains bad designs, even when its sampled purity is close to 1.";

/// The second ratio line: a Monte Carlo volume estimate proves nothing by its ratio alone.
const ESTIMATE_LINE: &str = "  A Monte Carlo volume estimate has sampling error, so its ratio can exceed 1 although the region holds only good designs.";

/// A unique folder path below the system temporary folder. The folder is removed on drop.
struct ScratchFolder(PathBuf);

impl ScratchFolder {
    /// Return a new, not yet created path that no other test or process uses.
    fn new(label: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        Self(std::env::temp_dir().join(format!(
            "designopt-lesson-records-{label}-{}-{nonce:x}",
            std::process::id()
        )))
    }
}

impl Drop for ScratchFolder {
    /// Remove every file that a test wrote, also when the test fails.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A row states a ratio and a purity only from evidence, and a table states one validation count.
///
/// Fixture: volume 3.0 with reference 2.0 and the labels `[true, false, true, true]` of 4 requested designs
/// give the ratio 1.5 and the purity 0.75 (exact). Volume 2.0 without a reference and without labels gives
/// neither a ratio nor a purity. Rows of the counts 4 and 5 make the table an input error.
///
/// Regression: an invented ratio or purity for missing evidence, or a table with mixed counts.
#[test]
fn reference_comparison_reports_unavailable_ratio_and_purity() {
    let measured = reference_comparison(
        "box",
        Some(3.0),
        Some(2.0),
        &[true, false, true, true],
        4,
        None,
    )
    .unwrap();
    assert_eq!(measured.volume_ratio, Some(1.5));
    assert_eq!(measured.purity, Some(0.75));
    assert_eq!(measured.useful_fraction, None);

    let unmeasured = reference_comparison("region", Some(2.0), None, &[], 5, None).unwrap();
    assert_eq!(unmeasured.volume_ratio, None);
    assert_eq!(unmeasured.purity, None);

    let out = RunOptions::new("lesson", TEXT_ONLY)
        .parse(["--no-save"])
        .unwrap()
        .start()
        .unwrap();
    let mixed = say_reference_comparisons(&out, &[measured, unmeasured]);
    assert!(matches!(mixed, Err(DesignOptError::InvalidInput(_))));
    out.finish().unwrap();
}

/// The two ratio lines follow a table with a reference, and only such a table.
///
/// Fixture: a saved text-only run prints one table with a referenced row, then one table with two rows
/// without a reference, and the test reads `Console Output.txt`.
///
/// Regression: the table claims proof of bad designs for an estimated volume, or prints the ratio lines
/// without a reference.
#[test]
fn reference_comparison_table_restricts_the_ratio_proof_to_exact_volumes() {
    let parent = ScratchFolder::new("table");
    let mut options = RunOptions::new("lesson", TEXT_ONLY);
    options.results_folder = Some(parent.0.clone());
    let out = options.start().unwrap();
    let folder = out.folder().unwrap().to_path_buf();
    let referenced =
        reference_comparison("Sphere box", Some(215.3), Some(192.5), &[true; 4], 4, None).unwrap();
    say_reference_comparisons(&out, &[referenced]).unwrap();
    let unreferenced = [
        reference_comparison("Omega0 box", Some(8.0), None, &[true, false], 4, None).unwrap(),
        reference_comparison("Omega1 box", None, None, &[], 4, None).unwrap(),
    ];
    say_reference_comparisons(&out, &unreferenced).unwrap();
    out.finish().unwrap();

    let record = fs::read_to_string(folder.join(CONSOLE_OUTPUT_FILE)).unwrap();
    let lines: Vec<&str> = record.lines().collect();
    let exact: Vec<usize> = (0..lines.len())
        .filter(|&index| lines[index] == EXACT_VOLUME_LINE)
        .collect();
    let estimate: Vec<usize> = (0..lines.len())
        .filter(|&index| lines[index] == ESTIMATE_LINE)
        .collect();
    assert_eq!(exact.len(), 1, "{record}");
    assert_eq!(estimate, vec![exact[0] + 1], "{record}");
    let second_header = lines
        .iter()
        .rposition(|line| line.starts_with("Size and sampled purity of the result (4 "))
        .unwrap();
    assert!(
        exact[0] < second_header,
        "the ratio lines belong to the first table only:\n{record}"
    );
    // An unavailable volume, ratio, and purity print `-`, and a missing reference prints `none`.
    let unavailable_row = format!(
        "  {:<28} {:>10} {:>10} {:>8} {:>8}",
        "Omega1 box", "-", "none", "-", "-"
    );
    assert!(lines.contains(&unavailable_row.as_str()), "{record}");
}
