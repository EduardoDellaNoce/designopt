//! Protect the input files that a saved run copies into its `Files` folder. A separate test binary keeps
//! the missing-file warning out of the exactly counted transcripts of `run_output_options.rs`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use designopt_core::DesignOptError;
use designopt_examples::{ARCHIVE_FOLDER, CONSOLE_OUTPUT_FILE, Capabilities, RunOptions};

const TEXT_ONLY: Capabilities = Capabilities {
    diagnostics: false,
    figures: false,
};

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
            "designopt-run-archive-{label}-{}-{nonce:x}",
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

/// A saved run copies each found archive file below `Files` and warns about a missing one without failing.
#[test]
fn archived_input_files_are_copied_below_the_files_folder() {
    let source = ScratchFolder::new("source");
    let results = ScratchFolder::new("results");
    fs::create_dir_all(source.0.join("inputs")).unwrap();
    fs::write(source.0.join("inputs/table.csv"), "a,b\n1,2\n").unwrap();
    let mut options = RunOptions::new("archive", TEXT_ONLY);
    options.results_folder = Some(results.0.clone());
    options.archive_files = vec![
        PathBuf::from("inputs/table.csv"),
        PathBuf::from("missing.csv"),
    ];
    options.archive_search_folders = vec![source.0.clone()];
    let out = options.start().unwrap();
    let folder = out.folder().unwrap().to_path_buf();
    out.finish().unwrap();

    let copied = fs::read(folder.join(ARCHIVE_FOLDER).join("inputs/table.csv")).unwrap();
    assert_eq!(copied, b"a,b\n1,2\n");
    // Other runs of this test process can add records to the transcript, so check only `contains`.
    let transcript = fs::read_to_string(folder.join(CONSOLE_OUTPUT_FILE)).unwrap();
    assert!(
        transcript.contains("archive file missing.csv was not found"),
        "{transcript}"
    );
}

/// An archive name that leaves its search folder is an input error, and the run creates no run folder.
#[test]
fn archive_names_outside_the_search_folder_are_input_errors_before_the_run_folder_exists() {
    let source = ScratchFolder::new("outside-source");
    let results = ScratchFolder::new("outside-results");
    fs::create_dir_all(&source.0).unwrap();
    fs::write(source.0.join("x.csv"), "x\n").unwrap();
    for name in [PathBuf::from("../x.csv"), source.0.join("x.csv")] {
        let mut options = RunOptions::new("archive-outside", TEXT_ONLY);
        options.results_folder = Some(results.0.clone());
        options.archive_files = vec![name.clone()];
        options.archive_search_folders = vec![source.0.clone()];
        let result = options.start();
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{name:?} gave {result:?}"
        );
    }
    assert!(!results.0.exists());
}
