//! Protect the run logger: library records reach the console and `Console Output.txt` at the run threshold.
//!
//! The run logger is the one `log` backend of the test process, and its threshold is process-wide,
//! so this file holds exactly one test.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use designopt_examples::{CONSOLE_OUTPUT_FILE, Capabilities, RunOptions, say};
use log::LevelFilter;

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
            "designopt-run-log-{label}-{}-{nonce:x}",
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

/// A started run with `log_level` `Info` records an `Info` record of a library as `LEVEL target: message`,
/// in console order before a later `say!` line, and drops a `Debug` record below the threshold.
///
/// Regression: library progress missing from the transcript, or a threshold that is ignored.
#[test]
fn run_logger_shows_and_records_library_records_at_the_run_level() {
    let scratch = ScratchFolder::new("records");
    let mut options = RunOptions::new("log-records", TEXT_ONLY);
    options.results_folder = Some(scratch.0.clone());
    options.log_level = LevelFilter::Info;
    let out = options.start().unwrap();
    let folder = out.folder().unwrap().to_path_buf();
    log::info!(target: "probe", "probe record {}", 1);
    log::debug!(target: "probe", "hidden record");
    say!(out, "lesson line");
    out.finish().unwrap();

    let transcript = fs::read_to_string(folder.join(CONSOLE_OUTPUT_FILE)).unwrap();
    let record = transcript
        .find("INFO probe: probe record 1\n")
        .expect("the info record is in the transcript");
    let line = transcript
        .find("lesson line\n")
        .expect("the say! line is in the transcript");
    assert!(record < line, "{transcript}");
    assert!(!transcript.contains("hidden record"), "{transcript}");
}
