//! Protect the `--help` option of every lesson binary.
//!
//! Every lesson prints its usage and its options for `--help` and starts no run, so it creates no run folder.
//! The test runs each binary of `src/bin` as a child process, with its current folder in an empty scratch folder.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::process::Command;

#[path = "fixtures/lesson_binaries.rs"]
mod lesson_binaries;
use lesson_binaries::{ScratchFolder, lesson_executables};

/// Every lesson answers `--help` with its help text, exit code 0, and no file.
///
/// Fixture: each binary of `src/bin`, run as `<binary> --help` with the current folder in a new, empty scratch
/// folder. A plain run would save below `RESULTS` in that folder, so an empty folder shows that no run started.
///
/// Regression: a lesson that rejects `--help` as an unknown option (exit code 1), or that starts a run for it
/// and creates a run folder.
#[test]
fn every_lesson_prints_its_help_and_starts_no_run() {
    let mut failures = Vec::new();
    for (name, executable) in lesson_executables() {
        let scratch = ScratchFolder::new("help");
        fs::create_dir_all(&scratch.0).unwrap();
        let run = Command::new(&executable)
            .arg("--help")
            .current_dir(&scratch.0)
            .output()
            .unwrap();
        let entries = scratch.entries();
        if run.status.code() != Some(0) || run.stdout.is_empty() || !entries.is_empty() {
            failures.push(format!(
                "{name}: {:?}, {} bytes of help text, files {entries:?}: {}",
                run.status,
                run.stdout.len(),
                String::from_utf8_lossy(&run.stderr)
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
