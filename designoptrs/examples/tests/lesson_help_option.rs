//! Protect the `--help` option of every lesson binary.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::process::Command;

#[path = "fixtures/lesson_binaries.rs"]
mod lesson_binaries;
use lesson_binaries::{ScratchFolder, lesson_executables};

/// Every lesson answers `--help` with its help text, exit code 0, and no file.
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
        // A plain run would save below `RESULTS` here, so an empty folder shows that no run started.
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
