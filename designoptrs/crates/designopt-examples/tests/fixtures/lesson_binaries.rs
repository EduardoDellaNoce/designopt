//! The lesson executables of this crate and a scratch folder for the tests that run them as child processes.
//!
//! The test files include this file with `#[path = "fixtures/lesson_binaries.rs"] mod lesson_binaries;`.
//! The list of lessons comes from the files of `src/bin` at run time, so a new lesson joins every test that
//! uses it without a manual list.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// A unique folder path below the system temporary folder. The folder is removed on drop.
pub struct ScratchFolder(pub PathBuf);

impl ScratchFolder {
    /// Return a new, not yet created path that no other test or process uses.
    ///
    /// Input: `label`, a short name of the test that becomes part of the folder name.
    pub fn new(label: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        Self(std::env::temp_dir().join(format!(
            "designopt-lesson-{label}-{}-{nonce:x}",
            std::process::id()
        )))
    }

    /// Return the names of the entries that the folder holds, in name order: empty when a child process wrote
    /// nothing into it.
    pub fn entries(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for ScratchFolder {
    /// Remove every file that a test wrote, also when the test fails.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Return the name and the executable path of every lesson, one for each file stem of `src/bin/*.rs`, in name
/// order.
///
/// Cargo builds every binary of the package for the integration tests and puts the executables in one folder:
/// the folder of `CARGO_BIN_EXE_tutorial_01_system_mapping`. Each name there carries the executable suffix of
/// the platform (`.exe` on Windows). The function panics with a message that names a missing executable.
pub fn lesson_executables() -> Vec<(String, PathBuf)> {
    let folder = Path::new(env!("CARGO_BIN_EXE_tutorial_01_system_mapping"))
        .parent()
        .expect("the lesson executable tutorial_01_system_mapping has a parent folder");
    let sources = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("bin");
    let mut names: Vec<String> = fs::read_dir(&sources)
        .unwrap()
        .filter_map(|entry| {
            let path = entry.unwrap().path();
            let stem = path.file_stem()?.to_str()?.to_owned();
            (path.extension()? == "rs").then_some(stem)
        })
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no lesson in {}", sources.display());
    names
        .into_iter()
        .map(|name| {
            let executable = folder.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
            assert!(
                executable.is_file(),
                "the executable of the lesson {name} is missing: {}",
                executable.display()
            );
            (name, executable)
        })
        .collect()
}
