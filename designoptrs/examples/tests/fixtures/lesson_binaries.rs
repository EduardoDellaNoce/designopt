//! The lesson executables of this crate and a scratch folder for the tests that run them as child processes.
//! The lesson list comes from `src/bin` at run time, so a new lesson joins these tests without a manual list.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// A unique folder path below the system temporary folder. The folder is removed on drop.
pub struct ScratchFolder(pub PathBuf);

impl ScratchFolder {
    /// Return a new, not yet created path, named after the test `label`, that no other test uses.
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

    /// Return the entry names of the folder in name order.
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

/// Return the name and executable path of every lesson of `src/bin`, in name order; panic on a missing one.
pub fn lesson_executables() -> Vec<(String, PathBuf)> {
    // Cargo builds every binary of the package for the integration tests into one folder.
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
