//! Protect the command-line reading of the lessons against words that are not valid Unicode.
//! `std::env::args` panics on such a word; a lesson must reject it or, after `--output`, use it as a folder.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(any(windows, target_os = "linux"))]

use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use designopt_examples::CONSOLE_OUTPUT_FILE;

#[path = "fixtures/lesson_binaries.rs"]
mod lesson_binaries;
use lesson_binaries::{ScratchFolder, lesson_executables};

/// Return a valid folder name `lesson-X` with a non-Unicode `X`: `D800` on Windows, byte `FF` on Linux.
fn non_unicode_word() -> OsString {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStringExt;
        let mut units: Vec<u16> = "lesson-".encode_utf16().collect();
        units.push(0xD800);
        OsString::from_wide(&units)
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::ffi::OsStringExt;
        OsString::from_vec(b"lesson-\xFF".to_vec())
    }
}

/// A lesson with its own option parser saves its run folder below a non-Unicode `--output` directory.
#[test]
fn a_non_unicode_output_directory_receives_the_run_folder() {
    let scratch = ScratchFolder::new("output");
    let output = scratch.0.join(non_unicode_word());
    let run = Command::new(env!("CARGO_BIN_EXE_product_family_commonality_frontier"))
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{:?}: {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    let lesson = output.join("product_family_commonality_frontier");
    let folders: Vec<PathBuf> = fs::read_dir(&lesson)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(folders.len(), 1, "{folders:?}");
    assert!(folders[0].join(CONSOLE_OUTPUT_FILE).is_file());
}

/// A non-Unicode option name or option value is an input error with the message of the lesson, not a panic.
#[test]
fn a_non_unicode_option_or_value_is_an_input_error() {
    let word = non_unicode_word();
    for (arguments, message) in [
        (vec![word.clone()], "unknown option lesson-"),
        (
            vec![OsString::from("--evaluation-budget"), word],
            "--evaluation-budget must be a nonnegative integer or none",
        ),
    ] {
        // `--no-save` keeps a wrongly accepted run from writing a folder.
        let run = Command::new(env!("CARGO_BIN_EXE_product_family_clique_policies"))
            .arg("--no-save")
            .args(&arguments)
            .output()
            .unwrap();
        let errors = String::from_utf8_lossy(&run.stderr);
        assert_eq!(run.status.code(), Some(1), "{arguments:?}: {errors}");
        assert!(errors.contains(message), "{arguments:?}: {errors}");
    }
}

/// Every lesson rejects a word that is not valid Unicode with an input error, not a panic.
#[test]
fn every_lesson_rejects_a_non_unicode_word_as_an_input_error() {
    let word = non_unicode_word();
    let mut failures = Vec::new();
    for (name, executable) in lesson_executables() {
        let scratch = ScratchFolder::new("non-unicode-word");
        fs::create_dir_all(&scratch.0).unwrap();
        // `--no-save` keeps a wrongly accepted run from writing a folder, so the folder stays empty.
        let run = Command::new(&executable)
            .arg("--no-save")
            .arg(&word)
            .current_dir(&scratch.0)
            .output()
            .unwrap();
        let entries = scratch.entries();
        let errors = String::from_utf8_lossy(&run.stderr);
        if run.status.code() != Some(1) || errors.trim().is_empty() || !entries.is_empty() {
            failures.push(format!(
                "{name}: {:?}, files {entries:?}: {errors}",
                run.status
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
