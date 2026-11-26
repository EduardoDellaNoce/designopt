//! Protect the command-line reading of the lessons against words that are not valid Unicode.
//!
//! A command-line word is an operating-system string. On Windows it can hold an unpaired UTF-16 surrogate,
//! and on Linux a byte sequence that is not UTF-8. Both are valid folder names. `std::env::args` panics on
//! such a word, while `std::env::args_os` keeps it. The tests run the lesson binaries as child processes.
//! Every lesson reads its words with `args_os`, so such a word is an input error (exit code 1) or, after
//! `--output`, a valid directory.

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

/// Return the word `lesson-X`, where `X` is not valid Unicode: the unpaired surrogate `D800` on Windows,
/// or the byte `FF` on Linux. The file systems of both accept the word as a folder name.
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
///
/// Regression: a lesson parser that read `std::env::args` panicked (exit code 101) on the directory word,
/// so the run stopped before it created its folder.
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
///
/// Regression: the lesson parser panicked (exit code 101) instead of the input error (exit code 1), or a
/// non-Unicode value reached the run. `--no-save` keeps a wrongly accepted run from writing a folder.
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
///
/// Fixture: each binary of `src/bin`, run as `<binary> --no-save <non-Unicode word>` with the current folder in a
/// new, empty scratch folder. `--no-save` keeps a wrongly accepted run from writing a folder, and the empty
/// scratch folder shows that no file was written.
///
/// Regression: a lesson parser that reads `std::env::args` and panics with exit code 101.
#[test]
fn every_lesson_rejects_a_non_unicode_word_as_an_input_error() {
    let word = non_unicode_word();
    let mut failures = Vec::new();
    for (name, executable) in lesson_executables() {
        let scratch = ScratchFolder::new("non-unicode-word");
        fs::create_dir_all(&scratch.0).unwrap();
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
