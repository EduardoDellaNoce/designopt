//! Protect the input error messages of the lesson binaries: they name the command-line flag.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::process::Command;

/// An out-of-domain lesson value gives an input error that names its flag, such as `--sample-count`.
#[test]
fn an_out_of_domain_value_names_its_flag() {
    for (arguments, message) in [
        (
            ["--sample-count", "3"],
            "--sample-count must be an integer of at least 4",
        ),
        (
            ["--noise-scale", "-1,0"],
            "--noise-scale must hold two finite nonnegative numbers",
        ),
    ] {
        // `--no-save` keeps a wrongly accepted run from writing a folder.
        let run = Command::new(env!("CARGO_BIN_EXE_surrogate_mapping_equivalence"))
            .arg("--no-save")
            .args(arguments)
            .output()
            .unwrap();
        let errors = String::from_utf8_lossy(&run.stderr);
        assert_eq!(run.status.code(), Some(1), "{arguments:?}: {errors}");
        assert!(errors.contains(message), "{arguments:?}: {errors}");
    }
}
