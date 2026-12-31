//! Optional output directory shared by the multidisciplinary lessons.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;

/// Create a new directory only when explicitly requested.
pub fn directory() -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let output = match args.as_slice() {
        [] => None,
        [flag, folder] if flag == "--output" => {
            std::fs::create_dir(folder)?;
            Some(PathBuf::from(folder))
        }
        _ => return Err("Expected no arguments or --output NEW_DIRECTORY".into()),
    };

    Ok(output)
}
