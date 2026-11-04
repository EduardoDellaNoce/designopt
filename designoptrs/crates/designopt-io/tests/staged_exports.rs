// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Staged exports own all fixtures and restore previous outputs on handled failures.

use designopt_io::{
    DesignOptError,
    outputs::{OutputLimits, staged_output_files, staged_output_files_with_replacer},
};
use std::fs;

/// A later publish failure restores existing outputs and removes outputs created earlier in the batch.
#[test]
fn staged_exports_publish_or_restore_the_whole_handled_batch() {
    let folder = tempfile::tempdir().unwrap();
    let paths = vec![
        folder.path().join("first.svg"),
        folder.path().join("new.csv"),
        folder.path().join("last.xlsx"),
    ];
    fs::write(&paths[0], b"previous first").unwrap();
    fs::write(&paths[2], b"previous last").unwrap();
    let mut replacements = 0;
    let failed = staged_output_files_with_replacer(
        &paths,
        &OutputLimits::default(),
        |staged| {
            for path in staged {
                fs::write(path, b"completed").unwrap();
            }
            Ok(())
        },
        |source, destination| {
            replacements += 1;
            if replacements == 3 {
                return Err(DesignOptError::Io("controlled replacement failure".into()));
            }
            fs::rename(source, destination).map_err(|e| DesignOptError::Io(e.to_string()))
        },
    );
    assert!(failed.is_err());
    assert_eq!(fs::read(&paths[0]).unwrap(), b"previous first");
    assert_eq!(fs::read(&paths[2]).unwrap(), b"previous last");
    assert!(!paths[1].exists());
    staged_output_files(&paths, &OutputLimits::default(), |staged| {
        assert_eq!(staged[0].extension().unwrap(), "svg");
        for path in staged {
            fs::write(path, b"completed").unwrap();
        }
        Ok(())
    })
    .unwrap();
    for path in &paths {
        assert_eq!(fs::read(path).unwrap(), b"completed");
    }
    assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 3);
    assert!(
        staged_output_files(
            &[paths[0].clone(), paths[0].clone()],
            &OutputLimits::default(),
            |_| Ok(())
        )
        .is_err()
    );
    assert!(
        staged_output_files(
            &paths,
            &OutputLimits {
                max_output_bytes: 1,
                ..OutputLimits::default()
            },
            |staged| {
                for path in staged {
                    fs::write(path, b"too big").unwrap();
                }
                Ok(())
            }
        )
        .is_err()
    );
    for path in &paths {
        assert_eq!(fs::read(path).unwrap(), b"completed");
    }
    assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 3);
}

/// An interrupted rollback retains the old bytes for manual recovery, even after path interference.
#[test]
fn failed_rollback_retains_a_named_backup() {
    let folder = tempfile::tempdir().unwrap();
    let first = folder.path().join("first.svg");
    let second = folder.path().join("second.svg");
    fs::write(&first, b"old first").unwrap();
    let paths = [first.clone(), second];
    let mut count = 0;
    let result = staged_output_files_with_replacer(
        &paths,
        &OutputLimits::default(),
        |staged| {
            for path in staged {
                fs::write(path, b"completed").unwrap();
            }
            Ok(())
        },
        |source, destination| {
            count += 1;
            if count == 2 {
                // Simulate external path interference after the first completed replacement.
                fs::remove_file(&first).unwrap();
                fs::create_dir(&first).unwrap();
                return Err(DesignOptError::Io(
                    "controlled replacement failure with path interference".into(),
                ));
            }
            fs::rename(source, destination).map_err(|e| DesignOptError::Io(e.to_string()))
        },
    );
    assert!(result.unwrap_err().to_string().contains("retained backup"));
    let backup = fs::read_dir(folder.path())
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|e| e == "backup"))
        .expect("manual recovery copy must remain");
    assert_eq!(fs::read(backup).unwrap(), b"old first");
}
