//! Completed SVG files replace previous files; failed publication preserves existing contents.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::SvgPlot;
use std::fs;

/// A failed SVG write keeps the destination, creates no missing parent, and leaves no temp file.
#[test]
fn svg_publication_preserves_failed_destinations_and_removes_temporary_files() {
    let folder = tempfile::tempdir().unwrap();
    let destination = folder.path().join("plot.svg");
    fs::write(&destination, b"previous complete SVG with trailing bytes").unwrap();
    let plot = SvgPlot {
        svg: "<svg xmlns=\"http://www.w3.org/2000/svg\"/>".into(),
        plotted: 0,
        skipped: 0,
        hidden_back_faces: 0,
    };
    plot.write(&destination).unwrap();
    assert_eq!(fs::read(&destination).unwrap(), plot.svg.as_bytes());
    assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 1);

    let directory = folder.path().join("existing-directory");
    fs::create_dir(&directory).unwrap();
    let retained = directory.join("retained.svg");
    fs::write(&retained, b"previous completed contents").unwrap();
    assert!(plot.write(&directory).is_err());
    assert_eq!(fs::read(&retained).unwrap(), b"previous completed contents");
    assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
    assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 2);

    let missing_parent = folder.path().join("missing-parent");
    assert!(plot.write(missing_parent.join("plot.svg")).is_err());
    assert!(!missing_parent.exists());
    assert_eq!(fs::read(&destination).unwrap(), plot.svg.as_bytes());
    assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 2);
}

/// An SVG path past the 260-character Windows limit is written and then replaced (issue #158).
#[test]
fn svg_publication_accepts_a_path_longer_than_260_characters() {
    let folder = tempfile::tempdir().unwrap();
    let mut parent = folder.path().to_path_buf();
    while parent.as_os_str().len() < 300 {
        parent.push("folder-name-that-makes-the-path-long");
    }
    fs::create_dir_all(&parent).unwrap();
    let destination = parent.join("plot.svg");
    let plot = SvgPlot {
        svg: "<svg xmlns=\"http://www.w3.org/2000/svg\"/>".into(),
        plotted: 0,
        skipped: 0,
        hidden_back_faces: 0,
    };
    plot.write(&destination).unwrap();
    plot.write(&destination).unwrap();
    assert_eq!(fs::read(&destination).unwrap(), plot.svg.as_bytes());
    assert_eq!(fs::read_dir(&parent).unwrap().count(), 1);
}
