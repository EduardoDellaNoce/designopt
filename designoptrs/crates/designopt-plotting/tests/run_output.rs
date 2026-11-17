//! Protect the run-folder naming rule, the figure index links, and the viewer error contract.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use designopt_plotting::output::{
    create_run_folder_at, open_in_default_viewer, write_gallery_index,
};

/// Return the folder names directly inside `folder`, sorted.
fn folder_names(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// Decode `%XX` sequences of a relative link back to the file path text.
fn percent_decode(link: &str) -> String {
    let bytes = link.as_bytes();
    let mut decoded = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            decoded.push(u8::from_str_radix(&link[index + 1..index + 3], 16).unwrap());
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(decoded).unwrap()
}

/// Run folders are `PARENT/NAME/YYYY-MM-DD_HH-MM-SS` in UTC, with `_001`, `_002` for repeated seconds.
///
/// Regression: a wrong calendar conversion (for example on a leap day), a second run in the same second
/// that reused or overwrote the first folder, or a name with a path separator that created folders
/// outside the parent.
#[test]
fn run_folders_use_utc_timestamps_and_numbered_collision_suffixes() {
    let parent = tempfile::tempdir().unwrap();
    let leap_day = UNIX_EPOCH + Duration::from_secs(951_827_696); // 2000-02-29 12:34:56 UTC
    let folders: Vec<_> = (0..3)
        .map(|_| create_run_folder_at(parent.path(), "lesson", leap_day).unwrap())
        .collect();
    assert!(
        folders
            .iter()
            .all(|folder| folder.is_absolute() && folder.is_dir())
    );
    assert_eq!(
        folder_names(&parent.path().join("lesson")),
        [
            "2000-02-29_12-34-56",
            "2000-02-29_12-34-56_001",
            "2000-02-29_12-34-56_002"
        ]
    );
    let new_year_eve = UNIX_EPOCH + Duration::from_secs(1_798_761_599); // 2026-12-31 23:59:59 UTC
    let last = create_run_folder_at(parent.path(), "lesson", new_year_eve).unwrap();
    assert!(last.ends_with("lesson/2026-12-31_23-59-59"));
    for name in ["", ".", "..", "a/b", "a\\b", "a:b"] {
        assert!(create_run_folder_at(parent.path(), name, leap_day).is_err());
    }
    let before_epoch = UNIX_EPOCH - Duration::from_secs(1);
    assert!(create_run_folder_at(parent.path(), "early", before_epoch).is_err());
    assert_eq!(folder_names(parent.path()), ["lesson"]);
    // The current time also creates a folder; its name follows the same pattern.
    let now = create_run_folder_at(parent.path(), "now", SystemTime::now()).unwrap();
    assert_eq!(now.file_name().unwrap().len(), "2000-02-29_12-34-56".len());
}

/// The index lists every SVG file below the folder, in folder order, with relative links that resolve.
///
/// Regression: a figure in a subfolder or with an uppercase extension that the page omitted, a link that
/// broke on a space in a name, an absolute link that failed after the folder moved, an unescaped title,
/// or an empty index page for a run without figures.
#[test]
fn gallery_index_links_every_svg_file_with_relative_links() {
    let folder = tempfile::tempdir().unwrap();
    assert_eq!(write_gallery_index(folder.path(), "Empty").unwrap(), None);
    assert!(!folder.path().join("index.html").exists());

    let svg = "<svg xmlns=\"http://www.w3.org/2000/svg\"/>";
    fs::create_dir_all(folder.path().join("case 1/deeper")).unwrap();
    fs::write(folder.path().join("summary.svg"), svg).unwrap();
    fs::write(folder.path().join("Console Output.txt"), "text").unwrap();
    fs::write(folder.path().join("case 1/b#2.SVG"), svg).unwrap();
    fs::write(folder.path().join("case 1/deeper/c.svg"), svg).unwrap();

    let index = write_gallery_index(folder.path(), "Run <A> & B").unwrap();
    assert_eq!(
        index.as_deref(),
        Some(folder.path().join("index.html").as_path())
    );
    let page = fs::read_to_string(folder.path().join("index.html")).unwrap();
    assert!(page.contains("<title>Run &lt;A&gt; &amp; B</title>"));
    assert!(page.contains("prefers-color-scheme: dark"));
    let links: Vec<&str> = page
        .split("<img src=\"")
        .skip(1)
        .map(|rest| &rest[..rest.find('"').unwrap()])
        .collect();
    assert_eq!(
        links,
        ["summary.svg", "case%201/b%232.SVG", "case%201/deeper/c.svg"]
    );
    for link in links {
        assert!(folder.path().join(percent_decode(link)).is_file(), "{link}");
    }
    assert!(!page.contains("Console Output"));
}

/// A missing path is an error, and the function does not start a viewer for it.
///
/// Regression: a viewer launch for a missing file that showed an operating-system error dialog,
/// or a panic instead of a typed error.
#[test]
fn viewer_reports_a_missing_path_as_an_error() {
    let folder = tempfile::tempdir().unwrap();
    assert!(open_in_default_viewer(folder.path().join("missing.html")).is_err());
}
