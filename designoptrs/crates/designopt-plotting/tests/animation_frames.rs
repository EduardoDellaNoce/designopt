//! Behavior of frame sequences: numbered frames, manifest, staged replacement, size checks, and the
//! slider of the figure index.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::animation::{
    AnimationOptions, FRAME_MANIFEST_FILE, FRAME_SEQUENCE_SCHEMA, write_frame_sequence,
};
use designopt_plotting::output::write_gallery_index;
use designopt_plotting::{DesignOptError, PlotOptions, Result, SvgPlot, history_svg};
use std::fs;
use std::path::Path;

/// Return frame `k` of a growing history: the first `k + 1` values of a decreasing sequence.
fn history_frame(k: usize, options: &PlotOptions) -> Result<SvgPlot> {
    let values: Vec<f64> = (0..=k).map(|i| 1.0 / (1.0 + i as f64)).collect();
    history_svg(&values, options)
}

/// Return the sorted file names of a folder.
fn names(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// Twelve frames are written as `frame_0000.svg` to `frame_0011.svg`, zero-based and in order, with
/// a manifest that names the schema, the frame count, the rate, the label, and the last frame first.
///
/// Regression: frames named one-based or out of order, or a manifest that the index cannot read.
#[test]
fn frame_sequence_writes_numbered_frames_and_a_manifest() {
    let parent = tempfile::tempdir().unwrap();
    let options = PlotOptions::default();
    let sequence = write_frame_sequence(
        parent.path(),
        "history",
        12,
        &AnimationOptions::default(),
        |k| history_frame(k, &options),
    )
    .unwrap();
    let folder = parent.path().join("history");
    let mut expected: Vec<String> = (0..12).map(|k| format!("frame_{k:04}.svg")).collect();
    expected.push(FRAME_MANIFEST_FILE.into());
    expected.sort();
    assert_eq!(names(&folder), expected);
    assert_eq!(sequence.frames, (0..12).collect::<Vec<_>>());
    assert_eq!(sequence.initial_position, 11);
    assert_eq!(sequence.plotted, (1..=12).sum::<usize>());
    assert!(sequence.files[3].ends_with("frame_0003.svg"));
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(folder.join(FRAME_MANIFEST_FILE)).unwrap())
            .unwrap();
    assert_eq!(manifest["schema"], FRAME_SEQUENCE_SCHEMA);
    assert_eq!(manifest["frame_count"], 12);
    assert_eq!(manifest["frames_per_second"], 5.0);
    assert_eq!(manifest["slider_label"], "frame");
    assert_eq!(manifest["initial_position"], 11);
    assert_eq!(manifest["frames"][11]["frame"], 11);
    assert_eq!(manifest["frames"][11]["file"], "frame_0011.svg");
    let frame = fs::read_to_string(folder.join("frame_0004.svg")).unwrap();
    assert_eq!(frame, history_frame(4, &options).unwrap().svg);
}

/// A selection `[5, 0, 7]` renders and lists frames 0, 5, and 7 in that order, and the last
/// written frame is shown first.
///
/// Regression: a slider that jumps backward in time.
#[test]
fn frame_sequence_writes_selected_frames_in_ascending_order() {
    let parent = tempfile::tempdir().unwrap();
    let options = PlotOptions::default();
    let mut calls = Vec::new();
    let sequence = write_frame_sequence(
        parent.path(),
        "selected",
        12,
        &AnimationOptions {
            selected_frames: Some(vec![5, 0, 7]),
            ..AnimationOptions::default()
        },
        |k| {
            calls.push(k);
            history_frame(k, &options)
        },
    )
    .unwrap();
    assert_eq!(calls, [0, 5, 7]);
    assert_eq!(sequence.frames, [0, 5, 7]);
    assert_eq!(sequence.initial_position, 2);
    let manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(parent.path().join("selected").join(FRAME_MANIFEST_FILE)).unwrap(),
    )
    .unwrap();
    let files: Vec<&str> = manifest["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|frame| frame["file"].as_str().unwrap())
        .collect();
    assert_eq!(
        files,
        ["frame_0000.svg", "frame_0005.svg", "frame_0007.svg"]
    );
}

/// A second export whose render fails at frame 3 leaves the first set of frames exactly as it was,
/// and leaves no staging folder.
///
/// Regression: a partial export that destroys earlier frames.
#[test]
fn failed_frame_sequence_keeps_the_previous_frames() {
    let parent = tempfile::tempdir().unwrap();
    let options = PlotOptions::default();
    write_frame_sequence(parent.path(), "run", 5, &AnimationOptions::default(), |k| {
        history_frame(k, &options)
    })
    .unwrap();
    let folder = parent.path().join("run");
    let before: Vec<(String, String)> = names(&folder)
        .into_iter()
        .map(|name| {
            (
                name.clone(),
                fs::read_to_string(folder.join(&name)).unwrap(),
            )
        })
        .collect();
    let result = write_frame_sequence(parent.path(), "run", 8, &AnimationOptions::default(), |k| {
        if k == 3 {
            Err(DesignOptError::Evaluation("render failed".into()))
        } else {
            history_frame(k + 1, &options)
        }
    });
    assert!(matches!(result, Err(DesignOptError::Evaluation(_))));
    let after: Vec<(String, String)> = names(&folder)
        .into_iter()
        .map(|name| {
            (
                name.clone(),
                fs::read_to_string(folder.join(&name)).unwrap(),
            )
        })
        .collect();
    assert_eq!(before, after);
    assert_eq!(names(parent.path()), ["run"]);
}

/// Duplicate or empty selections, an initial frame out of range, a zero frame rate, and the folder
/// name ".." are input errors before any render call.
///
/// Regression: a failed export that ran the render closure, or wrote files, before its checks.
#[test]
fn frame_sequence_rejects_invalid_options_before_rendering() {
    let parent = tempfile::tempdir().unwrap();
    let options = PlotOptions::default();
    let cases = [
        (
            AnimationOptions {
                selected_frames: Some(vec![1, 1]),
                ..AnimationOptions::default()
            },
            "frames",
        ),
        (
            AnimationOptions {
                selected_frames: Some(Vec::new()),
                ..AnimationOptions::default()
            },
            "frames",
        ),
        (
            AnimationOptions {
                initial_frame: Some(4),
                ..AnimationOptions::default()
            },
            "frames",
        ),
        (
            AnimationOptions {
                frames_per_second: 0.0,
                ..AnimationOptions::default()
            },
            "frames",
        ),
        (AnimationOptions::default(), ".."),
    ];
    for (animation, name) in cases {
        let mut calls = 0;
        let result = write_frame_sequence(parent.path(), name, 4, &animation, |k| {
            calls += 1;
            history_frame(k, &options)
        });
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{animation:?} {name}"
        );
        assert_eq!(calls, 0);
    }
    assert!(names(parent.path()).is_empty());
}

/// After a sequence of 12 frames and one ordinary SVG file, the index has one range slider with
/// `max="12"`, the ordinary figure, and no image element of an inner frame.
///
/// Regression: a sequence shown as hundreds of separate figures.
#[test]
fn gallery_index_plays_a_frame_sequence_with_a_slider() {
    let parent = tempfile::tempdir().unwrap();
    let options = PlotOptions::default();
    write_frame_sequence(
        parent.path(),
        "history",
        12,
        &AnimationOptions {
            title: "History <progress>".into(),
            ..AnimationOptions::default()
        },
        |k| history_frame(k, &options),
    )
    .unwrap();
    history_frame(3, &options)
        .unwrap()
        .write(parent.path().join("summary.svg"))
        .unwrap();
    write_gallery_index(parent.path(), "Run").unwrap().unwrap();
    let page = fs::read_to_string(parent.path().join("index.html")).unwrap();
    assert_eq!(page.matches("<input type=\"range\"").count(), 1);
    assert!(page.contains("max=\"12\""));
    assert!(page.contains("<img src=\"summary.svg\""));
    assert!(page.contains("<img src=\"history/frame_0011.svg\""));
    assert!(!page.contains("<img src=\"history/frame_0005.svg\""));
    assert!(page.contains("History &lt;progress&gt;"));
    assert!(page.contains("frame 12 of 12"));
    assert!(page.contains("<script>") && !page.contains("<script src"));
}

/// A sequence whose third frame has another height is an input error that names frame 2, and it
/// leaves neither a sequence folder nor a staging folder.
///
/// Regression: a slider page whose image jumps in size.
#[test]
fn frame_sequence_rejects_frames_of_another_size() {
    let parent = tempfile::tempdir().unwrap();
    let result = write_frame_sequence(
        parent.path(),
        "sizes",
        4,
        &AnimationOptions::default(),
        |k| {
            let options = PlotOptions {
                height: if k == 2 { 400 } else { 480 },
                ..PlotOptions::default()
            };
            history_frame(k, &options)
        },
    );
    match result {
        Err(DesignOptError::InvalidInput(message)) => {
            assert!(message.contains("frame 2"), "{message}")
        }
        other => panic!("expected an input error, got {other:?}"),
    }
    assert!(names(parent.path()).is_empty());
}
