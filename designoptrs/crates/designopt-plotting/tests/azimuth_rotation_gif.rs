//! GIF export of an azimuth turn: frame count, delays, loop, bytes per thread count, and failures.
//! Run with `cargo test -p designopt-plotting --features gif-export`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "gif-export")]

use designopt_core::parallel::WorkerCount;
use designopt_plotting::animation::GifOptions;
use designopt_plotting::{
    AxesOptions, AzimuthRotationOptions, Camera3d, DesignOptError, FigureOptions, Line3d,
    LineLayer, LinePattern, Point3d, PointRole, Scene3d, SceneMarker, azimuth_rotation_gif,
};
use serde_json::Value;
use std::fs;
use std::path::Path;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Return the box [0, 2] x [0, 1] x [0, 0.5] as 12 edges and one point at the corner (2, 1, 0.5).
fn box_scene() -> Scene3d {
    let corner = |c: usize| {
        [
            if c & 1 == 1 { 2.0 } else { 0.0 },
            if c & 2 == 2 { 1.0 } else { 0.0 },
            if c & 4 == 4 { 0.5 } else { 0.0 },
        ]
    };
    let mut scene = Scene3d::default();
    for a in 0..8_usize {
        for bit in [1, 2, 4] {
            if a & bit == 0 {
                scene.lines.push(Line3d {
                    points: [corner(a), corner(a | bit)],
                    color: designopt_plotting::style::BLUE,
                    width: 1.8,
                    pattern: LinePattern::Solid,
                    opacity: 1.0,
                    layer: LineLayer::Data,
                });
            }
        }
    }
    scene.points.push(Point3d {
        position: corner(7),
        color: designopt_plotting::style::BLUE,
        radius: 4.0,
        opacity: 1.0,
        marker: SceneMarker::Disc,
        role: PointRole::Design,
    });
    scene
}

/// A small figure, so the frames rasterize fast.
fn small() -> FigureOptions {
    FigureOptions {
        width: 320,
        height: 240,
        ..FigureOptions::default()
    }
}

/// Decoded facts of a GIF file: the delay of each frame and the repeat rule.
fn decode(path: &Path) -> (Vec<u16>, gif::Repeat) {
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    let mut decoder = options.read_info(fs::File::open(path).unwrap()).unwrap();
    let mut delays = Vec::new();
    while let Some(frame) = decoder.read_next_frame().unwrap() {
        delays.push(frame.delay);
    }
    (delays, decoder.repeat())
}

/// Every case of `G199-rotation-gif-timing.json` gives the DesignOptPy frames, delays, and loop.
#[test]
fn rotation_gif_timing_matches_the_reference_vector() {
    let scene = box_scene();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("rotation.gif");
    let cases = reference_vector("G199-rotation-gif-timing.json");
    for (index, case) in cases["cases"].as_array().expect("cases").iter().enumerate() {
        let number = |value: &Value| value.as_f64().expect("number");
        let rotation = AzimuthRotationOptions {
            duration: number(&case["duration"]),
            frames_per_second: number(&case["frames_per_second"]),
            ..AzimuthRotationOptions::default()
        };
        // The Python keys `duration` and `loop` map to `frame_delay_milliseconds` and `loop_count`.
        let gif = case.get("gif_options").map(|keys| GifOptions {
            frame_delay_milliseconds: keys.get("duration").map(number),
            loop_count: keys
                .get("loop")
                .map_or(0, |n| n.as_u64().expect("loop") as u16),
            ..GifOptions::default()
        });
        let summary = azimuth_rotation_gif(
            &scene,
            &Camera3d::default(),
            &rotation,
            &small(),
            &AxesOptions::default(),
            gif.as_ref(),
            &path,
        )
        .unwrap();
        let (delays, repeat) = decode(&path);
        let expected: Vec<u16> = case["delays_centiseconds"]
            .as_array()
            .expect("delays")
            .iter()
            .map(|delay| delay.as_u64().expect("delay") as u16)
            .collect();
        let frames = case["frame_count"].as_u64().expect("frame count") as usize;
        assert_eq!(delays.len(), frames, "case {index}");
        assert_eq!(summary.frame_count, frames, "case {index}");
        assert_eq!(delays, expected, "case {index}");
        let expected_repeat = match case["loop"].as_u64().expect("loop") {
            0 => gif::Repeat::Infinite,
            n => gif::Repeat::Finite(n as u16),
        };
        assert_eq!(repeat, expected_repeat, "case {index}");
    }
}

/// A 10-frame turn written with 2 or 3 threads has the bytes and counts of the one-thread file.
#[test]
fn rotation_gif_bytes_do_not_depend_on_the_thread_count() {
    let scene = box_scene();
    let folder = tempfile::tempdir().unwrap();
    let rotation = AzimuthRotationOptions {
        duration: 1.0,
        frames_per_second: 10.0,
        ..AzimuthRotationOptions::default()
    };
    let write = |workers: usize| {
        let path = folder.path().join(format!("rotation-{workers}.gif"));
        let gif = GifOptions {
            workers: WorkerCount::new(workers).expect("positive count"),
            ..GifOptions::default()
        };
        let summary = azimuth_rotation_gif(
            &scene,
            &Camera3d::default(),
            &rotation,
            &small(),
            &AxesOptions::default(),
            Some(&gif),
            &path,
        )
        .unwrap();
        let counts = (summary.frame_count, summary.plotted, summary.skipped);
        (fs::read(&path).unwrap(), counts)
    };
    let (serial, counts) = write(1);
    assert_eq!(counts.0, 10);
    // Two threads write batches of 8 and 2 frames, three threads one batch of 10 frames.
    for workers in [2, 3] {
        let (parallel, parallel_counts) = write(workers);
        assert!(parallel == serial, "{workers} threads changed the bytes");
        assert_eq!(parallel_counts, counts, "{workers} threads");
    }
}

/// A failed rotation GIF export keeps the previous file and leaves no temporary file.
#[test]
fn failed_rotation_gif_keeps_the_previous_file() {
    let scene = box_scene();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("rotation.gif");
    fs::write(&path, b"previous").unwrap();
    let short = AzimuthRotationOptions {
        duration: 0.25,
        frames_per_second: 8.0,
        ..AzimuthRotationOptions::default()
    };
    let slow = AzimuthRotationOptions {
        duration: 1000.0,
        frames_per_second: 0.001,
        ..AzimuthRotationOptions::default()
    };
    let zero_delay = GifOptions {
        frame_delay_milliseconds: Some(0.0),
        ..GifOptions::default()
    };
    let limited = FigureOptions {
        max_points: 5,
        ..small()
    };
    // The cases fail in validation, at the 16-bit delay field (1,000,000 ms), and in the renderer
    // (the scene has 13 primitives).
    for (case, rotation, plot, gif) in [
        ("zero delay", &short, small(), Some(&zero_delay)),
        ("delay above the GIF field", &slow, small(), None),
        ("renderer error", &short, limited, None),
    ] {
        let result = azimuth_rotation_gif(
            &scene,
            &Camera3d::default(),
            rotation,
            &plot,
            &AxesOptions::default(),
            gif,
            &path,
        );
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{case}: {result:?}"
        );
        assert_eq!(fs::read(&path).unwrap(), b"previous", "{case}");
        let names: Vec<_> = fs::read_dir(folder.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(
            names,
            vec![std::ffi::OsString::from("rotation.gif")],
            "{case}"
        );
    }
}
