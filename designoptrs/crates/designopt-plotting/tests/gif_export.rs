//! Behavior of the GIF export: streamed frames, delay, loop, size, and staged replacement.
//! Run with `cargo test -p designopt-plotting --features gif-export`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "gif-export")]

use designopt_plotting::animation::{GifOptions, write_gif};
use designopt_plotting::{
    AxesOptions, DesignOptError, FigureOptions, Result, SvgPlot, history_svg,
};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Return frame `k` of a growing history at an explicit 640 x 480 pixels, not the default size.
fn history_frame(k: usize) -> Result<SvgPlot> {
    let values: Vec<f64> = (0..=k).map(|i| (i as f64 * 0.7).sin()).collect();
    let options = FigureOptions {
        width: 640,
        height: 480,
        ..FigureOptions::default()
    };
    history_svg(&values, &options, &AxesOptions::default())
}

/// Decoded facts of a GIF file: frame count, frame delays, repeat rule, and size.
struct Decoded {
    frames: usize,
    delays: Vec<u16>,
    repeat: gif::Repeat,
    size: (u16, u16),
}

/// Decode a GIF file with the `gif` crate.
fn decode(path: &Path) -> Decoded {
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    let mut decoder = options.read_info(fs::File::open(path).unwrap()).unwrap();
    let size = (decoder.width(), decoder.height());
    let mut delays = Vec::new();
    while let Some(frame) = decoder.read_next_frame().unwrap() {
        delays.push(frame.delay);
    }
    Decoded {
        frames: delays.len(),
        delays,
        repeat: decoder.repeat(),
        size,
    }
}

/// GIF export writes every frame with the requested delay and loop and rejects a too-long delay.
#[test]
fn gif_export_streams_every_frame_with_the_requested_delay() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("history.gif");
    // 5 frames per second give 20 hundredths of a second per frame.
    let summary = write_gif(
        &path,
        6,
        5.0,
        &GifOptions {
            scale: Some(0.5),
            ..GifOptions::default()
        },
        history_frame,
    )
    .unwrap();
    let decoded = decode(&path);
    assert_eq!(decoded.frames, 6);
    assert!(decoded.delays.iter().all(|&delay| delay == 20));
    assert_eq!(decoded.repeat, gif::Repeat::Infinite);
    assert_eq!(decoded.size, (320, 240));
    assert_eq!((summary.width, summary.height), (320, 240));
    assert_eq!(summary.frame_count, 6);
    assert_eq!(summary.delay_centiseconds, 20);
    assert_eq!(summary.plotted, (1..=6).sum::<usize>());

    write_gif(
        &path,
        3,
        5.0,
        &GifOptions {
            loop_count: 2,
            frame_delay_milliseconds: Some(250.0),
            comment: Some("designopt test".into()),
            scale: Some(0.5),
            ..GifOptions::default()
        },
        history_frame,
    )
    .unwrap();
    let decoded = decode(&path);
    assert_eq!(decoded.frames, 3);
    assert!(decoded.delays.iter().all(|&delay| delay == 25));
    assert_eq!(decoded.repeat, gif::Repeat::Finite(2));

    // 0.001 frames per second give 1,000,000 ms, above the 16-bit GIF delay field.
    let calls = AtomicUsize::new(0);
    let slow = write_gif(&path, 3, 0.001, &GifOptions::default(), |k| {
        calls.fetch_add(1, Ordering::Relaxed);
        history_frame(k)
    });
    assert!(matches!(slow, Err(DesignOptError::InvalidInput(_))));
    assert_eq!(calls.into_inner(), 0);
}

/// A failed GIF export keeps the previous file byte-identical and leaves no temporary file.
#[test]
fn failed_gif_export_keeps_the_previous_file() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("history.gif");
    write_gif(
        &path,
        2,
        5.0,
        &GifOptions {
            scale: Some(0.4),
            ..GifOptions::default()
        },
        history_frame,
    )
    .unwrap();
    let before = fs::read(&path).unwrap();
    let result = write_gif(
        &path,
        5,
        5.0,
        &GifOptions {
            scale: Some(0.4),
            ..GifOptions::default()
        },
        |k| {
            if k == 2 {
                Err(DesignOptError::Evaluation("render failed".into()))
            } else {
                history_frame(k)
            }
        },
    );
    assert!(matches!(result, Err(DesignOptError::Evaluation(_))));
    assert_eq!(fs::read(&path).unwrap(), before);
    let names: Vec<String> = fs::read_dir(folder.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(names, ["history.gif"]);
}
