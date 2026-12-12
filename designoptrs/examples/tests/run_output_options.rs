//! Protect the command options and the saved files of a lesson run.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use designopt_core::DesignOptError;
use designopt_examples::{CONSOLE_OUTPUT_FILE, Capabilities, RunOptions, say};
use designopt_plotting::{AxesOptions, FigureFormat, FigureOptions, SvgPlot, scatter_svg};
use ndarray::array;

const TEXT_ONLY: Capabilities = Capabilities {
    diagnostics: false,
    figures: false,
};
const FULL: Capabilities = Capabilities {
    diagnostics: true,
    figures: true,
};

/// A unique folder path below the system temporary folder. The folder is removed on drop.
struct ScratchFolder(PathBuf);

impl ScratchFolder {
    /// Return a new, not yet created path that no other test or process uses.
    fn new(label: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        Self(std::env::temp_dir().join(format!(
            "designopt-run-output-{label}-{}-{nonce:x}",
            std::process::id()
        )))
    }
}

impl Drop for ScratchFolder {
    /// Remove every file that a test wrote, also when the test fails.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Return a small scatter plot to save.
fn small_plot() -> SvgPlot {
    scatter_svg(
        array![[0.0, 1.0], [1.0, 2.0]].view(),
        None,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap()
}

/// Every lesson accepts `--no-save` and `--output DIRECTORY`; other options follow its capabilities.
#[test]
fn options_outside_the_lesson_capabilities_are_input_errors() {
    let plain = RunOptions::new("lesson", TEXT_ONLY);
    assert_eq!(plain.results_folder, Some(PathBuf::from("RESULTS")));
    assert!(!plain.show && !plain.diagnostics);
    for words in [
        &["--diagnostics"][..],
        &["--no-show"],
        &["--unknown"],
        &["--output"],
        &["--output", "--no-save"],
        &["--no-save", "--output", "folder"],
        &["--output", "a", "--output", "b"],
    ] {
        assert!(
            plain.clone().parse(words.iter().copied()).is_err(),
            "{words:?}"
        );
    }
    assert_eq!(
        plain.clone().parse(["--no-save"]).unwrap().results_folder,
        None
    );

    let full = RunOptions::new("lesson", FULL)
        .parse(["--diagnostics", "--no-show", "--output", "folder"])
        .unwrap();
    assert!(full.diagnostics && !full.show);
    assert_eq!(full.results_folder, Some(PathBuf::from("folder")));

    // A lesson with its own options delegates the common ones and keeps its own words.
    let mut options = RunOptions::new("lesson", FULL);
    let mut words = ["--seeds", "1,2", "--no-save"].into_iter();
    let first = words.next().unwrap();
    assert!(!options.accept(first, &mut words).unwrap());
    assert_eq!(words.next(), Some("1,2"));
    let last = words.next().unwrap();
    assert!(options.accept(last, &mut words).unwrap());
    assert_eq!(options.results_folder, None);
}

/// The help text starts with the usage and offers exactly the common options that the lesson accepts.
#[test]
fn help_text_lists_the_usage_and_only_the_accepted_common_options() {
    let option_words = |text: &str| -> Vec<String> {
        text.lines()
            .skip(2)
            .map(|line| line.split_whitespace().next().unwrap_or_default().into())
            .collect()
    };
    let plain = RunOptions::new("lesson", TEXT_ONLY).help_text("Plain lesson.");
    let mut lines = plain.lines();
    assert_eq!(lines.next(), Some("Plain lesson."));
    assert_eq!(lines.next(), Some(""));
    assert_eq!(
        option_words(&plain),
        ["--no-save", "--output", "--help,"],
        "{plain}"
    );
    assert!(plain.contains("--output DIRECTORY") && plain.contains("--help, -h"));

    let full = RunOptions::new("lesson", FULL).help_text("Full lesson.");
    assert!(full.starts_with("Full lesson.\n\n"), "{full}");
    assert_eq!(
        option_words(&full),
        [
            "--diagnostics",
            "--no-show",
            "--no-save",
            "--output",
            "--figure-formats",
            "--embed-fonts",
            "--help,"
        ],
        "{full}"
    );
}

/// `--no-save` writes no file, also when the lesson prints lines and saves figures.
#[test]
fn no_save_run_writes_no_file() {
    let parent = ScratchFolder::new("no-save");
    let mut options = RunOptions::new("lesson", FULL);
    options.results_folder = Some(parent.0.clone());
    let out = options.parse(["--no-save"]).unwrap().start().unwrap();
    assert_eq!(out.folder(), None);
    say!(out, "A line {}", 1);
    out.write_svg("figure.svg", &small_plot()).unwrap();
    out.finish().unwrap();
    assert!(!parent.0.exists());
}

/// A saved run records its console lines, saves its SVG file, and writes the figure index.
#[test]
fn saved_run_records_console_lines_figures_and_index() {
    let parent = ScratchFolder::new("saved");
    let mut options = RunOptions::new("lesson", FULL);
    options.results_folder = Some(parent.0.clone());
    // `--no-show` keeps the test from opening a viewer.
    let out = options.parse(["--no-show"]).unwrap().start().unwrap();
    let folder = out.folder().unwrap().to_path_buf();
    assert_eq!(folder.parent(), Some(parent.0.join("lesson").as_path()));
    say!(out, "Result: {}", 42);
    out.write_svg("cases/figure.svg", &small_plot()).unwrap();
    assert!(out.write_svg("../outside.svg", &small_plot()).is_err());
    out.finish().unwrap();

    assert!(folder.join("cases/figure.svg").is_file());
    let index = fs::read_to_string(folder.join("index.html")).unwrap();
    assert!(index.contains("src=\"cases/figure.svg\""));
    let record = fs::read_to_string(folder.join(CONSOLE_OUTPUT_FILE)).unwrap();
    let lines: Vec<&str> = record.lines().collect();
    assert_eq!(lines.len(), 4, "{record}");
    assert!(lines[0].starts_with("Run folder: "));
    assert_eq!(lines[1], "Result: 42");
    assert!(lines[2].starts_with("SVG: ") && lines[2].contains("figure.svg"));
    assert!(lines[3].starts_with("Figure index: "));
}

/// `--figure-formats` accepts only lists with SVG and with formats that this build writes, before any file exists.
#[test]
fn figure_formats_option_requires_svg_and_known_names() {
    let lesson = RunOptions::new("lesson", FULL);
    let parsed = |words: &[&str]| lesson.clone().parse(words.iter().copied());
    assert_eq!(
        parsed(&["--figure-formats", "svg"]).unwrap().figure_formats,
        [FigureFormat::Svg]
    );
    for words in [
        &["--figure-formats", "png"][..],
        &["--figure-formats", "svg,gif"],
        &["--figure-formats", "svg,svg"],
        &["--figure-formats", ""],
        &["--figure-formats"],
        &["--figure-formats", "svg", "--figure-formats", "svg"],
    ] {
        assert!(
            matches!(parsed(words), Err(DesignOptError::InvalidInput(_))),
            "{words:?}"
        );
    }
    assert!(
        RunOptions::new("lesson", TEXT_ONLY)
            .parse(["--figure-formats", "svg"])
            .is_err()
    );
    let names_the_backend = |error: DesignOptError| {
        let text = error.to_string();
        assert!(
            text.contains("PDF backend") && text.contains("svg") && text.contains("png"),
            "{text}"
        );
    };
    names_the_backend(parsed(&["--figure-formats", "svg,pdf"]).unwrap_err());
    let parent = ScratchFolder::new("pdf");
    let mut options = RunOptions::new("lesson", FULL);
    options.results_folder = Some(parent.0.clone());
    options.figure_formats = vec![FigureFormat::Svg, FigureFormat::Pdf];
    names_the_backend(options.start().unwrap_err());
    assert!(!parent.0.exists());
    let png = parsed(&["--figure-formats", "svg,png"]);
    if cfg!(feature = "figure-export") {
        assert_eq!(
            png.unwrap().figure_formats,
            [FigureFormat::Svg, FigureFormat::Png]
        );
    } else {
        assert!(png.unwrap_err().to_string().contains("figure-export"));
    }
}

/// With PNG requested, a saved run writes a PNG copy at scale 2 next to each SVG file and records its path.
#[cfg(feature = "figure-export")]
#[test]
fn saved_run_writes_a_png_copy_of_each_figure() {
    let parent = ScratchFolder::new("png");
    let mut options = RunOptions::new("lesson", FULL);
    options.results_folder = Some(parent.0.clone());
    let out = options
        .parse(["--figure-formats", "svg,png", "--no-show"])
        .unwrap()
        .start()
        .unwrap();
    let folder = out.folder().unwrap().to_path_buf();
    out.write_svg("cases/figure.svg", &small_plot()).unwrap();
    out.finish().unwrap();
    // The run joins the relative name as given, as for the SVG line.
    let png = folder.join("cases/figure.png");
    let bytes = fs::read(&png).unwrap();
    assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G']));
    let side = |offset: usize| u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap());
    // Scale 2 (200 pixels per inch) of the default 640 x 396 pixels.
    assert_eq!((side(16), side(20)), (1280, 792));
    let record = fs::read_to_string(folder.join(CONSOLE_OUTPUT_FILE)).unwrap();
    // A figure within the raster limits gets no scale note.
    let line = format!("PNG: {}", png.display());
    assert!(record.lines().any(|text| text == line), "{record}");
    let index = fs::read_to_string(folder.join("index.html")).unwrap();
    assert!(index.contains("src=\"cases/figure.svg\""));
}

/// Write one scatter figure of `width` x `height` SVG pixels with PNG copies; return its PNG size and console line.
#[cfg(feature = "figure-export")]
fn png_copy_of(name: &str, width: u32, height: u32) -> ((u32, u32), String) {
    let parent = ScratchFolder::new(name);
    let mut options = RunOptions::new("lesson", FULL);
    options.results_folder = Some(parent.0.clone());
    let out = options
        .parse(["--figure-formats", "svg,png", "--no-show"])
        .unwrap()
        .start()
        .unwrap();
    let folder = out.folder().unwrap().to_path_buf();
    let plot = scatter_svg(
        array![[0.0, 1.0], [1.0, 2.0]].view(),
        None,
        &FigureOptions {
            width,
            height,
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
    )
    .unwrap();
    out.write_svg("large.svg", &plot).unwrap();
    out.finish().unwrap();
    let png = folder.join("large.png");
    let bytes = fs::read(&png).unwrap();
    let side = |offset: usize| u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let record = fs::read_to_string(folder.join(CONSOLE_OUTPUT_FILE)).unwrap();
    let prefix = format!("PNG: {}", png.display());
    let line = record
        .lines()
        .find(|text| text.starts_with(&prefix))
        .unwrap_or_else(|| panic!("no PNG line in {record}"));
    ((side(16), side(20)), line[prefix.len()..].to_string())
}

/// A PNG copy wider than 1920 pixels at scale 2 gets the largest scale within the width cap, named in its line.
#[cfg(feature = "figure-export")]
#[test]
fn wide_figure_gets_the_largest_png_scale_within_the_width_cap() {
    // The size of the spatial truss figures of the 36-coordinate movable-node study.
    let (size, line) = png_copy_of("wide-png", 2560, 1795);
    assert_eq!(size, (1920, 1347));
    assert_eq!(
        line,
        " (1920x1347 pixels, scale 0.75: the 1920-pixel width cap)"
    );
}

/// A tall PNG copy keeps its width and gets the largest scale within the raster limits, named in its line.
#[cfg(feature = "figure-export")]
#[test]
fn tall_figure_gets_the_largest_png_scale_within_the_raster_limits() {
    // At scale 2 the copy needs 1280 x 16000 = 20,480,000 pixels, above the limit of 16,777,216 pixels.
    let (size, line) = png_copy_of("tall-png", 640, 8000);
    // Scale 1.80 gives 1152 x 14400 = 16,588,800 pixels; scale 1.81 gives 1159 x 14480 = 16,782,320 pixels.
    assert_eq!(size, (1152, 14400));
    assert!(designopt_plotting::png_raster_size([640, 8000], 1.81).is_err());
    assert_eq!(line, " (1152x14400 pixels, scale 1.80: the raster limit)");
}

/// A text-only lesson saves its console record and writes no figure index.
#[test]
fn text_only_run_records_console_lines_without_an_index() {
    let parent = ScratchFolder::new("text");
    let mut options = RunOptions::new("lesson", TEXT_ONLY);
    options.results_folder = Some(parent.0.clone());
    let out = options.start().unwrap();
    let folder = out.folder().unwrap().to_path_buf();
    say!(out);
    assert!(out.write_svg("figure.svg", &small_plot()).is_err());
    out.finish().unwrap();
    assert!(!folder.join("index.html").exists());
    let record = fs::read_to_string(folder.join(CONSOLE_OUTPUT_FILE)).unwrap();
    assert_eq!(record.lines().count(), 2);
}
