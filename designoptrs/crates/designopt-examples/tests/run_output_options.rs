//! Protect the command options and the saved files of a lesson run.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use designopt_core::DesignOptError;
use designopt_examples::{CONSOLE_OUTPUT_FILE, Capabilities, RunOptions, say};
use designopt_plotting::{FigureFormat, PlotOptions, SvgPlot, scatter_svg};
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
        &PlotOptions::default(),
    )
    .unwrap()
}

/// Every lesson accepts `--no-save` and `--output DIRECTORY`; other options follow its capabilities.
///
/// Regression: a lesson that silently ignored `--diagnostics` or `--no-show` although it has no
/// diagnostics or figures, a contradictory `--no-save --output` pair, an `--output` without a
/// directory that consumed the next option as its directory, or a lesson parser that consumed a
/// word of its own option.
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
///
/// Fixture: a lesson without figures and diagnostics, and a lesson with both. The first word of each option
/// line is compared with the common options that [`RunOptions::accept`] takes for the same capabilities.
///
/// Regression: a help text that offers an option that the lesson rejects, for example `--no-show` in a lesson
/// without figures, or that leaves out an accepted common option or the help words.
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
            "--help,"
        ],
        "{full}"
    );
}

/// `--no-save` writes no file, also when the lesson prints lines and saves figures.
///
/// Regression: a test or qualification run that created a results folder or opened a viewer.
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
///
/// Regression: a run folder without `Console Output.txt`, a record that missed the folder line or a
/// figure line, a figure outside the run folder, or a run with figures but without `index.html`.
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
///
/// Fixture: `RunOptions` of a lesson with figures, parsed from command words, and of a text-only lesson. Expected:
/// `svg` gives `[Svg]`; `png` (no SVG), `svg,gif`, `svg,svg`, an empty list, a missing list, a second option, and the
/// option in a text-only lesson are input errors; `svg,pdf` is an input error that names the missing PDF backend and
/// says that SVG and PNG are available, also when the list is set in code and checked by `start`, which then creates
/// no folder; `svg,png` gives `[Svg, Png]` with the feature `figure-export` and an input error that names the feature
/// without it.
/// Regression: a silent fallback to fewer formats, or a PDF request that starts a run that cannot write it.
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

/// With PNG requested, a saved run writes a PNG copy next to each SVG file and records its path.
///
/// Fixture: a lesson with figures, `--figure-formats svg,png --no-show`, saving `cases/figure.svg` (a scatter plot
/// at the default 640 x 396 pixels) into a scratch folder. Built only with the feature `figure-export`. Expected:
/// `cases/figure.png` starts with the PNG signature and is 1280 x 792 pixels (scale 2, 200 pixels per inch); `Console Output.txt` holds the line
/// `PNG: <path of cases/figure.png>`, without a scale note, after the SVG line; the figure index still links the
/// SVG file.
/// Regression: a requested format that is not written, or a PNG at another resolution, such as a figure within the
/// raster limits that gets a smaller scale.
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
    assert_eq!((side(16), side(20)), (1280, 792));
    let record = fs::read_to_string(folder.join(CONSOLE_OUTPUT_FILE)).unwrap();
    let line = format!("PNG: {}", png.display());
    assert!(record.lines().any(|text| text == line), "{record}");
    let index = fs::read_to_string(folder.join("index.html")).unwrap();
    assert!(index.contains("src=\"cases/figure.svg\""));
}

/// A figure whose PNG copy at scale 2 exceeds the raster limits gets the largest scale that fits, and its console
/// line names the raster size and the scale.
///
/// Fixture: a lesson with figures, `--figure-formats svg,png --no-show`, saving `large.svg`, a scatter plot of
/// 2560 x 1795 pixels (the size of the spatial truss figures of the 36-coordinate movable-node study), into a
/// scratch folder. Built only with the feature `figure-export`. At scale 2, the copy would need 5120 x 3590 =
/// 18,380,800 pixels, more than the 16,777,216 pixels of the raster limits. Expected: `large.png` is 4890 x 3429
/// pixels (scale 1.91; 16,767,810 pixels, each side at most 16384), while scale 1.92 (4916 x 3447 = 16,945,452
/// pixels) exceeds the limits; `Console Output.txt` holds
/// `PNG: <path> (4890x3429 pixels, scale 1.91: the raster limit)`.
/// Regression: a run with PNG copies that fails at a large figure, a copy beyond the raster limits, a scale below
/// the largest that fits, or a smaller scale that the console line does not report.
#[cfg(feature = "figure-export")]
#[test]
fn large_figure_gets_the_largest_png_scale_within_the_raster_limits() {
    let parent = ScratchFolder::new("large-png");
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
        &PlotOptions {
            width: 2560,
            height: 1795,
            ..PlotOptions::default()
        },
    )
    .unwrap();
    out.write_svg("large.svg", &plot).unwrap();
    out.finish().unwrap();
    let png = folder.join("large.png");
    let bytes = fs::read(&png).unwrap();
    let side = |offset: usize| u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let (width, height) = (side(16), side(20));
    assert_eq!((width, height), (4890, 3429));
    assert!(
        width <= 16_384 && height <= 16_384 && u64::from(width) * u64::from(height) <= 16_777_216
    );
    assert!(designopt_plotting::png_raster_size([2560, 1795], 1.92).is_err());
    let record = fs::read_to_string(folder.join(CONSOLE_OUTPUT_FILE)).unwrap();
    let line = format!(
        "PNG: {} (4890x3429 pixels, scale 1.91: the raster limit)",
        png.display()
    );
    assert!(record.lines().any(|text| text == line), "{record}");
}

/// A text-only lesson saves its console record and writes no figure index.
///
/// Regression: a text-only run without a record, an empty index page, or a lesson that saved
/// an SVG file without declaring figures (so it would not accept `--no-show`).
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
