//! Small physical models and the run output shared by the native learning path.
//!
//! Read `README.md`, then execute the lessons under `src/bin` in learning order.
//! Algorithms remain in each lesson. This crate calls only native Rust components.
//! Small analytic models live in modules such as [`ellipses`], the two-ellipse requirement-space model.
//! Studies keep their shared code in a module of their own, such as [`bead_slide_solution_spaces`].
//! [`sso_figures`] holds the region figure helpers of the studies: `region_slice` for regions of one to
//! three coordinates and `region_outline_2d` for the outline of a two-coordinate region.
//!
//! A plain run of a lesson saves its results and shows its figures. [`RunOptions`] reads the command
//! options, and [`RunOutput`] holds the run folder, records the console lines, saves SVG figures
//! (with the Cargo feature `figure-export` and `--figure-formats svg,png` also PNG copies), writes the
//! structured results file `Results.json` ([`run_results`]), and opens the figure index at the end.
//! Tests and qualification opt out with `--no-save`.
//!
//! The library crates write progress records through the `log` facade. [`RunOptions::start`] installs the
//! run logger of this crate, which prints each record at or above [`RunOptions::log_level`] as
//! `LEVEL target: message` and records it in `Console Output.txt`. A saved run can also copy its input files
//! into the [`ARCHIVE_FOLDER`] of the run folder ([`RunOptions::archive_files`]).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::fmt::Display;
use std::fs::File;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use designopt_core::{DesignEvaluation, DesignOptError, MappingResponse, Result};
#[cfg(feature = "figure-export")]
use designopt_plotting::FigureExporter;
use designopt_plotting::output::{create_run_folder, open_in_default_viewer, write_gallery_index};
use designopt_plotting::{FigureFormat, SvgPlot};
use ndarray::{Array2, ArrayView2};

pub mod applications;
pub mod batch_figures;
pub mod bayesian_progress;
pub mod bead;
pub mod bead_slide_solution_spaces;
pub mod beam_point;
pub mod continuous_area_stiffness;
pub mod crash_xray;
pub mod data_to_model;
pub mod ellipses;
pub mod global_compensation;
pub mod gradient_views;
pub mod lesson_records;
pub mod pareto_search_demo;
pub mod point_lessons;
pub mod population_stages;
pub mod population_views;
pub mod product_family_demos;
pub mod programming_solver_demos;
pub mod progress_blocks;
pub mod progress_views;
mod run_log;
pub mod run_results;
pub mod sso_figures;
pub mod truss_movable_nodes;
pub mod uav_figures;
pub mod uav_product_family;
pub mod uav_results;
pub mod uav_seed_search;

/// Name of the file in each run folder that records the console lines of the run.
pub const CONSOLE_OUTPUT_FILE: &str = "Console Output.txt";

/// Name of the folder in a saved run folder that holds the copies of [`RunOptions::archive_files`].
pub const ARCHIVE_FOLDER: &str = "Files";

/// Panel size in pixels, `[width, height]`, of the multi-panel figures and drawings: 640 x 453, the
/// full-width ISO landscape shape of `designopt_plotting::style::figure_size`.
///
/// Most multi-panel views take this size per panel and fit the whole figure to the nearest figure
/// shape. The gradient, objective, and population stage progress views take its width as the
/// width of the whole view and stack their panels in a narrow figure. The ISO ratio (√2) keeps
/// its shape when panels double: a 2 by 2 grid of these panels is again an ISO figure. A truss
/// drawing keeps its scale inside the frame.
pub const PANEL_SIZE: [u32; 2] = [640, 453];

/// Panel size in pixels, `[width, height]`, of the point-optimization dashboard: 320 x 320, so a 2 by 2
/// dashboard fills the 6.4-inch column width and keeps the text size of the size table when it is placed on a
/// page. A square cell leaves the contour and 3D panels room below their legends.
pub const DASHBOARD_PANEL_SIZE: [u32; 2] = [320, 320];

/// Return the height of a view that goes below a grid title inside a frame, so the titled figure keeps the frame size.
///
/// A square figure whose title is too long for one line puts a part of it into the grid title of
/// `designopt_plotting::svg_grid_with_title`. With this view height, the title band takes its room inside the
/// frame instead of above it. The band height comes from `designopt_plotting::svg_grid_size`, so both functions
/// use one rule: `ceil(title_font_size + 16)` pixels (33 pixels at the 12-point default title, so 447 pixels in a 480-pixel frame).
///
/// `frame` is the `[width, height]` of the saved figure in pixels (width 240 to 8192, height 100 to 8192).
/// `title_font_size` is the title size in pixels, finite and positive. The result is `frame[1]` less the band.
///
/// # Errors
///
/// `InvalidInput` for the errors of `svg_grid_size` for the frame size or the title size, and when the view
/// would be shorter than the 100-pixel panel minimum of the grid.
pub fn height_below_title(frame: [u32; 2], title_font_size: f64) -> Result<u32> {
    let [_, titled] = designopt_plotting::svg_grid_size(frame, 1, 1, Some(title_font_size))?;
    let band = titled - frame[1];
    frame[1]
        .checked_sub(band)
        .filter(|height| *height >= 100)
        .ok_or_else(|| {
            DesignOptError::InvalidInput(
                "the grid title leaves less than 100 pixels for the view".into(),
            )
        })
}

/// The optional command-line options that a lesson uses.
///
/// Every lesson accepts `--no-save` and `--output DIRECTORY`. These two fields admit the other options.
/// An option that a lesson does not use is an input error, so no option is silently ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// The lesson can retain algorithm history, so it accepts `--diagnostics`.
    pub diagnostics: bool,
    /// The lesson draws figures, so it accepts `--no-show`, `--figure-formats LIST`, and `--embed-fonts` and can call
    /// [`RunOutput::write_svg`].
    pub figures: bool,
}

/// Command options of one run. Reading them creates no file or folder.
///
/// The defaults give the behavior of a plain run: save the results into a new run folder
/// `RESULTS/NAME/YYYY-MM-DD_HH-MM-SS` below the current folder, and open the figures at the end.
/// The options change one default each:
///
/// - `--diagnostics` retains algorithm history and prints selected diagnostic records.
/// - For [optimization lessons](RunOptions::optimization), `--no-gif` keeps sliders without encoding GIFs.
///   Use `--static` for still figures only.
/// - `--no-show` saves the figures but does not open them.
/// - `--no-save` writes no file. Without files, there is also nothing to open.
/// - `--output DIRECTORY` uses DIRECTORY instead of `RESULTS` as the parent of the run folder.
/// - `--figure-formats LIST` saves each figure in the comma-separated formats of LIST (see
///   [`RunOptions::figure_formats`]).
/// - `--embed-fonts` embeds the used CMU Serif glyphs in each saved SVG (see [`RunOptions::embed_fonts`]).
/// - `--help` or `-h` prints the usage text and the accepted options ([`RunOptions::help_text`]) and starts no
///   run. [`RunOptions::from_env`] reads it; a lesson with its own parser reads it itself.
///
/// `--no-save` and `--output` both choose where the run saves, so a run accepts only one of them, once.
/// [`RunOptions::start`] then creates the run folder and returns the [`RunOutput`] of the run.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// Run name and folder name below the results folder. Lessons pass `env!("CARGO_BIN_NAME")`.
    pub name: String,
    /// Options that this lesson uses. [`RunOptions::accept`] rejects the others.
    pub capabilities: Capabilities,
    /// Retain algorithm history and print selected diagnostic records. Default false.
    /// Results report their termination, work, and final values also without it. Retention increases memory use.
    pub diagnostics: bool,
    /// Parent of the run folder. Default `Some("RESULTS")`, which is relative to the current folder.
    /// `None` writes no file.
    pub results_folder: Option<PathBuf>,
    /// Open the figure index of a saved run at its end. Default true for a lesson with figures.
    pub show: bool,
    /// Save a slider for each supported history. None for lessons without replay controls.
    pub animate: Option<bool>,
    /// Also encode GIFs when the gif-export feature is available.
    pub save_gifs: bool,
    /// Lowest level of library records that the run shows and records. Default `Warn`, so INFO and DEBUG
    /// records are dropped. A lesson that shows live progress records sets `Info` in code; no command-line
    /// option sets it. The level is process-wide; the last started run sets it.
    pub log_level: log::LevelFilter,
    /// Relative names of input files to copy into [`ARCHIVE_FOLDER`] of a saved run. Default empty.
    ///
    /// A name has at least one normal component and only normal or `.` components, so it cannot be absolute
    /// or contain `..`. The copy keeps the relative folders of the name. A run without a folder (`--no-save`)
    /// checks and copies nothing.
    pub archive_files: Vec<PathBuf>,
    /// Folders searched in order for each archive file. Default `["."]`, the current folder.
    /// Lessons set `PathBuf::from(env!("CARGO_MANIFEST_DIR"))` to archive their bundled data.
    /// A list replaces the default, so a lesson names every folder that it searches.
    pub archive_search_folders: Vec<PathBuf>,
    /// File formats of each saved figure, `--figure-formats LIST` for a lesson with figures. Default `[Svg]`.
    ///
    /// The list holds distinct formats and always SVG, because the figure index shows the SVG files. With the
    /// Cargo feature `figure-export`, `Png` adds a PNG copy of each SVG, written next to the SVG with the same
    /// stem at the default scale of `FigureExporter::write_png` ([`RunOutput::write_svg`]). No build writes `Pdf`: no PDF converter
    /// matches the SVG renderer of `designopt-plotting` (see `FigureFormat::is_available`). SVG is the default,
    /// because PNG needs an optional renderer and the system fonts.
    ///
    /// `--figure-formats LIST` takes the names `svg`, `png`, and `pdf`, separated by commas without spaces.
    /// [`RunOptions::accept`] and, for a list set in code, [`RunOptions::start`] return an input error, before
    /// anything is created, for an empty or unknown name, a repeated name, a list without `svg`, `png` in a
    /// build without the feature, and `pdf`.
    pub figure_formats: Vec<FigureFormat>,
    /// Embed the CMU Serif glyphs that each saved SVG uses (`SvgPlot::with_embedded_font`), `--embed-fonts` for a
    /// lesson with figures. Default false: an SVG names its fonts only, so a viewer without CMU Serif shows a
    /// fallback font. An embedded SVG looks the same in every viewer and is about 20 to 40 kB larger.
    pub embed_fonts: bool,
    /// True after `--no-save` or `--output`, so a second choice of the save location is an input error.
    save_choice_read: bool,
    /// True after `--figure-formats`, so a second list is an input error.
    figure_formats_read: bool,
}

impl RunOptions {
    /// Return the options of a plain run for the lesson `name` with the given `capabilities`.
    ///
    /// The run saves below `RESULTS`, shows its figures when it has any, and retains no diagnostics.
    /// It shows and records library records at level `Warn` and above, archives no input file, and saves its
    /// figures as SVG only. No file or folder is created.
    pub fn new(name: &str, capabilities: Capabilities) -> Self {
        Self {
            name: name.to_owned(),
            capabilities,
            diagnostics: false,
            results_folder: Some(PathBuf::from("RESULTS")),
            show: capabilities.figures,
            animate: None,
            save_gifs: cfg!(feature = "gif-export"),
            log_level: log::LevelFilter::Warn,
            archive_files: Vec::new(),
            archive_search_folders: vec![PathBuf::from(".")],
            figure_formats: vec![FigureFormat::Svg],
            embed_fonts: false,
            save_choice_read: false,
            figure_formats_read: false,
        }
    }

    /// Configure an optimization lesson with replay controls and optional diagnostics.
    pub fn optimization(name: &str, diagnostics: bool) -> Self {
        let mut options = Self::new(
            name,
            Capabilities {
                diagnostics,
                figures: true,
            },
        );
        options.animate = Some(true);
        options
    }

    /// Read one common option, so a lesson with its own options can delegate the common ones.
    ///
    /// `argument` is the current command-line word. `following` yields the later words; the function takes the
    /// value of `--output` or `--figure-formats` from it and leaves it unchanged otherwise.
    /// Return `Ok(true)` when `argument` is a common option of this lesson and was applied, and `Ok(false)` when it
    /// is not, for example a lesson option or an unknown word. A lesson rejects a word that neither it nor this
    /// function accepts.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for `--output` without a directory, a second `--no-save` or `--output`, `--figure-formats`
    /// without a list, a second `--figure-formats`, and a list that breaks the rules of
    /// [`RunOptions::figure_formats`].
    pub fn accept<T: Into<OsString>>(
        &mut self,
        argument: impl AsRef<OsStr>,
        following: &mut impl Iterator<Item = T>,
    ) -> Result<bool> {
        let argument = argument.as_ref();
        let chooses_save = argument == "--no-save" || argument == "--output";
        if chooses_save && self.save_choice_read {
            return Err(DesignOptError::InvalidInput(
                "give at most one of --no-save and --output DIRECTORY, once".into(),
            ));
        }
        if argument == "--diagnostics" && self.capabilities.diagnostics {
            self.diagnostics = true;
        } else if argument == "--no-show" && self.capabilities.figures {
            self.show = false;
        } else if argument == "--static" && self.animate.is_some() {
            self.animate = Some(false);
        } else if argument == "--no-gif" && self.animate.is_some() {
            self.save_gifs = false;
        } else if argument == "--embed-fonts" && self.capabilities.figures {
            self.embed_fonts = true;
        } else if argument == "--no-save" {
            self.results_folder = None;
        } else if argument == "--output" {
            let directory: OsString = following
                .next()
                .ok_or_else(|| {
                    DesignOptError::InvalidInput("--output requires a directory".into())
                })?
                .into();
            // A missing value must not consume the next option, for example `--output --no-save`.
            if directory.to_string_lossy().starts_with("--") {
                return Err(DesignOptError::InvalidInput(format!(
                    "--output requires a directory, not the option {directory:?}"
                )));
            }
            self.results_folder = Some(PathBuf::from(directory));
        } else if argument == "--figure-formats" && self.capabilities.figures {
            if self.figure_formats_read {
                return Err(DesignOptError::InvalidInput(
                    "give --figure-formats at most once".into(),
                ));
            }
            let list: OsString = following
                .next()
                .ok_or_else(|| {
                    DesignOptError::InvalidInput(
                        "--figure-formats requires a comma-separated list, for example svg,png"
                            .into(),
                    )
                })?
                .into();
            self.figure_formats = parse_figure_formats(&list.to_string_lossy())?;
            self.figure_formats_read = true;
        } else {
            return Ok(false);
        }
        self.save_choice_read |= chooses_save;
        Ok(true)
    }

    /// Return the common options of this lesson as text for messages,
    /// for example `--diagnostics, --no-show, --figure-formats LIST, --embed-fonts, --no-save, or --output DIRECTORY`.
    pub fn accepted_options(&self) -> String {
        let mut options = Vec::new();
        if self.capabilities.diagnostics {
            options.push("--diagnostics");
        }
        if self.capabilities.figures {
            options.extend(["--no-show", "--figure-formats LIST", "--embed-fonts"]);
        }
        if self.animate.is_some() {
            options.extend(["--static", "--no-gif"]);
        }
        options.extend(["--no-save", "--output DIRECTORY"]);
        let last = options.pop().unwrap_or_default();
        match options.len() {
            1 => format!("{} or {last}", options[0]),
            _ => format!("{}, or {last}", options.join(", ")),
        }
    }

    /// Read `arguments` (the command-line words without the program name) for a lesson without its own options.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a word that is not a common option of this lesson, and the errors of
    /// [`RunOptions::accept`].
    pub fn parse<T: Into<OsString>>(
        mut self,
        arguments: impl IntoIterator<Item = T>,
    ) -> Result<Self> {
        let mut arguments = arguments.into_iter().map(Into::<OsString>::into);
        while let Some(argument) = arguments.next() {
            if !self.accept(&argument, &mut arguments)? {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown argument {argument:?}; this lesson accepts {}",
                    self.accepted_options()
                )));
            }
        }
        Ok(self)
    }

    /// Return the help text of this lesson: `usage`, an empty line, and one line for each common option that the
    /// lesson accepts.
    ///
    /// `usage` names the lesson, for example with the first sentence of its file header. A lesson with its own
    /// options ends `usage` with an empty line and one line for each of its options, so its options come before
    /// the common ones.
    ///
    /// The text has no final line break. The option lines are `--diagnostics` (only with the capability
    /// `diagnostics`), `--no-show` (only with figures), `--no-save`, `--output DIRECTORY`,
    /// `--figure-formats LIST` and `--embed-fonts` (only with figures), and `--help, -h`. Each option fills a column of 30
    /// characters before its effect. The text offers exactly the common options that [`RunOptions::accept`]
    /// takes for this lesson.
    pub fn help_text(&self, usage: &str) -> String {
        let mut options = Vec::new();
        if self.capabilities.diagnostics {
            options.push((
                "--diagnostics",
                "Retain optional algorithm evidence and print selected records",
            ));
        }
        if self.capabilities.figures {
            options.push((
                "--no-show",
                "Save the run folder and index.html, but do not open the viewer",
            ));
        }
        if self.animate.is_some() {
            options.push((
                "--static",
                "Save still figures only, without sliders or GIFs",
            ));
            options.push(("--no-gif", "Keep sliders and skip GIF export"));
        }
        options.push(("--no-save", "Write no file. Without files, nothing opens"));
        options.push((
            "--output DIRECTORY",
            "Create the run folder below DIRECTORY instead of RESULTS",
        ));
        if self.capabilities.figures {
            options.push((
                "--figure-formats LIST",
                "Save each figure in the formats of LIST: svg (default), or svg,png with the figure-export feature",
            ));
            options.push((
                "--embed-fonts",
                "Embed the used CMU Serif glyphs in each SVG, so every viewer shows the same font",
            ));
        }
        options.push(("--help, -h", "Print this text and start no run"));
        let mut text = format!("{usage}\n");
        for (option, effect) in options {
            text.push_str(&format!("\n{option:<29} {effect}"));
        }
        text
    }

    /// Read the process arguments of the lesson `name`, which has no options of its own.
    ///
    /// `name` is the run name (lessons pass `env!("CARGO_BIN_NAME")`), `capabilities` the common options that the
    /// lesson uses, and `usage` the first lines of the help text (see [`RunOptions::help_text`]).
    ///
    /// Return `Ok(None)` when any process word is `--help` or `-h`. The function then prints
    /// [`help_text(usage)`](Self::help_text) to standard output and checks no other word, so a help request never
    /// starts a run, even beside an unknown word. No run folder records the help text.
    /// Otherwise return `Ok(Some(options))` with the options of [`RunOptions::parse`]. No file is created.
    ///
    /// # Errors
    ///
    /// The errors of [`RunOptions::parse`], for example for an option outside `capabilities`.
    pub fn from_env(name: &str, capabilities: Capabilities, usage: &str) -> Result<Option<Self>> {
        Self::new(name, capabilities).read_env(usage)
    }

    /// Read lesson arguments or print help and return None.
    ///
    /// # Errors
    ///
    /// See [`RunOptions::parse`] for invalid options.
    pub fn read_env(self, usage: &str) -> Result<Option<Self>> {
        let options = self;
        let words: Vec<OsString> = std::env::args_os().skip(1).collect();
        if words.iter().any(|word| word == "--help" || word == "-h") {
            println!("{}", options.help_text(usage));
            return Ok(None);
        }
        options.parse(words).map(Some)
    }

    /// Start the run: create the run folder, copy the archive files, open the console record, install the
    /// run logger, and print `Run folder: PATH` first.
    ///
    /// First, before anything is created, the function checks the rules of [`figure_formats`](Self::figure_formats).
    /// With PNG requested (feature `figure-export`) and a run folder, it loads the system
    /// fonts once for the PNG copies; a machine without any font gives the warning record
    /// `no system font was found, so the PNG copies of the figures show no text`.
    ///
    /// With `results_folder` `Some`, the steps are:
    ///
    /// 1. Check every name of [`archive_files`](Self::archive_files) before anything is created. For each name, the
    ///    first folder of [`archive_search_folders`](Self::archive_search_folders) that holds it as a file supplies it.
    ///    A name that no folder holds is missing; the run skips it.
    /// 2. Create the run folder, then copy each found file to `ARCHIVE_FOLDER/NAME` in the run folder.
    ///    `Files` is created only when a file is copied.
    /// 3. Create `Console Output.txt`, install the run logger with [`log_level`](Self::log_level), and print the folder line.
    /// 4. Write the warning record `archive file NAME was not found` for each missing name.
    ///    The default level `Warn` shows and records it; a lesson that sets `Off` or `Error` hides it.
    ///
    /// With `results_folder` `None` (`--no-save`), the function creates nothing, checks and copies no archive file,
    /// installs the run logger for the console only, and prints no folder line.
    ///
    /// The run logger is the one `log` backend of the process. It prints each record at or above `log_level` as
    /// `LEVEL target: message` and appends the line to `Console Output.txt` of every active run. When another
    /// backend was installed first, the function keeps it and its threshold, and library records do not reach
    /// the transcript. Nothing restores the process threshold after a run.
    ///
    /// An archive copy keeps the file content and its permissions, not its time stamps.
    /// Return the [`RunOutput`] that the lesson uses for its console lines, figures, and final step.
    ///
    /// # Errors
    ///
    /// - Before anything is created: `InvalidInput` for figure formats that break the rules of
    ///   [`figure_formats`](Self::figure_formats).
    /// - Before the run folder exists: `InvalidInput` for an archive name that is absolute, empty, or contains
    ///   `..`; for a found file that resolves outside its search folder, for example through a link; and for two
    ///   found names with the same destination, compared without letter case as on the Windows and macOS file
    ///   systems. `Io` when a found archive file cannot be resolved.
    /// - `InvalidInput` or `Io` when the run folder cannot be created.
    /// - `Io` when a copy fails; the function then removes the new run folder.
    /// - `Io` when `Console Output.txt` cannot be created; the run folder then stays.
    pub fn start(self) -> Result<RunOutput> {
        let started = Instant::now();
        check_figure_formats(&self.figure_formats)?;
        let mut transcript = Transcript::default();
        let mut missing = Vec::new();
        let folder = match &self.results_folder {
            Some(parent) => {
                let archive =
                    find_archive_files(&self.archive_files, &self.archive_search_folders)?;
                missing = archive.missing;
                let folder = create_run_folder(parent, &self.name)?;
                // The copy comes before the transcript opens, so the removal never meets an open file.
                if let Err(error) = copy_archive_files(&folder, &archive.found) {
                    let _ = std::fs::remove_dir_all(&folder);
                    return Err(error);
                }
                let path = folder.join(CONSOLE_OUTPUT_FILE);
                let file = File::create(&path).map_err(|error| {
                    DesignOptError::Io(format!("create {}: {error}", path.display()))
                })?;
                transcript.file = Some(file);
                Some(folder)
            }
            None => None,
        };
        let transcript = Arc::new(Mutex::new(transcript));
        run_log::register(&transcript);
        run_log::install(self.log_level);
        // The PNG copies need the system fonts. They load once per run, and only for a run that saves.
        #[cfg(feature = "figure-export")]
        let exporter = (folder.is_some() && self.figure_formats.contains(&FigureFormat::Png))
            .then(FigureExporter::new);
        let output = RunOutput {
            name: self.name,
            diagnostics: self.diagnostics,
            figures: self.capabilities.figures,
            show: self.show,
            animate: self.animate.unwrap_or(false),
            #[cfg(feature = "gif-export")]
            save_gifs: self.save_gifs,
            embed_fonts: self.embed_fonts,
            folder,
            transcript,
            started,
            #[cfg(feature = "figure-export")]
            exporter,
        };
        if let Some(folder) = &output.folder {
            output.say(format_args!("Run folder: {}", folder.display()));
        }
        for name in &missing {
            log::warn!("archive file {} was not found", name.display());
        }
        #[cfg(feature = "figure-export")]
        if output
            .exporter
            .as_ref()
            .is_some_and(|exporter| exporter.font_faces() == 0)
        {
            log::warn!("no system font was found, so the PNG copies of the figures show no text");
        }
        Ok(output)
    }
}

/// Read the comma-separated figure formats of `--figure-formats`, such as `svg,png`.
///
/// Input: the list text, with the names `svg`, `png`, and `pdf` and no spaces.
/// Output: the formats in list order, after the checks of [`check_figure_formats`].
/// Errors (`InvalidInput`): an empty or unknown name, and the errors of [`check_figure_formats`].
fn parse_figure_formats(list: &str) -> Result<Vec<FigureFormat>> {
    let mut formats = Vec::new();
    for name in list.split(',') {
        let format = FigureFormat::from_name(name).ok_or_else(|| {
            DesignOptError::InvalidInput(format!(
                "unknown figure format {name:?}; --figure-formats takes svg, png, and pdf"
            ))
        })?;
        formats.push(format);
    }
    check_figure_formats(&formats)?;
    Ok(formats)
}

/// Check a list of figure formats: distinct formats, SVG included, and every format available in this build
/// (`FigureFormat::is_available`).
///
/// Errors (`InvalidInput`): a repeated format, a list without SVG, PNG without the feature `figure-export`, and PDF
/// in every build.
fn check_figure_formats(formats: &[FigureFormat]) -> Result<()> {
    for (index, format) in formats.iter().enumerate() {
        if formats[..index].contains(format) {
            return Err(DesignOptError::InvalidInput(format!(
                "--figure-formats names {} twice",
                format.as_str()
            )));
        }
    }
    if !formats.contains(&FigureFormat::Svg) {
        return Err(DesignOptError::InvalidInput(
            "--figure-formats must include svg; the figure index shows SVG files".into(),
        ));
    }
    for format in formats {
        if format.is_available() {
            continue;
        }
        return Err(DesignOptError::InvalidInput(match format {
            FigureFormat::Pdf => "--figure-formats pdf needs a PDF backend, and DesignOptRs has none: no release of \
                 the PDF converter svg2pdf reads the SVG tree of the resvg 0.50 renderer; svg is available, and png \
                 with the figure-export feature"
                .into(),
            _ => format!(
                "--figure-formats {} needs the figure-export feature: cargo run --features figure-export ...",
                format.as_str()
            ),
        }));
    }
    Ok(())
}

/// The archive files of a run, after the checks of [`RunOptions::start`] and before any copy.
struct ArchivePlan {
    /// Each found file: its canonical source path and its destination below [`ARCHIVE_FOLDER`].
    found: Vec<(PathBuf, PathBuf)>,
    /// The requested names that no search folder holds, in request order.
    missing: Vec<PathBuf>,
}

/// Check the archive names and find each file in the first search folder that holds it.
///
/// Inputs: the requested relative names and the ordered search folders. Output: the found files with their
/// destinations (the normal components of the name, so `./a.csv` becomes `a.csv`) and the missing names.
/// The function reads only file metadata and creates nothing.
/// Errors: an input error for a name that is absolute, empty, or contains `..`; for a found file whose canonical
/// path lies outside the canonical search folder; and for two found names whose destinations differ only in
/// letter case. An I/O error when a found file or its folder cannot be canonicalized.
fn find_archive_files(names: &[PathBuf], folders: &[PathBuf]) -> Result<ArchivePlan> {
    let mut plan = ArchivePlan {
        found: Vec::new(),
        missing: Vec::new(),
    };
    let mut destinations = HashSet::new();
    for name in names {
        let relative = name
            .components()
            .all(|component| matches!(component, Component::Normal(_) | Component::CurDir));
        let named = name
            .components()
            .any(|component| matches!(component, Component::Normal(_)));
        if !relative || !named {
            return Err(DesignOptError::InvalidInput(format!(
                "archive file names must be relative and may not traverse parents: {name:?}"
            )));
        }
        let canonical = |path: &Path| {
            std::fs::canonicalize(path).map_err(|error| {
                DesignOptError::Io(format!("resolve archive file {}: {error}", path.display()))
            })
        };
        let mut source = None;
        for folder in folders {
            let candidate = folder.join(name);
            if !candidate.is_file() {
                continue;
            }
            let file = canonical(&candidate)?;
            if !file.starts_with(canonical(folder)?) {
                return Err(DesignOptError::InvalidInput(format!(
                    "archive file {name:?} resolves outside its search folder"
                )));
            }
            source = Some(file);
            break;
        }
        let Some(source) = source else {
            plan.missing.push(name.clone());
            continue;
        };
        let destination: PathBuf = name
            .components()
            .filter(|component| matches!(component, Component::Normal(_)))
            .collect();
        // Names that differ only in letter case name one file on the Windows and macOS file systems.
        let key = destination
            .components()
            .map(|component| component.as_os_str().to_string_lossy().to_lowercase())
            .collect::<Vec<_>>()
            .join("/");
        if !destinations.insert(key) {
            return Err(DesignOptError::InvalidInput(format!(
                "archive file {name:?} is requested twice"
            )));
        }
        plan.found.push((source, destination));
    }
    Ok(plan)
}

/// Copy each found archive file to `ARCHIVE_FOLDER/DESTINATION` in the run folder and create its parent folders.
///
/// Inputs: the new run folder and the found files of [`find_archive_files`]. Output: nothing.
/// No folder is created when no file is found. Errors: an I/O error that names the failed folder or file.
fn copy_archive_files(run_folder: &Path, found: &[(PathBuf, PathBuf)]) -> Result<()> {
    for (source, destination) in found {
        let target = run_folder.join(ARCHIVE_FOLDER).join(destination);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|error| {
                DesignOptError::Io(format!("create {}: {error}", parent.display()))
            })?;
        }
        std::fs::copy(source, &target).map_err(|error| {
            DesignOptError::Io(format!(
                "copy archive file {} to {}: {error}",
                source.display(),
                target.display()
            ))
        })?;
    }
    Ok(())
}

/// The open console record of a run and its first write failure.
#[derive(Debug, Default)]
struct Transcript {
    /// `Console Output.txt` of the run folder. `None` without a run folder, after a write failure,
    /// or after [`RunOutput::finish`].
    file: Option<File>,
    /// Description of the first failed write. [`RunOutput::finish`] returns it as an error.
    error: Option<String>,
}

impl Transcript {
    /// Append one complete line to `Console Output.txt`, when the file is open.
    ///
    /// The first failed write closes the file and keeps its description, so the record stops there and
    /// [`RunOutput::finish`] returns the failure. The caller holds the transcript lock and prints the line.
    fn append(&mut self, line: &str) {
        let failure = match self.file.as_mut() {
            Some(file) => file.write_all(line.as_bytes()).err(),
            None => None,
        };
        if let Some(error) = failure {
            self.file = None;
            self.error = Some(format!("record console output: {error}"));
        }
    }
}

/// The output of one started run: its optional run folder, its console record, and its show choice.
///
/// Create it with [`RunOptions::start`]. Print every console line through [`RunOutput::say`] or the
/// [`say!`] macro: each line goes to the console and to `Console Output.txt` of the run folder.
/// Save figures with [`RunOutput::write_svg`] and the structured results with [`RunOutput::write_results`].
/// Call [`RunOutput::finish`] at the end of the run to write and open the figure index.
///
/// With PNG in [`RunOptions::figure_formats`] (feature `figure-export`), the output also holds the PNG writer
/// with the system fonts, loaded once for the run.
///
/// The methods take `&self`, so a progress closure and the rest of a lesson can share one output.
/// An internal lock keeps the record in console order, also when several threads print.
/// The run logger appends the progress records of the libraries under the same lock (see [`RunOptions::start`]).
/// Lines printed with `println!` instead, and the error message of a failed `main`, are not recorded.
#[derive(Debug)]
pub struct RunOutput {
    /// Run name, used in the title of the figure index.
    name: String,
    /// Copy of [`RunOptions::diagnostics`].
    diagnostics: bool,
    /// Copy of [`Capabilities::figures`].
    figures: bool,
    /// Copy of [`RunOptions::show`].
    show: bool,
    animate: bool,
    #[cfg(feature = "gif-export")]
    save_gifs: bool,
    /// Copy of [`RunOptions::embed_fonts`].
    embed_fonts: bool,
    /// The new run folder, or `None` with `--no-save`.
    folder: Option<PathBuf>,
    /// Console record, locked for each line. The run logger holds a weak reference to it.
    transcript: Arc<Mutex<Transcript>>,
    /// Start of [`RunOptions::start`]. [`RunOutput::write_results`] measures the elapsed time from it.
    started: Instant,
    /// Writer of the PNG copies, when the run saves and [`RunOptions::figure_formats`] holds PNG.
    #[cfg(feature = "figure-export")]
    exporter: Option<FigureExporter>,
}

/// Print one line and append it to `Console Output.txt` of the run, like `println!`.
///
/// `say!(out)` writes an empty line. `say!(out, "format {}", value)` takes the arguments of `format!`.
/// `out` is a [`RunOutput`] or a reference to one. See [`RunOutput::say`].
#[macro_export]
macro_rules! say {
    ($out:expr) => {
        $out.say("")
    };
    ($out:expr, $($argument:tt)*) => {
        $out.say(::std::format_args!($($argument)*))
    };
}

impl RunOutput {
    /// Save a still SVG and replay every recorded frame in the run index.
    ///
    /// The stem identifies the figure. The initial zero-based frame sets both the
    /// still and the slider position. Static output renders only that frame.
    /// A run without a folder skips rendering.
    ///
    /// # Errors
    ///
    /// Invalid frame index, rendering failure or output error.
    pub fn write_replay(
        &self,
        stem: &str,
        count: usize,
        initial: usize,
        mut render: impl FnMut(usize) -> Result<SvgPlot>,
    ) -> Result<()> {
        let Some(folder) = self.folder() else {
            return Ok(());
        };
        if initial >= count
            || stem.is_empty()
            || !stem
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        {
            return Err(DesignOptError::InvalidInput(
                "Invalid replay name or initial frame.".into(),
            ));
        }
        let still = format!("{stem}.svg");
        if !self.animate || count == 1 {
            return self.write_svg(&still, &render(initial)?);
        }
        let options = designopt_plotting::animation::AnimationOptions {
            initial_frame: Some(initial),
            title: stem.replace('_', " "),
            ..Default::default()
        };
        #[cfg(feature = "gif-export")]
        let mut gif = if self.save_gifs {
            use designopt_plotting::animation::GifWriter;
            Some(GifWriter::create(
                folder.join(format!("{stem}.gif")),
                options.frames_per_second,
                &Default::default(),
            )?)
        } else {
            None
        };
        designopt_plotting::animation::write_frame_sequence(folder, stem, count, &options, |k| {
            let plot = render(k)?;
            if k == initial {
                self.write_svg(&still, &plot)?;
            }
            #[cfg(feature = "gif-export")]
            if let Some(writer) = &mut gif {
                writer.write_frame(&plot)?;
            }
            if self.embed_fonts {
                plot.with_embedded_font()
            } else {
                Ok(plot)
            }
        })?;
        #[cfg(feature = "gif-export")]
        if let Some(writer) = gif {
            writer.finish()?;
        }
        Ok(())
    }

    /// Return true when the lesson retains algorithm history and prints diagnostic records (`--diagnostics`).
    pub fn diagnostics(&self) -> bool {
        self.diagnostics
    }

    /// Return true unless `--no-show` was given, for a lesson with figures.
    /// The figure index opens only when the run also saves, because the index is a file.
    pub fn shows_figures(&self) -> bool {
        self.show
    }

    /// Return the absolute path of the run folder, or `None` when the run saves nothing (`--no-save`).
    /// Lessons write other result files, such as tables, into this folder.
    pub fn folder(&self) -> Option<&Path> {
        self.folder.as_deref()
    }

    /// Print `text` and a line end, and append the same line to `Console Output.txt`.
    ///
    /// The line reaches the console at once, so progress lines keep their timing.
    /// The function does not fail: the first failed append stops the record, and
    /// [`RunOutput::finish`] then returns that failure. The console output continues.
    pub fn say(&self, text: impl Display) {
        let line = format!("{text}\n");
        // A thread that panicked while printing leaves a usable record, so a poisoned lock is accepted.
        let mut transcript = self
            .transcript
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        print!("{line}");
        transcript.append(&line);
    }

    /// Save `plot` as `file_name` in the run folder and print its path and item counts.
    ///
    /// `file_name` is a relative path that ends in `.svg`, such as `truss.svg` or `cases/case-1.svg`.
    /// Missing subfolders are created. Without a run folder (`--no-save`), the function writes nothing.
    /// With [`RunOptions::embed_fonts`], the file holds the used CMU Serif glyphs (`SvgPlot::with_embedded_font`).
    /// The console line is `SVG: PATH (N items; M skipped)` with `SvgPlot::plotted` and `SvgPlot::skipped`.
    /// When the figure culls back faces of closed surfaces, which `N` counts, the line adds
    /// `; K hidden back faces not drawn` (`SvgPlot::hidden_back_faces`) before the parenthesis closes.
    ///
    /// With PNG in [`RunOptions::figure_formats`] (feature `figure-export`), the function then writes the PNG copy
    /// with the same stem at the default scale of `FigureExporter::write_png` (2 raster pixels per SVG pixel, or the
    /// scale that puts the shorter side of the copy at 600 or 1000 pixels) and prints `PNG: PATH (WxH pixels)`. A
    /// failed PNG copy does not stop the run: the function prints `PNG: PATH not written: ERROR` and returns `Ok`,
    /// because the SVG file, the figure itself, is written.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the lesson does not declare figures, or when `file_name` is not a relative `.svg` path
    /// inside the run folder. `Io` when writing the SVG file fails.
    pub fn write_svg(&self, file_name: &str, plot: &SvgPlot) -> Result<()> {
        if !self.figures {
            return Err(DesignOptError::InvalidInput(format!(
                "{} declares no figures; set Capabilities::figures to save {file_name}",
                self.name
            )));
        }
        let relative = Path::new(file_name);
        let inside = relative
            .components()
            .all(|component| matches!(component, Component::Normal(_)));
        let is_svg = relative
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("svg"));
        if !inside || !is_svg {
            return Err(DesignOptError::InvalidInput(format!(
                "SVG file name {file_name:?} must be a relative .svg path inside the run folder"
            )));
        }
        let Some(folder) = &self.folder else {
            return Ok(());
        };
        let path = folder.join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|error| {
                DesignOptError::Io(format!("create {}: {error}", parent.display()))
            })?;
        }
        if self.embed_fonts {
            plot.with_embedded_font()?.write(&path)?;
        } else {
            plot.write(&path)?;
        }
        // Culled back faces count as items; the line adds how many of them the file leaves out.
        let hidden = if plot.hidden_back_faces > 0 {
            format!("; {} hidden back faces not drawn", plot.hidden_back_faces)
        } else {
            String::new()
        };
        self.say(format_args!(
            "SVG: {} ({} items; {} skipped{hidden})",
            path.display(),
            plot.plotted,
            plot.skipped
        ));
        #[cfg(feature = "figure-export")]
        if let Some(exporter) = &self.exporter {
            let png = path.with_extension(FigureFormat::Png.as_str());
            let copy = || -> Result<String> {
                let [width, height] = exporter.write_png(plot, &png, None)?;
                Ok(format!("PNG: {} ({width}x{height} pixels)", png.display()))
            };
            // The SVG file, the figure itself, is written, so a failed copy is reported and the run goes on.
            match copy() {
                Ok(line) => self.say(line),
                Err(error) => self.say(format_args!("PNG: {} not written: {error}", png.display())),
            }
        }
        Ok(())
    }

    /// Write `Results.json` into the run folder. Without a run folder, write nothing.
    ///
    /// Inputs: `settings` and `results`, two JSON objects with the settings and the numerical outcomes of the
    /// run. Build every float with the helpers of [`run_results`] ([`run_results::number`],
    /// [`run_results::optional_number`], [`run_results::numbers`], [`run_results::matrix`]), every count with
    /// `serde_json::Value::from(usize)`, and every missing value with [`run_results::unavailable`].
    ///
    /// Behavior: the function first builds and checks the whole document with
    /// [`run_results::run_results_document`], also without a run folder, so a `--no-save` run still checks its
    /// values. The envelope holds the run name, `implementation = "DesignOptRs"`, and the seconds since
    /// [`RunOptions::start`], measured at this call. With a run folder, the function writes the text
    /// (`serde_json::to_string_pretty`, two-space indentation, sorted keys, one final newline) to
    /// `.Results.json.tmp`, renames it to `Results.json`, and prints `Results: <path>`. The rename replaces an
    /// existing file, also on Windows, so a second call replaces the file atomically: a reader sees the old
    /// file or the new file, never a partial one. A lesson writes the file after its figures, as its last
    /// result file; [`RunOutput::finish`] writes `index.html` later.
    ///
    /// This is [`RunOutput::write_results_as`] with the file name [`run_results::RUN_RESULTS_FILE`].
    ///
    /// # Errors
    ///
    /// The `InvalidInput` errors of [`run_results::run_results_document`] (a `null` value, a misused key `state`,
    /// a `settings` or `results` value that is not an object), before any file is written. `Io`, naming the path,
    /// when the write or the rename fails; the temporary file is removed first, and a previous `Results.json`
    /// stays unchanged.
    pub fn write_results(
        &self,
        settings: serde_json::Value,
        results: serde_json::Value,
    ) -> Result<()> {
        self.write_results_as(run_results::RUN_RESULTS_FILE, settings, results)
    }

    /// Write a results file of the format of `Results.json` under another plain file name into the run folder,
    /// such as the checkpoint `checkpoint-product-1.json` of a long study. Without a run folder, write nothing.
    ///
    /// Inputs: `file_name`, a plain JSON file name: it ends in `.json`, has a nonempty stem before `.json`, and
    /// holds none of `/`, `\`, and `:` on every system (`/` and `\` are separators on Windows, and `:` names a
    /// drive or, inside a name such as `ab:c.json`, an alternate data stream); `settings` and `results` as for
    /// [`RunOutput::write_results`].
    ///
    /// Behavior: the function first checks the name, before it builds the document and before any file
    /// operation, so a rejected name writes nothing. Then it behaves as [`RunOutput::write_results`]: it builds
    /// and checks the document (also without a run folder), stages the text in `.<file_name>.tmp`, renames it to
    /// `<file_name>`, and prints `Results: <path>`. The run name and the elapsed time of the envelope are those of
    /// the run.
    ///
    /// # Errors
    ///
    /// `InvalidInput("file_name must be a plain .json file name")` for another name, and the errors of
    /// [`RunOutput::write_results`].
    pub fn write_results_as(
        &self,
        file_name: &str,
        settings: serde_json::Value,
        results: serde_json::Value,
    ) -> Result<()> {
        let plain = file_name
            .strip_suffix(".json")
            .is_some_and(|stem| !stem.is_empty())
            && !file_name.contains(['/', '\\', ':']);
        if !plain {
            return Err(DesignOptError::InvalidInput(
                "file_name must be a plain .json file name".into(),
            ));
        }
        let elapsed_seconds = self.started.elapsed().as_secs_f64();
        let document =
            run_results::run_results_document(&self.name, elapsed_seconds, settings, results)?;
        let Some(folder) = &self.folder else {
            return Ok(());
        };
        let text = serde_json::to_string_pretty(&document)
            .map_err(|error| DesignOptError::Io(format!("encode {file_name}: {error}")))?
            + "\n";
        let path = folder.join(file_name);
        let staged = folder.join(format!(".{file_name}.tmp"));
        let published = std::fs::write(&staged, text)
            .map_err(|error| DesignOptError::Io(format!("write {}: {error}", staged.display())))
            .and_then(|()| {
                designopt_core::rename_staged(&staged, &path).map_err(|error| {
                    DesignOptError::Io(format!(
                        "replace {} with {}: {error}",
                        path.display(),
                        staged.display()
                    ))
                })
            });
        if let Err(error) = published {
            let _ = std::fs::remove_file(&staged);
            return Err(error);
        }
        self.say(format_args!("Results: {}", path.display()));
        Ok(())
    }

    /// End the run: write the figure index of a saved run and open it unless `--no-show` was given.
    ///
    /// When the run folder holds at least one SVG file, the function writes `index.html` there and
    /// prints its path. The index lists every SVG file below the run folder through relative links.
    /// When showing, the default viewer opens the index without blocking. A viewer that does not start
    /// prints a note and does not fail the run. Without SVG files or without a run folder, nothing opens.
    ///
    /// The function then closes `Console Output.txt`, so later library records do not reach it.
    ///
    /// # Errors
    ///
    /// `Io` when the index cannot be written, or when a line could not be appended to `Console Output.txt`
    /// during the run.
    pub fn finish(self) -> Result<()> {
        if let Some(folder) = &self.folder {
            let timestamp = folder
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            let title = format!("{} ({timestamp})", self.name);
            if let Some(index) = write_gallery_index(folder, &title)? {
                self.say(format_args!("Figure index: {}", index.display()));
                if self.show
                    && let Err(error) = open_in_default_viewer(&index)
                {
                    self.say(format_args!(
                        "Note: the figure index did not open ({error}). Open the file above manually."
                    ));
                }
            }
        }
        let mut transcript = self
            .transcript
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        transcript.file = None;
        match transcript.error.take() {
            Some(error) => Err(DesignOptError::Io(error)),
            None => Ok(()),
        }
    }
}

/// Fixed loading and material data for a rectangular cantilever beam.
/// All values use metres, newtons, pascals, and kilograms per cubic metre.
#[derive(Debug, Clone, Copy)]
pub struct BeamParameters {
    /// Positive length from the fixed support to the tip, in metres.
    pub length: f64,
    /// Nonnegative downward force at the free tip, in newtons.
    pub force: f64,
    /// Positive Young's modulus, in pascals.
    pub young_modulus: f64,
    /// Positive material density, in kilograms per cubic metre.
    pub density: f64,
}

impl Default for BeamParameters {
    /// Return a one-metre steel beam with a 1000-newton tip force.
    fn default() -> Self {
        Self {
            length: 1.0,
            force: 1000.0,
            young_modulus: 210e9,
            density: 7850.0,
        }
    }
}

impl BeamParameters {
    /// Map finite `[width, height]` rows, in metres, to `[mass, tip deflection, peak stress]`.
    ///
    /// Outputs use kilograms, metres, and pascals. A row with a nonpositive dimension gets positive infinity in
    /// every column, which rejects it. The response has no physical feasibility columns.
    ///
    /// A rectangular section has area `b*h` and second moment of area `b*h^3/12`.
    /// Linear beam theory gives deflection `F*L^3/(3*E*I)` and stress `6*F*L/(b*h^2)`.
    /// These formulas assume small deflection, linear elasticity, and a slender beam under a static tip load.
    /// They do not assess local buckling, joints, fatigue, or material yield after plastic deformation.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a sample matrix without two finite columns, and for a nonpositive or nonfinite length,
    /// modulus, or density, or a negative or nonfinite force. `Numerical` when a response of a positive row is
    /// not finite.
    pub fn map(&self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        if samples.ncols() != 2 || samples.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "beam samples require two finite columns: width and height".into(),
            ));
        }
        if [self.length, self.young_modulus, self.density]
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
            || !self.force.is_finite()
            || self.force < 0.0
        {
            return Err(DesignOptError::InvalidInput("beam parameters require positive finite length, modulus, density, and nonnegative finite force".into()));
        }
        let mut measures = Array2::zeros((samples.nrows(), 3));
        for (sample, mut response) in samples.rows().into_iter().zip(measures.rows_mut()) {
            let (width, height) = (sample[0], sample[1]);
            if width <= 0.0 || height <= 0.0 {
                response.fill(f64::INFINITY);
                continue;
            }
            response[0] = self.density * width * height * self.length;
            response[1] = 4.0 * self.force * self.length.powi(3)
                / (self.young_modulus * width * height.powi(3));
            response[2] = 6.0 * self.force * self.length / (width * height.powi(2));
            if response.iter().any(|value| !value.is_finite()) {
                return Err(DesignOptError::Numerical(
                    "beam response is not representable for these dimensions".into(),
                ));
            }
        }
        MappingResponse::new(measures, Array2::zeros((samples.nrows(), 0)))
    }
}

/// Return the dimensionless unit-disk deficit `x^2 + y^2 - 1` for each finite two-column row.
///
/// Nonpositive deficits satisfy the inclusive circular requirement. There are no physical feasibility
/// requirements. A circle provides an analytic reference for sampled regions: its largest axis-aligned
/// inscribed square has area two.
///
/// # Errors
///
/// `InvalidInput` for a sample matrix without two finite columns.
pub fn unit_disk(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    if samples.ncols() != 2 || samples.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "unit-disk samples require two finite dimensionless columns".into(),
        ));
    }
    let deficits = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        samples[(row, 0)].powi(2) + samples[(row, 1)].powi(2) - 1.0
    });
    DesignEvaluation::new(deficits, Array2::zeros((samples.nrows(), 0)))
}

/// Map finite `[force_1, force_2, mass, distance_1, distance_2]` rows to three crash measures.
///
/// Inputs use newtons, kilograms, and metres; the shared impact `speed` uses metres per second.
/// Return `[energy balance, peak acceleration, deformation order]` in joules, metres per second squared, and
/// newtons. The response has no physical feasibility columns.
///
/// The energy balance subtracts available constant-force absorption work from initial kinetic energy.
/// A negative balance means absorption margin. It does not mean negative physical kinetic energy.
/// Newton's second law gives peak acceleration `max(force_1, force_2) / mass`.
/// The order signal `force_1 - force_2` is nonpositive when the first structure collapses first.
/// This static energy model does not resolve crash dynamics. Near zero, cancellation limits balance-sign accuracy.
///
/// # Errors
///
/// `InvalidInput` for a sample matrix without five finite columns, a negative or nonfinite speed, a negative
/// force or distance, or a nonpositive mass. `Numerical` when a response is not finite.
pub fn crash_measures(samples: ArrayView2<'_, f64>, speed: f64) -> Result<MappingResponse> {
    if samples.ncols() != 5
        || samples.iter().any(|value| !value.is_finite())
        || !speed.is_finite()
        || speed < 0.0
    {
        return Err(DesignOptError::InvalidInput(
            "crash model requires five finite columns and nonnegative finite speed".into(),
        ));
    }
    let mut measures = Array2::zeros((samples.nrows(), 3));
    for (sample, mut response) in samples.rows().into_iter().zip(measures.rows_mut()) {
        let (force_1, force_2, mass, distance_1, distance_2) =
            (sample[0], sample[1], sample[2], sample[3], sample[4]);
        if force_1 < 0.0 || force_2 < 0.0 || mass <= 0.0 || distance_1 < 0.0 || distance_2 < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "crash masses must be positive; forces and crush distances must be nonnegative"
                    .into(),
            ));
        }
        response[0] = 0.5 * mass * speed.powi(2) - force_1 * distance_1 - force_2 * distance_2;
        response[1] = force_1.max(force_2) / mass;
        response[2] = force_1 - force_2;
        if response.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Numerical(
                "crash response is outside the finite arithmetic range".into(),
            ));
        }
    }
    MappingResponse::new(measures, Array2::zeros((samples.nrows(), 0)))
}
