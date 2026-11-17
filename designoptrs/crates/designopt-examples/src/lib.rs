//! Small physical models and the run output shared by the native learning path.
//!
//! Read `README.md`, then execute the lessons under `src/bin` in learning order.
//! Algorithms remain in each lesson. This crate calls only native Rust components.
//!
//! A plain run of a lesson saves its results and shows its figures. [`RunOptions`] reads the command
//! options, and [`RunOutput`] holds the run folder, records the console lines, saves SVG figures,
//! and opens the figure index at the end. Tests and qualification opt out with `--no-save`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::{OsStr, OsString};
use std::fmt::Display;
use std::fs::File;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use designopt_core::{DesignEvaluation, DesignOptError, MappingResponse, Result};
use designopt_plotting::SvgPlot;
use designopt_plotting::output::{create_run_folder, open_in_default_viewer, write_gallery_index};
use ndarray::{Array2, ArrayView2};

pub mod bayesian;
pub mod bead;
pub mod beam_point;
pub mod continuous_area_stiffness;
pub mod crash_xray;
pub mod global_compensation;
pub mod progress_blocks;
pub mod uav_product_family;
pub mod uav_seed_search;

/// Name of the file in each run folder that records the console lines of the run.
pub const CONSOLE_OUTPUT_FILE: &str = "Console Output.txt";

/// The optional command-line options that a lesson uses.
///
/// Every lesson accepts `--no-save` and `--output DIRECTORY`. These two fields admit the other options.
/// An option that a lesson does not use is an input error, so no option is silently ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// The lesson can retain algorithm history, so it accepts `--diagnostics`.
    pub diagnostics: bool,
    /// The lesson draws figures, so it accepts `--no-show` and can call [`RunOutput::write_svg`].
    pub figures: bool,
}

/// Command options of one run. Reading them creates no file or folder.
///
/// The defaults give the behavior of a plain run: save the results into a new run folder
/// `RESULTS/NAME/YYYY-MM-DD_HH-MM-SS` below the current folder, and open the figures at the end.
/// The options change one default each:
///
/// - `--diagnostics` retains algorithm history and prints selected diagnostic records.
/// - `--no-show` saves the figures but does not open them.
/// - `--no-save` writes no file. Without files, there is also nothing to open.
/// - `--output DIRECTORY` uses DIRECTORY instead of `RESULTS` as the parent of the run folder.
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
    pub diagnostics: bool,
    /// Parent of the run folder. Default `Some("RESULTS")`, which is relative to the current folder.
    /// `None` writes no file.
    pub results_folder: Option<PathBuf>,
    /// Open the figure index of a saved run at its end. Default true for a lesson with figures.
    pub show: bool,
    /// True after `--no-save` or `--output`, so a second choice of the save location is an input error.
    save_choice_read: bool,
}

impl RunOptions {
    /// Return the options of a plain run for the lesson `name` with the given `capabilities`.
    ///
    /// The run saves below `RESULTS`, shows its figures when it has any, and retains no diagnostics.
    /// No file or folder is created.
    pub fn new(name: &str, capabilities: Capabilities) -> Self {
        Self {
            name: name.to_owned(),
            capabilities,
            diagnostics: false,
            results_folder: Some(PathBuf::from("RESULTS")),
            show: capabilities.figures,
            save_choice_read: false,
        }
    }

    /// Read one common option, so a lesson with its own options can delegate the common ones.
    ///
    /// Inputs: `argument` is the current command-line word. `following` yields the later words;
    /// the function takes the DIRECTORY of `--output` from it and leaves it unchanged otherwise.
    /// Output: `Ok(true)` when `argument` is a common option of this lesson and was applied,
    /// `Ok(false)` when it is not, for example a lesson option or an unknown word.
    /// A lesson rejects a word that neither it nor this function accepts.
    ///
    /// Errors: an input error for `--output` without a directory, and for a second `--no-save`
    /// or `--output`.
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
        } else {
            return Ok(false);
        }
        self.save_choice_read |= chooses_save;
        Ok(true)
    }

    /// Return the common options of this lesson as text for messages,
    /// for example `--diagnostics, --no-show, --no-save, or --output DIRECTORY`.
    pub fn accepted_options(&self) -> String {
        let mut options = Vec::new();
        if self.capabilities.diagnostics {
            options.push("--diagnostics");
        }
        if self.capabilities.figures {
            options.push("--no-show");
        }
        options.extend(["--no-save", "--output DIRECTORY"]);
        let last = options.pop().unwrap_or_default();
        match options.len() {
            1 => format!("{} or {last}", options[0]),
            _ => format!("{}, or {last}", options.join(", ")),
        }
    }

    /// Read `arguments` (the command-line words without the program name) for a lesson without its own options.
    /// Return the changed options, or an input error for a word that is not a common option of this lesson.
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

    /// Read the process arguments of the lesson `name`, which has no options of its own.
    /// Return the options, or an input error for an option outside `capabilities`. No file is created.
    pub fn from_env(name: &str, capabilities: Capabilities) -> Result<Self> {
        Self::new(name, capabilities).parse(std::env::args_os().skip(1))
    }

    /// Start the run: create the run folder, open its console record, and print `Run folder: PATH` first.
    ///
    /// With `results_folder` `None`, the function creates nothing and prints no folder line.
    /// Output: the [`RunOutput`] that the lesson uses for its console lines, figures, and final step.
    /// Errors: an input or I/O error when the run folder or `Console Output.txt` cannot be created.
    pub fn start(self) -> Result<RunOutput> {
        let mut transcript = Transcript::default();
        let folder = match &self.results_folder {
            Some(parent) => {
                let folder = create_run_folder(parent, &self.name)?;
                let path = folder.join(CONSOLE_OUTPUT_FILE);
                let file = File::create(&path).map_err(|error| {
                    DesignOptError::Io(format!("create {}: {error}", path.display()))
                })?;
                transcript.file = Some(file);
                Some(folder)
            }
            None => None,
        };
        let output = RunOutput {
            name: self.name,
            diagnostics: self.diagnostics,
            figures: self.capabilities.figures,
            show: self.show,
            folder,
            transcript: Mutex::new(transcript),
        };
        if let Some(folder) = &output.folder {
            output.say(format_args!("Run folder: {}", folder.display()));
        }
        Ok(output)
    }
}

/// The open console record of a run and its first write failure.
#[derive(Debug, Default)]
struct Transcript {
    /// `Console Output.txt` of the run folder. `None` without a run folder or after a write failure.
    file: Option<File>,
    /// Description of the first failed write. [`RunOutput::finish`] returns it as an error.
    error: Option<String>,
}

/// The output of one started run: its optional run folder, its console record, and its show choice.
///
/// Create it with [`RunOptions::start`]. Print every console line through [`RunOutput::say`] or the
/// [`say!`] macro: each line goes to the console and to `Console Output.txt` of the run folder.
/// Call [`RunOutput::finish`] at the end of the run to write and open the figure index.
///
/// The methods take `&self`, so a progress closure and the rest of a lesson can share one output.
/// An internal lock keeps the record in console order, also when several threads print.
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
    /// The new run folder, or `None` with `--no-save`.
    folder: Option<PathBuf>,
    /// Console record, locked for each line.
    transcript: Mutex<Transcript>,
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
    /// Return true when the lesson retains algorithm history and prints diagnostic records (`--diagnostics`).
    pub fn diagnostics(&self) -> bool {
        self.diagnostics
    }

    /// Return true unless `--no-show` was given, for a lesson with figures.
    /// The figure index opens only when the run also saves, because the index is a file.
    pub fn shows_figures(&self) -> bool {
        self.show
    }

    /// Return the run folder, or `None` when the run saves nothing (`--no-save`).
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
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        print!("{line}");
        let failure = match transcript.file.as_mut() {
            Some(file) => file.write_all(line.as_bytes()).err(),
            None => None,
        };
        if let Some(error) = failure {
            transcript.file = None;
            transcript.error = Some(format!("record console output: {error}"));
        }
    }

    /// Save `plot` as `file_name` in the run folder and print its path and item counts.
    ///
    /// `file_name` is a relative path that ends in `.svg`, such as `truss.svg` or `cases/case-1.svg`.
    /// Missing subfolders are created. Without a run folder (`--no-save`), the function writes nothing.
    /// Errors: an input error when the lesson does not declare figures, or when `file_name` is not a
    /// relative `.svg` path inside the run folder. An I/O error when writing fails.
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
        plot.write(&path)?;
        self.say(format_args!(
            "SVG: {} ({} items; {} skipped)",
            path.display(),
            plot.plotted,
            plot.skipped
        ));
        Ok(())
    }

    /// End the run: write the figure index of a saved run and open it unless `--no-show` was given.
    ///
    /// When the run folder holds at least one SVG file, the function writes `index.html` there and
    /// prints its path. The index lists every SVG file below the run folder through relative links.
    /// When showing, the default viewer opens the index without blocking. A viewer that does not start
    /// prints a note and does not fail the run. Without SVG files or without a run folder, nothing opens.
    ///
    /// Errors: an I/O error when the index cannot be written, or when a line could not be appended to
    /// `Console Output.txt` during the run.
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
        let transcript = self
            .transcript
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match transcript.error {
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
    /// Outputs use kilograms, metres, and pascals. Nonpositive dimensions explicitly reject a row with positive infinity.
    /// Positive parameters and finite representable arithmetic are required. No physical-feasibility channels are added.
    ///
    /// A rectangular section has area `b*h` and second moment of area `b*h^3/12`.
    /// Linear beam theory gives deflection `F*L^3/(3*E*I)` and stress `6*F*L/(b*h^2)`.
    /// These formulas assume small deflection, linear elasticity, and a slender beam under a static tip load.
    /// They do not assess local buckling, joints, fatigue, or material yield after plastic deformation.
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
/// Nonpositive deficits satisfy the inclusive circular requirement. There are no physical-feasibility requirements.
/// A circle provides an analytic reference for sampled regions: its largest axis-aligned inscribed square has area two.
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
/// Inputs use newtons, kilograms, and metres. Shared impact speed uses metres per second.
/// Forces, distances, and speed must be nonnegative. Mass must be positive.
/// Return `[energy balance, peak acceleration, deformation order]` in joules, metres per second squared, and newtons.
/// Invalid input or nonfinite computed responses return a typed error. Physical-feasibility columns are absent.
///
/// The energy balance subtracts available constant-force absorption work from initial kinetic energy.
/// A negative balance means absorption margin. It does not mean negative physical kinetic energy.
/// Newton's second law gives peak acceleration `max(force_1, force_2) / mass`.
/// The order signal `force_1 - force_2` is nonpositive when the first structure collapses first.
/// This static energy model does not resolve crash dynamics. Near zero, cancellation limits balance-sign accuracy.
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
