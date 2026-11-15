//! Small physical models and command options shared by the native learning path.
//!
//! Read `README.md`, then execute the lessons under `src/bin` in learning order.
//! Algorithms remain in each lesson. This crate calls only native Rust components.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;

use designopt_core::{DesignEvaluation, DesignOptError, MappingResponse, Result};
use designopt_plotting::SvgPlot;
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

/// Optional diagnostic retention and file output for one command invocation.
/// No option opens a window. Omitting `output_directory` prevents file output.
#[derive(Debug, Clone, Default)]
pub struct LessonOptions {
    /// Retain algorithm history and print selected diagnostic records.
    pub diagnostics: bool,
    /// Write native SVG files into this directory, when the lesson has a plot.
    pub output_directory: Option<PathBuf>,
}

impl LessonOptions {
    /// Read `--diagnostics` and `--output DIRECTORY` from process arguments, for a lesson that uses both.
    /// Return an input error for unknown arguments or a missing output directory.
    pub fn from_env() -> Result<Self> {
        Self::from_env_for(true, true)
    }

    /// Read the command options of a lesson that uses only some of them.
    /// `uses_diagnostics` admits `--diagnostics`. `writes_output` admits `--output DIRECTORY`.
    /// An option that the lesson does not use is an input error, so no parsed option is ignored.
    pub fn from_env_for(uses_diagnostics: bool, writes_output: bool) -> Result<Self> {
        let mut options = Self::default();
        let mut arguments = std::env::args_os().skip(1);
        while let Some(argument) = arguments.next() {
            if argument == "--diagnostics" && uses_diagnostics {
                options.diagnostics = true;
            } else if argument == "--output" && writes_output {
                let directory = arguments.next().ok_or_else(|| {
                    DesignOptError::InvalidInput("--output requires a directory".into())
                })?;
                options.output_directory = Some(PathBuf::from(directory));
            } else {
                let accepted = match (uses_diagnostics, writes_output) {
                    (true, true) => "use --diagnostics or --output DIRECTORY",
                    (true, false) => "this lesson accepts only --diagnostics",
                    (false, true) => "this lesson accepts only --output DIRECTORY",
                    (false, false) => "this lesson accepts no options",
                };
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown argument {argument:?}; {accepted}"
                )));
            }
        }
        Ok(options)
    }

    /// Save a supplied SVG under the optional output directory and print its path.
    /// Create the directory if needed. Return an I/O error if the write fails.
    pub fn write_svg(&self, filename: &str, plot: &SvgPlot) -> Result<()> {
        if let Some(directory) = &self.output_directory {
            std::fs::create_dir_all(directory)
                .map_err(|error| DesignOptError::Io(error.to_string()))?;
            let path = directory.join(filename);
            plot.write(&path)?;
            println!(
                "SVG: {} ({} items; {} skipped)",
                path.display(),
                plot.plotted,
                plot.skipped
            );
        }
        Ok(())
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
