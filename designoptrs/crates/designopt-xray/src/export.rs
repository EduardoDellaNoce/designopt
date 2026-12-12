//! Export validated current evidence using native CSV, XLSX, SVG, and versioned JSON records.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::projection::{ProjectionResultForm, ProjectionResultWire};
use crate::{
    ConfigurationStamp, ConfigurationStatus, LineStyleCode, LineStyleOptions, MarkerCode,
    MarkerCriterion, MarkerStyleOptions, OptimizationResult, PaintColor, Projection,
    ProjectionResult, Result, XRayConfig, XRayDomain, XRayError, XRaySession,
};
use designopt_io::ZipLimits;
use designopt_io::workbook::{CellValue, Sheet, WorkbookData, WorkbookLimits, encode_xlsx};
use designopt_plotting::style::{
    BAD_COLOR, FigureColumn, FigureShape, MarkerShape, NEUTRAL_COLOR, figure_size,
};
use designopt_plotting::{
    AxesOptions, FigureOptions, LegendOptions, LineOptions, MarkerOptions, ProjectionData,
    ProjectionStyle, SvgPlot, TextOptions, projection_svg,
};
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

/// The version of the portable session form that `session_json` writes and `from_session_json` reads.
///
/// Version 5 writes stored observations once: in the session `configuration`. A stored
/// projection record holds the deficits and labels of every stored row once, and each panel
/// holds only its source row indices (see `ProjectionResult`). The configuration of the
/// projection record leaves the observations out, and the reader takes them from the session
/// configuration. Other versions are rejected.
const SESSION_SCHEMA_VERSION: u32 = 5;

/// Data rows of one results sheet: the XLSX grid holds 1,048,576 rows, and the first row is the header.
const WORKSHEET_DATA_ROWS: usize = 1_048_575;
/// Columns of the XLSX grid.
const WORKSHEET_COLUMNS: usize = 16_384;
/// Characters (Unicode code points) of one XLSX text cell.
const TEXT_CELL_CHARACTERS: usize = 32_767;

/// The read form of a portable session. Numerical declarations include the owned model or stored observation source.
#[derive(Deserialize)]
struct SessionArchive {
    schema_version: u32,
    configuration: XRayConfig,
    projections: Option<ProjectionResultWire>,
    optimization: Option<OptimizationResult>,
    optimization_configuration: Option<ConfigurationStamp>,
}

/// Borrow retained evidence while exporting, without cloning optional native diagnostic arrays.
#[derive(Serialize)]
struct SessionArchiveRef<'a> {
    schema_version: u32,
    configuration: &'a XRayConfig,
    projections: Option<ProjectionResultForm<'a>>,
    optimization: Option<&'a OptimizationResult>,
    optimization_configuration: Option<&'a ConfigurationStamp>,
    projection_freshness: ConfigurationStatus,
    optimization_freshness: ConfigurationStatus,
}

/// Return a copy of `configuration` without stored observations. A session file writes the
/// projection configuration in this form, because the session configuration holds the
/// observations. The observations are shared, so the copy copies no stored row.
fn without_observations(configuration: &XRayConfig) -> XRayConfig {
    let mut detached = configuration.clone();
    detached.sample_data = None;
    detached
}

// The native window draws these layers; the SVG exports draw the styled projection instead.

/// Color of a physically infeasible row.
#[cfg(feature = "gui")]
pub(crate) const INFEASIBLE_COLOR: [u8; 3] = [125, 135, 150];
/// Color of a row with a rejected model or stored response.
#[cfg(feature = "gui")]
pub(crate) const REJECTED_COLOR: [u8; 3] = [245, 175, 55];
/// Color of a valid row: good performance, physically feasible, and not rejected.
#[cfg(feature = "gui")]
pub(crate) const VALID_COLOR: [u8; 3] = [34, 136, 51];

/// One independent drawing layer of a projection row.
/// The categories are separate diagnostics. A row can belong to several, for example infeasible and violated.
#[cfg(feature = "gui")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SampleLayer {
    /// The row violates a physical feasibility requirement.
    Infeasible,
    /// The row violates a performance requirement and carries that requirement's color.
    Violated,
    /// The response is rejected, with a deficit of positive infinity.
    Rejected,
    /// The row is good, physically feasible, and not rejected.
    Valid,
}

#[cfg(feature = "gui")]
impl SampleLayer {
    /// Drawing order: infeasible, violated, rejected, valid.
    /// Later layers are drawn on top, so a violated or rejected marker stays visible on an infeasible row.
    pub(crate) const DRAWING_ORDER: [Self; 4] = [
        Self::Infeasible,
        Self::Violated,
        Self::Rejected,
        Self::Valid,
    ];

    /// Return the color if `index` belongs to this layer, otherwise `None`.
    /// A rejected row has no violated marker, because rejection is not a finite requirement violation.
    /// With the common bad class (`marker_criterion` `None`), every violated row has the shared bad color
    /// `designopt_plotting::style::BAD_COLOR`.
    pub(crate) fn color(
        self,
        projection: &Projection,
        index: usize,
        config: &XRayConfig,
    ) -> Option<[u8; 3]> {
        let labels = projection.row_labels(index);
        let rejected = labels.model_rejected;
        let infeasible = !labels.is_physically_feasible;
        match self {
            Self::Infeasible => infeasible.then_some(INFEASIBLE_COLOR),
            Self::Violated => {
                labels.violated_requirement.filter(|_| !rejected).map(|q| {
                    match config.marker_criterion {
                        Some(_) => config.quantities[q].violation_color,
                        None => designopt_plotting::style::BAD_COLOR,
                    }
                })
            }
            Self::Rejected => rejected.then_some(REJECTED_COLOR),
            Self::Valid => {
                (labels.is_good_performance && !infeasible && !rejected).then_some(VALID_COLOR)
            }
        }
    }
}

impl XRaySession {
    /// Render one current projection as a self-contained SVG: the styled projection of
    /// [`projection_svg_with_style`](Self::projection_svg_with_style) at `width` by `height`
    /// pixels, with the export style of the configuration.
    ///
    /// The export style is [`projection_style`] without its check of the window-only display
    /// options, which this figure does not draw. So a bundle export never fails because of a
    /// window option.
    ///
    /// # Errors
    ///
    /// [`XRayError::StaleResult`] without current projections, `InvalidInput` for a panel index outside the
    /// retained evidence, and the plotting errors for resource limits.
    pub fn projection_svg(
        &self,
        projection_index: usize,
        width: u32,
        height: u32,
    ) -> Result<SvgPlot> {
        if !self.projections_current() {
            return Err(XRayError::StaleResult);
        }
        let result = self
            .projection_result
            .as_ref()
            .expect("current projections exist");
        projection_svg_of(
            self.domain.config(),
            result,
            projection_index,
            width,
            height,
        )
    }

    /// Render one current projection as an SVG with a caller style.
    ///
    /// Inputs: `projection_index`, a retained panel; `style`, the appearance of the projection
    /// figure (see [`designopt_plotting::ProjectionStyle`]; [`projection_style`] gives the colors,
    /// texts, and display options of the configuration); `figure`, the title, size, and row limit;
    /// `axes`, the axis labels and limits.
    /// When `style.axes_labels` is `None`, the axes take the labels of the pair's variables, with
    /// a subscript such as `F_1` or `d_{1c}` written as plain text (`F₁`, `d1c`). Without explicit
    /// limits, the axes span the design-space bounds of the pair and 2 % of their span on each
    /// side, so a mark on a bound stays whole. With an empty `figure.title`, the title states the
    /// evidence of the solution box: how many samples (stored points) inside the box are good
    /// (valid, with physical quantities). For stored rows, these are the rows inside the box in
    /// every variable. A caption note, after the notes of `style`, states what the projection
    /// samples (for stored rows, how many points it shows), the box bounds of the pair, that the
    /// samples are evidence and not proof, and which violated requirement a bad sample shows.
    /// Above 1500 rows, the marks overlap: the note says so, and, when `style.box_shares` is
    /// `None` and the box holds rows, the legend lists the share of each class inside the solution
    /// box.
    ///
    /// Output: the SVG of [`designopt_plotting::projection_svg`] with the projection rows, their
    /// labels (`Projection::row_labels`), the design and solution-box bounds of the pair, and
    /// `physical_feasibility_required` true when the configuration has physical quantities.
    /// With the common bad class (`marker_criterion` `None`), every violated row belongs to the
    /// first requirement class, which [`projection_style`] names "Bad design". This merge does not
    /// change [`XRaySession::projection_svg`] or the file exports.
    ///
    /// # Errors
    ///
    /// [`XRayError::StaleResult`] without current projections, `InvalidInput` for an invalid
    /// panel index, and the plotting errors of [`designopt_plotting::projection_svg`].
    pub fn projection_svg_with_style(
        &self,
        projection_index: usize,
        style: &ProjectionStyle,
        figure: &FigureOptions,
        axes: &AxesOptions,
    ) -> Result<SvgPlot> {
        if !self.projections_current() {
            return Err(XRayError::StaleResult);
        }
        let result = self
            .projection_result
            .as_ref()
            .expect("current projections exist");
        styled_projection_svg_of(
            self.domain.config(),
            result,
            projection_index,
            style,
            figure,
            axes,
        )
    }

    /// Encode current projections as a quoted CSV table with full designs, labels, deficits, and available raw measures.
    /// Header names include quantity names and channel type. Signed infinity remains explicit text.
    ///
    /// # Errors
    ///
    /// [`XRayError::StaleResult`] without current projections.
    pub fn results_csv(&self) -> Result<Vec<u8>> {
        if !self.projections_current() {
            return Err(XRayError::StaleResult);
        }
        let result = self
            .projection_result
            .as_ref()
            .expect("current projections exist");
        Ok(results_csv_of(self.domain.config(), result))
    }

    /// Encode the session as versioned JSON: the configuration, the projections, and the optimization evidence.
    ///
    /// The JSON keeps the optimization metrics and leaves out the detailed native optimization arrays
    /// ([`XRaySession::export_diagnostics`] writes those).
    ///
    /// # Errors
    ///
    /// [`XRayError::StaleResult`] when retained projection or optimization evidence is not current, so one file
    /// never mixes inputs.
    pub fn session_json(&self) -> Result<Vec<u8>> {
        if (self.projection_result.is_some() && !self.projections_current())
            || (self.optimization_result.is_some() && !self.optimization_current())
        {
            return Err(XRayError::StaleResult);
        }
        let detached = self
            .projection_result
            .as_ref()
            .map(|result| without_observations(&result.configuration));
        session_json_of(&SessionArchiveRef {
            schema_version: SESSION_SCHEMA_VERSION,
            configuration: self.domain.config(),
            projections: self
                .projection_result
                .as_ref()
                .zip(detached.as_ref())
                .map(|(result, configuration)| result.form(configuration)),
            optimization: self.optimization_result.as_ref(),
            optimization_configuration: self.optimization_configuration.as_ref(),
            projection_freshness: self.projections_configuration_status()?,
            optimization_freshness: self.optimization_configuration_status()?,
        })
    }

    /// Copy the evidence of one bundle export: the current configuration, the projections, the
    /// optimization evidence without its detailed native arrays, and both freshness records.
    ///
    /// The freshness checks run here, once for the whole bundle. The projection arrays are shared, not copied
    /// (see [`Projection`]), so the copy costs no pass over the rows. The copy describes the session at this
    /// moment; later edits do not change it. [`BundleEvidence::write`] then builds and writes the files of
    /// [`export_bundle`](Self::export_bundle), on any thread.
    ///
    /// # Errors
    ///
    /// [`XRayError::StaleResult`] without current projections, or with retained optimization evidence that is
    /// not current.
    pub fn bundle_evidence(&self) -> Result<BundleEvidence> {
        if !self.projections_current()
            || (self.optimization_result.is_some() && !self.optimization_current())
        {
            return Err(XRayError::StaleResult);
        }
        Ok(BundleEvidence {
            projection_freshness: self.projections_configuration_status()?,
            optimization_freshness: self.optimization_configuration_status()?,
            configuration: self.domain.config().clone(),
            projections: self
                .projection_result
                .clone()
                .expect("current projections exist"),
            optimization: self.optimization_result.as_ref().map(portable_optimization),
            optimization_configuration: self.optimization_configuration.clone(),
        })
    }

    /// Restore a version 5 session from JSON bytes, with a fresh process-local identity and no executable model.
    ///
    /// The configuration takes the caller `limits` instead of the archived ones. The deadline is a work setting,
    /// so another deadline keeps the restored evidence current. The projection record takes the
    /// stored observations of the session configuration; its producing stamp holds their digest
    /// ([`ObservationDigest`](crate::ObservationDigest)), so a file cannot claim other observations. The archived
    /// declared collaborator inputs ([`InputSnapshot`](crate::InputSnapshot)) are kept as records. Bind a model
    /// before a new computation.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for invalid `limits` or `input_limits`, more than `input_limits.maximum_bytes` bytes,
    ///   invalid JSON, a schema version other than 5, a configuration or projection record that fails validation
    ///   under `limits`, or optimization geometry or measures that do not match the configuration.
    /// - [`XRayError::StaleResult`] when the archived evidence does not belong to the archived configuration.
    pub fn from_session_json(
        bytes: &[u8],
        limits: &crate::XRayResourceLimits,
        input_limits: &crate::SessionInputLimits,
    ) -> Result<Self> {
        limits.validate()?;
        input_limits.validate()?;
        if bytes.len() > input_limits.maximum_bytes {
            return Err(XRayError::InvalidInput(
                "session input exceeds the independent maximum_bytes security limit".into(),
            ));
        }
        let mut archive: SessionArchive = serde_json::from_slice(bytes)
            .map_err(|e| XRayError::InvalidInput(format!("invalid session JSON: {e}")))?;
        if archive.schema_version != SESSION_SCHEMA_VERSION {
            return Err(XRayError::InvalidInput(
                "unsupported X-Ray session schema version".into(),
            ));
        }
        let archived_numerical_configuration = archive.configuration.numerical_configuration()?;
        if archive.optimization.is_some()
            && archive
                .optimization_configuration
                .as_ref()
                .is_none_or(|stamp| {
                    *stamp.numerical_configuration != *archived_numerical_configuration
                })
        {
            return Err(XRayError::StaleResult);
        }
        archive.configuration.limits = limits.clone();
        archive.configuration.validate()?;
        let session_observations = archive.configuration.sample_data.clone();
        let mut session = Self::new(XRayDomain::new(archive.configuration)?);
        let archived_inputs = archive.optimization_configuration.as_ref().or_else(|| {
            archive
                .projections
                .as_ref()
                .map(ProjectionResultWire::producing_configuration)
        });
        if let Some(inputs) = archived_inputs {
            session.domain.restore_input_snapshots(
                inputs.evaluator_inputs.clone(),
                inputs.sampler_inputs.clone(),
            )?;
        }
        let identity = session.domain.identity();
        if let Some(mut wire) = archive.projections {
            if wire.configuration.sample_data.is_none() {
                wire.configuration.sample_data = session_observations;
            }
            let mut p = wire.into_result()?;
            crate::session::validate_projections(&p)?;
            // The stamp texts hold the digest of the stored observations. This check computes the
            // digest of the imported observations again, so a file cannot claim other rows.
            if *p.configuration.stamp_configuration()? != *p.producing_configuration.configuration
                || *p.configuration.numerical_configuration()?
                    != *p.producing_configuration.numerical_configuration
                || *p.producing_configuration.numerical_configuration
                    != *archived_numerical_configuration
            {
                return Err(XRayError::StaleResult);
            }
            let mut admitted = p.configuration.clone();
            admitted.limits = limits.clone();
            admitted.validate()?;
            p.producing_configuration.domain_identity = identity;
            p.producing_configuration.domain_revision = session.domain.revision();
            session.projection_result = Some(p);
        }
        if let Some(optimization) = archive.optimization {
            let bounds = optimization.candidate_box()?;
            if bounds != session.domain.config().solution_box()?
                || !optimization.final_measure.is_finite()
                || optimization.final_measure < 0.0
                || !optimization.elapsed_seconds.is_finite()
                || optimization.elapsed_seconds < 0.0
            {
                return Err(XRayError::InvalidInput(
                    "imported optimization geometry or measures are inconsistent".into(),
                ));
            }
            optimization.configuration.validate()?;
            let mut admitted = optimization.configuration.clone();
            admitted.limits = limits.clone();
            admitted.validate()?;
            session.optimization_result = Some(optimization);
            let mut accepted = archive
                .optimization_configuration
                .ok_or(XRayError::StaleResult)?;
            accepted.domain_identity = identity;
            accepted.domain_revision = session.domain.revision();
            session.optimization_configuration = Some(accepted);
        }
        Ok(session)
    }

    /// Read a session file and restore it with [`from_session_json`](Self::from_session_json).
    ///
    /// The read stops after `input_limits.maximum_bytes + 1` bytes, so a large file costs bounded memory.
    ///
    /// # Errors
    ///
    /// `Io` when the file cannot be opened or read, and the errors of
    /// [`from_session_json`](Self::from_session_json).
    pub fn read_session(
        path: impl AsRef<Path>,
        limits: &crate::XRayResourceLimits,
        input_limits: &crate::SessionInputLimits,
    ) -> Result<Self> {
        limits.validate()?;
        input_limits.validate()?;
        let maximum = u64::try_from(input_limits.maximum_bytes)
            .ok()
            .and_then(|x| x.checked_add(1))
            .ok_or_else(|| {
                XRayError::InvalidInput(
                    "session byte limit requires a representable read sentinel".into(),
                )
            })?;
        let file = fs::File::open(path).map_err(io_error)?;
        let mut bytes = Vec::new();
        file.take(maximum)
            .read_to_end(&mut bytes)
            .map_err(io_error)?;
        Self::from_session_json(&bytes, limits, input_limits)
    }

    /// Write the table of [`results_csv`](Self::results_csv) to a new file.
    ///
    /// # Errors
    ///
    /// The errors of [`results_csv`](Self::results_csv). Then `Io` for an existing path, which stays unchanged,
    /// or for a write failure, which removes the incomplete file.
    pub fn export_csv(&self, path: impl AsRef<Path>) -> Result<()> {
        write_new(path.as_ref(), &self.results_csv()?)
    }
    /// Write the panel of [`projection_svg`](Self::projection_svg) to a new file.
    ///
    /// # Errors
    ///
    /// The errors of [`projection_svg`](Self::projection_svg). Then `Io` for an existing path, which stays
    /// unchanged, or for a write failure, which removes the incomplete file.
    pub fn export_svg(
        &self,
        path: impl AsRef<Path>,
        projection_index: usize,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let svg = self.projection_svg(projection_index, width, height)?.svg;
        write_new(path.as_ref(), svg.as_bytes())
    }
    /// Encode the current projections as an XLSX results workbook.
    ///
    /// Output: the workbook bytes. Sheet `Results` holds a header row and one row per projection row, panel by
    /// panel in the order of the projections, and rows in panel order (a stored panel: ascending source row).
    /// Rows continue on `Results 2`, `Results 3`, and so on after 1,048,575 data rows; each continuation sheet
    /// repeats the header. The columns are `projection` (the zero-based panel index), `x_variable` and `y_variable`
    /// (the names of the panel axes), one design column per variable (header: the variable name), `measure_<q>` per
    /// quantity when the projections retain raw performance measures, `deficit_<q>` per quantity (the raw
    /// normalized deficit, without activation), `classification` (`Rejected` if model rejected, else
    /// `PhysicallyInfeasible` if not physically feasible, else `Valid` if good, else `Bad`), and the Booleans
    /// `is_good_performance`, `is_physically_feasible`, `is_valid` (good, physically feasible, and not rejected),
    /// and `model_rejected`. A header that equals an earlier header after `to_lowercase` gets the first free suffix
    /// `_1`, `_2`, and so on. The last sheet, `Columns`, describes each results column: `column` (its header),
    /// `kind` (`projection`, `axis`, `design`, `measure`, `deficit`, or `label`), `source` (the variable or
    /// quantity name, or the reserved name), `index` (the zero-based variable or quantity index of a design,
    /// measure, or deficit column, else blank), and `unit` (the variable unit of a design column or the quantity
    /// unit of a measure column, else blank).
    ///
    /// Cells: a finite number is a numeric cell, and a nonfinite number is the text `inf`, `-inf`, or `nan`. Every
    /// name and unit is a text cell after the spreadsheet-safe rule of `results_csv` (an apostrophe before text that
    /// starts with `=`, `+`, `-`, `@`, a tab, or a line break after leading spaces), so a name such as `#N/A` never
    /// becomes an error value and a name such as `=y` never runs as a formula.
    ///
    /// An XLSX numeric cell cannot hold infinity or NaN, so these values become fixed texts that a reader can tell
    /// apart from a blank cell. A name that starts with the reserved marker of `designopt-io`
    /// (`__designopt_io_v1__:`) is written escaped. Memory: the cell table and the archive, which
    /// `rust_xlsxwriter` builds in memory, both stay in memory, about twice the table. No row limit applies.
    ///
    /// # Errors
    ///
    /// In this order:
    ///
    /// - `StaleResult` without current projections.
    /// - `InvalidInput("the results workbook holds at most 16,384 columns; this table has N")`.
    /// - `InvalidInput("the results workbook cannot store control characters; rename <text>")` for a header,
    ///   source, unit, or variable name with a C0 control character other than tab, line feed, and carriage return.
    /// - `InvalidInput("the results workbook holds at most 32,767 characters in a text cell; rename '<first 40
    ///   characters>...', which has N characters")` for a name or unit cell longer than an XLSX text cell after
    ///   the apostrophe rule, counted in Unicode code points.
    /// - The encoder error for an archive that needs ZIP64 addressing.
    pub fn results_workbook(&self) -> Result<Vec<u8>> {
        if !self.projections_current() {
            return Err(XRayError::StaleResult);
        }
        let result = self
            .projection_result
            .as_ref()
            .expect("current projections exist");
        let data = results_workbook_data(self.domain.config(), result, WORKSHEET_DATA_ROWS)?;
        Ok(encode_xlsx(&data, &results_workbook_limits(&data))?)
    }

    /// Write the workbook of [`results_workbook`](Self::results_workbook) to a new file.
    ///
    /// The memory use of [`results_workbook`](Self::results_workbook) applies.
    ///
    /// # Errors
    ///
    /// The errors of [`results_workbook`](Self::results_workbook) come first, so a rejected export creates no
    /// file. Then `Io` for an existing path, which stays unchanged, or for a write failure, which removes the
    /// incomplete file.
    pub fn export_results_workbook(&self, path: impl AsRef<Path>) -> Result<()> {
        write_new(path.as_ref(), &self.results_workbook()?)
    }

    /// Write the JSON of [`session_json`](Self::session_json) to a new file.
    ///
    /// # Errors
    ///
    /// The errors of [`session_json`](Self::session_json). Then `Io` for an existing path, which stays unchanged,
    /// or for a write failure, which removes the incomplete file.
    pub fn export_session(&self, path: impl AsRef<Path>) -> Result<()> {
        write_new(path.as_ref(), &self.session_json()?)
    }

    /// Create a new export directory with the results CSV, the session JSON, and one SVG per pair.
    ///
    /// The call is [`bundle_evidence`](Self::bundle_evidence) followed by [`BundleEvidence::write`]. Every file
    /// is built in memory first; each SVG panel is 640 by 453 pixels (the full-width ISO landscape shape), and taller when
    /// its note needs more lines. Then an owned staging directory beside
    /// `path` is filled and published through one rename, so a reader never sees a partial directory. Missing
    /// parent directories are created. Return the paths of the published files.
    ///
    /// # Errors
    ///
    /// The errors of [`bundle_evidence`](Self::bundle_evidence); the plotting and encoding errors of the files;
    /// `InvalidInput` for a path without a final name; and `Io` for an existing path or a failed write. An
    /// existing path is never overwritten, and a failure removes the staging directory.
    pub fn export_bundle(&self, path: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
        self.bundle_evidence()?.write(path)
    }
}

/// The evidence of one bundle export, copied by [`XRaySession::bundle_evidence`] at one moment.
///
/// It holds the current configuration, the projection result with shared arrays, the portable
/// optimization evidence, and both freshness records. It owns its values and is `Send`, so a
/// worker thread can write it while the window goes on. The written files equal those that
/// [`XRaySession::export_bundle`] writes for the session at the moment of the copy.
pub struct BundleEvidence {
    configuration: XRayConfig,
    projections: ProjectionResult,
    optimization: Option<OptimizationResult>,
    optimization_configuration: Option<ConfigurationStamp>,
    projection_freshness: ConfigurationStatus,
    optimization_freshness: ConfigurationStatus,
}

impl BundleEvidence {
    /// Create a new export directory as [`XRaySession::export_bundle`] does, from this copy.
    ///
    /// # Errors
    ///
    /// The errors of [`XRaySession::export_bundle`] after its freshness checks.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
        let path = path.as_ref();
        let detached = without_observations(&self.projections.configuration);
        let mut files = vec![
            (
                "results.csv".to_owned(),
                results_csv_of(&self.configuration, &self.projections),
            ),
            (
                "session.json".to_owned(),
                session_json_of(&SessionArchiveRef {
                    schema_version: SESSION_SCHEMA_VERSION,
                    configuration: &self.configuration,
                    projections: Some(self.projections.form(&detached)),
                    optimization: self.optimization.as_ref(),
                    optimization_configuration: self.optimization_configuration.as_ref(),
                    projection_freshness: self.projection_freshness.clone(),
                    optimization_freshness: self.optimization_freshness.clone(),
                })?,
            ),
        ];
        // The full-width landscape shape of the size table: about the 5.8-inch DesignOptPy export,
        // so the legend and the note print at their table sizes on a report page. The figure grows
        // taller when its note needs more lines.
        let [width, height] = figure_size(FigureShape::IsoLandscape, FigureColumn::Full);
        for i in 0..self.projections.projections.len() {
            let svg = projection_svg_of(&self.configuration, &self.projections, i, width, height)?
                .svg
                .into_bytes();
            files.push((format!("projection-{}.svg", i + 1), svg));
        }
        if path.exists() {
            return Err(XRayError::Io(
                "X-Ray export destination already exists".into(),
            ));
        }
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(io_error)?;
        let name = path.file_name().ok_or_else(|| {
            XRayError::InvalidInput("export destination requires a directory name".into())
        })?;
        static NEXT_STAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let staging = loop {
            let serial = NEXT_STAGE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let stage = parent.join(format!(
                ".{}.{}.{}.stage",
                name.to_string_lossy(),
                std::process::id(),
                serial
            ));
            match fs::create_dir(&stage) {
                Ok(()) => break stage,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(io_error(error)),
            }
        };
        let publish = (|| -> Result<Vec<PathBuf>> {
            let mut created = Vec::new();
            for (name, data) in files {
                write_new(&staging.join(&name), &data)?;
                created.push(path.join(name));
            }
            publish_directory(&staging, path).map_err(io_error)?;
            Ok(created)
        })();
        // The complete staging directory belongs to this call, including every failed writer path.
        if staging.exists() {
            fs::remove_dir_all(&staging).map_err(io_error)?;
        }
        let created = publish?;
        Ok(created)
    }
}

/// Rename a complete staging directory to its final path, and retry a refused rename for a short time.
///
/// Input: a staging directory that this call owns, and a destination path that did not exist.
/// Output: `Ok` after the rename, or the last rename error.
/// On Windows, the shared rule of [`designopt_core::rename_staged`] applies: a rename that fails with the
/// access-denied error or the sharing violation is tried again for up to 1.91 s. A file scanner or indexer
/// can briefly hold a newly written file open, and Windows then refuses the folder rename.
/// On other systems, a `PermissionDenied` error is tried again at most 20 times, 50 milliseconds apart (about
/// one second in total).
/// Any other error, or a refusal that lasts longer, is returned at once or after the last attempt.
fn publish_directory(staging: &Path, path: &Path) -> std::io::Result<()> {
    if cfg!(windows) {
        return designopt_core::rename_staged(staging, path);
    }
    const ATTEMPTS: u32 = 20;
    let mut attempt = 1;
    loop {
        match fs::rename(staging, path) {
            Err(error)
                if error.kind() == std::io::ErrorKind::PermissionDenied && attempt < ATTEMPTS =>
            {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            result => return result,
        }
    }
}

/// Copy optimization evidence without its detailed native arrays, which portable JSON omits.
fn portable_optimization(result: &OptimizationResult) -> OptimizationResult {
    OptimizationResult {
        producing_configuration: result.producing_configuration.clone(),
        configuration: result.configuration.clone(),
        candidate_lower: result.candidate_lower.clone(),
        candidate_upper: result.candidate_upper.clone(),
        options: result.options.clone(),
        seed: result.seed,
        random_algorithm: result.random_algorithm.clone(),
        evaluated_rows: result.evaluated_rows,
        evaluation_batches: result.evaluation_batches,
        n_iterations: result.n_iterations,
        termination_reason: result.termination_reason,
        final_measure: result.final_measure,
        elapsed_seconds: result.elapsed_seconds,
        iteration_history: result.iteration_history.clone(),
        diagnostics: None,
    }
}

/// Return the projection style of a configuration: its requirement classes and its display options.
///
/// The style starts from the default [`ProjectionStyle`]. The requirement colors are the
/// `violation_color` of each performance quantity, in configuration order, and the requirement
/// labels are their `violation_text`; a configuration without performance quantities keeps the
/// default palette. With the common bad class (`marker_criterion` `None`), the style has one
/// requirement class instead: the color `BAD_COLOR` and the label "Bad design".
/// [`XRaySession::projection_svg_with_style`] then draws every violated row in that class.
///
/// The display options `config.display` replace the layer defaults, key by key; a key that is
/// `None` keeps its layer default. Sizes are in Matplotlib points (1/72 inch), as in the window,
/// and pass into the style unchanged. The figure draws 100 pixels per inch, so a width of `w`
/// points draws `w * 100/72` pixels. `axes_labels` stays `None`, because the labels depend on the
/// pair.
///
/// - `plot_options_valid`, `plot_options_bad`, and `plot_options_physically_infeasible` style the
///   valid layer, the requirement and model-rejected layers, and the physically infeasible layer.
///   `marker` sets the shape. `s` sets the marker area in square points (`MarkerOptions::area`);
///   this area does not shrink with the row count. `linewidths` sets the outline width in points
///   (`MarkerOptions::edge_width`), which is also the stroke width of a `+` or `x`. `alpha` sets
///   the opacity of the marks.
/// - `facecolors` with a color draws a filled mark of that color. `edgecolors` can then be `none`
///   (no outline, also with `linewidths`; `MarkerOptions::outline` `Some(false)`) or the same
///   color. `facecolors` `none` draws an open mark, in the color of `edgecolors` when that key has
///   one. With `edgecolors` `none` too, the class draws no visible mark.
///   An open mark or a `+` or `x` mark with `linewidths` zero draws nothing, in the plot and in
///   the legend key.
/// - A `+` or `x` has no face area. It takes its face color and ignores `edgecolors`, with
///   `linewidths` as the stroke width. So `facecolors` `none` draws no `+` or `x`, and
///   `facecolors` with a color draws them in that color. Without `facecolors`, they take the
///   class color.
/// - `plot_options_intervals` and `plot_options_box` style the interval guides and the solution
///   box: `color`, `linewidth` (points), `linestyle` (solid, or the Matplotlib dash patterns of
///   `--`, `-.`, and `:`, in multiples of the width), and `alpha`. A `linestyle` of `none` or a
///   `linewidth` of zero hides those lines.
/// - `axis_labels_options` sets the size (`fontsize`, points) and the `color` of the two axis
///   labels, and `legend_options` sets the size (`fontsize`, points) of the legend entries. The
///   export applies no Display text scale of the window.
///
/// The figure draws each mark in one color, filled or as an outline, and it has none of the
/// interactive elements of the window. A key that the figure cannot draw is an error, not a
/// silent omission, so a styled export never differs from the requested style without a signal.
///
/// # Errors
///
/// `InvalidInput` for:
///
/// - the errors of [`XRayDisplayOptions::validate`](crate::XRayDisplayOptions::validate);
/// - an `edgecolors` without `facecolors`, or an `edgecolors` color that differs from the
///   `facecolors` color;
/// - a set window-only option: `draggable_lines_color` and `draggable_line_options` (the current
///   box), or `patch_relative_width`, `patch_alpha`, and `patch_options` (the selection patches).
///   Reset such an option to its default to draw a styled projection of the configuration.
pub fn projection_style(config: &XRayConfig) -> Result<ProjectionStyle> {
    let display = &config.display;
    display.validate()?;
    let window_only = [
        (
            "draggable_lines_color",
            display.draggable_lines_color.is_some(),
        ),
        (
            "draggable_line_options",
            display.draggable_line_options != Default::default(),
        ),
        (
            "patch_relative_width",
            display.patch_relative_width.is_some(),
        ),
        ("patch_alpha", display.patch_alpha.is_some()),
        ("patch_options", display.patch_options != Default::default()),
    ];
    if let Some((name, _)) = window_only.iter().find(|(_, set)| *set) {
        return Err(XRayError::InvalidInput(format!(
            "display option {name} styles the native window only; reset it to draw a styled projection"
        )));
    }
    export_style(config)
}

/// Return the style of [`projection_style`] without its check of the window-only options.
///
/// # Errors
///
/// The errors of [`projection_style`] except a set window-only option.
fn export_style(config: &XRayConfig) -> Result<ProjectionStyle> {
    let display = &config.display;
    display.validate()?;
    let mut style = ProjectionStyle {
        requirement_shapes: REQUIREMENT_SHAPES.to_vec(),
        engineering_ticks: true,
        outside_color: Some(OUTSIDE_COLOR),
        interval_label: "Box bounds".into(),
        box_label: "Solution box".into(),
        outside_label: "Outside the design space".into(),
        items: if config.sample_data.is_some() {
            "points"
        } else {
            "samples"
        },
        // The layout of a DesignOptPy single-projection export: a square plot with the legend
        // beside it, no grid, and the counts in the title and the notes.
        legend_beside: true,
        grid: false,
        ..ProjectionStyle::default()
    };
    if config.marker_criterion.is_none() {
        // One common class for every violated row.
        style.requirement_colors = vec![BAD_COLOR];
        style.requirement_labels = vec!["Bad design".into()];
    } else if !config.quantities.is_empty() {
        style.requirement_colors = config
            .quantities
            .iter()
            .map(|q| q.violation_color)
            .collect();
        style.requirement_labels = config.quantities.iter().map(requirement_label).collect();
    }
    style.valid_options = marker_options("plot_options_valid", &display.plot_options_valid)?;
    style.bad_options = marker_options("plot_options_bad", &display.plot_options_bad)?;
    style.infeasible_options = marker_options(
        "plot_options_physically_infeasible",
        &display.plot_options_physically_infeasible,
    )?;
    // A requirement shape is filled in its color, unless the configuration sets the faces.
    style.bad_options.filled = style.bad_options.filled.or(Some(true));
    // The class names start with a capital letter, as the other legend entries.
    let valid = if config.physical_quantities.is_empty() {
        "Good design"
    } else {
        "Valid design"
    };
    style.valid_options.label = Some(valid.into());
    // A filled circle with the area of a requirement shape (20 of the 30 square points of the
    // default dot), so no class looks more frequent only because its mark is larger, as in the
    // DesignOptPy window. A configured marker keeps its shape and size.
    if display.plot_options_valid.marker.is_none() {
        style.valid_options.shape = Some(MarkerShape::Circle);
        style.valid_options.filled = style.valid_options.filled.or(Some(true));
        style.valid_options.size = style.valid_options.size.or(Some(2.0 / 3.0));
    }
    // A thin edge in a darker shade of the fill keeps touching marks of one class apart, as in
    // the DesignOptPy window. A configured edge keeps its own rule.
    for (options, keys) in [
        (&mut style.valid_options, &display.plot_options_valid),
        (&mut style.bad_options, &display.plot_options_bad),
    ] {
        if keys.edgecolors.is_none() && keys.linewidths.is_none() && options.filled != Some(false) {
            options.outline = options.outline.or(Some(true));
            options.edge_shade = Some(EDGE_SHADE);
        }
    }
    style.infeasible_options.label = Some("Physically infeasible".into());
    (style.interval_options, style.plot_intervals) = line_options(&display.plot_options_intervals);
    // Thin gray dotted guides behind the samples, as in the DesignOptPy window; each configured
    // key replaces its default alone.
    let guides = &mut style.interval_options;
    guides.color = guides.color.or(Some(NEUTRAL_COLOR));
    guides.width = guides.width.or(Some(0.8));
    guides.dash = guides.dash.take().or_else(|| Some(vec![1.0, 2.0]));
    guides.opacity = guides.opacity.or(Some(0.7));
    (style.box_options, style.plot_solution_box) = line_options(&display.plot_options_box);
    // A black solid box without an under-stroke, as in the DesignOptPy window.
    if style.box_options == LineOptions::default() {
        style.box_options = LineOptions {
            color: Some([0, 0, 0]),
            width: Some(1.9),
            ..LineOptions::default()
        };
    }
    style.axis_label_options = TextOptions {
        font_size: display.axis_labels_options.fontsize,
        color: display.axis_labels_options.color,
    };
    style.legend_options = LegendOptions {
        font_size: display.legend_options.fontsize,
    };
    Ok(style)
}

/// Return the marker overrides of the projection figure for the portable scatter keys of one
/// sample class (see [`projection_style`] for the rules).
///
/// Input: `name`, the option name for error messages; `keys`, validated keys (a size is finite
/// and positive, a width finite and nonnegative, an opacity in `[0, 1]`). Output: the overrides,
/// all `None` for the default keys. Errors (`InvalidInput`): an `edgecolors` without
/// `facecolors`, or an `edgecolors` color that differs from the `facecolors` color.
fn marker_options(name: &str, keys: &MarkerStyleOptions) -> Result<MarkerOptions> {
    let mut options = MarkerOptions {
        shape: keys.marker.map(marker_shape),
        area: keys.s,
        edge_width: keys.linewidths,
        opacity: keys.alpha,
        ..MarkerOptions::default()
    };
    match (keys.facecolors, keys.edgecolors) {
        (None, None) => {}
        (None, Some(_)) => {
            return Err(XRayError::InvalidInput(format!(
                "{name} key 'edgecolors' needs 'facecolors' in the projection figure, which draws each mark in one color"
            )));
        }
        (Some(PaintColor::Rgb(face)), edge) => {
            options.color = Some(face);
            options.filled = Some(true);
            match edge {
                None => {}
                // No outline around a fillable shape. `linewidths` stays the stroke width of a
                // `+` or `x`, which Matplotlib draws in the face color.
                Some(PaintColor::None) => options.outline = Some(false),
                Some(PaintColor::Rgb(color)) if color == face => {}
                Some(PaintColor::Rgb(_)) => {
                    return Err(XRayError::InvalidInput(format!(
                        "{name} key 'edgecolors' differs from 'facecolors', but the projection figure draws each mark in one color"
                    )));
                }
            }
        }
        (Some(PaintColor::None), edge) => {
            // No face: a `+` or `x` draws nothing, and another shape is an open outline.
            options.filled = Some(false);
            match edge {
                None => {}
                Some(PaintColor::Rgb(color)) => options.color = Some(color),
                // No fill and no edge: Matplotlib draws nothing visible.
                Some(PaintColor::None) => options.outline = Some(false),
            }
        }
    }
    Ok(options)
}

/// Return the figure glyph of a Matplotlib marker code. Every portable code has a glyph of the
/// same shape. Input: the code. Output: the glyph.
fn marker_shape(code: MarkerCode) -> MarkerShape {
    match code {
        MarkerCode::Circle => MarkerShape::Circle,
        MarkerCode::Square => MarkerShape::Square,
        MarkerCode::TriangleUp => MarkerShape::TriangleUp,
        MarkerCode::TriangleDown => MarkerShape::TriangleDown,
        MarkerCode::Diamond => MarkerShape::Diamond,
        MarkerCode::Cross => MarkerShape::Cross,
        MarkerCode::Plus => MarkerShape::Plus,
        MarkerCode::FilledCross => MarkerShape::FilledCross,
        MarkerCode::FilledPlus => MarkerShape::FilledPlus,
    }
}

/// Return the line overrides of the projection figure for portable line keys, and whether the
/// lines show (see [`projection_style`] for the rules). Input: validated keys (a width is finite
/// and nonnegative, an opacity in `[0, 1]`). Output: the overrides, all `None` for the default
/// keys, with a positive width in points (the unit of `LineOptions::width`), and `false` for a
/// `linestyle` of `none` or a zero `linewidth`.
fn line_options(keys: &LineStyleOptions) -> (LineOptions, bool) {
    // The Matplotlib dash patterns (`lines.dashed_pattern` and its peers), in multiples of the width.
    let dash = keys.linestyle.and_then(|code| match code {
        LineStyleCode::Solid => Some(Vec::new()),
        LineStyleCode::Dashed => Some(vec![3.7, 1.6]),
        LineStyleCode::DashDot => Some(vec![6.4, 1.6, 1.0, 1.6]),
        LineStyleCode::Dotted => Some(vec![1.0, 1.65]),
        LineStyleCode::None => None,
    });
    let hidden = keys.linestyle == Some(LineStyleCode::None) || keys.linewidth == Some(0.0);
    let options = LineOptions {
        color: keys.color,
        width: keys.linewidth.filter(|width| *width > 0.0),
        dash,
        opacity: keys.alpha,
    };
    (options, !hidden)
}

/// Render projection `projection_index` of `result` as the styled projection of the export style
/// of `config` (see [`XRaySession::projection_svg`]), `width` by `height` pixels. Return an error
/// for an invalid panel index or plotting resource limits. No freshness check runs here.
fn projection_svg_of(
    config: &XRayConfig,
    result: &ProjectionResult,
    projection_index: usize,
    width: u32,
    height: u32,
) -> Result<SvgPlot> {
    let rows = result
        .projections
        .get(projection_index)
        .map_or(0, Projection::len);
    let defaults = FigureOptions::default();
    let figure = FigureOptions {
        width,
        height,
        max_points: rows.max(1),
        // The title names the result of one plot, as the DesignOptPy axes title does, so it
        // takes the panel-title row of the size table.
        title_font_size: defaults.label_font_size,
        ..defaults
    };
    styled_projection_svg_of(
        config,
        result,
        projection_index,
        &export_style(config)?,
        &figure,
        &AxesOptions::default(),
    )
}

/// Render projection `projection_index` of `result` with the names of `config` and a caller
/// style, as [`XRaySession::projection_svg_with_style`] documents. No freshness check runs here.
fn styled_projection_svg_of(
    config: &XRayConfig,
    result: &ProjectionResult,
    projection_index: usize,
    style: &ProjectionStyle,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    let projection = result.projections.get(projection_index).ok_or_else(|| {
        XRayError::InvalidInput("projection index outside retained evidence".into())
    })?;
    let [a, b] = projection.pair;
    let (va, vb) = (&config.variables[a], &config.variables[b]);
    let rows = projection.len();
    let points = Array2::from_shape_fn((rows, 2), |(r, c)| {
        projection.coordinate(r, projection.pair[c])
    });
    let labels: Vec<_> = (0..rows).map(|row| projection.row_labels(row)).collect();
    let good: Vec<bool> = labels.iter().map(|l| l.is_good_performance).collect();
    let feasible: Vec<bool> = labels.iter().map(|l| l.is_physically_feasible).collect();
    let rejected: Vec<bool> = labels.iter().map(|l| l.model_rejected).collect();
    // The common bad class merges every violated requirement into the first class.
    let common = config.marker_criterion.is_none();
    let violated: Vec<Option<usize>> = labels
        .iter()
        .map(|l| l.violated_requirement.map(|q| if common { 0 } else { q }))
        .collect();
    let physical = !config.physical_quantities.is_empty();
    let data = ProjectionData {
        points: points.view(),
        is_good: &good,
        is_physically_feasible: &feasible,
        model_rejected: &rejected,
        violated_requirement: &violated,
        design_lower: [va.lower, vb.lower],
        design_upper: [va.upper, vb.upper],
        box_lower: [va.box_lower, vb.box_lower],
        box_upper: [va.box_upper, vb.box_upper],
        physical_feasibility_required: physical,
    };
    let (x_label, y_label) = (variable_label(va), variable_label(vb));
    let padded = |lower: f64, upper: f64| {
        let pad = AXIS_PADDING * (upper - lower);
        Some((lower - pad, upper + pad))
    };
    let axes = AxesOptions {
        x_label: if style.axes_labels.is_none() {
            x_label.clone()
        } else {
            axes.x_label.clone()
        },
        y_label: if style.axes_labels.is_none() {
            y_label.clone()
        } else {
            axes.y_label.clone()
        },
        x_limits: axes.x_limits.or_else(|| padded(va.lower, va.upper)),
        y_limits: axes.y_limits.or_else(|| padded(vb.lower, vb.upper)),
        ..axes.clone()
    };
    // The rows inside the box in the two plotted variables: their other variables lie inside the
    // box already (sampled there, or selected so for stored rows).
    let inside: Vec<usize> = (0..rows)
        .filter(|&r| {
            (0..2).all(|c| {
                let value = points[(r, c)];
                value >= data.box_lower[c] && value <= data.box_upper[c]
            })
        })
        .collect();
    let accepted = inside
        .iter()
        .filter(|&&r| good[r] && feasible[r] && !rejected[r])
        .count();
    let word = if physical { "valid" } else { "good" };
    let mut style = style.clone();
    let mut figure = figure.clone();
    let stored = config.sample_data.as_ref();
    let noun = if stored.is_some() { "point" } else { "sample" };
    let others = config.variables.len() > 2;
    // What the projection samples, then its box bounds and how to read it, as the note of a
    // DesignOptPy export states them. One paragraph wraps into fewer lines than one note each.
    let mut method = Vec::new();
    if let Some(stored) = stored {
        let total = stored.number_rows();
        method.push(if others {
            format!(
                "Shown: the {} of {} stored points inside the solution box in the other variables.",
                with_thousands(rows),
                with_thousands(total)
            )
        } else {
            format!("Shown: all {} stored points.", with_thousands(total))
        });
    } else {
        method.push(format!(
            "{} random samples{}",
            with_thousands(rows),
            if others {
                "; the other variables vary inside the solution box."
            } else {
                "."
            }
        ));
    }
    // The title states the result of the solution box. For stored rows, the rows inside the box in
    // the two plotted variables are the rows inside the box in every variable. The title counts
    // only the box, the legend every shown row, and the note says so, as in DesignOptPy.
    method.push(format!(
        "The legend counts all shown {noun}s; the title counts those inside the box."
    ));
    if figure.title.is_empty() {
        figure.title = if inside.is_empty() {
            format!("Inside the solution box: no {noun}")
        } else {
            format!(
                "Inside the solution box: {} of {} {word} ({})",
                with_thousands(accepted),
                with_thousands(inside.len()),
                share_text(accepted, inside.len())
            )
        };
    }
    // No-break spaces keep a name, its unit, and its range on one note line; the note wrap of
    // `projection_svg` writes them as spaces.
    let bounds = |label: &str, low: f64, high: f64| {
        format!("{label} {} to {}", bound_text(low), bound_text(high)).replace(' ', "\u{a0}")
    };
    method.push(format!(
        "Box bounds: {}; {}.",
        bounds(&x_label, va.box_lower, va.box_upper),
        bounds(&y_label, vb.box_lower, vb.box_upper)
    ));
    method.push(format!(
        "The {noun}s are evidence, not proof that every design in the box is {word}."
    ));
    if rows > DENSE_ROWS {
        // The marks overlap, so the legend lists the share of each class inside the box; every
        // mark stays drawn, so no failure is hidden. An empty box has no shares to list.
        let shares = if inside.is_empty() {
            ""
        } else {
            "; the legend lists the share of each class inside the solution box"
        };
        method.push(format!(
            "The {} {noun}s overlap at this density{shares}.",
            with_thousands(rows)
        ));
        if style.box_shares.is_none() {
            style.box_shares = Some("Inside the solution box".into());
        }
    }
    if config.quantities.len() > 1 {
        match config.marker_criterion {
            Some(MarkerCriterion::Worst) => {
                method.push(format!(
                    "A bad {noun} shows its worst violated requirement."
                ));
            }
            Some(MarkerCriterion::Random) => method.push(format!(
                "A bad {noun} shows one violated requirement, chosen at random."
            )),
            None => {}
        }
    }
    style.notes.push(method.join(" "));
    Ok(projection_svg(&data, &style, &figure, &axes)?)
}

/// Rows of one projection above which its marks overlap so much that the share of each class is
/// hard to judge: the DesignOptPy `_DENSE_SAMPLES`.
const DENSE_ROWS: usize = 1500;

/// Edge color of a filled mark as a share of its fill color: the DesignOptPy `_VALID_EDGE_SHADE`.
const EDGE_SHADE: f64 = 0.55;

/// Share of the axis span that the axes add on each side of the design space of a pair, so a mark
/// on a design-space bound stays whole. The DesignOptPy window uses the same share.
const AXIS_PADDING: f64 = 0.02;

/// Fill of the axes outside the design space: the band of the DesignOptPy window.
const OUTSIDE_COLOR: [u8; 3] = [0xEC, 0xEC, 0xEC];

/// Marker shapes of the requirement classes, by requirement index: the shapes of the DesignOptPy
/// window (Matplotlib `^`, `s`, `v`, `D`, `X`, `P`).
const REQUIREMENT_SHAPES: [MarkerShape; 6] = [
    MarkerShape::TriangleUp,
    MarkerShape::Square,
    MarkerShape::TriangleDown,
    MarkerShape::Diamond,
    MarkerShape::FilledCross,
    MarkerShape::FilledPlus,
];

/// Default violation text of a quantity, which names no requirement.
const DEFAULT_VIOLATION_TEXT: &str = "violated";

/// Return a percent share that never rounds a partial share to 0 or 100 %: whole percents from
/// 1 to 99 %; up to 0.5 %, one decimal rounded up; from 99.5 %, one decimal rounded down. Input:
/// counts with `part <= whole` and `whole > 0`.
fn share_text(part: usize, whole: usize) -> String {
    if part == whole {
        return "100 %".into();
    }
    if part == 0 {
        return "0 %".into();
    }
    let share = 100.0 * part as f64 / whole as f64;
    if share <= 0.5 {
        format!("{:.1} %", (share * 10.0).ceil() / 10.0)
    } else if share >= 99.5 {
        format!("{:.1} %", ((share * 10.0).floor() / 10.0).min(99.9))
    } else {
        format!("{share:.0} %")
    }
}

/// Return a box bound with four significant digits and, from 10 000 on, an International System
/// of Units (SI) prefix, as the tick labels write it: `151.6k`, `2446`, or `0.06543`. A negative
/// value starts with a minus sign (U+2212).
fn bound_text(value: f64) -> String {
    if !value.is_finite() {
        return value.to_string();
    }
    if value == 0.0 {
        return "0".into();
    }
    let exponent = value.abs().log10().floor() as i32;
    let step = 10f64.powi(exponent - 3);
    let rounded = ((value / step).round() * step).abs();
    let (scale, prefix) = if rounded >= 1e4 {
        [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")]
            .into_iter()
            .find(|(scale, _)| rounded >= *scale * (1.0 - 1e-12))
            .unwrap_or((1.0, ""))
    } else {
        (1.0, "")
    };
    let mantissa = rounded / scale;
    let decimals = (3 - mantissa.log10().floor() as i32).max(0) as usize;
    let mut text = format!("{mantissa:.decimals$}");
    if text.contains('.') {
        text = text.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    let sign = if value < 0.0 { "\u{2212}" } else { "" };
    format!("{sign}{text}{prefix}")
}

/// Return a name or unit with TeX script marks as upright mathematics, such as
/// `$\mathrm{d_{1c}}$` for `d_{1c}`, which the figure draws with a lowered "1c".
///
/// A script mark is `_` or `^` before a braced group, or before one letter or digit at the end of
/// a word. Text without marks, text that already holds `$`, and text with another `_` or `^` (as
/// in `energy_balance` or `F_12`) stay literal, as in the DesignOptPy x-ray export.
fn math_text(text: &str) -> String {
    if !text.contains(['_', '^']) || text.contains('$') || text.starts_with(['_', '^']) {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let word = |c: Option<&char>| c.is_some_and(|c| c.is_alphanumeric() || *c == '_');
    let mut i = 0;
    while i < chars.len() {
        if matches!(chars[i], '_' | '^') {
            let next = chars.get(i + 1);
            if next == Some(&'{') {
                match chars[i + 2..].iter().position(|&c| c == '{' || c == '}') {
                    Some(k) if chars[i + 2 + k] == '}' => {
                        i += 3 + k;
                        continue;
                    }
                    _ => return text.to_string(),
                }
            }
            if next.is_some_and(|c| c.is_alphanumeric()) && !word(chars.get(i + 2)) {
                i += 2;
                continue;
            }
            return text.to_string();
        }
        i += 1;
    }
    format!("$\\mathrm{{{}}}$", text.replace(' ', "\\ "))
}

/// Return the axis label of a variable, `name [unit]`, with its script marks as mathematics
/// (see [`math_text`]).
fn variable_label(variable: &crate::DesignVariable) -> String {
    let name = math_text(if variable.display_name.is_empty() {
        &variable.name
    } else {
        &variable.display_name
    });
    if variable.unit.is_empty() {
        name
    } else {
        format!("{name} [{}]", math_text(&variable.unit))
    }
}

/// Return the legend text of a violation of `quantity`: its `violation_text`, or, when that is
/// blank or the default `violated`, which names no requirement, the quantity and its limit, such
/// as `peak_acceleration above 320 m/s^2` or `stress outside 0 to 5`.
fn requirement_label(quantity: &crate::QuantityOfInterest) -> String {
    let text = quantity.violation_text.trim();
    if !text.is_empty() && !text.eq_ignore_ascii_case(DEFAULT_VIOLATION_TEXT) {
        return quantity.violation_text.clone();
    }
    let name = math_text(if quantity.display_name.is_empty() {
        &quantity.name
    } else {
        &quantity.display_name
    });
    let unit = if quantity.unit.is_empty() {
        String::new()
    } else {
        format!(" {}", math_text(&quantity.unit))
    };
    let (lower, upper) = (quantity.lower, quantity.upper);
    match (lower.is_finite(), upper.is_finite()) {
        (false, true) => format!("{name} above {}{unit}", bound_text(upper)),
        (true, false) => format!("{name} below {}{unit}", bound_text(lower)),
        (true, true) => format!(
            "{name} outside {} to {}{unit}",
            bound_text(lower),
            bound_text(upper)
        ),
        (false, false) => format!("{name} violated"),
    }
}

/// Encode the projections of `result` as a quoted CSV table with the names of `config`: full
/// designs, labels, deficits, and available raw measures. Header names include quantity names
/// and channel type. Signed infinity remains explicit text. No freshness check runs here.
fn results_csv_of(config: &XRayConfig, result: &ProjectionResult) -> Vec<u8> {
    let raw_p = result
        .projections
        .first()
        .is_some_and(Projection::has_performance_measure);
    let raw_f = result
        .projections
        .first()
        .is_some_and(Projection::has_physical_measure);
    let mut header = vec![
        "projection".into(),
        "sample".into(),
        "x_variable".into(),
        "y_variable".into(),
    ];
    header.extend(
        config
            .variables
            .iter()
            .map(|v| format!("design:{}", v.name)),
    );
    header.extend(
        [
            "good_performance",
            "physically_feasible",
            "acceptable",
            "useful",
            "model_rejected",
            "violated_requirement",
            "score",
        ]
        .into_iter()
        .map(str::to_owned),
    );
    for (prefix, quantities) in [
        ("performance_deficit", &config.quantities),
        ("physical_deficit", &config.physical_quantities),
    ] {
        header.extend(quantities.iter().map(|q| format!("{prefix}:{}", q.name)));
    }
    if raw_p {
        header.extend(
            config
                .quantities
                .iter()
                .map(|q| format!("performance_measure:{}", q.name)),
        );
    }
    if raw_f {
        header.extend(
            config
                .physical_quantities
                .iter()
                .map(|q| format!("physical_measure:{}", q.name)),
        );
    }
    let mut bytes = Vec::new();
    append_csv_row(&mut bytes, &header);
    // A name is the same on every row, so each name is made spreadsheet-safe once.
    let quantity_names: Vec<String> = config
        .quantities
        .iter()
        .map(|quantity| spreadsheet_safe(&quantity.name))
        .collect();
    for (i, p) in result.projections.iter().enumerate() {
        let x_name = spreadsheet_safe(&config.variables[p.pair[0]].name);
        let y_name = spreadsheet_safe(&config.variables[p.pair[1]].name);
        for r in 0..p.len() {
            let mut row = CsvRow::new(&mut bytes);
            row.value(i);
            row.value(r);
            row.text(&x_name);
            row.text(&y_name);
            for value in p.sample_row(r) {
                row.value(value);
            }
            let labels = p.row_labels(r);
            for flag in [
                labels.is_good_performance,
                labels.is_physically_feasible,
                labels.is_acceptable,
                labels.is_useful,
                labels.model_rejected,
            ] {
                row.value(flag);
            }
            row.text(
                labels
                    .violated_requirement
                    .map_or("", |q| quantity_names[q].as_str()),
            );
            row.value(labels.score);
            for channel in [p.performance_deficit_row(r), p.physical_deficit_row(r)] {
                for value in channel {
                    row.value(value);
                }
            }
            for channel in [p.performance_measure_row(r), p.physical_measure_row(r)]
                .into_iter()
                .flatten()
            {
                for value in channel {
                    row.value(value);
                }
            }
            row.end();
        }
    }
    bytes
}

/// One column of the results workbook, before the uniqueness suffix of its header.
struct ResultsColumn {
    /// The header before the suffix, such as `deficit_q`.
    name: String,
    /// `projection`, `axis`, `design`, `measure`, `deficit`, or `label`.
    kind: &'static str,
    /// The variable or quantity name, or the reserved name of a projection, axis, or label column.
    source: String,
    /// The zero-based variable or quantity index of a design, measure, or deficit column.
    index: Option<usize>,
    /// The unit of a design or measure column; empty text is no unit.
    unit: String,
}

impl ResultsColumn {
    /// Return a column without an index or a unit, whose source is its name.
    fn reserved(name: &str, kind: &'static str) -> Self {
        Self {
            name: name.to_owned(),
            kind,
            source: name.to_owned(),
            index: None,
            unit: String::new(),
        }
    }
}

/// Return the columns of the results workbook in table order, aligned with the projection rows.
///
/// The deficit columns use the quantity names, and columns beyond the named quantities use
/// `performance_<index>`. Measure columns exist when the first projection retains raw performance measures.
fn results_columns(config: &XRayConfig, result: &ProjectionResult) -> Vec<ResultsColumn> {
    let first_row = result.projections.iter().find(|panel| !panel.is_empty());
    let deficit_width = first_row.map_or(config.quantities.len(), |panel| {
        panel.performance_deficit_row(0).len()
    });
    let raw_p = result
        .projections
        .first()
        .is_some_and(Projection::has_performance_measure);
    let measure_width = if raw_p {
        first_row
            .and_then(|panel| panel.performance_measure_row(0))
            .map_or(config.quantities.len(), |row| row.len())
    } else {
        0
    };
    let quantity_name = |index: usize| {
        config.quantities.get(index).map_or_else(
            || format!("performance_{index}"),
            |quantity| quantity.name.clone(),
        )
    };
    let mut columns = vec![
        ResultsColumn::reserved("projection", "projection"),
        ResultsColumn::reserved("x_variable", "axis"),
        ResultsColumn::reserved("y_variable", "axis"),
    ];
    columns.extend(
        config
            .variables
            .iter()
            .enumerate()
            .map(|(index, variable)| ResultsColumn {
                name: variable.name.clone(),
                kind: "design",
                source: variable.name.clone(),
                index: Some(index),
                unit: variable.unit.clone(),
            }),
    );
    columns.extend((0..measure_width).map(|index| {
        let name = quantity_name(index);
        ResultsColumn {
            name: format!("measure_{name}"),
            kind: "measure",
            source: name,
            index: Some(index),
            unit: config
                .quantities
                .get(index)
                .map_or_else(String::new, |quantity| quantity.unit.clone()),
        }
    }));
    columns.extend((0..deficit_width).map(|index| {
        let name = quantity_name(index);
        ResultsColumn {
            name: format!("deficit_{name}"),
            kind: "deficit",
            source: name,
            index: Some(index),
            unit: String::new(),
        }
    }));
    columns.extend(
        [
            "classification",
            "is_good_performance",
            "is_physically_feasible",
            "is_valid",
            "model_rejected",
        ]
        .map(|name| ResultsColumn::reserved(name, "label")),
    );
    columns
}

/// Return the headers with a numeric suffix on every repeat.
///
/// A header equal to an earlier output header after `to_lowercase` gets the first free suffix `_1`, `_2`, and so
/// on. For ASCII names, `to_lowercase` equals case folding.
fn unique_headers(names: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut used = BTreeSet::new();
    let mut output = Vec::new();
    for name in names {
        let mut candidate = name.clone();
        let mut counter = 1;
        while used.contains(&candidate.to_lowercase()) {
            candidate = format!("{name}_{counter}");
            counter += 1;
        }
        used.insert(candidate.to_lowercase());
        output.push(candidate);
    }
    output
}

/// Return whether `text` holds a C0 control character other than tab, line feed, and carriage return, which an
/// XLSX text cell cannot store: U+0000 to U+0008, U+000B, U+000C, and U+000E to U+001F. U+007F and the C1 controls
/// pass.
fn has_control_character(text: &str) -> bool {
    text.chars()
        .any(|character| character < ' ' && !matches!(character, '\t' | '\n' | '\r'))
}

/// Write a count with a comma between each group of three digits, such as `16,385`.
fn with_thousands(count: usize) -> String {
    let digits = count.to_string();
    let mut text = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

/// Return one table number in its results-workbook cell form: a finite number unchanged, and a nonfinite one
/// as the text `inf`, `-inf`, or `nan`, because an XLSX numeric cell cannot hold it.
fn number_cell(value: f64) -> CellValue {
    if value.is_finite() {
        CellValue::Number(value)
    } else if value.is_nan() {
        CellValue::Text("nan".into())
    } else if value > 0.0 {
        CellValue::Text("inf".into())
    } else {
        CellValue::Text("-inf".into())
    }
}

/// Build the sheets of the results workbook of `result` with the names of `config`, `rows_per_sheet` data rows
/// per results sheet.
///
/// Inputs: the current configuration, its current projections, and a positive row count per sheet
/// (`WORKSHEET_DATA_ROWS` for an export). Output: the sheets `Results`, `Results 2`, ..., and `Columns`, with the
/// cells of `XRaySession::results_workbook`. Errors: the column, control-character, and text-length errors of
/// `XRaySession::results_workbook`, in that order, before any row is built. No freshness check runs here.
fn results_workbook_data(
    config: &XRayConfig,
    result: &ProjectionResult,
    rows_per_sheet: usize,
) -> Result<WorkbookData> {
    let columns = results_columns(config, result);
    if columns.len() > WORKSHEET_COLUMNS {
        return Err(XRayError::InvalidInput(format!(
            "the results workbook holds at most 16,384 columns; this table has {}",
            with_thousands(columns.len())
        )));
    }
    let headers = unique_headers(columns.iter().map(|column| column.name.clone()));
    let variable_names = config
        .variables
        .iter()
        .map(|variable| variable.name.as_str());
    for text in headers
        .iter()
        .map(String::as_str)
        .chain(columns.iter().map(|column| column.source.as_str()))
        .chain(columns.iter().map(|column| column.unit.as_str()))
        .chain(variable_names)
    {
        if has_control_character(text) {
            return Err(XRayError::InvalidInput(format!(
                "the results workbook cannot store control characters; rename {text}"
            )));
        }
    }
    let header_row: Vec<String> = headers
        .iter()
        .map(|header| spreadsheet_safe(header))
        .collect();
    let axis_names: Vec<String> = config
        .variables
        .iter()
        .map(|variable| spreadsheet_safe(&variable.name))
        .collect();
    let sources: Vec<String> = columns
        .iter()
        .map(|column| spreadsheet_safe(&column.source))
        .collect();
    let units: Vec<Option<String>> = columns
        .iter()
        .map(|column| (!column.unit.is_empty()).then(|| spreadsheet_safe(&column.unit)))
        .collect();
    for text in header_row
        .iter()
        .chain(&axis_names)
        .chain(&sources)
        .chain(units.iter().flatten())
    {
        let characters = text.chars().count();
        if characters > TEXT_CELL_CHARACTERS {
            let start: String = text.chars().take(40).collect();
            return Err(XRayError::InvalidInput(format!(
                "the results workbook holds at most 32,767 characters in a text cell; \
                 rename '{start}...', which has {} characters",
                with_thousands(characters)
            )));
        }
    }
    let text = |value: &str| CellValue::Text(value.to_owned());
    let header_cells: Vec<CellValue> = header_row.iter().map(|header| text(header)).collect();
    let mut sheets = vec![Sheet {
        name: "Results".into(),
        rows: vec![header_cells.clone()],
    }];
    let mut written = 0;
    for (panel_index, panel) in result.projections.iter().enumerate() {
        let x_name = &axis_names[panel.pair[0]];
        let y_name = &axis_names[panel.pair[1]];
        for row in 0..panel.len() {
            if written == rows_per_sheet {
                sheets.push(Sheet {
                    name: format!("Results {}", sheets.len() + 1),
                    rows: vec![header_cells.clone()],
                });
                written = 0;
            }
            let mut cells = Vec::with_capacity(columns.len());
            cells.push(CellValue::Number(panel_index as f64));
            cells.push(text(x_name));
            cells.push(text(y_name));
            cells.extend(panel.sample_row(row).iter().copied().map(number_cell));
            if let Some(measures) = panel.performance_measure_row(row) {
                cells.extend(measures.iter().copied().map(number_cell));
            }
            cells.extend(
                panel
                    .performance_deficit_row(row)
                    .iter()
                    .copied()
                    .map(number_cell),
            );
            let labels = panel.row_labels(row);
            let classification = if labels.model_rejected {
                "Rejected"
            } else if !labels.is_physically_feasible {
                "PhysicallyInfeasible"
            } else if labels.is_good_performance {
                "Valid"
            } else {
                "Bad"
            };
            cells.push(text(classification));
            cells.push(CellValue::Bool(labels.is_good_performance));
            cells.push(CellValue::Bool(labels.is_physically_feasible));
            cells.push(CellValue::Bool(
                labels.is_good_performance
                    && labels.is_physically_feasible
                    && !labels.model_rejected,
            ));
            cells.push(CellValue::Bool(labels.model_rejected));
            sheets
                .last_mut()
                .expect("the first results sheet exists")
                .rows
                .push(cells);
            written += 1;
        }
    }
    let mut description = vec![
        ["column", "kind", "source", "index", "unit"]
            .map(text)
            .to_vec(),
    ];
    for (((header, column), source), unit) in
        header_row.iter().zip(&columns).zip(&sources).zip(&units)
    {
        description.push(vec![
            text(header),
            text(column.kind),
            text(source),
            column
                .index
                .map_or(CellValue::Empty, |index| CellValue::Number(index as f64)),
            unit.as_deref().map_or(CellValue::Empty, text),
        ]);
    }
    sheets.push(Sheet {
        name: "Columns".into(),
        rows: description,
    });
    Ok(WorkbookData { sheets })
}

/// Return the writer limits of one results workbook: its sheet, row, and column counts, and the largest accepted
/// cell, text, and ZIP bounds, so no limit rejects an export that the XLSX grid can hold.
fn results_workbook_limits(data: &WorkbookData) -> WorkbookLimits {
    let rows = data.sheets.iter().map(|sheet| sheet.rows.len()).max();
    let columns = data
        .sheets
        .iter()
        .flat_map(|sheet| sheet.rows.iter().map(Vec::len))
        .max();
    WorkbookLimits {
        zip: ZipLimits {
            max_file_bytes: usize::MAX - 1,
            max_entry_bytes: usize::MAX - 1,
            max_total_bytes: usize::MAX - 1,
            max_entries: usize::MAX,
        },
        max_sheets: data.sheets.len().max(1),
        max_rows: rows.unwrap_or(1).max(1),
        max_columns: columns.unwrap_or(1).max(1),
        max_cells: usize::MAX,
        max_text_bytes: usize::MAX - 1,
        decode_markers: true,
    }
}

/// Serialize one session archive as pretty JSON. No freshness check runs here.
fn session_json_of(archive: &SessionArchiveRef<'_>) -> Result<Vec<u8>> {
    serde_json::to_vec_pretty(archive).map_err(|error| XRayError::InvalidInput(error.to_string()))
}

/// Write validated bytes exclusively to a fresh file; remove only the file this call created after write failure.
pub(crate) fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(io_error)?;
    if let Err(error) = file.write_all(bytes).and_then(|()| file.flush()) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(io_error(error));
    }
    Ok(())
}
/// Convert a file-system failure into the crate's typed input/output failure.
fn io_error(error: std::io::Error) -> XRayError {
    XRayError::Io(error.to_string())
}

/// Return a name that a spreadsheet reads as text, not as a formula.
/// A cell that starts with `=`, `+`, `-`, `@`, a tab, or a line break, after leading spaces, can run as a formula when opened.
/// An apostrophe prefix marks such a cell as text. Other names stay unchanged. Numeric cells do not use this function.
fn spreadsheet_safe(name: &str) -> String {
    if name
        .trim_start_matches(' ')
        .starts_with(['=', '+', '-', '@', '\t', '\r', '\n'])
    {
        format!("'{name}")
    } else {
        name.to_owned()
    }
}

/// Append one complete CSV row without a resource cap or an output-sized table of formatted strings.
/// Each field is quoted as `append_csv_text` quotes it.
fn append_csv_row(output: &mut Vec<u8>, fields: &[String]) {
    let mut row = CsvRow::new(output);
    for field in fields {
        row.text(field);
    }
    row.end();
}

/// Append one text field. Quote a field that holds a comma, a quote, or a line break.
/// A double quote inside a quoted field is escaped by doubling it.
fn append_csv_text(output: &mut Vec<u8>, field: &str) {
    let quote = field
        .bytes()
        .any(|byte| matches!(byte, b',' | b'"' | b'\r' | b'\n'));
    if quote {
        output.push(b'"');
    }
    for &byte in field.as_bytes() {
        output.push(byte);
        if quote && byte == b'"' {
            output.push(b'"');
        }
    }
    if quote {
        output.push(b'"');
    }
}

/// One CSV row that is written directly into the output bytes, field by field.
/// A comma separates the fields. `end` closes the row with a line break.
struct CsvRow<'a> {
    output: &'a mut Vec<u8>,
    empty: bool,
}

impl<'a> CsvRow<'a> {
    /// Start a row at the end of `output`.
    fn new(output: &'a mut Vec<u8>) -> Self {
        Self {
            output,
            empty: true,
        }
    }
    /// Write the comma before every field except the first.
    fn separator(&mut self) {
        if !self.empty {
            self.output.push(b',');
        }
        self.empty = false;
    }
    /// Append an index, a Boolean value, or a float with its `Display` text, as `to_string` writes it.
    /// That text holds only digits, signs, a point, `inf`, `NaN`, `true`, or `false`, so it needs no quotes.
    fn value(&mut self, value: impl std::fmt::Display) {
        self.separator();
        write!(self.output, "{value}").expect("writing to a byte vector cannot fail");
    }
    /// Append a text field with the quoting of `append_csv_text`.
    fn text(&mut self, field: &str) {
        self.separator();
        append_csv_text(self.output, field);
    }
    /// Close the row with a line break.
    fn end(self) {
        self.output.push(b'\n');
    }
}

#[cfg(test)]
#[path = "../tests/private/results_rows_continue_on_new_sheets.rs"]
mod results_rows_continue_on_new_sheets;
