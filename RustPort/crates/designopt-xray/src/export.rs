//! Export validated current evidence using native CSV, SVG, and versioned JSON records.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    ConfigurationStamp, ConfigurationStatus, OptimizationResult, Projection, ProjectionResult,
    Result, XRayConfig, XRayDomain, XRayError, XRaySession,
};
use designopt_io::csv::{CsvOptions, write_csv};
use designopt_plotting::{BoxOverlay, PlotOptions, SvgPlot, scatter_svg_colored_with_boxes};
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

/// Version 2 portable session. Numerical declarations remain separate from current display metadata.
#[derive(Serialize, Deserialize)]
struct SessionArchive {
    schema_version: u32,
    configuration: XRayConfig,
    projections: Option<ProjectionResult>,
    optimization: Option<OptimizationResult>,
    optimization_configuration: Option<ConfigurationStamp>,
}

/// Borrow retained evidence while exporting, without cloning optional native diagnostic arrays.
#[derive(Serialize)]
struct SessionArchiveRef<'a> {
    schema_version: u32,
    configuration: &'a XRayConfig,
    projections: Option<&'a ProjectionResult>,
    optimization: Option<&'a OptimizationResult>,
    optimization_configuration: Option<&'a ConfigurationStamp>,
    projection_freshness: ConfigurationStatus,
    optimization_freshness: ConfigurationStatus,
}

/// A bounded serializer destination. Reject excess encoded bytes before growing the output buffer.
struct BoundedBytes {
    bytes: Vec<u8>,
    maximum: usize,
}
impl Write for BoundedBytes {
    /// Append one serializer fragment only when the complete fragment fits the configured byte budget.
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        if self
            .bytes
            .len()
            .checked_add(buffer.len())
            .is_none_or(|n| n > self.maximum)
        {
            return Err(std::io::Error::other(
                "session output exceeds configured byte limit",
            ));
        }
        self.bytes.extend_from_slice(buffer);
        Ok(buffer.len())
    }
    /// Flush in-memory bytes. No external output resource exists at this stage.
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Return the exact category color used by both the native GUI and SVG export.
/// Physical infeasibility has display priority, then model rejection, requirement violation, and good performance.
pub(crate) fn sample_color(projection: &Projection, index: usize, config: &XRayConfig) -> [u8; 3] {
    if !projection.is_physically_feasible[index] {
        [125, 135, 150]
    } else if projection.model_rejected[index] {
        [245, 175, 55]
    } else if let Some(q) = projection.violated_requirement[index] {
        config.quantities[q].violation_color
    } else if projection.is_good_performance[index] {
        [65, 205, 155]
    } else {
        [235, 95, 75]
    }
}

impl XRaySession {
    /// Render one current projection as a self-contained SVG, including category colors and the solution rectangle.
    /// Return an error for historical evidence, invalid panel indices, or plotting resource limits.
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
        let projection = result.projections.get(projection_index).ok_or_else(|| {
            XRayError::InvalidInput("projection index outside retained evidence".into())
        })?;
        let config = self.domain.config();
        let [a, b] = projection.pair;
        let va = &config.variables[a];
        let vb = &config.variables[b];
        let points = Array2::from_shape_fn((projection.samples.nrows(), 2), |(r, c)| {
            projection.samples[(r, projection.pair[c])]
        });
        let colors = (0..points.nrows())
            .map(|i| sample_color(projection, i, config))
            .collect::<Vec<_>>();
        let boxes = [BoxOverlay {
            lower: [va.box_lower, vb.box_lower],
            upper: [va.box_upper, vb.box_upper],
            color: [100, 190, 255],
        }];
        let options = PlotOptions {
            title: format!("{} × {} — sampled evidence", va.label(), vb.label()),
            x_label: va.label(),
            y_label: vb.label(),
            width,
            height,
            x_limits: Some((va.lower, va.upper)),
            y_limits: Some((vb.lower, vb.upper)),
            max_points: config.limits.maximum_samples_per_pair,
        };
        Ok(scatter_svg_colored_with_boxes(
            points.view(),
            &colors,
            &boxes,
            &options,
        )?)
    }

    /// Encode current projections as a quoted CSV table with full designs, labels, deficits, and available raw measures.
    /// Header names include quantity names and channel type. Signed infinity remains explicit text.
    pub fn results_csv(&self) -> Result<Vec<u8>> {
        if !self.projections_current() {
            return Err(XRayError::StaleResult);
        }
        let result = self
            .projection_result
            .as_ref()
            .expect("current projections exist");
        let config = self.domain.config();
        if result.work_plan.sample_count > config.limits.maximum_output_rows {
            return Err(XRayError::InvalidInput(
                "CSV output row limit exceeded".into(),
            ));
        }
        let raw_p = result
            .projections
            .first()
            .is_some_and(|p| p.performance_measure.is_some());
        let raw_f = result
            .projections
            .first()
            .is_some_and(|p| p.physical_measure.is_some());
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
            ("raw_performance_deficit", &config.quantities),
            ("raw_physical_deficit", &config.physical_quantities),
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
        let width = header.len();
        let mut rows = vec![header];
        for (i, p) in result.projections.iter().enumerate() {
            for r in 0..p.samples.nrows() {
                let mut row = vec![
                    i.to_string(),
                    r.to_string(),
                    config.variables[p.pair[0]].name.clone(),
                    config.variables[p.pair[1]].name.clone(),
                ];
                row.extend(p.samples.row(r).iter().map(f64::to_string));
                row.extend(
                    [
                        p.is_good_performance[r],
                        p.is_physically_feasible[r],
                        p.is_acceptable[r],
                        p.is_useful[r],
                        p.model_rejected[r],
                    ]
                    .iter()
                    .map(bool::to_string),
                );
                row.push(
                    p.violated_requirement[r]
                        .map_or_else(String::new, |q| config.quantities[q].name.clone()),
                );
                row.push(p.score[r].to_string());
                for channel in [
                    &p.performance_deficit,
                    &p.physical_deficit,
                    &p.raw_performance_deficit,
                    &p.raw_physical_deficit,
                ] {
                    row.extend(channel.row(r).iter().map(f64::to_string));
                }
                if let Some(channel) = &p.performance_measure {
                    row.extend(channel.row(r).iter().map(f64::to_string));
                }
                if let Some(channel) = &p.physical_measure {
                    row.extend(channel.row(r).iter().map(f64::to_string));
                }
                rows.push(row);
            }
        }
        let options = CsvOptions {
            max_bytes: config.limits.maximum_output_bytes,
            max_rows: config
                .limits
                .maximum_output_rows
                .checked_add(1)
                .ok_or_else(|| XRayError::InvalidInput("CSV row limit overflows".into()))?,
            max_columns: width.max(1),
            ..Default::default()
        };
        let mut bytes = Vec::new();
        write_csv(&mut bytes, &rows, &options)?;
        Ok(bytes)
    }

    /// Encode a versioned current session. Reject stale projection or optimization evidence rather than mixing inputs.
    /// Portable JSON retains optimization metrics and excludes optional detailed native optimization arrays.
    pub fn session_json(&self) -> Result<Vec<u8>> {
        if (self.projection_result.is_some() && !self.projections_current())
            || (self.optimization_result.is_some() && !self.optimization_current())
        {
            return Err(XRayError::StaleResult);
        }
        let archive = SessionArchiveRef {
            schema_version: 2,
            configuration: self.domain.config(),
            projections: self.projection_result.as_ref(),
            optimization: self.optimization_result.as_ref(),
            optimization_configuration: self.optimization_configuration.as_ref(),
            projection_freshness: self.projections_configuration_status()?,
            optimization_freshness: self.optimization_configuration_status()?,
        };
        let mut destination = BoundedBytes {
            bytes: Vec::new(),
            maximum: self.domain.config().limits.maximum_output_bytes,
        };
        serde_json::to_writer_pretty(&mut destination, &archive)
            .map_err(|e| XRayError::InvalidInput(e.to_string()))?;
        Ok(destination.bytes)
    }

    /// Restore a version 2 session from bounded JSON bytes with a fresh process-local identity and no executable model.
    /// Retain producing numerical declarations. Caller-selected limit changes make retained evidence historical instead of relabeling it current.
    pub fn from_session_json(bytes: &[u8], limits: &crate::XRayResourceLimits) -> Result<Self> {
        limits.validate()?;
        if bytes.len() > limits.maximum_output_bytes {
            return Err(XRayError::InvalidInput(
                "session input exceeds configured byte limit".into(),
            ));
        }
        let mut archive: SessionArchive = serde_json::from_slice(bytes)
            .map_err(|e| XRayError::InvalidInput(format!("invalid session JSON: {e}")))?;
        if archive.schema_version != 2 {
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
                    stamp.numerical_configuration != archived_numerical_configuration
                })
        {
            return Err(XRayError::StaleResult);
        }
        archive.configuration.limits = limits.clone();
        archive.configuration.validate()?;
        let mut session = Self::new(XRayDomain::new(archive.configuration)?);
        let archived_inputs = archive.optimization_configuration.as_ref().or_else(|| {
            archive
                .projections
                .as_ref()
                .map(|projection| &projection.producing_configuration)
        });
        if let Some(inputs) = archived_inputs {
            session.domain.restore_input_snapshots(
                inputs.evaluator_inputs.clone(),
                inputs.sampler_inputs.clone(),
            )?;
        }
        let identity = session.domain.identity();
        if let Some(mut p) = archive.projections {
            crate::session::validate_projections(&p)?;
            if serde_json::to_string(&p.configuration)
                .map_err(|e| XRayError::InvalidInput(e.to_string()))?
                != p.producing_configuration.configuration
                || p.configuration.numerical_configuration()?
                    != p.producing_configuration.numerical_configuration
                || p.producing_configuration.numerical_configuration
                    != archived_numerical_configuration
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

    /// Read a bounded session file and validate it with caller-selected resource limits.
    pub fn read_session(
        path: impl AsRef<Path>,
        limits: &crate::XRayResourceLimits,
    ) -> Result<Self> {
        limits.validate()?;
        let maximum = u64::try_from(limits.maximum_output_bytes)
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
        Self::from_session_json(&bytes, limits)
    }

    /// Write one current CSV file to a new path. Refuse existing files and remove incomplete writes.
    pub fn export_csv(&self, path: impl AsRef<Path>) -> Result<()> {
        write_new(path.as_ref(), &self.results_csv()?)
    }
    /// Write one current SVG panel to a new path. Refuse existing files and check actual encoded bytes.
    pub fn export_svg(
        &self,
        path: impl AsRef<Path>,
        projection_index: usize,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let svg = self.projection_svg(projection_index, width, height)?.svg;
        if svg.len() > self.domain.config().limits.maximum_output_bytes {
            return Err(XRayError::InvalidInput(
                "SVG exceeds configured byte limit".into(),
            ));
        }
        write_new(path.as_ref(), svg.as_bytes())
    }
    /// Write a versioned session to a new path. Refuse existing files and remove incomplete writes.
    pub fn export_session(&self, path: impl AsRef<Path>) -> Result<()> {
        write_new(path.as_ref(), &self.session_json()?)
    }

    /// Create a new export directory containing CSV, versioned session JSON, and one SVG per pair.
    /// Check combined actual bytes before publication. Existing paths are never overwritten.
    pub fn export_bundle(&self, path: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
        let path = path.as_ref();
        let mut files = vec![
            ("results.csv".to_owned(), self.results_csv()?),
            ("session.json".to_owned(), self.session_json()?),
        ];
        let maximum = self.domain.config().limits.maximum_output_bytes;
        let mut total = files.iter().try_fold(0usize, |n, (_, data)| {
            n.checked_add(data.len())
                .ok_or_else(|| XRayError::InvalidInput("export bytes overflow".into()))
        })?;
        if total > maximum {
            return Err(XRayError::InvalidInput(
                "combined export exceeds configured byte limit".into(),
            ));
        }
        let count = self
            .projection_result
            .as_ref()
            .expect("CSV export requires current evidence")
            .projections
            .len();
        for i in 0..count {
            let svg = self.projection_svg(i, 900, 600)?.svg.into_bytes();
            total = total
                .checked_add(svg.len())
                .ok_or_else(|| XRayError::InvalidInput("export bytes overflow".into()))?;
            if total > maximum {
                return Err(XRayError::InvalidInput(
                    "combined export exceeds configured byte limit".into(),
                ));
            }
            files.push((format!("projection-{}.svg", i + 1), svg));
        }
        let total = files.iter().try_fold(0usize, |n, (_, data)| {
            n.checked_add(data.len())
                .ok_or_else(|| XRayError::InvalidInput("export bytes overflow".into()))
        })?;
        if total > self.domain.config().limits.maximum_output_bytes {
            return Err(XRayError::InvalidInput(
                "combined export exceeds configured byte limit".into(),
            ));
        }
        fs::create_dir(path).map_err(io_error)?;
        let mut created = Vec::new();
        for (name, data) in files {
            let destination = path.join(name);
            if let Err(error) = write_new(&destination, &data) {
                for own_file in &created {
                    let _ = fs::remove_file(own_file);
                }
                let _ = fs::remove_dir(path);
                return Err(error);
            }
            created.push(destination);
        }
        Ok(created)
    }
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
