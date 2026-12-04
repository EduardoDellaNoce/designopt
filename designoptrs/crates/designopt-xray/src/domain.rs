//! The X-Ray configuration, the validated domain, and the work plan of a projection request.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::inputs::InputSource;
use crate::{
    ConfigurationStatus, InputProvider, InputSnapshot, ProjectionSampling, Result,
    XRayDisplayOptions, XRayError,
};
use designopt_core::DesignBox;
use designopt_sso::{BoxSsoOptions, RequirementSpace, TrimOptions, TrimmingPasses};
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

static NEXT_DOMAIN: AtomicU64 = AtomicU64::new(1);

/// One design variable: a finite design-space interval and the box interval inside it.
///
/// The box interval can have zero width, which fixes the variable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignVariable {
    /// Machine-readable name, unique in the configuration. Not blank.
    pub name: String,
    /// Axis and table name. An empty text shows `name`.
    pub display_name: String,
    /// Free description text. It changes no result.
    pub description: String,
    /// Physical unit for labels, or empty. It changes no result.
    pub unit: String,
    /// Finite lower design-space bound, below `upper`.
    pub lower: f64,
    /// Finite upper design-space bound. `upper - lower` must be finite.
    pub upper: f64,
    /// Lower box bound, in `[lower, box_upper]`.
    pub box_lower: f64,
    /// Upper box bound, in `[box_lower, upper]`.
    pub box_upper: f64,
}

impl DesignVariable {
    /// Return a validated variable with the display name `name`, no description, and no unit.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when [`validate`](Self::validate) rejects the record.
    pub fn new(
        name: impl Into<String>,
        lower: f64,
        upper: f64,
        box_lower: f64,
        box_upper: f64,
    ) -> Result<Self> {
        let name = name.into();
        let value = Self {
            display_name: name.clone(),
            name,
            description: String::new(),
            unit: String::new(),
            lower,
            upper,
            box_lower,
            box_upper,
        };
        value.validate()?;
        Ok(value)
    }

    /// Check the record.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a blank name, a nonfinite bound, `lower >= upper`, an infinite design width, or box
    /// bounds that are reversed or outside the design space.
    pub fn validate(&self) -> Result<()> {
        valid_name(&self.name)?;
        if [self.lower, self.upper, self.box_lower, self.box_upper]
            .iter()
            .any(|x| !x.is_finite())
            || self.lower >= self.upper
            || !(self.upper - self.lower).is_finite()
            || self.box_lower < self.lower
            || self.box_lower > self.box_upper
            || self.box_upper > self.upper
        {
            return Err(XRayError::InvalidInput(format!(
                "variable {} requires finite ordered, contained bounds and finite positive design width",
                self.name
            )));
        }
        Ok(())
    }

    /// Return the display name and optional physical unit for axes and inspection.
    pub fn label(&self) -> String {
        let name = if self.display_name.is_empty() {
            &self.name
        } else {
            &self.display_name
        };
        if self.unit.is_empty() {
            name.clone()
        } else {
            format!("{name} [{}]", self.unit)
        }
    }
}

/// One quantity of interest: a requirement with inclusive measure limits, and its display metadata.
///
/// A deficit at or below zero meets the limits. An inactive quantity still keeps model rejection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantityOfInterest {
    /// Machine-readable name, unique among the performance and physical quantities. Not blank.
    pub name: String,
    /// Display name for legends and tables.
    pub display_name: String,
    /// Free description text. It changes no result.
    pub description: String,
    /// Physical unit for labels, or empty. It changes no result.
    pub unit: String,
    /// Inclusive lower measure limit. Negative infinity removes the lower side.
    #[serde(with = "crate::wire::float")]
    pub lower: f64,
    /// Inclusive upper measure limit. Positive infinity removes the upper side.
    #[serde(with = "crate::wire::float")]
    pub upper: f64,
    /// For a performance quantity, false excludes its finite deficit from labels, scores, and markers.
    /// A physical quantity always defines physical feasibility; this flag does not disable it.
    pub active: bool,
    /// Red, green, and blue marker color of a violation of this quantity, each in `0..=255`.
    pub violation_color: [u8; 3],
    /// Legend text of a violation of this quantity.
    pub violation_text: String,
}

impl QuantityOfInterest {
    /// Return a validated, active quantity with the display name `name`, the violation color `[238, 102, 119]`
    /// (#EE6677, the red of bad designs), and the violation text `violated`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when [`validate`](Self::validate) rejects the record.
    pub fn new(name: impl Into<String>, lower: f64, upper: f64) -> Result<Self> {
        let name = name.into();
        let value = Self {
            display_name: name.clone(),
            name,
            description: String::new(),
            unit: String::new(),
            lower,
            upper,
            active: true,
            violation_color: [238, 102, 119],
            violation_text: "violated".into(),
        };
        value.validate()?;
        Ok(value)
    }

    /// Check the record.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a blank name, a NaN limit, `lower > upper`, `lower = +inf`, or `upper = -inf`.
    /// The last two admit no finite measure.
    pub fn validate(&self) -> Result<()> {
        valid_name(&self.name)?;
        if self.lower.is_nan()
            || self.upper.is_nan()
            || self.lower > self.upper
            || self.lower == f64::INFINITY
            || self.upper == f64::NEG_INFINITY
        {
            return Err(XRayError::InvalidInput(format!(
                "quantity {} requires ordered inclusive limits",
                self.name
            )));
        }
        Ok(())
    }
}

/// One named finite constant of the model.
///
/// [`MeasuresEvaluator`](crate::MeasuresEvaluator) passes the values in the order of
/// [`XRayConfig::parameters`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignParameter {
    /// Machine-readable name, unique among the parameters. Not blank.
    pub name: String,
    /// Finite value. A numerical input.
    pub value: f64,
    /// Physical unit for labels, or empty. It changes no result.
    pub unit: String,
    /// Free description text. It changes no result.
    pub description: String,
}

impl DesignParameter {
    /// Return a parameter without unit and description.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a blank name or a nonfinite value.
    pub fn new(name: impl Into<String>, value: f64) -> Result<Self> {
        let result = Self {
            name: name.into(),
            value,
            unit: String::new(),
            description: String::new(),
        };
        valid_name(&result.name)?;
        if !value.is_finite() {
            return Err(XRayError::InvalidInput("parameter must be finite".into()));
        }
        Ok(result)
    }
}

/// The cooperative deadline of one job.
///
/// This record does not cap domain size, retained arrays, output bytes, or rendering work.
/// Workbook and archive readers have their own input limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XRayResourceLimits {
    /// Elapsed-time limit of one job in seconds, positive and finite. Checks run between batches and stages, so
    /// a running evaluator call is not interrupted. Default: `3600.0`.
    pub maximum_wall_time_seconds: f64,
}

impl Default for XRayResourceLimits {
    fn default() -> Self {
        Self {
            maximum_wall_time_seconds: 3600.0,
        }
    }
}

impl XRayResourceLimits {
    /// Check the deadline.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the deadline is not positive and finite, or does not fit a [`std::time::Duration`].
    pub fn validate(&self) -> Result<()> {
        if !self.maximum_wall_time_seconds.is_finite()
            || self.maximum_wall_time_seconds <= 0.0
            || std::time::Duration::try_from_secs_f64(self.maximum_wall_time_seconds).is_err()
        {
            return Err(XRayError::InvalidInput(
                "the cooperative deadline must be positive, finite, and representable".into(),
            ));
        }
        Ok(())
    }
}

/// The largest sample count of one model projection request: pairs times samples per pair.
///
/// [`XRayConfig::plan_workload`] rejects a larger request before any sample exists.
/// Stored observations and optimization do not use this limit.
pub const MAXIMUM_TOTAL_PROJECTION_SAMPLES: usize = 2_000_000;

/// The size limit of untrusted session JSON input. It never limits session output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionInputLimits {
    /// The largest admitted input in bytes, checked before deserialization. In `1..usize::MAX`.
    /// Default: 200 MiB (`209_715_200`).
    pub maximum_bytes: usize,
}

impl Default for SessionInputLimits {
    fn default() -> Self {
        Self {
            maximum_bytes: 200 * 1024 * 1024,
        }
    }
}

impl SessionInputLimits {
    /// Check the limit.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for zero or `usize::MAX`. The reader needs one more byte to detect an input over the limit.
    pub fn validate(&self) -> Result<()> {
        if self.maximum_bytes == 0 || self.maximum_bytes == usize::MAX {
            return Err(XRayError::InvalidInput(
                "session input maximum_bytes must be positive and smaller than usize::MAX".into(),
            ));
        }
        Ok(())
    }
}

/// The rule that picks the one marked requirement of a bad sample that violates several performance quantities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum MarkerCriterion {
    /// Select the largest active deficit; the first tied requirement wins.
    #[default]
    Worst,
    /// Choose uniformly among the active violated requirements with the marker stream of the run
    /// seed (stream 1 of its ChaCha8 generator). The samples use stream 0, so they do not depend
    /// on this criterion.
    Random,
}

impl MarkerCriterion {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::Worst, Self::Random];

    /// Return the canonical name, the serde name of the configuration file.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Worst => "worst",
            Self::Random => "random",
        }
    }
}

// Configuration files read the choice names under the choice-name rule; writing stays canonical.
designopt_core::choice_deserialize!(MarkerCriterion);

/// Normalization and weights of the raw-measure conversion of one requirement group.
///
/// Each measure `m` of a quantity with limits `[lower, upper]` becomes a signed deficit. For each active
/// side, the directional normalized deficit is `d = (lower - m) / scale` or `d = (m - upper) / scale`. A weight
/// `w` of that side gives `d / w` when `d <= 0` and `w * d` when `d > 0`, so a weight keeps the sign of every
/// deficit and only changes margins, violation penalties, and score rankings. The larger weighted side is the
/// deficit. A measure of `+inf` gives the deficit `+inf`, the model rejection signal. `scale` is the configured
/// `normalization_factor`, or for `None` the automatic scale: the first positive finite candidate of the limit
/// span, the absolute upper limit, and the absolute lower limit, otherwise 1.
///
/// Every scale comes from the configuration, never from the measures of a batch, so a design gets the same
/// deficit in every batch, every batch size, and every stored row order. Each vector holds one entry, which applies
/// to every quantity of the group, or one entry per quantity, in their order.
///
/// Only [`MeasuresEvaluator`](crate::MeasuresEvaluator), the conversion of stored observations, and the limit
/// relabel apply these options. A custom [`XRayEvaluator`](crate::XRayEvaluator) that returns deficits owns its
/// conversion and ignores them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeasureDeficitOptions {
    /// Positive finite scales, one entry or one per quantity. A `None` entry selects the automatic scale.
    /// Default: `[None]`.
    pub normalization_factor: Vec<Option<f64>>,
    /// Positive finite weights of both sides, one entry or one per quantity. Default: `[1.0]`.
    pub weight: Vec<f64>,
    /// Positive finite weights of the lower side that replace `weight` there. Default: `None`, which uses `weight`.
    pub weight_lower_limit: Option<Vec<f64>>,
    /// Positive finite weights of the upper side that replace `weight` there. Default: `None`, which uses `weight`.
    pub weight_upper_limit: Option<Vec<f64>>,
}

impl Default for MeasureDeficitOptions {
    /// Use automatic scales and unit weights.
    fn default() -> Self {
        Self {
            normalization_factor: vec![None],
            weight: vec![1.0],
            weight_lower_limit: None,
            weight_upper_limit: None,
        }
    }
}

impl MeasureDeficitOptions {
    /// Check the options of the group `field` (`performance_deficit_options` or `physical_deficit_options`) for
    /// `count` quantities, described by `group` in the messages.
    ///
    /// # Errors
    ///
    /// `InvalidInput` that names the field when a vector is empty or has neither one entry nor one entry
    /// per quantity, a factor is not `None` and not finite and positive, or a weight is not finite and positive.
    fn validate(&self, field: &str, group: &str, count: usize) -> Result<()> {
        let length = |name: &str, length: usize| {
            if length == 1 || (length == count && count > 0) {
                Ok(())
            } else {
                Err(XRayError::InvalidInput(format!(
                    "{field}.{name} needs one entry or one entry per {group}"
                )))
            }
        };
        length("normalization_factor", self.normalization_factor.len())?;
        if self
            .normalization_factor
            .iter()
            .flatten()
            .any(|factor| !factor.is_finite() || *factor <= 0.0)
        {
            return Err(XRayError::InvalidInput(format!(
                "{field}.normalization_factor entries must be finite and positive, or None for the automatic scale"
            )));
        }
        for (name, weights) in [
            ("weight", Some(&self.weight)),
            ("weight_lower_limit", self.weight_lower_limit.as_ref()),
            ("weight_upper_limit", self.weight_upper_limit.as_ref()),
        ] {
            let Some(weights) = weights else {
                continue;
            };
            length(name, weights.len())?;
            if weights
                .iter()
                .any(|weight| !weight.is_finite() || *weight <= 0.0)
            {
                return Err(XRayError::InvalidInput(format!(
                    "{field}.{name} entries must be finite and positive"
                )));
            }
        }
        Ok(())
    }
}

/// Which projections X-Ray computes and how the native window arranges them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProjectionView {
    /// The pairs of `XRayConfig::desired_pairs`, in their order.
    #[default]
    Normal,
    /// One row per design variable: row `i` holds variable `i` on the vertical axis of every
    /// plot, against each other variable on the horizontal axis, in variable order. With `n`
    /// variables this gives `n` rows of `n - 1` plots.
    Matrix,
}

impl ProjectionView {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::Normal, Self::Matrix];

    /// Return the canonical name, the serde name of the configuration file.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Matrix => "matrix",
        }
    }
}

// Configuration files read the choice names under the choice-name rule; writing stays canonical.
designopt_core::choice_deserialize!(ProjectionView);

/// The identity of the workbook file that a configuration was read from: its provenance.
///
/// A workbook file reader ([`workbook::read_xray_workbook`](crate::workbook::read_xray_workbook) and its variants)
/// creates this record after the bounded workbook read and before it builds the configuration, for `.xlsx` and
/// `.ods` files alike.
///
/// A path, a size, and a time do not identify content. A copy, a rename, or an edit with a preserved time
/// changes them independently of the values. The SHA-256 digest identifies the bytes that the reader read. The
/// record describes the file when the reader opened it; a file that changes during the read is not detected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceWorkbook {
    /// Absolute path of the workbook as read, from `std::fs::canonicalize` with a Windows verbatim prefix removed:
    /// `\\?\C:\...` becomes `C:\...`, and `\\?\UNC\server\share\...` becomes `\\server\share\...`. A path
    /// that is not valid Unicode keeps replacement characters (U+FFFD) in place of the invalid parts.
    pub path: String,
    /// File size in bytes, from the file metadata.
    pub size_bytes: u64,
    /// Modification time in Coordinated Universal Time (UTC) as `YYYY-MM-DDTHH:MM:SS.fffffffffZ`, with nine
    /// fraction digits (exact nanoseconds), in the proleptic Gregorian calendar without leap seconds. `None` when
    /// the time lies before 1970-01-01, after 9999-12-31T23:59:59.999999999Z, or is unavailable.
    pub modified_utc: Option<String>,
    /// SHA-256 digest of the file bytes as 64 lowercase hexadecimal digits.
    pub sha256: String,
}

/// The complete numerical and display inputs of one X-Ray study.
///
/// Edit a copy, then install it with [`XRayDomain::replace_config`]. The evaluator ID names compiled code in an
/// [`EvaluatorRegistry`](crate::EvaluatorRegistry); no source text is loaded. The defaults below are those of
/// [`XRayConfig::new`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XRayConfig {
    /// The design variables, at least two, with unique names.
    pub variables: Vec<DesignVariable>,
    /// The performance quantities. Their deficits decide good and bad.
    pub quantities: Vec<QuantityOfInterest>,
    /// The physical feasibility quantities. Their deficits always apply. Default: empty.
    pub physical_quantities: Vec<QuantityOfInterest>,
    /// The model constants, in the order that a measure evaluator receives them. Default: empty.
    pub parameters: Vec<DesignParameter>,
    /// The pairs of the normal view: `[horizontal, vertical]` variable indices, distinct, without exact duplicates,
    /// at least one. Default: every unordered pair `[i, j]` with `i < j`.
    pub desired_pairs: Vec<[usize; 2]>,
    /// The registered evaluator ID. Not blank for a model; empty for stored observations.
    pub evaluator_id: String,
    /// The registered evaluator version, compared exactly. Not blank for a model. Default: `"1"`.
    pub evaluator_version: String,
    /// Named stored observations. `Some` selects stored mode and requires an empty evaluator ID. Default: `None`.
    #[serde(default)]
    pub sample_data: Option<crate::XRaySampleData>,
    /// The projection sampler and its options. Default: independent uniform sampling of each pair box.
    #[serde(default)]
    pub projection_sampling: ProjectionSampling,
    /// One-based monitor ordinal of the window. The launcher uses the last monitor when it is too large. Default: `1`.
    #[serde(default = "default_monitor")]
    pub monitor: usize,
    /// The largest number of projection columns in the window, positive. A narrow window shows fewer columns.
    /// Default: `3`.
    #[serde(default = "default_plot_columns")]
    pub maximum_number_of_plots_per_row: usize,
    /// The projections to compute. `Normal` uses `desired_pairs`; `Matrix` uses every ordered pair,
    /// row by row. Default: `Normal`.
    #[serde(default)]
    pub projection_view: ProjectionView,
    /// Equivalent pairs share one set of samples. Two pairs are equivalent when they hold the same
    /// two variables in the swapped axis order, so one pair is the transpose of the other. The pair
    /// validation rejects exact duplicates, so no two pairs share the same order. Both draw their hidden coordinates
    /// from the same box and both displayed coordinates from the design space, so one sample set
    /// is a valid draw for both; the later pair copies the samples and evaluations of the first.
    /// This saves model evaluations, but it changes the random draws of the later pairs, so the
    /// samples differ from a run without reuse. Stored observations evaluate nothing, so the flag
    /// has no effect for them. Default: true.
    #[serde(default = "default_true")]
    pub reuse_samples_of_equivalent_pairs: bool,
    /// Let a projection run copy a retained model projection whose sampling box did not change
    /// after a box-bound edit, instead of drawing and evaluating it again
    /// (see [`compute_projections_reusing`](crate::compute_projections_reusing)). It copies only
    /// from a run with the same evaluation options: samples per pair, batch size,
    /// `batch_across_pairs`, requirement space, and marker criterion. True declares that the model
    /// responses do not depend on the design-space and solution-box bounds; the run cannot check
    /// this, because the evaluator receives the whole configuration. Tradeoff: fewer model
    /// evaluations, but a seeded result differs from a full recomputation, and a stateful custom
    /// sampler gets fewer calls. A work setting: it is not a numerical input, so a change keeps
    /// evidence current. Default: false.
    #[serde(default)]
    pub reuse_unchanged_projections: bool,
    /// Batch the model rows across pairs. False samples, evaluates, and labels one pair at a time,
    /// so each evaluated pair needs at least one evaluator call. True draws the samples of every
    /// evaluated pair first, in pair order, evaluates them in batches of `batch_size` rows that span
    /// pairs, and then labels each pair by itself. The evaluator calls drop to
    /// `ceil(evaluated pairs * samples_per_pair / batch_size)`, which helps a model with a large
    /// fixed cost per call. It requires a row-independent model (see
    /// [`XRayEvaluator`](crate::XRayEvaluator)). With a sampler that only draws from the generator,
    /// the samples and the markers do not change. Tradeoffs: the samples of all evaluated pairs are
    /// in memory at once, the pair progress advances only after the last batch, and the run is
    /// serial ([`compute_projections_in_parallel`](crate::compute_projections_in_parallel)).
    /// A work setting: it is not a numerical input, so a change keeps evidence current.
    /// Stored observations evaluate nothing, so the flag has no effect for them. Default: false.
    #[serde(default)]
    pub batch_across_pairs: bool,
    /// Model samples per pair, positive. More samples show finer detail at a proportional model cost.
    /// Default: [`XRayConfig::DEFAULT_SAMPLES_PER_PAIR`].
    pub samples_per_pair: usize,
    /// The largest number of designs per evaluator call, positive. A work setting: it changes no result.
    /// Default: [`XRayConfig::DEFAULT_BATCH_SIZE`].
    pub batch_size: usize,
    /// Boolean combination of performance and physical feasibility that labels samples acceptable and useful.
    /// This field is the only source of the requirement space, also for optimization.
    /// The box optimization uses these labels. The projections keep them as data, but the plot categories do not use them.
    /// A workbook sets this field with the `requirement_space` key of its `optimization_options` cell.
    /// Default: `Omega2`.
    pub requirement_space: RequirementSpace,
    /// The rule that picks the one requirement marker of a bad sample with several violations. `None` computes
    /// exactly as `Some(MarkerCriterion::Worst)`, and the window then draws every bad sample in one common class,
    /// "Bad design", with the shared bad color and the diamond marker. `numerical_configuration` writes `None` as
    /// `Some(Worst)`, so a switch between them keeps evidence current. The workbook cannot set `None`: the writer
    /// leaves its row out, so the workbook reads back as `worst`. The JSON form of `None` is `null`.
    /// Default: `Some(Worst)`.
    pub marker_criterion: Option<MarkerCriterion>,
    /// Keep the raw measures of a measure evaluator or of stored observations in the projections. False saves
    /// memory; the deficits and labels stay, but a limit relabel ([`RelabelScope::LabelsAndLimits`]) needs the
    /// raw measures. Default: true.
    ///
    /// [`RelabelScope::LabelsAndLimits`]: crate::RelabelScope::LabelsAndLimits
    pub retain_raw_measures: bool,
    /// Box optimization options. `None` selects the defaults of the source: `BoxSsoOptions::default()` for a model,
    /// and reduced trimming with a 200-pass cap for stored observations. `Some` is used as given in both modes.
    /// Its `requirement_space` must equal the field `requirement_space` of this configuration. Default: `None`.
    #[serde(default)]
    pub optimization_options: Option<BoxSsoOptions>,
    /// The cooperative deadline of a job. A work setting: it changes no result. Default: one hour.
    pub limits: XRayResourceLimits,
    /// Display options of the native window, from the shared style rows of the workbook. They change no sample,
    /// label, or result, so they are not numerical inputs. The default keeps the native style.
    /// Saved records without this field read back with the default.
    #[serde(default)]
    pub display: XRayDisplayOptions,
    /// Normalization and weights of the conversion of raw performance measures. They are numerical inputs.
    /// Only `MeasuresEvaluator`, stored observations, and the limit relabel apply them; a custom evaluator that
    /// returns deficits ignores them. Saved records without this field read back with the default.
    #[serde(default)]
    pub performance_deficit_options: MeasureDeficitOptions,
    /// Normalization and weights of the conversion of raw physical feasibility measures, with the rules of
    /// `performance_deficit_options`. Saved records without this field read back with the default.
    #[serde(default)]
    pub physical_deficit_options: MeasureDeficitOptions,
    /// The identity of the workbook file that this configuration was read from: path, size, modification time,
    /// and SHA-256 digest. It is provenance, the recorded origin of the imported values, not a numerical input:
    /// `numerical_configuration` leaves it out, so it never makes evidence stale, and `with_display_from` keeps
    /// the producing record. A later edit of the configuration keeps it, because it describes the import, not the
    /// current state. Only the workbook file readers set it; a configuration built in code or from a workbook
    /// value tree has `None`. Saved records without this field read back with the default.
    #[serde(default)]
    pub source_workbook: Option<SourceWorkbook>,
}

impl XRayConfig {
    /// Default number of designs per evaluator call.
    pub const DEFAULT_BATCH_SIZE: usize = 10_000;
    /// Default number of samples per projection pair. A quoted empty `number_samples_per_plot` workbook value selects it.
    pub const DEFAULT_SAMPLES_PER_PAIR: usize = 3000;

    /// Reset the fields that the shared `Other Options` workbook rows set to the defaults of `XRayConfig::new`:
    /// `monitor`, `maximum_number_of_plots_per_row`, `samples_per_pair`, `marker_criterion`, `projection_view`,
    /// `reuse_samples_of_equivalent_pairs`, `reuse_unchanged_projections`, `batch_across_pairs`, `requirement_space`
    /// (which the `optimization_options` cell sets), `batch_size` (`maximum_evaluation_batch_size`), `display` (the style rows), the options of
    /// `projection_sampling` (`sampling_options`; the sampler ID and version stay), and the limits of every
    /// physical quantity, to `-inf` and `0` (`physical_lower` and `physical_upper`).
    /// The workbook reader calls it after it reads the native sheet, so a blank or absent shared value gives the
    /// default, and the native sheet supplies no hidden value.
    pub(crate) fn reset_shared_workbook_options(&mut self) {
        self.monitor = default_monitor();
        self.maximum_number_of_plots_per_row = default_plot_columns();
        self.samples_per_pair = Self::DEFAULT_SAMPLES_PER_PAIR;
        self.marker_criterion = Some(MarkerCriterion::Worst);
        self.projection_view = ProjectionView::default();
        self.reuse_samples_of_equivalent_pairs = default_true();
        self.reuse_unchanged_projections = false;
        self.batch_across_pairs = false;
        self.requirement_space = RequirementSpace::default();
        self.batch_size = Self::DEFAULT_BATCH_SIZE;
        self.display = XRayDisplayOptions::default();
        self.projection_sampling.options = serde_json::json!({});
        for quantity in &mut self.physical_quantities {
            quantity.lower = f64::NEG_INFINITY;
            quantity.upper = 0.0;
        }
    }

    /// Return a validated configuration with every unordered pair `[i, j]`, `i < j`, and the field defaults.
    ///
    /// The configuration admits any size. [`plan_workload`](Self::plan_workload) checks the work of a request.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when [`validate`](Self::validate) rejects the result, for example with fewer than two
    /// variables.
    pub fn new(
        variables: Vec<DesignVariable>,
        quantities: Vec<QuantityOfInterest>,
        evaluator_id: impl Into<String>,
    ) -> Result<Self> {
        let pairs = (0..variables.len())
            .flat_map(|i| ((i + 1)..variables.len()).map(move |j| [i, j]))
            .collect();
        Self::with_pairs(variables, quantities, evaluator_id, pairs)
    }

    /// Return a validated configuration with the given pairs and the field defaults.
    ///
    /// A pair subset avoids the work of all pairs in a large domain.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when [`validate`](Self::validate) rejects the result: for example an empty pair list, an
    /// index out of range, a pair of one variable twice, or an exact duplicate pair.
    pub fn with_pairs(
        variables: Vec<DesignVariable>,
        quantities: Vec<QuantityOfInterest>,
        evaluator_id: impl Into<String>,
        pairs: Vec<[usize; 2]>,
    ) -> Result<Self> {
        let result = Self {
            variables,
            quantities,
            physical_quantities: vec![],
            parameters: vec![],
            desired_pairs: pairs,
            evaluator_id: evaluator_id.into(),
            evaluator_version: "1".into(),
            sample_data: None,
            projection_sampling: ProjectionSampling::default(),
            monitor: default_monitor(),
            maximum_number_of_plots_per_row: default_plot_columns(),
            projection_view: ProjectionView::Normal,
            reuse_samples_of_equivalent_pairs: true,
            reuse_unchanged_projections: false,
            batch_across_pairs: false,
            samples_per_pair: Self::DEFAULT_SAMPLES_PER_PAIR,
            batch_size: Self::DEFAULT_BATCH_SIZE,
            requirement_space: RequirementSpace::Omega2,
            marker_criterion: Some(MarkerCriterion::Worst),
            retain_raw_measures: true,
            optimization_options: None,
            limits: XRayResourceLimits::default(),
            display: XRayDisplayOptions::default(),
            performance_deficit_options: MeasureDeficitOptions::default(),
            physical_deficit_options: MeasureDeficitOptions::default(),
            source_workbook: None,
        };
        result.validate()?;
        Ok(result)
    }

    /// Check the complete configuration: records, names, pairs, evaluator identity, options, and work settings.
    ///
    /// Stored observations are checked value by value: finite designs and measures without NaN.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an invalid record, deadline, sampler, display, deficit, or optimization option; stored
    /// observations together with an evaluator ID, or stored values that do not match the records; a blank
    /// evaluator ID or version of a model; fewer than two variables; a blank or repeated name; a nonfinite
    /// parameter; an invalid or repeated pair; a zero monitor, column count, batch size, or sample count, or an
    /// empty pair list; and an optimization requirement space that differs from `requirement_space`.
    pub fn validate(&self) -> Result<()> {
        self.validate_with(ObservationCheck::Values)
    }

    /// Validate as `validate` does. `observations` selects whether the stored values are scanned again.
    ///
    /// `ObservationCheck::Shape` is only for observations that a validated configuration already
    /// holds. Their values cannot change after construction, so a second value scan gives the same
    /// answer. The names and widths are always compared with the records of this configuration.
    pub(crate) fn validate_with(&self, observations: ObservationCheck) -> Result<()> {
        self.limits.validate()?;
        if let Some(data) = &self.sample_data {
            if !self.evaluator_id.is_empty() {
                return Err(XRayError::InvalidInput(
                    "choose stored observations or a model evaluator, never both".into(),
                ));
            }
            match observations {
                ObservationCheck::Values => data.validate_for_config(self)?,
                ObservationCheck::Shape => data.validate_columns_for_config(self)?,
            }
        } else {
            valid_name(&self.evaluator_id)?;
            valid_name(&self.evaluator_version)?;
        }
        self.projection_sampling.validate()?;
        self.display.validate()?;
        self.performance_deficit_options.validate(
            "performance_deficit_options",
            "performance quantity",
            self.quantities.len(),
        )?;
        self.physical_deficit_options.validate(
            "physical_deficit_options",
            "physical feasibility quantity",
            self.physical_quantities.len(),
        )?;
        if self.monitor == 0 || self.maximum_number_of_plots_per_row == 0 {
            return Err(XRayError::InvalidInput(
                "monitor must be one-based and projection columns must be positive".into(),
            ));
        }
        if self.variables.len() < 2 {
            return Err(XRayError::InvalidInput(
                "X-Ray requires at least two design variables".into(),
            ));
        }
        unique_names(self.variables.iter().map(|x| x.name.as_str()))?;
        unique_names(
            self.quantities
                .iter()
                .chain(&self.physical_quantities)
                .map(|x| x.name.as_str()),
        )?;
        unique_names(self.parameters.iter().map(|x| x.name.as_str()))?;
        for x in &self.variables {
            x.validate()?;
        }
        for x in self.quantities.iter().chain(&self.physical_quantities) {
            x.validate()?;
        }
        for x in &self.parameters {
            if !x.value.is_finite() {
                return Err(XRayError::InvalidInput(
                    "parameter values must be finite".into(),
                ));
            }
        }
        let mut seen = BTreeSet::new();
        for &[a, b] in &self.desired_pairs {
            if a >= self.variables.len()
                || b >= self.variables.len()
                || a == b
                || !seen.insert([a, b])
            {
                return Err(XRayError::InvalidInput(
                    "projection pairs require distinct valid indices and no exact duplicates"
                        .into(),
                ));
            }
        }
        if self.desired_pairs.is_empty() || self.batch_size == 0 || self.samples_per_pair == 0 {
            return Err(XRayError::InvalidInput(
                "select at least one pair, positive samples per pair, and a positive evaluation batch size".into(),
            ));
        }
        if let Some(options) = &self.optimization_options {
            options.validate()?;
            if options.requirement_space != self.requirement_space {
                return Err(XRayError::InvalidInput(
                    "optimization_options.requirement_space must equal the configuration requirement_space".into(),
                ));
            }
        }
        Ok(())
    }

    /// Return the projection pairs of the configured view, in plot order. Each pair holds the
    /// horizontal variable index, then the vertical one.
    pub fn projection_pairs(&self) -> Vec<[usize; 2]> {
        match self.projection_view {
            ProjectionView::Normal => self.desired_pairs.clone(),
            ProjectionView::Matrix => matrix_pairs(self.variables.len()),
        }
    }

    /// Return, for each pair of `projection_pairs`, the index of the earlier equivalent pair whose
    /// samples it reuses, or `None` when the pair draws its own samples. Without
    /// `reuse_samples_of_equivalent_pairs`, and for stored observations, every entry is `None`.
    pub fn sample_sources(&self) -> Vec<Option<usize>> {
        let pairs = self.projection_pairs();
        let reuse = self.reuse_samples_of_equivalent_pairs && self.sample_data.is_none();
        let mut first = BTreeMap::new();
        pairs
            .iter()
            .enumerate()
            .map(|(k, &[a, b])| {
                if !reuse {
                    return None;
                }
                let key = [a.min(b), a.max(b)];
                match first.get(&key) {
                    Some(&source) => Some(source),
                    None => {
                        first.insert(key, k);
                        None
                    }
                }
            })
            .collect()
    }

    /// Return whether two pairs of `projection_pairs` hold the same two variables in the swapped
    /// axis order. Only then can `reuse_samples_of_equivalent_pairs` change a draw.
    pub fn has_equivalent_pairs(&self) -> bool {
        let mut seen = BTreeSet::new();
        !self
            .projection_pairs()
            .into_iter()
            .all(|[a, b]| seen.insert([a.min(b), a.max(b)]))
    }

    /// Return the box optimization options that a run of this configuration uses.
    /// A stored configuration without options trims with reduced passes and a 200-pass cap.
    /// A model configuration without options uses `BoxSsoOptions::default()`.
    /// The requirement space of the result always equals `self.requirement_space`.
    pub fn effective_optimization_options(&self) -> BoxSsoOptions {
        let mut options = match &self.optimization_options {
            Some(options) => options.clone(),
            None if self.sample_data.is_some() => BoxSsoOptions {
                trimming: TrimOptions {
                    passes: TrimmingPasses::Reduced,
                    maximum_passes: Some(200),
                    ..Default::default()
                },
                ..Default::default()
            },
            None => BoxSsoOptions::default(),
        };
        options.requirement_space = self.requirement_space;
        options
    }

    /// Count and admit one projection request before any sample or evaluator array exists.
    ///
    /// A configuration above [`MAXIMUM_TOTAL_PROJECTION_SAMPLES`] stays valid; only a request is refused.
    /// The returned plan has exact pair, row, and panel counts. Its numeric channel layout stays empty until the
    /// first evaluator batch of a run.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the pairs times the samples per pair exceed [`MAXIMUM_TOTAL_PROJECTION_SAMPLES`] or
    /// overflow, and the stored-row errors of a stored configuration.
    pub fn plan_workload(&self) -> Result<XRayWorkPlan> {
        if self.sample_data.is_some() {
            return Ok(self.plan_stored_workload()?.0);
        }
        if self.samples_per_pair == 0 {
            return Err(XRayError::InvalidInput(
                "samples per pair must be positive".into(),
            ));
        }
        let pairs = self.projection_pairs();
        let rows = checked_mul(pairs.len(), self.samples_per_pair)?;
        if rows > MAXIMUM_TOTAL_PROJECTION_SAMPLES {
            return Err(XRayError::InvalidInput(format!(
                "{} projection pairs with {} samples each require {} total projection samples; the limit is {}. Select fewer pairs or fewer samples per pair.",
                pairs.len(),
                self.samples_per_pair,
                rows,
                MAXIMUM_TOTAL_PROJECTION_SAMPLES
            )));
        }
        // A pair that reuses the samples of an equivalent pair draws and evaluates nothing.
        let drawn = self
            .sample_sources()
            .iter()
            .filter(|source| source.is_none())
            .count();
        Ok(XRayWorkPlan {
            figure_count: pairs.len(),
            pairs,
            samples_per_pair: self.samples_per_pair,
            sample_count: rows,
            evaluation_count: checked_mul(drawn, self.samples_per_pair)?,
            numeric_channel_layout: Vec::new(),
            retained_numeric_bytes: 0,
            source_mode: crate::XRaySourceMode::Model,
            per_pair_counts: vec![],
        })
    }

    /// Plan a stored-data request, and return the eligible source rows of each pair with the plan.
    /// Output: the plan with the actual row count per pair, and one ascending row-index list per pair, in pair order.
    /// The stored arrays are validated once for all pairs. `compute_stored_projections` keeps the row lists,
    /// so one request selects the rows of each pair only once.
    pub(crate) fn plan_stored_workload(&self) -> Result<(XRayWorkPlan, Vec<Vec<usize>>)> {
        self.stored_work_plan(crate::stored::pair_row_indices(self)?)
    }

    /// Build the stored-data plan from the eligible source rows of each pair, and return it with the rows.
    /// Input: one row-index list per pair of `projection_pairs`, in pair order, as `pair_row_indices` returns them.
    /// A caller that has validated this configuration selects the rows without a second value scan.
    pub(crate) fn stored_work_plan(
        &self,
        pair_rows: Vec<Vec<usize>>,
    ) -> Result<(XRayWorkPlan, Vec<Vec<usize>>)> {
        let per_pair_counts: Vec<usize> = pair_rows.iter().map(Vec::len).collect();
        let sample_count = per_pair_counts.iter().try_fold(0usize, |total, count| {
            total.checked_add(*count).ok_or_else(overflow)
        })?;
        let pairs = self.projection_pairs();
        let plan = XRayWorkPlan {
            figure_count: pairs.len(),
            pairs,
            samples_per_pair: 0,
            sample_count,
            evaluation_count: 0,
            numeric_channel_layout: vec![],
            retained_numeric_bytes: 0,
            source_mode: crate::XRaySourceMode::Stored,
            per_pair_counts,
        };
        Ok((plan, pair_rows))
    }

    /// Return whether projections evaluate a model or select direct stored observations.
    pub fn source_mode(&self) -> crate::XRaySourceMode {
        if self.sample_data.is_some() {
            crate::XRaySourceMode::Stored
        } else {
            crate::XRaySourceMode::Model
        }
    }

    /// Align stored columns to current records before installing or reading a complete configuration.
    pub(crate) fn align_stored_columns(&mut self) -> Result<()> {
        if let Some(data) = &self.sample_data {
            let variables = self
                .variables
                .iter()
                .map(|item| item.name.clone())
                .collect::<Vec<_>>();
            let quantities = self
                .quantities
                .iter()
                .map(|item| item.name.clone())
                .collect::<Vec<_>>();
            if data.variable_names() != variables.as_slice()
                || data.quantity_names() != quantities.as_slice()
            {
                self.sample_data = Some(data.aligned(&variables, &quantities)?);
            }
        }
        Ok(())
    }

    /// Return the finite outer design box with one coordinate per declared variable.
    ///
    /// # Errors
    ///
    /// The [`DesignBox::new`] error for bounds that a validated configuration cannot hold.
    pub fn design_space(&self) -> Result<DesignBox> {
        Ok(DesignBox::new(
            Array1::from_iter(self.variables.iter().map(|x| x.lower)),
            Array1::from_iter(self.variables.iter().map(|x| x.upper)),
        )?)
    }

    /// Return the solution box, the box intervals of the variables. A zero-width interval is valid.
    ///
    /// # Errors
    ///
    /// The [`DesignBox::new`] error for bounds that a validated configuration cannot hold.
    pub fn solution_box(&self) -> Result<DesignBox> {
        Ok(DesignBox::new(
            Array1::from_iter(self.variables.iter().map(|x| x.box_lower)),
            Array1::from_iter(self.variables.iter().map(|x| x.box_upper)),
        )?)
    }

    /// Serialize only the result-affecting configuration, including the sampler and optimization options.
    ///
    /// Display names, descriptions, units, colors, violation text, monitor, grid layout, and the display options of
    /// the window do not change numerical evidence.
    /// The projection view enters only through the pairs it selects, so a normal view whose pairs
    /// equal the matrix pairs has the same identity as the matrix view. Sample reuse enters only
    /// when some pairs are equivalent, because only then does it change the draws.
    /// The deadline, the evaluation batch size, `batch_across_pairs`, and `reuse_unchanged_projections` are work
    /// settings, so they do not make evidence stale. Samples are drawn before batching, and conversion scales come from
    /// limits and the configured conversion options, so the batch settings do not change a result of a row-independent
    /// model. A copied projection names the run that drew it ([`ProjectionResult::reused`](crate::ProjectionResult::reused)).
    /// Stored observations appear as their [`ObservationDigest`](crate::ObservationDigest) record, as in
    /// [`stamp_configuration`](Self::stamp_configuration).
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the JSON serialization fails.
    pub fn numerical_configuration(&self) -> Result<String> {
        serialized_text(&self.numerical_record())
    }

    /// Serialize the complete configuration as `ConfigurationStamp::configuration` holds it.
    ///
    /// Output: the text of `serde_json::to_string`, except that stored observations appear as
    /// their `ObservationDigest` record (rows, column counts, and SHA-256 digest) instead of every
    /// value. A configuration without stored observations gives exactly the `serde_json` text.
    /// The digest of shared observations is computed once, so this text costs no pass over the stored rows, and
    /// its length does not grow with them.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the JSON serialization fails.
    pub fn stamp_configuration(&self) -> Result<String> {
        serialized_text(&self.stamp_record())
    }

    /// Return a copy of this configuration whose stored observations serialize as their digest
    /// record. The copy shares the observations, so it copies no stored row.
    fn stamp_record(&self) -> XRayConfig {
        let mut record = self.clone();
        record.sample_data = self
            .sample_data
            .as_ref()
            .map(crate::XRaySampleData::digest_form);
        record
    }

    /// Return the copy of this configuration that `numerical_configuration` serializes: the
    /// result-affecting fields keep their values, and every other field takes a fixed value.
    /// Stored observations serialize as their digest record.
    fn numerical_record(&self) -> XRayConfig {
        let mut numerical = self.stamp_record();
        numerical.desired_pairs = self.projection_pairs();
        numerical.projection_view = ProjectionView::Normal;
        if self.sample_data.is_some() || !self.has_equivalent_pairs() {
            numerical.reuse_samples_of_equivalent_pairs = true;
        }
        numerical.monitor = default_monitor();
        numerical.maximum_number_of_plots_per_row = default_plot_columns();
        numerical.limits = XRayResourceLimits::default();
        numerical.batch_size = XRayConfig::DEFAULT_BATCH_SIZE;
        numerical.reuse_unchanged_projections = false;
        numerical.batch_across_pairs = false;
        numerical.display = XRayDisplayOptions::default();
        // The workbook identity is provenance, not a numerical input.
        numerical.source_workbook = None;
        // The common bad class computes as the worst criterion, so both have one numerical identity.
        numerical.marker_criterion = Some(self.marker_criterion.unwrap_or_default());
        for variable in &mut numerical.variables {
            variable.display_name.clear();
            variable.description.clear();
            variable.unit.clear();
        }
        for quantity in numerical
            .quantities
            .iter_mut()
            .chain(&mut numerical.physical_quantities)
        {
            quantity.display_name.clear();
            quantity.description.clear();
            quantity.unit.clear();
            quantity.violation_color = [0, 0, 0];
            quantity.violation_text.clear();
        }
        for parameter in &mut numerical.parameters {
            parameter.description.clear();
            parameter.unit.clear();
        }
        numerical
    }

    /// Return this producing configuration with the display fields of `current`, matched by record name.
    ///
    /// Unmatched historical records keep their producing labels. This never changes bounds, activation, limits,
    /// or sample data.
    /// The current `marker_criterion` replaces the producing one when both compute with the same rule, that is,
    /// a switch between `None` and `Some(Worst)`: the window then shows the new bad classes without a new
    /// computation. Another criterion keeps the producing one, because it changes the computed markers.
    /// The producing `source_workbook` stays, because it names the file that the producing inputs came from.
    pub fn with_display_from(&self, current: &Self) -> Self {
        let mut displayed = self.clone();
        displayed.monitor = current.monitor;
        displayed.maximum_number_of_plots_per_row = current.maximum_number_of_plots_per_row;
        displayed.display = current.display.clone();
        if self.marker_criterion.unwrap_or_default() == current.marker_criterion.unwrap_or_default()
        {
            displayed.marker_criterion = current.marker_criterion;
        }
        for variable in &mut displayed.variables {
            if let Some(source) = current
                .variables
                .iter()
                .find(|source| source.name == variable.name)
            {
                variable.display_name.clone_from(&source.display_name);
                variable.description.clone_from(&source.description);
                variable.unit.clone_from(&source.unit);
            }
        }
        for (quantities, sources) in [
            (&mut displayed.quantities, &current.quantities),
            (
                &mut displayed.physical_quantities,
                &current.physical_quantities,
            ),
        ] {
            for quantity in quantities {
                if let Some(source) = sources.iter().find(|source| source.name == quantity.name) {
                    quantity.display_name.clone_from(&source.display_name);
                    quantity.description.clone_from(&source.description);
                    quantity.unit.clone_from(&source.unit);
                    quantity.violation_color = source.violation_color;
                    quantity.violation_text.clone_from(&source.violation_text);
                }
            }
        }
        for parameter in &mut displayed.parameters {
            if let Some(source) = current
                .parameters
                .iter()
                .find(|source| source.name == parameter.name)
            {
                parameter.description.clone_from(&source.description);
                parameter.unit.clone_from(&source.unit);
            }
        }
        displayed
    }
}

/// How `XRayConfig::validate_with` checks the stored observations of a configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObservationCheck {
    /// Scan every stored value and compare the column names and widths with the records.
    Values,
    /// Compare only the column names and widths. Use it only for observations that passed the
    /// value scan before, because the stored values never change after construction.
    Shape,
}

/// The exact counts of one projection request: pairs, rows, model evaluations, and retained channel bytes.
///
/// The counts are exact, not memory or time estimates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XRayWorkPlan {
    /// The pairs of [`XRayConfig::projection_pairs`], in plot order.
    pub pairs: Vec<[usize; 2]>,
    /// Model rows per pair. Zero for stored observations, which run no sampler or evaluator.
    pub samples_per_pair: usize,
    /// Rows over all panels: pairs times samples per pair, or the sum of the eligible stored rows.
    pub sample_count: usize,
    /// Designs that the model evaluates. A pair that reuses samples or a retained projection adds none.
    /// Zero for stored observations.
    pub evaluation_count: usize,
    /// The number of projections, one per pair.
    pub figure_count: usize,
    /// The retained row-aligned channels and their element types. Empty before the first evaluator batch.
    pub numeric_channel_layout: Vec<crate::NumericChannelLayout>,
    /// Rows times the bytes per row of the retained deficits, raw measures, and extra channels.
    /// It excludes samples, labels, metadata, and allocation overhead, and counts shared arrays once
    /// per panel row, so it is an exact channel-byte count, not a process-memory estimate.
    pub retained_numeric_bytes: usize,
    /// Whether the request evaluates a model or selects stored rows.
    pub source_mode: crate::XRaySourceMode,
    /// Actual eligible rows per stored panel. Empty for equally sized model panels.
    pub per_pair_counts: Vec<usize>,
}

/// A validated configuration with a process-local identity and a numerical revision.
///
/// The identity and the revision let a result prove which inputs produced it. A [`ConfigurationStamp`] records
/// them with the numerical configuration text and the declared collaborator inputs. A replacement that changes a
/// numerical input increases the revision; a display-only replacement keeps it. A clone keeps the identity, so a
/// background job can compute on an independent snapshot and its result still matches the live domain.
#[derive(Debug, Clone)]
pub struct XRayDomain {
    config: XRayConfig,
    /// The serialized texts of `config` that each configuration stamp shares. The first stamp of
    /// an installed configuration builds them, and `replace_config` installs an empty record.
    /// A clone shares this record, because it holds the same configuration. So the texts that a
    /// job snapshot builds also serve the domain of the window, and no thread serializes twice.
    serialized: Arc<OnceLock<SerializedConfiguration>>,
    identity: u64,
    revision: u64,
    evaluator_inputs: InputSource,
    sampler_inputs: InputSource,
}

impl XRayDomain {
    /// Validate a complete configuration and assign a new process-local identity, with revision 0.
    ///
    /// Stored observations are aligned to the variable and quantity names, and get their SHA-256 digest here,
    /// once. The stamps of this domain, and of every edit that keeps these observations, reuse it.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when [`XRayConfig::validate`] rejects the configuration or the stored columns cannot be
    /// aligned.
    pub fn new(mut config: XRayConfig) -> Result<Self> {
        config.align_stored_columns()?;
        config.validate()?;
        if let Some(data) = &config.sample_data {
            data.observation_digest();
        }
        Ok(Self {
            config,
            serialized: Arc::default(),
            identity: NEXT_DOMAIN.fetch_add(1, Ordering::Relaxed),
            revision: 0,
            evaluator_inputs: InputSource::Undeclared,
            sampler_inputs: InputSource::Undeclared,
        })
    }
    /// Return a stored-observation domain: the records and limits of `config` with the observations `data`.
    ///
    /// The evaluator ID and version are cleared, so no model can produce evidence for this domain. The stored
    /// columns are aligned to the records by name.
    ///
    /// # Errors
    ///
    /// The errors of [`XRayDomain::new`].
    pub fn from_samples(mut config: XRayConfig, data: crate::XRaySampleData) -> Result<Self> {
        config.evaluator_id.clear();
        config.evaluator_version.clear();
        config.sample_data = Some(data);
        Self::new(config)
    }
    /// Return the live configuration. Edit a clone and install it with [`replace_config`](Self::replace_config).
    pub fn config(&self) -> &XRayConfig {
        &self.config
    }
    /// Return the process-local identity. A result of another domain never matches this one.
    pub fn identity(&self) -> u64 {
        self.identity
    }
    /// Return the numerical revision. A replacement that changes only display fields keeps it.
    pub fn revision(&self) -> u64 {
        self.revision
    }
    /// Validate and install a complete replacement. A failure leaves the domain unchanged.
    ///
    /// The revision increases when the numerical configuration text changes. When the pair list is unchanged, each
    /// pair follows its variable names, so a reordered variable list keeps the shown pairs.
    ///
    /// When the replacement holds a clone of the installed stored observations, the validation
    /// compares only their names and widths with the new records. The installed configuration
    /// passed the value scan, and the shared values cannot change, so a second scan cannot fail.
    /// The revision check compares numerical texts, which hold the kept digest of the shared
    /// observations. A drag of a bound therefore costs no pass over the stored rows. New stored
    /// observations are scanned and get their digest once, here.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the replacement changes the source mode (model or stored), changes the names or order
    /// of the stored physical quantities, or fails validation.
    pub fn replace_config(&mut self, mut config: XRayConfig) -> Result<()> {
        if config.source_mode() != self.config.source_mode() {
            return Err(XRayError::InvalidInput(
                "source mode cannot change within an existing domain; construct a new domain"
                    .into(),
            ));
        }
        if self.config.sample_data.is_some()
            && config
                .physical_quantities
                .iter()
                .map(|item| &item.name)
                .ne(self
                    .config
                    .physical_quantities
                    .iter()
                    .map(|item| &item.name))
        {
            return Err(XRayError::InvalidInput("stored physical columns retain their declared order; construct a new domain to change their names or order".into()));
        }
        if config.desired_pairs == self.config.desired_pairs {
            config.desired_pairs = pairs_following_names(&self.config, &config);
        }
        config.align_stored_columns()?;
        let shared_observations = matches!(
            (&self.config.sample_data, &config.sample_data),
            (Some(old), Some(new)) if old.shares_observations_with(new)
        );
        config.validate_with(if shared_observations {
            ObservationCheck::Shape
        } else {
            ObservationCheck::Values
        })?;
        let revision =
            if self.config.numerical_configuration()? == config.numerical_configuration()? {
                self.revision
            } else {
                self.revision.checked_add(1).ok_or_else(overflow)?
            };
        self.serialized = Arc::default();
        self.config = config;
        self.revision = revision;
        Ok(())
    }
    /// Replace the box bounds with `bounds`, as [`replace_config`](Self::replace_config) does.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the dimension differs from the variable count or a bound leaves the design space.
    pub fn set_solution_box(&mut self, bounds: &DesignBox) -> Result<()> {
        if bounds.dimension() != self.config.variables.len() {
            return Err(XRayError::InvalidInput(
                "solution box dimension mismatch".into(),
            ));
        }
        let mut config = self.config.clone();
        for (i, x) in config.variables.iter_mut().enumerate() {
            x.box_lower = bounds.lower()[i];
            x.box_upper = bounds.upper()[i];
        }
        self.replace_config(config)
    }
    /// Bind a live observer of the evaluator inputs, or remove it with `None`.
    ///
    /// The observer is called once here to check its declaration. A later change of the declared values makes
    /// evidence stale without a revision change.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a stored domain with `Some`, and the errors of the observer and of
    /// [`InputSnapshot::validate`].
    pub fn set_evaluator_input_provider(&mut self, provider: Option<InputProvider>) -> Result<()> {
        if self.config.sample_data.is_some() && provider.is_some() {
            return Err(XRayError::InvalidInput(
                "stored observations cannot bind an evaluator".into(),
            ));
        }
        let source = provider.map_or(InputSource::Undeclared, InputSource::Live);
        let _ = source.capture()?;
        self.evaluator_inputs = source;
        Ok(())
    }
    /// Bind a live observer of the inputs of a custom sampler, or remove it with `None`.
    ///
    /// # Errors
    ///
    /// As [`set_evaluator_input_provider`](Self::set_evaluator_input_provider).
    pub fn set_sampler_input_provider(&mut self, provider: Option<InputProvider>) -> Result<()> {
        if self.config.sample_data.is_some() && provider.is_some() {
            return Err(XRayError::InvalidInput(
                "stored observations cannot bind a sampler".into(),
            ));
        }
        let source = provider.map_or(InputSource::Undeclared, InputSource::Live);
        let _ = source.capture()?;
        self.sampler_inputs = source;
        Ok(())
    }
    /// Copy the declared evaluator inputs. `None` means no declaration, not a model without inputs.
    ///
    /// # Errors
    ///
    /// The errors of a live observer and of [`InputSnapshot::validate`].
    pub fn evaluator_input_snapshot(&self) -> Result<Option<InputSnapshot>> {
        self.evaluator_inputs.capture()
    }
    /// Copy the declared inputs of a custom sampler. `None` means no declaration; the built-in samplers need none.
    ///
    /// # Errors
    ///
    /// As [`evaluator_input_snapshot`](Self::evaluator_input_snapshot).
    pub fn sampler_input_snapshot(&self) -> Result<Option<InputSnapshot>> {
        self.sampler_inputs.capture()
    }
    /// Return a copy with the declared collaborator inputs frozen, and the same identity and revision.
    ///
    /// An input-aware factory ([`EvaluatorRegistry::register_with_inputs`](crate::EvaluatorRegistry::register_with_inputs))
    /// builds an independent evaluator from the frozen values.
    ///
    /// # Errors
    ///
    /// As [`evaluator_input_snapshot`](Self::evaluator_input_snapshot).
    pub fn snapshot(&self) -> Result<Self> {
        self.snapshot_collaborators(true, true)
    }
    /// Freeze only collaborators whose factories accept captured inputs; retain live observers for shared collaborators.
    pub(crate) fn snapshot_collaborators(&self, evaluator: bool, sampler: bool) -> Result<Self> {
        let mut snapshot = self.clone();
        if evaluator {
            snapshot.evaluator_inputs = InputSource::Captured(self.evaluator_input_snapshot()?);
        }
        if sampler {
            snapshot.sampler_inputs = InputSource::Captured(self.sampler_input_snapshot()?);
        }
        Ok(snapshot)
    }
    /// Report whether an explicitly attached evaluator observer is live rather than imported data.
    pub(crate) fn evaluator_input_observer_live(&self) -> bool {
        self.evaluator_inputs.is_live()
    }
    /// Report whether an explicitly attached sampler observer is live rather than imported data.
    pub(crate) fn sampler_input_observer_live(&self) -> bool {
        self.sampler_inputs.is_live()
    }
    /// Retain archived declarations without attaching a live model. Restoration cannot certify current executable inputs.
    pub(crate) fn restore_input_snapshots(
        &mut self,
        evaluator: Option<InputSnapshot>,
        sampler: Option<InputSnapshot>,
    ) -> Result<()> {
        if let Some(inputs) = &evaluator {
            inputs.validate()?;
        }
        if let Some(inputs) = &sampler {
            inputs.validate()?;
        }
        self.evaluator_inputs = InputSource::Captured(evaluator);
        self.sampler_inputs = InputSource::Captured(sampler);
        Ok(())
    }
    /// Compare the producing inputs of evidence with the current inputs. `None` means that no evidence exists.
    ///
    /// [`ConfigurationStatus`] describes each flag.
    ///
    /// # Errors
    ///
    /// The errors of the live input observers and of the configuration serialization.
    pub fn configuration_status(
        &self,
        producing: Option<&ConfigurationStamp>,
    ) -> Result<ConfigurationStatus> {
        let evaluator_inputs = self.evaluator_input_snapshot()?;
        let sampler_inputs = self.sampler_input_snapshot()?;
        let inputs_match = match producing {
            Some(stamp) => self.matches_with_inputs(stamp, &evaluator_inputs, &sampler_inputs)?,
            None => false,
        };
        if self.config.sample_data.is_some() {
            return Ok(ConfigurationStatus {
                producing_inputs_available: producing.is_some(),
                inputs_match,
                inputs_changed: producing.is_some() && !inputs_match,
                provenance_verifiable: producing.is_some() && inputs_match,
                evaluator_inputs_verifiable: producing.is_some() && inputs_match,
                sampler_inputs_verifiable: producing.is_some() && inputs_match,
                results_are_stale: producing.is_some() && !inputs_match,
            });
        }
        let evaluator_inputs_verifiable = self.evaluator_inputs.is_live()
            && evaluator_inputs
                .as_ref()
                .is_some_and(|inputs| inputs.complete)
            && producing
                .and_then(|stamp| stamp.evaluator_inputs.as_ref())
                .is_some_and(|inputs| inputs.complete);
        let producing_builtin_sampler = producing
            .map(|stamp| {
                serde_json::from_str::<XRayConfig>(&stamp.numerical_configuration)
                    .map(|config| config.projection_sampling.is_builtin())
                    .map_err(|error| {
                        XRayError::InvalidInput(format!(
                            "invalid producing numerical configuration: {error}"
                        ))
                    })
            })
            .transpose()?
            .unwrap_or(false);
        let sampler_inputs_verifiable = (self.config.projection_sampling.is_builtin()
            && producing_builtin_sampler)
            || (self.sampler_inputs.is_live()
                && sampler_inputs
                    .as_ref()
                    .is_some_and(|inputs| inputs.complete)
                && producing
                    .and_then(|stamp| stamp.sampler_inputs.as_ref())
                    .is_some_and(|inputs| inputs.complete));
        Ok(ConfigurationStatus {
            producing_inputs_available: producing.is_some(),
            inputs_match,
            inputs_changed: producing.is_some() && !inputs_match,
            provenance_verifiable: producing.is_some()
                && evaluator_inputs_verifiable
                && sampler_inputs_verifiable,
            evaluator_inputs_verifiable,
            sampler_inputs_verifiable: producing.is_some() && sampler_inputs_verifiable,
            results_are_stale: producing.is_some() && !inputs_match,
        })
    }
    /// Return the stamp of the current inputs: identity, revision, both configuration texts, and the declared
    /// collaborator inputs.
    ///
    /// Only declared collaborator values can be compared later. The texts are
    /// [`XRayConfig::stamp_configuration`] and [`XRayConfig::numerical_configuration`], so stored
    /// observations appear as their digest record. They are shared with the serialization
    /// that the first stamp of the installed configuration made, so a stamp copies no text. They
    /// equal a new serialization, because the configuration changes only through `new` and `replace_config`.
    ///
    /// # Errors
    ///
    /// The errors of the live input observers and of the configuration serialization.
    pub fn stamp(&self) -> Result<ConfigurationStamp> {
        let evaluator_inputs = self.evaluator_input_snapshot()?;
        let sampler_inputs = self.sampler_input_snapshot()?;
        let texts = self.texts()?;
        Ok(ConfigurationStamp {
            domain_identity: self.identity,
            domain_revision: self.revision,
            configuration: Arc::clone(&texts.full),
            numerical_configuration: Arc::clone(&texts.numerical),
            evaluator_inputs,
            sampler_inputs,
        })
    }

    /// Return whether `stamp` equals a new stamp of this domain. The result and the capture errors
    /// are those of `self.stamp()? == *stamp`.
    ///
    /// A stamp of another domain or of another revision differs in a compared field, so this check
    /// returns false without the configuration texts. A bound edit therefore never serializes the
    /// configuration for this check. A stamp of the current revision is compared with the kept
    /// texts, without a copy of them.
    pub fn stamp_matches(&self, stamp: &ConfigurationStamp) -> Result<bool> {
        let evaluator_inputs = self.evaluator_input_snapshot()?;
        let sampler_inputs = self.sampler_input_snapshot()?;
        self.matches_with_inputs(stamp, &evaluator_inputs, &sampler_inputs)
    }

    /// Return whether `stamp` equals a stamp of this domain with the given captured inputs.
    fn matches_with_inputs(
        &self,
        stamp: &ConfigurationStamp,
        evaluator_inputs: &Option<InputSnapshot>,
        sampler_inputs: &Option<InputSnapshot>,
    ) -> Result<bool> {
        if stamp.domain_identity != self.identity || stamp.domain_revision != self.revision {
            return Ok(false);
        }
        Ok(stamp.matches(
            self.identity,
            self.revision,
            &self.texts()?.numerical,
            evaluator_inputs,
            sampler_inputs,
        ))
    }

    /// Return the serialized texts of the installed configuration. The first call builds them.
    fn texts(&self) -> Result<&SerializedConfiguration> {
        if let Some(texts) = self.serialized.get() {
            return Ok(texts);
        }
        let texts = SerializedConfiguration::new(&self.config)?;
        Ok(self.serialized.get_or_init(|| texts))
    }
}

impl XRayDomain {
    /// Observe a declaration inside the job clock. A slow observer cannot permit an over-deadline model call.
    pub(crate) fn stamp_checked(&self, control: &crate::JobControl) -> Result<ConfigurationStamp> {
        control.check()?;
        let stamp = self.stamp()?;
        control.check()?;
        Ok(stamp)
    }

    /// Return whether `stamp` still describes this domain, with the job clock checked before and after.
    /// The answer and the errors are those of `stamp_checked(control)? == *stamp`, but no stamp is built.
    /// A job uses it before each evaluator batch and before it returns, so a slow observer cannot
    /// permit an over-deadline model call.
    pub(crate) fn stamp_matches_checked(
        &self,
        stamp: &ConfigurationStamp,
        control: &crate::JobControl,
    ) -> Result<bool> {
        control.check()?;
        let matches = self.stamp_matches(stamp)?;
        control.check()?;
        Ok(matches)
    }
}
/// The serialized texts of one installed configuration, kept with the domain.
///
/// Each projection request takes several stamps, and each job checks its stamp before every
/// evaluator batch. The domain therefore serializes an installed configuration at most once: its
/// first stamp builds this record, and later stamps share the texts. The configuration field of
/// `XRayDomain` is private and changes only through `new` and `replace_config`, which both install
/// an empty record. So the texts always equal a new serialization. Stored observations appear in
/// both texts as their digest record, so the texts stay small also for many stored rows.
/// The stamps share these texts and do not copy them.
#[derive(Debug, Clone)]
struct SerializedConfiguration {
    /// The complete configuration, as `XRayConfig::stamp_configuration`.
    full: Arc<str>,
    /// The result-affecting configuration, as `XRayConfig::numerical_configuration`.
    numerical: Arc<str>,
}

impl SerializedConfiguration {
    /// Serialize the complete configuration and its result-affecting part for a stamp.
    /// Input: the installed configuration. Output: both texts.
    fn new(config: &XRayConfig) -> Result<Self> {
        Ok(Self {
            full: config.stamp_configuration()?.into(),
            numerical: config.numerical_configuration()?.into(),
        })
    }
}

/// Serialize a configuration record to compact JSON text.
fn serialized_text(config: &XRayConfig) -> Result<String> {
    serde_json::to_string(config).map_err(|error| XRayError::InvalidInput(error.to_string()))
}

/// The producing inputs of evidence, for the freshness checks.
///
/// Two stamps are equal when the identity, the revision, the numerical configuration text, and the declared
/// collaborator inputs are equal; the complete configuration text, which holds display fields, is not compared.
/// Model state that no [`InputSnapshot`] declares is outside this record.
///
/// The two configuration texts are shared, read-only strings. A stamp of a domain shares them with
/// the domain, so a clone of a stamp copies no text. Stored observations appear in both texts as
/// their `ObservationDigest` record (rows, column counts, and the SHA-256 digest of their exact
/// bits), not as values, so the texts stay small. Two stamps of equal observations hold the same
/// record. The serialized form is plain JSON text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigurationStamp {
    /// [`XRayDomain::identity`] of the producing domain.
    pub domain_identity: u64,
    /// [`XRayDomain::revision`] of the producing domain.
    pub domain_revision: u64,
    /// The complete producing configuration, as `XRayConfig::stamp_configuration`.
    #[serde(with = "crate::wire::shared_text")]
    pub configuration: Arc<str>,
    /// The result-affecting producing configuration, as `XRayConfig::numerical_configuration`.
    #[serde(with = "crate::wire::shared_text")]
    pub numerical_configuration: Arc<str>,
    /// The declared evaluator inputs, or `None` without a declaration.
    pub evaluator_inputs: Option<InputSnapshot>,
    /// The declared inputs of a custom sampler, or `None` without a declaration.
    pub sampler_inputs: Option<InputSnapshot>,
}

impl ConfigurationStamp {
    /// Return whether this stamp equals a stamp with the given compared fields, as `==` decides.
    /// `XRayDomain::stamp_matches` uses it to compare without a copy of the configuration texts.
    fn matches(
        &self,
        domain_identity: u64,
        domain_revision: u64,
        numerical_configuration: &str,
        evaluator_inputs: &Option<InputSnapshot>,
        sampler_inputs: &Option<InputSnapshot>,
    ) -> bool {
        self.domain_identity == domain_identity
            && self.domain_revision == domain_revision
            && *self.numerical_configuration == *numerical_configuration
            && self.evaluator_inputs == *evaluator_inputs
            && self.sampler_inputs == *sampler_inputs
    }
}

impl PartialEq for ConfigurationStamp {
    /// Compare identity, numerical revision, numerical inputs, and collaborator declarations; ignore display-only differences.
    fn eq(&self, other: &Self) -> bool {
        self.matches(
            other.domain_identity,
            other.domain_revision,
            &other.numerical_configuration,
            &other.evaluator_inputs,
            &other.sampler_inputs,
        )
    }
}
impl Eq for ConfigurationStamp {}

/// Load a configuration from an external source such as a native workbook reader.
pub trait ConfigurationSource {
    /// Read source data, apply the supplied resource limits, and return a validated complete configuration.
    fn read_configuration(&self, limits: &XRayResourceLimits) -> Result<XRayConfig>;
}

/// Return the projection pairs of `current` with each pair tied to its variable names, as indices into `replacement`.
/// Use this when the replacement keeps the pair indices of `current`, so a reordered variable list cannot move a pair.
/// If a named variable is missing from the replacement, no pair survives and all unordered pairs of the
/// replacement are chosen.
fn pairs_following_names(current: &XRayConfig, replacement: &XRayConfig) -> Vec<[usize; 2]> {
    let position = |index: usize| {
        let name = &current.variables.get(index)?.name;
        replacement.variables.iter().position(|v| &v.name == name)
    };
    let mapped: Option<Vec<[usize; 2]>> = current
        .desired_pairs
        .iter()
        .map(|&[a, b]| Some([position(a)?, position(b)?]))
        .collect();
    mapped.unwrap_or_else(|| {
        let count = replacement.variables.len();
        (0..count)
            .flat_map(|i| ((i + 1)..count).map(move |j| [i, j]))
            .collect()
    })
}

/// Reject a blank machine-readable name.
fn valid_name(name: &str) -> Result<()> {
    if name.trim().is_empty() {
        Err(XRayError::InvalidInput(
            "names must contain non-space text".into(),
        ))
    } else {
        Ok(())
    }
}
/// Reject blank or repeated names within one declared record group.
fn unique_names<'a>(names: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut seen = BTreeSet::new();
    for name in names {
        valid_name(name)?;
        if !seen.insert(name) {
            return Err(XRayError::InvalidInput(format!("duplicate name: {name}")));
        }
    }
    Ok(())
}
/// Multiply bounded work counts without wrapping platform-sized integers.
pub(crate) fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(overflow)
}
/// Describe count arithmetic overflow without allocating an array.
fn overflow() -> XRayError {
    XRayError::InvalidInput("requested work exceeds addressable size".into())
}

/// Return the pairs of the matrix view of `n` variables, in plot order. Row `y` holds variable
/// `y` on the vertical axis against every other variable `x`, in variable order, so the view has
/// `n` rows of `n - 1` pairs `[x, y]`. One or zero variables give no pair.
pub(crate) fn matrix_pairs(n: usize) -> Vec<[usize; 2]> {
    (0..n)
        .flat_map(|y| (0..n).filter(move |&x| x != y).map(move |x| [x, y]))
        .collect()
}

/// Reuse the samples of equivalent pairs when serialized inputs omit this preference.
fn default_true() -> bool {
    true
}

/// Select the first native monitor when serialized inputs omit this display preference.
fn default_monitor() -> usize {
    1
}
/// Arrange at most three projection columns when serialized inputs omit the layout preference.
fn default_plot_columns() -> usize {
    3
}
