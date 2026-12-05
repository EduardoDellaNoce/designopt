//! Projection runs: sample, evaluate, and label each pair, serially or over several threads.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::evaluator::{masked_deficits, masked_performance, validate_batch};
use crate::sampling::validate_projection_samples;
use crate::{
    BuiltinProjectionSampler, ConfigurationStamp, EvaluatorMetadata, JobControl, MarkerCriterion,
    NumericChannel, NumericChannelLayout, ProjectionSampler, Result, ReuseRecord,
    SamplingDiagnostics, SamplingOutcome, XRayConfig, XRayDomain, XRayError, XRayEvaluation,
    XRayEvaluator, XRayWorkPlan,
};
use designopt_core::parallel::{WorkerCount, map_ordered};
use designopt_core::{DesignBox, DesignEvaluation};
use designopt_sso::label_evaluation;
use ndarray::{Array2, ArrayView1, Axis, Slice};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{
    borrow::Cow,
    collections::BTreeMap,
    panic::AssertUnwindSafe,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

/// One two-variable projection: the pair of shown variables and one row per sample or stored observation.
///
/// A model panel owns its rows (`PanelRows::Sampled`): the drawn samples, the raw model output,
/// and the labels. A stored panel holds only the indices of its rows (`PanelRows::Stored`). They
/// point into the stored observations and into one evaluation of every stored row, which all
/// panels of a stored result share. So a stored result keeps one copy of the stored rows and their
/// labels, however many panels show them, and a narrowed box copies no row either.
///
/// The row methods (`len`, `coordinate`, `sample_row`, the deficit and measure rows, and
/// `row_labels`) read both kinds with the panel row index, so a reader of rows need not know the
/// kind. `arrays` gives every row-aligned array of either kind; for a stored panel it is a copy.
///
/// The deficits are the raw model output, or the converted stored measures, before activation.
/// The labels, scores, and markers use the *effective* deficits: an inactive finite performance deficit becomes
/// negative infinity there, so it never violates and is never marked. Positive infinity stays, because it marks a
/// rejected evaluation, not a margin. Physical deficits are never masked. Because the raw deficits stay, a relabel
/// can apply a new activation without a model call.
///
/// The serialized form of a model panel holds its arrays. The form of a stored panel holds only
/// its source indices; its result writes the shared evaluation once (see [`ProjectionResult`]).
#[derive(Debug, Clone)]
pub struct Projection {
    /// The variable index of the horizontal axis, then that of the vertical axis.
    pub pair: [usize; 2],
    /// The activation of each performance quantity when the labels were computed.
    pub performance_active: Vec<bool>,
    /// The rows of the panel: owned arrays of a model panel, or source indices of a stored panel.
    pub rows: PanelRows,
}

/// The rows of one projection.
#[derive(Debug, Clone)]
pub enum PanelRows {
    /// Rows that the panel owns: drawn samples, their model output, and their labels.
    Sampled(PanelArrays),
    /// Rows of stored observations, as indices into one shared evaluation of every stored row.
    Stored(StoredRows),
}

/// The row-aligned arrays of one panel, one row per sample.
///
/// Every row-aligned array is a shared, read-only value (`Arc`). A clone copies pointers, not
/// rows. So a pair that reuses the samples of its transposed pair, a relabeled result, and a pair
/// that reuses an earlier projection share one copy of each unchanged array. `Arc::ptr_eq` tells
/// whether two panels share an array. `Arc::make_mut` gives a private copy to change. The
/// serialized form holds the values, so sharing never changes a written record.
#[derive(Debug, Clone, Serialize)]
pub struct PanelArrays {
    /// The complete design of each row, one column per variable.
    #[serde(with = "crate::wire::shared_matrix")]
    pub samples: Arc<Array2<f64>>,
    /// The raw normalized performance deficits, before activation.
    #[serde(with = "crate::wire::shared_matrix")]
    pub performance_deficit: Arc<Array2<f64>>,
    /// The physical feasibility deficits.
    #[serde(with = "crate::wire::shared_matrix")]
    pub physical_deficit: Arc<Array2<f64>>,
    /// Extra evaluator channels, joined over the batches. Empty for stored rows.
    #[serde(with = "crate::wire::shared")]
    pub numeric_channels: Arc<BTreeMap<String, NumericChannel>>,
    /// The row count of each evaluator batch, in batch order. With
    /// [`XRayConfig::batch_across_pairs`], a batch can span pairs, and an entry counts only the rows
    /// of this pair. Empty for stored rows.
    pub chunk_lengths: Vec<usize>,
    /// The metadata of each evaluator batch, in batch order, one entry per `chunk_lengths` entry.
    /// The metadata of a batch that spans pairs describes all its rows, and every pair that it spans
    /// holds a copy. Empty for stored rows.
    #[serde(with = "crate::wire::shared")]
    pub batch_metadata: Arc<Vec<EvaluatorMetadata>>,
    /// The raw performance measures, when they are retained.
    #[serde(with = "crate::wire::shared_optional_matrix")]
    pub performance_measure: Option<Arc<Array2<f64>>>,
    /// The raw physical measures, when they are retained.
    #[serde(with = "crate::wire::shared_optional_matrix")]
    pub physical_measure: Option<Arc<Array2<f64>>>,
    /// The score of each row (see [`RowLabels::score`]).
    #[serde(with = "crate::wire::shared_vector")]
    pub score: Arc<Vec<f64>>,
    /// The good-performance label of each row (see [`RowLabels`]).
    #[serde(with = "crate::wire::shared")]
    pub is_good_performance: Arc<Vec<bool>>,
    /// The physical feasibility label of each row.
    #[serde(with = "crate::wire::shared")]
    pub is_physically_feasible: Arc<Vec<bool>>,
    /// The acceptable label of each row.
    #[serde(with = "crate::wire::shared")]
    pub is_acceptable: Arc<Vec<bool>>,
    /// The useful label of each row.
    #[serde(with = "crate::wire::shared")]
    pub is_useful: Arc<Vec<bool>>,
    /// The rejection flag of each row.
    #[serde(with = "crate::wire::shared")]
    pub model_rejected: Arc<Vec<bool>>,
    /// The marked requirement of each row (see [`RowLabels::violated_requirement`]).
    #[serde(with = "crate::wire::shared")]
    pub violated_requirement: Arc<Vec<Option<usize>>>,
}

/// The rows of one stored panel: indices into one shared evaluation of every stored row.
#[derive(Debug, Clone)]
pub struct StoredRows {
    /// The original stored row of each panel row, in ascending order.
    pub source_indices: Arc<Vec<usize>>,
    /// The stored observations with the deficits and labels of every stored row.
    /// Every panel of one stored result shares this value.
    pub source: Arc<crate::StoredEvaluation>,
}

/// The labels of one panel row, as [`Projection::row_labels`] returns them.
///
/// The labels read the effective deficits (see [`Projection`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowLabels {
    /// The performance ranking score that box trimming uses. It can have either sign; `+inf` when a performance
    /// deficit is `+inf`.
    pub score: f64,
    /// Good: every effective performance deficit is nonpositive.
    pub is_good_performance: bool,
    /// Physically feasible: every physical feasibility deficit is nonpositive.
    pub is_physically_feasible: bool,
    /// Acceptable under [`XRayConfig::requirement_space`].
    pub is_acceptable: bool,
    /// Useful under [`XRayConfig::requirement_space`].
    pub is_useful: bool,
    /// Rejected evaluation: some raw deficit of the row is positive infinity.
    pub model_rejected: bool,
    /// The zero-based performance column that marks a bad row, chosen by [`XRayConfig::marker_criterion`].
    /// `None` for a good row and for a rejected row.
    pub violated_requirement: Option<usize>,
}

impl Projection {
    /// Return the number of rows of this panel.
    pub fn len(&self) -> usize {
        match &self.rows {
            PanelRows::Sampled(arrays) => arrays.samples.nrows(),
            PanelRows::Stored(rows) => rows.source_indices.len(),
        }
    }

    /// Return whether this panel has no row. A stored panel is empty when no observation is eligible.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the original stored row of each panel row, or `None` for a model panel.
    pub fn source_indices(&self) -> Option<&[usize]> {
        match &self.rows {
            PanelRows::Sampled(_) => None,
            PanelRows::Stored(rows) => Some(&rows.source_indices),
        }
    }

    /// Return the complete design of panel row `row`. Panics when `row >= self.len()`.
    pub fn sample_row(&self, row: usize) -> ArrayView1<'_, f64> {
        match &self.rows {
            PanelRows::Sampled(arrays) => arrays.samples.row(row),
            PanelRows::Stored(rows) => rows
                .source
                .observations
                .design_samples()
                .index_axis_move(Axis(0), rows.source_indices[row]),
        }
    }

    /// Return coordinate `column` of panel row `row`.
    /// Panics when `row >= self.len()` or the column is out of range.
    pub fn coordinate(&self, row: usize, column: usize) -> f64 {
        match &self.rows {
            PanelRows::Sampled(arrays) => arrays.samples[(row, column)],
            PanelRows::Stored(rows) => {
                rows.source.observations.design_samples()[(rows.source_indices[row], column)]
            }
        }
    }

    /// Return the raw performance deficits of panel row `row`. Panics when `row >= self.len()`.
    pub fn performance_deficit_row(&self, row: usize) -> ArrayView1<'_, f64> {
        match &self.rows {
            PanelRows::Sampled(arrays) => arrays.performance_deficit.row(row),
            PanelRows::Stored(rows) => rows
                .source
                .performance_deficit
                .row(rows.source_indices[row]),
        }
    }

    /// Return the physical feasibility deficits of panel row `row`. Panics when `row >= self.len()`.
    pub fn physical_deficit_row(&self, row: usize) -> ArrayView1<'_, f64> {
        match &self.rows {
            PanelRows::Sampled(arrays) => arrays.physical_deficit.row(row),
            PanelRows::Stored(rows) => rows.source.physical_deficit.row(rows.source_indices[row]),
        }
    }

    /// Return whether the panel retains raw performance measures.
    pub fn has_performance_measure(&self) -> bool {
        match &self.rows {
            PanelRows::Sampled(arrays) => arrays.performance_measure.is_some(),
            PanelRows::Stored(rows) => rows.source.retain_raw_measures,
        }
    }

    /// Return whether the panel retains raw physical measures.
    pub fn has_physical_measure(&self) -> bool {
        match &self.rows {
            PanelRows::Sampled(arrays) => arrays.physical_measure.is_some(),
            PanelRows::Stored(rows) => rows.source.retain_raw_measures,
        }
    }

    /// Return the raw performance measures of panel row `row`, or `None` when they are not retained.
    /// Panics when `row >= self.len()`.
    pub fn performance_measure_row(&self, row: usize) -> Option<ArrayView1<'_, f64>> {
        match &self.rows {
            PanelRows::Sampled(arrays) => arrays
                .performance_measure
                .as_ref()
                .map(|measure| measure.row(row)),
            PanelRows::Stored(rows) => rows.source.retain_raw_measures.then(|| {
                rows.source
                    .observations
                    .performance_measures()
                    .index_axis_move(Axis(0), rows.source_indices[row])
            }),
        }
    }

    /// Return the raw physical measures of panel row `row`, or `None` when they are not retained.
    /// Panics when `row >= self.len()`.
    pub fn physical_measure_row(&self, row: usize) -> Option<ArrayView1<'_, f64>> {
        match &self.rows {
            PanelRows::Sampled(arrays) => arrays
                .physical_measure
                .as_ref()
                .map(|measure| measure.row(row)),
            PanelRows::Stored(rows) => rows.source.retain_raw_measures.then(|| {
                rows.source
                    .observations
                    .physical_measures()
                    .index_axis_move(Axis(0), rows.source_indices[row])
            }),
        }
    }

    /// Return the labels, the score, the rejection flag, and the marker of panel row `row`.
    /// Panics when `row >= self.len()`.
    pub fn row_labels(&self, row: usize) -> RowLabels {
        match &self.rows {
            PanelRows::Sampled(arrays) => RowLabels {
                score: arrays.score[row],
                is_good_performance: arrays.is_good_performance[row],
                is_physically_feasible: arrays.is_physically_feasible[row],
                is_acceptable: arrays.is_acceptable[row],
                is_useful: arrays.is_useful[row],
                model_rejected: arrays.model_rejected[row],
                violated_requirement: arrays.violated_requirement[row],
            },
            PanelRows::Stored(rows) => rows.source.row_labels(rows.source_indices[row]),
        }
    }

    /// Return every row-aligned array of this panel.
    ///
    /// A model panel lends its own arrays. A stored panel gets a new copy of its rows: the stored
    /// designs, deficits, labels, and the raw measures when they are retained, with no extra
    /// channel and no batch. Use the row methods to read a stored panel without the copy.
    pub fn arrays(&self) -> Cow<'_, PanelArrays> {
        match &self.rows {
            PanelRows::Sampled(arrays) => Cow::Borrowed(arrays),
            PanelRows::Stored(rows) => Cow::Owned(rows.arrays()),
        }
    }
}

/// The complete result of a projection run: the projections, their producing inputs, the work, and the seed.
///
/// The serialized form writes the shared evaluation of a stored result once, as the field
/// `stored_evaluation`, and each stored panel as its source indices. The observations appear once,
/// in `configuration`. A read attaches them and the evaluation to every stored panel again.
#[derive(Debug, Clone)]
pub struct ProjectionResult {
    /// One projection per pair of [`XRayConfig::projection_pairs`], in plot order.
    pub projections: Vec<Projection>,
    /// The stamp of the producing inputs. A commit requires that it still matches the domain.
    pub producing_configuration: ConfigurationStamp,
    /// A copy of the producing configuration.
    pub configuration: XRayConfig,
    /// The exact counts of the run.
    pub work_plan: XRayWorkPlan,
    /// The seed of the run. Stream 0 of its ChaCha8 generator draws the samples, and stream 1
    /// draws the markers of [`MarkerCriterion::Random`](crate::MarkerCriterion::Random) (see
    /// `random_algorithm`). So the samples do not depend on the marker criterion. A stored selection
    /// draws no sample. A relabel keeps the seed of its model run here and draws its markers from
    /// stream 1 of [`RelabelRecord::seed`](crate::RelabelRecord::seed).
    pub seed: u64,
    /// The name of the random generator, for example `ChaCha8Rng (rand_chacha 0.9)`.
    pub random_algorithm: String,
    /// The evaluator calls of the run.
    pub evaluation_batches: usize,
    /// The sampler work of the run.
    pub sampling: SamplingDiagnostics,
    /// The elapsed seconds of the run.
    pub elapsed_seconds: f64,
    /// None for a model run or a stored selection. Some for labels that [`relabel_projections`](crate::relabel_projections)
    /// computed again from an earlier model run: the record names that run. A record without
    /// this field reads as None, and None is not written, so other records keep their form.
    pub relabel: Option<crate::RelabelRecord>,
    /// None when every pair drew its own samples or copied them from its transposed pair. Some
    /// when [`compute_projections_reusing`](crate::compute_projections_reusing) copied pairs from earlier model runs: the record names
    /// these pairs and the runs that drew them. None is not written, and a record without this
    /// field reads as None.
    pub reused: Option<ReuseRecord>,
}

impl Serialize for Projection {
    /// Write a model panel with its pair, activation, and arrays, and a stored panel with its
    /// pair, activation, and source indices only.
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Sampled<'a> {
            pair: [usize; 2],
            performance_active: &'a [bool],
            #[serde(flatten)]
            arrays: &'a PanelArrays,
        }
        #[derive(Serialize)]
        struct Stored<'a> {
            pair: [usize; 2],
            performance_active: &'a [bool],
            source_indices: &'a [usize],
        }
        match &self.rows {
            PanelRows::Sampled(arrays) => Sampled {
                pair: self.pair,
                performance_active: &self.performance_active,
                arrays,
            }
            .serialize(serializer),
            PanelRows::Stored(rows) => Stored {
                pair: self.pair,
                performance_active: &self.performance_active,
                source_indices: &rows.source_indices,
            }
            .serialize(serializer),
        }
    }
}

/// The serialized form of a `ProjectionResult`, with a configuration that the writer chooses.
/// The shared evaluation of a stored result appears once, as `stored_evaluation`.
#[derive(Serialize)]
pub(crate) struct ProjectionResultForm<'a> {
    projections: &'a [Projection],
    producing_configuration: &'a ConfigurationStamp,
    configuration: &'a XRayConfig,
    work_plan: &'a XRayWorkPlan,
    seed: u64,
    random_algorithm: &'a str,
    evaluation_batches: usize,
    sampling: &'a SamplingDiagnostics,
    elapsed_seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    relabel: Option<&'a crate::RelabelRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reused: Option<&'a ReuseRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stored_evaluation: Option<&'a crate::StoredEvaluation>,
}

impl ProjectionResult {
    /// Return the serialized form of this result with `configuration` in place of its own.
    /// A session file passes the configuration without its stored observations, because the
    /// session configuration holds them already (see `XRaySession::session_json`).
    pub(crate) fn form<'a>(&'a self, configuration: &'a XRayConfig) -> ProjectionResultForm<'a> {
        ProjectionResultForm {
            projections: &self.projections,
            producing_configuration: &self.producing_configuration,
            configuration,
            work_plan: &self.work_plan,
            seed: self.seed,
            random_algorithm: &self.random_algorithm,
            evaluation_batches: self.evaluation_batches,
            sampling: &self.sampling,
            elapsed_seconds: self.elapsed_seconds,
            relabel: self.relabel.as_ref(),
            reused: self.reused.as_ref(),
            stored_evaluation: self.stored_evaluation(),
        }
    }

    /// Return the evaluation of every stored row that the stored panels share, or `None` for a
    /// model result. Every stored panel shares this value.
    pub fn stored_evaluation(&self) -> Option<&crate::StoredEvaluation> {
        self.projections
            .iter()
            .find_map(|projection| match &projection.rows {
                PanelRows::Stored(rows) => Some(rows.source.as_ref()),
                PanelRows::Sampled(_) => None,
            })
    }
}

impl Serialize for ProjectionResult {
    /// Write the result with its own configuration (see `ProjectionResult`).
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.form(&self.configuration).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ProjectionResult {
    /// Read the written form and attach the observations of `configuration` and the shared
    /// evaluation to every stored panel. A record whose panels do not match its source mode is an error.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        ProjectionResultWire::deserialize(deserializer)?
            .into_result()
            .map_err(D::Error::custom)
    }
}

/// The read form of a `ProjectionResult`. `into_result` builds the result.
#[derive(Deserialize)]
pub(crate) struct ProjectionResultWire {
    projections: Vec<ProjectionWire>,
    producing_configuration: ConfigurationStamp,
    /// A session file leaves the stored observations out; the reader sets them before `into_result`.
    pub(crate) configuration: XRayConfig,
    work_plan: XRayWorkPlan,
    seed: u64,
    random_algorithm: String,
    evaluation_batches: usize,
    sampling: SamplingDiagnostics,
    elapsed_seconds: f64,
    #[serde(default)]
    relabel: Option<crate::RelabelRecord>,
    #[serde(default)]
    reused: Option<ReuseRecord>,
    #[serde(default)]
    stored_evaluation: Option<crate::stored::StoredEvaluationWire>,
}

/// The read form of one projection: the arrays of a model panel or the indices of a stored panel.
#[derive(Deserialize)]
struct ProjectionWire {
    pair: [usize; 2],
    performance_active: Vec<bool>,
    #[serde(default, with = "crate::wire::shared_optional_matrix")]
    samples: Option<Arc<Array2<f64>>>,
    #[serde(default, with = "crate::wire::shared_optional_matrix")]
    performance_deficit: Option<Arc<Array2<f64>>>,
    #[serde(default, with = "crate::wire::shared_optional_matrix")]
    physical_deficit: Option<Arc<Array2<f64>>>,
    #[serde(default)]
    numeric_channels: Option<BTreeMap<String, NumericChannel>>,
    #[serde(default)]
    chunk_lengths: Option<Vec<usize>>,
    #[serde(default)]
    batch_metadata: Option<Vec<EvaluatorMetadata>>,
    #[serde(default, with = "crate::wire::shared_optional_matrix")]
    performance_measure: Option<Arc<Array2<f64>>>,
    #[serde(default, with = "crate::wire::shared_optional_matrix")]
    physical_measure: Option<Arc<Array2<f64>>>,
    #[serde(default, with = "crate::wire::optional_vector")]
    score: Option<Vec<f64>>,
    #[serde(default)]
    is_good_performance: Option<Vec<bool>>,
    #[serde(default)]
    is_physically_feasible: Option<Vec<bool>>,
    #[serde(default)]
    is_acceptable: Option<Vec<bool>>,
    #[serde(default)]
    is_useful: Option<Vec<bool>>,
    #[serde(default)]
    model_rejected: Option<Vec<bool>>,
    #[serde(default)]
    violated_requirement: Option<Vec<Option<usize>>>,
    #[serde(default)]
    source_indices: Option<Vec<usize>>,
}

impl ProjectionResultWire {
    /// Return the producing stamp of the record.
    pub(crate) fn producing_configuration(&self) -> &ConfigurationStamp {
        &self.producing_configuration
    }

    /// Build the result. A configuration with stored observations needs the shared evaluation
    /// and panels with source indices only. A model configuration needs panels with every array.
    pub(crate) fn into_result(self) -> Result<ProjectionResult> {
        let source = match (&self.configuration.sample_data, self.stored_evaluation) {
            (Some(observations), Some(evaluation)) => Some(Arc::new(
                evaluation.attach(observations.clone(), self.configuration.retain_raw_measures),
            )),
            (None, None) => None,
            _ => {
                return Err(XRayError::InvalidInput(
                    "a stored projection record needs one stored evaluation, and a model record has none".into(),
                ));
            }
        };
        let projections = self
            .projections
            .into_iter()
            .map(|projection| projection.into_projection(source.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        Ok(ProjectionResult {
            projections,
            producing_configuration: self.producing_configuration,
            configuration: self.configuration,
            work_plan: self.work_plan,
            seed: self.seed,
            random_algorithm: self.random_algorithm,
            evaluation_batches: self.evaluation_batches,
            sampling: self.sampling,
            elapsed_seconds: self.elapsed_seconds,
            relabel: self.relabel,
            reused: self.reused,
        })
    }
}

impl ProjectionWire {
    /// Build a stored panel over `source`, or a model panel when `source` is `None`.
    fn into_projection(self, source: Option<&Arc<crate::StoredEvaluation>>) -> Result<Projection> {
        let any_array = self.samples.is_some()
            || self.performance_deficit.is_some()
            || self.physical_deficit.is_some()
            || self.numeric_channels.is_some()
            || self.chunk_lengths.is_some()
            || self.batch_metadata.is_some()
            || self.performance_measure.is_some()
            || self.physical_measure.is_some()
            || self.score.is_some()
            || self.is_good_performance.is_some()
            || self.is_physically_feasible.is_some()
            || self.is_acceptable.is_some()
            || self.is_useful.is_some()
            || self.model_rejected.is_some()
            || self.violated_requirement.is_some();
        let rows = match (source, self.source_indices) {
            (Some(source), Some(source_indices)) if !any_array => PanelRows::Stored(StoredRows {
                source_indices: Arc::new(source_indices),
                source: Arc::clone(source),
            }),
            (Some(_), _) => {
                return Err(XRayError::InvalidInput(
                    "a stored projection holds its source indices and no row arrays".into(),
                ));
            }
            (None, Some(_)) => {
                return Err(XRayError::InvalidInput(
                    "model projections cannot claim stored source row indices".into(),
                ));
            }
            (None, None) => {
                let missing =
                    || XRayError::InvalidInput("a model projection needs every row array".into());
                PanelRows::Sampled(PanelArrays {
                    samples: self.samples.ok_or_else(missing)?,
                    performance_deficit: self.performance_deficit.ok_or_else(missing)?,
                    physical_deficit: self.physical_deficit.ok_or_else(missing)?,
                    numeric_channels: Arc::new(self.numeric_channels.ok_or_else(missing)?),
                    chunk_lengths: self.chunk_lengths.ok_or_else(missing)?,
                    batch_metadata: Arc::new(self.batch_metadata.ok_or_else(missing)?),
                    performance_measure: self.performance_measure,
                    physical_measure: self.physical_measure,
                    score: Arc::new(self.score.ok_or_else(missing)?),
                    is_good_performance: Arc::new(self.is_good_performance.ok_or_else(missing)?),
                    is_physically_feasible: Arc::new(
                        self.is_physically_feasible.ok_or_else(missing)?,
                    ),
                    is_acceptable: Arc::new(self.is_acceptable.ok_or_else(missing)?),
                    is_useful: Arc::new(self.is_useful.ok_or_else(missing)?),
                    model_rejected: Arc::new(self.model_rejected.ok_or_else(missing)?),
                    violated_requirement: Arc::new(self.violated_requirement.ok_or_else(missing)?),
                })
            }
        };
        Ok(Projection {
            pair: self.pair,
            performance_active: self.performance_active,
            rows,
        })
    }
}

/// The ChaCha8 stream number of the seed that draws the Random violation markers.
///
/// Stream 0 of the seed draws the samples (`ChaCha8Rng::seed_from_u64(seed)`); this stream draws
/// the markers. See `marker_stream`.
const MARKER_STREAM: u64 = 1;

/// Return the generator that draws the Random violation markers of a run with `seed`.
///
/// Input: `seed`, the seed of the run (any `u64`). Output: stream 1 of the ChaCha8 generator of
/// `seed`. Every labeling path (model projections, serial and parallel; stored projections; and
/// relabels) creates this stream before its first label, and only `MarkerCriterion::Random` draws
/// from it. The samples stay on stream 0 of the same seed.
///
/// Theory: ChaCha8 keeps a 64-bit stream number next to its seed. Generators with the same seed
/// and different stream numbers give unrelated sequences (`designopt_core::parallel::item_stream`).
/// So a marker draw never advances the sample stream: for one seed, the samples do not depend on
/// the marker criterion, and the markers do not depend on the order in which the pairs are
/// evaluated or on the worker count. Unrelated sequences do not prove statistical independence
/// from the samples.
pub(crate) fn marker_stream(seed: u64) -> ChaCha8Rng {
    designopt_core::parallel::item_stream(seed, MARKER_STREAM)
}

/// Compute the projection of every pair with the built-in sampler of the configuration.
///
/// For each pair of [`XRayConfig::projection_pairs`], the run draws the samples in the *sampling box* of the pair:
/// the two shown coordinates span the design space, and every hidden coordinate stays inside the box. It evaluates
/// the samples in batches of at most [`XRayConfig::batch_size`] rows and labels each row (see [`Projection`] and
/// [`RowLabels`]). With [`XRayConfig::batch_across_pairs`], it draws every pair first, and the batches span pairs.
/// Stream 0 of the ChaCha8 generator of `seed` draws the samples, so a seed replays its draws.
/// Finite samples describe the shown sections only; they do not certify the continuous box.
///
/// A stored domain selects its existing rows instead ([`compute_stored_projections`](crate::compute_stored_projections))
/// and calls neither the evaluator nor a sampler.
///
/// # Errors
///
/// `InvalidInput` for a request that [`XRayConfig::plan_workload`] refuses or an invalid evaluator output; model
/// errors; [`XRayError::Cancelled`] and [`XRayError::DeadlineExceeded`] from `control`; and
/// [`XRayError::StaleResult`] when the domain inputs change during the run. No partial result is returned.
pub fn compute_projections<E: XRayEvaluator + ?Sized>(
    domain: &XRayDomain,
    evaluator: &mut E,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    if domain.config().sample_data.is_some() {
        return crate::compute_stored_projections(domain, seed, control);
    }
    compute_projections_with_sampler(
        domain,
        evaluator,
        &mut BuiltinProjectionSampler,
        seed,
        control,
    )
}

/// Compute projections as [`compute_projections`] does, with a supplied sampler.
///
/// With [`XRayConfig::reuse_samples_of_equivalent_pairs`], a pair
/// whose two variables an earlier pair already holds in the swapped axis order shares the samples and
/// evaluations of that pair and only swaps its axes; it calls neither the sampler nor the model.
/// Both pairs have the same sampling box, so the shared draw is valid for both. The pair copies
/// pointers to the shared arrays, not their rows.
/// The run checks the shape, finiteness, and bounds of each sampler return before the first model call of the pair,
/// and records the sampler calls and the reported predictor work in [`ProjectionResult::sampling`].
///
/// # Errors
///
/// As [`compute_projections`], and the sampler errors, and `InvalidInput` for an invalid sampler return.
pub fn compute_projections_with_sampler<
    E: XRayEvaluator + ?Sized,
    S: ProjectionSampler + ?Sized,
>(
    domain: &XRayDomain,
    evaluator: &mut E,
    sampler: &mut S,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    if domain.config().sample_data.is_some() {
        return crate::compute_stored_projections(domain, seed, control);
    }
    serial_projections(domain, evaluator, sampler, seed, control, None)
}

/// The pairs that a reusing run copies from a retained model result (see `compute_projections_reusing`).
pub(crate) struct CopiedPairs<'a> {
    /// The retained result. Its pairs are those of the current configuration.
    pub(crate) previous: &'a ProjectionResult,
    /// For each pair, whether the run copies the projection of `previous`.
    pub(crate) copied: &'a [bool],
}

/// Run the serial loop of `compute_projections_with_sampler` on a model domain.
///
/// With `copied`, a pair that `copied` marks takes the projection of the retained result by an
/// `Arc` clone: it calls neither the sampler nor the model and draws nothing from either stream.
/// The other pairs draw their samples from stream 0 of the seed and their Random markers from the
/// marker stream (`marker_stream`), in pair order, as without `copied`. The work plan
/// then counts only the evaluated pairs. When no pair is evaluated, the numeric channel layout is
/// that of the retained result; otherwise the new layout must equal it. Without `copied`, the run
/// is the plain serial loop.
///
/// With [`XRayConfig::batch_across_pairs`], `evaluate_across_pairs` draws and evaluates every
/// evaluated pair before the loop, and the loop only labels them in pair order.
pub(crate) fn serial_projections<E: XRayEvaluator + ?Sized, S: ProjectionSampler + ?Sized>(
    domain: &XRayDomain,
    evaluator: &mut E,
    sampler: &mut S,
    seed: u64,
    control: &JobControl,
    copied: Option<&CopiedPairs<'_>>,
) -> Result<ProjectionResult> {
    let config = domain.config();
    config.validate()?;
    let mut plan = config.plan_workload()?;
    control.check()?;
    let start = Instant::now();
    let producing_configuration = domain.stamp_checked(control)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut markers = marker_stream(seed);
    let pairs = config.projection_pairs();
    let sources = config.sample_sources();
    let mut projections: Vec<Projection> = Vec::with_capacity(pairs.len());
    let mut batches = 0;
    let mut sampling = SamplingDiagnostics::default();
    let solution = config.solution_box()?;
    let design = config.design_space()?;
    let mut expected_schema = None;
    let mut run = ProjectionRun {
        domain,
        stamp: &producing_configuration,
        control,
        boxes: [&solution, &design],
        rng: &mut rng,
        sampling: &mut sampling,
        expected_schema: &mut expected_schema,
        plan: &mut plan,
        batches: &mut batches,
    };
    let is_copied = |index: usize| copied.is_some_and(|reuse| reuse.copied[index]);
    let mut batched = if config.batch_across_pairs {
        let evaluated: Vec<usize> = (0..pairs.len())
            .filter(|&index| sources[index].is_none() && !is_copied(index))
            .collect();
        evaluate_across_pairs(&mut run, evaluator, sampler, &pairs, &evaluated)?
    } else {
        Vec::new()
    }
    .into_iter();
    let mut evaluated_pairs = 0usize;
    for (index, (&pair, source)) in pairs.iter().zip(&sources).enumerate() {
        control.check()?;
        if let Some(&source) = source.as_ref() {
            // A clone shares every row-aligned array of the source pair.
            let mut copy = projections[source].clone();
            copy.pair = pair;
            projections.push(copy);
            control.advance(0, 1, 0)?;
            continue;
        }
        if let Some(reuse) = copied.filter(|reuse| reuse.copied[index]) {
            // The pair shows every variable whose box bounds changed, so its sampling box is
            // unchanged and the retained draw is a valid draw of this pair. The clone shares
            // every row-aligned array of the retained projection.
            projections.push(reuse.previous.projections[index].clone());
            control.advance(0, 1, 0)?;
            continue;
        }
        evaluated_pairs += 1;
        let (samples, arrays) = if config.batch_across_pairs {
            // `evaluate_across_pairs` returned the evaluated pairs in pair order.
            batched.next().ok_or_else(|| {
                XRayError::Worker("a pair of the batches across pairs is missing".into())
            })?
        } else {
            let samples = run.draw(sampler, pair)?;
            let arrays = run.evaluate_pair(evaluator, &samples)?;
            (samples, arrays)
        };
        // The raw deficits come from evaluations, which reject NaN, so a separate NaN check of
        // the raw matrices could never fail.
        projections.push(arrays.into_projection(pair, Arc::new(samples), config, &mut markers)?);
        control.advance(0, 1, 0)?;
    }
    if let Some(reuse) = copied {
        // Only the evaluated pairs call the model. The copied pairs hold the channels of the
        // retained run, so the layout of the new pairs must be the same.
        plan.evaluation_count =
            crate::domain::checked_mul(evaluated_pairs, config.samples_per_pair)?;
        let retained = &reuse.previous.work_plan;
        if expected_schema.is_none() {
            plan.numeric_channel_layout = retained.numeric_channel_layout.clone();
            plan.retained_numeric_bytes = retained.retained_numeric_bytes;
        } else if plan.numeric_channel_layout != retained.numeric_channel_layout {
            return Err(XRayError::InvalidInput(
                "numeric channel schema of the evaluated pairs differs from that of the reused pairs".into(),
            ));
        }
    }
    control.check()?;
    if !domain.stamp_matches_checked(&producing_configuration, control)? {
        return Err(XRayError::StaleResult);
    }
    Ok(ProjectionResult {
        projections,
        producing_configuration,
        configuration: config.clone(),
        work_plan: plan,
        seed,
        random_algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        evaluation_batches: batches,
        sampling,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        relabel: None,
        reused: None,
    })
}

/// The shared state of one serial projection run: its inputs, its generator, and its counts.
struct ProjectionRun<'a> {
    domain: &'a XRayDomain,
    stamp: &'a ConfigurationStamp,
    control: &'a JobControl,
    /// The solution box, then the design space.
    boxes: [&'a DesignBox; 2],
    rng: &'a mut ChaCha8Rng,
    sampling: &'a mut SamplingDiagnostics,
    expected_schema: &'a mut Option<Vec<NumericChannelLayout>>,
    plan: &'a mut XRayWorkPlan,
    batches: &'a mut usize,
}

impl ProjectionRun<'_> {
    /// Draw and check the samples of one pair from the run generator.
    ///
    /// The steps are those of the serial loop: one sampler call, its record, a control check, the
    /// shape, finiteness, and bounds checks, and the input check.
    fn draw<S: ProjectionSampler + ?Sized>(
        &mut self,
        sampler: &mut S,
        pair: [usize; 2],
    ) -> Result<Array2<f64>> {
        let config = self.domain.config();
        let [solution, design] = self.boxes;
        let bounds = pair_sampling_box(solution, design, pair)?;
        let outcome = sampler.sample(
            &bounds,
            config.samples_per_pair,
            self.rng,
            &config.projection_sampling,
            self.control,
        )?;
        self.sampling.record(&outcome)?;
        self.control.record_sampling(&outcome)?;
        self.control.check()?;
        validate_projection_samples(&outcome.samples, &bounds, config.samples_per_pair)?;
        inputs_unchanged(self.domain, self.stamp, self.control)?;
        Ok(outcome.samples)
    }

    /// Call the model on the rows `input`, with the checks of the serial loop.
    ///
    /// Before the call: cancellation, the deadline, and the inputs. After it: the deadline and
    /// `validate_batch`. The call counts its rows in `control` and one batch in the run.
    fn evaluate_rows<E: XRayEvaluator + ?Sized>(
        &mut self,
        evaluator: &mut E,
        input: ndarray::ArrayView2<'_, f64>,
    ) -> Result<XRayEvaluation> {
        let config = self.domain.config();
        self.control.check()?;
        inputs_unchanged(self.domain, self.stamp, self.control)?;
        let output = evaluator.evaluate(input, config)?;
        self.control.advance(input.nrows(), 0, 0)?;
        self.control.check()?;
        validate_batch(&output, input.nrows(), config)?;
        *self.batches += 1;
        Ok(output)
    }

    /// Evaluate the samples of one pair in batches of at most `batch_size` rows.
    fn evaluate_pair<E: XRayEvaluator + ?Sized>(
        &mut self,
        evaluator: &mut E,
        samples: &Array2<f64>,
    ) -> Result<PairArrays> {
        let config = self.domain.config();
        let n = samples.nrows();
        let mut arrays = PairArrays::new(n, config);
        for offset in (0..n).step_by(config.batch_size) {
            let end = (offset + config.batch_size).min(n);
            let output = self.evaluate_rows(
                evaluator,
                samples.slice_axis(Axis(0), Slice::from(offset..end)),
            )?;
            arrays.join_batch(
                &output,
                0..end - offset,
                offset..end,
                self.expected_schema,
                self.plan,
                config,
            )?;
        }
        Ok(arrays)
    }
}

/// Draw the pairs `evaluated` in pair order, evaluate their rows in batches that span pairs, and
/// return the samples and the joined model output of each pair, in the order of `evaluated`.
///
/// The batches cut the rows of the pairs, stacked in pair order, into runs of at most
/// [`XRayConfig::batch_size`] rows. A batch that spans pairs copies its rows into one matrix; a
/// batch inside one pair is a view of its samples. Each pair joins its part of every batch that
/// it spans: its rows of the deficits, raw measures, and numeric channels, one entry in
/// `chunk_lengths` with the row count of that part, and a copy of the batch metadata in
/// `batch_metadata`. The samples come from the run generator in the order of the serial loop,
/// and the caller labels each pair by itself, so the samples and the markers equal those of
/// the serial loop for a sampler that only draws from the generator.
fn evaluate_across_pairs<E: XRayEvaluator + ?Sized, S: ProjectionSampler + ?Sized>(
    run: &mut ProjectionRun<'_>,
    evaluator: &mut E,
    sampler: &mut S,
    pairs: &[[usize; 2]],
    evaluated: &[usize],
) -> Result<Vec<(Array2<f64>, PairArrays)>> {
    let config = run.domain.config();
    let mut drawn = Vec::with_capacity(evaluated.len());
    for &index in evaluated {
        // The check of the serial loop before each pair.
        run.control.check()?;
        drawn.push(run.draw(sampler, pairs[index])?);
    }
    let n = config.samples_per_pair;
    let total = crate::domain::checked_mul(drawn.len(), n)?;
    let mut arrays: Vec<PairArrays> = drawn.iter().map(|_| PairArrays::new(n, config)).collect();
    for offset in (0..total).step_by(config.batch_size) {
        let end = (offset + config.batch_size).min(total);
        let (first, last) = (offset / n, (end - 1) / n);
        // The rows of pair `p` in the batch, as positions in the batch and in the pair.
        let part = |p: usize| {
            let (start, stop) = (offset.max(p * n), end.min((p + 1) * n));
            (start - offset..stop - offset, start - p * n..stop - p * n)
        };
        let output = if first == last {
            let (_, rows) = part(first);
            run.evaluate_rows(
                evaluator,
                drawn[first].slice_axis(Axis(0), Slice::from(rows)),
            )?
        } else {
            let views: Vec<_> = (first..=last)
                .map(|p| drawn[p].slice_axis(Axis(0), Slice::from(part(p).1)))
                .collect();
            let stacked = ndarray::concatenate(Axis(0), &views)
                .map_err(|error| XRayError::InvalidInput(error.to_string()))?;
            run.evaluate_rows(evaluator, stacked.view())?
        };
        for (p, pair_arrays) in arrays.iter_mut().enumerate().take(last + 1).skip(first) {
            let (from, rows) = part(p);
            pair_arrays.join_batch(&output, from, rows, run.expected_schema, run.plan, config)?;
        }
    }
    Ok(drawn.into_iter().zip(arrays).collect())
}

/// Compute projections as [`compute_projections`] does, with the model work of the drawn pairs
/// spread over at most `workers` threads.
///
/// `evaluator` is the model instance of the first thread; `more_evaluators` makes one more
/// independent instance for each further thread. The samples come from
/// [`BuiltinProjectionSampler`]. With one worker, a stored domain,
/// [`XRayConfig::batch_across_pairs`], or a live evaluator or sampler input observer on `domain`,
/// this function is [`compute_projections`] with `evaluator`, and `more_evaluators` is never
/// called. Otherwise the run has three phases:
///
/// 1. The calling thread makes one model instance per thread, at most one per drawn pair. Then it
///    draws and checks the samples of every drawn pair, in pair order, from stream 0 of the seed.
/// 2. Worker threads evaluate the drawn pairs, one whole pair per item, batch by batch, with the
///    checks of the serial loop before each batch. After a pair fails, every pair with a higher
///    index stops early; a pair with a lower index always continues.
/// 3. The calling thread replays the pairs in pair order: it joins the batches, labels the pairs
///    with the marker stream (stream 1 of the seed), copies the reused pairs, reports the
///    progress, and makes the cancellation and deadline checks of the serial loop.
///
/// After its samples exist, a drawn pair depends on no other pair, and no marker draw advances the
/// sample stream. So with independent instances the samples, labels, markers, records, and counts
/// equal those of one worker, for both marker criteria. A model error or a panic stops the run at
/// the pair and batch of the serial loop, with its error and counts: every pair below the first
/// failed pair runs to its end, and a panic of model or sampler code is resumed on the calling
/// thread at its serial place. Phase 3 reports progress and checks the control in the serial
/// order, so a cancellation or a deadline that phase 3 sees stops it where the serial loop stops.
/// A stop during phase 1 or 2, before any progress is reported, stops phase 3 at its first check.
/// Work done for pairs after the stop is not counted, and its output is dropped.
///
/// A custom sampler receives `control` and could stop the run during phase 1, before the earlier
/// pairs are evaluated, so this function draws only with the built-in sampler. A live input
/// observer is caller code that the serial loop calls before every batch, so it stays serial too.
/// Batches across pairs serve a model with a large fixed cost per call, which the fewest calls
/// serve best; one evaluator then makes every call, so that run stays serial as well.
///
/// Requirements and limits: `evaluator` and every instance of `more_evaluators` must be
/// independent: no shared hidden state, no dependence on earlier calls, and no call of
/// [`JobControl::cancel`]. A model that cancels `control` can stop the run at an earlier pair than
/// the serial loop. The progress counts advance only in phase 3, so a live progress display stays
/// still while the workers evaluate.
///
/// # Errors
///
/// The first error of [`compute_projections`] in pair order, and the errors of `more_evaluators`,
/// which stop the run before the first sample.
pub fn compute_projections_in_parallel(
    domain: &XRayDomain,
    evaluator: &mut (dyn XRayEvaluator + Send),
    more_evaluators: &(dyn Fn() -> Result<Box<dyn XRayEvaluator + Send>> + Sync),
    seed: u64,
    control: &JobControl,
    workers: WorkerCount,
) -> Result<ProjectionResult> {
    let live_observer =
        domain.evaluator_input_observer_live() || domain.sampler_input_observer_live();
    if workers.is_serial()
        || domain.config().sample_data.is_some()
        || domain.config().batch_across_pairs
        || live_observer
    {
        return compute_projections(domain, evaluator, seed, control);
    }
    let config = domain.config();
    config.validate()?;
    let mut plan = config.plan_workload()?;
    control.check()?;
    let start = Instant::now();
    let producing_configuration = domain.stamp_checked(control)?;
    let pairs = config.projection_pairs();
    let sources = config.sample_sources();

    // Phase 1: one model instance per thread, then the samples of every drawn pair in pair order.
    let drawn_count = sources.iter().filter(|source| source.is_none()).count();
    let threads = workers.get().min(drawn_count);
    let mut extra_evaluators = Vec::with_capacity(threads.saturating_sub(1));
    for _ in 1..threads {
        extra_evaluators.push(more_evaluators()?);
    }
    let mut instances: Vec<&mut (dyn XRayEvaluator + Send)> = Vec::with_capacity(threads);
    instances.push(evaluator);
    for instance in &mut extra_evaluators {
        instances.push(instance.as_mut());
    }
    let instances = Mutex::new(instances);
    let mut sampler = BuiltinProjectionSampler;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut markers = marker_stream(seed);
    let mut sampling = SamplingDiagnostics::default();
    let solution = config.solution_box()?;
    let design = config.design_space()?;
    let mut drawn = Vec::with_capacity(drawn_count);
    let mut draw_failure = None;
    for (&pair, source) in pairs.iter().zip(&sources) {
        if source.is_some() {
            continue;
        }
        // A panic of sampler code stops phase 1 like an error. Phase 3 raises it again after the
        // earlier pairs, where the serial loop raises it.
        let draw = std::panic::catch_unwind(AssertUnwindSafe(|| {
            draw_pair(
                domain,
                [&solution, &design],
                pair,
                &mut sampler,
                &mut rng,
                &mut sampling,
                &producing_configuration,
                control,
            )
        }));
        match draw.unwrap_or_else(|payload| {
            Err(DrawFailure {
                recorded: None,
                cause: Stop::Panic(payload),
            })
        }) {
            Ok(outcome) => drawn.push(outcome),
            Err(failure) => {
                draw_failure = Some(failure);
                break;
            }
        }
    }

    // Phase 2: each drawn pair reads only its own samples and uses one model instance at a time,
    // so the pairs are independent and the order in which the workers finish changes no output.
    // `first_failure` holds the lowest index of a failed pair. Phase 3 stops at that pair, so a
    // pair above it can stop early, and every pair below it must run to its end.
    let first_failure = AtomicUsize::new(usize::MAX);
    let evaluations = map_ordered(workers, &drawn, |index, outcome| {
        let evaluation = evaluate_drawn_pair(
            &instances,
            index,
            &first_failure,
            &outcome.samples,
            domain,
            &producing_configuration,
            control,
        );
        if evaluation.failure.is_some() {
            // A pair that stopped early has a higher index, so this leaves the minimum unchanged.
            first_failure.fetch_min(index, Ordering::AcqRel);
        }
        evaluation
    });

    // Phase 3: join, label, and report in pair order, as the serial loop does. Between two changes
    // of the counts, this loop checks the control wherever the serial loop checks it, so a stop
    // seen here returns at the step of the serial loop, with its counts.
    let mut evaluated = drawn.into_iter().zip(evaluations);
    let mut projections: Vec<Projection> = Vec::with_capacity(pairs.len());
    let mut batches = 0;
    let mut expected_schema = None;
    for (&pair, source) in pairs.iter().zip(&sources) {
        // The serial check before every pair, and the check of the built-in sampler.
        control.check()?;
        if let Some(&source) = source.as_ref() {
            let mut copy = projections[source].clone();
            copy.pair = pair;
            projections.push(copy);
            control.advance(0, 1, 0)?;
            continue;
        }
        let Some((outcome, evaluation)) = evaluated.next() else {
            // Phase 1 stopped at this pair. The serial loop records a returned sampler call
            // and checks the control before it checks the samples.
            let failure = draw_failure.take().ok_or_else(|| {
                XRayError::Worker("a drawn pair has neither samples nor a sampling failure".into())
            })?;
            if let Some(outcome) = &failure.recorded {
                control.record_sampling(outcome)?;
                control.check()?;
            }
            return Err(failure.cause.raise());
        };
        control.record_sampling(&outcome)?;
        // The serial checks after the sampler call, around the input check, and before batch one.
        control.check()?;
        let samples = outcome.samples;
        let mut arrays = PairArrays::new(samples.nrows(), config);
        for batch in evaluation.batches {
            // The serial check before every evaluator batch: after the pair arrays exist, and after
            // the join of the previous batch. A stop there leaves this batch uncounted, as in the
            // serial loop. Checks with no counted work between them act as one check, because a
            // cancellation or a passed deadline stays in effect.
            control.check()?;
            control.advance(batch.rows.len(), 0, 0)?;
            // The serial check after the evaluator return.
            control.check()?;
            arrays.join_batch(
                &batch.output,
                0..batch.rows.len(),
                batch.rows,
                &mut expected_schema,
                &mut plan,
                config,
            )?;
            batches += 1;
        }
        // Only a pair above the first failed pair stops early. This loop returns at the first
        // failed pair, so it never reaches a pair that stopped early.
        if let Some(failure) = evaluation.failure {
            // The serial loop checks the control before it calls the evaluator for the failed batch.
            control.check()?;
            if let Some(rows) = failure.returned_rows {
                control.advance(rows, 0, 0)?;
                control.check()?;
            }
            return Err(failure.cause.raise());
        }
        // The markers come from their own stream in pair order, so they equal the serial markers.
        projections.push(arrays.into_projection(pair, Arc::new(samples), config, &mut markers)?);
        control.advance(0, 1, 0)?;
    }
    control.check()?;
    if !domain.stamp_matches_checked(&producing_configuration, control)? {
        return Err(XRayError::StaleResult);
    }
    Ok(ProjectionResult {
        projections,
        producing_configuration,
        configuration: config.clone(),
        work_plan: plan,
        seed,
        random_algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        evaluation_batches: batches,
        sampling,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        relabel: None,
        reused: None,
    })
}

/// Why a pair stops `compute_projections_in_parallel`: an error, or a panic of model or sampler
/// code. Phase 3 returns the error, or continues the panic, at the place of the serial loop.
enum Stop {
    Error(XRayError),
    Panic(Box<dyn std::any::Any + Send>),
}

impl Stop {
    /// Return the error, or continue the panic on the calling thread.
    fn raise(self) -> XRayError {
        match self {
            Self::Error(error) => error,
            Self::Panic(payload) => std::panic::resume_unwind(payload),
        }
    }
}

/// The first failure of phase 1 of `compute_projections_in_parallel`.
struct DrawFailure {
    /// The sampler return of the failed pair when the serial loop records it before the failure.
    recorded: Option<SamplingOutcome>,
    cause: Stop,
}

/// Draw and check the samples of one pair, with the steps and checks of the serial loop.
///
/// Inputs: the domain, the solution box and the design space, the pair, the built-in sampler, the
/// shared stream, the sampling record of the result, the producing stamp, and the job control.
/// Output: the sampler return, or the failure. Unlike the serial loop, this function does not
/// record the call in `control`; phase 3 of `compute_projections_in_parallel` records it in pair
/// order, so the progress counts on an error equal those of the serial loop.
#[allow(clippy::too_many_arguments)]
fn draw_pair(
    domain: &XRayDomain,
    [solution, design]: [&DesignBox; 2],
    pair: [usize; 2],
    sampler: &mut BuiltinProjectionSampler,
    rng: &mut ChaCha8Rng,
    sampling: &mut SamplingDiagnostics,
    stamp: &ConfigurationStamp,
    control: &JobControl,
) -> std::result::Result<SamplingOutcome, DrawFailure> {
    let config = domain.config();
    let unrecorded = |error| DrawFailure {
        recorded: None,
        cause: Stop::Error(error),
    };
    control.check().map_err(unrecorded)?;
    let bounds = pair_sampling_box(solution, design, pair).map_err(unrecorded)?;
    let outcome = sampler
        .sample(
            &bounds,
            config.samples_per_pair,
            rng,
            &config.projection_sampling,
            control,
        )
        .map_err(unrecorded)?;
    sampling.record(&outcome).map_err(unrecorded)?;
    let checked = control
        .check()
        .and_then(|()| {
            validate_projection_samples(&outcome.samples, &bounds, config.samples_per_pair)
        })
        .and_then(|()| inputs_unchanged(domain, stamp, control));
    match checked {
        Ok(()) => Ok(outcome),
        Err(error) => Err(DrawFailure {
            recorded: Some(outcome),
            cause: Stop::Error(error),
        }),
    }
}

/// One evaluator return of a drawn pair that `validate_batch` accepted.
struct EvaluatedBatch {
    rows: std::ops::Range<usize>,
    output: XRayEvaluation,
}

/// The first failure of a drawn pair in phase 2.
struct BatchFailure {
    /// The rows of an evaluator call that returned before the failure. The serial loop counts them.
    returned_rows: Option<usize>,
    cause: Stop,
}

/// The evaluated batches of one drawn pair, up to its first failure.
struct PairEvaluation {
    batches: Vec<EvaluatedBatch>,
    failure: Option<BatchFailure>,
}

/// The failure of a pair that stopped because a pair with a lower index failed. Phase 3 returns at
/// that lower pair first, so this error is never returned while the stop rule holds.
fn stopped_early() -> BatchFailure {
    BatchFailure {
        returned_rows: None,
        cause: Stop::Error(XRayError::Worker(
            "a projection pair after a failed pair stopped early".into(),
        )),
    }
}

/// Evaluate one drawn pair with a free model instance of `instances`, and return the instance.
///
/// Inputs: the model instances, the index of the pair among the drawn pairs, the lowest index of a
/// failed pair (`usize::MAX` for none), the samples, the domain, the producing stamp, and the job
/// control. Output: the accepted batches and the first failure, as `evaluate_pair_batches` gives.
/// A panic of model code becomes the failure of this pair, and the instance that panicked is not
/// used again.
///
/// A pair above a failed pair stops before it borrows an instance. So a pair below every failure
/// always finds a free instance. `compute_projections_in_parallel` makes one instance per thread,
/// and a thread holds at most one instance at a time. A thread whose pair panicked loses its
/// instance, but it borrows no other: its later pairs lie above its own failure, which it records
/// before it takes a new pair. So the lost instances never exceed the threads that borrow no more.
fn evaluate_drawn_pair(
    instances: &Mutex<Vec<&mut (dyn XRayEvaluator + Send)>>,
    index: usize,
    first_failure: &AtomicUsize,
    samples: &Array2<f64>,
    domain: &XRayDomain,
    stamp: &ConfigurationStamp,
    control: &JobControl,
) -> PairEvaluation {
    if index > first_failure.load(Ordering::Acquire) {
        return PairEvaluation {
            batches: Vec::new(),
            failure: Some(stopped_early()),
        };
    }
    let taken = instances
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pop();
    let Some(evaluator) = taken else {
        return PairEvaluation {
            batches: Vec::new(),
            failure: Some(BatchFailure {
                returned_rows: None,
                cause: Stop::Error(XRayError::Worker(
                    "no free model instance for a projection pair".into(),
                )),
            }),
        };
    };
    let mut batches = Vec::new();
    let finished = std::panic::catch_unwind(AssertUnwindSafe(|| {
        evaluate_pair_batches(
            &mut *evaluator,
            index,
            first_failure,
            samples,
            domain,
            stamp,
            control,
            &mut batches,
        )
    }));
    let failure = match finished {
        Ok(failure) => {
            instances
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(evaluator);
            failure
        }
        Err(payload) => Some(BatchFailure {
            returned_rows: None,
            cause: Stop::Panic(payload),
        }),
    };
    PairEvaluation { batches, failure }
}

/// Evaluate the batches of one pair with the checks of the serial loop, up to the first failure.
///
/// Inputs: the model instance, the index of the pair among the drawn pairs, the lowest index of a
/// failed pair, the samples, the domain, the producing stamp, the job control, and the list that
/// receives the accepted batches. Before each batch: the failed pairs, cancellation, the deadline,
/// and the inputs. After each evaluator return: the deadline and `validate_batch`. Output: the
/// accepted batches in `batches`, and the failure, if any. The schema check across batches and
/// pairs needs the earlier pairs, so phase 3 does it.
///
/// A pair stops before its next batch when a pair with a lower index has failed. Phase 3 returns
/// at that lower pair, so it never reads the stopped pair, and the stop saves model work. A failed
/// pair with a higher index never stops this pair, because phase 3 needs this pair first.
#[allow(clippy::too_many_arguments)]
fn evaluate_pair_batches(
    evaluator: &mut dyn XRayEvaluator,
    index: usize,
    first_failure: &AtomicUsize,
    samples: &Array2<f64>,
    domain: &XRayDomain,
    stamp: &ConfigurationStamp,
    control: &JobControl,
    batches: &mut Vec<EvaluatedBatch>,
) -> Option<BatchFailure> {
    let config = domain.config();
    let n = samples.nrows();
    for offset in (0..n).step_by(config.batch_size) {
        if index > first_failure.load(Ordering::Acquire) {
            return Some(stopped_early());
        }
        let end = (offset + config.batch_size.min(n - offset)).min(n);
        let returned = control
            .check()
            .and_then(|()| inputs_unchanged(domain, stamp, control))
            .and_then(|()| {
                evaluator.evaluate(
                    samples.slice_axis(Axis(0), Slice::from(offset..end)),
                    config,
                )
            });
        let output = match returned {
            Ok(output) => output,
            Err(error) => {
                return Some(BatchFailure {
                    returned_rows: None,
                    cause: Stop::Error(error),
                });
            }
        };
        if let Err(error) = control
            .check()
            .and_then(|()| validate_batch(&output, end - offset, config))
        {
            return Some(BatchFailure {
                returned_rows: Some(end - offset),
                cause: Stop::Error(error),
            });
        }
        batches.push(EvaluatedBatch {
            rows: offset..end,
            output,
        });
    }
    None
}

/// Return `Ok` when `stamp` still describes the domain, and `XRayError::StaleResult` otherwise.
/// The checks and errors are those of `stamp_matches_checked`.
fn inputs_unchanged(
    domain: &XRayDomain,
    stamp: &ConfigurationStamp,
    control: &JobControl,
) -> Result<()> {
    if domain.stamp_matches_checked(stamp, control)? {
        Ok(())
    } else {
        Err(XRayError::StaleResult)
    }
}

/// Return the sampling box of one pair.
///
/// Input: the selected solution box, the outer design space, and the pair of shown coordinates.
/// Output: a box whose two shown coordinates span the design space and whose other coordinates
/// stay inside the solution box.
fn pair_sampling_box(
    solution: &DesignBox,
    design: &DesignBox,
    pair: [usize; 2],
) -> Result<DesignBox> {
    let mut lower = solution.lower().clone();
    let mut upper = solution.upper().clone();
    for &i in &pair {
        lower[i] = design.lower()[i];
        upper[i] = design.upper()[i];
    }
    Ok(DesignBox::new(lower, upper)?)
}

/// The row-aligned arrays of one model pair, filled one evaluator batch after another.
struct PairArrays {
    raw_p: Array2<f64>,
    raw_f: Array2<f64>,
    measure_p: Option<Array2<f64>>,
    measure_f: Option<Array2<f64>>,
    numeric_channels: BTreeMap<String, NumericChannel>,
    chunk_lengths: Vec<usize>,
    batch_metadata: Vec<EvaluatorMetadata>,
}

impl PairArrays {
    /// Return zero deficit matrices for `rows` samples and no batch yet.
    fn new(rows: usize, config: &XRayConfig) -> Self {
        Self {
            raw_p: Array2::zeros((rows, config.quantities.len())),
            raw_f: Array2::zeros((rows, config.physical_quantities.len())),
            measure_p: None,
            measure_f: None,
            numeric_channels: BTreeMap::new(),
            chunk_lengths: Vec::new(),
            batch_metadata: Vec::new(),
        }
    }

    /// Join the rows `from` of one evaluator batch that `validate_batch` accepted, as the sample
    /// rows `rows` of this pair. `from` covers the whole batch unless the batch spans pairs.
    ///
    /// The first batch of a run fixes the numeric channel schema in `expected_schema` and writes
    /// the retained channel layout and its byte count into `plan`. Every later batch, also of a
    /// later pair, must have the same schema. Output: an error for a changed schema or an
    /// overflowing channel row count; otherwise the batch rows are copied into the arrays, and the
    /// pair records the row count of the part and a copy of the batch metadata.
    fn join_batch(
        &mut self,
        output: &XRayEvaluation,
        from: std::ops::Range<usize>,
        rows: std::ops::Range<usize>,
        expected_schema: &mut Option<Vec<NumericChannelLayout>>,
        plan: &mut XRayWorkPlan,
        config: &XRayConfig,
    ) -> Result<()> {
        let (qp, qf) = (config.quantities.len(), config.physical_quantities.len());
        let n = self.raw_p.nrows();
        let schema = numeric_layout(
            qp,
            qf,
            output.performance_measure.as_ref().map(Array2::ncols),
            output.physical_measure.as_ref().map(Array2::ncols),
            &output.numeric_channels,
        )?;
        if expected_schema
            .as_ref()
            .is_some_and(|expected| expected != &schema)
        {
            return Err(XRayError::InvalidInput(
                "numeric channel schema changed between evaluator batches or projection pairs"
                    .into(),
            ));
        }
        if expected_schema.is_none() {
            plan.numeric_channel_layout = numeric_layout(
                qp,
                qf,
                output
                    .performance_measure
                    .as_ref()
                    .filter(|_| config.retain_raw_measures)
                    .map(Array2::ncols),
                output
                    .physical_measure
                    .as_ref()
                    .filter(|_| config.retain_raw_measures)
                    .map(Array2::ncols),
                &output.numeric_channels,
            )?;
            plan.retained_numeric_bytes =
                retained_numeric_bytes(&plan.numeric_channel_layout, plan.sample_count)?;
            *expected_schema = Some(schema);
        }
        self.chunk_lengths.push(rows.len());
        self.batch_metadata.push(output.metadata.clone());
        for (name, channel) in &output.numeric_channels {
            let row_bytes = channel.columns * channel.element_bytes()?;
            let aggregate = self
                .numeric_channels
                .entry(name.clone())
                .or_insert_with(|| NumericChannel {
                    rows: 0,
                    columns: channel.columns,
                    dtype: channel.dtype.clone(),
                    bytes: Vec::new(),
                });
            aggregate.rows = aggregate.rows.checked_add(from.len()).ok_or_else(|| {
                XRayError::InvalidInput("numeric channel row count overflows".into())
            })?;
            aggregate
                .bytes
                .extend_from_slice(&channel.bytes[from.start * row_bytes..from.end * row_bytes]);
        }
        let (from, rows) = (Slice::from(from), Slice::from(rows));
        self.raw_p.slice_axis_mut(Axis(0), rows).assign(
            &output
                .evaluation
                .performance_deficit()
                .slice_axis(Axis(0), from),
        );
        self.raw_f.slice_axis_mut(Axis(0), rows).assign(
            &output
                .evaluation
                .physical_feasibility_deficit()
                .slice_axis(Axis(0), from),
        );
        if config.retain_raw_measures {
            if let Some(data) = &output.performance_measure {
                self.measure_p
                    .get_or_insert_with(|| Array2::zeros((n, qp)))
                    .slice_axis_mut(Axis(0), rows)
                    .assign(&data.slice_axis(Axis(0), from));
            }
            if let Some(data) = &output.physical_measure {
                self.measure_f
                    .get_or_insert_with(|| Array2::zeros((n, qf)))
                    .slice_axis_mut(Axis(0), rows)
                    .assign(&data.slice_axis(Axis(0), from));
            }
        }
        Ok(())
    }

    /// Label the rows, and return the projection of `pair` with these arrays and its `samples`.
    ///
    /// The labels use the steps of `label_panel` and the generator of the Random marker criterion.
    /// They take the raw deficits by move and give them back (see `label_owned_panel`), so no
    /// deficit matrix is copied when every quantity is active.
    fn into_projection(
        self,
        pair: [usize; 2],
        samples: Arc<Array2<f64>>,
        config: &XRayConfig,
        rng: &mut impl Rng,
    ) -> Result<Projection> {
        let (labels, raw_p, raw_f) = label_owned_panel(self.raw_p, self.raw_f, config, rng)?;
        Ok(Projection {
            pair,
            performance_active: config
                .quantities
                .iter()
                .map(|quantity| quantity.active)
                .collect(),
            rows: PanelRows::Sampled(PanelArrays {
                samples,
                performance_deficit: Arc::new(raw_p),
                physical_deficit: Arc::new(raw_f),
                numeric_channels: Arc::new(self.numeric_channels),
                chunk_lengths: self.chunk_lengths,
                batch_metadata: Arc::new(self.batch_metadata),
                performance_measure: self.measure_p.map(Arc::new),
                physical_measure: self.measure_f.map(Arc::new),
                score: labels.score,
                is_good_performance: labels.is_good_performance,
                is_physically_feasible: labels.is_physically_feasible,
                is_acceptable: labels.is_acceptable,
                is_useful: labels.is_useful,
                model_rejected: labels.model_rejected,
                violated_requirement: labels.violated_requirement,
            }),
        })
    }
}

/// The labels, scores, rejection flags, and markers of one model panel.
pub(crate) struct PanelLabels {
    pub(crate) score: Arc<Vec<f64>>,
    pub(crate) is_good_performance: Arc<Vec<bool>>,
    pub(crate) is_physically_feasible: Arc<Vec<bool>>,
    pub(crate) is_acceptable: Arc<Vec<bool>>,
    pub(crate) is_useful: Arc<Vec<bool>>,
    pub(crate) model_rejected: Arc<Vec<bool>>,
    pub(crate) violated_requirement: Arc<Vec<Option<usize>>>,
}

/// Label the rows of one model panel from its borrowed raw deficits and the current configuration.
///
/// Input: aligned raw performance and physical deficits without NaN, and the generator of the
/// Random marker criterion. Output: the labels of `label_evaluation` on the effective deficits
/// (inactive finite performance deficits masked to negative infinity), the rejection flag of each
/// row (some raw deficit is positive infinity), and the marker of each bad row that is not rejected.
/// The Random criterion draws one value per marked row, in row order. Worst draws nothing.
/// The labels need an owned evaluation and the caller keeps the raw deficits, so this makes one
/// copy of each deficit matrix. `label_owned_panel` gives the same labels without a copy.
/// `compute_projections` and `relabel_projections` use the same steps (`effective_labels`), so a
/// relabel computes the labels as a model run does.
pub(crate) fn label_panel(
    raw_p: &Array2<f64>,
    raw_f: &Array2<f64>,
    config: &XRayConfig,
    rng: &mut impl Rng,
) -> Result<PanelLabels> {
    effective_labels(&masked_deficits(raw_p, raw_f, config)?, config, rng)
}

/// Label the rows of one model panel as `label_panel` does, from raw deficits that this function
/// owns, and give the raw deficits back unchanged.
///
/// Input: as `label_panel`, with the two matrices by value. Output: the labels, then the raw
/// performance deficits, then the physical deficits. With every performance quantity active, the
/// effective deficits are the raw deficits, so the labels read the moved matrices and no matrix
/// is copied. With an inactive quantity, only the masked performance matrix is a copy. The
/// physical deficits are moved, because activation never changes them.
/// `DesignEvaluation::into_parts` gives the moved matrices back after the labels exist.
pub(crate) fn label_owned_panel(
    raw_p: Array2<f64>,
    raw_f: Array2<f64>,
    config: &XRayConfig,
    rng: &mut impl Rng,
) -> Result<(PanelLabels, Array2<f64>, Array2<f64>)> {
    if config.quantities.iter().all(|quantity| quantity.active) {
        let effective = DesignEvaluation::new(raw_p, raw_f)?;
        let labels = effective_labels(&effective, config, rng)?;
        let (raw_p, raw_f) = effective.into_parts();
        Ok((labels, raw_p, raw_f))
    } else {
        let effective = DesignEvaluation::new(masked_performance(&raw_p, config), raw_f)?;
        let labels = effective_labels(&effective, config, rng)?;
        let (_, raw_f) = effective.into_parts();
        Ok((labels, raw_p, raw_f))
    }
}

/// Label the rows of one model panel from its effective deficits (see `label_panel`).
///
/// The rejection flag reads the effective deficits. The mask sets only finite deficits to
/// negative infinity, so a row holds positive infinity in its effective deficits exactly when it
/// holds it in its raw deficits, and the flags equal those of the raw deficits.
fn effective_labels(
    effective: &DesignEvaluation,
    config: &XRayConfig,
    rng: &mut impl Rng,
) -> Result<PanelLabels> {
    let n = effective.n_samples();
    let labels = label_evaluation(effective, config.requirement_space)?;
    let rejected: Vec<bool> = (0..n)
        .map(|r| {
            effective
                .performance_deficit()
                .row(r)
                .iter()
                .chain(effective.physical_feasibility_deficit().row(r).iter())
                .any(|&x| x == f64::INFINITY)
        })
        .collect();
    let violated = (0..n)
        .map(|r| {
            if rejected[r] || labels.is_good_performance[r] {
                return None;
            }
            marked_requirement(
                effective.performance_deficit().row(r),
                config.marker_criterion.unwrap_or_default(),
                rng,
            )
        })
        .collect();
    Ok(PanelLabels {
        score: Arc::new(labels.score.to_vec()),
        is_good_performance: Arc::new(labels.is_good_performance.to_vec()),
        is_physically_feasible: Arc::new(labels.is_physically_feasible.to_vec()),
        is_acceptable: Arc::new(labels.is_acceptable.to_vec()),
        is_useful: Arc::new(labels.is_useful.to_vec()),
        model_rejected: Arc::new(rejected),
        violated_requirement: Arc::new(violated),
    })
}

/// Return the performance requirement that marks one bad sample, or `None` when no deficit is positive.
///
/// Input: the effective performance deficits of one row that is not rejected, without NaN.
/// Inactive quantities hold negative infinity there, so they are never marked.
/// `Worst` returns the first column with the largest positive deficit: a later column replaces the
/// kept one only when its deficit is strictly larger. `Random` draws one positive column uniformly
/// with one call `rng.random_range(0..count)`, where `count` is the number of positive columns.
/// So both criteria need no list of the violated columns, and the marker stream (`marker_stream`)
/// gives one draw per row with a violation, in row order.
pub(crate) fn marked_requirement(
    deficits: ArrayView1<'_, f64>,
    criterion: MarkerCriterion,
    rng: &mut impl Rng,
) -> Option<usize> {
    match criterion {
        MarkerCriterion::Worst => {
            let mut worst: Option<(usize, f64)> = None;
            for (column, &deficit) in deficits.iter().enumerate() {
                if deficit > 0.0 && worst.is_none_or(|(_, largest)| deficit > largest) {
                    worst = Some((column, deficit));
                }
            }
            worst.map(|(column, _)| column)
        }
        MarkerCriterion::Random => {
            let count = deficits.iter().filter(|&&deficit| deficit > 0.0).count();
            if count == 0 {
                return None;
            }
            let ordinal = rng.random_range(0..count);
            deficits
                .iter()
                .enumerate()
                .filter(|&(_, &deficit)| deficit > 0.0)
                .nth(ordinal)
                .map(|(column, _)| column)
        }
    }
}

/// Describe retained evaluator arrays without counting samples, labels, or arbitrary metadata.
/// Every extra channel keeps its exact dtype. Deficits and native raw measures use little-endian f64.
pub(crate) fn numeric_layout(
    performance_columns: usize,
    physical_columns: usize,
    performance_measure_columns: Option<usize>,
    physical_measure_columns: Option<usize>,
    extra: &BTreeMap<String, NumericChannel>,
) -> Result<Vec<NumericChannelLayout>> {
    let mut layout = Vec::new();
    for (name, columns) in [
        ("performance_deficit", Some(performance_columns)),
        ("physical_deficit", Some(physical_columns)),
        ("performance_measure", performance_measure_columns),
        ("physical_measure", physical_measure_columns),
    ] {
        if let Some(columns) = columns {
            layout.push(NumericChannelLayout {
                name: name.into(),
                columns,
                element_bytes: 8,
                dtype: "<f8".into(),
            });
        }
    }
    for (name, channel) in extra {
        if matches!(
            name.as_str(),
            "performance_deficit"
                | "physical_deficit"
                | "physical_feasibility_deficit"
                | "performance_measure"
                | "physical_measure"
        ) {
            return Err(XRayError::InvalidInput(
                "extra numeric channels must not duplicate primary channel names".into(),
            ));
        }
        channel.validate()?;
        layout.push(NumericChannelLayout {
            name: name.clone(),
            columns: channel.columns,
            element_bytes: channel.element_bytes()?,
            dtype: channel.dtype.clone(),
        });
    }
    Ok(layout)
}

/// Count the bytes of the declared retained numeric channels with checked integer arithmetic.
/// The count is rows times bytes per row. It counts each panel row, also where panels share one
/// array, so it can exceed the memory that the shared arrays use.
pub(crate) fn retained_numeric_bytes(
    layout: &[NumericChannelLayout],
    rows: usize,
) -> Result<usize> {
    let bytes_per_row = layout.iter().try_fold(0usize, |total, channel| {
        channel
            .columns
            .checked_mul(channel.element_bytes)
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or_else(|| XRayError::InvalidInput("numeric channel byte count overflows".into()))
    })?;
    bytes_per_row
        .checked_mul(rows)
        .ok_or_else(|| XRayError::InvalidInput("retained numeric byte count overflows".into()))
}

#[cfg(test)]
#[path = "../tests/private/earlier_pair_after_a_later_panic.rs"]
mod earlier_pair_after_a_later_panic;
