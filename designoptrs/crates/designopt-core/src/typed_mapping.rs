//! Typed callable and surrogate adapters preserve absent measures, source precedence, and caller-owned metadata.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{BottomUpMapping, DesignOptError, MappingResponse, Result};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use serde::Serialize;

/// Validated optional physical measure groups and typed metadata for a declared sample count.
/// An absent group differs from an available matrix with zero columns. Signed infinity retains physical response signals.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MappingResult<M = ()> {
    n_samples: usize,
    performance: Option<Array2<f64>>,
    physical_feasibility: Option<Array2<f64>>,
    metadata: Option<M>,
}

impl<M> MappingResult<M> {
    /// Validate optional sample-major real groups without NaN and retain typed metadata without inspecting or cloning it.
    /// Each available group must have `n_samples` rows; zero columns and zero sample rows are valid.
    /// A declared count remains available when both groups are absent. It must fit ndarray's signed axis domain.
    pub fn new(
        n_samples: usize,
        performance: Option<Array2<f64>>,
        physical_feasibility: Option<Array2<f64>>,
        metadata: Option<M>,
    ) -> Result<Self> {
        if n_samples > isize::MAX as usize {
            return Err(DesignOptError::InvalidInput(
                "mapping sample count exceeds the signed axis domain".into(),
            ));
        }
        for values in [&performance, &physical_feasibility].into_iter().flatten() {
            if values.nrows() != n_samples || values.iter().any(|value| value.is_nan()) {
                return Err(DesignOptError::InvalidInput(
                    "mapping groups require the declared sample count and no NaN values".into(),
                ));
            }
        }
        Ok(Self {
            n_samples,
            performance,
            physical_feasibility,
            metadata,
        })
    }

    /// Return the declared sample count, including when no measure group is available.
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Return the optional performance matrix without copying values or turning absence into an empty group.
    pub fn performance(&self) -> Option<&Array2<f64>> {
        self.performance.as_ref()
    }

    /// Return the optional physical feasibility matrix, including available zero-column groups.
    pub fn physical_feasibility(&self) -> Option<&Array2<f64>> {
        self.physical_feasibility.as_ref()
    }

    /// Return caller-owned typed metadata by reference, without requiring a Python object or a clone operation.
    pub fn metadata(&self) -> Option<&M> {
        self.metadata.as_ref()
    }

    /// Consume this record and explicitly bridge unavailable groups to zero-column matrices for `BottomUpMapping`.
    /// Return the existing checked response plus moved metadata. This bridge intentionally loses unavailable-versus-empty group distinctions.
    /// The original typed response interface retains those distinctions. No metadata needs `Clone`, `Send`, `Sync`, or a static lifetime.
    pub fn into_response(self) -> Result<(MappingResponse, Option<M>)> {
        Ok((
            MappingResponse::new(
                self.performance
                    .unwrap_or_else(|| Array2::zeros((self.n_samples, 0))),
                self.physical_feasibility
                    .unwrap_or_else(|| Array2::zeros((self.n_samples, 0))),
            )?,
            self.metadata,
        ))
    }
}

/// Real measure values and optional typed auxiliary output from a separate feasibility callback.
/// The adapter validates row pairing and the numerical domain when it uses this output.
#[derive(Debug, Clone, Serialize)]
pub struct MeasureOutput<M = ()> {
    /// Sample-major physical measures. NaN is invalid; signed infinity is permitted for callable feasibility models.
    pub values: Array2<f64>,
    /// Caller-selected auxiliary data, moved into the retained callable metadata.
    pub metadata: Option<M>,
}

/// Auxiliary outputs from the system and separately executed physical feasibility functions.
#[derive(Debug, Clone, Serialize)]
pub struct CallableMappingMetadata<S, F> {
    /// Original typed system metadata, or unavailable when the system supplies none.
    pub system_function_metadata: Option<S>,
    /// Separate feasibility callback metadata, or unavailable when it supplies none.
    pub physical_feasibility_function_metadata: Option<F>,
}

/// Preserve system metadata directly unless a separate feasibility callback creates a combined output record.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CallableMappingResponseMetadata<S, F> {
    /// System-provided feasibility or a default leaves the original system metadata untouched.
    System(S),
    /// A separately executed feasibility function retains both outputs, even when each is unavailable.
    Combined(CallableMappingMetadata<S, F>),
}

// RBT-12 (Rust Basics Teaching): Separate input and stored lifetimes.
// for<'sample> requires a callable that accepts views for any valid input lifetime.
// This requirement is a higher-ranked lifetime bound; RBT-10 uses the same form with 'a.
// References stored inside the callback must remain valid for 'callback.
// The lifetime annotation does not extend their validity.
// CallableMapping owns its stored callback through Box; dyn hides the callback's concrete type.
// The new implementation below selects 'static for the unused optional callback slot.
// S has no 'static bound and can still borrow caller state.
// FM = () gives feasibility metadata an empty-tuple default, called the unit type.

/// Mutable feasibility callback receiving finite sample-major designs and returning values plus optional typed metadata.
pub type FeasibilityFunction<'callback, M> =
    dyn for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MeasureOutput<M>> + 'callback;

/// Compose a typed mutable system callback with optional separate feasibility logic and a repeated default row.
/// Parameters live in typed callback captures. The adapter requires no dynamic argument expansion or Python object storage.
pub struct CallableMapping<'callback, S, SM, FM = ()> {
    system_function: S,
    feasibility_function: Option<Box<FeasibilityFunction<'callback, FM>>>,
    default_feasibility: Option<Array1<f64>>,
    last_output: Option<CallableMappingResponseMetadata<SM, FM>>,
}

impl<S, SM> CallableMapping<'static, S, SM, ()>
where
    S: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingResult<SM>>,
{
    /// Construct a callable mapping from a mutable typed system function, without a separate feasibility source.
    /// The system may borrow caller state. The unused optional callback slot imposes no static-lifetime bound on that system.
    pub fn new(system_function: S) -> Self {
        Self {
            system_function,
            feasibility_function: None,
            default_feasibility: None,
            last_output: None,
        }
    }
}

impl<'callback, S, SM, FM> CallableMapping<'callback, S, SM, FM>
where
    S: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingResult<SM>>,
{
    /// Store an optional repeated feasibility row. None and an empty row mean no default.
    /// Used defaults must contain no NaN; signed infinity is valid. Validate only when no system or separate feasibility group overrides it.
    pub fn with_default_feasibility(mut self, default: Option<Array1<f64>>) -> Self {
        self.default_feasibility = default;
        self
    }

    /// Select a mutable typed feasibility function, preserving the system and default and discarding earlier retained bridge metadata.
    /// Its callback can borrow caller state independently of the system. System-provided feasibility takes precedence, even with zero columns.
    pub fn with_feasibility_function<'next, F, M>(
        self,
        function: F,
    ) -> CallableMapping<'next, S, SM, M>
    where
        F: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MeasureOutput<M>> + 'next,
    {
        CallableMapping {
            system_function: self.system_function,
            feasibility_function: Some(Box::new(function)),
            default_feasibility: self.default_feasibility,
            last_output: None,
        }
    }

    /// Evaluate finite design rows and retain source precedence and unavailable-versus-empty measure distinctions.
    /// Available system feasibility bypasses both the separate function and default. Otherwise use the function before the default.
    /// A used callable measure may contain signed infinity, but never NaN; every group must match the requested rows.
    /// Separate feasibility calls wrap both typed outputs. Defaults preserve original system metadata without a combined wrapper.
    /// Callback errors propagate unchanged. This explicit response returns metadata to the caller and does not overwrite bridge `last_output`.
    pub fn response(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> Result<MappingResult<CallableMappingResponseMetadata<SM, FM>>> {
        validate_samples(samples)?;
        let result = (self.system_function)(samples)?;
        if result.n_samples != samples.nrows() {
            return Err(DesignOptError::Evaluation(
                "system mapping sample count must match input rows".into(),
            ));
        }
        if result.physical_feasibility.is_some() {
            return MappingResult::new(
                result.n_samples,
                result.performance,
                result.physical_feasibility,
                result.metadata.map(CallableMappingResponseMetadata::System),
            );
        }
        if let Some(function) = &mut self.feasibility_function {
            let output = function(samples)?;
            validate_group(&output.values, samples.nrows(), false)?;
            return MappingResult::new(
                result.n_samples,
                result.performance,
                Some(output.values),
                Some(CallableMappingResponseMetadata::Combined(
                    CallableMappingMetadata {
                        system_function_metadata: result.metadata,
                        physical_feasibility_function_metadata: output.metadata,
                    },
                )),
            );
        }
        let feasibility =
            repeat_default(self.default_feasibility.as_ref(), samples.nrows(), false)?;
        MappingResult::new(
            result.n_samples,
            result.performance,
            feasibility,
            result.metadata.map(CallableMappingResponseMetadata::System),
        )
    }

    /// Return metadata from the last successful `BottomUpMapping::map` bridge call. Explicit `response` calls return their own metadata.
    pub fn last_output(&self) -> Option<&CallableMappingResponseMetadata<SM, FM>> {
        self.last_output.as_ref()
    }

    /// Move metadata out of the last successful bridge call without requiring metadata to implement Clone.
    pub fn take_output(&mut self) -> Option<CallableMappingResponseMetadata<SM, FM>> {
        self.last_output.take()
    }
}

impl<S, SM, FM> BottomUpMapping for CallableMapping<'_, S, SM, FM>
where
    S: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingResult<SM>>,
{
    /// Bridge a typed response to existing numeric mapping consumers and retain its moved metadata locally.
    /// Unavailable groups become available zero-column matrices only at this explicit bridge boundary.
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        let (response, metadata) = self.response(samples)?.into_response()?;
        self.last_output = metadata;
        Ok(response)
    }
}

/// A finite predicted mean matrix and the original typed model output retained as auxiliary evidence.
/// Model callbacks explicitly select their mean data, avoiding reflection on a dynamic object's `mean` attribute.
#[derive(Debug, Clone, Serialize)]
pub struct MappingPrediction<M> {
    /// Predicted sample-major mean values. The surrogate adapter requires finite values and one row per input design.
    pub values: Array2<f64>,
    /// Original typed model output or caller-selected diagnostic record, moved without requiring Clone.
    pub output: M,
}

impl MappingPrediction<Array2<f64>> {
    /// Retain a bare numeric prediction array as its own model output, matching the source's bare-array evidence.
    /// Copy the matrix once because the typed result owns both its mean values and retained output independently.
    /// Row and finite-domain validation occurs when the surrogate mapping uses the prediction.
    pub fn from_values(values: Array2<f64>) -> Self {
        Self {
            output: values.clone(),
            values,
        }
    }
}

/// Mutable predictor callback returning a mean matrix and typed original model evidence.
pub type MappingPredictor<'callback, M> =
    dyn for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingPrediction<M>> + 'callback;

/// Original model outputs and per-design masks for predictions skipped outside each trusted range.
#[derive(Debug, Clone, Serialize)]
pub struct SurrogateMappingMetadata<P, F> {
    /// Original admitted-row model output, or None when the model was absent or its range skipped every design.
    pub performance_prediction_metadata: Option<P>,
    /// Original admitted-row feasibility output, or None when the model was absent or its range skipped every design.
    pub physical_feasibility_prediction_metadata: Option<F>,
    /// One Boolean per design: true when the performance range skipped it. None when the model is absent.
    pub performance_prediction_skipped: Option<Array1<bool>>,
    /// One Boolean per design: true when the feasibility range skipped it. None when the model is absent.
    pub physical_feasibility_prediction_skipped: Option<Array1<bool>>,
}

/// Optional typed mutable predictors with independent defaults and retained prediction evidence.
///
/// Each group (performance and physical feasibility) can take a trusted design range and a measure index
/// (prediction column selection). Both apply to the model predictions of their group only, so both need
/// the model of their group: `validate` and `response` reject a range or an index without it.
pub struct SurrogateMapping<'callback, P = (), F = ()> {
    performance_model: Option<Box<MappingPredictor<'callback, P>>>,
    feasibility_model: Option<Box<MappingPredictor<'callback, F>>>,
    default_performance: Option<Array1<f64>>,
    default_feasibility: Option<Array1<f64>>,
    performance_trusted_range: Option<Array2<f64>>,
    feasibility_trusted_range: Option<Array2<f64>>,
    performance_measure_index: Option<Vec<usize>>,
    feasibility_measure_index: Option<Vec<usize>>,
    last_output: Option<SurrogateMappingMetadata<P, F>>,
}

impl SurrogateMapping<'static, (), ()> {
    /// Construct an adapter with neither predictor nor default. Both response groups remain unavailable.
    pub fn new() -> Self {
        Self {
            performance_model: None,
            feasibility_model: None,
            default_performance: None,
            default_feasibility: None,
            performance_trusted_range: None,
            feasibility_trusted_range: None,
            performance_measure_index: None,
            feasibility_measure_index: None,
            last_output: None,
        }
    }
}

impl Default for SurrogateMapping<'static, (), ()> {
    /// Start with unavailable performance and feasibility groups, without installing a model or a zero-valued substitute.
    fn default() -> Self {
        Self::new()
    }
}

impl<'callback, P, F> SurrogateMapping<'callback, P, F> {
    /// Select a mutable typed performance model and clear earlier bridge metadata. The feasibility model and defaults remain configured.
    /// The callback may borrow caller state. Its returned values must be finite and row-aligned when evaluated.
    pub fn with_performance_model<'next, M, O>(self, model: M) -> SurrogateMapping<'next, O, F>
    where
        'callback: 'next,
        M: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingPrediction<O>> + 'next,
    {
        SurrogateMapping {
            performance_model: Some(Box::new(model)),
            feasibility_model: self.feasibility_model,
            default_performance: self.default_performance,
            default_feasibility: self.default_feasibility,
            performance_trusted_range: self.performance_trusted_range,
            feasibility_trusted_range: self.feasibility_trusted_range,
            performance_measure_index: self.performance_measure_index,
            feasibility_measure_index: self.feasibility_measure_index,
            last_output: None,
        }
    }

    /// Select a mutable typed feasibility model and clear earlier bridge metadata. The performance model and defaults remain configured.
    /// Independent callback captures replace source dynamic parameter passing without opaque Python storage.
    /// The configured trusted ranges and measure indices remain configured.
    pub fn with_feasibility_model<'next, M, O>(self, model: M) -> SurrogateMapping<'next, P, O>
    where
        'callback: 'next,
        M: for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<MappingPrediction<O>> + 'next,
    {
        SurrogateMapping {
            performance_model: self.performance_model,
            feasibility_model: Some(Box::new(model)),
            default_performance: self.default_performance,
            default_feasibility: self.default_feasibility,
            performance_trusted_range: self.performance_trusted_range,
            feasibility_trusted_range: self.feasibility_trusted_range,
            performance_measure_index: self.performance_measure_index,
            feasibility_measure_index: self.feasibility_measure_index,
            last_output: None,
        }
    }

    /// Configure an optional finite performance default row. None or an empty row leaves the group unavailable.
    /// Validate the default only when its predictor is absent and the response needs it.
    pub fn with_default_performance(mut self, default: Option<Array1<f64>>) -> Self {
        self.default_performance = default;
        self
    }

    /// Configure an optional finite feasibility default row, used only when the corresponding predictor is absent.
    /// An absent or empty row means unavailable, rather than an available zero-column response matrix.
    pub fn with_default_feasibility(mut self, default: Option<Array1<f64>>) -> Self {
        self.default_feasibility = default;
        self
    }

    /// Set the performance model's optional inclusive trusted design range and clear earlier bridge metadata.
    /// The owned range has shape (2, dimensions), with lower then upper bounds. NaN is invalid.
    /// Infinite and reversed bounds are valid. Reversed bounds admit no design. None predicts every design.
    /// The range needs the performance model, because a default row has no prediction to restrict:
    /// `validate` and `response` reject a range without the model. The model can be set before or after it.
    pub fn with_performance_trusted_range(mut self, range: Option<Array2<f64>>) -> Result<Self> {
        self.performance_trusted_range =
            validate_trusted_range(range, "performance_trusted_range")?;
        self.last_output = None;
        Ok(self)
    }

    /// Set the feasibility model's optional inclusive trusted design range and clear earlier bridge metadata.
    /// The owned range has two bound rows without NaN. Infinite or reversed bounds are valid.
    /// None predicts every design. A model's range width is checked against the design width when used.
    /// The range needs the feasibility model: `validate` and `response` reject a range without it.
    pub fn with_feasibility_trusted_range(mut self, range: Option<Array2<f64>>) -> Result<Self> {
        self.feasibility_trusted_range =
            validate_trusted_range(range, "feasibility_trusted_range")?;
        self.last_output = None;
        Ok(self)
    }

    /// Select zero-based performance prediction columns, in the given order, and clear earlier bridge metadata.
    ///
    /// Input: `None` (default) keeps every column; `Some(index)` keeps the columns `index`, and a repeated
    /// index repeats its column. The response validates the whole prediction first and then selects; a
    /// design outside the trusted range gets `+inf` in every selected column. An index at or above the
    /// prediction width is an input error at the response, also when every design is skipped and the
    /// zero-row prediction declares the width. The index needs the performance model, because a default
    /// row already describes the selected response: `validate` and `response` reject an index without it.
    /// Errors (`InvalidInput`): `"performance_measure_index must be None or a nonempty index vector"` for
    /// an empty vector, because `None` already means every column.
    pub fn with_performance_measure_index(mut self, index: Option<Vec<usize>>) -> Result<Self> {
        self.performance_measure_index =
            validate_measure_index(index, "performance_measure_index")?;
        self.last_output = None;
        Ok(self)
    }

    /// Select zero-based feasibility prediction columns, in the given order, and clear earlier bridge metadata.
    ///
    /// The rules of `with_performance_measure_index` apply to the feasibility model and its field name:
    /// `"feasibility_measure_index must be None or a nonempty index vector"` for an empty vector.
    pub fn with_feasibility_measure_index(mut self, index: Option<Vec<usize>>) -> Result<Self> {
        self.feasibility_measure_index =
            validate_measure_index(index, "feasibility_measure_index")?;
        self.last_output = None;
        Ok(self)
    }

    /// Require the model of each group that has a trusted range or a measure index.
    ///
    /// A range or an index applies to model predictions only, so without the model of its group it would
    /// change nothing; it is an input error. The format checks ran in the builders. The requirements are
    /// checked in this order (`InvalidInput`): `"performance_trusted_range requires a performance model"`,
    /// `"feasibility_trusted_range requires a feasibility model"`, `"performance_measure_index requires a
    /// performance model"`, and `"feasibility_measure_index requires a feasibility model"`. `response`
    /// calls this check first, before any model call, because the builders can attach a model after the
    /// range or the index.
    pub fn validate(&self) -> Result<()> {
        let requirements = [
            (
                self.performance_trusted_range.is_some(),
                self.performance_model.is_some(),
                "performance_trusted_range requires a performance model",
            ),
            (
                self.feasibility_trusted_range.is_some(),
                self.feasibility_model.is_some(),
                "feasibility_trusted_range requires a feasibility model",
            ),
            (
                self.performance_measure_index.is_some(),
                self.performance_model.is_some(),
                "performance_measure_index requires a performance model",
            ),
            (
                self.feasibility_measure_index.is_some(),
                self.feasibility_model.is_some(),
                "feasibility_measure_index requires a feasibility model",
            ),
        ];
        for (configured, model, message) in requirements {
            if configured && !model {
                return Err(DesignOptError::InvalidInput(message.into()));
            }
        }
        Ok(())
    }

    /// Evaluate admitted designs with each predictor, or repeat defaults across finite sample-major rows.
    /// Actual predictions and used defaults must be finite. Skipped prediction rows receive positive infinity.
    /// A present predictor always overrides its default. Missing predictors with absent or empty defaults leave unavailable groups.
    /// Return optional mean groups and an always-present typed output record, including when both models are absent.
    /// Callback failures propagate unchanged. Explicit responses return their metadata directly without replacing bridge metadata.
    /// Each trusted range screens designs before prediction, so unsupported rows never reach the model.
    /// An all-skipped group still queries zero rows once to declare output width, then discards that model output.
    /// The result retains per-model skip masks. A trusted range is a support heuristic, not a feasibility certificate.
    /// A measure index keeps the selected prediction columns after the prediction is validated.
    /// The model requirements of `validate` are checked first, before the samples and any model call.
    pub fn response(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> Result<MappingResult<SurrogateMappingMetadata<P, F>>> {
        self.validate()?;
        validate_samples(samples)?;
        let performance = prediction_or_default(
            &mut self.performance_model,
            self.default_performance.as_ref(),
            self.performance_trusted_range.as_ref(),
            self.performance_measure_index
                .as_deref()
                .map(|index| (index, "performance_measure_index")),
            samples,
        )?;
        let feasibility = prediction_or_default(
            &mut self.feasibility_model,
            self.default_feasibility.as_ref(),
            self.feasibility_trusted_range.as_ref(),
            self.feasibility_measure_index
                .as_deref()
                .map(|index| (index, "feasibility_measure_index")),
            samples,
        )?;
        MappingResult::new(
            samples.nrows(),
            performance.measure,
            feasibility.measure,
            Some(SurrogateMappingMetadata {
                performance_prediction_metadata: performance.output,
                physical_feasibility_prediction_metadata: feasibility.output,
                performance_prediction_skipped: performance.skipped,
                physical_feasibility_prediction_skipped: feasibility.skipped,
            }),
        )
    }

    /// Return typed model evidence from the last successful numeric mapping bridge call.
    pub fn last_output(&self) -> Option<&SurrogateMappingMetadata<P, F>> {
        self.last_output.as_ref()
    }

    /// Move the last successful bridge metadata out without requiring either model output type to implement Clone.
    pub fn take_output(&mut self) -> Option<SurrogateMappingMetadata<P, F>> {
        self.last_output.take()
    }
}

impl<P, F> BottomUpMapping for SurrogateMapping<'_, P, F> {
    /// Bridge mean groups to existing consumers, retaining moved typed metadata and converting only unavailable groups to zero columns.
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        let (response, metadata) = self.response(samples)?.into_response()?;
        self.last_output = metadata;
        Ok(response)
    }
}

/// Require finite real design coordinates before invoking any typed model callback.
fn validate_samples(samples: ArrayView2<'_, f64>) -> Result<()> {
    if samples.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "mapping design samples must be finite".into(),
        ));
    }
    Ok(())
}

/// Validate one already-shaped measure group against its sample count and physical or predictive numerical domain.
/// Return an evaluation error for a row mismatch or NaN. When `finite` is true, also reject signed infinity.
fn validate_group(values: &Array2<f64>, rows: usize, finite: bool) -> Result<()> {
    if values.nrows() != rows
        || values
            .iter()
            .any(|value| value.is_nan() || (finite && !value.is_finite()))
    {
        return Err(DesignOptError::Evaluation(
            if finite {
                "predicted groups must be finite and have one row per input design"
            } else {
                "mapping groups must contain no NaN and have one row per input design"
            }
            .into(),
        ));
    }
    Ok(())
}

/// Repeat an optional configured row, preserving absent or empty defaults and validating only defaults actually used.
/// Return a rows-by-default-width matrix or None. Always reject NaN; require finite values when `finite` is true.
fn repeat_default(
    default: Option<&Array1<f64>>,
    rows: usize,
    finite: bool,
) -> Result<Option<Array2<f64>>> {
    let Some(default) = default.filter(|values| !values.is_empty()) else {
        return Ok(None);
    };
    if default
        .iter()
        .any(|value| value.is_nan() || (finite && !value.is_finite()))
    {
        return Err(DesignOptError::InvalidInput(
            if finite {
                "used surrogate defaults must contain only finite values"
            } else {
                "used callable defaults must not contain NaN"
            }
            .into(),
        ));
    }
    if rows > isize::MAX as usize
        || rows
            .checked_mul(default.len())
            .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "repeated mapping default exceeds addressable memory".into(),
        ));
    }
    Ok(Some(Array2::from_shape_fn(
        (rows, default.len()),
        |(_, column)| default[column],
    )))
}

/// Validate an owned two-row trusted range without NaN. Reversed and infinite bounds intentionally admit empty or unbounded ranges.
fn validate_trusted_range(range: Option<Array2<f64>>, name: &str) -> Result<Option<Array2<f64>>> {
    if range
        .as_ref()
        .is_some_and(|range| range.nrows() != 2 || range.iter().any(|value| value.is_nan()))
    {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be a (2, dimensions) [lower; upper] range without NaN"
        )));
    }
    Ok(range)
}

/// Validate an optional measure index: `None` keeps every column, and an empty vector is an input error.
fn validate_measure_index(index: Option<Vec<usize>>, name: &str) -> Result<Option<Vec<usize>>> {
    if index.as_ref().is_some_and(Vec::is_empty) {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be None or a nonempty index vector"
        )));
    }
    Ok(index)
}

/// Keep the columns `index` of a validated prediction, in order, or return the prediction unchanged.
/// An index at or above the prediction width is an input error that names the index field.
fn select_columns(values: Array2<f64>, index: Option<(&[usize], &str)>) -> Result<Array2<f64>> {
    let Some((index, name)) = index else {
        return Ok(values);
    };
    if index.iter().any(|&column| column >= values.ncols()) {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} selects a column outside the prediction width"
        )));
    }
    Ok(values.select(Axis(1), index))
}

/// One prepared prediction group keeps its mean rows, model evidence, and skipped-design mask together.
struct PredictionGroup<M> {
    measure: Option<Array2<f64>>,
    output: Option<M>,
    skipped: Option<Array1<bool>>,
}

/// Predict only rows admitted by a model's trusted range and restore their original row positions.
/// Return optional sample-major means, original admitted-row metadata, and a per-design skip mask.
/// Missing models use finite defaults and have no mask. All-skipped models receive a zero-row query for their output width.
/// An optional measure index (with its field name) selects the columns of the validated prediction; the
/// zero-row prediction of an all-skipped model also declares the width for this selection. Defaults are
/// never indexed: `SurrogateMapping::validate` requires the model of an index.
fn prediction_or_default<M>(
    model: &mut Option<Box<MappingPredictor<'_, M>>>,
    default: Option<&Array1<f64>>,
    trusted_range: Option<&Array2<f64>>,
    measure_index: Option<(&[usize], &str)>,
    samples: ArrayView2<'_, f64>,
) -> Result<PredictionGroup<M>> {
    let Some(model) = model else {
        return Ok(PredictionGroup {
            measure: repeat_default(default, samples.nrows(), true)?,
            output: None,
            skipped: None,
        });
    };
    let Some(range) = trusted_range else {
        let prediction = model(samples)?;
        validate_group(&prediction.values, samples.nrows(), true)?;
        return Ok(PredictionGroup {
            measure: Some(select_columns(prediction.values, measure_index)?),
            output: Some(prediction.output),
            skipped: Some(Array1::from_elem(samples.nrows(), false)),
        });
    };
    if range.ncols() != samples.ncols() {
        return Err(DesignOptError::InvalidInput(
            "a model's trusted range must have one column per design coordinate".into(),
        ));
    }
    // Applicability depends only on the input coordinates. Never attempt an unsupported prediction.
    let skipped = Array1::from_iter(samples.rows().into_iter().map(|row| {
        row.iter().enumerate().any(|(coordinate, &value)| {
            value < range[(0, coordinate)] || value > range[(1, coordinate)]
        })
    }));
    let admitted: Vec<usize> = (0..samples.nrows()).filter(|&row| !skipped[row]).collect();
    let query = samples.select(Axis(0), &admitted);
    let prediction = model(query.view())?;
    validate_group(&prediction.values, admitted.len(), true)?;
    // The zero-row prediction of an all-skipped query still declares the width for the selection.
    let selected = select_columns(prediction.values, measure_index)?;
    if samples
        .nrows()
        .checked_mul(selected.ncols())
        .and_then(|size| size.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "trusted prediction groups exceed addressable memory".into(),
        ));
    }
    let mut values = Array2::from_elem((samples.nrows(), selected.ncols()), f64::INFINITY);
    for (local, &row) in admitted.iter().enumerate() {
        values.row_mut(row).assign(&selected.row(local));
    }
    let output = if admitted.is_empty() {
        None
    } else {
        Some(prediction.output)
    };
    Ok(PredictionGroup {
        measure: Some(values),
        output,
        skipped: Some(skipped),
    })
}
