//! Numerical callbacks retain one input design per output row under vectorized or per-row calling conventions.
//!
//! A callback can also return its output groups together with application metadata in one
//! [`FunctionEvaluation`], which the finite-difference stencils and the coefficient recovery keep per call.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use ndarray::{Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, IxDyn};
use serde::{Deserialize, Serialize};

use crate::parallel::{WorkerCount, try_map_ordered};
use crate::{DesignOptError, Result};

/// Own the output groups of one callback call, with optional textual application metadata.
///
/// A [`StencilFunction`](crate::StencilFunction) or a
/// [`StencilEvaluationAdapter`](crate::StencilEvaluationAdapter) returns this record from
/// `evaluate_with_metadata`. The stencil derivatives then keep `metadata` once per call in
/// `StencilDerivativeResult::batch_metadata`. The coefficient recovery of `designopt-point` also
/// takes this record from its callbacks and keeps the metadata per batch.
#[derive(Clone, Debug)]
pub struct FunctionEvaluation {
    /// Output groups, each shaped `(submitted_rows, group_width)`. Zero-width groups are valid.
    /// Each consumer states its value domain: the stencil derivatives and the coefficient recovery
    /// require finite values; the final program qualification of `designopt-point` also permits
    /// signed infinite residuals.
    pub values: Vec<Array2<f64>>,
    /// Application-supplied evidence of this call. Numerical code does not interpret these entries.
    /// An empty map means that the call supplied no metadata.
    pub metadata: BTreeMap<String, String>,
}

impl FunctionEvaluation {
    /// Wrap one output matrix as a single group, with no application metadata.
    pub fn single(values: Array2<f64>) -> Self {
        Self {
            values: vec![values],
            metadata: BTreeMap::new(),
        }
    }
}

/// Whether a mutable callback receives the complete sample matrix or one design vector at a time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SampleEvaluationMode {
    /// Call once with a two-dimensional sample-major matrix, including for an empty batch.
    #[default]
    Vectorized,
    /// Call separately with each one-dimensional design vector. Empty batches require a declared output shape.
    PerRow,
}

/// Evaluate finite design rows using a mutable real-array callback and validate sample-major finite outputs.
///
/// `Vectorized` passes the complete two-dimensional input once. `PerRow` passes each one-dimensional row separately.
/// Optional `output_shape` declares trailing output dimensions. An empty shape declares one scalar output column.
/// Without per-row evaluations, the declared shape is required to determine an empty batch's output width.
/// A vectorized scalar is valid only for one input row. A vector for one row becomes a row; otherwise it becomes a column.
/// Higher-dimensional vectorized outputs must have one leading entry per sample. Per-row output shapes must remain identical.
/// Return a finite array with its first axis paired with input rows and retain all trailing output axes.
/// Declared dimensions and their nonzero-axis product must fit ndarray's signed address domain, including for empty batches.
///
/// The adapter changes only how callbacks receive samples and how scalar or vector outputs acquire a sample axis.
/// It does not parallelize calls or require `Send`, `Sync`, or a static lifetime.
/// `evaluate_samples_per_row` is the per-row form for a thread-safe model on several threads.
/// Invalid inputs return configuration errors; nonfinite or mismatched responses return evaluation errors.
/// Callback failures propagate unchanged, so model errors do not become numerical rejection signals.
pub fn evaluate_samples<F>(
    function: &mut F,
    samples: ArrayView2<'_, f64>,
    mode: SampleEvaluationMode,
    output_shape: Option<&[usize]>,
) -> Result<ArrayD<f64>>
where
    F: for<'a> FnMut(ArrayViewD<'a, f64>) -> Result<ArrayD<f64>>,
{
    let declared = declared_output_shape(samples, output_shape)?;
    let values = match mode {
        SampleEvaluationMode::Vectorized => {
            normalize_vectorized(function(samples.into_dyn())?, samples.nrows())?
        }
        SampleEvaluationMode::PerRow => {
            if samples.nrows() == 0 {
                return empty_per_row_output(declared.as_deref());
            }
            let mut shape: Option<Vec<usize>> = None;
            let mut flattened = Vec::new();
            for sample in samples.rows() {
                let output = function(sample.into_dyn())?;
                // The first row compares with the declared shape. Later rows compare with the
                // first row's shape, which equals the declared shape when one is declared.
                let actual = checked_row_output(&output, shape.as_deref().or(declared.as_deref()))?;
                if shape.is_none() {
                    checked_output_shape(samples.nrows(), &actual)?;
                    shape = Some(actual);
                }
                flattened.extend(output.iter().copied());
            }
            let mut complete = vec![samples.nrows()];
            complete.extend(shape.unwrap_or_default());
            ArrayD::from_shape_vec(IxDyn(&complete), flattened)
                .map_err(|error| DesignOptError::Numerical(error.to_string()))?
        }
    };
    checked_final_values(values, declared.as_deref())
}

/// Evaluate finite design rows with a thread-safe per-row model, on up to `workers` threads.
///
/// Inputs: `function`, a model that receives one one-dimensional design row per call; `samples`,
/// one design per row; `output_shape`, the optional declared trailing output dimensions; and
/// `workers`, the largest number of threads (`WorkerCount::ONE` gives the serial loop).
/// Output: the array of `evaluate_samples` in `PerRow` mode, with one leading entry per sample.
/// The input checks, the output checks, and their errors are those of `evaluate_samples`.
///
/// Behavior: the first row runs on the calling thread and fixes the trailing output shape. The
/// other rows then run on the worker threads. Each row output is checked for finite values and
/// for the fixed shape. The outputs are stored in row order. The error of the lowest failing row
/// is returned, which is the error of the serial loop.
///
/// Theory: a call for one row does not depend on the calls for other rows when the model is
/// pure, that is, when its value depends only on its input. Then every value and every error is
/// the same for any worker count. The bound `Fn + Sync` lets the threads share the model, but the
/// model can still hold shared state, such as a call counter. Such a model observes its calls in
/// another order, and after a failing row it can observe calls for later rows, whose outputs are
/// dropped. Use `evaluate_samples` for a stateful `FnMut` model or a model that must run on the
/// calling thread, such as a Python or host callback.
pub fn evaluate_samples_per_row<F>(
    function: &F,
    samples: ArrayView2<'_, f64>,
    output_shape: Option<&[usize]>,
    workers: WorkerCount,
) -> Result<ArrayD<f64>>
where
    F: for<'a> Fn(ArrayViewD<'a, f64>) -> Result<ArrayD<f64>> + Sync,
{
    let declared = declared_output_shape(samples, output_shape)?;
    if samples.nrows() == 0 {
        return empty_per_row_output(declared.as_deref());
    }
    // The first row fixes the trailing shape that every other row must match.
    let first = function(samples.row(0).into_dyn())?;
    let shape = checked_row_output(&first, declared.as_deref())?;
    checked_output_shape(samples.nrows(), &shape)?;
    // Each other row calls the model with its own design and checks its own output against the
    // fixed shape, so the rows are independent.
    let evaluate_row = |_: usize, sample: &ArrayView1<'_, f64>| -> Result<ArrayD<f64>> {
        let output = function(sample.view().into_dyn())?;
        checked_row_output(&output, Some(&shape))?;
        Ok(output)
    };
    let others: Vec<ArrayView1<'_, f64>> = samples.rows().into_iter().skip(1).collect();
    let outputs = try_map_ordered(workers, &others, evaluate_row)?;
    let mut flattened = Vec::with_capacity(first.len() * samples.nrows());
    for output in std::iter::once(&first).chain(&outputs) {
        flattened.extend(output.iter().copied());
    }
    let mut complete = vec![samples.nrows()];
    complete.extend(&shape);
    let values = ArrayD::from_shape_vec(IxDyn(&complete), flattened)
        .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
    checked_final_values(values, declared.as_deref())
}

/// Check finite samples and return the declared trailing output shape, if any.
///
/// Inputs: the sample matrix and the optional declared shape. An empty declared shape means one
/// scalar column, `[1]`. Output: the declared shape, or an input error for a nonfinite sample or
/// a shape outside the addressable domain.
fn declared_output_shape(
    samples: ArrayView2<'_, f64>,
    output_shape: Option<&[usize]>,
) -> Result<Option<Vec<usize>>> {
    if samples.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "function samples must contain finite real design values".into(),
        ));
    }
    let declared = output_shape.map(|shape| {
        if shape.is_empty() {
            vec![1]
        } else {
            shape.to_vec()
        }
    });
    if let Some(shape) = &declared {
        checked_output_shape(samples.nrows(), shape)?;
    }
    Ok(declared)
}

/// Return the empty output of a per-row evaluation without rows.
///
/// Input: the declared trailing shape. Output: a zero-row array with that shape, or an input
/// error when no shape is declared, because no call can reveal the output width.
fn empty_per_row_output(declared: Option<&[usize]>) -> Result<ArrayD<f64>> {
    let shape = declared.ok_or_else(|| {
        DesignOptError::InvalidInput(
            "empty per-row evaluation requires a declared output shape".into(),
        )
    })?;
    let mut complete = vec![0];
    complete.extend(shape);
    Ok(ArrayD::zeros(IxDyn(&complete)))
}

/// Check the output of one per-row call and return its trailing shape: `[1]` for a scalar.
///
/// Inputs: the row output and the expected trailing shape, when known. Output: the shape, or an
/// evaluation error for a nonfinite value or for a shape that differs from the expected one.
#[inline]
fn checked_row_output(output: &ArrayD<f64>, expected: Option<&[usize]>) -> Result<Vec<usize>> {
    if output.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "per-row function outputs must be finite".into(),
        ));
    }
    let actual = if output.ndim() == 0 {
        vec![1]
    } else {
        output.shape().to_vec()
    };
    if expected.is_some_and(|expected| expected != actual.as_slice()) {
        return Err(DesignOptError::Evaluation(
            "per-row function output dimensions must match every row and the declared output shape"
                .into(),
        ));
    }
    Ok(actual)
}

/// Return the assembled values after the final finite and declared-shape checks.
fn checked_final_values(values: ArrayD<f64>, declared: Option<&[usize]>) -> Result<ArrayD<f64>> {
    if values.iter().any(|value| !value.is_finite())
        || declared.is_some_and(|expected| &values.shape()[1..] != expected)
    {
        return Err(DesignOptError::Evaluation(
            "function outputs must be finite and match the declared trailing output dimensions"
                .into(),
        ));
    }
    Ok(values)
}

/// Give a scalar or vector response its sample axis and validate the leading dimension of higher-order outputs.
fn normalize_vectorized(values: ArrayD<f64>, rows: usize) -> Result<ArrayD<f64>> {
    let shape = match values.ndim() {
        0 if rows == 1 => vec![1, 1],
        0 => {
            return Err(DesignOptError::Evaluation(
                "a scalar function response requires exactly one input sample".into(),
            ));
        }
        1 if rows == 1 => vec![1, values.len()],
        1 if values.len() == rows => vec![rows, 1],
        1 => {
            return Err(DesignOptError::Evaluation(
                "a function response vector must contain one value per input sample".into(),
            ));
        }
        _ if values.shape()[0] == rows => return Ok(values),
        _ => {
            return Err(DesignOptError::Evaluation(
                "function response sample count does not match input rows".into(),
            ));
        }
    };
    checked_output_shape(rows, &shape[1..])?;
    ArrayD::from_shape_vec(IxDyn(&shape), values.iter().copied().collect())
        .map_err(|error| DesignOptError::Numerical(error.to_string()))
}

/// Reject a declared sample-major output shape that exceeds ndarray's addressable axis or element domain.
fn checked_output_shape(rows: usize, trailing: &[usize]) -> Result<()> {
    if rows > isize::MAX as usize
        || trailing.iter().any(|axis| *axis > isize::MAX as usize)
        || trailing
            .iter()
            .try_fold(rows.max(1), |size, axis| size.checked_mul((*axis).max(1)))
            .is_none_or(|size| size > isize::MAX as usize)
        || trailing
            .iter()
            .try_fold(rows, |size, axis| size.checked_mul(*axis))
            .and_then(|size| size.checked_mul(std::mem::size_of::<f64>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "declared function output shape exceeds addressable memory".into(),
        ));
    }
    Ok(())
}
