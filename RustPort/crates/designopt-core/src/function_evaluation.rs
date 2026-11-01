//! Numerical callbacks retain one input design per output row under vectorized or per-row calling conventions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{ArrayD, ArrayView2, ArrayViewD, IxDyn};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result};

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
    let values = match mode {
        SampleEvaluationMode::Vectorized => {
            normalize_vectorized(function(samples.into_dyn())?, samples.nrows())?
        }
        SampleEvaluationMode::PerRow => {
            if samples.nrows() == 0 {
                let shape = declared.as_ref().ok_or_else(|| {
                    DesignOptError::InvalidInput(
                        "empty per-row evaluation requires a declared output shape".into(),
                    )
                })?;
                let mut complete = vec![0];
                complete.extend(shape);
                return Ok(ArrayD::zeros(IxDyn(&complete)));
            }
            let mut shape: Option<Vec<usize>> = None;
            let mut flattened = Vec::new();
            for sample in samples.rows() {
                let output = function(sample.into_dyn())?;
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
                if shape.as_ref().is_some_and(|expected| expected != &actual)
                    || declared
                        .as_ref()
                        .is_some_and(|expected| expected != &actual)
                {
                    return Err(DesignOptError::Evaluation("per-row function output dimensions must match every row and the declared output shape".into()));
                }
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
    if values.iter().any(|value| !value.is_finite())
        || declared
            .as_ref()
            .is_some_and(|expected| &values.shape()[1..] != expected.as_slice())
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
