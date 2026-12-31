//! Fit local response models for concurrent subspace optimization and bilevel integrated system synthesis.
//!
//! The polynomial fits center each input at the first sample. They divide the
//! differences by their largest magnitude, then solve a least-squares problem.
//! Dependent inputs can leave the coefficients undetermined. A truncated
//! singular value decomposition selects a minimum-norm solution in the scaled basis.
//! Predictions away from the observations can still be inaccurate.
//!
//! Alternative fitters compete on separate interior samples. The smallest
//! maximum scaled response error wins. The architecture checks the proposed
//! design against the original models before claiming success.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{coordination::Session, scaled_difference};
use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, Axis, Slice};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fmt, sync::Arc};

fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

type PredictFn = dyn Fn(&Array1<f64>) -> Result<Array1<f64>> + Send + Sync;
type FitFn = dyn Fn(&Array2<f64>, &Array2<f64>) -> Result<Predictor> + Send + Sync;
type SampleFn =
    dyn Fn(&Array1<f64>, &Array1<f64>, &Array1<f64>, f64) -> Result<Array2<f64>> + Send + Sync;

/// One trained model with a fixed input width and response width.
pub struct Predictor {
    inputs: usize,
    outputs: usize,
    evaluate: Box<PredictFn>,
}

impl Predictor {
    /// Wrap a prediction callback. A constant model may take zero inputs.
    pub fn new(
        inputs: usize,
        outputs: usize,
        evaluate: impl Fn(&Array1<f64>) -> Result<Array1<f64>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            inputs,
            outputs,
            evaluate: Box::new(evaluate),
        }
    }

    /// Predict one finite response vector for one input row in training order.
    ///
    /// # Errors
    /// Returns an error for a wrong width, a nonfinite value or a model failure.
    pub fn predict(&self, inputs: &Array1<f64>) -> Result<Array1<f64>> {
        if inputs.len() != self.inputs || !inputs.iter().all(|v| v.is_finite()) {
            return Err(invalid("Expected one finite input per model column."));
        }
        let output = (self.evaluate)(inputs)?;
        if output.len() != self.outputs || !output.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "Invalid predicted response width or value.".into(),
            ));
        }
        Ok(output)
    }
}

/// A rule for fitting response columns to sample rows.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fitter {
    /// Intercept and linear terms.
    Linear,
    /// Intercept, linear terms and every pairwise product, including squares.
    #[default]
    Quadratic,
    /// Application model. A saved run retains its name but cannot restore its code.
    Custom {
        /// Stable identifier for the experiment.
        name: String,
        /// Callback that returns an independent predictor for each training set.
        #[serde(skip)]
        fit: Option<Arc<FitFn>>,
    },
}

impl fmt::Debug for Fitter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Linear => "Linear",
            Self::Quadratic => "Quadratic",
            Self::Custom { name, .. } => name,
        })
    }
}

fn basis(
    row: ArrayView1<'_, f64>,
    center: &Array1<f64>,
    spread: &Array1<f64>,
    quadratic: bool,
) -> Vec<f64> {
    let z = (&row - center) / spread;
    let mut terms = vec![1.];
    terms.extend(&z);
    if quadratic {
        for (i, &v) in z.iter().enumerate() {
            terms.extend(z.iter().skip(i).map(|w| v * w));
        }
    }
    terms
}

impl Fitter {
    pub(crate) fn validate(&self) -> Result<()> {
        if let Self::Custom { name, fit } = self
            && (name.trim().is_empty() || fit.is_none())
        {
            return Err(invalid(
                "Provide a named fitter with its callback before solving.",
            ));
        }
        Ok(())
    }

    /// Train one independent model on paired input and output rows.
    ///
    /// Each finite training matrix has the same positive row count.
    /// The output matrix has at least one column.
    ///
    /// # Errors
    /// Returns an error for incompatible inputs, an unavailable fit or a failed callback.
    pub fn fit(&self, x: &Array2<f64>, y: &Array2<f64>) -> Result<Predictor> {
        self.validate()?;
        if x.nrows() != y.nrows() || y.is_empty() || !x.iter().chain(y).all(|v| v.is_finite()) {
            return Err(invalid(
                "Expected finite paired samples with at least one response column.",
            ));
        }
        if let Self::Custom { fit, .. } = self {
            let model = fit.as_ref().ok_or_else(|| invalid("Missing fitter."))?(x, y)?;
            if model.inputs != x.ncols() || model.outputs != y.ncols() {
                return Err(invalid(
                    "Trained model dimensions differ from the training matrices.",
                ));
            }
            return Ok(model);
        }
        let quadratic = matches!(self, Self::Quadratic);
        let center = x.row(0).to_owned();
        let mut spread = Array1::<f64>::zeros(x.ncols());
        for row in x.rows() {
            for j in 0..row.len() {
                spread[j] = spread[j].max((row[j] - center[j]).abs());
            }
        }
        if spread.iter().any(|v| !v.is_finite()) {
            return Err(invalid("Input spread exceeds the supported range."));
        }
        spread.mapv_inplace(|v| if v == 0. { 1. } else { v });
        let rows: Vec<_> = x
            .rows()
            .into_iter()
            .map(|r| basis(r, &center, &spread, quadratic))
            .collect();
        let a = DMatrix::from_fn(x.nrows(), rows[0].len(), |i, j| rows[i][j]);
        let b = DMatrix::from_fn(y.nrows(), y.ncols(), |i, j| y[[i, j]]);
        let svd = a.svd(true, true);
        let threshold = svd.singular_values.max() * f64::EPSILON.sqrt();
        let coefficients = svd
            .solve(&b, threshold)
            .map_err(|e| DesignOptError::Numerical(e.into()))?;
        if !coefficients.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "Nonfinite polynomial coefficients.".into(),
            ));
        }
        Ok(Predictor::new(x.ncols(), y.ncols(), move |u| {
            let row = basis(u.view(), &center, &spread, quadratic);
            Ok(Array1::from_iter(coefficients.column_iter().map(|c| {
                row.iter().zip(c.iter()).map(|(x, b)| x * b).sum()
            })))
        }))
    }
}

/// Sample the center and bounded axial displacements. The quadratic stencil adds
/// a second axial point per coordinate and one point per pair of coordinates.
///
/// The finite center must lie in the closed bounds, which have positive width.
/// The finite positive step limits the axial displacement. At a boundary,
/// the second point lies halfway to the first point on the longer side.
///
/// # Errors
/// Returns an error for invalid inputs or an unrepresentable sample.
pub fn sample_stencil(
    center: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    step: f64,
    quadratic: bool,
) -> Result<Array2<f64>> {
    validate_box(center, lower, upper, step)?;
    let n = center.len();
    let count = 1 + n + if quadratic { n * (n + 1) / 2 } else { 0 };
    let mut samples = Array2::from_shape_fn((count, n), |(_, j)| center[j]);
    let mut next = 1 + n;
    for i in 0..n {
        let x = center[i];
        let right = upper[i] - x;
        let left = x - lower[i];
        let sign = if right >= left { 1. } else { -1. };
        let distance = right.max(left).min(step);
        let first = (x + sign * distance).clamp(lower[i], upper[i]);
        if !first.is_finite() || first == x {
            return Err(invalid("Cannot represent the first axial sample."));
        }
        samples[[i + 1, i]] = first;
        if quadratic {
            let short = right.min(left);
            let second = if short >= distance / 2. {
                x - sign * short.min(distance)
            } else {
                x + sign * (distance / 2.)
            }
            .clamp(lower[i], upper[i]);
            if !second.is_finite() || second == first || second == x {
                return Err(invalid("Cannot represent the second axial sample."));
            }
            samples[[next, i]] = second;
            next += 1;
            for j in 0..i {
                samples[[next, i]] = first;
                samples[[next, j]] = samples[[j + 1, j]];
                next += 1;
            }
        }
    }
    Ok(samples)
}

fn validate_box(
    center: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    step: f64,
) -> Result<()> {
    if lower.len() != center.len()
        || upper.len() != center.len()
        || !step.is_finite()
        || step <= 0.
        || center.iter().enumerate().any(|(i, x)| {
            !x.is_finite() || lower[i] >= upper[i] || !(lower[i]..=upper[i]).contains(x)
        })
    {
        return Err(invalid(
            "Specify a bounded finite center, free coordinates and positive finite step.",
        ));
    }
    Ok(())
}

/// Sampling rule in free design or normalized parameter coordinates.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sampler {
    /// Center and one axial sample per coordinate.
    Linear,
    /// Full quadratic stencil from [sample_stencil].
    #[default]
    Quadratic,
    /// Application sampler. Saved records retain only the name.
    Custom {
        /// Stable identifier for the experiment.
        name: String,
        /// Return distinct bounded rows, starting at the center.
        #[serde(skip)]
        sample: Option<Arc<SampleFn>>,
    },
}

impl fmt::Debug for Sampler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Linear => "Linear",
            Self::Quadratic => "Quadratic",
            Self::Custom { name, .. } => name,
        })
    }
}

/// Controls for local response models and independent validation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SurrogateOptions {
    /// Training samples. The default uses the quadratic stencil.
    pub sampler: Sampler,
    /// Ordered candidates after the primary fitter. Empty skips validation.
    pub alternatives: Vec<Fitter>,
    /// Finite nonnegative proposal error limit. None uses the coordination tolerance.
    pub prediction_tolerance: Option<f64>,
    /// Factor in (0,1) for the next radius after a prediction miss. Default 0.5.
    pub contraction: f64,
}

impl Default for SurrogateOptions {
    fn default() -> Self {
        Self {
            sampler: Sampler::default(),
            alternatives: vec![],
            prediction_tolerance: None,
            contraction: 0.5,
        }
    }
}

pub(crate) fn key(row: ArrayView1<'_, f64>) -> Vec<u64> {
    row.iter()
        .map(|&v| if v == 0. { 0 } else { v.to_bits() })
        .collect()
}

impl SurrogateOptions {
    /// Check sampler, candidates, accuracy and contraction.
    ///
    /// # Errors
    /// Returns an error for a missing callback or a control outside its domain.
    pub fn validate(&self) -> Result<()> {
        if !(self.contraction > 0. && self.contraction < 1.)
            || self
                .prediction_tolerance
                .is_some_and(|t| !t.is_finite() || t < 0.)
        {
            return Err(invalid(
                "Expected a contraction in (0,1) and finite nonnegative prediction tolerance.",
            ));
        }
        if let Sampler::Custom { name, sample } = &self.sampler
            && (name.trim().is_empty() || sample.is_none())
        {
            return Err(invalid(
                "Provide a named sampler with its callback before solving.",
            ));
        }
        for f in &self.alternatives {
            f.validate()?;
        }
        Ok(())
    }

    /// Return training and optional validation rows, then the training row count.
    ///
    /// Inputs have the domains of [sample_stencil]. With competing fitters,
    /// the trailing rows probe one third of the way from the center to each sample.
    ///
    /// # Errors
    /// Returns an error for invalid controls, repeated or unbounded training
    /// samples, or an unavailable validation set.
    pub fn samples(
        &self,
        center: &Array1<f64>,
        lower: &Array1<f64>,
        upper: &Array1<f64>,
        step: f64,
    ) -> Result<(Array2<f64>, usize)> {
        self.validate()?;
        validate_box(center, lower, upper, step)?;
        let mut rows = match &self.sampler {
            Sampler::Custom { sample, .. } => {
                sample.as_ref().ok_or_else(|| invalid("Missing sampler."))?(
                    center, lower, upper, step,
                )?
            }
            rule => sample_stencil(
                center,
                lower,
                upper,
                step,
                matches!(rule, Sampler::Quadratic),
            )?,
        };
        let count = rows.nrows();
        if count == 0 || rows.ncols() != center.len() || rows.row(0) != center.view() {
            return Err(invalid("The first sample must be the supplied center."));
        }
        let mut seen = HashSet::new();
        for row in rows.rows() {
            if row
                .iter()
                .enumerate()
                .any(|(i, x)| !x.is_finite() || !(lower[i]..=upper[i]).contains(x))
                || !seen.insert(key(row))
            {
                return Err(invalid(
                    "Samples must be finite, distinct and inside the bounds.",
                ));
            }
        }
        if !self.alternatives.is_empty() && !center.is_empty() {
            for i in 1..count {
                let probe = Array1::from_shape_fn(center.len(), |j| {
                    let x = rows[[i, j]];
                    if x == center[j] {
                        x
                    } else {
                        (x / 3. + 2. * (center[j] / 3.)).clamp(lower[j], upper[j])
                    }
                });
                if !probe.iter().all(|v| v.is_finite()) {
                    return Err(invalid("Validation samples exceed the supported range."));
                }
                if seen.insert(key(probe.view())) {
                    rows.push_row(probe.view())
                        .map_err(|e| invalid(&e.to_string()))?;
                }
            }
            if rows.nrows() == count {
                return Err(invalid("No distinct validation samples."));
            }
        }
        Ok((rows, count))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select(
        &self,
        session: &mut Session<'_>,
        d: usize,
        version: usize,
        fitter: &Fitter,
        inputs: &Array2<f64>,
        responses: &Array2<f64>,
        count: usize,
    ) -> Result<(Predictor, usize)> {
        let outputs = session.outputs(d);
        if inputs.nrows() != responses.nrows()
            || count == 0
            || count > inputs.nrows()
            || responses.ncols() != outputs.len()
        {
            return Err(invalid("Incompatible training and validation rows."));
        }
        if inputs.nrows() == count {
            return Ok((fitter.fit(inputs, responses)?, 0));
        }
        let training = |a: &Array2<f64>| a.slice_axis(Axis(0), Slice::from(..count)).to_owned();
        let x = training(inputs);
        let y = training(responses);
        let mut selected = None;
        let mut best = f64::INFINITY;
        let mut errors = vec![];
        for (i, candidate) in std::iter::once(fitter)
            .chain(&self.alternatives)
            .enumerate()
        {
            let predictor = candidate.fit(&x, &y)?;
            let mut error = 0_f64;
            for k in count..inputs.nrows() {
                let predicted = predictor.predict(&inputs.row(k).to_owned())?;
                for (j, &column) in outputs.iter().enumerate() {
                    error = error.max(
                        scaled_difference(
                            predicted[j],
                            responses[[k, j]],
                            session.p.output_scales[column],
                        )
                        .abs(),
                    );
                }
            }
            errors.push(error);
            if error < best {
                best = error;
                selected = Some((predictor, i));
            }
        }
        let (predictor, i) =
            selected.ok_or_else(|| invalid("No finite validation error. Check output scales."))?;
        let label = format!("validation:{}:{version}", session.p.disciplines[d].name());
        session.note(&format!("{label}:errors"), &errors);
        session.note(&format!("{label}:selected"), &[i as f64]);
        for k in count..inputs.nrows() {
            session.note(&format!("{label}:input"), &inputs.row(k).to_vec());
            session.note(&format!("{label}:response"), &responses.row(k).to_vec());
        }
        Ok((predictor, i))
    }
}
