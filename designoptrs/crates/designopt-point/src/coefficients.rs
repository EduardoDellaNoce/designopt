//! Recover affine and quadratic callback models with bounded physical probes.
//!
//! Each callback receives design rows and returns stable output groups. Independent validation
//! compares sampled levels and changes. Finite agreement does not prove a polynomial identity.
//!
//! Behavior: affine recovery probes the center and one positive displacement per free coordinate
//! (`n + 1` rows). Quadratic recovery adds the negative displacements and one positive probe per
//! coordinate pair (`(n + 1)(n + 2) / 2` rows). Odd differences give the linear terms, second
//! differences give the diagonal terms, and paired differences give the cross terms. A coordinate
//! with zero scale stays at its center, so its coefficients are zero and its effect enters the
//! constant.
//!
//! Theory: these probes are an interpolation, so they determine the model exactly when the callback
//! is affine or quadratic, and only approximate it otherwise. The solver uses the actual represented
//! offsets, not the nominal ones, so rounding of the probe coordinates does not bias the
//! coefficients. Products and quotients keep the binary exponent apart from the mantissa, so an
//! intermediate underflow cannot erase a representable mixed coefficient. A partial probe set
//! cannot determine the model, so a row cap below the planned rows is an input error.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{collections::BTreeMap, time::Instant};

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, Array3, ArrayView2, Axis, Slice};

use crate::programming::ProgramBounds;

/// One callback batch with its output groups and metadata. The type lives in `designopt-core`,
/// which also uses it for finite-difference callbacks. Recovery and validation require finite values.
/// Final program qualification also permits signed infinite residuals.
pub use designopt_core::FunctionEvaluation;

/// Evaluate grouped callback outputs for a nonempty batch of finite design rows.
///
/// Group count and widths must remain fixed across recovery and validation. Mutable captures are allowed.
pub trait CoefficientFunction {
    /// Return output groups with exactly `points.nrows()` rows, or a callback error.
    /// Recovery and validation require finite values; final program qualification accepts non-NaN residuals.
    fn evaluate(&mut self, points: ArrayView2<'_, f64>) -> Result<FunctionEvaluation>;
}

impl<F> CoefficientFunction for F
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<FunctionEvaluation>,
{
    /// Invoke the mutable callback with the supplied physical design rows.
    fn evaluate(&mut self, points: ArrayView2<'_, f64>) -> Result<FunctionEvaluation> {
        self(points)
    }
}

/// Select the physical probe domain, bounded callback batch size, row cap, and evidence retention.
#[derive(Clone, Debug)]
pub struct CoefficientProbeOptions {
    /// Optional physical callback bounds. Omission uses origin/unit low-level probes.
    pub bounds: Option<ProgramBounds>,
    /// Optional finite center vector. It must fit the supplied bounds.
    pub center: Option<Array1<f64>>,
    /// Optional finite nonnegative half-steps. Zero restricts that coordinate to its center.
    pub scale: Option<Array1<f64>>,
    /// Positive maximum row count per callback call, including validation calls.
    pub batch_size: usize,
    /// Retain physical points, callback groups, and per-batch metadata when true.
    pub retain_probes: bool,
    /// Optional cap on the design rows of one operation: the probe rows of one recovery, or the four designs of one validation.
    ///
    /// Let `n_free` count the coordinates with a positive scale. Affine recovery needs `n_free + 1` rows.
    /// Quadratic recovery needs `(n_free + 1) * (n_free + 2) / 2` rows. Validation needs 4 rows.
    /// The operation compares these rows with the cap after the probe geometry checks and before any callback runs.
    /// It returns `DesignOptError::InvalidInput` when they exceed the cap.
    /// `None` (default) sets no cap. `Some(0)` rejects every operation with a callback.
    /// Rows count once per operation: batching and output columns do not change the count.
    /// Fixed coordinates add no probe rows. An absent recovery callback returns before the check.
    ///
    /// A partial probe set cannot determine the interpolation equations, so the operation refuses before it
    /// evaluates any row instead of returning an incomplete model. To recover a model with fewer rows,
    /// fix coordinates with a zero scale or use the affine model.
    pub max_evaluations: Option<usize>,
}

impl Default for CoefficientProbeOptions {
    /// Use origin/unit probes unless bounds are supplied, batches of 256 rows, retained evidence, and no row cap.
    fn default() -> Self {
        Self {
            bounds: None,
            center: None,
            scale: None,
            batch_size: 256,
            retain_probes: true,
            max_evaluations: None,
        }
    }
}

/// Count actual submitted callback rows and callback calls for one route and phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoefficientEvaluationCounts {
    /// Actual design rows submitted to the callback.
    pub rows: usize,
    /// Actual callback calls. Each call contains at most the configured batch size.
    pub batches: usize,
}

/// Retain callback coordinates, grouped output values, and optional per-batch application evidence.
#[derive(Clone, Debug)]
pub struct CoefficientEvaluation {
    /// Physical design rows in evaluation order.
    pub points: Array2<f64>,
    /// One finite matrix per stable output group, in evaluation order.
    pub values: Vec<Array2<f64>>,
    /// Application metadata in callback-call order, including empty maps.
    pub batch_metadata: Vec<BTreeMap<String, String>>,
}

/// Describe probe geometry and observed callback work independently from model validation.
///
/// The geometry fields `center`, `scale`, and `bounds` hold `4 * dimension` floats: center, scale, and the two
/// bound vectors. They do not depend on `retain_probes`.
#[derive(Clone, Debug)]
pub struct CoefficientRecoveryEvidence {
    /// Physical center used for recovery.
    pub center: Array1<f64>,
    /// Requested physical half-steps. Actual represented offsets define recovered coefficients.
    pub scale: Array1<f64>,
    /// Coordinates whose positive half-step is nonzero and representable.
    pub free_coordinates: Vec<usize>,
    /// Declared probe domain. Absent probe bounds appear as negative and positive infinity in every coordinate.
    ///
    /// In evidence that an extractor returns, every probe `center ± scale` lies inside `bounds` up to rounding,
    /// so a caller can place independent designs in the same domain. Probe options with `bounds: Some(e.bounds)`,
    /// `center: Some(e.center)`, and `scale: Some(e.scale)` reproduce the same probe rows, because an explicit
    /// center and scale take precedence and infinite bounds clamp nothing. The fields are public, so evidence
    /// that a caller builds by hand carries no such guarantee.
    pub bounds: ProgramBounds,
    /// Output indices whose zero coefficients are unresolved at the center value's spacing, per group.
    /// The finite model remains available. An empty group entry means no resolution warning.
    pub unresolved_outputs: Vec<Vec<usize>>,
    /// Actual callback work during coefficient recovery only.
    pub counts: CoefficientEvaluationCounts,
    /// Optional callback samples, independent from validation evidence.
    pub evaluation: Option<CoefficientEvaluation>,
    /// Wall-clock seconds for this recovery call.
    pub elapsed_seconds: f64,
}

/// Store one recovered model per output group and shared recovery evidence.
#[derive(Clone, Debug)]
pub struct CoefficientRecovery<T> {
    /// Models in callback group order. An absent callback produces one zero-width model.
    pub models: Vec<T>,
    /// Probe geometry, observed work, and optional callback values.
    pub evidence: CoefficientRecoveryEvidence,
}

/// Store `linear * x + constant`, with one coefficient row per output column.
#[derive(Clone, Debug)]
pub struct AffineCoefficients {
    /// Finite `(output_count, variable_count)` coefficient matrix.
    pub linear: Array2<f64>,
    /// Finite constant per output column.
    pub constant: Array1<f64>,
}

impl AffineCoefficients {
    /// Evaluate finite design rows and return one finite output row per design.
    ///
    /// Reject inconsistent public coefficient fields, dimension mismatches, and arithmetic overflow.
    pub fn evaluate(&self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        evaluate_model(points, &self.linear, &self.constant, None)
    }
}

/// Store `x^T quadratic[o] x + linear[o] * x + constant[o]` for each output `o`.
#[derive(Clone, Debug)]
pub struct QuadraticCoefficients {
    /// Symmetric finite `(output_count, variable_count, variable_count)` coefficients, without a one-half factor.
    pub quadratic: Array3<f64>,
    /// Finite `(output_count, variable_count)` coefficient matrix.
    pub linear: Array2<f64>,
    /// Finite constant per output column.
    pub constant: Array1<f64>,
}

impl QuadraticCoefficients {
    /// Evaluate finite design rows and return one finite output row per design, without a one-half factor.
    ///
    /// Reject inconsistent public coefficient fields, dimension mismatches, and arithmetic overflow.
    pub fn evaluate(&self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        evaluate_model(points, &self.linear, &self.constant, Some(&self.quadratic))
    }
}

/// Retain an independent sampled consistency check, without claiming global polynomial degree.
#[derive(Clone, Debug)]
pub struct CoefficientValidationEvidence {
    /// True only when all sampled levels and constant-independent changes pass the tolerance.
    pub passed: bool,
    /// Finite nonnegative relative and absolute comparison tolerance.
    pub tolerance: f64,
    /// Largest normalized level discrepancy across all samples and groups.
    pub maximum_level_error: f64,
    /// Largest normalized change discrepancy after callback-rounding allowance.
    pub maximum_variation_error: f64,
    /// Actual callback work during validation only.
    pub counts: CoefficientEvaluationCounts,
    /// Optional independent physical points and observed values.
    pub evaluation: Option<CoefficientEvaluation>,
    /// Optional coefficient predictions at the same points and in the same group order.
    pub predictions: Option<Vec<Array2<f64>>>,
    /// Explanation of sampled agreement or mismatch, without a polynomial proof claim.
    pub message: String,
    /// Wall-clock seconds for this validation call.
    pub elapsed_seconds: f64,
}

/// Recover affine coefficients from the center and one positive physical probe per movable coordinate.
///
/// Supply a positive dimension and optional batched callback. Return original-coordinate models and probe evidence.
/// Fixed coordinates receive zero coefficients because their separate effects cannot be identified in the restricted domain.
/// For a non-affine callback, these samples define an interpolant. Call validation separately to check independent samples.
/// The recovery needs `n_free + 1` probe rows, where `n_free` counts the coordinates with a positive scale.
/// The evidence reports the resolved center, scale, free coordinates, and declared probe bounds.
/// An absent callback returns the zero-width model and this evidence without callback work and without the row-cap check.
///
/// Errors: `InvalidInput` for invalid probe geometry, including a probe offset that rounding materially changes.
/// `InvalidInput` with the text `coefficient recovery needs {required} probe rows, which exceeds max_evaluations
/// ({maximum})` when the probe rows exceed `options.max_evaluations`. The geometry errors take precedence,
/// and both errors return before any callback runs. `Evaluation` for a callback failure or a changed output schema.
/// `Numerical` for nonfinite coefficient arithmetic.
pub fn extract_affine_coefficients(
    function: Option<&mut dyn CoefficientFunction>,
    dimension: usize,
    options: &CoefficientProbeOptions,
) -> Result<CoefficientRecovery<AffineCoefficients>> {
    let started = Instant::now();
    let geometry = probe_geometry(dimension, options, &[1.0])?;
    let Some(function) = function else {
        return Ok(CoefficientRecovery {
            models: vec![AffineCoefficients {
                linear: Array2::zeros((0, dimension)),
                constant: Array1::zeros(0),
            }],
            evidence: recovery_evidence(geometry, None, vec![Vec::new()], started),
        });
    };
    // The center row and one positive row per free coordinate; check the cap before any callback.
    let free_count = geometry.free.len() as u128;
    require_row_budget(free_count + 1, options, RowOperation::Recovery)?;
    let descriptors = affine_descriptors(&geometry.free);
    let points = physical_points(&geometry, &descriptors)?;
    let evaluated = evaluate_batches(function, points.view(), options)?;
    let mut models = Vec::with_capacity(evaluated.values.len());
    let mut unresolved = Vec::with_capacity(evaluated.values.len());
    for values in &evaluated.values {
        let mut linear = Array2::zeros((values.ncols(), dimension));
        for (k, &j) in geometry.free.iter().enumerate() {
            let offset = points[(k + 1, j)] - geometry.center[j];
            for o in 0..values.ncols() {
                linear[(o, j)] =
                    scaled_product_ratio(&[values[(k + 1, o)] - values[(0, o)]], &[offset])?;
            }
        }
        let mut constant = values.row(0).to_owned();
        for o in 0..values.ncols() {
            for j in 0..dimension {
                constant[o] -= scaled_product_ratio(&[linear[(o, j)], geometry.center[j]], &[])?;
            }
        }
        finite_coefficients(linear.iter().chain(constant.iter()).copied())?;
        unresolved.push(unresolved_outputs(values, &linear, None, &geometry));
        models.push(AffineCoefficients { linear, constant });
    }
    Ok(CoefficientRecovery {
        models,
        evidence: recovery_evidence(geometry, Some(evaluated), unresolved, started),
    })
}

/// Recover symmetric quadratic, linear, and constant coefficients from bounded physical callback probes.
///
/// Supply a positive dimension and optional callback. Return one model per stable output group and recovery evidence.
/// Probe the center, both coordinate directions, and each positive coordinate pair. Fixed coordinates stay unchanged.
/// The model uses `x^T Q x`, without a one-half factor. Independent validation remains a separate optional operation.
/// The recovery needs `(n_free + 1) * (n_free + 2) / 2` probe rows, where `n_free` counts the coordinates with a
/// positive scale. The evidence reports the resolved center, scale, free coordinates, and declared probe bounds.
/// An absent callback returns the zero-width model and this evidence without callback work and without the row-cap check.
///
/// Errors: `InvalidInput` for invalid probe geometry, including a positive or negative probe offset that rounding
/// materially changes. `InvalidInput` with the text `coefficient recovery needs {required} probe rows, which exceeds
/// max_evaluations ({maximum})` when the probe rows exceed `options.max_evaluations`. The geometry errors take
/// precedence, and both errors return before any callback runs. `Evaluation` for a callback failure or a changed
/// output schema. `Numerical` for nonfinite coefficient arithmetic.
pub fn extract_quadratic_coefficients(
    function: Option<&mut dyn CoefficientFunction>,
    dimension: usize,
    options: &CoefficientProbeOptions,
) -> Result<CoefficientRecovery<QuadraticCoefficients>> {
    let started = Instant::now();
    let geometry = probe_geometry(dimension, options, &[1.0, -1.0])?;
    let Some(function) = function else {
        return Ok(CoefficientRecovery {
            models: vec![QuadraticCoefficients {
                quadratic: Array3::zeros((0, dimension, dimension)),
                linear: Array2::zeros((0, dimension)),
                constant: Array1::zeros(0),
            }],
            evidence: recovery_evidence(geometry, None, vec![Vec::new()], started),
        });
    };
    // The center row, the rows +e_j and -e_j per free coordinate, and one row per pair j < k:
    // 1 + 2n + n(n - 1)/2 = (n + 1)(n + 2)/2. The product uses u128, so it cannot overflow for any
    // dimension whose center vector fits in memory. Check the cap before any callback.
    let free_count = geometry.free.len() as u128;
    require_row_budget(
        (free_count + 1) * (free_count + 2) / 2,
        options,
        RowOperation::Recovery,
    )?;
    let mut descriptors = vec![Vec::new()];
    for &j in &geometry.free {
        descriptors.push(vec![(j, 1.0)]);
        descriptors.push(vec![(j, -1.0)]);
    }
    for (i, &first) in geometry.free.iter().enumerate() {
        for &second in &geometry.free[i + 1..] {
            descriptors.push(vec![(first, 1.0), (second, 1.0)]);
        }
    }
    let points = physical_points(&geometry, &descriptors)?;
    let evaluated = evaluate_batches(function, points.view(), options)?;
    let mut models = Vec::with_capacity(evaluated.values.len());
    let mut unresolved = Vec::with_capacity(evaluated.values.len());
    for values in &evaluated.values {
        let mut quadratic = Array3::zeros((values.ncols(), dimension, dimension));
        let mut centered_linear = Array2::zeros((values.ncols(), dimension));
        for (k, &j) in geometry.free.iter().enumerate() {
            let positive = 1 + 2 * k;
            let negative = positive + 1;
            let hp = points[(positive, j)] - geometry.center[j];
            let hm = points[(negative, j)] - geometry.center[j];
            let span = hp - hm;
            if !span.is_finite() {
                return Err(DesignOptError::Numerical(
                    "quadratic coordinate probe span overflowed".into(),
                ));
            }
            for o in 0..values.ncols() {
                let forward =
                    scaled_product_ratio(&[values[(positive, o)] - values[(0, o)]], &[hp])?;
                let backward =
                    scaled_product_ratio(&[values[(negative, o)] - values[(0, o)]], &[hm])?;
                let diagonal = scaled_product_ratio(&[forward - backward], &[span])?;
                quadratic[(o, j, j)] = diagonal;
                centered_linear[(o, j)] = forward - scaled_product_ratio(&[diagonal, hp], &[])?;
            }
        }
        let mut cursor = 1 + 2 * geometry.free.len();
        for (i, &first) in geometry.free.iter().enumerate() {
            for (k, &second) in geometry.free.iter().enumerate().skip(i + 1) {
                let hp = points[(1 + 2 * i, first)] - geometry.center[first];
                let hq = points[(1 + 2 * k, second)] - geometry.center[second];
                for o in 0..values.ncols() {
                    let mixed_difference = (values[(cursor, o)] - values[(1 + 2 * i, o)])
                        - (values[(1 + 2 * k, o)] - values[(0, o)]);
                    let cross = scaled_product_ratio(&[mixed_difference], &[2.0, hp, hq])?;
                    quadratic[(o, first, second)] = cross;
                    quadratic[(o, second, first)] = cross;
                }
                cursor += 1;
            }
        }
        let mut linear = centered_linear.clone();
        let mut constant = values.row(0).to_owned();
        for o in 0..values.ncols() {
            for j in 0..dimension {
                for k in 0..dimension {
                    linear[(o, j)] -= scaled_product_ratio(
                        &[2.0, quadratic[(o, j, k)], geometry.center[k]],
                        &[],
                    )?;
                }
                constant[o] -=
                    scaled_product_ratio(&[centered_linear[(o, j)], geometry.center[j]], &[])?;
                for k in 0..dimension {
                    constant[o] += scaled_product_ratio(
                        &[geometry.center[j], quadratic[(o, j, k)], geometry.center[k]],
                        &[],
                    )?;
                }
            }
        }
        finite_coefficients(
            quadratic
                .iter()
                .chain(linear.iter())
                .chain(constant.iter())
                .copied(),
        )?;
        unresolved.push(unresolved_outputs(
            values,
            &linear,
            Some(&quadratic),
            &geometry,
        ));
        models.push(QuadraticCoefficients {
            quadratic,
            linear,
            constant,
        });
    }
    Ok(CoefficientRecovery {
        models,
        evidence: recovery_evidence(geometry, Some(evaluated), unresolved, started),
    })
}

/// Compare affine predictions with callback levels and changes at three independent bounded sample patterns.
///
/// Supply one model per callback group, the original probe controls, and a finite nonnegative tolerance.
/// Return separate validation counts and optional values. A sampled mismatch returns `passed = false`, not solver success.
/// The validation evaluates 4 design rows: the center and three off-center patterns.
///
/// Errors: `InvalidInput` for an invalid tolerance, no models, or invalid probe geometry. `InvalidInput` with the
/// text `coefficient validation needs 4 rows, which exceeds max_evaluations ({maximum})` when
/// `options.max_evaluations` is below 4. These errors return before any callback runs, in this order.
/// `InvalidInput` for model shapes that disagree with the design dimension, also before any callback.
/// `Evaluation` for a callback failure or an output schema that differs from the models.
/// `Numerical` for nonfinite prediction or change arithmetic.
pub fn validate_affine_coefficients(
    function: &mut dyn CoefficientFunction,
    models: &[AffineCoefficients],
    options: &CoefficientProbeOptions,
    tolerance: f64,
) -> Result<CoefficientValidationEvidence> {
    let references: Vec<_> = models
        .iter()
        .map(|m| (&m.linear, &m.constant, None))
        .collect();
    validate_models(function, &references, options, tolerance)
}

/// Compare quadratic predictions with independent callback samples, using the `x^T Q x` convention.
///
/// Supply stable grouped models, original probe controls, and a finite nonnegative tolerance.
/// Return sampled evidence only. Agreement at finitely many designs cannot prove global quadratic dependence.
/// The validation evaluates 4 design rows: the center and three off-center patterns.
///
/// Errors: the same as [`validate_affine_coefficients`]. The 4 validation rows must fit `options.max_evaluations`,
/// or the function returns `InvalidInput` with the text `coefficient validation needs 4 rows, which exceeds
/// max_evaluations ({maximum})` before any callback runs.
pub fn validate_quadratic_coefficients(
    function: &mut dyn CoefficientFunction,
    models: &[QuadraticCoefficients],
    options: &CoefficientProbeOptions,
    tolerance: f64,
) -> Result<CoefficientValidationEvidence> {
    let references: Vec<_> = models
        .iter()
        .map(|m| (&m.linear, &m.constant, Some(&m.quadratic)))
        .collect();
    validate_models(function, &references, options, tolerance)
}

/// Hold validated finite physical coordinates and movable coordinate indices for internal probe construction.
struct ProbeGeometry {
    center: Array1<f64>,
    scale: Array1<f64>,
    free: Vec<usize>,
    bounds: Option<ProgramBounds>,
}

/// Resolve positive-dimensional finite geometry and reject out-of-domain or unrepresentable coordinate probes.
fn probe_geometry(
    dimension: usize,
    options: &CoefficientProbeOptions,
    factors: &[f64],
) -> Result<ProbeGeometry> {
    if dimension == 0 || options.batch_size == 0 {
        return invalid("coefficient dimension and callback batch size must be positive");
    }
    if let Some(bounds) = &options.bounds {
        bounds.validate()?;
        if bounds.lower.len() != dimension {
            return invalid("coefficient probe bounds must match the design dimension");
        }
    }
    for (name, values) in [("center", &options.center), ("scale", &options.scale)] {
        if let Some(values) = values
            && (values.len() != dimension || values.iter().any(|v| !v.is_finite()))
        {
            return invalid(&format!(
                "probe {name} must be a finite vector matching the design dimension"
            ));
        }
    }
    let mut center = Array1::zeros(dimension);
    let mut scale = Array1::ones(dimension);
    if let Some(bounds) = &options.bounds {
        for j in 0..dimension {
            let (lower, upper) = (bounds.lower[j], bounds.upper[j]);
            if lower == upper {
                center[j] = lower;
                scale[j] = 0.0;
            } else if lower.is_finite() && upper.is_finite() {
                let width = upper - lower;
                center[j] = if width.is_finite() {
                    lower + 0.5 * width
                } else {
                    0.5 * lower + 0.5 * upper
                };
            } else if lower.is_finite() {
                center[j] = lower + 1.0;
            } else if upper.is_finite() {
                center[j] = upper - 1.0;
            }
        }
    }
    if let Some(explicit) = &options.center {
        center.assign(explicit);
    }
    if options.scale.is_none()
        && let Some(bounds) = &options.bounds
    {
        for j in 0..dimension {
            // Derive the radius from the represented center. Independently rounded half-widths can leave the bounds.
            let (lower, upper) = (bounds.lower[j], bounds.upper[j]);
            scale[j] = (center[j] - lower).min(upper - center[j]);
            if scale[j] == f64::INFINITY {
                scale[j] = 1.0;
            }
            scale[j] = scale[j].min(f64::MAX - center[j]).min(center[j] + f64::MAX);
            // Round an automatic radius inward when the final coordinate additions round outward.
            while scale[j] > 0.0 && (center[j] - scale[j] < lower || center[j] + scale[j] > upper) {
                scale[j] = scale[j].next_down();
            }
            if lower != upper && scale[j] == 0.0 {
                return invalid(
                    "center lies on a bound of a movable coordinate; supply a positive scale",
                );
            }
        }
    }
    if let Some(explicit) = &options.scale {
        scale.assign(explicit);
    }
    let mut free = Vec::new();
    for j in 0..dimension {
        let (positive, negative) = (center[j] + scale[j], center[j] - scale[j]);
        if !center[j].is_finite()
            || !scale[j].is_finite()
            || scale[j] < 0.0
            || !positive.is_finite()
            || !negative.is_finite()
        {
            return invalid(
                "coefficient probe center and nonnegative scale must produce finite coordinates",
            );
        }
        if let Some(bounds) = &options.bounds {
            let magnitude = center[j].abs() + scale[j].abs();
            let allowance = 4.0 * (magnitude.next_up() - magnitude);
            if negative < bounds.lower[j] - allowance || positive > bounds.upper[j] + allowance {
                return invalid(
                    "coefficient center and scale probes must remain inside the declared bounds",
                );
            }
        }
        if scale[j] > 0.0 {
            for &factor in factors {
                let mut probe = center[j] + factor * scale[j];
                if let Some(bounds) = &options.bounds {
                    probe = probe.clamp(bounds.lower[j], bounds.upper[j]);
                }
                let realized = (probe - center[j]) / scale[j];
                let allowance = (1e-6 * factor.abs()).max(32.0 * f64::EPSILON);
                if !realized.is_finite() || (realized - factor).abs() > allowance {
                    return invalid(
                        "rounding materially changed probe spacing; increase scale or rescale coordinates",
                    );
                }
            }
            free.push(j);
        }
    }
    Ok(ProbeGeometry {
        center,
        scale,
        free,
        bounds: options.bounds.clone(),
    })
}

/// Return sparse center/positive-coordinate descriptors for an affine interpolation on the supplied coordinate indices.
fn affine_descriptors(free: &[usize]) -> Vec<Vec<(usize, f64)>> {
    let mut descriptors = vec![Vec::new()];
    descriptors.extend(free.iter().map(|&j| vec![(j, 1.0)]));
    descriptors
}

/// Expand sparse coordinate changes into finite physical design rows using validated probe geometry.
fn physical_points(
    geometry: &ProbeGeometry,
    descriptors: &[Vec<(usize, f64)>],
) -> Result<Array2<f64>> {
    let mut points = Array2::zeros((descriptors.len(), geometry.center.len()));
    for (i, changes) in descriptors.iter().enumerate() {
        points.row_mut(i).assign(&geometry.center);
        for &(j, factor) in changes {
            points[(i, j)] += factor * geometry.scale[j];
        }
        if let Some(bounds) = &geometry.bounds {
            for j in 0..geometry.center.len() {
                points[(i, j)] = points[(i, j)].clamp(bounds.lower[j], bounds.upper[j]);
            }
        }
    }
    finite_coefficients(points.iter().copied())?;
    Ok(points)
}

/// Hold all finite grouped batch outputs and observed work, plus optional retained application evidence.
struct BatchEvaluation {
    values: Vec<Array2<f64>>,
    counts: CoefficientEvaluationCounts,
    evaluation: Option<CoefficientEvaluation>,
}

/// Evaluate finite nonempty design rows in bounded batches, enforcing stable finite group schemas across every call.
fn evaluate_batches(
    function: &mut dyn CoefficientFunction,
    points: ArrayView2<'_, f64>,
    options: &CoefficientProbeOptions,
) -> Result<BatchEvaluation> {
    let mut values: Option<Vec<Array2<f64>>> = None;
    let mut metadata = Vec::new();
    let mut counts = CoefficientEvaluationCounts::default();
    for start in (0..points.nrows()).step_by(options.batch_size) {
        let end = points.nrows().min(start.saturating_add(options.batch_size));
        let batch = points.slice_axis(Axis(0), Slice::from(start..end));
        let observed = function.evaluate(batch)?;
        counts.rows += end - start;
        counts.batches += 1;
        if observed.values.is_empty() {
            return evaluation_error("coefficient callback must return at least one output group");
        }
        if observed
            .values
            .iter()
            .any(|group| group.nrows() != end - start || group.iter().any(|v| !v.is_finite()))
        {
            return evaluation_error(
                "coefficient callback groups must have one finite output row per submitted design",
            );
        }
        let collected = values.get_or_insert_with(|| {
            observed
                .values
                .iter()
                .map(|group| Array2::zeros((points.nrows(), group.ncols())))
                .collect()
        });
        if collected.len() != observed.values.len() {
            return evaluation_error(
                "coefficient callback output group count changed between batches",
            );
        }
        for (target, group) in collected.iter_mut().zip(&observed.values) {
            if target.ncols() != group.ncols() {
                return evaluation_error(
                    "coefficient callback output group width changed between batches",
                );
            }
            target
                .slice_axis_mut(Axis(0), Slice::from(start..end))
                .assign(group);
        }
        if options.retain_probes {
            metadata.push(observed.metadata);
        }
    }
    let values = values.ok_or_else(|| {
        DesignOptError::InvalidInput("coefficient samples must be nonempty".into())
    })?;
    let evaluation = options.retain_probes.then(|| CoefficientEvaluation {
        points: points.to_owned(),
        values: values.clone(),
        batch_metadata: metadata,
    });
    Ok(BatchEvaluation {
        values,
        counts,
        evaluation,
    })
}

/// Name the operation whose planned design rows a row cap checks, so the error states what needed the rows.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RowOperation {
    /// The probe rows of one affine or quadratic coefficient recovery.
    Recovery,
    /// The four designs of one sampled model validation.
    Validation,
}

/// Design rows of one model validation: the center and the three off-center patterns of `validate_models`.
pub(crate) const VALIDATION_ROWS: u128 = 4;

/// Reject an operation whose planned design rows exceed `options.max_evaluations`.
///
/// Inputs: the nonnegative number of rows that the operation evaluates once, the probe options that hold the cap,
/// and the operation kind. Output: `Ok(())` when the cap is `None` or at least `required`.
/// Errors: `InvalidInput` with `coefficient recovery needs {required} probe rows, which exceeds max_evaluations
/// ({maximum})` or `coefficient validation needs {required} rows, which exceeds max_evaluations ({maximum})`.
///
/// The callers check before they build or evaluate any row, so a rejected operation calls no callback.
/// The required rows are fixed by the inputs before any work. A partial probe set cannot define any model,
/// because every interpolation equation needs every probe row. A cap below the required rows is therefore an
/// input conflict, not a budget stop with a partial result.
pub(crate) fn require_row_budget(
    required: u128,
    options: &CoefficientProbeOptions,
    operation: RowOperation,
) -> Result<()> {
    let Some(maximum) = options.max_evaluations else {
        return Ok(());
    };
    // A usize value always fits in u128, so this widening comparison is exact.
    if required <= maximum as u128 {
        return Ok(());
    }
    let message = match operation {
        RowOperation::Recovery => format!(
            "coefficient recovery needs {required} probe rows, which exceeds max_evaluations ({maximum})"
        ),
        RowOperation::Validation => format!(
            "coefficient validation needs {required} rows, which exceeds max_evaluations ({maximum})"
        ),
    };
    Err(DesignOptError::InvalidInput(message))
}

/// Move geometry and optional evaluated samples into recovery diagnostics, retaining actual phase-local work counts.
///
/// Absent probe bounds become negative and positive infinity in every coordinate of the reported `bounds`.
fn recovery_evidence(
    geometry: ProbeGeometry,
    evaluated: Option<BatchEvaluation>,
    unresolved_outputs: Vec<Vec<usize>>,
    started: Instant,
) -> CoefficientRecoveryEvidence {
    let (counts, evaluation) = evaluated
        .map_or((CoefficientEvaluationCounts::default(), None), |v| {
            (v.counts, v.evaluation)
        });
    let dimension = geometry.center.len();
    let bounds = geometry.bounds.unwrap_or_else(|| ProgramBounds {
        lower: Array1::from_elem(dimension, f64::NEG_INFINITY),
        upper: Array1::from_elem(dimension, f64::INFINITY),
    });
    CoefficientRecoveryEvidence {
        center: geometry.center,
        scale: geometry.scale,
        free_coordinates: geometry.free,
        bounds,
        unresolved_outputs,
        counts,
        evaluation,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    }
}

/// Return unresolved zero-coefficient output indices for finite callback samples and recovered models.
/// A large constant can be exact or can hide dependence below its value spacing. Keep the model in both cases.
fn unresolved_outputs(
    values: &Array2<f64>,
    linear: &Array2<f64>,
    quadratic: Option<&Array3<f64>>,
    geometry: &ProbeGeometry,
) -> Vec<usize> {
    let scale = geometry.scale.iter().copied().fold(0.0_f64, f64::max);
    if geometry.free.is_empty() {
        return Vec::new();
    }
    (0..values.ncols())
        .filter(|&output| {
            let center = values[(0, output)].abs();
            center.next_up() - center > scale
                && linear.row(output).iter().all(|&value| value == 0.0)
                && quadratic.is_none_or(|q| q.index_axis(Axis(0), output).iter().all(|&v| v == 0.0))
        })
        .collect()
}

/// Validate finite coefficient shapes, then evaluate affine or quadratic outputs on matching finite design rows.
fn evaluate_model(
    points: ArrayView2<'_, f64>,
    linear: &Array2<f64>,
    constant: &Array1<f64>,
    quadratic: Option<&Array3<f64>>,
) -> Result<Array2<f64>> {
    if points.ncols() != linear.ncols()
        || linear.nrows() != constant.len()
        || quadratic.is_some_and(|q| q.dim() != (constant.len(), linear.ncols(), linear.ncols()))
    {
        return invalid("coefficient model shapes and design columns must agree");
    }
    finite_coefficients(
        points
            .iter()
            .chain(linear.iter())
            .chain(constant.iter())
            .copied(),
    )?;
    if let Some(q) = quadratic {
        finite_coefficients(q.iter().copied())?;
    }
    let mut predictions = Array2::zeros((points.nrows(), constant.len()));
    for i in 0..points.nrows() {
        for o in 0..constant.len() {
            let mut value = constant[o];
            for j in 0..points.ncols() {
                value += scaled_product_ratio(&[linear[(o, j)], points[(i, j)]], &[])?;
                if let Some(q) = quadratic {
                    for k in 0..points.ncols() {
                        value += scaled_product_ratio(
                            &[points[(i, j)], q[(o, j, k)], points[(i, k)]],
                            &[],
                        )?;
                    }
                }
            }
            predictions[(i, o)] = value;
        }
    }
    finite_coefficients(predictions.iter().copied())?;
    Ok(predictions)
}

/// Borrow one output-group model in the common affine/quadratic evaluation convention.
type ModelReference<'a> = (&'a Array2<f64>, &'a Array1<f64>, Option<&'a Array3<f64>>);

/// Compare finite model levels and changes with independent bounded callback samples, retaining both phase evidence and mismatches.
fn validate_models(
    function: &mut dyn CoefficientFunction,
    models: &[ModelReference<'_>],
    options: &CoefficientProbeOptions,
    tolerance: f64,
) -> Result<CoefficientValidationEvidence> {
    let started = Instant::now();
    if !tolerance.is_finite() || tolerance < 0.0 || models.is_empty() {
        return invalid("validation needs output models and a finite nonnegative tolerance");
    }
    let geometry = probe_geometry(models[0].0.ncols(), options, &[1.0])?;
    // Check the cap after the geometry and before the predictions, so a model-shape error follows it.
    require_row_budget(VALIDATION_ROWS, options, RowOperation::Validation)?;
    let n = geometry.center.len();
    let mut points = Array2::zeros((4, n));
    for j in 0..n {
        let base = if n == 1 {
            -0.73
        } else {
            -0.73 + 1.64 * j as f64 / (n - 1) as f64
        };
        for (i, factor) in [0.0, base, -0.41 * base + 0.19, 0.67 * base - 0.23]
            .into_iter()
            .enumerate()
        {
            let value = geometry.center[j] + factor * geometry.scale[j];
            points[(i, j)] = if let Some(bounds) = &options.bounds {
                value.clamp(bounds.lower[j], bounds.upper[j])
            } else {
                value
            };
        }
    }
    finite_coefficients(points.iter().copied())?;
    let predictions: Vec<_> = models
        .iter()
        .map(|&(linear, constant, quadratic)| {
            evaluate_model(points.view(), linear, constant, quadratic)
        })
        .collect::<Result<_>>()?;
    let evaluated = evaluate_batches(function, points.view(), options)?;
    if predictions.len() != evaluated.values.len()
        || predictions
            .iter()
            .zip(&evaluated.values)
            .any(|(a, b)| a.dim() != b.dim())
    {
        return evaluation_error(
            "coefficient callback output group schema changed between recovery and validation",
        );
    }
    let mut level_error = 0.0_f64;
    let mut variation_error = 0.0_f64;
    for ((actual, predicted), &(linear, _, quadratic)) in
        evaluated.values.iter().zip(&predictions).zip(models)
    {
        for o in 0..actual.ncols() {
            let maximum_change = actual
                .column(o)
                .iter()
                .map(|&value| (value - actual[(0, o)]).abs())
                .fold(1.0_f64, f64::max);
            if !maximum_change.is_finite() {
                return Err(DesignOptError::Numerical(
                    "coefficient validation changes overflowed".into(),
                ));
            }
            for i in 0..points.nrows() {
                let scale = 1.0_f64
                    .max(actual[(i, o)].abs())
                    .max(predicted[(i, o)].abs());
                let error = (actual[(i, o)] / scale - predicted[(i, o)] / scale).abs();
                level_error = level_error.max(error);
                let observed_change = actual[(i, o)] - actual[(0, o)];
                let mut model_change = 0.0;
                for j in 0..n {
                    let difference = points[(i, j)] - points[(0, j)];
                    model_change += scaled_product_ratio(&[linear[(o, j)], difference], &[])?;
                    if let Some(q) = quadratic {
                        for k in 0..n {
                            model_change += scaled_product_ratio(
                                &[difference, q[(o, j, k)], points[(i, k)]],
                                &[],
                            )? + scaled_product_ratio(
                                &[
                                    points[(0, j)],
                                    q[(o, j, k)],
                                    points[(i, k)] - points[(0, k)],
                                ],
                                &[],
                            )?;
                        }
                    }
                }
                let rounding = 2.0 * f64::EPSILON * actual[(i, o)].abs().max(actual[(0, o)].abs());
                let difference = (observed_change - model_change).abs();
                if !observed_change.is_finite()
                    || !model_change.is_finite()
                    || !difference.is_finite()
                {
                    return Err(DesignOptError::Numerical(
                        "coefficient validation changes overflowed".into(),
                    ));
                }
                variation_error =
                    variation_error.max((difference - rounding).max(0.0) / maximum_change);
            }
        }
    }
    let passed = level_error <= tolerance && variation_error <= tolerance;
    Ok(CoefficientValidationEvidence {
        passed, tolerance,
        maximum_level_error: level_error,
        maximum_variation_error: variation_error,
        counts: evaluated.counts,
        evaluation: evaluated.evaluation,
        predictions: options.retain_probes.then_some(predictions),
        message: if passed {
            "Independent finite samples agree; sampled agreement does not prove global polynomial degree."
        } else {
            "Independent callback samples disagree with the requested polynomial model."
        }.into(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Multiply finite numerator factors and divide by finite nonzero denominator factors using binary scaling.
///
/// Return a finite value without avoidable intermediate overflow or underflow. Zero numerator factors return zero.
/// Separate normalized mantissas from powers of two, then restore the combined exponent only after all factors.
/// A nonzero result that overflows or rounds to zero returns a numerical error instead of silently dropping a term.
fn scaled_product_ratio(numerators: &[f64], denominators: &[f64]) -> Result<f64> {
    if numerators
        .iter()
        .chain(denominators)
        .any(|v| !v.is_finite())
        || denominators.contains(&0.0)
    {
        return Err(DesignOptError::Numerical(
            "coefficient product or quotient has invalid finite factors".into(),
        ));
    }
    if numerators.contains(&0.0) {
        return Ok(0.0);
    }
    let mut mantissa = 1.0_f64;
    let mut exponent = 0_i32;
    for &value in numerators {
        let (factor, power) = normalized_binary_parts(value);
        mantissa *= factor;
        exponent += power;
        if mantissa.abs() >= 2.0 {
            mantissa *= 0.5;
            exponent += 1;
        }
    }
    for &value in denominators {
        let (factor, power) = normalized_binary_parts(value);
        mantissa /= factor;
        exponent -= power;
        if mantissa.abs() < 1.0 {
            mantissa *= 2.0;
            exponent -= 1;
        }
    }
    if !(-1075..=1023).contains(&exponent) {
        return Err(DesignOptError::Numerical(
            "nonzero coefficient product or quotient is outside the representable range".into(),
        ));
    }
    let result = if exponent >= -1022 {
        mantissa * f64::from_bits(((exponent + 1023) as u64) << 52)
    } else {
        // The first multiplication is an exact normal exponent shift. Only the final step rounds to a subnormal.
        (mantissa * f64::MIN_POSITIVE) * f64::from_bits(((exponent + 1022 + 1023) as u64) << 52)
    };
    if !result.is_finite() || result == 0.0 {
        return Err(DesignOptError::Numerical(
            "nonzero coefficient product or quotient could not be retained as a finite value"
                .into(),
        ));
    }
    Ok(result)
}

/// Split a finite nonzero float into signed mantissa with magnitude in `[1,2)` and its binary exponent.
///
/// Subnormal inputs first receive an exact power-of-two shift. No input bits are discarded by that normalization.
fn normalized_binary_parts(value: f64) -> (f64, i32) {
    let subnormal = value.abs() < f64::MIN_POSITIVE;
    let normalized = if subnormal {
        value * 18014398509481984.0
    } else {
        value
    };
    let bits = normalized.to_bits();
    let mantissa = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1023_u64 << 52));
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023 - if subnormal { 54 } else { 0 };
    (mantissa, exponent)
}

/// Require finite arithmetic values, returning a numerical error when recovery or prediction overflows.
fn finite_coefficients(values: impl Iterator<Item = f64>) -> Result<()> {
    if values.into_iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "coefficient arithmetic produced a nonfinite value".into(),
        ));
    }
    Ok(())
}

/// Return a typed input-domain error with the supplied explanation for any expected output type.
fn invalid<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}

/// Return a typed callback-contract error with the supplied explanation for any expected output type.
fn evaluation_error<T>(message: &str) -> Result<T> {
    Err(DesignOptError::Evaluation(message.into()))
}
