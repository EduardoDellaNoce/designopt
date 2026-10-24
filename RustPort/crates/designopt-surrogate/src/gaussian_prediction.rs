//! Bounded prediction panels for the built-in squared-exponential Gaussian process.
//!
//! Cross covariance has one query per row and one training observation per column.
//! Its column-major storage holds each training row's query values contiguously.
//! A blocked forward solve updates these query values with native matrix products.
//! The posterior projection is `||L^-1 k||^2`, where `L L^T` is the fitted covariance.
//! This identity removes the backward solve required by `k^T (L L^T)^-1 k`.
//! A whole-call range check admits reciprocal multiplication for ordinary contiguous coordinates.
//! Other layouts and coordinate ranges retain guarded direct differences and the original stable kernel.
//! Each call uses one distance mode and one padded block shape. No Gram expansion or retry runs.
//!
//! These calculations change floating-point reduction order. Guards reject sensitive cases.
//! Returning `None` requests checked scalar conditioning, including its original variance errors.
//! The caller admits only unit signal variance. Other amplitudes require a separate sensitivity derivation.
//! Profiling changes beta and alpha, not posterior algebra. Actual alpha norms and trend additions remain checked.

use super::{GaussianFit, GaussianKernel, kernel_value, scaled_difference};
use crate::{Prediction, UncertaintyKind};
use nalgebra::{DMatrix, DMatrixView, Dyn};
use ndarray::{Array2, ArrayView1, ArrayView2};

/// Maximum training pivots solved together before one trailing matrix update.
pub(super) const TRAINING_PANEL_ROWS: usize = 32;

/// Row-major finite coordinates and cached reciprocal scales inside the checked ordinary numerical domain.
/// Borrowed coordinate storage lasts for one prediction call. Only reciprocal scales require an allocation.
pub(super) struct OrdinaryDirect<'a> {
    training: &'a [f64],
    queries: &'a [f64],
    reciprocal_scales: Vec<f64>,
    dimensions: usize,
}

/// Covariance-roundoff bounds in fitted response units, before solving or response rescaling.
/// Each query has an upper Euclidean norm for its kernel column and its kernel perturbation.
pub(super) struct CovarianceRoundoff {
    pub(super) kernel_norms: Vec<f64>,
    pub(super) error_norms: Vec<f64>,
}

/// Fitted lower-factor norm and solve-roundoff bounds for a checked positive covariance scale.
struct FactorSensitivity {
    lower_norm: f64,
    inverse_factor_bound: f64,
    gamma: f64,
    solve_error_factor: f64,
}

/// Try finite built-in predictions from fitted coordinates and already evaluated trend means.
/// Return `None` for fewer than 16 queries, callbacks, unsupported kernels, numerical risk, or invalid final predictions.
/// Inputs have aligned finite rows and positive fitted scales, as checked by the public predictor.
/// `original_contiguous` reports the query layout before the public predictor copies and transforms it.
/// Output means and deviations have query rows and response columns, with the requested uncertainty kind.
/// One reused covariance/solve array uses at most 512 KiB, except for a single larger training column.
/// A reciprocal-scale cache adds one value per fitted input coordinate.
pub(super) fn try_predict(
    fit: &GaussianFit,
    queries: ArrayView2<'_, f64>,
    trend_means: &Array2<f64>,
    kind: UncertaintyKind,
    original_contiguous: bool,
) -> Option<Prediction> {
    if queries.nrows() < 16
        || fit.callbacks.covariance.is_some()
        || fit.callbacks.trend.is_some()
        || fit.options.kernel != GaussianKernel::SquaredExponential
        || queries.ncols() > 64
        || fit.noise <= 0.0
    {
        return None;
    }
    let training_rows = fit.scaled_samples.nrows();
    let dimensions = queries.ncols();
    // This is a sensitivity guard, not a proof of the final prediction error.
    // Noise limits amplification of covariance roundoff in a positive-definite kernel.
    // Very small noise or large systems use the original conditioning calculation.
    let variance_guard =
        (32.0 * f64::EPSILON) * training_rows as f64 * (dimensions as f64 + training_rows as f64)
            / fit.noise;
    if !variance_guard.is_finite() || variance_guard > 1e-3 {
        return None;
    }
    let lower = fit.factor.l_dirty();
    let diagonal_floor = (128.0 * f64::EPSILON) * training_rows as f64 * (1.0 + fit.noise);
    for row in 0..training_rows {
        let diagonal = lower[(row, row)];
        if !diagonal.is_finite() || diagonal <= 0.0 || diagonal * diagonal <= diagonal_floor {
            return None;
        }
    }
    let sensitivity = factor_sensitivity(fit)?;
    // Unit signal uses original response units, with no response transformation.
    // This absolute variance budget is also bounded by any budget scaled by max(1, max(abs(y))) squared.
    // It therefore protects zero and tiny responses without relying on a fitted response deviation.
    let variance_budget = (2048.0 * f64::EPSILON) * training_rows as f64;
    let norm_inflation =
        (1.0 + relative_roundoff(2.0 * training_rows as f64 + 4.0)?) * (1.0 + 8.0 * f64::EPSILON);
    let alpha_norms: Vec<f64> = fit
        .alpha
        .column_iter()
        .map(|column| {
            column
                .iter()
                .fold(0.0_f64, |norm, value| norm.hypot(*value))
                * norm_inflation
        })
        .collect();
    if alpha_norms.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let ordinary = prepare_ordinary(fit, queries, original_contiguous);
    try_predict_blocks(
        fit,
        queries,
        trend_means,
        kind,
        &sensitivity,
        &alpha_norms,
        variance_guard,
        variance_budget,
        ordinary.as_ref(),
    )
}

/// Try one uniform distance mode on all finite query rows, using the checked fit and unchanged admission budgets.
/// `ordinary` selects checked reciprocal multiplication. `None` keeps guarded division and stable-distance fallbacks.
/// Return complete means and deviations, or `None`. No partial result escapes a rejected attempt.
#[expect(
    clippy::too_many_arguments,
    reason = "keep the separately checked fit, roundoff bounds, and distance mode explicit"
)]
fn try_predict_blocks(
    fit: &GaussianFit,
    queries: ArrayView2<'_, f64>,
    trend_means: &Array2<f64>,
    kind: UncertaintyKind,
    sensitivity: &FactorSensitivity,
    alpha_norms: &[f64],
    variance_guard: f64,
    variance_budget: f64,
    ordinary: Option<&OrdinaryDirect<'_>>,
) -> Option<Prediction> {
    let training_rows = fit.scaled_samples.nrows();
    let outputs = fit.y_scale.len();
    let mean_budget = (1024.0 * f64::EPSILON) * training_rows as f64;
    let product_roundoff = relative_roundoff(2.0 * training_rows as f64 + 4.0)?;
    // Retain a conservative publication margin. The response transform is now exactly mean zero and scale one.
    let response_roundoff = relative_roundoff(8.0 * training_rows as f64 + 16.0)?;
    let lower = fit.factor.l_dirty();
    let mut means = trend_means.clone();
    let mut deviations = Array2::zeros(means.dim());
    let mut variance_intervals = vec![(0.0, 0.0); queries.nrows()];
    let block_rows = (65_536 / training_rows).clamp(1, 64).min(queries.nrows());
    for start in (0..queries.nrows()).step_by(block_rows) {
        let rows = block_rows.min(queries.nrows() - start);
        // Pad the last block by repeating its final query. Keep one matrix shape within a call.
        // Identical rows then use the same matrix reduction path across block boundaries.
        let (cross, _, kernel_roundoff) =
            cross_covariance(fit, queries, start, block_rows, ordinary);
        let correction = &cross * &fit.alpha;
        let mut forward = cross;
        forward_solve(lower, &mut forward);
        let projections = query_projections(&forward);
        for row in 0..rows {
            let projection = projections[row];
            let latent_variance = 1.0 - projection;
            // Do not clip an approximate negative or nearly degenerate variance.
            // The scalar predictor owns the existing variance check and roundoff policy.
            if !latent_variance.is_finite()
                || latent_variance <= variance_guard.max(1e-10)
                || projection < 0.0
            {
                return None;
            }
            let projection_error = projection_error_bound(
                projection,
                kernel_roundoff.kernel_norms[row],
                kernel_roundoff.error_norms[row],
                sensitivity,
            );
            let publication_error = (16.0 * f64::EPSILON)
                * (1.0
                    + latent_variance
                    + if kind == UncertaintyKind::Response {
                        fit.noise
                    } else {
                        0.0
                    });
            if !projection_error.is_finite()
                || projection_error + publication_error > variance_budget
            {
                return None;
            }
            let variance = latent_variance
                + if kind == UncertaintyKind::Response {
                    fit.noise
                } else {
                    0.0
                };
            variance_intervals[start + row] = (variance, projection_error + publication_error);
            for output in 0..outputs {
                let trend = means[[start + row, output]];
                let residual_mean = correction[(row, output)];
                let normalized_mean = trend + residual_mean;
                // The Cauchy-Schwarz inequality bounds each weighted kernel error by the two vector norms.
                // Include both matrix-product reductions, both trend additions, and response publication.
                let covariance_error = kernel_roundoff.error_norms[row] * alpha_norms[output];
                let product_error = 2.0
                    * product_roundoff
                    * (kernel_roundoff.kernel_norms[row] + kernel_roundoff.error_norms[row])
                    * alpha_norms[output];
                let correction_error = covariance_error + product_error;
                let addition_error =
                    (4.0 * f64::EPSILON) * (trend.abs() + residual_mean.abs() + correction_error);
                let publication_error = (16.0 * f64::EPSILON)
                    * (1.0 + normalized_mean.abs() + correction_error + addition_error);
                let mean_roundoff = (correction_error + addition_error + publication_error)
                    * (1.0 + response_roundoff)
                    + f64::MIN_POSITIVE;
                if !normalized_mean.is_finite()
                    || !mean_roundoff.is_finite()
                    || mean_roundoff > mean_budget
                {
                    return None;
                }
                means[[start + row, output]] =
                    normalized_mean * fit.y_scale[output] + fit.y_mean[output];
                let deviation = variance.sqrt() * fit.y_scale[output];
                if !deviation.is_finite() || deviation < f64::MIN_POSITIVE {
                    return None;
                }
                deviations[[start + row, output]] = deviation;
            }
        }
    }
    if !uncertainty_order_is_separated(queries, &variance_intervals, &means, &deviations) {
        return None;
    }
    // Invalid rescaling returns to the original path, which retains its error text and priority.
    Prediction::new(means, Some(deviations), Some(kind)).ok()
}

/// Establish the original uncertainty ordering for every pair of distinct finite query rows.
/// Inputs contain each computed variance and its nonnegative error radius in normalized response units.
/// Adjacent disjoint intervals establish the complete sorted order. Identical queries must also have bit-identical computed variances and outputs.
/// Means and deviations are finite published arrays, with one row per query and one column per output.
/// Return `false` for overlapping distinct-row intervals. The caller then uses the original predictor.
fn uncertainty_order_is_separated(
    queries: ArrayView2<'_, f64>,
    intervals: &[(f64, f64)],
    means: &Array2<f64>,
    deviations: &Array2<f64>,
) -> bool {
    let mut order: Vec<usize> = (0..intervals.len()).collect();
    order.sort_by(|&left, &right| intervals[left].0.total_cmp(&intervals[right].0));
    for pair in order.windows(2) {
        let (left, right) = (pair[0], pair[1]);
        if queries
            .row(left)
            .iter()
            .zip(queries.row(right))
            .all(|(&a, &b)| a == b)
        {
            if intervals[left].0.to_bits() != intervals[right].0.to_bits()
                || !means
                    .row(left)
                    .iter()
                    .zip(means.row(right))
                    .all(|(&a, &b)| a.to_bits() == b.to_bits())
                || !deviations
                    .row(left)
                    .iter()
                    .zip(deviations.row(right))
                    .all(|(&a, &b)| a.to_bits() == b.to_bits())
            {
                return false;
            }
            continue;
        }
        let (left_variance, left_error) = intervals[left];
        let (right_variance, right_error) = intervals[right];
        let comparison_roundoff = (8.0 * f64::EPSILON) * (1.0 + right_variance.abs());
        if right_variance - left_variance <= left_error + right_error + comparison_roundoff {
            return false;
        }
    }
    true
}

/// Return the standard relative rounding bound for a nonnegative finite operation count.
/// The bound is `count * epsilon / (1 - count * epsilon)`. Return `None` when it cannot remain small.
fn relative_roundoff(count: f64) -> Option<f64> {
    let product = count * f64::EPSILON;
    if !product.is_finite() || product < 0.0 || product >= 0.25 {
        return None;
    }
    Some(product / (1.0 - product))
}

/// Bound factor amplification for a unit squared-exponential covariance with positive observation noise.
/// A matrix norm bounds vector amplification. The smallest eigenvalue is its least positive covariance scale.
/// Noise bounds this eigenvalue before kernel and Cholesky roundoff. Subtract conservative bounds for both errors.
/// Return `None` when that lower bound loses half the noise margin, or the solve bound is not small.
fn factor_sensitivity(fit: &GaussianFit) -> Option<FactorSensitivity> {
    let lower = fit.factor.l_dirty();
    let count = lower.nrows();
    let gamma = relative_roundoff(count as f64 + 4.0)?;
    let sum_gamma = relative_roundoff(count as f64 * (count as f64 + 1.0) / 2.0 + 4.0)?;
    let factor_gamma = relative_roundoff(8.0 * (count as f64 + 1.0))?;
    let mut row_sums = vec![0.0_f64; count];
    let mut maximum_column_sum = 0.0_f64;
    let mut squared_sum = 0.0_f64;
    for column in 0..count {
        let mut column_sum = 0.0;
        for (offset, &value) in lower.as_slice()[column * count + column..(column + 1) * count]
            .iter()
            .enumerate()
        {
            column_sum += value.abs();
            row_sums[column + offset] += value.abs();
            squared_sum += value * value;
        }
        maximum_column_sum = maximum_column_sum.max(column_sum);
    }
    let maximum_row_sum = row_sums.into_iter().fold(0.0_f64, f64::max);
    if !squared_sum.is_finite() || !maximum_column_sum.is_finite() || !maximum_row_sum.is_finite() {
        return None;
    }
    // Both bounds apply to the matrix of absolute factor entries.
    // Use the smaller of the Frobenius bound and sqrt(one-norm times infinity-norm).
    let frobenius_bound = (squared_sum / (1.0 - sum_gamma)).sqrt();
    let row_column_bound =
        (maximum_row_sum / (1.0 - gamma)).sqrt() * (maximum_column_sum / (1.0 - gamma)).sqrt();
    let lower_norm = frobenius_bound.min(row_column_bound) * (1.0 + 8.0 * f64::EPSILON);
    let kernel_fit_error =
        (64.0 * (fit.scaled_samples.ncols() as f64 + 2.0)) * f64::EPSILON * count as f64;
    let fit_error = kernel_fit_error + factor_gamma * lower_norm * lower_norm;
    let eigenvalue_floor = (fit.noise - fit_error) * (1.0 - 8.0 * f64::EPSILON);
    if !eigenvalue_floor.is_finite() || eigenvalue_floor < 0.5 * fit.noise {
        return None;
    }
    let inverse_factor_bound = eigenvalue_floor.sqrt().recip() * (1.0 + 8.0 * f64::EPSILON);
    let solve_error_factor = gamma * lower_norm * inverse_factor_bound;
    if !solve_error_factor.is_finite() || solve_error_factor >= 1e-3 {
        return None;
    }
    Some(FactorSensitivity {
        lower_norm,
        inverse_factor_bound,
        gamma,
        solve_error_factor,
    })
}

/// Bound a query's projection difference from the original two-solve calculation in normalized variance units.
/// Inputs are a finite nonnegative computed projection, kernel norms, kernel-error norms, and checked factor sensitivity.
/// Propagate the kernel perturbation through `L^-1`, then include both forward solves, the original backward solve, and reductions.
/// A nonfinite return requests the original predictor. This bound never depends on observed response values.
fn projection_error_bound(
    projection: f64,
    kernel_norm: f64,
    kernel_error_norm: f64,
    sensitivity: &FactorSensitivity,
) -> f64 {
    let gamma = sensitivity.gamma;
    let rho = sensitivity.solve_error_factor;
    let fast_norm = (projection / (1.0 - gamma)).sqrt();
    let true_fast_norm = (1.0 + rho) * fast_norm;
    let perturbation_norm = kernel_error_norm * sensitivity.inverse_factor_bound;
    let original_forward_norm = (true_fast_norm + perturbation_norm) / (1.0 - rho);
    let original_full_solve_norm =
        original_forward_norm * sensitivity.inverse_factor_bound / (1.0 - rho);
    let fast_error = (2.0 * rho + rho * rho + gamma) * fast_norm * fast_norm;
    let covariance_error = (2.0 * true_fast_norm + perturbation_norm) * perturbation_norm;
    let original_forward_error =
        (2.0 * rho + rho * rho) * original_forward_norm * original_forward_norm;
    let original_backward_error =
        2.0 * gamma * sensitivity.lower_norm * original_forward_norm * original_full_solve_norm;
    let original_dot_error = gamma * (kernel_norm + kernel_error_norm) * original_full_solve_norm;
    (fast_error
        + covariance_error
        + original_forward_error
        + original_backward_error
        + original_dot_error)
        * (1.0 + 64.0 * f64::EPSILON)
        + f64::MIN_POSITIVE
}

/// Admit contiguous coordinates and cache reciprocal scales for one complete finite prediction call.
/// Coordinates must be zero or have absolute magnitude in `[2^-256, 2^256]`. Scales must lie in `[2^-128, 2^128]`.
/// Nonzero coordinate differences are at least `2^-308`. Scaled squares lie between `2^-872` and `2^770`.
/// At most 64 coordinates keep their sum below `2^776`. These bounds avoid overflow and subnormal squared terms.
/// Return `None` for an original strided query view, nonstandard stored layouts, or any value outside this domain.
pub(super) fn prepare_ordinary<'a>(
    fit: &'a GaussianFit,
    queries: ArrayView2<'a, f64>,
    original_contiguous: bool,
) -> Option<OrdinaryDirect<'a>> {
    if !original_contiguous || queries.ncols() == 0 || queries.ncols() > 64 {
        return None;
    }
    let training = fit.scaled_samples.as_slice()?;
    let query_values = queries.to_slice()?;
    let coordinate_floor = 2.0_f64.powi(-256);
    let coordinate_ceiling = 2.0_f64.powi(256);
    let scale_floor = 2.0_f64.powi(-128);
    let scale_ceiling = 2.0_f64.powi(128);
    for &value in training.iter().chain(query_values.iter()) {
        let magnitude = value.abs();
        if value != 0.0 && !(coordinate_floor..=coordinate_ceiling).contains(&magnitude) {
            return None;
        }
    }
    if !fit
        .length_scales
        .iter()
        .all(|&scale| (scale_floor..=scale_ceiling).contains(&scale))
    {
        return None;
    }
    let reciprocal_scales = fit
        .length_scales
        .iter()
        .map(|&scale| scale.recip())
        .collect();
    Some(OrdinaryDirect {
        training,
        queries: query_values,
        reciprocal_scales,
        dimensions: queries.ncols(),
    })
}

/// Build direct covariance and per-query covariance-roundoff norms for a finite padded query block.
/// `ordinary` permits branch-free reciprocal multiplication after the whole-call domain check.
/// Otherwise retain guarded direct differences, including stable-kernel fallback for extreme arithmetic.
/// The unchanged absolute entry envelope `(16 d + 32) epsilon` also includes reciprocal rounding.
/// Under the usual relative-rounding and numerical-library assumptions, the domain check keeps squared-distance terms normal.
/// The exponential sensitivity bound `max(t exp(-t)) = 1/e` converts relative distance error to absolute covariance error.
pub(super) fn cross_covariance(
    fit: &GaussianFit,
    queries: ArrayView2<'_, f64>,
    start: usize,
    rows: usize,
    ordinary: Option<&OrdinaryDirect<'_>>,
) -> (DMatrix<f64>, usize, CovarianceRoundoff) {
    let direct_roundoff = (16.0 * queries.ncols() as f64 + 32.0) * f64::EPSILON;
    let norm_gamma = 2.0 * (fit.scaled_samples.nrows() as f64 + 4.0) * f64::EPSILON;
    let norm_inflation = (1.0 - norm_gamma).sqrt().recip() * (1.0 + 8.0 * f64::EPSILON);
    let values = if let Some(ordinary) = ordinary {
        DMatrix::from_fn(rows, fit.scaled_samples.nrows(), |row, training| {
            let query = (start + row).min(queries.nrows() - 1);
            let dimensions = ordinary.dimensions;
            let left = &ordinary.training[training * dimensions..(training + 1) * dimensions];
            let right = &ordinary.queries[query * dimensions..(query + 1) * dimensions];
            let mut squared_distance = 0.0;
            for ((&left_value, &right_value), &reciprocal) in
                left.iter().zip(right).zip(&ordinary.reciprocal_scales)
            {
                let difference = (left_value - right_value) * reciprocal;
                squared_distance += difference * difference;
            }
            (-0.5 * squared_distance).exp()
        })
    } else {
        DMatrix::from_fn(rows, fit.scaled_samples.nrows(), |row, training| {
            squared_exponential(
                fit.scaled_samples.row(training),
                queries.row((start + row).min(queries.nrows() - 1)),
                fit.length_scales.view(),
            )
        })
    };
    let kernel_norms = query_projections(&values)
        .into_iter()
        .map(|norm| norm.sqrt() * norm_inflation)
        .collect();
    let error_norm = direct_roundoff * (fit.scaled_samples.nrows() as f64).sqrt() * norm_inflation;
    (
        values,
        rows * fit.scaled_samples.nrows(),
        CovarianceRoundoff {
            kernel_norms,
            error_norms: vec![error_norm; rows],
        },
    )
}

/// Evaluate unit squared-exponential covariance for finite aligned coordinates and positive scales.
/// Sum squared coordinate differences directly. This avoids one stable hypotenuse evaluation per coordinate.
/// Keep subtraction before division, so close large coordinates do not cancel after separate scaling.
/// Overflow and underflow risks use the original stable Euclidean-distance kernel.
fn squared_exponential(
    left: ArrayView1<'_, f64>,
    right: ArrayView1<'_, f64>,
    scales: ArrayView1<'_, f64>,
) -> f64 {
    let mut squared_distance = 0.0;
    for ((&left_value, &right_value), &scale) in left.iter().zip(right.iter()).zip(scales.iter()) {
        let difference = scaled_difference(left_value, right_value, scale);
        let squared = difference * difference;
        if !squared.is_finite() || (difference != 0.0 && squared < f64::MIN_POSITIVE) {
            return kernel_value(GaussianKernel::SquaredExponential, left, right, scales, 1.0);
        }
        squared_distance += squared;
    }
    if !squared_distance.is_finite() {
        return kernel_value(GaussianKernel::SquaredExponential, left, right, scales, 1.0);
    }
    (-0.5 * squared_distance).exp()
}

/// Replace nonempty query-by-training covariance by its forward solve against an aligned finite positive lower Cholesky factor.
/// The matrix storage represents training-by-query right-hand sides in row-major order.
/// Solve at most 32 pivots by forward substitution. Then update trailing rows with a dense matrix product.
/// Matrix products change the reduction order while retaining the same triangular system.
/// Only the lower triangle is read. Nonfinite arithmetic is detected by the caller's projection guard.
pub(super) fn forward_solve(lower: &DMatrix<f64>, values: &mut DMatrix<f64>) {
    let queries = values.nrows();
    let training_rows = values.ncols();
    for start in (0..training_rows).step_by(TRAINING_PANEL_ROWS) {
        let end = (start + TRAINING_PANEL_ROWS).min(training_rows);
        let panel_storage = &mut values.as_mut_slice()[start * queries..end * queries];
        for pivot in start..end {
            let (_, remaining) = panel_storage.split_at_mut((pivot - start) * queries);
            let (pivot_values, tail) = remaining.split_at_mut(queries);
            let diagonal = lower[(pivot, pivot)];
            for value in pivot_values.iter_mut() {
                *value /= diagonal;
            }
            for (offset, row) in tail.chunks_exact_mut(queries).enumerate() {
                let coefficient = lower[(pivot + 1 + offset, pivot)];
                for (target, source) in row.iter_mut().zip(pivot_values.iter()) {
                    *target += -coefficient * *source;
                }
            }
        }
        if end < training_rows {
            // View L[end.., start..end]^T without allocating a transposed factor panel.
            // Disjoint query-matrix views make the solved panel and trailing output safe to borrow together.
            let factor_transpose = DMatrixView::<f64, Dyn, Dyn>::from_slice_with_strides(
                &lower.as_slice()[start * training_rows + end..],
                end - start,
                training_rows - end,
                training_rows,
                1,
            );
            let (solved_panel, mut trailing) = values.columns_range_pair_mut(start..end, end..);
            trailing.gemm(-1.0, &solved_panel, &factor_transpose, 1.0);
        }
    }
}

/// Sum forward-solve squares for each query. Input columns correspond to training rows.
/// Return one nonnegative projection per query. The caller handles overflow and near-unit projections.
pub(super) fn query_projections(forward: &DMatrix<f64>) -> Vec<f64> {
    let mut projections = vec![0.0; forward.nrows()];
    for column in forward.column_iter() {
        for (projection, value) in projections.iter_mut().zip(column.iter()) {
            *projection += value * value;
        }
    }
    projections
}
