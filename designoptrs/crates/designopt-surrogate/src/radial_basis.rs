//! Radial basis function interpolation and smoothing: [`RadialBasisSurrogate`].

use crate::gaussian_process::{location_scale, transform};
use crate::kernel_ridge::{checked_cholesky_solve, direct_squared_distance, stable_distance};
use crate::linalg::{PREDICTION_BLOCK_ROWS, array, dense, least_squares, predict_in_blocks};
use crate::protocol::{unfitted, validate_query};
use crate::regression::linear_features;
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::time::Instant;

/// Radial basis function `phi(r)` of the scaled distance `r = shape * ||x - c||` from a center `c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadialBasis {
    /// `exp(-r^2)`. Positive definite.
    Gaussian,
    /// `1 / sqrt(1 + r^2)`. Positive definite.
    InverseMultiquadric,
    /// `-sqrt(1 + r^2)`.
    Multiquadric,
    /// `-r`.
    Linear,
    /// `r^3`. Needs [`RadialTail::Linear`].
    Cubic,
    /// `r^2 ln(r)`, with value 0 at `r = 0`. Needs [`RadialTail::Linear`].
    ThinPlateSpline,
}

/// Polynomial tail added to the radial terms of [`RadialBasisSurrogate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadialTail {
    /// No tail.
    None,
    /// A constant term.
    Constant,
    /// A constant and one linear term per design variable.
    Linear,
}

/// Options of [`RadialBasisSurrogate`].
#[derive(Debug, Clone)]
pub struct RadialBasisOptions {
    /// Radial basis function. Default: [`RadialBasis::Gaussian`].
    pub basis: RadialBasis,
    /// Polynomial tail. Default: [`RadialTail::None`]. The cubic and thin-plate bases need
    /// [`RadialTail::Linear`].
    pub tail: RadialTail,
    /// Shape parameter that multiplies every distance, finite and positive. Default: `1.0`.
    /// A larger value gives narrower basis functions.
    pub shape: f64,
    /// Diagonal smoothing `s`, finite and nonnegative. Default: `0.0`, which interpolates the data.
    ///
    /// A positive value adds `s / w_i` to diagonal entry `i`, with the observation weight `w_i` divided by the
    /// largest weight, so the fit no longer passes through every response. Smoothing also makes a system with
    /// repeated centers nonsingular.
    pub smoothing: f64,
    /// Scale each design column to zero mean and unit population standard deviation, over the rows with a
    /// positive weight, before the fit. Default: `true`. A constant column keeps unit scale.
    pub standardize: bool,
}

impl Default for RadialBasisOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            basis: RadialBasis::Gaussian,
            tail: RadialTail::None,
            shape: 1.0,
            smoothing: 0.0,
            standardize: true,
        }
    }
}

/// Diagnostics of a [`RadialBasisSurrogate`] fit.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RadialBasisFitDiagnostics {
    /// Rows with finite values, including rows with zero weight.
    pub accepted_rows: usize,
    /// Rows dropped because they held a nonfinite value.
    pub discarded_rows: usize,
    /// Numerical rank of the system. A successful fit has full rank, equal to `system_size`.
    pub system_rank: usize,
    /// Size `n + p` of the square system, for `n` centers and `p` tail terms.
    pub system_size: usize,
    /// Wall-clock time of the fit, in seconds.
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone)]
struct RadialFit {
    options: RadialBasisOptions,
    centers: Array2<f64>,
    x_mean: Array1<f64>,
    x_scale: Array1<f64>,
    coefficients: Array2<f64>,
    tail_coefficients: Array2<f64>,
}

/// Radial basis function surrogate: `f(x) = sum_i c_i phi(shape ||x - x_i||) + tail(x)`.
///
/// Each training row with a positive weight is a center `x_i`. The coefficients solve the square system
/// `[Phi + D, P; P^T, 0] [c; d] = [y; 0]`, with the radial matrix `Phi`, the tail features `P`, and the diagonal
/// smoothing `D`. The side conditions `P^T c = 0` make the fit reproduce a polynomial of the tail exactly.
/// Without smoothing, the fit interpolates the responses. All response columns share one system. The model
/// predicts a mean only.
///
/// The reference solve is a singular value decomposition (SVD), whose numerical rank must be full. A Gaussian or
/// inverse multiquadric basis without a tail gives a symmetric positive definite system; then a Cholesky solve
/// replaces the SVD when a certificate proves that the SVD would report full rank. The two solves differ only by
/// rounding.
#[derive(Debug, Clone, Default)]
pub struct RadialBasisSurrogate {
    /// Options of the next fit.
    pub options: RadialBasisOptions,
    data: Option<TrainingData>,
    fitted: Option<RadialFit>,
    /// Diagnostics of the last successful fit. `None` before the first fit.
    pub diagnostics: Option<RadialBasisFitDiagnostics>,
}

impl RadialBasisSurrogate {
    /// Create an unfitted model. The fit validates the options.
    pub fn new(options: RadialBasisOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }
}

impl PredictionModel for RadialBasisSurrogate {
    /// Predict the mean at finite query rows. The standard deviation is `None`.
    ///
    /// Large query batches run in row blocks, so the query-to-center matrix stays small. A row gets the same value
    /// alone or in a batch.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] before the first fit or for an invalid query.
    /// [`DesignOptError::Numerical`] if a radial value or a prediction is not finite.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fit.centers.ncols())?;
        let x = transform(samples, &fit.x_mean, &fit.x_scale)?;
        let mean = predict_in_blocks(
            x.view(),
            fit.coefficients.ncols(),
            PREDICTION_BLOCK_ROWS,
            |rows| {
                let kernel = radial_matrix(rows, fit.centers.view(), &fit.options)?;
                let tail = tail_features(rows, fit.options.tail);
                Ok(kernel.dot(&fit.coefficients) + tail.dot(&fit.tail_coefficients))
            },
        )?;
        Prediction::new(mean, None, None)
    }
}

impl TrainableModel for RadialBasisSurrogate {
    /// Fit without weights. See [`TrainableModel::fit_weighted`].
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit with optional observation weights, which only scale the smoothing: entry `i` gains `smoothing / w_i`.
    ///
    /// Rows with a nonfinite value are dropped. Rows with zero weight are not centers, but they stay in the
    /// training data. With zero smoothing, the weights have no effect on the centers that remain. A failed fit
    /// leaves the model unchanged.
    ///
    /// The certified Cholesky solve of a Gaussian or inverse multiquadric basis without a tail is faster for
    /// well-conditioned systems: 5 to 7 times for 200 to 800 Gaussian centers in five to eight variables, in a
    /// release measurement. An ill-conditioned system uses the SVD after one extra factorization, about 13 percent
    /// more time at 100 centers.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if `shape` is not finite and positive, `smoothing` is negative or not
    /// finite, a cubic or thin-plate basis has no linear tail, or the data or weights are invalid.
    /// [`DesignOptError::Numerical`] if a radial value is not finite or the system rank is below its size.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let start = Instant::now();
        if !self.options.shape.is_finite()
            || self.options.shape <= 0.0
            || !self.options.smoothing.is_finite()
            || self.options.smoothing < 0.0
        {
            return Err(DesignOptError::InvalidInput(
                "radial shape must be positive and smoothing nonnegative, both finite".into(),
            ));
        }
        if matches!(
            self.options.basis,
            RadialBasis::Cubic | RadialBasis::ThinPlateSpline
        ) && self.options.tail != RadialTail::Linear
        {
            return Err(DesignOptError::InvalidInput(
                "cubic and thin-plate radial kernels require a linear polynomial tail".into(),
            ));
        }
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let active: Vec<usize> = (0..data.samples.nrows())
            .filter(|&i| data.sample_weights.as_ref().is_none_or(|w| w[i] > 0.0))
            .collect();
        let active_x = data.samples.select(ndarray::Axis(0), &active);
        let active_y = data.measures.select(ndarray::Axis(0), &active);
        let (x_mean, x_scale) = location_scale(active_x.view(), self.options.standardize)?;
        let centers = transform(active_x.view(), &x_mean, &x_scale)?;
        let kernel = radial_training_matrix(centers.view(), &self.options)?;
        let tail = tail_features(centers.view(), self.options.tail);
        let n = centers.nrows();
        let p = tail.ncols();
        let mut a = DMatrix::zeros(n + p, n + p);
        a.view_mut((0, 0), (n, n)).copy_from(&dense(kernel.view()));
        a.view_mut((0, n), (n, p)).copy_from(&dense(tail.view()));
        a.view_mut((n, 0), (p, n))
            .copy_from(&dense(tail.view()).transpose());
        let maximum_weight = data
            .sample_weights
            .as_ref()
            .map_or(1.0, |w| w.iter().copied().fold(0.0_f64, f64::max));
        for i in 0..n {
            let weight = data
                .sample_weights
                .as_ref()
                .map_or(1.0, |w| w[active[i]] / maximum_weight);
            a[(i, i)] += self.options.smoothing / weight;
        }
        let mut b = DMatrix::zeros(n + p, active_y.ncols());
        b.view_mut((0, 0), (n, active_y.ncols()))
            .copy_from(&dense(active_y.view()));
        // Gaussian and inverse multiquadric bases are positive definite, so without a tail the system is
        // symmetric positive definite. A checked Cholesky solve replaces the SVD only when its certificate
        // proves that the SVD would report full rank. Every other system, and every uncertain one, uses the SVD.
        let certified = if p == 0
            && matches!(
                self.options.basis,
                RadialBasis::Gaussian | RadialBasis::InverseMultiquadric
            ) {
            checked_cholesky_solve(&a, &b)
        } else {
            None
        };
        let (coefficients, rank) = match certified {
            Some(coefficients) => (coefficients, n),
            None => least_squares(&a, &b, None)?,
        };
        if rank != n + p {
            return Err(DesignOptError::Numerical(format!(
                "radial basis system is singular (rank {rank}, size {}); remove repeated centers, revise the tail, or add smoothing",
                n + p
            )));
        }
        self.diagnostics = Some(RadialBasisFitDiagnostics {
            accepted_rows: data.samples.nrows(),
            discarded_rows: data.discarded_rows,
            system_rank: rank,
            system_size: n + p,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        });
        self.fitted = Some(RadialFit {
            options: self.options.clone(),
            centers,
            x_mean,
            x_scale,
            coefficients: array(&coefficients.rows(0, n).into_owned()),
            tail_coefficients: array(&coefficients.rows(n, p).into_owned()),
        });
        self.data = Some(data);
        Ok(())
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }
}

impl SurrogateModel for RadialBasisSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Return the Euclidean distance of two finite rows of equal width.
///
/// The distance is the square root of a direct sum of squared differences when every difference is zero or in
/// `[2^-500, 2^500]` ([`direct_squared_distance`]). Then every square is a normal float, and the sum has a relative
/// rounding error of order width times machine epsilon. Otherwise the scaled `hypot` fold ([`stable_distance`]) keeps
/// relative accuracy for subnormal and huge differences. The result is the same for `(a, b)` and `(b, a)`.
fn radial_distance(left: ArrayView1<'_, f64>, right: ArrayView1<'_, f64>) -> f64 {
    match direct_squared_distance(left, right) {
        Some(squared) => squared.sqrt(),
        None => stable_distance(left, right),
    }
}

/// Evaluate the radial basis at the scaled distance `r = shape * distance`. The value can overflow.
fn radial_value(r: f64, basis: RadialBasis) -> f64 {
    match basis {
        RadialBasis::Gaussian => (-r * r).exp(),
        RadialBasis::InverseMultiquadric => 1.0 / 1.0_f64.hypot(r),
        RadialBasis::Multiquadric => -1.0_f64.hypot(r),
        RadialBasis::Linear => -r,
        RadialBasis::Cubic => r * r * r,
        RadialBasis::ThinPlateSpline => {
            if r == 0.0 {
                0.0
            } else {
                r * r * r.ln()
            }
        }
    }
}

/// Return the radial matrix, or a numerical error when an entry overflows.
fn finite_radial(matrix: Array2<f64>) -> Result<Array2<f64>> {
    if !matrix.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "radial basis values are not finite".into(),
        ));
    }
    Ok(matrix)
}

/// Build the query-to-center radial matrix of finite rows, checking for unsupported arithmetic overflow.
fn radial_matrix(
    x: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    options: &RadialBasisOptions,
) -> Result<Array2<f64>> {
    finite_radial(Array2::from_shape_fn(
        (x.nrows(), centers.nrows()),
        |(i, k)| {
            radial_value(
                radial_distance(x.row(i), centers.row(k)) * options.shape,
                options.basis,
            )
        },
    ))
}

/// Build the center-to-center radial matrix of the training system.
///
/// The distance is exactly symmetric in its two rows, so the function computes the entries with `k <= i` and copies
/// each one to `(k, i)`. This halves the distance evaluations, and the matrix is exactly symmetric.
fn radial_training_matrix(
    centers: ArrayView2<'_, f64>,
    options: &RadialBasisOptions,
) -> Result<Array2<f64>> {
    let count = centers.nrows();
    let mut matrix = Array2::zeros((count, count));
    for i in 0..count {
        for k in 0..=i {
            let value = radial_value(
                radial_distance(centers.row(i), centers.row(k)) * options.shape,
                options.basis,
            );
            matrix[[i, k]] = value;
            matrix[[k, i]] = value;
        }
    }
    finite_radial(matrix)
}

/// Evaluate an empty, constant, or affine polynomial tail.
fn tail_features(x: ArrayView2<'_, f64>, tail: RadialTail) -> Array2<f64> {
    match tail {
        RadialTail::None => Array2::zeros((x.nrows(), 0)),
        RadialTail::Constant => Array2::ones((x.nrows(), 1)),
        RadialTail::Linear => linear_features(x, true),
    }
}
