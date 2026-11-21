//! Radial basis interpolation and smoothing with optional polynomial tails.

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

/// A scalar radial basis. The input is coordinate distance times the positive shape parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadialBasis {
    Gaussian,
    InverseMultiquadric,
    Multiquadric,
    Linear,
    Cubic,
    ThinPlateSpline,
}

/// Polynomial tail appended to radial basis coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadialTail {
    None,
    Constant,
    Linear,
}

/// Explicit radial interpolation controls. Thin-plate and cubic kernels require a linear tail.
#[derive(Debug, Clone)]
pub struct RadialBasisOptions {
    pub basis: RadialBasis,
    pub tail: RadialTail,
    pub shape: f64,
    /// Nonnegative diagonal smoothing. Zero requests interpolation and requires a nonsingular system.
    pub smoothing: f64,
    pub standardize: bool,
}

impl Default for RadialBasisOptions {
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

/// Fit evidence for a radial interpolation system.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RadialBasisFitDiagnostics {
    pub accepted_rows: usize,
    pub discarded_rows: usize,
    pub system_rank: usize,
    pub system_size: usize,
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

/// Multi-output radial basis model. Predictions have no probabilistic uncertainty.
/// The augmented equations enforce polynomial side conditions and reproduce the selected tail exactly.
#[derive(Debug, Clone, Default)]
pub struct RadialBasisSurrogate {
    pub options: RadialBasisOptions,
    data: Option<TrainingData>,
    fitted: Option<RadialFit>,
    pub diagnostics: Option<RadialBasisFitDiagnostics>,
}

impl RadialBasisSurrogate {
    /// Construct an unfitted radial model. Validate kernel and smoothing controls at fitting.
    pub fn new(options: RadialBasisOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }
}

impl PredictionModel for RadialBasisSurrogate {
    /// Evaluate weighted radial distances and the fitted polynomial tail for finite query rows.
    /// Large query batches are evaluated in row blocks of `PREDICTION_BLOCK_ROWS`, so the query-to-center
    /// matrix stays small. Every row keeps its value, because each row uses only its own distances.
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
    /// Fit an unweighted radial interpolation or smoothing model.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit radial smoothing with diagonal penalty `smoothing / relative_weight`.
    /// Zero-weight observations are omitted from the radial system but remain in the retained data.
    /// This is weighted radial smoothing, not kernel ridge regression with an interchangeable parameter scale.
    ///
    /// The `(n+p)`-square system is solved by singular value decomposition (SVD), which also gives its numerical
    /// rank; a rank below `n+p` is an error. A Gaussian or inverse multiquadric basis without a tail gives a
    /// symmetric positive-definite system. It first tries a checked Cholesky solve, which is accepted only when a
    /// checked-inverse certificate proves that the SVD would report full rank. The system rank and every error stay
    /// as with the SVD; the coefficients differ by rounding. In a release measurement, well-conditioned systems
    /// (200 to 800 Gaussian centers in five to eight variables) fit 5 to 7 times faster. Ill-conditioned systems,
    /// such as dense Gaussian centers in two variables, use the SVD after one extra Cholesky factorization (about 13
    /// percent more time at 100 centers). A system that passes the pivot screen but fails the certificate also pays the inverse.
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
