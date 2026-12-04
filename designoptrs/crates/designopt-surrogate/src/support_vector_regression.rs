//! Epsilon-insensitive support-vector regression (SVR) solved by sequential minimal optimization (SMO).

use crate::dual_certificate::{DualPoint, Verdict, certify, compensated_product};
use crate::gaussian_process::{location_scale, transform};
use crate::kernel_ridge::self_kernel_matrix;
use crate::protocol::{unfitted, validate_query};
use crate::{
    Prediction, PredictionModel, RegressionKernel, SurrogateModel, TrainableModel, TrainingData,
    kernel_matrix,
};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Settings of [`SupportVectorSurrogate`].
#[derive(Debug, Clone)]
pub struct SupportVectorRegressionOptions {
    /// Kernel family. Default: [`RegressionKernel::RadialBasis`].
    /// [`RegressionKernel::Sigmoid`] is an input error, because it can make the dual nonconvex.
    pub kernel: RegressionKernel,
    /// Penalty `C` of residuals outside the epsilon band, positive and finite. Default: `1`.
    /// A larger value fits the training rows more closely; a smaller value gives a smoother model.
    pub c: f64,
    /// Half-width of the epsilon band, in response units, finite and nonnegative. Default: `0.1`.
    /// Residuals inside the band cost nothing.
    pub epsilon: f64,
    /// Kernel coefficient, positive and finite. Default: `None`, the scikit-learn `gamma="scale"` rule:
    /// one over the number of coordinates times the population variance of all design entries after the optional
    /// standardization, or 1 when that variance is zero.
    pub gamma: Option<f64>,
    /// Degree of the polynomial kernel, at most `i32::MAX`. Default: `3`. Other kernels ignore it.
    pub degree: u32,
    /// Additive constant of the polynomial kernel, finite and nonnegative. Default: `0`.
    /// Other kernels ignore it.
    pub coefficient: f64,
    /// Center and scale each coordinate by its population mean and standard deviation before the kernel.
    /// A constant coordinate keeps unit scale. Default: `true`.
    pub standardize: bool,
    /// Largest number of two-variable updates per output, positive. Default: `10_000_000`, the LIBSVM limit.
    pub maximum_iterations: usize,
    /// Largest accepted maximal violating pair gap of the dual, in response units, positive and finite.
    /// Default: `1e-6`, tighter than the LIBSVM and scikit-learn `eps` of `1e-3`.
    /// Tradeoff: a looser value stops sooner but leaves a larger dual objective. On 54 random problems,
    /// `1e-5` left up to `1.6e-8` more than `1e-6`, and `1e-3` up to `3e-4` more.
    pub tolerance: f64,
    /// Keep an unconverged solve and report it with `converged: false`. Default: `false`, which returns a
    /// numerical error instead.
    pub allow_nonconvergence: bool,
    /// Keep the maximal violating pair gap of every iteration in
    /// [`SupportVectorRegressionDiagnostics::violation_history`]. Default: `false`.
    pub retain_history: bool,
}

impl Default for SupportVectorRegressionOptions {
    fn default() -> Self {
        Self {
            kernel: RegressionKernel::RadialBasis,
            c: 1.0,
            epsilon: 0.1,
            gamma: None,
            degree: 3,
            coefficient: 0.0,
            standardize: true,
            maximum_iterations: 10_000_000,
            tolerance: 1e-6,
            allow_nonconvergence: false,
            retain_history: false,
        }
    }
}

/// Evidence from the dual solve of one output of [`SupportVectorSurrogate`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct SupportVectorRegressionDiagnostics {
    /// True when the convergence certificate holds: a feasible point near the final variables has a maximal
    /// violating pair gap within the tolerance. See [`SupportVectorSurrogate`] for the certificate.
    pub converged: bool,
    /// Two-variable updates made.
    pub iterations: usize,
    /// Final maximal violating pair gap, from the gradient recomputed from the final variables.
    /// Zero means that no feasible pair of the stored variables can decrease the dual objective.
    pub maximum_violation: f64,
    /// Final value of the minimized dual objective `0.5 b'Kb - y'b + epsilon * sum(|b|)`, with `b = alpha - alpha*`.
    pub dual_objective: f64,
    /// Size of the equality residual `|sum(alpha - alpha*)|` of the final dual variables. The constraint requires
    /// zero, so a nonzero value is roundoff from the variable updates. The exact sum is rounded once: zero means
    /// exactly zero. The stored coefficients `b = alpha - alpha*` round once more each when both variables of a
    /// sample are nonzero.
    pub equality_residual: f64,
    /// Samples with a nonzero dual coefficient.
    pub support_vectors: usize,
    /// Maximal violating pair gap before each update, after each feasibility repair, and at the end.
    /// `None` unless [`SupportVectorRegressionOptions::retain_history`] is set.
    pub violation_history: Option<Vec<f64>>,
}

#[derive(Debug, Clone)]
struct SupportVectorFit {
    options: SupportVectorRegressionOptions,
    centers: Array2<f64>,
    mean: Array1<f64>,
    scale: Array1<f64>,
    gamma: f64,
    coefficients: Array2<f64>,
    intercept: Array1<f64>,
}

/// Multi-output epsilon-insensitive support-vector regression.
///
/// Each output solves its own convex dual with the same kernel and coordinate standardization.
/// The model predicts means only; its prediction has no uncertainty.
///
/// # Theory
///
/// The model is `f(x) = sum_k b_k K(x, x_k) + intercept`, a linear function `w . phi(x) + intercept` in the feature
/// space `phi` of the kernel. The fit minimizes `0.5 |w|^2` plus `C omega_k` times the epsilon-insensitive
/// residual `max(0, |y_k - f(x_k)| - epsilon)` of each training row `k` with observation weight `omega_k`.
/// Residuals inside the epsilon band cost nothing, and the penalty `C` sets the cost of larger residuals.
/// Each row has two dual variables `alpha_k, alpha*_k` in `[0, C omega_k]`, for residuals above and below
/// the band, with `b = alpha - alpha*` and the equality constraint `sum(b) = 0`. The kernel must be positive
/// semidefinite, so the dual is convex.
///
/// The solver follows LIBSVM. Sequential minimal optimization (SMO) moves two dual variables per update along
/// the only direction that keeps the equality, by the optimal step limited by their boxes. The pair comes from the
/// second-order working-set selection (WSS2) of Fan, Chen, and Lin (2005). It stops at the maximal violating pair
/// gap: the largest first-order decrease rate of the dual over all feasible pairs. A gap of zero is the
/// Karush-Kuhn-Tucker (KKT) optimality condition, so the gap measures the distance from optimality.
/// LIBSVM's shrinking heuristic is omitted: it changes speed, not the stopping rule.
///
/// # Convergence certificate
///
/// The incremental gradient updates accumulate roundoff, and a drifted gradient can hide a violating pair.
/// Before the solve stops, it recomputes the gradient from the stored variables with compensated sums. Rounded
/// updates also leave a residual in the equality constraint, so the stored point is not exactly feasible.
/// Convergence requires that the gap plus a rounding allowance for both errors is at most the tolerance, and that
/// free variables (strictly inside their boxes) can absorb the residual. When only a variable at a bound can absorb
/// it, the solve moves that variable off its bound (a feasibility repair) and checks again, because that variable
/// then fixes the intercept of the exact optimum. A repair must reduce the residual, so repairs cannot cycle;
/// when a repair cannot reduce it, the solve stops without convergence. Coefficients so large that their rounding
/// exceeds the tolerance can therefore report nonconvergence.
///
/// The intercept is the mean score of the free variables. Without them, it is the score of the variable that the
/// certificate names, or, for a zero equality residual, the middle of the interval that the bounded variables allow.
///
/// # Examples
///
/// ```
/// use designopt_surrogate::{PredictionModel, SupportVectorSurrogate, TrainableModel};
/// use ndarray::array;
///
/// let samples = array![[0.0], [1.0], [2.0], [3.0], [4.0]];
/// let measures = samples.mapv(|x| 2.0 * x);
/// let mut model = SupportVectorSurrogate::default();
/// model.fit(samples.view(), measures.view())?;
/// assert!(model.diagnostics[0].converged);
/// let prediction = model.predict(array![[2.0]].view())?;
/// assert!((prediction.mean[[0, 0]] - 4.0).abs() < 1.0);
/// # Ok::<(), designopt_surrogate::DesignOptError>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct SupportVectorSurrogate {
    /// Settings of the next fit. A fit keeps its own copy, so a later change does not alter the fitted model.
    pub options: SupportVectorRegressionOptions,
    data: Option<TrainingData>,
    fitted: Option<SupportVectorFit>,
    /// Dual-solve evidence of the last successful fit, one entry per output. Empty before the first fit.
    pub diagnostics: Vec<SupportVectorRegressionDiagnostics>,
}

impl SupportVectorSurrogate {
    /// Return an unfitted model with these settings.
    pub fn new(options: SupportVectorRegressionOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }
}

impl PredictionModel for SupportVectorSurrogate {
    /// Predict kernel-weighted means plus fitted intercepts. Uncertainty is unavailable.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fit.mean.len())?;
        let queries = transform(samples, &fit.mean, &fit.scale)?;
        let kernel = kernel_matrix(
            queries.view(),
            fit.centers.view(),
            fit.options.kernel,
            fit.gamma,
            fit.options.degree,
            fit.options.coefficient,
        )?;
        let mut means = kernel.dot(&fit.coefficients);
        for mut row in means.rows_mut() {
            row += &fit.intercept;
        }
        Prediction::new(means, None, None)
    }
}

impl TrainableModel for SupportVectorSurrogate {
    /// Fit one unweighted regressor per output to the finite paired rows. Errors: as for `fit_weighted`.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit one regressor per output with the penalty `C * weight` for each row.
    ///
    /// Weights keep their absolute scale. A zero-weight row adds no penalty and no intercept constraint.
    /// Rows with a nonfinite value are left out. A failed fit leaves the model unchanged.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for an option outside its domain (see [`SupportVectorRegressionOptions`]), for invalid
    ///   rows or weights, or when a penalty `C * weight` is not finite.
    /// - `Numerical` when a solve does not converge and `allow_nonconvergence` is false, or when the dual
    ///   arithmetic is not finite.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        if !self.options.c.is_finite()
            || self.options.c <= 0.0
            || !self.options.epsilon.is_finite()
            || self.options.epsilon < 0.0
            || self
                .options
                .gamma
                .is_some_and(|v| !v.is_finite() || v <= 0.0)
            || !self.options.coefficient.is_finite()
            || self.options.degree > i32::MAX as u32
            || self.options.maximum_iterations == 0
            || !self.options.tolerance.is_finite()
            || self.options.tolerance <= 0.0
            || self.options.kernel == RegressionKernel::Sigmoid
            || (self.options.kernel == RegressionKernel::Polynomial
                && self.options.coefficient < 0.0)
        {
            return Err(DesignOptError::InvalidInput("invalid support-vector regression penalty, epsilon, convex kernel, or solver controls".into()));
        }
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let (mean, scale) = location_scale(data.samples.view(), self.options.standardize)?;
        let centers = transform(data.samples.view(), &mean, &scale)?;
        let gamma = self.options.gamma.unwrap_or_else(|| {
            // Without standardization the entries need not have zero mean, so the mean is subtracted.
            let entries = centers.len() as f64;
            let mean = centers.iter().sum::<f64>() / entries;
            let variance = centers.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / entries;
            if variance > 0.0 {
                1.0 / (centers.ncols() as f64 * variance)
            } else {
                1.0
            }
        });
        let kernel = self_kernel_matrix(
            centers.view(),
            self.options.kernel,
            gamma,
            self.options.degree,
            self.options.coefficient,
        )?;
        let upper = data.sample_weights.as_ref().map_or_else(
            || Array1::from_elem(centers.nrows(), self.options.c),
            |w| w * self.options.c,
        );
        if !upper.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "support-vector weighted penalties must be finite".into(),
            ));
        }
        let mut coefficients = Array2::zeros(data.measures.dim());
        let mut intercept = Array1::zeros(data.measures.ncols());
        let mut diagnostics = Vec::new();
        for output in 0..data.measures.ncols() {
            let (beta, bias, evidence) = solve_output(
                kernel.view(),
                data.measures.column(output),
                upper.view(),
                &self.options,
            )?;
            coefficients.column_mut(output).assign(&beta);
            intercept[output] = bias;
            diagnostics.push(evidence);
        }
        self.fitted = Some(SupportVectorFit {
            options: self.options.clone(),
            centers,
            mean,
            scale,
            gamma,
            coefficients,
            intercept,
        });
        self.data = Some(data);
        self.diagnostics = diagnostics;
        Ok(())
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }
}

impl SurrogateModel for SupportVectorSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Curvature that replaces a zero or negative pair curvature in working-set selection (LIBSVM `TAU`).
const MINIMUM_CURVATURE: f64 = 1e-12;

/// Solve one scalar SVR dual by SMO with second-order working-set selection.
///
/// [`SupportVectorSurrogate`] states the theory.
///
/// Inputs: the kernel matrix of the training designs, the response column, and the penalty bound
/// `C * weight` of each sample. Output: the dual coefficients `b = alpha - alpha*`, the intercept, and evidence.
/// Without convergence and without `options.allow_nonconvergence`, it returns a numerical error that reports
/// the gap, the equality residual, and the rounding allowance.
///
/// Notation: sample `k` has two dual variables in `[0, C_k]`. `alpha[k]` (sign `s = +1`) pays for residuals
/// above the epsilon band, and `alpha[n + k]` (sign `s = -1`) pays for residuals below it. The dual is
/// `min 0.5 a'Qa + p'a` subject to `sum(s_t a_t) = 0`, with `Q_tu = s_t s_u K(k_t, k_u)` and
/// `p_t = epsilon - s_t y_k`. Its gradient is `G = Qa + p`.
/// A move by `lambda >= 0` of `a_i` along `s_i` and of `a_j` against `s_j` keeps the equality constraint.
/// It changes the objective by `-lambda * g + 0.5 * lambda^2 * h`, with the pair gap `g = -s_i G_i + s_j G_j`
/// and the pair curvature `h = K_ii + K_jj - 2 K_ij`. The optimal move is `lambda = g / h`, limited by the
/// boxes. Variable `i` is the most violating variable that can move along its sign (largest `-s G`).
/// Variable `j` gives the largest guaranteed decrease `g^2 / h` with `i`.
///
/// Stopping: when the gap reaches the stopping gap (first `options.tolerance`), or after
/// `options.maximum_iterations` updates, the solve recomputes the gradient from the stored variables and selects
/// again. [`certify`] then decides: it converges, lowers the stopping gap by the rounding allowance and continues,
/// repairs the equality residual and checks again, or stops without convergence.
/// The intercept and objective use the recomputed gradient. For example, with weights 1e16, 1e16, 1 on three
/// equal designs and a linear kernel, rounding of the large coefficients leaves a residual of 1 with every variable
/// at a bound. The repair frees a zero variable, and the intercept becomes the optimal constant response, -1,
/// instead of the interval middle 0.
fn solve_output(
    kernel: ArrayView2<'_, f64>,
    target: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    options: &SupportVectorRegressionOptions,
) -> Result<(Array1<f64>, f64, SupportVectorRegressionDiagnostics)> {
    let n = target.len();
    let sign = |t: usize| if t < n { 1.0 } else { -1.0 };
    let sample = |t: usize| if t < n { t } else { t - n };
    // The variables start at zero, so the gradient starts at the linear term p.
    let mut alpha = vec![0.0; 2 * n];
    let linear: Vec<f64> = (0..2 * n)
        .map(|t| options.epsilon - sign(t) * target[sample(t)])
        .collect();
    let mut gradient = linear.clone();
    // The gradient is exact while every variable is zero. Each update adds roundoff to it.
    let mut gradient_is_exact = true;
    // The certificate reads one bound and one sign per variable, and the largest kernel entry.
    let bounds: Vec<f64> = (0..2 * n).map(|t| upper[sample(t)]).collect();
    let signs: Vec<f64> = (0..2 * n).map(sign).collect();
    let largest_kernel = kernel
        .iter()
        .fold(0.0_f64, |largest, v| largest.max(v.abs()));
    // Working-set selection reads K_kk for every candidate. One copy avoids a strided diagonal walk of the matrix.
    let diagonal: Vec<f64> = (0..n).map(|k| kernel[[k, k]]).collect();
    // I_up holds the variables that can move along their sign. I_low holds those that can move against it.
    let can_move_up = |t: usize, value: f64| {
        if t < n {
            value < upper[sample(t)]
        } else {
            value > 0.0
        }
    };
    let can_move_down = |t: usize, value: f64| {
        if t < n {
            value > 0.0
        } else {
            value < upper[sample(t)]
        }
    };
    let mut converged = false;
    let mut iterations = 0;
    let mut violation;
    let mut residual = 0.0_f64;
    let mut allowance = 0.0;
    // A gap at most this large triggers a certificate check: the tolerance, less the last rounding allowance.
    let mut stopping_gap = options.tolerance;
    // Residual size at the last feasibility repair. Each repair must reduce it, so repairs cannot cycle.
    let mut repaired_residual = f64::INFINITY;
    // A bounded variable whose score fixes the intercept, when the certificate names one.
    let mut intercept_variable = None;
    let mut history = options.retain_history.then(Vec::new);
    loop {
        // First variable: the largest -s G over I_up.
        let mut first = None;
        let mut largest = f64::NEG_INFINITY;
        for t in 0..2 * n {
            if can_move_up(t, alpha[t]) && -sign(t) * gradient[t] > largest {
                largest = -sign(t) * gradient[t];
                first = Some(t);
            }
        }
        // Second variable: over I_low, the largest guaranteed decrease g^2 / h with the first variable.
        // The smallest -s G over I_low gives the maximal violating pair gap.
        let mut second = None;
        let mut smallest = f64::INFINITY;
        if let Some(i) = first {
            let row = kernel.row(sample(i));
            let mut best_decrease = 0.0;
            for t in 0..2 * n {
                if !can_move_down(t, alpha[t]) {
                    continue;
                }
                smallest = smallest.min(-sign(t) * gradient[t]);
                let gap = largest + sign(t) * gradient[t];
                if gap > 0.0 {
                    let k = sample(t);
                    let curvature =
                        (row[sample(i)] + diagonal[k] - 2.0 * row[k]).max(MINIMUM_CURVATURE);
                    let decrease = gap * gap / curvature;
                    if decrease >= best_decrease {
                        best_decrease = decrease;
                        second = Some(t);
                    }
                }
            }
        }
        // With an empty I_up or I_low, no feasible pair exists, and the point is optimal.
        violation = if first.is_some() && smallest.is_finite() {
            (largest - smallest).max(0.0)
        } else {
            0.0
        };
        let at_limit = iterations == options.maximum_iterations;
        let stopping = violation <= stopping_gap || at_limit;
        // Before the solve stops, recompute G = Qa + p from the stored variables and select again.
        // The incremental updates accumulate roundoff, and a drifted gradient can hide a violating pair.
        if stopping && !gradient_is_exact {
            gradient = exact_gradient(kernel, &alpha, &linear);
            gradient_is_exact = true;
            continue;
        }
        if let Some(history) = &mut history {
            history.push(violation);
        }
        // Only an exact gradient can certify convergence. Here the gradient is exact.
        if stopping {
            let scores: Vec<f64> = (0..2 * n).map(|t| -signs[t] * gradient[t]).collect();
            let check = certify(
                &DualPoint {
                    values: &alpha,
                    upper: &bounds,
                    signs: &signs,
                    scores: &scores,
                    constant: &[],
                    largest_kernel,
                },
                options.tolerance,
            );
            residual = check.residual;
            allowance = check.allowance;
            match check.verdict {
                Verdict::Certified { intercept } => {
                    converged = true;
                    intercept_variable = intercept;
                    break;
                }
                Verdict::Continue { target } => stopping_gap = target,
                Verdict::Repair { moves } if residual.abs() < repaired_residual => {
                    repaired_residual = residual.abs();
                    for (variable, value) in moves {
                        alpha[variable] = value;
                    }
                    gradient = exact_gradient(kernel, &alpha, &linear);
                    continue;
                }
                Verdict::Repair { .. } | Verdict::Failed => break,
            }
        }
        if at_limit {
            break;
        }
        let (Some(i), Some(j)) = (first, second) else {
            return Err(DesignOptError::Numerical(
                "support-vector regression found a violating gap without a working pair".into(),
            ));
        };
        let (ki, kj) = (sample(i), sample(j));
        let gap = -sign(i) * gradient[i] + sign(j) * gradient[j];
        let curvature = diagonal[ki] + diagonal[kj] - 2.0 * kernel[[ki, kj]];
        if !gap.is_finite() || !curvature.is_finite() {
            return Err(DesignOptError::Numerical(
                "support-vector regression pair arithmetic is not finite".into(),
            ));
        }
        // The box of each variable limits the move. A flat or negative curvature moves to the box.
        let room_i = if i < n {
            upper[ki] - alpha[i]
        } else {
            alpha[i]
        };
        let room_j = if j < n {
            alpha[j]
        } else {
            upper[kj] - alpha[j]
        };
        let mut step = room_i.min(room_j);
        if curvature > 0.0 {
            step = step.min(gap / curvature);
        }
        // A move to a box sets the exact bound, so that bound membership has no round-off.
        let (old_i, old_j) = (alpha[i], alpha[j]);
        alpha[i] = if step == room_i {
            if i < n { upper[ki] } else { 0.0 }
        } else {
            alpha[i] + sign(i) * step
        };
        alpha[j] = if step == room_j {
            if j < n { 0.0 } else { upper[kj] }
        } else {
            alpha[j] - sign(j) * step
        };
        // Incremental gradient: G_t += Q_ti dA_i + Q_tj dA_j = s_t (s_i dA_i K(t, i) + s_j dA_j K(t, j)).
        // This costs O(n), not O(n^2). The changes dA are the stored ones, as in LIBSVM: rounding can make
        // them differ from the requested step, and the gradient must describe the stored variables.
        let change_i = sign(i) * (alpha[i] - old_i);
        let change_j = sign(j) * (alpha[j] - old_j);
        let (row_i, row_j) = (kernel.row(ki), kernel.row(kj));
        for (t, value) in gradient.iter_mut().enumerate() {
            let k = sample(t);
            *value += sign(t) * (change_i * row_i[k] + change_j * row_j[k]);
        }
        gradient_is_exact = false;
        iterations += 1;
    }
    if !converged && !options.allow_nonconvergence {
        return Err(DesignOptError::Numerical(format!(
            "support-vector regression did not converge after {iterations} updates: maximal violating pair gap {violation}, equality residual {}, rounding allowance {allowance}, tolerance {}",
            residual.abs(),
            options.tolerance
        )));
    }
    // Intercept (LIBSVM `calculate_rho`): a free variable, strictly inside its box, satisfies -s_t G_t = intercept.
    // Without free variables, the certificate names the variable that is free at the certified feasible point.
    // A certified solve has neither only with a zero equality residual. Then every intercept in the interval that the
    // bounded variables allow is optimal, and the solve takes its middle. An unconverged solve applies the same rule
    // to its stored point, without a certificate. Zero-penalty samples impose no intercept constraint.
    let mut free_sum = 0.0;
    let mut free_count = 0;
    let mut lower = f64::NEG_INFINITY;
    let mut higher = f64::INFINITY;
    for t in 0..2 * n {
        if upper[sample(t)] == 0.0 {
            continue;
        }
        let value = -sign(t) * gradient[t];
        match (can_move_up(t, alpha[t]), can_move_down(t, alpha[t])) {
            (true, true) => {
                free_sum += value;
                free_count += 1;
            }
            (true, false) => lower = lower.max(value),
            (false, true) => higher = higher.min(value),
            (false, false) => {}
        }
    }
    let bias = if free_count > 0 {
        free_sum / free_count as f64
    } else if let Some(t) = intercept_variable {
        -sign(t) * gradient[t]
    } else if lower.is_finite() && higher.is_finite() {
        lower / 2.0 + higher / 2.0
    } else {
        0.0
    };
    // 0.5 a'Qa + p'a = 0.5 a'(G + p), because G = Qa + p.
    let objective = 0.5
        * (0..2 * n)
            .map(|t| alpha[t] * (gradient[t] + linear[t]))
            .sum::<f64>();
    if !objective.is_finite() || !bias.is_finite() || !violation.is_finite() {
        return Err(DesignOptError::Numerical(
            "support-vector regression dual arithmetic is not finite".into(),
        ));
    }
    let beta = Array1::from_shape_fn(n, |k| alpha[k] - alpha[n + k]);
    let support_vectors = beta.iter().filter(|&&v| v != 0.0).count();
    Ok((
        beta,
        bias,
        SupportVectorRegressionDiagnostics {
            converged,
            iterations,
            maximum_violation: violation,
            dual_objective: objective,
            equality_residual: residual.abs(),
            support_vectors,
            violation_history: history,
        },
    ))
}

/// Recompute the dual gradient `G = Qa + p` from the stored variables, without incremental roundoff.
///
/// Inputs: the `n` by `n` kernel matrix, the `2n` dual variables `a`, and the `2n` linear terms `p`, all finite.
/// Output: the `2n` gradient entries. With `b_k = a_k - a_(n+k)`, entry `t` of sample `k` and sign `s_t`
/// is `p_t + s_t (K b)_k`, so one kernel product of `O(n^2)` work gives every entry.
/// The product uses compensated row sums, so its error stays near one unit of roundoff of `K_max sum(a)`,
/// as [`certify`] assumes.
fn exact_gradient(kernel: ArrayView2<'_, f64>, alpha: &[f64], linear: &[f64]) -> Vec<f64> {
    let n = kernel.nrows();
    let beta: Vec<f64> = (0..n).map(|k| alpha[k] - alpha[n + k]).collect();
    let kernel_beta = compensated_product(kernel, &beta);
    (0..2 * n)
        .map(|t| {
            if t < n {
                linear[t] + kernel_beta[t]
            } else {
                linear[t] - kernel_beta[t - n]
            }
        })
        .collect()
}
