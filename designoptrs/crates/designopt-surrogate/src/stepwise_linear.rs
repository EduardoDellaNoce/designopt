//! Independent hierarchical stepwise regression using partial F-tests.
//!
//! Start with an intercept. Add significant terms before considering removals.
//! Fit on raw coordinates by weighted minimum-norm least squares. Interactions require both main effects.

use crate::linalg::least_squares;
use crate::protocol::{unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::parallel::{WorkerCount, try_map_ordered};
use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// Largest candidate model. Interactions are products of two distinct input columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum StepwiseUpper {
    Linear,
    Interactions,
}

/// Strict entry/removal thresholds. Require `0 < p_enter < p_remove < 1`.
#[derive(Debug, Clone)]
pub struct StepwiseLinearOptions {
    pub p_enter: f64,
    pub p_remove: f64,
    pub upper: StepwiseUpper,
    /// Retain accepted add/remove terms and their partial F-test p-values.
    pub retain_history: bool,
    /// Threads for the trial fits of one step. Default: one, the serial fits on the calling thread.
    ///
    /// The selected terms, the coefficients, the counts, and the first error do not depend on the worker count,
    /// because the probabilities are compared in candidate order after the fits. A trial fit is one small least
    /// squares, so several workers pay only for many rows or many candidate terms.
    pub workers: WorkerCount,
}

impl Default for StepwiseLinearOptions {
    fn default() -> Self {
        Self {
            p_enter: 0.05,
            p_remove: 0.10,
            upper: StepwiseUpper::Interactions,
            retain_history: false,
            workers: WorkerCount::ONE,
        }
    }
}

/// One accepted change to the ordered selected terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum StepwiseAction {
    Add,
    Remove,
}

/// Accepted partial F-test evidence. A term contains one or two zero-based coordinate indices.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StepwiseTrial {
    pub action: StepwiseAction,
    pub term: Vec<usize>,
    pub p_value: f64,
}

/// Selection and numerical evidence for one independently fitted output.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StepwiseOutputDiagnostics {
    pub selected_terms: Vec<Vec<usize>>,
    pub accepted_moves: usize,
    pub least_squares_fits: usize,
    pub rank: usize,
    pub squared_error: f64,
    pub history: Option<Vec<StepwiseTrial>>,
}

/// Actual scalar least-squares fits, finite-row counts, and elapsed time from a complete fit.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StepwiseLinearDiagnostics {
    pub accepted_rows: usize,
    pub discarded_rows: usize,
    pub least_squares_fits: usize,
    pub outputs: Vec<StepwiseOutputDiagnostics>,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone)]
struct StepwiseFit {
    terms: Vec<Vec<usize>>,
    coefficients: Array1<f64>,
}

struct LeastSquaresFit {
    squared_error: f64,
    rank: usize,
    coefficients: Array1<f64>,
}

/// Per-output hierarchical stepwise regression on finite sample-major designs and responses.
/// Partial F-tests compare nested weighted least-squares models. The intercept always remains.
/// Positive-weight observations determine residual degrees of freedom. Rank-deficient additions are skipped.
/// Greedy significant-term selection need not identify the globally best model. Uncertainty is unavailable.
#[derive(Debug, Clone, Default)]
pub struct StepwiseLinearSurrogate {
    pub options: StepwiseLinearOptions,
    data: Option<TrainingData>,
    fitted: Vec<StepwiseFit>,
    pub diagnostics: Option<StepwiseLinearDiagnostics>,
}

impl StepwiseLinearSurrogate {
    /// Construct an unfitted selector. Validate thresholds at fitting before numerical work.
    pub fn new(options: StepwiseLinearOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Return selected terms in coefficient order, or None before fitting or for an invalid output.
    /// Each term contains zero-based columns; the constant intercept is not listed.
    pub fn selected_terms(&self, output: usize) -> Option<&[Vec<usize>]> {
        self.fitted.get(output).map(|fit| fit.terms.as_slice())
    }

    /// Return the intercept and ordered term coefficients of one output, or None when unavailable.
    pub fn coefficients(&self, output: usize) -> Option<&Array1<f64>> {
        self.fitted.get(output).map(|fit| &fit.coefficients)
    }

    /// Return one-based display names such as x1 and x1:x2 for the fitted term order.
    pub fn term_names(&self, output: usize) -> Option<Vec<String>> {
        self.selected_terms(output).map(|terms| {
            terms
                .iter()
                .map(|term| {
                    term.iter()
                        .map(|j| format!("x{}", j + 1))
                        .collect::<Vec<_>>()
                        .join(":")
                })
                .collect()
        })
    }
}

impl PredictionModel for StepwiseLinearSurrogate {
    /// Evaluate retained raw-coordinate terms for finite aligned query rows. Reject feature and mean overflow.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, data.samples.ncols())?;
        let mut mean = Array2::zeros((samples.nrows(), self.fitted.len()));
        for (j, fit) in self.fitted.iter().enumerate() {
            mean.column_mut(j)
                .assign(&features(samples, &fit.terms)?.dot(&fit.coefficients));
        }
        Prediction::new(mean, None, None)
    }
}

impl TrainableModel for StepwiseLinearSurrogate {
    /// Fit one independent significant-term model per finite response column.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Scale each raw design/response row by sqrt(weight), then compare nested models by partial F-tests.
    /// Zero-weight rows do not supply residual degrees of freedom. Errors preserve the last complete fitted state.
    /// Each step fits every eligible trial model first, on `options.workers` threads, and then compares the
    /// probabilities in candidate order. Ties keep the first candidate, and the first error in candidate order returns.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let start = Instant::now();
        if !(0.0 < self.options.p_enter
            && self.options.p_enter < self.options.p_remove
            && self.options.p_remove < 1.0)
        {
            return Err(DesignOptError::InvalidInput(
                "stepwise thresholds require 0 < p_enter < p_remove < 1".into(),
            ));
        }
        let data = TrainingData::from_relative_weights(samples, measures, weights)?;
        let roots = data
            .sample_weights
            .as_ref()
            .map_or_else(|| Array1::ones(data.samples.nrows()), |w| w.mapv(f64::sqrt));
        let observations = roots.iter().filter(|&&w| w > 0.0).count();
        let mut candidates: Vec<Vec<usize>> = (0..data.samples.ncols()).map(|j| vec![j]).collect();
        if self.options.upper == StepwiseUpper::Interactions {
            for first in 0..data.samples.ncols() {
                for second in first + 1..data.samples.ncols() {
                    candidates.push(vec![first, second]);
                }
            }
        }
        let mut fitted = Vec::new();
        let mut diagnostics = StepwiseLinearDiagnostics {
            accepted_rows: data.samples.nrows(),
            discarded_rows: data.discarded_rows,
            least_squares_fits: 0,
            outputs: Vec::new(),
            elapsed_seconds: 0.0,
        };
        let columns = WeightedColumns::new(data.samples.view(), roots.view(), &candidates);
        let workers = self.options.workers;
        for output in 0..data.measures.ncols() {
            let response = data.measures.column(output);
            let target = DMatrix::from_fn(response.len(), 1, |i, _| roots[i] * response[i]);
            let mut terms: Vec<Vec<usize>> = Vec::new();
            let mut fits = 1;
            let mut current = fit_terms(&columns, &target, &terms)?;
            let mut visited = BTreeSet::from([Vec::<Vec<usize>>::new()]);
            let mut history = self.options.retain_history.then(Vec::new);
            let mut accepted_moves = 0;
            loop {
                // Add the first smallest significant term. Interactions require both linear parents.
                let additions: Vec<&Vec<usize>> = candidates
                    .iter()
                    .filter(|term| {
                        !terms.contains(term)
                            && (term.len() <= 1 || term.iter().all(|&j| terms.contains(&vec![j])))
                    })
                    .collect();
                // Each trial fit reads only the weighted columns and the current terms, so the fits are independent.
                let trials = try_map_ordered(workers, &additions, |_, term| {
                    let mut expanded = terms.clone();
                    expanded.push((*term).clone());
                    let trial = fit_terms(&columns, &target, &expanded)?;
                    let probability = partial_f_probability(&current, &trial, observations)?;
                    Ok::<_, DesignOptError>((probability, trial))
                })?;
                fits += additions.len();
                let mut best_add: Option<(f64, Vec<usize>, LeastSquaresFit)> = None;
                for (term, (probability, trial)) in additions.into_iter().zip(trials) {
                    if probability.is_finite()
                        && best_add
                            .as_ref()
                            .is_none_or(|(best, _, _)| probability < *best)
                    {
                        best_add = Some((probability, term.clone(), trial));
                    }
                }
                if let Some((probability, term, trial)) = best_add
                    && probability < self.options.p_enter
                {
                    terms.push(term.clone());
                    current = trial;
                    accepted_moves += 1;
                    record_step(
                        &terms,
                        &mut visited,
                        &mut history,
                        StepwiseAction::Add,
                        term,
                        probability,
                    )?;
                    continue;
                }
                // Only after additions stop, remove the first largest insignificant eligible term.
                // A linear term stays while an interaction contains it.
                let removals: Vec<&Vec<usize>> = terms
                    .iter()
                    .filter(|term| {
                        term.len() != 1
                            || !terms
                                .iter()
                                .any(|other| other.len() > 1 && other.contains(&term[0]))
                    })
                    .collect();
                let trials = try_map_ordered(workers, &removals, |_, term| {
                    let reduced: Vec<Vec<usize>> = terms
                        .iter()
                        .filter(|other| other != term)
                        .cloned()
                        .collect();
                    let trial = fit_terms(&columns, &target, &reduced)?;
                    let probability = partial_f_probability(&trial, &current, observations)?;
                    Ok::<_, DesignOptError>((probability, trial))
                })?;
                fits += removals.len();
                let mut best_remove: Option<(f64, Vec<usize>, LeastSquaresFit)> = None;
                for (term, (probability, trial)) in removals.into_iter().zip(trials) {
                    if probability.is_finite()
                        && best_remove
                            .as_ref()
                            .is_none_or(|(best, _, _)| probability > *best)
                    {
                        best_remove = Some((probability, term.clone(), trial));
                    }
                }
                if let Some((probability, term, trial)) = best_remove
                    && probability > self.options.p_remove
                {
                    terms.retain(|other| other != &term);
                    current = trial;
                    accepted_moves += 1;
                    record_step(
                        &terms,
                        &mut visited,
                        &mut history,
                        StepwiseAction::Remove,
                        term,
                        probability,
                    )?;
                    continue;
                }
                break;
            }
            diagnostics.least_squares_fits += fits;
            diagnostics.outputs.push(StepwiseOutputDiagnostics {
                selected_terms: terms.clone(),
                accepted_moves,
                least_squares_fits: fits,
                rank: current.rank,
                squared_error: current.squared_error,
                history,
            });
            fitted.push(StepwiseFit {
                terms,
                coefficients: current.coefficients,
            });
        }
        diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
        self.data = Some(data);
        self.fitted = fitted;
        self.diagnostics = Some(diagnostics);
        Ok(())
    }

    /// Return a predictor count only when every fitted output has the same number of selected nonconstant terms.
    fn n_predictors(&self) -> Option<usize> {
        self.fitted
            .first()
            .map(|fit| fit.terms.len())
            .filter(|count| self.fitted.iter().all(|fit| fit.terms.len() == *count))
    }
}

impl SurrogateModel for StepwiseLinearSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Evaluate an intercept and ordered one-/two-coordinate products. Reject derived-feature overflow.
fn features(samples: ArrayView2<'_, f64>, terms: &[Vec<usize>]) -> Result<Array2<f64>> {
    let values = Array2::from_shape_fn((samples.nrows(), 1 + terms.len()), |(i, j)| {
        if j == 0 {
            1.0
        } else {
            terms[j - 1].iter().map(|&k| samples[[i, k]]).product()
        }
    });
    if !values.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "stepwise interaction features overflow float64; scale the design coordinates".into(),
        ));
    }
    Ok(values)
}

/// Largest byte count of the weighted candidate columns that one fit keeps: 128 MiB.
/// A larger candidate set computes each column again for every trial fit, with the same values.
const STEPWISE_COLUMN_CACHE_BYTES: usize = 128 << 20;

/// Return one weighted design column, `sqrt(w_i)` times the product of the term coordinates of row `i`.
/// Return None when a raw product overflows, which [`features`] reports as an error.
fn weighted_column(
    samples: ArrayView2<'_, f64>,
    roots: ArrayView1<'_, f64>,
    term: &[usize],
) -> Option<Vec<f64>> {
    let mut finite = true;
    let column = (0..samples.nrows())
        .map(|i| {
            let value: f64 = term.iter().map(|&k| samples[[i, k]]).product();
            finite &= value.is_finite();
            roots[i] * value
        })
        .collect();
    finite.then_some(column)
}

/// Weighted design columns of the candidate terms of one fit.
///
/// Every trial fit of a sweep uses the current terms plus or minus one term, and the columns do not depend on the
/// output. The fit computes each candidate column once when all of them need at most
/// [`STEPWISE_COLUMN_CACHE_BYTES`] bytes, and copies the cached columns into each trial design.
struct WeightedColumns<'a> {
    samples: ArrayView2<'a, f64>,
    roots: ArrayView1<'a, f64>,
    /// Cached column of each candidate term; None marks a raw product that overflows.
    cache: BTreeMap<Vec<usize>, Option<Vec<f64>>>,
}

impl<'a> WeightedColumns<'a> {
    /// Compute the weighted columns of every candidate term, or none above the cache budget.
    fn new(
        samples: ArrayView2<'a, f64>,
        roots: ArrayView1<'a, f64>,
        candidates: &[Vec<usize>],
    ) -> Self {
        let bytes = candidates
            .len()
            .saturating_mul(samples.nrows())
            .saturating_mul(std::mem::size_of::<f64>());
        let cache = if bytes <= STEPWISE_COLUMN_CACHE_BYTES {
            candidates
                .iter()
                .map(|term| (term.clone(), weighted_column(samples, roots, term)))
                .collect()
        } else {
            BTreeMap::new()
        };
        Self {
            samples,
            roots,
            cache,
        }
    }

    /// Return the weighted column of one term, or None when a raw product overflows.
    fn column(&self, term: &[usize]) -> Option<Cow<'_, [f64]>> {
        match self.cache.get(term) {
            Some(column) => column.as_deref().map(Cow::Borrowed),
            None => weighted_column(self.samples, self.roots, term).map(Cow::Owned),
        }
    }
}

/// Fit raw-coordinate weighted minimum-norm least squares and return SSE, numerical rank, and coefficients.
///
/// Inputs: the weighted candidate columns, the weighted target `sqrt(w) y`, and the ordered terms.
/// The design is the weighted intercept column `sqrt(w)` followed by one weighted column per term, as
/// `sqrt(w_i)` times [`features`] gives it. Output: the fit, or an error for an overflowing product or residual.
fn fit_terms(
    columns: &WeightedColumns<'_>,
    target: &DMatrix<f64>,
    terms: &[Vec<usize>],
) -> Result<LeastSquaresFit> {
    let rows = columns.samples.nrows();
    let mut design = DMatrix::zeros(rows, 1 + terms.len());
    for i in 0..rows {
        design[(i, 0)] = columns.roots[i];
    }
    for (j, term) in terms.iter().enumerate() {
        let column = columns.column(term).ok_or_else(|| {
            DesignOptError::Numerical(
                "stepwise interaction features overflow float64; scale the design coordinates"
                    .into(),
            )
        })?;
        design.column_mut(j + 1).copy_from_slice(&column);
    }
    let (coefficients, rank) = least_squares(&design, target, None)?;
    let squared_error = (target - &design * &coefficients).norm_squared();
    if !squared_error.is_finite() {
        return Err(DesignOptError::Numerical(
            "stepwise squared residuals overflow float64".into(),
        ));
    }
    Ok(LeastSquaresFit {
        squared_error,
        rank,
        coefficients: Array1::from_iter(coefficients.column(0).iter().copied()),
    })
}

/// Compute the upper-tail probability of an estimable partial F-test. Untestable comparisons return NaN.
fn partial_f_probability(
    smaller: &LeastSquaresFit,
    larger: &LeastSquaresFit,
    observations: usize,
) -> Result<f64> {
    let Some(extra) = larger.rank.checked_sub(smaller.rank).filter(|q| *q > 0) else {
        return Ok(f64::NAN);
    };
    let Some(residual_df) = observations.checked_sub(larger.rank).filter(|df| *df > 0) else {
        return Ok(f64::NAN);
    };
    let reduction = (smaller.squared_error - larger.squared_error).max(0.0);
    if larger.squared_error <= 0.0 {
        return Ok(if reduction > 0.0 { 0.0 } else { f64::NAN });
    }
    let statistic = (reduction / extra as f64) / (larger.squared_error / residual_df as f64);
    if statistic.is_infinite() {
        return Ok(0.0);
    }
    let x = 1.0 / (1.0 + (extra as f64 / residual_df as f64) * statistic);
    regularized_beta(x, residual_df as f64 / 2.0, extra as f64 / 2.0)
}

/// Evaluate the regularized incomplete beta on [0,1] for positive shape parameters.
/// The F survival probability is I_x(df_residual/2, df_added/2). Complement symmetry avoids cancellation near one.
fn regularized_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if x <= 0.0 {
        return Ok(0.0);
    }
    if x >= 1.0 {
        return Ok(1.0);
    }
    let front =
        (libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b) + a * x.ln() + b * (-x).ln_1p())
            .exp();
    let value = if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_fraction(x, a, b)? / a
    } else {
        1.0 - front * beta_fraction(1.0 - x, b, a)? / b
    };
    if !value.is_finite() {
        return Err(DesignOptError::Numerical(
            "partial F-test probability is not finite".into(),
        ));
    }
    Ok(value.clamp(0.0, 1.0))
}

/// Evaluate the incomplete-beta continued fraction with the modified Lentz recurrence.
/// Stop when the multiplicative update reaches float64 roundoff. Report failure rather than guessing a p-value.
fn beta_fraction(x: f64, a: f64, b: f64) -> Result<f64> {
    let tiny = f64::MIN_POSITIVE / f64::EPSILON;
    let guard = |v: f64| if v.abs() < tiny { tiny.copysign(v) } else { v };
    let mut c = 1.0;
    let mut d = 1.0 / guard(1.0 - (a + b) * x / (a + 1.0));
    let mut value = d;
    for index in 1..=2000 {
        let m = index as f64;
        let twice = 2.0 * m;
        let first = m * (b - m) * x / ((a - 1.0 + twice) * (a + twice));
        d = 1.0 / guard(1.0 + first * d);
        c = guard(1.0 + first / c);
        value *= d * c;
        let second = -(a + m) * (a + b + m) * x / ((a + twice) * (a + 1.0 + twice));
        d = 1.0 / guard(1.0 + second * d);
        c = guard(1.0 + second / c);
        let change = d * c;
        value *= change;
        if (change - 1.0).abs() <= 8.0 * f64::EPSILON {
            return Ok(value);
        }
    }
    Err(DesignOptError::Numerical(
        "partial F-test beta fraction did not converge".into(),
    ))
}

/// Record an accepted term change and reject repeated unordered term sets before another search sweep.
fn record_step(
    terms: &[Vec<usize>],
    visited: &mut BTreeSet<Vec<Vec<usize>>>,
    history: &mut Option<Vec<StepwiseTrial>>,
    action: StepwiseAction,
    term: Vec<usize>,
    p_value: f64,
) -> Result<()> {
    let mut state = terms.to_vec();
    state.sort();
    if !visited.insert(state) {
        return Err(DesignOptError::Numerical(
            "stepwise selection returned to an earlier term set".into(),
        ));
    }
    if let Some(history) = history {
        history.push(StepwiseTrial {
            action,
            term,
            p_value,
        });
    }
    Ok(())
}
