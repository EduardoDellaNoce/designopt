//! Stepwise linear regression with partial F-tests: [`StepwiseLinearSurrogate`].

use crate::linalg::least_squares;
use crate::protocol::{unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::parallel::{WorkerCount, try_map_ordered};
use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// Largest candidate model of a [`StepwiseLinearSurrogate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum StepwiseUpper {
    /// Intercept and one term per coordinate.
    Linear,
    /// The linear terms and the products of two distinct coordinates.
    Interactions,
}

/// How one stepwise step scores its candidate terms before it decides a move.
///
/// Behavior: both modes compare the same partial F-tests in the same candidate order. In both modes, a move is
/// accepted only on the p-value of a singular value decomposition (SVD) least-squares fit of the new model.
/// The modes differ in how they score the candidates that rank the moves.
///
/// - `Refit` (the default) fits every trial model by SVD. One trial costs about `n * t^2` operations for `n`
///   rows and `t` terms. `least_squares_fits` counts every trial.
/// - `Projection` keeps a thin QR basis `Q` of the current weighted design `X = QR`, the current residual `e`,
///   and the diagonal of `(X'X)^-1`. It scores the addition of a column `c` by the squared-error reduction
///   `(q'e)^2`, where `q` is the normalized part of `c` that is orthogonal to `Q`. It scores the removal of
///   column `j` by the squared-error increase `beta_j^2 / [(X'X)^-1]_jj`, the downdate formula. One score costs
///   about `n * t` operations. The best scored candidate is then refit by SVD, and the refit p-value decides
///   the move, on either side of `p_enter` or `p_remove`. When that refit is untestable, the next ranked
///   candidate is refit, until one refit is testable. `screening_projections` counts the scored candidates,
///   and `least_squares_fits` counts the SVD fits, including the untestable refits.
///
/// A candidate column is nearly dependent when its part orthogonal to the other columns of its model is at most
/// `sqrt(f64::EPSILON)` times its column norm. For a removal, that part has the squared norm
/// `1 / [(X'X)^-1]_jj`. Projection screening refits a nearly dependent candidate by SVD, as `Refit` does,
/// because rounding dominates its projection. It also refits every candidate of a step whose current design
/// has no QR basis: an SVD rank below the column count or a nonfinite factor.
///
/// Theory: for a design of full column rank, the squared error of the model with one more or one less column
/// differs from the current squared error by exactly these two terms, so screened and refit p-values are equal
/// in exact arithmetic. The screening assumes that the rank of the new model is the current rank plus or minus
/// one. The SVD rank counts only the singular values above `EPSILON * max(rows, columns)` times the largest one.
/// An added column that is much larger than the current columns raises that cutoff and can discard a small
/// direction of the current design. The SVD rank then does not grow, and the refit is untestable, as the same
/// trial is in `Refit`. The step therefore refits the next ranked candidate, so a rank change cannot stop
/// the additions where `Refit` accepts another significant one. Apart from such a rank change, the screened
/// p-values differ from the refit ones by rounding.
///
/// Tradeoff: the screening needs much less work, but its selection is not guaranteed to be the `Refit` selection.
/// When two candidates have nearly equal p-values, the screening can rank the other one first. When that
/// near tie lies at `p_enter` or `p_remove`, the selected terms can differ from `Refit`. When the current model
/// already fits the response to rounding, every p-value is rounding noise, and the two modes can add different
/// spurious terms. Every accepted coefficient, rank, squared error, and history p-value still comes from an SVD
/// fit, so a selection that matches `Refit` has bit-identical coefficients and history.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StepwiseScreening {
    /// Fit every trial model by SVD least squares.
    #[default]
    Refit,
    /// Score candidates from a QR basis of the current design, and refit the best candidate by SVD, or the next
    /// ranked ones while a refit is untestable.
    Projection,
}

/// Options of [`StepwiseLinearSurrogate`]. The thresholds satisfy `0 < p_enter < p_remove < 1`.
#[derive(Debug, Clone)]
pub struct StepwiseLinearOptions {
    /// Add a term only when its p-value is strictly below this value. Default: `0.05`. A larger value adds more
    /// terms.
    pub p_enter: f64,
    /// Remove a term only when its p-value is strictly above this value. Default: `0.10`.
    pub p_remove: f64,
    /// Largest candidate model. Default: [`StepwiseUpper::Interactions`].
    pub upper: StepwiseUpper,
    /// Keep each accepted move and its p-value. Default: `false`.
    pub retain_history: bool,
    /// Threads for the trial scores of one step. Default: one, the serial scores on the calling thread.
    ///
    /// The selected terms, the coefficients, the counts, and the first error do not depend on the worker count,
    /// because the probabilities are compared in candidate order after the scores. A trial fit is one small least
    /// squares, so several workers pay only for many rows or many candidate terms. A projection score is
    /// smaller still.
    pub workers: WorkerCount,
    /// How each step scores its candidates. Default: [`StepwiseScreening::Refit`], one SVD fit per candidate.
    ///
    /// [`StepwiseScreening::Projection`] scores the candidates from a QR basis and refits the best one, or the
    /// next ranked ones while a refit is untestable. Its selection can differ from the default at a near tie at
    /// a threshold; see [`StepwiseScreening`].
    pub screening: StepwiseScreening,
}

impl Default for StepwiseLinearOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            p_enter: 0.05,
            p_remove: 0.10,
            upper: StepwiseUpper::Interactions,
            retain_history: false,
            workers: WorkerCount::ONE,
            screening: StepwiseScreening::Refit,
        }
    }
}

/// Kind of an accepted stepwise move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum StepwiseAction {
    /// A term entered the model.
    Add,
    /// A term left the model.
    Remove,
}

/// One accepted stepwise move.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StepwiseTrial {
    /// Kind of the move.
    pub action: StepwiseAction,
    /// Zero-based coordinate indices of the term: one for a linear term, two for an interaction.
    pub term: Vec<usize>,
    /// p-value of the partial F-test, from the SVD fit of the new model with either screening.
    pub p_value: f64,
}

/// Selection report of one output of a [`StepwiseLinearSurrogate`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct StepwiseOutputDiagnostics {
    /// Final terms in coefficient order, without the intercept.
    pub selected_terms: Vec<Vec<usize>>,
    /// Accepted additions and removals.
    pub accepted_moves: usize,
    /// SVD least-squares fits: the intercept fit, every trial that was fit by SVD, and with
    /// [`StepwiseScreening::Projection`] each refit of a ranked scored candidate, testable or not.
    pub least_squares_fits: usize,
    /// Candidates scored from the QR basis of [`StepwiseScreening::Projection`]: additions by projection and
    /// removals by the downdate formula. A candidate that falls back to an SVD fit counts only as a fit.
    /// Always zero with [`StepwiseScreening::Refit`].
    pub screening_projections: usize,
    /// Numerical rank of the final SVD fit.
    pub rank: usize,
    /// Weighted squared residual of the final SVD fit.
    pub squared_error: f64,
    /// Accepted moves in order, with [`StepwiseLinearOptions::retain_history`].
    pub history: Option<Vec<StepwiseTrial>>,
}

/// Fit report of a [`StepwiseLinearSurrogate`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct StepwiseLinearDiagnostics {
    /// Training rows used by the fit.
    pub accepted_rows: usize,
    /// Training rows dropped for a value that is not finite.
    pub discarded_rows: usize,
    /// Sum of [`StepwiseOutputDiagnostics::least_squares_fits`] over the outputs.
    pub least_squares_fits: usize,
    /// Sum of [`StepwiseOutputDiagnostics::screening_projections`] over the outputs.
    pub screening_projections: usize,
    /// Report of each output.
    pub outputs: Vec<StepwiseOutputDiagnostics>,
    /// Wall-clock time of the fit, in seconds.
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone)]
struct StepwiseFit {
    terms: Vec<Vec<usize>>,
    coefficients: Array1<f64>,
}

/// Squared error and numerical rank of one weighted least-squares model: the inputs of a partial F-test.
#[derive(Debug, Clone, Copy)]
struct ModelEvidence {
    squared_error: f64,
    rank: usize,
}

struct LeastSquaresFit {
    squared_error: f64,
    rank: usize,
    coefficients: Array1<f64>,
}

impl LeastSquaresFit {
    /// Return the squared error and the rank of this fit.
    fn evidence(&self) -> ModelEvidence {
        ModelEvidence {
            squared_error: self.squared_error,
            rank: self.rank,
        }
    }
}

/// Partial F-test score of one candidate move in one step.
struct Trial {
    /// Upper-tail probability of the partial F-test, or NaN for an untestable comparison.
    probability: f64,
    /// The SVD fit of the trial model, or None for a candidate that projection screening scored.
    fit: Option<LeastSquaresFit>,
}

/// Linear model whose terms are chosen per output by stepwise partial F-tests.
///
/// Each output starts with the intercept only. Each step first tries to add a term, and tries to remove one only
/// when no term enters. The model is hierarchical: an interaction can enter only when both its linear terms are
/// in, and a linear term cannot leave while an interaction uses it. The intercept always stays. Each model is a
/// weighted minimum-norm least-squares fit on the raw coordinates, by singular value decomposition (SVD).
///
/// A partial F-test compares two nested models:
/// `F = ((SSE_small - SSE_large) / q) / (SSE_large / (n - rank_large))`, where SSE is the weighted squared error,
/// `q` the rank increase, and `n` the count of rows with positive weight. A test without positive `q` or residual
/// degrees of freedom is untestable and changes nothing, so a rank-deficient addition is skipped. The first term
/// with the smallest p-value enters; when none qualifies, the first term with the largest p-value leaves. A return
/// to an earlier term set, or a failed p-value calculation, gives an error instead of a cycle.
/// [`StepwiseScreening`] chooses how each step scores its candidates.
///
/// Stepwise selection is greedy: it does not guarantee the best subset of terms. The prediction has no standard
/// deviation.
#[derive(Debug, Clone, Default)]
pub struct StepwiseLinearSurrogate {
    /// Fit options. They are read at each fit.
    pub options: StepwiseLinearOptions,
    data: Option<TrainingData>,
    fitted: Vec<StepwiseFit>,
    /// Report of the last fit. `None` before a fit.
    pub diagnostics: Option<StepwiseLinearDiagnostics>,
}

impl StepwiseLinearSurrogate {
    /// Create an unfitted model. The fit checks the options before any numerical work.
    pub fn new(options: StepwiseLinearOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Return the selected terms of one output in coefficient order, without the intercept. Each term holds
    /// zero-based coordinate indices. `None` before a fit or for an output index out of range.
    pub fn selected_terms(&self, output: usize) -> Option<&[Vec<usize>]> {
        self.fitted.get(output).map(|fit| fit.terms.as_slice())
    }

    /// Return the coefficients of one output: the intercept, then one per selected term. `None` before a fit or for
    /// an output index out of range.
    pub fn coefficients(&self, output: usize) -> Option<&Array1<f64>> {
        self.fitted.get(output).map(|fit| &fit.coefficients)
    }

    /// Return the names of the selected terms of one output, with one-based indices, such as `x1` and `x1:x2`.
    /// `None` before a fit or for an output index out of range.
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
    /// Evaluate the selected terms of each output. No standard deviation.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] before a fit or for an invalid query. [`DesignOptError::Numerical`] if a
    /// term product overflows.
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
    /// Fit each output without row weights, as `fit_weighted` does.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Select and fit the terms of each output, with each row scaled by the square root of its weight.
    ///
    /// Only the ratios of the weights matter. Rows with zero weight add no residual degrees of freedom. Each step
    /// scores all candidates first, on `options.workers` threads, and then compares them in candidate order, so a
    /// tie keeps the first candidate and the first error in candidate order is returned.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if the thresholds do not satisfy `0 < p_enter < p_remove < 1`, or for
    /// invalid data. [`DesignOptError::Numerical`] if a term product or residual overflows, a p-value calculation
    /// fails, or a move returns to an earlier term set. A failed fit keeps the previous fitted state.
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
            screening_projections: 0,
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
            let mut projections = 0;
            let mut current = fit_terms(&columns, &target, &terms)?;
            let mut visited = BTreeSet::from([Vec::<Vec<usize>>::new()]);
            let mut history = self.options.retain_history.then(Vec::new);
            let mut accepted_moves = 0;
            loop {
                // Projection screening scores the candidates of this step from a QR basis of the current design.
                // Without a basis, every candidate is fit by SVD.
                let basis = match self.options.screening {
                    StepwiseScreening::Refit => None,
                    StepwiseScreening::Projection => {
                        ProjectionBasis::new(&columns, &target, &terms, &current)
                    }
                };
                // Add the first smallest significant term. Interactions require both linear parents.
                let additions: Vec<&Vec<usize>> = candidates
                    .iter()
                    .filter(|term| {
                        !terms.contains(term)
                            && (term.len() <= 1 || term.iter().all(|&j| terms.contains(&vec![j])))
                    })
                    .collect();
                // Each trial reads only the weighted columns, the current model, and the basis, so the trials are
                // independent.
                let trials = try_map_ordered(workers, &additions, |_, term| {
                    let basis = basis.as_ref();
                    score_addition(
                        &columns,
                        &target,
                        &terms,
                        &current,
                        basis,
                        term,
                        observations,
                    )
                })?;
                count_trials(&trials, &mut fits, &mut projections);
                // Rank the testable additions by increasing probability. Every ranked probability is finite, and
                // the stable sort keeps the candidate order of equal probabilities, so a tie keeps the first one.
                let mut ranked: Vec<(&Vec<usize>, Trial)> = additions
                    .into_iter()
                    .zip(trials)
                    .filter(|(_, trial)| trial.probability.is_finite())
                    .collect();
                ranked.sort_by(|(_, a), (_, b)| {
                    a.probability
                        .partial_cmp(&b.probability)
                        .unwrap_or(Ordering::Equal)
                });
                // The first ranked candidate with a testable SVD fit decides; a screened candidate is refit first.
                let best_add = first_testable(ranked, &mut fits, |term| {
                    score_addition(
                        &columns,
                        &target,
                        &terms,
                        &current,
                        None,
                        term,
                        observations,
                    )
                })?;
                if let Some((term, probability, fit)) = best_add
                    && probability < self.options.p_enter
                {
                    terms.push(term.clone());
                    current = fit;
                    accepted_moves += 1;
                    record_step(
                        &terms,
                        &mut visited,
                        &mut history,
                        StepwiseAction::Add,
                        term.clone(),
                        probability,
                    )?;
                    continue;
                }
                // Only after additions stop, remove the first largest insignificant eligible term.
                // A linear term stays while an interaction contains it. Each removal is a position in `terms`.
                let removals: Vec<usize> = (0..terms.len())
                    .filter(|&index| {
                        let term = &terms[index];
                        term.len() != 1
                            || !terms
                                .iter()
                                .any(|other| other.len() > 1 && other.contains(&term[0]))
                    })
                    .collect();
                let trials = try_map_ordered(workers, &removals, |_, &index| {
                    let basis = basis.as_ref();
                    score_removal(
                        &columns,
                        &target,
                        &terms,
                        &current,
                        basis,
                        index,
                        observations,
                    )
                })?;
                count_trials(&trials, &mut fits, &mut projections);
                // Rank the testable removals by decreasing probability; a tie keeps the first candidate.
                let mut ranked: Vec<(usize, Trial)> = removals
                    .into_iter()
                    .zip(trials)
                    .filter(|(_, trial)| trial.probability.is_finite())
                    .collect();
                ranked.sort_by(|(_, a), (_, b)| {
                    b.probability
                        .partial_cmp(&a.probability)
                        .unwrap_or(Ordering::Equal)
                });
                // The first ranked candidate with a testable SVD fit decides; a screened candidate is refit first.
                let best_remove = first_testable(ranked, &mut fits, |index| {
                    score_removal(
                        &columns,
                        &target,
                        &terms,
                        &current,
                        None,
                        index,
                        observations,
                    )
                })?;
                if let Some((index, probability, fit)) = best_remove
                    && probability > self.options.p_remove
                {
                    let term = terms.remove(index);
                    current = fit;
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
            diagnostics.screening_projections += projections;
            diagnostics.outputs.push(StepwiseOutputDiagnostics {
                selected_terms: terms.clone(),
                accepted_moves,
                least_squares_fits: fits,
                screening_projections: projections,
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
    /// Return `true`: the fit applies row weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }

    /// Return the count of selected terms, without the intercept, when every output has the same count.
    fn n_predictors(&self) -> Option<usize> {
        self.fitted
            .first()
            .map(|fit| fit.terms.len())
            .filter(|count| self.fitted.iter().all(|fit| fit.terms.len() == *count))
    }
}

impl SurrogateModel for StepwiseLinearSurrogate {
    /// Return the accepted training data of the last fit.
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

    /// Return the weighted column of one term, or the overflow error of [`features`].
    fn checked_column(&self, term: &[usize]) -> Result<Cow<'_, [f64]>> {
        self.column(term).ok_or_else(|| {
            DesignOptError::Numerical(
                "stepwise interaction features overflow float64; scale the design coordinates"
                    .into(),
            )
        })
    }
}

/// Return the weighted design of the ordered terms: the weighted intercept column `sqrt(w)` followed by one
/// weighted column per term, as `sqrt(w_i)` times [`features`] gives it. Return an error for an overflowing product.
fn weighted_design(columns: &WeightedColumns<'_>, terms: &[Vec<usize>]) -> Result<DMatrix<f64>> {
    let rows = columns.samples.nrows();
    let mut design = DMatrix::zeros(rows, 1 + terms.len());
    for i in 0..rows {
        design[(i, 0)] = columns.roots[i];
    }
    for (j, term) in terms.iter().enumerate() {
        design
            .column_mut(j + 1)
            .copy_from_slice(&columns.checked_column(term)?);
    }
    Ok(design)
}

/// Fit raw-coordinate weighted minimum-norm least squares and return SSE, numerical rank, and coefficients.
///
/// Inputs: the weighted candidate columns, the weighted target `sqrt(w) y`, and the ordered terms.
/// The design is [`weighted_design`]. Output: the fit, or an error for an overflowing product or residual.
fn fit_terms(
    columns: &WeightedColumns<'_>,
    target: &DMatrix<f64>,
    terms: &[Vec<usize>],
) -> Result<LeastSquaresFit> {
    let design = weighted_design(columns, terms)?;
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

/// Relative size at or below which the orthogonal part of a column makes it nearly dependent:
/// `2^-26 = sqrt(f64::EPSILON)`, about `1.5e-8`.
///
/// Theory: rounding in the projection of a column of norm `|c|` leaves an error of about `EPSILON * |c|` in its
/// orthogonal part. At this tolerance, that error is still about `sqrt(EPSILON)` times the orthogonal part, so
/// about half of the significant digits remain. Closer to dependence, the SVD rank decides testability.
const DEPENDENCE_TOLERANCE: f64 = 1.0 / 67_108_864.0;

/// Thin QR basis of the current weighted design, for projection screening.
///
/// The current design `X` has `n` rows and `m = 1 + terms` columns, full column rank, and the Householder
/// factorization `X = QR`. Then `(X'X)^-1 = R^-1 R^-T`, so `[(X'X)^-1]_jj` is the squared norm of row `j` of
/// `R^-1`. Its reciprocal is the squared norm of the part of column `j` that is orthogonal to the other columns.
struct ProjectionBasis {
    /// Orthonormal `n x m` columns that span the current design.
    q: DMatrix<f64>,
    /// Current weighted residual `e = sqrt(w) y - X beta` of the SVD coefficients `beta`.
    residual: DVector<f64>,
    /// `[(X'X)^-1]_jj` of each current column `j`, the intercept first.
    inverse_diagonal: Vec<f64>,
    /// Euclidean norm of each current column.
    column_norms: Vec<f64>,
}

impl ProjectionBasis {
    /// Factor the current weighted design. Inputs: the weighted columns, the weighted target, the current terms,
    /// and their SVD fit. Output: the basis, or None when the SVD rank is below the column count or a factor is
    /// not finite; then every candidate of the step is fit by SVD.
    fn new(
        columns: &WeightedColumns<'_>,
        target: &DMatrix<f64>,
        terms: &[Vec<usize>],
        current: &LeastSquaresFit,
    ) -> Option<Self> {
        let width = 1 + terms.len();
        if current.rank != width {
            return None;
        }
        let design = weighted_design(columns, terms).ok()?;
        let beta = DVector::from_iterator(width, current.coefficients.iter().copied());
        let residual = target.column(0) - &design * beta;
        let column_norms: Vec<f64> = design.column_iter().map(|column| column.norm()).collect();
        let factors = design.qr();
        let inverse = factors
            .r()
            .solve_upper_triangular(&DMatrix::identity(width, width))?;
        let inverse_diagonal: Vec<f64> = inverse.row_iter().map(|row| row.norm_squared()).collect();
        let q = factors.q();
        let finite = q.iter().chain(residual.iter()).all(|v| v.is_finite())
            && inverse_diagonal.iter().all(|v| v.is_finite() && *v > 0.0);
        finite.then_some(Self {
            q,
            residual,
            inverse_diagonal,
            column_norms,
        })
    }

    /// Return the squared-error reduction `(q'e)^2` of adding the weighted column `c`, or None when `c` is nearly
    /// dependent on the current columns or the result is not finite.
    ///
    /// The part of `c` orthogonal to the basis is `r = c - Q(Q'c)`, and `q = r / |r|`. A second projection pass
    /// removes the rounding that the first pass leaves in `r`; this is classical Gram-Schmidt with
    /// reorthogonalization, for which two passes are enough.
    fn addition_reduction(&self, column: &[f64]) -> Option<f64> {
        let mut orthogonal = DVector::from_column_slice(column);
        let norm = orthogonal.norm();
        for _ in 0..2 {
            let along = self.q.tr_mul(&orthogonal);
            orthogonal.gemv(-1.0, &self.q, &along, 1.0);
        }
        let length = orthogonal.norm();
        // A NaN length also fails this test, so it falls back to an SVD fit.
        let independent = length > DEPENDENCE_TOLERANCE * norm;
        if !independent {
            return None;
        }
        let reduction = (orthogonal.dot(&self.residual) / length).powi(2);
        reduction.is_finite().then_some(reduction)
    }

    /// Return the squared-error increase `beta_j^2 / [(X'X)^-1]_jj` of removing current column `j` (the intercept
    /// is column zero), or None when that column is nearly dependent on the others or the result is not finite.
    fn removal_increase(&self, column: usize, coefficients: &Array1<f64>) -> Option<f64> {
        let diagonal = self.inverse_diagonal[column];
        let orthogonal = diagonal.sqrt().recip();
        let independent = orthogonal > DEPENDENCE_TOLERANCE * self.column_norms[column];
        if !independent {
            return None;
        }
        let increase = coefficients[column].powi(2) / diagonal;
        increase.is_finite().then_some(increase)
    }
}

/// Score the addition of `term` to the current model by a partial F-test.
///
/// Inputs: the weighted columns and target, the current terms and their SVD fit, the projection basis of
/// [`StepwiseScreening::Projection`] or None, the candidate term, and the positive-weight observation count.
/// Output: the screened probability without a fit, or the probability of an SVD fit with that fit. A missing
/// basis, a nearly dependent column, or a nonfinite projection gives the SVD fit. Without a basis, this is the
/// trial of [`StepwiseScreening::Refit`] and the refit of a ranked candidate.
fn score_addition(
    columns: &WeightedColumns<'_>,
    target: &DMatrix<f64>,
    terms: &[Vec<usize>],
    current: &LeastSquaresFit,
    basis: Option<&ProjectionBasis>,
    term: &[usize],
    observations: usize,
) -> Result<Trial> {
    if let Some(basis) = basis
        && let Some(reduction) = basis.addition_reduction(&columns.checked_column(term)?)
    {
        // The screening assumes one more independent column, so a rank one higher. The SVD refit of a ranked
        // candidate checks that rank; see `first_testable`.
        let larger = ModelEvidence {
            squared_error: (current.squared_error - reduction).max(0.0),
            rank: current.rank + 1,
        };
        let probability = partial_f_probability(current.evidence(), larger, observations)?;
        return Ok(Trial {
            probability,
            fit: None,
        });
    }
    let mut expanded = terms.to_vec();
    expanded.push(term.to_vec());
    let fit = fit_terms(columns, target, &expanded)?;
    let probability = partial_f_probability(current.evidence(), fit.evidence(), observations)?;
    Ok(Trial {
        probability,
        fit: Some(fit),
    })
}

/// Score the removal of `terms[index]` from the current model by a partial F-test.
///
/// Inputs: as for [`score_addition`], with the position of the removed term instead of a candidate term.
/// Output: the screened probability without a fit, or the probability of an SVD fit with that fit. A missing
/// basis, a nearly dependent column, or a nonfinite downdate gives the SVD fit. Without a basis, this is the
/// trial of [`StepwiseScreening::Refit`] and the refit of a ranked candidate.
fn score_removal(
    columns: &WeightedColumns<'_>,
    target: &DMatrix<f64>,
    terms: &[Vec<usize>],
    current: &LeastSquaresFit,
    basis: Option<&ProjectionBasis>,
    index: usize,
    observations: usize,
) -> Result<Trial> {
    // Column zero of the design is the intercept, so term `index` is column `index + 1`.
    if let Some(increase) =
        basis.and_then(|basis| basis.removal_increase(index + 1, &current.coefficients))
    {
        // The screening assumes one independent column less, so a rank one lower. The SVD refit of a ranked
        // candidate checks that rank; see `first_testable`.
        let smaller = ModelEvidence {
            squared_error: current.squared_error + increase,
            rank: current.rank - 1,
        };
        let probability = partial_f_probability(smaller, current.evidence(), observations)?;
        return Ok(Trial {
            probability,
            fit: None,
        });
    }
    let fit = fit_terms(columns, target, &without_term(terms, index))?;
    let probability = partial_f_probability(fit.evidence(), current.evidence(), observations)?;
    Ok(Trial {
        probability,
        fit: Some(fit),
    })
}

/// Return the terms without the term at `index`, in the same order.
fn without_term(terms: &[Vec<usize>], index: usize) -> Vec<Vec<usize>> {
    let mut reduced = terms.to_vec();
    reduced.remove(index);
    reduced
}

/// Add the SVD fits of one step's trials to `fits` and its projection scores to `projections`.
fn count_trials(trials: &[Trial], fits: &mut usize, projections: &mut usize) {
    let refits = trials.iter().filter(|trial| trial.fit.is_some()).count();
    *fits += refits;
    *projections += trials.len() - refits;
}

/// Return the first ranked candidate of one step whose SVD trial is testable, with its probability and SVD fit.
///
/// Inputs: the candidates (terms or term positions) with their trials, ranked best first and with finite
/// probabilities; the SVD fit counter `fits`; and `refit`, which fits the model of one candidate by SVD, as
/// [`StepwiseScreening::Refit`] does. A trial without a fit was scored by projection screening. It is refit, and
/// `fits` counts the refit. Output: the first candidate whose SVD probability is finite, its probability and its
/// fit, or None when no ranked candidate has a testable SVD fit. The caller compares that probability with
/// `p_enter` or `p_remove`, so the refit decides the move on either side of the threshold.
///
/// Behavior: with `Refit`, every ranked trial already holds its SVD fit and a finite probability, so the first
/// candidate returns. With `Projection`, a ranked trial that fell back to an SVD fit returns at once, and a
/// screened trial is refit first. The search goes on to the next ranked candidate only while the refits are
/// untestable. A refit that is testable but misses the threshold ends the search. This is the near-tie tradeoff
/// of [`StepwiseScreening`].
///
/// Theory: a projection score assumes that the new model has the current rank plus or minus one. The SVD fit
/// keeps only the singular values above `EPSILON * max(rows, columns)` times the largest one, the numerical rank
/// cutoff. A new column that is much larger than the current columns raises that cutoff and can discard a small
/// direction of the current design. Then the SVD rank of the expanded model does not grow, and its partial F-test
/// has no added degrees of freedom: the trial is untestable. Refit mode skips the same untestable trial. The
/// search skips it too, so Projection does not stop where Refit accepts another significant addition. A removal
/// cannot raise the cutoff, because the singular values of a design without one column interlace with those of
/// the full design. Its refit rank is one lower, except where a singular value lies at the rounding of the cutoff.
fn first_testable<C: Copy>(
    ranked: Vec<(C, Trial)>,
    fits: &mut usize,
    mut refit: impl FnMut(C) -> Result<Trial>,
) -> Result<Option<(C, f64, LeastSquaresFit)>> {
    for (candidate, mut trial) in ranked {
        if trial.fit.is_none() {
            *fits += 1;
            trial = refit(candidate)?;
        }
        if let Some(fit) = trial.fit
            && trial.probability.is_finite()
        {
            return Ok(Some((candidate, trial.probability, fit)));
        }
    }
    Ok(None)
}

/// Compute the upper-tail probability of an estimable partial F-test. Untestable comparisons return NaN.
///
/// Inputs: the squared errors and numerical ranks of the smaller and the larger nested model, and the
/// positive-weight observation count `n`. The test uses `q = rank_large - rank_small` and `n - rank_large`
/// degrees of freedom.
fn partial_f_probability(
    smaller: ModelEvidence,
    larger: ModelEvidence,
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
