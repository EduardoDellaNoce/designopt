//! Optimize quantities of interest and performance scores of bottom-up mappings.
//!
//! Behavior: a mapping returns performance and physical-feasibility measures (or deficits) for
//! full design rows. Caller mappers turn these measures into objective columns and constraint
//! residuals. The workflows build a free-coordinate problem from them, solve it with
//! `workflow::solve` (or Pareto search), and qualify the returned design against its raw response.
//!
//! Adapter rules. A row with `+inf` in a measure is *rejected*: the mappers never see it, it gets
//! the finite objective placeholder `1.0` and the residual placeholder `0.0`, and one extra
//! inequality, the *rejection column*, is `+1` for it and `-1` otherwise. A placeholder is adapter
//! data, not a prediction, so it never makes a design feasible: the final check reads the raw
//! response. A `-inf` measure marks an inactive requirement and does not reject. A mapped
//! inequality may be `-inf` only in a row whose raw measures hold `-inf`; it reaches the solver as
//! `-1`. The objective and the constraint adapters share one response cache. Only an identical
//! free-coordinate request matrix reuses a response, and the cache keeps the most recently used
//! `response_cache_size` requests (least-recently-used eviction). Noisy mode never reuses.
//!
//! Theory: the cache assumes a deterministic mapping, so a reused response is the response a new
//! call would give. The rejection column keeps the rejection signal independent of the mapper
//! choice, so a solver that ranks constraints sees every rejected row as infeasible. Success does
//! not certify a global optimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use designopt_core::{
    BadScorePolicy, BottomUpMapping, DeficitScore, DeficitScoringPolicy, DesignBox,
    DesignEvaluator, DesignOptError, GoodScorePolicy, Result, finite_solver_residuals,
    score_deficits_with_callbacks,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::dispatch::{
    ParetoSolver, PointProblem, PointSolver, SolveResult, SolverDetails, SolverSelection,
    WorkflowOptions, solve,
};
use crate::accounting::{EvaluationBudget, EvaluationLedger};
use crate::bayesian::BayesianOptimizationResult;
use crate::constrained::{
    ConstraintCallback, ConstraintResiduals, DEFAULT_CONSTRAINT_TOLERANCE, NonlinearConstraints,
};
use crate::hypervolume::pareto_hypervolume_with_options;
use crate::merit::{EvaluationOptions, ObjectiveEvaluator, merit_record};
use crate::population::{
    FeasibleParetoResult, MultiObjective, ParetoProblem, merit_term_names,
    pareto_search_with_domain,
};
use crate::{OptimizationStatus, PointBounds};

/// Map performance and physical-feasibility measures of usable rows to output columns.
///
/// Inputs: the two measure matrices of the usable (nonrejected) rows, one design per row. Output:
/// one row per input row. A zero-row call learns the output width; there, a `(0, 0)` objective
/// output means one column. The extra mapper arguments of DesignOptPy become closure state.
pub type QuantityMapper<'a> =
    dyn FnMut(ArrayView2<'_, f64>, ArrayView2<'_, f64>) -> Result<Array2<f64>> + 'a;

/// Map performance and physical-feasibility measures of usable rows to both residual groups.
///
/// Inputs: the two measure matrices of the usable rows, as for `QuantityMapper`. Output: the
/// inequality residuals and the equality residuals, each with one row per input row. A group with
/// zero columns is an absent group, whatever its row count. One call serves both groups, so a
/// model that computes both from shared intermediate values runs that computation once.
pub type CombinedQuantityMapper<'a> =
    dyn FnMut(ArrayView2<'_, f64>, ArrayView2<'_, f64>) -> Result<(Array2<f64>, Array2<f64>)> + 'a;

/// Hold the mappers of a mapped workflow: one objective and optional constraint residuals.
///
/// The constraint residuals come either from the separate `inequality` and `equality` mappers or
/// from the one `combined` mapper. Both forms together are an input error before any mapping call
/// (`"combined constraint mappers cannot be mixed with separate inequality or equality mappers"`),
/// because one of them would be an unused input.
pub struct QuantityMappers<'a> {
    /// Objective columns. Values of usable rows must be finite; at least one column.
    pub objective: &'a mut QuantityMapper<'a>,
    /// Inequality residuals, feasible when `<= 0`. Finite, or `-inf` with raw `-inf` provenance.
    pub inequality: Option<&'a mut QuantityMapper<'a>>,
    /// Equality residuals, feasible when `0`. Finite.
    pub equality: Option<&'a mut QuantityMapper<'a>>,
    /// Both residual groups from one call per batch, in place of `inequality` and `equality`.
    /// Each group follows the rules of its separate mapper; a group with zero columns is absent.
    /// DesignOptPy has the same keyword.
    pub combined: Option<&'a mut CombinedQuantityMapper<'a>>,
}

impl QuantityMappers<'_> {
    /// Reject a combined constraint mapper together with a separate one, before any mapping call.
    ///
    /// Error: `InvalidInput("combined constraint mappers cannot be mixed with separate inequality
    /// or equality mappers")`.
    fn check(&self) -> Result<()> {
        if self.combined.is_some() && (self.inequality.is_some() || self.equality.is_some()) {
            return input_error(
                "combined constraint mappers cannot be mixed with separate inequality or equality mappers",
            );
        }
        Ok(())
    }
}

/// Select which mapping responses a mapped result keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResponseRetention {
    /// Keep no response record, `"none"`.
    None,
    /// Keep the first and the most recent record, `"metrics"`. This is the default.
    #[default]
    Metrics,
    /// Keep every record, up to `maximum_response_records`, `"all"`.
    All,
}

impl ResponseRetention {
    /// Return the name that DesignOptPy `response_retention` uses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Metrics => "metrics",
            Self::All => "all",
        }
    }

    /// Return the policy that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["none", "metrics", "all"]) {
            Some("none") => Some(Self::None),
            Some("metrics") => Some(Self::Metrics),
            Some("all") => Some(Self::All),
            _ => None,
        }
    }
}

/// Configure the shared parts of the three mapped workflows.
#[derive(Clone, Debug)]
pub struct MappedOptions {
    /// One flag per design variable; true keeps the coordinate at its initial value. `None` fixes none.
    pub fixed_variables: Option<Vec<bool>>,
    /// Retained response records. Default `Metrics`.
    pub response_retention: ResponseRetention,
    /// Positive cap on retained records in `All` mode; the newest records stay. `None` keeps all.
    pub maximum_response_records: Option<usize>,
    /// Cap on the solver callback rows, objective and constraint rows together. The final
    /// observation after the solve is not a solver callback, so the budget does not limit it.
    pub evaluation_budget: EvaluationBudget,
    /// Disable response reuse and qualify the returned design with one fresh observation. Default false.
    pub noisy_repeat_evaluations: bool,
    /// Positive number of distinct request matrices that the response cache keeps. Default 1.
    pub response_cache_size: usize,
}

impl Default for MappedOptions {
    /// Use the DesignOptPy defaults: no fixed coordinate, `Metrics`, no record cap, no budget,
    /// deterministic mode, and a one-request cache.
    fn default() -> Self {
        Self {
            fixed_variables: None,
            response_retention: ResponseRetention::Metrics,
            maximum_response_records: None,
            evaluation_budget: EvaluationBudget::default(),
            noisy_repeat_evaluations: false,
            response_cache_size: 1,
        }
    }
}

impl MappedOptions {
    /// Check the record cap and the cache size. Error: `InvalidInput` for a zero value.
    fn validate(&self) -> Result<()> {
        if self.maximum_response_records == Some(0) {
            return input_error("maximum_response_records must be positive when supplied");
        }
        if self.response_cache_size == 0 {
            return input_error("response_cache_size must be positive");
        }
        Ok(())
    }
}

/// Options of `optimize_quantities_of_interest`.
#[derive(Clone, Debug, Default)]
pub struct QuantityOptions {
    /// Shared mapped-workflow options.
    pub mapped: MappedOptions,
    /// Finite nonnegative residual allowance of the noisy final check. `None` uses the tolerance
    /// of the solver verdict: the `constraint_tolerance` that a Bayesian record states, else the
    /// constraint tolerance of the free problem, `DEFAULT_CONSTRAINT_TOLERANCE`.
    pub constraint_tolerance: Option<f64>,
    /// Merit policy of the solver objective. The default minimizes the only objective column, or
    /// the row sum of several columns.
    pub evaluation: EvaluationOptions,
}

/// Options of `optimize_quantities_of_interest_pareto`.
#[derive(Clone, Debug, Default)]
pub struct ParetoQuantityOptions {
    /// Shared mapped-workflow options.
    pub mapped: MappedOptions,
    /// Finite nonnegative residual allowance of the noisy archive check. `None` uses
    /// `DEFAULT_CONSTRAINT_TOLERANCE`.
    pub constraint_tolerance: Option<f64>,
    /// Pareto search options, domain policies, and seed. `options.evaluation_ledger` must stay `None`.
    pub pareto: ParetoSolver,
}

/// Options of `optimize_performance_score`.
#[derive(Clone, Debug)]
pub struct PerformanceScoreOptions {
    /// Shared mapped-workflow options.
    pub mapped: MappedOptions,
    /// Positive finite weight of each performance deficit: one value, or one per requirement.
    pub performance_weight: Array1<f64>,
    /// Positive finite weight of each physical deficit residual: one value, or one per requirement.
    pub physical_feasibility_weight: Array1<f64>,
    /// Score rule of rows whose performance requirements all hold. Default `GeometricMean`.
    pub score_good: GoodScorePolicy,
    /// Score rule of rows with a violated performance requirement. Default `EuclideanNorm`.
    pub score_bad: BadScorePolicy,
    /// Merit policy of the solver objective.
    pub evaluation: EvaluationOptions,
}

impl Default for PerformanceScoreOptions {
    /// Use unit weights, the default score rules, and the default merit policy.
    fn default() -> Self {
        Self {
            mapped: MappedOptions::default(),
            performance_weight: array![1.0],
            physical_feasibility_weight: array![1.0],
            score_good: GoodScorePolicy::GeometricMean,
            score_bad: BadScorePolicy::EuclideanNorm,
            evaluation: EvaluationOptions::default(),
        }
    }
}

/// Optional caller score functions of `optimize_performance_score`; each replaces its named rule.
#[derive(Default)]
pub struct PerformanceScorers<'a> {
    /// Score of rows whose performance requirements all hold.
    pub score_good: Option<&'a mut dyn DeficitScore>,
    /// Score of rows with a violated performance requirement.
    pub score_bad: Option<&'a mut dyn DeficitScore>,
}

/// Keep one uncached mapping call: the full designs and their two measure groups.
#[derive(Clone, Debug)]
pub struct ResponseRecord {
    /// Full design rows, fixed coordinates restored.
    pub designs: Array2<f64>,
    /// Performance measures (or deficits), one row per design.
    pub performance: Array2<f64>,
    /// Physical-feasibility measures (or deficits), one row per design.
    pub physical_feasibility: Array2<f64>,
}

/// Return a qualified scalar solve of a mapped problem with its mapping evidence.
#[derive(Clone, Debug)]
pub struct MappedOptimizationResult {
    /// Returned full design, fixed coordinates restored.
    pub design: Array1<f64>,
    /// Objective of the returned design: `+inf` for a rejected observation; in noisy mode the
    /// solver-scale objective of the fresh observation; `None` when no design was evaluated.
    /// Otherwise it equals `optimization.objective_value`.
    pub objective: Option<f64>,
    /// Solve result of the free-coordinate problem, with the final qualification applied.
    /// `solver_status` keeps the termination of the solver run. A non-Bayesian result also
    /// reports the qualified objective in `objective_value`. A Bayesian result
    /// (`SolverDetails::Bayesian`) reports `+inf` for a rejected design and otherwise keeps the
    /// objective of its selected observation, because its record identifies that observation by
    /// index. A failed qualification also sets `useful_completion = false` in its record.
    pub optimization: SolveResult,
    /// Response records selected by `response_retention`.
    pub evaluations: Vec<ResponseRecord>,
    /// Model rows of uncached requests, the final observation included.
    pub number_of_evaluations: usize,
    /// Retention policy of `evaluations`.
    pub response_retention: ResponseRetention,
    /// True when the record cap dropped an earlier record.
    pub responses_truncated: bool,
    /// Mapping record that qualified the returned design, or `None` without an evaluated design.
    /// `None` also for a deterministic Bayesian result: its `selected_observation_index`
    /// identifies the qualifying observation without a new model row, and `ResponseRetention::All`
    /// keeps the mapping record of the batch that holds it.
    pub final_evaluation: Option<ResponseRecord>,
}

/// Return a qualified Pareto archive of a mapped problem with its mapping evidence.
#[derive(Clone, Debug)]
pub struct MappedParetoResult {
    /// Full archive designs, fixed coordinates restored, one design per row.
    pub designs: Array2<f64>,
    /// Objective rows of the archive; `+inf` rows for rejected designs; fresh rows in noisy mode.
    pub objectives: Array2<f64>,
    /// True for an archive row that the model rejected.
    pub rejected: Array1<bool>,
    /// True for an archive row that passed the final check of its observation.
    pub final_feasible: Array1<bool>,
    /// Mapped-level status after the archive check.
    pub status: OptimizationStatus,
    /// True only when Pareto search succeeded and every archive row passed its final check.
    pub success: bool,
    /// `Some(false)` after a failed row, `None` when the archive check of the search was
    /// unavailable, otherwise `Some(true)` for a nonempty archive.
    pub feasible: Option<bool>,
    /// Hypervolume of the returned archive rows, when a target is set.
    pub final_hypervolume: Option<f64>,
    /// Human-readable qualification evidence.
    pub message: String,
    /// Native Pareto search result, unchanged.
    pub optimization: FeasibleParetoResult,
    /// Response records selected by `response_retention`.
    pub evaluations: Vec<ResponseRecord>,
    /// Observation of the archive used for the final check, or `None` for an empty archive.
    pub final_evaluation: Option<ResponseRecord>,
    /// Model rows of uncached requests, the archive observation included.
    pub number_of_evaluations: usize,
    /// Retention policy of `evaluations`.
    pub response_retention: ResponseRetention,
    /// True when the record cap dropped an earlier record.
    pub responses_truncated: bool,
}

/// Return the two measure groups of full design rows, one response row per design.
type ResponseSource<'a> = dyn FnMut(ArrayView2<'_, f64>) -> Result<(Array2<f64>, Array2<f64>)> + 'a;

/// Identify one request matrix exactly: its shape and the bits of its values, `-0.0` as `+0.0`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CacheKey {
    /// Request rows.
    rows: usize,
    /// Request columns.
    columns: usize,
    /// Bits of `x + 0.0` for every entry, in row order.
    bits: Vec<u64>,
}

impl CacheKey {
    /// Build the key of a finite request matrix.
    fn new(points: ArrayView2<'_, f64>) -> Self {
        Self {
            rows: points.nrows(),
            columns: points.ncols(),
            bits: points.iter().map(|value| (value + 0.0).to_bits()).collect(),
        }
    }
}

/// Keep the responses of recent requests and the retained records of a mapped workflow.
struct ResponseCache<'a> {
    /// Mapping or evaluator call on full designs.
    response: &'a mut ResponseSource<'a>,
    /// Full design that supplies the fixed coordinates.
    reference: Array1<f64>,
    /// Indices of the free coordinates, in coordinate order.
    free: Vec<usize>,
    /// True disables reuse.
    noisy: bool,
    /// Positive number of stored requests.
    capacity: usize,
    /// Stored responses, least recently used first.
    store: VecDeque<(CacheKey, Rc<ResponseRecord>)>,
    /// Retained records.
    history: VecDeque<ResponseRecord>,
    /// Retention policy.
    retention: ResponseRetention,
    /// Record cap of `All` mode.
    maximum_records: Option<usize>,
    /// Model rows of uncached requests.
    number_of_evaluations: usize,
    /// True when the cap dropped a record.
    responses_truncated: bool,
}

impl ResponseCache<'_> {
    /// Restore the fixed coordinates of free design rows.
    fn expand(&self, free: ArrayView2<'_, f64>) -> Array2<f64> {
        let mut full = Array2::zeros((free.nrows(), self.reference.len()));
        for (mut target, row) in full.rows_mut().into_iter().zip(free.rows()) {
            target.assign(&self.reference);
            for (column, &index) in self.free.iter().enumerate() {
                target[index] = row[column];
            }
        }
        full
    }

    /// Return the response of free design rows, from the store when an identical request is there.
    ///
    /// `fresh` (or noisy mode) always calls the mapping. A new response is stored (deterministic
    /// mode) and retained by the retention policy; its rows count in `number_of_evaluations`.
    /// Error: `Evaluation` when the mapping returns another row count; mapping errors propagate.
    fn evaluate(&mut self, free: ArrayView2<'_, f64>, fresh: bool) -> Result<Rc<ResponseRecord>> {
        let key = CacheKey::new(free);
        if !(fresh || self.noisy)
            && let Some(position) = self.store.iter().position(|(stored, _)| *stored == key)
        {
            let entry = self
                .store
                .remove(position)
                .expect("the position comes from the store");
            let record = Rc::clone(&entry.1);
            self.store.push_back(entry);
            return Ok(record);
        }
        let designs = self.expand(free);
        let (performance, physical_feasibility) = (self.response)(designs.view())?;
        if performance.nrows() != designs.nrows() || physical_feasibility.nrows() != designs.nrows()
        {
            return Err(DesignOptError::Evaluation(
                "mapping must return one response row per design".into(),
            ));
        }
        let record = Rc::new(ResponseRecord {
            designs,
            performance,
            physical_feasibility,
        });
        if !self.noisy {
            // A fresh observation replaces the stored response of the same request.
            self.store.retain(|(stored, _)| *stored != key);
            self.store.push_back((key, Rc::clone(&record)));
            if self.store.len() > self.capacity {
                self.store.pop_front();
            }
        }
        self.number_of_evaluations += record.designs.nrows();
        match self.retention {
            ResponseRetention::None => {}
            ResponseRetention::Metrics => {
                if self.history.len() < 2 {
                    self.history.push_back((*record).clone());
                } else if let Some(last) = self.history.back_mut() {
                    *last = (*record).clone();
                }
            }
            ResponseRetention::All => {
                self.history.push_back((*record).clone());
                if self
                    .maximum_records
                    .is_some_and(|limit| self.history.len() > limit)
                {
                    self.history.pop_front();
                    self.responses_truncated = true;
                }
            }
        }
        Ok(record)
    }
}

/// Name the output kind of a mapper, for its rules and messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Objective columns: placeholder `1.0`, at least one column.
    Objective,
    /// Inequality residuals: placeholder `0.0`, `-inf` with raw provenance.
    Inequality,
    /// Equality residuals: placeholder `0.0`, finite.
    Equality,
}

impl Kind {
    /// Return the mapper name used in messages.
    const fn name(self) -> &'static str {
        match self {
            Self::Objective => "objective",
            Self::Inequality => "inequality",
            Self::Equality => "equality",
        }
    }
}

/// Hold the cache, the mappers, and the learned output widths that all adapters share.
struct MappedState<'s, 'm> {
    /// Shared response cache.
    cache: ResponseCache<'s>,
    /// Caller or workflow mappers.
    mappers: &'s mut QuantityMappers<'m>,
    /// Learned output widths of the objective, inequality, and equality mappers.
    widths: [Option<usize>; 3],
}

impl MappedState<'_, '_> {
    /// Return the rows of a response without `+inf` in any measure.
    fn usable(record: &ResponseRecord) -> Vec<bool> {
        record
            .performance
            .rows()
            .into_iter()
            .zip(record.physical_feasibility.rows())
            .map(|(performance, physical)| {
                !performance
                    .iter()
                    .chain(physical.iter())
                    .any(|value| *value == f64::INFINITY)
            })
            .collect()
    }

    /// Return the indices of the usable rows of a response.
    fn usable_rows(record: &ResponseRecord) -> Vec<usize> {
        let usable = Self::usable(record);
        (0..usable.len()).filter(|&row| usable[row]).collect()
    }

    /// Apply one separate mapper to the usable rows of a response and fill rejected rows with
    /// placeholders.
    ///
    /// The mapper runs once with the usable rows, or not at all when no row is usable and its
    /// width is known. Its output then follows the rules of `solver_values`.
    /// Errors (`Evaluation`): see rules A3 to A7 in the module documentation.
    fn mapped_values(&mut self, record: &ResponseRecord, kind: Kind) -> Result<Array2<f64>> {
        let rows = Self::usable_rows(record);
        let values = if rows.is_empty() && self.widths[kind as usize].is_some() {
            None
        } else {
            let performance = record.performance.select(Axis(0), &rows);
            let physical = record.physical_feasibility.select(Axis(0), &rows);
            let mapper: &mut QuantityMapper<'_> = match kind {
                Kind::Objective => &mut *self.mappers.objective,
                Kind::Inequality => self
                    .mappers
                    .inequality
                    .as_deref_mut()
                    .expect("an inequality mapper exists for its kind"),
                Kind::Equality => self
                    .mappers
                    .equality
                    .as_deref_mut()
                    .expect("an equality mapper exists for its kind"),
            };
            let mut values = mapper(performance.view(), physical.view())?;
            if rows.is_empty() && kind == Kind::Objective && values.dim() == (0, 0) {
                values = Array2::zeros((0, 1));
            }
            Some(values)
        };
        self.solver_values(record, &rows, values, kind)
    }

    /// Apply the combined mapper once to the usable rows of a response and return both groups.
    ///
    /// The mapper runs once with the usable rows. With no usable row it runs once with zero-row
    /// matrices while either width is unknown, so one call learns both widths, and not at all
    /// when both widths are known. A group with zero columns is an absent group, whatever its row
    /// count (the form of an absent group of DesignOptPy). Each group then follows the rules of its
    /// separate mapper (`solver_values`), so both forms share one rule set.
    fn combined_values(&mut self, record: &ResponseRecord) -> Result<(Array2<f64>, Array2<f64>)> {
        let rows = Self::usable_rows(record);
        let known = self.widths[Kind::Inequality as usize].is_some()
            && self.widths[Kind::Equality as usize].is_some();
        let (inequality, equality) = if rows.is_empty() && known {
            (None, None)
        } else {
            let performance = record.performance.select(Axis(0), &rows);
            let physical = record.physical_feasibility.select(Axis(0), &rows);
            let mapper = self
                .mappers
                .combined
                .as_deref_mut()
                .expect("a combined mapper exists for the combined form");
            let (inequality, equality) = mapper(performance.view(), physical.view())?;
            let present = |group: Array2<f64>| {
                if group.ncols() == 0 {
                    Array2::zeros((rows.len(), 0))
                } else {
                    group
                }
            };
            (Some(present(inequality)), Some(present(equality)))
        };
        Ok((
            self.solver_values(record, &rows, inequality, Kind::Inequality)?,
            self.solver_values(record, &rows, equality, Kind::Equality)?,
        ))
    }

    /// Check mapper output of the usable rows and fill rejected rows with placeholders.
    ///
    /// Inputs: the response, the indices of its usable rows, the mapper output for these rows
    /// (`None` when no mapper ran: no usable row and a known width), and the output kind.
    /// Output: finite values with one row per response row; inequality `-inf` becomes `-1`.
    /// Errors (`Evaluation`, rules A4 to A7): another row count, an objective without columns, a
    /// nonfinite value (inequalities accept `-inf` only with a raw `-inf` response in the same
    /// row), and a changed width. A checked output fixes the width of its kind.
    fn solver_values(
        &mut self,
        record: &ResponseRecord,
        rows: &[usize],
        values: Option<Array2<f64>>,
        kind: Kind,
    ) -> Result<Array2<f64>> {
        let slot = kind as usize;
        let name = kind.name();
        let values = match values {
            None => Array2::zeros((0, self.widths[slot].unwrap_or(0))),
            Some(values) => {
                if values.nrows() != rows.len() {
                    return evaluation_error(format!(
                        "mapped {name} must return one row per usable design"
                    ));
                }
                if kind == Kind::Objective && values.ncols() == 0 {
                    return evaluation_error(
                        "mapped objective must contain at least one output column".into(),
                    );
                }
                if values.iter().any(|value| {
                    value.is_nan()
                        || *value == f64::INFINITY
                        || (kind != Kind::Inequality && *value == f64::NEG_INFINITY)
                }) {
                    return evaluation_error(format!(
                        "mapped {name} must return finite values for usable designs"
                    ));
                }
                if kind == Kind::Inequality {
                    // Row-level provenance: a mapped -inf needs a raw -inf response in the same row.
                    for (values_row, &row) in values.rows().into_iter().zip(rows) {
                        let raw_inactive = record
                            .performance
                            .row(row)
                            .iter()
                            .chain(record.physical_feasibility.row(row).iter())
                            .any(|value| *value == f64::NEG_INFINITY);
                        if values_row.iter().any(|value| *value == f64::NEG_INFINITY)
                            && !raw_inactive
                        {
                            return evaluation_error(
                                "mapped inequality -inf requires a raw -inf response in the same row"
                                    .into(),
                            );
                        }
                    }
                }
                if self.widths[slot].is_some_and(|width| width != values.ncols()) {
                    return evaluation_error(format!(
                        "mapped {name} must preserve its declared output width"
                    ));
                }
                self.widths[slot] = Some(values.ncols());
                values
            }
        };
        let values = if kind == Kind::Inequality {
            finite_solver_residuals(values.view(), None)?
        } else {
            values
        };
        let placeholder = if kind == Kind::Objective { 1.0 } else { 0.0 };
        let mut result =
            Array2::from_elem((record.performance.nrows(), values.ncols()), placeholder);
        for (source, &row) in rows.iter().enumerate() {
            result.row_mut(row).assign(&values.row(source));
        }
        Ok(result)
    }

    /// Return the solver inequality residuals (rejection column last) and equality residuals.
    fn constraint_values(&mut self, record: &ResponseRecord) -> Result<(Array2<f64>, Array2<f64>)> {
        let rows = record.designs.nrows();
        let (inequality, equality) = if self.mappers.combined.is_some() {
            self.combined_values(record)?
        } else {
            let inequality = if self.mappers.inequality.is_some() {
                self.mapped_values(record, Kind::Inequality)?
            } else {
                Array2::zeros((rows, 0))
            };
            let equality = if self.mappers.equality.is_some() {
                self.mapped_values(record, Kind::Equality)?
            } else {
                Array2::zeros((rows, 0))
            };
            (inequality, equality)
        };
        let mut residuals = Array2::zeros((rows, inequality.ncols() + 1));
        for (row, usable) in Self::usable(record).into_iter().enumerate() {
            let mut target = residuals.row_mut(row);
            for (column, value) in inequality.row(row).iter().enumerate() {
                target[column] = *value;
            }
            target[inequality.ncols()] = if usable { -1.0 } else { 1.0 };
        }
        Ok((residuals, equality))
    }
}

/// Present the mapped objective columns to a solver as a vector objective that accepts row batches.
struct ObjectiveAdapter<'r, 's, 'm> {
    /// Shared state.
    state: &'r RefCell<MappedState<'s, 'm>>,
    /// Minimum column count: two for Pareto search, one otherwise.
    minimum_columns: usize,
}

impl MultiObjective for ObjectiveAdapter<'_, '_, '_> {
    /// Return the objective row of one design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        Ok(self
            .evaluate_rows(point.insert_axis(Axis(0)))?
            .row(0)
            .to_owned())
    }

    /// Send every batch in one call, so one batch is one mapping request.
    fn accepts_row_batches(&self) -> bool {
        true
    }

    /// Return the objective rows of free design rows through the shared cache.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let mut state = self.state.borrow_mut();
        let record = state.cache.evaluate(points, false)?;
        let values = state.mapped_values(&record, Kind::Objective)?;
        if values.ncols() < self.minimum_columns {
            return evaluation_error(
                "mapped Pareto optimization requires at least two objective columns".into(),
            );
        }
        Ok(values)
    }
}

/// Present the mapped residuals to a solver as a constraint callback that accepts row batches.
struct ConstraintAdapter<'r, 's, 'm> {
    /// Shared state.
    state: &'r RefCell<MappedState<'s, 'm>>,
}

impl ConstraintCallback for ConstraintAdapter<'_, '_, '_> {
    /// Return the residuals of one design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        let mut records = self.evaluate_rows(point.insert_axis(Axis(0)))?;
        Ok(records.remove(0))
    }

    /// Send every batch in one call.
    fn accepts_row_batches(&self) -> bool {
        true
    }

    /// Return one residual record per free design row through the shared cache.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<ConstraintResiduals>> {
        let mut state = self.state.borrow_mut();
        let record = state.cache.evaluate(points, false)?;
        let (inequality, equality) = state.constraint_values(&record)?;
        inequality
            .rows()
            .into_iter()
            .zip(equality.rows())
            .map(|(c, h)| ConstraintResiduals::new(c.to_owned(), h.to_owned()))
            .collect()
    }
}

/// Inputs of a mapped workflow after validation.
struct WorkflowInputs {
    /// Full start design: one row, or zero rows for an empty start.
    initial: Array2<f64>,
    /// Full lower bounds.
    lower: Array1<f64>,
    /// Full upper bounds.
    upper: Array1<f64>,
    /// Indices of the free coordinates.
    free: Vec<usize>,
}

impl WorkflowInputs {
    /// Return the free-coordinate start rows.
    fn free_initial(&self) -> Array2<f64> {
        self.initial.select(Axis(1), &self.free)
    }

    /// Return the bounds of the free coordinates.
    fn free_bounds(&self) -> Result<PointBounds> {
        PointBounds::new(
            self.lower.select(Axis(0), &self.free),
            self.upper.select(Axis(0), &self.free),
        )
    }

    /// Return the full design that supplies the fixed coordinates.
    fn reference(&self) -> Array1<f64> {
        if self.initial.nrows() > 0 {
            self.initial.row(0).to_owned()
        } else {
            Array1::zeros(self.lower.len())
        }
    }
}

/// Validate the start, the bounds, and the fixed mask of a mapped workflow (DesignOptPy rules).
///
/// Errors (`InvalidInput`): more than one start row; an empty start without bounds of every
/// variable, or with a fixed variable; a mask of another length; every variable fixed; bounds of
/// another length than every variable or the free variables; unordered bounds; a start outside them.
fn workflow_inputs(
    initial_design: ArrayView2<'_, f64>,
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    fixed_variables: Option<&[bool]>,
) -> Result<WorkflowInputs> {
    let initial = if initial_design.nrows() == 0 {
        let width = if initial_design.ncols() > 0 {
            initial_design.ncols()
        } else {
            lower.len()
        };
        if lower.len() != width || upper.len() != width || width == 0 {
            return input_error("an empty initial design requires bounds for every variable");
        }
        if fixed_variables.is_some_and(|mask| mask.iter().any(|&fixed| fixed)) {
            return input_error(
                "fixed variables require an initial design containing their values",
            );
        }
        Array2::zeros((0, width))
    } else if initial_design.nrows() != 1 {
        return input_error("mapped optimization requires one initial design or an empty start");
    } else {
        initial_design.to_owned()
    };
    let dimension = initial.ncols();
    let fixed = fixed_variables.map_or_else(|| vec![false; dimension], <[bool]>::to_vec);
    if fixed.len() != dimension {
        return input_error("fixed_variables must be one boolean per design variable");
    }
    let free: Vec<usize> = (0..dimension).filter(|&index| !fixed[index]).collect();
    if free.is_empty() {
        return input_error("at least one design variable must remain free");
    }
    let (full_lower, full_upper) = if lower.len() == dimension && upper.len() == dimension {
        (lower.to_owned(), upper.to_owned())
    } else if lower.len() == free.len() && upper.len() == free.len() && initial.nrows() == 1 {
        let mut full_lower = initial.row(0).to_owned();
        let mut full_upper = initial.row(0).to_owned();
        for (column, &index) in free.iter().enumerate() {
            full_lower[index] = lower[column];
            full_upper[index] = upper[column];
        }
        (full_lower, full_upper)
    } else {
        return input_error(
            "bounds must contain either every variable or only the non-fixed variables",
        );
    };
    let bounds = PointBounds::new(full_lower.clone(), full_upper.clone())?;
    if initial.rows().into_iter().any(|row| !bounds.contains(row)) {
        return input_error("initial_design must lie inside the supplied bounds");
    }
    Ok(WorkflowInputs {
        initial,
        lower: full_lower,
        upper: full_upper,
        free,
    })
}

/// Check a final-check tolerance: finite and nonnegative when supplied.
fn checked_tolerance(constraint_tolerance: Option<f64>) -> Result<()> {
    if constraint_tolerance.is_some_and(|value| !value.is_finite() || value < 0.0) {
        return input_error("constraint_tolerance must be finite and nonnegative");
    }
    Ok(())
}

/// Check score and residual weights: one or more positive finite values.
fn checked_weights(weights: &Array1<f64>) -> Result<()> {
    if weights.is_empty()
        || weights
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return input_error("deficit weights must be positive finite scalars or matching vectors");
    }
    Ok(())
}

/// Optimize scalar quantities of interest of a bottom-up mapping over the free coordinates.
///
/// # Inputs and outputs
///
/// - `mapping` returns performance and physical-feasibility measures of full design rows.
/// - `initial_design`: one full design row, or zero rows (an empty start, for population and
///   sampling solvers). `lower`, `upper`: bounds of every variable, or of the free variables only.
/// - `mappers`: the objective mapper and optional inequality and equality mappers, or one
///   combined mapper that returns both residual groups in one call per batch.
/// - `solver`: a native solver (SQP by default) or a `CustomSolver`; `solve` runs it with
///   `WorkflowOptions::default()`. A custom solver that calls `workflow::solve` with its own
///   `WorkflowOptions` adds logging, best-feasible selection, or refinement.
/// - `options`: the shared mapped options, the noisy-check tolerance, and the merit policy.
///
/// The output holds the full design, the reported objective, the qualified solve result, the
/// retained responses, the model row count, and the qualifying mapping record.
///
/// Errors: `InvalidInput` for invalid inputs (before any model call), also a combined mapper
/// together with a separate one, and a population or sampling solver whose
/// `PopulationFeasibilityOptions::evaluation` sets a merit term or a scalarizer, because the run
/// minimizes the merit of `options.evaluation` only, as DesignOptPy does; `Evaluation` for a
/// mapper output that breaks the adapter rules. Callback errors propagate.
///
/// # Algorithm and limits
///
/// The free problem has the mapped objective (rejected rows give `1.0`), one constraint source
/// with the mapped residuals and the rejection column (rejected rows give `0.0` and `+1`), the
/// free bounds, and the budget. The solver objective is the merit of `options.evaluation`; with a
/// constraint term it reads a second constraint adapter on the same cache, so in deterministic
/// mode these reads are cache hits. In noisy mode they are fresh model rows that count in
/// `number_of_evaluations` but not in `optimization.counts` (DesignOptPy counts them as
/// constraint rows).
///
/// Qualification. Without an evaluated design, nothing is observed and `objective` is `None`.
/// Deterministic mode observes the returned design through the cache (a cache hit when the solver
/// requested exactly that design); a rejected observation gives `RejectedDesign`, objective `+inf`,
/// and `feasible == Some(false)`. Noisy mode observes the returned design once more: rejection
/// gives `RejectedDesign`; a mapped residual (without the rejection column) above the tolerance
/// gives `FinalFeasibilityFailed`; an `ObjectiveThreshold` stop whose fresh objective misses the
/// threshold gives `FinalObjectiveThresholdFailed`. The reported objective is then the merit of
/// the fresh observation. A failed check sets `success == false`; `solver_status` keeps the run
/// termination. The cache assumes a deterministic mapping. Success does not certify a global optimum.
///
/// Bayesian results. A result whose `details` is `SolverDetails::Bayesian` (from
/// `PointSolver::Bayesian` or a `CustomSolver`) is qualified by its selected observation, as
/// DesignOptPy qualifies a `BayesianOptimizationResult`. Deterministic mode runs no mapping call
/// and leaves `final_evaluation` as `None`: the residual row
/// `evaluated_constraints[selected_observation_index]` of the record qualifies the design, and a
/// positive rejection entry (the last inequality) gives `RejectedDesign` and objective `+inf`. A
/// record without a selected observation stays unqualified. An index outside the observations,
/// or a row without the rejection column, is an `Evaluation` error. Noisy mode runs the fresh
/// observation as above, but `optimization.objective_value` keeps the objective of the selected
/// observation (`+inf` when the fresh observation is rejected), and without an explicit
/// `constraint_tolerance` the check uses the `constraint_tolerance` of the record when it is set.
/// A failed qualification also sets `useful_completion = false` in the record.
pub fn optimize_quantities_of_interest(
    mapping: &mut dyn BottomUpMapping,
    initial_design: ArrayView2<'_, f64>,
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    mappers: &mut QuantityMappers<'_>,
    solver: SolverSelection<'_>,
    options: &QuantityOptions,
) -> Result<MappedOptimizationResult> {
    let mut response = |designs: ArrayView2<'_, f64>| -> Result<(Array2<f64>, Array2<f64>)> {
        let response = mapping.map(designs)?;
        Ok((
            response.performance_measure().clone(),
            response.physical_feasibility_measure().clone(),
        ))
    };
    optimize_mapped(
        &mut response,
        initial_design,
        lower,
        upper,
        mappers,
        solver,
        &MappedRun {
            mapped: &options.mapped,
            constraint_tolerance: options.constraint_tolerance,
            evaluation: &options.evaluation,
            objective_width: None,
            physical_feasibility_check: false,
            omit_constant_rejection: false,
        },
    )
}

/// Minimize the deficit score of a design evaluator under its physical-feasibility deficits.
///
/// # Inputs and outputs
///
/// `evaluator` returns performance and physical-feasibility deficits of full design rows
/// (nonpositive deficits satisfy their requirements). The objective is the deficit score of the
/// performance deficits with `performance_weight` and the `score_good` and `score_bad` rules (or
/// the caller scorers); the inequality residuals are the physical deficits multiplied by
/// `physical_feasibility_weight`, with `-inf` as `-1`. The other inputs and the output follow
/// `optimize_quantities_of_interest`.
///
/// Errors: as `optimize_quantities_of_interest`; also `InvalidInput` for weights that are not
/// positive and finite, and `Evaluation` for an evaluator without a performance requirement.
///
/// # Algorithm and limits
///
/// The qualification of `optimize_quantities_of_interest` applies, also its rule for Bayesian
/// results. The final check also requires every raw physical deficit of the qualifying
/// observation to be `<= 0`; otherwise the status is `FinalFeasibilityFailed` and the objective is
/// kept. A deterministic Bayesian result applies this check to the weighted physical residuals of
/// its selected observation: their signs equal the raw deficit signs, because the weights are
/// positive and `-inf` becomes `-1`. The noisy check has no tolerance option here, so it uses the
/// `constraint_tolerance` of a Bayesian record when set. With SQP, deterministic mode, one start
/// strictly inside the free bounds, a budget of at least one row, an accepted start, and no
/// physical requirement, the rejection column is the only constraint and is constant near the
/// start; the workflow then gives SQP no constraint source (a bound-only solve). It observes the
/// start once, and the first solver request reuses that response. A row that the model rejects
/// during the solve is then seen only through its objective placeholder; the final check still
/// reads its raw response.
pub fn optimize_performance_score(
    evaluator: &mut dyn DesignEvaluator,
    initial_design: ArrayView2<'_, f64>,
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    solver: SolverSelection<'_>,
    options: &PerformanceScoreOptions,
    scorers: PerformanceScorers<'_>,
) -> Result<MappedOptimizationResult> {
    checked_weights(&options.performance_weight)?;
    checked_weights(&options.physical_feasibility_weight)?;
    let mut response = |designs: ArrayView2<'_, f64>| -> Result<(Array2<f64>, Array2<f64>)> {
        Ok(evaluator.evaluate(designs)?.into_parts())
    };
    let PerformanceScorers {
        mut score_good,
        mut score_bad,
    } = scorers;
    let policy = DeficitScoringPolicy {
        good: options.score_good,
        bad: options.score_bad,
    };
    let performance_weight = options.performance_weight.clone();
    let mut objective =
        |performance: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
            if performance.ncols() == 0 {
                return evaluation_error(
                    "performance deficits must contain at least one requirement".into(),
                );
            }
            let (_, scores) = score_deficits_with_callbacks(
                performance,
                Some(performance_weight.view()),
                &policy,
                score_good
                    .as_deref_mut()
                    .map(|scorer| scorer as &mut dyn DeficitScore),
                score_bad
                    .as_deref_mut()
                    .map(|scorer| scorer as &mut dyn DeficitScore),
            )?;
            Ok(scores.insert_axis(Axis(1)))
        };
    let physical_weight = options.physical_feasibility_weight.clone();
    let mut inequality =
        |_: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
            finite_solver_residuals(physical, Some(physical_weight.view()))
        };
    let mut mappers = QuantityMappers {
        objective: &mut objective,
        inequality: Some(&mut inequality),
        equality: None,
        combined: None,
    };
    let omit_constant_rejection = matches!(solver, SolverSelection::Native(PointSolver::Sqp(_)));
    optimize_mapped(
        &mut response,
        initial_design,
        lower,
        upper,
        &mut mappers,
        solver,
        &MappedRun {
            mapped: &options.mapped,
            constraint_tolerance: None,
            evaluation: &options.evaluation,
            objective_width: Some(1),
            physical_feasibility_check: true,
            omit_constant_rejection,
        },
    )
}

/// Settings of one scalar mapped run.
struct MappedRun<'o> {
    /// Shared mapped options.
    mapped: &'o MappedOptions,
    /// Noisy-check tolerance, or `None` for the source tolerance.
    constraint_tolerance: Option<f64>,
    /// Merit policy of the solver objective.
    evaluation: &'o EvaluationOptions,
    /// Known objective width, or `None` to learn it.
    objective_width: Option<usize>,
    /// Require every raw physical deficit `<= 0` in the final check (performance score).
    physical_feasibility_check: bool,
    /// Allow the bound-only solve when the rejection column is the only, constant constraint.
    omit_constant_rejection: bool,
}

/// Reject a population or sampling solver whose own merit policy sets a term or a scalarizer.
///
/// Input: the native solver of a scalar mapped run. A mapped run minimizes the merit of its own
/// `evaluation` policy and gives the mapped residuals to the solver as constraints. A merit term of
/// `PopulationFeasibilityOptions::evaluation` would add a second set of terms on the same
/// residuals, so the run accepts only the policy of its options, as DesignOptPy reads one policy.
/// Error: `InvalidInput` that names the terms, before any model call. Other solvers pass.
fn reject_solver_merit_policy(solver: &PointSolver) -> Result<()> {
    let feasibility = match solver {
        PointSolver::DifferentialEvolution(solver) => &solver.feasibility,
        PointSolver::ParticleSwarm(solver) => &solver.feasibility,
        PointSolver::GeneticAlgorithm(solver) => &solver.feasibility,
        PointSolver::CovarianceMatrixAdaptation(solver) => &solver.feasibility,
        PointSolver::Sampling(solver) => &solver.feasibility,
        _ => return Ok(()),
    };
    let evaluation = &feasibility.evaluation;
    let names: Vec<&str> = evaluation
        .scalarizer
        .as_ref()
        .map(|_| "scalarizer")
        .into_iter()
        .chain(merit_term_names(evaluation))
        .collect();
    if names.is_empty() {
        return Ok(());
    }
    input_error(&format!(
        "mapped workflows minimize the merit of their own evaluation policy; remove {} from the solver feasibility evaluation",
        names.join(", ")
    ))
}

/// Run the shared scalar mapped workflow: build, solve, observe, and qualify.
fn optimize_mapped(
    response: &mut ResponseSource<'_>,
    initial_design: ArrayView2<'_, f64>,
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    mappers: &mut QuantityMappers<'_>,
    solver: SolverSelection<'_>,
    run: &MappedRun<'_>,
) -> Result<MappedOptimizationResult> {
    run.mapped.validate()?;
    checked_tolerance(run.constraint_tolerance)?;
    run.evaluation.validate()?;
    mappers.check()?;
    let inputs = workflow_inputs(
        initial_design,
        lower,
        upper,
        run.mapped.fixed_variables.as_deref(),
    )?;
    let free_bounds = inputs.free_bounds()?;
    let noisy = run.mapped.noisy_repeat_evaluations;
    let state = RefCell::new(MappedState {
        cache: ResponseCache {
            response,
            reference: inputs.reference(),
            free: inputs.free.clone(),
            noisy,
            capacity: run.mapped.response_cache_size,
            store: VecDeque::new(),
            history: VecDeque::new(),
            retention: run.mapped.response_retention,
            maximum_records: run.mapped.maximum_response_records,
            number_of_evaluations: 0,
            responses_truncated: false,
        },
        mappers,
        widths: [run.objective_width, None, None],
    });
    let free_initial = inputs.free_initial();
    if let SolverSelection::Native(native) = &solver {
        // Report a solver input error before the start observation of the bound-only rule.
        let probe_objective = &mut |_: ArrayView1<'_, f64>| -> Result<f64> { Ok(0.0) };
        let mut probe_callback = |_: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
            ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0))
        };
        let mut probe_constraints = NonlinearConstraints::bound_only(&mut probe_callback);
        let probe = PointProblem {
            objective: probe_objective,
            constraints: Some(&mut probe_constraints),
            bounds: free_bounds.clone(),
            initial_design: free_initial.clone(),
            integer_variables: Vec::new(),
            evaluation_budget: run.mapped.evaluation_budget,
        };
        native.check(&probe, free_initial.nrows())?;
        reject_solver_merit_policy(native)?;
    }
    let use_constraints = !(run.omit_constant_rejection
        && rejection_is_uninformative(
            &state,
            &free_initial,
            &free_bounds,
            noisy,
            run.mapped.evaluation_budget,
        )?);

    let optimization = {
        let mut objective_adapter = ObjectiveAdapter {
            state: &state,
            minimum_columns: 1,
        };
        let mut constraint_adapter = ConstraintAdapter { state: &state };
        let mut merit_adapter = ConstraintAdapter { state: &state };
        let mut source =
            NonlinearConstraints::with_optional_tolerances(&mut constraint_adapter, None, None)?;
        let mut merit_source = if run.evaluation.has_constraint_terms() {
            Some(NonlinearConstraints::with_optional_tolerances(
                &mut merit_adapter,
                None,
                None,
            )?)
        } else {
            None
        };
        let mut evaluator = ObjectiveEvaluator::with_vector_objective(
            &mut objective_adapter,
            merit_source.as_mut(),
            run.evaluation.clone(),
        )?;
        let mut problem = PointProblem {
            objective: &mut evaluator,
            constraints: use_constraints.then_some(&mut source),
            bounds: free_bounds,
            initial_design: free_initial,
            integer_variables: Vec::new(),
            evaluation_budget: run.mapped.evaluation_budget,
        };
        solve(&mut problem, solver, &WorkflowOptions::default())?
    };

    let mut state = state.into_inner();
    let mut optimization = optimization;
    let mut final_evaluation = None;
    let objective = if optimization.objective_value.is_none() {
        // The budget denied the initial batch: no design was evaluated, so nothing is observed.
        None
    } else if noisy {
        let point = optimization.point.view().insert_axis(Axis(0));
        let record = state.cache.evaluate(point, true)?;
        let (inequality, equality) = state.constraint_values(&record)?;
        let rejected = !MappedState::usable(&record)[0];
        let reported = if rejected {
            f64::INFINITY
        } else {
            let columns = state.mapped_values(&record, Kind::Objective)?;
            let residuals =
                ConstraintResiduals::new(inequality.row(0).to_owned(), equality.row(0).to_owned())?;
            merit_record(
                optimization.point.view(),
                columns.row(0),
                Some(&residuals),
                run.evaluation,
                false,
            )?
            .objective
        };
        // Without an explicit tolerance, the check uses the tolerance of the solver verdict: the
        // override that a Bayesian record states, else the tolerance of the constraint source.
        let bayesian = match &optimization.details {
            SolverDetails::Bayesian(details) => Some(details),
            _ => None,
        };
        let tolerance = run
            .constraint_tolerance
            .or(bayesian.and_then(|details| details.constraint_tolerance))
            .unwrap_or(DEFAULT_CONSTRAINT_TOLERANCE);
        // A Bayesian record identifies its selected observation, so it keeps that objective. A
        // rejected design has no objective value, so every result then reports `+inf`.
        let keeps_observation_objective = bayesian.is_some() && !rejected;
        let mapped_inequality = inequality.row(0);
        let residuals_violated = mapped_inequality
            .iter()
            .take(mapped_inequality.len() - 1)
            .any(|value| *value > tolerance)
            || equality.row(0).iter().any(|value| value.abs() > tolerance);
        let physical_violated = run.physical_feasibility_check
            && record
                .physical_feasibility
                .row(0)
                .iter()
                .any(|value| *value > 0.0);
        let failure = if rejected {
            Some((
                OptimizationStatus::RejectedDesign,
                "The final model observation explicitly rejects the design.",
            ))
        } else if physical_violated {
            Some((
                OptimizationStatus::FinalFeasibilityFailed,
                "The final observation violates a physical-feasibility requirement.",
            ))
        } else if residuals_violated {
            Some((
                OptimizationStatus::FinalFeasibilityFailed,
                "The final observation violates a mapped constraint.",
            ))
        } else if optimization.status == OptimizationStatus::ObjectiveThreshold
            && optimization
                .objective_threshold
                .is_some_and(|threshold| reported > threshold)
        {
            Some((
                OptimizationStatus::FinalObjectiveThresholdFailed,
                "The final observation does not reach the objective threshold.",
            ))
        } else {
            None
        };
        if !keeps_observation_objective {
            optimization.objective_value = Some(reported);
        }
        if let Some((status, message)) = failure {
            withdraw_success(&mut optimization, status, message);
        }
        final_evaluation = Some((*record).clone());
        Some(reported)
    } else {
        // Deterministic mode. A Bayesian record identifies its selected observation by index, so
        // its stored residuals qualify the design and no mapping call runs. Another result is
        // qualified by the response of its returned design: a cache hit when the solver
        // requested exactly that design, otherwise one more mapping call.
        let evidence = if let SolverDetails::Bayesian(details) = &optimization.details {
            selected_observation_evidence(details)?
        } else {
            let point = optimization.point.view().insert_axis(Axis(0));
            let record = state.cache.evaluate(point, false)?;
            let rejected = !MappedState::usable(&record)[0];
            let physical_violated = record
                .physical_feasibility
                .row(0)
                .iter()
                .any(|value| *value > 0.0);
            final_evaluation = Some((*record).clone());
            Some((rejected, physical_violated))
        };
        match evidence {
            Some((true, _)) => {
                optimization.objective_value = Some(f64::INFINITY);
                withdraw_success(
                    &mut optimization,
                    OptimizationStatus::RejectedDesign,
                    "The selected model observation explicitly rejects the design.",
                );
            }
            Some((false, true)) if run.physical_feasibility_check => {
                withdraw_success(
                    &mut optimization,
                    OptimizationStatus::FinalFeasibilityFailed,
                    "The selected observation violates a physical-feasibility requirement.",
                );
            }
            _ => {}
        }
        optimization.objective_value
    };
    let design = state
        .cache
        .expand(optimization.point.view().insert_axis(Axis(0)))
        .row(0)
        .to_owned();
    Ok(MappedOptimizationResult {
        design,
        objective,
        optimization,
        evaluations: state.cache.history.into_iter().collect(),
        number_of_evaluations: state.cache.number_of_evaluations,
        response_retention: run.mapped.response_retention,
        responses_truncated: state.cache.responses_truncated,
        final_evaluation,
    })
}

/// Decide whether the rejection column is the only, and a constant, solver constraint (rule S5).
///
/// True when: deterministic mode; one start strictly inside the free bounds; a budget that admits
/// at least one row; an accepted start; and no mapped residual column besides the rejection column.
/// The function observes the start once through the cache; the solver's first request reuses it.
fn rejection_is_uninformative(
    state: &RefCell<MappedState<'_, '_>>,
    free_initial: &Array2<f64>,
    bounds: &PointBounds,
    noisy: bool,
    budget: EvaluationBudget,
) -> Result<bool> {
    if noisy || free_initial.nrows() != 1 || budget.total == Some(0) {
        return Ok(false);
    }
    let start = free_initial.row(0);
    let interior = start
        .iter()
        .zip(bounds.lower().iter().zip(bounds.upper()))
        .all(|(value, (low, high))| low < value && value < high);
    if !interior {
        return Ok(false);
    }
    let mut state = state.borrow_mut();
    let record = state.cache.evaluate(free_initial.view(), false)?;
    if !MappedState::usable(&record)[0] {
        return Ok(false);
    }
    let (inequality, equality) = state.constraint_values(&record)?;
    Ok(inequality.ncols() == 1 && equality.ncols() == 0)
}

/// Return the qualification evidence of the selected observation of a Bayesian record (rule W4).
///
/// Input: the Bayesian record of a deterministic mapped run. Its residual rows hold the mapped
/// inequality residuals with the rejection column last. Output: `None` when the record has no
/// selected observation (the result stays unqualified), else `(rejected, physical_violated)`:
/// the rejection entry is positive, or another inequality entry is positive. The other entries
/// are the mapped residuals; in the performance score they are the weighted physical deficits,
/// whose signs equal the raw deficit signs, because the weights are positive and `-inf` becomes
/// `-1`. A rejected row holds the residual placeholder `0.0`, so only its rejection entry is
/// positive. Error: `Evaluation` when the index is outside the observations or its row has no
/// rejection column; only a `CustomSolver` can build such a record.
fn selected_observation_evidence(
    record: &BayesianOptimizationResult,
) -> Result<Option<(bool, bool)>> {
    let Some(index) = record.selected_observation_index else {
        return Ok(None);
    };
    let Some(residuals) = record
        .evaluated_constraints
        .get(index)
        .map(|row| &row.inequality)
        .filter(|inequality| !inequality.is_empty())
    else {
        return evaluation_error(
            "selected_observation_index must identify an existing observation".into(),
        );
    };
    let mapped = residuals.len() - 1;
    let rejected = residuals[mapped] > 0.0;
    let physical_violated = residuals.iter().take(mapped).any(|value| *value > 0.0);
    Ok(Some((rejected, physical_violated)))
}

/// Record a failed final qualification on a solve result.
///
/// `RejectedDesign` and `FinalFeasibilityFailed` also set `feasible` to false;
/// `FinalObjectiveThresholdFailed` keeps the verdict. `solver_status` keeps the run termination.
/// A Bayesian record in `details` also gets `useful_completion = false`, because `SolveResult`
/// has no such field and DesignOptPy clears it in the same qualified copy. The other fields of
/// `details` keep the solver's own record.
fn withdraw_success(result: &mut SolveResult, status: OptimizationStatus, message: &str) {
    if matches!(
        status,
        OptimizationStatus::RejectedDesign | OptimizationStatus::FinalFeasibilityFailed
    ) {
        result.feasible = Some(false);
    }
    result.success = false;
    result.status = status;
    result.message = message.into();
    if let SolverDetails::Bayesian(record) = &mut result.details {
        record.useful_completion = false;
    }
}

/// Optimize two or more mapped objective columns of a bottom-up mapping with Pareto search.
///
/// # Inputs and outputs
///
/// The inputs follow `optimize_quantities_of_interest`; the objective mapper returns two or more
/// columns, and `options.pareto` holds the Pareto search options, domain policies, and seed. The
/// output holds the full archive designs, the objective rows, the rejection and final-check masks,
/// the mapped-level status, and the unchanged native Pareto result.
///
/// Errors: as `optimize_quantities_of_interest`; also `InvalidInput` for infinite bounds or a
/// caller-set `evaluation_ledger`, and `Evaluation` for fewer than two objective columns (found at
/// the first objective call).
///
/// # Algorithm and limits
///
/// After the search, the workflow observes the archive once (fresh in noisy mode). A rejected row
/// gets `+inf` objectives. In noisy mode the objective rows come from the fresh observation, and a
/// row with a mapped residual above `constraint_tolerance` fails. Any failed row gives
/// `success == false` and `RejectedDesign` (any rejected row) or `FinalFeasibilityFailed`. In noisy
/// mode a reached hypervolume target must still hold for the fresh rows, otherwise the status is
/// `FinalObjectiveThresholdFailed`. Success does not certify a complete Pareto front.
pub fn optimize_quantities_of_interest_pareto(
    mapping: &mut dyn BottomUpMapping,
    initial_design: ArrayView2<'_, f64>,
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    mappers: &mut QuantityMappers<'_>,
    options: &ParetoQuantityOptions,
) -> Result<MappedParetoResult> {
    options.mapped.validate()?;
    checked_tolerance(options.constraint_tolerance)?;
    mappers.check()?;
    if options.pareto.options.evaluation_ledger.is_some() {
        return input_error(
            "pareto-search options must not carry evaluation_ledger; the workflow owns it",
        );
    }
    let inputs = workflow_inputs(
        initial_design,
        lower,
        upper,
        options.mapped.fixed_variables.as_deref(),
    )?;
    let free_bounds = inputs.free_bounds()?;
    if free_bounds
        .lower()
        .iter()
        .chain(free_bounds.upper())
        .any(|value| !value.is_finite())
    {
        return input_error("pareto-search requires finite bounds");
    }
    let box_bounds: DesignBox = free_bounds.finite_box()?;
    let noisy = options.mapped.noisy_repeat_evaluations;
    let mut response = |designs: ArrayView2<'_, f64>| -> Result<(Array2<f64>, Array2<f64>)> {
        let response = mapping.map(designs)?;
        Ok((
            response.performance_measure().clone(),
            response.physical_feasibility_measure().clone(),
        ))
    };
    let state = RefCell::new(MappedState {
        cache: ResponseCache {
            response: &mut response,
            reference: inputs.reference(),
            free: inputs.free.clone(),
            noisy,
            capacity: options.mapped.response_cache_size,
            store: VecDeque::new(),
            history: VecDeque::new(),
            retention: options.mapped.response_retention,
            maximum_records: options.mapped.maximum_response_records,
            number_of_evaluations: 0,
            responses_truncated: false,
        },
        mappers,
        widths: [None, None, None],
    });
    let free_initial = inputs.free_initial();
    let optimization = {
        let mut objective_adapter = ObjectiveAdapter {
            state: &state,
            minimum_columns: 2,
        };
        let mut constraint_adapter = ConstraintAdapter { state: &state };
        let mut source =
            NonlinearConstraints::with_optional_tolerances(&mut constraint_adapter, None, None)?;
        let mut problem = ParetoProblem::new(&mut objective_adapter, &box_bounds);
        problem.constraints = Some(&mut source);
        let mut pareto = options.pareto.options.clone();
        pareto.evaluation_ledger = Some(EvaluationLedger::new(options.mapped.evaluation_budget));
        let mut rng = ChaCha8Rng::seed_from_u64(options.pareto.seed);
        let initial = (free_initial.nrows() > 0).then(|| free_initial.view());
        pareto_search_with_domain(
            &mut problem,
            initial,
            &mut rng,
            &pareto,
            &options.pareto.feasibility,
            None,
        )?
    };

    let mut state = state.into_inner();
    let dimension = inputs.free.len();
    let mut archive = Array2::zeros((optimization.archive.len(), dimension));
    let width = optimization
        .archive
        .iter()
        .find_map(|candidate| candidate.objectives.as_ref().map(Array1::len))
        .unwrap_or(0);
    let mut objectives = Array2::zeros((optimization.archive.len(), width));
    for (row, candidate) in optimization.archive.iter().enumerate() {
        archive.row_mut(row).assign(&candidate.point);
        if let Some(values) = &candidate.objectives {
            objectives.row_mut(row).assign(values);
        }
    }
    let mut rejected = Array1::from_elem(archive.nrows(), false);
    let mut final_feasible = Array1::from_elem(archive.nrows(), false);
    let mut final_evaluation = None;
    if archive.nrows() > 0 {
        let record = state.cache.evaluate(archive.view(), noisy)?;
        let usable = MappedState::usable(&record);
        rejected = usable.iter().map(|&row| !row).collect();
        final_feasible = usable.iter().copied().collect();
        if noisy {
            let tolerance = options
                .constraint_tolerance
                .unwrap_or(DEFAULT_CONSTRAINT_TOLERANCE);
            objectives = state.mapped_values(&record, Kind::Objective)?;
            let (inequality, equality) = state.constraint_values(&record)?;
            for row in 0..archive.nrows() {
                let mapped = inequality.row(row);
                let violated = mapped
                    .iter()
                    .take(mapped.len() - 1)
                    .any(|value| *value > tolerance)
                    || equality
                        .row(row)
                        .iter()
                        .any(|value| value.abs() > tolerance);
                if violated {
                    final_feasible[row] = false;
                }
            }
        }
        final_evaluation = Some((*record).clone());
    }
    for (mut row, &is_rejected) in objectives.rows_mut().into_iter().zip(rejected.iter()) {
        if is_rejected {
            row.fill(f64::INFINITY);
        }
    }
    let mut status = optimization.public_status();
    let mut success = optimization.success;
    let mut feasible = optimization
        .qualification_available
        .then_some(!optimization.archive.is_empty());
    let mut final_hypervolume = optimization.final_hypervolume;
    let mut message = format!(
        "The pareto-search run stopped with {}.",
        optimization.solver_status.as_str()
    );
    if final_feasible.iter().any(|&passed| !passed) {
        success = false;
        feasible = Some(false);
        if rejected.iter().any(|&flag| flag) {
            status = OptimizationStatus::RejectedDesign;
            message = "The model explicitly rejects an archive design.".into();
        } else {
            status = OptimizationStatus::FinalFeasibilityFailed;
            message =
                "The final observation of an archive design violates a mapped constraint.".into();
        }
    } else if noisy
        && optimization.success
        && optimization.status.status() == OptimizationStatus::ObjectiveThreshold
        && let Some(target) = optimization.hypervolume_target.as_ref()
    {
        let fresh = pareto_hypervolume_with_options(
            objectives.view(),
            target.reference_point.view(),
            &options.pareto.options.hypervolume_options,
        )?;
        if fresh.is_none_or(|value| value < target.target) {
            success = false;
            status = OptimizationStatus::FinalObjectiveThresholdFailed;
            message = "The hypervolume of the fresh final observation of the archive is below the target.".into();
            final_hypervolume = fresh;
        }
    }
    Ok(MappedParetoResult {
        designs: state.cache.expand(archive.view()),
        objectives,
        rejected,
        final_feasible,
        status,
        success,
        feasible,
        final_hypervolume,
        message,
        optimization,
        evaluations: state.cache.history.into_iter().collect(),
        final_evaluation,
        number_of_evaluations: state.cache.number_of_evaluations,
        response_retention: options.mapped.response_retention,
        responses_truncated: state.cache.responses_truncated,
    })
}

/// Return an input error with the given message.
fn input_error<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}

/// Return an evaluation error with the given message.
fn evaluation_error<T>(message: String) -> Result<T> {
    Err(DesignOptError::Evaluation(message))
}
