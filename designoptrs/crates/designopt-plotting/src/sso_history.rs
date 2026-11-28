// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Plain run histories of stochastic solution space optimization (SSO), the input of the SSO views.
//!
//! Behavior: [`SsoRunHistory`] holds the per-iteration series of one box or component run with the
//! field names of the DesignOptPy run metrics (`BoxRunMetrics`, `ComponentRunMetrics`). The plot
//! functions take it as plain data and never call a solver; `designopt_examples::sso_figures`
//! converts `designopt-sso` results into it. [`validate_history`] checks the alignment of every
//! series before any drawing.
//!
//! Theory: a run history is a record of what a run measured. Sample purity is the acceptable
//! fraction of the sampled designs, an estimate; it does not prove that the whole region is
//! acceptable. A normalized measure divides a measure by the design-space measure, so runs on
//! different design spaces compare. The record certifies nothing beyond the recorded values.

use crate::{DesignOptError, Result, SvgPlot, invalid};
use ndarray::Array2;

/// One named figure: the save name without extension and the SVG plot.
///
/// The name can contain `/` for a subfolder (`Component0/Iteration1`). The plot functions write
/// no file; a lesson saves each view with `out.write_svg(&format!("{}.svg", view.name), &view.plot)`.
#[derive(Clone, Debug)]
pub struct NamedPlot {
    /// Save name without extension, such as `TotalMeasure`.
    pub name: String,
    /// The figure.
    pub plot: SvgPlot,
}

/// Kind of an SSO run: a box (axis-aligned interval per variable) or a component run (one
/// region per group of variables).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SsoRunKind {
    /// Box run: one interval per design variable.
    #[default]
    Box,
    /// Component run: one region per component of the variable layout.
    Component,
}

impl SsoRunKind {
    /// Return the interface name: `"box"` or `"component"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Component => "component",
        }
    }

    /// Return the kind that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["box", "component"]) {
            Some("box") => Some(Self::Box),
            Some("component") => Some(Self::Component),
            _ => None,
        }
    }
}

/// Phase of one SSO iteration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SsoPhase {
    /// The candidate region grows and is trimmed.
    #[default]
    Exploration,
    /// The candidate region is only trimmed; it does not grow.
    Consolidation,
}

impl SsoPhase {
    /// Return the interface name: `"exploration"` or `"consolidation"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exploration => "exploration",
            Self::Consolidation => "consolidation",
        }
    }

    /// Return the phase that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["exploration", "consolidation"]) {
            Some("exploration") => Some(Self::Exploration),
            Some("consolidation") => Some(Self::Consolidation),
            _ => None,
        }
    }
}

/// The target purity of a run's growth-rate adaptation, when known.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum GrowthTarget {
    /// The history comes from precomputed metrics without options; a caller value is drawn as given.
    #[default]
    Unrecorded,
    /// The run kept its growth rate (`adaptive_growth == false`), so it has no target.
    NotAdapted,
    /// The run adapted its growth rate toward this target purity, finite in `(0, 1]`.
    Purity(f64),
}

impl GrowthTarget {
    /// Return the interface name: `"unrecorded"`, `"not-adapted"`, or `"purity"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unrecorded => "unrecorded",
            Self::NotAdapted => "not-adapted",
            Self::Purity(_) => "purity",
        }
    }
}

/// One timed stage of an SSO iteration, with the DesignOptPy stage keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SsoStage {
    /// Adapt the growth rate.
    AdaptGrowthRate,
    /// Grow the candidate region.
    Grow,
    /// Generate samples.
    Generate,
    /// Evaluate the samples.
    Evaluate,
    /// Label the samples.
    Label,
    /// Count the labels.
    Count,
    /// Shape the component regions (component runs).
    Shape,
    /// Prepare the trimming (component runs).
    Prepare,
    /// Compute the trimming order.
    TrimmingOrder,
    /// Trim the candidate region.
    Trim,
    /// Make the region lean.
    Leanness,
    /// Measure the region.
    Measure,
    /// Check convergence.
    Convergence,
}

impl SsoStage {
    /// Every stage, in the order of the component stage table.
    pub const ALL: [Self; 13] = [
        Self::AdaptGrowthRate,
        Self::Grow,
        Self::Generate,
        Self::Evaluate,
        Self::Label,
        Self::Count,
        Self::Shape,
        Self::Prepare,
        Self::TrimmingOrder,
        Self::Trim,
        Self::Leanness,
        Self::Measure,
        Self::Convergence,
    ];

    /// Return the stage key, the suffix of the DesignOptPy field `time_elapsed_<key>`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AdaptGrowthRate => "adapt_growth_rate",
            Self::Grow => "grow",
            Self::Generate => "generate",
            Self::Evaluate => "evaluate",
            Self::Label => "label",
            Self::Count => "count",
            Self::Shape => "shape",
            Self::Prepare => "prepare",
            Self::TrimmingOrder => "trimming_order",
            Self::Trim => "trim",
            Self::Leanness => "leanness",
            Self::Measure => "measure",
            Self::Convergence => "convergence",
        }
    }

    /// Return the stage that a key selects under the choice-name rule of `designopt_core::choice_names`, or `None` for another
    /// name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|stage| designopt_core::choice_names::choice_name_matches(name, stage.as_str()))
    }

    /// Return the display label of the stage in the timing views, such as `"generate samples"`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::AdaptGrowthRate => "adapt growth rate",
            Self::Grow => "grow",
            Self::Generate => "generate samples",
            Self::Evaluate => "evaluate",
            Self::Label => "label",
            Self::Count => "count labels",
            Self::Shape => "shape",
            Self::Prepare => "prepare",
            Self::TrimmingOrder => "trimming order",
            Self::Trim => "trim",
            Self::Leanness => "leanness",
            Self::Measure => "measure",
            Self::Convergence => "convergence check",
        }
    }
}
designopt_core::assert_choice_names!(SsoStage);

/// Stages that the timing views draw for box runs, in drawing order.
///
/// Box runs record the trimming-order and leanness times too, so the table holds them; time that
/// no listed stage covers reads "not attributed to a stage".
pub const BOX_TIME_STAGES: [SsoStage; 11] = [
    SsoStage::AdaptGrowthRate,
    SsoStage::Grow,
    SsoStage::Generate,
    SsoStage::Evaluate,
    SsoStage::Label,
    SsoStage::Count,
    SsoStage::Measure,
    SsoStage::TrimmingOrder,
    SsoStage::Trim,
    SsoStage::Leanness,
    SsoStage::Convergence,
];

/// Stages that the timing views draw for component runs, in drawing order.
pub const COMPONENT_TIME_STAGES: [SsoStage; 13] = [
    SsoStage::AdaptGrowthRate,
    SsoStage::Grow,
    SsoStage::Generate,
    SsoStage::Evaluate,
    SsoStage::Label,
    SsoStage::Count,
    SsoStage::Shape,
    SsoStage::Prepare,
    SsoStage::TrimmingOrder,
    SsoStage::Trim,
    SsoStage::Leanness,
    SsoStage::Measure,
    SsoStage::Convergence,
];

impl SsoRunKind {
    /// Return the stage table of the run kind: [`BOX_TIME_STAGES`] or [`COMPONENT_TIME_STAGES`].
    pub fn time_stages(self) -> &'static [SsoStage] {
        match self {
            Self::Box => &BOX_TIME_STAGES,
            Self::Component => &COMPONENT_TIME_STAGES,
        }
    }
}

/// Recorded durations of one stage, one value per iteration, in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct StageTimeSeries {
    /// The stage.
    pub stage: SsoStage,
    /// Seconds per iteration, nonnegative; NaN marks a stage that did not run in that iteration.
    pub seconds: Vec<f64>,
}

/// Normalized candidate-box bounds of every iteration of a box run.
///
/// Each matrix has one row per iteration and one column per design variable. Values are
/// `(bound - design lower) / design width`, so 0 is the lower and 1 the upper design-space bound.
#[derive(Clone, Debug, PartialEq)]
pub struct SsoBoxBounds {
    /// Lower bounds before trimming.
    pub lower_before: Array2<f64>,
    /// Upper bounds before trimming.
    pub upper_before: Array2<f64>,
    /// Lower bounds after trimming.
    pub lower_after: Array2<f64>,
    /// Upper bounds after trimming.
    pub upper_after: Array2<f64>,
}

/// Plain per-iteration history of one SSO run, the input of [`crate::sso_metric_views`] and
/// [`crate::sso_comparison_views`].
///
/// Field names equal the DesignOptPy `BoxRunMetrics` and `ComponentRunMetrics` field names. `n`,
/// the number of iterations, is `measure_before_trim.len()`; every per-iteration series has `n`
/// values. NaN marks an unavailable value; an infinite measure, purity, or normalized measure is
/// unavailable as well. `Default` is an empty box history (`n = 0`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SsoRunHistory {
    /// Box or component run; selects wording and the kind-specific views.
    pub kind: SsoRunKind,
    /// Phase of each iteration.
    pub phase: Vec<SsoPhase>,
    /// Evaluated model rows of each iteration.
    pub evaluations: Vec<usize>,
    /// Evaluated rows through each iteration.
    pub cumulative_evaluations: Vec<usize>,
    /// Sample purity (acceptable fraction) before trimming, in `[0, 1]`; NaN unavailable.
    pub purity: Vec<f64>,
    /// Configured measure before trimming; NaN unavailable.
    pub measure_before_trim: Vec<f64>,
    /// Configured measure after trimming; NaN unavailable.
    pub measure_after_trim: Vec<f64>,
    /// Measure after trimming divided by the design-space measure; `None` when not recorded.
    pub normalized_measure: Option<Vec<f64>>,
    /// Measure before trimming divided by the design-space measure; `None` when not recorded.
    pub normalized_measure_before_trim: Option<Vec<f64>>,
    /// Growth rate; NaN in consolidation iterations.
    pub growth_rate: Vec<f64>,
    /// Cumulative recorded iteration time in seconds.
    pub cumulative_time: Vec<f64>,
    /// Measure that the optimizer returned; `None` when unavailable.
    pub final_measure: Option<f64>,
    /// Some iteration held a design that is not useful (requirement spaces are in use).
    pub is_using_requirement_spaces: bool,
    /// Good samples per iteration; `None` when not recorded.
    pub number_good_designs: Option<Vec<usize>>,
    /// Acceptable samples per iteration; `None` when not recorded.
    pub number_acceptable_designs: Option<Vec<usize>>,
    /// Useful samples per iteration; `None` when not recorded.
    pub number_useful_designs: Option<Vec<usize>>,
    /// Acceptable and useful samples per iteration; `None` when not recorded.
    pub number_acceptable_and_useful_designs: Option<Vec<usize>>,
    /// Box only: normalized interval widths before trimming, `n` rows, one column per variable.
    pub normalized_interval_size_before_trim: Option<Array2<f64>>,
    /// Box only: normalized interval widths after trimming.
    pub normalized_interval_size_after_trim: Option<Array2<f64>>,
    /// Component only: raw component measures before trimming, one column per component.
    pub component_measure_before_trim: Option<Array2<f64>>,
    /// Component only: raw component measures after trimming.
    pub component_measure_after_trim: Option<Array2<f64>>,
    /// Component only: component measures before trimming divided by the component domain volume.
    pub normalized_component_measure_before_trim: Option<Array2<f64>>,
    /// Component only: component measures after trimming divided by the component domain volume.
    pub normalized_component_measure_after_trim: Option<Array2<f64>>,
    /// Component only: padding share per iteration, in `[0, 1]`.
    pub padding_ratio: Option<Vec<f64>>,
    /// Recorded stage durations (`time_elapsed_<stage>` in DesignOptPy); empty when none.
    pub stage_times: Vec<StageTimeSeries>,
    /// Whole-iteration time per iteration in seconds; `None` when not recorded.
    pub time_elapsed_iteration: Option<Vec<f64>>,
    /// Box only: normalized bounds of every iteration, for the `IntervalBounds` view.
    pub box_bounds: Option<SsoBoxBounds>,
    /// The target purity of the run, when known.
    pub growth_target: GrowthTarget,
}

impl SsoRunHistory {
    /// Return the number of iterations, `measure_before_trim.len()`.
    pub fn iterations(&self) -> usize {
        self.measure_before_trim.len()
    }
}

/// Validate the alignment and kind rules of a run history before drawing.
///
/// Input: a history. Output: `Ok(())` when every per-iteration series, every recorded optional
/// series, every matrix row count, every stage series, and the bound rows have `n` values; every
/// stage belongs to the stage table of the run kind and appears once; box-only fields appear on
/// box histories and component-only fields on component histories; and a purity target is finite
/// in `(0, 1]`.
///
/// Errors (`InvalidInput`): `every per-iteration series must have one value per iteration`;
/// `stage {key} applies only to component histories` (or `... box histories` for a stage that
/// only component runs time; every box stage is also a component stage); `stage keys must be
/// unique`; `{field} applies only to {box|component} histories`; `growth_target must lie in (0, 1]`.
pub(crate) fn validate_history(history: &SsoRunHistory) -> Result<()> {
    let n = history.iterations();
    let aligned = history.phase.len() == n
        && history.evaluations.len() == n
        && history.cumulative_evaluations.len() == n
        && history.purity.len() == n
        && history.measure_after_trim.len() == n
        && history.growth_rate.len() == n
        && history.cumulative_time.len() == n
        && [
            &history.normalized_measure,
            &history.normalized_measure_before_trim,
            &history.padding_ratio,
            &history.time_elapsed_iteration,
        ]
        .iter()
        .all(|series| series.as_ref().is_none_or(|values| values.len() == n))
        && [
            &history.number_good_designs,
            &history.number_acceptable_designs,
            &history.number_useful_designs,
            &history.number_acceptable_and_useful_designs,
        ]
        .iter()
        .all(|series| series.as_ref().is_none_or(|values| values.len() == n))
        && [
            &history.normalized_interval_size_before_trim,
            &history.normalized_interval_size_after_trim,
            &history.component_measure_before_trim,
            &history.component_measure_after_trim,
            &history.normalized_component_measure_before_trim,
            &history.normalized_component_measure_after_trim,
        ]
        .iter()
        .all(|matrix| matrix.as_ref().is_none_or(|values| values.nrows() == n))
        && history
            .stage_times
            .iter()
            .all(|series| series.seconds.len() == n)
        && history.box_bounds.as_ref().is_none_or(|bounds| {
            let shape = bounds.lower_after.dim();
            shape.0 == n
                && bounds.upper_after.dim() == shape
                && bounds.lower_before.dim() == shape
                && bounds.upper_before.dim() == shape
        });
    if !aligned {
        return Err(invalid(
            "every per-iteration series must have one value per iteration",
        ));
    }
    let table = history.kind.time_stages();
    for (index, series) in history.stage_times.iter().enumerate() {
        if !table.contains(&series.stage) {
            let other = match history.kind {
                SsoRunKind::Box => "component",
                SsoRunKind::Component => "box",
            };
            return Err(DesignOptError::InvalidInput(format!(
                "stage {} applies only to {other} histories",
                series.stage.as_str()
            )));
        }
        if history.stage_times[..index]
            .iter()
            .any(|earlier| earlier.stage == series.stage)
        {
            return Err(invalid("stage keys must be unique"));
        }
    }
    let box_fields = [
        (
            "normalized_interval_size_before_trim",
            history.normalized_interval_size_before_trim.is_some(),
        ),
        (
            "normalized_interval_size_after_trim",
            history.normalized_interval_size_after_trim.is_some(),
        ),
        ("box_bounds", history.box_bounds.is_some()),
    ];
    let component_fields = [
        (
            "component_measure_before_trim",
            history.component_measure_before_trim.is_some(),
        ),
        (
            "component_measure_after_trim",
            history.component_measure_after_trim.is_some(),
        ),
        (
            "normalized_component_measure_before_trim",
            history.normalized_component_measure_before_trim.is_some(),
        ),
        (
            "normalized_component_measure_after_trim",
            history.normalized_component_measure_after_trim.is_some(),
        ),
        ("padding_ratio", history.padding_ratio.is_some()),
    ];
    let (foreign, owner): (&[(&str, bool)], &str) = match history.kind {
        SsoRunKind::Box => (&component_fields, "component"),
        SsoRunKind::Component => (&box_fields, "box"),
    };
    if let Some((field, _)) = foreign.iter().find(|(_, present)| *present) {
        return Err(DesignOptError::InvalidInput(format!(
            "{field} applies only to {owner} histories"
        )));
    }
    if let GrowthTarget::Purity(target) = history.growth_target
        && !(target.is_finite() && target > 0.0 && target <= 1.0)
    {
        return Err(invalid("growth_target must lie in (0, 1]"));
    }
    Ok(())
}
