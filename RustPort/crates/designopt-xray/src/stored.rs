//! Inspect named observations without drawing samples or evaluating a model.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::evaluator::{convert, masked_evaluation};
use crate::{
    EvaluatorMetadata, JobControl, MarkerCriterion, Projection, ProjectionResult, Result,
    SamplingDiagnostics, XRayConfig, XRayDomain, XRayError, XRayEvaluation,
};
use designopt_core::{DesignBox, DesignEvaluation};
use designopt_sso::{
    BoxSsoOptions, RequirementSpace, TrimOptions, TrimmingPasses, box_measure_volume,
    label_evaluation, label_evaluation_with_policy, trim_box, trimming_order,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, time::Instant};

/// The source of an X-Ray projection. Stored observations require no sampler or model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum XRaySourceMode {
    /// Generate designs and evaluate their responses.
    Model,
    /// Select existing design rows and convert their direct responses.
    Stored,
}

/// Owned design rows and direct measures. Names preserve column meaning after record reordering.
/// Coordinates are finite. Measures may be infinite, but never NaN. Unsampled designs remain untested.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XRaySampleData {
    #[serde(with = "crate::wire::matrix")]
    design_samples: Array2<f64>,
    #[serde(with = "crate::wire::matrix")]
    performance_measures: Array2<f64>,
    #[serde(with = "crate::wire::matrix")]
    physical_measures: Array2<f64>,
    variable_names: Vec<String>,
    quantity_names: Vec<String>,
}

impl XRaySampleData {
    /// Copy nonempty finite design rows and their aligned direct measures.
    /// Performance needs at least one column. None or zero physical columns means no physical requirements.
    /// Names are unique nonblank text or empty for binding to the first domain's record order.
    pub fn new(
        design_samples: ArrayView2<'_, f64>,
        performance_measures: ArrayView2<'_, f64>,
        physical_measures: Option<ArrayView2<'_, f64>>,
        variable_names: Vec<String>,
        quantity_names: Vec<String>,
    ) -> Result<Self> {
        let result = Self {
            design_samples: design_samples.to_owned(),
            performance_measures: performance_measures.to_owned(),
            physical_measures: physical_measures.map_or_else(
                || Array2::zeros((design_samples.nrows(), 0)),
                |values| values.to_owned(),
            ),
            variable_names,
            quantity_names,
        };
        result.validate()?;
        Ok(result)
    }

    /// Check matrix domains, row alignment, and optional unique names without changing any observation.
    pub fn validate(&self) -> Result<()> {
        let rows = self.design_samples.nrows();
        if rows == 0
            || self.design_samples.ncols() == 0
            || self.design_samples.iter().any(|value| !value.is_finite())
            || self.performance_measures.nrows() != rows
            || self.performance_measures.ncols() == 0
            || self.physical_measures.nrows() != rows
            || self
                .performance_measures
                .iter()
                .chain(&self.physical_measures)
                .any(|value| value.is_nan())
        {
            return Err(invalid(
                "stored designs must be nonempty finite rows; direct measures must align and exclude NaN",
            ));
        }
        column_names(&self.variable_names, self.design_samples.ncols(), false)?;
        column_names(
            &self.quantity_names,
            self.performance_measures.ncols(),
            false,
        )?;
        Ok(())
    }

    /// Return the positive number of observations. No response is inferred between these rows.
    pub fn number_rows(&self) -> usize {
        self.design_samples.nrows()
    }

    /// Borrow immutable design coordinates in stored column order.
    pub fn design_samples(&self) -> ArrayView2<'_, f64> {
        self.design_samples.view()
    }

    /// Borrow immutable direct performance measures in stored column order.
    pub fn performance_measures(&self) -> ArrayView2<'_, f64> {
        self.performance_measures.view()
    }

    /// Borrow immutable physical measures. A zero-column matrix means no physical requirements.
    pub fn physical_measures(&self) -> ArrayView2<'_, f64> {
        self.physical_measures.view()
    }

    /// Borrow the names bound to design columns, or an empty slice before first domain use.
    pub fn variable_names(&self) -> &[String] {
        &self.variable_names
    }

    /// Borrow the names bound to performance columns, or an empty slice before first domain use.
    pub fn quantity_names(&self) -> &[String] {
        &self.quantity_names
    }

    /// Copy the same observations into an exact named variable and performance order.
    /// Initially unnamed columns bind in their existing order. Missing, repeated, or unknown names fail.
    pub fn aligned(&self, variables: &[String], quantities: &[String]) -> Result<Self> {
        self.validate()?;
        column_names(variables, self.design_samples.ncols(), true)?;
        column_names(quantities, self.performance_measures.ncols(), true)?;
        let order = |source: &[String], requested: &[String]| -> Result<Vec<usize>> {
            if source.is_empty() {
                return Ok((0..requested.len()).collect());
            }
            requested
                .iter()
                .map(|name| {
                    source.iter().position(|old| old == name).ok_or_else(|| {
                        invalid("stored column names must match the variable and quantity records")
                    })
                })
                .collect()
        };
        Ok(Self {
            design_samples: self
                .design_samples
                .select(Axis(1), &order(&self.variable_names, variables)?),
            performance_measures: self
                .performance_measures
                .select(Axis(1), &order(&self.quantity_names, quantities)?),
            physical_measures: self.physical_measures.clone(),
            variable_names: variables.to_vec(),
            quantity_names: quantities.to_vec(),
        })
    }

    /// Require names and widths to match the installed configuration, including physical channels.
    pub(crate) fn validate_for_config(&self, config: &XRayConfig) -> Result<()> {
        self.validate()?;
        let variables: Vec<String> = config
            .variables
            .iter()
            .map(|item| item.name.clone())
            .collect();
        let quantities: Vec<String> = config
            .quantities
            .iter()
            .map(|item| item.name.clone())
            .collect();
        if self.variable_names != variables
            || self.quantity_names != quantities
            || self.physical_measures.ncols() != config.physical_quantities.len()
        {
            return Err(invalid(
                "stored columns must align with all declared variables and quantities",
            ));
        }
        Ok(())
    }
}

/// Return source rows inside the design space and the hidden coordinates of the selected solution box.
/// Displayed coordinates span the design space. Row order and duplicate observations remain unchanged.
pub fn projection_row_indices(config: &XRayConfig, pair: [usize; 2]) -> Result<Vec<usize>> {
    let data = config
        .sample_data
        .as_ref()
        .ok_or_else(|| invalid("stored projection requires sample_data"))?;
    data.validate_for_config(config)?;
    if pair[0] == pair[1] || pair.iter().any(|index| *index >= config.variables.len()) {
        return Err(invalid(
            "projection pair requires two distinct valid variable indices",
        ));
    }
    Ok((0..data.number_rows())
        .filter(|&row| {
            config
                .variables
                .iter()
                .enumerate()
                .all(|(column, variable)| {
                    let value = data.design_samples[(row, column)];
                    value >= variable.lower
                        && value <= variable.upper
                        && (pair.contains(&column)
                            || (value >= variable.box_lower && value <= variable.box_upper))
                })
        })
        .collect())
}

/// Convert direct stored measures using the current declared inclusive limits and unit conversion weights.
/// Return aligned deficits and raw measures. Positive infinity retains explicit response rejection. No model runs.
pub fn stored_evaluation(domain: &XRayDomain) -> Result<XRayEvaluation> {
    stored_evaluation_for_config(domain.config())
}

/// Convert an installed source while checking imported projections, without creating a new domain identity.
pub(crate) fn stored_evaluation_for_config(config: &XRayConfig) -> Result<XRayEvaluation> {
    let data = config
        .sample_data
        .as_ref()
        .ok_or_else(|| invalid("stored evaluation requires sample_data"))?;
    data.validate_for_config(config)?;
    Ok(XRayEvaluation {
        evaluation: DesignEvaluation::new(
            convert(data.performance_measures.view(), &config.quantities)?,
            convert(data.physical_measures.view(), &config.physical_quantities)?,
        )?,
        performance_measure: Some(data.performance_measures.clone()),
        physical_measure: Some(data.physical_measures.clone()),
        numeric_channels: Default::default(),
        metadata: EvaluatorMetadata::default(),
    })
}

/// Classify stored observations once, then retain each panel's eligible rows and original source indices.
/// Return zero evaluator and sampler work. Empty panels are valid. Cancellation returns no partial result.
/// The seed controls only random violation markers; it never generates a design or a response.
pub fn compute_stored_projections(
    domain: &XRayDomain,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    let config = domain.config();
    config.validate()?;
    let mut plan = config.plan_workload()?;
    if config.source_mode() != XRaySourceMode::Stored {
        return Err(invalid("stored projections require sample_data"));
    }
    control.check()?;
    let start = Instant::now();
    let producing_configuration = domain.stamp_checked(control)?;
    let output = stored_evaluation(domain)?;
    let effective = masked_evaluation(&output.evaluation, config)?;
    let labels = label_evaluation(&effective, config.requirement_space)?;
    let data = config.sample_data.as_ref().expect("stored source checked");
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let rejected: Vec<bool> = (0..data.number_rows())
        .map(|row| {
            output
                .evaluation
                .performance_deficit()
                .row(row)
                .iter()
                .chain(
                    output
                        .evaluation
                        .physical_feasibility_deficit()
                        .row(row)
                        .iter(),
                )
                .any(|value| *value == f64::INFINITY)
        })
        .collect();
    let violated: Vec<Option<usize>> = (0..data.number_rows())
        .map(|row| {
            if rejected[row] || labels.is_good_performance[row] {
                return None;
            }
            let candidates: Vec<usize> = effective
                .performance_deficit()
                .row(row)
                .iter()
                .enumerate()
                .filter_map(|(index, value)| (*value > 0.0).then_some(index))
                .collect();
            match config.marker_criterion {
                MarkerCriterion::Worst => candidates.into_iter().reduce(|a, b| {
                    if effective.performance_deficit()[(row, b)]
                        > effective.performance_deficit()[(row, a)]
                    {
                        b
                    } else {
                        a
                    }
                }),
                MarkerCriterion::Random => (!candidates.is_empty())
                    .then(|| candidates[rng.random_range(0..candidates.len())]),
            }
        })
        .collect();
    let mut projections = Vec::with_capacity(config.desired_pairs.len());
    for &pair in &config.desired_pairs {
        control.check()?;
        let rows = projection_row_indices(config, pair)?;
        let select_flags = |flags: &[bool]| rows.iter().map(|index| flags[*index]).collect();
        projections.push(Projection {
            pair,
            samples: data.design_samples.select(Axis(0), &rows),
            performance_deficit: output
                .evaluation
                .performance_deficit()
                .select(Axis(0), &rows),
            physical_deficit: output
                .evaluation
                .physical_feasibility_deficit()
                .select(Axis(0), &rows),
            performance_active: config
                .quantities
                .iter()
                .map(|quantity| quantity.active)
                .collect(),
            numeric_channels: Default::default(),
            chunk_lengths: vec![],
            batch_metadata: vec![],
            performance_measure: config
                .retain_raw_measures
                .then(|| data.performance_measures.select(Axis(0), &rows)),
            physical_measure: config
                .retain_raw_measures
                .then(|| data.physical_measures.select(Axis(0), &rows)),
            score: rows.iter().map(|index| labels.score[*index]).collect(),
            is_good_performance: rows
                .iter()
                .map(|index| labels.is_good_performance[*index])
                .collect(),
            is_physically_feasible: rows
                .iter()
                .map(|index| labels.is_physically_feasible[*index])
                .collect(),
            is_acceptable: rows
                .iter()
                .map(|index| labels.is_acceptable[*index])
                .collect(),
            is_useful: rows.iter().map(|index| labels.is_useful[*index]).collect(),
            model_rejected: select_flags(&rejected),
            violated_requirement: rows.iter().map(|index| violated[*index]).collect(),
            source_indices: Some(rows),
        });
        control.advance(0, 1, 0)?;
    }
    plan.numeric_channel_layout = crate::projection::numeric_layout(
        config.quantities.len(),
        config.physical_quantities.len(),
        config
            .retain_raw_measures
            .then_some(config.quantities.len()),
        config
            .retain_raw_measures
            .then_some(config.physical_quantities.len()),
        &Default::default(),
    )?;
    plan.retained_numeric_bytes =
        crate::projection::retained_numeric_bytes(&plan.numeric_channel_layout, plan.sample_count)?;
    control.check()?;
    if producing_configuration != domain.stamp_checked(control)? {
        return Err(XRayError::StaleResult);
    }
    Ok(ProjectionResult {
        projections,
        producing_configuration,
        configuration: config.clone(),
        work_plan: plan,
        seed,
        random_algorithm: "ChaCha8Rng (rand_chacha 0.9); violation markers only".into(),
        evaluation_batches: 0,
        sampling: SamplingDiagnostics::default(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// A box chosen only from observed rows. Its interior does not certify unobserved designs.
#[derive(Debug, Clone, Serialize)]
pub struct XRayStoredBoxResult {
    pub candidate_box: DesignBox,
    pub initial_box: DesignBox,
    pub number_stored_rows: usize,
    pub total_valid_rows: usize,
    pub number_valid_rows: usize,
    pub number_other_rows: usize,
    pub trimming_complete: bool,
    pub trimming_passes: usize,
    pub final_measure: f64,
    pub selected_measure: f64,
    pub options: BoxSsoOptions,
}

/// Shrink the extent of valid observed rows with the existing native box trimmer.
/// None uses reduced passes and a 200-pass cap. Options affect trimming only, not sampling or growth.
/// Valid means good performance and physical feasibility, regardless of the intermediate requirement space.
/// Return contained geometry, actual row counts, and search-completeness evidence; no model or sampler runs.
pub fn trim_stored_box(
    domain: &XRayDomain,
    options: Option<&BoxSsoOptions>,
    seed: u64,
) -> Result<XRayStoredBoxResult> {
    let config = domain.config();
    config.validate()?;
    let options = options.cloned().unwrap_or_else(|| BoxSsoOptions {
        trimming: TrimOptions {
            passes: TrimmingPasses::Reduced,
            maximum_passes: Some(200),
            ..Default::default()
        },
        ..Default::default()
    });
    options.validate()?;
    let data = config
        .sample_data
        .as_ref()
        .ok_or_else(|| invalid("stored trimming requires sample_data"))?;
    let output = stored_evaluation(domain)?;
    let effective = masked_evaluation(&output.evaluation, config)?;
    let labels = label_evaluation_with_policy(
        &effective,
        RequirementSpace::Omega2,
        &options.performance_scoring,
        &options.physical_scoring,
        options
            .performance_weights
            .as_ref()
            .map(|weights| weights.view()),
        options
            .physical_weights
            .as_ref()
            .map(|weights| weights.view()),
    )?;
    let inside_domain = config
        .design_space()?
        .contains(data.design_samples.view())?;
    let valid: Array1<bool> = Array1::from_iter((0..data.number_rows()).map(|row| {
        labels.is_good_performance[row]
            && labels.is_physically_feasible[row]
            && !output
                .evaluation
                .performance_deficit()
                .row(row)
                .iter()
                .chain(
                    output
                        .evaluation
                        .physical_feasibility_deficit()
                        .row(row)
                        .iter(),
                )
                .any(|value| *value == f64::INFINITY)
    }));
    let admitted: Vec<usize> = (0..data.number_rows())
        .filter(|row| valid[*row] && inside_domain[*row])
        .collect();
    if admitted.is_empty() {
        return Err(invalid(
            "no stored row in the design space is valid under the current limits",
        ));
    }
    let lower = Array1::from_iter((0..data.design_samples.ncols()).map(|column| {
        admitted
            .iter()
            .map(|row| data.design_samples[(*row, column)])
            .fold(f64::INFINITY, f64::min)
    }));
    let upper = Array1::from_iter((0..data.design_samples.ncols()).map(|column| {
        admitted
            .iter()
            .map(|row| data.design_samples[(*row, column)])
            .fold(f64::NEG_INFINITY, f64::max)
    }));
    let initial_box = DesignBox::new(lower, upper)?;
    let inside = initial_box.contains(data.design_samples.view())?;
    let rows: Vec<usize> = (0..data.number_rows()).filter(|row| inside[*row]).collect();
    let samples = data.design_samples.select(Axis(0), &rows);
    let viable = valid.select(Axis(0), &rows);
    let scores = labels.score.select(Axis(0), &rows);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let orders = trimming_order(
        viable.mapv(|value| !value).view(),
        scores.view(),
        options.trimming_order,
        &mut rng,
    )?;
    let result = trim_box(
        samples.view(),
        viable.view(),
        &orders,
        &initial_box,
        &options.trimming,
    )?;
    let final_inside = result.candidate_box.contains(data.design_samples.view())?;
    Ok(XRayStoredBoxResult {
        final_measure: box_measure_volume(&result.candidate_box, 1.0)?,
        selected_measure: result.measure,
        candidate_box: result.candidate_box,
        initial_box,
        number_stored_rows: data.number_rows(),
        total_valid_rows: admitted.len(),
        number_valid_rows: (0..data.number_rows())
            .filter(|row| final_inside[*row] && valid[*row])
            .count(),
        number_other_rows: (0..data.number_rows())
            .filter(|row| final_inside[*row] && !valid[*row])
            .count(),
        trimming_complete: result.search_complete,
        trimming_passes: result.passes_completed,
        options,
    })
}

/// Validate optional or required column names for one declared width.
fn column_names(names: &[String], width: usize, required: bool) -> Result<()> {
    if names.is_empty() && !required {
        return Ok(());
    }
    let unique: BTreeSet<&str> = names.iter().map(String::as_str).collect();
    if names.len() != width
        || unique.len() != width
        || names.iter().any(|name| name.trim().is_empty())
    {
        return Err(invalid(
            "stored column names must contain one unique nonblank name per column",
        ));
    }
    Ok(())
}

/// Create an input error without changing stored observation evidence.
fn invalid(message: &str) -> XRayError {
    XRayError::InvalidInput(message.into())
}
