//! Sample explicit two-coordinate sections and preserve aligned labels and numerical channels.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::evaluator::{masked_evaluation, validate_batch};
use crate::sampling::validate_projection_samples;
use crate::{
    BuiltinProjectionSampler, ConfigurationStamp, JobControl, MarkerCriterion, ProjectionSampler,
    Result, SamplingDiagnostics, XRayConfig, XRayDomain, XRayError, XRayEvaluator, XRayWorkPlan,
};
use designopt_core::{DesignBox, DesignEvaluation};
use designopt_sso::label_evaluation;
use ndarray::{Array2, Axis, Slice};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// One aligned two-variable projection. Deficits are effective after activation; raw deficits preserve the model output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Projection {
    pub pair: [usize; 2],
    #[serde(with = "crate::wire::matrix")]
    pub samples: Array2<f64>,
    #[serde(with = "crate::wire::matrix")]
    pub performance_deficit: Array2<f64>,
    #[serde(with = "crate::wire::matrix")]
    pub physical_deficit: Array2<f64>,
    #[serde(with = "crate::wire::matrix")]
    pub raw_performance_deficit: Array2<f64>,
    #[serde(with = "crate::wire::matrix")]
    pub raw_physical_deficit: Array2<f64>,
    #[serde(with = "crate::wire::optional_matrix")]
    pub performance_measure: Option<Array2<f64>>,
    #[serde(with = "crate::wire::optional_matrix")]
    pub physical_measure: Option<Array2<f64>>,
    #[serde(with = "crate::wire::vector")]
    pub score: Vec<f64>,
    pub is_good_performance: Vec<bool>,
    pub is_physically_feasible: Vec<bool>,
    pub is_acceptable: Vec<bool>,
    pub is_useful: Vec<bool>,
    pub model_rejected: Vec<bool>,
    /// Zero-based violated performance column. None means no ordinary violation or model rejection.
    pub violated_requirement: Vec<Option<usize>>,
}

/// Complete projections with declared producing inputs, resolved work, native seed, timing, and exact call count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectionResult {
    pub projections: Vec<Projection>,
    pub producing_configuration: ConfigurationStamp,
    pub configuration: XRayConfig,
    pub work_plan: XRayWorkPlan,
    pub seed: u64,
    pub random_algorithm: String,
    pub evaluation_batches: usize,
    pub sampling: SamplingDiagnostics,
    pub elapsed_seconds: f64,
}

/// Compute every configured pair using uniform sampling and bounded evaluator batches.
/// Projected coordinates span the design space. All other coordinates remain inside the selected solution box.
/// Return complete copied evidence only. Cancellation, deadline, or model errors return no partial result.
/// Native ChaCha8 seeds replay native draws; they do not reproduce NumPy's generator sequence.
pub fn compute_projections<E: XRayEvaluator + ?Sized>(
    domain: &XRayDomain,
    evaluator: &mut E,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    compute_projections_with_sampler(
        domain,
        evaluator,
        &mut BuiltinProjectionSampler,
        seed,
        control,
    )
}

/// Compute projections with an explicitly supplied native sampling policy and copied declared options.
/// The mixed box uses outer bounds for displayed coordinates and selected solution bounds for every hidden coordinate.
/// Validate the complete returned sample shape, finite coordinates, and membership before the first model call for each pair.
/// Record actual sampler calls and optional reported predictor work. Unknown predictor work remains unavailable.
pub fn compute_projections_with_sampler<
    E: XRayEvaluator + ?Sized,
    S: ProjectionSampler + ?Sized,
>(
    domain: &XRayDomain,
    evaluator: &mut E,
    sampler: &mut S,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    let config = domain.config();
    config.validate()?;
    let plan = config.plan_workload()?;
    control.check()?;
    let start = Instant::now();
    let producing_configuration = domain.stamp_checked(control)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut projections = Vec::with_capacity(config.desired_pairs.len());
    let mut batches = 0;
    let mut sampling = SamplingDiagnostics::default();
    let solution = config.solution_box()?;
    let design = config.design_space()?;
    let mut expected_schema = None;
    for &pair in &config.desired_pairs {
        control.check()?;
        let mut lower = solution.lower().clone();
        let mut upper = solution.upper().clone();
        for &i in &pair {
            lower[i] = design.lower()[i];
            upper[i] = design.upper()[i];
        }
        let bounds = DesignBox::new(lower, upper)?;
        let outcome = sampler.sample(
            &bounds,
            config.samples_per_pair,
            &mut rng,
            &config.projection_sampling,
            control,
        )?;
        sampling.record(&outcome)?;
        control.record_sampling(&outcome)?;
        control.check()?;
        validate_projection_samples(&outcome.samples, &bounds, config.samples_per_pair)?;
        if producing_configuration != domain.stamp_checked(control)? {
            return Err(XRayError::StaleResult);
        }
        let samples = outcome.samples;
        let n = samples.nrows();
        let qp = config.quantities.len();
        let qf = config.physical_quantities.len();
        let mut raw_p = Array2::zeros((n, qp));
        let mut raw_f = Array2::zeros((n, qf));
        let mut measure_p = None;
        let mut measure_f = None;
        for offset in (0..n).step_by(config.batch_size) {
            control.check()?;
            if producing_configuration != domain.stamp_checked(control)? {
                return Err(XRayError::StaleResult);
            }
            let end = (offset + config.batch_size.min(n - offset)).min(n);
            let output = evaluator.evaluate(
                samples.slice_axis(Axis(0), Slice::from(offset..end)),
                config,
            )?;
            control.advance(end - offset, 0, 0)?;
            control.check()?;
            validate_batch(&output, end - offset, config)?;
            let schema = (
                output.performance_measure.is_some(),
                output.physical_measure.is_some(),
            );
            if expected_schema.is_some_and(|x| x != schema) {
                return Err(XRayError::InvalidInput("optional raw-measure schema changed between evaluator batches or projection pairs".into()));
            }
            expected_schema = Some(schema);
            raw_p
                .slice_axis_mut(Axis(0), Slice::from(offset..end))
                .assign(output.evaluation.performance_deficit());
            raw_f
                .slice_axis_mut(Axis(0), Slice::from(offset..end))
                .assign(output.evaluation.physical_feasibility_deficit());
            if config.retain_raw_measures {
                if let Some(data) = output.performance_measure {
                    measure_p
                        .get_or_insert_with(|| Array2::zeros((n, qp)))
                        .slice_axis_mut(Axis(0), Slice::from(offset..end))
                        .assign(&data);
                }
                if let Some(data) = output.physical_measure {
                    measure_f
                        .get_or_insert_with(|| Array2::zeros((n, qf)))
                        .slice_axis_mut(Axis(0), Slice::from(offset..end))
                        .assign(&data);
                }
            }
            batches += 1;
        }
        let raw = DesignEvaluation::new(raw_p.clone(), raw_f.clone())?;
        let effective = masked_evaluation(&raw, config)?;
        let labels = label_evaluation(&effective, config.requirement_space)?;
        let rejected: Vec<bool> = (0..n)
            .map(|r| {
                raw_p
                    .row(r)
                    .iter()
                    .chain(raw_f.row(r).iter())
                    .any(|&x| x == f64::INFINITY)
            })
            .collect();
        let violated = (0..n)
            .map(|r| {
                if rejected[r] || labels.is_good_performance[r] {
                    return None;
                }
                let candidates: Vec<usize> = effective
                    .performance_deficit()
                    .row(r)
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &x)| (x > 0.0).then_some(i))
                    .collect();
                match config.marker_criterion {
                    MarkerCriterion::Worst => candidates.into_iter().reduce(|a, b| {
                        if effective.performance_deficit()[(r, b)]
                            > effective.performance_deficit()[(r, a)]
                        {
                            b
                        } else {
                            a
                        }
                    }),
                    MarkerCriterion::Random => {
                        if candidates.is_empty() {
                            None
                        } else {
                            Some(candidates[rng.random_range(0..candidates.len())])
                        }
                    }
                }
            })
            .collect();
        projections.push(Projection {
            pair,
            samples,
            performance_deficit: effective.performance_deficit().clone(),
            physical_deficit: effective.physical_feasibility_deficit().clone(),
            raw_performance_deficit: raw_p,
            raw_physical_deficit: raw_f,
            performance_measure: measure_p,
            physical_measure: measure_f,
            score: labels.score.to_vec(),
            is_good_performance: labels.is_good_performance.to_vec(),
            is_physically_feasible: labels.is_physically_feasible.to_vec(),
            is_acceptable: labels.is_acceptable.to_vec(),
            is_useful: labels.is_useful.to_vec(),
            model_rejected: rejected,
            violated_requirement: violated,
        });
        control.advance(0, 1, 0)?;
    }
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
        random_algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        evaluation_batches: batches,
        sampling,
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}
