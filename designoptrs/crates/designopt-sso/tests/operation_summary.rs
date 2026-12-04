//! Protect the operation summary of box and component runs: work counts, exhausted caps and limits, and run facts,
//! with the termination reasons of the cap refusals and progress stops that set them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{
    CandidateRegion, DynamicCutPayload, DynamicGeometryEvidence, DynamicRegion,
    DynamicRegionProvider, DynamicRegionSnapshot, DynamicSubsetEvidence, DynamicTrimmingProposal,
    GeometryStatus, GeometryWorkPolicy, Region, RegionCapabilities, RegionClassification,
    RegionDescriptor, RegionError, RegionResult,
};
use designopt_sso::components::{
    ComponentIterationRecord, ComponentLayout, ComponentRegionKind, ComponentSsoCallbacks,
    ComponentSsoOptions, ComponentTerminationReason, optimize_components_from_box,
    optimize_components_seeded,
};
use designopt_sso::{
    BoxIterationRecord, BoxSsoCallbacks, BoxSsoOptions, LeannessPolicy, SsoOperationSummary,
    SsoTerminationReason, TrimmingPasses, optimize_box_seeded, optimize_box_with,
};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the unit design space `[0, 1]^2` and the center box `[0.4, 0.6]^2`.
fn unit_boxes() -> Result<(DesignBox, DesignBox)> {
    Ok((
        DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?,
        DesignBox::new(array![0.4, 0.4], array![0.6, 0.6])?,
    ))
}

/// Return the performance deficit `-1` for every row: every design is good, and every row is useful.
fn all_good(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    DesignEvaluation::new(
        Array2::from_elem((samples.nrows(), 1), -1.0),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Return the performance deficit `+1` for every row: every design is bad.
fn all_bad(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    DesignEvaluation::new(
        Array2::from_elem((samples.nrows(), 1), 1.0),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Return the two one-variable components of the unit design space.
fn two_components() -> Result<ComponentLayout> {
    ComponentLayout::new(vec![vec![0], vec![1]], 2)
}

/// The summary of the cap-refusal case, where the total cap 35 refuses the first 10-row consolidation batch.
const CAP_REFUSAL_SUMMARY: SsoOperationSummary = SsoOperationSummary {
    total_evaluations: 30,
    exploration_evaluations: 30,
    consolidation_evaluations: 0,
    exploration_iterations: 3,
    consolidation_iterations: 0,
    total_budget_exhausted: true,
    exploration_budget_exhausted: false,
    consolidation_budget_exhausted: false,
    exploration_iterations_exhausted: true,
    consolidation_iterations_exhausted: false,
    purity_satisfied: false,
    converged_exploration: false,
    converged_consolidation: false,
    last_batch_invalid: false,
    trimming_search_incomplete: false,
};

/// A box run reports a total cap that refused a batch without being reached exactly, and the exhausted exploration limit.
#[test]
fn operation_summary_reports_cap_refusal_and_exhausted_iterations() -> Result<()> {
    // The three exploration batches use 30 rows; the first consolidation batch of 10 rows does not fit the
    // remaining 5 of the total cap 35.
    let (space, center) = unit_boxes()?;
    let options = BoxSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(2),
        maximum_function_evaluations: Some(35),
        ..BoxSsoOptions::default()
    };
    let result = optimize_box_seeded(&mut all_good, &center, &space, &options, 0)?;
    assert_eq!(result.operation_summary, CAP_REFUSAL_SUMMARY);
    Ok(())
}

/// A box run whose last batch rolled back reports it invalid, and a zero phase limit counts as exhausted.
#[test]
fn operation_summary_marks_a_rolled_back_last_batch_invalid() -> Result<()> {
    let (space, center) = unit_boxes()?;
    let options = BoxSsoOptions {
        number_samples: 5,
        maximum_exploration_iterations: Some(2),
        maximum_consolidation_iterations: Some(0),
        ..BoxSsoOptions::default()
    };
    let result = optimize_box_seeded(&mut all_bad, &center, &space, &options, 0)?;
    let summary = result.operation_summary;
    assert!(summary.last_batch_invalid);
    assert_eq!(summary.exploration_iterations, 2);
    assert!(summary.exploration_iterations_exhausted);
    assert!(summary.consolidation_iterations_exhausted);
    assert_eq!(
        result.termination_reason,
        SsoTerminationReason::NoValidSample
    );
    Ok(())
}

/// A component run reports the cap refusal of the box case with the same counts.
#[test]
fn component_operation_summary_reports_cap_refusal() -> Result<()> {
    // Components admit whole batches by the same rule as boxes, so the same 30 rows run.
    let (space, center) = unit_boxes()?;
    let options = ComponentSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(2),
        maximum_function_evaluations: Some(35),
        ..ComponentSsoOptions::default()
    };
    let result = optimize_components_from_box(
        &mut all_good,
        &center,
        &space,
        &two_components()?,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &options,
        &mut ChaCha8Rng::seed_from_u64(0),
        &mut ComponentSsoCallbacks::default(),
    )?;
    assert_eq!(result.operation_summary, CAP_REFUSAL_SUMMARY);
    Ok(())
}

/// A run that converges in exploration and then in consolidation reports both facts, in box and component runs.
#[test]
fn operation_summary_keeps_the_convergence_of_both_phases() -> Result<()> {
    // Every row is good and the growth rate is zero, so exploration converges at its first geometry comparison:
    // after one batch for a box, and after two for components, whose first batch defines the regions. The first
    // consolidation batch is pure, so the purity test stops consolidation.
    let (space, center) = unit_boxes()?;
    let box_options = BoxSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(3),
        fixed_exploration_iterations: false,
        fixed_consolidation_iterations: false,
        growth_rate: 0.0,
        adaptive_growth: false,
        apply_leanness: LeannessPolicy::Never,
        ..BoxSsoOptions::default()
    };
    let result = optimize_box_seeded(&mut all_good, &center, &space, &box_options, 0)?;
    let summary = result.operation_summary;
    assert_eq!(summary.exploration_iterations, 1);
    assert_eq!(summary.consolidation_iterations, 1);
    assert!(summary.converged_exploration);
    assert!(summary.converged_consolidation);
    assert_eq!(
        result.termination_reason,
        SsoTerminationReason::ConsolidationComplete
    );

    let options = ComponentSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(3),
        fixed_exploration_iterations: false,
        fixed_consolidation_iterations: false,
        growth_rate: 0.0,
        adaptive_growth: false,
        apply_leanness: LeannessPolicy::Never,
        ..ComponentSsoOptions::default()
    };
    let result = optimize_components_from_box(
        &mut all_good,
        &center,
        &space,
        &two_components()?,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &options,
        &mut ChaCha8Rng::seed_from_u64(0),
        &mut ComponentSsoCallbacks::default(),
    )?;
    let summary = result.operation_summary;
    assert_eq!(summary.exploration_iterations, 2);
    assert_eq!(summary.consolidation_iterations, 1);
    assert!(summary.converged_exploration);
    assert!(summary.converged_consolidation);
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::ConsolidationComplete
    );
    Ok(())
}

/// A batch that the phase cap and the total cap both refuse reports both caps, in box and component runs.
#[test]
fn both_refusing_caps_report_the_total_cap_in_box_and_component_runs() -> Result<()> {
    // Both caps are 15, so the second 10-row batch fits neither. No later batch tests the total cap, so only
    // this refusal can report it.
    let (space, center) = unit_boxes()?;
    let box_options = BoxSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(0),
        maximum_exploration_evaluations: Some(15),
        maximum_function_evaluations: Some(15),
        ..BoxSsoOptions::default()
    };
    let result = optimize_box_seeded(&mut all_good, &center, &space, &box_options, 0)?;
    assert_eq!(
        result.termination_reasons,
        [
            SsoTerminationReason::EvaluationLimit,
            SsoTerminationReason::ExplorationEvaluationLimit
        ]
    );

    let options = ComponentSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(0),
        maximum_exploration_evaluations: Some(15),
        maximum_function_evaluations: Some(15),
        ..ComponentSsoOptions::default()
    };
    let result = optimize_components_from_box(
        &mut all_good,
        &center,
        &space,
        &two_components()?,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &options,
        &mut ChaCha8Rng::seed_from_u64(0),
        &mut ComponentSsoCallbacks::default(),
    )?;
    assert_eq!(
        result.termination_reasons,
        [
            ComponentTerminationReason::EvaluationLimit,
            ComponentTerminationReason::ExplorationEvaluationLimit
        ]
    );
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::EvaluationLimit
    );
    let summary = result.operation_summary;
    assert_eq!(summary.total_evaluations, 10);
    assert!(summary.total_budget_exhausted);
    assert!(summary.exploration_budget_exhausted);
    Ok(())
}

/// A progress stop in the iteration that met the exploration criterion keeps the convergence fact and the `Stopped` status.
#[test]
fn progress_stop_keeps_the_convergence_of_its_iteration() -> Result<()> {
    // Exploration converges after one batch for a box and after two for components, so the callback stops in
    // the iteration whose record states convergence.
    let (space, center) = unit_boxes()?;
    let box_options = BoxSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(0),
        fixed_exploration_iterations: false,
        growth_rate: 0.0,
        adaptive_growth: false,
        apply_leanness: LeannessPolicy::Never,
        ..BoxSsoOptions::default()
    };
    let mut stop_box = |_: &BoxIterationRecord| true;
    let result = optimize_box_with(
        &mut all_good,
        &center,
        &space,
        &box_options,
        &mut ChaCha8Rng::seed_from_u64(0),
        &mut BoxSsoCallbacks {
            progress: Some(&mut stop_box),
            ..BoxSsoCallbacks::default()
        },
    )?;
    assert_eq!(result.operation_summary.exploration_iterations, 1);
    assert!(result.operation_summary.converged_exploration);
    assert_eq!(
        result.termination_reasons,
        [
            SsoTerminationReason::Stopped,
            SsoTerminationReason::ExplorationConverged
        ]
    );
    assert_eq!(result.termination_reason, SsoTerminationReason::Stopped);

    let options = ComponentSsoOptions {
        number_samples: 10,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(0),
        fixed_exploration_iterations: false,
        growth_rate: 0.0,
        adaptive_growth: false,
        apply_leanness: LeannessPolicy::Never,
        ..ComponentSsoOptions::default()
    };
    let mut stop_converged = |record: &ComponentIterationRecord| record.phase_converged;
    let result = optimize_components_from_box(
        &mut all_good,
        &center,
        &space,
        &two_components()?,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &options,
        &mut ChaCha8Rng::seed_from_u64(0),
        &mut ComponentSsoCallbacks {
            progress: Some(&mut stop_converged),
            ..ComponentSsoCallbacks::default()
        },
    )?;
    assert_eq!(result.operation_summary.exploration_iterations, 2);
    assert!(result.operation_summary.converged_exploration);
    assert_eq!(
        result.termination_reasons,
        [
            ComponentTerminationReason::Stopped,
            ComponentTerminationReason::ExplorationConverged
        ]
    );
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::Stopped
    );
    Ok(())
}

/// An interval `[lower, upper]` in `[0, 1]` whose every trimming proposal has unavailable arithmetic.
#[derive(Clone)]
struct UnavailableProposals {
    lower: f64,
    upper: f64,
}

impl UnavailableProposals {
    /// Return the interval as a design box.
    fn interval(&self) -> RegionResult<DesignBox> {
        Ok(DesignBox::new(array![self.lower], array![self.upper])?)
    }
}

impl DynamicRegionProvider for UnavailableProposals {
    /// Copy the interval.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(self.clone()))
    }
    /// Export the interval and the capabilities that component runs require.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        let interval = self.interval()?;
        DynamicRegionSnapshot::new(
            RegionDescriptor::new(
                "test.unavailable-proposals",
                1,
                serde_json::json!({"lower": self.lower, "upper": self.upper}),
            )?,
            DesignBox::new(array![0.0], array![1.0])?,
            interval.clone(),
            Some(interval),
            None,
            RegionCapabilities {
                rejection_sampling: true,
                exact_measure: true,
                initialize: true,
                growth: true,
                trimming: true,
                geometry_change: true,
                containment: true,
                ..Default::default()
            },
        )
    }
    /// Classify by the closed interval.
    fn classify(&mut self, rows: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        let score = rows
            .column(0)
            .mapv(|x| (self.lower - x).max(x - self.upper));
        Ok(RegionClassification {
            is_inside: score.mapv(|value| value <= 0.0),
            score,
        })
    }
    /// Return the interval length.
    fn exact_measure(&mut self, _: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        Ok(Some(self.upper - self.lower))
    }
    /// Take the seed box as the interval.
    fn initialize_from_box(
        &mut self,
        seed: &DesignBox,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(Self {
            lower: seed.lower()[0],
            upper: seed.upper()[0],
        }))
    }
    /// Move both ends outward by the rate times the unit domain width, inside the domain.
    fn expanded(
        &mut self,
        rate: f64,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(Self {
            lower: (self.lower - rate).max(0.0),
            upper: (self.upper + rate).min(1.0),
        }))
    }
    /// Fail every proposal with unavailable arithmetic.
    fn propose_trimming(
        &mut self,
        _: ArrayView2<'_, f64>,
        _: usize,
        _: ArrayView1<'_, bool>,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<Vec<DynamicTrimmingProposal>> {
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            message: "controlled proposal".into(),
        })
    }
    /// Keep the interval: no proposal gives a cut, so only the evidence refresh without cuts reaches here.
    fn apply_trimmings(
        &mut self,
        _: ArrayView2<'_, f64>,
        _: ArrayView1<'_, bool>,
        _: &[Box<dyn DynamicCutPayload>],
        _: bool,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(self.clone()))
    }
    /// Compare the interval ends.
    fn geometry_change(
        &mut self,
        other: &Region,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicGeometryEvidence> {
        let other = other
            .as_dynamic()
            .expect("dynamic region")
            .provider_as_any()
            .downcast_ref::<Self>()
            .expect("interval fixture");
        Ok(DynamicGeometryEvidence {
            change: Some(
                (self.lower - other.lower)
                    .abs()
                    .max((self.upper - other.upper).abs()),
            ),
            complete: true,
            status: None,
            metric: "interval ends".into(),
            numerical_tolerance: None,
            work: None,
        })
    }
    /// Prove containment by the interval ends.
    fn geometry_subset_evidence(
        &mut self,
        other: &Region,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicSubsetEvidence> {
        let other = other
            .as_dynamic()
            .expect("dynamic region")
            .provider_as_any()
            .downcast_ref::<Self>()
            .expect("interval fixture");
        Ok(DynamicSubsetEvidence {
            is_subset: Some(other.lower <= self.lower && self.upper <= other.upper),
            complete: true,
            status: None,
            method: "interval ends".into(),
            work: None,
        })
    }
}

/// Only a pass cap that refused a requested pass marks the trimming search incomplete in the summary.
#[test]
fn operation_summary_separates_unavailable_geometry_from_the_pass_cap() -> Result<()> {
    // Single passes over the two default removal orders request two passes. A cap of 2 refuses none, so the
    // search is incomplete only from unavailable geometry; a cap of 1 refuses the second pass.
    let (space, _) = unit_boxes()?;
    let regions = (0..2)
        .map(|_| {
            Ok(Region::Dynamic(DynamicRegion::new(Box::new(
                UnavailableProposals {
                    lower: 0.4,
                    upper: 0.6,
                },
            ))?))
        })
        .collect::<RegionResult<Vec<_>>>()
        .expect("fixture regions");
    let mut evaluator = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            samples.column(0).mapv(|x| x - 0.55).insert_axis(Axis(1)),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    for (maximum_passes, stopped_at_cap) in [(2, false), (1, true)] {
        let mut options = ComponentSsoOptions {
            number_samples: 10,
            maximum_exploration_iterations: Some(1),
            maximum_consolidation_iterations: Some(0),
            apply_leanness: LeannessPolicy::Never,
            retain_trimming: true,
            ..ComponentSsoOptions::default()
        };
        options.trimming.passes = TrimmingPasses::Single;
        options.trimming.maximum_passes = Some(maximum_passes);
        let result = optimize_components_seeded(
            &mut evaluator,
            &regions,
            &space,
            &two_components()?,
            &options,
            0,
        )?;
        let record = &result.iterations[0];
        assert_eq!(record.trimming_search_complete, Some(false));
        assert_eq!(record.trimming_passes, maximum_passes);
        let trim = record.trimming.as_ref().expect("retained trim");
        assert_eq!(trim.stopped_at_pass_cap, Some(stopped_at_cap));
        assert_eq!(
            trim.geometry_status,
            Some(GeometryStatus::ArithmeticUnavailable)
        );
        assert_eq!(
            result.operation_summary.trimming_search_incomplete, stopped_at_cap,
            "cap {maximum_passes}"
        );
    }
    Ok(())
}
