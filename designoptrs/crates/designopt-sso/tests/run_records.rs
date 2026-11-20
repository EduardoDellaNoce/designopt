//! Protect the run records of box and component runs: the requested and effective options and the evaluator snapshot.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, DesignEvaluator, EvaluationMetadata, Result};
use designopt_regions::{GeometryWorkPolicy, Region};
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, initialize_component_regions,
    optimize_components_seeded,
};
use designopt_sso::{BoxSsoOptions, optimize_box_seeded};
use ndarray::{Array2, ArrayView2, Axis, array};
use serde_json::Value;
use std::cell::Cell;
use std::path::Path;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Read an optional count: a JSON integer, or `None` for the tag `{"state": "unavailable"}`.
fn optional_count(value: &Value) -> Option<usize> {
    value.as_u64().map(|count| count as usize)
}

/// Read a schedule: a JSON list of counts, or an empty schedule for the unavailable tag.
fn schedule(value: &Value) -> Vec<usize> {
    value.as_array().map_or_else(Vec::new, |values| {
        values
            .iter()
            .map(|count| count.as_u64().expect("count") as usize)
            .collect()
    })
}

/// Return the disk performance deficit `x1^2 + x2^2 - 0.5` without physical requirements.
fn disk(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = samples.map_axis(Axis(1), |row| row.dot(&row) - 0.5);
    DesignEvaluation::new(
        deficits.insert_axis(Axis(1)),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Return the disk domain `[-1, 1]^2` and the initial box `[-0.1, 0.1]^2`.
fn disk_boxes() -> Result<(DesignBox, DesignBox)> {
    Ok((
        DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?,
        DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?,
    ))
}

/// Return two one-variable planar components of the disk fixture and their layout.
fn disk_components() -> Result<(DesignBox, ComponentLayout, Vec<Region>)> {
    let (domain, seed) = disk_boxes()?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let regions = initialize_component_regions(
        &seed,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    Ok((domain, layout, regions))
}

/// The box effective options equal the DesignOptPy effective options for every case of the G001 vector, and
/// resolving them again gives the same record. Tolerance: exact; the growth rates are copies or clip bounds.
///
/// Regression: the run record cannot state the executed phase limits, schedules, and initial growth rate.
#[test]
fn effective_options_match_the_python_reference_vectors() -> Result<()> {
    let vector = reference_vector("G001-effective-options.json");
    let cases = vector["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 9);
    for case in cases {
        let inputs = &case["inputs"];
        let options = BoxSsoOptions {
            maximum_iterations: optional_count(&inputs["maximum_iterations"]),
            maximum_exploration_iterations: optional_count(
                &inputs["maximum_exploration_iterations"],
            ),
            maximum_consolidation_iterations: optional_count(
                &inputs["maximum_consolidation_iterations"],
            ),
            number_samples: inputs["number_samples"].as_u64().expect("count") as usize,
            exploration_samples: schedule(&inputs["exploration_samples"]),
            consolidation_samples: schedule(&inputs["consolidation_samples"]),
            growth_rate: inputs["growth_rate"].as_f64().expect("rate"),
            adaptive_growth: inputs["adaptive_growth"].as_bool().expect("flag"),
            minimum_growth_rate: inputs["minimum_growth_rate"].as_f64().expect("rate"),
            maximum_growth_rate: inputs["maximum_growth_rate"].as_f64().expect("rate"),
            ..BoxSsoOptions::default()
        };
        let effective = options.effective_options()?;
        let expected = &case["effective"];
        let name = case["name"].as_str().expect("name");
        assert_eq!(
            effective.maximum_iterations,
            optional_count(&expected["maximum_iterations"]),
            "{name}"
        );
        assert_eq!(
            effective.maximum_exploration_iterations,
            optional_count(&expected["maximum_exploration_iterations"]),
            "{name}"
        );
        assert_eq!(
            effective.maximum_consolidation_iterations,
            optional_count(&expected["maximum_consolidation_iterations"]),
            "{name}"
        );
        assert_eq!(
            effective.exploration_samples,
            schedule(&expected["exploration_samples"]),
            "{name}"
        );
        assert_eq!(
            effective.consolidation_samples,
            schedule(&expected["consolidation_samples"]),
            "{name}"
        );
        assert_eq!(
            effective.number_samples,
            expected["number_samples"].as_u64().expect("count") as usize,
            "{name}"
        );
        assert_eq!(
            effective.growth_rate,
            expected["growth_rate"].as_f64().expect("rate"),
            "{name}"
        );
        assert_eq!(
            serde_json::to_value(effective.effective_options()?).unwrap(),
            serde_json::to_value(&effective).unwrap(),
            "{name}: the rules are idempotent"
        );
    }
    Ok(())
}

/// Box and component results keep the requested options unchanged and the effective options of the request.
/// The options lack `PartialEq`, so the test compares their serialized records exactly.
///
/// Regression: a result replaces the requested options, or holds effective options that differ from
/// `effective_options()` of the request.
#[test]
fn run_records_keep_requested_and_effective_options() -> Result<()> {
    let (domain, seed) = disk_boxes()?;
    let options = BoxSsoOptions {
        maximum_iterations: Some(4),
        number_samples: 8,
        growth_rate: 0.5,
        ..BoxSsoOptions::default()
    };
    let result = optimize_box_seeded(&mut disk, &seed, &domain, &options, 1)?;
    assert_eq!(
        serde_json::to_value(&result.options).unwrap(),
        serde_json::to_value(&options).unwrap()
    );
    assert_eq!(
        serde_json::to_value(&result.effective_options).unwrap(),
        serde_json::to_value(options.effective_options()?).unwrap()
    );
    assert_eq!(result.effective_options.growth_rate, 0.2);
    assert_eq!(
        result.effective_options.maximum_exploration_iterations,
        Some(2)
    );

    let (domain, layout, regions) = disk_components()?;
    let options = ComponentSsoOptions {
        maximum_iterations: Some(4),
        number_samples: 8,
        growth_rate: 0.5,
        ..ComponentSsoOptions::default()
    };
    let result = optimize_components_seeded(&mut disk, &regions, &domain, &layout, &options, 1)?;
    assert_eq!(
        serde_json::to_value(&result.options).unwrap(),
        serde_json::to_value(&options).unwrap()
    );
    assert_eq!(
        serde_json::to_value(&result.effective_options).unwrap(),
        serde_json::to_value(options.effective_options()?).unwrap()
    );
    assert_eq!(result.effective_options.growth_rate, 0.2);
    assert_eq!(
        result.effective_options.maximum_consolidation_iterations,
        Some(2)
    );
    Ok(())
}

/// A disk evaluator that counts its batch calls and reports the count as its snapshot.
struct CountingDisk {
    /// Evaluator calls so far.
    calls: Cell<usize>,
}

impl DesignEvaluator for CountingDisk {
    /// Count the call and evaluate the disk fixture.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        self.calls.set(self.calls.get() + 1);
        disk(samples)
    }

    /// Return the call count at the time of the snapshot.
    fn snapshot(&self) -> Result<Option<EvaluationMetadata>> {
        Ok(Some(EvaluationMetadata::new(self.calls.get())))
    }
}

/// Box and component runs take the evaluator snapshot before their first batch, and a closure gives none.
/// The snapshot of the counting evaluator therefore reads zero calls, while the run evaluates batches.
///
/// Regression: no snapshot reaches the run record, or the run takes it after a batch.
#[test]
fn evaluator_snapshot_is_taken_before_the_first_batch() -> Result<()> {
    let (domain, seed) = disk_boxes()?;
    let options = BoxSsoOptions {
        maximum_iterations: Some(2),
        number_samples: 8,
        ..BoxSsoOptions::default()
    };
    let mut evaluator = CountingDisk {
        calls: Cell::new(0),
    };
    let result = optimize_box_seeded(&mut evaluator, &seed, &domain, &options, 2)?;
    let snapshot = result.evaluator_snapshot.as_ref().expect("snapshot");
    assert_eq!(snapshot.downcast_ref::<usize>(), Some(&0));
    assert_eq!(evaluator.calls.get(), result.evaluation_batches);
    assert!(evaluator.calls.get() > 0);
    let closure = optimize_box_seeded(&mut disk, &seed, &domain, &options, 2)?;
    assert!(closure.evaluator_snapshot.is_none());

    let (domain, layout, regions) = disk_components()?;
    let options = ComponentSsoOptions {
        maximum_iterations: Some(2),
        number_samples: 8,
        ..ComponentSsoOptions::default()
    };
    let mut evaluator = CountingDisk {
        calls: Cell::new(0),
    };
    let result =
        optimize_components_seeded(&mut evaluator, &regions, &domain, &layout, &options, 2)?;
    let snapshot = result.evaluator_snapshot.as_ref().expect("snapshot");
    assert_eq!(snapshot.downcast_ref::<usize>(), Some(&0));
    assert_eq!(evaluator.calls.get(), result.evaluation_batches);
    assert!(evaluator.calls.get() > 0);
    let closure = optimize_components_seeded(&mut disk, &regions, &domain, &layout, &options, 2)?;
    assert!(closure.evaluator_snapshot.is_none());
    Ok(())
}
