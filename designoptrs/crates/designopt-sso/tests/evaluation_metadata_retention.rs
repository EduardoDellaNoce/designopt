//! Protect the retention of evaluator metadata in box and component iteration records.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, EvaluationMetadata, Result};
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, initialize_component_regions,
    optimize_components_seeded,
};
use designopt_sso::{BoxSsoOptions, optimize_box_seeded};
use ndarray::{Array2, ArrayView2, Axis, array};

/// Return a disk evaluator that attaches its zero-based batch number as metadata.
fn numbered_disk() -> impl FnMut(ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let mut batch = 0_usize;
    move |samples: ArrayView2<'_, f64>| {
        let deficits = samples.map_axis(Axis(1), |row| row.dot(&row) - 0.5);
        let evaluation = DesignEvaluation::new(
            deficits.insert_axis(Axis(1)),
            Array2::zeros((samples.nrows(), 0)),
        )?
        .with_metadata(Some(EvaluationMetadata::new(batch)));
        batch += 1;
        Ok(evaluation)
    }
}

/// Return the batch numbers that the records hold, with `None` for a record without metadata.
fn numbers<'a>(
    metadata: impl Iterator<Item = Option<&'a EvaluationMetadata>>,
) -> Vec<Option<usize>> {
    metadata
        .map(|value| value.and_then(|value| value.downcast_ref::<usize>().copied()))
        .collect()
}

/// Box records hold the metadata of their batch with `save_evaluation_metadata` or `save_evaluation`, else `None`.
///
/// Regression: Rust box records drop the evaluator metadata that DesignOptPy keeps.
#[test]
fn box_records_keep_the_batch_metadata_under_the_shared_switch() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let initial = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let run = |save_evaluation_metadata: bool, save_evaluation: bool| {
        let options = BoxSsoOptions {
            number_samples: 10,
            maximum_exploration_iterations: Some(2),
            maximum_consolidation_iterations: Some(1),
            save_evaluation_metadata,
            save_evaluation,
            ..BoxSsoOptions::default()
        };
        optimize_box_seeded(&mut numbered_disk(), &initial, &domain, &options, 3)
    };
    let saved = run(true, false)?;
    let expected: Vec<Option<usize>> = (0..saved.iterations.len()).map(Some).collect();
    assert_eq!(expected.len(), 3);
    let held = numbers(
        saved
            .iterations
            .iter()
            .map(|r| r.evaluation_metadata.as_ref()),
    );
    assert_eq!(held, expected);
    let off = run(false, false)?;
    assert!(
        off.iterations
            .iter()
            .all(|r| r.evaluation_metadata.is_none())
    );
    let evaluations = run(false, true)?;
    let held = numbers(
        evaluations
            .iterations
            .iter()
            .map(|r| r.evaluation_metadata.as_ref()),
    );
    assert_eq!(held, expected);
    for record in &evaluations.iterations {
        let retained = record.evaluation.as_ref().expect("evaluation").metadata();
        assert!(
            retained
                .expect("metadata")
                .ptr_eq(record.evaluation_metadata.as_ref().expect("metadata"))
        );
    }
    Ok(())
}

/// Component records hold the metadata of their batch with `save_evaluation_metadata`, else `None`.
///
/// Regression: Rust component records drop the evaluator metadata that DesignOptPy keeps.
#[test]
fn component_records_keep_the_batch_metadata_under_the_shared_switch() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let seed = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let regions = initialize_component_regions(
        &seed,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    let run = |save_evaluation_metadata: bool| {
        let options = ComponentSsoOptions {
            number_samples: 10,
            maximum_exploration_iterations: Some(2),
            maximum_consolidation_iterations: Some(1),
            save_evaluation_metadata,
            ..ComponentSsoOptions::default()
        };
        optimize_components_seeded(
            &mut numbered_disk(),
            &regions,
            &domain,
            &layout,
            &options,
            3,
        )
    };
    let saved = run(true)?;
    assert_eq!(saved.iterations.len(), saved.evaluation_batches);
    let expected: Vec<Option<usize>> = (0..saved.iterations.len()).map(Some).collect();
    let held = numbers(
        saved
            .iterations
            .iter()
            .map(|r| r.evaluation_metadata.as_ref()),
    );
    assert_eq!(held, expected);
    let off = run(false)?;
    assert!(
        off.iterations
            .iter()
            .all(|r| r.evaluation_metadata.is_none())
    );
    Ok(())
}
