//! Region-filtered complete proposal batches retain accepted order and truthful work limits.

use designopt_core::{
    BoxRegionSamplingOptions, BoxSamplingMethod, DesignBox, DesignOptError, LatinHypercubeOptions,
    sample_box_region,
};
use ndarray::{Array1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Rejection preserves accepted order, and every Latin batch retains its original full target size.
#[test]
fn latin_region_batches_keep_full_counts_and_separate_candidate_evidence() {
    let bounds = DesignBox::new(array![0.0, 7.0], array![1.0, 7.0]).unwrap();
    let method = BoxSamplingMethod::LatinHypercube(LatinHypercubeOptions {
        scramble: false,
        retain_history: true,
        ..Default::default()
    });
    let mut rng = ChaCha8Rng::seed_from_u64(18);
    let mut calls = 0;
    let mut criterion = |points: ArrayView2<'_, f64>| {
        assert_eq!(points.dim(), (4, 2));
        calls += 1;
        Ok(if calls == 1 {
            array![true, true, true, false]
        } else {
            Array1::from_elem(4, true)
        })
    };
    let result = sample_box_region(
        &bounds,
        4,
        &mut rng,
        Some(&mut criterion),
        &method,
        &BoxRegionSamplingOptions {
            max_iterations: 3,
            retain_history: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(calls, 2);
    assert_eq!(result.sampling.samples.nrows(), 4);
    assert_eq!((result.sampling.proposals, result.sampling.batches), (8, 2));
    let history = result.sampling.history.unwrap();
    for (row, source) in [0, 1, 2, 4].into_iter().enumerate() {
        assert_eq!(
            result.sampling.samples.row(row),
            history.proposals.row(source)
        );
    }
    let batches = result.latin_batches.unwrap();
    assert_eq!(batches.len(), 2);
    for batch in batches {
        let mut coordinates = batch.samples.column(0).to_vec();
        coordinates.sort_by(f64::total_cmp);
        assert_eq!(coordinates, vec![0.125, 0.375, 0.625, 0.875]);
        assert!(batch.samples.column(1).iter().all(|value| *value == 7.0));
        assert_eq!(batch.history.unwrap().len(), 1);
    }
}

/// Empty targets use no randomness, exhausted limits raise errors without a partial sample, and callback failures retain their category.
#[test]
fn box_region_budgets_and_empty_targets_preserve_truthful_signals() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(39);
    let mut unchanged = rng.clone();
    let mut forbidden =
        |_: ArrayView2<'_, f64>| Err(DesignOptError::Evaluation("unexpected call".into()));
    let empty = sample_box_region(
        &bounds,
        0,
        &mut rng,
        Some(&mut forbidden),
        &BoxSamplingMethod::Uniform,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(empty.sampling.samples.dim(), (0, 1));
    assert_eq!(rng.next_u64(), unchanged.next_u64());
    let mut reject = |points: ArrayView2<'_, f64>| Ok(Array1::from_elem(points.nrows(), false));
    let exhausted = sample_box_region(
        &bounds,
        3,
        &mut rng,
        Some(&mut reject),
        &BoxSamplingMethod::Uniform,
        &BoxRegionSamplingOptions {
            max_iterations: 2,
            ..Default::default()
        },
    );
    assert!(
        matches!(exhausted, Err(DesignOptError::Numerical(message)) if message.starts_with("maximum iterations reached"))
    );
    let capped = sample_box_region(
        &bounds,
        3,
        &mut rng,
        Some(&mut reject),
        &BoxSamplingMethod::Uniform,
        &BoxRegionSamplingOptions {
            max_proposals: Some(4),
            ..Default::default()
        },
    );
    assert!(
        matches!(capped, Err(DesignOptError::Numerical(message)) if message.starts_with("proposal limit reached"))
    );
    let mut failed =
        |_: ArrayView2<'_, f64>| Err(DesignOptError::Numerical("callback detail".into()));
    assert!(
        matches!(sample_box_region(&bounds, 1, &mut rng, Some(&mut failed), &BoxSamplingMethod::Uniform, &Default::default()), Err(DesignOptError::Numerical(detail)) if detail == "callback detail")
    );
    assert!(matches!(
        sample_box_region(
            &bounds,
            0,
            &mut rng,
            None,
            &BoxSamplingMethod::LatinHypercube(LatinHypercubeOptions {
                iterations: 0,
                ..Default::default()
            }),
            &Default::default()
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Protects the `adaptive_batch_size` contract: need-sized uniform batches return the samples of the default rule with
/// fewer criterion rows, the generator advances less, and a Latin method rejects the option.
///
/// About 90 percent of the box passes the criterion. The default labels a second full batch of 1000 rows to find the
/// last missing rows. The option sizes that batch by the missing rows. Both rules keep the first accepted rows of one
/// uniform proposal stream, so the samples are equal.
#[test]
fn need_sized_uniform_batches_keep_the_samples_with_fewer_proposals() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let draw = |adaptive_batch_size: bool| {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let mut criterion = |points: ArrayView2<'_, f64>| {
            Ok(Array1::from_shape_fn(points.nrows(), |i| {
                points[[i, 0]] + points[[i, 1]] <= 1.55
            }))
        };
        let options = BoxRegionSamplingOptions {
            adaptive_batch_size,
            ..Default::default()
        };
        let result = sample_box_region(
            &bounds,
            1000,
            &mut rng,
            Some(&mut criterion),
            &BoxSamplingMethod::Uniform,
            &options,
        )
        .unwrap();
        (result.sampling, rng.next_u64())
    };
    let (default, default_next) = draw(false);
    let (adaptive, adaptive_next) = draw(true);
    assert_eq!(default.samples, adaptive.samples);
    assert_eq!(default.proposals, 2000);
    assert!(adaptive.proposals < 1500, "{}", adaptive.proposals);
    assert_ne!(default_next, adaptive_next);
    let latin = sample_box_region(
        &bounds,
        4,
        &mut ChaCha8Rng::seed_from_u64(3),
        None,
        &BoxSamplingMethod::LatinHypercube(LatinHypercubeOptions::default()),
        &BoxRegionSamplingOptions {
            adaptive_batch_size: true,
            ..Default::default()
        },
    );
    assert!(matches!(latin, Err(DesignOptError::InvalidInput(_))));
}
