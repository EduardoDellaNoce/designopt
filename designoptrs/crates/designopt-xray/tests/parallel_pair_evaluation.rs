//! Check that the model work of projection pairs on several threads changes no output.
//! The results, records, progress counts, and first errors must equal those of one worker.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_xray::{
    BuiltinProjectionSampler, JobControl, MarkerCriterion, MeasuresEvaluator, ProjectionResult,
    ProjectionView, Result, XRayConfig, XRayDomain, XRayError, XRayEvaluation, XRayEvaluator,
    compute_projections_in_parallel, demo,
};
use ndarray::ArrayView2;

/// The model of one run: the demo measures, or a model that stops at the first batch with a third
/// coordinate outside the box, with an error or with a panic. Only the pairs that show the third
/// coordinate draw such rows, so the second drawn pair stops.
#[derive(Clone, Copy)]
enum Fixture {
    Measures,
    Fails,
    Panics,
}

/// Evaluate the demo measures, and reject every batch with a third coordinate outside the box.
fn measures_inside_third_box(
    samples: ArrayView2<'_, f64>,
    config: &XRayConfig,
) -> Result<XRayEvaluation> {
    if samples.column(2).iter().any(|value| value.abs() > 0.3) {
        return Err(XRayError::InvalidInput(
            "fixture model rejects a third coordinate outside the box".into(),
        ));
    }
    MeasuresEvaluator {
        evaluator: demo::measures,
    }
    .evaluate(samples, config)
}

/// Evaluate the demo measures, and panic for a batch with a third coordinate outside the box.
fn measures_or_panic(samples: ArrayView2<'_, f64>, config: &XRayConfig) -> Result<XRayEvaluation> {
    assert!(
        samples.column(2).iter().all(|value| value.abs() <= 0.3),
        "fixture model panics for a third coordinate outside the box"
    );
    MeasuresEvaluator {
        evaluator: demo::measures,
    }
    .evaluate(samples, config)
}

/// Return one new model instance of `fixture`.
fn model(fixture: Fixture) -> Box<dyn XRayEvaluator + Send> {
    match fixture {
        Fixture::Measures => Box::new(MeasuresEvaluator {
            evaluator: demo::measures,
        }),
        Fixture::Fails => Box::new(measures_inside_third_box),
        Fixture::Panics => Box::new(measures_or_panic),
    }
}

/// Compute the projections of `domain` with `workers` threads and the model of `fixture`.
/// Output: the result as JSON without its elapsed time, or the error text (`panic` for a panic),
/// and the final progress counts: evaluated rows, completed pairs, sampler calls, and returned
/// sampler rows.
fn run(
    domain: &XRayDomain,
    workers: usize,
    fixture: Fixture,
) -> (std::result::Result<serde_json::Value, String>, [usize; 4]) {
    let control = JobControl::new(30.0).unwrap();
    let mut first = model(fixture);
    let more = || Ok(model(fixture));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compute_projections_in_parallel(
            domain,
            first.as_mut(),
            &more,
            &mut BuiltinProjectionSampler,
            11,
            &control,
            WorkerCount::new(workers).unwrap(),
        )
    }));
    let result = match result {
        Ok(result) => result
            .map(|result: ProjectionResult| {
                let mut value = serde_json::to_value(result).unwrap();
                value.as_object_mut().unwrap().remove("elapsed_seconds");
                value
            })
            .map_err(|error| error.to_string()),
        Err(_) => Err("panic".into()),
    };
    let progress = control.progress().unwrap();
    let counts = [
        progress.evaluated_rows,
        progress.completed_pairs,
        progress.sampling.calls,
        progress.sampling.returned_rows,
    ];
    (result, counts)
}

/// Three workers give the samples, labels, records, counts, and first error of one worker.
///
/// The fixture has six matrix pairs: three drawn pairs of three batches each, and three pairs that
/// reuse them. This protects the pair-order reduction of `compute_projections_in_parallel`: joining
/// pairs in finishing order, drawing the samples in another order, or counting the work of pairs
/// after the first failure or panic changes an output here. The Random marker criterion must give
/// an input error with more than one worker, because its markers share the sample stream.
#[test]
fn three_workers_give_the_results_counts_and_first_error_of_one_worker() {
    let mut config = demo::configuration().unwrap();
    config.projection_view = ProjectionView::Matrix;
    config.samples_per_pair = 40;
    config.batch_size = 16;
    let domain = XRayDomain::new(config.clone()).unwrap();
    let (serial, serial_counts) = run(&domain, 1, Fixture::Measures);
    let (parallel, parallel_counts) = run(&domain, 3, Fixture::Measures);
    assert!(serial.is_ok());
    assert_eq!(serial, parallel);
    assert_eq!(serial_counts, [120, 6, 3, 120]);
    assert_eq!(parallel_counts, serial_counts);

    // The second drawn pair stops at its first batch: the first pair and one sampler call more count.
    for (fixture, message) in [
        (
            Fixture::Fails,
            "invalid X-Ray input: fixture model rejects a third coordinate outside the box",
        ),
        (Fixture::Panics, "panic"),
    ] {
        let (serial, serial_counts) = run(&domain, 1, fixture);
        let (parallel, parallel_counts) = run(&domain, 3, fixture);
        assert_eq!(serial, Err(message.into()));
        assert_eq!(parallel, serial);
        assert_eq!(serial_counts, [40, 1, 2, 80]);
        assert_eq!(parallel_counts, serial_counts);
    }

    config.marker_criterion = MarkerCriterion::Random;
    let random = XRayDomain::new(config).unwrap();
    assert!(run(&random, 1, Fixture::Measures).0.is_ok());
    let (error, counts) = run(&random, 3, Fixture::Measures);
    assert!(
        error
            .unwrap_err()
            .contains("needs the worst marker criterion")
    );
    assert_eq!(counts, [0, 0, 0, 0]);
}
