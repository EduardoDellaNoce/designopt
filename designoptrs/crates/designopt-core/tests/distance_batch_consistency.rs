//! Batched distances retain bounded numerical accuracy, exact refusals, and public domains.

use designopt_core::parallel::WorkerCount;
use designopt_core::{
    DesignOptError, DistanceMetric, PreparedDistanceMetric, pairwise_distances,
    pairwise_distances_with_workers,
};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis, Slice, array};

/// Sum finite bounded reference terms while retaining low addition bits.
/// Return the compensated sum. These small fixtures do not overflow or underflow.
fn compensated_sum(terms: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut correction = 0.0_f64;
    for term in terms {
        let next = sum + term;
        correction += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    sum + correction
}

/// Calculate independent references for three-coordinate ordinary public matrix fixtures.
/// Return a norm or squared norm. Statistical matrices here are well-conditioned.
/// Compensated sums avoid production's pair lanes, triangular factor products, and hypot reductions.
fn ordinary_reference(
    first: ArrayView1<'_, f64>,
    second: ArrayView1<'_, f64>,
    metric: &DistanceMetric,
) -> f64 {
    if let DistanceMetric::Mahalanobis { inverse_covariance } = metric {
        let difference = &first - &second;
        return compensated_sum((0..first.len()).flat_map(|row| {
            let difference = &difference;
            (0..first.len()).map(move |column| {
                difference[row] * inverse_covariance[(row, column)] * difference[column]
            })
        }))
        .sqrt();
    }
    let mut sum = 0.0_f64;
    let mut correction = 0.0_f64;
    for coordinate in 0..first.len() {
        let mut difference = first[coordinate] - second[coordinate];
        if let DistanceMetric::StandardizedEuclidean { variance } = metric {
            difference /= variance[coordinate].sqrt();
        }
        let term = difference * difference;
        let next = sum + term;
        correction += if sum >= term {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    let squared = sum + correction;
    if matches!(metric, DistanceMetric::SquaredEuclidean) {
        squared
    } else {
        squared.sqrt()
    }
}

/// Compare ordinary public matrix values with explicit metric-specific rounding bounds.
/// New Mahalanobis tolerance applies only to contiguous ordinary fixtures.
/// Other metrics, strides, extreme fixtures, exact zeros, and nonzero status retain scalar bits.
/// If scalar evaluation fails, the row-major batch must return the same error variant and message.
fn check_scalar_agreement(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
    rounding_metric: Option<&DistanceMetric>,
) {
    let rounding_metric = rounding_metric.filter(|specification| {
        matches!(
            specification,
            DistanceMetric::Euclidean
                | DistanceMetric::SquaredEuclidean
                | DistanceMetric::StandardizedEuclidean { .. }
        ) || (first.is_standard_layout() && second.is_standard_layout())
    });
    let mut expected = Vec::new();
    let mut failure = None;
    'rows: for a in first.rows() {
        for b in second.rows() {
            match metric.distance(a, b) {
                Ok(value) => expected.push(value),
                Err(error) => {
                    failure = Some(error);
                    break 'rows;
                }
            }
        }
    }
    let actual = pairwise_distances(first, second, metric);
    if let Some(expected_error) = failure {
        let error = actual.unwrap_err();
        assert_eq!(
            std::mem::discriminant(&error),
            std::mem::discriminant(&expected_error)
        );
        assert_eq!(error.to_string(), expected_error.to_string());
    } else {
        let values = actual.unwrap();
        assert_eq!(values.dim(), (first.nrows(), second.nrows()));
        let unit_roundoff = 2.0_f64.powi(-53);
        let stages = first.ncols().div_ceil(4) as f64 + 24.0;
        let gamma = stages * unit_roundoff / (1.0 - stages * unit_roundoff);
        for (index, (actual, expected)) in values.iter().zip(expected).enumerate() {
            if *actual == 0.0 || expected == 0.0 {
                assert_eq!(actual.to_bits(), expected.to_bits());
            } else if let Some(rounding_metric) = rounding_metric {
                assert!(
                    actual.is_finite() && *actual > 0.0 && expected.is_finite() && expected > 0.0
                );
                let reference = ordinary_reference(
                    first.row(index / second.nrows()),
                    second.row(index % second.nrows()),
                    rounding_metric,
                );
                assert!(reference.is_finite() && reference >= 0.0);
                let budget = match rounding_metric {
                    DistanceMetric::Mahalanobis { .. } => {
                        let stages = (2 * first.ncols() + 32) as f64;
                        128.0 * stages * unit_roundoff / (1.0 - stages * unit_roundoff)
                            * actual.abs().max(reference.abs())
                    }
                    _ => 8.0 * gamma * actual.abs().max(reference.abs()),
                };
                assert!((actual - reference).abs() <= budget);
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}

/// Ordinary public norms permit bounded rounding; all metrics retain exact extreme, refusal, and stride contracts.
#[test]
fn batch_distances_keep_bounded_values_and_exact_extreme_signals_for_finite_views() {
    let tiny = f64::from_bits(1);
    let populations = [
        array![[0.5, -0.25, 0.125]],
        array![
            [0.5, -0.25, 0.125],
            [-0.5, 0.125, 0.25],
            [0.0, 0.5, -0.25],
            [0.125, -0.5, 0.0],
            [-0.25, 0.0, 0.5]
        ],
        array![
            [1.0, -2.0, 0.3],
            [1.0_f64.next_up(), -3.0, 0.125],
            [2.0, 4.0, -0.5]
        ],
        array![
            [1e308, -1e308, f64::MIN_POSITIVE],
            [-1e308, 1e308, -f64::MIN_POSITIVE]
        ],
        array![
            [tiny, 7.0 * tiny, -2.0 * tiny],
            [3.0 * tiny, -5.0 * tiny, 11.0 * tiny]
        ],
        array![
            [f64::MAX.next_down(), f64::MAX, f64::MAX],
            [-f64::MAX, -f64::MAX.next_down(), -f64::MAX]
        ],
    ];
    for metric in [
        DistanceMetric::Euclidean,
        DistanceMetric::SquaredEuclidean,
        DistanceMetric::Manhattan,
        DistanceMetric::Chebyshev,
        DistanceMetric::Minkowski { power: 1.5 },
        DistanceMetric::Cosine,
        DistanceMetric::Correlation,
        DistanceMetric::StandardizedEuclidean {
            variance: array![1.0, 4.0, 9.0],
        },
        DistanceMetric::Mahalanobis {
            inverse_covariance: array![
                [2.0, 0.125, 0.125],
                [0.125, 3.0, 0.125],
                [0.125, 0.125, 4.0]
            ],
        },
    ] {
        let rounded_metric = matches!(
            metric,
            DistanceMetric::Euclidean
                | DistanceMetric::SquaredEuclidean
                | DistanceMetric::StandardizedEuclidean { .. }
                | DistanceMetric::Mahalanobis { .. }
        );
        let reference_metric = metric.clone();
        let prepared = PreparedDistanceMetric::new(metric, 3).unwrap();
        for (population, points) in populations.iter().enumerate() {
            let rounding_metric = (rounded_metric && population < 3).then_some(&reference_metric);
            check_scalar_agreement(points.view(), points.view(), &prepared, rounding_metric);
            let reversed = points.slice_axis(Axis(1), Slice::new(0, None, -1));
            check_scalar_agreement(reversed, reversed, &prepared, rounding_metric);
            let transposed_storage = points.t().to_owned();
            check_scalar_agreement(
                transposed_storage.t(),
                transposed_storage.t(),
                &prepared,
                rounding_metric,
            );
        }
    }
}

/// Empty pair matrices keep their shape and skip undefined angular rows, while rejecting nonfinite coordinates.
#[test]
fn empty_cross_products_retain_validation_and_angular_domains() {
    let empty = Array2::zeros((0, 3));
    let zero = array![[0.0, -0.0, 0.0]];
    let invalid = array![[0.0, f64::NAN, 0.0]];
    for metric in [DistanceMetric::Cosine, DistanceMetric::Correlation] {
        let prepared = PreparedDistanceMetric::new(metric, 3).unwrap();
        assert_eq!(
            pairwise_distances(empty.view(), zero.view(), &prepared)
                .unwrap()
                .dim(),
            (0, 1)
        );
        assert_eq!(
            pairwise_distances(zero.view(), empty.view(), &prepared)
                .unwrap()
                .dim(),
            (1, 0)
        );
        assert!(matches!(
            pairwise_distances(empty.view(), invalid.view(), &prepared),
            Err(DesignOptError::InvalidInput(_))
        ));
        assert!(matches!(
            pairwise_distances(zero.view(), zero.view(), &prepared),
            Err(DesignOptError::Numerical(_))
        ));
    }
}

/// Undefined rows and zero-width inputs keep scalar error precedence, including signed-zero reductions.
#[test]
fn angular_errors_follow_the_original_pair_order() {
    for metric in [DistanceMetric::Cosine, DistanceMetric::Correlation] {
        let prepared = PreparedDistanceMetric::new(metric, 3).unwrap();
        let first = array![[1.0, 2.0, 4.0], [0.0, 0.0, 0.0]];
        let second = array![[2.0, 3.0, 5.0], [1e308, 1e308, 1e308]];
        check_scalar_agreement(first.view(), second.view(), &prepared, None);
        check_scalar_agreement(second.view(), first.view(), &prepared, None);
    }
    for metric in [
        DistanceMetric::Manhattan,
        DistanceMetric::Cosine,
        DistanceMetric::Correlation,
    ] {
        let prepared = PreparedDistanceMetric::new(metric, 0).unwrap();
        let points = Array2::zeros((2, 0));
        check_scalar_agreement(points.view(), points.view(), &prepared, None);
    }
}

/// Norm batches report the first pair's final failure before later pair failures.
#[test]
fn norm_batches_retain_first_pair_failure() {
    let tiny = f64::from_bits(1);
    let first = array![[0.0, 0.0]];
    for second in [
        array![[tiny, 0.0], [f64::MAX, f64::MAX], [1.0, 2.0], [3.0, 4.0]],
        array![[f64::MAX, f64::MAX], [tiny, 0.0], [1.0, 2.0], [3.0, 4.0]],
    ] {
        let metric = PreparedDistanceMetric::new(DistanceMetric::SquaredEuclidean, 2).unwrap();
        check_scalar_agreement(first.view(), second.view(), &metric, None);
    }
}

/// Return a deterministic bounded matrix whose rows are neither zero nor constant.
fn spread_points(rows: usize, columns: usize, offset: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, columns), |(row, column)| {
        ((row * 7 + column * 13 + offset) % 17) as f64 / 17.0 - 0.4 + 0.01 * column as f64
    })
}

/// Return the bit patterns of a matrix, so that signed zeros also compare.
fn matrix_bits(matrix: &Array2<f64>) -> Vec<u64> {
    matrix.iter().map(|value| value.to_bits()).collect()
}

/// Filling output rows on three threads keeps every distance bit and the first row-major error.
///
/// Regression: a parallel row fill that writes a block into the wrong rows, shares a scratch
/// buffer between threads, or reports the error of a later row than the serial fill does.
#[test]
fn threaded_row_blocks_keep_every_distance_bit_and_the_first_error() {
    let threads = WorkerCount::new(3).unwrap();
    let inverse_covariance = Array2::from_shape_fn(
        (6, 6),
        |(row, column)| {
            if row == column { 2.0 } else { 0.1 }
        },
    );
    let metrics = [
        DistanceMetric::Euclidean,
        DistanceMetric::SquaredEuclidean,
        DistanceMetric::StandardizedEuclidean {
            variance: array![0.5, 1.0, 2.0, 0.25, 4.0, 1.5],
        },
        DistanceMetric::Manhattan,
        DistanceMetric::Chebyshev,
        DistanceMetric::Minkowski { power: 3.0 },
        DistanceMetric::Cosine,
        DistanceMetric::Correlation,
        DistanceMetric::Mahalanobis { inverse_covariance },
    ];
    // Bounded inputs use the fast kernels. Scaled inputs leave their certified domains and use the
    // guarded and stable kernels. Each case has enough work for several row blocks.
    let first = spread_points(600, 6, 0);
    let second = spread_points(300, 6, 5);
    for scale in [1.0, 1e-100] {
        let first = &first * scale;
        let second = &second * scale;
        for metric in &metrics {
            let prepared = PreparedDistanceMetric::new(metric.clone(), 6).unwrap();
            let serial = pairwise_distances(first.view(), second.view(), &prepared).unwrap();
            let parallel =
                pairwise_distances_with_workers(first.view(), second.view(), &prepared, threads)
                    .unwrap();
            assert_eq!(
                matrix_bits(&serial),
                matrix_bits(&parallel),
                "{metric:?}, {scale}"
            );
        }
    }
    // More than 1024 coordinates use the stable interleaved norm kernel.
    let wide_first = spread_points(70, 1100, 1);
    let wide_second = spread_points(60, 1100, 2);
    let prepared = PreparedDistanceMetric::new(DistanceMetric::Euclidean, 1100).unwrap();
    let serial = pairwise_distances(wide_first.view(), wide_second.view(), &prepared).unwrap();
    let parallel =
        pairwise_distances_with_workers(wide_first.view(), wide_second.view(), &prepared, threads)
            .unwrap();
    assert_eq!(matrix_bits(&serial), matrix_bits(&parallel));
    // Row 100 has an unrepresentable coordinate difference with second row 1. Row 200, in a later
    // row block, has an unrepresentable norm with second row 0. The serial fill reports row 100.
    let prepared = PreparedDistanceMetric::new(DistanceMetric::Euclidean, 6).unwrap();
    let mut failing_first = first.clone();
    let mut failing_second = second.clone();
    failing_second[[1, 0]] = -1e308;
    failing_first.row_mut(200).fill(1e308);
    for (marked, message) in [
        (true, "coordinate difference"),
        (false, "finite nonnegative"),
    ] {
        let mut failing_first = failing_first.clone();
        if marked {
            failing_first[[100, 0]] = 1e308;
        }
        let serial =
            pairwise_distances(failing_first.view(), failing_second.view(), &prepared).unwrap_err();
        assert!(serial.to_string().contains(message), "{serial}");
        assert_eq!(
            pairwise_distances_with_workers(
                failing_first.view(),
                failing_second.view(),
                &prepared,
                threads
            )
            .unwrap_err(),
            serial
        );
    }
}

/// The largest accepted worker count gives the one-worker distances on a one-row output and on an
/// output that is large enough for several row blocks.
///
/// Regression: the block sizing multiplied the worker count by four before it bounded the count by
/// the rows. A very large count then overflowed, which panicked in a debug build and divided by zero
/// in a release build, even for a single pair.
#[test]
fn an_oversized_worker_count_gives_the_one_worker_distances() {
    let oversized = WorkerCount::new(usize::MAX).unwrap();
    let prepared = PreparedDistanceMetric::new(DistanceMetric::Euclidean, 6).unwrap();
    for (first, second) in [
        (spread_points(1, 6, 0), spread_points(1, 6, 5)),
        (spread_points(600, 6, 0), spread_points(300, 6, 5)),
    ] {
        let serial = pairwise_distances(first.view(), second.view(), &prepared).unwrap();
        let parallel =
            pairwise_distances_with_workers(first.view(), second.view(), &prepared, oversized)
                .unwrap();
        assert_eq!(matrix_bits(&serial), matrix_bits(&parallel));
    }
}
