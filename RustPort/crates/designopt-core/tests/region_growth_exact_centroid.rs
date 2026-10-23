//! Exact independent reproducer for a stationary positive centroid.
use designopt_core::{DesignBox, grow_positive_label_region};
use ndarray::{Array1, array};

/// A finite dyadic population with an exact sampled mean must not grow its centroid row.
#[test]
fn exact_sampled_centroid_does_not_create_a_growth_point() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let samples = array![[0.0], [0.0], [0.0625], [0.6875], [0.1875]];
    let result = grow_positive_label_region(
        samples.view(),
        array![true, true, true, true, true].view(),
        &bounds,
        0.125,
        &Default::default(),
    )
    .unwrap();
    println!(
        "center={:?}; outward={:?}; inward={:?}; samples={:?}; labels={:?}; distances={}",
        result.positive_centroid,
        result.outward_steps,
        result.inward_steps,
        result.samples,
        result.labels,
        result.distance_evaluations
    );
    assert_eq!(
        result.samples,
        array![
            [0.0],
            [0.0625],
            [0.125],
            [0.1875],
            [0.5625],
            [0.6875],
            [0.8125]
        ],
        "an exact stationary centroid must not create [0.3125]"
    );
    assert_eq!(result.outward_steps[4], 0.0);
    assert_eq!(result.inward_steps[4], 0.0);
    assert_eq!(result.positive_centroid, array![0.1875]);
    assert_eq!(result.labels, Array1::from_elem(7, true));
    assert_eq!(result.distance_evaluations, 35);
}

/// Dyadic translation, scaling, and row permutation preserve exact stationary centroid points.
#[test]
fn exact_asymmetric_centroid_remains_stationary_after_scaling_and_reordering() {
    let bounds = DesignBox::new(array![0.0, 7.0], array![1.0, 7.0]).unwrap();
    for (shift, scale) in [(0.0, 1.0), (0.125, 0.5), (0.5, 0.5)] {
        let values = [0.0, 0.0, 0.0625, 0.6875, 0.1875];
        let center = shift + scale * 0.1875;
        for rotation in 0..values.len() {
            let points = ndarray::Array2::from_shape_fn((5, 2), |(row, column)| {
                if column == 0 {
                    shift + scale * values[(row + rotation) % values.len()]
                } else {
                    7.0
                }
            });
            let result = grow_positive_label_region(
                points.view(),
                Array1::from_elem(5, true).view(),
                &bounds,
                0.125,
                &Default::default(),
            )
            .unwrap();
            let stationary = (4 + values.len() - rotation) % values.len();
            assert_eq!(result.positive_centroid, array![center, 0.0]);
            assert_eq!(result.outward_steps[stationary], 0.0);
            assert_eq!(result.inward_steps[stationary], 0.0);
            assert!(result.samples.column(1).iter().all(|value| *value == 7.0));
        }
    }
}

/// Exact sums distinguish an actual centroid from a mean displaced by one normal or subnormal input step.
#[test]
fn tiny_real_changes_to_an_asymmetric_population_keep_nonzero_growth_directions() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for points in [
        array![[0.0], [0.0], [0.0625], [0.6875], [0.1875_f64.next_up()]],
        array![[f64::from_bits(1)], [0.0], [0.0625], [0.6875], [0.1875]],
    ] {
        let result = grow_positive_label_region(
            points.view(),
            Array1::from_elem(5, true).view(),
            &bounds,
            0.125,
            &Default::default(),
        )
        .unwrap();
        // The rounded mean still equals 3/16. Its exact numerator is nonzero.
        assert_eq!(result.positive_centroid, array![0.1875]);
        assert_eq!(result.outward_steps[4], 0.125);
        assert_eq!(result.inward_steps[4], 0.125);
        assert!(
            result
                .samples
                .column(0)
                .iter()
                .any(|value| *value >= 0.3125)
        );
    }
}
