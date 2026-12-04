//! Behavioral contracts used by the point and solution-space solver crates.

use designopt_core::{DesignBox, DesignEvaluation, DesignEvaluator, sample_box, score_deficits};
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Box boundaries include faces and fixed coordinates, and random draws stay finite.
#[test]
fn box_boundaries_fixed_coordinates_and_extreme_sampling() {
    let bounds = DesignBox::new(array![-1e308, 2.0], array![1e308, 2.0]).unwrap();
    assert_eq!(bounds.dimension(), 2);
    assert_eq!(bounds.volume(), 0.0);
    assert_eq!(
        bounds
            .contains(array![[-1e308, 2.0], [1e308, 2.0], [0.0, 3.0]].view())
            .unwrap(),
        array![true, true, false]
    );
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let samples = sample_box(&bounds, 100, &mut rng).unwrap();
    assert!(samples.iter().all(|x| x.is_finite()));
    assert!(bounds.contains(samples.view()).unwrap().iter().all(|x| *x));
    assert_eq!(sample_box(&bounds, 0, &mut rng).unwrap().dim(), (0, 2));
    assert!(sample_box(&bounds, usize::MAX, &mut rng).is_err());
    assert_eq!(bounds.grow(&bounds, 0.0).unwrap(), bounds);
    let domain = DesignBox::new(array![0.0, 0.0], array![10.0, 20.0]).unwrap();
    let candidate = DesignBox::new(array![4.0, 8.0], array![6.0, 12.0]).unwrap();
    let grown = candidate.grow(&domain, 0.1).unwrap();
    assert_eq!(grown.lower(), &array![3.0, 6.0]);
    assert_eq!(grown.upper(), &array![7.0, 14.0]);
    assert!(DesignBox::new(array![2.0], array![1.0]).is_err());
    assert!(bounds.contains(Array2::zeros((1, 1)).view()).is_err());
}

/// Deficit labels retain inactive limits, rejection, zero boundaries, and extreme scales.
#[test]
fn scores_preserve_labels_and_infinite_requirement_signals() {
    let deficits = array![
        [-2.0, -8.0, f64::NEG_INFINITY],
        [0.0, -4.0, -1.0],
        [3e200, 4e200, -2.0],
        [f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
        [f64::INFINITY, -1.0, -2.0]
    ];
    let (labels, scores) = score_deficits(deficits.view(), None).unwrap();
    assert_eq!(labels, array![true, true, false, true, false]);
    assert!((scores[0] + 4.0).abs() < 1e-12);
    assert_eq!(scores[1], 0.0);
    assert!((scores[2] / 5e200 - 1.0).abs() < 1e-14);
    assert_eq!(scores[3], -1.0);
    assert_eq!(scores[4], f64::INFINITY);
    for weight in [1e-200, 1.0, 1e308] {
        let (_, result) = score_deficits(
            array![[-4.0, -4.0]].view(),
            Some(array![weight, weight].view()),
        )
        .unwrap();
        assert!((result[0] + 4.0).abs() < 1e-12);
    }
    let (labels, scores) = score_deficits(Array2::zeros((2, 0)).view(), None).unwrap();
    assert_eq!(labels, array![true, true]);
    assert_eq!(scores, array![-1.0, -1.0]);
    assert!(score_deficits(array![[f64::MAX, f64::MAX]].view(), None).is_err());
    assert!(score_deficits(array![[f64::NAN]].view(), None).is_err());
}

/// Mutable closures retain model diagnostics and accept empty requirement groups.
#[test]
fn mutable_evaluator_preserves_rows_and_validates_deficits() {
    let mut calls = 0;
    let mut evaluator = |samples: ArrayView2<'_, f64>| {
        calls += 1;
        DesignEvaluation::new(samples.to_owned(), Array2::zeros((samples.nrows(), 0)))
    };
    let result = evaluator.evaluate(array![[1.0], [-2.0]].view()).unwrap();
    assert_eq!(result.n_samples(), 2);
    assert_eq!(result.performance_deficit(), &array![[1.0], [-2.0]]);
    assert_eq!(result.physical_feasibility_deficit().ncols(), 0);
    assert_eq!(calls, 1);
    assert!(DesignEvaluation::new(array![[f64::NAN]], Array2::zeros((1, 0))).is_err());
    assert!(DesignEvaluation::new(Array2::zeros((2, 0)), Array2::zeros((1, 0))).is_err());
}
