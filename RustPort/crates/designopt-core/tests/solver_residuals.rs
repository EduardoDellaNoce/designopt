//! Solver placeholders preserve signed inequalities while raw deficits remain available for engineering checks.

use designopt_core::{DesignOptError, finite_solver_residuals};
use ndarray::{Array2, array};

/// Infinite placeholders are finite after weighting; invalid empty-group scalars and lost nonzero products remain errors.
#[test]
fn finite_solver_data_keeps_raw_deficits_and_validates_all_weighted_products() {
    let deficits = array![[f64::NEG_INFINITY, f64::INFINITY], [-2.0, 0.5]];
    let weights = array![2.0, 3.0];
    assert_eq!(
        finite_solver_residuals(deficits.view(), Some(weights.view())).unwrap(),
        array![[-2.0, 3.0], [-4.0, 1.5]]
    );
    assert_eq!(deficits[(0, 0)], f64::NEG_INFINITY);
    assert_eq!(deficits[(0, 1)], f64::INFINITY);
    assert_eq!(
        finite_solver_residuals(Array2::zeros((0, 2)).view(), None)
            .unwrap()
            .dim(),
        (0, 2)
    );
    assert_eq!(
        finite_solver_residuals(Array2::zeros((3, 0)).view(), None)
            .unwrap()
            .dim(),
        (3, 0)
    );
    assert!(matches!(
        finite_solver_residuals(Array2::zeros((3, 0)).view(), Some(array![0.0].view())),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert!(matches!(
        finite_solver_residuals(array![[f64::MAX]].view(), Some(array![2.0].view())),
        Err(DesignOptError::Numerical(_))
    ));
    assert!(matches!(
        finite_solver_residuals(
            array![[f64::from_bits(1)]].view(),
            Some(array![0.25].view())
        ),
        Err(DesignOptError::Numerical(_))
    ));
}
