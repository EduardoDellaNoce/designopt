//! Point domains retain outward infinities without passing infinite designs to objectives.

use designopt_core::DesignBox;
use designopt_point::PointBounds;
use ndarray::array;

/// Unbounded faces and fixed coordinates keep finite designs and refuse infinite ones.
#[test]
fn unbounded_faces_and_fixed_coordinates_preserve_finite_designs() {
    let bounds = PointBounds::new(array![f64::NEG_INFINITY, 2.0], array![3.0, 2.0]).unwrap();
    assert!(bounds.contains(array![-1e200, 2.0].view()));
    assert!(!bounds.contains(array![f64::NEG_INFINITY, 2.0].view()));
    assert_eq!(
        bounds.clip(array![f64::INFINITY, -5.0].view()).unwrap(),
        array![3.0, 2.0]
    );
    assert!(bounds.clip(array![f64::NEG_INFINITY, 2.0].view()).is_err());
    assert!(bounds.finite_box().is_err());
    assert_eq!(
        bounds
            .maximum_step(array![1.0, 2.0].view(), array![2.0, 0.0].view())
            .unwrap(),
        1.0
    );
    assert_eq!(
        bounds
            .maximum_step(array![1.0, 2.0].view(), array![-2.0, 0.0].view())
            .unwrap(),
        f64::INFINITY
    );
}

/// A finite design box keeps its domain when it converts to point bounds.
#[test]
fn finite_boxes_keep_their_domain_when_converted_to_point_bounds() {
    let finite = DesignBox::new(array![-2.0, 1.0], array![4.0, 1.0]).unwrap();
    let bounds = PointBounds::from(&finite);
    assert_eq!(bounds.finite_box().unwrap().as_array(), finite.as_array());
    assert_eq!(
        bounds
            .maximum_step(array![0.0, 1.0].view(), array![-2.0, 0.0].view())
            .unwrap(),
        1.0
    );
    assert!(PointBounds::new(array![f64::INFINITY], array![f64::INFINITY]).is_err());
    assert!(PointBounds::new(array![f64::NEG_INFINITY], array![f64::NEG_INFINITY]).is_err());
    assert!(PointBounds::new(array![f64::NAN], array![1.0]).is_err());
}
