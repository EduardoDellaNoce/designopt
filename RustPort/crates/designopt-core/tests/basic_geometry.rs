//! Analytic box and ellipsoid geometry protects normalization and orientation conventions.

use designopt_core::{
    DesignBox, Ellipsoid, box_relative_change, ellipse_2d, ellipsoid_3d, sphere_3d,
};
use ndarray::array;

/// Box unit coordinates retain fixed-coordinate conventions and extreme finite domain changes.
#[test]
fn box_coordinates_and_relative_changes_survive_overflowing_domain_widths() {
    let bounds = DesignBox::new(array![-1e308, 3.0], array![1e308, 3.0]).unwrap();
    let unit = array![[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]];
    let points = bounds.interpolate(unit.view()).unwrap();
    assert_eq!(points, array![[-1e308, 3.0], [0.0, 3.0], [1e308, 3.0]]);
    assert_eq!(
        bounds.unit_coordinates(points.view()).unwrap(),
        array![[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]]
    );
    let (inside, score) = bounds.classify(points.view()).unwrap();
    assert!(inside.iter().all(|label| *label));
    assert_eq!(score, array![0.0, 0.0, 0.0]);
    let start = DesignBox::new(array![0.0, 3.0], array![0.0, 3.0]).unwrap();
    let grown = start.grow(&bounds, 0.1).unwrap();
    assert!((box_relative_change(&start, &grown, &bounds).unwrap() - 0.1).abs() < 1e-15);
}

/// Small representable endpoint changes survive scaled domain widths. Unrepresentable changes do not report exact zero.
#[test]
fn relative_box_change_preserves_strict_tolerance_evidence() {
    let domain = DesignBox::new(array![-1e308], array![1.7e308]).unwrap();
    let first = DesignBox::new(array![8.6e307], array![1.7e308]).unwrap();
    let second = DesignBox::new(array![8.599999999999999e307], array![1.7e308]).unwrap();
    let change = box_relative_change(&first, &second, &domain).unwrap();
    let expected = ((first.lower()[0] - second.lower()[0]) / 1e308) / 2.7;
    assert!(change > 1e-17);
    assert!((change / expected - 1.0).abs() < 1e-14);
    let tiny_first = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let tiny_second = DesignBox::new(array![f64::from_bits(1)], array![1.0]).unwrap();
    assert!(matches!(
        box_relative_change(&tiny_first, &tiny_second, &domain),
        Err(designopt_core::DesignOptError::Numerical(_))
    ));
}

/// Ellipse rotations use local-to-global columns and analytic volumes agree with sphere formulas.
#[test]
fn rotated_ellipsoids_classify_principal_axes_and_compute_measures() {
    let ellipse = ellipse_2d(
        array![1.0, 2.0],
        array![2.0, 1.0],
        std::f64::consts::FRAC_PI_2,
    )
    .unwrap();
    let radius = ellipse
        .normalized_radius_squared(array![[1.0, 2.0], [1.0, 4.0], [3.0, 2.0]].view())
        .unwrap();
    assert!((radius[0]).abs() < 1e-14);
    assert!((radius[1] - 1.0).abs() < 1e-14);
    assert!((radius[2] - 4.0).abs() < 1e-14);
    let quadratic = ellipse.quadratic_form().unwrap();
    assert!((quadratic[(0, 0)] - 1.0).abs() < 1e-14);
    assert!((quadratic[(1, 1)] - 0.25).abs() < 1e-14);
    assert!((ellipse.volume().unwrap() - 2.0 * std::f64::consts::PI).abs() < 1e-13);
    let sphere = sphere_3d(array![0.0, 0.0, 0.0], 2.0).unwrap();
    assert!((sphere.volume().unwrap() - 32.0 * std::f64::consts::PI / 3.0).abs() < 1e-12);
    let rotated =
        ellipsoid_3d(array![0.0, 0.0, 0.0], array![1.0, 2.0, 3.0], 0.2, 0.3, 0.4).unwrap();
    let axis = rotated.rotation().column(2).to_owned() * 3.0;
    assert!(
        (rotated
            .normalized_radius_squared(axis.insert_axis(ndarray::Axis(0)).view())
            .unwrap()[0]
            - 1.0)
            .abs()
            < 1e-12
    );
}

/// Invalid rotations and unrepresentable quadratic forms fail without corrupting radius-based membership.
#[test]
fn ellipsoid_validation_and_matrix_range_failures_are_explicit() {
    assert!(
        Ellipsoid::new(
            array![0.0, 0.0],
            array![1.0, 2.0],
            array![[1.0, 0.1], [0.0, 1.0]]
        )
        .is_err()
    );
    let large = ellipse_2d(array![0.0, 0.0], array![1e200, 1e200], 0.0).unwrap();
    assert!(large.quadratic_form().is_err());
    assert_eq!(
        large
            .normalized_radius_squared(array![[1e200, 0.0]].view())
            .unwrap(),
        array![1.0]
    );
}
/// Relaxed faces use excluded points only when their remaining coordinates project inside the strict box.
#[test]
fn bounding_face_projection_ignores_excluded_points_beyond_other_faces() {
    let points = ndarray::array![
        [0.0, 0.0],
        [1.0, 1.0],
        [-1.0, 0.5],
        [2.0, 0.5],
        [0.5, -2.0],
        [0.5, 3.0],
        [-0.2, 9.0]
    ];
    let labels = ndarray::array![true, true, false, false, false, false, false];
    let (strict, relaxed) =
        designopt_core::bounding_boxes(points.view(), Some(labels.view())).unwrap();
    assert_eq!(strict.lower(), &ndarray::array![0.0, 0.0]);
    assert_eq!(strict.upper(), &ndarray::array![1.0, 1.0]);
    assert_eq!(relaxed.lower(), &ndarray::array![-1.0, -2.0]);
    assert_eq!(relaxed.upper(), &ndarray::array![2.0, 3.0]);
    let (all, relaxed_all) = designopt_core::bounding_boxes(points.view(), None).unwrap();
    assert_eq!(all, relaxed_all);
    assert!(
        designopt_core::bounding_boxes(
            points.view(),
            Some(ndarray::Array1::from_elem(7, false).view())
        )
        .is_err()
    );
}
