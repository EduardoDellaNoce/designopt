//! Fixed-variable setup preserves optional data, component order, and zero-free-coordinate designs.

use designopt_core::FixedVariableMapping;
use ndarray::{Array1, array};

/// Removing fixed coordinates updates every supplied vector and component index without discarding empty groups.
#[test]
fn fixed_masks_reduce_vectors_and_remap_components_in_original_order() {
    let mapping = FixedVariableMapping::from_mask(
        (),
        array![false, true, false, true].view(),
        array![1.0, 2.0].view(),
    )
    .unwrap();
    assert_eq!(mapping.free_indices(), vec![0, 2]);
    let (lower, upper) = mapping
        .reduce_bounds(
            array![-1.0, -2.0, -3.0, -4.0].view(),
            array![1.0, 2.0, 3.0, 4.0].view(),
        )
        .unwrap();
    assert_eq!(lower, array![-1.0, -3.0]);
    assert_eq!(upper, array![1.0, 3.0]);
    let transformed = mapping
        .transform_design_data(
            None,
            Some(Array1::zeros(0).view()),
            Some(array![0.0, 1.0, 2.0, 2.0].view()),
            &[vec![3, 2, 0, 2], vec![], vec![1, 3]],
        )
        .unwrap();
    assert!(transformed.lower_bound.is_none());
    assert!(transformed.upper_bound.is_none());
    assert_eq!(transformed.initial_design, Some(array![0.0, 2.0]));
    assert_eq!(
        transformed.component_indices,
        vec![vec![1, 0, 1], vec![], vec![]]
    );
    assert!(
        mapping
            .transform_design_data(None, None, None, &[vec![4]])
            .is_err()
    );
    assert!(
        mapping
            .reduce_bounds(
                Array1::from_elem(4, f64::NAN).view(),
                Array1::from_elem(4, 1.0).view()
            )
            .is_err()
    );
    let fixed =
        FixedVariableMapping::from_mask((), array![true].view(), array![2.0].view()).unwrap();
    let data = fixed
        .transform_design_data(Some(array![1.0].view()), None, None, &[vec![0]])
        .unwrap();
    assert_eq!(data.lower_bound, Some(Array1::zeros(0)));
    assert_eq!(data.component_indices, vec![Vec::<usize>::new()]);
}
