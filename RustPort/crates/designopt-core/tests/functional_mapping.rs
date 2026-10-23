//! Analytic Hermite curves protect interpolation defaults and nodal mapping composition.

use designopt_core::{
    BottomUpMapping, ContinuousVariableMapping, FunctionalVariable, InterpolationCurve,
    InterpolationMethod, MappingResponse,
};
use ndarray::{Array1, Array2, array};

/// Shape-preserving cubic interpolation uses analytic PCHIP slopes and remains monotone between monotone supports.
#[test]
fn cubic_interpolation_matches_analytic_hermite_values_and_preserves_shape() {
    let curve = InterpolationCurve::new(
        array![0.0, 1.0, 2.0],
        array![0.0, 1.0, 4.0],
        InterpolationMethod::Pchip,
        true,
    )
    .unwrap();
    assert!((curve.evaluate_at(0.5).unwrap() - 0.3125).abs() < 1e-14);
    assert!((curve.evaluate_at(1.5).unwrap() - 2.1875).abs() < 1e-14);
    assert_eq!(
        curve.evaluate(array![0.0, 1.0, 2.0].view()).unwrap(),
        array![0.0, 1.0, 4.0]
    );
    let values = curve
        .evaluate(Array1::linspace(0.0, 2.0, 41).view())
        .unwrap();
    assert!(
        values
            .iter()
            .zip(values.iter().skip(1))
            .all(|(first, second)| first <= second)
    );
    let line = InterpolationCurve::new(
        array![0.0, 1.0, 2.0],
        array![0.0, 1.0, 4.0],
        InterpolationMethod::Linear,
        false,
    )
    .unwrap();
    assert_eq!(line.evaluate_at(0.5).unwrap(), 0.5);
    assert!(line.evaluate_at(-1.0).is_err());
    let constant =
        InterpolationCurve::new(array![2.0], array![5.0], InterpolationMethod::Pchip, false)
            .unwrap();
    assert_eq!(constant.evaluate_at(-100.0).unwrap(), 5.0);
}

/// Fixed nodes replace coincident free coordinates before functional system evaluation.
#[test]
fn functional_design_mapping_reconstructs_sorted_fixed_and_free_nodes() {
    let variable =
        FunctionalVariable::new(array![0.0, 0.5, 1.0], array![0.5], array![3.0]).unwrap();
    assert_eq!(variable.free_locations(), &array![0.0, 1.0]);
    let system = |samples: &[Vec<InterpolationCurve>]| {
        let mut measures = Array2::zeros((samples.len(), 1));
        for (row, functions) in samples.iter().enumerate() {
            assert_eq!(functions[0].evaluate_at(0.5).unwrap(), 3.0);
            measures[(row, 0)] = functions[0].evaluate_at(0.25)?;
        }
        MappingResponse::new(measures, Array2::zeros((samples.len(), 0)))
    };
    let mut mapping = ContinuousVariableMapping::new(system, vec![variable]).unwrap();
    assert_eq!(mapping.n_discrete_values(), 2);
    let result = mapping.map(array![[1.0, 5.0], [2.0, 4.0]].view()).unwrap();
    assert_eq!(result.performance_measure(), &array![[2.0], [2.5]]);
    assert!(FunctionalVariable::new(array![], array![0.0, 0.0], array![1.0, 2.0]).is_err());
}
