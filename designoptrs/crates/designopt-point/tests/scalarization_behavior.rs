//! Verify literal scores, target selection, signed weights, validation, and explicit numerical limits.
use designopt_core::{DesignOptError, Result};
use designopt_point::scalarization::*;
use ndarray::{Array1, Array2, array};

/// The maintained Python hand fixture gives the same weighted families and literal scalar scores.
#[test]
fn hand_fixture_retains_terms_and_produces_known_scores() -> Result<()> {
    let values = array![[2.0, 5.0], [4.0, 1.0]];
    let options = ScalarizationOptions {
        weights: Some(array![2.0, 1.0]),
        nominal: Some(array![3.0, 2.0]),
        lower: Some(array![1.0, 0.0]),
        upper: Some(array![5.0, 4.0]),
        ..Default::default()
    };
    let base = objective_base_terms(values.view(), Some(&options))?;
    assert_eq!(base.raw, array![[4.0, 5.0], [8.0, 1.0]]);
    assert_eq!(base.nominal, array![[2.0, 3.0], [2.0, 1.0]]);
    assert_eq!(base.lower, Array2::zeros((2, 2)));
    assert_eq!(base.upper, array![[0.0, 0.25], [0.0, 0.0]]);
    assert_eq!(
        scalarize_linear(values.view(), Some(&options))?,
        array![0.25, 0.0]
    );
    assert_eq!(
        scalarize_quadratic(values.view(), Some(&options))?,
        array![0.0625, 0.0]
    );
    let retained = scalarize(values.view(), Some(&options), Aggregation::Linear, true)?;
    assert_eq!(retained.selected_terms.unwrap(), base.upper);
    assert_eq!(
        retained.values,
        scalarize(values.view(), Some(&options), Aggregation::Linear, false)?.values
    );
    Ok(())
}

/// Raw signed weights are squared before summation, and worst-case compares signed values.
#[test]
fn signed_weights_and_raw_terms_keep_their_aggregation_meaning() -> Result<()> {
    let values = array![[3.0, -4.0], [-2.0, -8.0]];
    let options = ScalarizationOptions {
        weights: Some(array![-2.0, 0.5]),
        ..Default::default()
    };
    assert_eq!(
        scalarize_linear(values.view(), Some(&options))?,
        array![-8.0, 0.0]
    );
    assert_eq!(
        scalarize_quadratic(values.view(), Some(&options))?,
        array![40.0, 32.0]
    );
    assert_eq!(
        scalarize_worst_case(values.view(), Some(&options))?,
        array![-2.0, 4.0]
    );
    let broadcast = ScalarizationOptions {
        weights: Some(array![2.0]),
        ..Default::default()
    };
    assert_eq!(
        scalarize_linear(values.view(), Some(&broadcast))?,
        array![-2.0, -20.0]
    );
    Ok(())
}

/// Limits override nominal/raw terms, including outward infinite zero limits; NaN omits targets.
#[test]
fn target_configuration_controls_selection_without_computed_nan_fallbacks() -> Result<()> {
    let values = array![[3.0, 2.0, 7.0, 11.0]];
    let options = ScalarizationOptions {
        nominal: Some(array![2.0, 1.0, 5.0, f64::NAN]),
        lower: Some(array![1.0, f64::NAN, f64::NEG_INFINITY, f64::NAN]),
        upper: Some(array![5.0, f64::NAN, f64::INFINITY, f64::NAN]),
        normalization: Some(array![4.0, 100.0, 1.0, 2.0]),
        ..Default::default()
    };
    assert_eq!(
        select_objective_terms(values.view(), Some(&options))?,
        array![[0.0, 1.0, 0.0, 11.0]]
    );
    let options = ScalarizationOptions {
        weights: Some(array![2.0]),
        nominal: Some(array![-f64::MAX]),
        upper: Some(array![f64::INFINITY]),
        ..Default::default()
    };
    assert_eq!(
        scalarize_linear(array![[f64::MAX]].view(), Some(&options))?,
        array![0.0]
    );
    assert!(matches!(
        objective_base_terms(array![[f64::MAX]].view(), Some(&options)),
        Err(DesignOptError::Numerical(_))
    ));
    let zero = ScalarizationOptions {
        weights: Some(array![0.0]),
        nominal: Some(array![-f64::MAX]),
        ..Default::default()
    };
    assert_eq!(
        scalarize_linear(array![[f64::MAX]].view(), Some(&zero))?,
        array![0.0]
    );
    Ok(())
}

/// Derived divisors use width before magnitudes; only limit violations are normalized.
#[test]
fn derived_divisors_and_resolved_small_violations_are_preserved() -> Result<()> {
    for (value, lower, upper, expected) in [
        (6.0, 1.0, 5.0, 0.25),
        (3.0, 2.0, 2.0, 0.5),
        (-3.0, -2.0, f64::NAN, 0.5),
        (5.0, f64::NAN, 4.0, 0.25),
    ] {
        let options = ScalarizationOptions {
            lower: Some(array![lower]),
            upper: Some(array![upper]),
            ..Default::default()
        };
        assert_eq!(
            scalarize_linear(array![[value]].view(), Some(&options))?,
            array![expected]
        );
    }
    let value = 1.0 + 1e-12;
    let options = ScalarizationOptions {
        weights: Some(array![2.0]),
        normalization: Some(array![4.0]),
        upper: Some(array![1.0]),
        ..Default::default()
    };
    let score = scalarize_linear(array![[value]].view(), Some(&options))?[0];
    assert_eq!(score, 0.5 * (value - 1.0));
    assert!(score > 0.0);
    Ok(())
}

/// Invalid options or widths fail explicitly, and finite inputs do not produce infinite/NaN scores.
#[test]
fn invalid_domains_and_unrepresentable_selected_results_return_errors() -> Result<()> {
    let bad = [
        ScalarizationOptions {
            weights: Some(array![f64::NAN]),
            ..Default::default()
        },
        ScalarizationOptions {
            weights: Some(array![f64::INFINITY]),
            ..Default::default()
        },
        ScalarizationOptions {
            weights: Some(Array1::zeros(0)),
            ..Default::default()
        },
        ScalarizationOptions {
            normalization: Some(array![0.0]),
            ..Default::default()
        },
        ScalarizationOptions {
            normalization: Some(array![-1.0]),
            ..Default::default()
        },
        ScalarizationOptions {
            normalization: Some(array![f64::INFINITY]),
            ..Default::default()
        },
        ScalarizationOptions {
            nominal: Some(array![f64::INFINITY]),
            ..Default::default()
        },
        ScalarizationOptions {
            lower: Some(array![f64::INFINITY]),
            ..Default::default()
        },
        ScalarizationOptions {
            upper: Some(array![f64::NEG_INFINITY]),
            ..Default::default()
        },
        ScalarizationOptions {
            lower: Some(array![2.0]),
            upper: Some(array![1.0]),
            ..Default::default()
        },
        ScalarizationOptions {
            lower: Some(array![0.0, 0.0]),
            upper: Some(array![1.0, 1.0, 1.0]),
            ..Default::default()
        },
    ];
    for options in bad {
        assert!(matches!(
            options.validate(),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    let wrong_width = ScalarizationOptions {
        weights: Some(array![1.0, 2.0, 3.0]),
        ..Default::default()
    };
    assert!(scalarize_linear(array![[1.0, 2.0]].view(), Some(&wrong_width)).is_err());
    assert!(scalarize_linear(array![[f64::NAN]].view(), None).is_err());
    assert!(scalarize_linear(Array2::zeros((1, 0)).view(), None).is_err());
    let overflow = ScalarizationOptions {
        weights: Some(array![2.0]),
        ..Default::default()
    };
    assert!(matches!(
        scalarize_linear(array![[f64::MAX]].view(), Some(&overflow)),
        Err(DesignOptError::Numerical(_))
    ));
    let deviation = ScalarizationOptions {
        nominal: Some(array![-f64::MAX]),
        ..Default::default()
    };
    assert!(matches!(
        scalarize_linear(array![[f64::MAX]].view(), Some(&deviation)),
        Err(DesignOptError::Numerical(_))
    ));
    assert!(matches!(
        scalarize_quadratic(array![[1e200]].view(), None),
        Err(DesignOptError::Numerical(_))
    ));
    assert!(matches!(
        scalarize_linear(array![[f64::MAX, f64::MAX]].view(), None),
        Err(DesignOptError::Numerical(_))
    ));
    Ok(())
}

/// Empty batches retain their known output width; zero objective columns are always invalid.
#[test]
fn empty_rows_validate_options_and_zero_columns_never_fabricate_objectives() -> Result<()> {
    for aggregation in [
        Aggregation::Linear,
        Aggregation::Quadratic,
        Aggregation::WorstCase,
    ] {
        let result = scalarize(Array2::zeros((0, 2)).view(), None, aggregation, true)?;
        assert_eq!(result.values.len(), 0);
        assert_eq!(result.selected_terms.unwrap().dim(), (0, 2));
        assert!(scalarize(Array2::zeros((0, 0)).view(), None, aggregation, false).is_err());
        let wrong = ScalarizationOptions {
            normalization: Some(array![1.0, 2.0, 3.0]),
            ..Default::default()
        };
        assert!(
            scalarize(
                Array2::zeros((0, 2)).view(),
                Some(&wrong),
                aggregation,
                false
            )
            .is_err()
        );
    }
    Ok(())
}
