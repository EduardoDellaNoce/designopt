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
    assert_eq!(base.lower, Array2::<f64>::zeros((2, 2)));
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

/// Read a reference-vector number: a JSON number or a tagged nonfinite value.
fn tagged_number(value: &serde_json::Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        _ => panic!("unexpected reference-vector value {value}"),
    }
}

/// Read a reference-vector vector of tagged numbers.
fn tagged_vector(value: &serde_json::Value) -> Array1<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(tagged_number)
        .collect()
}

/// Read a reference-vector matrix of tagged numbers, one JSON array per row.
fn tagged_matrix(value: &serde_json::Value) -> Array2<f64> {
    let rows: Vec<Array1<f64>> = value
        .as_array()
        .unwrap()
        .iter()
        .map(tagged_vector)
        .collect();
    Array2::from_shape_fn((rows.len(), rows[0].len()), |(i, j)| rows[i][j])
}

/// Assert relative agreement within `1e-15` of the larger magnitude; NaN matches only NaN.
fn assert_terms_close(actual: &Array2<f64>, expected: &Array2<f64>, name: &str) {
    assert_eq!(actual.dim(), expected.dim(), "{name}");
    for (a, e) in actual.iter().zip(expected) {
        if e.is_nan() {
            assert!(a.is_nan(), "{name}: {a} is not NaN");
        } else {
            let scale = a.abs().max(e.abs()).max(f64::MIN_POSITIVE);
            assert!(
                (a - e).abs() <= 1e-15 * scale,
                "{name}: {a} differs from {e}"
            );
        }
    }
}

/// The term-definition masks mark the defined targets of each column, and selection follows them.
///
/// The cases come from the DesignOptPy reference vector `G109-objective-base-terms.json`: case 1
/// mixes undefined (NaN) and infinite targets; case 2 has a zero weight whose unweighted nominal
/// deviation would overflow. Tolerance: the four term matrices and the linear scalarization with
/// relative tolerance `1e-15` (NaN matches NaN), the masks exactly.
/// Regression: masks follow NaN term values instead of the declared targets, or selection changes.
#[test]
fn objective_base_terms_mark_the_defined_targets() -> Result<()> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G109-objective-base-terms.json");
    let vector: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for name in ["case-1", "case-2"] {
        let case = &vector["inputs"]["cases"][name];
        let expected = &vector["expected"][name];
        let values = tagged_matrix(&case["values"]);
        let options = ScalarizationOptions {
            weights: Some(tagged_vector(&case["weights"])),
            nominal: Some(tagged_vector(&case["nominal"])),
            lower: Some(tagged_vector(&case["lower"])),
            upper: Some(tagged_vector(&case["upper"])),
            ..Default::default()
        };
        let terms = objective_base_terms(values.view(), Some(&options))?;
        assert_terms_close(&terms.raw, &tagged_matrix(&expected["raw"]), "raw");
        assert_terms_close(
            &terms.nominal,
            &tagged_matrix(&expected["nominal"]),
            "nominal",
        );
        assert_terms_close(&terms.lower, &tagged_matrix(&expected["lower"]), "lower");
        assert_terms_close(&terms.upper, &tagged_matrix(&expected["upper"]), "upper");
        for (mask, key) in [
            (&terms.has_nominal, "has_nominal"),
            (&terms.has_lower, "has_lower"),
            (&terms.has_upper, "has_upper"),
        ] {
            let expected_mask: Vec<bool> = expected[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|flag| flag.as_bool().unwrap())
                .collect();
            assert_eq!(mask.to_vec(), expected_mask, "{name} {key}");
        }
        let linear = scalarize_linear(values.view(), Some(&options))?.insert_axis(ndarray::Axis(0));
        assert_terms_close(
            &linear,
            &tagged_vector(&expected["linear"]).insert_axis(ndarray::Axis(0)),
            "linear",
        );
    }
    Ok(())
}
