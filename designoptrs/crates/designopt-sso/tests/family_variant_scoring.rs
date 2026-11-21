//! Protect the variant-score weights, rules, and callbacks of the family layer against the DesignOptPy reference.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    BadScorePolicy, DeficitScoringPolicy, DesignBox, DesignOptError, GoodScorePolicy,
};
use designopt_regions::{
    CandidateRegion, GeometryWorkPolicy, RegionClassification, RegionDefinition, RegionResult,
};
use designopt_sso::family::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::cell::Cell;
use std::path::Path;
use std::rc::Rc;

/// One-dimensional threshold region on `[0, 10]`: score `direction * (x - limit)`, inside iff the score is
/// at most zero. Direction 1 accepts `x <= limit`, and direction -1 accepts `x >= limit`.
/// `calls` counts the `classify` calls of every region that shares it.
#[derive(Clone)]
struct ThresholdRegion {
    bounds: DesignBox,
    limit: f64,
    direction: f64,
    calls: Rc<Cell<usize>>,
}

impl ThresholdRegion {
    /// Return the region with the given limit and direction and a shared call counter.
    fn new(limit: f64, direction: f64, calls: &Rc<Cell<usize>>) -> Self {
        Self {
            bounds: DesignBox::new(array![0.0], array![10.0]).unwrap(),
            limit,
            direction,
            calls: Rc::clone(calls),
        }
    }
}

impl CandidateRegion for ThresholdRegion {
    /// Return the finite domain `[0, 10]`.
    fn bounds(&self) -> &DesignBox {
        &self.bounds
    }
    /// Return the domain as the sampling box.
    fn sampling_box(&self) -> &DesignBox {
        &self.bounds
    }
    /// Return no stored candidate rows.
    fn definition(&self) -> Option<&RegionDefinition> {
        None
    }
    /// Return the threshold score and label of the first coordinate of each row, and count the call.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        self.calls.set(self.calls.get() + 1);
        let score = samples
            .column(0)
            .mapv(|x| self.direction * (x - self.limit));
        Ok(RegionClassification {
            is_inside: score.mapv(|value| value <= 0.0),
            score,
        })
    }
    /// This fixture has no exact measure.
    fn exact_measure(&self, _: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        Ok(None)
    }
    /// Keep the fixture unchanged.
    fn expanded(&self, _: f64, _: &GeometryWorkPolicy) -> RegionResult<Self> {
        Ok(self.clone())
    }
}

/// Read one reference vector file of this crate's test data.
fn reference_vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("reference vector file exists");
    serde_json::from_str(&text).expect("reference vector file is JSON")
}

/// Decode a number, or the tag `{state: nonfinite, value: NAME}`, as in `general_number_format.rs`.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unknown value tag {value}");
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other:?}"),
    }
}

/// Decode a vector of numbers, or `None` for the tag `{state: unavailable}`.
fn optional_vector(value: &Value) -> Option<Array1<f64>> {
    if value
        .get("state")
        .is_some_and(|state| state == "unavailable")
    {
        return None;
    }
    Some(
        value
            .as_array()
            .expect("number array")
            .iter()
            .map(number)
            .collect(),
    )
}

/// Decode a matrix stored as `{shape: [rows, columns], data: row-major values}`.
fn matrix(value: &Value) -> Array2<f64> {
    let shape: Vec<usize> = value["shape"]
        .as_array()
        .expect("shape")
        .iter()
        .map(|entry| entry.as_u64().expect("dimension") as usize)
        .collect();
    let data = value["data"]
        .as_array()
        .expect("matrix data")
        .iter()
        .map(number)
        .collect();
    Array2::from_shape_vec((shape[0], shape[1]), data).expect("matrix shape matches its data")
}

/// Return the built-in rules named by the `score_good` and `score_bad` fields of a case.
fn policy(case: &Value) -> DeficitScoringPolicy {
    DeficitScoringPolicy {
        good: GoodScorePolicy::from_name(case["score_good"].as_str().unwrap()).unwrap(),
        bad: BadScorePolicy::from_name(case["score_bad"].as_str().unwrap()).unwrap(),
    }
}

/// Assert that `actual` equals `expected` within the relative tolerance 1e-12 of the reference file.
fn assert_relative(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(f64::MIN_POSITIVE),
        "{label}: {actual} differs from {expected}"
    );
}

/// The membership-signed variant score and the family coverage columns equal the DesignOptPy values.
///
/// Each cumulative-score case of `G053-variant-score-policy.json` builds one threshold region per region
/// score, evaluated at the design `x = 0`, so each region returns its score of the case. The family case
/// gives one coverage column per group with the weights of the group members.
/// Tolerance: relative `1e-12`, as the file states.
/// Regression: weights or rules ignored, a rule that changes the membership sign, or a group that uses
/// the first weights of the call instead of the weights of its members.
#[test]
fn variant_score_policy_matches_reference_vectors() {
    let file = reference_vectors("G053-variant-score-policy.json");
    let calls = Rc::new(Cell::new(0));
    for (index, case) in file["cases"].as_array().unwrap().iter().enumerate() {
        let label = format!("case {index}");
        let weights = optional_vector(&case["variant_score_weights"]);
        let mut scorers = VariantScorers::default();
        if case["kind"] == "cumulative-score" {
            // At x = 0, the region with limit -d and direction 1 returns the score d.
            let scores = optional_vector(&case["region_scores"]).unwrap();
            let regions: Vec<ThresholdRegion> = scores
                .iter()
                .map(|&score| ThresholdRegion::new(-score, 1.0, &calls))
                .collect();
            let views: Vec<&dyn CandidateRegion> = regions
                .iter()
                .map(|region| region as &dyn CandidateRegion)
                .collect();
            let design = array![[0.0]];
            let signed = if case["use_variant_score"].as_bool().unwrap() {
                component_cumulative_score_with_policy(
                    design.view(),
                    &views,
                    &policy(case),
                    weights.as_ref().map(|values| values.view()),
                    &mut scorers,
                )
                .unwrap()
            } else {
                component_cumulative_score(design.view(), &views, false).unwrap()
            };
            assert_relative(signed[0], number(&case["expected_signed_score"]), &label);
        } else {
            let limits = optional_vector(&case["threshold_limits"]).unwrap();
            let regions: Vec<ThresholdRegion> = limits
                .iter()
                .map(|&limit| ThresholdRegion::new(limit, 1.0, &calls))
                .collect();
            let views: Vec<&dyn CandidateRegion> = regions
                .iter()
                .map(|region| region as &dyn CandidateRegion)
                .collect();
            let assignment = AssignmentScheme::new(
                case["assignment"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|label| label.as_u64().unwrap() as usize)
                    .collect(),
            )
            .unwrap();
            let columns = component_product_family_constraints_with_policy(
                matrix(&case["design_rows"]).view(),
                &views,
                &assignment,
                &policy(case),
                weights.as_ref().map(|values| values.view()),
                &mut scorers,
                None,
            )
            .unwrap();
            let expected = matrix(&case["expected_columns"]);
            assert_eq!(columns.dim(), expected.dim(), "{label}");
            for (actual, expected) in columns.iter().zip(&expected) {
                assert_relative(*actual, *expected, &label);
            }
        }
    }
}

/// A subset search of a grouping call scores its regions with the weights of its members.
///
/// Region 0 accepts `x >= 0` and region 2 accepts `x <= 4`; region 1 is not in the checked pattern. The
/// known designs 3 and 1 lie in both regions, and the cumulative ranking keeps the deeper one. With the
/// member weights `[1, 100]` of the variants 0 and 2, region 2 dominates the geometric mean, so `x = 1`
/// ranks first (score about -2.97 against -1.01). The first two weights `[1, 0.01]` would select `x = 3`,
/// and unit weights tie, so the first known design, `x = 3`, would stay.
/// Regression: a subset search that ignores the weights or reads them by position instead of by member.
#[test]
fn group_searches_use_the_weights_of_their_members() {
    let calls = Rc::new(Cell::new(0));
    let regions = [
        ThresholdRegion::new(0.0, -1.0, &calls),
        ThresholdRegion::new(5.0, 1.0, &calls),
        ThresholdRegion::new(4.0, 1.0, &calls),
    ];
    let views: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let common = CommonDesignOptions {
        known_designs: vec![array![3.0], array![1.0]],
        check_score_optimization: false,
        check_with_linear_program: false,
        existing_sample_ranking: SampleRanking::Cumulative,
        variant_score_weights: Some(array![1.0, 0.01, 100.0]),
        ..CommonDesignOptions::default()
    };
    let result = validate_component_commonality(
        &views,
        Some(&[vec![true, false, true]]),
        &common,
        &GroupingOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(3),
        &mut GroupingExecution::default(),
        None,
    )
    .unwrap();
    assert_eq!(result.designs, vec![array![1.0]]);
}

/// A variant-score input that its call would not use is an input error before any region classification.
///
/// The cases: weights or a callback with `use_variant_score` false; a rule with a custom common-design
/// score; a weight vector of another width or with a zero weight; a nested family setting; box geometry,
/// also in the box exhaustive wrapper with no component; and a grouping call whose weights do not have one
/// entry per product variant.
/// Regression: a silently ignored scoring input, or a check that runs after model work.
#[test]
fn unused_variant_scoring_inputs_are_input_errors() {
    let calls = Rc::new(Cell::new(0));
    let first = ThresholdRegion::new(4.0, 1.0, &calls);
    let second = ThresholdRegion::new(5.0, 1.0, &calls);
    let regions: [&dyn CandidateRegion; 2] = [&first, &second];
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let use_flag = "variant scoring requires use_variant_score";
    let width = "variant_score_weights must be positive finite values with scalar or region width";
    let expect = |result: designopt_core::Result<()>, message: &str| match result {
        Err(DesignOptError::InvalidInput(actual)) => assert_eq!(actual, message),
        other => panic!("expected the input error {message:?}, got {other:?}"),
    };
    let direct = |options: CommonDesignOptions,
                  execution: &mut CommonDesignExecution<'_>,
                  rng: &mut ChaCha8Rng| {
        find_common_design_with_execution(&regions, &options, rng, execution, None).map(|_| ())
    };
    expect(
        direct(
            CommonDesignOptions {
                use_variant_score: false,
                variant_score_weights: Some(array![2.0]),
                ..Default::default()
            },
            &mut CommonDesignExecution::default(),
            &mut rng,
        ),
        use_flag,
    );
    let mut bad =
        |deficits: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| Ok(Array1::ones(deficits.nrows()));
    expect(
        direct(
            CommonDesignOptions {
                use_variant_score: false,
                ..Default::default()
            },
            &mut CommonDesignExecution {
                variant_scorers: VariantScorers {
                    variant_bad: Some(&mut bad),
                    ..Default::default()
                },
                ..Default::default()
            },
            &mut rng,
        ),
        use_flag,
    );
    let mut score = |designs: ArrayView2<'_, f64>| Ok(Array1::zeros(designs.nrows()));
    expect(
        direct(
            CommonDesignOptions {
                variant_score_policy: DeficitScoringPolicy {
                    good: GoodScorePolicy::WorstCase,
                    ..Default::default()
                },
                ..Default::default()
            },
            &mut CommonDesignExecution {
                score: Some(&mut score),
                ..Default::default()
            },
            &mut rng,
        ),
        "variant scoring requires the default common-design score",
    );
    for weights in [array![1.0, 2.0, 3.0], array![1.0, 0.0]] {
        expect(
            direct(
                CommonDesignOptions {
                    variant_score_weights: Some(weights),
                    ..Default::default()
                },
                &mut CommonDesignExecution::default(),
                &mut rng,
            ),
            width,
        );
    }
    let family = |options: FamilyOptimizationOptions, geometry: FamilyGeometry<'_>| {
        optimize_product_family(
            geometry,
            None,
            &options,
            &mut ChaCha8Rng::seed_from_u64(9),
            |_, _| Ok(0.0),
            None,
            None,
        )
        .map(|_| ())
    };
    expect(
        family(
            FamilyOptimizationOptions {
                common_design: CommonDesignOptions {
                    variant_score_weights: Some(array![1.0, 2.0]),
                    ..Default::default()
                },
                ..Default::default()
            },
            FamilyGeometry::Components { regions: &regions },
        ),
        "set variant_score_policy and variant_score_weights on the family; its common-design search inherits them",
    );
    let boxes = [
        DesignBox::new(array![0.0], array![2.0]).unwrap(),
        DesignBox::new(array![1.0], array![3.0]).unwrap(),
    ];
    expect(
        family(
            FamilyOptimizationOptions {
                variant_score_weights: Some(array![1.0, 2.0]),
                ..Default::default()
            },
            FamilyGeometry::Boxes {
                boxes: &boxes,
                coordinates: &[0],
            },
        ),
        "variant scoring requires component geometry",
    );
    // An empty component list has no execution record to check, so the options alone must fail.
    expect(
        optimize_box_product_family_exhaustive(
            &boxes,
            &[],
            None,
            &FamilyOptimizationOptions {
                variant_score_weights: Some(array![2.0]),
                ..Default::default()
            },
            &mut rng,
            |_, _| Ok(0.0),
            None,
            None,
            &mut [],
        )
        .map(|_| ()),
        "variant scoring requires component geometry",
    );
    expect(
        clique_compatible_groups(
            &regions,
            CliqueSelectionMethod::Auto,
            &CommonDesignOptions {
                variant_score_weights: Some(array![1.0, 2.0, 3.0]),
                ..Default::default()
            },
            &GroupingOptions::default(),
            &mut rng,
            &mut GroupingExecution::default(),
            None,
        )
        .map(|_| ()),
        width,
    );
    assert_eq!(calls.get(), 0, "no region was classified");
}
