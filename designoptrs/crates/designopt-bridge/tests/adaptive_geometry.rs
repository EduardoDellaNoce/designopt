//! Check adaptive geometry evidence through both Pareto bridge operations.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

struct QuarterCircle;

impl HostCallback for QuarterCircle {
    /// Return one row on the unit quarter circle per design.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, points) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, &[points.len(), 1]);
        Ok(Value::RealArray {
            shape: vec![points.len(), 2],
            data: points
                .iter()
                .flat_map(|x| [x.sqrt(), (1.0 - x).sqrt()])
                .collect(),
        })
    }
}

fn arguments(positional: Vec<Value>, keywords: Vec<(String, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        ("keywords".into(), Value::Record(keywords)),
    ])
}

/// The fitted circle gives the midpoint a score equal to the sum of its two chord lengths.
#[test]
fn both_pareto_operations_return_the_fitted_exponent_and_scores() {
    let registry = Registry::standard();
    let bound = |v| Value::RealArray {
        shape: vec![1],
        data: vec![v],
    };
    let bounds = registry
        .new_object("DesignBox", &arguments(vec![bound(0.), bound(1.)], vec![]))
        .unwrap()
        .object;
    for method in ["pareto_search", "pareto_search_domain"] {
        // With variation disabled the only child repeats one of the three parents.
        let options = Value::Record(vec![
            ("population_size".into(), Value::UInt(3)),
            ("offspring_size".into(), Value::UInt(1)),
            ("max_iterations".into(), Value::UInt(1)),
            ("crossover_rate".into(), Value::Real(0.0)),
            ("mutation_rate".into(), Value::Real(0.0)),
            ("survival".into(), Value::Text("adaptive-geometry".into())),
        ]);
        let initial = Value::RealArray {
            shape: vec![3, 1],
            data: vec![0.0, 0.5, 1.0],
        };
        let result = registry
            .call(
                method,
                &arguments(
                    vec![
                        Value::Callback(CallbackCell::new(QuarterCircle)),
                        Value::Object(bounds.clone()),
                    ],
                    vec![
                        ("initial".into(), initial),
                        ("vectorized".into(), Value::Bool(true)),
                        ("options".into(), options),
                    ],
                ),
            )
            .unwrap()
            .value;
        let record = &result.field("history").unwrap().unwrap().as_list().unwrap()[0];
        let field = |key| record.field(key).unwrap().unwrap();
        assert!(matches!(field("selection_crowding"), Value::None));
        assert!((field("geometry_exponent").as_real().unwrap() - 2.0).abs() < 1e-12);
        let scores = field("survival_scores").as_list().unwrap();
        assert_eq!(scores.len(), 3);
        assert_eq!(scores[0].as_real().unwrap(), f64::MAX);
        assert_eq!(scores[1].as_real().unwrap(), f64::MAX);
        let expected = 2.0 * (2.0 - 2.0_f64.sqrt()).sqrt();
        assert!((scores[2].as_real().unwrap() - expected).abs() < 1e-12);
    }
}
