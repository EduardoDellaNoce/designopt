//! Region comparisons through the shared bridge borrow native counterparts and accept aliased handles.

use designopt_bridge::{ObjectCell, Registry, Value};
use designopt_core::DesignBox;
use ndarray::Array1;

/// Build the bridge argument envelope with copied positional and keyword values.
fn arguments(positional: Vec<Value>, keywords: Vec<(&str, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        (
            "keywords".into(),
            Value::Record(
                keywords
                    .into_iter()
                    .map(|(key, value)| (key.into(), value))
                    .collect(),
            ),
        ),
    ])
}
/// Read one required result field and retain useful failure diagnostics in the assertion.
fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value.field(name).expect("record").expect(name)
}
/// Own a native one-dimensional box with the given bounds.
fn interval(lower: f64, upper: f64) -> Value {
    Value::Object(ObjectCell::new(
        "DesignBox",
        DesignBox::new(Array1::from_vec(vec![lower]), Array1::from_vec(vec![upper]))
            .expect("interval"),
    ))
}

/// Region comparisons accept a borrowed native counterpart and one object on both sides.
///
/// Protects the borrowed path of `geometry_change` and `is_subset`: a native counterpart gives the expected
/// evidence, and one object passed on both sides must not report `Busy` from a second borrow.
#[test]
fn region_comparisons_accept_borrowed_and_aliased_counterparts() {
    let registry = Registry::standard();
    let full = registry
        .call(
            "CandidateRegion.box_region",
            &arguments(vec![interval(0.0, 1.0)], vec![]),
        )
        .expect("full box region")
        .value;
    let inner = registry
        .call(
            "CandidateRegion.box_region",
            &arguments(vec![interval(0.0, 1.0), interval(0.2, 0.6)], vec![]),
        )
        .expect("inner box region")
        .value;
    let full_object = full.as_object().expect("region object");
    let inner_object = inner.as_object().expect("region object");
    let compare = |object, other: &Value| {
        let evidence = registry
            .call_method(
                object,
                "geometry_change",
                &arguments(vec![other.clone()], vec![]),
            )
            .expect("complete comparison")
            .value;
        field(&evidence, "change").as_real().expect("finite change")
    };
    assert!((compare(full_object, &inner) - 0.4).abs() < 1e-12);
    assert_eq!(compare(full_object, &full), 0.0);
    let subset = |object, container: &Value| {
        registry
            .call_method(
                object,
                "is_subset",
                &arguments(vec![container.clone()], vec![]),
            )
            .expect("complete containment")
            .value
            .as_bool()
            .expect("Boolean containment")
    };
    assert!(subset(inner_object, &full));
    assert!(!subset(full_object, &inner));
    assert!(subset(full_object, &full));
}
