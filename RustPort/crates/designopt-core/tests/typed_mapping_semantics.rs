//! Typed adapters preserve unavailable groups, source precedence, finite surrogate domains, and moved model evidence.

use designopt_core::{
    BottomUpMapping, CallableMapping, CallableMappingMetadata, DesignOptError, MappingPrediction,
    MappingResult, MeasureOutput, SurrogateMapping,
};
use ndarray::{Array1, Array2, ArrayView2, array};

/// This payload deliberately has no Clone implementation.
struct Audit {
    count: usize,
}

/// Available empty system feasibility overrides separate callbacks and defaults; executed callbacks retain both typed outputs.
#[test]
fn callable_precedence_and_bridge_metadata_preserve_separate_typed_outputs() {
    let mut system_calls = 0;
    let mut feasibility_calls = 0;
    let system = |points: ArrayView2<'_, f64>| {
        system_calls += 1;
        MappingResult::new(
            points.nrows(),
            Some(points.to_owned()),
            (system_calls == 1).then(|| Array2::zeros((points.nrows(), 0))),
            Some(Audit {
                count: system_calls,
            }),
        )
    };
    let feasibility = |points: ArrayView2<'_, f64>| {
        feasibility_calls += 1;
        Ok(MeasureOutput {
            values: Array2::from_elem((points.nrows(), 1), f64::INFINITY),
            metadata: Some(Audit {
                count: feasibility_calls,
            }),
        })
    };
    let mut mapping = CallableMapping::new(system)
        .with_default_feasibility(Some(array![f64::NAN]))
        .with_feasibility_function(feasibility);
    let samples = array![[1.0], [2.0]];
    let first = mapping.response(samples.view()).unwrap();
    assert_eq!(first.physical_feasibility().unwrap().dim(), (2, 0));
    assert!(matches!(
        first.metadata(),
        Some(CallableMappingMetadata::System(Audit { count: 1 }))
    ));
    let second = mapping.response(samples.view()).unwrap();
    assert_eq!(
        second.physical_feasibility().unwrap()[(0, 0)],
        f64::INFINITY
    );
    let Some(CallableMappingMetadata::Combined(output)) = second.metadata() else {
        panic!("separate feasibility output was not retained");
    };
    assert_eq!(output.system_output.as_ref().unwrap().count, 2);
    assert_eq!(
        output.physical_feasibility_output.as_ref().unwrap().count,
        1
    );
    mapping.map(samples.view()).unwrap();
    assert!(mapping.last_output().is_some());
    assert!(matches!(
        mapping.take_output(),
        Some(CallableMappingMetadata::Combined(_))
    ));
    assert!(mapping.last_output().is_none());
    drop(mapping);
    assert_eq!((system_calls, feasibility_calls), (3, 2));
}

/// Missing and empty defaults stay unavailable, while used callable defaults preserve signed physical infinity signals.
#[test]
fn default_rows_preserve_absence_and_only_explicit_bridges_create_empty_groups() {
    let mut mapping = CallableMapping::new(|points: ArrayView2<'_, f64>| {
        MappingResult::new(points.nrows(), None, None, Some("system"))
    })
    .with_default_feasibility(Some(array![f64::NEG_INFINITY, 2.0]));
    let result = mapping.response(array![[0.0], [1.0]].view()).unwrap();
    assert!(result.performance().is_none());
    assert_eq!(
        result.physical_feasibility().unwrap(),
        &array![[f64::NEG_INFINITY, 2.0], [f64::NEG_INFINITY, 2.0]]
    );
    assert!(matches!(
        result.metadata(),
        Some(CallableMappingMetadata::System("system"))
    ));
    let mut absent = SurrogateMapping::new().with_default_performance(Some(Array1::zeros(0)));
    let absent_result = absent.response(array![[0.0], [1.0]].view()).unwrap();
    assert!(absent_result.performance().is_none());
    assert!(absent_result.physical_feasibility().is_none());
    assert!(absent_result.metadata().is_some());
    let bridge = absent.map(array![[0.0], [1.0]].view()).unwrap();
    assert_eq!(bridge.performance_measure().dim(), (2, 0));
    assert_eq!(bridge.physical_feasibility_measure().dim(), (2, 0));
    assert!(matches!(
        MappingResult::<()>::new(1, Some(array![[f64::NAN]]), None, None),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Borrowed mutable predictors override defaults, retain non-Clone payloads, and still execute on declared empty batches.
#[test]
fn surrogate_predictions_keep_mean_groups_and_original_typed_model_evidence() {
    let local_state = std::rc::Rc::new(std::cell::Cell::new(0));
    let mut performance_calls = 0;
    let mut feasibility_calls = 0;
    let performance = |points: ArrayView2<'_, f64>| {
        local_state.set(local_state.get() + 1);
        performance_calls += 1;
        Ok(MappingPrediction {
            values: Array2::from_elem((points.nrows(), 1), 3.0),
            output: Audit {
                count: points.nrows(),
            },
        })
    };
    let mut mapping = SurrogateMapping::new()
        .with_default_performance(Some(array![f64::NAN]))
        .with_performance_model(performance)
        .with_default_feasibility(Some(array![2.0]));
    let response = mapping.response(array![[1.0], [2.0]].view()).unwrap();
    assert_eq!(response.performance().unwrap(), &array![[3.0], [3.0]]);
    assert_eq!(
        response.physical_feasibility().unwrap(),
        &array![[2.0], [2.0]]
    );
    let metadata = response.metadata().unwrap();
    assert_eq!(metadata.performance_output.as_ref().unwrap().count, 2);
    assert!(metadata.physical_feasibility_output.is_none());
    let feasibility = |points: ArrayView2<'_, f64>| {
        feasibility_calls += 1;
        Ok(MappingPrediction::from_values(Array2::zeros((
            points.nrows(),
            1,
        ))))
    };
    let mut mapping = mapping
        .with_default_feasibility(Some(array![f64::NAN]))
        .with_feasibility_model(feasibility);
    let empty = mapping.map(Array2::zeros((0, 1)).view()).unwrap();
    assert_eq!(empty.performance_measure().dim(), (0, 1));
    assert_eq!(empty.physical_feasibility_measure().dim(), (0, 1));
    let evidence = mapping.take_output().unwrap();
    assert_eq!(evidence.performance_output.unwrap().count, 0);
    assert_eq!(evidence.physical_feasibility_output.unwrap().dim(), (0, 1));
    drop(mapping);
    assert_eq!((performance_calls, feasibility_calls), (2, 1));
    assert_eq!(local_state.get(), 2);
}

/// Predictive infinity is an evaluation error, invalid used defaults are input errors, and callback failures never become fallback values.
#[test]
fn predictive_domain_and_callback_failures_never_select_silent_defaults() {
    let mut nonfinite = SurrogateMapping::new()
        .with_default_performance(Some(array![1.0]))
        .with_performance_model(|points: ArrayView2<'_, f64>| {
            Ok(MappingPrediction::from_values(Array2::from_elem(
                (points.nrows(), 1),
                f64::INFINITY,
            )))
        });
    assert!(matches!(
        nonfinite.response(array![[0.0]].view()),
        Err(DesignOptError::Evaluation(_))
    ));
    let mut default = SurrogateMapping::new().with_default_performance(Some(array![f64::INFINITY]));
    assert!(matches!(
        default.response(array![[0.0]].view()),
        Err(DesignOptError::InvalidInput(_))
    ));
    let mut failed = CallableMapping::new(
        |_: ArrayView2<'_, f64>| -> designopt_core::Result<MappingResult<()>> {
            Err(DesignOptError::Numerical("callback evidence".into()))
        },
    );
    assert!(
        matches!(failed.response(array![[0.0]].view()), Err(DesignOptError::Numerical(message)) if message == "callback evidence")
    );
}
