//! Analytic differential equations protect integration order, coupling, input holds, and budgets.

use designopt_core::{
    AuxiliaryOutputPolicy, IntegrationOptions, IntegrationTermination, OdeEvaluation,
    RungeKuttaMethod, RungeKuttaTableau, integrate_ode_runge_kutta,
    integrate_ode_runge_kutta_with_outputs,
};

/// Auxiliary outputs use stored state/time and the input at that exact row, including single-time requests.
#[test]
fn auxiliary_outputs_use_stored_points_and_report_additional_model_calls() {
    let mut model = |state: ArrayView1<'_, f64>, input: ArrayView1<'_, f64>, _: f64| {
        OdeEvaluation::new(array![input[0]], Some(array![state[0] + input[0]]))
    };
    let result = integrate_ode_runge_kutta_with_outputs(
        &mut model,
        array![0.0, 0.2, 0.5].view(),
        array![0.0].view(),
        Some(array![[1.0], [2.0], [10.0]].view()),
        &IntegrationOptions::default(),
        AuxiliaryOutputPolicy::Auto,
    )
    .unwrap();
    let outputs = result.outputs.unwrap();
    assert!((outputs[(0, 0)] - 1.0).abs() < 1e-14);
    assert!((outputs[(1, 0)] - 2.2).abs() < 1e-14);
    assert!((outputs[(2, 0)] - 10.8).abs() < 1e-14);
    assert_eq!(result.evaluations, 2);
    assert_eq!(result.output_evaluations, 3);
    let single = integrate_ode_runge_kutta_with_outputs(
        &mut model,
        array![0.0].view(),
        array![0.0].view(),
        Some(array![[1.0]].view()),
        &IntegrationOptions::default(),
        AuxiliaryOutputPolicy::Required,
    )
    .unwrap();
    assert_eq!(single.evaluations, 0);
    assert_eq!(single.output_evaluations, 1);
    assert_eq!(single.outputs.unwrap(), array![[1.0]]);
}
use ndarray::{Array1, ArrayView1, array};

/// All built-in tableaux reproduce constant held inputs on an irregular time grid.
#[test]
fn integration_holds_external_inputs_and_preserves_initial_rows() {
    for method in [
        RungeKuttaMethod::ForwardEuler,
        RungeKuttaMethod::Heun,
        RungeKuttaMethod::Midpoint,
        RungeKuttaMethod::ThirdOrder,
        RungeKuttaMethod::FourthOrder,
        RungeKuttaMethod::ThreeEighths,
        RungeKuttaMethod::DormandPrince5,
    ] {
        let tableau = method.tableau();
        RungeKuttaTableau::new(
            tableau.coefficients().clone(),
            tableau.weights().clone(),
            tableau.nodes().clone(),
        )
        .unwrap();
        let mut model =
            |_: ArrayView1<'_, f64>, input: ArrayView1<'_, f64>, _: f64| Ok(array![input[0]]);
        let options = IntegrationOptions {
            method,
            retain_stage_history: true,
            ..Default::default()
        };
        let result = integrate_ode_runge_kutta(
            &mut model,
            array![0.0, 0.2, 0.5].view(),
            array![0.0].view(),
            Some(array![[1.0], [2.0], [10.0]].view()),
            &options,
        )
        .unwrap();
        assert!((result.states[(2, 0)] - 0.8).abs() < 1e-13);
        assert_eq!(result.states[(0, 0)], 0.0);
        assert_eq!(result.evaluations, 2 * tableau.stages());
        assert_eq!(result.history.unwrap().len(), result.evaluations);
    }
}

/// Fourth-order stages use the entire coupled oscillator state and converge under grid refinement.
#[test]
fn fourth_order_resolves_a_coupled_oscillator() {
    let mut oscillator = |state: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>, _: f64| {
        Ok(array![state[1], -state[0]])
    };
    let options = IntegrationOptions {
        method: RungeKuttaMethod::FourthOrder,
        ..Default::default()
    };
    let result = integrate_ode_runge_kutta(
        &mut oscillator,
        Array1::linspace(0.0, 1.0, 101).view(),
        array![1.0, 0.0].view(),
        None,
        &options,
    )
    .unwrap();
    assert!((result.states[(100, 0)] - 1.0_f64.cos()).abs() < 1e-9);
    assert!((result.states[(100, 1)] + 1.0_f64.sin()).abs() < 1e-9);
    assert_eq!(result.evaluations, 400);
}

/// Budget termination returns complete intervals; malformed tableaux and model outputs fail explicitly.
#[test]
fn integration_budget_and_validation_produce_truthful_results() {
    let mut constant = |_: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>, _: f64| Ok(array![1.0]);
    let options = IntegrationOptions {
        method: RungeKuttaMethod::FourthOrder,
        max_evaluations: Some(5),
        ..Default::default()
    };
    let result = integrate_ode_runge_kutta(
        &mut constant,
        array![0.0, 0.5, 1.0].view(),
        array![0.0].view(),
        None,
        &options,
    )
    .unwrap();
    assert_eq!(
        result.termination,
        IntegrationTermination::EvaluationBudgetExhausted
    );
    assert_eq!(result.times, array![0.0, 0.5]);
    assert_eq!(result.evaluations, 4);
    assert!(RungeKuttaTableau::new(array![[1.0]], array![1.0], array![1.0]).is_err());
    assert!(
        RungeKuttaTableau::new(
            ndarray::Array2::zeros((5, 5)),
            array![f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 1.0],
            Array1::zeros(5)
        )
        .is_err()
    );
    assert!(
        integrate_ode_runge_kutta(
            &mut constant,
            array![0.0, 0.0].view(),
            array![0.0].view(),
            None,
            &options
        )
        .is_err()
    );
    let mut broken = |_: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>, _: f64| Ok(array![f64::NAN]);
    assert!(
        integrate_ode_runge_kutta(
            &mut broken,
            array![0.0, 1.0].view(),
            array![0.0].view(),
            None,
            &options
        )
        .is_err()
    );
}
