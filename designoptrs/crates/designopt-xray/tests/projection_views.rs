//! Check the projection views and the reuse of samples between equivalent pairs.
//! The matrix view plots every ordered pair, one row per design variable on the vertical axis.
//! Equivalent pairs, with the same two variables in the swapped axis order, share one sample set.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_xray::{
    JobControl, PanelRows, ProjectionResult, ProjectionView, XRayConfig, XRayDomain,
    XRayEvaluation, XRaySession, compute_projections, demo,
};
use ndarray::ArrayView2;

/// Return the demo configuration, with three design variables, in the matrix view.
fn matrix_config(reuse: bool) -> XRayConfig {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 16;
    config.projection_view = ProjectionView::Matrix;
    config.reuse_samples_of_equivalent_pairs = reuse;
    config
}

/// Compute the projections of `domain` and return them with the number of evaluated rows.
fn compute_counting(domain: &XRayDomain) -> (ProjectionResult, usize) {
    let mut rows = 0;
    let mut model = |samples: ArrayView2<'_, f64>,
                     config: &XRayConfig|
     -> designopt_xray::Result<XRayEvaluation> {
        rows += samples.nrows();
        let mut evaluator = designopt_xray::MeasuresEvaluator {
            evaluator: demo::measures,
        };
        designopt_xray::XRayEvaluator::evaluate(&mut evaluator, samples, config)
    };
    let result =
        compute_projections(domain, &mut model, 5, &JobControl::new(30.0).unwrap()).unwrap();
    (result, rows)
}

/// The matrix view plots every ordered pair in rows of one vertical variable. With reuse, each
/// pair evaluates once, and its transposed pair holds the same samples with swapped axes; the
/// session accepts that evidence and rejects a reused pair whose raw measure differs from its
/// source. Without reuse, every pair draws and evaluates its own samples. This protects the plot
/// order of the matrix rows, the evaluation saving, the agreement of the work plan with the
/// evaluated rows, and the rejection of contradictory responses for identical designs.
#[test]
fn matrix_view_orders_rows_by_vertical_variable_and_reuses_equivalent_pairs() {
    let mut session = XRaySession::new(XRayDomain::new(matrix_config(true)).unwrap());
    let (result, rows) = compute_counting(&session.domain);
    let pairs: Vec<[usize; 2]> = result.projections.iter().map(|p| p.pair).collect();
    assert_eq!(pairs, vec![[1, 0], [2, 0], [0, 1], [2, 1], [0, 2], [1, 2]]);
    assert_eq!(rows, 3 * 16);
    assert_eq!(result.work_plan.evaluation_count, rows);
    assert_eq!(result.work_plan.sample_count, 6 * 16);
    let (transposed, original) = (
        result.projections[2].arrays(),
        result.projections[0].arrays(),
    );
    assert_eq!(transposed.samples, original.samples);
    assert_eq!(transposed.performance_deficit, original.performance_deficit);
    let mut contradictory = result.clone();
    let PanelRows::Sampled(arrays) = &mut contradictory.projections[2].rows else {
        panic!("a model projection owns its arrays");
    };
    std::sync::Arc::make_mut(arrays.performance_measure.as_mut().unwrap())[(0, 0)] += 1.0;
    assert!(session.commit_projections(contradictory).is_err());
    session.commit_projections(result).unwrap();

    let (result, rows) = compute_counting(&XRayDomain::new(matrix_config(false)).unwrap());
    assert_eq!(rows, 6 * 16);
    assert_eq!(result.work_plan.evaluation_count, rows);
    assert_ne!(
        result.projections[2].arrays().samples,
        result.projections[0].arrays().samples
    );
}

/// A normal view whose pairs are the matrix pairs describes the same evidence as the matrix
/// view, and sample reuse has no effect without equivalent pairs. This protects against a view
/// or a reuse change that marks current samples as historical although it changes no draw.
#[test]
fn view_and_reuse_enter_the_numerical_identity_only_through_their_draws() {
    let matrix = matrix_config(true);
    let mut normal = matrix.clone();
    normal.projection_view = ProjectionView::Normal;
    normal.desired_pairs = matrix.projection_pairs();
    assert_eq!(
        normal.numerical_configuration().unwrap(),
        matrix.numerical_configuration().unwrap()
    );
    let mut distinct = demo::configuration().unwrap();
    let with_reuse = distinct.numerical_configuration().unwrap();
    distinct.reuse_samples_of_equivalent_pairs = false;
    assert_eq!(distinct.numerical_configuration().unwrap(), with_reuse);
    let mut changed = matrix.clone();
    changed.reuse_samples_of_equivalent_pairs = false;
    assert_ne!(
        changed.numerical_configuration().unwrap(),
        matrix.numerical_configuration().unwrap()
    );
}

/// A saved workbook keeps the view and the reuse choice. This protects the input file option
/// that chooses the first view.
#[test]
fn workbook_keeps_the_projection_view_and_the_reuse_choice() {
    let config = matrix_config(false);
    let workbook = designopt_xray::workbook::configuration_workbook(&config).unwrap();
    let restored = designopt_xray::workbook::configuration_from_workbook(
        &workbook,
        &config.evaluator_id,
        &config.evaluator_version,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(restored.projection_view, ProjectionView::Matrix);
    assert!(!restored.reuse_samples_of_equivalent_pairs);
}

/// The native window shows the matrix view with one row per design variable: three variables
/// give six plots in rows of two. A return to the normal view with the same pairs keeps the
/// samples current and shows the normal grid at once, here one plot per row. This protects the
/// fixed column count of the matrix grid and its release when the user leaves the matrix view.
#[cfg(feature = "gui")]
#[test]
fn native_window_shows_the_matrix_view_in_rows_of_one_variable() {
    let domain = XRayDomain::new(matrix_config(true)).unwrap();
    let (result, _) = compute_counting(&domain);
    let render = |domain: XRayDomain| {
        let mut session = XRaySession::new(domain);
        session.commit_projections(result.clone()).unwrap();
        let mut app = designopt_xray::gui::XRayApp::new(session, demo::registry().unwrap(), 0);
        app.render_headless(1600.0, 1000.0).unwrap()
    };
    let output = render(domain.clone());
    assert_eq!(output.displayed_panels, 6);
    assert_eq!(output.displayed_columns, 2);

    let mut normal = domain.config().clone();
    normal.projection_view = ProjectionView::Normal;
    normal.desired_pairs = domain.config().projection_pairs();
    normal.maximum_number_of_plots_per_row = 1;
    let mut domain = domain;
    domain.replace_config(normal).unwrap();
    let output = render(domain);
    assert_eq!(output.displayed_panels, 6);
    assert_eq!(output.displayed_columns, 1);
}
