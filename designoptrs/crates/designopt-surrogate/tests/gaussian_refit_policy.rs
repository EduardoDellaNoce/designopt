//! Behavior checks for the opt-in Gaussian-process refit policy of append updates.

use designopt_surrogate::*;
use ndarray::{Array2, ArrayView1, ArrayView2, array};

/// Return smooth one-input observations on `[0, 1)`, one row per point.
fn observations(points: usize) -> (Array2<f64>, Array2<f64>) {
    let x = Array2::from_shape_fn((points, 1), |(i, _)| i as f64 / points as f64);
    let y = x.mapv(|v| (6.0 * v).sin());
    (x, y)
}

/// Search two kernels and two trends with two folds, so a family search is cheap but visible.
fn small_search(policy: GaussianRefitPolicy) -> GaussianProcessOptions {
    GaussianProcessOptions {
        kernel_candidates: Some(vec![
            GaussianKernel::SquaredExponential,
            GaussianKernel::Matern52,
        ]),
        basis_candidates: Some(vec![GaussianBasis::Zero, GaussianBasis::Constant]),
        model_selection_folds: 2,
        refit_policy: policy,
        ..Default::default()
    }
}

/// An interval of three keeps the family for two append updates and searches again in the third.
/// A warm start begins the search at the previous fitted length scale.
/// Protects against a refit policy that is ignored, never searches again, or starts from data-based values.
#[test]
fn append_updates_reuse_the_selected_family_between_family_searches() {
    let (x, y) = observations(12);
    let mut model = GaussianProcessSurrogate::new(small_search(GaussianRefitPolicy {
        family_search_interval: 3,
        warm_start: true,
    }));
    model.fit(x.view(), y.view()).unwrap();
    let first = model.diagnostics.as_ref().unwrap().outputs[0].clone();
    assert_eq!(first.model_selection_fit_count, 8);
    assert!(!first.reused_family && !first.warm_started);
    for (update, reused) in [(1, true), (2, true), (3, false)] {
        let previous_length = model.fitted_length_scales().unwrap()[[0, 0]];
        let new_x = array![[0.04 + 0.08 * update as f64]];
        let new_y = new_x.mapv(|v| (6.0 * v).sin());
        model.update(new_x.view(), new_y.view()).unwrap();
        let output = &model.diagnostics.as_ref().unwrap().outputs[0];
        assert_eq!(output.reused_family, reused, "update {update}");
        assert_eq!(output.model_selection_fit_count, if reused { 0 } else { 8 });
        if reused {
            assert!(output.model_selection_scores.is_empty());
            assert_eq!(output.selected_kernel, first.selected_kernel);
            assert_eq!(output.selected_basis, first.selected_basis);
        }
        if output.warm_started {
            let trial = &output.covariance_optimizer.as_ref().unwrap().trials[0];
            assert_eq!(trial.initial_log_parameters[0], previous_length.ln());
        }
        assert!(output.warm_started || output.used_fallback || !reused);
    }
}

/// Fixed hyperparameters run no search, so an update under the warm-start policy reports no warm start.
/// Protects the truth of `warm_started`: it must describe a start that a search used, not only the policy.
#[test]
fn warm_start_flag_stays_false_without_a_hyperparameter_search() {
    let (x, y) = observations(12);
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        optimize_hyperparameters: false,
        ..small_search(GaussianRefitPolicy {
            family_search_interval: 1,
            warm_start: true,
        })
    });
    model.fit(x.view(), y.view()).unwrap();
    let new_x = array![[0.04_f64]];
    let new_y = new_x.mapv(|v| (6.0 * v).sin());
    model.update(new_x.view(), new_y.view()).unwrap();
    assert!(!model.diagnostics.as_ref().unwrap().outputs[0].warm_started);
}

/// A covariance callback has no signal coordinate, so a signal-only search optimizes nothing.
/// Protects the truth of `warm_started` when a callback is installed after a built-in fit: the previous
/// signal deviation can be copied into the options, but no search coordinate starts there.
#[test]
fn warm_start_flag_stays_false_when_the_callback_leaves_no_search_coordinate() {
    let (x, y) = observations(12);
    let mut model = GaussianProcessSurrogate::new(GaussianProcessOptions {
        kernel_candidates: None,
        basis_candidates: None,
        optimize_hyperparameters: false,
        refit_policy: GaussianRefitPolicy {
            family_search_interval: 1,
            warm_start: true,
        },
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let unit_length = |a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
        Ok(Array2::from_shape_fn((a.nrows(), b.nrows()), |(i, j)| {
            let distance = a[[i, 0]] - b[[j, 0]];
            (-0.5 * distance * distance).exp()
        }))
    };
    model = model
        .with_covariance("unit squared exponential", unit_length)
        .unwrap();
    model.options.optimize_hyperparameters = true;
    model.options.optimize_length_scales = false;
    model.options.optimize_noise = false;
    model.options.optimize_shape = false;
    model.options.optimize_signal = true;
    let new_x = array![[0.04_f64]];
    let new_y = new_x.mapv(|v| (6.0 * v).sin());
    model.update(new_x.view(), new_y.view()).unwrap();
    assert!(!model.diagnostics.as_ref().unwrap().outputs[0].warm_started);
}

/// The default policy repeats the complete fit in every append update.
/// Protects against a default that silently reuses the family or warm-starts the search.
#[test]
fn default_append_updates_search_the_family_again() {
    let (x, y) = observations(12);
    let mut model = GaussianProcessSurrogate::new(small_search(GaussianRefitPolicy::default()));
    model.fit(x.view(), y.view()).unwrap();
    let new_x = array![[0.04_f64]];
    let new_y = new_x.mapv(|v| (6.0 * v).sin());
    model.update(new_x.view(), new_y.view()).unwrap();
    let output = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert_eq!(output.model_selection_fit_count, 8);
    assert!(!output.reused_family && !output.warm_started);
}
