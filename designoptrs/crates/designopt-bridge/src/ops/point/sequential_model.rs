//! Bind the sequential scalar searches and preserve the observed constraint witness.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::rc::Rc;

use super::dividing_rectangles::solve_global;
use super::subplex::options_from_value;
use super::support::*;
use crate::{Args, BridgeError, BridgeResult, Param, ParamKind as K, Registry, Value};
use designopt_point::radial_basis_optimization::{
    RadialBasisCandidates, RadialBasisIteration, RadialBasisOptions, radial_basis_optimization,
};
use designopt_point::random_forest_optimization::{
    RandomForestIteration, RandomForestOptions, random_forest_optimization,
};
use designopt_point::sequential_model::SequentialModelResult;
use designopt_point::tree_parzen_estimator::{
    TreeParzenEstimatorIteration, TreeParzenEstimatorOptions, tree_parzen_estimator,
};

named_enum!(RadialBasisCandidates {
    "global-local" => GlobalLocal, "dycors" => Dycors
});
option_record!(RadialBasisOptions, "RadialBasisOptions" {
    candidates, initial_evaluations, candidate_count, perturbation_scale,
    max_iterations, max_evaluations, seed, retain_history, history_stride, history_limit
});
option_record!(TreeParzenEstimatorOptions, "TreeParzenEstimatorOptions" {
    gamma, n_startup, n_candidates, multivariate, max_evaluations, max_iterations,
    seed, retain_history, history_stride, history_limit, retain_candidates
});
option_record!(RandomForestOptions, "RandomForestOptions" {
    initial_evaluations, n_trees, random_candidates, local_starts, local_steps, random_interval,
    max_iterations, max_evaluations, seed, retain_history, history_stride, history_limit
});

evidence_record!(RadialBasisIteration);
evidence_record!(TreeParzenEstimatorIteration);
evidence_record!(RandomForestIteration);
evidence_record!(
    SequentialModelResult<RadialBasisIteration>,
    final_constraints
);
evidence_record!(
    SequentialModelResult<TreeParzenEstimatorIteration>,
    final_constraints
);
evidence_record!(
    SequentialModelResult<RandomForestIteration>,
    final_constraints
);

pub(super) fn radial_options_from_value(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<RadialBasisOptions> {
    options_from_value(record, callbacks, |o: &mut RadialBasisOptions, policy| {
        o.evaluation = policy;
    })
}

pub(super) fn parzen_options_from_value(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<TreeParzenEstimatorOptions> {
    options_from_value(
        record,
        callbacks,
        |o: &mut TreeParzenEstimatorOptions, policy| {
            o.evaluation = policy;
        },
    )
}

pub(super) fn forest_options_from_value(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<RandomForestOptions> {
    options_from_value(record, callbacks, |o: &mut RandomForestOptions, policy| {
        o.evaluation = policy;
    })
}

const CONTINUOUS: &[Param] = &[
    p("objective", K::Callback),
    p("bounds", K::Object),
    k("initial_design", K::Any, "None"),
    k("constraints", K::Any, "None"),
    k("nonfinite_policy", K::Text, "error"),
    k("inequality_tolerances", K::Any, "None"),
    k("equality_tolerances", K::Any, "None"),
    k("options", K::Any, "None"),
    k("progress", K::Any, "None"),
    k("vectorized", K::Bool, "False"),
];

const MIXED: &[Param] = &[
    p("objective", K::Callback),
    p("bounds", K::Object),
    k("initial_design", K::Any, "None"),
    k("constraints", K::Any, "None"),
    k("nonfinite_policy", K::Text, "error"),
    k("inequality_tolerances", K::Any, "None"),
    k("equality_tolerances", K::Any, "None"),
    k("integer_variables", K::Any, "None"),
    k("options", K::Any, "None"),
    k("progress", K::Any, "None"),
    k("vectorized", K::Bool, "False"),
];

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "radial_basis_optimization",
        CONTINUOUS,
        "Minimize scalar merit in a finite continuous box. The cubic interpolant balances predicted merit and distance to observations. Set options.candidates to global-local or dycors. Supplied initial_design rows precede sampled rows. With vectorized=True each callback receives a matrix and returns one objective or constraint record per row. Set options.evaluation for constraint terms. Return True from progress to stop after a trial. The result includes observed merits, signed leave-one-out errors in history and counts. A budget stop gives no optimality certificate.",
        |args, context| {
            solve_global(
                args,
                context,
                radial_options_from_value,
                radial_basis_optimization,
            )
        },
    );
    add(
        registry,
        "tree_parzen_estimator",
        MIXED,
        "Minimize scalar merit by comparing bounded densities above and below a quantile. The finite box can include zero-based integer_variables. Supplied initial_design rows count toward options.n_startup. Set options.gamma for the split and options.multivariate for joint sampling. With vectorized=True each callback receives a matrix and returns one objective or constraint record per row. Set options.evaluation for constraint terms. Return True from progress to stop after a trial. The result includes observations, trial history with optional candidates and log ratios, and counts. A budget stop gives no optimality certificate.",
        |args, context| {
            solve_global(
                args,
                context,
                parzen_options_from_value,
                tree_parzen_estimator,
            )
        },
    );
    add(
        registry,
        "random_forest_optimization",
        MIXED,
        "Minimize scalar merit in a finite box using expected improvement under a regression forest. Set integer_variables to zero-based indices. Supplied initial_design rows precede sampled rows. Set options.n_trees for the ensemble size and options.random_interval for trials without a model. With vectorized=True each callback receives a matrix and returns one objective or constraint record per row. Set options.evaluation for constraint terms. Return True from progress to stop after a trial. The result includes observations, trial history with optional predictions, and counts. A budget stop gives no optimality certificate.",
        |args, context| {
            solve_global(
                args,
                context,
                forest_options_from_value,
                random_forest_optimization,
            )
        },
    );
}
