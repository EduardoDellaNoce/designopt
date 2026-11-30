//! Propose new designs with the two line-search samplers, alone and inside top-down learning.
//! From `designoptrs`: `cargo run -p designopt-examples --bin surrogate_line_search_samplers`.
//!
//! Problem: the response `y = x_1^2 + x_2` is defined on the design space `[-1, 1]^2`. The requirement is
//! `0.2 <= y <= 0.8` (lower limit 0.2, upper limit 0.8). The lesson draws 12 training designs uniformly in the design
//! space and fits a full quadratic polynomial surrogate (degree 2 in two variables: the terms
//! `1, x_1, x_2, x_1^2, x_1 x_2, x_2^2`).
//!
//! Analytic reference: the quadratic basis contains `x_1^2` and `x_2`, and the training data are exact, so the fitted
//! surrogate reproduces `y` to rounding error. The predicted boundary therefore equals the true boundary: the two
//! curves `x_2 = 0.2 - x_1^2` and `x_2 = 0.8 - x_1^2` inside the box. In general a surrogate boundary differs from the
//! true boundary, and the samplers follow the surrogate.
//!
//! The lesson makes three calls:
//!
//! 1. `sample_limit_line_search` proposes one design on the predicted boundary, where the predicted response reaches
//!    0.2 or 0.8.
//! 2. `sample_exploration_line_search` proposes one design inside the predicted region `[0.2, 0.8]`, far from the
//!    training designs. Its result states whether the design is in the requested region and whether the sampler used
//!    a fallback.
//! 3. `train_learning_workflow` with `ScheduledTopDownStrategy` runs top-down active learning on the same response,
//!    with the limit line-search sampler as its `limit_selector` in place of the default limit sampler: 12 initial
//!    evaluations and 3 rounds. Top-down active learning fits a surrogate, proposes new designs near the requirement
//!    limits, evaluates them, and refits.
//!
//! Theory: a line search moves along one direction from a start design and brackets the point where the predicted
//! response crosses a limit. Each pair of a start and a direction is a ray. The limit sampler starts at training
//! designs that meet the requirement (at all training designs when none does), searches random directions in both
//! senses, and keeps the endpoints. A normalized-margin cutoff keeps the endpoints near a limit; the maximin rule, the
//! largest distance to the nearest training design, then picks one. Its proposals lie on the predicted boundary, where a
//! new evaluation best tests the classification of the surrogate. The exploration sampler places its proposal at a
//! random point of the chord between the two crossings of a ray, so the proposal lies inside the predicted region. If no
//! chord point is in the region, it returns the point of largest regional margin and reports a fallback. Both samplers
//! use only the surrogate, so their proposals are as accurate as the current fit. Each ray costs one bracketed line
//! search, so the work grows with the ray count.
//!
//! Standalone calls and trainer calls differ in one rule. The two direct calls allow repeated designs and receive an
//! empty evaluation ledger (the list of known designs). Inside the trainer each sampler call receives the evaluation
//! ledger with repeated evaluations disallowed, so it excludes the known designs.
//!
//! Evaluation count: with the default cadence, rounds 1 and 2 are combined-limit rounds (one proposal for the whole
//! interval), and round 3 is an individual-limit round (one proposal for the upper limit, then one for the lower
//! limit). With novel proposals the run evaluates `12 + 1 + 1 + 2 = 16` designs; a round whose proposals are all known
//! evaluates fewer.
//!
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//! `--help` lists the options.
//! The lesson draws no figure. It uses seed 6 of a `ChaCha8Rng`, the seed of the DesignOptPy lesson. Native seeds do not
//! reproduce NumPy samples, so the printed designs differ from the DesignOptPy run.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, sample_box};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_surrogate::{
    CandidateRequest, LearningRunOptions, LearningSnapshotMode, LearningSnapshotPolicy,
    LearningWorkflowCallbacks, LearningWorkflowInitialization, LearningWorkflowOptions,
    LearningWorkflowSelection, LineSearchSamplingOptions, PolynomialOptions, PolynomialSurrogate,
    PredictionModel, ResponseLimits, SamplingTarget, ScheduledRegionalRequest,
    ScheduledTopDownStrategy, TrainableModel, sample_exploration_line_search,
    sample_limit_line_search, train_learning_workflow,
};
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Lower limit of the requirement `0.2 <= y <= 0.8`.
const LOWER_LIMIT: f64 = 0.2;

/// Upper limit of the requirement `0.2 <= y <= 0.8`.
const UPPER_LIMIT: f64 = 0.8;

/// Number of rays (start and direction pairs) of each sampler call, also inside the trainer.
const RAY_COUNT: usize = 200;

/// Number of initial training designs, of the direct calls and of the trainer.
const NUMBER_TRAINING_DESIGNS: usize = 12;

/// Number of top-down rounds.
const ITERATIONS: usize = 3;

/// Return the response `y = x_1^2 + x_2` of each two-column design row, as one column.
fn response(designs: ArrayView2<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((designs.nrows(), 1), |(row, _)| {
        designs[(row, 0)].powi(2) + designs[(row, 1)]
    })
}

/// Return one design as `[x1, x2]` with three decimals, for example `[-0.123, 0.785]`.
fn design_text(design: ArrayView1<'_, f64>) -> String {
    let values: Vec<String> = design.iter().map(|value| format!("{value:.3}")).collect();
    format!("[{}]", values.join(", "))
}

/// Return a new unfitted quadratic polynomial surrogate.
fn quadratic_surrogate() -> PolynomialSurrogate {
    PolynomialSurrogate::new(PolynomialOptions {
        degree: 2,
        ..Default::default()
    })
}

/// Return the largest absolute difference between the predicted and the true response over `designs`.
/// An empty proposal has no difference and gives zero without a prediction call.
fn largest_prediction_error(model: &PolynomialSurrogate, designs: &Array2<f64>) -> Result<f64> {
    if designs.nrows() == 0 {
        return Ok(0.0);
    }
    let predicted = model.predict(designs.view())?.mean;
    let truth = response(designs.view());
    Ok((&predicted - &truth)
        .iter()
        .fold(0.0, |largest: f64, value| largest.max(value.abs())))
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Propose new designs with the two line-search samplers, alone and inside top-down learning.";

/// Fit the quadratic surrogate, call both line-search samplers, and train top-down with the limit sampler.
///
/// Reference result: the surrogate is exact for this response, so the predicted response of each direct proposal
/// equals its true response to rounding error; the limit proposal lies within the normalized cutoff of a limit, at most
/// `0.1 * (0.8 - 0.2) = 0.06` from 0.2 or 0.8. The top-down run evaluates between 12 and 16 designs. The binary returns
/// a numerical error when a direct proposal differs from the truth by more than `1e-8`, when the limit call proposes
/// other than one design, or when the evaluation count leaves `[12, 16]`. The exploration membership and fallback are
/// printed evidence, not checks.
fn main() -> Result<()> {
    let Some(mut run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    // The DesignOptPy counterpart displays INFO records, so the records of the top-down rounds appear here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let mut rng = ChaCha8Rng::seed_from_u64(6);
    let space = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let training = sample_box(&space, NUMBER_TRAINING_DESIGNS, &mut rng)?;
    let mut model = quadratic_surrogate();
    model.fit(training.view(), response(training.view()).view())?;
    say!(
        out,
        "Response y = x1^2 + x2 on [-1, 1]^2 with the requirement {LOWER_LIMIT} <= y <= {UPPER_LIMIT}; a degree-2 \
         polynomial surrogate fitted to {NUMBER_TRAINING_DESIGNS} uniform training designs; {RAY_COUNT} rays per \
         sampler call."
    );

    // Direct calls on measure 0. They keep the standalone default: repeats allowed and an empty evaluation ledger.
    // The ledger is bound first, because a view of a temporary would not outlive the request.
    let no_ledger = Array2::<f64>::zeros((0, 2));
    let request = CandidateRequest {
        model: &model,
        bounds: &space,
        evaluation_ledger: no_ledger.view(),
        allow_repeated_evaluations: true,
        requested_count: 1,
    };
    let target = SamplingTarget {
        output: 0,
        lower: Some(LOWER_LIMIT),
        upper: Some(UPPER_LIMIT),
    };
    let sampler_options = LineSearchSamplingOptions::default();
    let limit = sample_limit_line_search(
        &request,
        &target,
        RAY_COUNT,
        &sampler_options,
        None,
        &mut rng,
    )?;
    let limit_designs = &limit.selection.designs;
    if limit_designs.nrows() == 0 {
        say!(out, "Limit line search proposes no novel design");
    } else {
        say!(
            out,
            "Limit line search proposes {}: predicted y = {:.4}, true y = {:.4}",
            design_text(limit_designs.row(0)),
            model.predict(limit_designs.view())?.mean[(0, 0)],
            response(limit_designs.view())[(0, 0)]
        );
    }
    let exploration = sample_exploration_line_search(
        &request,
        &target,
        RAY_COUNT,
        &sampler_options,
        None,
        &mut rng,
    )?;
    let exploration_designs = &exploration.selection.designs;
    match &exploration.is_in_requested_region {
        Some(membership) if exploration_designs.nrows() > 0 => {
            // The exploration call always reports the fallback; `None` would mean no report, which is not false.
            let fallback = exploration
                .selection
                .used_region_fallback
                .map_or_else(|| "unavailable".to_owned(), |used| used.to_string());
            say!(
                out,
                "Exploration line search proposes {}: predicted y = {:.4}, true y = {:.4}, in requested region: {}, \
                 fallback used: {fallback}",
                design_text(exploration_designs.row(0)),
                model.predict(exploration_designs.view())?.mean[(0, 0)],
                response(exploration_designs.view())[(0, 0)],
                membership[0]
            );
        }
        _ => say!(out, "Exploration line search proposes no novel design"),
    }

    // Top-down learning with the limit line-search sampler in place of the default limit selector. Inside the
    // trainer each sampler call receives the evaluation ledger and excludes the known designs.
    let mut limit_selector = |request: &ScheduledRegionalRequest<'_, '_>,
                              rng: &mut dyn RngCore|
     -> Result<LearningWorkflowSelection> {
        Ok(sample_limit_line_search(
            request.base,
            request.target,
            RAY_COUNT,
            &sampler_options,
            None,
            rng,
        )?
        .into())
    };
    // The default cadences stay: individual limits every third round, no pure exploration.
    let mut strategy =
        ScheduledTopDownStrategy::new(ResponseLimits::broadcast(LOWER_LIMIT, UPPER_LIMIT, 1)?);
    strategy.limit_selector = Some(&mut limit_selector);
    // The lesson reads no model snapshot. The default `FullModels` policy would need a model snapshotter.
    let workflow_options = LearningWorkflowOptions {
        run: LearningRunOptions {
            iterations: ITERATIONS,
            initial_evaluations: NUMBER_TRAINING_DESIGNS,
            ..Default::default()
        },
        snapshot: LearningSnapshotPolicy {
            mode: LearningSnapshotMode::MetricsOnly,
            ..Default::default()
        },
        ..LearningWorkflowOptions::top_down()
    };
    // The turbofish names the model type of the callbacks; the parameter and round-state payloads stay `()`.
    let training_run = train_learning_workflow(
        || Ok(quadratic_surrogate()),
        |designs: ArrayView2<'_, f64>| Ok(response(designs)),
        &space,
        LearningWorkflowInitialization::Sample { region: None },
        &mut strategy,
        &workflow_options,
        &mut LearningWorkflowCallbacks::<PolynomialSurrogate>::default(),
        &mut rng,
    )?;
    match &training_run.history {
        // Every round of this strategy is a limit round, because it schedules no exploration.
        Some(history) => {
            for round in history {
                let selected = if round.designs.nrows() == 0 {
                    "no novel design".to_owned()
                } else {
                    let designs: Vec<String> =
                        round.designs.rows().into_iter().map(design_text).collect();
                    designs.join(", ")
                };
                say!(
                    out,
                    "Top-down round {} (limit): {selected}",
                    round.iteration
                );
            }
        }
        None => say!(
            out,
            "Top-down round records: unavailable (history not retained)"
        ),
    }
    say!(
        out,
        "Top-down training with the limit line search evaluated {} designs: {NUMBER_TRAINING_DESIGNS} initial \
         designs and {} proposals in {} completed rounds.",
        training_run.evaluated_rows,
        training_run
            .evaluated_rows
            .saturating_sub(NUMBER_TRAINING_DESIGNS),
        training_run.completed_rounds
    );

    let exact_proposals = largest_prediction_error(&model, limit_designs)? <= 1e-8
        && largest_prediction_error(&model, exploration_designs)? <= 1e-8;
    let one_limit_proposal = limit_designs.nrows() == 1;
    let evaluation_count = (NUMBER_TRAINING_DESIGNS..=16).contains(&training_run.evaluated_rows);
    if !exact_proposals || !one_limit_proposal || !evaluation_count {
        return Err(DesignOptError::Numerical(
            "surrogate_line_search_samplers did not propose one exact limit design or did not evaluate 12 to 16 \
             designs; inspect the printed evidence"
                .into(),
        ));
    }
    out.finish()
}
