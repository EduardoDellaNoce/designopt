//! Protect the member metadata that multi-fidelity and compensation evaluators keep and return.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, DesignEvaluator, EvaluationMetadata, Result};
use designopt_sso::evaluation::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use std::cell::{Cell, RefCell};

/// Return zero performance deficits without physical requirements, with `tag` as the call metadata.
fn tagged(samples: ArrayView2<'_, f64>, tag: &'static str) -> Result<DesignEvaluation> {
    Ok(DesignEvaluation::new(
        Array2::zeros((samples.nrows(), 1)),
        Array2::zeros((samples.nrows(), 0)),
    )?
    .with_metadata(Some(EvaluationMetadata::new(tag))))
}

/// The multi-fidelity result holds the selection mask, the low-call metadata that the decision read, and the
/// high-call metadata. Without a selected row, no high call runs, so the high metadata is `None`.
///
/// Regression: the multi-fidelity evaluator drops the member metadata that DesignOptPy returns.
#[test]
fn multi_fidelity_metadata_carries_both_members_and_the_mask() -> Result<()> {
    for select in [true, false] {
        let seen: RefCell<Option<EvaluationMetadata>> = RefCell::new(None);
        let low = |samples: ArrayView2<'_, f64>| tagged(samples, "low");
        let high = |samples: ArrayView2<'_, f64>| tagged(samples, "high");
        let decision = |samples: ArrayView2<'_, f64>, low: &DesignEvaluation| {
            let metadata = low.metadata().expect("low metadata").clone();
            assert_eq!(metadata.downcast_ref::<&str>(), Some(&"low"));
            *seen.borrow_mut() = Some(metadata);
            Ok(Array1::from_shape_fn(samples.nrows(), |row| {
                select && row == 0
            }))
        };
        let mut evaluator = MultiFidelityEvaluator::new(low, high, decision);
        let result = evaluator.evaluate(array![[0.0], [0.5], [1.0]].view())?;
        let metadata = result
            .metadata()
            .and_then(|value| value.downcast_ref::<MultiFidelityEvaluationMetadata>())
            .expect("multi-fidelity metadata");
        assert_eq!(metadata.is_uncertain, array![select, false, false]);
        let low_metadata = metadata
            .low_fidelity_evaluation_metadata
            .as_ref()
            .expect("low metadata");
        assert!(low_metadata.ptr_eq(seen.borrow().as_ref().expect("decision ran")));
        let high_metadata = metadata
            .high_fidelity_evaluation_metadata
            .as_ref()
            .and_then(|value| value.downcast_ref::<&str>());
        assert_eq!(high_metadata, select.then_some(&"high"));
    }
    Ok(())
}

/// Return a one-row optimizer that always proposes `b = 1`, the valid design of the compensation fixture.
fn propose_one(
    _objective: &mut dyn CompensationObjective,
    _start: ArrayView1<'_, f64>,
    _bounds: &DesignBox,
) -> Result<CompensationSearchResult> {
    Ok(CompensationSearchResult {
        design: array![1.0],
        termination: CompensationSearchTermination::CustomReturned,
        iterations: 0,
    })
}

/// Retained base records and the selected evaluation keep the base metadata of their own call, and the returned
/// evaluation carries the call diagnostics, shared with `diagnostics()`.
///
/// Regression: compensation records drop the base metadata, or the returned evaluation hides the call cost.
#[test]
fn compensation_records_keep_the_base_metadata() -> Result<()> {
    let calls = Cell::new(0_usize);
    let base = |samples: ArrayView2<'_, f64>| {
        let call = calls.get();
        calls.set(call + 1);
        Ok(DesignEvaluation::new(
            Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| 1.0 - samples[[row, 1]]),
            Array2::zeros((samples.nrows(), 0)),
        )?
        .with_metadata(Some(EvaluationMetadata::new(call))))
    };
    let options = CompensationOptions {
        initial_design: Some(array![0.0]),
        use_center: false,
        use_closest: false,
        retention: CompensationRetention {
            base_evaluations: true,
            evaluations: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let space = CompensationSpace::new(vec![true, false], array![0.0], array![1.0])?;
    let mut evaluator = CompensationEvaluator::with_optimizer(base, space, options, propose_one)?;
    let result = evaluator.evaluate(array![[0.25]].view())?;
    let diagnostics = evaluator.diagnostics().expect("diagnostics");
    let sample = &diagnostics.samples[0];
    let records = sample
        .base_evaluation_records_optimization
        .as_ref()
        .expect("base records");
    assert_eq!(records.len(), 1);
    // Call 0 evaluates the start, and call 1 verifies the proposal.
    let record_call = records[0]
        .evaluation_metadata
        .as_ref()
        .and_then(|value| value.downcast_ref::<usize>());
    assert_eq!(record_call, Some(&1));
    let selected_call = sample
        .selected_evaluation
        .as_ref()
        .and_then(|value| value.metadata())
        .and_then(|value| value.downcast_ref::<usize>());
    assert_eq!(selected_call, Some(&1));
    let returned = result
        .metadata()
        .and_then(|value| value.downcast_ref::<CompensationDiagnostics>())
        .expect("compensation diagnostics");
    assert_eq!(
        returned.number_of_evaluations,
        diagnostics.number_of_evaluations
    );
    assert!(std::ptr::eq(returned, diagnostics));
    Ok(())
}

/// With batched starts, a callback derives the metadata of each start from the call metadata and its row.
/// The selected start keeps that result; without the callback a batched start has no metadata.
///
/// Regression: batched starts lose the base metadata that DesignOptPy keeps.
#[test]
fn batched_starts_keep_row_metadata_through_the_callback() -> Result<()> {
    for with_callback in [true, false] {
        let calls = Cell::new(0_usize);
        // A row-independent base model: the deficit of each row depends on that row only.
        let base = |samples: ArrayView2<'_, f64>| {
            let call = calls.get();
            calls.set(call + 1);
            Ok(DesignEvaluation::new(
                Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| 1.0 - samples[[row, 1]]),
                Array2::zeros((samples.nrows(), 0)),
            )?
            .with_metadata(Some(EvaluationMetadata::new(call))))
        };
        // The starts are the given start b = 0 (row 0) and the additional start b = 1 (row 1).
        let options = CompensationOptions {
            initial_design: Some(array![0.0]),
            additional_starts: vec![array![1.0]],
            use_center: false,
            use_closest: false,
            do_not_optimize_if_initial_is_valid: false,
            batch_start_evaluation: true,
            maximum_optimizations: Some(0),
            retention: CompensationRetention {
                designs: true,
                evaluations: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let space = CompensationSpace::new(vec![true, false], array![0.0], array![1.0])?;
        let mut evaluator = CompensationEvaluator::new(base, space, options)?;
        let mut derive = |call: &EvaluationMetadata, row: usize| {
            let call = *call.downcast_ref::<usize>().expect("call number");
            Ok(Some(EvaluationMetadata::new((call, row))))
        };
        let mut callbacks = CompensationCallbacks {
            start_batch_row_metadata: with_callback.then_some(
                &mut derive
                    as &mut dyn FnMut(
                        &EvaluationMetadata,
                        usize,
                    ) -> Result<Option<EvaluationMetadata>>,
            ),
            ..Default::default()
        };
        evaluator.evaluate_with_callbacks(array![[0.25]].view(), &mut callbacks)?;
        assert_eq!(calls.get(), 1, "one base call evaluates both starts");
        let sample = &evaluator.diagnostics().expect("diagnostics").samples[0];
        assert_eq!(sample.b_space_selected, Some(array![1.0]));
        let selected = sample
            .selected_evaluation
            .as_ref()
            .expect("selected evaluation")
            .metadata();
        if with_callback {
            let pair = selected.and_then(|value| value.downcast_ref::<(usize, usize)>());
            assert_eq!(pair, Some(&(0, 1)));
        } else {
            assert!(selected.is_none());
        }
    }
    Ok(())
}
