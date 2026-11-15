# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect the optional X-Ray session evaluation in batches that span projection pairs."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_array_equal

from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession


def test_batches_across_pairs_cut_evaluator_calls_and_keep_the_worst_criterion_result() -> None:
    """Evaluate three pairs in one call and give the samples and labels of the per-pair loop.

    Returns
    -------
    None
        Assertions protect the call counts, the equal samples, deficits, and labels, including
        those of the transposed pair, and the evaluator row count.

    Regression: a batched mode that changes the samples or labels of a row-independent model
    with the worst criterion, evaluates a transposed pair, or keeps one call per pair.

    Notes
    -----
    Three pairs need new samples and ``(1, 0)`` takes the samples of ``(0, 1)``. With four
    samples per pair and a batch size of 12, the per-pair loop makes three calls and the
    batched mode one call. The samples are drawn in pair order in both modes.
    """
    results = {}
    calls = {}
    for batch in (False, True):
        count = [0]

        def model(samples: np.ndarray, count: list[int] = count) -> np.ndarray:
            """Return the first coordinate of each row and count the calls."""
            count[0] += 1
            return samples[:, :1]

        domain = XRayDomain(
            model,
            tuple(DesignVariable(name, 0.0, 1.0, 0.2, 0.8) for name in ("x", "y", "z")),
            (QuantityOfInterest("q", upper=0.5),),
            desired_pairs=((0, 1), (0, 2), (1, 2), (1, 0)),
            number_samples_per_plot=4,
            batch_across_pairs=batch,
        )
        results[batch] = XRaySession(domain).compute_projections(
            rng=7, maximum_evaluation_batch_size=12
        )
        calls[batch] = count[0]
    assert calls == {False: 3, True: 1}
    for old, new in zip(results[False].projections, results[True].projections, strict=True):
        assert_array_equal(new.samples, old.samples)
        assert_array_equal(new.performance_deficit, old.performance_deficit)
        assert_array_equal(new.is_good, old.is_good)
        assert_array_equal(new.requirement_violated, old.requirement_violated)
    assert results[True].work_plan.evaluation_count == 12
