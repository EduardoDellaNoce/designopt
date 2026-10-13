"""Test shared solution space optimization (SSO) trace retention and metrics.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso._iteration import _common_metric_fields, _retained_fields
from designopt.sso.models import (
    BoxSsoOptions,
    ComponentSsoOptions,
    DesignEvaluation,
    DesignLabels,
    OptimizationPhase,
    SsoIterationRecord,
)


@pytest.mark.parametrize("option_type", [BoxSsoOptions, ComponentSsoOptions])
@pytest.mark.parametrize(
    ("flags", "retained"),
    [
        ({}, set()),
        ({"save_samples": True}, {"evaluated_samples"}),
        ({"save_evaluated_samples": True}, {"evaluated_samples"}),
        ({"save_design_score": True}, {"design_score"}),
        ({"save_is_good_performance": True}, {"is_good_performance"}),
        ({"save_is_physically_feasible": True}, {"is_physically_feasible"}),
        ({"save_is_acceptable": True}, {"is_acceptable"}),
        ({"save_is_useful": True}, {"is_useful"}),
        ({"save_evaluation_output": True}, {"evaluation_output"}),
        ({"save_evaluation": True}, {"evaluation", "evaluation_output"}),
        (
            {"save_labels": True},
            {
                "labels",
                "design_score",
                "is_good_performance",
                "is_physically_feasible",
                "is_acceptable",
                "is_useful",
            },
        ),
    ],
)
def test_retention_flags_select_only_requested_observations(
    option_type: type[BoxSsoOptions] | type[ComponentSsoOptions],
    flags: dict[str, bool],
    retained: set[str],
) -> None:
    """Grouped and individual controls preserve absent data as None."""
    samples = np.array([[0.2], [0.8]])
    evaluation = DesignEvaluation(np.array([[-0.1], [0.3]]), np.empty((2, 0)), {"cost": [2, 3]})
    labels = DesignLabels(
        np.array([-0.1, 0.3]),
        np.array([True, False]),
        np.array([True, True]),
        np.array([True, False]),
        np.array([True, True]),
    )
    values = _retained_fields(samples, evaluation, labels, option_type(**flags))
    expected = {
        "evaluated_samples": samples,
        "evaluation": evaluation,
        "labels": labels,
        "evaluation_output": evaluation.metadata,
        "design_score": labels.score,
        "is_good_performance": labels.is_good_performance,
        "is_physically_feasible": labels.is_physically_feasible,
        "is_acceptable": labels.is_acceptable,
        "is_useful": labels.is_useful,
    }
    for name, value in expected.items():
        if name not in retained:
            assert values[name] is None
        elif isinstance(value, np.ndarray):
            if value.dtype.kind == "f":
                np.testing.assert_allclose(values[name], value, atol=1e-12)
            else:
                np.testing.assert_array_equal(values[name], value)
        elif name == "evaluation":
            np.testing.assert_allclose(
                values[name].performance_deficit, [[-0.1], [0.3]], atol=1e-12
            )
        elif name == "labels":
            np.testing.assert_allclose(values[name].score, [-0.1, 0.3], atol=1e-12)
        else:
            np.testing.assert_array_equal(values[name]["cost"], [2, 3])


def test_record_constructor_snapshots_selected_observations() -> None:
    """One constructor snapshot protects retained samples against caller changes."""
    samples = np.array([[0.2], [0.8]])
    evaluation = DesignEvaluation(np.array([[-0.1], [0.3]]), np.empty((2, 0)))
    labels = DesignLabels(
        np.array([-0.1, 0.3]),
        np.array([True, False]),
        np.array([True, True]),
        np.array([True, False]),
        np.array([True, True]),
    )
    record = SsoIterationRecord(
        phase=OptimizationPhase.CONSOLIDATION,
        growth_rate=0.1,
        number_evaluated_samples=2,
        number_good_designs=1,
        number_physically_feasible_designs=2,
        number_acceptable_and_useful_designs=1,
        number_acceptable_designs=1,
        number_useful_designs=2,
        measure_before_trim=2.0,
        measure_after_trim=1.0,
        purity=0.5,
        **_retained_fields(
            samples, evaluation, labels, BoxSsoOptions(save_samples=True, save_labels=True)
        ),
    )
    samples[:] = 9
    np.testing.assert_allclose(record.evaluated_samples, [[0.2], [0.8]], atol=1e-12)
    np.testing.assert_allclose(record.design_score, [-0.1, 0.3], atol=1e-12)
    assert not record.evaluated_samples.flags.writeable
    assert not record.design_score.flags.writeable
    metrics = _common_metric_fields((record,), 4.0)
    np.testing.assert_allclose(metrics["normalized_measure"], [0.25], atol=1e-12)
    assert metrics["index_exploration_start"] is None
    assert metrics["index_consolidation_start"] == 0
