# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect stored X-Ray evidence, panel selection, and bounded trimming behavior."""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import replace
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core import DeficitScoringPolicy, DesignEvaluation
from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.core.geometry import Box
from designoptpy.sso import BoxSsoOptions, TrimmingOrderMode, TrimmingPasses
from designoptpy.sso._xray_stored import XRayStoredBoxResult
from designoptpy.sso.box import trimming_order
from designoptpy.sso.plotting import evaluate_selective_projection
from designoptpy.sso.xray import (
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRaySampleData,
    XRaySession,
)


def _stored_domain() -> XRayDomain:
    """Return four named observations with unequal selective panel counts.

    The function takes no inputs. The domain has three variables, finite design rows, direct
    performance and physical measures, and a narrow solution box. The last performance row is
    rejected.
    """
    return XRayDomain(
        variables=tuple(DesignVariable(name, 0, 1, 0.4, 0.6) for name in ("x", "y", "z")),
        quantities_of_interest=(QuantityOfInterest("mass", upper=1),),
        desired_pairs=((0, 1), (0, 2), (1, 2)),
        sample_data=XRaySampleData(
            np.asarray([[0.1, 0.2, 0.5], [0.8, 0.9, 0.5], [0.9, 0.2, 0.7], [0.1, 0.9, 0.8]]),
            np.asarray([[0.5], [2], [0.4], [np.inf]]),
            np.asarray([[0], [0], [1], [0]]),
            ("x", "y", "z"),
            ("mass",),
        ),
    )


def test_stored_panels_keep_input_row_indices_without_sampling() -> None:
    """Protect panel filtering, empty panels, raw values, and zero evaluator work."""
    domain = _stored_domain()

    def forbidden_sampler(*args: object, **kwargs: object) -> Never:
        """Fail if stored projection computation attempts any sampling."""
        raise AssertionError("stored observations must not call a sampler")

    domain.sampling_method = forbidden_sampler
    session = XRaySession(domain)
    projections = session.evaluate_projections(rng=4)
    assert [len(panel.samples) for panel in projections] == [2, 0, 0]
    metadata = projections[0].evaluation_metadata
    assert isinstance(metadata, Mapping)
    assert_array_equal(metadata["source_row_indices"], [0, 1])
    assert_allclose(metadata["performance_measure"], [[0.5], [2]])
    assert_array_equal(projections[0].is_good, [True, False])
    assert projections[1].performance_deficit is not None
    assert projections[1].performance_deficit.shape == (0, 1)
    assert session.projection_result is not None
    assert session.projection_result.work_plan.evaluation_count == 0
    assert session.projection_result.work_plan.per_pair_counts == (2, 0, 0)
    assert session.is_current()
    with pytest.raises(ValueError, match="number_samples"):
        session.evaluate_projections(number_samples=2)


def test_stored_freshness_follows_the_stored_values_through_the_declared_digest() -> None:
    """Protect stored-data freshness after the digest moved into the sample record.

    Regression: a freshness check misses a change of the stored observations.

    Notes
    -----
    An equal copy of the observations has the same digest, so the projections stay current.
    One changed measure changes the digest.
    """
    domain = _stored_domain()
    session = XRaySession(domain)
    session.evaluate_projections(rng=0)
    original = domain.sample_data
    assert original is not None
    domain.sample_data = replace(original)
    assert session.is_current()
    changed = original.performance_measures.copy()
    changed[0, 0] = 0.25
    domain.sample_data = replace(original, performance_measures=changed)
    assert session.result_configuration_status()["inputs_changed"]
    domain.sample_data = original
    assert session.is_current()


def test_stored_freshness_detects_an_edit_made_while_writes_were_enabled() -> None:
    """Protect stored-data freshness against an edit followed by a restored read-only flag.

    Regression: the cached digest reports changed stored observations as verified matches.

    Notes
    -----
    A constructed record refuses to enable writes on its arrays or their views, so its cached
    digest cannot go stale. A copy restored by ``pickle`` holds ordinary read-only arrays.
    An edit through such an array, after which the read-only flag returns, must still make
    the retained projections stale.
    """
    domain = _stored_domain()
    session = XRaySession(domain)
    session.evaluate_projections(rng=0)
    original = domain.sample_data
    assert original is not None
    for array in (original.performance_measures, original.performance_measures[:, :1]):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    restored = pickle.loads(pickle.dumps(original))
    domain.sample_data = restored
    assert session.is_current()
    measures = restored.performance_measures
    measures.setflags(write=True)
    measures[0, 0] = 2.0
    measures.setflags(write=False)
    status = session.result_configuration_status()
    assert status["inputs_changed"]
    assert not status["inputs_match"]


def test_stored_panels_select_the_rows_of_the_sampled_panel_bounds() -> None:
    """Protect the stored panel rule: displayed coordinates in the space, others in the box.

    Regression: the one-pass panel selection gives other rows or counts than the bound rule.

    Notes
    -----
    Random rows on ``[-0.2, 1.2]`` lie outside the unit design space and outside the
    solution box ``[0.3, 0.7]`` in zero to four coordinates, so every case of the rule occurs.
    The expected rows apply the bounds of a sampled panel to each pair directly.
    """
    generator = np.random.default_rng(5)
    designs = generator.uniform(-0.2, 1.2, (400, 4))
    names = ("a", "b", "c", "d")
    domain = XRayDomain.from_sample_data(
        XRaySampleData(designs, designs[:, :1], None, names, ("q",)),
        design_space=np.array([[0.0] * 4, [1.0] * 4]),
        solution_box=np.array([[0.3] * 4, [0.7] * 4]),
    )
    pairs = [(i, j) for i in range(4) for j in range(4) if i != j]
    session = XRaySession(domain)
    projections = session.evaluate_projections(pairs=pairs)
    for pair, projection in zip(pairs, projections, strict=True):
        lower, upper = np.full(4, 0.3), np.full(4, 0.7)
        lower[list(pair)], upper[list(pair)] = 0.0, 1.0
        expected = np.flatnonzero(np.all((designs >= lower) & (designs <= upper), axis=1))
        metadata = projection.evaluation_metadata
        assert isinstance(metadata, Mapping)
        assert_array_equal(metadata["source_row_indices"], expected)
    assert session.projection_result is not None
    assert session.projection_result.work_plan.per_pair_counts == tuple(
        len(item.samples) for item in projections
    )


def test_stored_default_bounds_use_the_range_or_a_half_width_for_a_constant_column() -> None:
    """A varying column gets 2 percent per end, and a constant one a half-width.

    No inputs. No return value.

    Notes
    -----
    Column one holds only 10, so its half-width is ``max(10, 1) / 2``. A range wider than the
    largest float must keep finite bounds.

    Regression: Prevents a narrow default interval around a constant column.
    """
    domain = XRayDomain.from_sample_data(
        XRaySampleData(np.array([[10.0, 0.0], [10.0, 1.0]]), np.array([[0.0], [1.0]]))
    )
    assert_allclose(domain.design_space.lower, [5.0, -0.02])
    assert_allclose(domain.design_space.upper, [15.0, 1.02])
    huge = XRayDomain.from_sample_data(
        XRaySampleData(np.array([[-1e308, 0.0], [1e308, 1.0]]), np.array([[0.0], [1.0]]))
    )
    assert np.all(np.isfinite(huge.design_space.lower))
    assert np.all(np.isfinite(huge.design_space.upper))
    largest = float(np.finfo(float).max)
    with np.errstate(over="raise"):
        at_limit = XRayDomain.from_sample_data(
            XRaySampleData(np.array([[largest, 0.0], [largest, 1.0]]), np.array([[0.0], [1.0]]))
        )
    assert_allclose(at_limit.design_space.lower[0], largest / 2.0)
    assert at_limit.design_space.upper[0] == largest


def test_stored_limits_activation_and_named_reorder_relabel_rows() -> None:
    """Protect raw-column identity and mandatory physical feasibility after record edits."""
    domain = _stored_domain()
    session = XRaySession(domain)
    session.evaluate_projections(rng=0)
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], active=False)])
    domain.set_solution_box(domain.design_space)
    domain.set_design_variables(tuple(reversed(domain.variables)))
    panels = session.evaluate_projections(rng=0)
    metadata = panels[0].evaluation_metadata
    assert isinstance(metadata, Mapping)
    assert_array_equal(metadata["source_row_indices"], [0, 1, 2, 3])
    assert_allclose(panels[0].samples[0], [0.5, 0.2, 0.1])
    assert_array_equal(panels[0].is_good, [True, True, True, False])
    assert_array_equal(panels[0].is_feasible, [True, True, False, True])
    assert_array_equal(panels[0].model_rejected, [False, False, False, True])


def test_stored_optimization_shrinks_valid_extent_and_reports_actual_work() -> None:
    """Protect stored-only trimming, default work caps, and truthful retained row counts."""
    data = XRaySampleData(
        np.asarray([[0.1, 0.2], [0.9, 0.8], [0.5, 0.5], [0.4, 0.3]]),
        np.asarray([[0], [0], [2], [0]]),
        variable_names=("x", "y"),
        quantity_names=("mass",),
    )
    domain = XRayDomain.from_sample_data(data, quantity_upper=1)
    session = XRaySession(domain)
    result = session.optimize(rng=0)
    assert isinstance(result, XRayStoredBoxResult)
    assert result.total_valid_rows == 3
    assert result.number_other_rows == 0
    assert result.number_valid_rows >= 1
    assert result.trimming_complete is True
    assert result.trimming_passes is not None
    assert result.trimming_passes <= 200
    assert result.options.trimming_passes is TrimmingPasses.REDUCED
    assert result.options.maximum_trimming_passes == 200
    assert np.all(result.candidate_box.lower >= result.initial_box.lower)
    assert np.all(result.candidate_box.upper <= result.initial_box.upper)
    assert session.optimization_result is not None
    assert session.optimization_result.work_plan.evaluation_count == 0
    assert session.is_current("optimization")


def test_stored_no_valid_rows_preserves_box_and_previous_results() -> None:
    """Protect atomic failure when current limits admit no valid stored observation."""
    domain = _stored_domain()
    session = XRaySession(domain)
    previous = session.evaluate_projections(rng=0)
    before = domain.solution_box.as_array().copy()
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], upper=-1)])
    with pytest.raises(ValueError, match="No stored row"):
        session.optimize()
    assert_allclose(domain.solution_box.as_array(), before)
    assert session.projections is previous
    assert session.optimization is None


def test_stored_custom_pass_limit_preserves_incomplete_search_signal() -> None:
    """Protect the work-limit signal when a one-pass stored search omits anchor passes."""
    domain = XRayDomain.from_sample_data(
        XRaySampleData(
            np.asarray([[0, 0], [1, 1], [0.5, 0.5]]),
            np.asarray([[0], [0], [1]]),
        ),
        quantity_upper=0.5,
    )
    result = XRaySession(domain).optimize(
        options=BoxSsoOptions(trimming_passes=TrimmingPasses.FULL, maximum_trimming_passes=1)
    )
    assert isinstance(result, XRayStoredBoxResult)
    assert result.trimming_complete is False
    assert result.trimming_passes == 1


def test_supplied_projection_designs_are_evaluated_once_and_keep_empty_panels() -> None:
    """Protect direct model-input projection rows without invoking the projection sampler."""
    samples = np.asarray([[0.1, 0.2, 0.5], [0.9, 0.8, 0.5]])
    calls: list[FloatArray] = []

    def evaluator(points: FloatArray) -> DesignEvaluation:
        """Return one deficit per input row and record the complete evaluated designs."""
        calls.append(points.copy())
        return DesignEvaluation(points[:, :1] - 0.5, np.empty((len(points), 0)))

    def forbidden_sampler(*args: object, **kwargs: object) -> Never:
        """Fail if explicit design rows cause a sampler call."""
        raise AssertionError("explicit designs must not call the sampler")

    panels = evaluate_selective_projection(
        evaluator,
        Box([0.4] * 3, [0.6] * 3),
        Box([0] * 3, [1] * 3),
        desired_pairs=((0, 1), (0, 2)),
        design_samples=samples,
        sampling_method=forbidden_sampler,
        maximum_total_samples=1,
    )
    assert len(calls) == 1
    assert_allclose(calls[0], samples)
    assert [len(panel.samples) for panel in panels] == [2, 0]
    assert isinstance(panels[0].evaluation_metadata, Mapping)
    assert_array_equal(panels[0].evaluation_metadata["source_row_indices"], [0, 1])


def test_supplied_projection_compact_results_keep_source_row_identity() -> None:
    """Protect original-row identity when full design and deficit evidence is omitted."""
    samples = np.asarray([[0.1, 0.2, 0.5], [0.9, 0.8, 0.5]])

    def evaluator(points: FloatArray) -> DesignEvaluation:
        """Return satisfied deficits aligned with the two supplied design rows."""
        return DesignEvaluation(-np.ones((len(points), 1)), np.empty((len(points), 0)))

    panel = evaluate_selective_projection(
        evaluator,
        Box([0.4] * 3, [0.6] * 3),
        Box([0] * 3, [1] * 3),
        desired_pairs=((0, 1),),
        design_samples=samples,
        retain_full_evidence=False,
    )[0]
    assert panel.samples.shape == (2, 2)
    assert panel.performance_deficit is None
    assert isinstance(panel.evaluation_metadata, Mapping)
    assert_array_equal(panel.evaluation_metadata["source_row_indices"], [0, 1])


def test_stored_trimming_order_receives_configured_scores() -> None:
    """Protect configured score ranking without changing deficit-based validity labels."""
    domain = XRayDomain.from_sample_data(
        XRaySampleData(
            np.asarray([[0, 0], [1, 1], [0.5, 0.5]]),
            np.asarray([[0], [0], [1]]),
        ),
        quantity_upper=0.5,
    )
    observed: list[FloatArray] = []

    def orderer(
        is_exclude: object,
        score: object,
        *,
        mode: TrimmingOrderMode,
        rng: np.random.Generator,
    ) -> IntArray:
        """Record the aligned configured scores, then use the ordinary trimming order."""
        observed.append(np.asarray(score).copy())
        return trimming_order(is_exclude, score, mode=mode, rng=rng)

    result = XRaySession(domain).optimize(
        options=BoxSsoOptions(
            performance_scoring=DeficitScoringPolicy(deficit_weight=3, score_bad="worst-case"),
            trimming_orderer=orderer,
            trimming_passes=TrimmingPasses.SINGLE,
        )
    )
    assert isinstance(result, XRayStoredBoxResult)
    assert result.total_valid_rows == 2
    assert len(observed) == 1
    assert observed[0][2] == pytest.approx(3)
