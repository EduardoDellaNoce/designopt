"""Check value snapshots, supplied function adapters, scoring policies, and archive lifecycle
behavior.

Input mutations, empty batches, and controlled failures verify independent records and explicit
resource cleanup.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
import pickle
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import (
    DeficitConversionPolicy,
    DeficitScoringPolicy,
    DesignEvaluation,
    FunctionalDesignBatch,
    MappingResult,
    snapshot_value,
)
from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.evaluation import deficit_to_label_score, measure_to_deficit
from designopt.core.functions import evaluate_samples
from designopt.core.geometry.box import Box, grow_box
from designopt.core.io.run_archive import RunArchive
from designopt.core.mapping import CallableMapping, ContinuousVariableMapping, FixedVariableMapping


def test_box_snapshot_survives_source_mutation_and_pickle() -> None:
    """Bounds retain construction values and reject ordinary restored writes.

    Saving objects as bytes is serialization. Python pickle serializes the box; restoring it
    must recreate read-only copies without reconnecting them to the source bounds.
    """
    lower = np.array([0.0, 1.0])
    box = Box(lower, [2.0, 3.0])
    lower[0] = -10.0
    assert_allclose(box.lower, [0.0, 1.0], atol=1e-12)
    restored = pickle.loads(pickle.dumps(box))
    assert restored == box
    with pytest.raises(ValueError):
        restored.upper[0] = 4.0


def test_evaluation_snapshot_retains_explicitly_borrowed_metadata() -> None:
    """Copy deficit arrays into independent snapshots and preserve caller-owned metadata by
    identity.
    """
    deficits = np.array([[-2.0, -np.inf]])
    metadata = {"notes": ["initial"]}
    evaluation = DesignEvaluation(deficits, np.empty((1, 0)), metadata)
    deficits[0, 0] = 8.0
    metadata["notes"].append("later")
    assert_allclose(evaluation.performance_deficit, [[-2.0, -np.inf]], atol=1e-12)
    assert evaluation.metadata is metadata
    restored = pickle.loads(pickle.dumps(evaluation))
    with pytest.raises(ValueError):
        restored.performance_deficit[0, 0] = 9.0


def test_value_record_equality_compares_shape_content_and_opaque_identity() -> None:
    """Equivalent separate arrays compare normally without ambiguous truth values."""
    assert Box([0.0, 1.0], [2.0, 3.0]) == Box([0.0, 1.0], [2.0, 3.0])
    assert Box([0.0, 1.0], [2.0, 3.0]) != Box([0.0, 1.0], [2.0, 4.0])
    assert Box([0.0], [2.0]) != Box([0.0, 0.0], [2.0, 2.0])
    metadata = {"value": 1}
    assert MappingResult([[2.0]], metadata=metadata) == MappingResult([[2.0]], metadata=metadata)
    assert MappingResult([[2.0]], metadata=metadata) != MappingResult(
        [[2.0]], metadata={"value": 1}
    )


@dataclass(frozen=True, slots=True, eq=False)
class NestedEvidence(ImmutableArrayRecord):
    """Store nested values that the caller can change supplied by the test."""

    payload: object


def test_value_record_equality_matches_unavailable_nan_markers_exactly() -> None:
    """NaN sentinels compare alike while different finite content remains unequal."""
    assert NestedEvidence({"factor": float("nan"), "values": np.array([np.nan, 2.0])}) == (
        NestedEvidence({"factor": float("nan"), "values": np.array([np.nan, 2.0])})
    )
    assert NestedEvidence(np.array([np.nan, 2.0])) != NestedEvidence(np.array([np.nan, 3.0]))
    assert NestedEvidence(np.array([np.nan, 2.0])) != NestedEvidence(np.array([2.0, np.nan]))


def test_recursive_snapshot_owns_nested_containers_and_object_array_values() -> None:
    """Nested values that allow changes, called mutable values, are copied and remain read-only
    after restoration. Copying supported nested containers recursively has deep-copy behavior;
    unsupported objects still retain their original identity."""
    source = {"items": [np.array([1.0, 2.0])], "flags": {"ready"}}
    record = NestedEvidence(source)
    source["items"][0][0] = 7.0
    restored = pickle.loads(pickle.dumps(record))
    assert restored == NestedEvidence({"items": [np.array([1.0, 2.0])], "flags": {"ready"}})
    assert isinstance(restored.payload, Mapping)
    items = restored.payload["items"]
    with pytest.raises(ValueError):
        items[0][0] = 5.0
    object_array = np.empty(1, dtype=object)
    object_array[0] = [3.0]
    frozen = snapshot_value(object_array)
    object_array[0].append(4.0)
    assert_allclose(frozen[0], [3.0], atol=1e-12)


@pytest.mark.parametrize("shape", [(0, 2), (3, 0)])
def test_mapping_tuple_preserves_known_empty_channel_axes(shape: tuple[int, int]) -> None:
    """Empty supplied channels keep the same row and output axes as typed results."""
    samples = np.zeros((shape[0], 1))
    mapping = CallableMapping(lambda points: (np.zeros((len(points), 1)), np.empty(shape)))
    result = mapping.response(samples)
    assert result.physical_feasibility is not None
    assert result.physical_feasibility.shape == shape


def test_mapping_rejects_wrong_rows_even_when_supplied_channel_has_no_columns() -> None:
    """Require one response row per design even when the response output group has no columns."""
    mapping = CallableMapping(lambda points: (np.zeros((len(points), 1)), np.empty((2, 0))))
    with pytest.raises(ValueError, match="row"):
        mapping.response(np.zeros((3, 1)))


def test_mapping_tuple_none_preserves_an_unavailable_performance_channel() -> None:
    """Explicit None has the same absence meaning in tuple and typed return forms."""
    mapping = CallableMapping(lambda points: (None, np.ones((len(points), 1))))
    result = mapping.response(np.zeros((2, 1)))
    assert result.performance is None
    assert_allclose(result.physical_feasibility, [[1.0], [1.0]], atol=1e-12)


def test_fixed_mapping_validates_underlying_response_rows() -> None:
    """Expanding fixed columns does not allow an invalid result batch from the supplied function
    through.
    """

    class WrongRows:
        """Return one response row to test rejection of a mismatched batch size."""

        def response(self, points: FloatArray, /) -> MappingResult:
            """Return a deliberately mismatched row count."""
            return MappingResult([[4.0]])

    mapping = FixedVariableMapping(WrongRows(), 2, [0], [3.0])
    with pytest.raises(ValueError, match="row"):
        mapping.response(np.zeros((2, 1)))


@pytest.mark.parametrize("value", [np.complex128(1 + 2j), np.complex128(1)])
def test_mapping_real_boundary_rejects_complex_object_results_and_defaults(value: object) -> None:
    """Complex object storage is rejected before conversion can discard its imaginary part."""
    invalid = np.array([[value]], dtype=object)
    with pytest.raises(ValueError, match="performance"):
        CallableMapping(lambda points: invalid).response([[0.0]])
    with pytest.raises(ValueError, match="default_feasibility"):
        CallableMapping(lambda points: [[1.0]], default_feasibility=invalid).response([[0.0]])


def test_continuous_mapping_accepts_explicit_functional_consumer() -> None:
    """Pass interpolation functions to an object implementing the functional-design response method
    and verify the analytic midpoint response.
    """

    class FunctionalConsumer:
        """Evaluate the sole functional variable at its midpoint."""

        def response(self, designs: FunctionalDesignBatch, /) -> MappingResult:
            """Return one midpoint response per functional design."""
            return MappingResult(np.array([[float(design[0](0.5))] for design in designs]))

    mapping = ContinuousVariableMapping(FunctionalConsumer(), (np.array([0.0, 1.0]),))
    result = mapping.response([[1.0, 3.0], [2.0, 6.0]])
    assert_allclose(result.performance, [[2.0], [4.0]], rtol=1e-12)


def test_scoring_policy_changes_ranking_without_changing_satisfaction() -> None:
    """Worst-case aggregation changes order while deficit-derived labels stay fixed."""
    deficits = [[4.0, 0.0], [3.0, 3.0], [-1.0, -1.0]]
    default_labels, default_score = DeficitScoringPolicy().score(deficits)
    labels, score = DeficitScoringPolicy(score_bad="worst-case").score(deficits)
    assert_array_equal(labels, [False, False, True])
    assert_array_equal(labels, default_labels)
    assert default_score[0] < default_score[1]
    assert score[0] > score[1]
    assert_allclose(score, [4.0, 3.0, -1.0], rtol=1e-12)


def test_conversion_policy_reuses_reference_factors_and_snapshots_weights() -> None:
    """Explicit factors put later batches on the same scale and own source weights."""
    weights = np.array([2.0])
    policy = DeficitConversionPolicy(normalize_with_measure=True, weight=weights)
    _, factors = policy.convert([[2.0], [4.0]])
    weights[0] = 9.0
    fixed = DeficitConversionPolicy(normalization_factor=factors, weight=policy.weight)
    deficit, reused = fixed.convert([[3.0]])
    assert_allclose(deficit, [[3.0]], rtol=1e-12)
    assert_allclose(reused, [2.0], rtol=1e-12)


def test_policy_invalid_domains_are_rejected_before_an_empty_batch() -> None:
    """Policy construction and zero-column calls reject negative divisors and weights."""
    with pytest.raises(ValueError, match="normalization_factor"):
        DeficitConversionPolicy(normalization_factor=-1.0)
    with pytest.raises(ValueError, match="lower"):
        DeficitConversionPolicy(lower_limit=2.0, upper_limit=1.0)
    with pytest.raises(ValueError, match="deficit_weight"):
        DeficitScoringPolicy(deficit_weight=-1.0)
    with pytest.raises(ValueError, match="deficit_weight"):
        deficit_to_label_score(np.empty((0, 0)), -1.0)


@pytest.mark.parametrize("deficits", [np.empty((0, 1)), [[-1.0]], [[1.0]]])
@pytest.mark.parametrize("branch", ["good", "bad"])
def test_scoring_configuration_is_validated_independently_of_data_branch(
    deficits: object,
    branch: str,
) -> None:
    """Absent good/bad subsets cannot conceal an invalid mode or option container."""
    with pytest.raises(ValueError, match=f"score_{branch}"):
        deficit_to_label_score(deficits, **{f"score_{branch}": "invalid"})
    with pytest.raises(TypeError, match=f"score_{branch}_options"):
        deficit_to_label_score(deficits, **{f"score_{branch}_options": "invalid"})


def test_normalized_difference_is_returned_and_absent_limit_is_preserved() -> None:
    """The violation (3 - 1) / 1 is two; an absent upper limit leaves negative infinity."""
    deficits, _ = measure_to_deficit(
        [[3.0, 2.0]], upper_limit=[1.0, np.inf], normalization_factor=[1.0, 1.0]
    )
    assert_allclose(deficits[:, 0], [2.0], rtol=1e-12)
    assert np.isneginf(deficits[:, 1]).all()


def test_difference_outside_float64_range_raises_value_error() -> None:
    """The difference 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308.

    The normalized value 2e308 / 1e308 = 2 would be finite, but the plain formula forms the
    difference first.
    """
    with pytest.raises(ValueError, match="representable"):
        measure_to_deficit([[1e308]], upper_limit=-1e308, normalization_factor=1e308)


def test_box_fixed_volume_zero_growth_and_clipped_growth() -> None:
    """Side lengths 4 and 0.5 give volume 2; a fixed side gives zero.

    Growth 0.1 of the width 20 moves each face of [-1, 1] by 2. Growth 0.6 moves each face by
    12, so clipping returns the containing interval [-10, 10].
    """
    assert_allclose(Box([-2.0, 0.0], [2.0, 0.5]).measure, 2.0, rtol=1e-14)
    assert_allclose(Box([-2.0, 0.0], [2.0, 0.0]).measure, 0.0, rtol=0.0, atol=1e-14)
    containing = Box([-10.0], [10.0])
    current = Box([-1.0], [1.0])
    assert grow_box(current, containing, 0.0) == current
    assert_allclose(grow_box(current, containing, 0.1).as_array(), [[-3.0], [3.0]], rtol=1e-14)
    assert grow_box(current, containing, 0.6) == containing
    assert grow_box(current, containing, 1.0) == containing


@pytest.mark.parametrize(
    "box_quantity",
    [
        lambda wide: wide.measure,
        lambda wide: wide.unit_coordinates([[0.0]]),
        lambda wide: grow_box(Box([-1.0], [1.0]), wide, 0.1),
    ],
    ids=["measure", "unit-coordinates", "growth"],
)
def test_box_side_length_outside_float64_range_raises_value_error(
    box_quantity: Callable[[Box], object],
) -> None:
    """The side length 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308."""
    with pytest.raises(ValueError, match="not finite"):
        box_quantity(Box([-1e308], [1e308]))


def test_empty_per_row_evaluation_requires_schema_and_never_calls_function() -> None:
    """Declared output axes survive empty batches without fabricated callable evidence."""

    def unexpected_call(point: FloatArray) -> object:
        """Raise if empty-batch evaluation calls the supplied function."""
        raise AssertionError("empty batch must not invoke function")

    with pytest.raises(ValueError, match="output_shape"):
        evaluate_samples(unexpected_call, np.empty((0, 2)), vectorized=False)
    result = evaluate_samples(
        unexpected_call, np.empty((0, 2)), vectorized=False, output_shape=(3, 2)
    )
    assert result.shape == (0, 3, 2)
    scalar = evaluate_samples(unexpected_call, np.empty((0, 2)), vectorized=False, output_shape=())
    assert scalar.shape == (0, 1)
    with pytest.raises(ValueError, match="output_shape"):
        evaluate_samples(unexpected_call, np.empty((0, 2)), vectorized=False, output_shape=(-1,))


def test_run_archive_reentry_is_rejected_and_logging_ownership_is_released(tmp_path: Path) -> None:
    """An active instance keeps its original archive and leaves no logging after exit."""
    logger = logging.Logger("owned-archive", level=logging.INFO)
    archive = RunArchive("case", root=tmp_path, logger=logger, capture_console=False)
    with archive:
        path = archive.path
        with pytest.raises(RuntimeError, match="active"):
            archive.__enter__()
        assert archive.path == path
        logger.info("during marker")
    logger.info("outside marker")
    assert path is not None
    output = (path / "Console Output.txt").read_text(encoding="utf-8")
    assert "during marker" in output
    assert "outside marker" not in output
    with archive:
        logger.info("second marker")
        second = archive.path
    assert second is not None and second != path
    assert "second marker" in (second / "Console Output.txt").read_text(encoding="utf-8")


def test_run_archive_cleanup_failure_releases_file_and_allows_reuse(tmp_path: Path) -> None:
    """A controlled detach failure still closes archive resources and ends its lifecycle."""

    class FailingDetachLogger(logging.Logger):
        """Remove the handler, then raise one controlled cleanup failure."""

        fail_detach = True

        def removeHandler(self, handler: logging.Handler) -> None:  # noqa: N802
            """Remove the handler, then raise once to expose cleanup behavior."""
            super().removeHandler(handler)
            if self.fail_detach:
                self.fail_detach = False
                raise RuntimeError("detach failure")

    logger = FailingDetachLogger("failure", level=logging.INFO)
    archive = RunArchive("case", root=tmp_path, logger=logger, capture_console=False)
    with pytest.raises(RuntimeError, match="detach"), archive:
        path = archive.path
        logger.info("first marker")
    assert path is not None
    # On Windows, deletion fails if the file stream remains open.
    (path / "Console Output.txt").unlink()
    with archive:
        logger.info("recovered marker")
        recovered_path = archive.path
    assert recovered_path is not None
    assert "recovered marker" in (recovered_path / "Console Output.txt").read_text(encoding="utf-8")
