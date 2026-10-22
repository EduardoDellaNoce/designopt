"""Check that solution-space records and configuration keep independent copies of caller data.

A record stores an owning, read-only snapshot of each array it receives, so later caller edits
cannot change a stored result. A documented optimizer payload stays the caller's object.
Serialization converts object state into saved data; pickle is Python's object serialization
format.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from designopt.core.arrays import ImmutableArrayRecord
from designopt.sso import DesignLabels
from designopt.sso.family import (
    AssignmentScheme,
    BoxCommonality,
    BoxGrouping,
    CommonDesignResult,
    IntervalGrouping,
    SubproblemResult,
)
from designopt.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession


def _arrays_in(value: object) -> list[NDArray[Any]]:
    """Collect arrays recursively from one record or immutable container."""
    if isinstance(value, np.ndarray):
        return [value]
    if isinstance(value, Mapping):
        return [array for item in value.values() for array in _arrays_in(item)]
    if isinstance(value, (tuple, list, frozenset)):
        return [array for item in value for array in _arrays_in(item)]
    if is_dataclass(value):
        return [
            array
            for record_field in fields(value)
            for array in _arrays_in(getattr(value, record_field.name))
        ]
    return []


type _CallerArray = Callable[[object], NDArray[Any]]


@pytest.mark.parametrize(
    "build",
    [
        lambda caller: CommonDesignResult(
            True,
            caller([0.5]),
            0.0,
            1,
            lower_bounds=caller([0.0]),
            upper_bounds=caller([1.0]),
            certificate={"witnesses": [caller([0.5])]},
        ),
        lambda caller: SubproblemResult(caller([0.5]), 0.0),
        lambda caller: IntervalGrouping(AssignmentScheme((0,)), caller([[0.0], [1.0]])),
        lambda caller: BoxCommonality(caller([[True]]), caller([[0.0]]), caller([[1.0]])),
        lambda caller: BoxGrouping(AssignmentScheme((0,)), caller([[[0.0]], [[1.0]]])),
    ],
    ids=[
        "CommonDesignResult",
        "SubproblemResult",
        "IntervalGrouping",
        "BoxCommonality",
        "BoxGrouping",
    ],
)
def test_family_records_store_independent_read_only_arrays_before_and_after_pickle(
    build: Callable[[_CallerArray], ImmutableArrayRecord],
) -> None:
    """Stored arrays are read-only and share no memory with the caller's arrays."""
    sources: list[NDArray[Any]] = []

    def caller(values: object) -> NDArray[Any]:
        """Create one caller-owned array and remember it."""
        sources.append(np.array(values))
        return sources[-1]

    record = build(caller)
    for stored in (record, pickle.loads(pickle.dumps(record))):
        arrays = _arrays_in(stored)
        assert arrays
        assert all(not array.flags.writeable for array in arrays)
        assert not any(np.shares_memory(array, source) for array in arrays for source in sources)


def test_subproblem_result_retains_the_optimizer_output_identity() -> None:
    """The documented optimizer payload remains a caller-owned object."""
    optimizer_output = {"raw": np.array([2.0])}
    result = SubproblemResult(np.array([0.0]), 0.0, optimizer_output)
    assert result.output is optimizer_output


def test_design_labels_copy_and_freeze_caller_arrays() -> None:
    source = np.array([0.0, 1.0])
    labels = DesignLabels(
        source,
        np.array([True, False]),
        np.array([True, True]),
        np.array([True, False]),
        np.array([False, True]),
    )
    source[:] = 8.0
    np.testing.assert_allclose(labels.score, [0.0, 1.0], rtol=1e-14, atol=1e-14)
    assert not labels.score.flags.writeable
    assert not labels.is_good_performance.flags.writeable


def test_xray_domain_copies_nested_sampling_options() -> None:
    """A later edit of the caller's option list cannot move the configured sample rows."""
    domain = XRayDomain(
        lambda x: np.zeros((len(x), 1)),
        (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
        (QuantityOfInterest("q", upper=1.0),),
        number_samples_per_plot=2,
    )
    offsets = [0.4, 0.6]
    domain.configure(sampling_options={"offsets": offsets})
    offsets[:] = [5.0, 6.0]

    def sampler(
        box: object, count: int, rng: np.random.Generator, *, offsets: tuple[float, ...]
    ) -> np.ndarray:
        """Return the configured coordinates for every requested row."""
        return np.tile(offsets, (count, 1))

    domain.configure(sampling_method=sampler)
    (projection,) = XRaySession(domain).evaluate_projections(rng=np.random.default_rng(1))
    np.testing.assert_allclose(projection.samples, [[0.4, 0.6], [0.4, 0.6]], atol=1e-12)
