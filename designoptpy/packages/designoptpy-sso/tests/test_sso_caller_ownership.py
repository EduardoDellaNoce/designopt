# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that solution space records and configuration keep independent copies of caller data.

A record stores an owning, read-only snapshot of each array it receives, so later caller edits
cannot change a stored result. A documented optimizer payload stays the caller's object.
Serialization converts object state into saved data; pickle is Python's object serialization
format.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.sso import DesignLabels
from designoptpy.sso.family import (
    AssignmentScheme,
    BoxCommonality,
    BoxGrouping,
    CommonDesignResult,
    IntervalGrouping,
    SubproblemResult,
)
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession


def _arrays_in(value: object) -> list[NDArray[np.generic]]:
    """Collect arrays recursively from one record or immutable container.

    Parameters
    ----------
    value : object
        Record, nested mapping/container, array, or scalar to inspect; unsupported leaves
        contribute no arrays.

    Returns
    -------
    list[NDArray[np.generic]]
        Collect arrays recursively from one record or immutable container.

    Notes
    -----
    Mappings, supported containers, and dataclass fields are traversed recursively. Other leaves
    are ignored; controlled inputs contain no cycles.
    """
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


type _CallerArray = Callable[[ArrayLike], NDArray[np.generic]]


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
    """Stored arrays are read-only and share no memory with the caller's arrays.

    Parameters
    ----------
    build : callable
        Parameterized family-record constructor that requests and stores caller-owned arrays.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An owning immutable snapshot must preserve both storage independence and write protection
    through serialization.

    Regression: Stored family arrays aliasing caller buffers or becoming writable after pickle.
    """
    sources: list[NDArray[np.generic]] = []

    def caller(values: ArrayLike) -> NDArray[np.generic]:
        """Create one caller-owned array and remember it.

        Parameters
        ----------
        values : array-like
            Small nested real or Boolean values from a controlled record constructor.

        Returns
        -------
        ndarray
            Create one caller-owned array and remember it.

        Notes
        -----
        An owning immutable snapshot must preserve both storage independence and write
        protection through serialization.
        """
        sources.append(np.array(values))
        return sources[-1]

    record = build(caller)
    for stored in (record, pickle.loads(pickle.dumps(record))):
        arrays = _arrays_in(stored)
        assert arrays
        assert all(not array.flags.writeable for array in arrays)
        assert not any(np.shares_memory(array, source) for array in arrays for source in sources)


def test_subproblem_result_retains_the_optimizer_output_identity() -> None:
    """The documented optimizer payload remains a caller-owned object.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The output payload deliberately keeps caller identity, unlike the immutable numerical result
    arrays.

    Regression: Prevent arbitrary optimizer payloads from being copied or replaced.
    """
    optimizer_output = {"raw": np.array([2.0])}
    result = SubproblemResult(np.array([0.0]), 0.0, optimizer_output)
    assert result.output is optimizer_output


def test_design_labels_copy_and_freeze_caller_arrays() -> None:
    """Keep independent read-only score and label arrays after the caller edits its source.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Copying before freezing preserves the evaluated classification evidence independently of
    source buffers.

    Regression: Prevent label scores from tracking caller edits or exposing writable arrays.
    """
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
    """A later edit of the caller's option list cannot move the configured sample rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The domain snapshots nested options before forwarding them to its sampler.

    Regression: Prevent later option-list edits from moving configured projection samples.
    """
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
        box: Box, count: int, rng: np.random.Generator, *, offsets: tuple[float, ...]
    ) -> FloatArray:
        """Return the configured coordinates for every requested row.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples. Ignored by this
            controlled callback.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        offsets : tuple[float, ...]
            Configured coordinate values repeated into every sample row.

        Returns
        -------
        ndarray of float
            Matrix of shape (count, len(offsets)), repeating the configured offsets without
            reading box bounds or advancing rng.

        Notes
        -----
        The domain snapshots nested options before forwarding them to its sampler.
        """
        return np.tile(offsets, (count, 1))

    domain.configure(sampling_method=sampler)
    (projection,) = XRaySession(domain).evaluate_projections(rng=np.random.default_rng(1))
    np.testing.assert_allclose(projection.samples, [[0.4, 0.6], [0.4, 0.6]], atol=1e-12)
