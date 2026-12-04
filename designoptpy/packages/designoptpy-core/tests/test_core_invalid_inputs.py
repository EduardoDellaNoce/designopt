# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that construction and evaluation reject inputs that would silently change a result.

Each invalid input fails at the public boundary and names its parameter.
"""

from __future__ import annotations

from collections.abc import Callable
from zipfile import ZipInfo

import numpy as np
import pytest
from numpy.typing import ArrayLike

from designoptpy.core import InputLimits, requirement_space_labels
from designoptpy.core.geometry import Box, ConvexPolytope
from designoptpy.core.integrate import OdeResult, integrate_runge_kutta
from designoptpy.core.io import ConsoleLogging, validate_archive_members
from designoptpy.core.mapping import ContinuousVariableMapping
from designoptpy.core.regions import region_limit_line_search
from designoptpy.core.sampling import (
    HitAndRunOptions,
    LatinHypercubeBackendOptions,
    full_factorial_sample,
)
from designoptpy.core.signal import derivative_with_low_pass_filter
from designoptpy.core.validation import is_valid_component_index


@pytest.mark.parametrize("indices", [[0.9], [True], [2**64]])
def test_functional_setup_rejects_invalid_component_indices(
    indices: list[float | bool | int],
) -> None:
    """Functional setup rejects fractional, Boolean, and oversized component indices."""
    with pytest.raises(ValueError, match="indices"):
        ContinuousVariableMapping.from_design_spaces(
            lambda _: 0, [[0], [1]], [[0], [2]], [1], component_indices=[indices]
        )


@pytest.mark.parametrize("bounds", [[[2], [1]], [[np.nan], [1]], [[0j], [1j]]])
def test_functional_setup_rejects_invalid_value_bounds(bounds: list[list[float | complex]]) -> None:
    """Functional setup rejects reversed, NaN, and complex value bounds."""
    with pytest.raises(ValueError, match="functional_bounds"):
        ContinuousVariableMapping.from_design_spaces(lambda _: 0, [[0], [1]], bounds, [1])


@pytest.mark.parametrize(
    "facets,equations,parameter",
    [
        ([[0.5], [1]], [[-1, 0], [1, -1]], "facets"),
        ([[0], [2]], [[-1, 0], [1, -1]], "facets"),
        ([[0], [1]], [[np.nan, 0], [1, -1]], "equations"),
        ([[0], [1]], [[0, 0], [1, -1]], "equations"),
        ([[0], [1]], [[-1, 1], [1, -1]], "equations"),
        (np.empty((0, 1)), np.empty((0, 2)), "facets|equations"),
    ],
)
def test_direct_polytope_rejects_invalid_facets(
    facets: ArrayLike, equations: ArrayLike, parameter: str
) -> None:
    """A direct polytope rejects facet indices and equations that disagree."""
    with pytest.raises(ValueError, match=parameter):
        ConvexPolytope(np.array([[0.0], [1.0]]), facets, equations, 1)


@pytest.mark.parametrize(
    ("operation", "name"),
    [
        (
            lambda: requirement_space_labels(3, np.array([True]), np.array([True])),
            "requirement space",
        ),
        (
            lambda: integrate_runge_kutta(lambda x, _t: x, [0.0, 1.0], [1.0], method=None),
            "Runge-Kutta method",
        ),
        (
            lambda: region_limit_line_search(
                None, [[0.5]], [[1.0]], Box([0.0], [1.0]), first_search=None
            ),
            "first_search",
        ),
    ],
    ids=["requirement-space", "runge-kutta-method", "line-search-strategy"],
)
def test_option_names_that_are_not_strings_raise_type_error(
    operation: Callable[[], tuple[np.ndarray, np.ndarray | None] | OdeResult], name: str
) -> None:
    """Option names that are not strings raise TypeError, not an attribute error."""
    with pytest.raises(TypeError, match=name):
        operation()


@pytest.mark.parametrize(
    ("operation", "name"),
    [
        (lambda: HitAndRunOptions(burn_in_steps=True), "burn_in_steps"),
        (lambda: HitAndRunOptions(max_steps=2.0), "max_steps"),
        (lambda: HitAndRunOptions(ball_walk_probability=True), "ball_walk_probability"),
        (lambda: HitAndRunOptions(ball_walk_ensure_in_box=1), "ball_walk_ensure_in_box"),
        (lambda: LatinHypercubeBackendOptions(strength=True), "strength"),
        (lambda: full_factorial_sample(Box([0.0], [1.0]), 2, condensed=1), "condensed"),
        (
            lambda: integrate_runge_kutta(
                lambda x, _t: x, [0.0, 1.0], [1.0], evaluate_auxiliary_outputs=1
            ),
            "evaluate_auxiliary_outputs",
        ),
        (
            lambda: derivative_with_low_pass_filter(
                [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], startup_polynomial_degree=True
            ),
            "startup_polynomial_degree",
        ),
        (lambda: ConsoleLogging(True), "severity_log_level"),
        (lambda: ConsoleLogging(np.timedelta64(1, "ns")), "severity_log_level"),
        (
            lambda: derivative_with_low_pass_filter(
                [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], startup_polynomial_degree=np.timedelta64(1, "ns")
            ),
            "startup_polynomial_degree",
        ),
    ],
)
def test_wrong_option_types_raise_type_error(operation: Callable[[], object], name: str) -> None:
    """A Boolean where a number is expected, or another wrong type, raises TypeError."""
    with pytest.raises(TypeError, match=name):
        operation()


@pytest.mark.parametrize(
    ("operation", "name"),
    [
        (lambda: HitAndRunOptions(burn_in_steps=-1), "burn_in_steps"),
        (lambda: LatinHypercubeBackendOptions(strength=3), "strength"),
        (lambda: ConsoleLogging(8), "severity_log_level"),
    ],
)
def test_wrong_option_values_raise_value_error(operation: Callable[[], object], name: str) -> None:
    """An option of the right type with a value outside its domain raises ValueError."""
    with pytest.raises(ValueError, match=name):
        operation()


def test_component_index_predicate_reports_duration_groups() -> None:
    """The component-index predicate reports a timedelta64 group instead of raising."""
    valid, message = is_valid_component_index([np.array([0], dtype="timedelta64[D]")])
    assert not valid
    assert "integers" in message


def test_hit_and_run_rejects_nan_radius_factor() -> None:
    """Hit-and-run options reject a NaN radius update factor."""
    with pytest.raises(ValueError, match="ball_walk_radius_update_factor"):
        HitAndRunOptions(ball_walk_radius_update_factor=np.nan)


def test_ode_rejects_overflow_in_requested_time_evolution() -> None:
    """An ordinary differential equation solve rejects state overflow from a finite derivative."""
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="ODE state"):
        integrate_runge_kutta(lambda x, t: [1e308], [0, 2], [0])


def test_archive_metadata_allows_empty_and_ordinary_members() -> None:
    """Archive metadata validation accepts empty and ordinary members."""
    member = ZipInfo("xl/workbook.xml")
    member.file_size = 20
    member.compress_size = 20
    validate_archive_members([ZipInfo("empty"), member], InputLimits())


@pytest.mark.parametrize("problem", ["duplicate", "encrypted", "expanded", "compression"])
def test_archive_metadata_rejects_unsafe_entries(problem: str) -> None:
    """Archive metadata validation rejects duplicate, encrypted, large, and high-ratio members."""
    limits = InputLimits()
    member = ZipInfo("xl/worksheets/sheet1.xml")
    member.file_size = 10
    member.compress_size = 10
    members = [member]
    if problem == "duplicate":
        members.append(ZipInfo(member.filename))
    elif problem == "encrypted":
        member.flag_bits = 1
    elif problem == "expanded":
        member.file_size = limits.maximum_archive_expanded_bytes + 1
        member.compress_size = member.file_size
    else:
        # Ten expanded bytes from zero compressed bytes give an unbounded compression ratio.
        member.compress_size = 0
    with pytest.raises(ValueError, match=problem):
        validate_archive_members(members, limits)
