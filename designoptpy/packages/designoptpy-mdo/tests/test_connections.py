# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the model layout without running a simulation."""

import numpy as np
import pytest

from designoptpy.core.arrays import FloatArray
from designoptpy.mdo.problem import Design, Discipline, Output, Problem, Term, initial_values


def _unexpected_call(points: FloatArray) -> FloatArray:
    """Fail if wiring or initial value checks run a user function."""
    raise AssertionError(f"Unexpected model call at {points}")


def test_partial_vector_reads_and_shared_inputs() -> None:
    """Preserve each local column order and create one coupling per consumed component."""
    initial = np.array([3.0, 7.0])
    x = Design("x", initial)
    load = Output("load", width=3)
    a, b = Output("a"), Output("b")
    first = Discipline("first", _unexpected_call, (x[1], load[2], x[0]), (a,))
    second = Discipline("second", _unexpected_call, (load[2], x, load[0]), (b,))
    source = Discipline("source", _unexpected_call, (x,), (load,))
    cost = Term(_unexpected_call, (a, b, load[1]))
    problem = Problem((x,), (first, second, source), (cost,))
    initial[:] = 0.0

    row = initial_values(problem, {load: [11.0, 13.0, 17.0]}, problem.couplings)
    np.testing.assert_array_equal(row[list(problem.input_columns(first))], [7, 17, 3])
    np.testing.assert_array_equal(row[list(problem.input_columns(second))], [17, 3, 7, 11])
    np.testing.assert_array_equal(row[list(problem.coupling_columns)], [11, 17])
    assert [c.name for c in problem.couplings] == ["load[0]", "load[2]"]
    assert [g.disciplines for g in problem.groups] == [(source,), (first,), (second,)]
    assert not any(g.cyclic for g in problem.groups)
    assert not x.initial.flags.writeable


def test_loops_only_include_internal_feedback() -> None:
    """Keep incoming values fixed when one loop feeds a self-coupled discipline."""
    x = Design("x", 1.0)
    a, b, c = Output("a"), Output("b", width=2), Output("c")
    first = Discipline("first", _unexpected_call, (x, b[0]), (a,))
    second = Discipline("second", _unexpected_call, (a,), (b,))
    last = Discipline("last", _unexpected_call, (b[0], b[1], c), (c,))
    problem = Problem((x,), (last, first, second))
    upstream, downstream = problem.groups
    assert upstream.disciplines == (first, second)
    assert upstream.feedback == (a[0], b[0])
    assert downstream.feedback == (c[0],)
    assert problem.couplings == (c[0], a[0], b[0], b[1])


def test_quantity_identity_and_unique_producers() -> None:
    """Reject ambiguous names and undeclared copies before any model runs."""
    x = Design("x", 0.0)
    y = Output("y")
    first = Discipline("first", _unexpected_call, (x,), (y,))
    second = Discipline("second", _unexpected_call, (x,), (y,))
    with pytest.raises(ValueError, match="producer"):
        Problem((x,), (first, second))
    with pytest.raises(ValueError, match="Undeclared input"):
        Problem((x,), (first,), (Term(_unexpected_call, (Output("y"),)),))
    with pytest.raises(ValueError, match="owner"):
        Problem((x,), (first,), (Term(_unexpected_call, (y,), owner="absent"),))


def test_feedback_start_checks_all_components() -> None:
    """Reject partial, missing and nonfinite feedback vectors."""
    x = Design("x", 0.0)
    y = Output("y", width=2)
    problem = Problem((x,), (Discipline("loop", _unexpected_call, (x, y[0]), (y,)),))
    with pytest.raises(ValueError, match="Missing"):
        initial_values(problem, None, problem.couplings)
    with pytest.raises(ValueError, match="2 entries"):
        initial_values(problem, {y: 0.0}, problem.couplings)
    with pytest.raises(ValueError, match="finite"):
        initial_values(problem, {y: [0.0, np.inf]}, problem.couplings)
