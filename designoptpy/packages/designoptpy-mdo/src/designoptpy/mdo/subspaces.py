# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check variable ownership for optimization in independent and quasiseparable subspaces.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Local design variables reach another discipline through a response. An incoming
response stays fixed during a local optimization. The discipline computes its own
outputs at each local design before evaluating its objective and constraints.
"""

from __future__ import annotations

from designoptpy.core.arrays import FloatArray

from .coordination import Session, Values
from .problem import Discipline, Problem, Term


def check_subspaces(problem: Problem, *, independent: bool) -> None:
    """Reject reads of unavailable variables before any local solve."""
    owners = [x.owner for x in problem.designs for _ in range(x.width)]
    if independent and None in owners:
        raise ValueError("MDOIS does not allow shared designs.")
    producers = [
        d.name for d in problem.disciplines for output in d.outputs for _ in range(output.width)
    ]
    consumers: tuple[Discipline | Term, ...] = (
        *problem.disciplines,
        *problem.objectives,
        *problem.inequalities,
        *problem.equalities,
    )
    for item in consumers:
        owner = item.name if isinstance(item, Discipline) else item.owner
        if independent and owner is None:
            raise ValueError("MDOIS does not allow system terms.")
        for column in problem.input_columns(item):
            if column < problem.design_width:
                if owners[column] not in (owner, None):
                    raise ValueError("A local design can only be read by its owner.")
            elif (
                not independent
                and column not in problem.coupling_columns
                and producers[column - problem.design_width] != owner
            ):
                raise ValueError("A nonlocal response requires a coupling target.")


def local_values(
    session: Session, discipline: Discipline, x: FloatArray, y: FloatArray
) -> tuple[Values, FloatArray]:
    """Evaluate the local terms with fresh outputs and fixed incoming responses."""
    trial = y.copy()
    trial[session.outputs(discipline)] = session.response(discipline, x, y)
    return session.terms(x, trial, discipline.name), trial
