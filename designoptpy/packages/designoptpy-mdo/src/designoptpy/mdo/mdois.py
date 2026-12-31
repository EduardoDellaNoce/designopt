# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Multidisciplinary design optimization of independent subspaces (MDOIS).

Martins and Lambe, Algorithm 9 and equation (22). A coupled analysis supplies
one fixed set of incoming responses to all local optimizers. Each discipline
minimizes its own cost under its own requirements. The next analysis uses the
new local designs together. Shared designs and system terms are inadmissible.

A fixed point means that no local optimizer changed its design at the current
inputs. This test alone cannot establish stationarity of the coupled cost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import FloatArray

from .coordination import Session, Values
from .problem import Discipline
from .subspaces import check_subspaces, local_values


@dataclass(frozen=True, slots=True)
class MDOIS:
    """Coordinate independent local optimizations by coupled analysis.

    Attributes
    ----------
    relaxation : float
        Fraction of each proposed design step in (0, 1]. One takes the full step.
        The stopping test uses the maximum absolute scaled step before relaxation.

    Raises
    ------
    TypeError, ValueError
        The step fraction is invalid.
    """

    relaxation: float = 1.0

    def __post_init__(self) -> None:
        """Check the update fraction."""
        value = self.relaxation
        if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError("relaxation must be a real scalar.")
        if not 0 < float(value) <= 1:
            raise ValueError("relaxation must be in (0, 1].")
        object.__setattr__(self, "relaxation", float(value))


def _optimum(
    session: Session, discipline: Discipline, design: FloatArray, fixed: FloatArray
) -> FloatArray:
    """Optimize one local block using the same incoming values throughout its solve."""
    indices = session.local(discipline)

    def evaluate(local: FloatArray) -> Values:
        x = design.copy()
        x[indices] = local
        values, _ = local_values(session, discipline, x, fixed)
        return values

    return session.minimize(
        discipline.name,
        design[indices],
        session.lower[indices],
        session.upper[indices],
        evaluate,
        discipline=discipline,
        scales=session.problem.design_scales[indices],
    )


def run(session: Session, method: MDOIS) -> None:
    """Record each simultaneous update after refreshing its coupled state."""
    check_subspaces(session.problem, independent=True)
    x = session.x.copy()
    y = session.analyze(x, session.y)
    for _ in range(session.options.max_iterations):
        proposal = x.copy()
        for discipline in session.problem.disciplines:
            proposal[session.local(discipline)] = _optimum(session, discipline, x, y)

        design_step = float(np.max(np.abs(proposal - x) / session.problem.design_scales))
        incoming = y
        x = (
            proposal
            if method.relaxation == 1
            else ((1 - method.relaxation) * x + method.relaxation * proposal)
        )
        y = session.analyze(x, incoming)
        costs = np.array([session.terms(x, y, d.name).cost for d in session.problem.disciplines])
        feasible = session.record(
            x, y, design_step=design_step, incoming=incoming, proposal=proposal, local_costs=costs
        )
        if design_step <= session.options.step_tolerance and feasible:
            session.finish()
            return
    session.finish("max_iterations")
