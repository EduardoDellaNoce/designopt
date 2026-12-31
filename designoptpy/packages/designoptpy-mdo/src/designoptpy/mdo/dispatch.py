# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select a multidisciplinary design optimization (MDO) architecture.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Monolithic formulations construct one Point problem. Distributed architectures
choose their own local and system optimization problems. The session tracks
their shared work budget and verifies the design submitted at each exchange.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import overload

from numpy.typing import ArrayLike

from designoptpy.point.problem import DEFAULT_CONSTRAINT_TOLERANCE
from designoptpy.point.workflow_dispatch import SolverOptions

from . import aso, atc, bliss, bliss2000, co, csso, eco, formulation, mdois, penalty, qsd
from .analysis import HistoryOptions
from .coordination import CoordinationOptions, CoordinationResult, CoordinationStop, Session
from .decomposition import Decomposition
from .formulation import AAO, IDF, MDF, SAND, MdoResult
from .problem import Output, Problem

type Monolithic = AAO | SAND | MDF | IDF
type Distributed = (
    aso.ASO
    | atc.ATC
    | bliss.BLISS
    | bliss2000.BLISS2000
    | co.CO1
    | co.CO2
    | csso.CSSO
    | eco.ECO
    | mdois.MDOIS
    | penalty.EPD
    | penalty.IPD
    | qsd.QSD
)


@overload
def solve(
    problem: Problem,
    architecture: Monolithic,
    *,
    decomposition: Decomposition | None = None,
    initial_couplings: Mapping[Output, ArrayLike] | None = None,
    solver: str = "scipy-minimize",
    options: SolverOptions | None = None,
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE,
    history_options: HistoryOptions | None = None,
    max_discipline_rows: int | None = None,
) -> MdoResult: ...


@overload
def solve(
    problem: Problem,
    architecture: Distributed,
    *,
    decomposition: Decomposition | None = None,
    initial_couplings: Mapping[Output, ArrayLike] | None = None,
    coordination_options: CoordinationOptions | None = None,
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE,
    history_options: HistoryOptions | None = None,
    max_discipline_rows: int | None = None,
) -> CoordinationResult: ...


def solve(
    problem: Problem,
    architecture: Monolithic | Distributed,
    *,
    decomposition: Decomposition | None = None,
    initial_couplings: Mapping[Output, ArrayLike] | None = None,
    solver: str = "scipy-minimize",
    options: SolverOptions | None = None,
    coordination_options: CoordinationOptions | None = None,
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE,
    history_options: HistoryOptions | None = None,
    max_discipline_rows: int | None = None,
) -> MdoResult | CoordinationResult:
    """Optimize a model with one monolithic formulation or a coordination algorithm.

    Parameters
    ----------
    problem : Problem
        Deterministic batched models, objective terms and constraints.
    architecture : Monolithic or Distributed
        Formulation or coordination method with its method-specific controls.
    decomposition : Decomposition or None
        Override inline ownership for this solve. None uses the original declarations.
    initial_couplings : Mapping[Output, array_like] or None
        One starting value per component of each required output.
    solver, options : str, SolverOptions or None
        Point solver and options for a monolithic formulation.
    coordination_options : CoordinationOptions or None
        Common settings for distributed methods. None selects the defaults.
    tolerance : float
        Finite nonnegative constraint tolerance.
    history_options : HistoryOptions or None
        Retention controls. None keeps the full history.
    max_discipline_rows : int or None
        Nonnegative cap on discipline evaluations, including checks. None sets no cap.

    Returns
    -------
    MdoResult or CoordinationResult
        Monolithic solve or distributed coordination outcome with evidence.

    Raises
    ------
    TypeError, ValueError
        Unsupported architecture, incompatible settings, invalid model or callback result.
    """
    if decomposition is not None:
        problem = decomposition.apply(problem)
    if isinstance(architecture, (MDF, IDF, SAND, AAO)):
        if coordination_options is not None:
            raise ValueError("Only distributed architectures accept coordination_options.")
        return formulation.solve(
            problem,
            architecture,
            initial_couplings=initial_couplings,
            solver=solver,
            options=options,
            tolerance=tolerance,
            history_options=history_options,
            max_discipline_rows=max_discipline_rows,
        )
    if options is not None or solver != "scipy-minimize":
        raise ValueError("Select distributed subproblem solvers through coordination_options.")
    session = Session(
        problem,
        initial_couplings=initial_couplings,
        options=coordination_options,
        tolerance=tolerance,
        history_options=history_options,
        max_discipline_rows=max_discipline_rows,
    )
    session.check_solvers(architecture)
    try:
        if isinstance(architecture, mdois.MDOIS):
            mdois.run(session, architecture)
        elif isinstance(architecture, atc.ATC):
            atc.run(session, architecture)
        elif isinstance(architecture, (co.CO1, co.CO2)):
            co.run(session, architecture)
        elif isinstance(architecture, (penalty.EPD, penalty.IPD)):
            penalty.run(session, architecture)
        elif isinstance(architecture, qsd.QSD):
            qsd.run(session, architecture)
        elif isinstance(architecture, csso.CSSO):
            csso.run(session, architecture)
        elif isinstance(architecture, bliss2000.BLISS2000):
            bliss2000.run(session, architecture)
        elif isinstance(architecture, bliss.BLISS):
            bliss.run(session, architecture)
        elif isinstance(architecture, eco.ECO):
            eco.run(session, architecture)
        elif isinstance(architecture, aso.ASO):
            aso.run(session, architecture)
        else:
            raise TypeError("Expected an MDO architecture.")
    except CoordinationStop:
        # The session retains completed exchanges and the interrupted decision.
        pass
    return session.result(type(architecture).__name__.lower(), architecture)
