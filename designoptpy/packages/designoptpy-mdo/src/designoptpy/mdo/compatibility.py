# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check a multidisciplinary design optimization (MDO) architecture before a study.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

Compatibility describes the structure of the model. For example, a local
optimizer cannot vary a design owned by a different discipline. A system
can sometimes expose the same information through a response target.
These checks use declarations alone. They cannot establish feasibility,
convergence or the accuracy of a supplied derivative.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import IntArray, expand_row
from designoptpy.point.adapters import ScipyMinimizeOptions

from . import atc, bliss2000, co, eco, penalty
from .analysis import _check_newton
from .aso import ASO
from .bliss import BLISS
from .coordination import Session
from .csso import CSSO
from .formulation import AAO, IDF, MDF, SAND, formulate
from .mdois import MDOIS
from .penalty import EPD, IPD
from .problem import Problem
from .qsd import QSD
from .subspaces import check_subspaces

if TYPE_CHECKING:
    from .decomposition import Decomposition
    from .dispatch import Distributed, Monolithic


@dataclass(frozen=True, slots=True)
class Compatibility:
    """Report the structural requirements of one architecture on one model.

    Attributes
    ----------
    architecture : str
        Architecture class name.
    issues : tuple of str
        Reasons the model cannot use this architecture. A failed prerequisite
        can prevent subsequent checks.
    warnings : tuple of str
        Structural risks that do not rule out a solution.
    """

    architecture: str
    issues: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    @property
    def compatible(self) -> bool:
        """Return True when the declarations pass all structural checks."""
        return not self.issues

    @property
    def summary(self) -> str:
        """Return the method and outcome for a study log."""
        outcome = " ".join(self.issues) if self.issues else "Compatible model structure."
        return " ".join((f"{self.architecture} - {outcome}", *self.warnings))


def _check(problem: Problem, method: Monolithic | Distributed) -> None:
    """Use bounded placeholders so layout checks need no actual starting responses."""
    starts = {y: np.clip(np.zeros(y.width), y.lower, y.upper) for y in problem.outputs}
    if isinstance(method, (MDF, IDF, SAND, AAO)):
        formulate(problem, method, initial_couplings=starts)
        return

    session = Session(problem, initial_couplings=starts)
    if isinstance(method, MDOIS):
        check_subspaces(problem, independent=True)
    elif isinstance(method, (EPD, IPD)):
        terms = problem.objectives + problem.inequalities + problem.equalities
        if any(t.owner is None for t in terms):
            raise ValueError("Assign all cost and constraint terms to disciplines.")
        check_subspaces(problem, independent=False)
    elif isinstance(method, QSD):
        check_subspaces(problem, independent=False)
        count = len(problem.disciplines)
        width = sum(t.width for t in problem.inequalities if t.owner is not None)
        for name, vector, size in (
            ("initial_budgets", method.initial_budgets, count),
            ("objective_scales", method.objective_scales, count),
            ("inequality_scales", method.inequality_scales, width),
        ):
            if vector is not None and len(vector) != size:
                raise ValueError(f"{name} needs {size} entries for this decomposition.")
    elif isinstance(method, atc.ATC):
        atc.check_hierarchy(problem, method)
    elif isinstance(method, (co.CO1, co.CO2)):
        co._layout(session)
    elif isinstance(method, eco.ECO):
        eco._check(session)
    elif isinstance(method, bliss2000.BLISS2000):
        weights = expand_row(method.weights, problem.output_width, name="weights")
        bliss2000._validate(session, weights)
    elif isinstance(method, BLISS):
        if session.shared.size in (0, problem.design_width):
            raise ValueError("BLISS requires both shared and local design variables.")
        if any(t.owner is not None for t in problem.objectives):
            raise ValueError("BLISS requires system objectives.")
        if np.any(problem.lower == problem.upper):
            raise ValueError("Remove fixed design components before applying BLISS.")
    elif isinstance(method, ASO):
        if not any(d.name == method.embedded for d in problem.disciplines):
            raise ValueError(f"Unknown embedded discipline {method.embedded!r}.")
        local = [x for x in problem.designs if x.owner == method.embedded]
        outer = [x for x in problem.designs if x.owner != method.embedded]
        if not local or not any(np.any(x.lower < x.upper) for x in outer):
            raise ValueError("ASO needs both embedded and free outer design variables.")
        if any(np.any(x.lower == x.upper) for x in local):
            raise ValueError("Embedded design bounds must have positive width.")
    elif not isinstance(method, CSSO):
        raise TypeError("Expected an MDO architecture.")


def _check_overrides(
    s: Session,
    method: Distributed,
    system: IntArray,
    local: dict[str, IntArray],
    agreement: bool,
) -> None:
    """Check declared SciPy overrides against the variables and residuals at each level."""
    p = s.problem
    lower = np.concatenate((s.lower, s.y_lower))
    upper = np.concatenate((s.upper, s.y_upper))
    bounded = np.isfinite(lower) | np.isfinite(upper)
    levels = [(None, s.options.system_solver), *s.options.discipline_solvers.items()]
    for name, choice in levels:
        if choice is None:
            continue
        columns = system if name is None else local[name]
        if (
            isinstance(method, QSD)
            and name is not None
            and not np.any(s.lower[columns] < s.upper[columns])
        ):
            continue
        if not columns.size and not (
            isinstance(method, QSD) or (name is None and isinstance(method, bliss2000.BLISS2000))
        ):
            continue
        if choice.solver == "scipy-differential-evolution":
            # QSD adds unbounded margins and budgets. ECO adds one-sided slacks.
            # CSSO can instead impose a finite move box at every iteration.
            move_box = isinstance(method, CSSO) and method.limit_search
            slacks = isinstance(method, eco.ECO) and (
                method.model_couplings
                or any(
                    term.owner != name or len(columns) > len(s.shared) for term in p.inequalities
                )
            )
            if not move_box and (
                isinstance(method, QSD)
                or slacks
                or not np.isfinite(lower[columns]).all()
                or not np.isfinite(upper[columns]).all()
            ):
                raise ValueError(
                    f"SciPy differential evolution requires finite bounds for {name or 'system'}."
                )
        if not isinstance(choice.options, ScipyMinimizeOptions):
            continue
        bounds = bool(bounded[columns].any())
        inequalities = any(t.owner == name for t in p.inequalities)
        equalities = any(t.owner == name for t in p.equalities)
        if isinstance(method, CSSO):
            bounds |= method.limit_search
            inequalities, equalities = bool(p.inequalities), bool(p.equalities)
        elif isinstance(method, QSD):
            # Each local margin must satisfy its budget and match outgoing targets.
            inequalities = True
            if name is not None:
                d = next(d for d in p.disciplines if d.name == name)
                equalities |= bool(np.intersect1d(s.outputs(d), s.coupled).size)
            else:
                for d in p.disciplines:
                    indices = local[d.name]
                    if not np.any(s.lower[indices] < s.upper[indices]):
                        equalities |= bool(np.intersect1d(s.outputs(d), s.coupled).size) or any(
                            t.owner == d.name for t in p.equalities
                        )
        elif name is None and isinstance(method, atc.ATC):
            # The root absorbs all constraints in the augmented objective.
            inequalities = equalities = False
        elif name is None and isinstance(method, (co.CO1, co.CO2)):
            # CO represents each equality with two inequalities.
            inequalities, equalities = inequalities or equalities or agreement, False
        elif name is None and isinstance(method, bliss2000.BLISS2000):
            bounds = True
            equalities |= bool(s.coupled.size)
        elif isinstance(method, eco.ECO):
            inequalities = bool(p.inequalities)
            if method.model_couplings:
                bounds = inequalities = equalities = True
        choice.options.check_support(
            bounded=bounds, constrained=inequalities, equalities=equalities
        )


def _check_controls(session: Session, method: Distributed) -> None:
    """Check actual starting targets and choices that depend on the architecture."""
    session.check_solvers(method)
    options = session.options.analysis
    problem = session.problem
    if isinstance(method, (MDOIS, BLISS)):
        _check_newton(problem, options)
        if isinstance(method, BLISS) and method.move_limit <= session.options.step_tolerance:
            raise ValueError("The BLISS move limit must exceed the step tolerance.")
    elif isinstance(method, ASO):
        if options.method not in ("gauss-seidel", "jacobi") or options.adaptive_relaxation:
            raise ValueError("ASO supports only fixed-relaxation Gauss-Seidel or Jacobi feedback.")
        if options.workers != 1:
            raise ValueError("ASO uses serial feedback with embedded optimization.")
    elif isinstance(method, CSSO) and options.differentiation == "analytical":
        raise ValueError("CSSO surrogate responses need finite-difference Newton derivatives.")
    elif isinstance(method, eco.ECO):
        eco._check(session)

    n = problem.design_width
    agreement = False
    targets = session.coupled
    system = np.concatenate((session.shared, n + targets))
    local = {d.name: session.local(d) for d in problem.disciplines}
    if isinstance(method, (co.CO1, co.CO2)):
        designs, targets, blocks = co._layout(session)
        agreement = isinstance(method, co.CO2) or any(
            b.targets.size or b.copies.size for b in blocks
        )
        system = np.concatenate((designs, n + targets))
        local = {b.discipline.name: b.variables for b in blocks}
    elif isinstance(method, atc.ATC):
        root, branches = atc._layout(problem)
        tree = atc._tree(root, branches, atc._order(problem, method), method)
        columns = np.union1d(tree.targets, tree.columns)
        targets = columns[columns >= n] - n
        system = tree.targets
        local = {b.discipline.name: b.variables for b in branches}
    elif isinstance(method, (EPD, IPD, CSSO, eco.ECO)):
        local = {k: np.concatenate((session.shared, v)) for k, v in local.items()}
        if isinstance(method, (EPD, IPD)) and method.copy_inputs:
            for d in problem.disciplines:
                incoming = penalty._incoming(session, d)
                local[d.name] = np.concatenate((local[d.name], n + incoming))
        if isinstance(method, CSSO):
            free = session.lower < session.upper
            system = np.flatnonzero(free)
            local = {k: v[free[v]] for k, v in local.items()}
    if session.options.system_solver is not None or session.options.discipline_solvers:
        _check_overrides(session, method, system, local, agreement)
    if isinstance(method, eco.ECO) and method.model_couplings:
        targets = np.arange(problem.output_width, dtype=np.int64)
    elif not isinstance(method, (co.CO1, co.CO2, atc.ATC, QSD, bliss2000.BLISS2000, EPD, IPD)):
        return
    starts = session.y[targets]
    if np.any((starts < session.y_lower[targets]) | (starts > session.y_upper[targets])):
        raise ValueError(f"{type(method).__name__} targets must start within their bounds.")


def check_compatibility(
    problem: Problem,
    architecture: Monolithic | Distributed,
    *,
    decomposition: Decomposition | None = None,
) -> Compatibility:
    """Check a model and its ownership rules without evaluating any callbacks.

    The check excludes starting responses, numerical controls and optimizer selection.
    The solve checks those inputs when supplied.

    Parameters
    ----------
    problem : Problem
        Physical model and objective and constraint terms.
    architecture : Monolithic or Distributed
        Method to check, including its structural choices.
    decomposition : Decomposition or None
        Optional ownership assignment. None uses the model's declared ownership.

    Returns
    -------
    Compatibility
        Structural verdict and reasons for rejection.

    Raises
    ------
    TypeError
        The problem or architecture type is unsupported.
    """
    if not isinstance(problem, Problem):
        raise TypeError("problem must be a Problem.")
    name = type(architecture).__name__
    try:
        model = problem if decomposition is None else decomposition.apply(problem)
        _check(model, architecture)
    except ValueError as error:
        return Compatibility(name, (str(error),))
    risks: list[str] = []
    if isinstance(architecture, QSD):
        coupled = set(model.coupling_columns)
        for d in model.disciplines:
            if coupled.intersection(model.output_columns(d)) and not any(
                np.any(x.lower < x.upper) for x in model.designs if x.owner == d.name
            ):
                risks.append(
                    f"{d.name} has an outgoing target but no free local design variable. "
                    "The system must enforce its target equations directly."
                )
    return Compatibility(name, (), tuple(risks))
