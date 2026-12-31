# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Assign an engineering model to discipline and system optimizers.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The model defines physical dependencies. A decomposition assigns decisions
and requirements. Changing a local owner preserves input order and response
identity. A different owner can change which architectures are applicable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from .problem import Column, Design, Discipline, Input, Problem, Term
from .states import _LocalEquations

type _Assignments[T] = Mapping[Discipline | str, tuple[T, ...]]


def _freeze[T](assignments: _Assignments[T]) -> _Assignments[T]:
    return MappingProxyType({key: tuple(items) for key, items in assignments.items()})


def _owners[T: (Design, Term)](
    model: Problem, allowed: tuple[T, ...], local: _Assignments[T], system: tuple[T, ...], kind: str
) -> dict[T, str]:
    names = {d.name for d in model.disciplines}
    assigned: dict[T, str] = {}
    if len(set(system)) != len(system) or any(t not in allowed for t in system):
        raise ValueError(f"Unknown or repeated system {kind}.")
    for key, items in local.items():
        name = key.name if isinstance(key, Discipline) else key
        if name not in names or (isinstance(key, Discipline) and key not in model.disciplines):
            raise ValueError(f"Unknown {kind} owner {name!r}.")
        for item in items:
            if item not in allowed:
                raise ValueError(
                    f"{name} refers to an unknown {kind}. Use the original declaration."
                )
            if item in assigned or item in system:
                raise ValueError(f"Conflicting assignments for a {kind} in {name}.")
            assigned[item] = name
    return assigned


@dataclass(frozen=True, slots=True, kw_only=True)
class Decomposition:
    """Assign design and term declarations independently of their numerical functions.

    Explicit assignments replace all inline owners for this solve. Unlisted
    designs are shared. Unlisted terms belong to the system. The optional
    system lists check that no discipline also claims those declarations.

    Attributes
    ----------
    local_designs : mapping of Discipline or str to tuple of Design
        Whole design variables controlled by each discipline.
    local_objectives, local_constraints : mapping of Discipline or str to tuple of Term
        Local objective contributions and local inequality or equality groups.
    shared_designs : tuple of Design
        Designs that must stay shared.
    system_objectives, system_constraints : tuple of Term
        Terms that must stay at the system level.
    """

    local_designs: _Assignments[Design] = field(default_factory=dict)
    local_objectives: _Assignments[Term] = field(default_factory=dict)
    local_constraints: _Assignments[Term] = field(default_factory=dict)
    shared_designs: tuple[Design, ...] = ()
    system_objectives: tuple[Term, ...] = ()
    system_constraints: tuple[Term, ...] = ()

    def __post_init__(self) -> None:
        for name in ("local_designs", "local_objectives", "local_constraints"):
            object.__setattr__(self, name, _freeze(getattr(self, name)))
        for name in ("shared_designs", "system_objectives", "system_constraints"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    def apply(self, problem: Problem) -> Problem:
        """Bind owners without evaluating or changing the caller's problem.

        Parameters
        ----------
        problem : Problem
            Original declarations referenced by this assignment.

        Returns
        -------
        Problem
            Rebound model with the same callbacks, outputs, states and column order.

        Raises
        ------
        ValueError
            A declaration is unknown, in the wrong group or assigned more than once.
        """
        p = problem
        owners = _owners(p, p.designs, self.local_designs, self.shared_designs, "design")
        costs = _owners(p, p.objectives, self.local_objectives, self.system_objectives, "objective")
        limits = _owners(
            p,
            p.inequalities + p.equalities,
            self.local_constraints,
            self.system_constraints,
            "constraint",
        )
        designs = {x: replace(x, owner=owners.get(x)) for x in p.designs}

        def bind(q: Input) -> Input:
            if isinstance(q, Design):
                return designs[q]
            if isinstance(q, Column) and isinstance(q.source, Design):
                return designs[q.source][q.index]
            return q

        def terms(items: tuple[Term, ...], assigned: dict[Term, str]) -> tuple[Term, ...]:
            return tuple(
                replace(t, inputs=tuple(map(bind, t.inputs)), owner=assigned.get(t)) for t in items
            )

        disciplines = tuple(
            Discipline(
                name=d.name,
                outputs=d.outputs,
                residual=d.residual,
                states=d.states,
                local_solve=d.local_solve,
                algebraic=d.algebraic,
                jacobian=d.jacobian,
                inputs=tuple(map(bind, d.inputs)),
                function=None if isinstance(d.function, _LocalEquations) else d.function,
                residual_scale=d.residual_scale if d.algebraic or d.residual is not None else None,
            )
            for d in p.disciplines
        )
        bound = Problem(
            tuple(designs.values()),
            disciplines,
            terms(p.objectives, costs),
            terms(p.inequalities, limits),
            terms(p.equalities, limits),
        )
        originals = {old: designs[current] for old, current in p._originals.items()}
        originals.update(designs)
        object.__setattr__(bound, "_originals", MappingProxyType(originals))
        return bound
