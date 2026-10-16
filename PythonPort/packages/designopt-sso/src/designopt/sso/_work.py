"""Count and optionally limit model evaluations in solution space optimization (SSO).

Each operation owns its counters. Nested evaluators share the same counter for underlying model
rows.
Logical design-row budgets remain separate from actual model-row counts.
A logical row is one design requested by the optimizer.
One such row can cause several underlying model evaluations in a composite evaluator.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields


@dataclass(frozen=True, slots=True)
class ModelWorkPolicy:
    """Limit actual evaluator rows across one complete operation.

    Parameters
    ----------
    maximum_rows : int or None, default=None
        Maximum total rows evaluated by underlying models. This includes low- and high-fidelity
        evaluation, initial
        compensation trials, solver trials, and result verification. ``None``
        preserves the unrestricted default. Logical solution space optimization (SSO) rows are
        separate.
    """

    maximum_rows: int | None = None

    def __post_init__(self) -> None:
        """Reject negative and noninteger row limits."""
        if self.maximum_rows is not None and (
            isinstance(self.maximum_rows, bool)
            or not isinstance(self.maximum_rows, int)
            or self.maximum_rows < 0
        ):
            raise ValueError("maximum_rows must be a nonnegative integer or None")


@dataclass(frozen=True, slots=True)
class ModelWorkSummary:
    """Count actual rows evaluated by the underlying models independently of retained supporting
    data.
    Evaluation categories divide counts into low-fidelity, high-fidelity, and ordinary model
    evaluations.
    Low fidelity uses an approximate model; high fidelity uses the more detailed model.

    Attributes
    ----------
    total_rows : int
        All attempted rows evaluated by the underlying model. Rejected work never increments counts.
    low_rows, high_rows, base_rows : int
        Rows assigned to low-fidelity, high-fidelity, or ordinary model-evaluation categories.
        These separate categories sum to ``total_rows``.
    """

    total_rows: int = 0
    low_rows: int = 0
    high_rows: int = 0
    base_rows: int = 0

    def __post_init__(self) -> None:
        """Require consistent nonnegative integer counts in actual-row units."""
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{item.name} must be a nonnegative integer")
        if self.total_rows != self.low_rows + self.high_rows + self.base_rows:
            raise ValueError("total_rows must equal low_rows + high_rows + base_rows")


class ModelWorkLimitError(RuntimeError):
    """Signal a rejected model call with the actual completed-work summary."""

    def __init__(self, summary: ModelWorkSummary) -> None:
        """Retain read-only completed-work evidence for the rejected call.

        Parameters
        ----------
        summary : ModelWorkSummary
            Actual attempted rows before the inadmissible call.
        """
        super().__init__("model_work maximum_rows would be exceeded")
        self.summary = summary


@dataclass(slots=True)
class _ModelWorkBudget:
    """Changeable counters owned by one operation; never shared globally."""

    policy: ModelWorkPolicy
    counts: dict[str, int] = field(default_factory=lambda: {"low": 0, "high": 0, "base": 0})

    def summary(self) -> ModelWorkSummary:
        """Return a read-only snapshot of actual model row counts."""
        return ModelWorkSummary(
            sum(self.counts.values()), self.counts["low"], self.counts["high"], self.counts["base"]
        )

    def charge(self, rows: int, channel: str) -> None:
        """Check a model batch before evaluation, then record its attempted rows."""
        total = sum(self.counts.values())
        if self.policy.maximum_rows is not None and total + rows > self.policy.maximum_rows:
            raise ModelWorkLimitError(self.summary())
        self.counts[channel] += rows


_CURRENT_WORK: ContextVar[_ModelWorkBudget | None] = ContextVar("sso_model_work", default=None)


@contextmanager
def _model_work_operation(
    policy: ModelWorkPolicy, budget: _ModelWorkBudget | None = None
) -> Iterator[_ModelWorkBudget]:
    """Share one physical model-row budget through nested evaluator adapters.

    Parameters
    ----------
    policy : ModelWorkPolicy
        Row limit for this operation. A nested finite limit can tighten the
        active limit, but it cannot increase it.
    budget : _ModelWorkBudget or None
        Existing operation ledger to install when no enclosing ledger exists.
        Otherwise, create a ledger from ``policy``.

    Yields
    ------
    _ModelWorkBudget
        Active ledger, shared by every nested adapter in this operation.

    Notes
    -----
    A context-local ledger makes nested adapters charge the same physical work.
    It avoids counting each logical adapter call as another model evaluation.
    The owning context restores the prior ledger after success or failure.
    A tighter nested limit remains active until the owning operation ends.
    """
    current = _CURRENT_WORK.get()
    if current is not None:
        if policy.maximum_rows is not None and (
            current.policy.maximum_rows is None or policy.maximum_rows < current.policy.maximum_rows
        ):
            current.policy = policy
        yield current
        return
    owned = budget or _ModelWorkBudget(policy)
    token = _CURRENT_WORK.set(owned)
    try:
        yield owned
    finally:
        _CURRENT_WORK.reset(token)
