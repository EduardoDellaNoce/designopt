"""Count and optionally limit model evaluations in solution space optimization (SSO).

An operation is one optimizer run, one composite evaluator call, or one ``evaluate`` call with
its own ``model_work`` policy. Each operation owns a ledger: a set of row counters and an optional
row cap. Operations can nest. A model row counts in the ledger of every enclosing operation, and
each cap limits only the rows of its own operation.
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
from typing import Literal

type WorkChannel = Literal["low", "high", "base"]


@dataclass(frozen=True, slots=True)
class ModelWorkPolicy:
    """Limit the actual evaluator rows of one operation.

    Parameters
    ----------
    maximum_rows : int or None, default=None
        Maximum total rows evaluated by underlying models in one operation. This includes
        low- and high-fidelity evaluation, initial compensation trials, solver trials, and
        result verification. An optimizer's policy limits its whole run. An evaluator's policy
        limits each ``evaluate()`` call. ``None`` sets no cap. Logical solution space
        optimization (SSO) rows are separate.

    Raises
    ------
    ValueError
        If ``maximum_rows`` is neither a nonnegative integer nor ``None``.
    """

    maximum_rows: int | None = None

    def __post_init__(self) -> None:
        """Reject negative and noninteger row limits.

        No call-time inputs.

        Read ``maximum_rows`` from the work policy. A supplied cap is a nonnegative
        non-Boolean integer; None leaves the actual-row budget uncapped. This check
        neither evaluates a model nor changes completed-work counters.

        Returns
        -------
        None
            No return value.
        """
        if self.maximum_rows is not None and (
            isinstance(self.maximum_rows, bool)
            or not isinstance(self.maximum_rows, int)
            or self.maximum_rows < 0
        ):
            raise ValueError("maximum_rows must be a nonnegative integer or None")


@dataclass(frozen=True, slots=True)
class ModelWorkSummary:
    """Count the rows that the underlying models actually evaluated.

    The counts do not depend on which supporting data a run retains.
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

    Raises
    ------
    ValueError
        If a count is not a nonnegative integer, or the category counts do not sum to
        ``total_rows``.
    """

    total_rows: int = 0
    low_rows: int = 0
    high_rows: int = 0
    base_rows: int = 0

    def __post_init__(self) -> None:
        """Require consistent nonnegative integer counts in actual-row units.

        No call-time inputs.

        Read ``low_rows``, ``high_rows``, ``base_rows``, and ``total_rows``.
        Every count is a nonnegative non-Boolean integer in actual evaluated-row units.
        The total equals the sum of the three levels, so accounting cannot silently
        omit a model level or count a row twice in its aggregate.

        Returns
        -------
        None
            No return value.
        """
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
            Rows that the operation whose cap rejected the batch completed before the
            rejected batch.

        Returns
        -------
        None
            No return value.
        """
        super().__init__("model_work maximum_rows would be exceeded")
        self.summary = summary


@dataclass(slots=True)
class _ModelWorkLedger:
    """Changeable row counters and the row cap of one operation; never shared globally.

    Attributes
    ----------
    policy : ModelWorkPolicy
        Row cap of this operation.
    counts : dict of {"low", "high", "base"} to int
        Rows counted so far in each channel: ``"low"``, ``"high"``, and ``"base"``.
    """

    policy: ModelWorkPolicy
    counts: dict[WorkChannel, int] = field(default_factory=lambda: {"low": 0, "high": 0, "base": 0})

    def summary(self) -> ModelWorkSummary:
        """Return a read-only snapshot of the rows that this operation counted.

        No call-time inputs.

        Returns
        -------
        ModelWorkSummary
            Total rows and the low-fidelity, high-fidelity, and ordinary rows.
        """
        return ModelWorkSummary(
            sum(self.counts.values()), self.counts["low"], self.counts["high"], self.counts["base"]
        )

    def admits(self, rows: int) -> bool:
        """Return whether ``rows`` more model rows stay within this operation's cap.

        Parameters
        ----------
        rows : int
            Nonnegative number of rows in the next batch.

        Returns
        -------
        bool
            True when the operation has no cap, or the counted rows plus ``rows`` are at most
            ``policy.maximum_rows``. A batch that would exceed the cap is rejected whole.
        """
        maximum = self.policy.maximum_rows
        return maximum is None or sum(self.counts.values()) + rows <= maximum


# The ledgers of the active operations, outermost first. A context variable keeps the
# stack separate for each thread and asynchronous task.
_ACTIVE_LEDGERS: ContextVar[tuple[_ModelWorkLedger, ...]] = ContextVar("sso_model_work", default=())


@contextmanager
def _model_work_operation(
    policy: ModelWorkPolicy, ledger: _ModelWorkLedger | None = None
) -> Iterator[_ModelWorkLedger]:
    """Make an operation's ledger count every model row inside this context.

    Parameters
    ----------
    policy : ModelWorkPolicy
        Row cap of the operation. It is used only when ``ledger`` is ``None``.
    ledger : _ModelWorkLedger or None
        Existing ledger of an operation that spans several contexts, such as an optimizer
        run that enters this context once for each evaluated batch. ``None`` creates a new
        ledger from ``policy``.

    Yields
    ------
    _ModelWorkLedger
        The ledger of this operation. It counts the rows of this operation only, including
        the rows of nested operations.

    Notes
    -----
    The context pushes the ledger on the stack of active ledgers and removes it after
    success or failure. Nested operations push their own ledgers. :func:`_charge_model_rows`
    then increments every active ledger, so each operation reports its own rows, and an
    enclosing operation also includes the rows of the operations inside it. Each cap limits
    only its own operation: a nested cap never changes an enclosing cap.
    """
    owned = _ModelWorkLedger(policy) if ledger is None else ledger
    token = _ACTIVE_LEDGERS.set((*_ACTIVE_LEDGERS.get(), owned))
    try:
        yield owned
    finally:
        _ACTIVE_LEDGERS.reset(token)


def _charge_model_rows(rows: int, channel: WorkChannel) -> None:
    """Admit one model batch against every active cap, then count it in every active ledger.

    Parameters
    ----------
    rows : int
        Nonnegative number of design rows that the model will evaluate.
    channel : {"low", "high", "base"}
        Category of the rows: low fidelity, high fidelity, or an ordinary model.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ModelWorkLimitError
        If the batch would exceed the cap of any active operation. The innermost such
        operation supplies the summary. No ledger counts a rejected batch.

    Notes
    -----
    The check runs before any ledger changes, so the counts describe only admitted batches.
    Without an active operation, the rows are not counted.
    """
    ledgers = _ACTIVE_LEDGERS.get()
    for ledger in reversed(ledgers):
        if not ledger.admits(rows):
            raise ModelWorkLimitError(ledger.summary())
    for ledger in ledgers:
        ledger.counts[channel] += rows
