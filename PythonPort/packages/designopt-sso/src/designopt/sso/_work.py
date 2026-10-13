"""Limit model evaluations and numeric allocations in solution space optimization (SSO).

Each operation owns its counters. Nested evaluators share the same counter for underlying model
rows.
Logical design-row budgets remain separate from actual model-row counts.
Allocation checks estimate dense arrays before the operation creates them.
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

from designopt.core import ResourceBudgetPolicy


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


@dataclass(frozen=True, slots=True)
class SsoResourcePolicy:
    """Bound proposal, trimming, reuse, and retained component evidence.

    Parameters
    ----------
    maximum_sample_rows, maximum_proposal_rows, maximum_trim_rows, maximum_reused_rows : int
        Positive limits on evaluated batches, operation-total sampler proposals,
        assembled trimming rows, and reused rows. Proposal rows retain the
        sampler's reported units (local component proposals for independent sampling).
        Supplemental padding counts full-design rows. Simple shape completion
        counts generated local rows. All three share the operation-total allowance.
    maximum_trimming_candidates : int
        Operation limit on candidate cuts considered by one trimming search.
    maximum_diagnostics : int
        Maximum retained cut diagnostics per iteration; excess history is
        omitted while small work counters remain available.
    maximum_memory_bytes : int
        Conservative dense sample/label allocation estimate enforced before
        owned concatenation. Custom supplied functions and objects own their internal allocation.
    """

    maximum_sample_rows: int = 2_000_000
    maximum_proposal_rows: int = 2_000_000
    maximum_trim_rows: int = 2_000_000
    maximum_reused_rows: int = 2_000_000
    maximum_trimming_candidates: int = 2_000_000
    maximum_diagnostics: int = 100_000
    maximum_memory_bytes: int = 512 * 1024 * 1024

    def __post_init__(self) -> None:
        """Require positive finite integer limits."""
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{item.name} must be a positive integer")

    @classmethod
    def from_resource_policy(cls, policy: ResourceBudgetPolicy) -> SsoResourcePolicy:
        """Adapt only computational limits from the shared resource policy.

        Parameters
        ----------
        policy : ResourceBudgetPolicy
            Workspace-wide vocabulary of allocation and output limits.

        Returns
        -------
        SsoResourcePolicy
            Scoped solution space optimization (SSO) policy with proposal/candidate limits from
            evaluations,
            row limits from samples, and history limits from output rows.
        """
        if not isinstance(policy, ResourceBudgetPolicy):
            raise TypeError("policy must be ResourceBudgetPolicy")
        return cls(
            policy.maximum_samples,
            policy.maximum_evaluations,
            policy.maximum_samples,
            policy.maximum_samples,
            policy.maximum_evaluations,
            policy.maximum_output_rows,
            policy.maximum_memory_estimate_bytes,
        )

    def require_rows(self, rows: int, limit: str) -> None:
        """Reject an owned allocation or work estimate above a scoped limit.

        Parameters
        ----------
        rows : int
            Nonnegative exact row/candidate/diagnostic count.
        limit : str
            Name of the corresponding row/candidate/diagnostic maximum.

        Raises
        ------
        ValueError
            If count or limit name is invalid.
        OverflowError
            If the declared work exceeds its scoped maximum.
        """
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
            raise ValueError("rows must be a nonnegative integer")
        if limit not in {item.name for item in fields(self)} - {"maximum_memory_bytes"}:
            raise ValueError("limit must name an SSO row, candidate, or diagnostic maximum")
        if rows > getattr(self, limit):
            raise OverflowError(f"SSO {limit} exceeded")

    def require_allocation(self, rows: int, dimension: int) -> None:
        """Check simultaneous sample and label allocations before work starts. Use Python integer
        arithmetic.
        A label channel is a Boolean array containing one classification per sample.

        Parameters
        ----------
        rows, dimension : int
            Nonnegative sample count and design-coordinate width. Three
            simultaneous arrays include float samples, float scores, and five
            Boolean label channels.

        Raises
        ------
        ValueError
            If a dimension is not a nonnegative integer.
        OverflowError
            If the dense allocation estimate exceeds ``maximum_memory_bytes``.
        """
        for name, value in (("rows", rows), ("dimension", dimension)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if rows * (dimension * 8 + 8 + 5) * 3 > self.maximum_memory_bytes:
            raise OverflowError("SSO maximum_memory_bytes exceeded")


@dataclass(slots=True)
class _SamplingWork:
    """Share proposal admission and counts across one component optimization.

    Parameters
    ----------
    policy : SsoResourcePolicy
        Operation-total proposal and owned-allocation limits.
    proposals, batches : int
        Completed sampler proposals and batches in their reported units.
        Padding uses complete design rows. Simple shape completion uses local rows.
    retained_rows : int
        Other sample rows retained while constructing padding or shape augmentation.

    Notes
    -----
    One state object covers candidates, padding, and complementary shape sampling.
    Allocation checks use the same policy before owned arrays are assembled.
    Custom samplers own their internal work; reported work is checked on return.
    """

    policy: SsoResourcePolicy
    proposals: int = 0
    batches: int = 0
    retained_rows: int = 0

    @property
    def remaining(self) -> int:
        """Return proposal rows still available in this operation."""
        return self.policy.maximum_proposal_rows - self.proposals

    def require(self, proposals: int) -> None:
        """Admit known work before a sampler generates additional proposals.

        Parameters
        ----------
        proposals : int
            Nonnegative additional rows in the sampler's declared units.

        Raises
        ------
        ValueError
            If the proposal count is not a nonnegative integer.
        OverflowError
            If existing and requested proposals exceed the operation limit.
        """
        self.policy.require_rows(proposals, "maximum_proposal_rows")
        self.policy.require_rows(self.proposals + proposals, "maximum_proposal_rows")

    def charge(self, proposals: int, batches: int) -> None:
        """Record completed sampling without losing its operation-total budget.

        Parameters
        ----------
        proposals, batches : int
            Actual nonnegative proposal rows and completed batches.

        Raises
        ------
        ValueError
            If the batch count is not a nonnegative integer.
        OverflowError
            If the reported proposals exceed the operation limit.
        """
        if isinstance(batches, bool) or not isinstance(batches, int) or batches < 0:
            raise ValueError("batches must be a nonnegative integer")
        self.require(proposals)
        self.proposals += proposals
        self.batches += batches
