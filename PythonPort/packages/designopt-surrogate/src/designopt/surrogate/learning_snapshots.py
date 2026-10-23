"""Retain the history of active learning: round records and selected model state.

Policies choose metrics only, parameters, periodic model checkpoints, or every model.
Capture pre-update state at retained iterations and keep the final fitted model in the result.
A round history stores or streams each completed round record and keeps the final checkpoint.

A snapshot is an independent saved copy of model state. A checkpoint saves a complete
model at selected rounds.
A deep copy also copies nested data, which keeps later model updates from changing the
saved state.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol


class ModelParameterSnapshotter[T](Protocol):
    """Extract a bounded, replay-relevant parameter snapshot from a model.

    A snapshot is a saved model-state copy. These parameters should describe state
    relevant to later reconstruction.
    A Python Protocol specifies the required call interface without requiring
    inheritance. Matching it by available methods is structural typing.
    """

    def __call__(self, model: T) -> object:
        """Return lightweight parameters describing ``model`` before update.

        Parameters
        ----------
        model : T
            Fitted pre-update regression or classification model selected by the
            snapshot policy. The snapshotter needs no fit or update capability.

        Returns
        -------
        object
            Parameter or state data to retain in the iteration record. The
            active-learning workflow deep-copies the data before storing it.

        Notes
        -----
        A snapshot is saved state. A deep copy also copies nested data so later changes
        do not alter that saved state.
        """
        ...


class SnapshotMode(StrEnum):
    """Available active-learning history retention modes."""

    METRICS_ONLY = "metrics-only"
    PARAMETERS = "parameters"
    CHECKPOINTS = "checkpoints"
    FULL_MODELS = "full-models"


@dataclass(frozen=True, slots=True)
class ActiveLearningSnapshotPolicy:
    """Choose the pre-update active-learning state that round records retain.

    ``FULL_MODELS`` copies the full pre-update model at every iteration and is the
    default. ``CHECKPOINTS`` deep-copies full models at
    its interval. ``PARAMETERS`` calls ``parameter_snapshotter`` at selected iterations.
    ``METRICS_ONLY`` retains no extra model state. The policy is deterministic
    (reproducible for the same inputs): the same settings retain the same rounds.

    Parameters
    ----------
    mode : SnapshotMode, default=SnapshotMode.FULL_MODELS
        Kind of snapshot retained in iteration records.
    cadence : int, default=1
        Positive one-based interval for parameter and checkpoint snapshots.
    retain_final : bool, default=True
        Also retain the final iteration when it is off interval. The final
        post-update model is always present in the result independently.
        Workflows expose this pre-update record as final_checkpoint.
        The workflows decide finality before the update of each round, so the live
        event of the final round already carries its snapshot.
    parameter_snapshotter : ModelParameterSnapshotter, optional
        Required only for ``PARAMETERS`` mode and rejected for other modes.

    Raises
    ------
    TypeError
        If ``mode`` is not a :class:`SnapshotMode`, ``cadence`` is not an integer
        (Booleans are rejected), or ``retain_final`` is not Boolean.
    ValueError
        If ``cadence`` is not positive, if ``parameter_snapshotter`` is missing in
        ``PARAMETERS`` mode or supplied in another mode, or if ``FULL_MODELS`` mode
        has ``cadence`` other than 1 or ``retain_final=False``.

    Notes
    -----
    A snapshot is an independent saved state copy. A checkpoint saves a complete model
    at selected rounds.
    A deep copy also copies nested data. Cadence is the interval between retained
    rounds, counted from one.

    Memory and run-time cost. Each full-model snapshot holds a deep copy of the
    pre-update model. A Gaussian process with ``n`` training rows stores its training
    arrays and an ``n``-by-``n`` covariance factor, about ``8 * n**2`` bytes.
    ``FULL_MODELS`` keeps one copy per round, so a run that adds ``b`` rows per round for
    ``k`` rounds keeps about ``8 * k * (n + k * b)**2`` bytes at most.
    ``CHECKPOINTS`` keeps about ``k / cadence + 1`` copies. ``PARAMETERS`` keeps what
    ``parameter_snapshotter`` returns. The copy time grows with the copied state.
    The library does not limit this memory. Choose the mode, the cadence, and the
    iteration count so the retained copies fit the available memory.

    The full-model default serves education and inspection first. With every
    pre-update model, a reader can plot iteration progress and reconstruct the
    predictions of any earlier round. Its cost is the memory and copy time above. Select
    ``SnapshotMode.METRICS_ONLY`` for long runs or large models when that history is not
    needed. The fitted models and the selected designs do not depend on the mode.
    """

    mode: SnapshotMode = SnapshotMode.FULL_MODELS
    cadence: int = 1
    retain_final: bool = True
    parameter_snapshotter: ModelParameterSnapshotter[Any] | None = field(
        default=None,
        repr=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.mode, SnapshotMode):
            raise TypeError("mode must be SnapshotMode")
        if isinstance(self.cadence, bool) or not isinstance(self.cadence, int):
            raise TypeError("cadence must be an integer")
        if self.cadence <= 0:
            raise ValueError("cadence must be positive")
        if not isinstance(self.retain_final, bool):
            raise TypeError("retain_final must be bool")
        if self.mode is SnapshotMode.PARAMETERS:
            if self.parameter_snapshotter is None:
                raise ValueError("parameter snapshots require parameter_snapshotter")
        elif self.parameter_snapshotter is not None:
            raise ValueError("parameter_snapshotter is only valid for parameter snapshots")
        if self.mode is SnapshotMode.FULL_MODELS and (self.cadence != 1 or not self.retain_final):
            raise ValueError("full-model snapshots retain every iteration")

    def retains_iteration(
        self, iteration: int, total_iterations: int, *, actual_final: bool = False
    ) -> bool:
        """Return whether a one-based iteration retains additional state.

        Parameters
        ----------
        iteration : int
            One-based iteration being recorded, from 1 to ``total_iterations``.
        total_iterations : int
            Nonnegative total number of requested iterations.
        actual_final : bool, default=False
            Whether this is the actual final round, including early termination.

        Returns
        -------
        bool
            ``True`` when the configured policy retains this iteration.

        Raises
        ------
        ValueError
            If either count is not an integer, ``total_iterations`` is negative, or
            ``iteration`` lies outside ``1..total_iterations``.

        Notes
        -----
        One-based numbering starts at one. The cadence is the configured interval
        between saved rounds.
        """

        if (
            isinstance(iteration, bool)
            or not isinstance(iteration, int)
            or isinstance(total_iterations, bool)
            or not isinstance(total_iterations, int)
            or total_iterations < 0
            or iteration < 1
            or iteration > total_iterations
        ):
            raise ValueError("iteration must lie within the requested iteration count")
        if self.mode is SnapshotMode.METRICS_ONLY:
            return False
        if self.mode is SnapshotMode.FULL_MODELS:
            return True
        return iteration % self.cadence == 0 or (
            self.retain_final and (actual_final or iteration == total_iterations)
        )


def _resolve_snapshot_policy(
    snapshot_policy: ActiveLearningSnapshotPolicy | None,
) -> ActiveLearningSnapshotPolicy:
    """Return the effective snapshot policy of a trainer.

    Parameters
    ----------
    snapshot_policy : ActiveLearningSnapshotPolicy or None
        Requested policy. None selects the default full-model policy.

    Returns
    -------
    ActiveLearningSnapshotPolicy
        The requested policy, or a new default policy.

    Raises
    ------
    TypeError
        If ``snapshot_policy`` is neither a policy nor None.
    """

    if snapshot_policy is not None and not isinstance(
        snapshot_policy, ActiveLearningSnapshotPolicy
    ):
        raise TypeError("snapshot_policy must be ActiveLearningSnapshotPolicy or None")
    return ActiveLearningSnapshotPolicy() if snapshot_policy is None else snapshot_policy


def _capture_model_snapshot[T](
    policy: ActiveLearningSnapshotPolicy,
    model: T,
    iteration: int,
    total_iterations: int,
    *,
    actual_final: bool = False,
) -> tuple[object | None, T | None]:
    """Capture policy-selected pre-update parameters or a complete model.

    Parameters
    ----------
    policy : ActiveLearningSnapshotPolicy
        Mode, interval and final-round retention controls.
    model : T
        Fitted pre-update model, without requiring a common fitting protocol.
    iteration, total_iterations : int
        Current one-based round and requested nonnegative round count.
    actual_final : bool, default=False
        Current round is final because the evaluation budget, the iteration count, or a
        round without a novel design forbids the next round.

    Returns
    -------
    tuple
        Deep-copied (parameter_payload, model_snapshot), with only the selected
        mode populated. Both entries are None when no state is retained.

    Raises
    ------
    ValueError
        If the current iteration lies outside the requested range.

    Notes
    -----
    Apply the selected mode and iteration interval before copying state. Actual-final
    handling retains the final pre-update state when configured, even after an early
    stop.

    A snapshot stores pre-update model state. Deep copying recursively copies nested
    data according to each object's copying rules. This preserves the saved state
    when later updates change the mutable model. Mutable means its state can change.
    One-based round numbering starts at one.
    """

    if not policy.retains_iteration(iteration, total_iterations, actual_final=actual_final):
        return None, None
    if policy.mode is SnapshotMode.PARAMETERS:
        snapshotter = policy.parameter_snapshotter
        assert snapshotter is not None
        return copy.deepcopy(snapshotter(model)), None
    return None, copy.deepcopy(model)


@dataclass(slots=True)
class _RoundHistory[R]:
    """Store, stream, and count the completed round records of one learning run.

    Parameters
    ----------
    retain_trace : bool
        Store every completed record in ``records``.
    trace_sink : callable or None
        Receive every completed record as it completes, also when it is not stored.
    retain_final : bool, default=False
        The snapshot policy keeps the pre-update state of the final round.

    Attributes
    ----------
    records : list
        Stored records in completion order. Empty when ``retain_trace`` is false.
    final_checkpoint : record or None
        The newest record when it carries pre-update model state and ``retain_final`` is
        true. Otherwise None.
    completed_rounds : int
        Number of completed rounds, also when no record is stored. A completed round
        evaluated at least one design and updated the model.

    Notes
    -----
    The trainers decide finality before each update, so the record of the final round
    already carries its snapshot when it reaches the sink. After the run,
    ``final_checkpoint`` is therefore the final round's record, or None in metrics-only
    mode, with ``retain_final=False``, or when no round runs. A final round that
    evaluated nothing still keeps its checkpoint, although it does not count as
    completed.
    The trace is the sequence of completed-round records; streaming passes each record to
    a caller function as it completes.

    A round that requested designs but evaluated none still produces a record. The record
    shows what the round requested and why nothing was evaluated. The round does not
    count as completed, because it neither added an observation nor changed the model.
    Every trainer uses this one definition, so ``completed_rounds`` equals the number of
    model updates after the initial fit.
    """

    retain_trace: bool
    trace_sink: Callable[[R], None] | None
    retain_final: bool = False
    records: list[R] = field(default_factory=list)
    final_checkpoint: R | None = None
    completed_rounds: int = 0

    def add(self, record: R, *, evaluated: bool, has_snapshot: bool = False) -> None:
        """Store and stream one round record, and count it when the round completed.

        Parameters
        ----------
        record : R
            Immutable record of the round.
        evaluated : bool
            The round evaluated at least one design and updated the model. Only such a
            round increases ``completed_rounds``.
        has_snapshot : bool, default=False
            The record carries pre-update parameters or a model copy.
        """
        if evaluated:
            self.completed_rounds += 1
        if self.retain_trace:
            self.records.append(record)
        self.final_checkpoint = record if self.retain_final and has_snapshot else None
        if self.trace_sink is not None:
            self.trace_sink(record)
