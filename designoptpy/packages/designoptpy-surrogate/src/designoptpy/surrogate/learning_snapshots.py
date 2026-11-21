# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Retain the history of active learning: round records and selected model state.

Policies choose metrics only, parameters, periodic model checkpoints, or every model.
The module captures pre-update state at retained model updates, and the result keeps the
final fitted model. The cadence counts completed model updates.
A round history stores or streams each completed round record and keeps the final checkpoint.

A snapshot is an independent saved copy of model state. A checkpoint saves a complete
model at selected rounds.
A deep copy also copies nested data, which keeps later model updates from changing the
saved state.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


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

    ``FULL_MODELS`` copies the full pre-update model at every model update and is the
    default. ``CHECKPOINTS`` deep-copies full models at
    its interval. ``PARAMETERS`` calls ``parameter_snapshotter`` at selected updates.
    ``METRICS_ONLY`` retains no extra model state. Only a round that updates the model
    can hold a snapshot; the record of a round without an update holds none. The
    policy is deterministic (reproducible for the same inputs): the same settings
    retain the same updates.

    Parameters
    ----------
    mode : SnapshotMode, default=SnapshotMode.FULL_MODELS
        Kind of snapshot retained in iteration records.
    cadence : int, default=1
        Positive interval for parameter and checkpoint snapshots, counted in completed
        model updates. These modes keep the first update,
        whose pre-update model is the initial model, and every ``cadence``-th update.
    retain_final : bool, default=True
        Also retain the final update when it is off interval. The final
        post-update model is always present in the result independently.
        Workflows expose this pre-update record as final_checkpoint.
        The iteration count or the evaluation budget can end the run. The workflows then
        know before the update that it is final, so its record and its live event carry
        the snapshot. Rounds without an update can end the run instead. Then the record
        of the final update follows the cadence, and only final_checkpoint carries it.
    parameter_snapshotter : ModelParameterSnapshotter, optional
        Required only for ``PARAMETERS`` mode and rejected for other modes.

    Raises
    ------
    TypeError
        If ``mode`` is not a :class:`SnapshotMode`, ``cadence`` is not an integer
        (Booleans are rejected), or ``retain_final`` is not Boolean.
    ValueError
        If ``cadence`` is not positive. If ``parameter_snapshotter`` is missing in
        ``PARAMETERS`` mode or supplied in another mode. If ``FULL_MODELS`` mode has
        ``cadence`` other than 1 or ``retain_final=False``.

    Notes
    -----
    A snapshot is an independent saved state copy. A checkpoint saves a complete model
    at selected updates.
    A deep copy also copies nested data. Cadence is the interval between retained
    model updates, counted from one.

    Why the cadence counts updates. A retained pre-update model shows the model before
    one change. When the cadence counts completed updates, each copy belongs to one
    model change, and a round without an update copies no unchanged model.

    The first update keeps the initial model, because its pre-update model is the
    initial model. ``CHECKPOINTS`` with ``cadence=k`` therefore keeps the initial model
    and the model before every ``k``-th update.

    How the final update is kept. The workflows copy the pre-update state before an
    update, so they must decide before the update whether to keep it. The iteration
    count and the evaluation budget show this in advance. Rounds without a novel design
    do not: they can follow any update and end the run without a further update. With
    ``retain_final``, the workflows therefore also copy the pre-update state of each
    update that the cadence skips and hold it as a pending snapshot. The next update
    discards it. At the end of the run, the pending snapshot of the final update becomes
    final_checkpoint, a copy of its record with the snapshot attached. The trace record
    and the live event keep the cadence decision, so the record of a round without an
    update holds no snapshot.

    Memory and run-time cost. Each full-model snapshot holds a deep copy of the
    pre-update model. A Gaussian process with ``n`` training rows stores its training
    arrays and an ``n``-by-``n`` covariance factor, about ``8 * n**2`` bytes.

    - ``FULL_MODELS`` keeps one copy per update. A run that adds ``b`` rows per update
      for ``k`` updates keeps about ``8 * k * (n + k * b)**2`` bytes at most.
    - ``CHECKPOINTS`` keeps about ``k / cadence + 2`` copies (the first, every
      ``cadence``-th, and the final update).
    - ``PARAMETERS`` keeps what ``parameter_snapshotter`` returns.

    The copy time grows with the copied state.
    With ``retain_final``, the pending snapshot makes ``CHECKPOINTS`` copy the model at
    every update, as ``FULL_MODELS`` does, and ``PARAMETERS`` call its snapshotter at
    every update. They hold at most one pending copy at a time. Set
    ``retain_final=False`` to copy only on the cadence.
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
        """Validate snapshot cadence and mode-specific retention requirements.

        No call-time inputs.

        The method reads ``mode``, ``cadence``, ``retain_final``, and
        ``parameter_snapshotter``. It requires SnapshotMode, a positive non-Boolean
        cadence, and a Boolean final flag. Parameter mode requires its snapshot
        callback; other modes forbid it. Full-model mode retains every iteration and the
        final state. These combinations keep the reported retention policy consistent
        with the snapshots that training can produce.

        Returns
        -------
        None
            No return value.
        """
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

    def retains_update(
        self, update_number: int, total_iterations: int, *, actual_final: bool = False
    ) -> bool:
        """Return whether a one-based model update retains its pre-update state.

        Parameters
        ----------
        update_number : int
            One-based number of the model update after initialization, from 1 to
            ``total_iterations``. A round without an update has no update number.
        total_iterations : int
            Nonnegative total number of requested iterations. No run makes more
            updates than iterations.
        actual_final : bool, default=False
            Whether this update is the actual final update, including early termination.

        Returns
        -------
        bool
            ``True`` when the configured policy retains this update.

        Raises
        ------
        ValueError
            If either count is not an integer, ``total_iterations`` is negative, or
            ``update_number`` lies outside ``1..total_iterations``.

        Notes
        -----
        Parameter and checkpoint modes keep the first update, every ``cadence``-th
        update, and, with ``retain_final``, the final update. The first update holds the
        initial model. The prior model of update ``k * cadence`` is the model before that
        update.
        """

        if (
            isinstance(update_number, bool)
            or not isinstance(update_number, int)
            or isinstance(total_iterations, bool)
            or not isinstance(total_iterations, int)
            or total_iterations < 0
            or update_number < 1
            or update_number > total_iterations
        ):
            raise ValueError("update_number must lie within the requested iteration count")
        if self.mode is SnapshotMode.METRICS_ONLY:
            return False
        if self.mode is SnapshotMode.FULL_MODELS:
            return True
        return (
            update_number == 1
            or update_number % self.cadence == 0
            or (self.retain_final and (actual_final or update_number == total_iterations))
        )


class MissingModelSnapshotWarning(UserWarning):
    """Warn that a plotted learning record keeps no model snapshot.

    :func:`designoptpy.surrogate.plotting.plot_top_down_iteration_progress` draws the
    boundaries that the pre-update model of a round predicts. A record without that model
    keeps only measured data: the snapshot policy skipped its update (``CHECKPOINTS`` or
    ``PARAMETERS`` between their cadence steps), retained none (``METRICS_ONLY``), or the
    round made no update. The plot then draws an observation-only figure for the record:
    the observed designs and the selected designs, without predicted boundaries. It warns
    once per call with this category and names every such iteration number.

    Observations locate the measured designs, but a fitted boundary needs the model state
    before the update, so the plot cannot reconstruct it. Retain ``FULL_MODELS`` (the
    default) to draw every boundary. To silence or escalate the warning, filter this
    category with :func:`warnings.filterwarnings` or :func:`warnings.catch_warnings`.
    """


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
    update_number: int,
    total_iterations: int,
    *,
    actual_final: bool = False,
) -> tuple[object | None, T | None]:
    """Capture policy-selected pre-update parameters or a complete model.

    Parameters
    ----------
    policy : ActiveLearningSnapshotPolicy
        Mode, interval and final-update retention controls.
    model : T
        Fitted pre-update model, without requiring a common fitting protocol.
    update_number, total_iterations : int
        One-based number of the coming model update and requested nonnegative round
        count. The round history calls this function only in a round that updates the
        model.
    actual_final : bool, default=False
        True treats the coming update as final. This holds when the evaluation budget or
        the iteration count forbids the next round, or when the round history captures a
        pending final snapshot.

    Returns
    -------
    tuple
        Deep-copied (parameter_payload, model_snapshot), with only the selected
        mode populated. Both entries are None when no state is retained.

    Raises
    ------
    ValueError
        If the update number lies outside the requested range.

    Notes
    -----
    The function applies the selected mode and update interval before it copies state.
    Actual-final handling retains the final pre-update state when configured, even
    after an early stop.

    A snapshot stores pre-update model state. Deep copying recursively copies nested
    data according to each object's copying rules. This preserves the saved state
    when later updates change the mutable model. Mutable means its state can change.
    One-based update numbering starts at one.
    """

    if not policy.retains_update(update_number, total_iterations, actual_final=actual_final):
        return None, None
    if policy.mode is SnapshotMode.PARAMETERS:
        snapshotter = policy.parameter_snapshotter
        assert snapshotter is not None
        return copy.deepcopy(snapshotter(model)), None
    return None, copy.deepcopy(model)


@dataclass(slots=True)
class _RoundHistory[R: DataclassInstance]:
    """Store, stream, and count the completed round records of one learning run.

    Parameters
    ----------
    retain_trace : bool
        True stores every completed record in ``records``.
    trace_sink : callable or None
        The history passes every completed record to this callable as the record
        completes, also when it is not stored.
    retain_final : bool, default=False
        The snapshot policy keeps the pre-update state of the final update.

    Attributes
    ----------
    records : list
        Stored records in completion order. Empty when ``retain_trace`` is false.
    final_checkpoint : record or None
        The record of the newest model update with its pre-update model state, when
        ``retain_final`` is true and the policy keeps model state. Otherwise None.
    completed_rounds : int
        Number of completed rounds, also when no record is stored. A completed round
        evaluated at least one design and updated the model.
    pending_final_state : tuple or None
        Pre-update ``(parameters, model)`` of the coming update when the cadence skips
        it but ``retain_final`` keeps it if it is final. :meth:`snapshot_before_update`
        sets it, and :meth:`add` consumes it. Otherwise None.

    Notes
    -----
    A record type is a dataclass with the fields ``model_before_update`` and
    ``model_parameters_before_update``, so the history can attach a pending snapshot to
    a copy of a record.

    When the iteration count or the evaluation budget ends the run, the trainers know
    before the update that it is final. The record of the final update then carries its
    snapshot when it reaches the sink, and ``final_checkpoint`` is that record. Rounds
    without a novel design can also end the run, and they can follow any update. The
    trainers cannot know this before the update. With ``retain_final``, the history
    therefore holds the pre-update state of each update that the cadence skips as a
    pending snapshot. :meth:`add` makes ``final_checkpoint`` a copy of the record of
    that update with the pending snapshot attached, and the next update replaces it. The
    stored and streamed record keeps the cadence decision. After the run,
    ``final_checkpoint`` is therefore the final update with its pre-update state, or
    None in metrics-only mode, with ``retain_final=False``, or when no update runs.
    The trace is the sequence of completed-round records; streaming passes each record to
    a caller function as it completes.

    A round that requested designs but evaluated none still produces a record. The record
    shows what the round requested and why nothing was evaluated. It holds no snapshot,
    because the model did not change. The round does not count as completed, because it
    neither added an observation nor changed the model, and it leaves
    ``final_checkpoint`` unchanged. Every trainer uses this one definition, so
    ``completed_rounds`` equals the number of model updates after the initial fit.
    """

    retain_trace: bool
    trace_sink: Callable[[R], None] | None
    retain_final: bool = False
    records: list[R] = field(default_factory=list)
    final_checkpoint: R | None = None
    completed_rounds: int = 0
    pending_final_state: tuple[object | None, object | None] | None = field(
        default=None, init=False, repr=False
    )

    def snapshot_before_update[T](
        self,
        policy: ActiveLearningSnapshotPolicy,
        model: T,
        total_iterations: int,
        *,
        actual_final: bool = False,
    ) -> tuple[object | None, T | None]:
        """Capture the record snapshot of the coming update and hold a pending final one.

        Parameters
        ----------
        policy : ActiveLearningSnapshotPolicy
            Mode, interval, and final-update retention controls.
        model : T
            Fitted pre-update model, without requiring a common fitting protocol.
        total_iterations : int
            Requested nonnegative round count.
        actual_final : bool, default=False
            The trainer knows before the update that no later round starts, because the
            evaluation budget or the iteration count forbids it.

        Returns
        -------
        tuple
            Deep-copied ``(parameter_payload, model_snapshot)`` for the record of the
            coming update, as :func:`_capture_model_snapshot` returns them. Both entries
            are None when the policy keeps no state in this record.

        Raises
        ------
        ValueError
            If the coming update number exceeds ``total_iterations``.

        Notes
        -----
        The coming update has the number ``completed_rounds + 1``, because only an
        update counts. The policy can keep an update only if it is final, while the
        trainer cannot yet know that it is final. This method then also copies that
        state into ``pending_final_state``. Call it only in a round that updates the
        model, and then call :meth:`add` for the same round.
        """
        update_number = self.completed_rounds + 1
        snapshot = _capture_model_snapshot(
            policy, model, update_number, total_iterations, actual_final=actual_final
        )
        kept_only_if_final = not policy.retains_update(
            update_number, total_iterations, actual_final=actual_final
        ) and policy.retains_update(update_number, total_iterations, actual_final=True)
        self.pending_final_state = (
            _capture_model_snapshot(
                policy, model, update_number, total_iterations, actual_final=True
            )
            if kept_only_if_final
            else None
        )
        return snapshot

    def add(self, record: R, *, evaluated: bool, has_snapshot: bool = False) -> None:
        """Store and stream one round record, and count it when the round completed.

        Parameters
        ----------
        record : R
            Immutable record of the round.
        evaluated : bool
            The round evaluated at least one design and updated the model. Only such a
            round increases ``completed_rounds`` and can become ``final_checkpoint``.
        has_snapshot : bool, default=False
            The record carries pre-update parameters or a model copy.

        Returns
        -------
        None
            No return value.
        """
        if evaluated:
            self.completed_rounds += 1
            # Only an update can be the final checkpoint; a round without one keeps it.
            if self.retain_final and has_snapshot:
                self.final_checkpoint = record
            elif self.pending_final_state is not None:
                # The record keeps the cadence decision; a copy carries the pending state.
                parameters, model = self.pending_final_state
                self.final_checkpoint = replace(
                    record,
                    model_before_update=model,
                    model_parameters_before_update=parameters,
                )
            else:
                self.final_checkpoint = None
            self.pending_final_state = None
        if self.retain_trace:
            self.records.append(record)
        if self.trace_sink is not None:
            self.trace_sink(record)
