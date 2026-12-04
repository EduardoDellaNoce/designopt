# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""History retention of active learning: round records and saved model state.

A snapshot is an independent saved copy of model state. The workflows take it from the
model before an update (the pre-update model), so a snapshot shows the model that chose
the designs of its round. A deep copy also copies nested data, so later updates cannot
change the saved state. A checkpoint is a snapshot of the complete model.

The cadence is the interval between retained snapshots. It counts completed model
updates, not rounds. Each copy then belongs to one model change, and a round without an
update copies no unchanged model. The cadence modes always retain the first update,
because its pre-update model is the initial model.

The final update is a special case. The workflows copy the state before an update, so
they must decide before the update whether to keep it. The iteration count and the
evaluation budget show in advance that an update is final; the record of that update and
its live event then carry the snapshot. Rounds without a novel design do not: they can
follow any update and end the run. To keep the final state in this case,
the round history also copies the state of each update that the cadence skips and holds
it as a pending snapshot. The next update discards it. At the end of the run, the pending
snapshot of the last update becomes the final checkpoint: a copy of its record with the
snapshot attached. The record in the trace keeps the cadence decision.

Examples
--------
The updates that a checkpoint policy with a cadence of 3 retains in a run of 10 updates:

>>> from designoptpy.surrogate import ActiveLearningSnapshotPolicy, SnapshotMode
>>> policy = ActiveLearningSnapshotPolicy(SnapshotMode.CHECKPOINTS, cadence=3)
>>> [update for update in range(1, 11) if policy.retains_update(update, 10)]
[1, 3, 6, 9, 10]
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
    """Callable that extracts a small parameter snapshot from a model.

    Any callable with this signature matches (structural typing); no inheritance is needed.
    """

    def __call__(self, model: T) -> object:
        """Return the parameters of ``model`` that a later reader needs.

        Parameters
        ----------
        model : T
            Fitted pre-update model. The snapshotter needs no fit or update capability.

        Returns
        -------
        object
            Parameter data for the round record. The workflow deep-copies it before it stores
            it.
        """
        ...


class SnapshotMode(StrEnum):
    """Kind of model state that active-learning round records retain.

    ``METRICS_ONLY`` keeps no model state. ``PARAMETERS`` keeps the output of a
    :class:`ModelParameterSnapshotter`. ``CHECKPOINTS`` keeps complete models on the cadence.
    ``FULL_MODELS`` keeps the complete model at every update.
    """

    METRICS_ONLY = "metrics-only"
    PARAMETERS = "parameters"
    CHECKPOINTS = "checkpoints"
    FULL_MODELS = "full-models"


@dataclass(frozen=True, slots=True)
class ActiveLearningSnapshotPolicy:
    """Choose which pre-update model state the round records retain.

    Only a round that updates the model can hold a snapshot. The same settings retain the
    same updates. The module docstring explains the cadence and the final checkpoint. The
    fitted models and the selected designs do not depend on the policy.

    Parameters
    ----------
    mode : SnapshotMode, default=SnapshotMode.FULL_MODELS
        Kind of retained state. The default keeps every pre-update model, so a reader can
        plot the progress and reconstruct the predictions of any round.
    cadence : int, default=1
        Positive interval of ``PARAMETERS`` and ``CHECKPOINTS`` snapshots, in completed
        model updates. These modes keep the first update and every ``cadence``-th update.
        ``FULL_MODELS`` requires 1.
    retain_final : bool, default=True
        True also retains the final update when it is off the cadence. The workflows give
        it as ``final_checkpoint``. ``FULL_MODELS`` requires True. The final post-update
        model is in the result in every case.
    parameter_snapshotter : ModelParameterSnapshotter or None, default=None
        Required for ``PARAMETERS`` and rejected for the other modes.

    Raises
    ------
    TypeError
        If ``mode`` is not a :class:`SnapshotMode`, ``cadence`` is not an integer (bool is
        rejected), or ``retain_final`` is not bool.
    ValueError
        If ``cadence`` is not positive. If ``parameter_snapshotter`` is missing in
        ``PARAMETERS`` mode or given in another mode. If ``FULL_MODELS`` has a ``cadence``
        other than 1 or ``retain_final=False``.

    Notes
    -----
    Memory and time. Each complete-model snapshot is a deep copy. A Gaussian process with
    ``n`` training rows stores an ``n``-by-``n`` covariance factor, about ``8 * n**2`` bytes.

    - ``FULL_MODELS`` keeps one copy per update. ``k`` updates that add ``b`` rows each
      keep at most about ``8 * k * (n + k * b)**2`` bytes.
    - ``CHECKPOINTS`` keeps about ``k / cadence + 2`` copies.
    - ``PARAMETERS`` keeps what ``parameter_snapshotter`` returns.

    The copy time grows with the copied state. With ``retain_final``, the pending snapshot
    makes ``CHECKPOINTS`` copy the model, and ``PARAMETERS`` call its snapshotter, at every
    update; at most one pending copy exists at a time. Set ``retain_final=False`` to copy
    only on the cadence. The library does not limit this memory. For long runs or large
    models, select ``METRICS_ONLY`` when the history is not needed.
    """

    mode: SnapshotMode = SnapshotMode.FULL_MODELS
    cadence: int = 1
    retain_final: bool = True
    parameter_snapshotter: ModelParameterSnapshotter[Any] | None = field(
        default=None,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Validate the mode, the cadence, and the mode-specific requirements."""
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
        """Return True when the policy retains the pre-update state of an update.

        Parameters
        ----------
        update_number : int
            One-based number of the model update after the initial fit, from 1 to
            ``total_iterations``.
        total_iterations : int
            Nonnegative number of requested iterations.
        actual_final : bool, default=False
            True when this update is the actual final update, also after an early stop.

        Returns
        -------
        bool
            True when the policy retains this update.

        Raises
        ------
        ValueError
            If a count is not an integer, ``total_iterations`` is negative, or
            ``update_number`` lies outside ``1..total_iterations``.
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
    boundaries that the pre-update model of a round predicts. A record has no such model when
    the policy skipped its update, retained no model state, or the round made no update. The
    plot then draws only the observed and selected designs for that record, and warns once
    per call with the iteration numbers of all such records.

    A fitted boundary needs the pre-update model, so the plot cannot reconstruct it from the
    observations. Retain ``SnapshotMode.FULL_MODELS`` (the default) to draw every boundary.
    Filter this category with :func:`warnings.filterwarnings` to silence or escalate it.
    """


def _resolve_snapshot_policy(
    snapshot_policy: ActiveLearningSnapshotPolicy | None,
) -> ActiveLearningSnapshotPolicy:
    """Return the given snapshot policy, or a new default policy for None.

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
    """Return deep copies of the state that the policy retains before an update.

    Parameters
    ----------
    policy : ActiveLearningSnapshotPolicy
        Retention policy.
    model : T
        Fitted pre-update model.
    update_number, total_iterations : int
        One-based number of the coming update, and the requested round count.
    actual_final : bool, default=False
        True treats the coming update as final.

    Returns
    -------
    tuple
        ``(parameter_payload, model_snapshot)``. Only the entry of the policy mode is set;
        both are None when the policy retains nothing.

    Raises
    ------
    ValueError
        If ``update_number`` lies outside ``1..total_iterations``.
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
    """Store, stream, and count the round records of one learning run.

    A record type is a dataclass with the fields ``model_before_update`` and
    ``model_parameters_before_update``, so the history can attach a pending snapshot to a
    copy of a record (see the module docstring).

    Parameters
    ----------
    retain_trace : bool
        True stores every record in ``records``.
    trace_sink : callable or None
        Receives every record when it completes, also when it is not stored.
    retain_final : bool, default=False
        True when the snapshot policy keeps the state of the final update.

    Attributes
    ----------
    records : list
        Stored records in completion order. Empty when ``retain_trace`` is False.
    final_checkpoint : record or None
        Record of the newest model update with its pre-update state. None in
        ``METRICS_ONLY`` mode, with ``retain_final=False``, or when no update ran.
    completed_rounds : int
        Number of completed rounds, equal to the number of model updates after the initial
        fit.
    pending_final_state : tuple or None
        Pre-update ``(parameters, model)`` of the coming update when the cadence skips it
        but ``retain_final`` keeps it if it is final. Otherwise None.

    Notes
    -----
    A completed round evaluated at least one design and updated the model. A round that
    requested designs but evaluated none still produces a record, which shows what it
    requested and why nothing was evaluated. It holds no snapshot, does not count, and
    leaves ``final_checkpoint`` unchanged, because it changed neither the data nor the
    model.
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
        """Return the record snapshot of the coming update, and hold a pending final one.

        The coming update has the number ``completed_rounds + 1``. Call this method only in a
        round that updates the model, then call :meth:`add` for the same round.

        Parameters
        ----------
        policy : ActiveLearningSnapshotPolicy
            Retention policy.
        model : T
            Fitted pre-update model.
        total_iterations : int
            Requested nonnegative round count.
        actual_final : bool, default=False
            True when the trainer knows before the update that no later round starts.

        Returns
        -------
        tuple
            ``(parameter_payload, model_snapshot)`` for the record, as
            :func:`_capture_model_snapshot` returns it.

        Raises
        ------
        ValueError
            If the coming update number exceeds ``total_iterations``.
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
            True when the round evaluated at least one design and updated the model.
        has_snapshot : bool, default=False
            True when the record carries pre-update parameters or a model copy.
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
