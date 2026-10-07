"""Limit learning work and count completed operations across a full run.

Reserve prediction rows and proposal rounds before calling collaborators.
Check training and history limits before retaining arrays.
Keep work counts available when iteration records are streamed instead of stored.

A ledger is the set of counters for requested and completed work.
A trace is the sequence of training-round records. Streaming sends each record to a
caller function as it completes.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, cast

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate.model_protocols import (
    Prediction,
    RetainedPredictionModel,
    _acquisition_prediction,
)


@dataclass(frozen=True, slots=True)
class LearningWorkPolicy:
    """Bound component work over the complete learning operation.

    Parameters
    ----------
    maximum_predictor_rows, maximum_proposal_rounds : int or None
        Caps on rows sent to predictors and rounds attempted, including retries.
        None permits all configured work.
    maximum_training_rows : int or None
        Retained training-row limit; includes resumed rows, which remain
        uncharged to the separate expensive-evaluation budget.
    maximum_retained_bytes : int or None
        Cap on array data retained by this component across retained traces and model snapshots.
        Implementation-private workspaces and opaque collaborator data are excluded.
        None uses the effective resource policy's allocation estimate ceiling.
    maximum_no_progress_rounds : int, default=1
        Consecutive proposal rounds without an accepted new row before stopping.
    retain_trace : bool, default=True
        Store completed records. False permits streaming through trace_sink
        while retaining only the final data and aggregate ledger.

    Notes
    -----
    A trace is the sequence of completed-round records. A snapshot is an independent
    saved copy of model state.
    The ledger counts requested and completed work. Streaming sends records to a caller
    function as they complete.
    """

    maximum_predictor_rows: int | None = None
    maximum_proposal_rounds: int | None = None
    maximum_training_rows: int | None = None
    maximum_retained_bytes: int | None = None
    maximum_no_progress_rounds: int = 1
    retain_trace: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.maximum_no_progress_rounds, bool)
            or not isinstance(self.maximum_no_progress_rounds, int)
            or self.maximum_no_progress_rounds < 1
        ):
            raise ValueError("maximum_no_progress_rounds must be a positive integer")
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "retain_trace":
                if not isinstance(value, bool):
                    raise TypeError("retain_trace must be bool")
            elif value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{item.name} must be a nonnegative integer or None")


@dataclass(frozen=True, slots=True, eq=False)
class LearningRunOptions(ImmutableArrayRecord):
    """Effective controls retained independently of history mode.

    Parameters
    ----------
    iterations, candidate_count : int
        Requested rounds and pool size (zero when route-specific).
    maximum_evaluations, maximum_model_fits : int or None
        Effective current-operation expensive-row and outer-fit caps.
    allow_repeated_evaluations : bool
        Whether deliberate repeats are permitted.
    resource_policy : ResourceBudgetPolicy
        Effective allocation and shape controls.
    work_policy : LearningWorkPolicy
        Operation-wide work, retention, and progress controls.
    initial_rng_state : mapping
        Immutable (cannot be changed) initial random-generator state.
    route_options : mapping, optional
        Effective route-specific configuration and callback option mappings.
    """

    iterations: int
    candidate_count: int
    maximum_evaluations: int | None
    maximum_model_fits: int | None
    allow_repeated_evaluations: bool
    resource_policy: ResourceBudgetPolicy
    work_policy: LearningWorkPolicy
    initial_rng_state: Mapping[str, Any]
    route_options: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class LearningWorkEvidence:
    """Actual completed work; unreported implementation work is explicitly unavailable.

    Predictor rows count every invocation, including acquisition optimizer
    queries. Nested fit counts are provided for built-in Gaussian process (GP) model search;
    None means at least one fitted implementation does not report its nested work.
    Retained bytes count NumPy array data retained by this component with shared identity
    deduplicated
    within each record. Opaque metadata and custom implementation private storage are
    outside the declared estimate.

    Parameters
    ----------
    requested_predictor_rows, completed_predictor_rows : int
        Rows reserved before calls and rows returned by valid completed calls.
    proposal_rounds, completed_rounds : int
        Attempted proposals and completed trace records, including empty rounds.
    outer_fits : int
        Completed initial and update fits.
    nested_fits : int or None
        Implementation-reported internal selection fits; None means unavailable.
    retained_bytes : int
        Retained trace/snapshot ndarray bytes, excluding final training arrays.

    Notes
    -----
    Nested fits are fits performed inside model selection; outer fits are initial or
    update fits requested by the workflow.
    A snapshot is an independent saved state copy. Opaque metadata means custom objects
    whose internal storage is not inspected.
    """

    requested_predictor_rows: int = 0
    completed_predictor_rows: int = 0
    proposal_rounds: int = 0
    completed_rounds: int = 0
    outer_fits: int = 0
    nested_fits: int | None = 0
    retained_bytes: int = 0


class LearningBudgetExceededError(RuntimeError):
    """Signal exhaustion of a declared work budget before starting its work."""


class LearningLedger:
    """Count work within this operation and return immutable completion information.

    Parameters
    ----------
    policy : LearningWorkPolicy, optional
        Limits for this operation; omission uses default work controls.

    Notes
    -----
    A ledger is the set of counters for requested and completed work.
    Immutable completion information cannot be reassigned through the returned record.
    """

    def __init__(self, policy: LearningWorkPolicy | None = None) -> None:
        self.policy = policy or LearningWorkPolicy()
        self.requested_predictor_rows = 0
        self.completed_predictor_rows = 0
        self.proposal_rounds = 0
        self.completed_rounds = 0
        self.outer_fits = 0
        self.nested_fits: int | None = 0
        self.retained_bytes = 0

    def begin_round(self) -> bool:
        """Reserve one proposal round, returning False at the declared cap.

        Returns
        -------
        bool
            Whether a proposal round was reserved and its counter advanced.
        """
        cap = self.policy.maximum_proposal_rounds
        if cap is not None and self.proposal_rounds >= cap:
            return False
        self.proposal_rounds += 1
        return True

    def request_prediction(self, rows: int) -> None:
        """Reserve predictor rows before invoking the model collaborator.

        Parameters
        ----------
        rows : int
            Nonnegative number of query rows about to be supplied.

        Raises
        ------
        LearningBudgetExceededError
            If the requested rows would exceed maximum_predictor_rows.
        """
        cap = self.policy.maximum_predictor_rows
        if cap is not None and self.requested_predictor_rows + rows > cap:
            raise LearningBudgetExceededError("predictor_row_budget")
        self.requested_predictor_rows += rows

    def fit_completed(self, model: object) -> None:
        """Record one completed outer fit and implementation-reported nested fits.

        Parameters
        ----------
        model : object
            Successfully fitted model. Optional model_selection_fit_count
            reports internal fits; absence makes aggregate nested work unknown.

        Notes
        -----
        Outer fits are initial or update fits requested by the workflow. Nested fits
        occur inside model selection.
        """
        self.outer_fits += 1
        nested = getattr(model, "model_selection_fit_count", None)
        if nested is None:
            self.nested_fits = None
        elif self.nested_fits is not None:
            self.nested_fits += int(nested)

    def require_training(self, rows: int) -> None:
        """Check the planned training-row count before retaining observations, including resumed
        rows.

        Parameters
        ----------
        rows : int
            Planned accepted training-row count.

        Raises
        ------
        OverflowError
            If maximum_training_rows would be exceeded.
        """
        cap = self.policy.maximum_training_rows
        if cap is not None and rows > cap:
            raise OverflowError("maximum_training_rows exceeded")

    def require_retention(self, estimated_bytes: int) -> None:
        """Reject configured retained component data before candidate generation.

        Parameters
        ----------
        estimated_bytes : int
            Planned total arrays retained in component traces and snapshots in bytes.

        Raises
        ------
        OverflowError
            If maximum_retained_bytes would be exceeded.
        """
        cap = self.policy.maximum_retained_bytes
        if cap is not None and estimated_bytes > cap:
            raise OverflowError("maximum_retained_bytes exceeded")

    def retain(self, record: object) -> None:
        """Enforce actual array data retained by this component before appending a record.

        Parameters
        ----------
        record : object
            Completed record with observable arrays created by this component. Shared identities
            within the record are counted once.

        Raises
        ------
        OverflowError
            If retaining its arrays would exceed maximum_retained_bytes.
        """
        increment = _owned_array_bytes(record)
        self.require_retention(self.retained_bytes + increment)
        self.retained_bytes += increment

    def preflight_history(
        self,
        model: object,
        iterations: int,
        candidate_bytes_per_round: int,
        rows_per_round: int,
        snapshot_policy: object | None = None,
    ) -> None:
        """Bound configured array traces and built-in model snapshot storage.

        Parameters
        ----------
        model : object
            Initial fitted model; builtin dataclass array state is measurable.
        iterations : int
            Planned maximum completed rounds.
        candidate_bytes_per_round : int
            Known candidate and score arrays retained by each round.
        rows_per_round : int
            Upper bound on accepted training additions per round.
        snapshot_policy : object, optional
            Shared policy selecting retained pre-update models/parameters.

        Raises
        ------
        OverflowError
            If known configured retention exceeds maximum_retained_bytes.

        Notes
        -----
        Full-model snapshots include built-in dataclass array state. Unknown
        custom estimator private storage and arbitrary parameter data are
        enforced only for observable arrays when records arrive.

        A snapshot is an independent saved state copy. A dataclass is a Python class
        whose fields define its stored record data.
        The estimate inspects those declared fields rather than arbitrary custom
        estimator storage.
        """
        if not self.policy.retain_trace:
            return
        estimate = iterations * candidate_bytes_per_round
        if snapshot_policy is not None:
            from designopt.surrogate.learning_snapshots import SnapshotMode

            policy = cast(Any, snapshot_policy)
            if policy.mode in {SnapshotMode.CHECKPOINTS, SnapshotMode.FULL_MODELS}:
                samples = getattr(model, "design_samples", None)
                rows = 0 if samples is None else samples.shape[0]
                maximum_rows = rows + iterations * rows_per_round
                current_bytes = _owned_array_bytes(model)
                ratio = 1.0 if rows == 0 else max(1.0, maximum_rows / rows)
                # Gaussian process covariance storage grows with the square of training rows.
                if getattr(model, "_factor", None) is not None:
                    ratio *= ratio
                snapshots = (
                    iterations
                    if policy.mode is SnapshotMode.FULL_MODELS
                    else (iterations // policy.cadence + int(policy.retain_final))
                )
                estimate += int(np.ceil(current_bytes * ratio)) * snapshots
        self.require_retention(estimate)

    def replace_retained(self, previous: object | None, current: object | None) -> None:
        """Replace an accounted trace or pending checkpoint within the byte cap.

        Parameters
        ----------
        previous : object or None
            Previously accounted record. None means no bytes are released.
        current : object or None
            Replacement record. None releases the previous reservation.

        Raises
        ------
        OverflowError
            If the replacement exceeds maximum_retained_bytes.
        ValueError
            If the previous reservation exceeds currently accounted storage.

        Notes
        -----
        Subtract the previous record's measurable array bytes and add the new record's
        bytes. Check the resulting total before changing the counter. This keeps one
        pending pre-update checkpoint bounded while finality is not yet known.
        """
        total = self.retained_bytes - _owned_array_bytes(previous) + _owned_array_bytes(current)
        if total < 0:
            raise ValueError("previous retained reservation exceeds retained_bytes")
        self.require_retention(total)
        self.retained_bytes = total

    def evidence(self) -> LearningWorkEvidence:
        """Return immutable (cannot be changed) operation counts independent of retained history.

        Returns
        -------
        LearningWorkEvidence
            Completed/reserved work and declared estimate of retained component arrays.
        """
        return LearningWorkEvidence(
            self.requested_predictor_rows,
            self.completed_predictor_rows,
            self.proposal_rounds,
            self.completed_rounds,
            self.outer_fits,
            self.nested_fits,
            self.retained_bytes,
        )


class CountedPredictionModel:
    """Expose prediction and retained data while charging every query row.

    Parameters
    ----------
    model : RetainedPredictionModel
        Fitted predictor with readable training arrays.
    ledger : LearningLedger
        Operation-local counter shared by all acquisitions and sampler routes.

    Notes
    -----
    Predictors explicitly supporting uncertainty_kind are queried for latent
    uncertainty for acquisitions; ordinary public predictions remain unchanged.

    A ledger counts requested and completed work. An acquisition ranks designs for their
    next expensive evaluation.
    Latent uncertainty describes the underlying fitted function and excludes modeled
    observation noise. The wrapper translates the model interface while counting queries;
    this makes it an adapter.
    """

    def __init__(self, model: RetainedPredictionModel, ledger: LearningLedger) -> None:
        self.model = model
        self.ledger = ledger

    @property
    def design_samples(self) -> FloatArray | None:
        """Return the wrapped model's accepted training designs.

        Returns
        -------
        ndarray of shape (n_samples, n_dimensions) or None
            Fitted accepted designs, or None when unavailable.
        """
        return self.model.design_samples

    @property
    def measures(self) -> FloatArray | None:
        """Return the wrapped model's accepted training responses.

        Returns
        -------
        ndarray of shape (n_samples, n_outputs) or None
            Fitted accepted responses, or None when unavailable.
        """
        return self.model.measures

    def predict(self, designs: FloatArray) -> Prediction:
        """Predict the requested rows, reserving their operation budget first.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Finite sample-major (one row per sample) query batch, validated by its consuming route.

        Returns
        -------
        Prediction
            Validated query-aligned prediction with original uncertainty metadata.

        Raises
        ------
        LearningBudgetExceededError
            If the requested rows exceed the operation predictor cap.
        ValueError
            If the model returns a malformed prediction batch.

        Notes
        -----
        A budget is a maximum number of query rows across the current operation.
        Uncertainty metadata names the modeled quantity, such as latent function or
        response uncertainty.
        """
        self.ledger.request_prediction(designs.shape[0])
        prediction = _acquisition_prediction(self.model, designs)
        self.ledger.completed_predictor_rows += designs.shape[0]
        return prediction


def _owned_array_bytes(value: object) -> int:
    """Count retained data arrays without traversing opaque collaborators.

    Parameters
    ----------
    value : object
        Learning record, array, container, or model snapshot whose data will be retained.

    Returns
    -------
    int
        Bytes in distinct reachable arrays, counted once by object identity.
        Python object overhead and opaque collaborators' internal workspace are excluded.

    Notes
    -----
    Traverse dataclass fields, sequence entries, and mapping values.
    For other objects, inspect only public training designs, measures, and labels.
    Recording visited objects prevents repeated charges and stops cyclic traversal.
    Distinct array views can share storage; this estimate charges their declared sizes.
    The result bounds owned numeric evidence, rather than total process memory.
    """
    visited: set[int] = set()

    def count(item: object) -> int:
        if id(item) in visited:
            return 0
        visited.add(id(item))
        if isinstance(item, np.ndarray):
            return item.nbytes
        if is_dataclass(item) and not isinstance(item, type):
            payload_bytes = [count(getattr(item, f.name)) for f in fields(cast(Any, item))]
            return sum(payload_bytes)
        if isinstance(item, (tuple, list)):
            return sum(count(part) for part in item)
        if isinstance(item, Mapping):
            return sum(count(part) for part in item.values())
        # Estimate model snapshots from declared public training arrays only.
        return sum(
            count(getattr(item, name, None)) for name in ("design_samples", "measures", "labels")
        )

    return count(value)


def effective_work_policy(
    policy: LearningWorkPolicy | None,
    resource: ResourceBudgetPolicy,
) -> LearningWorkPolicy:
    """Use the resource estimate ceiling for unspecified component history limits.

    Parameters
    ----------
    policy : LearningWorkPolicy or None
        Caller-selected work controls.
    resource : ResourceBudgetPolicy
        Effective known allocation ceiling.

    Returns
    -------
    LearningWorkPolicy
        Effective immutable (cannot be changed) policy with a finite retained-array ceiling.
    """
    selected = policy or LearningWorkPolicy()
    return replace(
        selected,
        maximum_retained_bytes=(
            resource.maximum_memory_estimate_bytes
            if selected.maximum_retained_bytes is None
            else selected.maximum_retained_bytes
        ),
    )
