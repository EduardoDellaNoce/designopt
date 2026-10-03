"""Measure numerical workloads and retain performance and correctness evidence.

Qualification requires complete correctness records and results within the declared
scaling,
memory, and time limits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import html
import json
import math
import os
import platform
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, cast

import numpy as np

from designopt.core.geometry import Box
from designopt.core.numdiff import signal_derivative
from designopt.core.regions import closest_points_with_different_labels
from designopt.core.sampling import random_sample
from designopt.point.methods.differential_evolution import (
    DifferentialEvolutionOptions,
    differential_evolution,
)
from designopt.point.problem import Bounds, OptimizationProblem
from designopt.sso import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession
from designopt.sso.evaluation import _minimum_distance_path
from designopt.sso.family import iter_assignment_schemes
from designopt.surrogate.models import (
    GaussianProcessSurrogate,
    polynomial_exponents,
    polynomial_features,
)

_ENCLOSING_STAGE_TIMEOUT_SECONDS = 300.0
_TIMING_FLOOR_SECONDS = 0.001


@dataclass(frozen=True, slots=True)
class _ProbeBudget:
    """Store one workload's time and memory limits, scaling policy, and calibration controls."""

    python_peak_bytes: int
    absolute_wall_seconds: float
    minimum_large_case_seconds: float
    scaling_multiplier: float = 4.0
    streaming_retained_bytes: int | None = None


# Absolute time limits total 240 seconds within the 300-second release stage.
# The remaining 60 seconds cover process management and report writing.
# For each run, calibrate the large-case limit from the small-case time
# and the declared estimated-work ratio. These limits detect hangs and large regressions.
# They are not stable microbenchmark thresholds across CPython and dependency versions.
@dataclass(frozen=True, slots=True)
class _ProbeDefinition:
    """Pair one measured workload with correctness-producing cases and its qualification
    budget."""

    name: str
    budget: _ProbeBudget
    cases: tuple[tuple[str, Callable[[], dict[str, Any]]], ...]


def _budget_for(name: str) -> _ProbeBudget:
    """Return the qualification budget for a registered workload.

    Use the registered workload definitions so workload and budget selections remain consistent.
    """
    return next(probe.budget for probe in _probe_definitions() if probe.name == name)


def _checksum(*values: np.ndarray) -> str:
    """Return a content hash that includes array values, data type, and shape.

    Include array metadata so differently shaped or typed results have distinct
    evidence.
    """

    digest = hashlib.sha256()
    for value in values:
        array = np.ascontiguousarray(value)
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(json.dumps(array.shape).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _correctness(
    *,
    reference: str,
    maximum_absolute_error: float,
    tolerance: float,
    checksum_sha256: str,
    conditions_passed: bool,
) -> dict[str, Any]:
    """Return a standard correctness-evidence record for a measured case.

    Record checks and result identity so timing alone cannot qualify the workload.
    """

    finite_error = math.isfinite(maximum_absolute_error) and maximum_absolute_error >= 0.0
    valid_tolerance = math.isfinite(tolerance) and tolerance >= 0.0
    checksum_valid = len(checksum_sha256) == 64 and all(
        character in "0123456789abcdef" for character in checksum_sha256
    )
    passed = bool(
        conditions_passed
        and finite_error
        and valid_tolerance
        and maximum_absolute_error <= tolerance
        and checksum_valid
        and reference.strip()
    )
    return {
        "reference": reference,
        "maximum_absolute_error": maximum_absolute_error,
        "tolerance": tolerance,
        "checksum_sha256": checksum_sha256,
        "passed": passed,
    }


def _valid_correctness_evidence(value: object) -> bool:
    """Return whether a correctness record has all required fields and valid values.

    Reject incomplete or inconsistent records before interpreting performance
    measurements.
    """

    if not isinstance(value, dict):
        return False
    reference = value.get("reference")
    error = value.get("maximum_absolute_error")
    tolerance = value.get("tolerance")
    checksum = value.get("checksum_sha256")
    if isinstance(error, bool) or not isinstance(error, (int, float)):
        return False
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        return False
    numeric_error = math.isfinite(float(error)) and float(error) >= 0.0
    numeric_tolerance = math.isfinite(float(tolerance)) and float(tolerance) >= 0.0
    checksum_valid = bool(
        isinstance(checksum, str)
        and len(checksum) == 64
        and all(character in "0123456789abcdef" for character in checksum)
    )
    return bool(
        value.get("passed") is True
        and isinstance(reference, str)
        and reference.strip()
        and numeric_error
        and numeric_tolerance
        and float(error) <= float(tolerance)
        and checksum_valid
    )


def _measure_case(
    name: str,
    label: str,
    function: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Measure one workload case and retain either its result evidence or failure details.

    Capture errors in the report so one failed case does not discard other measurements.

    A probe is a selected workload whose correctness and resource use are measured
    together.
    """

    budget = _budget_for(name)
    details: dict[str, Any] = {}
    error: dict[str, str] | None = None
    tracemalloc.start()
    started = time.perf_counter()
    try:
        details = function()
    except Exception as exception:
        error = {"type": type(exception).__name__, "message": str(exception)}
    finally:
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    work_units = details.pop("work_units", 0)
    correctness = details.pop("correctness", None)
    work_evidence_passed = (
        not isinstance(work_units, bool)
        and isinstance(work_units, (int, float))
        and math.isfinite(float(work_units))
        and float(work_units) > 0.0
    )
    correctness_evidence_passed = _valid_correctness_evidence(correctness)
    memory_passed = peak <= budget.python_peak_bytes
    return {
        "label": label,
        "elapsed_seconds": elapsed,
        "python_peak_bytes": peak,
        "python_peak_budget_bytes": budget.python_peak_bytes,
        "python_peak_budget_passed": memory_passed,
        "work_units": work_units,
        "work_evidence_passed": work_evidence_passed,
        "correctness": correctness,
        "correctness_evidence_passed": correctness_evidence_passed,
        "error": error,
        "case_measurement_passed": bool(
            error is None and memory_passed and work_evidence_passed and correctness_evidence_passed
        ),
        **details,
    }


def summarize_probe(name: str, cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return whether paired workload cases satisfy correctness, scaling, memory, and time
    requirements.

    Compare the measured cases with the workload budget and calibrated work ratio.
    """

    budget = _budget_for(name)
    if len(cases) != 2:
        return {
            "name": name,
            "cases": list(cases),
            "qualification_passed": False,
            "error": "exactly two measured cases are required",
        }
    small, large = cases
    small_work = float(small["work_units"]) if small["work_evidence_passed"] else 0.0
    large_work = float(large["work_units"]) if large["work_evidence_passed"] else 0.0
    paired_work_passed = small_work > 0.0 and large_work > small_work
    work_ratio = large_work / small_work if paired_work_passed else None
    small_elapsed = float(small["elapsed_seconds"])
    large_elapsed = float(large["elapsed_seconds"])
    observed_elapsed_ratio = large_elapsed / max(small_elapsed, _TIMING_FLOOR_SECONDS)
    allowed_elapsed_ratio = (
        max(8.0, float(work_ratio) * budget.scaling_multiplier) if work_ratio is not None else 0.0
    )
    calibrated_large_ceiling = min(
        budget.absolute_wall_seconds,
        max(
            budget.minimum_large_case_seconds,
            max(small_elapsed, _TIMING_FLOOR_SECONDS) * allowed_elapsed_ratio,
        ),
    )
    total_elapsed = small_elapsed + large_elapsed
    scaling_passed = bool(paired_work_passed and observed_elapsed_ratio <= allowed_elapsed_ratio)
    wall_passed = bool(
        small_elapsed <= budget.absolute_wall_seconds
        and large_elapsed <= calibrated_large_ceiling
        and total_elapsed <= budget.absolute_wall_seconds
    )
    memory_passed = all(bool(case["python_peak_budget_passed"]) for case in cases)
    correctness_passed = all(_valid_correctness_evidence(case.get("correctness")) for case in cases)
    case_measurements_passed = all(bool(case["case_measurement_passed"]) for case in cases)

    streaming_evidence: dict[str, Any] | None = None
    streaming_passed = True
    if budget.streaming_retained_bytes is not None:
        measured = [case.get("streaming_retained_bytes_measured") for case in cases]
        measured_valid = all(
            not isinstance(value, bool) and isinstance(value, int) and value >= 0
            for value in measured
        )
        maximum_measured = max(cast(list[int], measured)) if measured_valid else None
        streaming_passed = bool(
            measured_valid
            and maximum_measured is not None
            and maximum_measured <= budget.streaming_retained_bytes
        )
        streaming_evidence = {
            "measurement": (
                "tracemalloc current-byte delta after consuming the bounded prefix, "
                "disposing the generator and last yielded record, and collecting garbage"
            ),
            "case_retained_bytes": measured,
            "maximum_retained_bytes": maximum_measured,
            "retained_budget_bytes": budget.streaming_retained_bytes,
            "passed": streaming_passed,
        }

    peak = max(int(case["python_peak_bytes"]) for case in cases)
    qualification_passed = bool(
        case_measurements_passed
        and correctness_passed
        and memory_passed
        and paired_work_passed
        and scaling_passed
        and wall_passed
        and streaming_passed
    )
    return {
        "name": name,
        "cases": list(cases),
        "elapsed_seconds": total_elapsed,
        "wall_time_ceiling_seconds": budget.absolute_wall_seconds,
        "calibrated_large_case_ceiling_seconds": calibrated_large_ceiling,
        "wall_time_passed": wall_passed,
        "python_peak_bytes": peak,
        "python_peak_budget_bytes": budget.python_peak_bytes,
        "python_peak_budget_passed": memory_passed,
        "correctness_evidence": {
            "reference_checks_passed": correctness_passed,
            "checksums_present": all(
                isinstance(case.get("correctness"), dict)
                and isinstance(case["correctness"].get("checksum_sha256"), str)
                and len(case["correctness"]["checksum_sha256"]) == 64
                and all(
                    character in "0123456789abcdef"
                    for character in case["correctness"]["checksum_sha256"]
                )
                for case in cases
            ),
            "tolerances_declared": all(
                isinstance(case.get("correctness"), dict)
                and not isinstance(case["correctness"].get("tolerance"), bool)
                and isinstance(case["correctness"].get("tolerance"), (int, float))
                and math.isfinite(float(case["correctness"]["tolerance"]))
                and float(case["correctness"]["tolerance"]) >= 0.0
                for case in cases
            ),
            "passed": correctness_passed,
        },
        "scaling_evidence": {
            "kind": "paired-size-and-deterministic-operation-count",
            "small_work_units": small_work,
            "large_work_units": large_work,
            "work_ratio": work_ratio,
            "observed_elapsed_ratio": observed_elapsed_ratio,
            "allowed_elapsed_ratio": allowed_elapsed_ratio,
            "timing_floor_seconds": _TIMING_FLOOR_SECONDS,
            "passed": scaling_passed,
        },
        "streaming_retention_evidence": streaming_evidence,
        "qualification_passed": qualification_passed,
    }


def _measure_probe(
    name: str,
    cases: Sequence[tuple[str, Callable[[], dict[str, Any]]]],
) -> dict[str, Any]:
    """Measure the small and large cases for one workload and summarize their qualification.

    Paired cases provide scaling evidence while preserving separate correctness records.
    """

    measured = [_measure_case(name, label, function) for label, function in cases]
    return summarize_probe(name, measured)


def polynomial_rows_are_distinct(exponents: np.ndarray) -> bool:
    """Return whether bounded monomial (a product of variables raised to integer powers)
    exponent rows are unique.

    Check row uniqueness independently of the expected enumeration count.
    """
    return bool(len({tuple(row) for row in exponents}) == exponents.shape[0])


def family_prefix_starts_correctly(prefix: Sequence[tuple[int, ...]], variants: int) -> bool:
    """Return whether family assignments start with the manually derived lexicographic (ordered
    by the first differing entry) prefix.

    Use canonical restricted growth string (RGS) labels so each set partition has one
    representation.

    A restricted growth string uses labels starting at zero; each next label is at most
    one above the largest earlier label.
    This assigns one canonical labeling to each partition into groups.
    """
    if variants < 3:
        expected = [(0,) * variants]
        if variants == 2:
            expected.append((0, 1))
    else:
        expected = [
            (0,) * variants,
            (0,) * (variants - 1) + (1,),
            (0,) * (variants - 2) + (1, 0),
            (0,) * (variants - 2) + (1, 1),
            (0,) * (variants - 2) + (1, 2),
        ]
    return bool(prefix) and list(prefix) == expected[: len(prefix)]


def enumerate_polynomial(
    dimensions: int, degree: int, *, enumerator: Callable[..., np.ndarray] = polynomial_exponents
) -> dict[str, Any]:
    """Check bounded monomial (a product of variables raised to integer powers) enumeration
    against count, degree, and uniqueness requirements.

    Use the formula-based count and exponent invariants as independent correctness
    evidence.
    """
    exponents = enumerator(dimensions, degree)
    expected_terms = math.comb(dimensions + degree, degree)
    shape_passed = exponents.shape == (expected_terms, dimensions)
    integral = bool(
        np.isrealobj(exponents)
        and np.all(np.isfinite(exponents))
        and np.all(exponents == np.floor(exponents))
    )
    degree_passed = integral and bool(
        np.all(exponents >= 0) and np.all(np.sum(exponents, axis=1) <= degree)
    )
    return {
        "inputs": {"dimensions": dimensions, "degree": degree},
        "outputs": {"terms": int(exponents.shape[0])},
        "work_units": expected_terms * max(dimensions, 1),
        "correctness": _correctness(
            reference="closed-form monomial count comb(dimensions + degree, degree)",
            maximum_absolute_error=float(abs(exponents.shape[0] - expected_terms)),
            tolerance=0.0,
            checksum_sha256=_checksum(exponents),
            conditions_passed=shape_passed
            and degree_passed
            and polynomial_rows_are_distinct(exponents),
        ),
    }


def stream_family_assignments(
    variants: int, consume: int, *, enumerator: Callable[..., Any] = iter_assignment_schemes
) -> dict[str, Any]:
    """Measure family assignment streaming and check canonical restricted growth string (RGS)
    order.

    Keep one previous row and compare the initial rows with a manually derived prefix.
    Strict
    lexicographic (ordered by the first differing entry) increase establishes uniqueness
    without retaining all consumed rows. This
    order check alone does not establish that the stream contains every partition.

    A restricted growth string starts at zero; each next label is at most one above the
    largest earlier label.
    Streaming processes one assignment at a time rather than storing the complete
    assignment collection.
    """
    digest = hashlib.sha256()
    before_current, _ = tracemalloc.get_traced_memory()
    stream = enumerator(
        variants,
        order="rgs",
        maximum_schemes=consume,
    )
    consumed = 0
    canonical = True
    previous: tuple[int, ...] | None = None
    prefix: list[tuple[int, ...]] = []
    for scheme in islice(stream, consume):
        digest.update(bytes(scheme.groups))
        labels = tuple(scheme.groups)
        canonical = canonical and (previous is None or previous < labels)
        previous = labels
        if len(prefix) < 5:
            prefix.append(labels)
        canonical = canonical and len(labels) == variants and labels[0] == 0
        largest = 0
        for label in labels[1:]:
            canonical = canonical and 0 <= label <= largest + 1
            largest = max(largest, label)
        consumed += 1
    canonical = canonical and family_prefix_starts_correctly(prefix, variants)
    if consumed:
        del scheme
    del stream
    gc.collect()
    after_current, _ = tracemalloc.get_traced_memory()
    retained = max(after_current - before_current, 0)
    return {
        "inputs": {"variants": variants, "prefix_limit": consume},
        "outputs": {"schemes_consumed": consumed},
        "work_units": consume * max(variants, 1),
        "streaming_retained_bytes_measured": retained,
        "correctness": _correctness(
            reference=(
                "RGS validity, lexicographic order, uniqueness and a hand-computed initial prefix"
            ),
            maximum_absolute_error=float(abs(consumed - consume)),
            tolerance=0.0,
            checksum_sha256=digest.hexdigest(),
            conditions_passed=canonical and consumed == consume,
        ),
    }


def point_history(
    iterations: int, *, optimizer: Callable[..., Any] = differential_evolution
) -> dict[str, Any]:
    """Measure objective evaluation with full population histories retained.

    Count actual evaluated rows so history retention and objective work remain visible
    in the
    evidence.
    """
    measured_rows = 0

    def objective(points: np.ndarray) -> np.ndarray:
        nonlocal measured_rows
        measured_rows += len(points)
        return np.sum(points**2, axis=1)

    problem = OptimizationProblem(
        objective, np.array([[0.5, 0.5]]), Bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    )
    result = optimizer(
        problem,
        options=DifferentialEvolutionOptions(
            population_size=20,
            max_iterations=iterations,
            population_tolerance=0.0,
            generator=np.random.default_rng(7),
        ),
    )
    retained = bool(result.history) and all(
        record.population.shape == (20, 2)
        and record.population_objectives.shape in {(20,), (20, 1)}
        and np.allclose(
            record.population_objectives.reshape(-1),
            np.sum(record.population**2, axis=1),
            rtol=1e-10,
            atol=1e-12,
        )
        and np.all(np.abs(record.population) <= 1.0)
        for record in result.history
    )
    retained = retained and np.allclose(
        result.history[-1].population, result.final_population, rtol=1e-10, atol=1e-12
    )
    return {
        "inputs": {"iterations": iterations},
        "outputs": {"retained_iterations": len(result.history)},
        "work_units": measured_rows,
        "correctness": _correctness(
            reference=(
                "retained bounded populations with sphere objectives; "
                "final history agrees with result"
            ),
            maximum_absolute_error=max(float(np.sum(result.point**2) - 0.5), 0.0),
            tolerance=1e-10,
            checksum_sha256=_checksum(result.point),
            conditions_passed=retained
            and bool(np.all(np.abs(result.point) <= 1.0) and result.objective_value >= 0.0),
        ),
    }


def _probe_definitions() -> tuple[_ProbeDefinition, ...]:
    """Return paired workloads for numerical kernels with declared performance risks.

    Each workload supplies its own correctness evidence and qualification budget.
    """

    def evaluate_polynomial(samples_count: int) -> dict[str, Any]:
        dimensions = 8
        degree = 4
        exponents = polynomial_exponents(dimensions, degree)
        samples = np.linspace(-1.0, 1.0, samples_count * dimensions).reshape(
            samples_count,
            dimensions,
        )
        features = polynomial_features(samples, exponents)
        reference_rows = np.array([0, samples_count // 2, samples_count - 1])
        reference = np.prod(
            samples[reference_rows, None, :] ** exponents[None, :, :],
            axis=2,
        )
        error = float(np.max(np.abs(features[reference_rows] - reference)))
        return {
            "inputs": {
                "samples": samples_count,
                "dimensions": dimensions,
                "degree": degree,
            },
            "outputs": {"terms": int(exponents.shape[0]), "bytes": features.nbytes},
            "work_units": samples_count * exponents.shape[0] * dimensions,
            "correctness": _correctness(
                reference="direct monomial products for the first, middle, and last rows",
                maximum_absolute_error=error,
                tolerance=16.0 * np.finfo(np.float64).eps,
                checksum_sha256=_checksum(features),
                conditions_passed=bool(
                    features.shape == (samples_count, exponents.shape[0])
                    and np.all(np.isfinite(features))
                ),
            ),
        }

    def differentiate_signal(samples_count: int) -> dict[str, Any]:
        stencil_points = 7
        coordinates = np.linspace(-3.0, 3.0, samples_count)
        derivative = signal_derivative(coordinates**3, coordinates, 1, stencil_points)
        reference = 3.0 * coordinates**2
        error = float(np.max(np.abs(derivative - reference)))
        return {
            "inputs": {"samples": samples_count, "stencil_points": stencil_points},
            "outputs": {"values": int(derivative.size)},
            "work_units": samples_count * stencil_points,
            "correctness": _correctness(
                reference="analytic first derivative of x**3 is 3*x**2",
                maximum_absolute_error=error,
                tolerance=5.0e-5,
                checksum_sha256=_checksum(derivative),
                conditions_passed=bool(
                    derivative.shape == coordinates.shape and np.all(np.isfinite(derivative))
                ),
            ),
        }

    def gaussian_posterior(training_count: int, query_count: int) -> dict[str, Any]:
        training = np.linspace(-2.0, 2.0, training_count)[:, None]
        response = np.full(training.shape, 5.0)
        query = np.linspace(-2.5, 2.5, query_count)[:, None]
        fit_started = time.perf_counter()
        model = GaussianProcessSurrogate(optimize_hyperparameters=False).fit(training, response)
        fit_seconds = time.perf_counter() - fit_started
        prediction_started = time.perf_counter()
        prediction = model.predict(query)
        prediction_seconds = time.perf_counter() - prediction_started
        split = query_count // 2
        first = model.predict(query[:split])
        second = model.predict(query[split:])
        reference_mean = np.vstack((first.mean, second.mean))
        if (
            prediction.standard_deviation is None
            or first.standard_deviation is None
            or second.standard_deviation is None
        ):
            raise RuntimeError("Gaussian-process posterior omitted uncertainty")
        reference_deviation = np.vstack((first.standard_deviation, second.standard_deviation))
        error = float(
            max(
                np.max(np.abs(prediction.mean - reference_mean)),
                np.max(np.abs(prediction.standard_deviation - reference_deviation)),
                np.max(np.abs(prediction.mean - 5.0)),
            )
        )
        return {
            "inputs": {
                "training_samples": training_count,
                "query_samples": query_count,
            },
            "outputs": {
                "mean_shape": list(prediction.mean.shape),
                "fit_seconds": fit_seconds,
                "prediction_seconds": prediction_seconds,
            },
            "work_units": training_count**3 + query_count * training_count**2,
            "correctness": _correctness(
                reference=(
                    "constant response predicts its analytic value 5; "
                    "uncertainty is batch-invariant"
                ),
                maximum_absolute_error=error,
                tolerance=5.0e-11,
                checksum_sha256=_checksum(
                    prediction.mean,
                    prediction.standard_deviation,
                ),
                conditions_passed=bool(
                    prediction.mean.shape == (query_count, 1)
                    and prediction.standard_deviation.shape == (query_count, 1)
                    and np.all(np.isfinite(prediction.mean))
                    and np.all(prediction.standard_deviation >= 0.0)
                ),
            ),
        }

    def rejection_sample(requested: int) -> dict[str, Any]:
        dimensions = 8
        candidates_examined = 0

        def criterion(values: np.ndarray) -> np.ndarray:
            """Count candidate rows and accept those with first coordinate no greater than 0.25.

            Rejection sampling draws candidates, retains those passing a criterion, and
            discards the others. This criterion is the callback supplied to the sampler.
            A callback is a supplied function invoked by another operation.
            The fixed random seed makes the performance evidence reproducible.
            """

            nonlocal candidates_examined
            candidates_examined += values.shape[0]
            return values[:, 0] <= 0.25

        design_box = Box(np.zeros(dimensions), np.ones(dimensions))
        samples = random_sample(
            design_box,
            requested,
            rng=np.random.default_rng(20260823),
            region_criterion=criterion,
            max_iterations=20,
        )
        violation = float(max(np.max(samples[:, 0] - 0.25), 0.0))
        return {
            "inputs": {"requested_samples": requested, "dimensions": dimensions},
            "outputs": {"candidates_examined": candidates_examined},
            "work_units": candidates_examined * dimensions,
            "correctness": _correctness(
                reference="every retained sample is finite, in the unit box, and x[0] <= 0.25",
                maximum_absolute_error=violation,
                tolerance=0.0,
                checksum_sha256=_checksum(samples),
                conditions_passed=bool(
                    samples.shape == (requested, dimensions)
                    and np.all(np.isfinite(samples))
                    and np.all(samples >= 0.0)
                    and np.all(samples <= 1.0)
                ),
            ),
        }

    def pairwise_chunks(samples_count: int) -> dict[str, Any]:
        dimensions = 4
        coordinates = np.arange(samples_count, dtype=np.float64)[:, None] ** 2
        samples = np.repeat(coordinates, dimensions, axis=1)
        labels = np.arange(samples_count) % 2 == 0
        selected = closest_points_with_different_labels(
            samples,
            labels,
            maximum_pairwise_distances=8_192,
        )
        reference = np.ones(samples_count, dtype=np.bool_)
        reference[-1] = False
        mismatch_count = int(np.count_nonzero(selected != reference))
        positive = int(np.count_nonzero(labels))
        negative = samples_count - positive
        return {
            "inputs": {
                "samples": samples_count,
                "dimensions": dimensions,
                "maximum_pairwise_distances": 8_192,
            },
            "outputs": {"selected": int(np.count_nonzero(selected))},
            "work_units": positive * negative * dimensions,
            "correctness": _correctness(
                reference=(
                    "analytical nearest-opposite mask for squared coordinates and "
                    "alternating labels"
                ),
                maximum_absolute_error=float(mismatch_count),
                tolerance=0.0,
                checksum_sha256=_checksum(selected),
                conditions_passed=selected.shape == labels.shape,
            ),
        }

    def compensation_path(samples_count: int) -> dict[str, Any]:
        dimensions = 5
        starts = 4
        samples = np.random.default_rng(20260823).random((samples_count, dimensions))
        order, distances = _minimum_distance_path(
            samples,
            number_initial_points=starts,
            maximum_initial_points=starts,
        )
        span = np.ptp(samples, axis=0)
        span[span <= 0.0] = 1.0
        normalized = (samples - np.min(samples, axis=0)) / span
        reference = np.zeros(samples_count, dtype=np.float64)
        reference[1:] = np.linalg.norm(
            normalized[order[1:]] - normalized[order[:-1]],
            axis=1,
        )
        error = float(np.max(np.abs(distances - reference)))
        return {
            "inputs": {
                "samples": samples_count,
                "dimensions": dimensions,
                "starts": starts,
            },
            "outputs": {"path_rows": int(order.size)},
            "work_units": starts * samples_count * (samples_count - 1) * dimensions // 2,
            "correctness": _correctness(
                reference="reported segments equal distances along the returned normalized path",
                maximum_absolute_error=error,
                tolerance=5.0e-13,
                checksum_sha256=_checksum(order, distances),
                conditions_passed=bool(
                    order.shape == (samples_count,)
                    and distances.shape == (samples_count,)
                    and np.unique(order).size == samples_count
                    and distances[0] == 0.0
                    and np.all(distances >= 0.0)
                ),
            ),
        }

    def xray_projection(samples: int) -> dict[str, Any]:
        """Measure projection callback work and retained results without displaying figures."""
        measured_rows = 0

        def objective(points: np.ndarray) -> np.ndarray:
            nonlocal measured_rows
            measured_rows += len(points)
            return np.sum(points**2, axis=1)[:, None]

        domain = XRayDomain(
            objective,
            tuple(DesignVariable(f"x{i}", 0.0, 1.0, 0.25, 0.75) for i in range(3)),
            (QuantityOfInterest("radius", upper=1.0),),
            desired_pairs=((0, 1), (1, 2)),
            number_samples_per_plot=samples,
        )
        session = XRaySession(domain)
        projections = session.evaluate_projections(rng=np.random.default_rng(7))
        return {
            "inputs": {"samples_per_projection": samples},
            "outputs": {"callback_rows": measured_rows},
            "work_units": measured_rows,
            "correctness": _correctness(
                reference="unit-sphere performance labels and unit-box projection containment",
                maximum_absolute_error=0.0,
                tolerance=0.0,
                checksum_sha256=_checksum(*(projection.samples for projection in projections)),
                conditions_passed=bool(projections)
                and all(
                    np.all(projection.samples >= 0.0)
                    and np.all(projection.samples <= 1.0)
                    and np.array_equal(
                        projection.is_good, np.linalg.norm(projection.samples, axis=1) <= 1.0
                    )
                    and np.all(projection.is_feasible)
                    for projection in projections
                ),
            ),
        }

    return (
        _ProbeDefinition(
            "point-full-history",
            _ProbeBudget(16 * 1024**2, 10.0, 2.0),
            (("small", lambda: point_history(8)), ("large", lambda: point_history(16))),
        ),
        _ProbeDefinition(
            "xray-projection",
            _ProbeBudget(16 * 1024**2, 10.0, 2.0),
            (("small", lambda: xray_projection(32)), ("large", lambda: xray_projection(64))),
        ),
        _ProbeDefinition(
            "polynomial-enumeration",
            _ProbeBudget(2 * 1024**2, 5.0, 1.0),
            (
                ("small", lambda: enumerate_polynomial(8, 3)),
                ("large", lambda: enumerate_polynomial(10, 3)),
            ),
        ),
        _ProbeDefinition(
            "polynomial-features",
            _ProbeBudget(16 * 1024**2, 15.0, 2.0),
            (
                ("small", lambda: evaluate_polynomial(200)),
                ("large", lambda: evaluate_polynomial(400)),
            ),
        ),
        _ProbeDefinition(
            "finite-difference-stencils",
            _ProbeBudget(8 * 1024**2, 30.0, 6.0),
            (
                ("small", lambda: differentiate_signal(10_000)),
                ("large", lambda: differentiate_signal(20_000)),
            ),
        ),
        _ProbeDefinition(
            "gaussian-posterior",
            _ProbeBudget(32 * 1024**2, 20.0, 3.0),
            (
                ("small", lambda: gaussian_posterior(150, 300)),
                ("large", lambda: gaussian_posterior(300, 600)),
            ),
        ),
        _ProbeDefinition(
            "family-enumeration-stream",
            _ProbeBudget(
                4 * 1024**2,
                25.0,
                4.0,
                streaming_retained_bytes=512 * 1024,
            ),
            (
                ("small", lambda: stream_family_assignments(10, 5_000)),
                ("large", lambda: stream_family_assignments(18, 20_000)),
            ),
        ),
        _ProbeDefinition(
            "rejection-sampling",
            _ProbeBudget(16 * 1024**2, 30.0, 4.0),
            (
                ("small", lambda: rejection_sample(5_000)),
                ("large", lambda: rejection_sample(10_000)),
            ),
        ),
        _ProbeDefinition(
            "pairwise-distance-chunks",
            _ProbeBudget(16 * 1024**2, 35.0, 5.0),
            (
                ("small", lambda: pairwise_chunks(1_000)),
                ("large", lambda: pairwise_chunks(2_000)),
            ),
        ),
        _ProbeDefinition(
            "compensation-path",
            _ProbeBudget(16 * 1024**2, 60.0, 8.0),
            (
                ("small", lambda: compensation_path(300)),
                ("large", lambda: compensation_path(600)),
            ),
        ),
    )


def _probes() -> list[dict[str, Any]]:
    """Measure each registered workload using its declared qualification policy."""
    return [_measure_probe(probe.name, probe.cases) for probe in _probe_definitions()]


def _write_html(path: Path, report: dict[str, Any]) -> None:
    """Write a Hypertext Markup Language (HTML) view of the performance report.

    Display the retained measurements and failures from the machine-readable report.
    """

    rows: list[str] = []
    for item in report["probes"]:
        scaling = item.get("scaling_evidence", {})
        correctness = item.get("correctness_evidence", {})
        retention = item.get("streaming_retention_evidence")
        retention_text = "n/a"
        if isinstance(retention, dict):
            maximum_retained = retention.get("maximum_retained_bytes")
            retention_text = (
                "missing"
                if maximum_retained is None
                else f"{int(maximum_retained):,} / {int(retention['retained_budget_bytes']):,}"
            )
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item['name']))}</td>"
            f"<td>{'PASS' if item.get('qualification_passed') else 'FAIL'}</td>"
            f"<td>{float(item.get('elapsed_seconds', 0.0)):.6f} / "
            f"{float(item.get('wall_time_ceiling_seconds', 0.0)):.1f}</td>"
            f"<td>{float(scaling.get('work_ratio') or 0.0):.3f} / "
            f"{float(scaling.get('observed_elapsed_ratio') or 0.0):.3f}</td>"
            f"<td>{int(item.get('python_peak_bytes', 0)):,} / "
            f"{int(item.get('python_peak_budget_bytes', 0)):,}</td>"
            f"<td>{'PASS' if correctness.get('passed') else 'FAIL'}</td>"
            f"<td>{retention_text}</td>"
            "<td><code>"
            f"{html.escape(json.dumps(item.get('cases', []), sort_keys=True))}"
            "</code></td>"
            "</tr>"
        )
    status = "QUALIFIED" if report["qualification_passed"] else "NOT QUALIFIED"
    rows_text = "\n".join(rows)
    path.write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<title>DesignOpt performance evidence</title>"
        "<style>body{font-family:system-ui;margin:2rem}table{border-collapse:collapse}"
        "th,td{border:1px solid #bbb;padding:.5rem;text-align:left;vertical-align:top}"
        "code{white-space:pre-wrap;overflow-wrap:anywhere}</style>"
        "<h1>DesignOpt algorithmic-budget evidence v4</h1>"
        f"<p><strong>{status}</strong>. Every probe requires paired work, scaling, "
        "reference/tolerance/checksum, Python-memory, and wall-time evidence. "
        "The stream probe additionally qualifies measured retained bytes.</p>"
        "<p>The large-case wall ceiling is calibrated from the small case and "
        "estimated-work ratio, then bounded by a conservative absolute ceiling.</p>"
        "<table><thead><tr><th>Probe</th><th>Result</th><th>Seconds / ceiling</th>"
        "<th>Work ratio / time ratio</th><th>Peak bytes / ceiling</th>"
        "<th>Correctness</th><th>Retained bytes / ceiling</th><th>Cases</th>"
        f"</tr></thead><tbody>{rows_text}</tbody></table></html>\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run performance workloads and write JavaScript Object Notation (JSON) and Hypertext
    Markup
    Language (HTML) reports.

    Use the selected output directory and return qualification failure when any required
    workload fails.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args(argv)
    output = options.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    probes = _probes()
    ceiling_total = sum(probe.budget.absolute_wall_seconds for probe in _probe_definitions())
    report: dict[str, Any] = {
        "policy": "algorithmic-budgets-v4",
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "thread_settings": {
                name: os.environ.get(name)
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
        },
        "methodology": {
            "work_units": "Estimated arithmetic work except explicitly measured callback rows",
            "timing": "One measured small and large case; no warmup or historical trend claim",
            "memory": "tracemalloc Python allocations; not complete native RSS",
            "fit_and_prediction": "Gaussian fit and first prediction timings recorded separately",
        },
        "wall_time_is_qualification_threshold": True,
        "calibration": {
            "method": (
                "paired small/large cases; the large-case ceiling is the greater of "
                "a conservative floor and small-case time times the allowed estimated-work "
                "scaling ratio, bounded by an absolute per-probe ceiling"
            ),
            "enclosing_stage_timeout_seconds": _ENCLOSING_STAGE_TIMEOUT_SECONDS,
            "absolute_probe_ceilings_total_seconds": ceiling_total,
            "reserved_stage_headroom_seconds": _ENCLOSING_STAGE_TIMEOUT_SECONDS - ceiling_total,
            "timing_floor_seconds": _TIMING_FLOOR_SECONDS,
        },
        "required_evidence": [
            "paired_sizes",
            "deterministic_estimated_work_units",
            "scaling_ratio",
            "reference_check",
            "numeric_tolerance",
            "output_checksum_sha256",
            "python_peak_memory",
            "wall_time",
            "measured_streaming_retention_for_stream_probes",
        ],
        "probes": probes,
    }
    report["qualification_passed"] = bool(probes) and all(
        probe.get("qualification_passed") is True for probe in probes
    )
    (output / "performance.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_html(output / "performance.html", report)
    return 0 if report["qualification_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
