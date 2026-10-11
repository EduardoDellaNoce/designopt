"""Test Box X-Ray independent configuration copies and retained evaluation evidence.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from designopt.sso import (
    BoxSsoOptions,
    DesignEvaluation,
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    RequirementSpace,
    XRayDomain,
    XRayResourceLimits,
    XRaySession,
)
from designopt.sso.evaluation import MeasureDeficitOptions


def _domain(**options: object) -> XRayDomain:
    """Build a controlled small raw-measure domain."""
    return XRayDomain(
        lambda samples: np.full((len(samples), 1), 0.25),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


@pytest.mark.parametrize("form", ["mapping", "pairs", "alternating"])
@pytest.mark.parametrize("option", ["sampling_options", "optimization_options"])
def test_every_option_input_form_owns_nested_values(form: str, option: str) -> None:
    """Caller changes and public in-place changes cannot rewrite model inputs."""
    source = {"nested": {"position": np.array([0.2, 0.4]), "schedule": [1, 2]}}
    value = (
        source
        if form == "mapping"
        else list(source.items())
        if form == "pairs"
        else ["nested", source["nested"]]
    )
    domain = _domain()
    domain.configure(**{option: value})
    source["nested"]["position"][0] = 0.9
    source["nested"]["schedule"][0] = 20
    installed = getattr(domain, option)
    np.testing.assert_allclose(installed["nested"]["position"], [0.2, 0.4], atol=1e-12)
    assert installed["nested"]["schedule"] == (1, 2)
    with pytest.raises(TypeError):
        installed["nested"] = {}
    with pytest.raises(TypeError):
        installed["nested"]["schedule"] = ()
    with pytest.raises(ValueError):
        installed["nested"]["position"][0] = 0.9


def test_replacing_sampler_options_rejects_result_from_previous_configuration() -> None:
    """Validated replacement invalidates a computation built from the old inputs."""
    domain = _domain(sampling_options={"fraction": 0.2})
    domain.configure(
        sampling_method=lambda box, n, rng, fraction: np.full((n, box.dimension), fraction)
    )
    session = XRaySession(domain)
    result = session.compute_projections()
    domain.configure(sampling_options={"fraction": 0.8})
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    np.testing.assert_allclose(
        session.evaluate_projections()[0].samples, [[0.8, 0.8], [0.8, 0.8]], atol=1e-12
    )
    assert session.session_record()["sampling_options"]["fraction"] == pytest.approx(0.8)


@pytest.mark.parametrize(
    "bound, expected", [("lower", 0.0), ("upper", 1.0), ("box_lower", 0.2), ("box_upper", 0.8)]
)
def test_variable_scalar_buffers_cannot_change_geometry(bound: str, expected: float) -> None:
    """Accepted zero-dimensional bounds become owning read-only Python numbers."""
    source = np.array(expected)
    values = {"lower": 0.0, "upper": 1.0, "box_lower": 0.2, "box_upper": 0.8, bound: source}
    record = DesignVariable("x", **values)
    source[...] = 9.0
    assert getattr(record, bound) == pytest.approx(expected)


@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_qoi_scalar_buffers_cannot_change_requirement_limits(bound: str) -> None:
    """Accepted scalar buffers cannot change future labels behind a read-only record."""
    source = np.array(0.5)
    record = QuantityOfInterest("q", **{bound: source})
    source[...] = 9.0
    assert getattr(record, bound) == pytest.approx(0.5)


def test_parameter_scalar_buffers_cannot_change_parameter_values() -> None:
    """Changing the caller's scalar buffer cannot alter the stored design parameter."""
    parameter_source = np.array(2.0)
    parameter = DesignParameter("p", parameter_source)
    parameter_source[...] = 4.0
    assert parameter.value == pytest.approx(2.0)


def test_wide_known_raw_channels_fail_before_retaining_a_result() -> None:
    """Matching deficit column layouts do not exempt wider numeric supporting-data arrays from
    memory limits.
    """

    class WideRaw:
        """Return a small deficit array with wider supported numeric evidence."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Supply known raw and normalization matrices aligned with each chunk."""
            return DesignEvaluation(
                -np.ones((len(samples), 1)),
                np.empty((len(samples), 0)),
                {
                    "performance_measure": np.ones((len(samples), 40)),
                    "physical_feasibility_measure": np.ones((len(samples), 40)),
                    "performance_normalization_factor": np.ones((len(samples), 40)),
                },
            )

    domain = _domain(resource_limits=XRayResourceLimits(maximum_memory_estimate_bytes=2000))
    domain.evaluator = WideRaw()
    session = XRaySession(domain)
    with pytest.raises(ValueError, match="allocation"):
        session.evaluate_projections(maximum_evaluation_batch_size=1)
    assert not session.projections


@pytest.mark.parametrize("batch_size", [1, 2])
def test_effective_memory_plan_bounds_all_retained_known_numeric_arrays(batch_size: int) -> None:
    """Effective plans include raw measures and factors for one or several chunks."""
    session = XRaySession(_domain())
    session.evaluate_projections(maximum_evaluation_batch_size=batch_size)
    arrays = []
    for projection, evaluation in zip(session.projections, session.evaluation_data, strict=True):
        arrays.extend(
            [
                projection.samples,
                projection.score,
                projection.is_good,
                projection.is_feasible,
                projection.requirement_violated,
                evaluation.performance_deficit,
                evaluation.physical_feasibility_deficit,
            ]
        )
        metadata = evaluation.metadata
        for name in (
            "performance_measure",
            "physical_feasibility_measure",
            "performance_normalization_factor",
            "physical_feasibility_normalization_factor",
        ):
            value = (
                metadata.get(name)
                if isinstance(metadata, Mapping)
                else getattr(metadata, name, None)
            )
            if value is not None:
                arrays.append(np.asarray(value))
    assert sum(array.nbytes for array in arrays) <= session.last_work_plan.memory_estimate_bytes
    assert (
        session.last_work_plan.memory_estimate_bytes
        > session.domain.plan_workload().memory_estimate_bytes
    )


def test_projection_csv_ignores_unserialized_stale_optimization(tmp_path: Path) -> None:
    """Current projection tables stay usable while combined archives reject old optimization."""
    session = XRaySession(_domain())
    session.optimize(
        options=BoxSsoOptions(maximum_iterations=1, number_samples=2), rng=np.random.default_rng(8)
    )
    session.domain.configure(number_samples_per_plot=3)
    session.evaluate_projections()
    output = session.export_results_table(tmp_path / "current.csv")
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert all(row["classification"] == "Good" for row in rows)
    with pytest.raises(ValueError, match="stale optimization"):
        session.export_npz(tmp_path / "combined.npz")
    bounds = session.domain.get_design_box().copy()
    projection_samples = session.projections[0].samples.copy()
    session.discard_optimization()
    session.export_npz(tmp_path / "combined.npz")
    np.testing.assert_allclose(session.domain.get_design_box(), bounds, atol=1e-12)
    np.testing.assert_allclose(session.projections[0].samples, projection_samples, atol=1e-12)


def test_archive_retains_effective_optimizer_inputs_completion_and_plans(tmp_path: Path) -> None:
    """Per-operation options survive independently of the configured domain default."""
    session = XRaySession(_domain())
    options = BoxSsoOptions(maximum_iterations=1, number_samples=3)
    result = session.optimize(options=options, rng=np.random.default_rng(6))
    session.evaluate_projections(rng=np.random.default_rng(7))
    with np.load(session.export_npz(tmp_path / "evidence.npz"), allow_pickle=False) as archive:
        record = json.loads(str(archive["session_record_json"]))
        native_options = json.loads(str(archive["optimization_effective_options_json"]))
        completion = json.loads(str(archive["optimization_completion_json"]))
        plan = json.loads(str(archive["optimization_work_plan_json"]))
    assert record["optimization_options"]["state"] == "unavailable"
    assert native_options["number_samples"] == 3
    assert completion["termination_reason"] == str(result.termination_reason)
    assert plan["evaluation_count"] == session.last_optimization_work_plan.evaluation_count
    assert record["optimization_initial_rng_state"]["bit_generator"] == "PCG64"
    assert record["projection_initial_rng_state"]["bit_generator"] == "PCG64"


def test_archive_records_resolved_projection_inputs_over_configured_defaults(
    tmp_path: Path,
) -> None:
    """The archive identifies explicit operation overrides that generated its rows."""
    session = XRaySession(_domain())
    session.evaluate_projections(
        number_samples=3,
        maximum_evaluation_batch_size=1,
        requirement_space=RequirementSpace.OMEGA_0,
        rng=np.random.default_rng(7),
    )
    with np.load(
        session.export_npz(tmp_path / "projection-inputs.npz"), allow_pickle=False
    ) as archive:
        record = json.loads(str(archive["session_record_json"]))
    assert record["number_samples_per_plot"] == 2
    assert record["projection_effective_options"]["number_samples"] == 3
    assert record["projection_effective_options"]["maximum_evaluation_batch_size"] == 1
    assert record["projection_effective_options"]["requirement_space"] == "Omega0"
    assert record["projection_work_plan"]["sample_count"] == 3


def test_raw_mapping_conversion_policies_and_physical_limits_are_domain_owned() -> None:
    """quantity of interest (QOI) edits rebuild raw measure conversion with the existing scoped
    policies.

    The initial upper-side margin is (0.25 - 0.5) / 2 = -0.125. Nonpositive margins
    divide by weight four, giving -0.03125. After the upper limit becomes 0.1,
    the positive normalized excess 0.075 multiplies by four, giving 0.3.
    The physical margin stays 0.75 - 1 = -0.25 with unit normalization and weight.
    """
    domain = _domain(
        performance_deficit_options=MeasureDeficitOptions(
            normalization_factor=2.0, weight_upper_limit=4.0
        ),
        physical_deficit_options=MeasureDeficitOptions(normalization_factor=1.0),
        physical_lower=-np.inf,
        physical_upper=1.0,
    )
    domain.evaluator = lambda samples: (
        np.full((len(samples), 1), 0.25),
        np.full((len(samples), 1), 0.75),
    )
    evaluation = domain.effective_evaluator().evaluate(np.zeros((1, 2)))
    np.testing.assert_allclose(evaluation.performance_deficit, [[-0.03125]], atol=1e-12)
    np.testing.assert_allclose(evaluation.physical_feasibility_deficit, [[-0.25]], atol=1e-12)
    domain.update_quantities_of_interest_upper_limits(0.1)
    updated = domain.effective_evaluator().evaluate(np.zeros((1, 2)))
    np.testing.assert_allclose(updated.performance_deficit, [[0.3]], atol=1e-12)
    np.testing.assert_allclose(updated.physical_feasibility_deficit, [[-0.25]], atol=1e-12)


def test_retained_numeric_counter_counts_shared_known_buffers_once() -> None:
    """Count 100 retained bytes while counting a shared raw buffer once.

    Two rows use 32 coordinate bytes, 16 score bytes, four Boolean label bytes, and 16 index bytes.
    Performance deficits use 16 bytes. Both raw metadata names share one additional 16-byte buffer.
    The total is 32 + 16 + 4 + 16 + 16 + 16 = 100 bytes.
    """
    from designopt.sso._xray_runtime import _retained_projection_numeric_bytes
    from designopt.sso.models import Box, ProjectionEvaluation

    box = Box([0, 0], [1, 1])
    projection = ProjectionEvaluation(
        (0, 1), [[0.2, 0.3], [0.4, 0.5]], [-1, -1], [True, True], [True, True], [0, 0], box, box
    )
    raw = np.array([[0.2], [0.4]])
    evaluation = DesignEvaluation(
        [[-1], [-1]],
        np.empty((2, 0)),
        {"performance_measure": raw, "performance_normalization_factor": raw},
    )
    assert _retained_projection_numeric_bytes((projection,), (evaluation,)) == 100


def test_known_raw_numeric_evidence_owns_returned_callback_buffers() -> None:
    """Later configured function-buffer changes cannot rewrite retained raw measure evidence."""
    source = np.array([[0.2], [0.4]])

    class RawBuffer:
        """Return valid deficits with an otherwise caller-supplied raw metadata buffer."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Associate the controlled raw buffer with this two-row sample batch."""
            return DesignEvaluation(
                -np.ones((len(samples), 1)),
                np.empty((len(samples), 0)),
                {"performance_measure": source},
            )

    domain = _domain()
    domain.evaluator = RawBuffer()
    session = XRaySession(domain)
    session.evaluate_projections()
    source[:] = 0.9
    np.testing.assert_allclose(
        session.evaluation_data[0].metadata["performance_measure"], [[0.2], [0.4]], atol=1e-12
    )
