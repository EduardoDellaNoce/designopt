"""Test domain-bound transactions and portable X-Ray evidence input and result rules.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from designopt.core import MappingResult
from designopt.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession


def _domain(offset: float = 0) -> XRayDomain:
    """Build a two-variable raw-measure model in a shifted unit box."""
    return XRayDomain(
        lambda samples: samples[:, :1],
        (
            DesignVariable(f"x{offset}", offset, offset + 1, offset, offset + 1),
            DesignVariable(f"y{offset}", offset, offset + 1, offset, offset + 1),
        ),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
    )


def test_different_domain_rebind_discards_old_samples_before_failure(tmp_path: Path) -> None:
    """Equal revisions cannot relabel old sample evidence from a new domain."""

    def failed_mapping(samples: np.ndarray) -> np.ndarray:
        """Simulate an unavailable new-domain model."""
        raise RuntimeError("replacement_model_failure")

    original, replacement_template = _domain(), _domain(10)
    replacement = XRayDomain(
        failed_mapping,
        replacement_template.variables,
        replacement_template.quantities_of_interest,
        number_samples_per_plot=2,
    )
    session = XRaySession(original)
    session.evaluate_projections()
    session.bind_domain(replacement)
    assert not session.projections
    assert session.selected_values is None
    with pytest.raises(RuntimeError, match="replacement_model_failure"):
        session.evaluate_projections()
    with pytest.raises(RuntimeError, match="evaluated projections"):
        session.export_results_table(tmp_path / "old.csv")
    with np.load(session.export_npz(tmp_path / "new.npz"), allow_pickle=False) as archive:
        assert "projection_0_samples" not in archive
        np.testing.assert_allclose(archive["design_space"], [[10, 10], [11, 11]], atol=1e-12)
        record = json.loads(str(archive["session_record_json"]))
        assert record["projection_status"] == "unavailable"


def test_public_compute_isolated_commit_rejects_changed_domain() -> None:
    """A completed computation cannot be committed after an accepted bound edit."""
    domain = _domain()
    session = XRaySession(domain)
    result = session.compute_projections(rng=np.random.default_rng(4))
    assert not session.projections
    domain.update_design_box_lower_bounds(0.25, 0)
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    assert not session.projections


def test_same_domain_snapshot_can_commit_complete_evidence() -> None:
    """An independently computed public result retains its originating binding."""
    domain = _domain()
    session = XRaySession(domain)
    result = XRaySession(domain.snapshot()).compute_projections()
    session.commit_result(result)
    assert session.projections
    np.testing.assert_allclose(
        session.projections[0].samples[:, :1],
        session.evaluation_data[0].metadata.performance_measure,
        atol=1e-12,
    )


def test_raw_measures_deficits_and_serializable_record_survive_export(tmp_path: Path) -> None:
    """Archive and comma-separated values (CSV) retain raw measures, normalized deficits and
    unavailable recorded inputs and source.
    """
    domain = _domain()
    domain.configure(
        sampling_method=lambda box, count, rng, **options: np.tile([0.25, 0.75], (count, 1))
    )
    session = XRaySession(domain)
    session.evaluate_projections()
    csv_path = session.export_results_table(tmp_path / "results.csv")
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    for row in rows:
        assert float(row["measure_q"]) == pytest.approx(0.25)
        assert float(row["x0"]) == pytest.approx(0.25)
        assert float(row["deficit_q"]) == pytest.approx(-0.5)
    with np.load(session.export_npz(tmp_path / "data.npz"), allow_pickle=False) as archive:
        np.testing.assert_allclose(
            archive["projection_0_performance_measure"],
            archive["projection_0_samples"][:, :1],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            archive["projection_0_performance_deficit"], [[-0.5], [-0.5]], atol=1e-12
        )
        record = json.loads(str(archive["session_record_json"]))
    assert record["projection_status"] == "current"
    assert record["callback_provenance"] == "unverifiable_hidden_state"
    json.dumps(record, allow_nan=False)


def test_partial_session_record_bounds_auxiliary_and_tags_unsupported_values() -> None:
    """Saved supporting data explicitly marks unsupported objects and values that exceed the size
    limit.
    """

    def mapping(samples: np.ndarray) -> MappingResult:
        """Emit numeric quantities with unsupported and oversized auxiliary data."""
        return MappingResult(
            samples[:, :1],
            metadata={
                "complex": np.complex64(1 + 2j),
                "large": [None] * 2000,
            },
        )

    domain = _domain()
    domain.system_evaluation = mapping
    session = XRaySession(domain)
    session.evaluate_projections()
    record = session.session_record()
    json.dumps(record, allow_nan=False)
    auxiliary = record["mapping_auxiliary_output"][0]
    assert auxiliary["complex"]["state"] == "unverifiable"
    assert auxiliary["large"]["state"] == "omitted_resource_limit"
