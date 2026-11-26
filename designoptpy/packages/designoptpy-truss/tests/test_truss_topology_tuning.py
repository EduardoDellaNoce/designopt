# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the research tuning table of the truss topologies.

The table gives three SSO settings of research runs for 17 pairs of a study and a library
topology. The tests protect the transcribed values and the rejection of every other pair.
The cases are also the reference vector ``G286-truss-topology-tuning.json`` of the plan.
"""

from __future__ import annotations

import pytest

from designoptpy.truss import TrussTopologyTuning, truss_topology_tuning

# (name, study): (maximum_iterations_per_phase, growth_rate, trimming_passes)
_RESEARCH_VALUES = {
    ("2-bar-planar", "bar-properties"): (150, 0.01, "reduced"),
    ("4-bar-planar", "bar-properties"): (150, 0.07, "reduced"),
    ("6-bar-planar", "bar-properties"): (200, 0.07, "single"),
    ("18-bar-planar", "bar-properties"): (300, 0.01, "single"),
    ("38-bar-planar", "bar-properties"): (300, 0.007, "single"),
    ("12-bar-spatial", "bar-properties"): (300, 0.04, "reduced"),
    ("21-bar-spatial", "bar-properties"): (300, 0.005, "single"),
    ("39-bar-spatial", "bar-properties"): (300, 0.004, "single"),
    ("crane-jib", "bar-properties"): (20, 0.0004, "single"),
    ("4-bar-planar", "movable-nodes"): (30, 0.07, "full"),
    ("2-coordinate-planar", "movable-nodes"): (30, 0.07, "full"),
    ("6-bar-planar", "movable-nodes"): (35, 0.06, "reduced"),
    ("18-bar-planar", "movable-nodes"): (250, 0.01, "reduced"),
    ("38-bar-planar", "movable-nodes"): (300, 0.007, "reduced"),
    ("12-bar-spatial", "movable-nodes"): (100, 0.04, "reduced"),
    ("21-bar-spatial", "movable-nodes"): (300, 0.005, "reduced"),
    ("39-bar-spatial", "movable-nodes"): (300, 0.004, "reduced"),
}


@pytest.mark.parametrize(
    ("name", "study"), list(_RESEARCH_VALUES), ids=[f"{s}:{n}" for n, s in _RESEARCH_VALUES]
)
def test_topology_tuning_returns_the_research_values_of_each_study(name: str, study: str) -> None:
    """Verify that each supported pair returns its research values exactly.

    Parameters
    ----------
    name : str
        Case value: a library topology name.
    study : str
        Case value: a research study name.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The expected values are the research table. Several of them differ from the teaching
    catalogues, for example ``18-bar-planar`` has 300 iterations per phase here and 200 in
    ``bar_property_truss_study``.

    Regression: a transcription error, or values of a teaching catalogue copied into the
    research table.
    """
    iterations, growth_rate, trimming_passes = _RESEARCH_VALUES[(name, study)]
    assert truss_topology_tuning(name, study=study) == TrussTopologyTuning(
        name=name,
        study=study,
        maximum_iterations_per_phase=iterations,
        growth_rate=growth_rate,
        trimming_passes=trimming_passes,
    )


@pytest.mark.parametrize(
    ("name", "study", "listed_name"),
    [
        ("2-coordinate-planar", "bar-properties", "crane-jib"),
        ("2-bar-planar", "movable-nodes", "2-coordinate-planar"),
        ("crane-jib", "movable-nodes", "6-bar-planar"),
        ("18-Bar-2D", "bar-properties", "18-bar-planar"),
        ("2-bar-planar", "box", "movable-nodes"),
    ],
    ids=["untuned-bar-properties", "nothing-moves", "untuned-movable-nodes", "alias", "study"],
)
def test_topology_tuning_rejects_unsupported_pairs_and_names(
    name: str, study: str, listed_name: str
) -> None:
    """Verify that every pair outside the table raises ValueError with a helpful message.

    Parameters
    ----------
    name : str
        Case value: a topology name, valid or not.
    study : str
        Case value: a study name, valid or not.
    listed_name : str
        Case value: a name that the message must contain.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An untuned pair lists the tuned topologies of its study, so the crane jib without movable
    nodes names ``6-bar-planar``. ``"18-Bar-2D"`` is an older spelling; the message lists the
    library spelling. An unknown study names the valid studies.

    Regression: a silent default for an untuned topology, or aliases creeping back.
    """
    with pytest.raises(ValueError, match=listed_name):
        truss_topology_tuning(name, study=study)
