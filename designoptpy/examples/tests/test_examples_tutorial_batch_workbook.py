# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the packaged batch workbook and the workbook-driven batch lesson of tutorial 07.

The workbook declares six box SSO cases of a sensitivity study around the reference case
S001. The lesson runs every case with small caps, so the checks stay short.
"""

from __future__ import annotations

from pathlib import Path

from designoptpy.sso import read_batch_cases

WORKBOOK = Path(__file__).resolve().parents[1] / "tutorials" / "data" / "batch_tutorial_sphere.xlsx"


def test_packaged_batch_workbook_declares_the_six_sphere_cases() -> None:
    """The packaged workbook reads as the six declared cases with their exact options.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each case changes one option of S001: the sample count (100 or 300), the growth rate
    (0.1), the consolidation purity (0.85), or the total iteration count (20). The reader
    returns whole-number cells as integers, also the purity 1, so the options compare with
    ``==`` without a type assertion.

    Regression: a lost, renamed, or edited case of the packaged study.
    """
    reference = {
        "number_samples": 200,
        "growth_rate": 0.2,
        "consolidation_purity": 1,
        "maximum_iterations": 40,
        "apply_leanness": "never",
    }
    expected = {
        "S001": reference,
        "S002": {**reference, "number_samples": 100},
        "S003": {**reference, "number_samples": 300},
        "S004": {**reference, "growth_rate": 0.1},
        "S005": {**reference, "consolidation_purity": 0.85},
        "S006": {**reference, "maximum_iterations": 20},
    }
    cases = read_batch_cases(WORKBOOK)
    assert [case.id for case in cases] == list(expected)
    assert [case.reference_id for case in cases] == ["", *["S001"] * 5]
    for case in cases:
        assert dict(case.options) == expected[case.id]
