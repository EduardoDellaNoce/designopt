# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the run selections of the one-option sensitivity views of a batch."""

from __future__ import annotations

import numpy as np

from designoptpy.sso import BatchCase, BoxSsoOptions, OptionValueSource, sensitivity_selections


def test_declared_selection_groups_related_and_one_option_cases() -> None:
    """Other options keep a run related to a selection but out of its one-option group."""
    cases = (
        BatchCase("base", "", {"gain": 1}),
        BatchCase("change", "base", {"gain": 2}),
        # "extra" also sets "other", so it is related but not individual. "missing" has no "gain".
        # The reference has no numeric "other", so no "other" selection exists.
        # The reference vector G043-sensitivity-selections-declared.json uses the same cases.
        BatchCase("extra", "base", {"gain": 3, "other": 7}),
        BatchCase("missing", "base", {"other": 9}),
    )
    (selection,) = sensitivity_selections(cases)
    assert selection.option_name == "gain"
    assert selection.reference_id == "base"
    assert selection.value_source is OptionValueSource.DECLARED
    np.testing.assert_array_equal(selection.related_indices, [0, 1, 2])
    np.testing.assert_array_equal(selection.related_values, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(selection.individual_indices, [0, 1])
    np.testing.assert_array_equal(selection.individual_values, [1.0, 2.0])


def test_executed_values_remove_an_effect_that_case_limits_equalized() -> None:
    """Executed iteration totals, not declared totals, decide the selection."""
    cases = (
        BatchCase("s1", "", {"maximum_iterations": 40}),
        BatchCase("s6", "s1", {"maximum_iterations": 20}),
    )
    # Under a cap of 3 + 3 iterations, both executed totals are 6, so no option effect shows.
    # The reference vector G043-sensitivity-selections-executed.json uses the same cases.
    capped = [
        BoxSsoOptions(maximum_exploration_iterations=3, maximum_consolidation_iterations=3),
    ] * 2
    assert sensitivity_selections(cases, executed_options=capped) == ()
    separated = [
        BoxSsoOptions(maximum_exploration_iterations=20, maximum_consolidation_iterations=20),
        BoxSsoOptions(maximum_exploration_iterations=10, maximum_consolidation_iterations=10),
    ]
    (selection,) = sensitivity_selections(cases, executed_options=separated)
    assert selection.value_source is OptionValueSource.EXECUTED
    np.testing.assert_array_equal(selection.related_indices, [1, 0])
    np.testing.assert_array_equal(selection.related_values, [20.0, 40.0])


def test_reference_ids_match_case_ids_exactly() -> None:
    """A reference ID that differs from a case ID in letter case names no case."""
    cases = (
        BatchCase("base", "", {"gain": 1}),
        # The batch runner compares IDs exactly; a casefold comparison would form a "gain" group.
        BatchCase("variant", "BASE", {"gain": 2}),
    )
    assert sensitivity_selections(cases) == ()
