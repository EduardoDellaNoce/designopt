# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the run selections of the one-option sensitivity views of a batch.

A selection pairs one reference case with one numeric option. It holds the related runs and
the runs that change this option alone. The option values come from the batch cases
(declared) or from the options that each run used (executed). Small case tables give the
expected selections by hand.
"""

from __future__ import annotations

import numpy as np

from designoptpy.sso import BatchCase, BoxSsoOptions, OptionValueSource, sensitivity_selections


def test_declared_selection_groups_related_and_one_option_cases() -> None:
    """Related runs may change other options; individual runs change one option alone.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    All four cases name ``base`` as reference, except ``base`` itself. ``change`` differs in
    ``gain`` alone. ``extra`` also sets ``other``, so it is related but not individual.
    ``missing`` has no ``gain``, so it takes no part in the ``gain`` selection. The reference
    has no numeric ``other``, so no ``other`` selection exists. The reference vector
    ``G043-sensitivity-selections-declared.json`` uses the same cases.

    Regression: Other options entering the one-option group.
    """
    cases = (
        BatchCase("base", "", {"gain": 1}),
        BatchCase("change", "base", {"gain": 2}),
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
    """Executed iteration totals decide the selection, not the declared totals.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The cases declare 40 and 20 iterations. Under a cap of 3 iterations per phase, both run
    3 + 3 iterations, so both executed totals are 6 and no option effect can show: no
    selection. With phase limits 20/20 and 10/10, the totals are 40 and 20, and the selection
    sorts them by value. The reference vector ``G043-sensitivity-selections-executed.json``
    uses the same cases.

    Regression: A false option effect that the case limits removed.
    """
    cases = (
        BatchCase("s1", "", {"maximum_iterations": 40}),
        BatchCase("s6", "s1", {"maximum_iterations": 20}),
    )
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
    """A reference ID that differs from a case ID in letter case names no case.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The batch runner compares IDs exactly, so ``BASE`` does not name ``base``. A comparison
    after ``str.casefold`` would form a group and a ``gain`` selection.

    Regression: Letter-case folding that the batch runner rejects.
    """
    cases = (
        BatchCase("base", "", {"gain": 1}),
        BatchCase("variant", "BASE", {"gain": 2}),
    )
    assert sensitivity_selections(cases) == ()
