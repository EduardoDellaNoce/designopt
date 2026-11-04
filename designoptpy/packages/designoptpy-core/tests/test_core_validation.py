# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check validation predicates that return a result instead of raising for malformed input."""

from __future__ import annotations

from designoptpy.core.validation import (
    is_binary_label_array,
    is_valid_component_index,
    is_valid_design_box,
)


def test_ragged_and_wrong_type_inputs_return_false() -> None:
    """Check ragged and wrong type inputs return false.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Ragged rows do not define a rectangular numeric array. Invalid partitions and boxes must also
    supply a diagnostic message.

    Regression: Ragged inputs must report invalidity without leaking conversion errors.
    """
    assert not is_binary_label_array([[0], [0, 1]])
    valid, message = is_valid_component_index([[0], [0, 1]], 2)
    assert not valid
    assert message
    valid, message = is_valid_design_box([[0.0], [1.0, 2.0]])
    assert not valid
    assert "matrix" in message


def test_partition_with_an_empty_component_is_invalid() -> None:
    """Check partition with an empty component is invalid.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Each component must contain at least one index, even when the declared domain has only one
    variable.

    Regression: Empty partition components must not count as a valid variable partition.
    """
    valid, _ = is_valid_component_index([[0], []], n_dimension=1)
    assert not valid


def test_partition_missing_most_of_a_large_domain_is_invalid() -> None:
    """Check partition missing most of a large domain is invalid.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    One index cannot cover a domain of 1e15 design variables.

    A single index cannot cover 10**15 variables. This case checks rejection without constructing
    the full domain.

    Regression: An incomplete partition of a huge domain must not be accepted.
    """
    valid, _ = is_valid_component_index([[0]], n_dimension=10**15)
    assert not valid
