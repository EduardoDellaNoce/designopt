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
    """Ragged inputs return invalid with a message instead of leaking conversion errors."""
    assert not is_binary_label_array([[0], [0, 1]])
    valid, message = is_valid_component_index([[0], [0, 1]], 2)
    assert not valid
    assert message
    valid, message = is_valid_design_box([[0.0], [1.0, 2.0]])
    assert not valid
    assert "matrix" in message


def test_partition_with_an_empty_component_is_invalid() -> None:
    """A partition with an empty component is invalid, even for a one-variable domain."""
    valid, _ = is_valid_component_index([[0], []], n_dimension=1)
    assert not valid


def test_partition_missing_most_of_a_large_domain_is_invalid() -> None:
    """An incomplete partition of a huge domain is invalid."""
    # The size 10**15 checks the rejection without building the full index set.
    valid, _ = is_valid_component_index([[0]], n_dimension=10**15)
    assert not valid
