"""Apply explicit resource limits to file processing and numerical work.

Estimate known allocations and work before starting an operation. Reject estimates that exceed
the selected policy, whose field values cannot be reassigned. These estimates bound known arrays
and operations. They do not include hidden implementation allocations or arbitrary supplied
function work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from math import prod
from numbers import Real
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class ResourceBudgetPolicy:
    """Store resource limits for file processing and numerical operations.

    The policy is immutable: callers cannot reassign its limit fields after construction.

    Explicit estimates bound known work before allocation. They do not bound hidden
    implementation or arbitrary user-supplied function work.

    Pass one policy object explicitly to each operation. Operations use only limits relevant to
    their work; they do not change application-wide settings. Every field is a strictly positive
    finite limit. Environment variables cannot disable these limits.

    Parameters
    ----------
    maximum_file_bytes : int
        Maximum compressed or ordinary input-file bytes.
    maximum_archive_members : int
        Maximum members in an archive container.
    maximum_archive_expanded_bytes : int
        Maximum sum of declared expanded archive-member bytes.
    maximum_archive_compression_ratio : float
        Maximum expanded-to-compressed ratio of one archive member.
    maximum_sheets, maximum_rows, maximum_columns, maximum_cells : int
        Tabular input dimensions and total-cell limits.
    maximum_string_length : int
        Maximum characters in one ingested text value.
    maximum_literal_depth, maximum_literal_elements : int
        Recursive literal-parser depth and produced-element limits.
    maximum_variables, maximum_pairs, maximum_samples : int
        Problem-shape and sampling limits.
    maximum_evaluations, maximum_figures : int
        Evaluation and rendered-figure count limits.
    maximum_output_rows, maximum_output_bytes : int
        Serialized output row and byte limits.
    maximum_memory_estimate_bytes : int
        Maximum planned memory estimate, in bytes, before arrays are created.
    maximum_wall_time_seconds : float
        Elapsed-time limit in seconds. Enforce it through checks during work or through a
        supervising process.
    """

    maximum_file_bytes: int = 50 * 1024 * 1024
    maximum_archive_members: int = 2_048
    maximum_archive_expanded_bytes: int = 200 * 1024 * 1024
    maximum_archive_compression_ratio: float = 200.0
    maximum_sheets: int = 16
    maximum_rows: int = 200_000
    maximum_columns: int = 1_024
    maximum_cells: int = 5_000_000
    maximum_string_length: int = 1_000_000
    maximum_literal_depth: int = 32
    maximum_literal_elements: int = 100_000
    maximum_variables: int = 128
    maximum_pairs: int = 512
    maximum_samples: int = 2_000_000
    maximum_evaluations: int = 2_000_000
    maximum_figures: int = 512
    maximum_output_rows: int = 2_000_000
    maximum_output_bytes: int = 200 * 1024 * 1024
    maximum_memory_estimate_bytes: int = 512 * 1024 * 1024
    maximum_wall_time_seconds: float = 3_600.0

    def __post_init__(self) -> None:
        """Require finite, positive resource limits and reject Boolean values."""

        real_fields = {
            "maximum_archive_compression_ratio",
            "maximum_wall_time_seconds",
        }
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name in real_fields:
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise TypeError(f"{item.name} must be a positive finite number")
                if not 0 < float(value) < float("inf"):
                    raise ValueError(f"{item.name} must be a positive finite number")
            elif isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{item.name} must be a positive integer")
            elif value <= 0:
                raise ValueError(f"{item.name} must be a positive integer")

    def require_at_most(self, actual: int, limit_name: str, operation: str) -> None:
        """Validate a nonnegative work estimate and reject it if it exceeds the named limit.

        Parameters
        ----------
        actual : int
            Exact nonnegative amount of planned work.
        limit_name : str
            Name of an integer field on this policy.
        operation : str
            Human-readable operation included in an actionable error.

        Raises
        ------
        ValueError
            If ``actual`` is not a nonnegative integer or ``limit_name`` is unknown.
        TypeError
            If the named limit is not an integer resource limit.
        OverflowError
            If ``actual`` exceeds the named limit.
        """

        if isinstance(actual, bool) or not isinstance(actual, int) or actual < 0:
            raise ValueError("actual must be a nonnegative integer")
        if limit_name not in {item.name for item in fields(self)}:
            raise ValueError(f"unknown resource limit {limit_name!r}")
        maximum = getattr(self, limit_name)
        if not isinstance(maximum, int):
            raise TypeError(f"{limit_name} is not an integer resource limit")
        if actual > maximum:
            raise OverflowError(
                f"{operation} requires {actual:,}; configured {limit_name} is {maximum:,}"
            )

    def estimate_allocation(
        self,
        *dimensions: int,
        item_size: int = 8,
        copies: int = 1,
        operation: str = "allocation",
    ) -> int:
        """Calculate the bytes required by a dense array and enforce the allocation limit.

        Multiply the dimensions, element size, and simultaneous copy count using integer
        arithmetic.

        Parameters
        ----------
        *dimensions : int
            Nonnegative dimensions multiplied into the element count.
        item_size : int, default=8
            Positive bytes per element.
        copies : int, default=1
            Positive count of simultaneously retained arrays.
        operation : str, default='allocation'
            Human-readable operation included in an actionable error.

        Returns
        -------
        int
            Exact Python-integer byte estimate when it fits the policy.

        Raises
        ------
        ValueError
            If a dimension is not a nonnegative integer, or size/copy counts are not positive.
        OverflowError
            If the estimate exceeds ``maximum_memory_estimate_bytes``.

        Notes
        -----
        Python integer products do not wrap at fixed-width integer bounds. The estimate
        counts only the arrays and simultaneous copies supplied by the calling operation.
        """

        for name, value, allow_zero in (
            *(("dimension", dimension, True) for dimension in dimensions),
            ("item_size", item_size, False),
            ("copies", copies, False),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < int(not allow_zero):
                qualifier = "nonnegative" if allow_zero else "positive"
                raise ValueError(f"{name} must be a {qualifier} integer")
        estimate = prod(dimensions) * item_size * copies
        self.require_at_most(estimate, "maximum_memory_estimate_bytes", operation)
        return estimate

    def as_mapping(self) -> Mapping[str, int | float]:
        """Return resource limits as a read-only mapping for logs and reports.

        The mapping contains dictionary-like pairs of field names and limits.

        Returns
        -------
        collections.abc.Mapping
            Stable field names and scalar limits.
        """

        return MappingProxyType(asdict(self))
