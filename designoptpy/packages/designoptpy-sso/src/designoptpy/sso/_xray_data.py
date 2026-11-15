# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Keep named, immutable design rows and their direct X-Ray responses.

Stored responses replace sampling and model evaluation. Names bind each numeric column to
its variable or quantity when configuration records are reordered.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array


@dataclass(frozen=True, slots=True, eq=False)
class XRaySampleData(ImmutableArrayRecord):
    """Store design coordinates and direct measures, with one design per row.

    Parameters
    ----------
    design_samples : array-like, shape (n_rows, n_variables)
        Finite design coordinates. At least one row and one variable are required.
    performance_measures : array-like, shape (n_rows, n_quantities)
        Direct quantities of interest. At least one quantity is required.
    physical_measures : array-like, shape (n_rows, n_physical), optional
        Direct physical feasibility measures. ``None`` means no physical requirements.
    variable_names, quantity_names : tuple[str, ...]
        Unique column names. Empty names bind to domain records on first use.

    Notes
    -----
    All measures exclude NaN. Positive infinity explicitly marks a rejected response;
    negative infinity remains an unbounded satisfying measure where its limits allow it.
    Arrays are independent read-only copies. This record states observations only; rows
    between stored designs have no evaluated response.
    """

    design_samples: FloatArray
    performance_measures: FloatArray
    physical_measures: FloatArray | None = None
    variable_names: tuple[str, ...] = ()
    quantity_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate aligned numeric matrices, then copy their immutable values.

        No call-time inputs or return value. Invalid row counts, names, or NaN measures
        raise ``ValueError`` before any configuration can retain these observations.
        """
        designs = as_float_array(self.design_samples, name="design_samples")
        performance = as_float_array(self.performance_measures, name="performance_measures")
        if designs.ndim != 2 or 0 in designs.shape or not np.all(np.isfinite(designs)):
            raise ValueError("design_samples must be a nonempty finite two-dimensional matrix")
        if performance.ndim != 2 or performance.shape[0] != len(designs):
            raise ValueError("performance_measures must have one matrix row per stored design")
        if performance.shape[1] == 0:
            raise ValueError("performance_measures must contain at least one quantity")
        physical = self.physical_measures
        if physical is not None:
            physical = as_float_array(physical, name="physical_measures")
            if physical.ndim != 2 or physical.shape[0] != len(designs):
                raise ValueError("physical_measures must have one matrix row per stored design")
            if physical.shape[1] == 0:
                physical = None
        missing = np.any(np.isnan(performance), axis=1)
        if physical is not None:
            missing |= np.any(np.isnan(physical), axis=1)
        if np.any(missing):
            first = int(np.flatnonzero(missing)[0])
            raise ValueError(
                f"stored measures must not contain NaN: {np.count_nonzero(missing)} rows; "
                f"first row index {first}. Remove these rows, or use +Inf for rejected rows"
            )
        object.__setattr__(self, "design_samples", designs)
        object.__setattr__(self, "performance_measures", performance)
        object.__setattr__(self, "physical_measures", physical)
        object.__setattr__(
            self, "variable_names", _column_names(self.variable_names, designs.shape[1])
        )
        object.__setattr__(
            self, "quantity_names", _column_names(self.quantity_names, performance.shape[1])
        )
        ImmutableArrayRecord.__post_init__(self)

    @property
    def number_rows(self) -> int:
        """Return the positive number of stored rows; no inputs are required."""
        return len(self.design_samples)

    def aligned(
        self, variable_names: Sequence[str], quantity_names: Sequence[str]
    ) -> XRaySampleData:
        """Return rows in the requested named variable and quantity order.

        Parameters
        ----------
        variable_names, quantity_names : Sequence[str]
            Requested column order. Both sequences must name exactly the stored columns.
            Initially unnamed columns bind in their existing order.

        Returns
        -------
        XRaySampleData
            This record itself when its names already have the requested order. Otherwise a
            new record with the columns reordered. Numeric rows keep their order, and the
            physical measures stay aligned.

        Raises
        ------
        ValueError
            If a name is unknown, missing, or repeated.

        Notes
        -----
        The record is frozen and its arrays are independent read-only copies, so an aligned
        caller can share this record. Sharing removes one copy and one validation scan of
        every stored array for each domain snapshot and projection request.
        """
        variables = _column_names(variable_names, self.design_samples.shape[1], required=True)
        quantities = _column_names(
            quantity_names, self.performance_measures.shape[1], required=True
        )
        source_variables = self.variable_names or variables
        source_quantities = self.quantity_names or quantities
        if set(source_variables) != set(variables) or set(source_quantities) != set(quantities):
            raise ValueError(
                "stored column names must match the design-variable and quantity records"
            )
        if self.variable_names == variables and self.quantity_names == quantities:
            return self
        return XRaySampleData(
            self.design_samples[:, [source_variables.index(name) for name in variables]],
            self.performance_measures[:, [source_quantities.index(name) for name in quantities]],
            self.physical_measures,
            variables,
            quantities,
        )


def _column_names(names: Sequence[str], width: int, *, required: bool = False) -> tuple[str, ...]:
    """Validate unique nonempty names for ``width`` columns, or allow initial omission.

    The function returns an immutable tuple. ``required`` rejects omitted names during
    alignment.
    """
    normalized = tuple(names)
    if not normalized and not required:
        return ()
    if (
        len(normalized) != width
        or any(not isinstance(name, str) or not name.strip() for name in normalized)
        or len(set(normalized)) != len(normalized)
    ):
        raise ValueError(f"column names must contain {width} unique nonempty names")
    return normalized
