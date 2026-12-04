# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Keep stored design rows and their measured responses for Box X-Ray.

Stored observations replace sampling and model evaluation in a Box X-Ray session. Column names
bind each numeric column to its design variable or quantity of interest, so the records of the
domain can be reordered.

Each stored array keeps its elements in an immutable Python ``bytes`` object. NumPy refuses to
enable writes on such an array or on any view of it (``ValueError``). A read-only flag alone
gives no such guarantee: the owner of ordinary array memory can enable writes, edit, and disable
writes again. The immutable buffer lets the record compute one SHA-256 digest of its values at
construction and declare it for freshness checks, so a check does not hash the stored rows
again. A copy made by ``pickle`` or ``copy.deepcopy`` holds ordinary read-only arrays, so the
record hashes the arrays of such a copy again at each check. Changes through Python internals,
such as raw memory writes, are outside this contract.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array


@dataclass(frozen=True, slots=True, eq=False)
class XRaySampleData(ImmutableArrayRecord):
    """Stored design coordinates and measured responses, with one design per row.

    The record holds observations only: designs between the stored rows have no evaluated
    response. Its arrays are independent copies in immutable ``bytes`` buffers, so NumPy
    refuses to make them writable (``ValueError``).

    Parameters
    ----------
    design_samples : array-like, shape (n_rows, n_variables)
        Finite design coordinates, with at least one row and one variable.
    performance_measures : array-like, shape (n_rows, n_quantities)
        Measured quantities of interest, with at least one quantity. No NaN. Positive infinity
        marks a rejected response; negative infinity is an unbounded measure that satisfies
        its limits where they allow it.
    physical_measures : array-like, shape (n_rows, n_physical), optional, default=None
        Measured physical feasibility quantities, with the infinity rules of
        ``performance_measures``. ``None`` or zero columns mean no physical requirements.
    variable_names, quantity_names : tuple[str, ...], default=()
        Unique nonempty column names. Empty tuples bind the columns to the domain records in
        their order on first use.

    Raises
    ------
    ValueError
        If a matrix is empty or misaligned, a design coordinate is not finite, a measure is
        NaN, or the names are not unique and nonempty, one per column.
    """

    design_samples: FloatArray
    performance_measures: FloatArray
    physical_measures: FloatArray | None = None
    variable_names: tuple[str, ...] = ()
    quantity_names: tuple[str, ...] = ()
    _digest: str = field(
        default="", init=False, repr=False, compare=False, metadata={"immutable": "opaque"}
    )

    def __post_init__(self) -> None:
        """Validate the matrices, copy them into immutable buffers, and digest them.

        The digest is computed after the copy, so it describes the values that the record
        keeps for its lifetime.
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
        for name in ("design_samples", "performance_measures", "physical_measures"):
            array = getattr(self, name)
            if array is not None:
                object.__setattr__(self, name, _bytes_backed_copy(array))
        object.__setattr__(self, "_digest", self._array_digest())

    @property
    def number_rows(self) -> int:
        """Positive number of stored rows."""
        return len(self.design_samples)

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the stored observations for result freshness checks.

        :func:`designoptpy.core.configuration.capture_configuration` reads this declaration
        instead of the record fields, so a capture costs a few values, not a pass over every
        stored row.

        Returns
        -------
        tuple[Mapping[str, object], bool]
            ``(inputs, complete)``. ``inputs`` holds the row count, the column count of each
            matrix, the column names, and the SHA-256 digest of the stored arrays (see the
            module docstring). ``complete`` is True for this exact class; a subclass must
            declare its added inputs to claim completeness.
        """
        arrays = (self.design_samples, self.performance_measures, self.physical_measures)
        immutable = all(array is None or _has_immutable_buffer(array) for array in arrays)
        return {
            "number_rows": self.number_rows,
            "design_columns": self.design_samples.shape[1],
            "performance_columns": self.performance_measures.shape[1],
            "physical_columns": (
                0 if self.physical_measures is None else self.physical_measures.shape[1]
            ),
            "variable_names": self.variable_names,
            "quantity_names": self.quantity_names,
            "sha256": self._digest if immutable else self._array_digest(),
        }, type(self) is XRaySampleData

    def _array_digest(self) -> str:
        """Return the SHA-256 digest of the shapes and exact bits of the stored matrices.

        Returns
        -------
        str
            Hexadecimal digest. Each matrix contributes its row and column counts as two
            64-bit integers and then its float64 elements in row-major order. A missing
            physical matrix contributes a separate marker, so it differs from every matrix.
        """
        digest = hashlib.sha256()
        for array in (self.design_samples, self.performance_measures, self.physical_measures):
            if array is None:
                digest.update(b"none")
                continue
            digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
            digest.update(np.ascontiguousarray(array, dtype="<f8").data)
        return digest.hexdigest()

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
            This record itself when its names already have the requested order; the record
            cannot change, so sharing it saves a copy and a validation scan. Otherwise a new
            record with the columns reordered. The rows keep their order, and the physical
            measures stay aligned.

        Raises
        ------
        ValueError
            If a name is unknown, missing, or repeated.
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


def _bytes_backed_copy(array: FloatArray) -> FloatArray:
    """Return a copy of ``array`` whose elements live in an immutable ``bytes`` object.

    The copy has the same shape and the exact same bits, in row-major order. The module
    docstring explains why.
    """
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


def _has_immutable_buffer(array: FloatArray) -> bool:
    """Return True when the last owner in the base chain of ``array`` is a ``bytes`` object.

    This holds for the arrays of :func:`_bytes_backed_copy`, and not for an array that owns its
    memory, such as a copy restored by ``pickle``.
    """
    owner: object = array
    while isinstance(owner, np.ndarray):
        owner = owner.base
    return isinstance(owner, bytes)


def _column_names(names: Sequence[str], width: int, *, required: bool = False) -> tuple[str, ...]:
    """Return ``width`` unique nonempty column names as a tuple, or ``()`` for omitted names.

    ``required`` rejects omitted names.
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
