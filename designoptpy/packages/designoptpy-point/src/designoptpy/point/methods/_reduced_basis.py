# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Dense basic columns and tangent coordinates for equality-constrained steps.

The columns B of J that form a nonsingular square matrix are basic.
The remaining movable columns N are independent coordinates. Each column
of Z changes one independent variable by a unit and changes the basic
variables by the amount needed to keep J @ Z zero. Fixed variables stay still.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr

from designoptpy.core.arrays import BoolArray, FloatArray, IntArray


@dataclass(frozen=True, slots=True, eq=False)
class ReducedBasis:
    """A row-scaled Jacobian and its partition into movable columns."""

    basic: IntArray
    independent: IntArray
    scaled: FloatArray
    scale: FloatArray

    def solve(self, rhs: FloatArray) -> FloatArray:
        """Solve J[:, basic] @ x = rhs for one unscaled residual vector."""
        return np.linalg.solve(self.scaled[:, self.basic], rhs / self.scale)

    @property
    def tangent(self) -> FloatArray:
        """Return Z with one tangent column per independent coordinate."""
        z = np.zeros((self.scaled.shape[1], self.independent.size))
        z[self.independent, np.arange(self.independent.size)] = 1.0
        if self.basic.size and self.independent.size:
            z[self.basic] = np.linalg.solve(
                self.scaled[:, self.basic], -self.scaled[:, self.independent]
            )
        return z


def select_basis(
    jacobian: FloatArray, available: BoolArray, *, preferred: BoolArray | None = None
) -> ReducedBasis:
    """Choose independent basic columns by column-pivoted QR factorization.

    Parameters
    ----------
    jacobian : FloatArray
        Equality Jacobian J of shape (m, n).
    available : BoolArray
        Length n. False excludes the coordinate from all motion.
    preferred : BoolArray | None
        Length n. Prefer these basic columns when they give a stable solve.
        None gives each available column equal priority.

    Returns
    -------
    ReducedBasis
        Basic and independent indices in original column order.

    Raises
    ------
    numpy.linalg.LinAlgError
        No numerically independent set of m columns was found.
    """
    m = jacobian.shape[0]
    columns = np.flatnonzero(available)
    if not m:
        return ReducedBasis(columns[:0], columns, jacobian, np.empty(0))
    scale = np.max(np.abs(jacobian[:, columns]), axis=1, initial=0.0)
    if columns.size < m or np.any(scale == 0) or not np.all(np.isfinite(scale)):
        raise np.linalg.LinAlgError("No full row rank basis on the movable coordinates.")
    # A fixed column can dwarf every movable coefficient. Exclude it before scaling.
    scaled = np.zeros_like(jacobian, dtype=float)
    scaled[:, columns] = jacobian[:, columns] / scale[:, None]
    # Select from the preferred columns alone first. Even a small weight can let
    # a large column at a bound displace an interior column and block all motion.
    threshold = np.sqrt(np.finfo(float).eps)
    priority = columns if preferred is None else np.flatnonzero(available & preferred)
    for mode in ("preferred", "weighted", "all"):
        if mode != "all" and priority.size in (0, columns.size):
            continue
        pool = priority if mode == "preferred" else columns
        if pool.size < m:
            continue
        candidates = scaled[:, pool]
        if mode == "weighted" and preferred is not None:
            # Complete a partial basis before trying unrestricted pivoting.
            candidates *= np.where(preferred[pool], 1.0, threshold)
        _, _, pivots = qr(candidates, mode="economic", pivoting=True)
        basic = np.sort(pool[pivots[:m]])
        # Test the unweighted basis and keep all movable columns in the tangent.
        singular = np.linalg.svd(scaled[:, basic], compute_uv=False)
        if np.all(np.isfinite(singular)) and singular[-1] > threshold * singular[0]:
            independent = available.copy()
            independent[basic] = False
            return ReducedBasis(basic, np.flatnonzero(independent), scaled, scale)
    raise np.linalg.LinAlgError("The chosen basis is numerically singular.")
