# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Integer poll bases for mesh adaptive direct search (MADS) in :mod:`pattern_search`."""

from __future__ import annotations

from math import sqrt

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.core.geometry import Box
from designoptpy.core.sampling import halton_sample


class _MadsDirections:
    """Keep the per-level random directions or the Halton sequence indices for one run."""

    def __init__(self, dimension: int, poll: str, rng: Generator) -> None:
        self.dimension = dimension
        self.rng = rng
        self.anchors: dict[int, IntArray] = {}
        self.finest = 0
        self.largest_index = 0
        self.unit_box: Box | None = None
        if poll == "orthomads":
            self.unit_box = Box(np.zeros(dimension), np.ones(dimension))
            # Halton row one contains the reciprocals of the prime bases.
            first = halton_sample(self.unit_box, 1, start_index=1)
            self.start = round(1.0 / float(first[0, -1]))

    def directions(self, level: int) -> IntArray:
        """Return a positive spanning set, one direction per row in free coordinates."""
        radius = 1 << abs(level)
        if self.unit_box is None:
            basis = self._lower_triangular(level, radius)
        else:
            # Reserve consecutive Halton elements for the finest frames, including revisits.
            if level >= self.finest:
                self.finest = level
                index = self.start + level
            else:
                index = self.largest_index + 1
            self.largest_index = max(self.largest_index, index)
            row = halton_sample(self.unit_box, 1, start_index=index)[0]
            q = _adjusted_halton(2.0 * row - 1.0, radius)
            # Multiplication by qᵀq turns the Householder reflection into an integer basis.
            basis = (q @ q) * np.eye(self.dimension, dtype=np.int64) - 2 * np.outer(q, q)
        return np.vstack((basis.T, -basis.T))

    def _lower_triangular(self, level: int, radius: int) -> IntArray:
        """Complete the saved random column with a permuted triangular basis."""
        n = self.dimension
        if level not in self.anchors:
            anchor = self.rng.integers(1 - radius, radius, size=n, dtype=np.int64)
            anchor[self.rng.integers(n)] = self.rng.choice([-radius, radius])
            self.anchors[level] = anchor
        anchor = self.anchors[level]
        # The anchor alone has a nonzero entry in its pivot row. The remaining
        # columns are independent because the triangular diagonal has no zero.
        rows = self.rng.permutation(np.flatnonzero(np.abs(anchor) < radius))
        lower = self.rng.integers(1 - radius, radius, size=(n - 1, n - 1), dtype=np.int64)
        np.fill_diagonal(lower, self.rng.choice([-radius, radius], size=n - 1))
        basis = np.zeros((n, n), dtype=np.int64)
        basis[rows, :-1] = np.tril(lower)
        basis[:, -1] = anchor
        return basis[:, self.rng.permutation(n)]


def _adjusted_halton(direction: FloatArray, radius: int) -> IntArray:
    """Maximize the rounded ray's squared length without exceeding the frame radius."""
    unit = np.abs(direction) / np.linalg.norm(direction)
    # Rounding n coordinates changes length by at most sqrt(n)/2. Start inside
    # the sphere and advance only to scales at which a component rounds up.
    scale = max(0.0, sqrt(radius) - sqrt(direction.size) / 2)
    q = np.floor(scale * unit + 0.5).astype(np.int64)
    squared_length = int(q @ q)
    while True:
        with np.errstate(divide="ignore"):
            index = int(np.argmin((q + 0.5) / unit))
        increase = 2 * int(q[index]) + 1
        if squared_length + increase > radius:
            break
        q[index] += 1
        squared_length += increase
    q[direction < 0] *= -1
    return q
