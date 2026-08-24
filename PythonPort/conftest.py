"""Shared pytest fixtures for the DesignOpt workspace test suite.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import os
from collections.abc import Callable

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest


@pytest.fixture
def seeded_rng() -> Callable[[int], np.random.Generator]:
    """Return a factory producing a fresh, seeded NumPy ``Generator``.

    Returns
    -------
    callable
        Function mapping an integer seed to a new ``numpy.random.Generator``,
        letting a test request several independently seeded generators without
        repeating ``numpy.random.default_rng`` boilerplate.
    """

    return np.random.default_rng
