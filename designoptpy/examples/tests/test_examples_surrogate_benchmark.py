# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the surrogate benchmark study, its holdout error records, and its figures.

The stream test checks the documented seed hash with hand-computed seeds.
"""

from __future__ import annotations

import numpy as np
import pytest

from examples.simple_examples.benchmark_streams import rng_stream_identity


@pytest.mark.parametrize(
    ("random_seed", "key", "run", "purpose", "expected"),
    [
        (0, "a", 1, "b", 1528860142),
        (0, "ab", 1, "c", 1343528512),
        (0, "a", 1, "bc", 150054036),
        (13, "Booth", 1, "holdout", 3924246221),
        (13, "Booth", 1, "initialization", 2502547128),
        (13, "Booth", 2, "holdout", 2127294862),
    ],
)
def test_stream_seed_follows_the_documented_hash(
    random_seed: int, key: str, run: int, purpose: str, expected: int
) -> None:
    """Each resolved seed equals the hand-computed polynomial hash of its input text.

    Parameters
    ----------
    random_seed : int
        Study seed, the start value of the hash.
    key, purpose : str
        Benchmark key and stream purpose.
    run : int
        One-based run number.
    expected : int
        Hand-computed seed of ``f"{len(key)}:{key}:{run}:{len(purpose)}:{purpose}"``.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The hash updates ``seed = (31 * seed + ord(c)) % 2**32`` per character. For the first
    row, the text ``"1:a:1:1:b"`` gives the intermediate values 49, 1577, 48984, 1518562,
    47075471, 1459339659, 2289856518, 2266075380, and 1528860142. Rows two and three hold the
    same characters ``a``, ``b``, ``c`` split in two ways; the lengths make the texts and the
    seeds differ. The returned generator must be ``numpy.random.default_rng(seed)``. A seed at
    ``2**32`` and a run of zero lie outside the domain.

    Regression: a changed hash, swapped fields, or an ambiguous concatenation.
    """
    generator, identity = rng_stream_identity(random_seed, key, run, purpose)
    assert identity.seed == expected
    assert (identity.benchmark_key, identity.run, identity.purpose) == (key, run, purpose)
    assert generator.random() == np.random.default_rng(expected).random()
    with pytest.raises(ValueError, match="random_seed"):
        rng_stream_identity(2**32, key, run, purpose)
    with pytest.raises(ValueError, match="run"):
        rng_stream_identity(random_seed, key, 0, purpose)
