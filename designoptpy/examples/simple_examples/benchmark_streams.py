# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Derive one independent random stream per benchmark, run, and purpose of a study.

A benchmark study draws random numbers for several purposes: initial designs, a holdout set,
and the work of each method. :func:`rng_stream_identity` returns a new random generator for one
purpose of one benchmark and one run, together with the record that names these inputs and the
resolved seed. A random stream is the sequence of numbers that one generator draws. The record
is the random stream identity: it says which inputs produced the stream, so a saved result can
name the stream of each array.

The surrogate study (``benchmarking_surrogate.py``) and the compensation study
(``benchmarking_solution_compensation_spaces.py``) use these streams. Two consequences follow:

- Each purpose has its own stream. The holdout designs therefore never repeat the training
  designs, and the draws of one method do not change the draws of another method.
- The selection order of the benchmarks does not enter the seed. A reordered or extended
  benchmark selection keeps the stream of each benchmark, so the results of a benchmark do not
  depend on the other benchmarks of the study.

The seed is a polynomial string hash. The function writes the inputs as the text
``"<len(key)>:<key>:<run>:<len(purpose)>:<purpose>"`` with decimal integers. It starts at the
study seed and updates ``seed = (31 * seed + ord(c)) mod 2**32`` for each character ``c``. The
two lengths separate neighbouring inputs: the key ``"ab"`` with the purpose ``"c"`` gives the
text ``"2:ab:1:1:c"``, and the key ``"a"`` with the purpose ``"bc"`` gives ``"1:a:1:2:bc"``.
Without the lengths, both pairs would give one text and one stream.

Limit: the hash maps many texts to the 2**32 seeds, so two different inputs can give the same
seed. This event is a hash collision. For the few streams of one study, it is unlikely, but it
is not excluded.

The module has no script block. Import it, for example::

    from examples.simple_examples.benchmark_streams import rng_stream_identity

    generator, identity = rng_stream_identity(13, "Booth", 1, "holdout")
    identity.seed  # 3924246221
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designoptpy.core.validation import validate_integer

# Seeds of the derived streams are integers in [0, 2**32).
_SEED_MODULUS = 2**32


@dataclass(frozen=True, slots=True)
class RngStreamIdentity:
    """Name the inputs of one derived random stream and its resolved seed.

    Attributes
    ----------
    benchmark_key : str
        Benchmark key of the stream, for example ``"Booth"``.
    run : int
        One-based run (repetition) number.
    purpose : str
        Purpose of the stream, for example ``"initialization"``, ``"holdout"``, or a method
        name.
    seed : int
        Resolved seed in ``[0, 2**32)``. ``numpy.random.default_rng(seed)`` gives the stream.

    Notes
    -----
    The record holds no generator name: every derived stream uses NumPy's default bit
    generator (PCG64), so that name would be the same in every record.
    """

    benchmark_key: str
    run: int
    purpose: str
    seed: int


def rng_stream_identity(
    random_seed: int, benchmark_key: str, run: int, purpose: str
) -> tuple[np.random.Generator, RngStreamIdentity]:
    """Return a new generator for one benchmark, run, and purpose, and its identity record.

    Parameters
    ----------
    random_seed : int
        Study seed, an integer in ``[0, 2**32)``. It is the start value of the hash.
    benchmark_key : str
        Benchmark key. Any text is accepted; the hash uses its code points.
    run : int
        One-based run number, a positive integer.
    purpose : str
        Nonempty purpose text, for example ``"holdout"``.

    Returns
    -------
    generator : numpy.random.Generator
        New generator ``numpy.random.default_rng(identity.seed)``. This is NumPy's default bit
        generator (PCG64). No other generator shares its state.
    identity : RngStreamIdentity
        The inputs and the resolved seed in ``[0, 2**32)``.

    Raises
    ------
    TypeError
        If ``random_seed`` or ``run`` is not an integer (a Boolean is not an integer), or if
        ``benchmark_key`` or ``purpose`` is not a ``str``.
    ValueError
        If ``random_seed`` is negative or at least ``2**32``, if ``run`` is below 1, or if
        ``purpose`` is empty.

    Notes
    -----
    The seed is the polynomial hash of the module docstring: start at ``random_seed`` and,
    for each character ``c`` of ``f"{len(benchmark_key)}:{benchmark_key}:{run}:"
    f"{len(purpose)}:{purpose}"``, set ``seed = (31 * seed + ord(c)) % 2**32``. The arithmetic
    is exact integer arithmetic. Equal inputs always give equal seeds, also in another
    process. Different inputs can collide on one seed; the module docstring states this limit.
    """
    seed = validate_integer(random_seed, "random_seed", minimum=0)
    if seed >= _SEED_MODULUS:
        raise ValueError(f"random_seed must be below 2**32; received {seed}")
    run = validate_integer(run, "run", minimum=1)
    if not isinstance(benchmark_key, str):
        raise TypeError(f"benchmark_key must be a str; received {type(benchmark_key).__name__}")
    if not isinstance(purpose, str):
        raise TypeError(f"purpose must be a str; received {type(purpose).__name__}")
    if not purpose:
        raise ValueError("purpose must be a nonempty str")
    # The lengths separate neighbouring inputs, so ("ab", "c") and ("a", "bc") differ.
    text = f"{len(benchmark_key)}:{benchmark_key}:{run}:{len(purpose)}:{purpose}"
    for character in text:
        seed = (31 * seed + ord(character)) % _SEED_MODULUS
    identity = RngStreamIdentity(benchmark_key=benchmark_key, run=run, purpose=purpose, seed=seed)
    return np.random.default_rng(seed), identity
