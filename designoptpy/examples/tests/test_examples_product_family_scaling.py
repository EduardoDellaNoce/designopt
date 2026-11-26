# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the random commonality-pattern labels and the product-family scaling study.

The labels check smaller patterns first, so a failed pattern rejects every pattern that contains
it. Probability 0 leaves only the singleton patterns valid, and probability 1 accepts every
pattern. The study counts follow the Bell numbers, and its limits skip the large families. Its
results file keeps a generator start state that replays the stream.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import ArrayLike

from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from designoptpy.sso.family import all_commonality_patterns, restricted_assignment_schemes
from examples.research_studies.product_family_scaling import (
    plot_assignment_scaling,
    random_valid_commonality_patterns,
    run,
)


@pytest.mark.parametrize(
    ("probability", "skip", "valid", "drawn", "pruned", "schemes"),
    [
        (0.0, True, [0, 0, 0, 0, 1, 1, 1], [0, 1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0], 1),
        (0.0, False, [0, 0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], 1),
        (1.0, True, [1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], 5),
        (1.0, False, [1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], 5),
    ],
)
def test_random_pattern_validity_at_probabilities_zero_and_one(
    probability: float,
    skip: bool,
    valid: list[int],
    drawn: list[int],
    pruned: list[int],
    schemes: int,
) -> None:
    """Label the seven patterns of three variants with the probabilities 0 and 1.

    Parameters
    ----------
    probability : float
        Acceptance probability of one draw.
    skip : bool
        Value of ``skip_failed_supersets``.
    valid, drawn, pruned : list of int
        Expected flags of the rows ``[[1,1,1],[0,1,1],[1,0,1],[1,1,0],[0,0,1],[0,1,0],[1,0,0]]``.
    schemes : int
        Expected number of restricted assignment schemes of the valid rows.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The cases are the reference vector ``G275-extreme-probabilities.json``. With probability 0
    every pair fails, so the triple contains a failed pair: it is pruned with ``skip`` and
    drawn (and rejected) without it. Only the three singletons stay valid, and the only scheme
    is ``(0, 1, 2)``, each variant alone. With probability 1 nothing fails, so every pattern is
    valid and every partition of three variants is allowed: ``B(3) = 5`` schemes.

    Regression: a wrong processing order, a draw for a singleton, a missing prune, or the test
    ``u <= p`` with draws in ``[0, 1)``, which would accept a draw of exactly 0.0 at
    probability 0.
    """
    patterns = all_commonality_patterns(3)
    labels = random_valid_commonality_patterns(
        patterns, probability, skip_failed_supersets=skip, rng=0
    )
    np.testing.assert_array_equal(labels.valid, np.array(valid, dtype=bool))
    np.testing.assert_array_equal(labels.drawn, np.array(drawn, dtype=bool))
    np.testing.assert_array_equal(labels.pruned, np.array(pruned, dtype=bool))
    assert labels.number_of_draws == sum(drawn)
    assert len(restricted_assignment_schemes(patterns[labels.valid]).schemes) == schemes


def test_random_pattern_validity_never_accepts_a_superset_of_a_failed_pattern() -> None:
    """Check the pruning invariants on the 31 patterns of five variants for ten seeds.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A failed pattern is a drawn pattern that is not valid. With pruning, no valid pattern
    contains a failed one, and each pruned pattern is invalid and contains a failed one.
    Patterns with at most one variant are always valid. Without pruning, every multi-variant
    pattern is drawn and none is pruned. The same seed repeats the labels.

    Regression: a superset accepted after a failed subgroup, or labels that do not repeat for a
    seed.
    """
    patterns = all_commonality_patterns(5)
    singletons = patterns.sum(axis=1) <= 1
    for seed in range(10):
        labels = random_valid_commonality_patterns(patterns, 0.5, rng=seed)
        failed = patterns[labels.drawn & ~labels.valid]

        def contains_failed(row: np.ndarray, failed: np.ndarray = failed) -> bool:
            """Return whether ``row`` contains one of the failed patterns.

            Parameters
            ----------
            row : numpy.ndarray
                Boolean pattern.
            failed : numpy.ndarray
                Failed patterns of the labeling, one per row.

            Returns
            -------
            bool
                True when some failed pattern is a subset of ``row``.
            """
            return bool(failed.size and np.any(np.all(failed <= row, axis=1)))

        assert not any(contains_failed(row) for row in patterns[labels.valid])
        assert not np.any(labels.pruned & labels.valid)
        assert all(contains_failed(row) for row in patterns[labels.pruned])
        assert not np.any(labels.pruned & labels.drawn)
        assert np.all(labels.valid[singletons])
        repeated = random_valid_commonality_patterns(patterns, 0.5, rng=seed)
        np.testing.assert_array_equal(repeated.valid, labels.valid)
        np.testing.assert_array_equal(repeated.drawn, labels.drawn)
        independent = random_valid_commonality_patterns(
            patterns, 0.5, skip_failed_supersets=False, rng=seed
        )
        assert not np.any(independent.pruned)
        np.testing.assert_array_equal(independent.drawn, ~singletons)


@pytest.mark.parametrize(
    ("patterns", "probability", "keywords", "error"),
    [
        (all_commonality_patterns(2), -0.1, {}, ValueError),
        (all_commonality_patterns(2), 1.5, {}, ValueError),
        (all_commonality_patterns(2), float("nan"), {}, ValueError),
        (all_commonality_patterns(2), True, {}, TypeError),
        (np.zeros((2, 2, 2)), 0.5, {}, ValueError),
        ([[0, 2]], 0.5, {}, ValueError),
        (all_commonality_patterns(2), 0.5, {"skip_failed_supersets": "yes"}, TypeError),
    ],
)
def test_random_pattern_validity_rejects_invalid_inputs(
    patterns: ArrayLike,
    probability: float,
    keywords: dict[str, str],
    error: type[Exception],
) -> None:
    """Reject a probability outside ``[0, 1]``, a non-binary matrix, and a non-Boolean switch.

    Parameters
    ----------
    patterns : ArrayLike
        Pattern input of the case.
    probability : float
        Probability input of the case.
    keywords : dict
        Extra keyword of the case.
    error : type
        Expected exception type.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A Boolean is not a probability, so ``True`` raises ``TypeError``. A three-dimensional array
    and the entry 2 are not patterns.

    Regression: a silent probability outside ``[0, 1]`` or a non-binary pattern.
    """
    with pytest.raises(error):
        random_valid_commonality_patterns(patterns, probability, **keywords)  # type: ignore[arg-type]


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_scaling_counts_follow_bell_numbers_and_the_limits(probability: float) -> None:
    """Count the schemes of families with 1 to 9 variants at the probabilities 0 and 1.

    Parameters
    ----------
    probability : float
        Validity probability of the study.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The cases are the reference vector ``G274-scaling-counts.json``. ``B(9) = 21147`` is above
    the default assignment limit 5000, so only ``n = 9`` is skipped; ``2**9 - 1 = 511`` patterns
    stay below the pattern limit. Probability 1 accepts every pattern, so every partition is
    allowed and the restricted count is ``B(n)``. Probability 0 leaves the ``n`` singletons, so
    the only scheme is each variant alone.

    Regression: a wrong Bell table, a wrong byte estimate, a wrong skip rule, or a restricted
    count that ignores the labels.
    """
    result = run(
        maximum_variants=9,
        n_runs=2,
        validity_probability=probability,
        results_folder=None,
        show_figures=False,
    )
    bell = (1, 2, 5, 15, 52, 203, 877, 4140, 21147)
    assert result.bell_counts == bell
    assert result.estimated_assignment_bytes == (
        8,
        32,
        120,
        480,
        2080,
        9744,
        49112,
        264960,
        1522584,
    )
    assert result.pattern_counts == (1, 3, 7, 15, 31, 63, 127, 255, 511)
    np.testing.assert_array_equal(result.exceeds_assignment_limit, [False] * 8 + [True])
    np.testing.assert_array_equal(result.exceeds_pattern_limit, [False] * 9)
    assert result.restricted_counts[8] is None
    assert result.accepted_pattern_counts[8] is None
    for n in range(1, 9):
        if probability == 1.0:
            assert result.restricted_counts[n - 1] == (bell[n - 1],) * 2
            assert result.accepted_pattern_counts[n - 1] == (2**n - 1,) * 2
        else:
            assert result.restricted_counts[n - 1] == (1, 1)
            assert result.accepted_pattern_counts[n - 1] == (n, n)
    assert np.isnan(result.mean_restricted_counts[8])


def test_scaling_run_folder_holds_the_figure_and_a_complete_results_file(tmp_path: Path) -> None:
    """Save a short study and read back its results file; draw its figure from the record.

    Parameters
    ----------
    tmp_path : Path
        Empty pytest folder that receives the run folder.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The last write of ``Results.json`` has ``complete`` true. The figure lines plot the Bell
    counts and the mean restricted counts of the record.

    Regression: a missing file, an incomplete final ``Results.json``, or a figure that plots
    other data.
    """
    result = run(maximum_variants=4, results_folder=tmp_path, show_figures=False)
    assert result.run_folder is not None
    names = {path.name for path in result.run_folder.iterdir()}
    assert {"Console Output.txt", "assignment_scaling.png", RUN_RESULTS_FILE} <= names
    document = read_run_results(result.run_folder / RUN_RESULTS_FILE)
    results = document["results"]
    assert isinstance(results, dict)
    assert results["complete"] is True
    assert results["bell_counts"] == [1, 2, 5, 15]
    assert document["run_name"] == "product_family_scaling"

    figure = plot_assignment_scaling(result)
    lines = {line.get_gid(): line for line in figure.axes[0].get_lines()}
    np.testing.assert_array_equal(lines["bell"].get_ydata(), [1.0, 2.0, 5.0, 15.0])
    np.testing.assert_array_equal(lines["restricted"].get_ydata(), result.mean_restricted_counts)
    import matplotlib.pyplot as plt

    plt.close(figure)


@pytest.mark.parametrize(
    "bit_generator",
    [np.random.PCG64, np.random.MT19937, np.random.Philox, np.random.SFC64],
)
def test_scaling_results_file_replays_the_generator_start_state(
    tmp_path: Path, bit_generator: type[np.random.BitGenerator]
) -> None:
    """Save a study with a supplied generator and replay its stream from ``Results.json``.

    Parameters
    ----------
    tmp_path : Path
        Empty pytest folder that receives the run folder.
    bit_generator : type of numpy.random.BitGenerator
        Bit generator of the supplied ``numpy.random.Generator``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The states of MT19937, Philox, and SFC64 hold NumPy integer arrays, and the state of PCG64
    holds 128-bit integers. A generator restored from the saved text draws the same numbers as a
    new generator with the same seed. Three variants make the study draw, so the file must hold
    the start state, not the state after the draws.

    Regression: a ``TypeError`` at the first checkpoint for a state with arrays, or a saved
    state that does not replay the generator.
    """
    result = run(
        maximum_variants=3,
        rng=np.random.Generator(bit_generator(7)),
        results_folder=tmp_path,
        show_figures=False,
    )
    assert result.run_folder is not None
    results = read_run_results(result.run_folder / RUN_RESULTS_FILE)["results"]
    assert isinstance(results, dict)
    text = results["initial_rng_state"]
    assert isinstance(text, str)
    restored = np.random.Generator(bit_generator(0))
    restored.bit_generator.state = json.loads(text)
    expected = np.random.Generator(bit_generator(7))
    np.testing.assert_array_equal(restored.random(8), expected.random(8))
    np.testing.assert_array_equal(
        restored.integers(0, 2**32, 8, dtype=np.uint32),
        expected.integers(0, 2**32, 8, dtype=np.uint32),
    )


@pytest.mark.parametrize(
    "keywords",
    [
        {"maximum_variants": 0},
        {"n_runs": True},
        {"validity_probability": 1.5},
        {"maximum_assignments": 2.0},
        {"rng": -1},
        {"show_figures": "yes"},
    ],
)
def test_scaling_rejects_invalid_settings_before_the_run_folder(
    tmp_path: Path, keywords: dict[str, object]
) -> None:
    """Reject each invalid setting before the run folder exists.

    Parameters
    ----------
    tmp_path : Path
        Empty pytest folder given as the results folder.
    keywords : dict
        One invalid keyword of :func:`run`.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A Boolean and a float are not counts, and a negative seed is outside the seed domain.

    Regression: invalid input that creates a run folder.
    """
    with pytest.raises((TypeError, ValueError)):
        run(results_folder=tmp_path, show_figures=False, **keywords)  # type: ignore[arg-type]
    assert not any(tmp_path.iterdir())
