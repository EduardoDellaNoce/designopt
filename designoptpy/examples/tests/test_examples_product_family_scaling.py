# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the random commonality-pattern labels and the product-family scaling study."""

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


# The cases are G275-extreme-probabilities.json, with flags for the rows
# [[1,1,1],[0,1,1],[1,0,1],[1,1,0],[0,0,1],[0,1,0],[1,0,0]]. With probability 0 every pair fails,
# so the triple is pruned with skip and drawn (and rejected) without it. Only the singletons stay
# valid, so the only scheme is (0, 1, 2). With probability 1, every partition is allowed:
# B(3) = 5 schemes. A draw of exactly 0.0 must not pass at probability 0, so the test is u < p.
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
    """Probability 0 keeps only singletons and probability 1 accepts every pattern, with pruning."""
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
    """No superset of a failed pattern is accepted, and a seed repeats the labels."""
    patterns = all_commonality_patterns(5)
    singletons = patterns.sum(axis=1) <= 1
    for seed in range(10):
        labels = random_valid_commonality_patterns(patterns, 0.5, rng=seed)
        # A failed pattern is a drawn pattern that is not valid.
        failed = patterns[labels.drawn & ~labels.valid]

        def contains_failed(row: np.ndarray, failed: np.ndarray = failed) -> bool:
            """Return whether ``row`` contains one of the ``failed`` patterns."""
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


# A Boolean is not a probability, so True raises TypeError.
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
    """Reject a probability outside ``[0, 1]``, a non-binary matrix, and a non-Boolean switch."""
    with pytest.raises(error):
        random_valid_commonality_patterns(patterns, probability, **keywords)  # type: ignore[arg-type]


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_scaling_counts_follow_bell_numbers_and_the_limits(probability: float) -> None:
    """The scheme counts follow the Bell numbers and the labels, and the limits skip ``n = 9``."""
    # The cases are G274-scaling-counts.json. B(9) = 21147 is above the default assignment
    # limit 5000, so only n = 9 is skipped. Its 2**9 - 1 = 511 patterns stay below the pattern
    # limit. Probability 1 allows every partition, so the restricted count is B(n). Probability 0
    # leaves the n singletons, so the only scheme is each variant alone.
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
    """A saved study holds a complete results file, and its figure plots the record."""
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
    """The saved generator start state replays the stream for each NumPy bit generator."""
    # MT19937, Philox, and SFC64 states hold NumPy integer arrays; PCG64 holds 128-bit integers.
    # Three variants make the study draw, so the file must hold the start state.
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


# A Boolean and a float are not counts, and a negative seed is outside the seed domain.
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
    """Each invalid setting raises before the run folder exists."""
    with pytest.raises((TypeError, ValueError)):
        run(results_folder=tmp_path, show_figures=False, **keywords)  # type: ignore[arg-type]
    assert not any(tmp_path.iterdir())
