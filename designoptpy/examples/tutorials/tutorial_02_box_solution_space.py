# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 02: search a candidate box inside a circular region of good designs.

Solution Space Optimization (SSO) grows and trims the box using finite sampled labels.
The largest square inside the circle is the analytic reference for the returned box.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.sso import BoxOptimizationResult, BoxSsoOptions, MappingEvaluator, optimize_box


def largest_square_half_width(radius: float = 1.0) -> float:
    """Return the half-width of the largest axis-aligned square inside a circle.

    Parameters
    ----------
    radius : float, default=1.0
        Positive circle radius.

    Returns
    -------
    float
        ``radius / sqrt(2)``, about 0.7071 for the unit circle.

    Notes
    -----
    A box with half-widths ``a`` and ``b`` centered at the origin lies inside the circle
    exactly when its corner does: ``a**2 + b**2 <= radius**2``. Its area ``4 * a * b`` is
    largest for ``a = b`` on that limit. The reason is ``2 * a * b <= a**2 + b**2``, with
    equality only for ``a = b``. The largest box is therefore the square with
    ``a = b = radius / sqrt(2)`` and area ``2 * radius**2``.
    """
    return float(radius / np.sqrt(2.0))


def sampled_purity(
    box: Box, *, number_samples: int = 10_000, rng: np.random.Generator | int | None = 29
) -> float:
    """Return the fraction of uniform samples in a box that lie inside the unit circle.

    Parameters
    ----------
    box : Box
        Two-dimensional box to check.
    number_samples : int, default=10000
        Number of independent uniform samples in the box.
    rng : numpy.random.Generator, int, or None, default=29
        Source of the validation random generator: a Generator, an integer seed, or None
        for fresh operating-system entropy. The default seed differs from the search seed.

    Returns
    -------
    float
        Purity: the fraction of samples with ``x**2 + y**2 <= 1``, in ``[0, 1]``.

    Notes
    -----
    The search labels its own samples. This check draws new samples with a separate
    generator, so it does not reuse the evidence that shaped the box. A purity below one
    proves that the box contains designs outside the circle. A purity of one describes only
    the tested samples; it does not prove that every design in the box is good.
    """
    samples = np.random.default_rng(rng).uniform(
        box.lower, box.upper, size=(number_samples, box.lower.size)
    )
    return float(np.mean(np.sum(samples**2, axis=1) <= 1.0))


def run(
    *,
    options: BoxSsoOptions | None = None,
    rng: np.random.Generator | int | None = 7,
    figure_path: str | Path | None = None,
    results_folder: str | Path | None = None,
) -> BoxOptimizationResult:
    """Return a sampled box-search result for designs inside the unit circle.

    Squared distance from the origin must be no greater than one.
    The Solution Space Optimization (SSO) run starts at the origin and searches inside
    ``[-1.5, 1.5] ** 2``.
    Its default random generator starts from seed 7, so default runs give the same box.
    Finite sampled labels guide growth and trimming. They do not prove that every design
    in the returned box is good.

    Parameters
    ----------
    results_folder : str or pathlib.Path, optional
        Parent of a new timestamped run folder with a console log. No files are
        written by this option when omitted. Source files are never copied.
    options : BoxSsoOptions, optional
        Search settings, including sample counts, iteration limits, and saved diagnostics.
        Omitted uses 200 samples and 12 iterations, split into eight exploration iterations
        and four consolidation iterations. It retains samples and acceptance labels.
    rng : numpy.random.Generator, int, or None, default=7
        Random generator, integer seed, or None for fresh entropy. A supplied generator
        advances directly. This function does not change NumPy's global random state.
    figure_path : str or pathlib.Path, optional
        Save a Portable Network Graphics (PNG) figure at this path. It shows the unit circle,
        the analytic largest square, the returned box (the library view ``plot_box``), and the
        labeled samples of the last iteration. Omitted draws no figure unless results_folder is set.
        The figure is cleared after saving, also after an error.

    Returns
    -------
    BoxOptimizationResult
        Final candidate box, convergence information, phase history, and the saved
        samples and acceptance labels of every iteration.

    Notes
    -----
    The intentionally small iteration count is suitable for a tutorial, not a
    production convergence recommendation.
    Compare the returned box with :func:`largest_square_half_width`, and check it with
    :func:`sampled_purity`.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_02_box_solution_space", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
            if figure_path is None:
                assert archive.path is not None
                figure_path = archive.path / "figure.png"
        radius = 1.0

        def squared_radius(designs: FloatArray) -> FloatArray:
            """Return squared radius as an (n_samples, 1) raw-performance matrix.

            Parameters
            ----------
            designs : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                squared radius as an (n_samples, 1) raw-performance matrix.

            Notes
            -----
            Summing squared coordinates gives squared Euclidean distance from the origin.
            """
            return np.sum(designs**2, axis=1, keepdims=True)

        evaluator = MappingEvaluator(
            squared_radius,
            performance_upper=radius**2,
        )
        design_space = Box(np.array([-1.5, -1.5]), np.array([1.5, 1.5]))
        if options is None:
            options = BoxSsoOptions(
                number_samples=200,
                maximum_iterations=12,
                maximum_exploration_iterations=8,
                maximum_consolidation_iterations=4,
                save_evaluated_samples=True,
                save_is_acceptable=True,
            )
        result = optimize_box(
            evaluator,
            np.array([0.0, 0.0]),
            design_space,
            options=options,
            rng=np.random.default_rng(rng),
        )
        if figure_path is not None:
            # Matplotlib and the plotting views load only when a figure is requested, so a run
            # without figures does not pay their import time.
            from matplotlib.figure import Figure
            from matplotlib.patches import Circle

            from designoptpy.sso.plotting import plot_box

            figure = Figure(figsize=(5.5, 5.5))
            try:
                axes = figure.subplots()
                last = result.iterations[-1]
                if last.evaluated_samples is not None and last.is_acceptable is not None:
                    samples = np.asarray(last.evaluated_samples)
                    acceptable = np.asarray(last.is_acceptable, dtype=bool)
                    inside, outside = samples[acceptable], samples[~acceptable]
                    # This model has no physical feasibility requirement, so accepted means good.
                    axes.scatter(
                        inside[:, 0], inside[:, 1], s=6, c="tab:green", label="Good designs"
                    )
                    axes.scatter(
                        outside[:, 0], outside[:, 1], s=6, c="tab:red", label="Bad designs"
                    )
                axes.add_patch(
                    Circle((0.0, 0.0), radius, fill=False, linestyle="--", label="Circle")
                )
                half_width = largest_square_half_width(radius)
                plot_box(axes, np.array([[-half_width] * 2, [half_width] * 2]), color="tab:gray")
                plot_box(axes, result.candidate_box.as_array(), color="black")
                axes.set_xlim(-1.5, 1.5)
                axes.set_ylim(-1.5, 1.5)
                axes.set_aspect("equal")
                axes.set_xlabel("x")
                axes.set_ylabel("y")
                axes.set_title("Returned box (black) and largest square (gray)")
                axes.legend(loc="upper right")
                figure.savefig(figure_path, dpi=150)
            finally:
                figure.clear()
        return result


if __name__ == "__main__":
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the search runs.
    logging.basicConfig(level=logging.INFO)
    result = run()
    box = result.candidate_box
    half_widths = (box.upper - box.lower) / 2.0
    reference = largest_square_half_width()
    # The corner farthest from the origin decides whether the whole box fits in the circle.
    farthest_corner = float(np.sum(np.maximum(box.lower**2, box.upper**2)))
    print("Returned box (lower row, upper row):")
    print(box.as_array())
    print(f"Half-widths {half_widths}, reference square half-width {reference:.4f}")
    print(f"Box area {np.prod(2.0 * half_widths):.4f}, reference square area 2.0000")
    print(f"Farthest corner squared radius {farthest_corner:.4f} (above 1 means outside)")
    print(f"Independent sampled purity {sampled_purity(box):.4f}")
