# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tutorial 09: search separate candidate regions for two groups of design variables.

Solution Space Optimization (SSO) evaluates the combined designs while retaining each
component's geometry. The combined designs are all combinations of one value from each
component region: their Cartesian product.
The exact acceptable intervals ``[-1, 1]`` and ``[-0.5, 0.5]`` are the analytic reference.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import cast

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.sso import (
    CandidateRegion,
    ComponentLayout,
    ComponentOptimizationResult,
    ComponentSsoOptions,
    CornerRemovalRegion,
    MappingEvaluator,
    PlanarRegion,
    PlanarTrimmingOptions,
    optimize_components,
)

#: Exact acceptable interval of each component: ``x[0]**2 <= 1`` and ``x[1]**2 <= 0.25``.
ANALYTIC_INTERVALS: tuple[tuple[float, float], ...] = ((-1.0, 1.0), (-0.5, 0.5))


def sampled_purity(
    result: ComponentOptimizationResult,
    *,
    number_samples: int = 2_000,
    rng: np.random.Generator | int | None = 31,
) -> float:
    """Return the fraction of sampled combined designs that meet both requirements.

    The function draws ``number_samples`` values uniformly from each component region, pairs
    them into combined designs ``[x0, x1]``, and tests ``x0**2 <= 1`` and ``x1**2 <= 0.25``
    directly.

    Parameters
    ----------
    result : ComponentOptimizationResult
        Result of :func:`run`, with one one-variable region per component in variable order.
    number_samples : int, default=2000
        Positive number of combined designs to test.
    rng : numpy.random.Generator, int, or None, default=31
        Source of the validation random generator: a Generator, an integer seed, or None
        for fresh operating-system entropy. The default seed differs from the search seed.

    Returns
    -------
    float
        Purity: the fraction of tested combined designs that meet both requirements, in ``[0, 1]``.

    Raises
    ------
    RuntimeError
        If a component region accepts too few uniform candidates, for example an empty region.

    Notes
    -----
    Draw candidates uniformly in a box that contains the region, its membership box, and keep
    the candidates that the region classifies as inside. This method is rejection sampling.
    The kept values are uniform in the region. Independent uniform values for each component
    are uniform in the Cartesian product, the set of all combined designs. The new generator
    keeps this check separate from the samples that shaped the regions. A purity of one
    describes the tested designs only.
    """
    generator = np.random.default_rng(rng)
    columns = []
    for index, item in enumerate(result.candidate_regions):
        region = cast(CandidateRegion, item)
        box = region.membership_box if region.membership_box is not None else region.bounds
        # Keep each accepted block and stack the blocks once, so no pass copies earlier rows.
        accepted = []
        kept = 0
        attempts = 0
        while kept < number_samples:
            attempts += 1
            if attempts > 100:
                raise RuntimeError(f"component region {index} accepted too few candidates")
            candidates = generator.uniform(
                box.lower, box.upper, size=(number_samples, box.dimension)
            )
            accepted.append(candidates[region.classify(candidates).is_inside])
            kept += len(accepted[-1])
        columns.append(np.vstack(accepted)[:number_samples])
    designs = np.hstack(columns)
    return float(np.mean((designs[:, 0] ** 2 <= 1.0) & (designs[:, 1] ** 2 <= 0.25)))


def run(
    *,
    options: ComponentSsoOptions | None = None,
    rng: np.random.Generator | int | None = 19,
    figure_path: str | Path | None = None,
    results_folder: str | Path | None = None,
) -> ComponentOptimizationResult:
    """Return two component regions for a system with separable squared-variable measures.

    The requirements are ``x[0] ** 2 <= 1`` and ``x[1] ** 2 <= 0.25``.
    ComponentLayout places each variable in its own group.
    Solution Space Optimization (SSO) assesses the combined designs while each region uses its
    own trimming geometry.
    Factories initialize those geometries from local seed boxes.
    The default generator starts from seed 19, so default runs give the same regions.

    Parameters
    ----------
    results_folder : str or pathlib.Path, optional
        Parent of a new timestamped run folder with a console log. No files are
        written by this option when omitted. Source files are never copied.
    options : ComponentSsoOptions, optional
        Component factories, search limits, sampling policy, and saved diagnostics.
        Omitted compares planar trimming and corner removal with 100 samples and eight
        iterations, split into five exploration iterations and three consolidation iterations.
        A supplied factory list must match the two one-variable component groups.
    rng : numpy.random.Generator, int, or None, default=19
        Random generator, integer seed, or None for fresh entropy. A supplied generator
        advances directly. NumPy's global random state stays unchanged.
    figure_path : str or pathlib.Path, optional
        Save a Portable Network Graphics (PNG) figure at this path. It shows each component
        region (the library view ``plot_region``) over its exact acceptable interval.
        Omitted draws no figure unless results_folder is set.
        The figure is cleared after saving, also after an error.

    Returns
    -------
    ComponentOptimizationResult
        Candidate region for each component, combined feasibility estimates,
        phase history, and termination information.

    Notes
    -----
    A factory is a function or object that creates a new geometry. The Cartesian product
    combines one design from each component region.
    Planar trimming retains the side of a plane supported by kept samples.
    Its slack of 0.5 places the cut halfway through the displacement allowed by the evidence.
    Corner removal excludes an axis-aligned corner beyond its anchor in every coordinate.
    In one dimension, both geometries trim interval ends. Their difference becomes clearer
    in a two-variable component, where an oblique plane differs from an axis-aligned corner.
    To explore that difference interactively, group two variables in one component and
    define the corresponding system measures before comparing factories.
    The sample and iteration limits keep this first lesson small. Returned feasibility
    fractions describe sampled combinations; they do not certify the full Cartesian product.
    Compare the region measures with the analytic interval lengths 2 and 1, and check the
    combined designs with :func:`sampled_purity`.
    """
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("tutorial_09_component_solution_space", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
            if figure_path is None:
                assert archive.path is not None
                figure_path = archive.path / "figure.png"

        def component_measures(designs: FloatArray) -> FloatArray:
            """Return [x0**2, x1**2] as an (n_samples, 2) performance matrix.

            Parameters
            ----------
            designs : FloatArray
                Finite real design matrix of shape (n_samples, 2), one design per row.

            Returns
            -------
            FloatArray
                [x0**2, x1**2] as an (n_samples, 2) performance matrix.

            Notes
            -----
            Each response depends on one component, so the exact acceptable product has
            separable interval bounds.
            """
            return np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2))

        evaluator = MappingEvaluator(
            component_measures,
            performance_upper=np.array([1.0, 0.25]),
        )
        domain = Box(np.array([-2.0, -1.0]), np.array([2.0, 1.0]))
        layout = ComponentLayout((np.array([0]), np.array([1])), dimension=2)
        if options is None:
            options = ComponentSsoOptions(
                candidate_factories=(
                    partial(
                        PlanarRegion, trimming_options=PlanarTrimmingOptions(trimming_slack=0.5)
                    ),
                    CornerRemovalRegion,
                ),
                number_samples=100,
                maximum_iterations=8,
                maximum_exploration_iterations=5,
                maximum_consolidation_iterations=3,
            )
        result = optimize_components(
            evaluator,
            np.array([0.0, 0.0]),
            domain,
            layout,
            options=options,
            rng=np.random.default_rng(rng),
        )
        if figure_path is not None:
            # Matplotlib and the plotting views load only when a figure is requested, so a run
            # without figures does not pay their import time.
            from matplotlib.figure import Figure

            from designoptpy.sso.plotting import plot_region

            figure = Figure(figsize=(6.0, 3.0))
            try:
                axes = figure.subplots()
                for level, (item, (lower, upper)) in enumerate(
                    zip(result.candidate_regions, ANALYTIC_INTERVALS, strict=True)
                ):
                    axes.plot(
                        [lower, upper], [level, level], color="tab:gray", linewidth=8, alpha=0.4
                    )
                    plot_region(axes, cast(CandidateRegion, item), y_value=float(level))
                axes.set_yticks([0, 1], ["x[0]", "x[1]"])
                axes.set_ylim(-0.5, 1.5)
                axes.set_xlabel("Component value")
                axes.set_title("Component regions (black) over exact intervals (gray)")
                figure.savefig(figure_path, dpi=150)
            finally:
                figure.clear()
        return result


if __name__ == "__main__":
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per iteration, while the search runs.
    logging.basicConfig(level=logging.INFO)
    result = run()
    measures = [cast(CandidateRegion, region).measure for region in result.candidate_regions]
    print(f"Component measures {measures}, analytic interval lengths [2.0, 1.0]")
    print(f"Independent sampled purity of combined designs {sampled_purity(result):.4f}")
