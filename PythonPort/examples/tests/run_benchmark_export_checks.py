"""Qualify headless benchmark export and numerical reload outside the unit-test lane.

Use a small complete Booth grid. Save its numerical evidence and caller-owned plots.
Reload the numerical archive and a portable network graphics (PNG) image to check
their observed contents. Keep this workflow separate from behavioral unit tests.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.image import imread

from examples.simple_examples.visualize_benchmark_functions import (
    compute_benchmark_statistics,
    plot_benchmark,
)


def run(save_directory: str | Path) -> dict[str, object]:
    """Export and reload a small numerical grid and its headless plots.

    Parameters
    ----------
    save_directory : str or pathlib.Path
        Explicit local evidence directory, normally below the ignored artifacts folder.

    Returns
    -------
    dict
        Numerical archive location, figure locations, and the reloaded sample minimum.

    Notes
    -----
    NumPy compressed archives store arrays without executable pickle data. Reloading
    those arrays checks persistence independently of the returned statistics object.
    The nine-point grid's observed Booth minimum is 74 at the origin.
    """
    destination = Path(save_directory)
    destination.mkdir(parents=True, exist_ok=True)
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=3, batch_size=2)
    archive = destination / "booth-statistics.npz"
    np.savez_compressed(
        archive,
        design_samples=statistics.design_samples,
        output_values=statistics.output_values,
        labels=statistics.is_within_desired_limits,
        minimum=statistics.per_output[0].minimum,
        number_evaluations=statistics.number_evaluations,
        number_good=statistics.number_good,
    )
    with np.load(archive, allow_pickle=False) as saved:
        minimum = float(saved["minimum"])
        if abs(minimum - 74.0) > 1e-10:
            raise ValueError("saved Booth grid minimum disagrees with the manual reference")
        if int(saved["number_good"]) != 1 or int(saved["number_evaluations"]) != 9:
            raise ValueError("saved Booth observations do not retain their classification counts")
        if saved["design_samples"].shape != (9, 2) or saved["output_values"].shape != (9, 1):
            raise ValueError("saved numerical rows do not match the evaluated grid")
    figures = plot_benchmark("Booth", statistics=statistics)
    paths: list[Path] = []
    try:
        for index, figure in enumerate(figures):
            for extension in ("png", "pdf"):
                path = destination / f"booth-plot-{index}.{extension}"
                figure.savefig(path)
                paths.append(path)
            pixels = imread(destination / f"booth-plot-{index}.png")
            if pixels.size == 0 or np.ptp(pixels) <= 0:
                raise ValueError("exported benchmark plot contains no rendered image content")
    finally:
        for figure in figures:
            figure.clear()
    report = {"archive": archive, "figures": tuple(paths), "minimum": minimum, "passed": True}
    (destination / "benchmark-export-report.json").write_text(
        json.dumps(report, default=str, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-directory", required=True, type=Path)
    arguments = parser.parse_args()
    print(run(arguments.save_directory))
