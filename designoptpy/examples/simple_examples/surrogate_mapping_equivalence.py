# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Show that a fitted surrogate used as a mapping returns exactly the model's own predictions.

Problem: a bottom-up mapping turns designs into system measures. A fitted surrogate model can
serve as this mapping (:class:`~designoptpy.core.SurrogateMapping`), so a solution space search
can use it instead of the original system calculation. This lesson checks two things on an affine
system:

- The mapping response equals the direct model prediction exactly, because both paths run the
  same model arithmetic and the mapping only moves arrays.
- Least squares recovers the analytic coefficients from affine data without noise.

Assumptions: three design variables on the box ``[10, 20]`` by ``[20, 30]`` by ``[30, 40]``
(:data:`MAPPING_DOMAIN`). Two outputs ``y = x C + b`` with ``C = [[1, 4], [2, 5], [3, 6]]`` (one
row per variable, :data:`ANALYTIC_COEFFICIENTS`) and ``b = (100, 200)``
(:data:`ANALYTIC_INTERCEPT`). Optional uniform noise of width ``noise_scale`` is added to each
output.

Steps:

1. Draw ``sample_count`` designs by Latin hypercube sampling from the lesson generator.
2. Measures: ``y = x C + b + noise_scale * (u - 0.5)``, with ``u`` uniform in ``[0, 1)``, one draw
   per measure entry from the same generator after the designs.
3. Fit a linear least-squares model with intercept
   (:class:`~designoptpy.surrogate.LinearSurrogate`).
4. Direct predictions: the model at the training designs. Mapping response: a surrogate mapping
   with this model as its performance model, at the same designs.
5. Compare: the largest absolute difference must be exactly zero.
6. Report the fitted coefficients and intercept beside ``C`` and ``b``, the largest slope error,
   the largest intercept error, and the root-mean-square (RMS) residual of each output.

A call of :func:`run`, and also direct execution, prints these results. It records the console
output in a new ``RESULTS/surrogate_mapping_equivalence/<timestamp>`` folder below the current
folder and saves the figure ``mapping_parity.png`` there: observed outputs against mapping
responses, one panel per output. At the end it shows the figure and waits until the window
closes. ``results_folder=None``, or the script option ``--no-save``, writes no file;
``show_figures=False``, or ``--no-show``, opens no window.

Printed output numbers are one-based ("output 1"). Arrays are zero-based.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core import SurrogateMapping
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.sampling import latin_hypercube_sample
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate import LinearSurrogate

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _read_only(values: list[list[float]] | list[float]) -> FloatArray:
    """Return ``values`` as a read-only float array, so a module constant cannot change.

    Parameters
    ----------
    values : list[list[float]] | list[float]
        Nested numbers of one rectangular shape.

    Returns
    -------
    FloatArray
        Read-only float64 copy of ``values``.
    """
    array = np.array(values, dtype=np.float64)
    array.setflags(write=False)
    return array


#: Design box of the three variables.
MAPPING_DOMAIN: Final[Box] = Box(np.array([10.0, 20.0, 30.0]), np.array([20.0, 30.0, 40.0]))
#: Analytic coefficients ``C``, shape ``(3, 2)``: one row per design variable and one column per
#: output.
ANALYTIC_COEFFICIENTS: Final[FloatArray] = _read_only([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
#: Analytic intercept ``b``, shape ``(2,)``.
ANALYTIC_INTERCEPT: Final[FloatArray] = _read_only([100.0, 200.0])

_SAMPLE_MESSAGE: Final = "sample_count must be an integer of at least 4"
_NOISE_MESSAGE: Final = "noise_scale must hold two finite nonnegative numbers"


@dataclass(frozen=True, slots=True, eq=False)
class MappingEquivalenceResult(ImmutableArrayRecord):
    """Results of the surrogate-mapping lesson.

    Attributes
    ----------
    designs : FloatArray
        Training designs, shape ``(sample_count, 3)``.
    measures : FloatArray
        Observed outputs, shape ``(sample_count, 2)``.
    predictions : FloatArray
        Direct model predictions at the designs, shape ``(sample_count, 2)``.
    mapping_response : FloatArray
        Performance measures of the surrogate mapping at the designs, shape ``(sample_count, 2)``.
    fitted_coefficients : FloatArray
        Fitted coefficients without the intercept row, shape ``(3, 2)``.
    fitted_intercept : FloatArray
        Fitted intercept, shape ``(2,)``.
    analytic_coefficients : FloatArray
        Analytic coefficients ``C``, shape ``(3, 2)``.
    analytic_intercept : FloatArray
        Analytic intercept ``b``, shape ``(2,)``.
    maximum_difference : float
        Largest absolute difference between ``predictions`` and ``mapping_response``; ``0.0`` in
        a completed run, because a difference raises.
    """

    designs: FloatArray
    measures: FloatArray
    predictions: FloatArray
    mapping_response: FloatArray
    fitted_coefficients: FloatArray
    fitted_intercept: FloatArray
    analytic_coefficients: FloatArray
    analytic_intercept: FloatArray
    maximum_difference: float


def _checked_noise_scale(noise_scale: Sequence[float]) -> FloatArray:
    """Return ``noise_scale`` as a float vector after the kind and domain checks.

    Parameters
    ----------
    noise_scale : Sequence[float]
        Candidate noise widths of the two outputs.

    Returns
    -------
    FloatArray
        The two widths, shape ``(2,)``.

    Raises
    ------
    TypeError
        If ``noise_scale`` is not a sequence of real numbers (a Boolean is not a number):
        ``"noise_scale must hold two finite nonnegative numbers"``.
    ValueError
        If it does not hold exactly two finite nonnegative numbers, with the same message.
    """
    if isinstance(noise_scale, (str, bytes)) or not isinstance(noise_scale, Sequence):
        raise TypeError(_NOISE_MESSAGE)
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) for value in noise_scale
    ):
        raise TypeError(_NOISE_MESSAGE)
    values = np.array([float(value) for value in noise_scale], dtype=np.float64)
    if values.shape != (2,) or not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError(_NOISE_MESSAGE)
    return values


def _draw_figure(result: MappingEquivalenceResult, rms: FloatArray, path: Path | None) -> Figure:
    """Draw the observed outputs against the mapping responses, one panel per output.

    Parameters
    ----------
    result : MappingEquivalenceResult
        Results of the lesson.
    rms : FloatArray
        Root-mean-square residual of each output, shape ``(2,)``.
    path : Path | None
        PNG file to save at 150 dots per inch, or ``None`` to save nothing.

    Returns
    -------
    Figure
        The pyplot figure. A figure that fails to draw or save is closed before the error
        propagates.

    Notes
    -----
    Each panel shows one marker per training design (``gid`` ``mapping-parity-<k>`` for the
    zero-based output ``k``) and the dotted identity line ``y = x``. A marker on the line is a
    response that equals its observation. Both axes of a panel have one screen scale, because
    they show the same quantity.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_figure
    from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_style, item_color

    # plt.ioff() keeps the figure hidden until the show step, also in interactive sessions.
    # figure_style() gives the figure the font, sizes, and layout of the library views.
    with plt.ioff(), plt.rc_context(figure_style()):
        figure = plt.figure(figsize=(6.4, 3.4))
        try:
            panels = figure.subplots(1, 2)
            for output, axes in enumerate(panels):
                observed = result.measures[:, output]
                mapped = result.mapping_response[:, output]
                low = float(min(observed.min(), mapped.min()))
                high = float(max(observed.max(), mapped.max()))
                axes.plot(
                    [low, high],
                    [low, high],
                    linestyle=":",
                    color=NEUTRAL_COLOR,
                    linewidth=1.0,
                    label="identity" if output == 0 else "_nolegend_",
                )
                axes.plot(
                    observed,
                    mapped,
                    linestyle="none",
                    marker="o",
                    color=item_color(0),
                    markersize=5,
                    label="training design" if output == 0 else "_nolegend_",
                    gid=f"mapping-parity-{output}",
                )
                axes.set_aspect("equal", adjustable="datalim")
                axes.set_xlabel(f"observed output {output + 1}")
                axes.set_ylabel(f"mapping response {output + 1}")
                axes.set_title(f"output {output + 1}: RMS residual {rms[output]:.1e}")
            figure.legend(loc="outside upper center", ncols=2, frameon=False)
            if path is not None:
                save_figure(figure, path)
        except BaseException:
            # A figure that fails to draw or save does not stay open.
            plt.close(figure)
            raise
    return figure


def run(
    *,
    sample_count: int = 12,
    noise_scale: tuple[float, float] = (0.0, 0.0),
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MappingEquivalenceResult:
    """Fit an affine surrogate, use it as a mapping, and compare the two response paths.

    The call draws the designs and measures, fits the model, evaluates the direct predictions
    and the mapping response, checks that they are equal, and prints the coefficient errors and
    the residuals. It then draws one figure: observed outputs against mapping responses.

    Parameters
    ----------
    sample_count : int, default=12
        Number of training designs, an integer of at least 4 (the model has four coefficients
        per output).
    noise_scale : tuple[float, float], default=(0.0, 0.0)
        Width of the uniform noise of each output, two finite nonnegative numbers. Zero gives
        exact affine data.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the lesson generator, converted once with ``numpy.random.default_rng``: a
        Generator advances directly, an integer seed gives repeatable draws, and None takes
        fresh operating-system entropy. The designs come first, then the noise draws.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/surrogate_mapping_equivalence/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output, and ``mapping_parity.png``, a
        Portable Network Graphics (PNG) file. None writes no file.
    show_figures : bool, default=True
        Show the figure in a window after the run folder closes. Without ``keep_figures``,
        the call waits until the window closes, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns. With ``show_figures``, the
        window opens and the call returns without waiting.

    Returns
    -------
    MappingEquivalenceResult
        Designs, measures, both response paths, the fitted and the analytic coefficients, and
        the largest difference of the two paths.

    Raises
    ------
    TypeError
        If ``sample_count`` is not an integer (also a Boolean), ``noise_scale`` is not a
        sequence of real numbers, or ``rng`` is not a valid generator source, before the run
        folder exists.
    ValueError
        If ``sample_count`` is below 4 or ``noise_scale`` does not hold two finite nonnegative
        numbers, before the run folder exists.
    RuntimeError
        If the mapping response differs from the direct predictions. A correct library never
        raises it.

    Notes
    -----
    Expected default result: the difference is 0.0, the largest slope error is about ``3e-14``,
    the largest intercept error about ``1e-13``, and both RMS residuals about ``3e-13``: the fit
    reproduces ``C`` and ``b`` up to rounding. With ``noise_scale=(1, 5)``, the difference stays
    0.0, the largest slope error is about 0.14, the intercept error about 5.9, and the RMS
    residuals about 0.22 and 1.32. The intercept moves most, because the designs lie far from
    the origin, so the fit extrapolates to ``x = 0``.

    Noise changes the fit accuracy, not the equivalence. Agreement with the mapping says
    nothing about agreement with an unseen physical system. With ``results_folder=None`` and
    both figure options false, no figure is drawn.
    """
    count = validate_integer(sample_count, "sample_count")
    if count < 4:
        raise ValueError(_SAMPLE_MESSAGE)
    scale = _checked_noise_scale(noise_scale)
    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("surrogate_mapping_equivalence", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        # Steps 1 and 2: designs first, then one noise draw per measure entry.
        designs = latin_hypercube_sample(MAPPING_DOMAIN, count, rng=generator)
        noise = generator.random((count, ANALYTIC_INTERCEPT.size))
        measures = designs @ ANALYTIC_COEFFICIENTS + ANALYTIC_INTERCEPT + scale * (noise - 0.5)

        # Step 3: linear least squares with intercept; row 0 of the coefficients is the intercept.
        model = LinearSurrogate().fit(designs, measures)
        assert model.coefficients is not None
        fitted_intercept = model.coefficients[0]
        fitted_coefficients = model.coefficients[1:]

        # Steps 4 and 5: both response paths at the training designs, compared exactly.
        predictions = model.predict(designs).mean
        mapping_response = SurrogateMapping(performance_model=model).response(designs).performance
        assert mapping_response is not None
        maximum_difference = float(np.max(np.abs(predictions - mapping_response)))
        if not np.array_equal(predictions, mapping_response):
            raise RuntimeError("the surrogate mapping must return the direct predictions")

        # Step 6: coefficient errors and residuals.
        slope_error = float(np.max(np.abs(fitted_coefficients - ANALYTIC_COEFFICIENTS)))
        intercept_error = float(np.max(np.abs(fitted_intercept - ANALYTIC_INTERCEPT)))
        rms = np.sqrt(np.mean((measures - predictions) ** 2, axis=0))
        print(
            f"{count} designs, noise widths ({scale[0]:g}, {scale[1]:g}); largest difference "
            f"between mapping response and direct prediction: {maximum_difference:g}",
            flush=True,
        )
        print("Coefficients (fitted | analytic):", flush=True)
        for variable in range(ANALYTIC_COEFFICIENTS.shape[0]):
            fitted = ", ".join(f"{value:.6f}" for value in fitted_coefficients[variable])
            analytic = ", ".join(f"{value:g}" for value in ANALYTIC_COEFFICIENTS[variable])
            print(f"  x_{variable + 1}: {fitted} | {analytic}", flush=True)
        fitted = ", ".join(f"{value:.6f}" for value in fitted_intercept)
        analytic = ", ".join(f"{value:g}" for value in ANALYTIC_INTERCEPT)
        print(f"  intercept: {fitted} | {analytic}", flush=True)
        print(
            f"Largest slope error {slope_error:.1e}, largest intercept error {intercept_error:.1e}",
            flush=True,
        )
        for output, value in enumerate(rms, start=1):
            print(f"RMS residual of output {output}: {value:.1e}", flush=True)
        print(
            "Noise changes the fit accuracy, not the equivalence. Agreement with the mapping "
            "says nothing about agreement with an unseen physical system.",
            flush=True,
        )
        result = MappingEquivalenceResult(
            designs=designs,
            measures=measures,
            predictions=predictions,
            mapping_response=mapping_response,
            fitted_coefficients=fitted_coefficients,
            fitted_intercept=fitted_intercept,
            analytic_coefficients=ANALYTIC_COEFFICIENTS,
            analytic_intercept=ANALYTIC_INTERCEPT,
            maximum_difference=maximum_difference,
        )
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            path = None if archive is None or archive.path is None else archive.path
            figures.append(
                _draw_figure(result, rms, None if path is None else path / "mapping_parity.png")
            )
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare a fitted surrogate with its surrogate mapping, record the run below "
            "RESULTS in the current folder, and show its figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library adds no log handlers. Display its INFO records, if any, while the run works.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
