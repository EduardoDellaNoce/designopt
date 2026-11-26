# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit an affine linear model to ten noisy designs and read which coefficients the data fix.

Problem. Ten designs ``x_i = [i, 10 + i, 20 + i] + 0.1 * u_i`` for ``i = 1, ..., 10`` have three
design variables. Each ``u_i`` is uniform on ``[0, 1)^3``. Two responses
``y_i = [100 + 10 i, 300 + 10 i] + v_i`` add noise ``v_i`` that is uniform on ``[0, 1)^2``.

Model. :class:`designoptpy.surrogate.LinearSurrogate` fits the affine model
``f_k(x) = c_k + b_1k x_1 + b_2k x_2 + b_3k x_3`` for each response ``k``. An affine model is a
weighted sum of the design variables plus a constant, the intercept ``c_k``. The fit is least
squares: it selects the coefficients that minimize the sum of squared residuals. A residual is
a prediction minus its observed response. The noise prevents exact agreement, so the residuals
are not zero.

Near collinearity. The three design columns move together: ``x_2`` is about ``x_1 + 10`` and
``x_3`` is about ``x_1 + 20``. Only the noise of size 0.1 separates them. Many coefficient sets
then fit the data almost equally well, so the individual coefficients depend strongly on the
noise. For example, the slope of ``x_3`` for the first response changes from about -1 to about
12 between random seeds. This condition is near collinearity (or multicollinearity). It makes the
least-squares problem ill-conditioned: a small change of the data gives a large change of the
coefficients.

What the data fix. Along the common direction ``[i, 10 + i, 20 + i]`` the model gives
``f_k = (c_k + 10 b_2k + 20 b_3k) + (b_1k + b_2k + b_3k) i``, and the data rise by 10 per unit
step of ``i``. So the data determine two combinations well:

- the slope sum ``b_1k + b_2k + b_3k``, near 10 for both responses;
- the shifted intercept ``c_k + 10 b_2k + 20 b_3k``, the prediction at the design
  ``[0, 10, 20]``, near 100 and 300.

On average the noise moves each response up by 0.5 and each design coordinate up by 0.05. A
design shift of 0.05 along the common direction raises the model by ``10 * 0.05 = 0.5``, so the
two shifts cancel in the shifted intercept. Read the printed coefficient array
with this in mind: its individual values carry little meaning, but the two combinations and the
predictions are reliable inside the range of the data.

A call of :func:`run`, and also direct execution, prints the coefficient table, the designs,
the responses, the predictions, the residuals and their root-mean-square error (RMSE), the
slope sums, and the shifted intercepts. It records this console output in a new
``RESULTS/surrogate_linear_model/<timestamp>`` folder below the current folder.
``results_folder=None``, or the script option ``--no-save``, writes no file. The lesson draws
no figure.
"""

from __future__ import annotations

import argparse
import logging
import textwrap
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.surrogate import LinearSurrogate


@dataclass(frozen=True, slots=True, eq=False)
class LinearModelLessonResult(ImmutableArrayRecord):
    """Store the fitted linear model, its data, and the two well-determined combinations.

    Attributes
    ----------
    model : LinearSurrogate
        The fitted affine model. ``model.coefficients`` has shape ``(4, 2)``: row 0 holds the
        intercepts, rows 1 to 3 the slopes of ``x_1``, ``x_2``, and ``x_3``; one column per
        response. Kept as the fitted object, not copied.
    design_samples : ndarray of shape (10, 3)
        The training designs, one design per row.
    measures : ndarray of shape (10, 2)
        The observed responses, one row per design.
    predictions : ndarray of shape (10, 2)
        The model predictions at the training designs.
    slope_sums : ndarray of shape (2,)
        ``b_1k + b_2k + b_3k`` for each response ``k``; near 10.
    shifted_intercepts : ndarray of shape (2,)
        ``c_k + 10 b_2k + 20 b_3k`` for each response ``k``, the prediction at
        ``[0, 10, 20]``; near 100 and 300.
    """

    model: LinearSurrogate = field(metadata={"immutable": "opaque"})
    design_samples: FloatArray
    measures: FloatArray
    predictions: FloatArray
    slope_sums: FloatArray
    shifted_intercepts: FloatArray


def run(
    *,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
) -> LinearModelLessonResult:
    """Generate the ten noisy designs, fit the affine model, and print what the data determine.

    The function draws the design noise with ``generator.random((10, 3))`` and then the
    response noise with ``generator.random((10, 2))``. It fits
    :class:`designoptpy.surrogate.LinearSurrogate` with an intercept and prints the coefficient
    table, the data, the predictions, the residuals with their RMSE per response, the slope sums
    with the reference value 10, and the shifted intercepts with the reference values 100 and
    300.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None, default=4
        Source of the random generator of the noise, converted once by
        ``numpy.random.default_rng``. An integer seed gives a reproducible run, a Generator is
        used directly and advances, and None draws fresh operating-system entropy.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/surrogate_linear_model/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call. None writes no file.

    Returns
    -------
    LinearModelLessonResult
        The fitted model, the data, the predictions, and the two combinations per response.

    Raises
    ------
    TypeError
        If ``rng`` is not a Generator, an integer seed, or None.
    ValueError
        If ``rng`` is a negative integer seed. Both checks run before the run folder is
        created, so an invalid ``rng`` writes no file.

    Notes
    -----
    The RMSE of the residuals is ``sqrt(mean((prediction - observation) ** 2))`` over the ten
    designs, in response units. It measures the scatter that the affine model cannot follow.
    The response noise is uniform on ``[0, 1)``, with a standard deviation of ``sqrt(1 / 12)``,
    about 0.29, so the RMSE is a few tenths.
    Over many seeds the slope sums have a standard deviation of about 0.04 and the shifted
    intercepts of about 0.3, while a single slope can change by more than 10.
    """
    generator = np.random.default_rng(rng)
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("surrogate_linear_model", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        step = np.arange(1.0, 11.0)[:, None]
        designs = step + np.array([0.0, 10.0, 20.0]) + 0.1 * generator.random((10, 3))
        measures = step * 10.0 + np.array([100.0, 300.0]) + generator.random((10, 2))
        print(
            "Data: x_i = [i, 10 + i, 20 + i] + 0.1 u_i and y_i = [100 + 10 i, 300 + 10 i] + v_i "
            "for i = 1..10, with u_i and v_i uniform on [0, 1).",
            flush=True,
        )

        # Least squares with an intercept: coefficients row 0 is the intercept, rows 1 to 3 the
        # slopes of x1, x2, and x3; one column per response.
        model = LinearSurrogate().fit(designs, measures)
        coefficients = model.coefficients
        if coefficients is None:
            raise RuntimeError("the fitted linear model must report its coefficients")
        print("Fitted coefficients (rows: term; columns: response):", flush=True)
        print(f"  {'term':<10}{'f1':>12}{'f2':>12}", flush=True)
        for term, row in zip(("intercept", "x1", "x2", "x3"), coefficients, strict=True):
            print(f"  {term:<10}{row[0]:>12.4f}{row[1]:>12.4f}", flush=True)
        print("Designs:", flush=True)
        print(textwrap.indent(np.array2string(designs, precision=4), "  "), flush=True)
        print("Responses:", flush=True)
        print(textwrap.indent(np.array2string(measures, precision=4), "  "), flush=True)
        predictions = model.predict(designs).mean
        print("Predictions at the training designs:", flush=True)
        print(textwrap.indent(np.array2string(predictions, precision=4), "  "), flush=True)
        residuals = predictions - measures
        print("Residuals (prediction minus observation):", flush=True)
        print(textwrap.indent(np.array2string(residuals, precision=4), "  "), flush=True)
        rmse = np.sqrt(np.mean(residuals**2, axis=0))
        print(f"Residual RMSE: f1 {rmse[0]:.4f}, f2 {rmse[1]:.4f}", flush=True)

        # Along the common direction [i, 10 + i, 20 + i], the model rises by the slope sum per
        # unit step of i, and its value at i = 0 is the shifted intercept.
        slope_sums = coefficients[1:].sum(axis=0)
        shifted_intercepts = coefficients[0] + 10.0 * coefficients[2] + 20.0 * coefficients[3]
        print(
            f"Slope sums b1 + b2 + b3: f1 {slope_sums[0]:.4f}, f2 {slope_sums[1]:.4f} "
            "(reference 10 for both)",
            flush=True,
        )
        print(
            f"Shifted intercepts c + 10 b2 + 20 b3: f1 {shifted_intercepts[0]:.4f}, "
            f"f2 {shifted_intercepts[1]:.4f} (references 100 and 300)",
            flush=True,
        )
        print(
            "The design columns move together (x2 is about x1 + 10, x3 about x1 + 20), so the "
            "individual coefficients depend on the noise and change strongly with the seed. "
            "The data fix only the slope sum and the shifted intercept of each response.",
            flush=True,
        )
    return LinearModelLessonResult(
        model, designs, measures, predictions, slope_sums, shifted_intercepts
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Fit an affine linear model to nearly collinear designs and record the run below "
            "RESULTS in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display its INFO records.
    logging.basicConfig(level=logging.INFO)
    run(results_folder=None if arguments.no_save else "RESULTS")
