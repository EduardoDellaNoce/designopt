# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare a fixed regression formula with a cascade-forward network on a cross-term response.

Problem. The response ``y = x_1^2 + 0.5 x_2 + x_1 x_2`` is defined on the unit square
``[0, 1]^2``. The lesson draws 40 training designs and 200 test designs uniformly in the square.
The test error of a model is its root-mean-square error (RMSE),
``sqrt(mean((prediction - y)^2))`` over the 200 test designs.

Two models learn the same training data:

- :class:`designoptpy.surrogate.NonlinearSurrogate` with its default formula
  ``y = b_0 + b_1 x_1 + b_2 x_2 + b_3 x_1^2 + b_4 x_2^2``: an intercept, the linear terms, and the
  squared terms, but no mixed product ``x_1 x_2``. A nonlinear regression fits the parameters of
  a chosen formula by least squares. Its error is small only when the formula can represent the
  response.
- :class:`designoptpy.surrogate.CascadeForwardSurrogate` with one hidden layer of 8 neurons. A
  neural network is a flexible family of functions whose weights are fitted iteratively. In a
  cascade-forward network, the output layer receives the hidden activations and also the inputs
  directly. These direct input-to-output connections are the cascade-forward connections. The
  network can represent the cross term. It trains on all 40 rows, without a validation split.

The smallest error of a formula without interaction. Write
``x_1 x_2 = (x_1 - 1/2)(x_2 - 1/2) + x_1/2 + x_2/2 - 1/4``. Under the uniform distribution on
the unit square, ``x_1`` and ``x_2`` are independent, so the product
``r = (x_1 - 1/2)(x_2 - 1/2)`` is orthogonal to every function ``g(x_1)`` of ``x_1`` alone:
``E[r g(x_1)] = E[(x_1 - 1/2) g(x_1)] E[x_2 - 1/2] = 0``. The same holds for every function of
``x_2`` alone. The rest of ``y``, ``x_1^2 + 0.5 x_2 + x_1/2 + x_2/2 - 1/4``, lies in the span of
the default formula, with ``b = [-0.25, 0.5, 1, 1, 0]``. So the best default formula leaves the
residual ``r``, with mean square ``E[r^2] = (1/12)(1/12) = 1/144``. Its smallest possible RMSE over
the unit square is exactly ``1/12``, about 0.0833. The same bound holds for every additive
function ``g(x_1) + h(x_2)``, because ``r`` is orthogonal to all of them. The formula fitted to 40
rows and tested on 200 rows scatters around this value. The network can go far below it.

The formula is nonlinear in the design variables but linear in its five parameters. Its
least-squares problem therefore has one minimum, which the solver finds from any start. A formula
that is nonlinear in its parameters can have several local minima. The network loss is not convex,
and its training starts from random initial weights. So the network result depends on those
weights, and another seed gives another network and another test error.

Test errors on the unit square do not establish accuracy outside it. Neither model is checked
there, and the network in particular can extrapolate poorly.

A call of :func:`run`, and also direct execution, prints the response, the fitted formula
parameters, the two test errors with the ``1/12`` bound, and the network fit status. It records
this console output in a new ``RESULTS/surrogate_formula_versus_network/<timestamp>`` folder
below the current folder. ``results_folder=None``, or the script option ``--no-save``, writes no
file. The lesson draws no figure.
"""

from __future__ import annotations

import argparse
import logging
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.surrogate import CascadeForwardSurrogate, NonlinearSurrogate

NO_INTERACTION_RMSE_BOUND: Final = 1.0 / 12.0
"""Smallest RMSE that any formula without interaction can reach on the unit square."""


def response(designs: FloatArray) -> FloatArray:
    """Return the response with a cross term, ``x_1^2 + 0.5 x_2 + x_1 x_2``.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, 2)
        Designs, one per row, normally in the unit square ``[0, 1]^2``.

    Returns
    -------
    ndarray of shape (n_samples, 1)
        One response per design, as a column.
    """
    x1, x2 = designs[:, 0], designs[:, 1]
    return (x1**2 + 0.5 * x2 + x1 * x2)[:, None]


@dataclass(frozen=True, slots=True, eq=False)
class FormulaVersusNetworkResult(ImmutableArrayRecord):
    """Store the two fitted models and their test errors.

    Attributes
    ----------
    formula_model : NonlinearSurrogate
        The fitted default formula. ``formula_model.parameters[0]`` holds ``b_0`` to ``b_4``.
        ``formula_model.used_fallback`` reports whether the linear fallback replaced a failed
        fit; ``parameters[0]`` then holds only ``b_0``, ``b_1``, and ``b_2``. Kept as the
        fitted object, not copied.
    network_model : CascadeForwardSurrogate
        The fitted cascade-forward network. ``network_model.fit_failures[0]`` is None when
        the optimizer converged. Kept as the fitted object, not copied.
    formula_rmse : float
        Test RMSE of the formula over the test designs, nonnegative.
    network_rmse : float
        Test RMSE of the network over the test designs, nonnegative.
    """

    formula_model: NonlinearSurrogate = field(metadata={"immutable": "opaque"})
    network_model: CascadeForwardSurrogate = field(metadata={"immutable": "opaque"})
    formula_rmse: float
    network_rmse: float


def run(
    *,
    number_training_samples: int = 40,
    number_test_samples: int = 200,
    hidden_units: int = 8,
    rng: np.random.Generator | int | None = 5,
    results_folder: str | Path | None = "RESULTS",
) -> FormulaVersusNetworkResult:
    """Fit the formula and the network to the same data and print their test errors.

    The function draws the training designs with ``generator.random((n_train, 2))`` and then
    the test designs with ``generator.random((n_test, 2))``. It fits the default
    :class:`designoptpy.surrogate.NonlinearSurrogate` and a
    :class:`designoptpy.surrogate.CascadeForwardSurrogate` with one hidden layer, whose initial
    weights come from the same generator. It prints the fitted formula parameters, whether the
    formula used its linear fallback, both test errors next to the ``1/12`` bound, and the network
    fit status.

    Parameters
    ----------
    number_training_samples : int, default=40
        Number of training designs, an integer of at least 10. The formula has five parameters.
    number_test_samples : int, default=200
        Number of test designs, an integer of at least 1.
    hidden_units : int, default=8
        Number of neurons in the hidden layer of the network, an integer of at least 1.
    rng : numpy.random.Generator, int, or None, default=5
        Source of the random generator of the designs and the initial network weights, converted
        once by ``numpy.random.default_rng``. An integer seed gives a reproducible run, a
        Generator is used directly and advances, and None draws fresh operating-system entropy.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/surrogate_formula_versus_network/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call. None writes no file.

    Returns
    -------
    FormulaVersusNetworkResult
        Both fitted models and their test RMSE values.

    Raises
    ------
    TypeError
        If a count is not an integer, or if ``rng`` is not a Generator, an integer seed, or
        None. A Boolean is not an integer.
    ValueError
        If a count lies below its minimum, or if ``rng`` is a negative integer seed. The checks
        run before the run folder is created, so an invalid input writes no file.

    Notes
    -----
    The formula test RMSE estimates the population error over the unit square from a finite
    sample, so it can lie a little below ``1/12``. The estimation error of the five parameters
    from 40 rows adds to the population bound, so the RMSE usually lies above it.
    The network trains with the limited-memory Broyden-Fletcher-Goldfarb-Shanno method with
    bounds (L-BFGS-B), at most 500 iterations, on all training rows.
    """
    number_training_samples = validate_integer(
        number_training_samples, "number_training_samples", minimum=10
    )
    number_test_samples = validate_integer(number_test_samples, "number_test_samples", minimum=1)
    hidden_units = validate_integer(hidden_units, "hidden_units", minimum=1)
    generator = np.random.default_rng(rng)
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("surrogate_formula_versus_network", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        training = generator.random((number_training_samples, 2))
        test = generator.random((number_test_samples, 2))
        truth = response(test)
        print(
            f"Response y = x1^2 + 0.5 x2 + x1 x2 on [0, 1]^2: {number_training_samples} "
            f"training designs and {number_test_samples} test designs, uniform.",
            flush=True,
        )

        # The default formula: intercept, linear terms, and squared terms; no cross term.
        formula = NonlinearSurrogate().fit(training, response(training))
        formula_rmse = float(np.sqrt(np.mean((formula.predict(test).mean - truth) ** 2)))
        parameters = formula.parameters[0]
        # A failed formula fit uses the linear fallback: the intercept and the linear terms only.
        labels: tuple[str, ...] = ("b0", "b1 x1", "b2 x2")
        if not formula.used_fallback[0]:
            labels += ("b3 x1^2", "b4 x2^2")
        print(
            "Fitted formula parameters: "
            + ", ".join(
                f"{label} {value:.4f}" for label, value in zip(labels, parameters, strict=True)
            )
            + f"; linear fallback used: {formula.used_fallback[0]}",
            flush=True,
        )
        print(
            f"Nonlinear regression (quadratic, no cross term): test RMSE {formula_rmse:.4g} "
            f"(the smallest RMSE of any formula without interaction over the whole unit square "
            f"is 1/12 = {NO_INTERACTION_RMSE_BOUND:.4f})",
            flush=True,
        )

        # One hidden layer; the inputs also reach the output layer directly.
        network = CascadeForwardSurrogate(hidden_layer_sizes=(hidden_units,), rng=generator).fit(
            training, response(training)
        )
        network_rmse = float(np.sqrt(np.mean((network.predict(test).mean - truth) ** 2)))
        failure = network.fit_failures[0]
        status = "converged" if failure is None else f"stopped at a limit: {failure}"
        print(
            f"Cascade-forward network ({hidden_units} hidden neurons): test RMSE "
            f"{network_rmse:.4g}; fit {status}",
            flush=True,
        )
        print(
            "Both errors hold on the unit square only; they do not establish accuracy outside "
            "the region of the data.",
            flush=True,
        )
    return FormulaVersusNetworkResult(formula, network, formula_rmse, network_rmse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare a regression formula without cross term with a cascade-forward network and "
            "record the run below RESULTS in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display its INFO records.
    logging.basicConfig(level=logging.INFO)
    run(results_folder=None if arguments.no_save else "RESULTS")
