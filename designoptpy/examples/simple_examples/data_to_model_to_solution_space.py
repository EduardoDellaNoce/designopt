# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Fit a surrogate to noisy data, search a solution box, and check it on the true system.

The check uses the noise-free system, so it measures how many designs of the box are good.

Generate reproducible measurements and cross-validate a linear fast-forward model.
Find a good seed with margin from the requirement
boundaries, then grow a box using the surrogate.
Draw separate validation samples and evaluate the noise-free system.

A call of :func:`run`, and also direct execution, prints the cross-validation error, the box, and
the validation result. It records this console output in a new
``RESULTS/data_to_model_to_solution_space/<timestamp>`` folder below the current folder.
``results_folder=None``, or the script option ``--no-save``, writes no file. The example draws no
figure.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from designoptpy.core.arrays import ImmutableArrayRecord, as_samples
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.point import MappedOptimizationResult, optimize_performance_score
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    FastForwardEvaluator,
    MappingEvaluator,
    SolutionSpacePurityEstimate,
    estimate_solution_space_purity,
    optimize_box,
)
from designoptpy.surrogate import CrossValidationResult, LinearSurrogate, cross_validate

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class DataToSolutionSpaceResult(ImmutableArrayRecord):
    """Store fitted-model checks, seed optimization, box search, and independent validation.

    Cross-validation evaluates predictions on withheld data.
    Separate noise-free samples estimate feasibility of the returned region.
    Solution Space Optimization (SSO) records the candidate box and sampled search history.

    Attributes
    ----------
    cross_validation : CrossValidationResult
        Fitted linear surrogate and its held-out prediction metrics.
    optimum : MappedOptimizationResult
        Point-optimization result used to seed the initially zero-volume box.
    solution_space : BoxOptimizationResult
        Final box Solution Space Optimization (SSO) result,
        including the candidate box and sampled trace.
    validation : SolutionSpacePurityEstimate
        Independent, uniformly sampled validation set of the candidate box, evaluated with
        the noise-free system. ``empirical_purity`` is the fraction whose measures satisfy
        both performance intervals, and ``purity_interval`` its 95 percent Wilson interval.
    """

    cross_validation: CrossValidationResult
    optimum: MappedOptimizationResult
    solution_space: BoxOptimizationResult
    validation: SolutionSpacePurityEstimate


def noise_free_system(designs: FloatArray) -> FloatArray:
    """Return two affine performance measures for each three-variable design.

    An affine measure combines a constant with weighted design variables.
    The two different weight vectors constrain different directions in design space.

    Parameters
    ----------
    designs : ndarray of shape (n_samples, 3)
        Design matrix with one sample per row. Columns are the three independent design
        variables; the example treats them as dimensionless.

    Returns
    -------
    ndarray of shape (n_samples, 2)
        Noise-free performance measures. The two columns use different affine
        combinations so that feasibility constrains different design-space
        directions.

    Raises
    ------
    ValueError
        If ``designs`` is not a two-dimensional, three-column matrix.
    """

    samples = as_samples(designs, name="designs")
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError("designs must be a sample-major matrix with three columns")
    return np.column_stack(
        (
            1.0 + 0.8 * samples[:, 0] + 0.25 * samples[:, 1] - 0.2 * samples[:, 2],
            1.0 - 0.3 * samples[:, 0] + 0.7 * samples[:, 1] + 0.4 * samples[:, 2],
        )
    )


def training_data(
    *,
    number_samples: int = 80,
    noise_standard_deviation: float = 0.025,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray]:
    """Return uniformly sampled designs and noisy affine system measurements.

    Sample the cube ``[-1, 1] ** 3``. Add independent zero-mean Gaussian noise to each measure.
    The supplied generator controls both design samples and measurement noise.

    Parameters
    ----------
    number_samples : int, default=80
        Number of design rows to generate. At least four are required.
    noise_standard_deviation : float, default=0.025
        Nonnegative standard deviation of the additive measure noise.
    rng : numpy.random.Generator
        Random generator used for both uniform designs and measurement noise.
        Passing it explicitly makes the complete workflow reproducible.

    Returns
    -------
    designs : ndarray of shape (number_samples, 3)
        Uniformly sampled design variables.
    measures : ndarray of shape (number_samples, 2)
        Corresponding noisy system measures.

    Raises
    ------
    ValueError
        If the sample count is below four or the noise standard deviation is
        negative or NaN (not a number) or infinite.

    Notes
    -----
    An affine response is a weighted sum of coordinates plus a constant. Gaussian noise
    follows a normal distribution.
    """

    if (
        isinstance(number_samples, bool)
        or not isinstance(number_samples, (int, np.integer))
        or number_samples < 4
    ):
        raise ValueError("number_samples must be an integer of at least four")
    if not np.isfinite(noise_standard_deviation) or noise_standard_deviation < 0:
        raise ValueError("noise_standard_deviation must be nonnegative and finite")
    designs = rng.uniform(-1.0, 1.0, size=(number_samples, 3))
    measures = noise_free_system(designs) + rng.normal(
        scale=noise_standard_deviation,
        size=(number_samples, 2),
    )
    return designs, measures


def run(
    *,
    rng: np.random.Generator | int | None = 4,
    sso_iterations: int = 8,
    sso_samples: int = 200,
    validation_samples: int = 5_000,
    number_training_samples: int = 80,
    noise_standard_deviation: float = 0.025,
    cross_validation_folds: int = 5,
    results_folder: str | Path | None = "RESULTS",
) -> DataToSolutionSpaceResult:
    """Generate measurements, fit a model, search a box, validate it, and print the results.

    Cross-validate a linear surrogate and optimize a
    good seed with margin from requirement limits.
    Use Solution Space Optimization (SSO) to grow a box from that seed.
    SSO is stochastic: it uses random samples and choices.
    Check new samples against the noise-free system rather than the learned surrogate.
    The purity estimates sampled feasibility and does
    not prove robust feasibility throughout the box.
    The function prints the cross-validation root-mean-square error (RMSE), the box bounds,
    the validation purity, and its interval.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None, default=4
        Source of the single random number generator (RNG) shared by data generation,
        cross-validation, SSO, and independent validation, converted once by
        ``numpy.random.default_rng``. An integer seed gives a reproducible run, a Generator
        is used directly and advances, and None draws fresh operating-system entropy.
    sso_iterations : int, default=8
        Total number of box-optimization iterations. Half are assigned to
        exploration and the remainder to consolidation.
    sso_samples : int, default=200
        Candidate samples evaluated during each SSO iteration.
    validation_samples : int, default=5000
        Uniform samples drawn from the final candidate box for the independent
        noise-free purity estimate.
    number_training_samples : int, default=80
        At least four uniformly sampled design rows for fitting and cross-validation.
    noise_standard_deviation : float, default=0.025
        Nonnegative standard deviation of independent measurement noise.
    cross_validation_folds : int, default=5
        Number of held-out observation groups used to compare predictions with data.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/data_to_model_to_solution_space/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call. None writes no file.

    Returns
    -------
    DataToSolutionSpaceResult
        Cross-validation, seed optimization, box optimization, and validation
        results. The accepted interval for both measures is ``[0.70, 1.30]``.

    Raises
    ------
    TypeError, ValueError
        If ``validation_samples`` is not a positive integer. This check runs before the run
        folder is created, so an invalid count writes no file.

    Notes
    -----
    The purity is a Monte Carlo estimate, not a proof of robust feasibility.
    :func:`designoptpy.sso.estimate_solution_space_purity` reports it with a 95 percent Wilson
    score interval, which states the finite-sample uncertainty of the estimate.

    Cross-validation assesses predictions on observation groups withheld from their
    corresponding training fits.
    ``rng`` sets the random-generator initial state. Monte Carlo validation estimates
    use random samples.
    """
    if isinstance(validation_samples, bool) or not isinstance(validation_samples, int):
        raise TypeError("validation_samples must be a positive integer")
    if validation_samples <= 0:
        raise ValueError("validation_samples must be a positive integer")
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("data_to_model_to_solution_space", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        generator = np.random.default_rng(rng)
        designs, measures = training_data(
            number_samples=number_training_samples,
            noise_standard_deviation=noise_standard_deviation,
            rng=generator,
        )
        cross_validation = cross_validate(
            LinearSurrogate,
            designs,
            measures,
            data_validation_partition=cross_validation_folds,
            rng=generator,
        )
        lower_limits = np.array([0.70, 0.70])
        upper_limits = np.array([1.30, 1.30])
        evaluator = FastForwardEvaluator(
            performance_model=cross_validation.model,
            performance_lower=lower_limits,
            performance_upper=upper_limits,
            physical_default_deficit=-1.0,
        )
        design_space = Box(np.full(3, -1.0), np.full(3, 1.0))
        optimum = optimize_performance_score(
            evaluator,
            np.zeros(3),
            design_space.lower,
            design_space.upper,
        )
        initial_box = Box(optimum.design, optimum.design)
        solution_space = optimize_box(
            evaluator,
            initial_box,
            design_space,
            options=BoxSsoOptions(
                number_samples=sso_samples,
                maximum_iterations=sso_iterations,
                maximum_exploration_iterations=sso_iterations // 2,
                maximum_consolidation_iterations=sso_iterations - sso_iterations // 2,
                logging_level="off",
            ),
            rng=generator,
        )
        # Validate with the noise-free system, not the learned surrogate: fresh uniform draws
        # from the returned box, their accepted fraction, and its 95 percent Wilson interval.
        true_system = MappingEvaluator(
            noise_free_system,
            performance_lower=lower_limits,
            performance_upper=upper_limits,
        )
        validation = estimate_solution_space_purity(
            true_system,
            solution_space.candidate_box,
            solution_space.candidate_box,
            validation_samples,
            rng=generator,
        )
        assert validation is not None
        print("cross-validation RMSE", cross_validation.metrics.rmse)
        print("solution box")
        print(solution_space.candidate_box.as_array())
        print(f"independent noise-free purity: {validation.empirical_purity:.4f}")
        print(f"95 percent Wilson interval: {validation.purity_interval}")
    return DataToSolutionSpaceResult(
        cross_validation,
        optimum,
        solution_space,
        validation,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Fit a surrogate to noisy data, search a solution box, and record the run below "
            "RESULTS in the current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    run(results_folder=None if parser.parse_args().no_save else "RESULTS")
