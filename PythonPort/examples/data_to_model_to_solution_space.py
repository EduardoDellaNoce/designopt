"""Train a surrogate from noisy data and use it to find a solution space.

It generates reproducible noisy measurements, audits a linear fast-forward model with
cross-validation, finds a high-margin feasible seed, grows a box solution space using the
surrogate, and independently checks that box against the noise-free system.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.geometry import Box
from designopt.solution_spaces import (
    BoxOptimizationResult,
    BoxSsoOptions,
    FastForwardEvaluator,
    optimize_box,
)
from designopt.surrogates import CrossValidationResult, LinearSurrogate, cross_validate
from transparent_optimization import MappedOptimizationResult, optimize_performance_score

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DataToSolutionSpaceResult:
    """Model validation, feasible seed, solution box, and independent purity."""

    cross_validation: CrossValidationResult
    optimum: MappedOptimizationResult
    solution_space: BoxOptimizationResult
    validation_purity: float


def noise_free_system(designs: FloatArray) -> FloatArray:
    """Evaluate two positive affine measures for sample-major designs."""

    samples = np.asarray(designs, dtype=np.float64)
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
    """Generate reproducible noisy design/measure training matrices."""

    if isinstance(number_samples, bool) or number_samples < 4:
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
    seed: int = 4,
    sso_iterations: int = 8,
    sso_samples: int = 200,
    validation_samples: int = 5_000,
) -> DataToSolutionSpaceResult:
    """Execute the complete data-to-model-to-solution-space workflow."""

    generator = np.random.default_rng(seed)
    designs, measures = training_data(rng=generator)
    cross_validation = cross_validate(
        LinearSurrogate,
        designs,
        measures,
        n_folds=5,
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
    validation_designs = generator.uniform(
        solution_space.candidate_box.lower,
        solution_space.candidate_box.upper,
        size=(validation_samples, design_space.dimension),
    )
    validation_measures = noise_free_system(validation_designs)
    is_valid = np.all(
        (validation_measures >= lower_limits) & (validation_measures <= upper_limits),
        axis=1,
    )
    return DataToSolutionSpaceResult(
        cross_validation,
        optimum,
        solution_space,
        float(np.mean(is_valid)),
    )


if __name__ == "__main__":
    result = run()
    print("cross-validation RMSE", result.cross_validation.metrics.rmse)
    print("solution box")
    print(result.solution_space.candidate_box.as_array())
    print(f"independent noise-free purity: {result.validation_purity:.4f}")
