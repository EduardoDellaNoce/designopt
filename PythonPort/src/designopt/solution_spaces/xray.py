"""Headless domain/session model for the Solution Space Box X-Ray workflow.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from .box import optimize_box
from .evaluation import DesignEvaluator
from .models import Box, BoxOptimizationResult, BoxSsoOptions, FloatArray
from .plotting import ProjectionEvaluation, evaluate_selective_projection


@dataclass(frozen=True, slots=True)
class DesignVariable:
    name: str
    lower: float
    upper: float
    box_lower: float
    box_upper: float
    display_name: str | None = None
    description: str = ""
    unit: str = ""

    def __post_init__(self) -> None:
        values = [self.lower, self.upper, self.box_lower, self.box_upper]
        if not self.name or not np.all(np.isfinite(values)):
            raise ValueError("design-variable name and bounds must be valid")
        if not self.lower <= self.box_lower <= self.box_upper <= self.upper:
            raise ValueError("solution-box bounds must lie inside design-space bounds")


@dataclass(frozen=True, slots=True)
class QuantityOfInterest:
    name: str
    lower: float = -np.inf
    upper: float = np.inf
    active: bool = True
    display_name: str | None = None
    description: str = ""
    unit: str = ""
    violation_color: tuple[float, float, float] = (0.85, 0.2, 0.2)
    violation_text: str = "violated"

    def __post_init__(self) -> None:
        if not self.name or np.isnan(self.lower) or np.isnan(self.upper) or self.lower > self.upper:
            raise ValueError("quantity-of-interest name and limits must be valid")
        if len(self.violation_color) != 3 or any(
            not 0 <= item <= 1 for item in self.violation_color
        ):
            raise ValueError("violation_color must be RGB values in [0, 1]")


@dataclass(frozen=True, slots=True)
class DesignParameter:
    name: str
    value: float
    display_name: str | None = None
    description: str = ""
    unit: str = ""


@dataclass(frozen=True, slots=True)
class XRayDomain:
    evaluator: DesignEvaluator
    variables: tuple[DesignVariable, ...]
    quantities_of_interest: tuple[QuantityOfInterest, ...] = ()
    parameters: tuple[DesignParameter, ...] = ()
    desired_pairs: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.variables:
            raise ValueError("at least one design variable is required")
        names = [item.name for item in self.variables]
        if len(names) != len(set(names)):
            raise ValueError("design-variable names must be unique")
        for pair in self.desired_pairs:
            indices_valid = all(0 <= index < len(names) for index in pair)
            if len(pair) != 2 or pair[0] == pair[1] or not indices_valid:
                raise ValueError("desired pairs must contain two distinct valid indices")

    @property
    def design_space(self) -> Box:
        return Box(
            np.asarray([item.lower for item in self.variables]),
            np.asarray([item.upper for item in self.variables]),
        )

    @property
    def solution_box(self) -> Box:
        return Box(
            np.asarray([item.box_lower for item in self.variables]),
            np.asarray([item.box_upper for item in self.variables]),
        )

    def with_solution_box(self, box: Box) -> XRayDomain:
        if box.dimension != len(self.variables):
            raise ValueError("solution box dimension differs from domain")
        variables = tuple(
            replace(variable, box_lower=float(box.lower[i]), box_upper=float(box.upper[i]))
            for i, variable in enumerate(self.variables)
        )
        return replace(self, variables=variables)


@dataclass(slots=True)
class XRaySession:
    domain: XRayDomain
    projections: tuple[ProjectionEvaluation, ...] = ()
    optimization: BoxOptimizationResult | None = None
    save_directory: Path | None = None

    def evaluate_projections(
        self,
        *,
        number_samples: int = 3_000,
        rng: np.random.Generator | None = None,
    ) -> tuple[ProjectionEvaluation, ...]:
        pairs = self.domain.desired_pairs or None
        self.projections = evaluate_selective_projection(
            self.domain.evaluator,
            self.domain.solution_box,
            self.domain.design_space,
            desired_pairs=pairs,
            number_samples=number_samples,
            rng=rng,
        )
        return self.projections

    def optimize(
        self,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | None = None,
    ) -> BoxOptimizationResult:
        self.optimization = optimize_box(
            self.domain.evaluator,
            self.domain.solution_box,
            self.domain.design_space,
            options=options,
            rng=rng,
        )
        self.domain = self.domain.with_solution_box(self.optimization.candidate_box)
        return self.optimization

    def export_npz(self, filename: str | Path) -> Path:
        path = Path(filename)
        data: dict[str, FloatArray] = {
            "design_space": self.domain.design_space.as_array(),
            "solution_box": self.domain.solution_box.as_array(),
        }
        for index, projection in enumerate(self.projections):
            data[f"projection_{index}_samples"] = projection.samples
            data[f"projection_{index}_score"] = projection.score
        save_archive = cast(Callable[..., None], np.savez_compressed)
        save_archive(path, **cast(dict[str, Any], data))
        return path
