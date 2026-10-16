"""Check that example models reject complex inputs before real-valued conversion.

A complex value, even one with zero imaginary part, is outside the physical input domain.
Conversion to a real array would silently discard its type, so each model checks the raw input
first. Object arrays receive the same check.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from examples.application_examples.engineering_applications import (
    bead_slide_time,
    car_crash_2d,
    car_crash_5d,
)
from examples.application_examples.quadrotor_uav import (
    battery_cost,
    component_physical_feasibility,
    esc_cost,
    frame_cost,
    motor_cost,
    propeller_cost,
    quadrotor_uav_model,
    reference_design,
)
from examples.simple_examples.data_to_model_to_solution_space import noise_free_system
from examples.simple_examples.geometric_models import two_ellipses_requirement_space
from examples.simple_examples.point_optimization import himmelblau, weighted_paraboloid


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("object_dtype", [False, True])
@pytest.mark.parametrize(
    "model,width",
    [
        (lambda designs: car_crash_2d(designs, [1000.0, 0.5, 0.25, 10.0]), 2),
        (lambda designs: car_crash_5d(designs, 10.0), 5),
        (himmelblau, 2),
        (weighted_paraboloid, 4),
        (noise_free_system, 3),
        (frame_cost, 2),
        (motor_cost, 3),
        (esc_cost, 2),
        (battery_cost, 3),
        (propeller_cost, 3),
    ],
)
def test_physical_and_objective_examples_require_raw_real_designs(
    imaginary: float,
    object_dtype: bool,
    model: Callable[[object], object],
    width: int,
) -> None:
    """Complex inputs, including zero-imaginary object entries, must be rejected before
    conversion
    can remove their complex type.
    """
    values = np.full((1, width), complex(1.0, imaginary), dtype=object if object_dtype else complex)
    with pytest.raises(ValueError, match="real"):
        model(values)


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("object_dtype", [False, True])
def test_curve_height_counterpart_rejects_raw_complex_values(
    imaginary: float,
    object_dtype: bool,
) -> None:
    """A caller-provided curve rejects complex curve heights before real-valued conversion."""
    with pytest.raises(ValueError, match="real"):
        bead_slide_time(
            [
                lambda points: np.asarray(
                    1.0 - points + imaginary * 1j, dtype=object if object_dtype else complex
                )
            ],
            [1.0, 1.0, 9],
        )


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("object_dtype", [False, True])
def test_ellipse_parameters_require_raw_real_values(
    imaginary: float,
    object_dtype: bool,
) -> None:
    """Both ellipse definitions preserve complex-input validation."""
    parameters = np.array([[0, 0, 1, 1, 0]] * 2, dtype=object if object_dtype else complex)
    parameters[0, 0] = complex(0.0, imaginary)
    with pytest.raises(ValueError, match="system_parameters"):
        two_ellipses_requirement_space([[0.0, 0.0]], parameters)


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("object_dtype", [False, True])
def test_crash_and_bead_parameter_vectors_require_raw_real_values(
    imaginary: float,
    object_dtype: bool,
) -> None:
    """Complex shared physical parameters retain their type before conversion."""
    dtype = object if object_dtype else complex
    crash_parameters = np.array([1000.0, 0.5, 0.25, 10.0], dtype=dtype)
    crash_parameters[0] = complex(1000.0, imaginary)
    with pytest.raises(ValueError, match="system_parameters"):
        car_crash_2d([[100.0, 200.0]], crash_parameters)
    bead_parameters = np.array([1.0, 1.0, 9.0], dtype=dtype)
    bead_parameters[0] = complex(1.0, imaginary)
    with pytest.raises(ValueError, match="system_parameters"):
        bead_slide_time([lambda points: 1.0 - points], bead_parameters)


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
def test_crash_speed_and_quadrotor_payload_require_real_scalars(imaginary: float) -> None:
    """NumPy complex scalars must be rejected as an impact speed or payload."""
    with pytest.raises(ValueError, match="initial_vehicle_speed"):
        car_crash_5d([[100.0, 200.0, 1000.0, 0.5, 0.25]], np.complex128(complex(10.0, imaginary)))
    with pytest.raises(ValueError, match="payload_mass"):
        quadrotor_uav_model(reference_design(), np.complex128(complex(200.0, imaginary)))


@pytest.mark.parametrize("field", ["point", "normal"])
@pytest.mark.parametrize("imaginary", [0.0, 1.0])
def test_loaded_catalogue_facets_require_real_values(
    tmp_path: Path,
    field: str,
    imaginary: float,
) -> None:
    """Verify that component feasibility rejects complex points or normals in a catalogue file.

    A complex value, even one with zero imaginary part, is not a real catalogue value."""
    properties = ("kv", "peak_current_a", "mass_g")
    header = [f"point_{name}" for name in properties] + [f"normal_{name}" for name in properties]
    values = ["1.0"] * len(header)
    values[0 if field == "point" else len(properties)] = str(complex(1.0, imaginary))
    text = ",".join(header) + "\n" + ",".join(values) + "\n"
    (tmp_path / "motor_facets.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="nonnumeric"):
        component_physical_feasibility("motor", [[1.0, 1.0, 1.0]], data_folder=tmp_path)
