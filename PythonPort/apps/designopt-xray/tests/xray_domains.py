"""Build the small controlled X-Ray domains that several application test files share.

Each domain has literal bounds, two or three variables, and a few samples per projection, so a
controller starts quickly without a display. Raw-measure domains return physical quantities
that the domain converts with its requirement limits. RadialDeficits returns already-normalized
deficits instead.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from designopt.core import DesignEvaluation
from designopt.core.geometry import Box
from designopt.sso.xray import (
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRaySession,
)
from designopt.xray import XRayController, create_xray_gui


class RadialDeficits:
    """Supply a controlled normalized radial deficit without physical constraints.

    The squared radius minus 0.5 is accepted at or below zero. Its boundary is radius sqrt(0.5).
    These are already-normalized deficits. The domain therefore omits raw-measure limit conversion.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return one radial deficit per design and an empty physical-feasibility channel.

        Each sample row contributes the sum of its squared coordinates minus 0.5.
        The zero-column physical array declares no separate physical requirements.
        """
        performance = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(performance, np.empty((samples.shape[0], 0)))


def metadata_variables() -> tuple[DesignVariable, ...]:
    """Return two nested intervals with different units and display metadata.

    The outer intervals define projection distance scaling. Inner intervals provide editable
    solution bounds. The first unit and second display-name override exercise record metadata.
    """
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def editing_controller(tmp_path: Path) -> XRayController:
    """Create a controller with editable bounds, requirements, and parameters.

    The domain uses RadialDeficits, twelve seeded samples per projection, and tmp_path as the
    save directory.
    """
    domain = XRayDomain(
        RadialDeficits(),
        metadata_variables(),
        (QuantityOfInterest("q", lower=-1.0, upper=0.5),),
        (DesignParameter("p", 1.0),),
        number_samples_per_plot=12,
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    return create_xray_gui(domain, runtime, show=False, rng=np.random.default_rng(4))


def zero_measure_domain() -> XRayDomain:
    """Create a unit-box domain whose raw measure 0 satisfies the upper limit 1 everywhere."""
    return XRayDomain(
        lambda x: np.zeros((len(x), 1)),
        (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
        (QuantityOfInterest("q", upper=1.0),),
        number_samples_per_plot=2,
    )


def constant_measure_domain() -> XRayDomain:
    """Create a unit-box domain whose raw measure 0.25 satisfies the upper limit 0.5 everywhere."""
    return XRayDomain(
        lambda samples: np.full((len(samples), 1), 0.25),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
    )


def corner_samples(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return two literal unit-box rows for selection, independent of random draws."""
    return np.array([[0.25, 0.25], [0.75, 0.75]])


def parameter_measure(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Return the shared parameter as one raw quantity per sample."""
    return np.full((len(samples), 1), parameters[0])


def parameter_domain() -> XRayDomain:
    """Build a two-row projection whose raw quantity changes after a parameter edit.

    The rows are corner_samples, and the raw quantity equals the parameter p = 0.25.
    """
    return XRayDomain(
        parameter_measure,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=0.5),),
        (DesignParameter("p", 0.25),),
        number_samples_per_plot=2,
        sampling_method=corner_samples,
    )


def mixed_unit_domain() -> XRayDomain:
    """Use different variable units and two independently controllable requirements.

    The projections (0, 1) and (1, 2) share the variable y, whose range 100 to 200 differs from
    the unit-scale ranges of x and z.
    """
    return XRayDomain(
        lambda samples: np.zeros((len(samples), 2)),
        (
            DesignVariable("x", -1, 1, -0.5, 0.5),
            DesignVariable("y", 100, 200, 120, 180),
            DesignVariable("z", 0, 1, 0.2, 0.8),
        ),
        (QuantityOfInterest("q0", upper=1), QuantityOfInterest("q1", upper=1)),
        desired_pairs=((0, 1), (1, 2)),
        number_samples_per_plot=2,
    )
