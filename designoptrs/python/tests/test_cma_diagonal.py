# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check diagonal covariance evidence in the native Python interface."""

import unittest

import numpy as np

from designoptrs import DesignBox, covariance_matrix_adaptation, optimize_population_domain
from designoptrs.contracts import CovarianceMatrixAdaptationOptions, FloatArray


def _sphere(point: FloatArray) -> float:
    """Return the squared distance to the origin."""
    return float(point @ point)


class DiagonalCovariance(unittest.TestCase):
    """Check both entry points that accept the covariance mode."""

    def test_covariance_shape_tracks_free_coordinates(self) -> None:
        """Both entry points return variance vectors and omit the fixed coordinate."""
        bounds = DesignBox([-1, 2, -1], [1, 2, 1])
        initial = [0.5, 2.0, 0.5]
        options: CovarianceMatrixAdaptationOptions = {
            "covariance": "diagonal",
            "max_iterations": 1,
        }
        plain = covariance_matrix_adaptation(_sphere, initial, bounds, options=options)
        domain = optimize_population_domain(
            "covariance-matrix-adaptation", _sphere, bounds, initial_mean=initial, options=options
        )
        for details in (plain["history"][0]["details"], domain["history"][0]["details"]):
            assert details is not None and details["kind"] == "covariance-matrix-adaptation"
            self.assertEqual(details["free_indices"], [0, 2])
            np.testing.assert_array_equal(details["starting_covariance"], [1.0, 1.0])
            self.assertEqual(details["covariance"].shape, (2,))
            self.assertTrue(np.all(details["covariance"] > 0))

    def test_unknown_covariance_is_rejected(self) -> None:
        """A misspelled option value cannot silently select full covariance."""
        with self.assertRaisesRegex(ValueError, "covariance"):
            covariance_matrix_adaptation(
                _sphere,
                [0.0],
                DesignBox([-1.0], [1.0]),
                options={"covariance": "sparse"},  # type: ignore[arg-type]
            )
