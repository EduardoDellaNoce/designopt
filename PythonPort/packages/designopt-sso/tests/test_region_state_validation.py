"""Test strict read-only candidate-region value objects.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import unittest

import numpy as np

from designopt.sso.regions import ComponentLayout, CornerCut, PlanarCut


class StateValidationRemediationTests(unittest.TestCase):
    """Reject lossy geometry inputs and protect accepted array snapshots."""

    def test_component_layout_rejects_lossy_or_incomplete_inputs(self) -> None:
        """Indices and dimensions are validated before integer conversion."""

        with self.assertRaisesRegex(ValueError, "finite nonnegative integers"):
            ComponentLayout((np.array([0.9]), np.array([1.1])), 2)
        with self.assertRaisesRegex(ValueError, "positive non-Boolean integer"):
            ComponentLayout((np.array([0]),), True)
        with self.assertRaisesRegex(ValueError, "positive non-Boolean integer"):
            ComponentLayout((np.array([0]),), 1.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "missing"):
            ComponentLayout((np.array([0]),), 2)

    def test_component_layout_stores_read_only_snapshots(self) -> None:
        """Caller aliases and returned arrays cannot change a read-only layout."""

        source = np.array([0, 1])
        layout = ComponentLayout((source,), 2)
        source[0] = 1
        np.testing.assert_array_equal(layout.indices[0], [0, 1])
        self.assertFalse(layout.indices[0].flags.writeable)
        with self.assertRaises(ValueError):
            layout.indices[0][0] = 1

    def test_planar_cut_rejects_degenerate_geometry_and_is_immutable(self) -> None:
        """Planar cuts require finite vectors and a nonzero inward normal."""

        for normal in (np.zeros(2), np.array([np.nan, 1.0]), np.array([np.inf, 1.0])):
            with self.subTest(normal=normal), self.assertRaisesRegex(ValueError, "inward_normal"):
                PlanarCut(np.zeros(2), normal, np.ones(2))
        with self.assertRaisesRegex(ValueError, "anchor"):
            PlanarCut(np.array([np.nan]), np.ones(1), np.ones(1))
        with self.assertRaisesRegex(ValueError, "normalization"):
            PlanarCut(np.zeros(1), np.ones(1), np.array([np.inf]))

        anchor = np.array([0.0, 1.0])
        normal = np.array([1.0, -1.0])
        cut = PlanarCut(anchor, normal, np.ones(2))
        anchor[:] = 5.0
        normal[:] = 5.0
        np.testing.assert_allclose(cut.anchor, [0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(cut.inward_normal, [1.0, -1.0], atol=1e-12)
        self.assertFalse(cut.anchor.flags.writeable)
        self.assertFalse(cut.inward_normal.flags.writeable)
        self.assertFalse(cut.normalization.flags.writeable)

    def test_corner_cut_requires_boolean_directions_and_is_immutable(self) -> None:
        """Numeric truthiness cannot silently choose a corner orientation."""

        with self.assertRaisesRegex(TypeError, "Boolean"):
            CornerCut(np.zeros(2), np.array([0, 1]))
        with self.assertRaisesRegex(ValueError, "anchor"):
            CornerCut(np.array([np.nan]), np.array([True]))

        anchor = np.array([0.0, 1.0])
        direction = np.array([True, False])
        cut = CornerCut(anchor, direction)
        anchor[:] = 5.0
        direction[:] = False
        np.testing.assert_allclose(cut.anchor, [0.0, 1.0], atol=1e-12)
        np.testing.assert_array_equal(cut.corner_direction, [True, False])
        self.assertFalse(cut.anchor.flags.writeable)
        self.assertFalse(cut.corner_direction.flags.writeable)


if __name__ == "__main__":
    unittest.main()
