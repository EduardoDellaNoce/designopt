"""Protect the measure-index selection and the construction-time model checks of SurrogateMapping."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.typing import NDArray

from designoptrs import MappingPrediction, SurrogateMapping

FloatArray = NDArray[np.float64]


def two_columns(rows: FloatArray) -> MappingPrediction[None]:
    """Predict two columns per row: the first coordinate and ten times it."""
    return MappingPrediction(np.hstack((rows[:, :1], 10.0 * rows[:, :1])), None)


class SurrogateMappingControls(unittest.TestCase):
    """Check that the measure indices reach the native response and that model requirements raise at construction."""

    def test_measure_index_selects_columns_and_requires_its_model(self) -> None:
        """A measure index selects and repeats prediction columns; a range or index without a model raises.

        Regression: `performance_measure_index` is missing, or the requirement check runs only at the first
        response instead of at construction as in DesignOptPy.
        """
        mapping = SurrogateMapping[None, None](performance_model=two_columns, performance_measure_index=[1, 0, 1])
        result = mapping.response([[0.5]])
        assert result.performance is not None
        np.testing.assert_array_equal(result.performance, [[5.0, 0.5, 5.0]])
        with self.assertRaisesRegex(ValueError, "performance_measure_index requires a performance model"):
            SurrogateMapping[None, None](default_performance=[1.0], performance_measure_index=[0])
        with self.assertRaisesRegex(ValueError, "feasibility_trusted_range requires a feasibility model"):
            SurrogateMapping[None, None](feasibility_trusted_range=[[0.0], [1.0]])
        with self.assertRaisesRegex(ValueError, "nonempty index vector"):
            SurrogateMapping[None, None](performance_model=two_columns, performance_measure_index=[])


if __name__ == "__main__":
    unittest.main()
