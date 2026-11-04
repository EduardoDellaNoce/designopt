"""Protect runtime generic-class identity, typed metadata, and visible native default values."""

from __future__ import annotations

from inspect import signature
from typing import assert_type
import unittest

import numpy as np

from designopt_rust import (
    CallableMapping, DesignBox, GridResponse, LearningEvaluation, MappingPrediction,
    MappingResult, MeasureOutput, SurrogateMapping, closest_points_with_different_labels,
    grown_initial_sampling_region,
)


class PublicSignatureBehavior(unittest.TestCase):
    """Keep introspection and static metadata parameters aligned with unchanged runtime behavior."""

    def test_generic_subscriptions_return_the_same_runtime_class_and_keep_metadata_types(self) -> None:
        """Single- and two-parameter subscriptions preserve runtime identity and useful typed records."""
        self.assertIs(GridResponse[str], GridResponse)
        self.assertIs(MappingResult[str], MappingResult)
        self.assertIs(MeasureOutput[str], MeasureOutput)
        self.assertIs(MappingPrediction[str], MappingPrediction)
        self.assertIs(LearningEvaluation[str], LearningEvaluation)
        self.assertIs(CallableMapping[str, int], CallableMapping)
        self.assertIs(SurrogateMapping[str, int], SurrogateMapping)
        result_class = MappingResult.__class_getitem__(str)
        assert_type(result_class, type[MappingResult[str]])
        self.assertIs(result_class, MappingResult)
        mapping_class = CallableMapping.__class_getitem__((str, int))
        assert_type(mapping_class, type[CallableMapping[str, int]])
        self.assertIs(mapping_class, CallableMapping)
        record = result_class(0, metadata="source")
        assert_type(record.metadata, str | None)
        self.assertEqual(record.metadata, "source")

    def test_inspected_defaults_match_omitted_and_explicit_native_controls(self) -> None:
        """Visible defaults 1000000 and 0.1 describe the same existing computations as explicit values."""
        closest_signature = signature(closest_points_with_different_labels)
        self.assertEqual(closest_signature.parameters["maximum_pairwise_distances"].default, 1_000_000)
        growth_signature = signature(grown_initial_sampling_region)
        self.assertEqual(growth_signature.parameters["growth"].default, 0.1)
        samples = np.array([[0.0], [0.4], [1.0]])
        labels = np.array([True, False, True])
        omitted = closest_points_with_different_labels(samples, labels)
        explicit = closest_points_with_different_labels(samples, labels, maximum_pairwise_distances=1_000_000)
        np.testing.assert_array_equal(omitted["selected"], explicit["selected"])
        self.assertEqual(omitted["pairwise_evaluations"], explicit["pairwise_evaluations"])
        domain = DesignBox([0.0], [1.0])
        initial = DesignBox([0.4], [0.6])
        default_region = grown_initial_sampling_region(domain, initial)
        explicit_region = grown_initial_sampling_region(domain, initial, growth=0.1)
        np.testing.assert_array_equal(default_region.lower, explicit_region.lower)
        np.testing.assert_array_equal(default_region.upper, explicit_region.upper)


if __name__ == "__main__":
    unittest.main()
