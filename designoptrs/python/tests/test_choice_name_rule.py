"""Protect the choice-name rule of the binding: ASCII letter case and `_` against `-` do not count."""

from __future__ import annotations

import json
import unittest

import numpy as np

from designoptrs import (
    DesignBox,
    ScheduledSelector,
    Surrogate,
    XRayDomain,
    optimize_gradient,
    optimize_population,
    pairwise_distances,
    scalarize,
    score_deficits,
)


class ChoiceNameRuleBehavior(unittest.TestCase):
    """Choice arguments match their canonical names under one rule, as in DesignOptPy."""

    def test_case_and_separator_variants_select_the_canonical_choice(self) -> None:
        """Case and separator variants of a choice name select the canonical choice, and a near miss fails."""
        first = np.array([[0.0, 0.0]])
        second = np.array([[3.0, 4.0]])
        canonical = pairwise_distances(first, second, metric="sqeuclidean")
        variant = pairwise_distances(first, second, metric="SqEuclidean")  # type: ignore[arg-type]
        np.testing.assert_array_equal(variant, canonical)
        # The squared Euclidean distance of (0, 0) and (3, 4) is 25.
        np.testing.assert_array_equal(canonical, np.array([[25.0]]))
        # The bad row [0.5, 2.0] has the worst-case score of its largest deficit, 2.
        labels, scores = score_deficits(
            np.array([[0.5, 2.0]]), bad_policy="Worst_Case"  # type: ignore[arg-type]
        )
        self.assertEqual(labels.tolist(), [False])
        self.assertEqual(scores.tolist(), [2.0])
        with self.assertRaises(ValueError):
            # A name with a space keeps the space under the rule, so it names no metric.
            pairwise_distances(first, second, metric="sq euclidean")  # type: ignore[arg-type]

    def test_gaussian_selector_variants_select_the_canonical_setting(self) -> None:
        """`LENGTH-SCALE` selects `length_scale` for `optimize_hyperparameters`, and a near miss lists the names."""
        designs = np.linspace(0.0, 1.0, 5)[:, None]
        responses = np.sin(3.0 * designs)
        means = []
        for selector in ("length_scale", "LENGTH-SCALE"):
            model = Surrogate("gaussian-process", options={  # type: ignore[arg-type]
                "kernel_candidates": None, "basis_candidates": None, "optimize_hyperparameters": selector})
            model.fit(designs, responses)
            means.append(model.predict([[0.3], [0.7]]).mean)
        np.testing.assert_array_equal(means[1], means[0])
        with self.assertRaisesRegex(
            ValueError, "optimize_hyperparameters must be one of 'all', 'auto', 'none', 'off', 'length_scale', "
            "'signal', 'noise', 'shape'; got 'length scale'"):
            Surrogate("gaussian-process", options={"optimize_hyperparameters": "length scale"})  # type: ignore[arg-type]

    def test_choice_errors_list_the_canonical_hyphenated_names(self) -> None:
        """An unknown choice raises an error that lists the canonical names, never their underscore spellings."""
        box = DesignBox([0.0], [1.0])
        cases = [
            (lambda: scalarize([[1.0]], aggregation="worst"),  # type: ignore[arg-type]
             "aggregation must be one of 'linear', 'quadratic', 'worst-case'; got 'worst'"),
            (lambda: ScheduledSelector("ray"),  # type: ignore[arg-type]
             "method must be one of 'random', 'line-search', 'optimal'; got 'ray'"),
            (lambda: ScheduledSelector("optimal", options={"nonconvergence": "skip"}),  # type: ignore[typeddict-item]
             "nonconvergence must be one of 'use-candidate', 'error'; got 'skip'"),
            (lambda: optimize_gradient("steepest-descent", lambda point: float(point[0] ** 2), [0.5], box,
                                       options={"line_search": {"kind": "armijo"}}),  # type: ignore[typeddict-item]
             "line_search.kind must be one of 'golden-section', 'backtracking-search', 'strong-wolfe-search', 'approximate-wolfe-search'; got 'armijo'"),
            (lambda: optimize_population("particle-swarm", lambda point: float(point[0]), box,
                                         options={"population": {"invalid_objective": "infinity"}}),  # type: ignore[typeddict-item]
             "invalid_objective must be one of 'error', 'positive-infinity', 'reject'; got 'infinity'"),
        ]
        for call, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, f"^{message}$"):
                call()

    def test_xray_configuration_json_reads_choice_values_under_the_rule(self) -> None:
        """The X-Ray configuration reader accepts respelled choice values and writes the canonical names."""
        domain = XRayDomain(DesignBox([0.0, 0.0], [1.0, 1.0]), DesignBox([0.2, 0.2], [0.4, 0.4]), ["performance"],
                            samples_per_pair=4)
        configuration = json.loads(domain.configuration_json)
        configuration["projection_view"] = "MATRIX"
        configuration["requirement_space"] = "omega1"
        loaded = json.loads(XRayDomain.from_json(json.dumps(configuration)).configuration_json)
        self.assertEqual(loaded["projection_view"], "matrix")
        self.assertEqual(loaded["requirement_space"], "Omega1")
        configuration["projection_view"] = "matrices"
        with self.assertRaisesRegex(ValueError, "expected one of 'normal', 'matrix'"):
            XRayDomain.from_json(json.dumps(configuration))


if __name__ == "__main__":
    unittest.main()
