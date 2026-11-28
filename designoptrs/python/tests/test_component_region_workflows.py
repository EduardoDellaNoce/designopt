"""Protect native region membership, phase planning, evidence ownership, and callback failures."""

from __future__ import annotations

import unittest
from collections.abc import Generator
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designoptrs import (
    CandidateRegion, ComponentLayout, DesignBox, DesignEvaluation,
    component_phase_iterations, component_sso_defaults, estimate_region_measure,
    initialize_component_regions, optimize_components, sample_individual_feasible, sample_region,
    trim_components,
)

from designoptrs import (
    RegionMetadata, RegionRegistry, analytical_region, common_bounds, dynamic_region, find_common_design,
    apply_dynamic_trimmings, dynamic_region_with_evidence, dynamic_subset_evidence,
    dynamic_trimming_candidates, group_regions, initialize_dynamic_region, region_metadata,
    trim_components_with_strategies,
)
from designoptrs.contracts import (
    ComponentCutDiagnostic, ComponentCutMeasureQuery, ComponentIterationRecord, ComponentMeasureReply,
    ComponentPassDiagnostic, ComponentTrimmerOutput, ComponentTrimmerRequest, ComponentTrimmingControls,
    ComponentTrimmingOptions, DynamicGeometryEvidence, DynamicProviderProposal, PlanarCutTag,
    DynamicRegionSnapshot, DynamicSubsetEvidence, GeometryWorkPolicy, RegionClassification,
    RegionJson, RegionSamplingOptions, RegionSamplingResult,
)

FloatArray = NDArray[np.float64]


def accepted_rows(samples: FloatArray) -> DesignEvaluation:
    """Return inactive performance requirements and an absent physical group for each row."""
    return DesignEvaluation(np.full((len(samples), 1), -np.inf), np.empty((len(samples), 0)))


class ComponentRegionBehavior(unittest.TestCase):
    """Check mathematical membership and native workflow signals through the public interface."""

    def test_planar_and_corner_boundaries_keep_their_native_inequalities(self) -> None:
        """A planar boundary is inclusive; an open removed corner keeps its anchor faces."""
        domain = DesignBox([0.0, 0.0], [1.0, 1.0])
        anchor = np.array([0.5, 0.0])
        planar = CandidateRegion.planar(domain, [(anchor, [1.0, 0.0], [1.0, 1.0])])
        anchor[:] = 99.0
        np.testing.assert_array_equal(planar.contains([[0.5, 0.9], [0.4, 0.9]]), [True, False])
        # The exact area belongs to the explicitly initialized unit envelope.
        corner = CandidateRegion.corner_removal(domain, [([0.5, 0.5], [True, True])], candidate=domain)
        np.testing.assert_array_equal(corner.contains([[0.5, 0.8], [0.8, 0.8]]), [True, False])
        estimate = estimate_region_measure(corner)
        self.assertEqual(estimate["value"], 0.75)
        self.assertTrue(estimate["exact"])
        self.assertIsNone(estimate["inside_count"])
        empty = corner.classify(np.empty((0, 2)))
        self.assertEqual(empty["is_inside"].shape, (0,))
        self.assertEqual(empty["is_inside"].dtype, np.dtype(bool))
        self.assertEqual(empty["score"].dtype, np.dtype(np.float64))

    def test_incremental_planar_vertices_give_the_enumerated_geometry_change(self) -> None:
        """Both planar vertex methods give the same convex change, and an unknown method name is rejected.

        Regression: the bindings did not accept the native `planar_vertex_method` geometry option.
        """
        domain = DesignBox([0.0, 0.0], [1.0, 1.0])
        first = CandidateRegion.planar(domain, [([0.5, 0.0], [1.0, 1.0], [1.0, 1.0])])
        second = CandidateRegion.planar(domain, [([0.6, 0.0], [1.0, 1.0], [1.0, 1.0])])
        enumerated = first.geometry_change(second)
        incremental = first.geometry_change(second, geometry_work={"planar_vertex_method": "incremental"})
        self.assertTrue(incremental["complete"])
        self.assertEqual(incremental["metric"], "convex-hausdorff")
        self.assertEqual(incremental["change"], enumerated["change"])
        with self.assertRaises(ValueError):
            first.geometry_change(second, geometry_work=cast(GeometryWorkPolicy, {"planar_vertex_method": "random"}))

    def test_common_bounds_intersect_regions_or_certify_no_shared_design(self) -> None:
        """Common bounds are the intersection of the membership boxes, and None when it is empty.

        Regression: the extension had no common_bounds, although native Rust and Python have it.
        """
        domain = DesignBox([-1.0], [2.0])
        first = CandidateRegion.box_region(domain, DesignBox([-1.0], [1.0]))
        second = CandidateRegion.box_region(domain, DesignBox([-0.9], [1.1]))
        bounds = common_bounds([first, second])
        assert bounds is not None
        np.testing.assert_array_equal(bounds.lower, [-0.9])
        np.testing.assert_array_equal(bounds.upper, [1.0])
        apart = CandidateRegion.box_region(domain, DesignBox([1.5], [2.0]))
        self.assertIsNone(common_bounds([first, apart]))

    def test_exhausted_proposal_cap_raises_without_a_partial_sample(self) -> None:
        """Protect the exhausted-cap signal: the sampler raises an error and returns no partial sample."""
        region = CandidateRegion.box_region(DesignBox([0.0], [1.0]))
        with self.assertRaises(RuntimeError):
            sample_region(region, 3, options={"maximum_evaluations": 0})
        with self.assertRaises(TypeError):
            sample_region(region, cast(int, True))
        with self.assertRaises(TypeError):
            ComponentLayout([[cast(int, True)]], 1)

    def test_hull_trial_workers_keep_the_serial_trim(self) -> None:
        """Three workers for hull trials give the trim of one worker, and zero workers raise ValueError.

        Protects `ComponentTrimmingOptions.workers` against changed regions, counts, or statuses.
        """
        layout = ComponentLayout([[0, 1], [2, 3]], 4)
        domain = DesignBox(np.zeros(4), np.ones(4))
        regions = initialize_component_regions(domain, domain, layout, ["convex-hull", "convex-hull"])
        rows = np.arange(60)
        samples = np.column_stack([((rows * (7 + 2 * j) + 3 * j) % 61) / 61.0 for j in range(4)])
        first = (samples[:, 0] - 0.5) ** 2 + (samples[:, 1] - 0.5) ** 2 - 0.12
        second = (samples[:, 2] - 0.5) ** 2 + (samples[:, 3] - 0.5) ** 2 - 0.12
        score = np.maximum(first, second)
        acceptable = score <= 0.0
        useful = np.ones(rows.size, dtype=bool)
        serial = trim_components(regions, layout, samples, acceptable, useful, score, seed=3)
        parallel = trim_components(regions, layout, samples, acceptable, useful, score,
                                   options={"workers": 3}, seed=3)
        np.testing.assert_array_equal(serial["is_inside"], parallel["is_inside"])
        for name in ("measure", "retained_viable", "residual_exclusions", "passes_completed",
                     "candidates_evaluated", "search_complete", "status", "unavailable_trials",
                     "shortcut_trials", "rank_deficient_trials"):
            self.assertEqual(serial[name], parallel[name])
        with self.assertRaises(ValueError):
            trim_components(regions, layout, samples, acceptable, useful, score, options={"workers": 0})

    def test_layout_preserves_local_order_and_phase_counts_use_native_resolution(self) -> None:
        """A complete reordered layout samples full rows; omitted phase counts resolve to 20 and 20."""
        layout = ComponentLayout([[1], [0]], 2)
        domain = DesignBox([0.0, 10.0], [1.0, 11.0])
        regions = initialize_component_regions(domain, domain, layout)
        self.assertEqual(layout.indices, [[1], [0]])
        self.assertEqual(component_phase_iterations(), (20, 20))
        defaults = component_sso_defaults()
        self.assertIsNone(defaults["maximum_exploration_iterations"])
        self.assertIsNone(defaults["maximum_consolidation_iterations"])
        sample = sample_individual_feasible(regions, layout, 4, seed=3)
        self.assertTrue(np.all(domain.contains(sample["samples"])))
        self.assertEqual(sample["samples"].shape, (4, 2))
        self.assertEqual(sample["termination"], "complete")

    def test_custom_base_sampler_draws_the_component_proposals(self) -> None:
        """Protect the sampler keyword of sample_individual_feasible and sample_all_feasible.

        A base sampler that returns the midpoint of each proposal box decides every proposal, so every sample is
        that midpoint. It receives a DesignBox, the count, and an integer seed. A row outside the box raises
        ValueError, and the sampler exception keeps its identity. Regression: the keyword is ignored, or the
        proposals bypass the native containment check.
        """
        from designoptrs import sample_all_feasible

        layout = ComponentLayout([[0], [1]], 2)
        domain = DesignBox([0.0, 10.0], [1.0, 12.0])
        regions = initialize_component_regions(domain, domain, layout)
        requests: list[tuple[int, int]] = []

        def midpoint(bounds: DesignBox, count: int, seed: int) -> FloatArray:
            """Return the box midpoint count times and record the request."""
            self.assertIsInstance(seed, int)
            requests.append((len(bounds.lower), count))
            return np.tile((bounds.lower + bounds.upper) / 2.0, (count, 1))

        individual = sample_individual_feasible(regions, layout, 3, seed=1, sampler=midpoint)
        np.testing.assert_array_equal(individual["samples"], np.tile([0.5, 11.0], (3, 1)))
        self.assertTrue(requests and all(width == 1 for width, _ in requests))
        requests.clear()
        joint = sample_all_feasible(regions, layout, 3, seed=1, sampler=midpoint)
        np.testing.assert_array_equal(joint["samples"], np.tile([0.5, 11.0], (3, 1)))
        self.assertTrue(requests and all(width == 2 for width, _ in requests))

        def outside(bounds: DesignBox, count: int, seed: int) -> FloatArray:
            """Return rows above the upper bound of the box."""
            del seed
            return np.tile(bounds.upper + 1.0, (count, 1))

        with self.assertRaisesRegex(ValueError, "within the proposal box"):
            sample_individual_feasible(regions, layout, 2, sampler=outside)
        original = LookupError("original base sampler failure")

        def failing(bounds: DesignBox, count: int, seed: int) -> FloatArray:
            """Raise one original exception."""
            raise original

        with self.assertRaises(LookupError) as caught:
            sample_all_feasible(regions, layout, 2, sampler=failing)
        self.assertIs(caught.exception, original)

    def test_component_diagnostics_keep_infinity_zero_axes_and_owned_callback_arrays(self) -> None:
        """Inactive deficits remain negative infinity; callback edits cannot alter retained native samples."""
        domain = DesignBox([0.0], [1.0])
        layout = ComponentLayout([[0]], 1)
        regions = initialize_component_regions(domain, domain, layout)
        received: list[FloatArray] = []

        def evaluator(samples: FloatArray) -> DesignEvaluation:
            """Retain callback storage and return one inactive requirement per requested row."""
            received.append(samples)
            return accepted_rows(samples)

        result = optimize_components(evaluator, regions, domain, layout, options={
            "number_samples": 3, "maximum_exploration_iterations": 1,
            "maximum_consolidation_iterations": 0, "shape_exploration": None,
            "use_padding": False, "apply_leanness": "never", "retain_samples": True,
            "retain_evaluations": True, "retain_regions": True,
        }, seed=4)
        self.assertEqual(result["evaluated_rows"], 3)
        self.assertEqual(result["evaluation_batches"], 1)
        self.assertEqual(result["n_iterations"], 1)
        evaluation = result["iterations"][0]["evaluation"]
        self.assertIsNotNone(evaluation)
        assert evaluation is not None
        self.assertTrue(np.all(np.isneginf(evaluation.performance_deficit)))
        self.assertEqual(evaluation.physical_feasibility_deficit.shape, (3, 0))
        samples = result["iterations"][0]["samples"]
        assert samples is not None
        before = samples.copy()
        received[0][:] = 99.0
        np.testing.assert_array_equal(samples, before)
        self.assertIsInstance(result["candidate_regions"][0], CandidateRegion)

    def test_reused_row_cap_keeps_only_the_newest_consolidation_rows(self) -> None:
        """Protect the maximum_reused_samples key: the cap bounds the reused rows of each consolidation iteration."""
        domain = DesignBox([0.0], [1.0])
        layout = ComponentLayout([[0]], 1)
        regions = initialize_component_regions(domain, domain, layout)
        result = optimize_components(accepted_rows, regions, domain, layout, options={
            "number_samples": 3, "maximum_exploration_iterations": 0,
            "maximum_consolidation_iterations": 4, "shape_consolidation": None,
            "use_padding": False, "reuse_previous_samples": True, "maximum_reused_samples": 4,
        }, seed=4)
        self.assertEqual([record["reused_samples"] for record in result["iterations"]], [0, 3, 4, 4])

    def test_model_and_progress_errors_keep_original_exception_and_traceback(self) -> None:
        """Native callback translation raises the same Python exception with its original callback frame."""
        domain = DesignBox([0.0], [1.0])
        layout = ComponentLayout([[0]], 1)
        regions = initialize_component_regions(domain, domain, layout)
        failure = RuntimeError("component model marker")

        def broken_model(samples: FloatArray) -> DesignEvaluation:
            """Raise a known exception from a callback frame."""
            del samples
            raise failure

        try:
            optimize_components(broken_model, regions, domain, layout, options={
                "number_samples": 2, "maximum_exploration_iterations": 1,
                "maximum_consolidation_iterations": 0, "shape_exploration": None,
            })
        except RuntimeError as caught:
            self.assertIs(caught, failure)
            frames: list[str] = []
            trace = caught.__traceback__
            while trace is not None:
                frames.append(trace.tb_frame.f_code.co_name)
                trace = trace.tb_next
            self.assertIn("broken_model", frames)
        else:
            self.fail("the model callback exception was not raised")

        progress_failure = RuntimeError("component progress marker")

        def broken_progress(record: ComponentIterationRecord) -> bool:
            """Raise a known error after native iteration evidence was copied into Python."""
            del record
            raise progress_failure

        try:
            optimize_components(accepted_rows, regions, domain, layout, options={
                "number_samples": 2, "maximum_exploration_iterations": 1,
                "maximum_consolidation_iterations": 0, "shape_exploration": None,
                "retain_iterations": False,
            }, progress=broken_progress)
        except RuntimeError as caught:
            self.assertIs(caught, progress_failure)
            frames = []
            trace = caught.__traceback__
            while trace is not None:
                frames.append(trace.tb_frame.f_code.co_name)
                trace = trace.tb_next
            self.assertIn("broken_progress", frames)
        else:
            self.fail("the original progress callback exception was not raised")


class DetachedBoxProvider:
    """Delegate finite interval geometry to native checked box regions and copy all mutable rule parameters."""

    def __init__(self, upper: float, failure: RuntimeError | None = None) -> None:
        """Store one finite interval endpoint and an optional fixed callback error for observational tests."""
        self.upper = upper
        self.failure = failure

    def clone_region_snapshot(self) -> DetachedBoxProvider:
        """Return a separate holder with independently stored numerical state."""
        return DetachedBoxProvider(self.upper, self.failure)

    def config_snapshot(self) -> DynamicRegionSnapshot:
        """Describe exact native box membership with explicit sampling and exact-measure capabilities."""
        domain = DesignBox([0.0], [1.0])
        certificate = DesignBox([0.0], [self.upper])
        return {
            "descriptor": {
                "implementation": "Test NativeBox Provider",
                "schema_version": 1,
                "configuration": {"Upper Endpoint": self.upper},
                "restore": {"kind": "requires-registry", "key": "test-box", "version": 1},
            },
            "bounds": domain,
            "sampling_box": domain,
            "membership_box": certificate,
            "capabilities": {"rejection_sampling": True, "exact_measure": True},
        }

    def classify(self, samples: FloatArray) -> RegionClassification:
        """Use actual native box classification or raise the immutable test error."""
        if self.failure is not None:
            raise self.failure
        result = CandidateRegion.box_region(DesignBox([0.0], [1.0]), DesignBox([0.0], [self.upper])).classify(samples)
        samples[:] = 99.0
        return result

    def exact_measure(self, geometry_work: GeometryWorkPolicy) -> float | None:
        """Delegate exact ambient length to native geometry under the caller's work controls."""
        return CandidateRegion.box_region(DesignBox([0.0], [1.0]), DesignBox([0.0], [self.upper])).exact_measure(geometry_work=geometry_work)


class DetachedAnalyticalScore:
    """Store one detached score threshold for a query-only analytical membership rule."""

    def __init__(self, threshold: float) -> None:
        """Store the finite threshold as an independent immutable numerical value."""
        self.threshold = threshold

    def clone_region_snapshot(self) -> DetachedAnalyticalScore:
        """Copy numerical score state instead of sharing a mutable model capture."""
        return DetachedAnalyticalScore(self.threshold)

    def __call__(self, samples: FloatArray) -> FloatArray:
        """Return the signed distance to a scalar upper threshold for each query row."""
        return samples[:, 0] - self.threshold


class DetachedSamplingProvider(DetachedBoxProvider):
    """Delegate declared direct sampling to a native box sampler and retain its actual report."""

    def __init__(self, upper: float, invalid_count: bool = False) -> None:
        """Store an independent interval endpoint and optional invalid-result fixture control."""
        super().__init__(upper)
        self.invalid_count = invalid_count

    def clone_region_snapshot(self) -> DetachedSamplingProvider:
        """Copy actual sampler state and its numerical interval into a separate holder."""
        return DetachedSamplingProvider(self.upper, self.invalid_count)

    def config_snapshot(self) -> DynamicRegionSnapshot:
        """Declare direct sampling separately from generic rejection and exact measure."""
        result = super().config_snapshot()
        result["capabilities"]["sampling"] = True
        result["descriptor"]["configuration"] = {
            "Upper Endpoint": self.upper, "Invalid Count Fixture": self.invalid_count,
        }
        return result

    def sample(self, count: int, seed: int, options: RegionSamplingOptions) -> RegionSamplingResult:
        """Return native sampler work, then let the outer frozen wrapper independently verify every accepted row."""
        native = CandidateRegion.box_region(DesignBox([0.0], [1.0]), DesignBox([0.0], [self.upper]))
        result = sample_region(native, count, seed=seed, options=options)
        if self.invalid_count:
            result["attempted_count"] = cast(int, True)
        return result


class DetachedTrimmingProvider(DetachedBoxProvider):
    """Use native anchored interval geometry and a scripted data-only trimming update."""

    def clone_region_snapshot(self) -> DetachedTrimmingProvider:
        """Copy the finite upper endpoint into a separate geometry holder."""
        return DetachedTrimmingProvider(self.upper)

    def config_snapshot(self) -> DynamicRegionSnapshot:
        """Declare native interval updates and whole-set comparison operations."""
        result = super().config_snapshot()
        result["descriptor"]["implementation"] = "Test NativeBox Operations"
        result["capabilities"].update({"initialize": True, "growth": True, "trimming": True,
                                       "geometry_change": True, "containment": True})
        return result

    def native_region(self) -> CandidateRegion:
        """Return native inclusive membership on the interval from zero to the stored endpoint."""
        return CandidateRegion.box_region(DesignBox([0.0], [1.0]), DesignBox([0.0], [self.upper]))

    def initialize_from_box(self, initial: DesignBox, geometry_work: GeometryWorkPolicy) -> DetachedTrimmingProvider:
        """Initialize the fixture from a contained interval whose lower endpoint is zero."""
        del geometry_work
        if initial.lower[0] != 0.0:
            raise ValueError("the anchored interval fixture requires a zero lower endpoint")
        return DetachedTrimmingProvider(float(initial.upper[0]))

    def expanded(self, rate: float, geometry_work: GeometryWorkPolicy) -> DetachedTrimmingProvider:
        """Delegate domain-relative interval growth to native box geometry."""
        grown = self.native_region().expanded(rate, geometry_work=geometry_work)
        return DetachedTrimmingProvider(float(grown.sampling_box.upper[0]))

    def propose_trimming(self, samples: FloatArray, target: int, keep: NDArray[np.bool_],
                         geometry_work: GeometryWorkPolicy) -> list[DynamicProviderProposal]:
        """Return the native removal mask for one scripted endpoint and a detached data-only payload."""
        del target, geometry_work
        result: DynamicProviderProposal = {
            "removal": ~DetachedTrimmingProvider(0.3).native_region().contains(samples),
            "metadata": {"Operation Name": "Scripted Native Interval"},
            "payload": {"Upper Endpoint": 0.3},
        }
        samples[:] = 99.0
        keep[:] = False
        return [result]

    def apply_trimmings(self, samples: FloatArray, retained: NDArray[np.bool_], payloads: list[RegionJson],
                        trial: bool, geometry_work: GeometryWorkPolicy) -> DetachedTrimmingProvider:
        """Apply the scripted native interval payload, then mutate only copied callback inputs."""
        del trial, geometry_work
        payload = cast(dict[str, RegionJson], payloads[0])
        updated = DetachedTrimmingProvider(cast(float, payload["Upper Endpoint"]))
        payload["Upper Endpoint"] = 99.0
        samples[:] = 99.0
        retained[:] = False
        self.upper = 0.1
        return updated

    def geometry_change(self, current: CandidateRegion, geometry_work: GeometryWorkPolicy) -> DynamicGeometryEvidence:
        """Delegate comparisons with native box counterparts and leave unreported provider work absent."""
        result = self.native_region().geometry_change(current, geometry_work=geometry_work)
        return {"change": result["change"], "complete": result["complete"], "status": result["status"],
                "metric": "Native Box Endpoint Change", "work": None, "numerical_tolerance": None}

    def geometry_subset_evidence(self, container: CandidateRegion,
                                 geometry_work: GeometryWorkPolicy) -> DynamicSubsetEvidence:
        """Delegate complete containment against a native box and preserve the exact proof method string."""
        return {"is_subset": self.native_region().is_subset(container, geometry_work=geometry_work),
                "complete": True, "status": None, "method": "Native Inclusive Box Proof", "work": None}


class DynamicRegionBehavior(unittest.TestCase):
    """Check frozen snapshots, truthful certificates, original callback failures, and explicit native restoration."""

    def test_immutable_providers_classify_alike_without_snapshot_calls(self) -> None:
        """A declared immutable provider skips snapshot calls; the default keeps one detached copy per query.

        Regression: the opt-in declaration must not change membership or scores, and must not become the default.
        """
        calls: list[str] = []

        class CountingProvider(DetachedBoxProvider):
            """Record each snapshot request of an otherwise unchanged interval provider."""

            def clone_region_snapshot(self) -> CountingProvider:
                """Record the request and return a separate holder."""
                calls.append("snapshot")
                return CountingProvider(self.upper)

        queries = np.array([[0.1], [0.5], [0.9]])
        detached = dynamic_region(CountingProvider(0.6))
        shared = dynamic_region(CountingProvider(0.6), immutable=True)
        calls.clear()
        expected = detached.classify(queries)
        self.assertEqual(calls, ["snapshot"])
        calls.clear()
        result = shared.classify(queries)
        self.assertEqual(calls, [])
        np.testing.assert_array_equal(result["is_inside"], expected["is_inside"])
        np.testing.assert_array_equal(result["score"], expected["score"])
        with self.assertRaises(ValueError):
            dynamic_region(CountingProvider(0.6), snapshot=lambda provider: provider, immutable=True)

    def test_explicit_snapshots_detach_mutable_provider_state_and_owned_arrays(self) -> None:
        """Changing the source provider or returned evidence cannot change frozen native geometry."""
        source = DetachedBoxProvider(0.6)
        region = dynamic_region(source)
        source.upper = 0.2
        queries = np.array([[0.1], [0.5], [0.9]])
        result = region.classify(queries)
        np.testing.assert_array_equal(result["is_inside"], [True, True, False])
        np.testing.assert_array_equal(queries, [[0.1], [0.5], [0.9]])
        result["score"][:] = np.inf
        np.testing.assert_array_equal(region.contains(queries), [True, True, False])
        self.assertEqual(region.kind, "dynamic")
        certificate = region.membership_box
        assert certificate is not None
        np.testing.assert_array_equal(certificate.upper, [0.6])
        self.assertEqual(estimate_region_measure(region)["value"], 0.6)
        metadata = region_metadata(region)
        self.assertEqual(metadata.snapshot["descriptor"]["implementation"], "Test NativeBox Provider")
        with self.assertRaises(ValueError):
            dynamic_region(source, snapshot=lambda provider: provider)

    def test_analytical_outside_domain_membership_does_not_create_false_certificates(self) -> None:
        """Unrestricted analytical membership stays distinct from proposal-box sampling and whole-set measure."""
        score = DetachedAnalyticalScore(0.5)
        region = analytical_region(DesignBox([0.0], [1.0]), score=score,
            sampling_bounds=DesignBox([0.2], [0.8]), consider_sampling_box=False)
        score.threshold = -99.0
        np.testing.assert_array_equal(region.contains([[-2.0], [0.4], [0.6]]), [True, True, False])
        self.assertIsNone(region.membership_box)
        sampled = sample_region(region, 3, seed=7, options={"maximum_evaluations": 100})
        self.assertEqual(sampled["samples"].shape, (3, 1))
        self.assertTrue(np.all(sampled["samples"] >= 0.2))
        self.assertTrue(np.all(sampled["samples"] <= 0.5))
        with self.assertRaises(RuntimeError) as caught:
            estimate_region_measure(region)
        self.assertEqual(getattr(caught.exception, "geometry_status"), "capability-unavailable")
        # Family witnesses must satisfy declared bounds even when analytical membership is unrestricted.
        common = find_common_design([region], options={
            "known_designs": [[-2.0], [0.4]], "check_score_optimization": False,
        })
        self.assertEqual(common["outcome"], "feasible")
        design = common["design"]
        self.assertIsNotNone(design)
        assert design is not None
        np.testing.assert_array_equal(design, [0.4])
        self.assertTrue(region.bounds.contains([design])[0])
        self.assertTrue(region.contains([design])[0])
        # A region without a score and a box has unavailable scores: membership works, and score ranking raises an error.
        # This protects against a host wrapper that hides the unavailable score, or that ranks rows on NaN.
        scoreless = analytical_region(DesignBox([0.0], [1.0]), consider_sampling_box=False)
        np.testing.assert_array_equal(scoreless.contains([[0.5]]), [True])
        with self.assertRaisesRegex(RuntimeError, "non-NaN scores"):
            group_regions([scoreless], method="random", options={"number_samples": 2}, seed=3)
        unrestricted = analytical_region(DesignBox([0.0], [1.0]), score=DetachedAnalyticalScore(2.0),
            consider_sampling_box=False)
        grouped = group_regions([unrestricted], method="random", options={"number_samples": 2}, seed=3)
        # An unknown method lists every canonical method, random coverage included.
        with self.assertRaisesRegex(ValueError, "grouping method must be one of 'random', 'clique-auto', .*; got 'clique'"):
            group_regions([unrestricted], method="clique", seed=3)  # type: ignore[arg-type]
        # Group bounds enforce the declared domain; they do not certify total proposal support.
        self.assertEqual(len(grouped["bounds"]), 1)
        group_bounds = grouped["bounds"][0]
        self.assertIsNotNone(group_bounds)
        assert group_bounds is not None
        np.testing.assert_array_equal(group_bounds.lower, [0.0])
        np.testing.assert_array_equal(group_bounds.upper, [1.0])
        self.assertIs(grouped["proposal_support_complete"], False)

    def test_direct_sampler_retains_actual_work_and_rejects_boolean_integer_reports(self) -> None:
        """Declared direct sampling counts provider membership and independent native validation separately."""
        region = dynamic_region(DetachedSamplingProvider(0.6))
        result = sample_region(region, 3, method="native", seed=7, options={"maximum_evaluations": 100})
        self.assertEqual(result["termination"], "complete")
        self.assertEqual(result["attempted_count"], 6)
        self.assertIsNone(result["history"])
        self.assertTrue(np.all(region.contains(result["samples"])))
        invalid = dynamic_region(DetachedSamplingProvider(0.6, invalid_count=True))
        with self.assertRaises(TypeError):
            sample_region(invalid, 1, method="native")

    def test_original_dynamic_errors_survive_direct_component_and_family_workflows(self) -> None:
        """Safe native provider inspection recovers the same Python error after high-level native translation."""
        failure = RuntimeError("dynamic classify marker")
        region = dynamic_region(DetachedBoxProvider(0.6, failure))
        try:
            region.contains([[0.1]])
        except RuntimeError as caught:
            self.assertIs(caught, failure)
            frames: list[str] = []
            trace = caught.__traceback__
            while trace is not None:
                frames.append(trace.tb_frame.f_code.co_name)
                trace = trace.tb_next
            self.assertIn("classify", frames)
        else:
            self.fail("the original dynamic callback exception was not raised")
        with self.assertRaises(RuntimeError) as component_error:
            sample_individual_feasible([region], ComponentLayout([[0]], 1), 1)
        self.assertIs(component_error.exception, failure)
        with self.assertRaises(RuntimeError) as family_error:
            find_common_design([region])
        self.assertIs(family_error.exception, failure)

    def test_dynamic_updates_keep_detached_cuts_and_explicit_provider_proof_evidence(self) -> None:
        """Cut applications keep source geometry frozen, reject stale origins, and retain absent proof work."""
        region = dynamic_region(DetachedTrimmingProvider(0.6))
        native_container = CandidateRegion.box_region(DesignBox([0.0], [1.0]))
        change = region.geometry_change(native_container)
        self.assertEqual(change["metric"], "provider-defined")
        self.assertEqual(change["provider_metric"], "Native Box Endpoint Change")
        self.assertFalse(change["native_work_applicable"])
        self.assertIsNone(change["provider_work"])
        self.assertIsNone(change["numerical_tolerance"])
        proof = dynamic_subset_evidence(region, native_container)
        self.assertIs(proof["is_subset"], True)
        self.assertEqual(proof["method"], "Native Inclusive Box Proof")
        self.assertIsNone(proof["work"])
        initial = initialize_dynamic_region(region, DesignBox([0.0], [0.2]))
        self.assertEqual(initial.exact_measure(), 0.2)
        expanded_measure = region.expanded(0.1).exact_measure()
        assert expanded_measure is not None
        self.assertAlmostEqual(expanded_measure, 0.7)

        samples = np.array([[0.1], [0.5], [0.8]])
        keep = np.array([True, False, False])
        proposals = dynamic_trimming_candidates(region, samples, 2, keep)
        np.testing.assert_array_equal(proposals[0]["removal"], [False, True, True])
        np.testing.assert_array_equal(keep, [True, False, False])
        cut = proposals[0]["cut"]
        metadata = cast(dict[str, RegionJson], cut.metadata)
        metadata["Operation Name"] = "Changed Copy"
        self.assertEqual(cast(dict[str, RegionJson], cut.metadata)["Operation Name"], "Scripted Native Interval")
        retained = np.array([True, False, False])
        for trial in (True, False):
            updated = apply_dynamic_trimmings(region, samples, retained, [cut], trial=trial)
            self.assertEqual(updated.exact_measure(), 0.3)
            self.assertEqual(region.exact_measure(), 0.6)
        np.testing.assert_array_equal(samples, [[0.1], [0.5], [0.8]])
        np.testing.assert_array_equal(retained, [True, False, False])
        attached = dynamic_region_with_evidence(region, samples)
        definition = attached.definition
        assert definition is not None
        np.testing.assert_array_equal(definition["is_inside"], [True, True, False])
        definition["samples"][:] = 99.0
        self.assertEqual(apply_dynamic_trimmings(attached, samples, retained, [cut]).exact_measure(), 0.3)
        with self.assertRaises(ValueError):
            apply_dynamic_trimmings(region.expanded(0.0), samples, retained, [cut])
        unavailable = dynamic_region(DetachedBoxProvider(0.6)).geometry_change(native_container)
        self.assertFalse(unavailable["complete"])
        self.assertIsNone(unavailable["change"])
        self.assertEqual(unavailable["status"], "capability-unavailable")

    def test_metadata_restoration_requires_explicit_registry_and_exact_native_snapshot(self) -> None:
        """Metadata never reconstructs executable geometry until an explicit matching restore callback supplies its actual rule."""
        original = dynamic_region(DetachedBoxProvider(0.6))
        metadata = RegionMetadata.from_json(region_metadata(original).to_json())
        registry = RegionRegistry()
        with self.assertRaises(RuntimeError):
            registry.restore(metadata)

        def restore(snapshot: DynamicRegionSnapshot) -> DetachedBoxProvider:
            """Reconstruct the declared native interval endpoint from explicit data-only configuration."""
            values = cast(dict[str, RegionJson], snapshot["descriptor"]["configuration"])
            return DetachedBoxProvider(cast(float, values["Upper Endpoint"]))

        registry.register("test-box", 1, restore)
        restored = registry.restore(metadata)
        np.testing.assert_array_equal(restored.contains([[0.1], [0.8]]), original.contains([[0.1], [0.8]]))
        with self.assertRaises(TypeError):
            registry.register("invalid", cast(int, True), restore)
        with self.assertRaises(ValueError):
            registry.register("test-box", 1, restore)
        changed = metadata.snapshot
        changed["descriptor"]["implementation"] = "Edited Display Name"
        self.assertEqual(metadata.snapshot["descriptor"]["implementation"], "Test NativeBox Provider")


class ComponentStrategyBehavior(unittest.TestCase):
    """Protect lazy observations, checked whole-trimmer delegation, and original callback failures."""

    def test_rankings_choose_real_geometry_and_measure_requests_stay_lazy(self) -> None:
        """A count ranker performs no trial measures; repeated reads reuse each native trial observation."""
        domain = DesignBox([0.0], [1.0])
        regions = [CandidateRegion.planar(domain, []), CandidateRegion.planar(domain, [])]
        layout = ComponentLayout([[0], [1]], 2)
        samples = np.array([[0.0, 0.0], [0.25, 0.25], [1.0, 0.75]])
        options: ComponentTrimmingOptions = {"passes": "single", "order": "score-ascending"}

        def choose_later(diagnostic: ComponentCutDiagnostic) -> ArrayLike:
            """Prefer the later component using owned count evidence without reading geometry measures."""
            return [float(diagnostic["component"])]

        counted = trim_components_with_strategies(regions, layout, samples, [True, True, False],
            [True, True, True], [-1.0, -1.0, 1.0], component_ranker=choose_later, options=options)
        selected = counted["trimming"]
        assert selected is not None
        self.assertEqual(counted["work"]["trial_measure_requests"], 0)
        self.assertFalse(selected["candidate_regions"][1].contains([[1.0]])[0])
        self.assertTrue(selected["candidate_regions"][0].contains([[1.0]])[0])
        native_measure_calls: list[int] = []
        for requests in (("total-measure",), ("total-measure", "component-measure", "weighted-measure")):
            names = cast(tuple[ComponentCutMeasureQuery, ...], requests)

            def measured(diagnostic: ComponentCutDiagnostic) -> Generator[ComponentCutMeasureQuery, ComponentMeasureReply, ArrayLike]:
                """Request measures explicitly and return the same deterministic component preference."""
                for name in names:
                    reply = yield name
                    self.assertIsNone(reply["status"])
                    self.assertIsNotNone(reply["value"])
                return [float(diagnostic["component"])]

            observed = trim_components_with_strategies(regions, layout, samples, [True, True, False],
                [True, True, True], [-1.0, -1.0, 1.0], component_ranker=measured, options=options)
            native_measure_calls.append(observed["work"]["trial_measure_requests"])
            result = observed["trimming"]
            assert result is not None
            self.assertEqual(result["residual_exclusions"], 0)
        self.assertGreater(native_measure_calls[0], 0)
        self.assertEqual(native_measure_calls[0], native_measure_calls[1])

    def test_pass_geometry_and_cut_snapshots_outlive_diagnostics_without_lazy_measure_reads(self) -> None:
        """History-free pass inspection owns immutable geometry and cut values instead of a borrowed diagnostic."""
        domain = DesignBox([0.0], [1.0])
        source = CandidateRegion.planar(domain, [])
        samples = np.array([[0.25], [0.75], [1.0]])
        snapshots: list[ComponentPassDiagnostic] = []

        def inspect_pass(diagnostic: ComponentPassDiagnostic) -> ArrayLike:
            """Retain the copied pass context and rank observed populations without requesting a measure."""
            snapshots.append(diagnostic)
            self.assertEqual(len(diagnostic["regions"]), 1)
            self.assertEqual(len(diagnostic["cuts"]), 1)
            self.assertEqual(diagnostic["cuts"][0]["component"], 0)
            self.assertEqual(diagnostic["cuts"][0]["target"], 2)
            self.assertIsNone(diagnostic["cuts"][0]["anchor"])
            self.assertEqual(diagnostic["cuts"][0]["cut"].kind, "planar")
            return [float(diagnostic["viable_inside"])]

        outcome = trim_components_with_strategies([source], ComponentLayout([[0]], 1), samples,
            [True, True, False], [True, True, True], [-1.0, -1.0, 1.0], pass_ranker=inspect_pass,
            options={"passes": "single", "order": "score-ascending", "retain_diagnostics": False})
        result = outcome["trimming"]
        assert result is not None
        self.assertIsNone(result["diagnostics"])
        self.assertEqual(outcome["work"]["trial_measure_requests"], 0)
        self.assertEqual(len(snapshots), 1)
        snapshot = snapshots[0]
        retained_region = snapshot["regions"][0]
        retained_cut = snapshot["cuts"][0]["cut"]
        # Query only after the callback and workflow have returned. Snapshot creation adds no query.
        np.testing.assert_array_equal(retained_region.contains(samples), snapshot["is_inside"])
        first_description = cast(PlanarCutTag, retained_cut.description)
        original_anchor = first_description["planar"]["anchor"].copy()
        first_description["planar"]["anchor"][:] = 99.0
        np.testing.assert_array_equal(cast(PlanarCutTag, retained_cut.description)["planar"]["anchor"], original_anchor)
        with self.assertRaises(AttributeError):
            setattr(retained_cut, "kind", "edited")
        snapshot["is_inside"][:] = False
        snapshot["regions"].clear()
        snapshot["cuts"].clear()
        self.assertEqual(retained_cut.kind, "planar")
        self.assertFalse(retained_region.contains([[1.0]])[0])
        self.assertEqual(result["residual_exclusions"], 0)
        self.assertTrue(result["is_inside"][0])
        self.assertTrue(source.contains([[1.0]])[0])

    def test_whole_generator_delegates_original_evidence_and_preserves_unknown_external_work(self) -> None:
        """Editing request copies cannot replace native labels; omitted external evidence remains unknown."""
        domain = DesignBox([0.0], [1.0])
        # The opaque [0,0.5] output is contained in this explicit unit envelope.
        regions = [CandidateRegion.planar(domain, [], candidate=domain)]
        layout = ComponentLayout([[0]], 1)
        samples = np.array([[0.25], [0.75], [1.0]])

        def delegate(request: ComponentTrimmerRequest, controls: ComponentTrimmingControls,
                     seed: int) -> Generator[Literal["run_builtin"], ComponentTrimmerOutput, ComponentTrimmerOutput]:
            """Delegate once with native original input and shared caps, then return its copied result."""
            self.assertIs(type(seed), int)
            self.assertGreaterEqual(seed, 0)
            self.assertLess(seed, 2 ** 64)
            request["samples"][:] = 99.0
            request["acceptable"][:] = False
            request["orders"].clear()
            controls["options"]["maximum_passes"] = 0
            return (yield "run_builtin")

        delegated = trim_components_with_strategies(regions, layout, samples, [True, True, False],
            [True, True, True], [-1.0, -1.0, 1.0], trimmer=delegate, options={"passes": "single"})
        selected = delegated["trimming"]
        assert selected is not None
        self.assertEqual(selected["status"], "complete")
        self.assertEqual(selected["residual_exclusions"], 0)
        np.testing.assert_array_equal(samples, [[0.25], [0.75], [1.0]])

        def opaque(request: ComponentTrimmerRequest, controls: ComponentTrimmingControls,
                   seed: int) -> ComponentTrimmerOutput:
            """Return contained native geometry without asserting knowledge of private work or completion."""
            del request, controls, seed
            return {"candidate_regions": [CandidateRegion.box_region(domain, DesignBox([0.0], [0.5]))]}

        unknown = trim_components_with_strategies(regions, layout, samples, [True, True, False],
            [True, True, True], [-1.0, -1.0, 1.0], protected=[True, False, False], trimmer=opaque)
        retained = unknown["trimming"]
        assert retained is not None
        self.assertEqual(retained["status"], "completion-unavailable")
        self.assertFalse(retained["search_complete"])
        external = unknown["work"]["external"]
        assert external is not None
        self.assertIsNone(external["passes_completed"])
        self.assertIsNone(external["candidates_evaluated"])
        self.assertIsNone(external["search_complete"])
        self.assertIsNone(external["provider_work"])
        with self.assertRaises(ValueError):
            trim_components_with_strategies(regions, layout, samples, [True, True, False],
                [True, True, True], [-1.0, -1.0, 1.0], trimmer=opaque, options={"maximum_passes": 1})

    def test_strategy_callback_and_independent_output_region_errors_keep_original_identity(self) -> None:
        """Python ranker and output-validation failures cannot become ordinary unavailable geometry."""
        domain = DesignBox([0.0], [1.0])
        region = CandidateRegion.planar(domain, [])
        failure = RuntimeError("component strategy callback marker")

        def broken_rank(diagnostic: ComponentCutDiagnostic) -> ArrayLike:
            """Raise the retained error before returning any numeric ranking evidence."""
            del diagnostic
            raise failure

        with self.assertRaises(RuntimeError) as rank_error:
            trim_components_with_strategies([region], ComponentLayout([[0]], 1),
                [[0.25], [0.75]], [True, False], [True, True], [-1.0, 1.0], cut_ranker=broken_rank)
        self.assertIs(rank_error.exception, failure)

        class BrokenOutputProvider(DetachedTrimmingProvider):
            """Keep independent error storage in a returned frozen provider's native containment callback."""

            def clone_region_snapshot(self) -> BrokenOutputProvider:
                """Detach the interval parameter while retaining the immutable test exception."""
                return BrokenOutputProvider(self.upper, self.failure)

            def geometry_subset_evidence(self, container: CandidateRegion,
                                         geometry_work: GeometryWorkPolicy) -> DynamicSubsetEvidence:
                """Raise the original Python error during native mandatory output validation."""
                del container, geometry_work
                assert self.failure is not None
                raise self.failure

        output_region = dynamic_region(BrokenOutputProvider(0.6, failure))

        def broken_output(request: ComponentTrimmerRequest, controls: ComponentTrimmingControls,
                          seed: int) -> ComponentTrimmerOutput:
            """Return an independent frozen Dynamic rule whose validation must retain its original error slot."""
            del request, controls, seed
            return {"candidate_regions": [output_region]}

        with self.assertRaises(RuntimeError) as output_error:
            trim_components_with_strategies([region], ComponentLayout([[0]], 1),
                [[0.25], [0.75]], [True, False], [True, True], [-1.0, 1.0], trimmer=broken_output)
        self.assertIs(output_error.exception, failure)

        def invalid_count(request: ComponentTrimmerRequest, controls: ComponentTrimmingControls,
                          seed: int) -> ComponentTrimmerOutput:
            """Report an invalid Boolean pass count separately from an actual Boolean completion flag."""
            del controls, seed
            return {"candidate_regions": request["regions"], "work": {"passes_completed": cast(int, True)}}

        with self.assertRaises(TypeError):
            trim_components_with_strategies([region], ComponentLayout([[0]], 1),
                [[0.25], [0.75]], [True, False], [True, True], [-1.0, 1.0], trimmer=invalid_count)

    def test_workflow_retains_strategy_work_without_history_or_extra_model_rows(self) -> None:
        """A safe opaque trimmer keeps unknown completion and actual work while stored iterations remain disabled."""
        domain = DesignBox([0.0], [1.0])
        region = CandidateRegion.box_region(domain)
        evaluated: list[FloatArray] = []

        def evaluator(samples: FloatArray) -> DesignEvaluation:
            """Record each owned model batch and accept every finite sampled row."""
            evaluated.append(samples.copy())
            return accepted_rows(samples)

        def opaque(request: ComponentTrimmerRequest, controls: ComponentTrimmingControls,
                   seed: int) -> ComponentTrimmerOutput:
            """Keep frozen input geometry without claiming any private work or search completion."""
            del controls, seed
            return {"candidate_regions": request["regions"]}

        result = optimize_components(evaluator, [region], domain, ComponentLayout([[0]], 1), trimmer=opaque,
            options={"number_samples": 2, "maximum_exploration_iterations": 1,
                "maximum_consolidation_iterations": 0, "growth_rate": 0.0, "adaptive_growth": False,
                "apply_leanness": "never", "use_padding": False, "shape_exploration": None,
                "shape_consolidation": None, "retain_iterations": False})
        self.assertEqual(sum(len(batch) for batch in evaluated), 2)
        self.assertEqual(result["evaluated_rows"], 2)
        self.assertEqual(result["n_iterations"], 1)
        self.assertEqual(result["iterations"], [])
        self.assertNotEqual(result["termination_reason"], "converged")
        self.assertEqual(len(result["trimming_strategy_work"]), 1)
        work = result["trimming_strategy_work"][0]
        self.assertEqual(work["passes_completed"], 0)
        external = work["external"]
        assert external is not None
        self.assertIsNone(external["search_complete"])
        self.assertIsNone(external["passes_completed"])
        self.assertIsNone(external["candidates_evaluated"])
        self.assertIsNone(external["provider_work"])
