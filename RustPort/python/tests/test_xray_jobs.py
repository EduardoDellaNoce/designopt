"""Protect explicit worker factories, captured native declarations, and per-job Python failures."""

import threading
import time
import unittest

import numpy as np

from designopt_rust import (
    CheckedXRayResult, DesignBox, DesignEvaluation, XRayDomain, XRayEvaluation,
    XRayEvaluatorRegistry, XRayInputSnapshot, XRayJobControl, XRaySamplingOutcome,
    XRaySession, XRayWorker,
)
from designopt_rust.contracts import (
    FloatArray, XRayEvaluator, XRayEvaluatorFactory, XRayInputEvaluatorFactory,
    XRaySamplingPolicy, XRaySampler,
)


def _session(evaluator_id: str) -> XRaySession[None]:
    """Create one small worker-target session without an executable submitting-thread model."""
    domain = XRayDomain(
        DesignBox([0.0, 0.0], [1.0, 1.0]),
        DesignBox([0.2, 0.2], [0.4, 0.4]), ["p"],
        evaluator_id=evaluator_id, samples_per_pair=4, batch_size=2,
    )
    return XRaySession(domain)


def _poll(worker: XRayWorker[None]) -> CheckedXRayResult[None]:
    """Yield the GIL while waiting up to five seconds for one complete checked native result or failure."""
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        result = worker.poll()
        if result is not None:
            return result
        time.sleep(0.005)
    raise AssertionError("the native XRay worker did not complete within the focused fixture allowance")


def _accepted(samples: FloatArray) -> DesignEvaluation:
    """Return one accepted deficit column for each copied finite sample row."""
    return DesignEvaluation(-np.ones((samples.shape[0], 1)))


class NativeXRayJobBehavior(unittest.TestCase):
    """Exercise native background jobs without transferring unsendable native model instances."""

    def test_callable_contract_annotations_preserve_runtime_generic_factories(self) -> None:
        """Evaluated generic annotations retain ordinary callback factories and their original callable results."""
        def preserve_factory(factory: XRayEvaluatorFactory[None]) -> XRayEvaluatorFactory[None]:
            """Return a zero-argument factory with its exact evaluator metadata parameter."""
            return factory

        def preserve_input_factory(factory: XRayInputEvaluatorFactory[None]) -> XRayInputEvaluatorFactory[None]:
            """Return an input-aware factory with its exact evaluator metadata parameter."""
            return factory

        def factory() -> XRayEvaluator[None]:
            """Return the existing accepted callback without evaluating model rows."""
            return _accepted

        def input_factory(snapshot: XRayInputSnapshot) -> XRayEvaluator[None]:
            """Receive the declared input snapshot and return the original accepted callback."""
            self.assertIs(snapshot, captured)
            return _accepted

        captured = XRayInputSnapshot("test.annotations.v1", {}, complete=True)
        self.assertIs(preserve_factory(factory), factory)
        self.assertIs(preserve_factory(factory)(), _accepted)
        self.assertIs(preserve_input_factory(input_factory), input_factory)
        self.assertIs(preserve_input_factory(input_factory)(captured), _accepted)

    def test_input_factory_constructs_on_worker_from_exact_captured_snapshot(self) -> None:
        """Changing live coefficients after submission cannot change a factory's captured numerical input."""
        source = {"offset": 0.25}
        entered = threading.Event()
        release = threading.Event()
        thread_ids: list[int] = []
        observed: list[FloatArray] = []
        registry: XRayEvaluatorRegistry[None] = XRayEvaluatorRegistry()

        def inputs() -> XRayInputSnapshot:
            """Copy the currently declared coefficient without including runtime thread or call evidence."""
            return XRayInputSnapshot("test.inputs.v1", source, complete=True)

        def factory(snapshot: XRayInputSnapshot) -> XRayEvaluator[None]:
            """Construct a new Python evaluator from passed captured values on the native worker."""
            thread_ids.append(threading.get_ident())
            offset = snapshot.inputs["offset"]
            assert isinstance(offset, float)
            entered.set()
            if not release.wait(3.0):
                raise TimeoutError("the test factory gate was not released")

            def evaluate(samples: FloatArray) -> XRayEvaluation[None]:
                """Retain a copy, then mutate the callback argument to test native array isolation."""
                observed.append(samples.copy())
                raw = samples[:, :1].copy() + offset
                output: XRayEvaluation[None] = XRayEvaluation(_accepted(samples), performance_measure=raw)
                samples[:] = 999.0
                return output

            return evaluate

        registry.register_evaluator_factory("test.captured", "1", factory, inputs=inputs)
        session = _session("test.captured")
        worker: XRayWorker[None] = XRayWorker()
        try:
            worker.start("projections", session, registry, seed=19)
            self.assertTrue(entered.wait(3.0))
            self.assertTrue(worker.is_busy)
            progress = worker.progress
            assert progress is not None
            self.assertEqual(progress["evaluated_rows"], 0)
            source["offset"] = 1.25
        finally:
            release.set()
        result = _poll(worker)
        self.assertNotEqual(thread_ids, [threading.get_ident()])
        self.assertEqual(len(thread_ids), 1)
        evidence = result.evidence
        assert evidence["kind"] == "projections"
        projection = evidence["projections"][0]
        raw = projection["performance_measure"]
        assert raw is not None
        np.testing.assert_allclose(raw, projection["samples"][:, :1] + 0.25)
        progress = evidence["progress"]
        assert progress is not None
        self.assertEqual(sum(batch.shape[0] for batch in observed), progress["evaluated_rows"])
        self.assertEqual(worker.completion_progress, progress)
        self.assertEqual(len(observed), evidence["evaluation_batches"])
        self.assertFalse(worker.is_busy)
        self.assertIsNone(worker.progress)
        self.assertIsNone(worker.kind)
        with self.assertRaises(RuntimeError):
            session.commit(result)
        self.assertIsNone(session.projection_result)

    def test_concurrent_jobs_keep_distinct_original_factory_and_evaluator_errors(self) -> None:
        """Reading jobs in reverse order cannot consume another job's original exception or traceback."""
        first_error = LookupError("first job factory failed")
        second_error = ArithmeticError("second job evaluator failed")
        registry: XRayEvaluatorRegistry[None] = XRayEvaluatorRegistry()

        def failed_factory() -> XRayEvaluator[None]:
            """Raise the first job's exact Python exception on its worker thread."""
            raise first_error

        def second_factory() -> XRayEvaluator[None]:
            """Create an independent failing model for the second worker."""
            def evaluate(samples: FloatArray) -> DesignEvaluation:
                """Raise the second job's exact model exception."""
                raise second_error
            return evaluate

        registry.register_evaluator_factory("test.first", "1", failed_factory)
        registry.register_evaluator_factory("test.second", "1", second_factory)
        first: XRayWorker[None]
        second: XRayWorker[None]
        first, second = XRayWorker(), XRayWorker()
        first.start("projections", _session("test.first"), registry)
        second.start("projections", _session("test.second"), registry)
        try:
            _poll(second)
        except ArithmeticError as error:
            self.assertIs(error, second_error)
            names: list[str] = []
            traceback = error.__traceback__
            while traceback is not None:
                names.append(traceback.tb_frame.f_code.co_name)
                traceback = traceback.tb_next
            self.assertIn("evaluate", names)
        else:
            self.fail("the second job model failure did not propagate")
        try:
            _poll(first)
        except LookupError as error:
            self.assertIs(error, first_error)
            names = []
            traceback = error.__traceback__
            while traceback is not None:
                names.append(traceback.tb_frame.f_code.co_name)
                traceback = traceback.tb_next
            self.assertIn("failed_factory", names)
        else:
            self.fail("the first job factory failure did not propagate")
        self.assertFalse(first.is_busy)
        self.assertFalse(second.is_busy)
        first_progress, second_progress = first.completion_progress, second.completion_progress
        assert first_progress is not None and second_progress is not None
        self.assertEqual(first_progress["evaluated_rows"], 0)
        self.assertEqual(second_progress["evaluated_rows"], 0)

    def test_declared_sampler_factory_retains_actual_report_and_native_currentness(self) -> None:
        """Custom worker sampling uses its captured fraction and keeps reported prediction work separate from model work."""
        registry: XRayEvaluatorRegistry[None] = XRayEvaluatorRegistry()

        def model_factory() -> XRayEvaluator[None]:
            """Construct the accepted model on its worker thread."""
            return _accepted

        def sampler_inputs() -> XRayInputSnapshot:
            """Declare the only numerical sampling coefficient."""
            return XRayInputSnapshot("test.sampler.v1", {"fraction": 0.25}, complete=True)

        def sampler_factory(policy: XRaySamplingPolicy, snapshot: XRayInputSnapshot) -> XRaySampler:
            """Construct a sampler from its copied policy and exact native submission snapshot."""
            self.assertEqual(policy["id"], "test.fraction")
            fraction = snapshot.inputs["fraction"]
            assert isinstance(fraction, float)

            def sample(bounds: DesignBox, count: int, seed: int,
                       policy: XRaySamplingPolicy, control: XRayJobControl) -> XRaySamplingOutcome:
                """Return finite admitted rows and an explicit zero-predictor report for this completed call."""
                control.check()
                rows = np.tile(bounds.lower + fraction * (bounds.upper - bounds.lower), (count, 1))
                return XRaySamplingOutcome(rows, prediction_work={"rows": 0, "batches": 0})

            return sample

        registry.register_evaluator_factory("test.accepted", "1", model_factory)
        registry.register_sampler_factory("test.fraction", "1", sampler_factory, inputs=sampler_inputs)
        self.assertIn(("latin_hypercube", "1"), registry.sampler_policies)
        session = _session("test.accepted")
        session.set_sampling("test.fraction")
        worker: XRayWorker[None] = XRayWorker()
        worker.start("projections", session, registry, seed=3)
        result = _poll(worker)
        evidence = result.evidence
        assert evidence["kind"] == "projections"
        self.assertEqual(evidence["sampling"], {
            "calls": 1, "returned_rows": 4, "prediction_work": {"rows": 0, "batches": 0},
        })
        np.testing.assert_array_equal(evidence["projections"][0]["samples"], np.full((4, 2), 0.25))
        session.commit(result)
        self.assertTrue(session.projections_current)
        self.assertTrue(session.projections_configuration_status["sampler_inputs_verifiable"])
        self.assertFalse(session.projections_configuration_status["evaluator_inputs_verifiable"])

    def test_cancelled_model_stays_busy_until_return_and_never_commits_partial_evidence(self) -> None:
        """Cooperative cancellation keeps ownership during a blocked model call and discards its later return."""
        entered, release = threading.Event(), threading.Event()
        registry: XRayEvaluatorRegistry[None] = XRayEvaluatorRegistry()

        def factory() -> XRayEvaluator[None]:
            """Construct one model whose numerical call waits on a fixture-owned gate."""
            def evaluate(samples: FloatArray) -> DesignEvaluation:
                """Wait without holding the GIL, then return ordinary accepted rows."""
                entered.set()
                if not release.wait(3.0):
                    raise TimeoutError("the test evaluator gate was not released")
                return _accepted(samples)
            return evaluate

        registry.register_evaluator_factory("test.blocked", "1", factory)
        session = _session("test.blocked")
        worker: XRayWorker[None] = XRayWorker()
        try:
            worker.start("projections", session, registry)
            self.assertTrue(entered.wait(3.0))
            worker.cancel()
            self.assertTrue(worker.is_busy)
            self.assertIsNone(worker.poll())
            with self.assertRaises(RuntimeError):
                worker.start("projections", session, registry)
        finally:
            release.set()
        with self.assertRaises(RuntimeError):
            _poll(worker)
        self.assertFalse(worker.is_busy)
        progress = worker.completion_progress
        assert progress is not None
        self.assertEqual(progress["evaluated_rows"], 2)
        self.assertEqual(progress["completed_pairs"], 0)
        self.assertIsNone(session.projection_result)

    def test_registration_errors_and_strict_submission_controls_start_no_factories(self) -> None:
        """Invalid controls and declarations fail before model construction and preserve provider exceptions."""
        calls = 0
        registry: XRayEvaluatorRegistry[None] = XRayEvaluatorRegistry()

        def factory() -> XRayEvaluator[None]:
            """Count construction so preflight failures cannot be mislabeled as model work."""
            nonlocal calls
            calls += 1
            return _accepted

        sentinel = LookupError("registration input provider failed")

        def failed_inputs() -> XRayInputSnapshot:
            """Raise one original declaration failure under the submitting interpreter."""
            raise sentinel

        def declared_factory(snapshot: XRayInputSnapshot) -> XRayEvaluator[None]:
            """Use the input-aware factory signature; the failed provider must prevent this call."""
            return factory()

        with self.assertRaises(LookupError) as context:
            registry.register_evaluator_factory("test.invalid", "1", declared_factory, inputs=failed_inputs)
        self.assertIs(context.exception, sentinel)
        self.assertEqual(registry.models, [])
        registry.register_evaluator_factory("test.accepted", "1", factory)
        self.assertEqual(calls, 0)
        worker: XRayWorker[None] = XRayWorker()
        session = _session("test.accepted")
        with self.assertRaises(TypeError):
            worker.start("projections", session, registry, seed=True)
        with self.assertRaises(ValueError):
            worker.start("unknown", session, registry)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            registry.register_sampler_factory("uniform", "1", factory)  # type: ignore[arg-type]
        self.assertFalse(worker.is_busy)
        self.assertEqual(calls, 0)


if __name__ == "__main__":
    unittest.main()
