"""Check configuration capture, provenance status, and configuration cloning.

Small models declare the inputs that control their responses. Each test changes a declared or
undeclared input and checks whether the status claims only what the capture can establish.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import math
import pickle
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core import CallableMapping, MappingResult
from designopt.core.configuration import (
    capture_configuration,
    clone_configuration,
    configuration_status,
)


class _Parameter:
    """Declare a scalar response offset and exclude counted evaluation work."""

    def __init__(self, offset: float = 2) -> None:
        self.offset = offset
        self.calls = 0
        self.cache: np.ndarray | None = None

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        return {"offset": self.offset}, type(self) is _Parameter

    def clone_configuration(self) -> _Parameter:
        return _Parameter(self.offset)

    def response(self, samples: np.ndarray) -> MappingResult:
        self.calls += 1
        self.cache = samples.copy()
        return MappingResult(samples[:, :1] + self.offset)


class _Override(CallableMapping):
    """Override a mapping response without declaring independent subclass cloning."""

    def response(self, samples: np.ndarray) -> MappingResult:
        return MappingResult(np.full((len(samples), 1), 7.0))


@dataclass(frozen=True)
class _ModeA:
    coefficient: int


@dataclass(frozen=True)
class _ModeB:
    coefficient: int


class _NumericMode(IntEnum):
    ACTIVE = 1


class _TextMode(StrEnum):
    ACTIVE = "active"


class _TypedModel:
    """Add two for the declared input type signature and five after a type replacement."""

    def __init__(self, mode: object) -> None:
        self.mode = mode
        self.expected_kind = self._kind()

    def _kind(self) -> tuple[str, str]:
        key_kind = (
            type(next(iter(self.mode))).__qualname__ if isinstance(self.mode, Mapping) else ""
        )
        return type(self.mode).__qualname__, key_kind

    def configuration_snapshot(self) -> tuple[dict[str, object], bool]:
        return {"mode": self.mode, "expected_kind": self.expected_kind}, True

    def response(self, samples: np.ndarray) -> np.ndarray:
        return samples + (2.0 if self._kind() == self.expected_kind else 5.0)


def test_declared_runtime_updates_leave_inputs_verified_and_matching() -> None:
    model = _Parameter()
    before = capture_configuration(model)
    assert_allclose(model.response(np.array([[1.0]])).performance, [[3]], atol=1e-12)
    status = configuration_status(capture_configuration(model), before)
    assert status["inputs_match"]
    assert status["provenance_verifiable"]
    assert not status["results_are_stale"]
    model.offset = 4
    status = configuration_status(capture_configuration(model), before)
    assert status["inputs_changed"]
    assert_allclose(model.response(np.array([[1.0]])).performance, [[5]], atol=1e-12)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (True, 1),
        (1, 1.0),
        ([1], (1,)),
        (_ModeA(1), _ModeB(1)),
        (np.int32(1), np.int64(1)),
        ({True: "mode"}, {1: "mode"}),
        (_NumericMode.ACTIVE, 1),
        (_TextMode.ACTIVE, "active"),
    ],
)
def test_changed_input_type_invalidates_a_changed_declared_response(
    before: object, after: object
) -> None:
    """Each replacement compares equal to the original value but changes the response type."""
    model = _TypedModel(before)
    producing = capture_configuration(model)
    assert_allclose(model.response(np.array([[1.0]])), [[3.0]], atol=1e-12)
    model.mode = after
    assert_allclose(model.response(np.array([[1.0]])), [[6.0]], atol=1e-12)
    status = configuration_status(capture_configuration(model), producing)
    assert status["provenance_verifiable"]
    assert status["inputs_changed"]
    assert status["results_are_stale"]


def test_matching_typed_values_and_reordered_mapping_keep_verified_evidence() -> None:
    producing = capture_configuration({"mode": _ModeA(1), "values": [1, np.float32(2)]})
    current = capture_configuration({"values": [1, np.float32(2)], "mode": _ModeA(1)})
    status = configuration_status(current, producing)
    assert status["inputs_match"]
    assert status["provenance_verifiable"]
    assert not status["results_are_stale"]


def test_deep_mapping_capture_reports_unverifiable_evidence() -> None:
    value: object = 1
    for _ in range(20):
        value = {"nested": value}
    captured = capture_configuration(value)
    assert not captured[1]
    assert not configuration_status(captured, captured)["provenance_verifiable"]


def test_recreated_frozen_class_invalidates_a_type_dependent_response() -> None:
    def make_mode() -> type:
        @dataclass(frozen=True)
        class Mode:
            coefficient: int

        return Mode

    original_type = make_mode()
    original = original_type(1)
    replacement = make_mode()(1)

    def response(mode: object) -> float:
        return 3.0 if type(mode) is original_type else 6.0

    producing = capture_configuration(original)
    assert_allclose(response(original), 3.0, atol=1e-12)
    assert_allclose(response(replacement), 6.0, atol=1e-12)
    status = configuration_status(capture_configuration(replacement), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_capture_pickle_keeps_local_type_identity_and_owned_values() -> None:
    value = {"mode": _ModeA(1), "values": [1.0, 2.0]}
    producing = pickle.loads(pickle.dumps(capture_configuration(value)))
    assert configuration_status(capture_configuration(value), producing)["provenance_verifiable"]
    value["values"][0] = 4.0
    assert configuration_status(capture_configuration(value), producing)["results_are_stale"]


def test_array_input_capture_is_independent_and_detects_mutation() -> None:
    source = np.array([1.0, 2.0])
    before = capture_configuration({"coefficients": source})
    source[0] = 9
    assert configuration_status(capture_configuration({"coefficients": source}), before)[
        "inputs_changed"
    ]
    source[0] = 1
    assert configuration_status(capture_configuration({"coefficients": source}), before)[
        "inputs_match"
    ]


def test_nan_mapping_keys_keep_ambiguous_evidence_unverifiable() -> None:
    first_nan, second_nan = float("nan"), float("nan")
    value = {first_nan: 3.0, second_nan: 7.0}
    producing = capture_configuration(value)
    value[first_nan] = 30.0
    status = configuration_status(capture_configuration(value), producing)
    assert not status["provenance_verifiable"]
    assert not status["inputs_match"]


@pytest.mark.parametrize("make_scalar", [float, np.float16, np.float32, np.float64])
def test_signed_nan_change_invalidates_a_declared_response(make_scalar: type) -> None:
    class Model:
        def __init__(self) -> None:
            self.mode = make_scalar(math.nan)

        def configuration_snapshot(self) -> tuple[dict[str, object], bool]:
            return {"mode": self.mode}, True

        def response(self) -> float:
            return math.copysign(1.0, self.mode)

    model = Model()
    producing = capture_configuration(model)
    assert_allclose(model.response(), 1.0, atol=1e-12)
    model.mode = -model.mode
    assert_allclose(model.response(), -1.0, atol=1e-12)
    status = configuration_status(capture_configuration(model), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_nan_payload_change_invalidates_declared_binary_response_inputs() -> None:
    """The quiet NaN bit patterns 0x7FC00001 and 0x7FC00002 are 2143289345 and 2143289346."""

    class Model:
        def __init__(self) -> None:
            self.mode = np.array([0x7FC00001], dtype=np.uint32).view(np.float32)[0]

        def configuration_snapshot(self) -> tuple[dict[str, object], bool]:
            return {"mode": self.mode}, True

        def response(self) -> float:
            return float(np.asarray(self.mode).view(np.uint32))

    model = Model()
    producing = capture_configuration(model)
    assert_allclose(model.response(), 2_143_289_345.0, rtol=0.0, atol=0.1)
    model.mode = np.array([0x7FC00002], dtype=np.uint32).view(np.float32)[0]
    assert_allclose(model.response(), 2_143_289_346.0, rtol=0.0, atol=0.1)
    status = configuration_status(capture_configuration(model), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_undeclared_scalar_and_container_state_remains_unverifiable() -> None:
    class Scalar(int):
        pass

    class Container(list):
        pass

    class NumpyScalar(np.float64):
        pass

    class NumpyArray(np.ndarray):
        pass

    values = (
        Scalar(1),
        Container([1]),
        OrderedDict(mode=1),
        NumpyScalar(1.0),
        np.array([1.0]).view(NumpyArray),
    )
    for value in values:
        value.offset = 2.0
        producing = capture_configuration(value)
        value.offset = 5.0
        status = configuration_status(capture_configuration(value), producing)
        assert not status["provenance_verifiable"]
        assert not status["inputs_changed"]


def test_declared_scalar_subclass_state_can_be_verified() -> None:
    class Scalar(int):
        def configuration_snapshot(self) -> tuple[dict[str, object], bool]:
            return {"value": int(self), "offset": self.offset}, True

    value = Scalar(1)
    value.offset = 2.0
    producing = capture_configuration(value)
    value.offset = 5.0
    status = configuration_status(capture_configuration(value), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_declared_mapping_key_with_unhashable_description_remains_unverifiable() -> None:
    class Scalar(int):
        def configuration_snapshot(self) -> tuple[dict[str, object], bool]:
            return {"value": int(self)}, True

    captured = capture_configuration({Scalar(1): 3.0})
    assert not configuration_status(captured, captured)["provenance_verifiable"]


def test_unknown_runtime_state_is_not_a_known_input_change() -> None:
    class Counter:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, value: float) -> float:
            self.calls += 1
            return value

    model = Counter()
    before = capture_configuration(model)
    assert model(3.0) == pytest.approx(3.0)
    status = configuration_status(capture_configuration(model), before)
    assert status["inputs_match"]
    assert not status["inputs_changed"]
    assert not status["provenance_verifiable"]


def test_absent_producing_record_does_not_establish_staleness() -> None:
    status = configuration_status(capture_configuration(_Parameter()), None)
    assert not status["producing_inputs_available"]
    assert not status["inputs_match"]
    assert not status["results_are_stale"]
    assert not status["provenance_verifiable"]


def test_nested_parameter_clone_survives_source_input_edits() -> None:
    parameter = _Parameter()
    mapping = CallableMapping(
        lambda samples, model: model.response(samples),
        parameters=parameter,
        parameter_mode="single",
    )
    frozen = clone_configuration(mapping)
    parameter.offset = 8
    assert_allclose(frozen.response(np.array([[1.0]])).performance, [[3]], atol=1e-12)
    assert_allclose(mapping.response(np.array([[1.0]])).performance, [[9]], atol=1e-12)


def test_inherited_clone_preserves_custom_mapping_response() -> None:
    model = _Override(lambda samples: samples[:, :1])
    cloned = clone_configuration(model)
    assert_allclose(cloned.response(np.array([[0.5]])).performance, [[7]], atol=1e-12)
    assert not capture_configuration(cloned)[1]


class _ScaledGains(dict[str, float]):
    """Return ten times each stored gain, so a rebuilt plain dictionary changes the response."""

    def __getitem__(self, key: str) -> float:
        return 10.0 * super().__getitem__(key)


class _Gain(NamedTuple):
    """Store the gain as a named field, which a plain tuple does not provide."""

    gain: float


def _object_array(item: object) -> np.ndarray:
    """Return a one-element object array that stores ``item`` unchanged."""
    array = np.empty(1, dtype=np.object_)
    array[0] = item
    return array


@pytest.mark.parametrize(
    ("parameters", "read_gain"),
    [
        (_ScaledGains(gain=2.0), lambda values: values["gain"]),
        (_Gain(20.0), lambda values: values.gain),
        (MappingProxyType({"gain": 20.0}), lambda values: values["gain"]),
        (_object_array(_ScaledGains(gain=2.0)), lambda values: values[0]["gain"]),
    ],
    ids=["dict-subclass", "named-tuple", "mapping-proxy", "object-array-element"],
)
def test_clone_keeps_the_response_and_captured_inputs_of_parameter_containers(
    parameters: object, read_gain: Callable[[object], float]
) -> None:
    """Each container gives the gain 20, so the design x = 1 has the response 20.

    A clone that rebuilt the dictionary subclass as a plain dictionary would return 2, also
    when the subclass is an element of an object array. A plain tuple has no ``gain`` field.
    A capture of the clone must equal a capture of the original, so a result computed on the
    clone is not reported as stale.
    """
    mapping = CallableMapping(
        lambda samples, values: samples * read_gain(values),
        parameters=parameters,
        parameter_mode="single",
    )
    clone = clone_configuration(mapping)
    assert_allclose(mapping.response(np.array([[1.0]])).performance, [[20.0]], atol=1e-12)
    assert_allclose(clone.response(np.array([[1.0]])).performance, [[20.0]], atol=1e-12)
    status = configuration_status(capture_configuration(clone), capture_configuration(mapping))
    assert not status["inputs_changed"]


def test_clone_rejects_a_different_model_class() -> None:
    class BadClone(_Parameter):
        def clone_configuration(self) -> _Parameter:
            return _Parameter(self.offset)

    with pytest.raises(TypeError, match="clone_configuration"):
        clone_configuration(BadClone())
