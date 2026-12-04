# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check configuration capture, provenance status, and configuration cloning."""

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

from designoptpy.core import CallableMapping, MappingResult
from designoptpy.core.configuration import (
    capture_configuration,
    clone_configuration,
    configuration_status,
)


class _Parameter:
    """Declare a scalar response offset and exclude counted evaluation work."""

    def __init__(self, offset: float = 2) -> None:
        """Store the declared offset and empty runtime diagnostics."""
        self.offset = offset
        self.calls = 0
        self.cache: np.ndarray | None = None

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Declare only the offset; the capture is complete only for the exact class."""
        return {"offset": self.offset}, type(self) is _Parameter

    def clone_configuration(self) -> _Parameter:
        """Create a fresh parameter with the same offset and no runtime diagnostics."""
        return _Parameter(self.offset)

    def response(self, samples: np.ndarray) -> MappingResult:
        """Add the offset to the first sample column and record the call."""
        self.calls += 1
        self.cache = samples.copy()
        return MappingResult(samples[:, :1] + self.offset)


class _Override(CallableMapping):
    """Override a mapping response without declaring independent subclass cloning."""

    def response(self, samples: np.ndarray) -> MappingResult:
        """Return seven for each row and ignore the inherited callback."""
        return MappingResult(np.full((len(samples), 1), 7.0))


@dataclass(frozen=True)
class _ModeA:
    """Store a coefficient in the first of two equal-valued record classes."""

    coefficient: int


@dataclass(frozen=True)
class _ModeB:
    """Store a coefficient in the second of two equal-valued record classes."""

    coefficient: int


class _NumericMode(IntEnum):
    """Define an integer-valued mode whose enum class differs from an ordinary integer."""

    ACTIVE = 1


class _TextMode(StrEnum):
    """Define a text-valued mode whose enum class differs from an ordinary string."""

    ACTIVE = "active"


type _TypedInput = (
    bool
    | int
    | float
    | str
    | list[int]
    | tuple[int, ...]
    | _ModeA
    | _ModeB
    | np.int32
    | np.int64
    | Mapping[int, str]
)


class _TypedModel:
    """Add two for the declared input type signature and five after a type replacement."""

    def __init__(self, mode: _TypedInput) -> None:
        """Store the mode and its original type signature."""
        self.mode = mode
        self.expected_kind = self._kind()

    def _kind(self) -> tuple[str, str]:
        """Return the class names of the mode and of its first mapping key, if any."""
        key_kind = (
            type(next(iter(self.mode))).__qualname__ if isinstance(self.mode, Mapping) else ""
        )
        return type(self.mode).__qualname__, key_kind

    def configuration_snapshot(self) -> tuple[dict[str, _TypedInput | tuple[str, str]], bool]:
        """Declare the mode and its expected type signature."""
        return {"mode": self.mode, "expected_kind": self.expected_kind}, True

    def response(self, samples: np.ndarray) -> np.ndarray:
        """Add two for the original type signature and five after a type change."""
        return samples + (2.0 if self._kind() == self.expected_kind else 5.0)


def test_declared_runtime_updates_leave_inputs_verified_and_matching() -> None:
    """Runtime work keeps declared inputs verified and matching; an offset change does not."""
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
    before: _TypedInput, after: _TypedInput
) -> None:
    """An equal-valued input of another type marks a type-dependent result stale."""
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
    """Reordered mapping keys with equal typed values keep verified matching evidence."""
    producing = capture_configuration({"mode": _ModeA(1), "values": [1, np.float32(2)]})
    current = capture_configuration({"values": [1, np.float32(2)], "mode": _ModeA(1)})
    status = configuration_status(current, producing)
    assert status["inputs_match"]
    assert status["provenance_verifiable"]
    assert not status["results_are_stale"]


def test_deep_mapping_capture_reports_unverifiable_evidence() -> None:
    """A mapping deeper than the capture depth limit gives unverifiable evidence."""
    value: object = 1
    # Twenty levels exceed the supported traversal depth of sixteen.
    for _ in range(20):
        value = {"nested": value}
    captured = capture_configuration(value)
    assert not captured[1]
    assert not configuration_status(captured, captured)["provenance_verifiable"]


def test_recreated_frozen_class_invalidates_a_type_dependent_response() -> None:
    """A recreated class with the same name marks a type-dependent result stale."""

    def make_mode() -> type:
        """Create a new frozen class with the same qualified name on each call."""

        @dataclass(frozen=True)
        class Mode:
            """Store a coefficient in a class that each factory call recreates."""

            coefficient: int

        return Mode

    original_type = make_mode()
    original = original_type(1)
    replacement = make_mode()(1)

    def response(mode: object) -> float:
        """Return three for the original class and six for a recreated class."""
        return 3.0 if type(mode) is original_type else 6.0

    producing = capture_configuration(original)
    assert_allclose(response(original), 3.0, atol=1e-12)
    assert_allclose(response(replacement), 6.0, atol=1e-12)
    status = configuration_status(capture_configuration(replacement), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_capture_pickle_keeps_local_type_identity_and_owned_values() -> None:
    """A pickled capture keeps local type identity and detects a later source list edit."""
    value = {"mode": _ModeA(1), "values": [1.0, 2.0]}
    producing = pickle.loads(pickle.dumps(capture_configuration(value)))
    assert configuration_status(capture_configuration(value), producing)["provenance_verifiable"]
    value["values"][0] = 4.0
    assert configuration_status(capture_configuration(value), producing)["results_are_stale"]


def test_array_input_capture_is_independent_and_detects_mutation() -> None:
    """Array captures detect source mutation and match again after the value is restored."""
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
    """Distinct NaN mapping keys keep the evidence unverifiable after an entry edit."""
    # Distinct NaN keys are unequal, even though they display the same text.
    first_nan, second_nan = float("nan"), float("nan")
    value = {first_nan: 3.0, second_nan: 7.0}
    producing = capture_configuration(value)
    value[first_nan] = 30.0
    status = configuration_status(capture_configuration(value), producing)
    assert not status["provenance_verifiable"]
    assert not status["inputs_match"]


@pytest.mark.parametrize("make_scalar", [float, np.float16, np.float32, np.float64])
def test_signed_nan_change_invalidates_a_declared_response(
    make_scalar: Callable[[float], float | np.float16 | np.float32 | np.float64],
) -> None:
    """A NaN sign change marks a sign-dependent result stale for each float type."""

    class Model:
        """Declare a signed-NaN input and expose its sign through a scalar response."""

        def __init__(self) -> None:
            """Store a positive NaN of the chosen float type."""
            self.mode = make_scalar(math.nan)

        def configuration_snapshot(
            self,
        ) -> tuple[dict[str, float | np.float16 | np.float32 | np.float64], bool]:
            """Declare the signed NaN that controls the response."""
            return {"mode": self.mode}, True

        def response(self) -> float:
            """Return the sign of the NaN as plus or minus one."""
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
    """A change of NaN payload bits marks a bit-dependent result stale."""

    class Model:
        """Declare a float32 NaN input whose payload bits determine the scalar response."""

        def __init__(self) -> None:
            """Store a float32 NaN with the bit pattern 0x7FC00001."""
            self.mode = np.array([0x7FC00001], dtype=np.uint32).view(np.float32)[0]

        def configuration_snapshot(self) -> tuple[dict[str, np.float32], bool]:
            """Declare the float32 NaN whose payload bits control the response."""
            return {"mode": self.mode}, True

        def response(self) -> float:
            """Return the uint32 bit pattern of the mode as a float."""
            return float(np.asarray(self.mode).view(np.uint32))

    model = Model()
    producing = capture_configuration(model)
    # The quiet NaN bit patterns 0x7FC00001 and 0x7FC00002 are 2143289345 and 2143289346.
    assert_allclose(model.response(), 2_143_289_345.0, rtol=0.0, atol=0.1)
    model.mode = np.array([0x7FC00002], dtype=np.uint32).view(np.float32)[0]
    assert_allclose(model.response(), 2_143_289_346.0, rtol=0.0, atol=0.1)
    status = configuration_status(capture_configuration(model), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_undeclared_scalar_and_container_state_remains_unverifiable() -> None:
    """Undeclared state on scalar, container, and array subclasses stays unverifiable."""

    class Scalar(int):
        """Attach undeclared state to an integer subclass for configuration-capture checks."""

        pass

    class Container(list):
        """Attach undeclared state to a list subclass for configuration-capture checks."""

        pass

    class NumpyScalar(np.float64):
        """Attach undeclared state to a NumPy scalar subclass for capture checks."""

        pass

    class NumpyArray(np.ndarray):
        """Attach undeclared state to a NumPy array subclass for capture checks."""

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
    """Declared state on a scalar subclass is verifiable, and its change is stale."""

    class Scalar(int):
        """Declare both an integer base value and its additional offset as configuration."""

        def configuration_snapshot(self) -> tuple[dict[str, int | float], bool]:
            """Declare the base value and the offset attribute."""
            return {"value": int(self), "offset": self.offset}, True

    value = Scalar(1)
    value.offset = 2.0
    producing = capture_configuration(value)
    value.offset = 5.0
    status = configuration_status(capture_configuration(value), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_declared_mapping_key_with_unhashable_description_remains_unverifiable() -> None:
    """A mapping key with an unhashable declared description keeps the capture unverifiable."""

    class Scalar(int):
        """Supply an unhashable declared capture when used as a configuration mapping key."""

        def configuration_snapshot(self) -> tuple[dict[str, int], bool]:
            """Describe the key with a mapping, which is not hashable."""
            return {"value": int(self)}, True

    captured = capture_configuration({Scalar(1): 3.0})
    assert not configuration_status(captured, captured)["provenance_verifiable"]


def test_unknown_runtime_state_is_not_a_known_input_change() -> None:
    """Undeclared runtime state of a callback is unverifiable, not a known input change."""

    class Counter:
        """Count calls without declaring inputs, so capture cannot certify its hidden state."""

        def __init__(self) -> None:
            """Start the undeclared call counter at zero."""
            self.calls = 0

        def __call__(self, value: float) -> float:
            """Count the call and return the value unchanged."""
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
    """A missing producing record gives neither matching inputs nor stale results."""
    status = configuration_status(capture_configuration(_Parameter()), None)
    assert not status["producing_inputs_available"]
    assert not status["inputs_match"]
    assert not status["results_are_stale"]
    assert not status["provenance_verifiable"]


def test_nested_parameter_clone_survives_source_input_edits() -> None:
    """A cloned mapping keeps its nested parameter response after the source offset changes."""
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
    """The inherited clone keeps a subclass response without claiming complete evidence."""
    model = _Override(lambda samples: samples[:, :1])
    cloned = clone_configuration(model)
    assert_allclose(cloned.response(np.array([[0.5]])).performance, [[7]], atol=1e-12)
    assert not capture_configuration(cloned)[1]


class _ScaledGains(dict[str, float]):
    """Return ten times each stored gain, so a rebuilt plain dictionary changes the response."""

    def __getitem__(self, key: str) -> float:
        """Return ten times the stored gain."""
        return 10.0 * super().__getitem__(key)


class _Gain(NamedTuple):
    """Store the gain as a named field, which a plain tuple does not provide."""

    gain: float


type _GainContainer = _ScaledGains | _Gain | Mapping[str, float] | np.ndarray


def _object_array(item: _ScaledGains) -> np.ndarray:
    """Store an item unchanged as the only element of an object array."""
    array = np.empty(1, dtype=np.object_)
    # Element assignment keeps NumPy from expanding the mapping into another shape.
    array[0] = item
    return array


def _structured_array(item: _ScaledGains) -> np.ndarray:
    """Store an item unchanged in the object field ``payload`` of a structured array."""
    # A structured data type is not ``object``, so its clone takes another branch.
    array = np.empty(1, dtype=[("payload", np.object_)])
    array["payload"][0] = item
    return array


@pytest.mark.parametrize(
    ("parameters", "read_gain"),
    [
        (_ScaledGains(gain=2.0), lambda values: values["gain"]),
        (_Gain(20.0), lambda values: values.gain),
        (MappingProxyType({"gain": 20.0}), lambda values: values["gain"]),
        (_object_array(_ScaledGains(gain=2.0)), lambda values: values[0]["gain"]),
        (
            _structured_array(_ScaledGains(gain=2.0)),
            lambda values: values["payload"][0]["gain"],
        ),
    ],
    ids=[
        "dict-subclass",
        "named-tuple",
        "mapping-proxy",
        "object-array-element",
        "structured-object-field",
    ],
)
def test_clone_keeps_the_response_and_captured_inputs_of_parameter_containers(
    parameters: _GainContainer, read_gain: Callable[[_GainContainer], float]
) -> None:
    """Cloning keeps the response and the captured inputs of each parameter container type."""
    mapping = CallableMapping(
        lambda samples, values: samples * read_gain(values),
        parameters=parameters,
        parameter_mode="single",
    )
    clone = clone_configuration(mapping)
    assert_allclose(mapping.response(np.array([[1.0]])).performance, [[20.0]], atol=1e-12)
    # Each container gives the gain 20. A clone that rebuilt the dictionary subclass as a
    # plain dictionary gives 2, and a plain tuple has no ``gain`` field.
    assert_allclose(clone.response(np.array([[1.0]])).performance, [[20.0]], atol=1e-12)
    status = configuration_status(capture_configuration(clone), capture_configuration(mapping))
    assert not status["inputs_changed"]


def test_clone_rejects_a_different_model_class() -> None:
    """A declared clone that returns another class raises a ``TypeError``."""

    class BadClone(_Parameter):
        """Return a base-class clone to exercise rejection of lost concrete model behavior."""

        def clone_configuration(self) -> _Parameter:
            """Return a base-class clone, which loses the subclass."""
            return _Parameter(self.offset)

    with pytest.raises(TypeError, match="clone_configuration"):
        clone_configuration(BadClone())
