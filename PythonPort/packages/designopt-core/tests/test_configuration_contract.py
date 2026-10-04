"""Check declared input capture and preservation of custom model behavior.

Small models distinguish response inputs from counters and caches. Input descriptions
support comparison without retaining mutable model references.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum, IntEnum, StrEnum

import numpy as np
import pytest

from designopt.core import CallableMapping, MappingResult
from designopt.core.configuration import (
    capture_configuration,
    clone_configuration,
    configuration_status,
)


class _Parameter:
    """Declare a scalar response offset and exclude counted evaluation work."""

    def __init__(self, offset: float = 2) -> None:
        """Store the scalar offset and initialize runtime evidence."""
        self.offset = offset
        self.calls = 0
        self.cache: np.ndarray | None = None

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the offset as the complete model input."""
        return {"offset": self.offset}, type(self) is _Parameter

    def clone_configuration(self) -> _Parameter:
        """Copy the offset independently without carrying counters or cache."""
        return _Parameter(self.offset)

    def response(self, samples: np.ndarray) -> MappingResult:
        """Add the offset to each first coordinate and record runtime evidence."""
        self.calls += 1
        self.cache = samples.copy()
        return MappingResult(samples[:, :1] + self.offset)


class _Override(CallableMapping):
    """Override a mapping without declaring independent subclass cloning."""

    def response(self, samples: np.ndarray) -> MappingResult:
        """Return literal seven instead of the inherited callback output."""
        return MappingResult(np.full((len(samples), 1), 7.0))


def test_declared_runtime_updates_leave_inputs_verified_and_matching() -> None:
    """Counting and caching do not change a declared affine response input."""
    model = _Parameter()
    before = capture_configuration(model)
    np.testing.assert_allclose(model.response(np.array([[1.0]])).performance, [[3]], atol=1e-12)
    status = configuration_status(capture_configuration(model), before)
    assert status["inputs_match"]
    assert status["provenance_verifiable"]
    assert not status["results_are_stale"]
    model.offset = 4
    status = configuration_status(capture_configuration(model), before)
    assert status["inputs_changed"]
    np.testing.assert_allclose(model.response(np.array([[1.0]])).performance, [[5]], atol=1e-12)


def test_nested_parameter_clone_survives_source_input_edits() -> None:
    """Declared parameter copying isolates a callback from later source edits."""
    parameter = _Parameter()
    mapping = CallableMapping(
        lambda samples, model: model.response(samples),
        parameters=parameter,
        parameter_mode="single",
    )
    frozen = clone_configuration(mapping)
    parameter.offset = 8
    np.testing.assert_allclose(frozen.response(np.array([[1.0]])).performance, [[3]], atol=1e-12)
    np.testing.assert_allclose(mapping.response(np.array([[1.0]])).performance, [[9]], atol=1e-12)


def test_inherited_clone_preserves_custom_mapping_response() -> None:
    """An undeclared subclass remains its original implementation and stays unverifiable."""
    model = _Override(lambda samples: samples[:, :1])
    cloned = clone_configuration(model)
    np.testing.assert_allclose(cloned.response(np.array([[0.5]])).performance, [[7]], atol=1e-12)
    assert not capture_configuration(cloned)[1]


def test_unknown_runtime_state_is_not_a_known_input_change() -> None:
    """Opaque objects keep unknown provenance without comparing incidental counters."""

    class Counter:
        """Return the input independently of a public work counter."""

        def __init__(self) -> None:
            """Initialize counted work."""
            self.calls = 0

        def __call__(self, value: float) -> float:
            """Count work and preserve the observable response."""
            self.calls += 1
            return value

    model = Counter()
    before = capture_configuration(model)
    assert model(3.0) == pytest.approx(3.0)
    status = configuration_status(capture_configuration(model), before)
    assert status["inputs_match"]
    assert not status["inputs_changed"]
    assert not status["provenance_verifiable"]


def test_array_input_capture_is_independent_and_detects_mutation() -> None:
    """Numeric array edits cannot rewrite the producing input description."""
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


def test_absent_producing_record_does_not_establish_staleness() -> None:
    """Missing input evidence is distinct from a measured configuration change."""
    status = configuration_status(capture_configuration(_Parameter()), None)
    assert not status["producing_inputs_available"]
    assert not status["inputs_match"]
    assert not status["results_are_stale"]
    assert not status["provenance_verifiable"]


def test_clone_rejects_a_different_model_class() -> None:
    """A clone cannot silently replace a custom implementation with its base model."""

    class BadClone(_Parameter):
        """Return the wrong configured model class."""

        def clone_configuration(self) -> _Parameter:
            """Simulate an implementation-losing clone."""
            return _Parameter(self.offset)

    with pytest.raises(TypeError, match="clone_configuration"):
        clone_configuration(BadClone())


@pytest.mark.parametrize("numeric", [False, True])
def test_enum_replacement_invalidates_response_configuration(numeric: bool) -> None:
    """A plain scalar replacing a typed mode cannot preserve verified producing inputs."""

    class NumericMode(IntEnum):
        """Represent a numeric model mode whose type affects its response."""

        ACTIVE = 1

    class TextMode(StrEnum):
        """Represent a text model mode whose type affects its response."""

        ACTIVE = "active"

    class Model:
        """Declare the mode and use its enum type when calculating a response."""

        def __init__(self) -> None:
            """Initialize a declared typed mode."""
            self.mode: Enum | int | str = NumericMode.ACTIVE if numeric else TextMode.ACTIVE

        def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
            """Declare the complete response input."""
            return {"mode": self.mode}, True

        def response(self, samples: np.ndarray) -> np.ndarray:
            """Change the physical response when the configured mode loses its enum type."""
            return samples + (2.0 if isinstance(self.mode, Enum) else 5.0)

    model = Model()
    producing = capture_configuration(model)
    np.testing.assert_allclose(model.response(np.array([[1.0]])), [[3.0]], atol=1e-12)
    model.mode = 1 if numeric else "active"
    np.testing.assert_allclose(model.response(np.array([[1.0]])), [[6.0]], atol=1e-12)
    status = configuration_status(capture_configuration(model), producing)
    assert status["provenance_verifiable"]
    assert status["inputs_changed"]
    assert status["results_are_stale"]
