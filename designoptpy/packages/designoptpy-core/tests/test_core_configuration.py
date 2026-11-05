# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check configuration capture, provenance status, and configuration cloning.

Small models declare the inputs that control their responses. Each test changes a declared or
undeclared input and checks whether the status claims only what the capture can establish.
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

from designoptpy.core import CallableMapping, MappingResult
from designoptpy.core.configuration import (
    capture_configuration,
    clone_configuration,
    configuration_status,
)


class _Parameter:
    """Declare a scalar response offset and exclude counted evaluation work."""

    def __init__(self, offset: float = 2) -> None:
        """Initialize a declared scalar offset and empty runtime diagnostics.

        Parameters
        ----------
        offset : float
            Finite additive response offset, default two.

        Returns
        -------
        None
            No value. Stores offset, resets calls to zero, and sets cache to None.

        Notes
        -----
        Runtime work does not change the response configuration.
        """
        self.offset = offset
        self.calls = 0
        self.cache: np.ndarray | None = None

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Declare only the additive response offset as configuration.

        No input arguments.

        Returns
        -------
        tuple[Mapping[str, float], bool]
            Input mapping and completeness flag, true only for the exact _Parameter class.

        Notes
        -----
        Calls and cache reflect evaluation work. Subclasses may add undeclared response inputs and
        are therefore incomplete.
        """
        return {"offset": self.offset}, type(self) is _Parameter

    def clone_configuration(self) -> _Parameter:
        """Create a fresh base parameter with the same response offset.

        No input arguments.

        Returns
        -------
        _Parameter
            Independent _Parameter with empty runtime diagnostics.

        Notes
        -----
        Cloning response inputs excludes previous calls and cache contents.
        """
        return _Parameter(self.offset)

    def response(self, samples: np.ndarray) -> MappingResult:
        """Add the configured offset to the first sample coordinate and record work.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real sample matrix with at least one column.

        Returns
        -------
        MappingResult
            MappingResult with one performance column. Also increments calls and caches a sample
            copy.

        Notes
        -----
        The response depends on offset and samples, while calls and cache remain excluded runtime
        state.
        """
        self.calls += 1
        self.cache = samples.copy()
        return MappingResult(samples[:, :1] + self.offset)


class _Override(CallableMapping):
    """Override a mapping response without declaring independent subclass cloning."""

    def response(self, samples: np.ndarray) -> MappingResult:
        """Return the subclass's constant performance response.

        Parameters
        ----------
        samples : numpy.ndarray
            Sample matrix whose row count defines the response length.

        Returns
        -------
        MappingResult
            MappingResult with one column of sevens and one row per sample.

        Notes
        -----
        The override intentionally ignores the inherited callback, so losing the concrete subclass
        changes observable behavior.
        """
        return MappingResult(np.full((len(samples), 1), 7.0))


@dataclass(frozen=True)
class _ModeA:
    """Store an integer coefficient in the first concrete configuration-record class.

    Parameters
    ----------
    coefficient : int
        Controlled value shared with ``_ModeB`` to isolate class identity from field equality.
    """

    coefficient: int


@dataclass(frozen=True)
class _ModeB:
    """Store an integer coefficient in a second concrete configuration-record class.

    Parameters
    ----------
    coefficient : int
        Controlled value equal to ``_ModeA``'s value, while its record class remains distinct.
    """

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
        """Store an input value and its original concrete type signature.

        Parameters
        ----------
        mode : _TypedInput
            Controlled heterogeneous configuration input; its type and any mapping-key type affect
            the response.

        Returns
        -------
        None
            No value. Sets mode and the expected kind used by response.

        Notes
        -----
        Equal Python values can select different behavior when their concrete classes differ.
        """
        self.mode = mode
        self.expected_kind = self._kind()

    def _kind(self) -> tuple[str, str]:
        """Describe the current input class and its first mapping-key class.

        No input arguments.

        Returns
        -------
        tuple[str, str]
            Pair of class qualified names; the second entry is empty for nonmapping values.

        Notes
        -----
        The controlled mapping cases contain one key. The signature intentionally observes type
        rather than value equality.
        """
        key_kind = (
            type(next(iter(self.mode))).__qualname__ if isinstance(self.mode, Mapping) else ""
        )
        return type(self.mode).__qualname__, key_kind

    def configuration_snapshot(self) -> tuple[dict[str, _TypedInput | tuple[str, str]], bool]:
        """Declare the input mode and its expected type signature.

        No input arguments.

        Returns
        -------
        tuple[dict[str, _TypedInput | tuple[str, str]], bool]
            Input mapping and a true completeness flag.

        Notes
        -----
        Both fields control the fixture response, so both belong in captured configuration evidence.
        """
        return {"mode": self.mode, "expected_kind": self.expected_kind}, True

    def response(self, samples: np.ndarray) -> np.ndarray:
        """Add two for the original input type signature and five after a change.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real sample matrix.

        Returns
        -------
        numpy.ndarray
            Array equal to samples plus the selected scalar offset.

        Notes
        -----
        Numerically equal replacements can change concrete type and therefore change this response.
        """
        return samples + (2.0 if self._kind() == self.expected_kind else 5.0)


def test_declared_runtime_updates_leave_inputs_verified_and_matching() -> None:
    """Check declared runtime updates leave inputs verified and matching.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The declared offset gives responses three and five before and after a change. Evaluation work
    changes only excluded runtime state.

    Regression: Runtime work must not invalidate declared inputs; offset changes must.
    """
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
    """Check changed input type invalidates a changed declared response.

    Parameters
    ----------
    before : _TypedInput
        Original typed configuration value for the equal-valued replacement case.
    after : _TypedInput
        Equal-valued replacement whose concrete type changes the model response.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Each replacement compares equal to the original value but changes the model response.

    Regression: Equal-valued type changes must invalidate type-dependent results.
    """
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
    """Check matching typed values and reordered mapping keep verified evidence.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Mapping insertion order is irrelevant, but concrete scalar and record types remain part of the
    captured input description.

    Regression: Reordered equal typed mappings must keep verified matching evidence.
    """
    producing = capture_configuration({"mode": _ModeA(1), "values": [1, np.float32(2)]})
    current = capture_configuration({"values": [1, np.float32(2)], "mode": _ModeA(1)})
    status = configuration_status(current, producing)
    assert status["inputs_match"]
    assert status["provenance_verifiable"]
    assert not status["results_are_stale"]


def test_deep_mapping_capture_reports_unverifiable_evidence() -> None:
    """Check deep mapping capture reports unverifiable evidence.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Twenty nested mappings exceed the supported sixteen-level traversal limit, even when a capture
    is compared with itself.

    Regression: Capture-depth limits must not claim complete input knowledge.
    """
    value: object = 1
    for _ in range(20):
        value = {"nested": value}
    captured = capture_configuration(value)
    assert not captured[1]
    assert not configuration_status(captured, captured)["provenance_verifiable"]


def test_recreated_frozen_class_invalidates_a_type_dependent_response() -> None:
    """Check recreated frozen class invalidates a type dependent response.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Distinct local classes can share module and qualified names while selecting different responses.
    Session-local class identity must mark the replacement stale.

    Regression: Recreated classes with the same name must remain distinguishable in provenance.
    """

    def make_mode() -> type:
        """Create a new frozen local class with one coefficient field.

        No input arguments.

        Returns
        -------
        type
            Newly defined Mode class; each call returns a distinct concrete type.

        Notes
        -----
        Module and qualified names remain the same across calls, so only true class identity
        distinguishes them.
        """

        @dataclass(frozen=True)
        class Mode:
            """Store a coefficient in a newly created concrete class for each factory call.

            Parameters
            ----------
            coefficient : int
                Controlled equal value. Recreating the class must still change its identity.
            """

            coefficient: int

        return Mode

    original_type = make_mode()
    original = original_type(1)
    replacement = make_mode()(1)

    def response(mode: object) -> float:
        """Select a scalar response by concrete local class identity.

        Parameters
        ----------
        mode : object
            Instance of the original or recreated local Mode class.

        Returns
        -------
        float
            Three for the original class and six for any replacement class.

        Notes
        -----
        Recreated classes may have identical fields and names while changing type-dependent
        behavior.
        """
        return 3.0 if type(mode) is original_type else 6.0

    producing = capture_configuration(original)
    assert_allclose(response(original), 3.0, atol=1e-12)
    assert_allclose(response(replacement), 6.0, atol=1e-12)
    status = configuration_status(capture_configuration(replacement), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_capture_pickle_keeps_local_type_identity_and_owned_values() -> None:
    """Check capture pickle keeps local type identity and owned values.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    In the same process, restored evidence remains verifiable. Editing a captured list element must
    then establish staleness.

    Regression: Pickled captures must retain local type identity and independent source values.
    """
    value = {"mode": _ModeA(1), "values": [1.0, 2.0]}
    producing = pickle.loads(pickle.dumps(capture_configuration(value)))
    assert configuration_status(capture_configuration(value), producing)["provenance_verifiable"]
    value["values"][0] = 4.0
    assert configuration_status(capture_configuration(value), producing)["results_are_stale"]


def test_array_input_capture_is_independent_and_detects_mutation() -> None:
    """Check array input capture is independent and detects mutation.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Changing one coefficient marks inputs changed; restoring its original value makes the
    independent captures match again.

    Regression: Array captures must detect source mutation without retaining a live alias.
    """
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
    """Check NaN mapping keys keep ambiguous evidence unverifiable.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Distinct NaN keys are unequal even with identical display text. Altering one entry must not be
    certified as an unchanged verifiable mapping.

    Regression: Ambiguous NaN mapping keys must not establish verified matching evidence.
    """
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
    """Check signed NaN change invalidates a declared response.

    Parameters
    ----------
    make_scalar : Callable[[float], float | numpy.float16 | numpy.float32 | numpy.float64]
        Python or NumPy floating-point constructor used for the signed-NaN case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    NaN is not a missing configuration value here. Its sign controls the response, so every tested
    floating-point layout must retain that evidence.

    Regression: Changing NaN sign bits must invalidate a declared sign-dependent response.
    """

    class Model:
        """Declare a signed-NaN input and expose its sign through a scalar response."""

        def __init__(self) -> None:
            """Initialize a positive signed NaN using the captured scalar constructor.

            No input arguments.

            Returns
            -------
            None
                No value. Stores mode as the chosen floating-point NaN.

            Notes
            -----
            The scalar sign bit controls this model's response even though its value is NaN.
            """
            self.mode = make_scalar(math.nan)

        def configuration_snapshot(
            self,
        ) -> tuple[dict[str, float | np.float16 | np.float32 | np.float64], bool]:
            """Declare the signed NaN that controls the scalar response.

            No input arguments.

            Returns
            -------
            tuple[dict[str, float | numpy.float16 | numpy.float32 | numpy.float64], bool]
                Mapping containing mode and a true completeness flag.

            Notes
            -----
            Sign-bit preservation is necessary to detect the response-changing input edit.
            """
            return {"mode": self.mode}, True

        def response(self) -> float:
            """Return the sign of the configured floating-point NaN.

            No input arguments.

            Returns
            -------
            float
                Positive one or negative one, according to mode's sign bit.

            Notes
            -----
            copysign observes NaN sign even though ordinary NaN equality cannot describe that state.
            """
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
    """Check NaN payload change invalidates declared binary response inputs.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The quiet NaN bit patterns 0x7FC00001 and 0x7FC00002 are 2143289345 and 2143289346.

    Regression: Changing NaN payload bits must invalidate a declared bit-dependent response.
    """

    class Model:
        """Declare a float32 NaN input whose payload bits determine the scalar response."""

        def __init__(self) -> None:
            """Initialize a float32 NaN with the controlled payload bit pattern.

            No input arguments.

            Returns
            -------
            None
                No value. Stores mode with unsigned representation 0x7FC00001.

            Notes
            -----
            NaN payload bits can control a response independently of numerical equality.
            """
            self.mode = np.array([0x7FC00001], dtype=np.uint32).view(np.float32)[0]

        def configuration_snapshot(self) -> tuple[dict[str, np.float32], bool]:
            """Declare the NaN payload used by the binary response.

            No input arguments.

            Returns
            -------
            tuple[dict[str, numpy.float32], bool]
                Mapping containing mode and a true completeness flag.

            Notes
            -----
            A complete capture must preserve the float32 payload bits as input evidence.
            """
            return {"mode": self.mode}, True

        def response(self) -> float:
            """Read the configured float32 scalar as unsigned binary data.

            No input arguments.

            Returns
            -------
            float
                Exactly representable float encoding the scalar's uint32 bit pattern.

            Notes
            -----
            Reinterpreting storage, rather than numeric conversion, exposes a NaN payload change in
            the response.
            """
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
    """Check undeclared scalar and container state remains unverifiable.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Scalar and container subclasses may add response inputs outside their base value. Unknown
    attribute changes cannot establish verified freshness or a known declared-input change.

    Regression: Undeclared subclass attributes must not be certified as complete configuration.
    """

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
    """Check declared scalar subclass state can be verified.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The declared base value and offset include the changed input, so modifying the offset
    establishes stale results.

    Regression: Explicit declarations must make scalar-subclass response state verifiable.
    """

    class Scalar(int):
        """Declare both an integer base value and its additional offset as configuration."""

        def configuration_snapshot(self) -> tuple[dict[str, int | float], bool]:
            """Declare the scalar's base value and additional offset attribute.

            No input arguments.

            Returns
            -------
            tuple[dict[str, int | float], bool]
                Mapping containing value and offset, plus a true completeness flag.

            Notes
            -----
            The explicit declaration includes subclass state that a base-integer capture cannot
            infer.
            """
            return {"value": int(self), "offset": self.offset}, True

    value = Scalar(1)
    value.offset = 2.0
    producing = capture_configuration(value)
    value.offset = 5.0
    status = configuration_status(capture_configuration(value), producing)
    assert status["provenance_verifiable"]
    assert status["results_are_stale"]


def test_declared_mapping_key_with_unhashable_description_remains_unverifiable() -> None:
    """Check declared mapping key with unhashable description remains unverifiable.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A scalar key declares a mapping description, which cannot serve as a hashable captured key.
    Incomplete evidence must not be certified.

    Regression: Unhashable descriptions of declared mapping keys must remain unverifiable.
    """

    class Scalar(int):
        """Supply an unhashable declared capture when used as a configuration mapping key."""

        def configuration_snapshot(self) -> tuple[dict[str, int], bool]:
            """Describe a scalar key with an intentionally unhashable mapping.

            No input arguments.

            Returns
            -------
            tuple[dict[str, int], bool]
                Mapping containing the integer value, plus a true completeness flag.

            Notes
            -----
            Mapping-key capture cannot use a mapping as a hashable key, so the enclosing capture
            remains unverifiable.
            """
            return {"value": int(self)}, True

    captured = capture_configuration({Scalar(1): 3.0})
    assert not configuration_status(captured, captured)["provenance_verifiable"]


def test_unknown_runtime_state_is_not_a_known_input_change() -> None:
    """Check unknown runtime state is not a known input change.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The counter mutates its call count but declares no response inputs. Equal descriptive evidence
    can match while remaining unverifiable.

    Regression: Unknown callback runtime state must not be reported as a known input change.
    """

    class Counter:
        """Count calls without declaring inputs, so capture cannot certify its hidden state."""

        def __init__(self) -> None:
            """Initialize a runtime-only call counter.

            No input arguments.

            Returns
            -------
            None
                No value. Sets calls to zero without declaring response configuration.

            Notes
            -----
            Undeclared runtime state cannot prove an input change.
            """
            self.calls = 0

        def __call__(self, value: float) -> float:
            """Count an evaluation and return its input unchanged.

            Parameters
            ----------
            value : float
                Finite scalar passed through as the response.

            Returns
            -------
            float
                The supplied finite scalar value; calls increases by one.

            Notes
            -----
            The response does not depend on the counter, which only tracks runtime work.
            """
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
    """Check absent producing record does not establish staleness.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Without the input record that produced a result, neither a comparison nor a verified freshness
    claim is available.

    Regression: Missing producing evidence must not establish matching inputs or stale results.
    """
    status = configuration_status(capture_configuration(_Parameter()), None)
    assert not status["producing_inputs_available"]
    assert not status["inputs_match"]
    assert not status["results_are_stale"]
    assert not status["provenance_verifiable"]


def test_nested_parameter_clone_survives_source_input_edits() -> None:
    """Check nested parameter clone survives source input edits.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The clone keeps offset two and response three. The live source offset eight gives response nine.

    Regression: Cloned nested parameters must preserve their response after source inputs change.
    """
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
    """Check inherited clone preserves custom mapping response.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The inherited clone path must retain the override returning seven. The undeclared subclass still
    has unverifiable configuration.

    Regression: Clones must keep subclass responses without inventing complete evidence.
    """
    model = _Override(lambda samples: samples[:, :1])
    cloned = clone_configuration(model)
    assert_allclose(cloned.response(np.array([[0.5]])).performance, [[7]], atol=1e-12)
    assert not capture_configuration(cloned)[1]


class _ScaledGains(dict[str, float]):
    """Return ten times each stored gain, so a rebuilt plain dictionary changes the response."""

    def __getitem__(self, key: str) -> float:
        """Return ten times the stored gain selected by key.

        Parameters
        ----------
        key : str
            Existing gain key in the controlled dictionary.

        Returns
        -------
        float
            Finite scaled gain from the underlying dictionary.

        Notes
        -----
        Rebuilding this fixture as a plain dictionary loses the multiplier and changes mapping
        responses.
        """
        return 10.0 * super().__getitem__(key)


class _Gain(NamedTuple):
    """Store the gain as a named field, which a plain tuple does not provide."""

    gain: float


type _GainContainer = _ScaledGains | _Gain | Mapping[str, float] | np.ndarray


def _object_array(item: _ScaledGains) -> np.ndarray:
    """Store an item unchanged in a one-element object array.

    Parameters
    ----------
    item : _ScaledGains
        Controlled gain-mapping instance to store as one opaque array element.

    Returns
    -------
    numpy.ndarray
        Shape-(1,) object array whose only element retains item identity.

    Notes
    -----
    Direct element assignment prevents NumPy from expanding the nested mapping into another shape.
    """
    array = np.empty(1, dtype=np.object_)
    array[0] = item
    return array


def _structured_array(item: _ScaledGains) -> np.ndarray:
    """Store an item unchanged in the object field of a one-element structured array.

    Parameters
    ----------
    item : _ScaledGains
        Controlled gain-mapping instance to store in the ``payload`` field.

    Returns
    -------
    numpy.ndarray
        Shape-(1,) structured array with one object field, ``payload``, that retains item
        identity.

    Notes
    -----
    A structured array stores named fields in each element. Its data type is not ``object``, so
    it reaches a different clone branch than a plain object array.
    """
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
    """Check clone keeps the response and captured inputs of parameter containers.

    Parameters
    ----------
    parameters : _GainContainer
        Controlled gain container whose concrete behavior must survive cloning.
    read_gain : Callable[[_GainContainer], float]
        Callback that reads gain twenty through the selected container's interface.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Each container gives the gain 20, so the design x = 1 has the response 20.

    A clone that rebuilt the dictionary subclass as a plain dictionary would return 2. The same
    holds when the subclass is an element of an object array or of a structured-array field. A
    plain tuple has no
    ``gain`` field. A capture of the clone must equal a capture of the original, so a result
    computed on the clone is not reported as stale.

    Regression: Container clones must keep behavior and captured input meaning.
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
    """Check clone rejects a different model class.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Returning the base _Parameter from BadClone loses the concrete model type and must raise a named
    TypeError.

    Regression: A declared clone must not silently replace its model with a different class.
    """

    class BadClone(_Parameter):
        """Return a base-class clone to exercise rejection of lost concrete model behavior."""

        def clone_configuration(self) -> _Parameter:
            """Return an intentionally invalid base-class replacement for a subclass clone.

            No input arguments.

            Returns
            -------
            _Parameter
                New _Parameter with the same offset but the wrong concrete class.

            Notes
            -----
            Losing BadClone's concrete type violates the declared cloning contract and must be
            rejected.
            """
            return _Parameter(self.offset)

    with pytest.raises(TypeError, match="clone_configuration"):
        clone_configuration(BadClone())
