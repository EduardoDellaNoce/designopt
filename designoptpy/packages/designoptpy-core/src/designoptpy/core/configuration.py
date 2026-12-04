# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Capture the declared inputs of a model and clone its configuration.

A configuration capture is an independent, comparable description of the inputs that can
affect the results of a model. It keeps no live reference to the model. A result can store the
capture of the inputs that produced it. :func:`configuration_status` compares it with a later
capture to tell whether the result is stale.

The capture reads only what it can verify. It never infers inputs from arbitrary object
attributes:

- It describes plain scalars, NumPy scalars, enumeration members, the exact container types
  ``dict``, ``list``, ``tuple``, ``range``, ``types.MappingProxyType``, and the core read-only
  mapping, and frozen dataclass records that are not callable and have no ``evaluate`` or
  ``response`` attribute. A plain NumPy array without object entries is described by its shape,
  data type, and a SHA-256 digest of its bytes, so that the capture does not keep a large model
  array. An array with object entries is described element by element.
- An object can declare ``configuration_snapshot()``, which returns ``(inputs, is_complete)``.
  The declaration lists the inputs that affect results and leaves out runtime counters and
  caches. A counter or a cache then does not make a result look stale.
- Every other object is opaque: a callback, a model without a declaration, or a subclass of a
  supported container, which can hold extra state. The capture records its class name, and
  its hidden state is unverifiable.

A capture is verifiable only when every visited value is supported or declared complete. An
opaque object, a mapping key of an unsupported type, two keys with one canonical value (such as
two NaN keys), a NaN in a float layout wider than 8 bytes (which can hold padding), and a visit
beyond the traversal limits each make it unverifiable. Even a complete declaration cannot
certify hidden state in nested callbacks.

The description keeps the concrete type of each value, because equal numbers of different
types can select different model behavior. It keeps the sign and payload bits of a NaN. Each
class gets a random class token, which tells apart recreated classes with the same qualified
name or a reused memory address. The token registry holds each class only through a weak
reference, and a capture holds the class name and token as strings, so it keeps no live class
and can be serialized. A class token is valid only in the capture session and process that
made it, so a capture restored in another process is unverifiable.

Cloning (:func:`clone_configuration`) copies the exact container types that a capture reads,
except an immutable ``range``, so that a capture of the clone equals a capture of the original.
It borrows every other object, so that overridden behavior stays intact.
"""

from __future__ import annotations

import hashlib
import os
import struct
import threading
import uuid
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from types import MappingProxyType
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from .arrays import _FrozenMapping, snapshot_value

type ConfigurationCapture = tuple[object, bool]

_CAPTURE_SESSION = uuid.uuid4().hex
_CLASS_TOKENS: dict[int, tuple[weakref.ReferenceType[type[object]], str]] = {}
_CLASS_TOKEN_LOCK = threading.RLock()


def capture_configuration(value: object) -> ConfigurationCapture:
    """Capture the declared inputs of a value without keeping live model references.

    The module docstring states which values the capture reads and when it is verifiable.

    Parameters
    ----------
    value : object
        Configuration value or collaborator. A collaborator can implement
        ``configuration_snapshot()``, which returns ``(inputs, is_complete)``.

    Returns
    -------
    tuple[object, bool]
        The input description and whether every visited input is verifiable. The traversal visits
        at most 4,096 values and 16 nested levels; a larger input is unverifiable.

    Raises
    ------
    TypeError
        A ``configuration_snapshot()`` declaration returns a completeness flag that is not a bool.
    """
    description, verified = _capture(value, {"remaining": 4096}, 0)
    return ("configuration", (_CAPTURE_SESSION, os.getpid()), description), verified


def configuration_status(
    current: ConfigurationCapture, producing: ConfigurationCapture | None
) -> dict[str, bool | str]:
    """Compare the current capture with the capture that produced a stored result.

    Parameters
    ----------
    current : ConfigurationCapture
        Capture of the inputs now in use, from :func:`capture_configuration`.
    producing : ConfigurationCapture or None
        Capture of the inputs that produced a stored result. None means no producing record.

    Returns
    -------
    dict[str, bool | str]
        ``producing_inputs_available``, ``inputs_match``, ``inputs_changed``,
        ``provenance_verifiable``, and ``results_are_stale`` are bools; ``results_are_stale``
        equals ``inputs_changed``. ``freshness`` is one of:

        - ``"unavailable_producing_inputs"``: ``producing`` is None.
        - ``"changed_inputs"``: the descriptions differ, so the result is stale.
        - ``"matching_unverifiable_inputs"``: the descriptions match, but at least one
          capture is unverifiable.
        - ``"matching_verified_inputs"``: the descriptions match and both are verifiable. Only this
          category certifies a fresh result.
        - ``"unverifiable_producing_inputs"``: ``producing`` comes from another capture session or
          process, so its class tokens cannot be compared. All flags except
          ``producing_inputs_available`` are False.

        Unknown hidden state is not a known input change, so it never sets ``inputs_changed``.
    """
    available = producing is not None
    local_identity = producing is not None and all(
        isinstance(description, tuple)
        and len(description) == 3
        and description[0] == "configuration"
        and description[1] == (_CAPTURE_SESSION, os.getpid())
        for description in (current[0], producing[0])
    )
    if available and not local_identity:
        return {
            "producing_inputs_available": True,
            "inputs_match": False,
            "inputs_changed": False,
            "provenance_verifiable": False,
            "results_are_stale": False,
            "freshness": "unverifiable_producing_inputs",
        }
    matches = producing is not None and current[0] == producing[0]
    changed = available and not matches
    verifiable = producing is not None and current[1] and producing[1]
    if not available:
        freshness = "unavailable_producing_inputs"
    elif changed:
        freshness = "changed_inputs"
    elif not verifiable:
        freshness = "matching_unverifiable_inputs"
    else:
        freshness = "matching_verified_inputs"
    return {
        "producing_inputs_available": available,
        "inputs_match": matches,
        "inputs_changed": changed,
        "provenance_verifiable": verifiable,
        "results_are_stale": changed,
        "freshness": freshness,
    }


def _capture(value: object, budget: dict[str, int], depth: int) -> tuple[object, bool]:
    """Describe one value recursively and report whether its description is verifiable.

    Parameters
    ----------
    value : object
        Declared collaborator, supported plain value, or nested container.
    budget : dict
        Shared ``remaining`` count of values to visit. Each visit decrements it.
    depth : int
        Current nesting level. A level above 16 gives an unverifiable description.

    Returns
    -------
    description : object
        Tagged comparison data of values, class identities, and array digests. An opaque object
        gives a descriptor of its class only.
    complete : bool
        True only when every visited value is supported or declared complete.

    Raises
    ------
    TypeError
        A declaration returns a completeness flag that is not a bool.
    """
    budget["remaining"] -= 1
    if depth > 16 or budget["remaining"] < 0:
        return {"state": "unverifiable_resource_limit"}, False
    declaration = getattr(value, "configuration_snapshot", None)
    if callable(declaration):
        configuration, is_complete = declaration()
        if not isinstance(is_complete, bool):
            raise TypeError("configuration_snapshot must return a bool completeness flag")
        captured, verified = _capture(configuration, budget, depth + 1)
        return ("declared", _type_identity(value), captured, is_complete), is_complete and verified
    if isinstance(value, Enum):
        captured, verified = _capture(value.value, budget, depth + 1)
        return ("enum", _type_identity(value), captured), verified
    if type(value) in (type(None), bool, int, str, bytes):
        return ("scalar", _type_identity(value), value), True
    numpy_scalar = isinstance(value, np.generic) and type(value) is value.dtype.type
    if type(value) is float or (numpy_scalar and isinstance(value, np.floating)):
        if np.isnan(value):
            if type(value) is float:
                representation = struct.pack(">d", value).hex()
            else:
                scalar = np.asarray(value)
                if scalar.dtype.itemsize > 8:
                    # Extended layouts can contain padding with no numerical meaning.
                    return ("scalar", _type_identity(value), "nan"), False
                representation = scalar.tobytes().hex()
            return ("scalar", _type_identity(value), ("nan_bits", representation)), True
        # Text preserves the value without reducing extended NumPy scalar precision.
        representation = (
            value.hex()
            if isinstance(value, float)
            else np.format_float_scientific(value, unique=True)
        )
        return ("scalar", _type_identity(value), representation), True
    if numpy_scalar and isinstance(value, (np.integer, np.bool_)):
        return ("scalar", _type_identity(value), int(value)), True
    if type(value) is np.ndarray and not value.dtype.hasobject:
        digest = hashlib.sha256()
        iterator_flags: tuple[Literal["external_loop", "buffered", "zerosize_ok"], ...] = (
            "external_loop",
            "buffered",
            "zerosize_ok",
        )
        operand_flags: tuple[Literal["readonly"], ...] = ("readonly",)
        iterator = np.nditer(
            value,
            flags=iterator_flags,
            op_flags=operand_flags,
            order="C",
            buffersize=8192,
        )
        for chunk in iterator:
            digest.update(np.asarray(chunk).tobytes(order="C"))
        return (
            "array",
            _type_identity(value),
            value.shape,
            str(value.dtype),
            digest.hexdigest(),
        ), True
    if type(value) in (dict, MappingProxyType, _FrozenMapping):
        mapping = cast(Mapping[object, object], value)
        if any(not isinstance(key, (str, int, float, bool, bytes, type(None))) for key in mapping):
            return {"type": _type_name(value), "state": "unverifiable_mapping_keys"}, False
        result: dict[object, object] = {}
        entries: list[tuple[object, object]] = []
        ambiguous_keys = False
        verified = True
        for key, item in mapping.items():
            captured_key, key_complete = _capture(key, budget, depth + 1)
            if not key_complete:
                verified = False
                break
            try:
                ambiguous_keys = ambiguous_keys or captured_key in result
            except TypeError:
                return {"type": _type_name(value), "state": "unverifiable_mapping_keys"}, False
            captured, complete = _capture(item, budget, depth + 1)
            entries.append((captured_key, captured))
            result[captured_key] = captured
            verified = verified and key_complete and complete
            if budget["remaining"] < 0:
                break
        if ambiguous_keys:
            # Distinct NaN keys can have the same canonical value. Keep every entry.
            return ("mapping", _type_identity(value), "ambiguous_keys", tuple(entries)), False
        return ("mapping", _type_identity(value), result), verified
    if type(value) is np.ndarray:
        limit = max(0, budget["remaining"])
        captured, verified = _capture(tuple(value.flat[:limit]), budget, depth + 1)
        return (
            "object_array",
            _type_identity(value),
            value.shape,
            str(value.dtype),
            captured,
        ), verified and value.size <= limit
    if type(value) in (list, tuple, range):
        captured_items: list[object] = []
        verified = True
        for item in cast(Sequence[object], value):
            captured, complete = _capture(item, budget, depth + 1)
            captured_items.append(captured)
            verified = verified and complete
            if budget["remaining"] < 0:
                break
        return ("sequence", _type_identity(value), tuple(captured_items)), verified
    record_policy = getattr(type(value), "__dataclass_params__", None)
    if (
        is_dataclass(value)
        and not isinstance(value, type)
        and record_policy is not None
        and record_policy.frozen
        and not callable(value)
        and not hasattr(value, "evaluate")
        and not hasattr(value, "response")
    ):
        captured, verified = _capture(
            {item.name: getattr(value, item.name) for item in fields(value)}, budget, depth + 1
        )
        return ("record", _type_identity(value), captured), verified
    descriptor = {"type": _type_name(value), "state": "unverifiable_hidden_state"}
    if callable(value):
        descriptor["module"] = str(getattr(value, "__module__", ""))
        descriptor["name"] = str(getattr(value, "__qualname__", type(value).__qualname__))
    return descriptor, False


def clone_configuration[T](value: T) -> T:
    """Clone declared collaborators and copy supported configuration containers.

    Parameters
    ----------
    value : T
        Model or nested configuration value. A model can implement ``clone_configuration()``,
        which must return an object of the same class.

    Returns
    -------
    T
        One of:

        - the declared clone;
        - a copy of an exact ``dict``, ``list``, ``tuple``, ``types.MappingProxyType``, or core
          read-only mapping, with the same concrete type and cloned entries;
        - a read-only copy of a plain ``numpy.ndarray``. An object array clones each element, and a
          structured array that holds objects clones each field;
        - the same, borrowed object for every other value, for a subclass of a supported container,
          and for values deeper than 16 nested levels.

    Raises
    ------
    TypeError
        A declared ``clone_configuration()`` returns an object of another class.

    Notes
    -----
    A subclass, such as a ``dict`` subclass that overrides item access or a named tuple, is
    borrowed. Rebuilding it as its base type would remove its overridden behavior and change the
    inputs that a model receives.
    """
    return cast(T, _clone(value, 0))


def _clone(value: object, depth: int) -> object:
    """Clone ``value`` at nesting level ``depth``; :func:`clone_configuration` states the rules.

    The exact type checks match :func:`_capture`, so a capture of the clone equals a capture of
    the original.
    """
    if depth > 16:
        return value
    clone = getattr(value, "clone_configuration", None)
    if callable(clone):
        copied = clone()
        if type(copied) is not type(value):
            raise TypeError("clone_configuration must preserve the original model class")
        return copied
    if type(value) in (dict, MappingProxyType, _FrozenMapping):
        mapping = cast(Mapping[object, object], value)
        copied_values = {key: _clone(item, depth + 1) for key, item in mapping.items()}
        if type(value) is dict:
            return copied_values
        if type(value) is MappingProxyType:
            return MappingProxyType(copied_values)
        return _FrozenMapping(copied_values)
    if type(value) is list:
        return [_clone(item, depth + 1) for item in cast(list[object], value)]
    if type(value) is tuple:
        return tuple(_clone(item, depth + 1) for item in cast(tuple[object, ...], value))
    if type(value) is np.ndarray and value.dtype.kind == "O":
        # _capture reads each element of an object array with these exact type rules.
        # snapshot_value would freeze a dict element and turn a list element into a tuple.
        # The original data type keeps any dtype metadata that a model can read.
        copied_array = cast(NDArray[np.object_], np.empty(value.shape, dtype=value.dtype))
        for index in np.ndindex(value.shape):
            copied_array[index] = _clone(value[index], depth + 1)
        copied_array.setflags(write=False)
        return copied_array
    if type(value) is np.ndarray and value.dtype.names is not None and value.dtype.hasobject:
        # A structured array stores named fields. Copy each field array by these same rules,
        # so an object field keeps the exact element types, as in the object-array branch.
        copied_record = np.array(value, copy=True)
        for name in value.dtype.names:
            copied_record[name] = _clone(value[name], depth + 1)
        copied_record.setflags(write=False)
        return copied_record
    if type(value) is np.ndarray:
        return snapshot_value(value)
    return value


def _type_name(value: object) -> str:
    """Return ``"module.QualifiedName"`` of the concrete class of ``value``."""
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _type_identity(value: object) -> tuple[str, str]:
    """Return the qualified class name and the class token of the concrete class of ``value``.

    Notes
    -----
    A recreated class can have the same qualified name or a reused memory address. The weak
    reference confirms that the registered class at an address is still alive, and a new class
    gets a new random token. The registry keeps no strong reference to a class.
    """
    value_type = type(value)
    address = id(value_type)
    with _CLASS_TOKEN_LOCK:
        existing = _CLASS_TOKENS.get(address)
        if existing is not None and existing[0]() is value_type:
            return _type_name(value), existing[1]
        token = uuid.uuid4().hex

        def release(reference: weakref.ReferenceType[type[object]]) -> None:
            """Remove the entry of a collected class, unless a new class reuses the address."""
            with _CLASS_TOKEN_LOCK:
                entry = _CLASS_TOKENS.get(address)
                if entry is not None and entry[0] is reference:
                    del _CLASS_TOKENS[address]

        _CLASS_TOKENS[address] = weakref.ref(value_type, release), token
    return _type_name(value), token
