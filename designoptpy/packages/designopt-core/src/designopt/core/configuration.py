# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Capture declared model inputs and preserve configured collaborator behavior.

The module copies supported configuration values, excludes undeclared runtime properties,
and marks unknown executable state as unverifiable. Optional declarations identify inputs
that affect results. Counters and caches therefore need not invalidate a model's own
calculation.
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
    """Capture declared inputs without retaining live model references.

    Parameters
    ----------
    value : object
        Configuration value or collaborator. A collaborator can implement
        ``configuration_snapshot()`` returning ``(inputs, is_complete)``.

    Returns
    -------
    tuple[object, bool]
        Independent comparable input description and whether every visited input is
        verifiable. Unknown objects and callbacks remain descriptive references.

    Raises
    ------
    TypeError
        If a ``configuration_snapshot()`` declaration returns a completeness flag that is
        not Boolean.

    Notes
    -----
    The function traverses supported containers and frozen value records. It never infers
    configuration from arbitrary object properties. Array fingerprints avoid retaining
    another large model array. Traversal is limited to 4,096 values and 16 nested levels.
    A complete declaration must exclude runtime counters and caches while including all
    result-affecting inputs. It cannot certify hidden state in nested callbacks.
    Each description preserves concrete scalar, container, and frozen-record types.
    Equal numerical values can select different model behavior when their types differ.
    Each description also preserves NaN sign and payload bits in ordinary floating-point
    scalar layouts. Wider layouts can contain padding; their NaN evidence remains
    unverifiable.
    Weak class tokens distinguish classes with the same module and qualified name. Tokens
    contain strings, retain no live classes, and support serialization. Their identity applies
    only within this process. Captures restored in another process remain unverifiable.
    Plain supported containers expose all their stored values. Undeclared subclasses can
    contain additional state and therefore remain unverifiable.
    """
    description, verified = _capture(value, {"remaining": 4096}, 0)
    return ("configuration", (_CAPTURE_SESSION, os.getpid()), description), verified


def configuration_status(
    current: ConfigurationCapture, producing: ConfigurationCapture | None
) -> dict[str, bool | str]:
    """Separate changed inputs, matching unknown state, and missing producing records.

    Parameters
    ----------
    current : ConfigurationCapture
        Capture of the inputs now in use, from :func:`capture_configuration`.
    producing : ConfigurationCapture or None
        Capture of the inputs that produced a stored result. None means no producing record.

    Returns
    -------
    dict[str, bool | str]
        Six entries. ``producing_inputs_available``, ``inputs_match``, ``inputs_changed``,
        ``provenance_verifiable``, and ``results_are_stale`` are Boolean flags.
        ``freshness`` is one of ``"unavailable_producing_inputs"``, ``"changed_inputs"``,
        ``"matching_unverifiable_inputs"``, ``"matching_verified_inputs"``, or
        ``"unverifiable_producing_inputs"``. Unknown hidden state is not a known input
        change.

    Notes
    -----
    Compare independent input descriptions. Array fingerprints make equality independent
    of array truth-value rules. False changed-input status alone does not certify freshness;
    only ``"matching_verified_inputs"`` does. Class tokens apply within one capture session
    and one process. A description from another session or process gives the category
    ``"unverifiable_producing_inputs"``: its identity evidence is unavailable, which is not a
    known input change.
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
    """Capture one configuration value and report whether its input evidence is complete.

    Parameters
    ----------
    value : object
        Declared collaborator, supported plain value, or nested configuration container.
    budget : dict
        Shared ``remaining`` entry count. Each recursive visit decrements this count.
    depth : int
        Current nesting level. Levels above 16 produce incomplete resource-limit evidence.

    Returns
    -------
    description : object
        Independent comparison data containing values, type tokens, or array digests.
        Opaque objects produce a descriptor without inspecting unknown instance state.
    complete : bool
        True only when every visited input has supported or explicitly declared evidence.
        Ambiguous canonical mapping keys and truncated visits remain incomplete.

    Raises
    ------
    TypeError
        If a declaration returns a completeness flag that is not Boolean.

    Notes
    -----
    Recursive tags distinguish concrete value types as well as their values. Shared visit
    limits bound container traversal. Array digests avoid retaining live array references.
    Incomplete descriptions can support comparison but cannot certify fresh results.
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
        Model or nested configuration value. A model can implement
        ``clone_configuration()``. Its clone must preserve the exact model class.

    Returns
    -------
    T
        Declared model clone, independent copy of a supported container with the same
        concrete type, or the same borrowed object.

    Raises
    ------
    TypeError
        If a declared ``clone_configuration()`` returns an object of another class.

    Notes
    -----
    Copy only the exact container types that :func:`capture_configuration` reads: ``dict``,
    ``list``, ``tuple``, ``types.MappingProxyType``, the core read-only mapping, and plain
    ``numpy.ndarray``. An object array (data type ``object``) copies each element by these
    same rules. A structured array (named fields in each element) that holds objects copies
    each field array by these same rules. A subclass of these types, such as a dictionary
    subclass that overrides item access or a named tuple, is borrowed. Rebuilding it as its base
    type would remove its overridden behavior and change the inputs that a model receives. A copy
    keeps the concrete container type, so a capture of the clone equals a capture of the original.
    Borrow opaque collaborators so their overridden behavior remains intact. Their hidden
    state remains unverifiable. Container values deeper than 16 levels remain borrowed and
    unverifiable.
    """
    return cast(T, _clone(value, 0))


def _clone(value: object, depth: int) -> object:
    """Clone a declared collaborator or copy a supported container within the nesting limit.

    Parameters
    ----------
    value : object
        Value to clone. A collaborator can implement ``clone_configuration()``.
    depth : int
        Current nesting level. Values deeper than 16 levels remain borrowed.

    Returns
    -------
    object
        One of these results:

        - an exact-class declared clone;
        - a copied ``dict``, ``list``, ``tuple``, ``MappingProxyType``, or core read-only
          mapping of the same concrete type;
        - an independent read-only copy of a plain NumPy array.

        An object array (data type ``object``) copies each element by these same rules, and a
        structured array that holds objects copies each named field by these same rules. Every
        other value, including a subclass of a supported container, is the same borrowed
        object.

    Raises
    ------
    TypeError
        If a declared clone changes the collaborator's concrete class.

    Notes
    -----
    The exact type checks match :func:`_capture`. Copies isolate the supported entries, and
    the unchanged concrete types keep the clone's capture equal to the original capture.
    Explicit model cloning preserves the declared implementation instead of reconstructing it
    as a base class.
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
    """Describe an object class without retaining an executable object reference.

    Parameters
    ----------
    value : object
        Value whose concrete class is described.

    Returns
    -------
    str
        ``"module.QualifiedName"`` of the concrete class.
    """
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _type_identity(value: object) -> tuple[str, str]:
    """Assign a serializable identity token without retaining the concrete class.

    Parameters
    ----------
    value : object
        Value whose concrete class determines its identity.

    Returns
    -------
    tuple of str
        Qualified class name and process-local random class token.

    Notes
    -----
    Recreated classes can share a qualified name or reuse a released memory address.
    A weak reference confirms the live class for each address. A fresh random token
    distinguishes each new class while the capture keeps only the token strings.
    """
    value_type = type(value)
    address = id(value_type)
    with _CLASS_TOKEN_LOCK:
        existing = _CLASS_TOKENS.get(address)
        if existing is not None and existing[0]() is value_type:
            return _type_name(value), existing[1]
        token = uuid.uuid4().hex

        def release(reference: weakref.ReferenceType[type[object]]) -> None:
            """Remove only the expired class entry, including address reuse cases.

            Python calls this weak-reference callback after the class is garbage collected.

            Parameters
            ----------
            reference : weakref.ReferenceType
                The expired weak reference. The entry is removed only when it still stores
                this reference, so a new class at a reused address keeps its token.

            Returns
            -------
            None
                Remove the matching expired entry from the process-local class-token registry.
                A replacement entry at the same address remains unchanged.
            """
            with _CLASS_TOKEN_LOCK:
                entry = _CLASS_TOKENS.get(address)
                if entry is not None and entry[0] is reference:
                    del _CLASS_TOKENS[address]

        _CLASS_TOKENS[address] = weakref.ref(value_type, release), token
    return _type_name(value), token
