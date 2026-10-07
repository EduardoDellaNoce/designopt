"""Capture declared model inputs and preserve configured collaborator behavior.

Copy supported configuration values, exclude undeclared runtime properties, and mark
unknown executable state as unverifiable. Optional declarations identify inputs that affect
results. Counters and caches therefore need not invalidate a model's own calculation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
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

    Notes
    -----
    Traverse supported containers and frozen value records. Never infer configuration
    from arbitrary object properties. Array fingerprints avoid retaining another large
    model array. Limit traversal to 4,096 values and 16 nested levels.
    A complete declaration must exclude runtime counters and caches while including all
    result-affecting inputs. It cannot certify hidden state in nested callbacks.
    Preserve concrete scalar, container, and frozen-record types in each description.
    Equal numerical values can select different model behavior when their types differ.
    Preserve NaN sign and payload bits in ordinary floating-point scalar layouts. Wider
    layouts can contain padding; their NaN evidence remains unverifiable.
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
    current, producing : ConfigurationCapture, optional
        Captured inputs and their verification flags. None means no producing record.

    Returns
    -------
    dict[str, bool | str]
        Matching and changed-input flags, provenance confidence, availability, and a
        freshness category. Unknown hidden state is not a known input change.

    Notes
    -----
    Compare independent input descriptions. Array fingerprints make equality independent
    of array truth-value rules. False changed-input status alone does not certify freshness.
    Class tokens apply within one capture session. Foreign or older serialized descriptions
    provide unavailable identity evidence, rather than a known input change.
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
        Independent supported value copy, declared model clone, or borrowed unknown object.

    Notes
    -----
    Never reconstruct arbitrary models as base classes. Borrow opaque collaborators so
    their overridden behavior remains intact. Their hidden state remains unverifiable.
    Container values deeper than 16 levels remain borrowed and unverifiable.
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
        Exact-class declared clone, copied dictionary or list, or tuple for other sequences.
        Other mappings use owned snapshot storage. Unsupported values remain borrowed.

    Raises
    ------
    TypeError
        If a declared clone changes the collaborator's concrete class.

    Notes
    -----
    Structural container copies isolate supported entries. They do not certify hidden
    subclass state. Explicit model cloning preserves the declared implementation instead
    of reconstructing it as a base class.
    """
    if depth > 16:
        return value
    clone = getattr(value, "clone_configuration", None)
    if callable(clone):
        copied = clone()
        if type(copied) is not type(value):
            raise TypeError("clone_configuration must preserve the original model class")
        return copied
    if isinstance(value, Mapping):
        copied_values = {key: _clone(item, depth + 1) for key, item in value.items()}
        return copied_values if isinstance(value, dict) else snapshot_value(copied_values)
    if isinstance(value, list):
        return [_clone(item, depth + 1) for item in value]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(_clone(item, depth + 1) for item in value)
    return snapshot_value(value)


def _type_name(value: object) -> str:
    """Describe an object class without retaining an executable object reference."""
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
            """Remove only the expired class entry, including address reuse cases."""
            with _CLASS_TOKEN_LOCK:
                entry = _CLASS_TOKENS.get(address)
                if entry is not None and entry[0] is reference:
                    del _CLASS_TOKENS[address]

        _CLASS_TOKENS[address] = weakref.ref(value_type, release), token
    return _type_name(value), token
