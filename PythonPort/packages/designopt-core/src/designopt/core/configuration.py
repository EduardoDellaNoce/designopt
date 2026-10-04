"""Capture declared model inputs and preserve configured collaborator behavior.

Copy supported configuration values, exclude undeclared runtime properties, and mark
unknown executable state as unverifiable. Optional declarations identify inputs that affect
results. Counters and caches therefore need not invalidate a model's own calculation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Literal, cast

import numpy as np

from .arrays import snapshot_value

type ConfigurationCapture = tuple[object, bool]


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
    """
    return _capture(value, {"remaining": 4096}, 0)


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
    """
    available = producing is not None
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
    """Visit one configuration value within a shared traversal budget."""
    budget["remaining"] -= 1
    if depth > 16 or budget["remaining"] < 0:
        return {"state": "unverifiable_resource_limit"}, False
    if isinstance(value, Enum):
        captured, verified = _capture(value.value, budget, depth + 1)
        return {"type": _type_name(value), "value": captured}, verified
    if value is None or isinstance(value, (bool, int, str, bytes)):
        return value, True
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return {"state": "nan"}, True
        return float(value), True
    if isinstance(value, np.integer):
        return int(value), True
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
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
        return {
            "array_shape": value.shape,
            "array_dtype": str(value.dtype),
            "array_digest": digest.hexdigest(),
        }, True
    if isinstance(value, Mapping):
        if any(not isinstance(key, (str, int, float, bool, bytes, type(None))) for key in value):
            return {"type": _type_name(value), "state": "unverifiable_mapping_keys"}, False
        result: dict[object, object] = {}
        verified = True
        for key, item in value.items():
            captured, complete = _capture(item, budget, depth + 1)
            result[key] = captured
            verified = verified and complete
            if budget["remaining"] < 0:
                break
        return result, verified
    if isinstance(value, np.ndarray):
        limit = max(0, budget["remaining"])
        captured, verified = _capture(tuple(value.flat[:limit]), budget, depth + 1)
        return {
            "array_shape": value.shape,
            "array_values": captured,
        }, verified and value.size <= limit
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        captured_items: list[object] = []
        verified = True
        for item in value:
            captured, complete = _capture(item, budget, depth + 1)
            captured_items.append(captured)
            verified = verified and complete
            if budget["remaining"] < 0:
                break
        return tuple(captured_items), verified
    declaration = getattr(value, "configuration_snapshot", None)
    if callable(declaration):
        configuration, is_complete = declaration()
        if not isinstance(is_complete, bool):
            raise TypeError("configuration_snapshot must return a bool completeness flag")
        captured, verified = _capture(configuration, budget, depth + 1)
        return {
            "type": _type_name(value),
            "configuration": captured,
            "declaration_complete": is_complete,
        }, is_complete and verified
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
        return _capture(
            {item.name: getattr(value, item.name) for item in fields(value)}, budget, depth + 1
        )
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
    """Copy one declared configuration value while limiting recursive container work."""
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
