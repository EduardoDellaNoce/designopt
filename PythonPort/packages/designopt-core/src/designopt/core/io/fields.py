"""Select, rename, and flatten mapping fields without executing their values.

Return references to selected values. Apply explicit policies when a field is missing or
two fields share a destination name. Separating field selection from value evaluation
prevents callbacks from running during configuration extraction.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence


def extract_fields(
    source: Mapping[str, object],
    desired_fields: Sequence[str] | None = None,
    *,
    rename: Mapping[str, str] | None = None,
    field_markers: Sequence[str] = (),
    nested_fields: Sequence[str] = (),
    remove_field_markers: bool = True,
    missing: str = "warning",
    collision: str = "error",
    defaults: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Copy selected field references and apply the configured missing-field and
    collision policies.

    Selection and renaming change field names without evaluating their values.

    Explicit field selection is case-sensitive. Prefix and nested-field selection are
    case-insensitive. Nested scalar mappings are flattened one level. ``rename`` applies
    to explicit selection; prefix removal applies only to prefix selection. Defaults
    fill missing explicitly selected fields before the missing policy is applied.
    Values, including callables and nested objects, are copied by reference and never
    invoked.

    Parameters
    ----------
    source : mapping of str to object
        Source mapping. Keys must be nonempty strings.
    desired_fields : sequence of str or None
        Explicit fields to copy, or all source fields when omitted.
    rename : mapping of str to str or None
        Destination name for each explicitly selected source field.
    field_markers, nested_fields : sequence of str
        Optional prefixes and names of mappings to flatten.
    remove_field_markers : bool
        Remove matched prefixes unless doing so leaves an empty name.
    missing : {'warning', 'error', 'ignore'}
        Response to missing explicit or nested fields.
    collision : {'error', 'warning', 'overwrite'}
        Response to destination collisions. Warning retains the last value.
    defaults : mapping of str to object or None
        Fallback values for missing explicit fields; callables remain values.

    Returns
    -------
    dict
        Selected fields in resolution order.
    """
    if not isinstance(source, Mapping):
        raise TypeError("source must be a mapping")
    _names(tuple(source), "source keys")
    selected = tuple(source) if desired_fields is None else _names(desired_fields, "desired_fields")
    markers = _names(field_markers, "field_markers")
    nested = _names(nested_fields, "nested_fields")
    if missing not in {"warning", "error", "ignore"}:
        raise ValueError("missing must be warning, error, or ignore")
    if collision not in {"warning", "error", "overwrite"}:
        raise ValueError("collision must be warning, error, or overwrite")
    if not isinstance(remove_field_markers, bool):
        raise TypeError("remove_field_markers must be boolean")
    renames = {} if rename is None else rename
    fallback = {} if defaults is None else defaults
    if not isinstance(renames, Mapping) or not isinstance(fallback, Mapping):
        raise TypeError("rename and defaults must be mappings")
    _names(tuple(renames), "rename keys")
    _names(tuple(renames.values()), "rename destinations")
    output: dict[str, object] = {}
    for name in selected:
        if name in source:
            _put(output, renames.get(name, name), source[name], collision)
        elif name in fallback:
            _put(output, renames.get(name, name), fallback[name], collision)
        else:
            _missing(name, missing)
    for marker in markers:
        for name, value in source.items():
            if name.casefold().startswith(marker.casefold()):
                target = name[len(marker) :] if remove_field_markers else name
                _put(output, target or name, value, collision)
    for requested in nested:
        matches = [name for name in source if name.casefold() == requested.casefold()]
        if not matches:
            _missing(requested, missing)
            continue
        if len(matches) != 1:
            raise ValueError(f"nested_fields has ambiguous name {requested!r}")
        value = source[matches[0]]
        if not isinstance(value, Mapping):
            raise TypeError(f"nested field {requested!r} must be a mapping")
        _names(tuple(value), "nested keys")
        for name, item in value.items():
            _put(output, name, item, collision)
    return output


def _names(values: Sequence[str], name: str) -> tuple[str, ...]:
    """Validate a sequence of field names and reject a single string."""
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of field names")
    names = tuple(values)
    if any(not isinstance(item, str) or not item for item in names):
        raise ValueError(f"{name} must contain nonempty strings")
    return names


def _put(output: dict[str, object], name: str, value: object, policy: str) -> None:
    """Apply the configured policy when a destination field already exists."""
    if name in output:
        if policy == "error":
            raise ValueError(f"field collision for {name!r}")
        if policy == "warning":
            warnings.warn(f"field collision for {name!r}", UserWarning, stacklevel=3)
    output[name] = value


def _missing(name: str, policy: str) -> None:
    """Apply the configured policy when a selected source field is absent."""
    if policy == "error":
        raise KeyError(name)
    if policy == "warning":
        warnings.warn(f"missing field {name!r}", UserWarning, stacklevel=3)
