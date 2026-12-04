# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select, rename, and flatten mapping fields without evaluating their values.

A configuration mapping can hold functions or other callable objects. Field extraction only
moves references: it never calls a value, so no supplied function runs while a
configuration is assembled. The result is a shallow copy: a new dictionary whose values are
the same Python objects as in the source. A change to a mutable value is therefore visible
through both the source and the result.

Fields are resolved in a fixed order: explicit fields, then prefixed fields, then the fields
of nested mappings. Explicit policies decide what happens when a field is missing or when two
fields resolve to one destination name. The collision policies apply in resolution order, so
with ``'warning'`` or ``'overwrite'`` the kept value can depend on the mapping order.

Examples
--------
>>> source = {"x_width": 2.0, "x_height": 3.0, "solver": {"tolerance": 1e-6}}
>>> extract_fields(source, [], field_markers=["x_"], nested_fields=["solver"])
{'width': 2.0, 'height': 3.0, 'tolerance': 1e-06}
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

from designoptpy.core.choices import parse_choice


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
    """Copy references to selected fields under explicit missing-field and collision policies.

    Explicit selection is case-sensitive. Prefix selection and nested-field names are
    case-insensitive. A nested mapping is flattened one level. ``rename`` applies only to
    explicit fields; prefix removal applies only to prefixed fields.

    Parameters
    ----------
    source : mapping of str to object
        Source mapping. Keys must be nonempty strings.
    desired_fields : sequence of str or None, default=None
        Explicit fields to copy. None selects every source field.
    rename : mapping of str to str or None, default=None
        Destination name of each explicitly selected source field. None renames nothing.
    field_markers : sequence of str, default=()
        Prefixes. Every source field whose name starts with a prefix is selected.
    nested_fields : sequence of str, default=()
        Names of source fields that hold mappings. Their items are copied one level up.
    remove_field_markers : bool, default=True
        Remove the matched prefix from the destination name, unless that leaves an empty name.
    missing : {'warning', 'error', 'ignore'}, default='warning'
        Response to an absent explicit or nested field. No policy adds a placeholder.
    collision : {'error', 'warning', 'overwrite'}, default='error'
        Response when a destination name is already taken. 'warning' and 'overwrite' keep the
        last value.
    defaults : mapping of str to object or None, default=None
        Values for absent explicit fields, applied before the ``missing`` policy. None gives no
        defaults.

    Returns
    -------
    dict of str to object
        Selected fields in resolution order (see the module docstring).

    Raises
    ------
    TypeError
        If ``source``, ``rename``, ``defaults``, a name sequence, or a selected nested field has
        an unsupported type, a name sequence is a single string, a policy is not a string, or
        ``remove_field_markers`` is not a Boolean.
    ValueError
        If a name is not a nonempty string, a policy is unknown, a nested name matches more
        than one source field, or ``collision='error'`` meets a taken destination.
    KeyError
        If ``missing='error'`` meets an absent field.

    Warns
    -----
    UserWarning
        If ``missing='warning'`` meets an absent field, or ``collision='warning'`` meets a taken
        destination.
    """
    if not isinstance(source, Mapping):
        raise TypeError("source must be a mapping")
    _names(tuple(source), "source keys")
    selected = tuple(source) if desired_fields is None else _names(desired_fields, "desired_fields")
    markers = _names(field_markers, "field_markers")
    nested = _names(nested_fields, "nested_fields")
    missing = parse_choice(missing, ("warning", "error", "ignore"), name="missing")
    collision = parse_choice(collision, ("warning", "error", "overwrite"), name="collision")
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
    """Validate a sequence of field names; reject a single string, which would select characters.

    Raises
    ------
    TypeError
        If ``values`` is a string or not a sequence.
    ValueError
        If a name is not a nonempty string.
    """
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of field names")
    names = tuple(values)
    if any(not isinstance(item, str) or not item for item in names):
        raise ValueError(f"{name} must contain nonempty strings")
    return names


def _put(output: dict[str, object], name: str, value: object, policy: str) -> None:
    """Store one field reference in ``output`` and apply the collision policy to a taken name.

    Raises
    ------
    ValueError
        If the name is taken and ``policy`` is ``"error"``.

    Warns
    -----
    UserWarning
        If the name is taken and ``policy`` is ``"warning"``.
    """
    if name in output:
        if policy == "error":
            raise ValueError(f"field collision for {name!r}")
        if policy == "warning":
            warnings.warn(f"field collision for {name!r}", UserWarning, stacklevel=3)
    output[name] = value


def _missing(name: str, policy: str) -> None:
    """Apply the missing-field policy to an absent field.

    Raises
    ------
    KeyError
        If ``policy`` is ``"error"``.

    Warns
    -----
    UserWarning
        If ``policy`` is ``"warning"``.
    """
    if policy == "error":
        raise KeyError(name)
    if policy == "warning":
        warnings.warn(f"missing field {name!r}", UserWarning, stacklevel=3)
