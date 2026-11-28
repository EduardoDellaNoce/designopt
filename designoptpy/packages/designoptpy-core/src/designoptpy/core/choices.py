# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Match user-supplied choice names to the canonical names of a fixed set of choices.

A choice option takes one name from a fixed set of valid names, for example a solver, a
sampler, a distance metric, a plot style, or a file format. Every DesignOptPy parser of such a
name applies one rule, the choice-name rule:

- A user-supplied name matches a valid name when both are equal after one normalization.
- The normalization lowers the ASCII letters ``A`` to ``Z`` to ``a`` to ``z`` and reads ``_``
  as ``-``. No other character changes.
- The rule does not trim spaces and does not remove characters. Letters outside ASCII keep
  their case, so ``"Ä"`` does not match ``"ä"``.

For example, ``"Two_Point"`` and ``"TWO-POINT"`` both match the valid name ``"two-point"``,
while ``" two-point"`` and ``"twopoint"`` match nothing.

The parsed value is always the canonical choice, the valid name as the library spells it.
Records, logs, result files, ``repr`` text, and error messages therefore show the canonical
name, never the spelling of the caller. An error for an unknown name lists the canonical
names.

Theory: the normalization maps each text to a comparison key, here called the choice key.
Two texts are equivalent when their keys are equal, so each valid name stands for one class
of equivalent spellings, and the valid name is the canonical representative of its class.
Matching is unambiguous only when no two valid names of one set have the same key. This
condition is the collision check: :func:`check_choice_names` raises an error that names both
colliding names, and :func:`parse_choice` applies it to every set it receives. The rule folds
only ASCII letters because Unicode case folding is language dependent and can map one
character to several (``"ß"`` folds to ``"ss"``), which would make a key differ in length
from its text.

Column and field names in data files and workbooks, file paths, and free-text labels are not
choice names. Their readers keep their own rules.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final

__all__: list[str] = ["check_choice_names", "choice_key", "parse_choice"]

_CHOICE_KEY_TABLE: Final = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ_",
    "abcdefghijklmnopqrstuvwxyz-",
)


def choice_key(name: str) -> str:
    """Return the comparison key of a choice name under the choice-name rule.

    Parameters
    ----------
    name : str
        Any text. The function reads it as a choice name.

    Returns
    -------
    str
        ``name`` with the ASCII letters ``A`` to ``Z`` lowered and each ``_`` replaced by
        ``-``. Every other character, including spaces and non-ASCII letters, is unchanged, so
        the key has the length of ``name``.

    Examples
    --------
    >>> choice_key("Two_Point")
    'two-point'
    >>> choice_key("Ä_x")
    'Ä-x'
    """
    return name.translate(_CHOICE_KEY_TABLE)


def check_choice_names(names: Iterable[str]) -> None:
    """Check that no two valid names of one choice set have the same choice key.

    Parameters
    ----------
    names : iterable of str
        The valid names of one choice set, for example the members of a string enumeration.

    Returns
    -------
    None
        The function returns normally when every name has its own choice key.

    Raises
    ------
    ValueError
        If two names have the same choice key. The message names both names. A name that
        occurs twice also fails this check.

    Notes
    -----
    Two valid names with one key would make a user-supplied name match both, so the parsed
    choice would depend on the order of the set. The check rejects such a set instead.
    """
    seen: dict[str, str] = {}
    for name in names:
        key = choice_key(name)
        if key in seen:
            raise ValueError(
                f"choice names {seen[key]!r} and {name!r} have the same choice key {key!r}"
            )
        seen[key] = name


def parse_choice[ChoiceT: str](value: object, choices: Iterable[ChoiceT], *, name: str) -> ChoiceT:
    """Return the canonical choice that a user-supplied choice name matches.

    Parameters
    ----------
    value : object
        The user-supplied choice name. A member of a string enumeration is a string, so a member
        is accepted and matches itself.
    choices : iterable of str
        The valid names in their canonical spelling, for example a tuple of names or a string
        enumeration class. The iteration order sets the order of the names in the error message.
    name : str
        Name of the option, used in error messages.

    Returns
    -------
    str
        The element of ``choices`` whose choice key equals the choice key of ``value``. For a
        string enumeration class, this element is the enumeration member.

    Raises
    ------
    TypeError
        If ``value`` is not a string.
    ValueError
        If ``value`` matches no valid name. The message lists the canonical names. Also raised
        when two valid names collide (:func:`check_choice_names`).

    Examples
    --------
    >>> parse_choice("Two_Point", ("two-point", "three-point"), name="stencil")
    'two-point'
    >>> parse_choice("twopoint", ("two-point", "three-point"), name="stencil")
    Traceback (most recent call last):
    ...
    ValueError: stencil must be one of 'two-point', 'three-point'; got 'twopoint'
    """
    valid = tuple(choices)
    check_choice_names(valid)
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, not {type(value).__name__}")
    key = choice_key(value)
    for choice in valid:
        if choice_key(choice) == key:
            return choice
    listed = ", ".join(repr(str(choice)) for choice in valid)
    raise ValueError(f"{name} must be one of {listed}; got {value!r}")
