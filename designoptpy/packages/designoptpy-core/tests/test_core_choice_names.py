# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the choice-name rule: ASCII case folding, ``_`` read as ``-``, and nothing else.

The rule matches a user-supplied choice name to a canonical name of a fixed set. The tests use
small inline sets so that the expected match follows from the rule by inspection.
"""

from __future__ import annotations

import pytest

from designoptpy.core.choices import check_choice_names, parse_choice
from designoptpy.core.evaluation import RequirementSpace
from designoptpy.core.regions import prepare_distance_metric

_STENCILS = ("two-point", "three-point")


@pytest.mark.parametrize("given", ["two-point", "Two-Point", "TWO_POINT", "two_point"])
def test_case_and_underscore_spellings_select_the_canonical_name(given: str) -> None:
    """ASCII letter case and ``_`` against ``-`` do not distinguish choice names.

    Parameters
    ----------
    given : str
        A spelling of ``"two-point"`` that differs only in ASCII letter case or separator.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The rule lowers ``A``-``Z`` and reads ``_`` as ``-``. Every case has the choice key
    ``"two-point"``, so the parser returns the canonical spelling, not the given one.

    Regression: A parser that compares exactly rejects ``"Two_Point"``, and a parser that
    returns the given text stores the caller's spelling in records.
    """
    assert parse_choice(given, _STENCILS, name="stencil") == "two-point"


def test_an_enumeration_set_returns_its_canonical_member() -> None:
    """A string enumeration as the set gives the member, in its canonical spelling.

    No inputs.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``RequirementSpace`` keeps the canonical value ``"Omega1"``. The text ``"omega_1"`` has a
    different key (``"omega-1"``), so it names nothing, while ``"OMEGA1"`` names the member.

    Regression: An enumeration parser returned the text instead of the member, or matched
    ``_`` against nothing.
    """
    member = parse_choice("OMEGA1", RequirementSpace, name="requirement_space")
    assert member is RequirementSpace.OMEGA_1
    assert str(member) == "Omega1"
    with pytest.raises(ValueError, match="'Omega0', 'Omega1', 'Omega2', 'Omega3'"):
        parse_choice("omega_1", RequirementSpace, name="requirement_space")


@pytest.mark.parametrize(
    ("valid", "given"),
    [(("Ä",), "ä"), (("single",), chr(0x17F) + "ingle")],
    ids=["a-umlaut-case", "long-s"],
)
def test_non_ascii_letters_do_not_fold(valid: tuple[str, ...], given: str) -> None:
    """Letters outside ASCII keep their case and never fold to ASCII letters.

    Parameters
    ----------
    valid : tuple of str
        One canonical name.
    given : str
        A text that Unicode case folding, but not the rule, would match: ``"ä"`` and ``"Ä"``
        have the same Unicode case fold, and the long s (U+017F) folds to ``"s"``.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``str.casefold`` maps the long-s spelling of ``"single"`` to ``"single"``. The rule lowers
    only ``A``-``Z``, so both texts keep a non-ASCII character and match nothing.

    Regression: Unicode case folding accepted texts that DesignOptRs rejects.
    """
    with pytest.raises(ValueError, match="must be one of"):
        parse_choice(given, valid, name="option")


@pytest.mark.parametrize("given", [" two-point", "twopoint", "two point", "two--point"])
def test_a_near_miss_fails_and_lists_the_canonical_names(given: str) -> None:
    """A text that differs by a space or a removed or repeated separator names nothing.

    Parameters
    ----------
    given : str
        A near miss of ``"two-point"``.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The rule trims nothing and removes nothing, so the keys differ from ``"two-point"``. The
    message names the option, lists the canonical names in set order, and quotes the text.

    Regression: A permissive parser accepted near misses, or an error message omitted the
    valid names.
    """
    with pytest.raises(ValueError) as caught:
        parse_choice(given, _STENCILS, name="stencil")
    assert str(caught.value) == (
        f"stencil must be one of 'two-point', 'three-point'; got {given!r}"
    )


def test_a_name_that_is_not_text_is_a_type_error() -> None:
    """A value that is not a string raises ``TypeError`` that names the option.

    No inputs.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A number or ``None`` is the wrong kind of value, not a misspelled name.

    Regression: A non-string value raised a misleading ``ValueError`` or matched by accident.
    """
    with pytest.raises(TypeError, match="stencil must be a string, not int"):
        parse_choice(2, _STENCILS, name="stencil")


@pytest.mark.parametrize(
    "names",
    [("max-distance", "Max_Distance"), ("random", "random")],
    ids=["separator-and-case", "repeated"],
)
def test_two_valid_names_with_one_key_fail_with_both_names(names: tuple[str, str]) -> None:
    """A choice set with two names of one choice key is rejected, also by the parser.

    Parameters
    ----------
    names : tuple of str
        Two valid names that have the same choice key.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A user-supplied name would match both names, so the parsed choice would depend on the set
    order. The message names both names so that the defect is easy to find.

    Regression: A colliding set silently selected its first name.
    """
    expected = f"choice names {names[0]!r} and {names[1]!r} have the same choice key"
    with pytest.raises(ValueError, match=expected):
        check_choice_names(names)
    with pytest.raises(ValueError, match=expected):
        parse_choice(names[0], names, name="option")


def test_scipy_distance_names_match_under_the_rule() -> None:
    """SciPy distance names match under the rule and go to SciPy in its own spelling.

    No inputs.

    Returns
    -------
    None
        No value.

    Notes
    -----
    ``"TEST-EUCLIDEAN"`` has the choice key of SciPy's ``"test_euclidean"``, and ``"Chebychev"``
    names SciPy's alias, which becomes ``"chebyshev"``. The long s (U+017F) folds to ``s`` only
    under Unicode case folding, so the long s followed by ``qeuclidean`` names nothing, and the
    error lists the SciPy names.

    Regression: The metric names used Unicode case folding, which accepted the long s, and kept
    ``_`` distinct from ``-``, which rejected ``"test-euclidean"``.
    """
    samples = [[0.0, 0.0], [1.0, 2.0], [2.0, 1.0]]
    assert prepare_distance_metric(samples, "TEST-EUCLIDEAN")[0] == "test_euclidean"
    assert prepare_distance_metric(samples, "Chebychev")[0] == "chebyshev"
    with pytest.raises(ValueError, match="metric must be one of 'braycurtis', 'canberra'"):
        prepare_distance_metric(samples, "\u017fqeuclidean")
