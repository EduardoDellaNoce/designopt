# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the choice-name rule: ASCII case folding, ``_`` read as ``-``, and nothing else."""

from __future__ import annotations

import pytest

from designoptpy.core.choices import check_choice_names, parse_choice
from designoptpy.core.evaluation import RequirementSpace
from designoptpy.core.regions import prepare_distance_metric

_STENCILS = ("two-point", "three-point")


@pytest.mark.parametrize("given", ["two-point", "Two-Point", "TWO_POINT", "two_point"])
def test_case_and_underscore_spellings_select_the_canonical_name(given: str) -> None:
    """ASCII case and ``_`` spellings select the name and return its canonical spelling."""
    assert parse_choice(given, _STENCILS, name="stencil") == "two-point"


def test_an_enumeration_set_returns_its_canonical_member() -> None:
    """A string enumeration as the choice set returns its member, not the given text."""
    member = parse_choice("OMEGA1", RequirementSpace, name="requirement_space")
    assert member is RequirementSpace.OMEGA_1
    assert str(member) == "Omega1"
    # The key of ``omega_1`` is ``omega-1``, which differs from the key ``omega1``.
    with pytest.raises(ValueError, match="'Omega0', 'Omega1', 'Omega2', 'Omega3'"):
        parse_choice("omega_1", RequirementSpace, name="requirement_space")


@pytest.mark.parametrize(
    ("valid", "given"),
    # Unicode case folding matches each pair; the long s (U+017F) folds to s.
    [(("Ä",), "ä"), (("single",), chr(0x17F) + "ingle")],
    ids=["a-umlaut-case", "long-s"],
)
def test_non_ascii_letters_do_not_fold(valid: tuple[str, ...], given: str) -> None:
    """Letters outside ASCII keep their case and never fold to ASCII letters."""
    with pytest.raises(ValueError, match="must be one of"):
        parse_choice(given, valid, name="option")


@pytest.mark.parametrize("given", [" two-point", "twopoint", "two point", "two--point"])
def test_a_near_miss_fails_and_lists_the_canonical_names(given: str) -> None:
    """A near miss by a space or a removed or repeated separator fails and lists valid names."""
    with pytest.raises(ValueError) as caught:
        parse_choice(given, _STENCILS, name="stencil")
    assert str(caught.value) == (
        f"stencil must be one of 'two-point', 'three-point'; got {given!r}"
    )


def test_a_name_that_is_not_text_is_a_type_error() -> None:
    """A choice value that is not a string raises a ``TypeError`` that names the option."""
    with pytest.raises(TypeError, match="stencil must be a string, not int"):
        parse_choice(2, _STENCILS, name="stencil")


@pytest.mark.parametrize(
    "names",
    [("max-distance", "Max_Distance"), ("random", "random")],
    ids=["separator-and-case", "repeated"],
)
def test_two_valid_names_with_one_key_fail_with_both_names(names: tuple[str, str]) -> None:
    """A choice set with two names of one choice key fails and names both names."""
    expected = f"choice names {names[0]!r} and {names[1]!r} have the same choice key"
    with pytest.raises(ValueError, match=expected):
        check_choice_names(names)
    with pytest.raises(ValueError, match=expected):
        parse_choice(names[0], names, name="option")


def test_scipy_distance_names_match_under_the_rule() -> None:
    """SciPy distance names match under the rule and reach SciPy in its own spelling."""
    samples = [[0.0, 0.0], [1.0, 2.0], [2.0, 1.0]]
    assert prepare_distance_metric(samples, "TEST-EUCLIDEAN")[0] == "test_euclidean"
    # ``Chebychev`` is a SciPy alias of ``chebyshev``.
    assert prepare_distance_metric(samples, "Chebychev")[0] == "chebyshev"
    with pytest.raises(ValueError, match="metric must be one of 'braycurtis', 'canberra'"):
        # The long s folds to s only under Unicode case folding.
        prepare_distance_metric(samples, "\u017fqeuclidean")
