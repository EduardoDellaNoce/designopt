# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that no choice set of the DesignOptPy components has two names with one choice key.

The choice-name rule of :mod:`designoptpy.core.choices` matches a user-supplied name to a valid
name after it lowers ASCII letters and reads ``_`` as ``-``. A set with two valid names of one
key would make a name ambiguous. The test finds every choice set automatically: each string
enumeration, each ``Literal`` type alias or assigned ``Literal`` form, and each ``Literal``
annotation of a public or
private function, method, or record field in every module of the ``designoptpy`` namespace.
Most modules store annotations as text (``from __future__ import annotations``), so the test
reads a text annotation with :mod:`ast` instead of evaluating it.
"""

from __future__ import annotations

import ast
import enum
import importlib
import inspect
import pkgutil
from collections.abc import Iterator
from types import ModuleType
from typing import Literal, TypeAliasType, get_args, get_origin

import designoptpy
from designoptpy.core.choices import check_choice_names


def _modules() -> Iterator[ModuleType]:
    """Import and yield every module of the ``designoptpy`` namespace package.

    No inputs.

    Yields
    ------
    module
        Each imported module, packages included. A ``__main__`` module starts its program
        when imported, so the walk leaves it out.
    """
    for info in pkgutil.walk_packages(designoptpy.__path__, "designoptpy."):
        if info.name.rsplit(".", 1)[-1] != "__main__":
            yield importlib.import_module(info.name)


def _literal_sets(annotation: object, seen: set[int]) -> Iterator[tuple[str, ...]]:
    """Yield the string values of every ``Literal`` inside one annotation.

    Parameters
    ----------
    annotation : object
        An evaluated annotation, a type alias, or the text of an annotation.
    seen : set of int
        Identities of the aliases already entered; it stops recursive aliases.

    Yields
    ------
    tuple of str
        The string arguments of one ``Literal`` form with at least two strings.
    """
    if isinstance(annotation, str):
        try:
            tree = ast.parse(annotation, mode="eval")
        except SyntaxError:
            return
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue
            target = node.value
            if (isinstance(target, ast.Name) and target.id == "Literal") or (
                isinstance(target, ast.Attribute) and target.attr == "Literal"
            ):
                elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                names = tuple(
                    item.value
                    for item in elements
                    if isinstance(item, ast.Constant) and isinstance(item.value, str)
                )
                if len(names) > 1:
                    yield names
        return
    if isinstance(annotation, TypeAliasType):
        if id(annotation) in seen:
            return
        seen.add(id(annotation))
        try:
            value = annotation.__value__
        except NameError:
            return
        yield from _literal_sets(value, seen)
        return
    if get_origin(annotation) is Literal:
        names = tuple(item for item in get_args(annotation) if isinstance(item, str))
        if len(names) > 1:
            yield names
        return
    for argument in get_args(annotation):
        yield from _literal_sets(argument, seen)


def _annotated_objects(module: ModuleType) -> Iterator[object]:
    """Yield the functions, classes, and methods that a module defines.

    Parameters
    ----------
    module : module
        Imported module.

    Yields
    ------
    object
        Each function or class of the module, and each function defined in such a class.
    """
    for value in vars(module).values():
        if getattr(value, "__module__", None) != module.__name__:
            continue
        if inspect.isfunction(value):
            yield value
        elif inspect.isclass(value):
            yield value
            for member in vars(value).values():
                function = getattr(member, "__func__", member)
                if inspect.isfunction(function):
                    yield function


def _assigned_names(module: ModuleType) -> set[str]:
    """Return the names that the source of a module assigns at its top level.

    Parameters
    ----------
    module : module
        Imported module.

    Returns
    -------
    set of str
        Targets of the top-level ``=`` and annotated assignments. An imported name, such as a
        type alias of a dependency, is not in the set.
    """
    tree = ast.parse(inspect.getsource(module))
    names: set[str] = set()
    for statement in tree.body:
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else [statement.target]
            if isinstance(statement, ast.AnnAssign)
            else []
        )
        names.update(target.id for target in targets if isinstance(target, ast.Name))
    return names


def _choice_sets() -> Iterator[tuple[str, tuple[str, ...]]]:
    """Yield each choice set of the namespace with a label that names its source.

    No inputs.

    Yields
    ------
    tuple
        ``(label, names)``: the qualified name of the enumeration, alias, or annotated object,
        and its valid names.
    """
    for module in _modules():
        assigned = _assigned_names(module)
        for name, value in vars(module).items():
            if isinstance(value, enum.EnumType) and issubclass(value, enum.StrEnum):
                if value.__module__ == module.__name__:
                    yield f"{module.__name__}.{name}", tuple(member.value for member in value)
            elif (isinstance(value, TypeAliasType) and value.__module__ == module.__name__) or (
                name in assigned and get_origin(value) is not None
            ):
                # A ``type`` alias, or a plain assignment such as ``X = Literal[...]``.
                for names in _literal_sets(value, set()):
                    yield f"{module.__name__}.{name}", names
        for item in _annotated_objects(module):
            try:
                annotations = inspect.get_annotations(item)
            except NameError:
                # An evaluated annotation names a type imported only for type checking.
                continue
            for annotation in annotations.values():
                for names in _literal_sets(annotation, set()):
                    yield f"{module.__name__}.{getattr(item, '__qualname__', '?')}", names


def test_every_choice_set_has_distinct_choice_keys() -> None:
    """No enumeration or ``Literal`` choice set has two names with one choice key.

    No inputs.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The walk imports every module of the namespace, so a new choice set is checked without an
    inventory update. A collision fails with the source of the set and both names. The walk
    must find the string enumeration ``RequirementSpace`` and the ``Literal`` alias
    ``FigureColumn``; otherwise it would pass without checking anything.

    Regression: Two valid names such as ``"max-distance"`` and ``"max_distance"`` in one set
    made a user-supplied name select whichever name came first.
    """
    found: set[str] = set()
    for label, names in _choice_sets():
        found.add(label)
        try:
            check_choice_names(names)
        except ValueError as error:
            raise AssertionError(f"{label}: {error}") from None
    assert "designoptpy.core.evaluation.RequirementSpace" in found
    assert "designoptpy.core.plotting.style.FigureColumn" in found
