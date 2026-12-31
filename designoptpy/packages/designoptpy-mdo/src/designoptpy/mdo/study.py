# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare architectures on one multidisciplinary design optimization problem.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The same initial design, coupling inputs, tolerances and discipline work cap
apply to each run. A discipline row counts one evaluated sample. This makes
nested work visible even when the optimizer requests only a few steps.
Rows can differ in cost. Compare final checks before comparing work.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from numpy.typing import ArrayLike

from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.io import RunResultsValue, read_run_results, write_run_results
from designoptpy.point.problem import DEFAULT_CONSTRAINT_TOLERANCE
from designoptpy.point.workflow_dispatch import SolverOptions

from ._archive_fields import _fields, _items, _names, _text
from .analysis import HistoryOptions
from .archive import (
    CoordinationRecord,
    RunRecord,
    read_results,
    write_results,
)
from .compatibility import Compatibility, _check_controls, check_compatibility
from .coordination import CoordinationOptions, CoordinationResult, Session, _setting
from .decomposition import Decomposition
from .dispatch import Distributed, Monolithic, solve
from .formulation import AAO, IDF, MDF, SAND, MdoResult, _solver_options, formulate
from .problem import Output, Problem

type Live = MdoResult | CoordinationResult
type Saved = RunRecord | CoordinationRecord


@dataclass(frozen=True, slots=True)
class Case:
    """Select a named architecture and its optional study overrides.

    Attributes
    ----------
    label : str
        Unique nonempty name for plots and saved runs.
    architecture : Monolithic or Distributed
        Method to run.
    decomposition : Decomposition or None
        Assignment for this case. None inherits the study assignment.
    solver, options : str, SolverOptions or None
        Point solver and settings for one monolithic formulation.
    coordination_options : CoordinationOptions or None
        Distributed controls. None inherits the study controls.
    """

    label: str
    architecture: Monolithic | Distributed
    decomposition: Decomposition | None = None
    solver: str = "scipy-minimize"
    options: SolverOptions | None = None
    coordination_options: CoordinationOptions | None = None


@dataclass(frozen=True, slots=True, eq=False)
class CaseDefinition(ImmutableArrayRecord):
    """Describe the requested case before any solver starts.

    Attributes
    ----------
    label : str
        Name in the original comparison.
    compatibility : Compatibility
        Structural objections and warnings, including those for skipped cases.
    settings : Mapping[str, RunResultsValue]
        Requested controls and effective ownership by declaration order.
        A missing solver option selects defaults. The run stores resolved options.
        Callable names identify callbacks but cannot recreate their behavior.
    """

    label: str
    compatibility: Compatibility
    settings: Mapping[str, RunResultsValue]


@dataclass(frozen=True, slots=True)
class Study[T: Live | Saved]:
    """Keep ordered outcomes and explain excluded architectures separately.

    Attributes
    ----------
    labels : tuple of str
        Names in run order.
    runs : tuple of live results or saved records
        Every attempted optimization, including numerical failures.
    skipped : tuple of pairs of str and Compatibility
        Case label and structural reasons for each omitted method.
    cases : tuple of CaseDefinition
        Original order including skipped cases. Empty for a manually assembled subset.
    """

    labels: tuple[str, ...]
    runs: tuple[T, ...]
    skipped: tuple[tuple[str, Compatibility], ...] = ()

    cases: tuple[CaseDefinition, ...] = ()

    def __post_init__(self) -> None:
        if self.cases and (
            self.labels != tuple(c.label for c in self.cases if c.compatibility.compatible)
            or self.skipped
            != tuple(
                (c.label, c.compatibility) for c in self.cases if not c.compatibility.compatible
            )
        ):
            raise ValueError("Study definitions disagree with the attempted or skipped cases.")
        names = self.labels + tuple(k for k, _ in self.skipped)
        if len(self.labels) != len(self.runs) or not names or len(set(names)) != len(names):
            raise ValueError("Supply unique labels and one label per run.")
        if any(not isinstance(k, str) or not k.strip() for k in names):
            raise ValueError("Supply nonempty case labels.")

    def write(self, folder: str | Path) -> Path:
        """Save each outcome and the study index without using labels as paths.

        Parameters
        ----------
        folder : str or Path
            Existing folder without numbered case directories.

        Returns
        -------
        Path
            Study index accepted by read_study.

        Raises
        ------
        OSError, ValueError
            A destination exists or an archive cannot be written.
        """
        for i, run in enumerate(self.runs, 1):
            target = Path(folder) / f"case-{i}"
            target.mkdir()
            write_results(target, run)
        return write_run_results(
            folder,
            run_name="mdo-study",
            elapsed_seconds=sum(r.elapsed_seconds for r in self.runs),
            settings={"format": "designopt.mdo.study/2"},
            results={
                "labels": self.labels,
                "cases": [
                    {
                        "label": c.label,
                        "architecture": c.compatibility.architecture,
                        "issues": c.compatibility.issues,
                        "warnings": c.compatibility.warnings,
                        "settings": c.settings,
                    }
                    for c in self.cases
                ],
                "skipped": [
                    {
                        "label": name,
                        "architecture": report.architecture,
                        "issues": report.issues,
                        "warnings": report.warnings,
                    }
                    for name, report in self.skipped
                ],
            },
        )


def read_study(path: str | Path) -> Study[Saved]:
    """Read an index and its adjacent numbered archives without running models.

    Parameters
    ----------
    path : str or Path
        Study Results.json file.

    Returns
    -------
    Study
        Ordered numerical records and reasons for skipped cases.

    Raises
    ------
    ValueError, OSError
        An index or case file is missing or invalid.
    """
    doc = read_run_results(path)
    if _fields(doc["settings"]).get("format") != "designopt.mdo.study/2":
        raise ValueError("Expected an MDO study.")
    try:
        results = _fields(doc["results"])
        labels = _names(results["labels"])
        skipped = []
        for item in _items(results["skipped"]):
            fields = _fields(item)
            skipped.append(
                (
                    _text(fields["label"]),
                    Compatibility(
                        _text(fields["architecture"]),
                        _names(fields["issues"]),
                        _names(fields["warnings"]),
                    ),
                )
            )
        runs = tuple(
            read_results(Path(path).parent / f"case-{i}" / "Results.json")
            for i in range(1, len(labels) + 1)
        )
        cases = []
        for item in _items(results["cases"]):
            fields = _fields(item)
            report = Compatibility(
                _text(fields["architecture"]), _names(fields["issues"]), _names(fields["warnings"])
            )
            cases.append(
                CaseDefinition(_text(fields["label"]), report, _fields(fields["settings"]))
            )
        return Study(labels, runs, tuple(skipped), tuple(cases))
    except KeyError as exc:
        raise ValueError("Missing study field.") from exc


def compare(
    problem: Problem,
    architectures: Sequence[Monolithic | Distributed | Case],
    *,
    initial_couplings: Mapping[Output, ArrayLike] | None = None,
    decomposition: Decomposition | None = None,
    coordination_options: CoordinationOptions | None = None,
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE,
    history_options: HistoryOptions | None = None,
    max_discipline_rows: int | None = None,
    skip_incompatible: bool = False,
) -> Study[Live]:
    """Check all case structures, starting values and solver choices before comparison.

    Parameters
    ----------
    problem : Problem
        Common physical model.
    architectures : sequence of Monolithic, Distributed or Case
        Use named cases for repeated architectures or different decompositions.
    initial_couplings, decomposition, coordination_options, tolerance, history_options
        Common controls of :func:`designoptpy.mdo.solve`.
    max_discipline_rows : int or None
        Nonnegative cap per run. None leaves work unlimited.
    skip_incompatible : bool
        Retain structural objections in skipped. Numerical stops remain in runs.

    Returns
    -------
    Study
        Results in input order.

    Raises
    ------
    ValueError, TypeError
        A declaration or setting is invalid, a callback fails or a model is incompatible
        and skip_incompatible is false.
    """
    cases = [a if isinstance(a, Case) else Case(type(a).__name__, a) for a in architectures]
    if (
        not cases
        or len({c.label for c in cases}) != len(cases)
        or any(not isinstance(c.label, str) or not c.label.strip() for c in cases)
    ):
        raise ValueError("Use one or more distinct nonempty case labels.")
    ready = []
    skipped = []
    definitions = []
    for case in cases:
        try:
            method = case.architecture
            if isinstance(method, (MDF, IDF, SAND, AAO)):
                if case.coordination_options is not None:
                    raise ValueError("Only distributed cases accept coordination options.")
            elif case.options is not None or case.solver != "scipy-minimize":
                raise ValueError("Select distributed solvers through coordination_options.")
            model = case.decomposition if case.decomposition is not None else decomposition
            bound = problem if model is None else model.apply(problem)
            report = check_compatibility(bound, method)
            monolithic = isinstance(method, (MDF, IDF, SAND, AAO))
            definitions.append(
                CaseDefinition(
                    case.label,
                    report,
                    {
                        "method": _setting(method),
                        "solver": case.solver if monolithic else None,
                        "solver_options": _setting(case.options),
                        "coordination_options": None
                        if monolithic
                        else _setting(
                            case.coordination_options
                            or coordination_options
                            or CoordinationOptions()
                        ),
                        "designs": [{"name": d.name, "owner": d.owner} for d in bound.designs],
                        "objectives": [t.owner for t in bound.objectives],
                        "inequalities": [t.owner for t in bound.inequalities],
                        "equalities": [t.owner for t in bound.equalities],
                        "tolerance": tolerance,
                        "max_discipline_rows": max_discipline_rows,
                        "history_options": _setting(history_options or HistoryOptions()),
                        "initial_couplings": [
                            {"name": y.name, "values": _setting(v)}
                            for y, v in (initial_couplings or {}).items()
                        ],
                    },
                )
            )
            if not report.compatible:
                if not skip_incompatible:
                    raise ValueError(report.summary)
                if isinstance(method, (MDF, IDF, SAND, AAO)):
                    _solver_options(method, case.solver, case.options)
                skipped.append((case.label, report))
                continue
            if isinstance(method, (MDF, IDF, SAND, AAO)):
                form = formulate(
                    bound,
                    method,
                    initial_couplings=initial_couplings,
                    tolerance=tolerance,
                    history_options=history_options,
                )
                _solver_options(form, case.solver, case.options)
            else:
                session = Session(
                    bound,
                    initial_couplings=initial_couplings,
                    options=case.coordination_options or coordination_options,
                    tolerance=tolerance,
                    history_options=history_options,
                    max_discipline_rows=max_discipline_rows,
                )
                _check_controls(session, method)
        except (ValueError, TypeError) as error:
            raise type(error)(f"Case {case.label!r}: {error}") from error
        ready.append((case, bound))
    runs: list[Live] = []
    for case, bound in ready:
        method = case.architecture
        if isinstance(method, (MDF, IDF, SAND, AAO)):
            runs.append(
                solve(
                    bound,
                    method,
                    initial_couplings=initial_couplings,
                    solver=case.solver,
                    options=case.options,
                    tolerance=tolerance,
                    history_options=history_options,
                    max_discipline_rows=max_discipline_rows,
                )
            )
        else:
            runs.append(
                solve(
                    bound,
                    method,
                    initial_couplings=initial_couplings,
                    coordination_options=case.coordination_options or coordination_options,
                    tolerance=tolerance,
                    history_options=history_options,
                    max_discipline_rows=max_discipline_rows,
                )
            )
    return Study(tuple(c.label for c, _ in ready), tuple(runs), tuple(skipped), tuple(definitions))
