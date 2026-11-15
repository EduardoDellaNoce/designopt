# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Plot batch results for box and component solution spaces.

Cases and metric objects must have the same positional order. Functions return figure collections
without calling ``show``.
Iteration times use seconds. Normalized measures and ratios have no units.
Case ``reference_id`` values select the reference and test cases for comparisons.

Notes
-----
The comparison and sensitivity views are unmanaged ``matplotlib.figure.Figure`` objects.
Pyplot does not register them, so a large batch does not fill the pyplot figure list.
Python frees each one when the caller drops it. They need no closing. The per-run views of
``plot_batch_box_metrics`` and ``plot_batch_component_metrics`` come from
``plot_box_metrics`` and ``plot_component_metrics``, which create pyplot figures for
interactive display. Their ``close_after_saving`` option closes only those per-run figures.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from numbers import Real
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ._component_orchestration import postprocess_components
from ._figure_export import _retain_figure
from .batch import BatchCase
from .box import postprocess_box
from .models import (
    BoxOptimizationResult,
    BoxRunMetrics,
    ComponentOptimizationResult,
    ComponentRunMetrics,
)

type BoxMetricsInput = BoxRunMetrics | BoxOptimizationResult
type ComponentMetricsInput = ComponentRunMetrics | ComponentOptimizationResult
type PlotOptions = Mapping[str, Any]


def _box_metrics(value: BoxMetricsInput) -> BoxRunMetrics:
    """Return box metrics directly or postprocess an optimization result.

    Parameters
    ----------
    value : BoxRunMetrics or BoxOptimizationResult
        Precomputed metrics or the optimization trace to postprocess.

    Returns
    -------
    BoxRunMetrics
        The supplied metrics object, or metrics computed from its optimization trace.
    """
    return value if isinstance(value, BoxRunMetrics) else postprocess_box(value)


def _component_metrics(value: ComponentMetricsInput) -> ComponentRunMetrics:
    """Return component metrics directly or postprocess an optimization result.

    Parameters
    ----------
    value : ComponentRunMetrics or ComponentOptimizationResult
        Precomputed metrics or the component trace to postprocess.

    Returns
    -------
    ComponentRunMetrics
        The supplied metrics object, or metrics computed from its optimization trace.
    """
    return value if isinstance(value, ComponentRunMetrics) else postprocess_components(value)


def _plot_options(
    supplied: PlotOptions | None,
    defaults: Mapping[str, object],
) -> dict[str, object]:
    """Resolve supplied per-case plotting options over fixed defaults.

    Parameters
    ----------
    supplied : Mapping[str, object] or None
        Optional caller plotting keywords. None contributes no overrides.
    defaults : Mapping[str, object]
        Baseline plotting keywords.

    Returns
    -------
    dict[str, object]
        New keyword dictionary. Supplied values override defaults with the same key;
        neither input mapping is modified.
    """
    return {**defaults, **({} if supplied is None else supplied)}


def _require_lengths(cases: Sequence[BatchCase], metrics: Sequence[object]) -> None:
    """Require a nonempty, one-to-one case/metric pairing.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases with IDs that are unique without regard to case.
    metrics : Sequence[object]
        Metrics or results, one per case.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If there are no cases, the lengths differ, or two IDs differ only in letter case.
    TypeError
        If an entry of ``cases`` is not a ``BatchCase``.
    """
    if not cases:
        raise ValueError("at least one batch case is required")
    if len(cases) != len(metrics):
        raise ValueError("cases and metrics must have equal length")
    if any(not isinstance(case, BatchCase) for case in cases):
        raise TypeError("cases must contain BatchCase instances")
    if len({case.id.casefold() for case in cases}) != len(cases):
        raise ValueError("cases must have unique IDs")


def _export_component(name: str) -> str:
    """Encode one logical identifier as a portable, distinct filename component.

    A filename component is one name between directory separators.

    Percent-encoding keeps ASCII letters, digits, ``-``, ``_``, and ``~``, and encodes
    every other character, also ``.``, so the name cannot climb directories. A Windows
    reserved device name gets the prefix ``%52``. An encoded name longer than 180 characters
    keeps its first 100 characters and appends a SHA-256 hash of the identifier, so long
    identifiers stay distinct in practice. An empty identifier gives ``%45``. Letter case is
    kept, so identifiers that differ only in case can share one directory on a file system
    that ignores case.

    Parameters
    ----------
    name : str
        Case ID or option name.

    Returns
    -------
    str
        Filename component that is safe on Windows and POSIX file systems.
    """
    encoded = quote(name, safe="-_").replace(".", "%2E")
    if not encoded:
        encoded = "%45"
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if name.upper() in reserved:
        encoded = "%52" + encoded
    if len(encoded) > 180:
        encoded = "%54" + encoded[:100] + "-" + sha256(name.encode()).hexdigest()
    return encoded


def _preflight_export_paths(cases: Sequence[BatchCase], folder: Path | None) -> None:
    """Check every encoded export directory against the original trusted root.

    The check runs before any figure is created, so a rejected destination leaves no
    partial export.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases whose IDs and option names form the export directories.
    folder : Path | None
        Export root, or ``None`` when nothing is saved.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If an export directory resolves outside ``folder``.
    """
    if folder is None:
        return
    names = tuple(dict.fromkeys(name for case in cases for name in case.options))
    root = folder.resolve()
    targets = [root / _export_component(case.id) for case in cases]
    targets.extend(
        root / "OptionSensitivity" / _export_component(name) / _export_component(case.id)
        for name in names
        for case in cases
    )
    for target in targets:
        if not target.resolve().is_relative_to(root):
            raise ValueError("batch export destination resolves outside save_folder")


def _last(values: np.ndarray, name: str) -> float:
    """Return the last element of a required nonempty metric series.

    Parameters
    ----------
    values : numpy.ndarray
        Metric series.
    name : str
        Series name used in the error message.

    Returns
    -------
    float
        Final value of the series.

    Raises
    ------
    ValueError
        If the series is empty.
    """
    if values.size == 0:
        raise ValueError(f"cannot plot batch results with empty {name}")
    return float(values[-1])


def _same_value(left: object, right: object) -> bool:
    """Compare scalar or array option values, treating aligned NaNs as equal.

    Parameters
    ----------
    left, right : object
        Option values.

    Returns
    -------
    bool
        True when the values have the same shape and elements, NaN matching NaN. Values that
        NumPy cannot compare fall back to ``==``.
    """
    try:
        return bool(np.array_equal(cast(Any, left), cast(Any, right), equal_nan=True))
    except TypeError:
        return left == right


def _numeric_scalar(value: object) -> float | None:
    """Return a finite numeric scalar, or ``None`` when unsupported.

    Parameters
    ----------
    value : object
        Option value.

    Returns
    -------
    float | None
        The value for a finite real number that is not a Boolean; otherwise ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def _required_numeric(value: object) -> float:
    """Return a finite numeric option value or raise ``TypeError``.

    Parameters
    ----------
    value : object
        Option value.

    Returns
    -------
    float
        The finite real value.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a finite real number.
    """
    result = _numeric_scalar(value)
    if result is None:
        raise TypeError("expected a finite real option value")
    return result


def _sensitivity_figures(
    cases: Sequence[BatchCase],
    metrics: Sequence[BoxRunMetrics],
    measure: Callable[[BoxRunMetrics], float],
    measure_label: str,
    *,
    save_folder: Path | None,
    save_options: PlotOptions,
    all_options: PlotOptions,
    individual_options: PlotOptions,
) -> list[Figure]:
    """Create unmanaged option-sensitivity figures grouped by reference case.

    For each reference case and each numeric option, the ``All`` figures plot the reference
    and every derived case with a numeric value of that option. The ``Individual`` figures
    keep only derived cases that differ from the reference in that option alone. They
    therefore show the effect of one option without the effects of the others. Each group
    plots the final measure, the total evaluations, and the final purity against the option
    value.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases; ``reference_id`` links a derived case to its reference.
    metrics : Sequence[BoxRunMetrics]
        Metrics aligned with ``cases``.
    measure : Callable[[BoxRunMetrics], float]
        Final measure of one run.
    measure_label : str
        Axis label of the measure.
    save_folder : Path | None
        Export root, or ``None``.
    save_options : PlotOptions
        Save options, as in :func:`designoptpy.sso._figure_export._retain_figure`.
    all_options, individual_options : PlotOptions
        Line properties of the ``All`` and ``Individual`` figures.

    Returns
    -------
    list[Figure]
        Unmanaged figures in creation order.

    Raises
    ------
    ValueError
        If a required metric series is empty or a save fails a check.
    """
    figures: list[Figure] = []
    option_names = tuple(dict.fromkeys(name for case in cases for name in case.options))
    by_id = {case.id.casefold(): index for index, case in enumerate(cases)}
    reference_ids = tuple(dict.fromkeys(case.reference_id.casefold() for case in cases))
    for reference_id in reference_ids:
        reference_index = by_id.get(reference_id)
        if reference_index is None:
            continue
        reference = cases[reference_index]
        derived = [
            index
            for index, case in enumerate(cases)
            if case.reference_id.casefold() == reference_id and index != reference_index
        ]
        # The option names in which each derived case differs from the reference, by
        # presence or by value. A case varies one option alone when no other name is here.
        differences = {
            index: {
                name
                for name in option_names
                if (name in cases[index].options) != (name in reference.options)
                or not _same_value(cases[index].options.get(name), reference.options.get(name))
            }
            for index in derived
        }
        for option_name in option_names:
            if _numeric_scalar(reference.options.get(option_name)) is None:
                continue
            related = [reference_index, *derived]
            related = [
                index
                for index in related
                if _numeric_scalar(cases[index].options.get(option_name)) is not None
            ]
            if not related:
                continue
            related.sort(key=lambda index: _required_numeric(cases[index].options[option_name]))

            individual = [reference_index]
            individual.extend(
                index
                for index in derived
                if not _same_value(
                    cases[index].options.get(option_name),
                    reference.options.get(option_name),
                )
                and differences[index] <= {option_name}
            )
            individual = [
                index
                for index in individual
                if _numeric_scalar(cases[index].options.get(option_name)) is not None
            ]
            individual.sort(key=lambda index: _required_numeric(cases[index].options[option_name]))

            for suffix, selected, style in (
                ("All", related, all_options),
                ("Individual", individual, individual_options),
            ):
                x = np.asarray(
                    [_required_numeric(cases[index].options[option_name]) for index in selected],
                    dtype=float,
                )
                series = (
                    ("Measure", measure_label, [measure(metrics[index]) for index in selected]),
                    (
                        "TotalEvaluations",
                        "total function evaluations",
                        [
                            _last(metrics[index].cumulative_evaluations, "evaluations")
                            for index in selected
                        ],
                    ),
                    (
                        "Purity",
                        "purity",
                        [_last(metrics[index].purity, "purity") for index in selected],
                    ),
                )
                for metric_name, ylabel, values in series:
                    figure = Figure()
                    figures.append(figure)
                    axes = figure.subplots()
                    axes.plot(x, values, **style)
                    axes.set(xlabel=option_name, ylabel=ylabel, title=reference.id)
                    axes.grid(visible=True, which="both", alpha=0.25)
                    _retain_figure(
                        figures,
                        figure,
                        save_folder,
                        f"OptionSensitivity/{_export_component(option_name)}/{_export_component(reference.id)}/"
                        f"Sensitivity{suffix}{metric_name}",
                        False,
                        save_options,
                    )
    return figures


def _comparison_figures(
    cases: Sequence[BatchCase],
    metrics: Sequence[BoxRunMetrics],
    *,
    measure: Callable[[BoxRunMetrics], np.ndarray],
    measure_label: str,
    prefix_metrics: Sequence[tuple[str, BoxRunMetrics]] = (),
    collated_options: PlotOptions,
    scatter_options: PlotOptions,
    save_folder: Path | None,
    save_options: PlotOptions,
) -> list[Figure]:
    """Create unmanaged reference/test comparison figures for aligned batch metrics.

    The figures plot the measure against purity and against total evaluations, the final
    purity and measure of each run, and one three-dimensional history.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases.
    metrics : Sequence[BoxRunMetrics]
        Metrics aligned with ``cases``.
    measure : Callable[[BoxRunMetrics], numpy.ndarray]
        Measure series of one run.
    measure_label : str
        Axis label of the measure.
    prefix_metrics : Sequence[tuple[str, BoxRunMetrics]], optional
        Labeled extra runs drawn before the cases.
    collated_options, scatter_options : PlotOptions
        Line properties of the history and final-value figures.
    save_folder : Path | None
        Export root, or ``None``.
    save_options : PlotOptions
        Save options, as in :func:`designoptpy.sso._figure_export._retain_figure`.

    Returns
    -------
    list[Figure]
        Unmanaged figures in creation order.
    """
    figures: list[Figure] = []
    labelled = [
        *prefix_metrics,
        *((f"solution {case.id}", item) for case, item in zip(cases, metrics, strict=True)),
    ]

    figure = Figure()
    figures.append(figure)
    axes = figure.subplots()
    for label, item in labelled:
        axes.plot(item.purity, measure(item), label=label, **collated_options)
    axes.set(xlabel="purity", ylabel=measure_label)
    axes.grid(visible=True, which="both", alpha=0.25)
    axes.legend()
    _retain_figure(
        figures,
        figure,
        save_folder,
        "PerformanceComparison-Purity-Measure",
        False,
        save_options,
    )

    figure = Figure()
    figures.append(figure)
    axes = figure.subplots()
    for label, item in labelled:
        axes.plot(item.cumulative_evaluations, measure(item), label=label, **collated_options)
    axes.set(xlabel="total function evaluations", ylabel=measure_label)
    axes.grid(visible=True, which="both", alpha=0.25)
    axes.legend()
    _retain_figure(
        figures,
        figure,
        save_folder,
        "PerformanceComparison-TotalEvaluations-Measure",
        False,
        save_options,
    )

    figure = Figure()
    figures.append(figure)
    axes = figure.subplots()
    for label, item in labelled:
        axes.plot(
            _last(item.purity, "purity"),
            _last(measure(item), "measure"),
            label=label,
            **scatter_options,
        )
    axes.set(xlabel="purity", ylabel=measure_label)
    axes.grid(visible=True, which="both", alpha=0.25)
    axes.legend(loc="lower left")
    _retain_figure(
        figures,
        figure,
        save_folder,
        "PerformanceComparisonFinal-Purity-Measure",
        False,
        save_options,
    )

    figure = Figure()
    figures.append(figure)
    axes_3d = figure.add_subplot(projection="3d")
    for label, item in labelled:
        axes_3d.plot(
            item.cumulative_evaluations,
            item.purity,
            measure(item),
            label=label,
            **collated_options,
        )
    axes_3d.set(
        xlabel="total function evaluations",
        ylabel="purity",
        zlabel=measure_label,
    )
    axes_3d.legend()
    _retain_figure(
        figures,
        figure,
        save_folder,
        "PerformanceComparison-TotalEvaluations-Purity-Measure",
        False,
        save_options,
    )
    return figures


def plot_batch_box_metrics(
    cases: Sequence[BatchCase],
    results: Sequence[BoxMetricsInput],
    *,
    save_folder: str | Path | None = None,
    close_after_saving: bool = True,
    save_options: PlotOptions | None = None,
    individual_options: PlotOptions | None = None,
    collated_options: PlotOptions | None = None,
    scatter_options: PlotOptions | None = None,
    sensitivity_all_options: PlotOptions | None = None,
    sensitivity_individual_options: PlotOptions | None = None,
) -> tuple[Figure, ...]:
    """Plot individual, collated, and option-sensitivity box batch metrics.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases in execution and output order.
    results : Sequence[BoxMetricsInput]
        Optimization results aligned with the supplied batch cases.
    save_folder : str | Path | None
        Trusted output root; case IDs and option names are encoded as portable
        components below this root. ``None`` disables saving.
    close_after_saving : bool
        Close the per-run metric figures, which pyplot manages, after saving succeeds.
        The comparison and sensitivity figures are unmanaged and need no closing; see Notes.
    save_options : PlotOptions | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    individual_options : PlotOptions | None
        Keyword options applied to each individual-run metric plot.
    collated_options : PlotOptions | None
        Keyword options applied to the collated metric plot.
    scatter_options : PlotOptions | None
        Matplotlib keyword options for the scatter graphics.
    sensitivity_all_options : PlotOptions | None
        Style options for comparisons that can vary several recorded options.
    sensitivity_individual_options : PlotOptions | None
        Style options for comparisons changing only the selected recorded option.

    Returns
    -------
    tuple[Figure, ...]
        Figures in creation order for individual, collated, scatter, and sensitivity plots.

    Notes
    -----
    The per-run figures are pyplot figures, so ``plt.show`` displays them; a failure
    closes the ones that this call created. The collated, scatter, and sensitivity
    figures are unmanaged ``Figure`` objects that pyplot does not register.

    Sensitivity plots group cases by an existing reference case. Only finite
    numeric option values are plotted. All includes related cases even when
    other options change. Individual includes the reference and cases changing
    the selected option while all other recorded option values and presence match.
    Groups without their reference case are omitted.

    These comparisons use the last sampled pre-trim measure, last sampled
    purity, and total evaluated-design count. Individual controls other
    recorded options; All can mix their effects. Interpretation also depends
    on matching unrecorded problem inputs. The plots compare executed runs,
    not an exact response curve or the independently measured returned geometry.
    """

    _require_lengths(cases, results)
    metrics = tuple(_box_metrics(item) for item in results)
    folder = None if save_folder is None else Path(save_folder)
    _preflight_export_paths(cases, folder)
    save_style = {} if save_options is None else save_options
    figures: list[Figure] = []
    try:
        from .plotting import plot_box_metrics

        for case, item in zip(cases, metrics, strict=True):
            figures.extend(
                plot_box_metrics(
                    item,
                    line_options=individual_options,
                    save_folder=None if folder is None else folder / _export_component(case.id),
                    close_after_saving=close_after_saving,
                    save_options=save_style,
                )
            )
        collated = _plot_options(collated_options, {"linestyle": "-", "marker": "."})
        scatter = _plot_options(
            scatter_options,
            {"linestyle": "none", "marker": ".", "markersize": 12},
        )
        figures.extend(
            _comparison_figures(
                cases,
                metrics,
                measure=lambda item: item.measure_before_trim,
                measure_label="measure",
                collated_options=collated,
                scatter_options=scatter,
                save_folder=folder,
                save_options=save_style,
            )
        )
        figures.extend(
            _sensitivity_figures(
                cases,
                metrics,
                measure=lambda item: _last(item.measure_before_trim, "measure"),
                measure_label="measure",
                save_folder=folder,
                save_options=save_style,
                all_options=_plot_options(
                    sensitivity_all_options,
                    {"linestyle": "none", "marker": ".", "markersize": 12},
                ),
                individual_options=_plot_options(
                    sensitivity_individual_options,
                    {"linestyle": "--", "marker": ".", "markersize": 12},
                ),
            )
        )
        return tuple(figures)

    except BaseException:
        for figure in figures:
            plt.close(figure)
        raise


def plot_batch_component_metrics(
    cases: Sequence[BatchCase],
    results: Sequence[ComponentMetricsInput],
    *,
    save_folder: str | Path | None = None,
    close_after_saving: bool = True,
    save_options: PlotOptions | None = None,
    individual_options: PlotOptions | None = None,
    collated_options: PlotOptions | None = None,
    scatter_options: PlotOptions | None = None,
    sensitivity_all_options: PlotOptions | None = None,
    sensitivity_individual_options: PlotOptions | None = None,
    box_measure_comparison: float | None = None,
    box_result: BoxMetricsInput | None = None,
    box_measure_stage: str = "last_sampled_before_trim",
) -> tuple[Figure, ...]:
    """Plot component batch metrics, optionally normalized against a box run.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases in execution and output order.
    results : Sequence[ComponentMetricsInput]
        Optimization results aligned with the supplied batch cases.
    save_folder : str | Path | None
        Trusted output root; case IDs and option names are encoded as portable
        components below this root. ``None`` disables saving.
    close_after_saving : bool
        Close the per-run metric figures, which pyplot manages, after saving succeeds.
        The comparison and sensitivity figures are unmanaged and need no closing; see Notes.
    save_options : PlotOptions | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    individual_options : PlotOptions | None
        Keyword options applied to each individual-run metric plot.
    collated_options : PlotOptions | None
        Keyword options applied to the collated metric plot.
    scatter_options : PlotOptions | None
        Matplotlib keyword options for the scatter graphics.
    sensitivity_all_options : PlotOptions | None
        Style options for comparisons that can vary several recorded options.
    sensitivity_individual_options : PlotOptions | None
        Style options for comparisons changing only the selected recorded option.
    box_measure_comparison : float | None
        Geometric or sampled candidate-space measure in the underlying design units.
    box_result : BoxMetricsInput | None
        Optional box-run result whose sampled histories are overlaid.
    box_measure_stage : str
        ``"last_sampled_before_trim"`` (default) normalizes by the last sampled
        box's pre-trim measure; ``"final_returned"`` requires its independently
        retained final measure. An explicit ``box_measure_comparison`` overrides
        the selected denominator. Purity remains associated with sampled geometry.

    Returns
    -------
    tuple[Figure, ...]
        Figures in creation order for individual, collated, scatter, and sensitivity plots.

    Notes
    -----
    The per-run figures are pyplot figures, so ``plt.show`` displays them; a failure
    closes the ones that this call created. The collated, scatter, and sensitivity
    figures are unmanaged ``Figure`` objects that pyplot does not register.

    Sensitivity plots group cases by an existing reference case. Only finite
    numeric option values are plotted. All includes related cases even when
    other options change. Individual includes the reference and cases changing
    the selected option while all other recorded option values and presence match.
    Groups without their reference case are omitted.

    These comparisons use the last sampled pre-trim measure, last sampled
    purity, and total evaluated-design count. Individual controls other
    recorded options; All can mix their effects. Interpretation also depends
    on matching unrecorded problem inputs. The plots compare executed runs,
    not an exact response curve or the independently measured returned geometry.
    """

    _require_lengths(cases, results)
    metrics = tuple(_component_metrics(item) for item in results)
    box_metrics = None if box_result is None else _box_metrics(box_result)
    if box_measure_stage not in {"last_sampled_before_trim", "final_returned"}:
        raise ValueError("box_measure_stage must select sampled or returned geometry")
    if box_measure_comparison is None:
        if box_metrics is None:
            if box_measure_stage == "final_returned":
                raise ValueError("final returned box measure is unavailable; supply box_result")
            normalization = 1.0
        elif box_measure_stage == "last_sampled_before_trim":
            normalization = _last(box_metrics.measure_before_trim, "box measure")
        else:
            if box_metrics.final_measure is None:
                raise ValueError(
                    "final returned box measure is unavailable; supply box_measure_comparison"
                )
            normalization = box_metrics.final_measure
        measure_label = "measure" if box_metrics is None else "normalized measure"
    else:
        normalization = float(box_measure_comparison)
        measure_label = "normalized measure"
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("box_measure_comparison must be finite and positive")

    folder = None if save_folder is None else Path(save_folder)
    _preflight_export_paths(cases, folder)
    save_style = {} if save_options is None else save_options
    figures: list[Figure] = []
    try:
        from .plotting import plot_component_metrics

        for case, item in zip(cases, metrics, strict=True):
            figures.extend(
                plot_component_metrics(
                    item,
                    line_options=individual_options,
                    save_folder=None if folder is None else folder / _export_component(case.id),
                    close_after_saving=close_after_saving,
                    save_options=save_style,
                )
            )

        collated = _plot_options(collated_options, {"linestyle": "-", "marker": "."})
        scatter = _plot_options(
            scatter_options,
            {"linestyle": "none", "marker": ".", "markersize": 12},
        )
        prefix = () if box_metrics is None else (("box-shaped solution", box_metrics),)
        figures.extend(
            _comparison_figures(
                cases,
                metrics,
                measure=lambda item: item.measure_before_trim / normalization,
                measure_label=measure_label,
                prefix_metrics=prefix,
                collated_options=collated,
                scatter_options=scatter,
                save_folder=folder,
                save_options=save_style,
            )
        )
        figures.extend(
            _sensitivity_figures(
                cases,
                metrics,
                measure=lambda item: _last(item.measure_before_trim, "measure") / normalization,
                measure_label=measure_label,
                save_folder=folder,
                save_options=save_style,
                all_options=_plot_options(
                    sensitivity_all_options,
                    {"linestyle": "none", "marker": ".", "markersize": 12},
                ),
                individual_options=_plot_options(
                    sensitivity_individual_options,
                    {"linestyle": "--", "marker": ".", "markersize": 12},
                ),
            )
        )
        return tuple(figures)

    except BaseException:
        for figure in figures:
            plt.close(figure)
        raise


def _series_styles(
    count: int,
    labels: Sequence[str] | None,
    colors: Sequence[object] | None,
    markers: Sequence[str] | str | None,
    line_styles: Sequence[str] | str | None,
    common: PlotOptions,
) -> tuple[dict[str, Any], ...]:
    """Replicate shared styles and validate settings for each series.

    A shared marker or line-style string is explicitly repeated for every series. This is
    replication. Supplied per-series sequences must already have the required length.

    Parameters
    ----------
    count : int
        Number of series.
    labels : Sequence[str] | None
        Legend labels, or ``None`` for ``"1"``, ``"2"``, and so on.
    colors : Sequence[object] | None
        One color per series, or ``None`` for the axes color cycle.
    markers, line_styles : Sequence[str] | str | None
        Shared or per-series markers and line styles; ``None`` selects ``"."`` and ``"-"``.
    common : PlotOptions
        Line properties shared by every series.

    Returns
    -------
    tuple[dict[str, Any], ...]
        One line-property mapping per series.

    Raises
    ------
    ValueError
        If a per-series sequence has the wrong length.
    """
    shown_labels = (
        tuple(str(index + 1) for index in range(count)) if labels is None else tuple(labels)
    )
    shown_colors: tuple[object | None, ...] = (None,) * count if colors is None else tuple(colors)
    shown_markers = (
        (markers,) * count
        if isinstance(markers, str)
        else ((".",) * count if markers is None else tuple(markers))
    )
    shown_lines = (
        (line_styles,) * count
        if isinstance(line_styles, str)
        else (("-",) * count if line_styles is None else tuple(line_styles))
    )
    if not all(
        len(values) == count for values in (shown_labels, shown_colors, shown_markers, shown_lines)
    ):
        raise ValueError("labels, colors, markers, and line styles must match run count")
    output: list[dict[str, Any]] = []
    for label, color, marker, line_style in zip(
        shown_labels,
        shown_colors,
        shown_markers,
        shown_lines,
        strict=True,
    ):
        style = {
            "label": label,
            "marker": marker,
            "linestyle": line_style,
            **common,
        }
        if color is not None:
            style["color"] = color
        output.append(style)
    return tuple(output)


def plot_sso_comparison_box_component_metrics(
    box_results: Sequence[BoxMetricsInput],
    component_results: Sequence[ComponentMetricsInput],
    *,
    save_folder: str | Path | None = None,
    save_options: PlotOptions | None = None,
    box_labels: Sequence[str] | None = None,
    component_labels: Sequence[str] | None = None,
    box_colors: Sequence[object] | None = None,
    component_colors: Sequence[object] | None = None,
    box_markers: Sequence[str] | str | None = None,
    component_markers: Sequence[str] | str | None = None,
    box_line_styles: Sequence[str] | str | None = None,
    component_line_styles: Sequence[str] | str | None = None,
    general_options: PlotOptions | None = None,
    box_options: PlotOptions | None = None,
    component_options: PlotOptions | None = None,
) -> tuple[Figure, ...]:
    """Create the eight comparison views for box and component runs.

    Parameters
    ----------
    box_results : Sequence[BoxMetricsInput]
        Ordered box collection aligned with the corresponding variants or runs.
    component_results : Sequence[ComponentMetricsInput]
        Component metrics or optimization results in plotted run order.
    save_folder : str | Path | None
        Trusted output root; case IDs and option names are encoded as portable
        components below this root. ``None`` disables saving.
    save_options : PlotOptions | None
        Keyword options forwarded to the figure save operation. A
        ``"formats"`` entry (iterable of suffixes, or one suffix) saves
        one file per requested format; it defaults to ``("png",)`` and is
        not forwarded to :meth:`Figure.savefig`.
    box_labels : Sequence[str] | None
        Display labels aligned with the corresponding box labels entries.
    component_labels : Sequence[str] | None
        Display labels aligned with the component runs.
    box_colors : Sequence[object] | None
        A Matplotlib color or a color sequence aligned with the plotted series.
    component_colors : Sequence[object] | None
        Matplotlib colors aligned with the component runs.
    box_markers : Sequence[str] | str | None
        Marker styles used for the box-run series.
    component_markers : Sequence[str] | str | None
        One marker style or marker styles aligned with the component runs.
    box_line_styles : Sequence[str] | str | None
        Line styles used for the box-run series.
    component_line_styles : Sequence[str] | str | None
        One line style or line styles aligned with the component runs.
    general_options : PlotOptions | None
        Plot options shared by the box and component series.
    box_options : PlotOptions | None
        Matplotlib keyword options applied to box geometry or metrics.
    component_options : PlotOptions | None
        Matplotlib keyword options applied to component metrics.

    Returns
    -------
    tuple[Figure, ...]
        Comparison figures in metric-order, each containing box and component series.

    Notes
    -----
    Every figure is an unmanaged ``matplotlib.figure.Figure``. Pyplot does not register
    it, so it needs no closing and ``plt.show`` does not display it. Save it with
    ``save_folder`` or with ``Figure.savefig``.
    """

    boxes = tuple(_box_metrics(item) for item in box_results)
    components = tuple(_component_metrics(item) for item in component_results)
    if not boxes and not components:
        raise ValueError("at least one box or component result is required")
    general = {
        "markersize": 6,
        "linewidth": 1.0,
        **({} if general_options is None else general_options),
    }
    box_style = _series_styles(
        len(boxes),
        box_labels,
        box_colors,
        box_markers,
        box_line_styles,
        {**general, **({} if box_options is None else box_options)},
    )
    component_style = _series_styles(
        len(components),
        component_labels,
        component_colors,
        component_markers,
        component_line_styles,
        {**general, **({} if component_options is None else component_options)},
    )
    series = (
        *((item, style) for item, style in zip(boxes, box_style, strict=True)),
        *((item, style) for item, style in zip(components, component_style, strict=True)),
    )
    folder = None if save_folder is None else Path(save_folder)
    save_style = {} if save_options is None else save_options
    figures: list[Figure] = []

    def finish(figure: Figure, axes: object, name: str) -> None:
        """Apply common formatting and retain the completed comparison figure.

        Parameters
        ----------
        figure : Figure
            Matplotlib figure being formatted, saved, or retained.
        axes : object
            Matplotlib axes supplied by the caller. The function draws into these axes.
        name : str
            Stable programmatic name used for lookup and saved records.

        Returns
        -------
        None
            No return value.
        """
        axis = cast(Any, axes)
        axis.grid(visible=True, which="both", alpha=0.25)
        axis.legend()
        _retain_figure(
            figures,
            figure,
            folder,
            name,
            False,
            save_style,
        )

    def normalized_series(item: BoxRunMetrics) -> np.ndarray:
        """Return the normalized measures, with NaN entries for an unavailable normalization.

        Parameters
        ----------
        item : BoxRunMetrics
            Metrics of one run.

        Returns
        -------
        numpy.ndarray
            One value per iteration. NaN entries draw nothing.
        """
        if item.normalized_measure is None:
            return np.full(item.purity.size, np.nan)
        return item.normalized_measure

    iteration_views: tuple[tuple[str, str, Callable[[BoxRunMetrics], np.ndarray]], ...] = (
        ("Measure", "measure", lambda item: item.measure_before_trim),
        ("NormalizedMeasure", "normalized measure", normalized_series),
        ("GrowthRate", "growth rate", lambda item: item.growth_rate),
        ("NumberSamples", "number of sampled points", lambda item: item.evaluations),
        ("TotalTime", "total elapsed time", lambda item: item.cumulative_time),
    )
    for name, ylabel, values in iteration_views:
        figure = Figure()
        figures.append(figure)
        axes = figure.subplots()
        for item, style in series:
            axes.plot(np.arange(1, values(item).size + 1), values(item), **style)
        axes.set(xlabel="iteration", ylabel=ylabel)
        finish(figure, axes, name)

    figure = Figure()
    figures.append(figure)
    left = figure.subplots()
    right = left.twinx()
    for item, style in series:
        ratio = np.divide(
            item.measure_before_trim[1:],
            item.measure_before_trim[:-1],
            out=np.full(max(0, item.measure_before_trim.size - 1), np.nan),
            where=item.measure_before_trim[:-1] != 0,
        )
        left.plot(np.arange(2, item.measure_before_trim.size + 1), ratio, **style)
        purity_style = {**style, "linestyle": ":", "label": f"{style['label']} purity"}
        right.plot(np.arange(1, item.purity.size + 1), item.purity, **purity_style)
    left.set(xlabel="iteration", ylabel="measure ratio")
    right.set_ylabel("purity")
    left.grid(visible=True, which="both", alpha=0.25)
    handles = (*left.get_lines(), *right.get_lines())
    left.legend(handles=handles)
    _retain_figure(
        figures,
        figure,
        folder,
        "MeasureRatioPurity",
        False,
        save_style,
    )

    figure = Figure()
    figures.append(figure)
    axes = figure.subplots()
    for item, style in series:
        axes.plot(item.purity, normalized_series(item), **style)
    axes.set(xlabel="purity", ylabel="normalized measure")
    finish(figure, axes, "PurityNormalizedMeasure")

    figure = Figure()
    figures.append(figure)
    axes_3d = figure.add_subplot(projection="3d")
    for item, style in series:
        axes_3d.plot(
            item.cumulative_evaluations,
            item.purity,
            normalized_series(item),
            **style,
        )
    axes_3d.set(
        xlabel="total function evaluations",
        ylabel="purity",
        zlabel="normalized measure",
    )
    finish(figure, axes_3d, "EvaluationsPurityNormalizedMeasure")
    return tuple(figures)
