# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Read and validate Box X-Ray workbooks and their color themes.

The module parses the five required worksheets of an ``.xlsx`` workbook or an ``.ods``
OpenDocument spreadsheet into domain records and a runtime session.

Notes
-----
A workbook is untrusted input. The shared ``InputLimits`` (file, archive, worksheet, text,
and literal limits) and the X-Ray sheet and theme limits apply before any model update.
Defensive parsers read the workbook metadata and the theme. The ``Other Options`` sheet names
each option with its exact ``XRayDomain`` field name, such as ``number_samples_per_plot``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from colorsys import hls_to_rgb, rgb_to_hls
from dataclasses import dataclass, fields
from datetime import UTC, datetime, timedelta
from numbers import Real
from pathlib import Path
from typing import Any, cast

# Import only parser exceptions and handlers here.
# Use defusedxml.sax for Simple API for XML (SAX) parsing.
from xml.sax import SAXParseException  # nosec B406
from xml.sax.handler import ContentHandler  # nosec B406
from zipfile import BadZipFile, ZipFile

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.core.input_limits import InputLimits
from designoptpy.core.io import (
    OpenDocumentCell,
    WorksheetXMLInfo,
    iter_bounded_worksheet_rows,
    load_opendocument_workbook,
    parse_spreadsheet_value,
    preflight_workbook_worksheets,
    validate_archive_members,
)

from ._xray_data import XRaySampleData
from ._xray_domain import (
    XRayDomain,
    _boolean,
    _optional_text,
)
from ._xray_runtime import XRaySession, _box_options_from_mapping
from ._xray_types import (
    _BAD_RGB,
    DesignParameter,
    DesignVariable,
    Evaluator,
    QuantityOfInterest,
    SourceWorkbook,
    XRayResourceLimits,
    _validated_evaluator,
)
from .batch import _number_text, _table_value

# The workbook row that names extra stored physical measure columns. It is a reader keyword,
# not an XRayDomain field.
_PHYSICAL_FEASIBILITY_COLUMNS = "physical_feasibility_columns"

# The Unix epoch and the last whole second of Python ``datetime`` (9999-12-31T23:59:59Z) as
# seconds after it. Source workbook times outside this range are unavailable.
_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_LAST_UTC_SECOND = int(
    (datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC) - _UNIX_EPOCH).total_seconds()
)

# Other Options that hold one real number. A text value of these options reads a decimal
# comma, as the numeric sheets do, so "2,0" is 2 here and in DesignOptRs. The physical limits
# can also be vectors; their text that starts with "[" stays a literal matrix.
_REAL_SCALAR_OPTIONS = frozenset(
    {
        "number_samples_per_plot",
        "monitor",
        "maximum_number_of_plots_per_row",
        "maximum_evaluation_batch_size",
        "patch_relative_width",
        "patch_alpha",
        "physical_lower",
        "physical_upper",
    }
)

# XRayDomain fields that an "Other Options" row can set. A model, a callable sampler, stored
# samples, and deficit-option objects are code, not cell values, so their fields are absent.
_FILE_OPTIONS = frozenset(
    {
        "number_samples_per_plot",
        "monitor",
        "maximum_number_of_plots_per_row",
        "marker_colors_criterion",
        "initial_view",
        "reuse_transposed_pair_samples",
        "maximum_evaluation_batch_size",
        "optimization_options",
        "sampling_options",
        "plot_options_valid",
        "plot_options_bad",
        "plot_options_physically_infeasible",
        "plot_options_intervals",
        "plot_options_box",
        "axis_labels_options",
        "legend_options",
        "draggable_lines_color",
        "draggable_line_options",
        "patch_relative_width",
        "patch_alpha",
        "patch_options",
        "physical_lower",
        "physical_upper",
    }
)


def _option_name(name: str) -> str:
    """Return one workbook option name after an exact check against the file options.

    Parameters
    ----------
    name : str
        Text of the ``Description`` cell of an ``Other Options`` row.

    Returns
    -------
    str
        ``name`` unchanged.

    Raises
    ------
    ValueError
        If ``name`` is neither ``physical_feasibility_columns`` nor a field in
        :data:`_FILE_OPTIONS`.

    Notes
    -----
    The comparison is exact: letter case, spaces, and punctuation count, and no name has an
    alias. ``XRayDomain.configure`` also accepts ``evaluator``, ``sample_data``,
    ``sampling_method``, ``performance_deficit_options``, and ``physical_deficit_options``.
    No cell value can express these objects, so the workbook rejects their names.
    """
    if name == _PHYSICAL_FEASIBILITY_COLUMNS or name in _FILE_OPTIONS:
        return name
    raise ValueError(f"unknown or non-settable Box X-Ray workbook option {name!r}")


def parse_xray_workbook(
    filename: str | Path,
    domain_configuration: XRayDomain | None = None,
    gui_runtime_state: XRaySession | None = None,
    *,
    evaluator: Evaluator | None = None,
    sample_data: XRaySampleData | None = None,
    input_limits: InputLimits | None = None,
) -> tuple[XRayDomain, XRaySession]:
    """Read a Box X-Ray five-sheet ``.xlsx`` or ``.ods`` workbook.

    The function returns the validated domain and runtime session. It updates supplied
    objects only after the complete workbook validates.
    It supports explicit color text, packed Excel colors, and cell fills. The optional
    ``io`` dependencies provide the reader. No office program is needed.

    Parameters
    ----------
    filename : str | Path
        Path to the workbook described in Notes: an Office Open XML workbook (``.xlsx``) or
        an OpenDocument spreadsheet (``.ods``), with the suffix in any letter case. The
        function appends ``.xlsx`` when the path has no suffix; another suffix raises
        ``ValueError``. Numeric formula cells require usable results cached when the
        workbook was saved.
    domain_configuration : XRayDomain | None
        Existing domain to update after the complete workbook validates.
    gui_runtime_state : XRaySession | None
        Existing graphical user interface (GUI) runtime session to reset after successful
        parsing.
    evaluator : Evaluator | None
        Optional evaluator override that accepts one design per row.
    sample_data : XRaySampleData | None
        Optional stored-data override. It replaces the optional ``Stored Samples`` sheet
        and ignores its ``physical_feasibility_columns`` option, even when malformed.
        A model and stored data together raise ``ValueError``.
    input_limits : designoptpy.core.InputLimits | None
        File, ZIP archive, worksheet, text, and literal limits of the reader. ``None`` uses
        the ``InputLimits()`` defaults, which every DesignOptPy reader shares: a 50 MiB file,
        200,000 rows, 1,024 columns, and 5,000,000 cells per worksheet, among others.

    Returns
    -------
    tuple[XRayDomain, XRaySession]
        Validated domain and its reset or newly created runtime session.

    Raises
    ------
    TypeError
        If ``domain_configuration``, ``gui_runtime_state``, ``input_limits``, ``evaluator``,
        or ``sample_data`` has the wrong type.
    ValueError
        If the suffix is neither ``.xlsx`` nor ``.ods``, the workbook is above a limit, or it
        does not follow the schema in Notes. A workbook value of the wrong type for its
        option, such as the number ``1`` for ``optimization_options``, also raises
        ``ValueError``.
    FileNotFoundError
        If the workbook does not exist.
    ImportError
        If the optional OpenPyXL, python-calamine, or defusedxml reader is not installed.

    Notes
    -----
    The function reads the required sheets, constructs a temporary ``XRayDomain``, and
    validates its complete configuration.
    It retains supplied object identities while it replaces validated fields. It resets
    model-dependent runtime state and preserves its save directory.
    If no evaluator override is supplied, it retains the existing evaluator when an existing
    domain is given.

    Two limit objects apply before any worksheet data is created. ``input_limits`` bounds
    the file, the archive, and every worksheet, cell text, and literal. The X-Ray
    ``resource_limits`` of the supplied domain, or the defaults without one, bound the
    sheet count and the theme size, which only an Excel workbook has. The OpenDocument
    preflight (:func:`designoptpy.core.io.preflight_opendocument_worksheets`) checks every
    sheet of an ``.ods`` workbook, also a ``Stored Samples`` sheet that ``sample_data``
    replaces, because its parser builds every sheet when it opens the file.

    Provenance
        After the file-size and archive checks, and before any sheet is parsed, the reader
        records the file identity in ``XRayDomain.source_workbook``: the resolved path, the
        size in bytes, the modification time in UTC with nine fraction digits, and the SHA-256
        digest of the file bytes (:class:`~designoptpy.sso.xray.SourceWorkbook`). The record
        describes the file as the reader opened it; a file that changes during the read is not
        detected. It is not a computation input, so it never makes a result stale.

    Workbook schema
        A workbook must have these five sheet names exactly. The first row contains column
        headers.
        Every listed column must exist, including display metadata columns with blank cells.

        * ``Design Variables``: ``Variable Name``, ``Display Name``, ``Description``,
          ``Unit``, ``Design Space Lower Bound``, ``Design Space Upper Bound``,
          ``Solution Box Lower Bound``, and ``Solution Box Upper Bound``.
        * ``Constant Parameters``: ``Variable Name``, ``Display Name``, ``Description``,
          ``Unit``, and ``Value``.
        * ``Quantities of Interest``: ``Variable Name``, ``Display Name``, ``Description``,
          ``Unit``, ``Critical Lower Value``, ``Critical Upper Value``,
          ``Text when violated``, and ``Color of points where violated``.
        * ``Desired Plots``: ``Design Variable x-axis`` and ``Design Variable y-axis``.
        * ``Other Options``: ``Description`` and ``Value``.

        An optional ``Stored Samples`` sheet holds one numeric column per declared
        variable and quantity, in any order. These column names match record names
        exactly, including punctuation and case. The Other Options row
        ``physical_feasibility_columns`` names additional direct physical measures: one quoted
        name, such as ``'mass'``, or a one-row or one-column cell of names, such as
        ``{'mass','cost'}``. A blank option means none.
        Those names require the stored sheet. Other stored columns are ignored. Numeric
        text ``Inf`` or ``+Inf`` explicitly marks rejection; missing measures raise the
        same NaN error as direct stored arrays. Reading this sheet requires no model.

        Sheet names are exact. Column heading matching ignores capitalization, spaces, and
        punctuation. It retains only lowercase ASCII letters and digits. Normalized headings
        must be unique.
        The reader ignores fully blank rows and retains the order of other rows. Variable
        rows define
        design columns. Parameter rows define the constant parameter vector. Quantity rows
        define performance columns. At least one variable is required. The remaining sheets
        can contain only headers.

        Variable and quantity names are required. Parameter names and finite values are
        required for populated parameter rows. Blank display names use the corresponding name.
        Blank descriptions, units, and violation text become empty text. Bounds use the same
        units as the corresponding design coordinate or raw performance measure.

        Text cells (names, display names, descriptions, units, violation text, plot axes,
        the ``Other Options`` names, and the ``Stored Samples`` headers) give their text. A
        numeric text cell gives the shortest decimal text that reads back to the same number,
        without an exponent: 12 gives ``"12"`` and 1e-7 gives ``"0.0000001"``. A Boolean
        cell gives ``true`` or ``false``. An Excel error cell, such as ``#N/A``, and a date
        cell raise ``ValueError``.

        Numeric cells (bounds, parameter values, critical values, and stored samples) accept
        a number or numeric text. A blank cell or white-space text means "not given". For
        text, the reader removes the surrounding white space, replaces every comma with a
        period (a decimal comma), and requires one number token of the DesignOptPy
        spreadsheet literal grammar: an optional sign, ASCII digits with an optional decimal
        point, and an optional ``e``, ``E``, ``d``, or ``D`` exponent, or ``inf``,
        ``infinity``, or ``nan`` in any ASCII letter case. The token ``nan`` means "not
        given", as a blank cell does. Other text, such as ``1_000`` or ``1.000,5``, raises
        ``ValueError``. A decimal that overflows to infinity, such as ``1e999``, raises
        ``ValueError``; only ``inf`` or ``infinity`` gives infinity. A numeric cell that
        holds NaN, and a Boolean, error, or date cell, raise ``ValueError``. Because a comma is
        always a decimal separator, thousands separators are not supported.

        Design-space bounds must be finite and ordered. A blank solution lower or upper bound
        selects the corresponding one-quarter or three-quarter point of the design interval.
        Supplied solution bounds must remain inside that interval. A blank quantity lower or
        upper bound removes that side of its inclusive requirement by using infinity.
        These infinite limits leave the other side unchanged. The optional ``Active``
        column of ``Quantities of Interest`` holds a Boolean: a Boolean cell, the number 0 or
        1, or the text ``true`` or ``false`` in any ASCII letter case, also when quoted.
        False makes the quantity inactive, so its requirement is not checked. A blank cell or
        an absent column keeps the quantity active.

        Desired plot rows name two distinct variables. The first name selects the horizontal
        axis; the second selects the vertical axis. The function retains row order and
        orientation.
        Reversed pairs remain distinct. With no pair rows, select every two-variable combination.

        Each ``Description`` cell of ``Other Options`` holds the exact name of one option:
        ``physical_feasibility_columns`` or one of the ``XRayDomain`` fields
        ``number_samples_per_plot``, ``monitor``, ``maximum_number_of_plots_per_row``,
        ``marker_colors_criterion``, ``initial_view``, ``reuse_transposed_pair_samples``,
        ``maximum_evaluation_batch_size``, ``optimization_options``, ``sampling_options``,
        ``plot_options_valid``, ``plot_options_bad``, ``plot_options_physically_infeasible``,
        ``plot_options_intervals``, ``plot_options_box``, ``axis_labels_options``,
        ``legend_options``, ``draggable_lines_color``, ``draggable_line_options``,
        ``patch_relative_width``, ``patch_alpha``, ``patch_options``, ``physical_lower``, and
        ``physical_upper``. Names are exact: letter case, spaces, and punctuation count, and no
        name has an alias. The reader checks the name before the value, so an unknown name
        raises ``ValueError`` also when its value is blank. A repeated name raises
        ``ValueError``. The reader ignores rows whose name is empty or holds only white space.
        Nonempty values use bounded literal parsing. A blank value or ``[]`` sets nothing:
        the option keeps the value of the supplied domain, or the field default for a new
        domain. The quoted empty text ``''`` is text, not blank. Omitted options behave the same.
        An Excel error cell in ``Value`` raises ``ValueError``.

        The text value of a real-scalar option (``number_samples_per_plot``, ``monitor``,
        ``maximum_number_of_plots_per_row``, ``maximum_evaluation_batch_size``,
        ``patch_relative_width``, ``patch_alpha``, and a scalar ``physical_lower`` or
        ``physical_upper``) reads a decimal comma, as the numeric sheets do: ``2,0`` is 2
        and ``0,5`` is 0.5. A comma is always a decimal
        separator, so ``1,000`` is 1. Text that starts with ``[`` stays a literal matrix, in
        which a comma separates entries. ``physical_lower`` and ``physical_upper`` also accept
        a one-row or one-column matrix, such as ``[-1 -2]``, one entry per physical measure
        column.

        ``optimization_options`` is a name-value cell: one row of alternating names and
        values, such as ``{'trimming_slack',0.25,'maximum_trimming_passes',Inf}``, or rows of
        two entries, such as ``{'trimming_slack',0.25;'maximum_trimming_passes',Inf}``. The
        names are box batch-table columns, compared exactly, and the values follow the
        batch-table cell rules. Unset names keep the source defaults: the
        ``BoxSsoOptions`` defaults for a model, and reduced trimming passes with a 200-pass
        cap for stored samples. The reader builds these options once while it reads the
        workbook, so an unknown name or an invalid value raises ``ValueError`` before any
        projection or optimization. The name ``requirement_space`` selects the rule that
        labels samples acceptable and useful during the box optimization, ``Omega0`` to
        ``Omega3``. The plots do not use it: their categories come from the performance and
        physical feasibility labels alone.

        The violation color of a quantity comes from an explicit color name, hexadecimal
        color, or three-entry matrix such as ``[1 0 0]`` in ``Color of points where
        violated``, else from the optional ``Color of points where violated background``
        packed Excel color column. Otherwise, it resolves the color cell's fill, including its
        theme and tint. An OpenDocument cell gives its background color, which has no theme
        or tint. The color is red when none is available. RGB components must lie in
        [0, 1]. The text ``none`` raises ``ValueError``, because it would draw nothing.

    Examples
    --------
    The source checkout includes a complete development workbook at
    ``designoptpy/examples/application_examples/data/XRayInputCarCrash.xlsx``.
    Its five worksheets illustrate this schema. Development workbooks are excluded from
    installable package archives.
    """

    if domain_configuration is not None and not isinstance(domain_configuration, XRayDomain):
        raise TypeError("domain_configuration must be XRayDomain or None")
    if gui_runtime_state is not None and not isinstance(gui_runtime_state, XRaySession):
        raise TypeError("gui_runtime_state must be XRaySession or None")
    limits = InputLimits() if input_limits is None else input_limits
    if not isinstance(limits, InputLimits):
        raise TypeError("input_limits must be InputLimits or None")
    if sample_data is not None and not isinstance(sample_data, XRaySampleData):
        raise TypeError("sample_data must be XRaySampleData or None")
    resource_limits = (
        XRayResourceLimits()
        if domain_configuration is None
        else domain_configuration.resource_limits
    )
    path = _workbook_path(filename, limits, resource_limits)
    # The identity describes the admitted file before any sheet is parsed.
    source = _source_workbook(path)
    sheets = _read_workbook(path, limits, resource_limits, read_stored_samples=sample_data is None)
    variables = _variables_from_rows(sheets["Design Variables"])
    parameters = _parameters_from_rows(sheets["Constant Parameters"])
    quantities = _quantities_from_rows(sheets["Quantities of Interest"], limits)
    raw_pairs = _pairs_from_rows(sheets["Desired Plots"])
    options = _options_from_rows(
        sheets["Other Options"], limits, read_stored_samples=sample_data is None
    )
    physical_columns = cast(tuple[str, ...], options.pop(_PHYSICAL_FEASIBILITY_COLUMNS, ()))
    if physical_columns and "Stored Samples" not in sheets:
        raise ValueError("physical_feasibility_columns requires the Stored Samples sheet")

    # Start from the supplied domain, apply the workbook, and validate a temporary domain.
    values = (
        {}
        if domain_configuration is None
        else {
            item.name: getattr(domain_configuration, item.name)
            for item in fields(domain_configuration)
            if item.init
        }
    )
    values.update(options)
    values.update(
        variables=variables,
        quantities_of_interest=quantities,
        parameters=parameters,
        desired_pairs=raw_pairs,
        resource_limits=resource_limits,
        source_workbook=source,
    )
    if evaluator is not None or domain_configuration is None:
        values["evaluator"] = evaluator
    if sample_data is not None:
        values["sample_data"] = sample_data
    elif "Stored Samples" in sheets:
        values["sample_data"] = _samples_from_rows(
            sheets["Stored Samples"], variables, quantities, physical_columns
        )
    # The supplied objects are checked first: the sample data above, and here the two callables
    # that no workbook cell sets. The evaluator comes from the argument or from
    # domain_configuration, and sampling_method from domain_configuration. Every later
    # TypeError then comes from a workbook value, and it is reported as ValueError.
    _validated_evaluator(values.get("evaluator"))
    if domain_configuration is not None:
        domain_configuration._validated_option("sampling_method", values["sampling_method"])
    try:
        parsed = XRayDomain(**values)
    except TypeError as error:
        raise ValueError(f"invalid workbook value: {error}") from error
    if "optimization_options" in options:
        _check_workbook_optimization_options(
            parsed.optimization_options, stored=parsed.sample_data is not None
        )

    # Only a complete, valid workbook reaches the supplied objects.
    if domain_configuration is None:
        domain = parsed
    else:
        domain_configuration._copy_from(parsed)
        domain = domain_configuration
    if gui_runtime_state is None:
        runtime = XRaySession(domain)
    else:
        gui_runtime_state.reset_for_new_domain(domain)
        runtime = gui_runtime_state
    return domain, runtime


def _source_workbook(path: Path) -> SourceWorkbook:
    """Return the path, size, modification time, and SHA-256 digest of one workbook file.

    Parameters
    ----------
    path : Path
        Resolved path of an admitted workbook.

    Returns
    -------
    SourceWorkbook
        ``path`` as text, the size and the modification time from one ``stat`` call, and
        the SHA-256 digest of the file bytes, read in chunks of 1 MiB.

    Raises
    ------
    OSError
        If the file cannot be read.

    Notes
    -----
    ``modified_utc`` comes from ``st_mtime_ns``, so it keeps the exact nanoseconds that the
    file system reports. The calendar conversion is the proleptic Gregorian calendar without
    leap seconds. A time before 1970-01-01 or after 9999-12-31T23:59:59.999999999Z, the last
    instant of Python ``datetime``, gives ``None``; DesignOptRs applies the same bounds, so
    both write the same text for the same file.
    """
    status = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return SourceWorkbook(
        path=str(path),
        size_bytes=status.st_size,
        modified_utc=_utc_text(status.st_mtime_ns),
        sha256=digest.hexdigest(),
    )


def _utc_text(nanoseconds: int) -> str | None:
    """Return a time after the Unix epoch as UTC text with nine fraction digits.

    Parameters
    ----------
    nanoseconds : int
        Nanoseconds after 1970-01-01T00:00:00Z, such as ``os.stat_result.st_mtime_ns``.

    Returns
    -------
    str | None
        ``YYYY-MM-DDTHH:MM:SS.fffffffffZ``, or ``None`` for a negative time or a time after
        9999-12-31T23:59:59.999999999Z.

    Notes
    -----
    The whole seconds go through ``datetime``; the fraction stays an integer, so no float
    rounding can change a digit.
    """
    seconds, fraction = divmod(nanoseconds, 1_000_000_000)
    if nanoseconds < 0 or seconds > _LAST_UTC_SECOND:
        return None
    moment = _UNIX_EPOCH + timedelta(seconds=seconds)
    return f"{moment:%Y-%m-%dT%H:%M:%S}.{fraction:09d}Z"


def _check_workbook_optimization_options(configured: object, *, stored: bool) -> None:
    """Build the options of the ``optimization_options`` cell once, and discard them.

    Parameters
    ----------
    configured : object
        The validated domain value of the cell: a read-only mapping with text keys.
    stored : bool
        True when the domain holds stored samples. It selects the stored-source defaults.

    Returns
    -------
    None
        No return value. The domain keeps the mapping, and the optimization builds it again
        with the same rule.

    Raises
    ------
    ValueError
        If the mapping holds a name that is not a box batch-table column, or an invalid
        value. The message names ``optimization_options``.

    Notes
    -----
    The check moves the errors of the cell to read time, before any projection or
    optimization, and before the supplied domain changes. DesignOptRs applies the same rule.
    """
    if not isinstance(configured, Mapping):
        return
    try:
        _box_options_from_mapping(cast(Mapping[str, object], configured), stored=stored)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Other Options optimization_options: {error}") from error


def _workbook_path(
    filename: str | Path, limits: InputLimits, resource_limits: XRayResourceLimits
) -> Path:
    """Return the resolved path of an admitted ``.xlsx`` or ``.ods`` workbook.

    The function appends ``.xlsx`` when no suffix is supplied. It accepts the suffixes
    ``.xlsx`` and ``.ods`` in any letter case and rejects another suffix, a missing file, and
    a file above ``limits.maximum_file_bytes``. An ``.xlsx`` archive must also pass the
    archive checks here. The OpenDocument preflight checks an ``.ods`` archive when the
    workbook is read. These checks run before the workbook reader allocates worksheet data.

    Parameters
    ----------
    filename : str | Path
        Workbook path, with the ``.xlsx`` or ``.ods`` suffix, or without a suffix.
    limits : InputLimits
        File-size and archive limits.
    resource_limits : XRayResourceLimits
        Theme-size and sheet-count limits.

    Returns
    -------
    Path
        Resolved path of the admitted workbook.

    Raises
    ------
    TypeError
        If ``filename`` is not a path or text.
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the suffix is neither ``.xlsx`` nor ``.ods``, or a limit or archive check fails.
    """
    if not isinstance(filename, (str, Path)):
        raise TypeError("filename must be a path or string")
    path = Path(filename)
    if path.suffix == "":
        path = path.with_suffix(".xlsx")
    elif path.suffix.casefold() not in {".xlsx", ".ods"}:
        raise ValueError("Box X-Ray input must be an .xlsx or .ods workbook")
    if not path.is_file():
        raise FileNotFoundError(path)
    resolved = path.resolve()
    size = resolved.stat().st_size
    if size > limits.maximum_file_bytes:
        raise ValueError(
            f"Box X-Ray workbook is {size:,} bytes; the configured limit is "
            f"{limits.maximum_file_bytes:,} bytes"
        )
    if resolved.suffix.casefold() == ".xlsx":
        _validate_xlsx_archive(resolved, limits, resource_limits)
    return resolved


def _validate_xlsx_archive(
    path: Path, limits: InputLimits, resource_limits: XRayResourceLimits
) -> None:
    """Check the workbook archive metadata before any worksheet is opened.

    The function applies the shared member, expanded-size, and compression-ratio limits of
    ``limits``. It then applies the theme byte limit and the sheet limit of
    ``resource_limits``. The sheet limit applies both to the declared sheets and to the
    worksheet members. A file that is not a ZIP container raises ``ValueError``.

    Parameters
    ----------
    path : Path
        Existing workbook file.
    limits : InputLimits
        Archive member, expanded-size, and compression-ratio limits.
    resource_limits : XRayResourceLimits
        Theme-size and sheet-count limits.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If the file is not a ZIP container or a limit is exceeded.
    """
    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
            validate_archive_members(members, limits)
            for member in members:
                if (
                    re.fullmatch(r"xl/theme/[^/]+\.xml", member.filename)
                    and member.file_size > resource_limits.maximum_theme_bytes
                ):
                    raise ValueError(
                        f"workbook theme {member.filename!r} declares {member.file_size:,} "
                        f"bytes; the configured limit is {resource_limits.maximum_theme_bytes:,}"
                    )
            if "xl/workbook.xml" in archive.namelist():
                _validate_workbook_sheet_count(archive, resource_limits.maximum_sheets)
            worksheets = [
                member
                for member in members
                if re.fullmatch(r"xl/worksheets/[^/]+\.xml", member.filename)
            ]
            if len(worksheets) > resource_limits.maximum_sheets:
                raise ValueError(
                    f"Box X-Ray workbook contains {len(worksheets):,} worksheets; "
                    f"the configured limit is {resource_limits.maximum_sheets:,}"
                )
    except BadZipFile as error:
        raise ValueError("Box X-Ray input is not a valid XLSX ZIP container") from error


def _validate_workbook_sheet_count(archive: ZipFile, maximum_sheets: int) -> None:
    """Count the sheets that ``xl/workbook.xml`` declares, without building a document tree.

    The function raises ``ValueError`` above ``maximum_sheets`` or for malformed metadata.
    Parsing needs the defensive ``defusedxml`` dependency.

    Parameters
    ----------
    archive : ZipFile
        Open workbook archive that contains ``xl/workbook.xml``.
    maximum_sheets : int
        Positive sheet limit.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If the workbook declares more than ``maximum_sheets`` sheets or its metadata XML is
        malformed.
    ImportError
        If ``defusedxml`` is absent.

    Notes
    -----
    A Simple API for XML (SAX) handler sees each streamed start element. It compares the
    local element name, after any namespace prefix, with ``sheet``. Document type
    definitions are forbidden, which blocks entity expansion.
    """
    try:
        from defusedxml import sax as defensive_sax
        from defusedxml.common import DefusedXmlException
    except ImportError as error:
        raise ImportError(
            "Box X-Ray workbook parsing requires: pip install 'designoptpy-core[io]'"
        ) from error

    class _SheetLimitError(ValueError):
        """Report a workbook sheet count above the configured limit.

        The streaming sheet counter raises this ValueError subtype.

        Notes
        -----
        A distinct subtype preserves the limit error instead of converting it to a
        malformed-document error.
        """

    class _SheetCountHandler(ContentHandler):
        """Count workbook sheet elements as the parser streams them.

        The handler retains only a scalar count and rejects values above the enclosing
        resource limit.

        Notes
        -----
        A Simple API for XML (SAX) handler observes each Extensible Markup Language (XML)
        start element without retaining a document tree.
        """

        def __init__(self) -> None:
            """Initialize a sheet parser handler with a zero count.

            No call-time inputs.

            The initializer calls the parent initializer before it sets the count.

            Returns
            -------
            None
                No return value.

            Notes
            -----
            Only the count is retained; sheet elements need no in-memory document tree.
            """
            super().__init__()
            self.count = 0

        def startElement(self, name: str, attributes: object) -> None:  # noqa: N802
            """Count a workbook sheet start element and enforce the limit.

            The method ignores attributes and non-sheet elements. It raises the sheet-limit
            error when the count exceeds the limit.

            Parameters
            ----------
            name : str
                Qualified element name supplied by the streaming parser.
            attributes : object
                Parser attribute collection for the element. Workbook sheet
                counting does not inspect attributes.

            Returns
            -------
            None
                No return value.

            Notes
            -----
            The method matches the local element name after it removes the XML prefix before
            a colon. It counts each streamed declaration independently.
            """
            del attributes
            if name.rsplit(":", maxsplit=1)[-1] != "sheet":
                return
            self.count += 1
            if self.count > maximum_sheets:
                raise _SheetLimitError(
                    f"Box X-Ray workbook declares more than {maximum_sheets:,} worksheets"
                )

    try:
        with archive.open("xl/workbook.xml") as stream:
            defensive_sax.parse(stream, _SheetCountHandler(), forbid_dtd=True)
    except _SheetLimitError:
        raise
    except (DefusedXmlException, SAXParseException) as error:
        raise ValueError("Box X-Ray workbook metadata XML is malformed") from error


_SHEET_NAMES = (
    "Design Variables",
    "Constant Parameters",
    "Quantities of Interest",
    "Desired Plots",
    "Other Options",
)


type _WorkbookRow = tuple[dict[str, object], dict[str, object]]


@dataclass(frozen=True, slots=True)
class _WorksheetData:
    """Store normalized worksheet rows and color metadata.

    The record holds header names, value and cell pairs, and the resolved theme color
    sequence.

    Notes
    -----
    The read-only wrapper lets row parsers read values and fill styles from the same row
    without reopening the workbook.
    """

    headers: frozenset[str]
    rows: tuple[_WorkbookRow, ...]
    theme_colors: tuple[str | None, ...] = ()


def _read_workbook(
    path: Path,
    limits: InputLimits,
    resource_limits: XRayResourceLimits,
    *,
    read_stored_samples: bool = True,
) -> dict[str, _WorksheetData]:
    """Read the five required worksheets and the theme colors of an admitted workbook.

    Parameters
    ----------
    path : pathlib.Path
        Workbook that passed the archive checks.
    limits : InputLimits
        Worksheet, cell text, and literal limits.
    resource_limits : XRayResourceLimits
        Source of the theme byte limit.

    Returns
    -------
    dict[str, _WorksheetData]
        Normalized values and cells of each required worksheet, keyed by its name.

    Raises
    ------
    ImportError
        If the optional OpenPyXL, python-calamine, or defusedxml reader is not installed.
    ValueError
        If a required worksheet is missing, the workbook holds more sheets than
        ``resource_limits.maximum_sheets``, or its content exceeds the limits.

    Notes
    -----
    Worksheet dimensions are checked from the XML before the reader loads any data. The
    reader opens the workbook read-only and uses the formula results that the spreadsheet
    program saved (the formula cache); it does not recalculate formulas. It is always closed.
    An ``.ods`` workbook is read with :func:`designoptpy.core.io.load_opendocument_workbook`,
    which checks every sheet before it parses them, and resolves the cell fills of
    ``Quantities of Interest``. It has no theme colors.
    """
    if path.suffix.casefold() == ".ods":
        return _read_opendocument_workbook(
            path, limits, resource_limits, read_stored_samples=read_stored_samples
        )
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise ImportError(
            "Box X-Ray workbook parsing requires: pip install 'designoptpy-core[io]'"
        ) from error
    # A replaced Stored Samples sheet stays unread, so its size cannot block the replacement.
    skipped = () if read_stored_samples else ("Stored Samples",)
    info = {
        item.title: item
        for item in preflight_workbook_worksheets(path, limits, skip_worksheets=skipped)
    }
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        missing = [name for name in _SHEET_NAMES if name not in workbook.sheetnames]
        if missing:
            raise ValueError(f"Box X-Ray workbook is missing sheets: {', '.join(missing)}")
        theme_colors = _theme_colors(
            getattr(workbook, "loaded_theme", None),
            maximum_bytes=resource_limits.maximum_theme_bytes,
        )
        return {
            name: _worksheet_rows(workbook[name], theme_colors, limits, info=info.get(name))
            for name in (
                *_SHEET_NAMES,
                *(
                    ("Stored Samples",)
                    if read_stored_samples and "Stored Samples" in workbook.sheetnames
                    else ()
                ),
            )
        }
    finally:
        workbook.close()


def _read_opendocument_workbook(
    path: Path,
    limits: InputLimits,
    resource_limits: XRayResourceLimits,
    *,
    read_stored_samples: bool,
) -> dict[str, _WorksheetData]:
    """Read the required worksheets of an admitted OpenDocument spreadsheet.

    Parameters
    ----------
    path : pathlib.Path
        ``.ods`` workbook below the file-size limit.
    limits : InputLimits
        File, archive, worksheet, cell text, and literal limits.
    resource_limits : XRayResourceLimits
        Source of the sheet limit.
    read_stored_samples : bool
        True also reads an optional ``Stored Samples`` sheet.

    Returns
    -------
    dict[str, _WorksheetData]
        Normalized values and cells of each required worksheet, keyed by its name.

    Raises
    ------
    ImportError
        If python-calamine or defusedxml is not installed.
    ValueError
        If the preflight fails, the workbook holds more than
        ``resource_limits.maximum_sheets`` sheets, or a required sheet is missing.

    Notes
    -----
    The preflight has already bounded the parse of every sheet, so the sheet limit here is
    the same structure rule as for an ``.xlsx`` workbook, not a parse bound. A
    ``Stored Samples`` sheet that ``sample_data`` replaces is still checked, because the
    parser builds every sheet.
    """
    workbook = load_opendocument_workbook(path, limits, fill_worksheets=("Quantities of Interest",))
    try:
        info = {item.title: item for item in workbook.worksheet_info}
        if len(info) > resource_limits.maximum_sheets:
            raise ValueError(
                f"Box X-Ray workbook contains {len(info):,} worksheets; "
                f"the configured limit is {resource_limits.maximum_sheets:,}"
            )
        missing = [name for name in _SHEET_NAMES if name not in info]
        if missing:
            raise ValueError(f"Box X-Ray workbook is missing sheets: {', '.join(missing)}")
        names = (
            *_SHEET_NAMES,
            *(("Stored Samples",) if read_stored_samples and "Stored Samples" in info else ()),
        )
        return {
            name: _worksheet_rows(workbook[name], (), limits, info=info[name]) for name in names
        }
    finally:
        workbook.close()


_NUMERIC_WORKBOOK_HEADERS = frozenset(
    {
        "designspacelowerbound",
        "designspaceupperbound",
        "solutionboxlowerbound",
        "solutionboxupperbound",
        "criticallowervalue",
        "criticaluppervalue",
        "value",
    }
)


def _worksheet_rows(
    worksheet: object,
    theme_colors: tuple[str | None, ...],
    limits: InputLimits,
    *,
    info: WorksheetXMLInfo | None,
) -> _WorksheetData:
    """Return normalized worksheet headers, nonempty rows, and cell metadata.

    The function iterates rows with a bound, and nonempty headers must be unique.
    Stored-sample headers keep their exact column names; configuration-sheet headers are
    normalized. Header cells follow :func:`_cell_text`, so a numeric stored header names a
    column. The function rejects numeric formula cells without usable cached results.

    Parameters
    ----------
    worksheet : object
        Open ``openpyxl`` worksheet.
    theme_colors : tuple[str | None, ...]
        Workbook theme colors as six-digit hexadecimal text, or ``None`` where unavailable.
    limits : InputLimits
        Row, column, cell, and text limits.
    info : WorksheetXMLInfo | None
        Formula-cell coordinates found by the archive preflight, or ``None``.

    Returns
    -------
    _WorksheetData
        Header set, nonempty rows with their cells, and the theme colors.

    Raises
    ------
    ValueError
        If headers repeat under their matching rule, a header cell is an error or date cell, a
        numeric formula cell has no usable cached number, or a limit is exceeded.

    Notes
    -----
    The first row defines field names. Later rows pair values with their original cells,
    preserving fill metadata.
    The function skips rows whose named values are all empty. Theme colors accompany the
    result for later fill resolution.
    """
    sheet = cast(Any, worksheet)
    rows = cast(
        list[tuple[Any, ...]],
        list(iter_bounded_worksheet_rows(sheet, limits=limits, values_only=False, info=info)),
    )

    if not rows:
        return _WorksheetData(frozenset(), (), theme_colors)
    stored_sheet = info is not None and info.title == "Stored Samples"
    headers = [
        _cell_text(cell) if stored_sheet else _canonical_header(_cell_text(cell))
        for cell in rows[0]
    ]
    named_headers = [header for header in headers if header]
    if len(set(named_headers)) != len(named_headers):
        raise ValueError("worksheet headers must be unique under their matching rule")
    output: list[_WorkbookRow] = []
    # Both formula checks below concern formula cells only, and every uncached formula cell is a
    # formula cell, so a sheet without formula cells skips the checks of every cell.
    check_formulas = info is not None and bool(info.formula_coordinates)
    for cells in rows[1:]:
        if info is not None and check_formulas:
            for header, cell in zip(headers, cells, strict=False):
                coordinate = getattr(cell, "coordinate", "").upper()
                if (
                    header in _NUMERIC_WORKBOOK_HEADERS
                    and coordinate in info.uncached_formula_coordinates
                ):
                    raise ValueError(
                        f"worksheet {info.title!r} cell {cell.coordinate} has an uncached formula; "
                        "recalculate and save the workbook to cache its numeric result, "
                        "or use a literal number"
                    )
                numeric_limit = header in _NUMERIC_WORKBOOK_HEADERS and (
                    header != "value" or info.title == "Constant Parameters"
                )
                if numeric_limit and coordinate in info.formula_coordinates:
                    try:
                        cached = _numeric_entry(cell.value)
                    except (TypeError, ValueError):
                        cached = np.nan
                    if np.isnan(cached):
                        raise ValueError(
                            f"worksheet {info.title!r} cell {coordinate} "
                            "has no usable numeric cache; "
                            "recalculate and save the workbook, or use a literal number"
                        )
        values = {
            header: cell.value for header, cell in zip(headers, cells, strict=False) if header
        }
        if not any(not _is_empty(value) for value in values.values()):
            continue
        cell_map = {header: cell for header, cell in zip(headers, cells, strict=False) if header}
        output.append((values, cell_map))
    return _WorksheetData(
        frozenset(header for header in headers if header),
        tuple(output),
        theme_colors,
    )


def _canonical_header(text: str) -> str:
    """Return a lowercase letters-and-digits worksheet field name.

    The function case-folds the header text. It then removes every character except
    lowercase letters and digits.

    Parameters
    ----------
    text : str
        Header text from :func:`_cell_text`.

    Returns
    -------
    str
        Case-folded text containing only ASCII lowercase letters and digits.
        Equivalent punctuation and capitalization give the same lookup key.

    Notes
    -----
    Normalized names match workbook columns regardless of spaces, punctuation, or
    capitalization.
    """
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def _cell_text(cell: object) -> str:
    """Return the text of one workbook text cell with the shared cell-text rule.

    Parameters
    ----------
    cell : object
        OpenPyXL cell, read with ``values_only=False``, or ``None`` for a cell after the end
        of a short row.

    Returns
    -------
    str
        The untrimmed text of a text cell; empty text for an empty cell; ``"true"`` or
        ``"false"`` for a Boolean cell; and the shortest decimal text that reads back to the
        same number, without an exponent, for a numeric cell (12 gives ``"12"`` and 1e-7 gives
        ``"0.0000001"``).

    Raises
    ------
    ValueError
        If the cell holds an Excel error value, such as ``#N/A``, or a date or another value.

    Notes
    -----
    DesignOptRs converts the same cells to the same text, so a numeric or Boolean name cell
    names the same record in both readers. An error cell gives its error text in value-only
    reading, so the cell type ``"e"`` identifies it.
    """
    value = getattr(cell, "value", None)
    coordinate = getattr(cell, "coordinate", "?")
    if _is_error_cell(cell):
        raise ValueError(f"workbook cell {coordinate} holds the error value {value!r}")
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Real):
        return _number_text(float(value))
    raise ValueError(
        f"workbook cell {coordinate} holds a {type(value).__name__} value; a text cell holds "
        "text, a number, or a Boolean"
    )


def _is_error_cell(cell: object) -> bool:
    """Return whether a workbook cell holds an Excel error value.

    Parameters
    ----------
    cell : object
        OpenPyXL cell, or ``None``.

    Returns
    -------
    bool
        True when the cell type is ``"e"``, as for ``#N/A`` or ``#DIV/0!``.
    """
    return getattr(cell, "data_type", None) == "e"


def _require_headers(
    data: _WorksheetData,
    required: Sequence[str],
    sheet: str,
) -> None:
    """Reject a worksheet missing required normalized columns.

    The ``sheet`` name identifies the rejected worksheet in the error.

    Parameters
    ----------
    data : _WorksheetData
        Worksheet headers and rows.
    required : Sequence[str]
        Normalized required header names.
    sheet : str
        Worksheet name used in the error message.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If a required header is missing.

    Notes
    -----
    The function compares each required name with the retained header set before it parses
    records.
    """
    missing = [name for name in required if name not in data.headers]
    if missing:
        raise ValueError(f"{sheet} sheet is missing columns: {', '.join(missing)}")


def _variables_from_rows(
    data: _WorksheetData,
) -> tuple[DesignVariable, ...]:
    """Build design variable records from worksheet rows.

    The function requires names, outer bounds, and all required columns. It also requires at
    least one variable. When a solution bound is absent, it uses the corresponding endpoint of
    the central half of the design interval.

    Parameters
    ----------
    data : _WorksheetData
        Validated headers and worksheet row values. Blank solution bounds are optional.

    Returns
    -------
    tuple of DesignVariable
        Ordered variables with finite solution bounds inside their design intervals.

    Raises
    ------
    ValueError
        If a required column, name, variable, or valid numerical bound is missing.

    Notes
    -----
    The function interpolates the endpoints at one-quarter and three-quarters of the
    interval.
    Stable box interpolation avoids overflow in a midpoint sum or full interval width.
    Supplied solution bounds retain their values instead of using these defaults.
    DesignVariable construction validates finite ordered bounds and containment.
    """
    required = (
        "variablename",
        "displayname",
        "description",
        "unit",
        "designspacelowerbound",
        "designspaceupperbound",
        "solutionboxlowerbound",
        "solutionboxupperbound",
    )
    _require_headers(data, required, "Design Variables")
    output: list[DesignVariable] = []
    for index, (row, cells) in enumerate(data.rows, start=2):
        name = _cell_text(cells.get("variablename"))
        lower = _numeric_entry(row.get("designspacelowerbound"))
        upper = _numeric_entry(row.get("designspaceupperbound"))
        if not name or np.isnan(lower) or np.isnan(upper):
            raise ValueError(f"design variable in workbook row {index} requires a name and bounds")
        box_lower = _numeric_entry(row.get("solutionboxlowerbound"))
        box_upper = _numeric_entry(row.get("solutionboxupperbound"))
        if np.isnan(box_lower) or np.isnan(box_upper):
            default_bounds = Box(np.array([lower]), np.array([upper])).interpolate(
                [[0.25], [0.75]]
            )[:, 0]
            box_lower = float(default_bounds[0]) if np.isnan(box_lower) else box_lower
            box_upper = float(default_bounds[1]) if np.isnan(box_upper) else box_upper
        output.append(
            DesignVariable(
                name,
                lower,
                upper,
                box_lower,
                box_upper,
                _optional_text(_cell_text(cells.get("displayname"))),
                _cell_text(cells.get("description")),
                _cell_text(cells.get("unit")),
            )
        )
    if not output:
        raise ValueError("Design Variables sheet must define at least one variable")
    return tuple(output)


def _parameters_from_rows(
    data: _WorksheetData,
) -> tuple[DesignParameter, ...]:
    """Build constant parameter records from worksheet rows.

    The function requires parameter columns and preserves workbook row order. An empty
    worksheet yields an empty parameter tuple.

    Parameters
    ----------
    data : _WorksheetData
        Rows of the ``Constant Parameters`` worksheet.

    Returns
    -------
    tuple[DesignParameter, ...]
        Parameters in row order.

    Raises
    ------
    ValueError
        If a column is missing, a value is not numeric, or a record check fails.

    Notes
    -----
    The function converts numeric entries and display metadata before record construction
    checks each required name and finite value.
    """
    required = ("variablename", "displayname", "description", "unit", "value")
    _require_headers(data, required, "Constant Parameters")
    return tuple(
        DesignParameter(
            _cell_text(cells.get("variablename")),
            _numeric_entry(row.get("value")),
            _optional_text(_cell_text(cells.get("displayname"))),
            _cell_text(cells.get("description")),
            _cell_text(cells.get("unit")),
        )
        for row, cells in data.rows
    )


def _quantities_from_rows(
    data: _WorksheetData,
    limits: InputLimits,
) -> tuple[QuantityOfInterest, ...]:
    """Build quantity of interest records from worksheet rows.

    The function requires names and quantity columns. Missing lower and upper limits become
    negative and positive infinity. The optional ``Active`` column decides whether each
    quantity is active; a blank cell or an absent column means active.

    Parameters
    ----------
    data : _WorksheetData
        Rows of the ``Quantities of Interest`` worksheet.
    limits : InputLimits
        Literal limits for explicit color text and ``Active`` text.

    Returns
    -------
    tuple[QuantityOfInterest, ...]
        Quantities in row order. A blank limit is infinite (unbounded).

    Raises
    ------
    ValueError
        If a column or name is missing, a limit is not numeric, an ``Active`` value is not a
        Boolean, or a record check fails.

    Notes
    -----
    The function reads violation colors from explicit values or cell styles.
    ``QuantityOfInterest`` construction validates limit order and color components. An
    ``Active`` value uses the shared literal grammar and then the Boolean rule of the
    ``Other Options``: a Boolean cell, the number 0 or 1, or the text ``true`` or ``false``
    in any ASCII letter case, also when quoted. DesignOptRs writes this column, so an inactive
    quantity of a DesignOptRs workbook stays inactive here.
    """
    required = (
        "variablename",
        "displayname",
        "description",
        "unit",
        "criticallowervalue",
        "criticaluppervalue",
        "textwhenviolated",
        "colorofpointswhereviolated",
    )
    _require_headers(data, required, "Quantities of Interest")
    output: list[QuantityOfInterest] = []
    for index, (row, cells) in enumerate(data.rows, start=2):
        name = _cell_text(cells.get("variablename"))
        if not name:
            raise ValueError(f"quantity of interest in workbook row {index} requires a name")
        lower = _numeric_entry(row.get("criticallowervalue"))
        upper = _numeric_entry(row.get("criticaluppervalue"))
        lower = -np.inf if np.isnan(lower) else lower
        upper = np.inf if np.isnan(upper) else upper
        color = _workbook_color(row, cells, data.theme_colors, limits)
        # A blank cell or an absent Active column keeps the quantity active.
        raw_active = row.get("active")
        active = (
            True
            if _is_empty(raw_active)
            else _boolean(
                parse_spreadsheet_value(raw_active, limits=limits),
                f"Active in workbook row {index}",
            )
        )
        output.append(
            QuantityOfInterest(
                name,
                lower,
                upper,
                active,
                _optional_text(_cell_text(cells.get("displayname"))),
                _cell_text(cells.get("description")),
                _cell_text(cells.get("unit")),
                color,
                _cell_text(cells.get("textwhenviolated")),
            )
        )
    return tuple(output)


def _pairs_from_rows(
    data: _WorksheetData,
) -> tuple[tuple[str, str], ...]:
    """Return named projection pairs from the desired plots worksheet.

    The function requires horizontal and vertical variable columns. It preserves row order
    and pair orientation.

    Parameters
    ----------
    data : _WorksheetData
        Rows of the ``Desired Plots`` worksheet.

    Returns
    -------
    tuple[tuple[str, str], ...]
        ``(horizontal, vertical)`` variable names in row order.

    Raises
    ------
    ValueError
        If a required column is missing.

    Notes
    -----
    The function converts cell values to text. Domain construction later resolves those
    names to validated zero-based variable indices.
    """
    required = ("designvariablexaxis", "designvariableyaxis")
    _require_headers(data, required, "Desired Plots")
    return tuple(
        (_cell_text(cells.get("designvariablexaxis")), _cell_text(cells.get("designvariableyaxis")))
        for _, cells in data.rows
    )


def _options_from_rows(
    data: _WorksheetData,
    limits: InputLimits,
    *,
    read_stored_samples: bool = True,
) -> dict[str, object]:
    """Read workbook options with exact names, bounded literal parsing, and domain defaults.

    The function requires description and value columns. Each description cell holds the exact
    name of one option. The function checks every name before it parses any value, so an
    unknown name fails also when its value is blank. It ignores rows whose name is empty or
    holds only white space, and it rejects repeated names.
    A literal is text representing a stored value, such as a number, list, or dictionary.
    Literal parsing reads that value without executing arbitrary Python expressions.

    Parameters
    ----------
    data : _WorksheetData
        Rows of the ``Other Options`` worksheet.
    limits : InputLimits
        Text, nesting, and element limits of literal parsing.
    read_stored_samples : bool, default=True
        True parses the ``physical_feasibility_columns`` row. False skips its value, because a
        supplied ``sample_data`` replaces the stored sheet.

    Returns
    -------
    dict[str, object]
        Values keyed by ``XRayDomain`` field name, plus ``physical_feasibility_columns`` when
        that row is read. A blank option or ``[]`` has no entry.

    Raises
    ------
    ValueError
        If a column is missing, a name is unknown or repeated, a value is an Excel error
        cell, or a literal is invalid. A literal error has a note that names the option.

    Notes
    -----
    The function parses nonempty values under text, nesting, and element limits. A blank value
    and the empty matrix ``[]`` set nothing, so the option keeps the value of the supplied
    domain, or the ``XRayDomain`` field default when no domain is supplied. Only the raw cell
    decides blankness: an empty cell or white space is blank, but the quoted empty text ``''``
    is text and reaches option validation.

    The text of an option in :data:`_REAL_SCALAR_OPTIONS` reads a decimal comma. The function
    removes the surrounding white space and replaces every comma with a period. When the
    result is one number token of the spreadsheet literal grammar, the value is that number.
    Otherwise the value is the literal value of the original text, and the option check
    rejects it. Text that starts with ``[`` stays a literal matrix. The numeric sheets apply
    the same comma rule, and DesignOptRs applies it to these options too.

    ``physical_lower`` and ``physical_upper`` also accept a one-row or one-column numeric
    matrix, such as ``[-1 -2]`` or ``[0;0]``. The function stores it as a one-dimensional
    float vector, one entry per physical measure column, the vector form of the domain field.

    The literal parser reads every number as a float. The values inside ``sampling_options``
    therefore follow the batch-table cell rules, so a whole number such as ``5`` reaches the
    sampler as the integer ``5``. Plot-option values stay unchanged, because Matplotlib
    accepts floats.
    """
    required = ("description", "value")
    _require_headers(data, required, "Other Options")
    named_rows = [
        (_option_name(_cell_text(cells.get("description"))), row, cells)
        for row, cells in data.rows
        if _cell_text(cells.get("description")).strip()
    ]
    names = [name for name, _, _ in named_rows]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"workbook option names must be unique; repeated: {repeated}")
    output: dict[str, object] = {}
    for name, row, cells in named_rows:
        raw_value = row.get("value")
        if name == _PHYSICAL_FEASIBILITY_COLUMNS and not read_stored_samples:
            continue
        if _is_error_cell(cells.get("value")):
            raise ValueError(f"Other Options value of {name!r} is the Excel error {raw_value!r}")
        if name == _PHYSICAL_FEASIBILITY_COLUMNS:
            output[name] = _stored_physical_columns(raw_value, limits)
            continue
        if _is_empty(raw_value):
            continue
        number = (
            _number_token(raw_value.replace(",", "."))
            if name in _REAL_SCALAR_OPTIONS
            and isinstance(raw_value, str)
            and not raw_value.strip().startswith("[")
            else None
        )
        try:
            value = (
                number if number is not None else parse_spreadsheet_value(raw_value, limits=limits)
            )
        except ValueError as error:
            error.add_note(f"Other Options option {name!r}")
            raise
        if isinstance(value, np.ndarray) and value.size == 0:
            continue
        if name == "sampling_options":
            value = _table_value(value)
        if (
            name in {"physical_lower", "physical_upper"}
            and isinstance(value, np.ndarray)
            and value.ndim == 2
            and 1 in value.shape
        ):
            # A one-row or one-column literal holds one limit per physical measure column.
            value = value.astype(float).reshape(-1)
        output[name] = value
    return output


def _stored_physical_columns(value: object, limits: InputLimits) -> tuple[str, ...]:
    """Read the optional stored-sheet physical column names from one workbook cell.

    Parameters
    ----------
    value : object
        Raw ``physical_feasibility_columns`` cell value.
    limits : InputLimits
        Text, nesting, and element limits of literal parsing.

    Returns
    -------
    tuple of str
        Unique nonblank column names. A blank cell or ``[]`` gives no names. A quoted text
        gives one name. A cell with one row or one column, such as ``{'a','b'}`` or
        ``{'a';'b'}``, gives its names in order.

    Raises
    ------
    ValueError
        If the literal is malformed, holds a nontext or blank name, repeats a name, or is a
        cell with several rows and several columns. The message names the workbook row.
    """
    message = "physical_feasibility_columns must name columns of the Stored Samples sheet"
    if _is_empty(value):
        return ()
    try:
        parsed = parse_spreadsheet_value(value, limits=limits)
    except (TypeError, ValueError) as error:
        raise ValueError(message) from error
    if isinstance(parsed, str):
        names: tuple[object, ...] = (parsed,)
    elif isinstance(parsed, list) and all(isinstance(row, list) for row in parsed):
        rows = cast(list[list[object]], parsed)
        if len(rows) > 1 and any(len(row) != 1 for row in rows):
            raise ValueError(message)
        names = tuple(item for row in rows for item in row)
    elif isinstance(parsed, np.ndarray) and parsed.size == 0:
        return ()
    else:
        raise ValueError(message)
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(
        set(names)
    ) != len(names):
        raise ValueError(message)
    return cast(tuple[str, ...], names)


def _samples_from_rows(
    data: _WorksheetData,
    variables: tuple[DesignVariable, ...],
    quantities: tuple[QuantityOfInterest, ...],
    physical_columns: tuple[str, ...],
) -> XRaySampleData:
    """Read named numeric stored-design and response columns in record order.

    The worksheet must hold every variable, quantity, and requested physical column.
    Other columns are ignored. The function returns immutable aligned observations. Missing
    responses become NaN and raise the stored-data error; ``+Inf`` text explicitly marks
    rejection.
    """
    variable_names = tuple(item.name for item in variables)
    quantity_names = tuple(item.name for item in quantities)
    names = (*variable_names, *quantity_names, *physical_columns)
    headers = names
    if len(set(headers)) != len(headers):
        raise ValueError("Stored Samples design and measure column names must be distinct")
    _require_headers(data, headers, "Stored Samples")
    values = np.empty((len(data.rows), len(names)))
    for row_index, (row, _) in enumerate(data.rows):
        for column, (name, header) in enumerate(zip(names, headers, strict=True)):
            try:
                values[row_index, column] = _numeric_entry(row.get(header))
            except ValueError as error:
                raise ValueError(
                    f"Stored Samples row {row_index + 2}, column {name!r}: {error}"
                ) from error
    n_variables = len(variables)
    n_quantities = len(quantities)
    return XRaySampleData(
        values[:, :n_variables],
        values[:, n_variables : n_variables + n_quantities],
        values[:, n_variables + n_quantities :] if physical_columns else None,
        variable_names,
        quantity_names,
    )


def _numeric_entry(value: object) -> float:
    """Return a numeric workbook value as a float.

    The function returns NaN for absent or blank cells and for the text token ``nan``. It
    rejects Boolean values and numeric NaN cells. It accepts real numbers or one number token
    of the spreadsheet literal grammar, also with a decimal comma.

    Parameters
    ----------
    value : object
        Cell value.

    Returns
    -------
    float
        The number in ``[-inf, inf]``, or NaN when the cell is "not given": an absent or blank
        cell, white-space text, or the text token ``nan`` with an optional sign.

    Raises
    ------
    ValueError
        If the value is a Boolean, a date, or another nonnumeric value; a numeric cell that
        holds NaN; text that is not one number token after the comma replacement, such as
        ``1_000`` or ``0x10``; or a decimal that overflows to infinity, such as ``1e999``.

    Notes
    -----
    The function replaces commas with decimal points before the token check. The token is the
    number token of :func:`designoptpy.core.io.parse_spreadsheet_value`: an optional sign,
    ASCII digits with an optional decimal point, and an optional ``e``, ``E``, ``d``, or ``D``
    exponent, or ``inf``, ``infinity``, or ``nan`` in any ASCII letter case. DesignOptRs reads
    the same token, so one cell gives the same number in both readers. Callers interpret NaN
    according to the missing-value rule of each column. A numeric NaN cell fails instead,
    because only a formula cache or a crafted file can produce one.
    """
    if _is_empty(value):
        return np.nan
    if isinstance(value, bool):
        raise ValueError("numeric workbook entries cannot be logical values")
    if isinstance(value, Real):
        number = float(value)
        if np.isnan(number):
            raise ValueError("a numeric workbook cell cannot hold NaN; leave the cell blank")
        return number
    if isinstance(value, str):
        candidate = value.strip().replace(",", ".")
        token = _number_token(candidate)
        if token is None:
            raise ValueError(f"invalid numeric workbook entry {value!r}")
        if np.isinf(token) and candidate.lstrip("+-").lower() not in {"inf", "infinity"}:
            raise ValueError(f"numeric workbook entry {value!r} overflows the float64 range")
        return token
    raise ValueError(f"invalid numeric workbook entry {value!r}")


def _number_token(text: str) -> float | None:
    """Return the value of one number token of the spreadsheet literal grammar.

    Parameters
    ----------
    text : str
        Candidate text. Surrounding white space is ignored.

    Returns
    -------
    float or None
        The number, or None when the text is not one number token. The tokens are optionally
        signed decimals with ASCII digits and an optional ``e``, ``E``, ``d``, or ``D``
        exponent, and ``inf``, ``infinity``, and ``nan`` in any ASCII letter case.

    Notes
    -----
    The function uses :func:`designoptpy.core.io.parse_spreadsheet_value`, so the token rule
    stays one rule. Text that starts or ends with a bracket or a quote is never one token; the
    function returns None for it before parsing, so a malformed container cannot raise here.
    """
    candidate = text.strip()
    if not candidate or candidate[0] in "[{'\"" or candidate[-1] in "]}'\"":
        return None
    value = parse_spreadsheet_value(candidate)
    return value if isinstance(value, float) else None


def _is_empty(value: object) -> bool:
    """Return whether a workbook value is absent or blank text.

    Only None and strings containing no non-whitespace characters are empty.

    Returns
    -------
    bool
        True for None or a string containing only whitespace. False for every
        numeric value, including zero, and for other objects.

    Notes
    -----
    Numeric zero remains a supplied value rather than an absence signal.
    """
    return value is None or (isinstance(value, str) and not value.strip())


def _workbook_color(
    row: Mapping[str, object],
    cells: Mapping[str, object],
    theme_colors: tuple[str | None, ...],
    limits: InputLimits,
) -> tuple[float, float, float]:
    """Return a quantity violation color from workbook values or cell fills.

    The function prefers an explicit color value, then a packed background color, then the
    cell fill. It returns red when none is available.

    Parameters
    ----------
    row : Mapping[str, object]
        Normalized header to cell value.
    cells : Mapping[str, object]
        Normalized header to worksheet cell, for fill colors.
    theme_colors : tuple[str | None, ...]
        Workbook theme colors.
    limits : InputLimits
        Literal limits for explicit color text.

    Returns
    -------
    tuple[float, float, float]
        Red, green, and blue components, each in ``[0, 1]`` for valid input.

    Notes
    -----
    Explicit text loses its surrounding white space first. It then uses bounded literal
    parsing for a three-entry matrix, such as ``[1 0 0]``, or named and hexadecimal color
    conversion through Matplotlib. The text ``none`` in any ASCII letter case raises
    ``ValueError``, because it would draw nothing: Matplotlib converts it to black, so a request
    for no color would draw black markers. Fill conversion resolves indexed and theme colors
    when possible.

    Raises
    ------
    ValueError
        If the explicit text is a malformed literal, ``none``, or no color that Matplotlib
        accepts.
    """
    # The color helpers import Matplotlib, so the import waits until a workbook needs them.
    from designoptpy.core.plotting.colors import (
        convert_base10hexcode_to_rgb,
        convert_color_name_or_hexcode_to_rgb,
    )

    explicit = row.get("colorofpointswhereviolated")
    if not _is_empty(explicit):
        if isinstance(explicit, str):
            text = explicit.strip()
            parsed = parse_spreadsheet_value(text, limits=limits)

            if isinstance(parsed, np.ndarray) and parsed.size == 3:
                color = np.asarray(parsed, dtype=float).reshape(3)
            elif text.lower() == "none":
                # Matplotlib reads "none" as black; a violation color must draw something.
                raise ValueError("the color 'none' draws nothing; choose a visible color")
            else:
                color = convert_color_name_or_hexcode_to_rgb(text)[0]
        else:
            color = np.asarray(explicit, dtype=float).reshape(3)
        return cast(tuple[float, float, float], tuple(float(item) for item in color))
    background = row.get("colorofpointswhereviolatedbackground")
    if not _is_empty(background):
        color = convert_base10hexcode_to_rgb(int(_numeric_entry(background))).reshape(-1, 3)[0]
        return cast(tuple[float, float, float], tuple(float(item) for item in color))
    fill_color = _cell_fill_rgb(
        cells.get("colorofpointswhereviolated"),
        theme_colors,
    )
    # Without a resolved fill color, the red of bad designs.
    return _BAD_RGB if fill_color is None else fill_color


# Excel theme color indices 0-3 address the first four scheme entries in swapped pairs.
_EXCEL_THEME_SWAPS = {0: 1, 1: 0, 2: 3, 3: 2}


def _cell_fill_rgb(
    cell: object | None,
    theme_colors: tuple[str | None, ...],
) -> tuple[float, float, float] | None:
    """Return a cell fill as a red-green-blue (RGB) tuple when available.

    The function supports direct RGB, indexed palette, and theme fills of an OpenPyXL cell,
    and the background color of an OpenDocument cell. It returns ``None`` when the fill is
    absent or cannot be resolved.

    Parameters
    ----------
    cell : object or None
        Worksheet cell with an openpyxl ``fill``, an
        :class:`designoptpy.core.io.OpenDocumentCell`, or None.
    theme_colors : tuple[str | None, ...]
        Six-digit hexadecimal colors in theme scheme order, with None for an entry that
        has no valid color.

    Returns
    -------
    tuple[float, float, float] or None
        Fill color with components in [0, 1], or None.

    Notes
    -----
    The function resolves hexadecimal color data from the fill source. Theme colors also
    apply the stored Excel tint.

    The theme scheme lists its colors as dk1, lt1, dk2, lt2, accent1 to accent6, hlink, and
    folHlink (dark 1, light 1, and so on). Excel numbers the theme colors of a cell
    differently: 0 is lt1, 1 is dk1, 2 is lt2, and 3 is dk2. The lookup therefore swaps
    the indices 0 and 1, and 2 and 3. From index 4 on, both orders agree.
    """
    if cell is None:
        return None
    # The color helper imports Matplotlib, so the import waits until a workbook needs it.
    from designoptpy.core.plotting.colors import convert_color_name_or_hexcode_to_rgb

    if isinstance(cell, OpenDocumentCell):
        # The same conversion as an RGB fill of an OpenPyXL cell.
        if cell.fill_color is None:
            return None
        rgb = convert_color_name_or_hexcode_to_rgb(cell.fill_color)[0]
        return cast(tuple[float, float, float], tuple(float(item) for item in rgb))
    source = cast(Any, cell)
    fill = source.fill
    if fill is None or fill.fill_type is None:
        return None
    color = fill.fgColor
    if color.type == "rgb" and color.rgb:
        text = str(color.rgb)
        text = text[-6:]
        rgb = convert_color_name_or_hexcode_to_rgb(f"#{text}")[0]
        return cast(tuple[float, float, float], tuple(float(item) for item in rgb))
    if color.type == "indexed" and color.indexed is not None:
        try:
            from openpyxl.styles.colors import COLOR_INDEX

            text = str(COLOR_INDEX[int(color.indexed)])[-6:]
            rgb = convert_color_name_or_hexcode_to_rgb(f"#{text}")[0]
            return cast(tuple[float, float, float], tuple(float(item) for item in rgb))
        except (ImportError, IndexError, TypeError, ValueError):
            return None
    if color.type == "theme" and color.theme is not None:
        try:
            index = int(color.theme)
            # Excel theme indices 0-3 name lt1, dk1, lt2, dk2; the scheme lists dk1, lt1,
            # dk2, lt2. Swap each pair. Indices 4 and above follow the scheme order.
            theme_text = theme_colors[_EXCEL_THEME_SWAPS.get(index, index)] if index >= 0 else None
        except (IndexError, TypeError, ValueError):
            return None
        if theme_text is None:
            return None
        rgb = convert_color_name_or_hexcode_to_rgb(f"#{theme_text}")[0]
        tint = float(color.tint or 0.0)
        if tint:
            rgb = _apply_excel_tint(rgb, tint)
        return cast(tuple[float, float, float], tuple(float(item) for item in rgb))
    return None


def _theme_colors(
    raw_theme: object,
    *,
    maximum_bytes: int = 1024 * 1024,
) -> tuple[str | None, ...]:
    """Return theme colors from bounded workbook theme data.

    The function accepts text or bytes. It returns an empty tuple for absent, unsupported,
    malformed, or missing color schemes. It rejects themes above ``maximum_bytes``.

    Parameters
    ----------
    raw_theme : object
        Theme Extensible Markup Language (XML) as text or bytes; other values give no colors.
    maximum_bytes : int, default=1048576
        Largest accepted theme size in bytes.

    Returns
    -------
    tuple[str | None, ...]
        One entry per scheme color, in scheme order: a six-digit hexadecimal color, or None
        when the entry has no valid color.

    Raises
    ------
    ValueError
        If the theme exceeds ``maximum_bytes``.
    ImportError
        If ``defusedxml`` is not installed.

    Notes
    -----
    The function parses XML with the defensive parser. A cell addresses a theme color by its
    position, so an entry without a valid color keeps its place as None. Skipping it would
    shift every later color to a wrong index.
    """
    if raw_theme is None:
        return ()
    if isinstance(raw_theme, str):
        source = raw_theme.encode()
    elif isinstance(raw_theme, bytes):
        source = raw_theme
    else:
        return ()
    if len(source) > maximum_bytes:
        raise ValueError(
            f"workbook theme is {len(source):,} bytes; the configured limit is {maximum_bytes:,}"
        )
    try:
        from defusedxml import ElementTree
        from defusedxml.common import DefusedXmlException
    except ImportError as error:
        raise ImportError(
            "Box X-Ray workbook theme parsing requires: pip install 'designoptpy-core[io]'"
        ) from error
    try:
        root = ElementTree.fromstring(source)
    except (ElementTree.ParseError, DefusedXmlException):
        return ()
    namespace = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    scheme = root.find(".//a:clrScheme", namespace)
    if scheme is None:
        return ()
    output: list[str | None] = []
    for entry in scheme:
        color = next(iter(entry), None)
        value = None if color is None else color.attrib.get("lastClr", color.attrib.get("val"))
        valid = value is not None and re.fullmatch(r"[0-9A-Fa-f]{6}", value) is not None
        output.append(value if valid else None)
    return tuple(output)


def _apply_excel_tint(rgb: FloatArray, tint: float) -> FloatArray:
    """Return one tinted red-green-blue (RGB) color.

    The function adjusts only luminance, using Excel's hue-luminance-saturation (HLS)
    convention.

    Parameters
    ----------
    rgb : FloatArray, shape (3,)
        Red, green, and blue components in ``[0, 1]``.
    tint : float
        Excel tint in ``[-1, 1]``: -1 gives black, 0 no change, and 1 white.

    Returns
    -------
    FloatArray, shape (3,)
        Tinted color components in ``[0, 1]``.

    Notes
    -----
    Negative tint scales luminance toward black. Nonnegative tint blends luminance toward
    white. The function converts the adjusted HLS value back to RGB.
    """

    red, green, blue = (float(item) for item in rgb)
    hue, luminance, saturation = rgb_to_hls(red, green, blue)
    luminance = luminance * (1.0 + tint) if tint < 0 else luminance * (1.0 - tint) + tint
    return np.asarray(hls_to_rgb(hue, luminance, saturation), dtype=float)
