"""Read and validate Box X-Ray workbooks and color themes.

Parse the five required worksheets into domain records and a runtime session.

Notes
-----
Bound archive, worksheet, text, and literal work before model updates. Defensive
parsers read workbook metadata and theme definitions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from colorsys import hls_to_rgb, rgb_to_hls
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, cast

# Import only parser exceptions and handlers here.
# Use defusedxml.sax for Simple API for XML (SAX) parsing.
from xml.sax import SAXParseException  # nosec B406
from xml.sax.handler import ContentHandler  # nosec B406
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np

from designopt.core.input_limits import InputLimits
from designopt.core.io import (
    WorksheetXMLInfo,
    iter_bounded_worksheet_rows,
    parse_spreadsheet_value,
    preflight_workbook_worksheets,
    validate_archive_members,
)
from designopt.core.plotting.colors import (
    convert_base10hexcode_to_rgb,
    convert_color_name_or_hexcode_to_rgb,
)

from ._xray_domain import (
    XRayDomain,
    _optional_text,
    _text,
)
from ._xray_runtime import XRaySession
from ._xray_types import (
    DesignParameter,
    DesignVariable,
    Evaluator,
    QuantityOfInterest,
    XRayResourceLimits,
)
from .models import Box, FloatArray


def parse_xray_workbook(
    filename: str | Path,
    domain_configuration: XRayDomain | None = None,
    gui_runtime_state: XRaySession | None = None,
    *,
    evaluator: Evaluator | None = None,
) -> tuple[XRayDomain, XRaySession]:
    """Read a Box X-Ray five-sheet .xlsx workbook.

    Return the validated domain and runtime session. Update supplied objects only after
    the complete workbook validates.
    Support explicit color text, packed Excel colors, and cell fills. The optional io
    dependencies provide the reader; Excel automation is unnecessary.

    Parameters
    ----------
    filename : str | Path
        Path to the workbook described in Notes. Append ``.xlsx`` when the path has no suffix.
        Numeric formula cells require usable results cached when the workbook was saved.
    domain_configuration : XRayDomain | None
        Existing domain to update after the complete workbook validates.
    gui_runtime_state : XRaySession | None
        Existing graphical user interface (GUI) runtime session to reset after successful
        parsing.
    evaluator : Evaluator | None
        Optional evaluator override that accepts one design per row.

    Returns
    -------
    tuple[XRayDomain, XRaySession]
        Validated domain and its reset or newly created runtime session.

    Notes
    -----
    Read the required sheets, construct a temporary XRayDomain, and validate its complete
    configuration.
    Retain supplied object identities while replacing validated fields. Reset
    model-dependent runtime state and preserve its save directory.
    If no evaluator override is supplied, retain the existing evaluator when an existing
    domain is given.

    Workbook schema
        Require these five sheet names exactly. The first row contains column headers.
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

        Header matching ignores capitalization, spaces, and punctuation. It retains only
        lowercase ASCII letters and digits. Normalized headers must be unique.
        Ignore fully blank rows and retain the order of other rows. Variable rows define
        design columns. Parameter rows define the constant parameter vector. Quantity rows
        define performance columns. At least one variable is required. The remaining sheets
        can contain only headers.

        Variable and quantity names are required. Parameter names and finite values are
        required for populated parameter rows. Blank display names use the corresponding name.
        Blank descriptions, units, and violation text become empty text. Bounds use the same
        units as the corresponding design coordinate or raw performance measure.
        Accept literal numbers and numeric text with comma decimal separators.

        Design-space bounds must be finite and ordered. A blank solution lower or upper bound
        selects the corresponding one-quarter or three-quarter point of the design interval.
        Supplied solution bounds must remain inside that interval. A blank quantity lower or
        upper bound removes that side of its inclusive requirement by using infinity.
        Imported quantities are active. These infinite limits leave the other side unchanged.

        Desired plot rows name two distinct variables. The first name selects the horizontal
        axis; the second selects the vertical axis. Retain row order and orientation.
        Reversed pairs remain distinct. With no pair rows, select every two-variable combination.

        Option descriptions use XRayDomain field names or accepted CamelCase option names.
        Nonempty values use bounded literal parsing. A blank value selects that field's domain
        default. Ignore rows with blank descriptions. Reject repeated normalized option names.
        Omitted options use new-domain defaults or retain supplied-domain configuration.

        Quantity colors prefer explicit color text or a three-component red-green-blue (RGB)
        value in ``Color of points where violated``. Next, use the optional
        ``Color of points where violated background`` packed Excel color column.
        Otherwise, resolve the color cell's fill, including its theme and tint. Use red when
        no color is available. RGB components must lie in [0, 1].

    Examples
    --------
    The source checkout includes a complete development workbook at
    ``PythonPort/examples/application_examples/data/XRayInputCarCrash.xlsx``.
    Its five worksheets illustrate this schema. Development workbooks are excluded from
    installable package archives.
    """

    if domain_configuration is not None and not isinstance(domain_configuration, XRayDomain):
        raise TypeError("domain_configuration must be XRayDomain or None")
    if gui_runtime_state is not None and not isinstance(gui_runtime_state, XRaySession):
        raise TypeError("gui_runtime_state must be XRaySession or None")
    resource_limits = (
        XRayResourceLimits()
        if domain_configuration is None
        else domain_configuration.resource_limits
    )
    path = _xlsx_path(filename, resource_limits)
    sheets = _read_workbook(path, resource_limits)
    variables = _variables_from_rows(sheets["Design Variables"])
    parameters = _parameters_from_rows(sheets["Constant Parameters"])
    quantities = _quantities_from_rows(
        sheets["Quantities of Interest"],
        resource_limits,
    )
    raw_pairs = _pairs_from_rows(sheets["Desired Plots"])
    options = _options_from_rows(sheets["Other Options"], resource_limits)

    from dataclasses import fields

    from ._xray_domain import _option_name

    values = (
        {}
        if domain_configuration is None
        else {
            item.name: getattr(domain_configuration, item.name)
            for item in fields(domain_configuration)
            if item.init
        }
    )
    values.update({_option_name(name): value for name, value in options.items()})
    values.update(
        variables=variables,
        quantities_of_interest=quantities,
        parameters=parameters,
        desired_pairs=raw_pairs,
        resource_limits=resource_limits,
    )
    if evaluator is not None or domain_configuration is None:
        values["evaluator"] = evaluator
    parsed = XRayDomain(**values)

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


def _xlsx_path(filename: str | Path, limits: XRayResourceLimits) -> Path:
    """Return a validated absolute workbook path.

    Append .xlsx when no suffix is supplied. Reject other suffixes, missing files,
    oversized files, or invalid archives.

    Notes
    -----
    File size and archive checks run before the workbook reader allocates worksheet data.
    """
    if not isinstance(filename, (str, Path)):
        raise TypeError("filename must be a path or string")
    path = Path(filename)
    if path.suffix == "":
        path = path.with_suffix(".xlsx")
    elif path.suffix.casefold() != ".xlsx":
        raise ValueError("Box X-Ray input must be an .xlsx workbook")
    if not path.is_file():
        raise FileNotFoundError(path)
    resolved = path.resolve()
    size = resolved.stat().st_size
    if size > limits.maximum_workbook_bytes:
        raise ValueError(
            f"Box X-Ray workbook is {size:,} bytes; the configured limit is "
            f"{limits.maximum_workbook_bytes:,} bytes"
        )
    _validate_xlsx_archive(resolved, limits)
    return resolved


def _validate_xlsx_archive(path: Path, limits: XRayResourceLimits) -> None:
    """Validate the workbook archive before opening worksheets.

    Reject malformed, encrypted, or oversized .xlsx containers through the archive checks.

    Notes
    -----
    Read member metadata and apply the shared archive policy. Convert malformed ZIP
    containers to a workbook-specific ValueError.
    """
    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
            _validate_xlsx_members(archive, members, limits)
    except BadZipFile as error:
        raise ValueError("Box X-Ray input is not a valid XLSX ZIP container") from error


def _validate_xlsx_members(
    archive: ZipFile,
    members: Sequence[ZipInfo],
    limits: XRayResourceLimits,
) -> None:
    """Validate workbook archive members and worksheet declarations.

    Apply member limits, theme byte limits, and declared worksheet count limits.

    Parameters
    ----------
    archive : zipfile.ZipFile
        Open XLSX container.
    members : sequence of zipfile.ZipInfo
        ZIP-member metadata returned by :meth:`ZipFile.infolist`.
    limits : XRayResourceLimits
        Workbook and worksheet resource policy.

    Notes
    -----
    Inspect archive metadata before the workbook reader runs. Shared checks bound expanded
    sizes and compression ratios; streaming metadata counts declared sheets.
    """
    validate_archive_members(members, limits)
    theme_members = [
        member for member in members if re.fullmatch(r"xl/theme/[^/]+\.xml", member.filename)
    ]
    for member in theme_members:
        if member.file_size > limits.maximum_theme_bytes:
            raise ValueError(
                f"workbook theme {member.filename!r} declares {member.file_size:,} bytes; "
                f"the configured limit is {limits.maximum_theme_bytes:,}"
            )
    workbook_members = [member for member in members if member.filename == "xl/workbook.xml"]
    if workbook_members:
        _validate_workbook_sheet_count(archive, workbook_members[0], limits)
    worksheet_members = [
        member for member in members if re.fullmatch(r"xl/worksheets/[^/]+\.xml", member.filename)
    ]
    if len(worksheet_members) > limits.maximum_sheets:
        raise ValueError(
            f"Box X-Ray workbook contains {len(worksheet_members):,} worksheets; "
            f"the configured limit is {limits.maximum_sheets:,}"
        )


def _validate_workbook_sheet_count(
    archive: ZipFile,
    member: ZipInfo,
    limits: XRayResourceLimits,
) -> None:
    """Count declared workbook sheets without building a document tree.

    Reject a sheet count above the configured limit or malformed workbook metadata.
    Require the defensive parser dependency.
    A namespace prefix identifies the XML vocabulary attached to an element name.
    The sheet counter compares the element's local name after removing that prefix.

    Notes
    -----
    A Simple API for XML (SAX) handler counts sheet elements from streamed Extensible
    Markup Language (XML).
    Ignore namespace prefixes when matching element names and forbid document type
    definitions during parsing.
    """
    try:
        from defusedxml import sax as defensive_sax
        from defusedxml.common import DefusedXmlException
    except ImportError as error:
        raise ImportError(
            "Box X-Ray workbook parsing requires: pip install 'designopt-core[io]'"
        ) from error

    class _SheetLimitError(ValueError):
        """Report a workbook sheet count above the configured limit.

        Raise this ValueError subtype from the streaming sheet counter.

        Notes
        -----
        A distinct subtype preserves the limit error instead of converting it to a
        malformed-document error.
        """

    class _SheetCountHandler(ContentHandler):
        """Count workbook sheet elements as the parser streams them.

        Retain only a scalar count and reject values above the enclosing resource limit.

        Notes
        -----
        A Simple API for XML (SAX) handler observes each Extensible Markup Language (XML)
        start element without retaining a document tree.
        """

        def __init__(self) -> None:
            """Initialize a sheet parser handler with a zero count.

            Initialize the parent handler before setting the count.

            Notes
            -----
            Only the count is retained; sheet elements need no in-memory document tree.
            """
            super().__init__()
            self.count = 0

        def startElement(self, name: str, attributes: object) -> None:  # noqa: N802
            """Count a workbook sheet start element and enforce the limit.

            Ignore attributes and non-sheet elements. Raise the sheet-limit error when the count
            exceeds policy.

            Parameters
            ----------
            name : str
                Qualified element name supplied by the streaming parser.
            attributes : object
                Parser attribute collection for the element. Workbook sheet
                counting does not inspect attributes.

            Notes
            -----
            Match the local element name after removing the XML prefix before a colon. Count each
            streamed
            declaration independently.
            """
            del attributes
            if name.rsplit(":", maxsplit=1)[-1] != "sheet":
                return
            self.count += 1
            if self.count > limits.maximum_sheets:
                raise _SheetLimitError(
                    f"Box X-Ray workbook declares more than {limits.maximum_sheets:,} worksheets"
                )

    try:
        with archive.open(member) as stream:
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

    Keep header names, value and cell pairs, and the resolved theme color sequence.

    Notes
    -----
    The read-only wrapper lets row parsers read values and fill styles from the same row
    without reopening the workbook.
    """

    headers: frozenset[str]
    rows: tuple[_WorkbookRow, ...]
    theme_colors: tuple[str, ...] = ()


def _read_workbook(
    path: Path,
    limits: XRayResourceLimits,
    *,
    workbook_loader: Callable[..., Any] | None = None,
) -> dict[str, _WorksheetData]:
    """Read all required worksheets and their theme colors.

    Require every required sheet and return normalized worksheet data keyed by sheet name.
    The reader uses numeric formula results previously saved by Excel and does not recalculate
    formulas. These stored results form a formula cache.

    Parameters
    ----------
    path : pathlib.Path
        Validated workbook path whose archive admission checks have already passed.
    limits : XRayResourceLimits
        Worksheet, archive, text, and theme resource limits.
    workbook_loader : callable or None
        Optional reader factory called with the path, ``read_only=True``, and ``data_only=True``.
        Return a reader with ``sheetnames``, named sheet access, and ``close()``.
        Omission uses the optional OpenPyXL dependency. The operation owns the returned reader.

    Returns
    -------
    dict[str, _WorksheetData]
        Normalized worksheet values and cell styles, indexed by required worksheet name.

    Raises
    ------
    ImportError
        If no loader is supplied and the optional workbook reader dependency is unavailable.
    ValueError
        If required worksheets are missing or workbook content exceeds the resource limits.

    Notes
    -----
    Check worksheet dimensions before reading data, open the workbook read-only, and use cached
    formula values. Always close the reader after successful extraction or a parsing failure.
    Supplying the factory controls reader ownership without changing process-wide module state.
    """
    if workbook_loader is None:
        try:
            from openpyxl import load_workbook
        except ImportError as error:
            raise ImportError(
                "Box X-Ray workbook parsing requires: pip install 'designopt-core[io]'"
            ) from error
        workbook_loader = load_workbook
    info = {
        item.title: item for item in preflight_workbook_worksheets(path, _reader_limits(limits))
    }
    workbook = workbook_loader(path, read_only=True, data_only=True)
    try:
        missing = [name for name in _SHEET_NAMES if name not in workbook.sheetnames]
        if missing:
            raise ValueError(f"Box X-Ray workbook is missing sheets: {', '.join(missing)}")
        theme_colors = _theme_colors(
            getattr(workbook, "loaded_theme", None),
            maximum_bytes=limits.maximum_theme_bytes,
        )
        return {
            name: _worksheet_rows(workbook[name], theme_colors, limits, info=info.get(name))
            for name in _SHEET_NAMES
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


def _reader_limits(limits: XRayResourceLimits) -> InputLimits:
    """Translate X-Ray workbook limits into shared reader limits.

    Return matching file, archive, worksheet, and cell text bounds.

    Parameters
    ----------
    limits : XRayResourceLimits
        Validated X-Ray file/archive, actual worksheet and text limits.

    Returns
    -------
    InputLimits
        Matching scoped reader limits without relaxing any X-Ray bound.

    Notes
    -----
    Copy relevant limits directly, so the shared reader cannot admit work beyond the X-Ray
    policy.
    """
    return InputLimits(
        maximum_file_bytes=limits.maximum_workbook_bytes,
        maximum_rows=limits.maximum_worksheet_rows,
        maximum_columns=limits.maximum_worksheet_columns,
        maximum_cells=limits.maximum_worksheet_cells,
        maximum_string_length=limits.maximum_string_length,
        maximum_archive_members=limits.maximum_archive_members,
        maximum_archive_expanded_bytes=limits.maximum_archive_expanded_bytes,
        maximum_archive_compression_ratio=limits.maximum_archive_compression_ratio,
    )


def _worksheet_rows(
    worksheet: object,
    theme_colors: tuple[str, ...] = (),
    limits: XRayResourceLimits | None = None,
    *,
    info: WorksheetXMLInfo | None = None,
) -> _WorksheetData:
    """Return normalized worksheet headers, nonempty rows, and cell metadata.

    Use bounded row iteration and require unique normalized nonempty headers. Reject
    numeric formula cells without usable cached results.

    Notes
    -----
    The first row defines field names. Later rows pair values with their original cells,
    preserving fill metadata.
    Skip rows whose named values are all empty. Theme colors accompany the result for
    later fill resolution.
    """
    sheet = cast(Any, worksheet)
    resource_limits = XRayResourceLimits() if limits is None else limits
    rows = cast(
        list[tuple[Any, ...]],
        list(
            iter_bounded_worksheet_rows(
                sheet, limits=_reader_limits(resource_limits), values_only=False, info=info
            )
        ),
    )
    if not rows:
        return _WorksheetData(frozenset(), (), theme_colors)
    headers = [_canonical_header(cell.value) for cell in rows[0]]
    named_headers = [header for header in headers if header]
    if len(set(named_headers)) != len(named_headers):
        raise ValueError("worksheet canonical headers must be unique")
    output: list[_WorkbookRow] = []
    for cells in rows[1:]:
        if info is not None:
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


def _canonical_header(value: object) -> str:
    """Return a lowercase letters-and-digits worksheet field name.

    Convert the cell to text, then remove every other character.

    Notes
    -----
    Normalized names match workbook columns regardless of spaces, punctuation, or
    capitalization.
    """
    return re.sub(r"[^a-z0-9]", "", _text(value).casefold())


def _require_headers(
    data: _WorksheetData,
    required: Sequence[str],
    sheet: str,
) -> None:
    """Reject a worksheet missing required normalized columns.

    Use sheet to identify the rejected worksheet in the error.

    Notes
    -----
    Compare each required name with the retained header set before parsing records.
    """
    missing = [name for name in required if name not in data.headers]
    if missing:
        raise ValueError(f"{sheet} sheet is missing columns: {', '.join(missing)}")


def _variables_from_rows(
    data: _WorksheetData,
) -> tuple[DesignVariable, ...]:
    """Build design variable records from worksheet rows.

    Require names, outer bounds, and all required columns. Require at least one variable.
    When a solution bound is absent, use the corresponding endpoint of the central half of
    the design interval.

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
    Interpolate the endpoints at one-quarter and three-quarters of the interval.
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
    for index, (row, _) in enumerate(data.rows, start=2):
        name = _text(row.get("variablename"))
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
                _optional_text(row.get("displayname")),
                _text(row.get("description")),
                _text(row.get("unit")),
            )
        )
    if not output:
        raise ValueError("Design Variables sheet must define at least one variable")
    return tuple(output)


def _parameters_from_rows(
    data: _WorksheetData,
) -> tuple[DesignParameter, ...]:
    """Build constant parameter records from worksheet rows.

    Require parameter columns and preserve workbook row order. An empty worksheet yields
    an empty parameter tuple.

    Notes
    -----
    Convert numeric entries and display metadata before record construction checks each
    required name and finite value.
    """
    required = ("variablename", "displayname", "description", "unit", "value")
    _require_headers(data, required, "Constant Parameters")
    return tuple(
        DesignParameter(
            _text(row.get("variablename")),
            _numeric_entry(row.get("value")),
            _optional_text(row.get("displayname")),
            _text(row.get("description")),
            _text(row.get("unit")),
        )
        for row, _ in data.rows
    )


def _quantities_from_rows(
    data: _WorksheetData,
    limits: XRayResourceLimits | None = None,
) -> tuple[QuantityOfInterest, ...]:
    """Build quantity of interest records from worksheet rows.

    Require names and quantity columns. Missing lower and upper limits become negative and
    positive infinity. Mark each imported quantity active.

    Notes
    -----
    Read violation colors using explicit values or cell styles. QuantityOfInterest
    construction validates limit order and color components.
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
        name = _text(row.get("variablename"))
        if not name:
            raise ValueError(f"quantity of interest in workbook row {index} requires a name")
        lower = _numeric_entry(row.get("criticallowervalue"))
        upper = _numeric_entry(row.get("criticaluppervalue"))
        lower = -np.inf if np.isnan(lower) else lower
        upper = np.inf if np.isnan(upper) else upper
        color = _workbook_color(row, cells, data.theme_colors, limits)
        output.append(
            QuantityOfInterest(
                name,
                lower,
                upper,
                True,
                _optional_text(row.get("displayname")),
                _text(row.get("description")),
                _text(row.get("unit")),
                color,
                _text(row.get("textwhenviolated")),
            )
        )
    return tuple(output)


def _pairs_from_rows(
    data: _WorksheetData,
) -> tuple[tuple[str, str], ...]:
    """Return named projection pairs from the desired plots worksheet.

    Require horizontal and vertical variable columns. Preserve row order and pair
    orientation.

    Notes
    -----
    Convert cell values to text. Domain construction later resolves those names to
    validated zero-based variable indices.
    """
    required = ("designvariablexaxis", "designvariableyaxis")
    _require_headers(data, required, "Desired Plots")
    return tuple(
        (_text(row.get("designvariablexaxis")), _text(row.get("designvariableyaxis")))
        for row, _ in data.rows
    )


def _options_from_rows(
    data: _WorksheetData,
    limits: XRayResourceLimits | None = None,
) -> dict[str, object]:
    """Read workbook options with bounded literal parsing and domain defaults.

    Require description and value columns. Ignore rows without descriptions and reject
    duplicate normalized option names.
    A literal is text representing a stored value, such as a number, list, or dictionary.
    Literal parsing reads that value without executing arbitrary Python expressions.

    Notes
    -----
    Parse nonempty values under text, nesting, and element limits. Empty values use the
    corresponding XRayDomain field default or default factory.
    Return original option names for later canonicalization and domain validation.
    """
    required = ("description", "value")
    _require_headers(data, required, "Other Options")
    resource_limits = XRayResourceLimits() if limits is None else limits
    from ._xray_domain import _option_name

    names = [
        _option_name(_text(row.get("description")))
        for row, _ in data.rows
        if _text(row.get("description"))
    ]
    if len(set(names)) != len(names):
        raise ValueError("workbook canonical option names must be unique")
    output: dict[str, object] = {}
    from dataclasses import MISSING, fields

    defaults = {item.name: item for item in fields(XRayDomain) if item.init}
    for row, _ in data.rows:
        description = _text(row.get("description"))
        if not description:
            continue
        raw_value = row.get("value")
        value = (
            None
            if _is_empty(raw_value)
            else parse_spreadsheet_value(
                raw_value,
                maximum_text_length=resource_limits.maximum_string_length,
                maximum_nesting_depth=resource_limits.maximum_literal_depth,
                maximum_elements=resource_limits.maximum_literal_elements,
            )
        )
        if _is_empty(value) or (isinstance(value, np.ndarray) and value.size == 0):
            item = defaults[_option_name(description)]
            if item.default is not MISSING:
                value = item.default
            elif item.default_factory is not MISSING:
                value = item.default_factory()
            else:
                raise ValueError(f"optional workbook option {description!r} has no default")
        output[description] = value
    return output


def _numeric_entry(value: object) -> float:
    """Return a numeric workbook value as a float.

    Return NaN for absent or blank cells. Reject Boolean values. Accept real numbers or
    numeric text with comma decimal separators.

    Notes
    -----
    Replace commas with decimal points before text conversion. Callers interpret NaN
    according to each column's missing-value input and result rules.
    """
    if _is_empty(value):
        return np.nan
    if isinstance(value, bool):
        raise ValueError("numeric workbook entries cannot be logical values")
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().replace(",", "."))
        except ValueError as error:
            raise ValueError(f"invalid numeric workbook entry {value!r}") from error
    raise ValueError(f"invalid numeric workbook entry {value!r}")


def _is_empty(value: object) -> bool:
    """Return whether a workbook value is absent or blank text.

    Only None and strings containing no non-whitespace characters are empty.

    Notes
    -----
    Numeric zero remains a supplied value rather than an absence signal.
    """
    return value is None or (isinstance(value, str) and not value.strip())


def _workbook_color(
    row: Mapping[str, object],
    cells: Mapping[str, object],
    theme_colors: tuple[str, ...],
    limits: XRayResourceLimits | None = None,
) -> tuple[float, float, float]:
    """Return a quantity violation color from workbook values or cell fills.

    Prefer an explicit color value, then a packed background color, then the cell fill.
    Use red when none is available.

    Notes
    -----
    Explicit text uses bounded literal parsing or named and hexadecimal color conversion.
    Fill conversion resolves indexed and theme colors when possible.
    """
    explicit = row.get("colorofpointswhereviolated")
    if not _is_empty(explicit):
        if isinstance(explicit, str):
            resource_limits = XRayResourceLimits() if limits is None else limits
            parsed = parse_spreadsheet_value(
                explicit,
                maximum_text_length=resource_limits.maximum_string_length,
                maximum_nesting_depth=resource_limits.maximum_literal_depth,
                maximum_elements=resource_limits.maximum_literal_elements,
            )
            if isinstance(parsed, np.ndarray) and parsed.size == 3:
                color = np.asarray(parsed, dtype=float).reshape(3)
            else:
                color = convert_color_name_or_hexcode_to_rgb(explicit)[0]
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
    return (1.0, 0.0, 0.0) if fill_color is None else fill_color


def _cell_fill_rgb(
    cell: object | None,
    theme_colors: tuple[str, ...],
) -> tuple[float, float, float] | None:
    """Return a cell fill as a red-green-blue (RGB) tuple when available.

    Support direct RGB, indexed palette, and theme fills. Return None when the fill is
    absent or cannot be resolved.

    Notes
    -----
    Resolve hexadecimal color data from the fill source. Theme colors also apply the
    stored Excel tint.
    """
    if cell is None:
        return None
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
            text = theme_colors[int(color.theme)]
        except (IndexError, TypeError, ValueError):
            return None
        rgb = convert_color_name_or_hexcode_to_rgb(f"#{text}")[0]
        tint = float(color.tint or 0.0)
        if tint:
            rgb = _apply_excel_tint(rgb, tint)
        return cast(tuple[float, float, float], tuple(float(item) for item in rgb))
    return None


def _theme_colors(
    raw_theme: object,
    *,
    maximum_bytes: int = 1024 * 1024,
) -> tuple[str, ...]:
    """Return theme colors from bounded workbook theme data.

    Accept text or bytes. Return an empty tuple for absent, unsupported, malformed, or
    missing color schemes. Reject themes above maximum_bytes.

    Notes
    -----
    Parse Extensible Markup Language (XML) with the defensive parser. Read valid six-digit
    hexadecimal color entries in scheme order.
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
            "Box X-Ray workbook theme parsing requires: pip install 'designopt-core[io]'"
        ) from error
    try:
        root = ElementTree.fromstring(source)
    except (ElementTree.ParseError, DefusedXmlException):
        return ()
    namespace = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    scheme = root.find(".//a:clrScheme", namespace)
    if scheme is None:
        return ()
    output: list[str] = []
    for entry in scheme:
        color = next(iter(entry), None)
        if color is None:
            continue
        value = color.attrib.get("lastClr", color.attrib.get("val"))
        if value is not None and re.fullmatch(r"[0-9A-Fa-f]{6}", value):
            output.append(value)
    return tuple(output)


def _apply_excel_tint(rgb: FloatArray, tint: float) -> FloatArray:
    """Return one tinted red-green-blue (RGB) color.

    Adjust only luminance using Excel's hue-luminance-saturation (HLS) convention.

    Notes
    -----
    Negative tint scales luminance toward black. Nonnegative tint blends luminance toward
    white. Convert the adjusted HLS value back to RGB.
    """

    red, green, blue = (float(item) for item in rgb)
    hue, luminance, saturation = rgb_to_hls(red, green, blue)
    luminance = luminance * (1.0 + tint) if tint < 0 else luminance * (1.0 - tint) + tint
    return np.asarray(hls_to_rgb(hue, luminance, saturation), dtype=float)
