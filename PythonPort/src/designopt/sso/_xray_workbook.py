"""Defensive workbook input and theme parsing for Box X-Ray.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from colorsys import hls_to_rgb, rgb_to_hls
from dataclasses import dataclass
from itertools import islice
from numbers import Real
from pathlib import Path
from typing import Any, cast

# Only SAX exception and handler APIs are imported; parsing uses defusedxml.sax.
from xml.sax import SAXParseException  # nosec B406
from xml.sax.handler import ContentHandler  # nosec B406
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np

from designopt.core.io import parse_spreadsheet_value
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
from .models import FloatArray


def parse_xray_workbook(
    filename: str | Path,
    domain_configuration: XRayDomain | None = None,
    gui_runtime_state: XRaySession | None = None,
    *,
    evaluator: Evaluator | None = None,
) -> tuple[XRayDomain, XRaySession]:
    """Parse the Box X-Ray five-sheet ``.xlsx`` workbook.

    The ``io`` optional dependency supplies the workbook reader. Explicit
    color text, packed Excel colors, and direct RGB cell fills are supported;
    no Excel installation or Windows COM automation is required.  Existing
    domain and runtime objects retain identity and are updated only after the
    complete workbook validates successfully.

    Parameters
    ----------
    filename : str | Path
        Input or output path.
    domain_configuration : XRayDomain | None
        Structured domain configuration consumed by ``parse_xray_workbook``.
    gui_runtime_state : XRaySession | None
        Structured gui runtime state consumed by ``parse_xray_workbook``.
    evaluator : Evaluator | None
        Evaluator or callable following the sample-major evaluation contract.

    Returns
    -------
    tuple[XRayDomain, XRaySession]
        X-Ray domain reconstructed from the workbook configuration.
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
    """Validate and normalize an Excel workbook path."""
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
    """Reject malformed, encrypted, or oversized XLSX containers before OpenPyXL."""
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
    """Validate ZIP metadata and bounded worksheet dimensions.

    Parameters
    ----------
    archive : zipfile.ZipFile
        Open XLSX container.
    members : sequence of zipfile.ZipInfo
        ZIP-member metadata returned by :meth:`ZipFile.infolist`.
    limits : XRayResourceLimits
        Workbook and worksheet resource policy.
    """
    if len(members) > limits.maximum_archive_members:
        raise ValueError(
            f"Box X-Ray workbook contains {len(members):,} archive members; the "
            f"configured limit is {limits.maximum_archive_members:,}"
        )
    names = [member.filename for member in members]
    if len(names) != len(set(names)):
        raise ValueError("Box X-Ray workbook contains duplicate archive members")
    if any(member.flag_bits & 0x1 for member in members):
        raise ValueError("encrypted XLSX members are not supported")
    expanded = sum(member.file_size for member in members)
    if expanded > limits.maximum_archive_expanded_bytes:
        raise ValueError(
            f"Box X-Ray workbook declares {expanded:,} expanded bytes; the configured "
            f"limit is {limits.maximum_archive_expanded_bytes:,}"
        )
    for member in members:
        if member.file_size == 0:
            continue
        ratio = np.inf if member.compress_size == 0 else member.file_size / member.compress_size
        if ratio > limits.maximum_archive_compression_ratio:
            raise ValueError(
                f"Box X-Ray workbook member {member.filename!r} declares compression "
                f"ratio {ratio:.1f}; the configured limit is "
                f"{limits.maximum_archive_compression_ratio:.1f}"
            )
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
    for member in worksheet_members:
        _validate_worksheet_xml_dimension(archive, member, limits)


def _validate_workbook_sheet_count(
    archive: ZipFile,
    member: ZipInfo,
    limits: XRayResourceLimits,
) -> None:
    """Stream workbook metadata and bound declared sheets before OpenPyXL."""
    try:
        from defusedxml import sax as defensive_sax
        from defusedxml.common import DefusedXmlException
    except ImportError as error:
        raise ImportError(
            "Box X-Ray workbook parsing requires: pip install 'designopt[io]'"
        ) from error

    class _SheetLimitError(ValueError):
        """Signal that workbook sheet declarations exceed policy."""

    class _SheetCountHandler(ContentHandler):
        """Count workbook sheet declarations without retaining an XML tree."""

        def __init__(self) -> None:
            """Initialize an empty sheet count."""
            super().__init__()
            self.count = 0

        def startElement(self, name: str, attributes: object) -> None:  # noqa: N802
            """Count one unprefixed or namespace-prefixed sheet element.

            Parameters
            ----------
            name : str
                Qualified XML element name supplied by the SAX parser.
            attributes : object
                SAX attribute collection for the element. Workbook sheet
                counting does not inspect attributes.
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


def _validate_worksheet_xml_dimension(
    archive: ZipFile,
    member: ZipInfo,
    limits: XRayResourceLimits,
) -> None:
    """Preflight the early OOXML worksheet dimension without full materialization."""
    inspection_limit = min(limits.maximum_theme_bytes, 2 * 1024 * 1024)
    with archive.open(member) as stream:
        prefix = stream.read(inspection_limit + 1)
    dimension = re.search(rb"<dimension\b[^>]*\bref=[\"']([^\"']+)[\"']", prefix)
    if dimension is None:
        if len(prefix) > inspection_limit:
            raise ValueError(
                f"worksheet {member.filename!r} has no bounded early dimension declaration"
            )
        return
    reference = dimension.group(1).decode("ascii", errors="strict").split(":")[-1]
    coordinate = re.fullmatch(r"\$?([A-Za-z]+)\$?([1-9][0-9]*)", reference)
    if coordinate is None:
        raise ValueError(f"worksheet {member.filename!r} has an invalid dimension")
    column = 0
    for character in coordinate.group(1).upper():
        column = column * 26 + ord(character) - ord("A") + 1
    row = int(coordinate.group(2))
    if row > limits.maximum_worksheet_rows:
        raise ValueError(
            f"worksheet declares {row:,} rows; the configured limit is "
            f"{limits.maximum_worksheet_rows:,}"
        )
    if column > limits.maximum_worksheet_columns:
        raise ValueError(
            f"worksheet declares {column:,} columns; the configured limit is "
            f"{limits.maximum_worksheet_columns:,}"
        )
    if row * column > limits.maximum_worksheet_cells:
        raise ValueError(
            f"worksheet declares {row * column:,} cells; the configured limit is "
            f"{limits.maximum_worksheet_cells:,}"
        )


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
    """Store worksheet values and cell-style metadata used during workbook parsing."""

    headers: frozenset[str]
    rows: tuple[_WorkbookRow, ...]
    theme_colors: tuple[str, ...] = ()


def _read_workbook(
    path: Path,
    limits: XRayResourceLimits,
) -> dict[str, _WorksheetData]:
    """Read and normalize workbook."""
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise ImportError(
            "Box X-Ray workbook parsing requires: pip install 'designopt[io]'"
        ) from error
    workbook = cast(Any, load_workbook(path, read_only=True, data_only=True))
    try:
        missing = [name for name in _SHEET_NAMES if name not in workbook.sheetnames]
        if missing:
            raise ValueError(f"Box X-Ray workbook is missing sheets: {', '.join(missing)}")
        theme_colors = _theme_colors(
            getattr(workbook, "loaded_theme", None),
            maximum_bytes=limits.maximum_theme_bytes,
        )
        return {
            name: _worksheet_rows(workbook[name], theme_colors, limits) for name in _SHEET_NAMES
        }
    finally:
        workbook.close()


def _worksheet_rows(
    worksheet: object,
    theme_colors: tuple[str, ...] = (),
    limits: XRayResourceLimits | None = None,
) -> _WorksheetData:
    """Extract worksheet rows metadata from the workbook representation."""
    sheet = cast(Any, worksheet)
    resource_limits = XRayResourceLimits() if limits is None else limits
    declared_rows = getattr(sheet, "max_row", None)
    declared_columns = getattr(sheet, "max_column", None)
    if isinstance(declared_rows, int) and declared_rows > resource_limits.maximum_worksheet_rows:
        raise ValueError(
            f"worksheet declares {declared_rows:,} rows; the configured limit is "
            f"{resource_limits.maximum_worksheet_rows:,}"
        )
    if (
        isinstance(declared_columns, int)
        and declared_columns > resource_limits.maximum_worksheet_columns
    ):
        raise ValueError(
            f"worksheet declares {declared_columns:,} columns; the configured limit is "
            f"{resource_limits.maximum_worksheet_columns:,}"
        )
    if (
        isinstance(declared_rows, int)
        and isinstance(declared_columns, int)
        and declared_rows * declared_columns > resource_limits.maximum_worksheet_cells
    ):
        raise ValueError(
            f"worksheet declares {declared_rows * declared_columns:,} cells; the "
            f"configured limit is {resource_limits.maximum_worksheet_cells:,}"
        )
    rows = list(islice(sheet.iter_rows(), resource_limits.maximum_worksheet_rows + 1))
    if len(rows) > resource_limits.maximum_worksheet_rows:
        raise ValueError(
            f"worksheet exceeds the configured {resource_limits.maximum_worksheet_rows:,}-row limit"
        )
    if any(len(row) > resource_limits.maximum_worksheet_columns for row in rows):
        raise ValueError(
            "worksheet exceeds the configured "
            f"{resource_limits.maximum_worksheet_columns:,}-column limit"
        )
    cell_count = sum(len(row) for row in rows)
    if cell_count > resource_limits.maximum_worksheet_cells:
        raise ValueError(
            f"worksheet contains {cell_count:,} cells; the configured limit is "
            f"{resource_limits.maximum_worksheet_cells:,}"
        )
    if not rows:
        return _WorksheetData(frozenset(), (), theme_colors)
    headers = [_canonical_header(cell.value) for cell in rows[0]]
    named_headers = [header for header in headers if header]
    if len(set(named_headers)) != len(named_headers):
        raise ValueError("worksheet canonical headers must be unique")
    output: list[_WorkbookRow] = []
    for cells in rows[1:]:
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
    """Return the canonical header representation."""
    return re.sub(r"[^a-z0-9]", "", _text(value).casefold())


def _require_headers(
    data: _WorksheetData,
    required: Sequence[str],
    sheet: str,
) -> None:
    """Require valid headers before continuing."""
    missing = [name for name in required if name not in data.headers]
    if missing:
        raise ValueError(f"{sheet} sheet is missing columns: {', '.join(missing)}")


def _variables_from_rows(
    data: _WorksheetData,
) -> tuple[DesignVariable, ...]:
    """Parse variables records from worksheet rows."""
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
        midpoint = (lower + upper) / 2
        quarter = (upper - lower) / 4
        output.append(
            DesignVariable(
                name,
                lower,
                upper,
                midpoint - quarter if np.isnan(box_lower) else box_lower,
                midpoint + quarter if np.isnan(box_upper) else box_upper,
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
    """Parse parameters records from worksheet rows."""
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
    """Parse quantities records from worksheet rows."""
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
    """Parse pairs records from worksheet rows."""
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
    """Parse options records from worksheet rows."""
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
    return {
        _text(row.get("description")): parse_spreadsheet_value(
            row.get("value"),
            maximum_text_length=resource_limits.maximum_string_length,
            maximum_nesting_depth=resource_limits.maximum_literal_depth,
            maximum_elements=resource_limits.maximum_literal_elements,
        )
        for row, _ in data.rows
        if _text(row.get("description"))
    }


def _numeric_entry(value: object) -> float:
    """Coerce and validate numeric entry as a numeric value."""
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
    """Return whether a workbook cell is absent or blank."""
    return value is None or (isinstance(value, str) and not value.strip())


def _workbook_color(
    row: Mapping[str, object],
    cells: Mapping[str, object],
    theme_colors: tuple[str, ...],
    limits: XRayResourceLimits | None = None,
) -> tuple[float, float, float]:
    """Extract workbook color metadata from the workbook representation."""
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
    """Extract cell fill rgb metadata from the workbook representation."""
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
    """Extract theme colors metadata from the workbook representation."""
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
            "Box X-Ray workbook theme parsing requires: pip install 'designopt[io]'"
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
    """Apply Excel's HLS luminance tint convention to one RGB row."""

    red, green, blue = (float(item) for item in rgb)
    hue, luminance, saturation = rgb_to_hls(red, green, blue)
    luminance = luminance * (1.0 + tint) if tint < 0 else luminance * (1.0 - tint) + tint
    return np.asarray(hls_to_rgb(hue, luminance, saturation), dtype=float)
