# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Store limits for reading untrusted files, archives, workbooks, and spreadsheet literals.

Readers use one immutable limit object. They reject input that exceeds a limit before they
create the related data.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from numbers import Real
from types import MappingProxyType


@dataclass(frozen=True, slots=True, kw_only=True)
class InputLimits:
    """Store limits for reading untrusted files, archives, workbooks, and spreadsheet literals.

    File and archive limits apply before parsing. Row, column, cell, and text limits apply
    while a reader reads rows. Literal limits apply while the literal parser parses one value.
    Each field is a strictly positive, finite limit. Callers cannot reassign a field after
    construction, and environment variables cannot disable the limits.

    Parameters
    ----------
    maximum_file_bytes : int, default=52_428_800
        Maximum bytes of one input file (50 MiB). For an archive, this is the compressed size.
    maximum_archive_members : int, default=2_048
        Maximum members in one ZIP archive, such as an Excel Open XML workbook (XLSX).
    maximum_archive_expanded_bytes : int, default=209_715_200
        Maximum sum of the declared uncompressed member sizes (200 MiB).
    maximum_archive_compression_ratio : float, default=200.0
        Maximum uncompressed-to-compressed size ratio of one archive member.
    maximum_rows : int, default=200_000
        Maximum rows in one table or worksheet, including the header row.
    maximum_columns : int, default=1_024
        Maximum columns in one table or worksheet.
    maximum_cells : int, default=5_000_000
        Maximum row-column cells in one table or worksheet. The count includes the header and
        the empty cells in the rectangular extent.
    maximum_string_length : int, default=1_000_000
        Maximum characters in one text value, such as a cell, a header, or a literal.
    maximum_literal_depth : int, default=32
        Maximum nesting depth of one spreadsheet cell-array literal.
    maximum_literal_elements : int, default=100_000
        Maximum scalar elements that one spreadsheet literal produces.

    Raises
    ------
    TypeError
        If a limit is Boolean, or if it is not an integer or a real compression ratio.
    ValueError
        If a limit is not positive and finite.

    Notes
    -----
    A small compressed archive can declare a very large expanded size. Such an archive is a
    decompression bomb. The member, expanded-byte, and ratio limits reject it from its declared
    metadata, before decompression. Row, column, cell, and text limits bound the data that a
    reader keeps. Literal limits bound the recursion and the values that one parsed cell makes.
    These limits do not bound memory that a third-party parser uses inside one admitted value.
    They are input validation of untrusted files, not caps on the work of a method, and they do
    not sandbox code. Raising a limit is a decision to trust that workload.
    """

    maximum_file_bytes: int = 50 * 1024 * 1024
    maximum_archive_members: int = 2_048
    maximum_archive_expanded_bytes: int = 200 * 1024 * 1024
    maximum_archive_compression_ratio: float = 200.0
    maximum_rows: int = 200_000
    maximum_columns: int = 1_024
    maximum_cells: int = 5_000_000
    maximum_string_length: int = 1_000_000
    maximum_literal_depth: int = 32
    maximum_literal_elements: int = 100_000

    def __post_init__(self) -> None:
        """Require positive integer limits and a positive, finite compression ratio.

        No input arguments. The method reads the limit fields supplied to
        :class:`InputLimits`.

        Returns
        -------
        None
            The method keeps validated scalar fields unchanged. Boolean limits and
            non-integer count limits raise ``TypeError``. Nonpositive or nonfinite limits
            raise ``ValueError``.

        Notes
        -----
        Count limits bound discrete resources, so fractional counts are not meaningful.
        A real compression ratio permits a fractional bound on expanded archive size.
        """

        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "maximum_archive_compression_ratio":
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise TypeError(f"{item.name} must be a positive finite number")
                if not 0 < float(value) < float("inf"):
                    raise ValueError(f"{item.name} must be a positive finite number")
            elif isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{item.name} must be a positive integer")
            elif value <= 0:
                raise ValueError(f"{item.name} must be a positive integer")

    def as_mapping(self) -> Mapping[str, int | float]:
        """Return the limits as a read-only mapping of field names to values.

        No input arguments. Run records and logs use this mapping.

        Returns
        -------
        collections.abc.Mapping
            Field names and their scalar limits.
        """

        return MappingProxyType(asdict(self))
