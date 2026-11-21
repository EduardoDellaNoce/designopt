# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Write small OpenDocument spreadsheet (``.ods``) archives from member texts for tests.

An OpenDocument spreadsheet is a ZIP archive. The member ``mimetype`` comes first and is
stored without compression; ``META-INF/manifest.xml`` lists the members; ``content.xml`` holds
the sheets; the optional ``styles.xml`` holds the common styles. The fixtures need no office
program.
"""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

MEDIA_TYPE = "application/vnd.oasis.opendocument.spreadsheet"
NAMESPACES = (
    'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
    'xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" '
    'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
    'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
    'xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0" '
    'xmlns:calcext="urn:org:documentfoundation:names:experimental:calc:xmlns:calcext:1.0"'
)


def manifest_text(*, encrypted: bool = False) -> str:
    """Return a minimal manifest, optionally with encryption data for ``content.xml``.

    Parameters
    ----------
    encrypted : bool, default=False
        True adds a ``manifest:encryption-data`` element to the entry of ``content.xml``.

    Returns
    -------
    str
        Manifest XML text without white space between elements.
    """
    encryption = '<manifest:encryption-data manifest:checksum="AA=="/>' if encrypted else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
        f'<manifest:file-entry manifest:full-path="/" manifest:media-type="{MEDIA_TYPE}"/>'
        '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml">'
        f"{encryption}</manifest:file-entry></manifest:manifest>"
    )


def content_text(tables: str, *, automatic_styles: str = "") -> str:
    """Return a ``content.xml`` text with the given sheets and automatic styles.

    Parameters
    ----------
    tables : str
        ``table:table`` elements, without white space between the cells of a row.
    automatic_styles : str, default=""
        ``style:style`` elements of ``office:automatic-styles``.

    Returns
    -------
    str
        Complete document text.
    """
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><office:document-content {NAMESPACES}>'
        f"<office:automatic-styles>{automatic_styles}</office:automatic-styles>"
        f"<office:body><office:spreadsheet>{tables}</office:spreadsheet></office:body>"
        "</office:document-content>"
    )


DEFAULT_MANIFEST = manifest_text()


def write_opendocument(
    path: Path,
    content_xml: str,
    *,
    styles_xml: str | None = None,
    mimetype: str = MEDIA_TYPE,
    manifest_xml: str | None = DEFAULT_MANIFEST,
) -> Path:
    """Write an archive with ``mimetype`` first and uncompressed, then deflated members.

    Parameters
    ----------
    path : Path
        Destination file.
    content_xml : str
        Text of ``content.xml``.
    styles_xml : str | None, default=None
        Text of ``styles.xml``; ``None`` writes no such member.
    mimetype : str, default=MEDIA_TYPE
        Text of the ``mimetype`` member.
    manifest_xml : str | None, default=DEFAULT_MANIFEST
        Text of ``META-INF/manifest.xml``; ``None`` writes no manifest. Use
        ``manifest_text(encrypted=True)`` for a password-protected package.

    Returns
    -------
    Path
        ``path``.
    """
    with ZipFile(path, "w") as archive:
        archive.writestr(ZipInfo("mimetype"), mimetype, compress_type=ZIP_STORED)
        members = {
            "META-INF/manifest.xml": manifest_xml,
            "content.xml": content_xml,
            "styles.xml": styles_xml,
        }
        for name, text in members.items():
            if text is not None:
                archive.writestr(name, text, compress_type=ZIP_DEFLATED)
    return path
