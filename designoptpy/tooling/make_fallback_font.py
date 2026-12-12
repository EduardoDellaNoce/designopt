# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Make the text fallback font of the DesignOptPy figures from CMU Serif Roman.

Matplotlib ships Computer Modern as ``cmr10``, which has no Greek letters. The figure style
therefore names a second font after ``cmr10``: a subset of CMU Serif Roman (Computer Modern
Unicode) with the characters in ``CHARACTERS`` only. Matplotlib takes each character that ``cmr10``
lacks from it.

The subset is a Modified Version under the SIL Open Font License 1.1. The license reserves the
family name "Computer Modern Unicode fonts", so the subset is named ``DesignOpt Text Fallback``. It
keeps the copyright notice of CMU Serif, and the license text goes next to it.

Run it from the ``designoptpy`` folder: ``uv run python -m tooling.make_fallback_font``. It reads
the CMU Serif Roman file of DesignOptRs and replaces the font in the core plotting package.
"""

from __future__ import annotations

from pathlib import Path

from fontTools import subset
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

PYTHON_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PYTHON_ROOT.parent / "designoptrs" / "crates" / "designopt-plotting" / "fonts"
SOURCE = SOURCE / "cmunrm.otf"
TARGET = (
    PYTHON_ROOT
    / "packages"
    / "designoptpy-core"
    / "src"
    / "designoptpy"
    / "core"
    / "plotting"
    / "_fonts"
    / "DesignOptTextFallback-Regular.ttf"
)
FAMILY = "DesignOpt Text Fallback"
# The Greek small letter mu of the micro prefix, as in "μs". The micro sign U+00B5 is left out:
# cmr10 maps that code to another glyph, so Matplotlib never takes it from this font.
CHARACTERS = "μ"
# Largest distance, in font units, between a cubic outline and its quadratic approximation.
CURVE_TOLERANCE = 1.0


def _to_true_type(font: TTFont) -> None:
    """Replace the compact font format (CFF) outlines with TrueType outlines.

    TrueType outlines work in every Matplotlib backend, also when a PDF or PostScript file embeds
    the font as Type 42. The cubic curves become quadratic curves within ``CURVE_TOLERANCE``.
    """
    glyph_set = font.getGlyphSet()
    glyphs = {}
    for name in font.getGlyphOrder():
        pen = TTGlyphPen(glyph_set)
        glyph_set[name].draw(Cu2QuPen(pen, CURVE_TOLERANCE, reverse_direction=True))
        glyphs[name] = pen.glyph()
    del font["CFF "]
    if "VORG" in font:
        del font["VORG"]
    font["glyf"] = newTable("glyf")
    font["glyf"].glyphOrder = font.getGlyphOrder()
    font["glyf"].glyphs = glyphs
    font["loca"] = newTable("loca")
    maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for field in (
        "maxZones",
        "maxTwilightPoints",
        "maxStorage",
        "maxFunctionDefs",
        "maxInstructionDefs",
        "maxStackElements",
        "maxSizeOfInstructions",
        "maxComponentElements",
    ):
        setattr(maxp, field, 0)
    maxp.maxZones = 1
    font["maxp"] = maxp
    font["head"].glyphDataFormat = 0
    font["post"].formatType = 3.0
    font.sfntVersion = "\x00\x01\x00\x00"


def _rename(font: TTFont) -> None:
    """Give the subset its own family name and keep the copyright and license records."""
    names = font["name"]
    copyright_notice = names.getDebugName(0) or ""
    names.names = []
    for identifier, text in (
        (0, copyright_notice),
        (1, FAMILY),
        (2, "Regular"),
        (3, f"{FAMILY} Regular"),
        (4, FAMILY),
        (5, "Version 1.0"),
        (6, FAMILY.replace(" ", "") + "-Regular"),
        (13, "This Font Software is licensed under the SIL Open Font License, Version 1.1."),
        (14, "https://openfontlicense.org"),
    ):
        names.setName(text, identifier, 3, 1, 0x409)


def main() -> None:
    """Write the subset font to ``TARGET`` and print its path and size."""
    # The source time stamp stays, so the same source gives the same bytes.
    font = TTFont(SOURCE, recalcTimestamp=False)
    options = subset.Options()
    options.layout_features = []
    options.drop_tables += ["GDEF", "GPOS", "GSUB", "FFTM", "TeX"]
    options.name_IDs = ["*"]
    options.notdef_outline = True
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=[ord(character) for character in CHARACTERS])
    subsetter.subset(font)
    _to_true_type(font)
    _rename(font)
    # CMU Serif Roman declares the weight class 500 (medium). Matplotlib looks up the normal
    # weight, 400, and logs a warning at each lookup of a weight that differs.
    font["OS/2"].usWeightClass = 400
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    font.save(TARGET)
    print(f"{TARGET} ({TARGET.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
