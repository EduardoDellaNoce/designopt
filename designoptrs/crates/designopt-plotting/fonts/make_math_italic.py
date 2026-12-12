# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Make `DesignOptMathItalic-Regular.otf`, the Greek math italic letters of Latin Modern Math.

The figures draw a Greek variable, such as the step size α, in TeX math italic. CMU Serif has no
math italic face, and its text italic α reads as the letter a. This script cuts Latin Modern Math
down to the mathematical italic small Greek letters (U+1D6FC to U+1D714) and the italic Greek
symbol variants (U+1D716 to U+1D71B). It keeps the compact font format (CFF) outlines and drops the
MATH table and the layout tables, which the figures do not use.

The subset is a derived work under the GUST Font License (an instance of the LaTeX Project Public
License). The license requests a new font name and a new file name for a derived work, so the subset
is the family `DesignOpt Math Italic`. It keeps the copyright notice of Latin Modern Math.

Run it from the `designoptrs` folder with the source font as argument, for example the copy of a
TeX Live installation:

    uv run --with fonttools python crates/designopt-plotting/fonts/make_math_italic.py
        <texmf-dist>/fonts/opentype/public/lm-math/latinmodern-math.otf
"""

import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

TARGET = Path(__file__).resolve().parent / "DesignOptMathItalic-Regular.otf"
FAMILY = "DesignOpt Math Italic"
# Mathematical italic small alpha to omega (with final sigma), then the italic epsilon, theta,
# kappa, phi, rho, and pi symbols. U+1D715, the italic partial differential, is left out.
CODES = [*range(0x1D6FC, 0x1D715), *range(0x1D716, 0x1D71C)]


def main() -> None:
    """Write the subset of the font named on the command line next to this script."""
    # The source time stamp stays, so the same source gives the same bytes.
    font = TTFont(sys.argv[1], recalcTimestamp=False)
    copyright_notice = font["name"].getDebugName(0) or ""
    options = subset.Options()
    options.layout_features = []
    options.drop_tables += ["MATH", "GDEF", "GPOS", "GSUB", "FFTM"]
    options.name_IDs = []
    options.notdef_outline = True
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=CODES)
    subsetter.subset(font)
    names = font["name"]
    names.names = []
    for identifier, text in (
        (0, copyright_notice),
        (1, FAMILY),
        (2, "Regular"),
        (3, f"{FAMILY} Regular"),
        (4, FAMILY),
        (5, "Version 1.0"),
        (6, FAMILY.replace(" ", "") + "-Regular"),
        (13, "This font is licensed under the GUST Font License."),
        (14, "https://tug.org/fonts/licenses/GUST-FONT-LICENSE.txt"),
    ):
        names.setName(text, identifier, 3, 1, 0x409)
    # The CFF table names the font too.
    cff = font["CFF "].cff
    cff.fontNames = [FAMILY.replace(" ", "") + "-Regular"]
    top = cff.topDictIndex[0]
    top.FullName, top.FamilyName = f"{FAMILY} Regular", FAMILY
    font.save(TARGET)
    print(f"{TARGET} ({TARGET.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
