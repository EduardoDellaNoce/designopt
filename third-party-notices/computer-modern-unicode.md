# Computer Modern Unicode fonts

Upstream project: [cm-unicode on CTAN](https://ctan.org/pkg/cm-unicode), release 0.7.0

## What this project bundles

The `designopt-plotting` crate of DesignOptRs bundles CMU Serif Roman and CMU Serif Italic unchanged
(`cmunrm.otf` and `cmunti.otf` in `crates/designopt-plotting/fonts/`).
It also builds a one-glyph nabla face from the capital delta of CMU Serif Roman at run time,
under the family name "DesignOpt Nabla".
The `designoptpy-core` package of DesignOptPy bundles `DesignOptTextFallback-Regular.ttf` in
`src/designoptpy/core/plotting/_fonts/`.

## Summary of changes

`DesignOptTextFallback-Regular.ttf` is a subset of CMU Serif Roman with the Greek small letter mu
(U+03BC) only. Its outlines are converted to TrueType, and its weight class is set to 400.
`designoptpy/tooling/make_fallback_font.py` makes it.
The derived faces carry their own family names, because the license reserves the name
"Computer Modern Unicode fonts".

## Upstream copyright and license

Copyright (C) 2003-2009 Andrey V. Panov, with Reserved Font Family Name "Computer Modern Unicode fonts",
and the authors of the original METAFONT fonts.

The fonts are licensed under the SIL Open Font License, Version 1.1.
An `OFL.txt` file next to the bundled fonts holds the copyright notice and the license text.
That file goes into every distribution that contains the fonts.
