# Latin Modern Math

Upstream project: [lm-math on CTAN](https://ctan.org/pkg/lm-math), version 1.959

## What this project bundles

The `designopt-plotting` crate of DesignOptRs bundles `DesignOptMathItalic-Regular.otf` in
`crates/designopt-plotting/fonts/`. The figures draw Greek variables, such as the step size α, with it.

## Summary of changes

The font is a subset of `latinmodern-math.otf`, as TeX Live 2025 distributes it.
It holds the mathematical italic small Greek letters U+1D6FC to U+1D714 and the italic symbol variants
U+1D716 to U+1D71B. The MATH table and the layout tables are removed.
The license requests a new name for a derived work, so the font is named "DesignOpt Math Italic".
`crates/designopt-plotting/fonts/make_math_italic.py` makes it.

## Upstream copyright and license

Copyright 2012--2014 for Latin Modern Math OTF by B. Jackowski, P. Strzelczyk and P. Pianowski
(on behalf of TeX users groups).

The font is licensed under the GUST Font License, an instance of the LaTeX Project Public License 1.3c.
The `GUST-FONT-LICENSE.txt` file next to the bundled font holds the license text.
That file goes into the published crate and the Python wheel.
