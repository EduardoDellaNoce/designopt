# Bundled fonts

## CMU Serif Roman and Italic

DesignOpt bundles `cmunrm.otf` and `cmunti.otf` unchanged from
[Computer Modern Unicode 0.7.0](https://ctan.org/pkg/cm-unicode).
[OFL.txt](OFL.txt) contains the copyright notices and the SIL Open Font License 1.1.

## DesignOpt Math Italic

The DesignOpt authors made `DesignOptMathItalic-Regular.otf` from
[Latin Modern Math 1.959](https://ctan.org/pkg/lm-math) (`latinmodern-math.otf` from TeX Live 2025).
They kept the mathematical italic small Greek letters U+1D6FC to U+1D714 and symbol variants U+1D716 to U+1D71B.
They removed the MATH and layout tables and renamed the family "DesignOpt Math Italic".

Copyright 2012--2014 for Latin Modern Math OTF by B. Jackowski, P. Strzelczyk and P. Pianowski
(on behalf of TeX users groups).

The [GUST Font License](GUST-FONT-LICENSE.txt) applies to the subset.
It is an instance of the LaTeX Project Public License 1.3c.

The source repository includes the command to rebuild the subset in `make_math_italic.py`.
