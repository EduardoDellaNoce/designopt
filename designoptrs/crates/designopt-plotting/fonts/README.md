# Bundled fonts

- `cmunrm.otf` and `cmunti.otf`: CMU Serif Roman and Italic, the files of the Computer Modern
  Unicode fonts, cm-unicode 0.7.0, from CTAN `fonts/cm-unicode`. SIL Open Font License 1.1;
  `OFL.txt` holds the copyright notice and the license text.
- `DesignOptMathItalic-Regular.otf`: the Greek math italic letters of Latin Modern Math 1.959
  (`latinmodern-math.otf` of CTAN `fonts/lm-math`, as TeX Live 2025 distributes it). It is a
  derived work, changed by the DesignOpt authors: it holds only the mathematical italic small
  Greek letters U+1D6FC to U+1D714 and the italic symbol variants U+1D716 to U+1D71B, without the
  MATH and layout tables, under the family name "DesignOpt Math Italic". The original font is
  available from CTAN (https://ctan.org/pkg/lm-math). GUST Font License, an instance of the LaTeX
  Project Public License 1.3c; `GUST-FONT-LICENSE.txt` holds the license text.

`make_math_italic.py` makes the math italic subset from the original font; its docstring gives the
command.
