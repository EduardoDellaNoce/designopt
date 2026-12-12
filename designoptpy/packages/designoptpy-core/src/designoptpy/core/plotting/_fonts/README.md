# DesignOpt Text Fallback

`DesignOptTextFallback-Regular.ttf` holds the characters that the Matplotlib font `cmr10` lacks
and the DesignOptPy figures use: the Greek small letter mu (U+03BC) of the micro prefix, as in "μs".
`designoptpy.core.plotting.figure_style` names it after `cmr10`, so Matplotlib draws these
characters from it.

The font is a subset of CMU Serif Roman (`cmunrm.otf` of the Computer Modern Unicode fonts,
cm-unicode 0.7.0, from CTAN `fonts/cm-unicode`), with TrueType outlines. It is a Modified Version
under the SIL Open Font License, Version 1.1. The license reserves the family name
"Computer Modern Unicode fonts", so the subset has its own family name. `OFL.txt` holds the
copyright notice and the license text, which apply to this font.

`designoptpy/tooling/make_fallback_font.py` makes the font from the CMU Serif Roman file of
DesignOptRs. Run `uv run python -m tooling.make_fallback_font` from the `designoptpy` folder.
