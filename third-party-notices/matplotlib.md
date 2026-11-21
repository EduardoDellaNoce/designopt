# Matplotlib color names

Upstream project: [Matplotlib](https://matplotlib.org)

## What this project bundles

The `designopt-xray` crate contains a table of the Matplotlib named colors in `src/color_names.rs`.
The table holds the CSS4 color keywords, the base one-letter codes, the Tableau 10 colors (`tab:` names),
and the xkcd color survey names (`xkcd:` names).
It also holds the ten colors of the Matplotlib default property cycle (`C0` to `C9`).
The X-Ray workbook reader uses the table to convert color names to red, green, and blue values.
The header of `src/color_names.rs` names the Matplotlib release that the table comes from.

## Summary of changes

The Matplotlib License asks for a brief summary of the changes in a derived work.
A script generated the table from `matplotlib.colors._colors_full_map` and `matplotlib.colors.to_rgb`.
The table keeps only the names and their channel values in `[0, 1]`.
The entries are sorted by the bytes of their names, so that a binary search can find a name.
The values are written as the shortest decimal text that reads back to the same 64-bit floating-point number.
The table contains no other Matplotlib code.

## Upstream copyright and license

Copyright (c) 2012- Matplotlib Development Team; All Rights Reserved.

Matplotlib is licensed under the Matplotlib License Agreement.
The xkcd color survey names are in the public domain (CC0).
The `data/matplotlib-LICENSE.txt` file of the `designopt-xray` crate holds the full license text.
That file goes into the published crate.
