# viridisLite color tables

Upstream project: [viridisLite](https://github.com/sjmgarnier/viridisLite)

## What this project bundles

The Python plotting package bundles the color tables of the viridisLite color maps.
The tables are in its `_color_data/viridis-rgb/` folder.
They are magma, inferno, plasma, viridis, cividis, rocket, mako, and turbo.
Each table is a comma-separated value (CSV) file with one red, green, and blue (RGB) row per color.
The color-map functions of the plotting package read these tables.

## Upstream copyright and license

Copyright (c) 2015 Simon Garnier.

The upstream project is licensed under the MIT License.
The `LICENSE-MIT` and `LICENSE` files in the `viridis-rgb/` folder hold the license text and the copyright notice.
The `README.md` file in the same folder gives the source and the citation.
These files go into every distribution that contains the tables.
