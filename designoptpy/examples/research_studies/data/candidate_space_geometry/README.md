# Fixed designs of the candidate-space geometry study

[candidate_space_geometry.py](../../candidate_space_geometry.py) reads `candidate_space_designs.csv` with
`load_candidate_space_designs()`. The corner-removal and trimming-order parts of the study choose their rejected designs by row number,
so the designs are fixed data.

## Format

- Comma-separated values with the header `x1,x2`, then 30 rows, one design per row.
- Coordinates are dimensionless and lie in `[0, 1]`.
- Values are written with full round-trip precision, so they read back exactly as 64-bit floats.
- Row numbers in the study are zero-based: the first data row after the header is row 0.

## Provenance and license

The file holds 30 designs of a Latin hypercube sample in `[0, 1]^2` from an earlier study with seed 4.
The coordinates are fixed so that the rejected designs chosen by row keep their positions.
The data are licensed under the MIT OR Apache-2.0 license, like the other example data.
