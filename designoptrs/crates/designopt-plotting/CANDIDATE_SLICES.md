# Candidate-region slice geometry

`candidate_slice` classifies a finite grid and returns detached display geometry.
It creates no window and retains no model callback.
The caller supplies design bounds and an explicit plot envelope.
The plot envelope can be smaller than the design bounds and can have fixed coordinates.
The caller owns the region-specific rule that selects this envelope.

Supply one to three distinct original coordinates in display order.
Supply one fixed value per original coordinate.
Displayed entries are replaced by grid coordinates.
Every omitted coordinate must be finite and inside the design bounds.

The classifier returns one Boolean membership label and one signed score per row.
Labels decide membership.
Scores only locate crossings between nodes with different labels.
The Python callback can return a score matrix; the first column supplies the score.

## Grid and query controls

`CandidatePlotOptions::step_size` is a finite fraction in `(0,1]`.
`None` selects 0.001 for one or two displayed coordinates.
It selects 0.01 for three coordinates.
Each axis has `ceil(1 / step_size)` equal segments and includes both envelope endpoints.
A step of 0.3 therefore queries fractions 0, 0.25, 0.5, 0.75, and 1.
A step above one is invalid.

`maximum_grid_points` defaults to 2,000,000 queried nodes.
`None` removes that cap.
`CandidatePlotOptions::plan(k)` counts `(ceil(1 / step_size) + 1)^k` nodes before allocation.
It rejects an excess before any membership query.
Synthetic outside nodes are not queried and do not count against this cap.
The default two-dimensional grid has 1,002,001 queried nodes.
The default three-dimensional grid has 1,030,301 queried nodes.

`membership_batch_size` defaults to 10,000 rows.
`None` queries the complete grid in one call.
Batching changes memory and timing, not the intended geometry.
This requires each row's classification to be independent of other rows in its batch.

## Coarse-to-fine classification

`CandidatePlotOptions::coarse_grid_stride` defaults to `None`.
`None` classifies every node of the grid.
`Some(s)` with a positive `s` selects coarse-to-fine classification in four steps:

1. The classifier labels the coarse grid: every `s`-th position on each axis and the last position.
2. A coarse cell whose corner labels differ contains a label change. It and its neighbor cells are marked.
3. The classifier labels every other node of the marked cells.
4. Each remaining node takes the common label of its coarse cell.
   Its score is the multilinear interpolant of the corner scores.

Two adjacent unmarked cells share a corner, so they have the same label.
The interpolated scores never exceed the largest corner magnitude, so the contour border does not change.
For a region that is large compared with a coarse cell, the geometry equals that of the full grid.
A disk at the default 2D step and `s = 8` needs 73,892 instead of 1,002,001 classifier rows.
A hole, an island, or a thin feature inside cells with equal corner labels is missed.
This reduces thoroughness, so the option is off by default.
The grid cap still applies to the full grid, because every node keeps a label.

`CandidateSliceData` records the actual query count and callback count.
It stores intervals in one dimension, filled triangles in two, and indexed triangles in three.
The Python wrapper exposes copied geometry and an `svg` method.
The method performs no further classification.

## Boundary construction

In one dimension, labels identify connected inside runs.
Finite neighbor scores interpolate each exposed run endpoint when their signs agree with the labels.
Unusable scores keep the inside node.
A run that reaches the envelope keeps that envelope endpoint.

In two and three dimensions, preprocessing makes scores agree with the labels.
An inside node keeps a nonpositive score.
An outside node keeps a positive score.
A wrong-sign score or NaN becomes a tiny value with the label's sign.
Signed infinity becomes a finite signed border value.
The border is `max(1, max(abs(finite scores)))`.

The two-dimensional renderer fills marching-squares cells.
It places crossings by linear interpolation along square edges.
Saddle connectivity uses the sign of the mean corner score.
A cell with four inside corners has no crossing.
Consecutive such cells in one grid row form one rectangle of two triangles.
This keeps the filled area and bounds the triangle count by the boundary cells plus two per grid row.
The default grid then gives thousands of triangles for a simple region, not millions.
An outside layer repeats the envelope endpoints, so closing cells do not widen the envelope.

The three-dimensional renderer reuses the native marching-tetrahedra engine.
An outside layer lies one grid step beyond the unit fraction grid.
Clipping its surface back to the unit box closes the envelope faces.
Stable box interpolation then maps vertices to physical coordinates.
Repeated vertices, collapsed faces, and duplicate faces are removed.

One fixed envelope coordinate produces one sheet at that coordinate.
Two or three fixed coordinates produce no triangles.
The renderer never widens a fixed interval to make a visible solid.

## Accuracy limits

Affine scores give exact crossings where preprocessing preserves the original values.
An affine score is a weighted coordinate sum plus a constant.
Every score must agree in sign with its label.
In two and three dimensions, no replaced exact-zero node can participate in this exactness claim.

An accepted zero score becomes `-e`, where `e` is the float64 spacing above the border.
At the largest finite float64 border, the native implementation uses the finite lower-adjacent spacing.
This avoids an infinite replacement magnitude.
The crossing from that node toward a positive score `s` moves by `e / (e + s)` of the edge.
The shift is small when `s` is much larger than `e`.
It can approach one full grid step when scores are much smaller than one.

Each three-dimensional boundary vertex stays within one grid step per coordinate of a membership change.
The same statement applies to cut-edge vertices on envelope faces.
Triangle interiors are not checked against membership.
The vertex bound is not a certified error bound for the whole surface.
Features and gaps thinner than grid spacing can be missed.

Candidate extraction has no separate primitive-count cap after grid admission.
Its SVG wrapper has no hidden primitive-count cap.
Generic supplied-field and generic scene functions retain their own explicit limits.
Native SVG layout still requires enough pixels for its axes and labels.
It uses orthographic three-dimensional projection and approximate painter ordering.

## Qualification status

This implementation was prepared without compiling or running its tests.
Root coordinates qualification and performance execution.
The supplied behavior fixtures inspect small detached geometries and create no figures.
