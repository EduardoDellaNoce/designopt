# Changes

## Unreleased

### Run folders, figure index, and default viewer

- Add the standard-library `output` module for programs that save and show their figures.
  `create_run_folder` and `create_run_folder_at` create `PARENT/NAME/YYYY-MM-DD_HH-MM-SS` in UTC,
  with the `_001`, `_002` collision suffixes of DesignOptPy.
  `write_gallery_index` writes `index.html` with every SVG file below a folder through relative links,
  in light and dark colors. `open_in_default_viewer` starts the default program without waiting and
  returns an error instead of panicking.
- Plot functions still open no window. The README states the new, explicit viewer exception.
- Change the `export_gallery` and `scientific_gallery` examples: a plain run now saves into
  `RESULTS/<example>/<timestamp>` below the current folder, writes `index.html`, and opens it.
  `--output DIRECTORY` sets the parent folder and `--no-show` skips the viewer.
  The former positional output-directory argument is removed.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- Merge consecutive fully accepted cells of one grid row into one rectangle of two triangles in 2D candidate slices. The filled area does not change. Result signal: `CandidateSliceData::filled_triangles` and the SVG plotted count change. The default disc slice falls from about 1.0 million to about 8,000 triangles, and its SVG from about 97 MB to 0.8 MB.
- Skip voxels whose corners all lie on one side of a level in `isosurfaces_3d`, and remove the per-tetrahedron heap allocations. Output is bit-identical.
- Format each contour level label once per segment in `contour_svg`. Output is unchanged.

- Document that staged SVG files retain owner-only permissions (0600) on Unix.
  Replacement does not preserve the previous destination's permissions.
- Add `CandidatePlotOptions::coarse_grid_stride` (default `None`, which classifies every grid node). `Some(s)` selects coarse-to-fine classification: label every s-th node and the last, refine the cells with a label change plus one cell of margin, and fill the other nodes from their coarse cell. Tradeoff: a hole, island or thin feature inside cells with equal corner labels is missed. `query_count` and `classification_batches` report the smaller actual work (for example 73,892 instead of 1,002,001 queries for a disk at the default 2D step with s = 8).

### SVG file publication

- Write SVG files through a unique temporary sibling and publish completed bytes with `tempfile`.
  Handled write or publication failures preserve the previous destination. Temporary files are removed on drop.
- Keep the existing parent-directory requirement and add no fixed output-size cap.
  Replacement changes the directory entry, including symbolic links; linked targets remain unchanged.
  This does not provide crash durability or coordinate concurrent writers.

### Candidate slices and display controls

- Add candidate-region slice planning and detached one-, two-, and three-dimensional geometry.
  Default to two million queried nodes and 10,000-row classification batches, with explicit uncapped options.
- Keep membership labels authoritative and document score interpolation, saddle decisions, zero-score shifts,
  fixed envelopes, and the limits of boundary-vertex evidence.
- Remove the fixed 8,192-pixel image upper bound while retaining 240-by-200 layout minima.

## 0.1.0 - 2026-10-22

- Add labeled explicit-coordinate diagnostic curves, scatter layers, envelopes, and phase/target references.
- Add inspectable bounded 1D crossings, 2D contours, and 3D isosurfaces from sampled numerical fields.
- Add native orthographic spatial scenes, ellipses, and ellipsoid/sphere meshes.
- Add bounded panel grids and paired-data scatter matrices with independent clipping.
- Add truss diagnostic overlays with area-dependent widths, response color keys, and member labels.
- Add scalar color keys for sampled heatmaps, with explicit scalar names and units.
- Document interpolation, missing-cell handling, depth-sort limits, and numerical-evidence ownership.

- Add native SVG export for samples, intervals, boxes, objective history, and sampled scalar grids.
- Add population objective projections, surrogate diagnostics, and generic truss projections.
- Add explicit category colors and solution rectangle overlays for X-Ray clients.
- Report finite plotted items and omitted nonfinite items without silent subsampling.
- Add `history_xy_svg` with explicit coordinates and increasing or nondecreasing ordering policies.
- Preserve actual history spacing and coordinate ranges across missing values, with counted line gaps.
- Keep the separate `history_svg` record-index behavior unchanged.
