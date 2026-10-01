# Quadrotor catalogue snapshots

These independently retained Python example inputs are snapshots of the original
component convex hulls. They preserve the physical-feasibility scores of the
quadrotor model. The example resolves this directory relative to its own
module. It also accepts compatible user-supplied files through
`feasibility_data_folder`.

The snapshots contain facet points and normals for motor, frame, ESC, battery,
and propeller catalogues. Eduardo Rodrigues Della Noce compiled the catalogue in
October and November 2025 from product specifications listed on getfpv.com and
rotorriot.com. Snapshot hashes and unresolved ownership/permission fields are
recorded in [provenance.json](provenance.json).

Redistribution rights remain unresolved. These files are retained for local
source-example evaluation and are excluded from the Python runtime
distributions. Public release is blocked until an authorized rights decision
or approved replacement exists. The licenses for the Python code and the
repository do not establish rights in imported catalogue data. This snapshot
does not change the disposition of the native assets.

## File format

The folder holds one comma-separated values (CSV) file per component.
Each file has a header row, then one row per hull facet.
A row holds a point on the facet and the inward unit normal of the facet.
The columns are `point_<p>` for each property `p`, then `normal_<p>` for each property `p`.
The files use UTF-8 text, a comma separator, and line feed (LF) line endings.
They have no index column.

| File | Properties in column order |
| --- | --- |
| `motor_facets.csv` | `kv`, `peak_current_a`, `mass_g` |
| `frame_facets.csv` | `size_in`, `mass_g` |
| `esc_facets.csv` | `current_rating_a`, `mass_g` |
| `battery_facets.csv` | `capacity_mah`, `maximum_discharge_current_a`, `mass_g` |
| `propeller_facets.csv` | `diameter_in`, `pitch_in`, `mass_g` |

Each value is the shortest decimal text that reads back to the same double-precision (float64) number.
This text is the Python `repr` of the float.
A reader that parses the text with a correctly rounded decimal conversion therefore gets the stored values exactly.
The reader in `quadrotor_uav.py` checks the header names, the column count of each row, and that every value is a finite number.
