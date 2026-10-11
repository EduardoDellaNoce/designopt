# Quadrotor catalogue snapshots

These files let the Python example evaluate catalogue compatibility on its own.
They hold the facet values of the original component convex hulls exactly.
A snapshot is a saved copy of data at a specific time.
They preserve the physical-feasibility scores of the quadrotor model.
The example resolves this directory relative to its own module.
Use `feasibility_data_folder` to supply another compatible directory.

The snapshots contain facet points and normals for motor, frame, electronic speed controller (ESC), battery, and propeller catalogues.
A convex hull encloses the available catalogue points.
Facet normals define its boundary planes and support physical-feasibility scores for candidate component properties.
Nonpositive scores mean that the properties lie inside or on the catalogue hull.
Hull membership does not prove that a sold component has those properties.
The convex region includes property combinations between observed catalogue points.
Eduardo Rodrigues Della Noce compiled the catalogue in October and November 2025 from product specifications listed on getfpv.com and rotorriot.com.
[provenance.json](provenance.json) records snapshot hashes and unresolved ownership and permission fields.
Provenance is the record of source and permissions. A hash is a fingerprint calculated from file bytes.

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
