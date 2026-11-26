# Bundled quadrotor component catalogue

These five files hold the quadrotor component catalogue of DesignOptRs.
`bundled_quadrotor_catalogues()` embeds them in the crate at compile time and builds the five catalogue hulls from them.
It reads no file at run time.
They are the same files as the DesignOptPy catalogue in `designoptpy/examples/application_examples/data/quadrotor_catalogues`, byte for byte.

Each file describes the convex hull of the catalogue points of one component.
A convex hull is the smallest convex region that contains the points.
Each facet row gives one boundary plane: a point on the plane and the inward unit normal of the plane.
A component design lies inside the hull when it is on the inner side of every plane.
The model reports this as a nonpositive physical feasibility score.
The hull also holds property combinations between the observed catalogue points.
Hull membership does not prove that a sold component has those properties.

## File format

The folder holds one comma-separated values (CSV) file per component.
Each file has a header row, then one row per hull facet.
The columns are `point_<p>` for each property `p`, then `normal_<p>` for each property `p`.
The files use UTF-8 text, a comma separator, and line feed (LF) line endings.
They have no index column and no quoted field.
`.gitattributes` keeps the LF endings in every checkout. The reader also accepts CRLF endings.

| File | Properties in column order | Units | Facets |
| --- | --- | --- | --- |
| `motor_facets.csv` | `kv`, `peak_current_a`, `mass_g` | rpm/V, A, g | 40 |
| `frame_facets.csv` | `size_in`, `mass_g` | inch, g | 6 |
| `esc_facets.csv` | `current_rating_a`, `mass_g` | A, g | 10 |
| `battery_facets.csv` | `capacity_mah`, `maximum_discharge_current_a`, `mass_g` | mAh, A, g | 26 |
| `propeller_facets.csv` | `diameter_in`, `pitch_in`, `mass_g` | inch, inch, g (set of four) | 32 |

Each value is the shortest decimal text that reads back to the same double-precision (`f64`) number.
The Rust parser rounds correctly, so it reproduces the stored values exactly.
`catalogue_hull_from_csv_records` checks the header names, the field count of each row, and that every value is a finite number.

## Source and license

Eduardo Rodrigues Della Noce compiled the catalogue in October and November 2025 from product specifications listed on getfpv.com and rotorriot.com.
The files contain only numeric component properties and the convex-hull facets derived from them.
They contain no product names, prices, descriptions, or images.
The values are the retailers' listed values, not independent measurements, and listings change after collection.
The data is licensed under the MIT OR Apache-2.0 license.
A paper that uses this data is in preparation; cite it after publication.
