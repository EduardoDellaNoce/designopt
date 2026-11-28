# Changelog

## Unreleased

- Visible change: at the full width, the metric views of `plot_box_metrics`, `plot_component_metrics`, and the per-run batch
  views with one or two stacked axes are golden landscapes of 6.4 by 3.955 inches (`designoptpy.core.plotting.style.figure_size`).
  Before, they were 6.4 by 4.8 inches and grew with their legend and caption so that the axes kept a height of 3.2 inches. Now
  the figure keeps its size and the legend and caption take their room from the axes, so the saved image has the golden ratio.
  A batch history of one panel and `PerformanceComparison-Cost` follow the same rule at the full width; `IntervalBounds`
  with three or more variables, `TotalTimeElapsed`, and stacked batch history panels (the measure above the sample purity,
  with the legend of every run) keep a height per row. The
  one-column views keep their former sizes, because a 2.1-inch golden frame would leave the axes almost no height beside the
  legend and the caption. Tradeoff: the data area of a full-width view is shorter.
- Visible change: a full-width metric view with one axes over the iterations (or one path view) keeps a plot height of at
  least 1.92 inches, the plot height of the one-column views. When its legend and caption would leave a lower axes, the
  figure grows to keep that height, so it is no longer 6.4 by 3.955 inches; views with room keep the golden size. At the full
  width, a long legend may also fill up to three balanced columns: all entries in order, the column lengths differing by at
  most one. Such a layout is used only when it is lower than every grouped layout that fits. Reason: in a run with nine
  timing stages, the legend of `CumulativeTimeElapsed` took nine rows and left the axes 0.9 inches high, lower than its
  vertical axis label, so the saved image cut the label.
- Visible change: a full-width metric view also grows when its vertical axis label is longer than the axes and would reach
  past the canvas, as in `ComponentMeasures` of 12 components. The labels at the line ends of the views with one line per
  variable or component (`IntervalSizeNormalized`, `ComponentMeasures`) are spaced for a 1.92-inch axes and kept inside it;
  when they do not fit, as for 36 variables, they are left out and the legend names the lines. Before, 36 labels stacked
  above the canvas and the constrained layout failed.
- Visible change: the SSO figure export saves through `designoptpy.core.plotting.save_figure`. Raster images have 200 dots per
  inch (before 100) unless `save_options` gives `"dpi"`, and the saved image stays the whole figure. Every saved figure also
  gets the editable figure file `<name>.pickle.gz`; the `save_options` entry `"pickle_file": False` leaves it out. When any
  file of a figure would replace an existing file, all its files take the same suffix `_1`, `_2`, and so on; before, each
  format counted on its own.
- The metric views pickle: the time tick labels, the top evaluation axis, and the normalized measure axis use module-level
  functions instead of local ones. Their labels do not change.
- SSO choice names follow the choice-name rule of `designoptpy.core.choices` (ASCII letter case and `_` against `-` do
  not count; nothing else changes): the enumerated options of `BoxSsoOptions`, `ComponentSsoOptions`, and batch tables
  (`requirement_space`, `apply_leanness`, `trimming_order`, `leanness_order`, `trimming_passes`, `shape_type`, and the
  `growth_adaptation` policy names), `logging_level` names, `solution_space_type`, region options (`growth_direction_type`,
  `shape_definition`, `redundancy_rule`, `witness_source`, `redundancy_proof`, `reference_designs`, `corners_to_test`,
  `selection`), family options (`existing_sample_ranking`, `sample_ranking`, clique `method`, `jacobian`), plot choices
  (`plot_families`, `marker_colors_criterion`, `grid_style`, `missing_evidence_policy`, `layout`, and the `formats` entry
  of `save_options`, whose error now lists the formats of the figure canvas), and the X-Ray
  `marker_colors_criterion` and `initial_view`. Before, the option records compared the enumeration text exactly, and
  some region options folded letter case. An unknown enumeration text now raises `ValueError` that lists the canonical
  values; before, the option records raised `TypeError`. A value that is not text still raises `TypeError`. Results do
  not change for a spelling that was accepted before. The ranking criteria of component trimming keep their wider rule,
  which also ignores `-` and `_`; an unknown criterion name now raises `ValueError` that lists the criterion names.
- `CommonDesignOptions` accepts `linear_inequalities=(A, b)` and `linear_equalities=(E, e)` (default `None`): hard linear
  requirements `A @ x <= b` and `E @ x = e` of every common-design witness within `feasibility_tolerance`. They qualify the
  known designs and retained samples (`pooled_member_rows` counts only the rows that pass them), constrain the score search as
  residual columns after the raw columns, decide the verification of every point, and enter the linear-program test before
  `physical_linear_inequalities`, with `linear_equalities` as its equality rows. A residual that is not finite rejects its
  design; it reaches the solver as `+1`. New rejection reasons `nonfinite-linear-residual`, `linear-inequality`, and
  `linear-equality` follow the bounds check; `SubproblemCheck` gains `linear_inequality` and `linear_equality`, the residuals
  of the check (`None` without rows). The shared solve-and-verify step takes the rows as `linear_inequalities` and
  `linear_equalities`. A matrix with another column count than the regions raises `ValueError`. Defaults unchanged.
- The family cost searches take linear rows per canonical sharing assignment: `linear_inequalities` and `linear_equalities`
  (mappings from `AssignmentScheme` to `(A, b)`) of `optimize_component_product_family_exhaustive`,
  `optimize_component_product_family_metaheuristic`, and `optimize_component_product_family_metaheuristic_runs`, and
  `linear_inequalities_by_component` and `linear_equalities_by_component` (one mapping per component) of
  `optimize_box_product_family_exhaustive`. The rows act on the packed design of their assignment, so a matrix needs the
  component width times the number of groups as its column count; every entry is checked before any solve or callback. The
  solver and the verification apply them as in the common-design search, with the same three rejection reasons and
  residuals. Rows never certify infeasibility: an assignment whose rows exclude every checked point is a search miss.
  The component searches now reject `CommonDesignOptions` that set `linear_inequalities` or `linear_equalities`, because
  one family has one set of linear requirements; the grouping functions keep them. Defaults unchanged.
- New replicate statistics: `descriptive_statistics(values)` and `paired_difference_statistics(pairs)` return a
  `DescriptiveStatistics` record with `count`, `missing`, `mean`, `sample_variance` (divisor `count - 1`), `standard_error`,
  `minimum`, and `maximum`. `None` is an unavailable observation and adds to `missing`; NaN and infinity raise `ValueError`,
  and a Boolean raises `TypeError`. Estimates that the observations cannot identify are `None`, never zero. The recurrence
  centers at the first observation and scales the central sum, so large offsets and large values keep their accuracy.
  The functions, fields, steps, and error messages are those of DesignOptRs. Before, DesignOptPy had no summary of
  replicate outcomes.
- Add `maximum_evaluations` (default `None`) to `scipy_compensation_optimizer`: the most calls of `evaluate_b_space` in one solve,
  including the evaluation of the initial design (one call per distinct point with exact-point reuse; every query with
  `noisy_repeats`). Before a call beyond the allowance, the function stops SciPy, makes no further call, and returns the incumbent:
  the evaluated design with the smallest score among those that the model did not reject and that meet every physical requirement,
  else the not-rejected design with the smallest score, else the initial design. `optimizer_output` then reports `success=False`,
  `status=-1`, `message="maximum_evaluations reached"`, and `nfev`. `None` keeps every solve unchanged, and an allowance that does
  not bind gives the same result as none. A value that is not a positive integer raises `ValueError` before any evaluation.
  Limit: an exhausted allowance proves nothing about the A-space design.
- **Breaking:** `PolyhedralIntersection.solver_status` changes its type from `int | None` to the status name of the
  linear program solve: `"optimal"`, `"max_iterations"`, `"infeasible"`, `"unbounded"`, or `"numerical_error"`
  (`None` without a program, as before). A SciPy status integer outside the documented range maps to
  `"numerical_error"`, as in the point linear-program adapter. The decision, the point, the certificate, and every
  count of the test do not change.
- Result-signal change: before, `solver_status` held the SciPy `linprog` integer, for example `0`; now it holds the
  name, for example `"optimal"`. Reason: one status name in both languages. DesignOptRs
  `PolyhedralEvidence.solver_status` holds the same names.
- Add `component_product_mesh(xy_samples, xy_inside, z_samples, z_inside)` and its record `ComponentProductMesh` to
  `designoptpy.sso.plotting`: the display surface of an xy component region times a z component interval, from the
  definition samples of the two regions. It extrudes the accepted xy samples between the smallest and the largest
  accepted z value and closes them with the outward-oriented triangles of a prism over their convex hull. The record
  holds `vertices`, `faces`, the independent flags `projection_defined` (xy, z), `has_definition`, and
  `product_dimension` (0 point, 1 line, 2 plane, 3 solid; `None` without a definition or when the orientation value
  overflows float64). Only a solid has faces. Before, no product surface existed. Limit: the surface is a sample
  envelope for display and does not certify that a design inside it is good; for a nonconvex region, such as corner
  removal, it can cover more than the region.
- New functions `plot_component_boxes(axes, box, layout)` (in `designoptpy.sso.box_plotting`, re-exported by
  `designoptpy.sso.plotting`) and `plot_component_regions(axes, regions)` (in `designoptpy.sso.plotting`): they draw each
  component in its own variables, one panel per component or all components on one axes. `plot_component_boxes` splits a
  full design box by a `ComponentLayout` (one to three indices per component; `require_complete=False` layouts plot a
  subset) and draws each part with `plot_box` and its defaults (Tol blue outline, no fill, 2 points).
  `plot_component_regions` draws each region of a sequence, such as `ComponentOptimizationResult.candidate_regions`,
  whole with `plot_region` and its grid options; an empty sequence draws nothing. One `Axes` overlays the components and
  needs components of one count, two or three; a sequence or array of `Axes` gives one panel per component. Three
  coordinates need `Axes3D`. Mismatched axes, layouts, and a `dimensions` or `fixed_variables` keyword raise before
  drawing. Before, a caller had to slice the box and loop over the regions by hand. Limit: a region that fails inside
  `plot_region`, for example on its grid cap, leaves the earlier regions drawn.
- Caller plot options keep their effect: a caller marker without a face (for example `"x"`) for an open default mark
  takes the category color (before, `plot_projection` and `plot_component_evolution` drew such marks invisible);
  the slice panels of `plot_component_evolution` accept the same `scatter_options` as its surface view (the options
  of the surface view only, `depthshade`, `depthshade_minalpha`, `axlim_clip`, `zs`, and `zdir`, are dropped; arrays
  with one entry per sample of `c`, `s`, `sizes`, `alpha`, `linewidths`, `antialiaseds`, and the color properties follow
  the sliced samples; a single color and a marker specification stay as given); a
  caller `markevery` in `line_options` keeps its spacing in long runs.
- `plot_component_evolution` with partial evidence: a one-coordinate figure gives no sample counts when the samples
  are not retained, and names the not acceptable row "trimmed region not retained" when the trimmed regions are
  missing (before, it wrote n = 0 and a membership it could not know).
- `plot_intervals` writes the raw-value ticks of a shared design space so that distinct ticks never read the same:
  the fewest decimals (up to six) that keep them exact, else the fewest significant digits that keep them apart (a
  general format wrote 1000000.2 and 1000000.8 both as 1e+06).
- The metric, comparison, batch, and evolution figures write a value below 10 000 in magnitude that rounds to 1000 or
  more as a whole number with three significant digits (`1230` for 1234.5, `1000` for 999.7). Before, texts such as
  the returned measure, the off-scale marks, run times in minutes, and axis-break captions read `1.23e+03` or
  `1.00e+03`, because the `g` format switches to e notation when the rounded value reaches 1000. Values from 10 000
  on keep their form (`1.23e+04` for durations, a power of ten elsewhere). This is a figure-text fix, not a
  result-signal change.
- **Breaking:** `plot_box_metrics` and `plot_component_metrics` draw a revised set of views, so some saved file names change.
  - `TotalMeasureNormalized` is removed. `TotalMeasure` shows the normalized measure on its right axis.
  - `TotalEvaluationsPurityNormalizedMeasure` is removed. `NumberLabelSamplePoints` and `TotalMeasure` show the cumulative
    evaluations on a top axis (`TotalMeasure` only when the evaluations per iteration vary).
  - `TotalMeasureRelativeRatio` is renamed `TotalMeasureRelativeChange`. On one axis it draws the signed relative change of
    the measure after trimming, the fraction kept by trimming, and the sample purity. A change above the axis range is marked
    as an upward arrow on the top edge at its own iteration (the off-scale mark of every view; no series uses it), with
    its value in the unit of the axis, and short-dashed lines join it to
    its in-range neighbors (a clipped steep segment read as a spike of the next iteration).
  - The new `IntervalBounds` view of `plot_box_metrics` draws where the box sits in the design space, one panel per variable
    (up to six). It needs a `BoxOptimizationResult` whose iterations keep their boxes (`save_candidate_box_before_trim` and
    `save_candidate_box_after_trim`). Before, only the interval widths were drawn, so a box that moved sideways was hidden.
  - The new `CumulativeTimeElapsed` view draws the cumulative run time with the cumulative time of each stage stacked under it,
    and writes the mean time per iteration of each phase on the curve, so slowdowns show as bends. `TotalTimeElapsed` is
    drawn only when stage times are recorded; its former cumulative fallback is this view.
- The metric views use the Computer Modern font (Matplotlib mathtext, no LaTeX installation) and the colorblind-safe Paul Tol
  "bright" palette. Green and red mean good and bad samples only; variables, components, and stages take blue, cyan,
  yellow, and purple. Every view over the iterations shades the consolidation phase. Line styles, marker shapes, and
  hatching repeat the color distinctions, so the views stay readable in grayscale.
- `PaddingRatio` (component runs) draws the padding share of the rows that build the regions on the full range 0 to 1
  (as filled steps with a thin outline over many iterations, where a gap in the fill is an iteration without padding)
  and states what the share counts.
- `GrowthRate` labels the round tick at or above the largest rate and keeps a small margin above it, so a peak
  keeps its whole marker.
- Callouts with leaders (`NormalizedMeasureSample`) are placed by weighted hard violations first (text on a line,
  marker, or label weighs most; then a leader across a line or another leader; then a leader that touches markers,
  by their number), then by clearance; leaders end at
  the milestone ring and have a white edge, so a crossing that no position avoids reads as one line over the other. A
  leader through a marker weighs as much as text on a line, so the white edge never erases a marker.
- Long runs stay readable: above 40 iterations, lines drop their per-iteration markers and get thinner, bars become step
  areas, and the size-purity points take their iteration as color (with a colorbar) over a faded path. The lines of
  `IntervalSizeNormalized` and `ComponentMeasures` keep about ten markers each, so the items stay apart without
  color; the milestone iterations of `NormalizedMeasureSample` become callouts with leaders, away from the point cloud.
- `plot_box_metrics` and `plot_component_metrics` gain `column` (default `"full"`, as before). `column="single"`
  designs every view for one column of a paper: 3.4 inches wide with 9-point text, legends that take more rows,
  and captions that wrap, so a figure saved at its own size keeps its text size in print (a full-width figure
  scaled to one column shrinks 12-point text to about 6 points). Markers are 0.7 and lines 0.85 of their full-width
  size there. An unknown name raises `ValueError`.
- `plot_batch_box_metrics`, `plot_batch_component_metrics`, and `plot_sso_comparison_box_component_metrics` gain
  `column` (default `"full"`, which draws exactly the figures of before). `column="single"` draws every batch view,
  and the per-run views, for one column of a paper: 3.4 inches wide with 9-point text, no text below 7 points, and
  markers and lines at 0.7 and 0.85 of their full-width size (caller line options keep theirs). Legends take more
  rows (the method groups of the comparison views stand one above the other), captions wrap at about 65 characters,
  and each figure grows by its legend and caption, so the axes keep their height. The final-value views wrap their
  axis labels, give the measure panel two ticks, and widen the value panels; the Cost key has two tables side by side
  instead of three; `PurityNormalizedMeasure` has two small panels per row instead of three; and the comparison
  final-value rows name the component method "comp.". An unknown name raises `ValueError` before any figure is drawn.
- `plot_sso_comparison_box_component_metrics` returns no figure when no run has a retained iteration, as
  `plot_box_metrics` does for one such run. Before, it drew eight empty figures with the Matplotlib warning "Attempting
  to set identical low and high xlims". The inputs are still validated first: no run, or a per-run label, color,
  marker, or line style count that does not match the run count, still raises `ValueError`.
- `plot_sso_comparison_box_component_metrics` draws runs whose total evaluations are unavailable (NaN or infinite):
  `ComparisonFinal` writes "unavailable" in that row, and the evaluation axes of `ComparisonFinal` and
  `EvaluationsPurityNormalizedMeasure` take their range and unit from the finite counts (0 to 1 in `ComparisonFinal`
  without one). Before, an infinite total beside a finite one raised `ValueError` ("Axis limits cannot be NaN or
  Inf"), and an infinite count labeled the evaluation axis in thousands.
- `plot_box_metrics` and `plot_component_metrics` read the target purity of `GrowthRate` from the options of an
  optimization result (when its growth rate adapts): `target_accepted_fraction=None` now draws the run's own target
  (before: no target), and a caller value that differs from it, or is given for a run without growth adaptation,
  raises `ValueError`. A hand-passed target that the adaptation never used made the growth rule look broken.
  Precomputed metrics keep the old behavior (no options to read).
- Views with one axes over the iterations (and the size-purity path) keep a plot height of 3.2 inches: the figure
  height follows the legend and caption rows, so the plot rectangle does not change between views. Shares of the
  run time use one format in every time view (three significant digits, at most two decimals, "<0.01 %" for a
  positive share below 0.005 %). `NormalizedMeasureSample` names only the first, largest, phase-change, and last
  iterations, each as a callout with a leader to a ring around its point (bare numbers could be read as the number of
  a neighboring point). The kept-fraction line of long runs is solid (a dash pattern broke up on the jagged line).
- Metric views put definitions (of a symbol, a rule, or a count) in a caption block below the axes, so the key above
  the axes stays short; for example `TotalMeasure` defines V_ds there and its right axis reads "normalized measure
  V/V_ds". Dashed before-trimming lines of light items (cyan, yellow) take their darker shade.
- Metric view texts: `GrowthRate` writes "purity at k sets g_{k+1}; purity 1 at k: g_{k+1} = g_k" and defines g for
  component runs too; `NumberLabelSamplePoints` says what a good sample is (meets every performance requirement);
  the kept-fraction line of `TotalMeasureRelativeChange` is dash-dot; the time not attributed to a stage names its
  total and share in the legend; each phase mean of `CumulativeTimeElapsed` takes its own unit; the cumulative
  evaluations use thousands separators; light item lines have a thinner darker casing.
- The metric views explain more of the run:
  - `TotalMeasure` fills the part removed by trimming and writes the final measure above the right end of the axes, with
    a ring on its point. A measure before trimming above five times the largest measure after trimming (an early growth
    step that trimming undoes) is marked on the top edge with its iteration and value; the axis then stops at 2.5 times
    that largest measure, so the rest of the run is not squeezed to the floor. The line and the band keep their
    geometry, clipped at the top edge, and the label starts where the line comes back below the edge. A label beside the curve end covered the curves of long runs. The returned measure is
    written beside the last iteration only when the two differ at three significant digits.
  - `GrowthRate` draws the sample purity that drives the growth rate in a panel below it, with a band of two binomial
    standard deviations of sampling noise around the target purity.
  - `NumberLabelSamplePoints` stacks good (green) and bad (red, hatched) samples when no requirement space is used. It
    stacks the recorded good counts (`number_good_designs`); before, it stacked the acceptable-and-useful counts and called
    them good, so a good but physically infeasible sample counted as bad. Without recorded good counts, the counts are
    drawn as lines with their own names ("acceptable and useful samples").
  - Infinite measures, purities, and times are drawn as unavailable (gaps), not used in arithmetic.
  - `IntervalSizeNormalized` and `ComponentMeasures` name each line at its right end.
  - `NormalizedMeasureSample` draws the size-purity path in iteration order, with direction arrows, milestone iteration
    numbers, and callouts at the first and the last iteration. Its measure axis is logarithmic when the measure spans more
    than a factor of 100, as it often does with many design variables.
  - `IntervalBounds` grows the figure by 1.1 inch for each panel beyond two, so up to six panels stay readable.
  - The final-measure label and the reference label of `TotalMeasure` write numbers outside 0.001 to 10 000 with a power
    of ten, such as 2.37 × 10⁻⁵, instead of `2.37e-05`.
  - When the returned measure (`final_measure`, for example after a final leanness step) differs from the last
    post-trim measure, `TotalMeasure` labels both values instead of calling the last one final.
  - A run without iterations gives no figures. A run without exploration iterations is shaded as consolidation from its
    first iteration. Stage times that were not recorded, or a zero run time, give one line per stage and the cumulative
    run time instead of stacked bars with invented zeros.
  - `TimeElapsed` and `TotalTimeElapsed` name the algorithm stages, merge stages under 2 % of the run time, and show the time
    not attributed to a stage. `TotalTimeElapsed` groups the stages by the rule of
    `TimeElapsed`: a stage of at least 2 % of the run time gets its own row in its stage color. With two or more minor
    stages it gets a second panel: the top panel shows the major stages and the sum of the minor ones ("N minor
    stages", with a second line "and not attributed" when it also holds that time) on one scale, and the lower panel
    splits that sum on its own scale, titled "minor stages (each <2 % of the run), summed in the grey bar above"; both
    panels read "total time over the run". A share that rounds to zero reads "<0.01 %". The time not attributed to a
    stage follows one rule in `TimeElapsed`, `CumulativeTimeElapsed`, and `TotalTimeElapsed`: it is reported once its
    sum reaches 0.1 % of the run time, so the stage times of every view add up to the same run time, and it is never
    counted as a stage. The per-iteration views draw it as a light-grey hatched layer from 2 % of the run time (the
    rule of the minor stages); below that, a note gives its sum, since such a layer is too thin to see. Time-axis ticks share one number of decimals. Each time value takes its own unit (for example 284 µs), and
    durations below one millisecond are given in microseconds.
- The geometry views follow the same look and color roles (green good, red bad, blue for the box or region, grey for
  references):
  - `plot_projection`: requirement violations are red crosses (`requirement_colors` default red, was `"C3"`),
    model-rejected rows dark-grey plus signs (`rejected_color` default dark grey, was `"C4"`), physically infeasible
    rows dark-red open rings (were grey dots, which looked brown under the red crosses), valid rows green dots. Each
    violated requirement has its own mark in the red of bad designs: a cross for requirement 1, then an open triangle,
    square, diamond, and downward triangle (before, every requirement was a cross, so two requirements looked alike). A color
    option of a class mapping (`c`, `color`, `facecolor(s)`, or `edgecolor(s)`) replaces all default colors of
    that class.
    Bad marks are a little smaller and thinner than the good dots, and markers shrink and crosses get thinner above 400
    rows, so dense projections stay readable. The solution box is
    dark blue on a white under-stroke (was black), the color family of a computed result, and lies above the lighter
    grey interval guides. The box and the first guide carry the labels "solution box" and "box intervals", so a legend
    of the axes names them in their drawn styles. The class labels are lower case, as the other legend texts: "good
    design", "valid design", and "violates requirement k" for a requirement without a supplied label (were "Good
    design", "Valid design", and "requirement k").
  - `plot_selective_projection` draws its own figure with the shared style: square panels of about 3.3 inches with the
    same tick rule on both axes, and one legend above all panels. The legend lists good (or valid) designs first and
    leaves out a category without points. Its title gives the number of samples per panel and, for more than two
    variables, says that the other variables are sampled inside the solution box. The legend takes fewer columns
    until it fits the figure width. When a physically infeasible row also violates a requirement or is model rejected,
    the legend title says that a ring around another mark means both. With two or more requirement classes, it also
    says which requirement a bad sample's mark names (the most violated one, or one chosen at random). Fewer projections than `columns`
    take one column each, so no empty panel is left; `plot_options["plot_grid"]` reports the layout used. Default axis
    labels are one-based, `$x_1$` (was `x0`).
  - `plot_component_evolution` draws the region at the start of an iteration as a dashed outline, the grown region as
    a light fill with a hairline, and the trimmed region as a darker fill with an outline, in a square (or cubic) axes
    box. One and two coordinates place the axes at a fixed rectangle (in inches) with the legend in a band above it, so
    the plot keeps its place and size across a series; three coordinates put the legend in a second, empty axes right of
    the surface view, and their drawing notes in a caption below the figure (8.0 inches wide with slices). The region
    after trimming is a lighter fill (opacity 0.32, was 0.4), and not acceptable samples have a thin white edge, so
    red marks on the blue fills keep their contrast. The legend
    title states the rule of the acceptable label for the requirement space of the run (for example "acceptable (the
    trimming label): good performance in requirement space Omega2").
    Acceptable samples are green dots (`acceptable_points_color` default green, was `"C2"`). Not acceptable samples are
    red (`unacceptable_points_color` default red, was `"C3"`), split by the regions after trimming: outside the
    trimmed region of the component (crosses), excluded by the trimmed region of another component (plus signs), or
    inside every trimmed region (filled squares with a dark edge). Before, every not acceptable sample looked the same, so one inside
    the drawn region seemed to contradict the trimming. When the grown and the trimmed region look the same on the
    drawing grid, the legend says "trimming removed nothing visible" instead of naming a grown region hidden under the
    trimmed one. The legend names only the drawn states; its keys copy the drawn artists, and a fill key shows the
    color its region takes, with the drawn fills stacked in drawing order. A color sequence for the samples gives one
    color per sample of its class. One coordinate draws each state as a row of intervals above three sample rows
    (acceptable, not acceptable outside the trimmed region, not acceptable inside it), each named with its count
    (before, all states and samples shared one line); its legend lists only the sample classes. Three
    coordinates draw no region at the start (an invisible surface before) and draw the samples over the surfaces, as
    the legend title states. `scatter_point_size` is 12 (was 40). Labels and titles are one-based: `$x_1$` and
    "component 1, exploration, iteration k = 1".
  - `plot_component_evolution` gains `layout` (default `"separate"`, one figure per component and iteration, as
    before) and `columns` (default 2, so a series of two- or three-coordinate panels stays within about 7 inches). `layout="series"` draws one figure per component with one panel per selected
    iteration (small multiples) and one legend above the panels, so the growth and trimming of a region compare at
    one glance. Saved series figures are named `Component<j>/Iterations`. Two-coordinate panels share both scales:
    only the left column and the bottom panels carry tick labels and axis labels.
  - `plot_component_evolution` gains `slice_panels` (default `True`). A three-coordinate figure adds three
    two-dimensional slices below the surface view, through the center of the trimmed region, with the samples near
    each slice in their classes. Samples drawn over surfaces can look inside a region they lie outside; a slice shows
    membership directly. Cost: six two-dimensional grids per figure (63,001 nodes each with the default step).
    `slice_panels=False` draws the surface view alone, as before. Not acceptable samples inside the trimmed region
    but excluded by another component are open triangles (were plus signs, which looked like the crosses at print
    size), named "not acceptable, inside the trimmed region, excluded by another component". In exploration the
    grown region is "region after growth (before trimming)". A series of three coordinates with an empty grid cell
    puts its legend in that cell. A one-coordinate
    or two-coordinate figure of the first iteration says that no region exists before it. Sample marks are smaller (`scatter_point_size`
    default 8, was 12), and the start region is a thinner mid-grey dashed outline, so the result regions read first. In
    consolidation (no growth) the start region equals the region before trimming, so one key names both. The rule of the acceptable label is written in
    plain words (for example "meets every performance requirement"). Legends of one- and two-coordinate figures
    are anchored at the left margin, with the title at the size of the entries.
  - `plot_candidate_space_1d`, `_2d`, `_3d` and `plot_region` draw in the Tol blue: 3-point intervals (were black,
    2 points), 2-D fills with a thin darker outline, and 3-D surfaces shaded by the direction of each triangle (was
    flat). A 3-D surface is opaque by default (was opacity 0.25), with edges in the face colors that close the seams
    between triangles; a supplied `alpha` draws it translucent without edges.
  - `plot_box` draws in the Tol blue when `color` is `None` (was black).
  - `plot_intervals` shows each design-space range as a light-grey bar with the interval as a blue bar on it. The
    interval values sit below and above the ends of the blue bar, off the path of the guide lines, so a guide never
    crosses a digit. By default (`text_formatting=None`, was `" %.g"`), all values of a figure take the same number of
    decimals and a true minus sign, with a thin white halo on the design-space bar, which is a light grey band as in
    the several-box view. The vertical axis names its quantity (the position in the design space, or the variable value
    without `normalize`), as in the several-box view. When all variables share one design space, the axis shows raw
    values ("variable value"), in the unit of the value labels, so ticks and labels use one unit. **Breaking default:** `plot_corridor` is `False` (was `True`): lines that join the variables
    suggest a relation between them, as the several-box view already avoids. Pass `plot_corridor=True` for the lines.
    The comparison of several boxes draws, per variable, one bar per box
    side by side from its lower to its upper bound, with the end markers of that box, over a light band of the
    design-space range, and keeps the whole normalized range from 0 to 1 in view. Before, it drew a lower and an
    upper line per box across the variables, and the y-axis zoomed in on the data.
- **Breaking:** `plot_batch_box_metrics` and `plot_batch_component_metrics` draw the cross-run views in the shared style
  and replace the view set: `PerformanceComparison-Evaluations` (measure and sample purity over total evaluations),
  `PerformanceComparison-Cost` (last measure against total evaluations, with case labels and the runs that no other
  run beats on both), `PerformanceComparisonFinal` (one row per run), and one
  `OptionSensitivity/<option>/<reference ID>/Sensitivity` figure per option. The views
  `PerformanceComparison-Purity-Measure`, `PerformanceComparison-TotalEvaluations-Measure`,
  `PerformanceComparisonFinal-Purity-Measure`, the 3-D `PerformanceComparison-TotalEvaluations-Purity-Measure`, and
  the six `Sensitivity{All,Individual}{Measure,TotalEvaluations,Purity}` files are removed, with no alias.
- `plot_batch_box_metrics` and `plot_batch_component_metrics` gain `plot_families` (default: all three families).
  It selects the figure families `"individual"` (the per-run views), `"comparison"`, and `"sensitivity"`, as
  `BatchPlotFamily` members or their exact texts. `plot_families=("comparison", "sensitivity")` draws only the cross-run
  views, so a large batch shown without saving does not open about ten figures per run. A repeated family draws once,
  an empty collection draws nothing and returns `()`, and an unknown name raises `ValueError` before any figure exists.
- `plot_batch_box_metrics` and `plot_batch_component_metrics` gain `case_ids` (default `None`, every case). The plots
  draw only the cases with these exact IDs, in case order. An empty selection, an unknown ID, or a bare string raises
  an error. The count and ID checks still run on the full batch, so a selection does not repair a misaligned batch.
- Add `batch_box_metric_series` and `batch_component_metric_series`, with the records `BatchMetricSeriesResult`,
  `BatchMetricSeries`, and `MetricAvailability` and the status `BatchSeriesStatus`. They return the data that the batch
  plots draw, without Matplotlib: per selected case, the measure before trimming (divided by the box measure of a
  component batch when one applies), the sample purity, and the cumulative evaluations as float64 arrays, with
  finite-value masks, a status (`available`, `processed-unavailable`, or `unavailable`), and the termination reason of
  an optimization result as `run_status`. A nonfinite value is unavailable in its mask; it does not raise, and no value
  becomes zero.
- The batch plots leave out a run without retained history (status `unavailable`), also a box run of a component
  batch, and name it in the comparison captions ("omitted (no retained history): <ID>, ..."); reference roles and
  sensitivity groups form over the drawn runs. Before, the plots raised `ValueError` ("cannot plot batch results with
  empty ...") for such a run. A component batch with a box run without retained history and the default box measure
  stage raises `box_result has no retained measure history; supply box_measure_comparison` (before, `cannot plot
  batch results with empty box measure`).
- `plot_sso_comparison_box_component_metrics` draws up to nine views: the new `ComparisonFinal` lists the last
  normalized measure, last sample purity, and total evaluations of each run by name. `MeasureRatioPurity` and
  `EvaluationsPurityNormalizedMeasure` are two-panel views (were a twin-axis view and a 3-D view). `NumberSamples` is left
  out when every run keeps one sample count (the `TotalTime` caption names the counts), and
  `EvaluationsPurityNormalizedMeasure` when all runs share one count. With more than four runs of both methods, the history
  views stack a box block above a component block, each with a grey band of the other method's range. A start peak far
  above the settled values gets a short panel above an axis break. Run names stand at the ends of the histories, with a
  degree sign when the last sample purity is below 1. `PurityNormalizedMeasure` adds one small panel per run (purity 0.9
  to 1, shared scales). Default labels are `box 1` and `component 1`; box runs are dashed lines and component runs solid,
  dotted, and dash-dot lines.
- The batch Cost view labels clusters of overlapping points with letters and lists their members with their last
  measures in a key below the plot; the front key says that it ignores the sample purity. The Sensitivity view of the
  option `growth_rate` marks requested rates that the optimizer clipped (hatched band, "(requested value)" axis, no line
  into those runs). Sensitivity figures are drawn only for a reference with at least one single-option variant.
- The batch Sensitivity views read the options that each run used. `plot_batch_box_metrics` and
  `plot_batch_component_metrics` gain `executed_options` (default `None`), one options record per case of the full
  batch, such as `BatchSsoRun.executed_options`. Without it, they use `result.options` when every result is an
  optimization result. A declared option name that is a field of the record takes its executed value: the total and
  phase iteration limits that run, the resolved phase sample schedules, and the common phase schedule as
  `number_samples`. Before, the views read only the declared case options, so case limits that made two cases run
  alike still showed an option effect. Add `sensitivity_selections`, `SensitivitySelection`, and
  `OptionValueSource`: the selected runs of every Sensitivity view without Matplotlib, with their positions, option
  values, and value source.
- Plots: the Sensitivity axis names the source of its values, `option <name> (executed)` or `option <name> (declared)`,
  and a caption line explains it. A clipped growth rate gives `option growth_rate (<source>, before clipping)`. Before,
  the label was `option <name>`, with ` (requested value)` for a clipped growth rate.
- The batch views match reference IDs exactly: a `reference_id` names a case only when it equals the case ID, as the
  batch runner compares IDs. This holds for the Sensitivity groups, the reference roles, and the reference families
  of the final-value view. Before, the views compared the IDs after `str.casefold`, so `BASE` named the case `base`.
- The end labels of the batch history views name each run by its full case ID. They remove only the role suffix that
  the legend label adds, ` (reference)` or ` (non-dominated)`, and put the degree sign after the whole ID. Before, they
  cut the label at its first ` (`, so the case `base (fast)` read `base`. Figures only; no result signal changes.
- The batch views draw runs whose total evaluations are unavailable (NaN or infinite): such a total draws no point
  and no text, and the evaluation axes take their range from the finite totals (0 to 1, or 0 to 1.15 in the
  Sensitivity view, without one). Before, the final-value and Sensitivity views raised `ValueError` ("Axis limits
  cannot be NaN or Inf").
- The cost view and the many-run color rule keep every run with equal total evaluations and equal last measure as
  non-dominated, because neither run beats the other strictly. Before, only the first of them in case order was kept.
  Tied runs share one point: a front line needs two or more points, and the caption "front of the runs with purity 1:
  <ID> alone" names every tied run of a one-point front.
- The Sensitivity view of `growth_rate` uses one tolerance (relative `1e-9`, absolute `1e-12`) to decide that a run
  started at a clipped rate, both for the line rule (no line into the run, "before clipping" label) and for the
  clipping marks. Before, the line rule used the relative tolerance `1e-5`, so a run whose started rate differed by a
  relative amount between `1e-9` and `1e-5` was marked as clipped but kept its line.
- In every batch view, an open marker means a last sample purity below 1, and reference runs are dark grey diamonds.
- X-Ray domain defaults follow the color roles. A violated quantity defaults to the red of bad designs (`#EE6677`; was
  pure red), also for a workbook violation cell without a resolved fill. The draggable bound lines default to the blue
  of a computed result (`#4477AA`; was `"b"`). `XRayDomain.from_samples` gives its quantities red, purple, and darker
  shades of both (was the Okabe-Ito palette, which includes a green, the color of good designs).
- `plot_box_metrics` and `plot_component_metrics` gain `target_accepted_fraction`, `reference_measure`, and `reference_label`.
  `target_accepted_fraction` draws the target purity of the growth adaptation in `GrowthRate`.
  `reference_measure` draws a known reference measure, such as an analytic optimum, in `TotalMeasure`.
  `reference_label` names that line in the legend; the default is `"reference"`.
  An invalid target or reference measure raises `ValueError`.
- **Breaking:** the distribution is `designoptpy-sso` and the import namespace is `designoptpy.sso`. Before, they were
  `designopt-sso` and `designopt.sso`. No alias keeps the old names.
- **Breaking:** SSO batch tables and `sso_stochastic_options` name every option with the field name of the selected option record,
  `BoxSsoOptions` or `ComponentSsoOptions`, plus `<field>_options` for the keywords of a configured function.
  Before, they used CamelCase names, such as `NumberSamplesPerIteration`, and translated them. The translation table is deleted, so
  each option has one name: for example `number_samples`, `maximum_function_evaluations`, `requirement_space`, and `trimmer_options`.
  The identifier headers are `id` and `reference_id` instead of `ID` and `ReferenceID`, also for generic `run_batch` tables.
  A table header must also be nonblank. Names are exact, and an unknown column fails before model work, also when its cells are blank.
  A field of the other workflow, such as `use_padding` on a box table, is an unknown column; before, some were ignored.
  `BatchCase.from_table` now only selects the table cell rules below; the option names are the same for constructed cases.
- **Breaking:** the `SaveIterationData` column and its value `all` are removed. Each retained array has its own Boolean column,
  such as `save_design_score` or `save_candidate_box_before_trim`.
- **Breaking:** names inside a `<field>_options` cell are the exact keywords of the configured function, such as `slack`, `passes`,
  `mode`, `weight`, `selection_criteria`, `number_candidate_samples`, `steps_per_sample`, and `boundary_refinement_steps`.
  The CamelCase-to-snake conversion and its aliases (`trimming_slack`, `passes_criterion`, `order_preference`, `max_iterations`, and others) are removed.
  A nested configured function takes `<keyword>_options`: `measure_options`, `cut_cost_options`, `component_choice_options`,
  `optimal_choice_options`, and `candidate_sampler_options`; the sampler options stay `sampling_method_options`.
  `selection` values are passed unchanged, so a hyphen no longer becomes an underscore, and `boundary_refinement_steps` takes a plain integer instead of a one-element cell.
  The component alias `sampler` for `padding_sampler` is removed; a component table uses `padding_sampler` and `padding_sampler_options`.
- **Breaking:** enumerated batch values are exact. `requirement_space`, `apply_leanness`, `trimming_passes`, `trimming_order`,
  and the `passes` and `mode` keywords no longer fold letter case. For example, `omega2` and `End-Only` now raise `ValueError`.
- Batch cells follow new value rules. `[]` sets an optional field to `None` and replaces the fixed value, while a blank cell still
  inherits it; `[]` for a field without a `None` setting raises `ValueError`. Before, `[]` raised for every field.
  A one-row or one-column matrix is a vector, so `[2 4]` is a valid schedule; before, it failed validation.
  A one-row cell, such as `{2,4}`, is a flat vector too. Whole numbers inside name-value cells become integers, so `{'maximum_batches',50}` reaches an integer keyword.
- Name-value cells accept one row of alternating names and values, `{'mode','score-ascending'}`, and rows of one name and one value.
  Before, a one-row cell reached the configured function as one positional argument and failed at the first call.
- **Breaking:** Box X-Ray workbooks name each Other Options row with the exact `XRayDomain` field name, such as
  `number_samples_per_plot`, `monitor`, and `maximum_number_of_plots_per_row`. The table of workbook names (`_OPTION_ALIASES`)
  and the normalized name matching are removed. An unknown name raises `ValueError` before its value is read, also when the value is blank.
  `physical_feasibility_columns` replaces `Physical Feasibility Columns`. `evaluator`, `sample_data`, `sampling_method`,
  `performance_deficit_options`, and `physical_deficit_options` are no longer workbook names, because no cell can express them;
  `XRayDomain.configure` still accepts them. A row whose name holds only white space is ignored, as an empty name is.
  Sheet names and column headings are unchanged. `physical_feasibility_columns` also accepts a one-row or one-column cell of names.
- A blank Other Options value or `[]` keeps the value of the supplied `domain_configuration`, and the field default only when
  no domain is supplied. Before, the field default replaced the supplied value, so a supplied
  `optimization_options={'maximum_iterations': 3}` became `None`. The quoted empty text `''` is text and reaches option
  validation; before, it counted as blank. Whole numbers inside a workbook `sampling_options` cell reach the sampler as
  integers, so `{'max_iterations',5}` no longer fails an integer check.
- **Breaking:** X-Ray plot option keys are passed unchanged to Matplotlib, in `XRayDomain.configure`, direct assignment, and workbooks.
  The key normalization and the alias tables are removed. Use the Matplotlib keyword names: for the sample classes `s`, the marker area
  in points squared, `facecolors`, `edgecolors`, `linewidths`, and `color`; for lines `markersize`, the marker diameter in points,
  `linewidth`, and `linestyle`; for labels `fontsize`. Before, a `MarkerSize` diameter `d` became the scatter area `d**2`.
  A file now gives the area directly, so an earlier `MarkerSize` 4 becomes `s` 16. `sampling_options` keys are exact sampler keywords.
  `XRayDomain` and workbook Booleans no longer accept `yes`, `no`, `on`, and `off`. The one-row name-value cell
  `{'color','red','linewidth',2}` is accepted; before, it raised `TypeError`.
- **Breaking:** `parse_xray_workbook` builds the `optimization_options` cell while it reads the workbook. An unknown key or an invalid
  value now raises `ValueError` before any projection or optimization, and the supplied domain stays unchanged. Before, the error
  came from the first optimization.
- Batch tables, `sso_stochastic_options`, and the X-Ray `optimization_options` cell accept `growth_adaptation` as the exact text
  `linear`, `volume`, or `volume-conservative`. The text selects `growth_rate_adaptation_linear`, `growth_rate_adaptation_volume`, or
  `growth_rate_adaptation_volume_conservative`, the same policies as in DesignOptRs. `[]` selects the default volume policy (`None`).
  **Breaking:** `CommonSsoOptions` raises `TypeError` for a `growth_adaptation` that is neither callable nor `None`. Before, such a
  value passed construction and failed at the first growth update, or was ignored when `adaptive_growth` was false.
- Inside `candidate_sampler_options`, `maximum_refill_batch_size` `Inf` means no cap (`None`), as in DesignOptRs. Before, it failed
  at the first sampler call. `maximum_batches` and `maximum_refill_batch_size` are checked when the options are built, so a table
  with `0`, a fraction, or `Inf` for `maximum_batches` fails before the first case runs.
- X-Ray Other Options numbers accept a decimal comma, as the numeric sheets and DesignOptRs do: `monitor` `2,0` is 2, and
  `patch_alpha` `0,5` is 0.5. A comma is always a decimal separator, so `1,000` is 1. Before, such text failed.
- **Breaking:** number text in the X-Ray sheets uses the number token of the shared spreadsheet literal grammar after the
  decimal-comma replacement, as in DesignOptRs. `1d3` is now a number. Python-only forms, such as `1_000`, now fail. A decimal that
  overflows to infinity, such as `1e999`, now fails, and so does a numeric NaN cell. The text `nan` still means not given.
- `marker_colors_criterion` ignores surrounding white space, as `initial_view` does. Both, and the X-Ray Booleans, compare ASCII
  letter case only, as in DesignOptRs. Text that matches only under Unicode case folding, such as `false` written with the long s
  (U+017F), is no longer a Boolean.
- The X-Ray reader reads the optional `Active` column of `Quantities of Interest`, as DesignOptRs does. A false value makes the
  quantity inactive, and a blank value keeps it active. Before, every imported quantity was active, also in a workbook written by
  DesignOptRs with an inactive quantity.
- A violation color text ignores surrounding white space.
- **Breaking:** workbook text cells and batch identifiers follow one rule, as in DesignOptRs. A number gives its shortest decimal
  text without an exponent, so 1e-7 gives `0.0000001` instead of `1e-07`, and a Boolean gives `true` or `false`. A Boolean, date,
  or error cell in `id` or `reference_id` fails, and so does a date or error cell in an X-Ray text column. A numeric
  `Stored Samples` header now names a column; before, the reader ignored it. An Excel batch table also rejects a header that is
  not a text cell, and an error or date cell in any column, as DesignOptRs does; an error cell in an X-Ray `Other Options` value
  fails too.

- New Box X-Ray option `reuse_transposed_pair_samples`, true by default (the workbook uses the same name). A pair `(b, a)` after a pair `(a, b)` then shows the samples of `(a, b)` with the axes swapped, so each unordered pair is evaluated once. Both orientations sample the same distribution: the two plotted variables over the design space and the other variables inside the solution box. The transposed projection is therefore a valid projection, and the matrix view of the X-Ray application costs half the model evaluations. Tradeoff: the two projections are no longer independent samples, so they show the same sampling noise. Seeded runs whose `desired_pairs` hold both orientations of a pair change their samples; set the option to false for separate samples. `XRayWorkPlan.reused_pair_count` counts the reused pairs, and `evaluation_count` excludes them. Stored-data sessions select rows and evaluate nothing, so the option changes none of their rows.
- New Box X-Ray option `initial_view` (`"normal"`, the default, or `"matrix"`; the workbook uses the same name). It selects the first view of the X-Ray application and changes no computation input.
- `XRaySession.evaluate_projections`, `XRaySession.compute_projections`, and `XRayDomain.plan_workload` accept an explicit `pairs` list, such as every ordered pair of a matrix view. The list leaves `desired_pairs` and the freshness of results unchanged. New `XRaySession.restore_projection_result` shows an earlier projection result again, current or not, and `XRaySession.rearranged_result` arranges a result for other pairs without new samples; a missing pair takes the transposed projection of its pair when the option above is on.
- Box X-Ray result freshness compares input values only. `XRayDomain.configuration_snapshot` no longer holds the revision counter, and `XRaySession.is_current` no longer compares it. Before, an edit followed by its reverse, such as a bound changed and set back, left the projections and the optimization result stale although every input matched again, so the X-Ray window still reported changed inputs and a save refused. Every assignment that increments the revision also changes a value of the snapshot, so a real change is still detected. A background result whose domain changed while it ran is still discarded by its recorded revision.
- New `XRaySession.projection_rows_current()` reports whether each retained projection row still holds its current values. It compares every declared input except the design-space and solution-box bounds, because a bound decides only where samples are drawn. The X-Ray window uses it to keep sample selection available after a bound edit.
- New Box X-Ray domain option `maximum_evaluation_batch_size` (default 10,000; the workbook Other Options row uses the same
  name and reads a decimal comma). It bounds the rows of one evaluator call of a model projection.
  `XRaySession.evaluate_projections` and `compute_projections` now default the keyword of the same name to `None`, which uses
  the domain value; an integer still replaces it for one call. Before, only the keyword set the size, so the X-Ray window and
  a workbook always used 10,000. The option is a work setting, not a computation input, so a change keeps every retained
  result current. `evaluation_options` records the effective value, so `reuse_unchanged_projections` copies no pair after a
  change. Tradeoff: fewer, larger calls need more memory per call.
- New `SourceWorkbook` record (in `designoptpy.sso.xray`) and `XRayDomain.source_workbook`. `parse_xray_workbook` records
  the resolved path, the size in bytes, the modification time in UTC with nine fraction digits, and the SHA-256 digest of
  the file bytes, after the size check and before any sheet is parsed. `session_record()` writes it as the key
  `source_workbook` (schema `designoptpy.xray.session.v3`, an added key), so NPZ archives carry it too. The record is
  provenance, not a computation input, so it never makes a result stale. Before, a session did not record which file
  its values came from.
- Result-signal change: an X-Ray workbook whose `Color of points where violated` cell holds the text `none`, in any ASCII
  letter case, now raises `ValueError("the color 'none' draws nothing; choose a visible color")` when it is read. Before, the
  Matplotlib conversion turned `none` into black, so the request for no color drew black violation markers. DesignOptRs
  rejects the text with the same message. The plot option keys, such as `facecolors`, keep `none` as "no paint".
- Result-signal change: a projection that draws samples with nonempty `sampling_options` and no `sampling_method` now raises
  `ValueError("sampling_options requires sampling_method")` before the first draw and before any evaluator call. The rule
  holds in `projection_samples`, so X-Ray model projections, cross-pair batching, `evaluate_selective_projection`, and
  `plot_selective_projection` all apply it. Before, the uniform default draw ignored the options without a report.
  `XRayDomain.configure(sampling_options=...)` and a workbook `sampling_options` row still read without a sampler, so the
  two fields can be set in any order; stored-observation projections and supplied `design_samples` draw nothing and do
  not check. DesignOptRs rejects such options at configuration validation.
- The X-Ray workbook rows `physical_lower` and `physical_upper` accept a one-row or one-column matrix, such as `[-1 -2]` or
  `[0;0]`, one limit per physical measure column. Before, the literal parser gave a `(1, 2)` matrix, and the domain rejected
  it with `physical_lower must be a real scalar or vector without NaN`, so the documented vector form could not be read
  from a workbook. `XRayDomain.configure` keeps its rule: a two-dimensional value still raises there.
- `parse_xray_workbook` and `read_batch_cases` read OpenDocument spreadsheets (`.ods`, the suffix in any letter case)
  without an office program, through the OpenDocument reader of `designoptpy.core.io`. Its preflight checks every sheet
  before python-calamine parses the file, because the parser builds every sheet at once; so a `Stored Samples` sheet that
  `sample_data` replaces, or a second sheet of a batch table, is checked too. An OpenDocument color cell gives its
  background fill (the cell style or its nearest parent style that sets `fo:background-color`), and an error result
  (`calcext:value-type="error"`) fails as an Excel error cell does. A suffix other than `.xlsx` or `.ods` now raises
  `Box X-Ray input must be an .xlsx or .ods workbook`. `XRayResourceLimits.maximum_sheets` applies to `.ods` workbooks too.
- `read_batch_cases` reads tab-separated `.tsv` tables, `.txt` and `.dat` tables with a delimiter detected from the header
  line (tab, semicolon, comma, or vertical bar, counted outside double quotes; a tie selects the earlier one), and the
  Excel templates `.xltx` and `.xltm`, beside `.csv`, `.xlsx`, `.xlsm`, and `.ods`. The new keyword `delimiter` (one
  ASCII character, default `None`) replaces the suffix rule of every delimited-text suffix, for example `";"` for a
  semicolon `.csv` file; with a workbook suffix it raises `ValueError`. A `.csv` file keeps the comma. Another suffix now
  raises `batch tables must be delimited text (.csv, .tsv, .txt, .dat) or workbooks (.xlsx, .xlsm, .xltx, .xltm, .ods);
  save a .xls or .xlsb workbook as .xlsx`; before, the message was `batch tables must be CSV, XLSX, or XLSM files`, and a
  `.tsv`, `.txt`, or `.dat` table was rejected. Limit: a space is never a delimiter, and `.xls` and `.xlsb` stay rejected.
- New `XRaySession.export_results_workbook(filename, *, current=None)` writes the rows of the current projections as an
  Excel workbook: sheet `Results` with the leading columns `projection`, `x_variable`, and `y_variable` and then the
  columns of the CSV table, continuation sheets `Results 2`, ... after 1,048,575 data rows, and a last sheet `Columns`
  with the kind, source name, index, and unit of every column. Nonfinite numbers are the texts `inf`, `-inf`, and `nan`.
  Names and units are explicit text cells, also a name such as `#N/A`. A name or unit with more than 32,767 characters
  after the apostrophe rule raises `ValueError` before anything is written, because an XLSX text cell cannot hold it.
  It has the freshness, destination, and staging rules of `export_results_table`, and it needs the `io` extra. Before,
  sessions exported their rows as CSV only. Tradeoff: writing takes about 20 times as long as the CSV table (about
  0.2 ms per row with OpenPyXL).
- `XRaySession.export_npz`, `export_results_table`, and `export_results_workbook` publish their staged file through
  `designoptpy.core.io.rename_staged`. On Windows, a rename that a virus scanner or the search indexer refuses for a short
  time is retried for up to 1.91 s. Before, one such refusal made the export fail. Other systems and other errors keep
  the single rename.
- Component trimming and leanness reject a rank-deficient hull trial instead of recording unavailable geometry. A trial is rank-deficient when the rows that its hull fit needs (the new inside rows of a mixed-label update, or the merged inside evidence) have at most `d` rows or a numerical affine rank below `d`, with the existing rank test of `ConvexHullRegion.apply_trimming`. Such a trial region is lower-dimensional, with zero measure: the geometry is well defined, but a hull region cannot represent it, so it can never be the best proposal. Before, the trial was dropped and recorded as `arithmetic-unavailable`, which made the search incomplete and the run end `geometry-unavailable`; that label was false. Now the search skips the proposal and counts it, and it stays complete when every other trial is available. The new counts are `ComponentTrimResult.rank_deficient_trials`, `ComponentIterationRecord.trimming_rank_deficient_trials`, and `ComponentIterationRecord.leanness_rank_deficient_trials`; the last record also counts the final leanness. A repeated trial in an anchored pass counts again, as `shortcut_trials` does. `apply_trimming` raises the new `RankDeficientEvidenceError` (in `designoptpy.sso.regions.base`), a subclass of `TrimmingGeometryUnavailableError`, so other callers keep their behavior: evidence refresh, the update of a selected proposal, and a direct `apply_trimming` call still raise or record unavailable geometry. Real fit failures on full-rank evidence (Qhull, `hull-consistency`, facet coefficients outside the floating-point range, an unavailable measure) stay unavailable. `component_trimming_leanness` no longer raises for a rank-deficient proposal. With `fast_trial_membership=True`, the single-fit shortcut now also applies the rank test of the full trial to the new inside rows with their repeats; before, it could give a membership to a trial that the full trial rejects, because repeated rows raise the rank tolerance. With exact trials (the default), a trial that the old rank test rejected is still not ranked, so the regions of ordinary runs do not change; the seeded benchmark runs below gave identical regions. Near the floating-point range the rank test now decides differently: rows that the old test called rank-deficient only because its arithmetic overflowed, such as `0` and `8e307` on `[0, 1e308]`, are now fitted and can be selected, or they report unavailable geometry. With `fast_trial_membership=True`, the single-fit shortcut now leaves such a trial to the full trial, which rejects it, so another proposal can be selected and regions can change. The rank test reports unavailable geometry (`arithmetic-unavailable`), not rank deficiency, when a scaled offset or a singular value overflows, for example for ten rows at `1e308`; for one variable it compares the smallest and the largest value, which cannot overflow, as the DesignOptRs hull does. Seeded runs that ended `geometry-unavailable` only through such trials now continue; with fixed iterations they report the same regions and measures. Runs with convergence checks can now converge where the incomplete search blocked convergence. On a reconstruction of `component_hull_4d` (seeds 0-4), the `arithmetic-unavailable` evidence of seeds 0, 3, and 4 is gone, with 8, 3, and 1 rejected trials and identical final measures.
- `PlanarRegion.sampling_box` no longer raises `ValueError: unit_samples must have box width and lie in [0, 1]` after
  plane-direction growth. Growth moves each stored coordinate optimum to the grown envelope face only up to rounding, so a
  point could lie one rounding step outside, and its unit coordinate was then `-1.1e-16`. Component SSO with planar regions
  stopped on this error, for example on seed 1 of an 8-variable benchmark with four pairs. The placeholder unit coordinates
  of the stored optima are now clipped to `[0, 1]`; the stored points replace them, so no value changes. DesignOptRs
  copies reused points directly, without interpolation.
- Result-signal change: above three coordinates, `ConvexHullRegion.fit` stores one equation row per kept hull facet,
  because `designoptpy.core.geometry.convex_hull` now removes the zero-volume facets of its triangulation (48 instead of
  58 rows for the corners of a four-dimensional box). The vertices, labels, and default scores stay the same, because
  each removed row equals a kept row. With `compute_variant_score=True` the scores change, because a face no longer
  counts several times in the geometric mean of the facet margins. No SSO code changes.
- A `ConvexHullRegion.fit` whose physical volume underflows to zero or overflows keeps its facets and membership, and its `volume` and `measure` are `None`. Before, a normalized fit raised `GeometryUnavailableError` (`arithmetic-unavailable`), so a hull trial on a tiny domain, such as a triangle of physical area 5e-327 on `[0, 1e-155]**2`, was dropped although its membership was valid, and the search reported incomplete geometry. The rule applies with and without `normalize_variables`: in physical coordinates, an overflowing Qhull volume, such as `1e360 / 720` of the six-dimensional simplex with edges `1e60`, gives `None` instead of `ValueError`. A normalized fit forms its physical volume with `designoptpy.core.geometry.box_measure`, so the side-length product cannot overflow before the final value: on `[0, 1e155]**2` the hull area `5e299` stays available although the domain area `1e310` overflows. Normalized volumes can change by two units in the last place, because the product is formed in another order. Only a physical facet coefficient outside the floating-point range still makes the fit unavailable. Component trimming ranks such a trial by its membership. A ranking that reads a measure drops it and records `arithmetic-unavailable`, and a returned region without a measure makes `trim_components` raise `GeometryUnavailableError`, so component SSO keeps its last accepted regions. The final result reports such a region with an unavailable measure instead of its sampling-box measure. Seeded `component_hull_4d` runs are unchanged.
- With `fast_trial_membership=True`, the single-fit shortcut needs prior evidence. Without it (an uninitialized hull or a flat pending box), the full trial is one fit already, and the shortcut skipped no fit, but `shortcut_trials` counted it. The full trial now gives that membership, so the count holds only trials that skipped a fit. Component trimming refreshes the evidence before its trials, so seeded `component_hull_4d` runs are unchanged.
- Hull trial membership is exact by default: `trial_membership` runs the full two-fit trial update and returns `None` for unavailable trial geometry, so the caller records the reason. The single-fit shortcut no longer runs by default, because it can succeed where the preliminary fit of the full trial is unavailable, and the search then reported complete. Component trimming stores a private read-only copy of each stated trial membership per region object and labels, and reuses it for a repeated trial in anchored passes, so a region that returns a reusable buffer cannot change a stored result. Seeded `component_hull_4d` runs give identical regions, evaluated rows, and search signals to the exact two-fit rule. The reuse cuts the median run time to about 0.46 times the median before the reuse; the former default single-fit shortcut took about 0.91 times the new median.
- New `ConvexHullRegion(fast_trial_membership=False)` option and `shortcut_trial_membership` method. When the option is true, component trimming first asks the method: a guarded shortcut that returns the trial labels without a fit (one to three coordinates, automatic or zero `classification_tolerance`, no variant score), then the single-fit shortcut, then the full trial. `ComponentTrimResult.shortcut_trials` and `ComponentIterationRecord.trimming_shortcut_trials` count the trials that a shortcut decided. Tradeoff: `component_hull_4d` runs about 3.3 times as fast (ratio of the median run times) with identical results on the benchmark seeds. The guard assumes an uncertified facet bound of `1024*eps*E`, and a skipped fit records no failure, so a search can report complete where the exact rule reports it incomplete.
- Box trimming computes the boundary moves of each trimming state once (box, inside samples, removal sample) and only applies the anchor filter per pass. One integer product counts the inside, viable, and requested rows of every move. The state cache is used only when at least two passes can run, and it keeps at most 32 MiB of states, with least-recently-used eviction. A stored state keeps copies of its count rows, not views of the product matrix, so it stays within the estimate, and a state larger than 32 MiB is not stored. Results are identical; `box_4d` runs about 3 times, `box_12d` about 2.3 times, and `box_4d_defaults` about 1.7 times as fast.
- One update per trim: planar and corner passes rank from masks and only record their accepted cuts. The selected pass applies them once per region with `trial=False`, so one trim adds one to the redundancy count, and no redundancy program runs for a discarded pass. An update that disagrees with the masks raises `ValueError`, and an unavailable update keeps its region and sets the search incomplete. Retained diagnostics and custom pass choosers read temporary copies. Seeded component runs change, and the default cadence of 5 now means every fifth trim.
- Faster component leanness and planar pruning with the same regions. Leanness decides the individual proposals of a region with exact proposal masks (planar, and corner with `detach_tolerance=0`) from the masks and builds no trial region for them; before, it built and checked a full update for every proposal. The equal-normal rule of `prune_planar_cuts` finds equal normals with one dictionary lookup per cut instead of a comparison with every retained cut. The new default `prune_planar_cuts(..., redundancy_proof="screened")` decides most detailed tests with block-diagonal linear programs and weak-duality bounds; `"per-cut"` keeps one program per test. Paired seeded runs of the drone family example give bit-identical cuts, measures, and purities. With this entry and the next one, the component searches run 22 times (Cinematic, 10+10 iterations, 300 samples) and 46 times (Indoor, 5+5 iterations) as fast. A proposal whose own update is unavailable in floating point is now found only when it is applied, so the component stays unchanged for that rejected row instead of trying the next safe proposal.
- Faster component trimming with the same regions: the row counts of all exact-mask proposals of a component come from one set of column reductions, and single passes no longer store proposals for reuse (4,810 lookups found none in a drone component search, while the stored masks took 853 MB in total). Corner regions classify rows with a running minimum over the coordinates in bounded row blocks instead of one cut at a time, and `prune_corner_cuts` compares a cut only with the retained cuts of its direction. `use_3d_operations` now only selects one block for all rows. Component diagnostics are built without the generic record snapshot, whose type checks took about a fifth of a drone component search. Paired seeded runs give identical cuts and measures; a continuous-area corner search (4 divisions, 500 samples, 15+15 iterations) runs about 2.6 times as fast.
- New `sample_all_feasible(maximum_refill_batch_size=None)` keyword, with the name of `sample_individual_feasible`. A positive cap
  bounds the complete designs of each batch, also the first batch and the largest batch of `adaptive_batch_size`. The default keeps
  every result. The accepted designs and the padding stay a prefix of the proposal stream, so with the built-in uniform sampler the cap
  changes `batches` and the generator end state, not the returned designs.
- `sample_individual_feasible` batches hold `number_samples` proposals, limited by the new `maximum_refill_batch_size` and the budgets. Tradeoff: more membership tests per filled sample at high acceptance, and tolerance of acceptance near `1/1000` instead of `ln(N)/1000`.
- Padding is a prefix of the proposal stream: every rejected row of earlier batches stays, and the final batch stops at its last needed accepted row. The padding count no longer depends on the batch size. Seeded runs that refill change.
- A dropped proposal still blocks convergence, but iteration leanness now runs. Only a trim that kept its regions skips leanness.
- Corner measure is exact when the anchor-coordinate cells fit the new `measure_maximum_cells`, default 100000, and their arithmetic is representable. Otherwise it stays the Monte Carlo estimate. Tradeoff: reported measures and growth inputs shift slightly, with no sampling error for small cell counts.
- A stored planar optimum stays when it satisfies the cuts added since its solve, so an optimum on an earlier plane solves no new program. Sampling boxes can change by rounding.
- A lean box without rows has fraction `None`. The default measure is then unweighted, where it was zero. A custom measure receives `None`.
- A numeric seed cannot converge in its first accepted batch. Only runs with `fixed_exploration_iterations=False` change.
- Add `leanness_orderer`, independent of `trimming_orderer`, with the default ascending order. A custom trimming order no longer changes leanness.
- Growth moves the cuts of a region without evidence, and its anchors become evidence.
- Cheap planar pruning has only the equal-normal rule, and the stronger cut keeps its own position. A cut that retains or excludes the domain gets no special rule. Membership does not change.
- Corner growth uses the domain width and a scaled unit vector, without an absolute floor on a width or a norm. A zero vector stays zero.
- `PlanarCut` rejects a normalization entry at or below zero.
- A box batch without a rejected row makes no trimmer call and reports zero passes.
- `trimming_order` accepts a score of negative infinity. NaN stays an error.
- `make_box_lean` returns early when every inside row is kept.
- Remove `maximum_candidates` from `PlanarTrimmingOptions`, `CornerTrimmingOptions`, and the proposal functions. The `convex_hull` combination cap stays.
- Restore `maximum_candidates` in `PlanarTrimmingOptions`, `CornerTrimmingOptions`, `planar_trimming_candidates`, and
  `corner_removal_candidates`, with the DesignOptRs name and default (`None`, no cap). A proposal call whose count exceeds the cap
  raises `GeometryUnavailableError` with status `work-limit` before any enumeration: `2**dimension` orientations for the complete
  corner search, one for `"away"`, and the selected planar reference rows plus the keep centroid. A call without a keep row still
  returns zero proposals. Bounding-box, hull, planar, and corner regions apply the cap of their options, and component trimming
  records a refused call as an incomplete search. Zero is a valid cap. Before, nothing bounded the exponential corner enumeration.
- New `PlanarRegion(redundancy_rule="exact")` option and `prune_planar_cuts_by_witness` function, with the DesignOptRs name and
  rule. The default `"exact"` keeps every result. The opt-in `"witness"` rule solves no linear program in the detailed check: it
  tests the cuts one at a time against the cuts that are still kept, projects witness rows onto each plane, and removes without
  proof every older cut without a witness; the cuts of the current update stay. A removal also discards the stored coordinate-bound
  optima of `sampling_box`. Tradeoff: a failed witness search proves nothing, so the rule can remove a cut that still bounds the
  region. The region then grows, can accept bad designs, and seeded runs, measures, and statuses can change. Its effect on run
  time was not measured in this package.
- New `PlanarRegion(witness_source="evidence")` option, used only with `redundancy_rule="witness"`. `"evidence"` projects the stored
  definition rows before the update, the update rows, and the current anchors; `"anchors"` projects only the current anchors.
  Tradeoff: the anchors cost less work but usually remove more cuts without proof, so the region grows more.
- New `estimate_measure(evaluation_batch_size=None)` keyword of `PlanarRegion` and `CornerRemovalRegion`, and the last field
  `MeasureEstimate.evaluation_batch_size`. A positive batch size draws and classifies the Monte Carlo rows in batches of at most
  that many rows, which bounds temporary memory. The batches continue one row-major stream, so the estimate, its counts, and its
  intervals are the same for every batch size, bit for bit. The record echoes the request on every return path.
- New `GeometryWorkPolicy.linear_program_tolerance`, default 1e-9 in normalized domain units, a real number in `[1e-10, 1e-3]`.
  It sets the feasibility and optimality tolerances of the convex-distance linear programs of `geometry_change`,
  `geometry_change_evidence`, and `geometry_is_subset`, and the convex containment allowance of `geometry_is_subset`, which was a
  fixed 1e-9. The default keeps every result. Tradeoff: a larger tolerance accepts a containment whose vertices lie up to that
  distance outside the container.
- New `describe_geometry(region, *, policy)` and `GeometryDescription` in `designoptpy.sso.regions`. The function returns the
  normalized description that `geometry_change` and `geometry_is_subset` compare (kind `"box"`, `"convex"`, or `"corner"`, with
  `bounds`, `boundary`, `complete`, and `status`), built with the same steps. An unavailable-geometry error gives an incomplete
  record with its status instead of an exception. Comparisons do not change.
- `LeannessPolicy.END_ONLY` has the value `end-only`.
- `geometry-incomplete` is appended to `termination_reasons`, and it replaces only a lone `iteration-limit` as `termination_reason`.
- Compensation metadata reports `termination`, `attempted_starts`, `attempted_refinements`, `skipped_starts`, and `skipped_refinements` per row.
- Add `ComponentSsoOptions.geometry_change`, as in box mode.
- A family proposal that is not finite records `invalid-design` and keeps the verified start.
- A cancelled inner common-design search ends `clique_compatible_groups` with `stop_reason="cancelled"`. It is not evidence about a subset.
- Every family classification checks a declared `membership_box`, and a contradiction raises `ValueError`.
- A workbook batch table without a named sheet uses its first sheet, not the saved active sheet.
- A non-finite final or design-space measure in postprocessing keeps the completed run. `final_measure` and the matching normalized series are `None`.
- Planar growth moves every cut before the deletion test, and an analytical region without a score function reports the box score, or NaN without a box.
- Component leanness uses evaluated rows only, so padding and shape rows cannot change a cut. Seeded component runs can change.
- `trial_membership` shortcuts are checked against the applied membership, and box-volume factors are validated before broadcasting.
- Enum options accept the member or its exact value only, so `trimming_order` takes `"score-ascending"` but not `"SCORE_ASCENDING"`.
- `XRayOptimizationWorkPlan.hard_deadline_enforced` is removed. It was always false. The in-process worker cannot stop a running evaluator.
- The local exclusion count of a component cut holds only the rows that the cut removes from that component. The default
  ranking gave credit for excluded rows already outside the component, so a seeded component run can trim differently.
- Planar membership adds the terms of each projection `(a - x) @ w` and of its allowance in coordinate order. Before, a matrix-vector
  product chose its summation order from the array shape, so one row could round differently alone and in a batch, and a label near
  zero could flip. Now a deficit depends only on its own row and cut, so exact proposal masks hold in every batch.
  Result-signal change: projections and scores change in their last bits, so seeded planar runs can end with slightly other regions.
  Tradeoff: in measurements on one development computer under load (estimates), the kernel took 0.8 to 2.0 times the former time,
  depending on rows, cuts, and coordinates; the larger ratios occur with many coordinates.
  No faster estimate (one matrix product per call with a floating-point error band) was added: the measurement showed no gain to justify it.
- Corner-removal tests that need only labels (the exact face search of the sampling box, the neighbor redundancy proof, and the
  geometry check of the redundancy proof) compare coordinates instead of forming directed differences. They group the cuts by
  direction pattern and test each cut only on the rows that no earlier cut removed. Labels are bit-identical, so regions,
  measures, counts, and statuses do not change. In the continuous-area example at four divisions (100 samples, 15 iterations),
  the face search took about 0.4 times its former time and the whole study about 0.8 times, on one development computer.
  `CornerRemovalRegion.classify` keeps its scored path, because every caller of the region protocol receives a score.
- Result-signal change: `find_common_design` decides a search miss of planar and bounding-box regions with one linear program
  (`designoptpy.sso.family.polyhedral_intersection`, option `check_with_linear_program`, default `True`). Its Chebyshev center is
  verified like any witness (reason `linear-program`), and a checked Farkas certificate returns `CERTIFIED_INFEASIBLE` with reason
  `linear-program-certificate`. Groups that were unresolved, such as a thin overlap without a retained sample or disjoint regions with
  overlapping boxes, can therefore become feasible or certified infeasible, and grouping and family searches prune supersets of a
  certified group. New option `physical_linear_inequalities` passes an outer linear description of the physical constraint.
  `CommonDesignResult.linear_program` keeps the evidence. Groups that the numerical search already decided keep their witnesses.
- **Breaking:** the assignment orders are spelled `"by-groups"` and `"restricted-growth"` in `iter_assignment_schemes`,
  `all_assignment_schemes`, and `restricted_assignment_schemes`. Before, they were `"by_groups"` and `"rgs"`. The former names
  raise `ValueError`, without an alias, so DesignOptPy and DesignOptRs share one spelling.
- Add `enumerate_assignment_schemes(n_variants, *, order="by-groups", evaluation_budget=None)` and its record
  `AssignmentEnumeration` (`schemes`, `complete`, `stop_reason`, `visited_states`). It enumerates every partition and stops
  before it enters more search states than the budget allows, in the unit of `restricted_assignment_schemes` (a partial
  assignment, counted when entered). A budget stop returns a prefix of the complete enumeration in the same order. Before, the
  eager functions had no work bound, and a prefix of an iterator bounded only the number of returned schemes, without a
  completion status.
- `canonicalize_assignment_with_arrays` accepts gapped group labels, such as `[9, 5, 9]`. The blocks of each companion
  array follow the ascending distinct labels, so a label owns the block of its rank. Before, a label at or above the number of
  distinct labels raised `ValueError` ("group labels must index the supplied array blocks from zero"). Labels `0, ..., k - 1`
  give the same results as before, because their rank equals their value.
- Result-signal change: the caller rows `physical_linear_inequalities` of the linear-program test receive the allowance
  `feasibility_tolerance` plus a rounding allowance `K * eps * (|A_row| @ reach + |b|)`, as the plane rows receive theirs. Before,
  they had no allowance, although the physical check accepts a design that violates such a row by up to the tolerance (hull facet
  rows, for example), so a certificate could exclude a physically feasible design. A system that is empty only by a margin below
  the allowance is now undecided (a search miss) instead of certified infeasible. The documented contract changes accordingly:
  physically feasible designs satisfy the rows within `feasibility_tolerance`, not exactly. `find_common_design` passes its
  `feasibility_tolerance` to the test.
- `polyhedral_intersection` gains `physical_equalities=(E, e)` and `feasibility_tolerance` (default `1e-6`). Equality rows hold
  exactly in the LP, also without inequality rows, and enter the certificate with multipliers of any sign and the allowance
  `feasibility_tolerance + K * eps * (|E_row| @ reach + |e|)`; the rounding factor becomes `(n_rows + n_equalities + d + 3) * eps`.
  An equality row without a free coordinate is dropped when its offset is exactly zero, and otherwise gives an undecided test
  without an LP. An equality system without a solution in the box gives an undecided test without a point.
  `PolyhedralIntersection.equality_count` reports the equality rows. `CommonDesignOptions` gains no equality option.
- `PolyhedralIntersection.minimax_point` keeps the LP point of every optimum, for every decision: the design of smallest largest
  normalized residual, clipped to the common bounds. It equals `point` for an interior decision and is `None` without an LP optimum.
  Before, an empty or undecided test kept no point.
- Result-signal change: `find_common_design` also checks the minimax point of an undecided linear-program test as a witness
  candidate, with the check of every other candidate (membership-signed score at most zero, exact common bounds, and physical
  residuals at most `feasibility_tolerance`). A subset whose test is undecided and whose point passes becomes feasible (reason
  `"linear-program"`, `linear_program.decision == "undecided"`) instead of a search miss, for example two planar regions that touch
  along a plane, or a system that is empty only by a margin below the caller-row allowance. `accept_linear_program_witness` takes the
  same candidate in the early test. Grouping, commonality, and family results can change. The check costs at most one scored row
  and one physical call per undecided test, and it trusts no LP output, so a verified witness cannot be false.
- `CommonDesignResult` gains the keyword fields `pooled_rows` and `pooled_member_rows`: the rows that step 2 of
  `find_common_design` scores, and those of them inside the exact common bounds with a signed score at most zero, counted before the
  physical check. `SearchDiagnostics` gains the same two counters, summed over the common-design searches of a family call. Before,
  the search reported only the scored rows (`evaluations`), so the size of the retained-sample step and its candidates were unknown.
  A `known_designs` matrix with zero rows now gives an empty pool with zero counts; before, step 2 raised `ValueError` from an
  empty ranking, although an empty known-design input is documented as allowed.
- Add `SearchDiagnostics.search_misses: int = 0`: the common-design searches of a family call that ended as a search miss,
  neither a verified witness nor a proof of infeasibility. It is counted with `common_design_evaluations`, so
  `common_design_evaluations - search_misses` is the number of conclusive searches. A reused miss (`reuse_search_misses`) is a
  cache hit and does not count again; a search that an inner cancellation stopped without a witness counts. Before, the number
  of unresolved searches was not reported, and no other field gives it: pruned supersets and, with `store_certificate_core`,
  stored certificate cores enter the memo without a search. No other count, result, or stop reason changes.
- Add `variant_score_policy: DeficitScoringPolicy | None = None` to `component_cumulative_score`, `CommonDesignOptions`,
  `component_product_family_constraints`, `optimize_component_product_family_exhaustive`,
  `optimize_component_product_family_metaheuristic`, and `optimize_component_product_family_metaheuristic_runs`. It sets the
  weights and the good and bad rules (or custom scorers) of the variant score. Before, the family layer always used unit weights
  and the default rules. `deficit_weight` is a scalar or one weight per region of the call (per product variant for grouping and
  family calls); each subset search, witness check, and group coverage column uses the weights of its members, in member order.
  Membership alone still decides feasibility. A policy with `use_variant_score=False`, with a custom `score_function`, with a
  weight width other than one and the region count, or set on the nested options of a family optimization raises `ValueError`
  before any model work. Default calls give the same results as before.
- The nested-options error of the component optimizers names `variant_score_policy` too: "set constraint_function,
  constraint_options, use_variant_score, and variant_score_policy on the family optimization; its common-design search inherits
  them".
- `MetaheuristicFamilyResult` gains the keyword field `final_status`: `"feasible"`, `"certified-infeasible"`, `"search-miss"`, or
  `"empty-family"`, the outcome of the selected assignment. `"certified-infeasible"` needs the memo of the call to store the
  selected assignment without a design. Before, a caller had to infer the outcome from the design and `assignment_results`.
- `optimize_component_product_family_metaheuristic` and `optimize_component_product_family_metaheuristic_runs` accept
  `regions=[]`. They check every input that needs no region and return the empty assignment without a design, zero counters, and
  `final_status="empty-family"`, without any model callback; the runs function returns one such result per generator. Before, they
  raised `ValueError("at least one component candidate region is required")`. The exhaustive optimizers keep that error.
- **Breaking:** `FastForwardEvaluator` raises `ValueError("performance_trusted_range requires a performance model")` or
  `ValueError("physical_trusted_range requires a physical model")` for a trusted range without the model of its group. Before,
  such a range was accepted and had no effect on the default deficit. Reason: an unused input is a defect.
- Result-signal change: `estimate_solution_space_purity` samples component regions one component at a time inside each region,
  so every one of the `sample_count` evaluated designs lies inside the region. Before, it drew complete designs from the joint
  sampling box and kept the few inside every component, so a planar or corner component region got few evaluated designs.
  Component validation counts, purities, and intervals change. A component that cannot be filled within the new `maximum_batches`
  (default 1000) leaves the purity unavailable. The estimate adds `proposal_count`. Box validation does not change.
- Result-signal change: the automatic planar allowance is `max(10, d + 2) * eps * (|a - x| @ |w|)` for `d` coordinates instead of
  `10 * eps * ...`; the witness check of `prune_planar_cuts` and the proposal allowance follow. It bounds the rounding error
  `gamma_(d+1)` of the projection for every coordinate count. Labels with `d <= 8` do not change. For `d >= 9`, a row outside a
  plane by less than about `(d + 2) * eps` times the term magnitude is now inside, so seeded runs with large components can change.

First-release summary. No version of `designoptpy-sso` has been released yet.
This distribution provides Solution Space Optimization (SSO), product-family design, and the Box X-Ray engine.
SSO searches for regions of acceptable designs instead of one optimum. Import it through `designoptpy.sso`.

- Box SSO: `optimize_box` grows and trims a box of designs that the sampled evidence labels acceptable.
  The `rng` keyword is the only source of randomness, and the result records the initial generator state.
- Component SSO: `optimize_components` returns one region per component of a `ComponentLayout`.
  The candidate regions are bounding boxes, convex hulls, corner-removal regions, planar regions, and analytical regions.
- Evaluator adapters: `MappingEvaluator`, `MultiFidelityEvaluator`,
  `FastForwardEvaluator`, and `CompensationEvaluator` implement the core `DesignEvaluator` protocol.
  Per-design evaluation metadata retains compensation costs and multifidelity decisions.
- Result signals: `termination_reasons` keeps every triggered reason in priority order.
  `estimate_solution_space_purity` checks a returned region with fresh samples and reports a Wilson interval.
- Batch studies: `run_batch`, `designoptpy.sso.batch.batch_sso_stochastic_analysis`, and `iter_batch_sso_stochastic_analysis`
  give every case the same starting random state. `read_batch_cases` reads cases from CSV, XLSX, or XLSM tables.
- Product families (`designoptpy.sso.family`): assignment enumeration with work controls, shared boxes, and witness search
  for a common design. A bounded search miss does not certify that no shared design exists.
- Projections and plots: `evaluate_selective_projection` evaluates two-variable projections.
  `designoptpy.sso.plotting` and `designoptpy.sso.batch_plotting` draw them.
- Box X-Ray engine (`designoptpy.sso.xray`): domain configuration, a workbook reader with optional stored observations, sessions with
  result-freshness checks, and CSV and NPZ exports. It runs without a display.
- Optional extras: `io` (workbook reading through `designoptpy-core[io]`) and `all`.
- Requirements: Python 3.12 to 3.14, `designoptpy-core`, NumPy, SciPy 1.12 or later, and Matplotlib 3.11 or later.
- Limits: sampled evidence does not prove that every unsampled design is acceptable.
  A model-based X-Ray projection request admits at most 2,000,000 total samples.
  The supported numeric domain is ordinary engineering magnitudes in double precision.

The [README](README.md) states the method, the options, the result signals, and the resource limits.

### Run records, timings, and leanness diagnostics

- Add `CommonSsoOptions.effective_options()` and the result fields `effective_options` and `evaluator_snapshot`.
  `result.options` stays the request. `result.effective_options` states what ran: the phase iteration limits from
  `phase_iterations()` and their sum as `maximum_iterations`, the phase sample schedules, `number_samples` as the common
  count when both phase schedules hold one constant count, and, with adaptive growth, the clipped initial growth rate.
  Every other field keeps its value, and resolving the record again gives an equal record. Before, a result held only the
  request, so a reader had to repeat the allocation rules to know what ran. The new option `evaluator_snapshot`
  (default `None`) is a function that the run calls once with the evaluator, before the first batch; the result keeps its
  value without a copy. Limit: the effective record restates only a constant common count in `number_samples`; the phase
  fields always state the executed schedules.
- Add `SsoOperationSummary` and the result field `operation_summary`. It keeps the evaluated rows and batches of each phase
  and ten independent flags: exhausted total and phase budgets (reached, or a refused batch), exhausted phase iteration
  limits (a zero limit counts), the consolidation purity of the last batch, the convergence of each phase, an invalid last
  batch, and a trimming search that stopped at a work limit. Before, a cap that refused a batch before it was reached showed
  only in `termination_reasons`, and only when its phase could name the status. Both optimizers fill it, also without
  retained history. Each phase sets only its own convergence flag, so a run that converges in both phases reports both.
  The new field `ComponentTrimResult.stopped_at_pass_cap` (default `None`) states whether the pass cap refused a further
  requested pass. The built-in component trimmer fills it, so a component search that is incomplete only because of
  unavailable geometry does not set the trimming flag, also when it completed exactly `maximum_trimming_passes` passes.
  A custom trimmer without the field counts as stopped at the cap when its incomplete search completed every allowed pass.
- Result-signal change: the X-Ray archive keys `optimization_effective_options` (session record) and
  `optimization_effective_options_json` hold the effective options of the box run (`result.effective_options`). Before,
  they held the requested options (`result.options`), although the keys name the effective options. For example, a request
  with `maximum_iterations=1` now archives the executed phase limits 0 and 1 instead of two unset phase limits. A stored-data
  result keeps its `options`, which are already its effective options.
- Add `FinalizationTimings` and the result fields `finalization_timings` and `elapsed_seconds`. `elapsed_seconds` is the
  wall-clock time of the run. `finalization_timings.total` times the work after the phase loops (final leanness, witness
  check, stop classification, final measures), and `finalization_timings.leanness` times the final leanness with its removal
  order, or is `None` when it did not run. Before, no run-level time existed, and the final leanness ran untimed after the
  last iteration record.
- Add `residual_exclusion_indices` and the property `all_requested_exclusions_removed` to `BoxTrimResult`,
  `ComponentTrimResult`, and the iteration records. The indices are the zero-based rows of the trimming input that
  `residual_exclusions` counts, ascending, so their length equals the count. Box SSO and component SSO compute them also for
  a custom trimmer. Before, only the count existed, so a caller could not find which rejected rows stayed inside.
  **Breaking:** `BoxTrimResult` now inherits `ImmutableArrayRecord`, as `ComponentTrimResult` does: it stores the index
  array as a read-only copy, compares values exactly, and is unhashable. Positional construction and unpacking into the
  box and measure are unchanged.
- Result-signal change: a stage that an iteration did not run has the time `None` in `IterationTimings` (every stage field
  is now `float | None`, default `None`; `total` stays a measured float), and NaN in its row of the `time_elapsed_*` metric
  series. Before, such a stage recorded `0.0`, which read as a measured duration. A recorded `0.0` is now always measured.
  The `IterationTimings` docstring lists which stages run for an accepted or rolled-back exploration batch and for a
  valid, pure, or invalid consolidation batch. A rolled-back or invalid batch no longer runs the convergence test, and a
  rolled-back component exploration batch reuses the measures of the accepted regions instead of measuring them again; for a
  custom component trimmer, these are the measures that it reported. Component `grow` now includes the measurement of the
  grown regions, and the consolidation `measure` includes the pre-trim measure; before, both were untimed.
  `BoxRunMetrics` gains `time_elapsed_trimming_order` and `time_elapsed_leanness`, which `ComponentRunMetrics` now inherits.
  Plots: the timing views (`TimeElapsed`, `CumulativeTimeElapsed`, `TotalTimeElapsed`) stack a NaN stage time as zero seconds
  and leave out a stage that ran in no iteration. Only a stage series that was not recorded (`None` or empty), or a missing or
  infinite time, gives the line fallback. Without this rule, every box run would have lost its stacked bars.
- Plots: the box timing views (`TimeElapsed`, `CumulativeTimeElapsed`, `TotalTimeElapsed` of `plot_box_metrics`)
  draw the `trimming_order` and `leanness` stages, in the order adapt growth rate, grow, generate samples, evaluate,
  label, count labels, measure, trimming order, trim, leanness, convergence check. Before, the box views drew nine
  stages, so the recorded trimming-order and leanness time of a box run read as "not attributed to a stage". The
  component views are unchanged. This changes figures only, not a result signal.
- Result-signal change: a change ratio of `postprocess_box` and `postprocess_components` (measure, interval-size, and
  component-measure ratios, before and after trimming) is NaN where the predecessor is zero, NaN, or infinite, or where the
  quotient is not finite. The first entry is therefore always NaN. Before, a positive value after a zero predecessor gave
  `+inf`, which read as a measured, unbounded growth in ratio plots.
- Add `CommonSsoOptions.leanness_order` (default `TrimmingOrderMode.SCORE_ASCENDING`, the earlier fixed order) and its
  batch column. It selects the order of the iteration and final leanness passes: `score-ascending`, `score-descending`, or
  `random`; a custom `leanness_orderer` receives it as `mode`. `score-ascending-then-descending` raises `ValueError`
  ("leanness_order must give one order: score-ascending, score-descending, or random"), because leanness runs one order.
  Before, the built-in leanness order was fixed to ascending scores. `random` draws from the run generator, so the later
  draws of a seeded run change.
- Add `MeasureOptions` (`number_samples`, `seed`, `confidence_level`, `refresh`, `evaluation_batch_size`; exported from
  `designoptpy.sso` and `designoptpy.sso.regions`), `ComponentSsoOptions.measure_options`,
  `ComponentTrimmingControls.measure_options`, and
  `ComponentOptimizationResult.final_measure_estimates`. Component SSO measures every region (initial, grown, trimmed,
  lean, and final, also inside the built-in trimmer) with `estimate_measure` and these options when the region has the
  method, and with its `measure` property otherwise. `final_measure_estimates` keeps the final estimate of each component
  with its sample count, seed, standard error, and Wilson intervals, or `None` for a box or hull region. Before, component SSO
  used the `measure` property only, so a run could not set its Monte Carlo policy and returned no estimator evidence.
  `evaluation_batch_size` (default `None`, one batch; a positive integer, validated like the `estimate_measure` keyword)
  passes unchanged to every component estimate, so a run can bound the temporary memory of its estimates. Every batch size
  gives the same regions, measures, and statuses; only `MeasureEstimate.evaluation_batch_size` records the request.
  A custom region subclass that overrides only `measure` must now also override `estimate_measure`, and the override must
  accept the `evaluation_batch_size` keyword. A batch name that is a
  field of the option record is now that field, so a fixed component `measure_options` is accepted; before, it was read as
  keywords of the box `measure` function and rejected. Corner regions now compute their exact cell measure once per region,
  as their `measure` property already did.
- Result-signal change: component `i` (zero-based) estimates its Monte Carlo measure with the seed `measure_options.seed + i`
  (default seed 0). Before, every component used the seed 0, so the estimates of different components came from the same
  uniform numbers and were correlated, which biases their product. The estimates of every planar or corner component after
  the first change, and with them the growth updates, trimming decisions, regions, and seeded results of component runs with
  two or more such components. A run with one component, or with components whose measures are exact, keeps its results. The
  `measure` property keeps the seed 0, so for a component after the first it can differ from the run measure within the
  sampling error.
- Add the leanness work counts `ComponentIterationRecord.leanness_combined_updates`, `leanness_per_removal_updates`, and
  `leanness_combined_update_fallbacks` (`None` when the iteration ran no leanness), `leanness_shortcut_trials`, their run
  totals on `ComponentOptimizationResult`, and `ComponentOptimizationResult.final_leanness` (`ComponentFinalLeanness`, exported
  from `designoptpy.sso`). A combined update counts when it runs, also when its check fails; a per-removal update counts
  when it runs at an exclusion, whatever its outcome; after a fallback, the update counts include the discarded pass.
- Result-signal change: the final leanness no longer updates the last iteration record. Its work and evidence are in
  `final_leanness`, and `trimming_geometry_evidence` of the result adds its evidence. The last record's
  `trimming_candidates_proposed`, `trimming_candidates_completed`, `trimming_diagnostics_generated`,
  `leanness_rank_deficient_trials`, `trimming_diagnostics`, `trimming_geometry_evidence`, and `trimming_search_complete` now
  describe that iteration only. Before, they also held the final leanness work. The termination reasons keep their rule.
- Result-signal change: with `defer_leanness_updates=True`, a combined leanness update that is unavailable, or whose
  starting members inside the updated region differ from the rows that the masks keep, makes the pass repeat its exclusions
  with per-removal updates from the same starting regions and return that result. Before, a membership mismatch raised
  `ValueError`, and an unavailable update kept the component unchanged for the whole pass. The repeated pass gives the
  regions, the trial counts, and the unavailable-geometry evidence.
- Result-signal change: with `ConvexHullRegion(fast_trial_membership=True)`, leanness asks `shortcut_trial_membership` for
  each trial of a hull proposal, as trimming does, and counts each answer in `leanness_shortcut_trials`. A shortcut skips one
  or both hull fits, so leanness is faster. Tradeoff: a shortcut does not run the full update, so leanness can report
  complete where full trials would report incomplete, and it can select other cuts, so later iterations can change. A
  region without that option keeps its results; leanness asks it no other membership method.

### Evaluation records and names

- Remove the shared model-work ledger, its public policy/summary/error classes, and `model_work` options and result fields.
  Evaluated-design budgets remain. `save_evaluation_metadata` retains per-design compensation costs and multifidelity decisions.
- Name evaluation records `*EvaluationMetadata` and retained fields `evaluation_metadata`.
  Compensation records now keep full designs, deficits, and the base evaluation metadata.
  Compensation options name valid initial designs, invalid closest starts, A-space order starts, and deficit weights directly.
- Rename projection styles to `valid_options` and X-Ray styles to `plot_options_valid`.
  Projection legends say "valid design" when physical feasibility requirements exist, and "good design" otherwise.
  Compact projections retain the requirement-layout flag, so their legend does not depend on retained raw arrays.
  CSV classifications now distinguish `Valid`, `Bad`, `PhysicallyInfeasible`, and `Rejected`; `is_valid` records the full valid-design rule.
- Rename `XRayWorkPlan.numeric_channel_layout` to `numeric_array_layout`.
- Explain the different fractions used for optimizer box measures, trimming candidates, and final leanness.

### Runtime and stored-data follow-up

- Add `XRaySampleData` and `XRayDomain.from_sample_data` for named stored observations.
  Panels filter the supplied rows without sampling or model evaluation. Quantity and variable reorders preserve column identity.
  A domain accepts one source, and an existing session keeps its source mode.
- Read an optional Stored Samples workbook sheet. An explicit `sample_data` replaces that sheet and its physical-column declaration.
  Blank physical-column declarations mean none; malformed declarations raise an error.
- Stored-data optimization trims the valid-row extent without growth. `XRayStoredBoxResult` retains actual row counts and search completion.
  NPZ archives retain all source rows and panel source indices. Unsampled designs remain untested.
- Add `design_samples` to `evaluate_selective_projection` to evaluate supplied designs once and filter them per pair.
- Add planar and corner `shape_definition` choices. Planar defaults to `none`; corner keeps `extremes-and-anchors`.
  Change planar detailed-check cadence from 1 to 5. Both choices can change seeded searches and region quality.
  Set the earlier options explicitly for the earlier policy.
- Reuse feasible planar coordinate optima, derive shifted-plane masks from one deficit pass, and defer rank tests until vertex feasibility.
  Tighten corner sampling bounds with a bounded face search while retaining the membership envelope.
  Add `sampling_box_maximum_points=100000` and `redundancy_neighbor_count=24`; an incomplete proof keeps safe geometry.
  Detailed-check cadence advances only when an update adds cuts.
  Hull trials skip a redundant fit only when their final inside coordinates are provably identical.
- Replay anchored component trimming from its unanchored prefix under built-in selectors.
  Reuse exact-mask proposals for equal inputs. Custom selectors retain complete passes.
  Pool independent shape contexts for the uncapped built-in sampler; custom and capped samplers retain their per-component calls.
- Add `geometry-incomplete` when an attempted final convergence comparison is unavailable.
  Stronger termination reasons retain priority, and `termination_reason` remains the first recorded reason.
- Remove the constant compensation base-record `status` field. Retained records already describe checked evaluations.
- The real-valued shared options, such as `growth_rate`, `exploration_purity`, and `trimming_slack`, raise `TypeError` for a Boolean.
  Before, Python read `True` as 1, while DesignOptRs rejects a Boolean there.
- An enumerated option text that names no setting raises a `ValueError` that names the option and lists its settings,
  for example `apply_leanness must be the exact text 'always', 'end-only', 'never'; got 'unknown'`.
- `parse_xray_workbook` raises `ValueError` for a workbook value of the wrong type for its option, such as the number `1` for
  `optimization_options`. Before, some of these raised `TypeError`. The supplied `sample_data`, the evaluator of the
  domain (from `evaluator` or from `domain_configuration`), and an inherited `sampling_method` keep `TypeError`: the
  reader checks them first.

### Performance work from the audit of 2026-11-11

These entries come from the performance audit of 2026-11-11 and its update of 2026-11-13.

- `PlanarCut.direction` returns one read-only array that construction computes once.
  Before, each access divided `inward_normal` by `normalization` and returned a new writable array.
  The values are the same. Membership queries, trimming proposals, and growth read the direction of every cut in every call,
  so they no longer divide and allocate again. A caller that needs a writable array copies it.
- `PlanarRegion.expanded` moves each non-redundancy witness by the unit-domain displacement of its anchor instead of
  discarding it. Add `PlanarRegion.move_witnesses_on_growth`, default true, to select this; false restores the earlier
  growth, whose first detailed check proves every cut again. Under plane-direction growth the moved point keeps its distance
  to its own plane and gains slack to the other planes, so it usually still holds. DesignOptRs makes the same default.
  Measured (median): growth plus one detailed check, 62 cuts in 4 coordinates, 67 to 29 ms, with the same retained cuts.
  Result-signal change: every moved point is tested again before use, so the retained cuts are the same in exact arithmetic,
  but a cut within rounding of redundancy can stay where a linear program would remove it. Cut counts, evidence, measure
  samples, and seeded later iterations can then differ at rounding level.
- Add `PlanarRegion.extended_update_proof_reuse`, default false. With true, an update reuses stored proof points beyond the
  reference policy instead of solving linear programs again:
  - `updated` offers the anchor of each new cut as its witness. The anchor lies on its own plane, and a trimming anchor lies between two current members.
  - A chain of updates keeps the coordinate-bound optima of the last solved `sampling_box`, also through updates whose box nobody read,
    and tests them against every cut added since their solve.

  Every point is tested again before use. The default keeps the earlier results.
  Tradeoff: the retained cuts and the sampling box are the same in exact arithmetic, but a cut within rounding of redundancy can stay where a linear program
  would remove it, and a reused coordinate bound keeps the value of its earlier solve. Cut counts, evidence, proposal boxes, measure samples,
  and seeded later iterations can then differ at rounding level.
  Measured (median, same results in each case): growth plus one detailed check, 62 cuts in 4 coordinates, 29 ms with moved witnesses alone and 12 ms
  with both options; three cut-adding detailed updates of 40 cuts in 4 coordinates, 6 to 2 solver calls and 32 to 14 ms;
  the first sampling box after four unread updates in 5 coordinates, 10 to 8 solver calls.
- The screened planar redundancy proof (`redundancy_proof="screened"`, the default) recomputes the weak-duality bound of each later test
  of a joint program after a removal, from the solver multipliers of the cuts that remain. Before, each later test that its point did not keep
  solved its own linear program. The recomputed bound is again a proven lower bound, and it removes a cut only at the threshold plus twice the margin,
  so the retained cuts stay the same unless a solver misses a minimum by more than the margin, the agreement condition of the screened proof.
  Result-signal change: a cut whose own program fails is now removed when its recomputed bound proves it redundant; before, the failed program kept it,
  so later growth can differ in that case.
  Measured: 60 needed and 20 implied cuts in 3 coordinates without witnesses, 21 to 1 solver calls and 87 to 42 ms per proof.
- The screen of the screened proof uses the closed-form box minima when no cut has a witness, for example in the first detailed check after growth,
  and calls no solver. The bounds are the same values.
  Result-signal change: a solver failure on this program, which made every screen bound unavailable, can no longer occur.
  Such a failure is not expected for a program with only box bounds.
- `PlanarRegion.convex_hull` keeps its last completed reconstruction, keyed by `tolerance` and the fixed values, and returns it on a repeated call.
  The region that is current in one geometry comparison is the prior region of the next, so consecutive comparisons reconstruct it once.
  Every call still validates its arguments, and a cap below the stored plane-choice count still reports `work-limit`.
  The returned vertex and facet arrays are now read-only and can be shared between calls; before, each call returned new writable arrays.
  The values are the same. Measured: a repeated reconstruction of 15 cuts in 5 coordinates, 110 ms to 0.04 ms.
- Add the label-only query `contains(samples)` to `BoundingBoxRegion`, `ConvexHullRegion`, and `CornerRemovalRegion`
  (the corner query also takes `include_bounding_box`). It returns the labels of `classify(samples).is_inside` without
  any score. The rejection samplers, the hit-and-run sampler, the Monte Carlo measure, the evidence labels of cut
  regions, the hull evidence merge, and the geometry descriptions now read labels through it for these three exact
  classes, and for planar regions (see the `PlanarRegion.contains` entry below). Subclasses and custom regions keep
  `classify`. Labels do not change. A one-row corner query
  takes about one sixth of the time of `classify`.
  Result-signal change: on this label path, errors that only the score arithmetic raises no longer occur. A row far
  outside a box no longer raises the score-range error of `Box.classify` (a normalized violation that is not finite);
  it is labeled outside. The errors of a hull `variant_score_policy` no longer occur when only labels are read.
- Add `keep_only_defining_evidence: bool = False` to `BoundingBoxRegion` and `ConvexHullRegion` (fields and `fit`
  keywords). Before, a full update of these regions kept every earlier evidence row, so the merge, the refit, and the
  record grew with every iteration. With the option, a full update keeps only the rows that define the fit: the inside
  coordinate extrema and the face-support rows of a box, and the vertices of a hull. In a 30-update example with
  200 rows per update, the evidence fell from 6040 rows to 12 (box) and 42 (hull), and one update from 2.5 ms to
  0.8 ms (box) and from 32 ms to 5 ms (hull). Tradeoff (solution quality): a later mixed-label update can no longer
  keep an earlier interior row, so a box can shrink and hull facets can move, and the relaxed sampling box of a
  positive `sampling_box_slack` and `plot_envelope` see fewer outside rows. The default keeps every row.
- Add `adaptive_batch_size: bool = False` to `sample_individual_feasible` and `sample_all_feasible`. Before, every
  batch of the individual sampler held the full request, and every batch of the joint sampler held only the designs
  still needed. With the option, both samplers keep their first batch and size each later batch by one rule: the
  proposals expected to fill the remaining need at the acceptance fraction observed so far, at most the first batch.
  In examples, the individual sampler at 90 percent acceptance tested 1134 instead of 2000 proposals, and the joint
  sampler at 0.8 percent joint acceptance needed 115 instead of 694 batches. Tradeoff: seeded draws,
  `attempted_count`, `batches`, and the point of a sampling limit change; the individual sampler can need more
  batches. The default keeps the present batches. The `random_sample` function of `designoptpy.core` has the same
  option and rule.
- The evidence merge of a built-in box or hull region tests only the earlier rows that are still labeled inside
  against the new mixed-label fit. Before, it tested every earlier row, although a row labeled outside stays outside.
  Merged rows and labels do not change. In a hull example with 1540 evidence rows and 77 inside rows, one trial
  membership fell from 14 ms to 5 ms.
  Result-signal change: a facet-projection error on an earlier row labeled outside no longer occurs.

- `trim_components` with `retain_diagnostics=True` measures only the cut history of the selected pass.
  Before, every selected cut of every pass built its temporary region and measured it at once, and the
  history of a discarded pass was then dropped. Now a retained record measures its cut on first read,
  and the search reads the selected history before it returns. The returned history holds the same values.
  A custom pass chooser receives pass records whose diagnostics measure on first read.
  An invalid measure of a custom region in a discarded pass no longer raises `ValueError`.
  A planar trim of two 2-D components with 400 rows and four passes took 0.5 s instead of 2.7 s.
- Add `ComponentSsoOptions.maximum_reused_samples` (default `None`, no cap) and its batch key.
  With `reuse_previous_samples=True`, the reused rows accumulate over the consolidation iterations,
  so the trim cost of an iteration grows with its index. A cap `k` keeps only the newest `k` reused rows
  before each batch is appended. `Inf` in a batch table means no cap.
  Tradeoff: fewer reused rows give each cut and each leanness and witness check less evidence, so the regions,
  the record counts, and the final status can change. The default keeps every reused row, as before.
  The documentation of `reuse_previous_samples` now states that the reused rows accumulate.
  A planar run (100 samples, 3+8 iterations) took 5.5 s with a cap of 100 instead of 13.9 s without a cap.
- Add `ComponentSsoOptions.defer_leanness_updates` (default `False`) and its batch key.
  By default, leanness applies the safe cuts of each removed row in one full region update per row and component.
  With the option, a region with exact proposal masks (planar, and corner without anchor detachment) collects its cuts
  and gets one update per pass, as trimming does. The masks decide the same cuts, so every evaluated row keeps its membership.
  Tradeoff: the redundancy count advances once per pass, so the detailed redundancy proof runs less often and regions keep
  more redundant cuts. The stored cuts, the evidence, and the Monte Carlo measures can differ, and so can later iterations.
  An unavailable update keeps the component unchanged for the whole pass, without the fallback to the first safe cut.
  In a planar run with 300 samples (4+3 iterations), leanness took 3.0 s instead of 10.8 s and the run 13.0 s instead of 16.6 s,
  but the final regions kept 484 and 466 cuts instead of 131 and 358. A run with 100 samples showed no gain.
- Add `ComponentSsoOptions.fast_leanness_diagnostics` (default `False`) and its batch key.
  With `save_trimming_diagnostics=True`, leanness builds one full region per retained cut of a planar region,
  and at a redundancy-cadence opportunity each of these copies repeats the detailed redundancy proof.
  With the option, these copies are trial copies that skip the proof, as the trial copies of trimming do.
  The search keeps the same regions when every proof completes. Tradeoff: a stored diagnostic measure can differ slightly,
  because a copy can keep a redundant cut, and the unavailable-geometry evidence of a copy, which can make the search
  incomplete, can differ in rare floating-point cases. Corner regions keep their detailed pruning for trial copies.
  Planar leanness with diagnostics on 400 rows took 4.3 s instead of 6.0 s.
- Add `ComponentTrimmingControls.measure_regions` (default `True`). With `False`, `trim_components` returns NaN
  in `component_measure` instead of measuring its regions. A custom component trimmer always receives `True`.
- Component SSO no longer measures the trimmed regions when iteration leanness replaces their measures: with the built-in
  trimmer, `apply_leanness=always`, and `save_trimming_diagnostics=False`, the trim skips its measures, and the iteration
  measures the trimmed regions only when the leaner regions have no measure. The trimmed regions are planar or corner
  regions with ten Monte Carlo samples per trimming row, padding rows included, so this removes the largest measure of the
  iteration. The component capability check now only looks up `measure` and no longer computes it; it still reads
  `sampling_box`, so the stored linear-program optima and the Monte Carlo draws stay the same. Default settings give the same
  regions, measures, and statuses. In a planar run (300 samples, 1000 padding rows, 4+3 iterations), 14 of 36 Monte Carlo
  estimates of planar regions were removed.
  Result-signal change: when a trimmed region has no measure, for example a fitted hull whose volume underflows, but the
  leaner regions have measures, the iteration now accepts the leaner regions. Before, it kept the last accepted regions
  and reported an incomplete trim. When the leaner regions have no measure either, the iteration still keeps the last
  accepted regions and reports the incomplete trim.
  A custom region whose `measure` property raises `AttributeError` now passes the capability check and raises when it is measured.
- Add `step_size`, `maximum_grid_points`, and `membership_batch_size` to `plot_component_evolution`.
  Before, every drawn region used the fixed `plot_region` grid (1,002,001 nodes in two dimensions), and a grid key
  reached `plot_region` only as an undocumented entry of `initial_options`, `grown_options`, or `trimmed_options`.
  Now one documented control sets the grid of every drawn region. The defaults keep the earlier grid.
  A grid key (`step_size`, `maximum_grid_points`, `membership_batch_size`, or `coarse_factor`) in a state option
  mapping now raises `TypeError` before any figure is made, for every region dimension; pass the keyword instead.
  Tradeoff: a coarser step is faster (two components, three iterations: 3.1 s at the default, 0.32 s at 0.004),
  but it can miss narrow features and move a curved boundary by up to one grid step.
- `scipy_compensation_optimizer` keeps the evaluation of every distinct point of one solve, not only of the latest point.
  Before, the objective-gradient loop and each constraint-Jacobian loop of SLSQP evaluated the same finite-difference
  points again. Now `evaluate_b_space` runs once per distinct point. The solver path and the result do not change for a
  deterministic model. The reuse assumes a deterministic model; `noisy_repeats=True` still evaluates every query.
  Result-signal change: a direct caller sees fewer `evaluate_b_space` calls (two B variables with one physical
  requirement: 56 to 18 calls in one solve). `CompensationEvaluator` counts do not change, because it already reused
  exact points of one A row.
- Add `workers` (default 1) to `iter_batch`, `run_batch`, `iter_batch_sso_stochastic_analysis`, and `batch_sso_stochastic_analysis`.
  Before, the cases always ran one after the other. Now a larger value runs up to that many cases at once on threads.
  The default keeps the serial loop on the calling thread. Records keep the input order, each case keeps its own
  generator copy, and the earliest failing case in input order raises. The SSO study functions require
  `evaluator_factory` for more than one worker, because an evaluator can keep state.
  Tradeoff: threads share the global interpreter lock, so they save time only for a model that releases it
  (eight box cases with a 20 ms lock-free model: 3.4 s serial, 2.1 s with four workers; a cheap NumPy model gained
  nothing). Progress messages interleave, and wall-clock diagnostics grow under contention.
- Add `start_batch_row_metadata` (default `None`) to `CompensationEvaluator`. It is a per-row metadata adapter that
  receives the metadata of one base-evaluator batch and a row index. With the adapter and
  `do_not_optimize_if_initial_is_valid=False`, the evaluator evaluates all unique starts of one A row in one
  base-evaluator call instead of one call per start, and each start keeps the metadata of its row.
  The default keeps one call per start. The option requires a row-independent base evaluator; then selections, scores,
  and `number_of_evaluations` do not change. Measured: 200 A rows with 21 starts each and a 0.2 ms fixed cost per call:
  4,200 calls in 2.24 s become 200 calls in 1.37 s. A batch that raises fails all its starts.
- Add `reuse_trimmed_grid` (default `True`) to `plot_component_evolution`. Before, the initial region of iteration `k`
  classified its grid again, although the figure of iteration `k - 1` had drawn the same region object as its trimmed
  region. Now a two- or three-dimensional state that draws the same region object as the state before it reuses
  that classified grid. The drawn geometry does not change for a deterministic `classify`, as for every built-in region.
  `False` classifies every state again, for a region whose classification can change between calls.
  Measured: two 2-D components, three iterations: 3.23 s without reuse, 2.28 s with reuse.
  The 2-D and 3-D renderers now run as two private steps, grid classification and drawing.
  A slice key (`dimensions` or `fixed_variables`) in a state option mapping now raises `TypeError` before any figure
  is made, for every region dimension. Before, `plot_region` drew the requested slice, but the axes, limits, and
  labels of the figure still showed every component coordinate in component order.
- Add `batch_across_pairs` (default `False`) to `evaluate_selective_projection` and `plot_selective_projection`.
  Before, every pair made at least one evaluator call. Now `True` draws the rows of all pairs first, in pair order,
  evaluates them in batches that span pairs, splits the evaluated rows by pair, and classifies each pair by itself,
  so a scoring policy receives the rows of one pair. An empty pair selection returns an empty tuple, as in the default.
  The default keeps one pair at a time. The option requires a row-independent evaluator. Tradeoffs: with the
  `"random"` marker criterion the random stream and the markers change; the metadata of a pair becomes a row slice of
  the combined evaluation, and every pair refers to one shared read-only record of the combined metadata
  (`source_evaluation_metadata`); the rows of all pairs are in memory at once. Measured with 8 variables (28 pairs of
  3,000 rows): 28 calls become 9; with a 5 ms fixed cost per call, 0.18 s become 0.10 s; a cheap NumPy model gains
  nothing. `plot_selective_projection` records the option in `evaluation_options`, so the recorded options and the
  initial generator state repeat a batched plot. The rows of a custom sampler are copied at each call, so a sampler
  that fills one output buffer again keeps the rows of each pair. The X-Ray domain option `batch_across_pairs` is the
  session form of this keyword.
- Result-signal change: the `"random"` marker criterion draws from a separate marker stream in
  `evaluate_selective_projection`, `plot_selective_projection`, and the X-Ray session (`compute_projections` of model
  and stored sources, and `compute_relabeled_projections`). Before, the random markers were drawn from the sampling
  generator: each marker draw moved the samples of the later pairs, so the samples depended on the marker criterion,
  and the markers depended on `batch_across_pairs`. Now the private `marker_generator` draws one seed from a copy of
  the run generator before its first draw and starts the marker stream from that seed. The sampling generator does
  not advance, and the recorded `initial_rng_state` (for a relabel, its relabel state) repeats the markers. With a
  sampler that draws only from the run generator, the samples equal those of the `"worst"` criterion, and the
  markers are the same with and without `batch_across_pairs`. Seeded random markers differ from earlier runs, and so
  do the samples of the second and later pairs of a per-pair run with the `"random"` criterion. The `"worst"`
  criterion is unchanged. `evaluate_projection_pair` takes the new required keyword `marker_rng`, and the third
  parameter of `classify_projection_evaluation` is renamed `marker_rng`. Limit: a seed derived from the sampling
  generator does not prove statistical independence of the markers from the samples.
- Add `coarse_factor` (default `None`) to `plot_candidate_space_2d`, `plot_candidate_space_3d`, `plot_region`, and
  `plot_component_evolution`. Before, every grid node was classified. Now a positive integer `f` classifies every
  `f`-th node per axis first and refines only the coarse cells whose corner labels differ, and their neighbor cells;
  every other node takes the common label of its coarse cell. The default keeps the full classification.
  Tradeoff: the drawn region can miss a hole, an island, or a thin part narrower than `f` grid steps.
  Measured with a two-cut polygon: 2-D default step, `f=10`: 1,002,001 rows in 0.27 s become 99,778 rows in 0.08 s;
  3-D step 0.02, `f=5`: 132,651 rows become 75,863 rows, but the surface extraction dominates the time there.
- Remove `physical_scoring` from `CommonSsoOptions` (so from `BoxSsoOptions`, `ComponentSsoOptions`, and their batch
  table keys), `label_evaluation`, `classify_projection_evaluation`, `evaluate_projection_pair`,
  `evaluate_selective_projection`, and `plot_selective_projection`. Before, these computed a full physical score and
  discarded it; only the label was used. Now the physical feasibility label comes from `designoptpy.core.deficit_labels`:
  after the NaN check, a row is physically feasible when every physical deficit is at or below zero. Labels and results
  do not change. A caller that passes the removed keyword or batch key gets an input error; there is no alias.
  Result-signal change: an invalid physical weight or scorer, a raising physical scorer, or a nonfinite physical score
  no longer raises an error in labeling, because no physical score is computed. `CompensationScoring` keeps its
  physical weights for the solver constraints, and `score_threshold_decision` keeps its physical scoring.
- Add `adaptive_batch_size` (default `False`) to `estimate_solution_space_purity`. Before, every component batch held
  `sample_count` proposals, also when few designs were missing. Now `True` sizes each batch after the first from the
  missing designs over the observed acceptance fraction, plus ten percent, at most `sample_count`; a batch after zero
  acceptances keeps `sample_count`. `maximum_batches * sample_count` is then the proposal budget of each component.
  Tradeoff: the draws stay uniform in the region, but the generator consumes other values, so a seeded result and
  `proposal_count` change. Measured with two components at about 98 percent acceptance and 2,000 designs: 8,000
  proposals become 4,086.

- Add `reuse_observations: bool = True` to `optimize_component_product_family_exhaustive`,
  `optimize_component_product_family_metaheuristic`, and `optimize_box_product_family_exhaustive`.
  Before, every solver request of a cost subproblem classified every group block and called `constraint_function` for every block,
  although a finite-difference step changes one coordinate and so repeats every other block.
  Now each group keeps its recent blocks, and a repeated block reuses its score and residuals (exact observation reuse).
  Results are bit-identical for deterministic regions and callbacks.
  Result-signal change: `constraint_function` and `classify` run fewer times. For `G` groups of `d` coordinates, one finite-difference
  constraint Jacobian evaluates each group block about `d + 1` times instead of `G * d + 1` times.
  Set `reuse_observations=False` for a model that can change between calls.
- With `reuse_observations=True` (the default), the checks of the start and the proposal of a family cost subproblem, and of the
  score search of `find_common_design`, read the cost and the residuals that the solver observed at the same design bits.
  Before, these checks called every callback again, independently of the solver, and the default SciPy optimizer also evaluated
  the cost once more at its result. One `family_constraint_function` call per design now also serves both its inequality and its
  equality part. Region membership and the tolerance tests still run fresh. Results are identical for deterministic callbacks.
  The memo stores its own copies of the residual arrays, so a callback that writes every result into one output buffer cannot
  change a stored observation.
  Result-signal change: cost, constraint, and family constraint callbacks run fewer times. `reuse_observations=False` restores
  fully independent checks.
- Add `reuse_search_misses: bool = False` to `optimize_component_product_family_exhaustive`,
  `optimize_component_product_family_metaheuristic`, and `CliqueSearchOptions`.
  Before, every query of a group whose witness search missed ran the complete search again, also when the search is deterministic.
  With the option, a later query in the same call returns the stored miss. A cancelled search is never reused.
  The miss still prunes nothing and stays out of `subset_results`. It counts in `cache_hits`, so `common_design_evaluations`
  and `design_point_evaluations` fall. Tradeoff: a stochastic score optimizer or caller finder loses its retries and can find fewer
  witnesses, so the default stays off.
- Add `CommonDesignOptions.reuse_observations: bool = True`.
  Before, the score search of `find_common_design` classified a design for the objective and again for the inequality at the same
  solver point, and the result steps scored the returned design once more.
  Now one search scores each distinct row once and reuses the stored scores. The membership check of the verification still classifies again,
  and `cancellation` is still checked before every solver request and every check.
  Witnesses, scores, reasons, and outcomes are identical for deterministic regions and score functions.
  Result-signal change: `CommonDesignResult.evaluations` and `SearchDiagnostics.design_point_evaluations` count only the rows that
  were actually scored, so they fall, and a custom `score_function` runs fewer times.
  The component optimizers pass their `reuse_observations=False` on to the built-in search.
  Set `reuse_observations=False` for a model that can change between calls.
- The witness check of a subset search classifies the witness once for the membership test and the default score, and reuses the
  common bounds that the built-in search computed. The bounds of a caller-supplied finder are computed again as before.
  When a claimed witness both lies outside a member region and makes another region raise an error, that error now comes first.
- Add `CommonDesignOptions.linear_program_before_score_search: bool = False`.
  Before, a subset without a retained witness always ran the complete score search, and only then the linear program that can
  prove it empty. With the option, the linear program runs first; a certificate returns `CERTIFIED_INFEASIBLE` at once, and other
  decisions continue with the score search, which reuses the test. It needs the default `score_optimizer` and no `cancellation`.
  Certified outcomes, reasons, and certificates stay the same; `evaluations` and `design_point_evaluations` fall, and `evidence` is `None`.
  Tradeoff: caller rows in `physical_linear_inequalities` that wrongly exclude a physically feasible design make the early
  certificate win where the score search could find a witness, and a subset that the score search decides pays one linear program more.
- Add `CommonDesignOptions.accept_linear_program_witness: bool = False`, which requires the early test.
  It returns the verified Chebyshev center of the early test with reason `"linear-program"` instead of running the score search.
  Tradeoff: the witness is the center of the largest inscribed ball, not the design with the best score, so witnesses, scores,
  and the starts of later cost solves change.
- Add `PolyhedralIntersection.core`: for an empty decision, the positions of the regions that carry the certificate.
- Add `CommonDesignOptions.store_certificate_core: bool = False`.
  Before, a linear-program certificate was stored for the queried subset only, so another superset of the same small empty core
  still ran a complete search. With the option, a family subset search proves the core again with its own common bounds and the
  same caller rows, and stores a checked core certificate, which prunes every superset of the core.
  Result-signal change with the option: a superset whose own search would end as a search miss is reported certified infeasible
  (`"certified-infeasible-subset"`), so an exhaustive assignment can lose its cost solve from the midpoint; `subset_results` and
  `cache_entries` gain cores that no traversal requested; `failed_superset_prunes` rises; and `common_design_evaluations` and
  `design_point_evaluations` fall. A core whose new test does not certify it costs one linear program and stores nothing.
- Add `AssignmentGeneticOptions.reuse_elite_costs: bool = True`.
  Before, the genetic assignment search called the objective again for every elite, although an elite is an unchanged copy.
  Now each elite keeps its cost. Costs, history, selection, and the random stream are unchanged for a deterministic objective.
  Result-signal change: `AssignmentGeneticOutput.evaluations` falls by `elite_count` per generation, for example from 1,010 to 910
  objective calls with the default options. Set `reuse_elite_costs=False` for an objective that can change between calls.
- Add `keep_solver_output: bool = True` and `keep_evidence: bool = True` to `optimize_component_product_family_exhaustive` and
  `optimize_box_product_family_exhaustive`. Before, every candidate kept the raw SciPy result and the check records of its start and
  proposal, and memory grew with the processed assignments. With the options off, `output` and `evidence` are `None` in the
  candidates and in the per-call memo; designs, costs, and statuses do not change. For example, the retained memory of a box
  enumeration of seven variants and two components falls from 2.5 MB to 0.7 MB.
- Assignments with a certified-infeasible group now share one read-only `SubproblemResult` record instead of a new equal record
  each. `SubproblemResult` compares by identity, so two such candidates now compare equal.

- Result-signal change: `XRaySampleData` declares `configuration_snapshot()`. A configuration capture of a stored-data domain
  now holds the row count, the column counts, the column names, and one SHA-256 digest of the exact stored bits.
  Before, each capture hashed every stored array again through the record fields. The digest is computed once at
  construction. To keep it equal to the values, the stored arrays now keep their elements in immutable `bytes` objects:
  enabling writes on them, or on their views, raises `ValueError`. Before, a caller could enable writes and edit the arrays.
  A copy restored by `pickle` or `copy.deepcopy` holds ordinary read-only arrays, so each capture hashes them again.
  The capture text in `session_record()` and in the archives changes form; old session files need not match.
  Freshness statuses do not change. With 200,000 rows and 8 variables, one capture drops from 16.7 ms to 0.5 ms.
- `XRaySession.result_configuration_status` and `XRaySession.is_current` accept `current=`, a capture of the domain.
  Several checks of one event can then share one capture. `result_configuration_status` captures nothing when no producing
  record exists, because the status is then unavailable for every input. `session_record()` captures once for its four
  freshness fields. The statuses do not change.
- `XRaySession.compute_optimization` accepts `cancel_requested`, a zero-argument function, as `compute_projections` does.
  It is checked before the optimization, before each evaluator batch of a model optimization, and after the optimizer
  returns. True raises `XRayEvaluationCancelledError`. The default `None` keeps the optimization unchanged.
- `XRaySession.export_npz` accepts `compressed=True`. False writes the archive with `numpy.savez` instead of
  `numpy.savez_compressed`: the members and values are the same, and the file is larger. For 200,000 rows of 5 variables
  and 3 quantities, the write takes 0.05 s instead of 1.0 s, and the file grows from 18.3 MB to 26.3 MB. The default
  keeps the compressed archive.
- `geometry_change` returns exactly zero for two equal convex vertex descriptions, after the `maximum_linear_programs` test,
  and solves no linear program. Before, it solved one program per vertex in both directions and returned the largest
  optimum, which is zero only up to the solver tolerance. Both `geometry_change` and `geometry_is_subset` also skip the
  program of a source vertex that equals a target vertex, because its distance is exactly zero. The budget still counts
  every planned vertex, so work-limit statuses do not change. The final geometry evidence of a component run compares
  each returned region with itself and now takes this path. Measured: a hull with 54 vertices in 3 coordinates compared
  with itself, 314 ms to 1.9 ms; compared with a hull that shares most of its vertices, 343 ms to 19 ms, with the same value.
  Result-signal change: the change of equal descriptions is exactly 0.0 instead of a solver-noise value, and a solver
  failure on a skipped program can no longer make the comparison report `arithmetic-unavailable`.
- Add the label-only query `PlanarRegion.contains(samples, include_bounding_box=True, *, distance_to_plane_tolerance=None)`.
  It returns the labels of `classify(...).is_inside` without any score, and the label readers of the regions package now
  use it for planar regions too. It tests the cuts only on the rows inside the selected box. It then tests the cuts in
  stored order, in chunks, and drops each row at the first chunk that removes it (an early stop). The first chunk holds
  32 cuts, each later chunk twice as many, and every chunk at least 8,192 row-cut pairs. A chunk with a projection that
  is not finite is retested one cut at a time, so each row stops at its first removing cut. Labels do not change, because
  each deficit has the same bits in any chunk. Measured (median, uniform rows in the unit cube, tangent cuts of a ball):
  one row with 20 cuts in 3 coordinates, 218 to 22 microseconds; 200 rows with 100 cuts in 4 coordinates, 834 to
  300 microseconds; 4,000 rows with 100 cuts in 4 coordinates, 16.4 to 4.1 ms.
  Result-signal change: on this label path, errors that only the score arithmetic or skipped projections raise no longer
  occur. A row far outside the envelope no longer raises the score-range error of `Box.classify`, the errors of a
  `variant_score_policy` no longer occur, and a cut projection that is not finite no longer raises
  `GeometryUnavailableError` for a row outside the selected box or for a cut after the first removing cut of a row.
  Such a row is labeled outside.
- Add `batch_chains: bool = False` to `sample_set_hit_and_run`. Before, the chains of a component advanced one after
  the other, and every attempt made its own one-row direction draw, box-ray search, membership calls, and proposal box.
  With the option, all chains of a component advance together in rounds: one direction call, one chord search with one
  membership call per bisection round, and one proposal test serve every chain that still needs its current transition.
  Each chain keeps its transition and retry rule, so the sampling distribution is the same; `attempted_count` still
  counts drawn directions, and `batches` counts chains. It requires the default chord locator, because a
  `boundary_locator` takes one point per call; the combination raises `ValueError`. Only the exact built-in box, hull,
  corner, and planar regions receive grouped membership calls. Every other region, also a subclass, can label a row by
  the other rows of a call, so its chord search and proposal test still query one row per call, and the chains stay
  independent. Measured (median, 200 chains of
  three steps): planar region with 20 cuts in 3 coordinates, 2,077 to 23 ms; planar region with 60 cuts in
  5 coordinates, 2,315 to 59 ms; corner region, 894 to 16 ms; fitted hull in 3 coordinates, 2,660 to 79 ms.
  Tradeoff: the generator is read in another order (all directions of a round, then all chord positions), so the same
  seed gives other samples. A custom direction `sampler` receives one call with one row per pending chain instead of
  one call per row, which can change a sampler with correlated rows. Cancellation is checked once per round.
  The default keeps the chain-by-chain walk and its samples.
- Result-signal change: the physical filter of `random_compatible_groups` tests coverage levels from the highest downward
  and stops after the first level with a passing sample. Before, `constraint_function` ran on every sample inside any region,
  although only samples at the final maximum coverage can become the witness. A rejected sample loses every membership, so a
  sample of a lower level cannot reach that coverage. Groups, witnesses, tie-breaks, the sampler stream, and
  `design_point_evaluations` do not change for a deterministic callback. `constraint_function` runs fewer times, and a NaN or
  tuple return on a sample of a lower level no longer raises. With 6 planar regions and 10,000 samples per attempt, the calls
  fall from 19,252 to 7,327 and the median run time from 0.62 s to 0.16 s.
- Result-signal change: step 2 of `find_common_design` checks the physical constraint of the pooled known designs and
  retained samples in ranking order and stops at the first passing row. Before, `constraint_function` ran on every
  membership-valid pooled row, although only the first best-ranked passing row becomes the retained witness. The stable
  ranking order keeps the first pooled row among equal rankings, so the retained witness, its score, and the diagnostic row
  do not change for a deterministic callback. `constraint_function` runs fewer times, and a NaN or tuple return on a row that
  ranks after the witness no longer raises. In a commonality validation of 6 planar regions, the calls fall from 2,563 to 494;
  in a metaheuristic family optimization of 5 regions, from 2,148 to 1,076.
- Result-signal change: `read_batch_cases` checks the XML of the first worksheet of an `.xlsx` or `.xlsm` table only.
  Before, the preflight parsed every worksheet cell by cell and raised `ValueError` when any sheet exceeded a row, column,
  cell, or text limit of `InputLimits`, although the reader reads the first worksheet only. Now the other sheets are
  passed as `skip_worksheets`, as the X-Ray workbook reader does, so a workbook whose unread sheet exceeds a limit is
  accepted. The archive check, the shared-string check, and the check of the first worksheet stay. The cases do not change.
  For 10 cases with a second sheet of 100,000 numeric cells, a read falls from about 700 ms to about 10 ms.
- `designoptpy.sso` imports SciPy inside the functions that use it: the planar, hull, and geometry region code, the
  polyhedral intersection test and the bounded local solver of the family search, and the compensation optimizer and the
  distance functions of the evaluation module. `designoptpy.core.sampling` also imports `pdist` at its first maximin score.
  Before, `import designoptpy.sso` loaded `scipy.optimize`, `scipy.sparse`, and `scipy.spatial`. Now it loads no SciPy module,
  and a fresh import falls from about 1.5 s to 0.7 s on the development machine (median of 9 processes). Tradeoff: an import
  error of SciPy now appears at the first call of a function that needs it. Results do not change.
- Component trimming with single passes in one removal order now keeps the trial memberships of the search, as the
  other pass modes do. Before, this mode had no cache, so two proposals with equal retained labels each ran the region's
  `trial_membership` or `shortcut_trial_membership` again. The memberships, rankings, regions, and all counters do not
  change; a region method runs fewer times. In a hull trimming of 150 rows in two 2-D components, the trial calls fall
  from 144 to 107 and the run from 1.48 s to 0.89 s.
- Component trimming reuses the full trial of a selected built-in hull proposal as its update. Before, the search read
  the trial membership through `ConvexHullRegion.trial_membership`, which discards its trial region, and the update of the
  selected proposal fitted the same rows and labels again. Now the search builds the trial region once, reads its labels
  with `contains`, and keeps it with the best offers; a selected offer with a built trial needs no second fit. Every
  other trial region is released as soon as the counts show that another built trial of its anchor class wins under the
  first-tie rule, so at most two trial regions of a component stay in memory, whatever the number of proposals. With
  `keep_only_defining_evidence`, after a membership-cache hit, and after a shortcut membership, the full update runs as
  before. Regions, memberships, rankings, and counters do not change; only `apply_seconds` falls. In a hull trimming of
  150 rows in two 2-D components with reduced passes, the hull updates fall from 243 to 224 and the median run from 3.2 s
  to 2.8 s (interleaved runs).
- Interface and result-signal change: a stored-data X-Ray result labels its observations once, in one new
  `StoredRowsEvaluation`, and each panel is a new `StoredProjectionEvaluation` that holds only its pair, its bounds, and
  `source_row_indices` into that shared record. Before, each panel was a `ProjectionEvaluation` with its own copy of the
  samples, labels, deficits, and measures of every row it shows. The panel properties keep the field names and values of
  `ProjectionEvaluation`, and `as_projection_evaluation()` returns all arrays of one panel at once. The new type alias
  `ProjectionPanel` names both kinds. `evaluation_metadata` of a stored panel no longer holds `source_evaluation_metadata`;
  the shared record holds the measures. `XRayWorkPlan.retained_numeric_bytes` of a stored result now counts the shared
  arrays once per observation plus 8 bytes of indices per panel row. The session schema becomes
  `designoptpy.xray.session.v3`: a stored-data archive writes the shared labels, scores, markers, rejections, deficits,
  and normalization factors once as `stored_<name>` members, and each stored panel as `projection_<index>_dimensions` and
  `projection_<index>_source_row_indices` only. Model archives do not change. Old session files need no compatibility path.
  For 50,000 observations of 8 variables and all 28 pairs, the retained arrays fall from 229.4 MB to 19.0 MB, the
  uncompressed archive from 232.8 MB to 19.1 MB, and the projection computation from 0.150 s to 0.037 s.
- Add the X-Ray domain option `reuse_unchanged_projections: bool = False`. Before, every model update drew and evaluated
  every pair again, except a transposed pair. With the option, `XRaySession.compute_projections` copies each retained
  model pair whose sampling box did not change after a bound edit, with the current bounds, and calls neither the sampler
  nor the model for it. A pair samples its two variables over the design space, so a box edit of variable `k` leaves
  every pair that shows `k` unchanged. Copies need at least one bound edit, equal evaluation options, and equal declared
  inputs other than the bounds; otherwise every pair draws new samples. Turning the option on declares that the model
  responses do not depend on the bounds; the computation cannot check this. Result-signal change with the option: the new
  `XRayProjectionResult.reused` names the copied pairs and the generator state and producing inputs of the runs that drew
  them; the new `XRayWorkPlan.copied_pair_count` counts them, and `evaluation_count` drops. Copied pairs draw nothing from
  the generator, so a seeded result differs from a full recomputation, and a stateful custom sampler gets fewer calls.
  `session_record()` gains `projection_reused`. The option is a computation choice, not a declared input, so a change of it
  leaves every result current. The new `projection_box` function states the sampling box of one pair. With 3,000 samples
  per pair and an edit of one box bound, one update evaluates 9,000 instead of 18,000 model rows for 4 variables (0.070 s
  instead of 0.110 s), and 63,000 instead of 84,000 for 8 variables (0.433 s instead of 0.702 s).
- Add `XRaySession.compute_relabeled_projections(requirement_space=..., rng=...)`. Before, a quantity-limit or
  activation edit needed a full plot update, which draws new samples and calls the model for every pair. The new method
  keeps the retained model samples and calls neither the sampler nor the model. After an activation edit it labels the
  retained deficits again; after a limit edit it first converts the retained raw measures with the new limits, as a new
  evaluation of the same rows does. It refuses a stored source, copied pairs, any other declared input edit, and a limit
  edit when the evaluator owns its limits or a projection holds no raw measures. `compute_projections` does not change.
  Result-signal change for a relabeled result: the new `XRayProjectionResult.relabel` record holds the scope (`"labels"`
  or `"labels_and_limits"`), the relabel generator state, and the inputs of the model run; `initial_rng_state`,
  `work_plan`, and the sample count and batch size of `evaluation_options` then describe that model run; the
  performance normalization factor of the metadata is the factor of the new deficits. A relabel of a relabeled result
  names the same model run, and once a relabel of the chain converted the deficits, the scope stays
  `"labels_and_limits"`, also after a later activation-only edit. `session_record()` gains
  `projection_relabel`. Every result now records `producing_quantities`, the quantity records of its labels. A relabeled
  result is never copied by `reuse_unchanged_projections`. With the `"random"` marker criterion, a relabel draws new
  markers from `rng`. For 8 variables, 28 pairs, and 84,000 samples, a relabel after a limit edit takes 0.084 s and no
  model rows, and a full update 0.743 s and 84,000 model rows with a cheap model.
- Add the X-Ray domain option `batch_across_pairs: bool = False`, the session form of the `batch_across_pairs` keyword of
  `evaluate_selective_projection`. Before, `XRaySession.compute_projections` made at least one evaluator call per evaluated
  pair. With the option, it draws the samples of every pair that needs new samples first, in pair order, evaluates them in
  batches of `maximum_evaluation_batch_size` rows that span pairs, splits the rows by pair, and labels each pair by itself.
  Transposed and copied pairs keep their rules, and the cancellation check still runs before each batch. The option
  requires a row-independent evaluator. Tradeoffs: with the `"random"` marker criterion the random stream and the markers
  change; the progress callback reports the pairs after the last batch; the samples of all evaluated pairs are in memory at
  once; the metadata of a pair holds read-only copies of its rows of the known arrays, `source_row_indices`, and
  `source_evaluation_metadata`, one shared record with a read-only snapshot of the complete combined evaluator metadata,
  as in `evaluate_selective_projection`. Every pair refers to the same record, so a later change of an evaluator buffer
  does not change the retained evidence, and `mapping_auxiliary_output` of `session_record()` reads this snapshot.
  With the default `"worst"` criterion the samples, deficits, and labels do not change. Every model result records
  the option in `evaluation_options` (`projection_effective_options` of `session_record()`), because it decides the
  order of the generator draws; a relabel keeps the value of its model run, and `reuse_unchanged_projections` copies
  only the pairs of a run with the same value, so a change of the option draws every pair again. Threads over pairs
  are not offered. With 8 variables, 28 pairs, 3,000 samples per pair, and a model with a fixed cost of 10 ms per
  call, the evaluator calls drop from 28 to 9 and one update from 1.44 s to 0.65 s.
- Fix a scalar normalization factor in evaluator metadata that is neither a mapping nor a data class, for example
  `SimpleNamespace(performance_normalization_factor=1.0)`. Before, the X-Ray option `batch_across_pairs`, the
  `batch_across_pairs` keyword of `evaluate_selective_projection`, and its `design_samples` mode raised `IndexError`
  when they selected the rows of a pair. Now the factor takes the column count of its deficit matrix and repeats on
  each row, as in the per-pair loop.
- Add the keyword `current: ConfigurationCapture | None = None` to `XRaySession.export_results_table`, `export_npz`, and
  `session_record`. Before, each writer captured the domain inputs again when it ran. A domain snapshot shares an
  evaluator or sampler without `clone_configuration`, so a writer on another thread read the live configuration, and
  an edit after the check rejected the export as stale. Now a writer compares the capture that it receives, as
  `is_current(current=...)` does. `None` keeps the capture at the call.
- Add `optimize_component_product_family_metaheuristic_runs`. It repeats the metaheuristic search of one component family in one call,
  one run per generator of `rngs`, in order, and returns one `MetaheuristicFamilyResult` per run. `diagnostics.elapsed_seconds` of each run
  holds its run time, and the optional `run_started` callback reports each run as it starts.
  The single-run `optimize_component_product_family_metaheuristic` stays; its results do not change.
  With `share_solved_assignments=True` (default `False`), one store of solved assignments, created by the call and never an input,
  serves all its runs. Before, each run solved again every assignment that an earlier run had solved with the same inputs.
  A stored answer counts as one cache hit and not as an assignment evaluation, and the memo of the run also stores it,
  so `assignment_results` lists every conclusive assignment that the run requested.
  For deterministic callbacks, optimizer, and witness search, the genetic decisions, designs, and costs are those of separate calls.
  Tradeoff: the run times and the work counters of the later runs no longer describe independent runs, and a run with fewer own group
  searches can report an assignment with an infeasible group as a search miss instead of certified infeasible (its cost is infinite either way).
  The `cancellation` predicate of `CommonDesignOptions` is checked before each read of a stored answer. After a cancellation request, a run
  reads no stored answer, so its requests reach the cancelled group searches as in a separate call.
  In the drone family study (five runs per component), step 6 made 226 instead of 631 assignment evaluations and took about 14 s instead of 37 s.
- Projection evaluation in several evaluator batches keeps a read-only snapshot of the metadata of each batch before the next
  evaluator call. Before, an evaluator that reused one output buffer, for example for `response_metadata`, overwrote the metadata
  of the earlier batches, so the retained and exported evidence of every batch showed the last batch. This affects selective
  projections and X-Ray sessions with more rows than `maximum_evaluation_batch_size`, with and without `batch_across_pairs`.
