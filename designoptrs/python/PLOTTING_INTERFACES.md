# Native numerical rendering

These functions return SVG text and inspectable numerical geometry. They open no window.
They render supplied values and do not recompute a solver, surrogate, or structural model.
Nonfinite samples remain missing. Native results report emitted and omitted item counts.
Connected lines break at missing records. Input ordering is preserved and checked when requested.
Image layout requires at least 240 by 200 pixels; the fixed 8,192-pixel upper bound is removed.
Record, field-node, and generated-primitive limits remain specific to their APIs.

Figures have a white background, dark serif text (Computer Modern when installed), and the
Paul Tol "bright" colors of DesignOptPy. Green marks good designs and red marks bad designs, drawn
as crosses. A `Series2d` without `color` takes the item color of its position (blue, cyan, yellow,
purple). `dashed: True` draws a series line dashed, for a "before" or alternative state.
Bands default to blue and reference lines to dark grey.

```python
Color: TypeAlias = Sequence[int]

CoordinateOrder: TypeAlias = Literal['as-provided', 'strictly-increasing', 'nondecreasing']
AxisScaleName: TypeAlias = Literal['linear', 'log', 'symlog']
TextInterpreterName: TypeAlias = Literal['tex', 'none']
LengthUnitName: TypeAlias = Literal['px', 'pt', 'in', 'cm', 'mm']
HistoryLineName: TypeAlias = Literal['line', 'stairs', 'stem']
HistoryRendererName: TypeAlias = Literal['line', 'stairs', 'stem', 'semilogx', 'semilogy', 'loglog']
LinePatternName: TypeAlias = Literal['solid', 'dashed', 'dotted']

class PlotOptions(TypedDict, total=False):
    title: str
    x_label: str
    y_label: str
    width: int
    height: int
    x_limits: tuple[float, float] | None
    y_limits: tuple[float, float] | None
    max_points: int
    color_label: str
    equal_aspect: bool | None
    x_scale: AxisScaleName
    y_scale: AxisScaleName
    x_linear_threshold: float
    y_linear_threshold: float
    text_font_size: float
    axes_font_size: float
    label_font_size: float
    title_font_size: float
    legend_font_size: float
    interpreter: TextInterpreterName
    figure_size: tuple[float, float]
    figure_size_units: LengthUnitName

class ColorCategory(TypedDict):
    color: Color
    label: str

class FieldLimits(TypedDict, total=False):
    max_nodes: int
    max_cell_levels: int
    max_primitives: int

class Series2d(TypedDict, total=False):
    points: Required[ArrayLike]
    label: str
    color: Color
    style: Literal['line', 'scatter', 'line-and-markers']
    order: CoordinateOrder
    dashed: bool

class Band2d(TypedDict, total=False):
    values: Required[ArrayLike]
    label: str
    color: Color
    order: CoordinateOrder

class ReferenceLine(TypedDict, total=False):
    axis: Required[Literal['x', 'y']]
    value: Required[float]
    label: str
    color: Color

class ContourSegment(TypedDict):
    level: float
    points: list[list[float]]

class LevelTriangle(TypedDict):
    level: float
    points: list[list[float]]

class Camera3d(TypedDict, total=False):
    azimuth: float
    elevation: float
    normalize_axes: bool
    axis_labels: Sequence[str]

class Point3d(TypedDict, total=False):
    position: Required[Sequence[float]]
    color: Color
    radius: float

class Line3d(TypedDict, total=False):
    points: Required[Sequence[Sequence[float]]]
    color: Color
    width: float
    pattern: Literal['solid', 'dashed', 'dotted']

class Triangle3d(TypedDict, total=False):
    points: Required[Sequence[Sequence[float]]]
    color: Color
    opacity: float

class Label3d(TypedDict):
    position: Sequence[float]
    text: str

class SceneLegendEntry(TypedDict, total=False):
    label: Required[str]
    color: Color
    symbol: Literal['surface', 'point', 'line', 'dashed-line', 'dotted-line']

class SceneDefinition(TypedDict):
    points: list[Point3d]
    lines: list[Line3d]
    triangles: list[Triangle3d]
    labels: list[Label3d]
    legend: list[SceneLegendEntry]
    axis_limits: list[list[float]] | None
    title: str

class TrussLineStyle(TypedDict, total=False):
    color: Color | None
    linewidth: float | None
    linestyle: LinePatternName | None

class TrussTextStyle(TypedDict, total=False):
    fontsize: float | None
    color: Color | None
    bbox: bool

class TrussPlotOptions(TypedDict, total=False):
    deformation_scale: float
    minimum_linewidth: float | None
    maximum_linewidth: float
    show_bar_numbers: bool
    node_markers: bool
    response_label: str
    area_label: str
    response_limits: tuple[float, float] | None
    camera: Camera3d | None
    truss_options: TrussLineStyle
    undeformed_options: TrussLineStyle
    deformed_options: TrussLineStyle
    bar_number_options: TrussTextStyle

class SvgPlot:

    @property
    def svg(self) -> str:
        ...

    @property
    def plotted(self) -> int:
        ...

    @property
    def skipped(self) -> int:
        ...

    @property
    def hidden_back_faces(self) -> int:
        ...

    def write(self, path: str | PathLike[str]) -> None:
        ...

class ContourData:

    @property
    def segments(self) -> list[ContourSegment]:
        ...

    @property
    def skipped_cells(self) -> int:
        ...

    def svg(self, *, options: PlotOptions | None=None) -> SvgPlot:
        ...

class IsosurfaceData:

    @property
    def triangles(self) -> list[LevelTriangle]:
        ...

    @property
    def skipped_cells(self) -> int:
        ...

class Scene3d:

    def __new__(cls, *, points: Sequence[Point3d] | None=None, lines: Sequence[Line3d] | None=None, triangles: Sequence[Triangle3d] | None=None, labels: Sequence[Label3d] | None=None, legend: Sequence[SceneLegendEntry] | None=None, axis_limits: Sequence[Sequence[float]] | None=None, title: str='') -> Scene3d:
        ...

    @property
    def definition(self) -> SceneDefinition:
        ...

    def svg(self, *, camera: Camera3d | None=None, options: PlotOptions | None=None) -> SvgPlot:
        ...

def scatter_svg(points: ArrayLike, *, labels: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def scatter_svg_colored(points: ArrayLike, colors: Sequence[Sequence[int]], *, categories: Sequence[ColorCategory] | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def history_svg(values: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    ...

def history_xy_svg(coordinates: ArrayLike, values: ArrayLike, *, order: Literal['strictly-increasing', 'nondecreasing']='strictly-increasing', line: HistoryLineName='line', options: PlotOptions | None=None) -> SvgPlot:
    ...

def intervals_svg(lower: ArrayLike, upper: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    ...

def boxes_svg(lower: ArrayLike, upper: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    ...

def heatmap_svg(x_edges: ArrayLike, y_edges: ArrayLike, values: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    ...

def diagnostic_svg(series: Sequence[Series2d], *, bands: Sequence[Band2d] | None=None, references: Sequence[ReferenceLine] | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def level_crossings_1d(x: ArrayLike, values: ArrayLike, level: float, *, limits: FieldLimits | None=None) -> list[float]:
    ...

def contours_2d(x: ArrayLike, y: ArrayLike, values: ArrayLike, levels: ArrayLike, *, limits: FieldLimits | None=None) -> ContourData:
    ...

def isosurfaces_3d(x: ArrayLike, y: ArrayLike, z: ArrayLike, values: ArrayLike, levels: ArrayLike, *, limits: FieldLimits | None=None) -> IsosurfaceData:
    ...

def svg_grid(plots: Sequence[SvgPlot], columns: int) -> SvgPlot:
    ...

def scatter_matrix_svg(samples: ArrayLike, labels: Sequence[str], *, lower_triangle_only: bool=False, good: ArrayLike | None=None, box_lower: ArrayLike | None=None, box_upper: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def ellipse_svg(center: Sequence[float], radii: Sequence[float], *, rotation_degrees: float=0.0, segments: int=64, options: PlotOptions | None=None) -> SvgPlot:
    ...

def population_svg(objectives: ArrayLike, x_objective: int, y_objective: int, *, ranks: Sequence[int] | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def surrogate_svg(observed: ArrayLike, predicted: ArrayLike, *, standard_deviation: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def surrogate_residual_svg(observed: ArrayLike, predicted: ArrayLike, *, standard_deviation: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def surrogate_calibration_svg(observed: ArrayLike, predicted: ArrayLike, standard_deviation: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    ...

def box_history_svg(lower: ArrayLike, upper: ArrayLike, names: Sequence[str], *, coordinates: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def isosurface_scene(data: IsosurfaceData, *, opacity: float=0.6) -> Scene3d:
    ...

def ellipsoid_scene(center: ArrayLike, semi_axis_vectors: ArrayLike, *, latitude: int=16, longitude: int=32, limits: FieldLimits | None=None) -> Scene3d:
    ...

def truss_diagnostic_svg(node_positions: ArrayLike, connectivity: Sequence[Sequence[int]], *, cross_section_areas: ArrayLike | None=None, element_response: ArrayLike | None=None, node_displacements: ArrayLike | None=None, style: TrussPlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...
```

Heatmap values have shape `[y_cells, x_cells]`. Contour values have shape `[y_nodes, x_nodes]`.
Isosurface values have shape `[z_nodes, y_nodes, x_nodes]`.
Level extraction describes the native piecewise-linear interpolant, with no model approximation error bound.
Contour extraction uses a fixed cell diagonal. Isosurfaces use six conforming tetrahedra per voxel.

Ellipsoid centers have three finite real entries. Semi-axis vectors form a finite real 3-by-3 matrix.
Scene rendering uses parallel viewing rays and approximate depth sorting.
It does not certify occlusion or surface visibility. Independent axis normalization changes visual aspect ratios.
`SvgPlot.plotted` counts every finite surface triangle, written or culled.
A translucent face of a closed region surface that turns away from the viewer is not written (back-face culling).
A nearer front face of the same closed surface always covers it, so the picture keeps no hole and the file is smaller.
`SvgPlot.hidden_back_faces` counts these faces, and the count note names them; it is zero for other figures.
Only closed candidate-region surfaces (`CandidateSliceData.closed_surface`) are culled. `Scene3d` caller triangles
have no known winding, so both of their sides are drawn.
Structural plots retain supplied undeformed geometry and optional deformed overlays.
Response color keys state the plotted range. Missing responses omit their corresponding colored members.
Counts describe members for structural plots, rather than auxiliary reference strokes or labels.

## Axis scales, text sizes, and figure size

`x_scale` and `y_scale` select the scale of each axis: `"linear"` (default), `"log"`, or `"symlog"`.
`history_svg`, `history_xy_svg`, and `diagnostic_svg` honor them. Every other figure raises `ValueError` for a scale that
is not linear, because it chooses its own scales; no scale is silently ignored.
A `"symlog"` axis needs a finite positive threshold `t` in `x_linear_threshold` or `y_linear_threshold`.
A threshold with another scale raises `ValueError`. On a `"log"` axis a zero or negative value has no position.
The figure omits it, counts it in `SvgPlot.skipped`, and names the reason in its count note.
`"log"` with explicit limits needs a positive lower limit. `equal_aspect=True` needs linear axes.

Theory: a logarithmic axis turns ratios into lengths, so every decade has one length and late progress stays readable.
The logarithm has no value at zero or below. The symmetric logarithmic scale is linear for `|v| <= t` and logarithmic
beyond, for both signs, so zero, small values, and large values share one axis. The linear part `[0, t]` takes 2/3 of one
decade, the Matplotlib transform with `linthresh=t` and `linscale=0.6`. A reader must know `t`, so the figure names it.

The five text sizes are in pixels (1 pixel is 1/96 inch): `text_font_size` (general text, default 12), `axes_font_size`
(tick labels, 14), `label_font_size` (axis labels, 16), `title_font_size` (18), and `legend_font_size` (14).
They are finite and positive. Layout bands grow with their text, so a larger size leaves a smaller data area.
A text that no longer fits raises `ValueError` before any SVG is written.
`interpreter="tex"` (default) draws a power such as `m^3` or `s^-2` as a superscript in titles and labels.
`interpreter="none"` shows every character literally. `"latex"` raises `ValueError("interpreter must be tex or none")`,
because an SVG writer has no TeX engine. Names follow the choice-name rule of the package [README](README.md).

`figure_size` (`[width, height]`, two finite positive values) and `figure_size_units` (`"px"` default, `"pt"`, `"in"`,
`"cm"`, or `"mm"`) set the pixel size at 96 pixels per inch, rounded to whole pixels. The text sizes keep their pixel
values, so a smaller figure shows relatively larger text. `figure_size` with `width` or `height`, and
`figure_size_units` without `figure_size`, raise `ValueError`. The result must be at least 240 by 200 pixels.

## History lines

`history_xy_svg(line=...)` takes `"line"` (straight segments, default), `"stairs"` (each value holds until the next
record, for best-so-far histories), or `"stem"` (a stem from zero to each value, with no line between values).
The point-optimization figures take `line_type`, which adds `"semilogx"`, `"semilogy"`, and `"loglog"`: straight
segments on a logarithmic iteration axis, value axis, or both. `"line"` and `"stairs"` keep the wide-range rule of each
figure, which chooses a logarithmic value axis when the positive values span more than two decades.

## Truss figure fields and layer styles

The keywords of `truss_diagnostic_svg` and the keys of `TrussPlotOptions` are the DesignOptPy names of the same figure.
The displayed truss is the deformed layer when `node_displacements` is given, else the undeformed layer.
With displacements, the undeformed layer is the dashed grey reference.
`truss_options` is the line style shared by both layers. `undeformed_options` and `deformed_options` replace its fields
per layer, and `truss_options` replaces the layer default. Each field can be omitted or None.
`linewidth` lies in (0, 32] pixels and replaces the area-scaled widths of its layer.
An explicit width of the displayed truss removes the two area keys, because the widths no longer show areas.
With `element_response`, a member with a finite response keeps its response color, so a style color then applies only
to the reference. `bar_number_options` sets `fontsize` (0 to 64 pixels; None is `text_font_size`), `color`, and `bbox`
(the white chip behind the number, default True) of the numbers that `show_bar_numbers` draws.
Unknown nested keys raise `ValueError("unknown truss line option: <name>")` or
`ValueError("unknown truss label option: <name>")`.

## Candidate-region slices

`candidate_slice` evaluates a supplied classifier on one, two, or three displayed coordinates.
Omitted coordinates stay fixed. Finite bounds and the plot envelope must match the full design width.
Classifier labels are authoritative. Scores locate crossings; they do not override membership.

```python
class CandidateSliceMembership(TypedDict):
    is_inside: ArrayLike
    score: ArrayLike

class CandidateSliceMembershipRecord(Protocol):

    @property
    def is_inside(self) -> ArrayLike:
        ...

    @property
    def score(self) -> ArrayLike:
        ...

CandidateSliceClassifier: TypeAlias = Callable[[FloatArray], tuple[ArrayLike, ArrayLike] | CandidateSliceMembership | CandidateSliceMembershipRecord]

class CandidateSliceData:

    @property
    def dimensions(self) -> list[int]:
        ...

    @property
    def query_count(self) -> int:
        ...

    @property
    def classification_batches(self) -> int:
        ...

    @property
    def intervals(self) -> list[list[float]]:
        ...

    @property
    def filled_triangles(self) -> list[list[list[float]]]:
        ...

    @property
    def vertices(self) -> list[list[float]]:
        ...

    @property
    def faces(self) -> list[list[int]]:
        ...

    @property
    def closed_surface(self) -> bool:
        ...

    def svg(self, *, options: PlotOptions | None=None, camera: Camera3d | None=None, variable_names: Sequence[str] | None=None) -> SvgPlot:
        ...

def candidate_slice(bounds: DesignBox, plot_envelope: DesignBox, dimensions: Sequence[int], fixed_variables: ArrayLike, classifier: CandidateSliceClassifier, *, step_size: float | None=None, maximum_grid_points: int | None=2000000, membership_batch_size: int | None=10000, coarse_grid_stride: int | None=None) -> CandidateSliceData:
    ...
```

Fractional step defaults are 0.001 in one/two dimensions and 0.01 in three.
Each axis has `ceil(1/step_size)+1` queried nodes, including both endpoints.
The default queried-node cap is 2,000,000; membership batches default to 10,000.
Either keyword can be `None`. Planning rejects unrepresentable counts before allocation.
Synthetic outside layers do not consume queried-node allowance.

`coarse_grid_stride=None`, the default, classifies every grid node.
A positive stride `s` selects coarse-to-fine classification.
The classifier first labels every `s`-th node on each axis and the last node.
Coarse cells whose corner labels differ, and their neighbor cells, are classified at every node.
Every other node takes its cell label and an interpolated corner score.
This queries far fewer designs: about 74,000 instead of 1,002,001 for a disk at the default 2D step and `s=8`.
The tradeoff is thoroughness: a hole, island, or thin feature inside cells with equal corner labels is missed.
`query_count` and `classification_batches` report the actual classifier work.

One dimension joins inside intervals. Two dimensions use marching squares with mean-corner-sign saddle connectivity.
Three dimensions subdivide each cell into six tetrahedra.
Accepted exact-zero scores become `-spacing(border)` in two and three dimensions.
For very small adjacent positive scores, this can move a crossing by nearly one grid step.
Affine exactness requires unchanged, sign-consistent scores.
Boundary-vertex bounds do not certify triangle interiors or features thinner than the grid.
A planar three-dimensional envelope produces one sheet; a line or point produces no triangles.
`closed_surface` is True when the returned faces form a closed surface with outward winding: every edge belongs to
exactly two faces, which traverse it in opposite directions. The check is exact: the crossings in grid-edge identity
form a closed surface, and no dropped repeat of a face winds against it.
It is False for one and two dimensions, an empty surface, a planar sheet, and a region one grid layer thin whose two
sides round to one plane in physical coordinates (that leaves one open sheet).
Fixed geometry is not widened. The retained data renders without another membership call.
Existing data-only contour/isosurface functions keep their separate interpolation and field limits.

## Point-optimization figures

These functions draw the retained evidence of a point-optimization run: its history, its landscape, and its steps.
They run no solver and evaluate no model, except `objective_landscape`, which calls the supplied callable.
Arrays have one design per row. Row 0 of a history is the initial design.
Each `style` mapping holds the fields of the native option record; omitted keys keep the native defaults.
A names key of `None` gives the default names. An empty names sequence raises the name-count `ValueError`.
`line_type` takes the six `HistoryRendererName` values (see "History lines").
These figures choose the scales of their panels, so a scale in `options` that is not linear raises `ValueError`.
`options` sets the size, the item limit, and the title of each panel, and the text sizes.
The four result views also raise `ValueError` for `x_limits` or `y_limits`, because they set their own limits.
The progress views do not use `x_label`, `y_label`, `x_limits`, `y_limits`, `color_label`, and `equal_aspect`,
because each panel names, limits, and scales itself.

```python
class PointResultPlotOptions(TypedDict, total=False):
    design_variable_names: Sequence[str] | None
    scalar_name: str
    show_contour: bool
    show_surface: bool
    show_surface_scatter: bool
    show_constraints: bool
    contour_levels: int | Sequence[float]
    use_design_space_as_axis_limits: bool
    line_type: HistoryRendererName
    subplot_structure: Literal['grid', 'horizontal', 'vertical']
    gradient_arrow_scale: float
    make_individual_design_variable_plots: bool
    make_normalized_design_variable_plots: bool
    pairwise_projections: bool
    selected_pairs: Sequence[Sequence[int]] | None
    maximum_history_ticks: int | None

class PointResultLandscape(TypedDict, total=False):
    x: Required[ArrayLike]
    y: Required[ArrayLike]
    objective: ArrayLike | None
    inequality: Sequence[ArrayLike] | None
    equality: Sequence[ArrayLike] | None

class GradientArrow(TypedDict, total=False):
    origin: Required[Sequence[float]]
    gradient: Required[Sequence[float]]
    label: str

ResultPanelKind: TypeAlias = Literal['design-history', 'objective-history', 'normalized', 'normalized-error', 'individual', 'individual-error', 'pairwise', 'contour', 'surface']

class ResultPanel(TypedDict):
    kind: ResultPanelKind
    columns: list[int]

class PointResultFigure(TypedDict):
    figure: SvgPlot
    panels: list[ResultPanel]

class ParetoArchivePlotOptions(TypedDict, total=False):
    design_variable_names: Sequence[str] | None
    objective_value_names: Sequence[str] | None
    show_population: bool
    line_type: HistoryRendererName
    use_design_space_as_axis_limits: bool

class ScalarizedObjectivePlotOptions(TypedDict, total=False):
    objective_value_names: Sequence[str] | None
    scalar_name: str
    line_type: HistoryRendererName
    fit_objective_axis_limits: bool

class DesignVariableSummaryPlotOptions(TypedDict, total=False):
    design_variable_names: Sequence[str] | None
    use_design_space_as_axis_limits: bool
    line_type: HistoryRendererName
    maximum_history_ticks: int | None

def point_optimization_results_svg(iterations: ArrayLike, designs: ArrayLike, objective_values: ArrayLike, lower_bounds: ArrayLike, upper_bounds: ArrayLike, *, feasible: Sequence[bool | None] | None=None, landscape: PointResultLandscape | None=None, gradient: GradientArrow | None=None, style: PointResultPlotOptions | None=None, options: PlotOptions | None=None) -> PointResultFigure:
    ...

def pareto_archive_svg(pareto_designs: ArrayLike, pareto_objectives: ArrayLike, lower_bounds: ArrayLike, upper_bounds: ArrayLike, *, final_population_objectives: ArrayLike | None=None, style: ParetoArchivePlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def scalarized_objectives_svg(iterations: ArrayLike, base_objectives: ArrayLike, scalar_objectives: ArrayLike, *, style: ScalarizedObjectivePlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def design_variable_summaries_svg(iterations: ArrayLike, designs: ArrayLike, lower_bounds: ArrayLike, upper_bounds: ArrayLike, *, style: DesignVariableSummaryPlotOptions | None=None, options: PlotOptions | None=None) -> list[SvgPlot]:
    ...
```

`point_optimization_results_svg` composes the result dashboard. It draws the design history, the objective history with
the final value, and, on request, normalized, per-variable, and pairwise panels. A two-variable run with a `landscape`
also gets the contour panel (field, contour lines, constraint boundaries, path, and arrow) and the surface panel.
`iterations` are finite and strictly increasing; retained numbers keep their gaps, such as `[0, 1, 2, 4]`.
A nonfinite objective value is missing: it is skipped, counted, and breaks the history line.
`feasible` gives one verdict per row. False draws a red cross; True draws a green circle on rows 1 and later.
The function evaluates no constraint, so the caller supplies these verdicts.
`landscape["objective"]` has shape `[len(y), len(x)]`; `+inf` marks an unavailable value, which the panels hatch.
NaN and `-inf` raise `ValueError`. The grid must describe design coordinates 0 (across) and 1 (up).
`contour_levels` is a count (1 to 64 levels at value quantiles, default 10) or explicit increasing level values.
The result `panels` lists the drawn panels in drawing order with their zero-based design `columns`.

Theory: quantile levels give each band between two levels about the same area of the grid, so the field shape stays
visible where it is flat and where it is steep. A landscape is a two-dimensional slice of the design space; it is the
whole landscape only for a two-variable problem.

`pareto_archive_svg` draws the archive front on the objective panel and the archive designs on the design panel.
`show_population` rings the final population members outside the archive; a row with a nonfinite value is an invalid
member, skipped and counted. `scalarized_objectives_svg` draws one history per raw objective (2 to 7 columns) and the
pairwise objective projections colored by the recorded scalar; `+inf` base objectives are gaps.
`design_variable_summaries_svg` returns one three-panel figure per design variable: values, normalized values, and the
final-minus-current difference, which share the iteration axis.

### Progress views

```python
class PairContour(TypedDict):
    pair: Sequence[int]
    contour: ContourData

class GradientStep(TypedDict):
    iteration: int
    starting_point: ArrayLike
    point: ArrayLike
    gradient: ArrayLike
    search_direction: ArrayLike

class LineSearchTrial(TypedDict):
    step_size: float
    objective_value: float | None
    phase: str

class ConstraintRecord(TypedDict):
    path_row: int
    violation: float
    feasible: bool

class ConstraintSlice(TypedDict, total=False):
    x: Required[ArrayLike]
    y: Required[ArrayLike]
    inequality: Sequence[ArrayLike] | None
    equality: Sequence[ArrayLike] | None

class PopulationFrame(TypedDict):
    iteration: int
    current: ArrayLike
    next: ArrayLike

POPULATION_MATRIX_VARIABLES: int

def design_limits(lower: float, upper: float, history: ArrayLike, use_design_space_limits: bool) -> tuple[float, float]:
    ...

def objective_progress_pairs(dimension: int, *, selected_pairs: Sequence[Sequence[int]] | None=None, panel_budget: int | None=None) -> tuple[list[list[int]], int]:
    ...

def population_matrix_pairs(dimension: int, selected_variables: Sequence[int] | None=None) -> list[list[int]]:
    ...

def objective_progress_svg(path: ArrayLike, iterations: Sequence[int], objective: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, populations: Sequence[ArrayLike] | None=None, contours: Sequence[PairContour] | None=None, frame: int | None=None, algorithm: str | None=None, selected_pairs: Sequence[Sequence[int]] | None=None, panel_budget: int | None=None, include_legend: bool=True, include_arrow: bool=True, arrow_scale: float=0.01, line_type: HistoryRendererName='line', variable_names: Sequence[str] | None=None, use_design_space_as_axis_limits: bool=True, background_label: str='objective', options: PlotOptions | None=None) -> SvgPlot:
    ...

def gradient_progress_svg(initial_point: ArrayLike, steps: Sequence[GradientStep], lower: ArrayLike, upper: ArrayLike, *, contour: ContourData | None=None, frame: int | None=None, optimization_method: str='Conjugate gradient', design_variable_names: Sequence[str] | None=None, arrow_scale: float | None=None, use_design_space_as_axis_limits: bool=True, options: PlotOptions | None=None) -> SvgPlot:
    ...

def line_search_progress_svg(trials: Sequence[LineSearchTrial], *, iteration: int, search_step_size: float, design_step_size: float, converged: bool, selected_objective_value: float, curve: ArrayLike | None=None, frame: int | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def line_search_curve_step_sizes(trials: Sequence[LineSearchTrial], *, search_step_size: float, discretization: int) -> list[float]:
    ...

def constraint_progress_svg(path: ArrayLike, iterations: Sequence[int], objective: ArrayLike, records: Sequence[ConstraintRecord], lower: ArrayLike, upper: ArrayLike, *, tolerance: float | None=None, contour: ContourData | None=None, constraints: ConstraintSlice | None=None, frame: int | None=None, optimization_method: str | None=None, design_variable_names: Sequence[str] | None=None, arrow_scale: float=0.01, include_legend: bool=True, use_design_space_as_axis_limits: bool=True, background_label: str='objective', options: PlotOptions | None=None) -> SvgPlot:
    ...

def population_progress_svg(frames: Sequence[PopulationFrame], initial_population: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, method: str='Population', contour: ContourData | None=None, frame: int | None=None, selected_variables: Sequence[int] | None=None, variable_names: Sequence[str] | None=None, include_legend: bool=True, use_design_space_as_axis_limits: bool=True, options: PlotOptions | None=None) -> SvgPlot:
    ...
```

Each progress view draws the static view of the whole record with `frame=None`, and animation frame `k` with
`frame=k`. Frame `k` reveals the records up to `k`; a frame outside the record raises `ValueError`. The frame counts are: one per path row (objective and constraint
views), one per step (gradient view), one per trial (line-search view), and one per generation (population view).
`plotted` and `skipped` count the drawn and the omitted records of the frame; nonfinite values are omitted and counted.

- `objective_progress_svg` draws one panel per shown coordinate pair with the path, and the objective history.
  `objective_progress_pairs` returns the shown pairs and the available count before any contour is computed, so only
  shown pairs need a slice. A figure shows at most 63 pairs: set `panel_budget` or `selected_pairs` for a larger design.
- `gradient_progress_svg` draws a local view of each step with the gradient and the search direction, and the whole
  design space with the accepted path. It takes two or three variables. `arrow_scale=None` draws each vector as long as
  the step; a finite value multiplies both stored vectors. A nonfinite gradient or direction entry omits that arrow.
- `line_search_progress_svg` draws the trials of one line search, grouped by phase, and the selected step: accepted
  (green), selected with the criterion unmet (open green), or a no-motion fallback after a rejected search (red cross).
  `curve` holds objective values at the steps of `line_search_curve_step_sizes(..., discretization=len(curve))`.
  The caller evaluates its objective at `starting_point + step * search_direction` for each step.
- `constraint_progress_svg` draws the design panel (two variables), the objective history, and the largest constraint
  violation per record. The violation axis turns symmetric logarithmic when the violations span more than two decades
  above the threshold. Other variable counts give the two history panels only.
- `population_progress_svg` draws a lower-triangle matrix of pair panels per generation: the population the generation
  started from and the population it produced. `selected_variables` chooses at most 11 variables (55 panels).

Theory: a pair panel is a projection. Designs that coincide in one pair can differ in other coordinates, and a contour
slice holds the other coordinates at the initial design, so it is not the landscape that later designs see. A gradient
measures the local increase of the objective; the method builds a direction to seek decrease, so the two arrows differ.
A design is physically feasible when every constraint holds within its tolerance, so a small positive raw violation can
still be feasible. The constraint boundaries are zero levels of the sampled residuals and ignore the tolerances.

### Objective landscapes

```python
LandscapeObjective: TypeAlias = Callable[[FloatArray], ArrayLike]

class LandscapeGrid:

    def __new__(cls, first: int, second: int, x: ArrayLike, y: ArrayLike, values: ArrayLike) -> LandscapeGrid:
        ...

    @property
    def first(self) -> int:
        ...

    @property
    def second(self) -> int:
        ...

    @property
    def x(self) -> FloatArray:
        ...

    @property
    def y(self) -> FloatArray:
        ...

    @property
    def values(self) -> FloatArray:
        ...

    @property
    def unavailable_points(self) -> int:
        ...

    def quantile_levels(self, count: int) -> list[float] | None:
        ...

    def contours(self, levels: ArrayLike, *, limits: FieldLimits | None=None) -> ContourData:
        ...

def check_landscape_budget(pair_count: int, *, resolution: int=100, max_evaluations: int | None=1000000, batch_size: int | None=None) -> int:
    ...

def objective_landscape(fixed_design: ArrayLike, first: int, second: int, x_limits: tuple[float, float], y_limits: tuple[float, float], lower: ArrayLike, upper: ArrayLike, objective: LandscapeObjective, *, resolution: int=100, max_evaluations: int | None=1000000, batch_size: int | None=None) -> LandscapeGrid:
    ...
```

`objective_landscape` evaluates `objective` on the slice of `fixed_design` that varies coordinates `first` (across) and
`second` (up) over `resolution` nodes each. The nodes are `clip(linspace(limits, resolution), lower, upper)`;
`design_limits` gives the usual limits. Row `r * resolution + c` of the evaluated designs is `(x[c], y[r])`.
The callable takes a design matrix and returns one value per row; any array shape with that many values is accepted.
Rows go to it in consecutive batches of at most `batch_size` rows, so the values do not depend on the batch size.
`+inf` marks an unavailable value, for example a design that the model rejects. NaN and `-inf` raise `ValueError`.
The grid point cap `max_evaluations` (`None` removes it) is checked before the first call, so a mistyped resolution
fails before any work. The first exception of the callable is raised unchanged. Cost: `resolution**2` evaluations
outside the counts of the solver run.
`check_landscape_budget(pair_count, ...)` returns `pair_count * resolution**2` after the same cap check.
`LandscapeGrid.contours` gives progress-view backgrounds; it omits every cell with an unavailable corner.
`LandscapeGrid.quantile_levels(count)` returns levels at interior quantiles of the finite values, or None.
Pass `{"x": grid.x, "y": grid.y, "objective": grid.values}` as the dashboard landscape of a `(0, 1)` grid.

### Frame sequences and GIF files

```python
class FrameSequence(TypedDict):
    folder: str
    frames: list[int]
    files: list[str]
    initial_position: int
    plotted: int
    skipped: int

class GifSummary(TypedDict):
    path: str
    frame_count: int
    width: int
    height: int
    delay_centiseconds: int
    font_faces: int
    plotted: int
    skipped: int

FRAME_MANIFEST_FILE: str
FRAME_SEQUENCE_SCHEMA: str

def write_frame_sequence(parent: str | PathLike[str], name: str, plots: Sequence[SvgPlot], *, frames_per_second: float=5.0, initial_frame: int | None=None, selected_frames: Sequence[int] | None=None, slider_label: str='frame', title: str='') -> FrameSequence:
    ...

def write_gif(path: str | PathLike[str], plots: Sequence[SvgPlot], *, frames_per_second: float=5.0, frame_delay_milliseconds: float | None=None, loop_count: int=0, comment: str | None=None, scale: float=1.0, quantization_speed: int=10, workers: int | None=None) -> GifSummary:
    ...
```

Build the frame list in Python, for example `[gradient_progress_svg(..., frame=k) for k in range(len(steps))]`.
Every frame must have the size of the first frame.
`write_frame_sequence` writes `parent/name/frame_0000.svg`, and so on, and the manifest `FRAME_MANIFEST_FILE` with the
schema `FRAME_SEQUENCE_SCHEMA`. It writes into a temporary sibling folder first and replaces an existing folder only
after every frame is written, so a failure leaves the old folder unchanged. `selected_frames` writes a subset; the
slider of the run-folder index page then moves over the written frames. `initial_frame=None` shows the last frame.
`write_gif` renders each frame with `resvg` and encodes it with the `gif` crate. `workers` threads render and quantize
the frames, and the frames are written in list order, so the file does not depend on the thread count. `workers=None`
(the default) uses every available thread, `workers=1` renders one frame after the other, and `workers=0` raises
`ValueError("workers must be at least one")`. More threads hold more frames in memory at once.
`frame_delay_milliseconds=None` takes `round(1000 / frames_per_second)`; the file stores hundredths of a second.
`loop_count=0` repeats forever.
`quantization_speed` trades color quality for time: 1 gives the best colors and is the slowest, 30 the fastest.
`font_faces=0` in the summary means that no font was found, so text was not rendered.
A failed export keeps an existing file at `path`.

## Convex hull figures

```python
def convex_hull_svg(points: ArrayLike, facet_indices: Sequence[Sequence[int]] | ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot:
    ...

def convex_hull_scene(points: ArrayLike, facet_indices: Sequence[Sequence[int]] | ArrayLike) -> Scene3d:
    ...
```

Both functions draw supplied hull facets, such as the facets of `compute_convex_hull`. They do not compute, check, or
repair a hull. `facet_indices` holds one facet per row and one zero-based point row per coordinate.
One coordinate: a horizontal segment at `y = 0` from the smallest to the largest indexed value, with a marker at each
end. Two coordinates: each facet (an edge) is one separate solid segment on equal axis scales, so the facet order cannot
create diagonal chords. `plotted` is the facet count and `skipped` is zero. Three coordinates: `convex_hull_scene`
returns one triangle per facet at opacity 0.15; render it with `Scene3d.svg`. Front and back faces overlap, so the view
shows about twice that opacity, and points inside the hull stay visible. `convex_hull_svg` with three or more
coordinates raises `ValueError` that names `convex_hull_scene`. Rows of different lengths, an index outside the points,
nonfinite points, and no facet raise `ValueError`.

## Color palettes

```python
TolPaletteName: TypeAlias = Literal['bright', 'high-contrast', 'vibrant', 'muted', 'medium-contrast', 'pale', 'dark', 'light', 'sunset', 'nightfall', 'burd', 'prgn', 'ylorbr', 'iridescent', 'incandescent', 'discrete-rainbow', 'discrete-rainbow-23', 'smooth-rainbow']
PaletteRequest: TypeAlias = int | str

def color_palette_ibm(index: PaletteRequest | Sequence[PaletteRequest] | None=None) -> FloatArray:
    ...

def color_palette_okabe_ito(index: PaletteRequest | Sequence[PaletteRequest] | None=None) -> FloatArray:
    ...

def color_palette_tol(index: PaletteRequest | Sequence[PaletteRequest] | None=None, palette_type: TolPaletteName='bright') -> FloatArray:
    ...
```

Each function returns the selected colors as rows of red, green, and blue, shape `(n, 3)`, in request order.
The native palettes store bytes; the binding divides them by 255, so each channel lies in [0, 1].
`index=None` selects the whole palette in palette order. A request is a zero-based index or a color name in any letter
case; a sequence mixes both, and an empty sequence gives shape `(0, 3)`. IBM indices lie in `0..5` and Okabe-Ito indices
in `0..8`. Tol indices of any sign wrap cyclically: on `"bright"` (seven colors) `7` is the first color and `-1` the last.
Only the eight qualitative Tol palettes have color names; a name on another palette raises `ValueError`.
A Boolean request raises `ValueError`: Python reads `True` as the integer 1, so a flag passed by mistake would otherwise
select a color. `palette_type` takes the names of `TolPaletteName` under the choice-name rule of the package
[README](README.md), as DesignOptPy does, so `"Bright"` names `bright`.

## Azimuth turns of a scene

```python
class AzimuthRotationOptions(TypedDict, total=False):
    initial_azimuth: float | None
    elevation: float | None
    camera_position: Sequence[float] | None
    duration: float
    frames_per_second: float

class AzimuthRotationFrame(TypedDict):
    index: int
    camera: Camera3d
    plot: SvgPlot

class RotationGifOptions(TypedDict, total=False):
    loop: int
    duration: float | None
    comment: str | None
    scale: float
    quantization_speed: int
    workers: int | None

def azimuth_rotation_frame_count(rotation: AzimuthRotationOptions | None=None) -> int:
    ...

def azimuth_rotation_frame(scene: Scene3d, camera: Camera3d | None, frame: int, *, rotation: AzimuthRotationOptions | None=None, options: PlotOptions | None=None) -> AzimuthRotationFrame:
    ...

def azimuth_rotation_gif(scene: Scene3d, camera: Camera3d | None, path: str | PathLike[str], *, rotation: AzimuthRotationOptions | None=None, options: PlotOptions | None=None, gif_options: RotationGifOptions | None=None) -> GifSummary:
    ...
```

A turn has `round(duration * frames_per_second)` frames (ties to even; defaults 5 seconds at 30 frames per second, so
150 frames). Frame `k` of `n` views the scene from the azimuth `start + 360 * k / n`, wrapped into [0, 360), at a constant
elevation. The last frame stops one step before the start view, so a looping animation does not show the start view
twice. The start angles come from `camera`, unless `initial_azimuth` and `elevation` replace them, or `camera_position`
(a viewing direction `[x, y, z]`) sets both; `camera_position` with either angle raises `ValueError`.
Every frame of one turn uses one fixed projected window, the circumscribed sphere of the data box, so every frame has
the same scale and the same SVG size, as a GIF or a frame slider needs. Explicit `x_limits` and `y_limits` replace it.
Use `azimuth_rotation_frame` with `write_frame_sequence` for numbered SVG frames: build the list with
`[azimuth_rotation_frame(scene, camera, k, rotation=rotation)["plot"] for k in range(azimuth_rotation_frame_count(rotation))]`.
`azimuth_rotation_gif` renders and quantizes the frames in small batches on `workers` threads and writes them in frame
order, so its memory does not grow with the frame count and the file does not depend on the thread count.
`gif_options` takes the shared keys `loop` (repeats after the first play; 0, the default, repeats forever), `duration`
(the delay of every frame in milliseconds; None takes `round(1000 / frames_per_second)`), and `comment`, and the native
keys `scale`, `quantization_speed`, and `workers` of `write_gif` (an omitted `workers` or None uses every available
thread). An unknown key raises `ValueError("unknown GIF option: <name>")`.
A frame outside the turn and invalid rotation values raise `ValueError` before any rendering or file work.

## Truss structure figures

```python
class TrussDeformationOptions(TypedDict, total=False):
    deformation_scale: float
    minimum_linewidth: float | None
    maximum_linewidth: float
    truss_options: TrussLineStyle
    undeformed_options: TrussLineStyle
    deformed_options: TrussLineStyle
    show_bar_numbers: bool
    bar_number_options: TrussTextStyle
    node_markers: bool

class TrussStructureOptions(TypedDict, total=False):
    initial_options: TrussDeformationOptions
    optimized_options: TrussDeformationOptions
    sample_options: TrussDeformationOptions
    sample_colors: Sequence[Color]
    show_wall: bool
    wall_position: float
    wall_margin_fraction: float | None
    show_loads: bool
    load_length: float | None
    show_supports: bool
    show_axes: bool
    show_legend: bool
    camera: Camera3d | None

def truss_structure_svg(node_positions: ArrayLike, connectivity: Sequence[Sequence[int]], *, node_forces: ArrayLike | None=None, prescribed_displacements: ArrayLike | None=None, cross_section_areas: ArrayLike | None=None, initial_design: ArrayLike | None=None, initial_displacements: ArrayLike | None=None, optimized_design: ArrayLike | None=None, optimized_displacements: ArrayLike | None=None, sample_designs: ArrayLike | None=None, sample_displacements: ArrayLike | None=None, style: TrussStructureOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def movable_node_positions(designs: ArrayLike, definition: TrussApplicationDefinition) -> FloatArray:
    ...
```

The structure figure shows a truss with movable nodes as a design study needs it: the initial structure, the optimized
structure, how a load deforms them (magnified), where the structure is supported, where the load acts, and how much
sampled designs vary. The keywords are the fields of `TrussApplicationDefinition` and the DesignOptPy keyword names.
`node_positions` holds NaN at each movable coordinate. Each design fills these coordinates in row-major order (node rows
first, then the coordinate columns of a row); `movable_node_positions` returns the filled geometries, shape
`(n_samples, n_nodes, n_dimensions)`, by the same rule as the movable-node evaluators.
The initial truss is drawn with `initial_design`, or without it when the base has no NaN. The optimized truss is drawn
only with `optimized_design`, and one sampled truss per row of `sample_designs`. With displacements, each truss gets a
dashed reference layer and a deformed layer magnified by `deformation_scale` (default 25).
`prescribed_displacements` marks a supported coordinate with a finite value and a free one with NaN. A node with every
coordinate prescribed gets a filled (pinned) support triangle, and a node with some coordinates prescribed a white
(roller) one. Load arrows have lengths in proportion to the loads; the largest has `load_length`. The wall is an
illustration of where the structure is fixed, not a support model. The figure runs no structural analysis.
Each of `initial_options`, `optimized_options`, and `sample_options` starts from the defaults of its kind; a given key
replaces the default, and `truss_options` merges key by key over the default shared style, so the light grey color of
the initial truss stays unless `color` is set. An unknown key raises `ValueError("unknown truss deformation option:
<name>")`, and an unknown `style` key raises `ValueError("unknown truss structure option: <name>")`.
`plotted` counts the member segments of the displayed layers of every drawn truss; `skipped` is 0.
Two-column nodes are drawn on 2D axes, and a `camera` with them raises `ValueError`.

## Component figures

```python
class ComponentPlotOptions(TypedDict, total=False):
    overlay: bool
    columns: int | None
    titles: Sequence[str]
    camera: Camera3d | None

def component_boxes_svg(lower: ArrayLike, upper: ArrayLike, component_indices: Sequence[Sequence[int]], *, variable_names: Sequence[str] | None=None, style: ComponentPlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def component_regions_svg(slices: Sequence[CandidateSliceData], *, variable_names: Sequence[Sequence[str]] | None=None, style: ComponentPlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...
```

A component solution space is a Cartesian product of component regions: each component may take any value in its own
region, whatever the other components take. So each component can be drawn in its own variables without a slice
through the others. `component_boxes_svg` draws the box of each component (`component_indices` holds one to three
distinct zero-based design-variable indices per component, for example `ComponentLayout.indices`).
`component_regions_svg` draws precomputed slices, one `candidate_slice` result per component; it queries no model.
By default, each component gets one tile panel, titled by `titles` or "component i". `overlay=True` draws every
component on one pair of axes or in one scene; it needs components of one coordinate count, two or three.
`columns` or `titles` with an overlay, and a `camera` without a three-coordinate component, raise `ValueError`.
Tiles sum the panel counts; an overlay of boxes counts boxes, and an overlay of regions counts region triangles.

## SSO run-history views

```python
SsoRunKindName: TypeAlias = Literal['box', 'component']
SsoPhaseName: TypeAlias = Literal['exploration', 'consolidation']
SsoStageName: TypeAlias = Literal['adapt_growth_rate', 'grow', 'generate', 'evaluate', 'label', 'count', 'shape', 'prepare', 'trimming_order', 'trim', 'leanness', 'measure', 'convergence']
FigureColumnName: TypeAlias = Literal['full', 'single']
MarkerShapeName: TypeAlias = Literal['dot', 'circle', 'square', 'diamond', 'thin-diamond', 'triangle-up', 'triangle-down', 'triangle-left', 'triangle-right', 'pentagon', 'hexagon', 'plus', 'cross', 'filled-plus', 'filled-cross']

class SsoBoxBounds(TypedDict):
    lower_before: ArrayLike
    upper_before: ArrayLike
    lower_after: ArrayLike
    upper_after: ArrayLike

class SsoRunHistory(TypedDict, total=False):
    kind: SsoRunKindName
    phase: Sequence[SsoPhaseName]
    evaluations: Sequence[int]
    cumulative_evaluations: Sequence[int]
    purity: ArrayLike
    measure_before_trim: ArrayLike
    measure_after_trim: ArrayLike
    normalized_measure: ArrayLike | None
    normalized_measure_before_trim: ArrayLike | None
    growth_rate: ArrayLike
    cumulative_time: ArrayLike
    final_measure: float | None
    is_using_requirement_spaces: bool
    number_good_designs: Sequence[int] | None
    number_acceptable_designs: Sequence[int] | None
    number_useful_designs: Sequence[int] | None
    number_acceptable_and_useful_designs: Sequence[int] | None
    normalized_interval_size_before_trim: ArrayLike | None
    normalized_interval_size_after_trim: ArrayLike | None
    component_measure_before_trim: ArrayLike | None
    component_measure_after_trim: ArrayLike | None
    normalized_component_measure_before_trim: ArrayLike | None
    normalized_component_measure_after_trim: ArrayLike | None
    padding_ratio: ArrayLike | None
    stage_times: dict[SsoStageName, ArrayLike]
    time_elapsed_iteration: ArrayLike | None
    box_bounds: SsoBoxBounds | None
    growth_target: float | Literal['unrecorded', 'not-adapted']

class SsoMetricOptions(TypedDict, total=False):
    target_accepted_fraction: float | None
    reference_measure: float | None
    reference_label: str
    column: FigureColumnName
    max_points: int

class NamedPlot(TypedDict):
    name: str
    plot: SvgPlot

class SsoComparisonRun(TypedDict, total=False):
    history: Required[SsoRunHistory]
    label: str | None
    color: Color | None
    marker: MarkerShapeName | None
    line_dash: Sequence[float] | None

class SsoComparisonOptions(TypedDict, total=False):
    column: FigureColumnName
    max_points: int

def sso_metric_views(history: SsoRunHistory, *, options: SsoMetricOptions | None=None) -> list[NamedPlot]:
    ...

def sso_comparison_views(box_runs: Sequence[SsoComparisonRun], component_runs: Sequence[SsoComparisonRun], *, options: SsoComparisonOptions | None=None) -> list[NamedPlot]:
    ...
```

A run history holds the per-iteration record of one stochastic solution space optimization (SSO) run. Its keys are
the native `SsoRunHistory` fields, which are the DesignOptPy run-metric names (`BoxRunMetrics`,
`ComponentRunMetrics`). The number of iterations `n` is the length of `measure_before_trim`, and every per-iteration
series has `n` values. NaN marks an unavailable value; an infinite measure, purity, or normalized measure is also
unavailable. An omitted key keeps the native default, an empty box history, and an optional series that is absent or
None is unrecorded. `stage_times` maps a stage key to its seconds per iteration, the DesignOptPy field
`time_elapsed_<key>`; NaN means that the stage did not run. Box histories take the eleven box stages (no `shape` and
no `prepare`). `growth_target` is `"unrecorded"` (default: precomputed metrics without options), `"not-adapted"` (the
run kept its growth rate), or the target purity in (0, 1]. The views draw supplied numbers only; they never run a
solver. A key outside the record raises `ValueError("unknown plotting field: <key>")`, and an unknown stage raises
`ValueError("unknown SSO stage: <key>")`.

`sso_metric_views` returns the views of one run as `{"name", "plot"}` records, in this order, and leaves out a view
whose evidence is not recorded: `TotalMeasure`, `IntervalSizeNormalized` (box) or `ComponentMeasures` (component),
`IntervalBounds` (box, with `box_bounds`), `GrowthRate`, `NumberLabelSamplePoints`, `TotalMeasureRelativeChange`,
`NormalizedMeasureSample`, `PaddingRatio` (component, with `padding_ratio`), `TimeElapsed`, `CumulativeTimeElapsed`,
and `TotalTimeElapsed`. A history without iterations gives an empty list. Save each view with
`view["plot"].write(folder / f"{view['name']}.svg")`. Every view over the iterations shades the consolidation phase.
Dashed lines with open markers mean "before trimming", and solid lines with filled markers "after trimming".
`target_accepted_fraction` follows the target rule of the run: an unrecorded target draws the given value, a run
that does not adapt rejects a given value, and a run with a target accepts only that target.
`reference_measure` draws a dotted reference line in `TotalMeasure`, named by `reference_label`.
`sso_comparison_views` draws several box and component runs in shared views: `Measure`, `NormalizedMeasure`,
`GrowthRate`, `NumberSamples` (not when every run keeps one sample count), `TotalTime`, `MeasureRatioPurity`,
`PurityNormalizedMeasure`, `EvaluationsPurityNormalizedMeasure` (only with more than one per-iteration sample count),
and `ComparisonFinal`. Each run keeps one color, marker, and line pattern in every view. A run without a style key takes
the family default of its position (box runs dashed with squares and diamonds first, component runs solid with circles
and triangles first). A measure axis is logarithmic when the last values span more than a factor of 100; otherwise an
early peak far above the settled values moves to a short upper panel (an axis break). Either run list may be empty,
not both. `column="single"` draws 453 pixels wide for one column of a two-column paper, `"full"` (default) 640 pixels.
The views draw the default text sizes; they take no `PlotOptions`.
Theory: sample purity is the acceptable fraction of the sampled designs, an estimate with a binomial sampling error,
so a high purity does not prove that the whole region is acceptable. Stage timers measure parts of an iteration and can
overlap or miss work, so the timing views show the time that no stage covers instead of hiding it.

## Region-state evolution figures

```python
RegionStateName: TypeAlias = Literal['initial', 'grown', 'before-trim', 'trimmed']
EvolutionSampleClassName: TypeAlias = Literal['acceptable', 'not-acceptable', 'outside-trimmed', 'excluded-by-other-component', 'inside-every-trimmed']

class RegionStyle(TypedDict, total=False):
    fill: Color
    fill_alpha: float
    edge: Color
    edge_width: float
    dashed: bool

class EvolutionRegion(TypedDict, total=False):
    state: Required[RegionStateName]
    slice: Required[CandidateSliceData]
    style: RegionStyle | None

class EvolutionPanel(TypedDict, total=False):
    axis_labels: Required[Sequence[str]]
    limits: Required[Sequence[Sequence[float]]]
    point_size: Required[float]
    phase: Required[SsoPhaseName]
    first_iteration: Required[bool]
    title: str | None
    regions: Sequence[EvolutionRegion] | None
    sample_points: ArrayLike | None
    sample_classes: Sequence[EvolutionSampleClassName] | None
    sample_colors: Sequence[Color] | None

class EvolutionLegend(TypedDict, total=False):
    show: bool
    title: str
    states: Sequence[RegionStateName] | None
    classes: Sequence[EvolutionSampleClassName] | None

def component_evolution_svg(panel: EvolutionPanel, *, legend: EvolutionLegend | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def component_evolution_scene(panel: EvolutionPanel, *, legend: EvolutionLegend | None=None) -> Scene3d:
    ...
```

An evolution panel shows one component of a component SSO run in one iteration: the region at the start (dashed
outline), the region after growth or before trimming (light fill), the region after trimming (darker fill), and the
evaluated samples by class. Each region is a `candidate_slice` result of the displayed coordinates of the panel; the
figure draws the supplied geometry and classes and queries no model. A region `style` starts from the native style of
its state (the grown style also serves the before-trim state). `component_evolution_svg` draws one or two
coordinates: two in a square data area over `limits`, one as rows of states and sample classes. Three coordinates
raise `ValueError` that names `component_evolution_scene`, which returns a `Scene3d` with the grown and trimmed
surfaces, the samples, the panel limits as `axis_limits`, and the panel title as `title`; render it with
`scene.svg(camera={"normalize_axes": True})` for a cube. `legend=None` draws no legend (the native default
`show=False`); set `show=True` to name the drawn states and classes, or give `states` and `classes` to name the same keys
in every panel of a series. `plotted` counts the finite sample rows and `skipped` the others.
Theory: acceptability belongs to the whole design, while a region belongs to one component. A sample that is not
acceptable can lie inside the trimmed region of this component when another component excludes it, or when every
trimmed region contains it. The sample classes name these cases, so the figure does not suggest that one component
decides acceptability alone.

## Box scenes

```python
class BoxSceneStyle(TypedDict, total=False):
    color: Color
    alpha: float
    line_width: float

def box_scene(lower: ArrayLike, upper: ArrayLike, *, dimensions: Sequence[int] | None=None, style: BoxSceneStyle | None=None) -> Scene3d:
    ...
```

`box_scene` returns the twelve solid edges of a three-dimensional box and, with `alpha > 0`, two triangles per face
in the edge color at that opacity. `dimensions` selects three distinct zero-based coordinates (default `[0, 1, 2]`)
of bounds with at least three coordinates. The defaults are the DesignOptPy `plot_box` defaults: blue edges of width 2
pixels and transparent faces. Equal bounds give zero-length edges, which are kept. The scene has no labels and no
legend; render it with `Scene3d.svg`. One and two coordinates: use `intervals_svg` or `boxes_svg`.

## Styled projections

```python
class ProjectionData(TypedDict):
    points: ArrayLike
    is_good: ArrayLike
    is_physically_feasible: ArrayLike
    model_rejected: ArrayLike
    violated_requirement: Sequence[int | None]
    design_lower: Sequence[float]
    design_upper: Sequence[float]
    box_lower: Sequence[float]
    box_upper: Sequence[float]
    physical_feasibility_required: bool

class MarkerOptions(TypedDict, total=False):
    color: Color | None
    shape: MarkerShapeName | None
    filled: bool | None
    outline: bool | None
    size: float | None
    area: float | None
    edge_width: float | None
    opacity: float | None
    label: str | None

class LineOptions(TypedDict, total=False):
    color: Color | None
    width: float | None
    dash: Sequence[float] | None
    opacity: float | None

class TextOptions(TypedDict, total=False):
    font_size: float | None
    color: Color | None

class LegendOptions(TypedDict, total=False):
    font_size: float | None

class ProjectionStyle(TypedDict, total=False):
    axes_labels: Sequence[str] | None
    requirement_colors: Sequence[Color]
    requirement_labels: Sequence[str]
    rejected_color: Color
    plot_intervals: bool
    plot_solution_box: bool
    valid_options: MarkerOptions
    bad_options: MarkerOptions
    infeasible_options: MarkerOptions
    interval_options: LineOptions
    box_options: LineOptions
    axis_label_options: TextOptions
    legend_options: LegendOptions

def projection_svg(data: ProjectionData, *, style: ProjectionStyle | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...
```

`projection_svg` draws the rows of one projection pair as independent layers, in this order: physically infeasible
rows (open rings), one layer per violated performance requirement (a cross, then an open triangle, square, diamond, and
downward triangle, repeated), model-rejected rows (plus signs), and valid rows (green dots). A row can carry several
marks. Dashed guides extend the solution-box bounds across the plot, and the solution box is drawn on top. Every key of
`data` is required: `violated_requirement` holds the zero-based violated requirement of each bad row and None for the
other rows, and `physical_feasibility_required` names the valid layer "valid design" (else "good design").
The legend names each drawn layer with its row count; a layer whose `label` is `""` draws its marks without an entry.
`plotted` counts the rows with finite coordinates once, also when a row carries several marks.
`style` holds the fields of the native `ProjectionStyle`, which equal the DesignOptPy `plot_projection` keywords; an
omitted key keeps the default, and each override field accepts None, the layer default. `bad_options` styles every
requirement layer and the rejected layer. Every size of the style is a typographic point (1/72 inch), as in Matplotlib;
the figure draws 100 pixels per inch, so one point is 100/72 pixels. **Unit:** `LineOptions.width` is in points, so a
width of 1.8 draws 2.5 pixels; the default guides are 1.2 points and the default box 1.8 points on a white 3.6-point
under-stroke. `MarkerOptions.area` is the Matplotlib scatter size `s` in square points and does not shrink above 400
rows; `size` scales the layer area. `outline=False` draws no outline, and an open mark without an outline draws
nothing; `filled=False` on a plus or cross draws nothing, as the Matplotlib `facecolors="none"`. The legend text and the
row count of such a layer stay. Text order: `axis_label_options["font_size"]` replaces the axis-label size of
`options` (15/16 of `label_font_size` otherwise), and `legend_options["font_size"]` replaces `legend_font_size`; the
other text sizes and the `interpreter` of `options` apply. Unknown keys raise `ValueError` that names the record:
`unknown projection style option`, `unknown marker option`, `unknown line option`, `unknown text option`, or
`unknown legend option`. A marker name outside `MarkerShapeName` raises `ValueError` that lists the names.
`XRaySession.projection_style()` returns the style of an X-Ray configuration, and
`XRaySession.projection_svg_with_style` draws a current projection with any style (see `XRAY_INTERFACES.md`).
Theory: the layers are separate diagnostics, not the acceptance set of a requirement space. Physical feasibility and
performance are labeled independently, so a physically infeasible row that also violates a requirement shows both
marks. A rejected row has an unavailable model response, not a finite violation, so it draws no requirement mark.

## Batch figures

```python
OptionValueSourceName: TypeAlias = Literal['executed', 'declared']

class BatchFigureRun(TypedDict):
    id: str
    family: str
    history: SsoRunHistory
    is_reference: bool

class BatchMeasureScale(TypedDict, total=False):
    normalization: float | None
    history_label: str
    final_label: str
    notes: Sequence[str]
    measure_reference: tuple[float, str] | None

class BatchViewOptions(TypedDict, total=False):
    column: FigureColumnName
    max_points: int

class SensitivityPoint(TypedDict, total=False):
    option_value: Required[float]
    measure: Required[float]
    evaluations: Required[float]
    purity: Required[float]
    started_rate: float | None

class SensitivityView(TypedDict):
    option_name: str
    reference_id: str
    value_source: OptionValueSourceName
    reference: SensitivityPoint
    individual: Sequence[SensitivityPoint]
    others: Sequence[SensitivityPoint]

def batch_measure_scale_relative(normalization: float, source: str) -> BatchMeasureScale:
    ...

def batch_comparison_svgs(runs: Sequence[BatchFigureRun], *, box_run: SsoRunHistory | None=None, scale: BatchMeasureScale | None=None, options: BatchViewOptions | None=None) -> list[NamedPlot]:
    ...

def batch_sensitivity_svg(view: SensitivityView, *, scale: BatchMeasureScale | None=None, options: BatchViewOptions | None=None) -> SvgPlot:
    ...

def export_component(name: str) -> str:
    ...

def identifier(text: str) -> str:
    ...
```

`batch_comparison_svgs` draws the runs of a batch, in case order, and the optional box run of a component batch in
three views: `PerformanceComparison-Evaluations` (measure and sample purity over the total evaluations),
`PerformanceComparison-Cost` (last measure against total evaluations with the non-dominated runs; only when the finite
totals of the runs take more than one distinct value), and `PerformanceComparisonFinal` (a dot chart with one row per
run). A run reads `cumulative_evaluations`, `purity`, and `measure_before_trim` of its history; each history needs at
least one iteration. `family` is the reference ID of the case, or its own ID when it has none, and `is_reference` marks
an ID that is the reference of some drawn case. Reference runs are dark grey with diamonds, the box run is neutral and
dashed with squares, and an open marker means a last sample purity below 1. No runs and no box run give an empty list.
`batch_sensitivity_svg` draws one one-option-at-a-time selection: the last measure, the total evaluations, and the
last purity against the option value. Blue points joined by a line show the `individual` runs, which differ from the
reference in this option alone; grey dots show every related run, `others` included. `value_source` names where the
option values come from: `"executed"` (the options that each run used) or `"declared"` (the batch cases).
`scale=None` keeps the raw measure ("measure V"); `batch_measure_scale_relative(normalization, source)` returns the
scale of measures divided by a box measure, with the guide line `V = V_box`. `export_component` encodes a case ID or
option name as one portable folder name (percent-encoded UTF-8 bytes; `.` becomes `%2E`, so no name climbs folders).
`identifier` returns the figure text of an ID as typed: control characters become `?`, and a `^` that the label markup
would draw as a power keeps its form. The views apply it to every drawn ID; use it for IDs in caller `notes`.
Theory: a run is non-dominated when no other run has an equal or larger last measure for equal or fewer evaluations,
one of them strictly. The front ignores the sample purity, an estimate, so a second front shows the runs with purity 1.
A sensitivity view compares runs that differ from their reference in one option alone; the other related runs can also
change other options, so they are only context. The figures describe observed runs: they do not prove that a returned
region is acceptable, and they do not isolate interacting option effects.


## Population stage views

```python
PopulationStageName: TypeAlias = Literal['differential_evolution', 'genetic_algorithm', 'particle_swarm']
RingRoleName: TypeAlias = Literal['target', 'member', 'donor', 'trial', 'child', 'candidate', 'now', 'next']

class DifferentialEvolutionStageRecord(TypedDict):
    stage: Literal['differential_evolution']
    iteration: int
    starting_population: ArrayLike
    donor_indices: Sequence[Sequence[int]] | ArrayLike
    donor_vectors: ArrayLike
    trial_vectors: ArrayLike
    accepted: Sequence[bool] | ArrayLike

class GeneticAlgorithmStageRecord(TypedDict):
    stage: Literal['genetic_algorithm']
    iteration: int
    starting_population: ArrayLike
    parent_indices: Sequence[Sequence[int]] | ArrayLike
    offspring: ArrayLike
    mutated: ArrayLike
    crossover_is_offspring: Sequence[bool] | ArrayLike
    mutation_is_mutated: Sequence[bool] | ArrayLike
    survivor_is_new: Sequence[bool] | ArrayLike

class ParticleSwarmStageRecord(TypedDict):
    stage: Literal['particle_swarm']
    iteration: int
    starting_population: ArrayLike
    population: ArrayLike
    velocities: ArrayLike
    starting_personal_best_positions: ArrayLike
    starting_global_best_position: NotRequired[ArrayLike | None]

PopulationStageRecord: TypeAlias = DifferentialEvolutionStageRecord | GeneticAlgorithmStageRecord | ParticleSwarmStageRecord

class PopulationStageHistory(TypedDict):
    lower: ArrayLike
    upper: ArrayLike
    initial_population: NotRequired[ArrayLike | None]
    final_population: NotRequired[ArrayLike | None]
    records: Sequence[PopulationStageRecord]

class ObjectiveGrid(TypedDict):
    x: ArrayLike
    y: ArrayLike
    values: ArrayLike

class PopulationStageOptions(TypedDict, total=False):
    variable_names: Sequence[str] | None
    use_design_space_as_axis_limits: bool
    show_grid: bool
    include_legend: bool
    number_of_rows: int | None
    number_of_columns: int | None
    selected_pairs: Sequence[Sequence[int]] | None

class StageLayer(TypedDict):
    role: str
    points: FloatArray

class StageConnectors(TypedDict):
    role: str
    dashed: bool
    polylines: list[FloatArray]

class StageArrows(TypedDict):
    role: str
    arrows: FloatArray

class HighlightRing(TypedDict):
    point: tuple[float, float]
    role: RingRoleName
    name: str | None

class StageHighlight(TypedDict):
    links: list[FloatArray]
    dashed_links: bool
    step: FloatArray | None
    rings: list[HighlightRing]

class StackNote(TypedDict):
    text: str
    at: tuple[float, float]

class StageLegendEntry(TypedDict):
    text: str
    present: bool

class StagePanel(TypedDict):
    cell: int
    pair: list[int]
    heading: str | None
    layers: list[StageLayer]
    connectors: list[StageConnectors]
    arrows: list[StageArrows]
    highlight: StageHighlight
    stack_note: StackNote | None
    legend: list[StageLegendEntry]
    x_limits: tuple[float, float]
    y_limits: tuple[float, float]
    equal_aspect: bool
    outside: FloatArray

class PopulationStageData(TypedDict):
    stage: PopulationStageName
    iteration: int
    population_size: int
    pairs: list[list[int]]
    grid: list[int]
    panels: list[StagePanel]
    title: list[str]
    footnote: str | None
    zoomed_variables: list[int]
    outside_markers: int

MAX_STAGE_PAIR_ROWS: int
MAX_SWARM_PANELS: int
MAX_CONNECTED_GROUPS: int
STACK_TOLERANCE: float

def population_stage_data(history: PopulationStageHistory, *, frame: int | None=None, contour: ObjectiveGrid | None=None, style: PopulationStageOptions | None=None) -> PopulationStageData:
    ...

def population_stage_svg(history: PopulationStageHistory, *, frame: int | None=None, contour: ObjectiveGrid | None=None, style: PopulationStageOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...
```

A stage view replays one retained generation of a population run. Differential evolution and the genetic algorithm get
four panels per coordinate pair, one for each stage of a generation: donor selection, donor vectors, recombination, and
survivor selection; or parent selection, crossover, mutation, and survivor selection. Particle swarm gets one panel per
pair with the current and the next swarm, the personal and global best positions, and the velocity arrows. Dark rings
and links trace one decision through every panel: the first target whose trial was accepted, the first couple that
crossed over, or the particle with the largest velocity. Green filled markers are kept designs and red open markers
discarded designs; the marker shape tells the role of a design in its decision.

`history` holds the bounds (at least two finite variables), the optional `initial_population` and `final_population`
(None or absent when the run did not retain them; they set the marker size and enter observed axis limits), and one
record per retained generation. Every record names its `stage` with the `PopulationStageName` values (with underscores,
the shared stage names); all records of one history have one stage. Indices are zero-based rows of
`starting_population`, and every array has one design per row. An unknown stage, a key of another stage, or an unknown
history key raises `ValueError`. The record fields are the DesignOptPy names. A `PopulationIteration["details"]` record
of `optimize_population` maps to a stage record. Retain the details and the populations with
`options={"population": {"history": {"algorithm_details": True, "populations": True}}}`:

| `details["kind"]` | `stage` | Field mapping |
| --- | --- | --- |
| `"differential-evolution"` | `"differential_evolution"` | `starting_population`, `donor_indices`, `donors` -> `donor_vectors`, `trials` -> `trial_vectors`, `accepted` |
| `"genetic-algorithm"` | `"genetic_algorithm"` | `starting_population`, `parent_indices`, `offspring`, `candidates` -> `mutated`, `crossed` -> `crossover_is_offspring`, `mutated` -> `mutation_is_mutated`, `accepted` -> `survivor_is_new` |
| `"particle-swarm"` | `"particle_swarm"` | `starting_population`, `velocities`, `starting_personal_best` -> `starting_personal_best_positions`, `starting_global_best` -> `starting_global_best_position`; `population` is `iteration["population"]["points"]` |

`iteration` is the `iteration` of the `PopulationIteration`. Covariance matrix adaptation records have no stage view.

`frame=None` draws the static view of the last record: absent legend entries are removed, and each variable whose
designs fill at most 15 % of its axis range is zoomed, so a converged population stays readable. `frame=k` draws
animation frame `k` (one frame per record): bound limits, no zoom, every legend entry in its slot (absent entries faded),
and the same width, height, and panel geometry in every frame. Pass the list
`[population_stage_svg(history, frame=k) for k in range(len(history["records"]))]` to `write_frame_sequence` or
`write_gif`. A frame outside the records raises `ValueError("frame k is outside the n frames of this view")`.

Without `selected_pairs`, a view shows the first `MAX_STAGE_PAIR_ROWS` (3) pairs of differential evolution and the
genetic algorithm, or the first `MAX_SWARM_PANELS` (9) pairs of particle swarm, and the title names the pair count.
`selected_pairs` keeps its order and orientation; one selected pair gives the four stage panels a two-by-two grid.
`number_of_rows` and `number_of_columns` set the particle-swarm grid only. A panel joins the designs of at most
`MAX_CONNECTED_GROUPS` (12) decisions, evenly spaced by index; the markers still show every design. A stack note counts
the designs within `STACK_TOLERANCE` (0.5 %) of the bound range of the most crowded point. `variable_names=None` gives
`x1`, `x2`, and so on; an empty sequence raises the name-count `ValueError`. `contour` is the objective grid of a
two-variable problem (`values[row_y, column_x]`, finite, strictly increasing nodes), for example
`{"x": grid.x, "y": grid.y, "values": grid.values}` of a finite `LandscapeGrid`. `options` sets the panel size, the
title, the item limit, and the text sizes; a scale that is not linear raises `ValueError`.

`population_stage_data` returns the numbers that `population_stage_svg` draws: the pairs, the grid `[rows, columns]`,
and, per panel, the marker layers (shape `(n, 2)`; nonfinite positions stay in the list and are not drawn), the
connector polylines, the velocity arrows (shape `(n, 2, 2)`), the highlighted rings and links, the stack note, the
legend, the axis limits, and the markers outside a zoom window. `plotted` of the figure counts the finite design markers
and `skipped` the markers with a nonfinite coordinate.

Theory: each panel is a projection onto two design coordinates, so it hides the other coordinates. Two designs that
coincide in a panel can differ elsewhere, and a binomial trial lies at its target, at its donor, or at a corner of the
box they span, depending on which shown coordinate came from the donor. The views draw the saved decisions of the run;
they never rerun an operator, so the random draws of the run are shown as they happened.

## Bayesian progress figures

```python
class BayesianCurve(TypedDict):
    label: str
    points: ArrayLike

class AcquisitionZeroTest(TypedDict):
    scale: float
    scale_label: str

class BayesianAcquisitionPanel(TypedDict):
    name: str
    abbreviation: NotRequired[str | None]
    values: NotRequired[ArrayLike | None]
    zero_test: NotRequired[AcquisitionZeroTest | None]
    acquisition_kind: NotRequired[BayesianAcquisitionKind | None]

class BayesianFrame(TypedDict):
    title: str
    design: ArrayLike
    mean: ArrayLike
    standard_deviation: ArrayLike
    mean_label: str
    objective_curve: NotRequired[BayesianCurve | None]
    earlier_designs: ArrayLike
    earlier_label: str
    new_designs: ArrayLike
    acquisition: BayesianAcquisitionPanel

class BayesianHistoryRecord(TypedDict):
    iteration: int
    objective_value: float
    predicted_improvement: ArrayLike
    acquisition_kind: NotRequired[BayesianAcquisitionKind | None]

class BayesianHistory(TypedDict):
    initial_objective_value: float | None
    records: Sequence[BayesianHistoryRecord | BayesianIteration]
    n_iterations: int

def bayesian_frame_svg(frame: BayesianFrame, *, include_legend: bool=True, options: PlotOptions | None=None) -> SvgPlot:
    ...

def bayesian_history_svg(history: BayesianHistory, *, include_legend: bool=True, options: PlotOptions | None=None) -> SvgPlot:
    ...

def bayesian_history_objective_points(history: BayesianHistory) -> FloatArray:
    ...

def bayesian_history_acquisition_points(history: BayesianHistory) -> FloatArray:
    ...

def bayesian_history_acquisition_series(history: BayesianHistory) -> list[tuple[BayesianAcquisitionKind, FloatArray]]:
    ...

def bayesian_history_segments(points: ArrayLike) -> list[list[int]]:
    ...

def bayesian_history_objective_axis_is_logarithmic(history: BayesianHistory) -> bool:
    ...
```

`bayesian_frame_svg` draws one progress frame of a one-variable Bayesian run. The upper panel shades the band
`mean ± 1.96 standard_deviation`, and draws the objective curve (dark dashed), the mean (blue), the earlier designs
(dark circles), and the new designs (yellow diamonds). The lower panel, on the same design axis, draws the acquisition
(purple) and a dotted line at each new design. The caller fills the frame from a retained run: the design grid (at least
two finite, strictly increasing values), the mean and the standard deviation of the model on it, the
`[design, objective]` rows of the earlier and the new designs (an empty sequence for none), and the acquisition
values. `values=None` marks the initial frame, which has no acquisition. A `zero_test` makes an acquisition at most
`1e-12 * scale` show a note instead of a curve. `objective_curve`, `abbreviation`, `values`, and `zero_test` may be None
or absent. The initial frame and the iteration frames of one `options` and one `include_legend` value have one size,
so the frames can form an animation. `options["title"]`, when not empty, replaces `frame["title"]`; `options` sets the
prediction panel size and the text sizes. A grid that does not increase strictly, misaligned or negative values, and a
band edge that overflows raise `ValueError`.

`bayesian_history_svg` draws the scalar history of a run of any dimension and needs no model: the best objective after
each retained iteration as a step line above, and the largest acquisition value of each iteration below, on one
iteration axis. Build the history from a `bayesian_optimization` result:
`{"initial_objective_value": result["initial_objective_value"], "records": result["history"], "n_iterations":
result["n_iterations"]}`. A record needs `iteration`, `objective_value`, and `predicted_improvement`; other keys of a
`BayesianIteration` are not read. The history mapping itself takes only its three keys.
Retention gaps (`history_stride`, `history_limit`) break both lines, and a record without candidate scores breaks only
the acquisition line. The best-objective panel uses a logarithmic axis when the finite values are positive and span
more than two decades.

The five helpers return what the history view draws: `bayesian_history_objective_points` (`[0, initial value]`, NaN for
None, then `[iteration, objective_value]` per record), `bayesian_history_acquisition_points` (`[iteration, largest
score]`; NaN for a record without scores or with a NaN score), `bayesian_history_acquisition_series` (the
`(kind, points)` pairs of the score kinds present, in the order `acquisition`, `feasibility_weighted`, `feasibility`,
with the rows of `bayesian_history_acquisition_points` of each kind), `bayesian_history_segments` (runs of finite rows
whose iteration numbers differ by exactly one; a run of one row is drawn as a marker only), and
`bayesian_history_objective_axis_is_logarithmic`.

Score kinds. Under modeled feasibility (`BayesianOptions["modeled_feasibility"]`), the stored score of an iteration is
not the plain acquisition: it is the acquisition times the probability of feasibility (PF), or PF alone before a
feasible observation exists. The optional key `acquisition_kind` of the acquisition panel and of each history record
names that score: `"acquisition"` (the default when the key is absent or None), `"feasibility_weighted"`, or
`"feasibility"`. Another text raises `ValueError`. A `bayesian_optimization` record holds the key, so `result["history"]`
passes unchanged. A panel of kind `"feasibility_weighted"` uses the vertical label `A × PF` (`A` the abbreviation, or
`acquisition` without one), the title `acquisition: <name> (<A>) × probability of feasibility (PF)` / `of the previous
models; dotted line: selected design`, and the zero-note name `A × PF`. Give it the zero test of the acquisition: the
objective scale still applies, because `EI × PF <= EI`. A panel of kind `"feasibility"` uses `probability of` /
`feasibility`, the title `acquisition: probability of feasibility (PF); no feasible observation yet` with the same
second line, and the zero-note name `probability of feasibility`. Give it the zero test
`{"scale": 1.0, "scale_label": "scale"}`, because PF has the scale 1. `name` and `abbreviation` stay the acquisition of
the run. The initial frame
keeps the acquisition texts. Fill the values of such a panel with
`record["previous_feasibility_model"].probability(grid)`, times the acquisition of `record["previous_surrogate"]` for
kind `"feasibility_weighted"`, so the curve shows the score that the search optimized. When a history record has another
kind than `"acquisition"`, the lower panel draws one purple series per kind present (circles for `"acquisition"`,
diamonds for `"feasibility_weighted"`, squares for `"feasibility"`), and no line joins two kinds, because the kinds
have different meanings and scales. The y label is `largest` / `search score`, the title is `largest search score among
the candidates of each iteration` with a second line that names the score of each mark, and the legend lists one entry
per kind present. Without such a record every text and mark stays as above.

Theory: the previous model chose the new design, so the acquisition panel shows the acquisition of the previous model,
while the upper panel shows the model updated with the new observation. The band is the central 95 % interval of a
Gaussian prediction; it shows the predictive spread of the model, not a calibrated probability. Far below the objective
scale, an expected improvement is rounding noise of the normal tail; drawn to its own scale it would look like
structure, so the zero test shows it as numerically zero. A line across a retention gap would claim values for
iterations that the result does not hold, so the history view breaks it.

## Surrogate sections and learning progress

```python
class SectionPrediction(TypedDict):
    mean: ArrayLike
    standard_deviation: NotRequired[ArrayLike | None]
    includes_observation_noise: NotRequired[bool | None]

SectionPredictor: TypeAlias = Callable[[FloatArray], Prediction | SectionPrediction]

class SectionPlotOptions(TypedDict, total=False):
    interpolation_points: int
    design_variable_names: Sequence[str] | None
    measure_names: Sequence[str] | None
    show_uncertainty: bool
    variable_indices: Sequence[int] | None
    measure_indices: Sequence[int] | None
    panel_width: int
    panel_height: int
    max_points: int

PlotDomainName: TypeAlias = Literal['training', 'design_space']
ProgressPredictor: TypeAlias = Callable[[FloatArray], ArrayLike]

class ProgressSnapshot(TypedDict):
    training_designs: ArrayLike
    training_measures: NotRequired[ArrayLike | None]
    predict: ProgressPredictor

class ProgressRound(TypedDict):
    iteration: int
    selected_designs: ArrayLike
    snapshot: NotRequired[ProgressSnapshot | None]

class ProgressHistory(TypedDict):
    design_space: DesignBox
    lower_limits: ArrayLike
    upper_limits: ArrayLike
    initial_designs: NotRequired[ArrayLike | None]
    rounds: Sequence[ProgressRound]

class ProgressPlotOptions(TypedDict, total=False):
    interpolation_points: int
    isosurface_points: int
    plot_domain: PlotDomainName
    measure_indices: Sequence[int] | None
    iterations: Sequence[int] | None
    design_variable_names: Sequence[str] | None
    measure_names: Sequence[str] | None
    equal_aspect: bool | None
    slices: int | None
    max_columns: int
    maximum_figures: int
    prediction_batch_size: int | None
    width: int
    height: int
    slice_width: int
    max_points: int

class ProgressFigure(TypedDict):
    iteration: int
    measure_index: int
    model_available: bool
    plot: SvgPlot

def surrogate_sections_svg(training_designs: ArrayLike, training_measures: ArrayLike, predict: SectionPredictor, *, options: SectionPlotOptions | None=None) -> SvgPlot:
    ...

def top_down_iteration_progress_svg(history: ProgressHistory, *, options: ProgressPlotOptions | None=None) -> list[ProgressFigure]:
    ...
```

Both figures query a model through a Python callable, so they work with any model. The callable receives a float64
query matrix with one design per row and the columns of the design space. The first exception of a callable is raised
unchanged after the native call. A reply of another kind raises `TypeError`, an array reply that is not
two-dimensional raises `RuntimeError` with the native text of a malformed prediction, and a reply with another row or
column count, or a nonfinite value, raises the native `RuntimeError`. A `predict` value that is not callable raises
`TypeError("predict must be callable")` before any model work. `options` holds the native option record of each figure,
not `PlotOptions`: these figures use the default text sizes, and their own keys set the panel or figure size. An unknown
key raises `ValueError("unknown section plot option: <name>")` or `ValueError("unknown progress plot option: <name>")`.

`surrogate_sections_svg` draws one-variable sections of a fitted model through the column mean of its training designs:
one panel per selected measure (rows) and design variable (columns). For each selected variable, `predict` runs exactly
once with `interpolation_points` rows (default 100): the mean design, with that variable swept from its training minimum
to its training maximum. So the figure costs one call and `interpolation_points` predicted rows per selected variable.
`predict` returns a `Prediction` (so `predict=surrogate.predict` works directly; its `uncertainty_kind` `"response"`
means that the band includes observation noise, `"latent"` that it excludes it) or a `SectionPrediction` mapping. With
`show_uncertainty` (default True), a section whose prediction has standard deviations draws the band of the mean ±2
standard deviations, and a note names the largest band half-width per measure. `show_uncertainty=False` ignores the
returned deviations, so a caller can skip the variance work. `plotted` counts the training points over all panels.
Theory: a section holds every variable but one at the training mean, so it shows the response along one coordinate
direction only and can pass through variable combinations that the training data do not contain. A projected training
point can lie far from a correct section, because its other coordinates differ from the mean; that distance is not a
prediction error.

`top_down_iteration_progress_svg` draws one figure per selected measure and selected round of a top-down learning
history. `history["design_space"]` is a `DesignBox` of two or three variables; `lower_limits` and `upper_limits` hold one
limit per measure (`-inf` or `+inf` marks an absent limit; NaN raises `ValueError`). Each round has its one-based
`iteration`, its `selected_designs` (shape `(0, d)` for a round without a novel design), and an optional `snapshot`: the
training data of the model before the update of the round and its `predict`, which returns the mean prediction with
shape `(rows, measures)`. Grid rows go to `predict` in consecutive batches of at most `prediction_batch_size` rows
(default 10000; None predicts each grid in one call), so the figures do not depend on the batch size. A round with a
snapshot shows where its model predicts the limits: limit contours and the hatched violation region in two dimensions,
maps at `slices` slabs of the third variable, or limit isosurfaces in three dimensions. A round without a snapshot shows
the measured designs only, and its `ProgressFigure` has `model_available=False`. `plot_domain="training"` (default)
queries the training extrema of each snapshot; `"design_space"` queries the whole box and outlines the training range.
Every check (options, limits, round numbers, selections, and the figure budget `maximum_figures`) runs before the
first prediction. Cost: a two-dimensional map costs `interpolation_points**2` predicted rows and a three-dimensional
view `isosurface_points**3`. A map or volume figure is `width` x `height` pixels (default 480 x 480, square, because a
map of two design variables and a 3D view fill a square region); a slice figure is `slice_width` pixels wide (default
640) and takes the height that its panels need. Theory: a predicted boundary is a level set of the model prediction, so
it needs the model state before the update; without a snapshot the figure cannot reconstruct it.

The rounds of a `train_learning_workflow` result with `strategy="scheduled_top_down"` and
`options={"snapshot": {"mode": "full-models"}}` follow from its retained records. A record whose snapshot is not a
model (for example `"parameters"`) gives a round without a snapshot:

```python
def progress_rounds(result: LearningWorkflowResult) -> list[ProgressRound]:
    rounds: list[ProgressRound] = []
    for record in result["history"] or []:
        snapshot = record["snapshot"]
        model = snapshot["model"] if snapshot is not None and snapshot["kind"] == "model" else None
        data = model.training_data if isinstance(model, Surrogate) else None
        rounds.append({"iteration": record["iteration"], "selected_designs": record["designs"],
            "snapshot": None if data is None else {"training_designs": data["samples"],
                "training_measures": data["measures"],
                "predict": lambda x, model=model: model.predict(x, uncertainty=False).mean}})
    return rounds

figures = top_down_iteration_progress_svg({"design_space": bounds, "lower_limits": limits.lower,
    "upper_limits": limits.upper, "initial_designs": initial_designs, "rounds": progress_rounds(result)})
```

## Cross-validation and classifier training figures

```python
class RegressionMetricsView(TypedDict):
    r_squared: ArrayLike
    rmse: ArrayLike

CrossValidationPanelsName: TypeAlias = Literal['pooled', 'per-fold']

class CrossValidationPlotOptions(TypedDict, total=False):
    panels: CrossValidationPanelsName
    measure_names: Sequence[str] | None
    show_reference_line: bool
    show_metrics: bool
    show_residuals: bool
    max_columns: int
    panel_width: int
    panel_height: int
    max_points: int

ClassLabel: TypeAlias = bool | int | float | str

def cross_validation_svg(true_measures: ArrayLike, predictions: ArrayLike, fold_index: Sequence[int], metrics: RegressionMetricsView | RegressionMetrics, fold_metrics: Sequence[RegressionMetricsView | RegressionMetrics | None], *, options: CrossValidationPlotOptions | None=None) -> SvgPlot:
    ...

def classifier_training_svg(samples: ArrayLike, labels: ArrayLike, *, positive_class: ClassLabel | None=None, support_vectors: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...

def classifier_training_scene(samples: ArrayLike, labels: ArrayLike, *, positive_class: ClassLabel | None=None, support_vectors: ArrayLike | None=None) -> Scene3d:
    ...
```

`cross_validation_svg` compares held-out predictions with observations. The five arguments are the fields of a
`cross_validate` result and pass unchanged: `cross_validation_svg(r["true_measures"], r["predictions"],
r["fold_index"], r["metrics"], r["fold_metrics"])`. Only `r_squared` and `rmse` of a metrics mapping are read; a fold
record of None reads `unavailable`. `panels="pooled"` (default) draws one panel per measure; `"per-fold"` draws one per
measure and fold, each measure on a new row. All panels of one measure share one square range, so both axes have one
screen scale and the panels stay comparable. `show_residuals=True` adds a residual panel (held-out prediction minus
observation) below each panel. The metrics are displayed as supplied, never recomputed. `plotted` counts every drawn
marker (with residual panels, a row counts twice) and `skipped` the omitted markers of nonfinite rows or residuals.
Another layout name raises `ValueError("panels must be pooled or per-fold")`, and an unknown key
`ValueError("unknown cross-validation plot option: <name>")`. Theory: a held-out prediction comes from a model fitted
without the fold of its row, so its distance from the identity line is an out-of-fold error. A pooled metric averages
over the folds and hides their spread, which the per-fold panels show.

`classifier_training_svg` (two columns) and `classifier_training_scene` (three columns) split classifier training
designs into the accepted group, the rows whose label equals `positive_class`, and the rejected group of all other rows,
and mark the support vectors. `labels` are Boolean, numeric (integer, unsigned, or float; copied as float64), or text
(a `str` array or an object array of `str`), of any shape, flattened in row-major order. `positive_class=None` selects
True, the largest number, or the last text in code-point order. A `positive_class` of another kind raises
`TypeError("positive_class must have the type of the labels")` (a `bool` is not numeric), labels of another kind raise
`TypeError("labels must be Boolean, numeric, or text")`, and a numeric or text class that equals no label raises
`ValueError`. The figure draws the accepted group as green circles, the rejected group as red crosses, and each support
vector as a grey ring; the legend names `accepted (label: <p>)` and the rejected labels. `options` takes `PlotOptions`
with linear axes. The scene holds one grey point per support vector, then the accepted and the rejected rows; render it
with `Scene3d.svg` or extend it with other scene primitives. The figures show the data that a classifier learned from;
they do not evaluate its accuracy.
