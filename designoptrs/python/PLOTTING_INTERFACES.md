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

class TrussPlotOptions(TypedDict, total=False):
    deformation_scale: float
    min_line_width: float | None
    max_line_width: float
    member_numbers: bool
    node_markers: bool
    response_label: str
    area_label: str
    response_limits: tuple[float, float] | None
    camera: Camera3d | None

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

    def __new__(cls, *, points: Sequence[Point3d] | None=None, lines: Sequence[Line3d] | None=None, triangles: Sequence[Triangle3d] | None=None, labels: Sequence[Label3d] | None=None, legend: Sequence[SceneLegendEntry] | None=None) -> Scene3d:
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

def history_xy_svg(coordinates: ArrayLike, values: ArrayLike, *, order: Literal['strictly-increasing', 'nondecreasing']='strictly-increasing', line: Literal['straight', 'step']='straight', options: PlotOptions | None=None) -> SvgPlot:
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

def truss_diagnostic_svg(nodes: ArrayLike, members: Sequence[Sequence[int]], *, areas: ArrayLike | None=None, responses: ArrayLike | None=None, displacement: ArrayLike | None=None, style: TrussPlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot:
    ...
```

Heatmap values have shape `[y_cells, x_cells]`. Contour values have shape `[y_nodes, x_nodes]`.
Isosurface values have shape `[z_nodes, y_nodes, x_nodes]`.
Level extraction describes the native piecewise-linear interpolant, with no model approximation error bound.
Contour extraction uses a fixed cell diagonal. Isosurfaces use six conforming tetrahedra per voxel.

Ellipsoid centers have three finite real entries. Semi-axis vectors form a finite real 3-by-3 matrix.
Scene rendering uses parallel viewing rays and approximate depth sorting.
It does not certify occlusion or surface visibility. Independent axis normalization changes visual aspect ratios.
Structural plots retain supplied undeformed geometry and optional deformed overlays.
Response color keys state the plotted range. Missing responses omit their corresponding colored members.
Counts describe members for structural plots, rather than auxiliary reference strokes or labels.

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
Fixed geometry is not widened. The retained data renders without another membership call.
Existing data-only contour/isosurface functions keep their separate interpolation and field limits.
