# Native numerical rendering

These functions return SVG text and inspectable numerical geometry. They open no window.
They render supplied values and do not recompute a solver, surrogate, or structural model.
Nonfinite samples remain missing. Native results report emitted and omitted item counts.
Connected lines break at missing records. Input ordering is preserved and checked when requested.
Image dimensions, labels, total records, grid nodes, and generated primitives have explicit limits.

```python
Color: TypeAlias = Sequence[int]
CoordinateOrder: TypeAlias = Literal['as_provided', 'strictly_increasing', 'nondecreasing']

class PlotOptions(TypedDict, total=False):
    title: str
    x_label: str
    y_label: str
    width: int
    height: int
    x_limits: tuple[float, float] | None
    y_limits: tuple[float, float] | None
    max_points: int

class FieldLimits(TypedDict, total=False):
    max_nodes: int
    max_cell_levels: int
    max_primitives: int

class Series2d(TypedDict, total=False):
    points: Required[ArrayLike]
    label: str
    color: Color
    style: Literal['line', 'scatter', 'line_and_markers']
    order: CoordinateOrder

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
    dashed: bool

class Triangle3d(TypedDict, total=False):
    points: Required[Sequence[Sequence[float]]]
    color: Color
    opacity: float

class Label3d(TypedDict):
    position: Sequence[float]
    text: str

class SceneDefinition(TypedDict):
    points: list[Point3d]
    lines: list[Line3d]
    triangles: list[Triangle3d]
    labels: list[Label3d]

class TrussPlotOptions(TypedDict, total=False):
    deformation_scale: float
    min_line_width: float | None
    max_line_width: float
    member_numbers: bool
    node_markers: bool
    response_label: str
    response_limits: tuple[float, float] | None
    camera: Camera3d | None

class SvgPlot:
    svg: str
    plotted: int
    skipped: int
    def write(self, path: str | PathLike[str]) -> None: ...

class ContourData:
    segments: list[ContourSegment]
    skipped_cells: int
    def svg(self, *, options: PlotOptions | None=None) -> SvgPlot: ...

class IsosurfaceData:
    triangles: list[LevelTriangle]
    skipped_cells: int

class Scene3d:
    def __init__(self, *, points: Sequence[Point3d] | None=None, lines: Sequence[Line3d] | None=None, triangles: Sequence[Triangle3d] | None=None, labels: Sequence[Label3d] | None=None) -> None: ...
    definition: SceneDefinition
    def svg(self, *, camera: Camera3d | None=None, options: PlotOptions | None=None) -> SvgPlot: ...

def scatter_svg(points: ArrayLike, *, labels: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot: ...
def scatter_svg_colored(points: ArrayLike, colors: Sequence[Sequence[int]], *, options: PlotOptions | None=None) -> SvgPlot: ...
def history_svg(values: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot: ...
def history_xy_svg(coordinates: ArrayLike, values: ArrayLike, *, order: Literal['strictly_increasing', 'nondecreasing']='strictly_increasing', options: PlotOptions | None=None) -> SvgPlot: ...
def intervals_svg(lower: ArrayLike, upper: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot: ...
def boxes_svg(lower: ArrayLike, upper: ArrayLike, *, options: PlotOptions | None=None) -> SvgPlot: ...
def heatmap_svg(x_edges: ArrayLike, y_edges: ArrayLike, values: ArrayLike, *, scalar_label: str | None=None, options: PlotOptions | None=None) -> SvgPlot: ...
def diagnostic_svg(series: Sequence[Series2d], *, bands: Sequence[Band2d] | None=None, references: Sequence[ReferenceLine] | None=None, options: PlotOptions | None=None) -> SvgPlot: ...
def level_crossings_1d(x: ArrayLike, values: ArrayLike, level: float, *, limits: FieldLimits | None=None) -> list[float]: ...
def contours_2d(x: ArrayLike, y: ArrayLike, values: ArrayLike, levels: ArrayLike, *, limits: FieldLimits | None=None) -> ContourData: ...
def isosurfaces_3d(x: ArrayLike, y: ArrayLike, z: ArrayLike, values: ArrayLike, levels: ArrayLike, *, limits: FieldLimits | None=None) -> IsosurfaceData: ...
def svg_grid(plots: Sequence[SvgPlot], columns: int) -> SvgPlot: ...
def scatter_matrix_svg(samples: ArrayLike, labels: Sequence[str], *, lower_triangle_only: bool=False, options: PlotOptions | None=None) -> SvgPlot: ...
def ellipse_svg(center: Sequence[float], radii: Sequence[float], *, rotation_degrees: float=0.0, segments: int=64, options: PlotOptions | None=None) -> SvgPlot: ...
def population_svg(objectives: ArrayLike, x_objective: int, y_objective: int, *, ranks: Sequence[int] | None=None, options: PlotOptions | None=None) -> SvgPlot: ...
def surrogate_svg(observed: ArrayLike, predicted: ArrayLike, *, standard_deviation: ArrayLike | None=None, options: PlotOptions | None=None) -> SvgPlot: ...
def isosurface_scene(data: IsosurfaceData, *, opacity: float=0.6) -> Scene3d: ...
def ellipsoid_scene(center: ArrayLike, semi_axis_vectors: ArrayLike, *, latitude: int=16, longitude: int=32, limits: FieldLimits | None=None) -> Scene3d: ...
def truss_diagnostic_svg(nodes: ArrayLike, members: Sequence[Sequence[int]], *, areas: ArrayLike | None=None, responses: ArrayLike | None=None, displacement: ArrayLike | None=None, style: TrussPlotOptions | None=None, options: PlotOptions | None=None) -> SvgPlot: ...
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
