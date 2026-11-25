# Native scientific input and output

These interfaces use Rust readers and writers. They never start Excel, another external program, or a GUI.
All paths belong to the caller. Parent directories must exist.
Resource controls use strict integer or Boolean values. Unknown controls raise ValueError.
Input and output limits remain independent. Native readers validate archive structure before allocation.

`RunArchive` converts real arrays to float64, then retains those bits, including signed zero, infinities, and NaN payloads.
Scalar metadata preserves missing, Boolean, integer, real, and text distinctions.
NaN payload preservation applies to arrays. Scalar metadata uses a tagged canonical NaN.
Archive reads inspect ZIP entries in memory and never extract files.

`Workbook` retains literal cell values, sheet order, and ragged row positions.
The writer never interprets text as a formula. Readers expose saved formula results.
`Workbook.read` and `read_workbook_model_data` read XLSX and OpenDocument spreadsheet (ODS) files.
A path whose suffix is `.ods` in any letter case is read as ODS; every other path is read as XLSX.
An ODS file passes a bounded preflight of every sheet first. Its error results read as error cells, and its empty
text reads as an empty cell. `Workbook.write` writes XLSX only.
Dates and errors remain typed text. Empty cells differ from zero, false, empty text, and NaN.
Workbook formatting, formulas, macros, and links are outside this value-table contract.

```python
MetadataScalar: TypeAlias = None | bool | int | float | str
StagedOutputT = TypeVar('StagedOutputT')
WorkbookCellKind: TypeAlias = Literal['empty', 'number', 'text', 'bool', 'error', 'date-time']
SpreadsheetKind: TypeAlias = Literal['number', 'bool', 'text', 'matrix', 'cells']

class ZipLimits(TypedDict, total=False):
    max_file_bytes: int
    max_entry_bytes: int
    max_total_bytes: int
    max_entries: int

class ArchiveLimits(TypedDict, total=False):
    zip: ZipLimits
    max_manifest_bytes: int
    max_arrays: int
    max_metadata: int

class WorkbookLimits(TypedDict, total=False):
    zip: ZipLimits
    max_sheets: int
    max_rows: int
    max_columns: int
    max_cells: int
    max_text_bytes: int
    decode_markers: bool

class CsvOptions(TypedDict, total=False):
    delimiter: str
    max_bytes: int
    max_rows: int
    max_columns: int
    max_field_bytes: int
    rectangular: bool

class LiteralLimits(TypedDict, total=False):
    max_text_bytes: int
    max_depth: int
    max_elements: int

class OutputLimits(TypedDict, total=False):
    max_files: int
    max_output_bytes: int
    max_backup_bytes: int

class WorkbookModelData(TypedDict):
    design_samples: FloatArray
    measure_samples: FloatArray
    design_variable_names: list[str]
    measure_names: list[str]
    invalid_design_rows: list[int]
    invalid_measure_rows: list[int]
    complete_rows: list[int]
    invalid_design_rows_by_column: list[list[int]]
    invalid_measure_rows_by_column: list[list[int]]

class RunArchive:
    def __init__(self, arrays: dict[str, ArrayLike], *, metadata: dict[str, MetadataScalar] | None=None) -> None: ...
    arrays: dict[str, FloatArray]
    metadata: dict[str, MetadataScalar]
    def encode(self, *, limits: ArchiveLimits | None=None, compression: Literal['deflated', 'stored']='deflated') -> bytes: ...
    def write(self, path: str | PathLike[str], *, limits: ArchiveLimits | None=None, compression: Literal['deflated', 'stored']='deflated') -> None: ...
    @staticmethod
    def decode(data: bytes, *, limits: ArchiveLimits | None=None) -> RunArchive: ...
    @staticmethod
    def read(path: str | PathLike[str], *, limits: ArchiveLimits | None=None) -> RunArchive: ...

class WorkbookCell:
    def __init__(self, kind: WorkbookCellKind, value: MetadataScalar=None) -> None: ...
    kind: WorkbookCellKind
    value: MetadataScalar

class Workbook:
    def __init__(self, sheets: dict[str, Sequence[Sequence[WorkbookCell]]]) -> None: ...
    sheets: dict[str, list[list[WorkbookCell]]]
    @staticmethod
    def read(path: str | PathLike[str], *, limits: WorkbookLimits | None=None) -> Workbook: ...
    def write(self, path: str | PathLike[str], *, limits: WorkbookLimits | None=None) -> None: ...
    def model_data(self, quantity_columns: Sequence[int], *, has_header: bool=True, limits: WorkbookLimits | None=None) -> WorkbookModelData: ...

class SpreadsheetValue:
    def __init__(self, kind: SpreadsheetKind, value: float | bool | str | ArrayLike | Sequence[Sequence[SpreadsheetValue]]) -> None: ...
    kind: SpreadsheetKind
    value: float | bool | str | FloatArray | list[list[SpreadsheetValue]]

def read_workbook_model_data(path: str | PathLike[str], quantity_columns: Sequence[int], *, has_header: bool=True, limits: WorkbookLimits | None=None) -> WorkbookModelData: ...
def read_csv(path: str | PathLike[str], *, options: CsvOptions | None=None) -> list[list[str]]: ...
def write_csv(path: str | PathLike[str], rows: Sequence[Sequence[str]], *, options: CsvOptions | None=None) -> None: ...
def read_numeric_csv(path: str | PathLike[str], *, options: CsvOptions | None=None) -> list[list[float | None]]: ...
def write_numeric_csv(path: str | PathLike[str], rows: Sequence[Sequence[float | None]], *, options: CsvOptions | None=None) -> None: ...
def parse_spreadsheet_value(text: str, *, limits: LiteralLimits | None=None) -> SpreadsheetValue: ...
def format_spreadsheet_value(value: SpreadsheetValue, *, limits: LiteralLimits | None=None) -> str: ...
def staged_output_files(destinations: Sequence[str | PathLike[str]], write: Callable[[list[str]], StagedOutputT], *, limits: OutputLimits | None=None) -> StagedOutputT: ...
```

Delimited numeric input distinguishes absent cells from explicit NaN and signed infinity.

Model-data extraction selects response columns with zero-based indices.
One-sheet input uses remaining columns as designs. Two-sheet input uses designs then responses.
Unavailable and unparseable numeric cells become NaN. Booleans become 0 or 1.
The record reports the zero-based rows with a NaN or infinite value: `invalid_design_rows`, `invalid_measure_rows`, and
per column `invalid_design_rows_by_column` and `invalid_measure_rows_by_column`. `complete_rows` lists the rows whose
design and measure values are all finite, so a caller can train on them and report the others.

Spreadsheet literals use a bounded data grammar. They do not evaluate expressions.
Unrecognized text remains text. Matrix and nested-cell types remain explicit.

Staged output callbacks receive temporary paths and return one scalar result.
Native replacement commits the complete group after successful writes and size checks.
Callback failures retain their original exception and restore prior destinations.
