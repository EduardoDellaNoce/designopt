# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Connect disciplines for multidisciplinary design optimization (MDO).

An input refers to a declared quantity, or to one component of it. Two quantities with
the same name are distinct. Reusing the same quantity tells the model which columns to
share. A coupling is an output component that a discipline reads. An objective or
constraint can also read that component without introducing another coupling.

In the dependency graph an edge points from a producer to a consumer. A strongly
connected component is a maximal group of disciplines with paths in both directions
between every pair. A feedback loop lies inside such a group. Ordering the groups so
that producers precede consumers keeps upstream calculations outside downstream loops.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from graphlib import TopologicalSorter

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix, csr_matrix, issparse, sparray, spmatrix
from scipy.sparse.csgraph import connected_components

from designoptpy.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_vector,
    expand_row,
    read_only_array,
)
from designoptpy.core.validation import validate_integer
from designoptpy.point import Bounds

from .states import LocalSolveOptions, _LocalEquations

type _Limits = tuple[ArrayLike, ArrayLike]
type _Function = Callable[[FloatArray], ArrayLike]
type _Jacobian = Callable[[FloatArray], ArrayLike | sparray | spmatrix]


def _name(value: str) -> str:
    """Check a name before it enters the model layout."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A name must be nonempty text.")
    return value


def _bounds(bounds: _Limits, width: int) -> tuple[FloatArray, FloatArray]:
    """Apply the Point rules after expanding scalar limits to the quantity width."""
    lower, upper = bounds
    limits = Bounds(expand_row(lower, width, name="lower"), expand_row(upper, width, name="upper"))
    return limits.lower, limits.upper


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Design:
    """Declare one scalar or vector design variable.

    Parameters
    ----------
    name : str
        Unique nonempty quantity name.
    initial : array_like
        Finite scalar or nonempty vector inside the bounds. Stored as a read-only vector.
    bounds : pair of array_like, optional
        Closed lower and upper limits. Each limit is a scalar or one value per component.
        Defaults to unbounded. Both limits are stored as read-only vectors.
    owner : str or None, optional
        Name of the discipline responsible for a local design. None gives system ownership.
    scale : array_like, default=1
        Positive finite reference magnitude, scalar or one value per component.
        Monolithic Point solvers use x / scale. Distributed methods divide
        design differences by this scale. Model callbacks use physical units.

    Raises
    ------
    ValueError
        A name, value, scale or bound is invalid.
    """

    name: str
    initial: FloatArray
    bounds: tuple[FloatArray, FloatArray]
    owner: str | None
    scale: FloatArray

    def __init__(
        self,
        name: str,
        initial: ArrayLike,
        bounds: _Limits = (-np.inf, np.inf),
        owner: str | None = None,
        *,
        scale: ArrayLike = 1.0,
    ) -> None:
        """Validate the design and copy its numerical values."""
        values = as_vector(np.atleast_1d(as_float_array(initial, name=name)), name=name)
        lower, upper = _bounds(bounds, values.size)
        scales = expand_row(scale, values.size, name="scale")
        if not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError(f"{name} scale must be finite and positive.")
        if np.any((values < lower) | (values > upper)):
            raise ValueError(f"{name} initial values must lie inside the bounds.")
        object.__setattr__(self, "name", _name(name))
        object.__setattr__(self, "initial", read_only_array(values))
        object.__setattr__(self, "scale", read_only_array(scales))
        object.__setattr__(self, "bounds", (lower, upper))
        object.__setattr__(self, "owner", None if owner is None else _name(owner))

    @property
    def width(self) -> int:
        """Number of design columns."""
        return int(self.initial.size)

    @property
    def lower(self) -> FloatArray:
        """Read-only lower limits."""
        return self.bounds[0]

    @property
    def upper(self) -> FloatArray:
        """Read-only upper limits."""
        return self.bounds[1]

    def __getitem__(self, index: int) -> Column:
        """Select one zero-based component. See :class:`Column`."""
        return Column(self, index)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Output:
    """Declare a discipline output before connecting its consumers.

    Parameters
    ----------
    name : str
        Unique nonempty quantity name.
    width : int, default=1
        Positive number of consecutive response columns.
    scale : array_like, default=1
        Positive finite reference magnitude for coupling residuals, scalar or per component.
    bounds : pair of array_like, optional
        Lower and upper limits on optimizer responses and targets, scalar or per component.
        Defaults to unbounded. These limits never clip a computed response.

    Raises
    ------
    TypeError, ValueError
        The name, width, scale or bounds are invalid.
    """

    name: str
    width: int
    scale: FloatArray
    bounds: tuple[FloatArray, FloatArray]

    def __init__(
        self,
        name: str,
        width: int = 1,
        scale: ArrayLike = 1.0,
        bounds: _Limits = (-np.inf, np.inf),
    ) -> None:
        """Validate the output and copy its numerical values."""
        width = validate_integer(width, "width", minimum=1)
        scales = expand_row(scale, width, name="scale")
        if not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError(f"{name} scale must be finite and positive.")
        object.__setattr__(self, "name", _name(name))
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "scale", read_only_array(scales))
        object.__setattr__(self, "bounds", _bounds(bounds, width))

    @property
    def lower(self) -> FloatArray:
        """Read-only lower limits on optimizer responses and targets."""
        return self.bounds[0]

    @property
    def upper(self) -> FloatArray:
        """Read-only upper limits on optimizer responses and targets."""
        return self.bounds[1]

    def __getitem__(self, index: int) -> Column:
        """Select one zero-based component. See :class:`Column`."""
        return Column(self, index)


@dataclass(frozen=True, slots=True)
class Column:
    """A scalar reference to one component of a design or output.

    Parameters
    ----------
    source : Design or Output
        Declared quantity.
    index : int
        Zero-based component, strictly below the quantity width.

    Raises
    ------
    TypeError
        Invalid source or noninteger index.
    IndexError
        The component is outside the declared width.
    """

    source: Design | Output
    index: int

    def __post_init__(self) -> None:
        """Check the selected component."""
        if not isinstance(self.source, (Design, Output)):
            raise TypeError("Column source must be a Design or Output.")
        index = validate_integer(self.index, "index")
        if not 0 <= index < self.source.width:
            raise IndexError(f"{self.source.name} has no column {self.index}.")
        object.__setattr__(self, "index", index)

    @property
    def name(self) -> str:
        """Quantity name with the component index appended for a vector."""
        if self.source.width == 1:
            return self.source.name
        return f"{self.source.name}[{self.index}]"


type Input = Design | Output | Column


def _inputs(function: _Function, inputs: tuple[Input, ...]) -> tuple[Input, ...]:
    """Validate a callback and its local column order without running the model."""
    if not callable(function):
        raise TypeError("function must be callable.")
    ordered = tuple(inputs)
    if not all(isinstance(item, (Design, Output, Column)) for item in ordered):
        raise TypeError("Each input must be a Design, Output or Column.")
    return ordered


@dataclass(frozen=True, slots=True, eq=False, init=False)
class State:
    """Declare one discipline's internal scalar or vector state.

    Parameters
    ----------
    name : str
        Unique nonempty quantity name.
    initial : array_like
        Finite initial scalar or vector for local and full-state solves.
    bounds : pair of array_like, optional
        Closed limits, scalar or per component. Defaults to unbounded.

    Raises
    ------
    ValueError
        The name, starting value or bounds are invalid.
    """

    name: str
    initial: FloatArray
    lower: FloatArray
    upper: FloatArray

    def __init__(self, name: str, initial: ArrayLike, bounds: _Limits = (-np.inf, np.inf)) -> None:
        """Use the same finite-vector and bound checks as a design variable."""
        variable = Design(name, initial, bounds)
        object.__setattr__(self, "name", variable.name)
        object.__setattr__(self, "initial", variable.initial)
        object.__setattr__(self, "lower", variable.lower)
        object.__setattr__(self, "upper", variable.upper)

    @property
    def width(self) -> int:
        """Number of consecutive state columns."""
        return int(self.initial.size)

    @property
    def names(self) -> tuple[str, ...]:
        """State labels in component order."""
        if self.width == 1:
            return (self.name,)
        return tuple(f"{self.name}[{i}]" for i in range(self.width))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Discipline:
    """Bind one analysis to its ordered input and output quantities.

    Parameters
    ----------
    name : str
        Unique nonempty discipline name.
    function : callable or None
        Receives one design per row. Returns finite output columns in the same row
        order. A vector can supply one column or the outputs of one row.
        Supply None for a residual-only discipline.
    inputs : tuple of Design, Output or Column
        Local column order. A whole quantity contributes its components in order.
    outputs : tuple of Output
        Nonempty declarations in the order returned by the function.
    states : tuple of State, optional
        Internal unknowns that only the governing equations use.
    residual : callable or None
        Reads columns of inputs, then states, then proposed outputs. Returns one
        finite equation per state and output component, in that order. A supplied
        response function must solve these equations at the selected branch.
        Bounded private states require a local equation solve or a full formulation.
        A direct response alone cannot certify their bounds.
    residual_scale : array_like or None
        Finite positive divisors, scalar or one per equation. Defaults to one for
        state equations and the declared output scales for response equations.
    algebraic : bool, default=False
        True declares the function to be a complete explicit model without hidden
        states. Its governing equations are proposed outputs minus computed outputs.
    local_solve : LocalSolveOptions or None
        Required to compute outputs when only the governing equations are supplied.
    jacobian : callable or None
        Local output derivatives with respect to the ordered inputs, holding
        incoming responses fixed. The callback receives one input row as a
        matrix. Return a real finite dense or SciPy sparse matrix of shape
        (output width, input width). A dense batch may retain its leading
        axis of length one. For an implicit model, differentiate the solved
        outputs, including any change in internal states.

    Raises
    ------
    TypeError, ValueError
        Invalid callback, declarations, starting values or scales.
    """

    name: str
    function: _Function
    inputs: tuple[Input, ...]
    outputs: tuple[Output, ...]
    states: tuple[State, ...]
    residual: _Function | None
    residual_scale: FloatArray
    algebraic: bool
    local_solve: LocalSolveOptions | None
    jacobian: _Jacobian | None

    def __init__(
        self,
        name: str,
        function: _Function | None,
        inputs: tuple[Input, ...],
        outputs: tuple[Output, ...],
        *,
        states: tuple[State, ...] = (),
        residual: _Function | None = None,
        residual_scale: ArrayLike | None = None,
        algebraic: bool = False,
        local_solve: LocalSolveOptions | None = None,
        jacobian: _Jacobian | None = None,
    ) -> None:
        """Check model declarations without evaluating a user function."""
        object.__setattr__(self, "name", _name(name))
        outputs, states = tuple(outputs), tuple(states)
        if not outputs or not all(isinstance(item, Output) for item in outputs):
            raise ValueError(f"{name} must declare one or more Output quantities.")
        if not all(isinstance(s, State) for s in states):
            raise TypeError("Each state must be a State.")
        if not isinstance(algebraic, bool):
            raise TypeError("algebraic must be boolean.")
        if algebraic and residual is not None:
            raise ValueError(f"{name} must choose algebraic or residual equations.")
        if residual is not None and not callable(residual):
            raise TypeError(f"{name} residual must be callable.")
        if jacobian is not None and not callable(jacobian):
            raise TypeError(f"{name} jacobian must be callable.")
        if residual is None and (states or function is None):
            raise ValueError(f"{name} requires residual equations.")
        if local_solve is not None and (
            function is not None or not isinstance(local_solve, LocalSolveOptions)
        ):
            raise ValueError(f"{name} needs a residual-only discipline for LocalSolveOptions.")
        if residual_scale is not None and not algebraic and residual is None:
            raise ValueError(f"{name} needs equations to apply residual_scale.")
        ny = sum(y.width for y in outputs)
        ns = sum(s.width for s in states)
        if residual_scale is None:
            scales = np.concatenate((np.ones(ns), *(y.scale for y in outputs)))
        else:
            scales = expand_row(residual_scale, ns + ny, name="residual_scale")
            if not np.all(np.isfinite(scales) & (scales > 0)):
                raise ValueError(f"{name} residual_scale must be finite and positive.")
        scales = read_only_array(scales)
        if function is None:
            assert residual is not None
            start = np.zeros(ny) if local_solve is None else local_solve.initial_outputs
            if len(start) != ny:
                raise ValueError(f"{name} needs {ny} initial output values.")
            initial = np.concatenate((*(s.initial for s in states), start))
            # Output bounds constrain optimization variables. A solved response
            # may lie outside them, just as it can with an explicit function.
            bounds = Bounds(
                np.concatenate((*(s.lower for s in states), np.full(ny, -np.inf))),
                np.concatenate((*(s.upper for s in states), np.full(ny, np.inf))),
            )
            function = _LocalEquations(
                name, residual, read_only_array(initial), bounds, scales, ny, local_solve
            )
        object.__setattr__(self, "inputs", _inputs(function, inputs))
        object.__setattr__(self, "function", function)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "residual", residual)
        object.__setattr__(self, "residual_scale", scales)
        object.__setattr__(self, "algebraic", algebraic)
        object.__setattr__(self, "local_solve", local_solve)
        object.__setattr__(self, "jacobian", jacobian)

    def _require_response(self) -> None:
        """Check that reduced evaluation can enforce declared private state bounds."""
        if isinstance(self.function, _LocalEquations):
            if self.local_solve is None:
                raise ValueError(f"{self.name} needs local_solve to compute outputs.")
        elif any(np.isfinite(s.lower).any() or np.isfinite(s.upper).any() for s in self.states):
            raise ValueError(
                f"{self.name} needs a local equation solve or a full formulation "
                "to enforce private state bounds."
            )


@dataclass(frozen=True, slots=True, eq=False)
class Term:
    """Bind a cost contribution or constraint residuals to their inputs.

    Parameters
    ----------
    function : callable
        Same matrix convention as :class:`Discipline`. Returns finite values per row.
    inputs : tuple of Design, Output or Column
        Local column order. Terms read computed responses.
    width : int, default=1
        Positive number of returned columns. An objective term has one column.
    owner : str or None, optional
        Name of the discipline responsible for a local term. None gives system ownership.
    jacobian : callable or None
        Partial derivatives in local input order. Same matrix convention as
        :class:`Discipline`, with one row per term component.

    Raises
    ------
    TypeError, ValueError
        Invalid callback, input, width or owner.
    """

    function: _Function
    inputs: tuple[Input, ...]
    width: int = 1
    owner: str | None = None
    jacobian: _Jacobian | None = None

    def __post_init__(self) -> None:
        """Store the local input order and check the term width."""
        object.__setattr__(self, "inputs", _inputs(self.function, self.inputs))
        object.__setattr__(self, "width", validate_integer(self.width, "width", minimum=1))
        if self.owner is not None:
            _name(self.owner)
        if self.jacobian is not None and not callable(self.jacobian):
            raise TypeError("Term jacobian must be callable.")


def _partial_matrix(item: Discipline | Term, inputs: FloatArray) -> FloatArray | coo_matrix:
    """Validate a declared local Jacobian without expanding a sparse matrix."""
    name = item.name if isinstance(item, Discipline) else "Term"
    width = sum(y.width for y in item.outputs) if isinstance(item, Discipline) else item.width
    if item.jacobian is None:
        raise ValueError(f"{name} needs a declared jacobian.")
    raw = item.jacobian(inputs)
    if issparse(raw):
        block = coo_matrix(raw, copy=True)
        block.data = as_float_array(block.data, name=f"{name} jacobian")
        block.sum_duplicates()
        values = block.data
    else:
        values = as_float_array(raw, name=f"{name} jacobian")
        if values.ndim == 3 and values.shape[0] == 1:
            values = values[0]
        block = values
    expected = (width, inputs.shape[1])
    if block.shape != expected or not np.isfinite(values).all():
        raise ValueError(f"{name} jacobian must be finite with shape {expected}.")
    return block


def local_jacobian(item: Discipline | Term, inputs: FloatArray) -> FloatArray:
    """Evaluate the declared partial derivatives at one local input row.

    Parameters
    ----------
    item : Discipline or Term
        Consumer with a declared Jacobian callback.
    inputs : FloatArray
        One finite row of the consumer's input matrix.

    Returns
    -------
    FloatArray
        Dense Jacobian with one row per output and one column per input.

    Raises
    ------
    ValueError
        Invalid inputs, absent callback or invalid partials.
    """
    columns = sum(1 if isinstance(v, Column) else v.width for v in item.inputs)
    if inputs.shape != (1, columns) or not np.isfinite(inputs).all():
        raise ValueError("Provide one finite row of local inputs.")
    block = _partial_matrix(item, inputs)
    if isinstance(block, np.ndarray):
        return block
    return np.asarray(block.toarray(), dtype=float)


@dataclass(frozen=True, slots=True)
class Group:
    """One block of the analysis schedule.

    Attributes
    ----------
    disciplines : tuple of Discipline
        Models in their original declaration order.
    feedback : tuple of Column
        Output components read inside the same group, in problem output order.
    """

    disciplines: tuple[Discipline, ...]
    feedback: tuple[Column, ...]

    @property
    def cyclic(self) -> bool:
        """Whether the group has a feedback loop, including a self-loop."""
        return bool(self.feedback)


def _groups(
    disciplines: tuple[Discipline, ...],
    producer: Mapping[Design | Output, int],
    consumers: Mapping[Column, set[int]],
    couplings: tuple[Column, ...],
) -> tuple[Group, ...]:
    """Collapse feedback loops and order the resulting acyclic graph."""
    edges = {(producer[c.source], reader) for c in couplings for reader in consumers[c]}
    size = len(disciplines)
    graph = csr_matrix(
        (np.ones(len(edges)), ([i for i, _ in edges], [j for _, j in edges])),
        shape=(size, size),
    )
    _, labels = connected_components(graph, directed=True, connection="strong")
    members: dict[int, list[Discipline]] = {}
    for discipline, label in zip(disciplines, labels, strict=True):
        members.setdefault(label, []).append(discipline)

    feedback: dict[int, list[Column]] = {label: [] for label in members}
    order: TopologicalSorter[int] = TopologicalSorter()
    for label in members:
        order.add(label)
    for column in couplings:
        origin = labels[producer[column.source]]
        targets = {labels[i] for i in consumers[column]}
        if origin in targets:
            feedback[origin].append(column)
        for target in targets - {origin}:
            order.add(target, origin)

    # Break ties between ready groups by the first declared member of each group.
    position = {label: i for i, label in enumerate(members)}
    result: list[Group] = []
    order.prepare()
    while order.is_active():
        ready = sorted(order.get_ready(), key=position.__getitem__)
        for label in ready:
            result.append(Group(tuple(members[label]), tuple(feedback[label])))
        order.done(*ready)
    return tuple(result)


@dataclass(frozen=True, slots=True, eq=False)
class Problem(ImmutableArrayRecord):
    """Connect analyses and terms and prepare the column layout without calling any models.

    Supply the same Design and Output instances at every use of a quantity. A packed row
    holds the designs first, then all responses. Each part follows declaration order.

    Parameters
    ----------
    designs : tuple of Design
        Nonempty design variables.
    disciplines : tuple of Discipline
        Nonempty analyses. Each output has one producer.
    objectives : tuple of Term, optional
        Scalar contributions to sum. Analysis alone needs no objective.
    inequalities, equalities : tuple of Term, optional
        Residual groups in order. An inequality is satisfied at or below zero.
        An equality must be zero. Solvers apply their specified tolerances.

    Attributes
    ----------
    initial_design, lower, upper : FloatArray
        Read-only design vectors in packed order.
    design_scales : FloatArray
        Positive design reference magnitudes in packed order.
    outputs : tuple of Output
        All declared responses.
    states : tuple of State
        Internal unknowns in discipline order.
    couplings : tuple of Column
        Distinct response components that a discipline reads, in packed order.
    coupling_columns : tuple of int
        Packed indices of the couplings.
    groups : tuple of Group
        Analysis schedule. Independent groups in one layer follow declaration order.

    Raises
    ------
    TypeError, ValueError
        Invalid declarations, duplicate names, missing sources or unknown owners.
    """

    designs: tuple[Design, ...]
    disciplines: tuple[Discipline, ...]
    objectives: tuple[Term, ...] = ()
    inequalities: tuple[Term, ...] = ()
    equalities: tuple[Term, ...] = ()
    initial_design: FloatArray = field(init=False, repr=False)
    design_scales: FloatArray = field(init=False, repr=False)
    lower: FloatArray = field(init=False, repr=False)
    upper: FloatArray = field(init=False, repr=False)
    outputs: tuple[Output, ...] = field(init=False)
    states: tuple[State, ...] = field(init=False)
    couplings: tuple[Column, ...] = field(init=False)
    coupling_columns: tuple[int, ...] = field(init=False)
    groups: tuple[Group, ...] = field(init=False)
    _positions: Mapping[Design | Output, tuple[int, ...]] = field(init=False, repr=False)
    _originals: Mapping[Design, Design] = field(init=False, repr=False, default_factory=dict)
    _inputs: Mapping[Discipline | Term, tuple[int, ...]] = field(init=False, repr=False)
    _outputs: Mapping[Discipline, tuple[int, ...]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate sources before deriving the graph and its feedback groups."""
        for key in ("designs", "disciplines", "objectives", "inequalities", "equalities"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        if not self.designs or not all(isinstance(x, Design) for x in self.designs):
            raise ValueError("A problem requires one or more Design quantities.")
        if not self.disciplines or not all(isinstance(d, Discipline) for d in self.disciplines):
            raise ValueError("A problem requires one or more disciplines.")
        terms = self.objectives + self.inequalities + self.equalities
        if not all(isinstance(term, Term) for term in terms):
            raise TypeError("Objectives and constraints must be Term records.")
        if any(term.width != 1 for term in self.objectives):
            raise ValueError("Each objective term must return exactly one column.")

        names = {d.name for d in self.disciplines}
        if len(names) != len(self.disciplines):
            raise ValueError("Discipline names must be unique.")
        for item in self.designs + terms:
            if item.owner is not None and item.owner not in names:
                raise ValueError(f"Unknown discipline owner {item.owner!r}.")

        outputs = tuple(output for d in self.disciplines for output in d.outputs)
        object.__setattr__(self, "outputs", outputs)
        positions: dict[Design | Output, tuple[int, ...]] = {}
        labels: set[str] = set()
        offset = 0
        for source in self.designs + outputs:
            keys = {source.name, *(source[i].name for i in range(source.width))}
            if labels.intersection(keys):
                raise ValueError(f"Duplicate quantity name or producer for {source.name!r}.")
            labels.update(keys)
            positions[source] = tuple(range(offset, offset + source.width))
            offset += source.width
        object.__setattr__(self, "_positions", positions)
        states = tuple(s for d in self.disciplines for s in d.states)
        for state in states:
            keys = {state.name, *state.names}
            if labels.intersection(keys):
                raise ValueError(f"Duplicate state or quantity name for {state.name!r}.")
            labels.update(keys)
        object.__setattr__(self, "states", states)
        object.__setattr__(
            self, "initial_design", np.concatenate([d.initial for d in self.designs])
        )
        object.__setattr__(self, "design_scales", np.concatenate([d.scale for d in self.designs]))
        object.__setattr__(self, "lower", np.concatenate([d.lower for d in self.designs]))
        object.__setattr__(self, "upper", np.concatenate([d.upper for d in self.designs]))

        inputs: dict[Discipline | Term, tuple[int, ...]] = {}
        for consumer in self.disciplines + terms:
            inputs[consumer] = tuple(i for ref in consumer.inputs for i in self.columns(ref))
        object.__setattr__(self, "_inputs", inputs)
        produced = {d: tuple(i for y in d.outputs for i in positions[y]) for d in self.disciplines}
        object.__setattr__(self, "_outputs", produced)

        # Only discipline inputs create edges. Terms read completed responses.
        producer: dict[Design | Output, int] = {}
        consumers: dict[Column, set[int]] = {}
        for index, discipline in enumerate(self.disciplines):
            for output in discipline.outputs:
                producer[output] = index
            for ref in discipline.inputs:
                if isinstance(ref, Column):
                    if isinstance(ref.source, Output):
                        consumers.setdefault(ref, set()).add(index)
                elif isinstance(ref, Output):
                    for j in range(ref.width):
                        consumers.setdefault(ref[j], set()).add(index)
        couplings = tuple(y[j] for y in outputs for j in range(y.width) if y[j] in consumers)
        object.__setattr__(self, "couplings", couplings)
        object.__setattr__(self, "coupling_columns", tuple(self.columns(c)[0] for c in couplings))
        object.__setattr__(
            self, "groups", _groups(self.disciplines, producer, consumers, couplings)
        )
        ImmutableArrayRecord.__post_init__(self)

    @property
    def design_width(self) -> int:
        """Number of columns in a physical design row."""
        return int(self.initial_design.size)

    @property
    def output_width(self) -> int:
        """Number of response columns across all disciplines."""
        return sum(y.width for y in self.outputs)

    @property
    def state_width(self) -> int:
        """Number of internal unknowns across all disciplines."""
        return sum(s.width for s in self.states)

    @property
    def state_names(self) -> tuple[str, ...]:
        """Internal state labels in solver order."""
        return tuple(name for state in self.states for name in state.names)

    @property
    def governing_names(self) -> tuple[str, ...]:
        """Equation labels in discipline order, states before outputs within each discipline."""
        labels: list[str] = []
        for d in self.disciplines:
            labels.extend(f"{d.name}:{name}" for state in d.states for name in state.names)
            labels.extend(f"{d.name}:{y[i].name}" for y in d.outputs for i in range(y.width))
        return tuple(labels)

    @property
    def governing_scales(self) -> FloatArray:
        """Divisors in governing equation order."""
        return read_only_array(np.concatenate([d.residual_scale for d in self.disciplines]))

    def columns(self, source: Input) -> tuple[int, ...]:
        """Return packed indices of a declared quantity or component.

        A decomposed model also accepts original design declarations and their columns.
        Raises ValueError for a source outside this problem.
        """
        quantity = source.source if isinstance(source, Column) else source
        if isinstance(quantity, Design):
            quantity = self._originals.get(quantity, quantity)
        if quantity not in self._positions:
            raise ValueError(f"Undeclared input {quantity.name!r}. Check the quantity instance.")
        indices = self._positions[quantity]
        return (indices[source.index],) if isinstance(source, Column) else indices

    def input_columns(self, item: Discipline | Term) -> tuple[int, ...]:
        """Return local input indices in packed rows. Unknown consumers raise KeyError."""
        return self._inputs[item]

    def output_columns(self, discipline: Discipline) -> tuple[int, ...]:
        """Return packed response indices. Unknown disciplines raise KeyError."""
        return self._outputs[discipline]


def initial_values(
    problem: Problem,
    initial_couplings: Mapping[Output, ArrayLike] | None,
    required: tuple[Column, ...],
) -> FloatArray:
    """Pack one starting row for the requested feedback or target columns.

    Parameters
    ----------
    problem : Problem
        Provides the initial design and the packed column order.
    initial_couplings : mapping of Output to array_like or None
        One finite value per component of each supplied output.
    required : tuple of Column
        Coupling components that need initial values.

    Returns
    -------
    FloatArray
        One vector of design and output values. Unspecified outputs start at zero.

    Raises
    ------
    ValueError
        An output is unknown, required but missing, nonfinite or the wrong width.
    """
    values = np.zeros(problem.design_width + problem.output_width)
    values[: problem.design_width] = problem.initial_design
    supplied = {} if initial_couplings is None else initial_couplings
    for output, value in supplied.items():
        if not isinstance(output, Output) or output not in problem.outputs:
            raise ValueError(f"Unknown initial output {output!r}.")
        row = np.atleast_1d(as_float_array(value, name=output.name))
        values[list(problem.columns(output))] = as_vector(row, name=output.name, size=output.width)
    for component in required:
        if component.source not in supplied:
            raise ValueError(f"Missing initial value for {component.name}.")
    return values
