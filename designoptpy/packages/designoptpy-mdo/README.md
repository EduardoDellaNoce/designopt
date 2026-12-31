# designoptpy-mdo

Multidisciplinary design optimization (MDO) coordinates models that exchange responses.
Define the connections once and compare how different architectures enforce agreement.

## Install

```shell
python -m pip install designoptpy-mdo
```

## Solve the same problem four ways

The first discipline computes `a = x + b/5`. The second computes `b = x + a/2`.
Each needs the other response. Reuse an `Output` in the producer and every consumer to connect them.
Each function receives the listed inputs in order, with one design per row.

```python
from designoptpy import mdo

x = mdo.Design("x", initial=4.0, bounds=(0.0, 6.0))
a = mdo.Output("a")
b = mdo.Output("b")
problem = mdo.Problem(
    designs=(x,),
    disciplines=(
        mdo.Discipline("first", lambda u: u[:, 0] + u[:, 1] / 5, (x, b), (a,), algebraic=True),
        mdo.Discipline("second", lambda u: u[:, 0] + u[:, 1] / 2, (x, a), (b,), algebraic=True),
    ),
    objectives=(mdo.Term(lambda u: u[:, 0] ** 2 + (u[:, 1] / 2) ** 2, inputs=(x, a)),),
    inequalities=(mdo.Term(lambda u: 5 - u[:, 0], inputs=(b,)),),
)

start = {a: 4.0, b: 5.0}
mdf = mdo.solve(problem, mdo.MDF(), initial_couplings=start)
idf = mdo.solve(problem, mdo.IDF(), initial_couplings=start)
sand = mdo.solve(problem, mdo.SAND(), initial_couplings=start)
aao = mdo.solve(problem, mdo.AAO(), initial_couplings=start)
for result in (mdf, idf, sand, aao):
    print(result.status, result.consistent, result.feasible, result.rows)
    if result.success:
        print(result.design, result.objective_value)
```

Multidisciplinary feasible (MDF) solves the feedback equations at each design.
Individual discipline feasible (IDF) lets the optimizer choose targets for `a` and `b`.
It adds equalities that match each target to its computed response.
Simultaneous analysis and design (SAND) lets the optimizer solve the governing equations.
Here `algebraic=True` declares that `output - function(inputs) = 0` is the complete equation.
All-at-once (AAO) adds independent coupling targets and matches them to the outputs.

All four methods should give `x = 3` and cost `13`.
At agreement, `b = 5x/3`. The requirement `5 - b <= 0` therefore gives `x >= 3`.

For MDF, the analysis tolerance controls the inner iteration.
The final design must also meet the run tolerance.
Use `result.best_feasible` to inspect the least costly feasible observation after a work limit.
It can be a solver probe. It does not imply solver convergence.

Use [the cooled conductor](../../examples/multidisciplinary_optimization/mixed_units.py)
to select design scales when variables have different units.
[The solver study](../../examples/multidisciplinary_optimization/solver_study.py)
compares analytical derivatives, warm starts, cold retries and parallel execution.
Warm starts can select a different equilibrium. Parallel evaluation requires thread-safe functions.

## Coordinate several optimizers

Use a decomposition to compare ownership assignments with the same numerical model.
For example, give each discipline the term that uses its response.
Leave `x` shared. Check the declarations before running a solver.

```python
first, second = problem.disciplines
assignment = mdo.Decomposition(
    shared_designs=(x,),
    local_objectives={first: problem.objectives},
    local_constraints={second: problem.inequalities},
)
print(mdo.check_compatibility(problem, mdo.ATC(), decomposition=assignment).summary)
```

Pass `decomposition=assignment` to `mdo.solve` or to one `mdo.Case`.
A decomposition replaces all inline owners. Unlisted designs are shared.
Unlisted terms belong to the system. For a fixed assignment, set `owner` directly
on each local declaration and omit the decomposition.

Each method needs a specific division of work. Start with the
[coordination lessons](../../examples/multidisciplinary_optimization/README.md#coordination-between-optimizers)
to select a compatible model. For example, [quasiseparable decomposition](../../examples/multidisciplinary_optimization/qsd.py)
allocates a budget to each discipline. Inspect `mdo.decision_at(result, 1)` for the first proposed budgets and margins.
Use `mdo.coordination_work(result)` to check the work visible in the retained decisions.

The distributed methods are experimental. A successful local solve does not establish system feasibility.
[Select a different optimizer at each level](../../examples/multidisciplinary_optimization/subproblem_solvers.py)
or [supply a driver](../../examples/multidisciplinary_optimization/subproblem_drivers.py)
where the method has a replaceable optimization step.
Check `max_system_evaluations` for exchanges with a system optimizer
and `max_iterations` for coordination iterations.

## Compare runs

Try a different feedback iteration on the same initial conditions.
A discipline row is one sample evaluated by one discipline.
Check the returned design and stop reason before comparing counts.

```python
from tempfile import TemporaryDirectory

from designoptpy.mdo.plotting import plot_session, plot_study

newton = mdo.MDF(analysis=mdo.AnalysisOptions(method="newton"))
study = mdo.compare(
    problem,
    [mdo.MDF(), mdo.Case("MDF Newton", newton), mdo.IDF()],
    initial_couplings=start,
)
with TemporaryDirectory() as folder:
    reopened = mdo.read_study(study.write(folder))
with plot_session() as record:
    record("work", plot_study(reopened, case_name="Feedback"))
```

Keep the index and numbered folders together.
Inspect `reopened.cases` for the assignments, warnings and controls of all cases in input order.
Use `plot_study_progress(reopened)` from `designoptpy.mdo.plotting` to compare verified costs at equal work.
The [Sellar study](../../examples/multidisciplinary_optimization/sellar_study.py)
shows how to keep structural exclusions separate from numerical stops.

## Replay a run

Continue the example to inspect how the IDF targets changed.
Each frame shows one evaluation batch. This includes probes between optimizer steps.

```python
from tempfile import TemporaryDirectory

from designoptpy.mdo.plotting import plot_consistency_progress, plot_session

with TemporaryDirectory() as folder:
    saved = mdo.read_results(mdo.write_results(folder, idf))
assert isinstance(saved, mdo.RunRecord)

with plot_session() as record:
    record("agreement", plot_consistency_progress(saved, animate=True))
```

Use an existing run folder to keep `Results.json`.
The file includes retained evaluations, feedback sweeps, final checks, work counts and Point iteration endpoints.
Keep `result.point_result` for the solver's method-specific records.
For distributed runs, `plot_coordination_progress` accepts a saved `CoordinationRecord`.
Use [the replay lesson](../../examples/multidisciplinary_optimization/replay.py) to follow execution events.
Use `plot_method_details` to inspect the inner sweeps or local decisions for one frame.
Retain sweeps for the MDF detail view.

## Draw the architecture

Use [the diagram lesson](../../examples/multidisciplinary_optimization/architecture_diagrams.py)
to follow a response from its producer to its consumers.
Build a diagram from a declaration, a live result or a saved record.

```python
diagram = mdo.xdsm(problem, mdo.IDF())
with plot_session() as record:
    record("idf", diagram.plot())
```

Install `python -m pip install "designoptpy-mdo[xdsm]"` for [pyXDSM](https://github.com/mdolab/pyXDSM) export.
PDF compilation also needs `pdflatex` with the required LaTeX packages.
Allow a landscape page for wide hierarchies.

```python
diagram = mdo.xdsm(saved)
diagram.write_tikz("idf.tikz")
diagram.write_pdf("idf.pdf")
```

## Learn more

- [Interactive lessons](../../examples/multidisciplinary_optimization/README.md) start with column order and a single feedback sweep.
- [Model connections](src/designoptpy/mdo/problem.py) cover shared variables, vectors and individual columns.
- [Coupled analysis](src/designoptpy/mdo/analysis.py) explains residual checks and history options.
- [Formulations](src/designoptpy/mdo/formulation.py) expose the generated Point problem through `mdo.formulate`.
- [State equations](src/designoptpy/mdo/states.py) allow a discipline to supply residuals for a local solve.
- [Sensitivities](src/designoptpy/mdo/sensitivities.py) describe how equilibrium and local optima change.
- [Coordination](src/designoptpy/mdo/coordination.py) explains the system checks, work limit and decision records.
- [Surrogate fitters](src/designoptpy/mdo/fitting.py) include an adapter for models from `designoptpy-surrogate`.
- [Plots](src/designoptpy/mdo/plotting.py) accept live results and saved runs.

## License

MIT or Apache-2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
