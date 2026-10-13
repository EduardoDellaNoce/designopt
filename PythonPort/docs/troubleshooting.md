# First-run troubleshooting

Start with the [bounded point and region recipes](examples/tutorials.md#choose-a-bounded-workflow).
They provide a checked answer, actual work counts, independent region validation, and figure export without a display.

## Import or setup failure

Run source examples from `PythonPort` after the
[source installation](releasing.md#installation-and-registry-status). Example modules are development assets under `examples/`, rather than installed runtime modules.
If a required dependency is missing, repair the environment.
Do not substitute an unrelated model.
Do not assume that an unverified registry name identifies this project.
A registry hosts packages for installation by name.

## Shape or real-value diagnostic

Keep design arrays `(n_samples, n_variables)` and response arrays
`(n_samples, n_measures)`. Retain a response column even for one measure.
Complex values, including arrays with zero imaginary parts, are rejected by
real physical boundaries before numeric conversion. Read the named parameter
in the diagnostic and check that input before rerunning.

## Budget exhausted or solver unsuccessful

Inspect `status`, `success`, `converged`, `budget_exhausted` and actual counts
for a point result. Evaluate final bounds and physical residuals independently;
inequality callbacks, caller-supplied constraint functions, use `c(x) <= 0`.
An incumbent is the best design found so far. A feasible incumbent from a limited search
does not establish an optimum. `run_budget_limited_point()` illustrates this
with one objective row. Callback-row caps can raise a contextual budget error
before additional model work. These caps count sample rows passed to callbacks.
Limits built into the selected method can return a structured limited outcome. Use [point controls](point-optimization.md) to select them.

For a solution space optimization (SSO) region, inspect termination evidence and independently sample the returned region.
A validation fraction describes the tested samples; it does not guarantee feasibility for unsampled designs. See [solution space controls](solution-space-optimization.md)
before increasing sample or iteration budgets.

## Physical model rejects a candidate

Keep coordinate, force, mass and modulus units consistent with requirements.
For tubes, sample radius and wall fraction, then set
`thickness = radius * wall_fraction` with `0 < wall_fraction <= 1`.
Independent radius and thickness bounds can create invalid sections.
Stress-to-yield and buckling ratios use an upper acceptance limit of one.
Movable-node physical stress uses the chosen force-per-area unit. Use returned measure names to align limits.
See [the truss example](examples/applications.md) for a bounded parameterization.

## Headless figure export fails

Set `MPLBACKEND=Agg` before starting Python and choose a writable destination.
Agg is Matplotlib's plotting backend for image output without a display.
For the region recipe, pass `figure_path="region.png"`; it clears its owned
figure even if saving fails. For returned Matplotlib figures, save with
`figure.savefig(path)` and close only figures the calling workflow owns.
An owned figure is created and managed by that workflow.

Advanced [execution contracts](contracts.md) and [point retention controls](point-optimization.md#plotting-and-scale)
describe the detailed evidence and resource policies.
