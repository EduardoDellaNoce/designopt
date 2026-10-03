# First-run troubleshooting

Start with the [bounded point and region recipes](examples/tutorials.md#choose-a-bounded-workflow).
They expose a checked answer, actual work counts, independent region validation
and an owned headless figure export.

## Import or setup failure

Run source examples from `PythonPort` after the
[source installation](releasing.md#installation-and-registry-status). Example
modules are development assets under `examples/`, rather than installed runtime
modules. A missing required dependency means the environment needs repair;
avoid substituting an unrelated model or assuming that an unverified registry
name identifies this project.

## Shape or real-value diagnostic

Keep design arrays `(n_samples, n_variables)` and response arrays
`(n_samples, n_measures)`. Retain a response column even for one measure.
Complex values, including arrays with zero imaginary parts, are rejected by
real physical boundaries before numeric conversion. Read the named parameter
in the diagnostic and check that input before rerunning.

## Budget exhausted or solver unsuccessful

Inspect `status`, `success`, `converged`, `budget_exhausted` and actual counts
for a point result. Evaluate final bounds and physical residuals independently;
inequality callbacks use `c(x) <= 0`. A feasible incumbent from a limited search
does not establish an optimum. `run_budget_limited_point()` illustrates this
with one objective row. Callback-row caps can raise a contextual budget error
before additional model work; method-native limits can return a structured
limited outcome. Use [point controls](point-optimization.md) to select them.

For an SSO region, inspect its termination evidence and independently sample
the returned region. A validation fraction is sample evidence, not a guarantee
for unsampled designs. See [solution-space controls](solution-space-optimization.md)
before increasing sample or iteration budgets.

## Physical model rejects a candidate

Keep coordinate, force, mass and modulus units consistent with requirements.
For tubes, sample radius and wall fraction, then set
`thickness = radius * wall_fraction` with `0 < wall_fraction <= 1`; independent
radius/thickness bounds may create invalid sections. Stress/yield and buckling
ratios use upper acceptance limit one; movable-node physical stress uses the
chosen force/area unit. Use returned measure names to align limits.
See [the truss example](examples/applications.md) for a bounded parameterization.

## Headless figure export fails

Set `MPLBACKEND=Agg` before starting Python and choose a writable destination.
For the region recipe, pass `figure_path="region.png"`; it clears its owned
figure even if saving fails. For returned Matplotlib figures, save with
`figure.savefig(path)` and close only figures the calling workflow owns.

Advanced [execution contracts](contracts.md) and [point retention controls](point-optimization.md#plotting-and-scale)
describe the detailed evidence and resource policies.
