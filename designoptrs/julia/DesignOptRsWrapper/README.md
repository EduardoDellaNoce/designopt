# DesignOptRsWrapper for Julia

This package calls the native DesignOptRs numerical library through C interface version 1.0.
It uses Base and Libdl at runtime. Tests add the Test standard library.
It does not load Python. It has no external Julia package dependency.

The scope covers core geometry and numerics, point optimization, SSO, regions, surrogate models, and truss analysis.
Callbacks and native diagnostics are included. GUI, file I/O, plotting, and applications are excluded, because the host language owns them.
The registry lists only operations present in the loaded native library.

Julia 1.10 or later is required. Local qualification uses Julia 1.13.2.
The interface is under development. Qualify the exact native library and package sources together.

## Load the package

Build the DesignOptRs C library through the maintained designoptrs qualification workflow.
Set the library location before starting Julia:

~~~powershell
$juliaPreviousLibrary = [Environment]::GetEnvironmentVariable('DESIGNOPTRS_LIBRARY', 'Process')
try {
    $env:DESIGNOPTRS_LIBRARY = 'C:\path\to\designoptrs\target\release\designopt_c.dll'
    julia --threads=2 --project=designoptrs/julia/DesignOptRsWrapper
} finally {
    [Environment]::SetEnvironmentVariable('DESIGNOPTRS_LIBRARY', $juliaPreviousLibrary, 'Process')
}
~~~

Without that variable, the package checks designoptrs/target/release relative to its installed folder.
The filenames are designopt_c.dll on Windows, libdesignopt_c.so on Linux, and libdesignopt_c.dylib on macOS.
An explicit environment path must name a file. A missing library fails with its path in the message.
The loader also requires every frozen C symbol and the exact interface version 1.0.
The library must provide dopt_error_details for typed native error evidence.

~~~julia
using DesignOptRsWrapper
println(library_path())
registry = describe()
println(registry.families)
println([operation.name for operation in registry.operations])
~~~

Keep the package inside designoptrs/julia for relative discovery. Otherwise use the environment variable.
The library stays loaded until process exit, so pending native references remain valid.

## Complete generic API

~~~julia
call(name::Union{Symbol,AbstractString}, args...; kwargs...)
new_object(class::Union{Symbol,AbstractString}, args...; kwargs...)::Object
call_method(object::Object, method::Union{Symbol,AbstractString}, args...; kwargs...)
describe()::NamedTuple
diagnostics()::NamedTuple
library_path()::String
Value(input)::Value
fetch(value::Value)
IndexArray(array::AbstractArray{<:Integer})
Callback(f; scoped::Bool=false)
native_callback(arguments...) # a NativeCallback received inside a callback
request(scope::Scope, service::Union{Symbol,AbstractString}, argument)
callback_backtrace()
last_error_details()::Union{Nothing,NamedTuple}
close(handle::Union{Value,Object,NativeCallback})
isopen(handle::Union{Value,Object,NativeCallback})::Bool
drain_releases!()::Int
~~~

call follows the registered operation's positional and keyword signature.
new_object follows its class constructor signature. call_method follows a native method or getter signature.
describe returns fresh metadata for implemented operations, classes, signatures, defaults, and documentation.
diagnostics returns current C interface counters without resetting them.
library_path returns the absolute loaded library path.

Value copies its input into native storage. fetch copies that storage back into Julia.
These functions support transport inspection without running a numerical method.
IndexArray selects unsigned native index data. Callback wraps a Julia callable.
request runs one counted native probe during a callback. callback_backtrace preserves the first callback failure's trace.
last_error_details returns copied native failure evidence for the calling task.
close releases an owned handle. isopen reads wrapper ownership without accessing the library.
drain_releases! releases finalizer-queued handles for the current thread and returns their count.

Use NamedTuple values for native options. Omitted options keep native defaults.
Unknown keys, fractional integer controls, and Boolean values used as real controls retain native rejection behavior.

~~~julia
bounds = new_object("PointBounds", [-2.0, -1.0], [2.0, 3.0])
try
    result = call("limited_memory_bfgs", objective, [-1.2, 1.0], bounds;
        options=(max_iterations=400, retain_history=true))
    println((result.status, result.success, result.counts))
finally
    close(bounds)
end
~~~

Here objective must be a finite scalar callback. The full executable example defines it explicitly.
Each numerical operation owns its input domain, algorithm, assumptions, and limits.
Read the operation's registry documentation before choosing controls.
The Julia layer performs value conversion and ownership management. It does not reimplement numerical methods.

## Native names and class members

The package reads dopt_describe during runtime initialization.
Safe, unused Julia identifiers become documented callable bindings under DesignOptRsWrapper.

~~~julia
box = DesignOptRsWrapper.DesignBox([-1.0, 0.5], [1.0, 0.5])
try
    samples = DesignOptRsWrapper.sample_box(box, 20; seed=9)
    println(box.dimension)
    println(box.contains(samples))
finally
    close(box)
end
~~~

Constructor bindings return Object instances. They do not introduce new Julia types.
object.property invokes a native getter. object.method(args...; kwargs...) invokes a native method.
call_method works for every member name. It also avoids collisions with Julia helper names.
propertynames(object) lists registered native getters and methods.
Use getfield only for wrapper debugging; pointer fields are never a public native-handle API.

A factory-only class has constructor=nothing in describe().
Its generated namespace exposes actual qualified factory operations, such as CandidateRegion.fit_box.
It has no callable public constructor. new_object returns the native no-public-constructor error.

Qualified names and names that collide with Julia bindings always have generic access:

~~~julia
region = call("CandidateRegion.fit_box", native_factory_arguments...)
~~~

The factory's signature comes from describe(). No missing argument or numerical default is invented.
Qualified factories on constructible classes also use generic call.
Runtime names use callable objects with call methods defined before initialization.
This avoids adding new call methods in a later Julia world age.
User callbacks use Base.invokelatest, so later-defined interactive methods remain callable.
Generated names stay module-qualified; generic functions form the small exported API.
Generated bindings and bound methods carry full native signatures and documentation.
Use Julia help or describe() to read them.

## Value domains and exact result signals

- Native None becomes nothing. missing is rejected with Julia TypeError.
- Bool remains Bool. Boolean scalars and arrays never become real data implicitly.
- Signed integers must fit Int64. Unsigned or large nonnegative integers must fit UInt64.
- Native unsigned scalars become Int64 when representable, otherwise UInt64.
- Real scalars and ordinary real arrays become Float64. Wider Julia real types can lose precision.
- Complex values are rejected, including values with zero imaginary parts.
- Text becomes String. Length-delimited UTF-8 preserves embedded NUL bytes.
- Tuples and nonnumeric vectors become native lists. Native lists return Julia vectors.
- NamedTuple and string/symbol-keyed dictionaries become records. Duplicate native keys are rejected.
- Records return ordered NamedTuple values. Dynamic keys support r[:status] and ordinary r.status access.
- Objects return independently owned Object references.
- Native callbacks inside a host callback become retained, scope-bound NativeCallback callables.
- Native callbacks outside a host scope become opaque owned Value handles. Re-encoding keeps their exact native kind.

Float64 NaN payloads, signed zeros, and infinities travel without numerical arithmetic.
None remains distinct from NaN and zero. Native numerical methods can still reject invalid nonfinite inputs.
Array indices keep their native numerical meaning. IndexArray does not convert one-based indices to zero-based indices.
Pass native zero-based output selections where the operation requires them.

DOPT_OK means that the binding call completed.
Algorithm termination, non-convergence, infeasibility, and unavailable evidence remain in native result fields.
Inspect status, solver_status, success, feasible, and message when the result provides them.
No C status or wrapper return value certifies global optimality.
Elapsed time, evaluation counts, optional history, and model evidence remain available when the native method supplies them.

## Array layout and views

Rows remain samples, as in the other maintained interfaces.
A matrix with shape (samples, features) keeps that shape in Julia.
Arrays up to rank 32 are supported, including rank-zero arrays, vectors, and empty dimensions.

Inputs other than a dense `Array{Float64}` are copied by logical Julia index into dense, standard column-major storage.
A dense `Array{Float64}` already has that storage, so it passes without this copy.
The C call receives positive element strides for that storage. The native layer copies the elements during the call.
Noncontiguous views and views with negative strides therefore work without passing unsafe buffer offsets.
The copy also supports transposes and permuted arrays.
Boolean data uses bytes containing only zero or one.

Native output arrays use row-major storage.
The wrapper reverses the shape, then reverses the axes with `permutedims!` from the borrowed native storage.
That is the only copy. Rank-zero and vector results use a direct copy. Empty arrays retain all dimensions.
This process changes storage order while preserving every logical index and Float64 bit pattern.

~~~julia
source = reshape(Float64.(1:24), 2, 3, 4)
value = Value(@view source[2:-1:1, :, 4:-2:1])
try
    copied = fetch(value)
    @assert copied == Array(@view source[2:-1:1, :, 4:-2:1])
finally
    close(value)
end
~~~

The input copy and output copy add memory traffic.
They buy independent lifetimes, safe strides, and consistent logical dimensions.
This package does not substitute cheaper numerical search policies to hide that cost.

## Callbacks, exceptions, and counted probes

Ordinary Julia functions automatically become callbacks.
Wrap callable structs in Callback. Callback(f) calls f(args...).
Callback(f; scoped=true) calls f(scope, args...).
The argument list and result types follow the owning native operation.
For example, an objective receives a copied real point vector and returns a finite real scalar.
A progress callback returns a strict Bool. True requests native termination.

The native library can retain callback references inside an Object.
A strong Julia token table keeps each callable alive until native release.
The C user_data field stores an integer token. It never stores a Julia heap-object address.
The C trampoline catches all Julia exceptions, including conversion exceptions.
No exception unwinds across C.

Each call, constructor call, or method call owns one failure latch.
The first callback exception and its original backtrace remain stored for that operation.
When a nested operation rethrows the same exception, the enclosing callback keeps the inner callback's saved trace.
Later callback attempts return failure without running more host code.
After native return, the wrapper throws the same Julia exception object.
Julia starts its active thrown backtrace after C returns.
callback_backtrace() returns a copy of the preserved raw callback trace in the calling task.
Use stacktrace(callback_backtrace()) to inspect that trace.
The next outer native operation clears the task's previous stored callback trace.

request(scope, service, argument) passes one raw value to a family-owned native service.
It does not build the operation positional/keywords envelope.
The service documentation defines its name and exact argument/output shape.
Use a tuple or record only when that service requires it.
Native adapters own probe counts and evaluation limits.
The Julia layer never duplicates objective evaluations to emulate a probe.
Foundation transport operations provide no fake objective, gradient, or solver service.

The point adapters expose point.objective for counted scalar probes at finite box-feasible points.
Other point services follow their owning adapter's documentation.
The exact four-argument MMA solver callback receives objective, initial_variables, bounds, and constraints.
Its first and fourth arguments are NativeCallback values. Call objective(initial_variables) or constraints(initial_variables)
to evaluate their existing native models. No Julia model or solver is substituted.
These calls use the bridge.callback scope service with one raw record:

~~~julia
request(scope, "bridge.callback",
    (callback=native_callback, arguments=(initial_variables,)))
~~~

The arguments field is a native LIST, so use a tuple rather than a numeric array.
NativeCallback re-encoding clones the same native CALLBACK value.
It never registers a new Julia host callback around the native callable.
Invocation and re-encoding expire with its enclosing scope.
Re-encoding is restricted to that original scope's bridge.callback request.
Passing a scope-bound NativeCallback into another operation, retained object, or callback result raises ABIMisuseError.
Retained storage stays safe until explicit close or queued finalizer release.
An opaque callback Value outside a scope has no direct invocation method.

Scopes expire when callbacks return. Later use raises ABIMisuseError.
Native reentrant scope use raises BusyError.
Do not retain a scope for asynchronous work.

## Native ownership and threads

Every initial C handle is owner-thread-affine, including plain value handles.
Objects and callbacks also retain native owner-thread affinity.
Using or closing a live wrapper from another Julia thread raises WrongThreadError before native access.
Share copied Julia arrays or records between threads. Create separate native handles on their destination thread.

Native boundaries temporarily pin the calling task to its entering Julia thread.
The wrapper restores the previous task scheduling state afterward, including exceptional returns.
This keeps internal locks and yielding callbacks from migrating live handles between native calls.
Do not change the task's sticky flag or schedule native callback work on another thread.
An Object remains affine after a call returns. A later task can only use it on that same owner thread.
The callbacks of a dynamic region also stay on its creating thread.
If native code queries the region on a worker thread, that query fails, and no Julia callback runs there.

Use try/finally and close for deterministic release.
Finalizers only enqueue references. They never call C on a garbage collector's chosen thread.
They do not wait for the queue lock. A busy lock causes the finalizer to register another attempt and return.
That attempt can run during a later garbage collection.
The next public native call drains the current owner's queue.
drain_releases! also drains it explicitly.
Draining releases queued entries only. Deferred finalizer attempts are not yet queued.
Another thread cannot drain that queue.
If its owner stops calling the package, pending references remain until explicit owner-thread drainage or process exit.
No automatic shutdown task or wrong-thread destructor is installed.
Allocation failure can still prevent queuing or re-registration. Explicit close provides deterministic release.
The native diagnostics leaked_handles counter reports native wrong-thread release attempts.
It does not count references still pending in Julia's release queues.

Callbacks can form ownership cycles if they capture their owning native wrapper.
Close such wrappers explicitly to break the cycle.
Do not close or mutate a handle while the same handle is active in native code.
Closing an Object during its active method raises BusyError before native release.
Same-object method reentry receives the native BusyError.

## Precompilation

Library discovery, symbol resolution, interface checks, callback addresses, and registry reads run in __init__.
The package stores no live process address in its own precompile image.
No numerical work runs while loading metadata.
The library path is resolved in each process rather than retained from a previous process.

Create native values, objects, and callback registrations at runtime.
Do not save handles, scopes, raw pointers, or callback tokens in precompile globals, serialized data, or system images.
The wrapper cannot restore a native object from a process pointer.
Copied Julia arrays and records contain no native handle when their nested values contain no Object, Value, or NativeCallback.
Generic call, new_object, and call_method always work independently of generated name availability.
Optional binding creation is deferred while another package is generating precompile output.
Normal runtime initialization creates those bindings in the running process.

## Errors and warnings

DesignOptError is the common interface-error type.
Native status exceptions inherit BindingError, which inherits DesignOptError.
The C statuses map to InvalidInputError, ValueTypeError, NumericalError, EvaluationError,
DesignOptIOError, CallbackError, UnsupportedError, BusyError, WrongThreadError, ABIMisuseError, and NativePanicError.
Each BindingError preserves its native message and an independent pure details field.
The details field is nothing when the C accessor returns owned None.
Present details are a NamedTuple with schema="designopt.error-details/1".
The wrapper preserves all fields and their nesting.
Fields can include case_id, geometry_status, region_operation, and truss_rejection.
Partial evaluation frames contain copied plain deficit data, rather than DesignEvaluation handles.
Typed arrays retain logical shape and real bit patterns. Unavailable fields remain nothing.
Julia can store Boolean arrays in packed BitArray storage.
The evidence copier accepts packed and ordinary Boolean arrays and creates independent dense Boolean copies.
No error detail retains a Value, Object, NativeCallback, Scope, Julia callable, or native pointer.
The wrapper frees both temporary details storage and the native error before throwing a BindingError.
Its copied evidence remains usable after native handles close or the error moves between Julia threads.

Callback failures with a captured Julia exception throw that original object instead.
The wrapper does not mutate or wrap arbitrary Julia exceptions to add details.
callback_backtrace() retains the original callback trace.
Nested trace reuse also checks the wrapper's propagation frame. Equal fieldless exceptions alone do not select an earlier trace.
last_error_details() returns an independent pure copy of any accompanying native evidence.
It returns nothing when evidence is unavailable.
Each outer call, new_object, or call_method clears the previous task-local snapshot before native work.
Nested calls can publish evidence during that operation.
Successful close, release draining, describe, and diagnostics do not erase the snapshot.
Every failed native status check replaces the snapshot, including failing accessors outside an outer operation.
Unavailable evidence clears it to nothing.
A Julia validation error without a native status check need not change it.
Keep the returned copy when later operations must not replace the inspected evidence.
While reading a native error, unavailable or invalid optional evidence becomes nothing.
It cannot replace the native error category, message, or a latched original host exception.
Directly constructing a BindingError subtype copies its supplied details but does not publish task-local state.

Native scope-service panics cannot become successful results when host code catches the immediate error.
The C interface poisons that callback frame. Later requests report a panic.
After the host returns, native code propagates the saved panic and poisons active native object borrows.
An earlier original callback failure keeps first-failure precedence.
These native panic rules do not require a Julia exception to cross C.

Unknown operation names return UnsupportedError. A numerical result can still report a normal unsuccessful termination.

Native warnings emit Julia warning log entries.
Each entry keeps the native message and category metadata.
No new warning category or algorithm status is inferred.

## Learning examples

Include an example in an interactive Julia session, then call its named function.
Each example returns copied results so native handles can close before further inspection.

- examples/box_and_deficits.jl explains fixed coordinates, row-aligned requirements, and signed scores.
- examples/lbfgs_rosenbrock.jl explains an objective, analytic gradient, progress stop policy, and retained history.
- examples/gaussian_process.jl explains two-output fitting, latent uncertainty, fitted scales, and native evidence.

The examples preserve native defaults unless they explicitly show a named control.
The Gaussian process example keeps its full native search policy.
Changing a numerical search policy can change fit quality; such changes require explicit choices.

## Local qualification

Run package checks as an ordinary user. Julia 1.13.2 is the locally qualified runtime.
Set DESIGNOPTRS_LIBRARY to the qualified release library.
Use two default Julia threads for the owner-thread tests.
Keep package, behavior, and static qualification results in separate artifact folders.

The default test suite includes error_and_finalizer_lifetimes.jl and error_details.jl.
It also requires foundation.jl and the four numerical component files:
core.jl, point.jl, sso_regions.jl, and surrogate.jl.
A full run requires all these component files; it does not create placeholders.
Set DESIGNOPT_JULIA_FOUNDATION_ONLY=1 only for an explicitly partial foundation run.
That partial mode skips the error-details production fixture, which requires the S3 family.
Missing files fail the full suite with their family names.

Run the full package suite from the repository root using a fresh artifact copy.
Pkg can create or update Project.toml and Manifest.toml during resolution.
The following command keeps those writes and qualification logs inside .artifacts.
It restores both environment variables after success or failure.

~~~powershell
$juliaQualificationName = [DateTime]::Now.ToString('yyyy-MM-dd-HH-mm-ss') + '_julia-package-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
$juliaQualificationRoot = Join-Path (Join-Path (Get-Location).Path '.artifacts') $juliaQualificationName
New-Item -ItemType Directory -Path $juliaQualificationRoot -ErrorAction Stop | Out-Null
$juliaPackageCopy = Join-Path $juliaQualificationRoot 'DesignOptRsWrapper'
Copy-Item -LiteralPath 'designoptrs/julia/DesignOptRsWrapper' -Destination $juliaPackageCopy -Recurse -ErrorAction Stop
$juliaQualifiedLibrary = (Resolve-Path -LiteralPath 'designoptrs/target/release/designopt_c.dll' -ErrorAction Stop).Path
$juliaQualificationStdout = Join-Path $juliaQualificationRoot 'stdout.log'
$juliaQualificationStderr = Join-Path $juliaQualificationRoot 'stderr.log'
$juliaPreviousThreads = [Environment]::GetEnvironmentVariable('JULIA_NUM_THREADS', 'Process')
$juliaPreviousLibrary = [Environment]::GetEnvironmentVariable('DESIGNOPTRS_LIBRARY', 'Process')
try {
    $env:JULIA_NUM_THREADS = '2'
    $env:DESIGNOPTRS_LIBRARY = $juliaQualifiedLibrary
    julia --startup-file=no --history-file=no --threads=2 "--project=$juliaPackageCopy" -e 'using Pkg; Pkg.test()' 1> $juliaQualificationStdout 2> $juliaQualificationStderr
    if ($LASTEXITCODE -ne 0) {
        throw "Julia package qualification failed. Read logs in $juliaQualificationRoot."
    }
} finally {
    [Environment]::SetEnvironmentVariable('JULIA_NUM_THREADS', $juliaPreviousThreads, 'Process')
    [Environment]::SetEnvironmentVariable('DESIGNOPTRS_LIBRARY', $juliaPreviousLibrary, 'Process')
}
~~~

Use the copied package for separate precompilation, example runs, and native result comparisons.
The source targets the revision 2 header at ../../crates/designopt-capi/include/designopt.h.
Revision 2 adds dopt_error_details. The unreleased C interface version remains 1.0.
Its authoritative machine-readable registry schema comes from the implemented bridge describe method.
API.md defines callback protocols and operation argument conventions.

The repository's MIT OR Apache-2.0 license applies. See ../../LICENSE-MIT and ../../LICENSE-APACHE.
