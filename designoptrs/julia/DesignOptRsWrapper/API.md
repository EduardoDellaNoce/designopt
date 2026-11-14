# Julia API

This document defines the maintained Julia interface to the native DesignOptRs numerical library.
The package uses Base and Libdl. See README.md for loading and isolated local qualification.

```julia
using DesignOptRsWrapper

call(name::Union{Symbol,AbstractString}, args...; kwargs...)
new_object(class::Union{Symbol,AbstractString}, args...; kwargs...)::Object
call_method(object::Object, method::Union{Symbol,AbstractString}, args...; kwargs...)
describe()::NamedTuple
diagnostics()::NamedTuple
last_error_details()::Union{Nothing,NamedTuple}
Value(input)
fetch(value::Value)
Callback(f; scoped::Bool=false)
native_callback(args...) # NativeCallback decoded inside a host callback
request(scope::Scope, service::Union{Symbol,AbstractString}, argument)
close(handle::Union{Object,Value,NativeCallback})
drain_releases!()
```

`call` returns native values. Records become ordered `NamedTuple` values.
`nothing`, `NaN`, and infinity remain distinct. Native status fields remain unchanged.
`DOPT_OK` only means that the binding call completed.
Native option records use `NamedTuple`, for example `options=(max_iterations=100,)`.
Real arrays use logical Julia indices. Rows remain samples.
Arrays are copied into native storage during C calls. Other than dense `Array{Float64}` inputs, they are first copied to dense Julia storage. Views with negative strides are supported by that copy.
Boolean arrays stay Boolean. Complex arrays and `missing` are rejected.
Real arrays, including integer arrays, become native Float64 arrays. Boolean arrays remain separate.
Use `IndexArray(a)` for unsigned index arrays. Use a tuple for a native heterogeneous list.
`Value(input)` and `fetch(value)` provide an owned value round trip without a numerical operation.
Close values explicitly, as with objects. Finalizers only enqueue their release.
A busy queue lock defers the finalizer to another attempt. It never waits inside garbage collection.
Public native boundaries pin the calling task to its entering thread and restore its previous scheduling state.

Ordinary Julia functions become callbacks automatically. Wrap callable structs in `Callback`.
`Callback(f)` calls `f(args...)`. `Callback(f; scoped=true)` calls `f(scope, args...)`.
Callback arguments are owned Julia copies. Callback results follow the same value conversion rules.
Callback exceptions never cross C. The first original exception is thrown after the native call returns.
`callback_backtrace()` returns that failure's captured Julia backtrace in the calling task.
Nested operations that rethrow the same exception retain the inner callback's original trace.
Callbacks and native handles remain on their creating Julia thread.
Do not yield to a different thread inside a callback.
Scopes expire when their callback returns. Never store one for later use.
Scope services receive one raw native value. Its shape follows the family's service documentation.
They do not receive the positional/keywords operation envelope.
Native CALLBACK arguments decode as retained NativeCallback values bound to the enclosing Scope.
Call them with ordinary positional arguments, or pass them unchanged through
request(scope, "bridge.callback", (callback=native_callback, arguments=(argument,))).
The arguments field must be a tuple or other native LIST, not a numeric Julia array.
The exact four-argument MMA solver callback therefore receives
(objective::NativeCallback, initial_variables, bounds::Object, constraints::NativeCallback).
Invocation and re-encoding expire when the enclosing scope returns. Close retained callbacks explicitly.
Re-encoding is allowed only inside that scope's bridge.callback request. Native callbacks cannot escape through a new object or callback return.
Native CALLBACK outputs outside a host scope decode as opaque owned Value handles.
No native invocation is available on such a Value. Re-encoding preserves its CALLBACK kind.

Native status exceptions inherit BindingError <: DesignOptError.
Their message field preserves native text. Their details field contains a copied pure NamedTuple or nothing.
Present details require schema="designopt.error-details/1". None remains nothing.
All nested fields remain intact, including case_id, geometry_status, region_operation, and truss_rejection.
Partial evaluation frames contain plain copied data, never DesignEvaluation handles.
Objects, callbacks, scopes, pointers, and arbitrary Julia objects are rejected in details.
Native real bit patterns, array shapes, and unavailable fields remain unchanged.
Ordinary and packed Boolean arrays are accepted as plain evidence and copied into independent dense Boolean arrays.
The temporary C details Value and error handle are freed before a native exception propagates.

Original Julia callback exceptions retain identity and their captured callback_backtrace().
They are not wrapped or mutated to add fields.
last_error_details() exposes their accompanying native evidence through task-local pure data.
It returns an independent copy. Each outer call/new_object/call_method clears the previous snapshot.
Nested operations can publish evidence within that outer operation.
Successful close, release draining, and metadata access do not erase the snapshot.
Every failed native status check replaces the snapshot, including failing accessors outside an outer operation.
If that failure has no available evidence, the snapshot becomes nothing.
A Julia validation error without a native status check need not change the snapshot.
Optional evidence-copy failures preserve the native error category and message, with details unavailable.
Captured details remain valid after native handles close or another operation starts.
The native C interface is ABI 1.0, header revision 2, including dopt_error_details.

Registry names become module functions at runtime, when safe Julia identifiers do not collide.
Call generated names as `DesignOptRsWrapper.sample_box(...)` or `DesignOptRsWrapper.DesignBox(...)`.
These constructor functions return `Object`, rather than new Julia types.
Generic functions above work for every registry name, including names that cannot be generated.
`object.method(args...; kwargs...)` calls a native method.
`object.property` reads a native getter described by the registry.
`call_method` always works, including when a member name collides with a Julia field.

The full test runner includes transport checks and these numerical component suites:

- Core: test/core.jl
- Point: test/point.jl
- SSO and regions: test/sso_regions.jl
- Surrogates: test/surrogate.jl

`test/runtests.jl` includes each file when present. Missing family files require explicit
`DESIGNOPT_JULIA_FOUNDATION_ONLY=1`; the default suite reports missing family files as failures.
Tests use only `Test`, `Libdl`, and `Base`. Tests must close native objects explicitly.
Library selection uses `DESIGNOPTRS_LIBRARY`, then the package-relative designoptrs release library.
The C interface header is ../../crates/designopt-capi/include/designopt.h.
Run qualification from a fresh artifact copy, as shown in README.md.
