# DesignOptRsWrapper for Julia

DesignOptRsWrapper calls the native DesignOptRs library from Julia, through its C interface.
Use it to run the DesignOptRs optimizers, solution space methods, surrogate models, and truss analysis from Julia.
It needs only Base and Libdl: no Python and no other Julia package.
The numerical algorithms stay in Rust. Julia converts the values, owns the handles, and runs your callbacks.
Plotting, file input and output, and the Box X-Ray application are not part of this interface.

## Load the package

The package requires Julia 1.10 or later.

1. Build the C library from `designoptrs`: `cargo build --release -p designopt-capi`.
2. Start Julia with the package as the active project:

```powershell
julia --threads=2 --project=designoptrs/julia/DesignOptRsWrapper
```

The package finds the library in `designoptrs/target/release`, relative to its own folder.
To load another copy, set the `DESIGNOPTRS_LIBRARY` environment variable to the library file before Julia starts.
The file is `designopt_c.dll` on Windows, `libdesignopt_c.so` on Linux, and `libdesignopt_c.dylib` on macOS.
A missing file fails with its path in the message. A library with another C interface version fails to load.
`library_path()` returns the loaded file.

## Minimize a function

```julia
using DesignOptRsWrapper

rosenbrock(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2  # minimum at (1, 1)

bounds = new_object("PointBounds", [-2.0, -1.0], [2.0, 3.0])
try
    result = call("limited_memory_bfgs", rosenbrock, [-1.2, 1.0], bounds;
        options=(max_iterations=400,))  # omitted options keep the native defaults
    println((result.status, result.success, result.point))
finally
    close(bounds)  # release the native object on this thread
end
```

A successful call does not mean a successful optimization.
The call returns normally when the solver stops at its iteration limit or ends infeasible.
Check `status`, `success`, and `feasible` in the result before you use the design.
A Julia exception means that the call itself failed, for example with invalid input.

## Call native operations

Every native operation is available through these generic functions:

| Function | Use it for |
| --- | --- |
| `call(name, args...; kwargs...)` | Run an operation, such as `"sample_box"` or `"optimize_box"`. |
| `new_object(class, args...; kwargs...)` | Construct a native class instance, such as `"DesignBox"`. |
| `call_method(object, name, args...; kwargs...)` | Call a method or read a getter of an object. |
| `describe()` | Read every operation and class with its signature, defaults, and documentation. |

At load time, the package also creates a Julia function for each native name that is a valid, unused identifier:

```julia
box = DesignOptRsWrapper.DesignBox([-1.0, 0.5], [1.0, 0.5])  # the second coordinate is fixed
try
    samples = DesignOptRsWrapper.sample_box(box, 20; seed=9)
    println(box.dimension, " ", all(box.contains(samples)))
finally
    close(box)
end
```

`object.name` reads a getter and `object.name(args...)` calls a method. Use `?DesignOptRsWrapper.sample_box`
or `describe()` to read the native documentation. A class without a public constructor, such as `CandidateRegion`,
holds its factories: `DesignOptRsWrapper.CandidateRegion.fit_box(...)`. Other qualified names, and names that
collide with a Julia binding, are available through `call` only.

## Rules for values, threads, and handles

- **Values are copied.** Inputs are copied into native storage before the call, and results are new Julia values.
  Options are `NamedTuple` records, and records come back as `NamedTuple` values: read `result.status`.
- **Strict types.** Native None is `nothing`, and `missing` is rejected. Booleans never become numbers.
  Integers must fit `Int64` or `UInt64`, and complex values are rejected. Reals become `Float64`.
- **None is not NaN.** NaN, signed zeros, and infinities travel unchanged.
- **Samples are rows.** A matrix with shape `(samples, features)` keeps that shape in Julia.
  Views, transposes, and other layouts are copied into dense storage first. Indices keep their native zero-based meaning.
- **One owner thread.** Every `Value`, `Object`, and callback belongs to the Julia thread that created it.
  Use on another thread raises `WrongThreadError`. Share copied Julia data between threads, not handles.
  The package pins a task to its thread during each native call. Do not change the `sticky` flag of that task.
- **Close what you create.** Use `try`/`finally` and `close`. A finalizer only queues a release for the owner thread,
  and the next native call on that thread, or `drain_releases!()`, performs it.
  A callback that captures its own native object forms a cycle; close such an object explicitly.
- **No concurrent use of one object.** Reentry into a native object that is still busy raises `BusyError`.
- **Callback exceptions come back unchanged.** A plain function is a callback; wrap a callable struct in `Callback`.
  The first callback exception stops the operation, and the call throws that same exception object.
  `callback_backtrace()` returns its original trace.
- **Errors carry evidence.** Interface failures are subtypes of `DesignOptError`. Each `BindingError` has a message
  and copied `details`. `last_error_details()` returns the evidence of the last failed call in this task.
- **Handles do not survive precompilation.** Create values, objects, and callbacks at run time.
  Do not store them in precompiled globals, serialized data, or system images.

## Learn more

Each example defines a function. Include the file in an interactive session, then call that function.

- [box_and_deficits.jl](examples/box_and_deficits.jl): fixed coordinates, row-aligned requirements, and signed scores.
- [lbfgs_rosenbrock.jl](examples/lbfgs_rosenbrock.jl): an analytic gradient, a progress callback, and the retained history.
- [gaussian_process.jl](examples/gaussian_process.jl): a two-output Gaussian process with its uncertainty and fit evidence.

[CONTRIBUTING.md](../../CONTRIBUTING.md#test-the-julia-package) describes the test procedure.
DesignOptRsWrapper is licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
