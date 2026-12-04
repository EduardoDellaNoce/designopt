"""
    DesignOptRsWrapper

Call the native DesignOptRs library from Julia through its versioned C interface.
The numerical methods run in Rust. Julia converts the values, owns the handles, and runs the callbacks.
The package uses only Base and Libdl. It does not load Python.

# Entry points
- `call(name, args...; kwargs...)` runs a registered native operation.
- `new_object(class, args...; kwargs...)` constructs a native class instance as an `Object`.
- `call_method(object, name, args...; kwargs...)` calls a method or reads a getter of an `Object`.
- `describe()` lists every operation and class with its signature, defaults, and documentation.

At load time, each native name that is a valid, unused Julia identifier also becomes a module function.
For example, `DesignOptRsWrapper.sample_box(box, 20)` equals `call("sample_box", box, 20)`.
`?DesignOptRsWrapper.sample_box` shows the native documentation.

# Values
The wrapper copies every input into native storage before the call. Every result is a new Julia value.
Native records become `NamedTuple` values, and native None becomes `nothing`.
NaN, signed zeros, and infinities keep their bit patterns. None and NaN stay distinct.
Arrays keep their shape: one sample per row. Index arrays keep their native zero-based meaning.

# Handles and owner threads
A handle is a `Value`, an `Object`, or a callback that holds native memory.
Its owner thread is the Julia thread that created it. Use each handle only on its owner thread.
Close each handle with `close`. A finalizer only queues the release; see `drain_releases!`.
Create handles at run time. A handle in a precompiled global, serialized data, or a system image is not valid.

# Result status and errors
A normal return does not mean that a method succeeded.
A native result reports the outcome in its own fields, such as `status`, `success`, and `feasible`.
A `DesignOptError` means that the interface call itself failed, for example on invalid input.
A Julia callback exception propagates unchanged; see `Callback`.

# Examples
```julia
using DesignOptRsWrapper
rosenbrock(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
bounds = new_object("PointBounds", [-2.0, -1.0], [2.0, 3.0])
try
    result = call("limited_memory_bfgs", rosenbrock, [-1.2, 1.0], bounds)
    println((result.status, result.point))
finally
    close(bounds)
end
```
"""
module DesignOptRsWrapper

using Libdl

export call, new_object, call_method, describe, diagnostics, library_path
export Object, Value, IndexArray, Callback, NativeCallback, Scope, request, drain_releases!
export callback_backtrace, last_error_details, DesignOptError, BindingError, InvalidInputError, ValueTypeError
export NumericalError, EvaluationError, DesignOptIOError, CallbackError
export UnsupportedError, BusyError, WrongThreadError, ABIMisuseError, NativePanicError

include("abi.jl")
include("values.jl")
include("callbacks.jl")
include("operations.jl")

"""
    __init__()

Open the native library, check C interface version 1.0, create the callback trampolines,
and read the operation registry to define the module functions.
Julia runs this hook at load time, so the precompile image holds no process address.
"""
function __init__()
    _initialize_library!()
    _initialize_callbacks!()
    _initialize_operations!()
    return nothing
end

end # module
