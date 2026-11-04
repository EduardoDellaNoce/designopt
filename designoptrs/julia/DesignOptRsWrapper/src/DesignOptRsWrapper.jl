"""
    DesignOptRsWrapper

Call the native DesignOptRs numerical library through its versioned C interface.
The package uses Base and Libdl only. It does not load Python.
Records become NamedTuple values. None becomes `nothing`. Nonfinite reals stay nonfinite.
Algorithm status and diagnostics remain native result fields.

Use `call(name, args...; kwargs...)`, `new_object`, and `call_method` for every registry name.
Runtime-generated module functions provide the same calls with native names.
See `describe()` for signatures, numerical domains, defaults, and method documentation.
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

Open the native library, check C interface version 1.0, and read the operation registry.
This runtime hook creates callback addresses and generated functions after precompilation.
No numerical operation runs here. No process address is saved in the precompile image.
"""
function __init__()
    _initialize_library!()
    _initialize_callbacks!()
    _initialize_operations!()
    return nothing
end

end # module
