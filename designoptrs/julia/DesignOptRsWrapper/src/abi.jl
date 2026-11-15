# C interface declarations, library discovery, and transport errors.

const _ABI_VERSION = UInt32(0x00010000)
const _library = Ref{Ptr{Cvoid}}(C_NULL)
const _library_file = Ref("")
const _ERROR_DETAILS_KEY = :DesignOptRsWrapper_last_error_details
const _ABI_SYMBOLS = (
    :dopt_abi_version, :dopt_describe, :dopt_error_kind, :dopt_error_message,
    :dopt_error_details, :dopt_error_free, :dopt_value_new_none, :dopt_value_new_bool,
    :dopt_value_new_int, :dopt_value_new_uint, :dopt_value_new_real,
    :dopt_value_new_text, :dopt_value_new_real_array, :dopt_value_new_bool_array,
    :dopt_value_new_index_array, :dopt_value_new_list, :dopt_value_list_push,
    :dopt_value_new_record, :dopt_value_record_insert, :dopt_value_new_object,
    :dopt_value_new_callback, :dopt_value_kind, :dopt_value_as_bool,
    :dopt_value_as_int, :dopt_value_as_uint, :dopt_value_as_real,
    :dopt_value_as_text, :dopt_value_array, :dopt_value_list_len,
    :dopt_value_list_get, :dopt_value_record_len, :dopt_value_record_entry,
    :dopt_value_record_get, :dopt_value_as_object, :dopt_value_clone,
    :dopt_value_free, :dopt_object_retain, :dopt_object_release,
    :dopt_object_class, :dopt_call, :dopt_new, :dopt_call_method,
    :dopt_scope_request, :dopt_scope_set_message, :dopt_diagnostics,
)
# One address slot per C symbol. `_initialize_library!` fills every slot at run time, so the
# precompile image keeps only null addresses. `@capi` reads its slot by a literal field name.
# The compiler resolves that field access, so a C call needs no table lookup.
const _addresses = NamedTuple{_ABI_SYMBOLS}(ntuple(_ -> Ref{Ptr{Cvoid}}(C_NULL), length(_ABI_SYMBOLS)))

"""A C interface failure. Solver termination remains in native result fields."""
abstract type DesignOptError <: Exception end

"""
    BindingError <: DesignOptError

Represent a native interface failure with message and copied pure Julia details.
Concrete status subtypes accept (message::AbstractString, details::Union{Nothing,NamedTuple}=nothing).
Details use schema designopt.error-details/1, or nothing when evidence is unavailable.
Nested None, real bit patterns, arrays, lists, and records remain intact.
No error payload retains a native value, object, callback, scope, or pointer.
This makes error evidence independent of the creating native thread and handle lifetime.
Original Julia callback exceptions are not converted to BindingError.
Use last_error_details() to inspect native evidence alongside those original exceptions.
"""
abstract type BindingError <: DesignOptError end

for (name, description) in (
    (:InvalidInputError, "The native interface rejected an input value or option."),
    (:ValueTypeError, "A native value has the wrong type."),
    (:NumericalError, "The native operation reported a numerical failure."),
    (:EvaluationError, "A native objective or model evaluation failed."),
    (:DesignOptIOError, "The native operation reported an input/output failure."),
    (:CallbackError, "A callback failed without an available Julia exception."),
    (:UnsupportedError, "The native interface does not support this operation."),
    (:BusyError, "A native object or scope is already active."),
    (:WrongThreadError, "A handle was used outside its owner thread."),
    (:ABIMisuseError, "A C interface ownership or pointer contract was violated."),
    (:NativePanicError, "The C interface caught a Rust panic."),
)
    documentation = description * "\n\n    $name(message::AbstractString, details::Union{Nothing,NamedTuple}=nothing)\n\n" *
        "Return this native status error with copied message text and independent pure evidence.\n" *
        "Details must use schema designopt.error-details/1, or nothing when unavailable.\n" *
        "The constructor performs no numerical work and retains no native handles.\n"
    @eval begin
        @doc $documentation struct $name <: BindingError
            message::String
            details::Union{Nothing,NamedTuple}
            """Copy message text and optional validated pure details into a new native status error."""
            function $name(message::AbstractString, details::Union{Nothing,NamedTuple}=nothing)
                return new(String(message), _copy_error_details(details))
            end
        end
    end
end

const _ERROR_TYPES = (
    InvalidInputError, ValueTypeError, NumericalError, EvaluationError,
    DesignOptIOError, CallbackError, UnsupportedError, BusyError,
    WrongThreadError, ABIMisuseError, NativePanicError,
)

"""Print a C interface error's concrete type and native message to the supplied stream."""
function Base.showerror(io::IO, error::DesignOptError)
    print(io, nameof(typeof(error)), ": ", error.message)
end

"""Return the runtime address in one symbol slot; reject calls before initialization."""
@inline function _address(slot::Base.RefValue{Ptr{Cvoid}})::Ptr{Cvoid}
    _library[] == C_NULL && throw(ABIMisuseError("DesignOptRsWrapper is not initialized"))
    return slot[]
end

"""
    @capi name return_type (argument_types...) arguments...

Call one C symbol through its runtime address. Preserve every argument owner during C execution.
Argument type tuples remain literal for Julia's foreign function interface.
Array callers also preserve any parent whose pointer they pass.
The address comes from the slot `_addresses.name`; an unknown name fails when the call runs.
"""
macro capi(name, return_type, argument_types, arguments...)
    variables = [gensym(:c_argument) for _ in arguments]
    assignments = [:(local $variable = $argument) for (variable, argument) in zip(variables, arguments)]
    invocation = :(ccall(_address(_addresses.$name), $return_type, $argument_types, $(variables...)))
    preserved = isempty(variables) ? invocation : :(GC.@preserve $(variables...) $invocation)
    return esc(quote
        $(assignments...)
        $preserved
    end)
end

"""
    library_path()::String

Return the absolute path of the loaded DesignOptRs C library.
The library remains loaded until process exit, because finalizers can queue native releases.
"""
function library_path()::String
    return _library_file[]
end

"""Keep one native boundary on its entering Julia thread. Restore the calling task's scheduling state afterward."""
function _on_thread(run::F) where {F}
    task = current_task()
    sticky = task.sticky
    task.sticky = true
    try
        return run()
    finally
        task.sticky = sticky
    end
end

"""Detect Julia precompile output generation without requiring Base.generating_output, which Julia 1.10 lacks."""
function _generating_output()::Bool
    return ccall(:jl_generating_output, Cint, ()) != 0
end

"""Find the shared library from the environment or the package-relative release folder."""
function _find_library()::String
    if haskey(ENV, "DESIGNOPTRS_LIBRARY")
        path = abspath(ENV["DESIGNOPTRS_LIBRARY"])
        isfile(path) || throw(ArgumentError("DESIGNOPTRS_LIBRARY is not a file: $path"))
        return path
    end
    release = normpath(joinpath(@__DIR__, "..", "..", "..", "target", "release"))
    filename = Sys.iswindows() ? "designopt_c.dll" :
        Sys.isapple() ? "libdesignopt_c.dylib" : "libdesignopt_c.so"
    path = joinpath(release, filename)
    isfile(path) || throw(ArgumentError(
        "DesignOptRs C library is missing: $path. Set DESIGNOPTRS_LIBRARY to its absolute path.",
    ))
    return path
end

"""Clear every symbol slot, so no address of an earlier or failed load remains."""
function _clear_addresses!()
    for slot in _addresses
        slot[] = C_NULL
    end
    return nothing
end

"""Load and validate all C symbols at runtime. Do not store addresses during precompilation."""
function _initialize_library!()
    _clear_addresses!()
    _library[] = C_NULL
    _library_file[] = ""
    path = _find_library()
    handle = Libdl.dlopen(path)
    try
        for name in _ABI_SYMBOLS
            _addresses[name][] = Libdl.dlsym(handle, name)
        end
        _library[] = handle
        version = @capi dopt_abi_version UInt32 ()
        version == _ABI_VERSION || throw(ABIMisuseError(
            "expected DesignOptRs C interface 1.0; received version $(string(version; base=16))",
        ))
        _library_file[] = path
    catch
        _library[] = C_NULL
        _clear_addresses!()
        Libdl.dlclose(handle)
        rethrow()
    end
    return nothing
end

"""Copy a borrowed UTF-8 byte span to String, including embedded NUL bytes."""
function _copy_text(pointer::Ptr{UInt8}, byte_count::Csize_t)::String
    byte_count <= typemax(Int) || throw(ABIMisuseError("native text exceeds Julia's addressable size"))
    byte_count == 0 && return ""
    pointer == C_NULL && throw(ABIMisuseError("native text has a null pointer with nonzero length"))
    return unsafe_string(pointer, Int(byte_count))
end

"""Copy one plain error-evidence tree, rejecting handles, callbacks, pointers, and unsupported Julia values."""
function _copy_plain_error_value(value)
    if value === nothing || value isa Union{Bool,Int64,UInt64,Float64,String}
        return value
    elseif value isa NamedTuple
        return NamedTuple{keys(value)}(map(_copy_plain_error_value, values(value)))
    elseif value isa AbstractArray{Bool}
        return Array{Bool}(value)
    elseif value isa Union{Array{Float64},Array{UInt64}}
        return copy(value)
    elseif value isa Vector
        return map(_copy_plain_error_value, value)
    end
    throw(ABIMisuseError("error details must contain only plain Julia data; received $(typeof(value))"))
end

"""Validate an optional schema-1 error record and return an independent pure Julia copy."""
function _copy_error_details(details::Union{Nothing,NamedTuple})::Union{Nothing,NamedTuple}
    details === nothing && return nothing
    hasproperty(details, :schema) && details.schema == "designopt.error-details/1" ||
        throw(ABIMisuseError("error details require schema designopt.error-details/1"))
    return _copy_plain_error_value(details)
end

"""Store an independent pure error-evidence snapshot for the calling task."""
function _publish_error_details!(details::Union{Nothing,NamedTuple})
    task_local_storage(_ERROR_DETAILS_KEY, _copy_error_details(details))
    return nothing
end

"""
    last_error_details()::Union{Nothing,NamedTuple}

Return an independent pure copy of the calling task's latest native error evidence.
Return nothing when native evidence is unavailable.
Each outer call, new_object, or call_method clears the previous snapshot before native work.
Nested calls can publish evidence within that operation. Successful cleanup does not erase it.
Every failed native status check replaces the snapshot, including failing accessors outside an outer operation.
Unavailable evidence clears it to nothing. A Julia validation error without a native status check need not change it.
Native BindingError instances also retain their own independent details copy.
An original Julia callback exception keeps its identity and original captured callback backtrace.
Its associated native details remain here rather than inside a replacement exception.
Copies contain no native handles and remain valid after native errors and temporary values are freed.
This evidence does not change native solver status or certify a successful numerical result.
"""
function last_error_details()::Union{Nothing,NamedTuple}
    return _copy_error_details(get(task_local_storage(), _ERROR_DETAILS_KEY, nothing))
end

"""Copy owned C error details to pure Julia data and free the temporary value on this owner thread."""
function _read_error_details(error::Ptr{Cvoid})::Union{Nothing,NamedTuple}
    out = Ref{Ptr{Cvoid}}(C_NULL)
    failure = Ref{Ptr{Cvoid}}(C_NULL)
    try
        status = @capi dopt_error_details Int32 (Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) error out failure
        # An accessor failure must not recursively request its own error details.
        _check(status, failure[]; read_details=false)
        details = _decode(out[], true)
        details === nothing && return nothing
        details isa NamedTuple || throw(ABIMisuseError("error details must be a record or None"))
        return _copy_error_details(details)
    finally
        _free_value(out[])
    end
end

"""Copy native error text and optional plain evidence, then consume the owned error handle exactly once."""
function _take_error(status::Integer, error::Ptr{Cvoid}; read_details::Bool=true)
    message = "DesignOptRs C interface returned status $status"
    details = nothing
    try
        if error != C_NULL
            text = Ref{Ptr{UInt8}}(C_NULL)
            byte_count = Ref{Csize_t}(0)
            access = @capi dopt_error_message Int32 (Ptr{Cvoid}, Ref{Ptr{UInt8}}, Ref{Csize_t}) error text byte_count
            access == 0 && (message = _copy_text(text[], byte_count[]))
            if read_details
                details = try
                    _read_error_details(error)
                catch
                    # Optional evidence must not replace the native error category or message.
                    nothing
                end
            end
        end
    finally
        if error != C_NULL
            @capi dopt_error_free Cvoid (Ptr{Cvoid},) error
        end
    end
    return (message=message, details=details)
end

"""Throw the native status subtype with pure evidence. Consume the error; successful cleanup keeps prior task evidence."""
function _check(status::Integer, error::Ptr{Cvoid}=C_NULL; read_details::Bool=true)
    if status == 0
        error != C_NULL && (@capi dopt_error_free Cvoid (Ptr{Cvoid},) error)
        return nothing
    end
    data = _take_error(status, error; read_details=read_details)
    _publish_error_details!(data.details)
    1 <= status <= length(_ERROR_TYPES) || throw(ABIMisuseError(data.message, data.details))
    throw(_ERROR_TYPES[Int(status)](data.message, data.details))
end

"""Free an owned native value. Return no value; propagate release errors."""
function _free_value(pointer::Ptr{Cvoid})
    pointer == C_NULL && return nothing
    status = @capi dopt_value_free Int32 (Ptr{Cvoid},) pointer
    _check(status)
    return nothing
end

"""Release one native object reference. Return no value; propagate release errors."""
function _free_object(pointer::Ptr{Cvoid})
    pointer == C_NULL && return nothing
    status = @capi dopt_object_release Int32 (Ptr{Cvoid},) pointer
    _check(status)
    return nothing
end
