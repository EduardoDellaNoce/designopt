# Julia callbacks for native code, scoped probe requests, and the first-failure latch.
# C receives an integer token into a rooted Julia table, never a pointer into the garbage-collected heap.

"""
    Callback(f; scoped::Bool=false)

Wrap a Julia callable `f` as a native callback argument.
A plain `Function` argument needs no wrapper. Use `Callback` for a callable struct or a scoped callback.

Native code calls `f(args...)`, or `f(scope, args...)` with `scoped=true`; see `Scope`.
The arguments are copied Julia values. The wrapper converts the return value as `Value(input)` does.
The callback runs synchronously on its owner thread: the thread that passed it to native code.
Do not move its work to another thread.

The first exception that a callback throws stops the operation.
After C returns, the operation throws that same exception object. `callback_backtrace` returns its trace.
"""
struct Callback{F}
    callable::F
    scoped::Bool
end

"""Construct a callback specification. Native code owns it only after it enters a native call."""
function Callback(callable::F; scoped::Bool=false) where {F}
    return Callback{F}(callable, scoped)
end

"""
    Scope

Access to the native probe services during one scoped callback.
A probe is a native evaluation that the active algorithm runs and counts, such as an objective evaluation.
Native code passes a scope as the first argument of a `Callback(f; scoped=true)`. Run probes with `request`.
The scope expires when its callback returns. A kept reference does not extend its lifetime.
"""
mutable struct Scope
    pointer::Ptr{Cvoid}
    owner::Int
    active::Bool
end

"""
    NativeCallback
    callback(arguments...)

Native callback that a Julia callback receives as an argument.
A call runs the `bridge.callback` request of the enclosing scope with the positional arguments.
It returns the copied result. The native service counts the evaluation and handles its failures.

The wrapper is valid only while its enclosing callback runs. After that, a call throws `ABIMisuseError`.
A call from another thread throws `WrongThreadError`. Pass the wrapper to native code only inside the
`callback` field of a `bridge.callback` request of the same scope.
`close(callback)` releases its native reference; it also works after the scope expires.
"""
struct NativeCallback <: Function
    value::Value
    scope::Scope
end

"""The first callback exception of one operation and its raw backtrace."""
struct _CallbackFailure
    exception::Any
    backtrace::Vector
end

"""The failure latch of one native operation: it keeps the first callback failure only."""
mutable struct _OperationContext
    first::Union{Nothing,_CallbackFailure}
end

"""A rooted callable and its owner thread. `scoped` is concrete, so the trampoline reads it without dynamic dispatch."""
struct _CallbackState
    callable::Any
    scoped::Bool
    owner::Int
end

"""The C `dopt_callback` layout. `user_data` holds a token, not a pointer to a Julia object."""
struct _CCallback
    struct_size::UInt32
    flags::UInt32
    user_data::Ptr{Cvoid}
    invoke::Ptr{Cvoid}
    release::Ptr{Cvoid}
end

const _callback_lock = ReentrantLock()
const _callback_roots = Dict{UInt,_CallbackState}()
const _next_callback = Ref{UInt}(0)
const _invoke_pointer = Ref{Ptr{Cvoid}}(C_NULL)
const _release_pointer = Ref{Ptr{Cvoid}}(C_NULL)
const _OPERATION_KEY = :DesignOptRsWrapper_active_operation
const _BACKTRACE_KEY = :DesignOptRsWrapper_last_callback_failure
const _SCOPE_KEY = :DesignOptRsWrapper_active_scope
const _CALLBACK_ENCODING_KEY = :DesignOptRsWrapper_callback_encoding_scope

"""Throw unless the scope is active and on its owner thread."""
function _require_scope(scope::Scope)
    scope.owner == Threads.threadid() || throw(WrongThreadError("scope requires its owner thread"))
    scope.active && scope.pointer != C_NULL || throw(ABIMisuseError("callback scope has expired"))
    return nothing
end

"""Clone a native callback value. Inside a callback, bind it to the active scope as a `NativeCallback`."""
function _decode_callback(pointer::Ptr{Cvoid})
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    status = @capi dopt_value_clone Int32 (Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) pointer out error
    _check(status, error[])
    value = Value(out[], Val(:owned))
    scope = get(task_local_storage(), _SCOPE_KEY, nothing)
    return scope === nothing ? value : NativeCallback(value, scope)
end

"""Clone the native callback for a `bridge.callback` request of its scope. It does not become a new Julia callback."""
function _encode(callback::NativeCallback)::Ptr{Cvoid}
    scope = getfield(callback, :scope)
    _require_scope(scope)
    get(task_local_storage(), _CALLBACK_ENCODING_KEY, nothing) === scope ||
        throw(ABIMisuseError("native callback values can only enter their original scope's bridge.callback request"))
    return _encode(getfield(callback, :value))
end

"""Call the native callback through the `bridge.callback` request of its scope."""
function (callback::NativeCallback)(arguments...)
    scope = getfield(callback, :scope)
    _require_scope(scope)
    return request(scope, "bridge.callback", (callback=callback, arguments=arguments))
end

"""Release the native reference on its owner thread. This also works after the scope expires."""
function Base.close(callback::NativeCallback)
    return close(getfield(callback, :value))
end

"""Return true while the scope is active and the reference is open. Does not call native code."""
function Base.isopen(callback::NativeCallback)::Bool
    return getfield(callback, :scope).active && isopen(getfield(callback, :value))
end

"""Throw `UnsupportedError`: a `NativeCallback` has no public property."""
function Base.getproperty(callback::NativeCallback, name::Symbol)
    throw(UnsupportedError("NativeCallback has no public property: $name"))
end

"""Return no public fields for a scope-bound native callback."""
function Base.propertynames(callback::NativeCallback, private::Bool=false)
    return ()
end

"""Print whether the callback is active, without a native pointer."""
function Base.show(io::IO, callback::NativeCallback)
    print(io, "NativeCallback(", isopen(callback) ? "active" : "expired or closed", ")")
end

"""Return the active native operation of the task, or `nothing` outside an operation."""
function _current_operation()::Union{Nothing,_OperationContext}
    return get(task_local_storage(), _OPERATION_KEY, nothing)
end

"""Keep the first exception and backtrace. Later failures do not replace it."""
function _latch!(context::_OperationContext, exception, backtrace::Vector)
    if context.first === nothing
        context.first = _CallbackFailure(exception, backtrace)
    end
    return nothing
end

"""
    callback_backtrace()

Return a copy of the raw backtrace of the last callback failure in this task, or `nothing`.
Use `stacktrace(callback_backtrace())` to read the frames.

The operation throws the callback exception after C returns, so `catch_backtrace()` starts there.
This trace holds the frames inside the callback. A nested operation that rethrows the exception keeps
the trace of the innermost callback. Each new outer operation clears the value.
"""
function callback_backtrace()
    failure = get(task_local_storage(), _BACKTRACE_KEY, nothing)
    return failure === nothing ? nothing : copy(failure.backtrace)
end

"""Throw the first callback exception of the operation, and store its trace for `callback_backtrace`."""
function _throw_callback_failure(context::_OperationContext)
    failure = context.first
    failure === nothing && return nothing
    task_local_storage(_BACKTRACE_KEY, failure)
    throw(failure.exception)
end

"""Throw the first callback exception if there is one, else the native error of `status`."""
function _check_operation(status::Int32, error::Ptr{Cvoid}, context::_OperationContext)
    if context.first !== nothing
        try
            data = _take_error(status, error)
            _publish_error_details!(data.details)
        catch
            # An evidence-access failure must not replace the first original host exception.
            _publish_error_details!(nothing)
        end
        _throw_callback_failure(context)
    end
    _check(status, error)
    return nothing
end

"""Run one native operation on a pinned thread with a new failure latch."""
function _with_operation(run::F) where {F}
    return _on_thread() do
        _operation_on_thread(run)
    end
end

"""Run one native operation with its own latch. Restore the enclosing operation afterward."""
function _operation_on_thread(run::F) where {F}
    previous = _current_operation()
    if previous === nothing
        task_local_storage(_BACKTRACE_KEY, nothing)
        _publish_error_details!(nothing)
    end
    drain_releases!()
    context = _OperationContext(nothing)
    task_local_storage(_OPERATION_KEY, context)
    try
        output = run(context)
        _throw_callback_failure(context)
        return output
    catch
        _throw_callback_failure(context)
        rethrow()
    finally
        task_local_storage(_OPERATION_KEY, previous)
    end
end

"""Root a callback under a new nonzero token, and return the token."""
function _root_callback(callback::Callback)::UInt
    return lock(_callback_lock) do
        _next_callback[] == typemax(UInt) && throw(ABIMisuseError("callback token space is exhausted"))
        token = (_next_callback[] += UInt(1))
        _callback_roots[token] = _CallbackState(callback.callable, callback.scoped, Threads.threadid())
        token
    end
end

"""Return the rooted callable of a `user_data` token."""
function _callback_state(token::UInt)::_CallbackState
    return lock(_callback_lock) do
        get(_callback_roots, token) do
            throw(ABIMisuseError("native callback token is no longer registered"))
        end
    end
end

"""Drop one callback root. Never throw, because C calls it."""
function _release_callback(user_data::Ptr{Cvoid})::Cvoid
    try
        lock(_callback_lock) do
            delete!(_callback_roots, UInt(user_data))
        end
    catch
        # C release functions must never propagate Julia exceptions.
    end
    return nothing
end

"""Send the exception message to the native scope. Never throw, even if `showerror` fails."""
function _set_callback_message(scope::Ptr{Cvoid}, exception)
    scope == C_NULL && return nothing
    try
        message = sprint(showerror, exception)
        @capi dopt_scope_set_message Int32 (Ptr{Cvoid}, Ptr{UInt8}, Csize_t) scope message ncodeunits(message)
    catch
        # Keep the original exception even if its custom showerror method fails.
    end
    return nothing
end

"""The C trampoline: call a rooted Julia callback and return a C status. Never throw into C."""
function _invoke_callback(user_data::Ptr{Cvoid}, args::Ptr{Cvoid},
    native_scope::Ptr{Cvoid}, result::Ptr{Ptr{Cvoid}})::Int32
    scope = nothing
    context = nothing
    previous_scope = nothing
    scope_entered = false
    try
        result == C_NULL && return Int32(10)
        unsafe_store!(result, Ptr{Cvoid}(C_NULL))
        context = _current_operation()
        context === nothing && throw(CallbackError("callback has no active Julia operation"))
        context.first === nothing || return Int32(6)
        state = _callback_state(UInt(user_data))
        state.owner == Threads.threadid() || throw(WrongThreadError("callback requires its owner thread"))
        scope = Scope(native_scope, state.owner, true)
        previous_scope = get(task_local_storage(), _SCOPE_KEY, nothing)
        task_local_storage(_SCOPE_KEY, scope)
        scope_entered = true
        positional = _decode(args)
        positional isa AbstractVector || throw(ABIMisuseError("callback arguments must be a native list"))
        output = state.scoped ?
            Base.invokelatest(state.callable, scope, positional...) :
            Base.invokelatest(state.callable, positional...)
        scope.owner == Threads.threadid() || throw(WrongThreadError("callback migrated from its owner thread"))
        context.first === nothing || return Int32(6)
        owned = _encode(output)
        unsafe_store!(result, owned)
        return Int32(0)
    catch exception
        try
            saved = get(task_local_storage(), _BACKTRACE_KEY, nothing)
            trace = catch_backtrace()
            # Fieldless immutable exceptions can compare identical after unrelated throws.
            # Reuse a saved trace only when this stack contains our propagation function.
            if saved !== nothing && saved.exception === exception &&
                any(frame -> frame.func == :_throw_callback_failure &&
                    frame.file == Symbol(@__FILE__), stacktrace(trace))
                trace = saved.backtrace
            end
            context === nothing || _latch!(context, exception, trace)
            _set_callback_message(native_scope, exception)
        catch
            # The foreign boundary must also contain failures while recording the exception.
        end
        return Int32(6)
    finally
        try
            if scope !== nothing
                scope.active = false
                scope.pointer = C_NULL
            end
            scope_entered && task_local_storage(_SCOPE_KEY, previous_scope)
        catch
            # Scope cleanup must not unwind through the native caller.
        end
    end
end

"""Create the C trampoline addresses at load time, not during precompilation."""
function _initialize_callbacks!()
    _invoke_pointer[] = @cfunction(_invoke_callback, Int32,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}))
    _release_pointer[] = @cfunction(_release_callback, Cvoid, (Ptr{Cvoid},))
    return nothing
end

"""Encode a callback. Native code owns the token only after a successful registration."""
function _encode(callback::Callback)::Ptr{Cvoid}
    _invoke_pointer[] != C_NULL || throw(ABIMisuseError("callback trampolines are not initialized"))
    token = _root_callback(callback)
    descriptor = Ref(_CCallback(UInt32(sizeof(_CCallback)), UInt32(0),
        Ptr{Cvoid}(token), _invoke_pointer[], _release_pointer[]))
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    transferred = false
    try
        status = @capi dopt_value_new_callback Int32 (Ref{_CCallback}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) descriptor out error
        transferred = status == 0
        _check(status, error[])
        return out[]
    finally
        transferred || _release_callback(Ptr{Cvoid}(token))
    end
end

"""Encode a Julia function as a positional callback."""
function _encode(callback::Function)::Ptr{Cvoid}
    return _encode(Callback(callback))
end

"""
    request(scope::Scope, service::Union{Symbol,AbstractString}, argument)

Run one probe of the native `service` inside a scoped callback, and return the copied result.
The native operation documentation names its services and their argument shapes.
For example, the `"point.objective"` probe of a point optimizer takes one real point vector.
`argument` is a single value, not a list of positional and keyword arguments.
The active algorithm counts each probe.

# Throws
- `ABIMisuseError`: the scope has expired, or no native operation is active.
- `WrongThreadError`: the call is not on the owner thread of the scope.
- `BusyError`: the scope is already running a request.
"""
function request(scope::Scope, service::Union{Symbol,AbstractString}, argument)
    _require_scope(scope)
    context = _current_operation()
    context === nothing && throw(ABIMisuseError("scope request requires an active native operation"))
    _throw_callback_failure(context)
    name = String(service)
    previous_encoding_scope = get(task_local_storage(), _CALLBACK_ENCODING_KEY, nothing)
    task_local_storage(_CALLBACK_ENCODING_KEY, name == "bridge.callback" ? scope : nothing)
    input = try
        _encode(argument)
    finally
        task_local_storage(_CALLBACK_ENCODING_KEY, previous_encoding_scope)
    end
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    try
        GC.@preserve scope begin
            status = @capi dopt_scope_request Int32 (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) scope.pointer name ncodeunits(name) input out error
            _check_operation(status, error[], context)
            return _decode(out[])
        end
    finally
        _free_value(out[])
        _free_value(input)
    end
end
