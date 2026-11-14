# Synchronous C callbacks use integer tokens into a strongly rooted Julia table.
# No C callback receives a pointer into Julia's garbage-collected object heap.

"""
    Callback(f; scoped::Bool=false)

Register any Julia callable for native callback arguments and results.
The default calls f(args...). With scoped=true, call f(scope, args...).
Arguments are copied Julia values. Results use the same conversion as Value(input).
The first exception is retained with its backtrace and thrown after C returns.
Callbacks run synchronously on their creating thread. Never yield to another thread inside a callback.
"""
struct Callback{F}
    callable::F
    scoped::Bool
end

"""Construct a callback specification. Native ownership starts only when it is passed to a native call."""
function Callback(callable::F; scoped::Bool=false) where {F}
    return Callback{F}(callable, scoped)
end

"""
    Scope

Borrow a native probe service during one Callback invocation.
Create scopes only through Callback(f; scoped=true). Use request to run counted native probes.
The scope expires when its callback returns. Retaining it does not extend its lifetime.
"""
mutable struct Scope
    pointer::Ptr{Cvoid}
    owner::Int
    active::Bool
end

"""
    NativeCallback
    callback(arguments...)

Call an owned native callback through its enclosing scope's bridge.callback service.
Julia creates this wrapper when a callback argument contains a native callback value.
Arguments become the service's native LIST. Results use ordinary copied Julia values.
The native service owns mathematical evaluation, accounting, and callback failure semantics.
The wrapper retains the native callback through an owned Value, without a Julia heap-object pointer.
Invocation and re-encoding expire when the enclosing Scope returns. Owner-thread checks still apply.
Re-encoding is allowed only while building that scope's bridge.callback request.
Use close(callback) to release its retained value explicitly.
"""
struct NativeCallback <: Function
    value::Value
    scope::Scope
end

"""A first callback exception and its raw Julia backtrace for one outer operation."""
struct _CallbackFailure
    exception::Any
    backtrace::Vector
end

"""The callback failure latch for one native operation, including retained object callbacks."""
mutable struct _OperationContext
    first::Union{Nothing,_CallbackFailure}
end

"""
A strongly rooted callable and its Julia owner thread, indexed by an opaque integer token.
`scoped` is a concrete field, so the trampoline reads it without dynamic dispatch.
"""
struct _CallbackState
    callable::Any
    scoped::Bool
    owner::Int
end

"""The exact C99 dopt_callback layout. No field stores a pointer to a Julia object."""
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

"""Require a borrowed scope to remain active on its owner thread before any C call."""
function _require_scope(scope::Scope)
    scope.owner == Threads.threadid() || throw(WrongThreadError("scope requires its owner thread"))
    scope.active && scope.pointer != C_NULL || throw(ABIMisuseError("callback scope has expired"))
    return nothing
end

"""Retain a native callback value. Bind it to the active scope when decoding callback arguments or probe results."""
function _decode_callback(pointer::Ptr{Cvoid})
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    status = @capi dopt_value_clone Int32 (Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) pointer out error
    _check(status, error[])
    value = Value(out[], Val(:owned))
    scope = get(task_local_storage(), _SCOPE_KEY, nothing)
    return scope === nothing ? value : NativeCallback(value, scope)
end

"""Clone the exact native callback kind for a scope request. Never wrap it as a new Julia host callback."""
function _encode(callback::NativeCallback)::Ptr{Cvoid}
    scope = getfield(callback, :scope)
    _require_scope(scope)
    get(task_local_storage(), _CALLBACK_ENCODING_KEY, nothing) === scope ||
        throw(ABIMisuseError("native callback values can only enter their original scope's bridge.callback request"))
    return _encode(getfield(callback, :value))
end

"""Invoke the native callable through its active enclosing scope and exact positional argument list."""
function (callback::NativeCallback)(arguments...)
    scope = getfield(callback, :scope)
    _require_scope(scope)
    return request(scope, "bridge.callback", (callback=callback, arguments=arguments))
end

"""Close one retained native callback value on its owner thread. Scope expiry does not prevent safe release."""
function Base.close(callback::NativeCallback)
    return close(getfield(callback, :value))
end

"""Report whether a native callback still has an active scope and retained reference, without accessing C."""
function Base.isopen(callback::NativeCallback)::Bool
    return getfield(callback, :scope).active && isopen(getfield(callback, :value))
end

"""Keep retained callback storage internal. NativeCallback supports invocation, close, and isopen only."""
function Base.getproperty(callback::NativeCallback, name::Symbol)
    throw(UnsupportedError("NativeCallback has no public property: $name"))
end

"""Return no public fields for a scope-bound native callback."""
function Base.propertynames(callback::NativeCallback, private::Bool=false)
    return ()
end

"""Describe a scope-bound callback without displaying native pointers or retained storage."""
function Base.show(io::IO, callback::NativeCallback)
    print(io, "NativeCallback(", isopen(callback) ? "active" : "expired or closed", ")")
end

"""Read the current task's active native operation. Return nothing outside a native operation."""
function _current_operation()::Union{Nothing,_OperationContext}
    return get(task_local_storage(), _OPERATION_KEY, nothing)
end

"""Retain the first original Julia exception and backtrace. Later failures never replace it."""
function _latch!(context::_OperationContext, exception, backtrace::Vector)
    if context.first === nothing
        context.first = _CallbackFailure(exception, backtrace)
    end
    return nothing
end

"""
    callback_backtrace()

Return a copy of the last callback failure's raw Julia backtrace in this task.
Return nothing when the task has no stored callback failure.
A new outer operation clears this value. The original exception is thrown without wrapping.
Nested operation rethrows keep the inner callback's trace when the current stack identifies native-wrapper propagation.
Julia starts the thrown exception's active backtrace after C returns; this function preserves its callback trace.
"""
function callback_backtrace()
    failure = get(task_local_storage(), _BACKTRACE_KEY, nothing)
    return failure === nothing ? nothing : copy(failure.backtrace)
end

"""Throw the operation's original exception, retaining its callback backtrace in task-local storage."""
function _throw_callback_failure(context::_OperationContext)
    failure = context.first
    failure === nothing && return nothing
    task_local_storage(_BACKTRACE_KEY, failure)
    throw(failure.exception)
end

"""Give the first Julia callback failure precedence over any translated native error."""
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

"""Run one native operation with a fresh failure latch. Restore any enclosing callback's operation afterward."""
function _with_operation(run::F) where {F}
    return _on_thread() do
        _operation_on_thread(run)
    end
end

"""Run the pinned part of one native operation with its own task-local callback failure latch."""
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

"""Root a callback under a unique nonzero integer token. Return that token without exposing a Julia address."""
function _root_callback(callback::Callback)::UInt
    return lock(_callback_lock) do
        _next_callback[] == typemax(UInt) && throw(ABIMisuseError("callback token space is exhausted"))
        token = (_next_callback[] += UInt(1))
        _callback_roots[token] = _CallbackState(callback.callable, callback.scoped, Threads.threadid())
        token
    end
end

"""Look up a strongly rooted callable by its C user_data token."""
function _callback_state(token::UInt)::_CallbackState
    return lock(_callback_lock) do
        get(_callback_roots, token) do
            throw(ABIMisuseError("native callback token is no longer registered"))
        end
    end
end

"""Drop one callback root. Return nothing. Repeated release attempts cannot unwind across C."""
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

"""Set an active native scope's failure message without letting message-formatting errors escape to C."""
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

"""Invoke a rooted Julia callback and return a C status. Catch every exception before returning to native code."""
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

"""Create static C trampoline addresses only after the package enters the running process."""
function _initialize_callbacks!()
    _invoke_pointer[] = @cfunction(_invoke_callback, Int32,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}))
    _release_pointer[] = @cfunction(_release_callback, Cvoid, (Ptr{Cvoid},))
    return nothing
end

"""Encode an explicit Julia callback. Transfer token ownership to native code only after successful registration."""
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

"""Encode a Julia function as a positional callback. Callable structs require an explicit Callback wrapper."""
function _encode(callback::Function)::Ptr{Cvoid}
    return _encode(Callback(callback))
end

"""
    request(scope::Scope, service::Union{Symbol,AbstractString}, argument)

Run one counted native probe inside a scoped callback. Return its copied Julia result.
The argument is a raw native value, not an operation argument envelope.
Each family's registry documentation defines its service names and argument shapes.
For example, an objective probe receives one real point vector.
Expired scopes throw ABIMisuseError. Reentrant native scope use throws BusyError.
Probe counts belong to the active native algorithm. This wrapper does not evaluate numerical methods.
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
