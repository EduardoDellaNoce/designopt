# Generic native dispatch, registry-generated names, object properties, and native warnings.

const _description = Ref{Union{Nothing,NamedTuple}}(nothing)

"""The getter and method names of one registered class."""
struct _ClassMembers
    name::String
    getters::Set{Symbol}
    methods::Set{Symbol}
end

# Class name to member sets, filled by `_initialize_operations!` from `_description`.
# A property access then needs two hash lookups instead of a scan over all classes and members.
const _class_members = Dict{String,_ClassMembers}()

"""A native member callable that keeps its parent Object alive."""
struct _BoundMethod
    object::Object
    name::String
end

"""A qualified native factory, such as `CandidateRegion.box_region`, as a callable."""
struct _BoundFactory
    name::String
end

"""The namespace of a class without a public constructor. Its properties are the registered factories."""
struct _FactoryNamespace
    name::String
end

"""A generated module function. Its type is defined before load time, so calls need no newer world age."""
struct _GeneratedOperation <: Function
    name::String
    constructor::Bool
end

"""
    call(name::Union{Symbol,AbstractString}, args...; kwargs...)

Run the registered native operation `name`, and return its copied result or an owned `Object`.
The arguments follow the native signature in `describe()`.
Pass options as `NamedTuple` records. The native documentation states the numerical domains.
Each native warning becomes a Julia `@warn` message with a `category` field.

A normal return does not mean that the method converged, found a feasible point, or found a global optimum.
Read the result fields, such as `status`, `success`, and `feasible`, when the operation has them.

# Throws
- `UnsupportedError`: `name` is not registered.
- A `BindingError` subtype for a failed native call, or the first exception of a Julia callback.
"""
function call(name::Union{Symbol,AbstractString}, args...; kwargs...)
    return _with_operation() do context
        _dispatch(:call, nothing, String(name), args, (; kwargs...), context)
    end
end

"""
    new_object(class::Union{Symbol,AbstractString}, args...; kwargs...)::Object

Construct an instance of the registered native class `class`, owned by the current thread.
The arguments follow the constructor signature in `describe()`. Close the returned `Object`.

# Throws
- `UnsupportedError`: `class` is not registered.
- `InvalidInputError`: the class has no public constructor (`constructor=nothing` in `describe()`).
  Call one of its factories instead, for example `call("CandidateRegion.box_region", box)`.
- A `BindingError` subtype for a failed native constructor, or the first exception of a Julia callback.
"""
function new_object(class::Union{Symbol,AbstractString}, args...; kwargs...)::Object
    return _with_operation() do context
        _dispatch(:new, nothing, String(class), args, (; kwargs...), context)
    end
end

"""
    call_method(object::Object, method::Union{Symbol,AbstractString}, args...; kwargs...)

Call the registered native method or getter `method` of `object`, and return its copied result or an owned `Object`.
`object.name(args...; kwargs...)` and `object.name` are short forms of this call.

# Throws
- `WrongThreadError`: the call is not on the owner thread of `object`.
- `ABIMisuseError`: `object` is closed.
- `UnsupportedError`: the class of `object` has no registered method or getter `method`.
- `BusyError`: `object` is already running a native method, for example in a callback of that method.
- A `BindingError` subtype for a failed native call, or the first exception of a Julia callback.
"""
function call_method(object::Object, method::Union{Symbol,AbstractString}, args...; kwargs...)
    return _with_operation() do context
        _dispatch(:method, object, String(method), args, (; kwargs...), context)
    end
end

"""Encode the arguments, run one native call, and free every temporary handle on all exit paths."""
function _dispatch(kind::Symbol, object::Union{Nothing,Object}, name::String,
    positional::Tuple, keywords::NamedTuple, context::_OperationContext)
    target = object === nothing ? Ptr{Cvoid}(C_NULL) : _owner_pointer(object)
    input = _encode((positional=positional, keywords=keywords))
    out = Ref{Ptr{Cvoid}}(C_NULL)
    warnings = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    object === nothing || setfield!(object, :active, getfield(object, :active) + 1)
    try
        GC.@preserve object positional keywords begin
            if kind === :call
                status = @capi dopt_call Int32 (Ptr{UInt8}, Csize_t, Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) name ncodeunits(name) input out warnings error
            elseif kind === :new
                status = @capi dopt_new Int32 (Ptr{UInt8}, Csize_t, Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) name ncodeunits(name) input out warnings error
            else
                status = @capi dopt_call_method Int32 (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) target name ncodeunits(name) input out warnings error
            end
            _check_operation(status, error[], context)
            _emit_warnings(warnings[])
            if kind === :new
                pointer = out[]
                out[] = C_NULL
                return _adopt_object(pointer)
            end
            return _decode(out[])
        end
    finally
        object === nothing || setfield!(object, :active, getfield(object, :active) - 1)
        kind === :new ? _free_object(out[]) : _free_value(out[])
        _free_value(warnings[])
        _free_value(input)
    end
end

"""Log each native warning record with `@warn`, keeping its message and category."""
function _emit_warnings(pointer::Ptr{Cvoid})
    pointer == C_NULL && throw(ABIMisuseError("native call returned no warnings list"))
    warnings = _decode(pointer)
    warnings isa AbstractVector || throw(ABIMisuseError("native warnings must be a list"))
    for warning in warnings
        warning isa NamedTuple || throw(ABIMisuseError("native warning must be a record"))
        @warn warning.message category=warning.category
    end
    return nothing
end

"""
    describe()::NamedTuple

Return the native registry: every operation and class with its signature, defaults, and documentation.
A class without a public constructor has `constructor=nothing`.
Each call returns a new copy, so a change to it does not affect dispatch.
"""
function describe()::NamedTuple
    return _on_thread(_describe_on_thread)
end

"""Read and check the native registry on the pinned thread."""
function _describe_on_thread()::NamedTuple
    drain_releases!()
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    try
        status = @capi dopt_describe Int32 (Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) out error
        _check(status, error[])
        result = _decode(out[])
        result isa NamedTuple || throw(ABIMisuseError("native registry must be a record"))
        result.schema == "designopt.bridge.registry/1" || throw(ABIMisuseError("unsupported native registry schema"))
        return result
    finally
        _free_value(out[])
    end
end

"""
    diagnostics()::NamedTuple

Return the counters of the C interface, without a reset.
The fields are `leaked_handles`, `caught_panics`, `callback_failures`, and the live counts
`live_values`, `live_errors`, `live_objects`, and `live_scopes`.
They describe handle ownership and interface failures, not solver progress.
The function first drains the release queue of the current thread.
"""
function diagnostics()::NamedTuple
    return _on_thread(_diagnostics_on_thread)
end

"""Read the C interface counters on the pinned thread."""
function _diagnostics_on_thread()::NamedTuple
    drain_releases!()
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    try
        status = @capi dopt_diagnostics Int32 (Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) out error
        _check(status, error[])
        result = _decode(out[])
        result isa NamedTuple || throw(ABIMisuseError("native diagnostics must be a record"))
        return result
    finally
        _free_value(out[])
    end
end

"""Return the registry entry of a class, or `nothing` if it is absent."""
function _class_description(name::String)
    description = _description[]
    description === nothing && return nothing
    index = findfirst(class -> class.name == name, description.classes)
    return index === nothing ? nothing : description.classes[index]
end

"""Read a native getter, or return a native method as a callable. Throw `UnsupportedError` for another member of a registered class."""
function Base.getproperty(object::Object, name::Symbol)
    _owner_pointer(object)
    members = get(_class_members, getfield(object, :class), nothing)
    if members !== nothing
        name in members.getters && return call_method(object, name)
        name in members.methods && return _BoundMethod(object, String(name))
        throw(UnsupportedError("class member is not registered: $(members.name).$name"))
    end
    return _BoundMethod(object, String(name))
end

"""List the native getters and methods of the object's class."""
function Base.propertynames(object::Object, private::Bool=false)
    class = _class_description(getfield(object, :class))
    class === nothing && return ()
    return Tuple(Symbol(member.name) for member in (class.getters..., class.methods...))
end

"""Call a bound native method with ordinary Julia positional and keyword arguments."""
function (method::_BoundMethod)(args...; kwargs...)
    return call_method(method.object, method.name, args...; kwargs...)
end

"""Call a registered qualified native factory with ordinary Julia arguments."""
function (factory::_BoundFactory)(args...; kwargs...)
    return call(factory.name, args...; kwargs...)
end

"""Run a generated module function through `call` or `new_object`."""
function (operation::_GeneratedOperation)(args...; kwargs...)
    if operation.constructor
        return new_object(operation.name, args...; kwargs...)
    end
    return call(operation.name, args...; kwargs...)
end

"""Return a registered factory of the class. Throw `UnsupportedError` for another name."""
function Base.getproperty(namespace::_FactoryNamespace, member::Symbol)
    name = getfield(namespace, :name) * "." * String(member)
    description = _description[]
    description !== nothing && any(operation -> operation.name == name, description.operations) ||
        throw(UnsupportedError("qualified factory is not registered: $name"))
    return _BoundFactory(name)
end

"""List registered factory suffixes for a factory-only class namespace."""
function Base.propertynames(namespace::_FactoryNamespace, private::Bool=false)
    description = _description[]
    description === nothing && return ()
    prefix = getfield(namespace, :name) * "."
    return Tuple(Symbol(chopprefix(operation.name, prefix)) for operation in description.operations
        if startswith(operation.name, prefix))
end

"""Print the class, the open state, and the owner thread, without a native call."""
function Base.show(io::IO, object::Object)
    print(io, "Object(", getfield(object, :class), ", ",
        isopen(object) ? "open" : "closed", ", owner_thread=", getfield(object, :owner), ")")
end

"""Format a registry signature, with keyword-only parameters after `;` and their default text."""
function _signature(name::String, parameters)::String
    positional = String[]
    keywords = String[]
    for parameter in parameters
        text = parameter.name * "::" * parameter.kind
        if !parameter.required
            default = parameter.default_doc === nothing ? "<native default>" : parameter.default_doc
            text *= "=" * default
        end
        push!(parameter.keyword_only ? keywords : positional, text)
    end
    arguments = join(positional, ", ")
    if !isempty(keywords)
        arguments *= "; " * join(keywords, ", ")
    end
    return name * "(" * arguments * ")"
end

"""Build the help text of a generated name from its native signature and documentation."""
function _operation_doc(entry; constructor::Bool=false)::String
    signature = _signature(entry.name, entry.params)
    behavior = constructor ? "Return an owned Object. Close it on its owner Julia thread." :
        "Return the copied native result. Keep its native termination and diagnostic fields."
    return "    $signature\n\n$(entry.doc)\n\n$behavior\n" *
        "Arguments follow the native signature above. Options use NamedTuple records.\n" *
        "Native parameter kinds are metadata, rather than Julia type names.\n" *
        "Numerical input/output domains, assumptions, and limits follow the native documentation.\n"
end

"""Return the native help text of an object method or getter."""
function Base.Docs.getdoc(method::_BoundMethod)
    class = _class_description(getfield(method.object, :class))
    class === nothing && return nothing
    for entry in (class.methods..., class.getters...)
        if entry.name == method.name
            return _operation_doc(merge(entry, (name=class.name * "." * entry.name,)))
        end
    end
    return nothing
end

"""Return the native help text of a qualified factory."""
function Base.Docs.getdoc(factory::_BoundFactory)
    description = _description[]
    description === nothing && return nothing
    index = findfirst(entry -> entry.name == factory.name, description.operations)
    return index === nothing ? nothing : _operation_doc(description.operations[index])
end

"""Define a module function for a native name only if the name is a valid, unused Julia identifier."""
function _generate_operation!(entry; constructor::Bool=false)
    name = Symbol(entry.name)
    Base.isidentifier(entry.name) || return nothing
    isdefined(@__MODULE__, name) && return nothing
    native_name = entry.name
    documentation = _operation_doc(entry; constructor=constructor)
    @eval begin
        @doc $documentation const $name = _GeneratedOperation($native_name, $constructor)
    end
    return nothing
end

"""Read the registry at load time, and define the module functions and the factory namespaces."""
function _initialize_operations!()
    description = describe()
    _description[] = description
    empty!(_class_members)
    for class in description.classes
        # The registry rejects duplicate class names, so each name has one entry.
        _class_members[class.name] = _ClassMembers(
            class.name,
            Set{Symbol}(Symbol(getter.name) for getter in class.getters),
            Set{Symbol}(Symbol(method.name) for method in class.methods),
        )
    end
    # Mutating an already-loaded module while another package is precompiling is not persistent.
    # Runtime initialization in a normal process creates these optional names instead.
    _generating_output() && return nothing
    for entry in description.operations
        _generate_operation!(entry)
    end
    for class in description.classes
        if class.constructor !== nothing
            # Constructor names describe the native class, even if its operation metadata differs.
            entry = merge(class.constructor, (name=class.name, doc=class.doc * "\n" * class.constructor.doc))
            _generate_operation!(entry; constructor=true)
        elseif Base.isidentifier(class.name) && !isdefined(@__MODULE__, Symbol(class.name))
            name = Symbol(class.name)
            native_name = class.name
            documentation = class.doc * "\n\nNo public constructor. Use registered qualified factory properties.\n" *
                "Generic access: call(\"$native_name.<factory>\", args...; kwargs...)."
            @eval begin
                @doc $documentation const $name = _FactoryNamespace($native_name)
            end
        end
    end
    return nothing
end
