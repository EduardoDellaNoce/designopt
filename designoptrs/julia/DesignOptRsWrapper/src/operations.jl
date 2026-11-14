# Generic native dispatch, registry-backed names, getters, and warnings.

const _description = Ref{Union{Nothing,NamedTuple}}(nothing)

"""The getter and method names of one registered class, indexed once for property access."""
struct _ClassMembers
    name::String
    getters::Set{Symbol}
    methods::Set{Symbol}
end

# Class name to member sets. `_initialize_operations!` fills it from the same description as `_description`.
# A property access then needs two hash lookups instead of a scan over all classes and members.
const _class_members = Dict{String,_ClassMembers}()

"""A native member callable that keeps its parent Object alive."""
struct _BoundMethod
    object::Object
    name::String
end

"""A native qualified factory callable, used by a factory-only class namespace."""
struct _BoundFactory
    name::String
end

"""A class namespace with no public constructor. Its properties expose actual registered factories."""
struct _FactoryNamespace
    name::String
end

"""A callable registry entry whose call method exists before runtime name generation."""
struct _GeneratedOperation <: Function
    name::String
    constructor::Bool
end

"""
    call(name::Union{Symbol,AbstractString}, args...; kwargs...)

Call one registered native operation. Return its copied Julia value or owned Object.
Positional and keyword arguments follow describe() exactly. Options use NamedTuple records.
Rows are samples in native numerical arrays. Numerical domains and limits belong to the native operation.
Native warnings emit Julia warning messages with category metadata.
A successful C call does not certify convergence, feasibility, or global optimality.
Inspect the result's native status, solver_status, success, feasible, and message fields when provided.
"""
function call(name::Union{Symbol,AbstractString}, args...; kwargs...)
    return _with_operation() do context
        _dispatch(:call, nothing, String(name), args, (; kwargs...), context)
    end
end

"""
    new_object(class::Union{Symbol,AbstractString}, args...; kwargs...)::Object

Construct a registered native class on the current Julia thread.
Arguments follow its registry constructor signature. Inputs are copied before native work.
Factory-only classes have constructor=nothing and reject this call with InvalidInputError.
Use their qualified native factory operations instead. Close the returned Object explicitly.
"""
function new_object(class::Union{Symbol,AbstractString}, args...; kwargs...)::Object
    return _with_operation() do context
        _dispatch(:new, nothing, String(class), args, (; kwargs...), context)
    end
end

"""
    call_method(object::Object, method::Union{Symbol,AbstractString}, args...; kwargs...)

Call a registered native method or a no-argument getter on a live owner-thread object.
Return copied Julia data or an owned Object. Options use NamedTuple records.
The registry defines each method's numerical input/output domains and diagnostic fields.
Concurrent or reentrant access to a busy native object raises BusyError.
"""
function call_method(object::Object, method::Union{Symbol,AbstractString}, args...; kwargs...)
    return _with_operation() do context
        _dispatch(:method, object, String(method), args, (; kwargs...), context)
    end
end

"""Build the native argument envelope and dispatch once. Free every temporary handle on all exit paths."""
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

"""Emit native warning records through Julia logging. Preserve category and message without inventing warning classes."""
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

Return a fresh registry description containing operations, classes, signatures, defaults, and documentation.
Only implemented registrations appear. Factory-only classes have constructor=nothing.
The description performs no numerical work and owns no native handles.
Each call returns independent Julia arrays so callers cannot mutate cached dispatch metadata.
"""
function describe()::NamedTuple
    return _on_thread(_describe_on_thread)
end

"""Read a fresh registry description while the current task stays on its entering thread."""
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

Copy native C interface counters, including leaked_handles, without resetting them.
These counters describe transport ownership and failures. Solver diagnostics remain in operation results.
Julia finalizer queues drain before the snapshot on the current thread.
"""
function diagnostics()::NamedTuple
    return _on_thread(_diagnostics_on_thread)
end

"""Read C interface counters while the current task stays on its entering thread."""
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

"""Find a class in the runtime registry. Return nothing if it is absent."""
function _class_description(name::String)
    description = _description[]
    description === nothing && return nothing
    index = findfirst(class -> class.name == name, description.classes)
    return index === nothing ? nothing : description.classes[index]
end

"""Read a native getter or return a bound method. Wrapper storage uses getfield internally."""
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

"""List native getters and methods. Internal pointer storage is deliberately absent."""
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

"""Call a generated operation through precompiled generic dispatch, avoiding runtime method world-age restrictions."""
function (operation::_GeneratedOperation)(args...; kwargs...)
    if operation.constructor
        return new_object(operation.name, args...; kwargs...)
    end
    return call(operation.name, args...; kwargs...)
end

"""Resolve an actual qualified factory on a class that has no public constructor."""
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

"""Print a native object without calling native code or exposing a process pointer."""
function Base.show(io::IO, object::Object)
    print(io, "Object(", getfield(object, :class), ", ",
        isopen(object) ? "open" : "closed", ", owner_thread=", getfield(object, :owner), ")")
end

"""Format every registry parameter, including keyword-only placement and documented defaults."""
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

"""Build generated documentation from the exact native signature and mathematical documentation."""
function _operation_doc(entry; constructor::Bool=false)::String
    signature = _signature(entry.name, entry.params)
    behavior = constructor ? "Return an owned Object. Close it on its owner Julia thread." :
        "Return the copied native result. Keep its native termination and diagnostic fields."
    return "    $signature\n\n$(entry.doc)\n\n$behavior\n" *
        "Arguments follow the native signature above. Options use NamedTuple records.\n" *
        "Native parameter kinds are metadata, rather than Julia type names.\n" *
        "Numerical input/output domains, assumptions, and limits follow the native documentation.\n"
end

"""Return the full native signature and documentation for an instance method or getter."""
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

"""Return the qualified factory's full native signature and documentation."""
function Base.Docs.getdoc(factory::_BoundFactory)
    description = _description[]
    description === nothing && return nothing
    index = findfirst(entry -> entry.name == factory.name, description.operations)
    return index === nothing ? nothing : _operation_doc(description.operations[index])
end

"""Generate a wrapper only for a safe, unused Julia name. Generic dispatch always remains available."""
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

"""Read runtime metadata and create functions or factory-only namespaces without precompiled process addresses."""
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
