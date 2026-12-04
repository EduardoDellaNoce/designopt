# Owned native values and objects, the release queue, and the conversion between Julia and native values.

const _release_lock = ReentrantLock()
const _release_queue = Dict{Int,Vector{Tuple{Symbol,Ptr{Cvoid}}}}()

"""
    Value(input)

Copy a Julia value into an owned native value. Read it back with `fetch(value)`, and `close` it.

Each input becomes one native kind:
- `nothing` becomes None.
- `Bool` stays Boolean; it never becomes a number.
- An integer that fits `Int64` or `UInt64` stays an integer. Another real becomes `Float64`.
- A string becomes UTF-8 text.
- A real or Boolean array becomes a dense array of the same shape. An `IndexArray` becomes an index array.
- A tuple or another vector becomes a list.
- A `NamedTuple`, or a dictionary with string or symbol keys, becomes a record in iteration order.
- An `Object` or a `Value` is shared or cloned, and a `Function` or a `Callback` becomes a callback.

# Throws
- `TypeError`: the input is `missing`. Use `nothing` for None.
- `ValueTypeError`: the type is not supported, for example a complex number, or an integer is out of range.
- `InvalidInputError`: the native side rejects the value, for example a string that is not valid UTF-8.
"""
mutable struct Value
    pointer::Ptr{Cvoid}
    owner::Int
    function Value(pointer::Ptr{Cvoid}, ::Val{:owned})
        pointer == C_NULL && throw(ABIMisuseError("cannot own a null native value"))
        value = new(pointer, Threads.threadid())
        finalizer(_queue_release!, value)
        return value
    end
end

"""
    Object

One owned reference to a native class instance. Construct it with `new_object` or a native factory.
`object.name` reads a native getter, and `object.name(args...; kwargs...)` calls a native method.
A method returns a copied result or a new `Object` reference. Use the object only on its owner thread,
and `close` it there.
"""
mutable struct Object
    pointer::Ptr{Cvoid}
    owner::Int
    class::String
    active::Int
    function Object(pointer::Ptr{Cvoid}, class::String, ::Val{:owned})
        pointer == C_NULL && throw(ABIMisuseError("cannot own a null native object"))
        object = new(pointer, Threads.threadid(), class, 0)
        finalizer(_queue_release!, object)
        return object
    end
end

"""
    IndexArray(array::AbstractArray{<:Integer})

Copy integer data to the native index-array kind, with the same shape.
Pass an `IndexArray` where a native operation expects indices. Other integer arrays become `Float64` arrays.
The indices keep their native zero-based meaning: the wrapper does not subtract one.

# Throws
- `ValueTypeError`: the data is Boolean.
- `InvalidInputError`: a value is negative or does not fit `UInt64`.
"""
struct IndexArray{N}
    data::Array{UInt64,N}
    function IndexArray(array::AbstractArray{<:Integer,N}) where {N}
        eltype(array) <: Bool && throw(ValueTypeError("Boolean arrays are not index arrays"))
        data = Array{UInt64,N}(undef, size(array))
        for (destination, source) in zip(eachindex(data), eachindex(array))
            value = array[source]
            value isa Bool && throw(ValueTypeError("Boolean values are not indices"))
            0 <= value <= typemax(UInt64) || throw(InvalidInputError("index does not fit UInt64"))
            data[destination] = UInt64(value)
        end
        return new{N}(data)
    end
end

"""Return the native pointer of an open handle. Throw `WrongThreadError` off the owner thread."""
function _owner_pointer(handle::Union{Value,Object})::Ptr{Cvoid}
    getfield(handle, :owner) == Threads.threadid() ||
        throw(WrongThreadError("native handle belongs to Julia thread $(getfield(handle, :owner))"))
    pointer = getfield(handle, :pointer)
    pointer != C_NULL || throw(ABIMisuseError("native handle is closed"))
    return pointer
end

"""Finalizer: queue the release for the owner thread. Re-register itself if the queue lock is busy."""
function _queue_release!(handle::Union{Value,Object})
    try
        pointer = getfield(handle, :pointer)
        pointer == C_NULL && return nothing
        if islocked(_release_lock) || !trylock(_release_lock)
            finalizer(_queue_release!, handle)
            return nothing
        end
        try
            # A previous release can have completed before this attempt acquired the lock.
            pointer = getfield(handle, :pointer)
            pointer == C_NULL && return nothing
            owner = getfield(handle, :owner)
            kind = handle isa Value ? :value : :object
            queue = get!(_release_queue, owner) do
                Tuple{Symbol,Ptr{Cvoid}}[]
            end
            push!(queue, (kind, pointer))
            setfield!(handle, :pointer, C_NULL)
        finally
            unlock(_release_lock)
        end
    catch
        # Finalizers must not throw. Allocation exhaustion can leave a native reference unreleased.
    end
    return nothing
end

"""
    drain_releases!()::Int

Release the handles that finalizers queued for the current thread, and return their count.
A finalizer can run on any thread, but a native release must run on the owner thread, so finalizers only queue it.
Every public native call drains the queue of its thread first. The queues of other threads stay pending,
so `close` each handle before its owner thread stops working with the package.

# Throws
The first release error, after all queued releases have run.
"""
function drain_releases!()::Int
    return _on_thread(_drain_releases!)
end

"""Release the queue of the current thread while the task is pinned."""
function _drain_releases!()::Int
    queued = lock(_release_lock) do
        pop!(_release_queue, Threads.threadid(), Tuple{Symbol,Ptr{Cvoid}}[])
    end
    first_error = nothing
    for (kind, pointer) in queued
        try
            kind === :value ? _free_value(pointer) : _free_object(pointer)
        catch error
            first_error === nothing && (first_error = error)
        end
    end
    first_error === nothing || throw(first_error)
    return length(queued)
end

"""
    close(handle::Union{Value,Object})

Release a native value or object on its owner thread. A second `close` does nothing.
The function also drains the release queue of the thread; see `drain_releases!`.

# Throws
- `WrongThreadError`: the call is not on the owner thread. The reference stays owned.
- `BusyError`: the object is running a native method.
"""
function Base.close(handle::Union{Value,Object})
    return _on_thread() do
        getfield(handle, :owner) == Threads.threadid() || throw(WrongThreadError("close requires the owner thread"))
        drain_releases!()
        pointer = getfield(handle, :pointer)
        pointer == C_NULL && return nothing
        handle isa Object && getfield(handle, :active) > 0 &&
            throw(BusyError("cannot close an object during its active native method"))
        GC.@preserve handle begin
            handle isa Value ? _free_value(pointer) : _free_object(pointer)
        end
        setfield!(handle, :pointer, C_NULL)
        nothing
    end
end

"""Return true while the handle owns a native reference. Does not call native code."""
function Base.isopen(handle::Union{Value,Object})::Bool
    return getfield(handle, :pointer) != C_NULL
end

"""Copy `input` to a new `Value` owned by the calling thread."""
function Value(input)
    return _on_thread() do
        drain_releases!()
        Value(_encode(input), Val(:owned))
    end
end

"""
    fetch(value::Value)

Copy a native value to a new Julia value, on the owner thread of `value`.
Records become `NamedTuple` values with the same key order. Arrays keep their shape and the NaN bit patterns.
An unsigned integer that fits `Int64` becomes `Int64`. A native object becomes a new `Object` reference.
A native callback becomes a `NativeCallback` inside a callback, and an opaque `Value` elsewhere.

# Throws
- `WrongThreadError`: the call is not on the owner thread.
- `ABIMisuseError`: `value` is closed.
"""
function Base.fetch(value::Value)
    return _on_thread() do
        drain_releases!()
        pointer = _owner_pointer(value)
        GC.@preserve value begin
            _decode(pointer)
        end
    end
end

"""Wrap an owned native object reference as an `Object`. Release it on failure."""
function _adopt_object(pointer::Ptr{Cvoid})::Object
    pointer == C_NULL && throw(ABIMisuseError("native constructor returned a null object"))
    try
        text = Ref{Ptr{UInt8}}(C_NULL)
        byte_count = Ref{Csize_t}(0)
        status = @capi dopt_object_class Int32 (Ptr{Cvoid}, Ref{Ptr{UInt8}}, Ref{Csize_t}) pointer text byte_count
        _check(status)
        return Object(pointer, _copy_text(text[], byte_count[]), Val(:owned))
    catch
        _free_object(pointer)
        rethrow()
    end
end

"""Encode a vector as a list. Throw `ValueTypeError` for any other unsupported type."""
function _encode(input)::Ptr{Cvoid}
    input isa AbstractVector && return _encode_list(input)
    throw(ValueTypeError("unsupported Julia value: $(typeof(input)); use Callback for callable structs"))
end

"""Encode `nothing` as native None."""
function _encode(::Nothing)::Ptr{Cvoid}
    out = Ref{Ptr{Cvoid}}(C_NULL)
    _check(@capi dopt_value_new_none Int32 (Ref{Ptr{Cvoid}},) out)
    return out[]
end

"""Throw `TypeError`: native None is `nothing`, not `missing`."""
function _encode(::Missing)::Ptr{Cvoid}
    throw(TypeError(:Value, "use nothing for native None", Nothing, missing))
end

"""Encode a Boolean as a native Boolean, not as a number."""
function _encode(input::Bool)::Ptr{Cvoid}
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    status = @capi dopt_value_new_bool Int32 (UInt8, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) UInt8(input) out error
    _check(status, error[])
    return out[]
end

"""
Encode an unsigned integer or an integer above `typemax(Int64)` exactly as `UInt64`, and another integer as `Int64`.
Throw `ValueTypeError` out of range.
"""
function _encode(input::Integer)::Ptr{Cvoid}
    out = Ref{Ptr{Cvoid}}(C_NULL)
    if input isa Unsigned || input > typemax(Int64)
        0 <= input <= typemax(UInt64) || throw(ValueTypeError("integer does not fit UInt64"))
        _check(@capi dopt_value_new_uint Int32 (UInt64, Ref{Ptr{Cvoid}}) UInt64(input) out)
    else
        typemin(Int64) <= input <= typemax(Int64) || throw(ValueTypeError("integer does not fit Int64"))
        _check(@capi dopt_value_new_int Int32 (Int64, Ref{Ptr{Cvoid}}) Int64(input) out)
    end
    return out[]
end

"""Encode a real as `Float64`. A `Float64` keeps its bits, NaN payloads included."""
function _encode(input::Real)::Ptr{Cvoid}
    out = Ref{Ptr{Cvoid}}(C_NULL)
    _check(@capi dopt_value_new_real Int32 (Float64, Ref{Ptr{Cvoid}}) Float64(input) out)
    return out[]
end

"""Encode a string as native text with its length, so embedded NUL bytes stay."""
function _encode(input::AbstractString)::Ptr{Cvoid}
    text = String(input)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    status = @capi dopt_value_new_text Int32 (Ptr{UInt8}, Csize_t, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) text ncodeunits(text) out error
    _check(status, error[])
    return out[]
end

"""Clone a native value."""
function _encode(input::Value)::Ptr{Cvoid}
    pointer = _owner_pointer(input)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve input begin
        status = @capi dopt_value_clone Int32 (Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) pointer out error
        _check(status, error[])
    end
    return out[]
end

"""Encode a new native reference to the object."""
function _encode(input::Object)::Ptr{Cvoid}
    pointer = _owner_pointer(input)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve input begin
        status = @capi dopt_value_new_object Int32 (Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) pointer out error
        _check(status, error[])
    end
    return out[]
end

"""Encode a Boolean array as a native Boolean array of the same shape, rank zero included."""
function _encode(input::AbstractArray{Bool})::Ptr{Cvoid}
    return _encode_array(Array{UInt8}(input), :bool)
end

"""
Encode a real array as a native `Float64` array. Throw `ValueTypeError` for a Boolean element.
A dense `Array{Float64}` needs no Julia copy, because the native layer copies its elements.
"""
function _encode(input::AbstractArray{<:Real})::Ptr{Cvoid}
    input isa Array{Float64} && return _encode_array(input, :real)
    any(value -> value isa Bool, input) && throw(ValueTypeError("Boolean elements are not real-array elements"))
    # Typed array construction preserves rank zero; broadcast materialization unwraps it to a scalar.
    return _encode_array(Array{Float64}(input), :real)
end

"""Encode an `IndexArray` as a native index array."""
function _encode(input::IndexArray)::Ptr{Cvoid}
    return _encode_array(input.data, :index)
end

"""Copy one dense column-major array to native storage, with its shape and element strides."""
function _encode_array(storage::Array{T}, kind::Symbol)::Ptr{Cvoid} where {T<:Union{Float64,UInt8,UInt64}}
    ndims(storage) <= 32 || throw(InvalidInputError("native arrays support at most 32 dimensions"))
    shape = Csize_t[size(storage)...]
    element_strides = Int[strides(storage)...]
    out = Ref{Ptr{Cvoid}}(C_NULL)
    error = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve storage shape element_strides begin
        if kind === :real
            status = @capi dopt_value_new_real_array Int32 (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Ptr{Int}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) storage length(storage) ndims(storage) shape element_strides out error
        elseif kind === :bool
            status = @capi dopt_value_new_bool_array Int32 (Ptr{UInt8}, Csize_t, Csize_t, Ptr{Csize_t}, Ptr{Int}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) storage length(storage) ndims(storage) shape element_strides out error
        else
            status = @capi dopt_value_new_index_array Int32 (Ptr{UInt64}, Csize_t, Csize_t, Ptr{Csize_t}, Ptr{Int}, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}) storage length(storage) ndims(storage) shape element_strides out error
        end
        _check(status, error[])
    end
    return out[]
end

"""Encode a tuple as a native list."""
function _encode(input::Tuple)::Ptr{Cvoid}
    return _encode_list(input)
end

"""Encode a tuple or a vector as a native list. The list takes ownership of each child."""
function _encode_list(input::Union{Tuple,AbstractVector})::Ptr{Cvoid}
    out = Ref{Ptr{Cvoid}}(C_NULL)
    _check(@capi dopt_value_new_list Int32 (Ref{Ptr{Cvoid}},) out)
    try
        for value in input
            item = _encode(value)
            error = Ref{Ptr{Cvoid}}(C_NULL)
            # The C list consumes item even when insertion fails.
            status = @capi dopt_value_list_push Int32 (Ptr{Cvoid}, Ptr{Cvoid}, Ref{Ptr{Cvoid}}) out[] item error
            _check(status, error[])
        end
        return out[]
    catch
        _free_value(out[])
        rethrow()
    end
end

"""Encode a `NamedTuple`, or a dictionary with string or symbol keys, as a native record in iteration order."""
function _encode(input::Union{NamedTuple,AbstractDict})::Ptr{Cvoid}
    out = Ref{Ptr{Cvoid}}(C_NULL)
    _check(@capi dopt_value_new_record Int32 (Ref{Ptr{Cvoid}},) out)
    try
        for (name, value) in pairs(input)
            name isa Union{Symbol,AbstractString} || throw(ValueTypeError("record keys must be strings or symbols"))
            key = String(name)
            item = _encode(value)
            error = Ref{Ptr{Cvoid}}(C_NULL)
            # The C record consumes item even when insertion fails.
            status = @capi dopt_value_record_insert Int32 (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{Cvoid}, Ref{Ptr{Cvoid}}) out[] key ncodeunits(key) item error
            _check(status, error[])
        end
        return out[]
    catch
        _free_value(out[])
        rethrow()
    end
end

"""Copy a borrowed native value to Julia. With `plain_only`, throw `ABIMisuseError` for an object or a callback."""
function _decode(pointer::Ptr{Cvoid}, plain_only::Bool=false)
    pointer == C_NULL && throw(ABIMisuseError("cannot decode a null native value"))
    kind = @capi dopt_value_kind Int32 (Ptr{Cvoid},) pointer
    kind < 0 && _check(-kind)
    kind == 0 && return nothing
    if kind == 1
        out = Ref{UInt8}(0)
        _check(@capi dopt_value_as_bool Int32 (Ptr{Cvoid}, Ref{UInt8}) pointer out)
        out[] <= 1 || throw(ABIMisuseError("native Boolean byte is neither zero nor one"))
        return out[] == 1
    elseif kind == 2
        out = Ref{Int64}(0)
        _check(@capi dopt_value_as_int Int32 (Ptr{Cvoid}, Ref{Int64}) pointer out)
        return out[]
    elseif kind == 3
        out = Ref{UInt64}(0)
        _check(@capi dopt_value_as_uint Int32 (Ptr{Cvoid}, Ref{UInt64}) pointer out)
        return out[] <= typemax(Int64) ? Int64(out[]) : out[]
    elseif kind == 4
        out = Ref{Float64}(0)
        _check(@capi dopt_value_as_real Int32 (Ptr{Cvoid}, Ref{Float64}) pointer out)
        return out[]
    elseif kind == 5
        text = Ref{Ptr{UInt8}}(C_NULL)
        byte_count = Ref{Csize_t}(0)
        _check(@capi dopt_value_as_text Int32 (Ptr{Cvoid}, Ref{Ptr{UInt8}}, Ref{Csize_t}) pointer text byte_count)
        return _copy_text(text[], byte_count[])
    elseif kind == 6
        return _decode_list(pointer, plain_only)
    elseif kind == 7
        return _decode_record(pointer, plain_only)
    elseif 8 <= kind <= 10
        return _decode_array(pointer, kind)
    elseif kind == 11
        plain_only && throw(ABIMisuseError("plain error details cannot contain a native object"))
        out = Ref{Ptr{Cvoid}}(C_NULL)
        _check(@capi dopt_value_as_object Int32 (Ptr{Cvoid}, Ref{Ptr{Cvoid}}) pointer out)
        return _adopt_object(out[])
    elseif kind == 12
        plain_only && throw(ABIMisuseError("plain error details cannot contain a native callback"))
        return _decode_callback(pointer)
    end
    throw(ABIMisuseError("unknown native value kind: $kind"))
end

"""Copy a borrowed native list to a Julia vector."""
function _decode_list(pointer::Ptr{Cvoid}, plain_only::Bool=false)
    count = Ref{Csize_t}(0)
    _check(@capi dopt_value_list_len Int32 (Ptr{Cvoid}, Ref{Csize_t}) pointer count)
    count[] <= typemax(Int) || throw(ABIMisuseError("native list exceeds Julia's addressable size"))
    output = []
    for index in 1:Int(count[])
        item = Ref{Ptr{Cvoid}}(C_NULL)
        _check(@capi dopt_value_list_get Int32 (Ptr{Cvoid}, Csize_t, Ref{Ptr{Cvoid}}) pointer (index - 1) item)
        push!(output, _decode(item[], plain_only))
    end
    return output
end

"""Copy a borrowed native record to a `NamedTuple` with the same key order."""
function _decode_record(pointer::Ptr{Cvoid}, plain_only::Bool=false)::NamedTuple
    count = Ref{Csize_t}(0)
    _check(@capi dopt_value_record_len Int32 (Ptr{Cvoid}, Ref{Csize_t}) pointer count)
    count[] <= typemax(Int) || throw(ABIMisuseError("native record exceeds Julia's addressable size"))
    names = Symbol[]
    values = []
    for index in 1:Int(count[])
        key = Ref{Ptr{UInt8}}(C_NULL)
        key_length = Ref{Csize_t}(0)
        item = Ref{Ptr{Cvoid}}(C_NULL)
        _check(@capi dopt_value_record_entry Int32 (Ptr{Cvoid}, Csize_t, Ref{Ptr{UInt8}}, Ref{Csize_t}, Ref{Ptr{Cvoid}}) pointer (index - 1) key key_length item)
        push!(names, Symbol(_copy_text(key[], key_length[])))
        push!(values, _decode(item[], plain_only))
    end
    return NamedTuple{Tuple(names)}(Tuple(values))
end

"""Copy a borrowed native array to a Julia array with the same shape and element positions."""
function _decode_array(pointer::Ptr{Cvoid}, kind::Int32)
    rank = Ref{Csize_t}(0)
    native_shape = Ref{Ptr{Csize_t}}(C_NULL)
    data = Ref{Ptr{Cvoid}}(C_NULL)
    _check(@capi dopt_value_array Int32 (Ptr{Cvoid}, Ref{Csize_t}, Ref{Ptr{Csize_t}}, Ref{Ptr{Cvoid}}) pointer rank native_shape data)
    rank[] <= 32 || throw(ABIMisuseError("native array rank exceeds 32"))
    shape = ntuple(Int(rank[])) do axis
        dimension = unsafe_load(native_shape[], axis)
        dimension <= typemax(Int) || throw(ABIMisuseError("native dimension exceeds Julia's addressable size"))
        Int(dimension)
    end
    count = foldl(Base.checked_mul, shape; init=1)
    type = kind == 8 ? Float64 : kind == 9 ? UInt8 : UInt64
    count <= div(typemax(Int), sizeof(type)) || throw(ABIMisuseError("native array byte size overflows"))
    count > 0 && data[] == C_NULL && throw(ABIMisuseError("native nonempty array has a null data pointer"))
    kind == 8 && return _copy_row_major(Float64, Float64, data[], shape, count)
    kind == 9 && return _copy_row_major(UInt8, Bool, data[], shape, count)
    return _copy_row_major(UInt64, UInt64, data[], shape, count)
end

"""
Copy row-major native storage of element type `S` to a new Julia array of element type `T`.
Boolean storage (`S == UInt8`) must hold only the bytes 0 and 1.
`S`, `T`, and the rank `N` are type parameters, so Julia compiles one copy loop per combination without dynamic dispatch.
"""
function _copy_row_major(::Type{S}, ::Type{T}, data::Ptr{Cvoid}, shape::NTuple{N,Int}, count::Int) where {S,T,N}
    result = Array{T,N}(undef, shape)
    count == 0 && return result
    native = unsafe_wrap(Vector{S}, Ptr{S}(data), count; own=false)
    if S === UInt8
        all(value -> value <= 0x01, native) || throw(ABIMisuseError("native Boolean array has invalid bytes"))
    end
    if N <= 1
        copyto!(result, native)
    else
        # A row-major array is column-major storage with its axes in reverse order.
        permutedims!(result, reshape(native, reverse(shape)), reverse(ntuple(identity, N)))
    end
    return result
end
