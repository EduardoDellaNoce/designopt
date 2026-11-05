# Protect value semantics, owner-thread release, runtime dispatch, and the C callback boundary.

"""
    copied_value(input)

Return the public Value/fetch round trip and close its temporary handle.
This fixture exercises typed transport without a numerical operation.
"""
function copied_value(input)
    value = Value(input)
    try
        return fetch(value)
    finally
        close(value)
    end
end

"""
    callback_boundary_result(callback::Callback, arguments::Tuple)

Invoke the package's real C callback trampoline with native argument storage.
Return its C status and copied output. Release fixture-owned handles and callback roots.
The enclosing _with_operation fixture supplies the operation's failure latch.
"""
function callback_boundary_result(callback::Callback, arguments::Tuple)
    token = DesignOptRsWrapper._root_callback(callback)
    input = nothing
    output = Ref{Ptr{Cvoid}}(C_NULL)
    try
        input = Value(arguments)
        pointer = DesignOptRsWrapper._owner_pointer(input)
        GC.@preserve input output begin
            status = ccall(DesignOptRsWrapper._invoke_pointer[], Int32,
                (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ref{Ptr{Cvoid}}),
                Ptr{Cvoid}(token), pointer, C_NULL, output)
        end
        result = output[] == C_NULL ? nothing : DesignOptRsWrapper._decode(output[])
        return (status=status, result=result)
    finally
        DesignOptRsWrapper._free_value(output[])
        input === nothing || close(input)
        DesignOptRsWrapper._release_callback(Ptr{Cvoid}(token))
    end
end

@testset "None, numeric kinds, and ordered records survive transport" begin
    nan = reinterpret(Float64, UInt64(0x7ff8000000000042))
    record = NamedTuple{(:status, Symbol("unusual key"), :unset, :not_a_number, :infinity, :large)}(
        ("not_converged", false, nothing, nan, Inf, typemax(UInt64)),
    )
    result = copied_value(record)
    @test keys(result) == keys(record)
    @test result.status == "not_converged"
    @test result[Symbol("unusual key")] === false
    @test result.unset === nothing
    @test reinterpret(UInt64, result.not_a_number) == reinterpret(UInt64, nan)
    @test result.infinity == Inf
    @test result.large === typemax(UInt64)
    @test copied_value(Int64(-3)) === Int64(-3)
    @test copied_value(UInt64(7)) === Int64(7)
    @test copied_value("a\0b\u03bb") == "a\0b\u03bb"
    @test_throws TypeError copied_value(missing)
    @test_throws ValueTypeError copied_value(2.0 + 0.0im)
    @test_throws ValueTypeError copied_value([1.0 + 0.0im, 2.0 + 1.0im])
    @test_throws ValueTypeError copied_value(Real[true, 1.0])
    @test_throws InvalidInputError IndexArray([-1])
    @test_throws ValueTypeError IndexArray([false])
end

@testset "Array shape and logical indices survive dense copies" begin
    source = reshape(Float64.(1:60), 3, 4, 5)
    for array in (source, @view(source[3:-1:1, 1:2:4, 5:-2:1]),
        permutedims(source, (3, 1, 2)), zeros(2, 0, 3), Float64[],
        reshape([3.0], ()), [1.0, -0.0, Inf, -Inf])
        output = copied_value(array)
        @test size(output) == size(array)
        @test output == Array(array)
    end
    nan_bits = UInt64[0x7ff8000000000001, 0xfff800000000002a, 0x8000000000000000, 0]
    array = reshape(reinterpret(Float64, nan_bits), 2, 2)
    output = copied_value(@view array[2:-1:1, :])
    @test reinterpret(UInt64, vec(output)) == reinterpret(UInt64, vec(Array(@view array[2:-1:1, :])))
    labels = reshape(Bool[true, false, false, true, false, true], 2, 3)
    @test copied_value(@view(labels[:, 3:-1:1])) == labels[:, 3:-1:1]
    @test eltype(copied_value(labels)) === Bool
    indices = reshape(UInt64[0, 3, typemax(UInt64), 5], 2, 2)
    @test copied_value(IndexArray(@view(indices[:, 2:-1:1]))) == indices[:, 2:-1:1]
end

@testset "Runtime registry and native result signals remain distinct" begin
    registry = describe()
    @test registry.schema == "designopt.bridge.registry/1"
    @test isabspath(library_path())
    record = (status="evaluation-limit", success=false, feasible=true, evidence=nothing, score=NaN)
    result = call("_bridge_identity", record)
    @test result.status == record.status
    @test result.success === false
    @test result.feasible === true
    @test result.evidence === nothing
    @test isnan(result.score)
    @test_throws UnsupportedError call("_not_a_registered_operation")
    @test_throws InvalidInputError call("_bridge_version"; unrecognized=true)
    # Generated names use the stable callable implementation declared before initialization.
    generated = getproperty(DesignOptRsWrapper, :_bridge_identity)
    @test generated("native") == "native"
end

@testset "Native callback values retain their kind and expire with their host scope" begin
    original = Value(Callback(() -> nothing))
    opaque = nothing
    echoed = nothing
    retained = Ref{Union{Nothing,NativeCallback}}(nothing)
    try
        opaque = fetch(original)
        @test opaque isa Value
        echoed = call("_bridge_identity", opaque)
        @test echoed isa Value
        DesignOptRsWrapper._with_operation() do context
            result = callback_boundary_result(Callback(callback -> begin
                retained[] = callback
                @test callback isa NativeCallback
                nothing
            end), (Callback(() -> 1.0),))
            @test result.status == 0
        end
        @test !isopen(retained[])
        @test_throws ABIMisuseError retained[]([1.0])
        @test_throws ABIMisuseError Value(retained[])
    finally
        retained[] === nothing || close(retained[])
        echoed === nothing || close(echoed)
        opaque === nothing || close(opaque)
        close(original)
    end
end

@testset "Close is idempotent and owner-thread checks precede native access" begin
    value = Value([1.0, 2.0])
    try
        @test isopen(value)
        if Threads.nthreads(:default) < 2
            @testset "two default Julia threads are required for affinity qualification" begin
                @test Threads.nthreads(:default) >= 2
            end
        else
            owner = Threads.threadid()
            observed = Channel{Bool}(Threads.nthreads(:default))
            Threads.@threads :static for slot in 1:Threads.nthreads(:default)
                if Threads.threadid() != owner
                    rejected = try
                        fetch(value)
                        false
                    catch error
                        error isa WrongThreadError
                    end
                    put!(observed, rejected)
                end
            end
            @test isready(observed)
            while isready(observed)
                @test take!(observed)
            end
        end
        close(value)
        close(value)
        @test !isopen(value)
        @test_throws ABIMisuseError fetch(value)
    finally
        close(value)
    end
end

@testset "Native boundaries restore the caller's task scheduling state" begin
    task = current_task()
    previous = task.sticky
    try
        task.sticky = false
        @test copied_value([1.0]) == [1.0]
        @test task.sticky === false
        @test_throws UnsupportedError call("_not_a_registered_operation")
        @test task.sticky === false
    finally
        task.sticky = previous
    end
end

@testset "A C callback keeps the first original exception and its trace" begin
    original = ErrorException("first Julia callback failure")
    later_calls = Ref(0)
    observed = try
        DesignOptRsWrapper._with_operation() do context
            first = callback_boundary_result(Callback(() -> throw(original)), ())
            later = callback_boundary_result(Callback(() -> (later_calls[] += 1)), ())
            @test first.status == 6
            @test first.result === nothing
            @test later.status == 6
            @test later_calls[] == 0
        end
        nothing
    catch error
        error
    end
    @test observed === original
    @test !isempty(callback_backtrace())
    retained_scope = Ref{Union{Nothing,Scope}}(nothing)
    DesignOptRsWrapper._with_operation() do context
        result = callback_boundary_result(Callback(; scoped=true) do scope, point
            retained_scope[] = scope
            GC.gc()
            (received=copy(point), optional=nothing)
        end, ([1.0, 2.0],))
        @test result.status == 0
        @test result.result.received == [1.0, 2.0]
        @test result.result.optional === nothing
    end
    @test callback_backtrace() === nothing
    @test_throws ABIMisuseError request(retained_scope[], "expired", [1.0])
end
