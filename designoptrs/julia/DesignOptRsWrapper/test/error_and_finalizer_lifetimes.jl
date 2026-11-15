# Protect Boolean error evidence, delayed finalizer release, and nested callback traces.

"""
    with_wrapper_diagnostics_restored(run)

Run a wrapper regression on its entering thread.
Restore the calling task's error evidence, callback trace, and scheduling state afterward.
Each regression closes its native handles before returning.
"""
function with_wrapper_diagnostics_restored(run::F) where {F}
    return DesignOptRsWrapper._on_thread() do
        storage = task_local_storage()
        keys = (DesignOptRsWrapper._ERROR_DETAILS_KEY, DesignOptRsWrapper._BACKTRACE_KEY)
        saved = map(key -> (present=haskey(storage, key), value=get(storage, key, nothing)), keys)
        try
            run()
        finally
            for (key, previous) in zip(keys, saved)
                if previous.present
                    task_local_storage(key, previous.value)
                else
                    delete!(storage, key)
                end
            end
        end
    end
end

"""
    unavailable_details_accessor(error, output, failure)::Int32

Simulate an unavailable C error-details accessor without reading the borrowed native error.
Clear both output slots and return ABI misuse. Never throw through the C boundary.
"""
function unavailable_details_accessor(error::Ptr{Cvoid}, output::Ptr{Ptr{Cvoid}},
    failure::Ptr{Ptr{Cvoid}})::Int32
    try
        output == C_NULL || unsafe_store!(output, Ptr{Cvoid}(C_NULL))
        failure == C_NULL || unsafe_store!(failure, Ptr{Cvoid}(C_NULL))
        return Int32(10)
    catch
        return Int32(11)
    end
end

"""
    throw_inner_callback_exception(original)

Throw the supplied exception from an identifiable inner callback frame.
Prevent inlining so the preserved raw callback trace can name this user frame.
"""
Base.@noinline function throw_inner_callback_exception(original)
    throw(original)
end

"""Throw a fieldless exception from an earlier nested callback frame."""
Base.@noinline function throw_earlier_divide_exception()
    div(1, 0)
end

"""Throw the same fieldless exception type from a later independent callback frame."""
Base.@noinline function throw_later_divide_exception()
    div(1, 0)
end

with_wrapper_diagnostics_restored() do
    @testset "decoded Boolean-array evidence remains plain error evidence" begin
        stored = DesignOptRsWrapper.Value((schema="designopt.error-details/1", mask=[true, false]))
        try
            evidence = fetch(stored)
            error = DesignOptRsWrapper.InvalidInputError("rejected", evidence)
            @test error.details.mask == [true, false]
        finally
            close(stored)
        end
    end

    @testset "Boolean evidence copies keep shape and independence" begin
        for mask in (BitVector([true, false]), BitArray([true false; false true]),
            falses(2, 0), fill(true))
            expected = copy(mask)
            error = EvaluationError("Boolean evidence", (schema="designopt.error-details/1", mask=mask))
            @test eltype(error.details.mask) === Bool
            @test size(error.details.mask) == size(mask)
            @test error.details.mask == expected
            if !isempty(mask)
                index = first(CartesianIndices(mask))
                mask[index] = !mask[index]
                @test error.details.mask == expected
            end
        end
    end

    @testset "Unavailable details keep the native error category and message" begin
        baseline = try
            call("_lifetime_unregistered_operation")
            nothing
        catch error
            error
        end
        @test baseline isa UnsupportedError
        original_accessor = DesignOptRsWrapper._addresses.dopt_error_details[]
        replacement = @cfunction(unavailable_details_accessor, Int32,
            (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}}))
        try
            DesignOptRsWrapper._addresses.dopt_error_details[] = replacement
            failure = try
                call("_lifetime_unregistered_operation")
                nothing
            catch error
                error
            end
            @test failure isa UnsupportedError
            @test failure.message == baseline.message
            @test failure.details === nothing
        finally
            DesignOptRsWrapper._addresses.dopt_error_details[] = original_accessor
        end
    end

    @testset "A busy release queue defers finalization until the next attempt" begin
        value = Value(1.0)
        try
            lock(DesignOptRsWrapper._release_lock)
            try
                finalize(value)
                @test isopen(value)
            finally
                unlock(DesignOptRsWrapper._release_lock)
            end
            finalize(value)
            @test !isopen(value)
            @test drain_releases!() >= 1
        finally
            close(value)
            drain_releases!()
        end
    end

    @testset "A nested operation preserves the inner callback's original trace" begin
        original = ErrorException("nested callback trace identity")
        nested = function ()
            return DesignOptRsWrapper._with_operation() do inner_context
                callback_boundary_result(Callback(() -> throw_inner_callback_exception(original)), ())
            end
        end
        caught = try
            DesignOptRsWrapper._with_operation() do outer_context
                callback_boundary_result(Callback(nested), ())
            end
            nothing
        catch error
            error
        end
        @test caught === original
        trace = callback_backtrace()
        @test trace !== nothing
        @test any(frame -> frame.func == :throw_inner_callback_exception, stacktrace(trace))
    end

    @testset "A failing native value constructor can clear an earlier details snapshot" begin
        DesignOptRsWrapper._publish_error_details!((schema="designopt.error-details/1", case_id="earlier"))
        @test last_error_details().case_id == "earlier"
        @test_throws InvalidInputError Value(String(UInt8[0xff]))
        @test last_error_details() === nothing
    end

    @testset "Handled fieldless exceptions do not replace a later callback trace" begin
        handled_nested = function ()
            try
                DesignOptRsWrapper._with_operation() do inner_context
                    callback_boundary_result(Callback(throw_earlier_divide_exception), ())
                end
            catch error
                error isa DivideError || rethrow()
            end
            return nothing
        end
        for same_callback in (true, false)
            caught = try
                DesignOptRsWrapper._with_operation() do outer_context
                    if same_callback
                        callback_boundary_result(Callback(() -> begin
                            handled_nested()
                            throw_later_divide_exception()
                        end), ())
                    else
                        callback_boundary_result(Callback(handled_nested), ())
                        callback_boundary_result(Callback(throw_later_divide_exception), ())
                    end
                end
                nothing
            catch error
                error
            end
            @test caught isa DivideError
            trace = stacktrace(callback_backtrace())
            @test any(frame -> frame.func == :throw_later_divide_exception, trace)
            @test !any(frame -> frame.func == :throw_earlier_divide_exception, trace)
        end
    end
end
