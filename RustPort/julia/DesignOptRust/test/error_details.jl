# Protect pure error evidence, task-local lifetime, and unchanged callback exception identity.

"""
    with_preserved_error_task_state(run)

Run one error-details fixture on its entering thread.
Restore both task-local error diagnostics and task scheduling state after success or failure.
The fixture closes all native handles before returning.
"""
function with_preserved_error_task_state(run::F) where {F}
    return DesignOptRust._on_thread() do
        storage = task_local_storage()
        keys = (DesignOptRust._ERROR_DETAILS_KEY, DesignOptRust._BACKTRACE_KEY)
        previous = map(key -> (present=haskey(storage, key), value=get(storage, key, nothing)), keys)
        try
            run()
        finally
            for (key, saved) in zip(keys, previous)
                if saved.present
                    task_local_storage(key, saved.value)
                else
                    delete!(storage, key)
                end
            end
        end
    end
end

@testset "Binding errors own pure independent evidence" begin
    bits = UInt64[0x7ff8000000000042, 0x8000000000000000, 0x7ff0000000000000, 0xfff0000000000000]
    frame = reshape(copy(reinterpret(Float64, bits)), 2, 2)
    evidence = (
        schema="designopt.error-details/1",
        work_limit=nothing,
        model_work=(total_rows=0,),
        partial_evaluation=[(performance_deficit=frame, physical_feasibility_deficit=zeros(2, 0))],
        case_id="calibration-case",
        geometry_status=nothing,
        region_operation=nothing,
    )
    error = EvaluationError("native evaluation failed", evidence)
    @test error isa BindingError
    @test error isa DesignOptError
    @test error.message == "native evaluation failed"
    @test error.details.schema == evidence.schema
    @test error.details.work_limit === nothing
    @test error.details.case_id == "calibration-case"
    @test error.details.geometry_status === nothing
    @test error.details.region_operation === nothing
    copied_frame = error.details.partial_evaluation[1].performance_deficit
    @test reinterpret(UInt64, vec(copied_frame)) == bits
    @test size(error.details.partial_evaluation[1].physical_feasibility_deficit) == (2, 0)
    frame[1] = 0.0
    empty!(evidence.partial_evaluation)
    @test length(error.details.partial_evaluation) == 1
    @test reinterpret(UInt64, copied_frame[1]) == bits[1]
    @test EvaluationError("no evidence").details === nothing
    @test_throws ABIMisuseError EvaluationError("bad schema", (schema="other.schema/1",))
    @test_throws ABIMisuseError EvaluationError("host callback is not plain",
        (schema="designopt.error-details/1", callback=Callback(identity)))
    @test_throws ABIMisuseError EvaluationError("pointer is not plain",
        (schema="designopt.error-details/1", pointer=Ptr{Cvoid}(1)))
end

@testset "Native details survive handles and clear on the next outer operation" begin
    with_preserved_error_task_state() do
        calls = Ref(0)
        original = ErrorException("original callback failure beside native error evidence")
        forbidden = function (arguments...)
            calls[] += 1
            throw(original)
        end
        leaf = call("NativeEvaluator.leaf", forbidden)
        capped = nothing
        copied = nothing
        try
            capped = call("NativeEvaluator.multi_fidelity", leaf, leaf, forbidden;
                model_work=(maximum_rows=0,))
            failure = try
                call_method(capped, "__call__", reshape([0.5], 1, 1))
                nothing
            catch error
                error
            end
            @test failure isa EvaluationError
            @test calls[] == 0
            copied = last_error_details()
            @test copied.schema == "designopt.error-details/1"
            @test copied.model_work.total_rows == 0
            @test copied.work_limit.maximum_rows == 0
            @test copied.work_limit.requested_rows == 1
            @test copied.work_limit.operation_depth == 1
            @test isempty(copied.partial_evaluation)
            mutable_copy = last_error_details()
            push!(mutable_copy.partial_evaluation, nothing)
            @test isempty(last_error_details().partial_evaluation)
            @test isempty(failure.details.partial_evaluation)

            # A normal work-limit result is not converted into a thrown binding failure.
            ordinary = call_method(leaf, "evaluate", reshape([0.5], 1, 1);
                model_work=(maximum_rows=0,))
            @test ordinary.termination == "work_limit"
            @test last_error_details() === nothing
            @test calls[] == 0

            host_failure = try
                call_method(leaf, "evaluate", reshape([0.5], 1, 1))
                nothing
            catch error
                error
            end
            @test host_failure === original
            @test !(host_failure isa BindingError)
            @test calls[] == 1
            @test !isempty(callback_backtrace())
            @test last_error_details() === nothing

            unavailable = try
                call("_not_a_registered_operation")
                nothing
            catch error
                error
            end
            @test unavailable isa UnsupportedError
            @test unavailable.details === nothing
            @test last_error_details() === nothing
        finally
            capped === nothing || close(capped)
            close(leaf)
            drain_releases!()
        end
        @test copied.schema == "designopt.error-details/1"
        @test copied.work_limit.requested_rows == 1
    end
end
