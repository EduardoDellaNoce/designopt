# Native SSO and region behavior candidates. Root runs these after Wave 1 integration.
using Test
using DesignOptRust

@testset "Native regions and authoritative evaluator work" begin
    domain = new_object(:DesignBox, [0.0], [1.0])
    region = call("CandidateRegion.box_region", domain)
    calls = Ref(0)
    returned_evaluations = DesignOptRust.Object[]
    leaf = function (samples)
        calls[] += 1
        evaluation = new_object(:DesignEvaluation, fill(-1.0, size(samples, 1), 1))
        push!(returned_evaluations, evaluation)
        evaluation
    end
    evaluator = call("NativeEvaluator.leaf", leaf)
    original = ErrorException("original SSO callback exception")
    failure_calls = Ref(0)
    failing = call("NativeEvaluator.leaf", samples -> begin
        failure_calls[] += 1
        throw(original)
    end)
    no_admission = call("NativeEvaluator.multi_fidelity", failing, failing,
        (args...) -> begin
            failure_calls[] += 1
            throw(original)
        end; model_work=(maximum_rows=0,))
    copied_details = nothing
    try
        measure = call(:estimate_region_measure, region)
        @test measure.exact
        @test measure.value == 1.0
        @test measure.inside_count === nothing
        classification = call_method(region, :classify, reshape([0.0, 0.5, 1.5], 3, 1))
        @test classification.is_inside == [true, true, false]
        capped = call_method(evaluator, :evaluate, reshape([0.25, 0.75], 2, 1); model_work=(maximum_rows=0,))
        @test calls[] == 0
        @test capped.termination == "work_limit"
        @test capped.evaluation === nothing
        @test capped.model_work.total_rows == 0
        completed = call_method(evaluator, :evaluate, reshape([0.5], 1, 1))
        @test calls[] == 1
        @test completed.termination == "complete"
        @test completed.model_work.total_rows == 1
        close(completed.evaluation)
        native_limit = try
            call_method(no_admission, "__call__", reshape([0.5], 1, 1))
            nothing
        catch error
            error
        end
        @test native_limit isa DesignOptRust.EvaluationError
        @test failure_calls[] == 0
        copied_details = native_limit.details
        @test copied_details.schema == "designopt.error-details/1"
        @test copied_details.model_work.total_rows == 0
        @test copied_details.work_limit.maximum_rows == 0
        @test copied_details.work_limit.requested_rows == 1
        @test copied_details.work_limit.operation_depth == 1
        @test isempty(copied_details.partial_evaluation)
        caught = try
            call_method(failing, :evaluate, reshape([0.5], 1, 1))
            nothing
        catch error
            error
        end
        @test caught === original
        @test failure_calls[] == 1
        statistics = call(:descriptive_statistics, (2.0, nothing))
        @test statistics.missing == 1
        @test statistics.sample_variance === nothing
    finally
        close(no_admission)
        close(failing)
        close(evaluator)
        for evaluation in returned_evaluations
            close(evaluation)
        end
        close(region)
        close(domain)
        drain_releases!()
    end
    @test copied_details.schema == "designopt.error-details/1"
end
