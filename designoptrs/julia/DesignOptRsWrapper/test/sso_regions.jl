using Test
using DesignOptRsWrapper

@testset "Native regions and evaluators" begin
    domain = new_object(:DesignBox, [0.0], [1.0])
    region = call("CandidateRegion.box_region", domain)
    calls = Ref(0)
    returned_evaluations = DesignOptRsWrapper.Object[]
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
    try
        measure = call(:estimate_region_measure, region)
        @test measure.exact
        @test measure.value == 1.0
        @test measure.inside_count === nothing
        classification = call_method(region, :classify, reshape([0.0, 0.5, 1.5], 3, 1))
        @test classification.is_inside == [true, true, false]
        completed = call_method(evaluator, :evaluate, reshape([0.5], 1, 1))
        @test calls[] == 1
        close(completed)
        defaults = call(:component_sso_defaults)
        @test defaults.trimming.passes == "reduced"
        @test defaults.trimming.order == "score-ascending-then-descending"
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
        close(failing)
        close(evaluator)
        for evaluation in returned_evaluations
            close(evaluation)
        end
        close(region)
        close(domain)
        drain_releases!()
    end
end
