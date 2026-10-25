# Native surrogate behavior through the generic Julia wrapper.
# Private source only. Root includes this file from the package test runner.
using Test
using DesignOptRust

@testset "Native surrogate behavior" begin
    model = new_object("Surrogate")
    prediction = nothing
    bounds = nothing
    try
        call_method(model, "fit", reshape([0.0, 1.0, 2.0], 3, 1), reshape([1.0, 3.0, 5.0], 3, 1))
        prediction = call_method(model, "predict", reshape([1.5], 1, 1))
        @test call_method(prediction, "mean")[1, 1] ≈ 4.0 atol=1e-10
        @test call_method(prediction, "standard_deviation") === nothing
        @test call_method(model, "diagnostics").accepted_rows == 3
        @test_throws ValueTypeError call("expected_improvement", prediction, 0, true)
        @test_throws ValueTypeError call_method(prediction, "select", [0.5])
        bounds = new_object("DesignBox", [0.0], [1.0])
        sentinel = ErrorException("surrogate callback identity")
        calls = Ref(0)
        failure = samples -> begin
            calls[] += 1
            throw(sentinel)
        end
        caught = try
            call("optimize_acquisition", Callback(failure), bounds, reshape([0.5], 1, 1))
            nothing
        catch error
            error
        end
        @test caught === sentinel
        @test calls[] == 1
    finally
        prediction === nothing || close(prediction)
        bounds === nothing || close(bounds)
        close(model)
    end
end
