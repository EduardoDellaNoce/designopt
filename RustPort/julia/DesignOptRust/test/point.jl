# Native point behavior through the public Julia API. Root runs this after Wave 1 qualification.
using Test
using DesignOptRust

@testset "Point status, strict inputs, counted probes, and callback identity" begin
    bounds = new_object("PointBounds", [-2.0], [2.0])
    calls = Ref(0)
    objective = Callback(x -> begin
        calls[] += 1
        sum(abs2, x)
    end)
    try
        result = call("limited_memory_bfgs", objective, [1.0], bounds; options=(max_evaluations=0,))
        @test calls[] == 0
        @test result.feasible === nothing
        @test result.objective_value === nothing
        @test result.status == "max_evaluations"
        @test result.counts.total == 0
        @test result.counts.analytic_gradient === nothing
        @test_throws ValueTypeError call("limited_memory_bfgs", objective, [1.0], bounds; options=(gradient_tolerance=true,))
        @test_throws ValueTypeError call("limited_memory_bfgs", objective, [1.0], bounds; options=(max_iterations=1.5,))
        @test calls[] == 0

        gradient = Callback((scope, x) -> begin
            for point in ([0.5], [0.25])
                value = request(scope, "point.objective", point)
                value === nothing && return nothing
            end
            [2.0]
        end; scoped=true)
        result = call("limited_memory_bfgs", objective, [1.0], bounds;
            options=(max_evaluations=2,), gradient=gradient)
        @test calls[] == 2
        @test result.status == "max_evaluations"
        @test result.counts.objective == 2

        original = ErrorException("point callback identity")
        failure = Callback(x -> throw(original))
        caught = try
            call("limited_memory_bfgs", failure, [1.0], bounds)
            nothing
        catch error
            error
        end
        @test caught === original

        move_box = new_object("DesignBox", [-1.0], [1.0])
        problem = new_object("MmaSubproblem", [0.0], ones(1, 1), ones(1, 1),
            [0.0], [-2.0], [2.0], move_box)
        solver = Callback((scope, objective_model, initial, model_bounds, constraint_model) -> begin
            try
                objective_values = request(scope, "bridge.callback",
                    (callback=objective_model, arguments=(initial,)))
                constraint_values = request(scope, "bridge.callback",
                    (callback=constraint_model, arguments=(initial,)))
                @test length(objective_values) == 1
                @test size(constraint_values, 1) == 1
                (initial, nothing)
            finally
                close(model_bounds)
            end
        end; scoped=true)
        try
            mma = call("mma_subproblem", problem; solver=solver)
            @test mma.success === nothing
            @test mma.iterations === nothing
            @test mma.residual_norm === nothing
            @test mma.multipliers === nothing
        finally
            close(problem)
            close(move_box)
        end
    finally
        close(bounds)
    end
end
