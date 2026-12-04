# Protect core box geometry, deficit conversion, absent groups, and callback exception identity.

@testset "core box geometry and strict controls" begin
    box = new_object("DesignBox", [0.0, 2.0], [2.0, 2.0])
    try
        @test call_method(box, "dimension") == 2
        rows = call("sample_box", box, 3; seed=17)
        @test size(rows) == (3, 2)
        @test rows[:, 2] == fill(2.0, 3)
        @test_throws Exception call("sample_box", box, 1.5)
        @test_throws Exception call("box_measure_volume", box, true)
    finally
        close(box)
    end
    @test call("box_volumes", [0.0 2.0; 1.0 3.0], [2.0 4.0; 1.0 5.0]) == [4.0, 0.0]
end

@testset "core conversion and absent groups" begin
    prepared = new_object("PreparedDeficitConversion", (lower_limit=NaN, upper_limit=NaN))
    absent = new_object("MappingResult", 2)
    empty = new_object("MappingResult", 2, zeros(2, 0))
    try
        result = call_method(prepared, "convert", reshape([1.0], 1, 1))
        @test result[1] == fill(-Inf, 1, 1)
        @test call_method(absent, "performance") === nothing
        @test size(call_method(empty, "performance")) == (2, 0)
    finally
        close(empty)
        close(absent)
        close(prepared)
    end
end

@testset "core scoped model and original exceptions" begin
    marker = ErrorException("original Julia core failure")
    count = Ref(0)
    model = function (points)
        count[] += 1
        throw(marker)
    end
    adapter = Callback((scope, original, points) -> request(scope, "model", points); scoped=true)
    captured = nothing
    try
        call("differentiate_stencil", reshape([1.0], 1, 1), model; adapter=adapter)
    catch error
        captured = error
    end
    @test captured === marker
    @test count[] == 1
end
