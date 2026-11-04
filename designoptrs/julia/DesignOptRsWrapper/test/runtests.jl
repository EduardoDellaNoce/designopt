# Run foundation transport checks and the family-owned behavioral test files.
using Test
using Libdl
using DesignOptRsWrapper

@testset "DesignOptRsWrapper" begin
    include("foundation.jl")
    include("error_and_finalizer_lifetimes.jl")
    foundation_only = get(ENV, "DESIGNOPT_JULIA_FOUNDATION_ONLY", "0") == "1"
    # This transport regression uses the exact S3 production zero-admission fixture.
    foundation_only || include("error_details.jl")
    for family in ("core", "point", "sso_regions", "surrogate")
        file = joinpath(@__DIR__, family * ".jl")
        if isfile(file)
            include(file)
        elseif !foundation_only
            @testset "$family family file is required" begin
                @test isfile(file)
            end
        else
            @info "Family test file is absent in explicit foundation-only mode" family file
        end
    end
end
