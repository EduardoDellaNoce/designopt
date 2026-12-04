# Run the transport checks, then one behavior test file per native family.
using Test
using Libdl
using DesignOptRsWrapper

@testset "DesignOptRsWrapper" begin
    include("foundation.jl")
    include("error_and_finalizer_lifetimes.jl")
    foundation_only = get(ENV, "DESIGNOPT_JULIA_FOUNDATION_ONLY", "0") == "1"
    # error_details.jl needs the truss and evaluator families, so foundation-only mode skips it.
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
