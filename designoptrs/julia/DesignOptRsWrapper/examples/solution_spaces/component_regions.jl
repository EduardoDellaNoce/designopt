# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# When does it help to group two coordinates?
#
# The unit disk couples x and y. Two independent intervals must also allow every
# combination of their endpoints. One planar component can cut away a corner
# and still keep points near the axes. Compare both candidates on the same grid.
# A grid gives a resolution-dependent estimate of coverage. It can miss bad designs.
#
# Include this file and call component_regions(). Change the sample count to 100.
# Does the same representation still retain more good grid points?
using DesignOptRsWrapper
isdefined(@__MODULE__, :close_lesson_handles) || include("../_native_handles.jl")

"""
    component_regions(sample_count::Int=40)

Search the disk with a positive number of samples per iteration.
Return the grid, its exact labels and each candidate's membership and stopping reason.
"""
function component_regions(sample_count::Int=40)
    evaluations = DesignOptRsWrapper.Object[]
    function disk(samples)
        evaluation = new_object(:DesignEvaluation, sum(abs2, samples; dims=2) .- 1)
        push!(evaluations, evaluation)
        return evaluation
    end

    axis = range(-1, 1; length=41)
    grid = hcat(repeat(axis; inner=length(axis)), repeat(axis; outer=length(axis)))
    good = vec(sum(abs2, grid; dims=2) .<= 1)
    options = (number_samples=sample_count, maximum_exploration_iterations=5,
               maximum_consolidation_iterations=1)
    # ComponentLayout uses zero-based coordinates, even in Julia.
    layouts = ((indices=((0,), (1,)), kinds=("bounding-box", "bounding-box")),
               (indices=((0, 1),), kinds=("planar",)))
    domain = new_object(:DesignBox, [-1.0, -1.0], [1.0, 1.0])
    initial = nothing
    try
        initial = new_object(:DesignBox, [-0.5, -0.5], [0.5, 0.5])
        candidates = map(layouts) do spec
            layout = new_object(:ComponentLayout, spec.indices, 2)
            result = nothing
            try
                result = call(:optimize_components_from_box, disk, initial, domain, layout;
                    kinds=spec.kinds, options, seed=7)
                regions = result.candidate_regions
                @assert length(regions) == length(spec.indices)
                inside = trues(size(grid, 1))
                for (indices, region) in zip(spec.indices, regions)
                    # A design belongs to the product if every local projection is inside.
                    columns = collect(indices) .+ 1
                    inside .&= call_method(region, :classify, grid[:, columns]).is_inside
                    outside = fill(2.0, 1, length(columns))
                    @assert !only(call_method(region, :classify, outside).is_inside)
                end
                kept = count(inside .& good)
                bad = count(inside .& .!good)
                @assert kept + bad == count(inside) > 0
                println(spec.kinds, " good grid points retained: ", kept, " of ", count(good),
                    ", bad points inside: ", bad, ", stop: ", result.termination_reason)
                (; spec.kinds, inside, kept, bad, result.termination_reason)
            finally
                close_lesson_handles((result, layout))
            end
        end
        return (; grid, good, candidates)
    finally
        close_lesson_handles((evaluations, initial, domain))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    component_regions()
end
