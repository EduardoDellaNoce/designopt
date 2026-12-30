# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Does a different growth rate give a larger box in the unit disk?
#
# Within a batch, the two cases start from the same random state.
# This pairing reduces noise when the outcomes move together. Independent seeds
# show how much the difference varies. A large sampled box can contain bad corners.
# Compare the areas after shrinking each box toward the origin just enough to fit.
#
# Include this file and compare paired_batches(6) with paired_batches(24).
# How does the standard error of the mean difference change?
using DesignOptRsWrapper
isdefined(@__MODULE__, :close_lesson_handles) || include("../_native_handles.jl")

"""
    paired_batches(repeats::Int=6)

Compare two fixed growth rates with at least two independent batches.
Return paired areas and summary statistics for the faster rate minus the slower rate.
"""
function paired_batches(repeats::Int=6)
    repeats >= 2 || throw(ArgumentError("Use at least two batches to estimate uncertainty."))
    evaluations = DesignOptRsWrapper.Object[]
    function disk(samples)
        evaluation = new_object(:DesignEvaluation, sum(abs2, samples; dims=2) .- 1)
        push!(evaluations, evaluation)
        return evaluation
    end
    function fitted_area(box)
        # Scaling lengths by 1/r scales area by 1/r² for a farthest radius r > 1.
        radius2 = sum(max.(box.lower .^ 2, box.upper .^ 2))
        area = box.volume / max(1, radius2)
        @assert 0 <= area <= 2 + 1e-12  # The largest inscribed rectangle is a square.
        return area
    end

    fixed = (number_samples=40, maximum_exploration_iterations=6,
             maximum_consolidation_iterations=2, adaptive_growth=false, retain_history=false)
    cases = ((id="slow", options=(; fixed..., growth_rate=0.05)),
             (id="fast", reference_id="slow", options=(; fixed..., growth_rate=0.15)))
    domain = new_object(:DesignBox, [-1.0, -1.0], [1.0, 1.0])
    initial = nothing
    try
        initial = new_object(:DesignBox, [-0.3, -0.3], [0.3, 0.3])
        pairs = map(1:repeats) do seed
            runs = call(:run_box_batch, disk, initial, domain, cases; seed,
                retain_optimization_results=false)
            try
                slow, fast = runs
                @assert fast.result.metrics.evaluated_rows == slow.result.metrics.evaluated_rows
                fast_area = fitted_area(fast.result.solution_space)
                slow_area = fitted_area(slow.result.solution_space)
                println("Seed ", seed, ", areas (fast, slow): ", (fast_area, slow_area))
                (fast_area, slow_area)
            finally
                close_lesson_handles((runs, evaluations))
                empty!(evaluations)
            end
        end
        stats = call(:paired_difference_statistics, pairs)
        differences = [fast - slow for (fast, slow) in pairs]
        @assert isapprox(stats.mean, sum(differences) / repeats; atol=1e-12)
        println("Mean area difference: ", stats.mean, ", standard error: ", stats.standard_error)
        return (; pairs, stats)
    finally
        close_lesson_handles((evaluations, initial, domain))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    paired_batches()
end
