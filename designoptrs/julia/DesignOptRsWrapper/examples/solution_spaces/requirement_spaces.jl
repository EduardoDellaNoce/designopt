# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Which designs count toward purity and which help define a region?
#
# A row is good if x ≤ 0 and physically feasible if y ≤ 0.
# It is valid if it meets both requirements. Each rule defines two separate labels.
# Acceptable rows count toward purity. Useful rows support the retained geometry.
# Omega3 accepts physically infeasible rows even if they are bad. It labels them as not useful.
#
# Include this file and call requirement_spaces(). Then change the performance limit
# to 0.8 with requirement_spaces(0.8). Which labels change?
using DesignOptRsWrapper
isdefined(@__MODULE__, :close_lesson_handles) || include("../_native_handles.jl")

"""
    requirement_spaces(limit::Real=0.0)

Compare four rules on one fixed batch with a finite performance upper limit.
Return each rule's acceptance and usefulness masks and sampled purity.
"""
function requirement_spaces(limit::Real=0.0)
    isfinite(limit) || throw(ArgumentError("Use a finite performance upper limit."))
    # A controlled batch exposes all four combinations at the default limit.
    points = [-0.75 -0.75; -0.75 0.75; 0.75 -0.75; 0.75 0.75]
    function sampler(box, count, seed)
        # This fixed batch does not use the random seed.
        try
            @assert count == size(points, 1) && all(box.contains(points))
            return points
        finally
            close(box)
        end
    end
    evaluations = DesignOptRsWrapper.Object[]
    function requirements(samples)
        evaluation = new_object(:DesignEvaluation, samples[:, 1:1] .- limit, samples[:, 2:2])
        push!(evaluations, evaluation)
        return evaluation
    end

    good = points[:, 1] .<= limit
    feasible = points[:, 2] .<= 0
    all_rows = trues(size(points, 1))
    rules = (("Omega0", good, all_rows), ("Omega1", good .& feasible, all_rows),
             ("Omega2", good, feasible), ("Omega3", good .| .!feasible, feasible))
    domain = new_object(:DesignBox, [-1.0, -1.0], [1.0, 1.0])
    try
        return map(rules) do (rule, acceptable, useful)
            options = (requirement_space=rule, number_samples=size(points, 1), save_labels=true,
                       maximum_exploration_iterations=1, maximum_consolidation_iterations=0)
            result = call(:optimize_box, requirements, domain, domain; options, sampler)
            try
                step = only(result.iterations)
                labels = step.labels
                @assert labels.is_acceptable == acceptable && labels.is_useful == useful
                @assert step.purity == count(acceptable) / length(acceptable)
                println(rule, " acceptable: ", acceptable, ", useful: ", useful,
                    ", sampled purity: ", step.purity)
                (; rule, acceptable, useful, step.purity)
            finally
                close_lesson_handles(result)
            end
        end
    finally
        close_lesson_handles((evaluations, domain))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    requirement_spaces()
end
