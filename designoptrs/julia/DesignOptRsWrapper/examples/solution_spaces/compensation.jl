# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Can a late decision recover a valid design?
#
# An A-space choice a is fixed first. A B-space choice b may compensate it.
# The requirement |a + b| ≤ 0.1 permits b in [-a - 0.1, -a + 0.1].
# A valid witness proves that compensation exists. A search miss alone proves nothing.
# Here the interval intersection also tells us when compensation is impossible.
#
# Include this file and compare compensation() with compensation(0.3).
# Which A-space choices lose their B-space witnesses when the bounds shrink?
using DesignOptRsWrapper
isdefined(@__MODULE__, :close_lesson_handles) || include("../_native_handles.jl")

"""
    compensation(limit::Real=1.0)

Search the B-space interval [-limit, limit] for each A-space row, with a finite positive limit.
Return the observed choices, checked deficits, exact existence flags and search outcomes.
"""
function compensation(limit::Real=1.0)
    isfinite(limit) && limit > 0 || throw(ArgumentError("Use a finite positive limit."))
    evaluations = DesignOptRsWrapper.Object[]
    function full_design(samples)
        deficit = abs.(samples[:, 1:1] .+ samples[:, 2:2]) .- 0.1
        evaluation = new_object(:DesignEvaluation, deficit)
        push!(evaluations, evaluation)
        return evaluation
    end

    base = call("NativeEvaluator.leaf", full_design)
    evaluator = result = nothing
    try
        # The mask fixes the first coordinate. Supply bounds only for the second.
        evaluator = call("NativeEvaluator.compensation", base, [true, false], [-limit], [limit];
            options=(retention=(designs=true,),))
        choices = [-0.5, 0.0, 0.5]
        result = call_method(evaluator, :evaluate, reshape(choices, :, 1))
        diagnostics = evaluator.diagnostics
        @assert diagnostics.completed
        deficits = vec(result.performance_deficit)
        return map(eachindex(choices)) do i
            a = choices[i]
            sample = diagnostics.samples[i]
            @assert sample.status == "complete"
            b = only(sample.b_space_selected)
            @assert -limit <= b <= limit
            @assert deficits[i] ≈ abs(a + b) - 0.1
            exists = max(-limit, -a - 0.1) <= min(limit, -a + 0.1)
            valid = deficits[i] <= 0
            @assert !valid || exists
            println("a = ", a, ", b = ", b, ", valid: ", valid,
                ", exact existence: ", exists, ", stop: ", sample.termination)
            (; a, b, deficit=deficits[i], valid, exists, sample.termination)
        end
    finally
        close_lesson_handles((result, evaluator, base, evaluations))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    compensation()
end
