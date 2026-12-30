# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# How much does the next evaluation improve the best observed value?
#
# Pretend that measuring (x - 0.3)² is expensive. A Gaussian process estimates the response
# and uncertainty from the observations. Acquisition scores rank trial points before measurement.
# Even a promising point can fail to improve the best observation.
# After including this file, compare bayesian_search(1) with bayesian_search(5).
using DesignOptRsWrapper
isdefined(@__MODULE__, :close_lesson_handles) || include("../_native_handles.jl")

"""
    bayesian_search(steps=3)

Start with four evaluations. Allow up to steps additional iterations.
Return the observed designs, values, best row and status. Nonpositive limits raise ArgumentError.
"""
function bayesian_search(steps::Int=3)
    steps > 0 || throw(ArgumentError("The iteration limit must be positive."))
    cost(x) = (x[1] - 0.3)^2
    bounds = new_object("DesignBox", [0.0], [1.0])
    result = nothing
    try
        options = (initial_evaluations=4, max_iterations=steps, trial_batch_size=3)
        result = call("bayesian_optimization", cost, bounds; options=options, seed=2)
        println("Status ", result.status, ", success ", result.success, ", feasible ", result.feasible)
        for step in result.history
            gain = step.previous_best_value - step.objective_value
            println("Step ", step.iteration, ", predicted improvements ", step.predicted_improvement,
                ", measured gain ", gain)
        end
        points = result.evaluated_points
        values = result.evaluated_objectives
        @assert result.feasible && result.counts.objective == length(values) == size(points, 1)
        @assert values ≈ cost.(eachrow(points))
        # The native index starts at zero. Julia matrix rows start at one.
        row = Int(result.selected_observation_index) + 1
        @assert result.objective_value == values[row] == minimum(values)
        @assert result.point == points[row, :]
        println("Best observed design ", result.point, " after ", length(values),
            " evaluations. Gap to the exact minimum of zero ", values[row])
        return (points=points, values=values, best_row=row, status=result.status)
    finally
        # Both the final record and the iteration history contain fitted models.
        close_lesson_handles(result)
        close(bounds)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    bayesian_search()
end
