# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# How can a genetic algorithm combine a part count and a continuous setting?
#
# The target is (1.7, 0.3). The first coordinate counts parts, so the nearest allowed count is two.
# Each count permits the setting 0.3. Enumerating all four counts gives the exact minimum.
# After including this file, compare integer_population(2) with integer_population(12).
# More generations cost evaluations and do not guarantee the minimum.
using DesignOptRsWrapper
isdefined(@__MODULE__, :close_lesson_handles) || include("../_native_handles.jl")

"""
    integer_population(generations=6)

Run a positive number of generations at most. Return the best point, optimality gap and counts.
A nonpositive limit raises ArgumentError.
"""
function integer_population(generations::Int=6)
    generations > 0 || throw(ArgumentError("The generation limit must be positive."))
    function cost(x)
        @assert isinteger(x[1]) && 0 <= x[1] <= 3 && 0 <= x[2] <= 1
        return (x[1] - 1.7)^2 + (x[2] - 0.3)^2
    end
    bounds = new_object("DesignBox", [0.0, 0.0], [3.0, 1.0])
    result = nothing
    try
        # Native indices start at zero. IndexArray preserves the integer type across the interface.
        integers = IndexArray([0])
        options = (population=(population_size=12, max_iterations=generations),)
        result = call("optimize_population_domain", "genetic-algorithm", cost, bounds;
            integer_variables=integers, options=options, seed=5)
        println("Status ", result.status, ", success ", result.success, ", feasible ", result.feasible)
        # An iteration limit can leave a feasible candidate even when the solver reports no success.
        @assert result.feasible && result.objective_value ≈ cost(result.point)
        exact = minimum(cost([n, 0.3]) for n in 0:3)
        gap = result.objective_value - exact
        @assert gap >= -1e-12
        println("Design ", result.point, ", cost above minimum ", gap,
            ", objective evaluations ", result.counts.objective)
        return (point=result.point, gap=gap, counts=result.counts, status=result.status)
    finally
        close_lesson_handles(result)
        close(bounds)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    integer_population()
end
