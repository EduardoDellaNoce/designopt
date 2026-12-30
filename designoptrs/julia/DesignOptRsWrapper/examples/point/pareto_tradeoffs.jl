# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Which designs survive when two objectives compete?
#
# Minimize squared distances to zero and to a second target. A design dominates another
# if it is at least as good in both objectives and strictly better in one.
# Between the two targets, each step toward one moves away from the other.
# After including the file, try pareto_tradeoffs(0.6). Which designs now lose on both objectives?
using DesignOptRsWrapper

"""
    pareto_tradeoffs(target=1.0)

Check the nondominated archive for a second target in (0, 1]. Return the native search record.
An invalid target raises ArgumentError.
"""
function pareto_tradeoffs(target::Real=1.0)
    0 < target <= 1 || throw(ArgumentError("The target must be in (0, 1]."))
    costs(x) = [x[1]^2, (x[1] - target)^2]
    dominates(a, b) = all(a .<= b) && any(a .< b)
    bounds = new_object("DesignBox", [0.0], [1.0])
    try
        result = call("pareto_search", costs, bounds; options=(population_size=6, max_iterations=3), seed=2)
        designs = result.pareto_designs
        objectives = result.pareto_objectives
        println("Status ", result.status, ", success ", result.success, ", feasible ", result.feasible)
        @assert result.feasible && size(designs, 1) > 0
        @assert size(objectives) == (size(designs, 1), 2)
        # Each archive row pairs one design with its own objectives.
        for (x, values) in zip(eachrow(designs), eachrow(objectives))
            @assert 0 <= x[1] <= 1 && costs(x) ≈ values
            @assert !any(other -> dominates(other, values), eachrow(objectives))
        end
        # This checks only the archive. Unsampled points can still improve it.
        println("Archived designs ", size(designs, 1), ", range ", extrema(designs))
        for j in 1:2
            i = argmin(objectives[:, j])
            println("Lowest sampled cost ", j, " at ", designs[i, 1], " with costs ", objectives[i, :])
        end
        return result
    finally
        close(bounds)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    pareto_tradeoffs()
end
