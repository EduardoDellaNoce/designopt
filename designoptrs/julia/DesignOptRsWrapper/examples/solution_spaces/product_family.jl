# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# When does sharing one component cost less than building two?
#
# Each product has an allowed interval and a target at its midpoint, 0.5 or 1.0.
# Each distinct part costs a fixed charge. Each product pays a squared target error.
# Separate parts can hit both targets. A shared part must lie in [0.5, 1.0].
# Its least total squared error is 2 × 0.25² at their average, 0.75.
#
# Include this file and compare product_family(0.2) with product_family(0.05).
# Which assignment wins when the fixed charge falls below 0.125?
using DesignOptRsWrapper
isdefined(@__MODULE__, :close_lesson_handles) || include("../_native_handles.jl")

"""
    product_family(charge::Real=0.2)

Optimize two product intervals with a finite nonnegative charge per distinct part.
Return zero-based group labels, the value per product, cost and termination reason.
"""
function product_family(charge::Real=0.2)
    isfinite(charge) && charge >= 0 || throw(ArgumentError("Use a finite nonnegative charge."))
    targets = [0.5, 1.0]
    function cost(parts, assignment)
        try
            # The solver packs one value per group. Julia indexing starts at one.
            values = parts[assignment.groups .+ 1]
            return charge * assignment.number_of_groups + sum(abs2, values - targets)
        finally
            close(assignment)
        end
    end

    first_box = new_object(:DesignBox, [0.0], [1.0])
    second_box = result = nothing
    try
        second_box = new_object(:DesignBox, [0.5], [1.5])
        result = call(:optimize_product_family, cost; boxes=(first_box, second_box))
        @assert result.traversal_complete
        best = result.best
        @assert best !== nothing && best.outcome == "feasible"
        groups = best.assignment.groups
        values = best.design[groups .+ 1]
        @assert 0 <= values[1] <= 1 && 0.5 <= values[2] <= 1.5
        @assert best.cost ≈ min(2 * charge, charge + 0.125)
        @assert best.cost ≈ charge * length(unique(groups)) + sum(abs2, values - targets)
        println("Groups: ", groups, ", values: ", values, ", cost: ", best.cost)
        println("Stop: ", result.termination, ", assignments checked: ", result.processed_assignments)
        return (; groups, values, best.cost, result.termination)
    finally
        close_lesson_handles((result, second_box, first_box))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    product_family()
end
