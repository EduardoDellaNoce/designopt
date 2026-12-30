# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Where is the closest design to (1, 1) when the sum of its coordinates cannot exceed one?
#
# The unconstrained minimum violates the sum limit. The nearest point lies on the boundary.
# Symmetry splits the available sum equally. This gives a check independent of the solver.
# After including this file, try constrained_design(1.5). How far does the minimum move?
using DesignOptRsWrapper
isdefined(@__MODULE__, :close_lesson_handles) || include("../_native_handles.jl")

"""
    constrained_design(limit=1.0)

Minimize squared distance with a sum limit in [1, 2). Return the point, residual and solver evidence.
An invalid limit raises ArgumentError.
"""
function constrained_design(limit::Real=1.0)
    1 <= limit < 2 || throw(ArgumentError("The sum limit must be in [1, 2)."))
    objective(x) = sum(abs2, x .- 1.0)
    bounds = new_object("DesignBox", [0.0, 0.0], [2.0, 2.0])
    result = nothing
    try
        # The matrix has one row per inequality. Each row times x must be at most its right-hand side.
        rows = (inequality_matrix=[1.0 1.0], inequality_rhs=[Float64(limit)])
        # Sequential quadratic programming (SQP) solves a local model at each step.
        result = call("solve", objective, [0.2, 0.2], bounds; solver="sqp", linear_constraints=rows)
        println("Status ", result.status, ", success ", result.success, ", feasible ", result.feasible)
        @assert result.success && result.feasible
        residual = sum(result.point) - limit
        expected = [limit / 2, limit / 2]
        println("Design ", result.point, ", reference ", expected, ", sum residual ", residual)
        @assert abs(residual) <= 1e-6
        @assert isapprox(result.point, expected; atol=1e-6)
        @assert result.objective_value ≈ objective(result.point)
        return (point=result.point, residual=residual, status=result.status, counts=result.counts)
    finally
        # The solver history also owns native constraint records. Only Julia data escape this scope.
        close_lesson_handles(result)
        close(bounds)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    constrained_design()
end
