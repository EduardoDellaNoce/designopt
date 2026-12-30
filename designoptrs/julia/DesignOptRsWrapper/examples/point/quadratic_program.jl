# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# What does tightening a resource limit cost at the optimum?
#
# The native objective is x'Qx + c'x. There is no factor of one half.
# Here the unconstrained minimum (2, 1) exceeds the available sum.
# On the active boundary, stationarity gives 2x₁ - 4 = 4x₂ - 4 = -λ.
# Thus x₁ = 2x₂, and the sum limit fixes both coordinates.
# After including this file, try quadratic_program(2.25). How does the multiplier change?
using DesignOptRsWrapper
isdefined(@__MODULE__, :close_lesson_handles) || include("../_native_handles.jl")

"""
    quadratic_program(limit=1.5)

Solve a convex quadratic program. Return the point, objective, multiplier and numerical evidence.
A sum limit outside [1, 3) raises ArgumentError.
"""
function quadratic_program(limit::Real=1.5)
    1 <= limit < 3 || throw(ArgumentError("The sum limit must be in [1, 3)."))
    Q = [1.0 0.0; 0.0 2.0]
    c = [-4.0, -4.0]
    rows = (inequality_matrix=[1.0 1.0], inequality_rhs=[Float64(limit)])
    program = new_object("QuadraticProgram", Q, c, [0.0, 0.0], [3.0, 3.0]; constraints=rows)
    result = nothing
    try
        result = call("solve_quadratic_program", program, [0.0, 0.0]; method="active-set")
        println("Status ", result.status, ", success ", result.success, ", feasible ", result.feasible)
        @assert result.success && result.feasible
        x = result.point
        multiplier = only(result.inequality_multipliers)
        # Both coordinates are strictly inside the box. Only the sum constraint contributes.
        @assert isapprox(x, [2 * limit / 3, limit / 3]; atol=1e-8)
        @assert multiplier >= 0
        @assert maximum(abs, (2 * Q * x + c) .+ multiplier) <= 1e-8
        @assert result.objective_value ≈ x' * Q * x + c' * x
        println("Design ", x, ", objective ", result.objective_value,
            ", local cost per unit of tightening ", multiplier)
        return (point=x, objective=result.objective_value, multiplier=multiplier, evidence=result.evidence)
    finally
        close_lesson_handles(result)
        close(program)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    quadratic_program()
end
