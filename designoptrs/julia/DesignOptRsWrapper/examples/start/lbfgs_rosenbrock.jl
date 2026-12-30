# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Does a feasible point mean the solver converged?
# Use projected limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) optimization.
#
# The example passes an analytic gradient and a progress callback, and keeps the iteration history.
# Rosenbrock has a curved valley with its minimum 0 at (1, 1); it tests the line search.
# Convergence means first-order stationarity in the box. It is a local result, not a proven global minimum.
#
# Output: the progress lines, then `status` and `solver_status`, `success`, `feasible`, the message,
# the point, the objective value, the evaluation counts, the native time in seconds, and the history length.
#
# Include this file in Julia and inspect lbfgs_rosenbrock().full.history.
# Try lbfgs_rosenbrock(analytic=false) to compare finite-difference evaluation counts.
using DesignOptRsWrapper

"""
    rosenbrock_objective(point::AbstractVector{<:Real})::Float64

Return the two-dimensional Rosenbrock function at a finite point.
"""
function rosenbrock_objective(point::AbstractVector{<:Real})::Float64
    x, y = point
    return (1.0 - x)^2 + 100.0 * (y - x^2)^2
end

"""
    rosenbrock_gradient(point::AbstractVector{<:Real})::Vector{Float64}

Return the analytic gradient of the Rosenbrock function.
Without it, the optimizer estimates the gradient with extra objective evaluations.
"""
function rosenbrock_gradient(point::AbstractVector{<:Real})::Vector{Float64}
    x, y = point
    return [-2.0 * (1.0 - x) - 400.0 * x * (y - x^2), 200.0 * (y - x^2)]
end

"""
    show_bfgs_progress(record::NamedTuple)::Bool

Print the first and every tenth iteration record, and return false to continue.
A true return stops the run with status `"stopped"`, which is not convergence.
"""
function show_bfgs_progress(record::NamedTuple)::Bool
    if record.iteration == 1 || record.iteration % 10 == 0
        println("Iteration ", record.iteration, ": objective=", record.objective_value,
            ", projected gradient=", record.projected_gradient_norm)
    end
    return false
end

"""
    lbfgs_rosenbrock(; analytic=true)

Minimize the Rosenbrock function from (-1.2, 1) in the box [-2, 2] x [-1, 3].
Return the full and deliberately stopped runs. Set analytic=false to estimate the gradient.
`retain_history=true` keeps every iteration record for inspection, at the cost of memory and copies.
"""
function lbfgs_rosenbrock(; analytic::Bool=true)
    bounds = new_object("PointBounds", [-2.0, -1.0], [2.0, 3.0])
    try
        gradient = analytic ? rosenbrock_gradient : nothing
        options = (max_iterations=400, gradient_tolerance=1.0e-8, retain_history=true)
        result = call("limited_memory_bfgs", rosenbrock_objective, [-1.2, 1.0], bounds;
            options=options, gradient=gradient, progress=show_bfgs_progress)
        println("Termination: ", result.status, " / ", result.solver_status)
        println("Success: ", result.success, "; box feasible: ", result.feasible)
        println("Message: ", result.message)
        println("Point: ", result.point, "; objective: ", result.objective_value)
        println("Native evaluation counts: ", result.counts)
        println("Elapsed native seconds: ", result.elapsed_seconds)
        println("Retained iteration records: ", length(result.history))
        @assert result.success && result.feasible && result.status == "converged"
        @assert rosenbrock_objective(result.point) ≈ result.objective_value
        @assert isapprox(result.point, [1.0, 1.0]; atol=1e-4)

        stopped = call("limited_memory_bfgs", rosenbrock_objective, [-1.2, 1.0], bounds;
            options=options, gradient=gradient, progress=record -> record.iteration >= 2)
        println("After a callback stop, status = ", stopped.status, ", feasible = ", stopped.feasible)
        @assert stopped.status == "stopped" && !stopped.success && stopped.feasible
        return (full=result, stopped=stopped)
    finally
        close(bounds)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    lbfgs_rosenbrock()
end
