# Inspect projected limited-memory BFGS termination, callback arguments, and retained history.
using DesignOptRsWrapper

"""
    rosenbrock_objective(point::AbstractVector{<:Real})::Float64

Return the two-dimensional Rosenbrock objective at a finite real point.
Its global minimum is zero at [1, 1]. The curved valley exercises the native line search.
This function defines the example's objective. The optimizer remains entirely native.
"""
function rosenbrock_objective(point::AbstractVector{<:Real})::Float64
    x, y = point
    return (1.0 - x)^2 + 100.0 * (y - x^2)^2
end

"""
    rosenbrock_gradient(point::AbstractVector{<:Real})::Vector{Float64}

Return both analytic derivatives of the two-dimensional finite Rosenbrock objective.
Supplying derivatives avoids native finite-difference probes and changes evaluation counts.
Omit this callback interactively to compare the native bounded finite-difference path.
"""
function rosenbrock_gradient(point::AbstractVector{<:Real})::Vector{Float64}
    x, y = point
    return [-2.0 * (1.0 - x) - 400.0 * x * (y - x^2), 200.0 * (y - x^2)]
end

"""
    show_bfgs_progress(record::NamedTuple)::Bool

Print the first and every tenth copied native iteration record. Return false to continue.
Return true instead to request native user termination. That result does not certify convergence.
"""
function show_bfgs_progress(record::NamedTuple)::Bool
    if record.iteration == 1 || record.iteration % 10 == 0
        println("Iteration ", record.iteration, ": objective=", record.objective_value,
            ", projected gradient=", record.projected_gradient_norm)
    end
    return false
end

"""
    lbfgs_rosenbrock()

Minimize Rosenbrock within finite two-dimensional PointBounds using native limited-memory BFGS.
Return the complete native result, including status, stationarity, counts, timing, and retained history.
The method seeks local first-order box stationarity. It does not certify global optimality.
Retaining history costs memory and copies; it supports inspection of line-search and curvature decisions.
"""
function lbfgs_rosenbrock()
    bounds = new_object("PointBounds", [-2.0, -1.0], [2.0, 3.0])
    try
        options = (max_iterations=400, gradient_tolerance=1.0e-8, retain_history=true)
        result = call("limited_memory_bfgs", rosenbrock_objective, [-1.2, 1.0], bounds;
            options=options, gradient=rosenbrock_gradient, progress=show_bfgs_progress)
        println("Termination: ", result.status, " / ", result.solver_status)
        println("Success: ", result.success, "; box feasible: ", result.feasible)
        println("Message: ", result.message)
        println("Point: ", result.point, "; objective: ", result.objective_value)
        println("Native evaluation counts: ", result.counts)
        println("Elapsed native seconds: ", result.elapsed_seconds)
        println("Retained iteration records: ", length(result.history))
        return result
    finally
        close(bounds)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    lbfgs_rosenbrock()
end
