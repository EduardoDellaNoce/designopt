# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# When should a cheap model defer to the reference model?
#
# The performance requirement is x² ≤ 1. The cheap model underestimates the signed deficit
# by 0.1. We send rows near its predicted limit to the reference model.
# Here the bias is known. In practice the error can vary, so validate the rule independently.
#
# Include this file in Julia and inspect multi_fidelity().deficits.
# Try multi_fidelity(band=0.01). How many bad designs now get a good label?
using DesignOptRsWrapper

"""
    multi_fidelity(; band=0.1)

Use a nonnegative uncertainty band around zero.
Return the evaluated deficits, number of reference rows and misclassified row indices.
"""
function multi_fidelity(; band::Float64=0.1)
    band >= 0 || throw(ArgumentError("The band must be nonnegative"))
    samples = reshape([0.3, 0.85, 0.98, 1.02, 1.04, 1.2], :, 1)
    reference(points) = points.^2 .- 1.0
    cheap(points) = points.^2 .- 1.1
    function uncertain(_, evaluation)
        try
            return vec(abs.(evaluation.performance_deficit) .<= band)
        finally
            # The callback receives its own handle to the low-fidelity result.
            close(evaluation)
        end
    end

    low = call("NativeEvaluator.prediction", cheap)
    high = evaluator = result = nothing
    try
        high = call("NativeEvaluator.prediction", reference)
        evaluator = call("NativeEvaluator.multi_fidelity", low, high, uncertain)
        result = call_method(evaluator, "evaluate", samples)
        deficits = vec(result.performance_deficit)
        diagnostics = evaluator.diagnostics

        # Use the known formula on every row only for this independent check.
        exact = vec(reference(samples))
        approximate = vec(cheap(samples))
        selected = abs.(approximate) .<= band
        @assert diagnostics.completed && diagnostics.high_rows == count(selected)
        @assert deficits ≈ ifelse.(selected, exact, approximate)
        errors = findall((deficits .<= 0) .!= (exact .<= 0))
        println("Reference rows in the evaluator = ", diagnostics.high_rows, " of ", length(exact))
        println("Misclassified rows = ", length(errors))
        isempty(errors) || println("Misclassified designs = ", samples[errors, :])
        return (deficits=deficits, reference_rows=diagnostics.high_rows, errors=errors)
    finally
        result === nothing || close(result)
        evaluator === nothing || close(evaluator)
        high === nothing || close(high)
        close(low)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    multi_fidelity()
end
