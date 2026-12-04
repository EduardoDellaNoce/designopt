# Fit a two-output Gaussian process to a small actuator calibration table, and predict with uncertainty.
#
# A Gaussian process predicts a mean and a standard deviation at each query row.
# The model fits one independent process per output and selects its kernel and basis from the native defaults.
# `predict(...; latent=true)` returns the latent uncertainty: the uncertainty of the modeled function,
# without the fitted observation noise. `uncertainty_kind` names the kind that the prediction holds.
# The standard deviation describes the fitted model only. It does not bound every physical error.
#
# Output: the predicted means (one row per query, one column per output), the standard deviations,
# the fitted length scales (one row per output, one column per input), and the fit diagnostics.
#
# Run it: julia --project=designoptrs/julia/DesignOptRsWrapper designoptrs/julia/DesignOptRsWrapper/examples/gaussian_process.jl
# Or include this file in the Julia REPL and call `result = gaussian_process_calibration()`.
using DesignOptRsWrapper

"""
    gaussian_process_calibration()

Fit the model to eight rows (normalized load and temperature) with two outputs, and predict three query rows.
Return a `NamedTuple` with `query`, `mean`, `standard_deviation` (`nothing` for a model without uncertainty),
`uncertainty_kind`, `length_scales`, and `fit_diagnostics`.
"""
function gaussian_process_calibration()
    # Columns: normalized load, normalized temperature.
    samples = [
        0.0 0.0
        0.0 1.0
        0.3 0.2
        0.3 0.8
        0.7 0.2
        0.7 0.8
        1.0 0.0
        1.0 1.0
    ]
    # Columns: displacement in millimeters, current in amperes.
    measures = [
        0.02 0.10
        0.07 0.14
        0.34 0.28
        0.39 0.33
        0.83 0.61
        0.91 0.69
        1.22 0.95
        1.38 1.08
    ]
    queries = [0.2 0.5; 0.5 0.5; 0.8 0.5]
    model = new_object("Surrogate", "gaussian-process")
    prediction = nothing
    try
        println("Before fitting, diagnostics: ", model.diagnostics)
        call_method(model, "fit", samples, measures)
        prediction = call_method(model, "predict", queries; latent=true)
        result = (
            query=queries,
            mean=prediction.mean,
            standard_deviation=prediction.standard_deviation,
            uncertainty_kind=prediction.uncertainty_kind,
            length_scales=model.fitted_length_scales,
            fit_diagnostics=model.diagnostics,
        )
        println("Predicted displacement/current:\n", result.mean)
        println("Uncertainty convention: ", result.uncertainty_kind)
        println("Available standard deviations:\n", result.standard_deviation)
        println("Length scales (output rows, input columns):\n", result.length_scales)
        println("Native fit diagnostics: ", result.fit_diagnostics)
        # Next step: add measured rows with model.update, or predict with latent=false to include the noise.
        return result
    finally
        prediction === nothing || close(prediction)
        close(model)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    gaussian_process_calibration()
end
