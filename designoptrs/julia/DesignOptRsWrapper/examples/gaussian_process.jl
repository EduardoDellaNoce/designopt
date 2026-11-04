# Fit a native two-output Gaussian process to a small actuator calibration table.
using DesignOptRsWrapper

"""
    gaussian_process_calibration()

Fit a native Gaussian process to eight finite normalized load/temperature rows and two measured outputs.
Predict three finite query rows. Return copied means, uncertainty, fitted scales, and fit diagnostics.
Rows are samples. Columns are features or outputs. Native defaults keep their full search policy.
The example preserves missing uncertainty as nothing and reports the native uncertainty convention.
Gaussian predictive uncertainty depends on the fitted model assumptions. It does not bound every physical error.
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
        # Interactive path: add measured rows with model.update and compare response versus latent uncertainty.
        return result
    finally
        prediction === nothing || close(prediction)
        close(model)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    gaussian_process_calibration()
end
