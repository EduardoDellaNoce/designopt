# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Does low uncertainty imply a small error on a withheld actuator measurement?
#
# A Gaussian process predicts a mean and a standard deviation at each query row.
# The model fits one independent process per output and selects its kernel and basis from the native defaults.
# `predict(...; latent=true)` returns the latent uncertainty: the uncertainty of the modeled function,
# without the fitted observation noise. `uncertainty_kind` names the kind that the prediction holds.
# The standard deviation describes the fitted model only. It does not bound every physical error.
#
# Include this file in Julia and inspect gaussian_process().absolute_error.
# Try gaussian_process(held_out=1) to withhold a corner of the calibration domain.
using DesignOptRsWrapper

"""
    gaussian_process(; held_out=5)

Fit seven calibration rows and predict the withheld row plus three new designs.
Return the predictions, uncertainties, fit diagnostics and absolute errors on the withheld row.
The Julia row number held_out must be in 1:8.
"""
function gaussian_process(; held_out::Int=5)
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
    training = setdiff(axes(samples, 1), held_out)
    queries = [samples[held_out:held_out, :]; 0.2 0.5; 0.5 0.5; 0.8 0.5]
    model = new_object("Surrogate", "gaussian-process")
    prediction = nothing
    try
        println("Before fitting, diagnostics: ", model.diagnostics)
        call_method(model, "fit", samples[training, :], measures[training, :])
        prediction = call_method(model, "predict", queries; latent=true)
        means = prediction.mean
        deviations = prediction.standard_deviation
        @assert model.diagnostics.accepted_rows == length(training)
        @assert size(means) == size(deviations) == (size(queries, 1), 2)
        @assert all(isfinite, means) && all(isfinite, deviations) && all(deviations .>= 0)
        result = (
            query=queries,
            mean=means,
            standard_deviation=deviations,
            absolute_error=abs.(means[1, :] .- measures[held_out, :]),
            uncertainty_kind=prediction.uncertainty_kind,
            length_scales=model.fitted_length_scales,
            fit_diagnostics=model.diagnostics,
        )
        println("Predicted displacement/current:\n", result.mean)
        println("Uncertainty convention: ", result.uncertainty_kind)
        println("Available standard deviations:\n", result.standard_deviation)
        println("Absolute errors for the first query (mm, A): ", result.absolute_error)
        println("Length scales (output rows, input columns):\n", result.length_scales)
        for (i, output) in enumerate(result.fit_diagnostics.outputs)
            println("Output ", i, ", covariance search = ", output.search_termination,
                ", kernel = ", output.selected_kernel)
        end
        # Next step: add measured rows with model.update, or predict with latent=false to include the noise.
        return result
    finally
        prediction === nothing || close(prediction)
        close(model)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    gaussian_process()
end
