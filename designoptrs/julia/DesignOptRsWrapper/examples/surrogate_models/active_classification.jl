# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Which designs does a classifier ask to measure next?
#
# The exact performance limit x² + y² ≤ 1 defines a disk. We initially give the classifier
# only the labels of a few designs. Each round proposes designs near its current boundary.
# Small absolute decision values indicate uncertainty about the class. They are not probabilities.
# A low error on a separate grid cannot certify every point inside the predicted region.
#
# Include this file in Julia and inspect active_classification().history[1].
# Try active_classification(rounds=10). Does the grid error decrease?
using DesignOptRsWrapper

"""
    active_classification(; rounds=4)

Run a positive number of learning rounds. Return the new measurements, history and grid errors.
"""
function active_classification(; rounds::Int=4)
    rounds > 0 || throw(ArgumentError("Use at least one learning round"))
    measure(points) = sum(abs2, points; dims=2)
    initial = [0.0 0.0; 0.6 0.0; -0.6 0.0; 0.0 0.6; 0.0 -0.6;
               1.0 1.0; 1.0 -1.0; -1.0 1.0; -1.0 -1.0]
    bounds = new_object("DesignBox", [-1.5, -1.5], [1.5, 1.5])
    limits = classifier = training = nothing
    try
        limits = new_object("ResponseLimits", [-Inf], [1.0])
        classifier = new_object("Classifier", "svm")  # support vector machine
        training = call("train_classifier_active", classifier, measure, bounds, limits;
            initial_designs=initial, initial_measures=measure(initial), seed=4,
            options=(iterations=rounds, candidate_count=128, retain_history=true))
        println("Stop reason = ", training.stop_reason, ", new evaluations = ", training.evaluated_rows)
        training.model === nothing && error("Training returned no fitted model")
        @assert training.evaluated_rows == size(training.design_samples, 1) - size(initial, 1)
        @assert training.labels == vec(measure(training.design_samples) .<= 1.0)
        for step in training.history
            println("Round ", step.iteration, ", proposed rows = ", step.evaluated_designs,
                ", decisions before update = ", step.decision_before_update)
        end

        axis = range(-1.45, 1.45; length=30)
        grid = hcat(repeat(axis, inner=length(axis)), repeat(axis, outer=length(axis)))
        prediction = call_method(training.model, "classify", grid)
        correct = vec(measure(grid) .<= 1.0)
        errors = findall(prediction.labels .!= correct)
        println("Incorrect grid labels = ", length(errors), " of ", length(correct))
        return (designs=training.design_samples, history=training.history,
            grid=grid, labels=prediction.labels, errors=errors)
    finally
        if training !== nothing
            training.model === nothing || close(training.model)
            close(training.predicate)
        end
        classifier === nothing || close(classifier)
        limits === nothing || close(limits)
        close(bounds)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    active_classification()
end
