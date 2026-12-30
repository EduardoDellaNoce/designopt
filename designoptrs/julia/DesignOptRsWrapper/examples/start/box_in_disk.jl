# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Do good samples prove that a box fits in the unit disk?
#
# The search grows a box, evaluates sample rows and trims faces to exclude bad rows.
# A second sample estimates the good fraction, called purity. It can miss bad corners.
# For this disk the exact check is simple. Each coordinate contributes its square,
# so the farthest corner uses the endpoint of greater magnitude on each axis.
#
# Include this file and compare box_in_disk(30) with box_in_disk(200).
# Check both the work and the corner result. More samples need not give a larger box.
using DesignOptRsWrapper
isdefined(@__MODULE__, :close_lesson_handles) || include("../_native_handles.jl")

"""
    box_in_disk(sample_count::Int=100)

Search with a positive number of samples per iteration.
Return the bounds, termination reason, evaluation count, estimated purity and corner check.
"""
function box_in_disk(sample_count::Int=100)
    # A model returns one signed deficit per row. Zero belongs to the disk.
    evaluations = DesignOptRsWrapper.Object[]
    function disk(samples)
        deficit = sum(abs2, samples; dims=2) .- 1
        evaluation = new_object(:DesignEvaluation, deficit)
        push!(evaluations, evaluation)
        return evaluation
    end

    domain = new_object(:DesignBox, [-1.2, -1.2], [1.2, 1.2])
    initial = result = nothing
    try
        initial = new_object(:DesignBox, [-0.1, -0.1], [0.1, 0.1])
        options = (number_samples=sample_count, retain_history=true)
        result = call(:optimize_box, disk, initial, domain; options, seed=7)
        box = result.candidate_box
        lower, upper = box.lower, box.upper
        @assert all(domain.contains(vcat(lower', upper')))
        @assert result.evaluated_rows == sum(e.n_samples for e in evaluations)

        # A separate seed keeps the validation rows independent of the search.
        points = call(:sample_box, box, 10_000; seed=912)
        purity = count(sum(abs2, points; dims=2) .<= 1) / size(points, 1)
        radius2 = sum(max.(lower .^ 2, upper .^ 2))
        corners = [x^2 + y^2 for x in (lower[1], upper[1]), y in (lower[2], upper[2])]
        @assert radius2 ≈ maximum(corners)
        fits = radius2 <= 1

        # Inspect the first cut. Early batches can lie entirely inside the disk.
        cut = findfirst(step -> step.interval_size_before_trim != step.interval_size_after_trim,
            result.iterations)
        if cut !== nothing
            step = result.iterations[cut]
            println("Step ", step.iteration, ", interval widths before and after trimming: ",
                step.interval_size_before_trim, " → ", step.interval_size_after_trim)
        end
        println("Stop: ", result.termination_reason, ", evaluated rows: ", result.evaluated_rows)
        println("Box: ", lower, " to ", upper, ", estimated purity: ", purity)
        println("Largest squared radius: ", radius2, ", entire box fits: ", fits)
        return (; lower, upper, result.termination_reason, result.evaluated_rows, purity, radius2, fits)
    finally
        close_lesson_handles((result, evaluations, initial, domain))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    box_in_disk()
end
