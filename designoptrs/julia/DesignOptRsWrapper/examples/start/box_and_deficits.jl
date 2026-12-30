# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Can a good design be physically infeasible?
#
# A deficit is a signed requirement value. A nonpositive value meets the requirement.
# A good design meets both performance requirements. A valid design must also meet the physical limit.
#
# The box fixes the second coordinate at 0.5, so its volume is 0 and every sample has 0.5 there.
# The two extra rows separate the effects of the performance and physical limits.
#
# Include this file in Julia and inspect box_and_deficits().valid.
# Try box_and_deficits(minimum_x=-0.75). Which of the last two labels changes?
using DesignOptRsWrapper

"""
    box_and_deficits(; minimum_x=0.0)

Sample 24 designs and append two reference designs. The physical limit is x ≥ minimum_x.
Return the samples, performance deficits, scores and labels as Julia arrays.
"""
function box_and_deficits(; minimum_x::Float64=0.0)
    box = new_object("DesignBox", [-2.0, 0.5], [2.0, 0.5])
    evaluation = nothing
    try
        sampled = call("sample_box", box, 24; seed=17)
        samples = [sampled; -0.5 0.5; 1.5 0.5]
        x = samples[:, 1]
        # Requirement 1: x1^2 <= 1. Requirement 2: x1 <= 0.75. Good rows have x1 in [-1, 0.75].
        deficits = hcat(x.^2 .- 1.0, x .- 0.75)
        physical = reshape(minimum_x .- x, :, 1)
        evaluation = new_object("DesignEvaluation", deficits, physical)
        good, score = call("score_deficits", evaluation.performance_deficit)
        physically_feasible = vec(evaluation.physical_feasibility_deficit .<= 0)
        valid = good .& physically_feasible
        @assert all(samples[:, 2] .== 0.5) && box.volume == 0
        @assert good == (-1.0 .<= x .<= 0.75)
        @assert valid == (max(-1.0, minimum_x) .<= x .<= 0.75)
        println("Box dimension: ", box.dimension)
        println("Box volume (one fixed coordinate): ", box.volume)
        println("Sample matrix shape (rows, coordinates): ", size(samples))
        println("Fixed coordinates: ", unique(samples[:, 2]))
        println("Good / valid counts: ", count(good), " / ", count(valid))
        for i in length(x)-1:length(x)
            println("x = ", x[i], ", good = ", good[i], ", physically feasible = ",
                physically_feasible[i], ", valid = ", valid[i])
        end
        println("Signed scores: ", score)
        # The returned arrays are Julia copies, so they stay valid after the handles close.
        return (; samples, deficits, good, score, physically_feasible, valid)
    finally
        evaluation === nothing || close(evaluation)
        close(box)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    box_and_deficits()
end
