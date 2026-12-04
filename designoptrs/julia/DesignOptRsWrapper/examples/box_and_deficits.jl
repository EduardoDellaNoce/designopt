# Sample a design box with a fixed coordinate, and label the samples with two requirements.
#
# A deficit is a signed requirement value: a row meets the requirement when its deficit is nonpositive.
# A row is good when it meets every performance requirement. `score_deficits` returns that label as
# `feasible`, and one signed score per row: nonpositive for a good row, positive for a bad row.
#
# The box fixes the second coordinate at 0.5, so its volume is 0 and every sample has 0.5 there.
# The example has no physical feasibility requirements: that deficit matrix has 24 rows and 0 columns.
#
# Run it: julia --project=designoptrs/julia/DesignOptRsWrapper designoptrs/julia/DesignOptRsWrapper/examples/box_and_deficits.jl
# Or include this file in the Julia REPL, call `result = box_and_deficits()`, and inspect `result`.
# Change the requirements or the seed to see how the labels and the scores move.
using DesignOptRsWrapper

"""
    box_and_deficits()

Sample 24 designs, compute two deficits per design, and score them with the native library.
Print the results, and return copies of `samples`, `deficits`, `feasible` (the good-design labels), and `score`.
"""
function box_and_deficits()
    box = new_object("DesignBox", [-2.0, 0.5], [2.0, 0.5])
    evaluation = nothing
    try
        samples = call("sample_box", box, 24; seed=17)
        # Requirement 1: x1^2 <= 1. Requirement 2: x1 <= 0.75. Good rows have x1 in [-1, 0.75].
        deficits = hcat(samples[:, 1].^2 .- 1.0, samples[:, 1] .- 0.75)
        evaluation = new_object("DesignEvaluation", deficits)
        feasible, score = call("score_deficits", evaluation.performance_deficit)
        println("Box dimension: ", box.dimension)
        println("Box volume (one fixed coordinate): ", box.volume)
        println("Sample matrix shape (rows, coordinates): ", size(samples))
        println("Fixed coordinates: ", unique(samples[:, 2]))
        println("Feasible sample count: ", count(identity, feasible))
        println("Signed scores: ", score)
        println("Missing physical requirements keep row count: ",
            size(evaluation.physical_feasibility_deficit))
        # The returned arrays are Julia copies, so they stay valid after the handles close.
        return (samples=samples, deficits=deficits, feasible=feasible, score=score)
    finally
        evaluation === nothing || close(evaluation)
        close(box)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    box_and_deficits()
end
