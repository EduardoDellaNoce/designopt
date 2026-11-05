# Explore fixed-coordinate boxes, seeded samples, and signed engineering requirements.
using DesignOptRsWrapper

"""
    box_and_deficits()

Sample a two-coordinate design box with one fixed coordinate.
Compute two signed requirements for each row, then inspect feasibility and native scores.
The inputs use normalized engineering coordinates. Nonpositive deficits satisfy each requirement.
This example calls native geometry, sampling, and scoring. It does not implement those methods.
"""
function box_and_deficits()
    box = new_object("DesignBox", [-2.0, 0.5], [2.0, 0.5])
    evaluation = nothing
    try
        samples = call("sample_box", box, 24; seed=17)
        # Requirement 1 limits squared load. Requirement 2 limits the signed load.
        # These equations define this example's application, rather than the sampling algorithm.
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
        # Continue interactively: inspect these copies after the native handles close.
        return (samples=samples, deficits=deficits, feasible=feasible, score=score)
    finally
        evaluation === nothing || close(evaluation)
        close(box)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    box_and_deficits()
end
