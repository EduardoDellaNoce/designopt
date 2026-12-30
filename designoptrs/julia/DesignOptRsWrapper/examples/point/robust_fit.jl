# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# How much does one displaced observation change the slope of a fitted line?
#
# The data follow y = x + 3 except at x = 4. Least squares weights a residual's contribution
# to the gradient in proportion to its size. Huber loss caps that factor at the loss scale.
# A point far from the mean of x can still have a large influence.
# After including this file, try robust_fit(6.0). Compare the last residual in each fit.
using DesignOptRsWrapper

"""
    robust_fit(shift=12.0)

Fit the same nine observations twice. Return the data and both solver records.
The last observation moves up by a shift in [6, 12]. Other shifts raise ArgumentError.
"""
function robust_fit(shift::Real=12.0)
    6 <= shift <= 12 || throw(ArgumentError("The outlier shift must be in [6, 12]."))
    x = collect(-4.0:4.0)
    y = x .+ 3.0
    y[end] += shift
    residuals(p) = p[1] .* x .+ p[2] .- y
    # Each Jacobian row contains derivatives with respect to the slope and intercept.
    jacobian(p) = hcat(x, ones(length(x)))

    function fit(loss)
        options = (common=(loss=loss, loss_scale=1.0),)
        result = call("optimize_least_squares", "gauss-newton", residuals, [0.0, 0.0];
            jacobian=jacobian, options=options)
        println(loss, " status ", result.status, ", slope ", result.point[1],
            ", intercept ", result.point[2], ", last residual ", result.final_residuals[end])
        @assert result.success && result.feasible
        @assert result.final_residuals ≈ residuals(result.point)
        return result
    end

    ordinary = fit("linear")
    huber = fit("huber")
    # x has mean zero, so the least-squares slope is sum(x .* y) / sum(x .^ 2).
    @assert ordinary.point[1] ≈ sum(x .* y) / sum(abs2, x)
    @assert abs(huber.point[1] - 1) < abs(ordinary.point[1] - 1)
    return (; x, y, ordinary, huber)
end

if abspath(PROGRAM_FILE) == @__FILE__
    robust_fit()
end
