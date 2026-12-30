# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# How much accuracy does a smaller time step buy?
#
# A unit mass with a unit spring starts at displacement one and velocity zero.
# Without damping or external forcing the exact state is [cos(t), -sin(t)].
# A fourth-order Runge-Kutta step uses four derivatives to advance both coordinates.
# Over a fixed duration, halving a small step should reduce the error about sixteenfold.
# Rounding errors eventually limit this improvement.
#
# Include this file in Julia and inspect oscillator().coarse.history[1].
# Try oscillator(intervals=64) to start with a smaller step.
using DesignOptRsWrapper

"""
    oscillator(; intervals=32)

Integrate one period on two grids. Use at least 16 intervals on the coarse grid.
Return both integration records and their maximum absolute state errors.
"""
function oscillator(; intervals::Int=32)
    intervals >= 16 || throw(ArgumentError("Use at least 16 intervals"))
    # The autonomous equation ignores the external input and time.
    derivative(state, _, _) = [state[2], -state[1]]
    function integrate(n)
        times = collect(range(0.0, 2π; length=n + 1))
        result = call("integrate_ode_runge_kutta", derivative, times, [1.0, 0.0];
            options=(method="4thOrder", retain_stage_history=true))
        @assert result.times == times && result.evaluations == 4n
        reference = hcat(cos.(times), -sin.(times))
        error = maximum(abs, result.states .- reference)
        println(n, " steps, ", result.evaluations, " derivatives, maximum error = ", error)
        return result, error
    end
    coarse, coarse_error = integrate(intervals)
    fine, fine_error = integrate(2 * intervals)
    # At least 32 fine steps keep the position and velocity errors below 0.0001 here.
    @assert fine_error < 1e-4
    println("Error reduction factor = ", iszero(fine_error) ? "undefined" : coarse_error / fine_error)
    return (; coarse, fine, coarse_error, fine_error)
end

if abspath(PROGRAM_FILE) == @__FILE__
    oscillator()
end
