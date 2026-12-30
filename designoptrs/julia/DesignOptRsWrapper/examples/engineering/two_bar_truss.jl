# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# How do two inclined bars support a vertical load?
#
# Each bar runs from a fixed support to a common pin, at 45 degrees.
# Symmetry cancels the horizontal forces. The two vertical components balance the load.
# With tension positive, each axial force is -load / sqrt(2).
# The linear truss model assumes small displacements and ignores buckling.
#
# Include this file in Julia and inspect two_bar_truss().displacements.
# Try two_bar_truss(load=2000.0). Which responses double?
using DesignOptRsWrapper

"""
    two_bar_truss(; load=1000.0)

Apply a downward load in newtons to the free pin. Return the native analysis record.
"""
function two_bar_truss(; load::Float64=1000.0)
    # Node coordinates in meters. Native connectivity starts at zero.
    nodes = [-1.0 0.0; 1.0 0.0; 0.0 1.0]
    bars = IndexArray([0 2; 1 2])
    area = 1.0e-4       # square meters
    young = 200.0e9     # pascals
    forces = [0.0 0.0; 0.0 0.0; 0.0 -load]
    # Zero fixes a displacement. NaN leaves it free.
    supports = [0.0 0.0; 0.0 0.0; NaN NaN]
    model = new_object("TrussModel", nodes, bars, area, young, forces, supports)
    try
        result = call("analyze_truss", model; keep_diagnostics=true)
        expected = -load / sqrt(2.0)
        println("Axial forces (N) = ", result.axial_force, ", hand calculation = ", expected)
        println("Pin displacement (m) = ", result.displacements[3, :])
        println("Equilibrium backward error = ", result.equilibrium_backward_error)
        @assert result.axial_force ≈ [expected, expected]
        @assert sum(result.reactions[:, 2]) ≈ load
        # Both bars have length sqrt(2) m. Project axial shortening back onto the vertical.
        @assert result.displacements[3, 2] ≈ -load * sqrt(2.0) / (area * young)
        return result
    finally
        close(model)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    two_bar_truss()
end
