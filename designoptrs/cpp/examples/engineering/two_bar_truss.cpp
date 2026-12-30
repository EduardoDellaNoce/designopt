// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Can a truss model reproduce the forces from hand statics?
// Two 45-degree bars meet at a loaded joint. The supports fix both lower nodes.
// Each bar carries half the load vertically. Its axial force is negative in compression.
// Double the load and predict how the displacement changes under linear elasticity.
#include <designopt/operations.hpp>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    try {
        using namespace designopt;
        require_abi();
        const double load = 1000;  // newtons
        const double area = 1e-4;  // square meters
        const double modulus = 2e11;  // pascals
        const double free_dof = std::numeric_limits<double>::quiet_NaN();

        // Each coordinate row describes one node in meters. Bar endpoints use zero-based node indices.
        const auto nodes = Value::real_array({-1, 0, 1, 0, 0, 1}, {3, 2});
        const auto bars = Value::index_array({0, 2, 1, 2}, {2, 2});
        const auto forces = Value::real_array({0, 0, 0, 0, 0, -load}, {3, 2});
        // Zero prescribes a fixed displacement. NaN leaves a degree of freedom for the solver.
        const auto supports = Value::real_array({0, 0, 0, 0, free_dof, free_dof}, {3, 2});
        const TrussModel model(nodes, bars, area, modulus, forces, supports);
        const auto result = analyze_truss(model);
        const auto axial = result["axial_force"].as_real_array();
        const auto motion = result["displacements"].as_real_array();
        const auto reactions = result["reactions"].as_real_array();

        // Each bar shortens by force magnitude times length divided by axial rigidity.
        // Projecting the top displacement onto either bar gives this shortening.
        const double expected_force = -load / std::sqrt(2.0);
        const double expected_y = -load * std::sqrt(2.0) / (area * modulus);
        const double reaction_sum = reactions.data.at(1) + reactions.data.at(3);
        std::cout << "Bar forces (N) " << axial.data.at(0) << ", " << axial.data.at(1)
                  << ", expected " << expected_force << " each\n"
                  << "Vertical reaction sum (N) " << reaction_sum << "\n"
                  << "Top displacement (m) " << motion.data.at(5) << ", expected " << expected_y << '\n';
        if (!(std::abs(axial.data[0] - expected_force) < 1e-9 &&
              std::abs(axial.data[1] - expected_force) < 1e-9 &&
              std::abs(reaction_sum - load) < 1e-9 &&
              std::abs(motion.data[5] - expected_y) < 1e-12)) {
            throw std::runtime_error("The truss solution disagrees with equilibrium or axial elasticity");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
