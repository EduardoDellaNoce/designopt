// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Which bound prevents the unconstrained minimum?
// Minimize (x - 2)^2 + 2(y - 1)^2 with 0 <= x <= cap and 0 <= y <= 3.
// The terms separate, so clipping x to its upper bound solves this convex problem.
// Raise cap from 1 to 1.5. Predict how the upper-bound multiplier changes.
#include <designopt/operations.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        const double cap = 1.0;
        // The library uses x' Q x + c' x + constant. There is no factor of 1/2.
        // Matrix entries are in row order. The shape distinguishes a matrix from a vector.
        const auto quadratic = Value::real_array({1, 0, 0, 2}, {2, 2});
        const QuadraticProgram problem(quadratic, std::vector<double>{-4, -4},
                                       std::vector<double>{0, 0}, std::vector<double>{cap, 3},
                                       kw("constant", 6.0));
        const auto result = solve_quadratic_program(problem, std::vector<double>{0.5, 0.5});
        std::cout << "Status: " << result["status"].as_text() << '\n';
        if (!result["success"].as_bool() || !result["feasible"].as_bool()) {
            throw std::runtime_error(result["message"].as_text());
        }

        // At the active bound, the multiplier cancels the slope 2(x - 2).
        const auto x = result["point"].as_real_array();
        const double multiplier = result["upper_bound_multipliers"].as_real_array().data[0];
        std::cout << "Design: " << x.data[0] << ", " << x.data[1]
                  << "\nUpper-bound multiplier: " << multiplier << '\n';
        if (!(std::abs(x.data[0] - cap) <= 1e-7 && std::abs(x.data[1] - 1) <= 1e-7
              && multiplier >= 0 && std::abs(2 * (x.data[0] - 2) + multiplier) <= 1e-7)) {
            throw std::runtime_error("The design or multiplier disagrees with the active-bound solution.");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
