// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// How does a shared limit change the best design?
// Both coordinates should equal 1, but their sum must stay below or at the limit.
// The nearest feasible point lies on the boundary. Symmetry gives equal coordinates.
// Try a limit of 1.5. Predict the new point before you run the program.
#include <designopt/operations.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        const double limit = 1.0;
        const DesignBox bounds(std::vector<double>{0, 0}, std::vector<double>{2, 2});
        const auto cost = Callback::scalar([](RealView x) {
            return (x[0] - 1) * (x[0] - 1) + (x[1] - 1) * (x[1] - 1);
        });
        // The general callback receives an argument list. Its first item is the design.
        // Each inequality residual must be nonpositive. This problem has no equalities.
        const Callback constraints(Callback::ValueFunction([limit](const Value& args) {
            const auto x = args[std::size_t{0}].as_real_array();
            return Value(ConstraintResiduals(std::vector<double>{x.data[0] + x.data[1] - limit}));
        }));

        // Sequential quadratic programming (SQP) solves a local model at each step.
        const auto result = solve(cost, std::vector<double>{0.2, 0.2}, bounds,
                                  kw("solver", "sqp"), kw("constraints", constraints));
        std::cout << "Status: " << result["status"].as_text() << '\n';
        if (!result["success"].as_bool() || !result["feasible"].as_bool()) {
            throw std::runtime_error(result["message"].as_text());
        }
        const auto x = result["point"].as_real_array();
        const double residual = x.data[0] + x.data[1] - limit;
        std::cout << "Design: " << x.data[0] << ", " << x.data[1]
                  << "\nSum minus limit: " << residual << '\n';
        if (!(std::abs(residual) <= 1e-6 && std::abs(x.data[0] - x.data[1]) <= 1e-6)) {
            throw std::runtime_error("The design disagrees with the symmetric boundary solution.");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
