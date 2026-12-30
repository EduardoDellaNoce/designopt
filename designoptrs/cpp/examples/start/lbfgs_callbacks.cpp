// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Why can a completed solve return an unsuccessful result?
// Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) follows the Rosenbrock valley.
// Its convergence test establishes local stationarity. Here both squared terms vanish at (1, 1),
// so the formula gives an independent check of the solution.
// Try enabling the counted probe below. Compare the objective counts with the default run.
#include <designopt/operations.hpp>
#include <designopt/solvers.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        const PointBounds bounds(std::vector<double>{-3, -3}, std::vector<double>{3, 3});
        // A scalar callback borrows the point only until the callback returns.
        const auto objective = Callback::scalar([](RealView x) {
            const double valley = x[1] - x[0] * x[0];
            return 100 * valley * valley + (1 - x[0]) * (1 - x[0]);
        });

        const bool count_extra_probe = false;
        const Callback gradient(Callback::Function([&](const Value& args, Scope& scope) {
            // A general callback receives an argument list. Its first value holds the point.
            const auto point = args[std::size_t{0}];
            const auto coordinates = point.as_real_array();
            const double x = coordinates.data[0], y = coordinates.data[1];

            // Optional exercise. Request one extra evaluation through the solver's budget.
            // If the solver denies a request, the gradient must immediately return None.
            if (count_extra_probe && scope.request("point.objective", point).is_none()) {
                return Value::none();
            }
            return Value::real_array(std::vector<double>{-400 * x * (y - x * x) + 2 * (x - 1), 200 * (y - x * x)});
        }));

        auto options = Value::record();
        options.set("max_iterations", 400).set("gradient_tolerance", 1e-7).set("retain_history", true);
        const LBFGS solver(options);
        for (bool stop_early : {false, true}) {
            const Callback progress(Callback::ValueFunction([stop_early](const Value& args) {
                const auto iteration = args[std::size_t{0}];
                std::cout << "Iteration " << iteration["iteration"].as_uint() << ", objective "
                          << iteration["objective_value"].as_real() << '\n';
                return Value(stop_early);  // true requests a stop at the first progress report
            }));
            const auto result = solver.minimize(objective, {-1.2, 1}, bounds, gradient.value(), progress.value());
            const auto point = result["point"].as_real_array();
            const auto status = result["status"].as_text();
            const bool success = result["success"].as_bool();
            const bool feasible = result["feasible"].as_bool();
            std::cout << std::setprecision(10) << "Point (" << point.data.at(0) << ", " << point.data.at(1)
                      << "), status " << status << ", success " << std::boolalpha << success
                      << ", feasible " << feasible << "\nObjective evaluations " << result["counts"]["objective"].as_uint()
                      << ", retained steps " << result["history"].size()
                      << ", elapsed seconds " << result["elapsed_seconds"].as_real() << '\n';
            std::cout << result["solver_status"].as_text() << "  " << result["message"].as_text() << '\n';
            if (const auto norm = result["projected_gradient_norm"].optional_real()) {
                std::cout << "Projected gradient norm " << *norm << '\n';
            } else {
                std::cout << "Projected gradient norm unavailable\n";
            }
            if (stop_early) {
                if (success || status != "stopped") {
                    throw std::runtime_error("Expected a callback stop");
                }
            } else if (!success || !feasible || status != "converged" ||
                       !(std::hypot(point.data[0] - 1, point.data[1] - 1) < 1e-4)) {
                throw std::runtime_error("The solver did not reach the known minimum");
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
