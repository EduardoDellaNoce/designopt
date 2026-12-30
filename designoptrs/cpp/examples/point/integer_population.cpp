// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// What changes when only the first coordinate must be an integer?
// The preferred point (2.25, 0.7) cannot be built. For each integer, y = 0.7 minimizes the cost.
// Compare the best genetic search observation with the exact minimum over these five choices.
// Try reducing the iteration limit. A feasible result can still miss the minimum.
#include <designopt/operations.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        const DesignBox bounds(std::vector<double>{0, 0}, std::vector<double>{4, 1});
        const auto cost = Callback::scalar([](RealView x) {
            if (std::round(x[0]) != x[0]) {
                throw std::runtime_error("The model received a fractional component count.");
            }
            return (x[0] - 2.25) * (x[0] - 2.25) + (x[1] - 0.7) * (x[1] - 0.7);
        });

        // Indices start at zero. A list holds the integer index of the count.
        auto integers = Value::list();
        integers.push(0);
        auto population = Value::record();
        population.set("population_size", 16).set("max_iterations", 12);
        auto options = Value::record();
        options.set("population", population);
        const auto result = optimize_population_domain("genetic-algorithm", cost, bounds,
                                                       kw("integer_variables", integers),
                                                       kw("options", options), kw("seed", 7));

        std::cout << "Status: " << result["status"].as_text()
                  << ", success: " << std::boolalpha << result["success"].as_bool() << '\n';
        if (result["point"].is_none() || result["feasible"].is_none() || !result["feasible"].as_bool()) {
            throw std::runtime_error("No feasible observation is available.");
        }
        const auto x = result["point"].as_real_array();
        const double count = x.data[0], y = x.data[1];
        const double observed = result["objective_value"].as_real();
        double minimum = std::numeric_limits<double>::infinity();
        for (int n = 0; n <= 4; ++n) {
            minimum = std::min(minimum, (n - 2.25) * (n - 2.25));
        }
        const double check = (count - 2.25) * (count - 2.25) + (y - 0.7) * (y - 0.7);
        if (!(count == std::round(count) && count >= 0 && count <= 4 && y >= 0 && y <= 1
              && std::abs(observed - check) < 1e-12 && observed >= minimum - 1e-12)) {
            throw std::runtime_error("The candidate violates the domain or the cost check.");
        }
        std::cout << "Observed design: " << count << ", " << y << "\nCost above minimum: "
                  << observed - minimum << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
