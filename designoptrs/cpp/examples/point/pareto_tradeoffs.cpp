// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Which designs survive when two targets disagree?
// Minimize the squared distances to 0 and to 1. Between them, improving either cost worsens the other.
// A design dominates another if it matches or improves both costs and improves at least one.
// The archive contains observed tradeoffs. A finite search can miss part of the continuous front.
// Try reducing the population size and compare the spacing of the returned points.
#include <designopt/operations.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        const DesignBox bounds(std::vector<double>{0}, std::vector<double>{1});
        // Return a vector so the solver can compare the two costs independently.
        const Callback distances(Callback::ValueFunction([](const Value& args) {
            const double x = args[std::size_t{0}].as_real_array().data[0];
            return Value::real_array({x * x, (1 - x) * (1 - x)});
        }));
        auto options = Value::record();
        options.set("population_size", 10).set("max_iterations", 3);
        const auto result = pareto_search(distances, bounds, kw("options", options), kw("seed", 3));
        std::cout << "Status: " << result["status"].as_text() << ", success: "
                  << std::boolalpha << result["success"].as_bool() << '\n';

        const auto designs = result["pareto_designs"].as_real_array();
        const auto costs = result["pareto_objectives"].as_real_array();
        const auto rows = designs.data.size();
        if (rows < 2 || costs.shape != std::vector<std::size_t>{rows, 2}) {
            throw std::runtime_error("Expected at least two designs and two costs per design.");
        }
        // Arrays are row-major. Check both the objective values and the dominance relation.
        std::cout << "Design     Cost to 0     Cost to 1\n";
        for (std::size_t i = 0; i < rows; ++i) {
            const double x = designs.data[i], a = costs.data[2 * i], b = costs.data[2 * i + 1];
            if (!(x >= 0 && x <= 1 && std::abs(a - x * x) < 1e-12
                  && std::abs(b - (1 - x) * (1 - x)) < 1e-12)) {
                throw std::runtime_error("The objective row does not match the design.");
            }
            for (std::size_t j = 0; j < rows; ++j) {
                const double c = costs.data[2 * j], d = costs.data[2 * j + 1];
                if (c <= a && d <= b && (c < a || d < b)) {
                    throw std::runtime_error("A returned design dominates another archive member.");
                }
            }
            std::cout << x << "    " << a << "    " << b << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
