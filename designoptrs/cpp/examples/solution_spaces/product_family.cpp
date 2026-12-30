// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Which products can share a part?
// Three products accept sizes [0,2], [1,3] and [4,6]. Each distinct size costs 10 in tooling.
// Each product also pays the squared difference from its target size. With one shared part,
// the best size is the mean of its targets when that mean lies in the shared interval.
// Try a setup cost of 0.25 instead of 10. Separate parts then become cheaper.
#include <designopt/operations.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try {
    using namespace designopt;
    require_abi();

    auto boxes = Value::list();
    const std::vector<double> targets{1, 2, 5};
    for (double t : targets) {
        boxes.push(DesignBox(std::vector<double>{t - 1}, std::vector<double>{t + 1}));
    }

    // One coordinate per group. The assignment maps each product to its zero-based group.
    const double setup = 10;
    const Callback cost([&](const Value& args) {
        const auto sizes = args[0].as_real_array().data;
        const AssignmentScheme assignment(args[1].as_object());
        const auto groups = assignment.groups();
        double total = setup * sizes.size();
        for (std::size_t i = 0; i < targets.size(); ++i) {
            const double error = sizes.at(groups[i].as_uint()) - targets[i];
            total += error * error;
        }
        return Value(total);
    });
    const auto result = optimize_product_family(cost, kw("boxes", boxes));
    const auto best = result["best"];
    if (best.is_none()) {
        throw std::runtime_error("No verified family design was found.");
    }
    const AssignmentScheme assignment(best["assignment"].as_object());
    const auto groups = assignment.groups();
    const auto sizes = best["design"].as_real_array().data;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const auto group = groups[i].as_uint();
        const double size = sizes.at(group);
        std::cout << "Product " << i << " uses group " << group << ", size " << size << '\n';
        if (!(std::abs(size - targets[i]) <= 1 + 1e-8)) {
            throw std::runtime_error("A selected size is outside its product interval.");
        }
    }

    // Product 2 cannot share. Products 0 and 1 can share size 1.5 at penalty 2 * 0.5^2.
    const double minimum = std::min(3 * setup, 2 * setup + 0.5);
    const double observed = best["cost"].as_real();
    std::cout << "Cost: " << observed << ", analytic minimum: " << minimum
              << ", complete traversal: " << std::boolalpha << result["traversal_complete"].as_bool() << '\n';
    if (!(std::abs(observed - minimum) < 1e-6)) {
        throw std::runtime_error("The family search missed the analytic reference.");
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
