// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// How should a search spend a small budget of model calls?
// A surrogate predicts which trials could improve the best observation.
// Only evaluating the original objective reveals the measured improvement.
// Use a cheap parabola in place of an expensive model. Its exact minimum is zero at x = 0.3.
// Try raising the initial sample count from 4 to 6 while keeping the total budget fixed.
#include <designopt/operations.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        const DesignBox bounds(std::vector<double>{0}, std::vector<double>{1});
        std::size_t calls = 0;
        const auto cost = Callback::scalar([&calls](RealView x) {
            ++calls;
            return (x[0] - 0.3) * (x[0] - 0.3);
        });
        constexpr std::size_t budget = 8;
        auto options = Value::record();
        options.set("initial_evaluations", 4).set("max_evaluations", budget)
               .set("trial_batch_size", 5).set("max_iterations", 8);
        const auto result = bayesian_optimization(cost, bounds, kw("options", options), kw("seed", 2));
        std::cout << "Status: " << result["status"].as_text() << ", success: "
                  << std::boolalpha << result["success"].as_bool() << ", model calls: " << calls << '\n';

        // Scores rank proposed trials. The best observed cost may stay unchanged.
        const auto history = result["history"];
        for (std::size_t i = 0; i < history.size(); ++i) {
            const auto step = history[i];
            const auto scores = step["predicted_improvement"].as_real_array();
            if (!scores.data.empty()) {
                std::cout << "Largest acquisition score: "
                          << *std::max_element(scores.data.begin(), scores.data.end())
                          << ", measured improvement: "
                          << step["previous_best_value"].as_real() - step["objective_value"].as_real() << '\n';
            }
        }

        // A budget stop can return a useful observation without establishing convergence.
        const auto costs = result["evaluated_objectives"].as_real_array();
        if (calls == 0 || calls > budget || costs.data.size() != calls
            || result["counts"]["objective"].as_uint() != calls) {
            throw std::runtime_error("The model calls disagree with the budget or observation count.");
        }
        const double best = *std::min_element(costs.data.begin(), costs.data.end());
        const double x = result["point"].as_real_array().data[0];
        if (!(result["feasible"].as_bool() && result["objective_value"].as_real() == best
              && std::abs(best - (x - 0.3) * (x - 0.3)) < 1e-12)) {
            throw std::runtime_error("The returned point disagrees with the best observation.");
        }
        std::cout << "Best observed x: " << x << ", cost above minimum: " << best << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
