// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// How does the integration step affect the displacement error?
// A unit mass with a unit spring has acceleration -x. It starts at x = 1 with zero speed.
// The exact motion is x(t) = cos(t). Try 20 and 40 steps and compare the errors again.
#include <designopt/operations.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        // The callback receives state, input and time. Only the state enters this autonomous model.
        const Callback dynamics(Callback::ValueFunction([](const Value& args) {
            const auto state = args[std::size_t{0}].as_real_array();
            const double x = state.data.at(0), velocity = state.data.at(1);
            return Value::real_array(std::vector<double>{velocity, -x});
        }));
        const double duration = 2.0;
        auto options = Value::record();
        options.set("method", "4thOrder");
        for (std::size_t steps : {10u, 20u}) {
            std::vector<double> times(steps + 1);
            for (std::size_t i = 0; i <= steps; ++i) {
                times[i] = duration * i / steps;
            }
            const auto run = integrate_ode_runge_kutta(dynamics.value(), times, std::vector<double>{1, 0},
                                                        kw("options", options));
            const auto states = run["states"].as_real_array();
            const auto evaluations = run["evaluations"].as_uint();
            // The fourth-order method evaluates four derivatives per interval.
            // Halving a small step usually reduces the global error by a factor near 16.
            const double x = states.data.at(2 * steps);
            const double error = std::abs(x - std::cos(duration));
            std::cout << "Step " << duration / steps << ", derivative calls " << evaluations
                      << ", final displacement " << x << ", absolute error " << error << '\n';
            if (evaluations != 4 * steps || !(error < 1e-4)) {
                throw std::runtime_error("Unexpected integration work or displacement error");
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
