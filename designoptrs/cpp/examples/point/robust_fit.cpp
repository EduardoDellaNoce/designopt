// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// How far does a single outlier tilt a fitted line?
// At x = -4,...,4 the true response is x + 3. Raise only the last observation.
// The slope of the squared loss grows with the residual. Huber loss limits this slope.
// Try doubling the shift. Compare the slopes and the last residuals.
#include <designopt/operations.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        const double shift = 12.0;
        const Callback residuals(Callback::ValueFunction([shift](const Value& args) {
            const auto line = args[std::size_t{0}].as_real_array();
            std::vector<double> errors;
            for (int x = -4; x <= 4; ++x) {
                const double observed = x + 3 + (x == 4 ? shift : 0.0);
                errors.push_back(line.data[0] * x + line.data[1] - observed);
            }
            return Value(errors);
        }));

        for (const char* loss : {"linear", "huber"}) {
            auto common = Value::record();
            common.set("loss", loss).set("loss_scale", 1.0);
            auto options = Value::record();
            options.set("common", common);
            const auto fit = optimize_least_squares("gauss-newton", residuals,
                                                    std::vector<double>{1, 3}, kw("options", options));
            std::cout << loss << " status: " << fit["status"].as_text() << '\n';
            if (!fit["success"].as_bool()) {
                throw std::runtime_error(fit["message"].as_text());
            }
            const auto line = fit["point"].as_real_array();
            const auto errors = fit["final_residuals"].as_real_array();
            std::cout << "Slope: " << line.data[0] << ", intercept: " << line.data[1]
                      << ", last residual: " << errors.data.back() << '\n';

            // A stationary fit has zero derivatives in slope and intercept.
            // Huber clips the derivative of each residual cost to [-1, 1].
            double slope_gradient = 0, intercept_gradient = 0;
            for (int x = -4; x <= 4; ++x) {
                const double error = line.data[0] * x + line.data[1] - (x + 3) - (x == 4 ? shift : 0);
                const double derivative = std::string_view(loss) == "huber" ? std::clamp(error, -1.0, 1.0) : error;
                slope_gradient += x * derivative;
                intercept_gradient += derivative;
            }
            if (!(std::abs(slope_gradient) < 1e-5 && std::abs(intercept_gradient) < 1e-5)) {
                throw std::runtime_error("The fitted line fails the stationarity check.");
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
