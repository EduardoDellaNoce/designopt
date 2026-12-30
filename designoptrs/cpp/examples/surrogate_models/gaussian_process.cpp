// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Can a small prediction uncertainty guarantee a small error?
// Fit a Gaussian process to x sin(x). Test at the midpoints between training rows.
// Latent standard deviation measures uncertainty about the fitted function. It excludes observation noise.
// Try fewer training intervals. Where do the actual errors and model uncertainties differ most?
#include <designopt/operations.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        const auto response = [](double x) { return x * std::sin(x); };
        const std::size_t intervals = 8;
        std::vector<double> training, measures, withheld;
        for (std::size_t i = 0; i <= intervals; ++i) {
            const double x = 6.0 * i / intervals;
            training.push_back(x);
            measures.push_back(response(x));
            if (i < intervals) {
                withheld.push_back(x + 3.0 / intervals);
            }
        }

        // Even a single input and output need two-dimensional matrices. Each row represents one design.
        Surrogate model("gaussian-process");
        model.fit(Value::real_array(training, {training.size(), 1}), Value::real_array(measures, {measures.size(), 1}));
        const auto query = Value::real_array(withheld, {withheld.size(), 1});
        const Prediction prediction(model.predict(query, kw("latent", true)).as_object());
        const auto mean = prediction.mean().as_real_array();
        const auto sigma = prediction.standard_deviation().as_real_array();
        double squared_error = 0;
        std::cout << "x   prediction   actual error   latent standard deviation\n";
        for (std::size_t i = 0; i < withheld.size(); ++i) {
            const double error = mean.data.at(i) - response(withheld[i]);
            const double uncertainty = sigma.data.at(i);
            if (!std::isfinite(error) || !std::isfinite(uncertainty) || uncertainty < 0) {
                throw std::runtime_error("Invalid Gaussian process prediction");
            }
            squared_error += error * error;
            std::cout << withheld[i] << "  " << mean.data[i] << "  " << error << "  " << uncertainty << '\n';
        }
        std::cout << "Held-out root mean square error = " << std::sqrt(squared_error / withheld.size()) << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
