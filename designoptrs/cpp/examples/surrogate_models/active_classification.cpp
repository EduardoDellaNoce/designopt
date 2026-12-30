// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// How does active learning select the next design to label?
// The response is x^2 + y^2. The unit disk contains all good designs.
// A support vector machine ranks candidate points by their distance in score from its decision boundary.
// A small margin indicates an uncertain label. It does not give a calibrated error probability.
// Increase the number of iterations and compare the errors on the same independent grid.
#include <designopt/operations.hpp>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        const DesignBox bounds(std::vector<double>{-1.5, -1.5}, std::vector<double>{1.5, 1.5});
        const ResponseLimits limits(std::vector<double>{0}, std::vector<double>{1});
        const Callback response(Callback::ValueFunction([](const Value& args) {
            const auto samples = args[std::size_t{0}].as_real_array();
            std::vector<double> measures(samples.shape.at(0));
            for (std::size_t row = 0; row < measures.size(); ++row) {
                const double x = samples.data.at(2 * row), y = samples.data.at(2 * row + 1);
                measures[row] = x * x + y * y;
            }
            return Value::real_array(measures, {measures.size(), 1});
        }));

        // Include both classes so the first fit already has a boundary.
        const auto initial = Value::real_array({0, 0, 0.5, 0, -0.5, 0, 0, 0.5, 0, -0.5,
                                                 1.3, 0, -1.3, 0, 0, 1.3, 0, -1.3}, {9, 2});
        auto options = Value::record();
        options.set("iterations", 5).set("candidate_count", 100);
        const auto result = train_classifier_active(Classifier("svm"), response.value(), bounds, limits,
            kw("initial_designs", initial), kw("options", options), kw("seed", 7));
        const auto points = result["design_samples"].as_real_array();
        const auto labels = result["labels"].as_bool_array();
        std::cout << "Stop reason " << result["stop_reason"].as_text() << ", evaluated rows "
                  << result["evaluated_rows"].as_uint() << '\n';
        for (std::size_t row = 0; row < points.shape.at(0); ++row) {
            const double x = points.data.at(2 * row), y = points.data.at(2 * row + 1);
            if (labels.data.at(row) != (x * x + y * y <= 1)) {
                throw std::runtime_error("Training label disagrees with the disk equation");
            }
            if (row >= 9) {
                std::cout << "Added (" << x << ", " << y << "), good = " << std::boolalpha << bool(labels.data[row]) << '\n';
            }
        }

        // The returned model contains the final fit. Its labels may differ from the physical model.
        const Classifier model(result["model"].as_object());
        std::vector<double> test;
        for (int i = -9; i <= 9; i += 2) {
            for (int j = -9; j <= 9; j += 2) {
                test.push_back(0.15 * i);
                test.push_back(0.15 * j);
            }
        }
        const auto rows = test.size() / 2;
        const auto predicted = model.classify(Value::real_array(test, {rows, 2}))["labels"].as_bool_array();
        std::size_t errors = 0;
        for (std::size_t row = 0; row < rows; ++row) {
            const double x = test[2 * row], y = test[2 * row + 1];
            errors += predicted.data.at(row) != (x * x + y * y <= 1);
        }
        std::cout << "Incorrect labels on the test grid = " << errors << " of " << rows << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
