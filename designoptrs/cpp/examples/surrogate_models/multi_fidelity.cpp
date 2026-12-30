// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// When should the reference model replace an approximate response?
// The true requirement is x^2 <= 1. The cheap model underestimates the signed deficit by 0.1.
// A band covering this known error catches every possible sign change. Real error bounds are often unknown.
// Increase the bias below. Is the wider band still sufficient for these samples?
#include <designopt/operations.hpp>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

// The example uses a known formula at both fidelities so we can audit every selection.
designopt::Callback make_model(double bias) {
    using namespace designopt;
    return Callback(Callback::ValueFunction([bias](const Value& args) {
        const auto samples = args[std::size_t{0}].as_real_array();
        std::vector<double> deficits;
        for (double x : samples.data) {
            deficits.push_back(x * x - 1 - bias);
        }
        return Value(DesignEvaluation(Value::real_array(deficits, {deficits.size(), 1})));
    }));
}

int main() {
    try {
        using namespace designopt;
        require_abi();
        const double bias = 0.1;
        const auto low = NativeEvaluator::leaf(make_model(bias).value());
        const auto high = NativeEvaluator::leaf(make_model(0).value());
        const std::vector<double> x = {-1.3, -1.02, -0.8, 0, 0.99, 1.01, 1.05, 1.2};
        const auto samples = Value::real_array(x, {x.size(), 1});

        for (double band : {0.01, 0.125}) {
            // The decision callback receives samples and their low-fidelity evaluation.
            // One true entry requests a reference evaluation of that row.
            const Callback select_rows(Callback::ValueFunction([band](const Value& args) {
                const DesignEvaluation estimate(args[std::size_t{1}].as_object());
                const auto deficits = estimate.performance_deficit().as_real_array();
                std::vector<std::uint8_t> selected;
                for (double deficit : deficits.data) {
                    selected.push_back(std::abs(deficit) <= band);
                }
                return Value::bool_array(selected);
            }));
            const NativeEvaluator evaluator(NativeEvaluator::multi_fidelity(low, high, select_rows.value()).as_object());
            const DesignEvaluation result(evaluator.evaluate(samples).as_object());
            const auto deficits = result.performance_deficit().as_real_array();
            const auto evidence = evaluator.diagnostics();

            // Recompute the reference separately. These checks are outside the evaluator's work counts.
            std::size_t expected_rows = 0, errors = 0;
            for (std::size_t row = 0; row < x.size(); ++row) {
                const double reference = x[row] * x[row] - 1;
                const bool replaced = std::abs(reference - bias) <= band;
                expected_rows += replaced;
                const double expected = replaced ? reference : reference - bias;
                if (!(std::abs(deficits.data.at(row) - expected) < 1e-12)) {
                    throw std::runtime_error("Wrong fidelity for a design row");
                }
                errors += (deficits.data[row] <= 0) != (reference <= 0);
            }
            const auto high_rows = evidence["high_rows"].as_uint();
            if (!evidence["completed"].as_bool() || high_rows != expected_rows || evidence["low_rows"].as_uint() != x.size()) {
                throw std::runtime_error("Unexpected evaluation counts");
            }
            std::cout << "Band " << band << ", reference rows " << high_rows << " of " << x.size()
                      << ", incorrect labels " << errors << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
