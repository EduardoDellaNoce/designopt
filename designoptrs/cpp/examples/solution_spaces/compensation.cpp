// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Can a later choice recover a valid design?
// An early decision a in the A-space fixes the target for a later adjustment b in the B-space.
// A valid design needs |a - b| <= 0.1. A selected b is a witness only after verification.
// Try reducing the B-space limit to 0.2. A search miss alone cannot prove infeasibility.
#include <designopt/operations.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try {
    using namespace designopt;
    require_abi();

    const Callback model([](const Value& args) {
        const auto rows = args[0].as_real_array();
        std::vector<double> deficits(rows.shape[0]);
        for (std::size_t i = 0; i < deficits.size(); ++i) {
            deficits[i] = std::abs(rows.data[2 * i] - rows.data[2 * i + 1]) - 0.1;
        }
        return Value(DesignEvaluation(Value::real_array(deficits, {deficits.size(), 1})));
    });

    // True selects the A-space coordinate. The bounds here cover only the B-space.
    const auto base = NativeEvaluator::leaf(model);
    const double limit = 0.5;
    auto options = Value::record();
    options.set("retention", Value::record().set("designs", true));
    const NativeEvaluator search(NativeEvaluator::compensation(
        base, Value::bool_array({1, 0}), std::vector<double>{-limit}, std::vector<double>{limit},
        kw("options", options)).as_object());

    const std::vector<double> early{0.0, 0.4, 0.9};
    const DesignEvaluation evaluation(search.evaluate(Value::real_array(early, {early.size(), 1})).as_object());
    const auto deficits = evaluation.performance_deficit().as_real_array().data;
    const auto samples = search.diagnostics()["samples"];
    for (std::size_t i = 0; i < early.size(); ++i) {
        const auto row = samples[i];
        if (row["b_space_selected"].is_none()) {
            throw std::runtime_error("No adjustment was retained for this row.");
        }
        const double a = early[i], b = row["b_space_selected"].as_real_array().data[0];
        const double deficit = std::abs(a - b) - 0.1;
        // Project a onto the B-space interval. This gives a separate existence test for this model.
        const bool possible = std::abs(a - std::clamp(a, -limit, limit)) <= 0.1;
        std::cout << "a = " << a << ", b = " << b << ", stop: " << row["termination"].as_text()
                  << ", valid: " << std::boolalpha << (deficit <= 0) << ", possible: " << possible << '\n';
        if (!(std::abs(b) <= limit && std::abs(deficits[i] - deficit) < 1e-12)
            || (deficit <= 0) != possible) {
            throw std::runtime_error("The selected adjustment failed the independent model check.");
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
