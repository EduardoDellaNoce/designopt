// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Does faster growth give a longer interval with the same search settings?
// Each case starts with a copy of the same random generator. This pairs the results within
// each run. Different seeds give independent replicates for estimating the standard error.
// Try more seeds. A difference from a few pairs alone gives weak evidence.
#include <designopt/operations.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try {
    using namespace designopt;
    require_abi();

    const DesignBox initial(std::vector<double>{-0.1}, std::vector<double>{0.1});
    const DesignBox domain(std::vector<double>{-2}, std::vector<double>{2});
    const Callback interval([](const Value& args) {
        auto x = args[0].as_real_array();
        for (auto& value : x.data) {
            value = std::abs(value) - 1;  // Good interval [-1, 1].
        }
        return Value(DesignEvaluation(x));
    });

    auto cases = Value::list();
    for (double rate : {0.05, 0.15}) {
        auto options = Value::record();
        options.set("adaptive_growth", false).set("growth_rate", rate)
               .set("number_samples", 50).set("maximum_iterations", 6);
        auto study = Value::record();
        study.set("id", std::to_string(rate)).set("options", options);
        cases.push(study);
    }
    auto pairs = Value::list();
    double total = 0;
    for (int seed : {7, 17, 27, 37, 47, 57}) {
        const auto runs = run_box_batch(interval, initial, domain, cases, kw("seed", seed));
        const DesignBox slow(runs[0]["result"]["solution_space"].as_object());
        const DesignBox fast(runs[1]["result"]["solution_space"].as_object());
        const double a = slow.volume().as_real(), b = fast.volume().as_real();
        // Width can include bad points. Measure the overlap with the known good interval too.
        const auto good_width = [](const DesignBox& box) {
            return std::max(0.0, std::min(1.0, box.upper().as_real_array().data[0])
                               - std::max(-1.0, box.lower().as_real_array().data[0]));
        };
        const double reference = good_width(slow), trial = good_width(fast);
        std::cout << "Seed " << seed << " widths: " << a << ", " << b
                  << ". Good widths: " << reference << ", " << trial << '\n';
        pairs.push(Value::list().push(trial).push(reference));  // Case minus reference.
        total += trial - reference;
    }
    const auto stats = paired_difference_statistics(pairs);
    const double mean = stats["mean"].as_real();
    if (stats["count"].as_uint() != pairs.size() || !(std::abs(mean - total / pairs.size()) < 1e-12)) {
        throw std::runtime_error("Unexpected paired mean or missing results.");
    }
    std::cout << "Mean change in good width: " << mean
              << ", standard error = " << stats["standard_error"].as_real() << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
