// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Do good samples prove that a box fits in the unit disk?
// The search grows a box and trims it with sampled violations. A small bad corner may escape.
// Try doubling number_samples. Compare the work, independent sample fraction and worst corner.
#include <designopt/operations.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try {
    using namespace designopt;
    require_abi();

    const DesignBox domain(std::vector<double>{-1.2, -1.2}, std::vector<double>{1.2, 1.2});
    const DesignBox initial(std::vector<double>{-0.1, -0.1}, std::vector<double>{0.1, 0.1});

    // Each row is a design. The single performance deficit is nonpositive inside the disk.
    const Callback disk([](const Value& args) {
        const auto points = args[0].as_real_array();
        const auto rows = points.shape[0];
        std::vector<double> deficits(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            const double x = points.data[2 * i], y = points.data[2 * i + 1];
            deficits[i] = x * x + y * y - 1;
        }
        return Value(DesignEvaluation(Value::real_array(deficits, {rows, 1})));
    });

    auto options = Value::record();
    options.set("number_samples", 100).set("retain_history", true);
    const auto result = optimize_box(disk, initial, domain, kw("options", options), kw("seed", 7));
    const DesignBox box(result["candidate_box"].as_object());
    const auto lo = box.lower().as_real_array().data;
    const auto hi = box.upper().as_real_array().data;
    std::cout << "Stop: " << result["termination_reason"].as_text()
              << ", evaluated rows: " << result["evaluated_rows"].as_uint()
              << ", iterations: " << result["iterations"].size() << '\n'
              << "Box: [" << lo[0] << ", " << hi[0] << "] x [" << lo[1] << ", " << hi[1] << "]\n";

    // Inspect the first cut. The search can grow past the disk before a sample reveals a violation.
    const auto history = result["iterations"];
    for (std::size_t i = 0; i < history.size(); ++i) {
        const auto step = history[i];
        if (step["number_good"].as_uint() < step["number_samples"].as_uint() && !step["trimming"].is_none()) {
            std::cout << "First trim with bad samples at step " << i + 1
                      << ": good fraction " << step["purity"].as_real()
                      << ", area " << step["measure_before"].as_real()
                      << " -> " << step["measure_after"].as_real() << '\n';
            break;
        }
    }

    // A separate random stream avoids reusing the observations that shaped the box.
    constexpr std::size_t count = 10000;
    const auto check = sample_box(box, count, kw("seed", 912)).as_real_array();
    std::size_t good = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (std::hypot(check.data[2 * i], check.data[2 * i + 1]) <= 1) {
            ++good;
        }
    }

    // The squared distance separates by coordinate. Each term is largest at a far endpoint.
    const double x_max = std::max(std::abs(lo[0]), std::abs(hi[0]));
    const double y_max = std::max(std::abs(lo[1]), std::abs(hi[1]));
    const double worst = x_max * x_max + y_max * y_max;
    double by_corners = 0;
    for (double x : {lo[0], hi[0]}) {
        for (double y : {lo[1], hi[1]}) {
            by_corners = std::max(by_corners, x * x + y * y);
        }
    }
    if (worst != by_corners || (worst < 1 - 1e-12 && good != count)) {
        throw std::runtime_error("The corner and sample checks disagree.");
    }
    std::cout << "Independent good fraction: " << static_cast<double>(good) / count
              << "\nLargest squared radius: " << worst
              << "\nWhole box inside disk by corner test: " << std::boolalpha << (worst <= 1) << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
