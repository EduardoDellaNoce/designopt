// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// When should physically infeasible designs affect a search?
// A design is good if x <= 0.1 and physically feasible if y >= -0.1.
// Only a design that meets both requirements is valid. An acceptable row counts toward
// sampled purity. A useful row contributes evidence about the region's shape.
// Try changing the physical limit. Compare the first batch before the search paths diverge.
#include <designopt/operations.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try {
    using namespace designopt;
    require_abi();

    const DesignBox domain(std::vector<double>{-1, -1}, std::vector<double>{1, 1});
    const DesignBox initial(std::vector<double>{-0.2, -0.2}, std::vector<double>{0.2, 0.2});
    const double minimum_y = -0.1;
    const Callback model([minimum_y](const Value& args) {
        const auto points = args[0].as_real_array();
        const auto rows = points.shape[0];
        std::vector<double> performance(rows), physical(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            performance[i] = points.data[2 * i] - 0.1;
            physical[i] = minimum_y - points.data[2 * i + 1];
        }
        return Value(DesignEvaluation(Value::real_array(performance, {rows, 1}),
                                      Value::real_array(physical, {rows, 1})));
    });

    for (const std::string rule : {"Omega0", "Omega1", "Omega2", "Omega3"}) {
        auto options = Value::record();
        options.set("requirement_space", rule).set("number_samples", 100)
               .set("maximum_iterations", 6).set("retain_history", true)
               .set("save_evaluated_samples", true);
        const auto result = optimize_box(model, initial, domain, kw("options", options), kw("seed", 7));
        const auto first = result["iterations"][0];
        const auto samples = first["samples"].as_real_array();

        // Omega3 ignores performance outside the physically feasible domain.
        // This can preserve a large box whose physically infeasible rows are still invalid.
        std::size_t acceptable = 0, useful = 0;
        for (std::size_t i = 0; i < samples.shape[0]; ++i) {
            const bool good = samples.data[2 * i] <= 0.1;
            const bool feasible = samples.data[2 * i + 1] >= minimum_y;
            if (rule == "Omega1") {
                acceptable += good && feasible;
            } else if (rule == "Omega3") {
                acceptable += good || !feasible;
            } else {
                acceptable += good;
            }
            useful += rule == "Omega0" || rule == "Omega1" || feasible;
        }
        if (first["number_acceptable"].as_uint() != acceptable || first["number_useful"].as_uint() != useful) {
            throw std::runtime_error("First-batch counts disagree with the requirement-space rule.");
        }
        const DesignBox box(result["candidate_box"].as_object());
        std::cout << rule << " first batch: " << acceptable << " acceptable, " << useful << " useful"
                  << ". Final area: " << box.volume().as_real()
                  << ", stop: " << result["termination_reason"].as_text() << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
