// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Can a coupled region follow a diagonal band better than independent ranges?
// The requirement |x - y| <= 0.31 couples two coordinates. A rectangle must also accept
// opposite corners. A planar region can exclude those corners with slanted cuts.
// Try narrowing the band and inspect both coverage and accepted bad designs.
#include <designopt/operations.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try {
    using namespace designopt;
    require_abi();

    const double width = 0.31;  // Keep the boundary between the validation grid points.
    const Callback band([width](const Value& args) {
        const auto points = args[0].as_real_array();
        const auto rows = points.shape[0];
        std::vector<double> deficits(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            deficits[i] = std::abs(points.data[2 * i] - points.data[2 * i + 1]) - width;
        }
        return Value(DesignEvaluation(Value::real_array(deficits, {rows, 1})));
    });
    const DesignBox domain(std::vector<double>{-1, -1}, std::vector<double>{1, 1});
    const DesignBox initial(std::vector<double>{-0.1, -0.1}, std::vector<double>{0.1, 0.1});

    // One component owns coordinates 0 and 1. Its local sample rows have both coordinates.
    auto indices = Value::list();
    indices.push(Value::list().push(0).push(1));
    const ComponentLayout layout(indices, 2);
    auto options = Value::record();
    options.set("number_samples", 100).set("maximum_iterations", 8);

    // Probe the same grid in both regions. This finite check cannot establish containment everywhere.
    std::vector<double> grid;
    for (int i = -20; i <= 20; ++i) {
        for (int j = -20; j <= 20; ++j) {
            grid.push_back(i / 20.0);
            grid.push_back(j / 20.0);
        }
    }
    const auto queries = Value::real_array(grid, {grid.size() / 2, 2});
    for (const std::string kind : {"bounding-box", "planar"}) {
        const auto result = optimize_components_from_box(
            band, initial, domain, layout, kw("kinds", Value::list().push(kind)),
            kw("options", options), kw("seed", 7));
        const CandidateRegion region(result["candidate_regions"][0].as_object());
        const auto inside = region.contains(queries).as_bool_array().data;
        if (inside.size() != grid.size() / 2) {
            throw std::runtime_error("Expected one membership label per grid point.");
        }
        std::size_t good = 0, accepted_good = 0, accepted_bad = 0;
        for (std::size_t i = 0; i < inside.size(); ++i) {
            const bool meets_limit = std::abs(grid[2 * i] - grid[2 * i + 1]) <= width;
            good += meets_limit;
            accepted_good += inside[i] && meets_limit;
            accepted_bad += inside[i] && !meets_limit;
        }
        std::cout << kind << " stop: " << result["termination_reason"].as_text()
                  << ", good rows inside: " << accepted_good << " of " << good
                  << ", bad rows inside: " << accepted_bad << '\n';
        if (accepted_good == 0) {
            throw std::runtime_error("The region retained no good grid points.");
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
