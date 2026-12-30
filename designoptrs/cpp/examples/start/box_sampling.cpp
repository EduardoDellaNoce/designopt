// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Can a good design be physically infeasible?
// The response x^2 must be at most 1. The fixture only accepts x >= 0.5.
// A signed deficit meets its requirement when it is zero or negative.
// Change the fixture limit to 0. Which previously rejected samples become valid?
#include <designopt/operations.hpp>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        using namespace designopt;
        require_abi();
        // Equal endpoints fix the second coordinate. The box still admits samples at zero volume.
        const DesignBox domain(std::vector<double>{-1, 3}, std::vector<double>{2, 3});
        const auto samples = sample_box(domain, 12, kw("seed", 17)).as_real_array();
        const auto membership = domain.contains(samples).as_bool_array();
        std::cout << "Box volume = " << domain.volume().as_real() << '\n';

        const double fixture_limit = 0.5;
        const auto rows = samples.shape.at(0);
        std::vector<double> performance(rows), physical(rows);
        for (std::size_t row = 0; row < rows; ++row) {
            // Accessors return owned copies with one sample per row in row-major order.
            const double x = samples.data.at(2 * row);
            if (!membership.data.at(row) || x < -1 || x > 2 || samples.data.at(2 * row + 1) != 3) {
                throw std::runtime_error("Sample outside the fixed-coordinate box");
            }
            performance[row] = x * x - 1;
            physical[row] = fixture_limit - x;
        }

        const DesignEvaluation evaluation(Value::real_array(performance, {rows, 1}),
                                          Value::real_array(physical, {rows, 1}));
        // score_deficits returns a label vector followed by a score vector for one requirement group.
        const auto good = score_deficits(evaluation.performance_deficit())[std::size_t{0}].as_bool_array();
        const auto feasible = score_deficits(evaluation.physical_feasibility_deficit())[std::size_t{0}].as_bool_array();
        std::cout << "x          good   physically feasible   valid\n" << std::boolalpha;
        for (std::size_t row = 0; row < rows; ++row) {
            const double x = samples.data[2 * row];
            const bool meets_performance = good.data.at(row);
            const bool fits_fixture = feasible.data.at(row);
            if (meets_performance != (x >= -1 && x <= 1) || fits_fixture != (x >= fixture_limit)) {
                throw std::runtime_error("Native labels disagree with the analytic intervals");
            }
            std::cout << std::setw(9) << x << "  " << meets_performance << "  " << fits_fixture
                      << "                 " << (meets_performance && fits_fixture) << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
