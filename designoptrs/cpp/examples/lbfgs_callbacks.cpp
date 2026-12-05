// Learn native projected limited-memory BFGS, callbacks, counted probes, and honest result signals.
// BFGS means Broyden-Fletcher-Goldfarb-Shanno. Only the objective and its derivative live in C++.
#include <designopt/operations.hpp>
#include <designopt/solvers.hpp>
#include <iomanip>

/// Solve the two-variable Rosenbrock problem with native bounds and inspect the full diagnostic record.
int main() {
    try {
        using namespace designopt;
        require_abi();
        PointBounds bounds(std::vector<double>{-3, -3}, std::vector<double>{3, 3});

        // Rosenbrock's valley has its minimum at (1,1). The callback receives a temporary read-only view.
        const auto objective = Callback::scalar([](RealView x) {
            const double valley = x[1] - x[0] * x[0];
            const double offset = 1 - x[0];
            return 100 * valley * valley + offset * offset;
        });

        // General callbacks receive a LIST. Its first entry is the copied point vector.
        // A native probe uses the solver's actual objective and evaluation accounting.
        // This example requests one extra evaluation per gradient for teaching. Remove it for routine use.
        const Callback gradient(Callback::Function([](const Value& args, Scope& scope) {
            const auto point_value = args[std::size_t{0}];
            const auto point = point_value.as_real_array();
            // The evaluation ledger can deny the probe. The request then returns None, and the
            // callback must return None at once, so that the solver receives the native denial.
            const auto observed = scope.request("point.objective", point_value);
            if (observed.is_none()) {
                return Value::none();
            }
            const double x = point.data[0];
            const double y = point.data[1];
            return Value::real_array(std::vector<double>{-400 * x * (y - x * x) + 2 * (x - 1), 200 * (y - x * x)});
        }));

        // A progress callback returns a strict Boolean. False lets the native solver continue.
        // Return true to stop. A requested stop does not create a convergence certificate.
        const Callback progress(Callback::ValueFunction([](const Value& args) {
            const auto iteration = args[std::size_t{0}];
            std::cout << "Iteration " << iteration["iteration"].as_uint() << ", objective "
                      << iteration["objective_value"].as_real() << '\n';
            return Value(false);
        }));

        // Controls are ordinary records. Native code owns all defaults and unknown-key checks.
        auto options = Value::record();
        options.set("max_iterations", 400).set("gradient_tolerance", 1e-7);
        options.set("retain_history", true);
        const LBFGS solver(options);
        const auto result = solver.minimize(objective, {-1.2, 1}, bounds, gradient.value(), progress.value());

        // Read termination and evidence separately. A completed C call alone proves no optimality claim.
        const auto point = result["point"].as_real_array();
        std::cout << std::setprecision(12) << "Point: " << point.data[0] << ", " << point.data[1] << '\n';
        std::cout << "Status: " << result["status"].as_text() << '\n';
        std::cout << "Solver status: " << result["solver_status"].as_text() << '\n';
        std::cout << "Message: " << result["message"].as_text() << '\n';
        std::cout << "Success: " << std::boolalpha << result["success"].as_bool()
                  << ", feasible: " << result["feasible"].as_bool() << '\n';
        const auto stationarity = result["projected_gradient_norm"].optional_real();
        if (stationarity) {
            std::cout << "Projected gradient norm: " << *stationarity << '\n';
        } else {
            std::cout << "Projected gradient norm: unavailable\n";
        }
        std::cout << "Retained history records: " << result["history"].size() << '\n';
        std::cout << "Elapsed seconds: " << result["elapsed_seconds"].as_real() << '\n';

        // Convergence establishes local first-order box stationarity under native assumptions.
        // Inspect result["counts"] and result["history"] in a debugger for the complete evidence.
        // Omit gradient.value() above to study the native bounded finite-difference path.
        return 0;
    } catch (const designopt::Error& error) {
        std::cerr << "Binding status " << error.status() << ": " << error.what() << '\n';
        return 1;
    } catch (const std::exception& error) {
        // Original standard callback exceptions arrive here with their original dynamic type.
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        // Non-standard host exceptions also retain their identity. They never unwind through C.
        std::cerr << "A non-standard host exception escaped the example.\n";
        return 1;
    }
}
