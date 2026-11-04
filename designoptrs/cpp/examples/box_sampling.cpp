// Learn native box geometry and copied row-major arrays through the C++17 facade.
// Build after facade generation. Run as a console program; no Python or GUI is involved.
#include <designopt/operations.hpp>
#include <iomanip>

/// Construct a two-variable domain, draw reproducible rows, and inspect copied native geometry.
int main() {
    try {
        using namespace designopt;
        require_abi();

        // Bounds are finite vectors. Equal endpoints define a fixed coordinate.
        // This second coordinate stays exactly 3 in every generated sample.
        DesignBox domain(std::vector<double>{-1, 3}, std::vector<double>{2, 3});

        // The native registry binds two positional inputs and one named option.
        // The seed selects a native random stream. C++ does not generate samples.
        const auto samples = sample_box(domain, 5, kw("seed", 17)).as_real_array();
        std::cout << "Rows: " << samples.shape[0] << ", coordinates: " << samples.shape[1] << '\n';
        for (std::size_t row = 0; row < samples.shape[0]; ++row) {
            std::cout << std::setprecision(8) << samples.data[row * samples.shape[1]] << ", "
                      << samples.data[row * samples.shape[1] + 1] << '\n';
        }

        // Array properties and method results own copies. They outlive temporary wrappers.
        const auto membership = domain.contains(Value(samples)).as_bool_array();
        std::cout << "Inclusive membership: ";
        for (auto inside : membership.data) {
            std::cout << (inside ? "inside " : "outside ");
        }
        std::cout << "\nVolume: " << domain.volume().as_real() << '\n';

        // A fixed coordinate gives zero geometric volume. It remains a valid domain.
        // Change the upper second endpoint above to 4, rebuild, and compare the results.
        return 0;
    } catch (const designopt::Error& error) {
        std::cerr << "Binding status " << error.status() << ": " << error.what() << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
