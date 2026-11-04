#ifndef DESIGNOPT_CPP_SOLVERS_HPP
#define DESIGNOPT_CPP_SOLVERS_HPP

#include <designopt/designopt.hpp>

namespace designopt {

/// Keep named limited-memory BFGS controls for repeated native box-constrained solves.
/// BFGS means Broyden-Fletcher-Goldfarb-Shanno. This facade performs no numerical steps.
class LBFGS {
public:
    /// Store a record of native option overrides. Omitted fields keep native defaults.
    explicit LBFGS(Value options = Value::record()) : options_(std::move(options)) {
        if (options_.kind() != DOPT_RECORD) {
            throw TypeError("LBFGS options must be a record");
        }
    }
    /// Fetch the complete current native defaults without duplicating them in C++.
    static Value defaults() { return call("limited_memory_bfgs_defaults"); }
    /// Return an owned copy of this solver's option overrides.
    Value options() const { return options_; }
    /// Minimize a scalar objective from a rank-one point inside native PointBounds or DesignBox.
    /// objective returns finite scalars. gradient may return a vector; progress returns a strict Boolean stop request.
    /// Missing gradient and progress values are None. Results preserve termination, counts, history, and optional evidence.
    /// Native projected BFGS supplies local first-order evidence. It does not certify global optimality.
    Value minimize(const Callback& objective, const std::vector<double>& initial_point, const Object& bounds,
                   Value gradient = Value::none(), Value progress = Value::none()) const {
        Args args;
        args.pos(objective.value()).pos(Value::real_array(initial_point)).pos(Value(bounds));
        args.kw("options", options_).kw("gradient", std::move(gradient)).kw("progress", std::move(progress));
        return call("limited_memory_bfgs", args);
    }
private:
    Value options_;
};

} // namespace designopt
#endif
