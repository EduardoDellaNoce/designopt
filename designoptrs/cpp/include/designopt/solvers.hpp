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
    /// Minimize the merit of options["evaluation"] (default: the raw objective) subject to host constraints.
    /// constraints returns ConstraintResiduals, [inequality, equality], or a record with these keys; inequalities
    /// are feasible at or below zero. The tolerances are None or one nonnegative value per residual, and
    /// nonfinite_policy is "error" or "reject". A supplied gradient is the merit gradient. feasible, success,
    /// status, and constraint_violation come from the residuals of the returned design.
    Value minimize_with_constraints(const Callback& objective, const Callback& constraints,
                                   const std::vector<double>& initial_point, const Object& bounds,
                                   Value gradient = Value::none(), Value progress = Value::none(),
                                   Value inequality_tolerances = Value::none(),
                                   Value equality_tolerances = Value::none(),
                                   const std::string& nonfinite_policy = "error") const {
        Args args;
        args.pos(objective.value()).pos(Value::real_array(initial_point)).pos(Value(bounds));
        args.kw("options", options_).kw("gradient", std::move(gradient)).kw("progress", std::move(progress));
        args.kw("constraints", constraints.value())
            .kw("inequality_tolerances", std::move(inequality_tolerances))
            .kw("equality_tolerances", std::move(equality_tolerances))
            .kw("nonfinite_policy", Value(nonfinite_policy));
        return call("limited_memory_bfgs", args);
    }
private:
    Value options_;
};

} // namespace designopt
#endif
