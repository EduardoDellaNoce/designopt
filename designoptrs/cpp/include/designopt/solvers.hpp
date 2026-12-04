#ifndef DESIGNOPT_CPP_SOLVERS_HPP
#define DESIGNOPT_CPP_SOLVERS_HPP

#include <designopt/designopt.hpp>

namespace designopt {

/// Keep one set of limited-memory BFGS options for repeated solves with the native
/// "limited_memory_bfgs" operation. BFGS means Broyden-Fletcher-Goldfarb-Shanno.
/// The native operation documents the method, its options, and its result fields.
/// This class performs no numerical work.
class LBFGS {
public:
    /// Store a record of option overrides. An omitted option keeps its native default.
    /// An options value that is not a record raises TypeError.
    explicit LBFGS(Value options = Value::record()) : options_(std::move(options)) {
        if (options_.kind() != DOPT_RECORD) {
            throw TypeError("LBFGS options must be a record");
        }
    }
    /// Return the complete native default options record. C++ keeps no copy of the defaults.
    static Value defaults() { return call("limited_memory_bfgs_defaults"); }
    /// Return a copy of this solver's option overrides.
    Value options() const { return options_; }
    /// Minimize a scalar objective from a rank-one initial point inside bounds (a PointBounds or DesignBox object).
    /// objective returns a finite scalar. gradient is None (finite differences) or a callback that returns the gradient vector.
    /// progress is None or a callback that receives each iteration record and returns a bool: true stops the run.
    /// The result record holds the status, counts, history, and optional evidence.
    /// Convergence means local first-order stationarity on the box. It does not certify global optimality.
    Value minimize(const Callback& objective, const std::vector<double>& initial_point, const Object& bounds,
                   Value gradient = Value::none(), Value progress = Value::none()) const {
        Args args;
        args.pos(objective.value()).pos(Value::real_array(initial_point)).pos(Value(bounds));
        args.kw("options", options_).kw("gradient", std::move(gradient)).kw("progress", std::move(progress));
        return call("limited_memory_bfgs", args);
    }
    /// Minimize the merit of options["evaluation"] subject to host constraints, with the arguments of minimize().
    /// The default merit is the raw objective. A supplied gradient is the merit gradient.
    /// constraints returns ConstraintResiduals, [inequality, equality], or a record with these keys.
    /// A residual is feasible when an inequality is at most its tolerance, or an equality is within its tolerance of zero.
    /// A tolerance argument is None or holds one finite nonnegative value per residual row of its family.
    /// With both None, every row uses the native default tolerance. With one None, that family has no rows.
    /// nonfinite_policy "error" raises on a nonfinite objective or residual. "reject" treats a +inf objective or
    /// inequality, or an infinite equality, as a rejected design and a -inf inequality as inactive;
    /// NaN and a -inf objective still raise.
    /// feasible, success, status, and constraint_violation come from the residuals of the returned design.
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
