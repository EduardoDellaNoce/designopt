// Point behavior over the public C++ API.
#include <designopt/designopt.hpp>
#include <designopt/solvers.hpp>
#include <cassert>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

using designopt::Args;
using designopt::Callback;
using designopt::Scope;
using designopt::Value;

/// Run strict scalar, unavailable-result, counted-scope, and original-exception behavior checks.
int main() {
    const auto bounds = designopt::new_object("PointBounds", Args{}
        .pos(Value::real_array({-2.0}, {1})).pos(Value::real_array({2.0}, {1})));
    std::size_t calls = 0;
    Callback objective(Callback::Function([&](const Value& args, Scope&) {
        ++calls;
        const auto point = args[std::size_t{0}].as_real_array();
        return Value(point.data[0] * point.data[0]);
    }));
    auto zero = Value::record(); zero.set("max_evaluations", Value(0));
    auto output = designopt::call("limited_memory_bfgs", Args{}
        .pos(Value(objective)).pos(Value::real_array({1.0}, {1})).pos(Value(bounds)).kw("options", zero));
    assert(calls == 0);
    assert(output["feasible"].is_none());
    assert(output["objective_value"].is_none());
    assert(output["status"].as_text() == "max_evaluations");
    assert(output["counts"]["total"].as_uint() == 0);

    auto invalid = Value::record(); invalid.set("gradient_tolerance", Value(true));
    bool rejected = false;
    try {
        (void)designopt::call("limited_memory_bfgs", Args{}
            .pos(Value(objective)).pos(Value::real_array({1.0}, {1})).pos(Value(bounds)).kw("options", invalid));
    } catch (const designopt::TypeError&) { rejected = true; }
    assert(rejected && calls == 0);

    Callback gradient(Callback::Function([](const Value&, Scope& scope) {
        for (const double x : {0.5, 0.25}) {
            auto observation = scope.request("point.objective", Value::real_array({x}, {1}));
            if (observation.is_none()) { return Value::none(); }
        }
        return Value::real_array({2.0}, {1});
    }));
    auto cap = Value::record(); cap.set("max_evaluations", Value(2));
    output = designopt::call("limited_memory_bfgs", Args{}
        .pos(Value(objective)).pos(Value::real_array({1.0}, {1})).pos(Value(bounds))
        .kw("options", cap).kw("gradient", Value(gradient)));
    assert(calls == 2);
    assert(output["status"].as_text() == "max_evaluations");
    assert(output["counts"]["objective"].as_uint() == 2);

    const auto identity = std::make_shared<int>(41);
    struct Failure : std::runtime_error {
        std::shared_ptr<int> identity;
        explicit Failure(std::shared_ptr<int> input) : std::runtime_error("point objective failure"), identity(std::move(input)) {}
    };
    Callback failure(Callback::Function([&](const Value&, Scope&) -> Value { throw Failure(identity); }));
    bool preserved = false;
    try {
        (void)designopt::call("limited_memory_bfgs", Args{}
            .pos(Value(failure)).pos(Value::real_array({1.0}, {1})).pos(Value(bounds)));
    } catch (const Failure& error) { preserved = error.identity == identity; }
    assert(preserved);

    const auto move_box = designopt::new_object("DesignBox", Args{}
        .pos(Value::real_array({-1.0}, {1})).pos(Value::real_array({1.0}, {1})));
    const auto problem = designopt::new_object("MmaSubproblem", Args{}
        .pos(Value::real_array({0.0}, {1})).pos(Value::real_array({1.0}, {1, 1}))
        .pos(Value::real_array({1.0}, {1, 1})).pos(Value::real_array({0.0}, {1}))
        .pos(Value::real_array({-2.0}, {1})).pos(Value::real_array({2.0}, {1})).pos(Value(move_box)));
    Callback mma_solver(Callback::Function([](const Value& args, Scope& scope) {
        assert(args.size() == 4);
        for (const std::size_t index : {std::size_t{0}, std::size_t{3}}) {
            const auto observation = scope.invoke_callback(args[index], Value::list().push(args[std::size_t{1}]));
            assert(observation.kind() == DOPT_REAL_ARRAY);
        }
        auto selected = Value::list(); selected.push(args[std::size_t{1}]).push(Value::none());
        return selected;
    }));
    const auto mma = designopt::call("mma_subproblem", Args{}.pos(Value(problem)).kw("solver", Value(mma_solver)));
    assert(mma["success"].is_none());
    assert(mma["iterations"].is_none());
    assert(mma["residual_norm"].is_none());

    // The facade forwards host constraints; the residuals of x >= 0.5 qualify the returned design.
    // Regression: the hand-written LBFGS facade cannot reach the constraints route of limited_memory_bfgs.
    Callback lower_limit(Callback::Function([](const Value& args, Scope&) {
        const auto point = args[std::size_t{0}].as_real_array();
        auto residuals = Value::list();
        residuals.push(Value::real_array({0.5 - point.data[0]}, {1})).push(Value::real_array({}, {0}));
        return residuals;
    }));
    const designopt::LBFGS solver;
    const auto constrained = solver.minimize_with_constraints(objective, lower_limit, {1.0}, bounds);
    assert(constrained["feasible"].kind() == DOPT_BOOL);
    assert(constrained["constraint_violation"].kind() == DOPT_REAL);
    assert(constrained["constraint_violation"].as_real() >= 0.0);
    return 0;
}
