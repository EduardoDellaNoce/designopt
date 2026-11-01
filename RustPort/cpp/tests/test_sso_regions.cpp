// Native SSO/region wrapper behavior. Root builds and runs this after Wave 1 integration.
#include <designopt/designopt.hpp>
#include <cassert>
#include <cstdint>
#include <memory>
#include <vector>

using namespace designopt;

/// Qualify native factory dispatch, actual work admission, missing evidence, and host exception identity.
int main() {
    const auto domain = new_object("DesignBox", Args{}.pos(Value::real_array(std::vector<double>{0.0})).pos(Value::real_array(std::vector<double>{1.0})));
    const auto region = call("CandidateRegion.box_region", Args{}.pos(Value(domain))).as_object();
    const auto measure = call("estimate_region_measure", Args{}.pos(Value(region)));
    assert(measure["exact"].as_bool());
    assert(measure["value"].as_real() == 1.0);
    assert(measure["inside_count"].is_none());
    const auto classification = region.method("classify", Args{}.pos(Value::real_array(std::vector<double>{0.0, 0.5, 1.5}, {3, 1})));
    const auto labels = classification["is_inside"].as_bool_array();
    assert(labels.data == std::vector<std::uint8_t>({1, 1, 0}));

    std::size_t calls = 0;
    Callback leaf(Callback::Function([&](const Value& positional, Scope&) -> Value {
        ++calls;
        const auto samples = positional[std::size_t{0}].as_real_array();
        const auto rows = samples.shape[0];
        return Value(new_object("DesignEvaluation", Args{}.pos(Value::real_array(std::vector<double>(rows, -1.0), {rows, 1}))));
    }));
    const auto evaluator = call("NativeEvaluator.leaf", Args{}.pos(leaf.value())).as_object();
    const auto completed = evaluator.method("evaluate", Args{}.pos(Value::real_array(std::vector<double>{0.5}, {1, 1})));
    assert(calls == 1);
    assert(completed.as_object().class_name() == "DesignEvaluation");

    auto defaults = call("component_sso_defaults");
    assert(defaults["trimming"]["passes"].as_text() == "reduced");
    assert(defaults["trimming"]["order"].as_text() == "score-ascending-then-descending");

    struct OriginalFailure { std::shared_ptr<int> identity; };
    auto identity = std::make_shared<int>(17);
    std::size_t failure_calls = 0;
    Callback failing(Callback::Function([&](const Value&, Scope&) -> Value {
        ++failure_calls;
        throw OriginalFailure{identity};
    }));
    const auto failing_evaluator = call("NativeEvaluator.leaf", Args{}.pos(failing.value())).as_object();
    bool caught = false;
    try {
        (void)failing_evaluator.method("evaluate", Args{}.pos(Value::real_array(std::vector<double>{0.5}, {1, 1})));
    } catch (const OriginalFailure& error) {
        caught = error.identity == identity;
    }
    assert(caught && failure_calls == 1);
    auto observations = Value::list(); observations.push(2.0); observations.push(Value::none());
    const auto statistics = call("descriptive_statistics", Args{}.pos(observations));
    assert(statistics["sample_variance"].is_none());
    assert(statistics["missing"].as_uint() == 1);
}
