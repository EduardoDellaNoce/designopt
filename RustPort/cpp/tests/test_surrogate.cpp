// Native surrogate behavior through the generic C++17 wrapper.
// Private source only. Root runs this executable after integration.
#include <designopt/designopt.hpp>
#include <cassert>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

// Exercise native fitting, unavailable uncertainty, scalar domains, diagnostics, and host exception identity.
int main() {
    using namespace designopt;
    auto model = new_object("Surrogate", Args{});
    model.method("fit", Args{}.pos(Value::real_array({0.0, 1.0, 2.0}, {3, 1})).pos(Value::real_array({1.0, 3.0, 5.0}, {3, 1})));
    auto prediction = model.method("predict", Args{}.pos(Value::real_array({1.5}, {1, 1}))).as_object();
    const auto mean = prediction.method("mean").as_real_array();
    assert(mean.shape == std::vector<std::size_t>({1, 1}));
    assert(std::abs(mean.data[0] - 4.0) < 1e-10);
    assert(prediction.method("standard_deviation").is_none());
    assert(model.method("diagnostics")["accepted_rows"].as_uint() == 3);
    bool rejected = false;
    try { call("expected_improvement", Args{}.pos(Value(prediction)).pos(0).pos(true)); }
    catch (const Error&) { rejected = true; }
    assert(rejected);
    auto bounds = new_object("DesignBox", Args{}.pos(Value::real_array({0.0})).pos(Value::real_array({1.0})));
    const auto token = std::make_shared<int>(17);
    int calls = 0;
    Callback fail(Callback::Function([&](const Value&, Scope&) -> Value { ++calls; throw token; }));
    bool identical = false;
    try { call("optimize_acquisition", Args{}.pos(fail.value()).pos(Value(bounds)).pos(Value::real_array({0.5}, {1, 1}))); }
    catch (const std::shared_ptr<int>& error) { identical = error == token; }
    assert(identical && calls == 1);
    return 0;
}
