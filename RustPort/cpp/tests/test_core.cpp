// Core behavior candidates. Root builds and runs this executable after integration.
#include <designopt/designopt.hpp>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace designopt;

// Exercise native box states, batched scalar volumes, and strict scalar rejection.
static void box_geometry_and_scalar_domains() {
    auto box = new_object("DesignBox", Args{}.pos(Value::real_array(std::vector<double>{0.0, 2.0}, {2})).pos(Value::real_array(std::vector<double>{2.0, 2.0}, {2})));
    assert(box.method("dimension").as_uint() == 2);
    auto rows = call("sample_box", Args{}.pos(box).pos(std::uint64_t{3}).kw("seed", std::uint64_t{17})).as_real_array();
    assert((rows.shape == std::vector<std::size_t>{3, 2}));
    for (std::size_t row = 0; row < 3; ++row) { assert(rows.data[2 * row + 1] == 2.0); }
    auto volumes = call("box_volumes", Args{}.pos(Value::real_array(std::vector<double>{0.0, 2.0, 1.0, 3.0}, {2, 2})).pos(Value::real_array(std::vector<double>{2.0, 4.0, 1.0, 5.0}, {2, 2}))).as_real_array();
    assert((volumes.data == std::vector<double>{4.0, 0.0}));
    bool rejected = false;
    try { call("sample_box", Args{}.pos(box).pos(1.5)); } catch (const Error&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { call("box_measure_volume", Args{}.pos(box).pos(true)); } catch (const Error&) { rejected = true; }
    assert(rejected);
}

// Retain inactive deficits and distinguish unavailable groups from available empty groups.
static void conversion_and_unavailable_groups() {
    const double nan = std::nan("");
    auto policy = Value::record().set("lower_limit", nan).set("upper_limit", nan);
    auto prepared = new_object("PreparedDeficitConversion", Args{}.pos(policy));
    auto result = prepared.method("convert", Args{}.pos(Value::real_array(std::vector<double>{1.0}, {1, 1})));
    auto deficits = result[std::size_t{0}].as_real_array();
    assert(std::isinf(deficits.data[0]) && deficits.data[0] < 0.0);
    auto absent = new_object("MappingResult", Args{}.pos(std::uint64_t{2}));
    assert(absent.method("performance").is_none());
    auto empty = new_object("MappingResult", Args{}.pos(std::uint64_t{2}).pos(Value::real_array(std::vector<double>{}, {2, 0})));
    assert(!empty.method("performance").is_none());
    assert((empty.method("performance").as_real_array().shape == std::vector<std::size_t>{2, 0}));
}

// A scoped stencil model request preserves original host exception identity.
static void callback_identity_and_scoped_stencil_model() {
    auto marker = std::make_shared<int>(17);
    int calls = 0;
    Callback model(Callback::Function([&](const Value&, Scope&) -> Value { ++calls; throw marker; }));
    Callback adapter(Callback::Function([](const Value& positional, Scope& scope) -> Value {
        return scope.request("model", positional[std::size_t{1}]);
    }));
    bool original = false;
    try {
        call("differentiate_stencil", Args{}.pos(Value::real_array(std::vector<double>{1.0}, {1, 1})).pos(model.value()).kw("adapter", adapter.value()));
    } catch (const std::shared_ptr<int>& error) { original = error == marker; }
    assert(original && calls == 1);
}

// Run independent source-owned behavioral cases. No global warning or random state changes.
int main() {
    box_geometry_and_scalar_domains();
    conversion_and_unavailable_groups();
    callback_identity_and_scoped_stencil_model();
}
