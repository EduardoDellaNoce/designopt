// Protect the C++ binding's ownership, exact transport, and callback failure behavior.
// Family tests own their mathematical operations. This executable uses only small native fixtures.
#include <designopt/operations.hpp>
#include <cassert>
#include <limits>
#include <cstring>

#ifdef NDEBUG
#error "Build plain-assert DesignOptRs tests without NDEBUG."
#endif

namespace {
using namespace designopt;

/// Require the expected failure category from one action. Never accept an unrelated exception.
template<class E, class F>
void expect_category(F&& action) {
    bool caught = false;
    try {
        action();
    } catch (const E&) {
        caught = true;
    }
    assert(caught);
}

/// Copy a double's exact representation without changing NaN payloads or signed zero.
std::uint64_t real_bits(double input) {
    static_assert(sizeof(double) == sizeof(std::uint64_t), "test requires the ABI's binary64 real");
    std::uint64_t output = 0;
    std::memcpy(&output, &input, sizeof(output));
    return output;
}

/// Keep None, signed zero, NaN payloads, infinities, and extra record fields through native transport.
/// Also protect `contains`: a stored None is present, and a missing key gives false instead of an error.
void transport_keeps_unavailable_and_nonfinite_values() {
    const std::uint64_t payload = UINT64_C(0x7ff8000000000042);
    double nan = 0;
    std::memcpy(&nan, &payload, sizeof(nan));
    auto input = Value::record();
    input.set("unavailable", std::nullopt).set("nan", nan).set("negative_zero", -0.0);
    input.set("infinity", (std::numeric_limits<double>::infinity)());
    input.set("future_field", std::string("retained\0text", 13));
    const auto output = call("_bridge_identity", Args{}.pos(input));
    assert(!output["unavailable"].optional_real());
    assert(output["nan"].optional_real().has_value());
    assert(real_bits(output["nan"].as_real()) == payload);
    assert(real_bits(output["negative_zero"].as_real()) == real_bits(-0.0));
    assert(std::isinf(output["infinity"].as_real()));
    assert(output["future_field"].as_text() == std::string("retained\0text", 13));
    assert(output.keys() == input.keys());
    // A stored None is a present key; a missing key is absent, not an error.
    assert(output.contains("unavailable"));
    assert(!output.contains("absent_field"));
    expect_category<TypeError>([] { (void)Value::list().contains("unavailable"); });
}

/// Reject Boolean numeric coercion, floating integers, and signed or unsigned range loss.
void scalar_reads_check_kinds_and_ranges() {
    assert(Value(true).as_bool());
    expect_category<TypeError>([] { (void)Value(true).as_real(); });
    expect_category<TypeError>([] { (void)Value(1).as_bool(); });
    expect_category<TypeError>([] { (void)Value(1.0).as_int(); });
    expect_category<TypeError>([] { (void)Value(-1).as_uint(); });
    expect_category<TypeError>([] { (void)Value(256).as<std::uint8_t>(); });
    expect_category<TypeError>([] { (void)Value((std::numeric_limits<std::uint64_t>::max)()).as_int(); });
    assert(Value((std::numeric_limits<std::uint64_t>::max)()).as_uint() == (std::numeric_limits<std::uint64_t>::max)());
    assert(Value(std::optional<double>{}).is_none());
    assert(Value(std::optional<double>{2.0}).optional_real() == 2.0);
}

/// Keep logical row-major indices, rank zero, zero extents, Boolean bytes, and large indices.
void typed_arrays_preserve_rank_and_logical_order() {
    const std::vector<double> column_major{1, 4, 2, 5, 3, 6};
    const auto output = Value::real_array(RealView(column_major), {2, 3}, {1, 2}).as_real_array();
    assert((output.shape == std::vector<std::size_t>{2, 3}));
    assert((output.data == std::vector<double>{1, 2, 3, 4, 5, 6}));
    const auto scalar = Value::real_array(std::vector<double>{4}, {}).as_real_array();
    assert(scalar.shape.empty() && scalar.data == std::vector<double>{4});
    const auto empty = Value::real_array(std::vector<double>{}, {2, 0, 3}).as_real_array();
    assert((empty.shape == std::vector<std::size_t>{2, 0, 3}) && empty.data.empty());
    assert((Value::bool_array(std::vector<std::uint8_t>{0, 1}).as_bool_array().data == std::vector<std::uint8_t>{0, 1}));
    const auto large = (std::numeric_limits<std::uint64_t>::max)();
    assert(Value::index_array(std::vector<std::uint64_t>{large}).as_index_array().data[0] == large);
    expect_category<InvalidInput>([] { (void)Value::bool_array(std::vector<std::uint8_t>{2}); });
    expect_category<InvalidInput>([] { (void)Value::real_array(std::vector<double>{1}, {2}); });
    expect_category<InvalidInput>([] { (void)Value::real_array(RealView(nullptr, 0), {1}); });
}

/// Keep copied children and object references alive after their original wrappers change ownership.
void copies_and_moves_keep_owned_results_alive() {
    Value child = Value::none();
    {
        auto record = Value::record();
        record.set("answer", 42);
        child = record["answer"];
        auto moved = std::move(record);
        assert(!record.has_handle());
        assert(moved["answer"].as_int() == 42);
        moved = std::move(moved);
        assert(moved["answer"].as_int() == 42);
    }
    assert(child.as_int() == 42);
    DesignBox box(std::vector<double>{-2}, std::vector<double>{3});
    Object copy = box;
    Object moved = std::move(copy);
    assert(!copy.has_handle());
    assert(moved.class_name() == "DesignBox");
    auto object_value = Value(moved);
    auto retained = object_value.as_object();
    assert(retained.method("volume").as_real() == 5.0);
}

/// Release host user data once when failed container insertion consumes its callback value.
void rejected_insertions_consume_owned_callbacks() {
    int releases = 0;
    auto record = Value::record();
    record.set("duplicate", 0);
    auto item = [&releases] {
        auto lifetime = std::shared_ptr<int>(new int(0), [&releases](int* data) {
            ++releases;
            delete data;
        });
        Callback callback(Callback::ValueFunction([lifetime](const Value&) { return Value::none(); }));
        return callback.value();
    }();
    expect_category<InvalidInput>([&] { record.set("duplicate", std::move(item)); });
    assert(!item.has_handle());
    assert(releases == 1);
    assert(record["duplicate"].as_int() == 0);
}

/// Keep strict argument errors native. A completed binding call must not hide malformed solver options.
void argument_errors_keep_native_categories() {
    expect_category<Unsupported>([] { (void)call("operation_that_does_not_exist"); });
    expect_category<InvalidInput>([] { (void)Args{}.kw("seed", 0).pos(1); });
    const auto objective = Callback::scalar([](RealView x) { return x[0] * x[0]; });
    PointBounds bounds(std::vector<double>{-2}, std::vector<double>{2});
    auto options = Value::record();
    options.set("unknown_cpp_option", true);
    bool caught = false;
    try {
        (void)limited_memory_bfgs(objective, std::vector<double>{1}, bounds, kw("options", options));
    } catch (const InvalidInput& error) {
        caught = true;
        assert(std::string(error.what()) == "unknown point option: unknown_cpp_option");
    }
    assert(caught);
}

/// Rethrow the first non-standard host failure with its tag and shared payload after native callback failure.
void callback_failures_rethrow_the_original_exception() {
    struct Marker final { int code; std::shared_ptr<const int> payload; };
    const auto payload = std::make_shared<const int>(17);
    const auto original = std::make_exception_ptr(Marker{73, payload});
    int calls = 0;
    const auto failing = Callback::scalar([&](RealView) -> double {
        ++calls;
        std::rethrow_exception(original);
    });
    PointBounds bounds(std::vector<double>{-2}, std::vector<double>{2});
    bool caught = false;
    try {
        (void)limited_memory_bfgs(failing, std::vector<double>{1}, bounds);
    } catch (const Marker& error) {
        caught = true;
        assert(error.code == 73 && error.payload == payload && *error.payload == 17);
    }
    assert(caught && calls == 1);
}

/// Expire copied scopes and count derivative probes through the original native objective.
void callback_scopes_expire_after_native_probe_use() {
    std::optional<Scope> saved;
    int objective_calls = 0;
    const auto objective = Callback::scalar([&](RealView x) {
        ++objective_calls;
        return x[0] * x[0];
    });
    const Callback gradient(Callback::Function([&](const Value& args, Scope& scope) {
        saved = scope;
        const auto point = args[std::size_t{0}];
        const auto probe = scope.request("point.objective", point).as_real();
        assert(std::isfinite(probe));
        return Value::real_array(std::vector<double>{2 * point.as_real_array().data[0]});
    }));
    PointBounds bounds(std::vector<double>{-2}, std::vector<double>{2});
    const auto result = limited_memory_bfgs(objective, std::vector<double>{1}, bounds, kw("gradient", gradient));
    assert(result["status"].as_text() == "converged");
    assert(saved && !saved->is_active());
    expect_category<AbiMisuse>([&] { (void)saved->request("point.objective", Value::real_array(std::vector<double>{0})); });
    assert(objective_calls > 1);
}

/// Keep a failed counted probe latched even if the derivative callback catches that original exception.
void caught_probe_exceptions_remain_latched_for_the_outer_call() {
    const auto original = std::make_exception_ptr(91);
    int calls = 0;
    const auto objective = Callback::scalar([&](RealView x) {
        if (++calls > 1) {
            std::rethrow_exception(original);
        }
        return x[0] * x[0];
    });
    const Callback gradient(Callback::Function([&](const Value& args, Scope& scope) {
        try {
            (void)scope.request("point.objective", args[std::size_t{0}]);
        } catch (const int& error) {
            assert(error == 91);
        }
        return Value::real_array(std::vector<double>{0});
    }));
    PointBounds bounds(std::vector<double>{-2}, std::vector<double>{2});
    bool caught = false;
    try {
        (void)limited_memory_bfgs(objective, std::vector<double>{1}, bounds, kw("gradient", gradient));
    } catch (const int& error) {
        caught = true;
        assert(error == 91);
    }
    assert(caught && calls == 2);
}

/// Check native Rosenbrock termination and candidate quality without interpreting ABI success as convergence.
void native_rosenbrock_status_and_candidate_agree() {
    const auto objective = Callback::scalar([](RealView x) {
        const auto valley = x[1] - x[0] * x[0];
        const auto offset = 1 - x[0];
        return 100 * valley * valley + offset * offset;
    });
    const Callback gradient(Callback::ValueFunction([](const Value& args) {
        const auto x = args[std::size_t{0}].as_real_array().data;
        return Value::real_array(std::vector<double>{-400 * x[0] * (x[1] - x[0] * x[0]) + 2 * (x[0] - 1), 200 * (x[1] - x[0] * x[0])});
    }));
    PointBounds bounds(std::vector<double>{-3, -3}, std::vector<double>{3, 3});
    auto options = Value::record();
    options.set("max_iterations", 500).set("gradient_tolerance", 1e-7).set("retain_history", true);
    const auto result = limited_memory_bfgs(objective, std::vector<double>{-1.2, 1}, bounds, kw("options", options), kw("gradient", gradient));
    assert(result["status"].as_text() == "converged");
    assert(result["success"].as_bool() && result["feasible"].as_bool());
    const auto point = result["point"].as_real_array().data;
    assert(std::abs(point[0] - 1) < 1e-4 && std::abs(point[1] - 1) < 1e-4);
    const auto stationarity = result["projected_gradient_norm"].optional_real();
    // Native convergence scales this tolerance by initial stationarity. Do not invent an absolute threshold here.
    assert(stationarity && std::isfinite(*stationarity) && *stationarity >= 0);
    assert(result["history"].size() != 0);
}

/// Retain exact pure evidence after native values die and move the binding exception to another host thread.
void copied_error_data_outlives_native_handles() {
    const std::uint64_t payload = UINT64_C(0x7ff8000000000042);
    double nan = 0;
    std::memcpy(&nan, &payload, sizeof(nan));
    std::exception_ptr retained;
    {
        auto source = Value::record();
        source.set("schema", "designopt.error-details/1").set("unavailable", std::nullopt);
        source.set("nan", nan).set("negative_zero", -0.0).set("infinity", (std::numeric_limits<double>::infinity)());
        source.set("matrix", Value::real_array(std::vector<double>{nan, -0.0}, {1, 2}));
        source.set("flags", Value::bool_array(std::vector<std::uint8_t>{0, 1}));
        source.set("indices", Value::index_array(std::vector<std::uint64_t>{(std::numeric_limits<std::uint64_t>::max)()}));
        source.set("future_field", Value::list().push("retained"));
        retained = std::make_exception_ptr(EvaluationError("copied pure fixture", source.to_plain()));
    }
    PlainValue copied;
    std::thread worker([&] {
        try {
            std::rethrow_exception(retained);
        } catch (const EvaluationError& error) {
            assert(error.status() == DOPT_EVALUATION_ERROR);
            assert(std::string(error.what()) == "copied pure fixture");
            copied = error.details();
        }
    });
    worker.join();
    assert(copied["unavailable"].is_none());
    assert(copied["nan"].optional_real().has_value());
    assert(real_bits(copied["nan"].as_real()) == payload);
    assert(real_bits(copied["negative_zero"].as_real()) == real_bits(-0.0));
    assert(std::isinf(copied["infinity"].as_real()));
    const auto& matrix = copied["matrix"].as_real_array();
    assert((matrix.shape == std::vector<std::size_t>{1, 2}));
    assert(real_bits(matrix.data[0]) == payload && real_bits(matrix.data[1]) == real_bits(-0.0));
    assert((copied["flags"].as_bool_array().data == std::vector<std::uint8_t>{0, 1}));
    assert(copied["indices"].as_index_array().data[0] == (std::numeric_limits<std::uint64_t>::max)());
    assert(copied["future_field"][std::size_t{0}].as_text() == "retained");
    assert(EvaluationError("no evidence").details().is_none());
    DesignBox box(std::vector<double>{0}, std::vector<double>{1});
    expect_category<TypeError>([&] { (void)Value(box).to_plain(); });
}

/// Build a one-bar mechanism without a rigid solution. Analysis rejects it with truss_rejection evidence.
Object rejected_truss_model() {
    auto connectivity = Value::list();
    auto bar = Value::list();
    bar.push(std::uint64_t{0});
    bar.push(std::uint64_t{1});
    connectivity.push(bar);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return new_object("TrussModel", Args{}
        .pos(Value::real_array(std::vector<double>{0.0, 0.0, 1.0, 0.0}, {2, 2}))
        .pos(connectivity)
        .pos(1.0)
        .pos(1.0)
        .pos(Value::real_array(std::vector<double>{0.0, 0.0, 0.0, 1.0}, {2, 2}))
        .pos(Value::real_array(std::vector<double>{0.0, 0.0, nan, nan}, {2, 2})));
}

/// Copy real native error evidence, keep it after release, and clear only this thread's operation snapshot.
void native_error_details_are_copied_and_reset_by_the_next_outer_call() {
    std::size_t calls = 0;
    const auto original = std::make_exception_ptr(67);
    const Callback forbidden(Callback::Function([&](const Value&, Scope&) -> Value {
        ++calls;
        std::rethrow_exception(original);
    }));
    const auto leaf = call("NativeEvaluator.leaf", Args{}.pos(forbidden.value())).as_object();
    PlainValue copied;
    {
        const auto mechanism = rejected_truss_model();
        bool caught = false;
        try {
            (void)call("analyze_truss", Args{}.pos(Value(mechanism)));
        } catch (const EvaluationError& error) {
            copied = error.details();
            caught = true;
            assert(last_error_details()["schema"].as_text() == copied["schema"].as_text());
        }
        assert(caught && calls == 0);
    }
    assert(copied["schema"].as_text() == "designopt.error-details/1");
    assert(copied["truss_rejection"].as_bool());
    bool other_thread_empty = false;
    std::thread observer([&] { other_thread_empty = last_error_details().is_none(); });
    observer.join();
    assert(other_thread_empty);
    assert(last_error_details()["truss_rejection"].as_bool());
    (void)call("_bridge_version");
    assert(last_error_details().is_none());
    assert(copied["truss_rejection"].as_bool());
    bool preserved = false;
    try {
        (void)leaf.method("evaluate", Args{}.pos(Value::real_array(std::vector<double>{0.5}, {1, 1})));
    } catch (const int& error) {
        preserved = error == 67;
    }
    assert(preserved && calls == 1);
    assert(last_error_details().is_none());
}

/// Preserve an arbitrary original host exception and expose its native region annotation without wrapping that exception.
void original_host_exception_keeps_structured_evidence_in_the_thread_snapshot() {
    const auto payload = std::make_shared<int>(19);
    const auto original = std::make_exception_ptr(payload);
    int calls = 0;
    const Callback fail_snapshot(Callback::Function([&](const Value&, Scope&) -> Value {
        ++calls;
        std::rethrow_exception(original);
    }));
    // Native dynamic-region construction asks for configuration before cloning or using numerical geometry.
    auto provider = Value::record();
    provider.set("config_snapshot", fail_snapshot.value());
    bool preserved = false;
    try {
        (void)call("dynamic_region", Args{}.pos(provider));
    } catch (const std::shared_ptr<int>& error) {
        preserved = error == payload && *error == 19;
    }
    assert(preserved && calls == 1);
    const PlainValue copied = last_error_details();
    assert(copied["schema"].as_text() == "designopt.error-details/1");
    assert(copied["region_operation"].as_text() == "config_snapshot");
    (void)describe();
    assert(last_error_details().is_none());
    assert(copied["region_operation"].as_text() == "config_snapshot");
}

/// Preserve a native object's owner-thread rule without leaking a reference from the worker.
void wrong_thread_calls_fail_before_object_access() {
    DesignBox box(std::vector<double>{-1}, std::vector<double>{1});
    std::exception_ptr failure;
    std::thread worker([&] {
        try {
            (void)box.method("volume");
        } catch (...) {
            failure = std::current_exception();
        }
    });
    worker.join();
    assert(failure);
    expect_category<WrongThread>([&] { std::rethrow_exception(failure); });
    assert(box.volume().as_real() == 2.0);
}
} // namespace

/// Run small binding behavior checks against the separately qualified native library.
int main() {
    designopt::require_abi();
    transport_keeps_unavailable_and_nonfinite_values();
    scalar_reads_check_kinds_and_ranges();
    typed_arrays_preserve_rank_and_logical_order();
    copies_and_moves_keep_owned_results_alive();
    rejected_insertions_consume_owned_callbacks();
    argument_errors_keep_native_categories();
    callback_failures_rethrow_the_original_exception();
    callback_scopes_expire_after_native_probe_use();
    caught_probe_exceptions_remain_latched_for_the_outer_call();
    native_rosenbrock_status_and_candidate_agree();
    copied_error_data_outlives_native_handles();
    native_error_details_are_copied_and_reset_by_the_next_outer_call();
    original_host_exception_keeps_structured_evidence_in_the_thread_snapshot();
    wrong_thread_calls_fail_before_object_access();
    return 0;
}
