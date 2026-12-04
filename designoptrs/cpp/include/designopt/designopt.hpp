#ifndef DESIGNOPT_CPP_DESIGNOPT_HPP
#define DESIGNOPT_CPP_DESIGNOPT_HPP

// C++17 ownership and conversion layer over the DesignOptRs C ABI (designopt.h, major version 1).
// The native library owns every algorithm, input domain, default, and result signal.
// This header owns value conversion, handle lifetimes, error mapping, warning delivery, and host callbacks.
// A failed call raises an Error subclass. Non-convergence and infeasibility are result fields, not exceptions.
// The C++ README lists the rules for values, threads, and callbacks.
#include <designopt.h>
#include <designopt/plain_value.hpp>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace designopt {

/// Describe a failed binding call. Algorithm non-convergence stays in the result record.
class Error : public std::runtime_error {
public:
    /// Store a non-OK ABI status, a UTF-8 message, and copied error evidence (None when unavailable).
    Error(dopt_status status, std::string message, PlainValue details = PlainValue{})
        : std::runtime_error(std::move(message)), status_(status), details_(std::move(details)) {}
    /// Return the ABI failure status. It is not an algorithm termination status.
    dopt_status status() const noexcept { return status_; }
    /// Borrow the error evidence until this exception dies: a "designopt.error-details/1" record or None.
    /// It holds no native handle, so it stays valid on any thread.
    const PlainValue& details() const noexcept { return details_; }
private:
    dopt_status status_;
    PlainValue details_;
};

// One subclass per native failure status, so a caller can catch one category.
#define DESIGNOPT_CPP_ERROR(Name, Status) \
class Name : public Error { \
public: \
    /** Store this category's status, a message, and optional copied error evidence. */ \
    explicit Name(std::string message, PlainValue details = PlainValue{}) \
        : Error(Status, std::move(message), std::move(details)) {} \
}
DESIGNOPT_CPP_ERROR(InvalidInput, DOPT_INVALID_INPUT);
DESIGNOPT_CPP_ERROR(TypeError, DOPT_TYPE_ERROR);
DESIGNOPT_CPP_ERROR(NumericalError, DOPT_NUMERICAL_ERROR);
DESIGNOPT_CPP_ERROR(EvaluationError, DOPT_EVALUATION_ERROR);
DESIGNOPT_CPP_ERROR(IoError, DOPT_IO_ERROR);
DESIGNOPT_CPP_ERROR(CallbackFailed, DOPT_CALLBACK_FAILED);
DESIGNOPT_CPP_ERROR(Unsupported, DOPT_UNSUPPORTED);
DESIGNOPT_CPP_ERROR(Busy, DOPT_BUSY);
DESIGNOPT_CPP_ERROR(WrongThread, DOPT_WRONG_THREAD);
DESIGNOPT_CPP_ERROR(AbiMisuse, DOPT_ABI_MISUSE);
DESIGNOPT_CPP_ERROR(Panic, DOPT_PANIC);
#undef DESIGNOPT_CPP_ERROR

namespace detail {

/// Own this thread's last copied evidence. Clearing or destruction never releases a native handle.
inline PlainValue& error_details_storage() noexcept {
    static thread_local PlainValue details;
    return details;
}

/// Copy native error evidence before its owner-thread handles are freed. Diagnostic failure returns pure None.
inline PlainValue copy_error_details(const dopt_error* error) noexcept;

/// Release an owned error on every exit, including exception propagation.
struct ErrorOut {
    dopt_error* pointer = nullptr;
    ~ErrorOut() noexcept { dopt_error_free(pointer); }
    ErrorOut() = default;
    ErrorOut(const ErrorOut&) = delete;
    ErrorOut& operator=(const ErrorOut&) = delete;
};

/// Release an owned value unless take() transfers it to a wrapper or callback.
struct ValueOut {
    dopt_value* pointer = nullptr;
    ~ValueOut() noexcept { (void)dopt_value_free(pointer); }
    ValueOut() = default;
    ValueOut(const ValueOut&) = delete;
    ValueOut& operator=(const ValueOut&) = delete;
    /// Transfer this slot's owned value. The slot becomes empty.
    dopt_value* take() noexcept { return std::exchange(pointer, nullptr); }
};

/// Release an owned object unless take() transfers it to an Object.
struct ObjectOut {
    dopt_object* pointer = nullptr;
    ~ObjectOut() noexcept { (void)dopt_object_release(pointer); }
    ObjectOut() = default;
    ObjectOut(const ObjectOut&) = delete;
    ObjectOut& operator=(const ObjectOut&) = delete;
    /// Transfer this slot's retained object. The slot becomes empty.
    dopt_object* take() noexcept { return std::exchange(pointer, nullptr); }
};

/// Throw the C++ category corresponding to a non-OK ABI status.
[[noreturn]] inline void fail(dopt_status status, const std::string& message, PlainValue details = PlainValue{}) {
    switch (status) {
    case DOPT_INVALID_INPUT: throw InvalidInput(message, std::move(details));
    case DOPT_TYPE_ERROR: throw TypeError(message, std::move(details));
    case DOPT_NUMERICAL_ERROR: throw NumericalError(message, std::move(details));
    case DOPT_EVALUATION_ERROR: throw EvaluationError(message, std::move(details));
    case DOPT_IO_ERROR: throw IoError(message, std::move(details));
    case DOPT_CALLBACK_FAILED: throw CallbackFailed(message, std::move(details));
    case DOPT_UNSUPPORTED: throw Unsupported(message, std::move(details));
    case DOPT_BUSY: throw Busy(message, std::move(details));
    case DOPT_WRONG_THREAD: throw WrongThread(message, std::move(details));
    case DOPT_ABI_MISUSE: throw AbiMisuse(message, std::move(details));
    case DOPT_PANIC: throw Panic(message, std::move(details));
    default: throw Error(status, message, std::move(details));
    }
}

/// Throw a binding error with already copied evidence. The borrowed native error keeps its owner-thread guard.
[[noreturn]] inline void throw_status(dopt_status status, const dopt_error* error, const PlainValue& details) {
    const char* bytes = nullptr;
    std::size_t length = 0;
    if (error && dopt_error_message(error, &bytes, &length) == DOPT_OK && (bytes || length == 0)) {
        fail(status, length == 0 ? std::string{} : std::string(bytes, length), details);
    }
    fail(status, "DesignOptRs binding failed with status " + std::to_string(status), details);
}

/// Check one ABI result and copy its pure evidence before throwing. Successful conversions leave the snapshot intact.
inline void check(dopt_status status, const dopt_error* error = nullptr) {
    if (status == DOPT_OK) {
        return;
    }
    error_details_storage() = copy_error_details(error);
    throw_status(status, error, error_details_storage());
}

/// Track the first host exception during one synchronous call, including nested calls.
struct Invocation {
    inline static thread_local Invocation* current = nullptr;
    Invocation* previous;
    std::exception_ptr failure;
    Invocation() noexcept : previous(current) {
        if (!previous) {
            error_details_storage() = PlainValue{};
        }
        current = this;
    }
    ~Invocation() noexcept { current = previous; }
    Invocation(const Invocation&) = delete;
    Invocation& operator=(const Invocation&) = delete;
    /// Rethrow the captured first host failure through the C++ runtime after native callback failure.
    void finish(dopt_status status, const dopt_error* error) const {
        if (status == DOPT_OK) {
            if (!previous) {
                error_details_storage() = PlainValue{};
            }
            return;
        }
        // Capture diagnostics without allowing allocation or decoding failure to replace a host exception.
        error_details_storage() = copy_error_details(error);
        if (status == DOPT_CALLBACK_FAILED && failure) {
            std::rethrow_exception(failure);
        }
        throw_status(status, error, error_details_storage());
    }
};

/// Copy length-delimited UTF-8 bytes. A null pointer is valid only for empty text.
inline std::string text_copy(const char* bytes, std::size_t length) {
    if (!bytes && length != 0) {
        throw AbiMisuse("native text has a null pointer and nonzero length");
    }
    return length == 0 ? std::string{} : std::string(bytes, length);
}

/// Check a shape product before copying a native array. Rank zero contains one element.
inline std::size_t element_count(const std::vector<std::size_t>& shape) {
    std::size_t count = 1;
    for (auto extent : shape) {
        if (extent == 0) {
            return 0;
        }
    }
    for (auto extent : shape) {
        if (count > static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / extent) {
            throw InvalidInput("array shape product exceeds PTRDIFF_MAX");
        }
        count *= extent;
    }
    return count;
}

/// Check raw data-copy status without recursively requesting details or changing the thread-local snapshot.
inline void plain_copy_check(dopt_status status) {
    if (status != DOPT_OK) {
        fail(status, "native plain-data copy failed");
    }
}

/// Copy one native typed array into host-only shape and row-major storage.
template<class T>
inline Array<T> copy_plain_array(const dopt_value* input) {
    std::size_t rank = 0;
    const std::size_t* shape = nullptr;
    const void* data = nullptr;
    plain_copy_check(dopt_value_array(input, &rank, &shape, &data));
    if (rank > 32 || (rank != 0 && !shape)) {
        throw AbiMisuse("native plain array has invalid shape storage");
    }
    Array<T> output;
    if (rank != 0) {
        output.shape.assign(shape, shape + rank);
    }
    const auto count = element_count(output.shape);
    if (count > static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / sizeof(T)) {
        throw AbiMisuse("native plain array byte count exceeds PTRDIFF_MAX");
    }
    if (count != 0) {
        if (!data) {
            throw AbiMisuse("native plain array has no elements");
        }
        const auto* elements = static_cast<const T*>(data);
        output.data.assign(elements, elements + count);
    }
    return output;
}

/// Recursively copy pure native data, preserving exact kinds, real representations, and ordered records.
/// Borrowed children stay inside this function. Objects and callbacks are rejected before retention.
inline PlainValue copy_plain(const dopt_value* input) {
    const auto kind = dopt_value_kind(input);
    if (kind < 0) {
        plain_copy_check(-kind);
    }
    switch (kind) {
    case DOPT_NONE:
        return PlainValue{};
    case DOPT_BOOL: {
        std::uint8_t value = 0;
        plain_copy_check(dopt_value_as_bool(input, &value));
        return PlainValue::from(value != 0);
    }
    case DOPT_INT: {
        std::int64_t value = 0;
        plain_copy_check(dopt_value_as_int(input, &value));
        return PlainValue::from(value);
    }
    case DOPT_UINT: {
        std::uint64_t value = 0;
        plain_copy_check(dopt_value_as_uint(input, &value));
        return PlainValue::from(value);
    }
    case DOPT_REAL: {
        double value = 0;
        plain_copy_check(dopt_value_as_real(input, &value));
        return PlainValue::from(value);
    }
    case DOPT_TEXT: {
        const char* bytes = nullptr;
        std::size_t length = 0;
        plain_copy_check(dopt_value_as_text(input, &bytes, &length));
        return PlainValue::from(text_copy(bytes, length));
    }
    case DOPT_LIST: {
        std::size_t length = 0;
        plain_copy_check(dopt_value_list_len(input, &length));
        PlainValue::List items;
        items.reserve(length);
        for (std::size_t index = 0; index < length; ++index) {
            const dopt_value* item = nullptr;
            plain_copy_check(dopt_value_list_get(input, index, &item));
            items.push_back(copy_plain(item));
        }
        return PlainValue::from(std::move(items));
    }
    case DOPT_RECORD: {
        std::size_t length = 0;
        plain_copy_check(dopt_value_record_len(input, &length));
        PlainValue::Record entries;
        entries.reserve(length);
        for (std::size_t index = 0; index < length; ++index) {
            const char* bytes = nullptr;
            std::size_t key_length = 0;
            const dopt_value* item = nullptr;
            plain_copy_check(dopt_value_record_entry(input, index, &bytes, &key_length, &item));
            auto key = text_copy(bytes, key_length);
            for (const auto& entry : entries) {
                if (entry.first == key) {
                    throw AbiMisuse("native plain record contains a duplicate key");
                }
            }
            entries.emplace_back(std::move(key), copy_plain(item));
        }
        return PlainValue::from(std::move(entries));
    }
    case DOPT_REAL_ARRAY: return PlainValue::from(copy_plain_array<double>(input));
    case DOPT_BOOL_ARRAY: return PlainValue::from(copy_plain_array<std::uint8_t>(input));
    case DOPT_INDEX_ARRAY: return PlainValue::from(copy_plain_array<std::uint64_t>(input));
    case DOPT_OBJECT:
    case DOPT_CALLBACK: throw TypeError("plain data cannot retain native objects or callbacks");
    default: throw AbiMisuse("native value has an unknown data kind");
    }
}

/// Copy validated error-details/1 evidence while all temporary ABI handles remain on this thread.
/// Return None when evidence is unavailable or cannot be copied. Never replace the original host exception.
inline PlainValue copy_error_details(const dopt_error* input) noexcept {
    try {
        if (!input) {
            return PlainValue{};
        }
        ValueOut output;
        ErrorOut error;
        const auto status = dopt_error_details(input, &output.pointer, &error.pointer);
        if (status != DOPT_OK || !output.pointer) {
            return PlainValue{};
        }
        auto details = copy_plain(output.pointer);
        if (details.is_none()) {
            return details;
        }
        if (details.kind() != PlainKind::record || !details.contains("schema") || details["schema"].as_text() != "designopt.error-details/1") {
            return PlainValue{};
        }
        return details;
    } catch (...) {
        // Evidence copying must not replace the captured host failure. The runtime may copy that exception.
        return PlainValue{};
    }
}

template<class> inline constexpr bool unsupported_type = false;
} // namespace detail

/// Borrow the error evidence of the last native failure on this thread, or None when it is unavailable.
/// A rethrown callback exception carries no evidence of its own, so read its native evidence here.
/// The next top-level call, new_object, method, describe, diagnostics, or require_abi clears it.
/// Copy the PlainValue to keep it longer.
inline const PlainValue& last_error_details() noexcept { return detail::error_details_storage(); }

/// Borrow read-only contiguous elements for one synchronous call. No storage is retained.
template<class T>
class ArrayView {
public:
    /// Borrow length elements. A null pointer with a nonzero length raises InvalidInput.
    ArrayView(const T* data, std::size_t length) : data_(data), length_(length) {
        if (!data && length != 0) {
            throw InvalidInput("nonempty array view requires data");
        }
    }
    /// Borrow a vector until it is destroyed or changes storage.
    explicit ArrayView(const std::vector<T>& data) : ArrayView(data.data(), data.size()) {}
    /// Reject a temporary vector because it would leave a dangling view.
    ArrayView(std::vector<T>&&) = delete;
    /// Return the borrowed pointer. It may be null for an empty view.
    const T* data() const noexcept { return data_; }
    /// Return the number of accessible elements.
    std::size_t size() const noexcept { return length_; }
    /// Read one element. An index outside [0, size()) raises InvalidInput.
    const T& operator[](std::size_t index) const {
        if (index >= length_) {
            throw InvalidInput("array view index is out of range");
        }
        return data_[index];
    }
private:
    const T* data_;
    std::size_t length_;
};

using RealView = ArrayView<double>;

class Object;
class Callback;
class Args;
struct CallResult;

/// Own any native value, including a complete algorithm result record.
/// A copy clones the value tree. Native objects and callbacks inside it keep a shared identity.
/// A Value belongs to the thread that created it.
class Value {
public:
    /// Construct explicit native None. None differs from NaN and an empty array.
    Value() : Value(none()) {}
    /// Construct explicit native None from std::nullopt.
    Value(std::nullopt_t) : Value(none()) {}
    /// Construct a Boolean. No numeric coercion occurs.
    Value(bool input) : Value(create([&](auto out, auto error) {
        return dopt_value_new_bool(input ? 1 : 0, out, error);
    })) {}
    /// Construct a signed 64-bit integer. A wider integer type fails to compile.
    template<class T, std::enable_if_t<std::is_integral_v<T> && std::is_signed_v<T>, int> = 0>
    Value(T input) : Value(create([&](auto out, auto) {
        static_assert(sizeof(T) <= sizeof(std::int64_t), "integer exceeds the ABI domain");
        return dopt_value_new_int(static_cast<std::int64_t>(input), out);
    })) {}
    /// Construct an unsigned 64-bit integer. A bool uses the Boolean constructor instead.
    template<class T, std::enable_if_t<std::is_integral_v<T> && std::is_unsigned_v<T> && !std::is_same_v<T, bool>, int> = 0>
    Value(T input) : Value(create([&](auto out, auto) {
        static_assert(sizeof(T) <= sizeof(std::uint64_t), "integer exceeds the ABI domain");
        return dopt_value_new_uint(static_cast<std::uint64_t>(input), out);
    })) {}
    /// Construct an IEEE 754 double. NaN and infinities stay. A finite value outside the double range raises TypeError.
    template<class T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
    Value(T input) : Value(create([&](auto out, auto) {
        if (std::isfinite(input) && (input > (std::numeric_limits<double>::max)() || input < -(std::numeric_limits<double>::max)())) {
            throw TypeError("finite real is outside the double range");
        }
        return dopt_value_new_real(static_cast<double>(input), out);
    })) {}
    /// Copy UTF-8 text, including embedded NUL bytes. Native code validates the encoding.
    Value(std::string_view input) : Value(create([&](auto out, auto error) {
        return dopt_value_new_text(input.data(), input.size(), out, error);
    })) {}
    /// Copy all bytes of an owned UTF-8 string.
    Value(const std::string& input) : Value(std::string_view(input)) {}
    /// Copy NUL-terminated UTF-8 text. A null pointer raises InvalidInput.
    Value(const char* input) : Value(input ? std::string_view(input) : throw InvalidInput("text pointer is null")) {}
    Value(std::nullptr_t) = delete;
    /// Map a missing optional value to None. Present values use their usual constructor.
    template<class T>
    Value(const std::optional<T>& input) : Value(input ? Value(*input) : none()) {}
    /// Copy a rank-one real vector. No host storage is retained.
    Value(const std::vector<double>& input) : Value(real_array(input)) {}
    /// Copy explicit shape and row-major real elements.
    Value(const RealArray& input) : Value(real_array(input.data, input.shape)) {}
    /// Copy explicit shape and Boolean bytes. Native code rejects bytes other than 0 and 1.
    Value(const BoolArray& input) : Value(bool_array(input.data, input.shape)) {}
    /// Copy explicit shape and unsigned 64-bit index elements.
    Value(const IndexArray& input) : Value(index_array(input.data, input.shape)) {}
    /// Retain a native object as a Value. The original Object remains owned.
    Value(const Object& input);
    /// Retain a host callback as a Value. Native callback identity stays shared.
    Value(const Callback& input);
    /// Clone the native value. A moved-from source raises AbiMisuse.
    Value(const Value& input) : Value(clone(input.native_handle())) {}
    /// Transfer ownership without a native call. The source becomes empty.
    Value(Value&& input) noexcept : pointer_(std::exchange(input.pointer_, nullptr)) {}
    /// Clone before replacing the old value, so a failed clone leaves it intact.
    Value& operator=(const Value& input) {
        if (this != &input) {
            Value copy(input);
            swap(copy);
        }
        return *this;
    }
    /// Release the old value and transfer ownership. A release on the wrong thread leaks the native value.
    Value& operator=(Value&& input) noexcept {
        if (this != &input) {
            (void)dopt_value_free(pointer_);
            pointer_ = std::exchange(input.pointer_, nullptr);
        }
        return *this;
    }
    /// Release one owned value. This never throws. On the wrong thread, the native value leaks and diagnostics() counts it.
    ~Value() noexcept { (void)dopt_value_free(pointer_); }
    /// Swap ownership without allocating or calling native code.
    void swap(Value& other) noexcept { std::swap(pointer_, other.pointer_); }
    /// Return whether this wrapper owns a handle. A moved-from wrapper returns false.
    bool has_handle() const noexcept { return pointer_ != nullptr; }
    /// Borrow the native handle. Do not free it or pass it to consuming ABI functions.
    /// A moved-from wrapper raises AbiMisuse.
    dopt_value* native_handle() const {
        if (!pointer_) {
            throw AbiMisuse("value was moved from");
        }
        return pointer_;
    }
    /// Adopt a fresh owned ABI value. A borrowed child is not a valid input. Null raises AbiMisuse.
    static Value adopt(dopt_value* owned) {
        if (!owned) {
            throw AbiMisuse("native call returned a null owned value");
        }
        return Value(owned, Adopt{});
    }
    /// Clone a borrowed ABI value into independent ownership.
    static Value clone(const dopt_value* borrowed) {
        return create([&](auto out, auto error) { return dopt_value_clone(borrowed, out, error); });
    }
    /// Return an owned native None value.
    static Value none() {
        return create([](auto out, auto) { return dopt_value_new_none(out); });
    }
    /// Return an empty ordered list. push() consumes each supplied owned value.
    static Value list() {
        return create([](auto out, auto) { return dopt_value_new_list(out); });
    }
    /// Return an empty ordered record. set() rejects a duplicate key.
    static Value record() {
        return create([](auto out, auto) { return dopt_value_new_record(out); });
    }
    /// Copy the addressed real elements into a new array of this shape.
    /// Strides count elements, not bytes. Empty strides mean row-major order.
    /// A stride count other than the rank, a negative stride on an axis longer than one, a rank above 32,
    /// or an addressed offset at or past data.size() raises InvalidInput.
    static Value real_array(RealView data, const std::vector<std::size_t>& shape, const std::vector<std::ptrdiff_t>& strides = {}) {
        check_strides(shape, strides);
        return create([&](auto out, auto error) {
            return dopt_value_new_real_array(data.data(), data.size(), shape.size(), shape.data(), strides.empty() ? nullptr : strides.data(), out, error);
        });
    }
    /// Copy addressed Boolean bytes with the layout rules of real_array. Native code rejects a byte other than 0 or 1.
    static Value bool_array(ArrayView<std::uint8_t> data, const std::vector<std::size_t>& shape, const std::vector<std::ptrdiff_t>& strides = {}) {
        check_strides(shape, strides);
        return create([&](auto out, auto error) {
            return dopt_value_new_bool_array(data.data(), data.size(), shape.size(), shape.data(), strides.empty() ? nullptr : strides.data(), out, error);
        });
    }
    /// Copy addressed unsigned 64-bit indices with the layout rules of real_array.
    static Value index_array(ArrayView<std::uint64_t> data, const std::vector<std::size_t>& shape, const std::vector<std::ptrdiff_t>& strides = {}) {
        check_strides(shape, strides);
        return create([&](auto out, auto error) {
            return dopt_value_new_index_array(data.data(), data.size(), shape.size(), shape.data(), strides.empty() ? nullptr : strides.data(), out, error);
        });
    }
    /// Copy row-major real data into an array of this shape.
    static Value real_array(const std::vector<double>& data, const std::vector<std::size_t>& shape) { return real_array(RealView(data), shape); }
    /// Copy row-major Boolean bytes into an array of this shape.
    static Value bool_array(const std::vector<std::uint8_t>& data, const std::vector<std::size_t>& shape) { return bool_array(ArrayView<std::uint8_t>(data), shape); }
    /// Copy row-major indices into an array of this shape.
    static Value index_array(const std::vector<std::uint64_t>& data, const std::vector<std::size_t>& shape) { return index_array(ArrayView<std::uint64_t>(data), shape); }
    /// Copy a real vector as a rank-one array, including length zero.
    static Value real_array(const std::vector<double>& data) { return real_array(data, {data.size()}); }
    /// Copy Boolean bytes as a rank-one array, including length zero.
    static Value bool_array(const std::vector<std::uint8_t>& data) { return bool_array(data, {data.size()}); }
    /// Copy indices as a rank-one array, including length zero.
    static Value index_array(const std::vector<std::uint64_t>& data) { return index_array(data, {data.size()}); }
    /// Read the exact data kind: one DOPT_* kind constant of designopt.h. Use on the wrong thread raises WrongThread.
    std::int32_t kind() const {
        const auto result = dopt_value_kind(native_handle());
        if (result < 0) {
            detail::check(-result);
        }
        return result;
    }
    /// Return true only for native None. NaN and empty arrays return false.
    bool is_none() const { return kind() == DOPT_NONE; }
    /// Append one value to a list. The ABI consumes the item even if the append fails.
    Value& push(Value item) {
        auto destination = native_handle();
        detail::ErrorOut error;
        const auto status = dopt_value_list_push(destination, item.release(), &error.pointer);
        detail::check(status, error.pointer);
        return *this;
    }
    /// Insert one new key into a record. The ABI consumes the item even when it rejects a duplicate key.
    Value& set(std::string_view key, Value item) {
        auto destination = native_handle();
        detail::ErrorOut error;
        const auto status = dopt_value_record_insert(destination, key.data(), key.size(), item.release(), &error.pointer);
        detail::check(status, error.pointer);
        return *this;
    }
    /// Read a record entry as an owned clone. A missing key raises InvalidInput.
    Value operator[](std::string_view key) const {
        const dopt_value* child = nullptr;
        detail::check(dopt_value_record_get(native_handle(), key.data(), key.size(), &child));
        return clone(child);
    }
    /// Read a zero-based list element as an owned clone. An index past the end raises InvalidInput.
    Value operator[](std::size_t index) const {
        const dopt_value* child = nullptr;
        detail::check(dopt_value_list_get(native_handle(), index, &child));
        return clone(child);
    }
    /// Return the list length, record entry count, or array element count. Other kinds raise TypeError.
    std::size_t size() const {
        std::size_t length = 0;
        const auto type = kind();
        if (type == DOPT_LIST) {
            detail::check(dopt_value_list_len(native_handle(), &length));
        } else if (type == DOPT_RECORD) {
            detail::check(dopt_value_record_len(native_handle(), &length));
        } else if (type == DOPT_REAL_ARRAY || type == DOPT_BOOL_ARRAY || type == DOPT_INDEX_ARRAY) {
            length = detail::element_count(shape());
        } else {
            throw TypeError("size requires a list, record, or typed array");
        }
        return length;
    }
    /// Copy the record keys in insertion order.
    std::vector<std::string> keys() const {
        std::size_t length = 0;
        detail::check(dopt_value_record_len(native_handle(), &length));
        std::vector<std::string> result;
        result.reserve(length);
        for (std::size_t index = 0; index < length; ++index) {
            const char* key = nullptr;
            std::size_t key_length = 0;
            const dopt_value* child = nullptr;
            detail::check(dopt_value_record_entry(native_handle(), index, &key, &key_length, &child));
            result.push_back(detail::text_copy(key, key_length));
        }
        return result;
    }
    /// Return whether a record contains a key. A stored None counts as present.
    /// The lookup copies no other entry. A key that is not valid UTF-8 returns false.
    /// A value that is not a record raises TypeError.
    bool contains(std::string_view key) const {
        if (kind() != DOPT_RECORD) {
            throw TypeError("contains requires a record");
        }
        const dopt_value* child = nullptr;
        const auto status = dopt_value_record_get(native_handle(), key.data(), key.size(), &child);
        if (status == DOPT_INVALID_INPUT) {
            return false;
        }
        detail::check(status);
        return true;
    }
    /// Read an exact Boolean. Numeric zero and one are not Booleans and raise TypeError.
    bool as_bool() const {
        std::uint8_t result = 0;
        detail::check(dopt_value_as_bool(native_handle(), &result));
        return result != 0;
    }
    /// Read an integer in [-2^63, 2^63-1]. Reals, Booleans, and larger unsigned values raise TypeError.
    std::int64_t as_int() const {
        if (kind() == DOPT_UINT) {
            const auto result = as_uint();
            if (result > static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)())) {
                throw TypeError("unsigned integer is outside the signed 64-bit range");
            }
            return static_cast<std::int64_t>(result);
        }
        std::int64_t result = 0;
        detail::check(dopt_value_as_int(native_handle(), &result));
        return result;
    }
    /// Read an integer in [0, 2^64-1]. Negative integers, reals, and Booleans raise TypeError.
    std::uint64_t as_uint() const {
        if (kind() == DOPT_INT) {
            std::int64_t result = 0;
            detail::check(dopt_value_as_int(native_handle(), &result));
            if (result < 0) {
                throw TypeError("negative integer cannot become unsigned");
            }
            return static_cast<std::uint64_t>(result);
        }
        std::uint64_t result = 0;
        detail::check(dopt_value_as_uint(native_handle(), &result));
        return result;
    }
    /// Read a real, or convert an integer to double. A Boolean raises TypeError.
    /// An integer above 2^53 in magnitude can round to the nearest double.
    double as_real() const {
        const auto type = kind();
        if (type == DOPT_INT) {
            return static_cast<double>(as_int());
        }
        if (type == DOPT_UINT) {
            return static_cast<double>(as_uint());
        }
        double result = 0;
        detail::check(dopt_value_as_real(native_handle(), &result));
        return result;
    }
    /// Copy exact UTF-8 text. Embedded NUL bytes remain in the returned string.
    std::string as_text() const {
        const char* bytes = nullptr;
        std::size_t length = 0;
        detail::check(dopt_value_as_text(native_handle(), &bytes, &length));
        return detail::text_copy(bytes, length);
    }
    /// Copy array extents. Rank zero returns an empty shape and contains one element.
    std::vector<std::size_t> shape() const {
        std::size_t rank = 0;
        const std::size_t* extents = nullptr;
        const void* data = nullptr;
        detail::check(dopt_value_array(native_handle(), &rank, &extents, &data));
        if (rank > 32 || (rank != 0 && !extents)) {
            throw AbiMisuse("native array returned invalid shape storage");
        }
        return rank == 0 ? std::vector<std::size_t>{} : std::vector<std::size_t>(extents, extents + rank);
    }
    /// Copy a real array with its shape, row-major order, NaN, and infinities. Another kind raises TypeError.
    RealArray as_real_array() const { return array_copy<double>(DOPT_REAL_ARRAY); }
    /// Copy a Boolean byte array. Another kind, including an integer array, raises TypeError.
    BoolArray as_bool_array() const { return array_copy<std::uint8_t>(DOPT_BOOL_ARRAY); }
    /// Copy an unsigned 64-bit index array, including values above INT64_MAX. Another kind raises TypeError.
    IndexArray as_index_array() const { return array_copy<std::uint64_t>(DOPT_INDEX_ARRAY); }
    /// Retain a new Object reference from an object-valued Value.
    Object as_object() const;
    /// Read a bool, integer, floating-point, std::string, typed array, Object, or Value.
    /// A value that does not fit T raises TypeError. Another T fails to compile.
    template<class T>
    T as() const;
    /// Map only native None to std::nullopt. Other values use as<T>().
    template<class T>
    std::optional<T> optional() const {
        return is_none() ? std::nullopt : std::optional<T>(as<T>());
    }
    /// Read an optional real. A present NaN remains present.
    std::optional<double> optional_real() const { return optional<double>(); }
    /// Copy this complete data tree into a PlainValue that any thread can use.
    /// An object or callback in the tree raises TypeError.
    PlainValue to_plain() const { return detail::copy_plain(native_handle()); }
private:
    struct Adopt {};
    dopt_value* pointer_;
    /// Adopt a pointer already checked by the public ownership-transfer path.
    Value(dopt_value* owned, Adopt) noexcept : pointer_(owned) {}
    /// Construct under guards so even exceptional constructor paths release ABI outputs.
    template<class F>
    static Value create(F&& function) {
        detail::ValueOut output;
        detail::ErrorOut error;
        const auto status = function(&output.pointer, &error.pointer);
        detail::check(status, error.pointer);
        return adopt(output.take());
    }
    /// Check the stride vector length before the C ABI reads it.
    static void check_strides(const std::vector<std::size_t>& shape, const std::vector<std::ptrdiff_t>& strides) {
        if (!strides.empty() && strides.size() != shape.size()) {
            throw InvalidInput("stride count must equal array rank");
        }
    }
    /// Copy exact-kind native array storage under this Value's ownership.
    template<class T>
    Array<T> array_copy(std::int32_t expected_kind) const {
        if (kind() != expected_kind) {
            throw TypeError("typed array kind does not match the requested element type");
        }
        Array<T> result{shape(), {}};
        const auto count = detail::element_count(result.shape);
        if (count > static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / sizeof(T)) {
            throw AbiMisuse("native array byte count exceeds PTRDIFF_MAX");
        }
        std::size_t rank = 0;
        const std::size_t* extents = nullptr;
        const void* bytes = nullptr;
        detail::check(dopt_value_array(native_handle(), &rank, &extents, &bytes));
        if (count != 0) {
            if (!bytes) {
                throw AbiMisuse("native nonempty array has no data");
            }
            const auto* elements = static_cast<const T*>(bytes);
            result.data.assign(elements, elements + count);
        }
        return result;
    }
    /// Transfer ownership only to a documented consuming ABI call or callback result.
    dopt_value* release() { (void)native_handle(); return std::exchange(pointer_, nullptr); }
    friend class Callback;
};

/// Build the ABI argument envelope. The native registry owns signature binding and option validation.
class Args {
public:
    /// Start with no positional arguments and no keywords.
    Args() : positional_(Value::list()), keywords_(Value::record()) {}
    /// Append one positional value. A positional value after a keyword raises InvalidInput.
    Args& pos(Value input) {
        if (keywords_.size() != 0) {
            throw InvalidInput("positional arguments must precede keyword arguments");
        }
        positional_.push(std::move(input));
        return *this;
    }
    /// Insert one keyword argument. A repeated name raises InvalidInput, also when a value is None.
    Args& kw(std::string_view name, Value input) {
        keywords_.set(name, std::move(input));
        return *this;
    }
    /// Copy this builder into the {positional, keywords} record that the ABI reads.
    Value value() const {
        auto result = Value::record();
        result.set("positional", positional_);
        result.set("keywords", keywords_);
        return result;
    }
private:
    Value positional_;
    Value keywords_;
};

/// One named argument for generated positional and keyword convenience overloads.
struct Keyword { std::string name; Value value; };

/// Copy or move a value into a named argument. Native signature binding checks the name.
inline Keyword kw(std::string_view name, Value value) { return {std::string(name), std::move(value)}; }

namespace detail {
/// Append a named argument to an Args builder.
inline void append_arg(Args& args, Keyword input) { args.kw(input.name, std::move(input.value)); }
/// Convert and append a positional argument to an Args builder.
template<class T, std::enable_if_t<!std::is_same_v<std::decay_t<T>, Keyword>, int> = 0>
inline void append_arg(Args& args, T&& input) { args.pos(Value(std::forward<T>(input))); }
/// Build positional and keyword values for generated facades, preserving their written order.
template<class... T>
inline Args make_args(T&&... inputs) {
    Args args;
    (append_arg(args, std::forward<T>(inputs)), ...);
    return args;
}
// An Args-only call must choose its explicit overload instead of the variadic facade.
template<class... T> inline constexpr bool argument_pack = !(sizeof...(T) == 1 && (std::is_same_v<std::decay_t<T>, Args> && ...));
} // namespace detail

/// Own one reference to a native object. An object belongs to the thread that created it.
class Object {
public:
    /// Retain one more reference to the same object. Use on the wrong thread raises WrongThread.
    Object(const Object& input) : pointer_(input.native_handle()) { detail::check(dopt_object_retain(pointer_)); }
    /// Transfer ownership. The source becomes empty.
    Object(Object&& input) noexcept : pointer_(std::exchange(input.pointer_, nullptr)) {}
    /// Retain before replacing the old reference, so failed retention leaves it intact.
    Object& operator=(const Object& input) {
        if (this != &input) {
            Object copy(input);
            std::swap(pointer_, copy.pointer_);
        }
        return *this;
    }
    /// Release the old reference and transfer ownership. This operation never throws.
    Object& operator=(Object&& input) noexcept {
        if (this != &input) {
            (void)dopt_object_release(pointer_);
            pointer_ = std::exchange(input.pointer_, nullptr);
        }
        return *this;
    }
    /// Release one reference. This never throws. On the wrong thread, the reference leaks and diagnostics() counts it.
    ~Object() noexcept { (void)dopt_object_release(pointer_); }
    /// Return false for a moved-from object.
    bool has_handle() const noexcept { return pointer_ != nullptr; }
    /// Borrow the native object pointer. Do not release it. A moved-from object raises AbiMisuse.
    dopt_object* native_handle() const {
        if (!pointer_) {
            throw AbiMisuse("object was moved from");
        }
        return pointer_;
    }
    /// Adopt one retained ABI object reference. Null raises AbiMisuse.
    static Object adopt(dopt_object* owned) {
        if (!owned) {
            throw AbiMisuse("native call returned a null owned object");
        }
        return Object(owned);
    }
    /// Copy the native class name as UTF-8 text.
    std::string class_name() const {
        const char* bytes = nullptr;
        std::size_t length = 0;
        detail::check(dopt_object_class(native_handle(), &bytes, &length));
        return detail::text_copy(bytes, length);
    }
    /// Call a native method or getter and deliver its warnings to this thread's warning handler.
    Value method(std::string_view name, const Args& args = Args{}) const;
    /// Call a native method or getter and return its warnings with the result, without delivering them.
    CallResult method_with_warnings(std::string_view name, const Args& args = Args{}) const;
private:
    dopt_object* pointer_;
    /// Adopt an already checked owned reference.
    explicit Object(dopt_object* owned) noexcept : pointer_(owned) {}
};

/// Construct an object-valued Value while retaining the supplied object reference.
inline Value::Value(const Object& input) : Value(create([&](auto out, auto error) {
    return dopt_value_new_object(input.native_handle(), out, error);
})) {}

/// Retain an object-valued Value as a separately owned Object reference.
inline Object Value::as_object() const {
    detail::ObjectOut output;
    detail::check(dopt_value_as_object(native_handle(), &output.pointer));
    return Object::adopt(output.take());
}

/// Define as<T>() here because the Object branch needs the complete Object type.
template<class T>
T Value::as() const {
    if constexpr (std::is_same_v<T, bool>) {
        return as_bool();
    } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        static_assert(sizeof(T) <= sizeof(std::int64_t), "integer exceeds the ABI domain");
        const auto result = as_int();
        if (result < (std::numeric_limits<T>::min)() || result > (std::numeric_limits<T>::max)()) {
            throw TypeError("integer is outside the requested signed range");
        }
        return static_cast<T>(result);
    } else if constexpr (std::is_integral_v<T> && std::is_unsigned_v<T>) {
        static_assert(sizeof(T) <= sizeof(std::uint64_t), "integer exceeds the ABI domain");
        const auto result = as_uint();
        if (result > (std::numeric_limits<T>::max)()) {
            throw TypeError("integer is outside the requested unsigned range");
        }
        return static_cast<T>(result);
    } else if constexpr (std::is_floating_point_v<T>) {
        const auto result = as_real();
        if (std::isfinite(result) && (result > (std::numeric_limits<T>::max)() || result < -(std::numeric_limits<T>::max)())) {
            throw TypeError("real is outside the requested floating-point range");
        }
        return static_cast<T>(result);
    } else if constexpr (std::is_same_v<T, std::string>) {
        return as_text();
    } else if constexpr (std::is_same_v<T, RealArray>) {
        return as_real_array();
    } else if constexpr (std::is_same_v<T, BoolArray>) {
        return as_bool_array();
    } else if constexpr (std::is_same_v<T, IndexArray>) {
        return as_index_array();
    } else if constexpr (std::is_same_v<T, Object>) {
        return as_object();
    } else if constexpr (std::is_same_v<T, Value>) {
        return *this;
    } else {
        static_assert(detail::unsupported_type<T>, "unsupported DesignOptRs value conversion");
    }
}

/// One completed call: its result and the ordered list of its warning records.
struct CallResult { Value result; Value warnings; };
/// One completed construction: the object and the ordered list of its warning records.
struct ObjectResult { Object result; Value warnings; };

/// Receive one warning record with the text fields "category" and "message".
/// The default handler writes "category: message" to standard error.
using WarningHandler = std::function<void(const Value&)>;

namespace detail {
/// Own this thread's warning handler. It starts as the standard-error writer.
inline WarningHandler& warning_handler() {
    static thread_local WarningHandler handler = [](const Value& warning) {
        std::cerr << warning["category"].as_text() << ": " << warning["message"].as_text() << '\n';
    };
    return handler;
}
/// Deliver ordered warning records. A handler exception propagates after native code has returned.
inline void emit_warnings(const Value& warnings) {
    // Copy the handler so a handler may replace itself without destroying its active callable.
    const auto handler = warning_handler();
    if (handler) {
        const auto count = warnings.size();
        for (std::size_t index = 0; index < count; ++index) {
            handler(warnings[index]);
        }
    }
}
} // namespace detail

/// Replace this thread's warning handler and return the previous one. An empty handler suppresses delivery.
/// A handler exception propagates from the call after native code has returned.
inline WarningHandler set_warning_handler(WarningHandler handler) {
    detail::warning_handler().swap(handler);
    return handler;
}

/// Restore this thread's previous warning handler at scope exit, including during exceptions.
class ScopedWarningHandler {
public:
    /// Install the supplied handler for this lexical scope on the creating thread.
    explicit ScopedWarningHandler(WarningHandler handler) : previous_(set_warning_handler(std::move(handler))) {}
    /// Restore the previous handler without throwing. Keep this guard on its creating thread.
    ~ScopedWarningHandler() noexcept { detail::warning_handler().swap(previous_); }
    ScopedWarningHandler(const ScopedWarningHandler&) = delete;
    ScopedWarningHandler& operator=(const ScopedWarningHandler&) = delete;
private:
    WarningHandler previous_;
};

/// Call a registered operation and return its warnings with the result, without delivering them.
/// The other failure rules are those of call().
inline CallResult call_with_warnings(std::string_view name, const Args& args = Args{}) {
    detail::Invocation invocation;
    const auto input = args.value();
    detail::ValueOut output;
    detail::ValueOut warnings;
    detail::ErrorOut error;
    const auto status = dopt_call(name.data(), name.size(), input.native_handle(), &output.pointer, &warnings.pointer, &error.pointer);
    invocation.finish(status, error.pointer);
    return {Value::adopt(output.take()), Value::adopt(warnings.take())};
}

/// Call the registered operation with this exact native name and deliver its warnings to this thread's handler.
/// A failed call raises the Error subclass of its status. A callback exception is rethrown; see Callback.
/// A normal return does not imply convergence or feasibility: read the status fields of the result.
inline Value call(std::string_view name, const Args& args = Args{}) {
    auto output = call_with_warnings(name, args);
    detail::emit_warnings(output.warnings);
    return std::move(output.result);
}

/// Construct a registered public class and return its warnings with the object, without delivering them.
/// A class without a public constructor, which only a factory operation creates, raises InvalidInput.
inline ObjectResult new_object_with_warnings(std::string_view name, const Args& args = Args{}) {
    detail::Invocation invocation;
    const auto input = args.value();
    detail::ObjectOut output;
    detail::ValueOut warnings;
    detail::ErrorOut error;
    const auto status = dopt_new(name.data(), name.size(), input.native_handle(), &output.pointer, &warnings.pointer, &error.pointer);
    invocation.finish(status, error.pointer);
    return {Object::adopt(output.take()), Value::adopt(warnings.take())};
}

/// Construct a registered public class and deliver its warnings. Arguments follow the native class signature.
inline Object new_object(std::string_view name, const Args& args = Args{}) {
    auto output = new_object_with_warnings(name, args);
    detail::emit_warnings(output.warnings);
    return std::move(output.result);
}

/// Call this object's method or getter and return the result with its ordered warnings.
inline CallResult Object::method_with_warnings(std::string_view name, const Args& args) const {
    detail::Invocation invocation;
    const auto input = args.value();
    detail::ValueOut output;
    detail::ValueOut warnings;
    detail::ErrorOut error;
    const auto status = dopt_call_method(native_handle(), name.data(), name.size(), input.native_handle(), &output.pointer, &warnings.pointer, &error.pointer);
    invocation.finish(status, error.pointer);
    return {Value::adopt(output.take()), Value::adopt(warnings.take())};
}

/// Call this object's method or getter and deliver its warnings to this thread's handler.
inline Value Object::method(std::string_view name, const Args& args) const {
    auto output = method_with_warnings(name, args);
    detail::emit_warnings(output.warnings);
    return std::move(output.result);
}

namespace detail {
/// Keep a copied Scope safe after callback return without retaining the native probe lifetime.
struct ScopeState {
    dopt_scope* pointer;
    std::thread::id owner = std::this_thread::get_id();
    std::atomic<bool> active{true};
    /// Borrow one native scope. Its lifetime ends when the callback returns.
    explicit ScopeState(dopt_scope* scope) : pointer(scope) {}
};
} // namespace detail

/// Give one host callback access to native services while it runs.
/// A probe is a service request that the operation counts as work, such as an objective evaluation.
/// The scope expires when its callback returns, and all copies expire with it.
/// Use after expiry raises AbiMisuse. Use on another thread raises WrongThread.
class Scope {
public:
    /// Share the expiry of the source. A copy does not extend the native scope.
    Scope(const Scope&) = default;
    /// Share the expiry of the source. A copy does not extend the native scope.
    Scope& operator=(const Scope&) = default;
    /// Request one native service by name, such as "point.objective", with its service-specific arguments.
    /// Pass the service arguments directly, not an Args envelope. The service owns its argument rules,
    /// numerical rules, and work counting. A request that the native budget denies returns None;
    /// the callback must then return None at once. A host exception raised during the request stays
    /// latched: the outer call rethrows it, also when this callback catches it.
    Value request(std::string_view service, const Value& args) const {
        auto scope = native_handle();
        detail::ValueOut output;
        detail::ErrorOut error;
        const auto status = dopt_scope_request(scope, service.data(), service.size(), args.native_handle(), &output.pointer, &error.pointer);
        // A probe belongs to the active outer operation, so its first exception stays
        // latched there even when host code catches the exception inside this callback.
        if (const auto* invocation = detail::Invocation::current) {
            invocation->finish(status, error.pointer);
        } else {
            detail::check(status, error.pointer);
        }
        return Value::adopt(output.take());
    }
    /// Invoke a callback Value with a list of positional arguments through this scope.
    /// The invocation shares the failure handling and work counting of the outer operation.
    /// The native service accepts only a callback that its operation supplied, checked by identity.
    /// A callable that is not a callback, or arguments that are not a list, raise TypeError.
    Value invoke_callback(const Value& callable, const Value& positional_list) const {
        (void)native_handle();
        if (callable.kind() != DOPT_CALLBACK || positional_list.kind() != DOPT_LIST) {
            throw TypeError("native callback invocation requires a callback Value and positional LIST");
        }
        auto args = Value::record();
        args.set("callback", callable).set("arguments", positional_list);
        return request("bridge.callback", args);
    }
    /// Set a UTF-8 failure message for this callback. It does not replace the original host exception.
    void set_message(std::string_view message) const {
        detail::check(dopt_scope_set_message(native_handle(), message.data(), message.size()));
    }
    /// Return whether this copied scope is still inside its callback.
    bool is_active() const noexcept { return state_->active.load(); }
private:
    std::shared_ptr<detail::ScopeState> state_;
    /// Borrow one callback scope and start a shared expiration token.
    explicit Scope(dopt_scope* input) : state_(std::make_shared<detail::ScopeState>(input)) {}
    /// Reject wrong-thread and expired scopes before entering the ABI.
    dopt_scope* native_handle() const {
        if (state_->owner != std::this_thread::get_id()) {
            throw WrongThread("scope used outside its owner thread");
        }
        if (!state_->active.load()) {
            throw AbiMisuse("callback scope has expired");
        }
        return state_->pointer;
    }
    friend class Callback;
};

/// Own a synchronous C++ callable that native operations call through the C ABI.
/// An exception never crosses the ABI: the ABI receives DOPT_CALLBACK_FAILED and the operation stops.
/// The outer call then rethrows the first original exception, when the callback and the call share one module.
/// A module is one executable or dynamic-link library (DLL). Each DLL copy has its own thread_local call frame.
/// Across modules, the outer call raises CallbackFailed with the what() text instead. The tests do not cover that case.
/// The native callback reference count keeps the callable alive after this wrapper dies.
class Callback {
public:
    using Function = std::function<Value(const Value&, Scope&)>;
    using ValueFunction = std::function<Value(const Value&)>;
    using ScalarFunction = std::function<double(RealView)>;
    /// Own a callable that receives the positional argument list and the Scope of the invocation.
    /// An empty function raises InvalidInput.
    explicit Callback(Function function) : value_(make(std::move(function))) {}
    /// Own a callable that receives only the positional argument list. It may return any Value kind.
    /// An empty function raises InvalidInput.
    explicit Callback(ValueFunction function) : Callback(adapt(std::move(function))) {}
    /// Adapt double(RealView) to a callback that takes one rank-one real array and returns a real.
    /// The view borrows the native argument storage without a copy. It is valid only during that invocation.
    /// An invocation with another argument count, kind, or rank raises TypeError. An empty function raises InvalidInput.
    static Callback scalar(ScalarFunction function) {
        if (!function) {
            throw InvalidInput("scalar callback function is empty");
        }
        return Callback(Function([function = std::move(function)](const Value& args, Scope&) {
            if (args.size() != 1) {
                throw TypeError("scalar callback requires exactly one positional array");
            }
            const dopt_value* input = nullptr;
            detail::check(dopt_value_list_get(args.native_handle(), 0, &input));
            const auto kind = dopt_value_kind(input);
            if (kind < 0) {
                detail::check(-kind);
            }
            if (kind != DOPT_REAL_ARRAY) {
                throw TypeError("typed array kind does not match the requested element type");
            }
            std::size_t rank = 0;
            const std::size_t* extents = nullptr;
            const void* bytes = nullptr;
            detail::check(dopt_value_array(input, &rank, &extents, &bytes));
            if (rank > 32 || (rank != 0 && !extents)) {
                throw AbiMisuse("native array returned invalid shape storage");
            }
            const std::vector<std::size_t> shape = rank == 0 ? std::vector<std::size_t>{} : std::vector<std::size_t>(extents, extents + rank);
            const auto count = detail::element_count(shape);
            if (count > static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / sizeof(double)) {
                throw AbiMisuse("native array byte count exceeds PTRDIFF_MAX");
            }
            if (count != 0 && !bytes) {
                throw AbiMisuse("native nonempty array has no data");
            }
            if (rank != 1) {
                throw TypeError("scalar callback requires a rank-one real array");
            }
            return Value(function(RealView(static_cast<const double*>(bytes), count)));
        }));
    }
    /// Return a new reference to the callback Value. Pass it as an argument or store it in a record.
    Value value() const { return value_; }
private:
    struct State {
        Function function;
        /// Own one host callable until the ABI releases its final callback reference.
        explicit State(Function input) : function(std::move(input)) {}
    };
    Value value_;
    /// Check a LIST-only callable before registration, then adapt it without changing returned Value kinds.
    static Function adapt(ValueFunction function) {
        if (!function) {
            throw InvalidInput("callback function is empty");
        }
        return [function = std::move(function)](const Value& args, Scope&) { return function(args); };
    }
    /// Register user data. Transfer ownership only after successful ABI registration.
    static Value make(Function function) {
        if (!function) {
            throw InvalidInput("callback function is empty");
        }
        auto state = std::make_unique<State>(std::move(function));
        dopt_callback callback{};
        static_assert(sizeof(dopt_callback) <= (std::numeric_limits<std::uint32_t>::max)(), "callback struct_size exceeds the ABI field");
        callback.struct_size = static_cast<std::uint32_t>(sizeof(dopt_callback));
        callback.flags = 0; // Reserved by the ABI. Every callback stays on its owner thread.
        callback.user_data = state.get();
        callback.invoke = &invoke;
        callback.release = &release_state;
        detail::ValueOut output;
        detail::ErrorOut error;
        const auto status = dopt_value_new_callback(&callback, &output.pointer, &error.pointer);
        if (status == DOPT_OK) {
            (void)state.release(); // The ABI now calls release_state exactly once.
        }
        detail::check(status, error.pointer);
        return Value::adopt(output.take());
    }
    /// Invoke host code without unwinding across C. Transfer only a fresh owned result on success.
    static dopt_status invoke(void* user_data, const dopt_value* args, dopt_scope* raw_scope, dopt_value** result) noexcept {
        if (result) {
            *result = nullptr;
        }
        auto* frame = detail::Invocation::current;
        if (frame && frame->failure) {
            return DOPT_CALLBACK_FAILED;
        }
        try {
            if (!user_data || !args || !raw_scope || !result) {
                throw AbiMisuse("callback received invalid ABI arguments");
            }
            Scope scope(raw_scope);
            // Invalidate copied scopes on success and every exception path.
            struct Expire {
                std::shared_ptr<detail::ScopeState> state;
                ~Expire() noexcept { state->active.store(false); }
            } expire{scope.state_};
            const auto input = Value::clone(args);
            auto output = static_cast<State*>(user_data)->function(input, scope);
            if (frame && frame->failure) {
                return DOPT_CALLBACK_FAILED;
            }
            *result = output.release();
            return DOPT_OK;
        } catch (...) {
            if (frame && !frame->failure) {
                frame->failure = std::current_exception();
            }
            // Report context without allocating; the original exception_ptr remains authoritative.
            if (raw_scope) {
                try {
                    throw;
                } catch (const std::exception& error) {
                    const char* message = error.what();
                    std::size_t length = 0;
                    if (message) {
                        while (message[length] != '\0') {
                            ++length;
                        }
                        (void)dopt_scope_set_message(raw_scope, message, length);
                    }
                } catch (...) {
                    constexpr char message[] = "C++ callback threw a non-standard exception";
                    (void)dopt_scope_set_message(raw_scope, message, sizeof(message) - 1);
                }
            }
            return DOPT_CALLBACK_FAILED;
        }
    }
    /// Release user data once. Never allow a host exception to unwind across C.
    static void release_state(void* user_data) noexcept {
        try {
            delete static_cast<State*>(user_data);
        } catch (...) {
            // C callbacks cannot report destructor failures. No exception crosses the ABI.
        }
    }
};

/// Retain a callback Value for positional arguments, keywords, or records.
inline Value::Value(const Callback& input) : Value(input.value()) {}

/// Check that the loaded native library has C ABI major version 1. Another version raises Unsupported.
/// Call it once at startup, before other work.
inline void require_abi() {
    detail::Invocation invocation;
    const auto version = dopt_abi_version();
    if ((version >> 16) != 1) {
        throw Unsupported("DesignOptRs C++ wrapper requires C ABI major version 1");
    }
}

/// Copy the native registry: every operation and class with its signature, defaults, and documentation.
/// It calls require_abi() first and performs no numerical computation.
inline Value describe() {
    detail::Invocation invocation;
    require_abi();
    detail::ValueOut output;
    detail::ErrorOut error;
    const auto status = dopt_describe(&output.pointer, &error.pointer);
    invocation.finish(status, error.pointer);
    return Value::adopt(output.take());
}

/// Copy the process-wide native counters: leaked_handles, caught_panics, callback_failures, and live handles per kind.
/// Reading them does not reset them. They describe binding health, not the quality of any result.
inline Value diagnostics() {
    detail::Invocation invocation;
    detail::ValueOut output;
    detail::ErrorOut error;
    const auto status = dopt_diagnostics(&output.pointer, &error.pointer);
    invocation.finish(status, error.pointer);
    return Value::adopt(output.take());
}

} // namespace designopt
#endif
