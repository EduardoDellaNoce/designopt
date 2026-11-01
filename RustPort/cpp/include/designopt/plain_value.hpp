#ifndef DESIGNOPT_CPP_PLAIN_VALUE_HPP
#define DESIGNOPT_CPP_PLAIN_VALUE_HPP

// Pure C++ data for error evidence. This file includes no native ABI header.
// Copies and destruction use only standard-library storage on any host thread.
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace designopt {

/// Own typed elements with explicit rank and row-major logical element order.
template<class T>
struct Array {
    std::vector<std::size_t> shape;
    std::vector<T> data;
};
using RealArray = Array<double>;
using BoolArray = Array<std::uint8_t>;
using IndexArray = Array<std::uint64_t>;

/// Identify pure data kinds. Their tags match transport data kinds, without objects or callbacks.
enum class PlainKind : std::int32_t {
    none = 0, boolean = 1, integer = 2, unsigned_integer = 3, real = 4,
    text = 5, list = 6, record = 7, real_array = 8, bool_array = 9, index_array = 10
};

/// Own a complete pure data tree. No alternative can retain native handles or host callbacks.
/// Scalar and array reads preserve exact kinds. They do not perform numerical conversion.
class PlainValue {
public:
    using List = std::vector<PlainValue>;
    using Record = std::vector<std::pair<std::string, PlainValue>>;
    using Storage = std::variant<std::monostate, bool, std::int64_t, std::uint64_t, double,
                                 std::string, List, Record, RealArray, BoolArray, IndexArray>;

    /// Construct pure None without allocating or accessing native state.
    PlainValue() noexcept = default;
    /// Own the supplied exact-kind standard-library storage. No native handle is accepted.
    explicit PlainValue(Storage storage) noexcept : storage_(std::move(storage)) {}
    /// Own a supported exact storage type. Use int64_t and uint64_t for integer domains.
    template<class T>
    static PlainValue from(T data) {
        return PlainValue(Storage(std::in_place_type<T>, std::move(data)));
    }
    /// Return this value's exact pure-data kind.
    PlainKind kind() const noexcept { return static_cast<PlainKind>(storage_.index()); }
    /// Return true only for None. NaN, empty arrays, and zero remain present values.
    bool is_none() const noexcept { return std::holds_alternative<std::monostate>(storage_); }
    /// Borrow all storage for generic inspection. The reference lasts until this tree changes or dies.
    const Storage& storage() const noexcept { return storage_; }
    /// Borrow one exact storage type. A mismatched kind raises std::bad_variant_access.
    template<class T>
    const T& get() const { return std::get<T>(storage_); }
    /// Read an exact Boolean. Numeric values are not converted.
    bool as_bool() const { return get<bool>(); }
    /// Read an exact signed 64-bit integer. Unsigned values and reals are not converted.
    std::int64_t as_int() const { return get<std::int64_t>(); }
    /// Read an exact unsigned 64-bit integer. Signed values and reals are not converted.
    std::uint64_t as_uint() const { return get<std::uint64_t>(); }
    /// Read an exact binary64 real, retaining nonfinite values and signed zero.
    double as_real() const { return get<double>(); }
    /// Borrow UTF-8 text, including embedded NUL bytes, until this tree changes or dies.
    const std::string& as_text() const { return get<std::string>(); }
    /// Borrow ordered list elements until this tree changes or dies.
    const List& as_list() const { return get<List>(); }
    /// Borrow ordered key-value entries until this tree changes or dies.
    const Record& as_record() const { return get<Record>(); }
    /// Borrow real array shape and row-major data until this tree changes or dies.
    const RealArray& as_real_array() const { return get<RealArray>(); }
    /// Borrow Boolean byte array shape and row-major data until this tree changes or dies.
    const BoolArray& as_bool_array() const { return get<BoolArray>(); }
    /// Borrow unsigned index array shape and row-major data until this tree changes or dies.
    const IndexArray& as_index_array() const { return get<IndexArray>(); }
    /// Borrow a record field. Missing keys raise std::out_of_range; a wrong kind raises std::bad_variant_access.
    const PlainValue& operator[](std::string_view key) const {
        for (const auto& entry : as_record()) {
            if (entry.first == key) {
                return entry.second;
            }
        }
        throw std::out_of_range("pure record key is missing: " + std::string(key));
    }
    /// Borrow a zero-based list element. Invalid indices raise std::out_of_range.
    const PlainValue& operator[](std::size_t index) const { return as_list().at(index); }
    /// Test record membership without treating a stored None as an absent key.
    bool contains(std::string_view key) const {
        for (const auto& entry : as_record()) {
            if (entry.first == key) {
                return true;
            }
        }
        return false;
    }
    /// Copy record keys in their original insertion order.
    std::vector<std::string> keys() const {
        std::vector<std::string> output;
        output.reserve(as_record().size());
        for (const auto& entry : as_record()) {
            output.push_back(entry.first);
        }
        return output;
    }
    /// Return list or record length, or typed array element count. Other kinds raise std::invalid_argument.
    std::size_t size() const {
        switch (kind()) {
        case PlainKind::list: return as_list().size();
        case PlainKind::record: return as_record().size();
        case PlainKind::real_array: return as_real_array().data.size();
        case PlainKind::bool_array: return as_bool_array().data.size();
        case PlainKind::index_array: return as_index_array().data.size();
        default: throw std::invalid_argument("pure size requires a list, record, or typed array");
        }
    }
    /// Map only None to std::nullopt. A present real can still be NaN or infinity.
    std::optional<double> optional_real() const {
        return is_none() ? std::nullopt : std::optional<double>(as_real());
    }
private:
    Storage storage_;
};

} // namespace designopt
#endif
