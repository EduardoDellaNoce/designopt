// Generate thin C++17 facades from the complete native registry Value tree.
// This program calls dopt_describe only. It performs no numerical operation.
#include <designopt/designopt.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace {
using designopt::Value;

/// Escape arbitrary UTF-8 bytes as a C++ string literal without locale-dependent conversion.
std::string literal(const std::string& input) {
    constexpr char octal[] = "01234567";
    std::string output = "\"";
    for (char raw_byte : input) {
        const auto byte = static_cast<unsigned char>(raw_byte);
        if (byte == '"' || byte == '\\') {
            output += '\\';
            output += static_cast<char>(byte);
        } else if (byte >= 32 && byte <= 126) {
            output += static_cast<char>(byte);
        } else {
            output += '\\';
            output += octal[(byte >> 6) & 7];
            output += octal[(byte >> 3) & 7];
            output += octal[byte & 7];
        }
    }
    return output + '"';
}

/// Map a native name component to a legal, nonreserved C++17 identifier.
std::string identifier(const std::string& name) {
    static const std::set<std::string> keywords{
        "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break",
        "case", "catch", "char", "char16_t", "char32_t", "class", "compl", "const", "constexpr",
        "const_cast", "continue", "decltype", "default", "delete", "do", "double", "dynamic_cast",
        "else", "enum", "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
        "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
        "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register",
        "reinterpret_cast", "return", "short", "signed", "sizeof", "static", "static_assert",
        "static_cast", "struct", "switch", "template", "this", "thread_local", "throw", "true",
        "try", "typedef", "typeid", "typename", "union", "unsigned", "using", "virtual", "void",
        "volatile", "wchar_t", "while", "xor", "xor_eq"
    };
    if (name.empty()) {
        throw designopt::InvalidInput("registry contains an empty name component");
    }
    std::string output;
    for (char raw_character : name) {
        const auto character = static_cast<unsigned char>(raw_character);
        const bool alpha = (character >= 'A' && character <= 'Z') || (character >= 'a' && character <= 'z');
        const bool digit = character >= '0' && character <= '9';
        if (!alpha && !digit && character != '_') {
            throw designopt::InvalidInput("registry name is not a C++ identifier component: " + name);
        }
        output += static_cast<char>(character);
    }
    if (output.front() >= '0' && output.front() <= '9') {
        output = "native_" + output;
    }
    // Avoid implementation-reserved leading underscores and double underscores.
    if (output.front() == '_' || output.find("__") != std::string::npos) {
        std::string cleaned;
        for (char character : output) {
            if (character != '_' || (!cleaned.empty() && cleaned.back() != '_')) {
                cleaned += character;
            }
        }
        output = "native_" + cleaned;
    }
    if (keywords.count(output) != 0) {
        output += '_';
    }
    return output;
}

/// Split a qualified operation name at dots. Empty components are invalid.
std::vector<std::string> components(const std::string& name) {
    std::vector<std::string> result;
    std::size_t start = 0;
    for (;;) {
        const auto stop = name.find('.', start);
        const auto part = name.substr(start, stop == std::string::npos ? stop : stop - start);
        (void)identifier(part);
        result.push_back(part);
        if (stop == std::string::npos) {
            return result;
        }
        start = stop + 1;
    }
}

/// Append line comments safely. Native documentation cannot close a comment or splice a source line.
void comment(std::ostream& output, const std::string& text, const std::string& indent) {
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const auto last = line.find_last_not_of(" \t");
        if (last != std::string::npos && line[last] == '\\') {
            line += " [native documentation line end]";
        }
        output << indent << "/// " << line << '\n';
    }
}

/// Write behavior and parameter metadata. Outputs remain generic Values with every native result field.
void documentation(std::ostream& output, const Value& descriptor, const std::string& indent, const std::string& result_doc) {
    comment(output, descriptor["doc"].as_text(), indent);
    comment(output, "Native name: " + descriptor["name"].as_text() + ". " + result_doc, indent);
    const auto params = descriptor["params"];
    for (std::size_t index = 0; index < params.size(); ++index) {
        const auto param = params[index];
        std::string text = "Input " + param["name"].as_text() + ": " + param["kind"].as_text();
        text += param["required"].as_bool() ? ", required" : ", optional";
        text += param["keyword_only"].as_bool() ? ", keyword only" : ", positional or keyword";
        const auto default_doc = param["default_doc"];
        if (!default_doc.is_none()) {
            text += ", default " + default_doc.as_text();
        }
        comment(output, text + '.', indent);
    }
}

/// Emit a generic-Args and variadic forwarding pair for a free function, method, or static factory.
void forwarding(std::ostream& output, const Value& descriptor, const std::string& cpp_name,
                const std::string& indent, bool member, bool factory = false) {
    documentation(output, descriptor, indent, "Return the complete native Value. Binding success does not certify convergence.");
    const auto native_name = descriptor["name"].as_text();
    const std::string prefix = factory ? "static " : member ? "" : "inline ";
    const std::string suffix = member && !factory ? " const" : "";
    output << indent << prefix << "designopt::Value " << cpp_name << "(const designopt::Args& args = designopt::Args{})" << suffix << " {\n";
    output << indent << "    return " << (member && !factory ? "designopt::Object::method(" : "designopt::call(") << literal(native_name) << ", args);\n";
    output << indent << "}\n";
    comment(output, "Convert positional values and kw(name,value) arguments with the same native signature and complete output.", indent);
    output << indent << "template<class... T, std::enable_if_t<designopt::detail::argument_pack<T...>, int> = 0>\n";
    output << indent << prefix << "designopt::Value " << cpp_name << "(T&&... args)" << suffix << " {\n";
    // Qualifying dispatch avoids accidental recursion and works even when a native method is named method.
    output << indent << "    return " << (member && !factory ? "designopt::Object::method(" : "designopt::call(") << literal(native_name)
           << ", designopt::detail::make_args(std::forward<T>(args)...));\n";
    output << indent << "}\n\n";
}

/// Gather a class's mapped member names. Reject collisions after C++ identifier conversion.
std::set<std::string> members(const Value& descriptor) {
    std::set<std::string> result;
    const auto class_name = identifier(descriptor["name"].as_text());
    for (const auto* category : {"methods", "getters"}) {
        const auto values = descriptor[category];
        for (std::size_t index = 0; index < values.size(); ++index) {
            const auto name = identifier(values[index]["name"].as_text());
            if (name == class_name || !result.insert(name).second) {
                throw designopt::InvalidInput("C++ member name collision in class " + class_name + ": " + name);
            }
        }
    }
    return result;
}

/// Emit one registered native class. Missing constructors do not acquire invented public defaults.
void class_facade(std::ostream& output, const Value& descriptor, const Value& operations) {
    const auto native_name = descriptor["name"].as_text();
    const auto cpp_name = identifier(native_name);
    const auto occupied = members(descriptor);
    comment(output, descriptor["doc"].as_text(), "");
    comment(output, "Own a native " + native_name + " object. Methods return complete Values.", "");
    output << "class " << cpp_name << " : public designopt::Object {\npublic:\n";
    comment(output, "Retain or move an existing Object of the exact native class. Other classes raise TypeError.", "    ");
    output << "    explicit " << cpp_name << "(designopt::Object object) : designopt::Object(std::move(object)) {\n";
    output << "        if (designopt::Object::class_name() != " << literal(native_name) << ") {\n";
    output << "            throw designopt::TypeError(" << literal("expected native class " + native_name) << ");\n        }\n    }\n";
    const auto constructor = descriptor["constructor"];
    if (!constructor.is_none()) {
        documentation(output, constructor, "    ", "Construct one native object with the registry's defaults and validation.");
        output << "    explicit " << cpp_name << "(const designopt::Args& args = designopt::Args{}) : designopt::Object(designopt::new_object(" << literal(native_name) << ", args)) {}\n";
        comment(output, "Construct with positional values and kw(name,value). Native code validates numerical domains.", "    ");
        output << "    template<class First, class... Rest, std::enable_if_t<designopt::detail::argument_pack<First, Rest...>\n";
        output << "        && !std::is_same_v<std::decay_t<First>, " << cpp_name << "> && !std::is_same_v<std::decay_t<First>, designopt::Object>, int> = 0>\n";
        output << "    explicit " << cpp_name << "(First&& first, Rest&&... rest)\n";
        output << "        : designopt::Object(designopt::new_object(" << literal(native_name) << ", designopt::detail::make_args(std::forward<First>(first), std::forward<Rest>(rest)...))) {}\n";
    } else {
        comment(output, "This class has no public native constructor. Use its registered factory, then wrap the returned Object.", "    ");
    }
    output << '\n';
    for (const auto* category : {"methods", "getters"}) {
        const auto values = descriptor[category];
        for (std::size_t index = 0; index < values.size(); ++index) {
            const auto member = values[index];
            forwarding(output, member, identifier(member["name"].as_text()), "    ", true);
        }
    }
    for (std::size_t index = 0; index < operations.size(); ++index) {
        const auto operation = operations[index];
        const auto parts = components(operation["name"].as_text());
        if (parts.size() == 2 && parts[0] == native_name) {
            const auto name = identifier(parts[1]);
            if (name != cpp_name && occupied.count(name) == 0) {
                forwarding(output, operation, name, "    ", false, true);
            } else {
                comment(output, "Factory " + operation["name"].as_text() + " is available under designopt::operations to avoid a member collision.", "    ");
            }
        }
    }
    output << "};\n\n";
}

/// Validate registry schema and emit the full facade source before changing an output file.
std::string generate(const Value& registry) {
    if (registry["schema"].as_text() != "designopt.bridge.registry/1") {
        throw designopt::Unsupported("C++ generator requires registry schema designopt.bridge.registry/1");
    }
    const auto operations = registry["operations"];
    const auto classes = registry["classes"];
    // These names belong to the wrapper. Never silently hide a native operation behind one of them.
    std::set<std::string> names{
        "Value", "Object", "Callback", "Scope", "Args", "Error", "InvalidInput", "TypeError", "NumericalError",
        "EvaluationError", "IoError", "CallbackFailed", "Unsupported", "Busy", "WrongThread", "AbiMisuse", "Panic",
        "Array", "ArrayView", "RealView", "RealArray", "BoolArray", "IndexArray", "PlainValue", "PlainKind", "Keyword", "CallResult", "ObjectResult",
        "WarningHandler", "ScopedWarningHandler", "call", "call_with_warnings", "new_object", "new_object_with_warnings",
        "describe", "diagnostics", "require_abi", "last_error_details", "kw", "set_warning_handler", "detail", "operations"
    };
    std::ostringstream output;
    output << "#ifndef DESIGNOPT_CPP_GENERATED_OPERATIONS_HPP\n#define DESIGNOPT_CPP_GENERATED_OPERATIONS_HPP\n\n";
    output << "// Generated from dopt_describe. Do not edit this build output.\n";
    comment(output, "Native package version: " + registry["version"].as_text(), "");
    output << "#include <designopt/designopt.hpp>\n\nnamespace designopt {\n\n";
    for (std::size_t index = 0; index < classes.size(); ++index) {
        const auto descriptor = classes[index];
        const auto native_name = descriptor["name"].as_text();
        if (components(native_name).size() != 1 || !names.insert(identifier(native_name)).second) {
            throw designopt::InvalidInput("C++ class name collision or unsupported qualified class: " + native_name);
        }
    }
    for (std::size_t index = 0; index < operations.size(); ++index) {
        const auto operation = operations[index];
        const auto parts = components(operation["name"].as_text());
        if (parts.size() == 1) {
            if (!names.insert(identifier(parts[0])).second) {
                throw designopt::InvalidInput("C++ operation name collision: " + parts[0]);
            }
            forwarding(output, operation, identifier(parts[0]), "", false);
        }
    }
    // Qualified operation names have a stable mapping independent of public class constructors.
    // Reopen namespaces per operation; no order-dependent class declaration is required.
    std::set<std::string> qualified_functions;
    std::set<std::string> qualified_namespaces;
    for (std::size_t index = 0; index < operations.size(); ++index) {
        const auto operation = operations[index];
        const auto parts = components(operation["name"].as_text());
        if (parts.size() == 1) {
            continue;
        }
        std::string prefix;
        std::vector<std::string> namespaces;
        for (std::size_t part = 0; part + 1 < parts.size(); ++part) {
            prefix += "::" + identifier(parts[part]);
            if (qualified_functions.count(prefix) != 0) {
                throw designopt::InvalidInput("qualified C++ operation conflicts with a namespace: " + prefix);
            }
            qualified_namespaces.insert(prefix);
            namespaces.push_back(identifier(parts[part]));
        }
        const auto name = identifier(parts.back());
        const auto key = prefix + "::" + name;
        if (qualified_namespaces.count(key) != 0 || !qualified_functions.insert(key).second) {
            throw designopt::InvalidInput("qualified C++ operation name collision: " + key);
        }
        output << "namespace operations { ";
        for (const auto& name_space : namespaces) {
            output << "namespace " << name_space << " { ";
        }
        output << '\n';
        forwarding(output, operation, name, "", false);
        for (std::size_t part = 0; part < namespaces.size(); ++part) {
            output << "} ";
        }
        output << "} // namespace operations\n\n";
    }
    for (std::size_t index = 0; index < classes.size(); ++index) {
        class_facade(output, classes[index], operations);
    }
    output << "} // namespace designopt\n#endif\n";
    return output.str();
}
} // namespace

/// Write operations.hpp to argv[1]. Return nonzero for missing libraries, malformed metadata, or file errors.
int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            std::cerr << "Usage: designopt_generate_operations <output-operations.hpp>\n";
            return 2;
        }
        const auto source = generate(designopt::describe());
        const std::filesystem::path destination(argv[1]);
        if (!destination.parent_path().empty()) {
            std::filesystem::create_directories(destination.parent_path());
        }
        std::ofstream output(destination, std::ios::binary | std::ios::trunc);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output << source;
        output.close();
        std::cout << "Generated C++ facades from the native registry: " << destination.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "C++ facade generation failed: " << error.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "C++ facade generation failed with a non-standard exception\n";
        return 1;
    }
}
