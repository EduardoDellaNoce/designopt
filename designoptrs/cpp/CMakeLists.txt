cmake_minimum_required(VERSION 3.15)
project(DesignOptRs VERSION 0.1.0 LANGUAGES CXX)

# Build the native library separately. This project never builds Rust or starts Python.
set(DESIGNOPT_LIBRARY "" CACHE FILEPATH "DesignOptRs native link library (.lib, .so, or .dylib)")
set(DESIGNOPT_RUNTIME_LIBRARY "" CACHE FILEPATH "Optional native DLL copied beside generator and executables")
set(DESIGNOPT_C_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../crates/designopt-capi/include" CACHE PATH "Directory containing frozen designopt.h")
option(DESIGNOPT_CPP_BUILD_EXAMPLES "Build the educational examples" ON)
option(DESIGNOPT_CPP_BUILD_TESTS "Build separate plain-assert behavior executables" OFF)

if(NOT EXISTS "${DESIGNOPT_LIBRARY}")
    message(FATAL_ERROR "Set DESIGNOPT_LIBRARY to the built designopt_c link library. Build designopt-capi first.")
endif()
if(NOT EXISTS "${DESIGNOPT_C_INCLUDE_DIR}/designopt.h")
    message(FATAL_ERROR "Set DESIGNOPT_C_INCLUDE_DIR to the directory containing designopt.h.")
endif()
if(DESIGNOPT_RUNTIME_LIBRARY AND NOT EXISTS "${DESIGNOPT_RUNTIME_LIBRARY}")
    message(FATAL_ERROR "DESIGNOPT_RUNTIME_LIBRARY does not name an existing native runtime library.")
endif()

add_library(designopt_c UNKNOWN IMPORTED)
set_target_properties(designopt_c PROPERTIES IMPORTED_LOCATION "${DESIGNOPT_LIBRARY}")

# The generator uses the same header-only ownership layer as applications.
# It does not depend on its own generated output.
add_library(designopt_abi INTERFACE)
target_include_directories(designopt_abi INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${DESIGNOPT_C_INCLUDE_DIR}")
target_link_libraries(designopt_abi INTERFACE designopt_c)
# This is the public minimum, not a forced dialect. A consumer can select C++20.
# Qualification uses CMAKE_CXX_STANDARD_REQUIRED to reject a fallback to an older mode.
target_compile_features(designopt_abi INTERFACE cxx_std_17)

# Set target-local compiler controls. No machine-wide flags or defaults change.
function(designopt_cpp_executable target source)
    add_executable(${target} "${source}")
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /EHsc /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(DESIGNOPT_RUNTIME_LIBRARY)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${DESIGNOPT_RUNTIME_LIBRARY}" "$<TARGET_FILE_DIR:${target}>"
            VERBATIM)
    endif()
endfunction()

designopt_cpp_executable(designopt_generate_operations "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_operations.cpp")
target_link_libraries(designopt_generate_operations PRIVATE designopt_abi)

set(designopt_generated_include "${CMAKE_CURRENT_BINARY_DIR}/foreign/include")
set(designopt_generated_header "${designopt_generated_include}/designopt/operations.hpp")
add_custom_command(OUTPUT "${designopt_generated_header}"
    COMMAND "$<TARGET_FILE:designopt_generate_operations>" "${designopt_generated_header}"
    DEPENDS designopt_generate_operations "${DESIGNOPT_LIBRARY}" ${DESIGNOPT_RUNTIME_LIBRARY}
    COMMENT "Generate C++17 facades from native dopt_describe metadata"
    VERBATIM)
add_custom_target(designopt_operations DEPENDS "${designopt_generated_header}")

add_library(designopt_cpp INTERFACE)
add_library(DesignOptRs::DesignOptRs ALIAS designopt_cpp)
target_link_libraries(designopt_cpp INTERFACE designopt_abi)
target_include_directories(designopt_cpp INTERFACE "${designopt_generated_include}")
add_dependencies(designopt_cpp designopt_operations)

if(DESIGNOPT_CPP_BUILD_EXAMPLES)
    file(GLOB_RECURSE designopt_lessons CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.cpp")
    if(NOT designopt_lessons)
        message(FATAL_ERROR "No DesignOptRs C++ examples found")
    endif()
    add_custom_target(designopt_check_examples)
    foreach(source IN LISTS designopt_lessons)
        get_filename_component(example "${source}" NAME_WE)
        designopt_cpp_executable(designopt_${example} "${source}")
        target_link_libraries(designopt_${example} PRIVATE designopt_cpp)
        add_dependencies(designopt_check_examples designopt_${example})
        add_custom_command(TARGET designopt_check_examples POST_BUILD
            COMMAND "$<TARGET_FILE:designopt_${example}>"
            COMMENT "Run ${example}" VERBATIM)
    endforeach()
endif()

if(DESIGNOPT_CPP_BUILD_TESTS)
    enable_testing()
    # Discover family-owned sources automatically. Do not maintain a parallel source inventory.
    file(GLOB designopt_behavior_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp")
    foreach(source IN LISTS designopt_behavior_sources)
        get_filename_component(test_name "${source}" NAME_WE)
        designopt_cpp_executable(designopt_${test_name} "${source}")
        target_link_libraries(designopt_${test_name} PRIVATE designopt_cpp)
        # Plain assert tests must remain active in every user build configuration.
        if(MSVC)
            target_compile_options(designopt_${test_name} PRIVATE /UNDEBUG)
        else()
            target_compile_options(designopt_${test_name} PRIVATE -UNDEBUG)
        endif()
        add_test(NAME ${test_name} COMMAND designopt_${test_name})
    endforeach()
endif()
