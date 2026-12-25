if(SLW_ENABLE_ASAN AND SLW_ENABLE_TSAN)
    message(FATAL_ERROR "SLW_ENABLE_ASAN and SLW_ENABLE_TSAN cannot be enabled simultaneously.")
endif()

if(SLW_ENABLE_FUZZ AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "SLW_ENABLE_FUZZ requires Clang (use linux-clang-fuzz preset).")
endif()

# Check minimum compiler versions for C++23 std::expected
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND NOT MSVC)
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19.0)
        message(FATAL_ERROR "Clang 19+ is required on Linux for libstdc++ std::expected compatibility.")
    endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13.0)
        message(FATAL_ERROR "GCC 13+ is required for C++23 support.")
    endif()
endif()

add_library(slw_compiler_options INTERFACE)
target_compile_features(slw_compiler_options INTERFACE cxx_std_23)

if(WIN32)
    target_compile_definitions(slw_compiler_options INTERFACE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        UNICODE
        _UNICODE
    )
endif()

if(MSVC)
    string(REGEX REPLACE "/W[0-4]" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    target_compile_options(slw_compiler_options INTERFACE
        /W4
        /permissive-
        /utf-8
        /Zc:__cplusplus
        /Zc:preprocessor
    )
    if(SLW_ENABLE_ASAN)
        target_compile_options(slw_compiler_options INTERFACE /fsanitize=address)
    endif()
else()
    target_compile_options(slw_compiler_options INTERFACE
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wsign-conversion
        -Wno-missing-field-initializers
    )
    if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        # Win32 COM macros (__uuidof / IID_PPV_ARGS) emit -Wlanguage-extension-token under -Wpedantic.
        target_compile_options(slw_compiler_options INTERFACE -Wno-language-extension-token)
    endif()
    if(SLW_ENABLE_ASAN)
        target_compile_options(slw_compiler_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(slw_compiler_options INTERFACE -fsanitize=address,undefined)
    elseif(SLW_ENABLE_TSAN)
        target_compile_options(slw_compiler_options INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
        target_link_options(slw_compiler_options INTERFACE -fsanitize=thread)
    endif()
endif()

# Applied PRIVATE to non-test targets so daemon & libs remain exception-free while tests can use exceptions.
add_library(slw_no_exceptions INTERFACE)
target_compile_definitions(slw_no_exceptions INTERFACE TOML_EXCEPTIONS=0 ENTT_NOEXCEPTION)
if(MSVC)
    target_compile_options(slw_no_exceptions INTERFACE /EHs-c- /wd4530)
    target_compile_definitions(slw_no_exceptions INTERFACE _HAS_EXCEPTIONS=0)
else()
    target_compile_options(slw_no_exceptions INTERFACE -fno-exceptions)
    if(CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
        target_compile_definitions(slw_no_exceptions INTERFACE _HAS_EXCEPTIONS=0)
    endif()
endif()
