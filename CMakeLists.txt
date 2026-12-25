cmake_minimum_required(VERSION 3.28)
project(source_live_wallpaper VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SLW_BUILD_TESTS "Build unit tests" ON)
option(SLW_BUILD_TOOLS "Build CLI tools (mapdump, viewer)" ON)
option(SLW_BUILD_RUNTIME "Build Windows host, Vulkan RHI, renderer, shaders, and daemon" ${WIN32})
option(SLW_ENABLE_ASAN "Enable AddressSanitizer (+ UBSan on GCC/Clang)" OFF)
option(SLW_ENABLE_TSAN "Enable ThreadSanitizer (mutually exclusive with ASan)" OFF)
option(SLW_ENABLE_FUZZ "Build libFuzzer parser targets (Clang)" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerOptions)
include(Dependencies)

# Portable core libraries (always built on Windows & Linux)
add_subdirectory(libs/core)
add_subdirectory(libs/vfs)
add_subdirectory(libs/formats)
add_subdirectory(libs/ecs)
add_subdirectory(libs/scene)
add_subdirectory(libs/sim)
add_subdirectory(libs/audio)
add_subdirectory(libs/ipc)

if(SLW_BUILD_TOOLS)
    add_subdirectory(tools/mapdump)
    add_subdirectory(tools/mdldump)
endif()

# Windows runtime & graphics stack
if(SLW_BUILD_RUNTIME)
    if(NOT WIN32)
        message(FATAL_ERROR "SLW_BUILD_RUNTIME is currently Windows-only in v0.1-v0.3.")
    endif()
    include(ShaderCompile)

    add_subdirectory(shaders)
    add_subdirectory(libs/rhi/interface)
    add_subdirectory(libs/rhi/vulkan)
    add_subdirectory(libs/renderer)
    add_subdirectory(libs/host/win32)
    add_subdirectory(apps/daemon)
    add_subdirectory(apps/ui)

    if(SLW_BUILD_TOOLS)
        add_subdirectory(tools/viewer)
    endif()

    set(SLW_PORTABLE_DIR "${CMAKE_BINARY_DIR}/portable/source-live-wallpaper-v${PROJECT_VERSION}-win64")
    set(SLW_PORTABLE_ZIP "${CMAKE_BINARY_DIR}/portable/source-live-wallpaper-v${PROJECT_VERSION}-win64.zip")
    add_custom_target(slw-package
        COMMAND "${CMAKE_COMMAND}"
            "-DDAEMON_EXE=$<TARGET_FILE:slw-daemon>"
            "-DUI_EXE=$<TARGET_FILE:slw-ui>"
            "-DSHADER_DIR=${SLW_SHADER_OUTPUT_DIR}"
            "-DEXAMPLE_TOML=${CMAKE_SOURCE_DIR}/config/slw.example.toml"
            "-DREADME_FILE=${CMAKE_SOURCE_DIR}/README.md"
            "-DOUT_DIR=${SLW_PORTABLE_DIR}"
            "-DZIP_FILE=${SLW_PORTABLE_ZIP}"
            -P "${CMAKE_SOURCE_DIR}/cmake/PackagePortable.cmake"
        DEPENDS slw-daemon slw-ui slw_shaders
        COMMENT "Assembling portable Windows package (${SLW_PORTABLE_ZIP})"
        VERBATIM
    )
endif()

if(SLW_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(SLW_ENABLE_FUZZ)
    add_subdirectory(tests/fuzz)
endif()
