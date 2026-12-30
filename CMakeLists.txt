cmake_minimum_required(VERSION 3.28)
project(source_live_wallpaper VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

if(MSVC)
    # Use /Z7 (embedded debug info) instead of /Zi /FS to avoid mspdbsrv serialization in parallel builds.
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
endif()

option(SLW_BUILD_TESTS "Build unit tests" ON)
option(SLW_BUILD_TOOLS "Build CLI tools (mapdump, viewer)" ON)
option(SLW_BUILD_RUNTIME "Build Windows host, Vulkan RHI, renderer, shaders, and daemon" ${WIN32})
option(SLW_ENABLE_ASAN "Enable AddressSanitizer (+ UBSan on GCC/Clang)" OFF)
option(SLW_ENABLE_TSAN "Enable ThreadSanitizer (mutually exclusive with ASan)" OFF)
option(SLW_ENABLE_FUZZ "Build libFuzzer parser targets (Clang)" OFF)
option(SLW_USE_PCH "Use precompiled headers to accelerate C++ builds" ON)
option(SLW_USE_CCACHE "Use ccache compiler launcher if available" ON)
option(SLW_ENABLE_STEAM_AUDIO "Fetch Steam Audio C SDK headers and stage phonon.dll for dynamic loading" ON)

if(SLW_USE_CCACHE AND NOT CMAKE_C_COMPILER_LAUNCHER AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(SLW_CCACHE_EXECUTABLE
        NAMES ccache ccache.exe
        HINTS "C:/ccache"
    )
    if(SLW_CCACHE_EXECUTABLE)
        message(STATUS "Found ccache: ${SLW_CCACHE_EXECUTABLE}")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND NOT MSVC AND SLW_USE_PCH)
            set(CMAKE_C_COMPILER_LAUNCHER "${CMAKE_COMMAND}" -E env "CCACHE_SLOPPINESS=pch_defines,time_macros" "${SLW_CCACHE_EXECUTABLE}")
            set(CMAKE_CXX_COMPILER_LAUNCHER "${CMAKE_COMMAND}" -E env "CCACHE_SLOPPINESS=pch_defines,time_macros" "${SLW_CCACHE_EXECUTABLE}")
        else()
            set(CMAKE_C_COMPILER_LAUNCHER "${SLW_CCACHE_EXECUTABLE}")
            set(CMAKE_CXX_COMPILER_LAUNCHER "${SLW_CCACHE_EXECUTABLE}")
        endif()
    endif()
endif()

if(MSVC AND SLW_USE_PCH AND CMAKE_CXX_COMPILER_LAUNCHER MATCHES "ccache")
    message(STATUS "Disabling PCH automatically because ccache does not cache MSVC /Yc//Yu PCH calls.")
    set(SLW_USE_PCH OFF)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerOptions)
include(PchHeaders)
include(Dependencies)

# Portable core libraries (always built on Windows & Linux)
add_subdirectory(libs/core)
add_subdirectory(libs/vfs)
add_subdirectory(libs/formats)
add_subdirectory(libs/ecs)
add_subdirectory(libs/scene)
add_subdirectory(libs/physics)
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
    add_subdirectory(libs/rhi/d3d12)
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
            "-DSTEAM_AUDIO_DLL=${SLW_STEAM_AUDIO_DLL_PATH}"
            "-DEXAMPLE_TOML=${CMAKE_SOURCE_DIR}/config/slw.example.toml"
            "-DJOLT_LICENSE=${SLW_JOLT_LICENSE}"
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
