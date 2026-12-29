include(FetchContent)

# Build all fetched third-party C/C++ libraries statically
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(FETCHCONTENT_QUIET FALSE)

# Avoid building third-party test suites inside dependencies
set(_slw_saved_build_testing "${BUILD_TESTING}")
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

# ---------------------------------------------------------------------------
# 1. Cross-platform core dependencies
# ---------------------------------------------------------------------------

# GLM
set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG        1.0.3
    GIT_SHALLOW    TRUE
    SYSTEM
)

# miniz (ZIP stored/deflate for BSP pakfile)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_HEADER_ONLY OFF CACHE BOOL "" FORCE)
set(AMALGAMATE_SOURCES OFF CACHE BOOL "" FORCE)
set(INSTALL_PROJECT OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    miniz
    GIT_REPOSITORY https://github.com/richgel999/miniz.git
    GIT_TAG        3.0.2
    GIT_SHALLOW    TRUE
    SYSTEM
)

# xz / liblzma (LZMA lumps & ZIP method 14 decoding)
set(XZ_TOOL_XZ OFF CACHE BOOL "" FORCE)
set(XZ_TOOL_XZDEC OFF CACHE BOOL "" FORCE)
set(XZ_TOOL_LZMADEC OFF CACHE BOOL "" FORCE)
set(XZ_TOOL_LZMAINFO OFF CACHE BOOL "" FORCE)
set(XZ_TOOL_SCRIPTS OFF CACHE BOOL "" FORCE)
set(XZ_DOC OFF CACHE BOOL "" FORCE)
set(XZ_NLS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    xz
    GIT_REPOSITORY https://github.com/tukaani-project/xz.git
    GIT_TAG        v5.8.2
    GIT_SHALLOW    TRUE
    SYSTEM
)

# toml++ (v0.1 configuration)
set(TOML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TOML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG        v3.4.0
    GIT_SHALLOW    TRUE
    SYSTEM
)

# EnTT (header-only sparse-set ECS)
set(ENTT_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(ENTT_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(ENTT_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(ENTT_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
set(ENTT_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    entt
    GIT_REPOSITORY https://github.com/skypjack/entt.git
    GIT_TAG        v3.14.0
    GIT_SHALLOW    TRUE
    SYSTEM
)

# LZ4 (fast chunked compression for SLWC scene disk cache)
FetchContent_Declare(
    lz4
    GIT_REPOSITORY https://github.com/lz4/lz4.git
    GIT_TAG        v1.10.0
    GIT_SHALLOW    TRUE
)

# miniaudio (header-only WAV/MP3 decoder + cross-platform audio playback backend)
FetchContent_Declare(
    miniaudio
    GIT_REPOSITORY https://github.com/mackron/miniaudio.git
    GIT_TAG        0.11.26
    GIT_SHALLOW    TRUE
    EXCLUDE_FROM_ALL
)

FetchContent_MakeAvailable(glm miniz xz tomlplusplus entt lz4 miniaudio)

if(NOT TARGET slw_miniaudio_headers)
    add_library(slw_miniaudio_headers INTERFACE)
    target_include_directories(slw_miniaudio_headers SYSTEM INTERFACE
        "${miniaudio_SOURCE_DIR}"
    )
endif()

set(SLW_STEAM_AUDIO_DLL_PATH "")
if(SLW_ENABLE_STEAM_AUDIO)
    FetchContent_Declare(
        steamaudio
        URL            https://github.com/ValveSoftware/steam-audio/releases/download/v4.8.1/steamaudio_4.8.1.zip
        URL_HASH       SHA256=4a0aa5ec1176f38f0b0993a37c2259d9e86f27e22d5e24f83ec4c3cb9a1d5449
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(steamaudio)

    if(NOT TARGET slw_steamaudio_headers)
        add_library(slw_steamaudio_headers INTERFACE)
        target_include_directories(slw_steamaudio_headers SYSTEM INTERFACE
            "${steamaudio_SOURCE_DIR}/include"
        )
        target_compile_definitions(slw_steamaudio_headers INTERFACE SLW_HAS_STEAM_AUDIO_HEADERS=1)
    endif()
    if(WIN32 AND EXISTS "${steamaudio_SOURCE_DIR}/lib/windows-x64/phonon.dll")
        set(SLW_STEAM_AUDIO_DLL_PATH "${steamaudio_SOURCE_DIR}/lib/windows-x64/phonon.dll")
    endif()
else()
    if(NOT TARGET slw_steamaudio_headers)
        add_library(slw_steamaudio_headers INTERFACE)
    endif()
endif()

function(slw_stage_steam_audio_dll target_name)
    if(WIN32 AND SLW_STEAM_AUDIO_DLL_PATH AND EXISTS "${SLW_STEAM_AUDIO_DLL_PATH}")
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${SLW_STEAM_AUDIO_DLL_PATH}"
                "$<TARGET_FILE_DIR:${target_name}>/phonon.dll"
            COMMENT "Staging Steam Audio phonon.dll next to ${target_name}"
        )
    endif()
endfunction()

if(NOT TARGET LZ4::lz4)
    add_library(slw_lz4 STATIC
        "${lz4_SOURCE_DIR}/lib/lz4.c"
    )
    target_include_directories(slw_lz4 SYSTEM PUBLIC
        "${lz4_SOURCE_DIR}/lib"
    )
    add_library(LZ4::lz4 ALIAS slw_lz4)
endif()

# Normalize target aliases across FetchContent builds
if(TARGET miniz AND NOT TARGET miniz::miniz)
    add_library(miniz::miniz ALIAS miniz)
endif()

if(TARGET liblzma AND NOT TARGET LibLZMA::LibLZMA)
    add_library(slw_liblzma INTERFACE)
    target_link_libraries(slw_liblzma INTERFACE liblzma)
    target_include_directories(slw_liblzma SYSTEM INTERFACE "${xz_SOURCE_DIR}/src/liblzma/api")
    add_library(LibLZMA::LibLZMA ALIAS slw_liblzma)
endif()

# ---------------------------------------------------------------------------
# 2. Windows runtime graphics stack (Vulkan 1.3)
# ---------------------------------------------------------------------------

if(SLW_BUILD_RUNTIME)
    set(VULKAN_HEADERS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(VULKAN_HEADERS_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        Vulkan-Headers
        GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
        GIT_TAG        vulkan-sdk-1.4.370.0
        GIT_SHALLOW    TRUE
        SYSTEM
    )
    FetchContent_MakeAvailable(Vulkan-Headers)

    set(VOLK_PULL_IN_VULKAN ON CACHE BOOL "" FORCE)
    set(VULKAN_HEADERS_INSTALL_DIR "${vulkan-headers_SOURCE_DIR}" CACHE PATH "" FORCE)
    set(VOLK_INSTALL OFF CACHE BOOL "" FORCE)
    if(WIN32)
        set(VOLK_STATIC_DEFINES VK_USE_PLATFORM_WIN32_KHR CACHE STRING "" FORCE)
    endif()
    FetchContent_Declare(
        volk
        GIT_REPOSITORY https://github.com/zeux/volk.git
        GIT_TAG        vulkan-sdk-1.4.370.0
        GIT_SHALLOW    TRUE
        SYSTEM
    )

    set(VMA_BUILD_DOCUMENTATION OFF CACHE BOOL "" FORCE)
    set(VMA_BUILD_SAMPLE OFF CACHE BOOL "" FORCE)
    set(VMA_BUILD_SAMPLE_SHADERS OFF CACHE BOOL "" FORCE)
    set(VMA_STATIC_VULKAN_FUNCTIONS OFF CACHE BOOL "" FORCE)
    set(VMA_DYNAMIC_VULKAN_FUNCTIONS ON CACHE BOOL "" FORCE)
    FetchContent_Declare(
        VulkanMemoryAllocator
        GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
        GIT_TAG        v3.5.0
        GIT_SHALLOW    TRUE
        SYSTEM
    )

    FetchContent_MakeAvailable(volk VulkanMemoryAllocator)

    if(TARGET volk AND NOT TARGET volk::volk)
        add_library(volk::volk ALIAS volk)
    endif()
    if(TARGET VulkanMemoryAllocator AND NOT TARGET GPUOpen::VulkanMemoryAllocator)
        add_library(GPUOpen::VulkanMemoryAllocator ALIAS VulkanMemoryAllocator)
    endif()

    # Dear ImGui (v0.2 slw-ui settings window)
    FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG        v1.91.8
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(imgui)

    if(NOT TARGET imgui::win32_dx11)
        add_library(slw_imgui_win32_dx11 STATIC
            "${imgui_SOURCE_DIR}/imgui.cpp"
            "${imgui_SOURCE_DIR}/imgui_draw.cpp"
            "${imgui_SOURCE_DIR}/imgui_tables.cpp"
            "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
            "${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp"
            "${imgui_SOURCE_DIR}/backends/imgui_impl_dx11.cpp"
        )
        target_include_directories(slw_imgui_win32_dx11 SYSTEM PUBLIC
            "${imgui_SOURCE_DIR}"
            "${imgui_SOURCE_DIR}/backends"
        )
        target_link_libraries(slw_imgui_win32_dx11 PUBLIC d3d11 dxgi dwmapi)
        add_library(imgui::win32_dx11 ALIAS slw_imgui_win32_dx11)
    endif()
endif()

# ---------------------------------------------------------------------------
# 3. Unit test framework
# ---------------------------------------------------------------------------

if(SLW_BUILD_TESTS)
    set(DOCTEST_WITH_TESTS OFF CACHE BOOL "" FORCE)
    set(DOCTEST_WITH_MAIN_IN_STATIC_LIB OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        doctest
        GIT_REPOSITORY https://github.com/doctest/doctest.git
        GIT_TAG        v2.4.11
        GIT_SHALLOW    TRUE
        SYSTEM
    )
    FetchContent_MakeAvailable(doctest)
endif()

# Restore BUILD_TESTING for project tests
if(_slw_saved_build_testing)
    set(BUILD_TESTING "${_slw_saved_build_testing}" CACHE BOOL "" FORCE)
endif()
