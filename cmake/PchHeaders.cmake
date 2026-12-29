# Shared precompiled header list for fast C++23 builds.
# Keep strictly limited to stable standard-library and GLM core headers
# (no Win32, Vulkan, EnTT, or project headers that would limit portability or churn rebuilds).
set(SLW_PCH_HEADERS
    <algorithm>
    <array>
    <cmath>
    <cstddef>
    <cstdint>
    <cstring>
    <expected>
    <filesystem>
    <format>
    <memory>
    <optional>
    <span>
    <string>
    <string_view>
    <unordered_map>
    <utility>
    <vector>
    <glm/vec2.hpp>
    <glm/vec3.hpp>
    <glm/vec4.hpp>
    <glm/mat4x4.hpp>
    <glm/gtc/quaternion.hpp>
)

function(slw_reuse_pch TARGET_NAME PCH_OWNER)
    if(SLW_USE_PCH)
        target_precompile_headers(${TARGET_NAME} REUSE_FROM ${PCH_OWNER})
    endif()
endfunction()
