#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/keyvalues.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

enum class ShaderKind : uint8_t {
    LightmappedGeneric = 0,
    WorldVertexTransition,
    UnlitGeneric,
    UnlitTwoTexture,
    VertexLitGeneric,
    Water,
    Sky,
    Sprite,
    Patch,   // Only seen in raw unresolved ParseVmtRaw()
    Unknown, // Falls back to LightmappedGeneric rendering in M3 (Spec v3.1 Section 6.3)
};

[[nodiscard]] std::string_view ShaderKindName(ShaderKind kind) noexcept;
[[nodiscard]] ShaderKind ClassifyShaderName(std::string_view shaderName) noexcept;

struct VmtMaterial {
    std::string materialPath;       // Normalized virtual path (e.g. "materials/brick/brickwall001a.vmt")
    std::string rawShaderName;      // Lowercase shader name after Patch resolution
    ShaderKind shader = ShaderKind::LightmappedGeneric;
    bool usedFallback = false;      // True when rawShaderName was unsupported -> fallback to LightmappedGeneric
    bool wasPatched = false;
    uint32_t patchDepth = 0;

    // Normalized texture paths (e.g. "materials/brick/brickwall001a.vtf")
    std::string baseTexture;
    std::string baseTexture2;
    std::string hdrCompressedTexture;
    std::string bumpMap;
    std::string normalMap;
    std::string bumpMap2;
    std::string envMap;
    std::string envMapMask;
    std::string detailTexture;
    std::string refractTexture;

    bool alphaTest = false;
    float alphaTestReference = 0.5f;
    bool translucent = false;
    bool additive = false;
    bool noCull = false;
    bool selfIllum = false;
    bool noDraw = false;
    bool mod2x = false;
    bool noSrgb = false;
    bool noFog = false;
    bool baseAlphaEnvMapMask = false;
    bool normalMapAlphaEnvMapMask = false;
    float alpha = 1.0f;
    glm::vec3 color{ 1.0f, 1.0f, 1.0f };
    glm::vec3 envMapTint{ 1.0f, 1.0f, 1.0f };

    // Water parameters (M7)
    bool isWaterAbove = true;
    bool waterFogEnable = true;
    float waterRefractAmount = 0.5f;
    float waterReflectAmount = 0.5f;
    float waterFogStart = 0.0f;
    float waterFogEnd = 256.0f;
    glm::vec3 waterFogColor{ 0.08f, 0.14f, 0.18f };
    glm::vec3 waterRefractTint{ 1.0f, 1.0f, 1.0f };
    glm::vec3 waterReflectTint{ 1.0f, 1.0f, 1.0f };
    glm::vec2 waterScroll1{ 0.0f, 0.0f };
    glm::vec2 waterScroll2{ 0.0f, 0.0f };
    bool hasWaterScroll = false;

    // TextureScroll proxy velocities (UV units / second)
    glm::vec2 baseTexScroll{ 0.0f, 0.0f };
    glm::vec2 tex2Scroll{ 0.0f, 0.0f };
    glm::vec2 bumpTexScroll{ 0.0f, 0.0f };

    // VFS mount sources consulted while loading/resolving this material (for cache invalidation on map swap).
    std::vector<vfs::MountSourceId> sourceIds;

    // Full merged KeyValues tree after Patch resolution and DX9/HDR subblock overrides.
    KvNode resolvedKv;
};

// Converts a BSP material name ("brick/wall01") or VMT include ("materials/brick/wall01.vmt")
// into a normalized VFS path ("materials/brick/wall01.vmt").
[[nodiscard]] Result<std::string> NormalizeMaterialVmtPath(std::string_view materialOrPath);

// Converts a VMT texture value ("brick/wall01" or "brick/wall01.vtf") into a normalized VFS path
// ("materials/brick/wall01.vtf"). Returns empty string if input is empty or special ("env_cubemap").
[[nodiscard]] std::string NormalizeTextureVtfPath(std::string_view texParam);

// Parses a standalone VMT buffer without resolving Patch includes (useful for unit tests & fuzzing).
[[nodiscard]] Result<VmtMaterial> ParseVmtRaw(std::string_view vmtText, std::string_view materialPath = {});

// Loads and fully resolves a VMT material through the VFS, recursively applying Patch
// ("include" / "insert" / "replace") with cycle and depth protection.
[[nodiscard]] Result<VmtMaterial> LoadAndResolveVmt(
    const vfs::FileSystem& vfs,
    std::string_view materialNameOrPath,
    uint32_t maxPatchDepth = 16);

} // namespace slw::formats
