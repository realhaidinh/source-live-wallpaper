#pragma once

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cmath>
#include <cstdint>

namespace slw::formats {

inline constexpr uint32_t kBspLumpCount = 64;

enum class BspLump : uint32_t {
    Entities              = 0,
    Planes                = 1,
    TexData               = 2,
    Vertexes              = 3,
    Visibility            = 4,
    Nodes                 = 5,
    TexInfo               = 6,
    Faces                 = 7,
    Lighting              = 8,
    Leafs                 = 10,
    Edges                 = 12,
    SurfEdges             = 13,
    Models                = 14,
    WorldLights           = 15,
    LeafFaces             = 16,
    DispInfo              = 26,
    DispVerts             = 33,
    GameLump              = 35,
    Pakfile               = 40,
    TexDataStringData     = 43,
    TexDataStringTable    = 44,
    Overlays              = 45,
    LeafAmbientIndexHdr   = 51,
    LeafAmbientIndex      = 52,
    LightingHdr           = 53,
    WorldLightsHdr        = 54,
    LeafAmbientLightingHdr = 55,
    LeafAmbientLighting   = 56,
    FacesHdr              = 58,
};

enum SurfaceFlags : uint32_t {
    kSurfLight     = 0x0001u,
    kSurfSky2D     = 0x0002u,
    kSurfSky       = 0x0004u,
    kSurfWarp      = 0x0008u,
    kSurfTrans     = 0x0010u,
    kSurfNoPortal  = 0x0020u,
    kSurfTrigger   = 0x0040u,
    kSurfNoDraw    = 0x0080u,
    kSurfHint      = 0x0100u,
    kSurfSkip      = 0x0200u,
    kSurfNoLight   = 0x0400u,
    kSurfBumpLight = 0x0800u,
    kSurfNoShadows = 0x1000u,
    kSurfNoDecals  = 0x2000u,
    kSurfNoChop    = 0x4000u,
    kSurfHitbox    = 0x8000u,
};

struct BspLumpEntry {
    int32_t fileOffset = 0;
    int32_t fileLength = 0;
    int32_t version = 0;
    uint32_t fourCC = 0;
};

struct ColorRGBExp32 {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    int8_t exponent = 0;
};

// Converts Source Engine ColorRGBExp32 texel into linear HDR RGB.
[[nodiscard]] inline glm::vec3 ColorRGBExp32ToLinear(const ColorRGBExp32& c) noexcept {
    const float scale = std::ldexp(1.0f / 255.0f, static_cast<int>(c.exponent));
    return glm::vec3(
        static_cast<float>(c.r) * scale,
        static_cast<float>(c.g) * scale,
        static_cast<float>(c.b) * scale);
}

struct BspPlane {
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    float dist = 0.0f;
    int32_t type = 0;
};

struct BspTexData {
    glm::vec3 reflectivity{ 1.0f, 1.0f, 1.0f };
    int32_t nameStringTableId = 0;
    int32_t width = 0;
    int32_t height = 0;
    int32_t viewWidth = 0;
    int32_t viewHeight = 0;
};

struct BspTexInfo {
    std::array<glm::vec4, 2> textureVecs{};
    std::array<glm::vec4, 2> lightmapVecs{};
    uint32_t flags = 0;
    int32_t texData = -1;
};

struct BspEdge {
    uint16_t v0 = 0;
    uint16_t v1 = 0;
};

struct BspNode {
    int32_t planeNum = 0;
    std::array<int32_t, 2> children{ 0, 0 }; // < 0 means leaf index = -(child + 1)
    glm::vec3 mins{ 0.0f };
    glm::vec3 maxs{ 0.0f };
    uint16_t firstFace = 0;
    uint16_t numFaces = 0;
    int16_t area = 0;
};

struct BspLeaf {
    int32_t contents = 0;
    int16_t cluster = -1;
    uint16_t area = 0;
    uint16_t flags = 0;
    glm::vec3 mins{ 0.0f };
    glm::vec3 maxs{ 0.0f };
    uint16_t firstLeafFace = 0;
    uint16_t numLeafFaces = 0;
    uint16_t firstLeafBrush = 0;
    uint16_t numLeafBrushes = 0;
    int16_t leafWaterDataId = -1;
    bool hasEmbeddedAmbient = false;
    std::array<ColorRGBExp32, 6> embeddedAmbientCube{};
};

struct BspFace {
    uint16_t planeNum = 0;
    uint8_t side = 0;
    uint8_t onNode = 0;
    int32_t firstEdge = 0;
    int16_t numEdges = 0;
    int16_t texInfo = -1;
    int16_t dispInfo = -1;
    int16_t surfaceFogVolumeId = 0;
    std::array<uint8_t, 4> styles{ 255, 255, 255, 255 };
    int32_t lightOffset = -1; // Byte offset into active lighting lump (HDR or LDR)
    float area = 0.0f;
    glm::ivec2 lightmapMinsInLuxels{ 0, 0 };
    glm::ivec2 lightmapSizeInLuxels{ 0, 0 }; // Actual texel dimensions = size + (1, 1)
    int32_t origFace = -1;
    uint16_t numPrims = 0;
    uint16_t firstPrimId = 0;
    uint32_t smoothingGroups = 0;

    [[nodiscard]] bool HasLightmap() const noexcept {
        return lightOffset >= 0 && styles[0] != 255u;
    }

    [[nodiscard]] uint32_t LightStyleCount() const noexcept {
        uint32_t count = 0;
        for (uint8_t s : styles) {
            if (s == 255u) break;
            ++count;
        }
        return count;
    }

    [[nodiscard]] int32_t LightmapWidth() const noexcept {
        return lightmapSizeInLuxels.x + 1;
    }

    [[nodiscard]] int32_t LightmapHeight() const noexcept {
        return lightmapSizeInLuxels.y + 1;
    }
};

struct BspModel {
    glm::vec3 mins{ 0.0f };
    glm::vec3 maxs{ 0.0f };
    glm::vec3 origin{ 0.0f };
    int32_t headNode = 0;
    int32_t firstFace = 0;
    int32_t numFaces = 0;
};

struct BspDispInfo {
    glm::vec3 startPosition{ 0.0f };
    int32_t dispVertStart = 0;
    int32_t dispTriStart = 0;
    int32_t power = 0; // 2 (5x5), 3 (9x9), or 4 (17x17)
    int32_t minTess = 0;
    float smoothingAngle = 0.0f;
    int32_t contents = 0;
    uint16_t mapFace = 0;
    int32_t lightmapAlphaStart = 0;
    int32_t lightmapSamplePositionStart = 0;

    [[nodiscard]] uint32_t GridDimension() const noexcept {
        if (power < 2 || power > 4) return 0;
        return (1u << static_cast<uint32_t>(power)) + 1u;
    }

    [[nodiscard]] uint32_t VertexCount() const noexcept {
        const uint32_t dim = GridDimension();
        return dim * dim;
    }
};

struct BspDispVert {
    glm::vec3 vec{ 0.0f };
    float dist = 0.0f;
    float alpha = 0.0f;
};

// Static prop flags inside GameLump 'sprp'.
enum StaticPropFlags : uint8_t {
    kStaticPropFlagFades                  = 0x01u,
    kStaticPropFlagUseLightingOrigin      = 0x02u,
    kStaticPropFlagNoDraw                 = 0x04u,
    kStaticPropFlagIgnoreNormals          = 0x08u,
    kStaticPropFlagNoShadow               = 0x10u,
    kStaticPropFlagNoPerVertexLighting    = 0x40u,
    kStaticPropFlagNoSelfShadowing        = 0x80u,
};

struct BspStaticProp {
    uint32_t sprpIndex = 0;   // Original index inside GameLump 'sprp' (used for sp_hdr_<id>.vhv lookup)
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f }; // Source QAngle (pitch, yaw, roll) degrees
    uint16_t propType = 0;    // Index into BspFile::staticPropDict
    uint16_t firstLeaf = 0;
    uint16_t leafCount = 0;
    uint8_t solid = 0;
    uint8_t flags = 0;
    int32_t skin = 0;
    float fadeMinDist = 0.0f;
    float fadeMaxDist = 0.0f;
    glm::vec3 lightingOrigin{ 0.0f };
    float forcedFadeScale = 1.0f;
    bool hasLightingOrigin = false;
};

enum class WorldLightType : int32_t {
    Surface    = 0,
    Point      = 1,
    Spotlight  = 2,
    Skylight   = 3,
    QuakeLight = 4,
    SkyAmbient = 5,
};

struct BspWorldLight {
    glm::vec3 origin{ 0.0f };
    glm::vec3 intensity{ 0.0f };
    glm::vec3 normal{ 0.0f };
    int32_t cluster = -1;
    WorldLightType type = WorldLightType::Point;
    int32_t style = 0;
    float stopDot = 0.0f;
    float stopDot2 = 0.0f;
    float exponent = 0.0f;
    float radius = 0.0f;
    float constantAttn = 0.0f;
    float linearAttn = 0.0f;
    float quadraticAttn = 0.0f;
    int32_t flags = 0;
};

struct BspLeafAmbientIndex {
    uint16_t sampleCount = 0;
    uint16_t firstSample = 0;
};

struct BspAmbientSample {
    std::array<ColorRGBExp32, 6> cube{}; // +X, -X, +Y, -Y, +Z, -Z
    uint8_t x = 0;
    uint8_t y = 0;
    uint8_t z = 0;
};

} // namespace slw::formats
