#pragma once

#include "slw/formats/bsp.hpp"
#include "slw/formats/entity.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/formats/vtf.hpp"
#include "slw/scene/lightmap_atlas.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace slw::scene {

inline constexpr uint32_t kInvalidIndex = UINT32_MAX;

// Interleaved world/displacement/brush vertex (64 bytes, 16-byte aligned).
// Winding convention: standard mathematical CCW when viewed from the front face
// (dot(cross(p1 - p0, p2 - p0), normal) > 0) in Source right-handed Z-up world space.
struct WorldVertex {
    glm::vec3 position{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    glm::vec2 baseUv{ 0.0f };
    glm::vec2 lightmapUv{ 0.0f };
    float blendAlpha = 0.0f;            // Displacement texture blend factor [0, 1] for WorldVertexTransition
    glm::vec4 tangent{ 1.0f, 0.0f, 0.0f, 1.0f }; // Reserved for M7 world-space normal mapping (xyz=S, w=sign)
    float bumpLmStrideU = 0.0f;         // > 0 for bumped RNM lightmap (step between [flat][b1][b2][b3])
};

// Interleaved static prop vertex (44 bytes).
struct PropVertex {
    glm::vec3 position{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    glm::vec2 uv{ 0.0f };
    glm::vec3 vertexColor{ 1.0f }; // Linearized .vhv per-vertex lighting color (1,1,1 when unused)
};

// Up to 4 strongest static WorldLights baked per prop instance.
struct PropLocalLight {
    glm::vec4 posAndType{ 0.0f };     // xyz = position (or direction to light for type 3), w = type (0=none,1=point,2=spot,3=dir)
    glm::vec4 colorAndConst{ 0.0f };  // rgb = linear HDR intensity, w = constant attenuation
    glm::vec4 linQuadStop{ 0.0f };    // x = linearAttn, y = quadraticAttn, z = stopDot, w = stopDot2
    glm::vec4 spotDirRadius{ 0.0f };  // xyz = normalized spot direction (from light), w = radius (0=infinite)
};

enum class RenderPassKind : uint8_t {
    Opaque      = 0,
    AlphaTest   = 1,
    Translucent = 2,
};

struct PropBatch {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    uint32_t materialIndex = 0;
    RenderPassKind passKind = RenderPassKind::Opaque;
    int32_t cluster = -1;
    bool is3DSkybox = false;
    bool useVhv = false;
    uint32_t entityId = kInvalidIndex;      // kInvalidIndex = static prop; else dynamic entity index
    uint32_t bodyPartIndex = kInvalidIndex; // kInvalidIndex = always active; else SetBodyGroup gated
    uint32_t subModelIndex = 0;
    uint32_t bodyPartBase = 1;
    uint32_t bodyPartModelCount = 1;
    glm::vec3 boundsMin{ 0.0f };
    glm::vec3 boundsMax{ 0.0f };
    glm::vec3 sortCenter{ 0.0f };
    std::array<glm::vec3, 6> ambientCube{}; // +X, -X, +Y, -Y, +Z, -Z linear HDR
    uint32_t lightCount = 0;
    std::array<PropLocalLight, 4> lights{};
};

struct SceneTexture {
    std::string vtfPath;
    bool isSrgb = true; // True for albedo/skybox (non-HDR); false for normal/bump/mask/UV88/RGBA16F
    bool decoded = false;
    vfs::MountSourceId sourceId = 0;
    formats::VtfTexture texture;
};

struct SceneMaterial {
    std::string vmtPath;
    formats::ShaderKind shader = formats::ShaderKind::LightmappedGeneric;
    RenderPassKind passKind = RenderPassKind::Opaque;
    bool usedFallback = false;

    uint32_t baseTextureIdx = kInvalidIndex;
    uint32_t baseTexture2Idx = kInvalidIndex;
    uint32_t bumpTextureIdx = kInvalidIndex;

    bool alphaTest = false;
    float alphaTestReference = 0.5f;
    bool translucent = false;
    bool additive = false;
    bool noCull = false;
    bool selfIllum = false;
    float alpha = 1.0f;
    glm::vec3 color{ 1.0f, 1.0f, 1.0f };

    std::vector<vfs::MountSourceId> sourceIds;
};

struct DrawBatch {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    uint32_t materialIndex = 0;
    RenderPassKind passKind = RenderPassKind::Opaque;
    int32_t cluster = -1; // BSP visibility cluster (-1 = always visible, bypass PVS)
    bool is3DSkybox = false;
    bool isDisplacement = false;
    uint32_t entityId = kInvalidIndex; // kInvalidIndex = static world; else index into entities[]
    glm::vec3 boundsMin{ 0.0f };
    glm::vec3 boundsMax{ 0.0f };
    glm::vec3 sortCenter{ 0.0f }; // Used for back-to-front sorting of Translucent batches
};

struct DynamicEntityMeta {
    uint32_t entityId = 0; // Index into WorldScene::entities
    glm::vec3 initialOrigin{ 0.0f };
    glm::vec3 initialAngles{ 0.0f };
    glm::vec3 localMins{ 0.0f };
    glm::vec3 localMaxs{ 0.0f };
    bool initialVisible = true;
    uint32_t initialBodyGroup = 0;
    bool is3DSkybox = false;
    int32_t cluster = -1;
};

// 2D Skybox cubemap face order matching Source naming: bk, dn, ft, lf, rt, up.
enum class SkyFace : uint8_t {
    Back  = 0, // bk
    Down  = 1, // dn
    Front = 2, // ft
    Left  = 3, // lf
    Right = 4, // rt
    Up    = 5, // up
};

struct Skybox2D {
    std::string skyName;
    // Indices into WorldScene::textures (kInvalidIndex if missing)
    std::array<uint32_t, 6> faceTextureIndices{
        kInvalidIndex, kInvalidIndex, kInvalidIndex,
        kInvalidIndex, kInvalidIndex, kInvalidIndex
    };
    bool isHdr = false;

    [[nodiscard]] bool IsComplete() const noexcept {
        for (uint32_t idx : faceTextureIndices) {
            if (idx == kInvalidIndex) return false;
        }
        return true;
    }
};

struct FrustumPlanes {
    // 6 normalized clip planes (left, right, bottom, top, near, far) with outward-facing normals:
    // point is inside if dot(plane.xyz, p) + plane.w >= 0.
    std::array<glm::vec4, 6> planes{};

    // Extracts frustum planes from a Vulkan [0, 1] depth view-projection matrix (row/col Gribb-Hartmann).
    [[nodiscard]] static FrustumPlanes FromViewProjVulkanZO(const glm::mat4& viewProj) noexcept;

    [[nodiscard]] bool IntersectsAabb(const glm::vec3& bMin, const glm::vec3& bMax) const noexcept;
};

struct VisibleBatchLists {
    std::vector<uint32_t> sky3DOpaque;
    std::vector<uint32_t> sky3DAlphaTest;
    std::vector<uint32_t> sky3DTranslucent;
    std::vector<uint32_t> worldOpaque;
    std::vector<uint32_t> worldAlphaTest;
    std::vector<uint32_t> worldTranslucent; // Sorted back-to-front relative to cameraPos
};

struct WorldScene {
    std::string mapName;
    bool usingHdr = false;

    std::vector<WorldVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<DrawBatch> batches;
    std::vector<PropVertex> propVertices;
    std::vector<uint32_t> propIndices;
    std::vector<PropBatch> propBatches;
    std::vector<SceneMaterial> materials;
    std::vector<SceneTexture> textures;
    LightmapAtlas lightmapAtlas;

    Skybox2D skybox2D;
    std::optional<formats::SkyCameraInfo> skybox3D;
    std::optional<formats::ResolvedCamera> initialCamera;

    // M6 simulation metadata (consumed by slw::sim::SimWorld)
    formats::EntityList entities;
    std::vector<DynamicEntityMeta> dynamicEntities;

    // Visibility acceleration data copied from BSP for CPU PVS culling (Spec v3.1 Section 7.3)
    std::vector<formats::BspPlane> bspPlanes;
    std::vector<formats::BspNode> bspNodes;
    std::vector<int16_t> leafClusters; // Indexed by leaf index
    int32_t worldHeadNode = 0;
    formats::BspVisibility visibility;

    // Statistics
    uint32_t worldFaceCount = 0;
    uint32_t displacementCount = 0;
    uint32_t staticBrushEntityCount = 0;
    uint32_t dynamicBrushEntityCount = 0;
    uint32_t skippedDisabledBrushCount = 0;
    uint32_t skippedToolFaceCount = 0;
    uint32_t staticPropCount = 0;
    uint32_t staticPropVhvCount = 0;
    uint32_t dynamicPropCount = 0;
    uint32_t bumpedLightmapFaceCount = 0;

    // Traverses the stored BSP tree to find the cluster containing worldPoint (-1 if outside).
    [[nodiscard]] int32_t FindClusterForPoint(const glm::vec3& worldPoint) const noexcept;

    // Performs CPU PVS + frustum culling and sorts translucent batches back-to-front.
    // Pass sky3DFrustum == nullptr to skip 3D skybox frustum test (still collects 3D sky batches if skybox3D exists).
    [[nodiscard]] VisibleBatchLists CollectVisibleBatches(
        const glm::vec3& cameraPos,
        const FrustumPlanes& worldFrustum,
        const FrustumPlanes* sky3DFrustum = nullptr) const;
};

} // namespace slw::scene
