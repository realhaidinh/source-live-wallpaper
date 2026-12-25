#include "slw/renderer/renderer.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/scene/skeleton_pose.hpp"
#include "slw/ecs/components.hpp"

#include <entt/entt.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace slw::renderer {

namespace {

constexpr uint32_t kMatFlagUnlit           = 1u << 0u;
constexpr uint32_t kMatFlagDisplacement    = 1u << 1u;
constexpr uint32_t kMatFlagAlphaTest       = 1u << 2u;
constexpr uint32_t kMatFlagHasBase2        = 1u << 3u;
constexpr uint32_t kMatFlagTranslucent     = 1u << 4u;
constexpr uint32_t kMatFlagSelfIllum       = 1u << 5u;
constexpr uint32_t kMatFlagHasBump         = 1u << 6u;
constexpr uint32_t kMatFlagPropVhv         = 1u << 7u;
constexpr uint32_t kMatFlagBumpSnorm       = 1u << 8u;
constexpr uint32_t kMatFlagUnlitTwoTex     = 1u << 9u;
constexpr uint32_t kMatFlagMod2x           = 1u << 10u;
constexpr uint32_t kMatFlagHasEnvMap       = 1u << 11u;
constexpr uint32_t kMatFlagEnvMapMask      = 1u << 12u;
constexpr uint32_t kMatFlagNormalAlphaMask = 1u << 13u;
constexpr uint32_t kMatFlagBaseAlphaMask   = 1u << 14u;
constexpr uint32_t kMatFlagAdditive        = 1u << 15u;
constexpr uint32_t kMatFlagSky3D           = 1u << 16u;
constexpr uint32_t kMatFlagWaterAbove      = 1u << 17u;
constexpr uint32_t kMatFlagWaterFog        = 1u << 18u;
constexpr uint32_t kMatFlagHasNormal       = 1u << 19u;
constexpr uint32_t kMatFlagHasDepthTex     = 1u << 20u;
constexpr uint32_t kMatFlagNormalSnorm     = 1u << 21u;
constexpr uint32_t kMatFlagNoFog           = 1u << 22u;

constexpr uint32_t kMaxWaterMaterials = 64u; // 64 * 80 B = 5120 B (<< 65536 B vkCmdUpdateBuffer limit)
constexpr uint32_t kMaxBoneMatrices = 8192u; // 8192 * 48 B = 384 KiB (uploaded in <= 64 KiB chunks)

constexpr uint32_t kClusterX = 16u;
constexpr uint32_t kClusterY = 9u;
constexpr uint32_t kClusterZ = 24u;
constexpr uint32_t kClusterCount = kClusterX * kClusterY * kClusterZ; // 3456
constexpr uint32_t kMaxGpuLights = 1024u;
constexpr uint32_t kMaxDirectionalLights = 8u;
constexpr uint32_t kMaxLightsPerCluster = 128u;

constexpr uint32_t kLightTypePoint       = 0u;
constexpr uint32_t kLightTypeSpot        = 1u;
constexpr uint32_t kLightTypeDirectional = 2u;

struct GpuLightDataGpu {
    glm::vec3 position{ 0.0f };
    float radius = 0.0f;
    glm::vec3 color{ 0.0f };
    uint32_t type = kLightTypePoint;
    glm::vec3 spotDir{ 0.0f, 0.0f, -1.0f };
    uint32_t flags = 0u;
    float constantAttn = 0.0f;
    float linearAttn = 0.0f;
    float quadraticAttn = 1.0f;
    uint32_t packedSpotDots = 0u;
};
static_assert(sizeof(GpuLightDataGpu) == 64);
static_assert(static_cast<uint64_t>(kMaxGpuLights) * sizeof(GpuLightDataGpu) == 65536ull);

struct ClusterAabbGpu {
    glm::vec4 minBounds{ 0.0f };
    glm::vec4 maxBounds{ 0.0f };
};
static_assert(sizeof(ClusterAabbGpu) == 32);

struct ClusterGridEntryGpu {
    uint32_t offset = 0u;
    uint32_t count = 0u;
};
static_assert(sizeof(ClusterGridEntryGpu) == 8);

struct ClusterBuildPushConstants {
    glm::mat4 invProj{ 1.0f };
    float zNear = 4.0f;
    float zFar = 32768.0f;
    float screenWidth = 1.0f;
    float screenHeight = 1.0f;
};
static_assert(sizeof(ClusterBuildPushConstants) == 80);

struct ClusterCullPushConstants {
    glm::mat4 view{ 1.0f };
    uint32_t lightCount = 0u;
    uint32_t maxLightsPerCluster = kMaxLightsPerCluster;
    uint32_t clusterCount = kClusterCount;
    uint32_t _pad = 0u;
};
static_assert(sizeof(ClusterCullPushConstants) == 80);

// Pure EnTT RenderRegistry components (own all culling & draw metadata directly)
struct RenderWorldBatchComponent {
    uint32_t firstIndex = 0u;
    uint32_t indexCount = 0u;
    uint32_t materialIndex = 0u;
    uint32_t envCubemapBindless = rhi::kInvalidBindlessIndex;
    scene::RenderPassKind passKind = scene::RenderPassKind::Opaque;
    bool isDisplacement = false;
    bool isWater = false;
    bool isHorizontalWater = false;
    float waterPlaneZ = 0.0f;
    float waterApproxArea = 0.0f;
};

struct RenderPropBatchComponent {
    uint32_t firstIndex = 0u;
    uint32_t indexCount = 0u;
    uint32_t materialIndex = 0u;
    uint32_t lightEntryIndex = 0u;
    scene::RenderPassKind passKind = scene::RenderPassKind::Opaque;
    bool useVhv = false;
    bool isSkinned = false;
    uint32_t bodyPartIndex = scene::kInvalidIndex;
    uint32_t subModelIndex = 0u;
    uint32_t bodyPartBase = 1u;
    uint32_t bodyPartModelCount = 1u;
};

struct RenderSpriteComponent {
    uint32_t materialIndex = 0u;
    float baseWidth = 1.0f;
    float baseHeight = 1.0f;
    float hdrColorScale = 1.0f;
    glm::vec3 defaultPos{ 0.0f };
    glm::vec3 defaultColor{ 1.0f };
    float defaultAlpha = 1.0f;
    float defaultScale = 1.0f;
    bool defaultVisible = true;
    int32_t defaultRenderMode = 5;
    glm::vec3 activePos{ 0.0f };
    glm::vec3 activeColor{ 1.0f };
    float activeAlpha = 1.0f;
    float activeScale = 1.0f;
    bool activeVisible = true;
    int32_t activeRenderMode = 5;
    bool dirty = false;
};

struct RenderLightComponent {
    GpuLightDataGpu gpu{};
    bool startsOn = true;
    bool isDirectional = false;
};

struct StaticLightTag {};
struct DynamicLightTag {};

struct DynamicEntityStateComponent {
    uint32_t entityId = scene::kInvalidIndex;
    glm::mat4 defaultModel{ 1.0f };
    glm::vec3 defaultPos{ 0.0f };
    glm::vec4 defaultQuat{ 0.0f, 0.0f, 0.0f, 1.0f };
    bool defaultVisible = true;
    uint32_t defaultBodyGroup = 0u;
    glm::mat4 activeModel{ 1.0f };
    glm::vec3 activePos{ 0.0f };
    glm::vec4 activeQuat{ 0.0f, 0.0f, 0.0f, 1.0f };
    bool activeVisible = true;
    uint32_t activeBodyGroup = 0u;
    uint32_t skeletonIndex = scene::kInvalidIndex;
    int32_t defaultSequence = 0;
    uint32_t activeBoneOffset = 0u;
    bool dirty = false;
};

struct DynamicEntityLinkComponent {
    entt::entity stateEntity = entt::null;
};

struct CullBoundsComponent {
    glm::vec3 boundsMin{ 0.0f };
    glm::vec3 boundsMax{ 0.0f };
    glm::vec3 sortCenter{ 0.0f };
    int32_t cluster = -1;
    bool is3DSkybox = false;
};

struct EntityBatchLists {
    std::vector<entt::entity> sky3DOpaque;
    std::vector<entt::entity> sky3DAlphaTest;
    std::vector<entt::entity> sky3DTranslucent;
    std::vector<entt::entity> worldOpaque;
    std::vector<entt::entity> worldAlphaTest;
    std::vector<entt::entity> worldTranslucent;
};

inline uint32_t PackHalf2(float a, float b) noexcept {
    return static_cast<uint32_t>(scene::FloatToHalf(a)) |
           (static_cast<uint32_t>(scene::FloatToHalf(b)) << 16u);
}

inline glm::vec3 SrgbToLinearColor(const glm::vec3& c) noexcept {
    return glm::pow(glm::clamp(c, glm::vec3(0.0f), glm::vec3(1.0f)), glm::vec3(2.2f));
}

inline glm::mat4 MakeReflectZMatrix(float planeZ) noexcept {
    glm::mat4 m(1.0f);
    m[2][2] = -1.0f;
    m[3][2] = 2.0f * planeZ;
    return m;
}

inline float WrapUvOffset(double scroll, double timeSec) noexcept {
    if (scroll == 0.0) return 0.0f;
    double v = std::fmod(scroll * timeSec, 1.0);
    if (v < 0.0) v += 1.0;
    return static_cast<float>(v);
}

// 80 bytes (matches WaterMaterialData in shaders/common/types.hlsli)
struct WaterMaterialGpu {
    glm::vec4 fogColorAndStart{ 0.0f, 0.0f, 0.0f, 0.0f };
    glm::vec4 refractTintAndEnd{ 1.0f, 1.0f, 1.0f, 512.0f };
    glm::vec4 reflectTintAndReflAmt{ 1.0f, 1.0f, 1.0f, 1.0f };
    glm::vec4 uvOffset0AndOffset1{ 0.0f };
    uint32_t bumpTexIndex = 0;
    uint32_t normalTexIndex = 0;
    float refractAmount = 0.0f;
    uint32_t flags = 0;
};
static_assert(sizeof(WaterMaterialGpu) == 80);

struct CpuWaterMaterial {
    WaterMaterialGpu staticGpu{};
    glm::dvec2 scroll1{ 0.0 };
    glm::dvec2 scroll2{ 0.0 };
};

// 448 bytes (matches FrameGlobalsData in shaders/common/types.hlsli)
struct FrameGlobalsGpu {
    glm::vec4 camPosAndTime{ 0.0f };
    glm::vec4 camForwardAndDt{ 0.0f, 0.0f, 0.0f, 0.016f };
    glm::vec4 viewportAndSkyScale{ 1.0f, 1.0f, 16.0f, 0.0f };
    glm::vec4 skyCamPosAndFlags{ 0.0f };
    glm::vec4 fogColorAndStart{ 0.0f, 0.0f, 0.0f, 512.0f };
    glm::vec4 fogColor2AndEnd{ 0.0f, 0.0f, 0.0f, 20000.0f };
    glm::vec4 fogDirAndMaxDensity{ 1.0f, 0.0f, 0.0f, 1.0f };
    glm::vec4 fogFlags{ 0.0f, 0.0f, 0.0f, -1.0f };
    glm::vec4 skyFogColorAndStart{ 0.0f, 0.0f, 0.0f, 0.0f };
    glm::vec4 skyFogColor2AndEnd{ 0.0f, 0.0f, 0.0f, 20000.0f };
    glm::vec4 skyFogDirAndMaxDens{ 1.0f, 0.0f, 0.0f, 1.0f };
    glm::vec4 skyFogFlags{ 0.0f };
    glm::vec4 tonemapParams{ 0.5f, 2.0f, 1.0f, 1.0f };
    glm::vec4 planarReflParams{ 0.0f };
    glm::uvec4 planarReflMeta{ 0u };
    glm::mat4 planarReflViewProj{ 1.0f };
    glm::vec4 sunDirAndIntensity{ 0.0f, 0.0f, 1.0f, 0.0f };
    glm::vec4 sunColorAndRoughness{ 1.0f, 0.96f, 0.9f, 0.06f }; // 0.06f = deliberate crisp water sun glint tuning
    glm::vec4 clipPlane{ 0.0f, 0.0f, 1.0f, 0.0f };
    glm::vec4 skyClipPlane{ 0.0f, 0.0f, 1.0f, 1e6f };
    glm::vec4 worldZRange{ 4.0f, 16384.0f, 1.0f, 16.0f };
    glm::vec4 reflCamPosAndFlags{ 0.0f };
    glm::uvec4 clusterDimsAndCounts{ kClusterX, kClusterY, kClusterZ, 0u };
    glm::vec4 clusterZParams{ 4.0f, 32768.0f, 1.0f, 0.0f };
    glm::uvec4 lightCountsAndFlags{ 0u, 0u, 0u, 0u };
};
static_assert(sizeof(FrameGlobalsGpu) == 448);

struct WorldPushConstants {
    glm::mat4 viewProj{ 1.0f };
    uint32_t baseTexIndex = 0;
    uint32_t baseTex2Index = 0;
    uint32_t lightmapTexIndex = 0;
    uint32_t flags = 0;
    glm::vec4 tintAndAlpha{ 1.0f, 1.0f, 1.0f, 1.0f };
    float alphaTestRef = 0.5f;
    uint32_t bumpTexIndex = 0;
    uint32_t packedEnvIndices = 0;
    uint32_t packedEnvTintRG = 0;
    uint32_t packedEnvTintB_Pad = 0;
    uint32_t packedBaseScroll = 0;
    uint32_t packedTex2Scroll = 0;
    float _pad = 0.0f;
};
static_assert(sizeof(WorldPushConstants) == 128);

// 112 bytes (matches WaterPushConstants in shaders/common/types.hlsli)
struct WaterPushConstants {
    glm::mat4 viewProj{ 1.0f };
    glm::vec3 modelPos{ 0.0f };
    uint32_t waterMatIndex = 0;
    glm::vec4 modelQuat{ 0.0f, 0.0f, 0.0f, 1.0f };
    uint32_t cubemapIndex = 0;
    uint32_t refractTexIndex = 0;
    uint32_t _pad = 0;
    uint32_t drawFlags = 0;
};
static_assert(sizeof(WaterPushConstants) == 112);

struct SpritePushConstants {
    glm::mat4 viewProj{ 1.0f };
    glm::vec4 centerAndScale{ 0.0f };
    glm::vec4 camRightAndHeight{ 0.0f };
    glm::vec4 camUpAndTexFlags{ 0.0f };
    glm::vec4 tintAndAlpha{ 1.0f };
};
static_assert(sizeof(SpritePushConstants) == 128);

struct ExposurePushConstants {
    uint32_t hdrTextureIndex = 0;
    uint32_t reset = 0;
    float keyValue = 0.18f;
    float _pad = 0.0f;
};
static_assert(sizeof(ExposurePushConstants) == 16);

struct PropPushConstants {
    glm::mat4 viewProj{ 1.0f };
    uint32_t baseTexIndex = 0;
    uint32_t flags = 0;
    uint32_t lightEntryIndex = 0;
    uint32_t boneOffset = 0;
    glm::vec4 tintAndAlpha{ 1.0f, 1.0f, 1.0f, 1.0f };
    float alphaTestRef = 0.5f;
    glm::vec3 modelPos{ 0.0f };
    glm::vec4 modelQuat{ 0.0f, 0.0f, 0.0f, 1.0f }; // (x, y, z, w) unit quaternion
};
static_assert(sizeof(PropPushConstants) == 128);

struct PropLightingEntryGpu {
    glm::vec4 ambientCube[6]{};
};
static_assert(sizeof(PropLightingEntryGpu) == 96);

void TransformAabb(
    const glm::mat4& m,
    const glm::vec3& localMin,
    const glm::vec3& localMax,
    glm::vec3& outMin,
    glm::vec3& outMax) noexcept {
    const glm::vec3 center = 0.5f * (localMin + localMax);
    const glm::vec3 extents = 0.5f * (localMax - localMin);
    const glm::vec3 worldCenter = glm::vec3(m * glm::vec4(center, 1.0f));
    const glm::vec3 ax(std::abs(m[0][0]), std::abs(m[0][1]), std::abs(m[0][2]));
    const glm::vec3 ay(std::abs(m[1][0]), std::abs(m[1][1]), std::abs(m[1][2]));
    const glm::vec3 az(std::abs(m[2][0]), std::abs(m[2][1]), std::abs(m[2][2]));
    const glm::vec3 worldExt = ax * extents.x + ay * extents.y + az * extents.z;
    outMin = worldCenter - worldExt;
    outMax = worldCenter + worldExt;
}

struct SortDrawKey {
    float distSq = 0.0f;
    uint32_t noCull = 0u;
    entt::entity entity = entt::null;
};

struct TranslucentDrawItem {
    float distSq = 0.0f;
    entt::entity entity = entt::null;
    bool isProp = false;
};

struct SkyPushConstants {
    glm::mat4 viewProj{ 1.0f };
    uint32_t faceTexIndex = 0;
    uint32_t faceIndex = 0;
    uint32_t hdrMode = 0; // 0=LDR/sRGB, 1=RGBA16F linear HDR, 2=Compressed HDR (BGRA8 RGBM)
    float vScale = 1.0f;
};
static_assert(sizeof(SkyPushConstants) == 80);

struct TonemapPushConstants {
    uint32_t hdrTextureIndex = 0;
    float exposure = 1.0f;
    uint32_t mode = 0;
    float _pad1 = 0.0f;
};
static_assert(sizeof(TonemapPushConstants) == 16);

rhi::TextureFormat MapGpuFormat(formats::GpuTextureFormat fmt, bool isSrgb) noexcept {
    switch (fmt) {
    case formats::GpuTextureFormat::Rgba8:
        return isSrgb ? rhi::TextureFormat::Rgba8Srgb : rhi::TextureFormat::Rgba8Unorm;
    case formats::GpuTextureFormat::Rg8Snorm:
        return rhi::TextureFormat::Rg8Snorm;
    case formats::GpuTextureFormat::Rgba16Float:
        return rhi::TextureFormat::Rgba16Float;
    case formats::GpuTextureFormat::Bc1Rgb:
        return isSrgb ? rhi::TextureFormat::Bc1RgbSrgb : rhi::TextureFormat::Bc1RgbUnorm;
    case formats::GpuTextureFormat::Bc1Rgba:
        return isSrgb ? rhi::TextureFormat::Bc1RgbaSrgb : rhi::TextureFormat::Bc1RgbaUnorm;
    case formats::GpuTextureFormat::Bc2:
        return isSrgb ? rhi::TextureFormat::Bc2Srgb : rhi::TextureFormat::Bc2Unorm;
    case formats::GpuTextureFormat::Bc3:
        return isSrgb ? rhi::TextureFormat::Bc3Srgb : rhi::TextureFormat::Bc3Unorm;
    case formats::GpuTextureFormat::Bc4:
        return rhi::TextureFormat::Bc4Unorm;
    case formats::GpuTextureFormat::Bc5:
        return rhi::TextureFormat::Bc5Unorm;
    }
    return isSrgb ? rhi::TextureFormat::Rgba8Srgb : rhi::TextureFormat::Rgba8Unorm;
}

struct GpuMaterial {
    uint32_t baseTexBindless = 0;
    uint32_t baseTex2Bindless = 0;
    uint32_t bumpTexBindless = 0;
    uint32_t normalTexBindless = 0;
    uint32_t envCubemapBindless = 0;
    uint32_t envMaskBindless = 0;
    uint32_t baseFlags = 0;
    glm::vec4 tintAndAlpha{ 1.0f };
    float alphaTestRef = 0.5f;
    bool noCull = false;
    bool additive = false;
    bool isWater = false;
    bool hasBaseTex = false;
    scene::RenderPassKind passKind = scene::RenderPassKind::Opaque;
    uint32_t packedEnvTintRG = 0;
    uint32_t packedEnvTintB_Pad = 0;
    uint32_t packedBaseScroll = 0;
    uint32_t packedTex2Scroll = 0;
    uint32_t waterMatIndex = 0;
};

} // namespace

struct WorldRenderer::Impl {
    rhi::vk::VkDeviceContext* rhi = nullptr;

    // Pipelines (handles + cached raw VkPipeline to avoid slot/generation lookup per draw)
    rhi::PipelineHandle skyboxPipe{};
    rhi::PipelineHandle worldOpaqueCullBackPipe{};
    rhi::PipelineHandle worldOpaqueNoCullPipe{};
    rhi::PipelineHandle worldAlphaTestCullBackPipe{};
    rhi::PipelineHandle worldAlphaTestNoCullPipe{};
    rhi::PipelineHandle worldTranslucentPipe{};
    rhi::PipelineHandle worldAdditivePipe{};
    rhi::PipelineHandle propOpaqueCullBackPipe{};
    rhi::PipelineHandle propOpaqueNoCullPipe{};
    rhi::PipelineHandle propAlphaTestCullBackPipe{};
    rhi::PipelineHandle propAlphaTestNoCullPipe{};
    rhi::PipelineHandle propTranslucentPipe{};
    rhi::PipelineHandle propAdditivePipe{};
    rhi::PipelineHandle skinnedPropOpaqueCullBackPipe{};
    rhi::PipelineHandle skinnedPropOpaqueNoCullPipe{};
    rhi::PipelineHandle skinnedPropAlphaTestCullBackPipe{};
    rhi::PipelineHandle skinnedPropAlphaTestNoCullPipe{};
    rhi::PipelineHandle skinnedPropTranslucentPipe{};
    rhi::PipelineHandle skinnedPropAdditivePipe{};
    rhi::PipelineHandle waterPipe{};
    rhi::PipelineHandle waterDepthOnlyPipe{};
    rhi::PipelineHandle spriteAlphaPipe{};
    rhi::PipelineHandle spriteAdditivePipe{};
    rhi::PipelineHandle exposurePipe{};
    rhi::PipelineHandle clusterBuildPipe{};
    rhi::PipelineHandle clusterCullPipe{};
    rhi::PipelineHandle tonemapPipe{};
    rhi::PipelineHandle reflWorldCullBackPipe{};
    rhi::PipelineHandle reflWorldNoCullPipe{};
    rhi::PipelineHandle reflPropCullBackPipe{};
    rhi::PipelineHandle reflPropNoCullPipe{};
    rhi::PipelineHandle reflSkinnedPropCullBackPipe{};
    rhi::PipelineHandle reflSkinnedPropNoCullPipe{};
    rhi::PipelineHandle reflSkyboxPipe{};
    VkPipeline vkSkyboxPipe = VK_NULL_HANDLE;
    VkPipeline vkWorldOpaqueCullBackPipe = VK_NULL_HANDLE;
    VkPipeline vkWorldOpaqueNoCullPipe = VK_NULL_HANDLE;
    VkPipeline vkWorldAlphaTestCullBackPipe = VK_NULL_HANDLE;
    VkPipeline vkWorldAlphaTestNoCullPipe = VK_NULL_HANDLE;
    VkPipeline vkWorldTranslucentPipe = VK_NULL_HANDLE;
    VkPipeline vkWorldAdditivePipe = VK_NULL_HANDLE;
    VkPipeline vkPropOpaqueCullBackPipe = VK_NULL_HANDLE;
    VkPipeline vkPropOpaqueNoCullPipe = VK_NULL_HANDLE;
    VkPipeline vkPropAlphaTestCullBackPipe = VK_NULL_HANDLE;
    VkPipeline vkPropAlphaTestNoCullPipe = VK_NULL_HANDLE;
    VkPipeline vkPropTranslucentPipe = VK_NULL_HANDLE;
    VkPipeline vkPropAdditivePipe = VK_NULL_HANDLE;
    VkPipeline vkSkinnedPropOpaqueCullBackPipe = VK_NULL_HANDLE;
    VkPipeline vkSkinnedPropOpaqueNoCullPipe = VK_NULL_HANDLE;
    VkPipeline vkSkinnedPropAlphaTestCullBackPipe = VK_NULL_HANDLE;
    VkPipeline vkSkinnedPropAlphaTestNoCullPipe = VK_NULL_HANDLE;
    VkPipeline vkSkinnedPropTranslucentPipe = VK_NULL_HANDLE;
    VkPipeline vkSkinnedPropAdditivePipe = VK_NULL_HANDLE;
    VkPipeline vkWaterPipe = VK_NULL_HANDLE;
    VkPipeline vkWaterDepthOnlyPipe = VK_NULL_HANDLE;
    VkPipeline vkSpriteAlphaPipe = VK_NULL_HANDLE;
    VkPipeline vkSpriteAdditivePipe = VK_NULL_HANDLE;
    VkPipeline vkExposurePipe = VK_NULL_HANDLE;
    VkPipeline vkClusterBuildPipe = VK_NULL_HANDLE;
    VkPipeline vkClusterCullPipe = VK_NULL_HANDLE;
    VkPipeline vkTonemapPipe = VK_NULL_HANDLE;
    VkPipeline vkReflWorldCullBackPipe = VK_NULL_HANDLE;
    VkPipeline vkReflWorldNoCullPipe = VK_NULL_HANDLE;
    VkPipeline vkReflPropCullBackPipe = VK_NULL_HANDLE;
    VkPipeline vkReflPropNoCullPipe = VK_NULL_HANDLE;
    VkPipeline vkReflSkinnedPropCullBackPipe = VK_NULL_HANDLE;
    VkPipeline vkReflSkinnedPropNoCullPipe = VK_NULL_HANDLE;
    VkPipeline vkReflSkyboxPipe = VK_NULL_HANDLE;

    // Fallback 1x1 white linear texture + persistent global buffers (prop lights, frame globals, exposure, water mats)
    rhi::TextureHandle whiteFallbackTex{};
    uint32_t whiteFallbackBindless = 0;
    rhi::BufferHandle dummyPropLightBuffer{};
    rhi::BufferHandle dummyWaterMatBuffer{};
    rhi::BufferHandle frameGlobalsBuffer{};
    rhi::BufferHandle exposureBuffer{};
    rhi::BufferHandle lightsBuffer{};
    rhi::BufferHandle clusterAabbBuffer{};
    rhi::BufferHandle clusterGridBuffer{};
    rhi::BufferHandle clusterIndicesBuffer{};
    rhi::BufferHandle boneMatricesBuffer{};
    bool boneMatricesInitialized = false;
    bool exposureNeedsReset = true;
    uint32_t lastClusterWidth = 0;
    uint32_t lastClusterHeight = 0;
    float lastClusterFov43 = 0.0f;
    float lastClusterZNear = 0.0f;
    float lastClusterZFar = 0.0f;
    bool clusterAabbsDirty = true;
    bool clusterBuffersInitialized = false;
    entt::registry renderRegistry;
    std::vector<GpuLightDataGpu> scratchGpuLights;
    std::vector<GpuLightDataGpu> scratchDirLights;

    // Offscreen HDR 4x MSAA + 1x resolve + 4x depth targets (+ lazy water targets when scene has water)
    rhi::TextureFormat hdrFormat = rhi::TextureFormat::Rgba16Float;
    uint32_t targetWidth = 0;
    uint32_t targetHeight = 0;
    uint32_t reflWidth = 0;
    uint32_t reflHeight = 0;
    rhi::TextureHandle hdrMsaaTex{};
    rhi::TextureHandle hdrResolveTex{};
    rhi::TextureHandle hdrRefractTex{};
    rhi::TextureHandle depthMsaaTex{};
    rhi::TextureHandle reflColorTex{};
    rhi::TextureHandle reflDepthTex{};
    uint32_t hdrResolveBindless = 0;
    uint32_t hdrRefractBindless = 0;
    uint32_t reflColorBindless = 0;
    bool hdrResolveInitialized = false;
    bool hdrRefractInitialized = false;
    bool hdrMsaaInitialized = false;
    VkImageLayout depthMsaaLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool reflColorInitialized = false;
    bool reflDepthInitialized = false;
    bool sceneHasWater = false;

    // Active scene GPU resources
    bool hasScene = false;
    rhi::BufferHandle vertexBuffer{};
    rhi::BufferHandle indexBuffer{};
    uint32_t indexCount = 0;
    rhi::BufferHandle propVertexBuffer{};
    rhi::BufferHandle propIndexBuffer{};
    rhi::BufferHandle skinnedVertexBuffer{};
    rhi::BufferHandle skinnedIndexBuffer{};
    rhi::BufferHandle propLightBuffer{};
    std::vector<formats::ParsedSkeleton> skeletons;
    std::vector<scene::SkinMatrix3x4> scratchBoneMatrices;
    std::vector<scene::BonePose> scratchBonePose;
    std::vector<scene::SkinMatrix3x4> scratchEntitySkinMats;
    std::unordered_map<uint32_t, const DynamicAnimState*> scratchAnimLookup;
    rhi::BufferHandle waterMaterialsBuffer{};
    rhi::TextureHandle lightmapTex{};
    uint32_t lightmapBindless = 0;
    std::vector<rhi::TextureHandle> sceneTextures;
    std::vector<GpuMaterial> gpuMaterials;
    std::vector<CpuWaterMaterial> cpuWaterMaterials;
    std::vector<WaterMaterialGpu> scratchWaterMatsGpu;
    std::unordered_map<uint32_t, entt::entity> dynamicEntityMap;
    std::unordered_map<uint32_t, std::vector<entt::entity>> templatePropBatches;
    std::unordered_map<uint32_t, std::vector<entt::entity>> dynamicCloneBatches;
    std::vector<entt::entity> dirtyDynamicEntities;
    std::unordered_map<uint32_t, entt::entity> spriteEntityMap;
    std::vector<entt::entity> dirtySprites;
    std::array<uint32_t, 6> skyFaceBindless{};
    std::array<bool, 6> skyFacePresent{};
    std::array<uint32_t, 6> skyFaceHdrMode{};
    std::array<float, 6> skyFaceVScale{};
    bool skyIsHdr = false;
    bool skyIsComplete = false;

    // Reusable per-frame scratch buffers (zero steady-state heap allocations)
    EntityBatchLists scratchVis;
    std::vector<entt::entity> scratchSky3DWater;
    std::vector<entt::entity> scratchWorldWater;
    std::vector<entt::entity> scratchSky3DSprites;
    std::vector<entt::entity> scratchWorldSprites;
    std::vector<entt::entity> scratchSky3DPropOpaque;
    std::vector<entt::entity> scratchSky3DPropAlphaTest;
    std::vector<entt::entity> scratchSky3DPropTranslucent;
    std::vector<entt::entity> scratchWorldPropOpaque;
    std::vector<entt::entity> scratchWorldPropAlphaTest;
    std::vector<entt::entity> scratchWorldPropTranslucent;
    std::vector<entt::entity> scratchReflWorldOpaque;
    std::vector<entt::entity> scratchReflWorldAlphaTest;
    std::vector<entt::entity> scratchReflPropOpaque;
    std::vector<entt::entity> scratchReflPropAlphaTest;
    std::vector<entt::entity> scratchReflSky3DOpaque;
    std::vector<entt::entity> scratchReflSky3DAlphaTest;
    std::vector<entt::entity> scratchReflSky3DPropOpaque;
    std::vector<entt::entity> scratchReflSky3DPropAlphaTest;
    std::vector<TranslucentDrawItem> scratchTranslucentItems;
    std::vector<SortDrawKey> scratchSortKeys;

    // Lightweight BSP visibility data (no duplicated batch/prop/sprite/light arrays)
    scene::WorldScene cullScene;

    VoidResult EnsureWaterTargets() {
        if (!rhi || targetWidth == 0 || targetHeight == 0) return {};

        if (!hdrRefractTex.IsValid()) {
            rhi::TextureDesc td{};
            td.width = targetWidth;
            td.height = targetHeight;
            td.format = hdrFormat;
            td.samples = rhi::SampleCount::Count1;
            td.usage = rhi::kTextureUsageColorAttachment | rhi::kTextureUsageSampled;
            td.registerBindless = true;
            auto r = rhi->CreateTexture(td);
            if (!r) return std::unexpected(r.error());
            hdrRefractTex = *r;
            hdrRefractBindless = rhi->GetBindlessIndex(*r);
            if (hdrRefractBindless == rhi::kInvalidBindlessIndex) {
                rhi->DestroyTexture(hdrRefractTex);
                hdrRefractTex = {};
                return MakeError(ErrorCode::RhiError, "HDR refraction target missing bindless slot");
            }
            hdrRefractInitialized = false;
        }

        const uint32_t rw = std::max(1u, targetWidth / 2u);
        const uint32_t rh = std::max(1u, targetHeight / 2u);
        if (!reflColorTex.IsValid()) {
            rhi::TextureDesc td{};
            td.width = rw;
            td.height = rh;
            td.format = hdrFormat;
            td.samples = rhi::SampleCount::Count1;
            td.usage = rhi::kTextureUsageColorAttachment | rhi::kTextureUsageSampled;
            td.registerBindless = true;
            auto r = rhi->CreateTexture(td);
            if (!r) return std::unexpected(r.error());
            reflColorTex = *r;
            reflColorBindless = rhi->GetBindlessIndex(*r);
            if (reflColorBindless == rhi::kInvalidBindlessIndex) {
                rhi->DestroyTexture(reflColorTex);
                reflColorTex = {};
                return MakeError(ErrorCode::RhiError, "Planar reflection color target missing bindless slot");
            }
            reflColorInitialized = false;
        }
        if (!reflDepthTex.IsValid()) {
            rhi::TextureDesc td{};
            td.width = rw;
            td.height = rh;
            td.format = rhi::TextureFormat::D32Float;
            td.samples = rhi::SampleCount::Count1;
            td.usage = rhi::kTextureUsageDepthAttachment;
            td.registerBindless = false;
            auto r = rhi->CreateTexture(td);
            if (!r) return std::unexpected(r.error());
            reflDepthTex = *r;
            reflDepthInitialized = false;
        }
        reflWidth = rw;
        reflHeight = rh;
        return {};
    }

    void DestroyWaterTargets() {
        if (!rhi) return;
        if (hdrRefractTex.IsValid()) { rhi->DestroyTexture(hdrRefractTex); hdrRefractTex = {}; }
        if (reflColorTex.IsValid()) { rhi->DestroyTexture(reflColorTex); reflColorTex = {}; }
        if (reflDepthTex.IsValid()) { rhi->DestroyTexture(reflDepthTex); reflDepthTex = {}; }
        hdrRefractBindless = 0;
        reflColorBindless = 0;
        reflWidth = 0;
        reflHeight = 0;
        hdrRefractInitialized = false;
        reflColorInitialized = false;
        reflDepthInitialized = false;
    }

    void DestroyTargets() {
        if (!rhi) return;
        if (hdrMsaaTex.IsValid()) { rhi->DestroyTexture(hdrMsaaTex); hdrMsaaTex = {}; }
        if (hdrResolveTex.IsValid()) { rhi->DestroyTexture(hdrResolveTex); hdrResolveTex = {}; }
        if (depthMsaaTex.IsValid()) { rhi->DestroyTexture(depthMsaaTex); depthMsaaTex = {}; }
        DestroyWaterTargets();
        targetWidth = 0;
        targetHeight = 0;
        hdrResolveBindless = 0;
        hdrResolveInitialized = false;
        hdrMsaaInitialized = false;
        depthMsaaLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    void DestroySceneResources() {
        if (!rhi) return;
        rhi->WaitIdle();
        for (auto& t : sceneTextures) {
            if (t.IsValid()) rhi->DestroyTexture(t);
        }
        sceneTextures.clear();
        if (lightmapTex.IsValid()) { rhi->DestroyTexture(lightmapTex); lightmapTex = {}; }
        if (vertexBuffer.IsValid()) { rhi->DestroyBuffer(vertexBuffer); vertexBuffer = {}; }
        if (indexBuffer.IsValid()) { rhi->DestroyBuffer(indexBuffer); indexBuffer = {}; }
        if (propVertexBuffer.IsValid()) { rhi->DestroyBuffer(propVertexBuffer); propVertexBuffer = {}; }
        if (propIndexBuffer.IsValid()) { rhi->DestroyBuffer(propIndexBuffer); propIndexBuffer = {}; }
        if (skinnedVertexBuffer.IsValid()) { rhi->DestroyBuffer(skinnedVertexBuffer); skinnedVertexBuffer = {}; }
        if (skinnedIndexBuffer.IsValid()) { rhi->DestroyBuffer(skinnedIndexBuffer); skinnedIndexBuffer = {}; }
        skeletons.clear();
        scratchBoneMatrices.clear();
        scratchBonePose.clear();
        scratchEntitySkinMats.clear();
        scratchAnimLookup.clear();
        if (propLightBuffer.IsValid()) { rhi->DestroyBuffer(propLightBuffer); propLightBuffer = {}; }
        if (dummyPropLightBuffer.IsValid()) {
            rhi->BindGlobalStorageBuffer(dummyPropLightBuffer);
        }
        if (waterMaterialsBuffer.IsValid()) { rhi->DestroyBuffer(waterMaterialsBuffer); waterMaterialsBuffer = {}; }
        if (dummyWaterMatBuffer.IsValid()) {
            rhi->BindGlobalWaterMaterialsBuffer(dummyWaterMatBuffer);
        }
        cpuWaterMaterials.clear();
        scratchWaterMatsGpu.clear();
        dynamicEntityMap.clear();
        templatePropBatches.clear();
        dynamicCloneBatches.clear();
        dirtyDynamicEntities.clear();
        spriteEntityMap.clear();
        dirtySprites.clear();
        DestroyWaterTargets();
        sceneHasWater = false;
        exposureNeedsReset = true;
        gpuMaterials.clear();
        skyFaceBindless.fill(whiteFallbackBindless);
        skyFacePresent.fill(false);
        skyFaceHdrMode.fill(0u);
        skyFaceVScale.fill(1.0f);
        skyIsHdr = false;
        skyIsComplete = false;
        lightmapBindless = whiteFallbackBindless;
        indexCount = 0;
        hasScene = false;
        cullScene = {};
        renderRegistry.clear();
        scratchGpuLights.clear();
        scratchDirLights.clear();
        scratchVis.sky3DOpaque.clear();
        scratchVis.sky3DAlphaTest.clear();
        scratchVis.sky3DTranslucent.clear();
        scratchVis.worldOpaque.clear();
        scratchVis.worldAlphaTest.clear();
        scratchVis.worldTranslucent.clear();
        scratchSky3DWater.clear();
        scratchWorldWater.clear();
        scratchSky3DSprites.clear();
        scratchWorldSprites.clear();
        scratchSky3DPropOpaque.clear();
        scratchSky3DPropAlphaTest.clear();
        scratchSky3DPropTranslucent.clear();
        scratchWorldPropOpaque.clear();
        scratchWorldPropAlphaTest.clear();
        scratchWorldPropTranslucent.clear();
        scratchReflWorldOpaque.clear();
        scratchReflWorldAlphaTest.clear();
        scratchReflPropOpaque.clear();
        scratchReflPropAlphaTest.clear();
        scratchReflSky3DOpaque.clear();
        scratchReflSky3DAlphaTest.clear();
        scratchReflSky3DPropOpaque.clear();
        scratchReflSky3DPropAlphaTest.clear();
        scratchTranslucentItems.clear();
        scratchSortKeys.clear();
    }

    void DestroyPipelines() {
        if (!rhi) return;
        auto kill = [&](rhi::PipelineHandle& p, VkPipeline& raw) {
            if (p.IsValid()) { rhi->DestroyPipeline(p); p = {}; }
            raw = VK_NULL_HANDLE;
        };
        kill(skyboxPipe, vkSkyboxPipe);
        kill(worldOpaqueCullBackPipe, vkWorldOpaqueCullBackPipe);
        kill(worldOpaqueNoCullPipe, vkWorldOpaqueNoCullPipe);
        kill(worldAlphaTestCullBackPipe, vkWorldAlphaTestCullBackPipe);
        kill(worldAlphaTestNoCullPipe, vkWorldAlphaTestNoCullPipe);
        kill(worldTranslucentPipe, vkWorldTranslucentPipe);
        kill(worldAdditivePipe, vkWorldAdditivePipe);
        kill(propOpaqueCullBackPipe, vkPropOpaqueCullBackPipe);
        kill(propOpaqueNoCullPipe, vkPropOpaqueNoCullPipe);
        kill(propAlphaTestCullBackPipe, vkPropAlphaTestCullBackPipe);
        kill(propAlphaTestNoCullPipe, vkPropAlphaTestNoCullPipe);
        kill(propTranslucentPipe, vkPropTranslucentPipe);
        kill(propAdditivePipe, vkPropAdditivePipe);
        kill(skinnedPropOpaqueCullBackPipe, vkSkinnedPropOpaqueCullBackPipe);
        kill(skinnedPropOpaqueNoCullPipe, vkSkinnedPropOpaqueNoCullPipe);
        kill(skinnedPropAlphaTestCullBackPipe, vkSkinnedPropAlphaTestCullBackPipe);
        kill(skinnedPropAlphaTestNoCullPipe, vkSkinnedPropAlphaTestNoCullPipe);
        kill(skinnedPropTranslucentPipe, vkSkinnedPropTranslucentPipe);
        kill(skinnedPropAdditivePipe, vkSkinnedPropAdditivePipe);
        kill(waterPipe, vkWaterPipe);
        kill(waterDepthOnlyPipe, vkWaterDepthOnlyPipe);
        kill(spriteAlphaPipe, vkSpriteAlphaPipe);
        kill(spriteAdditivePipe, vkSpriteAdditivePipe);
        kill(exposurePipe, vkExposurePipe);
        kill(clusterBuildPipe, vkClusterBuildPipe);
        kill(clusterCullPipe, vkClusterCullPipe);
        kill(tonemapPipe, vkTonemapPipe);
        kill(reflWorldCullBackPipe, vkReflWorldCullBackPipe);
        kill(reflWorldNoCullPipe, vkReflWorldNoCullPipe);
        kill(reflPropCullBackPipe, vkReflPropCullBackPipe);
        kill(reflPropNoCullPipe, vkReflPropNoCullPipe);
        kill(reflSkinnedPropCullBackPipe, vkReflSkinnedPropCullBackPipe);
        kill(reflSkinnedPropNoCullPipe, vkReflSkinnedPropNoCullPipe);
        kill(reflSkyboxPipe, vkReflSkyboxPipe);
    }

    void DrawBatchList(
        VkCommandBuffer cmd,
        std::vector<entt::entity>& batchEntities,
        const glm::mat4& viewProj,
        const glm::vec3& sortRefPos,
        scene::RenderPassKind passKind,
        const CameraParams& camera,
        uint32_t& ioDrawCalls,
        uint32_t& ioPipeBinds,
        uint32_t& ioPushBytes,
        bool useReflPipes = false) {

        if (batchEntities.empty()) return;

        // Sort opaque/alpha-test front-to-back to maximize hardware early-Z rejection on 4x MSAA iGPU.
        // Group by pipeline variant (CullBack vs NoCull) first to keep pipeline binds minimal.
        if (passKind != scene::RenderPassKind::Translucent) {
            // Precompute sort keys once (avoids O(N log N) EnTT sparse-set lookups inside std::sort).
            scratchSortKeys.clear();
            scratchSortKeys.reserve(batchEntities.size());
            const auto& cbPool = renderRegistry.storage<CullBoundsComponent>();
            const auto& wbPool = renderRegistry.storage<RenderWorldBatchComponent>();
            const auto& linkPool = renderRegistry.storage<DynamicEntityLinkComponent>();
            const auto& stPool = renderRegistry.storage<DynamicEntityStateComponent>();
            for (entt::entity e : batchEntities) {
                const auto& cb = cbPool.get(e);
                const uint32_t matIdx = wbPool.get(e).materialIndex;
                const bool noCull = camera.debugNoCull || (matIdx < gpuMaterials.size() && gpuMaterials[matIdx].noCull);
                glm::vec3 sc = cb.sortCenter;
                if (linkPool.contains(e)) {
                    const entt::entity stEnt = linkPool.get(e).stateEntity;
                    if (stEnt != entt::null && stPool.contains(stEnt)) {
                        sc = glm::vec3(stPool.get(stEnt).activeModel * glm::vec4(sc, 1.0f));
                    }
                }
                const glm::vec3 d = sc - sortRefPos;
                scratchSortKeys.push_back(SortDrawKey{ glm::dot(d, d), noCull ? 1u : 0u, e });
            }
            std::sort(scratchSortKeys.begin(), scratchSortKeys.end(), [](const SortDrawKey& a, const SortDrawKey& b) {
                if (a.noCull != b.noCull) return a.noCull < b.noCull;
                if (a.distSq != b.distSq) return a.distSq < b.distSq;
                return entt::to_integral(a.entity) < entt::to_integral(b.entity);
            });
            for (size_t i = 0; i < scratchSortKeys.size(); ++i) {
                batchEntities[i] = scratchSortKeys[i].entity;
            }
        }

        VkPipeline activePipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->SharedPipelineLayout();

        for (entt::entity e : batchEntities) {
            const auto& batch = renderRegistry.get<RenderWorldBatchComponent>(e);
            const auto& cb = renderRegistry.get<CullBoundsComponent>(e);
            if (batch.indexCount == 0 || batch.materialIndex >= gpuMaterials.size()) continue;
            const GpuMaterial& mat = gpuMaterials[batch.materialIndex];

            const bool forceNoCull = mat.noCull || camera.debugNoCull;
            VkPipeline desiredPipe = VK_NULL_HANDLE;
            if (useReflPipes) {
                desiredPipe = forceNoCull ? vkReflWorldNoCullPipe : vkReflWorldCullBackPipe;
            } else if (passKind == scene::RenderPassKind::Opaque) {
                desiredPipe = forceNoCull ? vkWorldOpaqueNoCullPipe : vkWorldOpaqueCullBackPipe;
            } else if (passKind == scene::RenderPassKind::AlphaTest) {
                desiredPipe = forceNoCull ? vkWorldAlphaTestNoCullPipe : vkWorldAlphaTestCullBackPipe;
            } else {
                desiredPipe = mat.additive ? vkWorldAdditivePipe : vkWorldTranslucentPipe;
            }
            if (desiredPipe == VK_NULL_HANDLE) continue;
            if (desiredPipe != activePipe) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desiredPipe);
                activePipe = desiredPipe;
                ioPipeBinds += 1u;
            }

            WorldPushConstants pc{};
            glm::mat4 mvp = viewProj;
            if (const auto* link = renderRegistry.try_get<DynamicEntityLinkComponent>(e);
                link && link->stateEntity != entt::null) {
                mvp = viewProj * renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity).activeModel;
            }
            pc.viewProj = mvp;
            pc.baseTexIndex = mat.baseTexBindless;
            pc.baseTex2Index = mat.baseTex2Bindless;
            pc.lightmapTexIndex = camera.debugNoLightmap ? whiteFallbackBindless : lightmapBindless;
            pc.flags = mat.baseFlags;
            if (cb.is3DSkybox) pc.flags |= kMatFlagSky3D;
            if (camera.debugNoLightmap) pc.flags |= kMatFlagUnlit;
            if (batch.isDisplacement) pc.flags |= kMatFlagDisplacement;
            pc.tintAndAlpha = mat.tintAndAlpha;
            pc.alphaTestRef = mat.alphaTestRef;
            pc.bumpTexIndex = mat.bumpTexBindless;
            uint32_t envCubeIdx = mat.envCubemapBindless;
            if (batch.envCubemapBindless != rhi::kInvalidBindlessIndex) {
                envCubeIdx = batch.envCubemapBindless;
                pc.flags |= kMatFlagHasEnvMap;
            }
            pc.packedEnvIndices = (envCubeIdx & 0xFFFFu) | ((mat.envMaskBindless & 0xFFFFu) << 16u);
            pc.packedEnvTintRG = mat.packedEnvTintRG;
            pc.packedEnvTintB_Pad = mat.packedEnvTintB_Pad;
            pc.packedBaseScroll = mat.packedBaseScroll;
            pc.packedTex2Scroll = mat.packedTex2Scroll;

            vkCmdPushConstants(
                cmd, layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                0, sizeof(pc), &pc);
            ioPushBytes += static_cast<uint32_t>(sizeof(pc));

            vkCmdDrawIndexed(cmd, batch.indexCount, 1, batch.firstIndex, 0, 0);
            ioDrawCalls += 1u;
        }
    }

    void DrawPropBatchList(
        VkCommandBuffer cmd,
        std::vector<entt::entity>& batchEntities,
        VkBuffer propVb,
        VkBuffer propIb,
        VkBuffer skinnedVb,
        VkBuffer skinnedIb,
        const glm::mat4& viewProj,
        const glm::vec3& sortRefPos,
        scene::RenderPassKind passKind,
        const CameraParams& camera,
        uint32_t& ioDrawCalls,
        uint32_t& ioPipeBinds,
        uint32_t& ioPushBytes,
        bool useReflPipes = false) {

        if (batchEntities.empty()) return;

        if (passKind != scene::RenderPassKind::Translucent) {
            // Precompute sort keys once (avoids O(N log N) EnTT sparse-set lookups inside std::sort).
            scratchSortKeys.clear();
            scratchSortKeys.reserve(batchEntities.size());
            const auto& cbPool = renderRegistry.storage<CullBoundsComponent>();
            const auto& pbPool = renderRegistry.storage<RenderPropBatchComponent>();
            const auto& linkPool = renderRegistry.storage<DynamicEntityLinkComponent>();
            const auto& stPool = renderRegistry.storage<DynamicEntityStateComponent>();
            for (entt::entity e : batchEntities) {
                const auto& cb = cbPool.get(e);
                const auto& pb = pbPool.get(e);
                const uint32_t matIdx = pb.materialIndex;
                const bool noCull = camera.debugNoCull || (matIdx < gpuMaterials.size() && gpuMaterials[matIdx].noCull);
                glm::vec3 sc = cb.sortCenter;
                if (linkPool.contains(e)) {
                    const entt::entity stEnt = linkPool.get(e).stateEntity;
                    if (stEnt != entt::null && stPool.contains(stEnt)) {
                        sc = glm::vec3(stPool.get(stEnt).activeModel * glm::vec4(sc, 1.0f));
                    }
                }
                const glm::vec3 d = sc - sortRefPos;
                const uint32_t sortKeyFlags = (pb.isSkinned ? 2u : 0u) | (noCull ? 1u : 0u);
                scratchSortKeys.push_back(SortDrawKey{ glm::dot(d, d), sortKeyFlags, e });
            }
            std::sort(scratchSortKeys.begin(), scratchSortKeys.end(), [](const SortDrawKey& a, const SortDrawKey& b) {
                if (a.noCull != b.noCull) return a.noCull < b.noCull;
                if (a.distSq != b.distSq) return a.distSq < b.distSq;
                return entt::to_integral(a.entity) < entt::to_integral(b.entity);
            });
            for (size_t i = 0; i < scratchSortKeys.size(); ++i) {
                batchEntities[i] = scratchSortKeys[i].entity;
            }
        }

        int activeGeo = -1; // 0 = static prop, 1 = skinned prop
        VkPipeline activePipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->SharedPipelineLayout();
        const VkDeviceSize vbOffset = 0;

        for (entt::entity e : batchEntities) {
            const auto& pb = renderRegistry.get<RenderPropBatchComponent>(e);
            const auto& cb = renderRegistry.get<CullBoundsComponent>(e);
            if (pb.indexCount == 0 || pb.materialIndex >= gpuMaterials.size()) continue;
            const GpuMaterial& mat = gpuMaterials[pb.materialIndex];

            const int wantGeo = pb.isSkinned ? 1 : 0;
            if (wantGeo == 1) {
                if (skinnedVb == VK_NULL_HANDLE || skinnedIb == VK_NULL_HANDLE) continue;
                if (activeGeo != 1) {
                    vkCmdBindVertexBuffers(cmd, 0, 1, &skinnedVb, &vbOffset);
                    vkCmdBindIndexBuffer(cmd, skinnedIb, 0, VK_INDEX_TYPE_UINT32);
                    activeGeo = 1;
                }
            } else {
                if (propVb == VK_NULL_HANDLE || propIb == VK_NULL_HANDLE) continue;
                if (activeGeo != 0) {
                    vkCmdBindVertexBuffers(cmd, 0, 1, &propVb, &vbOffset);
                    vkCmdBindIndexBuffer(cmd, propIb, 0, VK_INDEX_TYPE_UINT32);
                    activeGeo = 0;
                }
            }

            const bool forceNoCull = mat.noCull || camera.debugNoCull;
            VkPipeline desiredPipe = VK_NULL_HANDLE;
            if (pb.isSkinned) {
                if (useReflPipes) {
                    desiredPipe = forceNoCull ? vkReflSkinnedPropNoCullPipe : vkReflSkinnedPropCullBackPipe;
                } else if (passKind == scene::RenderPassKind::Opaque) {
                    desiredPipe = forceNoCull ? vkSkinnedPropOpaqueNoCullPipe : vkSkinnedPropOpaqueCullBackPipe;
                } else if (passKind == scene::RenderPassKind::AlphaTest) {
                    desiredPipe = forceNoCull ? vkSkinnedPropAlphaTestNoCullPipe : vkSkinnedPropAlphaTestCullBackPipe;
                } else {
                    desiredPipe = mat.additive ? vkSkinnedPropAdditivePipe : vkSkinnedPropTranslucentPipe;
                }
            } else {
                if (useReflPipes) {
                    desiredPipe = forceNoCull ? vkReflPropNoCullPipe : vkReflPropCullBackPipe;
                } else if (passKind == scene::RenderPassKind::Opaque) {
                    desiredPipe = forceNoCull ? vkPropOpaqueNoCullPipe : vkPropOpaqueCullBackPipe;
                } else if (passKind == scene::RenderPassKind::AlphaTest) {
                    desiredPipe = forceNoCull ? vkPropAlphaTestNoCullPipe : vkPropAlphaTestCullBackPipe;
                } else {
                    desiredPipe = mat.additive ? vkPropAdditivePipe : vkPropTranslucentPipe;
                }
            }
            if (desiredPipe == VK_NULL_HANDLE) continue;
            if (desiredPipe != activePipe) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desiredPipe);
                activePipe = desiredPipe;
                ioPipeBinds += 1u;
            }

            PropPushConstants pc{};
            pc.viewProj = viewProj;
            uint32_t boneOffset = 0u;
            if (const auto* link = renderRegistry.try_get<DynamicEntityLinkComponent>(e);
                link && link->stateEntity != entt::null) {
                const auto& st = renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity);
                pc.modelPos = st.activePos;
                pc.modelQuat = st.activeQuat;
                if (pb.isSkinned) {
                    if (st.activeBoneOffset == UINT32_MAX) continue; // Palette overflow guard
                    boneOffset = st.activeBoneOffset;
                }
            }
            pc.baseTexIndex = mat.baseTexBindless;
            pc.flags = mat.baseFlags;
            if (cb.is3DSkybox) pc.flags |= kMatFlagSky3D;
            if (camera.debugNoLightmap) {
                pc.flags |= kMatFlagUnlit;
            } else if (pb.useVhv) {
                pc.flags |= kMatFlagPropVhv;
            }
            pc.lightEntryIndex = pb.lightEntryIndex;
            pc.boneOffset = boneOffset;
            pc.tintAndAlpha = mat.tintAndAlpha;
            pc.alphaTestRef = mat.alphaTestRef;

            vkCmdPushConstants(
                cmd, layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                0, sizeof(pc), &pc);
            ioPushBytes += static_cast<uint32_t>(sizeof(pc));

            vkCmdDrawIndexed(cmd, pb.indexCount, 1, pb.firstIndex, 0, 0);
            ioDrawCalls += 1u;
        }
    }

    void DrawTranslucentInterleaved(
        VkCommandBuffer cmd,
        const std::vector<entt::entity>& worldList,
        const std::vector<entt::entity>& propList,
        VkBuffer worldVb,
        VkBuffer worldIb,
        VkBuffer propVb,
        VkBuffer propIb,
        VkBuffer skinnedVb,
        VkBuffer skinnedIb,
        const glm::vec3& refPos,
        const glm::mat4& viewProj,
        const CameraParams& camera,
        uint32_t& ioDrawCalls,
        uint32_t& ioPipeBinds,
        uint32_t& ioPushBytes) {

        auto& items = scratchTranslucentItems;
        items.clear();
        const bool canWorld = (worldVb != VK_NULL_HANDLE && worldIb != VK_NULL_HANDLE);
        const bool canProp = (propVb != VK_NULL_HANDLE && propIb != VK_NULL_HANDLE) ||
                             (skinnedVb != VK_NULL_HANDLE && skinnedIb != VK_NULL_HANDLE);
        items.reserve((canWorld ? worldList.size() : 0u) + (canProp ? propList.size() : 0u));
        auto pushSortItem = [&](entt::entity e, bool isProp) {
            const auto& cb = renderRegistry.get<CullBoundsComponent>(e);
            glm::vec3 sc = cb.sortCenter;
            if (const auto* link = renderRegistry.try_get<DynamicEntityLinkComponent>(e);
                link && link->stateEntity != entt::null) {
                sc = glm::vec3(renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity).activeModel * glm::vec4(sc, 1.0f));
            }
            const glm::vec3 d = sc - refPos;
            items.push_back(TranslucentDrawItem{ glm::dot(d, d), e, isProp });
        };
        if (canWorld) {
            for (entt::entity e : worldList) pushSortItem(e, false);
        }
        if (canProp) {
            for (entt::entity e : propList) pushSortItem(e, true);
        }
        if (items.empty()) return;

        std::sort(items.begin(), items.end(), [](const TranslucentDrawItem& a, const TranslucentDrawItem& b) {
            return a.distSq > b.distSq;
        });

        int activeGeo = -1; // 0=world, 1=prop
        VkPipeline activePipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->SharedPipelineLayout();
        const VkDeviceSize vbOffset = 0;

        for (const auto& item : items) {
            const auto& cb = renderRegistry.get<CullBoundsComponent>(item.entity);
            if (!item.isProp) {
                const auto& batch = renderRegistry.get<RenderWorldBatchComponent>(item.entity);
                if (batch.indexCount == 0 || batch.materialIndex >= gpuMaterials.size()) continue;
                const GpuMaterial& mat = gpuMaterials[batch.materialIndex];
                if (activeGeo != 0) {
                    vkCmdBindVertexBuffers(cmd, 0, 1, &worldVb, &vbOffset);
                    vkCmdBindIndexBuffer(cmd, worldIb, 0, VK_INDEX_TYPE_UINT32);
                    activeGeo = 0;
                }
                const VkPipeline pipe = mat.additive ? vkWorldAdditivePipe : vkWorldTranslucentPipe;
                if (pipe == VK_NULL_HANDLE) continue;
                if (pipe != activePipe) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    activePipe = pipe;
                    ioPipeBinds += 1u;
                }
                WorldPushConstants pc{};
                glm::mat4 mvp = viewProj;
                if (const auto* link = renderRegistry.try_get<DynamicEntityLinkComponent>(item.entity);
                    link && link->stateEntity != entt::null) {
                    mvp = viewProj * renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity).activeModel;
                }
                pc.viewProj = mvp;
                pc.baseTexIndex = mat.baseTexBindless;
                pc.baseTex2Index = mat.baseTex2Bindless;
                pc.lightmapTexIndex = camera.debugNoLightmap ? whiteFallbackBindless : lightmapBindless;
                pc.flags = mat.baseFlags;
                if (cb.is3DSkybox) pc.flags |= kMatFlagSky3D;
                if (camera.debugNoLightmap) pc.flags |= kMatFlagUnlit;
                if (batch.isDisplacement) pc.flags |= kMatFlagDisplacement;
                pc.tintAndAlpha = mat.tintAndAlpha;
                pc.alphaTestRef = mat.alphaTestRef;
                pc.bumpTexIndex = mat.bumpTexBindless;
                uint32_t envCubeIdx = mat.envCubemapBindless;
                if (batch.envCubemapBindless != rhi::kInvalidBindlessIndex) {
                    envCubeIdx = batch.envCubemapBindless;
                    pc.flags |= kMatFlagHasEnvMap;
                }
                pc.packedEnvIndices = (envCubeIdx & 0xFFFFu) | ((mat.envMaskBindless & 0xFFFFu) << 16u);
                pc.packedEnvTintRG = mat.packedEnvTintRG;
                pc.packedEnvTintB_Pad = mat.packedEnvTintB_Pad;
                pc.packedBaseScroll = mat.packedBaseScroll;
                pc.packedTex2Scroll = mat.packedTex2Scroll;
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
                ioPushBytes += static_cast<uint32_t>(sizeof(pc));
                vkCmdDrawIndexed(cmd, batch.indexCount, 1, batch.firstIndex, 0, 0);
            } else {
                const auto& pb = renderRegistry.get<RenderPropBatchComponent>(item.entity);
                if (pb.indexCount == 0 || pb.materialIndex >= gpuMaterials.size()) continue;
                const GpuMaterial& mat = gpuMaterials[pb.materialIndex];
                if (pb.isSkinned) {
                    if (skinnedVb == VK_NULL_HANDLE || skinnedIb == VK_NULL_HANDLE) continue;
                    if (activeGeo != 2) {
                        vkCmdBindVertexBuffers(cmd, 0, 1, &skinnedVb, &vbOffset);
                        vkCmdBindIndexBuffer(cmd, skinnedIb, 0, VK_INDEX_TYPE_UINT32);
                        activeGeo = 2;
                    }
                } else {
                    if (propVb == VK_NULL_HANDLE || propIb == VK_NULL_HANDLE) continue;
                    if (activeGeo != 1) {
                        vkCmdBindVertexBuffers(cmd, 0, 1, &propVb, &vbOffset);
                        vkCmdBindIndexBuffer(cmd, propIb, 0, VK_INDEX_TYPE_UINT32);
                        activeGeo = 1;
                    }
                }
                const VkPipeline pipe = pb.isSkinned
                    ? (mat.additive ? vkSkinnedPropAdditivePipe : vkSkinnedPropTranslucentPipe)
                    : (mat.additive ? vkPropAdditivePipe : vkPropTranslucentPipe);
                if (pipe == VK_NULL_HANDLE) continue;
                if (pipe != activePipe) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    activePipe = pipe;
                    ioPipeBinds += 1u;
                }
                PropPushConstants pc{};
                pc.viewProj = viewProj;
                uint32_t boneOffset = 0u;
                if (const auto* link = renderRegistry.try_get<DynamicEntityLinkComponent>(item.entity);
                    link && link->stateEntity != entt::null) {
                    const auto& st = renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity);
                    pc.modelPos = st.activePos;
                    pc.modelQuat = st.activeQuat;
                    if (pb.isSkinned) {
                        if (st.activeBoneOffset == UINT32_MAX) continue; // Palette overflow guard
                        boneOffset = st.activeBoneOffset;
                    }
                }
                pc.baseTexIndex = mat.baseTexBindless;
                pc.flags = mat.baseFlags;
                if (cb.is3DSkybox) pc.flags |= kMatFlagSky3D;
                if (camera.debugNoLightmap) pc.flags |= kMatFlagUnlit;
                else if (pb.useVhv) pc.flags |= kMatFlagPropVhv;
                pc.lightEntryIndex = pb.lightEntryIndex;
                pc.boneOffset = boneOffset;
                pc.tintAndAlpha = mat.tintAndAlpha;
                pc.alphaTestRef = mat.alphaTestRef;
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(pc), &pc);
                ioPushBytes += static_cast<uint32_t>(sizeof(pc));
                vkCmdDrawIndexed(cmd, pb.indexCount, 1, pb.firstIndex, 0, 0);
            }
            ioDrawCalls += 1u;
        }
    }

    void DrawWaterList(
        VkCommandBuffer cmd,
        std::vector<entt::entity>& waterList,
        VkBuffer worldVb,
        VkBuffer worldIb,
        const glm::mat4& viewProj,
        const glm::vec3& sortRefPos,
        uint32_t refractTexBindless,
        bool hasDepthTex,
        bool depthOnly,
        uint32_t& ioDrawCalls,
        uint32_t& ioPipeBinds,
        uint32_t& ioPushBytes) {

        const VkPipeline activePipe = depthOnly ? vkWaterDepthOnlyPipe : vkWaterPipe;
        if (waterList.empty() || activePipe == VK_NULL_HANDLE || worldVb == VK_NULL_HANDLE || worldIb == VK_NULL_HANDLE) {
            return;
        }
        if (!depthOnly && waterList.size() > 1u) {
            std::sort(waterList.begin(), waterList.end(), [&](entt::entity a, entt::entity b) {
                auto centerOf = [&](entt::entity e) -> glm::vec3 {
                    const auto& cb = renderRegistry.get<CullBoundsComponent>(e);
                    if (const auto* link = renderRegistry.try_get<DynamicEntityLinkComponent>(e);
                        link && link->stateEntity != entt::null) {
                        return glm::vec3(renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity).activeModel * glm::vec4(cb.sortCenter, 1.0f));
                    }
                    return cb.sortCenter;
                };
                const glm::vec3 da = centerOf(a) - sortRefPos;
                const glm::vec3 db = centerOf(b) - sortRefPos;
                return glm::dot(da, da) > glm::dot(db, db);
            });
        }
        const VkDeviceSize vbOffset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &worldVb, &vbOffset);
        vkCmdBindIndexBuffer(cmd, worldIb, 0, VK_INDEX_TYPE_UINT32);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, activePipe);
        ioPipeBinds += 1u;

        const VkPipelineLayout layout = rhi->SharedPipelineLayout();
        for (entt::entity e : waterList) {
            const auto& batch = renderRegistry.get<RenderWorldBatchComponent>(e);
            const auto& cb = renderRegistry.get<CullBoundsComponent>(e);
            if (batch.indexCount == 0 || batch.materialIndex >= gpuMaterials.size()) continue;
            const GpuMaterial& mat = gpuMaterials[batch.materialIndex];

            WaterPushConstants pc{};
            pc.viewProj = viewProj;
            glm::vec3 modelPos(0.0f);
            glm::vec4 modelQuat(0.0f, 0.0f, 0.0f, 1.0f);
            if (const auto* link = renderRegistry.try_get<DynamicEntityLinkComponent>(e);
                link && link->stateEntity != entt::null) {
                const auto& st = renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity);
                modelPos = st.activePos;
                modelQuat = st.activeQuat;
            }
            uint32_t envCubeIdx = mat.envCubemapBindless;
            uint32_t drawFlags = (mat.baseFlags & kMatFlagHasEnvMap);
            if (batch.envCubemapBindless != rhi::kInvalidBindlessIndex) {
                envCubeIdx = batch.envCubemapBindless;
                drawFlags |= kMatFlagHasEnvMap;
            }
            if (cb.is3DSkybox) drawFlags |= kMatFlagSky3D;
            if (hasDepthTex && !cb.is3DSkybox) drawFlags |= kMatFlagHasDepthTex;

            pc.modelPos = modelPos;
            pc.waterMatIndex = mat.waterMatIndex;
            pc.modelQuat = modelQuat;
            pc.cubemapIndex = envCubeIdx;
            pc.refractTexIndex = refractTexBindless;
            pc._pad = 0u;
            pc.drawFlags = drawFlags;

            vkCmdPushConstants(
                cmd, layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                0, sizeof(pc), &pc);
            ioPushBytes += static_cast<uint32_t>(sizeof(pc));
            vkCmdDrawIndexed(cmd, batch.indexCount, 1, batch.firstIndex, 0, 0);
            ioDrawCalls += 1u;
        }
    }

    void DrawSpriteList(
        VkCommandBuffer cmd,
        std::vector<entt::entity>& spriteEntities,
        const glm::mat4& viewProj,
        const glm::vec3& camPos,
        const glm::vec3& camRight,
        const glm::vec3& camUp,
        uint32_t& ioDrawCalls,
        uint32_t& ioPipeBinds,
        uint32_t& ioPushBytes) {

        if (spriteEntities.empty()) return;
        std::sort(spriteEntities.begin(), spriteEntities.end(), [&](entt::entity a, entt::entity b) {
            const glm::vec3 da = renderRegistry.get<RenderSpriteComponent>(a).activePos - camPos;
            const glm::vec3 db = renderRegistry.get<RenderSpriteComponent>(b).activePos - camPos;
            return glm::dot(da, da) > glm::dot(db, db);
        });

        VkPipeline activePipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->SharedPipelineLayout();
        for (entt::entity e : spriteEntities) {
            const auto& sp = renderRegistry.get<RenderSpriteComponent>(e);
            const auto& cb = renderRegistry.get<CullBoundsComponent>(e);
            if (!sp.activeVisible || sp.materialIndex >= gpuMaterials.size()) continue;
            const GpuMaterial& mat = gpuMaterials[sp.materialIndex];

            const bool isAdditive = mat.additive || sp.activeRenderMode == 3 || sp.activeRenderMode == 5 || sp.activeRenderMode == 9;
            const VkPipeline desired = isAdditive ? vkSpriteAdditivePipe : vkSpriteAlphaPipe;
            if (desired == VK_NULL_HANDLE) continue;
            if (desired != activePipe) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desired);
                activePipe = desired;
                ioPipeBinds += 1u;
            }

            const float halfW = 0.5f * sp.baseWidth * sp.activeScale;
            const float halfH = 0.5f * sp.baseHeight * sp.activeScale;
            const glm::vec3 linColor = SrgbToLinearColor(sp.activeColor) * sp.hdrColorScale;

            SpritePushConstants pc{};
            pc.viewProj = viewProj;
            pc.centerAndScale = glm::vec4(sp.activePos, halfW);
            pc.camRightAndHeight = glm::vec4(camRight, halfH);
            const uint32_t packedFlags = (isAdditive ? 1u : 0u) | (cb.is3DSkybox ? 2u : 0u);
            const uint32_t packed = (mat.baseTexBindless & 0xFFFFu) | (packedFlags << 16u);
            float packedAsFloat = 0.0f;
            std::memcpy(&packedAsFloat, &packed, sizeof(float));
            pc.camUpAndTexFlags = glm::vec4(camUp, packedAsFloat);
            pc.tintAndAlpha = glm::vec4(linColor, sp.activeAlpha);

            vkCmdPushConstants(
                cmd, layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                0, sizeof(pc), &pc);
            ioPushBytes += static_cast<uint32_t>(sizeof(pc));
            vkCmdDraw(cmd, 6, 1, 0, 0);
            ioDrawCalls += 1u;
        }
    }
};

WorldRenderer::WorldRenderer() : m_impl(std::make_unique<Impl>()) {}
WorldRenderer::~WorldRenderer() { Shutdown(); }

VoidResult WorldRenderer::Initialize(
    rhi::vk::VkDeviceContext& rhi,
    const std::filesystem::path& shaderDir) {

    Shutdown();
    m_impl->rhi = &rhi;

    // Prefer packed B10G11R11_UFLOAT_PACK32 (4 B/sample vs 8 B/sample for RGBA16F) when supported;
    // halves HDR 4x MSAA + resolve target memory (~39.6 MiB saved at 1080p).
    if (rhi.SupportsFormatAsHdrColorTarget(rhi::TextureFormat::B10G11R11Float)) {
        m_impl->hdrFormat = rhi::TextureFormat::B10G11R11Float;
    } else {
        m_impl->hdrFormat = rhi::TextureFormat::Rgba16Float;
    }

    // 1. Create 1x1 white fallback texture (linear RGBA8)
    {
        const std::array<uint8_t, 4> whitePx = { 255, 255, 255, 255 };
        rhi::TextureDesc td{};
        td.width = 1;
        td.height = 1;
        td.mipLevels = 1;
        td.format = rhi::TextureFormat::Rgba8Unorm;
        td.usage = rhi::kTextureUsageSampled | rhi::kTextureUsageTransferDst;
        td.registerBindless = true;

        rhi::TextureSubresourceUpload up{};
        up.width = 1;
        up.height = 1;
        up.data = std::as_bytes(std::span<const uint8_t>(whitePx));

        auto texRes = rhi.CreateTexture(td, std::span<const rhi::TextureSubresourceUpload>(&up, 1));
        if (!texRes) { Shutdown(); return std::unexpected(texRes.error()); }
        m_impl->whiteFallbackTex = *texRes;
        m_impl->whiteFallbackBindless = rhi.GetBindlessIndex(*texRes);
        if (m_impl->whiteFallbackBindless == rhi::kInvalidBindlessIndex) {
            Shutdown();
            return MakeError(ErrorCode::RhiError, "Fallback white texture missing bindless slot");
        }
        m_impl->lightmapBindless = m_impl->whiteFallbackBindless;
        m_impl->skyFaceBindless.fill(m_impl->whiteFallbackBindless);
    }

    // 1b. Persistent 1-entry dummy prop light storage buffer so Set 0 binding 2 is never dangling.
    {
        const PropLightingEntryGpu dummy{};
        rhi::BufferDesc dDesc{};
        dDesc.sizeBytes = sizeof(PropLightingEntryGpu);
        dDesc.usage = rhi::kBufferUsageStorage;
        dDesc.hostVisible = false;
        auto dRes = rhi.CreateBuffer(dDesc, std::as_bytes(std::span<const PropLightingEntryGpu>(&dummy, 1)));
        if (!dRes) { Shutdown(); return std::unexpected(dRes.error()); }
        m_impl->dummyPropLightBuffer = *dRes;
        rhi.BindGlobalStorageBuffer(m_impl->dummyPropLightBuffer);

        const WaterMaterialGpu dummyWater{};
        rhi::BufferDesc wDesc{};
        wDesc.sizeBytes = sizeof(WaterMaterialGpu);
        wDesc.usage = rhi::kBufferUsageStorage | rhi::kBufferUsageTransferDst;
        wDesc.hostVisible = false;
        auto wRes = rhi.CreateBuffer(wDesc, std::as_bytes(std::span<const WaterMaterialGpu>(&dummyWater, 1)));
        if (!wRes) { Shutdown(); return std::unexpected(wRes.error()); }
        m_impl->dummyWaterMatBuffer = *wRes;
        rhi.BindGlobalWaterMaterialsBuffer(m_impl->dummyWaterMatBuffer);
    }

    // 1c. Persistent global FrameGlobals uniform buffer (Set 0 binding 4) & auto-exposure SSBO (binding 5)
    {
        const FrameGlobalsGpu initGlobals{};
        rhi::BufferDesc fgDesc{};
        fgDesc.sizeBytes = sizeof(FrameGlobalsGpu);
        fgDesc.usage = rhi::kBufferUsageUniform | rhi::kBufferUsageTransferDst;
        fgDesc.hostVisible = false;
        auto fgRes = rhi.CreateBuffer(fgDesc, std::as_bytes(std::span<const FrameGlobalsGpu>(&initGlobals, 1)));
        if (!fgRes) { Shutdown(); return std::unexpected(fgRes.error()); }
        m_impl->frameGlobalsBuffer = *fgRes;
        rhi.BindGlobalUniformBuffer(m_impl->frameGlobalsBuffer);

        const float initExp[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        rhi::BufferDesc expDesc{};
        expDesc.sizeBytes = sizeof(initExp);
        expDesc.usage = rhi::kBufferUsageStorage;
        expDesc.hostVisible = false;
        auto expRes = rhi.CreateBuffer(expDesc, std::as_bytes(std::span<const float>(initExp)));
        if (!expRes) { Shutdown(); return std::unexpected(expRes.error()); }
        m_impl->exposureBuffer = *expRes;
        rhi.BindGlobalExposureBuffer(m_impl->exposureBuffer);
        m_impl->exposureNeedsReset = true;
    }

    // 1d. Persistent clustered forward buffers (Set 0 bindings 8..11)
    {
        rhi::BufferDesc lDesc{};
        lDesc.sizeBytes = static_cast<uint64_t>(kMaxGpuLights) * sizeof(GpuLightDataGpu);
        lDesc.usage = rhi::kBufferUsageStorage | rhi::kBufferUsageTransferDst;
        lDesc.hostVisible = false;
        auto lRes = rhi.CreateBuffer(lDesc);
        if (!lRes) { Shutdown(); return std::unexpected(lRes.error()); }
        m_impl->lightsBuffer = *lRes;
        rhi.BindGlobalLightsBuffer(m_impl->lightsBuffer);

        rhi::BufferDesc aDesc{};
        aDesc.sizeBytes = static_cast<uint64_t>(kClusterCount) * sizeof(ClusterAabbGpu);
        aDesc.usage = rhi::kBufferUsageStorage;
        aDesc.hostVisible = false;
        auto aRes = rhi.CreateBuffer(aDesc);
        if (!aRes) { Shutdown(); return std::unexpected(aRes.error()); }
        m_impl->clusterAabbBuffer = *aRes;

        rhi::BufferDesc gDesc{};
        gDesc.sizeBytes = static_cast<uint64_t>(kClusterCount) * sizeof(ClusterGridEntryGpu);
        gDesc.usage = rhi::kBufferUsageStorage;
        gDesc.hostVisible = false;
        auto gRes = rhi.CreateBuffer(gDesc);
        if (!gRes) { Shutdown(); return std::unexpected(gRes.error()); }
        m_impl->clusterGridBuffer = *gRes;

        rhi::BufferDesc iDesc{};
        iDesc.sizeBytes = static_cast<uint64_t>(kClusterCount) * kMaxLightsPerCluster * sizeof(uint32_t);
        iDesc.usage = rhi::kBufferUsageStorage;
        iDesc.hostVisible = false;
        auto iRes = rhi.CreateBuffer(iDesc);
        if (!iRes) { Shutdown(); return std::unexpected(iRes.error()); }
        m_impl->clusterIndicesBuffer = *iRes;

        rhi.BindGlobalClusterBuffers(
            m_impl->clusterAabbBuffer, m_impl->clusterGridBuffer, m_impl->clusterIndicesBuffer);
        m_impl->clusterAabbsDirty = true;
        m_impl->clusterBuffersInitialized = false;
        m_impl->scratchGpuLights.reserve(kMaxGpuLights);
        m_impl->scratchDirLights.reserve(kMaxDirectionalLights);
    }

    // 1e. Persistent GPU skinning bone matrices buffer (Set 0 binding 12)
    {
        std::vector<scene::SkinMatrix3x4> initBones(kMaxBoneMatrices);
        rhi::BufferDesc bDesc{};
        bDesc.sizeBytes = static_cast<uint64_t>(kMaxBoneMatrices) * sizeof(scene::SkinMatrix3x4);
        bDesc.usage = rhi::kBufferUsageStorage | rhi::kBufferUsageTransferDst;
        bDesc.hostVisible = false;
        auto bRes = rhi.CreateBuffer(
            bDesc,
            std::as_bytes(std::span<const scene::SkinMatrix3x4>(initBones)));
        if (!bRes) { Shutdown(); return std::unexpected(bRes.error()); }
        m_impl->boneMatricesBuffer = *bRes;
        m_impl->boneMatricesInitialized = true;
        rhi.BindGlobalBoneMatricesBuffer(m_impl->boneMatricesBuffer);
    }

    // 2. Load compiled SPIR-V shaders
    auto worldVs = rhi::vk::LoadSpirvFile(shaderDir / "world_vs.spv");
    auto worldPs = rhi::vk::LoadSpirvFile(shaderDir / "world_ps.spv");
    auto propVs = rhi::vk::LoadSpirvFile(shaderDir / "prop_vs.spv");
    auto propSkinnedVs = rhi::vk::LoadSpirvFile(shaderDir / "prop_skinned_vs.spv");
    auto propPs = rhi::vk::LoadSpirvFile(shaderDir / "prop_ps.spv");
    auto skyVs = rhi::vk::LoadSpirvFile(shaderDir / "skybox_vs.spv");
    auto skyPs = rhi::vk::LoadSpirvFile(shaderDir / "skybox_ps.spv");
    auto waterVs = rhi::vk::LoadSpirvFile(shaderDir / "water_vs.spv");
    auto waterPs = rhi::vk::LoadSpirvFile(shaderDir / "water_ps.spv");
    auto spriteVs = rhi::vk::LoadSpirvFile(shaderDir / "sprite_vs.spv");
    auto spritePs = rhi::vk::LoadSpirvFile(shaderDir / "sprite_ps.spv");
    auto expCs = rhi::vk::LoadSpirvFile(shaderDir / "exposure_cs.spv");
    auto clusterBuildCs = rhi::vk::LoadSpirvFile(shaderDir / "cluster_build_cs.spv");
    auto clusterCullCs = rhi::vk::LoadSpirvFile(shaderDir / "cluster_cull_cs.spv");
    auto toneVs = rhi::vk::LoadSpirvFile(shaderDir / "tonemap_vs.spv");
    auto tonePs = rhi::vk::LoadSpirvFile(shaderDir / "tonemap_ps.spv");

    if (!worldVs || !worldPs || !propVs || !propSkinnedVs || !propPs || !skyVs || !skyPs ||
        !waterVs || !waterPs || !spriteVs || !spritePs || !expCs ||
        !clusterBuildCs || !clusterCullCs || !toneVs || !tonePs) {
        Shutdown();
        return MakeError(ErrorCode::IoError, "Missing compiled SPIR-V shaders in '{}'", shaderDir.string());
    }

    // 3. Vertex layout matching slw::scene::WorldVertex (64 bytes)
    const std::vector<rhi::VertexBindingDesc> worldBindings = {
        { 0, static_cast<uint32_t>(sizeof(scene::WorldVertex)) }
    };
    const std::vector<rhi::VertexAttributeDesc> worldAttrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, position)),      rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, normal)),        rhi::VertexFormat::Float3 },
        { 2, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, baseUv)),        rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, lightmapUv)),    rhi::VertexFormat::Float2 },
        { 4, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, blendAlpha)),    rhi::VertexFormat::Float1 },
        { 5, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, tangent)),       rhi::VertexFormat::Float4 },
        { 6, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, bumpLmStrideU)), rhi::VertexFormat::Float1 },
    };

    // Prop vertex layout matching slw::scene::PropVertex (44 bytes)
    const std::vector<rhi::VertexBindingDesc> propBindings = {
        { 0, static_cast<uint32_t>(sizeof(scene::PropVertex)) }
    };
    const std::vector<rhi::VertexAttributeDesc> propAttrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(scene::PropVertex, position)),    rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(scene::PropVertex, normal)),      rhi::VertexFormat::Float3 },
        { 2, 0, static_cast<uint32_t>(offsetof(scene::PropVertex, uv)),          rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(scene::PropVertex, vertexColor)), rhi::VertexFormat::Float3 },
    };

    auto makeWorldPipe = [&](rhi::CullMode cull, bool depthWrite, rhi::BlendMode blend, bool a2c) -> Result<rhi::PipelineHandle> {
        rhi::GraphicsPipelineDesc d{};
        d.vertexSpirv = *worldVs;
        d.fragmentSpirv = *worldPs;
        d.vertexBindings = worldBindings;
        d.vertexAttributes = worldAttrs;
        d.colorFormat = m_impl->hdrFormat;
        d.depthFormat = rhi::TextureFormat::D32Float;
        d.samples = rhi::SampleCount::Count4;
        d.cullMode = cull;
        d.frontFaceCCW = true;
        d.depthTestEnable = true;
        d.depthWriteEnable = depthWrite;
        d.depthCompare = rhi::DepthCompare::LessEqual;
        d.blendMode = blend;
        d.alphaToCoverage = a2c;
        return rhi.CreateGraphicsPipeline(d);
    };

    auto makePropPipe = [&](rhi::CullMode cull, bool depthWrite, rhi::BlendMode blend, bool a2c) -> Result<rhi::PipelineHandle> {
        rhi::GraphicsPipelineDesc d{};
        d.vertexSpirv = *propVs;
        d.fragmentSpirv = *propPs;
        d.vertexBindings = propBindings;
        d.vertexAttributes = propAttrs;
        d.colorFormat = m_impl->hdrFormat;
        d.depthFormat = rhi::TextureFormat::D32Float;
        d.samples = rhi::SampleCount::Count4;
        d.cullMode = cull;
        d.frontFaceCCW = true;
        d.depthTestEnable = true;
        d.depthWriteEnable = depthWrite;
        d.depthCompare = rhi::DepthCompare::LessEqual;
        d.blendMode = blend;
        d.alphaToCoverage = a2c;
        return rhi.CreateGraphicsPipeline(d);
    };

    const std::vector<rhi::VertexBindingDesc> skinnedPropBindings = {
        { 0, static_cast<uint32_t>(sizeof(scene::SkinnedVertex)) }
    };
    const std::vector<rhi::VertexAttributeDesc> skinnedPropAttrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(scene::SkinnedVertex, position)),    rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(scene::SkinnedVertex, normal)),      rhi::VertexFormat::Float3 },
        { 2, 0, static_cast<uint32_t>(offsetof(scene::SkinnedVertex, uv)),          rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(scene::SkinnedVertex, boneWeights)), rhi::VertexFormat::Float4 },
        { 4, 0, static_cast<uint32_t>(offsetof(scene::SkinnedVertex, boneIndices)), rhi::VertexFormat::Uint4  },
    };

    auto makeSkinnedPropPipe = [&](rhi::CullMode cull, bool depthWrite, rhi::BlendMode blend, bool a2c) -> Result<rhi::PipelineHandle> {
        rhi::GraphicsPipelineDesc d{};
        d.vertexSpirv = *propSkinnedVs;
        d.fragmentSpirv = *propPs;
        d.vertexBindings = skinnedPropBindings;
        d.vertexAttributes = skinnedPropAttrs;
        d.colorFormat = m_impl->hdrFormat;
        d.depthFormat = rhi::TextureFormat::D32Float;
        d.samples = rhi::SampleCount::Count4;
        d.cullMode = cull;
        d.frontFaceCCW = true;
        d.depthTestEnable = true;
        d.depthWriteEnable = depthWrite;
        d.depthCompare = rhi::DepthCompare::LessEqual;
        d.blendMode = blend;
        d.alphaToCoverage = a2c;
        return rhi.CreateGraphicsPipeline(d);
    };

    auto assignPipe = [&](rhi::PipelineHandle& dst, VkPipeline& rawDst, Result<rhi::PipelineHandle> res) -> VoidResult {
        if (!res) return std::unexpected(res.error());
        dst = *res;
        rawDst = rhi.GetVkPipeline(*res);
        return {};
    };

    if (auto r = assignPipe(m_impl->worldOpaqueCullBackPipe, m_impl->vkWorldOpaqueCullBackPipe, makeWorldPipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->worldOpaqueNoCullPipe, m_impl->vkWorldOpaqueNoCullPipe, makeWorldPipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->worldAlphaTestCullBackPipe, m_impl->vkWorldAlphaTestCullBackPipe, makeWorldPipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->worldAlphaTestNoCullPipe, m_impl->vkWorldAlphaTestNoCullPipe, makeWorldPipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->worldTranslucentPipe, m_impl->vkWorldTranslucentPipe, makeWorldPipe(rhi::CullMode::None, false, rhi::BlendMode::AlphaBlend, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->worldAdditivePipe, m_impl->vkWorldAdditivePipe, makeWorldPipe(rhi::CullMode::None, false, rhi::BlendMode::Additive, false)); !r) { Shutdown(); return r; }

    if (auto r = assignPipe(m_impl->propOpaqueCullBackPipe, m_impl->vkPropOpaqueCullBackPipe, makePropPipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->propOpaqueNoCullPipe, m_impl->vkPropOpaqueNoCullPipe, makePropPipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->propAlphaTestCullBackPipe, m_impl->vkPropAlphaTestCullBackPipe, makePropPipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->propAlphaTestNoCullPipe, m_impl->vkPropAlphaTestNoCullPipe, makePropPipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->propTranslucentPipe, m_impl->vkPropTranslucentPipe, makePropPipe(rhi::CullMode::None, false, rhi::BlendMode::AlphaBlend, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->propAdditivePipe, m_impl->vkPropAdditivePipe, makePropPipe(rhi::CullMode::None, false, rhi::BlendMode::Additive, false)); !r) { Shutdown(); return r; }

    if (auto r = assignPipe(m_impl->skinnedPropOpaqueCullBackPipe, m_impl->vkSkinnedPropOpaqueCullBackPipe, makeSkinnedPropPipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->skinnedPropOpaqueNoCullPipe, m_impl->vkSkinnedPropOpaqueNoCullPipe, makeSkinnedPropPipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->skinnedPropAlphaTestCullBackPipe, m_impl->vkSkinnedPropAlphaTestCullBackPipe, makeSkinnedPropPipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->skinnedPropAlphaTestNoCullPipe, m_impl->vkSkinnedPropAlphaTestNoCullPipe, makeSkinnedPropPipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->skinnedPropTranslucentPipe, m_impl->vkSkinnedPropTranslucentPipe, makeSkinnedPropPipe(rhi::CullMode::None, false, rhi::BlendMode::AlphaBlend, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->skinnedPropAdditivePipe, m_impl->vkSkinnedPropAdditivePipe, makeSkinnedPropPipe(rhi::CullMode::None, false, rhi::BlendMode::Additive, false)); !r) { Shutdown(); return r; }

    // 4. 2D Skybox pipeline (4x MSAA HDR, early-Z at far plane z=1.0 via LessEqual, no depth write)
    {
        rhi::GraphicsPipelineDesc d{};
        d.vertexSpirv = *skyVs;
        d.fragmentSpirv = *skyPs;
        d.colorFormat = m_impl->hdrFormat;
        d.depthFormat = rhi::TextureFormat::D32Float;
        d.samples = rhi::SampleCount::Count4;
        d.cullMode = rhi::CullMode::None;
        d.depthTestEnable = true;
        d.depthWriteEnable = false;
        d.depthCompare = rhi::DepthCompare::LessEqual;
        if (auto r = assignPipe(m_impl->skyboxPipe, m_impl->vkSkyboxPipe, rhi.CreateGraphicsPipeline(d)); !r) { Shutdown(); return r; }
    }

    // 4b. Water pipeline (4x MSAA HDR, depth test LessEqual, depthWrite=false so depthMsaa stays
    // in DEPTH_READ_ONLY_OPTIMAL for direct Texture2DMS<float> reads in water.hlsl; CullBack keeps
    // coplanar waterbeneath faces from overwriting abovewater surfaces and vice versa)
    {
        rhi::GraphicsPipelineDesc d{};
        d.vertexSpirv = *waterVs;
        d.fragmentSpirv = *waterPs;
        d.vertexBindings = worldBindings;
        d.vertexAttributes = worldAttrs;
        d.colorFormat = m_impl->hdrFormat;
        d.depthFormat = rhi::TextureFormat::D32Float;
        d.samples = rhi::SampleCount::Count4;
        d.cullMode = rhi::CullMode::Back;
        d.frontFaceCCW = true;
        d.depthTestEnable = true;
        d.depthWriteEnable = false;
        d.depthCompare = rhi::DepthCompare::LessEqual;
        d.blendMode = rhi::BlendMode::Opaque;
        if (auto r = assignPipe(m_impl->waterPipe, m_impl->vkWaterPipe, rhi.CreateGraphicsPipeline(d)); !r) { Shutdown(); return r; }

        // Depth-only water stamp pipeline (used only when translucent/sprites are present after water)
        rhi::GraphicsPipelineDesc dd{};
        dd.vertexSpirv = *waterVs;
        dd.vertexBindings = worldBindings;
        dd.vertexAttributes = worldAttrs;
        dd.colorFormat = rhi::TextureFormat::Unknown;
        dd.depthFormat = rhi::TextureFormat::D32Float;
        dd.samples = rhi::SampleCount::Count4;
        dd.cullMode = rhi::CullMode::Back;
        dd.frontFaceCCW = true;
        dd.depthTestEnable = true;
        dd.depthWriteEnable = true;
        dd.depthCompare = rhi::DepthCompare::LessEqual;
        if (auto r = assignPipe(m_impl->waterDepthOnlyPipe, m_impl->vkWaterDepthOnlyPipe, rhi.CreateGraphicsPipeline(dd)); !r) { Shutdown(); return r; }
    }

    // 4c. Billboard sprite pipelines (alpha blend & additive, depth test on, depth write off)
    {
        auto makeSpritePipe = [&](rhi::BlendMode blend) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertexSpirv = *spriteVs;
            d.fragmentSpirv = *spritePs;
            d.colorFormat = m_impl->hdrFormat;
            d.depthFormat = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count4;
            d.cullMode = rhi::CullMode::None;
            d.depthTestEnable = true;
            d.depthWriteEnable = false;
            d.depthCompare = rhi::DepthCompare::LessEqual;
            d.blendMode = blend;
            return rhi.CreateGraphicsPipeline(d);
        };
        if (auto r = assignPipe(m_impl->spriteAlphaPipe, m_impl->vkSpriteAlphaPipe, makeSpritePipe(rhi::BlendMode::AlphaBlend)); !r) { Shutdown(); return r; }
        if (auto r = assignPipe(m_impl->spriteAdditivePipe, m_impl->vkSpriteAdditivePipe, makeSpritePipe(rhi::BlendMode::Additive)); !r) { Shutdown(); return r; }
    }

    // 4d. Auto-exposure compute pipeline (144 threads x 4 taps) & clustered forward compute pipelines
    {
        rhi::ComputePipelineDesc cd{};
        cd.computeSpirv = *expCs;
        if (auto r = assignPipe(m_impl->exposurePipe, m_impl->vkExposurePipe, rhi.CreateComputePipeline(cd)); !r) { Shutdown(); return r; }

        rhi::ComputePipelineDesc cbDesc{};
        cbDesc.computeSpirv = *clusterBuildCs;
        if (auto r = assignPipe(m_impl->clusterBuildPipe, m_impl->vkClusterBuildPipe, rhi.CreateComputePipeline(cbDesc)); !r) { Shutdown(); return r; }

        rhi::ComputePipelineDesc ccDesc{};
        ccDesc.computeSpirv = *clusterCullCs;
        if (auto r = assignPipe(m_impl->clusterCullPipe, m_impl->vkClusterCullPipe, rhi.CreateComputePipeline(ccDesc)); !r) { Shutdown(); return r; }
    }

    // 4e. Half-res 1x planar reflection pipelines (dedicated SLW_PLANAR_CLIP shaders with discard;
    // main world_ps/prop_ps stay discard-free to preserve hardware Early-Z/HiZ on 4x MSAA passes).
    // CullMode::Back + frontFaceCCW = false matches handedness flip from MakeReflectZMatrix.
    if (rhi.SupportsDemoteToHelperInvocation()) {
        auto worldReflPs = rhi::vk::LoadSpirvFile(shaderDir / "world_refl_ps.spv");
        auto propReflPs = rhi::vk::LoadSpirvFile(shaderDir / "prop_refl_ps.spv");
        if (!worldReflPs || !propReflPs) {
            Shutdown();
            return MakeError(ErrorCode::IoError, "Missing compiled reflection SPIR-V shaders in '{}'", shaderDir.string());
        }
        auto makeReflWorldPipe = [&](rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertexSpirv = *worldVs;
            d.fragmentSpirv = *worldReflPs;
            d.vertexBindings = worldBindings;
            d.vertexAttributes = worldAttrs;
            d.colorFormat = m_impl->hdrFormat;
            d.depthFormat = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cullMode = cull;
            d.frontFaceCCW = false;
            d.depthTestEnable = true;
            d.depthWriteEnable = true;
            d.depthCompare = rhi::DepthCompare::LessEqual;
            d.blendMode = rhi::BlendMode::Opaque;
            d.alphaToCoverage = false;
            return rhi.CreateGraphicsPipeline(d);
        };
        auto makeReflPropPipe = [&](rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertexSpirv = *propVs;
            d.fragmentSpirv = *propReflPs;
            d.vertexBindings = propBindings;
            d.vertexAttributes = propAttrs;
            d.colorFormat = m_impl->hdrFormat;
            d.depthFormat = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cullMode = cull;
            d.frontFaceCCW = false;
            d.depthTestEnable = true;
            d.depthWriteEnable = true;
            d.depthCompare = rhi::DepthCompare::LessEqual;
            d.blendMode = rhi::BlendMode::Opaque;
            d.alphaToCoverage = false;
            return rhi.CreateGraphicsPipeline(d);
        };
        auto makeReflSkinnedPropPipe = [&](rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertexSpirv = *propSkinnedVs;
            d.fragmentSpirv = *propReflPs;
            d.vertexBindings = skinnedPropBindings;
            d.vertexAttributes = skinnedPropAttrs;
            d.colorFormat = m_impl->hdrFormat;
            d.depthFormat = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cullMode = cull;
            d.frontFaceCCW = false;
            d.depthTestEnable = true;
            d.depthWriteEnable = true;
            d.depthCompare = rhi::DepthCompare::LessEqual;
            d.blendMode = rhi::BlendMode::Opaque;
            d.alphaToCoverage = false;
            return rhi.CreateGraphicsPipeline(d);
        };
        if (auto r = assignPipe(m_impl->reflWorldCullBackPipe, m_impl->vkReflWorldCullBackPipe, makeReflWorldPipe(rhi::CullMode::Back)); !r) { Shutdown(); return r; }
        if (auto r = assignPipe(m_impl->reflWorldNoCullPipe, m_impl->vkReflWorldNoCullPipe, makeReflWorldPipe(rhi::CullMode::None)); !r) { Shutdown(); return r; }
        if (auto r = assignPipe(m_impl->reflPropCullBackPipe, m_impl->vkReflPropCullBackPipe, makeReflPropPipe(rhi::CullMode::Back)); !r) { Shutdown(); return r; }
        if (auto r = assignPipe(m_impl->reflPropNoCullPipe, m_impl->vkReflPropNoCullPipe, makeReflPropPipe(rhi::CullMode::None)); !r) { Shutdown(); return r; }
        if (auto r = assignPipe(m_impl->reflSkinnedPropCullBackPipe, m_impl->vkReflSkinnedPropCullBackPipe, makeReflSkinnedPropPipe(rhi::CullMode::Back)); !r) { Shutdown(); return r; }
        if (auto r = assignPipe(m_impl->reflSkinnedPropNoCullPipe, m_impl->vkReflSkinnedPropNoCullPipe, makeReflSkinnedPropPipe(rhi::CullMode::None)); !r) { Shutdown(); return r; }

        rhi::GraphicsPipelineDesc sd{};
        sd.vertexSpirv = *skyVs;
        sd.fragmentSpirv = *skyPs;
        sd.colorFormat = m_impl->hdrFormat;
        sd.depthFormat = rhi::TextureFormat::D32Float;
        sd.samples = rhi::SampleCount::Count1;
        sd.cullMode = rhi::CullMode::None;
        sd.depthTestEnable = true;
        sd.depthWriteEnable = false;
        sd.depthCompare = rhi::DepthCompare::LessEqual;
        if (auto r = assignPipe(m_impl->reflSkyboxPipe, m_impl->vkReflSkyboxPipe, rhi.CreateGraphicsPipeline(sd)); !r) { Shutdown(); return r; }
    } else {
        log::Warn("GPU lacks shaderDemoteToHelperInvocation; planar water reflections disabled (using env_cubemap fallback)");
    }

    // 5. Tonemap pipeline (1x swapchain sRGB format)
    {
        rhi::GraphicsPipelineDesc d{};
        d.vertexSpirv = *toneVs;
        d.fragmentSpirv = *tonePs;
        d.colorFormat = rhi.SwapchainFormat();
        d.depthFormat = rhi::TextureFormat::Unknown;
        d.samples = rhi::SampleCount::Count1;
        d.cullMode = rhi::CullMode::None;
        if (auto r = assignPipe(m_impl->tonemapPipe, m_impl->vkTonemapPipe, rhi.CreateGraphicsPipeline(d)); !r) { Shutdown(); return r; }
    }

    // Create initial targets matching current swapchain size (if non-zero)
    if (rhi.SwapchainWidth() > 0 && rhi.SwapchainHeight() > 0) {
        if (auto r = ResizeTargets(rhi.SwapchainWidth(), rhi.SwapchainHeight()); !r) {
            Shutdown();
            return r;
        }
    }

    log::Info("WorldRenderer initialized (HDR {}, 4x MSAA, alpha-to-coverage)",
              m_impl->hdrFormat == rhi::TextureFormat::B10G11R11Float ? "B10G11R11F" : "RGBA16F");
    return {};
}

void WorldRenderer::Shutdown() {
    if (!m_impl || !m_impl->rhi) return;
    m_impl->rhi->WaitIdle();
    m_impl->DestroySceneResources();
    m_impl->DestroyTargets();
    m_impl->DestroyPipelines();
    if (m_impl->boneMatricesBuffer.IsValid()) {
        m_impl->rhi->DestroyBuffer(m_impl->boneMatricesBuffer);
        m_impl->boneMatricesBuffer = {};
    }
    if (m_impl->clusterIndicesBuffer.IsValid()) {
        m_impl->rhi->DestroyBuffer(m_impl->clusterIndicesBuffer);
        m_impl->clusterIndicesBuffer = {};
    }
    if (m_impl->clusterGridBuffer.IsValid()) {
        m_impl->rhi->DestroyBuffer(m_impl->clusterGridBuffer);
        m_impl->clusterGridBuffer = {};
    }
    if (m_impl->clusterAabbBuffer.IsValid()) {
        m_impl->rhi->DestroyBuffer(m_impl->clusterAabbBuffer);
        m_impl->clusterAabbBuffer = {};
    }
    if (m_impl->lightsBuffer.IsValid()) {
        m_impl->rhi->DestroyBuffer(m_impl->lightsBuffer);
        m_impl->lightsBuffer = {};
    }
    if (m_impl->exposureBuffer.IsValid()) {
        m_impl->rhi->DestroyBuffer(m_impl->exposureBuffer);
        m_impl->exposureBuffer = {};
    }
    if (m_impl->frameGlobalsBuffer.IsValid()) {
        m_impl->rhi->DestroyBuffer(m_impl->frameGlobalsBuffer);
        m_impl->frameGlobalsBuffer = {};
    }
    if (m_impl->dummyWaterMatBuffer.IsValid()) {
        m_impl->rhi->DestroyBuffer(m_impl->dummyWaterMatBuffer);
        m_impl->dummyWaterMatBuffer = {};
    }
    if (m_impl->dummyPropLightBuffer.IsValid()) {
        m_impl->rhi->DestroyBuffer(m_impl->dummyPropLightBuffer);
        m_impl->dummyPropLightBuffer = {};
    }
    if (m_impl->whiteFallbackTex.IsValid()) {
        m_impl->rhi->DestroyTexture(m_impl->whiteFallbackTex);
        m_impl->whiteFallbackTex = {};
    }
    m_impl->rhi = nullptr;
    m_initialCamera.reset();
    m_stats = {};
}

VoidResult WorldRenderer::ResizeTargets(uint32_t width, uint32_t height) {
    if (!m_impl || !m_impl->rhi) {
        return MakeError(ErrorCode::Internal, "WorldRenderer not initialized");
    }
    if (width == 0 || height == 0) return {};
    if (width == m_impl->targetWidth && height == m_impl->targetHeight) return {};

    m_impl->rhi->WaitIdle();
    m_impl->DestroyTargets();

    // 4x MSAA HDR color target
    {
        rhi::TextureDesc td{};
        td.width = width;
        td.height = height;
        td.format = m_impl->hdrFormat;
        td.samples = rhi::SampleCount::Count4;
        td.usage = rhi::kTextureUsageColorAttachment;
        td.registerBindless = false;
        auto r = m_impl->rhi->CreateTexture(td);
        if (!r) { m_impl->DestroyTargets(); return std::unexpected(r.error()); }
        m_impl->hdrMsaaTex = *r;
    }

    // 1x Resolved HDR color target (sampled by tonemap pass via bindless)
    {
        rhi::TextureDesc td{};
        td.width = width;
        td.height = height;
        td.format = m_impl->hdrFormat;
        td.samples = rhi::SampleCount::Count1;
        td.usage = rhi::kTextureUsageColorAttachment | rhi::kTextureUsageSampled;
        td.registerBindless = true;
        auto r = m_impl->rhi->CreateTexture(td);
        if (!r) { m_impl->DestroyTargets(); return std::unexpected(r.error()); }
        m_impl->hdrResolveTex = *r;
        m_impl->hdrResolveBindless = m_impl->rhi->GetBindlessIndex(*r);
        if (m_impl->hdrResolveBindless == rhi::kInvalidBindlessIndex) {
            m_impl->DestroyTargets();
            return MakeError(ErrorCode::RhiError, "HDR resolve target missing bindless slot");
        }
    }

    // 4x MSAA depth target (sampled directly as Texture2DMS<float> by water.hlsl when supported)
    const bool sampledDepth = m_impl->rhi->SupportsSampledMsaaDepth();
    {
        rhi::TextureDesc td{};
        td.width = width;
        td.height = height;
        td.format = rhi::TextureFormat::D32Float;
        td.samples = rhi::SampleCount::Count4;
        td.usage = rhi::kTextureUsageDepthAttachment | (sampledDepth ? rhi::kTextureUsageSampled : 0u);
        td.registerBindless = false;
        auto r = m_impl->rhi->CreateTexture(td);
        if (!r) { m_impl->DestroyTargets(); return std::unexpected(r.error()); }
        m_impl->depthMsaaTex = *r;
    }

    m_impl->targetWidth = width;
    m_impl->targetHeight = height;
    m_impl->hdrResolveInitialized = false;
    m_impl->hdrRefractInitialized = false;
    m_impl->hdrMsaaInitialized = false;
    m_impl->depthMsaaLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    m_impl->exposureNeedsReset = true;
    if (m_impl->sceneHasWater) {
        if (auto rr = m_impl->EnsureWaterTargets(); !rr) {
            m_impl->DestroyTargets();
            return rr;
        }
    }
    if (sampledDepth) {
        m_impl->rhi->BindGlobalDepthMsaa(m_impl->depthMsaaTex);
    }
    return {};
}

VoidResult WorldRenderer::UploadScene(const scene::WorldScene& scene) {
    if (!m_impl || !m_impl->rhi) {
        return MakeError(ErrorCode::Internal, "WorldRenderer not initialized");
    }

    m_impl->DestroySceneResources();
    m_initialCamera.reset();
    m_stats = {};

    auto failCleanup = [&]() {
        m_impl->rhi->TrimUploadStaging();
        m_impl->DestroySceneResources();
        m_initialCamera.reset();
        m_stats = {};
    };

    // 1. Upload vertex buffer
    if (!scene.vertices.empty()) {
        rhi::BufferDesc vbDesc{};
        vbDesc.sizeBytes = static_cast<uint64_t>(scene.vertices.size()) * sizeof(scene::WorldVertex);
        vbDesc.usage = rhi::kBufferUsageVertex;
        vbDesc.hostVisible = false;
        auto vbRes = m_impl->rhi->CreateBuffer(
            vbDesc,
            std::as_bytes(std::span<const scene::WorldVertex>(scene.vertices)));
        if (!vbRes) { failCleanup(); return std::unexpected(vbRes.error()); }
        m_impl->vertexBuffer = *vbRes;
    }

    // 2. Upload index buffer
    if (!scene.indices.empty()) {
        rhi::BufferDesc ibDesc{};
        ibDesc.sizeBytes = static_cast<uint64_t>(scene.indices.size()) * sizeof(uint32_t);
        ibDesc.usage = rhi::kBufferUsageIndex;
        ibDesc.hostVisible = false;
        auto ibRes = m_impl->rhi->CreateBuffer(
            ibDesc,
            std::as_bytes(std::span<const uint32_t>(scene.indices)));
        if (!ibRes) { failCleanup(); return std::unexpected(ibRes.error()); }
        m_impl->indexBuffer = *ibRes;
        m_impl->indexCount = static_cast<uint32_t>(scene.indices.size());
    }

    // 2b. Upload static prop vertex/index buffers and lighting storage buffer (Set 0, binding 2)
    if (!scene.propVertices.empty()) {
        rhi::BufferDesc pvbDesc{};
        pvbDesc.sizeBytes = static_cast<uint64_t>(scene.propVertices.size()) * sizeof(scene::PropVertex);
        pvbDesc.usage = rhi::kBufferUsageVertex;
        pvbDesc.hostVisible = false;
        auto pvbRes = m_impl->rhi->CreateBuffer(
            pvbDesc,
            std::as_bytes(std::span<const scene::PropVertex>(scene.propVertices)));
        if (!pvbRes) { failCleanup(); return std::unexpected(pvbRes.error()); }
        m_impl->propVertexBuffer = *pvbRes;
    }

    if (!scene.propIndices.empty()) {
        rhi::BufferDesc pibDesc{};
        pibDesc.sizeBytes = static_cast<uint64_t>(scene.propIndices.size()) * sizeof(uint32_t);
        pibDesc.usage = rhi::kBufferUsageIndex;
        pibDesc.hostVisible = false;
        auto pibRes = m_impl->rhi->CreateBuffer(
            pibDesc,
            std::as_bytes(std::span<const uint32_t>(scene.propIndices)));
        if (!pibRes) { failCleanup(); return std::unexpected(pibRes.error()); }
        m_impl->propIndexBuffer = *pibRes;
    }

    // 2c. Upload GPU-skinned prop vertex/index buffers and retain skeleton metadata for Render-thread TRS evaluation
    if (!scene.skinnedVertices.empty()) {
        rhi::BufferDesc svbDesc{};
        svbDesc.sizeBytes = static_cast<uint64_t>(scene.skinnedVertices.size()) * sizeof(scene::SkinnedVertex);
        svbDesc.usage = rhi::kBufferUsageVertex;
        svbDesc.hostVisible = false;
        auto svbRes = m_impl->rhi->CreateBuffer(
            svbDesc,
            std::as_bytes(std::span<const scene::SkinnedVertex>(scene.skinnedVertices)));
        if (!svbRes) { failCleanup(); return std::unexpected(svbRes.error()); }
        m_impl->skinnedVertexBuffer = *svbRes;
    }
    if (!scene.skinnedIndices.empty()) {
        rhi::BufferDesc sibDesc{};
        sibDesc.sizeBytes = static_cast<uint64_t>(scene.skinnedIndices.size()) * sizeof(uint32_t);
        sibDesc.usage = rhi::kBufferUsageIndex;
        sibDesc.hostVisible = false;
        auto sibRes = m_impl->rhi->CreateBuffer(
            sibDesc,
            std::as_bytes(std::span<const uint32_t>(scene.skinnedIndices)));
        if (!sibRes) { failCleanup(); return std::unexpected(sibRes.error()); }
        m_impl->skinnedIndexBuffer = *sibRes;
    }
    m_impl->skeletons = scene.skeletons;

    if (scene.propBatches.empty()) {
        m_impl->rhi->BindGlobalStorageBuffer(m_impl->dummyPropLightBuffer);
    } else {
        std::vector<PropLightingEntryGpu> lightEntries;
        lightEntries.reserve(scene.propBatches.size());
        for (const scene::PropBatch& pb : scene.propBatches) {
            PropLightingEntryGpu entry{};
            for (size_t c = 0; c < 6; ++c) {
                entry.ambientCube[c] = glm::vec4(pb.ambientCube[c], 0.0f);
            }
            lightEntries.push_back(entry);
        }
        rhi::BufferDesc plbDesc{};
        plbDesc.sizeBytes = static_cast<uint64_t>(lightEntries.size()) * sizeof(PropLightingEntryGpu);
        plbDesc.usage = rhi::kBufferUsageStorage;
        plbDesc.hostVisible = false;
        auto plbRes = m_impl->rhi->CreateBuffer(
            plbDesc,
            std::as_bytes(std::span<const PropLightingEntryGpu>(lightEntries)));
        if (!plbRes) { failCleanup(); return std::unexpected(plbRes.error()); }
        m_impl->propLightBuffer = *plbRes;
        m_impl->rhi->BindGlobalStorageBuffer(m_impl->propLightBuffer);
    }

    // 3. Upload HDR RGBA16F lightmap atlas
    if (scene.lightmapAtlas.width > 0 && scene.lightmapAtlas.height > 0 &&
        !scene.lightmapAtlas.rgba16fData.empty()) {
        rhi::TextureDesc lmDesc{};
        lmDesc.width = scene.lightmapAtlas.width;
        lmDesc.height = scene.lightmapAtlas.height;
        lmDesc.mipLevels = 1;
        lmDesc.format = rhi::TextureFormat::Rgba16Float;
        lmDesc.usage = rhi::kTextureUsageSampled | rhi::kTextureUsageTransferDst;
        lmDesc.registerBindless = true;

        rhi::TextureSubresourceUpload up{};
        up.mipLevel = 0;
        up.arrayLayer = 0;
        up.width = lmDesc.width;
        up.height = lmDesc.height;
        up.data = std::as_bytes(std::span<const uint16_t>(scene.lightmapAtlas.rgba16fData));

        auto lmRes = m_impl->rhi->CreateTexture(lmDesc, std::span<const rhi::TextureSubresourceUpload>(&up, 1));
        if (!lmRes) { failCleanup(); return std::unexpected(lmRes.error()); }
        const uint32_t lmIdx = m_impl->rhi->GetBindlessIndex(*lmRes);
        if (lmIdx == rhi::kInvalidBindlessIndex) {
            m_impl->rhi->DestroyTexture(*lmRes);
            failCleanup();
            return MakeError(ErrorCode::RhiError, "Lightmap atlas missing bindless slot");
        }
        m_impl->lightmapTex = *lmRes;
        m_impl->lightmapBindless = lmIdx;
    }

    // 4. Upload all decoded scene textures (2D + cubemaps, preserving full mip chain for frame 0)
    m_impl->sceneTextures.resize(scene.textures.size());
    std::vector<uint32_t> texBindless(scene.textures.size(), m_impl->whiteFallbackBindless);
    uint32_t uploadedCount = 0;
    uint32_t uploadedCubemaps = 0;

    for (size_t i = 0; i < scene.textures.size(); ++i) {
        const scene::SceneTexture& st = scene.textures[i];
        if (!st.decoded || st.texture.slices.empty() || st.texture.pixelData.empty()) {
            continue;
        }

        const rhi::TextureFormat vkFmt = MapGpuFormat(st.texture.gpuFormat, st.isSrgb);
        std::vector<rhi::TextureSubresourceUpload> uploads;
        uint32_t maxMip = 0;
        const bool isCube = st.isCubemap && st.texture.header.IsCubemap();
        const uint32_t maxFace = isCube ? 6u : 1u;

        for (const auto& slice : st.texture.slices) {
            if (slice.frame != 0 || slice.face >= maxFace) continue;
            if (slice.dataSize == 0 || slice.dataOffset + slice.dataSize > st.texture.pixelData.size()) continue;
            rhi::TextureSubresourceUpload u{};
            u.mipLevel = slice.mipLevel;
            u.arrayLayer = slice.face;
            u.width = std::max(1u, slice.width);
            u.height = std::max(1u, slice.height);
            u.data = std::span<const std::byte>(st.texture.pixelData.data() + slice.dataOffset, slice.dataSize);
            uploads.push_back(u);
            maxMip = std::max(maxMip, slice.mipLevel);
        }

        if (uploads.empty()) continue;

        rhi::TextureDesc td{};
        td.width = std::max<uint32_t>(1u, st.texture.header.width);
        td.height = std::max<uint32_t>(1u, st.texture.header.height);
        td.mipLevels = maxMip + 1u;
        td.arrayLayers = maxFace;
        td.isCubemap = isCube;
        td.format = vkFmt;
        td.usage = rhi::kTextureUsageSampled | rhi::kTextureUsageTransferDst;
        td.registerBindless = true;

        auto texRes = m_impl->rhi->CreateTexture(td, uploads);
        if (!texRes) {
            log::Warn("Skipping GPU upload for texture '{}': {}", st.vtfPath, texRes.error().message);
            continue;
        }

        const uint32_t bIdx = m_impl->rhi->GetBindlessIndex(*texRes);
        if (bIdx == rhi::kInvalidBindlessIndex) {
            m_impl->rhi->DestroyTexture(*texRes);
            log::Warn("Skipping texture '{}' due to invalid bindless slot", st.vtfPath);
            continue;
        }
        m_impl->sceneTextures[i] = *texRes;
        texBindless[i] = bIdx;
        if (isCube) {
            uploadedCubemaps += 1u;
        } else {
            uploadedCount += 1u;
        }
    }

    // 5. Build GPU material table (+ full fp32 water material SSBO table)
    m_impl->gpuMaterials.reserve(scene.materials.size());
    m_impl->cpuWaterMaterials.clear();
    for (const scene::SceneMaterial& m : scene.materials) {
        GpuMaterial gm{};
        const bool hasBaseTex =
            m.baseTextureIdx != scene::kInvalidIndex &&
            m.baseTextureIdx < m_impl->sceneTextures.size() &&
            m_impl->sceneTextures[m.baseTextureIdx].IsValid();
        gm.hasBaseTex = hasBaseTex;
        gm.baseTexBindless = hasBaseTex ? texBindless[m.baseTextureIdx] : m_impl->whiteFallbackBindless;
        if (!hasBaseTex && m.shader != formats::ShaderKind::Water) {
            log::Info("Material without baseTexture: '{}' (shader={})",
                      m.vmtPath, formats::ShaderKindName(m.shader));
        }
        if (m.baseTexture2Idx != scene::kInvalidIndex &&
            m.baseTexture2Idx < m_impl->sceneTextures.size() &&
            m_impl->sceneTextures[m.baseTexture2Idx].IsValid()) {
            gm.baseTex2Bindless = texBindless[m.baseTexture2Idx];
            gm.baseFlags |= kMatFlagHasBase2;
        } else {
            gm.baseTex2Bindless = gm.baseTexBindless;
        }

        if (m.bumpTextureIdx != scene::kInvalidIndex &&
            m.bumpTextureIdx < m_impl->sceneTextures.size() &&
            m_impl->sceneTextures[m.bumpTextureIdx].IsValid()) {
            gm.bumpTexBindless = texBindless[m.bumpTextureIdx];
            gm.baseFlags |= kMatFlagHasBump;
            const auto bFmt = scene.textures[m.bumpTextureIdx].texture.gpuFormat;
            // Only Rg8Snorm samples signed [-1, 1]; Bc5 maps to Bc5Unorm ([0, 1]) and must be decoded via * 2 - 1.
            if (bFmt == formats::GpuTextureFormat::Rg8Snorm) {
                gm.baseFlags |= kMatFlagBumpSnorm;
            }
        } else {
            gm.bumpTexBindless = m_impl->whiteFallbackBindless;
        }

        if (m.normalTextureIdx != scene::kInvalidIndex &&
            m.normalTextureIdx < m_impl->sceneTextures.size() &&
            m_impl->sceneTextures[m.normalTextureIdx].IsValid()) {
            gm.normalTexBindless = texBindless[m.normalTextureIdx];
            gm.baseFlags |= kMatFlagHasNormal;
            const auto nFmt = scene.textures[m.normalTextureIdx].texture.gpuFormat;
            if (nFmt == formats::GpuTextureFormat::Rg8Snorm) {
                gm.baseFlags |= kMatFlagNormalSnorm;
            }
        } else {
            gm.normalTexBindless = gm.bumpTexBindless;
        }

        if (m.envMapCubemapIdx != scene::kInvalidIndex &&
            m.envMapCubemapIdx < m_impl->sceneTextures.size() &&
            m_impl->sceneTextures[m.envMapCubemapIdx].IsValid() &&
            scene.textures[m.envMapCubemapIdx].isCubemap) {
            gm.envCubemapBindless = texBindless[m.envMapCubemapIdx];
            gm.baseFlags |= kMatFlagHasEnvMap;
        } else {
            gm.envCubemapBindless = 0u;
        }

        if (m.envMapMaskIdx != scene::kInvalidIndex &&
            m.envMapMaskIdx < m_impl->sceneTextures.size() &&
            m_impl->sceneTextures[m.envMapMaskIdx].IsValid()) {
            gm.envMaskBindless = texBindless[m.envMapMaskIdx];
            gm.baseFlags |= kMatFlagEnvMapMask;
        } else {
            gm.envMaskBindless = 0u;
        }
        if (m.normalMapAlphaEnvMapMask) gm.baseFlags |= kMatFlagNormalAlphaMask;
        if (m.baseAlphaEnvMapMask) gm.baseFlags |= kMatFlagBaseAlphaMask;

        if (m.shader == formats::ShaderKind::UnlitGeneric ||
            m.shader == formats::ShaderKind::UnlitTwoTexture ||
            m.shader == formats::ShaderKind::Sky ||
            m.shader == formats::ShaderKind::Sprite) {
            gm.baseFlags |= kMatFlagUnlit;
        }
        if (m.shader == formats::ShaderKind::UnlitTwoTexture) {
            gm.baseFlags |= kMatFlagUnlitTwoTex;
        }
        if (m.mod2x) {
            gm.baseFlags |= kMatFlagMod2x;
        }
        if (m.additive) {
            gm.baseFlags |= kMatFlagAdditive;
        }
        if (m.alphaTest && m.passKind == scene::RenderPassKind::AlphaTest) {
            gm.baseFlags |= kMatFlagAlphaTest;
        }
        if (m.passKind == scene::RenderPassKind::Translucent) {
            gm.baseFlags |= kMatFlagTranslucent;
        }
        if (m.selfIllum) {
            gm.baseFlags |= kMatFlagSelfIllum;
        }
        if (m.noFog) {
            gm.baseFlags |= kMatFlagNoFog;
        }
        if (m.shader == formats::ShaderKind::Water) {
            gm.isWater = true;
            if (m.isWaterAbove) gm.baseFlags |= kMatFlagWaterAbove;
            if (m.waterFogEnable) gm.baseFlags |= kMatFlagWaterFog;
        }

        gm.tintAndAlpha = glm::vec4(m.color, m.alpha);
        if (!hasBaseTex && m.shader != formats::ShaderKind::Water) {
            // Dynamic render targets (e.g. _rt_Camera / dev_combinemonitor) have no VTF on disk.
            gm.tintAndAlpha = glm::vec4(0.06f, 0.09f, 0.11f, m.alpha);
        }
        gm.alphaTestRef = m.alphaTestReference;
        gm.noCull = m.noCull;
        gm.additive = m.additive;
        gm.passKind = m.passKind;
        gm.packedEnvTintRG = PackHalf2(m.envMapTint.r, m.envMapTint.g);
        gm.packedEnvTintB_Pad = PackHalf2(m.envMapTint.b, 0.0f);
        gm.packedBaseScroll = PackHalf2(m.baseTexScroll.x, m.baseTexScroll.y);
        gm.packedTex2Scroll = PackHalf2(m.tex2Scroll.x, m.tex2Scroll.y);
        if (m.shader == formats::ShaderKind::Water) {
            if (m_impl->cpuWaterMaterials.size() < kMaxWaterMaterials) {
                CpuWaterMaterial cwm{};
                const glm::vec3 linWaterFog = SrgbToLinearColor(m.waterFogColor);
                const glm::vec3 linRefrTint = SrgbToLinearColor(m.waterRefractTint);
                const glm::vec3 linReflTint = SrgbToLinearColor(m.waterReflectTint);
                cwm.staticGpu.fogColorAndStart = glm::vec4(linWaterFog, m.waterFogStart);
                cwm.staticGpu.refractTintAndEnd = glm::vec4(linRefrTint, m.waterFogEnd);
                cwm.staticGpu.reflectTintAndReflAmt = glm::vec4(linReflTint, m.waterReflectAmount);
                cwm.staticGpu.uvOffset0AndOffset1 = glm::vec4(0.0f);
                cwm.staticGpu.bumpTexIndex = gm.bumpTexBindless;
                cwm.staticGpu.normalTexIndex = gm.normalTexBindless;
                cwm.staticGpu.refractAmount = m.waterRefractAmount;
                cwm.staticGpu.flags = gm.baseFlags & (kMatFlagHasBump | kMatFlagBumpSnorm |
                                                      kMatFlagHasNormal | kMatFlagNormalSnorm |
                                                      kMatFlagWaterAbove | kMatFlagWaterFog);
                cwm.scroll1 = glm::dvec2(m.waterScroll1.x, m.waterScroll1.y);
                cwm.scroll2 = glm::dvec2(m.waterScroll2.x, m.waterScroll2.y);
                gm.waterMatIndex = static_cast<uint32_t>(m_impl->cpuWaterMaterials.size());
                m_impl->cpuWaterMaterials.push_back(cwm);
            } else {
                log::Warn("Water material limit ({}) reached; '{}' reuses slot 0", kMaxWaterMaterials, m.vmtPath);
                gm.waterMatIndex = 0u;
            }
        }
        m_impl->gpuMaterials.push_back(gm);
    }

    // 5b. Create and bind global water material storage buffer (Set 0 binding 6)
    if (m_impl->cpuWaterMaterials.empty()) {
        m_impl->rhi->BindGlobalWaterMaterialsBuffer(m_impl->dummyWaterMatBuffer);
    } else {
        m_impl->scratchWaterMatsGpu.resize(m_impl->cpuWaterMaterials.size());
        for (size_t i = 0; i < m_impl->cpuWaterMaterials.size(); ++i) {
            m_impl->scratchWaterMatsGpu[i] = m_impl->cpuWaterMaterials[i].staticGpu;
        }
        rhi::BufferDesc wmDesc{};
        wmDesc.sizeBytes = static_cast<uint64_t>(m_impl->scratchWaterMatsGpu.size()) * sizeof(WaterMaterialGpu);
        wmDesc.usage = rhi::kBufferUsageStorage | rhi::kBufferUsageTransferDst;
        wmDesc.hostVisible = false;
        auto wmRes = m_impl->rhi->CreateBuffer(
            wmDesc,
            std::as_bytes(std::span<const WaterMaterialGpu>(m_impl->scratchWaterMatsGpu)));
        if (!wmRes) { failCleanup(); return std::unexpected(wmRes.error()); }
        m_impl->waterMaterialsBuffer = *wmRes;
        m_impl->rhi->BindGlobalWaterMaterialsBuffer(m_impl->waterMaterialsBuffer);
    }

    // 6. Bind 2D skybox face textures
    m_impl->skyIsHdr = scene.skybox2D.isHdr;
    log::Info("2D Skybox: '{}' (isHdr={})", scene.skybox2D.skyName, scene.skybox2D.isHdr ? "true" : "false");
    for (size_t i = 0; i < 6; ++i) {
        const uint32_t tIdx = scene.skybox2D.faceTextureIndices[i];
        if (tIdx != scene::kInvalidIndex && tIdx < texBindless.size() &&
            m_impl->sceneTextures[tIdx].IsValid()) {
            const auto& st = scene.textures[tIdx];
            m_impl->skyFaceBindless[i] = texBindless[tIdx];
            m_impl->skyFacePresent[i] = true;
            if (!scene.skybox2D.isHdr) {
                m_impl->skyFaceHdrMode[i] = 0u;
            } else if (st.texture.gpuFormat == formats::GpuTextureFormat::Rgba16Float) {
                m_impl->skyFaceHdrMode[i] = 1u;
            } else if (st.texture.gpuFormat == formats::GpuTextureFormat::Rgba8 && !st.isSrgb) {
                m_impl->skyFaceHdrMode[i] = 2u; // Source compressed HDR (BGRA8 RGBM)
            } else {
                m_impl->skyFaceHdrMode[i] = 0u;
            }
            const bool isSideFace = (i != 1 && i != 5);
            m_impl->skyFaceVScale[i] = (isSideFace && st.texture.header.width == st.texture.header.height * 2u)
                                           ? 2.0f
                                           : 1.0f;
            log::Info("  Sky face[{}]: '{}' ({}x{}, fmt={}, hdrMode={}, vScale={:.1f})",
                      i, st.vtfPath,
                      st.texture.header.width,
                      st.texture.header.height,
                      formats::GpuTextureFormatName(st.texture.gpuFormat),
                      m_impl->skyFaceHdrMode[i],
                      m_impl->skyFaceVScale[i]);
        } else {
            m_impl->skyFaceBindless[i] = m_impl->whiteFallbackBindless;
            m_impl->skyFacePresent[i] = false;
            m_impl->skyFaceHdrMode[i] = 0u;
            m_impl->skyFaceVScale[i] = 1.0f;
        }
    }

    // 7. Populate pure EnTT RenderRegistry (zero duplicated batch/prop/sprite/light arrays in cullScene)
    m_impl->cullScene.mapName = scene.mapName;
    m_impl->cullScene.usingHdr = scene.usingHdr;
    m_impl->cullScene.skybox3D = scene.skybox3D;
    m_impl->cullScene.fogController = scene.fogController;
    m_impl->cullScene.sunLight = scene.sunLight;
    m_impl->cullScene.hasWater = scene.hasWater;
    m_impl->cullScene.bspPlanes = scene.bspPlanes;
    m_impl->cullScene.bspNodes = scene.bspNodes;
    m_impl->cullScene.leafClusters = scene.leafClusters;
    m_impl->cullScene.worldHeadNode = scene.worldHeadNode;
    m_impl->cullScene.visibility = scene.visibility;

    m_impl->renderRegistry.clear();
    m_impl->dynamicEntityMap.clear();
    m_impl->dirtyDynamicEntities.clear();
    m_impl->dirtyDynamicEntities.reserve(scene.dynamicEntities.size());
    for (const auto& de : scene.dynamicEntities) {
        if (de.entityId == scene::kInvalidIndex) continue;
        const math::BasisVectors b = math::QAngleToBasis(de.initialAngles);
        glm::mat4 m(1.0f);
        m[0] = glm::vec4(b.forward, 0.0f);
        m[1] = glm::vec4(b.left, 0.0f);
        m[2] = glm::vec4(b.up, 0.0f);
        m[3] = glm::vec4(de.initialOrigin, 1.0f);
        const glm::quat q = glm::normalize(glm::quat_cast(glm::mat3(m)));
        const glm::vec4 qv(q.x, q.y, q.z, q.w);

        const entt::entity stateEnt = m_impl->renderRegistry.create();
        DynamicEntityStateComponent st{};
        st.entityId = de.entityId;
        st.defaultModel = m;
        st.defaultPos = de.initialOrigin;
        st.defaultQuat = qv;
        st.defaultVisible = de.initialVisible;
        st.defaultBodyGroup = de.initialBodyGroup;
        st.activeModel = m;
        st.activePos = de.initialOrigin;
        st.activeQuat = qv;
        st.activeVisible = de.initialVisible;
        st.activeBodyGroup = de.initialBodyGroup;
        st.skeletonIndex = de.skeletonIndex;
        st.defaultSequence = de.initialSequence;
        st.activeBoneOffset = 0u;
        m_impl->renderRegistry.emplace<DynamicEntityStateComponent>(stateEnt, st);
        m_impl->dynamicEntityMap[de.entityId] = stateEnt;
    }

    for (const scene::DrawBatch& b : scene.batches) {
        const entt::entity e = m_impl->renderRegistry.create();
        RenderWorldBatchComponent wb{};
        wb.firstIndex = b.firstIndex;
        wb.indexCount = b.indexCount;
        wb.materialIndex = b.materialIndex;
        wb.passKind = b.passKind;
        wb.isDisplacement = b.isDisplacement;
        wb.isWater = b.isWater;
        wb.isHorizontalWater = b.isHorizontalWater;
        wb.waterPlaneZ = b.waterPlaneZ;
        wb.waterApproxArea = b.waterApproxArea;
        const uint32_t tIdx = b.envMapCubemapIdx;
        if (tIdx != scene::kInvalidIndex && tIdx < m_impl->sceneTextures.size() &&
            m_impl->sceneTextures[tIdx].IsValid() && scene.textures[tIdx].isCubemap) {
            wb.envCubemapBindless = texBindless[tIdx];
        }
        m_impl->renderRegistry.emplace<RenderWorldBatchComponent>(e, wb);
        m_impl->renderRegistry.emplace<CullBoundsComponent>(e, CullBoundsComponent{
            b.boundsMin, b.boundsMax, b.sortCenter, b.cluster, b.is3DSkybox });
        if (b.entityId != scene::kInvalidIndex) {
            const auto it = m_impl->dynamicEntityMap.find(b.entityId);
            if (it != m_impl->dynamicEntityMap.end()) {
                m_impl->renderRegistry.emplace<DynamicEntityLinkComponent>(e, it->second);
            }
        }
    }

    for (uint32_t i = 0; i < static_cast<uint32_t>(scene.propBatches.size()); ++i) {
        const scene::PropBatch& pb = scene.propBatches[i];
        const entt::entity e = m_impl->renderRegistry.create();
        RenderPropBatchComponent pc{};
        pc.firstIndex = pb.firstIndex;
        pc.indexCount = pb.indexCount;
        pc.materialIndex = pb.materialIndex;
        pc.lightEntryIndex = i;
        pc.passKind = pb.passKind;
        pc.useVhv = pb.useVhv;
        pc.isSkinned = pb.isSkinned;
        pc.bodyPartIndex = pb.bodyPartIndex;
        pc.subModelIndex = pb.subModelIndex;
        pc.bodyPartBase = pb.bodyPartBase;
        pc.bodyPartModelCount = pb.bodyPartModelCount;
        m_impl->renderRegistry.emplace<RenderPropBatchComponent>(e, pc);
        m_impl->renderRegistry.emplace<CullBoundsComponent>(e, CullBoundsComponent{
            pb.boundsMin, pb.boundsMax, pb.sortCenter, pb.cluster, pb.is3DSkybox });
        if (pb.entityId != scene::kInvalidIndex) {
            const auto it = m_impl->dynamicEntityMap.find(pb.entityId);
            if (it != m_impl->dynamicEntityMap.end()) {
                m_impl->renderRegistry.emplace<DynamicEntityLinkComponent>(e, it->second);
                m_impl->templatePropBatches[pb.entityId].push_back(e);
            }
        }
    }

    m_impl->spriteEntityMap.clear();
    m_impl->dirtySprites.clear();
    m_impl->dirtySprites.reserve(scene.sprites.size());
    for (const auto& s : scene.sprites) {
        const entt::entity e = m_impl->renderRegistry.create();
        RenderSpriteComponent sc{};
        sc.materialIndex = s.materialIndex;
        sc.baseWidth = s.baseWidth;
        sc.baseHeight = s.baseHeight;
        sc.hdrColorScale = s.hdrColorScale;
        sc.defaultPos = s.origin;
        sc.defaultColor = s.color;
        sc.defaultAlpha = s.alpha;
        sc.defaultScale = s.scale;
        sc.defaultVisible = s.initialVisible;
        sc.defaultRenderMode = s.renderMode;
        sc.activePos = s.origin;
        sc.activeColor = s.color;
        sc.activeAlpha = s.alpha;
        sc.activeScale = s.scale;
        sc.activeVisible = s.initialVisible;
        sc.activeRenderMode = s.renderMode;
        m_impl->renderRegistry.emplace<RenderSpriteComponent>(e, sc);
        m_impl->renderRegistry.emplace<CullBoundsComponent>(e, CullBoundsComponent{
            s.origin, s.origin, s.origin, s.cluster, s.is3DSkybox });
        if (s.entityId != scene::kInvalidIndex) {
            m_impl->spriteEntityMap[s.entityId] = e;
        }
    }

    auto emplaceSceneLight = [&](const scene::SceneLight& sl, bool isStatic) {
        const entt::entity e = m_impl->renderRegistry.create();
        RenderLightComponent rl{};
        rl.startsOn = sl.startsOn;
        rl.isDirectional = (sl.kind == ecs::LightKind::Directional);
        rl.gpu.position = rl.isDirectional ? sl.dir : sl.origin;
        rl.gpu.radius = rl.isDirectional ? 0.0f : sl.radius;
        rl.gpu.color = sl.linearColor * sl.intensity;
        rl.gpu.type = static_cast<uint32_t>(sl.kind);
        rl.gpu.spotDir = sl.dir;
        rl.gpu.flags = sl.flags;
        rl.gpu.constantAttn = sl.constantAttn;
        rl.gpu.linearAttn = sl.linearAttn;
        rl.gpu.quadraticAttn = sl.quadraticAttn;
        rl.gpu.packedSpotDots = PackHalf2(sl.stopDot, sl.stopDot2);
        m_impl->renderRegistry.emplace<RenderLightComponent>(e, rl);
        if (isStatic) {
            m_impl->renderRegistry.emplace<StaticLightTag>(e);
        } else {
            m_impl->renderRegistry.emplace<DynamicLightTag>(e);
        }
    };
    for (const auto& sl : scene.staticLights) emplaceSceneLight(sl, true);
    for (const auto& dl : scene.dynamicLights) emplaceSceneLight(dl, false);

    m_impl->skyIsComplete = true;
    for (bool present : m_impl->skyFacePresent) {
        if (!present) {
            m_impl->skyIsComplete = false;
            break;
        }
    }
    m_impl->sceneHasWater = scene.hasWater;
    if (m_impl->sceneHasWater) {
        if (auto rr = m_impl->EnsureWaterTargets(); !rr) {
            failCleanup();
            return rr;
        }
    }
    m_impl->exposureNeedsReset = true;
    m_impl->hasScene = true;
    m_initialCamera = scene.initialCamera;

    m_impl->rhi->TrimUploadStaging();
    m_stats.totalBatches = static_cast<uint32_t>(scene.batches.size() + scene.propBatches.size());
    m_stats.uploadedTextures = uploadedCount;
    m_stats.uploadedCubemaps = uploadedCubemaps;
    log::Info("Uploaded scene '{}' to GPU: {} textures, {} cubemaps, {} sprites, {} water batches, {} materials, {} world batches, {} prop batches ({} vhv, {} bumped faces), lightmap={}x{}",
              scene.mapName, uploadedCount, uploadedCubemaps, scene.sprites.size(), scene.waterBatchCount,
              m_impl->gpuMaterials.size(), scene.batches.size(), scene.propBatches.size(),
              scene.staticPropVhvCount, scene.bumpedLightmapFaceCount,
              scene.lightmapAtlas.width, scene.lightmapAtlas.height);
    return {};
}

void WorldRenderer::UnloadScene() {
    if (!m_impl) return;
    m_impl->DestroySceneResources();
    m_initialCamera.reset();
    m_stats = {};
}

VoidResult WorldRenderer::RecordFrame(
    VkCommandBuffer cmd,
    const RenderTargetView& target,
    const CameraParams& camera,
    float exposure,
    std::span<const DynamicDrawTransform> dynamicTransforms,
    const FrameGpuQuery* gpuQuery,
    const AtmosphereParams* atmosphere) {

    const auto tRecStart = std::chrono::steady_clock::now();

    if (!m_impl || !m_impl->rhi || !m_impl->tonemapPipe.IsValid()) {
        return MakeError(ErrorCode::Internal, "WorldRenderer is not initialized");
    }
    if (cmd == VK_NULL_HANDLE || target.image == VK_NULL_HANDLE || target.view == VK_NULL_HANDLE ||
        target.width == 0 || target.height == 0) {
        return MakeError(ErrorCode::InvalidFormat, "RecordFrame received an invalid command buffer or target");
    }
    if (target.width != m_impl->targetWidth || target.height != m_impl->targetHeight) {
        return MakeError(ErrorCode::Internal,
                         "Target size ({}x{}) does not match renderer targets ({}x{}); call ResizeTargets() before BeginFrame()",
                         target.width, target.height, m_impl->targetWidth, m_impl->targetHeight);
    }

    auto* rhi = m_impl->rhi;
    const auto hdrMsaa = rhi->GetVkTexture(m_impl->hdrMsaaTex);
    const auto hdrResolve = rhi->GetVkTexture(m_impl->hdrResolveTex);
    const auto depthMsaa = rhi->GetVkTexture(m_impl->depthMsaaTex);
    if (hdrMsaa.image == VK_NULL_HANDLE || hdrResolve.image == VK_NULL_HANDLE || depthMsaa.image == VK_NULL_HANDLE) {
        return MakeError(ErrorCode::Internal, "Renderer offscreen targets are not allocated");
    }

    const float aspect = static_cast<float>(target.width) / static_cast<float>(target.height);
    const math::BasisVectors basis = math::QAngleToBasis(camera.angles);
    const glm::mat4 worldView = glm::lookAtRH(camera.origin, camera.origin + basis.forward, basis.up);
    const glm::mat4 worldProj = math::MakePerspectiveVulkanZO(camera.fov43, aspect, camera.zNear, camera.zFar);
    const glm::mat4 worldViewProj = worldProj * worldView;

    // Rotation-only matrix for 2D skybox
    const glm::mat4 sky2DView = glm::lookAtRH(glm::vec3(0.0f), basis.forward, basis.up);
    const glm::mat4 sky2DProj = math::MakePerspectiveVulkanZO(camera.fov43, aspect, 0.1f, 10.0f);
    const glm::mat4 sky2DViewProj = sky2DProj * sky2DView;

    // Optional 3D skybox matrix (scaled by sky_camera.scale)
    glm::mat4 sky3DView(1.0f);
    glm::mat4 sky3DProj(1.0f);
    glm::mat4 sky3DViewProj(1.0f);
    glm::vec3 skyCamPos(0.0f);
    float skyScale = 16.0f;
    scene::FrustumPlanes sky3DFrustum{};
    const scene::FrustumPlanes* sky3DFrustumPtr = nullptr;
    if (m_impl->hasScene && m_impl->cullScene.skybox3D.has_value()) {
        const auto& sky3D = *m_impl->cullScene.skybox3D;
        skyScale = (sky3D.scale > 1e-3f) ? sky3D.scale : 16.0f;
        skyCamPos = sky3D.origin + (camera.origin / skyScale);
        sky3DView = glm::lookAtRH(skyCamPos, skyCamPos + basis.forward, basis.up);
        sky3DProj = math::MakePerspectiveVulkanZO(camera.fov43, aspect, 1.0f, 16384.0f);
        sky3DViewProj = sky3DProj * sky3DView;
        sky3DFrustum = scene::FrustumPlanes::FromViewProjVulkanZO(sky3DViewProj);
        sky3DFrustumPtr = &sky3DFrustum;
    }

    const scene::FrustumPlanes worldFrustum = scene::FrustumPlanes::FromViewProjVulkanZO(worldViewProj);
    auto& vis = m_impl->scratchVis;
    vis.sky3DOpaque.clear();
    vis.sky3DAlphaTest.clear();
    vis.sky3DTranslucent.clear();
    vis.worldOpaque.clear();
    vis.worldAlphaTest.clear();
    vis.worldTranslucent.clear();
    auto& sky3DWater = m_impl->scratchSky3DWater;
    auto& worldWater = m_impl->scratchWorldWater;
    auto& sky3DSprites = m_impl->scratchSky3DSprites;
    auto& worldSprites = m_impl->scratchWorldSprites;
    auto& sky3DPropOpaque = m_impl->scratchSky3DPropOpaque;
    auto& sky3DPropAlphaTest = m_impl->scratchSky3DPropAlphaTest;
    auto& sky3DPropTranslucent = m_impl->scratchSky3DPropTranslucent;
    auto& worldPropOpaque = m_impl->scratchWorldPropOpaque;
    auto& worldPropAlphaTest = m_impl->scratchWorldPropAlphaTest;
    auto& worldPropTranslucent = m_impl->scratchWorldPropTranslucent;
    sky3DWater.clear();
    worldWater.clear();
    sky3DSprites.clear();
    worldSprites.clear();
    sky3DPropOpaque.clear();
    sky3DPropAlphaTest.clear();
    sky3DPropTranslucent.clear();
    worldPropOpaque.clear();
    worldPropAlphaTest.clear();
    worldPropTranslucent.clear();

    if (m_impl->hasScene) {
        const auto& cs = m_impl->cullScene;
        const int32_t camCluster = camera.debugNoPvs ? -1 : cs.FindClusterForPoint(camera.origin);
        const bool usePvs = !camera.debugNoPvs && camCluster >= 0 && !cs.visibility.IsEmpty();

        // Collect static world batches via pure EnTT RenderRegistry (zero heap allocations per frame).
        auto staticWorldView = m_impl->renderRegistry.view<const RenderWorldBatchComponent, const CullBoundsComponent>(
            entt::exclude<DynamicEntityLinkComponent>);
        for (auto [ent, b, cb] : staticWorldView.each()) {
            if (b.indexCount == 0) continue;
            if (cb.is3DSkybox) {
                if (!cs.skybox3D.has_value() || camera.debugNoSky3D) continue;
                if (sky3DFrustumPtr && !sky3DFrustumPtr->IntersectsAabb(cb.boundsMin, cb.boundsMax)) continue;
                if (b.isWater) sky3DWater.push_back(ent);
                else if (b.passKind == scene::RenderPassKind::Opaque) vis.sky3DOpaque.push_back(ent);
                else if (b.passKind == scene::RenderPassKind::AlphaTest) vis.sky3DAlphaTest.push_back(ent);
                else vis.sky3DTranslucent.push_back(ent);
                continue;
            }
            if (usePvs && cb.cluster >= 0 && !cs.visibility.IsClusterVisible(camCluster, cb.cluster)) continue;
            if (!worldFrustum.IntersectsAabb(cb.boundsMin, cb.boundsMax)) continue;
            if (b.isWater) worldWater.push_back(ent);
            else if (b.passKind == scene::RenderPassKind::Opaque) vis.worldOpaque.push_back(ent);
            else if (b.passKind == scene::RenderPassKind::AlphaTest) vis.worldAlphaTest.push_back(ent);
            else vis.worldTranslucent.push_back(ent);
        }

        // Restore only previously modified dynamic entity components, then apply current SimWorld snapshot.
        for (entt::entity stateEnt : m_impl->dirtyDynamicEntities) {
            auto& st = m_impl->renderRegistry.get<DynamicEntityStateComponent>(stateEnt);
            st.activeModel = st.defaultModel;
            st.activePos = st.defaultPos;
            st.activeQuat = st.defaultQuat;
            st.activeVisible = st.defaultVisible;
            st.activeBodyGroup = st.defaultBodyGroup;
            st.dirty = false;
        }
        m_impl->dirtyDynamicEntities.clear();
        for (const auto& dt : dynamicTransforms) {
            auto it = m_impl->dynamicEntityMap.find(dt.entityId);
            if (it == m_impl->dynamicEntityMap.end()) {
                // On-demand runtime NPC clone instantiation (M10 npc_template_maker):
                // reuses template's GPU skinned mesh batches & skeleton with zero extra VRAM.
                if (dt.visible && dt.templateEntityId != scene::kInvalidIndex) {
                    const auto tplStateIt = m_impl->dynamicEntityMap.find(dt.templateEntityId);
                    const auto tplBatchIt = m_impl->templatePropBatches.find(dt.templateEntityId);
                    if (tplStateIt != m_impl->dynamicEntityMap.end() && tplBatchIt != m_impl->templatePropBatches.end()) {
                        const DynamicEntityStateComponent tplSt =
                            m_impl->renderRegistry.get<DynamicEntityStateComponent>(tplStateIt->second);
                        const entt::entity cloneState = m_impl->renderRegistry.create();
                        DynamicEntityStateComponent cst = tplSt;
                        cst.entityId = dt.entityId;
                        cst.defaultVisible = false;
                        cst.activeVisible = false;
                        cst.dirty = false;
                        m_impl->renderRegistry.emplace<DynamicEntityStateComponent>(cloneState, cst);
                        it = m_impl->dynamicEntityMap.emplace(dt.entityId, cloneState).first;

                        auto& cloneVec = m_impl->dynamicCloneBatches[dt.entityId];
                        cloneVec.reserve(tplBatchIt->second.size());
                        for (entt::entity srcBatchEnt : tplBatchIt->second) {
                            if (!m_impl->renderRegistry.valid(srcBatchEnt)) continue;
                            const auto srcPc = m_impl->renderRegistry.get<RenderPropBatchComponent>(srcBatchEnt);
                            const auto srcCb = m_impl->renderRegistry.get<CullBoundsComponent>(srcBatchEnt);
                            const entt::entity cloneBatch = m_impl->renderRegistry.create();
                            m_impl->renderRegistry.emplace<RenderPropBatchComponent>(cloneBatch, srcPc);
                            m_impl->renderRegistry.emplace<CullBoundsComponent>(cloneBatch, srcCb);
                            m_impl->renderRegistry.emplace<DynamicEntityLinkComponent>(cloneBatch, cloneState);
                            cloneVec.push_back(cloneBatch);
                        }
                    }
                }
            }
            if (it == m_impl->dynamicEntityMap.end()) continue;
            const entt::entity stateEnt = it->second;
            auto& st = m_impl->renderRegistry.get<DynamicEntityStateComponent>(stateEnt);
            st.activeModel = dt.modelMatrix;
            st.activeVisible = dt.visible;
            st.activeBodyGroup = dt.bodyGroup;
            if (dt.visible) {
                const glm::quat q = glm::quat_cast(glm::mat3(dt.modelMatrix));
                const float qLen2 = glm::dot(q, q);
                const glm::quat qNorm = (qLen2 > 1e-12f) ? (q * (1.0f / std::sqrt(qLen2))) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
                st.activePos = glm::vec3(dt.modelMatrix[3]);
                st.activeQuat = glm::vec4(qNorm.x, qNorm.y, qNorm.z, qNorm.w);
            }
            if (!st.dirty) {
                st.dirty = true;
                m_impl->dirtyDynamicEntities.push_back(stateEnt);
            }
        }

        // Reclaim despawned runtime NPC clones so RenderRegistry stays bounded over 24h+ soaks.
        if (!m_impl->dynamicCloneBatches.empty()) {
            for (auto clIt = m_impl->dynamicCloneBatches.begin(); clIt != m_impl->dynamicCloneBatches.end(); ) {
                const uint32_t cloneId = clIt->first;
                const auto stIt = m_impl->dynamicEntityMap.find(cloneId);
                bool keep = false;
                if (stIt != m_impl->dynamicEntityMap.end() && m_impl->renderRegistry.valid(stIt->second)) {
                    const auto& st = m_impl->renderRegistry.get<DynamicEntityStateComponent>(stIt->second);
                    keep = st.dirty && st.activeVisible;
                }
                if (keep) {
                    ++clIt;
                } else {
                    for (entt::entity bEnt : clIt->second) {
                        if (m_impl->renderRegistry.valid(bEnt)) {
                            m_impl->renderRegistry.destroy(bEnt);
                        }
                    }
                    if (stIt != m_impl->dynamicEntityMap.end()) {
                        const entt::entity stEnt = stIt->second;
                        m_impl->dirtyDynamicEntities.erase(
                            std::remove(m_impl->dirtyDynamicEntities.begin(), m_impl->dirtyDynamicEntities.end(), stEnt),
                            m_impl->dirtyDynamicEntities.end());
                        if (m_impl->renderRegistry.valid(stEnt)) {
                            m_impl->renderRegistry.destroy(stEnt);
                        }
                        m_impl->dynamicEntityMap.erase(stIt);
                    }
                    clIt = m_impl->dynamicCloneBatches.erase(clIt);
                }
            }
        }

        // Collect visible dynamic brush entity batches via pure EnTT RenderRegistry (world-space AABB culling)
        auto dynWorldView = m_impl->renderRegistry.view<
            const RenderWorldBatchComponent, const CullBoundsComponent, const DynamicEntityLinkComponent>();
        for (auto [ent, b, cb, link] : dynWorldView.each()) {
            if (b.indexCount == 0 || link.stateEntity == entt::null) continue;
            const auto& st = m_impl->renderRegistry.get<DynamicEntityStateComponent>(link.stateEntity);
            if (!st.activeVisible) continue;
            glm::vec3 wMin{}, wMax{};
            TransformAabb(st.activeModel, cb.boundsMin, cb.boundsMax, wMin, wMax);
            if (cb.is3DSkybox) {
                if (camera.debugNoSky3D) continue;
                if (sky3DFrustumPtr && !sky3DFrustumPtr->IntersectsAabb(wMin, wMax)) continue;
                if (b.isWater) sky3DWater.push_back(ent);
                else if (b.passKind == scene::RenderPassKind::Opaque) vis.sky3DOpaque.push_back(ent);
                else if (b.passKind == scene::RenderPassKind::AlphaTest) vis.sky3DAlphaTest.push_back(ent);
                else vis.sky3DTranslucent.push_back(ent);
            } else {
                if (!worldFrustum.IntersectsAabb(wMin, wMax)) continue;
                if (b.isWater) worldWater.push_back(ent);
                else if (b.passKind == scene::RenderPassKind::Opaque) vis.worldOpaque.push_back(ent);
                else if (b.passKind == scene::RenderPassKind::AlphaTest) vis.worldAlphaTest.push_back(ent);
                else vis.worldTranslucent.push_back(ent);
            }
        }

        // Collect visible static and dynamic prop batches via pure EnTT RenderRegistry (PVS + frustum + SetBodyGroup)
        auto propView = m_impl->renderRegistry.view<const RenderPropBatchComponent, const CullBoundsComponent>();
        for (auto [ent, pb, cb] : propView.each()) {
            if (pb.indexCount == 0) continue;
            glm::vec3 bMin = cb.boundsMin;
            glm::vec3 bMax = cb.boundsMax;
            const auto* link = m_impl->renderRegistry.try_get<DynamicEntityLinkComponent>(ent);
            const bool isDynamic = (link && link->stateEntity != entt::null);
            if (isDynamic) {
                const auto& st = m_impl->renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity);
                if (!st.activeVisible) continue;
                if (pb.bodyPartIndex != scene::kInvalidIndex && pb.bodyPartModelCount > 1u && pb.bodyPartBase > 0u) {
                    const uint32_t activeSub = (st.activeBodyGroup / pb.bodyPartBase) % pb.bodyPartModelCount;
                    if (activeSub != pb.subModelIndex) continue;
                }
                TransformAabb(st.activeModel, cb.boundsMin, cb.boundsMax, bMin, bMax);
            }
            if (cb.is3DSkybox) {
                if (camera.debugNoSky3D) continue;
                if (sky3DFrustumPtr && !sky3DFrustumPtr->IntersectsAabb(bMin, bMax)) continue;
                if (pb.passKind == scene::RenderPassKind::Opaque) sky3DPropOpaque.push_back(ent);
                else if (pb.passKind == scene::RenderPassKind::AlphaTest) sky3DPropAlphaTest.push_back(ent);
                else sky3DPropTranslucent.push_back(ent);
            } else {
                if (!isDynamic && usePvs && cb.cluster >= 0 && !cs.visibility.IsClusterVisible(camCluster, cb.cluster)) continue;
                if (!worldFrustum.IntersectsAabb(bMin, bMax)) continue;
                if (pb.passKind == scene::RenderPassKind::Opaque) worldPropOpaque.push_back(ent);
                else if (pb.passKind == scene::RenderPassKind::AlphaTest) worldPropAlphaTest.push_back(ent);
                else worldPropTranslucent.push_back(ent);
            }
        }

        // Update dynamic env_sprite states and collect visible sprites via pure EnTT RenderRegistry
        for (entt::entity spEnt : m_impl->dirtySprites) {
            auto& sc = m_impl->renderRegistry.get<RenderSpriteComponent>(spEnt);
            sc.activePos = sc.defaultPos;
            sc.activeColor = sc.defaultColor;
            sc.activeAlpha = sc.defaultAlpha;
            sc.activeScale = sc.defaultScale;
            sc.activeVisible = sc.defaultVisible;
            sc.activeRenderMode = sc.defaultRenderMode;
            sc.dirty = false;
        }
        m_impl->dirtySprites.clear();
        if (atmosphere && !atmosphere->sprites.empty()) {
            for (const auto& ds : atmosphere->sprites) {
                const auto it = m_impl->spriteEntityMap.find(ds.entityId);
                if (it == m_impl->spriteEntityMap.end()) continue;
                auto& sc = m_impl->renderRegistry.get<RenderSpriteComponent>(it->second);
                sc.activePos = ds.worldPos;
                sc.activeColor = ds.color;
                sc.activeAlpha = ds.alpha;
                sc.activeScale = ds.scale;
                sc.activeVisible = ds.visible;
                sc.activeRenderMode = ds.renderMode;
                if (!sc.dirty) {
                    sc.dirty = true;
                    m_impl->dirtySprites.push_back(it->second);
                }
            }
        }
        auto spriteView = m_impl->renderRegistry.view<const RenderSpriteComponent, const CullBoundsComponent>();
        for (auto [ent, sc, cb] : spriteView.each()) {
            if (!sc.activeVisible || sc.activeAlpha <= 1e-4f || sc.activeScale <= 1e-4f) continue;
            const float rad = 0.5f * std::max(sc.baseWidth, sc.baseHeight) * sc.activeScale;
            const glm::vec3 sMin = sc.activePos - glm::vec3(rad);
            const glm::vec3 sMax = sc.activePos + glm::vec3(rad);
            if (cb.is3DSkybox) {
                if (camera.debugNoSky3D) continue;
                if (sky3DFrustumPtr && !sky3DFrustumPtr->IntersectsAabb(sMin, sMax)) continue;
                sky3DSprites.push_back(ent);
            } else {
                if (usePvs && cb.cluster >= 0 && !cs.visibility.IsClusterVisible(camCluster, cb.cluster)) continue;
                if (!worldFrustum.IntersectsAabb(sMin, sMax)) continue;
                worldSprites.push_back(ent);
            }
        }
    }

    const bool hasSky3DDraws =
        !camera.debugNoSky3D && m_impl->hasScene &&
        (!vis.sky3DOpaque.empty() || !vis.sky3DAlphaTest.empty() || !vis.sky3DTranslucent.empty() ||
         !sky3DWater.empty() || !sky3DSprites.empty() ||
         !sky3DPropOpaque.empty() || !sky3DPropAlphaTest.empty() || !sky3DPropTranslucent.empty());
    const float worldMaxDepth = hasSky3DDraws ? 0.899f : 1.0f;

    const auto hdrRefract = m_impl->hdrRefractTex.IsValid()
                                ? rhi->GetVkTexture(m_impl->hdrRefractTex)
                                : rhi::vk::VkTextureInfo{};
    const auto reflColor = m_impl->reflColorTex.IsValid()
                               ? rhi->GetVkTexture(m_impl->reflColorTex)
                               : rhi::vk::VkTextureInfo{};
    const auto reflDepth = m_impl->reflDepthTex.IsValid()
                               ? rhi->GetVkTexture(m_impl->reflDepthTex)
                               : rhi::vk::VkTextureInfo{};
    const bool hasWaterDraws =
        m_impl->hasScene && hdrRefract.image != VK_NULL_HANDLE &&
        (!worldWater.empty() || !sky3DWater.empty());

    // Phase 2: Pick single dominant horizontal above-water plane for half-res planar reflection.
    bool hasPlanarRefl = false;
    float dominantPlaneZ = 0.0f;
    float bestWaterArea = 1.0f;
    if (hasWaterDraws && reflColor.image != VK_NULL_HANDLE && reflDepth.image != VK_NULL_HANDLE &&
        m_impl->vkReflWorldCullBackPipe != VK_NULL_HANDLE && m_impl->vkReflWorldNoCullPipe != VK_NULL_HANDLE &&
        m_impl->vkReflPropCullBackPipe != VK_NULL_HANDLE && m_impl->vkReflPropNoCullPipe != VK_NULL_HANDLE &&
        m_impl->vkReflSkyboxPipe != VK_NULL_HANDLE) {
        for (entt::entity e : worldWater) {
            const auto& b = m_impl->renderRegistry.get<RenderWorldBatchComponent>(e);
            if (!b.isHorizontalWater || b.waterApproxArea <= bestWaterArea) continue;
            float planeZ = b.waterPlaneZ;
            if (const auto* link = m_impl->renderRegistry.try_get<DynamicEntityLinkComponent>(e);
                link && link->stateEntity != entt::null) {
                planeZ += m_impl->renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity).activePos.z;
            }
            if (planeZ < camera.origin.z - 1.0f) {
                bestWaterArea = b.waterApproxArea;
                dominantPlaneZ = planeZ;
                hasPlanarRefl = true;
            }
        }
    }

    // Build exact mirrored view-projection matrices (worldView * reflectZ keeps screen X/Y aligned on z=planeZ)
    glm::mat4 reflViewProj(1.0f);
    glm::mat4 reflSky2DViewProj(1.0f);
    glm::mat4 reflSky3DViewProj(1.0f);
    auto& reflWorldOpaque = m_impl->scratchReflWorldOpaque;
    auto& reflWorldAlphaTest = m_impl->scratchReflWorldAlphaTest;
    auto& reflPropOpaque = m_impl->scratchReflPropOpaque;
    auto& reflPropAlphaTest = m_impl->scratchReflPropAlphaTest;
    auto& reflSky3DOpaque = m_impl->scratchReflSky3DOpaque;
    auto& reflSky3DAlphaTest = m_impl->scratchReflSky3DAlphaTest;
    auto& reflSky3DPropOpaque = m_impl->scratchReflSky3DPropOpaque;
    auto& reflSky3DPropAlphaTest = m_impl->scratchReflSky3DPropAlphaTest;
    reflWorldOpaque.clear();
    reflWorldAlphaTest.clear();
    reflPropOpaque.clear();
    reflPropAlphaTest.clear();
    reflSky3DOpaque.clear();
    reflSky3DAlphaTest.clear();
    reflSky3DPropOpaque.clear();
    reflSky3DPropAlphaTest.clear();

    glm::vec3 reflCamPos(camera.origin);
    float reflSkyPlaneZ = 0.0f;
    bool hasReflSkyPlane = false;
    if (hasPlanarRefl) {
        reflCamPos = glm::vec3(camera.origin.x, camera.origin.y, 2.0f * dominantPlaneZ - camera.origin.z);
        const glm::mat4 reflMat = MakeReflectZMatrix(dominantPlaneZ);
        reflViewProj = worldProj * (worldView * reflMat);
        reflSky2DViewProj = sky2DProj * (sky2DView * MakeReflectZMatrix(0.0f));
        const scene::FrustumPlanes reflFrustum = scene::FrustumPlanes::FromViewProjVulkanZO(reflViewProj);

        const auto& cs = m_impl->cullScene;
        // PVS-cull from the reflected camera cluster when inside valid BSP leaves; fall back to frustum if outside.
        const int32_t reflCluster = camera.debugNoPvs ? -1 : cs.FindClusterForPoint(reflCamPos);
        const bool useReflPvs = !camera.debugNoPvs && reflCluster >= 0 && !cs.visibility.IsEmpty();

        const bool hasSky3D = cs.skybox3D.has_value() && !camera.debugNoSky3D;
        scene::FrustumPlanes reflSky3DFrustum{};
        if (hasSky3D) {
            reflSkyPlaneZ = cs.skybox3D->origin.z + (dominantPlaneZ / skyScale);
            hasReflSkyPlane = true;
            reflSky3DViewProj = sky3DProj * (sky3DView * MakeReflectZMatrix(reflSkyPlaneZ));
            reflSky3DFrustum = scene::FrustumPlanes::FromViewProjVulkanZO(reflSky3DViewProj);
        }

        // Cull world batches for reflection pass via pure EnTT RenderRegistry (PVS + frustum + above dominantPlaneZ)
        auto reflWorldView = m_impl->renderRegistry.view<const RenderWorldBatchComponent, const CullBoundsComponent>();
        for (auto [ent, b, cb] : reflWorldView.each()) {
            if (b.indexCount == 0 || b.isWater || b.passKind == scene::RenderPassKind::Translucent) continue;
            glm::vec3 bMin = cb.boundsMin;
            glm::vec3 bMax = cb.boundsMax;
            const auto* link = m_impl->renderRegistry.try_get<DynamicEntityLinkComponent>(ent);
            const bool isDynamic = (link && link->stateEntity != entt::null);
            if (isDynamic) {
                const auto& st = m_impl->renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity);
                if (!st.activeVisible) continue;
                TransformAabb(st.activeModel, cb.boundsMin, cb.boundsMax, bMin, bMax);
            }
            if (cb.is3DSkybox) {
                if (!hasSky3D || !reflSky3DFrustum.IntersectsAabb(bMin, bMax)) continue;
                if (bMax.z < reflSkyPlaneZ - 2.0f) continue;
                if (b.passKind == scene::RenderPassKind::Opaque) reflSky3DOpaque.push_back(ent);
                else reflSky3DAlphaTest.push_back(ent);
            } else {
                if (bMax.z < dominantPlaneZ - 2.0f) continue;
                if (!isDynamic && useReflPvs && cb.cluster >= 0 && !cs.visibility.IsClusterVisible(reflCluster, cb.cluster)) continue;
                if (!reflFrustum.IntersectsAabb(bMin, bMax)) continue;
                if (b.passKind == scene::RenderPassKind::Opaque) reflWorldOpaque.push_back(ent);
                else reflWorldAlphaTest.push_back(ent);
            }
        }
        auto reflPropView = m_impl->renderRegistry.view<const RenderPropBatchComponent, const CullBoundsComponent>();
        for (auto [ent, pb, cb] : reflPropView.each()) {
            if (pb.indexCount == 0 || pb.passKind == scene::RenderPassKind::Translucent) continue;
            glm::vec3 bMin = cb.boundsMin;
            glm::vec3 bMax = cb.boundsMax;
            const auto* link = m_impl->renderRegistry.try_get<DynamicEntityLinkComponent>(ent);
            const bool isDynamic = (link && link->stateEntity != entt::null);
            if (isDynamic) {
                const auto& st = m_impl->renderRegistry.get<DynamicEntityStateComponent>(link->stateEntity);
                if (!st.activeVisible) continue;
                if (pb.bodyPartIndex != scene::kInvalidIndex && pb.bodyPartModelCount > 1u && pb.bodyPartBase > 0u) {
                    const uint32_t activeSub = (st.activeBodyGroup / pb.bodyPartBase) % pb.bodyPartModelCount;
                    if (activeSub != pb.subModelIndex) continue;
                }
                TransformAabb(st.activeModel, cb.boundsMin, cb.boundsMax, bMin, bMax);
            }
            if (cb.is3DSkybox) {
                if (!hasSky3D || !reflSky3DFrustum.IntersectsAabb(bMin, bMax)) continue;
                if (bMax.z < reflSkyPlaneZ - 2.0f) continue;
                if (pb.passKind == scene::RenderPassKind::Opaque) reflSky3DPropOpaque.push_back(ent);
                else reflSky3DPropAlphaTest.push_back(ent);
            } else {
                if (bMax.z < dominantPlaneZ - 2.0f) continue;
                if (!isDynamic && useReflPvs && cb.cluster >= 0 && !cs.visibility.IsClusterVisible(reflCluster, cb.cluster)) continue;
                if (!reflFrustum.IntersectsAabb(bMin, bMax)) continue;
                if (pb.passKind == scene::RenderPassKind::Opaque) reflPropOpaque.push_back(ent);
                else reflPropAlphaTest.push_back(ent);
            }
        }
    }

    // Assemble GPU clustered light buffer:
    //   [0 .. nonBakedCount)             = dynamic non-baked point/spot lights (never truncated by >1024 baked lights)
    //   [nonBakedCount .. dirOffset)     = baked static point/spot lights (skipped immediately by world/water shaders)
    //   [dirOffset .. dirOffset+dirCnt)  = directional lights (evaluated globally)
    auto& gpuLights = m_impl->scratchGpuLights;
    auto& dirLights = m_impl->scratchDirLights;
    gpuLights.clear();
    dirLights.clear();
    uint32_t nonBakedPointSpotCount = 0u;
    if (m_impl->hasScene) {
        auto pushLight = [&](const glm::vec3& pos, const glm::vec3& dir, const glm::vec3& linearColor,
                             float intensity, float radius, uint8_t kind, uint32_t flags,
                             float cAttn, float lAttn, float qAttn, float stopDot, float stopDot2,
                             bool countNonBaked) {
            if ((flags & ecs::kLightFlagEnabled) == 0u || intensity <= 1e-5f) return;
            GpuLightDataGpu gl{};
            gl.position = (kind == kLightTypeDirectional) ? dir : pos;
            gl.radius = (kind == kLightTypeDirectional) ? 0.0f : radius;
            gl.color = linearColor * intensity;
            gl.type = static_cast<uint32_t>(kind);
            gl.spotDir = dir;
            gl.flags = flags;
            gl.constantAttn = cAttn;
            gl.linearAttn = lAttn;
            gl.quadraticAttn = qAttn;
            gl.packedSpotDots = PackHalf2(stopDot, stopDot2);
            if (kind == kLightTypeDirectional) {
                if (dirLights.size() < kMaxDirectionalLights) {
                    dirLights.push_back(gl);
                }
            } else if (gpuLights.size() < kMaxGpuLights) {
                gpuLights.push_back(gl);
                if (countNonBaked) {
                    nonBakedPointSpotCount += 1u;
                }
            }
        };

        if (atmosphere && atmosphere->hasLightsOverride) {
            for (const auto& dl : atmosphere->lights) {
                const bool isNonBaked = (dl.flags & ecs::kLightFlagBakedInLightmap) == 0u;
                pushLight(dl.position, dl.direction, dl.linearColor, dl.intensity, dl.radius,
                          dl.kind, dl.flags,
                          dl.constantAttn, dl.linearAttn, dl.quadraticAttn, dl.stopDot, dl.stopDot2, isNonBaked);
            }
        } else {
            auto dynLightView = m_impl->renderRegistry.view<const RenderLightComponent, const DynamicLightTag>();
            for (auto [ent, rl] : dynLightView.each()) {
                if (!rl.startsOn || (rl.gpu.flags & ecs::kLightFlagEnabled) == 0u) continue;
                if (rl.isDirectional) {
                    if (dirLights.size() < kMaxDirectionalLights) dirLights.push_back(rl.gpu);
                } else if (gpuLights.size() < kMaxGpuLights) {
                    gpuLights.push_back(rl.gpu);
                    if ((rl.gpu.flags & ecs::kLightFlagBakedInLightmap) == 0u) {
                        nonBakedPointSpotCount += 1u;
                    }
                }
            }
        }
        auto staticLightView = m_impl->renderRegistry.view<const RenderLightComponent, const StaticLightTag>();
        for (auto [ent, rl] : staticLightView.each()) {
            if (!rl.startsOn || (rl.gpu.flags & ecs::kLightFlagEnabled) == 0u) continue;
            if (rl.isDirectional) {
                if (dirLights.size() < kMaxDirectionalLights) dirLights.push_back(rl.gpu);
            } else if (gpuLights.size() < kMaxGpuLights) {
                gpuLights.push_back(rl.gpu);
            }
        }
    }
    const uint32_t maxNonDir = kMaxGpuLights - static_cast<uint32_t>(dirLights.size());
    if (gpuLights.size() > maxNonDir) {
        gpuLights.resize(maxNonDir);
        nonBakedPointSpotCount = std::min(nonBakedPointSpotCount, maxNonDir);
    }
    const uint32_t dirLightOffset = static_cast<uint32_t>(gpuLights.size());
    const uint32_t dirLightCount = static_cast<uint32_t>(dirLights.size());
    for (const auto& dl : dirLights) {
        gpuLights.push_back(dl);
    }
    const uint32_t totalGpuLights = static_cast<uint32_t>(gpuLights.size());
    const bool debugClusters = atmosphere && atmosphere->debugClusters;

    const float clusterZNear = std::max(camera.zNear, 1e-3f);
    const float clusterZFar = std::max(camera.zFar, clusterZNear + 1.0f);
    const float clusterZScale = static_cast<float>(kClusterZ) / std::log(clusterZFar / clusterZNear);
    const float clusterZBias = -clusterZScale * std::log(clusterZNear);

    // Build and upload per-frame FrameGlobals uniform buffer (fog, sky fog, time, camera, viewport, planar refl, sun, clip, cluster)
    FrameGlobalsGpu fg{};
    const float frameTime = atmosphere ? atmosphere->timeSeconds : 0.0f;
    const float frameDt = atmosphere ? atmosphere->deltaTimeSeconds : 0.016f;
    fg.camPosAndTime = glm::vec4(camera.origin, frameTime);
    fg.camForwardAndDt = glm::vec4(basis.forward, frameDt);
    fg.viewportAndSkyScale = glm::vec4(static_cast<float>(target.width), static_cast<float>(target.height), skyScale, 0.0f);
    fg.skyCamPosAndFlags = glm::vec4(skyCamPos, 0.0f);

    if (atmosphere && atmosphere->hasFogOverride) {
        const auto& f = atmosphere->fog;
        fg.fogColorAndStart = glm::vec4(SrgbToLinearColor(f.color), f.start);
        fg.fogColor2AndEnd = glm::vec4(SrgbToLinearColor(f.color2), f.end);
        fg.fogDirAndMaxDensity = glm::vec4(f.dir, f.maxDensity);
        fg.fogFlags = glm::vec4(f.enabled ? 1.0f : 0.0f, f.blend ? 1.0f : 0.0f, f.radial ? 1.0f : 0.0f, f.farZ);
    } else if (m_impl->hasScene && m_impl->cullScene.fogController.has_value()) {
        const auto& f = *m_impl->cullScene.fogController;
        fg.fogColorAndStart = glm::vec4(SrgbToLinearColor(f.color), f.start);
        fg.fogColor2AndEnd = glm::vec4(SrgbToLinearColor(f.color2), f.end);
        fg.fogDirAndMaxDensity = glm::vec4(f.dir, f.maxDensity);
        fg.fogFlags = glm::vec4(f.enabled ? 1.0f : 0.0f, f.blend ? 1.0f : 0.0f, f.radial ? 1.0f : 0.0f, f.farZ);
    }
    if (m_impl->hasScene && m_impl->cullScene.skybox3D.has_value()) {
        const auto& s = *m_impl->cullScene.skybox3D;
        fg.skyFogColorAndStart = glm::vec4(SrgbToLinearColor(s.fogColor), s.fogStart);
        fg.skyFogColor2AndEnd = glm::vec4(SrgbToLinearColor(s.fogColor2), s.fogEnd);
        fg.skyFogDirAndMaxDens = glm::vec4(s.fogDir, s.fogMaxDensity);
        fg.skyFogFlags = glm::vec4(s.fogEnabled ? 1.0f : 0.0f, s.fogBlend ? 1.0f : 0.0f, s.fogRadial ? 1.0f : 0.0f, 0.0f);
    }
    const bool useAutoExposure = atmosphere && atmosphere->tonemap.autoExposure && m_impl->hasScene &&
                                 m_impl->vkExposurePipe != VK_NULL_HANDLE;
    if (atmosphere) {
        fg.tonemapParams = glm::vec4(
            atmosphere->tonemap.autoExposureMin,
            atmosphere->tonemap.autoExposureMax,
            atmosphere->tonemap.tonemapRate,
            atmosphere->tonemap.bloomScale);
    }
    fg.planarReflParams = glm::vec4(dominantPlaneZ, hasPlanarRefl ? 1.0f : 0.0f, reflSkyPlaneZ, 0.0f);
    fg.planarReflMeta = glm::uvec4(hasPlanarRefl ? m_impl->reflColorBindless : 0u, 0u, 0u, 0u);
    fg.planarReflViewProj = reflViewProj;
    if (m_impl->hasScene && m_impl->cullScene.sunLight.has_value()) {
        const auto& sun = *m_impl->cullScene.sunLight;
        fg.sunDirAndIntensity = glm::vec4(sun.dirToSun, sun.intensity);
        fg.sunColorAndRoughness = glm::vec4(sun.linearColor, 0.06f);
    }
    fg.clipPlane = glm::vec4(0.0f, 0.0f, 1.0f, -dominantPlaneZ + 1.0f);
    fg.skyClipPlane = hasReflSkyPlane
                          ? glm::vec4(0.0f, 0.0f, 1.0f, -reflSkyPlaneZ + 1.0f)
                          : glm::vec4(0.0f, 0.0f, 1.0f, 1e6f);
    fg.worldZRange = glm::vec4(camera.zNear, camera.zFar, worldMaxDepth, skyScale);
    fg.reflCamPosAndFlags = glm::vec4(reflCamPos, 0.0f);
    fg.clusterDimsAndCounts = glm::uvec4(kClusterX, kClusterY, kClusterZ, debugClusters ? 1u : 0u);
    fg.clusterZParams = glm::vec4(clusterZNear, clusterZFar, clusterZScale, clusterZBias);
    fg.lightCountsAndFlags = glm::uvec4(totalGpuLights, dirLightCount, dirLightOffset, nonBakedPointSpotCount);

    const VkBuffer fgBuf = rhi->GetVkBuffer(m_impl->frameGlobalsBuffer);
    if (fgBuf != VK_NULL_HANDLE) {
        // Cross-frame WAR guard: ensure previous in-flight frame finished reading FrameGlobals before update.
        VkBufferMemoryBarrier2 preB{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        preB.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        preB.srcAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
        preB.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        preB.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        preB.buffer = fgBuf;
        preB.offset = 0;
        preB.size = sizeof(fg);
        VkDependencyInfo preDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        preDep.bufferMemoryBarrierCount = 1;
        preDep.pBufferMemoryBarriers = &preB;
        vkCmdPipelineBarrier2(cmd, &preDep);

        vkCmdUpdateBuffer(cmd, fgBuf, 0, sizeof(fg), &fg);
        VkBufferMemoryBarrier2 b{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        b.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
        b.buffer = fgBuf;
        b.offset = 0;
        b.size = sizeof(fg);
        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Update wrapped double-precision water UV offsets in WaterMaterials SSBO (only when frame has water).
    if (hasWaterDraws && m_impl->waterMaterialsBuffer.IsValid() && !m_impl->cpuWaterMaterials.empty()) {
        const VkBuffer wmBuf = rhi->GetVkBuffer(m_impl->waterMaterialsBuffer);
        if (wmBuf != VK_NULL_HANDLE) {
            const double tSec = static_cast<double>(frameTime);
            m_impl->scratchWaterMatsGpu.resize(m_impl->cpuWaterMaterials.size());
            for (size_t i = 0; i < m_impl->cpuWaterMaterials.size(); ++i) {
                const auto& cwm = m_impl->cpuWaterMaterials[i];
                WaterMaterialGpu g = cwm.staticGpu;
                g.uvOffset0AndOffset1 = glm::vec4(
                    WrapUvOffset(cwm.scroll1.x, tSec),
                    WrapUvOffset(cwm.scroll1.y, tSec),
                    WrapUvOffset(cwm.scroll2.x, tSec),
                    WrapUvOffset(cwm.scroll2.y, tSec));
                m_impl->scratchWaterMatsGpu[i] = g;
            }
            const VkDeviceSize byteSize = static_cast<VkDeviceSize>(m_impl->scratchWaterMatsGpu.size()) * sizeof(WaterMaterialGpu);
            VkBufferMemoryBarrier2 preW{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            preW.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            preW.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            preW.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            preW.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            preW.buffer = wmBuf;
            preW.offset = 0;
            preW.size = byteSize;
            VkDependencyInfo preDepW{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            preDepW.bufferMemoryBarrierCount = 1;
            preDepW.pBufferMemoryBarriers = &preW;
            vkCmdPipelineBarrier2(cmd, &preDepW);

            vkCmdUpdateBuffer(cmd, wmBuf, 0, byteSize, m_impl->scratchWaterMatsGpu.data());

            VkBufferMemoryBarrier2 postW{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            postW.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            postW.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            postW.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            postW.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            postW.buffer = wmBuf;
            postW.offset = 0;
            postW.size = byteSize;
            VkDependencyInfo postDepW{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            postDepW.bufferMemoryBarrierCount = 1;
            postDepW.pBufferMemoryBarriers = &postW;
            vkCmdPipelineBarrier2(cmd, &postDepW);
        }
    }

    uint32_t drawCalls = 0;
    uint32_t pipeBinds = 0;
    uint32_t pushBytes = 0;
    const auto tAfterCull = std::chrono::steady_clock::now();
    if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, gpuQuery->pool, gpuQuery->firstQuery, 7u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 0u);
    }

    const VkDescriptorSet bindlessSet = rhi->BindlessDescriptorSet();
    const VkPipelineLayout layout = rhi->SharedPipelineLayout();

    // Clustered forward compute pass: upload active lights, rebuild AABBs on projection change, cull per frame.
    // Also evaluate & upload GPU skinning bone matrices (M9) before Planar Reflection / Pass A.
    {
        const VkBuffer boneBuf = rhi->GetVkBuffer(m_impl->boneMatricesBuffer);
        if (m_impl->hasScene && !m_impl->skeletons.empty() && boneBuf != VK_NULL_HANDLE) {
            auto& animLookup = m_impl->scratchAnimLookup;
            animLookup.clear();
            if (atmosphere && !atmosphere->anims.empty()) {
                for (const auto& a : atmosphere->anims) {
                    animLookup[a.entityId] = &a;
                }
            }

            auto& allBones = m_impl->scratchBoneMatrices;
            allBones.clear();
            allBones.push_back(scene::SkinMatrix3x4{}); // Slot 0 = safe identity fallback

            auto stView = m_impl->renderRegistry.view<DynamicEntityStateComponent>();
            for (auto [ent, st] : stView.each()) {
                st.activeBoneOffset = UINT32_MAX;
                if (!st.activeVisible || st.skeletonIndex >= m_impl->skeletons.size()) continue;
                const auto& skel = m_impl->skeletons[st.skeletonIndex];
                if (skel.bones.empty()) continue;
                if (allBones.size() + skel.bones.size() > kMaxBoneMatrices) continue;

                scene::AnimEvalParams eval{};
                eval.sequence = st.defaultSequence;
                eval.cycle = 0.0f;
                eval.prevSequence = -1;
                eval.blendWeight = 1.0f;

                if (auto it = animLookup.find(st.entityId); it != animLookup.end() && it->second) {
                    eval = it->second->eval;
                } else if (frameTime > 0.0f) {
                    const float dur = skel.SequenceDuration(eval.sequence);
                    if (dur > 1e-4f) {
                        const bool loop = skel.SequenceIsLooping(eval.sequence);
                        eval.cycle = loop ? std::fmod(frameTime / dur, 1.0f) : std::clamp(frameTime / dur, 0.0f, 1.0f);
                    }
                }

                scene::EvaluateSkeletonSkinMatrices(skel, eval, m_impl->scratchEntitySkinMats, &m_impl->scratchBonePose);
                const uint32_t baseOffset = static_cast<uint32_t>(allBones.size());
                allBones.insert(allBones.end(), m_impl->scratchEntitySkinMats.begin(), m_impl->scratchEntitySkinMats.end());
                st.activeBoneOffset = baseOffset;
            }

            if (allBones.size() > 1u) {
                const VkDeviceSize totalBytes = static_cast<VkDeviceSize>(allBones.size()) * sizeof(scene::SkinMatrix3x4);
                VkBufferMemoryBarrier2 preB{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                preB.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
                preB.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                preB.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                preB.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                preB.buffer = boneBuf;
                preB.offset = 0;
                preB.size = totalBytes;
                VkDependencyInfo preDepB{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                preDepB.bufferMemoryBarrierCount = 1;
                preDepB.pBufferMemoryBarriers = &preB;
                vkCmdPipelineBarrier2(cmd, &preDepB);

                // vkCmdUpdateBuffer supports <= 65536 bytes per call; chunk safely.
                constexpr VkDeviceSize kMaxUpdateChunk = 65536u;
                const auto* rawPtr = reinterpret_cast<const uint8_t*>(allBones.data());
                for (VkDeviceSize off = 0; off < totalBytes; off += kMaxUpdateChunk) {
                    const VkDeviceSize chunk = std::min(kMaxUpdateChunk, totalBytes - off);
                    vkCmdUpdateBuffer(cmd, boneBuf, off, chunk, rawPtr + off);
                }

                VkBufferMemoryBarrier2 postB{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                postB.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                postB.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                postB.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
                postB.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                postB.buffer = boneBuf;
                postB.offset = 0;
                postB.size = totalBytes;
                VkDependencyInfo postDepB{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                postDepB.bufferMemoryBarrierCount = 1;
                postDepB.pBufferMemoryBarriers = &postB;
                vkCmdPipelineBarrier2(cmd, &postDepB);
            }
        }
    }

    {
        const VkBuffer lBuf = rhi->GetVkBuffer(m_impl->lightsBuffer);
        const VkBuffer aabbBuf = rhi->GetVkBuffer(m_impl->clusterAabbBuffer);
        const VkBuffer gridBuf = rhi->GetVkBuffer(m_impl->clusterGridBuffer);
        const VkBuffer idxBuf = rhi->GetVkBuffer(m_impl->clusterIndicesBuffer);

        if (totalGpuLights > 0u && lBuf != VK_NULL_HANDLE) {
            const VkDeviceSize byteSize = static_cast<VkDeviceSize>(totalGpuLights) * sizeof(GpuLightDataGpu);
            VkBufferMemoryBarrier2 preL{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            preL.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            preL.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            preL.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            preL.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            preL.buffer = lBuf;
            preL.offset = 0;
            preL.size = byteSize;
            VkDependencyInfo preDepL{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            preDepL.bufferMemoryBarrierCount = 1;
            preDepL.pBufferMemoryBarriers = &preL;
            vkCmdPipelineBarrier2(cmd, &preDepL);

            vkCmdUpdateBuffer(cmd, lBuf, 0, byteSize, gpuLights.data());

            VkBufferMemoryBarrier2 postL{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            postL.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            postL.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            postL.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            postL.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            postL.buffer = lBuf;
            postL.offset = 0;
            postL.size = byteSize;
            VkDependencyInfo postDepL{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            postDepL.bufferMemoryBarrierCount = 1;
            postDepL.pBufferMemoryBarriers = &postL;
            vkCmdPipelineBarrier2(cmd, &postDepL);
        }

        const bool needClusterBuild =
            m_impl->clusterAabbsDirty ||
            target.width != m_impl->lastClusterWidth ||
            target.height != m_impl->lastClusterHeight ||
            std::abs(camera.fov43 - m_impl->lastClusterFov43) > 1e-4f ||
            std::abs(clusterZNear - m_impl->lastClusterZNear) > 1e-4f ||
            std::abs(clusterZFar - m_impl->lastClusterZFar) > 1e-4f;

        if (needClusterBuild && m_impl->vkClusterBuildPipe != VK_NULL_HANDLE && aabbBuf != VK_NULL_HANDLE) {
            if (m_impl->clusterBuffersInitialized) {
                VkBufferMemoryBarrier2 preA{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                preA.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                preA.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                preA.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                preA.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                preA.buffer = aabbBuf;
                preA.offset = 0;
                preA.size = VK_WHOLE_SIZE;
                VkDependencyInfo depA{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                depA.bufferMemoryBarrierCount = 1;
                depA.pBufferMemoryBarriers = &preA;
                vkCmdPipelineBarrier2(cmd, &depA);
            }

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindlessSet, 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vkClusterBuildPipe);
            pipeBinds += 1u;

            ClusterBuildPushConstants cbpc{};
            cbpc.invProj = glm::inverse(worldProj);
            cbpc.zNear = clusterZNear;
            cbpc.zFar = clusterZFar;
            cbpc.screenWidth = static_cast<float>(target.width);
            cbpc.screenHeight = static_cast<float>(target.height);
            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(cbpc), &cbpc);
            pushBytes += static_cast<uint32_t>(sizeof(cbpc));
            vkCmdDispatch(cmd, 1, 1, kClusterZ);

            VkBufferMemoryBarrier2 postA{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            postA.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            postA.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            postA.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            postA.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            postA.buffer = aabbBuf;
            postA.offset = 0;
            postA.size = VK_WHOLE_SIZE;
            VkDependencyInfo depPostA{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            depPostA.bufferMemoryBarrierCount = 1;
            depPostA.pBufferMemoryBarriers = &postA;
            vkCmdPipelineBarrier2(cmd, &depPostA);

            m_impl->lastClusterWidth = target.width;
            m_impl->lastClusterHeight = target.height;
            m_impl->lastClusterFov43 = camera.fov43;
            m_impl->lastClusterZNear = clusterZNear;
            m_impl->lastClusterZFar = clusterZFar;
            m_impl->clusterAabbsDirty = false;
            m_impl->clusterBuffersInitialized = true;
        }

        const bool runClusterCull = (totalGpuLights > 0u || debugClusters) &&
                                    m_impl->vkClusterCullPipe != VK_NULL_HANDLE &&
                                    gridBuf != VK_NULL_HANDLE && idxBuf != VK_NULL_HANDLE;
        if (runClusterCull) {
            VkBufferMemoryBarrier2 preC[2]{};
            for (int k = 0; k < 2; ++k) {
                preC[k].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                preC[k].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                preC[k].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                preC[k].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                preC[k].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                preC[k].buffer = (k == 0) ? gridBuf : idxBuf;
                preC[k].offset = 0;
                preC[k].size = VK_WHOLE_SIZE;
            }
            VkDependencyInfo depPreC{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            depPreC.bufferMemoryBarrierCount = 2;
            depPreC.pBufferMemoryBarriers = preC;
            vkCmdPipelineBarrier2(cmd, &depPreC);

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindlessSet, 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vkClusterCullPipe);
            pipeBinds += 1u;

            ClusterCullPushConstants ccpc{};
            ccpc.view = worldView;
            ccpc.lightCount = totalGpuLights;
            ccpc.maxLightsPerCluster = kMaxLightsPerCluster;
            ccpc.clusterCount = kClusterCount;
            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(ccpc), &ccpc);
            pushBytes += static_cast<uint32_t>(sizeof(ccpc));
            vkCmdDispatch(cmd, 1, 1, kClusterZ);

            VkBufferMemoryBarrier2 postC[2]{};
            for (int k = 0; k < 2; ++k) {
                postC[k].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                postC[k].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                postC[k].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                postC[k].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                postC[k].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                postC[k].buffer = (k == 0) ? gridBuf : idxBuf;
                postC[k].offset = 0;
                postC[k].size = VK_WHOLE_SIZE;
            }
            VkDependencyInfo depPostC{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            depPostC.bufferMemoryBarrierCount = 2;
            depPostC.pBufferMemoryBarriers = postC;
            vkCmdPipelineBarrier2(cmd, &depPostC);
        }
    }
    if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 1u);
    }

    // Prepare attachments
    rhi::vk::VkDeviceContext::CmdTransitionImage(
        cmd, hdrMsaa.image, VK_IMAGE_ASPECT_COLOR_BIT,
        m_impl->hdrMsaaInitialized ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        m_impl->hdrMsaaInitialized ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT : 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    m_impl->hdrMsaaInitialized = true;

    {
        VkPipelineStageFlags2 srcDepthStage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 srcDepthAccess = 0;
        if (m_impl->depthMsaaLayout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
            srcDepthStage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            srcDepthAccess = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        } else if (m_impl->depthMsaaLayout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL) {
            srcDepthStage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            srcDepthAccess = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        }
        rhi::vk::VkDeviceContext::CmdTransitionImage(
            cmd, depthMsaa.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            m_impl->depthMsaaLayout, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            srcDepthStage, srcDepthAccess,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        m_impl->depthMsaaLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    }

    rhi::vk::VkDeviceContext::CmdTransitionImage(
        cmd, hdrResolve.image, VK_IMAGE_ASPECT_COLOR_BIT,
        m_impl->hdrResolveInitialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        m_impl->hdrResolveInitialized
            ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
            : VK_PIPELINE_STAGE_2_NONE,
        m_impl->hdrResolveInitialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    m_impl->hdrResolveInitialized = true;

    if (hasWaterDraws) {
        rhi::vk::VkDeviceContext::CmdTransitionImage(
            cmd, hdrRefract.image, VK_IMAGE_ASPECT_COLOR_BIT,
            m_impl->hdrRefractInitialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            m_impl->hdrRefractInitialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            m_impl->hdrRefractInitialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        m_impl->hdrRefractInitialized = true;
    }

    const VkBuffer vb = rhi->GetVkBuffer(m_impl->vertexBuffer);
    const VkBuffer ib = rhi->GetVkBuffer(m_impl->indexBuffer);
    const VkBuffer pvb = rhi->GetVkBuffer(m_impl->propVertexBuffer);
    const VkBuffer pib = rhi->GetVkBuffer(m_impl->propIndexBuffer);
    const VkBuffer svb = rhi->GetVkBuffer(m_impl->skinnedVertexBuffer);
    const VkBuffer sib = rhi->GetVkBuffer(m_impl->skinnedIndexBuffer);
    const bool hasAnyPropGeo = (pvb != VK_NULL_HANDLE && pib != VK_NULL_HANDLE) ||
                               (svb != VK_NULL_HANDLE && sib != VK_NULL_HANDLE);

    glm::vec3 skyRef = skyCamPos;
    if (!m_impl->hasScene || !m_impl->cullScene.skybox3D.has_value()) {
        skyRef = camera.origin;
    }
    const glm::vec3 camRight = -basis.left;
    const glm::vec3 camUp = basis.up;

    auto setViewportSized = [&](uint32_t w, uint32_t h, float minDepth, float maxDepth) {
        VkViewport vp{};
        vp.x = 0.0f;
        vp.y = static_cast<float>(h);
        vp.width = static_cast<float>(w);
        vp.height = -static_cast<float>(h);
        vp.minDepth = minDepth;
        vp.maxDepth = maxDepth;
        vkCmdSetViewport(cmd, 0, 1, &vp);
    };

    auto setDepthRangeViewport = [&](float minDepth, float maxDepth) {
        setViewportSized(target.width, target.height, minDepth, maxDepth);
    };

    auto drawSky2DWith = [&](const glm::mat4& vpMat, uint32_t w, uint32_t h, VkPipeline pipe) {
        if (!m_impl->hasScene || pipe == VK_NULL_HANDLE) return;
        setViewportSized(w, h, 0.0f, 1.0f);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        pipeBinds += 1u;
        for (uint32_t face = 0; face < 6u; ++face) {
            if (!m_impl->skyFacePresent[face]) continue;
            SkyPushConstants spc{};
            spc.viewProj = vpMat;
            spc.faceTexIndex = m_impl->skyFaceBindless[face];
            spc.faceIndex = face;
            spc.hdrMode = m_impl->skyFaceHdrMode[face];
            spc.vScale = m_impl->skyFaceVScale[face];
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(spc), &spc);
            pushBytes += static_cast<uint32_t>(sizeof(spc));
            vkCmdDraw(cmd, 6, 1, 0, 0);
            drawCalls += 1u;
        }
    };

    // Phase 2: Half-resolution 1x planar reflection pass (before Pass A, clipped above dominantPlaneZ)
    if (hasPlanarRefl) {
        rhi::vk::VkDeviceContext::CmdTransitionImage(
            cmd, reflColor.image, VK_IMAGE_ASPECT_COLOR_BIT,
            m_impl->reflColorInitialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            m_impl->reflColorInitialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            m_impl->reflColorInitialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        m_impl->reflColorInitialized = true;

        rhi::vk::VkDeviceContext::CmdTransitionImage(
            cmd, reflDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            m_impl->reflDepthInitialized ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            m_impl->reflDepthInitialized ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        m_impl->reflDepthInitialized = true;

        VkRenderingAttachmentInfo rColorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        rColorAtt.imageView = reflColor.view;
        rColorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        rColorAtt.loadOp = (m_impl->hasScene && m_impl->skyIsComplete)
                               ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                               : VK_ATTACHMENT_LOAD_OP_CLEAR;
        rColorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        rColorAtt.clearValue.color = { { 0.04f, 0.06f, 0.10f, 1.0f } };

        VkRenderingAttachmentInfo rDepthAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        rDepthAtt.imageView = reflDepth.view;
        rDepthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        rDepthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        rDepthAtt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        rDepthAtt.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo rRi{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        rRi.renderArea = { { 0, 0 }, { m_impl->reflWidth, m_impl->reflHeight } };
        rRi.layerCount = 1;
        rRi.colorAttachmentCount = 1;
        rRi.pColorAttachments = &rColorAtt;
        rRi.pDepthAttachment = &rDepthAtt;

        vkCmdBeginRendering(cmd, &rRi);
        VkRect2D rSc{ { 0, 0 }, { m_impl->reflWidth, m_impl->reflHeight } };
        vkCmdSetScissor(cmd, 0, 1, &rSc);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindlessSet, 0, nullptr);

        setViewportSized(m_impl->reflWidth, m_impl->reflHeight, 0.0f, worldMaxDepth);
        if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE &&
            (!reflWorldOpaque.empty() || !reflWorldAlphaTest.empty())) {
            const VkDeviceSize vbOffset = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vbOffset);
            vkCmdBindIndexBuffer(cmd, ib, 0, VK_INDEX_TYPE_UINT32);
            m_impl->DrawBatchList(cmd, reflWorldOpaque, reflViewProj, reflCamPos, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes, true);
            m_impl->DrawBatchList(cmd, reflWorldAlphaTest, reflViewProj, reflCamPos, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes, true);
        }
        if (hasAnyPropGeo && (!reflPropOpaque.empty() || !reflPropAlphaTest.empty())) {
            m_impl->DrawPropBatchList(cmd, reflPropOpaque, pvb, pib, svb, sib, reflViewProj, reflCamPos, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes, true);
            m_impl->DrawPropBatchList(cmd, reflPropAlphaTest, pvb, pib, svb, sib, reflViewProj, reflCamPos, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes, true);
        }

        if (hasSky3DDraws &&
            (!reflSky3DOpaque.empty() || !reflSky3DAlphaTest.empty() ||
             !reflSky3DPropOpaque.empty() || !reflSky3DPropAlphaTest.empty())) {
            setViewportSized(m_impl->reflWidth, m_impl->reflHeight, 0.900f, 0.999f);
            if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE &&
                (!reflSky3DOpaque.empty() || !reflSky3DAlphaTest.empty())) {
                const VkDeviceSize vbOffset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vbOffset);
                vkCmdBindIndexBuffer(cmd, ib, 0, VK_INDEX_TYPE_UINT32);
                m_impl->DrawBatchList(cmd, reflSky3DOpaque, reflSky3DViewProj, skyRef, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes, true);
                m_impl->DrawBatchList(cmd, reflSky3DAlphaTest, reflSky3DViewProj, skyRef, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes, true);
            }
            if (hasAnyPropGeo && (!reflSky3DPropOpaque.empty() || !reflSky3DPropAlphaTest.empty())) {
                m_impl->DrawPropBatchList(cmd, reflSky3DPropOpaque, pvb, pib, svb, sib, reflSky3DViewProj, skyRef, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes, true);
                m_impl->DrawPropBatchList(cmd, reflSky3DPropAlphaTest, pvb, pib, svb, sib, reflSky3DViewProj, skyRef, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes, true);
            }
        }

        drawSky2DWith(reflSky2DViewProj, m_impl->reflWidth, m_impl->reflHeight, m_impl->vkReflSkyboxPipe);
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::CmdTransitionImage(
            cmd, reflColor.image, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 2u);
    }

    std::chrono::steady_clock::time_point tAfterPass1{};
    std::chrono::steady_clock::time_point tAfterPass2{};
    {
        // Pass A: Opaque + AlphaTest + 3D Skybox + 2D Skybox.
        // When the frame has water, Pass A resolves into hdrRefractTex so water can sample it in Pass B
        // with zero layout hazards; otherwise everything stays single-pass into hdrResolveTex.
        VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        colorAtt.imageView = hdrMsaa.view;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        colorAtt.resolveImageView = hasWaterDraws ? hdrRefract.view : hdrResolve.view;
        colorAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = (m_impl->hasScene && m_impl->skyIsComplete)
                              ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                              : VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAtt.storeOp = hasWaterDraws ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAtt.clearValue.color = { { 0.04f, 0.06f, 0.10f, 1.0f } };

        VkRenderingAttachmentInfo depthAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        depthAtt.imageView = depthMsaa.view;
        depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAtt.storeOp = hasWaterDraws ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAtt.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { target.width, target.height } };
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &colorAtt;
        ri.pDepthAttachment = &depthAtt;

        vkCmdBeginRendering(cmd, &ri);
        VkRect2D sc{ { 0, 0 }, { target.width, target.height } };
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindlessSet, 0, nullptr);

        // 1. Main World Opaque + AlphaTest in [0.000, worldMaxDepth]
        setDepthRangeViewport(0.0f, worldMaxDepth);
        if (m_impl->hasScene) {
            if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE) {
                const VkDeviceSize vbOffset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vbOffset);
                vkCmdBindIndexBuffer(cmd, ib, 0, VK_INDEX_TYPE_UINT32);
                m_impl->DrawBatchList(cmd, vis.worldOpaque, worldViewProj, camera.origin, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes);
                m_impl->DrawBatchList(cmd, vis.worldAlphaTest, worldViewProj, camera.origin, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes);
            }
            if (hasAnyPropGeo && (!worldPropOpaque.empty() || !worldPropAlphaTest.empty())) {
                m_impl->DrawPropBatchList(cmd, worldPropOpaque, pvb, pib, svb, sib, worldViewProj, camera.origin, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes);
                m_impl->DrawPropBatchList(cmd, worldPropAlphaTest, pvb, pib, svb, sib, worldViewProj, camera.origin, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes);
            }
        }

        tAfterPass1 = std::chrono::steady_clock::now();
        if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 3u);
        }

        // 2. 3D Skybox Opaque + AlphaTest in [0.900, 0.999]
        if (hasSky3DDraws) {
            setDepthRangeViewport(0.900f, 0.999f);
            if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE &&
                (!vis.sky3DOpaque.empty() || !vis.sky3DAlphaTest.empty())) {
                const VkDeviceSize vbOffset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vbOffset);
                vkCmdBindIndexBuffer(cmd, ib, 0, VK_INDEX_TYPE_UINT32);
                m_impl->DrawBatchList(cmd, vis.sky3DOpaque, sky3DViewProj, skyRef, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes);
                m_impl->DrawBatchList(cmd, vis.sky3DAlphaTest, sky3DViewProj, skyRef, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes);
            }
            if (hasAnyPropGeo && (!sky3DPropOpaque.empty() || !sky3DPropAlphaTest.empty())) {
                m_impl->DrawPropBatchList(cmd, sky3DPropOpaque, pvb, pib, svb, sib, sky3DViewProj, skyRef, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes);
                m_impl->DrawPropBatchList(cmd, sky3DPropAlphaTest, pvb, pib, svb, sib, sky3DViewProj, skyRef, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes);
            }
        }

        // 3. 2D Skybox at z=1.0
        drawSky2DWith(sky2DViewProj, target.width, target.height, m_impl->vkSkyboxPipe);

        if (!hasWaterDraws) {
            // Single-pass path: draw translucent + sprites directly before resolving into hdrResolveTex
            if (hasSky3DDraws && (!vis.sky3DTranslucent.empty() || !sky3DPropTranslucent.empty())) {
                setDepthRangeViewport(0.900f, 0.999f);
                m_impl->DrawTranslucentInterleaved(
                    cmd, vis.sky3DTranslucent, sky3DPropTranslucent,
                    vb, ib, pvb, pib, svb, sib, skyRef, sky3DViewProj, camera, drawCalls, pipeBinds, pushBytes);
            }
            if (hasSky3DDraws && !sky3DSprites.empty()) {
                setDepthRangeViewport(0.900f, 0.999f);
                m_impl->DrawSpriteList(cmd, sky3DSprites, sky3DViewProj, skyRef, camRight, camUp, drawCalls, pipeBinds, pushBytes);
            }
            if (m_impl->hasScene && (!vis.worldTranslucent.empty() || !worldPropTranslucent.empty())) {
                setDepthRangeViewport(0.0f, worldMaxDepth);
                m_impl->DrawTranslucentInterleaved(
                    cmd, vis.worldTranslucent, worldPropTranslucent,
                    vb, ib, pvb, pib, svb, sib, camera.origin, worldViewProj, camera, drawCalls, pipeBinds, pushBytes);
            }
            if (m_impl->hasScene && !worldSprites.empty()) {
                setDepthRangeViewport(0.0f, worldMaxDepth);
                m_impl->DrawSpriteList(cmd, worldSprites, worldViewProj, camera.origin, camRight, camUp, drawCalls, pipeBinds, pushBytes);
            }
        }

        vkCmdEndRendering(cmd);
    }
    if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 4u);
    }

    // Optional Pass B (only when scene has visible Water): sample hdrRefractTex, draw water + translucent + sprites, resolve to hdrResolveTex.
    // Pass B (only when scene has visible Water):
    //   B1: Render water (back-to-front) with depthMsaa in DEPTH_READ_ONLY_OPTIMAL + STORE_OP_NONE
    //       so water.hlsl reads Texture2DMS<float> directly (zero SAMPLE_ZERO resolve cost).
    //   B2 (only if translucent/sprites follow): Depth-only stamp of water into depthMsaa so
    //       behind-water translucents and sprites remain properly occluded.
    //   B3 (only if translucent/sprites follow): Render translucent/sprites and resolve to hdrResolve.
    if (hasWaterDraws) {
        const bool hasPostWaterDraws =
            (hasSky3DDraws && (!vis.sky3DTranslucent.empty() || !sky3DPropTranslucent.empty() || !sky3DSprites.empty())) ||
            !vis.worldTranslucent.empty() || !worldPropTranslucent.empty() || !worldSprites.empty();
        const bool canSampleDepth = rhi->SupportsSampledMsaaDepth();

        rhi::vk::VkDeviceContext::CmdTransitionImage(
            cmd, hdrRefract.image, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        rhi::vk::VkDeviceContext::CmdTransitionImage(
            cmd, hdrMsaa.image, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        rhi::vk::VkDeviceContext::CmdTransitionImage(
            cmd, depthMsaa.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                (canSampleDepth ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE),
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                (canSampleDepth ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0));
        m_impl->depthMsaaLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;

        // Pass B1: Water surface shading
        {
            VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            colorAtt.imageView = hdrMsaa.view;
            colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            if (!hasPostWaterDraws) {
                colorAtt.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                colorAtt.resolveImageView = hdrResolve.view;
                colorAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            }
            colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            colorAtt.storeOp = hasPostWaterDraws ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;

            VkRenderingAttachmentInfo depthAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            depthAtt.imageView = depthMsaa.view;
            depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
            depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_NONE;

            VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
            ri.renderArea = { { 0, 0 }, { target.width, target.height } };
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &colorAtt;
            ri.pDepthAttachment = &depthAtt;

            vkCmdBeginRendering(cmd, &ri);
            VkRect2D sc{ { 0, 0 }, { target.width, target.height } };
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindlessSet, 0, nullptr);

            if (hasSky3DDraws && !sky3DWater.empty()) {
                setDepthRangeViewport(0.900f, 0.999f);
                m_impl->DrawWaterList(cmd, sky3DWater, vb, ib, sky3DViewProj, skyRef, m_impl->hdrRefractBindless, false, false, drawCalls, pipeBinds, pushBytes);
            }
            if (!worldWater.empty()) {
                setDepthRangeViewport(0.0f, worldMaxDepth);
                m_impl->DrawWaterList(cmd, worldWater, vb, ib, worldViewProj, camera.origin, m_impl->hdrRefractBindless, canSampleDepth, false, drawCalls, pipeBinds, pushBytes);
            }
            vkCmdEndRendering(cmd);
        }

        if (hasPostWaterDraws) {
            rhi::vk::VkDeviceContext::CmdTransitionImage(
                cmd, depthMsaa.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                    (canSampleDepth ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE),
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                    (canSampleDepth ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0),
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            m_impl->depthMsaaLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;

            // Pass B2: Depth-only water stamp (ensures behind-water translucents/sprites are occluded)
            if (m_impl->vkWaterDepthOnlyPipe != VK_NULL_HANDLE) {
                VkRenderingAttachmentInfo dStamp{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                dStamp.imageView = depthMsaa.view;
                dStamp.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                dStamp.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                dStamp.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

                VkRenderingInfo dRi{ VK_STRUCTURE_TYPE_RENDERING_INFO };
                dRi.renderArea = { { 0, 0 }, { target.width, target.height } };
                dRi.layerCount = 1;
                dRi.colorAttachmentCount = 0;
                dRi.pDepthAttachment = &dStamp;

                vkCmdBeginRendering(cmd, &dRi);
                VkRect2D sc{ { 0, 0 }, { target.width, target.height } };
                vkCmdSetScissor(cmd, 0, 1, &sc);
                if (hasSky3DDraws && !sky3DWater.empty()) {
                    setDepthRangeViewport(0.900f, 0.999f);
                    m_impl->DrawWaterList(cmd, sky3DWater, vb, ib, sky3DViewProj, skyRef, 0u, false, true, drawCalls, pipeBinds, pushBytes);
                }
                if (!worldWater.empty()) {
                    setDepthRangeViewport(0.0f, worldMaxDepth);
                    m_impl->DrawWaterList(cmd, worldWater, vb, ib, worldViewProj, camera.origin, 0u, false, true, drawCalls, pipeBinds, pushBytes);
                }
                vkCmdEndRendering(cmd);
            }

            rhi::vk::VkDeviceContext::CmdTransitionImage(
                cmd, hdrMsaa.image, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            rhi::vk::VkDeviceContext::CmdTransitionImage(
                cmd, depthMsaa.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);

            // Pass B3: Translucent + sprites + final resolve into hdrResolve
            VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            colorAtt.imageView = hdrMsaa.view;
            colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorAtt.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            colorAtt.resolveImageView = hdrResolve.view;
            colorAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;

            VkRenderingAttachmentInfo depthAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            depthAtt.imageView = depthMsaa.view;
            depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;

            VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
            ri.renderArea = { { 0, 0 }, { target.width, target.height } };
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &colorAtt;
            ri.pDepthAttachment = &depthAtt;

            vkCmdBeginRendering(cmd, &ri);
            VkRect2D sc{ { 0, 0 }, { target.width, target.height } };
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindlessSet, 0, nullptr);

            if (hasSky3DDraws && (!vis.sky3DTranslucent.empty() || !sky3DPropTranslucent.empty())) {
                setDepthRangeViewport(0.900f, 0.999f);
                m_impl->DrawTranslucentInterleaved(
                    cmd, vis.sky3DTranslucent, sky3DPropTranslucent,
                    vb, ib, pvb, pib, svb, sib, skyRef, sky3DViewProj, camera, drawCalls, pipeBinds, pushBytes);
            }
            if (hasSky3DDraws && !sky3DSprites.empty()) {
                setDepthRangeViewport(0.900f, 0.999f);
                m_impl->DrawSpriteList(cmd, sky3DSprites, sky3DViewProj, skyRef, camRight, camUp, drawCalls, pipeBinds, pushBytes);
            }
            if (!vis.worldTranslucent.empty() || !worldPropTranslucent.empty()) {
                setDepthRangeViewport(0.0f, worldMaxDepth);
                m_impl->DrawTranslucentInterleaved(
                    cmd, vis.worldTranslucent, worldPropTranslucent,
                    vb, ib, pvb, pib, svb, sib, camera.origin, worldViewProj, camera, drawCalls, pipeBinds, pushBytes);
            }
            if (!worldSprites.empty()) {
                setDepthRangeViewport(0.0f, worldMaxDepth);
                m_impl->DrawSpriteList(cmd, worldSprites, worldViewProj, camera.origin, camRight, camUp, drawCalls, pipeBinds, pushBytes);
            }
            vkCmdEndRendering(cmd);
        }
    }

    tAfterPass2 = std::chrono::steady_clock::now();
    if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 5u);
    }

    // Transition resolved HDR texture for sampling in exposure compute / tonemap passes
    rhi::vk::VkDeviceContext::CmdTransitionImage(
        cmd, hdrResolve.image, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // Optional Pass 2b: Auto-exposure compute pass (env_tonemap_controller)
    if (useAutoExposure) {
        const VkBuffer expBuf = rhi->GetVkBuffer(m_impl->exposureBuffer);
        if (expBuf != VK_NULL_HANDLE) {
            // Cross-frame WAR/WAW guard: previous in-flight frame's compute write and tonemap read must finish.
            VkBufferMemoryBarrier2 preEb{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            preEb.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            preEb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            preEb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            preEb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            preEb.buffer = expBuf;
            preEb.offset = 0;
            preEb.size = VK_WHOLE_SIZE;
            VkDependencyInfo preDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            preDep.bufferMemoryBarrierCount = 1;
            preDep.pBufferMemoryBarriers = &preEb;
            vkCmdPipelineBarrier2(cmd, &preDep);
        }

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindlessSet, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vkExposurePipe);
        pipeBinds += 1u;
        ExposurePushConstants epc{};
        epc.hdrTextureIndex = m_impl->hdrResolveBindless;
        epc.reset = (m_impl->exposureNeedsReset || atmosphere->tonemap.resetExposure) ? 1u : 0u;
        epc.keyValue = atmosphere->tonemap.keyValue;
        m_impl->exposureNeedsReset = false;
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(epc), &epc);
        pushBytes += static_cast<uint32_t>(sizeof(epc));
        vkCmdDispatch(cmd, 1, 1, 1);

        if (expBuf != VK_NULL_HANDLE) {
            VkBufferMemoryBarrier2 eb{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            eb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            eb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            eb.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            eb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            eb.buffer = expBuf;
            eb.offset = 0;
            eb.size = VK_WHOLE_SIZE;
            VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.bufferMemoryBarrierCount = 1;
            dep.pBufferMemoryBarriers = &eb;
            vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

    // -----------------------------------------------------------------------
    // Pass 3: ACES Filmic Tonemap -> Swapchain / Offscreen sRGB Target
    // -----------------------------------------------------------------------
    rhi::vk::VkDeviceContext::CmdTransitionImage(
        cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT,
        target.initialLayout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    {
        VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        colorAtt.imageView = target.view;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { target.width, target.height } };
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &colorAtt;

        vkCmdBeginRendering(cmd, &ri);
        rhi::vk::VkDeviceContext::CmdSetNegativeYViewportAndScissor(cmd, target.width, target.height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindlessSet, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_impl->vkTonemapPipe);
        pipeBinds += 1u;

        TonemapPushConstants tpc{};
        tpc.hdrTextureIndex = m_impl->hdrResolveBindless;
        tpc.exposure = exposure;
        tpc.mode = !m_impl->hasScene ? 1u : (useAutoExposure ? 2u : 0u);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(tpc), &tpc);
        pushBytes += static_cast<uint32_t>(sizeof(tpc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        drawCalls += 1u;

        vkCmdEndRendering(cmd);
    }
    if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 6u);
    }
    const auto tAfterPass3 = std::chrono::steady_clock::now();

    rhi::vk::VkDeviceContext::CmdTransitionImage(
        cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, target.finalLayout,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_NONE, 0);

    m_stats.visibleWorldOpaque = static_cast<uint32_t>(vis.worldOpaque.size());
    m_stats.visibleWorldAlphaTest = static_cast<uint32_t>(vis.worldAlphaTest.size());
    m_stats.visibleWorldTranslucent = static_cast<uint32_t>(vis.worldTranslucent.size());
    m_stats.visibleWater = static_cast<uint32_t>(worldWater.size() + sky3DWater.size());
    m_stats.visibleSprites = static_cast<uint32_t>(worldSprites.size() + sky3DSprites.size());
    m_stats.visibleSky3D = static_cast<uint32_t>(
        vis.sky3DOpaque.size() + vis.sky3DAlphaTest.size() + vis.sky3DTranslucent.size() +
        sky3DWater.size() + sky3DSprites.size() +
        sky3DPropOpaque.size() + sky3DPropAlphaTest.size() + sky3DPropTranslucent.size());
    m_stats.visibleProps = static_cast<uint32_t>(
        worldPropOpaque.size() + worldPropAlphaTest.size() + worldPropTranslucent.size() +
        sky3DPropOpaque.size() + sky3DPropAlphaTest.size() + sky3DPropTranslucent.size());
    m_stats.drawCalls = drawCalls;
    m_stats.pipelineBinds = pipeBinds;
    m_stats.pushConstantBytes = pushBytes;
    m_stats.cpuCullMs = std::chrono::duration<double, std::milli>(tAfterCull - tRecStart).count();
    m_stats.cpuPass1Ms = std::chrono::duration<double, std::milli>(tAfterPass1 - tAfterCull).count();
    m_stats.cpuPass2Ms = std::chrono::duration<double, std::milli>(tAfterPass2 - tAfterPass1).count();
    m_stats.cpuPass3Ms = std::chrono::duration<double, std::milli>(tAfterPass3 - tAfterPass2).count();
    m_stats.cpuTotalRecordMs = std::chrono::duration<double, std::milli>(tAfterPass3 - tRecStart).count();
    return {};
}

} // namespace slw::renderer
