#include "slw/renderer/renderer.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <vector>

namespace slw::renderer {

namespace {

constexpr uint32_t kMatFlagUnlit        = 1u << 0u;
constexpr uint32_t kMatFlagDisplacement = 1u << 1u;
constexpr uint32_t kMatFlagAlphaTest    = 1u << 2u;
constexpr uint32_t kMatFlagHasBase2     = 1u << 3u;
constexpr uint32_t kMatFlagTranslucent  = 1u << 4u;
constexpr uint32_t kMatFlagSelfIllum    = 1u << 5u;
constexpr uint32_t kMatFlagHasBump      = 1u << 6u;
constexpr uint32_t kMatFlagPropVhv      = 1u << 7u;
constexpr uint32_t kMatFlagBumpSnorm    = 1u << 8u;

struct WorldPushConstants {
    glm::mat4 viewProj{ 1.0f };
    uint32_t baseTexIndex = 0;
    uint32_t baseTex2Index = 0;
    uint32_t lightmapTexIndex = 0;
    uint32_t flags = 0;
    glm::vec4 tintAndAlpha{ 1.0f, 1.0f, 1.0f, 1.0f };
    float alphaTestRef = 0.5f;
    uint32_t bumpTexIndex = 0;
    float _pad1 = 0.0f;
    float _pad2 = 0.0f;
};
static_assert(sizeof(WorldPushConstants) == 112);

struct PropPushConstants {
    glm::mat4 viewProj{ 1.0f };
    uint32_t baseTexIndex = 0;
    uint32_t flags = 0;
    uint32_t lightEntryIndex = 0;
    uint32_t lightCount = 0;
    glm::vec4 tintAndAlpha{ 1.0f, 1.0f, 1.0f, 1.0f };
    float alphaTestRef = 0.5f;
    glm::vec3 modelPos{ 0.0f };
    glm::vec4 modelQuat{ 0.0f, 0.0f, 0.0f, 1.0f }; // (x, y, z, w) unit quaternion
};
static_assert(sizeof(PropPushConstants) == 128);

struct PropLightingEntryGpu {
    glm::vec4 ambientCube[6]{};
    glm::vec4 lightPosType[4]{};
    glm::vec4 lightColorConst[4]{};
    glm::vec4 lightLinQuadStop[4]{};
    glm::vec4 lightSpotDirRad[4]{};
};
static_assert(sizeof(PropLightingEntryGpu) == 352);

struct PropCullMeta {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    uint32_t materialIndex = 0;
    scene::RenderPassKind passKind = scene::RenderPassKind::Opaque;
    int32_t cluster = -1;
    bool is3DSkybox = false;
    bool useVhv = false;
    uint32_t entityId = scene::kInvalidIndex;
    uint32_t bodyPartIndex = scene::kInvalidIndex;
    uint32_t subModelIndex = 0;
    uint32_t bodyPartBase = 1;
    uint32_t bodyPartModelCount = 1;
    uint32_t lightCount = 0;
    glm::vec3 boundsMin{ 0.0f };
    glm::vec3 boundsMax{ 0.0f };
    glm::vec3 sortCenter{ 0.0f };
};

struct DynamicEntityGpuState {
    glm::mat4 modelMatrix{ 1.0f };
    glm::vec3 modelPos{ 0.0f };
    glm::vec4 modelQuat{ 0.0f, 0.0f, 0.0f, 1.0f }; // Precomputed (x, y, z, w) for prop push constants
    bool visible = true;
    uint32_t bodyGroup = 0;
    bool present = false;
    bool dirty = false;
};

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

struct TranslucentDrawItem {
    float distSq = 0.0f;
    uint32_t index = 0;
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
    uint32_t baseFlags = 0;
    glm::vec4 tintAndAlpha{ 1.0f };
    float alphaTestRef = 0.5f;
    bool noCull = false;
    bool additive = false;
    scene::RenderPassKind passKind = scene::RenderPassKind::Opaque;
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
    rhi::PipelineHandle tonemapPipe{};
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
    VkPipeline vkTonemapPipe = VK_NULL_HANDLE;

    // Fallback 1x1 white linear texture + persistent 1-entry dummy prop light SSBO
    rhi::TextureHandle whiteFallbackTex{};
    uint32_t whiteFallbackBindless = 0;
    rhi::BufferHandle dummyPropLightBuffer{};

    // Offscreen HDR 4x MSAA + 1x resolve + 4x depth targets
    rhi::TextureFormat hdrFormat = rhi::TextureFormat::Rgba16Float;
    uint32_t targetWidth = 0;
    uint32_t targetHeight = 0;
    rhi::TextureHandle hdrMsaaTex{};
    rhi::TextureHandle hdrResolveTex{};
    rhi::TextureHandle depthMsaaTex{};
    uint32_t hdrResolveBindless = 0;
    bool hdrResolveInitialized = false;
    bool hdrMsaaInitialized = false;
    bool depthMsaaInitialized = false;

    // Active scene GPU resources
    bool hasScene = false;
    rhi::BufferHandle vertexBuffer{};
    rhi::BufferHandle indexBuffer{};
    uint32_t indexCount = 0;
    rhi::BufferHandle propVertexBuffer{};
    rhi::BufferHandle propIndexBuffer{};
    rhi::BufferHandle propLightBuffer{};
    rhi::TextureHandle lightmapTex{};
    uint32_t lightmapBindless = 0;
    std::vector<rhi::TextureHandle> sceneTextures;
    std::vector<GpuMaterial> gpuMaterials;
    std::vector<PropCullMeta> propCullMeta;
    std::vector<uint32_t> dynamicWorldBatchIndices;
    std::vector<DynamicEntityGpuState> dynamicEntityDefaults;
    std::vector<DynamicEntityGpuState> dynamicEntityActive;
    std::vector<uint32_t> dirtyDynamicEntities;
    std::array<uint32_t, 6> skyFaceBindless{};
    std::array<bool, 6> skyFacePresent{};
    std::array<uint32_t, 6> skyFaceHdrMode{};
    std::array<float, 6> skyFaceVScale{};
    bool skyIsHdr = false;
    bool skyIsComplete = false;

    // Reusable per-frame scratch buffers (zero steady-state heap allocations)
    scene::VisibleBatchLists scratchVis;
    std::vector<uint32_t> scratchSky3DPropOpaque;
    std::vector<uint32_t> scratchSky3DPropAlphaTest;
    std::vector<uint32_t> scratchSky3DPropTranslucent;
    std::vector<uint32_t> scratchWorldPropOpaque;
    std::vector<uint32_t> scratchWorldPropAlphaTest;
    std::vector<uint32_t> scratchWorldPropTranslucent;
    std::vector<TranslucentDrawItem> scratchTranslucentItems;

    // Lightweight scene copy for CPU PVS + frustum culling
    scene::WorldScene cullScene;

    void DestroyTargets() {
        if (!rhi) return;
        if (hdrMsaaTex.IsValid()) { rhi->DestroyTexture(hdrMsaaTex); hdrMsaaTex = {}; }
        if (hdrResolveTex.IsValid()) { rhi->DestroyTexture(hdrResolveTex); hdrResolveTex = {}; }
        if (depthMsaaTex.IsValid()) { rhi->DestroyTexture(depthMsaaTex); depthMsaaTex = {}; }
        targetWidth = 0;
        targetHeight = 0;
        hdrResolveBindless = 0;
        hdrResolveInitialized = false;
        hdrMsaaInitialized = false;
        depthMsaaInitialized = false;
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
        if (propLightBuffer.IsValid()) { rhi->DestroyBuffer(propLightBuffer); propLightBuffer = {}; }
        if (dummyPropLightBuffer.IsValid()) {
            rhi->BindGlobalStorageBuffer(dummyPropLightBuffer);
        }
        propCullMeta.clear();
        dynamicWorldBatchIndices.clear();
        dynamicEntityDefaults.clear();
        dynamicEntityActive.clear();
        dirtyDynamicEntities.clear();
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
        scratchVis.sky3DOpaque.clear();
        scratchVis.sky3DAlphaTest.clear();
        scratchVis.sky3DTranslucent.clear();
        scratchVis.worldOpaque.clear();
        scratchVis.worldAlphaTest.clear();
        scratchVis.worldTranslucent.clear();
        scratchSky3DPropOpaque.clear();
        scratchSky3DPropAlphaTest.clear();
        scratchSky3DPropTranslucent.clear();
        scratchWorldPropOpaque.clear();
        scratchWorldPropAlphaTest.clear();
        scratchWorldPropTranslucent.clear();
        scratchTranslucentItems.clear();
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
        kill(tonemapPipe, vkTonemapPipe);
    }

    void DrawBatchList(
        VkCommandBuffer cmd,
        std::vector<uint32_t>& batchIndices,
        const glm::mat4& viewProj,
        const glm::vec3& sortRefPos,
        scene::RenderPassKind passKind,
        const CameraParams& camera,
        uint32_t& ioDrawCalls,
        uint32_t& ioPipeBinds,
        uint32_t& ioPushBytes) {

        if (batchIndices.empty()) return;

        // Sort opaque/alpha-test front-to-back to maximize hardware early-Z rejection on 4x MSAA iGPU.
        // Group by pipeline variant (CullBack vs NoCull) first to keep pipeline binds minimal.
        if (passKind != scene::RenderPassKind::Translucent) {
            auto worldSortCenter = [&](uint32_t idx) -> glm::vec3 {
                const scene::DrawBatch& b = cullScene.batches[idx];
                if (b.entityId != scene::kInvalidIndex &&
                    b.entityId < dynamicEntityActive.size() &&
                    dynamicEntityActive[b.entityId].present) {
                    return glm::vec3(dynamicEntityActive[b.entityId].modelMatrix * glm::vec4(b.sortCenter, 1.0f));
                }
                return b.sortCenter;
            };
            std::sort(batchIndices.begin(), batchIndices.end(), [&](uint32_t a, uint32_t b) {
                const uint32_t matA = cullScene.batches[a].materialIndex;
                const uint32_t matB = cullScene.batches[b].materialIndex;
                const bool aNoCull = camera.debugNoCull ||
                    (matA < gpuMaterials.size() && gpuMaterials[matA].noCull);
                const bool bNoCull = camera.debugNoCull ||
                    (matB < gpuMaterials.size() && gpuMaterials[matB].noCull);
                if (aNoCull != bNoCull) return aNoCull < bNoCull;
                const glm::vec3 da = worldSortCenter(a) - sortRefPos;
                const glm::vec3 db = worldSortCenter(b) - sortRefPos;
                const float daSq = glm::dot(da, da);
                const float dbSq = glm::dot(db, db);
                if (daSq != dbSq) return daSq < dbSq;
                return a < b;
            });
        }

        VkPipeline activePipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->SharedPipelineLayout();

        for (uint32_t bIdx : batchIndices) {
            const scene::DrawBatch& batch = cullScene.batches[bIdx];
            if (batch.indexCount == 0 || batch.materialIndex >= gpuMaterials.size()) continue;
            const GpuMaterial& mat = gpuMaterials[batch.materialIndex];

            const bool forceNoCull = mat.noCull || camera.debugNoCull;
            VkPipeline desiredPipe = VK_NULL_HANDLE;
            if (passKind == scene::RenderPassKind::Opaque) {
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
            const glm::mat4 mvp = (batch.entityId != scene::kInvalidIndex &&
                                   batch.entityId < dynamicEntityActive.size() &&
                                   dynamicEntityActive[batch.entityId].present)
                                      ? (viewProj * dynamicEntityActive[batch.entityId].modelMatrix)
                                      : viewProj;
            pc.viewProj = mvp;
            pc.baseTexIndex = mat.baseTexBindless;
            pc.baseTex2Index = mat.baseTex2Bindless;
            pc.lightmapTexIndex = camera.debugNoLightmap ? whiteFallbackBindless : lightmapBindless;
            pc.flags = mat.baseFlags;
            if (camera.debugNoLightmap) pc.flags |= kMatFlagUnlit;
            if (batch.isDisplacement) {
                pc.flags |= kMatFlagDisplacement;
            }
            pc.tintAndAlpha = mat.tintAndAlpha;
            pc.alphaTestRef = mat.alphaTestRef;
            pc.bumpTexIndex = mat.bumpTexBindless;

            vkCmdPushConstants(
                cmd, layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0, sizeof(pc), &pc);
            ioPushBytes += static_cast<uint32_t>(sizeof(pc));

            vkCmdDrawIndexed(cmd, batch.indexCount, 1, batch.firstIndex, 0, 0);
            ioDrawCalls += 1u;
        }
    }

    void DrawPropBatchList(
        VkCommandBuffer cmd,
        std::vector<uint32_t>& batchIndices,
        const glm::mat4& viewProj,
        const glm::vec3& sortRefPos,
        scene::RenderPassKind passKind,
        const CameraParams& camera,
        uint32_t& ioDrawCalls,
        uint32_t& ioPipeBinds,
        uint32_t& ioPushBytes) {

        if (batchIndices.empty()) return;

        if (passKind != scene::RenderPassKind::Translucent) {
            auto propSortCenter = [&](uint32_t idx) -> glm::vec3 {
                const PropCullMeta& pb = propCullMeta[idx];
                if (pb.entityId != scene::kInvalidIndex &&
                    pb.entityId < dynamicEntityActive.size() &&
                    dynamicEntityActive[pb.entityId].present) {
                    return glm::vec3(dynamicEntityActive[pb.entityId].modelMatrix * glm::vec4(pb.sortCenter, 1.0f));
                }
                return pb.sortCenter;
            };
            std::sort(batchIndices.begin(), batchIndices.end(), [&](uint32_t a, uint32_t b) {
                const uint32_t matA = propCullMeta[a].materialIndex;
                const uint32_t matB = propCullMeta[b].materialIndex;
                const bool aNoCull = camera.debugNoCull ||
                    (matA < gpuMaterials.size() && gpuMaterials[matA].noCull);
                const bool bNoCull = camera.debugNoCull ||
                    (matB < gpuMaterials.size() && gpuMaterials[matB].noCull);
                if (aNoCull != bNoCull) return aNoCull < bNoCull;
                const glm::vec3 da = propSortCenter(a) - sortRefPos;
                const glm::vec3 db = propSortCenter(b) - sortRefPos;
                const float daSq = glm::dot(da, da);
                const float dbSq = glm::dot(db, db);
                if (daSq != dbSq) return daSq < dbSq;
                return a < b;
            });
        }

        VkPipeline activePipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->SharedPipelineLayout();

        for (uint32_t pbIdx : batchIndices) {
            const PropCullMeta& pb = propCullMeta[pbIdx];
            if (pb.indexCount == 0 || pb.materialIndex >= gpuMaterials.size()) continue;
            const GpuMaterial& mat = gpuMaterials[pb.materialIndex];

            const bool forceNoCull = mat.noCull || camera.debugNoCull;
            VkPipeline desiredPipe = VK_NULL_HANDLE;
            if (passKind == scene::RenderPassKind::Opaque) {
                desiredPipe = forceNoCull ? vkPropOpaqueNoCullPipe : vkPropOpaqueCullBackPipe;
            } else if (passKind == scene::RenderPassKind::AlphaTest) {
                desiredPipe = forceNoCull ? vkPropAlphaTestNoCullPipe : vkPropAlphaTestCullBackPipe;
            } else {
                desiredPipe = mat.additive ? vkPropAdditivePipe : vkPropTranslucentPipe;
            }
            if (desiredPipe == VK_NULL_HANDLE) continue;
            if (desiredPipe != activePipe) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desiredPipe);
                activePipe = desiredPipe;
                ioPipeBinds += 1u;
            }

            PropPushConstants pc{};
            pc.viewProj = viewProj;
            if (pb.entityId != scene::kInvalidIndex &&
                pb.entityId < dynamicEntityActive.size() &&
                dynamicEntityActive[pb.entityId].present) {
                const auto& st = dynamicEntityActive[pb.entityId];
                pc.modelPos = st.modelPos;
                pc.modelQuat = st.modelQuat;
            }
            pc.baseTexIndex = mat.baseTexBindless;
            pc.flags = mat.baseFlags;
            if (camera.debugNoLightmap) {
                pc.flags |= kMatFlagUnlit;
            } else if (pb.useVhv) {
                pc.flags |= kMatFlagPropVhv;
            }
            pc.lightEntryIndex = pbIdx;
            pc.lightCount = std::min<uint32_t>(pb.lightCount, 4u);
            pc.tintAndAlpha = mat.tintAndAlpha;
            pc.alphaTestRef = mat.alphaTestRef;

            vkCmdPushConstants(
                cmd, layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0, sizeof(pc), &pc);
            ioPushBytes += static_cast<uint32_t>(sizeof(pc));

            vkCmdDrawIndexed(cmd, pb.indexCount, 1, pb.firstIndex, 0, 0);
            ioDrawCalls += 1u;
        }
    }

    void DrawTranslucentInterleaved(
        VkCommandBuffer cmd,
        const std::vector<uint32_t>& worldList,
        const std::vector<uint32_t>& propList,
        VkBuffer worldVb,
        VkBuffer worldIb,
        VkBuffer propVb,
        VkBuffer propIb,
        const glm::vec3& refPos,
        const glm::mat4& viewProj,
        const CameraParams& camera,
        uint32_t& ioDrawCalls,
        uint32_t& ioPipeBinds,
        uint32_t& ioPushBytes) {

        auto& items = scratchTranslucentItems;
        items.clear();
        const bool canWorld = (worldVb != VK_NULL_HANDLE && worldIb != VK_NULL_HANDLE);
        const bool canProp = (propVb != VK_NULL_HANDLE && propIb != VK_NULL_HANDLE);
        items.reserve((canWorld ? worldList.size() : 0u) + (canProp ? propList.size() : 0u));
        if (canWorld) {
            for (uint32_t idx : worldList) {
                const auto& b = cullScene.batches[idx];
                glm::vec3 sc = b.sortCenter;
                if (b.entityId != scene::kInvalidIndex && b.entityId < dynamicEntityActive.size() &&
                    dynamicEntityActive[b.entityId].present) {
                    sc = glm::vec3(dynamicEntityActive[b.entityId].modelMatrix * glm::vec4(sc, 1.0f));
                }
                const glm::vec3 d = sc - refPos;
                items.push_back(TranslucentDrawItem{ glm::dot(d, d), idx, false });
            }
        }
        if (canProp) {
            for (uint32_t idx : propList) {
                const auto& pb = propCullMeta[idx];
                glm::vec3 sc = pb.sortCenter;
                if (pb.entityId != scene::kInvalidIndex && pb.entityId < dynamicEntityActive.size() &&
                    dynamicEntityActive[pb.entityId].present) {
                    sc = glm::vec3(dynamicEntityActive[pb.entityId].modelMatrix * glm::vec4(sc, 1.0f));
                }
                const glm::vec3 d = sc - refPos;
                items.push_back(TranslucentDrawItem{ glm::dot(d, d), idx, true });
            }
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
            if (!item.isProp) {
                const scene::DrawBatch& batch = cullScene.batches[item.index];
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
                const glm::mat4 mvp = (batch.entityId != scene::kInvalidIndex &&
                                       batch.entityId < dynamicEntityActive.size() &&
                                       dynamicEntityActive[batch.entityId].present)
                                          ? (viewProj * dynamicEntityActive[batch.entityId].modelMatrix)
                                          : viewProj;
                pc.viewProj = mvp;
                pc.baseTexIndex = mat.baseTexBindless;
                pc.baseTex2Index = mat.baseTex2Bindless;
                pc.lightmapTexIndex = camera.debugNoLightmap ? whiteFallbackBindless : lightmapBindless;
                pc.flags = mat.baseFlags;
                if (camera.debugNoLightmap) pc.flags |= kMatFlagUnlit;
                if (batch.isDisplacement) pc.flags |= kMatFlagDisplacement;
                pc.tintAndAlpha = mat.tintAndAlpha;
                pc.alphaTestRef = mat.alphaTestRef;
                pc.bumpTexIndex = mat.bumpTexBindless;
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(pc), &pc);
                ioPushBytes += static_cast<uint32_t>(sizeof(pc));
                vkCmdDrawIndexed(cmd, batch.indexCount, 1, batch.firstIndex, 0, 0);
            } else {
                const PropCullMeta& pb = propCullMeta[item.index];
                if (pb.indexCount == 0 || pb.materialIndex >= gpuMaterials.size()) continue;
                const GpuMaterial& mat = gpuMaterials[pb.materialIndex];
                if (activeGeo != 1) {
                    vkCmdBindVertexBuffers(cmd, 0, 1, &propVb, &vbOffset);
                    vkCmdBindIndexBuffer(cmd, propIb, 0, VK_INDEX_TYPE_UINT32);
                    activeGeo = 1;
                }
                const VkPipeline pipe = mat.additive ? vkPropAdditivePipe : vkPropTranslucentPipe;
                if (pipe == VK_NULL_HANDLE) continue;
                if (pipe != activePipe) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    activePipe = pipe;
                    ioPipeBinds += 1u;
                }
                PropPushConstants pc{};
                pc.viewProj = viewProj;
                if (pb.entityId != scene::kInvalidIndex &&
                    pb.entityId < dynamicEntityActive.size() &&
                    dynamicEntityActive[pb.entityId].present) {
                    const auto& st = dynamicEntityActive[pb.entityId];
                    pc.modelPos = st.modelPos;
                    pc.modelQuat = st.modelQuat;
                }
                pc.baseTexIndex = mat.baseTexBindless;
                pc.flags = mat.baseFlags;
                if (camera.debugNoLightmap) pc.flags |= kMatFlagUnlit;
                else if (pb.useVhv) pc.flags |= kMatFlagPropVhv;
                pc.lightEntryIndex = item.index;
                pc.lightCount = std::min<uint32_t>(pb.lightCount, 4u);
                pc.tintAndAlpha = mat.tintAndAlpha;
                pc.alphaTestRef = mat.alphaTestRef;
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(pc), &pc);
                ioPushBytes += static_cast<uint32_t>(sizeof(pc));
                vkCmdDrawIndexed(cmd, pb.indexCount, 1, pb.firstIndex, 0, 0);
            }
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
    }

    // 2. Load compiled SPIR-V shaders
    auto worldVs = rhi::vk::LoadSpirvFile(shaderDir / "world_vs.spv");
    auto worldPs = rhi::vk::LoadSpirvFile(shaderDir / "world_ps.spv");
    auto propVs = rhi::vk::LoadSpirvFile(shaderDir / "prop_vs.spv");
    auto propPs = rhi::vk::LoadSpirvFile(shaderDir / "prop_ps.spv");
    auto skyVs = rhi::vk::LoadSpirvFile(shaderDir / "skybox_vs.spv");
    auto skyPs = rhi::vk::LoadSpirvFile(shaderDir / "skybox_ps.spv");
    auto toneVs = rhi::vk::LoadSpirvFile(shaderDir / "tonemap_vs.spv");
    auto tonePs = rhi::vk::LoadSpirvFile(shaderDir / "tonemap_ps.spv");

    if (!worldVs || !worldPs || !propVs || !propPs || !skyVs || !skyPs || !toneVs || !tonePs) {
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

    // 4x MSAA depth target
    {
        rhi::TextureDesc td{};
        td.width = width;
        td.height = height;
        td.format = rhi::TextureFormat::D32Float;
        td.samples = rhi::SampleCount::Count4;
        td.usage = rhi::kTextureUsageDepthAttachment;
        td.registerBindless = false;
        auto r = m_impl->rhi->CreateTexture(td);
        if (!r) { m_impl->DestroyTargets(); return std::unexpected(r.error()); }
        m_impl->depthMsaaTex = *r;
    }

    m_impl->targetWidth = width;
    m_impl->targetHeight = height;
    m_impl->hdrResolveInitialized = false;
    m_impl->hdrMsaaInitialized = false;
    m_impl->depthMsaaInitialized = false;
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
            const uint32_t nLights = std::min<uint32_t>(pb.lightCount, 4u);
            for (uint32_t l = 0; l < nLights; ++l) {
                entry.lightPosType[l] = pb.lights[l].posAndType;
                entry.lightColorConst[l] = pb.lights[l].colorAndConst;
                entry.lightLinQuadStop[l] = pb.lights[l].linQuadStop;
                entry.lightSpotDirRad[l] = pb.lights[l].spotDirRadius;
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

    // 4. Upload all decoded scene textures (preserving full mip chain for frame 0, face 0)
    m_impl->sceneTextures.resize(scene.textures.size());
    std::vector<uint32_t> texBindless(scene.textures.size(), m_impl->whiteFallbackBindless);
    uint32_t uploadedCount = 0;

    for (size_t i = 0; i < scene.textures.size(); ++i) {
        const scene::SceneTexture& st = scene.textures[i];
        if (!st.decoded || st.texture.slices.empty() || st.texture.pixelData.empty()) {
            continue;
        }

        const rhi::TextureFormat vkFmt = MapGpuFormat(st.texture.gpuFormat, st.isSrgb);
        std::vector<rhi::TextureSubresourceUpload> uploads;
        uint32_t maxMip = 0;

        for (const auto& slice : st.texture.slices) {
            if (slice.frame != 0 || slice.face != 0) continue;
            if (slice.dataSize == 0 || slice.dataOffset + slice.dataSize > st.texture.pixelData.size()) continue;
            rhi::TextureSubresourceUpload u{};
            u.mipLevel = slice.mipLevel;
            u.arrayLayer = 0;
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
        td.arrayLayers = 1;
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
        uploadedCount += 1u;
    }

    // 5. Build GPU material table
    m_impl->gpuMaterials.reserve(scene.materials.size());
    for (const scene::SceneMaterial& m : scene.materials) {
        GpuMaterial gm{};
        const bool hasBaseTex =
            m.baseTextureIdx != scene::kInvalidIndex &&
            m.baseTextureIdx < m_impl->sceneTextures.size() &&
            m_impl->sceneTextures[m.baseTextureIdx].IsValid();
        gm.baseTexBindless = hasBaseTex ? texBindless[m.baseTextureIdx] : m_impl->whiteFallbackBindless;
        if (!hasBaseTex) {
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
            if (bFmt == formats::GpuTextureFormat::Rg8Snorm || bFmt == formats::GpuTextureFormat::Bc5) {
                gm.baseFlags |= kMatFlagBumpSnorm;
            }
        } else {
            gm.bumpTexBindless = m_impl->whiteFallbackBindless;
        }

        if (m.shader == formats::ShaderKind::UnlitGeneric ||
            m.shader == formats::ShaderKind::UnlitTwoTexture ||
            m.shader == formats::ShaderKind::Sky ||
            m.shader == formats::ShaderKind::Sprite) {
            gm.baseFlags |= kMatFlagUnlit;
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

        gm.tintAndAlpha = glm::vec4(m.color, m.alpha);
        if (!hasBaseTex && m.shader == formats::ShaderKind::Water) {
            // M7 implements full Water refraction/cubemap; use subtle translucent coastal tint in v0.1.
            gm.tintAndAlpha = glm::vec4(0.08f, 0.14f, 0.18f, 0.78f);
            gm.baseFlags |= kMatFlagUnlit;
        } else if (!hasBaseTex) {
            // Dynamic render targets (e.g. _rt_Camera / dev_combinemonitor) have no VTF on disk.
            gm.tintAndAlpha = glm::vec4(0.06f, 0.09f, 0.11f, m.alpha);
        }
        gm.alphaTestRef = m.alphaTestReference;
        gm.noCull = m.noCull;
        gm.additive = m.additive;
        gm.passKind = m.passKind;
        m_impl->gpuMaterials.push_back(gm);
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

    // 7. Copy lightweight culling metadata (avoid duplicating heavy pixel buffers or prop lighting arrays!)
    m_impl->cullScene.mapName = scene.mapName;
    m_impl->cullScene.usingHdr = scene.usingHdr;
    m_impl->cullScene.batches = scene.batches;
    m_impl->propCullMeta.clear();
    m_impl->propCullMeta.reserve(scene.propBatches.size());
    for (const scene::PropBatch& pb : scene.propBatches) {
        PropCullMeta pm{};
        pm.firstIndex = pb.firstIndex;
        pm.indexCount = pb.indexCount;
        pm.materialIndex = pb.materialIndex;
        pm.passKind = pb.passKind;
        pm.cluster = pb.cluster;
        pm.is3DSkybox = pb.is3DSkybox;
        pm.useVhv = pb.useVhv;
        pm.entityId = pb.entityId;
        pm.bodyPartIndex = pb.bodyPartIndex;
        pm.subModelIndex = pb.subModelIndex;
        pm.bodyPartBase = pb.bodyPartBase;
        pm.bodyPartModelCount = pb.bodyPartModelCount;
        pm.lightCount = pb.lightCount;
        pm.boundsMin = pb.boundsMin;
        pm.boundsMax = pb.boundsMax;
        pm.sortCenter = pb.sortCenter;
        m_impl->propCullMeta.push_back(pm);
    }
    m_impl->dynamicWorldBatchIndices.clear();
    for (uint32_t i = 0; i < static_cast<uint32_t>(scene.batches.size()); ++i) {
        if (scene.batches[i].entityId != scene::kInvalidIndex) {
            m_impl->dynamicWorldBatchIndices.push_back(i);
        }
    }
    uint32_t maxEntId = 0;
    for (const auto& de : scene.dynamicEntities) {
        if (de.entityId == scene::kInvalidIndex) continue;
        maxEntId = std::max(maxEntId, de.entityId + 1u);
    }
    m_impl->dynamicEntityDefaults.assign(maxEntId, DynamicEntityGpuState{});
    for (const auto& de : scene.dynamicEntities) {
        if (de.entityId == scene::kInvalidIndex) continue;
        const math::BasisVectors b = math::QAngleToBasis(de.initialAngles);
        glm::mat4 m(1.0f);
        m[0] = glm::vec4(b.forward, 0.0f);
        m[1] = glm::vec4(b.left, 0.0f);
        m[2] = glm::vec4(b.up, 0.0f);
        m[3] = glm::vec4(de.initialOrigin, 1.0f);
        DynamicEntityGpuState st{};
        st.modelMatrix = m;
        const glm::quat q = glm::normalize(glm::quat_cast(glm::mat3(m)));
        st.modelPos = de.initialOrigin;
        st.modelQuat = glm::vec4(q.x, q.y, q.z, q.w);
        st.visible = de.initialVisible;
        st.bodyGroup = de.initialBodyGroup;
        st.present = true;
        m_impl->dynamicEntityDefaults[de.entityId] = st;
    }
    m_impl->dynamicEntityActive = m_impl->dynamicEntityDefaults;
    m_impl->dirtyDynamicEntities.clear();
    m_impl->dirtyDynamicEntities.reserve(scene.dynamicEntities.size());
    m_impl->skyIsComplete = true;
    for (bool present : m_impl->skyFacePresent) {
        if (!present) {
            m_impl->skyIsComplete = false;
            break;
        }
    }
    m_impl->cullScene.skybox3D = scene.skybox3D;
    m_impl->cullScene.bspPlanes = scene.bspPlanes;
    m_impl->cullScene.bspNodes = scene.bspNodes;
    m_impl->cullScene.leafClusters = scene.leafClusters;
    m_impl->cullScene.worldHeadNode = scene.worldHeadNode;
    m_impl->cullScene.visibility = scene.visibility;
    m_impl->hasScene = true;
    m_initialCamera = scene.initialCamera;

    m_impl->rhi->TrimUploadStaging();
    m_stats.totalBatches = static_cast<uint32_t>(scene.batches.size() + scene.propBatches.size());
    m_stats.uploadedTextures = uploadedCount;
    log::Info("Uploaded scene '{}' to GPU: {} textures, {} materials, {} world batches, {} prop batches ({} vhv, {} bumped faces), lightmap={}x{}",
              scene.mapName, uploadedCount, m_impl->gpuMaterials.size(),
              scene.batches.size(), scene.propBatches.size(),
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
    const FrameGpuQuery* gpuQuery) {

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
    glm::mat4 sky3DViewProj(1.0f);
    scene::FrustumPlanes sky3DFrustum{};
    const scene::FrustumPlanes* sky3DFrustumPtr = nullptr;
    if (m_impl->hasScene && m_impl->cullScene.skybox3D.has_value()) {
        const auto& sky3D = *m_impl->cullScene.skybox3D;
        const float safeScale = (sky3D.scale > 1e-3f) ? sky3D.scale : 16.0f;
        const glm::vec3 skyCamPos = sky3D.origin + (camera.origin / safeScale);
        const glm::mat4 sky3DView = glm::lookAtRH(skyCamPos, skyCamPos + basis.forward, basis.up);
        const glm::mat4 sky3DProj = math::MakePerspectiveVulkanZO(camera.fov43, aspect, 1.0f, 16384.0f);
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
    auto& sky3DPropOpaque = m_impl->scratchSky3DPropOpaque;
    auto& sky3DPropAlphaTest = m_impl->scratchSky3DPropAlphaTest;
    auto& sky3DPropTranslucent = m_impl->scratchSky3DPropTranslucent;
    auto& worldPropOpaque = m_impl->scratchWorldPropOpaque;
    auto& worldPropAlphaTest = m_impl->scratchWorldPropAlphaTest;
    auto& worldPropTranslucent = m_impl->scratchWorldPropTranslucent;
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

        // Collect static world batches into reused scratch vectors (zero heap allocations per frame).
        for (uint32_t i = 0; i < static_cast<uint32_t>(cs.batches.size()); ++i) {
            const scene::DrawBatch& b = cs.batches[i];
            if (b.indexCount == 0 || b.entityId != scene::kInvalidIndex) continue;
            if (b.is3DSkybox) {
                if (!cs.skybox3D.has_value() || camera.debugNoSky3D) continue;
                if (sky3DFrustumPtr && !sky3DFrustumPtr->IntersectsAabb(b.boundsMin, b.boundsMax)) continue;
                if (b.passKind == scene::RenderPassKind::Opaque) vis.sky3DOpaque.push_back(i);
                else if (b.passKind == scene::RenderPassKind::AlphaTest) vis.sky3DAlphaTest.push_back(i);
                else vis.sky3DTranslucent.push_back(i);
                continue;
            }
            if (usePvs && b.cluster >= 0 && !cs.visibility.IsClusterVisible(camCluster, b.cluster)) continue;
            if (!worldFrustum.IntersectsAabb(b.boundsMin, b.boundsMax)) continue;
            if (b.passKind == scene::RenderPassKind::Opaque) vis.worldOpaque.push_back(i);
            else if (b.passKind == scene::RenderPassKind::AlphaTest) vis.worldAlphaTest.push_back(i);
            else vis.worldTranslucent.push_back(i);
        }

        // Restore only previously modified dynamic entity slots, then apply current SimWorld snapshot.
        for (uint32_t id : m_impl->dirtyDynamicEntities) {
            m_impl->dynamicEntityActive[id] = m_impl->dynamicEntityDefaults[id];
        }
        m_impl->dirtyDynamicEntities.clear();
        for (const auto& dt : dynamicTransforms) {
            if (dt.entityId >= m_impl->dynamicEntityActive.size()) continue;
            auto& st = m_impl->dynamicEntityActive[dt.entityId];
            if (!st.present) continue;
            st.modelMatrix = dt.modelMatrix;
            st.visible = dt.visible;
            st.bodyGroup = dt.bodyGroup;
            if (dt.visible) {
                const glm::quat q = glm::quat_cast(glm::mat3(dt.modelMatrix));
                const float qLen2 = glm::dot(q, q);
                const glm::quat qNorm = (qLen2 > 1e-12f) ? (q * (1.0f / std::sqrt(qLen2))) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
                st.modelPos = glm::vec3(dt.modelMatrix[3]);
                st.modelQuat = glm::vec4(qNorm.x, qNorm.y, qNorm.z, qNorm.w);
            }
            if (!st.dirty) {
                st.dirty = true;
                m_impl->dirtyDynamicEntities.push_back(dt.entityId);
            }
        }

        // Collect visible dynamic brush entity batches (world-space transformed AABB culling)
        for (uint32_t bIdx : m_impl->dynamicWorldBatchIndices) {
            const scene::DrawBatch& b = cs.batches[bIdx];
            if (b.indexCount == 0 || b.entityId >= m_impl->dynamicEntityActive.size()) continue;
            const auto& st = m_impl->dynamicEntityActive[b.entityId];
            if (!st.present || !st.visible) continue;
            glm::vec3 wMin{}, wMax{};
            TransformAabb(st.modelMatrix, b.boundsMin, b.boundsMax, wMin, wMax);
            if (b.is3DSkybox) {
                if (camera.debugNoSky3D) continue;
                if (sky3DFrustumPtr && !sky3DFrustumPtr->IntersectsAabb(wMin, wMax)) continue;
                if (b.passKind == scene::RenderPassKind::Opaque) vis.sky3DOpaque.push_back(bIdx);
                else if (b.passKind == scene::RenderPassKind::AlphaTest) vis.sky3DAlphaTest.push_back(bIdx);
                else vis.sky3DTranslucent.push_back(bIdx);
            } else {
                if (!worldFrustum.IntersectsAabb(wMin, wMax)) continue;
                if (b.passKind == scene::RenderPassKind::Opaque) vis.worldOpaque.push_back(bIdx);
                else if (b.passKind == scene::RenderPassKind::AlphaTest) vis.worldAlphaTest.push_back(bIdx);
                else vis.worldTranslucent.push_back(bIdx);
            }
        }

        // Collect visible static and dynamic prop batches (PVS + frustum + SetBodyGroup filtering)
        for (uint32_t i = 0; i < static_cast<uint32_t>(m_impl->propCullMeta.size()); ++i) {
            const PropCullMeta& pb = m_impl->propCullMeta[i];
            if (pb.indexCount == 0) continue;
            glm::vec3 bMin = pb.boundsMin;
            glm::vec3 bMax = pb.boundsMax;
            bool isDynamic = (pb.entityId != scene::kInvalidIndex);
            if (isDynamic) {
                if (pb.entityId >= m_impl->dynamicEntityActive.size()) continue;
                const auto& st = m_impl->dynamicEntityActive[pb.entityId];
                if (!st.present || !st.visible) continue;
                if (pb.bodyPartIndex != scene::kInvalidIndex && pb.bodyPartModelCount > 1u && pb.bodyPartBase > 0u) {
                    const uint32_t activeSub = (st.bodyGroup / pb.bodyPartBase) % pb.bodyPartModelCount;
                    if (activeSub != pb.subModelIndex) continue;
                }
                TransformAabb(st.modelMatrix, pb.boundsMin, pb.boundsMax, bMin, bMax);
            }
            if (pb.is3DSkybox) {
                if (camera.debugNoSky3D) continue;
                if (sky3DFrustumPtr && !sky3DFrustumPtr->IntersectsAabb(bMin, bMax)) continue;
                if (pb.passKind == scene::RenderPassKind::Opaque) sky3DPropOpaque.push_back(i);
                else if (pb.passKind == scene::RenderPassKind::AlphaTest) sky3DPropAlphaTest.push_back(i);
                else sky3DPropTranslucent.push_back(i);
            } else {
                if (!isDynamic && usePvs && pb.cluster >= 0 && !cs.visibility.IsClusterVisible(camCluster, pb.cluster)) continue;
                if (!worldFrustum.IntersectsAabb(bMin, bMax)) continue;
                if (pb.passKind == scene::RenderPassKind::Opaque) worldPropOpaque.push_back(i);
                else if (pb.passKind == scene::RenderPassKind::AlphaTest) worldPropAlphaTest.push_back(i);
                else worldPropTranslucent.push_back(i);
            }
        }
    }

    uint32_t drawCalls = 0;
    uint32_t pipeBinds = 0;
    uint32_t pushBytes = 0;
    const auto tAfterCull = std::chrono::steady_clock::now();
    if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, gpuQuery->pool, gpuQuery->firstQuery, 4u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 0u);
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

    rhi::vk::VkDeviceContext::CmdTransitionImage(
        cmd, depthMsaa.image, VK_IMAGE_ASPECT_DEPTH_BIT,
        m_impl->depthMsaaInitialized ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        m_impl->depthMsaaInitialized ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    m_impl->depthMsaaInitialized = true;

    rhi::vk::VkDeviceContext::CmdTransitionImage(
        cmd, hdrResolve.image, VK_IMAGE_ASPECT_COLOR_BIT,
        m_impl->hdrResolveInitialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        m_impl->hdrResolveInitialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
        m_impl->hdrResolveInitialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    m_impl->hdrResolveInitialized = true;

    const VkDescriptorSet bindlessSet = rhi->BindlessDescriptorSet();
    const VkPipelineLayout layout = rhi->SharedPipelineLayout();
    const VkBuffer vb = rhi->GetVkBuffer(m_impl->vertexBuffer);
    const VkBuffer ib = rhi->GetVkBuffer(m_impl->indexBuffer);
    const VkBuffer pvb = rhi->GetVkBuffer(m_impl->propVertexBuffer);
    const VkBuffer pib = rhi->GetVkBuffer(m_impl->propIndexBuffer);

    // -----------------------------------------------------------------------
    // Single-Pass HDR 4x MSAA Scene Render (World -> 3D Skybox -> 2D Skybox -> Translucent -> Resolve)
    // Strictly disjoint depth ranges eliminate vkCmdClearAttachments(DEPTH) AND prevent boundary
    // ties under LessEqual while hardware early-Z rejects occluded 3D/2D skybox pixels:
    //   Main World: [0.000, 0.899] (or [0.000, 1.000] when no 3D skybox)
    //   3D Skybox:  [0.900, 0.999] (~3.3 bits precision reserved; fine on D32Float, revisit if D24)
    //   2D Skybox:  z = 1.000 (clipPos.xyww, LessEqual, depthWrite=false)
    // -----------------------------------------------------------------------
    const bool hasSky3DDraws =
        !camera.debugNoSky3D && m_impl->hasScene &&
        (!vis.sky3DOpaque.empty() || !vis.sky3DAlphaTest.empty() || !vis.sky3DTranslucent.empty() ||
         !sky3DPropOpaque.empty() || !sky3DPropAlphaTest.empty() || !sky3DPropTranslucent.empty());

    glm::vec3 skyRef = camera.origin;
    if (m_impl->hasScene && m_impl->cullScene.skybox3D.has_value()) {
        const float safeScale = (m_impl->cullScene.skybox3D->scale > 1e-3f) ? m_impl->cullScene.skybox3D->scale : 16.0f;
        skyRef = m_impl->cullScene.skybox3D->origin + (camera.origin / safeScale);
    }

    auto setDepthRangeViewport = [&](float minDepth, float maxDepth) {
        VkViewport vp{};
        vp.x = 0.0f;
        vp.y = static_cast<float>(target.height);
        vp.width = static_cast<float>(target.width);
        vp.height = -static_cast<float>(target.height);
        vp.minDepth = minDepth;
        vp.maxDepth = maxDepth;
        vkCmdSetViewport(cmd, 0, 1, &vp);
    };

    auto drawSky2D = [&]() {
        if (!m_impl->hasScene) return;
        setDepthRangeViewport(0.0f, 1.0f);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_impl->vkSkyboxPipe);
        pipeBinds += 1u;
        for (uint32_t face = 0; face < 6u; ++face) {
            if (!m_impl->skyFacePresent[face]) continue;
            SkyPushConstants spc{};
            spc.viewProj = sky2DViewProj;
            spc.faceTexIndex = m_impl->skyFaceBindless[face];
            spc.faceIndex = face;
            spc.hdrMode = m_impl->skyFaceHdrMode[face];
            spc.vScale = m_impl->skyFaceVScale[face];
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(spc), &spc);
            pushBytes += static_cast<uint32_t>(sizeof(spc));
            vkCmdDraw(cmd, 6, 1, 0, 0);
            drawCalls += 1u;
        }
    };

    std::chrono::steady_clock::time_point tAfterPass1{};
    std::chrono::steady_clock::time_point tAfterPass2{};
    {
        VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        colorAtt.imageView = hdrMsaa.view;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        colorAtt.resolveImageView = hdrResolve.view;
        colorAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = (m_impl->hasScene && m_impl->skyIsComplete)
                              ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                              : VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAtt.clearValue.color = { { 0.04f, 0.06f, 0.10f, 1.0f } };

        VkRenderingAttachmentInfo depthAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        depthAtt.imageView = depthMsaa.view;
        depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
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

        // 1. Main World Opaque + AlphaTest in [0.000, 0.899] (fills depth front-to-back first!)
        const float worldMaxDepth = hasSky3DDraws ? 0.899f : 1.0f;
        setDepthRangeViewport(0.0f, worldMaxDepth);
        if (m_impl->hasScene) {
            if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE) {
                const VkDeviceSize vbOffset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vbOffset);
                vkCmdBindIndexBuffer(cmd, ib, 0, VK_INDEX_TYPE_UINT32);
                m_impl->DrawBatchList(cmd, vis.worldOpaque, worldViewProj, camera.origin, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes);
                m_impl->DrawBatchList(cmd, vis.worldAlphaTest, worldViewProj, camera.origin, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes);
            }
            if (pvb != VK_NULL_HANDLE && pib != VK_NULL_HANDLE &&
                (!worldPropOpaque.empty() || !worldPropAlphaTest.empty())) {
                const VkDeviceSize vbOffset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &pvb, &vbOffset);
                vkCmdBindIndexBuffer(cmd, pib, 0, VK_INDEX_TYPE_UINT32);
                m_impl->DrawPropBatchList(cmd, worldPropOpaque, worldViewProj, camera.origin, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes);
                m_impl->DrawPropBatchList(cmd, worldPropAlphaTest, worldViewProj, camera.origin, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes);
            }
        }

        // Approximate intra-pass timestamp split: query 1 sits inside dynamic rendering so
        // pipelined/TBDR GPUs may overlap adjacent draws; p1 also includes image transitions/clears
        // and p3 includes resolve/target transitions.
        tAfterPass1 = std::chrono::steady_clock::now();
        if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 1u);
        }

        // 2. 3D Skybox Opaque + AlphaTest in [0.900, 0.999] (early-Z rejects pixels behind Main World!)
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
            if (pvb != VK_NULL_HANDLE && pib != VK_NULL_HANDLE &&
                (!sky3DPropOpaque.empty() || !sky3DPropAlphaTest.empty())) {
                const VkDeviceSize vbOffset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &pvb, &vbOffset);
                vkCmdBindIndexBuffer(cmd, pib, 0, VK_INDEX_TYPE_UINT32);
                m_impl->DrawPropBatchList(cmd, sky3DPropOpaque, sky3DViewProj, skyRef, scene::RenderPassKind::Opaque, camera, drawCalls, pipeBinds, pushBytes);
                m_impl->DrawPropBatchList(cmd, sky3DPropAlphaTest, sky3DViewProj, skyRef, scene::RenderPassKind::AlphaTest, camera, drawCalls, pipeBinds, pushBytes);
            }
        }

        // 3. 2D Skybox at z=1.0 (early-Z rejects pixels occluded by Main World AND 3D Skybox!)
        drawSky2D();

        // 4. Translucent (3D Skybox in [0.900, 0.999], then Main World in [0.000, worldMaxDepth])
        if (hasSky3DDraws && (!vis.sky3DTranslucent.empty() || !sky3DPropTranslucent.empty())) {
            setDepthRangeViewport(0.900f, 0.999f);
            m_impl->DrawTranslucentInterleaved(
                cmd, vis.sky3DTranslucent, sky3DPropTranslucent,
                vb, ib, pvb, pib, skyRef, sky3DViewProj, camera, drawCalls, pipeBinds, pushBytes);
        }

        if (m_impl->hasScene && (!vis.worldTranslucent.empty() || !worldPropTranslucent.empty())) {
            setDepthRangeViewport(0.0f, worldMaxDepth);
            m_impl->DrawTranslucentInterleaved(
                cmd, vis.worldTranslucent, worldPropTranslucent,
                vb, ib, pvb, pib, camera.origin, worldViewProj, camera, drawCalls, pipeBinds, pushBytes);
        }

        vkCmdEndRendering(cmd);
    }
    tAfterPass2 = std::chrono::steady_clock::now();
    if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 2u);
    }

    // Transition resolved HDR texture for sampling in tonemap pass
    rhi::vk::VkDeviceContext::CmdTransitionImage(
        cmd, hdrResolve.image, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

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
        tpc.mode = m_impl->hasScene ? 0u : 1u;
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(tpc), &tpc);
        pushBytes += static_cast<uint32_t>(sizeof(tpc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        drawCalls += 1u;

        vkCmdEndRendering(cmd);
    }
    if (gpuQuery && gpuQuery->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpuQuery->pool, gpuQuery->firstQuery + 3u);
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
    m_stats.visibleSky3D = static_cast<uint32_t>(
        vis.sky3DOpaque.size() + vis.sky3DAlphaTest.size() + vis.sky3DTranslucent.size() +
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
