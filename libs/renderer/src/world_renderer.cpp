#include "slw/renderer/renderer.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/mat4x4.hpp>

#include <algorithm>
#include <array>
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

struct WorldPushConstants {
    glm::mat4 viewProj{ 1.0f };
    uint32_t baseTexIndex = 0;
    uint32_t baseTex2Index = 0;
    uint32_t lightmapTexIndex = 0;
    uint32_t flags = 0;
    glm::vec4 tintAndAlpha{ 1.0f, 1.0f, 1.0f, 1.0f };
    float alphaTestRef = 0.5f;
    float _pad0 = 0.0f;
    float _pad1 = 0.0f;
    float _pad2 = 0.0f;
};
static_assert(sizeof(WorldPushConstants) == 112);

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

    // Pipelines
    rhi::PipelineHandle skyboxPipe{};
    rhi::PipelineHandle worldOpaqueCullBackPipe{};
    rhi::PipelineHandle worldOpaqueNoCullPipe{};
    rhi::PipelineHandle worldAlphaTestCullBackPipe{};
    rhi::PipelineHandle worldAlphaTestNoCullPipe{};
    rhi::PipelineHandle worldTranslucentPipe{};
    rhi::PipelineHandle worldAdditivePipe{};
    rhi::PipelineHandle tonemapPipe{};

    // Fallback 1x1 white linear texture
    rhi::TextureHandle whiteFallbackTex{};
    uint32_t whiteFallbackBindless = 0;

    // Offscreen HDR 4x MSAA + 1x resolve + 4x depth targets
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
    rhi::TextureHandle lightmapTex{};
    uint32_t lightmapBindless = 0;
    std::vector<rhi::TextureHandle> sceneTextures;
    std::vector<GpuMaterial> gpuMaterials;
    std::array<uint32_t, 6> skyFaceBindless{};
    std::array<bool, 6> skyFacePresent{};
    std::array<uint32_t, 6> skyFaceHdrMode{};
    std::array<float, 6> skyFaceVScale{};
    bool skyIsHdr = false;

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
        gpuMaterials.clear();
        skyFaceBindless.fill(whiteFallbackBindless);
        skyFacePresent.fill(false);
        skyFaceHdrMode.fill(0u);
        skyFaceVScale.fill(1.0f);
        skyIsHdr = false;
        lightmapBindless = whiteFallbackBindless;
        indexCount = 0;
        hasScene = false;
        cullScene = {};
    }

    void DestroyPipelines() {
        if (!rhi) return;
        auto kill = [&](rhi::PipelineHandle& p) {
            if (p.IsValid()) { rhi->DestroyPipeline(p); p = {}; }
        };
        kill(skyboxPipe);
        kill(worldOpaqueCullBackPipe);
        kill(worldOpaqueNoCullPipe);
        kill(worldAlphaTestCullBackPipe);
        kill(worldAlphaTestNoCullPipe);
        kill(worldTranslucentPipe);
        kill(worldAdditivePipe);
        kill(tonemapPipe);
    }

    void DrawBatchList(
        VkCommandBuffer cmd,
        std::vector<uint32_t> batchIndices,
        const glm::mat4& viewProj,
        scene::RenderPassKind passKind,
        const CameraParams& camera,
        uint32_t& ioDrawCalls) {

        if (batchIndices.empty()) return;

        // Group opaque/alpha-test batches by pipeline variant (CullBack vs NoCull) to minimize binds.
        // Translucent batches remain strictly back-to-front sorted.
        if (passKind != scene::RenderPassKind::Translucent) {
            std::stable_sort(batchIndices.begin(), batchIndices.end(), [&](uint32_t a, uint32_t b) {
                const bool aNoCull = camera.debugNoCull ||
                    (cullScene.batches[a].materialIndex < gpuMaterials.size() &&
                     gpuMaterials[cullScene.batches[a].materialIndex].noCull);
                const bool bNoCull = camera.debugNoCull ||
                    (cullScene.batches[b].materialIndex < gpuMaterials.size() &&
                     gpuMaterials[cullScene.batches[b].materialIndex].noCull);
                return aNoCull < bNoCull;
            });
        }

        VkPipeline activePipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->SharedPipelineLayout();

        for (uint32_t bIdx : batchIndices) {
            const scene::DrawBatch& batch = cullScene.batches[bIdx];
            if (batch.indexCount == 0 || batch.materialIndex >= gpuMaterials.size()) continue;
            const GpuMaterial& mat = gpuMaterials[batch.materialIndex];

            const bool forceNoCull = mat.noCull || camera.debugNoCull;
            rhi::PipelineHandle desiredHandle{};
            if (passKind == scene::RenderPassKind::Opaque) {
                desiredHandle = forceNoCull ? worldOpaqueNoCullPipe : worldOpaqueCullBackPipe;
            } else if (passKind == scene::RenderPassKind::AlphaTest) {
                desiredHandle = forceNoCull ? worldAlphaTestNoCullPipe : worldAlphaTestCullBackPipe;
            } else {
                desiredHandle = mat.additive ? worldAdditivePipe : worldTranslucentPipe;
            }

            const VkPipeline desiredPipe = rhi->GetVkPipeline(desiredHandle);
            if (desiredPipe == VK_NULL_HANDLE) continue;
            if (desiredPipe != activePipe) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desiredPipe);
                activePipe = desiredPipe;
            }

            WorldPushConstants pc{};
            pc.viewProj = viewProj;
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

            vkCmdPushConstants(
                cmd, layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0, sizeof(pc), &pc);

            vkCmdDrawIndexed(cmd, batch.indexCount, 1, batch.firstIndex, 0, 0);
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

    // 2. Load compiled SPIR-V shaders
    auto worldVs = rhi::vk::LoadSpirvFile(shaderDir / "world_vs.spv");
    auto worldPs = rhi::vk::LoadSpirvFile(shaderDir / "world_ps.spv");
    auto skyVs = rhi::vk::LoadSpirvFile(shaderDir / "skybox_vs.spv");
    auto skyPs = rhi::vk::LoadSpirvFile(shaderDir / "skybox_ps.spv");
    auto toneVs = rhi::vk::LoadSpirvFile(shaderDir / "tonemap_vs.spv");
    auto tonePs = rhi::vk::LoadSpirvFile(shaderDir / "tonemap_ps.spv");

    if (!worldVs || !worldPs || !skyVs || !skyPs || !toneVs || !tonePs) {
        Shutdown();
        return MakeError(ErrorCode::IoError, "Missing compiled SPIR-V shaders in '{}'", shaderDir.string());
    }

    // 3. Vertex layout matching slw::scene::WorldVertex (44 bytes)
    const std::vector<rhi::VertexBindingDesc> worldBindings = {
        { 0, static_cast<uint32_t>(sizeof(scene::WorldVertex)) }
    };
    const std::vector<rhi::VertexAttributeDesc> worldAttrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, position)),   rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, normal)),     rhi::VertexFormat::Float3 },
        { 2, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, baseUv)),     rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, lightmapUv)), rhi::VertexFormat::Float2 },
        { 4, 0, static_cast<uint32_t>(offsetof(scene::WorldVertex, blendAlpha)), rhi::VertexFormat::Float1 },
    };

    auto makeWorldPipe = [&](rhi::CullMode cull, bool depthWrite, rhi::BlendMode blend, bool a2c) -> Result<rhi::PipelineHandle> {
        rhi::GraphicsPipelineDesc d{};
        d.vertexSpirv = *worldVs;
        d.fragmentSpirv = *worldPs;
        d.vertexBindings = worldBindings;
        d.vertexAttributes = worldAttrs;
        d.colorFormat = rhi::TextureFormat::Rgba16Float;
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

    auto assignPipe = [&](rhi::PipelineHandle& dst, Result<rhi::PipelineHandle> res) -> VoidResult {
        if (!res) return std::unexpected(res.error());
        dst = *res;
        return {};
    };

    if (auto r = assignPipe(m_impl->worldOpaqueCullBackPipe, makeWorldPipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->worldOpaqueNoCullPipe, makeWorldPipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->worldAlphaTestCullBackPipe, makeWorldPipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->worldAlphaTestNoCullPipe, makeWorldPipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->worldTranslucentPipe, makeWorldPipe(rhi::CullMode::None, false, rhi::BlendMode::AlphaBlend, false)); !r) { Shutdown(); return r; }
    if (auto r = assignPipe(m_impl->worldAdditivePipe, makeWorldPipe(rhi::CullMode::None, false, rhi::BlendMode::Additive, false)); !r) { Shutdown(); return r; }

    // 4. 2D Skybox pipeline (4x MSAA HDR, no depth)
    {
        rhi::GraphicsPipelineDesc d{};
        d.vertexSpirv = *skyVs;
        d.fragmentSpirv = *skyPs;
        d.colorFormat = rhi::TextureFormat::Rgba16Float;
        d.depthFormat = rhi::TextureFormat::D32Float;
        d.samples = rhi::SampleCount::Count4;
        d.cullMode = rhi::CullMode::None;
        d.depthTestEnable = false;
        d.depthWriteEnable = false;
        if (auto r = assignPipe(m_impl->skyboxPipe, rhi.CreateGraphicsPipeline(d)); !r) { Shutdown(); return r; }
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
        if (auto r = assignPipe(m_impl->tonemapPipe, rhi.CreateGraphicsPipeline(d)); !r) { Shutdown(); return r; }
    }

    // Create initial targets matching current swapchain size (if non-zero)
    if (rhi.SwapchainWidth() > 0 && rhi.SwapchainHeight() > 0) {
        if (auto r = ResizeTargets(rhi.SwapchainWidth(), rhi.SwapchainHeight()); !r) {
            Shutdown();
            return r;
        }
    }

    log::Info("WorldRenderer initialized (HDR RGBA16F, 4x MSAA, alpha-to-coverage)");
    return {};
}

void WorldRenderer::Shutdown() {
    if (!m_impl || !m_impl->rhi) return;
    m_impl->rhi->WaitIdle();
    m_impl->DestroySceneResources();
    m_impl->DestroyTargets();
    m_impl->DestroyPipelines();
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
        td.format = rhi::TextureFormat::Rgba16Float;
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
        td.format = rhi::TextureFormat::Rgba16Float;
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

    // 7. Copy lightweight culling metadata (avoid duplicating heavy pixel buffers!)
    m_impl->cullScene.mapName = scene.mapName;
    m_impl->cullScene.usingHdr = scene.usingHdr;
    m_impl->cullScene.batches = scene.batches;
    m_impl->cullScene.skybox3D = scene.skybox3D;
    m_impl->cullScene.bspPlanes = scene.bspPlanes;
    m_impl->cullScene.bspNodes = scene.bspNodes;
    m_impl->cullScene.leafClusters = scene.leafClusters;
    m_impl->cullScene.worldHeadNode = scene.worldHeadNode;
    m_impl->cullScene.visibility = scene.visibility;
    m_impl->hasScene = true;
    m_initialCamera = scene.initialCamera;

    m_stats.totalBatches = static_cast<uint32_t>(scene.batches.size());
    m_stats.uploadedTextures = uploadedCount;
    log::Info("Uploaded scene '{}' to GPU: {} textures, {} materials, {} batches, lightmap={}x{}",
              scene.mapName, uploadedCount, m_impl->gpuMaterials.size(),
              scene.batches.size(), scene.lightmapAtlas.width, scene.lightmapAtlas.height);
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
    float exposure) {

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
    scene::VisibleBatchLists vis{};
    if (m_impl->hasScene) {
        if (camera.debugNoPvs) {
            // Bypass PVS visibility check only; keep frustum culling and translucent sorting intact.
            const auto savedVis = std::move(m_impl->cullScene.visibility);
            m_impl->cullScene.visibility = {};
            vis = m_impl->cullScene.CollectVisibleBatches(camera.origin, worldFrustum, sky3DFrustumPtr);
            m_impl->cullScene.visibility = std::move(savedVis);
        } else {
            vis = m_impl->cullScene.CollectVisibleBatches(camera.origin, worldFrustum, sky3DFrustumPtr);
        }
    }

    uint32_t drawCalls = 0;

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

    // -----------------------------------------------------------------------
    // Pass 1: 2D Skybox + 3D Skybox into 4x MSAA HDR target
    // -----------------------------------------------------------------------
    {
        VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        colorAtt.imageView = hdrMsaa.view;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAtt.clearValue.color = { { 0.04f, 0.06f, 0.10f, 1.0f } };

        VkRenderingAttachmentInfo depthAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        depthAtt.imageView = depthMsaa.view;
        depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depthAtt.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { target.width, target.height } };
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &colorAtt;
        ri.pDepthAttachment = &depthAtt;

        vkCmdBeginRendering(cmd, &ri);
        rhi::vk::VkDeviceContext::CmdSetNegativeYViewportAndScissor(cmd, target.width, target.height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindlessSet, 0, nullptr);

        // 2D Skybox (6 inward faces)
        if (m_impl->hasScene) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rhi->GetVkPipeline(m_impl->skyboxPipe));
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
                vkCmdDraw(cmd, 6, 1, 0, 0);
                drawCalls += 1u;
            }
        }

        // 3D Skybox geometry (if present)
        if (!camera.debugNoSky3D && m_impl->hasScene && vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE &&
            (!vis.sky3DOpaque.empty() || !vis.sky3DAlphaTest.empty() || !vis.sky3DTranslucent.empty())) {
            const VkDeviceSize vbOffset = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vbOffset);
            vkCmdBindIndexBuffer(cmd, ib, 0, VK_INDEX_TYPE_UINT32);

            m_impl->DrawBatchList(cmd, vis.sky3DOpaque, sky3DViewProj, scene::RenderPassKind::Opaque, camera, drawCalls);
            m_impl->DrawBatchList(cmd, vis.sky3DAlphaTest, sky3DViewProj, scene::RenderPassKind::AlphaTest, camera, drawCalls);
            m_impl->DrawBatchList(cmd, vis.sky3DTranslucent, sky3DViewProj, scene::RenderPassKind::Translucent, camera, drawCalls);
        }

        vkCmdEndRendering(cmd);
    }

    // Explicit Vulkan 1.3 execution + memory barriers between separate dynamic rendering passes:
    //   hdrMsaa:   RAW (Pass 1 STORE -> Pass 2 LOAD + resolve)
    //   depthMsaa: WAW (Pass 1 STORE -> Pass 2 CLEAR/WRITE)
    {
        VkImageMemoryBarrier2 barriers[2]{};
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        barriers[0].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barriers[0].srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barriers[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barriers[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barriers[0].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barriers[0].image = hdrMsaa.image;
        barriers[0].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

        barriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        barriers[1].srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        barriers[1].srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barriers[1].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        barriers[1].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barriers[1].oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        barriers[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        barriers[1].image = depthMsaa.image;
        barriers[1].subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };

        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = barriers;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // -----------------------------------------------------------------------
    // Pass 2: Main World (clear depth, preserve skybox color) + MSAA Resolve
    // -----------------------------------------------------------------------
    {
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
        rhi::vk::VkDeviceContext::CmdSetNegativeYViewportAndScissor(cmd, target.width, target.height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindlessSet, 0, nullptr);

        if (m_impl->hasScene && vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE) {
            const VkDeviceSize vbOffset = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vbOffset);
            vkCmdBindIndexBuffer(cmd, ib, 0, VK_INDEX_TYPE_UINT32);

            m_impl->DrawBatchList(cmd, vis.worldOpaque, worldViewProj, scene::RenderPassKind::Opaque, camera, drawCalls);
            m_impl->DrawBatchList(cmd, vis.worldAlphaTest, worldViewProj, scene::RenderPassKind::AlphaTest, camera, drawCalls);
            m_impl->DrawBatchList(cmd, vis.worldTranslucent, worldViewProj, scene::RenderPassKind::Translucent, camera, drawCalls);
        }

        vkCmdEndRendering(cmd);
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
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rhi->GetVkPipeline(m_impl->tonemapPipe));

        TonemapPushConstants tpc{};
        tpc.hdrTextureIndex = m_impl->hdrResolveBindless;
        tpc.exposure = exposure;
        tpc.mode = m_impl->hasScene ? 0u : 1u;
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(tpc), &tpc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        drawCalls += 1u;

        vkCmdEndRendering(cmd);
    }

    rhi::vk::VkDeviceContext::CmdTransitionImage(
        cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, target.finalLayout,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_NONE, 0);

    m_stats.visibleWorldOpaque = static_cast<uint32_t>(vis.worldOpaque.size());
    m_stats.visibleWorldAlphaTest = static_cast<uint32_t>(vis.worldAlphaTest.size());
    m_stats.visibleWorldTranslucent = static_cast<uint32_t>(vis.worldTranslucent.size());
    m_stats.visibleSky3D = static_cast<uint32_t>(
        vis.sky3DOpaque.size() + vis.sky3DAlphaTest.size() + vis.sky3DTranslucent.size());
    m_stats.drawCalls = drawCalls;
    return {};
}

} // namespace slw::renderer
