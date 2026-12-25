#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/entity.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/scene/skeleton_pose.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>

namespace slw::renderer {

struct CameraParams {
    glm::vec3 origin{ 0.0f, 0.0f, 0.0f };
    glm::vec3 angles{ 0.0f, 0.0f, 0.0f }; // Source QAngle: (pitch, yaw, roll) in degrees
    float fov43 = 75.0f;                  // Source 4:3 horizontal FOV in degrees
    float zNear = 4.0f;
    float zFar = 32768.0f;
    bool debugNoCull = false;
    bool debugNoPvs = false;
    bool debugNoSky3D = false;
    bool debugNoLightmap = false;
};

// Target surface passed to RecordFrame().
// Stage/access contract: initialLayout is transitioned from COLOR_ATTACHMENT_OUTPUT (access 0)
// and finalLayout is transitioned to NONE (access 0), matching UNDEFINED -> PRESENT_SRC_KHR or
// fence-synchronized offscreen capture targets.
struct RenderTargetView {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
    VkImageLayout initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
};

struct DynamicDrawTransform {
    uint32_t entityId = 0;
    glm::mat4 modelMatrix{ 1.0f };
    bool visible = true;
    uint32_t bodyGroup = 0;
    uint32_t templateEntityId = scene::kInvalidIndex;
};

struct DynamicSpriteState {
    uint32_t entityId = 0;
    glm::vec3 worldPos{ 0.0f };
    glm::vec3 color{ 1.0f }; // sRGB 0..1
    float alpha = 1.0f;
    float scale = 1.0f;
    bool visible = true;
    int32_t renderMode = 5;
};

struct DynamicLightState {
    glm::vec3 position{ 0.0f };
    glm::vec3 direction{ 0.0f, 0.0f, -1.0f }; // Normalized dir FROM light (Spot) or TO light (Directional)
    glm::vec3 linearColor{ 1.0f };
    float intensity = 0.0f;
    float radius = 256.0f;
    uint8_t kind = 0; // 0=Point, 1=Spot, 2=Directional
    uint32_t flags = 0;
    float constantAttn = 0.0f;
    float linearAttn = 0.0f;
    float quadraticAttn = 1.0f;
    float stopDot = 0.0f;
    float stopDot2 = 0.0f;
};

struct FogRenderState {
    bool enabled = false;
    bool blend = false;
    bool radial = false;
    glm::vec3 color{ 0.7f, 0.75f, 0.8f };  // sRGB 0..1
    glm::vec3 color2{ 1.0f, 1.0f, 1.0f };  // sRGB 0..1
    glm::vec3 dir{ 1.0f, 0.0f, 0.0f };
    float start = 512.0f;
    float end = 20000.0f;
    float maxDensity = 1.0f;
    float farZ = -1.0f;
};

struct TonemapRenderState {
    bool autoExposure = false; // When true, TonemapPushConstants::exposure multiplies computed auto-exposure.
    float autoExposureMin = 0.5f;
    float autoExposureMax = 2.0f;
    float tonemapRate = 1.0f;
    float bloomScale = 1.0f;
    float keyValue = 0.18f;
    bool resetExposure = false;
};

struct DynamicAnimState {
    uint32_t entityId = 0;
    uint32_t skeletonIndex = scene::kInvalidIndex;
    scene::AnimEvalParams eval{};
};

struct AtmosphereParams {
    float timeSeconds = 0.0f;
    float deltaTimeSeconds = 0.0f;
    bool hasFogOverride = false;
    FogRenderState fog{};
    TonemapRenderState tonemap{};
    std::span<const DynamicSpriteState> sprites{};
    bool hasLightsOverride = false; // When true, replaces scene.dynamicLights even if lights is empty
    std::span<const DynamicLightState> lights{};
    std::span<const DynamicAnimState> anims{};
    bool debugClusters = false;
};

struct RendererStats {
    uint32_t totalBatches = 0;
    uint32_t visibleWorldOpaque = 0;
    uint32_t visibleWorldAlphaTest = 0;
    uint32_t visibleWorldTranslucent = 0;
    uint32_t visibleWater = 0;
    uint32_t visibleSprites = 0;
    uint32_t visibleSky3D = 0;
    uint32_t visibleProps = 0;
    uint32_t drawCalls = 0;
    uint32_t pipelineBinds = 0;
    uint32_t pushConstantBytes = 0;
    uint32_t uploadedTextures = 0;
    uint32_t uploadedCubemaps = 0;
    double cpuCullMs = 0.0;
    double cpuPass1Ms = 0.0;
    double cpuPass2Ms = 0.0;
    double cpuPass3Ms = 0.0;
    double cpuTotalRecordMs = 0.0;
};

struct FrameGpuQuery {
    VkQueryPool pool = VK_NULL_HANDLE;
    // Needs 7 consecutive timestamp slots:
    //   [0] start (before light upload + cluster build/cull)
    //   [1] afterClusterCull
    //   [2] afterPlanarRefl
    //   [3] afterPassAWorldOpq (intra-pass split)
    //   [4] afterPassASkyAndResolve
    //   [5] afterPassBWaterTransResolve
    //   [6] afterExposureAndTonemap
    uint32_t firstQuery = 0;
};

// M3 static world renderer (Spec v3.1 Section 7.3):
//   1. 2D Skybox (6-face inward cube, rotation-only viewProj)
//   2. 3D Skybox (sky_camera scaled view, depth tested)
//   3. Barrier + depth clear (preserving skybox color)
//   4. World Opaque -> Alpha-Test (4x MSAA alpha-to-coverage) -> Translucent (back-to-front)
//   5. 4x MSAA HDR (RGBA16F) -> 1x resolved HDR (RGBA16F)
//   6. ACES filmic Tonemap -> target (matching swapchain format)
//
// Note: Call ResizeTargets() before BeginFrame() whenever the output size changes.
// RecordFrame() never calls vkDeviceWaitIdle() or reallocates GPU targets mid-frame.
class WorldRenderer {
public:
    WorldRenderer();
    ~WorldRenderer();

    WorldRenderer(const WorldRenderer&) = delete;
    WorldRenderer& operator=(const WorldRenderer&) = delete;

    [[nodiscard]] VoidResult Initialize(
        rhi::vk::VkDeviceContext& rhi,
        const std::filesystem::path& shaderDir);
    void Shutdown();

    [[nodiscard]] VoidResult ResizeTargets(uint32_t width, uint32_t height);

    // Uploads a CPU-built WorldScene IR to GPU memory (unloads any previous scene cleanly).
    [[nodiscard]] VoidResult UploadScene(const scene::WorldScene& scene);
    void UnloadScene();

    [[nodiscard]] VoidResult RecordFrame(
        VkCommandBuffer cmd,
        const RenderTargetView& target,
        const CameraParams& camera,
        float exposure,
        std::span<const DynamicDrawTransform> dynamicTransforms = {},
        const FrameGpuQuery* gpuQuery = nullptr,
        const AtmosphereParams* atmosphere = nullptr);

    [[nodiscard]] const RendererStats& LastStats() const noexcept { return m_stats; }
    [[nodiscard]] const std::optional<formats::ResolvedCamera>& InitialCamera() const noexcept {
        return m_initialCamera;
    }

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
    RendererStats m_stats{};
    std::optional<formats::ResolvedCamera> m_initialCamera;
};

} // namespace slw::renderer
