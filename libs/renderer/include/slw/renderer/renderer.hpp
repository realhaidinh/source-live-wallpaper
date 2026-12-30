#pragma once
#include "slw/physics/rope.hpp"

#include "slw/core/config.hpp"
#include "slw/core/error.hpp"
#include "slw/core/map_override.hpp"
#include "slw/formats/entity.hpp"
#include "slw/rhi/device.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/scene/skeleton_pose.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>

namespace slw {
class ThreadPool;
}

namespace slw::renderer {

struct CameraParams {
    glm::vec3 origin{ 0.0f, 0.0f, 0.0f };
    glm::vec3 angles{ 0.0f, 0.0f, 0.0f }; // Source QAngle: (pitch, yaw, roll) in degrees
    float fov43 = 75.0f;                  // Source 4:3 horizontal FOV in degrees
    float z_near = 4.0f;
    float z_far = 32768.0f;
    bool debug_no_cull = false;
    bool debug_no_pvs = false;
    bool debug_no_sky3d = false;
    bool debug_no_lightmap = false;
};

// Target surface passed to record_frame().
// Stage/access contract: initial_layout is transitioned from COLOR_ATTACHMENT_OUTPUT (access 0)
// and final_layout is transitioned to NONE (access 0), matching Undefined -> PresentSrc or
// fence-synchronized offscreen capture targets.
struct RenderTargetView {
    rhi::TextureHandle texture{};
    uint32_t width = 0;
    uint32_t height = 0;
    rhi::ImageLayout initial_layout = rhi::ImageLayout::Undefined;
    rhi::ImageLayout final_layout = rhi::ImageLayout::PresentSrc;
};

struct DynamicDrawTransform {
    uint32_t entity_id = 0;
    glm::mat4 model_matrix{ 1.0f };
    bool visible = true;
    uint32_t body_group = 0;
    uint32_t template_entity_id = scene::k_invalid_index;
};

struct DynamicSpriteState {
    uint32_t entity_id = 0;
    glm::vec3 world_pos{ 0.0f };
    glm::vec3 color{ 1.0f }; // sRGB 0..1
    float alpha = 1.0f;
    float scale = 1.0f;
    bool visible = true;
    int32_t render_mode = 5;
};

inline constexpr uint16_t k_particle_render_flag_additive = 1u << 0u;
inline constexpr uint16_t k_particle_render_flag_ribbon = 1u << 1u;
inline constexpr uint16_t k_particle_render_flag_world_aligned = 1u << 2u;
inline constexpr uint16_t k_particle_render_flag_sky3d = 1u << 3u;

struct DynamicParticleState {
    glm::vec3 pos{ 0.0f };
    glm::vec3 end{ 0.0f }; // ribbon end point or unit quad normal when world-aligned
    glm::vec3 color{ 1.0f }; // linear RGB
    float alpha = 1.0f;
    float size = 1.0f;
    float rot = 0.0f; // radians
    glm::vec4 uv_rect{ 0.0f, 0.0f, 1.0f, 1.0f }; // (u0, v0, u1, v1)
    uint32_t material_index = scene::k_invalid_index;
    uint16_t frame_index = 0u;
    uint16_t flags = 0u;
};

struct DynamicLightState {
    glm::vec3 position{ 0.0f };
    glm::vec3 direction{ 0.0f, 0.0f, -1.0f }; // Normalized dir FROM light (Spot) or TO light (Directional)
    glm::vec3 linear_color{ 1.0f };
    float intensity = 0.0f;
    float radius = 256.0f;
    uint8_t kind = 0; // 0=Point, 1=Spot, 2=Directional
    uint32_t flags = 0;
    float constant_attn = 0.0f;
    float linear_attn = 0.0f;
    float quadratic_attn = 1.0f;
    float stop_dot = 0.0f;
    float stop_dot2 = 0.0f;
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
    float max_density = 1.0f;
    float far_z = -1.0f;
};

struct TonemapRenderState {
    bool auto_exposure = false; // When true, TonemapPushConstants::exposure multiplies computed auto-exposure.
    float auto_exposure_min = 0.5f;
    float auto_exposure_max = 2.0f;
    float tonemap_rate = 1.0f;
    float bloom_scale = 1.0f;
    float key_value = 0.16f;
    bool reset_exposure = false;
};

struct DynamicAnimState {
    uint32_t entity_id = 0;
    uint32_t skeleton_index = scene::k_invalid_index;
    scene::AnimEvalParams eval{};
};

struct RotorWashRenderState {
    bool active = false;
    glm::vec3 water_pos{ 0.0f };
    float radius = 220.0f;
    float strength = 0.0f;
    glm::vec2 velocity_xy{ 0.0f };
};

struct AtmosphereParams {
    float time_seconds = 0.0f;
    float delta_time_seconds = 0.0f;
    bool has_fog_override = false;
    FogRenderState fog{};
    TonemapRenderState tonemap{};
    std::span<const DynamicSpriteState> sprites{};
    std::span<const DynamicParticleState> particles{};
    bool has_lights_override = false; // When true, replaces scene.dynamic_lights even if lights is empty
    std::span<const DynamicLightState> lights{};
    std::span<const DynamicAnimState> anims{};
    std::span<const physics::RopePose> ropes{};
    RotorWashRenderState rotor_wash{};
    bool debug_clusters = false;
};

struct RendererStats {
    uint32_t total_batches = 0;
    uint32_t visible_world_opaque = 0;
    uint32_t visible_world_alpha_test = 0;
    uint32_t visible_world_translucent = 0;
    uint32_t visible_water = 0;
    uint32_t visible_sprites = 0;
    uint32_t visible_sky3d = 0;
    uint32_t visible_props = 0;
    uint32_t draw_calls = 0;
    uint32_t pipeline_binds = 0;
    uint32_t push_constant_bytes = 0;
    uint32_t uploaded_textures = 0;
    uint32_t uploaded_cubemaps = 0;
    double cpu_cull_ms = 0.0;
    double cpu_shadow_ms = 0.0; // Subset of pass 1, collected for GPU profiling.
    double cpu_pass1_ms = 0.0;
    double cpu_pass2_ms = 0.0;
    double cpu_pass3_ms = 0.0;
    double cpu_total_record_ms = 0.0;
};

struct FrameGpuQuery {
    rhi::QueryPoolHandle pool{};
    // Needs 17 consecutive timestamp slots:
    //   [0]  start (before light upload + cluster build/cull)
    //   [1]  after_cluster_cull
    //   [2]  after_shadow_depth (including slot upload)
    //   [3]  after_planar_refl
    //   [4]  after_pass_a_world_opq (intra-pass split)
    //   [5]  after_pass_a_sky (3D + 2D skybox, intra-pass split)
    //   [6]  after_pass_a_trans (Pass A translucent + sprites when no water, before resolve)
    //   [7]  after_pass_a_resolve (after MSAA resolve)
    //   [8]  after_pass_b_water_trans_resolve
    //   [9]  before_bloom (after exposure + depth/volumetrics + godray composite)
    //   [10] after_bloom (Pass 2c compute bloom)
    //   [11] after_tonemap (Pass 3 tonemap + fused froxel/LUT + post_aa)
    //   [12] before_rt_prepass (after shadow atlas + TLAS + DDGI)
    //   [13] after_rt_prepass (after opaque RT prepass + contact shadow)
    //   [14] after_rt_opaque_trace (after RayGenOpaqueReflect)
    //   [15] after_rt_denoise_temporal (after temporal reflection denoiser)
    //   [16] after_rt_denoise_atrous (after 3-pass A-trous reflection denoiser)
    static constexpr uint32_t k_query_count = 17u;
    uint32_t first_query = 0;
    // Optional pipeline statistics for reflection, opaque props, world (opaque + alpha-test), and alpha-tested props.
    static constexpr uint32_t k_statistics_count = 4;
    rhi::QueryPoolHandle statistics{};
};

// M3 static world renderer (Spec v3.1 Section 7.3):
//   1. 2D Skybox (6-face inward cube, rotation-only view_proj)
//   2. 3D Skybox (sky_camera scaled view, depth tested)
//   3. Barrier + depth clear (preserving skybox color)
//   4. World Opaque -> Alpha-Test (4x MSAA alpha-to-coverage) -> Translucent (back-to-front)
//   5. 4x MSAA HDR (RGBA16F) -> 1x resolved HDR (RGBA16F)
//   6. ACES filmic Tonemap -> target (matching swapchain format)
//
// Note: Call resize_targets() before begin_frame() whenever the output size changes.
// record_frame() never calls vkDeviceWaitIdle() or reallocates GPU targets mid-frame.
class WorldRenderer {
public:
    WorldRenderer();
    ~WorldRenderer();

    WorldRenderer(const WorldRenderer&) = delete;
    WorldRenderer& operator=(const WorldRenderer&) = delete;

    [[nodiscard]] VoidResult initialize(rhi::IDevice& rhi, const std::filesystem::path& shader_dir,
                                        const GraphicsConfig* initial_graphics = nullptr,
                                        ThreadPool* thread_pool = nullptr);
    void shutdown();

    // Optional non-owning thread pool used to parallelize High-priority NPC skeletal pose evaluation.
    void set_thread_pool(ThreadPool* pool) noexcept;

    // Optional per-map visual override profile (sun, volumetrics, shadows, bloom, extra lights).
    void set_map_override(std::optional<MapVisualOverride> ov);

    [[nodiscard]] VoidResult apply_graphics_config(const GraphicsConfig& cfg, bool allow_async_aa = false);
    // Polls any in-flight background MSAA pipeline compilation started by apply_graphics_config(..., true).
    // Call once per frame on the render thread before begin_frame(); O(1) no-op when idle.
    [[nodiscard]] VoidResult poll_async_aa_switch();
    [[nodiscard]] const GraphicsConfig& graphics_config() const noexcept;
    [[nodiscard]] rhi::SampleCount effective_sample_count() const noexcept;

    [[nodiscard]] VoidResult resize_targets(uint32_t width, uint32_t height);
    // Ensures optional post-process AA target matches the final output surface (call before record_frame()).
    [[nodiscard]] VoidResult prepare_output_target(uint32_t width, uint32_t height);

    // Uploads a CPU-built WorldScene IR to GPU memory (unloads any previous scene cleanly).
    [[nodiscard]] VoidResult upload_scene(const scene::WorldScene& scene);
    void unload_scene();

    [[nodiscard]] VoidResult record_frame(rhi::ICommandList& cmd, const RenderTargetView& target,
                                          const CameraParams& camera, float exposure,
                                          std::span<const DynamicDrawTransform> dynamic_transforms = {},
                                          const FrameGpuQuery* gpu_query = nullptr,
                                          const AtmosphereParams* atmosphere = nullptr);

    [[nodiscard]] const RendererStats& last_stats() const noexcept { return m_stats; }
    [[nodiscard]] const std::optional<formats::ResolvedCamera>& initial_camera() const noexcept {
        return m_initial_camera;
    }

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
    RendererStats m_stats{};
    std::optional<formats::ResolvedCamera> m_initial_camera;
};

} // namespace slw::renderer
