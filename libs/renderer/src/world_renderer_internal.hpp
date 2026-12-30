#pragma once

#include "ddgi_volume.hpp"
#include "rt_pipeline.hpp"
#include "rt_scene.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/ecs/components.hpp"
#include "slw/renderer/renderer.hpp"
#include "slw/scene/skeleton_pose.hpp"

#include <entt/entity/registry.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace slw::renderer {

constexpr uint32_t k_mat_flag_unlit = 1u << 0u;
constexpr uint32_t k_mat_flag_displacement = 1u << 1u;
constexpr uint32_t k_mat_flag_alpha_test = 1u << 2u;
constexpr uint32_t k_mat_flag_has_base2 = 1u << 3u;
constexpr uint32_t k_mat_flag_translucent = 1u << 4u;
constexpr uint32_t k_mat_flag_self_illum = 1u << 5u;
constexpr uint32_t k_mat_flag_has_bump = 1u << 6u;
constexpr uint32_t k_mat_flag_prop_vhv = 1u << 7u;
constexpr uint32_t k_mat_flag_world_monitor = 1u << 7u; // World draws never use prop VHV.
constexpr uint32_t k_mat_flag_bump_snorm = 1u << 8u;
constexpr uint32_t k_mat_flag_unlit_two_tex = 1u << 9u;
constexpr uint32_t k_mat_flag_mod2x = 1u << 10u;
constexpr uint32_t k_mat_flag_has_env_map = 1u << 11u;
constexpr uint32_t k_mat_flag_env_map_mask = 1u << 12u;
constexpr uint32_t k_mat_flag_normal_alpha_mask = 1u << 13u;
constexpr uint32_t k_mat_flag_base_alpha_mask = 1u << 14u;
constexpr uint32_t k_mat_flag_additive = 1u << 15u;
constexpr uint32_t k_mat_flag_sky3d = 1u << 16u;
constexpr uint32_t k_mat_flag_water_above = 1u << 17u;
constexpr uint32_t k_mat_flag_4way_blend = 1u << 17u; // World-only alias of water_above.
constexpr uint32_t k_mat_flag_water_fog = 1u << 18u;
constexpr uint32_t k_mat_flag_decal_modulate = 1u << 18u; // Non-water alias of water_fog.
constexpr uint32_t k_mat_flag_has_normal = 1u << 19u;
constexpr uint32_t k_mat_flag_has_depth_tex = 1u << 20u;
constexpr uint32_t k_mat_flag_lightmapped_reflective = 1u << 20u; // World-only alias of has_depth_tex.
constexpr uint32_t k_mat_flag_normal_snorm = 1u << 21u;
constexpr uint32_t k_mat_flag_no_fog = 1u << 22u;
constexpr uint32_t k_mat_flag_water_simple = 1u << 23u;
constexpr uint32_t k_mat_flag_solid_energy = 1u << 23u; // World-only alias of water_simple.
constexpr uint32_t k_mat_flag_water_no_sun_glint = 1u << 24u;
constexpr uint32_t k_mat_flag_screen_refract = 1u << 24u; // World/prop only, never a Water draw.
constexpr uint32_t k_mat_flag_ss_bump = 1u << 25u;
constexpr uint32_t k_mat_flag_water_chemical = 1u << 25u; // Water-only alias of ss_bump.
constexpr uint32_t k_mat_flag_blend_modulate = 1u << 26u;
constexpr uint32_t k_mat_flag_seamless = 1u << 27u;
constexpr uint32_t k_mat_flag_has_detail = 1u << 28u;
constexpr uint32_t k_mat_flag_env_fresnel = 1u << 29u;
constexpr uint32_t k_mat_flag_refract = 1u << 30u;
constexpr uint32_t k_mat_flag_half_lambert = 1u << 31u;

constexpr uint32_t k_prop_flag_phong = 1u << 0u;
constexpr uint32_t k_prop_flag_phong_exp_tex = 1u << 1u;
constexpr uint32_t k_prop_flag_phong_albedo_tint = 1u << 2u;
constexpr uint32_t k_prop_flag_rim_light = 1u << 3u;
constexpr uint32_t k_prop_flag_self_illum_fresnel = 1u << 4u;
constexpr uint32_t k_prop_flag_shader_teeth = 1u << 5u;
constexpr uint32_t k_prop_flag_shader_eyes = 1u << 6u;
constexpr uint32_t k_prop_flag_shader_eye_refract = 1u << 7u;
constexpr uint32_t k_prop_flag_eye_has_cornea = 1u << 8u;
constexpr uint32_t k_prop_flag_eye_has_ao = 1u << 9u;
constexpr uint32_t k_prop_flag_eye_sphere_kill = 1u << 10u;
constexpr uint32_t k_prop_flag_eye_raytrace = 1u << 11u;
constexpr uint32_t k_prop_flag_is_skinned = 1u << 12u;
constexpr uint32_t k_prop_flag_chemical_slime = 1u << 13u;
constexpr uint32_t k_tonemap_flag_supersample = 1u << 0u;
constexpr uint32_t k_tonemap_flag_write_luma = 1u << 1u;
constexpr uint32_t k_tonemap_flag_bloom = 1u << 2u;
constexpr uint32_t k_tonemap_flag_froxel_vol = 1u << 4u;
constexpr uint32_t k_tonemap_flag_linear_depth = 1u << 5u;
constexpr uint32_t k_depth_pyr_write_froxel = 1u << 0u;
constexpr uint32_t k_depth_pyr_write_linear = 1u << 1u;
constexpr uint32_t k_bloom_mip_count = 5u;

constexpr uint32_t k_max_water_materials = 64u; // 64 * 80 B = 5120 B (<< 65536 B vkCmdUpdateBuffer limit)
constexpr uint32_t k_max_bone_matrices = 8192u; // 8192 * 48 B = 384 KiB per ring slot
constexpr uint32_t k_draw_ring_slots = 3u;
constexpr uint32_t k_max_world_draws_per_frame = 8192u;
constexpr uint32_t k_max_prop_draws_per_frame = 8192u;
constexpr uint32_t k_max_indirect_cmds_per_frame = 16384u;
constexpr uint32_t k_max_gpu_particles_per_frame = 8192u;

constexpr uint32_t k_cluster_x = 16u;
constexpr uint32_t k_cluster_y = 9u;
constexpr uint32_t k_cluster_z = 24u;
constexpr uint32_t k_cluster_count = k_cluster_x * k_cluster_y * k_cluster_z; // 3456
constexpr uint32_t k_cluster_cull_group_size = 96u; // Match numthreads in cluster_cull.hlsl.
constexpr uint32_t k_max_gpu_lights = 1024u;
constexpr uint32_t k_max_directional_lights = 8u;
// Every uploaded light can overlap a single cluster. Keep the full ordered list.
constexpr uint32_t k_max_lights_per_cluster = k_max_gpu_lights;
// Reserve the worst case plus the atomic cursor at slot 0. Monitor indices follow the main pool.
constexpr uint32_t k_cluster_index_pool_capacity = 1u + k_cluster_count * k_max_lights_per_cluster;
constexpr uint32_t k_max_shadow_slots = 32u;
constexpr uint32_t k_shadow_atlas_tiles_x = 4u;
constexpr uint32_t k_shadow_atlas_tiles_y = 4u;
constexpr uint32_t k_shadow_atlas_capacity = k_shadow_atlas_tiles_x * k_shadow_atlas_tiles_y; // 16 tiles
constexpr uint32_t k_shadow_flag_dynamic_only = 1u << 0u;
constexpr uint32_t k_froxel_x = 160u;
constexpr uint32_t k_froxel_y = 90u;
constexpr uint32_t k_froxel_z = 64u;
constexpr uint32_t k_frame_meta_flag_reset_froxel = 1u << 0u;
constexpr uint32_t k_frame_meta_flag_contact_shadow = 1u << 1u;
constexpr uint32_t k_frame_meta_flag_static_vol = 1u << 2u;
constexpr uint32_t k_frame_meta_flag_froxel_parity = 1u << 3u;
constexpr uint32_t k_frame_meta_flag_static_cam = 1u << 4u;
constexpr uint32_t k_frame_meta_flag_local_shadow_or_cookie = 1u << 5u;
constexpr uint32_t k_frame_meta_flag_has_nonbaked_dir = 1u << 6u;
constexpr uint32_t k_frame_meta_flag_rt_contact = 1u << 7u;
constexpr uint32_t k_frame_meta_flag_rt_reflect = 1u << 10u;
constexpr uint32_t k_frame_meta_flag_rt_water = 1u << 11u;
constexpr uint32_t k_frame_meta_flag_rt_half_res = 1u << 12u;
constexpr uint32_t k_frame_meta_flag_ddgi = 1u << 13u;
constexpr uint32_t k_frame_meta_tlas_slot_shift = 8u;

// 96 bytes exact (matches ShadowSlotData in shaders/common/types.hlsli)
struct ShadowSlotDataGpu {
    glm::mat4 light_view_proj{ 1.0f };
    glm::vec4 uv_rect{ 0.0f };
    glm::vec4 params{ 0.0f }; // x = bias, y = normalOffset, z = texelSize, w = bitcast(flags)
};
static_assert(sizeof(ShadowSlotDataGpu) == 96);

// 64 bytes exact (matches ShadowPushConstants in shaders/common/types.hlsli)
struct ShadowPushConstants {
    glm::mat4 light_view_proj{ 1.0f };
};
static_assert(sizeof(ShadowPushConstants) == 64);

// 16 bytes exact (matches VolumetricCompositePushConstants in shaders/common/types.hlsli)
struct VolumetricCompositePushConstants {
    uint32_t depth_tex_index = 0u;
    uint32_t _pad0 = 0u;
    uint32_t _pad1 = 0u;
    uint32_t _pad2 = 0u;
};
static_assert(sizeof(VolumetricCompositePushConstants) == 16);

constexpr uint32_t k_light_type_point = 0u;
constexpr uint32_t k_light_type_spot = 1u;
constexpr uint32_t k_light_type_directional = 2u;

struct GpuLightDataGpu {
    glm::vec3 position{ 0.0f };
    float radius = 0.0f;
    glm::vec3 color{ 0.0f };
    uint32_t type = k_light_type_point;
    glm::vec3 spot_dir{ 0.0f, 0.0f, -1.0f };
    uint32_t flags = 0u;
    float constant_attn = 0.0f;
    float linear_attn = 0.0f;
    float quadratic_attn = 1.0f;
    uint32_t packed_spot_dots = 0u;
};
static_assert(sizeof(GpuLightDataGpu) == 64);
static_assert(static_cast<uint64_t>(k_max_gpu_lights) * sizeof(GpuLightDataGpu) == 65536ull);

struct ClusterAabbGpu {
    glm::vec4 min_bounds{ 0.0f };
    glm::vec4 max_bounds{ 0.0f };
};
static_assert(sizeof(ClusterAabbGpu) == 32);

struct ClusterGridEntryGpu {
    uint32_t offset = 0u;
    uint32_t count = 0u;
};
static_assert(sizeof(ClusterGridEntryGpu) == 8);

struct ClusterBuildPushConstants {
    glm::mat4 inv_proj{ 1.0f };
    float z_near = 4.0f;
    float z_far = 32768.0f;
    float screen_width = 1.0f;
    float screen_height = 1.0f;
};
static_assert(sizeof(ClusterBuildPushConstants) == 80);

struct ClusterCullPushConstants {
    glm::mat4 view{ 1.0f };
    uint32_t light_count = 0u;
    uint32_t max_lights_per_cluster = k_max_lights_per_cluster;
    uint32_t cluster_count = k_cluster_count;
    uint32_t max_total_indices = k_cluster_index_pool_capacity;
};
static_assert(sizeof(ClusterCullPushConstants) == 80);

// Pure EnTT RenderRegistry components (own all culling & draw metadata directly)
struct RenderWorldBatchComponent {
    uint32_t first_index = 0u;
    uint32_t index_count = 0u;
    uint32_t material_index = 0u;
    uint32_t env_cubemap_bindless = rhi::k_invalid_bindless_index;
    uint32_t env_cubemap2_bindless = rhi::k_invalid_bindless_index;
    float env_map_blend = 0.0f;
    scene::RenderPassKind pass_kind = scene::RenderPassKind::Opaque;
    bool is_displacement = false;
    bool is_water = false;
    bool is_horizontal_water = false;
    float water_plane_z = 0.0f;
    float water_approx_area = 0.0f;
};

struct RenderPropBatchComponent {
    int32_t vertex_offset = 0;
    uint32_t first_index = 0u;
    uint32_t index_count = 0u;
    uint32_t material_index = 0u;
    uint32_t light_entry_index = 0u;
    uint32_t body_part_index = scene::k_invalid_index;
    uint32_t sub_model_index = 0u;
    uint32_t body_part_base = 1u;
    uint32_t body_part_model_count = 1u;
    uint32_t env_cubemap_bindless = rhi::k_invalid_bindless_index;
    uint32_t env_cubemap2_bindless = rhi::k_invalid_bindless_index;
    float env_map_blend = 0.0f;
    scene::RenderPassKind pass_kind = scene::RenderPassKind::Opaque;
    bool use_vhv = false;
    bool is_skinned = false;
    bool has_eyeball_meta = false;
};
static_assert(sizeof(RenderPropBatchComponent) == 52u);

// Cold eyeball/teeth metadata attached only to prop batches that actually use eye/mouth shading.
struct RenderPropEyeComponent {
    glm::vec3 eye_origin_local{ 0.0f };
    glm::vec3 eye_up_local{ 0.0f, 0.0f, 1.0f };
    glm::vec3 eye_forward_local{ 0.0f, -1.0f, 0.0f };
    float eye_radius = 0.5f;
    float eye_iris_scale = 1.0f;
    int32_t eye_bone_index = -1;
};

struct RenderSpriteComponent {
    uint32_t material_index = 0u;
    float base_width = 1.0f;
    float base_height = 1.0f;
    float hdr_color_scale = 1.0f;
    glm::vec3 default_pos{ 0.0f };
    glm::vec3 default_color{ 1.0f };
    float default_alpha = 1.0f;
    float default_scale = 1.0f;
    bool default_visible = true;
    int32_t default_render_mode = 5;
    glm::vec3 active_pos{ 0.0f };
    glm::vec3 active_color{ 1.0f };
    float active_alpha = 1.0f;
    float active_scale = 1.0f;
    bool active_visible = true;
    int32_t active_render_mode = 5;
    glm::vec3 drift_dir{ 0.0f, 0.0f, 1.0f };
    float drift_speed = 0.0f;
    float drift_amplitude = 0.0f;
    float drift_phase = 0.0f;
    float rotation_speed = 0.0f;
    bool dirty = false;
};

struct RenderLightComponent {
    GpuLightDataGpu gpu{};
    bool starts_on = true;
    bool is_directional = false;
};

struct StaticLightTag {};
struct DynamicLightTag {};

// Hot per-frame active state for dynamic entities (kept separate from cold defaults).
struct DynamicEntityStateComponent {
    glm::mat4 active_model{ 1.0f };
    glm::vec4 active_quat{ 0.0f, 0.0f, 0.0f, 1.0f };
    glm::vec3 active_pos{ 0.0f };
    uint32_t entity_id = scene::k_invalid_index;
    uint32_t active_body_group = 0u;
    uint32_t skeleton_index = scene::k_invalid_index;
    uint32_t active_bone_offset = 0u;
    bool active_visible = true;
    bool dirty = false;
    bool is_rope = false;
};
static_assert(sizeof(DynamicEntityStateComponent) <= 112u);

// Cold initial defaults for dynamic entities (touched only when restoring dirty entities or spawning clones).
struct DynamicEntityDefaultsComponent {
    glm::mat4 default_model{ 1.0f };
    glm::vec4 default_quat{ 0.0f, 0.0f, 0.0f, 1.0f };
    glm::vec3 default_pos{ 0.0f };
    uint32_t default_body_group = 0u;
    int32_t default_sequence = 0;
    bool default_visible = true;
};

struct DynamicEntityLinkComponent {
    entt::entity state_entity = entt::null;
};

struct CullBoundsComponent {
    glm::vec3 bounds_min{ 0.0f };
    glm::vec3 bounds_max{ 0.0f };
    glm::vec3 sort_center{ 0.0f };
    int32_t cluster = -1;
    bool is_3d_skybox = false;
};

struct EntityBatchLists {
    std::vector<entt::entity> sky3d_opaque;
    std::vector<entt::entity> sky3d_alpha_test;
    std::vector<entt::entity> sky3d_translucent;
    std::vector<entt::entity> world_opaque;
    std::vector<entt::entity> world_alpha_test;
    std::vector<entt::entity> world_translucent;
};

// SoA static batch cull table wrapping scene::FrustumCullSoa (AVX2 runtime CPUID / SSE2 / scalar).
// Separates static world/prop batches from DynamicEntityLinkComponent to remove per-batch try_get() overhead.
struct StaticCullSoa {
    scene::FrustumCullSoa bounds;
    std::vector<int32_t> cluster;
    std::vector<entt::entity> entities;
    std::vector<uint8_t> pass_kind; // 0=Opaque, 1=AlphaTest, 2=Translucent, 3=Water

    [[nodiscard]] size_t size() const noexcept { return bounds.count; }

    void clear() noexcept {
        bounds.clear();
        cluster.clear();
        entities.clear();
        pass_kind.clear();
    }

    void push(entt::entity e, const glm::vec3& b_min, const glm::vec3& b_max, int32_t cl, uint8_t kind) {
        bounds.push(b_min, b_max);
        cluster.push_back(cl);
        entities.push_back(e);
        pass_kind.push_back(kind);
    }

    void finalize() {
        bounds.finalize();
        const size_t padded = bounds.min_x.size();
        cluster.resize(padded, -1);
        entities.resize(padded, entt::null);
        pass_kind.resize(padded, 0u);
    }

    void cull(const scene::FrustumPlanes* frustum, std::vector<uint8_t>& out_bits) const {
        if (frustum != nullptr) {
            bounds.cull(*frustum, out_bits);
            return;
        }
        const size_t chunks = (bounds.count + 7u) >> 3u;
        out_bits.assign(chunks, 0xFFu);
        if (const size_t tail = bounds.count & 7u; tail != 0u) {
            out_bits[chunks - 1u] = static_cast<uint8_t>((1u << tail) - 1u);
        }
    }

    template <typename Fn>
    void for_each_visible(const std::vector<uint8_t>& cull_bits, Fn&& fn) const {
        for (size_t base = 0; base < bounds.count; base += 8u) {
            uint8_t m = cull_bits[base >> 3u];
            while (m != 0u) {
                const uint32_t lane = static_cast<uint32_t>(std::countr_zero(m));
                m &= static_cast<uint8_t>(m - 1u);
                fn(base + lane);
            }
        }
    }
};

inline uint32_t pack_half2(float a, float b) noexcept {
    return static_cast<uint32_t>(scene::float_to_half(a)) | (static_cast<uint32_t>(scene::float_to_half(b)) << 16u);
}

inline void encode_oct_snorm16(const glm::vec3& n_in, int16_t out[2]) noexcept {
    const float len = glm::length(n_in);
    const glm::vec3 n = (len > 1e-6f) ? (n_in / len) : glm::vec3(0.0f, 0.0f, 1.0f);
    const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    float ox = n.x / l1;
    float oy = n.y / l1;
    if (n.z < 0.0f) {
        const float tx = (1.0f - std::abs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        const float ty = (1.0f - std::abs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = tx;
        oy = ty;
    }
    out[0] = static_cast<int16_t>(std::lround(std::clamp(ox, -1.0f, 1.0f) * 32767.0f));
    out[1] = static_cast<int16_t>(std::lround(std::clamp(oy, -1.0f, 1.0f) * 32767.0f));
}

inline void encode_oct_snorm8(const glm::vec3& n_in, int8_t out[2]) noexcept {
    const float len = glm::length(n_in);
    const glm::vec3 n = (len > 1e-6f) ? (n_in / len) : glm::vec3(0.0f, 0.0f, 1.0f);
    const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    float ox = n.x / l1;
    float oy = n.y / l1;
    if (n.z < 0.0f) {
        const float tx = (1.0f - std::abs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        const float ty = (1.0f - std::abs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = tx;
        oy = ty;
    }
    out[0] = static_cast<int8_t>(std::clamp<long>(std::lround(std::clamp(ox, -1.0f, 1.0f) * 127.0f), -127L, 127L));
    out[1] = static_cast<int8_t>(std::clamp<long>(std::lround(std::clamp(oy, -1.0f, 1.0f) * 127.0f), -127L, 127L));
}

inline uint32_t pack_unorm8x4(const glm::vec4& v) noexcept {
    auto quantize = [](float x) noexcept -> uint32_t {
        if (!std::isfinite(x)) return 0u;
        return static_cast<uint32_t>(std::clamp<long>(std::lround(std::clamp(x, 0.0f, 1.0f) * 255.0f), 0L, 255L));
    };
    return quantize(v.x) | (quantize(v.y) << 8u) | (quantize(v.z) << 16u) | (quantize(v.w) << 24u);
}

inline glm::vec4 unpack_unorm8x4(uint32_t packed) noexcept {
    constexpr float k_inv = 1.0f / 255.0f;
    return glm::vec4(static_cast<float>(packed & 0xFFu) * k_inv, static_cast<float>((packed >> 8u) & 0xFFu) * k_inv,
                     static_cast<float>((packed >> 16u) & 0xFFu) * k_inv,
                     static_cast<float>((packed >> 24u) & 0xFFu) * k_inv);
}

inline uint16_t pack_unorm16(float v) noexcept {
    return static_cast<uint16_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 65535.0f));
}

inline uint32_t pack_rgb9e5(const glm::vec3& c) noexcept {
    constexpr float k_max_rgb9e5 = 65408.0f;
    const float r = std::clamp(c.r, 0.0f, k_max_rgb9e5);
    const float g = std::clamp(c.g, 0.0f, k_max_rgb9e5);
    const float b = std::clamp(c.b, 0.0f, k_max_rgb9e5);
    const float max_c = std::max({ r, g, b });
    if (max_c < (1.0f / 65536.0f)) return 0u;
    int exp_shared = std::max(0, static_cast<int>(std::floor(std::log2(max_c))) + 16);
    float denom = std::ldexp(1.0f, exp_shared - 24);
    if (static_cast<int>(std::lround(max_c / denom)) == 512) {
        exp_shared += 1;
        denom *= 2.0f;
    }
    if (exp_shared > 31) return (31u << 27u) | (511u << 18u) | (511u << 9u) | 511u;
    const uint32_t mr = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lround(r / denom)), 0, 511));
    const uint32_t mg = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lround(g / denom)), 0, 511));
    const uint32_t mb = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lround(b / denom)), 0, 511));
    return (static_cast<uint32_t>(exp_shared) << 27u) | (mb << 18u) | (mg << 9u) | mr;
}

// Compact GPU-uploaded vertex formats (WorldScene & SLWC disk cache stay unchanged)
struct GpuWorldVertex {
    glm::vec3 position{ 0.0f };
    uint16_t oct_normal = 0;
    uint16_t bump_lm_stride_u = 0; // Sign bit selects two-layer packing (see DecodeWorldNormal).
    glm::vec2 base_uv{ 0.0f };
    uint16_t lightmap_uv[2]{ 0, 0 };
    uint32_t packed_blend_weights = 0x000000FFu; // UNORM8x4, or UNORM16 alpha + SNORM16 oct Y
};
static_assert(sizeof(GpuWorldVertex) == 32);

struct GpuWaterVertex {
    glm::vec3 position{ 0.0f };
    int16_t oct_normal[2]{ 0, 0 };
    glm::vec2 base_uv{ 0.0f };
    int16_t oct_tangent[2]{ 0, 0 };
    float tangent_sign = 1.0f;
};
static_assert(sizeof(GpuWaterVertex) == 32);

struct GpuPropVertex {
    glm::vec3 position{ 0.0f };
    int16_t oct_normal[2]{ 0, 0 };
    glm::vec2 uv{ 0.0f };
    uint32_t rgb9e5_color = 0;
};
static_assert(sizeof(GpuPropVertex) == 28);

struct GpuSkinnedVertex {
    glm::vec3 position{ 0.0f };
    int16_t oct_normal[2]{ 0, 0 };
    glm::vec2 uv{ 0.0f };
    uint8_t bone_weights[4]{ 0, 0, 0, 0 };
    uint8_t bone_indices[4]{ 0, 0, 0, 0 };
};
static_assert(sizeof(GpuSkinnedVertex) == 32);

inline GpuWorldVertex pack_world_vertex(const scene::WorldVertex& v) noexcept {
    GpuWorldVertex g{};
    g.position = v.position;
    g.bump_lm_stride_u = scene::float_to_half(v.bump_lm_stride_u);
    g.base_uv = v.base_uv;
    g.lightmap_uv[0] = pack_unorm16(v.lightmap_uv.x);
    g.lightmap_uv[1] = pack_unorm16(v.lightmap_uv.y);
    // Lightmap strides are nonnegative. Reuse the sign bit to preserve the original HL2
    // normal and alpha precision wherever layers 3 and 4 have zero weight.
    if (v.blend_weights.z == 0.0f && v.blend_weights.w == 0.0f) {
        int16_t oct[2]{};
        encode_oct_snorm16(v.normal, oct);
        g.oct_normal = static_cast<uint16_t>(oct[0]);
        g.bump_lm_stride_u |= 0x8000u;
        g.packed_blend_weights = pack_unorm16(v.blend_weights.y) | (static_cast<uint32_t>(oct[1]) << 16u);
    } else {
        int8_t oct[2]{};
        encode_oct_snorm8(v.normal, oct);
        g.oct_normal = static_cast<uint16_t>(static_cast<uint8_t>(oct[0]) | (static_cast<uint8_t>(oct[1]) << 8u));
        g.packed_blend_weights = pack_unorm8x4(v.blend_weights);
    }
    return g;
}

inline GpuWaterVertex pack_water_vertex(const scene::WorldVertex& v) noexcept {
    GpuWaterVertex g{};
    g.position = v.position;
    encode_oct_snorm16(v.normal, g.oct_normal);
    g.base_uv = v.base_uv;
    encode_oct_snorm16(glm::vec3(v.tangent.x, v.tangent.y, v.tangent.z), g.oct_tangent);
    g.tangent_sign = (v.tangent.w < 0.0f) ? -1.0f : 1.0f;
    return g;
}

inline GpuPropVertex pack_prop_vertex(const scene::PropVertex& v) noexcept {
    GpuPropVertex g{};
    g.position = v.position;
    encode_oct_snorm16(v.normal, g.oct_normal);
    g.uv = v.uv;
    g.rgb9e5_color = pack_rgb9e5(v.vertex_color);
    return g;
}

inline GpuSkinnedVertex pack_skinned_vertex(const scene::SkinnedVertex& v) noexcept {
    GpuSkinnedVertex g{};
    g.position = v.position;
    encode_oct_snorm16(v.normal, g.oct_normal);
    g.uv = v.uv;
    const float w[4] = { std::max(0.0f, v.bone_weights.x), std::max(0.0f, v.bone_weights.y),
                         std::max(0.0f, v.bone_weights.z), std::max(0.0f, v.bone_weights.w) };
    const float w_sum = w[0] + w[1] + w[2] + w[3];
    if (w_sum > 1e-6f) {
        int q[4]{};
        int sum_q = 0;
        int max_i = 0;
        for (int i = 0; i < 4; ++i) {
            q[i] = std::clamp<int>(static_cast<int>(std::lround((w[i] / w_sum) * 255.0f)), 0, 255);
            sum_q += q[i];
            if (w[i] > w[max_i]) max_i = i;
        }
        q[max_i] = std::clamp(q[max_i] + (255 - sum_q), 0, 255);
        for (int i = 0; i < 4; ++i)
            g.bone_weights[i] = static_cast<uint8_t>(q[i]);
    } else {
        g.bone_weights[0] = 255u;
    }
    g.bone_indices[0] = static_cast<uint8_t>(std::min<uint32_t>(v.bone_indices[0], 255u));
    g.bone_indices[1] = static_cast<uint8_t>(std::min<uint32_t>(v.bone_indices[1], 255u));
    g.bone_indices[2] = static_cast<uint8_t>(std::min<uint32_t>(v.bone_indices[2], 255u));
    g.bone_indices[3] = static_cast<uint8_t>(std::min<uint32_t>(v.bone_indices[3], 255u));
    return g;
}

inline glm::mat4 make_reflect_z_matrix(float plane_z) noexcept {
    glm::mat4 m(1.0f);
    m[2][2] = -1.0f;
    m[3][2] = 2.0f * plane_z;
    return m;
}

inline float wrap_uv_offset(double scroll, double time_sec) noexcept {
    if (scroll == 0.0) return 0.0f;
    double v = std::fmod(scroll * time_sec, 1.0);
    if (v < 0.0) v += 1.0;
    return static_cast<float>(v);
}

// 96 bytes (matches WaterMaterialData in shaders/common/types.hlsli)
struct WaterMaterialGpu {
    glm::vec4 fog_color_and_start{ 0.0f, 0.0f, 0.0f, 0.0f };
    glm::vec4 refract_tint_and_end{ 1.0f, 1.0f, 1.0f, 512.0f };
    glm::vec4 reflect_tint_and_refl_amt{ 1.0f, 1.0f, 1.0f, 1.0f };
    glm::vec4 uv_offset0_and_offset1{ 0.0f };
    uint32_t bump_tex_index = 0;
    uint32_t normal_tex_index = 0;
    float refract_amount = 0.0f;
    uint32_t flags = 0;
    uint32_t normal_tex_index_next = 0;
    float normal_frame_blend = 0.0f;
    uint32_t pad_water0 = 0;
    uint32_t pad_water1 = 0;
};
static_assert(sizeof(WaterMaterialGpu) == 96);

struct CpuWaterMaterial {
    WaterMaterialGpu static_gpu{};
    glm::dvec2 scroll1{ 0.0 };
    glm::dvec2 scroll2{ 0.0 };
    std::vector<uint32_t> normal_frame_bindless;
    float normal_fps = 0.0f;
};

// 48 bytes exact (matches CubemapProbeData in shaders/common/types.hlsli)
struct CubemapProbeGpu {
    glm::vec4 origin_and_tex_idx{ 0.0f };
    glm::vec4 box_min{ 0.0f };
    glm::vec4 box_max{ 0.0f };
};
static_assert(sizeof(CubemapProbeGpu) == 48);

// 848 bytes (matches FrameGlobalsData in shaders/common/types.hlsli)
struct FrameGlobalsGpu {
    glm::vec4 cam_pos_and_time{ 0.0f };
    glm::vec4 cam_forward_and_dt{ 0.0f, 0.0f, 0.0f, 0.016f };
    glm::vec4 viewport_and_sky_scale{ 1.0f, 1.0f, 16.0f, 0.0f };
    glm::vec4 sky_cam_pos_and_flags{ 0.0f };
    glm::vec4 fog_color_and_start{ 0.0f, 0.0f, 0.0f, 512.0f };
    glm::vec4 fog_color2_and_end{ 0.0f, 0.0f, 0.0f, 20000.0f };
    glm::vec4 fog_dir_and_max_density{ 1.0f, 0.0f, 0.0f, 1.0f };
    glm::vec4 fog_flags{ 0.0f, 0.0f, 0.0f, -1.0f };
    glm::vec4 sky_fog_color_and_start{ 0.0f, 0.0f, 0.0f, 0.0f };
    glm::vec4 sky_fog_color2_and_end{ 0.0f, 0.0f, 0.0f, 20000.0f };
    glm::vec4 sky_fog_dir_and_max_dens{ 1.0f, 0.0f, 0.0f, 1.0f };
    glm::vec4 sky_fog_flags{ 0.0f };
    glm::vec4 tonemap_params{ 0.5f, 2.0f, 1.0f, 1.0f };
    glm::vec4 planar_refl_params{ 0.0f };
    glm::uvec4 planar_refl_meta{ 0u };
    glm::mat4 planar_refl_view_proj{ 1.0f };
    glm::vec4 sun_dir_and_intensity{ 0.0f, 0.0f, 1.0f, 0.0f };
    glm::vec4 sun_color_and_roughness{ 1.0f, 0.96f, 0.9f, 0.038f }; // 0.038f = crisp HL2 water ripple glints
    glm::vec4 clip_plane{ 0.0f, 0.0f, 1.0f, 0.0f };
    glm::vec4 sky_clip_plane{ 0.0f, 0.0f, 1.0f, 1e6f };
    glm::vec4 world_z_range{ 4.0f, 16384.0f, 1.0f, 16.0f };
    glm::vec4 refl_cam_pos_and_flags{ 0.0f };
    glm::uvec4 cluster_dims_and_counts{ k_cluster_x, k_cluster_y, k_cluster_z, 0u };
    glm::vec4 cluster_z_params{ 4.0f, 32768.0f, 1.0f, 0.0f };
    glm::uvec4 light_counts_and_flags{ 0u, 0u, 0u, 0u };
    glm::vec4 volumetric_params{ 0.0f };
    glm::uvec4 shadow_and_vol_meta{ 0u };
    glm::vec4 csm_splits{ 512.0f, 1536.0f, 3072.0f, 3072.0f };
    glm::mat4 prev_view_proj{ 1.0f };
    glm::vec4 screen_godray_params{ 0.0f };
    glm::mat4 inv_view_proj{ 1.0f };
    glm::uvec4 post_meta{ 0xFFFFFFFFu, 0u, 0u, 0u };
    glm::vec4 color_grade_params{ 0.0f, 0.0f, 0.25f, 0.0f };
    glm::vec4 rotor_wash_pos_and_radius{ 0.0f };
    glm::vec4 rotor_wash_params{ 0.0f };
    glm::uvec4 rt_tex_meta{ 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
    glm::uvec4 rt_extra_meta{ 0xFFFFFFFFu, 0xFFFFFFFFu, 1u, 1u };
    glm::uvec4 sky_face_tex_03{ 0u, 0u, 0u, 0u };
    glm::uvec4 sky_face_tex_45_and_hdr{ 0u, 0u, 0u, 0x3F800000u };
    glm::vec4 ddgi_origin_and_spacing{ 0.0f, 0.0f, 0.0f, 144.0f };
    glm::ivec4 ddgi_dims_and_rays{ 16, 16, 8, 64 };
    glm::ivec4 ddgi_scroll_and_flags{ 0, 0, 0, 0 };
    glm::uvec4 ddgi_tex_meta{ 0u, 0u, 0u, 0u };
    glm::vec4 ddgi_params{ 4.0f, 12.0f, 1.0f, 0.96f };
};
static_assert(sizeof(FrameGlobalsGpu) == 848);

// 144 bytes (matches WorldDrawData in shaders/common/types.hlsli)
struct WorldDrawDataGpu {
    uint32_t base_tex_index = 0;
    uint32_t base_tex2_index = 0;
    uint32_t lightmap_tex_index = 0;
    uint32_t flags = 0;
    glm::vec4 tint_and_alpha{ 1.0f, 1.0f, 1.0f, 1.0f };
    float alpha_test_ref = 0.5f;
    uint32_t bump_tex_index = 0;
    uint32_t packed_env_indices = 0;
    uint32_t packed_env_tint_rg = 0;
    uint32_t packed_env_tint_b_mod = 0;
    uint32_t packed_base_scroll = 0;
    uint32_t packed_tex2_scroll = 0;
    float seamless_scale = 0.0f;
    uint32_t detail_tex_index = 0;
    float detail_scale = 4.0f;
    float detail_blend_factor = 1.0f;
    uint32_t detail_blend_mode = 0;
    uint32_t packed_env_cube2_and_blend = 0xFFFFu;
    uint32_t packed_env_fresnel_rg = 0;
    float env_fresnel_exp = 5.0f;
    uint32_t packed_env_contrast_sat = 0x3C000000u; // f16x2(contrast=0.0, saturation=1.0)
    uint32_t base_tex3_index = rhi::k_invalid_bindless_index;
    uint32_t base_tex4_index = rhi::k_invalid_bindless_index;
    uint32_t bump_tex2_index = rhi::k_invalid_bindless_index;
    uint32_t bump_tex3_index = rhi::k_invalid_bindless_index;
    uint32_t bump_tex4_index = rhi::k_invalid_bindless_index;
    uint32_t packed_uv_scale2 = 0;
    uint32_t packed_uv_scale3 = 0;
    uint32_t packed_uv_scale4 = 0;
    uint32_t roughness_tex_index = rhi::k_invalid_bindless_index;
    float base_roughness = 0.45f;
    uint32_t _pad_rough0 = 0;
    uint32_t _pad_rough1 = 0;
};
static_assert(sizeof(WorldDrawDataGpu) == 144u);

// 192 bytes (matches PropDrawData in shaders/common/types.hlsli)
struct PropDrawDataGpu {
    uint32_t base_tex_index = 0;
    uint32_t flags = 0;
    uint32_t light_entry_index = 0;
    uint32_t bone_offset = 0;
    glm::vec4 tint_and_alpha{ 1.0f, 1.0f, 1.0f, 1.0f };
    float alpha_test_ref = 0.5f;
    glm::vec3 model_pos{ 0.0f };
    glm::vec4 model_quat{ 0.0f, 0.0f, 0.0f, 1.0f }; // (x, y, z, w) unit quaternion
    uint32_t bump_tex_index = 0;
    uint32_t phong_exp_tex_index = 0;
    uint32_t packed_env_indices = 0;
    uint32_t extra_flags = 0;
    glm::vec4 env_tint_and_si_exp{ 1.0f, 1.0f, 1.0f, 1.0f };
    glm::vec4 phong_params{ 5.0f, 1.0f, 4.0f, 1.0f };
    glm::vec4 phong_fresnel_and_si_min{ 0.0f, 0.5f, 1.0f, 0.0f };
    glm::vec4 self_illum_tint_and_max{ 1.0f, 1.0f, 1.0f, 1.0f };
    uint32_t detail_tex_index = 0;
    float detail_scale = 4.0f;
    float detail_blend_factor = 1.0f;
    uint32_t detail_blend_mode = 0;
    uint32_t packed_env_cube2_and_blend = 0xFFFFu;
    uint32_t packed_env_fresnel_rg = 0;
    float env_fresnel_exp = 5.0f;
    uint32_t packed_base_scroll = 0u;
    uint32_t roughness_tex_index = rhi::k_invalid_bindless_index;
    float base_roughness = 0.45f;
    uint32_t _pad_rough0 = 0;
    uint32_t _pad_rough1 = 0;
};
static_assert(sizeof(PropDrawDataGpu) == 192u);

struct ProjectedTextureGpu {
    glm::vec3 origin{ 0.0f };
    glm::vec3 direction{ 0.0f, 0.0f, -1.0f };
    glm::vec3 linear_color{ 1.0f };
    float intensity = 1.0f;
    float range = 750.0f;
    float cos_half_inner = 0.85f;
    float cos_half_outer = 0.707f;
    uint32_t cookie_bindless = 0xFFFFu;
    bool enable_shadows = true;
    bool starts_on = true;
};

struct WorldPushConstants {
    glm::mat4 view_proj{ 1.0f };
};
static_assert(sizeof(WorldPushConstants) == 64);

// 112 bytes (matches WaterPushConstants in shaders/common/types.hlsli)
struct WaterPushConstants {
    glm::mat4 view_proj{ 1.0f };
    glm::vec3 model_pos{ 0.0f };
    uint32_t water_mat_index = 0;
    glm::vec4 model_quat{ 0.0f, 0.0f, 0.0f, 1.0f };
    uint32_t cubemap_index = 0;
    uint32_t refract_tex_index = 0;
    uint32_t depth_tex_index = 0;
    uint32_t draw_flags = 0;
};
static_assert(sizeof(WaterPushConstants) == 112);

struct SpritePushConstants {
    glm::mat4 view_proj{ 1.0f };
    glm::vec4 center_and_scale{ 0.0f };
    glm::vec4 cam_right_and_height{ 0.0f };
    glm::vec4 cam_up_and_tex_flags{ 0.0f };
    glm::vec4 tint_and_alpha{ 1.0f };
};
static_assert(sizeof(SpritePushConstants) == 128);

// 64 bytes exact (per-instance vertex buffer element for shaders/particle.hlsl)
struct GpuParticleInstance {
    glm::vec3 pos{ 0.0f };
    float size = 1.0f;
    glm::vec3 axis{ 0.0f };
    float rot_or_mode = 0.0f;
    uint32_t packed_color_rg = 0u;
    uint32_t packed_color_ba = 0u;
    uint32_t packed_uv_min = 0u;
    uint32_t packed_uv_max = 0xFFFFFFFFu;
    uint32_t tex_index = 0xFFFFFFFFu;
    uint32_t flags = 0u;
    float overbright = 1.0f;
    float add_self = 0.0f;
};
static_assert(sizeof(GpuParticleInstance) == 64);

// 112 bytes exact (matches ParticlePushConstants in shaders/particle.hlsl)
struct ParticlePushConstants {
    glm::mat4 view_proj{ 1.0f };
    glm::vec4 cam_right_and_pad{ 0.0f };
    glm::vec4 cam_up_and_pad{ 0.0f };
    glm::vec4 cam_pos_and_flags{ 0.0f };
};
static_assert(sizeof(ParticlePushConstants) == 112);

struct ParticleSortItem {
    float dist_sq = 0.0f;
    uint32_t index = 0u;
};

struct ExposurePushConstants {
    uint32_t hdr_texture_index = 0;
    uint32_t reset = 0;
    float key_value = 0.16f;
    float _pad = 0.0f;
};
static_assert(sizeof(ExposurePushConstants) == 16);

struct PropPushConstants {
    glm::mat4 view_proj{ 1.0f };
};
static_assert(sizeof(PropPushConstants) == 64);

struct PropLightingEntryGpu {
    glm::vec4 ambient_cube[6]{};
};
static_assert(sizeof(PropLightingEntryGpu) == 96);

struct SortDrawKey {
    float dist_sq = 0.0f;
    uint32_t no_cull = 0u;
    entt::entity entity = entt::null;
};

struct TranslucentDrawItem {
    float dist_sq = 0.0f;
    entt::entity entity = entt::null;
    bool is_prop = false;
};

struct SkyPushConstants {
    glm::mat4 view_proj{ 1.0f };
    uint32_t face_tex_index = 0;
    uint32_t face_index = 0;
    uint32_t hdr_mode = 0; // 0=LDR/sRGB, 1=RGBA16F linear HDR, 2=Compressed HDR (BGRA8 RGBM)
    float v_scale = 1.0f;
};
static_assert(sizeof(SkyPushConstants) == 80);

struct TonemapPushConstants {
    uint32_t hdr_texture_index = 0;
    float exposure = 1.0f;
    uint32_t mode = 0;
    uint32_t flags = 0;
    glm::vec2 inv_src_size{ 0.0f, 0.0f };
    uint32_t bloom_texture_index = 0;
    float bloom_strength = 0.0f;
    uint32_t lut_texture_index = 0;
    float lut_size = 0.0f;
    float lut_strength = 0.0f;
    float vignette_strength = 0.0f;
    uint32_t depth_tex_index = 0;
    uint32_t pad_tone = 0;
};
static_assert(sizeof(TonemapPushConstants) == 56);

struct DepthPyramidPushConstants {
    uint32_t src_depth_tex_index = 0;
    uint32_t out_froxel_max_depth_slot = 2;
    uint32_t full_width = 0;
    uint32_t full_height = 0;
    uint32_t out_linear_depth_slot = 1;
    uint32_t flags = 0;
};
static_assert(sizeof(DepthPyramidPushConstants) == 24);

// Storage image slots for reflection spatiotemporal denoiser (disjoint from bloom 0..4, RT trace 6..7, DDGI 8..13)
inline constexpr uint32_t k_rt_rw_slot_refl_history_0 = 14u;
inline constexpr uint32_t k_rt_rw_slot_refl_history_1 = 15u;
inline constexpr uint32_t k_rt_rw_slot_refl_moments_0 = 16u;
inline constexpr uint32_t k_rt_rw_slot_refl_moments_1 = 17u;
inline constexpr uint32_t k_rt_rw_slot_refl_atrous_ping = 18u;
inline constexpr uint32_t k_rt_rw_slot_prev_normal_rough_0 = 19u;
inline constexpr uint32_t k_rt_rw_slot_prev_normal_rough_1 = 20u;
inline constexpr uint32_t k_rt_rw_float_slot_prev_depth_0 = 5u;
inline constexpr uint32_t k_rt_rw_float_slot_prev_depth_1 = 6u;
static_assert(k_rt_rw_slot_prev_normal_rough_1 < rhi::vk::k_rw_tex2d_slots);
static_assert(k_rt_rw_float_slot_prev_depth_1 < rhi::vk::k_rw_tex2d_float_slots);

inline constexpr uint32_t k_rt_denoise_flag_reset_history = 1u << 0u;
inline constexpr uint32_t k_rt_denoise_flag_half_res = 1u << 1u;

// 80 bytes exact (matches RtDenoisePushConstants in shaders/common/types.hlsli)
struct RtDenoisePushConstantsGpu {
    uint32_t trace_width = 0u;
    uint32_t trace_height = 0u;
    uint32_t full_width = 0u;
    uint32_t full_height = 0u;
    uint32_t raw_refl_tex_idx = 0u;
    uint32_t hit_dist_tex_idx = 0u;
    uint32_t depth_tex_idx = 0u;
    uint32_t normal_mask_tex_idx = 0u;
    uint32_t prev_history_tex_idx = 0u;
    uint32_t prev_moments_tex_idx = 0u;
    uint32_t prev_depth_tex_idx = 0u;
    uint32_t prev_normal_rough_tex_idx = 0u;
    uint32_t out_history_rw_slot = 0u;
    uint32_t out_moments_rw_slot = 0u;
    uint32_t out_prev_normal_rough_rw_slot = 0u;
    uint32_t out_prev_depth_rw_slot = 0u;
    uint32_t step_size = 1u;
    uint32_t flags = 0u; // bit 0 = resetHistory, bit 1 = halfRes
    float z_near = 4.0f;
    float z_far = 32768.0f;
};
static_assert(sizeof(RtDenoisePushConstantsGpu) == 80);
static_assert(sizeof(RtDenoisePushConstantsGpu) <= rhi::vk::k_max_push_constant_bytes);

struct BloomPushConstants {
    uint32_t src_texture_index = 0;
    float exposure = 1.0f;
    uint32_t mode = 0;
    float threshold = 0.85f;
    glm::vec2 inv_src_size{ 0.0f, 0.0f };
    float knee = 0.45f;
    float filter_radius = 1.0f;
    uint32_t dst_rw_slot = 0;
    uint32_t dst_width = 0;
    uint32_t dst_height = 0;
    uint32_t pad_bloom = 0;
};
static_assert(sizeof(BloomPushConstants) == 48);

inline rhi::TextureFormat map_gpu_format(formats::GpuTextureFormat fmt, bool is_srgb) noexcept {
    switch (fmt) {
    case formats::GpuTextureFormat::Rgba8:
        return is_srgb ? rhi::TextureFormat::Rgba8Srgb : rhi::TextureFormat::Rgba8Unorm;
    case formats::GpuTextureFormat::Rg8Snorm:
        return rhi::TextureFormat::Rg8Snorm;
    case formats::GpuTextureFormat::Rgba16Float:
        return rhi::TextureFormat::Rgba16Float;
    case formats::GpuTextureFormat::Bc1Rgb:
        return is_srgb ? rhi::TextureFormat::Bc1RgbSrgb : rhi::TextureFormat::Bc1RgbUnorm;
    case formats::GpuTextureFormat::Bc1Rgba:
        return is_srgb ? rhi::TextureFormat::Bc1RgbaSrgb : rhi::TextureFormat::Bc1RgbaUnorm;
    case formats::GpuTextureFormat::Bc2:
        return is_srgb ? rhi::TextureFormat::Bc2Srgb : rhi::TextureFormat::Bc2Unorm;
    case formats::GpuTextureFormat::Bc3:
        return is_srgb ? rhi::TextureFormat::Bc3Srgb : rhi::TextureFormat::Bc3Unorm;
    case formats::GpuTextureFormat::Bc4:
        return rhi::TextureFormat::Bc4Unorm;
    case formats::GpuTextureFormat::Bc5:
        return rhi::TextureFormat::Bc5Unorm;
    case formats::GpuTextureFormat::R8Unorm:
        return rhi::TextureFormat::R8Unorm;
    }
    return is_srgb ? rhi::TextureFormat::Rgba8Srgb : rhi::TextureFormat::Rgba8Unorm;
}

struct GpuMaterial {
    uint32_t base_tex_bindless = 0;
    uint32_t base_tex2_bindless = 0;
    uint32_t base_tex3_bindless = rhi::k_invalid_bindless_index;
    uint32_t base_tex4_bindless = rhi::k_invalid_bindless_index;
    uint32_t bump_tex_bindless = 0;
    uint32_t bump_encodings = 0;
    uint32_t bump_tex2_bindless = rhi::k_invalid_bindless_index;
    uint32_t bump_tex3_bindless = rhi::k_invalid_bindless_index;
    uint32_t bump_tex4_bindless = rhi::k_invalid_bindless_index;
    uint32_t normal_tex_bindless = 0;
    uint32_t env_cubemap_bindless = 0;
    uint32_t env_mask_bindless = 0;
    uint32_t blend_modulate_bindless = 0;
    uint32_t phong_exp_bindless = 0;
    uint32_t detail_tex_bindless = 0;
    uint32_t iris_tex_bindless = 0;
    uint32_t cornea_tex_bindless = 0;
    uint32_t ambient_occl_tex_bindless = 0;
    uint32_t roughness_tex_bindless = rhi::k_invalid_bindless_index;
    float base_roughness = 0.45f;
    bool has_iris_tex = false;
    glm::vec3 ambient_occl_color{ 0.33f, 0.33f, 0.33f };
    float dilation = 0.5f;
    float parallax_strength = 0.25f;
    float cornea_bump_strength = 1.0f;
    float detail_scale = 4.0f;
    float detail_blend_factor = 1.0f;
    uint32_t detail_blend_mode = 0;
    uint32_t packed_env_fresnel_rg = 0;
    float env_fresnel_exp = 5.0f;
    uint32_t packed_env_contrast_sat = 0x3C000000u;
    uint32_t base_flags = 0;
    uint32_t prop_extra_flags = 0;
    glm::vec4 tint_and_alpha{ 1.0f };
    float alpha_test_ref = 0.5f;
    float seamless_scale = 0.0f;
    glm::vec3 env_map_tint{ 1.0f };
    glm::vec4 phong_params{ 5.0f, 1.0f, 4.0f, 1.0f };
    glm::vec4 phong_fresnel_and_si_min{ 0.0f, 0.5f, 1.0f, 0.0f };
    glm::vec4 self_illum_tint_and_max{ 1.0f, 1.0f, 1.0f, 1.0f };
    float self_illum_fresnel_exp = 1.0f;
    bool no_cull = false;
    bool additive = false;
    bool decal_modulate = false;
    bool is_water = false;
    bool has_base_tex = false;
    scene::RenderPassKind pass_kind = scene::RenderPassKind::Opaque;
    uint32_t packed_env_tint_rg = 0;
    uint32_t packed_env_tint_b_mod = 0;
    uint32_t packed_base_scroll = 0;
    uint32_t packed_tex2_scroll = 0;
    uint32_t packed_uv_scale2 = 0;
    uint32_t packed_uv_scale3 = 0;
    uint32_t packed_uv_scale4 = 0;
    uint32_t water_mat_index = 0;
    std::vector<uint32_t> base_frame_bindless;
    float base_tex_fps = 0.0f;
    float overbright_factor = 1.0f;
    float add_self = 0.0f;
};

inline rhi::TextureFilter to_rhi_texture_filter(TextureFilterMode m) noexcept {
    switch (m) {
    case TextureFilterMode::Bilinear:
        return rhi::TextureFilter::Bilinear;
    case TextureFilterMode::Trilinear:
        return rhi::TextureFilter::Trilinear;
    case TextureFilterMode::Aniso4x:
        return rhi::TextureFilter::Aniso4x;
    case TextureFilterMode::Aniso8x:
        return rhi::TextureFilter::Aniso8x;
    case TextureFilterMode::Aniso16x:
        return rhi::TextureFilter::Aniso16x;
    }
    return rhi::TextureFilter::Aniso8x;
}

inline rhi::SampleCount to_rhi_sample_count(AntiAliasingMode aa) noexcept {
    switch (aa) {
    case AntiAliasingMode::None:
    case AntiAliasingMode::EdgeAa:
        return rhi::SampleCount::Count1;
    case AntiAliasingMode::Msaa2x:
        return rhi::SampleCount::Count2;
    case AntiAliasingMode::Msaa4x:
        return rhi::SampleCount::Count4;
    }
    return rhi::SampleCount::Count4;
}

struct PoseEvalJob {
    uint32_t skeleton_index = 0;
    uint32_t dst_bone_offset = 0;
    scene::AnimEvalParams eval{};
};

constexpr uint32_t k_parallel_pose_threshold = 4u;

struct WorkerPoseScratch {
    scene::SkeletonPoseScratch pose;
    std::vector<scene::SkinMatrix3x4> skin_mats;
};

bool build_lut_strip_rgba8(ColorGradePreset preset, const std::string& external_path,
                           const std::vector<uint8_t>& vfs_cc_raw, std::vector<uint8_t>& out_rgba8, uint32_t& out_size);

struct FrameRecordContext {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    const RenderTargetView* target = nullptr;
    const CameraParams* camera = nullptr;
    const FrameGpuQuery* gpu_query = nullptr;
    const AtmosphereParams* atmosphere = nullptr;
    float exposure = 1.0f;
    std::span<const DynamicDrawTransform> dynamic_transforms{};

    uint32_t rw = 0;
    uint32_t rh = 0;
    bool use_msaa = false;
    bool simple_water = false;

    rhi::vk::VkTextureInfo hdr_msaa{};
    rhi::vk::VkTextureInfo hdr_resolve{};
    rhi::vk::VkTextureInfo depth_msaa{};
    rhi::vk::VkTextureInfo hdr_refract{};
    rhi::vk::VkTextureInfo refl_color{};
    rhi::vk::VkTextureInfo refl_depth{};

    math::BasisVectors basis{};
    glm::mat4 world_view{ 1.0f };
    glm::mat4 world_proj{ 1.0f };
    glm::mat4 world_view_proj{ 1.0f };
    glm::mat4 sky2d_view_proj{ 1.0f };
    glm::mat4 sky3d_view_proj{ 1.0f };
    glm::vec3 sky_cam_pos{ 0.0f };

    bool has_sky3d_draws = false;
    float world_max_depth = 1.0f;
    bool has_water_draws = false;
    bool need_refraction = false;
    bool has_planar_refl = false;
    float dominant_plane_z = 0.0f;
    glm::mat4 refl_view_proj{ 1.0f };
    glm::mat4 refl_sky2d_view_proj{ 1.0f };
    glm::mat4 refl_sky3d_view_proj{ 1.0f };
    glm::vec3 refl_cam_pos{ 0.0f };

    uint32_t non_baked_point_spot_count = 0u;
    uint32_t dir_light_offset = 0u;
    uint32_t total_gpu_lights = 0u;
    bool debug_clusters = false;

    bool rt_contact_active = false;
    bool rt_materials_active = false;
    bool rt_water_active = false;
    bool rt_half_res = false;
    bool ddgi_active = false;
    uint32_t ddgi_warmup_iters = 1u;
    uint32_t rt_refl_w = 0u;
    uint32_t rt_refl_h = 0u;

    bool contact_depth = false;
    bool use_shadow_atlas = false;
    uint32_t tile_size = 0u;
    uint32_t sun_cascade_count = 0u;

    FrameGlobalsGpu fg{};
    float frame_time = 0.0f;
    float frame_dt = 0.016f;
    bool use_auto_exposure = false;
    bool exposure_reset_now = false;
    bool run_exposure_now = false;
    bool has_local_shadow_or_cookie = false;
    bool has_non_baked_dir = false;
    uint32_t cur_froxel_parity = 0u;

    VkPipelineStageFlags2 rt_stage_bit = VK_PIPELINE_STAGE_2_NONE;
    VkBuffer fg_buf = VK_NULL_HANDLE;
    VkDescriptorSet bindless_set = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;

    VkPipeline godray_pipe = VK_NULL_HANDLE;
    bool run_screen_godrays = false;
    uint32_t draw_calls = 0u;
    uint32_t pipe_binds = 0u;
    uint32_t push_bytes = 0u;
    double cpu_shadow_ms = 0.0;
    std::chrono::steady_clock::time_point t_after_pass1{};
    std::chrono::steady_clock::time_point t_after_pass2{};
    std::chrono::steady_clock::time_point t_after_pass3{};
};

struct WorldRenderer::Impl {
    rhi::vk::VkDeviceContext* rhi = nullptr;
    GraphicsConfig graphics{};
    rhi::SampleCount active_samples = rhi::SampleCount::Count4;

    // Retained SPIR-V bytecode for fast in-place MSAA pipeline recreation (via VkPipelineCache)
    std::vector<std::byte> world_vs_spv;
    std::vector<std::byte> world_ps_spv;
    std::vector<std::byte> world_baked_ps_spv;
    std::vector<std::byte> world_local_ps_spv;
    std::vector<std::byte> world_terrain_ps_spv;
    std::vector<std::byte> world_local_terrain_ps_spv;
    std::vector<std::byte> world_simple_ps_spv;
    std::vector<std::byte> world_simple_baked_ps_spv;
    std::vector<std::byte> world_simple_local_ps_spv;
    std::vector<std::byte> world_alphatest_ps_spv;
    std::vector<std::byte> rt_prepass_world_vs_spv;
    std::vector<std::byte> rt_prepass_world_ps_spv;
    std::vector<std::byte> rt_prepass_prop_vs_spv;
    std::vector<std::byte> rt_prepass_prop_skinned_vs_spv;
    std::vector<std::byte> rt_prepass_prop_ps_spv;
    std::vector<std::byte> rt_water_prepass_ps_spv;
    std::vector<std::byte> prop_vs_spv;
    std::vector<std::byte> prop_skinned_vs_spv;
    std::vector<std::byte> prop_ps_spv;
    std::vector<std::byte> prop_simple_ps_spv;
    std::vector<std::byte> prop_simple_alphatest_ps_spv;
    std::vector<std::byte> prop_coverage_ps_spv;
    std::vector<std::byte> prop_simple_coverage_ps_spv;
    std::vector<std::byte> prop_baked_coverage_ps_spv;
    std::vector<std::byte> prop_alphatest_ps_spv;
    std::vector<std::byte> teeth_ps_spv;
    std::vector<std::byte> eyes_ps_spv;
    std::vector<std::byte> eye_refract_ps_spv;
    std::vector<std::byte> sky_vs_spv;
    std::vector<std::byte> sky_ps_spv;
    std::vector<std::byte> water_vs_spv;
    std::vector<std::byte> water_ps_spv;
    std::vector<std::byte> water_1x_ps_spv;
    std::vector<std::byte> sprite_vs_spv;
    std::vector<std::byte> sprite_ps_spv;
    std::vector<std::byte> particle_vs_spv;
    std::vector<std::byte> particle_alpha_ps_spv;
    std::vector<std::byte> particle_additive_ps_spv;

    // Pipelines (handles + cached raw VkPipeline to avoid slot/generation lookup per draw)
    rhi::PipelineHandle skybox_pipe{};
    rhi::PipelineHandle world_opaque_cull_back_pipe{};
    rhi::PipelineHandle world_baked_opaque_cull_back_pipe{};
    rhi::PipelineHandle world_local_opaque_cull_back_pipe{};
    rhi::PipelineHandle world_terrain_opaque_cull_back_pipe{};
    rhi::PipelineHandle world_local_terrain_opaque_cull_back_pipe{};
    rhi::PipelineHandle world_simple_opaque_cull_back_pipe{};
    rhi::PipelineHandle world_simple_baked_opaque_cull_back_pipe{};
    rhi::PipelineHandle world_simple_local_opaque_cull_back_pipe{};
    rhi::PipelineHandle world_opaque_no_cull_pipe{};
    rhi::PipelineHandle world_alpha_test_cull_back_pipe{};
    rhi::PipelineHandle world_alpha_test_no_cull_pipe{};
    rhi::PipelineHandle world_translucent_cull_back_pipe{};
    rhi::PipelineHandle world_translucent_no_cull_pipe{};
    rhi::PipelineHandle world_additive_cull_back_pipe{};
    rhi::PipelineHandle world_additive_no_cull_pipe{};
    rhi::PipelineHandle world_decal_modulate_pipe{};
    rhi::PipelineHandle prop_opaque_cull_back_pipe{};
    rhi::PipelineHandle prop_simple_cull_back_pipe{};
    rhi::PipelineHandle prop_simple_no_cull_pipe{};
    rhi::PipelineHandle prop_simple_alpha_test_cull_back_pipe{};
    rhi::PipelineHandle prop_simple_alpha_test_no_cull_pipe{};
    rhi::PipelineHandle prop_opaque_no_cull_pipe{};
    rhi::PipelineHandle prop_alpha_test_cull_back_pipe{};
    rhi::PipelineHandle prop_alpha_test_no_cull_pipe{};
    rhi::PipelineHandle prop_translucent_pipe{};
    rhi::PipelineHandle prop_additive_pipe{};
    rhi::PipelineHandle prop_decal_modulate_pipe{};
    rhi::PipelineHandle skinned_prop_opaque_cull_back_pipe{};
    rhi::PipelineHandle skinned_prop_opaque_no_cull_pipe{};
    rhi::PipelineHandle skinned_prop_alpha_test_cull_back_pipe{};
    rhi::PipelineHandle skinned_prop_alpha_test_no_cull_pipe{};
    rhi::PipelineHandle skinned_prop_translucent_pipe{};
    rhi::PipelineHandle skinned_prop_additive_pipe{};
    rhi::PipelineHandle skinned_prop_decal_modulate_pipe{};
    rhi::PipelineHandle teeth_opaque_pipe{};
    rhi::PipelineHandle teeth_opaque_no_cull_pipe{};
    rhi::PipelineHandle teeth_skinned_opaque_pipe{};
    rhi::PipelineHandle teeth_skinned_opaque_no_cull_pipe{};
    rhi::PipelineHandle eyes_opaque_pipe{};
    rhi::PipelineHandle eyes_opaque_no_cull_pipe{};
    rhi::PipelineHandle eyes_skinned_opaque_pipe{};
    rhi::PipelineHandle eyes_skinned_opaque_no_cull_pipe{};
    rhi::PipelineHandle eye_refract_opaque_pipe{};
    rhi::PipelineHandle eye_refract_opaque_no_cull_pipe{};
    rhi::PipelineHandle eye_refract_skinned_opaque_pipe{};
    rhi::PipelineHandle eye_refract_skinned_opaque_no_cull_pipe{};
    rhi::PipelineHandle water_pipe{};
    rhi::PipelineHandle water_depth_only_pipe{};
    rhi::PipelineHandle sprite_alpha_pipe{};
    rhi::PipelineHandle sprite_additive_pipe{};
    rhi::PipelineHandle particle_alpha_pipe{};
    rhi::PipelineHandle particle_additive_pipe{};
    rhi::PipelineHandle exposure_pipe{};
    rhi::PipelineHandle cluster_build_pipe{};
    rhi::PipelineHandle cluster_cull_pipe{};
    rhi::PipelineHandle tonemap_pipe{};
    rhi::PipelineHandle tonemap_1x_pipe{};
    rhi::PipelineHandle post_aa_pipe{};
    rhi::PipelineHandle bloom_prefilter_pipe{};
    rhi::PipelineHandle bloom_downsample_pipe{};
    rhi::PipelineHandle bloom_upsample_pipe{};
    rhi::PipelineHandle bloom_spd_cs_pipe{};
    rhi::PipelineHandle bloom_prefilter_cs_pipe{};
    rhi::PipelineHandle bloom_downsample_cs_pipe{};
    rhi::PipelineHandle bloom_upsample_cs_pipe{};
    rhi::PipelineHandle refl_world_cull_back_pipe{};
    rhi::PipelineHandle monitor_world_pipe{};
    rhi::PipelineHandle monitor_prop_pipe{};
    rhi::PipelineHandle monitor_skinned_prop_pipe{};
    std::array<std::array<rhi::PipelineHandle, 2>, 3> monitor_special_prop_pipe{};
    std::array<rhi::PipelineHandle, 3> monitor_world_translucent_pipe{};
    std::array<rhi::PipelineHandle, 2> monitor_world_translucent_cull_back_pipe{};
    std::array<rhi::PipelineHandle, 3> monitor_prop_translucent_pipe{};
    std::array<rhi::PipelineHandle, 3> monitor_skinned_translucent_pipe{};
    rhi::PipelineHandle refl_world_no_cull_pipe{};
    rhi::PipelineHandle refl_prop_cull_back_pipe{};
    rhi::PipelineHandle refl_prop_no_cull_pipe{};
    rhi::PipelineHandle refl_skinned_prop_cull_back_pipe{};
    rhi::PipelineHandle refl_skinned_prop_no_cull_pipe{};
    rhi::PipelineHandle refl_teeth_pipe{};
    rhi::PipelineHandle refl_teeth_no_cull_pipe{};
    rhi::PipelineHandle refl_teeth_skinned_pipe{};
    rhi::PipelineHandle refl_teeth_skinned_no_cull_pipe{};
    rhi::PipelineHandle refl_eyes_pipe{};
    rhi::PipelineHandle refl_eyes_no_cull_pipe{};
    rhi::PipelineHandle refl_eyes_skinned_pipe{};
    rhi::PipelineHandle refl_eyes_skinned_no_cull_pipe{};
    rhi::PipelineHandle refl_eye_refract_pipe{};
    rhi::PipelineHandle refl_eye_refract_no_cull_pipe{};
    rhi::PipelineHandle refl_eye_refract_skinned_pipe{};
    rhi::PipelineHandle refl_eye_refract_skinned_no_cull_pipe{};
    rhi::PipelineHandle refl_skybox_pipe{};
    rhi::PipelineHandle shadow_world_pipe{};
    rhi::PipelineHandle shadow_world_at_pipe{};
    rhi::PipelineHandle shadow_prop_pipe{};
    rhi::PipelineHandle shadow_prop_at_pipe{};
    rhi::PipelineHandle shadow_prop_skinned_pipe{};
    rhi::PipelineHandle shadow_prop_skinned_at_pipe{};
    rhi::PipelineHandle froxel_inject_pipe{};
    rhi::PipelineHandle froxel_integrate_pipe{};
    rhi::PipelineHandle godray_screen_pipe{};
    rhi::PipelineHandle godray_screen_1x_pipe{};
    rhi::PipelineHandle godray_composite_pipe{};
    rhi::PipelineHandle vol_composite_pipe{};
    rhi::PipelineHandle vol_composite_1x_pipe{};
    rhi::PipelineHandle depth_froxel_max_pipe{};
    rhi::PipelineHandle depth_froxel_max_1x_pipe{};
    VkPipeline vk_skybox_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_baked_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_local_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_terrain_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_local_terrain_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_simple_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_simple_baked_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_simple_local_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_opaque_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_alpha_test_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_alpha_test_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_translucent_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_translucent_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_additive_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_additive_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_decal_modulate_pipe = VK_NULL_HANDLE;
    VkPipeline vk_prop_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_prop_simple_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_prop_simple_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_prop_simple_alpha_test_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_prop_simple_alpha_test_no_cull_pipe = VK_NULL_HANDLE;
    std::array<rhi::PipelineHandle, 2> prop_baked_coverage_pipes{};
    std::array<VkPipeline, 2> vk_prop_baked_coverage_pipes{};
    VkPipeline vk_prop_opaque_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_prop_alpha_test_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_prop_alpha_test_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_prop_translucent_pipe = VK_NULL_HANDLE;
    VkPipeline vk_prop_additive_pipe = VK_NULL_HANDLE;
    VkPipeline vk_prop_decal_modulate_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_opaque_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_alpha_test_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_alpha_test_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_translucent_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_additive_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_decal_modulate_pipe = VK_NULL_HANDLE;

    // Unified VK_KHR_ray_tracing_pipeline & lazy RT prepass / reflection / contact-shadow targets
    std::filesystem::path rt_shader_dir;
    RtScene rt_scene{};
    RtPipeline rt_pipeline{};
    DdgiVolume ddgi_volume{};
    std::optional<DdgiQuality> ddgi_failed_quality;
    rhi::PipelineHandle rt_prepass_world_cull_pipe{};
    rhi::PipelineHandle rt_prepass_world_nocull_pipe{};
    rhi::PipelineHandle rt_prepass_prop_cull_pipe{};
    rhi::PipelineHandle rt_prepass_prop_nocull_pipe{};
    rhi::PipelineHandle rt_prepass_skinned_cull_pipe{};
    rhi::PipelineHandle rt_prepass_skinned_nocull_pipe{};
    rhi::PipelineHandle rt_water_prepass_pipe{};
    rhi::PipelineHandle rt_denoise_temporal_pipe{};
    rhi::PipelineHandle rt_denoise_atrous_pipe{};
    rhi::PipelineHandle rt_reflect_opaque_cs_pipe{};
    VkPipeline vk_rt_prepass_world_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_prepass_world_nocull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_prepass_prop_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_prepass_prop_nocull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_prepass_skinned_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_prepass_skinned_nocull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_water_prepass_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_denoise_temporal_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_denoise_atrous_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_reflect_opaque_cs_pipe = VK_NULL_HANDLE;

    rhi::TextureHandle rt_opaque_depth_tex{};
    rhi::TextureHandle rt_normal_mask_tex{};
    rhi::TextureHandle rt_contact_vis_tex{};
    rhi::TextureHandle rt_reflect_tex{};
    rhi::TextureHandle rt_reflect_hit_dist_tex{};
    std::array<rhi::TextureHandle, 2> rt_refl_history_tex{};
    std::array<rhi::TextureHandle, 2> rt_refl_moments_tex{};
    rhi::TextureHandle rt_refl_atrous_ping_tex{};
    std::array<rhi::TextureHandle, 2> rt_prev_normal_rough_tex{};
    std::array<rhi::TextureHandle, 2> rt_prev_depth_tex{};
    rhi::TextureHandle rt_water_depth_tex{};
    rhi::TextureHandle rt_water_normal_tex{};
    rhi::TextureHandle rt_water_reflect_tex{};
    uint32_t rt_targets_w = 0u;
    uint32_t rt_targets_h = 0u;
    uint32_t rt_refl_w = 0u;
    uint32_t rt_refl_h = 0u;
    uint32_t rt_frame_index = 0u;
    uint32_t rt_history_ping = 0u;
    glm::vec3 rt_prev_cam_pos{ 0.0f };
    bool rt_history_reset_pending = true;
    // Layout state survives a logical history reset until the resources are replaced.
    std::array<bool, 2> rt_history_initialized{ false, false };
    bool rt_atrous_ping_initialized = false;
    bool rt_denoiser_allocation_failed = false;
    bool rt_targets_allocated = false;
    bool rt_fallback_warned = false;
    std::vector<RtDynamicBrushFrameState> scratch_rt_brushes;
    std::vector<RtDynamicPropFrameState> scratch_rt_props;
    std::vector<RtSkinnedFrameState> scratch_rt_skinned;
    VkPipeline vk_teeth_opaque_pipe = VK_NULL_HANDLE;
    VkPipeline vk_teeth_opaque_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_teeth_skinned_opaque_pipe = VK_NULL_HANDLE;
    VkPipeline vk_teeth_skinned_opaque_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_eyes_opaque_pipe = VK_NULL_HANDLE;
    VkPipeline vk_eyes_opaque_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_eyes_skinned_opaque_pipe = VK_NULL_HANDLE;
    VkPipeline vk_eyes_skinned_opaque_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_eye_refract_opaque_pipe = VK_NULL_HANDLE;
    VkPipeline vk_eye_refract_opaque_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_eye_refract_skinned_opaque_pipe = VK_NULL_HANDLE;
    VkPipeline vk_eye_refract_skinned_opaque_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_water_pipe = VK_NULL_HANDLE;
    VkPipeline vk_water_depth_only_pipe = VK_NULL_HANDLE;
    VkPipeline vk_sprite_alpha_pipe = VK_NULL_HANDLE;
    VkPipeline vk_sprite_additive_pipe = VK_NULL_HANDLE;
    VkPipeline vk_particle_alpha_pipe = VK_NULL_HANDLE;
    VkPipeline vk_particle_additive_pipe = VK_NULL_HANDLE;
    VkPipeline vk_exposure_pipe = VK_NULL_HANDLE;
    VkPipeline vk_cluster_build_pipe = VK_NULL_HANDLE;
    VkPipeline vk_cluster_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_tonemap_pipe = VK_NULL_HANDLE;
    VkPipeline vk_tonemap_1x_pipe = VK_NULL_HANDLE;
    VkPipeline vk_post_aa_pipe = VK_NULL_HANDLE;
    VkPipeline vk_bloom_prefilter_pipe = VK_NULL_HANDLE;
    VkPipeline vk_bloom_downsample_pipe = VK_NULL_HANDLE;
    VkPipeline vk_bloom_upsample_pipe = VK_NULL_HANDLE;
    VkPipeline vk_bloom_spd_cs_pipe = VK_NULL_HANDLE;
    VkPipeline vk_bloom_prefilter_cs_pipe = VK_NULL_HANDLE;
    VkPipeline vk_bloom_downsample_cs_pipe = VK_NULL_HANDLE;
    VkPipeline vk_bloom_upsample_cs_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_world_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_monitor_world_pipe = VK_NULL_HANDLE;
    VkPipeline vk_monitor_prop_pipe = VK_NULL_HANDLE;
    VkPipeline vk_monitor_skinned_prop_pipe = VK_NULL_HANDLE;
    std::array<std::array<VkPipeline, 2>, 3> vk_monitor_special_prop_pipe{};
    std::array<VkPipeline, 3> vk_monitor_world_translucent_pipe{};
    std::array<VkPipeline, 2> vk_monitor_world_translucent_cull_back_pipe{};
    std::array<VkPipeline, 3> vk_monitor_prop_translucent_pipe{};
    std::array<VkPipeline, 3> vk_monitor_skinned_translucent_pipe{};
    VkPipeline vk_refl_world_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_prop_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_prop_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_skinned_prop_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_skinned_prop_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_teeth_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_teeth_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_teeth_skinned_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_teeth_skinned_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_eyes_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_eyes_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_eyes_skinned_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_eyes_skinned_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_eye_refract_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_eye_refract_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_eye_refract_skinned_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_eye_refract_skinned_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_refl_skybox_pipe = VK_NULL_HANDLE;
    VkPipeline vk_shadow_world_pipe = VK_NULL_HANDLE;
    VkPipeline vk_shadow_world_at_pipe = VK_NULL_HANDLE;
    VkPipeline vk_shadow_prop_pipe = VK_NULL_HANDLE;
    VkPipeline vk_shadow_prop_at_pipe = VK_NULL_HANDLE;
    VkPipeline vk_shadow_prop_skinned_pipe = VK_NULL_HANDLE;
    VkPipeline vk_shadow_prop_skinned_at_pipe = VK_NULL_HANDLE;
    VkPipeline vk_froxel_inject_pipe = VK_NULL_HANDLE;
    VkPipeline vk_froxel_integrate_pipe = VK_NULL_HANDLE;
    VkPipeline vk_godray_screen_pipe = VK_NULL_HANDLE;
    VkPipeline vk_godray_screen_1x_pipe = VK_NULL_HANDLE;
    VkPipeline vk_godray_composite_pipe = VK_NULL_HANDLE;
    VkPipeline vk_vol_composite_pipe = VK_NULL_HANDLE;
    VkPipeline vk_vol_composite_1x_pipe = VK_NULL_HANDLE;
    VkPipeline vk_depth_froxel_max_pipe = VK_NULL_HANDLE;
    VkPipeline vk_depth_froxel_max_1x_pipe = VK_NULL_HANDLE;

    // Fallback 1x1 white linear texture + persistent global buffers (prop lights, frame globals, exposure, water mats)
    rhi::TextureHandle white_fallback_tex{};
    uint32_t white_fallback_bindless = 0;
    rhi::BufferHandle dummy_prop_light_buffer{};
    rhi::BufferHandle dummy_water_mat_buffer{};
    rhi::BufferHandle frame_globals_buffer{};
    rhi::BufferHandle exposure_buffer{};
    rhi::BufferHandle lights_buffer{};
    rhi::BufferHandle cluster_aabb_buffer{};
    rhi::BufferHandle cluster_grid_buffer{};
    rhi::BufferHandle cluster_indices_buffer{};
    rhi::BufferHandle bone_matrices_buffer{};
    scene::SkinMatrix3x4* bone_matrices_mapped = nullptr;
    bool bone_matrices_initialized = false;
    rhi::BufferHandle world_draws_buffer{};
    rhi::BufferHandle prop_draws_buffer{};
    rhi::BufferHandle indirect_cmds_buffer{};
    rhi::BufferHandle particle_instances_buffer{};
    WorldDrawDataGpu* world_draws_mapped = nullptr;
    PropDrawDataGpu* prop_draws_mapped = nullptr;
    VkDrawIndexedIndirectCommand* indirect_cmds_mapped = nullptr;
    VkBuffer vk_indirect_cmds_buf = VK_NULL_HANDLE;
    GpuParticleInstance* particle_instances_mapped = nullptr;
    VkBuffer vk_particle_instances_buf = VK_NULL_HANDLE;
    uint32_t draw_ring_slot = 0u;
    uint32_t world_draw_cursor = 0u;
    uint32_t prop_draw_cursor = 0u;
    uint32_t indirect_cmd_cursor = 0u;
    uint32_t particle_instance_cursor = 0u;
    std::vector<ParticleSortItem> scratch_particle_alpha_sort;
    std::vector<GpuParticleInstance> scratch_particle_alpha_gpu;
    std::vector<GpuParticleInstance> scratch_particle_additive_gpu;
    bool use_mdi = false;
    bool draw_ring_overflow_warned = false;
    bool exposure_needs_reset = true;
    uint32_t exposure_frame_counter = 0u;
    float exposure_accum_dt = 0.0f;
    uint32_t last_cluster_width = 0;
    uint32_t last_cluster_height = 0;
    float last_cluster_fov43 = 0.0f;
    float last_cluster_z_near = 0.0f;
    float last_cluster_z_far = 0.0f;
    bool cluster_aabbs_dirty = true;
    bool cluster_buffers_initialized = false;
    rhi::BufferHandle shadow_slots_buffer{};
    rhi::TextureHandle shadow_atlas_tex{};
    uint32_t shadow_atlas_size = 0u;
    uint32_t shadow_atlas_height = 0u;
    bool shadow_atlas_initialized = false;
    uint64_t last_shadow_hash = 0u;
    struct ShadowCasterCmd {
        int32_t vertex_offset = 0;
        uint32_t index_count = 0;
        uint32_t first_index = 0;
        uint32_t draw_idx = 0;
        glm::vec3 bounds_min{ 0.0f };
        glm::vec3 bounds_max{ 0.0f };
        bool alpha_test = false;
        bool dynamic = false;
        glm::mat4 model{ 1.0f };
    };
    struct ShadowRange {
        glm::vec3 bounds_min;
        glm::vec3 bounds_max;
        uint32_t first_index;
        uint32_t index_count;
    };
    struct StaticShadowTile {
        glm::mat4 view_proj{};
        std::vector<VkDrawIndexedIndirectCommand> draws;
        bool valid = false;
    };
    std::array<StaticShadowTile, k_shadow_atlas_capacity> static_shadow_tiles;
    std::vector<ShadowRange> static_shadow_world;
    std::vector<entt::entity> static_shadow_cutouts;
    std::vector<ShadowCasterCmd> scratch_sw_at;
    std::vector<ShadowCasterCmd> scratch_sw_dyn;
    std::vector<ShadowCasterCmd> scratch_sp_opq;
    std::vector<ShadowCasterCmd> scratch_sp_at;
    std::vector<ShadowCasterCmd> scratch_ssk_opq;
    std::vector<ShadowCasterCmd> scratch_ssk_at;
    rhi::TextureHandle froxel_scatter_a{};
    rhi::TextureHandle froxel_scatter_b{};
    rhi::TextureHandle froxel_integrated_tex{};
    bool froxel_textures_initialized = false;
    uint32_t froxel_parity = 0u;
    rhi::TextureHandle godray_tex{};
    uint32_t godray_bindless = 0u;
    uint32_t godray_width = 0u;
    uint32_t godray_height = 0u;
    bool godray_initialized = false;
    // Exact conservative 160x90 froxel max-depth tile buffer (57 KB R32Float)
    rhi::TextureHandle froxel_max_depth_tex{};
    uint32_t froxel_max_depth_bindless = 0u;
    bool froxel_max_depth_initialized = false;
    // Full-res 1x linear view-depth buffer (R32Float, 4x denser L2 cache than 4x MSAA D32F for froxel compositing)
    rhi::TextureHandle linear_depth_1x_tex{};
    uint32_t linear_depth_1x_bindless = 0u;
    bool linear_depth_1x_initialized = false;
    std::vector<ShadowSlotDataGpu> scratch_shadow_slots;
    std::vector<glm::vec4> scratch_non_baked_spheres; // xyz = pos, w = radius^2
    glm::vec3 non_baked_union_min{ 0.0f };
    glm::vec3 non_baked_union_max{ 0.0f };
    bool has_non_baked_dir_this_frame = false;
    std::optional<MapVisualOverride> map_override;
    glm::mat4 prev_world_view_proj{ 1.0f };
    glm::vec3 prev_cam_origin{ 0.0f };
    glm::vec3 prev_cam_forward{ 1.0f, 0.0f, 0.0f };
    bool has_prev_frame_camera = false;
    bool froxel_history_reset_pending = true;
    std::vector<std::byte> shadow_world_vs_spv;
    std::vector<std::byte> shadow_prop_vs_spv;
    std::vector<std::byte> shadow_prop_skinned_vs_spv;
    std::vector<std::byte> shadow_at_world_ps_spv;
    std::vector<std::byte> shadow_at_prop_ps_spv;
    entt::registry render_registry;
    std::vector<GpuLightDataGpu> scratch_gpu_lights;
    std::vector<GpuLightDataGpu> scratch_dir_lights;

    // Offscreen HDR 4x MSAA + 1x resolve + 4x depth targets (+ lazy water targets when scene has water)
    rhi::TextureFormat hdr_format = rhi::TextureFormat::Rgba16Float;
    uint32_t target_width = 0;
    uint32_t target_height = 0;
    uint32_t refl_width = 0;
    uint32_t refl_height = 0;
    rhi::TextureHandle hdr_msaa_tex{};
    rhi::TextureHandle hdr_resolve_tex{};
    rhi::TextureHandle hdr_refract_tex{};
    rhi::TextureHandle post_aa_tex{};
    std::array<rhi::TextureHandle, k_bloom_mip_count> bloom_tex{};
    std::array<uint32_t, k_bloom_mip_count> bloom_bindless{};
    std::array<uint32_t, k_bloom_mip_count> bloom_width{};
    std::array<uint32_t, k_bloom_mip_count> bloom_height{};
    bool bloom_initialized = false;
    uint32_t post_aa_bindless = 0;
    uint32_t post_aa_width = 0;
    uint32_t post_aa_height = 0;
    bool post_aa_initialized = false;
    rhi::TextureHandle depth_msaa_tex{};
    rhi::TextureHandle refl_color_tex{};
    rhi::TextureHandle refl_depth_tex{};
    rhi::TextureHandle monitor_color_tex{};
    rhi::TextureHandle monitor_depth_tex{};
    uint32_t monitor_color_bindless = rhi::k_invalid_bindless_index;
    bool monitor_color_initialized = false;
    bool monitor_depth_initialized = false;
    std::vector<formats::MonitorCamera> monitor_cameras;
    uint32_t hdr_resolve_bindless = 0;
    uint32_t hdr_refract_bindless = 0;
    uint32_t refl_color_bindless = 0;
    uint32_t depth_1x_bindless = 0;
    bool hdr_resolve_initialized = false;
    bool hdr_refract_initialized = false;
    bool hdr_msaa_initialized = false;
    VkImageLayout depth_msaa_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool refl_color_initialized = false;
    bool refl_depth_initialized = false;
    bool scene_has_water = false;
    bool scene_has_refract = false;
    rhi::BufferHandle cubemap_probes_buffer{};
    rhi::BufferHandle dummy_cubemap_probes_buffer{};
    uint32_t cubemap_probe_count = 0u;
    std::vector<ProjectedTextureGpu> projected_textures;
    rhi::TextureHandle lut_tex{};
    uint32_t lut_bindless = 0xFFFFFFFFu;
    float lut_size = 0.0f;
    ColorGradePreset lut_cached_preset = ColorGradePreset::None;
    std::string lut_cached_path;
    std::vector<uint8_t> scene_cc_raw_lut;
    bool lut_cached_has_vfs_raw = false;

    // Active scene GPU resources
    bool has_scene = false;
    rhi::BufferHandle vertex_buffer{};
    VkIndexType world_index_type = VK_INDEX_TYPE_UINT32;
    VkIndexType water_index_type = VK_INDEX_TYPE_UINT32;
    VkIndexType prop_index_type = VK_INDEX_TYPE_UINT32;
    VkIndexType skinned_index_type = VK_INDEX_TYPE_UINT32;
    rhi::BufferHandle index_buffer{};
    uint32_t index_count = 0;
    rhi::BufferHandle water_vertex_buffer{};
    rhi::BufferHandle water_index_buffer{};
    rhi::BufferHandle prop_vertex_buffer{};
    rhi::BufferHandle prop_index_buffer{};
    rhi::BufferHandle skinned_vertex_buffer{};
    rhi::BufferHandle skinned_index_buffer{};
    rhi::BufferHandle prop_light_buffer{};
    std::vector<formats::ParsedSkeleton> skeletons;
    std::vector<scene::SkinMatrix3x4> scratch_bone_matrices;
    scene::SkeletonPoseScratch scratch_pose;
    std::vector<scene::SkinMatrix3x4> scratch_entity_skin_mats;
    std::vector<PoseEvalJob> scratch_pose_jobs;
    std::unordered_map<uint32_t, const DynamicAnimState*> scratch_anim_lookup;
    std::unordered_map<uint32_t, const physics::RopePose*> scratch_rope_lookup;
    ThreadPool* thread_pool = nullptr;
    rhi::BufferHandle water_materials_buffer{};
    rhi::TextureHandle lightmap_tex{};
    uint32_t lightmap_bindless = 0;
    std::vector<rhi::TextureHandle> scene_textures;
    std::vector<rhi::TextureHandle> extra_anim_frame_textures;
    std::vector<GpuMaterial> gpu_materials;
    std::vector<CpuWaterMaterial> cpu_water_materials;
    std::vector<WaterMaterialGpu> scratch_water_mats_gpu;
    ecs::EntityHandleTable dynamic_entity_map;
    std::unordered_map<uint32_t, std::vector<entt::entity>> template_prop_batches;
    std::unordered_map<uint32_t, std::vector<entt::entity>> dynamic_clone_batches;
    std::vector<entt::entity> dirty_dynamic_entities;
    std::unordered_map<uint32_t, entt::entity> sprite_entity_map;
    std::vector<entt::entity> dirty_sprites;
    std::array<uint32_t, 6> sky_face_bindless{};
    std::array<bool, 6> sky_face_present{};
    std::array<uint32_t, 6> sky_face_hdr_mode{};
    std::array<float, 6> sky_face_v_scale{};
    bool sky_is_hdr = false;
    bool sky_is_complete = false;

    // Reusable per-frame scratch buffers (zero steady-state heap allocations)
    EntityBatchLists scratch_vis;
    std::vector<entt::entity> scratch_sky3d_water;
    std::vector<entt::entity> scratch_world_water;
    std::vector<entt::entity> scratch_sky3d_sprites;
    std::vector<entt::entity> scratch_world_sprites;
    std::vector<entt::entity> scratch_sky3d_prop_opaque;
    std::vector<entt::entity> scratch_sky3d_prop_alpha_test;
    std::vector<entt::entity> scratch_sky3d_prop_translucent;
    std::vector<entt::entity> scratch_world_prop_opaque;
    std::vector<entt::entity> scratch_world_prop_alpha_test;
    std::vector<entt::entity> scratch_world_prop_translucent;
    std::vector<entt::entity> scratch_refl_world_opaque;
    std::vector<entt::entity> scratch_monitor_world;
    std::vector<entt::entity> scratch_monitor_props;
    std::vector<entt::entity> scratch_monitor_translucent_world;
    std::vector<entt::entity> scratch_monitor_translucent_props;
    std::vector<entt::entity> scratch_refl_world_alpha_test;
    std::vector<entt::entity> scratch_refl_prop_opaque;
    std::vector<entt::entity> scratch_refl_prop_alpha_test;
    std::vector<entt::entity> scratch_refl_sky3d_opaque;
    std::vector<entt::entity> scratch_refl_sky3d_alpha_test;
    std::vector<entt::entity> scratch_refl_sky3d_prop_opaque;
    std::vector<entt::entity> scratch_refl_sky3d_prop_alpha_test;
    std::vector<TranslucentDrawItem> scratch_translucent_items;
    std::vector<SortDrawKey> scratch_sort_keys;
    StaticCullSoa static_world_cull;
    StaticCullSoa static_sky3d_world_cull;
    StaticCullSoa static_prop_cull;
    StaticCullSoa static_sky3d_prop_cull;
    std::vector<uint8_t> scratch_cull_bits;

    // Lightweight BSP visibility data (no duplicated batch/prop/sprite/light arrays)
    scene::WorldScene cull_scene;

    enum class WorldPass { Full, Reflection, Baked, SimpleLocal, Monitor };
    enum class PropLighting { Full, Simple, BakedCoverage };

    // Resource & target lifecycle (world_renderer_resources.cpp)
    VoidResult ensure_water_targets();
    void destroy_water_targets();
    VoidResult create_monitor_targets(uint32_t resolution);
    VoidResult ensure_post_aa_target(uint32_t w, uint32_t h);
    double current_frame_time = 0.0;

    void destroy_post_aa_target();
    void destroy_shadow_resources();
    VoidResult ensure_shadow_resources();
    void destroy_volumetric_resources();
    VoidResult ensure_volumetric_resources(uint32_t width, uint32_t height);
    void destroy_targets();
    void destroy_scene_resources();
    VoidResult recreate_targets_locked(uint32_t width, uint32_t height);
    void destroy_rt_resources(bool keep_pipeline = false);
    VoidResult ensure_rt_resources(uint32_t full_w, uint32_t full_h, uint32_t refl_w, uint32_t refl_h,
                                   bool want_denoiser);
    void destroy_rt_denoiser();
    VoidResult create_rt_denoiser();
    void update_rt_denoiser(bool wanted);
    [[nodiscard]] bool rt_denoiser_ready() const noexcept {
        return vk_rt_denoise_temporal_pipe != VK_NULL_HANDLE && vk_rt_denoise_atrous_pipe != VK_NULL_HANDLE;
    }
    VoidResult ensure_ddgi_resources();
    void ensure_lut_texture();

    // Pipeline lifecycle (world_renderer.cpp)
    void destroy_msaa_pipelines();
    VoidResult rebuild_msaa_pipelines(rhi::SampleCount samples);
    void destroy_pipelines();

    // Draw submission & batch helpers (world_renderer_draws.cpp)
    uint32_t alloc_world_draw(const WorldDrawDataGpu& wd) noexcept;
    uint32_t alloc_prop_draw(const PropDrawDataGpu& pd) noexcept;
    bool push_indirect_cmd(uint32_t cmd_index_count, uint32_t first_index, uint32_t first_instance,
                           uint32_t& io_cmd_idx, int32_t vertex_offset = 0) noexcept;
    void flush_indirect_run(VkCommandBuffer cmd, uint32_t run_start, uint32_t run_count,
                            uint32_t& io_draw_calls) const noexcept;
    [[nodiscard]] uint32_t resolve_animated_base_tex(const GpuMaterial& mat) const noexcept;
    WorldDrawDataGpu build_world_draw_data(const RenderWorldBatchComponent& batch, const CullBoundsComponent& cb,
                                           const GpuMaterial& mat, const CameraParams& camera) const noexcept;
    bool build_prop_draw_data(entt::entity e, const RenderPropBatchComponent& pb, const CullBoundsComponent& cb,
                              const GpuMaterial& mat, const CameraParams& camera,
                              PropDrawDataGpu& out_pd) const noexcept;
    [[nodiscard]] bool batch_intersects_non_baked_local_lights(const glm::vec3& bmin,
                                                               const glm::vec3& bmax) const noexcept;
    void draw_batch_list(VkCommandBuffer cmd, std::vector<entt::entity>& batch_entities, const glm::mat4& view_proj,
                         const glm::vec3& sort_ref_pos, scene::RenderPassKind pass_kind, const CameraParams& camera,
                         uint32_t& io_draw_calls, uint32_t& io_pipe_binds, uint32_t& io_push_bytes,
                         WorldPass pass = WorldPass::Full, bool use_rt_pipes = false);
    void draw_prop_batch_list(VkCommandBuffer cmd, std::vector<entt::entity>& batch_entities, VkBuffer prop_vb,
                              VkBuffer prop_ib, VkBuffer skinned_vb, VkBuffer skinned_ib, const glm::mat4& view_proj,
                              const glm::vec3& sort_ref_pos, scene::RenderPassKind pass_kind,
                              const CameraParams& camera, uint32_t& io_draw_calls, uint32_t& io_pipe_binds,
                              uint32_t& io_push_bytes, bool use_refl_pipes = false,
                              PropLighting lighting = PropLighting::Full, bool monitor_pass = false,
                              bool use_rt_pipes = false);
    void draw_translucent_interleaved(VkCommandBuffer cmd, const std::vector<entt::entity>& world_list,
                                      const std::vector<entt::entity>& prop_list, VkBuffer world_vb, VkBuffer world_ib,
                                      VkBuffer prop_vb, VkBuffer prop_ib, VkBuffer skinned_vb, VkBuffer skinned_ib,
                                      const glm::vec3& ref_pos, const glm::mat4& view_proj, const CameraParams& camera,
                                      uint32_t& io_draw_calls, uint32_t& io_pipe_binds, uint32_t& io_push_bytes,
                                      bool monitor_pass = false);
    void draw_water_list(VkCommandBuffer cmd, std::vector<entt::entity>& water_list, VkBuffer world_vb,
                         VkBuffer world_ib, const glm::mat4& view_proj, const glm::vec3& sort_ref_pos,
                         uint32_t refract_tex_bindless, uint32_t depth_1x_tex_bindless, bool has_depth_tex,
                         bool simple_water, bool no_sun_glint, bool depth_only, uint32_t& io_draw_calls,
                         uint32_t& io_pipe_binds, uint32_t& io_push_bytes, VkPipeline pipe_override = VK_NULL_HANDLE);
    void draw_sprite_list(VkCommandBuffer cmd, std::vector<entt::entity>& sprite_entities, const glm::mat4& view_proj,
                          const glm::vec3& cam_pos, const glm::vec3& cam_right, const glm::vec3& cam_up, float sim_time,
                          uint32_t& io_draw_calls, uint32_t& io_pipe_binds, uint32_t& io_push_bytes);
    void upload_and_draw_particles(VkCommandBuffer cmd, std::span<const DynamicParticleState> particles, bool is_sky3d,
                                   const glm::mat4& view_proj, const glm::vec3& cam_pos, const glm::vec3& cam_right,
                                   const glm::vec3& cam_up, uint32_t& io_draw_calls, uint32_t& io_pipe_binds,
                                   uint32_t& io_push_bytes);

    // Frame pass execution (world_renderer_passes.cpp & world_renderer_post.cpp)
    void record_scene_passes(FrameRecordContext& ctx);
    void record_post_passes(FrameRecordContext& ctx);
};

} // namespace slw::renderer
