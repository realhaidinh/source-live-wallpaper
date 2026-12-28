#include "compact_indices.hpp"
#include "monitor_light_culling.hpp"
#include "rt_pipeline.hpp"
#include "rt_scene.hpp"
#include "shadow_cascade.hpp"
#include "slw/core/binary_reader.hpp"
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
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace slw::renderer {

namespace {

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
constexpr uint32_t k_mat_flag_water_fog = 1u << 18u;
constexpr uint32_t k_mat_flag_has_normal = 1u << 19u;
constexpr uint32_t k_mat_flag_has_depth_tex = 1u << 20u;
constexpr uint32_t k_mat_flag_normal_snorm = 1u << 21u;
constexpr uint32_t k_mat_flag_no_fog = 1u << 22u;
constexpr uint32_t k_mat_flag_water_simple = 1u << 23u;
constexpr uint32_t k_mat_flag_water_no_sun_glint = 1u << 24u;
constexpr uint32_t k_mat_flag_ss_bump = 1u << 25u;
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
    int16_t oct_normal[2]{ 0, 0 };
    glm::vec2 base_uv{ 0.0f };
    uint16_t lightmap_uv[2]{ 0, 0 };
    uint16_t blend_alpha = 0;
    uint16_t bump_lm_stride_u = 0;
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
    encode_oct_snorm16(v.normal, g.oct_normal);
    g.base_uv = v.base_uv;
    g.lightmap_uv[0] = pack_unorm16(v.lightmap_uv.x);
    g.lightmap_uv[1] = pack_unorm16(v.lightmap_uv.y);
    g.blend_alpha = pack_unorm16(v.blend_alpha);
    g.bump_lm_stride_u = scene::float_to_half(v.bump_lm_stride_u);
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

// 704 bytes (matches FrameGlobalsData in shaders/common/types.hlsli)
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
};
static_assert(sizeof(FrameGlobalsGpu) == 768);

// 96 bytes (matches WorldDrawData in shaders/common/types.hlsli)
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
    float _pad_world = 0.0f;
};
static_assert(sizeof(WorldDrawDataGpu) == 96);

// 176 bytes (matches PropDrawData in shaders/common/types.hlsli)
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
    float _pad_prop = 0.0f;
};
static_assert(sizeof(PropDrawDataGpu) == 176);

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

// Builds a 2D-unwrapped 3D LUT strip ((size * size) x size RGBA8Unorm) from either:
//  - an external .cube file,
//  - an external Source .raw 32^3 RGB8 file, or
//  - a built-in procedural ColorGradePreset (size = 16).
bool build_lut_strip_rgba8(ColorGradePreset preset, const std::string& external_path,
                           const std::vector<uint8_t>& vfs_cc_raw, std::vector<uint8_t>& out_rgba8,
                           uint32_t& out_size) {
    out_rgba8.clear();
    out_size = 0u;

    auto pack_entry = [&](uint32_t size, uint32_t r, uint32_t g, uint32_t b, glm::vec3 rgb) {
        const size_t x = static_cast<size_t>(b) * size + r;
        const size_t y = g;
        const size_t stride = static_cast<size_t>(size) * size;
        const size_t idx = (y * stride + x) * 4u;
        const float cr = std::isfinite(rgb.r) ? std::clamp(rgb.r, 0.0f, 1.0f) : 0.0f;
        const float cg = std::isfinite(rgb.g) ? std::clamp(rgb.g, 0.0f, 1.0f) : 0.0f;
        const float cb = std::isfinite(rgb.b) ? std::clamp(rgb.b, 0.0f, 1.0f) : 0.0f;
        out_rgba8[idx + 0u] = static_cast<uint8_t>(cr * 255.0f + 0.5f);
        out_rgba8[idx + 1u] = static_cast<uint8_t>(cg * 255.0f + 0.5f);
        out_rgba8[idx + 2u] = static_cast<uint8_t>(cb * 255.0f + 0.5f);
        out_rgba8[idx + 3u] = 255u;
    };

    auto load_raw_bytes = [&](std::span<const uint8_t> raw) -> bool {
        constexpr uint32_t k_raw_sz = 32u;
        constexpr size_t k_raw_bytes = k_raw_sz * k_raw_sz * k_raw_sz * 3u;
        if (raw.size() != k_raw_bytes) return false;
        out_size = k_raw_sz;
        out_rgba8.resize(static_cast<size_t>(k_raw_sz) * k_raw_sz * k_raw_sz * 4u, 255u);
        for (uint32_t b = 0; b < k_raw_sz; ++b) {
            for (uint32_t g = 0; g < k_raw_sz; ++g) {
                for (uint32_t r = 0; r < k_raw_sz; ++r) {
                    const size_t si = ((static_cast<size_t>(b) * k_raw_sz + g) * k_raw_sz + r) * 3u;
                    pack_entry(k_raw_sz, r, g, b, glm::vec3(raw[si], raw[si + 1u], raw[si + 2u]) / 255.0f);
                }
            }
        }
        return true;
    };

    if (!external_path.empty()) {
        std::ifstream ifs(external_path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            log::warn("Unable to open external LUT file '{}'; falling back to preset", external_path);
        } else {
            const std::streamoff file_sz = ifs.tellg();
            ifs.seekg(0, std::ios::beg);
            const std::string lower = util::to_lower_ascii(external_path);
            if (lower.ends_with(".raw")) {
                constexpr size_t k_raw_bytes = 32u * 32u * 32u * 3u;
                if (file_sz != static_cast<std::streamoff>(k_raw_bytes)) {
                    log::warn("External .raw LUT '{}' has invalid size {} (expected {}); falling back to preset",
                              external_path, file_sz, k_raw_bytes);
                } else {
                    std::vector<uint8_t> raw(k_raw_bytes);
                    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(k_raw_bytes));
                    if (ifs.gcount() == static_cast<std::streamsize>(k_raw_bytes) && load_raw_bytes(raw)) {
                        return true;
                    }
                    log::warn("Failed reading external .raw LUT '{}'", external_path);
                }
            } else {
                // Parse Adobe .cube 3D LUT with hard caps on lines/entries and exact size validation.
                constexpr size_t k_max_cube_lines = 500000u;
                constexpr size_t k_max_cube_entries = 64u * 64u * 64u;
                std::string line;
                uint32_t lut_sz = 0u;
                size_t line_count = 0u;
                bool parse_ok = true;
                std::vector<glm::vec3> entries;
                while (std::getline(ifs, line)) {
                    if (++line_count > k_max_cube_lines) {
                        log::warn("External .cube LUT '{}' exceeded max line limit ({})", external_path,
                                  k_max_cube_lines);
                        parse_ok = false;
                        break;
                    }
                    const std::string_view sv = util::trim_ascii(line);
                    if (sv.empty() || sv[0] == '#') continue;
                    if (util::starts_with_ignore_case(sv, "LUT_3D_SIZE")) {
                        std::istringstream ls{ std::string(sv.substr(11)) };
                        uint32_t n = 0u;
                        ls >> n;
                        if (n < 2u || n > 64u) {
                            log::warn("External .cube LUT '{}' has invalid LUT_3D_SIZE {}", external_path, n);
                            parse_ok = false;
                            break;
                        }
                        lut_sz = n;
                        entries.reserve(static_cast<size_t>(n) * n * n);
                        continue;
                    }
                    if (sv[0] == '-' || (sv[0] >= '0' && sv[0] <= '9') || sv[0] == '.') {
                        if (entries.size() >= k_max_cube_entries) {
                            log::warn("External .cube LUT '{}' exceeded max entry count ({})", external_path,
                                      k_max_cube_entries);
                            parse_ok = false;
                            break;
                        }
                        std::istringstream ls{ std::string(sv) };
                        float r = 0.0f, g = 0.0f, b = 0.0f;
                        if (!(ls >> r >> g >> b) || !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                            log::warn("External .cube LUT '{}' contains invalid/non-finite entry at line {}",
                                      external_path, line_count);
                            parse_ok = false;
                            break;
                        }
                        entries.emplace_back(r, g, b);
                    }
                }
                const size_t expected = static_cast<size_t>(lut_sz) * lut_sz * lut_sz;
                if (parse_ok && lut_sz >= 2u && entries.size() == expected) {
                    out_size = lut_sz;
                    out_rgba8.resize(expected * 4u, 255u);
                    size_t idx = 0u;
                    for (uint32_t b = 0; b < lut_sz; ++b) {
                        for (uint32_t g = 0; g < lut_sz; ++g) {
                            for (uint32_t r = 0; r < lut_sz; ++r) {
                                pack_entry(lut_sz, r, g, b, entries[idx++]);
                            }
                        }
                    }
                    return true;
                }
                if (parse_ok) {
                    log::warn("External .cube LUT '{}' entry count mismatch (got {}, expected {})", external_path,
                              entries.size(), expected);
                }
            }
        }
    }

    if (preset == ColorGradePreset::None && !vfs_cc_raw.empty()) {
        if (load_raw_bytes(vfs_cc_raw)) {
            return true;
        }
    }

    if (preset == ColorGradePreset::None) {
        return false;
    }

    constexpr uint32_t k_proc_sz = 16u;
    out_size = k_proc_sz;
    out_rgba8.resize(static_cast<size_t>(k_proc_sz) * k_proc_sz * k_proc_sz * 4u, 255u);
    const float inv = 1.0f / static_cast<float>(k_proc_sz - 1u);
    for (uint32_t b = 0; b < k_proc_sz; ++b) {
        for (uint32_t g = 0; g < k_proc_sz; ++g) {
            for (uint32_t r = 0; r < k_proc_sz; ++r) {
                glm::vec3 c(static_cast<float>(r) * inv, static_cast<float>(g) * inv, static_cast<float>(b) * inv);
                const float lum = glm::dot(c, glm::vec3(0.2126f, 0.7152f, 0.0722f));
                switch (preset) {
                case ColorGradePreset::WarmCinematic: {
                    const glm::vec3 s_curve = c * c * (3.0f - 2.0f * c);
                    c = glm::mix(c, s_curve, 0.25f);
                    c = glm::mix(c * glm::vec3(0.95f, 0.99f, 1.06f), c * glm::vec3(1.08f, 1.01f, 0.90f), lum);
                    c = glm::mix(glm::vec3(lum), c, 1.08f);
                    break;
                }
                case ColorGradePreset::ColdTeal: {
                    const glm::vec3 s_curve = c * c * (3.0f - 2.0f * c);
                    c = glm::mix(c, s_curve, 0.22f);
                    c = glm::mix(c * glm::vec3(0.88f, 0.98f, 1.08f), c * glm::vec3(1.02f, 1.01f, 0.98f), lum);
                    c = glm::mix(glm::vec3(lum), c, 0.92f);
                    break;
                }
                case ColorGradePreset::HighContrast: {
                    const glm::vec3 s_curve = c * c * (3.0f - 2.0f * c);
                    c = glm::mix(c, s_curve, 0.55f);
                    c = glm::mix(glm::vec3(lum), c, 1.12f);
                    break;
                }
                case ColorGradePreset::VintageFilm: {
                    c = c * 0.92f + glm::vec3(0.045f, 0.040f, 0.032f);
                    c *= glm::vec3(1.06f, 1.01f, 0.92f);
                    c = glm::mix(glm::vec3(lum), c, 0.85f);
                    break;
                }
                case ColorGradePreset::None:
                    break;
                }
                pack_entry(k_proc_sz, r, g, b, c);
            }
        }
    }
    return true;
}

rhi::TextureFormat map_gpu_format(formats::GpuTextureFormat fmt, bool is_srgb) noexcept {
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
    }
    return is_srgb ? rhi::TextureFormat::Rgba8Srgb : rhi::TextureFormat::Rgba8Unorm;
}

struct GpuMaterial {
    uint32_t base_tex_bindless = 0;
    uint32_t base_tex2_bindless = 0;
    uint32_t bump_tex_bindless = 0;
    uint32_t normal_tex_bindless = 0;
    uint32_t env_cubemap_bindless = 0;
    uint32_t env_mask_bindless = 0;
    uint32_t blend_modulate_bindless = 0;
    uint32_t phong_exp_bindless = 0;
    uint32_t detail_tex_bindless = 0;
    uint32_t iris_tex_bindless = 0;
    uint32_t cornea_tex_bindless = 0;
    uint32_t ambient_occl_tex_bindless = 0;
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
    bool is_water = false;
    bool has_base_tex = false;
    scene::RenderPassKind pass_kind = scene::RenderPassKind::Opaque;
    uint32_t packed_env_tint_rg = 0;
    uint32_t packed_env_tint_b_mod = 0;
    uint32_t packed_base_scroll = 0;
    uint32_t packed_tex2_scroll = 0;
    uint32_t water_mat_index = 0;
};

rhi::TextureFilter to_rhi_texture_filter(TextureFilterMode m) noexcept {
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

rhi::SampleCount to_rhi_sample_count(AntiAliasingMode aa) noexcept {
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

thread_local WorkerPoseScratch t_worker_pose_scratch;

} // namespace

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
    rhi::PipelineHandle world_translucent_pipe{};
    rhi::PipelineHandle world_additive_pipe{};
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
    rhi::PipelineHandle skinned_prop_opaque_cull_back_pipe{};
    rhi::PipelineHandle skinned_prop_opaque_no_cull_pipe{};
    rhi::PipelineHandle skinned_prop_alpha_test_cull_back_pipe{};
    rhi::PipelineHandle skinned_prop_alpha_test_no_cull_pipe{};
    rhi::PipelineHandle skinned_prop_translucent_pipe{};
    rhi::PipelineHandle skinned_prop_additive_pipe{};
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
    std::array<rhi::PipelineHandle, 2> monitor_world_translucent_pipe{};
    std::array<rhi::PipelineHandle, 2> monitor_prop_translucent_pipe{};
    std::array<rhi::PipelineHandle, 2> monitor_skinned_translucent_pipe{};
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
    VkPipeline vk_world_translucent_pipe = VK_NULL_HANDLE;
    VkPipeline vk_world_additive_pipe = VK_NULL_HANDLE;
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
    VkPipeline vk_skinned_prop_opaque_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_opaque_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_alpha_test_cull_back_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_alpha_test_no_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_translucent_pipe = VK_NULL_HANDLE;
    VkPipeline vk_skinned_prop_additive_pipe = VK_NULL_HANDLE;

    // Unified VK_KHR_ray_tracing_pipeline & lazy RT prepass / reflection / contact-shadow targets
    std::filesystem::path rt_shader_dir;
    RtScene rt_scene{};
    RtPipeline rt_pipeline{};
    rhi::PipelineHandle rt_prepass_world_cull_pipe{};
    rhi::PipelineHandle rt_prepass_world_nocull_pipe{};
    rhi::PipelineHandle rt_prepass_prop_cull_pipe{};
    rhi::PipelineHandle rt_prepass_prop_nocull_pipe{};
    rhi::PipelineHandle rt_prepass_skinned_cull_pipe{};
    rhi::PipelineHandle rt_prepass_skinned_nocull_pipe{};
    rhi::PipelineHandle rt_water_prepass_pipe{};
    VkPipeline vk_rt_prepass_world_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_prepass_world_nocull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_prepass_prop_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_prepass_prop_nocull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_prepass_skinned_cull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_prepass_skinned_nocull_pipe = VK_NULL_HANDLE;
    VkPipeline vk_rt_water_prepass_pipe = VK_NULL_HANDLE;

    rhi::TextureHandle rt_opaque_depth_tex{};
    rhi::TextureHandle rt_normal_mask_tex{};
    rhi::TextureHandle rt_contact_vis_tex{};
    rhi::TextureHandle rt_reflect_tex{};
    rhi::TextureHandle rt_water_depth_tex{};
    rhi::TextureHandle rt_water_normal_tex{};
    rhi::TextureHandle rt_water_reflect_tex{};
    uint32_t rt_targets_w = 0u;
    uint32_t rt_targets_h = 0u;
    uint32_t rt_refl_w = 0u;
    uint32_t rt_refl_h = 0u;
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
    std::array<VkPipeline, 2> vk_monitor_world_translucent_pipe{};
    std::array<VkPipeline, 2> vk_monitor_prop_translucent_pipe{};
    std::array<VkPipeline, 2> vk_monitor_skinned_translucent_pipe{};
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
    WorldDrawDataGpu* world_draws_mapped = nullptr;
    PropDrawDataGpu* prop_draws_mapped = nullptr;
    VkDrawIndexedIndirectCommand* indirect_cmds_mapped = nullptr;
    VkBuffer vk_indirect_cmds_buf = VK_NULL_HANDLE;
    uint32_t draw_ring_slot = 0u;
    uint32_t world_draw_cursor = 0u;
    uint32_t prop_draw_cursor = 0u;
    uint32_t indirect_cmd_cursor = 0u;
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

    VoidResult ensure_water_targets() {
        if (!rhi || target_width == 0 || target_height == 0) return {};

        if (!hdr_refract_tex.is_valid()) {
            rhi::TextureDesc td{};
            td.width = target_width;
            td.height = target_height;
            td.format = hdr_format;
            td.samples = rhi::SampleCount::Count1;
            td.usage = rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled |
                       rhi::k_texture_usage_transfer_dst;
            td.register_bindless = true;
            auto r = rhi->create_texture(td);
            if (!r) return std::unexpected(r.error());
            hdr_refract_tex = *r;
            hdr_refract_bindless = rhi->get_bindless_index(*r);
            if (hdr_refract_bindless == rhi::k_invalid_bindless_index) {
                rhi->destroy_texture(hdr_refract_tex);
                hdr_refract_tex = {};
                return make_error(ErrorCode::RhiError, "HDR refraction target missing bindless slot");
            }
            hdr_refract_initialized = false;
        }

        const uint32_t rw = (graphics.water_reflection_quality == WaterReflectionQuality::High)
                                ? target_width
                                : std::max(1u, target_width / 2u);
        const uint32_t rh = (graphics.water_reflection_quality == WaterReflectionQuality::High)
                                ? target_height
                                : std::max(1u, target_height / 2u);
        if (refl_width != rw || refl_height != rh) {
            if (refl_color_tex.is_valid()) {
                rhi->destroy_texture(refl_color_tex);
                refl_color_tex = {};
                refl_color_bindless = 0;
                refl_color_initialized = false;
            }
            if (refl_depth_tex.is_valid()) {
                rhi->destroy_texture(refl_depth_tex);
                refl_depth_tex = {};
                refl_depth_initialized = false;
            }
        }
        if (!refl_color_tex.is_valid()) {
            rhi::TextureDesc td{};
            td.width = rw;
            td.height = rh;
            td.format = hdr_format;
            td.samples = rhi::SampleCount::Count1;
            td.usage = rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled;
            td.register_bindless = true;
            auto r = rhi->create_texture(td);
            if (!r) return std::unexpected(r.error());
            refl_color_tex = *r;
            refl_color_bindless = rhi->get_bindless_index(*r);
            if (refl_color_bindless == rhi::k_invalid_bindless_index) {
                rhi->destroy_texture(refl_color_tex);
                refl_color_tex = {};
                return make_error(ErrorCode::RhiError, "Planar reflection color target missing bindless slot");
            }
            refl_color_initialized = false;
        }
        if (!refl_depth_tex.is_valid()) {
            rhi::TextureDesc td{};
            td.width = rw;
            td.height = rh;
            td.format = rhi::TextureFormat::D32Float;
            td.samples = rhi::SampleCount::Count1;
            td.usage = rhi::k_texture_usage_depth_attachment;
            td.register_bindless = false;
            auto r = rhi->create_texture(td);
            if (!r) return std::unexpected(r.error());
            refl_depth_tex = *r;
            refl_depth_initialized = false;
        }
        refl_width = rw;
        refl_height = rh;
        return {};
    }

    void destroy_water_targets() {
        if (!rhi) return;
        if (hdr_refract_tex.is_valid()) {
            rhi->destroy_texture(hdr_refract_tex);
            hdr_refract_tex = {};
        }
        if (refl_color_tex.is_valid()) {
            rhi->destroy_texture(refl_color_tex);
            refl_color_tex = {};
        }
        if (refl_depth_tex.is_valid()) {
            rhi->destroy_texture(refl_depth_tex);
            refl_depth_tex = {};
        }
        hdr_refract_bindless = 0;
        refl_color_bindless = 0;
        refl_width = 0;
        refl_height = 0;
        hdr_refract_initialized = false;
        refl_color_initialized = false;
        refl_depth_initialized = false;
    }

    VoidResult create_monitor_targets(uint32_t resolution) {
        rhi::TextureDesc color{};
        color.width = resolution;
        color.height = resolution;
        color.format = hdr_format;
        color.samples = rhi::SampleCount::Count1;
        color.usage = rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled;
        color.register_bindless = true;
        auto color_result = rhi->create_texture(color);
        if (!color_result) return std::unexpected(color_result.error());
        monitor_color_tex = *color_result;
        monitor_color_bindless = rhi->get_bindless_index(monitor_color_tex);
        if (monitor_color_bindless == rhi::k_invalid_bindless_index) {
            return make_error(ErrorCode::RhiError, "Monitor color target missing bindless slot");
        }
        rhi::TextureDesc depth{};
        depth.width = resolution;
        depth.height = resolution;
        depth.format = rhi::TextureFormat::D32Float;
        depth.samples = rhi::SampleCount::Count1;
        depth.usage = rhi::k_texture_usage_depth_attachment;
        auto depth_result = rhi->create_texture(depth);
        if (!depth_result) return std::unexpected(depth_result.error());
        monitor_depth_tex = *depth_result;
        return {};
    }

    VoidResult ensure_post_aa_target(uint32_t w, uint32_t h) {
        if (!rhi || w == 0 || h == 0) return {};
        if (post_aa_tex.is_valid() && post_aa_width == w && post_aa_height == h) return {};
        if (post_aa_tex.is_valid()) {
            rhi->wait_idle();
            rhi->destroy_texture(post_aa_tex);
            post_aa_tex = {};
        }
        rhi::TextureDesc td{};
        td.width = w;
        td.height = h;
        td.format = rhi->swapchain_format();
        td.samples = rhi::SampleCount::Count1;
        td.usage = rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled;
        td.register_bindless = true;
        auto r = rhi->create_texture(td);
        if (!r) return std::unexpected(r.error());
        post_aa_tex = *r;
        post_aa_bindless = rhi->get_bindless_index(*r);
        if (post_aa_bindless == rhi::k_invalid_bindless_index) {
            rhi->destroy_texture(post_aa_tex);
            post_aa_tex = {};
            return make_error(ErrorCode::RhiError, "Post-AA target missing bindless slot");
        }
        post_aa_width = w;
        post_aa_height = h;
        post_aa_initialized = false;
        return {};
    }

    void destroy_post_aa_target() {
        if (!rhi) return;
        if (post_aa_tex.is_valid()) {
            rhi->destroy_texture(post_aa_tex);
            post_aa_tex = {};
        }
        post_aa_bindless = 0;
        post_aa_width = 0;
        post_aa_height = 0;
        post_aa_initialized = false;
    }

    void destroy_shadow_resources() {
        if (!rhi) return;
        if (shadow_atlas_tex.is_valid()) {
            rhi->destroy_texture(shadow_atlas_tex);
            shadow_atlas_tex = {};
        }
        shadow_atlas_size = shadow_atlas_height = 0u;
        shadow_atlas_initialized = false;
        last_shadow_hash = 0u;
    }

    VoidResult ensure_shadow_resources() {
        if (!rhi) return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
        const bool rt_contact = (graphics.shadow_quality == ShadowQuality::RtContact) && rhi->supports_ray_tracing();
        const bool contact = (graphics.shadow_quality == ShadowQuality::Contact) ||
                             (graphics.shadow_quality == ShadowQuality::RtContact && !rhi->supports_ray_tracing());
        if (graphics.shadow_quality == ShadowQuality::Off || rt_contact ||
            (contact && (!target_width || !target_height))) {
            destroy_shadow_resources();
            return {};
        }
        const uint32_t want_size =
            contact ? target_width : (graphics.shadow_quality == ShadowQuality::High ? 4096u : 2048u);
        const uint32_t want_height = contact ? target_height : want_size;
        if (shadow_atlas_tex.is_valid() && shadow_atlas_size == want_size && shadow_atlas_height == want_height) {
            return {};
        }
        destroy_shadow_resources();

        rhi::TextureDesc sd{};
        sd.width = want_size;
        sd.height = want_height;
        sd.format = rhi::TextureFormat::D32Float;
        sd.samples = rhi::SampleCount::Count1;
        sd.usage = rhi::k_texture_usage_depth_attachment | rhi::k_texture_usage_sampled;
        sd.register_bindless = false;
        auto sr = rhi->create_texture(sd);
        if (!sr) return std::unexpected(sr.error());
        shadow_atlas_tex = *sr;
        shadow_atlas_size = want_size;
        shadow_atlas_height = want_height;
        shadow_atlas_initialized = false;
        last_shadow_hash = 0u;
        rhi->bind_global_shadow_resources(shadow_slots_buffer, shadow_atlas_tex);
        return {};
    }

    void destroy_volumetric_resources() {
        if (!rhi) return;
        if (froxel_scatter_a.is_valid()) {
            rhi->destroy_texture(froxel_scatter_a);
            froxel_scatter_a = {};
        }
        if (froxel_scatter_b.is_valid()) {
            rhi->destroy_texture(froxel_scatter_b);
            froxel_scatter_b = {};
        }
        if (froxel_integrated_tex.is_valid()) {
            rhi->destroy_texture(froxel_integrated_tex);
            froxel_integrated_tex = {};
        }
        froxel_textures_initialized = false;
        froxel_history_reset_pending = true;
        if (godray_tex.is_valid()) {
            rhi->destroy_texture(godray_tex);
            godray_tex = {};
        }
        godray_bindless = 0u;
        godray_width = 0u;
        godray_height = 0u;
        godray_initialized = false;
    }

    VoidResult ensure_volumetric_resources(uint32_t width, uint32_t height) {
        if (!rhi) return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
        if (graphics.volumetric_quality == VolumetricQuality::Froxel) {
            if (!froxel_scatter_a.is_valid()) {
                const rhi::TextureFormat scatter_fmt =
                    rhi->supports_format_as_storage_image(rhi::TextureFormat::B10G11R11Float)
                        ? rhi::TextureFormat::B10G11R11Float
                        : rhi::TextureFormat::Rgba16Float;

                rhi::TextureDesc sd{};
                sd.width = k_froxel_x;
                sd.height = k_froxel_y;
                sd.depth = k_froxel_z;
                sd.is_3d = true;
                sd.format = scatter_fmt;
                sd.samples = rhi::SampleCount::Count1;
                sd.usage = rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled;
                sd.register_bindless = false;
                auto sa_res = rhi->create_texture(sd);
                if (!sa_res) return std::unexpected(sa_res.error());
                auto sb_res = rhi->create_texture(sd);
                if (!sb_res) {
                    rhi->destroy_texture(*sa_res);
                    return std::unexpected(sb_res.error());
                }

                rhi::TextureDesc id_desc = sd;
                id_desc.format = rhi::TextureFormat::Rgba16Float;
                auto int_res = rhi->create_texture(id_desc);
                if (!int_res) {
                    rhi->destroy_texture(*sa_res);
                    rhi->destroy_texture(*sb_res);
                    return std::unexpected(int_res.error());
                }
                froxel_scatter_a = *sa_res;
                froxel_scatter_b = *sb_res;
                froxel_integrated_tex = *int_res;
                froxel_textures_initialized = false;
                froxel_parity = 0u;
                froxel_history_reset_pending = true;
                // Bind scatter_a/scatter_b ping-pong pair to 17 (RW[2]) & 20 (sampled[2]), integrated to 18/19.
                rhi->bind_global_froxel_textures(froxel_scatter_a, froxel_scatter_b, froxel_integrated_tex);
            }
            if (godray_tex.is_valid()) {
                rhi->destroy_texture(godray_tex);
                godray_tex = {};
                godray_bindless = 0u;
                godray_width = 0u;
                godray_height = 0u;
                godray_initialized = false;
            }
        } else if (graphics.volumetric_quality == VolumetricQuality::ScreenSpace) {
            if (froxel_scatter_a.is_valid()) {
                destroy_volumetric_resources();
            }
            const uint32_t gw = std::max(1u, width / 2u);
            const uint32_t gh = std::max(1u, height / 2u);
            if (!godray_tex.is_valid() || godray_width != gw || godray_height != gh) {
                if (godray_tex.is_valid()) {
                    rhi->destroy_texture(godray_tex);
                    godray_tex = {};
                }
                rhi::TextureDesc gd{};
                gd.width = gw;
                gd.height = gh;
                gd.format = rhi::TextureFormat::Rgba16Float;
                gd.samples = rhi::SampleCount::Count1;
                gd.usage = rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled;
                gd.register_bindless = true;
                auto gr = rhi->create_texture(gd);
                if (!gr) return std::unexpected(gr.error());
                godray_tex = *gr;
                godray_bindless = rhi->get_bindless_index(*gr);
                godray_width = gw;
                godray_height = gh;
                godray_initialized = false;
            }
        } else {
            destroy_volumetric_resources();
        }
        return {};
    }

    void destroy_targets() {
        if (!rhi) return;
        destroy_post_aa_target();
        if (hdr_msaa_tex.is_valid()) {
            rhi->destroy_texture(hdr_msaa_tex);
            hdr_msaa_tex = {};
        }
        if (hdr_resolve_tex.is_valid()) {
            rhi->destroy_texture(hdr_resolve_tex);
            hdr_resolve_tex = {};
        }
        if (depth_msaa_tex.is_valid()) {
            rhi->destroy_texture(depth_msaa_tex);
            depth_msaa_tex = {};
        }
        for (uint32_t i = 0; i < k_bloom_mip_count; ++i) {
            if (bloom_tex[i].is_valid()) {
                rhi->destroy_texture(bloom_tex[i]);
                bloom_tex[i] = {};
            }
            bloom_bindless[i] = 0;
            bloom_width[i] = 0;
            bloom_height[i] = 0;
        }
        bloom_initialized = false;
        if (froxel_max_depth_tex.is_valid()) {
            rhi->destroy_texture(froxel_max_depth_tex);
            froxel_max_depth_tex = {};
        }
        froxel_max_depth_bindless = 0u;
        froxel_max_depth_initialized = false;
        if (linear_depth_1x_tex.is_valid()) {
            rhi->destroy_texture(linear_depth_1x_tex);
            linear_depth_1x_tex = {};
        }
        linear_depth_1x_bindless = 0u;
        linear_depth_1x_initialized = false;
        destroy_water_targets();
        target_width = 0;
        target_height = 0;
        hdr_resolve_bindless = 0;
        depth_1x_bindless = 0;
        hdr_resolve_initialized = false;
        hdr_msaa_initialized = false;
        depth_msaa_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    void destroy_scene_resources() {
        if (!rhi) return;
        rhi->wait_idle();
        if (monitor_color_tex.is_valid()) rhi->destroy_texture(monitor_color_tex);
        if (monitor_depth_tex.is_valid()) rhi->destroy_texture(monitor_depth_tex);
        monitor_color_tex = {};
        monitor_depth_tex = {};
        monitor_color_bindless = rhi::k_invalid_bindless_index;
        monitor_color_initialized = false;
        monitor_depth_initialized = false;
        monitor_cameras.clear();
        last_shadow_hash = 0u;
        rt_scene.unload_scene();
        for (auto& t : scene_textures) {
            if (t.is_valid()) rhi->destroy_texture(t);
        }
        scene_textures.clear();
        for (auto& t : extra_anim_frame_textures) {
            if (t.is_valid()) rhi->destroy_texture(t);
        }
        extra_anim_frame_textures.clear();
        if (lightmap_tex.is_valid()) {
            rhi->destroy_texture(lightmap_tex);
            lightmap_tex = {};
        }
        if (vertex_buffer.is_valid()) {
            rhi->destroy_buffer(vertex_buffer);
            vertex_buffer = {};
        }
        if (index_buffer.is_valid()) {
            rhi->destroy_buffer(index_buffer);
            index_buffer = {};
        }
        if (water_vertex_buffer.is_valid()) {
            rhi->destroy_buffer(water_vertex_buffer);
            water_vertex_buffer = {};
        }
        if (water_index_buffer.is_valid()) {
            rhi->destroy_buffer(water_index_buffer);
            water_index_buffer = {};
        }
        if (prop_vertex_buffer.is_valid()) {
            rhi->destroy_buffer(prop_vertex_buffer);
            prop_vertex_buffer = {};
        }
        if (prop_index_buffer.is_valid()) {
            rhi->destroy_buffer(prop_index_buffer);
            prop_index_buffer = {};
        }
        if (skinned_vertex_buffer.is_valid()) {
            rhi->destroy_buffer(skinned_vertex_buffer);
            skinned_vertex_buffer = {};
        }
        if (skinned_index_buffer.is_valid()) {
            rhi->destroy_buffer(skinned_index_buffer);
            skinned_index_buffer = {};
        }
        skeletons.clear();
        scratch_bone_matrices.clear();
        scratch_pose.clear();
        scratch_entity_skin_mats.clear();
        scratch_anim_lookup.clear();
        if (prop_light_buffer.is_valid()) {
            rhi->destroy_buffer(prop_light_buffer);
            prop_light_buffer = {};
        }
        if (dummy_prop_light_buffer.is_valid()) {
            rhi->bind_global_storage_buffer(dummy_prop_light_buffer);
        }
        if (water_materials_buffer.is_valid()) {
            rhi->destroy_buffer(water_materials_buffer);
            water_materials_buffer = {};
        }
        if (dummy_water_mat_buffer.is_valid()) {
            rhi->bind_global_water_materials_buffer(dummy_water_mat_buffer);
        }
        cpu_water_materials.clear();
        scratch_water_mats_gpu.clear();
        dynamic_entity_map.clear();
        template_prop_batches.clear();
        dynamic_clone_batches.clear();
        dirty_dynamic_entities.clear();
        sprite_entity_map.clear();
        dirty_sprites.clear();
        destroy_water_targets();
        scene_has_water = false;
        scene_has_refract = false;
        cubemap_probe_count = 0u;
        projected_textures.clear();
        scene_cc_raw_lut.clear();
        if (dummy_cubemap_probes_buffer.is_valid()) {
            rhi->bind_global_cubemap_probes_buffer(dummy_cubemap_probes_buffer);
        }
        if (cubemap_probes_buffer.is_valid()) {
            rhi->destroy_buffer(cubemap_probes_buffer);
            cubemap_probes_buffer = {};
        }
        exposure_needs_reset = true;
        gpu_materials.clear();
        sky_face_bindless.fill(white_fallback_bindless);
        sky_face_present.fill(false);
        sky_face_hdr_mode.fill(0u);
        sky_face_v_scale.fill(1.0f);
        sky_is_hdr = false;
        sky_is_complete = false;
        lightmap_bindless = white_fallback_bindless;
        index_count = 0;
        has_scene = false;
        cull_scene = {};
        render_registry.clear();
        static_shadow_world.clear();
        static_shadow_cutouts.clear();
        for (auto& tile : static_shadow_tiles)
            tile.valid = false;
        static_world_cull.clear();
        static_sky3d_world_cull.clear();
        static_prop_cull.clear();
        static_sky3d_prop_cull.clear();
        scratch_cull_bits.clear();
        scratch_gpu_lights.clear();
        scratch_dir_lights.clear();
        scratch_vis.sky3d_opaque.clear();
        scratch_vis.sky3d_alpha_test.clear();
        scratch_vis.sky3d_translucent.clear();
        scratch_vis.world_opaque.clear();
        scratch_vis.world_alpha_test.clear();
        scratch_vis.world_translucent.clear();
        scratch_sky3d_water.clear();
        scratch_world_water.clear();
        scratch_sky3d_sprites.clear();
        scratch_world_sprites.clear();
        scratch_sky3d_prop_opaque.clear();
        scratch_sky3d_prop_alpha_test.clear();
        scratch_sky3d_prop_translucent.clear();
        scratch_world_prop_opaque.clear();
        scratch_world_prop_alpha_test.clear();
        scratch_world_prop_translucent.clear();
        scratch_refl_world_opaque.clear();
        scratch_refl_world_alpha_test.clear();
        scratch_refl_prop_opaque.clear();
        scratch_refl_prop_alpha_test.clear();
        scratch_refl_sky3d_opaque.clear();
        scratch_refl_sky3d_alpha_test.clear();
        scratch_refl_sky3d_prop_opaque.clear();
        scratch_refl_sky3d_prop_alpha_test.clear();
        scratch_translucent_items.clear();
        scratch_sort_keys.clear();
    }

    void destroy_msaa_pipelines() {
        if (!rhi) return;
        auto kill = [&](rhi::PipelineHandle& p, VkPipeline& raw) {
            if (p.is_valid()) {
                rhi->destroy_pipeline(p);
                p = {};
            }
            raw = VK_NULL_HANDLE;
        };
        kill(skybox_pipe, vk_skybox_pipe);
        kill(world_opaque_cull_back_pipe, vk_world_opaque_cull_back_pipe);
        kill(world_baked_opaque_cull_back_pipe, vk_world_baked_opaque_cull_back_pipe);
        kill(world_local_opaque_cull_back_pipe, vk_world_local_opaque_cull_back_pipe);
        kill(world_terrain_opaque_cull_back_pipe, vk_world_terrain_opaque_cull_back_pipe);
        kill(world_local_terrain_opaque_cull_back_pipe, vk_world_local_terrain_opaque_cull_back_pipe);
        kill(world_simple_opaque_cull_back_pipe, vk_world_simple_opaque_cull_back_pipe);
        kill(world_simple_baked_opaque_cull_back_pipe, vk_world_simple_baked_opaque_cull_back_pipe);
        kill(world_simple_local_opaque_cull_back_pipe, vk_world_simple_local_opaque_cull_back_pipe);
        kill(world_opaque_no_cull_pipe, vk_world_opaque_no_cull_pipe);
        kill(world_alpha_test_cull_back_pipe, vk_world_alpha_test_cull_back_pipe);
        kill(world_alpha_test_no_cull_pipe, vk_world_alpha_test_no_cull_pipe);
        kill(world_translucent_pipe, vk_world_translucent_pipe);
        kill(world_additive_pipe, vk_world_additive_pipe);
        kill(prop_opaque_cull_back_pipe, vk_prop_opaque_cull_back_pipe);
        kill(prop_simple_cull_back_pipe, vk_prop_simple_cull_back_pipe);
        kill(prop_simple_no_cull_pipe, vk_prop_simple_no_cull_pipe);
        kill(prop_simple_alpha_test_cull_back_pipe, vk_prop_simple_alpha_test_cull_back_pipe);
        kill(prop_simple_alpha_test_no_cull_pipe, vk_prop_simple_alpha_test_no_cull_pipe);
        for (size_t i = 0; i < prop_baked_coverage_pipes.size(); ++i) {
            kill(prop_baked_coverage_pipes[i], vk_prop_baked_coverage_pipes[i]);
        }
        kill(prop_opaque_no_cull_pipe, vk_prop_opaque_no_cull_pipe);
        kill(prop_alpha_test_cull_back_pipe, vk_prop_alpha_test_cull_back_pipe);
        kill(prop_alpha_test_no_cull_pipe, vk_prop_alpha_test_no_cull_pipe);
        kill(prop_translucent_pipe, vk_prop_translucent_pipe);
        kill(prop_additive_pipe, vk_prop_additive_pipe);
        kill(skinned_prop_opaque_cull_back_pipe, vk_skinned_prop_opaque_cull_back_pipe);
        kill(skinned_prop_opaque_no_cull_pipe, vk_skinned_prop_opaque_no_cull_pipe);
        kill(skinned_prop_alpha_test_cull_back_pipe, vk_skinned_prop_alpha_test_cull_back_pipe);
        kill(skinned_prop_alpha_test_no_cull_pipe, vk_skinned_prop_alpha_test_no_cull_pipe);
        kill(skinned_prop_translucent_pipe, vk_skinned_prop_translucent_pipe);
        kill(skinned_prop_additive_pipe, vk_skinned_prop_additive_pipe);
        kill(teeth_opaque_pipe, vk_teeth_opaque_pipe);
        kill(teeth_opaque_no_cull_pipe, vk_teeth_opaque_no_cull_pipe);
        kill(teeth_skinned_opaque_pipe, vk_teeth_skinned_opaque_pipe);
        kill(teeth_skinned_opaque_no_cull_pipe, vk_teeth_skinned_opaque_no_cull_pipe);
        kill(eyes_opaque_pipe, vk_eyes_opaque_pipe);
        kill(eyes_opaque_no_cull_pipe, vk_eyes_opaque_no_cull_pipe);
        kill(eyes_skinned_opaque_pipe, vk_eyes_skinned_opaque_pipe);
        kill(eyes_skinned_opaque_no_cull_pipe, vk_eyes_skinned_opaque_no_cull_pipe);
        kill(eye_refract_opaque_pipe, vk_eye_refract_opaque_pipe);
        kill(eye_refract_opaque_no_cull_pipe, vk_eye_refract_opaque_no_cull_pipe);
        kill(eye_refract_skinned_opaque_pipe, vk_eye_refract_skinned_opaque_pipe);
        kill(eye_refract_skinned_opaque_no_cull_pipe, vk_eye_refract_skinned_opaque_no_cull_pipe);
        kill(water_pipe, vk_water_pipe);
        kill(water_depth_only_pipe, vk_water_depth_only_pipe);
        kill(sprite_alpha_pipe, vk_sprite_alpha_pipe);
        kill(sprite_additive_pipe, vk_sprite_additive_pipe);
    }

    VoidResult rebuild_msaa_pipelines(rhi::SampleCount samples) {
        if (!rhi) return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
        destroy_msaa_pipelines();

        const bool use_msaa = (samples != rhi::SampleCount::Count1);
        const std::vector<rhi::VertexBindingDesc> world_bindings = { { 0, static_cast<uint32_t>(
                                                                              sizeof(GpuWorldVertex)) } };
        const std::vector<rhi::VertexAttributeDesc> world_attrs = {
            { 0, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, position)), rhi::VertexFormat::Float3 },
            { 1, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
            { 2, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, base_uv)), rhi::VertexFormat::Float2 },
            { 3, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, lightmap_uv)), rhi::VertexFormat::Unorm16x2 },
            { 4, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, blend_alpha)), rhi::VertexFormat::Unorm16x1 },
            { 5, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, bump_lm_stride_u)), rhi::VertexFormat::Float16x1 },
        };
        const std::vector<rhi::VertexBindingDesc> water_bindings = { { 0, static_cast<uint32_t>(
                                                                              sizeof(GpuWaterVertex)) } };
        const std::vector<rhi::VertexAttributeDesc> water_attrs = {
            { 0, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, position)), rhi::VertexFormat::Float3 },
            { 1, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
            { 2, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, base_uv)), rhi::VertexFormat::Float2 },
            { 3, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, oct_tangent)), rhi::VertexFormat::Snorm16x2 },
            { 4, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, tangent_sign)), rhi::VertexFormat::Float1 },
        };
        const std::vector<rhi::VertexBindingDesc> prop_bindings = { { 0,
                                                                      static_cast<uint32_t>(sizeof(GpuPropVertex)) } };
        const std::vector<rhi::VertexAttributeDesc> prop_attrs = {
            { 0, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, position)), rhi::VertexFormat::Float3 },
            { 1, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
            { 2, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, uv)), rhi::VertexFormat::Float2 },
            { 3, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, rgb9e5_color)), rhi::VertexFormat::Uint1 },
        };
        const std::vector<rhi::VertexBindingDesc> skinned_prop_bindings = { { 0, static_cast<uint32_t>(
                                                                                     sizeof(GpuSkinnedVertex)) } };
        const std::vector<rhi::VertexAttributeDesc> skinned_prop_attrs = {
            { 0, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, position)), rhi::VertexFormat::Float3 },
            { 1, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
            { 2, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, uv)), rhi::VertexFormat::Float2 },
            { 3, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_weights)), rhi::VertexFormat::Unorm8x4 },
            { 4, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_indices)), rhi::VertexFormat::Uint8x4 },
        };

        auto assign_pipe = [&](rhi::PipelineHandle& dst, VkPipeline& raw_dst,
                               Result<rhi::PipelineHandle> res) -> VoidResult {
            if (!res) return std::unexpected(res.error());
            dst = *res;
            raw_dst = rhi->get_vk_pipeline(*res);
            return {};
        };

        auto make_world_pipe = [&](rhi::CullMode cull, bool depth_write, rhi::BlendMode blend,
                                   bool alpha_test) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = world_vs_spv;
            d.fragment_spirv = (alpha_test && !use_msaa) ? world_alphatest_ps_spv : world_ps_spv;
            d.vertex_bindings = world_bindings;
            d.vertex_attributes = world_attrs;
            d.color_format = hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = samples;
            d.cull_mode = cull;
            d.front_face_ccw = true;
            d.depth_test_enable = true;
            d.depth_write_enable = depth_write;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = blend;
            d.alpha_to_coverage = alpha_test && use_msaa;
            return rhi->create_graphics_pipeline(d);
        };

        auto make_prop_pipe = [&](rhi::CullMode cull, bool depth_write, rhi::BlendMode blend, bool alpha_test,
                                  bool simple = false,
                                  std::span<const std::byte> fragment_override = {}) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = prop_vs_spv;
            d.fragment_spirv = alpha_test ? (use_msaa ? prop_coverage_ps_spv : prop_alphatest_ps_spv) : prop_ps_spv;
            if (simple) {
                d.fragment_spirv = alpha_test
                                       ? (use_msaa ? prop_simple_coverage_ps_spv : prop_simple_alphatest_ps_spv)
                                       : prop_simple_ps_spv;
            }
            if (!fragment_override.empty()) d.fragment_spirv = fragment_override;
            d.vertex_bindings = prop_bindings;
            d.vertex_attributes = prop_attrs;
            d.color_format = hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = samples;
            d.cull_mode = cull;
            d.front_face_ccw = true;
            d.depth_test_enable = true;
            d.depth_write_enable = depth_write;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = blend;
            d.alpha_to_coverage = alpha_test && use_msaa;
            return rhi->create_graphics_pipeline(d);
        };

        auto make_skinned_prop_pipe = [&](rhi::CullMode cull, bool depth_write, rhi::BlendMode blend,
                                          bool alpha_test) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = prop_skinned_vs_spv;
            d.fragment_spirv = alpha_test ? (use_msaa ? prop_coverage_ps_spv : prop_alphatest_ps_spv) : prop_ps_spv;
            d.vertex_bindings = skinned_prop_bindings;
            d.vertex_attributes = skinned_prop_attrs;
            d.color_format = hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = samples;
            d.cull_mode = cull;
            d.front_face_ccw = true;
            d.depth_test_enable = true;
            d.depth_write_enable = depth_write;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = blend;
            d.alpha_to_coverage = alpha_test && use_msaa;
            return rhi->create_graphics_pipeline(d);
        };

        if (auto r = assign_pipe(world_opaque_cull_back_pipe, vk_world_opaque_cull_back_pipe,
                                 make_world_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false));
            !r)
            return r;
        {
            rhi::GraphicsPipelineDesc sd{};
            sd.vertex_spirv = world_vs_spv;
            sd.vertex_bindings = world_bindings;
            sd.vertex_attributes = world_attrs;
            sd.color_format = hdr_format;
            sd.depth_format = rhi::TextureFormat::D32Float;
            sd.samples = samples;
            sd.cull_mode = rhi::CullMode::Back;
            sd.front_face_ccw = true;
            sd.depth_test_enable = true;
            sd.depth_write_enable = true;
            sd.depth_compare = rhi::DepthCompare::LessEqual;
            sd.blend_mode = rhi::BlendMode::Opaque;
            sd.fragment_spirv = world_baked_ps_spv;
            if (auto r = assign_pipe(world_baked_opaque_cull_back_pipe, vk_world_baked_opaque_cull_back_pipe,
                                     rhi->create_graphics_pipeline(sd));
                !r)
                return r;
            sd.fragment_spirv = world_local_ps_spv;
            if (auto r = assign_pipe(world_local_opaque_cull_back_pipe, vk_world_local_opaque_cull_back_pipe,
                                     rhi->create_graphics_pipeline(sd));
                !r)
                return r;
            sd.fragment_spirv = world_terrain_ps_spv;
            if (auto r = assign_pipe(world_terrain_opaque_cull_back_pipe, vk_world_terrain_opaque_cull_back_pipe,
                                     rhi->create_graphics_pipeline(sd));
                !r)
                return r;
            sd.fragment_spirv = world_local_terrain_ps_spv;
            if (auto r = assign_pipe(world_local_terrain_opaque_cull_back_pipe,
                                     vk_world_local_terrain_opaque_cull_back_pipe, rhi->create_graphics_pipeline(sd));
                !r)
                return r;
            sd.fragment_spirv = world_simple_ps_spv;
            if (auto r = assign_pipe(world_simple_opaque_cull_back_pipe, vk_world_simple_opaque_cull_back_pipe,
                                     rhi->create_graphics_pipeline(sd));
                !r)
                return r;
            sd.fragment_spirv = world_simple_baked_ps_spv;
            if (auto r = assign_pipe(world_simple_baked_opaque_cull_back_pipe,
                                     vk_world_simple_baked_opaque_cull_back_pipe, rhi->create_graphics_pipeline(sd));
                !r)
                return r;
            sd.fragment_spirv = world_simple_local_ps_spv;
            if (auto r = assign_pipe(world_simple_local_opaque_cull_back_pipe,
                                     vk_world_simple_local_opaque_cull_back_pipe, rhi->create_graphics_pipeline(sd));
                !r)
                return r;
        }
        if (auto r = assign_pipe(world_opaque_no_cull_pipe, vk_world_opaque_no_cull_pipe,
                                 make_world_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false));
            !r)
            return r;
        if (auto r = assign_pipe(world_alpha_test_cull_back_pipe, vk_world_alpha_test_cull_back_pipe,
                                 make_world_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true));
            !r)
            return r;
        if (auto r = assign_pipe(world_alpha_test_no_cull_pipe, vk_world_alpha_test_no_cull_pipe,
                                 make_world_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true));
            !r)
            return r;
        if (auto r = assign_pipe(world_translucent_pipe, vk_world_translucent_pipe,
                                 make_world_pipe(rhi::CullMode::None, false, rhi::BlendMode::AlphaBlend, false));
            !r)
            return r;
        if (auto r = assign_pipe(world_additive_pipe, vk_world_additive_pipe,
                                 make_world_pipe(rhi::CullMode::None, false, rhi::BlendMode::Additive, false));
            !r)
            return r;

        if (auto r = assign_pipe(prop_opaque_cull_back_pipe, vk_prop_opaque_cull_back_pipe,
                                 make_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false));
            !r)
            return r;
        if (auto r = assign_pipe(prop_simple_cull_back_pipe, vk_prop_simple_cull_back_pipe,
                                 make_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false, true));
            !r)
            return r;
        if (auto r = assign_pipe(prop_simple_no_cull_pipe, vk_prop_simple_no_cull_pipe,
                                 make_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false, true));
            !r)
            return r;
        if (auto r = assign_pipe(prop_simple_alpha_test_cull_back_pipe, vk_prop_simple_alpha_test_cull_back_pipe,
                                 make_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true, true));
            !r)
            return r;
        if (auto r = assign_pipe(prop_simple_alpha_test_no_cull_pipe, vk_prop_simple_alpha_test_no_cull_pipe,
                                 make_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true, true));
            !r)
            return r;
        if (use_msaa) {
            for (size_t i = 0; i < prop_baked_coverage_pipes.size(); ++i) {
                const auto cull = i == 0u ? rhi::CullMode::Back : rhi::CullMode::None;
                if (auto r = assign_pipe(
                        prop_baked_coverage_pipes[i], vk_prop_baked_coverage_pipes[i],
                        make_prop_pipe(cull, true, rhi::BlendMode::Opaque, true, false, prop_baked_coverage_ps_spv));
                    !r)
                    return r;
            }
        }
        if (auto r = assign_pipe(prop_opaque_no_cull_pipe, vk_prop_opaque_no_cull_pipe,
                                 make_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false));
            !r)
            return r;
        if (auto r = assign_pipe(prop_alpha_test_cull_back_pipe, vk_prop_alpha_test_cull_back_pipe,
                                 make_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true));
            !r)
            return r;
        if (auto r = assign_pipe(prop_alpha_test_no_cull_pipe, vk_prop_alpha_test_no_cull_pipe,
                                 make_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true));
            !r)
            return r;
        if (auto r = assign_pipe(prop_translucent_pipe, vk_prop_translucent_pipe,
                                 make_prop_pipe(rhi::CullMode::None, false, rhi::BlendMode::AlphaBlend, false));
            !r)
            return r;
        if (auto r = assign_pipe(prop_additive_pipe, vk_prop_additive_pipe,
                                 make_prop_pipe(rhi::CullMode::None, false, rhi::BlendMode::Additive, false));
            !r)
            return r;

        if (auto r = assign_pipe(skinned_prop_opaque_cull_back_pipe, vk_skinned_prop_opaque_cull_back_pipe,
                                 make_skinned_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false));
            !r)
            return r;
        if (auto r = assign_pipe(skinned_prop_opaque_no_cull_pipe, vk_skinned_prop_opaque_no_cull_pipe,
                                 make_skinned_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false));
            !r)
            return r;
        if (auto r = assign_pipe(skinned_prop_alpha_test_cull_back_pipe, vk_skinned_prop_alpha_test_cull_back_pipe,
                                 make_skinned_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true));
            !r)
            return r;
        if (auto r = assign_pipe(skinned_prop_alpha_test_no_cull_pipe, vk_skinned_prop_alpha_test_no_cull_pipe,
                                 make_skinned_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true));
            !r)
            return r;
        if (auto r = assign_pipe(skinned_prop_translucent_pipe, vk_skinned_prop_translucent_pipe,
                                 make_skinned_prop_pipe(rhi::CullMode::None, false, rhi::BlendMode::AlphaBlend, false));
            !r)
            return r;
        if (auto r = assign_pipe(skinned_prop_additive_pipe, vk_skinned_prop_additive_pipe,
                                 make_skinned_prop_pipe(rhi::CullMode::None, false, rhi::BlendMode::Additive, false));
            !r)
            return r;

        auto make_special_prop_pipe = [&](const std::vector<std::byte>& frag_spv, bool skinned,
                                          rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = skinned ? prop_skinned_vs_spv : prop_vs_spv;
            d.fragment_spirv = frag_spv;
            d.vertex_bindings = skinned ? skinned_prop_bindings : prop_bindings;
            d.vertex_attributes = skinned ? skinned_prop_attrs : prop_attrs;
            d.color_format = hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = samples;
            d.cull_mode = cull;
            d.front_face_ccw = true;
            d.depth_test_enable = true;
            d.depth_write_enable = true;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            return rhi->create_graphics_pipeline(d);
        };
        if (auto r = assign_pipe(teeth_opaque_pipe, vk_teeth_opaque_pipe,
                                 make_special_prop_pipe(teeth_ps_spv, false, rhi::CullMode::Back));
            !r)
            return r;
        if (auto r = assign_pipe(teeth_opaque_no_cull_pipe, vk_teeth_opaque_no_cull_pipe,
                                 make_special_prop_pipe(teeth_ps_spv, false, rhi::CullMode::None));
            !r)
            return r;
        if (auto r = assign_pipe(teeth_skinned_opaque_pipe, vk_teeth_skinned_opaque_pipe,
                                 make_special_prop_pipe(teeth_ps_spv, true, rhi::CullMode::Back));
            !r)
            return r;
        if (auto r = assign_pipe(teeth_skinned_opaque_no_cull_pipe, vk_teeth_skinned_opaque_no_cull_pipe,
                                 make_special_prop_pipe(teeth_ps_spv, true, rhi::CullMode::None));
            !r)
            return r;
        if (auto r = assign_pipe(eyes_opaque_pipe, vk_eyes_opaque_pipe,
                                 make_special_prop_pipe(eyes_ps_spv, false, rhi::CullMode::Back));
            !r)
            return r;
        if (auto r = assign_pipe(eyes_opaque_no_cull_pipe, vk_eyes_opaque_no_cull_pipe,
                                 make_special_prop_pipe(eyes_ps_spv, false, rhi::CullMode::None));
            !r)
            return r;
        if (auto r = assign_pipe(eyes_skinned_opaque_pipe, vk_eyes_skinned_opaque_pipe,
                                 make_special_prop_pipe(eyes_ps_spv, true, rhi::CullMode::Back));
            !r)
            return r;
        if (auto r = assign_pipe(eyes_skinned_opaque_no_cull_pipe, vk_eyes_skinned_opaque_no_cull_pipe,
                                 make_special_prop_pipe(eyes_ps_spv, true, rhi::CullMode::None));
            !r)
            return r;
        if (auto r = assign_pipe(eye_refract_opaque_pipe, vk_eye_refract_opaque_pipe,
                                 make_special_prop_pipe(eye_refract_ps_spv, false, rhi::CullMode::Back));
            !r)
            return r;
        if (auto r = assign_pipe(eye_refract_opaque_no_cull_pipe, vk_eye_refract_opaque_no_cull_pipe,
                                 make_special_prop_pipe(eye_refract_ps_spv, false, rhi::CullMode::None));
            !r)
            return r;
        if (auto r = assign_pipe(eye_refract_skinned_opaque_pipe, vk_eye_refract_skinned_opaque_pipe,
                                 make_special_prop_pipe(eye_refract_ps_spv, true, rhi::CullMode::Back));
            !r)
            return r;
        if (auto r = assign_pipe(eye_refract_skinned_opaque_no_cull_pipe, vk_eye_refract_skinned_opaque_no_cull_pipe,
                                 make_special_prop_pipe(eye_refract_ps_spv, true, rhi::CullMode::None));
            !r)
            return r;

        {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = sky_vs_spv;
            d.fragment_spirv = sky_ps_spv;
            d.color_format = hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = samples;
            d.cull_mode = rhi::CullMode::None;
            d.depth_test_enable = true;
            d.depth_write_enable = false;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            if (auto r = assign_pipe(skybox_pipe, vk_skybox_pipe, rhi->create_graphics_pipeline(d)); !r) return r;
        }

        {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = water_vs_spv;
            d.fragment_spirv = use_msaa ? water_ps_spv : water_1x_ps_spv;
            d.vertex_bindings = water_bindings;
            d.vertex_attributes = water_attrs;
            d.color_format = hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = samples;
            d.cull_mode = rhi::CullMode::Back;
            d.front_face_ccw = true;
            d.depth_test_enable = true;
            d.depth_write_enable = false;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            if (auto r = assign_pipe(water_pipe, vk_water_pipe, rhi->create_graphics_pipeline(d)); !r) return r;

            rhi::GraphicsPipelineDesc dd{};
            dd.vertex_spirv = water_vs_spv;
            dd.vertex_bindings = water_bindings;
            dd.vertex_attributes = water_attrs;
            dd.color_format = rhi::TextureFormat::Unknown;
            dd.depth_format = rhi::TextureFormat::D32Float;
            dd.samples = samples;
            dd.cull_mode = rhi::CullMode::Back;
            dd.front_face_ccw = true;
            dd.depth_test_enable = true;
            dd.depth_write_enable = true;
            dd.depth_compare = rhi::DepthCompare::LessEqual;
            if (auto r =
                    assign_pipe(water_depth_only_pipe, vk_water_depth_only_pipe, rhi->create_graphics_pipeline(dd));
                !r)
                return r;
        }

        {
            auto make_sprite_pipe = [&](rhi::BlendMode blend) -> Result<rhi::PipelineHandle> {
                rhi::GraphicsPipelineDesc d{};
                d.vertex_spirv = sprite_vs_spv;
                d.fragment_spirv = sprite_ps_spv;
                d.color_format = hdr_format;
                d.depth_format = rhi::TextureFormat::D32Float;
                d.samples = samples;
                d.cull_mode = rhi::CullMode::None;
                d.depth_test_enable = true;
                d.depth_write_enable = false;
                d.depth_compare = rhi::DepthCompare::LessEqual;
                d.blend_mode = blend;
                return rhi->create_graphics_pipeline(d);
            };
            if (auto r =
                    assign_pipe(sprite_alpha_pipe, vk_sprite_alpha_pipe, make_sprite_pipe(rhi::BlendMode::AlphaBlend));
                !r)
                return r;
            if (auto r = assign_pipe(sprite_additive_pipe, vk_sprite_additive_pipe,
                                     make_sprite_pipe(rhi::BlendMode::Additive));
                !r)
                return r;
        }

        active_samples = samples;
        return {};
    }

    VoidResult recreate_targets_locked(uint32_t width, uint32_t height) {
        if (!rhi || width == 0 || height == 0) return {};
        destroy_targets();

        const bool use_msaa = (active_samples != rhi::SampleCount::Count1);
        if (use_msaa) {
            rhi::TextureDesc td{};
            td.width = width;
            td.height = height;
            td.format = hdr_format;
            td.samples = active_samples;
            td.usage = rhi::k_texture_usage_color_attachment;
            td.register_bindless = false;
            auto r = rhi->create_texture(td);
            if (!r) {
                destroy_targets();
                return std::unexpected(r.error());
            }
            hdr_msaa_tex = *r;
        }

        {
            rhi::TextureDesc td{};
            td.width = width;
            td.height = height;
            td.format = hdr_format;
            td.samples = rhi::SampleCount::Count1;
            td.usage = rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled |
                       rhi::k_texture_usage_transfer_src;
            td.register_bindless = true;
            auto r = rhi->create_texture(td);
            if (!r) {
                destroy_targets();
                return std::unexpected(r.error());
            }
            hdr_resolve_tex = *r;
            hdr_resolve_bindless = rhi->get_bindless_index(*r);
            if (hdr_resolve_bindless == rhi::k_invalid_bindless_index) {
                destroy_targets();
                return make_error(ErrorCode::RhiError, "HDR resolve target missing bindless slot");
            }
        }

        const bool sampled_depth = rhi->supports_sampled_depth(active_samples);
        {
            rhi::TextureDesc td{};
            td.width = width;
            td.height = height;
            td.format = rhi::TextureFormat::D32Float;
            td.samples = active_samples;
            td.usage = rhi::k_texture_usage_depth_attachment | (sampled_depth ? rhi::k_texture_usage_sampled : 0u);
            td.register_bindless = (!use_msaa && sampled_depth);
            auto r = rhi->create_texture(td);
            if (!r) {
                destroy_targets();
                return std::unexpected(r.error());
            }
            depth_msaa_tex = *r;
            if (!use_msaa && sampled_depth) {
                depth_1x_bindless = rhi->get_bindless_index(*r);
                if (depth_1x_bindless == rhi::k_invalid_bindless_index) {
                    destroy_targets();
                    return make_error(ErrorCode::RhiError, "1x depth target missing bindless slot");
                }
            }
        }

        target_width = width;
        target_height = height;
        if (auto sr = ensure_shadow_resources(); !sr) {
            destroy_targets();
            return sr;
        }
        hdr_resolve_initialized = false;
        hdr_refract_initialized = false;
        hdr_msaa_initialized = false;
        depth_msaa_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        exposure_needs_reset = true;

        // Allocate 5-level half-resolution HDR bloom pyramid (B10G11R11Float when supported as storage image = 2x less bandwidth).
        // Align mip 0 dimensions up to 16 so single-pass 16x16 LDS downsample (bloom_spd_cs) produces exact 2x mips 0..4.
        const rhi::TextureFormat bloom_fmt =
            rhi->supports_format_as_storage_image(rhi::TextureFormat::B10G11R11Float)
                ? rhi::TextureFormat::B10G11R11Float
                : rhi::TextureFormat::Rgba16Float;
        auto align_up_16 = [](uint32_t v) noexcept -> uint32_t { return (v + 15u) & ~15u; };
        uint32_t bw = align_up_16(std::max(1u, width / 2u));
        uint32_t bh = align_up_16(std::max(1u, height / 2u));
        for (uint32_t i = 0; i < k_bloom_mip_count; ++i) {
            rhi::TextureDesc btd{};
            btd.width = bw;
            btd.height = bh;
            btd.format = bloom_fmt;
            btd.samples = rhi::SampleCount::Count1;
            btd.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_storage;
            btd.register_bindless = true;
            auto br = rhi->create_texture(btd);
            if (!br) {
                destroy_targets();
                return std::unexpected(br.error());
            }
            bloom_tex[i] = *br;
            bloom_bindless[i] = rhi->get_bindless_index(*br);
            if (bloom_bindless[i] == rhi::k_invalid_bindless_index) {
                destroy_targets();
                return make_error(ErrorCode::RhiError, "Bloom mip {} target missing bindless slot", i);
            }
            rhi->bind_global_rw_texture_2d(i, *br);
            bloom_width[i] = bw;
            bloom_height[i] = bh;
            bw = std::max(1u, bw / 2u);
            bh = std::max(1u, bh / 2u);
        }
        bloom_initialized = false;

        // Allocate 160x90 conservative froxel max-depth tile buffer (57 KB R32Float, zero full/half depth copies)
        {
            rhi::TextureDesc fmd{};
            fmd.width = k_froxel_x;
            fmd.height = k_froxel_y;
            fmd.format = rhi::TextureFormat::R32Float;
            fmd.samples = rhi::SampleCount::Count1;
            fmd.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_storage;
            fmd.register_bindless = true;
            auto fm_res = rhi->create_texture(fmd);
            if (!fm_res) {
                destroy_targets();
                return std::unexpected(fm_res.error());
            }
            froxel_max_depth_tex = *fm_res;
            froxel_max_depth_bindless = rhi->get_bindless_index(*fm_res);
            froxel_max_depth_initialized = false;
            rhi->bind_global_rw_texture_2d_float(2u, froxel_max_depth_tex);
        }
        if (use_msaa) {
            rhi::TextureDesc ldd{};
            ldd.width = width;
            ldd.height = height;
            ldd.format = rhi::TextureFormat::R32Float;
            ldd.samples = rhi::SampleCount::Count1;
            ldd.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_storage;
            ldd.register_bindless = true;
            auto ld_res = rhi->create_texture(ldd);
            if (!ld_res) {
                destroy_targets();
                return std::unexpected(ld_res.error());
            }
            linear_depth_1x_tex = *ld_res;
            linear_depth_1x_bindless = rhi->get_bindless_index(*ld_res);
            if (linear_depth_1x_bindless == rhi::k_invalid_bindless_index) {
                destroy_targets();
                return make_error(ErrorCode::RhiError, "1x linear depth target missing bindless slot");
            }
            linear_depth_1x_initialized = false;
            rhi->bind_global_rw_texture_2d_float(1u, linear_depth_1x_tex);
        }
        froxel_history_reset_pending = true;
        if (auto vr = ensure_volumetric_resources(width, height); !vr) {
            destroy_targets();
            return vr;
        }
        if (scene_has_water || scene_has_refract) {
            if (auto rr = ensure_water_targets(); !rr) {
                destroy_targets();
                return rr;
            }
        }
        if (use_msaa && sampled_depth) {
            rhi->bind_global_depth_msaa(depth_msaa_tex);
        }
        return {};
    }

    void destroy_rt_resources() {
        if (!rhi) return;
        auto kill_tex = [&](rhi::TextureHandle& t) {
            if (t.is_valid()) {
                rhi->destroy_texture(t);
                t = {};
            }
        };
        auto kill_pipe = [&](rhi::PipelineHandle& p, VkPipeline& raw) {
            if (p.is_valid()) {
                rhi->destroy_pipeline(p);
                p = {};
            }
            raw = VK_NULL_HANDLE;
        };
        kill_tex(rt_opaque_depth_tex);
        kill_tex(rt_normal_mask_tex);
        kill_tex(rt_contact_vis_tex);
        kill_tex(rt_reflect_tex);
        kill_tex(rt_water_depth_tex);
        kill_tex(rt_water_normal_tex);
        kill_tex(rt_water_reflect_tex);
        kill_pipe(rt_prepass_world_cull_pipe, vk_rt_prepass_world_cull_pipe);
        kill_pipe(rt_prepass_world_nocull_pipe, vk_rt_prepass_world_nocull_pipe);
        kill_pipe(rt_prepass_prop_cull_pipe, vk_rt_prepass_prop_cull_pipe);
        kill_pipe(rt_prepass_prop_nocull_pipe, vk_rt_prepass_prop_nocull_pipe);
        kill_pipe(rt_prepass_skinned_cull_pipe, vk_rt_prepass_skinned_cull_pipe);
        kill_pipe(rt_prepass_skinned_nocull_pipe, vk_rt_prepass_skinned_nocull_pipe);
        kill_pipe(rt_water_prepass_pipe, vk_rt_water_prepass_pipe);
        rt_pipeline.shutdown();
        rt_targets_w = 0u;
        rt_targets_h = 0u;
        rt_refl_w = 0u;
        rt_refl_h = 0u;
        rt_targets_allocated = false;
    }

    VoidResult ensure_rt_resources(uint32_t full_w, uint32_t full_h, uint32_t refl_w, uint32_t refl_h) {
        if (!rhi || !rhi->supports_ray_tracing() || full_w == 0u || full_h == 0u || refl_w == 0u || refl_h == 0u) {
            return {};
        }
        if (rt_targets_allocated && rt_targets_w == full_w && rt_targets_h == full_h && rt_refl_w == refl_w &&
            rt_refl_h == refl_h && rt_pipeline.is_initialized()) {
            return {};
        }
        rhi->wait_idle();
        destroy_rt_resources();

        if (auto r = rt_pipeline.initialize(*rhi, rt_shader_dir); !r) {
            return r;
        }

        const std::vector<rhi::VertexBindingDesc> world_bindings = { { 0, sizeof(GpuWorldVertex) } };
        const std::vector<rhi::VertexAttributeDesc> world_attrs = {
            { 0, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, position)), rhi::VertexFormat::Float3 },
            { 1, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
            { 2, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, base_uv)), rhi::VertexFormat::Float2 },
            { 3, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, lightmap_uv)), rhi::VertexFormat::Unorm16x2 },
            { 4, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, blend_alpha)), rhi::VertexFormat::Unorm16x1 },
            { 5, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, bump_lm_stride_u)), rhi::VertexFormat::Float16x1 },
        };
        const std::vector<rhi::VertexBindingDesc> prop_bindings = { { 0, sizeof(GpuPropVertex) } };
        const std::vector<rhi::VertexAttributeDesc> prop_attrs = {
            { 0, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, position)), rhi::VertexFormat::Float3 },
            { 1, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
            { 2, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, uv)), rhi::VertexFormat::Float2 },
            { 3, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, rgb9e5_color)), rhi::VertexFormat::Uint1 },
        };
        const std::vector<rhi::VertexBindingDesc> skinned_bindings = { { 0, sizeof(GpuSkinnedVertex) } };
        const std::vector<rhi::VertexAttributeDesc> skinned_attrs = {
            { 0, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, position)), rhi::VertexFormat::Float3 },
            { 1, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
            { 2, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, uv)), rhi::VertexFormat::Float2 },
            { 3, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_weights)), rhi::VertexFormat::Unorm8x4 },
            { 4, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_indices)), rhi::VertexFormat::Uint8x4 },
        };

        auto make_prepass = [&](std::span<const std::byte> vs, std::span<const std::byte> ps,
                                const std::vector<rhi::VertexBindingDesc>& vb,
                                const std::vector<rhi::VertexAttributeDesc>& va, rhi::CullMode cull,
                                rhi::PipelineHandle& dst_h, VkPipeline& dst_vk) -> VoidResult {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = vs;
            d.fragment_spirv = ps;
            d.vertex_bindings = vb;
            d.vertex_attributes = va;
            d.color_format = rhi::TextureFormat::Rgba16Float;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cull_mode = cull;
            d.front_face_ccw = true;
            d.depth_test_enable = true;
            d.depth_write_enable = true;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            auto res = rhi->create_graphics_pipeline(d);
            if (!res) return std::unexpected(res.error());
            dst_h = *res;
            dst_vk = rhi->get_vk_pipeline(*res);
            return {};
        };

        if (auto r = make_prepass(rt_prepass_world_vs_spv, rt_prepass_world_ps_spv, world_bindings, world_attrs,
                                  rhi::CullMode::Back, rt_prepass_world_cull_pipe, vk_rt_prepass_world_cull_pipe);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_prepass(rt_prepass_world_vs_spv, rt_prepass_world_ps_spv, world_bindings, world_attrs,
                                  rhi::CullMode::None, rt_prepass_world_nocull_pipe, vk_rt_prepass_world_nocull_pipe);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_prepass(rt_prepass_prop_vs_spv, rt_prepass_prop_ps_spv, prop_bindings, prop_attrs,
                                  rhi::CullMode::Back, rt_prepass_prop_cull_pipe, vk_rt_prepass_prop_cull_pipe);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_prepass(rt_prepass_prop_vs_spv, rt_prepass_prop_ps_spv, prop_bindings, prop_attrs,
                                  rhi::CullMode::None, rt_prepass_prop_nocull_pipe, vk_rt_prepass_prop_nocull_pipe);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_prepass(rt_prepass_prop_skinned_vs_spv, rt_prepass_prop_ps_spv, skinned_bindings,
                                  skinned_attrs, rhi::CullMode::Back, rt_prepass_skinned_cull_pipe,
                                  vk_rt_prepass_skinned_cull_pipe);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_prepass(rt_prepass_prop_skinned_vs_spv, rt_prepass_prop_ps_spv, skinned_bindings,
                                  skinned_attrs, rhi::CullMode::None, rt_prepass_skinned_nocull_pipe,
                                  vk_rt_prepass_skinned_nocull_pipe);
            !r) {
            destroy_rt_resources();
            return r;
        }
        const std::vector<rhi::VertexBindingDesc> water_bindings = { { 0, sizeof(GpuWaterVertex) } };
        const std::vector<rhi::VertexAttributeDesc> water_attrs = {
            { 0, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, position)), rhi::VertexFormat::Float3 },
            { 1, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
            { 2, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, base_uv)), rhi::VertexFormat::Float2 },
            { 3, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, oct_tangent)), rhi::VertexFormat::Snorm16x2 },
            { 4, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, tangent_sign)), rhi::VertexFormat::Float1 },
        };
        if (auto r = make_prepass(water_vs_spv, rt_water_prepass_ps_spv, water_bindings, water_attrs,
                                  rhi::CullMode::None, rt_water_prepass_pipe, vk_rt_water_prepass_pipe);
            !r) {
            destroy_rt_resources();
            return r;
        }

        auto make_tex = [&](uint32_t w, uint32_t h, rhi::TextureFormat fmt, uint32_t usage,
                            rhi::TextureHandle& dst) -> VoidResult {
            rhi::TextureDesc td{};
            td.width = w;
            td.height = h;
            td.format = fmt;
            td.samples = rhi::SampleCount::Count1;
            td.usage = usage;
            td.register_bindless = true;
            auto res = rhi->create_texture(td);
            if (!res) return std::unexpected(res.error());
            dst = *res;
            return {};
        };

        if (auto r = make_tex(full_w, full_h, rhi::TextureFormat::D32Float,
                              rhi::k_texture_usage_depth_attachment | rhi::k_texture_usage_sampled,
                              rt_opaque_depth_tex);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_tex(full_w, full_h, rhi::TextureFormat::Rgba16Float,
                              rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled,
                              rt_normal_mask_tex);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_tex(full_w, full_h, rhi::TextureFormat::R16Float,
                              rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled, rt_contact_vis_tex);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_tex(refl_w, refl_h, rhi::TextureFormat::Rgba16Float,
                              rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled, rt_reflect_tex);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_tex(refl_w, refl_h, rhi::TextureFormat::D32Float,
                              rhi::k_texture_usage_depth_attachment | rhi::k_texture_usage_sampled,
                              rt_water_depth_tex);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_tex(refl_w, refl_h, rhi::TextureFormat::Rgba16Float,
                              rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled,
                              rt_water_normal_tex);
            !r) {
            destroy_rt_resources();
            return r;
        }
        if (auto r = make_tex(refl_w, refl_h, rhi::TextureFormat::Rgba16Float,
                              rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled, rt_water_reflect_tex);
            !r) {
            destroy_rt_resources();
            return r;
        }

        rhi->bind_global_rw_texture_2d_float(3u, rt_contact_vis_tex);
        rhi->bind_global_rw_texture_2d(6u, rt_reflect_tex);
        rhi->bind_global_rw_texture_2d(7u, rt_water_reflect_tex);

        rt_targets_w = full_w;
        rt_targets_h = full_h;
        rt_refl_w = refl_w;
        rt_refl_h = refl_h;
        rt_targets_allocated = true;
        return {};
    }

    void destroy_pipelines() {
        if (!rhi) return;
        destroy_rt_resources();
        rt_scene.shutdown();
        destroy_msaa_pipelines();
        auto kill = [&](rhi::PipelineHandle& p, VkPipeline& raw) {
            if (p.is_valid()) {
                rhi->destroy_pipeline(p);
                p = {};
            }
            raw = VK_NULL_HANDLE;
        };
        kill(exposure_pipe, vk_exposure_pipe);
        kill(cluster_build_pipe, vk_cluster_build_pipe);
        kill(cluster_cull_pipe, vk_cluster_cull_pipe);
        kill(tonemap_pipe, vk_tonemap_pipe);
        kill(tonemap_1x_pipe, vk_tonemap_1x_pipe);
        kill(post_aa_pipe, vk_post_aa_pipe);
        kill(bloom_prefilter_pipe, vk_bloom_prefilter_pipe);
        kill(bloom_downsample_pipe, vk_bloom_downsample_pipe);
        kill(bloom_upsample_pipe, vk_bloom_upsample_pipe);
        kill(bloom_spd_cs_pipe, vk_bloom_spd_cs_pipe);
        kill(bloom_prefilter_cs_pipe, vk_bloom_prefilter_cs_pipe);
        kill(bloom_downsample_cs_pipe, vk_bloom_downsample_cs_pipe);
        kill(bloom_upsample_cs_pipe, vk_bloom_upsample_cs_pipe);
        kill(refl_world_cull_back_pipe, vk_refl_world_cull_back_pipe);
        kill(monitor_world_pipe, vk_monitor_world_pipe);
        kill(monitor_prop_pipe, vk_monitor_prop_pipe);
        kill(monitor_skinned_prop_pipe, vk_monitor_skinned_prop_pipe);
        for (size_t i = 0; i < monitor_special_prop_pipe.size(); ++i) {
            for (size_t j = 0; j < monitor_special_prop_pipe[i].size(); ++j)
                kill(monitor_special_prop_pipe[i][j], vk_monitor_special_prop_pipe[i][j]);
        }
        for (size_t i = 0; i < monitor_world_translucent_pipe.size(); ++i) {
            kill(monitor_world_translucent_pipe[i], vk_monitor_world_translucent_pipe[i]);
            kill(monitor_prop_translucent_pipe[i], vk_monitor_prop_translucent_pipe[i]);
            kill(monitor_skinned_translucent_pipe[i], vk_monitor_skinned_translucent_pipe[i]);
        }
        kill(refl_world_no_cull_pipe, vk_refl_world_no_cull_pipe);
        kill(refl_prop_cull_back_pipe, vk_refl_prop_cull_back_pipe);
        kill(refl_prop_no_cull_pipe, vk_refl_prop_no_cull_pipe);
        kill(refl_skinned_prop_cull_back_pipe, vk_refl_skinned_prop_cull_back_pipe);
        kill(refl_skinned_prop_no_cull_pipe, vk_refl_skinned_prop_no_cull_pipe);
        kill(refl_teeth_pipe, vk_refl_teeth_pipe);
        kill(refl_teeth_no_cull_pipe, vk_refl_teeth_no_cull_pipe);
        kill(refl_teeth_skinned_pipe, vk_refl_teeth_skinned_pipe);
        kill(refl_teeth_skinned_no_cull_pipe, vk_refl_teeth_skinned_no_cull_pipe);
        kill(refl_eyes_pipe, vk_refl_eyes_pipe);
        kill(refl_eyes_no_cull_pipe, vk_refl_eyes_no_cull_pipe);
        kill(refl_eyes_skinned_pipe, vk_refl_eyes_skinned_pipe);
        kill(refl_eyes_skinned_no_cull_pipe, vk_refl_eyes_skinned_no_cull_pipe);
        kill(refl_eye_refract_pipe, vk_refl_eye_refract_pipe);
        kill(refl_eye_refract_no_cull_pipe, vk_refl_eye_refract_no_cull_pipe);
        kill(refl_eye_refract_skinned_pipe, vk_refl_eye_refract_skinned_pipe);
        kill(refl_eye_refract_skinned_no_cull_pipe, vk_refl_eye_refract_skinned_no_cull_pipe);
        kill(refl_skybox_pipe, vk_refl_skybox_pipe);
        kill(shadow_world_pipe, vk_shadow_world_pipe);
        kill(shadow_world_at_pipe, vk_shadow_world_at_pipe);
        kill(shadow_prop_pipe, vk_shadow_prop_pipe);
        kill(shadow_prop_at_pipe, vk_shadow_prop_at_pipe);
        kill(shadow_prop_skinned_pipe, vk_shadow_prop_skinned_pipe);
        kill(shadow_prop_skinned_at_pipe, vk_shadow_prop_skinned_at_pipe);
        kill(froxel_inject_pipe, vk_froxel_inject_pipe);
        kill(froxel_integrate_pipe, vk_froxel_integrate_pipe);
        kill(godray_screen_pipe, vk_godray_screen_pipe);
        kill(godray_screen_1x_pipe, vk_godray_screen_1x_pipe);
        kill(godray_composite_pipe, vk_godray_composite_pipe);
        kill(vol_composite_pipe, vk_vol_composite_pipe);
        kill(vol_composite_1x_pipe, vk_vol_composite_1x_pipe);
        kill(depth_froxel_max_pipe, vk_depth_froxel_max_pipe);
        kill(depth_froxel_max_1x_pipe, vk_depth_froxel_max_1x_pipe);
    }

    uint32_t alloc_world_draw(const WorldDrawDataGpu& wd) noexcept {
        if (!world_draws_mapped || world_draw_cursor >= k_max_world_draws_per_frame) {
            if (!draw_ring_overflow_warned) {
                draw_ring_overflow_warned = true;
                log::warn("World draw ring buffer capacity ({}) exceeded; excess draws skipped",
                          k_max_world_draws_per_frame);
            }
            return UINT32_MAX;
        }
        const uint32_t global_idx = draw_ring_slot * k_max_world_draws_per_frame + world_draw_cursor++;
        world_draws_mapped[global_idx] = wd;
        return global_idx;
    }

    uint32_t alloc_prop_draw(const PropDrawDataGpu& pd) noexcept {
        if (!prop_draws_mapped || prop_draw_cursor >= k_max_prop_draws_per_frame) {
            if (!draw_ring_overflow_warned) {
                draw_ring_overflow_warned = true;
                log::warn("Prop draw ring buffer capacity ({}) exceeded; excess draws skipped",
                          k_max_prop_draws_per_frame);
            }
            return UINT32_MAX;
        }
        const uint32_t global_idx = draw_ring_slot * k_max_prop_draws_per_frame + prop_draw_cursor++;
        prop_draws_mapped[global_idx] = pd;
        return global_idx;
    }

    bool push_indirect_cmd(uint32_t cmd_index_count, uint32_t first_index, uint32_t first_instance,
                           uint32_t& io_cmd_idx, int32_t vertex_offset = 0) noexcept {
        if (!indirect_cmds_mapped || indirect_cmd_cursor >= k_max_indirect_cmds_per_frame) {
            if (!draw_ring_overflow_warned) {
                draw_ring_overflow_warned = true;
                log::warn("Indirect command ring buffer capacity ({}) exceeded; excess draws skipped",
                          k_max_indirect_cmds_per_frame);
            }
            return false;
        }
        io_cmd_idx = draw_ring_slot * k_max_indirect_cmds_per_frame + indirect_cmd_cursor++;
        VkDrawIndexedIndirectCommand& c = indirect_cmds_mapped[io_cmd_idx];
        c.indexCount = cmd_index_count;
        c.instanceCount = 1u;
        c.firstIndex = first_index;
        c.vertexOffset = vertex_offset;
        c.firstInstance = first_instance;
        return true;
    }

    void flush_indirect_run(VkCommandBuffer cmd, uint32_t run_start, uint32_t run_count,
                            uint32_t& io_draw_calls) const noexcept {
        if (run_count == 0u) return;
        if (use_mdi && vk_indirect_cmds_buf != VK_NULL_HANDLE) {
            const VkDeviceSize offset = static_cast<VkDeviceSize>(run_start) * sizeof(VkDrawIndexedIndirectCommand);
            vkCmdDrawIndexedIndirect(cmd, vk_indirect_cmds_buf, offset, run_count,
                                     static_cast<uint32_t>(sizeof(VkDrawIndexedIndirectCommand)));
            io_draw_calls += 1u;
        } else {
            for (uint32_t i = 0; i < run_count; ++i) {
                const auto& c = indirect_cmds_mapped[run_start + i];
                vkCmdDrawIndexed(cmd, c.indexCount, c.instanceCount, c.firstIndex, c.vertexOffset, c.firstInstance);
            }
            io_draw_calls += run_count;
        }
    }

    WorldDrawDataGpu build_world_draw_data(const RenderWorldBatchComponent& batch, const CullBoundsComponent& cb,
                                           const GpuMaterial& mat, const CameraParams& camera) const noexcept {
        WorldDrawDataGpu wd{};
        wd.base_tex_index = mat.base_tex_bindless;
        wd.base_tex2_index = mat.base_tex2_bindless;
        wd.lightmap_tex_index = camera.debug_no_lightmap ? white_fallback_bindless : lightmap_bindless;
        wd.flags = mat.base_flags;
        if (cb.is_3d_skybox) wd.flags |= k_mat_flag_sky3d;
        if (camera.debug_no_lightmap) wd.flags |= k_mat_flag_unlit;
        if (batch.is_displacement) wd.flags |= k_mat_flag_displacement;
        wd.tint_and_alpha = mat.tint_and_alpha;
        wd.alpha_test_ref = mat.alpha_test_ref;
        wd.bump_tex_index = mat.bump_tex_bindless;
        uint32_t env_cube_idx = mat.env_cubemap_bindless;
        if (batch.env_cubemap_bindless != rhi::k_invalid_bindless_index) {
            env_cube_idx = batch.env_cubemap_bindless;
            wd.flags |= k_mat_flag_has_env_map;
        }
        if (graphics.lighting_detail == QualityLevel::Low) {
            wd.flags &= ~(k_mat_flag_has_bump | k_mat_flag_has_env_map);
        }
        wd.packed_env_indices = (env_cube_idx & 0xFFFFu) | ((mat.env_mask_bindless & 0xFFFFu) << 16u);
        wd.packed_env_tint_rg = mat.packed_env_tint_rg;
        wd.packed_env_tint_b_mod = mat.packed_env_tint_b_mod;
        wd.packed_base_scroll = mat.packed_base_scroll;
        wd.packed_tex2_scroll = mat.packed_tex2_scroll;
        wd.seamless_scale = mat.seamless_scale;
        wd.detail_tex_index = mat.detail_tex_bindless;
        wd.detail_scale = mat.detail_scale;
        wd.detail_blend_factor = mat.detail_blend_factor;
        wd.detail_blend_mode = mat.detail_blend_mode;
        const uint32_t cube2_idx = (batch.env_cubemap2_bindless != rhi::k_invalid_bindless_index)
                                       ? (batch.env_cubemap2_bindless & 0xFFFFu)
                                       : 0xFFFFu;
        wd.packed_env_cube2_and_blend =
            cube2_idx | (static_cast<uint32_t>(scene::float_to_half(batch.env_map_blend)) << 16u);
        wd.packed_env_fresnel_rg = mat.packed_env_fresnel_rg;
        wd.env_fresnel_exp = mat.env_fresnel_exp;
        return wd;
    }

    bool build_prop_draw_data(entt::entity e, const RenderPropBatchComponent& pb, const CullBoundsComponent& cb,
                              const GpuMaterial& mat, const CameraParams& camera,
                              PropDrawDataGpu& out_pd) const noexcept {
        PropDrawDataGpu pd{};
        uint32_t max_bones = 0u;
        if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
            link && link->state_entity != entt::null) {
            const auto& st = render_registry.get<DynamicEntityStateComponent>(link->state_entity);
            pd.model_pos = st.active_pos;
            pd.model_quat = st.active_quat;
            if (pb.is_skinned) {
                if (st.active_bone_offset == UINT32_MAX) return false; // Palette overflow guard
                pd.bone_offset = st.active_bone_offset;
                if (st.skeleton_index < skeletons.size()) {
                    max_bones = static_cast<uint32_t>(skeletons[st.skeleton_index].bones.size());
                }
            }
        }
        pd.base_tex_index = mat.base_tex_bindless;
        pd.flags = mat.base_flags;
        pd.extra_flags = mat.prop_extra_flags;
        if (pb.is_skinned) pd.extra_flags |= k_prop_flag_is_skinned;
        if (cb.is_3d_skybox) pd.flags |= k_mat_flag_sky3d;
        if (camera.debug_no_lightmap) {
            pd.flags |= k_mat_flag_unlit;
        } else if (pb.use_vhv) {
            pd.flags |= k_mat_flag_prop_vhv;
        }
        uint32_t env_cube_idx = mat.env_cubemap_bindless;
        if (pb.env_cubemap_bindless != rhi::k_invalid_bindless_index) {
            env_cube_idx = pb.env_cubemap_bindless;
            pd.flags |= k_mat_flag_has_env_map;
        }
        if (graphics.lighting_detail == QualityLevel::Low) {
            pd.flags &= ~(k_mat_flag_has_bump | k_mat_flag_has_env_map);
            pd.extra_flags &= ~(k_prop_flag_phong | k_prop_flag_rim_light);
        }
        pd.light_entry_index = pb.light_entry_index;
        pd.tint_and_alpha = mat.tint_and_alpha;
        pd.alpha_test_ref = mat.alpha_test_ref;
        pd.packed_env_indices = (env_cube_idx & 0xFFFFu) | ((mat.env_mask_bindless & 0xFFFFu) << 16u);
        const uint32_t cube2_idx = (pb.env_cubemap2_bindless != rhi::k_invalid_bindless_index)
                                       ? (pb.env_cubemap2_bindless & 0xFFFFu)
                                       : 0xFFFFu;
        pd.packed_env_cube2_and_blend =
            cube2_idx | (static_cast<uint32_t>(scene::float_to_half(pb.env_map_blend)) << 16u);
        pd.packed_env_fresnel_rg = mat.packed_env_fresnel_rg;
        pd.env_fresnel_exp = mat.env_fresnel_exp;

        const bool is_eye_mat =
            (mat.prop_extra_flags & (k_prop_flag_shader_eyes | k_prop_flag_shader_eye_refract)) != 0u;
        const bool is_teeth_mat = (mat.prop_extra_flags & k_prop_flag_shader_teeth) != 0u;
        const RenderPropEyeComponent* eye =
            (is_eye_mat || is_teeth_mat) ? render_registry.try_get<RenderPropEyeComponent>(e) : nullptr;
        const bool valid_eye_bone =
            pb.is_skinned && eye && eye->eye_bone_index >= 0 && static_cast<uint32_t>(eye->eye_bone_index) < max_bones;
        if (is_eye_mat && pb.has_eyeball_meta && eye && pb.pass_kind == scene::RenderPassKind::Opaque) {
            pd.bump_tex_index = mat.iris_tex_bindless;
            pd.phong_exp_tex_index = mat.cornea_tex_bindless;
            pd.detail_tex_index = mat.ambient_occl_tex_bindless;
            pd.phong_params = glm::vec4(eye->eye_origin_local, eye->eye_radius);
            pd.phong_fresnel_and_si_min = glm::vec4(eye->eye_up_local, eye->eye_iris_scale);
            pd.self_illum_tint_and_max = glm::vec4(eye->eye_forward_local, 0.0f);
            pd.env_tint_and_si_exp = glm::vec4(mat.ambient_occl_color, mat.dilation);
            pd.detail_scale = mat.parallax_strength;
            pd.detail_blend_factor = mat.cornea_bump_strength;
            pd.detail_blend_mode = valid_eye_bone ? static_cast<uint32_t>(eye->eye_bone_index) : 0xFFFFFFFFu;
        } else if (is_teeth_mat && pb.pass_kind == scene::RenderPassKind::Opaque) {
            // Default mouth openness (0.65) keeps parted teeth naturally shaded until facial flexes are driven.
            pd.bump_tex_index = mat.bump_tex_bindless;
            pd.phong_params = glm::vec4(mat.phong_params.x, mat.phong_params.y, 0.65f, 0.0f);
            pd.phong_fresnel_and_si_min =
                glm::vec4(eye ? eye->eye_forward_local : glm::vec3(0.0f, -1.0f, 0.0f), 0.0f);
            pd.detail_blend_mode = valid_eye_bone ? static_cast<uint32_t>(eye->eye_bone_index) : 0xFFFFFFFFu;
        } else {
            pd.extra_flags &= ~(k_prop_flag_shader_eyes | k_prop_flag_shader_eye_refract | k_prop_flag_shader_teeth);
            pd.bump_tex_index = mat.bump_tex_bindless;
            pd.phong_exp_tex_index = mat.phong_exp_bindless;
            pd.env_tint_and_si_exp = glm::vec4(mat.env_map_tint, mat.self_illum_fresnel_exp);
            pd.phong_params = mat.phong_params;
            pd.phong_fresnel_and_si_min = mat.phong_fresnel_and_si_min;
            pd.self_illum_tint_and_max = mat.self_illum_tint_and_max;
            pd.detail_tex_index = mat.detail_tex_bindless;
            pd.detail_scale = mat.detail_scale;
            pd.detail_blend_factor = mat.detail_blend_factor;
            pd.detail_blend_mode = mat.detail_blend_mode;
        }
        out_pd = pd;
        return true;
    }

    enum class WorldPass { Full, Reflection, Baked, SimpleLocal, Monitor };

    [[nodiscard]] bool batch_intersects_non_baked_local_lights(const glm::vec3& bmin,
                                                               const glm::vec3& bmax) const noexcept {
        if (has_non_baked_dir_this_frame) return true;
        if (scratch_non_baked_spheres.empty()) return false;
        if (bmax.x < non_baked_union_min.x || bmin.x > non_baked_union_max.x ||
            bmax.y < non_baked_union_min.y || bmin.y > non_baked_union_max.y ||
            bmax.z < non_baked_union_min.z || bmin.z > non_baked_union_max.z) {
            return false;
        }
        for (const glm::vec4& s : scratch_non_baked_spheres) {
            const float cx = std::clamp(s.x, bmin.x, bmax.x) - s.x;
            const float cy = std::clamp(s.y, bmin.y, bmax.y) - s.y;
            const float cz = std::clamp(s.z, bmin.z, bmax.z) - s.z;
            if ((cx * cx + cy * cy + cz * cz) <= s.w) return true;
        }
        return false;
    }

    void draw_batch_list(VkCommandBuffer cmd, std::vector<entt::entity>& batch_entities, const glm::mat4& view_proj,
                         const glm::vec3& sort_ref_pos, scene::RenderPassKind pass_kind, const CameraParams& camera,
                         uint32_t& io_draw_calls, uint32_t& io_pipe_binds, uint32_t& io_push_bytes,
                         WorldPass pass = WorldPass::Full, bool /*use_rt_pipes*/ = false) {
        const bool use_refl_pipes = pass == WorldPass::Reflection;

        if (batch_entities.empty()) return;

        const auto& link_pool_shared = render_registry.storage<DynamicEntityLinkComponent>();
        const auto& st_pool_shared = render_registry.storage<DynamicEntityStateComponent>();
        auto resolve_batch_pass = [&](entt::entity e, const CullBoundsComponent& cb) noexcept -> WorldPass {
            if (pass != WorldPass::SimpleLocal && pass != WorldPass::Full) return pass;
            if (cb.is_3d_skybox) return WorldPass::Baked;
            glm::vec3 bmin = cb.bounds_min;
            glm::vec3 bmax = cb.bounds_max;
            if (link_pool_shared.contains(e)) {
                const entt::entity st_ent = link_pool_shared.get(e).state_entity;
                if (st_ent != entt::null && st_pool_shared.contains(st_ent)) {
                    math::transform_aabb(st_pool_shared.get(st_ent).active_model, cb.bounds_min, cb.bounds_max, bmin,
                                         bmax);
                }
            }
            return batch_intersects_non_baked_local_lights(bmin, bmax) ? pass : WorldPass::Baked;
        };

        // Sort opaque/alpha-test front-to-back within (is_dynamic, no_cull) so static draws coalesce
        // into a single vkCmdDrawIndexedIndirect call per pipeline with one viewProj push constant.
        if (pass_kind != scene::RenderPassKind::Translucent) {
            scratch_sort_keys.clear();
            scratch_sort_keys.reserve(batch_entities.size());
            const auto& cb_pool = render_registry.storage<CullBoundsComponent>();
            const auto& wb_pool = render_registry.storage<RenderWorldBatchComponent>();
            const auto& link_pool = render_registry.storage<DynamicEntityLinkComponent>();
            const auto& st_pool = render_registry.storage<DynamicEntityStateComponent>();
            constexpr uint32_t k_complex_world_mask =
                k_mat_flag_has_bump | k_mat_flag_has_env_map | k_mat_flag_has_detail | k_mat_flag_displacement |
                k_mat_flag_seamless | k_mat_flag_refract | k_mat_flag_unlit_two_tex | k_mat_flag_self_illum;
            for (entt::entity e : batch_entities) {
                const auto& cb = cb_pool.get(e);
                const auto& wb = wb_pool.get(e);
                const uint32_t mat_idx = wb.material_index;
                const bool valid_mat = mat_idx < gpu_materials.size();
                const bool no_cull = camera.debug_no_cull || (valid_mat && gpu_materials[mat_idx].no_cull);
                const bool is_complex =
                    use_refl_pipes || pass_kind != scene::RenderPassKind::Opaque || no_cull || wb.is_displacement ||
                    wb.env_cubemap_bindless != rhi::k_invalid_bindless_index || !valid_mat ||
                    ((gpu_materials[mat_idx].base_flags & k_complex_world_mask) != 0u);
                glm::vec3 sc = cb.sort_center;
                bool is_dynamic = false;
                if (link_pool.contains(e)) {
                    const entt::entity st_ent = link_pool.get(e).state_entity;
                    if (st_ent != entt::null && st_pool.contains(st_ent)) {
                        sc = glm::vec3(st_pool.get(st_ent).active_model * glm::vec4(sc, 1.0f));
                        is_dynamic = true;
                    }
                }
                const glm::vec3 d = sc - sort_ref_pos;
                const WorldPass eff_pass =
                    (pass_kind == scene::RenderPassKind::Opaque) ? resolve_batch_pass(e, cb) : pass;
                const uint32_t is_lit = (eff_pass != WorldPass::Baked) ? 1u : 0u;
                const uint32_t sort_flags =
                    (is_dynamic ? 8u : 0u) | (no_cull ? 4u : 0u) | (is_complex ? 2u : 0u) | is_lit;
                scratch_sort_keys.push_back(SortDrawKey{ glm::dot(d, d), sort_flags, e });
            }
            std::sort(scratch_sort_keys.begin(), scratch_sort_keys.end(),
                      [](const SortDrawKey& a, const SortDrawKey& b) {
                          if (a.no_cull != b.no_cull) return a.no_cull < b.no_cull;
                          if (a.dist_sq != b.dist_sq) return a.dist_sq < b.dist_sq;
                          return entt::to_integral(a.entity) < entt::to_integral(b.entity);
                      });
            for (size_t i = 0; i < scratch_sort_keys.size(); ++i) {
                batch_entities[i] = scratch_sort_keys[i].entity;
            }
        }

        VkPipeline active_pipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->shared_pipeline_layout();
        const VkShaderStageFlags k_push_stages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        uint32_t run_start = 0u;
        uint32_t run_count = 0u;
        bool static_mvp_pushed = false;

        for (entt::entity e : batch_entities) {
            const auto& batch = render_registry.get<RenderWorldBatchComponent>(e);
            const auto& cb = render_registry.get<CullBoundsComponent>(e);
            if (batch.index_count == 0 || batch.material_index >= gpu_materials.size()) continue;
            const GpuMaterial& mat = gpu_materials[batch.material_index];

            const auto draw_data = build_world_draw_data(batch, cb, mat, camera);
            const bool force_no_cull = mat.no_cull || camera.debug_no_cull;
            VkPipeline desired_pipe = VK_NULL_HANDLE;
            if (pass == WorldPass::Monitor) {
                desired_pipe = vk_monitor_world_pipe;
            } else if (use_refl_pipes) {
                desired_pipe = force_no_cull ? vk_refl_world_no_cull_pipe : vk_refl_world_cull_back_pipe;
            } else if (pass_kind == scene::RenderPassKind::Opaque) {
                constexpr uint32_t k_complex_world_mask =
                    k_mat_flag_has_bump | k_mat_flag_has_env_map | k_mat_flag_has_detail | k_mat_flag_displacement |
                    k_mat_flag_seamless | k_mat_flag_refract | k_mat_flag_unlit_two_tex | k_mat_flag_self_illum;
                const bool use_simple = !force_no_cull && !batch.is_displacement &&
                                        batch.env_cubemap_bindless == rhi::k_invalid_bindless_index &&
                                        ((mat.base_flags & k_complex_world_mask) == 0u) &&
                                        vk_world_simple_opaque_cull_back_pipe != VK_NULL_HANDLE;
                const WorldPass batch_pass = resolve_batch_pass(e, cb);
                if (force_no_cull) {
                    desired_pipe = vk_world_opaque_no_cull_pipe;
                } else if (use_simple) {
                    if (batch_pass == WorldPass::Baked) {
                        desired_pipe = vk_world_simple_baked_opaque_cull_back_pipe;
                    } else if (batch_pass == WorldPass::SimpleLocal) {
                        desired_pipe = vk_world_simple_local_opaque_cull_back_pipe;
                    } else {
                        desired_pipe = vk_world_simple_opaque_cull_back_pipe;
                    }
                } else if ((mat.base_flags & (k_mat_flag_seamless | k_mat_flag_refract)) != 0u) {
                    desired_pipe = vk_world_opaque_cull_back_pipe;
                } else if (batch_pass == WorldPass::Baked) {
                    // Match SLW_WORLD_TERRAIN against the effective flags, including debug and quality overrides.
                    const auto flags = draw_data.flags;
                    const bool terrain =
                        (flags & ~k_mat_flag_has_base2) == (k_mat_flag_displacement | k_mat_flag_has_bump);
                    desired_pipe = terrain ? vk_world_terrain_opaque_cull_back_pipe
                                           : vk_world_baked_opaque_cull_back_pipe;
                } else if (batch_pass == WorldPass::SimpleLocal) {
                    const auto flags = draw_data.flags;
                    const bool terrain =
                        (flags & ~k_mat_flag_has_base2) == (k_mat_flag_displacement | k_mat_flag_has_bump);
                    desired_pipe = terrain ? vk_world_local_terrain_opaque_cull_back_pipe
                                           : vk_world_local_opaque_cull_back_pipe;
                } else {
                    desired_pipe = vk_world_opaque_cull_back_pipe;
                }
            } else if (pass_kind == scene::RenderPassKind::AlphaTest) {
                desired_pipe = force_no_cull ? vk_world_alpha_test_no_cull_pipe : vk_world_alpha_test_cull_back_pipe;
            } else {
                desired_pipe = mat.additive ? vk_world_additive_pipe : vk_world_translucent_pipe;
            }
            if (desired_pipe == VK_NULL_HANDLE) continue;

            const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
            const bool is_dynamic = (link && link->state_entity != entt::null);

            const uint32_t draw_idx = alloc_world_draw(draw_data);
            if (draw_idx == UINT32_MAX) break;

            if (desired_pipe != active_pipe) {
                flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                run_count = 0u;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desired_pipe);
                active_pipe = desired_pipe;
                io_pipe_binds += 1u;
            }

            if (is_dynamic) {
                flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                run_count = 0u;
                const WorldPushConstants pc{
                    view_proj * render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model
                };
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
                io_push_bytes += static_cast<uint32_t>(sizeof(pc));
                static_mvp_pushed = false;
                vkCmdDrawIndexed(cmd, batch.index_count, 1u, batch.first_index, 0, draw_idx);
                io_draw_calls += 1u;
            } else {
                if (!static_mvp_pushed) {
                    flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                    run_count = 0u;
                    const WorldPushConstants pc{ view_proj };
                    vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
                    io_push_bytes += static_cast<uint32_t>(sizeof(pc));
                    static_mvp_pushed = true;
                }
                uint32_t cmd_idx = 0u;
                if (!push_indirect_cmd(batch.index_count, batch.first_index, draw_idx, cmd_idx)) break;
                if (run_count == 0u) run_start = cmd_idx;
                run_count += 1u;
            }
        }
        flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
    }

    enum class PropLighting { Full, Simple, BakedCoverage };

    void draw_prop_batch_list(VkCommandBuffer cmd, std::vector<entt::entity>& batch_entities, VkBuffer prop_vb,
                              VkBuffer prop_ib, VkBuffer skinned_vb, VkBuffer skinned_ib, const glm::mat4& view_proj,
                              const glm::vec3& sort_ref_pos, scene::RenderPassKind pass_kind,
                              const CameraParams& camera, uint32_t& io_draw_calls, uint32_t& io_pipe_binds,
                              uint32_t& io_push_bytes, bool use_refl_pipes = false,
                              PropLighting lighting = PropLighting::Full, bool monitor_pass = false,
                              bool /*use_rt_pipes*/ = false) {

        if (batch_entities.empty()) return;
        const bool simple_lighting = lighting != PropLighting::Full;

        if (pass_kind != scene::RenderPassKind::Translucent) {
            scratch_sort_keys.clear();
            scratch_sort_keys.reserve(batch_entities.size());
            const auto& cb_pool = render_registry.storage<CullBoundsComponent>();
            const auto& pb_pool = render_registry.storage<RenderPropBatchComponent>();
            const auto& link_pool = render_registry.storage<DynamicEntityLinkComponent>();
            const auto& st_pool = render_registry.storage<DynamicEntityStateComponent>();
            for (entt::entity e : batch_entities) {
                const auto& cb = cb_pool.get(e);
                const auto& pb = pb_pool.get(e);
                const uint32_t mat_idx = pb.material_index;
                const bool no_cull =
                    camera.debug_no_cull || (mat_idx < gpu_materials.size() && gpu_materials[mat_idx].no_cull);
                glm::vec3 sc = cb.sort_center;
                if (link_pool.contains(e)) {
                    const entt::entity st_ent = link_pool.get(e).state_entity;
                    if (st_ent != entt::null && st_pool.contains(st_ent)) {
                        sc = glm::vec3(st_pool.get(st_ent).active_model * glm::vec4(sc, 1.0f));
                    }
                }
                const glm::vec3 d = sc - sort_ref_pos;
                const bool valid_mat = mat_idx < gpu_materials.size();
                const uint32_t extra = valid_mat ? gpu_materials[mat_idx].prop_extra_flags : 0u;
                const bool special_eye_teeth =
                    pass_kind == scene::RenderPassKind::Opaque &&
                    (((extra & k_prop_flag_shader_teeth) != 0u) ||
                     (pb.has_eyeball_meta &&
                      ((extra & (k_prop_flag_shader_eyes | k_prop_flag_shader_eye_refract)) != 0u)));
                const bool is_simple = !use_refl_pipes && !pb.is_skinned && !special_eye_teeth && simple_lighting &&
                                       ((extra & (k_prop_flag_phong | k_prop_flag_rim_light)) == 0u);
                const uint32_t sort_key_flags = (pb.is_skinned ? 8u : 0u) | (special_eye_teeth ? 4u : 0u) |
                                                (no_cull ? 2u : 0u) | (is_simple ? 0u : 1u);
                scratch_sort_keys.push_back(SortDrawKey{ glm::dot(d, d), sort_key_flags, e });
            }
            std::sort(scratch_sort_keys.begin(), scratch_sort_keys.end(),
                      [](const SortDrawKey& a, const SortDrawKey& b) {
                          if (a.no_cull != b.no_cull) return a.no_cull < b.no_cull;
                          if (a.dist_sq != b.dist_sq) return a.dist_sq < b.dist_sq;
                          return entt::to_integral(a.entity) < entt::to_integral(b.entity);
                      });
            for (size_t i = 0; i < scratch_sort_keys.size(); ++i) {
                batch_entities[i] = scratch_sort_keys[i].entity;
            }
        }

        int active_geo = -1; // 0 = static prop, 1 = skinned prop
        VkPipeline active_pipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->shared_pipeline_layout();
        const VkDeviceSize vb_offset = 0;
        const VkShaderStageFlags k_push_stages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bool mvp_pushed = false;
        uint32_t run_start = 0u;
        uint32_t run_count = 0u;

        for (entt::entity e : batch_entities) {
            const auto& pb = render_registry.get<RenderPropBatchComponent>(e);
            const auto& cb = render_registry.get<CullBoundsComponent>(e);
            if (pb.index_count == 0 || pb.material_index >= gpu_materials.size()) continue;
            const GpuMaterial& mat = gpu_materials[pb.material_index];

            const int want_geo = pb.is_skinned ? 1 : 0;
            if (want_geo == 1) {
                if (skinned_vb == VK_NULL_HANDLE || skinned_ib == VK_NULL_HANDLE) continue;
            } else {
                if (prop_vb == VK_NULL_HANDLE || prop_ib == VK_NULL_HANDLE) continue;
            }

            const bool force_no_cull = mat.no_cull || camera.debug_no_cull;
            VkPipeline desired_pipe = VK_NULL_HANDLE;
            const bool is_teeth = (mat.prop_extra_flags & k_prop_flag_shader_teeth) != 0u;
            const bool is_eyes = pb.has_eyeball_meta && (mat.prop_extra_flags & k_prop_flag_shader_eyes) != 0u;
            const bool is_eye_refract =
                pb.has_eyeball_meta && (mat.prop_extra_flags & k_prop_flag_shader_eye_refract) != 0u;
            if (monitor_pass) {
                if (pass_kind == scene::RenderPassKind::Opaque && (is_teeth || is_eyes || is_eye_refract)) {
                    const size_t kind = is_eye_refract ? 2u : (is_eyes ? 1u : 0u);
                    desired_pipe = vk_monitor_special_prop_pipe[kind][pb.is_skinned ? 1u : 0u];
                } else {
                    desired_pipe = pb.is_skinned ? vk_monitor_skinned_prop_pipe : vk_monitor_prop_pipe;
                }
            } else if (pass_kind == scene::RenderPassKind::Opaque && (is_teeth || is_eyes || is_eye_refract)) {
                if (use_refl_pipes) {
                    if (is_eye_refract) {
                        desired_pipe =
                            pb.is_skinned
                                ? (force_no_cull ? vk_refl_eye_refract_skinned_no_cull_pipe
                                                 : vk_refl_eye_refract_skinned_pipe)
                                : (force_no_cull ? vk_refl_eye_refract_no_cull_pipe : vk_refl_eye_refract_pipe);
                    } else if (is_eyes) {
                        desired_pipe = pb.is_skinned
                                           ? (force_no_cull ? vk_refl_eyes_skinned_no_cull_pipe
                                                            : vk_refl_eyes_skinned_pipe)
                                           : (force_no_cull ? vk_refl_eyes_no_cull_pipe : vk_refl_eyes_pipe);
                    } else {
                        desired_pipe = pb.is_skinned
                                           ? (force_no_cull ? vk_refl_teeth_skinned_no_cull_pipe
                                                            : vk_refl_teeth_skinned_pipe)
                                           : (force_no_cull ? vk_refl_teeth_no_cull_pipe : vk_refl_teeth_pipe);
                    }
                } else {
                    if (is_eye_refract) {
                        desired_pipe =
                            pb.is_skinned
                                ? (force_no_cull ? vk_eye_refract_skinned_opaque_no_cull_pipe
                                                 : vk_eye_refract_skinned_opaque_pipe)
                                : (force_no_cull ? vk_eye_refract_opaque_no_cull_pipe : vk_eye_refract_opaque_pipe);
                    } else if (is_eyes) {
                        desired_pipe = pb.is_skinned
                                           ? (force_no_cull ? vk_eyes_skinned_opaque_no_cull_pipe
                                                            : vk_eyes_skinned_opaque_pipe)
                                           : (force_no_cull ? vk_eyes_opaque_no_cull_pipe : vk_eyes_opaque_pipe);
                    } else {
                        desired_pipe = pb.is_skinned
                                           ? (force_no_cull ? vk_teeth_skinned_opaque_no_cull_pipe
                                                            : vk_teeth_skinned_opaque_pipe)
                                           : (force_no_cull ? vk_teeth_opaque_no_cull_pipe : vk_teeth_opaque_pipe);
                    }
                }
            } else if (pb.is_skinned) {
                if (use_refl_pipes) {
                    desired_pipe =
                        force_no_cull ? vk_refl_skinned_prop_no_cull_pipe : vk_refl_skinned_prop_cull_back_pipe;
                } else if (pass_kind == scene::RenderPassKind::Opaque) {
                    desired_pipe =
                        force_no_cull ? vk_skinned_prop_opaque_no_cull_pipe : vk_skinned_prop_opaque_cull_back_pipe;
                } else if (pass_kind == scene::RenderPassKind::AlphaTest) {
                    desired_pipe = force_no_cull ? vk_skinned_prop_alpha_test_no_cull_pipe
                                                 : vk_skinned_prop_alpha_test_cull_back_pipe;
                } else {
                    desired_pipe = mat.additive ? vk_skinned_prop_additive_pipe : vk_skinned_prop_translucent_pipe;
                }
            } else {
                if (use_refl_pipes) {
                    desired_pipe = force_no_cull ? vk_refl_prop_no_cull_pipe : vk_refl_prop_cull_back_pipe;
                } else if (pass_kind == scene::RenderPassKind::Opaque) {
                    const bool use_simple =
                        simple_lighting && (mat.prop_extra_flags & (k_prop_flag_phong | k_prop_flag_rim_light)) == 0u;
                    desired_pipe =
                        use_simple ? (force_no_cull ? vk_prop_simple_no_cull_pipe : vk_prop_simple_cull_back_pipe)
                                   : (force_no_cull ? vk_prop_opaque_no_cull_pipe : vk_prop_opaque_cull_back_pipe);
                } else if (pass_kind == scene::RenderPassKind::AlphaTest) {
                    const bool use_simple =
                        simple_lighting && (mat.prop_extra_flags & (k_prop_flag_phong | k_prop_flag_rim_light)) == 0u;
                    desired_pipe = use_simple ? (force_no_cull ? vk_prop_simple_alpha_test_no_cull_pipe
                                                               : vk_prop_simple_alpha_test_cull_back_pipe)
                                              : (force_no_cull ? vk_prop_alpha_test_no_cull_pipe
                                                               : vk_prop_alpha_test_cull_back_pipe);
                } else {
                    desired_pipe = mat.additive ? vk_prop_additive_pipe : vk_prop_translucent_pipe;
                }
            }
            if (desired_pipe == VK_NULL_HANDLE) continue;

            PropDrawDataGpu pd{};
            if (!build_prop_draw_data(e, pb, cb, mat, camera, pd)) continue;
            constexpr uint32_t k_required_baked_flags = k_mat_flag_alpha_test | k_mat_flag_prop_vhv;
            constexpr uint32_t k_incompatible_baked_flags = k_mat_flag_unlit | k_mat_flag_sky3d |
                                                            k_mat_flag_has_detail | k_mat_flag_has_env_map |
                                                            k_mat_flag_refract;
            // Static batches have world-space bounds. Retain clustered lighting wherever a local light can reach.
            if (lighting == PropLighting::BakedCoverage && !pb.is_skinned &&
                (pd.flags & (k_required_baked_flags | k_incompatible_baked_flags)) == k_required_baked_flags &&
                (pd.extra_flags & (k_prop_flag_phong | k_prop_flag_rim_light)) == 0u &&
                !render_registry.all_of<DynamicEntityLinkComponent>(e) &&
                !batch_intersects_non_baked_local_lights(cb.bounds_min, cb.bounds_max)) {
                desired_pipe = vk_prop_baked_coverage_pipes[force_no_cull ? 1u : 0u];
            }
            const uint32_t draw_idx = alloc_prop_draw(pd);
            if (draw_idx == UINT32_MAX) break;

            if (active_geo != want_geo || desired_pipe != active_pipe) {
                flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                run_count = 0u;
                if (active_geo != want_geo) {
                    if (want_geo == 1) {
                        vkCmdBindVertexBuffers(cmd, 0, 1, &skinned_vb, &vb_offset);
                        vkCmdBindIndexBuffer(cmd, skinned_ib, 0, skinned_index_type);
                    } else {
                        vkCmdBindVertexBuffers(cmd, 0, 1, &prop_vb, &vb_offset);
                        vkCmdBindIndexBuffer(cmd, prop_ib, 0, prop_index_type);
                    }
                    active_geo = want_geo;
                }
                if (desired_pipe != active_pipe) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desired_pipe);
                    active_pipe = desired_pipe;
                    io_pipe_binds += 1u;
                }
            }

            if (!mvp_pushed) {
                const PropPushConstants pc{ view_proj };
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
                io_push_bytes += static_cast<uint32_t>(sizeof(pc));
                mvp_pushed = true;
            }

            uint32_t cmd_idx = 0u;
            if (!push_indirect_cmd(pb.index_count, pb.first_index, draw_idx, cmd_idx, pb.vertex_offset)) break;
            if (run_count == 0u) run_start = cmd_idx;
            run_count += 1u;
        }
        flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
    }

    void draw_translucent_interleaved(VkCommandBuffer cmd, const std::vector<entt::entity>& world_list,
                                      const std::vector<entt::entity>& prop_list, VkBuffer world_vb, VkBuffer world_ib,
                                      VkBuffer prop_vb, VkBuffer prop_ib, VkBuffer skinned_vb, VkBuffer skinned_ib,
                                      const glm::vec3& ref_pos, const glm::mat4& view_proj, const CameraParams& camera,
                                      uint32_t& io_draw_calls, uint32_t& io_pipe_binds, uint32_t& io_push_bytes,
                                      bool monitor_pass = false) {

        auto& items = scratch_translucent_items;
        items.clear();
        const bool can_world = (world_vb != VK_NULL_HANDLE && world_ib != VK_NULL_HANDLE);
        const bool can_prop = (prop_vb != VK_NULL_HANDLE && prop_ib != VK_NULL_HANDLE) ||
                              (skinned_vb != VK_NULL_HANDLE && skinned_ib != VK_NULL_HANDLE);
        items.reserve((can_world ? world_list.size() : 0u) + (can_prop ? prop_list.size() : 0u));
        auto push_sort_item = [&](entt::entity e, bool is_prop) {
            const auto& cb = render_registry.get<CullBoundsComponent>(e);
            glm::vec3 sc = cb.sort_center;
            if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
                link && link->state_entity != entt::null) {
                sc = glm::vec3(render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model *
                               glm::vec4(sc, 1.0f));
            }
            const glm::vec3 d = sc - ref_pos;
            items.push_back(TranslucentDrawItem{ glm::dot(d, d), e, is_prop });
        };
        if (can_world) {
            for (entt::entity e : world_list)
                push_sort_item(e, false);
        }
        if (can_prop) {
            for (entt::entity e : prop_list)
                push_sort_item(e, true);
        }
        if (items.empty()) return;

        std::sort(items.begin(), items.end(),
                  [](const TranslucentDrawItem& a, const TranslucentDrawItem& b) { return a.dist_sq > b.dist_sq; });

        int active_geo = -1; // 0=world, 1=prop, 2=skinned
        VkPipeline active_pipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->shared_pipeline_layout();
        const VkDeviceSize vb_offset = 0;
        const VkShaderStageFlags k_push_stages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bool static_mvp_pushed = false;
        uint32_t run_start = 0u;
        uint32_t run_count = 0u;

        for (const auto& item : items) {
            const auto& cb = render_registry.get<CullBoundsComponent>(item.entity);
            if (!item.is_prop) {
                const auto& batch = render_registry.get<RenderWorldBatchComponent>(item.entity);
                if (batch.index_count == 0 || batch.material_index >= gpu_materials.size()) continue;
                const GpuMaterial& mat = gpu_materials[batch.material_index];
                const VkPipeline pipe = monitor_pass
                                            ? vk_monitor_world_translucent_pipe[mat.additive ? 1u : 0u]
                                            : (mat.additive ? vk_world_additive_pipe : vk_world_translucent_pipe);
                if (pipe == VK_NULL_HANDLE) continue;

                const uint32_t draw_idx = alloc_world_draw(build_world_draw_data(batch, cb, mat, camera));
                if (draw_idx == UINT32_MAX) break;

                if (active_geo != 0 || pipe != active_pipe) {
                    flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                    run_count = 0u;
                    if (active_geo != 0) {
                        vkCmdBindVertexBuffers(cmd, 0, 1, &world_vb, &vb_offset);
                        vkCmdBindIndexBuffer(cmd, world_ib, 0, world_index_type);
                        active_geo = 0;
                    }
                    if (pipe != active_pipe) {
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                        active_pipe = pipe;
                        io_pipe_binds += 1u;
                    }
                }

                const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(item.entity);
                if (link && link->state_entity != entt::null) {
                    flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                    run_count = 0u;
                    const WorldPushConstants pc{
                        view_proj * render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model
                    };
                    vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
                    io_push_bytes += static_cast<uint32_t>(sizeof(pc));
                    static_mvp_pushed = false;
                    vkCmdDrawIndexed(cmd, batch.index_count, 1u, batch.first_index, 0, draw_idx);
                    io_draw_calls += 1u;
                } else {
                    if (!static_mvp_pushed) {
                        const WorldPushConstants pc{ view_proj };
                        vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
                        io_push_bytes += static_cast<uint32_t>(sizeof(pc));
                        static_mvp_pushed = true;
                    }
                    uint32_t cmd_idx = 0u;
                    if (!push_indirect_cmd(batch.index_count, batch.first_index, draw_idx, cmd_idx)) break;
                    if (run_count == 0u) run_start = cmd_idx;
                    run_count += 1u;
                }
            } else {
                const auto& pb = render_registry.get<RenderPropBatchComponent>(item.entity);
                if (pb.index_count == 0 || pb.material_index >= gpu_materials.size()) continue;
                const GpuMaterial& mat = gpu_materials[pb.material_index];
                const int want_geo = pb.is_skinned ? 2 : 1;
                if (want_geo == 2) {
                    if (skinned_vb == VK_NULL_HANDLE || skinned_ib == VK_NULL_HANDLE) continue;
                } else {
                    if (prop_vb == VK_NULL_HANDLE || prop_ib == VK_NULL_HANDLE) continue;
                }
                const VkPipeline pipe = monitor_pass
                    ? (pb.is_skinned ? vk_monitor_skinned_translucent_pipe[mat.additive ? 1u : 0u]
                                     : vk_monitor_prop_translucent_pipe[mat.additive ? 1u : 0u])
                    : (pb.is_skinned ? (mat.additive ? vk_skinned_prop_additive_pipe : vk_skinned_prop_translucent_pipe)
                                     : (mat.additive ? vk_prop_additive_pipe : vk_prop_translucent_pipe));
                if (pipe == VK_NULL_HANDLE) continue;

                PropDrawDataGpu pd{};
                if (!build_prop_draw_data(item.entity, pb, cb, mat, camera, pd)) continue;
                const uint32_t draw_idx = alloc_prop_draw(pd);
                if (draw_idx == UINT32_MAX) break;

                if (active_geo != want_geo || pipe != active_pipe) {
                    flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                    run_count = 0u;
                    if (active_geo != want_geo) {
                        if (want_geo == 2) {
                            vkCmdBindVertexBuffers(cmd, 0, 1, &skinned_vb, &vb_offset);
                            vkCmdBindIndexBuffer(cmd, skinned_ib, 0, skinned_index_type);
                        } else {
                            vkCmdBindVertexBuffers(cmd, 0, 1, &prop_vb, &vb_offset);
                            vkCmdBindIndexBuffer(cmd, prop_ib, 0, prop_index_type);
                        }
                        active_geo = want_geo;
                    }
                    if (pipe != active_pipe) {
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                        active_pipe = pipe;
                        io_pipe_binds += 1u;
                    }
                }
                if (!static_mvp_pushed) {
                    const PropPushConstants pc{ view_proj };
                    vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
                    io_push_bytes += static_cast<uint32_t>(sizeof(pc));
                    static_mvp_pushed = true;
                }
                uint32_t cmd_idx = 0u;
                if (!push_indirect_cmd(pb.index_count, pb.first_index, draw_idx, cmd_idx, pb.vertex_offset)) break;
                if (run_count == 0u) run_start = cmd_idx;
                run_count += 1u;
            }
        }
        flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
    }

    void draw_water_list(VkCommandBuffer cmd, std::vector<entt::entity>& water_list, VkBuffer world_vb,
                         VkBuffer world_ib, const glm::mat4& view_proj, const glm::vec3& sort_ref_pos,
                         uint32_t refract_tex_bindless, uint32_t depth_1x_tex_bindless, bool has_depth_tex,
                         bool simple_water, bool no_sun_glint, bool depth_only, uint32_t& io_draw_calls,
                         uint32_t& io_pipe_binds, uint32_t& io_push_bytes, VkPipeline pipe_override = VK_NULL_HANDLE) {

        const VkPipeline active_pipe =
            (pipe_override != VK_NULL_HANDLE) ? pipe_override : (depth_only ? vk_water_depth_only_pipe : vk_water_pipe);
        if (water_list.empty() || active_pipe == VK_NULL_HANDLE || world_vb == VK_NULL_HANDLE ||
            world_ib == VK_NULL_HANDLE) {
            return;
        }
        if (!depth_only && water_list.size() > 1u) {
            std::sort(water_list.begin(), water_list.end(), [&](entt::entity a, entt::entity b) {
                auto center_of = [&](entt::entity e) -> glm::vec3 {
                    const auto& cb = render_registry.get<CullBoundsComponent>(e);
                    if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
                        link && link->state_entity != entt::null) {
                        return glm::vec3(
                            render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model *
                            glm::vec4(cb.sort_center, 1.0f));
                    }
                    return cb.sort_center;
                };
                const glm::vec3 da = center_of(a) - sort_ref_pos;
                const glm::vec3 db = center_of(b) - sort_ref_pos;
                return glm::dot(da, da) > glm::dot(db, db);
            });
        }
        const VkDeviceSize vb_offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &world_vb, &vb_offset);
        vkCmdBindIndexBuffer(cmd, world_ib, 0, water_index_type);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, active_pipe);
        io_pipe_binds += 1u;

        const VkPipelineLayout layout = rhi->shared_pipeline_layout();
        for (entt::entity e : water_list) {
            const auto& batch = render_registry.get<RenderWorldBatchComponent>(e);
            const auto& cb = render_registry.get<CullBoundsComponent>(e);
            if (batch.index_count == 0 || batch.material_index >= gpu_materials.size()) continue;
            const GpuMaterial& mat = gpu_materials[batch.material_index];

            WaterPushConstants pc{};
            pc.view_proj = view_proj;
            glm::vec3 model_pos(0.0f);
            glm::vec4 model_quat(0.0f, 0.0f, 0.0f, 1.0f);
            if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
                link && link->state_entity != entt::null) {
                const auto& st = render_registry.get<DynamicEntityStateComponent>(link->state_entity);
                model_pos = st.active_pos;
                model_quat = st.active_quat;
            }
            uint32_t env_cube_idx = mat.env_cubemap_bindless;
            uint32_t draw_flags = (mat.base_flags & k_mat_flag_has_env_map);
            if (batch.env_cubemap_bindless != rhi::k_invalid_bindless_index) {
                env_cube_idx = batch.env_cubemap_bindless;
                draw_flags |= k_mat_flag_has_env_map;
            }
            if (cb.is_3d_skybox) draw_flags |= k_mat_flag_sky3d;
            if (has_depth_tex && !cb.is_3d_skybox && !simple_water) draw_flags |= k_mat_flag_has_depth_tex;
            if (simple_water) draw_flags |= k_mat_flag_water_simple;
            if (no_sun_glint) draw_flags |= k_mat_flag_water_no_sun_glint;

            pc.model_pos = model_pos;
            pc.water_mat_index = mat.water_mat_index;
            pc.model_quat = model_quat;
            pc.cubemap_index = env_cube_idx;
            pc.refract_tex_index = refract_tex_bindless;
            pc.depth_tex_index = depth_1x_tex_bindless;
            pc.draw_flags = draw_flags;

            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);
            io_push_bytes += static_cast<uint32_t>(sizeof(pc));
            vkCmdDrawIndexed(cmd, batch.index_count, 1, batch.first_index, 0, 0);
            io_draw_calls += 1u;
        }
    }

    void ensure_lut_texture() {
        if (!rhi) return;
        const ColorGradePreset want_preset = graphics.color_grade;
        const std::string& want_path = graphics.lut_path;
        const bool has_vfs_raw = !scene_cc_raw_lut.empty();
        if (lut_cached_preset == want_preset && lut_cached_path == want_path &&
            lut_cached_has_vfs_raw == has_vfs_raw &&
            (lut_tex.is_valid() || (want_preset == ColorGradePreset::None && want_path.empty() && !has_vfs_raw))) {
            return;
        }
        if (lut_tex.is_valid()) {
            rhi->destroy_texture(lut_tex);
            lut_tex = {};
            lut_bindless = 0xFFFFFFFFu;
            lut_size = 0.0f;
        }
        lut_cached_preset = want_preset;
        lut_cached_path = want_path;
        lut_cached_has_vfs_raw = has_vfs_raw;

        std::vector<uint8_t> rgba8;
        uint32_t sz = 0u;
        if (!build_lut_strip_rgba8(want_preset, want_path, scene_cc_raw_lut, rgba8, sz) || sz < 2u) {
            return;
        }
        rhi::TextureDesc td{};
        td.width = sz * sz;
        td.height = sz;
        td.mip_levels = 1u;
        td.array_layers = 1u;
        td.format = rhi::TextureFormat::Rgba8Unorm;
        td.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
        rhi::TextureSubresourceUpload up{};
        up.mip_level = 0u;
        up.array_layer = 0u;
        up.width = td.width;
        up.height = td.height;
        up.data = std::as_bytes(std::span<const uint8_t>(rgba8));
        if (auto res = rhi->create_texture(td, std::span<const rhi::TextureSubresourceUpload>(&up, 1))) {
            const uint32_t bidx = rhi->get_bindless_index(*res);
            if (bidx != rhi::k_invalid_bindless_index) {
                lut_tex = *res;
                lut_bindless = bidx;
                lut_size = static_cast<float>(sz);
                log::info("Loaded 3D color-grading LUT ({}^3, preset={}, path='{}')", sz,
                          static_cast<uint32_t>(want_preset), want_path);
            } else {
                rhi->destroy_texture(*res);
            }
        }
    }

    void draw_sprite_list(VkCommandBuffer cmd, std::vector<entt::entity>& sprite_entities, const glm::mat4& view_proj,
                          const glm::vec3& cam_pos, const glm::vec3& cam_right, const glm::vec3& cam_up, float sim_time,
                          uint32_t& io_draw_calls, uint32_t& io_pipe_binds, uint32_t& io_push_bytes) {

        if (sprite_entities.empty()) return;
        std::sort(sprite_entities.begin(), sprite_entities.end(), [&](entt::entity a, entt::entity b) {
            const glm::vec3 da = render_registry.get<RenderSpriteComponent>(a).active_pos - cam_pos;
            const glm::vec3 db = render_registry.get<RenderSpriteComponent>(b).active_pos - cam_pos;
            return glm::dot(da, da) > glm::dot(db, db);
        });

        VkPipeline active_pipe = VK_NULL_HANDLE;
        const VkPipelineLayout layout = rhi->shared_pipeline_layout();
        for (entt::entity e : sprite_entities) {
            const auto& sp = render_registry.get<RenderSpriteComponent>(e);
            const auto& cb = render_registry.get<CullBoundsComponent>(e);
            if (!sp.active_visible || sp.material_index >= gpu_materials.size()) continue;
            const GpuMaterial& mat = gpu_materials[sp.material_index];

            const bool is_additive =
                mat.additive || sp.active_render_mode == 3 || sp.active_render_mode == 5 || sp.active_render_mode == 9;
            const VkPipeline desired = is_additive ? vk_sprite_additive_pipe : vk_sprite_alpha_pipe;
            if (desired == VK_NULL_HANDLE) continue;
            if (desired != active_pipe) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desired);
                active_pipe = desired;
                io_pipe_binds += 1u;
            }

            const float half_w = 0.5f * sp.base_width * sp.active_scale;
            const float half_h = 0.5f * sp.base_height * sp.active_scale;
            const glm::vec3 lin_color = math::srgb_to_linear(sp.active_color) * sp.hdr_color_scale;

            glm::vec3 pos = sp.active_pos;
            if (sp.drift_amplitude > 0.0f && sp.drift_speed > 0.0f) {
                pos += sp.drift_dir * (std::sin(sim_time * sp.drift_speed + sp.drift_phase) * sp.drift_amplitude);
            }
            glm::vec3 sp_right = cam_right;
            glm::vec3 sp_up = cam_up;
            if (sp.rotation_speed != 0.0f || sp.drift_phase != 0.0f) {
                const float ang = glm::radians(sp.rotation_speed * sim_time) + sp.drift_phase;
                const float ca = std::cos(ang);
                const float sa = std::sin(ang);
                sp_right = cam_right * ca + cam_up * sa;
                sp_up = -cam_right * sa + cam_up * ca;
            }

            SpritePushConstants pc{};
            pc.view_proj = view_proj;
            pc.center_and_scale = glm::vec4(pos, half_w);
            pc.cam_right_and_height = glm::vec4(sp_right, half_h);
            const uint32_t packed_flags = (is_additive ? 1u : 0u) | (cb.is_3d_skybox ? 2u : 0u);
            const uint32_t packed = (mat.base_tex_bindless & 0xFFFFu) | (packed_flags << 16u);
            float packed_as_float = 0.0f;
            std::memcpy(&packed_as_float, &packed, sizeof(float));
            pc.cam_up_and_tex_flags = glm::vec4(sp_up, packed_as_float);
            pc.tint_and_alpha = glm::vec4(lin_color, sp.active_alpha);

            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);
            io_push_bytes += static_cast<uint32_t>(sizeof(pc));
            vkCmdDraw(cmd, 6, 1, 0, 0);
            io_draw_calls += 1u;
        }
    }
};

WorldRenderer::WorldRenderer() : m_impl(std::make_unique<Impl>()) {}
WorldRenderer::~WorldRenderer() {
    shutdown();
}

VoidResult WorldRenderer::initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir,
                                     const GraphicsConfig* initial_graphics) {

    shutdown();
    m_impl->rhi = &rhi;
    if (initial_graphics != nullptr) {
        m_impl->graphics = *initial_graphics;
        if (auto r = rhi.set_texture_filter(to_rhi_texture_filter(m_impl->graphics.texture_filtering)); !r) {
            log::warn("Failed to apply initial texture filter: {}", r.error().message);
        }
    }

    // Prefer packed B10G11R11_UFLOAT_PACK32 (4 B/sample vs 8 B/sample for RGBA16F) when supported;
    // halves HDR 4x MSAA + resolve target memory (~39.6 MiB saved at 1080p).
    if (rhi.supports_format_as_hdr_color_target(rhi::TextureFormat::B10G11R11Float)) {
        m_impl->hdr_format = rhi::TextureFormat::B10G11R11Float;
    } else {
        m_impl->hdr_format = rhi::TextureFormat::Rgba16Float;
    }

    // 1. Create 1x1 white fallback texture (linear RGBA8)
    {
        const std::array<uint8_t, 4> white_px = { 255, 255, 255, 255 };
        rhi::TextureDesc td{};
        td.width = 1;
        td.height = 1;
        td.mip_levels = 1;
        td.format = rhi::TextureFormat::Rgba8Unorm;
        td.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
        td.register_bindless = true;

        rhi::TextureSubresourceUpload up{};
        up.width = 1;
        up.height = 1;
        up.data = std::as_bytes(std::span<const uint8_t>(white_px));

        auto tex_res = rhi.create_texture(td, std::span<const rhi::TextureSubresourceUpload>(&up, 1));
        if (!tex_res) {
            shutdown();
            return std::unexpected(tex_res.error());
        }
        m_impl->white_fallback_tex = *tex_res;
        m_impl->white_fallback_bindless = rhi.get_bindless_index(*tex_res);
        if (m_impl->white_fallback_bindless == rhi::k_invalid_bindless_index) {
            shutdown();
            return make_error(ErrorCode::RhiError, "Fallback white texture missing bindless slot");
        }
        m_impl->lightmap_bindless = m_impl->white_fallback_bindless;
        m_impl->sky_face_bindless.fill(m_impl->white_fallback_bindless);
    }

    // 1b. Persistent 1-entry dummy prop light storage buffer so Set 0 binding 2 is never dangling.
    {
        const PropLightingEntryGpu dummy{};
        rhi::BufferDesc d_desc{};
        d_desc.size_bytes = sizeof(PropLightingEntryGpu);
        d_desc.usage = rhi::k_buffer_usage_storage;
        d_desc.host_visible = false;
        auto d_res = rhi.create_buffer(d_desc, std::as_bytes(std::span<const PropLightingEntryGpu>(&dummy, 1)));
        if (!d_res) {
            shutdown();
            return std::unexpected(d_res.error());
        }
        m_impl->dummy_prop_light_buffer = *d_res;
        rhi.bind_global_storage_buffer(m_impl->dummy_prop_light_buffer);

        CubemapProbeGpu dummy_probe{};
        const uint32_t invalid_tex = 0xFFFFFFFFu;
        std::memcpy(&dummy_probe.origin_and_tex_idx.w, &invalid_tex, sizeof(uint32_t));
        rhi::BufferDesc cp_desc{};
        cp_desc.size_bytes = sizeof(CubemapProbeGpu);
        cp_desc.usage = rhi::k_buffer_usage_storage;
        cp_desc.host_visible = false;
        auto cp_res = rhi.create_buffer(cp_desc, std::as_bytes(std::span<const CubemapProbeGpu>(&dummy_probe, 1)));
        if (!cp_res) {
            shutdown();
            return std::unexpected(cp_res.error());
        }
        m_impl->dummy_cubemap_probes_buffer = *cp_res;
        rhi.bind_global_cubemap_probes_buffer(m_impl->dummy_cubemap_probes_buffer);

        const WaterMaterialGpu dummy_water{};
        rhi::BufferDesc w_desc{};
        w_desc.size_bytes = sizeof(WaterMaterialGpu);
        w_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        w_desc.host_visible = false;
        auto w_res = rhi.create_buffer(w_desc, std::as_bytes(std::span<const WaterMaterialGpu>(&dummy_water, 1)));
        if (!w_res) {
            shutdown();
            return std::unexpected(w_res.error());
        }
        m_impl->dummy_water_mat_buffer = *w_res;
        rhi.bind_global_water_materials_buffer(m_impl->dummy_water_mat_buffer);
    }

    // 1c. Persistent global FrameGlobals uniform buffer (Set 0 binding 4) & auto-exposure SSBO (binding 5)
    {
        const FrameGlobalsGpu init_globals{};
        rhi::BufferDesc fg_desc{};
        fg_desc.size_bytes = sizeof(FrameGlobalsGpu);
        fg_desc.usage = rhi::k_buffer_usage_uniform | rhi::k_buffer_usage_transfer_dst;
        fg_desc.host_visible = false;
        auto fg_res = rhi.create_buffer(fg_desc, std::as_bytes(std::span<const FrameGlobalsGpu>(&init_globals, 1)));
        if (!fg_res) {
            shutdown();
            return std::unexpected(fg_res.error());
        }
        m_impl->frame_globals_buffer = *fg_res;
        rhi.bind_global_uniform_buffer(m_impl->frame_globals_buffer);

        const float init_exp[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        rhi::BufferDesc exp_desc{};
        exp_desc.size_bytes = sizeof(init_exp);
        exp_desc.usage = rhi::k_buffer_usage_storage;
        exp_desc.host_visible = false;
        auto exp_res = rhi.create_buffer(exp_desc, std::as_bytes(std::span<const float>(init_exp)));
        if (!exp_res) {
            shutdown();
            return std::unexpected(exp_res.error());
        }
        m_impl->exposure_buffer = *exp_res;
        rhi.bind_global_exposure_buffer(m_impl->exposure_buffer);
        m_impl->exposure_needs_reset = true;
    }

    // 1d. Persistent clustered forward buffers (Set 0 bindings 8..11)
    {
        rhi::BufferDesc l_desc{};
        l_desc.size_bytes = static_cast<uint64_t>(k_max_gpu_lights) * sizeof(GpuLightDataGpu);
        l_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        l_desc.host_visible = false;
        auto l_res = rhi.create_buffer(l_desc);
        if (!l_res) {
            shutdown();
            return std::unexpected(l_res.error());
        }
        m_impl->lights_buffer = *l_res;
        rhi.bind_global_lights_buffer(m_impl->lights_buffer);

        rhi::BufferDesc a_desc{};
        a_desc.size_bytes = static_cast<uint64_t>(k_cluster_count) * sizeof(ClusterAabbGpu);
        a_desc.usage = rhi::k_buffer_usage_storage;
        a_desc.host_visible = false;
        auto a_res = rhi.create_buffer(a_desc);
        if (!a_res) {
            shutdown();
            return std::unexpected(a_res.error());
        }
        m_impl->cluster_aabb_buffer = *a_res;

        rhi::BufferDesc g_desc{};
        g_desc.size_bytes = static_cast<uint64_t>(k_cluster_count) * sizeof(ClusterGridEntryGpu);
        g_desc.usage = rhi::k_buffer_usage_storage;
        g_desc.host_visible = false;
        auto g_res = rhi.create_buffer(g_desc);
        if (!g_res) {
            shutdown();
            return std::unexpected(g_res.error());
        }
        m_impl->cluster_grid_buffer = *g_res;

        rhi::BufferDesc i_desc{};
        // Keep a disjoint tail for the monitor camera's frustum-filtered light list.
        i_desc.size_bytes = static_cast<uint64_t>(k_cluster_index_pool_capacity + k_max_gpu_lights) * sizeof(uint32_t);
        i_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        i_desc.host_visible = false;
        auto i_res = rhi.create_buffer(i_desc);
        if (!i_res) {
            shutdown();
            return std::unexpected(i_res.error());
        }
        m_impl->cluster_indices_buffer = *i_res;

        rhi.bind_global_cluster_buffers(m_impl->cluster_aabb_buffer, m_impl->cluster_grid_buffer,
                                        m_impl->cluster_indices_buffer);
        m_impl->cluster_aabbs_dirty = true;
        m_impl->cluster_buffers_initialized = false;
        m_impl->scratch_gpu_lights.reserve(k_max_gpu_lights);
        m_impl->scratch_dir_lights.reserve(k_max_directional_lights);

        // 1d-2. Persistent shadow slot SSBO (Set 0 binding 15)
        rhi::BufferDesc sh_desc{};
        sh_desc.size_bytes = static_cast<uint64_t>(k_max_shadow_slots) * sizeof(ShadowSlotDataGpu);
        sh_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        sh_desc.host_visible = false;
        std::vector<ShadowSlotDataGpu> init_slots(k_max_shadow_slots);
        auto sh_res = rhi.create_buffer(sh_desc, std::as_bytes(std::span<const ShadowSlotDataGpu>(init_slots)));
        if (!sh_res) {
            shutdown();
            return std::unexpected(sh_res.error());
        }
        m_impl->shadow_slots_buffer = *sh_res;
        m_impl->scratch_shadow_slots.reserve(k_max_shadow_slots);
        rhi.bind_global_shadow_resources(m_impl->shadow_slots_buffer, {});
    }

    // 1e. Persistent 3-slot mapped GPU skinning bone matrices buffer (Set 0 binding 12)
    //     and per-draw SSBO + indirect command ring buffers (Set 0 bindings 13..14).
    {
        std::vector<scene::SkinMatrix3x4> init_bones(static_cast<size_t>(k_max_bone_matrices) * k_draw_ring_slots);
        rhi::BufferDesc b_desc{};
        b_desc.size_bytes = static_cast<uint64_t>(init_bones.size()) * sizeof(scene::SkinMatrix3x4);
        b_desc.usage = rhi::k_buffer_usage_storage;
        b_desc.host_visible = true;
        auto b_res = rhi.create_buffer(b_desc, std::as_bytes(std::span<const scene::SkinMatrix3x4>(init_bones)));
        if (!b_res) {
            shutdown();
            return std::unexpected(b_res.error());
        }
        m_impl->bone_matrices_buffer = *b_res;
        m_impl->bone_matrices_mapped =
            static_cast<scene::SkinMatrix3x4*>(rhi.get_buffer_mapped_ptr(m_impl->bone_matrices_buffer));
        m_impl->bone_matrices_initialized = true;
        rhi.bind_global_bone_matrices_buffer(m_impl->bone_matrices_buffer);

        rhi::BufferDesc wd_desc{};
        wd_desc.size_bytes =
            static_cast<uint64_t>(k_max_world_draws_per_frame) * k_draw_ring_slots * sizeof(WorldDrawDataGpu);
        wd_desc.usage = rhi::k_buffer_usage_storage;
        wd_desc.host_visible = true;
        auto wd_res = rhi.create_buffer(wd_desc);
        if (!wd_res) {
            shutdown();
            return std::unexpected(wd_res.error());
        }
        m_impl->world_draws_buffer = *wd_res;
        m_impl->world_draws_mapped =
            static_cast<WorldDrawDataGpu*>(rhi.get_buffer_mapped_ptr(m_impl->world_draws_buffer));

        rhi::BufferDesc pd_desc{};
        pd_desc.size_bytes =
            static_cast<uint64_t>(k_max_prop_draws_per_frame) * k_draw_ring_slots * sizeof(PropDrawDataGpu);
        pd_desc.usage = rhi::k_buffer_usage_storage;
        pd_desc.host_visible = true;
        auto pd_res = rhi.create_buffer(pd_desc);
        if (!pd_res) {
            shutdown();
            return std::unexpected(pd_res.error());
        }
        m_impl->prop_draws_buffer = *pd_res;
        m_impl->prop_draws_mapped = static_cast<PropDrawDataGpu*>(rhi.get_buffer_mapped_ptr(m_impl->prop_draws_buffer));

        rhi::BufferDesc ic_desc{};
        ic_desc.size_bytes = static_cast<uint64_t>(k_max_indirect_cmds_per_frame) * k_draw_ring_slots *
                             sizeof(VkDrawIndexedIndirectCommand);
        ic_desc.usage = rhi::k_buffer_usage_indirect;
        ic_desc.host_visible = true;
        auto ic_res = rhi.create_buffer(ic_desc);
        if (!ic_res) {
            shutdown();
            return std::unexpected(ic_res.error());
        }
        m_impl->indirect_cmds_buffer = *ic_res;
        m_impl->indirect_cmds_mapped =
            static_cast<VkDrawIndexedIndirectCommand*>(rhi.get_buffer_mapped_ptr(m_impl->indirect_cmds_buffer));
        m_impl->vk_indirect_cmds_buf = rhi.get_vk_buffer(m_impl->indirect_cmds_buffer);
        m_impl->use_mdi = rhi.supports_multi_draw_indirect();
        rhi.bind_global_draw_data_buffers(m_impl->world_draws_buffer, m_impl->prop_draws_buffer);
        log::info("Draw ring buffers initialized (MDI={})", m_impl->use_mdi ? "enabled" : "fallback");
    }

    // 2. Load compiled SPIR-V shaders
    auto world_vs = rhi::vk::load_spirv_file(shader_dir / "world_vs.spv");
    auto world_ps = rhi::vk::load_spirv_file(shader_dir / "world_ps.spv");
    auto world_baked_ps = rhi::vk::load_spirv_file(shader_dir / "world_baked_ps.spv");
    auto world_local_ps = rhi::vk::load_spirv_file(shader_dir / "world_local_ps.spv");
    auto world_terrain_ps = rhi::vk::load_spirv_file(shader_dir / "world_terrain_ps.spv");
    auto world_local_terrain_ps = rhi::vk::load_spirv_file(shader_dir / "world_local_terrain_ps.spv");
    auto world_simple_ps = rhi::vk::load_spirv_file(shader_dir / "world_simple_ps.spv");
    auto world_simple_baked_ps = rhi::vk::load_spirv_file(shader_dir / "world_simple_baked_ps.spv");
    auto world_simple_local_ps = rhi::vk::load_spirv_file(shader_dir / "world_simple_local_ps.spv");
    auto world_alphatest_ps = rhi::vk::load_spirv_file(shader_dir / "world_alphatest_ps.spv");
    auto prop_vs = rhi::vk::load_spirv_file(shader_dir / "prop_vs.spv");
    auto prop_skinned_vs = rhi::vk::load_spirv_file(shader_dir / "prop_skinned_vs.spv");
    auto prop_ps = rhi::vk::load_spirv_file(shader_dir / "prop_ps.spv");
    auto prop_simple_ps = rhi::vk::load_spirv_file(shader_dir / "prop_simple_ps.spv");
    auto prop_simple_alphatest_ps = rhi::vk::load_spirv_file(shader_dir / "prop_simple_alphatest_ps.spv");
    auto prop_coverage_ps = rhi::vk::load_spirv_file(shader_dir / "prop_coverage_ps.spv");
    auto prop_simple_coverage_ps = rhi::vk::load_spirv_file(shader_dir / "prop_simple_coverage_ps.spv");
    auto prop_baked_coverage_ps = rhi::vk::load_spirv_file(shader_dir / "prop_baked_coverage_ps.spv");
    auto prop_alphatest_ps = rhi::vk::load_spirv_file(shader_dir / "prop_alphatest_ps.spv");
    auto teeth_ps = rhi::vk::load_spirv_file(shader_dir / "teeth_ps.spv");
    auto eyes_ps = rhi::vk::load_spirv_file(shader_dir / "eyes_ps.spv");
    auto eye_refract_ps = rhi::vk::load_spirv_file(shader_dir / "eyerefract_ps.spv");
    auto sky_vs = rhi::vk::load_spirv_file(shader_dir / "skybox_vs.spv");
    auto sky_ps = rhi::vk::load_spirv_file(shader_dir / "skybox_ps.spv");
    auto water_vs = rhi::vk::load_spirv_file(shader_dir / "water_vs.spv");
    auto water_ps = rhi::vk::load_spirv_file(shader_dir / "water_ps.spv");
    auto water_1x_ps = rhi::vk::load_spirv_file(shader_dir / "water_1x_ps.spv");
    auto sprite_vs = rhi::vk::load_spirv_file(shader_dir / "sprite_vs.spv");
    auto sprite_ps = rhi::vk::load_spirv_file(shader_dir / "sprite_ps.spv");
    auto exp_cs = rhi::vk::load_spirv_file(shader_dir / "exposure_cs.spv");
    auto cluster_build_cs = rhi::vk::load_spirv_file(shader_dir / "cluster_build_cs.spv");
    auto cluster_cull_cs = rhi::vk::load_spirv_file(shader_dir / "cluster_cull_cs.spv");
    auto tone_vs = rhi::vk::load_spirv_file(shader_dir / "tonemap_vs.spv");
    auto tone_ps = rhi::vk::load_spirv_file(shader_dir / "tonemap_ps.spv");
    auto tone_1x_ps = rhi::vk::load_spirv_file(shader_dir / "tonemap_1x_ps.spv");
    auto post_aa_ps = rhi::vk::load_spirv_file(shader_dir / "post_aa_ps.spv");
    auto bloom_prefilter_ps = rhi::vk::load_spirv_file(shader_dir / "bloom_prefilter_ps.spv");
    auto bloom_downsample_ps = rhi::vk::load_spirv_file(shader_dir / "bloom_downsample_ps.spv");
    auto bloom_upsample_ps = rhi::vk::load_spirv_file(shader_dir / "bloom_upsample_ps.spv");
    auto bloom_spd_cs = rhi::vk::load_spirv_file(shader_dir / "bloom_spd_cs.spv");
    if (!bloom_spd_cs) {
        log::warn("Optional bloom_spd_cs.spv unavailable ({}); falling back to multi-pass compute bloom",
                  bloom_spd_cs.error().message);
    }
    auto bloom_prefilter_cs = rhi::vk::load_spirv_file(shader_dir / "bloom_prefilter_cs.spv");
    auto bloom_downsample_cs = rhi::vk::load_spirv_file(shader_dir / "bloom_downsample_cs.spv");
    auto bloom_upsample_cs = rhi::vk::load_spirv_file(shader_dir / "bloom_upsample_cs.spv");
    auto shadow_world_vs = rhi::vk::load_spirv_file(shader_dir / "shadow_world_vs.spv");
    auto shadow_prop_vs = rhi::vk::load_spirv_file(shader_dir / "shadow_prop_vs.spv");
    auto shadow_prop_skinned_vs = rhi::vk::load_spirv_file(shader_dir / "shadow_prop_skinned_vs.spv");
    auto shadow_at_world_ps = rhi::vk::load_spirv_file(shader_dir / "shadow_alphatest_world_ps.spv");
    auto shadow_at_prop_ps = rhi::vk::load_spirv_file(shader_dir / "shadow_alphatest_prop_ps.spv");
    auto froxel_inject_cs = rhi::vk::load_spirv_file(shader_dir / "froxel_inject_cs.spv");
    auto froxel_integrate_cs = rhi::vk::load_spirv_file(shader_dir / "froxel_integrate_cs.spv");
    auto godray_screen_ps = rhi::vk::load_spirv_file(shader_dir / "godray_screen_ps.spv");
    auto godray_screen_1x_ps = rhi::vk::load_spirv_file(shader_dir / "godray_screen_1x_ps.spv");
    auto vol_composite_ps = rhi::vk::load_spirv_file(shader_dir / "volumetric_composite_ps.spv");
    auto vol_composite_1x_ps = rhi::vk::load_spirv_file(shader_dir / "volumetric_composite_1x_ps.spv");
    auto depth_froxel_max_cs = rhi::vk::load_spirv_file(shader_dir / "depth_froxel_max_cs.spv");
    auto depth_froxel_max_1x_cs = rhi::vk::load_spirv_file(shader_dir / "depth_froxel_max_1x_cs.spv");

    if (!world_vs || !world_ps || !world_baked_ps || !world_local_ps || !world_terrain_ps || !world_local_terrain_ps ||
        !world_simple_ps || !world_simple_baked_ps || !world_simple_local_ps || !world_alphatest_ps || !prop_vs ||
        !prop_skinned_vs || !prop_ps || !prop_simple_ps || !prop_simple_alphatest_ps || !prop_coverage_ps ||
        !prop_simple_coverage_ps || !prop_baked_coverage_ps || !prop_alphatest_ps || !teeth_ps || !eyes_ps ||
        !eye_refract_ps || !sky_vs || !sky_ps || !water_vs || !water_ps || !water_1x_ps || !sprite_vs || !sprite_ps ||
        !exp_cs || !cluster_build_cs || !cluster_cull_cs || !tone_vs || !tone_ps || !tone_1x_ps || !post_aa_ps ||
        !bloom_prefilter_ps || !bloom_downsample_ps || !bloom_upsample_ps || !bloom_prefilter_cs ||
        !bloom_downsample_cs || !bloom_upsample_cs || !shadow_world_vs || !shadow_prop_vs || !shadow_prop_skinned_vs ||
        !shadow_at_world_ps || !shadow_at_prop_ps || !froxel_inject_cs || !froxel_integrate_cs || !godray_screen_ps ||
        !vol_composite_ps || !godray_screen_1x_ps || !vol_composite_1x_ps || !depth_froxel_max_cs ||
        !depth_froxel_max_1x_cs) {
        shutdown();
        return make_error(ErrorCode::IoError, "Missing compiled SPIR-V shaders in '{}'", shader_dir.string());
    }

    m_impl->world_vs_spv = std::move(*world_vs);
    m_impl->world_ps_spv = std::move(*world_ps);
    m_impl->world_baked_ps_spv = std::move(*world_baked_ps);
    m_impl->world_local_ps_spv = std::move(*world_local_ps);
    m_impl->world_terrain_ps_spv = std::move(*world_terrain_ps);
    m_impl->world_local_terrain_ps_spv = std::move(*world_local_terrain_ps);
    m_impl->world_simple_ps_spv = std::move(*world_simple_ps);
    m_impl->world_simple_baked_ps_spv = std::move(*world_simple_baked_ps);
    m_impl->world_simple_local_ps_spv = std::move(*world_simple_local_ps);
    m_impl->world_alphatest_ps_spv = std::move(*world_alphatest_ps);
    m_impl->prop_vs_spv = std::move(*prop_vs);
    m_impl->prop_skinned_vs_spv = std::move(*prop_skinned_vs);
    m_impl->prop_ps_spv = std::move(*prop_ps);
    m_impl->prop_simple_ps_spv = std::move(*prop_simple_ps);
    m_impl->prop_simple_alphatest_ps_spv = std::move(*prop_simple_alphatest_ps);
    m_impl->prop_coverage_ps_spv = std::move(*prop_coverage_ps);
    m_impl->prop_simple_coverage_ps_spv = std::move(*prop_simple_coverage_ps);
    m_impl->prop_baked_coverage_ps_spv = std::move(*prop_baked_coverage_ps);
    m_impl->prop_alphatest_ps_spv = std::move(*prop_alphatest_ps);
    m_impl->teeth_ps_spv = std::move(*teeth_ps);
    m_impl->eyes_ps_spv = std::move(*eyes_ps);
    m_impl->eye_refract_ps_spv = std::move(*eye_refract_ps);
    m_impl->sky_vs_spv = std::move(*sky_vs);
    m_impl->sky_ps_spv = std::move(*sky_ps);
    m_impl->water_vs_spv = std::move(*water_vs);
    m_impl->water_ps_spv = std::move(*water_ps);
    m_impl->water_1x_ps_spv = std::move(*water_1x_ps);
    m_impl->sprite_vs_spv = std::move(*sprite_vs);
    m_impl->sprite_ps_spv = std::move(*sprite_ps);
    m_impl->shadow_world_vs_spv = std::move(*shadow_world_vs);
    m_impl->shadow_prop_vs_spv = std::move(*shadow_prop_vs);
    m_impl->shadow_prop_skinned_vs_spv = std::move(*shadow_prop_skinned_vs);
    m_impl->shadow_at_world_ps_spv = std::move(*shadow_at_world_ps);
    m_impl->shadow_at_prop_ps_spv = std::move(*shadow_at_prop_ps);

    m_impl->rt_shader_dir = shader_dir;
    if (rhi.supports_ray_tracing()) {
        if (auto rt_init = m_impl->rt_scene.initialize(rhi, shader_dir); !rt_init) {
            shutdown();
            return rt_init;
        }
        auto load_rt_spv = [&](const char* name, std::vector<std::byte>& dst) -> VoidResult {
            auto r = rhi::vk::load_spirv_file(shader_dir / name);
            if (!r) return std::unexpected(r.error());
            dst = std::move(*r);
            return {};
        };
        if (auto r = load_rt_spv("rt_prepass_world_vs.spv", m_impl->rt_prepass_world_vs_spv); !r) { shutdown(); return r; }
        if (auto r = load_rt_spv("rt_prepass_world_ps.spv", m_impl->rt_prepass_world_ps_spv); !r) { shutdown(); return r; }
        if (auto r = load_rt_spv("rt_prepass_prop_vs.spv", m_impl->rt_prepass_prop_vs_spv); !r) { shutdown(); return r; }
        if (auto r = load_rt_spv("rt_prepass_prop_skinned_vs.spv", m_impl->rt_prepass_prop_skinned_vs_spv); !r) { shutdown(); return r; }
        if (auto r = load_rt_spv("rt_prepass_prop_ps.spv", m_impl->rt_prepass_prop_ps_spv); !r) { shutdown(); return r; }
        if (auto r = load_rt_spv("rt_water_prepass_ps.spv", m_impl->rt_water_prepass_ps_spv); !r) { shutdown(); return r; }
    }

    // 3. Build MSAA-dependent graphics pipelines (world, prop, skinned prop, skybox, water, sprites)
    const rhi::SampleCount initial_samples =
        rhi.clamp_supported_msaa(to_rhi_sample_count(m_impl->graphics.anti_aliasing), m_impl->hdr_format);
    if (auto r = m_impl->rebuild_msaa_pipelines(initial_samples); !r) {
        shutdown();
        return r;
    }

    const std::vector<rhi::VertexBindingDesc> world_bindings = { { 0, static_cast<uint32_t>(sizeof(GpuWorldVertex)) } };
    const std::vector<rhi::VertexAttributeDesc> world_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, base_uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, lightmap_uv)), rhi::VertexFormat::Unorm16x2 },
        { 4, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, blend_alpha)), rhi::VertexFormat::Unorm16x1 },
        { 5, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, bump_lm_stride_u)), rhi::VertexFormat::Float16x1 },
    };
    const std::vector<rhi::VertexBindingDesc> prop_bindings = { { 0, static_cast<uint32_t>(sizeof(GpuPropVertex)) } };
    const std::vector<rhi::VertexAttributeDesc> prop_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, rgb9e5_color)), rhi::VertexFormat::Uint1 },
    };
    const std::vector<rhi::VertexBindingDesc> skinned_prop_bindings = { { 0, static_cast<uint32_t>(
                                                                                 sizeof(GpuSkinnedVertex)) } };
    const std::vector<rhi::VertexAttributeDesc> skinned_prop_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_weights)), rhi::VertexFormat::Unorm8x4 },
        { 4, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_indices)), rhi::VertexFormat::Uint8x4 },
    };

    auto assign_pipe = [&](rhi::PipelineHandle& dst, VkPipeline& raw_dst,
                           Result<rhi::PipelineHandle> res) -> VoidResult {
        if (!res) return std::unexpected(res.error());
        dst = *res;
        raw_dst = rhi.get_vk_pipeline(*res);
        return {};
    };

    // 4d. Auto-exposure compute pipeline (144 threads x 4 taps) & clustered forward compute pipelines
    {
        rhi::ComputePipelineDesc cd{};
        cd.compute_spirv = *exp_cs;
        if (auto r = assign_pipe(m_impl->exposure_pipe, m_impl->vk_exposure_pipe, rhi.create_compute_pipeline(cd));
            !r) {
            shutdown();
            return r;
        }

        rhi::ComputePipelineDesc cb_desc{};
        cb_desc.compute_spirv = *cluster_build_cs;
        if (auto r = assign_pipe(m_impl->cluster_build_pipe, m_impl->vk_cluster_build_pipe,
                                 rhi.create_compute_pipeline(cb_desc));
            !r) {
            shutdown();
            return r;
        }

        rhi::ComputePipelineDesc cc_desc{};
        cc_desc.compute_spirv = *cluster_cull_cs;
        if (auto r = assign_pipe(m_impl->cluster_cull_pipe, m_impl->vk_cluster_cull_pipe,
                                 rhi.create_compute_pipeline(cc_desc));
            !r) {
            shutdown();
            return r;
        }
    }

    // Camera feeds use their own single-sample pipelines and do not share the mirrored winding of water reflections.
    {
        auto world_monitor_ps = rhi::vk::load_spirv_file(shader_dir / "world_monitor_ps.spv");
        auto prop_monitor_ps = rhi::vk::load_spirv_file(shader_dir / "prop_monitor_ps.spv");
        auto teeth_monitor_ps = rhi::vk::load_spirv_file(shader_dir / "teeth_monitor_ps.spv");
        auto eyes_monitor_ps = rhi::vk::load_spirv_file(shader_dir / "eyes_monitor_ps.spv");
        auto eyerefract_monitor_ps = rhi::vk::load_spirv_file(shader_dir / "eyerefract_monitor_ps.spv");
        if (!world_monitor_ps || !prop_monitor_ps || !teeth_monitor_ps || !eyes_monitor_ps || !eyerefract_monitor_ps) {
            shutdown();
            return make_error(ErrorCode::IoError, "Missing compiled monitor SPIR-V shaders in '{}'",
                              shader_dir.string());
        }
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = m_impl->world_vs_spv;
        d.fragment_spirv = *world_monitor_ps;
        d.vertex_bindings = world_bindings;
        d.vertex_attributes = world_attrs;
        d.color_format = m_impl->hdr_format;
        d.depth_format = rhi::TextureFormat::D32Float;
        d.samples = rhi::SampleCount::Count1;
        d.cull_mode = rhi::CullMode::None;
        d.depth_test_enable = true;
        d.depth_write_enable = true;
        d.depth_compare = rhi::DepthCompare::LessEqual;
        if (auto r =
                assign_pipe(m_impl->monitor_world_pipe, m_impl->vk_monitor_world_pipe, rhi.create_graphics_pipeline(d));
            !r) {
            shutdown();
            return r;
        }
        d.vertex_spirv = m_impl->prop_vs_spv;
        d.fragment_spirv = *prop_monitor_ps;
        d.vertex_bindings = prop_bindings;
        d.vertex_attributes = prop_attrs;
        if (auto r =
                assign_pipe(m_impl->monitor_prop_pipe, m_impl->vk_monitor_prop_pipe, rhi.create_graphics_pipeline(d));
            !r) {
            shutdown();
            return r;
        }
        d.vertex_spirv = m_impl->prop_skinned_vs_spv;
        d.vertex_bindings = skinned_prop_bindings;
        d.vertex_attributes = skinned_prop_attrs;
        if (auto r = assign_pipe(m_impl->monitor_skinned_prop_pipe, m_impl->vk_monitor_skinned_prop_pipe,
                                 rhi.create_graphics_pipeline(d));
            !r) {
            shutdown();
            return r;
        }
        const std::array special_shaders{ &*teeth_monitor_ps, &*eyes_monitor_ps, &*eyerefract_monitor_ps };
        for (size_t i = 0; i < special_shaders.size(); ++i) {
            d.fragment_spirv = *special_shaders[i];
            for (size_t skinned = 0; skinned < 2; ++skinned) {
                d.vertex_spirv = skinned ? m_impl->prop_skinned_vs_spv : m_impl->prop_vs_spv;
                d.vertex_bindings = skinned ? skinned_prop_bindings : prop_bindings;
                d.vertex_attributes = skinned ? skinned_prop_attrs : prop_attrs;
                if (auto r =
                        assign_pipe(m_impl->monitor_special_prop_pipe[i][skinned],
                                    m_impl->vk_monitor_special_prop_pipe[i][skinned], rhi.create_graphics_pipeline(d));
                    !r) {
                    shutdown();
                    return r;
                }
            }
        }
        d.depth_write_enable = false;
        for (size_t i = 0; i < 2; ++i) {
            d.blend_mode = i == 0 ? rhi::BlendMode::AlphaBlend : rhi::BlendMode::Additive;
            d.vertex_spirv = m_impl->world_vs_spv;
            d.fragment_spirv = *world_monitor_ps;
            d.vertex_bindings = world_bindings;
            d.vertex_attributes = world_attrs;
            if (auto r = assign_pipe(m_impl->monitor_world_translucent_pipe[i],
                                     m_impl->vk_monitor_world_translucent_pipe[i], rhi.create_graphics_pipeline(d));
                !r) {
                shutdown();
                return r;
            }
            d.vertex_spirv = m_impl->prop_vs_spv;
            d.fragment_spirv = *prop_monitor_ps;
            d.vertex_bindings = prop_bindings;
            d.vertex_attributes = prop_attrs;
            if (auto r = assign_pipe(m_impl->monitor_prop_translucent_pipe[i],
                                     m_impl->vk_monitor_prop_translucent_pipe[i], rhi.create_graphics_pipeline(d));
                !r) {
                shutdown();
                return r;
            }
            d.vertex_spirv = m_impl->prop_skinned_vs_spv;
            d.vertex_bindings = skinned_prop_bindings;
            d.vertex_attributes = skinned_prop_attrs;
            if (auto r = assign_pipe(m_impl->monitor_skinned_translucent_pipe[i],
                                     m_impl->vk_monitor_skinned_translucent_pipe[i], rhi.create_graphics_pipeline(d));
                !r) {
                shutdown();
                return r;
            }
        }
    }

    // 4e. 1x planar reflection pipelines (full- or half-res per water_reflection_quality; dedicated SLW_PLANAR_CLIP shaders with discard;
    // main world_ps/prop_ps stay discard-free to preserve hardware Early-Z/HiZ on 4x MSAA passes).
    // CullMode::Back + frontFaceCCW = false matches handedness flip from make_reflect_z_matrix.
    if (rhi.supports_demote_to_helper_invocation()) {
        auto world_refl_ps = rhi::vk::load_spirv_file(shader_dir / "world_refl_ps.spv");
        auto prop_refl_ps = rhi::vk::load_spirv_file(shader_dir / "prop_refl_ps.spv");
        auto teeth_refl_ps = rhi::vk::load_spirv_file(shader_dir / "teeth_refl_ps.spv");
        auto eyes_refl_ps = rhi::vk::load_spirv_file(shader_dir / "eyes_refl_ps.spv");
        auto eye_refract_refl_ps = rhi::vk::load_spirv_file(shader_dir / "eyerefract_refl_ps.spv");
        if (!world_refl_ps || !prop_refl_ps || !teeth_refl_ps || !eyes_refl_ps || !eye_refract_refl_ps) {
            shutdown();
            return make_error(ErrorCode::IoError, "Missing compiled reflection SPIR-V shaders in '{}'",
                              shader_dir.string());
        }
        auto make_refl_world_pipe = [&](rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = m_impl->world_vs_spv;
            d.fragment_spirv = *world_refl_ps;
            d.vertex_bindings = world_bindings;
            d.vertex_attributes = world_attrs;
            d.color_format = m_impl->hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cull_mode = cull;
            d.front_face_ccw = false;
            d.depth_test_enable = true;
            d.depth_write_enable = true;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            d.alpha_to_coverage = false;
            return rhi.create_graphics_pipeline(d);
        };
        auto make_refl_prop_pipe = [&](rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = m_impl->prop_vs_spv;
            d.fragment_spirv = *prop_refl_ps;
            d.vertex_bindings = prop_bindings;
            d.vertex_attributes = prop_attrs;
            d.color_format = m_impl->hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cull_mode = cull;
            d.front_face_ccw = false;
            d.depth_test_enable = true;
            d.depth_write_enable = true;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            d.alpha_to_coverage = false;
            return rhi.create_graphics_pipeline(d);
        };
        auto make_refl_skinned_prop_pipe = [&](rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = m_impl->prop_skinned_vs_spv;
            d.fragment_spirv = *prop_refl_ps;
            d.vertex_bindings = skinned_prop_bindings;
            d.vertex_attributes = skinned_prop_attrs;
            d.color_format = m_impl->hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cull_mode = cull;
            d.front_face_ccw = false;
            d.depth_test_enable = true;
            d.depth_write_enable = true;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            d.alpha_to_coverage = false;
            return rhi.create_graphics_pipeline(d);
        };
        if (auto r = assign_pipe(m_impl->refl_world_cull_back_pipe, m_impl->vk_refl_world_cull_back_pipe,
                                 make_refl_world_pipe(rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_world_no_cull_pipe, m_impl->vk_refl_world_no_cull_pipe,
                                 make_refl_world_pipe(rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_prop_cull_back_pipe, m_impl->vk_refl_prop_cull_back_pipe,
                                 make_refl_prop_pipe(rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_prop_no_cull_pipe, m_impl->vk_refl_prop_no_cull_pipe,
                                 make_refl_prop_pipe(rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_skinned_prop_cull_back_pipe, m_impl->vk_refl_skinned_prop_cull_back_pipe,
                                 make_refl_skinned_prop_pipe(rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_skinned_prop_no_cull_pipe, m_impl->vk_refl_skinned_prop_no_cull_pipe,
                                 make_refl_skinned_prop_pipe(rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }

        auto make_refl_special_prop_pipe = [&](const std::vector<std::byte>& frag_spv, bool skinned,
                                               rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = skinned ? m_impl->prop_skinned_vs_spv : m_impl->prop_vs_spv;
            d.fragment_spirv = frag_spv;
            d.vertex_bindings = skinned ? skinned_prop_bindings : prop_bindings;
            d.vertex_attributes = skinned ? skinned_prop_attrs : prop_attrs;
            d.color_format = m_impl->hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cull_mode = cull;
            d.front_face_ccw = false;
            d.depth_test_enable = true;
            d.depth_write_enable = true;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            d.alpha_to_coverage = false;
            return rhi.create_graphics_pipeline(d);
        };
        if (auto r = assign_pipe(m_impl->refl_teeth_pipe, m_impl->vk_refl_teeth_pipe,
                                 make_refl_special_prop_pipe(*teeth_refl_ps, false, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_teeth_no_cull_pipe, m_impl->vk_refl_teeth_no_cull_pipe,
                                 make_refl_special_prop_pipe(*teeth_refl_ps, false, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_teeth_skinned_pipe, m_impl->vk_refl_teeth_skinned_pipe,
                                 make_refl_special_prop_pipe(*teeth_refl_ps, true, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_teeth_skinned_no_cull_pipe, m_impl->vk_refl_teeth_skinned_no_cull_pipe,
                                 make_refl_special_prop_pipe(*teeth_refl_ps, true, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eyes_pipe, m_impl->vk_refl_eyes_pipe,
                                 make_refl_special_prop_pipe(*eyes_refl_ps, false, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eyes_no_cull_pipe, m_impl->vk_refl_eyes_no_cull_pipe,
                                 make_refl_special_prop_pipe(*eyes_refl_ps, false, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eyes_skinned_pipe, m_impl->vk_refl_eyes_skinned_pipe,
                                 make_refl_special_prop_pipe(*eyes_refl_ps, true, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eyes_skinned_no_cull_pipe, m_impl->vk_refl_eyes_skinned_no_cull_pipe,
                                 make_refl_special_prop_pipe(*eyes_refl_ps, true, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eye_refract_pipe, m_impl->vk_refl_eye_refract_pipe,
                                 make_refl_special_prop_pipe(*eye_refract_refl_ps, false, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eye_refract_no_cull_pipe, m_impl->vk_refl_eye_refract_no_cull_pipe,
                                 make_refl_special_prop_pipe(*eye_refract_refl_ps, false, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eye_refract_skinned_pipe, m_impl->vk_refl_eye_refract_skinned_pipe,
                                 make_refl_special_prop_pipe(*eye_refract_refl_ps, true, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r =
                assign_pipe(m_impl->refl_eye_refract_skinned_no_cull_pipe,
                            m_impl->vk_refl_eye_refract_skinned_no_cull_pipe,
                            make_refl_special_prop_pipe(*eye_refract_refl_ps, true, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }

        rhi::GraphicsPipelineDesc sd{};
        sd.vertex_spirv = m_impl->sky_vs_spv;
        sd.fragment_spirv = m_impl->sky_ps_spv;
        sd.color_format = m_impl->hdr_format;
        sd.depth_format = rhi::TextureFormat::D32Float;
        sd.samples = rhi::SampleCount::Count1;
        sd.cull_mode = rhi::CullMode::None;
        sd.depth_test_enable = true;
        sd.depth_write_enable = false;
        sd.depth_compare = rhi::DepthCompare::LessEqual;
        if (auto r =
                assign_pipe(m_impl->refl_skybox_pipe, m_impl->vk_refl_skybox_pipe, rhi.create_graphics_pipeline(sd));
            !r) {
            shutdown();
            return r;
        }
    } else {
        log::warn(
            "GPU lacks shaderDemoteToHelperInvocation; planar water reflections disabled (using env_cubemap fallback)");
    }

    // 5. Tonemap + optional Post-AA pipelines (1x swapchain sRGB format)
    {
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = *tone_vs;
        d.fragment_spirv = *tone_ps;
        d.color_format = rhi.swapchain_format();
        d.depth_format = rhi::TextureFormat::Unknown;
        d.samples = rhi::SampleCount::Count1;
        d.cull_mode = rhi::CullMode::None;
        if (auto r = assign_pipe(m_impl->tonemap_pipe, m_impl->vk_tonemap_pipe, rhi.create_graphics_pipeline(d)); !r) {
            shutdown();
            return r;
        }
        d.fragment_spirv = *tone_1x_ps;
        if (auto r = assign_pipe(m_impl->tonemap_1x_pipe, m_impl->vk_tonemap_1x_pipe, rhi.create_graphics_pipeline(d));
            !r) {
            shutdown();
            return r;
        }
        d.fragment_spirv = *post_aa_ps;
        if (auto r = assign_pipe(m_impl->post_aa_pipe, m_impl->vk_post_aa_pipe, rhi.create_graphics_pipeline(d)); !r) {
            shutdown();
            return r;
        }

        // Bloom pyramid pipelines (Rgba16Float 1x)
        rhi::GraphicsPipelineDesc bd{};
        bd.vertex_spirv = *tone_vs;
        bd.color_format = rhi::TextureFormat::Rgba16Float;
        bd.depth_format = rhi::TextureFormat::Unknown;
        bd.samples = rhi::SampleCount::Count1;
        bd.cull_mode = rhi::CullMode::None;
        bd.blend_mode = rhi::BlendMode::Opaque;
        bd.fragment_spirv = *bloom_prefilter_ps;
        if (auto r = assign_pipe(m_impl->bloom_prefilter_pipe, m_impl->vk_bloom_prefilter_pipe,
                                 rhi.create_graphics_pipeline(bd));
            !r) {
            shutdown();
            return r;
        }
        bd.fragment_spirv = *bloom_downsample_ps;
        if (auto r = assign_pipe(m_impl->bloom_downsample_pipe, m_impl->vk_bloom_downsample_pipe,
                                 rhi.create_graphics_pipeline(bd));
            !r) {
            shutdown();
            return r;
        }
        bd.blend_mode = rhi::BlendMode::Additive;
        bd.fragment_spirv = *bloom_upsample_ps;
        if (auto r = assign_pipe(m_impl->bloom_upsample_pipe, m_impl->vk_bloom_upsample_pipe,
                                 rhi.create_graphics_pipeline(bd));
            !r) {
            shutdown();
            return r;
        }

        // Depth-only shadow atlas pipelines (D32Float, no color attachment, sloped depth bias)
        auto make_shadow_pipe = [&](std::span<const std::byte> vs_spv, std::span<const std::byte> ps_spv,
                                    const std::vector<rhi::VertexBindingDesc>& bindings,
                                    const std::vector<rhi::VertexAttributeDesc>& attrs,
                                    rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc sd{};
            sd.vertex_spirv = vs_spv;
            sd.fragment_spirv = ps_spv;
            sd.vertex_bindings = bindings;
            sd.vertex_attributes = attrs;
            sd.color_format = rhi::TextureFormat::Unknown;
            sd.depth_format = rhi::TextureFormat::D32Float;
            sd.samples = rhi::SampleCount::Count1;
            sd.cull_mode = cull;
            sd.front_face_ccw = true;
            sd.depth_test_enable = true;
            sd.depth_write_enable = true;
            sd.depth_compare = rhi::DepthCompare::LessEqual;
            sd.depth_bias_enable = true;
            sd.depth_bias_constant = 1.25f;
            sd.depth_bias_slope = 1.75f;
            return rhi.create_graphics_pipeline(sd);
        };
        if (auto r = assign_pipe(m_impl->shadow_world_pipe, m_impl->vk_shadow_world_pipe,
                                 make_shadow_pipe(m_impl->shadow_world_vs_spv, {}, world_bindings, world_attrs,
                                                  rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->shadow_world_at_pipe, m_impl->vk_shadow_world_at_pipe,
                                 make_shadow_pipe(m_impl->shadow_world_vs_spv, m_impl->shadow_at_world_ps_spv,
                                                  world_bindings, world_attrs, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->shadow_prop_pipe, m_impl->vk_shadow_prop_pipe,
                                 make_shadow_pipe(m_impl->shadow_prop_vs_spv, {}, prop_bindings, prop_attrs,
                                                  rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->shadow_prop_at_pipe, m_impl->vk_shadow_prop_at_pipe,
                                 make_shadow_pipe(m_impl->shadow_prop_vs_spv, m_impl->shadow_at_prop_ps_spv,
                                                  prop_bindings, prop_attrs, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->shadow_prop_skinned_pipe, m_impl->vk_shadow_prop_skinned_pipe,
                                 make_shadow_pipe(m_impl->shadow_prop_skinned_vs_spv, {}, skinned_prop_bindings,
                                                  skinned_prop_attrs, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->shadow_prop_skinned_at_pipe, m_impl->vk_shadow_prop_skinned_at_pipe,
                                 make_shadow_pipe(m_impl->shadow_prop_skinned_vs_spv, m_impl->shadow_at_prop_ps_spv,
                                                  skinned_prop_bindings, skinned_prop_attrs, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }

        // Froxel volumetric compute pipelines
        rhi::ComputePipelineDesc fi_desc{};
        fi_desc.compute_spirv = *froxel_inject_cs;
        if (auto r = assign_pipe(m_impl->froxel_inject_pipe, m_impl->vk_froxel_inject_pipe,
                                 rhi.create_compute_pipeline(fi_desc));
            !r) {
            shutdown();
            return r;
        }
        rhi::ComputePipelineDesc fn_desc{};
        fn_desc.compute_spirv = *froxel_integrate_cs;
        if (auto r = assign_pipe(m_impl->froxel_integrate_pipe, m_impl->vk_froxel_integrate_pipe,
                                 rhi.create_compute_pipeline(fn_desc));
            !r) {
            shutdown();
            return r;
        }
        rhi::ComputePipelineDesc dfm_desc{};
        dfm_desc.compute_spirv = *depth_froxel_max_cs;
        if (auto r = assign_pipe(m_impl->depth_froxel_max_pipe, m_impl->vk_depth_froxel_max_pipe,
                                 rhi.create_compute_pipeline(dfm_desc));
            !r) {
            shutdown();
            return r;
        }
        rhi::ComputePipelineDesc dfm1x_desc{};
        dfm1x_desc.compute_spirv = *depth_froxel_max_1x_cs;
        if (auto r = assign_pipe(m_impl->depth_froxel_max_1x_pipe, m_impl->vk_depth_froxel_max_1x_pipe,
                                 rhi.create_compute_pipeline(dfm1x_desc));
            !r) {
            shutdown();
            return r;
        }
        if (bloom_spd_cs) {
            rhi::ComputePipelineDesc bspd_cs{};
            bspd_cs.compute_spirv = *bloom_spd_cs;
            if (auto r = assign_pipe(m_impl->bloom_spd_cs_pipe, m_impl->vk_bloom_spd_cs_pipe,
                                     rhi.create_compute_pipeline(bspd_cs));
                !r) {
                log::warn("Failed to create bloom_spd_cs pipeline ({}); falling back to multi-pass compute bloom",
                          r.error().message);
                m_impl->bloom_spd_cs_pipe = {};
                m_impl->vk_bloom_spd_cs_pipe = VK_NULL_HANDLE;
            }
        }
        rhi::ComputePipelineDesc bp_cs{};
        bp_cs.compute_spirv = *bloom_prefilter_cs;
        if (auto r = assign_pipe(m_impl->bloom_prefilter_cs_pipe, m_impl->vk_bloom_prefilter_cs_pipe,
                                 rhi.create_compute_pipeline(bp_cs));
            !r) {
            shutdown();
            return r;
        }
        rhi::ComputePipelineDesc bd_cs{};
        bd_cs.compute_spirv = *bloom_downsample_cs;
        if (auto r = assign_pipe(m_impl->bloom_downsample_cs_pipe, m_impl->vk_bloom_downsample_cs_pipe,
                                 rhi.create_compute_pipeline(bd_cs));
            !r) {
            shutdown();
            return r;
        }
        rhi::ComputePipelineDesc bu_cs{};
        bu_cs.compute_spirv = *bloom_upsample_cs;
        if (auto r = assign_pipe(m_impl->bloom_upsample_cs_pipe, m_impl->vk_bloom_upsample_cs_pipe,
                                 rhi.create_compute_pipeline(bu_cs));
            !r) {
            shutdown();
            return r;
        }

        // Screen-space godray & volumetric composite pipelines
        rhi::GraphicsPipelineDesc gd{};
        gd.vertex_spirv = *tone_vs;
        gd.fragment_spirv = *godray_screen_ps;
        gd.color_format = rhi::TextureFormat::Rgba16Float;
        gd.depth_format = rhi::TextureFormat::Unknown;
        gd.samples = rhi::SampleCount::Count1;
        gd.cull_mode = rhi::CullMode::None;
        gd.blend_mode = rhi::BlendMode::Opaque;
        if (auto r = assign_pipe(m_impl->godray_screen_pipe, m_impl->vk_godray_screen_pipe,
                                 rhi.create_graphics_pipeline(gd));
            !r) {
            shutdown();
            return r;
        }
        gd.fragment_spirv = *godray_screen_1x_ps;
        if (auto r = assign_pipe(m_impl->godray_screen_1x_pipe, m_impl->vk_godray_screen_1x_pipe,
                                 rhi.create_graphics_pipeline(gd));
            !r) {
            shutdown();
            return r;
        }
        rhi::GraphicsPipelineDesc gc{};
        gc.vertex_spirv = *tone_vs;
        gc.fragment_spirv = *bloom_upsample_ps;
        gc.color_format = m_impl->hdr_format;
        gc.depth_format = rhi::TextureFormat::Unknown;
        gc.samples = rhi::SampleCount::Count1;
        gc.cull_mode = rhi::CullMode::None;
        gc.blend_mode = rhi::BlendMode::Additive;
        if (auto r = assign_pipe(m_impl->godray_composite_pipe, m_impl->vk_godray_composite_pipe,
                                 rhi.create_graphics_pipeline(gc));
            !r) {
            shutdown();
            return r;
        }
        rhi::GraphicsPipelineDesc vc{};
        vc.vertex_spirv = *tone_vs;
        vc.fragment_spirv = *vol_composite_ps;
        vc.color_format = m_impl->hdr_format;
        vc.depth_format = rhi::TextureFormat::Unknown;
        vc.samples = rhi::SampleCount::Count1;
        vc.cull_mode = rhi::CullMode::None;
        vc.blend_mode = rhi::BlendMode::PremultVolumetric;
        if (auto r = assign_pipe(m_impl->vol_composite_pipe, m_impl->vk_vol_composite_pipe,
                                 rhi.create_graphics_pipeline(vc));
            !r) {
            shutdown();
            return r;
        }
        vc.fragment_spirv = *vol_composite_1x_ps;
        if (auto r = assign_pipe(m_impl->vol_composite_1x_pipe, m_impl->vk_vol_composite_1x_pipe,
                                 rhi.create_graphics_pipeline(vc));
            !r) {
            shutdown();
            return r;
        }
    }

    // Create initial targets matching current swapchain size (if non-zero)
    if (auto sr = m_impl->ensure_shadow_resources(); !sr) {
        shutdown();
        return sr;
    }
    if (rhi.swapchain_width() > 0 && rhi.swapchain_height() > 0) {
        if (auto r = resize_targets(rhi.swapchain_width(), rhi.swapchain_height()); !r) {
            shutdown();
            return r;
        }
    }

    log::info("WorldRenderer initialized (HDR {}, {}x MSAA)",
              m_impl->hdr_format == rhi::TextureFormat::B10G11R11Float ? "B10G11R11F" : "RGBA16F",
              static_cast<uint32_t>(m_impl->active_samples));
    return {};
}

VoidResult WorldRenderer::apply_graphics_config(const GraphicsConfig& cfg) {
    if (!m_impl || !m_impl->rhi) {
        return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    }

    bool waited_idle = false;
    auto ensure_idle = [&]() {
        if (!waited_idle) {
            m_impl->rhi->wait_idle();
            waited_idle = true;
        }
    };

    if (cfg.texture_filtering != m_impl->graphics.texture_filtering) {
        ensure_idle();
        if (auto r = m_impl->rhi->set_texture_filter(to_rhi_texture_filter(cfg.texture_filtering)); !r) {
            return r;
        }
    }

    const rhi::SampleCount requested = to_rhi_sample_count(cfg.anti_aliasing);
    const rhi::SampleCount effective = m_impl->rhi->clamp_supported_msaa(requested, m_impl->hdr_format);
    if (effective != requested) {
        log::warn("Requested {}x MSAA unsupported on GPU; clamped to {}x MSAA", static_cast<uint32_t>(requested),
                  static_cast<uint32_t>(effective));
    }

    if (effective != m_impl->active_samples) {
        ensure_idle();
        const uint32_t cur_w = m_impl->target_width;
        const uint32_t cur_h = m_impl->target_height;
        if (auto r = m_impl->rebuild_msaa_pipelines(effective); !r) {
            return r;
        }
        m_impl->rhi->save_pipeline_cache();
        if (cur_w > 0 && cur_h > 0) {
            if (auto r = m_impl->recreate_targets_locked(cur_w, cur_h); !r) {
                return r;
            }
        }
        log::info("WorldRenderer switched AA in-place to {}x MSAA", static_cast<uint32_t>(effective));
    }

    if (cfg.anti_aliasing == AntiAliasingMode::EdgeAa) {
        const uint32_t out_w = m_impl->rhi->swapchain_width();
        const uint32_t out_h = m_impl->rhi->swapchain_height();
        if (out_w > 0 && out_h > 0) {
            ensure_idle();
            if (auto r = m_impl->ensure_post_aa_target(out_w, out_h); !r) {
                log::warn("Failed to allocate Edge AA target ({}x{}): {}", out_w, out_h, r.error().message);
                return r;
            }
        }
    } else if (m_impl->post_aa_tex.is_valid()) {
        ensure_idle();
        m_impl->destroy_post_aa_target();
    }

    const bool shadows_changed = cfg.shadow_quality != m_impl->graphics.shadow_quality;
    m_impl->graphics = cfg;
    m_impl->froxel_history_reset_pending = true;

    if (shadows_changed) {
        ensure_idle();
        if (auto sr = m_impl->ensure_shadow_resources(); !sr) {
            return sr;
        }
    }
    if (m_impl->target_width > 0 && m_impl->target_height > 0) {
        ensure_idle();
        if (auto vr = m_impl->ensure_volumetric_resources(m_impl->target_width, m_impl->target_height); !vr) {
            return vr;
        }
    }

    if ((m_impl->scene_has_water || m_impl->scene_has_refract) && m_impl->target_width > 0 && m_impl->target_height > 0) {
        const uint32_t want_rw = (cfg.water_reflection_quality == WaterReflectionQuality::High)
                                     ? m_impl->target_width
                                     : std::max(1u, m_impl->target_width / 2u);
        const uint32_t want_rh = (cfg.water_reflection_quality == WaterReflectionQuality::High)
                                     ? m_impl->target_height
                                     : std::max(1u, m_impl->target_height / 2u);
        if (m_impl->refl_width != want_rw || m_impl->refl_height != want_rh) {
            ensure_idle();
            if (auto r = m_impl->ensure_water_targets(); !r) {
                return r;
            }
            log::info("WorldRenderer switched water reflection target to {}x{} ({})", m_impl->refl_width,
                      m_impl->refl_height,
                      cfg.water_reflection_quality == WaterReflectionQuality::High ? "full-res" : "half-res");
        }
    }
    if (m_impl->lut_cached_preset != m_impl->graphics.color_grade ||
        m_impl->lut_cached_path != m_impl->graphics.lut_path) {
        ensure_idle();
        m_impl->ensure_lut_texture();
    }
    return {};
}

const GraphicsConfig& WorldRenderer::graphics_config() const noexcept {
    static const GraphicsConfig k_default{};
    return m_impl ? m_impl->graphics : k_default;
}

rhi::SampleCount WorldRenderer::effective_sample_count() const noexcept {
    return m_impl ? m_impl->active_samples : rhi::SampleCount::Count4;
}

void WorldRenderer::set_thread_pool(ThreadPool* pool) noexcept {
    if (m_impl) {
        m_impl->thread_pool = pool;
    }
}

void WorldRenderer::set_map_override(std::optional<MapVisualOverride> ov) {
    if (m_impl) {
        m_impl->map_override = std::move(ov);
        m_impl->froxel_history_reset_pending = true;
    }
}

void WorldRenderer::shutdown() {
    if (!m_impl || !m_impl->rhi) return;
    m_impl->rhi->wait_idle();
    m_impl->destroy_scene_resources();
    m_impl->destroy_shadow_resources();
    m_impl->destroy_volumetric_resources();
    m_impl->destroy_targets();
    m_impl->destroy_pipelines();
    if (m_impl->lut_tex.is_valid()) {
        m_impl->rhi->destroy_texture(m_impl->lut_tex);
        m_impl->lut_tex = {};
        m_impl->lut_bindless = 0xFFFFFFFFu;
        m_impl->lut_size = 0.0f;
    }
    if (m_impl->cubemap_probes_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->cubemap_probes_buffer);
        m_impl->cubemap_probes_buffer = {};
    }
    if (m_impl->dummy_cubemap_probes_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->dummy_cubemap_probes_buffer);
        m_impl->dummy_cubemap_probes_buffer = {};
    }
    if (m_impl->shadow_slots_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->shadow_slots_buffer);
        m_impl->shadow_slots_buffer = {};
    }
    if (m_impl->indirect_cmds_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->indirect_cmds_buffer);
        m_impl->indirect_cmds_buffer = {};
    }
    m_impl->indirect_cmds_mapped = nullptr;
    m_impl->vk_indirect_cmds_buf = VK_NULL_HANDLE;
    if (m_impl->prop_draws_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->prop_draws_buffer);
        m_impl->prop_draws_buffer = {};
    }
    m_impl->prop_draws_mapped = nullptr;
    if (m_impl->world_draws_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->world_draws_buffer);
        m_impl->world_draws_buffer = {};
    }
    m_impl->world_draws_mapped = nullptr;
    if (m_impl->bone_matrices_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->bone_matrices_buffer);
        m_impl->bone_matrices_buffer = {};
    }
    m_impl->bone_matrices_mapped = nullptr;
    if (m_impl->cluster_indices_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->cluster_indices_buffer);
        m_impl->cluster_indices_buffer = {};
    }
    if (m_impl->cluster_grid_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->cluster_grid_buffer);
        m_impl->cluster_grid_buffer = {};
    }
    if (m_impl->cluster_aabb_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->cluster_aabb_buffer);
        m_impl->cluster_aabb_buffer = {};
    }
    if (m_impl->lights_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->lights_buffer);
        m_impl->lights_buffer = {};
    }
    if (m_impl->exposure_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->exposure_buffer);
        m_impl->exposure_buffer = {};
    }
    if (m_impl->frame_globals_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->frame_globals_buffer);
        m_impl->frame_globals_buffer = {};
    }
    if (m_impl->dummy_water_mat_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->dummy_water_mat_buffer);
        m_impl->dummy_water_mat_buffer = {};
    }
    if (m_impl->dummy_prop_light_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->dummy_prop_light_buffer);
        m_impl->dummy_prop_light_buffer = {};
    }
    if (m_impl->white_fallback_tex.is_valid()) {
        m_impl->rhi->destroy_texture(m_impl->white_fallback_tex);
        m_impl->white_fallback_tex = {};
    }
    m_impl->rhi = nullptr;
    m_initial_camera.reset();
    m_stats = {};
}

VoidResult WorldRenderer::resize_targets(uint32_t width, uint32_t height) {
    if (!m_impl || !m_impl->rhi) {
        return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    }
    if (width == 0 || height == 0) return {};
    if (width == m_impl->target_width && height == m_impl->target_height) return {};

    m_impl->rhi->wait_idle();
    return m_impl->recreate_targets_locked(width, height);
}

VoidResult WorldRenderer::prepare_output_target(uint32_t width, uint32_t height) {
    if (!m_impl || !m_impl->rhi) {
        return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    }
    if (m_impl->graphics.anti_aliasing != AntiAliasingMode::EdgeAa) {
        if (m_impl->post_aa_tex.is_valid()) {
            m_impl->rhi->wait_idle();
            m_impl->destroy_post_aa_target();
        }
        return {};
    }
    if (width == 0 || height == 0) return {};
    if (m_impl->post_aa_tex.is_valid() && m_impl->post_aa_width == width && m_impl->post_aa_height == height) {
        return {};
    }
    return m_impl->ensure_post_aa_target(width, height);
}

VoidResult WorldRenderer::upload_scene(const scene::WorldScene& scene) {
    if (!m_impl || !m_impl->rhi) {
        return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    }

    m_impl->destroy_scene_resources();
    m_initial_camera.reset();
    m_stats = {};

    auto fail_cleanup = [&]() {
        m_impl->rhi->trim_upload_staging();
        m_impl->destroy_scene_resources();
        m_initial_camera.reset();
        m_stats = {};
    };

    m_impl->monitor_cameras = formats::resolve_monitor_cameras(scene.entities);
    if (!m_impl->monitor_cameras.empty() &&
        std::ranges::any_of(scene.materials, [](const auto& material) { return material.monitor_slate; })) {
        if (auto target_result = m_impl->create_monitor_targets(m_impl->monitor_cameras.front().resolution);
            !target_result) {
            const auto error = target_result.error();
            fail_cleanup();
            return std::unexpected(error);
        }
    }

    const uint32_t rt_as_input_flags =
        m_impl->rhi->supports_ray_tracing()
            ? (rhi::k_buffer_usage_device_address | rhi::k_buffer_usage_accel_input | rhi::k_buffer_usage_storage)
            : 0u;
    std::vector<int32_t> prop_offsets(scene.prop_batches.size());
    size_t original_bytes = 0;
    size_t uploaded_bytes = 0;
    auto upload_index_buffer = [&](std::span<const uint32_t> src, VkIndexType& type, bool props = false,
                                   bool skinned = false) {
        auto packed = props ? detail::compact_indices(src, scene.prop_batches, skinned) : detail::compact_indices(src);
        auto data = std::as_bytes(src);
        type = VK_INDEX_TYPE_UINT32;
        if (!packed.indices.empty()) {
            type = VK_INDEX_TYPE_UINT16;
            data = std::as_bytes(std::span<const uint16_t>(packed.indices));
            for (size_t i = 0; i < packed.vertex_offsets.size(); ++i) {
                if (scene.prop_batches[i].is_skinned == skinned) prop_offsets[i] = packed.vertex_offsets[i];
            }
        }
        original_bytes += src.size_bytes();
        uploaded_bytes += data.size();
        rhi::BufferDesc desc{};
        desc.size_bytes = data.size();
        desc.usage = rhi::k_buffer_usage_index | rt_as_input_flags;
        desc.host_visible = false;
        return m_impl->rhi->create_buffer(desc, data);
    };

    // 1. Pack & upload compact GpuWorldVertex buffer (64 B -> 32 B)
    if (!scene.vertices.empty()) {
        std::vector<GpuWorldVertex> gpu_verts;
        gpu_verts.reserve(scene.vertices.size());
        for (const auto& v : scene.vertices) {
            gpu_verts.push_back(pack_world_vertex(v));
        }
        rhi::BufferDesc vb_desc{};
        vb_desc.size_bytes = static_cast<uint64_t>(gpu_verts.size()) * sizeof(GpuWorldVertex);
        vb_desc.usage = rhi::k_buffer_usage_vertex | rt_as_input_flags;
        vb_desc.host_visible = false;
        auto vb_res = m_impl->rhi->create_buffer(vb_desc, std::as_bytes(std::span<const GpuWorldVertex>(gpu_verts)));
        if (!vb_res) {
            fail_cleanup();
            return std::unexpected(vb_res.error());
        }
        m_impl->vertex_buffer = *vb_res;
    }

    // 1b. Merge static coplanar water batches at GPU upload time (zero SLWC disk-cache changes).
    std::vector<scene::DrawBatch> merged_batches;
    std::vector<uint32_t> merged_indices_storage;
    std::span<const scene::DrawBatch> upload_batches = scene.batches;
    std::span<const uint32_t> upload_indices = scene.indices;
    uint32_t merged_water_before = 0u;
    uint32_t merged_water_after = 0u;
    if (scene.has_water && !scene.batches.empty() && !scene.indices.empty()) {
        struct WaterMergeKey {
            uint32_t material_index = 0u;
            uint32_t env_cubemap_idx = scene::k_invalid_index;
            int32_t plane_z_q4 = 0;
            bool is_3d_skybox = false;
            bool is_horizontal_water = false;

            bool operator==(const WaterMergeKey&) const noexcept = default;
        };
        struct WaterMergeKeyHash {
            size_t operator()(const WaterMergeKey& k) const noexcept {
                size_t h = util::fnv1a_32_update(util::k_fnv1a_32_basis, k.material_index);
                h = util::fnv1a_32_update(static_cast<uint32_t>(h), k.env_cubemap_idx);
                h = util::fnv1a_32_update(static_cast<uint32_t>(h), static_cast<uint32_t>(k.plane_z_q4));
                h = util::fnv1a_32_update(static_cast<uint32_t>(h),
                                          (k.is_3d_skybox ? 1u : 0u) | (k.is_horizontal_water ? 2u : 0u));
                return h;
            }
        };

        std::unordered_map<WaterMergeKey, std::vector<size_t>, WaterMergeKeyHash> water_groups;
        merged_batches.reserve(scene.batches.size());
        for (size_t i = 0; i < scene.batches.size(); ++i) {
            const auto& b = scene.batches[i];
            if (b.is_water && b.entity_id == scene::k_invalid_index && b.index_count > 0u &&
                static_cast<uint64_t>(b.first_index) + b.index_count <= scene.indices.size()) {
                WaterMergeKey key{};
                key.material_index = b.material_index;
                key.env_cubemap_idx = b.env_map_cubemap_idx;
                key.plane_z_q4 = static_cast<int32_t>(std::lround(b.water_plane_z * 4.0f));
                key.is_3d_skybox = b.is_3d_skybox;
                key.is_horizontal_water = b.is_horizontal_water;
                water_groups[key].push_back(i);
                merged_water_before += 1u;
            } else {
                merged_batches.push_back(b);
            }
        }

        if (!water_groups.empty()) {
            merged_indices_storage.assign(scene.indices.begin(), scene.indices.end());
            for (const auto& [key, indices_list] : water_groups) {
                if (indices_list.size() == 1u) {
                    merged_batches.push_back(scene.batches[indices_list[0]]);
                    merged_water_after += 1u;
                    continue;
                }
                scene::DrawBatch mb = scene.batches[indices_list[0]];
                mb.first_index = static_cast<uint32_t>(merged_indices_storage.size());
                mb.index_count = 0u;
                mb.cluster = -1; // Merged coplanar sheet spans multiple BSP clusters; frustum cull handles visibility.
                mb.water_approx_area = 0.0f;
                for (size_t bi : indices_list) {
                    const auto& src = scene.batches[bi];
                    merged_indices_storage.insert(merged_indices_storage.end(), scene.indices.begin() + src.first_index,
                                                  scene.indices.begin() + src.first_index + src.index_count);
                    mb.index_count += src.index_count;
                    mb.bounds_min = glm::min(mb.bounds_min, src.bounds_min);
                    mb.bounds_max = glm::max(mb.bounds_max, src.bounds_max);
                    mb.water_approx_area += src.water_approx_area;
                }
                mb.sort_center = 0.5f * (mb.bounds_min + mb.bounds_max);
                merged_batches.push_back(mb);
                merged_water_after += 1u;
            }
            upload_batches = merged_batches;
            upload_indices = merged_indices_storage;
        }
    }

    // 2. Upload index buffer (+ dedicated compact water VB/IB with octahedral tangents)
    if (scene.has_water && !scene.vertices.empty() && !upload_indices.empty()) {
        if (merged_batches.empty()) {
            merged_batches.assign(upload_batches.begin(), upload_batches.end());
            upload_batches = merged_batches;
        }
        std::vector<GpuWaterVertex> water_verts;
        std::vector<uint32_t> water_indices;
        std::unordered_map<uint32_t, uint32_t> water_remap;
        for (auto& b : merged_batches) {
            if (!b.is_water || b.index_count == 0u) continue;
            if (static_cast<uint64_t>(b.first_index) + b.index_count > upload_indices.size()) continue;
            const uint32_t new_first = static_cast<uint32_t>(water_indices.size());
            water_indices.reserve(water_indices.size() + b.index_count);
            for (uint32_t k = 0; k < b.index_count; ++k) {
                const uint32_t old_vi = upload_indices[b.first_index + k];
                auto [it, inserted] = water_remap.emplace(old_vi, static_cast<uint32_t>(water_verts.size()));
                if (inserted && old_vi < scene.vertices.size()) {
                    water_verts.push_back(pack_water_vertex(scene.vertices[old_vi]));
                } else if (inserted) {
                    water_verts.push_back(GpuWaterVertex{});
                }
                water_indices.push_back(it->second);
            }
            b.first_index = new_first;
        }
        if (!water_verts.empty() && !water_indices.empty()) {
            rhi::BufferDesc wvb_desc{};
            wvb_desc.size_bytes = static_cast<uint64_t>(water_verts.size()) * sizeof(GpuWaterVertex);
            wvb_desc.usage = rhi::k_buffer_usage_vertex;
            wvb_desc.host_visible = false;
            auto wvb_res =
                m_impl->rhi->create_buffer(wvb_desc, std::as_bytes(std::span<const GpuWaterVertex>(water_verts)));
            if (!wvb_res) {
                fail_cleanup();
                return std::unexpected(wvb_res.error());
            }
            m_impl->water_vertex_buffer = *wvb_res;

            auto wib_res = upload_index_buffer(water_indices, m_impl->water_index_type);
            if (!wib_res) {
                fail_cleanup();
                return std::unexpected(wib_res.error());
            }
            m_impl->water_index_buffer = *wib_res;
        }
    }

    if (!upload_indices.empty()) {
        auto ib_res = upload_index_buffer(upload_indices, m_impl->world_index_type);
        if (!ib_res) {
            fail_cleanup();
            return std::unexpected(ib_res.error());
        }
        m_impl->index_buffer = *ib_res;
        m_impl->index_count = static_cast<uint32_t>(upload_indices.size());
    }

    // 2b. Pack & upload compact static prop vertex/index buffers (44 B -> 28 B) and lighting storage buffer (Set 0, binding 2)
    if (!scene.prop_vertices.empty()) {
        std::vector<GpuPropVertex> gpu_prop_verts;
        gpu_prop_verts.reserve(scene.prop_vertices.size());
        for (const auto& v : scene.prop_vertices) {
            gpu_prop_verts.push_back(pack_prop_vertex(v));
        }
        rhi::BufferDesc pvb_desc{};
        pvb_desc.size_bytes = static_cast<uint64_t>(gpu_prop_verts.size()) * sizeof(GpuPropVertex);
        pvb_desc.usage = rhi::k_buffer_usage_vertex | rt_as_input_flags;
        pvb_desc.host_visible = false;
        auto pvb_res =
            m_impl->rhi->create_buffer(pvb_desc, std::as_bytes(std::span<const GpuPropVertex>(gpu_prop_verts)));
        if (!pvb_res) {
            fail_cleanup();
            return std::unexpected(pvb_res.error());
        }
        m_impl->prop_vertex_buffer = *pvb_res;
    }

    if (!scene.prop_indices.empty()) {
        auto pib_res = upload_index_buffer(scene.prop_indices, m_impl->prop_index_type, true);
        if (!pib_res) {
            fail_cleanup();
            return std::unexpected(pib_res.error());
        }
        m_impl->prop_index_buffer = *pib_res;
    }

    // 2c. Pack & upload compact GPU-skinned prop vertex/index buffers (64 B -> 32 B)
    if (!scene.skinned_vertices.empty()) {
        std::vector<GpuSkinnedVertex> gpu_skinned_verts;
        gpu_skinned_verts.reserve(scene.skinned_vertices.size());
        for (const auto& v : scene.skinned_vertices) {
            gpu_skinned_verts.push_back(pack_skinned_vertex(v));
        }
        rhi::BufferDesc svb_desc{};
        svb_desc.size_bytes = static_cast<uint64_t>(gpu_skinned_verts.size()) * sizeof(GpuSkinnedVertex);
        svb_desc.usage = rhi::k_buffer_usage_vertex |
                         (m_impl->rhi->supports_ray_tracing() ? rhi::k_buffer_usage_storage : 0u);
        svb_desc.host_visible = false;
        auto svb_res =
            m_impl->rhi->create_buffer(svb_desc, std::as_bytes(std::span<const GpuSkinnedVertex>(gpu_skinned_verts)));
        if (!svb_res) {
            fail_cleanup();
            return std::unexpected(svb_res.error());
        }
        m_impl->skinned_vertex_buffer = *svb_res;
    }
    if (!scene.skinned_indices.empty()) {
        auto sib_res = upload_index_buffer(scene.skinned_indices, m_impl->skinned_index_type, true, true);
        if (!sib_res) {
            fail_cleanup();
            return std::unexpected(sib_res.error());
        }
        m_impl->skinned_index_buffer = *sib_res;
    }
    log::info("Index buffers: {} bytes uploaded ({} bytes before packing)", uploaded_bytes, original_bytes);
    m_impl->skeletons = scene.skeletons;

    if (scene.prop_batches.empty()) {
        m_impl->rhi->bind_global_storage_buffer(m_impl->dummy_prop_light_buffer);
    } else {
        std::vector<PropLightingEntryGpu> light_entries;
        light_entries.reserve(scene.prop_batches.size());
        for (const scene::PropBatch& pb : scene.prop_batches) {
            PropLightingEntryGpu entry{};
            for (size_t c = 0; c < 6; ++c) {
                entry.ambient_cube[c] = glm::vec4(pb.ambient_cube[c], 0.0f);
            }
            light_entries.push_back(entry);
        }
        rhi::BufferDesc plb_desc{};
        plb_desc.size_bytes = static_cast<uint64_t>(light_entries.size()) * sizeof(PropLightingEntryGpu);
        plb_desc.usage = rhi::k_buffer_usage_storage;
        plb_desc.host_visible = false;
        auto plb_res =
            m_impl->rhi->create_buffer(plb_desc, std::as_bytes(std::span<const PropLightingEntryGpu>(light_entries)));
        if (!plb_res) {
            fail_cleanup();
            return std::unexpected(plb_res.error());
        }
        m_impl->prop_light_buffer = *plb_res;
        m_impl->rhi->bind_global_storage_buffer(m_impl->prop_light_buffer);
    }

    // 3. Upload HDR RGBA16F lightmap atlas
    if (scene.lightmap_atlas.width > 0 && scene.lightmap_atlas.height > 0 &&
        !scene.lightmap_atlas.rgba16f_data.empty()) {
        rhi::TextureDesc lm_desc{};
        lm_desc.width = scene.lightmap_atlas.width;
        lm_desc.height = scene.lightmap_atlas.height;
        lm_desc.mip_levels = 1;
        lm_desc.format = rhi::TextureFormat::Rgba16Float;
        lm_desc.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
        lm_desc.register_bindless = true;

        rhi::TextureSubresourceUpload up{};
        up.mip_level = 0;
        up.array_layer = 0;
        up.width = lm_desc.width;
        up.height = lm_desc.height;
        up.data = std::as_bytes(std::span<const uint16_t>(scene.lightmap_atlas.rgba16f_data));

        auto lm_res = m_impl->rhi->create_texture(lm_desc, std::span<const rhi::TextureSubresourceUpload>(&up, 1));
        if (!lm_res) {
            fail_cleanup();
            return std::unexpected(lm_res.error());
        }
        const uint32_t lm_idx = m_impl->rhi->get_bindless_index(*lm_res);
        if (lm_idx == rhi::k_invalid_bindless_index) {
            m_impl->rhi->destroy_texture(*lm_res);
            fail_cleanup();
            return make_error(ErrorCode::RhiError, "Lightmap atlas missing bindless slot");
        }
        m_impl->lightmap_tex = *lm_res;
        m_impl->lightmap_bindless = lm_idx;
    }

    // 4. Upload all decoded scene textures (2D + cubemaps, preserving full mip chain for frame 0)
    m_impl->scene_textures.resize(scene.textures.size());
    std::vector<uint32_t> tex_bindless(scene.textures.size(), m_impl->white_fallback_bindless);
    uint32_t uploaded_count = 0;
    uint32_t uploaded_cubemaps = 0;

    for (size_t i = 0; i < scene.textures.size(); ++i) {
        const scene::SceneTexture& st = scene.textures[i];
        if (!st.decoded || st.texture.slices.empty() || st.texture.pixel_data.empty()) {
            continue;
        }

        const rhi::TextureFormat vk_fmt = map_gpu_format(st.texture.gpu_format, st.is_srgb);
        std::vector<rhi::TextureSubresourceUpload> uploads;
        uint32_t max_mip = 0;
        const bool is_cube = st.is_cubemap && st.texture.header.is_cubemap();
        const uint32_t max_face = is_cube ? 6u : 1u;

        for (const auto& slice : st.texture.slices) {
            if (slice.frame != 0 || slice.face >= max_face) continue;
            if (slice.data_size == 0 || slice.data_offset + slice.data_size > st.texture.pixel_data.size()) continue;
            rhi::TextureSubresourceUpload u{};
            u.mip_level = slice.mip_level;
            u.array_layer = slice.face;
            u.width = std::max(1u, slice.width);
            u.height = std::max(1u, slice.height);
            u.data = std::span<const std::byte>(st.texture.pixel_data.data() + slice.data_offset, slice.data_size);
            uploads.push_back(u);
            max_mip = std::max(max_mip, slice.mip_level);
        }

        if (uploads.empty()) continue;

        rhi::TextureDesc td{};
        td.width = std::max<uint32_t>(1u, st.texture.header.width);
        td.height = std::max<uint32_t>(1u, st.texture.header.height);
        td.mip_levels = max_mip + 1u;
        td.array_layers = max_face;
        td.is_cubemap = is_cube;
        td.format = vk_fmt;
        td.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
        td.register_bindless = true;

        auto tex_res = m_impl->rhi->create_texture(td, uploads);
        if (!tex_res) {
            log::warn("Skipping GPU upload for texture '{}': {}", st.vtf_path, tex_res.error().message);
            continue;
        }

        const uint32_t b_idx = m_impl->rhi->get_bindless_index(*tex_res);
        if (b_idx == rhi::k_invalid_bindless_index) {
            m_impl->rhi->destroy_texture(*tex_res);
            log::warn("Skipping texture '{}' due to invalid bindless slot", st.vtf_path);
            continue;
        }
        m_impl->scene_textures[i] = *tex_res;
        tex_bindless[i] = b_idx;
        if (is_cube) {
            uploaded_cubemaps += 1u;
        } else {
            uploaded_count += 1u;
        }
    }

    // 5. Build GPU material table (+ full fp32 water material SSBO table)
    m_impl->gpu_materials.reserve(scene.materials.size());
    m_impl->cpu_water_materials.clear();
    std::unordered_map<uint32_t, std::vector<uint32_t>> anim_frame_cache;
    for (const scene::SceneMaterial& m : scene.materials) {
        GpuMaterial gm{};
        const bool has_base_tex = m.base_texture_idx != scene::k_invalid_index &&
                                  m.base_texture_idx < m_impl->scene_textures.size() &&
                                  m_impl->scene_textures[m.base_texture_idx].is_valid();
        gm.has_base_tex = has_base_tex;
        gm.base_tex_bindless = has_base_tex ? tex_bindless[m.base_texture_idx] : m_impl->white_fallback_bindless;
        if (!has_base_tex && m.shader != formats::ShaderKind::Water && m.shader != formats::ShaderKind::EyeRefract) {
            log::info("Material without baseTexture: '{}' (shader={})", m.vmt_path,
                      formats::shader_kind_name(m.shader));
        }
        if (m.base_texture2_idx != scene::k_invalid_index && m.base_texture2_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.base_texture2_idx].is_valid()) {
            gm.base_tex2_bindless = tex_bindless[m.base_texture2_idx];
            gm.base_flags |= k_mat_flag_has_base2;
        } else {
            gm.base_tex2_bindless = gm.base_tex_bindless;
        }

        if (m.bump_texture_idx != scene::k_invalid_index && m.bump_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.bump_texture_idx].is_valid()) {
            gm.bump_tex_bindless = tex_bindless[m.bump_texture_idx];
            gm.base_flags |= k_mat_flag_has_bump;
            const auto b_fmt = scene.textures[m.bump_texture_idx].texture.gpu_format;
            // Only Rg8Snorm samples signed [-1, 1]; Bc5 maps to Bc5Unorm ([0, 1]) and must be decoded via * 2 - 1.
            if (b_fmt == formats::GpuTextureFormat::Rg8Snorm) {
                gm.base_flags |= k_mat_flag_bump_snorm;
            }
            if (m.ss_bump) {
                gm.base_flags |= k_mat_flag_ss_bump;
            }
        } else {
            gm.bump_tex_bindless = m_impl->white_fallback_bindless;
        }

        if (m.normal_texture_idx != scene::k_invalid_index && m.normal_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.normal_texture_idx].is_valid()) {
            gm.normal_tex_bindless = tex_bindless[m.normal_texture_idx];
            gm.base_flags |= k_mat_flag_has_normal;
            const auto n_fmt = scene.textures[m.normal_texture_idx].texture.gpu_format;
            if (n_fmt == formats::GpuTextureFormat::Rg8Snorm) {
                gm.base_flags |= k_mat_flag_normal_snorm;
            }
        } else {
            gm.normal_tex_bindless = gm.bump_tex_bindless;
        }

        if (m.env_map_cubemap_idx != scene::k_invalid_index && m.env_map_cubemap_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.env_map_cubemap_idx].is_valid() &&
            scene.textures[m.env_map_cubemap_idx].is_cubemap) {
            gm.env_cubemap_bindless = tex_bindless[m.env_map_cubemap_idx];
            gm.base_flags |= k_mat_flag_has_env_map;
        } else {
            gm.env_cubemap_bindless = 0u;
        }

        if (m.env_map_mask_idx != scene::k_invalid_index && m.env_map_mask_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.env_map_mask_idx].is_valid()) {
            gm.env_mask_bindless = tex_bindless[m.env_map_mask_idx];
            gm.base_flags |= k_mat_flag_env_map_mask;
        } else {
            gm.env_mask_bindless = 0u;
        }
        if (m.blend_modulate_idx != scene::k_invalid_index && m.blend_modulate_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.blend_modulate_idx].is_valid()) {
            gm.blend_modulate_bindless = tex_bindless[m.blend_modulate_idx];
            gm.base_flags |= k_mat_flag_blend_modulate;
        } else {
            gm.blend_modulate_bindless = 0u;
        }
        if (m.phong_exponent_idx != scene::k_invalid_index && m.phong_exponent_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.phong_exponent_idx].is_valid()) {
            gm.phong_exp_bindless = tex_bindless[m.phong_exponent_idx];
            gm.prop_extra_flags |= k_prop_flag_phong_exp_tex;
        } else {
            gm.phong_exp_bindless = 0u;
        }
        if (m.detail_texture_idx != scene::k_invalid_index && m.detail_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.detail_texture_idx].is_valid()) {
            gm.detail_tex_bindless = tex_bindless[m.detail_texture_idx];
            gm.base_flags |= k_mat_flag_has_detail;
        } else {
            gm.detail_tex_bindless = 0u;
        }
        gm.detail_scale = m.detail_scale;
        gm.detail_blend_factor = m.detail_blend_factor;
        gm.detail_blend_mode = static_cast<uint32_t>(std::max(0, m.detail_blend_mode));
        if (m.env_map_fresnel) {
            gm.base_flags |= k_mat_flag_env_fresnel;
        }
        gm.packed_env_fresnel_rg = pack_half2(m.env_map_fresnel_minmax_exp.x, m.env_map_fresnel_minmax_exp.y);
        gm.env_fresnel_exp = m.env_map_fresnel_minmax_exp.z;
        if (m.half_lambert) {
            gm.base_flags |= k_mat_flag_half_lambert;
        }
        if (m.shader == formats::ShaderKind::Refract) {
            gm.base_flags |= k_mat_flag_refract;
        }
        if (m.seamless_scale > 0.0f) {
            gm.base_flags |= k_mat_flag_seamless;
        }
        if (m.phong) gm.prop_extra_flags |= k_prop_flag_phong;
        if (m.phong_albedo_tint) gm.prop_extra_flags |= k_prop_flag_phong_albedo_tint;
        if (m.rim_light) gm.prop_extra_flags |= k_prop_flag_rim_light;
        if (m.self_illum_fresnel) gm.prop_extra_flags |= k_prop_flag_self_illum_fresnel;

        if (m.iris_texture_idx != scene::k_invalid_index && m.iris_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.iris_texture_idx].is_valid()) {
            gm.iris_tex_bindless = tex_bindless[m.iris_texture_idx];
            gm.has_iris_tex = true;
        } else {
            gm.iris_tex_bindless = gm.base_tex_bindless;
        }
        if (m.cornea_texture_idx != scene::k_invalid_index && m.cornea_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.cornea_texture_idx].is_valid()) {
            gm.cornea_tex_bindless = tex_bindless[m.cornea_texture_idx];
            gm.prop_extra_flags |= k_prop_flag_eye_has_cornea;
        }
        if (m.ambient_occl_texture_idx != scene::k_invalid_index &&
            m.ambient_occl_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.ambient_occl_texture_idx].is_valid()) {
            gm.ambient_occl_tex_bindless = tex_bindless[m.ambient_occl_texture_idx];
            gm.prop_extra_flags |= k_prop_flag_eye_has_ao;
        }
        gm.ambient_occl_color = m.ambient_occl_color;
        gm.dilation = m.dilation;
        gm.parallax_strength = m.parallax_strength;
        gm.cornea_bump_strength = m.cornea_bump_strength;
        if (m.pass_kind == scene::RenderPassKind::Opaque) {
            if (m.shader == formats::ShaderKind::Teeth) {
                gm.prop_extra_flags |= k_prop_flag_shader_teeth;
            } else if (m.shader == formats::ShaderKind::EyeRefract && gm.has_iris_tex) {
                gm.prop_extra_flags |= k_prop_flag_shader_eye_refract;
                if (m.raytrace_sphere) gm.prop_extra_flags |= k_prop_flag_eye_raytrace;
                if (m.sphere_texkill) gm.prop_extra_flags |= k_prop_flag_eye_sphere_kill;
            } else if (m.shader == formats::ShaderKind::Eyes && gm.has_iris_tex) {
                gm.prop_extra_flags |= k_prop_flag_shader_eyes;
            }
        }
        if (m.normal_map_alpha_env_map_mask) gm.base_flags |= k_mat_flag_normal_alpha_mask;
        if (m.base_alpha_env_map_mask) gm.base_flags |= k_mat_flag_base_alpha_mask;

        if (m.shader == formats::ShaderKind::UnlitGeneric || m.shader == formats::ShaderKind::UnlitTwoTexture ||
            m.shader == formats::ShaderKind::Sky || m.shader == formats::ShaderKind::Sprite) {
            gm.base_flags |= k_mat_flag_unlit;
        }
        if (m.shader == formats::ShaderKind::UnlitTwoTexture) {
            gm.base_flags |= k_mat_flag_unlit_two_tex;
        }
        if (m.mod2x) {
            gm.base_flags |= k_mat_flag_mod2x;
        }
        const bool monitor = m.monitor_slate && has_base_tex && (gm.base_flags & k_mat_flag_has_base2) != 0u;
        if (monitor) {
            gm.base_flags |= k_mat_flag_world_monitor;
            if (m_impl->monitor_color_bindless != rhi::k_invalid_bindless_index) {
                gm.base_tex_bindless = m_impl->monitor_color_bindless;
            }
        } else if (m.additive) {
            gm.base_flags |= k_mat_flag_additive;
        }
        if (m.alpha_test && m.pass_kind == scene::RenderPassKind::AlphaTest) {
            gm.base_flags |= k_mat_flag_alpha_test;
        }
        if (m.pass_kind == scene::RenderPassKind::Translucent) {
            gm.base_flags |= k_mat_flag_translucent;
        }
        if (m.self_illum) {
            gm.base_flags |= k_mat_flag_self_illum;
        }
        if (m.no_fog) {
            gm.base_flags |= k_mat_flag_no_fog;
        }
        if (m.shader == formats::ShaderKind::Water) {
            gm.is_water = true;
            if (m.is_water_above) gm.base_flags |= k_mat_flag_water_above;
            if (m.water_fog_enable) gm.base_flags |= k_mat_flag_water_fog;
        }

        gm.tint_and_alpha = glm::vec4(m.color, m.alpha);
        if (!has_base_tex && m.shader != formats::ShaderKind::Water && m.shader != formats::ShaderKind::EyeRefract) {
            // Dynamic render targets (e.g. _rt_Camera / dev_combinemonitor) have no VTF on disk.
            gm.tint_and_alpha = glm::vec4(0.06f, 0.09f, 0.11f, m.alpha);
        }
        gm.alpha_test_ref = m.alpha_test_reference;
        gm.seamless_scale = m.seamless_scale;
        gm.env_map_tint = m.env_map_tint;
        gm.phong_params = glm::vec4(m.phong_exponent, m.phong_boost, m.rim_light_exponent, m.rim_light_boost);
        gm.phong_fresnel_and_si_min = glm::vec4(m.phong_fresnel_ranges, m.self_illum_fresnel_minmax_exp.x);
        gm.self_illum_tint_and_max = glm::vec4(m.self_illum_tint, m.self_illum_fresnel_minmax_exp.y);
        gm.self_illum_fresnel_exp = m.self_illum_fresnel_minmax_exp.z;
        gm.no_cull = m.no_cull;
        gm.additive = m.additive && !monitor;
        gm.pass_kind = m.pass_kind;
        gm.packed_env_tint_rg = pack_half2(m.env_map_tint.r, m.env_map_tint.g);
        gm.packed_env_tint_b_mod = static_cast<uint32_t>(scene::float_to_half(m.env_map_tint.b)) |
                                   ((gm.blend_modulate_bindless & 0xFFFFu) << 16u);
        gm.packed_base_scroll = pack_half2(m.base_tex_scroll.x, m.base_tex_scroll.y);
        gm.packed_tex2_scroll = pack_half2(m.tex2_scroll.x, m.tex2_scroll.y);
        if (m.shader == formats::ShaderKind::Water) {
            if (m_impl->cpu_water_materials.size() < k_max_water_materials) {
                CpuWaterMaterial cwm{};
                const glm::vec3 lin_water_fog = math::srgb_to_linear(m.water_fog_color);
                const glm::vec3 lin_refr_tint = math::srgb_to_linear(m.water_refract_tint);
                const glm::vec3 lin_refl_tint = math::srgb_to_linear(m.water_reflect_tint);
                cwm.static_gpu.fog_color_and_start = glm::vec4(lin_water_fog, m.water_fog_start);
                cwm.static_gpu.refract_tint_and_end = glm::vec4(lin_refr_tint, m.water_fog_end);
                cwm.static_gpu.reflect_tint_and_refl_amt = glm::vec4(lin_refl_tint, m.water_reflect_amount);
                cwm.static_gpu.uv_offset0_and_offset1 = glm::vec4(0.0f);
                cwm.static_gpu.bump_tex_index = gm.bump_tex_bindless;
                cwm.static_gpu.normal_tex_index = gm.normal_tex_bindless;
                cwm.static_gpu.refract_amount = m.water_refract_amount;
                cwm.static_gpu.flags =
                    gm.base_flags & (k_mat_flag_has_bump | k_mat_flag_bump_snorm | k_mat_flag_has_normal |
                                     k_mat_flag_normal_snorm | k_mat_flag_water_above | k_mat_flag_water_fog);
                cwm.scroll1 = glm::dvec2(m.water_scroll1.x, m.water_scroll1.y);
                cwm.scroll2 = glm::dvec2(m.water_scroll2.x, m.water_scroll2.y);
                cwm.normal_fps = m.water_normal_fps;
                if (m.water_normal_fps > 0.0f && m.normal_texture_idx != scene::k_invalid_index &&
                    m.normal_texture_idx < scene.textures.size()) {
                    const uint32_t nt_idx = m.normal_texture_idx;
                    auto cache_it = anim_frame_cache.find(nt_idx);
                    if (cache_it == anim_frame_cache.end()) {
                        std::vector<uint32_t> frame_slots;
                        const scene::SceneTexture& st = scene.textures[nt_idx];
                        if (st.decoded && !st.is_cubemap && st.texture.header.frames > 1u &&
                            m_impl->scene_textures[nt_idx].is_valid()) {
                            const uint32_t frame_count = std::min<uint32_t>(st.texture.header.frames, 64u);
                            frame_slots.reserve(frame_count);
                            frame_slots.push_back(tex_bindless[nt_idx]);
                            const rhi::TextureFormat vk_fmt = map_gpu_format(st.texture.gpu_format, st.is_srgb);
                            for (uint32_t fi = 1u; fi < frame_count; ++fi) {
                                std::vector<rhi::TextureSubresourceUpload> f_uploads;
                                uint32_t f_max_mip = 0u;
                                for (const auto& slice : st.texture.slices) {
                                    if (slice.frame != fi || slice.face != 0u) continue;
                                    if (slice.data_size == 0 ||
                                        !util::has_range(st.texture.pixel_data.size(), slice.data_offset,
                                                         slice.data_size)) {
                                        continue;
                                    }
                                    rhi::TextureSubresourceUpload u{};
                                    u.mip_level = slice.mip_level;
                                    u.array_layer = 0u;
                                    u.width = std::max(1u, slice.width);
                                    u.height = std::max(1u, slice.height);
                                    u.data = std::span<const std::byte>(
                                        st.texture.pixel_data.data() + slice.data_offset, slice.data_size);
                                    f_uploads.push_back(u);
                                    f_max_mip = std::max(f_max_mip, slice.mip_level);
                                }
                                if (f_uploads.empty()) break;
                                rhi::TextureDesc td{};
                                td.width = std::max<uint32_t>(1u, st.texture.header.width);
                                td.height = std::max<uint32_t>(1u, st.texture.header.height);
                                td.mip_levels = f_max_mip + 1u;
                                td.array_layers = 1u;
                                td.is_cubemap = false;
                                td.format = vk_fmt;
                                td.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
                                td.register_bindless = true;
                                auto ft_res = m_impl->rhi->create_texture(td, f_uploads);
                                if (!ft_res) {
                                    log::warn("Failed uploading animated water normal frame {} for '{}': {}", fi,
                                              st.vtf_path, ft_res.error().message);
                                    break;
                                }
                                const uint32_t fb_idx = m_impl->rhi->get_bindless_index(*ft_res);
                                if (fb_idx == rhi::k_invalid_bindless_index) {
                                    log::warn("Animated water normal frame {} for '{}' ran out of bindless slots", fi,
                                              st.vtf_path);
                                    m_impl->rhi->destroy_texture(*ft_res);
                                    break;
                                }
                                m_impl->extra_anim_frame_textures.push_back(*ft_res);
                                frame_slots.push_back(fb_idx);
                            }
                            if (frame_slots.size() > 1u) {
                                log::info("Uploaded {} animated water normal frames for '{}' ({:.1f} fps)",
                                          frame_slots.size(), st.vtf_path, m.water_normal_fps);
                            }
                        }
                        cache_it = anim_frame_cache.emplace(nt_idx, std::move(frame_slots)).first;
                    }
                    cwm.normal_frame_bindless = cache_it->second;
                }
                gm.water_mat_index = static_cast<uint32_t>(m_impl->cpu_water_materials.size());
                m_impl->cpu_water_materials.push_back(cwm);
            } else {
                log::warn("Water material limit ({}) reached; '{}' reuses slot 0", k_max_water_materials, m.vmt_path);
                gm.water_mat_index = 0u;
            }
        }
        m_impl->gpu_materials.push_back(gm);
    }

    // 5b. Create and bind global water material storage buffer (Set 0 binding 6)
    if (m_impl->cpu_water_materials.empty()) {
        m_impl->rhi->bind_global_water_materials_buffer(m_impl->dummy_water_mat_buffer);
    } else {
        m_impl->scratch_water_mats_gpu.resize(m_impl->cpu_water_materials.size());
        for (size_t i = 0; i < m_impl->cpu_water_materials.size(); ++i) {
            m_impl->scratch_water_mats_gpu[i] = m_impl->cpu_water_materials[i].static_gpu;
        }
        rhi::BufferDesc wm_desc{};
        wm_desc.size_bytes = static_cast<uint64_t>(m_impl->scratch_water_mats_gpu.size()) * sizeof(WaterMaterialGpu);
        wm_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        wm_desc.host_visible = false;
        auto wm_res = m_impl->rhi->create_buffer(
            wm_desc, std::as_bytes(std::span<const WaterMaterialGpu>(m_impl->scratch_water_mats_gpu)));
        if (!wm_res) {
            fail_cleanup();
            return std::unexpected(wm_res.error());
        }
        m_impl->water_materials_buffer = *wm_res;
        m_impl->rhi->bind_global_water_materials_buffer(m_impl->water_materials_buffer);
    }

    // 6. Bind 2D skybox face textures
    m_impl->sky_is_hdr = scene.skybox_2d.is_hdr;
    log::info("2D Skybox: '{}' (isHdr={})", scene.skybox_2d.sky_name, scene.skybox_2d.is_hdr ? "true" : "false");
    for (size_t i = 0; i < 6; ++i) {
        const uint32_t t_idx = scene.skybox_2d.face_texture_indices[i];
        if (t_idx != scene::k_invalid_index && t_idx < tex_bindless.size() &&
            m_impl->scene_textures[t_idx].is_valid()) {
            const auto& st = scene.textures[t_idx];
            m_impl->sky_face_bindless[i] = tex_bindless[t_idx];
            m_impl->sky_face_present[i] = true;
            if (!scene.skybox_2d.is_hdr) {
                m_impl->sky_face_hdr_mode[i] = 0u;
            } else if (st.texture.gpu_format == formats::GpuTextureFormat::Rgba16Float) {
                m_impl->sky_face_hdr_mode[i] = 1u;
            } else if (st.texture.gpu_format == formats::GpuTextureFormat::Rgba8 && !st.is_srgb) {
                m_impl->sky_face_hdr_mode[i] = 2u; // Source compressed HDR (BGRA8 RGBM)
            } else {
                m_impl->sky_face_hdr_mode[i] = 0u;
            }
            const bool is_side_face = (i != 1 && i != 5);
            m_impl->sky_face_v_scale[i] =
                (is_side_face && st.texture.header.width == st.texture.header.height * 2u) ? 2.0f : 1.0f;
            log::info("  Sky face[{}]: '{}' ({}x{}, fmt={}, hdrMode={}, vScale={:.1f})", i, st.vtf_path,
                      st.texture.header.width, st.texture.header.height,
                      formats::gpu_texture_format_name(st.texture.gpu_format), m_impl->sky_face_hdr_mode[i],
                      m_impl->sky_face_v_scale[i]);
        } else {
            m_impl->sky_face_bindless[i] = m_impl->white_fallback_bindless;
            m_impl->sky_face_present[i] = false;
            m_impl->sky_face_hdr_mode[i] = 0u;
            m_impl->sky_face_v_scale[i] = 1.0f;
        }
    }

    // 7. Populate pure EnTT RenderRegistry (zero duplicated batch/prop/sprite/light arrays in cullScene)
    m_impl->cull_scene.map_name = scene.map_name;
    m_impl->cull_scene.using_hdr = scene.using_hdr;
    m_impl->cull_scene.skybox_3d = scene.skybox_3d;
    m_impl->cull_scene.fog_controller = scene.fog_controller;
    m_impl->cull_scene.sun_light = scene.sun_light;
    m_impl->cull_scene.has_water = scene.has_water;
    m_impl->cull_scene.bsp_planes = scene.bsp_planes;
    m_impl->cull_scene.bsp_nodes = scene.bsp_nodes;
    m_impl->cull_scene.leaf_clusters = scene.leaf_clusters;
    m_impl->cull_scene.world_head_node = scene.world_head_node;
    m_impl->cull_scene.visibility = scene.visibility;

    m_impl->render_registry.clear();
    m_impl->static_world_cull.clear();
    m_impl->static_sky3d_world_cull.clear();
    m_impl->static_prop_cull.clear();
    m_impl->static_sky3d_prop_cull.clear();
    m_impl->dynamic_entity_map.clear();
    m_impl->dirty_dynamic_entities.clear();
    m_impl->dirty_dynamic_entities.reserve(scene.dynamic_entities.size());
    for (const auto& de : scene.dynamic_entities) {
        if (de.entity_id == scene::k_invalid_index) continue;
        const math::BasisVectors b = math::qangle_to_basis(de.initial_angles);
        glm::mat4 m(1.0f);
        m[0] = glm::vec4(b.forward, 0.0f);
        m[1] = glm::vec4(b.left, 0.0f);
        m[2] = glm::vec4(b.up, 0.0f);
        m[3] = glm::vec4(de.initial_origin, 1.0f);
        const glm::quat q = glm::normalize(glm::quat_cast(glm::mat3(m)));
        const glm::vec4 qv(q.x, q.y, q.z, q.w);

        const entt::entity state_ent = m_impl->render_registry.create();
        DynamicEntityStateComponent st{};
        st.entity_id = de.entity_id;
        st.active_model = m;
        st.active_pos = de.initial_origin;
        st.active_quat = qv;
        st.active_visible = de.initial_visible;
        st.active_body_group = de.initial_body_group;
        st.skeleton_index = de.skeleton_index;
        st.active_bone_offset = 0u;
        DynamicEntityDefaultsComponent def{};
        def.default_model = m;
        def.default_pos = de.initial_origin;
        def.default_quat = qv;
        def.default_visible = de.initial_visible;
        def.default_body_group = de.initial_body_group;
        def.default_sequence = de.initial_sequence;
        m_impl->render_registry.emplace<DynamicEntityStateComponent>(state_ent, st);
        m_impl->render_registry.emplace<DynamicEntityDefaultsComponent>(state_ent, def);
        m_impl->dynamic_entity_map.set(de.entity_id, state_ent);
    }

    for (const scene::DrawBatch& b : upload_batches) {
        const entt::entity e = m_impl->render_registry.create();
        RenderWorldBatchComponent wb{};
        wb.first_index = b.first_index;
        wb.index_count = b.index_count;
        wb.material_index = b.material_index;
        wb.pass_kind = b.pass_kind;
        wb.is_displacement = b.is_displacement;
        wb.is_water = b.is_water;
        wb.is_horizontal_water = b.is_horizontal_water;
        wb.water_plane_z = b.water_plane_z;
        wb.water_approx_area = b.water_approx_area;
        const uint32_t t_idx = b.env_map_cubemap_idx;
        if (t_idx != scene::k_invalid_index && t_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[t_idx].is_valid() && scene.textures[t_idx].is_cubemap) {
            wb.env_cubemap_bindless = tex_bindless[t_idx];
        }
        const uint32_t t_idx2 = b.env_map_cubemap_idx2;
        if (t_idx2 != scene::k_invalid_index && t_idx2 < m_impl->scene_textures.size() &&
            m_impl->scene_textures[t_idx2].is_valid() && scene.textures[t_idx2].is_cubemap) {
            wb.env_cubemap2_bindless = tex_bindless[t_idx2];
            wb.env_map_blend = b.env_map_blend;
        }
        m_impl->render_registry.emplace<RenderWorldBatchComponent>(e, wb);
        m_impl->render_registry.emplace<CullBoundsComponent>(
            e, CullBoundsComponent{ b.bounds_min, b.bounds_max, b.sort_center, b.cluster, b.is_3d_skybox });
        bool is_dynamic_world = false;
        if (b.entity_id != scene::k_invalid_index) {
            const entt::entity state_ent = m_impl->dynamic_entity_map.find(b.entity_id);
            if (state_ent != entt::null) {
                m_impl->render_registry.emplace<DynamicEntityLinkComponent>(e, state_ent);
                is_dynamic_world = true;
            }
        }
        if (!is_dynamic_world && b.index_count > 0) {
            const uint8_t kind = b.is_water ? 3u
                                 : (b.pass_kind == scene::RenderPassKind::Opaque)
                                     ? 0u
                                     : (b.pass_kind == scene::RenderPassKind::AlphaTest ? 1u : 2u);
            if (b.is_3d_skybox) {
                m_impl->static_sky3d_world_cull.push(e, b.bounds_min, b.bounds_max, b.cluster, kind);
            } else {
                m_impl->static_world_cull.push(e, b.bounds_min, b.bounds_max, b.cluster, kind);
                if (b.material_index < m_impl->gpu_materials.size()) {
                    if (kind == 0u) {
                        m_impl->static_shadow_world.push_back(
                            { b.bounds_min, b.bounds_max, b.first_index, b.index_count });
                    } else if (kind == 1u) {
                        m_impl->static_shadow_cutouts.push_back(e);
                    }
                }
            }
        }
    }
    std::ranges::sort(m_impl->static_shadow_world, {}, &Impl::ShadowRange::first_index);
    m_impl->static_world_cull.finalize();
    m_impl->static_sky3d_world_cull.finalize();

    for (uint32_t i = 0; i < static_cast<uint32_t>(scene.prop_batches.size()); ++i) {
        const scene::PropBatch& pb = scene.prop_batches[i];
        const entt::entity e = m_impl->render_registry.create();
        RenderPropBatchComponent pc{};
        pc.first_index = pb.first_index;
        pc.vertex_offset = prop_offsets[i];
        pc.index_count = pb.index_count;
        pc.material_index = pb.material_index;
        pc.light_entry_index = i;
        pc.pass_kind = pb.pass_kind;
        pc.use_vhv = pb.use_vhv;
        pc.is_skinned = pb.is_skinned;
        pc.body_part_index = pb.body_part_index;
        pc.sub_model_index = pb.sub_model_index;
        pc.body_part_base = pb.body_part_base;
        pc.body_part_model_count = pb.body_part_model_count;
        pc.has_eyeball_meta = pb.has_eyeball_meta;
        if (pb.env_map_cubemap_idx != scene::k_invalid_index &&
            pb.env_map_cubemap_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[pb.env_map_cubemap_idx].is_valid() &&
            scene.textures[pb.env_map_cubemap_idx].is_cubemap) {
            pc.env_cubemap_bindless = tex_bindless[pb.env_map_cubemap_idx];
        }
        if (pb.env_map_cubemap_idx2 != scene::k_invalid_index &&
            pb.env_map_cubemap_idx2 < m_impl->scene_textures.size() &&
            m_impl->scene_textures[pb.env_map_cubemap_idx2].is_valid() &&
            scene.textures[pb.env_map_cubemap_idx2].is_cubemap) {
            pc.env_cubemap2_bindless = tex_bindless[pb.env_map_cubemap_idx2];
            pc.env_map_blend = pb.env_map_blend;
        }
        m_impl->render_registry.emplace<RenderPropBatchComponent>(e, pc);
        if (pb.has_eyeball_meta || pb.eye_bone_index >= 0) {
            m_impl->render_registry.emplace<RenderPropEyeComponent>(
                e, RenderPropEyeComponent{ pb.eye_origin_local, pb.eye_up_local, pb.eye_forward_local, pb.eye_radius,
                                           pb.eye_iris_scale, pb.eye_bone_index });
        }
        m_impl->render_registry.emplace<CullBoundsComponent>(
            e, CullBoundsComponent{ pb.bounds_min, pb.bounds_max, pb.sort_center, pb.cluster, pb.is_3d_skybox });
        bool is_dynamic_prop = false;
        if (pb.entity_id != scene::k_invalid_index) {
            const entt::entity state_ent = m_impl->dynamic_entity_map.find(pb.entity_id);
            if (state_ent != entt::null) {
                m_impl->render_registry.emplace<DynamicEntityLinkComponent>(e, state_ent);
                m_impl->template_prop_batches[pb.entity_id].push_back(e);
                is_dynamic_prop = true;
            }
        }
        if (!is_dynamic_prop && pb.index_count > 0) {
            const uint8_t kind = (pb.pass_kind == scene::RenderPassKind::Opaque)
                                     ? 0u
                                     : (pb.pass_kind == scene::RenderPassKind::AlphaTest ? 1u : 2u);
            if (pb.is_3d_skybox) {
                m_impl->static_sky3d_prop_cull.push(e, pb.bounds_min, pb.bounds_max, pb.cluster, kind);
            } else {
                m_impl->static_prop_cull.push(e, pb.bounds_min, pb.bounds_max, pb.cluster, kind);
            }
        }
    }
    m_impl->static_prop_cull.finalize();
    m_impl->static_sky3d_prop_cull.finalize();

    m_impl->sprite_entity_map.clear();
    m_impl->dirty_sprites.clear();
    m_impl->dirty_sprites.reserve(scene.sprites.size());
    for (const auto& s : scene.sprites) {
        const entt::entity e = m_impl->render_registry.create();
        RenderSpriteComponent sc{};
        sc.material_index = s.material_index;
        sc.base_width = s.base_width;
        sc.base_height = s.base_height;
        sc.hdr_color_scale = s.hdr_color_scale;
        sc.default_pos = s.origin;
        sc.default_color = s.color;
        sc.default_alpha = s.alpha;
        sc.default_scale = s.scale;
        sc.default_visible = s.initial_visible;
        sc.default_render_mode = s.render_mode;
        sc.active_pos = s.origin;
        sc.active_color = s.color;
        sc.active_alpha = s.alpha;
        sc.active_scale = s.scale;
        sc.active_visible = s.initial_visible;
        sc.active_render_mode = s.render_mode;
        sc.drift_dir = s.drift_dir;
        sc.drift_speed = s.drift_speed;
        sc.drift_amplitude = s.drift_amplitude;
        sc.drift_phase = s.drift_phase;
        sc.rotation_speed = s.rotation_speed;
        m_impl->render_registry.emplace<RenderSpriteComponent>(e, sc);
        m_impl->render_registry.emplace<CullBoundsComponent>(
            e, CullBoundsComponent{ s.origin, s.origin, s.origin, s.cluster, s.is_3d_skybox });
        if (s.entity_id != scene::k_invalid_index) {
            m_impl->sprite_entity_map[s.entity_id] = e;
        }
    }

    auto emplace_scene_light = [&](const scene::SceneLight& sl, bool is_static) {
        const entt::entity e = m_impl->render_registry.create();
        RenderLightComponent rl{};
        rl.starts_on = sl.starts_on;
        rl.is_directional = (sl.kind == ecs::LightKind::Directional);
        rl.gpu.position = rl.is_directional ? sl.dir : sl.origin;
        rl.gpu.radius = rl.is_directional ? 0.0f : sl.radius;
        rl.gpu.color = sl.linear_color * sl.intensity;
        rl.gpu.type = static_cast<uint32_t>(sl.kind);
        rl.gpu.spot_dir = sl.dir;
        rl.gpu.flags = sl.flags;
        rl.gpu.constant_attn = sl.constant_attn;
        rl.gpu.linear_attn = sl.linear_attn;
        rl.gpu.quadratic_attn = sl.quadratic_attn;
        rl.gpu.packed_spot_dots = pack_half2(sl.stop_dot, sl.stop_dot2);
        m_impl->render_registry.emplace<RenderLightComponent>(e, rl);
        if (is_static) {
            m_impl->render_registry.emplace<StaticLightTag>(e);
        } else {
            m_impl->render_registry.emplace<DynamicLightTag>(e);
        }
    };
    for (const auto& sl : scene.static_lights)
        emplace_scene_light(sl, true);
    for (const auto& dl : scene.dynamic_lights)
        emplace_scene_light(dl, false);

    m_impl->sky_is_complete = true;
    for (bool present : m_impl->sky_face_present) {
        if (!present) {
            m_impl->sky_is_complete = false;
            break;
        }
    }
    m_impl->scene_has_water = scene.has_water;
    m_impl->scene_has_refract = scene.has_refract;
    if (m_impl->scene_has_water || m_impl->scene_has_refract) {
        if (auto rr = m_impl->ensure_water_targets(); !rr) {
            fail_cleanup();
            return rr;
        }
    }

    // Upload O(1) parallax-corrected env_cubemap probe lookup table indexed by cubemap bindless slot (Set 0 binding 22).
    m_impl->cubemap_probe_count = 0u;
    if (!scene.cubemap_probes.empty()) {
        std::vector<CubemapProbeGpu> gpu_probes;
        CubemapProbeGpu missing{};
        const uint32_t invalid_tex = 0xFFFFFFFFu;
        std::memcpy(&missing.origin_and_tex_idx.w, &invalid_tex, sizeof(uint32_t));
        for (const auto& p : scene.cubemap_probes) {
            if (p.texture_idx == scene::k_invalid_index || p.texture_idx >= tex_bindless.size()) continue;
            const uint32_t bidx = tex_bindless[p.texture_idx];
            if (bidx == rhi::k_invalid_bindless_index) continue;
            if (bidx >= gpu_probes.size()) gpu_probes.resize(bidx + 1u, missing);
            CubemapProbeGpu& gp = gpu_probes[bidx];
            gp.origin_and_tex_idx = glm::vec4(p.origin, 0.0f);
            std::memcpy(&gp.origin_and_tex_idx.w, &bidx, sizeof(uint32_t));
            gp.box_min = glm::vec4(p.box_min, 0.0f);
            gp.box_max = glm::vec4(p.box_max, 0.0f);
        }
        if (!gpu_probes.empty()) {
            rhi::BufferDesc pb_desc{};
            pb_desc.size_bytes = static_cast<uint64_t>(gpu_probes.size()) * sizeof(CubemapProbeGpu);
            pb_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
            pb_desc.host_visible = false;
            const auto span = std::as_bytes(std::span<const CubemapProbeGpu>(gpu_probes));
            if (auto pr = m_impl->rhi->create_buffer(pb_desc, span)) {
                m_impl->cubemap_probes_buffer = *pr;
                m_impl->rhi->bind_global_cubemap_probes_buffer(*pr);
                m_impl->cubemap_probe_count = static_cast<uint32_t>(gpu_probes.size());
            } else {
                log::warn("Failed to create cubemap probes buffer: {}", pr.error().message);
            }
        }
    }

    // Store env_projectedtexture spotlights (clustered forward + bindless cookie).
    m_impl->projected_textures.clear();
    m_impl->projected_textures.reserve(scene.projected_textures.size());
    for (const auto& pt : scene.projected_textures) {
        ProjectedTextureGpu gpt{};
        gpt.origin = pt.info.origin;
        gpt.direction = math::qangle_to_basis(pt.info.angles).forward;
        gpt.linear_color = pt.info.linear_color;
        gpt.intensity = pt.info.intensity;
        gpt.range = pt.info.far_z;
        const float half_fov_rad = glm::radians(std::clamp(pt.info.light_fov * 0.5f, 5.0f, 80.0f));
        gpt.cos_half_outer = std::cos(half_fov_rad);
        gpt.cos_half_inner = std::cos(half_fov_rad * 0.78f);
        gpt.enable_shadows = pt.info.enable_shadows;
        gpt.starts_on = pt.info.starts_on;
        if (pt.cookie_texture_idx != scene::k_invalid_index && pt.cookie_texture_idx < tex_bindless.size() &&
            tex_bindless[pt.cookie_texture_idx] != rhi::k_invalid_bindless_index) {
            gpt.cookie_bindless = tex_bindless[pt.cookie_texture_idx] & 0xFFFFu;
        }
        m_impl->projected_textures.push_back(gpt);
    }

    // Build Vulkan RT static BLASes, 3D skybox TLAS, hit-shading metadata, and 3-slot main TLAS.
    if (m_impl->rhi->supports_ray_tracing()) {
        RtStaticSceneInput rt_in{};
        rt_in.world_vb = m_impl->vertex_buffer;
        rt_in.world_ib = m_impl->index_buffer;
        rt_in.world_vertex_count = static_cast<uint32_t>(scene.vertices.size());
        rt_in.world_index_type = m_impl->world_index_type;

        const uint32_t lm_bindless = m_impl->lightmap_tex.is_valid()
                                         ? m_impl->rhi->get_bindless_index(m_impl->lightmap_tex)
                                         : m_impl->white_fallback_bindless;

        auto make_world_rt_mat = [&](const scene::DrawBatch& b) -> RtMaterialDesc {
            RtMaterialDesc md{};
            md.alpha_test = (b.pass_kind == scene::RenderPassKind::AlphaTest);
            md.lightmap_or_light_entry = lm_bindless;
            if (b.material_index < m_impl->gpu_materials.size()) {
                const auto& m = m_impl->gpu_materials[b.material_index];
                md.base_tex_index = m.base_tex_bindless;
                md.base_tex2_index = m.base_tex2_bindless;
                md.mat_flags = m.base_flags | (b.is_3d_skybox ? k_mat_flag_sky3d : 0u);
                md.alpha_test_ref = m.alpha_test_ref;
                md.tint_and_alpha = m.tint_and_alpha;
            }
            return md;
        };

        auto make_prop_rt_mat = [&](const scene::PropBatch& pb, uint32_t light_idx) -> RtMaterialDesc {
            RtMaterialDesc md{};
            md.alpha_test = (pb.pass_kind == scene::RenderPassKind::AlphaTest);
            md.lightmap_or_light_entry = light_idx;
            if (pb.material_index < m_impl->gpu_materials.size()) {
                const auto& m = m_impl->gpu_materials[pb.material_index];
                md.base_tex_index = m.base_tex_bindless;
                md.base_tex2_index = m.base_tex2_bindless;
                md.mat_flags = m.base_flags | (pb.is_3d_skybox ? k_mat_flag_sky3d : 0u) |
                               (pb.use_vhv ? k_mat_flag_prop_vhv : 0u);
                md.alpha_test_ref = m.alpha_test_ref;
                md.tint_and_alpha = m.tint_and_alpha;
                md.self_illum_tint = glm::vec4(glm::vec3(m.self_illum_tint_and_max), 0.0f);
            }
            return md;
        };

        std::unordered_map<uint32_t, size_t> dyn_brush_map;
        for (const auto& b : upload_batches) {
            if (b.index_count < 3u || b.is_water) continue;
            if (b.pass_kind != scene::RenderPassKind::Opaque && b.pass_kind != scene::RenderPassKind::AlphaTest)
                continue;
            const RtBatchRange br{ b.first_index, b.index_count, 0u, make_world_rt_mat(b) };
            if (b.is_3d_skybox) {
                rt_in.sky3d_world_batches.push_back(br);
                continue;
            }
            const bool is_dyn_brush = (b.entity_id != scene::k_invalid_index) &&
                                      (m_impl->dynamic_entity_map.find(b.entity_id) != entt::null);
            if (!is_dyn_brush) {
                rt_in.static_world_batches.push_back(br);
            } else {
                auto [it, inserted] = dyn_brush_map.emplace(b.entity_id, rt_in.dynamic_brushes.size());
                if (inserted) {
                    rt_in.dynamic_brushes.push_back(RtDynamicBrushInput{ b.entity_id, {} });
                }
                rt_in.dynamic_brushes[it->second].batches.push_back(br);
            }
        }

        rt_in.prop_vb = m_impl->prop_vertex_buffer;
        rt_in.prop_ib = m_impl->prop_index_buffer;
        rt_in.prop_vertex_count = static_cast<uint32_t>(scene.prop_vertices.size());
        rt_in.prop_index_type = m_impl->prop_index_type;

        rt_in.skinned_vb = m_impl->skinned_vertex_buffer;
        rt_in.skinned_vertex_count = static_cast<uint32_t>(scene.skinned_vertices.size());

        struct SkinnedRangeAccum {
            uint32_t min_v = UINT32_MAX;
            uint32_t max_v = 0u;
            std::vector<RtSkinnedSubBatch> batches;
        };
        std::unordered_map<uint32_t, SkinnedRangeAccum> skinned_accum;

        const uint32_t skinned_vcount = static_cast<uint32_t>(scene.skinned_vertices.size());
        for (size_t i = 0; i < scene.prop_batches.size(); ++i) {
            const auto& pb = scene.prop_batches[i];
            if (pb.index_count < 3u) continue;
            if (pb.pass_kind != scene::RenderPassKind::Opaque && pb.pass_kind != scene::RenderPassKind::AlphaTest)
                continue;
            const uint32_t voff = static_cast<uint32_t>(std::max(prop_offsets[i], 0));
            const RtMaterialDesc pmat = make_prop_rt_mat(pb, static_cast<uint32_t>(i));
            const bool is_dyn_prop = (pb.entity_id != scene::k_invalid_index) &&
                                     (m_impl->dynamic_entity_map.find(pb.entity_id) != entt::null);
            if (!pb.is_skinned) {
                RtRigidPropInstanceInput rpi{};
                rpi.entity_id = (is_dyn_prop && !pb.is_3d_skybox) ? pb.entity_id : UINT32_MAX;
                rpi.model_pos = glm::vec3(0.0f);
                rpi.model_quat = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
                rpi.batch = RtBatchRange{ pb.first_index, pb.index_count, voff, pmat };
                rpi.body_part_index =
                    (pb.body_part_index == scene::k_invalid_index) ? UINT32_MAX : pb.body_part_index;
                rpi.sub_model_index = pb.sub_model_index;
                rpi.body_part_base = pb.body_part_base;
                rpi.body_part_model_count = pb.body_part_model_count;
                if (pb.is_3d_skybox) {
                    rt_in.sky3d_rigid_props.push_back(rpi);
                } else {
                    rt_in.rigid_props.push_back(rpi);
                }
            } else if (is_dyn_prop && !pb.is_3d_skybox) {
                if (pb.first_index >= scene.skinned_indices.size() ||
                    static_cast<size_t>(pb.index_count) > scene.skinned_indices.size() - pb.first_index) {
                    continue;
                }
                uint32_t batch_min_v = UINT32_MAX;
                uint32_t batch_max_v = 0u;
                bool valid_batch = true;
                for (uint32_t k = 0u; k < pb.index_count; ++k) {
                    const uint32_t v = scene.skinned_indices[pb.first_index + k];
                    if (v >= skinned_vcount) {
                        valid_batch = false;
                        break;
                    }
                    batch_min_v = std::min(batch_min_v, v);
                    batch_max_v = std::max(batch_max_v, v);
                }
                if (!valid_batch || batch_min_v > batch_max_v) continue;
                auto& acc = skinned_accum[pb.entity_id];
                acc.min_v = std::min(acc.min_v, batch_min_v);
                acc.max_v = std::max(acc.max_v, batch_max_v);
                acc.batches.push_back(RtSkinnedSubBatch{
                    .first_index = pb.first_index,
                    .index_count = pb.index_count,
                    .vertex_offset = 0u,
                    .mat = pmat,
                    .body_part_index = (pb.body_part_index == scene::k_invalid_index) ? UINT32_MAX : pb.body_part_index,
                    .sub_model_index = pb.sub_model_index,
                    .body_part_base = pb.body_part_base,
                    .body_part_model_count = pb.body_part_model_count,
                });
            }
        }
        for (auto& [eid, acc] : skinned_accum) {
            if (acc.min_v <= acc.max_v && acc.max_v < skinned_vcount && !acc.batches.empty()) {
                std::vector<uint32_t> local_indices;
                std::vector<RtSkinnedSubBatch> valid_batches;
                valid_batches.reserve(acc.batches.size());
                for (auto b : acc.batches) {
                    const uint32_t local_first = static_cast<uint32_t>(local_indices.size());
                    if (!rt_detail::append_rebased_skinned_indices(scene.skinned_indices, b.first_index, b.index_count,
                                                                   acc.min_v, skinned_vcount, local_indices)) {
                        continue;
                    }
                    b.first_index = local_first;
                    valid_batches.push_back(b);
                }
                if (!valid_batches.empty() && !local_indices.empty()) {
                    rt_in.skinned_entities.push_back(RtSkinnedEntityInput{
                        .entity_id = eid,
                        .src_vertex_offset = acc.min_v,
                        .vertex_count = acc.max_v - acc.min_v + 1u,
                        .batches = std::move(valid_batches),
                        .local_indices = std::move(local_indices),
                    });
                }
            }
        }
        if (auto rt_res = m_impl->rt_scene.build_static(rt_in); !rt_res) {
            log::warn("RtScene::build_static failed ({}); RT pipeline features will be unavailable for this map",
                      rt_res.error().message);
        }
    }

    // Copy VFS-loaded Source color_correction 32^3 .raw LUT bytes (if present).
    m_impl->scene_cc_raw_lut = scene.color_correction_raw_lut;
    m_impl->exposure_needs_reset = true;
    m_impl->froxel_history_reset_pending = true;
    m_impl->has_prev_frame_camera = false;
    m_impl->has_scene = true;
    m_impl->ensure_lut_texture();
    m_initial_camera = scene.initial_camera;

    m_impl->rhi->trim_upload_staging();
    m_stats.total_batches = static_cast<uint32_t>(upload_batches.size() + scene.prop_batches.size());
    m_stats.uploaded_textures = uploaded_count;
    m_stats.uploaded_cubemaps = uploaded_cubemaps;
    log::info("Uploaded scene '{}' to GPU: {} textures, {} cubemaps, {} sprites, {} water batches ({} merged -> {}), "
              "{} materials, {} world batches, {} prop batches ({} vhv, {} bumped faces), lightmap={}x{}",
              scene.map_name, uploaded_count, uploaded_cubemaps, scene.sprites.size(), scene.water_batch_count,
              merged_water_before, merged_water_after, m_impl->gpu_materials.size(), upload_batches.size(),
              scene.prop_batches.size(), scene.static_prop_vhv_count, scene.bumped_lightmap_face_count,
              scene.lightmap_atlas.width, scene.lightmap_atlas.height);
    return {};
}

void WorldRenderer::unload_scene() {
    if (!m_impl) return;
    m_impl->destroy_scene_resources();
    m_impl->froxel_history_reset_pending = true;
    m_impl->has_prev_frame_camera = false;
    m_initial_camera.reset();
    m_stats = {};
}

namespace {

glm::mat4 build_spot_shadow_matrix(const glm::vec3& origin, const glm::vec3& spot_dir, float radius,
                                   uint32_t packed_spot_dots) noexcept {
    const float stop_dot2 = scene::half_to_float(static_cast<uint16_t>((packed_spot_dots >> 16u) & 0xFFFFu));
    const float clamped_cos = std::clamp(stop_dot2, 0.1f, 0.995f);
    const float fov_rad = std::clamp(2.0f * std::acos(clamped_cos), glm::radians(15.0f), glm::radians(140.0f));
    const glm::vec3 dir_n = (glm::length(spot_dir) > 1e-4f) ? glm::normalize(spot_dir) : glm::vec3(0.0f, 0.0f, -1.0f);
    const glm::vec3 up_ref = (std::abs(dir_n.z) > 0.95f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
    const float far_p = std::max(radius, 64.0f);
    const glm::mat4 view = glm::lookAtRH(origin, origin + dir_n * far_p, up_ref);
    const glm::mat4 proj = glm::perspectiveRH_ZO(fov_rad, 1.0f, 8.0f, far_p);
    return proj * view;
}

} // namespace

VoidResult WorldRenderer::record_frame(VkCommandBuffer cmd, const RenderTargetView& target, const CameraParams& camera,
                                       float exposure, std::span<const DynamicDrawTransform> dynamic_transforms,
                                       const FrameGpuQuery* gpu_query, const AtmosphereParams* atmosphere) {

    const auto t_rec_start = std::chrono::steady_clock::now();

    if (!m_impl || !m_impl->rhi || !m_impl->tonemap_pipe.is_valid()) {
        return make_error(ErrorCode::Internal, "WorldRenderer is not initialized");
    }
    if (cmd == VK_NULL_HANDLE || target.image == VK_NULL_HANDLE || target.view == VK_NULL_HANDLE || target.width == 0 ||
        target.height == 0) {
        return make_error(ErrorCode::InvalidFormat, "record_frame received an invalid command buffer or target");
    }
    if (m_impl->target_width == 0 || m_impl->target_height == 0) {
        return make_error(ErrorCode::Internal,
                          "Renderer targets are not allocated (0x0); call resize_targets() before record_frame()");
    }

    auto* rhi = m_impl->rhi;
    m_impl->draw_ring_slot = (m_impl->draw_ring_slot + 1u) % k_draw_ring_slots;
    m_impl->world_draw_cursor = 0u;
    m_impl->prop_draw_cursor = 0u;
    m_impl->indirect_cmd_cursor = 0u;
    const uint32_t rw = m_impl->target_width;
    const uint32_t rh = m_impl->target_height;
    const bool use_msaa = (m_impl->active_samples != rhi::SampleCount::Count1);
    const GraphicsConfig& gfx = m_impl->graphics;
    const bool simple_water = (gfx.water_detail == WaterDetail::Simple);
    const bool ov_static_vol_early = m_impl->map_override ? m_impl->map_override->enable_static_light_volumetrics : true;
    const bool clustered_lights_enabled =
        (gfx.lighting_detail == QualityLevel::High) ||
        (gfx.volumetric_quality == VolumetricQuality::Froxel && ov_static_vol_early);

    const auto hdr_msaa = use_msaa ? rhi->get_vk_texture(m_impl->hdr_msaa_tex) : rhi::vk::VkTextureInfo{};
    const auto hdr_resolve = rhi->get_vk_texture(m_impl->hdr_resolve_tex);
    const auto depth_msaa = rhi->get_vk_texture(m_impl->depth_msaa_tex);
    if ((use_msaa && hdr_msaa.image == VK_NULL_HANDLE) || hdr_resolve.image == VK_NULL_HANDLE ||
        depth_msaa.image == VK_NULL_HANDLE) {
        return make_error(ErrorCode::Internal, "Renderer offscreen targets are not allocated");
    }

    const float aspect = static_cast<float>(rw) / static_cast<float>(rh);
    const math::BasisVectors basis = math::qangle_to_basis(camera.angles);
    const glm::mat4 world_view = glm::lookAtRH(camera.origin, camera.origin + basis.forward, basis.up);
    const glm::mat4 world_proj = math::make_perspective_vulkan_zo(camera.fov43, aspect, camera.z_near, camera.z_far);
    const glm::mat4 world_view_proj = world_proj * world_view;

    // Rotation-only matrix for 2D skybox
    const glm::mat4 sky2d_view = glm::lookAtRH(glm::vec3(0.0f), basis.forward, basis.up);
    const glm::mat4 sky2d_proj = math::make_perspective_vulkan_zo(camera.fov43, aspect, 0.1f, 10.0f);
    const glm::mat4 sky2d_view_proj = sky2d_proj * sky2d_view;

    // Optional 3D skybox matrix (scaled by sky_camera.scale)
    glm::mat4 sky3d_view(1.0f);
    glm::mat4 sky3d_proj(1.0f);
    glm::mat4 sky3d_view_proj(1.0f);
    glm::vec3 sky_cam_pos(0.0f);
    float sky_scale = 16.0f;
    scene::FrustumPlanes sky3d_frustum{};
    const scene::FrustumPlanes* sky3d_frustum_ptr = nullptr;
    if (m_impl->has_scene && m_impl->cull_scene.skybox_3d.has_value()) {
        const auto& sky3d = *m_impl->cull_scene.skybox_3d;
        sky_scale = (sky3d.scale > 1e-3f) ? sky3d.scale : 16.0f;
        sky_cam_pos = sky3d.origin + (camera.origin / sky_scale);
        sky3d_view = glm::lookAtRH(sky_cam_pos, sky_cam_pos + basis.forward, basis.up);
        sky3d_proj = math::make_perspective_vulkan_zo(camera.fov43, aspect, 1.0f, 16384.0f);
        sky3d_view_proj = sky3d_proj * sky3d_view;
        sky3d_frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(sky3d_view_proj);
        sky3d_frustum_ptr = &sky3d_frustum;
    }

    const scene::FrustumPlanes world_frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(world_view_proj);
    auto& vis = m_impl->scratch_vis;
    vis.sky3d_opaque.clear();
    vis.sky3d_alpha_test.clear();
    vis.sky3d_translucent.clear();
    vis.world_opaque.clear();
    vis.world_alpha_test.clear();
    vis.world_translucent.clear();
    auto& sky3d_water = m_impl->scratch_sky3d_water;
    auto& world_water = m_impl->scratch_world_water;
    auto& sky3d_sprites = m_impl->scratch_sky3d_sprites;
    auto& world_sprites = m_impl->scratch_world_sprites;
    auto& sky3d_prop_opaque = m_impl->scratch_sky3d_prop_opaque;
    auto& sky3d_prop_alpha_test = m_impl->scratch_sky3d_prop_alpha_test;
    auto& sky3d_prop_translucent = m_impl->scratch_sky3d_prop_translucent;
    auto& world_prop_opaque = m_impl->scratch_world_prop_opaque;
    auto& world_prop_alpha_test = m_impl->scratch_world_prop_alpha_test;
    auto& world_prop_translucent = m_impl->scratch_world_prop_translucent;
    sky3d_water.clear();
    world_water.clear();
    sky3d_sprites.clear();
    world_sprites.clear();
    sky3d_prop_opaque.clear();
    sky3d_prop_alpha_test.clear();
    sky3d_prop_translucent.clear();
    world_prop_opaque.clear();
    world_prop_alpha_test.clear();
    world_prop_translucent.clear();

    auto prop_culled_by_model_detail = [&](bool is_sky3d, bool is_dynamic, const glm::vec3& b_min,
                                           const glm::vec3& b_max) noexcept -> bool {
        if (gfx.model_detail == QualityLevel::High) return false;
        const glm::vec3 half_ext = 0.5f * (b_max - b_min);
        const float radius_sq = glm::dot(half_ext, half_ext);
        if (is_sky3d) {
            return (gfx.model_detail == QualityLevel::Low) && (radius_sq < (24.0f * 24.0f));
        }
        const glm::vec3 center = 0.5f * (b_min + b_max);
        const glm::vec3 delta = center - camera.origin;
        const float dist_sq = glm::dot(delta, delta);
        if (gfx.model_detail == QualityLevel::Low) {
            const float max_d =
                is_dynamic ? 3072.0f
                           : (radius_sq < (32.0f * 32.0f) ? 768.0f : (radius_sq < (96.0f * 96.0f) ? 2048.0f : 4096.0f));
            return dist_sq > max_d * max_d;
        }
        if (!is_dynamic) {
            if (radius_sq < (24.0f * 24.0f) && dist_sq > (1536.0f * 1536.0f)) return true;
            if (radius_sq < (64.0f * 64.0f) && dist_sq > (3072.0f * 3072.0f)) return true;
        }
        return false;
    };

    if (m_impl->has_scene) {
        const auto& cs = m_impl->cull_scene;
        const int32_t cam_cluster = camera.debug_no_pvs ? -1 : cs.find_cluster_for_point(camera.origin);
        const bool use_pvs = !camera.debug_no_pvs && cam_cluster >= 0 && !cs.visibility.is_empty();

        // Collect static world batches via SoA SIMD frustum culling (zero try_get/allocations per frame).
        auto& cull_bits = m_impl->scratch_cull_bits;
        if (cs.skybox_3d.has_value() && !camera.debug_no_sky3d && m_impl->static_sky3d_world_cull.size() > 0) {
            const auto& soa = m_impl->static_sky3d_world_cull;
            soa.cull(sky3d_frustum_ptr, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const entt::entity ent = soa.entities[idx];
                const uint8_t kind = soa.pass_kind[idx];
                if (kind == 3u)
                    sky3d_water.push_back(ent);
                else if (kind == 0u)
                    vis.sky3d_opaque.push_back(ent);
                else if (kind == 1u)
                    vis.sky3d_alpha_test.push_back(ent);
                else
                    vis.sky3d_translucent.push_back(ent);
            });
        }
        if (m_impl->static_world_cull.size() > 0) {
            const auto& soa = m_impl->static_world_cull;
            soa.cull(&world_frustum, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const int32_t cl = soa.cluster[idx];
                if (use_pvs && cl >= 0 && !cs.visibility.is_cluster_visible(cam_cluster, cl)) return;
                const entt::entity ent = soa.entities[idx];
                const uint8_t kind = soa.pass_kind[idx];
                if (kind == 3u)
                    world_water.push_back(ent);
                else if (kind == 0u)
                    vis.world_opaque.push_back(ent);
                else if (kind == 1u)
                    vis.world_alpha_test.push_back(ent);
                else
                    vis.world_translucent.push_back(ent);
            });
        }

        // Restore only previously modified dynamic entity components, then apply current SimWorld snapshot.
        for (entt::entity state_ent : m_impl->dirty_dynamic_entities) {
            auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(state_ent);
            const auto& def = m_impl->render_registry.get<DynamicEntityDefaultsComponent>(state_ent);
            st.active_model = def.default_model;
            st.active_pos = def.default_pos;
            st.active_quat = def.default_quat;
            st.active_visible = def.default_visible;
            st.active_body_group = def.default_body_group;
            st.dirty = false;
        }
        m_impl->dirty_dynamic_entities.clear();
        for (const auto& dt : dynamic_transforms) {
            entt::entity state_ent = m_impl->dynamic_entity_map.find(dt.entity_id);
            if (state_ent == entt::null) {
                // On-demand runtime NPC clone instantiation (M10 npc_template_maker):
                // reuses template's GPU skinned mesh batches & skeleton with zero extra VRAM.
                if (dt.visible && dt.template_entity_id != scene::k_invalid_index) {
                    const entt::entity tpl_state_ent = m_impl->dynamic_entity_map.find(dt.template_entity_id);
                    const auto tpl_batch_it = m_impl->template_prop_batches.find(dt.template_entity_id);
                    if (tpl_state_ent != entt::null && tpl_batch_it != m_impl->template_prop_batches.end()) {
                        const DynamicEntityStateComponent tpl_st =
                            m_impl->render_registry.get<DynamicEntityStateComponent>(tpl_state_ent);
                        const DynamicEntityDefaultsComponent tpl_def =
                            m_impl->render_registry.get<DynamicEntityDefaultsComponent>(tpl_state_ent);
                        const entt::entity clone_state = m_impl->render_registry.create();
                        DynamicEntityStateComponent cst = tpl_st;
                        cst.entity_id = dt.entity_id;
                        cst.active_visible = false;
                        cst.dirty = false;
                        DynamicEntityDefaultsComponent cdef = tpl_def;
                        cdef.default_visible = false;
                        m_impl->render_registry.emplace<DynamicEntityStateComponent>(clone_state, cst);
                        m_impl->render_registry.emplace<DynamicEntityDefaultsComponent>(clone_state, cdef);
                        m_impl->dynamic_entity_map.set(dt.entity_id, clone_state);
                        state_ent = clone_state;

                        auto& clone_vec = m_impl->dynamic_clone_batches[dt.entity_id];
                        clone_vec.reserve(tpl_batch_it->second.size());
                        for (entt::entity src_batch_ent : tpl_batch_it->second) {
                            if (!m_impl->render_registry.valid(src_batch_ent)) continue;
                            const auto src_pc = m_impl->render_registry.get<RenderPropBatchComponent>(src_batch_ent);
                            const auto src_cb = m_impl->render_registry.get<CullBoundsComponent>(src_batch_ent);
                            const auto* src_eye =
                                m_impl->render_registry.try_get<RenderPropEyeComponent>(src_batch_ent);
                            const entt::entity clone_batch = m_impl->render_registry.create();
                            m_impl->render_registry.emplace<RenderPropBatchComponent>(clone_batch, src_pc);
                            if (src_eye) {
                                m_impl->render_registry.emplace<RenderPropEyeComponent>(clone_batch, *src_eye);
                            }
                            m_impl->render_registry.emplace<CullBoundsComponent>(clone_batch, src_cb);
                            m_impl->render_registry.emplace<DynamicEntityLinkComponent>(clone_batch, clone_state);
                            clone_vec.push_back(clone_batch);
                        }
                    }
                }
            }
            if (state_ent == entt::null) continue;
            auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(state_ent);
            st.active_model = dt.model_matrix;
            st.active_visible = dt.visible;
            st.active_body_group = dt.body_group;
            if (dt.visible) {
                const glm::quat q = glm::quat_cast(glm::mat3(dt.model_matrix));
                const float q_len2 = glm::dot(q, q);
                const glm::quat q_norm =
                    (q_len2 > 1e-12f) ? (q * (1.0f / std::sqrt(q_len2))) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
                st.active_pos = glm::vec3(dt.model_matrix[3]);
                st.active_quat = glm::vec4(q_norm.x, q_norm.y, q_norm.z, q_norm.w);
            }
            if (!st.dirty) {
                st.dirty = true;
                m_impl->dirty_dynamic_entities.push_back(state_ent);
            }
        }

        // Reclaim despawned runtime NPC clones so RenderRegistry stays bounded over 24h+ soaks.
        if (!m_impl->dynamic_clone_batches.empty()) {
            bool any_removed = false;
            for (auto cl_it = m_impl->dynamic_clone_batches.begin(); cl_it != m_impl->dynamic_clone_batches.end();) {
                const uint32_t clone_id = cl_it->first;
                const entt::entity st_ent = m_impl->dynamic_entity_map.find(clone_id);
                bool keep = false;
                if (st_ent != entt::null && m_impl->render_registry.valid(st_ent)) {
                    const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(st_ent);
                    keep = st.dirty && st.active_visible;
                }
                if (keep) {
                    ++cl_it;
                } else {
                    for (entt::entity b_ent : cl_it->second) {
                        if (m_impl->render_registry.valid(b_ent)) {
                            m_impl->render_registry.destroy(b_ent);
                        }
                    }
                    if (st_ent != entt::null) {
                        if (m_impl->render_registry.valid(st_ent)) {
                            m_impl->render_registry.destroy(st_ent);
                        }
                        m_impl->dynamic_entity_map.erase(clone_id);
                        any_removed = true;
                    }
                    cl_it = m_impl->dynamic_clone_batches.erase(cl_it);
                }
            }
            if (any_removed) {
                std::erase_if(m_impl->dirty_dynamic_entities,
                              [&](entt::entity e) { return !m_impl->render_registry.valid(e); });
            }
        }

        // Collect visible dynamic brush entity batches via pure EnTT RenderRegistry (world-space AABB culling)
        auto dyn_world_view =
            m_impl->render_registry
                .view<const RenderWorldBatchComponent, const CullBoundsComponent, const DynamicEntityLinkComponent>();
        for (auto [ent, b, cb, link] : dyn_world_view.each()) {
            if (b.index_count == 0 || link.state_entity == entt::null) continue;
            const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(link.state_entity);
            if (!st.active_visible) continue;
            glm::vec3 w_min{}, w_max{};
            math::transform_aabb(st.active_model, cb.bounds_min, cb.bounds_max, w_min, w_max);
            if (cb.is_3d_skybox) {
                if (camera.debug_no_sky3d) continue;
                if (sky3d_frustum_ptr && !sky3d_frustum_ptr->intersects_aabb(w_min, w_max)) continue;
                if (b.is_water)
                    sky3d_water.push_back(ent);
                else if (b.pass_kind == scene::RenderPassKind::Opaque)
                    vis.sky3d_opaque.push_back(ent);
                else if (b.pass_kind == scene::RenderPassKind::AlphaTest)
                    vis.sky3d_alpha_test.push_back(ent);
                else
                    vis.sky3d_translucent.push_back(ent);
            } else {
                if (!world_frustum.intersects_aabb(w_min, w_max)) continue;
                if (b.is_water)
                    world_water.push_back(ent);
                else if (b.pass_kind == scene::RenderPassKind::Opaque)
                    vis.world_opaque.push_back(ent);
                else if (b.pass_kind == scene::RenderPassKind::AlphaTest)
                    vis.world_alpha_test.push_back(ent);
                else
                    vis.world_translucent.push_back(ent);
            }
        }

        // Collect visible static prop batches via SoA SIMD frustum culling (no try_get<DynamicEntityLinkComponent>).
        if (!camera.debug_no_sky3d && m_impl->static_sky3d_prop_cull.size() > 0) {
            const auto& soa = m_impl->static_sky3d_prop_cull;
            soa.cull(sky3d_frustum_ptr, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const glm::vec3 b_min(soa.bounds.min_x[idx], soa.bounds.min_y[idx], soa.bounds.min_z[idx]);
                const glm::vec3 b_max(soa.bounds.max_x[idx], soa.bounds.max_y[idx], soa.bounds.max_z[idx]);
                if (prop_culled_by_model_detail(true, false, b_min, b_max)) return;
                const entt::entity ent = soa.entities[idx];
                const uint8_t kind = soa.pass_kind[idx];
                if (kind == 0u)
                    sky3d_prop_opaque.push_back(ent);
                else if (kind == 1u)
                    sky3d_prop_alpha_test.push_back(ent);
                else if (gfx.particle_detail != QualityLevel::Low)
                    sky3d_prop_translucent.push_back(ent);
            });
        }
        if (m_impl->static_prop_cull.size() > 0) {
            const auto& soa = m_impl->static_prop_cull;
            soa.cull(&world_frustum, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const int32_t cl = soa.cluster[idx];
                if (use_pvs && cl >= 0 && !cs.visibility.is_cluster_visible(cam_cluster, cl)) return;
                const glm::vec3 b_min(soa.bounds.min_x[idx], soa.bounds.min_y[idx], soa.bounds.min_z[idx]);
                const glm::vec3 b_max(soa.bounds.max_x[idx], soa.bounds.max_y[idx], soa.bounds.max_z[idx]);
                if (prop_culled_by_model_detail(false, false, b_min, b_max)) return;
                const entt::entity ent = soa.entities[idx];
                const uint8_t kind = soa.pass_kind[idx];
                if (kind == 0u)
                    world_prop_opaque.push_back(ent);
                else if (kind == 1u)
                    world_prop_alpha_test.push_back(ent);
                else
                    world_prop_translucent.push_back(ent);
            });
        }
        // Collect visible dynamic prop batches via dedicated DynamicEntityLinkComponent view.
        auto dyn_prop_view =
            m_impl->render_registry
                .view<const RenderPropBatchComponent, const CullBoundsComponent, const DynamicEntityLinkComponent>();
        for (auto [ent, pb, cb, link] : dyn_prop_view.each()) {
            if (pb.index_count == 0 || link.state_entity == entt::null) continue;
            const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(link.state_entity);
            if (!st.active_visible) continue;
            if (pb.body_part_index != scene::k_invalid_index && pb.body_part_model_count > 1u &&
                pb.body_part_base > 0u) {
                const uint32_t active_sub = (st.active_body_group / pb.body_part_base) % pb.body_part_model_count;
                if (active_sub != pb.sub_model_index) continue;
            }
            glm::vec3 b_min = cb.bounds_min;
            glm::vec3 b_max = cb.bounds_max;
            math::transform_aabb(st.active_model, cb.bounds_min, cb.bounds_max, b_min, b_max);
            if (cb.is_3d_skybox) {
                if (camera.debug_no_sky3d || prop_culled_by_model_detail(true, true, b_min, b_max)) continue;
                if (sky3d_frustum_ptr && !sky3d_frustum_ptr->intersects_aabb(b_min, b_max)) continue;
                if (pb.pass_kind == scene::RenderPassKind::Opaque)
                    sky3d_prop_opaque.push_back(ent);
                else if (pb.pass_kind == scene::RenderPassKind::AlphaTest)
                    sky3d_prop_alpha_test.push_back(ent);
                else if (gfx.particle_detail != QualityLevel::Low)
                    sky3d_prop_translucent.push_back(ent);
            } else {
                if (prop_culled_by_model_detail(false, true, b_min, b_max)) continue;
                if (!world_frustum.intersects_aabb(b_min, b_max)) continue;
                if (pb.pass_kind == scene::RenderPassKind::Opaque)
                    world_prop_opaque.push_back(ent);
                else if (pb.pass_kind == scene::RenderPassKind::AlphaTest)
                    world_prop_alpha_test.push_back(ent);
                else
                    world_prop_translucent.push_back(ent);
            }
        }

        if (gfx.particle_detail == QualityLevel::Low) {
            vis.sky3d_translucent.clear();
        }

        // Update dynamic env_sprite states and collect visible sprites via pure EnTT RenderRegistry
        for (entt::entity sp_ent : m_impl->dirty_sprites) {
            auto& sc = m_impl->render_registry.get<RenderSpriteComponent>(sp_ent);
            sc.active_pos = sc.default_pos;
            sc.active_color = sc.default_color;
            sc.active_alpha = sc.default_alpha;
            sc.active_scale = sc.default_scale;
            sc.active_visible = sc.default_visible;
            sc.active_render_mode = sc.default_render_mode;
            sc.dirty = false;
        }
        m_impl->dirty_sprites.clear();
        if (atmosphere && !atmosphere->sprites.empty()) {
            for (const auto& ds : atmosphere->sprites) {
                const auto it = m_impl->sprite_entity_map.find(ds.entity_id);
                if (it == m_impl->sprite_entity_map.end()) continue;
                auto& sc = m_impl->render_registry.get<RenderSpriteComponent>(it->second);
                sc.active_pos = ds.world_pos;
                sc.active_color = ds.color;
                sc.active_alpha = ds.alpha;
                sc.active_scale = ds.scale;
                sc.active_visible = ds.visible;
                sc.active_render_mode = ds.render_mode;
                if (!sc.dirty) {
                    sc.dirty = true;
                    m_impl->dirty_sprites.push_back(it->second);
                }
            }
        }
        if (gfx.particle_detail != QualityLevel::Low) {
            auto sprite_view = m_impl->render_registry.view<const RenderSpriteComponent, const CullBoundsComponent>();
            for (auto [ent, sc, cb] : sprite_view.each()) {
                if (!sc.active_visible || sc.active_alpha <= 1e-4f || sc.active_scale <= 1e-4f) continue;
                const float rad = 0.5f * std::max(sc.base_width, sc.base_height) * sc.active_scale;
                const glm::vec3 s_min = sc.active_pos - glm::vec3(rad);
                const glm::vec3 s_max = sc.active_pos + glm::vec3(rad);
                if (cb.is_3d_skybox) {
                    if (camera.debug_no_sky3d) continue;
                    if (sky3d_frustum_ptr && !sky3d_frustum_ptr->intersects_aabb(s_min, s_max)) continue;
                    sky3d_sprites.push_back(ent);
                } else {
                    if (use_pvs && cb.cluster >= 0 && !cs.visibility.is_cluster_visible(cam_cluster, cb.cluster))
                        continue;
                    if (gfx.particle_detail == QualityLevel::Medium) {
                        const glm::vec3 delta = sc.active_pos - camera.origin;
                        if (glm::dot(delta, delta) > (2048.0f * 2048.0f)) continue;
                    }
                    if (!world_frustum.intersects_aabb(s_min, s_max)) continue;
                    world_sprites.push_back(ent);
                }
            }
        }
    }

    const bool has_sky3d_draws =
        !camera.debug_no_sky3d && m_impl->has_scene &&
        (!vis.sky3d_opaque.empty() || !vis.sky3d_alpha_test.empty() || !vis.sky3d_translucent.empty() ||
         !sky3d_water.empty() || !sky3d_sprites.empty() || !sky3d_prop_opaque.empty() ||
         !sky3d_prop_alpha_test.empty() || !sky3d_prop_translucent.empty());
    const float world_max_depth = has_sky3d_draws ? 0.899f : 1.0f;

    const auto hdr_refract =
        m_impl->hdr_refract_tex.is_valid() ? rhi->get_vk_texture(m_impl->hdr_refract_tex) : rhi::vk::VkTextureInfo{};
    const auto refl_color =
        m_impl->refl_color_tex.is_valid() ? rhi->get_vk_texture(m_impl->refl_color_tex) : rhi::vk::VkTextureInfo{};
    const auto refl_depth =
        m_impl->refl_depth_tex.is_valid() ? rhi->get_vk_texture(m_impl->refl_depth_tex) : rhi::vk::VkTextureInfo{};
    const bool has_water_draws = m_impl->has_scene && (!world_water.empty() || !sky3d_water.empty()) &&
                                 (simple_water || hdr_refract.image != VK_NULL_HANDLE);
    const bool need_water_refract = has_water_draws && !simple_water && hdr_refract.image != VK_NULL_HANDLE;

    // Phase 2: Pick single dominant horizontal above-water plane for planar reflection (skipped when WaterDetail::RayTraced is active on RT hardware).
    const bool skip_planar_for_rt =
        (gfx.water_detail == WaterDetail::RayTraced) && rhi->supports_ray_tracing() && m_impl->rt_scene.has_valid_tlas();
    bool has_planar_refl = false;
    float dominant_plane_z = 0.0f;
    float best_water_area = 1.0f;
    if (has_water_draws && !simple_water && !skip_planar_for_rt && refl_color.image != VK_NULL_HANDLE &&
        refl_depth.image != VK_NULL_HANDLE &&
        m_impl->vk_refl_world_cull_back_pipe != VK_NULL_HANDLE &&
        m_impl->vk_refl_world_no_cull_pipe != VK_NULL_HANDLE && m_impl->vk_refl_prop_cull_back_pipe != VK_NULL_HANDLE &&
        m_impl->vk_refl_prop_no_cull_pipe != VK_NULL_HANDLE && m_impl->vk_refl_skybox_pipe != VK_NULL_HANDLE) {
        for (entt::entity e : world_water) {
            const auto& b = m_impl->render_registry.get<RenderWorldBatchComponent>(e);
            if (!b.is_horizontal_water || b.water_approx_area <= best_water_area) continue;
            float plane_z = b.water_plane_z;
            if (const auto* link = m_impl->render_registry.try_get<DynamicEntityLinkComponent>(e);
                link && link->state_entity != entt::null) {
                plane_z += m_impl->render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_pos.z;
            }
            if (plane_z < camera.origin.z - 1.0f) {
                best_water_area = b.water_approx_area;
                dominant_plane_z = plane_z;
                has_planar_refl = true;
            }
        }
    }

    // Build exact mirrored view-projection matrices (worldView * reflectZ keeps screen X/Y aligned on z=planeZ)
    glm::mat4 refl_view_proj(1.0f);
    glm::mat4 refl_sky2d_view_proj(1.0f);
    glm::mat4 refl_sky3d_view_proj(1.0f);
    auto& refl_world_opaque = m_impl->scratch_refl_world_opaque;
    auto& refl_world_alpha_test = m_impl->scratch_refl_world_alpha_test;
    auto& refl_prop_opaque = m_impl->scratch_refl_prop_opaque;
    auto& refl_prop_alpha_test = m_impl->scratch_refl_prop_alpha_test;
    auto& refl_sky3d_opaque = m_impl->scratch_refl_sky3d_opaque;
    auto& refl_sky3d_alpha_test = m_impl->scratch_refl_sky3d_alpha_test;
    auto& refl_sky3d_prop_opaque = m_impl->scratch_refl_sky3d_prop_opaque;
    auto& refl_sky3d_prop_alpha_test = m_impl->scratch_refl_sky3d_prop_alpha_test;
    refl_world_opaque.clear();
    refl_world_alpha_test.clear();
    refl_prop_opaque.clear();
    refl_prop_alpha_test.clear();
    refl_sky3d_opaque.clear();
    refl_sky3d_alpha_test.clear();
    refl_sky3d_prop_opaque.clear();
    refl_sky3d_prop_alpha_test.clear();

    glm::vec3 refl_cam_pos(camera.origin);
    float refl_sky_plane_z = 0.0f;
    bool has_refl_sky_plane = false;
    if (has_planar_refl) {
        refl_cam_pos = glm::vec3(camera.origin.x, camera.origin.y, 2.0f * dominant_plane_z - camera.origin.z);
        const glm::mat4 refl_mat = make_reflect_z_matrix(dominant_plane_z);
        refl_view_proj = world_proj * (world_view * refl_mat);
        refl_sky2d_view_proj = sky2d_proj * (sky2d_view * make_reflect_z_matrix(0.0f));
        const scene::FrustumPlanes refl_frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(refl_view_proj);

        const auto& cs = m_impl->cull_scene;
        // PVS-cull from the reflected camera cluster when inside valid BSP leaves; fall back to frustum if outside.
        const int32_t refl_cluster = camera.debug_no_pvs ? -1 : cs.find_cluster_for_point(refl_cam_pos);
        const bool use_refl_pvs = !camera.debug_no_pvs && refl_cluster >= 0 && !cs.visibility.is_empty();

        const bool has_sky3d = cs.skybox_3d.has_value() && !camera.debug_no_sky3d;
        scene::FrustumPlanes refl_sky3d_frustum{};
        if (has_sky3d) {
            refl_sky_plane_z = cs.skybox_3d->origin.z + (dominant_plane_z / sky_scale);
            has_refl_sky_plane = true;
            refl_sky3d_view_proj = sky3d_proj * (sky3d_view * make_reflect_z_matrix(refl_sky_plane_z));
            refl_sky3d_frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(refl_sky3d_view_proj);
        }

        // Cull static world batches for reflection pass via SoA SIMD frustum culling.
        auto& cull_bits = m_impl->scratch_cull_bits;
        if (has_sky3d && m_impl->static_sky3d_world_cull.size() > 0) {
            const auto& soa = m_impl->static_sky3d_world_cull;
            soa.cull(&refl_sky3d_frustum, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const uint8_t kind = soa.pass_kind[idx];
                if (kind > 1u || soa.bounds.max_z[idx] < refl_sky_plane_z - 2.0f) return;
                if (kind == 0u)
                    refl_sky3d_opaque.push_back(soa.entities[idx]);
                else
                    refl_sky3d_alpha_test.push_back(soa.entities[idx]);
            });
        }
        if (m_impl->static_world_cull.size() > 0) {
            const auto& soa = m_impl->static_world_cull;
            soa.cull(&refl_frustum, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const uint8_t kind = soa.pass_kind[idx];
                if (kind > 1u || soa.bounds.max_z[idx] < dominant_plane_z - 2.0f) return;
                const int32_t cl = soa.cluster[idx];
                if (use_refl_pvs && cl >= 0 && !cs.visibility.is_cluster_visible(refl_cluster, cl)) return;
                if (kind == 0u)
                    refl_world_opaque.push_back(soa.entities[idx]);
                else
                    refl_world_alpha_test.push_back(soa.entities[idx]);
            });
        }
        auto refl_dyn_world_view =
            m_impl->render_registry
                .view<const RenderWorldBatchComponent, const CullBoundsComponent, const DynamicEntityLinkComponent>();
        for (auto [ent, b, cb, link] : refl_dyn_world_view.each()) {
            if (b.index_count == 0 || b.is_water || b.pass_kind == scene::RenderPassKind::Translucent ||
                link.state_entity == entt::null) {
                continue;
            }
            const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(link.state_entity);
            if (!st.active_visible) continue;
            glm::vec3 b_min = cb.bounds_min;
            glm::vec3 b_max = cb.bounds_max;
            math::transform_aabb(st.active_model, cb.bounds_min, cb.bounds_max, b_min, b_max);
            if (cb.is_3d_skybox) {
                if (!has_sky3d || !refl_sky3d_frustum.intersects_aabb(b_min, b_max)) continue;
                if (b_max.z < refl_sky_plane_z - 2.0f) continue;
                if (b.pass_kind == scene::RenderPassKind::Opaque)
                    refl_sky3d_opaque.push_back(ent);
                else
                    refl_sky3d_alpha_test.push_back(ent);
            } else {
                if (b_max.z < dominant_plane_z - 2.0f) continue;
                if (!refl_frustum.intersects_aabb(b_min, b_max)) continue;
                if (b.pass_kind == scene::RenderPassKind::Opaque)
                    refl_world_opaque.push_back(ent);
                else
                    refl_world_alpha_test.push_back(ent);
            }
        }
        if (gfx.water_detail == WaterDetail::ReflectAll ||
            (gfx.water_detail == WaterDetail::RayTraced && !rhi->supports_ray_tracing())) {
            if (has_sky3d && m_impl->static_sky3d_prop_cull.size() > 0) {
                const auto& soa = m_impl->static_sky3d_prop_cull;
                soa.cull(&refl_sky3d_frustum, cull_bits);
                soa.for_each_visible(cull_bits, [&](size_t idx) {
                    const uint8_t kind = soa.pass_kind[idx];
                    if (kind > 1u || soa.bounds.max_z[idx] < refl_sky_plane_z - 2.0f) return;
                    const glm::vec3 b_min(soa.bounds.min_x[idx], soa.bounds.min_y[idx], soa.bounds.min_z[idx]);
                    const glm::vec3 b_max(soa.bounds.max_x[idx], soa.bounds.max_y[idx], soa.bounds.max_z[idx]);
                    if (prop_culled_by_model_detail(true, false, b_min, b_max)) return;
                    if (kind == 0u)
                        refl_sky3d_prop_opaque.push_back(soa.entities[idx]);
                    else
                        refl_sky3d_prop_alpha_test.push_back(soa.entities[idx]);
                });
            }
            if (m_impl->static_prop_cull.size() > 0) {
                const auto& soa = m_impl->static_prop_cull;
                soa.cull(&refl_frustum, cull_bits);
                soa.for_each_visible(cull_bits, [&](size_t idx) {
                    const uint8_t kind = soa.pass_kind[idx];
                    if (kind > 1u || soa.bounds.max_z[idx] < dominant_plane_z - 2.0f) return;
                    const int32_t cl = soa.cluster[idx];
                    if (use_refl_pvs && cl >= 0 && !cs.visibility.is_cluster_visible(refl_cluster, cl)) return;
                    const glm::vec3 b_min(soa.bounds.min_x[idx], soa.bounds.min_y[idx], soa.bounds.min_z[idx]);
                    const glm::vec3 b_max(soa.bounds.max_x[idx], soa.bounds.max_y[idx], soa.bounds.max_z[idx]);
                    if (prop_culled_by_model_detail(false, false, b_min, b_max)) return;
                    if (kind == 0u)
                        refl_prop_opaque.push_back(soa.entities[idx]);
                    else
                        refl_prop_alpha_test.push_back(soa.entities[idx]);
                });
            }
            auto refl_dyn_prop_view =
                m_impl->render_registry
                    .view<const RenderPropBatchComponent, const CullBoundsComponent, const DynamicEntityLinkComponent>();
            for (auto [ent, pb, cb, link] : refl_dyn_prop_view.each()) {
                if (pb.index_count == 0 || pb.pass_kind == scene::RenderPassKind::Translucent ||
                    link.state_entity == entt::null) {
                    continue;
                }
                const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(link.state_entity);
                if (!st.active_visible) continue;
                if (pb.body_part_index != scene::k_invalid_index && pb.body_part_model_count > 1u &&
                    pb.body_part_base > 0u) {
                    const uint32_t active_sub =
                        (st.active_body_group / pb.body_part_base) % pb.body_part_model_count;
                    if (active_sub != pb.sub_model_index) continue;
                }
                glm::vec3 b_min = cb.bounds_min;
                glm::vec3 b_max = cb.bounds_max;
                math::transform_aabb(st.active_model, cb.bounds_min, cb.bounds_max, b_min, b_max);
                if (cb.is_3d_skybox) {
                    if (!has_sky3d || prop_culled_by_model_detail(true, true, b_min, b_max) ||
                        !refl_sky3d_frustum.intersects_aabb(b_min, b_max))
                        continue;
                    if (b_max.z < refl_sky_plane_z - 2.0f) continue;
                    if (pb.pass_kind == scene::RenderPassKind::Opaque)
                        refl_sky3d_prop_opaque.push_back(ent);
                    else
                        refl_sky3d_prop_alpha_test.push_back(ent);
                } else {
                    if (b_max.z < dominant_plane_z - 2.0f) continue;
                    if (prop_culled_by_model_detail(false, true, b_min, b_max)) continue;
                    if (!refl_frustum.intersects_aabb(b_min, b_max)) continue;
                    if (pb.pass_kind == scene::RenderPassKind::Opaque)
                        refl_prop_opaque.push_back(ent);
                    else
                        refl_prop_alpha_test.push_back(ent);
                }
            }
        }
    }

    // Assemble GPU clustered light buffer:
    //   [0 .. nonBakedCount)             = dynamic non-baked point/spot lights (never truncated by >1024 baked lights)
    //   [nonBakedCount .. dirOffset)     = baked static point/spot lights (skipped immediately by world/water shaders)
    //   [dirOffset .. dirOffset+dirCnt)  = directional lights (evaluated globally)
    auto& gpu_lights = m_impl->scratch_gpu_lights;
    auto& dir_lights = m_impl->scratch_dir_lights;
    gpu_lights.clear();
    dir_lights.clear();
    std::vector<uint32_t> light_cookie_bindless;
    uint32_t non_baked_point_spot_count = 0u;
    if (m_impl->has_scene) {
        auto push_light = [&](const glm::vec3& pos, const glm::vec3& dir, const glm::vec3& linear_color,
                              float intensity, float radius, uint8_t kind, uint32_t flags, float c_attn, float l_attn,
                              float q_attn, float stop_dot, float stop_dot2, bool count_non_baked) {
            if ((flags & ecs::k_light_flag_enabled) == 0u || intensity <= 1e-5f) return;
            GpuLightDataGpu gl{};
            gl.position = (kind == k_light_type_directional) ? dir : pos;
            gl.radius = (kind == k_light_type_directional) ? 0.0f : radius;
            gl.color = linear_color * intensity;
            gl.type = static_cast<uint32_t>(kind);
            gl.spot_dir = dir;
            gl.flags = flags;
            gl.constant_attn = c_attn;
            gl.linear_attn = l_attn;
            gl.quadratic_attn = q_attn;
            gl.packed_spot_dots = pack_half2(stop_dot, stop_dot2);
            if (kind == k_light_type_directional) {
                if (dir_lights.size() < k_max_directional_lights) {
                    dir_lights.push_back(gl);
                }
            } else if (gpu_lights.size() < k_max_gpu_lights) {
                gpu_lights.push_back(gl);
                if (count_non_baked) {
                    non_baked_point_spot_count += 1u;
                }
            }
        };

        if (atmosphere && atmosphere->has_lights_override) {
            // Partition non-baked lights first so [0 .. non_baked_point_spot_count) is strictly non-baked.
            for (const auto& dl : atmosphere->lights) {
                if ((dl.flags & ecs::k_light_flag_baked_in_lightmap) != 0u) continue;
                push_light(dl.position, dl.direction, dl.linear_color, dl.intensity, dl.radius, dl.kind, dl.flags,
                           dl.constant_attn, dl.linear_attn, dl.quadratic_attn, dl.stop_dot, dl.stop_dot2, true);
            }
            for (const auto& dl : atmosphere->lights) {
                if ((dl.flags & ecs::k_light_flag_baked_in_lightmap) == 0u) continue;
                push_light(dl.position, dl.direction, dl.linear_color, dl.intensity, dl.radius, dl.kind, dl.flags,
                           dl.constant_attn, dl.linear_attn, dl.quadratic_attn, dl.stop_dot, dl.stop_dot2, false);
            }
        } else {
            auto dyn_light_view = m_impl->render_registry.view<const RenderLightComponent, const DynamicLightTag>();
            for (auto [ent, rl] : dyn_light_view.each()) {
                if (!rl.starts_on || (rl.gpu.flags & ecs::k_light_flag_enabled) == 0u) continue;
                if (rl.is_directional) {
                    if (dir_lights.size() < k_max_directional_lights) dir_lights.push_back(rl.gpu);
                } else if ((rl.gpu.flags & ecs::k_light_flag_baked_in_lightmap) == 0u &&
                           gpu_lights.size() < k_max_gpu_lights) {
                    gpu_lights.push_back(rl.gpu);
                    non_baked_point_spot_count += 1u;
                }
            }
            for (auto [ent, rl] : dyn_light_view.each()) {
                if (!rl.starts_on || (rl.gpu.flags & ecs::k_light_flag_enabled) == 0u || rl.is_directional) continue;
                if ((rl.gpu.flags & ecs::k_light_flag_baked_in_lightmap) != 0u &&
                    gpu_lights.size() < k_max_gpu_lights) {
                    gpu_lights.push_back(rl.gpu);
                }
            }
        }
        // Append env_projectedtexture spotlights BEFORE static_light_view to preserve [0 .. nonBakedCount) invariant.
        light_cookie_bindless.assign(gpu_lights.size(), 0xFFFFu);
        if (!m_impl->projected_textures.empty()) {
            for (const auto& pt : m_impl->projected_textures) {
                if (!pt.starts_on || pt.intensity <= 1e-4f || gpu_lights.size() >= k_max_gpu_lights) continue;
                GpuLightDataGpu gl{};
                gl.position = pt.origin;
                gl.radius = pt.range;
                gl.color = pt.linear_color * pt.intensity;
                gl.type = k_light_type_spot;
                gl.spot_dir = pt.direction;
                gl.flags = ecs::k_light_flag_enabled | ecs::k_light_flag_dynamic | ecs::k_light_flag_projected_tex;
                if (pt.enable_shadows) gl.flags |= ecs::k_light_flag_casts_shadow;
                gl.constant_attn = 0.0f;
                gl.linear_attn = 0.0f;
                gl.quadratic_attn = 1.0f;
                gl.packed_spot_dots = pack_half2(pt.cos_half_inner, pt.cos_half_outer);
                gpu_lights.push_back(gl);
                light_cookie_bindless.push_back(pt.cookie_bindless);
                non_baked_point_spot_count += 1u;
            }
        }
        // Inject optional per-map override extra_lights as non-baked dynamic lights (before static_light_view).
        if (m_impl->map_override.has_value()) {
            for (const auto& xl : m_impl->map_override->extra_lights) {
                const uint32_t kind = static_cast<uint32_t>(xl.kind);
                uint32_t flags = ecs::k_light_flag_enabled | ecs::k_light_flag_dynamic;
                if (xl.casts_shadow) flags |= ecs::k_light_flag_casts_shadow;
                const glm::vec3 dir = (glm::length(xl.direction) > 1e-4f) ? glm::normalize(xl.direction)
                                                                          : glm::vec3(0.0f, 0.0f, -1.0f);
                const float stop_dot = std::cos(glm::radians(std::clamp(xl.inner_cone_deg, 0.0f, 89.0f)));
                const float stop_dot2 = std::cos(glm::radians(std::clamp(xl.outer_cone_deg, 0.0f, 90.0f)));
                const size_t before = gpu_lights.size();
                push_light(xl.origin, dir, math::srgb_to_linear(xl.color_srgb), xl.intensity, xl.radius,
                           static_cast<uint8_t>(kind), flags, 0.0f, 0.0f, 1.0f, stop_dot, stop_dot2, true);
                if (gpu_lights.size() > before) light_cookie_bindless.push_back(0xFFFFu);
            }
        }
        auto static_light_view = m_impl->render_registry.view<const RenderLightComponent, const StaticLightTag>();
        for (auto [ent, rl] : static_light_view.each()) {
            if (!rl.starts_on || (rl.gpu.flags & ecs::k_light_flag_enabled) == 0u) continue;
            if (rl.is_directional) {
                if (dir_lights.size() < k_max_directional_lights) dir_lights.push_back(rl.gpu);
            } else if (gpu_lights.size() < k_max_gpu_lights) {
                gpu_lights.push_back(rl.gpu);
                light_cookie_bindless.push_back(0xFFFFu);
            }
        }
    }
    if (!clustered_lights_enabled) {
        // Low / Medium Lighting: upload directional lights only (dirOffset = 0, nonBaked = 0)
        // so hero NPCs/props keep directional sunlight while skipping cluster_build & cluster_cull.
        gpu_lights.clear();
        non_baked_point_spot_count = 0u;
    }
    const uint32_t max_non_dir = k_max_gpu_lights - static_cast<uint32_t>(dir_lights.size());
    if (gpu_lights.size() > max_non_dir) {
        gpu_lights.resize(max_non_dir);
        non_baked_point_spot_count = std::min(non_baked_point_spot_count, max_non_dir);
    }
    const uint32_t dir_light_offset = static_cast<uint32_t>(gpu_lights.size());
    const uint32_t dir_light_count = static_cast<uint32_t>(dir_lights.size());
    for (const auto& dl : dir_lights) {
        gpu_lights.push_back(dl);
    }
    const uint32_t total_gpu_lights = static_cast<uint32_t>(gpu_lights.size());
    const bool debug_clusters = clustered_lights_enabled && atmosphere && atmosphere->debug_clusters;

    // Resolve active sun parameters (scene sun_light + optional per-map override).
    bool has_active_sun = false;
    glm::vec3 active_sun_dir(0.0f, 0.0f, 1.0f);
    glm::vec3 active_sun_color(1.0f, 0.96f, 0.9f);
    float active_sun_intensity = 0.0f;
    if (m_impl->has_scene && m_impl->cull_scene.sun_light.has_value()) {
        const auto& sun = *m_impl->cull_scene.sun_light;
        active_sun_dir = sun.dir_to_sun;
        active_sun_color = sun.linear_color;
        active_sun_intensity = sun.intensity;
        has_active_sun = (active_sun_intensity > 1e-4f);
    }
    if (m_impl->map_override.has_value()) {
        const auto& ov = *m_impl->map_override;
        if (ov.sun_dir_to_sun.has_value() && glm::length(*ov.sun_dir_to_sun) > 1e-4f) {
            active_sun_dir = glm::normalize(*ov.sun_dir_to_sun);
        }
        if (ov.sun_color_srgb.has_value()) {
            active_sun_color = math::srgb_to_linear(*ov.sun_color_srgb);
        }
        if (ov.sun_intensity.has_value()) {
            active_sun_intensity = *ov.sun_intensity;
            has_active_sun = (active_sun_intensity > 1e-4f);
        }
    }

    // Build shadow atlas slots (sun CSM + top-N deterministic local spot lights) BEFORE uploading fg & lights.
    const bool want_rt_contact = (gfx.shadow_quality == ShadowQuality::RtContact);
    const bool want_rt_water = (gfx.water_detail == WaterDetail::RayTraced);
    const bool want_rt_materials = gfx.rt_material_reflections;
    const bool has_rt_hw = rhi->supports_ray_tracing();
    if ((want_rt_contact || want_rt_water || want_rt_materials) && !has_rt_hw && !m_impl->rt_fallback_warned) {
        log::warn("Hardware RT requested but GPU lacks VK_KHR_ray_tracing_pipeline; falling back to raster/planar/cubemap");
        m_impl->rt_fallback_warned = true;
    }
    const bool effective_rt_contact = want_rt_contact && has_rt_hw;
    const bool effective_ss_contact =
        (gfx.shadow_quality == ShadowQuality::Contact) || (want_rt_contact && !has_rt_hw);
    bool rt_contact_active =
        m_impl->has_scene && has_active_sun && effective_rt_contact && m_impl->rt_scene.has_valid_tlas();
    bool rt_materials_active = m_impl->has_scene && want_rt_materials && has_rt_hw && m_impl->rt_scene.has_valid_tlas();
    bool rt_water_active = m_impl->has_scene && m_impl->scene_has_water && !world_water.empty() && want_rt_water &&
                           has_rt_hw && m_impl->rt_scene.has_valid_tlas();
    const bool rt_half_res = (gfx.water_reflection_quality == WaterReflectionQuality::Medium);
    const auto [rt_refl_w, rt_refl_h] =
        rt_half_res ? rt_detail::compute_half_res_extent(rw, rh) : std::pair<uint32_t, uint32_t>{ rw, rh };

    if (rt_contact_active || rt_materials_active || rt_water_active) {
        if (auto rr = m_impl->ensure_rt_resources(rw, rh, rt_refl_w, rt_refl_h); !rr) {
            log::warn("Failed to initialize RT pipeline resources ({}); disabling RT for this frame", rr.error().message);
            rt_contact_active = false;
            rt_materials_active = false;
            rt_water_active = false;
        }
    } else if (m_impl->rt_targets_allocated) {
        rhi->wait_idle();
        m_impl->destroy_rt_resources();
    }
    const bool contact_depth =
        m_impl->has_scene && has_active_sun && effective_ss_contact && m_impl->shadow_atlas_tex.is_valid();
    const bool use_shadow_atlas = m_impl->has_scene &&
                                  (gfx.shadow_quality == ShadowQuality::Dynamic ||
                                   gfx.shadow_quality == ShadowQuality::High) &&
                                  m_impl->shadow_atlas_tex.is_valid() && m_impl->shadow_atlas_size > 0u;
    const float ov_shadow_bias = m_impl->map_override ? m_impl->map_override->shadow_bias : 0.0012f;
    const uint32_t ov_max_shadow_lights = m_impl->map_override ? m_impl->map_override->max_shadow_lights : 6u;
    const float ov_csm_max_dist = m_impl->map_override ? m_impl->map_override->csm_max_distance : 3072.0f;
    const uint32_t tile_size = use_shadow_atlas ? (m_impl->shadow_atlas_size / k_shadow_atlas_tiles_x) : 0u;
    const float atlas_inv = use_shadow_atlas ? (1.0f / static_cast<float>(m_impl->shadow_atlas_size)) : 0.0f;
    const float tile_uv = use_shadow_atlas ? (1.0f / static_cast<float>(k_shadow_atlas_tiles_x)) : 0.0f;

    auto& shadow_slots = m_impl->scratch_shadow_slots;
    shadow_slots.clear();
    uint32_t sun_cascade_count = 0u;
    uint32_t sun_cascade_slot_offset = 0u;
    glm::vec4 csm_splits(512.0f, 1536.0f, ov_csm_max_dist, ov_csm_max_dist);

    // Clear shadow slot indices on every GPU light first so stale/excess lights safely stay unshadowed.
    for (auto& gl : gpu_lights) {
        gl.flags = ecs::pack_light_shadow_slot(gl.flags, ecs::k_invalid_shadow_slot);
    }

    // Contact reuses the shadow pipelines and binding for a single camera-space depth image.
    if (contact_depth) {
        ShadowSlotDataGpu slot{};
        slot.light_view_proj = world_view_proj;
        slot.uv_rect = glm::vec4(0.0f, 0.0f, 1.0f, 1.0f);
        slot.params = world_view_proj * glm::vec4(glm::normalize(active_sun_dir) * 56.0f, 0.0f);
        shadow_slots.push_back(slot);
    }
    if (use_shadow_atlas) {
        if (has_active_sun) {
            sun_cascade_count = (gfx.shadow_quality == ShadowQuality::High) ? 3u : 2u;
            sun_cascade_slot_offset = static_cast<uint32_t>(shadow_slots.size());
            const float near_d = std::max(camera.z_near, 4.0f);
            const float splits[4] = {
                near_d,
                (sun_cascade_count == 3u) ? std::min(400.0f, ov_csm_max_dist * 0.25f)
                                          : std::min(600.0f, ov_csm_max_dist * 0.30f),
                (sun_cascade_count == 3u) ? std::min(1200.0f, ov_csm_max_dist * 0.55f) : ov_csm_max_dist,
                ov_csm_max_dist,
            };
            csm_splits = glm::vec4(splits[1], splits[2], splits[3], ov_csm_max_dist);

            for (uint32_t c = 0; c < sun_cascade_count; ++c) {
                const uint32_t tile_idx = static_cast<uint32_t>(shadow_slots.size());
                const uint32_t tx = tile_idx % k_shadow_atlas_tiles_x;
                const uint32_t ty = tile_idx / k_shadow_atlas_tiles_x;
                ShadowSlotDataGpu slot{};
                slot.light_view_proj = detail::build_ortho_csm_matrix(
                    camera.origin, basis, aspect, camera.fov43, splits[c], splits[c + 1], active_sun_dir, tile_size);
                slot.uv_rect = glm::vec4(static_cast<float>(tx) * tile_uv, static_cast<float>(ty) * tile_uv, tile_uv,
                                         tile_uv);
                slot.params = glm::vec4(ov_shadow_bias * (1.0f + 0.35f * static_cast<float>(c)),
                                        2.0f + static_cast<float>(c) * 2.0f, atlas_inv, 0.0f);
                shadow_slots.push_back(slot);
            }
        }

        // Lightmaps already contain static occlusion. Only moving casters affect BSP and VHV receivers.
        for (uint32_t c = 0; c < sun_cascade_count; ++c) {
            auto slot = shadow_slots[c];
            const auto idx = static_cast<uint32_t>(shadow_slots.size());
            slot.uv_rect.x = static_cast<float>(idx % k_shadow_atlas_tiles_x) * tile_uv;
            slot.uv_rect.y = static_cast<float>(idx / k_shadow_atlas_tiles_x) * tile_uv;
            // Baked receivers do not cast into these tiles. Use a smaller bias so feet stay grounded.
            slot.params.x *= 0.125f;
            slot.params.y *= 0.125f;
            slot.params.w = std::bit_cast<float>(k_shadow_flag_dynamic_only);
            shadow_slots.push_back(slot);
        }

        // Deterministic top-N selection for local shadow-casting spotlights (nearest + brightest score).
        const uint32_t remaining_tiles =
            (k_shadow_atlas_capacity > shadow_slots.size())
                ? (k_shadow_atlas_capacity - static_cast<uint32_t>(shadow_slots.size()))
                : 0u;
        const uint32_t local_budget = std::min(ov_max_shadow_lights, remaining_tiles);
        if (local_budget > 0u) {
            struct SpotCandidate {
                uint32_t light_idx = 0u;
                float score = 0.0f;
            };
            std::vector<SpotCandidate> cands;
            for (uint32_t i = 0; i < dir_light_offset; ++i) {
                const auto& gl = gpu_lights[i];
                if (gl.type != k_light_type_spot) continue;
                if ((gl.flags & ecs::k_light_flag_enabled) == 0u) continue;
                if ((gl.flags & ecs::k_light_flag_baked_in_lightmap) != 0u) continue;
                const bool is_proj = (gl.flags & ecs::k_light_flag_projected_tex) != 0u;
                const bool wants_shadow = (gl.flags & ecs::k_light_flag_casts_shadow) != 0u ||
                                          (!is_proj && (gl.flags & ecs::k_light_flag_dynamic) != 0u);
                if (!wants_shadow) continue;
                const float dist = std::max(glm::length(gl.position - camera.origin), 1.0f);
                const float luma = glm::dot(gl.color, glm::vec3(0.2126f, 0.7152f, 0.0722f));
                cands.push_back({ i, luma / (dist * dist) });
            }
            std::sort(cands.begin(), cands.end(), [](const SpotCandidate& a, const SpotCandidate& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.light_idx < b.light_idx;
            });
            const uint32_t take = std::min(local_budget, static_cast<uint32_t>(cands.size()));
            for (uint32_t k = 0; k < take; ++k) {
                const uint32_t li = cands[k].light_idx;
                const uint32_t slot_idx = static_cast<uint32_t>(shadow_slots.size());
                const uint32_t tx = slot_idx % k_shadow_atlas_tiles_x;
                const uint32_t ty = slot_idx / k_shadow_atlas_tiles_x;
                auto& gl = gpu_lights[li];
                gl.flags = ecs::pack_light_shadow_slot(gl.flags | ecs::k_light_flag_casts_shadow, slot_idx);

                ShadowSlotDataGpu slot{};
                slot.light_view_proj =
                    build_spot_shadow_matrix(gl.position, gl.spot_dir, gl.radius, gl.packed_spot_dots);
                slot.uv_rect = glm::vec4(static_cast<float>(tx) * tile_uv, static_cast<float>(ty) * tile_uv, tile_uv,
                                         tile_uv);
                uint32_t slot_flags_and_cookie = (0xFFFFu << 16u);
                if (li < light_cookie_bindless.size()) {
                    slot_flags_and_cookie = (light_cookie_bindless[li] & 0xFFFFu) << 16u;
                }
                float packed_w = 0.0f;
                std::memcpy(&packed_w, &slot_flags_and_cookie, sizeof(float));
                slot.params = glm::vec4(ov_shadow_bias * 1.5f, 1.5f, atlas_inv, packed_w);
                shadow_slots.push_back(slot);
            }
        }
    }

    // Allocate non-shadow projection slots (16..31) for env_projectedtexture lights that did not receive
    // a shadow atlas tile (enableshadows 0, shadows Off, or atlas full) so cookie projection still works.
    if (m_impl->has_scene && !m_impl->projected_textures.empty()) {
        for (uint32_t i = 0; i < dir_light_offset; ++i) {
            auto& gl = gpu_lights[i];
            if ((gl.flags & ecs::k_light_flag_projected_tex) == 0u) continue;
            if (ecs::unpack_light_shadow_slot(gl.flags) != ecs::k_invalid_shadow_slot) continue;
            if (shadow_slots.size() < k_shadow_atlas_capacity) {
                shadow_slots.resize(k_shadow_atlas_capacity);
            }
            if (shadow_slots.size() >= k_max_shadow_slots) break;
            const uint32_t slot_idx = static_cast<uint32_t>(shadow_slots.size());
            gl.flags &= ~ecs::k_light_flag_casts_shadow;
            gl.flags = ecs::pack_light_shadow_slot(gl.flags, slot_idx);
            ShadowSlotDataGpu slot{};
            slot.light_view_proj = build_spot_shadow_matrix(gl.position, gl.spot_dir, gl.radius, gl.packed_spot_dots);
            slot.uv_rect = glm::vec4(0.0f);
            const uint32_t cookie_bits =
                ((i < light_cookie_bindless.size() ? light_cookie_bindless[i] : 0xFFFFu) & 0xFFFFu) << 16u;
            float packed_w = 0.0f;
            std::memcpy(&packed_w, &cookie_bits, sizeof(float));
            slot.params = glm::vec4(0.0f, 0.0f, 0.0f, packed_w);
            shadow_slots.push_back(slot);
        }
    }

    const float cluster_z_near = std::max(camera.z_near, 1e-3f);
    const float cluster_z_far = std::max(camera.z_far, cluster_z_near + 1.0f);
    const float cluster_z_scale = static_cast<float>(k_cluster_z) / std::log(cluster_z_far / cluster_z_near);
    const float cluster_z_bias = -cluster_z_scale * std::log(cluster_z_near);

    // Build and upload per-frame FrameGlobals uniform buffer (fog, sky fog, time, camera, viewport, planar refl, sun, clip, cluster)
    FrameGlobalsGpu fg{};
    const float frame_time = atmosphere ? atmosphere->time_seconds : 0.0f;
    const float frame_dt = atmosphere ? atmosphere->delta_time_seconds : 0.016f;
    fg.cam_pos_and_time = glm::vec4(camera.origin, frame_time);
    fg.cam_forward_and_dt = glm::vec4(basis.forward, frame_dt);
    float froxel_max_depth_f = 0.0f;
    if (gfx.volumetric_quality == VolumetricQuality::Froxel && m_impl->froxel_max_depth_tex.is_valid()) {
        std::memcpy(&froxel_max_depth_f, &m_impl->froxel_max_depth_bindless, sizeof(froxel_max_depth_f));
    }
    fg.viewport_and_sky_scale =
        glm::vec4(static_cast<float>(rw), static_cast<float>(rh), sky_scale, froxel_max_depth_f);
    fg.sky_cam_pos_and_flags = glm::vec4(sky_cam_pos, 0.0f);

    if (atmosphere && atmosphere->has_fog_override) {
        const auto& f = atmosphere->fog;
        fg.fog_color_and_start = glm::vec4(math::srgb_to_linear(f.color), f.start);
        fg.fog_color2_and_end = glm::vec4(math::srgb_to_linear(f.color2), f.end);
        fg.fog_dir_and_max_density = glm::vec4(f.dir, f.max_density);
        fg.fog_flags = glm::vec4(f.enabled ? 1.0f : 0.0f, f.blend ? 1.0f : 0.0f, f.radial ? 1.0f : 0.0f, f.far_z);
    } else if (m_impl->has_scene && m_impl->cull_scene.fog_controller.has_value()) {
        const auto& f = *m_impl->cull_scene.fog_controller;
        fg.fog_color_and_start = glm::vec4(math::srgb_to_linear(f.color), f.start);
        fg.fog_color2_and_end = glm::vec4(math::srgb_to_linear(f.color2), f.end);
        fg.fog_dir_and_max_density = glm::vec4(f.dir, f.max_density);
        fg.fog_flags = glm::vec4(f.enabled ? 1.0f : 0.0f, f.blend ? 1.0f : 0.0f, f.radial ? 1.0f : 0.0f, f.far_z);
    }
    if (m_impl->has_scene && m_impl->cull_scene.skybox_3d.has_value()) {
        const auto& s = *m_impl->cull_scene.skybox_3d;
        fg.sky_fog_color_and_start = glm::vec4(math::srgb_to_linear(s.fog_color), s.fog_start);
        fg.sky_fog_color2_and_end = glm::vec4(math::srgb_to_linear(s.fog_color2), s.fog_end);
        fg.sky_fog_dir_and_max_dens = glm::vec4(s.fog_dir, s.fog_max_density);
        fg.sky_fog_flags =
            glm::vec4(s.fog_enabled ? 1.0f : 0.0f, s.fog_blend ? 1.0f : 0.0f, s.fog_radial ? 1.0f : 0.0f, 0.0f);
    }
    if (gfx.particle_detail == QualityLevel::Low) {
        fg.fog_flags.y = 0.0f;
        fg.fog_flags.z = 0.0f;
        fg.sky_fog_flags.y = 0.0f;
        fg.sky_fog_flags.z = 0.0f;
    } else if (gfx.particle_detail == QualityLevel::Medium) {
        fg.fog_flags.z = 0.0f;
        fg.sky_fog_flags.z = 0.0f;
    }
    const bool use_auto_exposure = clustered_lights_enabled && atmosphere && atmosphere->tonemap.auto_exposure &&
                                   m_impl->has_scene && m_impl->vk_exposure_pipe != VK_NULL_HANDLE;
    const bool exposure_reset_now =
        use_auto_exposure && (m_impl->exposure_needs_reset || atmosphere->tonemap.reset_exposure);
    bool run_exposure_now = false;
    float exposure_step_dt = frame_dt;
    if (use_auto_exposure) {
        m_impl->exposure_accum_dt += frame_dt;
        if (exposure_reset_now || (m_impl->exposure_frame_counter % 3u) == 0u) {
            run_exposure_now = true;
            exposure_step_dt = m_impl->exposure_accum_dt;
            m_impl->exposure_accum_dt = 0.0f;
        }
        m_impl->exposure_frame_counter += 1u;
    }
    fg.cam_forward_and_dt = glm::vec4(basis.forward, run_exposure_now ? exposure_step_dt : frame_dt);
    if (atmosphere) {
        fg.tonemap_params = glm::vec4(atmosphere->tonemap.auto_exposure_min, atmosphere->tonemap.auto_exposure_max,
                                      atmosphere->tonemap.tonemap_rate, atmosphere->tonemap.bloom_scale);
    }
    fg.planar_refl_params = glm::vec4(dominant_plane_z, has_planar_refl ? 1.0f : 0.0f, refl_sky_plane_z, 0.0f);
    fg.planar_refl_meta = glm::uvec4(has_planar_refl ? m_impl->refl_color_bindless : 0u, 0u, 0u, 0u);
    fg.planar_refl_view_proj = refl_view_proj;
    if (has_active_sun) {
        fg.sun_dir_and_intensity = glm::vec4(active_sun_dir, active_sun_intensity);
        fg.sun_color_and_roughness = glm::vec4(active_sun_color, 0.038f);
    }
    fg.clip_plane = glm::vec4(0.0f, 0.0f, 1.0f, -dominant_plane_z + 1.0f);
    fg.sky_clip_plane =
        has_refl_sky_plane ? glm::vec4(0.0f, 0.0f, 1.0f, -refl_sky_plane_z + 1.0f) : glm::vec4(0.0f, 0.0f, 1.0f, 1e6f);
    fg.world_z_range = glm::vec4(camera.z_near, camera.z_far, world_max_depth, sky_scale);
    fg.refl_cam_pos_and_flags = glm::vec4(refl_cam_pos, 0.0f);
    fg.cluster_dims_and_counts = glm::uvec4(k_cluster_x, k_cluster_y, k_cluster_z, debug_clusters ? 1u : 0u);
    fg.cluster_z_params = glm::vec4(cluster_z_near, cluster_z_far, cluster_z_scale, cluster_z_bias);
    fg.light_counts_and_flags =
        glm::uvec4(total_gpu_lights, dir_light_count, dir_light_offset, non_baked_point_spot_count);

    // Volumetric / froxel / screen-space godray parameters & camera cut history reset detection.
    const float ov_vol_density = m_impl->map_override ? m_impl->map_override->volumetric_density : 0.00045f;
    const float ov_vol_aniso = m_impl->map_override ? m_impl->map_override->volumetric_anisotropy : 0.55f;
    const float ov_vol_max_dist = m_impl->map_override ? m_impl->map_override->volumetric_max_distance : 4096.0f;
    const float ov_godray_strength = m_impl->map_override ? m_impl->map_override->godray_strength : 0.6f;

    bool reset_froxel_now = m_impl->froxel_history_reset_pending || !m_impl->has_prev_frame_camera;
    bool static_cam_froxel = false;
    if (!reset_froxel_now) {
        const float cam_jump = glm::length(camera.origin - m_impl->prev_cam_origin);
        const float fwd_dot = glm::dot(basis.forward, m_impl->prev_cam_forward);
        if (cam_jump > 192.0f || fwd_dot < 0.7f) {
            reset_froxel_now = true;
        } else if (cam_jump < 1e-4f && fwd_dot > 0.999999f &&
                   std::memcmp(&world_view_proj, &m_impl->prev_world_view_proj, sizeof(glm::mat4)) == 0) {
            static_cam_froxel = true;
        }
    }
    bool has_local_shadow_or_cookie = false;
    for (uint32_t i = 0; i < dir_light_offset; ++i) {
        if ((gpu_lights[i].flags & (ecs::k_light_flag_casts_shadow | ecs::k_light_flag_projected_tex)) != 0u) {
            has_local_shadow_or_cookie = true;
            break;
        }
    }
    const bool has_non_baked_dir = std::ranges::any_of(dir_lights, [](const auto& light) {
        return (light.flags & ecs::k_light_flag_baked_in_lightmap) == 0u;
    });
    m_impl->has_non_baked_dir_this_frame = has_non_baked_dir;
    m_impl->scratch_non_baked_spheres.clear();
    if (non_baked_point_spot_count > 0u && !has_non_baked_dir) {
        m_impl->scratch_non_baked_spheres.reserve(non_baked_point_spot_count);
        glm::vec3 umin(1e30f);
        glm::vec3 umax(-1e30f);
        for (uint32_t i = 0; i < non_baked_point_spot_count; ++i) {
            const auto& gl = gpu_lights[i];
            if ((gl.flags & ecs::k_light_flag_enabled) == 0u || gl.radius <= 0.0f) continue;
            m_impl->scratch_non_baked_spheres.emplace_back(gl.position, gl.radius * gl.radius);
            umin = glm::min(umin, gl.position - glm::vec3(gl.radius));
            umax = glm::max(umax, gl.position + glm::vec3(gl.radius));
        }
        m_impl->non_baked_union_min = umin;
        m_impl->non_baked_union_max = umax;
    }
    const bool ov_static_vol = m_impl->map_override ? m_impl->map_override->enable_static_light_volumetrics : true;
    const uint32_t cur_froxel_parity = m_impl->froxel_parity & 1u;
    const uint32_t meta_flags = (reset_froxel_now ? k_frame_meta_flag_reset_froxel : 0u) |
                                (contact_depth ? k_frame_meta_flag_contact_shadow : 0u) |
                                (rt_contact_active ? k_frame_meta_flag_rt_contact : 0u) |
                                (rt_materials_active ? k_frame_meta_flag_rt_reflect : 0u) |
                                (rt_water_active ? k_frame_meta_flag_rt_water : 0u) |
                                (rt_half_res ? k_frame_meta_flag_rt_half_res : 0u) |
                                ((m_impl->draw_ring_slot & 3u) << k_frame_meta_tlas_slot_shift) |
                                (ov_static_vol ? k_frame_meta_flag_static_vol : 0u) |
                                (cur_froxel_parity ? k_frame_meta_flag_froxel_parity : 0u) |
                                (static_cam_froxel ? k_frame_meta_flag_static_cam : 0u) |
                                (has_local_shadow_or_cookie ? k_frame_meta_flag_local_shadow_or_cookie : 0u) |
                                (has_non_baked_dir ? k_frame_meta_flag_has_nonbaked_dir : 0u);
    fg.volumetric_params = glm::vec4(ov_vol_density, ov_vol_aniso, ov_vol_max_dist, ov_godray_strength);
    fg.shadow_and_vol_meta = glm::uvec4(sun_cascade_count, sun_cascade_slot_offset,
                                        static_cast<uint32_t>(gfx.volumetric_quality), meta_flags);
    fg.csm_splits = csm_splits;
    fg.prev_view_proj = reset_froxel_now ? world_view_proj : m_impl->prev_world_view_proj;
    fg.inv_view_proj = glm::inverse(world_view_proj);
    fg.rt_tex_meta = glm::uvec4(
        m_impl->rt_contact_vis_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_contact_vis_tex) : 0xFFFFFFFFu,
        m_impl->rt_reflect_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_reflect_tex) : 0xFFFFFFFFu,
        m_impl->rt_water_reflect_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_water_reflect_tex) : 0xFFFFFFFFu,
        m_impl->rt_opaque_depth_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_opaque_depth_tex) : 0xFFFFFFFFu);
    fg.rt_extra_meta = glm::uvec4(
        m_impl->rt_normal_mask_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_normal_mask_tex) : 0xFFFFFFFFu,
        m_impl->rt_water_depth_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_water_depth_tex) : 0xFFFFFFFFu,
        rt_refl_w, rt_refl_h);
    {
        uint32_t sky_faces[6]{};
        uint32_t sky_hdr_mode = 0u;
        float side_vscale = 1.0f;
        bool got_hdr = false;
        bool got_side = false;
        for (size_t i = 0; i < 6; ++i) {
            sky_faces[i] = m_impl->sky_face_present[i] ? m_impl->sky_face_bindless[i] : m_impl->white_fallback_bindless;
            if (m_impl->sky_face_present[i]) {
                if (!got_hdr) {
                    sky_hdr_mode = m_impl->sky_face_hdr_mode[i];
                    got_hdr = true;
                }
                if (!got_side && i != 1u && i != 5u) {
                    side_vscale = m_impl->sky_face_v_scale[i];
                    got_side = true;
                }
            }
        }
        uint32_t vscale_bits = 0x3F800000u;
        std::memcpy(&vscale_bits, &side_vscale, sizeof(uint32_t));
        fg.sky_face_tex_03 = glm::uvec4(sky_faces[0], sky_faces[1], sky_faces[2], sky_faces[3]);
        fg.sky_face_tex_45_and_hdr = glm::uvec4(sky_faces[4], sky_faces[5], sky_hdr_mode, vscale_bits);
    }
    {
        const glm::vec4 sun_clip = world_view_proj * glm::vec4(camera.origin + active_sun_dir * 4096.0f, 1.0f);
        const bool in_front = has_active_sun && (sun_clip.w > 1e-3f);
        glm::vec2 sun_uv(0.5f, 0.5f);
        if (in_front) {
            const glm::vec2 ndc = glm::vec2(sun_clip.x, sun_clip.y) / sun_clip.w;
            sun_uv = glm::vec2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        }
        fg.screen_godray_params =
            glm::vec4(sun_uv.x, sun_uv.y, in_front ? 1.0f : 0.0f, ov_godray_strength * active_sun_intensity);
    }
    // Only expose hdr_refract_bindless when Pass A will actually resolve & transition hdr_refract this frame.
    const bool refract_populated_this_frame =
        has_water_draws && !simple_water && hdr_refract.image != VK_NULL_HANDLE;
    fg.post_meta = glm::uvec4(
        refract_populated_this_frame ? m_impl->hdr_refract_bindless : 0xFFFFFFFFu,
        m_impl->lut_bindless, m_impl->cubemap_probe_count, 0u);
    fg.color_grade_params =
        glm::vec4(gfx.lut_strength, gfx.vignette_strength, gfx.rcas_strength, m_impl->lut_size);
    if (atmosphere && atmosphere->rotor_wash.active && atmosphere->rotor_wash.strength > 1e-4f) {
        const auto& rw_state = atmosphere->rotor_wash;
        fg.rotor_wash_pos_and_radius = glm::vec4(rw_state.water_pos, rw_state.radius);
        fg.rotor_wash_params =
            glm::vec4(rw_state.strength, 0.0f, rw_state.velocity_xy.x, rw_state.velocity_xy.y);
    }
    m_impl->prev_world_view_proj = world_view_proj;
    m_impl->prev_cam_origin = camera.origin;
    m_impl->prev_cam_forward = basis.forward;
    m_impl->has_prev_frame_camera = true;
    m_impl->froxel_history_reset_pending = false;

    const VkPipelineStageFlags2 rt_stage_bit =
        has_rt_hw ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : VK_PIPELINE_STAGE_2_NONE;
    const VkBuffer fg_buf = rhi->get_vk_buffer(m_impl->frame_globals_buffer);
    if (fg_buf != VK_NULL_HANDLE) {
        // Cross-frame WAR guard: ensure previous in-flight frame finished reading FrameGlobals before update.
        VkBufferMemoryBarrier2 pre_b{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        pre_b.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit | VK_PIPELINE_STAGE_2_CLEAR_BIT;
        pre_b.srcAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        pre_b.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        pre_b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        pre_b.buffer = fg_buf;
        pre_b.offset = 0;
        pre_b.size = sizeof(fg);
        VkDependencyInfo pre_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        pre_dep.bufferMemoryBarrierCount = 1;
        pre_dep.pBufferMemoryBarriers = &pre_b;
        vkCmdPipelineBarrier2(cmd, &pre_dep);

        vkCmdUpdateBuffer(cmd, fg_buf, 0, sizeof(fg), &fg);
        VkBufferMemoryBarrier2 b{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        b.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit;
        b.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
        b.buffer = fg_buf;
        b.offset = 0;
        b.size = sizeof(fg);
        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Update wrapped double-precision water UV offsets in WaterMaterials SSBO (only when frame has water).
    if (has_water_draws && m_impl->water_materials_buffer.is_valid() && !m_impl->cpu_water_materials.empty()) {
        const VkBuffer wm_buf = rhi->get_vk_buffer(m_impl->water_materials_buffer);
        if (wm_buf != VK_NULL_HANDLE) {
            const double t_sec = static_cast<double>(frame_time);
            m_impl->scratch_water_mats_gpu.resize(m_impl->cpu_water_materials.size());
            for (size_t i = 0; i < m_impl->cpu_water_materials.size(); ++i) {
                const auto& cwm = m_impl->cpu_water_materials[i];
                WaterMaterialGpu g = cwm.static_gpu;
                g.uv_offset0_and_offset1 =
                    glm::vec4(wrap_uv_offset(cwm.scroll1.x, t_sec), wrap_uv_offset(cwm.scroll1.y, t_sec),
                              wrap_uv_offset(cwm.scroll2.x, t_sec), wrap_uv_offset(cwm.scroll2.y, t_sec));
                if (cwm.normal_frame_bindless.size() > 1u && std::isfinite(cwm.normal_fps) && cwm.normal_fps > 0.0f) {
                    const uint32_t n_frames = static_cast<uint32_t>(cwm.normal_frame_bindless.size());
                    double f = std::fmod(t_sec * static_cast<double>(cwm.normal_fps), static_cast<double>(n_frames));
                    if (std::isfinite(f)) {
                        if (f < 0.0) f += static_cast<double>(n_frames);
                        const uint32_t i0 = static_cast<uint32_t>(f) % n_frames;
                        const uint32_t i1 = (i0 + 1u) % n_frames;
                        g.normal_tex_index = cwm.normal_frame_bindless[i0];
                        g.normal_tex_index_next = cwm.normal_frame_bindless[i1];
                        g.normal_frame_blend = static_cast<float>(f - std::floor(f));
                    }
                }
                m_impl->scratch_water_mats_gpu[i] = g;
            }
            const VkDeviceSize byte_size =
                static_cast<VkDeviceSize>(m_impl->scratch_water_mats_gpu.size()) * sizeof(WaterMaterialGpu);
            VkBufferMemoryBarrier2 pre_w{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            pre_w.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            pre_w.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            pre_w.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            pre_w.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre_w.buffer = wm_buf;
            pre_w.offset = 0;
            pre_w.size = byte_size;
            VkDependencyInfo pre_dep_w{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            pre_dep_w.bufferMemoryBarrierCount = 1;
            pre_dep_w.pBufferMemoryBarriers = &pre_w;
            vkCmdPipelineBarrier2(cmd, &pre_dep_w);

            vkCmdUpdateBuffer(cmd, wm_buf, 0, byte_size, m_impl->scratch_water_mats_gpu.data());

            VkBufferMemoryBarrier2 post_w{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            post_w.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            post_w.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            post_w.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            post_w.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            post_w.buffer = wm_buf;
            post_w.offset = 0;
            post_w.size = byte_size;
            VkDependencyInfo post_dep_w{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            post_dep_w.bufferMemoryBarrierCount = 1;
            post_dep_w.pBufferMemoryBarriers = &post_w;
            vkCmdPipelineBarrier2(cmd, &post_dep_w);
        }
    }

    uint32_t draw_calls = 0;
    uint32_t pipe_binds = 0;
    uint32_t push_bytes = 0;
    const auto t_after_cull = std::chrono::steady_clock::now();
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, gpu_query->pool, gpu_query->first_query, FrameGpuQuery::k_query_count);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 0u);
    }

    const VkDescriptorSet bindless_set = rhi->bindless_descriptor_set();
    const VkPipelineLayout layout = rhi->shared_pipeline_layout();

    // Clustered forward compute pass: upload active lights, rebuild AABBs on projection change, cull per frame.
    // Also evaluate & write GPU skinning bone matrices (M9) into this frame's mapped ring slot (zero barriers).
    {
        if (m_impl->has_scene && !m_impl->skeletons.empty() && m_impl->bone_matrices_mapped != nullptr) {
            auto& anim_lookup = m_impl->scratch_anim_lookup;
            anim_lookup.clear();
            if (atmosphere && !atmosphere->anims.empty()) {
                for (const auto& a : atmosphere->anims) {
                    anim_lookup[a.entity_id] = &a;
                }
            }

            const uint32_t bone_slot_base = m_impl->draw_ring_slot * k_max_bone_matrices;
            scene::SkinMatrix3x4* slot_bones = m_impl->bone_matrices_mapped + bone_slot_base;
            uint32_t local_bone_cursor = 0u;
            slot_bones[local_bone_cursor++] = scene::SkinMatrix3x4{}; // Slot 0 = safe identity fallback

            auto& pose_jobs = m_impl->scratch_pose_jobs;
            pose_jobs.clear();

            auto st_view = m_impl->render_registry.view<DynamicEntityStateComponent>();
            for (auto [ent, st] : st_view.each()) {
                st.active_bone_offset = UINT32_MAX;
                if (!st.active_visible || st.skeleton_index >= m_impl->skeletons.size()) continue;
                const auto& skel = m_impl->skeletons[st.skeleton_index];
                if (skel.bones.empty()) continue;
                const uint32_t bone_count = static_cast<uint32_t>(skel.bones.size());
                if (local_bone_cursor + bone_count > k_max_bone_matrices) continue;

                PoseEvalJob job{};
                job.skeleton_index = st.skeleton_index;
                job.dst_bone_offset = local_bone_cursor;
                job.eval.sequence = m_impl->render_registry.get<DynamicEntityDefaultsComponent>(ent).default_sequence;
                job.eval.cycle = 0.0f;
                job.eval.prev_sequence = -1;
                job.eval.blend_weight = 1.0f;

                if (auto it = anim_lookup.find(st.entity_id); it != anim_lookup.end() && it->second) {
                    job.eval = it->second->eval;
                } else if (frame_time > 0.0f) {
                    const float dur = skel.sequence_duration(job.eval.sequence);
                    if (dur > 1e-4f) {
                        const bool loop = skel.sequence_is_looping(job.eval.sequence);
                        job.eval.cycle =
                            loop ? std::fmod(frame_time / dur, 1.0f) : std::clamp(frame_time / dur, 0.0f, 1.0f);
                    }
                }

                st.active_bone_offset = bone_slot_base + local_bone_cursor;
                local_bone_cursor += bone_count;
                pose_jobs.push_back(job);
            }

            const uint32_t job_count = static_cast<uint32_t>(pose_jobs.size());
            ThreadPool* pool = m_impl->thread_pool;
            if (pool != nullptr && !ThreadPool::is_current_thread_worker() && job_count >= k_parallel_pose_threshold) {
                const uint32_t workers = std::max(1u, pool->worker_count());
                const uint32_t grain = std::max(1u, (job_count + workers) / (workers + 1u));
                const auto& skeletons = m_impl->skeletons;
                pool->parallel_for(job_count, grain, JobPriority::High, [&](uint32_t begin, uint32_t end) {
                    auto& local_pose = t_worker_pose_scratch.pose;
                    auto& local_mats = t_worker_pose_scratch.skin_mats;
                    for (uint32_t i = begin; i < end; ++i) {
                        const PoseEvalJob& job = pose_jobs[i];
                        const auto& skel = skeletons[job.skeleton_index];
                        scene::evaluate_skeleton_skin_matrices(skel, job.eval, local_mats, &local_pose);
                        std::memcpy(slot_bones + job.dst_bone_offset, local_mats.data(),
                                    local_mats.size() * sizeof(scene::SkinMatrix3x4));
                    }
                });
            } else {
                for (uint32_t i = 0; i < job_count; ++i) {
                    const PoseEvalJob& job = pose_jobs[i];
                    const auto& skel = m_impl->skeletons[job.skeleton_index];
                    scene::evaluate_skeleton_skin_matrices(skel, job.eval, m_impl->scratch_entity_skin_mats,
                                                           &m_impl->scratch_pose);
                    std::memcpy(slot_bones + job.dst_bone_offset, m_impl->scratch_entity_skin_mats.data(),
                                m_impl->scratch_entity_skin_mats.size() * sizeof(scene::SkinMatrix3x4));
                }
            }
        }
    }

    {
        const VkBuffer l_buf = rhi->get_vk_buffer(m_impl->lights_buffer);
        const VkBuffer aabb_buf = rhi->get_vk_buffer(m_impl->cluster_aabb_buffer);
        const VkBuffer grid_buf = rhi->get_vk_buffer(m_impl->cluster_grid_buffer);
        const VkBuffer idx_buf = rhi->get_vk_buffer(m_impl->cluster_indices_buffer);

        if (total_gpu_lights > 0u && l_buf != VK_NULL_HANDLE) {
            const VkDeviceSize byte_size = static_cast<VkDeviceSize>(total_gpu_lights) * sizeof(GpuLightDataGpu);
            VkBufferMemoryBarrier2 pre_l{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            pre_l.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit;
            pre_l.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            pre_l.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            pre_l.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre_l.buffer = l_buf;
            pre_l.offset = 0;
            pre_l.size = byte_size;
            VkDependencyInfo pre_dep_l{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            pre_dep_l.bufferMemoryBarrierCount = 1;
            pre_dep_l.pBufferMemoryBarriers = &pre_l;
            vkCmdPipelineBarrier2(cmd, &pre_dep_l);

            vkCmdUpdateBuffer(cmd, l_buf, 0, byte_size, gpu_lights.data());

            VkBufferMemoryBarrier2 post_l{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            post_l.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            post_l.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            post_l.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit;
            post_l.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            post_l.buffer = l_buf;
            post_l.offset = 0;
            post_l.size = byte_size;
            VkDependencyInfo post_dep_l{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            post_dep_l.bufferMemoryBarrierCount = 1;
            post_dep_l.pBufferMemoryBarriers = &post_l;
            vkCmdPipelineBarrier2(cmd, &post_dep_l);
        }

        const bool run_cluster_cull = clustered_lights_enabled && (dir_light_offset > 0u || debug_clusters) &&
                                      m_impl->vk_cluster_cull_pipe != VK_NULL_HANDLE && grid_buf != VK_NULL_HANDLE &&
                                      idx_buf != VK_NULL_HANDLE;
        const bool need_cluster_build =
            run_cluster_cull &&
            (m_impl->cluster_aabbs_dirty || rw != m_impl->last_cluster_width || rh != m_impl->last_cluster_height ||
             std::abs(camera.fov43 - m_impl->last_cluster_fov43) > 1e-4f ||
             std::abs(cluster_z_near - m_impl->last_cluster_z_near) > 1e-4f ||
             std::abs(cluster_z_far - m_impl->last_cluster_z_far) > 1e-4f);

        if (need_cluster_build && m_impl->vk_cluster_build_pipe != VK_NULL_HANDLE && aabb_buf != VK_NULL_HANDLE) {
            if (m_impl->cluster_buffers_initialized) {
                VkBufferMemoryBarrier2 pre_a{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                pre_a.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                pre_a.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                pre_a.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                pre_a.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                pre_a.buffer = aabb_buf;
                pre_a.offset = 0;
                pre_a.size = VK_WHOLE_SIZE;
                VkDependencyInfo dep_a{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep_a.bufferMemoryBarrierCount = 1;
                dep_a.pBufferMemoryBarriers = &pre_a;
                vkCmdPipelineBarrier2(cmd, &dep_a);
            }

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vk_cluster_build_pipe);
            pipe_binds += 1u;

            ClusterBuildPushConstants cbpc{};
            cbpc.inv_proj = glm::inverse(world_proj);
            cbpc.z_near = cluster_z_near;
            cbpc.z_far = cluster_z_far;
            cbpc.screen_width = static_cast<float>(rw);
            cbpc.screen_height = static_cast<float>(rh);
            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(cbpc), &cbpc);
            push_bytes += static_cast<uint32_t>(sizeof(cbpc));
            vkCmdDispatch(cmd, 1, 1, k_cluster_z);

            VkBufferMemoryBarrier2 post_a{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            post_a.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_a.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            post_a.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_a.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            post_a.buffer = aabb_buf;
            post_a.offset = 0;
            post_a.size = VK_WHOLE_SIZE;
            VkDependencyInfo dep_post_a{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_post_a.bufferMemoryBarrierCount = 1;
            dep_post_a.pBufferMemoryBarriers = &post_a;
            vkCmdPipelineBarrier2(cmd, &dep_post_a);

            m_impl->last_cluster_width = rw;
            m_impl->last_cluster_height = rh;
            m_impl->last_cluster_fov43 = camera.fov43;
            m_impl->last_cluster_z_near = cluster_z_near;
            m_impl->last_cluster_z_far = cluster_z_far;
            m_impl->cluster_aabbs_dirty = false;
            m_impl->cluster_buffers_initialized = true;
        }

        if (run_cluster_cull) {
            // Reset slot 0 of compacted cluster index pool to 1 via vkCmdFillBuffer before compute dispatch.
            VkBufferMemoryBarrier2 pre_fill{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            pre_fill.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_fill.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre_fill.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            pre_fill.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre_fill.buffer = idx_buf;
            pre_fill.offset = 0;
            pre_fill.size = VK_WHOLE_SIZE;
            VkDependencyInfo dep_pre_fill{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_pre_fill.bufferMemoryBarrierCount = 1;
            dep_pre_fill.pBufferMemoryBarriers = &pre_fill;
            vkCmdPipelineBarrier2(cmd, &dep_pre_fill);

            vkCmdFillBuffer(cmd, idx_buf, 0, sizeof(uint32_t), 1u);

            VkBufferMemoryBarrier2 pre_c[2]{};
            for (int k = 0; k < 2; ++k) {
                pre_c[k].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                pre_c[k].srcStageMask =
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                    ((k == 1) ? VK_PIPELINE_STAGE_2_CLEAR_BIT : 0ull);
                pre_c[k].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                         ((k == 1) ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0ull);
                pre_c[k].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                pre_c[k].dstAccessMask =
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | ((k == 1) ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT : 0ull);
                pre_c[k].buffer = (k == 0) ? grid_buf : idx_buf;
                pre_c[k].offset = 0;
                pre_c[k].size = VK_WHOLE_SIZE;
            }
            VkDependencyInfo dep_pre_c{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_pre_c.bufferMemoryBarrierCount = 2;
            dep_pre_c.pBufferMemoryBarriers = pre_c;
            vkCmdPipelineBarrier2(cmd, &dep_pre_c);

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vk_cluster_cull_pipe);
            pipe_binds += 1u;

            ClusterCullPushConstants ccpc{};
            ccpc.view = world_view;
            ccpc.light_count = total_gpu_lights;
            ccpc.max_lights_per_cluster = k_max_lights_per_cluster;
            ccpc.cluster_count = k_cluster_count;
            ccpc.max_total_indices = k_cluster_index_pool_capacity;
            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(ccpc), &ccpc);
            push_bytes += static_cast<uint32_t>(sizeof(ccpc));
            vkCmdDispatch(cmd, (k_cluster_count + k_cluster_cull_group_size - 1u) / k_cluster_cull_group_size, 1, 1);

            VkBufferMemoryBarrier2 post_c[2]{};
            for (int k = 0; k < 2; ++k) {
                post_c[k].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                post_c[k].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                post_c[k].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                post_c[k].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                post_c[k].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                post_c[k].buffer = (k == 0) ? grid_buf : idx_buf;
                post_c[k].offset = 0;
                post_c[k].size = VK_WHOLE_SIZE;
            }
            VkDependencyInfo dep_post_c{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_post_c.bufferMemoryBarrierCount = 2;
            dep_post_c.pBufferMemoryBarriers = post_c;
            vkCmdPipelineBarrier2(cmd, &dep_post_c);
        }
    }
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 1u);
    }

    // -----------------------------------------------------------------------
    // Pass 0: Dynamic Shadow Atlas (Sun CSM + Top-N Local Spot Lights)
    // -----------------------------------------------------------------------
    const auto shadow_start = gpu_query ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!shadow_slots.empty() && m_impl->shadow_slots_buffer.is_valid()) {
        const VkBuffer sh_buf = rhi->get_vk_buffer(m_impl->shadow_slots_buffer);
        const VkDeviceSize sh_bytes = static_cast<VkDeviceSize>(shadow_slots.size()) * sizeof(ShadowSlotDataGpu);
        if (sh_buf != VK_NULL_HANDLE && sh_bytes > 0) {
            VkBufferMemoryBarrier2 pre_s{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            pre_s.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_s.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            pre_s.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            pre_s.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre_s.buffer = sh_buf;
            pre_s.offset = 0;
            pre_s.size = sh_bytes;
            VkDependencyInfo dep_pre_s{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_pre_s.bufferMemoryBarrierCount = 1;
            dep_pre_s.pBufferMemoryBarriers = &pre_s;
            vkCmdPipelineBarrier2(cmd, &dep_pre_s);

            vkCmdUpdateBuffer(cmd, sh_buf, 0, sh_bytes, shadow_slots.data());

            VkBufferMemoryBarrier2 post_s{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            post_s.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            post_s.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            post_s.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_s.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            post_s.buffer = sh_buf;
            post_s.offset = 0;
            post_s.size = sh_bytes;
            VkDependencyInfo dep_post_s{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_post_s.bufferMemoryBarrierCount = 1;
            dep_post_s.pBufferMemoryBarriers = &post_s;
            vkCmdPipelineBarrier2(cmd, &dep_post_s);
        }
    }

    if ((use_shadow_atlas || contact_depth) && !shadow_slots.empty() && m_impl->shadow_slots_buffer.is_valid()) {
        const uint32_t atlas_tile_count =
            contact_depth ? 1u : std::min(static_cast<uint32_t>(shadow_slots.size()), k_shadow_atlas_capacity);

        // Compute content hash to skip redundant static shadow atlas re-rasterization on stationary frames.
        uint64_t sh_hash = 14695981039346656037ull;
        auto hash_bytes = [&](const void* ptr, size_t n) {
            sh_hash = util::fnv1a_64_update(sh_hash, std::span<const std::byte>(static_cast<const std::byte*>(ptr), n));
        };
        hash_bytes(&m_impl->shadow_atlas_size, sizeof(m_impl->shadow_atlas_size));
        hash_bytes(&tile_size, sizeof(tile_size));
        hash_bytes(&atlas_tile_count, sizeof(atlas_tile_count));
        for (uint32_t s_idx = 0; s_idx < atlas_tile_count; ++s_idx) {
            hash_bytes(&shadow_slots[s_idx].light_view_proj, sizeof(shadow_slots[s_idx].light_view_proj));
            hash_bytes(&shadow_slots[s_idx].uv_rect, sizeof(shadow_slots[s_idx].uv_rect));
        }
        const uint32_t dyn_count = static_cast<uint32_t>(dynamic_transforms.size());
        hash_bytes(&dyn_count, sizeof(dyn_count));
        for (const auto& dt : dynamic_transforms) {
            hash_bytes(&dt.entity_id, sizeof(dt.entity_id));
            hash_bytes(&dt.visible, sizeof(dt.visible));
            hash_bytes(&dt.body_group, sizeof(dt.body_group));
            hash_bytes(&dt.model_matrix, sizeof(dt.model_matrix));
        }
        const uint32_t anim_count = atmosphere ? static_cast<uint32_t>(atmosphere->anims.size()) : 0u;
        hash_bytes(&anim_count, sizeof(anim_count));
        if (atmosphere) {
            for (const auto& a : atmosphere->anims) {
                hash_bytes(&a.entity_id, sizeof(a.entity_id));
                hash_bytes(&a.eval, sizeof(a.eval));
            }
        }
        const bool shadow_atlas_dirty = !m_impl->shadow_atlas_initialized || (sh_hash != m_impl->last_shadow_hash);

        if (shadow_atlas_dirty) {
            m_impl->scratch_sw_at.clear();
            m_impl->scratch_sw_dyn.clear();
            m_impl->scratch_sp_opq.clear();
            m_impl->scratch_sp_at.clear();
            m_impl->scratch_ssk_opq.clear();
            m_impl->scratch_ssk_at.clear();

            // Static opaque BSP geometry needs no material data. Cutouts still use this frame's draw ring.
            for (const auto ent : m_impl->static_shadow_cutouts) {
                const auto& b = m_impl->render_registry.get<RenderWorldBatchComponent>(ent);
                const auto& cb = m_impl->render_registry.get<CullBoundsComponent>(ent);
                const auto& mat = m_impl->gpu_materials[b.material_index];
                Impl::ShadowCasterCmd sc{};
                sc.index_count = b.index_count;
                sc.first_index = b.first_index;
                sc.bounds_min = cb.bounds_min;
                sc.bounds_max = cb.bounds_max;
                sc.draw_idx = m_impl->alloc_world_draw(m_impl->build_world_draw_data(b, cb, mat, camera));
                if (sc.draw_idx != UINT32_MAX) m_impl->scratch_sw_at.push_back(sc);
            }
            auto brushes = m_impl->render_registry.view<const RenderWorldBatchComponent, const CullBoundsComponent,
                                                        const DynamicEntityLinkComponent>();
            for (auto [ent, b, cb, link] : brushes.each()) {
                if (cb.is_3d_skybox || b.is_water || b.pass_kind == scene::RenderPassKind::Translucent ||
                    b.index_count == 0 || b.material_index >= m_impl->gpu_materials.size() ||
                    link.state_entity == entt::null)
                    continue;
                const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(link.state_entity);
                if (!st.active_visible) continue;
                Impl::ShadowCasterCmd sc{};
                sc.index_count = b.index_count;
                sc.first_index = b.first_index;
                sc.alpha_test = b.pass_kind == scene::RenderPassKind::AlphaTest;
                sc.model = st.active_model;
                math::transform_aabb(sc.model, cb.bounds_min, cb.bounds_max, sc.bounds_min, sc.bounds_max);
                if (sc.alpha_test) {
                    const auto& mat = m_impl->gpu_materials[b.material_index];
                    sc.draw_idx = m_impl->alloc_world_draw(m_impl->build_world_draw_data(b, cb, mat, camera));
                    if (sc.draw_idx == UINT32_MAX) continue;
                }
                m_impl->scratch_sw_dyn.push_back(sc);
            }

            uint32_t identity_draw = UINT32_MAX;
            auto prop_view = m_impl->render_registry.view<const RenderPropBatchComponent, const CullBoundsComponent>();
            for (auto [ent, pb, cb] : prop_view.each()) {
                if (cb.is_3d_skybox || pb.index_count == 0 || pb.material_index >= m_impl->gpu_materials.size()) {
                    continue;
                }
                if (pb.pass_kind == scene::RenderPassKind::Translucent) continue;
                Impl::ShadowCasterCmd sc{};
                sc.index_count = pb.index_count;
                sc.first_index = pb.first_index;
                sc.vertex_offset = pb.vertex_offset;
                sc.alpha_test = pb.pass_kind == scene::RenderPassKind::AlphaTest;
                const auto* link = m_impl->render_registry.try_get<DynamicEntityLinkComponent>(ent);
                sc.dynamic = pb.is_skinned || link != nullptr;
                // shadow.hlsl only reads transform, bone offset and cutout data.
                PropDrawDataGpu pd{};
                if (link && link->state_entity != entt::null) {
                    const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(link->state_entity);
                    if (pb.is_skinned && st.active_bone_offset == UINT32_MAX) continue;
                    pd.bone_offset = st.active_bone_offset;
                    pd.model_pos = st.active_pos;
                    pd.model_quat = st.active_quat;
                    math::transform_aabb(st.active_model, cb.bounds_min, cb.bounds_max, sc.bounds_min, sc.bounds_max);
                } else {
                    sc.bounds_min = cb.bounds_min;
                    sc.bounds_max = cb.bounds_max;
                }
                if (sc.alpha_test) {
                    const auto& mat = m_impl->gpu_materials[pb.material_index];
                    pd.base_tex_index = mat.base_tex_bindless;
                    pd.alpha_test_ref = mat.alpha_test_ref;
                }
                if (!sc.dynamic && !sc.alpha_test) {
                    if (identity_draw == UINT32_MAX) identity_draw = m_impl->alloc_prop_draw(pd);
                    sc.draw_idx = identity_draw;
                } else {
                    sc.draw_idx = m_impl->alloc_prop_draw(pd);
                }
                if (sc.draw_idx == UINT32_MAX) break;
                if (pb.is_skinned) {
                    (sc.alpha_test ? m_impl->scratch_ssk_at : m_impl->scratch_ssk_opq).push_back(sc);
                } else {
                    (sc.alpha_test ? m_impl->scratch_sp_at : m_impl->scratch_sp_opq).push_back(sc);
                }
            }

            const auto sa = rhi->get_vk_texture(m_impl->shadow_atlas_tex);
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, sa.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                m_impl->shadow_atlas_initialized ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                m_impl->shadow_atlas_initialized
                    ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
                    : VK_PIPELINE_STAGE_2_NONE,
                m_impl->shadow_atlas_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

            VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            depth_att.imageView = sa.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depth_att.clearValue.depthStencil = { 1.0f, 0u };

            VkRenderingInfo sri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
            sri.renderArea = { { 0, 0 }, { m_impl->shadow_atlas_size, m_impl->shadow_atlas_height } };
            sri.layerCount = 1u;
            sri.pDepthAttachment = &depth_att;

            vkCmdBeginRendering(cmd, &sri);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
            const VkShaderStageFlags k_push_stages =
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

            auto draw_static_world = [&](uint32_t s_idx, const scene::FrustumPlanes& tile_frustum) {
                // Shadow visibility is defined by the light, independently of camera PVS.
                auto& tile = m_impl->static_shadow_tiles[s_idx];
                if (!tile.valid || tile.view_proj != shadow_slots[s_idx].light_view_proj) {
                    tile.draws.clear();
                    tile.view_proj = shadow_slots[s_idx].light_view_proj;
                    tile.valid = true;
                    for (const auto& range : m_impl->static_shadow_world) {
                        if (!tile_frustum.intersects_aabb(range.bounds_min, range.bounds_max)) continue;
                        if (!tile.draws.empty()) {
                            auto& prev = tile.draws.back();
                            if (detail::can_merge_shadow_ranges(prev.firstIndex, prev.indexCount, range.first_index,
                                                                range.index_count)) {
                                prev.indexCount += range.index_count;
                                continue;
                            }
                        }
                        tile.draws.push_back({ range.index_count, 1u, range.first_index, 0, 0u });
                    }
                }
                if (!tile.draws.empty()) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_impl->vk_shadow_world_pipe);
                    ++pipe_binds;
                    const auto start =
                        m_impl->draw_ring_slot * k_max_indirect_cmds_per_frame + m_impl->indirect_cmd_cursor;
                    const auto count = static_cast<uint32_t>(tile.draws.size());
                    if (m_impl->indirect_cmds_mapped &&
                        count <= k_max_indirect_cmds_per_frame - m_impl->indirect_cmd_cursor) {
                        std::memcpy(m_impl->indirect_cmds_mapped + start, tile.draws.data(),
                                    count * sizeof(VkDrawIndexedIndirectCommand));
                        m_impl->indirect_cmd_cursor += count;
                        m_impl->flush_indirect_run(cmd, start, count, draw_calls);
                    } else {
                        for (const auto& draw : tile.draws) {
                            vkCmdDrawIndexed(cmd, draw.indexCount, 1u, draw.firstIndex, 0, 0);
                            ++draw_calls;
                        }
                    }
                }
            };

            bool dynamic_only = false;
            auto emit_mdi_shadow_bucket = [&](const std::vector<Impl::ShadowCasterCmd>& bucket, VkPipeline pipe,
                                              const scene::FrustumPlanes& frustum) {
                if (bucket.empty() || pipe == VK_NULL_HANDLE) return;
                uint32_t run_start = 0u;
                uint32_t run_count = 0u;
                for (const auto& sc : bucket) {
                    if (dynamic_only && !sc.dynamic) continue;
                    if (!frustum.intersects_aabb(sc.bounds_min, sc.bounds_max)) continue;
                    uint32_t cmd_idx = 0u;
                    if (!m_impl->push_indirect_cmd(sc.index_count, sc.first_index, sc.draw_idx, cmd_idx,
                                                   sc.vertex_offset))
                        break;
                    if (run_count == 0u) run_start = cmd_idx;
                    run_count += 1u;
                }
                if (run_count > 0u) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    pipe_binds += 1u;
                    m_impl->flush_indirect_run(cmd, run_start, run_count, draw_calls);
                }
            };

            for (uint32_t s_idx = 0; s_idx < atlas_tile_count; ++s_idx) {
                if (shadow_slots[s_idx].uv_rect.z <= 0.0f) continue;
                const uint32_t tx = (s_idx % k_shadow_atlas_tiles_x) * tile_size;
                const uint32_t ty = (s_idx / k_shadow_atlas_tiles_x) * tile_size;
                dynamic_only = !contact_depth && (std::bit_cast<uint32_t>(shadow_slots[s_idx].params.w) &
                                                  k_shadow_flag_dynamic_only) != 0u;
                const uint32_t width = contact_depth ? rw : tile_size;
                const uint32_t height = contact_depth ? rh : tile_size;
                VkViewport svp{};
                svp.x = static_cast<float>(tx);
                svp.y = static_cast<float>(ty + height);
                svp.width = static_cast<float>(width);
                svp.height = -static_cast<float>(height);
                svp.minDepth = 0.0f;
                svp.maxDepth = 1.0f;
                vkCmdSetViewport(cmd, 0, 1, &svp);

                VkRect2D ssc{};
                ssc.offset = { static_cast<int32_t>(tx), static_cast<int32_t>(ty) };
                ssc.extent = { width, height };
                vkCmdSetScissor(cmd, 0, 1, &ssc);

                const scene::FrustumPlanes tile_frustum =
                    scene::FrustumPlanes::from_view_proj_vulkan_zo(shadow_slots[s_idx].light_view_proj);
                const ShadowPushConstants base_pc{ shadow_slots[s_idx].light_view_proj };
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(base_pc), &base_pc);
                push_bytes += static_cast<uint32_t>(sizeof(base_pc));

                // 1. World casters (MDI for static world, direct for dynamic brush entities)
                if (m_impl->vertex_buffer.is_valid() && m_impl->index_buffer.is_valid() &&
                    ((!dynamic_only && (!m_impl->static_shadow_world.empty() || !m_impl->scratch_sw_at.empty())) ||
                     !m_impl->scratch_sw_dyn.empty())) {
                    const VkBuffer vb = rhi->get_vk_buffer(m_impl->vertex_buffer);
                    const VkBuffer ib = rhi->get_vk_buffer(m_impl->index_buffer);
                    const VkDeviceSize vb_off = 0;
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
                    vkCmdBindIndexBuffer(cmd, ib, 0, m_impl->world_index_type);

                    if (!dynamic_only) {
                        draw_static_world(s_idx, tile_frustum);
                        emit_mdi_shadow_bucket(m_impl->scratch_sw_at, m_impl->vk_shadow_world_at_pipe, tile_frustum);
                    }

                    if (!m_impl->scratch_sw_dyn.empty()) {
                        VkPipeline active = VK_NULL_HANDLE;
                        bool pushed_dyn = false;
                        for (const auto& sc : m_impl->scratch_sw_dyn) {
                            if (!tile_frustum.intersects_aabb(sc.bounds_min, sc.bounds_max)) continue;
                            VkPipeline want =
                                sc.alpha_test ? m_impl->vk_shadow_world_at_pipe : m_impl->vk_shadow_world_pipe;
                            if (want == VK_NULL_HANDLE) continue;
                            if (want != active) {
                                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, want);
                                active = want;
                                pipe_binds += 1u;
                            }
                            const ShadowPushConstants dpc{ shadow_slots[s_idx].light_view_proj * sc.model };
                            vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(dpc), &dpc);
                            push_bytes += static_cast<uint32_t>(sizeof(dpc));
                            pushed_dyn = true;
                            vkCmdDrawIndexed(cmd, sc.index_count, 1u, sc.first_index, 0, sc.draw_idx);
                            draw_calls += 1u;
                        }
                        if (pushed_dyn) {
                            vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(base_pc), &base_pc);
                            push_bytes += static_cast<uint32_t>(sizeof(base_pc));
                        }
                    }
                }

                // 2. Static prop casters (MDI)
                if (m_impl->prop_vertex_buffer.is_valid() && m_impl->prop_index_buffer.is_valid() &&
                    (!m_impl->scratch_sp_opq.empty() || !m_impl->scratch_sp_at.empty())) {
                    const VkBuffer vb = rhi->get_vk_buffer(m_impl->prop_vertex_buffer);
                    const VkBuffer ib = rhi->get_vk_buffer(m_impl->prop_index_buffer);
                    const VkDeviceSize vb_off = 0;
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
                    vkCmdBindIndexBuffer(cmd, ib, 0, m_impl->prop_index_type);
                    emit_mdi_shadow_bucket(m_impl->scratch_sp_opq, m_impl->vk_shadow_prop_pipe, tile_frustum);
                    emit_mdi_shadow_bucket(m_impl->scratch_sp_at, m_impl->vk_shadow_prop_at_pipe, tile_frustum);
                }

                // 3. Skinned prop casters (MDI)
                if (m_impl->skinned_vertex_buffer.is_valid() && m_impl->skinned_index_buffer.is_valid() &&
                    (!m_impl->scratch_ssk_opq.empty() || !m_impl->scratch_ssk_at.empty())) {
                    const VkBuffer vb = rhi->get_vk_buffer(m_impl->skinned_vertex_buffer);
                    const VkBuffer ib = rhi->get_vk_buffer(m_impl->skinned_index_buffer);
                    const VkDeviceSize vb_off = 0;
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
                    vkCmdBindIndexBuffer(cmd, ib, 0, m_impl->skinned_index_type);
                    emit_mdi_shadow_bucket(m_impl->scratch_ssk_opq, m_impl->vk_shadow_prop_skinned_pipe, tile_frustum);
                    emit_mdi_shadow_bucket(m_impl->scratch_ssk_at, m_impl->vk_shadow_prop_skinned_at_pipe,
                                           tile_frustum);
                }
            }
            vkCmdEndRendering(cmd);

            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, sa.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            m_impl->shadow_atlas_initialized = true;
            m_impl->last_shadow_hash = sh_hash;
        }
    }

    bool rt_tlas_ready = false;
    if (rt_contact_active || rt_materials_active || rt_water_active) {
        m_impl->scratch_rt_brushes.clear();
        m_impl->scratch_rt_props.clear();
        m_impl->scratch_rt_skinned.clear();
        auto dyn_view = m_impl->render_registry.view<DynamicEntityStateComponent>();
        for (entt::entity de : dyn_view) {
            const auto& st = dyn_view.get<DynamicEntityStateComponent>(de);
            if (st.entity_id == scene::k_invalid_index) continue;
            const glm::quat q(st.active_quat.w, st.active_quat.x, st.active_quat.y, st.active_quat.z);
            m_impl->scratch_rt_brushes.push_back(RtDynamicBrushFrameState{
                .entity_id = st.entity_id,
                .model_matrix = st.active_model,
                .visible = st.active_visible,
            });
            m_impl->scratch_rt_props.push_back(RtDynamicPropFrameState{
                .entity_id = st.entity_id,
                .model_pos = st.active_pos,
                .model_quat = q,
                .body_group = st.active_body_group,
                .visible = st.active_visible,
            });
            if (st.skeleton_index != scene::k_invalid_index && st.active_bone_offset != UINT32_MAX) {
                m_impl->scratch_rt_skinned.push_back(RtSkinnedFrameState{
                    .entity_id = st.entity_id,
                    .model_pos = st.active_pos,
                    .model_quat = q,
                    .bone_offset = st.active_bone_offset,
                    .body_group = st.active_body_group,
                    .visible = st.active_visible,
                });
            }
        }
        RtFrameUpdateInput rt_frame{};
        rt_frame.dynamic_brushes = m_impl->scratch_rt_brushes;
        rt_frame.dynamic_props = m_impl->scratch_rt_props;
        rt_frame.skinned_entities = m_impl->scratch_rt_skinned;
        rt_tlas_ready = m_impl->rt_scene.record_frame_update(cmd, m_impl->draw_ring_slot, rt_frame);
        if (!rt_tlas_ready) {
            rt_contact_active = false;
            rt_materials_active = false;
            rt_water_active = false;
            // Clear stale SLW_FRAME_META_RT_* bits in GPU FrameGlobals so shaders never sample untraced RT targets.
            if (fg_buf != VK_NULL_HANDLE) {
                fg.shadow_and_vol_meta.w &=
                    ~(k_frame_meta_flag_rt_contact | k_frame_meta_flag_rt_reflect | k_frame_meta_flag_rt_water);
                VkBufferMemoryBarrier2 pre_clr{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                pre_clr.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit |
                                       VK_PIPELINE_STAGE_2_CLEAR_BIT;
                pre_clr.srcAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                pre_clr.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
                pre_clr.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                pre_clr.buffer = fg_buf;
                pre_clr.offset = 0;
                pre_clr.size = sizeof(fg);
                VkDependencyInfo dep_pre{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep_pre.bufferMemoryBarrierCount = 1;
                dep_pre.pBufferMemoryBarriers = &pre_clr;
                vkCmdPipelineBarrier2(cmd, &dep_pre);

                vkCmdUpdateBuffer(cmd, fg_buf, 0, sizeof(fg), &fg);

                VkBufferMemoryBarrier2 post_clr{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                post_clr.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
                post_clr.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                post_clr.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit;
                post_clr.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
                post_clr.buffer = fg_buf;
                post_clr.offset = 0;
                post_clr.size = sizeof(fg);
                VkDependencyInfo dep_post{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep_post.bufferMemoryBarrierCount = 1;
                dep_post.pBufferMemoryBarriers = &post_clr;
                vkCmdPipelineBarrier2(cmd, &dep_post);
            }
        }
    }

    // Opaque 1x RT prepass (Depth + Normal/ReflectMask) + VK_KHR_ray_tracing_pipeline dispatch for
    // RT Contact Shadows and Opaque Material Reflections.
    if (rt_tlas_ready && (rt_contact_active || rt_materials_active) && m_impl->rt_targets_allocated) {
        const auto rt_depth_info = rhi->get_vk_texture(m_impl->rt_opaque_depth_tex);
        const auto rt_norm_info = rhi->get_vk_texture(m_impl->rt_normal_mask_tex);
        const auto rt_vis_info = rhi->get_vk_texture(m_impl->rt_contact_vis_tex);
        const auto rt_refl_info = rhi->get_vk_texture(m_impl->rt_reflect_tex);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_depth_info.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_norm_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color_att.imageView = rt_norm_info.view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color_att.clearValue.color.float32[0] = 0.0f;
        color_att.clearValue.color.float32[1] = 0.0f;
        color_att.clearValue.color.float32[2] = 0.0f;
        color_att.clearValue.color.float32[3] = 0.0f;

        VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        depth_att.imageView = rt_depth_info.view;
        depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth_att.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { rw, rh } };
        ri.layerCount = 1u;
        ri.colorAttachmentCount = 1u;
        ri.pColorAttachments = &color_att;
        ri.pDepthAttachment = &depth_att;

        vkCmdBeginRendering(cmd, &ri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, rw, rh);
        const VkDescriptorSet set0 = rhi->bindless_descriptor_set();
        const VkPipelineLayout layout = rhi->shared_pipeline_layout();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0u, 1u, &set0, 0u, nullptr);
        constexpr VkShaderStageFlags k_push_stages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        const VkBuffer rt_vb = rhi->get_vk_buffer(m_impl->vertex_buffer);
        const VkBuffer rt_ib = rhi->get_vk_buffer(m_impl->index_buffer);
        const VkBuffer rt_pvb = rhi->get_vk_buffer(m_impl->prop_vertex_buffer);
        const VkBuffer rt_pib = rhi->get_vk_buffer(m_impl->prop_index_buffer);
        const VkBuffer rt_svb = rhi->get_vk_buffer(m_impl->skinned_vertex_buffer);
        const VkBuffer rt_sib = rhi->get_vk_buffer(m_impl->skinned_index_buffer);
        const bool rt_has_props = (rt_pvb != VK_NULL_HANDLE && rt_pib != VK_NULL_HANDLE) ||
                                  (rt_svb != VK_NULL_HANDLE && rt_sib != VK_NULL_HANDLE);

        // Draw opaque & alpha-test world brushes
        if (rt_vb != VK_NULL_HANDLE && rt_ib != VK_NULL_HANDLE) {
            const VkDeviceSize vb_off = 0;
            vkCmdBindVertexBuffers(cmd, 0u, 1u, &rt_vb, &vb_off);
            vkCmdBindIndexBuffer(cmd, rt_ib, 0u, m_impl->world_index_type);
            VkPipeline cur_pipe = VK_NULL_HANDLE;
            auto draw_world_prepass = [&](std::span<const entt::entity> list) {
                for (entt::entity e : list) {
                    const auto& b = m_impl->render_registry.get<RenderWorldBatchComponent>(e);
                    const auto& cb = m_impl->render_registry.get<CullBoundsComponent>(e);
                    if (b.material_index >= m_impl->gpu_materials.size()) continue;
                    const auto& mat = m_impl->gpu_materials[b.material_index];
                    const uint32_t didx = m_impl->alloc_world_draw(m_impl->build_world_draw_data(b, cb, mat, camera));
                    if (didx == UINT32_MAX) break;
                    const bool no_cull = mat.no_cull || camera.debug_no_cull;
                    const VkPipeline p =
                        no_cull ? m_impl->vk_rt_prepass_world_nocull_pipe : m_impl->vk_rt_prepass_world_cull_pipe;
                    if (p != cur_pipe) {
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
                        cur_pipe = p;
                    }
                    glm::mat4 mvp = world_view_proj;
                    if (const auto* link = m_impl->render_registry.try_get<DynamicEntityLinkComponent>(e);
                        link && link->state_entity != entt::null) {
                        mvp = world_view_proj *
                              m_impl->render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model;
                    }
                    const WorldPushConstants pc{ mvp };
                    vkCmdPushConstants(cmd, layout, k_push_stages, 0u, sizeof(pc), &pc);
                    vkCmdDrawIndexed(cmd, b.index_count, 1u, b.first_index, 0, didx);
                }
            };
            draw_world_prepass(vis.world_opaque);
            draw_world_prepass(vis.world_alpha_test);
        }

        // Draw opaque & alpha-test rigid & skinned props
        if (rt_has_props) {
            const PropPushConstants pc{ world_view_proj };
            vkCmdPushConstants(cmd, layout, k_push_stages, 0u, sizeof(pc), &pc);
            VkPipeline cur_pipe = VK_NULL_HANDLE;
            bool bound_skinned = false;
            bool bound_any = false;
            auto draw_prop_prepass = [&](std::span<const entt::entity> list) {
                for (entt::entity e : list) {
                    const auto& pb = m_impl->render_registry.get<RenderPropBatchComponent>(e);
                    const auto& cb = m_impl->render_registry.get<CullBoundsComponent>(e);
                    if (pb.material_index >= m_impl->gpu_materials.size()) continue;
                    const auto& mat = m_impl->gpu_materials[pb.material_index];
                    PropDrawDataGpu pd{};
                    if (!m_impl->build_prop_draw_data(e, pb, cb, mat, camera, pd)) continue;
                    const uint32_t didx = m_impl->alloc_prop_draw(pd);
                    if (didx == UINT32_MAX) break;
                    if (!bound_any || bound_skinned != pb.is_skinned) {
                        const VkBuffer v = pb.is_skinned ? rt_svb : rt_pvb;
                        const VkBuffer idx_b = pb.is_skinned ? rt_sib : rt_pib;
                        if (v == VK_NULL_HANDLE || idx_b == VK_NULL_HANDLE) continue;
                        const VkDeviceSize vb_off = 0;
                        vkCmdBindVertexBuffers(cmd, 0u, 1u, &v, &vb_off);
                        vkCmdBindIndexBuffer(cmd, idx_b, 0u,
                                             pb.is_skinned ? m_impl->skinned_index_type : m_impl->prop_index_type);
                        bound_skinned = pb.is_skinned;
                        bound_any = true;
                    }
                    const bool no_cull = mat.no_cull || camera.debug_no_cull;
                    const VkPipeline p = pb.is_skinned
                                             ? (no_cull ? m_impl->vk_rt_prepass_skinned_nocull_pipe
                                                        : m_impl->vk_rt_prepass_skinned_cull_pipe)
                                             : (no_cull ? m_impl->vk_rt_prepass_prop_nocull_pipe
                                                        : m_impl->vk_rt_prepass_prop_cull_pipe);
                    if (p != cur_pipe) {
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
                        cur_pipe = p;
                    }
                    vkCmdDrawIndexed(cmd, pb.index_count, 1u, pb.first_index, pb.vertex_offset, didx);
                }
            };
            draw_prop_prepass(world_prop_opaque);
            draw_prop_prepass(world_prop_alpha_test);
        }
        vkCmdEndRendering(cmd);

        // Transition prepass depth/normal -> SHADER_READ_ONLY_OPTIMAL for RayGen
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_depth_info.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_norm_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

        const uint32_t rt_depth_idx = rhi->get_bindless_index(m_impl->rt_opaque_depth_tex);
        const uint32_t rt_norm_idx = rhi->get_bindless_index(m_impl->rt_normal_mask_tex);

        if (rt_contact_active) {
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, rt_vis_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

            RtTracePushConstantsGpu pc{};
            pc.trace_width = rw;
            pc.trace_height = rh;
            pc.full_width = rw;
            pc.full_height = rh;
            pc.depth_tex_idx = rt_depth_idx;
            pc.normal_mask_tex_idx = rt_norm_idx;
            pc.out_rw_slot = 3u;
            pc.tlas_slot = m_impl->draw_ring_slot;
            pc.flags = 0u;
            pc.max_reflect_dist = 56.0f;
            pc.z_near = camera.z_near;
            pc.z_far = camera.z_far;
            m_impl->rt_pipeline.cmd_trace_contact_shadow(cmd, rw, rh, pc);

            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, rt_vis_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }

        if (rt_materials_active) {
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, rt_refl_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

            RtTracePushConstantsGpu pc{};
            pc.trace_width = rt_refl_w;
            pc.trace_height = rt_refl_h;
            pc.full_width = rw;
            pc.full_height = rh;
            pc.depth_tex_idx = rt_depth_idx;
            pc.normal_mask_tex_idx = rt_norm_idx;
            pc.out_rw_slot = 6u;
            pc.tlas_slot = m_impl->draw_ring_slot;
            pc.flags = (m_impl->rt_scene.has_sky3d_tlas() ? k_rt_trace_flag_has_sky3d : 0u) |
                       (rt_half_res ? k_rt_trace_flag_half_res : 0u);
            pc.max_reflect_dist = 8192.0f;
            pc.z_near = camera.z_near;
            pc.z_far = camera.z_far;
            m_impl->rt_pipeline.cmd_trace_opaque_reflect(cmd, rt_refl_w, rt_refl_h, pc);

            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, rt_refl_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
    }

    // Water RT prepass (wave-perturbed normal + depth) + RayGenWaterReflect dispatch (when WaterDetail::RayTraced).
    if (rt_tlas_ready && rt_water_active && !world_water.empty() && m_impl->rt_targets_allocated &&
        m_impl->vk_rt_water_prepass_pipe != VK_NULL_HANDLE) {
        const auto rt_wd_info = rhi->get_vk_texture(m_impl->rt_water_depth_tex);
        const auto rt_wn_info = rhi->get_vk_texture(m_impl->rt_water_normal_tex);
        const auto rt_wr_info = rhi->get_vk_texture(m_impl->rt_water_reflect_tex);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wd_info.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wn_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo wcolor_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        wcolor_att.imageView = rt_wn_info.view;
        wcolor_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        wcolor_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        wcolor_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        wcolor_att.clearValue.color.float32[0] = 0.0f;
        wcolor_att.clearValue.color.float32[1] = 0.0f;
        wcolor_att.clearValue.color.float32[2] = 0.0f;
        wcolor_att.clearValue.color.float32[3] = 0.0f;

        VkRenderingAttachmentInfo wdepth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        wdepth_att.imageView = rt_wd_info.view;
        wdepth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        wdepth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        wdepth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        wdepth_att.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo wri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        wri.renderArea = { { 0, 0 }, { rt_refl_w, rt_refl_h } };
        wri.layerCount = 1u;
        wri.colorAttachmentCount = 1u;
        wri.pColorAttachments = &wcolor_att;
        wri.pDepthAttachment = &wdepth_att;

        vkCmdBeginRendering(cmd, &wri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, rt_refl_w, rt_refl_h);
        const VkDescriptorSet set0 = rhi->bindless_descriptor_set();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rhi->shared_pipeline_layout(), 0u, 1u, &set0, 0u,
                                nullptr);
        const VkBuffer wvb = rhi->get_vk_buffer(m_impl->water_vertex_buffer);
        const VkBuffer wib = rhi->get_vk_buffer(m_impl->water_index_buffer);
        uint32_t w_draws = 0u, w_pipes = 0u, w_push = 0u;
        m_impl->draw_water_list(cmd, world_water, wvb, wib, world_view_proj, camera.origin, 0u, 0u, false, false, true,
                                false, w_draws, w_pipes, w_push, m_impl->vk_rt_water_prepass_pipe);
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wd_info.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wn_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wr_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        RtTracePushConstantsGpu wpc{};
        wpc.trace_width = rt_refl_w;
        wpc.trace_height = rt_refl_h;
        wpc.full_width = rw;
        wpc.full_height = rh;
        wpc.depth_tex_idx = rhi->get_bindless_index(m_impl->rt_water_depth_tex);
        wpc.normal_mask_tex_idx = rhi->get_bindless_index(m_impl->rt_water_normal_tex);
        wpc.out_rw_slot = 7u;
        wpc.tlas_slot = m_impl->draw_ring_slot;
        wpc.flags = (m_impl->rt_scene.has_sky3d_tlas() ? k_rt_trace_flag_has_sky3d : 0u) |
                    (rt_half_res ? k_rt_trace_flag_half_res : 0u);
        wpc.max_reflect_dist = 8192.0f;
        wpc.z_near = camera.z_near;
        wpc.z_far = camera.z_far;
        m_impl->rt_pipeline.cmd_trace_water_reflect(cmd, rt_refl_w, rt_refl_h, wpc);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wr_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 2u);
    }

    m_stats.cpu_shadow_ms =
        gpu_query ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - shadow_start).count()
                  : 0.0;

    // Prepare attachments
    if (use_msaa) {
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, hdr_msaa.image, VK_IMAGE_ASPECT_COLOR_BIT,
            m_impl->hdr_msaa_initialized ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            m_impl->hdr_msaa_initialized ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        m_impl->hdr_msaa_initialized = true;
    }

    {
        VkPipelineStageFlags2 src_depth_stage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 src_depth_access = 0;
        if (m_impl->depth_msaa_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
            src_depth_stage =
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            src_depth_access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        } else if (m_impl->depth_msaa_layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL) {
            src_depth_stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            src_depth_access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        }
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, depth_msaa.image, VK_IMAGE_ASPECT_DEPTH_BIT, m_impl->depth_msaa_layout,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, src_depth_stage, src_depth_access,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        m_impl->depth_msaa_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    }

    rhi::vk::VkDeviceContext::cmd_transition_image(
        cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT,
        m_impl->hdr_resolve_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        m_impl->hdr_resolve_initialized
            ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
            : VK_PIPELINE_STAGE_2_NONE,
        m_impl->hdr_resolve_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    m_impl->hdr_resolve_initialized = true;

    if (need_water_refract && use_msaa) {
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, hdr_refract.image, VK_IMAGE_ASPECT_COLOR_BIT,
            m_impl->hdr_refract_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            m_impl->hdr_refract_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            m_impl->hdr_refract_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        m_impl->hdr_refract_initialized = true;
    }

    const VkBuffer vb = rhi->get_vk_buffer(m_impl->vertex_buffer);
    const VkBuffer ib = rhi->get_vk_buffer(m_impl->index_buffer);
    const VkBuffer wvb = rhi->get_vk_buffer(m_impl->water_vertex_buffer);
    const VkBuffer wib = rhi->get_vk_buffer(m_impl->water_index_buffer);
    const VkBuffer pvb = rhi->get_vk_buffer(m_impl->prop_vertex_buffer);
    const VkBuffer pib = rhi->get_vk_buffer(m_impl->prop_index_buffer);
    const VkBuffer svb = rhi->get_vk_buffer(m_impl->skinned_vertex_buffer);
    const VkBuffer sib = rhi->get_vk_buffer(m_impl->skinned_index_buffer);
    const bool has_any_prop_geo =
        (pvb != VK_NULL_HANDLE && pib != VK_NULL_HANDLE) || (svb != VK_NULL_HANDLE && sib != VK_NULL_HANDLE);

    glm::vec3 sky_ref = sky_cam_pos;
    if (!m_impl->has_scene || !m_impl->cull_scene.skybox_3d.has_value()) {
        sky_ref = camera.origin;
    }
    const glm::vec3 cam_right = -basis.left;
    const glm::vec3 cam_up = basis.up;

    auto set_viewport_sized = [&](uint32_t w, uint32_t h, float minDepth, float maxDepth) {
        VkViewport vp{};
        vp.x = 0.0f;
        vp.y = static_cast<float>(h);
        vp.width = static_cast<float>(w);
        vp.height = -static_cast<float>(h);
        vp.minDepth = minDepth;
        vp.maxDepth = maxDepth;
        vkCmdSetViewport(cmd, 0, 1, &vp);
    };

    auto set_depth_range_viewport = [&](float minDepth, float maxDepth) {
        set_viewport_sized(rw, rh, minDepth, maxDepth);
    };

    auto draw_sky2d_with = [&](const glm::mat4& vp_mat, uint32_t w, uint32_t h, VkPipeline pipe) {
        if (!m_impl->has_scene || pipe == VK_NULL_HANDLE) return;
        set_viewport_sized(w, h, 0.0f, 1.0f);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        pipe_binds += 1u;
        for (uint32_t face = 0; face < 6u; ++face) {
            if (!m_impl->sky_face_present[face]) continue;
            SkyPushConstants spc{};
            spc.view_proj = vp_mat;
            spc.face_tex_index = m_impl->sky_face_bindless[face];
            spc.face_index = face;
            spc.hdr_mode = m_impl->sky_face_hdr_mode[face];
            spc.v_scale = m_impl->sky_face_v_scale[face];
            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(spc), &spc);
            push_bytes += static_cast<uint32_t>(sizeof(spc));
            vkCmdDraw(cmd, 6, 1, 0, 0);
            draw_calls += 1u;
        }
    };

    const VkQueryPool statistics = gpu_query ? gpu_query->statistics : VK_NULL_HANDLE;
    if (statistics) {
        vkCmdResetQueryPool(cmd, statistics, 0, FrameGpuQuery::k_statistics_count);
        vkCmdBeginQuery(cmd, statistics, 0, 0);
    }
    if (m_impl->monitor_color_tex.is_valid() && m_impl->monitor_depth_tex.is_valid() &&
        !m_impl->monitor_cameras.empty()) {
        const auto& feed = m_impl->monitor_cameras.front();
        const auto color = rhi->get_vk_texture(m_impl->monitor_color_tex);
        const auto depth = rhi->get_vk_texture(m_impl->monitor_depth_tex);
        const auto feed_basis = math::qangle_to_basis(feed.angles);
        const auto feed_view = glm::lookAtRH(feed.origin, feed.origin + feed_basis.forward, feed_basis.up);
        const auto feed_projection = math::make_perspective_vulkan_zo(feed.fov, 1.0f, 4.0f, 16384.0f);
        const auto feed_vp = feed_projection * feed_view;
        const auto frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(feed_vp);
        auto update_feed_globals = [&](const FrameGlobalsGpu& globals) {
            VkBufferMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.buffer = fg_buf;
            barrier.size = sizeof(globals);
            VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dependency.bufferMemoryBarrierCount = 1;
            dependency.pBufferMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &dependency);
            vkCmdUpdateBuffer(cmd, fg_buf, 0, sizeof(globals), &globals);
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
            vkCmdPipelineBarrier2(cmd, &dependency);
        };
        FrameGlobalsGpu feed_globals = fg;
        feed_globals.cam_pos_and_time = glm::vec4(feed.origin, frame_time);
        feed_globals.cam_forward_and_dt = glm::vec4(feed_basis.forward, frame_dt);
        feed_globals.viewport_and_sky_scale.x = static_cast<float>(feed.resolution);
        feed_globals.viewport_and_sky_scale.y = static_cast<float>(feed.resolution);
        // The monitor shaders evaluate the shared lights directly. Main-view sun cascades
        // cannot be used for the camera's independent view.
        feed_globals.shadow_and_vol_meta.x = 0u;
        feed_globals.fog_flags.x = 0.0f;
        std::array<uint32_t, k_max_gpu_lights> feed_light_indices{};
        uint32_t feed_light_count = 0;
        for (uint32_t i = 0; i < total_gpu_lights; ++i) {
            const auto& light = gpu_lights[i];
            if (!detail::monitor_light_may_contribute(frustum, light.position, light.radius, i >= dir_light_offset))
                continue;
            feed_light_indices[feed_light_count++] = i;
        }
        feed_globals.shadow_and_vol_meta.y = feed_light_count;
        if (feed_light_count > 0u) {
            const VkBuffer index_buffer = rhi->get_vk_buffer(m_impl->cluster_indices_buffer);
            const VkDeviceSize offset = static_cast<VkDeviceSize>(k_cluster_index_pool_capacity) * sizeof(uint32_t);
            const VkDeviceSize size = static_cast<VkDeviceSize>(feed_light_count) * sizeof(uint32_t);
            VkBufferMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                    VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.buffer = index_buffer;
            barrier.offset = offset;
            barrier.size = size;
            VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dependency.bufferMemoryBarrierCount = 1;
            dependency.pBufferMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &dependency);
            vkCmdUpdateBuffer(cmd, index_buffer, offset, size, feed_light_indices.data());
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            vkCmdPipelineBarrier2(cmd, &dependency);
        }
        update_feed_globals(feed_globals);
        auto& feed_world = m_impl->scratch_monitor_world;
        auto& feed_props = m_impl->scratch_monitor_props;
        auto& feed_world_translucent = m_impl->scratch_monitor_translucent_world;
        auto& feed_props_translucent = m_impl->scratch_monitor_translucent_props;
        feed_world.clear();
        feed_props.clear();
        feed_world_translucent.clear();
        feed_props_translucent.clear();
        auto world_batches = m_impl->render_registry.view<const RenderWorldBatchComponent, const CullBoundsComponent>();
        for (auto [entity, batch, bounds] : world_batches.each()) {
            if (bounds.is_3d_skybox || batch.is_water || batch.index_count == 0 ||
                batch.material_index >= m_impl->gpu_materials.size())
                continue;
            const auto& material = m_impl->gpu_materials[batch.material_index];
            // The feed cannot sample itself or the main view's refraction target while rendering.
            if ((material.base_flags & (k_mat_flag_world_monitor | k_mat_flag_refract)) != 0u) continue;
            glm::vec3 bmin = bounds.bounds_min, bmax = bounds.bounds_max;
            if (const auto* link = m_impl->render_registry.try_get<DynamicEntityLinkComponent>(entity)) {
                if (link->state_entity == entt::null) continue;
                const auto& state = m_impl->render_registry.get<DynamicEntityStateComponent>(link->state_entity);
                if (!state.active_visible) continue;
                math::transform_aabb(state.active_model, bounds.bounds_min, bounds.bounds_max, bmin, bmax);
            }
            if (frustum.intersects_aabb(bmin, bmax)) {
                (batch.pass_kind == scene::RenderPassKind::Translucent ? feed_world_translucent : feed_world)
                    .push_back(entity);
            }
        }
        auto prop_batches = m_impl->render_registry.view<const RenderPropBatchComponent, const CullBoundsComponent>();
        for (auto [entity, batch, bounds] : prop_batches.each()) {
            if (bounds.is_3d_skybox || batch.index_count == 0 ||
                batch.material_index >= m_impl->gpu_materials.size()) continue;
            if ((m_impl->gpu_materials[batch.material_index].base_flags & k_mat_flag_refract) != 0u) continue;
            glm::vec3 bmin = bounds.bounds_min, bmax = bounds.bounds_max;
            if (const auto* link = m_impl->render_registry.try_get<DynamicEntityLinkComponent>(entity)) {
                if (link->state_entity == entt::null) continue;
                const auto& state = m_impl->render_registry.get<DynamicEntityStateComponent>(link->state_entity);
                if (!state.active_visible) continue;
                if (batch.body_part_index != scene::k_invalid_index && batch.body_part_model_count > 1u &&
                    batch.body_part_base > 0u &&
                    (state.active_body_group / batch.body_part_base) % batch.body_part_model_count !=
                        batch.sub_model_index)
                    continue;
                math::transform_aabb(state.active_model, bounds.bounds_min, bounds.bounds_max, bmin, bmax);
            }
            if (frustum.intersects_aabb(bmin, bmax)) {
                (batch.pass_kind == scene::RenderPassKind::Translucent ? feed_props_translucent : feed_props)
                    .push_back(entity);
            }
        }
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, color.image, VK_IMAGE_ASPECT_COLOR_BIT,
            m_impl->monitor_color_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            m_impl->monitor_color_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            m_impl->monitor_color_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            m_impl->monitor_depth_initialized ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            m_impl->monitor_depth_initialized
                ? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
                : VK_PIPELINE_STAGE_2_NONE,
            m_impl->monitor_depth_initialized ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        m_impl->monitor_color_initialized = true;
        m_impl->monitor_depth_initialized = true;
        VkRenderingAttachmentInfo ca{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color = { { 0.0f, 0.0f, 0.0f, 1.0f } };
        VkRenderingAttachmentInfo da{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        da.clearValue.depthStencil = { 1.0f, 0u };
        VkRenderingInfo info{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        info.renderArea = { { 0, 0 }, { feed.resolution, feed.resolution } };
        info.layerCount = 1;
        info.colorAttachmentCount = 1;
        info.pColorAttachments = &ca;
        info.pDepthAttachment = &da;
        vkCmdBeginRendering(cmd, &info);
        const VkRect2D scissor{ { 0, 0 }, { feed.resolution, feed.resolution } };
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        set_viewport_sized(feed.resolution, feed.resolution, 0.0f, 1.0f);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE) {
            const VkDeviceSize offset = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &offset);
            vkCmdBindIndexBuffer(cmd, ib, 0, m_impl->world_index_type);
            m_impl->draw_batch_list(cmd, feed_world, feed_vp, feed.origin, scene::RenderPassKind::Opaque, camera,
                                    draw_calls, pipe_binds, push_bytes, Impl::WorldPass::Monitor);
        }
        m_impl->draw_prop_batch_list(cmd, feed_props, pvb, pib, svb, sib, feed_vp, feed.origin,
                                     scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes, false,
                                     Impl::PropLighting::Full, true);
        m_impl->draw_translucent_interleaved(cmd, feed_world_translucent, feed_props_translucent, vb, ib, pvb, pib,
                                             svb, sib, feed.origin, feed_vp, camera, draw_calls, pipe_binds,
                                             push_bytes, true);
        vkCmdEndRendering(cmd);
        update_feed_globals(fg);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, color.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    // Phase 2: 1x planar reflection pass (before Pass A, clipped above dominantPlaneZ)
    if (has_planar_refl) {
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, refl_color.image, VK_IMAGE_ASPECT_COLOR_BIT,
            m_impl->refl_color_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            m_impl->refl_color_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            m_impl->refl_color_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        m_impl->refl_color_initialized = true;

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, refl_depth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            m_impl->refl_depth_initialized ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            m_impl->refl_depth_initialized ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        m_impl->refl_depth_initialized = true;

        VkRenderingAttachmentInfo r_color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        r_color_att.imageView = refl_color.view;
        r_color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        r_color_att.loadOp = (m_impl->has_scene && m_impl->sky_is_complete) ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                                                                            : VK_ATTACHMENT_LOAD_OP_CLEAR;
        r_color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        r_color_att.clearValue.color = { { 0.04f, 0.06f, 0.10f, 1.0f } };

        VkRenderingAttachmentInfo r_depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        r_depth_att.imageView = refl_depth.view;
        r_depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        r_depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        r_depth_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        r_depth_att.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo r_ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        r_ri.renderArea = { { 0, 0 }, { m_impl->refl_width, m_impl->refl_height } };
        r_ri.layerCount = 1;
        r_ri.colorAttachmentCount = 1;
        r_ri.pColorAttachments = &r_color_att;
        r_ri.pDepthAttachment = &r_depth_att;

        vkCmdBeginRendering(cmd, &r_ri);
        VkRect2D r_sc{ { 0, 0 }, { m_impl->refl_width, m_impl->refl_height } };
        // Only upward rays from the mirrored eye can reach water within the shader's +/-2 unit band.
        // In the unmirrored view these are downward rays. Bound the horizon across both screen edges,
        // accounting for roll, and keep the full target for rotor wash or a near-plane crossing.
        if (camera.origin.z - dominant_plane_z > 2.1f && fg.rotor_wash_params.x <= 0.0f) {
            const float up_z = world_view[2][1] / world_proj[1][1];
            const float min_z = -world_view[2][2] - std::abs(world_view[2][0] / world_proj[0][0]);
            if (up_z > 0.001f) {
                // water.hlsl clamps the vertical wave offset to 0.038 UV. Leave room for bilinear filtering.
                const float top = 0.5f * (1.0f + min_z / up_z) - 0.04f;
                const float height = static_cast<float>(m_impl->refl_height);
                const auto skip = static_cast<int32_t>(std::clamp(top * height - 2.0f, 0.0f, height - 1.0f));
                r_sc.offset.y = skip;
                r_sc.extent.height -= static_cast<uint32_t>(skip);
            }
        }
        vkCmdSetScissor(cmd, 0, 1, &r_sc);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);

        set_viewport_sized(m_impl->refl_width, m_impl->refl_height, 0.0f, world_max_depth);
        if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE &&
            (!refl_world_opaque.empty() || !refl_world_alpha_test.empty())) {
            const VkDeviceSize vb_offset = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_offset);
            vkCmdBindIndexBuffer(cmd, ib, 0, m_impl->world_index_type);
            m_impl->draw_batch_list(cmd, refl_world_opaque, refl_view_proj, refl_cam_pos, scene::RenderPassKind::Opaque,
                                    camera, draw_calls, pipe_binds, push_bytes, Impl::WorldPass::Reflection);
            m_impl->draw_batch_list(cmd, refl_world_alpha_test, refl_view_proj, refl_cam_pos,
                                    scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes,
                                    Impl::WorldPass::Reflection);
        }
        if (has_any_prop_geo && (!refl_prop_opaque.empty() || !refl_prop_alpha_test.empty())) {
            m_impl->draw_prop_batch_list(cmd, refl_prop_opaque, pvb, pib, svb, sib, refl_view_proj, refl_cam_pos,
                                         scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes,
                                         true);
            m_impl->draw_prop_batch_list(cmd, refl_prop_alpha_test, pvb, pib, svb, sib, refl_view_proj, refl_cam_pos,
                                         scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes,
                                         true);
        }

        if (has_sky3d_draws && (!refl_sky3d_opaque.empty() || !refl_sky3d_alpha_test.empty() ||
                                !refl_sky3d_prop_opaque.empty() || !refl_sky3d_prop_alpha_test.empty())) {
            set_viewport_sized(m_impl->refl_width, m_impl->refl_height, 0.900f, 0.999f);
            if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE &&
                (!refl_sky3d_opaque.empty() || !refl_sky3d_alpha_test.empty())) {
                const VkDeviceSize vb_offset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_offset);
                vkCmdBindIndexBuffer(cmd, ib, 0, m_impl->world_index_type);
                m_impl->draw_batch_list(cmd, refl_sky3d_opaque, refl_sky3d_view_proj, sky_ref,
                                        scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes,
                                        Impl::WorldPass::Reflection);
                m_impl->draw_batch_list(cmd, refl_sky3d_alpha_test, refl_sky3d_view_proj, sky_ref,
                                        scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes,
                                        Impl::WorldPass::Reflection);
            }
            if (has_any_prop_geo && (!refl_sky3d_prop_opaque.empty() || !refl_sky3d_prop_alpha_test.empty())) {
                m_impl->draw_prop_batch_list(cmd, refl_sky3d_prop_opaque, pvb, pib, svb, sib, refl_sky3d_view_proj,
                                             sky_ref, scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds,
                                             push_bytes, true);
                m_impl->draw_prop_batch_list(cmd, refl_sky3d_prop_alpha_test, pvb, pib, svb, sib, refl_sky3d_view_proj,
                                             sky_ref, scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds,
                                             push_bytes, true);
            }
        }

        draw_sky2d_with(refl_sky2d_view_proj, m_impl->refl_width, m_impl->refl_height, m_impl->vk_refl_skybox_pipe);
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, refl_color.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    if (statistics) vkCmdEndQuery(cmd, statistics, 0);
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 3u);
    }

    const VkPipeline godray_pipe = use_msaa ? m_impl->vk_godray_screen_pipe : m_impl->vk_godray_screen_1x_pipe;
    const bool run_screen_godrays =
        m_impl->has_scene && gfx.volumetric_quality == VolumetricQuality::ScreenSpace &&
        fg.screen_godray_params.z > 0.5f && fg.screen_godray_params.w > 1e-4f &&
        (use_msaa ? rhi->supports_sampled_depth(m_impl->active_samples) : m_impl->depth_1x_bindless != 0u) &&
        m_impl->godray_tex.is_valid() && godray_pipe != VK_NULL_HANDLE &&
        m_impl->vk_godray_composite_pipe != VK_NULL_HANDLE;
    const bool need_post_depth =
        run_screen_godrays || (m_impl->has_scene && gfx.volumetric_quality == VolumetricQuality::Froxel);
    std::chrono::steady_clock::time_point t_after_pass1{};
    std::chrono::steady_clock::time_point t_after_pass2{};
    {
        // Pass A: Opaque + AlphaTest + 3D Skybox + 2D Skybox.
        // When MSAA is active and water needs refraction, Pass A resolves into hdrRefractTex;
        // when 1x AA is active, Pass A renders directly into hdrResolveTex (and copies to hdrRefractTex if needed).
        VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color_att.imageView = use_msaa ? hdr_msaa.view : hdr_resolve.view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        if (use_msaa) {
            if (!has_water_draws) {
                color_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                color_att.resolveImageView = hdr_resolve.view;
                color_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            } else if (need_water_refract) {
                color_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                color_att.resolveImageView = hdr_refract.view;
                color_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            } else {
                color_att.resolveMode = VK_RESOLVE_MODE_NONE;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
        } else {
            color_att.resolveMode = VK_RESOLVE_MODE_NONE;
            color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        }
        color_att.loadOp = (m_impl->has_scene && m_impl->sky_is_complete) ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                                                                          : VK_ATTACHMENT_LOAD_OP_CLEAR;
        color_att.clearValue.color = { { 0.04f, 0.06f, 0.10f, 1.0f } };

        const bool need_post_depth_store = has_water_draws || need_post_depth;
        VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        depth_att.imageView = depth_msaa.view;
        depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_att.storeOp = need_post_depth_store ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth_att.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { rw, rh } };
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &color_att;
        ri.pDepthAttachment = &depth_att;

        vkCmdBeginRendering(cmd, &ri);
        VkRect2D sc{ { 0, 0 }, { rw, rh } };
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);

        // 1. Main Opaque Props -> World Opaque + AlphaTest -> Alpha-Tested Props (maximizes Early-Z occlusion)
        set_depth_range_viewport(0.0f, world_max_depth);
        const bool simple_prop_lighting = !has_local_shadow_or_cookie && sun_cascade_count == 0u;
        const auto prop_lighting = simple_prop_lighting ? Impl::PropLighting::Simple : Impl::PropLighting::Full;
        if (statistics) vkCmdBeginQuery(cmd, statistics, 1, 0);
        if (m_impl->has_scene && has_any_prop_geo && !world_prop_opaque.empty()) {
            m_impl->draw_prop_batch_list(cmd, world_prop_opaque, pvb, pib, svb, sib, world_view_proj, camera.origin,
                                         scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes,
                                         false, prop_lighting, false, rt_contact_active);
        }
        if (statistics) {
            vkCmdEndQuery(cmd, statistics, 1);
            vkCmdBeginQuery(cmd, statistics, 2, 0);
        }
        if (m_impl->has_scene) {
            if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE) {
                const VkDeviceSize vb_offset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_offset);
                vkCmdBindIndexBuffer(cmd, ib, 0, m_impl->world_index_type);
                // Match EvalClusteredWorldDiffuse, including directional lights outside the cluster grid.
                const bool baked_only = (non_baked_point_spot_count == 0u) && !has_non_baked_dir;
                const auto world_pass =
                    baked_only ? Impl::WorldPass::Baked
                               : (has_local_shadow_or_cookie ? Impl::WorldPass::Full : Impl::WorldPass::SimpleLocal);
                m_impl->draw_batch_list(cmd, vis.world_opaque, world_view_proj, camera.origin,
                                        scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes,
                                        world_pass, rt_contact_active);
                m_impl->draw_batch_list(cmd, vis.world_alpha_test, world_view_proj, camera.origin,
                                        scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes,
                                        Impl::WorldPass::Full, rt_contact_active);
            }
        }
        if (statistics) {
            vkCmdEndQuery(cmd, statistics, 2);
            vkCmdBeginQuery(cmd, statistics, 3, 0);
        }
        if (m_impl->has_scene && has_any_prop_geo && !world_prop_alpha_test.empty()) {
            const bool baked_coverage = use_msaa && simple_prop_lighting && !contact_depth && !rt_contact_active &&
                                        !has_non_baked_dir && !debug_clusters;
            const auto alpha_lighting = baked_coverage ? Impl::PropLighting::BakedCoverage : prop_lighting;
            m_impl->draw_prop_batch_list(cmd, world_prop_alpha_test, pvb, pib, svb, sib, world_view_proj, camera.origin,
                                         scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes,
                                         false, alpha_lighting, false, rt_contact_active);
        }

        if (statistics) vkCmdEndQuery(cmd, statistics, 3);
        t_after_pass1 = std::chrono::steady_clock::now();
        if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                                 gpu_query->first_query + 4u);
        }

        // 2. 3D Skybox Opaque + AlphaTest in [0.900, 0.999]
        if (has_sky3d_draws) {
            set_depth_range_viewport(0.900f, 0.999f);
            if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE &&
                (!vis.sky3d_opaque.empty() || !vis.sky3d_alpha_test.empty())) {
                const VkDeviceSize vb_offset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_offset);
                vkCmdBindIndexBuffer(cmd, ib, 0, m_impl->world_index_type);
                m_impl->draw_batch_list(cmd, vis.sky3d_opaque, sky3d_view_proj, sky_ref, scene::RenderPassKind::Opaque,
                                        camera, draw_calls, pipe_binds, push_bytes, Impl::WorldPass::Baked);
                m_impl->draw_batch_list(cmd, vis.sky3d_alpha_test, sky3d_view_proj, sky_ref,
                                        scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes);
            }
            if (has_any_prop_geo && (!sky3d_prop_opaque.empty() || !sky3d_prop_alpha_test.empty())) {
                m_impl->draw_prop_batch_list(cmd, sky3d_prop_opaque, pvb, pib, svb, sib, sky3d_view_proj, sky_ref,
                                             scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes);
                m_impl->draw_prop_batch_list(cmd, sky3d_prop_alpha_test, pvb, pib, svb, sib, sky3d_view_proj, sky_ref,
                                             scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds,
                                             push_bytes);
            }
        }

        // 3. 2D Skybox at z=1.0
        draw_sky2d_with(sky2d_view_proj, rw, rh, m_impl->vk_skybox_pipe);

        if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                                 gpu_query->first_query + 5u);
        }

        if (!has_water_draws) {
            // Single-pass path: draw translucent + sprites directly before resolving into hdrResolveTex
            if (has_sky3d_draws && (!vis.sky3d_translucent.empty() || !sky3d_prop_translucent.empty())) {
                set_depth_range_viewport(0.900f, 0.999f);
                m_impl->draw_translucent_interleaved(cmd, vis.sky3d_translucent, sky3d_prop_translucent, vb, ib, pvb,
                                                     pib, svb, sib, sky_ref, sky3d_view_proj, camera, draw_calls,
                                                     pipe_binds, push_bytes);
            }
            if (has_sky3d_draws && !sky3d_sprites.empty()) {
                set_depth_range_viewport(0.900f, 0.999f);
                m_impl->draw_sprite_list(cmd, sky3d_sprites, sky3d_view_proj, sky_ref, cam_right, cam_up, frame_time,
                                         draw_calls, pipe_binds, push_bytes);
            }
            if (m_impl->has_scene && (!vis.world_translucent.empty() || !world_prop_translucent.empty())) {
                set_depth_range_viewport(0.0f, world_max_depth);
                m_impl->draw_translucent_interleaved(cmd, vis.world_translucent, world_prop_translucent, vb, ib, pvb,
                                                     pib, svb, sib, camera.origin, world_view_proj, camera, draw_calls,
                                                     pipe_binds, push_bytes);
            }
            if (m_impl->has_scene && !world_sprites.empty()) {
                set_depth_range_viewport(0.0f, world_max_depth);
                m_impl->draw_sprite_list(cmd, world_sprites, world_view_proj, camera.origin, cam_right, cam_up,
                                         frame_time, draw_calls, pipe_binds, push_bytes);
            }
        }

        if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                                 gpu_query->first_query + 6u);
        }

        vkCmdEndRendering(cmd);
    }
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 7u);
    }

    // Optional Pass B (only when scene has visible Water): sample hdrRefractTex, draw water + translucent + sprites, resolve to hdrResolveTex.
    // Pass B (only when scene has visible Water):
    //   B1: Render water (back-to-front) with depthMsaa in DEPTH_READ_ONLY_OPTIMAL + STORE_OP_NONE
    //       so water.hlsl reads Texture2DMS<float> directly (zero SAMPLE_ZERO resolve cost).
    //   B2 (only if translucent/sprites follow): Depth-only stamp of water into depthMsaa so
    //       behind-water translucents and sprites remain properly occluded.
    //   B3 (only if translucent/sprites follow): Render translucent/sprites and resolve to hdrResolve.
    if (has_water_draws) {
        const bool has_post_water_draws =
            (has_sky3d_draws &&
             (!vis.sky3d_translucent.empty() || !sky3d_prop_translucent.empty() || !sky3d_sprites.empty())) ||
            !vis.world_translucent.empty() || !world_prop_translucent.empty() || !world_sprites.empty();
        const bool can_sample_depth = !simple_water && rhi->supports_sampled_depth(m_impl->active_samples);
        const bool no_sun_glint = (gfx.lighting_detail == QualityLevel::Low);
        const uint32_t active_refract_idx =
            need_water_refract ? m_impl->hdr_refract_bindless : m_impl->white_fallback_bindless;
        const uint32_t active_depth_1x_idx = (!use_msaa && can_sample_depth) ? m_impl->depth_1x_bindless : 0u;
        const VkImage active_color_img = use_msaa ? hdr_msaa.image : hdr_resolve.image;
        const VkImageView active_color_view = use_msaa ? hdr_msaa.view : hdr_resolve.view;

        if (need_water_refract) {
            if (use_msaa) {
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_refract.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_msaa.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            } else {
                // 1x AA path: copy Pass A opaque color from hdr_resolve -> hdr_refract so water can sample safely.
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT);
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_refract.image, VK_IMAGE_ASPECT_COLOR_BIT,
                    m_impl->hdr_refract_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                    : VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    m_impl->hdr_refract_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                                                    : VK_PIPELINE_STAGE_2_NONE,
                    m_impl->hdr_refract_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                m_impl->hdr_refract_initialized = true;

                VkImageCopy copy_region{};
                copy_region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                copy_region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                copy_region.extent = { rw, rh, 1u };
                vkCmdCopyImage(cmd, hdr_resolve.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, hdr_refract.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_refract.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            }
        } else {
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, active_color_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        }

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, depth_msaa.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                ((can_sample_depth || need_post_depth) ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : 0) |
                (need_post_depth ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : 0),
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                ((can_sample_depth || need_post_depth) ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0));
        m_impl->depth_msaa_layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;

        // Compute conservative screen-space scissor bounds for Pass B1/B2/B3 (tile-aligned to 16x16).
        // When a pass performs an MSAA resolve into hdr_resolve, keep renderArea full-screen so
        // untouched upper-screen pixels are still resolved from Pass A; scissor restricts shading/writes.
        auto compute_pass_b_rect = [&]() -> VkRect2D {
            const VkRect2D full_rect{ { 0, 0 }, { rw, rh } };
            float min_x = static_cast<float>(rw);
            float min_y = static_cast<float>(rh);
            float max_x = 0.0f;
            float max_y = 0.0f;
            bool overflow_near = false;

            auto expand_aabb = [&](const glm::vec3& bmin, const glm::vec3& bmax, const glm::mat4& vp, float z_near_w) {
                if (overflow_near) return;
                const glm::vec3 corners[8] = {
                    { bmin.x, bmin.y, bmin.z }, { bmax.x, bmin.y, bmin.z }, { bmin.x, bmax.y, bmin.z },
                    { bmax.x, bmax.y, bmin.z }, { bmin.x, bmin.y, bmax.z }, { bmax.x, bmin.y, bmax.z },
                    { bmin.x, bmax.y, bmax.z }, { bmax.x, bmax.y, bmax.z },
                };
                for (const auto& c : corners) {
                    const glm::vec4 clip = vp * glm::vec4(c, 1.0f);
                    if (clip.w <= z_near_w + 1e-3f) {
                        overflow_near = true;
                        return;
                    }
                    const float ndc_x = clip.x / clip.w;
                    const float ndc_y = clip.y / clip.w;
                    // Vulkan negative-height viewport: +Y clip maps to y=0 (top).
                    const float px = (ndc_x * 0.5f + 0.5f) * static_cast<float>(rw);
                    const float py = (-ndc_y * 0.5f + 0.5f) * static_cast<float>(rh);
                    min_x = std::min(min_x, px);
                    min_y = std::min(min_y, py);
                    max_x = std::max(max_x, px);
                    max_y = std::max(max_y, py);
                }
            };

            auto expand_ent = [&](entt::entity e, const glm::mat4& vp, float z_near_w) {
                const auto& cb = m_impl->render_registry.get<CullBoundsComponent>(e);
                glm::vec3 bmin = cb.bounds_min;
                glm::vec3 bmax = cb.bounds_max;
                if (const auto* link = m_impl->render_registry.try_get<DynamicEntityLinkComponent>(e);
                    link && link->state_entity != entt::null) {
                    math::transform_aabb(
                        m_impl->render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model,
                        cb.bounds_min, cb.bounds_max, bmin, bmax);
                }
                expand_aabb(bmin, bmax, vp, z_near_w);
            };

            auto expand_sprites = [&](const std::vector<entt::entity>& list, const glm::mat4& vp, float z_near_w) {
                for (entt::entity e : list) {
                    const auto& sc = m_impl->render_registry.get<RenderSpriteComponent>(e);
                    const float base_rad = 0.5f * std::max(sc.base_width, sc.base_height) * sc.active_scale;
                    const float rad = base_rad * 1.42f + std::max(0.0f, sc.drift_amplitude);
                    expand_aabb(sc.active_pos - glm::vec3(rad), sc.active_pos + glm::vec3(rad), vp, z_near_w);
                }
            };

            for (entt::entity e : world_water)
                expand_ent(e, world_view_proj, camera.z_near);
            for (entt::entity e : vis.world_translucent)
                expand_ent(e, world_view_proj, camera.z_near);
            for (entt::entity e : world_prop_translucent)
                expand_ent(e, world_view_proj, camera.z_near);
            expand_sprites(world_sprites, world_view_proj, camera.z_near);
            if (has_sky3d_draws) {
                for (entt::entity e : sky3d_water)
                    expand_ent(e, sky3d_view_proj, 1.0f);
                for (entt::entity e : vis.sky3d_translucent)
                    expand_ent(e, sky3d_view_proj, 1.0f);
                for (entt::entity e : sky3d_prop_translucent)
                    expand_ent(e, sky3d_view_proj, 1.0f);
                expand_sprites(sky3d_sprites, sky3d_view_proj, 1.0f);
            }

            if (overflow_near || max_x <= min_x || max_y <= min_y) {
                return full_rect;
            }
            const int32_t x0 =
                std::clamp(static_cast<int32_t>(std::floor((min_x - 4.0f) / 16.0f)) * 16, 0, static_cast<int32_t>(rw));
            const int32_t y0 =
                std::clamp(static_cast<int32_t>(std::floor((min_y - 4.0f) / 16.0f)) * 16, 0, static_cast<int32_t>(rh));
            const int32_t x1 =
                std::clamp(static_cast<int32_t>(std::ceil((max_x + 4.0f) / 16.0f)) * 16, x0, static_cast<int32_t>(rw));
            const int32_t y1 =
                std::clamp(static_cast<int32_t>(std::ceil((max_y + 4.0f) / 16.0f)) * 16, y0, static_cast<int32_t>(rh));
            const uint32_t w = static_cast<uint32_t>(std::max(0, x1 - x0));
            const uint32_t h = static_cast<uint32_t>(std::max(0, y1 - y0));
            if (w == 0u || h == 0u ||
                (static_cast<uint64_t>(w) * h * 100ull) > (static_cast<uint64_t>(rw) * rh * 85ull)) {
                return full_rect;
            }
            return VkRect2D{ { x0, y0 }, { w, h } };
        };
        const VkRect2D pass_b_sc = compute_pass_b_rect();
        const VkRect2D full_sc{ { 0, 0 }, { rw, rh } };

        // Pass B1: Water surface shading
        {
            const bool b1_resolves = (use_msaa && !has_post_water_draws);
            VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            color_att.imageView = active_color_view;
            color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            if (b1_resolves) {
                color_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                color_att.resolveImageView = hdr_resolve.view;
                color_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            } else {
                color_att.resolveMode = VK_RESOLVE_MODE_NONE;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            color_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;

            VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            depth_att.imageView = depth_msaa.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depth_att.storeOp = VK_ATTACHMENT_STORE_OP_NONE;

            VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
            ri.renderArea = b1_resolves ? full_sc : pass_b_sc;
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &color_att;
            ri.pDepthAttachment = &depth_att;

            vkCmdBeginRendering(cmd, &ri);
            vkCmdSetScissor(cmd, 0, 1, &pass_b_sc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);

            if (has_sky3d_draws && !sky3d_water.empty()) {
                set_depth_range_viewport(0.900f, 0.999f);
                m_impl->draw_water_list(cmd, sky3d_water, wvb, wib, sky3d_view_proj, sky_ref, active_refract_idx, 0u,
                                        false, simple_water, no_sun_glint, false, draw_calls, pipe_binds, push_bytes);
            }
            if (!world_water.empty()) {
                set_depth_range_viewport(0.0f, world_max_depth);
                m_impl->draw_water_list(cmd, world_water, wvb, wib, world_view_proj, camera.origin, active_refract_idx,
                                        active_depth_1x_idx, can_sample_depth, simple_water, no_sun_glint, false,
                                        draw_calls, pipe_binds, push_bytes);
            }
            vkCmdEndRendering(cmd);
        }

        if (has_post_water_draws) {
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, depth_msaa.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                    (can_sample_depth ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE),
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                    (can_sample_depth ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0),
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            m_impl->depth_msaa_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;

            // Pass B2: Depth-only water stamp (ensures behind-water translucents/sprites are occluded)
            if (m_impl->vk_water_depth_only_pipe != VK_NULL_HANDLE) {
                VkRenderingAttachmentInfo d_stamp{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                d_stamp.imageView = depth_msaa.view;
                d_stamp.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                d_stamp.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                d_stamp.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

                VkRenderingInfo d_ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
                d_ri.renderArea = pass_b_sc;
                d_ri.layerCount = 1;
                d_ri.colorAttachmentCount = 0;
                d_ri.pDepthAttachment = &d_stamp;

                vkCmdBeginRendering(cmd, &d_ri);
                vkCmdSetScissor(cmd, 0, 1, &pass_b_sc);
                if (has_sky3d_draws && !sky3d_water.empty()) {
                    set_depth_range_viewport(0.900f, 0.999f);
                    m_impl->draw_water_list(cmd, sky3d_water, wvb, wib, sky3d_view_proj, sky_ref, 0u, 0u, false, false,
                                            false, true, draw_calls, pipe_binds, push_bytes);
                }
                if (!world_water.empty()) {
                    set_depth_range_viewport(0.0f, world_max_depth);
                    m_impl->draw_water_list(cmd, world_water, wvb, wib, world_view_proj, camera.origin, 0u, 0u, false,
                                            false, false, true, draw_calls, pipe_binds, push_bytes);
                }
                vkCmdEndRendering(cmd);
            }

            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, active_color_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, depth_msaa.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);

            // Pass B3: Translucent + sprites + final resolve into hdrResolve
            VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            color_att.imageView = active_color_view;
            color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            if (use_msaa) {
                color_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                color_att.resolveImageView = hdr_resolve.view;
                color_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            } else {
                color_att.resolveMode = VK_RESOLVE_MODE_NONE;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            color_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;

            VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            depth_att.imageView = depth_msaa.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depth_att.storeOp = need_post_depth ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;

            VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
            ri.renderArea = use_msaa ? full_sc : pass_b_sc;
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &color_att;
            ri.pDepthAttachment = &depth_att;

            vkCmdBeginRendering(cmd, &ri);
            vkCmdSetScissor(cmd, 0, 1, &pass_b_sc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);

            if (has_sky3d_draws && (!vis.sky3d_translucent.empty() || !sky3d_prop_translucent.empty())) {
                set_depth_range_viewport(0.900f, 0.999f);
                m_impl->draw_translucent_interleaved(cmd, vis.sky3d_translucent, sky3d_prop_translucent, vb, ib, pvb,
                                                     pib, svb, sib, sky_ref, sky3d_view_proj, camera, draw_calls,
                                                     pipe_binds, push_bytes);
            }
            if (has_sky3d_draws && !sky3d_sprites.empty()) {
                set_depth_range_viewport(0.900f, 0.999f);
                m_impl->draw_sprite_list(cmd, sky3d_sprites, sky3d_view_proj, sky_ref, cam_right, cam_up, frame_time,
                                         draw_calls, pipe_binds, push_bytes);
            }
            if (!vis.world_translucent.empty() || !world_prop_translucent.empty()) {
                set_depth_range_viewport(0.0f, world_max_depth);
                m_impl->draw_translucent_interleaved(cmd, vis.world_translucent, world_prop_translucent, vb, ib, pvb,
                                                     pib, svb, sib, camera.origin, world_view_proj, camera, draw_calls,
                                                     pipe_binds, push_bytes);
            }
            if (!world_sprites.empty()) {
                set_depth_range_viewport(0.0f, world_max_depth);
                m_impl->draw_sprite_list(cmd, world_sprites, world_view_proj, camera.origin, cam_right, cam_up,
                                         frame_time, draw_calls, pipe_binds, push_bytes);
            }
            vkCmdEndRendering(cmd);
        }
    }

    t_after_pass2 = std::chrono::steady_clock::now();
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 8u);
    }

    // Transition resolved HDR texture for sampling in exposure compute / tonemap passes
    rhi::vk::VkDeviceContext::cmd_transition_image(
        cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // Optional Pass 2b: Auto-exposure compute pass (env_tonemap_controller, cadenced every 3rd frame)
    if (run_exposure_now) {
        const VkBuffer exp_buf = rhi->get_vk_buffer(m_impl->exposure_buffer);
        if (exp_buf != VK_NULL_HANDLE) {
            // Cross-frame WAR/WAW guard: previous in-flight frame's compute write and tonemap read must finish.
            VkBufferMemoryBarrier2 pre_eb{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            pre_eb.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_eb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre_eb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_eb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre_eb.buffer = exp_buf;
            pre_eb.offset = 0;
            pre_eb.size = VK_WHOLE_SIZE;
            VkDependencyInfo pre_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            pre_dep.bufferMemoryBarrierCount = 1;
            pre_dep.pBufferMemoryBarriers = &pre_eb;
            vkCmdPipelineBarrier2(cmd, &pre_dep);
        }

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vk_exposure_pipe);
        pipe_binds += 1u;
        ExposurePushConstants epc{};
        epc.hdr_texture_index = m_impl->hdr_resolve_bindless;
        epc.reset = exposure_reset_now ? 1u : 0u;
        epc.key_value = atmosphere->tonemap.key_value;
        m_impl->exposure_needs_reset = false;
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(epc), &epc);
        push_bytes += static_cast<uint32_t>(sizeof(epc));
        vkCmdDispatch(cmd, 1, 1, 1);

        if (exp_buf != VK_NULL_HANDLE) {
            VkBufferMemoryBarrier2 eb{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            eb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            eb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            eb.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            eb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            eb.buffer = exp_buf;
            eb.offset = 0;
            eb.size = VK_WHOLE_SIZE;
            VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.bufferMemoryBarrierCount = 1;
            dep.pBufferMemoryBarriers = &eb;
            vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

    // -----------------------------------------------------------------------
    // -----------------------------------------------------------------------
    // Pass 2b.1: Transition depth for froxel volumetrics and screen-space godrays
    //            + Single-Pass Exact Conservative 160x90 Froxel Max-Depth Tile Reduction
    // -----------------------------------------------------------------------
    const bool run_froxel_vol =
        m_impl->has_scene && gfx.volumetric_quality == VolumetricQuality::Froxel &&
        m_impl->froxel_scatter_a.is_valid() && m_impl->froxel_scatter_b.is_valid() &&
        m_impl->froxel_integrated_tex.is_valid() && m_impl->vk_froxel_inject_pipe != VK_NULL_HANDLE &&
        m_impl->vk_froxel_integrate_pipe != VK_NULL_HANDLE;

    if ((run_froxel_vol || run_screen_godrays) &&
        m_impl->depth_msaa_layout != VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL) {
        const VkPipelineStageFlags2 src_st =
            (m_impl->depth_msaa_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL)
                ? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
                : VK_PIPELINE_STAGE_2_NONE;
        const VkAccessFlags2 src_ac =
            (m_impl->depth_msaa_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL)
                ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                : 0;
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, depth_msaa.image, VK_IMAGE_ASPECT_DEPTH_BIT, m_impl->depth_msaa_layout,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, src_st, src_ac,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        m_impl->depth_msaa_layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
    }

    const bool write_froxel_max = run_froxel_vol && m_impl->froxel_max_depth_tex.is_valid();
    const bool write_linear_1x = use_msaa && run_froxel_vol && m_impl->linear_depth_1x_tex.is_valid();
    bool has_linear_depth_1x_this_frame = false;

    if ((write_froxel_max || write_linear_1x) &&
        (use_msaa ? (m_impl->vk_depth_froxel_max_pipe != VK_NULL_HANDLE)
                  : (m_impl->vk_depth_froxel_max_1x_pipe != VK_NULL_HANDLE && m_impl->depth_1x_bindless != 0u))) {
        VkImageMemoryBarrier2 pre_d[2]{};
        uint32_t pre_cnt = 0u;
        if (write_froxel_max) {
            const auto fmd = rhi->get_vk_texture(m_impl->froxel_max_depth_tex);
            pre_d[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            pre_d[pre_cnt].srcStageMask = m_impl->froxel_max_depth_initialized
                                              ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                                              : VK_PIPELINE_STAGE_2_NONE;
            pre_d[pre_cnt].srcAccessMask =
                m_impl->froxel_max_depth_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
            pre_d[pre_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_d[pre_cnt].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre_d[pre_cnt].oldLayout = m_impl->froxel_max_depth_initialized
                                           ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                           : VK_IMAGE_LAYOUT_UNDEFINED;
            pre_d[pre_cnt].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            pre_d[pre_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_d[pre_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_d[pre_cnt].image = fmd.image;
            pre_d[pre_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            ++pre_cnt;
        }
        if (write_linear_1x) {
            // Only fragment shaders (tonemap.hlsl) sample linear_depth_1x_tex today; add COMPUTE_SHADER_BIT if reused in compute.
            const auto ld = rhi->get_vk_texture(m_impl->linear_depth_1x_tex);
            pre_d[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            pre_d[pre_cnt].srcStageMask = m_impl->linear_depth_1x_initialized
                                              ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                                              : VK_PIPELINE_STAGE_2_NONE;
            pre_d[pre_cnt].srcAccessMask =
                m_impl->linear_depth_1x_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
            pre_d[pre_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_d[pre_cnt].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre_d[pre_cnt].oldLayout = m_impl->linear_depth_1x_initialized
                                           ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                           : VK_IMAGE_LAYOUT_UNDEFINED;
            pre_d[pre_cnt].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            pre_d[pre_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_d[pre_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_d[pre_cnt].image = ld.image;
            pre_d[pre_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            ++pre_cnt;
        }
        VkDependencyInfo pre_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        pre_dep.imageMemoryBarrierCount = pre_cnt;
        pre_dep.pImageMemoryBarriers = pre_d;
        vkCmdPipelineBarrier2(cmd, &pre_dep);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                          use_msaa ? m_impl->vk_depth_froxel_max_pipe : m_impl->vk_depth_froxel_max_1x_pipe);
        pipe_binds += 1u;
        DepthPyramidPushConstants dpc{};
        dpc.src_depth_tex_index = use_msaa ? 0u : m_impl->depth_1x_bindless;
        dpc.out_froxel_max_depth_slot = 2u;
        dpc.full_width = rw;
        dpc.full_height = rh;
        dpc.out_linear_depth_slot = 1u;
        dpc.flags = (write_froxel_max ? k_depth_pyr_write_froxel : 0u) |
                    (write_linear_1x ? k_depth_pyr_write_linear : 0u);
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(dpc), &dpc);
        push_bytes += static_cast<uint32_t>(sizeof(dpc));
        vkCmdDispatch(cmd, k_froxel_x, k_froxel_y, 1u);

        VkImageMemoryBarrier2 post_d[2]{};
        uint32_t post_cnt = 0u;
        if (write_froxel_max) {
            const auto fmd = rhi->get_vk_texture(m_impl->froxel_max_depth_tex);
            post_d[post_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            post_d[post_cnt].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_d[post_cnt].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            post_d[post_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_d[post_cnt].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            post_d[post_cnt].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            post_d[post_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post_d[post_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post_d[post_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post_d[post_cnt].image = fmd.image;
            post_d[post_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            ++post_cnt;
            m_impl->froxel_max_depth_initialized = true;
        }
        if (write_linear_1x) {
            // Only fragment shaders (tonemap.hlsl) sample linear_depth_1x_tex today; add COMPUTE_SHADER_BIT if reused in compute.
            const auto ld = rhi->get_vk_texture(m_impl->linear_depth_1x_tex);
            post_d[post_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            post_d[post_cnt].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_d[post_cnt].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            post_d[post_cnt].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            post_d[post_cnt].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            post_d[post_cnt].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            post_d[post_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post_d[post_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post_d[post_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post_d[post_cnt].image = ld.image;
            post_d[post_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            ++post_cnt;
            m_impl->linear_depth_1x_initialized = true;
            has_linear_depth_1x_this_frame = true;
        }
        VkDependencyInfo post_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        post_dep.imageMemoryBarrierCount = post_cnt;
        post_dep.pImageMemoryBarriers = post_d;
        vkCmdPipelineBarrier2(cmd, &post_dep);
    }

    // -----------------------------------------------------------------------
    // Pass 2b.5: Volumetric Lighting (Froxel 3D Scattering OR Screen-Space Godrays)
    // -----------------------------------------------------------------------
    const bool active_froxel_fused = run_froxel_vol && (use_msaa || m_impl->depth_1x_bindless != 0u);
    if (run_froxel_vol) {
        const auto f_scat_a = rhi->get_vk_texture(m_impl->froxel_scatter_a);
        const auto f_scat_b = rhi->get_vk_texture(m_impl->froxel_scatter_b);
        const auto f_int = rhi->get_vk_texture(m_impl->froxel_integrated_tex);
        const auto& f_cur = (cur_froxel_parity == 0u) ? f_scat_a : f_scat_b;
        const auto& f_hist = (cur_froxel_parity == 0u) ? f_scat_b : f_scat_a;

        // 1. Fused single-pass froxel injection + temporal reprojection + exact Beer-Lambert integration.
        //    Transition active scatter + integrated -> GENERAL in one batched barrier.
        VkImageMemoryBarrier2 pre_f[3]{};
        uint32_t pre_f_cnt = 0u;
        pre_f[pre_f_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        pre_f[pre_f_cnt].srcStageMask =
            m_impl->froxel_textures_initialized ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
        pre_f[pre_f_cnt].srcAccessMask = m_impl->froxel_textures_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
        pre_f[pre_f_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        pre_f[pre_f_cnt].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        pre_f[pre_f_cnt].oldLayout =
            m_impl->froxel_textures_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        pre_f[pre_f_cnt].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        pre_f[pre_f_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_f[pre_f_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_f[pre_f_cnt].image = f_cur.image;
        pre_f[pre_f_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        ++pre_f_cnt;

        pre_f[pre_f_cnt] = pre_f[0];
        pre_f[pre_f_cnt].srcStageMask =
            m_impl->froxel_textures_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
        pre_f[pre_f_cnt].image = f_int.image;
        ++pre_f_cnt;

        if (!m_impl->froxel_textures_initialized) {
            pre_f[pre_f_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            pre_f[pre_f_cnt].srcStageMask = VK_PIPELINE_STAGE_2_NONE;
            pre_f[pre_f_cnt].srcAccessMask = 0;
            pre_f[pre_f_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_f[pre_f_cnt].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            pre_f[pre_f_cnt].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            pre_f[pre_f_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            pre_f[pre_f_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_f[pre_f_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_f[pre_f_cnt].image = f_hist.image;
            pre_f[pre_f_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            ++pre_f_cnt;
        }
        VkDependencyInfo dep_pre_f{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep_pre_f.imageMemoryBarrierCount = pre_f_cnt;
        dep_pre_f.pImageMemoryBarriers = pre_f;
        vkCmdPipelineBarrier2(cmd, &dep_pre_f);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vk_froxel_inject_pipe);
        pipe_binds += 1u;
        vkCmdDispatch(cmd, (k_froxel_x + 7u) / 8u, (k_froxel_y + 3u) / 4u, 1u);

        // 2. Transition active scatter (next frame's history) & integrated volume -> SHADER_READ_ONLY_OPTIMAL in one barrier.
        VkImageMemoryBarrier2 post_f[2]{};
        post_f[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        post_f[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        post_f[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        post_f[0].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        post_f[0].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        post_f[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        post_f[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post_f[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_f[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_f[0].image = f_cur.image;
        post_f[0].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };

        post_f[1] = post_f[0];
        post_f[1].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        post_f[1].image = f_int.image;

        VkDependencyInfo dep_post_f{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep_post_f.imageMemoryBarrierCount = 2u;
        dep_post_f.pImageMemoryBarriers = post_f;
        vkCmdPipelineBarrier2(cmd, &dep_post_f);
        m_impl->froxel_textures_initialized = true;
        m_impl->froxel_parity ^= 1u;

        // 4. Composite is fused directly into Pass 3 Tonemap reading scene depth at full native resolution.
    } else if (run_screen_godrays) {
        const auto gt = rhi->get_vk_texture(m_impl->godray_tex);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, gt.image, VK_IMAGE_ASPECT_COLOR_BIT,
            m_impl->godray_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            m_impl->godray_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            m_impl->godray_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo gatt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        gatt.imageView = gt.view;
        gatt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        gatt.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        gatt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo gri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        gri.renderArea = { { 0, 0 }, { m_impl->godray_width, m_impl->godray_height } };
        gri.layerCount = 1u;
        gri.colorAttachmentCount = 1u;
        gri.pColorAttachments = &gatt;

        vkCmdBeginRendering(cmd, &gri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, m_impl->godray_width,
                                                                          m_impl->godray_height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, godray_pipe);
        pipe_binds += 1u;
        TonemapPushConstants gpc{};
        gpc.hdr_texture_index = m_impl->hdr_resolve_bindless;
        gpc.depth_tex_index = use_msaa ? 0u : m_impl->depth_1x_bindless;
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(gpc), &gpc);
        push_bytes += static_cast<uint32_t>(sizeof(gpc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        draw_calls += 1u;
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, gt.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        m_impl->godray_initialized = true;

        // Additive composite half-res godray_tex -> hdr_resolve_tex via tent upsample
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo catt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        catt.imageView = hdr_resolve.view;
        catt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        catt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        catt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo cri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        cri.renderArea = { { 0, 0 }, { rw, rh } };
        cri.layerCount = 1u;
        cri.colorAttachmentCount = 1u;
        cri.pColorAttachments = &catt;

        vkCmdBeginRendering(cmd, &cri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, rw, rh);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_impl->vk_godray_composite_pipe);
        pipe_binds += 1u;
        BloomPushConstants bpc{};
        bpc.src_texture_index = m_impl->godray_bindless;
        bpc.inv_src_size = { 1.0f / static_cast<float>(m_impl->godray_width),
                             1.0f / static_cast<float>(m_impl->godray_height) };
        bpc.knee = 1.0f;
        bpc.filter_radius = 1.0f;
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(bpc), &bpc);
        push_bytes += static_cast<uint32_t>(sizeof(bpc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        draw_calls += 1u;
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    // -----------------------------------------------------------------------
    // Pass 2c: 5-Level Compute HDR Bloom Pyramid (zero graphics render passes)
    // -----------------------------------------------------------------------
    const float raw_bloom_scale =
        (m_impl->map_override && m_impl->map_override->bloom_scale.has_value())
            ? *m_impl->map_override->bloom_scale
            : (atmosphere ? std::max(0.0f, atmosphere->tonemap.bloom_scale) : 1.0f);
    const bool bloom_has_spd = (m_impl->vk_bloom_spd_cs_pipe != VK_NULL_HANDLE);
    const bool bloom_has_legacy = (m_impl->vk_bloom_prefilter_cs_pipe != VK_NULL_HANDLE &&
                                   m_impl->vk_bloom_downsample_cs_pipe != VK_NULL_HANDLE);
    const bool use_bloom = m_impl->has_scene && gfx.enable_bloom && raw_bloom_scale > 1e-3f &&
                           (bloom_has_spd || bloom_has_legacy) &&
                           m_impl->vk_bloom_upsample_cs_pipe != VK_NULL_HANDLE && m_impl->bloom_tex[0].is_valid();
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 9u);
    }
    if (use_bloom) {
        const VkShaderStageFlags k_push_stages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);

        // Transition all 5 bloom mips -> GENERAL in a single batched barrier
        std::array<VkImageMemoryBarrier2, k_bloom_mip_count> init_bars{};
        for (uint32_t i = 0u; i < k_bloom_mip_count; ++i) {
            const auto bt = rhi->get_vk_texture(m_impl->bloom_tex[i]);
            init_bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            init_bars[i].srcStageMask = m_impl->bloom_initialized
                                            ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
                                            : VK_PIPELINE_STAGE_2_NONE;
            init_bars[i].srcAccessMask = m_impl->bloom_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
            init_bars[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            init_bars[i].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            init_bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            init_bars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            init_bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            init_bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            init_bars[i].image = bt.image;
            init_bars[i].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        }
        VkDependencyInfo dep_init{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep_init.imageMemoryBarrierCount = k_bloom_mip_count;
        dep_init.pImageMemoryBarriers = init_bars.data();
        vkCmdPipelineBarrier2(cmd, &dep_init);

        auto to_sampled = [&](uint32_t mip, VkPipelineStageFlags2 dst_stage) {
            const auto bt = rhi->get_vk_texture(m_impl->bloom_tex[mip]);
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, bt.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, dst_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        };

        const bool used_spd = (m_impl->vk_bloom_spd_cs_pipe != VK_NULL_HANDLE);
        if (used_spd) {
            // 1+2. Fused single-pass 16x16 LDS prefilter + downsample producing mips 0..4 in 1 dispatch
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vk_bloom_spd_cs_pipe);
            pipe_binds += 1u;
            BloomPushConstants bpc{};
            bpc.src_texture_index = m_impl->hdr_resolve_bindless;
            bpc.exposure = exposure;
            bpc.mode = use_auto_exposure ? 2u : 0u;
            bpc.threshold = 0.85f;
            bpc.inv_src_size = { 1.0f / static_cast<float>(rw), 1.0f / static_cast<float>(rh) };
            bpc.knee = 0.45f;
            bpc.filter_radius = 1.0f;
            bpc.dst_width = m_impl->bloom_width[0];
            bpc.dst_height = m_impl->bloom_height[0];
            vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(bpc), &bpc);
            push_bytes += static_cast<uint32_t>(sizeof(bpc));
            vkCmdDispatch(cmd, (bpc.dst_width + 15u) / 16u, (bpc.dst_height + 15u) / 16u, 1u);

            // Batch transition: mips 0..3 stay GENERAL for in-place upsample RMW; mip 4 transitions to SAMPLED.
            std::array<VkImageMemoryBarrier2, k_bloom_mip_count> post_spd{};
            for (uint32_t i = 0u; i < k_bloom_mip_count; ++i) {
                const auto bt = rhi->get_vk_texture(m_impl->bloom_tex[i]);
                post_spd[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                post_spd[i].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                post_spd[i].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                post_spd[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                if (i == k_bloom_mip_count - 1u) {
                    post_spd[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                    post_spd[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                    post_spd[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                } else {
                    post_spd[i].dstAccessMask =
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    post_spd[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                    post_spd[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                }
                post_spd[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                post_spd[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                post_spd[i].image = bt.image;
                post_spd[i].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            }
            VkDependencyInfo dep_spd{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_spd.imageMemoryBarrierCount = k_bloom_mip_count;
            dep_spd.pImageMemoryBarriers = post_spd.data();
            vkCmdPipelineBarrier2(cmd, &dep_spd);
        } else {
            // 1. Prefilter: hdrResolveTex -> bloom[0]
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vk_bloom_prefilter_cs_pipe);
            pipe_binds += 1u;
            {
                BloomPushConstants bpc{};
                bpc.src_texture_index = m_impl->hdr_resolve_bindless;
                bpc.exposure = exposure;
                bpc.mode = use_auto_exposure ? 2u : 0u;
                bpc.threshold = 0.85f;
                bpc.inv_src_size = { 1.0f / static_cast<float>(rw), 1.0f / static_cast<float>(rh) };
                bpc.knee = 0.45f;
                bpc.filter_radius = 1.0f;
                bpc.dst_rw_slot = 0u;
                bpc.dst_width = m_impl->bloom_width[0];
                bpc.dst_height = m_impl->bloom_height[0];
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(bpc), &bpc);
                push_bytes += static_cast<uint32_t>(sizeof(bpc));
                vkCmdDispatch(cmd, (bpc.dst_width + 7u) / 8u, (bpc.dst_height + 7u) / 8u, 1u);
            }
            to_sampled(0u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

            // 2. Downsample chain: bloom[i-1] -> bloom[i]
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vk_bloom_downsample_cs_pipe);
            pipe_binds += 1u;
            for (uint32_t i = 1u; i < k_bloom_mip_count; ++i) {
                BloomPushConstants bpc{};
                bpc.src_texture_index = m_impl->bloom_bindless[i - 1u];
                bpc.inv_src_size = { 1.0f / static_cast<float>(m_impl->bloom_width[i - 1u]),
                                     1.0f / static_cast<float>(m_impl->bloom_height[i - 1u]) };
                bpc.dst_rw_slot = i;
                bpc.dst_width = m_impl->bloom_width[i];
                bpc.dst_height = m_impl->bloom_height[i];
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(bpc), &bpc);
                push_bytes += static_cast<uint32_t>(sizeof(bpc));
                vkCmdDispatch(cmd, (bpc.dst_width + 7u) / 8u, (bpc.dst_height + 7u) / 8u, 1u);
                to_sampled(i, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
            }
        }

        // 3. In-place additive tent upsample chain: bloom[i+1] -> bloom[i]
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vk_bloom_upsample_cs_pipe);
        pipe_binds += 1u;
        for (int i = static_cast<int>(k_bloom_mip_count) - 2; i >= 0; --i) {
            const uint32_t dst_mip = static_cast<uint32_t>(i);
            const uint32_t src_mip = dst_mip + 1u;
            if (!used_spd) {
                const auto bt = rhi->get_vk_texture(m_impl->bloom_tex[dst_mip]);
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, bt.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }

            BloomPushConstants bpc{};
            bpc.src_texture_index = m_impl->bloom_bindless[src_mip];
            bpc.inv_src_size = { 1.0f / static_cast<float>(m_impl->bloom_width[src_mip]),
                                 1.0f / static_cast<float>(m_impl->bloom_height[src_mip]) };
            bpc.knee = 0.72f;
            bpc.filter_radius = 1.25f;
            bpc.dst_rw_slot = dst_mip;
            bpc.dst_width = m_impl->bloom_width[dst_mip];
            bpc.dst_height = m_impl->bloom_height[dst_mip];
            vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(bpc), &bpc);
            push_bytes += static_cast<uint32_t>(sizeof(bpc));
            vkCmdDispatch(cmd, (bpc.dst_width + 7u) / 8u, (bpc.dst_height + 7u) / 8u, 1u);
            to_sampled(dst_mip, (dst_mip == 0u) ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                                                : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        }
        m_impl->bloom_initialized = true;
    }
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                             gpu_query->first_query + 10u);
    }

    // -----------------------------------------------------------------------
    // Pass 3: Source Neutral-Toe Tonemap + Bloom -> Swapchain (or Post-AA target)
    // -----------------------------------------------------------------------
    const float bloom_strength = use_bloom ? (0.30f * std::min(raw_bloom_scale, 3.0f)) : 0.0f;
    const bool use_post_aa = (gfx.anti_aliasing == AntiAliasingMode::EdgeAa) &&
                             (m_impl->vk_post_aa_pipe != VK_NULL_HANDLE) && m_impl->post_aa_tex.is_valid() &&
                             m_impl->post_aa_width == target.width && m_impl->post_aa_height == target.height;
    if (use_post_aa) {
        const auto paa = rhi->get_vk_texture(m_impl->post_aa_tex);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, paa.image, VK_IMAGE_ASPECT_COLOR_BIT,
            m_impl->post_aa_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            m_impl->post_aa_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            m_impl->post_aa_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        m_impl->post_aa_initialized = true;

        VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color_att.imageView = paa.view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { target.width, target.height } };
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &color_att;

        vkCmdBeginRendering(cmd, &ri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, target.width, target.height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          use_msaa ? m_impl->vk_tonemap_pipe : m_impl->vk_tonemap_1x_pipe);
        pipe_binds += 1u;

        const bool ss_x = (rw > target.width);
        const bool ss_y = (rh > target.height);
        TonemapPushConstants tpc{};
        tpc.hdr_texture_index = m_impl->hdr_resolve_bindless;
        tpc.exposure = exposure;
        tpc.mode = !m_impl->has_scene ? 1u : (use_auto_exposure ? 2u : 0u);
        tpc.flags = ((ss_x || ss_y) ? k_tonemap_flag_supersample : 0u) | k_tonemap_flag_write_luma |
                    (use_bloom ? k_tonemap_flag_bloom : 0u) |
                    (active_froxel_fused ? k_tonemap_flag_froxel_vol : 0u) |
                    (has_linear_depth_1x_this_frame ? k_tonemap_flag_linear_depth : 0u);
        tpc.inv_src_size = { ss_x ? (1.0f / static_cast<float>(rw)) : 0.0f,
                             ss_y ? (1.0f / static_cast<float>(rh)) : 0.0f };
        tpc.bloom_texture_index = use_bloom ? m_impl->bloom_bindless[0] : 0u;
        tpc.bloom_strength = bloom_strength;
        tpc.lut_texture_index = m_impl->lut_bindless;
        tpc.lut_size = m_impl->lut_size;
        tpc.lut_strength = gfx.lut_strength;
        tpc.vignette_strength = gfx.vignette_strength;
        tpc.depth_tex_index = has_linear_depth_1x_this_frame
                                  ? m_impl->linear_depth_1x_bindless
                                  : (use_msaa ? 0u : m_impl->depth_1x_bindless);
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(tpc), &tpc);
        push_bytes += static_cast<uint32_t>(sizeof(tpc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        draw_calls += 1u;
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, paa.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT, target.initial_layout,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        color_att.imageView = target.view;
        vkCmdBeginRendering(cmd, &ri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, target.width, target.height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_impl->vk_post_aa_pipe);
        pipe_binds += 1u;

        TonemapPushConstants apc{};
        apc.hdr_texture_index = m_impl->post_aa_bindless;
        apc.inv_src_size = { 1.0f / static_cast<float>(target.width), 1.0f / static_cast<float>(target.height) };
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(apc), &apc);
        push_bytes += static_cast<uint32_t>(sizeof(apc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        draw_calls += 1u;
        vkCmdEndRendering(cmd);
    } else {
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT, target.initial_layout,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color_att.imageView = target.view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { target.width, target.height } };
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &color_att;

        vkCmdBeginRendering(cmd, &ri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, target.width, target.height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          use_msaa ? m_impl->vk_tonemap_pipe : m_impl->vk_tonemap_1x_pipe);
        pipe_binds += 1u;

        const bool ss_x = (rw > target.width);
        const bool ss_y = (rh > target.height);
        TonemapPushConstants tpc{};
        tpc.hdr_texture_index = m_impl->hdr_resolve_bindless;
        tpc.exposure = exposure;
        tpc.mode = !m_impl->has_scene ? 1u : (use_auto_exposure ? 2u : 0u);
        tpc.flags = ((ss_x || ss_y) ? k_tonemap_flag_supersample : 0u) | (use_bloom ? k_tonemap_flag_bloom : 0u) |
                    (active_froxel_fused ? k_tonemap_flag_froxel_vol : 0u) |
                    (has_linear_depth_1x_this_frame ? k_tonemap_flag_linear_depth : 0u);
        tpc.inv_src_size = { ss_x ? (1.0f / static_cast<float>(rw)) : 0.0f,
                             ss_y ? (1.0f / static_cast<float>(rh)) : 0.0f };
        tpc.bloom_texture_index = use_bloom ? m_impl->bloom_bindless[0] : 0u;
        tpc.bloom_strength = bloom_strength;
        tpc.lut_texture_index = m_impl->lut_bindless;
        tpc.lut_size = m_impl->lut_size;
        tpc.lut_strength = gfx.lut_strength;
        tpc.vignette_strength = gfx.vignette_strength;
        tpc.depth_tex_index = has_linear_depth_1x_this_frame
                                  ? m_impl->linear_depth_1x_bindless
                                  : (use_msaa ? 0u : m_impl->depth_1x_bindless);
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(tpc), &tpc);
        push_bytes += static_cast<uint32_t>(sizeof(tpc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        draw_calls += 1u;

        vkCmdEndRendering(cmd);
    }
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                             gpu_query->first_query + 11u);
    }
    const auto t_after_pass3 = std::chrono::steady_clock::now();

    rhi::vk::VkDeviceContext::cmd_transition_image(cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, target.final_layout,
                                                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE, 0);

    m_stats.visible_world_opaque = static_cast<uint32_t>(vis.world_opaque.size());
    m_stats.visible_world_alpha_test = static_cast<uint32_t>(vis.world_alpha_test.size());
    m_stats.visible_world_translucent = static_cast<uint32_t>(vis.world_translucent.size());
    m_stats.visible_water = static_cast<uint32_t>(world_water.size() + sky3d_water.size());
    m_stats.visible_sprites = static_cast<uint32_t>(world_sprites.size() + sky3d_sprites.size());
    m_stats.visible_sky3d = static_cast<uint32_t>(
        vis.sky3d_opaque.size() + vis.sky3d_alpha_test.size() + vis.sky3d_translucent.size() + sky3d_water.size() +
        sky3d_sprites.size() + sky3d_prop_opaque.size() + sky3d_prop_alpha_test.size() + sky3d_prop_translucent.size());
    m_stats.visible_props =
        static_cast<uint32_t>(world_prop_opaque.size() + world_prop_alpha_test.size() + world_prop_translucent.size() +
                              sky3d_prop_opaque.size() + sky3d_prop_alpha_test.size() + sky3d_prop_translucent.size());
    m_stats.draw_calls = draw_calls;
    m_stats.pipeline_binds = pipe_binds;
    m_stats.push_constant_bytes = push_bytes;
    m_stats.cpu_cull_ms = std::chrono::duration<double, std::milli>(t_after_cull - t_rec_start).count();
    m_stats.cpu_pass1_ms = std::chrono::duration<double, std::milli>(t_after_pass1 - t_after_cull).count();
    m_stats.cpu_pass2_ms = std::chrono::duration<double, std::milli>(t_after_pass2 - t_after_pass1).count();
    m_stats.cpu_pass3_ms = std::chrono::duration<double, std::milli>(t_after_pass3 - t_after_pass2).count();
    m_stats.cpu_total_record_ms = std::chrono::duration<double, std::milli>(t_after_pass3 - t_rec_start).count();
    return {};
}

} // namespace slw::renderer
