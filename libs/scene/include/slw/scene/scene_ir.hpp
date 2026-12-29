#pragma once

#include "slw/ecs/components.hpp"
#include "slw/formats/ain.hpp"
#include "slw/formats/ani.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/entity.hpp"
#include "slw/formats/pcf.hpp"
#include "slw/formats/phy.hpp"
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
#include <span>
#include <string>
#include <vector>

namespace slw::geometry {
class TriangleBvh;
}

namespace slw::scene {

inline constexpr uint32_t k_invalid_index = UINT32_MAX;
inline constexpr float k_rope_vertex_tint = 0.03f;

// Interleaved world/displacement/brush vertex (76 bytes).
// Winding convention: standard mathematical CCW when viewed from the front face
// (dot(cross(p1 - p0, p2 - p0), normal) > 0) in Source right-handed Z-up world space.
struct WorldVertex {
    glm::vec3 position{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    glm::vec2 base_uv{ 0.0f };
    glm::vec2 lightmap_uv{ 0.0f };
    glm::vec4 blend_weights{ 1.0f, 0.0f, 0.0f, 0.0f }; // 4-way blend weights (2-way maps to {1-a, a, 0, 0})
    glm::vec4 tangent{ 1.0f, 0.0f, 0.0f, 1.0f };       // Reserved for M7 world-space normal mapping (xyz=S, w=sign)
    float bump_lm_stride_u = 0.0f;                     // > 0 for bumped RNM lightmap (step between [flat][b1][b2][b3])
};

// Normalizes raw 4-way displacement blend weights, clamping missing layers 3/4 to 0 before renormalizing.
// Falls back to {1, 0, 0, 0} when the remaining sum is <= 1e-6f or non-finite.
[[nodiscard]] inline glm::vec4 normalize_4way_blend_weights(const glm::vec4& raw, bool has_layer3,
                                                            bool has_layer4) noexcept {
    glm::vec4 w(std::isfinite(raw.x) ? std::max(0.0f, raw.x) : 0.0f,
                std::isfinite(raw.y) ? std::max(0.0f, raw.y) : 0.0f,
                (has_layer3 && std::isfinite(raw.z)) ? std::max(0.0f, raw.z) : 0.0f,
                (has_layer4 && std::isfinite(raw.w)) ? std::max(0.0f, raw.w) : 0.0f);
    const float sum = w.x + w.y + w.z + w.w;
    if (sum <= 1e-6f || !std::isfinite(sum)) {
        return glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    }
    return w / sum;
}

// Interleaved static prop vertex (44 bytes).
struct PropVertex {
    glm::vec3 position{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    glm::vec2 uv{ 0.0f };
    glm::vec3 vertex_color{ 1.0f }; // Linearized .vhv per-vertex lighting color (1,1,1 when unused)
};

// Interleaved GPU-skinned dynamic prop / NPC vertex (64 bytes, 16-byte aligned).
struct SkinnedVertex {
    glm::vec3 position{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    glm::vec2 uv{ 0.0f };
    glm::vec4 bone_weights{ 1.0f, 0.0f, 0.0f, 0.0f };
    std::array<uint32_t, 4> bone_indices{ 0u, 0u, 0u, 0u };
};
static_assert(sizeof(SkinnedVertex) == 64u);

// Up to 4 strongest static WorldLights baked per prop instance.
struct PropLocalLight {
    glm::vec4 pos_and_type{
        0.0f
    };    // xyz = position (or direction to light for type 3), w = type (0=none,1=point,2=spot,3=dir)
    glm::vec4 color_and_const{ 0.0f }; // rgb = linear HDR intensity, w = constant attenuation
    glm::vec4 lin_quad_stop{ 0.0f };   // x = linear_attn, y = quadratic_attn, z = stop_dot, w = stop_dot2
    glm::vec4 spot_dir_radius{ 0.0f }; // xyz = normalized spot direction (from light), w = radius (0=infinite)
};

enum class RenderPassKind : uint8_t {
    Opaque = 0,
    AlphaTest = 1,
    Translucent = 2,
};

struct PropBatch {
    uint32_t first_index = 0;
    uint32_t index_count = 0;
    uint32_t material_index = 0;
    RenderPassKind pass_kind = RenderPassKind::Opaque;
    int32_t cluster = -1;
    bool is_3d_skybox = false;
    bool use_vhv = false;
    bool is_skinned = false;                   // True -> indexes into skinned_indices/skinned_vertices
    uint32_t skeleton_index = k_invalid_index; // Index into WorldScene::skeletons when is_skinned
    uint32_t entity_id = k_invalid_index;      // k_invalid_index = static prop; else dynamic entity index
    uint32_t body_part_index = k_invalid_index; // k_invalid_index = always active; else SetBodyGroup gated
    uint32_t sub_model_index = 0;
    uint32_t body_part_base = 1;
    uint32_t body_part_model_count = 1;
    uint32_t env_map_cubemap_idx = k_invalid_index; // Per-prop resolved env_cubemap texture index
    uint32_t env_map_cubemap_idx2 = k_invalid_index; // Secondary env_cubemap for smooth blending
    float env_map_blend = 0.0f;                      // Blend weight toward env_map_cubemap_idx2 [0..0.5]
    int32_t eye_bone_index = -1;                     // Bone index for eyeball or mouth shading (-1 = unboned)
    bool has_eyeball_meta = false;                   // True when mesh.eyeball_index resolved to a valid ModelEyeball
    glm::vec3 eye_origin_local{ 0.0f };              // Eyeball center in model bind-pose space
    glm::vec3 eye_up_local{ 0.0f, 0.0f, 1.0f };      // Eyeball up axis in model bind-pose space
    glm::vec3 eye_forward_local{ 0.0f, -1.0f, 0.0f }; // Eyeball or mouth forward axis in model bind-pose space
    float eye_radius = 0.5f;
    float eye_iris_scale = 1.0f;
    glm::vec3 bounds_min{ 0.0f };
    glm::vec3 bounds_max{ 0.0f };
    glm::vec3 sort_center{ 0.0f };
    std::array<glm::vec3, 6> ambient_cube{}; // +X, -X, +Y, -Y, +Z, -Z linear HDR
    uint32_t light_count = 0;
    std::array<PropLocalLight, 4> lights{};
};

struct SceneTexture {
    std::string vtf_path;
    bool is_srgb = true; // True for albedo/skybox (non-HDR); false for normal/bump/mask/UV88/RGBA16F
    bool is_cubemap = false;
    bool decoded = false;
    vfs::MountSourceId source_id = 0;
    formats::VtfTexture texture;
    std::vector<formats::VtfSheetSequence> sheet_sequences;
};

struct SceneMaterial {
    std::string vmt_path;
    formats::ShaderKind shader = formats::ShaderKind::LightmappedGeneric;
    RenderPassKind pass_kind = RenderPassKind::Opaque;
    bool used_fallback = false;

    uint32_t base_texture_idx = k_invalid_index;
    uint32_t base_texture2_idx = k_invalid_index;
    uint32_t base_texture3_idx = k_invalid_index;
    uint32_t base_texture4_idx = k_invalid_index;
    uint32_t bump_texture_idx = k_invalid_index;
    uint32_t bump_texture2_idx = k_invalid_index;
    uint32_t bump_texture3_idx = k_invalid_index;
    uint32_t bump_texture4_idx = k_invalid_index;
    uint32_t normal_texture_idx = k_invalid_index;
    uint32_t env_map_cubemap_idx = k_invalid_index;
    uint32_t env_map_mask_idx = k_invalid_index;
    uint32_t blend_modulate_idx = k_invalid_index;
    uint32_t phong_exponent_idx = k_invalid_index;
    uint32_t detail_texture_idx = k_invalid_index;
    uint32_t iris_texture_idx = k_invalid_index;
    uint32_t cornea_texture_idx = k_invalid_index;
    uint32_t ambient_occl_texture_idx = k_invalid_index;
    uint32_t roughness_texture_idx = k_invalid_index;

    bool alpha_test = false;
    float alpha_test_reference = 0.5f;
    bool translucent = false;
    bool additive = false;
    bool no_cull = false;
    bool self_illum = false;
    bool self_illum_fresnel = false;
    bool mod2x = false;
    bool monitor_slate = false;
    bool no_srgb = false;
    bool no_fog = false;
    bool base_alpha_env_map_mask = false;
    bool normal_map_alpha_env_map_mask = false;
    bool ss_bump = false;
    bool phong = false;
    bool phong_albedo_tint = false;
    bool rim_light = false;
    bool half_lambert = false;
    bool env_map_fresnel = false;
    bool wants_nearest_cubemap = false; // True when VMT specified "$envmap" "env_cubemap"
    float alpha = 1.0f;
    float base_roughness = 0.45f;
    float seamless_scale = 0.0f;
    float env_map_contrast = 0.0f;
    float env_map_saturation = 1.0f;
    float detail_scale = 4.0f;
    float detail_blend_factor = 1.0f;
    int32_t detail_blend_mode = 0;
    float phong_exponent = 5.0f;
    float phong_boost = 1.0f;
    float rim_light_exponent = 4.0f;
    float rim_light_boost = 1.0f;
    glm::vec3 color{ 1.0f, 1.0f, 1.0f };
    glm::vec3 env_map_tint{ 1.0f, 1.0f, 1.0f };
    glm::vec3 env_map_fresnel_minmax_exp{ 0.0f, 1.0f, 5.0f };
    glm::vec3 self_illum_tint{ 1.0f, 1.0f, 1.0f };
    glm::vec3 self_illum_fresnel_minmax_exp{ 0.0f, 1.0f, 1.0f };
    glm::vec3 phong_fresnel_ranges{ 0.0f, 0.5f, 1.0f };
    glm::vec3 phong_tint{ 1.0f, 1.0f, 1.0f };

    // Eyes / EyeRefract parameters
    glm::vec3 ambient_occl_color{ 0.33f, 0.33f, 0.33f };
    float eyeball_radius = 0.5f;
    float dilation = 0.5f;
    float parallax_strength = 0.25f;
    float cornea_bump_strength = 1.0f;
    bool raytrace_sphere = true;
    bool sphere_texkill = true;

    // Water parameters (M7)
    bool is_water_above = true;
    bool water_fog_enable = true;
    bool is_chemical_water = false;
    float water_refract_amount = 0.5f;
    float water_reflect_amount = 0.5f;
    float water_fog_start = 0.0f;
    float water_fog_end = 256.0f;
    glm::vec3 water_fog_color{ 0.08f, 0.14f, 0.18f };
    glm::vec3 water_refract_tint{ 1.0f, 1.0f, 1.0f };
    glm::vec3 water_reflect_tint{ 1.0f, 1.0f, 1.0f };
    glm::vec2 water_scroll1{ 0.0f, 0.0f };
    glm::vec2 water_scroll2{ 0.0f, 0.0f };
    float water_normal_fps = 0.0f;

    // TextureScroll / AnimatedTexture / LinearRamp proxy parameters
    glm::vec2 base_tex_scroll{ 0.0f, 0.0f };
    glm::vec2 tex2_scroll{ 0.0f, 0.0f };
    glm::vec2 bump_tex_scroll{ 0.0f, 0.0f };
    float base_tex_fps = 0.0f;

    // Lightmapped_4WayBlend / LightmappedReflective / SolidEnergy parameters (Black Mesa)
    std::array<glm::vec2, 4> layer_uv_scale{ glm::vec2(1.0f), glm::vec2(1.0f), glm::vec2(1.0f), glm::vec2(1.0f) };
    float fresnel_power = 2.0f;
    float min_reflectivity = 0.01f;
    float max_reflectivity = 0.1f;
    float reflect_amount = 0.08f;
    glm::vec3 reflect_tint{ 1.0f, 1.0f, 1.0f };
    glm::vec3 flow_color{ 1.0f, 1.0f, 1.0f };

    // SpriteCard parameters
    float overbright_factor = 1.0f;
    float add_self = 0.0f;

    std::vector<vfs::MountSourceId> source_ids;
};

struct DrawBatch {
    uint32_t first_index = 0;
    uint32_t index_count = 0;
    uint32_t material_index = 0;
    RenderPassKind pass_kind = RenderPassKind::Opaque;
    int32_t cluster = -1; // BSP visibility cluster (-1 = always visible, bypass PVS)
    bool is_3d_skybox = false;
    bool is_displacement = false;
    bool is_water = false;
    uint32_t entity_id = k_invalid_index;           // k_invalid_index = static world; else index into entities[]
    uint32_t env_map_cubemap_idx = k_invalid_index; // Per-batch resolved env_cubemap texture index (M7)
    uint32_t env_map_cubemap_idx2 = k_invalid_index; // Secondary env_cubemap for smooth blending
    float env_map_blend = 0.0f;                      // Blend weight toward env_map_cubemap_idx2 [0..0.5]
    bool is_horizontal_water = false; // True for above-water horizontal planes (planar reflection candidate)
    float water_plane_z = 0.0f;
    float water_approx_area = 0.0f;
    glm::vec3 bounds_min{ 0.0f };
    glm::vec3 bounds_max{ 0.0f };
    glm::vec3 sort_center{ 0.0f }; // Used for back-to-front sorting of Translucent batches
};

struct SpriteInstanceMeta {
    uint32_t entity_id = k_invalid_index;
    uint32_t material_index = k_invalid_index;
    glm::vec3 origin{ 0.0f };
    glm::vec3 color{ 1.0f }; // sRGB 0..1
    float alpha = 1.0f;
    float scale = 1.0f;
    float hdr_color_scale = 1.0f;
    float base_width = 64.0f;
    float base_height = 64.0f;
    int32_t render_mode = 5;
    bool initial_visible = true;
    bool is_3d_skybox = false;
    int32_t cluster = -1;
    glm::vec3 drift_dir{ 0.0f, 0.0f, 1.0f };
    float drift_speed = 0.0f;     // World units / sec oscillatory drift (func_smokevolume)
    float drift_amplitude = 0.0f; // World units
    float drift_phase = 0.0f;     // Radians
    float rotation_speed = 0.0f;  // Degrees / sec billboard spin
};

struct DynamicEntityMeta {
    uint32_t entity_id = 0; // Index into WorldScene::entities
    glm::vec3 initial_origin{ 0.0f };
    glm::vec3 initial_angles{ 0.0f };
    glm::vec3 local_mins{ 0.0f };
    glm::vec3 local_maxs{ 0.0f };
    bool initial_visible = true;
    uint32_t initial_body_group = 0;
    bool is_3d_skybox = false;
    int32_t cluster = -1;
    uint32_t skeleton_index = k_invalid_index; // Index into WorldScene::skeletons (M9)
    int32_t initial_sequence = 0;
    bool hold_animation = false;
    bool random_animation = false;
    float playback_rate = 1.0f;
    bool is_rope = false; // Procedural cable skin; model transform stays identity (nodes are world-space).
};

// 2D Skybox cubemap face order matching Source naming: bk, dn, ft, lf, rt, up.
enum class SkyFace : uint8_t {
    Back = 0, // bk
    Down = 1, // dn
    Front = 2, // ft
    Left = 3, // lf
    Right = 4, // rt
    Up = 5, // up
};

struct Skybox2D {
    std::string sky_name;
    // Indices into WorldScene::textures (k_invalid_index if missing)
    std::array<uint32_t, 6> face_texture_indices{ k_invalid_index, k_invalid_index, k_invalid_index,
                                                  k_invalid_index, k_invalid_index, k_invalid_index };
    bool is_hdr = false;

    [[nodiscard]] bool is_complete() const noexcept {
        for (uint32_t idx : face_texture_indices) {
            if (idx == k_invalid_index) return false;
        }
        return true;
    }
};

struct FrustumPlanes {
    // 6 normalized clip planes (left, right, bottom, top, near, far) with outward-facing normals:
    // point is inside if dot(plane.xyz, p) + plane.w >= 0.
    std::array<glm::vec4, 6> planes{};

    // Extracts frustum planes from a Vulkan [0, 1] depth view-projection matrix (row/col Gribb-Hartmann).
    [[nodiscard]] static FrustumPlanes from_view_proj_vulkan_zo(const glm::mat4& view_proj) noexcept;

    [[nodiscard]] bool intersects_aabb(const glm::vec3& b_min, const glm::vec3& b_max) const noexcept;
};

// SoA AABB storage padded to a multiple of 8 for branchless AVX2 (runtime CPUID) / SSE2 / scalar frustum culling.
struct FrustumCullSoa {
    std::vector<float> min_x;
    std::vector<float> min_y;
    std::vector<float> min_z;
    std::vector<float> max_x;
    std::vector<float> max_y;
    std::vector<float> max_z;
    size_t count = 0;

    void clear() noexcept {
        min_x.clear();
        min_y.clear();
        min_z.clear();
        max_x.clear();
        max_y.clear();
        max_z.clear();
        count = 0;
    }

    void push(const glm::vec3& b_min, const glm::vec3& b_max) {
        min_x.push_back(b_min.x);
        min_y.push_back(b_min.y);
        min_z.push_back(b_min.z);
        max_x.push_back(b_max.x);
        max_y.push_back(b_max.y);
        max_z.push_back(b_max.z);
        ++count;
    }

    void finalize() {
        const size_t padded = (count + 7u) & ~size_t(7u);
        min_x.resize(padded, 0.0f);
        min_y.resize(padded, 0.0f);
        min_z.resize(padded, 0.0f);
        max_x.resize(padded, 0.0f);
        max_y.resize(padded, 0.0f);
        max_z.resize(padded, 0.0f);
    }

    // Writes one 8-bit visibility mask byte per 8-AABB chunk (exact parity with FrustumPlanes::intersects_aabb,
    // including NaN semantics: an AABB is culled only when dist < 0.0f).
    void cull(const FrustumPlanes& frustum, std::vector<uint8_t>& out_bits) const;
};

struct VisibleBatchLists {
    std::vector<uint32_t> sky3d_opaque;
    std::vector<uint32_t> sky3d_alpha_test;
    std::vector<uint32_t> sky3d_translucent;
    std::vector<uint32_t> world_opaque;
    std::vector<uint32_t> world_alpha_test;
    std::vector<uint32_t> world_translucent; // Sorted back-to-front relative to camera_pos
};

struct SunLightInfo {
    glm::vec3 dir_to_sun{ 0.0f, 0.0f, 1.0f }; // Normalized direction toward the sun
    glm::vec3 linear_color{ 1.0f, 0.96f, 0.9f };
    float intensity = 0.0f;
};

struct SceneLight {
    uint32_t entity_id = k_invalid_index;
    ecs::LightKind kind = ecs::LightKind::Point;
    glm::vec3 origin{ 0.0f };
    glm::vec3 dir{ 0.0f, 0.0f, -1.0f }; // Spot direction FROM light, or Directional dir TO light
    glm::vec3 linear_color{ 1.0f };
    float intensity = 1.0f;
    float radius = 256.0f;
    float constant_attn = 0.0f;
    float linear_attn = 0.0f;
    float quadratic_attn = 1.0f;
    float stop_dot = 0.0f;
    float stop_dot2 = 0.0f;
    float spot_exponent = 1.0f;
    int32_t style_index = 0;
    std::string custom_pattern;
    uint32_t flags = ecs::k_light_flag_enabled;
    bool starts_on = true;
};

struct CubemapProbe {
    glm::vec3 origin{ 0.0f };
    glm::vec3 box_min{ 0.0f };
    glm::vec3 box_max{ 0.0f };
    uint32_t texture_idx = k_invalid_index;
};

struct ProjectedTextureScene {
    formats::ProjectedTextureInfo info;
    uint32_t cookie_texture_idx = k_invalid_index;
};

struct SceneParticleSystem {
    formats::PcfSystemDef def;
    uint32_t material_index = k_invalid_index;
    uint32_t frame_count = 1u;
};

struct SceneEffectDefaults {
    uint32_t tesla_mat = k_invalid_index;
    uint32_t fire_mat = k_invalid_index;
    uint32_t steam_mat = k_invalid_index;
    uint32_t spark_mat = k_invalid_index;
};

struct SceneEffectAmbient {
    uint32_t entity_id = k_invalid_index;
    glm::vec3 ambient_rgb{ 1.0f };
};

struct SceneEntityMaterial {
    uint32_t entity_id = k_invalid_index;
    uint32_t material_index = k_invalid_index;
};

struct WorldScene {
    std::string map_name;
    bool using_hdr = false;

    std::vector<WorldVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<DrawBatch> batches;
    std::vector<PropVertex> prop_vertices;
    std::vector<uint32_t> prop_indices;
    std::vector<SkinnedVertex> skinned_vertices;
    std::vector<uint32_t> skinned_indices;
    std::vector<PropBatch> prop_batches;
    std::vector<formats::ParsedSkeleton> skeletons;
    std::vector<SceneMaterial> materials;
    std::vector<SceneTexture> textures;
    LightmapAtlas lightmap_atlas;

    Skybox2D skybox_2d;
    std::optional<formats::SkyCameraInfo> skybox_3d;
    std::optional<formats::FogControllerInfo> fog_controller;
    std::optional<formats::ResolvedCamera> initial_camera;
    std::vector<glm::vec3> cubemap_origins;
    std::vector<CubemapProbe> cubemap_probes;
    std::vector<SpriteInstanceMeta> sprites;
    std::optional<SunLightInfo> sun_light;
    std::vector<SceneLight> static_lights; // From BspWorldLight (flagged k_light_flag_baked_in_lightmap)
    std::vector<SceneLight> dynamic_lights; // Non-baked/toggleable/animated HL2 light entities
    std::vector<formats::ColorCorrectionInfo> color_corrections;
    std::vector<uint8_t> color_correction_raw_lut; // Optional VFS-loaded Source 32^3 RGB8 LUT (98304 B)
    std::vector<ProjectedTextureScene> projected_textures;
    std::vector<SceneParticleSystem> particle_systems;
    SceneEffectDefaults effect_defaults;
    std::vector<SceneEffectAmbient> effect_ambients;
    std::vector<SceneEntityMaterial> tesla_entity_materials;
    bool has_water = false;
    bool has_refract = false;

    // M6 simulation metadata (consumed by slw::sim::SimWorld)
    formats::EntityList entities;
    std::vector<DynamicEntityMeta> dynamic_entities;
    formats::CollisionData collision;

    // M10 navigation nodegraph (loaded from maps/graphs/<map>.ain or entity fallback)
    formats::AinGraph nav_graph;

    // Visibility acceleration data copied from BSP for CPU PVS culling (Spec v3.1 Section 7.3)
    std::vector<formats::BspPlane> bsp_planes;
    std::vector<formats::BspNode> bsp_nodes;
    std::vector<int16_t> leaf_clusters; // Indexed by leaf index
    int32_t world_head_node = 0;
    formats::BspVisibility visibility;

    // Statistics
    uint32_t world_face_count = 0;
    uint32_t displacement_count = 0;
    uint32_t static_brush_entity_count = 0;
    uint32_t dynamic_brush_entity_count = 0;
    uint32_t skipped_disabled_brush_count = 0;
    uint32_t skipped_tool_face_count = 0;
    uint32_t static_prop_count = 0;
    uint32_t static_prop_vhv_count = 0;
    uint32_t dynamic_prop_count = 0;
    uint32_t skinned_prop_count = 0;
    uint32_t npc_count = 0;
    uint32_t bumped_lightmap_face_count = 0;
    uint32_t cubemap_count = 0;
    uint32_t water_batch_count = 0;
    uint32_t sprite_count = 0;

    // Traverses the stored BSP tree to find the cluster containing world_point (-1 if outside).
    [[nodiscard]] int32_t find_cluster_for_point(const glm::vec3& world_point) const noexcept;

    // Performs CPU PVS + frustum culling and sorts translucent batches back-to-front.
    // Pass sky3d_frustum == nullptr to skip 3D skybox frustum test (still collects 3D sky batches if skybox_3d exists).
    [[nodiscard]] VisibleBatchLists collect_visible_batches(const glm::vec3& camera_pos,
                                                            const FrustumPlanes& world_frustum,
                                                            const FrustumPlanes* sky3d_frustum = nullptr) const;
};

// Resolve baked map cubemaps and fit their proxy boxes against static world geometry.
void build_cubemap_probes(WorldScene& scene, geometry::TriangleBvh* solid_world_bvh = nullptr);

// Use the same solid brush/displacement mesh for probes and navigation, optionally tagging
// each triangle with a per-material surface ID (indexed by DrawBatch::material_index).
void build_solid_world_bvh(const WorldScene& scene, geometry::TriangleBvh& bvh,
                           std::span<const uint16_t> material_surfaces = {});

// Extracts solid static world brush + displacement triangles (excluding 3D skybox, water, and
// translucent surfaces) for M10 NavCollisionBvh grounding raycasts.
void extract_solid_world_triangles(const WorldScene& scene, std::vector<glm::vec3>& out_positions,
                                   std::vector<uint32_t>& out_indices,
                                   std::span<const uint16_t> material_surfaces = {},
                                   std::vector<uint16_t>* out_tri_surfaces = nullptr);

} // namespace slw::scene
