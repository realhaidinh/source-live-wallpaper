#pragma once

#include "slw/scene/scene_builder.hpp"
#include "slw/core/thread_pool.hpp"

#include <glm/vec3.hpp>

#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace slw::scene::detail {

inline constexpr uint32_t k_skipped_surface_mask = formats::k_surf_sky2d | formats::k_surf_sky |
                                                   formats::k_surf_trigger | formats::k_surf_no_draw |
                                                   formats::k_surf_hint | formats::k_surf_skip;

struct ClusterVisibility {
    int32_t cluster = -1;
    bool is_3d_skybox = false;
};

inline ClusterVisibility resolve_cluster_and_sky3d(const formats::BspFile& bsp, int32_t sky_cluster,
                                                   const glm::vec3& point) noexcept {
    ClusterVisibility res{};
    const int32_t leaf = bsp.find_leaf_for_point(point);
    if (leaf >= 0 && static_cast<size_t>(leaf) < bsp.leafs.size()) {
        res.cluster = bsp.leafs[static_cast<size_t>(leaf)].cluster;
    }
    res.is_3d_skybox =
        (sky_cluster >= 0 && res.cluster >= 0 && bsp.visibility.is_cluster_visible(sky_cluster, res.cluster));
    return res;
}

struct BatchKey {
    int32_t cluster = -1;
    uint32_t material_index = 0;
    RenderPassKind pass_kind = RenderPassKind::Opaque;
    bool is_3d_skybox = false;
    bool is_displacement = false;
    uint32_t entity_id = k_invalid_index;
    uint32_t unique_group = 0;

    bool operator<(const BatchKey& o) const noexcept {
        if (entity_id != o.entity_id) return entity_id < o.entity_id;
        if (is_3d_skybox != o.is_3d_skybox) return is_3d_skybox < o.is_3d_skybox;
        if (pass_kind != o.pass_kind) return pass_kind < o.pass_kind;
        if (cluster != o.cluster) return cluster < o.cluster;
        if (material_index != o.material_index) return material_index < o.material_index;
        if (is_displacement != o.is_displacement) return is_displacement < o.is_displacement;
        return unique_group < o.unique_group;
    }
};

struct BatchAccumulator {
    std::vector<uint32_t> indices;
    glm::vec3 bounds_min{ std::numeric_limits<float>::max() };
    glm::vec3 bounds_max{ std::numeric_limits<float>::lowest() };
    glm::vec3 centroid_accum{ 0.0f };
    uint32_t vertex_ref_count = 0;
};

struct BuilderContext {
    const formats::BspFile& bsp;
    const vfs::FileSystem& vfs;
    const SceneBuildOptions& options;
    WorldScene& scene;
    LightmapAtlasPacker lm_packer;
    ThreadPool* pool = nullptr;

    struct PendingTextureDecode {
        uint32_t tex_index = k_invalid_index;
        std::string vtf_path;
        bool want_srgb = false;
        bool is_cubemap = false;
        bool decode_all_frames = false;
    };
    std::vector<PendingTextureDecode> pending_textures;

    struct PackedLmRef {
        uint32_t entry_index = 0;
        uint32_t w = 0;
        uint32_t h = 0;
        bool is_bumped = false;
    };

    struct DeferredLmUvFixup {
        uint32_t first_vertex = 0;
        uint32_t vertex_count = 0;
        std::optional<uint32_t> lm_entry_index;
        bool is_bumped = false;
        std::vector<glm::vec2> local_luxel_coords;
    };

    std::unordered_map<std::string, uint32_t> texture_cache;
    std::unordered_map<std::string, uint32_t> material_cache;
    std::map<BatchKey, BatchAccumulator> batch_map;
    std::vector<uint32_t> disp_multiblend_offsets;
    std::vector<DeferredLmUvFixup> lm_fixups;
    std::vector<size_t> face_vert_normal_offsets;
    uint32_t next_translucent_group = 1;

    BuilderContext(const formats::BspFile& b, const vfs::FileSystem& v, const SceneBuildOptions& o, WorldScene& s);

    uint32_t get_or_load_texture(const std::string& vtf_path, bool want_srgb, bool decode_all_frames = false);
    uint32_t get_or_load_cubemap(std::string_view env_map_name);
    void flush_pending_textures();
    void find_nearest_two_cubemaps(const glm::vec3& pos, uint32_t& out_idx1, uint32_t& out_idx2, float& out_blend);
    uint32_t find_nearest_cubemap(const glm::vec3& pos);
    uint32_t get_or_load_material(std::string_view raw_mat_name, uint32_t tex_info_flags, bool& out_skip_face,
                                  bool quiet_missing = false, bool force_all_frames = false);
    void resolve_2d_skybox();

    std::optional<PackedLmRef> pack_face_lightmap(const formats::BspFace& face, uint32_t tex_info_flags,
                                                  bool want_bumped);
    void append_triangle_raw(BatchAccumulator& acc, uint32_t i0, uint32_t i1, uint32_t i2, bool flip_winding);
    void append_triangle(BatchAccumulator& acc, uint32_t i0, uint32_t i1, uint32_t i2, const glm::vec3& expected_n);
    void emit_face(size_t face_idx, const formats::BspFace& face, int32_t cluster, bool is_3d_skybox,
                   const glm::vec3& entity_origin, const glm::mat3& entity_rot, bool apply_entity_transform,
                   uint32_t entity_id = k_invalid_index);
};

void build_world_geometry(BuilderContext& ctx, int32_t sky_cluster, const std::vector<int32_t>& face_cluster);
void build_static_props(BuilderContext& ctx, int32_t sky_cluster);
void build_dynamic_props_and_npcs(BuilderContext& ctx, int32_t sky_cluster);
void build_sprites_and_effects(BuilderContext& ctx, int32_t sky_cluster);
void build_collision(const formats::BspFile& bsp, const vfs::FileSystem& vfs, WorldScene& scene, ThreadPool* pool);

} // namespace slw::scene::detail
