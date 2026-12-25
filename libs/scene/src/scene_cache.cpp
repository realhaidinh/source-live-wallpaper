#include "slw/scene/scene_cache.hpp"
#include "slw/core/binary_reader.hpp"
#include "slw/core/hash.hpp"
#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"

#include <cstddef>
#include <fstream>
#include <span>
#include <vector>

namespace slw::scene {

namespace {

constexpr uint64_t k_max_cache_file_bytes = 512ull * 1024ull * 1024ull; // 512 MiB sanity cap

struct CacheFileHeader {
    uint32_t magic = k_scene_cache_magic;
    uint32_t version = k_scene_cache_version;
    uint64_t source_fingerprint = 0;
    uint32_t options_hash = 0;
    uint32_t reserved = 0;
    uint64_t payload_size = 0;
    uint64_t payload_checksum = 0;
};
static_assert(sizeof(CacheFileHeader) == 40);

std::string sanitize_map_cache_key(std::string_view map_name) {
    std::string s = util::to_lower_ascii(map_name);
    util::normalize_slashes_in_place(s);
    const std::string_view stem = util::strip_map_path_to_stem(s);
    std::string out;
    out.reserve(stem.size());
    for (char c : stem) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "unnamed";
    return out;
}

void write_material(util::BinaryWriter& w, const SceneMaterial& m) {
    w.write_string(m.vmt_path);
    w.write_pod(m.shader);
    w.write_pod(m.pass_kind);
    w.write_bool(m.used_fallback);
    w.write_pod(m.base_texture_idx);
    w.write_pod(m.base_texture2_idx);
    w.write_pod(m.bump_texture_idx);
    w.write_pod(m.normal_texture_idx);
    w.write_pod(m.env_map_cubemap_idx);
    w.write_pod(m.env_map_mask_idx);
    w.write_bool(m.alpha_test);
    w.write_pod(m.alpha_test_reference);
    w.write_bool(m.translucent);
    w.write_bool(m.additive);
    w.write_bool(m.no_cull);
    w.write_bool(m.self_illum);
    w.write_bool(m.mod2x);
    w.write_bool(m.no_srgb);
    w.write_bool(m.no_fog);
    w.write_bool(m.base_alpha_env_map_mask);
    w.write_bool(m.normal_map_alpha_env_map_mask);
    w.write_bool(m.wants_nearest_cubemap);
    w.write_pod(m.alpha);
    w.write_pod(m.color);
    w.write_pod(m.env_map_tint);
    w.write_bool(m.is_water_above);
    w.write_bool(m.water_fog_enable);
    w.write_pod(m.water_refract_amount);
    w.write_pod(m.water_reflect_amount);
    w.write_pod(m.water_fog_start);
    w.write_pod(m.water_fog_end);
    w.write_pod(m.water_fog_color);
    w.write_pod(m.water_refract_tint);
    w.write_pod(m.water_reflect_tint);
    w.write_pod(m.water_scroll1);
    w.write_pod(m.water_scroll2);
    w.write_pod(m.base_tex_scroll);
    w.write_pod(m.tex2_scroll);
    w.write_pod(m.bump_tex_scroll);
    w.write_pod_vector(m.source_ids);
}

bool read_material(util::BinaryReader& r, SceneMaterial& m) {
    return r.read_string(m.vmt_path) && r.read_pod(m.shader) && r.read_pod(m.pass_kind) &&
           r.read_bool(m.used_fallback) && r.read_pod(m.base_texture_idx) && r.read_pod(m.base_texture2_idx) &&
           r.read_pod(m.bump_texture_idx) && r.read_pod(m.normal_texture_idx) && r.read_pod(m.env_map_cubemap_idx) &&
           r.read_pod(m.env_map_mask_idx) && r.read_bool(m.alpha_test) && r.read_pod(m.alpha_test_reference) &&
           r.read_bool(m.translucent) && r.read_bool(m.additive) && r.read_bool(m.no_cull) &&
           r.read_bool(m.self_illum) && r.read_bool(m.mod2x) && r.read_bool(m.no_srgb) && r.read_bool(m.no_fog) &&
           r.read_bool(m.base_alpha_env_map_mask) && r.read_bool(m.normal_map_alpha_env_map_mask) &&
           r.read_bool(m.wants_nearest_cubemap) && r.read_pod(m.alpha) && r.read_pod(m.color) &&
           r.read_pod(m.env_map_tint) && r.read_bool(m.is_water_above) && r.read_bool(m.water_fog_enable) &&
           r.read_pod(m.water_refract_amount) && r.read_pod(m.water_reflect_amount) && r.read_pod(m.water_fog_start) &&
           r.read_pod(m.water_fog_end) && r.read_pod(m.water_fog_color) && r.read_pod(m.water_refract_tint) &&
           r.read_pod(m.water_reflect_tint) && r.read_pod(m.water_scroll1) && r.read_pod(m.water_scroll2) &&
           r.read_pod(m.base_tex_scroll) && r.read_pod(m.tex2_scroll) && r.read_pod(m.bump_tex_scroll) &&
           r.read_pod_vector(m.source_ids);
}

void write_texture(util::BinaryWriter& w, const SceneTexture& t) {
    w.write_string(t.vtf_path);
    w.write_bool(t.is_srgb);
    w.write_bool(t.is_cubemap);
    w.write_bool(t.decoded);
    w.write_pod(t.source_id);
    w.write_pod(t.texture.header);
    w.write_pod(t.texture.gpu_format);
    w.write_bool(t.texture.is_hdr_linear);
    w.write_pod_vector(t.texture.slices);
    w.write_pod_vector(t.texture.pixel_data);
}

bool read_texture(util::BinaryReader& r, SceneTexture& t) {
    if (!r.read_string(t.vtf_path) || !r.read_bool(t.is_srgb) || !r.read_bool(t.is_cubemap) ||
        !r.read_bool(t.decoded) || !r.read_pod(t.source_id) || !r.read_pod(t.texture.header) ||
        !r.read_pod(t.texture.gpu_format) || !r.read_bool(t.texture.is_hdr_linear) ||
        !r.read_pod_vector(t.texture.slices) || !r.read_pod_vector(t.texture.pixel_data, 128u * 1024u * 1024u)) {
        return false;
    }
    // Validate slice offsets against pixel_data size to defend against malformed cache files.
    for (const auto& s : t.texture.slices) {
        if (s.data_offset > t.texture.pixel_data.size() || s.data_size > t.texture.pixel_data.size() - s.data_offset) {
            return false;
        }
    }
    return true;
}

void write_scene_light(util::BinaryWriter& w, const SceneLight& l) {
    w.write_pod(l.entity_id);
    w.write_pod(l.kind);
    w.write_pod(l.origin);
    w.write_pod(l.dir);
    w.write_pod(l.linear_color);
    w.write_pod(l.intensity);
    w.write_pod(l.radius);
    w.write_pod(l.constant_attn);
    w.write_pod(l.linear_attn);
    w.write_pod(l.quadratic_attn);
    w.write_pod(l.stop_dot);
    w.write_pod(l.stop_dot2);
    w.write_pod(l.spot_exponent);
    w.write_pod(l.style_index);
    w.write_string(l.custom_pattern);
    w.write_pod(l.flags);
    w.write_bool(l.starts_on);
}

bool read_scene_light(util::BinaryReader& r, SceneLight& l) {
    return r.read_pod(l.entity_id) && r.read_pod(l.kind) && r.read_pod(l.origin) && r.read_pod(l.dir) &&
           r.read_pod(l.linear_color) && r.read_pod(l.intensity) && r.read_pod(l.radius) &&
           r.read_pod(l.constant_attn) && r.read_pod(l.linear_attn) && r.read_pod(l.quadratic_attn) &&
           r.read_pod(l.stop_dot) && r.read_pod(l.stop_dot2) && r.read_pod(l.spot_exponent) &&
           r.read_pod(l.style_index) && r.read_string(l.custom_pattern) && r.read_pod(l.flags) &&
           r.read_bool(l.starts_on);
}

void write_entity_list(util::BinaryWriter& w, const formats::EntityList& list) {
    const uint32_t count = static_cast<uint32_t>(list.entities.size());
    w.write_pod(count);
    for (const auto& ent : list.entities) {
        const uint32_t prop_count = static_cast<uint32_t>(ent.properties.size());
        w.write_pod(prop_count);
        for (const auto& p : ent.properties) {
            w.write_string(p.key);
            w.write_string(p.value);
        }
        const uint32_t out_count = static_cast<uint32_t>(ent.outputs.size());
        w.write_pod(out_count);
        for (const auto& o : ent.outputs) {
            w.write_string(o.output_name);
            w.write_string(o.target);
            w.write_string(o.input);
            w.write_string(o.parameter);
            w.write_pod(o.delay);
            w.write_pod(o.times_to_fire);
        }
    }
}

bool read_entity_list(util::BinaryReader& r, formats::EntityList& list) {
    uint32_t count = 0;
    if (!r.read_pod(count) || count > 262144u || count > r.remaining() / (sizeof(uint32_t) * 2u)) return false;
    list.entities.resize(count);
    for (auto& ent : list.entities) {
        uint32_t prop_count = 0;
        if (!r.read_pod(prop_count) || prop_count > 4096u || prop_count > r.remaining() / (sizeof(uint32_t) * 2u)) {
            return false;
        }
        ent.properties.resize(prop_count);
        for (auto& p : ent.properties) {
            if (!r.read_string(p.key) || !r.read_string(p.value)) return false;
        }
        uint32_t out_count = 0;
        if (!r.read_pod(out_count) || out_count > 4096u ||
            out_count > r.remaining() / (sizeof(uint32_t) * 4u + sizeof(float) + sizeof(int32_t))) {
            return false;
        }
        ent.outputs.resize(out_count);
        for (auto& o : ent.outputs) {
            if (!r.read_string(o.output_name) || !r.read_string(o.target) || !r.read_string(o.input) ||
                !r.read_string(o.parameter) || !r.read_pod(o.delay) || !r.read_pod(o.times_to_fire)) {
                return false;
            }
        }
    }
    return true;
}

void write_skeleton(util::BinaryWriter& w, const formats::ParsedSkeleton& s) {
    w.write_string(s.model_path);
    w.write_pod(s.version);
    w.write_pod(s.checksum);
    w.write_string(s.anim_block_file_name);

    const uint32_t bone_count = static_cast<uint32_t>(s.bones.size());
    w.write_pod(bone_count);
    for (const auto& b : s.bones) {
        w.write_string(b.name);
        w.write_pod(b.parent);
        w.write_pod(b.pos);
        w.write_pod(b.quat);
        w.write_pod(b.rot);
        w.write_pod(b.pos_scale);
        w.write_pod(b.rot_scale);
        w.write_pod(b.pose_to_bone);
        w.write_pod(b.flags);
    }

    const uint32_t pp_count = static_cast<uint32_t>(s.pose_params.size());
    w.write_pod(pp_count);
    for (const auto& p : s.pose_params) {
        w.write_string(p.name);
        w.write_pod(p.flags);
        w.write_pod(p.start);
        w.write_pod(p.end);
        w.write_pod(p.loop);
    }

    const uint32_t anim_count = static_cast<uint32_t>(s.anims.size());
    w.write_pod(anim_count);
    for (const auto& a : s.anims) {
        w.write_string(a.name);
        w.write_pod(a.fps);
        w.write_pod(a.flags);
        w.write_pod(a.num_frames);
        const uint32_t track_count = static_cast<uint32_t>(a.tracks.size());
        w.write_pod(track_count);
        for (const auto& t : a.tracks) {
            w.write_pod(t.bone_index);
            w.write_bool(t.is_delta);
            w.write_pod_vector(t.positions);
            w.write_pod_vector(t.rotations);
        }
    }

    const uint32_t seq_count = static_cast<uint32_t>(s.sequences.size());
    w.write_pod(seq_count);
    for (const auto& seq : s.sequences) {
        w.write_string(seq.name);
        w.write_string(seq.activity_name);
        w.write_pod(seq.flags);
        w.write_pod(seq.activity);
        w.write_pod(seq.act_weight);
        w.write_pod(seq.bb_min);
        w.write_pod(seq.bb_max);
        w.write_pod(seq.group_size);
        w.write_pod(seq.param_index);
        w.write_pod(seq.param_start);
        w.write_pod(seq.param_end);
        w.write_pod(seq.fade_in_time);
        w.write_pod(seq.fade_out_time);
        w.write_pod(seq.cycle_pose_index);
        w.write_pod_vector(seq.anim_indices);
        w.write_pod_vector(seq.bone_weights);
        w.write_pod_vector(seq.pose_keys);
        w.write_pod_vector(seq.auto_layers);
        w.write_string(seq.source_model);
    }

    w.write_pod(s.local_anim_count);
    w.write_pod(s.local_seq_count);
    w.write_pod(s.included_model_count);
    w.write_pod(s.anim_block_count);
    w.write_pod(s.section_anim_count);
    w.write_pod(s.frame_anim_count);
}

bool read_skeleton(util::BinaryReader& r, formats::ParsedSkeleton& s) {
    if (!r.read_string(s.model_path) || !r.read_pod(s.version) || !r.read_pod(s.checksum) ||
        !r.read_string(s.anim_block_file_name)) {
        return false;
    }

    uint32_t bone_count = 0;
    if (!r.read_pod(bone_count) || bone_count > 1024u || bone_count > r.remaining() / 64u) return false;
    s.bones.resize(bone_count);
    for (auto& b : s.bones) {
        if (!r.read_string(b.name) || !r.read_pod(b.parent) || !r.read_pod(b.pos) || !r.read_pod(b.quat) ||
            !r.read_pod(b.rot) || !r.read_pod(b.pos_scale) || !r.read_pod(b.rot_scale) || !r.read_pod(b.pose_to_bone) ||
            !r.read_pod(b.flags)) {
            return false;
        }
    }

    uint32_t pp_count = 0;
    if (!r.read_pod(pp_count) || pp_count > 256u || pp_count > r.remaining() / 20u) return false;
    s.pose_params.resize(pp_count);
    for (auto& p : s.pose_params) {
        if (!r.read_string(p.name) || !r.read_pod(p.flags) || !r.read_pod(p.start) || !r.read_pod(p.end) ||
            !r.read_pod(p.loop)) {
            return false;
        }
    }

    uint32_t anim_count = 0;
    if (!r.read_pod(anim_count) || anim_count > 16384u || anim_count > r.remaining() / 20u) return false;
    s.anims.resize(anim_count);
    for (auto& a : s.anims) {
        if (!r.read_string(a.name) || !r.read_pod(a.fps) || !r.read_pod(a.flags) || !r.read_pod(a.num_frames)) {
            return false;
        }
        uint32_t track_count = 0;
        if (!r.read_pod(track_count) || track_count > 1024u || track_count > r.remaining() / 13u) return false;
        a.tracks.resize(track_count);
        for (auto& t : a.tracks) {
            if (!r.read_pod(t.bone_index) || !r.read_bool(t.is_delta) || !r.read_pod_vector(t.positions, 65536u) ||
                !r.read_pod_vector(t.rotations, 65536u)) {
                return false;
            }
        }
    }

    uint32_t seq_count = 0;
    if (!r.read_pod(seq_count) || seq_count > 16384u || seq_count > r.remaining() / 64u) return false;
    s.sequences.resize(seq_count);
    for (auto& seq : s.sequences) {
        if (!r.read_string(seq.name) || !r.read_string(seq.activity_name) || !r.read_pod(seq.flags) ||
            !r.read_pod(seq.activity) || !r.read_pod(seq.act_weight) || !r.read_pod(seq.bb_min) ||
            !r.read_pod(seq.bb_max) || !r.read_pod(seq.group_size) || !r.read_pod(seq.param_index) ||
            !r.read_pod(seq.param_start) || !r.read_pod(seq.param_end) || !r.read_pod(seq.fade_in_time) ||
            !r.read_pod(seq.fade_out_time) || !r.read_pod(seq.cycle_pose_index) ||
            !r.read_pod_vector(seq.anim_indices, 4096u) || !r.read_pod_vector(seq.bone_weights, 1024u) ||
            !r.read_pod_vector(seq.pose_keys, 512u) || !r.read_pod_vector(seq.auto_layers, 256u) ||
            !r.read_string(seq.source_model)) {
            return false;
        }
    }

    return r.read_pod(s.local_anim_count) && r.read_pod(s.local_seq_count) && r.read_pod(s.included_model_count) &&
           r.read_pod(s.anim_block_count) && r.read_pod(s.section_anim_count) && r.read_pod(s.frame_anim_count);
}

} // namespace

uint32_t hash_build_options(const SceneBuildOptions& options) noexcept {
    uint32_t h = util::k_fnv1a_32_basis;
    h = util::fnv1a_32_update(h, options.decode_textures ? 1u : 0u);
    h = util::fnv1a_32_update(h, options.initial_lightmap_atlas_size);
    h = util::fnv1a_32_update(h, options.max_lightmap_atlas_size);
    h = util::fnv1a_32_update(h, options.hide_window_imposter ? 1u : 0u);
    return h;
}

std::filesystem::path scene_cache_path_for_map(const std::filesystem::path& cache_dir, std::string_view map_name) {
    return cache_dir / (sanitize_map_cache_key(map_name) + ".slwcache");
}

VoidResult save_scene_cache(const std::filesystem::path& cache_path, const WorldScene& scene,
                            uint64_t source_fingerprint, const SceneBuildOptions& options) {
    util::BinaryWriter w(4 * 1024 * 1024);

    w.write_string(scene.map_name);
    w.write_bool(scene.using_hdr);

    w.write_pod_vector(scene.vertices);
    w.write_pod_vector(scene.indices);
    w.write_pod_vector(scene.batches);
    w.write_pod_vector(scene.prop_vertices);
    w.write_pod_vector(scene.prop_indices);
    w.write_pod_vector(scene.skinned_vertices);
    w.write_pod_vector(scene.skinned_indices);
    w.write_pod_vector(scene.prop_batches);

    const uint32_t skel_count = static_cast<uint32_t>(scene.skeletons.size());
    w.write_pod(skel_count);
    for (const auto& sk : scene.skeletons) {
        write_skeleton(w, sk);
    }

    const uint32_t mat_count = static_cast<uint32_t>(scene.materials.size());
    w.write_pod(mat_count);
    for (const auto& m : scene.materials) {
        write_material(w, m);
    }

    const uint32_t tex_count = static_cast<uint32_t>(scene.textures.size());
    w.write_pod(tex_count);
    for (const auto& t : scene.textures) {
        write_texture(w, t);
    }

    w.write_pod(scene.lightmap_atlas.width);
    w.write_pod(scene.lightmap_atlas.height);
    w.write_pod(scene.lightmap_atlas.default_u);
    w.write_pod(scene.lightmap_atlas.default_v);
    w.write_pod(scene.lightmap_atlas.packed_face_count);
    w.write_pod_vector(scene.lightmap_atlas.rgba16f_data);

    w.write_string(scene.skybox_2d.sky_name);
    w.write_pod(scene.skybox_2d.face_texture_indices);
    w.write_bool(scene.skybox_2d.is_hdr);

    w.write_optional_pod(scene.skybox_3d);
    w.write_optional_pod(scene.fog_controller);
    w.write_optional_pod(scene.initial_camera);
    w.write_pod_vector(scene.cubemap_origins);
    w.write_pod_vector(scene.sprites);
    w.write_optional_pod(scene.sun_light);

    const uint32_t static_light_count = static_cast<uint32_t>(scene.static_lights.size());
    w.write_pod(static_light_count);
    for (const auto& l : scene.static_lights)
        write_scene_light(w, l);

    const uint32_t dyn_light_count = static_cast<uint32_t>(scene.dynamic_lights.size());
    w.write_pod(dyn_light_count);
    for (const auto& l : scene.dynamic_lights)
        write_scene_light(w, l);

    w.write_bool(scene.has_water);

    write_entity_list(w, scene.entities);
    w.write_pod_vector(scene.dynamic_entities);

    w.write_pod(scene.nav_graph.version);
    w.write_pod(scene.nav_graph.map_version);
    w.write_pod_vector(scene.nav_graph.nodes);
    w.write_pod_vector(scene.nav_graph.links);

    w.write_pod_vector(scene.bsp_planes);
    w.write_pod_vector(scene.bsp_nodes);
    w.write_pod_vector(scene.leaf_clusters);
    w.write_pod(scene.world_head_node);
    w.write_pod(scene.visibility.num_clusters);
    w.write_pod(scene.visibility.row_bytes);
    w.write_pod_vector(scene.visibility.pvs_bits);

    w.write_pod(scene.world_face_count);
    w.write_pod(scene.displacement_count);
    w.write_pod(scene.static_brush_entity_count);
    w.write_pod(scene.dynamic_brush_entity_count);
    w.write_pod(scene.skipped_disabled_brush_count);
    w.write_pod(scene.skipped_tool_face_count);
    w.write_pod(scene.static_prop_count);
    w.write_pod(scene.static_prop_vhv_count);
    w.write_pod(scene.dynamic_prop_count);
    w.write_pod(scene.skinned_prop_count);
    w.write_pod(scene.npc_count);
    w.write_pod(scene.bumped_lightmap_face_count);
    w.write_pod(scene.cubemap_count);
    w.write_pod(scene.water_batch_count);
    w.write_pod(scene.sprite_count);

    const std::span<const std::byte> payload = w.bytes();
    CacheFileHeader hdr{};
    hdr.magic = k_scene_cache_magic;
    hdr.version = k_scene_cache_version;
    hdr.source_fingerprint = source_fingerprint;
    hdr.options_hash = hash_build_options(options);
    hdr.reserved = 0;
    hdr.payload_size = payload.size();
    hdr.payload_checksum = util::fnv1a_64(payload);

    std::error_code ec;
    if (cache_path.has_parent_path()) {
        std::filesystem::create_directories(cache_path.parent_path(), ec);
        if (ec) {
            return make_error(ErrorCode::IoError, "Unable to create cache dir '{}': {}",
                              cache_path.parent_path().string(), ec.message());
        }
    }

    const std::filesystem::path tmp_path = cache_path.string() + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return make_error(ErrorCode::IoError, "Unable to open temp cache file: {}", tmp_path.string());
        }
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!payload.empty()) {
            ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            return make_error(ErrorCode::IoError, "Failed while writing cache file: {}", tmp_path.string());
        }
    }

    std::filesystem::rename(tmp_path, cache_path, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::copy_file(tmp_path, cache_path, std::filesystem::copy_options::overwrite_existing, ec2);
        std::filesystem::remove(tmp_path, ec);
        if (ec2) {
            return make_error(ErrorCode::IoError, "Failed to commit cache file '{}': {}", cache_path.string(),
                              ec2.message());
        }
    }
    return {};
}

Result<WorldScene> load_scene_cache(const std::filesystem::path& cache_path, uint64_t expected_fingerprint,
                                    const SceneBuildOptions& expected_options) {
    std::ifstream ifs(cache_path, std::ios::in | std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::IoError, "Cache file not found: {}", cache_path.string());
    }
    const std::streamoff total_size = ifs.tellg();
    if (total_size < static_cast<std::streamoff>(sizeof(CacheFileHeader)) ||
        static_cast<uint64_t>(total_size) > k_max_cache_file_bytes) {
        return make_error(ErrorCode::OutOfBounds, "Invalid cache file size ({})", total_size);
    }

    ifs.seekg(0, std::ios::beg);
    CacheFileHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed reading cache header");
    }

    if (hdr.magic != k_scene_cache_magic) {
        return make_error(ErrorCode::InvalidFormat, "Invalid cache magic");
    }
    if (hdr.version != k_scene_cache_version) {
        return make_error(ErrorCode::InvalidFormat, "Cache version mismatch (got {}, expected {})", hdr.version,
                          k_scene_cache_version);
    }
    if (hdr.source_fingerprint != expected_fingerprint) {
        return make_error(ErrorCode::InvalidFormat, "Cache source fingerprint mismatch");
    }
    if (hdr.options_hash != hash_build_options(expected_options)) {
        return make_error(ErrorCode::InvalidFormat, "Cache build options mismatch");
    }
    if (hdr.payload_size != static_cast<uint64_t>(total_size) - sizeof(CacheFileHeader)) {
        return make_error(ErrorCode::OutOfBounds, "Cache payload size mismatch");
    }

    std::vector<std::byte> payload(static_cast<size_t>(hdr.payload_size));
    if (!payload.empty()) {
        ifs.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        if (!ifs) {
            return make_error(ErrorCode::IoError, "Failed reading cache payload");
        }
    }

    if (util::fnv1a_64(payload) != hdr.payload_checksum) {
        return make_error(ErrorCode::InvalidFormat, "Cache checksum mismatch (corrupted file)");
    }

    util::BinaryReader r(payload);
    WorldScene scene{};

    if (!r.read_string(scene.map_name) || !r.read_bool(scene.using_hdr) || !r.read_pod_vector(scene.vertices) ||
        !r.read_pod_vector(scene.indices) || !r.read_pod_vector(scene.batches) ||
        !r.read_pod_vector(scene.prop_vertices) || !r.read_pod_vector(scene.prop_indices) ||
        !r.read_pod_vector(scene.skinned_vertices) || !r.read_pod_vector(scene.skinned_indices) ||
        !r.read_pod_vector(scene.prop_batches)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt geometry section in cache");
    }

    uint32_t skel_count = 0;
    if (!r.read_pod(skel_count) || skel_count > 4096u || skel_count > r.remaining() / 32u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid skeleton count in cache");
    }
    scene.skeletons.resize(skel_count);
    for (auto& sk : scene.skeletons) {
        if (!read_skeleton(r, sk)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt skeleton entry in cache");
        }
    }

    uint32_t mat_count = 0;
    if (!r.read_pod(mat_count) || mat_count > 65536u || mat_count > r.remaining() / 32u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid material count in cache");
    }
    scene.materials.resize(mat_count);
    for (auto& m : scene.materials) {
        if (!read_material(r, m)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt material entry in cache");
        }
    }

    uint32_t tex_count = 0;
    if (!r.read_pod(tex_count) || tex_count > 65536u || tex_count > r.remaining() / 16u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid texture count in cache");
    }
    scene.textures.resize(tex_count);
    for (auto& t : scene.textures) {
        if (!read_texture(r, t)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt texture entry in cache");
        }
    }

    if (!r.read_pod(scene.lightmap_atlas.width) || !r.read_pod(scene.lightmap_atlas.height) ||
        !r.read_pod(scene.lightmap_atlas.default_u) || !r.read_pod(scene.lightmap_atlas.default_v) ||
        !r.read_pod(scene.lightmap_atlas.packed_face_count) ||
        !r.read_pod_vector(scene.lightmap_atlas.rgba16f_data, 64u * 1024u * 1024u)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt lightmap atlas in cache");
    }

    if (!r.read_string(scene.skybox_2d.sky_name) || !r.read_pod(scene.skybox_2d.face_texture_indices) ||
        !r.read_bool(scene.skybox_2d.is_hdr) || !r.read_optional_pod(scene.skybox_3d) ||
        !r.read_optional_pod(scene.fog_controller) || !r.read_optional_pod(scene.initial_camera) ||
        !r.read_pod_vector(scene.cubemap_origins) || !r.read_pod_vector(scene.sprites) ||
        !r.read_optional_pod(scene.sun_light)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt atmosphere/skybox section in cache");
    }

    uint32_t static_light_count = 0;
    if (!r.read_pod(static_light_count) || static_light_count > 65536u || static_light_count > r.remaining() / 32u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid static light count in cache");
    }
    scene.static_lights.resize(static_light_count);
    for (auto& l : scene.static_lights) {
        if (!read_scene_light(r, l)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt static light in cache");
        }
    }

    uint32_t dyn_light_count = 0;
    if (!r.read_pod(dyn_light_count) || dyn_light_count > 65536u || dyn_light_count > r.remaining() / 32u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid dynamic light count in cache");
    }
    scene.dynamic_lights.resize(dyn_light_count);
    for (auto& l : scene.dynamic_lights) {
        if (!read_scene_light(r, l)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt dynamic light in cache");
        }
    }

    if (!r.read_bool(scene.has_water) || !read_entity_list(r, scene.entities) ||
        !r.read_pod_vector(scene.dynamic_entities) || !r.read_pod(scene.nav_graph.version) ||
        !r.read_pod(scene.nav_graph.map_version) ||
        !r.read_pod_vector(scene.nav_graph.nodes, formats::k_max_ain_nodes) ||
        !r.read_pod_vector(scene.nav_graph.links, formats::k_max_ain_links) || !r.read_pod_vector(scene.bsp_planes) ||
        !r.read_pod_vector(scene.bsp_nodes) || !r.read_pod_vector(scene.leaf_clusters) ||
        !r.read_pod(scene.world_head_node) || !r.read_pod(scene.visibility.num_clusters) ||
        !r.read_pod(scene.visibility.row_bytes) || !r.read_pod_vector(scene.visibility.pvs_bits, 64u * 1024u * 1024u)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt entity/visibility section in cache");
    }

    if (!r.read_pod(scene.world_face_count) || !r.read_pod(scene.displacement_count) ||
        !r.read_pod(scene.static_brush_entity_count) || !r.read_pod(scene.dynamic_brush_entity_count) ||
        !r.read_pod(scene.skipped_disabled_brush_count) || !r.read_pod(scene.skipped_tool_face_count) ||
        !r.read_pod(scene.static_prop_count) || !r.read_pod(scene.static_prop_vhv_count) ||
        !r.read_pod(scene.dynamic_prop_count) || !r.read_pod(scene.skinned_prop_count) ||
        !r.read_pod(scene.npc_count) || !r.read_pod(scene.bumped_lightmap_face_count) ||
        !r.read_pod(scene.cubemap_count) || !r.read_pod(scene.water_batch_count) || !r.read_pod(scene.sprite_count)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt stats section in cache");
    }

    if (!r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Unexpected trailing bytes in cache");
    }

    return scene;
}

Result<WorldScene> load_world_scene_cached(vfs::FileSystem& vfs, std::string_view map_name_or_path,
                                           const std::filesystem::path& cache_dir, const SceneBuildOptions& options,
                                           SceneCacheStats* out_stats) {
    if (out_stats) *out_stats = SceneCacheStats{};

    const std::string virtual_path = util::normalize_map_virtual_path(map_name_or_path);
    const uint64_t fingerprint = vfs.compute_mount_fingerprint(virtual_path);
    if (out_stats) out_stats->source_fingerprint = fingerprint;

    const std::filesystem::path cache_path = scene_cache_path_for_map(cache_dir, map_name_or_path);

    if (!cache_dir.empty()) {
        auto cached = load_scene_cache(cache_path, fingerprint, options);
        if (cached) {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(cache_path, ec);
            if (out_stats) {
                out_stats->cache_hit = true;
                out_stats->cache_bytes = ec ? 0u : static_cast<uint64_t>(sz);
            }
            log::info("Scene cache HIT for '{}' ({:.1f} MB)", cached->map_name,
                      static_cast<double>(ec ? 0u : sz) / (1024.0 * 1024.0));
            return cached;
        }
        log::info("Scene cache MISS for '{}' ({}); building from BSP", map_name_or_path, cached.error().message);
    }

    auto built = load_world_scene_from_vfs(vfs, map_name_or_path, options);
    if (!built) {
        return built;
    }

    if (!cache_dir.empty()) {
        if (auto save_res = save_scene_cache(cache_path, *built, fingerprint, options); !save_res) {
            log::warn("Failed to save scene cache '{}': {}", cache_path.string(), save_res.error().message);
        } else {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(cache_path, ec);
            if (out_stats) out_stats->cache_bytes = ec ? 0u : static_cast<uint64_t>(sz);
            log::info("Saved scene cache '{}' ({:.1f} MB)", cache_path.string(),
                      static_cast<double>(ec ? 0u : sz) / (1024.0 * 1024.0));
        }
    }

    return built;
}

Result<uint32_t> clear_disk_cache(const std::filesystem::path& cache_dir) {
    if (cache_dir.empty()) return 0u;
    std::error_code ec;
    if (!std::filesystem::is_directory(cache_dir, ec)) {
        return 0u;
    }
    uint32_t removed = 0;
    for (std::filesystem::directory_iterator it(cache_dir, ec), end; it != end && !ec; it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const std::string ext = it->path().extension().string();
        const std::string name = it->path().filename().string();
        if (ext == ".slwcache" || ext == ".tmp" || name == "vk_pipeline_cache.bin") {
            std::error_code rm_ec;
            if (std::filesystem::remove(it->path(), rm_ec) && !rm_ec) {
                ++removed;
            }
        }
    }
    return removed;
}

} // namespace slw::scene
