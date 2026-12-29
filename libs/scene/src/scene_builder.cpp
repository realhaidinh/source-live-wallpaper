#include "slw/scene/scene_builder.hpp"
#include "slw/core/binary_reader.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/formats/ain.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/formats/pcf.hpp"
#include "slw/physics/rope.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace slw::scene {

namespace {

constexpr uint32_t k_skipped_surface_mask = formats::k_surf_sky2d | formats::k_surf_sky | formats::k_surf_trigger |
                                            formats::k_surf_no_draw | formats::k_surf_hint | formats::k_surf_skip;

struct ClusterVisibility {
    int32_t cluster = -1;
    bool is_3d_skybox = false;
};

ClusterVisibility resolve_cluster_and_sky3d(const formats::BspFile& bsp, int32_t sky_cluster,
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
    uint32_t unique_group = 0; // Non-zero for translucent faces so each sorts independently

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

    std::unordered_map<std::string, uint32_t> texture_cache;
    std::unordered_map<std::string, uint32_t> material_cache;
    std::map<BatchKey, BatchAccumulator> batch_map;
    std::vector<uint32_t> disp_multiblend_offsets;
    uint32_t next_translucent_group = 1;

    BuilderContext(const formats::BspFile& b, const vfs::FileSystem& v, const SceneBuildOptions& o, WorldScene& s)
        : bsp(b), vfs(v), options(o), scene(s), lm_packer(o.initial_lightmap_atlas_size, o.max_lightmap_atlas_size),
          pool((o.thread_pool != nullptr && !ThreadPool::is_current_thread_worker()) ? o.thread_pool : nullptr),
          disp_multiblend_offsets(b.disp_infos.size(), k_invalid_index) {
        // Precompute running cursor into bsp.disp_multiblends in disp_infos index order for flagged displacements.
        uint64_t mb_cursor = 0;
        for (size_t di = 0; di < b.disp_infos.size(); ++di) {
            if (!b.disp_infos[di].has_multiblend) continue;
            const uint32_t vcount = b.disp_infos[di].vertex_count();
            if (vcount > 0u && mb_cursor + vcount <= b.disp_multiblends.size()) {
                disp_multiblend_offsets[di] = static_cast<uint32_t>(mb_cursor);
            }
            mb_cursor += vcount;
        }
    }

    uint32_t get_or_load_texture(const std::string& vtf_path, bool want_srgb, bool decode_all_frames = false) {
        if (vtf_path.empty()) return k_invalid_index;

        const std::string cache_key =
            std::string(want_srgb ? (decode_all_frames ? "SA:" : "S:") : (decode_all_frames ? "LA:" : "L:")) +
            vtf_path;
        if (auto it = texture_cache.find(cache_key); it != texture_cache.end()) {
            return it->second;
        }

        if (pool != nullptr) {
            if (!vfs.exists(vtf_path)) {
                log::warn("Missing VTF texture '{}'", vtf_path);
                texture_cache.emplace(cache_key, k_invalid_index);
                return k_invalid_index;
            }
            SceneTexture st{};
            st.vtf_path = vtf_path;
            st.is_srgb = want_srgb;
            st.decoded = false;
            const uint32_t idx = static_cast<uint32_t>(scene.textures.size());
            scene.textures.push_back(std::move(st));
            pending_textures.push_back(PendingTextureDecode{ idx, vtf_path, want_srgb, false, decode_all_frames });
            texture_cache.emplace(cache_key, idx);
            return idx;
        }

        auto raw_res = vfs.read_file(vtf_path);
        if (!raw_res) {
            log::warn("Missing VTF texture '{}'", vtf_path);
            texture_cache.emplace(cache_key, k_invalid_index);
            return k_invalid_index;
        }

        SceneTexture st{};
        st.vtf_path = vtf_path;
        st.source_id = raw_res->source_id;

        if (options.decode_textures) {
            formats::VtfDecodeOptions decode_opts{};
            decode_opts.decode_all_frames = decode_all_frames;
            auto parsed = formats::parse_vtf(raw_res->data, decode_opts);
            if (!parsed) {
                log::warn("Failed to decode VTF '{}': {}", vtf_path, parsed.error().message);
                texture_cache.emplace(cache_key, k_invalid_index);
                return k_invalid_index;
            }
            st.is_srgb = want_srgb && !parsed->is_hdr_linear &&
                         parsed->gpu_format != formats::GpuTextureFormat::Rg8Snorm &&
                         parsed->gpu_format != formats::GpuTextureFormat::Bc5;
            st.decoded = true;
            st.sheet_sequences = parsed->sheet_sequences;
            st.texture = std::move(*parsed);
        } else {
            auto hdr = formats::inspect_vtf_header(raw_res->data);
            if (!hdr) {
                texture_cache.emplace(cache_key, k_invalid_index);
                return k_invalid_index;
            }
            st.texture.header = *hdr;
            st.is_srgb = want_srgb && (hdr->high_res_format != formats::VtfImageFormat::Rgba16161616F) &&
                         (hdr->high_res_format != formats::VtfImageFormat::Uv88) &&
                         (hdr->high_res_format != formats::VtfImageFormat::Ati2N);
            st.decoded = false;
        }

        const uint32_t idx = static_cast<uint32_t>(scene.textures.size());
        scene.textures.push_back(std::move(st));
        texture_cache.emplace(cache_key, idx);
        return idx;
    }

    uint32_t get_or_load_cubemap(std::string_view env_map_name) {
        if (env_map_name.empty()) return k_invalid_index;
        std::string name = util::to_lower_ascii(env_map_name);
        util::normalize_slashes_in_place(name);
        if (name == "env_cubemap") {
            return k_invalid_index; // Generic placeholder; caller may pick nearest entity cubemap
        }
        while (!name.empty() && name.front() == '/')
            name.erase(name.begin());
        if (!name.starts_with("materials/")) name.insert(0, "materials/");
        if (name.ends_with(".vtf")) name.resize(name.size() - 4);
        if (name.ends_with(".hdr")) name.resize(name.size() - 4);

        const std::string hdr_path = name + ".hdr.vtf";
        const std::string ldr_path = name + ".vtf";
        std::string chosen_path;
        if (bsp.using_hdr && vfs.exists(hdr_path)) {
            chosen_path = hdr_path;
        } else if (vfs.exists(ldr_path)) {
            chosen_path = ldr_path;
        } else if (vfs.exists(hdr_path)) {
            chosen_path = hdr_path;
        } else {
            return k_invalid_index;
        }

        const std::string cache_key = "C:" + chosen_path;
        if (auto it = texture_cache.find(cache_key); it != texture_cache.end()) {
            return it->second;
        }

        if (pool != nullptr) {
            SceneTexture st{};
            st.vtf_path = chosen_path;
            st.is_cubemap = true;
            st.decoded = false;
            const uint32_t idx = static_cast<uint32_t>(scene.textures.size());
            scene.textures.push_back(std::move(st));
            pending_textures.push_back(PendingTextureDecode{ idx, chosen_path, false, true });
            texture_cache.emplace(cache_key, idx);
            return idx;
        }

        auto raw_res = vfs.read_file(chosen_path);
        if (!raw_res) {
            texture_cache.emplace(cache_key, k_invalid_index);
            return k_invalid_index;
        }

        SceneTexture st{};
        st.vtf_path = chosen_path;
        st.source_id = raw_res->source_id;
        st.is_cubemap = true;

        if (options.decode_textures) {
            auto parsed = formats::parse_vtf(raw_res->data);
            if (!parsed || !parsed->header.is_cubemap() || parsed->slices.empty() || parsed->header.width == 0u ||
                parsed->header.width != parsed->header.height || parsed->header.depth != 1u) {
                texture_cache.emplace(cache_key, k_invalid_index);
                return k_invalid_index;
            }
            st.is_srgb = !parsed->is_hdr_linear && parsed->gpu_format != formats::GpuTextureFormat::Rg8Snorm &&
                         parsed->gpu_format != formats::GpuTextureFormat::Bc5;
            st.decoded = true;
            st.sheet_sequences = parsed->sheet_sequences;
            st.texture = std::move(*parsed);
        } else {
            auto hdr = formats::inspect_vtf_header(raw_res->data);
            if (!hdr || !hdr->is_cubemap() || hdr->width == 0u || hdr->width != hdr->height || hdr->depth != 1u) {
                texture_cache.emplace(cache_key, k_invalid_index);
                return k_invalid_index;
            }
            st.texture.header = *hdr;
            st.is_srgb = (hdr->high_res_format != formats::VtfImageFormat::Rgba16161616F);
            st.decoded = false;
        }

        const uint32_t idx = static_cast<uint32_t>(scene.textures.size());
        scene.textures.push_back(std::move(st));
        texture_cache.emplace(cache_key, idx);
        scene.cubemap_count += 1u;
        return idx;
    }

    void flush_pending_textures() {
        if (pending_textures.empty() || pool == nullptr) return;

        struct DecodedResult {
            SceneTexture tex;
            bool ok = false;
            std::string warn_msg;
        };

        const uint32_t count = static_cast<uint32_t>(pending_textures.size());
        std::vector<DecodedResult> results(count);
        std::vector<std::string> vtf_paths;
        vtf_paths.reserve(count);
        for (const auto& req : pending_textures) {
            vtf_paths.push_back(req.vtf_path);
        }

        vfs.read_files_batch(
            vtf_paths,
            [&](size_t i, Result<vfs::ReadFileResult> raw_res) {
                const PendingTextureDecode& req = pending_textures[i];
                DecodedResult& out = results[i];

                if (!raw_res) {
                    if (!req.is_cubemap) {
                        out.warn_msg = "Missing VTF texture '" + req.vtf_path + "'";
                    }
                    return;
                }

                SceneTexture st{};
                st.vtf_path = req.vtf_path;
                st.source_id = raw_res->source_id;
                st.is_cubemap = req.is_cubemap;

                if (options.decode_textures) {
                    formats::VtfDecodeOptions decode_opts{};
                    decode_opts.decode_all_frames = req.decode_all_frames;
                    auto parsed = formats::parse_vtf(raw_res->data, decode_opts);
                    if (!parsed) {
                        if (!req.is_cubemap) {
                            out.warn_msg = "Failed to decode VTF '" + req.vtf_path + "': " + parsed.error().message;
                        }
                        return;
                    }
                    if (req.is_cubemap &&
                        (!parsed->header.is_cubemap() || parsed->slices.empty() || parsed->header.width == 0u ||
                         parsed->header.width != parsed->header.height || parsed->header.depth != 1u)) {
                        return;
                    }
                    if (req.is_cubemap) {
                        st.is_srgb = !parsed->is_hdr_linear &&
                                     parsed->gpu_format != formats::GpuTextureFormat::Rg8Snorm &&
                                     parsed->gpu_format != formats::GpuTextureFormat::Bc5;
                    } else {
                        st.is_srgb = req.want_srgb && !parsed->is_hdr_linear &&
                                     parsed->gpu_format != formats::GpuTextureFormat::Rg8Snorm &&
                                     parsed->gpu_format != formats::GpuTextureFormat::Bc5;
                    }
                    st.decoded = true;
                    if (!req.is_cubemap) {
                        st.sheet_sequences = parsed->sheet_sequences;
                    }
                    st.texture = std::move(*parsed);
                } else {
                    auto hdr = formats::inspect_vtf_header(raw_res->data);
                    if (!hdr) return;
                    if (req.is_cubemap &&
                        (!hdr->is_cubemap() || hdr->width == 0u || hdr->width != hdr->height || hdr->depth != 1u)) {
                        return;
                    }
                    st.texture.header = *hdr;
                    if (req.is_cubemap) {
                        st.is_srgb = (hdr->high_res_format != formats::VtfImageFormat::Rgba16161616F);
                    } else {
                        st.is_srgb = req.want_srgb &&
                                     (hdr->high_res_format != formats::VtfImageFormat::Rgba16161616F) &&
                                     (hdr->high_res_format != formats::VtfImageFormat::Uv88) &&
                                     (hdr->high_res_format != formats::VtfImageFormat::Ati2N);
                    }
                    st.decoded = false;
                }

                out.tex = std::move(st);
                out.ok = true;
            },
            pool);

        std::vector<uint8_t> failed(scene.textures.size(), 0u);
        bool any_failed = false;
        for (uint32_t i = 0; i < count; ++i) {
            const PendingTextureDecode& req = pending_textures[i];
            DecodedResult& res = results[i];
            if (res.ok) {
                scene.textures[req.tex_index] = std::move(res.tex);
                if (req.is_cubemap) {
                    scene.cubemap_count += 1u;
                }
            } else {
                failed[req.tex_index] = 1u;
                any_failed = true;
                if (!res.warn_msg.empty()) {
                    log::warn("{}", res.warn_msg);
                }
            }
        }

        if (any_failed) {
            auto clear_if_failed = [&](uint32_t& idx) -> bool {
                if (idx != k_invalid_index && idx < failed.size() && failed[idx] != 0u) {
                    idx = k_invalid_index;
                    return true;
                }
                return false;
            };
            std::vector<uint8_t> mat_lost_4way_layer(scene.materials.size(), 0u);
            bool any_4way_layer_lost = false;
            for (size_t mi = 0; mi < scene.materials.size(); ++mi) {
                auto& mat = scene.materials[mi];
                clear_if_failed(mat.base_texture_idx);
                clear_if_failed(mat.base_texture2_idx);
                const bool lost3 = clear_if_failed(mat.base_texture3_idx);
                const bool lost4 = clear_if_failed(mat.base_texture4_idx);
                if ((lost3 || lost4) && mat.shader == formats::ShaderKind::Lightmapped4WayBlend) {
                    mat_lost_4way_layer[mi] = 1u;
                    any_4way_layer_lost = true;
                }
                clear_if_failed(mat.bump_texture_idx);
                clear_if_failed(mat.bump_texture2_idx);
                clear_if_failed(mat.bump_texture3_idx);
                clear_if_failed(mat.bump_texture4_idx);
                clear_if_failed(mat.normal_texture_idx);
                clear_if_failed(mat.env_map_mask_idx);
                clear_if_failed(mat.env_map_cubemap_idx);
                clear_if_failed(mat.blend_modulate_idx);
                clear_if_failed(mat.phong_exponent_idx);
                clear_if_failed(mat.detail_texture_idx);
            }
            if (any_4way_layer_lost) {
                std::vector<uint8_t> visited(scene.vertices.size(), 0u);
                for (const auto& batch : scene.batches) {
                    if (!batch.is_displacement || batch.material_index >= scene.materials.size() ||
                        mat_lost_4way_layer[batch.material_index] == 0u) {
                        continue;
                    }
                    const auto& mat = scene.materials[batch.material_index];
                    const bool has_l3 = (mat.base_texture3_idx != k_invalid_index);
                    const bool has_l4 = (mat.base_texture4_idx != k_invalid_index);
                    const uint32_t end_idx =
                        std::min<uint32_t>(batch.first_index + batch.index_count, static_cast<uint32_t>(scene.indices.size()));
                    for (uint32_t ii = batch.first_index; ii < end_idx; ++ii) {
                        const uint32_t vi = scene.indices[ii];
                        if (vi < scene.vertices.size() && visited[vi] == 0u) {
                            visited[vi] = 1u;
                            scene.vertices[vi].blend_weights =
                                normalize_4way_blend_weights(scene.vertices[vi].blend_weights, has_l3, has_l4);
                        }
                    }
                }
            }
            for (auto& batch : scene.batches) {
                clear_if_failed(batch.env_map_cubemap_idx);
                clear_if_failed(batch.env_map_cubemap_idx2);
            }
            for (auto& pb : scene.prop_batches) {
                clear_if_failed(pb.env_map_cubemap_idx);
                clear_if_failed(pb.env_map_cubemap_idx2);
            }
            for (auto& pt : scene.projected_textures) {
                clear_if_failed(pt.cookie_texture_idx);
            }
            for (uint32_t& sky_idx : scene.skybox_2d.face_texture_indices) {
                clear_if_failed(sky_idx);
            }
        }

        // Populate env_sprite base dimensions from decoded texture headers (skip procedural world-sized sprites).
        for (auto& sp : scene.sprites) {
            if (sp.entity_id == k_invalid_index) continue;
            if (sp.material_index < scene.materials.size()) {
                const uint32_t base_idx = scene.materials[sp.material_index].base_texture_idx;
                if (base_idx != k_invalid_index && base_idx < scene.textures.size()) {
                    const auto& hdr = scene.textures[base_idx].texture.header;
                    if (hdr.width > 0) sp.base_width = static_cast<float>(hdr.width);
                    if (hdr.height > 0) sp.base_height = static_cast<float>(hdr.height);
                }
            }
        }

        pending_textures.clear();
    }

    void find_nearest_two_cubemaps(const glm::vec3& pos, uint32_t& out_idx1, uint32_t& out_idx2, float& out_blend) {
        out_idx1 = k_invalid_index;
        out_idx2 = k_invalid_index;
        out_blend = 0.0f;
        if (scene.cubemap_origins.empty()) return;
        std::string map_base = scene.map_name;
        if (auto slash = map_base.find_last_of("/\\"); slash != std::string::npos) {
            map_base = map_base.substr(slash + 1);
        }
        map_base = util::to_lower_ascii(map_base);
        if (map_base.ends_with(".bsp")) map_base.resize(map_base.size() - 4);

        // Sort closest candidates first (check up to 4 nearest until existing VTFs are found).
        std::vector<std::pair<float, size_t>> cands;
        cands.reserve(scene.cubemap_origins.size());
        for (size_t i = 0; i < scene.cubemap_origins.size(); ++i) {
            const glm::vec3 d = scene.cubemap_origins[i] - pos;
            cands.emplace_back(glm::dot(d, d), i);
        }
        const size_t check_n = std::min<size_t>(4u, cands.size());
        std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(check_n), cands.end());
        float d1 = 0.0f;
        float d2 = 0.0f;
        for (size_t k = 0; k < check_n; ++k) {
            const glm::vec3& o = scene.cubemap_origins[cands[k].second];
            const int ix = static_cast<int>(std::lround(o.x));
            const int iy = static_cast<int>(std::lround(o.y));
            const int iz = static_cast<int>(std::lround(o.z));
            const std::string env_name =
                "maps/" + map_base + "/c" + std::to_string(ix) + "_" + std::to_string(iy) + "_" + std::to_string(iz);
            const uint32_t idx = get_or_load_cubemap(env_name);
            if (idx == k_invalid_index) continue;
            if (out_idx1 == k_invalid_index) {
                out_idx1 = idx;
                d1 = std::sqrt(std::max(cands[k].first, 0.0f));
            } else if (idx != out_idx1) {
                out_idx2 = idx;
                d2 = std::sqrt(std::max(cands[k].first, 0.0f));
                break;
            }
        }
        if (out_idx1 != k_invalid_index && out_idx2 != k_invalid_index && (d1 + d2) > 1e-3f) {
            // Smoothly blend near the midpoint between two cubemaps (0 when close to primary, up to 0.5 at midpoint).
            const float ratio = d1 / (d1 + d2);
            out_blend = std::clamp((ratio - 0.25f) * 2.0f, 0.0f, 0.5f);
        }
    }

    uint32_t find_nearest_cubemap(const glm::vec3& pos) {
        uint32_t i1 = k_invalid_index;
        uint32_t i2 = k_invalid_index;
        float b = 0.0f;
        find_nearest_two_cubemaps(pos, i1, i2, b);
        return i1;
    }

    uint32_t get_or_load_material(std::string_view raw_mat_name, uint32_t tex_info_flags, bool& out_skip_face,
                                  bool quiet_missing = false, bool force_all_frames = false) {
        out_skip_face = false;
        if (raw_mat_name.empty()) {
            out_skip_face = true;
            return k_invalid_index;
        }

        auto norm_res = formats::normalize_material_vmt_path(raw_mat_name);
        if (!norm_res) {
            out_skip_face = true;
            return k_invalid_index;
        }
        const std::string& vmt_path = *norm_res;

        if (auto it = material_cache.find(vmt_path); it != material_cache.end()) {
            const uint32_t idx = it->second;
            if (idx == k_invalid_index) {
                out_skip_face = true;
            }
            return idx;
        }

        auto vmt_res = formats::load_and_resolve_vmt(vfs, vmt_path);
        if (!vmt_res) {
            if (!quiet_missing) {
                log::warn("Missing VMT '{}': {}", vmt_path, vmt_res.error().message);
            }
            material_cache.emplace(vmt_path, k_invalid_index);
            out_skip_face = true;
            return k_invalid_index;
        }

        const formats::VmtMaterial& vmt = *vmt_res;
        if (vmt.no_draw) {
            material_cache.emplace(vmt_path, k_invalid_index);
            out_skip_face = true;
            return k_invalid_index;
        }
        if (options.hide_window_imposter && vmt.raw_shader_name == "windowimposter") {
            material_cache.emplace(vmt_path, k_invalid_index);
            out_skip_face = true;
            return k_invalid_index;
        }

        SceneMaterial sm{};
        sm.vmt_path = vmt.material_path;
        sm.shader = vmt.shader;
        sm.used_fallback = vmt.used_fallback;
        sm.alpha_test = vmt.alpha_test;
        sm.alpha_test_reference = vmt.alpha_test_reference;
        sm.translucent = vmt.translucent;
        sm.additive = vmt.additive;
        sm.no_cull = vmt.no_cull;
        sm.self_illum = vmt.self_illum;
        sm.self_illum_fresnel = vmt.self_illum_fresnel;
        sm.mod2x = vmt.mod2x;
        sm.no_srgb = vmt.no_srgb;
        sm.no_fog = vmt.no_fog;
        sm.base_alpha_env_map_mask = vmt.base_alpha_env_map_mask;
        sm.normal_map_alpha_env_map_mask = vmt.normal_map_alpha_env_map_mask;
        sm.ss_bump = vmt.ss_bump;
        sm.phong = vmt.phong;
        sm.phong_albedo_tint = vmt.phong_albedo_tint;
        sm.rim_light = vmt.rim_light;
        sm.half_lambert = vmt.half_lambert;
        sm.env_map_fresnel = vmt.env_map_fresnel;
        sm.alpha = vmt.alpha;
        sm.seamless_scale = vmt.seamless_scale;
        sm.env_map_contrast = vmt.env_map_contrast;
        sm.env_map_saturation = vmt.env_map_saturation;
        sm.detail_scale = vmt.detail_scale;
        sm.detail_blend_factor = vmt.detail_blend_factor;
        sm.detail_blend_mode = vmt.detail_blend_mode;
        sm.phong_exponent = vmt.phong_exponent;
        sm.phong_boost = vmt.phong_boost;
        sm.rim_light_exponent = vmt.rim_light_exponent;
        sm.rim_light_boost = vmt.rim_light_boost;
        sm.color = vmt.color;
        sm.env_map_tint = vmt.env_map_tint;
        sm.env_map_fresnel_minmax_exp = vmt.env_map_fresnel_minmax_exp;
        sm.self_illum_tint = vmt.self_illum_tint;
        sm.self_illum_fresnel_minmax_exp = vmt.self_illum_fresnel_minmax_exp;
        sm.phong_fresnel_ranges = vmt.phong_fresnel_ranges;
        sm.phong_tint = vmt.phong_tint;
        sm.ambient_occl_color = vmt.ambient_occl_color;
        sm.eyeball_radius = vmt.eyeball_radius;
        sm.dilation = vmt.dilation;
        sm.parallax_strength = vmt.parallax_strength;
        sm.cornea_bump_strength = vmt.cornea_bump_strength;
        sm.raytrace_sphere = vmt.raytrace_sphere;
        sm.sphere_texkill = vmt.sphere_texkill;
        sm.is_water_above = vmt.is_water_above;
        sm.water_fog_enable = vmt.water_fog_enable;
        sm.water_refract_amount = vmt.water_refract_amount;
        sm.water_reflect_amount = vmt.water_reflect_amount;
        sm.water_fog_start = vmt.water_fog_start;
        sm.water_fog_end = vmt.water_fog_end;
        sm.water_fog_color = vmt.water_fog_color;
        sm.water_refract_tint = vmt.water_refract_tint;
        sm.water_reflect_tint = vmt.water_reflect_tint;
        sm.water_scroll1 = vmt.water_scroll1;
        sm.water_scroll2 = vmt.water_scroll2;
        sm.water_normal_fps = vmt.water_normal_fps;
        sm.base_tex_scroll = vmt.base_tex_scroll;
        sm.tex2_scroll = vmt.tex2_scroll;
        sm.bump_tex_scroll = vmt.bump_tex_scroll;
        sm.base_tex_fps = vmt.base_tex_fps;
        if (vmt.shader == formats::ShaderKind::Water) {
            const std::string lower_path = util::to_lower_ascii(vmt_path);
            sm.is_chemical_water = (vmt.surface_prop == "slime") ||
                                   (lower_path.find("slime") != std::string::npos) ||
                                   (lower_path.find("toxic") != std::string::npos) ||
                                   (lower_path.find("chemical") != std::string::npos) ||
                                   (lower_path.find("acid") != std::string::npos);
        }
        sm.layer_uv_scale = vmt.layer_uv_scale;
        sm.fresnel_power = vmt.fresnel_power;
        sm.min_reflectivity = vmt.min_reflectivity;
        sm.max_reflectivity = vmt.max_reflectivity;
        sm.reflect_amount = vmt.water_reflect_amount;
        sm.reflect_tint = vmt.water_reflect_tint;
        sm.flow_color = vmt.flow_color;
        sm.overbright_factor = vmt.overbright_factor;
        sm.add_self = vmt.add_self;
        sm.source_ids = vmt.source_ids;

        const bool is_translucent = vmt.translucent || vmt.additive || vmt.alpha < 0.999f ||
                                    vmt.shader == formats::ShaderKind::Water ||
                                    vmt.shader == formats::ShaderKind::Refract ||
                                    vmt.shader == formats::ShaderKind::DecalModulate ||
                                    vmt.shader == formats::ShaderKind::SolidEnergy ||
                                    vmt.shader == formats::ShaderKind::SpriteCard ||
                                    (tex_info_flags & formats::k_surf_trans) != 0u;

        if (is_translucent) {
            sm.pass_kind = RenderPassKind::Translucent;
        } else if (vmt.alpha_test) {
            sm.pass_kind = RenderPassKind::AlphaTest;
        } else {
            sm.pass_kind = RenderPassKind::Opaque;
        }

        // Modulate2x consumes a multiplier with a neutral midpoint of 0.5.
        const bool want_srgb_albedo = !vmt.no_srgb && vmt.shader != formats::ShaderKind::DecalModulate;
        const std::string& primary_tex = (!vmt.base_texture.empty()) ? vmt.base_texture : vmt.hdr_compressed_texture;
        const bool anim_base_tex =
            (vmt.base_tex_fps > 0.0f) || (vmt.shader == formats::ShaderKind::SpriteCard) || force_all_frames;
        sm.base_texture_idx = get_or_load_texture(primary_tex, want_srgb_albedo, anim_base_tex);
        sm.base_texture2_idx = get_or_load_texture(vmt.base_texture2, want_srgb_albedo);
        sm.base_texture3_idx = get_or_load_texture(vmt.base_texture3, want_srgb_albedo);
        sm.base_texture4_idx = get_or_load_texture(vmt.base_texture4, want_srgb_albedo);
        // background01's camera_tv_breen looks at brush_breen_combineslate. Use its poster
        // for the three curved monitor layers until the renderer supports live camera targets.
        if (vmt.shader == formats::ShaderKind::UnlitTwoTexture && primary_tex.empty() && vmt.additive &&
            sm.base_texture2_idx != k_invalid_index &&
            (vmt_path == "materials/dev/dev_combinemonitor_3.vmt" ||
             vmt_path == "materials/dev/dev_combinemonitor_b.vmt") &&
            util::equals_ignore_case(util::strip_map_path_to_stem(scene.map_name), "background01")) {
            auto slate = formats::load_and_resolve_vmt(vfs, "props/paperposter003a");
            if (slate) {
                sm.base_texture_idx = get_or_load_texture(slate->base_texture, true);
                sm.monitor_slate = sm.base_texture_idx != k_invalid_index;
            }
        }
        const bool anim_water_normal = (vmt.shader == formats::ShaderKind::Water && vmt.water_normal_fps > 0.0f);
        sm.bump_texture_idx = get_or_load_texture(vmt.bump_map, false, anim_water_normal);
        sm.bump_texture2_idx = get_or_load_texture(vmt.bump_map2, false);
        sm.bump_texture3_idx = get_or_load_texture(vmt.bump_map3, false);
        sm.bump_texture4_idx = get_or_load_texture(vmt.bump_map4, false);
        sm.normal_texture_idx = get_or_load_texture(vmt.normal_map, false, anim_water_normal);
        if (vmt.shader == formats::ShaderKind::SolidEnergy && sm.normal_texture_idx == k_invalid_index &&
            !vmt.flow_map.empty()) {
            sm.normal_texture_idx = get_or_load_texture(vmt.flow_map, false);
        }
        sm.env_map_mask_idx = get_or_load_texture(vmt.env_map_mask, false);
        sm.blend_modulate_idx = get_or_load_texture(vmt.blend_modulate_texture, false);
        sm.phong_exponent_idx = get_or_load_texture(vmt.phong_exponent_texture, false);
        // Load $detail linear so Mod2x neutral 0.5 stays 0.5 without sRGB darkening.
        sm.detail_texture_idx = get_or_load_texture(vmt.detail_texture, false);
        sm.iris_texture_idx = get_or_load_texture(vmt.iris_texture, want_srgb_albedo);
        sm.cornea_texture_idx = get_or_load_texture(vmt.cornea_texture, false);
        sm.ambient_occl_texture_idx = get_or_load_texture(vmt.ambient_occl_texture, false);
        if (!vmt.env_map.empty()) {
            if (util::equals_ignore_case(vmt.env_map, "env_cubemap")) {
                sm.wants_nearest_cubemap = true;
            } else {
                sm.env_map_cubemap_idx = get_or_load_cubemap(vmt.env_map);
            }
        }

        const uint32_t idx = static_cast<uint32_t>(scene.materials.size());
        scene.materials.push_back(std::move(sm));
        material_cache.emplace(vmt_path, idx);
        return idx;
    }

    // Packs the flat lightmap for a face and returns its packer entry index (plus w/h), or std::nullopt if unlit/invalid.
    struct PackedLmRef {
        uint32_t entry_index = 0;
        uint32_t w = 0;
        uint32_t h = 0;
        bool is_bumped = false;
    };

    std::optional<PackedLmRef> pack_face_lightmap(const formats::BspFace& face, uint32_t tex_info_flags,
                                                  bool want_bumped) {
        if (!face.has_lightmap() || (tex_info_flags & formats::k_surf_no_light) != 0u) {
            return std::nullopt;
        }

        const int32_t lm_w = face.lightmap_width();
        const int32_t lm_h = face.lightmap_height();
        if (lm_w <= 0 || lm_h <= 0 || lm_w > 1024 || lm_h > 1024) {
            return std::nullopt;
        }
        if (face.light_offset < 0 || (face.light_offset % 4) != 0) {
            return std::nullopt;
        }

        const size_t sample_start = static_cast<size_t>(face.light_offset) / 4u;
        const size_t texel_count = static_cast<size_t>(lm_w) * static_cast<size_t>(lm_h);
        const bool is_bumped = (tex_info_flags & formats::k_surf_bump_light) != 0u;
        const size_t style_count = std::max<size_t>(1u, face.light_style_count());
        const size_t total_required = texel_count * (is_bumped ? 4u : 1u) * style_count;

        if (sample_start > bsp.lighting.size() || total_required > bsp.lighting.size() - sample_start) {
            return std::nullopt;
        }

        std::span<const formats::ColorRGBExp32> flat_span(bsp.lighting.data() + sample_start, texel_count);
        if (is_bumped && want_bumped) {
            std::span<const formats::ColorRGBExp32> b1(bsp.lighting.data() + sample_start + texel_count * 1u,
                                                       texel_count);
            std::span<const formats::ColorRGBExp32> b2(bsp.lighting.data() + sample_start + texel_count * 2u,
                                                       texel_count);
            std::span<const formats::ColorRGBExp32> b3(bsp.lighting.data() + sample_start + texel_count * 3u,
                                                       texel_count);
            auto idx_res = lm_packer.add_bumped_lightmap(static_cast<uint32_t>(lm_w), static_cast<uint32_t>(lm_h),
                                                         flat_span, b1, b2, b3);
            if (idx_res) {
                scene.bumped_lightmap_face_count += 1u;
                return PackedLmRef{ *idx_res, static_cast<uint32_t>(lm_w), static_cast<uint32_t>(lm_h), true };
            }
            // Fall back to flat block if 4x width didn't fit.
            log::warn("Bumped lightmap ({}x{}) fallback to flat: {}", lm_w, lm_h, idx_res.error().message);
        }

        auto idx_res = lm_packer.add_lightmap(static_cast<uint32_t>(lm_w), static_cast<uint32_t>(lm_h), flat_span);
        if (!idx_res) {
            log::warn("Failed to pack lightmap ({}x{}): {}", lm_w, lm_h, idx_res.error().message);
            return std::nullopt;
        }
        return PackedLmRef{ *idx_res, static_cast<uint32_t>(lm_w), static_cast<uint32_t>(lm_h), false };
    }

    void append_triangle_raw(BatchAccumulator& acc, uint32_t i0, uint32_t i1, uint32_t i2, bool flip_winding) {
        if (flip_winding) {
            std::swap(i1, i2);
        }

        acc.indices.push_back(i0);
        acc.indices.push_back(i1);
        acc.indices.push_back(i2);

        for (uint32_t idx : { i0, i1, i2 }) {
            const glm::vec3& p = scene.vertices[idx].position;
            acc.bounds_min = glm::min(acc.bounds_min, p);
            acc.bounds_max = glm::max(acc.bounds_max, p);
            acc.centroid_accum += p;
            acc.vertex_ref_count += 1u;
        }
    }

    void append_triangle(BatchAccumulator& acc, uint32_t i0, uint32_t i1, uint32_t i2,
                         const glm::vec3& expected_normal) {

        const glm::vec3& p0 = scene.vertices[i0].position;
        const glm::vec3& p1 = scene.vertices[i1].position;
        const glm::vec3& p2 = scene.vertices[i2].position;

        const glm::vec3 tri_cross = glm::cross(p1 - p0, p2 - p0);
        // Enforce outward CCW winding relative to expected_normal.
        append_triangle_raw(acc, i0, i1, i2, glm::dot(tri_cross, expected_normal) < 0.0f);
    }

    // Stores unnormalized (texel-space) lightmap coordinates into vertex.lightmap_uv;
    // normalized after the atlas finishes packing (in case the atlas resized dynamically!).
    struct DeferredLmUvFixup {
        uint32_t first_vertex = 0;
        uint32_t vertex_count = 0;
        std::optional<uint32_t> lm_entry_index; // empty -> default white texel
        bool is_bumped = false;
        std::vector<glm::vec2> local_luxel_coords; // [0..w-1, 0..h-1] per vertex
    };
    std::vector<DeferredLmUvFixup> lm_fixups;
    std::vector<size_t> face_vert_normal_offsets;

    void emit_face(size_t face_idx, const formats::BspFace& face, int32_t cluster, bool is_3d_skybox,
                   const glm::vec3& brush_origin, const glm::mat3& brush_rot, bool has_brush_transform,
                   uint32_t entity_id = k_invalid_index) {

        if (face.num_edges < 3 || face.first_edge < 0) return;
        if (face.tex_info < 0 || static_cast<size_t>(face.tex_info) >= bsp.tex_info.size()) return;

        const formats::BspTexInfo& ti = bsp.tex_info[static_cast<size_t>(face.tex_info)];
        if ((ti.flags & k_skipped_surface_mask) != 0u) {
            scene.skipped_tool_face_count += 1u;
            return;
        }

        if (ti.tex_data < 0 || static_cast<size_t>(ti.tex_data) >= bsp.tex_data.size()) return;
        const formats::BspTexData& td = bsp.tex_data[static_cast<size_t>(ti.tex_data)];

        bool skip_mat = false;
        const uint32_t mat_idx = get_or_load_material(bsp.get_face_material_name(face), ti.flags, skip_mat);
        if (skip_mat || mat_idx == k_invalid_index) {
            scene.skipped_tool_face_count += 1u;
            return;
        }

        const float tex_w = (td.width > 0) ? static_cast<float>(td.width) : 1.0f;
        const float tex_h = (td.height > 0) ? static_cast<float>(td.height) : 1.0f;

        // Collect face boundary vertices in BSP local space
        const size_t num_edges = static_cast<size_t>(face.num_edges);
        if (static_cast<uint64_t>(face.first_edge) + num_edges > bsp.surf_edges.size()) return;

        std::vector<glm::vec3> poly_pos;
        poly_pos.reserve(num_edges);
        for (size_t e = 0; e < num_edges; ++e) {
            const int32_t se = bsp.surf_edges[static_cast<size_t>(face.first_edge) + e];
            const size_t edge_idx = static_cast<size_t>(se >= 0 ? se : -se);
            if (edge_idx >= bsp.edges.size()) return;
            const uint16_t v_idx = (se >= 0) ? bsp.edges[edge_idx].v0 : bsp.edges[edge_idx].v1;
            if (v_idx >= bsp.vertices.size()) return;
            poly_pos.push_back(bsp.vertices[v_idx]);
        }

        glm::vec3 face_normal(0.0f, 0.0f, 1.0f);
        if (face.plane_num < bsp.planes.size()) {
            // In Source VBSP, face.plane_num already references the face-aligned outward plane
            // (both side==0 and side==1 have surf_edges wound CW relative to +plane.normal).
            // Flipping by face.side would double-invert ~31% of map faces and displacements.
            face_normal = bsp.planes[face.plane_num].normal;
        }
        const glm::vec3 world_normal = has_brush_transform ? glm::normalize(brush_rot * face_normal) : face_normal;

        const bool has_bump_mat = scene.materials[mat_idx].bump_texture_idx != k_invalid_index;
        const auto lm_rect = pack_face_lightmap(face, ti.flags, has_bump_mat);
        const RenderPassKind pass_kind = scene.materials[mat_idx].pass_kind;

        // Compute orthonormal world-space tangent basis along texture_vecs[0] (S) and [1] (T).
        glm::vec3 raw_s =
            has_brush_transform ? (brush_rot * glm::vec3(ti.texture_vecs[0])) : glm::vec3(ti.texture_vecs[0]);
        glm::vec3 raw_t =
            has_brush_transform ? (brush_rot * glm::vec3(ti.texture_vecs[1])) : glm::vec3(ti.texture_vecs[1]);
        glm::vec3 tan_vec = raw_s - world_normal * glm::dot(raw_s, world_normal);
        const float tan_len = glm::length(tan_vec);
        if (tan_len > 1e-6f) {
            tan_vec /= tan_len;
        } else {
            tan_vec = (std::abs(world_normal.z) < 0.9f)
                          ? glm::normalize(glm::cross(glm::vec3(0.0f, 0.0f, 1.0f), world_normal))
                          : glm::vec3(1.0f, 0.0f, 0.0f);
        }
        const float bitan_sign = (glm::dot(glm::cross(world_normal, tan_vec), raw_t) < 0.0f) ? -1.0f : 1.0f;
        const glm::vec4 world_tangent(tan_vec, bitan_sign);

        auto compute_base_uv = [&](const glm::vec3& local_pos) -> glm::vec2 {
            const float u = (glm::dot(local_pos, glm::vec3(ti.texture_vecs[0])) + ti.texture_vecs[0].w) / tex_w;
            const float v = (glm::dot(local_pos, glm::vec3(ti.texture_vecs[1])) + ti.texture_vecs[1].w) / tex_h;
            return glm::vec2(u, v);
        };

        // -----------------------------------------------------------------
        // Path A: Displacement surface tessellation (DISPINFO + DISP_VERTS)
        // -----------------------------------------------------------------
        if (face.disp_info >= 0 && static_cast<size_t>(face.disp_info) < bsp.disp_infos.size() &&
            poly_pos.size() == 4) {
            const formats::BspDispInfo& disp = bsp.disp_infos[static_cast<size_t>(face.disp_info)];
            const uint32_t dim = disp.grid_dimension();
            const uint32_t vert_count = disp.vertex_count();
            if (dim >= 5 && disp.disp_vert_start >= 0 &&
                static_cast<uint64_t>(disp.disp_vert_start) + vert_count <= bsp.disp_verts.size()) {

                // Align corner 0 to disp.start_position
                size_t start_corner = 0;
                float best_dist_sq = std::numeric_limits<float>::max();
                for (size_t c = 0; c < 4; ++c) {
                    const glm::vec3 d = poly_pos[c] - disp.start_position;
                    const float d_sq = glm::dot(d, d);
                    if (d_sq < best_dist_sq) {
                        best_dist_sq = d_sq;
                        start_corner = c;
                    }
                }

                const glm::vec3 c0 = poly_pos[(start_corner + 0u) % 4u];
                const glm::vec3 c1 = poly_pos[(start_corner + 1u) % 4u];
                const glm::vec3 c2 = poly_pos[(start_corner + 2u) % 4u];
                const glm::vec3 c3 = poly_pos[(start_corner + 3u) % 4u];

                const uint32_t first_vertex = static_cast<uint32_t>(scene.vertices.size());
                scene.vertices.resize(first_vertex + vert_count);

                DeferredLmUvFixup fixup{};
                fixup.first_vertex = first_vertex;
                fixup.vertex_count = vert_count;
                fixup.lm_entry_index = lm_rect ? std::optional<uint32_t>(lm_rect->entry_index) : std::nullopt;
                fixup.is_bumped = lm_rect.has_value() && lm_rect->is_bumped;
                fixup.local_luxel_coords.resize(vert_count);

                const float inv_steps = 1.0f / static_cast<float>(dim - 1u);
                const float lm_span_x = lm_rect ? static_cast<float>(lm_rect->w - 1u) : 0.0f;
                const float lm_span_y = lm_rect ? static_cast<float>(lm_rect->h - 1u) : 0.0f;

                const uint32_t mb_offset = disp_multiblend_offsets[static_cast<size_t>(face.disp_info)];
                const SceneMaterial& disp_mat = scene.materials[mat_idx];
                const bool use_4way_multiblend = (disp_mat.shader == formats::ShaderKind::Lightmapped4WayBlend) &&
                                                 disp.has_multiblend && (mb_offset != k_invalid_index);
                const bool has_layer3 = (disp_mat.base_texture3_idx != k_invalid_index);
                const bool has_layer4 = (disp_mat.base_texture4_idx != k_invalid_index);

                for (uint32_t y = 0; y < dim; ++y) {
                    const float fy = static_cast<float>(y) * inv_steps;
                    const glm::vec3 left_edge = glm::mix(c0, c1, fy);
                    const glm::vec3 right_edge = glm::mix(c3, c2, fy);

                    for (uint32_t x = 0; x < dim; ++x) {
                        const float fx = static_cast<float>(x) * inv_steps;
                        const uint32_t local_idx = y * dim + x;
                        const formats::BspDispVert& dv =
                            bsp.disp_verts[static_cast<size_t>(disp.disp_vert_start) + local_idx];

                        const glm::vec3 base_pos = glm::mix(left_edge, right_edge, fx);
                        const glm::vec3 disp_pos = base_pos + dv.vec * dv.dist;

                        WorldVertex& v = scene.vertices[first_vertex + local_idx];
                        v.position = has_brush_transform ? (brush_rot * disp_pos + brush_origin) : disp_pos;
                        v.normal = world_normal;
                        v.tangent = world_tangent;
                        v.base_uv = compute_base_uv(base_pos);
                        if (use_4way_multiblend) {
                            const formats::BspDispMultiBlend& mb =
                                bsp.disp_multiblends[static_cast<size_t>(mb_offset) + local_idx];
                            v.blend_weights = normalize_4way_blend_weights(mb.multiblend, has_layer3, has_layer4);
                        } else {
                            const float alpha = std::clamp(dv.alpha / 255.0f, 0.0f, 1.0f);
                            v.blend_weights = glm::vec4(1.0f - alpha, alpha, 0.0f, 0.0f);
                        }

                        fixup.local_luxel_coords[local_idx] = glm::vec2(fx * lm_span_x, fy * lm_span_y);
                    }
                }

                // Determine consistent outward winding ONCE from the flat base quad corners (c0, c1, c2, c3)
                // rather than per displaced triangle so curved/overhanging cave displacements (>90 deg from
                // the flat base plane) never get individual triangles inverted and backface-culled.
                const glm::vec3 base_c0 = has_brush_transform ? (brush_rot * c0 + brush_origin) : c0;
                const glm::vec3 base_c1 = has_brush_transform ? (brush_rot * c1 + brush_origin) : c1;
                const glm::vec3 base_c3 = has_brush_transform ? (brush_rot * c3 + brush_origin) : c3;
                const bool flip_disp_winding =
                    glm::dot(glm::cross(base_c1 - base_c0, base_c3 - base_c0), world_normal) < 0.0f;

                // Compute smooth displaced vertex normals from grid neighbors.
                // On the grid, x runs along (c3 - c0) and y runs along (c1 - c0), so cross(dx, dy)
                // has the opposite sign of cross(c1 - c0, c3 - c0).
                for (uint32_t y = 0; y < dim; ++y) {
                    const uint32_t y_prev = (y > 0) ? (y - 1u) : 0u;
                    const uint32_t y_next = (y + 1u < dim) ? (y + 1u) : (dim - 1u);
                    for (uint32_t x = 0; x < dim; ++x) {
                        const uint32_t x_prev = (x > 0) ? (x - 1u) : 0u;
                        const uint32_t x_next = (x + 1u < dim) ? (x + 1u) : (dim - 1u);

                        const glm::vec3& p_l = scene.vertices[first_vertex + y * dim + x_prev].position;
                        const glm::vec3& p_r = scene.vertices[first_vertex + y * dim + x_next].position;
                        const glm::vec3& p_d = scene.vertices[first_vertex + y_prev * dim + x].position;
                        const glm::vec3& p_u = scene.vertices[first_vertex + y_next * dim + x].position;

                        glm::vec3 n = glm::cross(p_r - p_l, p_u - p_d);
                        const float len = glm::length(n);
                        if (len > 1e-6f) {
                            n /= len;
                            if (!flip_disp_winding) n = -n;
                            scene.vertices[first_vertex + y * dim + x].normal = n;
                        }
                    }
                }

                lm_fixups.push_back(std::move(fixup));

                BatchKey key{};
                key.cluster = cluster;
                key.material_index = mat_idx;
                key.pass_kind = pass_kind;
                key.is_3d_skybox = is_3d_skybox;
                key.is_displacement = true;
                key.unique_group = (pass_kind == RenderPassKind::Translucent) ? next_translucent_group++ : 0u;

                BatchAccumulator& acc = batch_map[key];
                for (uint32_t y = 0; y + 1u < dim; ++y) {
                    for (uint32_t x = 0; x + 1u < dim; ++x) {
                        const uint32_t i00 = first_vertex + y * dim + x;
                        const uint32_t i10 = first_vertex + y * dim + (x + 1u);
                        const uint32_t i01 = first_vertex + (y + 1u) * dim + x;
                        const uint32_t i11 = first_vertex + (y + 1u) * dim + (x + 1u);

                        if (((x + y) & 1u) == 0u) {
                            append_triangle_raw(acc, i00, i01, i11, flip_disp_winding);
                            append_triangle_raw(acc, i00, i11, i10, flip_disp_winding);
                        } else {
                            append_triangle_raw(acc, i00, i01, i10, flip_disp_winding);
                            append_triangle_raw(acc, i10, i01, i11, flip_disp_winding);
                        }
                    }
                }

                scene.displacement_count += 1u;
                return;
            }
        }

        // -----------------------------------------------------------------
        // Path B: Standard convex brush polygon (triangle fan)
        // -----------------------------------------------------------------
        const uint32_t first_vertex = static_cast<uint32_t>(scene.vertices.size());
        scene.vertices.resize(first_vertex + static_cast<uint32_t>(poly_pos.size()));

        DeferredLmUvFixup fixup{};
        fixup.first_vertex = first_vertex;
        fixup.vertex_count = static_cast<uint32_t>(poly_pos.size());
        fixup.lm_entry_index = lm_rect ? std::optional<uint32_t>(lm_rect->entry_index) : std::nullopt;
        fixup.is_bumped = lm_rect.has_value() && lm_rect->is_bumped;
        fixup.local_luxel_coords.resize(poly_pos.size());

        const float max_lu = lm_rect ? static_cast<float>(lm_rect->w - 1u) : 0.0f;
        const float max_lv = lm_rect ? static_cast<float>(lm_rect->h - 1u) : 0.0f;

        const bool has_smooth_normals =
            face_idx < face_vert_normal_offsets.size() && !bsp.vert_normals.empty() &&
            face_vert_normal_offsets[face_idx] <= bsp.vert_normal_indices.size() &&
            poly_pos.size() <= bsp.vert_normal_indices.size() - face_vert_normal_offsets[face_idx];

        for (size_t i = 0; i < poly_pos.size(); ++i) {
            const glm::vec3& local_pos = poly_pos[i];
            WorldVertex& v = scene.vertices[first_vertex + static_cast<uint32_t>(i)];
            v.position = has_brush_transform ? (brush_rot * local_pos + brush_origin) : local_pos;
            glm::vec3 v_normal = world_normal;
            if (has_smooth_normals) {
                const uint16_t vn_idx = bsp.vert_normal_indices[face_vert_normal_offsets[face_idx] + i];
                if (vn_idx < bsp.vert_normals.size()) {
                    const glm::vec3 vn = bsp.vert_normals[vn_idx];
                    const float len = glm::length(vn);
                    if (std::isfinite(len) && len > 1e-4f && glm::dot(vn, face_normal) > 0.0f) {
                        const glm::vec3 unit_vn = vn / len;
                        v_normal = has_brush_transform ? glm::normalize(brush_rot * unit_vn) : unit_vn;
                    }
                }
            }
            v.normal = v_normal;
            v.tangent = world_tangent;
            v.base_uv = compute_base_uv(local_pos);
            v.blend_weights = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);

            if (lm_rect) {
                const float lu = glm::dot(local_pos, glm::vec3(ti.lightmap_vecs[0])) + ti.lightmap_vecs[0].w -
                                 static_cast<float>(face.lightmap_mins_in_luxels.x);
                const float lv = glm::dot(local_pos, glm::vec3(ti.lightmap_vecs[1])) + ti.lightmap_vecs[1].w -
                                 static_cast<float>(face.lightmap_mins_in_luxels.y);
                fixup.local_luxel_coords[i] = glm::vec2(std::clamp(lu, 0.0f, max_lu), std::clamp(lv, 0.0f, max_lv));
            }
        }

        lm_fixups.push_back(std::move(fixup));

        BatchKey key{};
        key.cluster = cluster;
        key.material_index = mat_idx;
        key.pass_kind = pass_kind;
        key.is_3d_skybox = is_3d_skybox;
        key.is_displacement = false;
        key.entity_id = entity_id;
        key.unique_group = (pass_kind == RenderPassKind::Translucent) ? next_translucent_group++ : 0u;

        BatchAccumulator& acc = batch_map[key];
        for (uint32_t i = 1; i + 1u < static_cast<uint32_t>(poly_pos.size()); ++i) {
            append_triangle(acc, first_vertex, first_vertex + i, first_vertex + i + 1u, world_normal);
        }

        scene.world_face_count += 1u;
    }

    void resolve_2d_skybox() {
        const auto worldspawns = bsp.entities.find_by_class_name("worldspawn");
        if (worldspawns.empty()) return;

        auto sky_name_opt = worldspawns[0]->find_string("skyname");
        if (!sky_name_opt || sky_name_opt->empty()) return;

        scene.skybox_2d.sky_name = std::string(*sky_name_opt);
        static constexpr std::array<std::string_view, 6> k_suffixes = { "bk", "dn", "ft", "lf", "rt", "up" };

        bool any_hdr = false;
        for (size_t i = 0; i < 6; ++i) {
            const std::string base_path =
                "materials/skybox/" + scene.skybox_2d.sky_name + std::string(k_suffixes[i]) + ".vmt";
            const std::string hdr_path =
                "materials/skybox/" + scene.skybox_2d.sky_name + "_hdr" + std::string(k_suffixes[i]) + ".vmt";

            std::string chosen_vmt = base_path;
            if (bsp.using_hdr && vfs.exists(hdr_path)) {
                chosen_vmt = hdr_path;
            }

            auto vmt_res = formats::load_and_resolve_vmt(vfs, chosen_vmt);
            if (!vmt_res) {
                log::warn("Missing 2D skybox face VMT '{}'", chosen_vmt);
                continue;
            }

            std::string tex_path;
            bool is_hdr_tex = false;
            if (bsp.using_hdr && !vmt_res->hdr_compressed_texture.empty() &&
                vfs.exists(vmt_res->hdr_compressed_texture)) {
                tex_path = vmt_res->hdr_compressed_texture;
                is_hdr_tex = true;
            } else {
                tex_path = vmt_res->base_texture;
            }

            if (is_hdr_tex) any_hdr = true;
            // Skybox LDR textures are sRGB; HDR compressed/RGBA16F textures are linear.
            scene.skybox_2d.face_texture_indices[i] = get_or_load_texture(tex_path, !is_hdr_tex);
        }
        scene.skybox_2d.is_hdr = any_hdr;
    }
};

void build_collision(const formats::BspFile& bsp, const vfs::FileSystem& vfs, WorldScene& scene, ThreadPool* pool) {
    auto& out = scene.collision;
    std::vector<formats::Solid> brushes(bsp.models.size());
    formats::append_bsp_phy(bsp.phys_collide, out, brushes);
    const bool world = !brushes.empty() && brushes[0].count;
    if (world) out.bodies.push_back({ brushes[0] });
    for (const auto& batch : scene.batches) {
        if ((world && !batch.is_displacement) || batch.entity_id != k_invalid_index || batch.is_water ||
            batch.is_3d_skybox || batch.pass_kind == RenderPassKind::Translucent)
            continue;
        for (size_t i = batch.first_index; i + 2 < size_t(batch.first_index) + batch.index_count; i += 3) {
            const auto& a = scene.vertices[scene.indices[i]];
            const auto& b = scene.vertices[scene.indices[i + 1]];
            const auto& c = scene.vertices[scene.indices[i + 2]];
            const bool flip = glm::dot(glm::cross(b.position - a.position, c.position - a.position), a.normal) < 0;
            out.triangles.insert(out.triangles.end(),
                                 { a.position, flip ? c.position : b.position, flip ? b.position : c.position });
        }
    }
    std::unordered_map<std::string, formats::Solid> cache;
    if (pool != nullptr) {
        std::vector<std::string> phy_paths;
        std::unordered_set<std::string> seen_phy;
        auto queue_phy = [&](std::string_view path) {
            if (!util::ends_with_ignore_case(path, ".mdl")) return;
            std::string phy = std::string(path.substr(0, path.size() - 4)) + ".phy";
            if (seen_phy.insert(phy).second) phy_paths.push_back(std::move(phy));
        };
        for (const auto& e : bsp.entities.entities) {
            if (!e.find_string("parentname").value_or("").empty()) continue;
            if (util::starts_with_ignore_case(e.class_name(), "prop_physics")) queue_phy(e.model());
        }
        for (const auto& prop : bsp.static_props) {
            if (!prop.solid || prop.prop_type >= bsp.static_prop_dict.size()) continue;
            queue_phy(bsp.static_prop_dict[prop.prop_type]);
        }
        if (!phy_paths.empty()) {
            std::vector<std::vector<std::byte>> phy_bytes(phy_paths.size());
            vfs.read_files_batch(
                phy_paths,
                [&](size_t i, Result<vfs::ReadFileResult> res) {
                    if (res) phy_bytes[i] = std::move(res->data);
                },
                pool);
            for (size_t i = 0; i < phy_paths.size(); ++i) {
                formats::Solid solid{};
                if (!phy_bytes[i].empty()) solid = formats::append_model_phy(phy_bytes[i], out);
                cache.emplace(std::move(phy_paths[i]), solid);
            }
        }
    }
    auto model = [&](std::string_view path) {
        if (!util::ends_with_ignore_case(path, ".mdl")) return formats::Solid{};
        auto [it, added] = cache.try_emplace(std::string(path.substr(0, path.size() - 4)) + ".phy");
        if (added) {
            if (auto file = vfs.read_file(it->first)) it->second = formats::append_model_phy(file->data, out);
        }
        return it->second;
    };
    for (uint32_t i = 0; i < bsp.entities.entities.size(); ++i) {
        const auto& e = bsp.entities.entities[i];
        if (!e.find_string("parentname").value_or("").empty()) continue;
        formats::Solid solid;
        if (util::equals_ignore_case(e.class_name(), "func_physbox") && e.model().starts_with("*")) {
            const auto id = util::parse_uint32(e.model().substr(1)).value_or(0);
            if (id && id < brushes.size()) solid = brushes[id];
        } else if (util::starts_with_ignore_case(e.class_name(), "prop_physics"))
            solid = model(e.model());
        else
            continue;
        if (solid.count) out.bodies.push_back({ solid, i, e.origin(), e.angles() });
    }
    for (const auto& prop : bsp.static_props) {
        if (!prop.solid || prop.prop_type >= bsp.static_prop_dict.size()) continue;
        const auto solid = model(bsp.static_prop_dict[prop.prop_type]);
        if (solid.count) out.bodies.push_back({ solid, k_invalid_index, prop.origin, prop.angles });
    }
}

} // namespace

Result<WorldScene> build_world_scene(const formats::BspFile& bsp, const vfs::FileSystem& vfs, std::string_view map_name,
                                     const SceneBuildOptions& options) {

    WorldScene scene{};
    scene.map_name = std::string(map_name);
    scene.using_hdr = bsp.using_hdr;
    scene.initial_camera = formats::resolve_initial_camera(bsp.entities);
    scene.skybox_3d = formats::extract_sky_camera(bsp.entities);
    scene.fog_controller = formats::extract_fog_controller(bsp.entities);
    scene.cubemap_origins = formats::extract_env_cubemaps(bsp.entities);
    scene.color_corrections = formats::extract_color_corrections(bsp.entities);
    for (const auto& cc : scene.color_corrections) {
        if (cc.start_disabled || cc.filename.empty()) continue;
        if (auto norm = vfs::normalize_virtual_path(cc.filename)) {
            if (auto bytes = vfs.read_file(*norm)) {
                constexpr size_t k_source_cc_raw_bytes = 32u * 32u * 32u * 3u;
                if (bytes->data.size() == k_source_cc_raw_bytes) {
                    scene.color_correction_raw_lut.resize(k_source_cc_raw_bytes);
                    std::memcpy(scene.color_correction_raw_lut.data(), bytes->data.data(), k_source_cc_raw_bytes);
                    break;
                }
                log::warn("color_correction LUT '{}' has unexpected size {} (expected {})", *norm, bytes->data.size(),
                          k_source_cc_raw_bytes);
            }
        }
    }
    scene.entities = bsp.entities;

    // Copy BSP visibility tree data for runtime CPU PVS culling
    scene.bsp_planes = bsp.planes;
    scene.bsp_nodes = bsp.nodes;
    scene.leaf_clusters.resize(bsp.leafs.size());
    for (size_t i = 0; i < bsp.leafs.size(); ++i) {
        scene.leaf_clusters[i] = bsp.leafs[i].cluster;
    }
    scene.world_head_node = bsp.models.empty() ? 0 : bsp.models[0].head_node;
    scene.visibility = bsp.visibility;

    // Identify 3D skybox clusters (visible from sky_camera leaf)
    int32_t sky_cluster = -1;
    if (scene.skybox_3d.has_value()) {
        const int32_t sky_leaf = bsp.find_leaf_for_point(scene.skybox_3d->origin);
        if (sky_leaf >= 0 && static_cast<size_t>(sky_leaf) < bsp.leafs.size()) {
            sky_cluster = bsp.leafs[static_cast<size_t>(sky_leaf)].cluster;
        }
    }

    // Map each world face to its primary cluster (first leaf with valid cluster referencing it)
    std::vector<int32_t> face_cluster(bsp.faces.size(), -1);
    for (const auto& leaf : bsp.leafs) {
        if (leaf.cluster < 0) continue;
        const size_t start = leaf.first_leaf_face;
        const size_t end = std::min(bsp.leaf_faces.size(), start + static_cast<size_t>(leaf.num_leaf_faces));
        for (size_t lf = start; lf < end; ++lf) {
            const uint16_t face_idx = bsp.leaf_faces[lf];
            if (face_idx < face_cluster.size() && face_cluster[face_idx] < 0) {
                face_cluster[face_idx] = leaf.cluster;
            }
        }
    }

    BuilderContext ctx(bsp, vfs, options, scene);
    if (!bsp.vert_normals.empty() && !bsp.vert_normal_indices.empty()) {
        const size_t vn_limit = bsp.vert_normal_indices.size();
        ctx.face_vert_normal_offsets.resize(bsp.faces.size(), vn_limit + 1u);
        size_t vn_cursor = 0u;
        for (size_t fi = 0; fi < bsp.faces.size(); ++fi) {
            ctx.face_vert_normal_offsets[fi] = vn_cursor;
            if (bsp.faces[fi].num_edges > 0) {
                const size_t n = static_cast<size_t>(bsp.faces[fi].num_edges);
                vn_cursor =
                    (vn_cursor <= vn_limit && n <= vn_limit - vn_cursor) ? (vn_cursor + n) : (vn_limit + 1u);
            }
        }
    }
    ctx.resolve_2d_skybox();

    // 1. Emit worldspawn geometry (models[0])
    if (!bsp.models.empty()) {
        const formats::BspModel& world_model = bsp.models[0];
        const size_t first_face = static_cast<size_t>(world_model.first_face);
        const size_t end_face = first_face + static_cast<size_t>(world_model.num_faces);
        const glm::mat3 identity_rot(1.0f);

        for (size_t f_idx = first_face; f_idx < end_face && f_idx < bsp.faces.size(); ++f_idx) {
            const int32_t cluster = face_cluster[f_idx];
            const bool is_sky_3d =
                (sky_cluster >= 0 && cluster >= 0 && bsp.visibility.is_cluster_visible(sky_cluster, cluster));
            ctx.emit_face(f_idx, bsp.faces[f_idx], cluster, is_sky_3d, glm::vec3(0.0f), identity_rot, false);
        }
    }

    // 2. Emit brush entities in LOCAL entity space (M6: moved dynamically by SimWorld transforms)
    const auto brush_entities = formats::collect_renderable_brush_entities(bsp.entities);
    for (const auto& be : brush_entities) {
        if (be.model_index == 0 || be.model_index >= bsp.models.size()) {
            continue;
        }
        const bool initially_hidden = be.start_disabled || be.render_mode == 10 || be.render_amt <= 0;
        if (initially_hidden) {
            scene.skipped_disabled_brush_count += 1u;
        }

        const formats::BspModel& model = bsp.models[be.model_index];
        const math::BasisVectors basis = math::qangle_to_basis(be.angles);
        const glm::mat3 rot(basis.forward, basis.left, basis.up);
        const glm::vec3 local_center = 0.5f * (model.mins + model.maxs);
        const glm::vec3 world_center = rot * local_center + be.origin;

        const ClusterVisibility vis = resolve_cluster_and_sky3d(bsp, sky_cluster, world_center);

        DynamicEntityMeta meta{};
        meta.entity_id = be.entity_index;
        meta.initial_origin = be.origin;
        meta.initial_angles = be.angles;
        meta.local_mins = model.mins;
        meta.local_maxs = model.maxs;
        meta.initial_visible = !initially_hidden;
        meta.is_3d_skybox = vis.is_3d_skybox;
        meta.cluster = vis.cluster;
        scene.dynamic_entities.push_back(meta);

        // Emit in local space (has_brush_transform=false) with entity_id so runtime multiplies by model matrix.
        const glm::mat3 identity_rot(1.0f);
        const size_t first_face = static_cast<size_t>(model.first_face);
        const size_t end_face = first_face + static_cast<size_t>(model.num_faces);
        for (size_t f_idx = first_face; f_idx < end_face && f_idx < bsp.faces.size(); ++f_idx) {
            ctx.emit_face(f_idx, bsp.faces[f_idx], vis.cluster, vis.is_3d_skybox, glm::vec3(0.0f), identity_rot, false,
                          be.entity_index);
        }
        if (!initially_hidden) {
            scene.dynamic_brush_entity_count += 1u;
        }
    }

    // 3. Finalize lightmap atlas and normalize all deferred lightmap UVs using final atlas dimensions
    scene.lightmap_atlas = ctx.lm_packer.finalize_and_release_pixels();
    const float inv_atlas_w = 1.0f / static_cast<float>(scene.lightmap_atlas.width);
    const float inv_atlas_h = 1.0f / static_cast<float>(scene.lightmap_atlas.height);

    for (const auto& fix : ctx.lm_fixups) {
        const std::optional<LightmapRect> final_rect =
            fix.lm_entry_index.has_value() ? std::optional<LightmapRect>(ctx.lm_packer.final_rect(*fix.lm_entry_index))
                                           : std::nullopt;
        for (uint32_t i = 0; i < fix.vertex_count; ++i) {
            WorldVertex& v = scene.vertices[fix.first_vertex + i];
            if (final_rect.has_value()) {
                const glm::vec2& luxel = fix.local_luxel_coords[i];
                v.lightmap_uv = glm::vec2((static_cast<float>(final_rect->x) + luxel.x + 0.5f) * inv_atlas_w,
                                          (static_cast<float>(final_rect->y) + luxel.y + 0.5f) * inv_atlas_h);
                v.bump_lm_stride_u = fix.is_bumped ? (static_cast<float>(final_rect->w + 2u) * inv_atlas_w) : 0.0f;
            } else {
                v.lightmap_uv = glm::vec2(scene.lightmap_atlas.default_u, scene.lightmap_atlas.default_v);
                v.bump_lm_stride_u = 0.0f;
            }
        }
    }

    // 4. Flatten accumulated batches into contiguous index buffer + DrawBatch array
    scene.batches.reserve(ctx.batch_map.size());
    for (auto& [key, acc] : ctx.batch_map) {
        if (acc.indices.empty()) continue;

        DrawBatch batch{};
        batch.first_index = static_cast<uint32_t>(scene.indices.size());
        batch.index_count = static_cast<uint32_t>(acc.indices.size());
        batch.material_index = key.material_index;
        batch.pass_kind = key.pass_kind;
        batch.cluster = key.cluster;
        batch.is_3d_skybox = key.is_3d_skybox;
        batch.is_displacement = key.is_displacement;
        batch.is_water = (key.material_index < scene.materials.size() &&
                          scene.materials[key.material_index].shader == formats::ShaderKind::Water);
        if (batch.is_water) {
            scene.has_water = true;
            scene.water_batch_count += 1u;
            const auto& w_mat = scene.materials[key.material_index];
            if (w_mat.is_water_above && acc.indices.size() >= 3u) {
                double sum_area = 0.0;
                double weighted_z = 0.0;
                double weighted_nz = 0.0;
                float min_z = std::numeric_limits<float>::max();
                float max_z = std::numeric_limits<float>::lowest();
                for (size_t t = 0; t + 2u < acc.indices.size(); t += 3u) {
                    const glm::vec3& p0 = scene.vertices[acc.indices[t + 0u]].position;
                    const glm::vec3& p1 = scene.vertices[acc.indices[t + 1u]].position;
                    const glm::vec3& p2 = scene.vertices[acc.indices[t + 2u]].position;
                    min_z = std::min({ min_z, p0.z, p1.z, p2.z });
                    max_z = std::max({ max_z, p0.z, p1.z, p2.z });
                    const glm::vec3 cross_v = glm::cross(p1 - p0, p2 - p0);
                    const double area2 = static_cast<double>(glm::length(cross_v));
                    if (area2 > 1e-4) {
                        const double area = 0.5 * area2;
                        sum_area += area;
                        weighted_z += area * ((p0.z + p1.z + p2.z) / 3.0);
                        weighted_nz += area * (static_cast<double>(cross_v.z) / area2);
                    }
                }
                // Reject merged multi-height water batches (max_z - min_z >= 4.0) so averaged Z doesn't miss both pools.
                if (sum_area > 1.0 && (weighted_nz / sum_area) > 0.9 && (max_z - min_z) < 4.0f) {
                    batch.is_horizontal_water = true;
                    batch.water_plane_z = static_cast<float>(weighted_z / sum_area);
                    batch.water_approx_area = static_cast<float>(sum_area);
                }
            }
        }
        if (key.material_index < scene.materials.size()) {
            const auto& mat = scene.materials[key.material_index];
            if (mat.shader == formats::ShaderKind::Refract) {
                scene.has_refract = true;
            }
            if (mat.env_map_cubemap_idx != k_invalid_index) {
                batch.env_map_cubemap_idx = mat.env_map_cubemap_idx;
            } else if (batch.is_water || mat.wants_nearest_cubemap) {
                const glm::vec3 center = 0.5f * (acc.bounds_min + acc.bounds_max);
                ctx.find_nearest_two_cubemaps(center, batch.env_map_cubemap_idx, batch.env_map_cubemap_idx2,
                                              batch.env_map_blend);
            }
        }
        batch.entity_id = key.entity_id;
        batch.bounds_min = acc.bounds_min;
        batch.bounds_max = acc.bounds_max;
        batch.sort_center = (acc.vertex_ref_count > 0) ? (acc.centroid_accum / static_cast<float>(acc.vertex_ref_count))
                                                       : (0.5f * (acc.bounds_min + acc.bounds_max));

        scene.indices.insert(scene.indices.end(), acc.indices.begin(), acc.indices.end());
        scene.batches.push_back(batch);
    }

    // Extract strongest directional skylight as optional sun specular lobe for water (Phase 3),
    // and populate WorldScene::static_lights (from BspWorldLight, baked) and dynamic_lights (from entities).
    {
        float best_lum = 0.0f;
        for (const auto& wl : bsp.world_lights) {
            if (wl.type == formats::WorldLightType::SkyAmbient) continue;
            if (wl.style != 0) continue; // Switchable/animated lights come from extract_map_lights -> dynamic_lights
            const float lum = 0.2126f * wl.intensity.r + 0.7152f * wl.intensity.g + 0.0722f * wl.intensity.b;
            if (lum <= 1e-4f) continue;

            if (wl.type == formats::WorldLightType::Skylight) {
                const glm::vec3 to_sun = -wl.normal;
                const float len = glm::length(to_sun);
                if (len < 1e-4f) continue;
                const glm::vec3 dir_to_sun = to_sun / len;
                if (lum > best_lum) {
                    best_lum = lum;
                    SunLightInfo sun{};
                    sun.dir_to_sun = dir_to_sun;
                    sun.linear_color = wl.intensity / lum;
                    sun.intensity = std::clamp(lum, 0.0f, 8.0f);
                    scene.sun_light = sun;
                }
                SceneLight sl{};
                sl.kind = ecs::LightKind::Directional;
                sl.dir = dir_to_sun;
                sl.linear_color = wl.intensity;
                sl.intensity = 1.0f;
                sl.radius = 0.0f;
                sl.style_index = wl.style;
                sl.flags = ecs::k_light_flag_enabled | ecs::k_light_flag_baked_in_lightmap;
                scene.static_lights.push_back(std::move(sl));
                continue;
            }

            // Point / Spotlight / Surface baked WorldLights for prop clustered forward evaluation.
            SceneLight sl{};
            sl.origin = wl.origin;
            sl.linear_color = wl.intensity;
            sl.intensity = 1.0f;
            sl.constant_attn = std::max(0.0f, wl.constant_attn);
            sl.linear_attn = std::max(0.0f, wl.linear_attn);
            sl.quadratic_attn = std::max(0.0f, wl.quadratic_attn);
            if (sl.constant_attn <= 1e-6f && sl.linear_attn <= 1e-6f && sl.quadratic_attn <= 1e-6f) {
                sl.quadratic_attn = 1.0f;
            }
            if (wl.radius > 1.0f && std::isfinite(wl.radius)) {
                sl.radius = std::clamp(wl.radius, 64.0f, 4096.0f);
            } else {
                const float target_denom = std::max(lum / 0.01f, 1.0f);
                if (sl.quadratic_attn > 1e-6f) {
                    const float disc =
                        sl.linear_attn * sl.linear_attn - 4.0f * sl.quadratic_attn * (sl.constant_attn - target_denom);
                    sl.radius = (disc > 0.0f)
                                    ? std::clamp((-sl.linear_attn + std::sqrt(disc)) / (2.0f * sl.quadratic_attn),
                                                 64.0f, 4096.0f)
                                    : 512.0f;
                } else if (sl.linear_attn > 1e-6f) {
                    sl.radius = std::clamp((target_denom - sl.constant_attn) / sl.linear_attn, 64.0f, 4096.0f);
                } else {
                    sl.radius = 512.0f;
                }
            }
            if (wl.type == formats::WorldLightType::Spotlight) {
                const float n_len = glm::length(wl.normal);
                if (n_len > 1e-4f) {
                    sl.kind = ecs::LightKind::Spot;
                    sl.dir = wl.normal / n_len;
                    sl.stop_dot = wl.stop_dot;
                    sl.stop_dot2 = std::min(wl.stop_dot2, wl.stop_dot - 1e-4f);
                    sl.spot_exponent = std::max(0.0f, wl.exponent);
                }
            }
            sl.style_index = wl.style;
            sl.flags = ecs::k_light_flag_enabled | ecs::k_light_flag_baked_in_lightmap;
            scene.static_lights.push_back(std::move(sl));
        }

        // Only emit non-baked HL2 light entities into dynamic_lights so baked static lights
        // already in WorldLights are never double-counted on props or world geometry.
        for (const auto& ml : formats::extract_map_lights(bsp.entities)) {
            if (ml.baked_in_lightmap) continue;
            SceneLight dl{};
            dl.entity_id = ml.entity_index;
            dl.kind = static_cast<ecs::LightKind>(ml.kind);
            dl.origin = ml.origin;
            dl.dir = ml.dir;
            dl.linear_color = ml.linear_color;
            dl.intensity = ml.intensity;
            dl.radius = ml.radius;
            dl.constant_attn = ml.constant_attn;
            dl.linear_attn = ml.linear_attn;
            dl.quadratic_attn = ml.quadratic_attn;
            dl.stop_dot = ml.stop_dot;
            dl.stop_dot2 = ml.stop_dot2;
            dl.spot_exponent = ml.spot_exponent;
            dl.style_index = ml.style_index;
            dl.custom_pattern = ml.custom_pattern;
            dl.starts_on = ml.starts_on;
            dl.flags = (ml.starts_on ? ecs::k_light_flag_enabled : 0u) | ecs::k_light_flag_dynamic;
            if (util::equals_ignore_case(ml.class_name, "newLight_Spot")) {
                dl.flags |= ecs::spot_falloff_flags(ml.spot_exponent);
            }
            scene.dynamic_lights.push_back(std::move(dl));
        }

        // A cascade light overrides the baked sun. A standalone newLight_Dir fills a missing sun.
        {
            auto parse_rgb_opt_scale = [](std::string_view text, glm::vec3& out_lin, float& out_scale) -> bool {
                float vals[4] = { 255.0f, 255.0f, 255.0f, 255.0f };
                size_t p = 0;
                int count = 0;
                for (int k = 0; k < 4; ++k) {
                    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == ','))
                        ++p;
                    if (p >= text.size()) break;
                    size_t end = p;
                    while (end < text.size() && text[end] != ' ' && text[end] != '\t' && text[end] != ',')
                        ++end;
                    if (auto parsed = util::parse_float(text.substr(p, end - p))) {
                        vals[k] = *parsed;
                        ++count;
                    }
                    p = end;
                }
                if (count < 3) return false;
                out_lin = math::srgb_to_linear(
                    glm::clamp(glm::vec3(vals[0], vals[1], vals[2]) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)));
                out_scale = (count >= 4 && std::isfinite(vals[3]) && vals[3] > 0.0f)
                                ? ((vals[3] > 1.0f) ? (vals[3] / 255.0f) : vals[3])
                                : 1.0f;
                return true;
            };

            std::optional<SunLightInfo> cascade_sun;
            std::optional<SunLightInfo> dir_sun;
            for (const formats::Entity& ent : bsp.entities.entities) {
                const std::string_view cls = ent.class_name();
                if (!cascade_sun && util::equals_ignore_case(cls, "env_cascade_light")) {
                    if (ent.find_int("StartDisabled").value_or(0) != 0) continue;
                    const glm::vec3 fwd = math::qangle_to_basis(ent.angles()).forward;
                    const float len = glm::length(fwd);
                    if (len <= 1e-4f) continue;
                    SunLightInfo sun{};
                    sun.dir_to_sun = -fwd / len;
                    glm::vec3 col(1.0f);
                    float scale = 1.0f;
                    if (auto c = ent.find_string("color")) {
                        parse_rgb_opt_scale(*c, col, scale);
                    }
                    const float lum = 0.2126f * col.r + 0.7152f * col.g + 0.0722f * col.b;
                    sun.linear_color = (lum > 1e-4f) ? (col / lum) : glm::vec3(1.0f);
                    sun.intensity = std::clamp(std::max(lum, 0.25f) * scale, 0.05f, 8.0f);
                    cascade_sun = sun;
                } else if (!dir_sun && util::equals_ignore_case(cls, "newLight_Dir")) {
                    if (ent.find_int("Enabled").value_or(1) == 0 || ent.find_int("StartDisabled").value_or(0) != 0) {
                        continue;
                    }
                    const glm::vec3 fwd = math::qangle_to_basis(ent.angles()).forward;
                    const float len = glm::length(fwd);
                    if (len <= 1e-4f) continue;
                    SunLightInfo sun{};
                    sun.dir_to_sun = -fwd / len;
                    glm::vec3 col(1.0f);
                    float scale = 1.0f;
                    if (auto c = ent.find_string("LightColor")) {
                        parse_rgb_opt_scale(*c, col, scale);
                    } else if (auto c2 = ent.find_string("ColorRays")) {
                        parse_rgb_opt_scale(*c2, col, scale);
                    } else if (auto c3 = ent.find_string("ColorOuter")) {
                        parse_rgb_opt_scale(*c3, col, scale);
                    } else if (auto c4 = ent.find_string("ColorInner")) {
                        parse_rgb_opt_scale(*c4, col, scale);
                    }
                    const float weight = std::max(0.0f, ent.find_float("Weight").value_or(1.0f));
                    const float exposure = std::max(0.0f, ent.find_float("Exposure").value_or(1.0f));
                    const float lum = 0.2126f * col.r + 0.7152f * col.g + 0.0722f * col.b;
                    sun.linear_color = (lum > 1e-4f) ? (col / lum) : glm::vec3(1.0f);
                    sun.intensity = std::clamp(std::max(lum, 0.25f) * scale * weight * exposure, 0.05f, 8.0f);
                    dir_sun = sun;
                }
            }
            if (cascade_sun || (!scene.sun_light && dir_sun)) {
                scene.sun_light = cascade_sun ? cascade_sun : dir_sun;
                const auto& sun = *scene.sun_light;
                // Keep clustered shading and shadow cascades aligned without counting the baked sun twice.
                std::erase_if(scene.static_lights,
                              [](const SceneLight& light) { return light.kind == ecs::LightKind::Directional; });
                SceneLight light{};
                light.kind = ecs::LightKind::Directional;
                light.dir = sun.dir_to_sun;
                light.linear_color = sun.linear_color;
                light.intensity = sun.intensity;
                light.radius = 0.0f;
                light.flags = ecs::k_light_flag_enabled | ecs::k_light_flag_baked_in_lightmap;
                scene.static_lights.push_back(std::move(light));
            }
        }
    }

    // 4b. Extract env_projectedtexture spotlights (clustered forward + bindless cookie)
    for (const auto& pt_info : formats::extract_projected_textures(bsp.entities)) {
        ProjectedTextureScene pt{};
        pt.info = pt_info;
        if (!pt_info.texture_name.empty()) {
            const std::string vtf_path = formats::normalize_texture_vtf_path(pt_info.texture_name);
            if (!vtf_path.empty()) {
                pt.cookie_texture_idx = ctx.get_or_load_texture(vtf_path, true);
            }
        }
        scene.projected_textures.push_back(std::move(pt));
    }

    // 5. Build M5 static props (sprp v6, .mdl/.vvd/.dx90.vtx, Ambient Cubes + .vhv; lights via clustered forward)
    if (!bsp.static_props.empty() && !bsp.static_prop_dict.empty()) {
        uint32_t total_missing_vhv_props = 0;
        uint32_t total_missing_vhv_verts = 0;
        std::vector<std::optional<formats::ParsedStaticModel>> model_cache(bsp.static_prop_dict.size());
        std::vector<bool> model_tried(bsp.static_prop_dict.size(), false);
        std::vector<std::optional<formats::VhvFile>> preloaded_vhv;
        bool has_preloaded_vhv = false;

        if (ctx.pool != nullptr) {
            std::vector<uint16_t> unique_prop_types;
            unique_prop_types.reserve(bsp.static_prop_dict.size());
            std::vector<uint8_t> type_queued(bsp.static_prop_dict.size(), 0u);
            for (const formats::BspStaticProp& sp : bsp.static_props) {
                if (sp.prop_type < type_queued.size() && type_queued[sp.prop_type] == 0u) {
                    type_queued[sp.prop_type] = 1u;
                    unique_prop_types.push_back(sp.prop_type);
                }
            }

            if (!unique_prop_types.empty()) {
                const size_t prop_n = unique_prop_types.size();
                struct RawStaticModelFiles {
                    std::string base;
                    std::string mdl_path;
                    std::vector<std::byte> mdl;
                    std::vector<std::byte> vvd;
                    std::vector<std::byte> vtx;
                    std::string mdl_err;
                    std::string vvd_err;
                    std::atomic<uint32_t> remaining{ 3u };
                };
                std::vector<RawStaticModelFiles> raw_models(prop_n);
                std::vector<std::string> model_errors(prop_n);
                std::vector<std::string> batch_paths;
                batch_paths.reserve(prop_n * 3u);
                for (size_t i = 0; i < prop_n; ++i) {
                    std::string base = bsp.static_prop_dict[unique_prop_types[i]];
                    util::normalize_slashes_in_place(base);
                    if (util::ends_with_ignore_case(base, ".mdl")) {
                        base.resize(base.size() - 4u);
                    }
                    raw_models[i].base = base;
                    raw_models[i].mdl_path = base + ".mdl";
                    batch_paths.push_back(raw_models[i].mdl_path);
                    batch_paths.push_back(base + ".vvd");
                    batch_paths.push_back(base + ".dx90.vtx");
                }

                vfs.read_files_batch(
                    batch_paths,
                    [&](size_t flat_idx, Result<vfs::ReadFileResult> res) {
                        const size_t mi = flat_idx / 3u;
                        const size_t kind = flat_idx % 3u;
                        auto& rm = raw_models[mi];
                        if (res) {
                            if (kind == 0u) {
                                rm.mdl = std::move(res->data);
                            } else if (kind == 1u) {
                                rm.vvd = std::move(res->data);
                            } else {
                                rm.vtx = std::move(res->data);
                            }
                        } else if (kind == 0u) {
                            rm.mdl_err = res.error().message;
                        } else if (kind == 1u) {
                            rm.vvd_err = res.error().message;
                        }

                        if (rm.remaining.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                            const uint16_t pt = unique_prop_types[mi];
                            if (rm.mdl.empty() || rm.vvd.empty()) {
                                model_errors[mi] =
                                    !rm.mdl_err.empty()
                                        ? std::move(rm.mdl_err)
                                        : (!rm.vvd_err.empty() ? std::move(rm.vvd_err) : std::string("Missing .mdl or .vvd"));
                            } else {
                                if (rm.vtx.empty()) {
                                    auto fallback_vtx = vfs.read_file(rm.base + ".vtx");
                                    if (!fallback_vtx) {
                                        model_errors[mi] = fallback_vtx.error().message;
                                    } else {
                                        rm.vtx = std::move(fallback_vtx->data);
                                    }
                                }
                                if (!rm.vtx.empty()) {
                                    auto loaded = formats::parse_static_model(rm.mdl_path, rm.mdl, rm.vvd, rm.vtx);
                                    if (loaded) {
                                        model_cache[pt] = std::move(*loaded);
                                    } else {
                                        model_errors[mi] = loaded.error().message;
                                    }
                                }
                            }
                            std::vector<std::byte>().swap(rm.mdl);
                            std::vector<std::byte>().swap(rm.vvd);
                            std::vector<std::byte>().swap(rm.vtx);
                        }
                    },
                    ctx.pool);

                for (size_t i = 0; i < prop_n; ++i) {
                    const uint16_t pt = unique_prop_types[i];
                    model_tried[pt] = true;
                    if (!model_cache[pt].has_value() && !model_errors[i].empty()) {
                        log::warn("Failed to load static prop model '{}': {}", bsp.static_prop_dict[pt],
                                  model_errors[i]);
                    }
                }
            }

            std::vector<uint32_t> vhv_prop_indices;
            for (uint32_t prop_idx = 0; prop_idx < static_cast<uint32_t>(bsp.static_props.size()); ++prop_idx) {
                const formats::BspStaticProp& sp = bsp.static_props[prop_idx];
                if ((sp.flags & formats::k_static_prop_flag_no_per_vertex_lighting) != 0u) continue;
                if (sp.prop_type >= model_cache.size() || !model_cache[sp.prop_type].has_value() ||
                    model_cache[sp.prop_type]->meshes.empty()) {
                    continue;
                }
                vhv_prop_indices.push_back(prop_idx);
            }
            if (!vhv_prop_indices.empty()) {
                preloaded_vhv.resize(bsp.static_props.size());
                has_preloaded_vhv = true;
                ctx.pool->parallel_for(static_cast<uint32_t>(vhv_prop_indices.size()), 4u, JobPriority::Background,
                                       [&](uint32_t begin, uint32_t end) {
                                           for (uint32_t i = begin; i < end; ++i) {
                                               const uint32_t prop_idx = vhv_prop_indices[i];
                                               const formats::BspStaticProp& sp = bsp.static_props[prop_idx];
                                               const std::string vhv_name = (bsp.using_hdr ? "sp_hdr_" : "sp_") +
                                                                            std::to_string(sp.sprp_index) + ".vhv";
                                               if (auto vhv_bytes = vfs.read_file(vhv_name)) {
                                                   auto parsed_vhv = formats::parse_vhv(vhv_bytes->data);
                                                   if (parsed_vhv) {
                                                       preloaded_vhv[prop_idx] = std::move(*parsed_vhv);
                                                   }
                                               }
                                           }
                                       });
            }
        }

        auto get_model = [&](uint16_t prop_type) -> const formats::ParsedStaticModel* {
            if (prop_type >= model_cache.size()) return nullptr;
            if (!model_tried[prop_type]) {
                model_tried[prop_type] = true;
                auto loaded = formats::load_static_model_from_vfs(vfs, bsp.static_prop_dict[prop_type]);
                if (loaded) {
                    model_cache[prop_type] = std::move(*loaded);
                } else {
                    log::warn("Failed to load static prop model '{}': {}", bsp.static_prop_dict[prop_type],
                              loaded.error().message);
                }
            }
            return model_cache[prop_type].has_value() ? &(*model_cache[prop_type]) : nullptr;
        };

        struct StaticPropMeshEmitJob {
            const formats::ModelMesh* mesh = nullptr;
            const formats::VhvFile* vhv = nullptr;
            glm::mat3 rot{ 1.0f };
            glm::vec3 origin{ 0.0f };
            uint32_t v_base = 0;
            uint32_t i_base = 0;
            uint32_t batch_idx = 0;
            uint32_t prop_idx = 0;
        };
        if (!has_preloaded_vhv) {
            preloaded_vhv.resize(bsp.static_props.size());
        }
        std::vector<StaticPropMeshEmitJob> static_emit_jobs;
        static_emit_jobs.reserve(bsp.static_props.size() * 2u);
        uint32_t next_prop_vert = static_cast<uint32_t>(scene.prop_vertices.size());
        uint32_t next_prop_idx = static_cast<uint32_t>(scene.prop_indices.size());

        for (size_t prop_idx = 0; prop_idx < bsp.static_props.size(); ++prop_idx) {
            const formats::BspStaticProp& sp = bsp.static_props[prop_idx];

            const formats::ParsedStaticModel* model = get_model(sp.prop_type);
            if (!model || model->meshes.empty()) continue;

            // Optional per-vertex lighting (.vhv) for background06 / background07 (uses original 'sprp' index)
            const formats::VhvFile* vhv_ptr = nullptr;
            if ((sp.flags & formats::k_static_prop_flag_no_per_vertex_lighting) == 0u) {
                if (has_preloaded_vhv) {
                    if (preloaded_vhv[prop_idx].has_value() && preloaded_vhv[prop_idx]->checksum == model->checksum) {
                        vhv_ptr = &(*preloaded_vhv[prop_idx]);
                        scene.static_prop_vhv_count += 1u;
                    }
                } else {
                    const std::string vhv_name =
                        (bsp.using_hdr ? "sp_hdr_" : "sp_") + std::to_string(sp.sprp_index) + ".vhv";
                    if (auto vhv_bytes = vfs.read_file(vhv_name)) {
                        auto parsed_vhv = formats::parse_vhv(vhv_bytes->data);
                        if (parsed_vhv && parsed_vhv->checksum == model->checksum) {
                            preloaded_vhv[prop_idx] = std::move(*parsed_vhv);
                            vhv_ptr = &(*preloaded_vhv[prop_idx]);
                            scene.static_prop_vhv_count += 1u;
                        }
                    }
                }
            }

            const math::BasisVectors basis = math::qangle_to_basis(sp.angles);
            const glm::mat3 rot(basis.forward, basis.left, basis.up);

            const glm::vec3 lighting_pos = sp.has_lighting_origin ? sp.lighting_origin : sp.origin;
            const ClusterVisibility vis = resolve_cluster_and_sky3d(bsp, sky_cluster, lighting_pos);

            const std::array<glm::vec3, 6> ambient_cube = bsp.sample_ambient_cube(lighting_pos);

            for (const auto& mesh : model->meshes) {
                if (mesh.sub_model_index != 0u) continue; // Static props always use sub-model 0
                if (mesh.vertices.empty() || mesh.indices.empty()) continue;

                const int32_t tex_idx = model->resolve_texture_index(sp.skin, mesh.skin_ref_index);
                const std::string vmt_path = formats::resolve_model_material_vmt_path(vfs, *model, tex_idx);
                bool skip_mat = false;
                const uint32_t mat_idx = ctx.get_or_load_material(vmt_path, 0u, skip_mat);
                if (skip_mat || mat_idx == k_invalid_index) continue;

                const uint32_t v_base = next_prop_vert;
                const uint32_t i_base = next_prop_idx;
                next_prop_vert += static_cast<uint32_t>(mesh.vertices.size());
                next_prop_idx += static_cast<uint32_t>(mesh.indices.size());

                PropBatch pb{};
                pb.first_index = i_base;
                pb.index_count = static_cast<uint32_t>(mesh.indices.size());
                pb.material_index = mat_idx;
                pb.pass_kind = scene.materials[mat_idx].pass_kind;
                pb.cluster = vis.cluster;
                pb.is_3d_skybox = vis.is_3d_skybox;
                pb.use_vhv = (vhv_ptr != nullptr);
                {
                    const auto& pmat = scene.materials[mat_idx];
                    if (pmat.shader == formats::ShaderKind::Refract) {
                        scene.has_refract = true;
                    }
                    if (pmat.env_map_cubemap_idx != k_invalid_index) {
                        pb.env_map_cubemap_idx = pmat.env_map_cubemap_idx;
                    } else if (pmat.wants_nearest_cubemap || pmat.shader == formats::ShaderKind::Eyes ||
                               pmat.shader == formats::ShaderKind::EyeRefract) {
                        ctx.find_nearest_two_cubemaps(lighting_pos, pb.env_map_cubemap_idx, pb.env_map_cubemap_idx2,
                                                      pb.env_map_blend);
                    }
                }
                pb.ambient_cube = ambient_cube;
                apply_eyeball_or_mouth_meta(pb, scene.materials[mat_idx], *model, mesh);
                const uint32_t batch_idx = static_cast<uint32_t>(scene.prop_batches.size());
                scene.prop_batches.push_back(pb);

                static_emit_jobs.push_back(StaticPropMeshEmitJob{ &mesh, vhv_ptr, rot, sp.origin, v_base, i_base,
                                                                  batch_idx, static_cast<uint32_t>(prop_idx) });
            }
            scene.static_prop_count += 1u;
        }

        if (!static_emit_jobs.empty()) {
            scene.prop_vertices.resize(next_prop_vert);
            scene.prop_indices.resize(next_prop_idx);
            std::vector<uint32_t> job_missing_vhv(static_emit_jobs.size(), 0u);

            auto run_static_jobs = [&](uint32_t begin, uint32_t end) {
                for (uint32_t j = begin; j < end; ++j) {
                    const StaticPropMeshEmitJob& job = static_emit_jobs[j];
                    const auto& mesh = *job.mesh;
                    const formats::VhvFile* vhv = job.vhv;
                    PropVertex* dst_verts = scene.prop_vertices.data() + job.v_base;
                    uint32_t* dst_indices = scene.prop_indices.data() + job.i_base;

                    glm::vec3 b_min(std::numeric_limits<float>::max());
                    glm::vec3 b_max(std::numeric_limits<float>::lowest());
                    uint32_t missing_vhv = 0u;

                    const size_t nv = mesh.vertices.size();
                    for (size_t vi = 0; vi < nv; ++vi) {
                        const auto& mv = mesh.vertices[vi];
                        PropVertex pv{};
                        pv.position = job.rot * mv.position + job.origin;
                        pv.normal = glm::normalize(job.rot * mv.normal);
                        if (!std::isfinite(pv.normal.x)) pv.normal = glm::vec3(0.0f, 0.0f, 1.0f);
                        pv.uv = mv.uv;
                        pv.vertex_color = glm::vec3(1.0f);

                        if (vhv != nullptr) {
                            if (mv.vhv_mesh_index < vhv->mesh_colors.size() &&
                                mv.vhv_vertex_index < vhv->mesh_colors[mv.vhv_mesh_index].size()) {
                                pv.vertex_color = vhv->mesh_colors[mv.vhv_mesh_index][mv.vhv_vertex_index];
                            } else {
                                missing_vhv += 1u;
                            }
                        }

                        b_min = glm::min(b_min, pv.position);
                        b_max = glm::max(b_max, pv.position);
                        dst_verts[vi] = pv;
                    }

                    const size_t ni = mesh.indices.size();
                    for (size_t ii = 0; ii < ni; ++ii) {
                        dst_indices[ii] = job.v_base + mesh.indices[ii];
                    }

                    PropBatch& pb = scene.prop_batches[job.batch_idx];
                    pb.bounds_min = b_min;
                    pb.bounds_max = b_max;
                    pb.sort_center = 0.5f * (b_min + b_max);
                    job_missing_vhv[j] = missing_vhv;
                }
            };

            if (ctx.pool != nullptr && static_emit_jobs.size() >= 8u) {
                ctx.pool->parallel_for(static_cast<uint32_t>(static_emit_jobs.size()), 4u, JobPriority::Background,
                                       [&](uint32_t begin, uint32_t end) { run_static_jobs(begin, end); });
            } else {
                run_static_jobs(0u, static_cast<uint32_t>(static_emit_jobs.size()));
            }

            std::vector<uint32_t> missing_per_prop(bsp.static_props.size(), 0u);
            for (size_t j = 0; j < static_emit_jobs.size(); ++j) {
                if (job_missing_vhv[j] > 0u) {
                    missing_per_prop[static_emit_jobs[j].prop_idx] += job_missing_vhv[j];
                }
            }
            for (size_t prop_idx = 0; prop_idx < bsp.static_props.size(); ++prop_idx) {
                if (missing_per_prop[prop_idx] > 0u) {
                    total_missing_vhv_props += 1u;
                    total_missing_vhv_verts += missing_per_prop[prop_idx];
                    const formats::BspStaticProp& sp = bsp.static_props[prop_idx];
                    log::debug("Static prop {} ('{}') had {} vertices missing from .vhv; defaulted to white",
                               sp.sprp_index, bsp.static_prop_dict[sp.prop_type], missing_per_prop[prop_idx]);
                }
            }
        }
        if (total_missing_vhv_props > 0u) {
            log::warn("Static props: {} props ({} vertices) missing from .vhv; defaulted to white",
                      total_missing_vhv_props, total_missing_vhv_verts);
        }
    }

    // 6. Build M6/M9/M10 prop_dynamic / prop_dynamic_override & HL2 NPC entities
    // (skeletal animation + bodygroups + parenting + template NPCs)
    {
        std::unordered_map<std::string, std::optional<formats::ParsedStaticModel>> dyn_model_cache;
        std::unordered_map<std::string, uint32_t> dyn_skeleton_cache;
        formats::SkeletonIncludeCache dyn_include_cache;

        // Collect all NPC template targetnames referenced by npc_template_maker entities.
        std::unordered_set<std::string> npc_template_names;
        for (const formats::Entity& ent : bsp.entities.entities) {
            if (util::equals_ignore_case(ent.class_name(), "npc_template_maker")) {
                if (auto tn = ent.find_string("TemplateName"); tn && !tn->empty()) {
                    npc_template_names.insert(util::to_lower_ascii(*tn));
                }
            }
        }

        auto default_npc_model = [&](std::string_view cls, int32_t spawn_flags) -> std::string_view {
            if (util::equals_ignore_case(cls, "npc_citizen")) return "models/humans/group01/male_01.mdl";
            if (util::equals_ignore_case(cls, "npc_metropolice")) return "models/police.mdl";
            if (util::equals_ignore_case(cls, "npc_combine_s")) return "models/combine_soldier.mdl";
            if (util::equals_ignore_case(cls, "npc_cscanner")) return "models/combine_scanner.mdl";
            if (util::equals_ignore_case(cls, "npc_crow")) return "models/crow.mdl";
            if (util::equals_ignore_case(cls, "npc_pigeon")) return "models/pigeon.mdl";
            if (util::equals_ignore_case(cls, "npc_seagull")) return "models/seagull.mdl";
            if (util::equals_ignore_case(cls, "npc_stalker")) return "models/stalker.mdl";
            if (util::equals_ignore_case(cls, "npc_combine_camera")) return "models/combine_camera/combine_camera.mdl";
            if (util::equals_ignore_case(cls, "npc_gman")) return "models/gman.mdl";
            if (util::equals_ignore_case(cls, "npc_alyx")) return "models/alyx.mdl";
            if (util::equals_ignore_case(cls, "npc_breen")) return "models/breen.mdl";
            if (util::equals_ignore_case(cls, "npc_barney")) return "models/barney.mdl";
            if (util::equals_ignore_case(cls, "npc_kleiner")) return "models/kleiner.mdl";
            if (util::equals_ignore_case(cls, "npc_eli")) return "models/eli.mdl";
            if (util::equals_ignore_case(cls, "npc_monk")) return "models/monk.mdl";
            if (util::equals_ignore_case(cls, "npc_mossman")) return "models/mossman.mdl";
            if (util::equals_ignore_case(cls, "npc_vortigaunt")) return "models/vortigaunt.mdl";
            if (util::equals_ignore_case(cls, "npc_manhack")) return "models/manhack.mdl";
            if (util::equals_ignore_case(cls, "npc_strider")) return "models/combine_strider.mdl";
            if (util::equals_ignore_case(cls, "npc_helicopter")) return "models/combine_helicopter.mdl";
            if (util::equals_ignore_case(cls, "npc_combinegunship")) return "models/gunship.mdl";
            if (util::equals_ignore_case(cls, "npc_turret_floor")) return "models/combine_turrets/floor_turret.mdl";
            if (util::equals_ignore_case(cls, "npc_antlion_grub")) return "models/antlion_grub.mdl";
            if (util::equals_ignore_case(cls, "npc_antlion")) {
                // SF_ANTLION_WORKER = (1 << 18) = 262144 in EP2
                if ((spawn_flags & 262144) != 0 && vfs.exists("models/antlion_worker.mdl")) {
                    return "models/antlion_worker.mdl";
                }
                return "models/antlion.mdl";
            }
            // Black Mesa NPCs (verified against bms_models_dir.vpk)
            if (util::equals_ignore_case(cls, "npc_human_scientist")) return "models/humans/scientist.mdl";
            if (util::equals_ignore_case(cls, "npc_human_scientist_female")) return "models/humans/scientist_female.mdl";
            if (util::equals_ignore_case(cls, "npc_human_security")) return "models/humans/guard.mdl";
            if (util::equals_ignore_case(cls, "npc_human_grunt")) return "models/humans/marine.mdl";
            if (util::equals_ignore_case(cls, "npc_human_medic")) return "models/humans/marine.mdl";
            if (util::equals_ignore_case(cls, "npc_human_commander")) return "models/humans/marine.mdl";
            if (util::equals_ignore_case(cls, "npc_human_assassin")) return "models/humans/hassassin.mdl";
            if (util::equals_ignore_case(cls, "npc_xort") || util::equals_ignore_case(cls, "npc_alien_slave")) {
                return "models/vortigaunt_slave.mdl";
            }
            if (util::equals_ignore_case(cls, "npc_headcrab")) {
                return vfs.exists("models/xenians/headcrab.mdl") ? "models/xenians/headcrab.mdl"
                                                                 : "models/headcrabclassic.mdl";
            }
            if (util::equals_ignore_case(cls, "npc_bullsquid")) return "models/xenians/bullsquid.mdl";
            if (util::equals_ignore_case(cls, "npc_houndeye")) return "models/xenians/houndeye.mdl";
            if (util::equals_ignore_case(cls, "npc_protozoan")) return "models/xenians/protozoan.mdl";
            if (util::equals_ignore_case(cls, "npc_apache")) return "models/props_vehicles/apache.mdl";
            if (util::equals_ignore_case(cls, "npc_abrams")) return "models/props_vehicles/abrams.mdl";
            return {};
        };

        auto get_dyn_model = [&](const std::string& path) -> const formats::ParsedStaticModel* {
            if (path.empty()) return nullptr;
            std::string key = util::to_lower_ascii(path);
            auto it = dyn_model_cache.find(key);
            if (it == dyn_model_cache.end()) {
                auto loaded = formats::load_static_model_from_vfs(vfs, key);
                if (loaded) {
                    it = dyn_model_cache.emplace(key, std::move(*loaded)).first;
                } else {
                    log::warn("Failed to load dynamic/NPC model '{}': {}", key, loaded.error().message);
                    it = dyn_model_cache.emplace(key, std::nullopt).first;
                }
            }
            return it->second.has_value() ? &(*it->second) : nullptr;
        };

        auto get_dyn_skeleton_index = [&](const std::string& path) -> uint32_t {
            if (path.empty()) return k_invalid_index;
            std::string key = util::to_lower_ascii(path);
            auto it = dyn_skeleton_cache.find(key);
            if (it != dyn_skeleton_cache.end()) return it->second;

            uint32_t result_idx = k_invalid_index;
            auto skel_res = formats::load_model_skeleton_from_vfs(vfs, key, true, &dyn_include_cache);
            if (skel_res && !skel_res->bones.empty()) {
                bool has_anim_data = skel_res->bones.size() > 1u || skel_res->sequences.size() > 1u;
                if (!has_anim_data) {
                    for (const auto& clip : skel_res->anims) {
                        if (clip.num_frames > 1u || clip.track_count > 0u) {
                            has_anim_data = true;
                            break;
                        }
                    }
                }
                if (has_anim_data) {
                    result_idx = static_cast<uint32_t>(scene.skeletons.size());
                    scene.skeletons.push_back(std::move(*skel_res));
                }
            }
            dyn_skeleton_cache.emplace(std::move(key), result_idx);
            return result_idx;
        };

        auto is_dynamic_or_physics_prop_class = [](std::string_view cls) noexcept -> bool {
            return util::equals_ignore_case(cls, "prop_dynamic") ||
                   util::equals_ignore_case(cls, "prop_dynamic_override") ||
                   util::equals_ignore_case(cls, "prop_physics") ||
                   util::equals_ignore_case(cls, "prop_physics_multiplayer") ||
                   util::equals_ignore_case(cls, "prop_physics_override") ||
                   util::equals_ignore_case(cls, "prop_physics_respawnable");
        };

        auto resolve_hecu_weapon_path = [](std::string_view cls, const formats::Entity& ent) -> std::string_view {
            const bool is_hecu = util::equals_ignore_case(cls, "npc_human_grunt") ||
                                 util::equals_ignore_case(cls, "npc_human_medic") ||
                                 util::equals_ignore_case(cls, "npc_human_commander");
            if (!is_hecu) return {};
            const auto equipment = ent.find_string("additionalequipment").value_or("Default");
            if (util::equals_ignore_case(equipment, "weapon_mp5") || util::equals_ignore_case(equipment, "Default"))
                return "models/weapons/w_mp5.mdl";
            if (util::equals_ignore_case(equipment, "weapon_shotgun")) return "models/weapons/w_shotgun.mdl";
            if (util::equals_ignore_case(equipment, "weapon_rpg")) return "models/weapons/w_rpg.mdl";
            if (util::equals_ignore_case(equipment, "weapon_glock")) return "models/weapons/w_glock.mdl";
            if (util::equals_ignore_case(equipment, "weapon_357")) return "models/weapons/w_357.mdl";
            return {};
        };

        // Preload unique dynamic/NPC models and skeletons in parallel when a ThreadPool is supplied.
        if (ctx.pool != nullptr) {
            std::vector<std::string> unique_dyn_paths;
            std::unordered_set<std::string> seen_dyn_paths;
            auto enqueue_path = [&](std::string_view p) {
                if (p.empty()) return;
                std::string key = util::to_lower_ascii(p);
                util::normalize_slashes_in_place(key);
                if (seen_dyn_paths.insert(key).second) {
                    unique_dyn_paths.push_back(std::move(key));
                }
            };
            for (const formats::Entity& ent : bsp.entities.entities) {
                const std::string_view cls = ent.class_name();
                const bool is_dyn_prop = is_dynamic_or_physics_prop_class(cls);
                const std::string_view fallback_npc_mdl =
                    default_npc_model(cls, ent.find_int("spawnflags").value_or(0));
                const bool is_npc = !fallback_npc_mdl.empty() || util::equals_ignore_case(cls, "npc_furniture") ||
                                    util::equals_ignore_case(cls, "generic_actor");
                if (!is_dyn_prop && !is_npc) continue;
                const std::string_view ent_mdl = ent.model();
                enqueue_path(ent_mdl);
                if (is_npc) {
                    if (ent_mdl.empty()) {
                        enqueue_path(fallback_npc_mdl);
                    } else {
                        std::string norm_ent = util::to_lower_ascii(ent_mdl);
                        util::normalize_slashes_in_place(norm_ent);
                        if (!vfs.exists(norm_ent)) {
                            enqueue_path(fallback_npc_mdl);
                        }
                    }
                    enqueue_path(resolve_hecu_weapon_path(cls, ent));
                }
            }

            if (!unique_dyn_paths.empty()) {
                struct DynPreloadResult {
                    std::optional<formats::ParsedStaticModel> model;
                    std::string model_err;
                    std::optional<formats::ParsedSkeleton> skeleton;
                };
                const uint32_t dyn_n = static_cast<uint32_t>(unique_dyn_paths.size());
                std::vector<DynPreloadResult> preloaded(dyn_n);

                // Pass 1: Batch-read static model + skeleton files via IOCP, then parse both from the same .mdl bytes.
                auto peek_external_ani_path = [](std::span<const std::byte> mdl_bytes) -> std::string {
                    if (mdl_bytes.size() < 360u) return {};
                    const int32_t anim_block_name_off = util::read_le<int32_t>(mdl_bytes, 348);
                    const int32_t num_anim_blocks = util::read_le<int32_t>(mdl_bytes, 352);
                    if (num_anim_blocks <= 1 || anim_block_name_off <= 0 ||
                        static_cast<size_t>(anim_block_name_off) >= mdl_bytes.size()) {
                        return {};
                    }
                    std::string ani_path =
                        util::to_lower_ascii(util::read_cstr_bounded(mdl_bytes, static_cast<size_t>(anim_block_name_off)));
                    util::normalize_slashes_in_place(ani_path);
                    while (!ani_path.empty() && ani_path.front() == '/')
                        ani_path.erase(ani_path.begin());
                    return ani_path;
                };

                struct RawDynFiles {
                    std::string base;
                    std::string mdl_path;
                    std::vector<std::byte> mdl;
                    std::vector<std::byte> vvd;
                    std::vector<std::byte> vtx;
                    std::string mdl_err;
                    std::string vvd_err;
                    std::atomic<uint32_t> remaining{ 3u };
                };
                std::vector<RawDynFiles> raw_dyn(dyn_n);
                std::vector<std::string> dyn_batch_paths;
                dyn_batch_paths.reserve(static_cast<size_t>(dyn_n) * 3u);
                for (uint32_t i = 0; i < dyn_n; ++i) {
                    std::string base = unique_dyn_paths[i];
                    util::normalize_slashes_in_place(base);
                    if (util::ends_with_ignore_case(base, ".mdl")) {
                        base.resize(base.size() - 4u);
                    }
                    raw_dyn[i].base = base;
                    raw_dyn[i].mdl_path = base + ".mdl";
                    dyn_batch_paths.push_back(raw_dyn[i].mdl_path);
                    dyn_batch_paths.push_back(base + ".vvd");
                    dyn_batch_paths.push_back(base + ".dx90.vtx");
                }

                vfs.read_files_batch(
                    dyn_batch_paths,
                    [&](size_t flat_idx, Result<vfs::ReadFileResult> res) {
                        const size_t mi = flat_idx / 3u;
                        const size_t kind = flat_idx % 3u;
                        auto& rd = raw_dyn[mi];
                        if (res) {
                            if (kind == 0u) {
                                rd.mdl = std::move(res->data);
                            } else if (kind == 1u) {
                                rd.vvd = std::move(res->data);
                            } else {
                                rd.vtx = std::move(res->data);
                            }
                        } else if (kind == 0u) {
                            rd.mdl_err = res.error().message;
                        } else if (kind == 1u) {
                            rd.vvd_err = res.error().message;
                        }

                        if (rd.remaining.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                            if (rd.mdl.empty() || rd.vvd.empty()) {
                                preloaded[mi].model_err =
                                    !rd.mdl_err.empty()
                                        ? std::move(rd.mdl_err)
                                        : (!rd.vvd_err.empty() ? std::move(rd.vvd_err) : std::string("Missing .mdl or .vvd"));
                            } else {
                                if (rd.vtx.empty()) {
                                    auto fallback_vtx = vfs.read_file(rd.base + ".vtx");
                                    if (!fallback_vtx) {
                                        preloaded[mi].model_err = fallback_vtx.error().message;
                                    } else {
                                        rd.vtx = std::move(fallback_vtx->data);
                                    }
                                }
                                if (!rd.vtx.empty()) {
                                    auto loaded = formats::parse_static_model(rd.mdl_path, rd.mdl, rd.vvd, rd.vtx);
                                    if (loaded) {
                                        preloaded[mi].model = std::move(*loaded);
                                        std::vector<std::byte> ani_storage;
                                        if (std::string ani_path = peek_external_ani_path(rd.mdl); !ani_path.empty()) {
                                            auto ani_file = vfs.read_file(ani_path);
                                            if (!ani_file && ani_path.rfind("models/", 0) != 0) {
                                                ani_file = vfs.read_file("models/" + ani_path);
                                            }
                                            if (ani_file) ani_storage = std::move(ani_file->data);
                                        }
                                        auto skel_res = formats::parse_model_skeleton(rd.mdl_path, rd.mdl, ani_storage);
                                        if (skel_res && !skel_res->bones.empty()) {
                                            preloaded[mi].skeleton = std::move(*skel_res);
                                        }
                                    } else {
                                        preloaded[mi].model_err = loaded.error().message;
                                    }
                                }
                            }
                            std::vector<std::byte>().swap(rd.mdl);
                            std::vector<std::byte>().swap(rd.vvd);
                            std::vector<std::byte>().swap(rd.vtx);
                        }
                    },
                    ctx.pool);

                // Pass 2: Breadth-first parallel preload of all unique $includemodel libraries so shared
                // animation banks (e.g. male_shared/male_ss/male_gestures/male_postures) are read and
                // decoded exactly once across all NPCs and dynamic props.
                struct RawIncludeLevel {
                    std::vector<std::string> paths;
                    std::vector<std::optional<formats::ParsedSkeleton>> skeletons;
                };
                std::vector<RawIncludeLevel> include_levels;
                std::unordered_set<std::string> scheduled_includes;
                auto collect_frontier = [&](const std::vector<formats::IncludeModelRef>& refs,
                                            std::vector<std::string>& out_paths) {
                    for (const auto& inc : refs) {
                        std::string inc_path = formats::resolve_include_model_path(vfs, inc.path);
                        if (inc_path.empty()) continue;
                        if (dyn_include_cache.parsed_includes.contains(inc_path)) continue;
                        if (scheduled_includes.insert(inc_path).second) {
                            out_paths.push_back(std::move(inc_path));
                        }
                    }
                };

                std::vector<std::string> frontier;
                for (uint32_t i = 0; i < dyn_n; ++i) {
                    if (preloaded[i].skeleton.has_value()) {
                        collect_frontier(preloaded[i].skeleton->include_models, frontier);
                    }
                }

                for (uint32_t depth = 0u; depth <= 8u && !frontier.empty(); ++depth) {
                    RawIncludeLevel level;
                    level.paths = std::move(frontier);
                    frontier.clear();
                    const uint32_t level_n = static_cast<uint32_t>(level.paths.size());
                    level.skeletons.resize(level_n);
                    std::vector<std::string> level_errors(level_n);

                    std::vector<std::string> inc_mdl_paths(level_n);
                    for (uint32_t i = 0; i < level_n; ++i) {
                        inc_mdl_paths[i] = level.paths[i];
                        if (!util::ends_with_ignore_case(inc_mdl_paths[i], ".mdl")) {
                            inc_mdl_paths[i] += ".mdl";
                        }
                    }
                    std::vector<std::vector<std::byte>> inc_mdl_bytes(level_n);
                    std::vector<std::string> inc_ani_needed(level_n);
                    vfs.read_files_batch(
                        inc_mdl_paths,
                        [&](size_t i, Result<vfs::ReadFileResult> res) {
                            if (!res) {
                                level_errors[i] = res.error().message;
                                return;
                            }
                            std::string ani_path = peek_external_ani_path(res->data);
                            if (ani_path.empty()) {
                                auto inc_res = formats::parse_model_skeleton(inc_mdl_paths[i], res->data, {});
                                if (inc_res) {
                                    level.skeletons[i] = std::move(*inc_res);
                                } else {
                                    level_errors[i] = inc_res.error().message;
                                }
                            } else {
                                inc_ani_needed[i] = std::move(ani_path);
                                inc_mdl_bytes[i] = std::move(res->data);
                            }
                        },
                        ctx.pool);

                    std::vector<std::string> inc_ani_paths;
                    std::vector<uint32_t> inc_ani_owners;
                    for (uint32_t i = 0; i < level_n; ++i) {
                        if (inc_ani_needed[i].empty()) continue;
                        std::string ani_path = std::move(inc_ani_needed[i]);
                        if (!vfs.exists(ani_path) && ani_path.rfind("models/", 0) != 0 &&
                            vfs.exists("models/" + ani_path)) {
                            ani_path = "models/" + ani_path;
                        }
                        inc_ani_paths.push_back(std::move(ani_path));
                        inc_ani_owners.push_back(i);
                    }

                    if (!inc_ani_paths.empty()) {
                        vfs.read_files_batch(
                            inc_ani_paths,
                            [&](size_t i, Result<vfs::ReadFileResult> res) {
                                const uint32_t owner = inc_ani_owners[i];
                                std::span<const std::byte> ani_span =
                                    res ? std::span<const std::byte>(res->data) : std::span<const std::byte>{};
                                auto inc_res =
                                    formats::parse_model_skeleton(inc_mdl_paths[owner], inc_mdl_bytes[owner], ani_span);
                                if (inc_res) {
                                    level.skeletons[owner] = std::move(*inc_res);
                                } else {
                                    level_errors[owner] = inc_res.error().message;
                                }
                                std::vector<std::byte>().swap(inc_mdl_bytes[owner]);
                            },
                            ctx.pool);
                    }

                    for (uint32_t i = 0; i < level_n; ++i) {
                        if (level.skeletons[i].has_value()) {
                            collect_frontier(level.skeletons[i]->include_models, frontier);
                        } else if (!level_errors[i].empty()) {
                            log::warn("Failed to preload $includemodel '{}': {}", level.paths[i], level_errors[i]);
                        }
                    }
                    include_levels.push_back(std::move(level));
                }

                // Finalize include cache bottom-up so each cached include is self-contained.
                for (size_t li = include_levels.size(); li-- > 0u;) {
                    auto& level = include_levels[li];
                    for (size_t i = 0; i < level.paths.size(); ++i) {
                        if (level.skeletons[i].has_value()) {
                            formats::ParsedSkeleton& child = *level.skeletons[i];
                            if (!child.include_models.empty()) {
                                formats::merge_model_skeleton_includes(vfs, child, &dyn_include_cache);
                            }
                            dyn_include_cache.parsed_includes.emplace(
                                level.paths[i], std::make_shared<formats::ParsedSkeleton>(std::move(child)));
                        } else {
                            dyn_include_cache.parsed_includes.emplace(level.paths[i], nullptr);
                        }
                    }
                }

                // Pass 3: Merge preloaded includes into each root skeleton in parallel (dyn_include_cache is read-only).
                ctx.pool->parallel_for(dyn_n, 1u, JobPriority::Background, [&](uint32_t begin, uint32_t end) {
                    for (uint32_t i = begin; i < end; ++i) {
                        if (!preloaded[i].skeleton.has_value()) continue;
                        formats::ParsedSkeleton& skel = *preloaded[i].skeleton;
                        if (!skel.include_models.empty()) {
                            formats::merge_model_skeleton_includes(vfs, skel, &dyn_include_cache);
                        }
                        bool has_anim_data = skel.bones.size() > 1u || skel.sequences.size() > 1u;
                        if (!has_anim_data) {
                            for (const auto& clip : skel.anims) {
                                if (clip.num_frames > 1u || clip.track_count > 0u) {
                                    has_anim_data = true;
                                    break;
                                }
                            }
                        }
                        if (!has_anim_data) {
                            preloaded[i].skeleton.reset();
                        }
                    }
                });

                for (uint32_t i = 0; i < dyn_n; ++i) {
                    const std::string& key = unique_dyn_paths[i];
                    DynPreloadResult& res = preloaded[i];
                    if (res.model.has_value()) {
                        dyn_model_cache.emplace(key, std::move(*res.model));
                        if (res.skeleton.has_value()) {
                            const uint32_t s_idx = static_cast<uint32_t>(scene.skeletons.size());
                            scene.skeletons.push_back(std::move(*res.skeleton));
                            dyn_skeleton_cache.emplace(key, s_idx);
                        } else {
                            dyn_skeleton_cache.emplace(key, k_invalid_index);
                        }
                    } else {
                        log::warn("Failed to load dynamic/NPC model '{}': {}", key, res.model_err);
                        dyn_model_cache.emplace(key, std::nullopt);
                    }
                }
            }
        }
        struct DynMeshEmitJob {
            const formats::ModelMesh* mesh = nullptr;
            uint32_t v_base = 0;
            uint32_t i_base = 0;
            uint32_t batch_idx = 0;
            uint32_t meta_idx = 0;
            uint32_t num_skel_bones = 0;
            bool is_skinned = false;
            bool has_seq_bb = false;
            glm::vec3 seq_bb_min{ 0.0f };
            glm::vec3 seq_bb_max{ 0.0f };
        };
        std::deque<formats::ParsedStaticModel> equipment_models_storage;
        std::vector<DynMeshEmitJob> dyn_emit_jobs;
        uint32_t next_skin_vert = static_cast<uint32_t>(scene.skinned_vertices.size());
        uint32_t next_skin_idx = static_cast<uint32_t>(scene.skinned_indices.size());
        uint32_t next_dyn_prop_vert = static_cast<uint32_t>(scene.prop_vertices.size());
        uint32_t next_dyn_prop_idx = static_cast<uint32_t>(scene.prop_indices.size());

        for (size_t ent_idx = 0; ent_idx < bsp.entities.entities.size(); ++ent_idx) {
            const formats::Entity& ent = bsp.entities.entities[ent_idx];
            const std::string_view cls = ent.class_name();
            const bool is_dyn_prop = is_dynamic_or_physics_prop_class(cls);
            const std::string_view fallback_npc_mdl = default_npc_model(cls, ent.find_int("spawnflags").value_or(0));
            const bool is_npc = !fallback_npc_mdl.empty() || util::equals_ignore_case(cls, "npc_furniture") ||
                                util::equals_ignore_case(cls, "generic_actor");
            if (!is_dyn_prop && !is_npc) continue;

            std::string mdl_path(ent.model());
            if (mdl_path.empty() && is_npc) {
                mdl_path = std::string(fallback_npc_mdl);
            }
            if (mdl_path.empty()) continue;
            util::normalize_slashes_in_place(mdl_path);
            const formats::ParsedStaticModel* model = get_dyn_model(mdl_path);
            if ((!model || model->meshes.empty()) && is_npc && !fallback_npc_mdl.empty()) {
                // Fallback for legacy HL2 map model paths (e.g. models/humans/male_01.mdl)
                mdl_path = std::string(fallback_npc_mdl);
                model = get_dyn_model(mdl_path);
            }
            if (!model || model->meshes.empty()) continue;

            const uint32_t skel_idx = get_dyn_skeleton_index(mdl_path);
            const bool is_skinned = (skel_idx != k_invalid_index);
            const uint32_t num_skel_bones =
                is_skinned ? static_cast<uint32_t>(scene.skeletons[skel_idx].bones.size()) : 0u;

            const glm::vec3 origin = ent.origin();
            const glm::vec3 angles = ent.angles();
            const int32_t skin = ent.find_int("skin").value_or(0);
            const uint32_t body_group = static_cast<uint32_t>(
                std::max<int32_t>(0, ent.find_int("SetBodyGroup").value_or(ent.find_int("body").value_or(0))));
            const int32_t spawn_flags = ent.find_int("spawnflags").value_or(0);
            const bool start_disabled = ent.find_int("StartDisabled").value_or(0) != 0;
            const int32_t render_mode = ent.find_int("rendermode").value_or(0);
            const int32_t render_amt = ent.find_int("renderamt").value_or(255);
            const bool hold_anim = ent.find_int("HoldAnimation").value_or(0) != 0;
            const bool random_anim = ent.find_int("RandomAnimation").value_or(0) != 0;

            bool is_npc_template = false;
            if (is_npc) {
                // SF_NPC_TEMPLATE = 2048 (0x800), or referenced by npc_template_maker::TemplateName
                if ((spawn_flags & 2048) != 0) {
                    is_npc_template = true;
                } else if (!ent.target_name().empty() &&
                           npc_template_names.contains(util::to_lower_ascii(ent.target_name()))) {
                    is_npc_template = true;
                }
            }

            int32_t init_seq = 0;
            if (is_skinned) {
                if (auto def_anim = ent.find_string("DefaultAnim"); def_anim && !def_anim->empty()) {
                    const int32_t found = scene.skeletons[skel_idx].find_sequence(*def_anim);
                    if (found >= 0) init_seq = found;
                } else if (is_npc) {
                    const bool is_flyer =
                        util::equals_ignore_case(cls, "npc_cscanner") || util::equals_ignore_case(cls, "npc_crow") ||
                        util::equals_ignore_case(cls, "npc_pigeon") || util::equals_ignore_case(cls, "npc_seagull") ||
                        util::equals_ignore_case(cls, "npc_helicopter") ||
                        util::equals_ignore_case(cls, "npc_combinegunship");
                    const std::array<std::string_view, 8> candidates =
                        is_flyer
                            ? std::array<std::string_view, 8>{ "idle",  "Idle01", "Fly01", "fly",
                                                               "hover", "idle01", "idle1", "" }
                            : std::array<std::string_view, 8>{ "idle_subtle", "Idle01",     "idle01", "idle1",
                                                               "Idle1",       "batonidle1", "idle",   "reference" };
                    for (std::string_view cand : candidates) {
                        if (cand.empty()) continue;
                        const int32_t found = scene.skeletons[skel_idx].find_sequence(cand);
                        if (found >= 0) {
                            init_seq = found;
                            break;
                        }
                    }
                }
                // Start-on-spawn scripts can reserve actors in a seated pre-action idle.
                // Match the first rendered frame to the pose SimWorld will acquire.
                if (is_npc && !ent.target_name().empty()) {
                    for (const auto& script : bsp.entities.entities) {
                        if (!util::equals_ignore_case(script.class_name(), "scripted_sequence") ||
                            !util::equals_ignore_case(script.find_string("m_iszEntity").value_or(""),
                                                      ent.target_name()))
                            continue;
                        if ((script.find_int("spawnflags").value_or(0) & 16) == 0 && !script.target_name().empty())
                            continue;
                        const int32_t move_to = script.find_int("m_fMoveTo").value_or(0);
                        if (move_to != 0 && move_to != 4) continue;
                        auto animation = script.find_string("m_iszIdle").value_or("");
                        if (animation.empty()) animation = script.find_string("m_iszEntry").value_or("");
                        if (animation.empty()) animation = script.find_string("m_iszPlay").value_or("");
                        if (animation.empty()) continue;
                        const int32_t found = scene.skeletons[skel_idx].find_sequence(animation);
                        if (found >= 0) init_seq = found;
                        break;
                    }
                }
            }

            const formats::ParsedStaticModel* equipment_model = nullptr;
            if (is_skinned) {
                const std::string_view weapon_path = resolve_hecu_weapon_path(cls, ent);
                if (!weapon_path.empty()) {
                    const auto* weapon = get_dyn_model(std::string(weapon_path));
                    const uint32_t weapon_skel_idx = get_dyn_skeleton_index(std::string(weapon_path));
                    if (weapon && weapon_skel_idx < scene.skeletons.size()) {
                        const auto& weapon_skel = scene.skeletons[weapon_skel_idx];
                        const auto& actor_skel = scene.skeletons[skel_idx];
                        // World weapons are rigid children of a named hand bone. Move their
                        // bind-space vertices into the NPC bind space, then reuse its skinning.
                        const int32_t hand =
                            weapon_skel.bones.empty() ? -1 : actor_skel.find_bone(weapon_skel.bones[0].name);
                        if (hand >= 0 && hand <= 255 && weapon_skel.bones[0].parent == -1) {
                            auto bind_matrix = [](const formats::BoneDesc& bone) {
                                glm::mat4 matrix(1.0f);
                                for (glm::length_t row = 0; row < 3; ++row)
                                    for (glm::length_t col = 0; col < 4; ++col)
                                        matrix[col][row] = bone.pose_to_bone[static_cast<size_t>(row)][col];
                                return matrix;
                            };
                            const glm::mat4 actor_inverse_bind =
                                bind_matrix(actor_skel.bones[static_cast<size_t>(hand)]);
                            if (std::abs(glm::determinant(actor_inverse_bind)) > 1e-6f) {
                                const glm::mat4 transform =
                                    glm::inverse(actor_inverse_bind) * bind_matrix(weapon_skel.bones[0]);
                                auto& stored = equipment_models_storage.emplace_back(*weapon);
                                for (auto& mesh : stored.meshes) {
                                    for (auto& vertex : mesh.vertices) {
                                        vertex.position = glm::vec3(transform * glm::vec4(vertex.position, 1.0f));
                                        const glm::vec3 n = glm::mat3(transform) * vertex.normal;
                                        const float n_len = glm::length(n);
                                        vertex.normal = (std::isfinite(n_len) && n_len > 1e-5f)
                                                            ? (n / n_len)
                                                            : glm::vec3(0.0f, 0.0f, 1.0f);
                                        vertex.num_bones = 1;
                                        vertex.bone_indices = { static_cast<uint8_t>(hand), 0, 0 };
                                        vertex.bone_weights = { 1.0f, 0.0f, 0.0f };
                                    }
                                }
                                equipment_model = &stored;
                            }
                        }
                    }
                }
            }

            const ClusterVisibility vis = resolve_cluster_and_sky3d(bsp, sky_cluster, origin);
            const std::array<glm::vec3, 6> ambient_cube = bsp.sample_ambient_cube(origin);

            bool has_seq_bb = false;
            glm::vec3 seq_bb_min(0.0f);
            glm::vec3 seq_bb_max(0.0f);
            if (is_skinned && init_seq >= 0 &&
                static_cast<size_t>(init_seq) < scene.skeletons[skel_idx].sequences.size()) {
                seq_bb_min = scene.skeletons[skel_idx].sequences[static_cast<size_t>(init_seq)].bb_min;
                seq_bb_max = scene.skeletons[skel_idx].sequences[static_cast<size_t>(init_seq)].bb_max;
                has_seq_bb = (seq_bb_min.x < seq_bb_max.x && seq_bb_min.y < seq_bb_max.y &&
                              seq_bb_min.z < seq_bb_max.z);
            }

            const uint32_t meta_idx = static_cast<uint32_t>(scene.dynamic_entities.size());
            bool emitted_any_mesh = false;

            const size_t mesh_count = model->meshes.size() + (equipment_model ? equipment_model->meshes.size() : 0u);
            for (size_t mesh_index = 0; mesh_index < mesh_count; ++mesh_index) {
                const bool is_equipment = mesh_index >= model->meshes.size();
                const auto& mesh_model = is_equipment ? *equipment_model : *model;
                const auto& mesh = mesh_model.meshes[is_equipment ? mesh_index - model->meshes.size() : mesh_index];
                if (is_equipment && mesh.sub_model_index != 0u) continue;
                if (mesh.vertices.empty() || mesh.indices.empty()) continue;

                const int32_t tex_idx = mesh_model.resolve_texture_index(is_equipment ? 0 : skin, mesh.skin_ref_index);
                const std::string vmt_path = formats::resolve_model_material_vmt_path(vfs, mesh_model, tex_idx);
                bool skip_mat = false;
                const uint32_t mat_idx = ctx.get_or_load_material(vmt_path, 0u, skip_mat);
                if (skip_mat || mat_idx == k_invalid_index) continue;

                uint32_t v_base = 0;
                uint32_t i_base = 0;
                if (is_skinned) {
                    v_base = next_skin_vert;
                    i_base = next_skin_idx;
                    next_skin_vert += static_cast<uint32_t>(mesh.vertices.size());
                    next_skin_idx += static_cast<uint32_t>(mesh.indices.size());
                } else {
                    v_base = next_dyn_prop_vert;
                    i_base = next_dyn_prop_idx;
                    next_dyn_prop_vert += static_cast<uint32_t>(mesh.vertices.size());
                    next_dyn_prop_idx += static_cast<uint32_t>(mesh.indices.size());
                }

                PropBatch pb{};
                pb.first_index = i_base;
                pb.index_count = static_cast<uint32_t>(mesh.indices.size());
                pb.material_index = mat_idx;
                pb.pass_kind = scene.materials[mat_idx].pass_kind;
                pb.cluster = vis.cluster;
                pb.is_3d_skybox = vis.is_3d_skybox;
                pb.use_vhv = false;
                pb.is_skinned = is_skinned;
                pb.skeleton_index = skel_idx;
                pb.entity_id = static_cast<uint32_t>(ent_idx);
                pb.body_part_index = mesh.body_part_index;
                pb.sub_model_index = mesh.sub_model_index;
                if (!is_equipment && mesh.body_part_index < model->body_part_base_values.size() &&
                    mesh.body_part_index < model->body_part_model_counts.size()) {
                    pb.body_part_base = model->body_part_base_values[mesh.body_part_index];
                    pb.body_part_model_count = model->body_part_model_counts[mesh.body_part_index];
                }
                {
                    const auto& pmat = scene.materials[mat_idx];
                    if (pmat.shader == formats::ShaderKind::Refract) {
                        scene.has_refract = true;
                    }
                    if (pmat.env_map_cubemap_idx != k_invalid_index) {
                        pb.env_map_cubemap_idx = pmat.env_map_cubemap_idx;
                    } else if (pmat.wants_nearest_cubemap || pmat.shader == formats::ShaderKind::Eyes ||
                               pmat.shader == formats::ShaderKind::EyeRefract) {
                        ctx.find_nearest_two_cubemaps(origin, pb.env_map_cubemap_idx, pb.env_map_cubemap_idx2,
                                                      pb.env_map_blend);
                    }
                }
                pb.ambient_cube = ambient_cube;
                apply_eyeball_or_mouth_meta(pb, scene.materials[mat_idx], mesh_model, mesh);
                const uint32_t batch_idx = static_cast<uint32_t>(scene.prop_batches.size());
                scene.prop_batches.push_back(pb);

                dyn_emit_jobs.push_back(DynMeshEmitJob{ &mesh, v_base, i_base, batch_idx, meta_idx, num_skel_bones,
                                                        is_skinned, has_seq_bb, seq_bb_min, seq_bb_max });
                emitted_any_mesh = true;
            }

            if (emitted_any_mesh) {
                DynamicEntityMeta meta{};
                meta.entity_id = static_cast<uint32_t>(ent_idx);
                meta.initial_origin = origin;
                meta.initial_angles = angles;
                meta.local_mins = glm::vec3(std::numeric_limits<float>::max());
                meta.local_maxs = glm::vec3(std::numeric_limits<float>::lowest());
                meta.initial_visible = !start_disabled && !is_npc_template && render_mode != 10 && render_amt > 0;
                meta.initial_body_group = body_group;
                meta.is_3d_skybox = vis.is_3d_skybox;
                meta.cluster = vis.cluster;
                meta.skeleton_index = skel_idx;
                meta.initial_sequence = init_seq;
                meta.hold_animation = hold_anim;
                meta.random_animation = random_anim;
                meta.playback_rate = 1.0f;
                scene.dynamic_entities.push_back(meta);
                if (is_npc) {
                    scene.npc_count += 1u;
                } else {
                    scene.dynamic_prop_count += 1u;
                }
                if (is_skinned) scene.skinned_prop_count += 1u;
            }
        }

        if (!dyn_emit_jobs.empty()) {
            scene.skinned_vertices.resize(next_skin_vert);
            scene.skinned_indices.resize(next_skin_idx);
            scene.prop_vertices.resize(next_dyn_prop_vert);
            scene.prop_indices.resize(next_dyn_prop_idx);
            std::vector<glm::vec3> job_mins(dyn_emit_jobs.size());
            std::vector<glm::vec3> job_maxs(dyn_emit_jobs.size());

            auto run_dyn_jobs = [&](uint32_t begin, uint32_t end) {
                for (uint32_t j = begin; j < end; ++j) {
                    const DynMeshEmitJob& job = dyn_emit_jobs[j];
                    const auto& mesh = *job.mesh;
                    glm::vec3 b_min(std::numeric_limits<float>::max());
                    glm::vec3 b_max(std::numeric_limits<float>::lowest());

                    const size_t nv = mesh.vertices.size();
                    const size_t ni = mesh.indices.size();
                    if (job.is_skinned) {
                        SkinnedVertex* dst_verts = scene.skinned_vertices.data() + job.v_base;
                        uint32_t* dst_indices = scene.skinned_indices.data() + job.i_base;
                        for (size_t vi = 0; vi < nv; ++vi) {
                            const auto& mv = mesh.vertices[vi];
                            SkinnedVertex sv{};
                            sv.position = mv.position;
                            sv.normal = mv.normal;
                            sv.uv = mv.uv;

                            const uint8_t nb = std::min<uint8_t>(mv.num_bones, 3u);
                            glm::vec4 w(0.0f);
                            std::array<uint32_t, 4> bi{ 0u, 0u, 0u, 0u };
                            float w_sum = 0.0f;
                            for (uint8_t k = 0; k < nb; ++k) {
                                const float wk = std::max(0.0f, mv.bone_weights[k]);
                                w[k] = wk;
                                w_sum += wk;
                                bi[k] = (job.num_skel_bones > 0u)
                                            ? std::min<uint32_t>(mv.bone_indices[k], job.num_skel_bones - 1u)
                                            : 0u;
                            }
                            if (w_sum > 1e-5f) {
                                w /= w_sum;
                            } else {
                                w = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
                                bi = { 0u, 0u, 0u, 0u };
                            }
                            sv.bone_weights = w;
                            sv.bone_indices = bi;

                            b_min = glm::min(b_min, sv.position);
                            b_max = glm::max(b_max, sv.position);
                            dst_verts[vi] = sv;
                        }
                        for (size_t ii = 0; ii < ni; ++ii) {
                            dst_indices[ii] = job.v_base + mesh.indices[ii];
                        }
                    } else {
                        PropVertex* dst_verts = scene.prop_vertices.data() + job.v_base;
                        uint32_t* dst_indices = scene.prop_indices.data() + job.i_base;
                        for (size_t vi = 0; vi < nv; ++vi) {
                            const auto& mv = mesh.vertices[vi];
                            PropVertex pv{};
                            pv.position = mv.position; // Local space; transformed by SimWorld entity matrix
                            pv.normal = mv.normal;
                            pv.uv = mv.uv;
                            pv.vertex_color = glm::vec3(1.0f);
                            b_min = glm::min(b_min, pv.position);
                            b_max = glm::max(b_max, pv.position);
                            dst_verts[vi] = pv;
                        }
                        for (size_t ii = 0; ii < ni; ++ii) {
                            dst_indices[ii] = job.v_base + mesh.indices[ii];
                        }
                    }

                    job_mins[j] = b_min;
                    job_maxs[j] = b_max;

                    PropBatch& pb = scene.prop_batches[job.batch_idx];
                    pb.bounds_min = job.has_seq_bb ? glm::min(b_min, job.seq_bb_min) : b_min;
                    pb.bounds_max = job.has_seq_bb ? glm::max(b_max, job.seq_bb_max) : b_max;
                    pb.sort_center = 0.5f * (pb.bounds_min + pb.bounds_max);
                }
            };

            if (ctx.pool != nullptr && dyn_emit_jobs.size() >= 8u) {
                ctx.pool->parallel_for(static_cast<uint32_t>(dyn_emit_jobs.size()), 4u, JobPriority::Background,
                                       [&](uint32_t begin, uint32_t end) { run_dyn_jobs(begin, end); });
            } else {
                run_dyn_jobs(0u, static_cast<uint32_t>(dyn_emit_jobs.size()));
            }

            for (size_t j = 0; j < dyn_emit_jobs.size(); ++j) {
                auto& meta = scene.dynamic_entities[dyn_emit_jobs[j].meta_idx];
                meta.local_mins = glm::min(meta.local_mins, job_mins[j]);
                meta.local_maxs = glm::max(meta.local_maxs, job_maxs[j]);
            }
        }
    }

    // 7. Build M7 env_sprite billboard instances
    {
        for (size_t ent_idx = 0; ent_idx < bsp.entities.entities.size(); ++ent_idx) {
            const formats::Entity& ent = bsp.entities.entities[ent_idx];
            if (!util::equals_ignore_case(ent.class_name(), "env_sprite")) continue;

            std::string model_str = util::to_lower_ascii(ent.model());
            if (model_str.empty()) continue;
            util::normalize_slashes_in_place(model_str);
            if (model_str.ends_with(".spr")) {
                model_str.resize(model_str.size() - 4);
                model_str.append(".vmt");
            }
            if (!model_str.starts_with("materials/")) {
                model_str.insert(0, "materials/");
            }

            bool skip_mat = false;
            const uint32_t mat_idx = ctx.get_or_load_material(model_str, 0u, skip_mat);
            if (skip_mat || mat_idx == k_invalid_index) continue;

            const auto& mat = scene.materials[mat_idx];
            float tex_w = 64.0f;
            float tex_h = 64.0f;
            if (mat.base_texture_idx != k_invalid_index && mat.base_texture_idx < scene.textures.size()) {
                const auto& hdr = scene.textures[mat.base_texture_idx].texture.header;
                if (hdr.width > 0) tex_w = static_cast<float>(hdr.width);
                if (hdr.height > 0) tex_h = static_cast<float>(hdr.height);
            }

            const glm::vec3 origin = ent.origin();
            const ClusterVisibility vis = resolve_cluster_and_sky3d(bsp, sky_cluster, origin);

            const std::string_view target_name = ent.target_name();
            const int32_t spawn_flags = ent.find_int("spawnflags").value_or(0);
            const int32_t render_mode = ent.find_int("rendermode").value_or(5);
            const float alpha =
                std::clamp(static_cast<float>(ent.find_int("renderamt").value_or(255)) / 255.0f, 0.0f, 1.0f);
            glm::vec3 col(1.0f);
            if (auto c = ent.find_vec3("rendercolor")) {
                col = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            const float scale = std::max(0.01f, ent.find_float("scale").value_or(1.0f));
            const float hdr_color_scale = std::max(0.0f, ent.find_float("HDRColorScale").value_or(1.0f));
            const bool visible = (target_name.empty() || (spawn_flags & 1) != 0) && render_mode != 10 && alpha > 0.0f;

            SpriteInstanceMeta sm{};
            sm.entity_id = static_cast<uint32_t>(ent_idx);
            sm.material_index = mat_idx;
            sm.origin = origin;
            sm.color = col;
            sm.alpha = alpha;
            sm.scale = scale;
            sm.hdr_color_scale = hdr_color_scale;
            sm.base_width = tex_w;
            sm.base_height = tex_h;
            sm.render_mode = render_mode;
            sm.initial_visible = visible;
            sm.is_3d_skybox = vis.is_3d_skybox;
            sm.cluster = vis.cluster;
            scene.sprites.push_back(sm);
            scene.sprite_count += 1u;
        }

        // 7a2. Build volumetric mist billboards for func_smokevolume brush entities
        auto hash_u32 = [](uint32_t x) noexcept -> uint32_t {
            x ^= x >> 16u;
            x *= 0x7FEB352Du;
            x ^= x >> 15u;
            x *= 0x846CA68Bu;
            x ^= x >> 16u;
            return x;
        };
        auto hash_unit = [&](uint32_t seed) noexcept -> float {
            return static_cast<float>(hash_u32(seed) & 0x00FFFFFFu) / 16777216.0f;
        };

        for (size_t ent_idx = 0; ent_idx < bsp.entities.entities.size(); ++ent_idx) {
            const formats::Entity& ent = bsp.entities.entities[ent_idx];
            if (!util::equals_ignore_case(ent.class_name(), "func_smokevolume")) continue;

            const std::string_view model_sv = ent.model();
            if (model_sv.size() < 2u || model_sv.front() != '*') continue;
            const auto model_num_opt = util::parse_uint32(model_sv.substr(1));
            if (!model_num_opt || *model_num_opt == 0u || *model_num_opt >= bsp.models.size()) continue;

            std::string mat_str(ent.find_string("material").value_or("particle/particle_smokegrenade"));
            if (mat_str.empty()) mat_str = "particle/particle_smokegrenade";
            mat_str = util::to_lower_ascii(mat_str);
            util::normalize_slashes_in_place(mat_str);
            if (!mat_str.starts_with("materials/")) mat_str.insert(0, "materials/");
            if (!mat_str.ends_with(".vmt")) mat_str.append(".vmt");

            bool skip_mat = false;
            const uint32_t mat_idx = ctx.get_or_load_material(mat_str, 0u, skip_mat);
            if (skip_mat || mat_idx == k_invalid_index) continue;

            const auto& bm = bsp.models[*model_num_opt];
            const glm::vec3 ent_origin = ent.origin();
            const glm::vec3 vol_min = ent_origin + bm.mins;
            const glm::vec3 vol_max = ent_origin + bm.maxs;
            const glm::vec3 vol_size = glm::max(vol_max - vol_min, glm::vec3(1.0f));
            const float vol_cubic = vol_size.x * vol_size.y * vol_size.z;
            if (!std::isfinite(vol_cubic) || vol_cubic <= 0.0f) continue;

            const float density = std::clamp(ent.find_float("density").value_or(0.2f), 0.01f, 1.0f);
            float spacing = std::clamp(ent.find_float("ParticleSpacingDistance").value_or(125.0f), 48.0f, 512.0f);
            const float draw_width = std::clamp(ent.find_float("ParticleDrawWidth").value_or(200.0f), 16.0f, 1024.0f);
            const float move_speed = std::max(0.0f, ent.find_float("MovementSpeed").value_or(3.0f));
            const float rot_speed = ent.find_float("RotationSpeed").value_or(3.0f);

            glm::vec3 col1(0.6f, 0.66f, 0.73f);
            glm::vec3 col2(0.76f, 0.80f, 0.84f);
            if (auto c1 = ent.find_vec3("Color1")) col1 = glm::clamp((*c1) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            if (auto c2 = ent.find_vec3("Color2")) col2 = glm::clamp((*c2) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));

            // Keep puff count bounded per volume so large or untrusted mist volumes remain lightweight.
            constexpr uint32_t k_max_puffs_per_volume = 72u;
            const float min_spacing = std::cbrt(vol_cubic / static_cast<float>(k_max_puffs_per_volume));
            spacing = std::max(spacing, min_spacing);

            const uint32_t nx =
                std::clamp(static_cast<uint32_t>(std::round(vol_size.x / spacing)), 1u, k_max_puffs_per_volume);
            const uint32_t ny =
                std::clamp(static_cast<uint32_t>(std::round(vol_size.y / spacing)), 1u, k_max_puffs_per_volume);
            const uint32_t nz =
                std::clamp(static_cast<uint32_t>(std::round(vol_size.z / spacing)), 1u, k_max_puffs_per_volume);
            const glm::vec3 cell =
                vol_size / glm::vec3(static_cast<float>(nx), static_cast<float>(ny), static_cast<float>(nz));

            const float mat_alpha = std::clamp(scene.materials[mat_idx].alpha, 0.05f, 1.0f);
            const float puff_alpha = std::clamp(density * mat_alpha * 0.42f, 0.01f, 0.22f);

            uint32_t puff_i = 0u;
            for (uint32_t iz = 0; iz < nz && puff_i < k_max_puffs_per_volume; ++iz) {
                for (uint32_t iy = 0; iy < ny && puff_i < k_max_puffs_per_volume; ++iy) {
                    for (uint32_t ix = 0; ix < nx && puff_i < k_max_puffs_per_volume; ++ix) {
                        const uint32_t seed = static_cast<uint32_t>(ent_idx) * 2654435761u ^ (puff_i++ * 2246822519u);
                        const glm::vec3 jitter(hash_unit(seed + 1u), hash_unit(seed + 2u), hash_unit(seed + 3u));
                        const glm::vec3 pos = vol_min + (glm::vec3(static_cast<float>(ix), static_cast<float>(iy),
                                                                   static_cast<float>(iz)) +
                                                         glm::mix(glm::vec3(0.15f), glm::vec3(0.85f), jitter)) *
                                                            cell;
                        const ClusterVisibility vis = resolve_cluster_and_sky3d(bsp, sky_cluster, pos);
                        const float col_t = hash_unit(seed + 4u);
                        const float size_jitter = 0.85f + 0.35f * hash_unit(seed + 5u);

                        SpriteInstanceMeta sm{};
                        sm.entity_id = k_invalid_index;
                        sm.material_index = mat_idx;
                        sm.origin = pos;
                        sm.color = glm::mix(col1, col2, col_t);
                        sm.alpha = puff_alpha;
                        sm.scale = size_jitter;
                        sm.hdr_color_scale = 0.45f;
                        sm.base_width = draw_width * 1.3f;
                        sm.base_height = draw_width * 1.3f;
                        sm.render_mode = 2; // Translucent alpha-blended mist
                        sm.initial_visible = true;
                        sm.is_3d_skybox = vis.is_3d_skybox;
                        sm.cluster = vis.cluster;
                        sm.drift_dir =
                            glm::normalize(glm::vec3(hash_unit(seed + 6u) - 0.5f, hash_unit(seed + 7u) - 0.5f, 0.7f));
                        sm.drift_speed = 0.12f + 0.10f * hash_unit(seed + 8u);
                        sm.drift_amplitude = std::max(8.0f, move_speed * 5.0f);
                        sm.drift_phase = hash_unit(seed + 9u) * 6.2831853f;
                        sm.rotation_speed = rot_speed * ((puff_i & 1u) != 0u ? 1.0f : -1.0f);
                        scene.sprites.push_back(sm);
                        scene.sprite_count += 1u;
                    }
                }
            }
        }

        // 7a3. Attach bioluminescent glow sprites to live npc_antlion_grub entities (EP2 CNPC_AntlionGrub::CreateGlow)
        {
            uint32_t grub_glow_mat = k_invalid_index;
            bool grub_glow_tried = false;
            for (size_t ent_idx = 0; ent_idx < bsp.entities.entities.size(); ++ent_idx) {
                const formats::Entity& ent = bsp.entities.entities[ent_idx];
                if (!util::equals_ignore_case(ent.class_name(), "npc_antlion_grub")) continue;
                const int32_t spawn_flags = ent.find_int("spawnflags").value_or(0);
                if ((spawn_flags & 2048) != 0) continue; // Template NPC

                if (!grub_glow_tried) {
                    grub_glow_tried = true;
                    bool skip_mat = false;
                    grub_glow_mat = ctx.get_or_load_material("materials/sprites/light_glow02_add.vmt", 0u, skip_mat);
                    if (skip_mat) grub_glow_mat = k_invalid_index;
                }
                if (grub_glow_mat == k_invalid_index) break;

                const glm::vec3 origin = ent.origin();
                const math::BasisVectors basis = math::qangle_to_basis(ent.angles());
                const glm::vec3 glow_pos = origin + basis.up * 5.0f - basis.forward * 10.0f;
                const ClusterVisibility vis = resolve_cluster_and_sky3d(bsp, sky_cluster, glow_pos);

                SpriteInstanceMeta sm{};
                sm.entity_id = k_invalid_index;
                sm.material_index = grub_glow_mat;
                sm.origin = glow_pos;
                sm.color = glm::vec3(0.95f, 0.98f, 0.68f);
                sm.alpha = 0.22f;
                sm.scale = 1.0f;
                sm.hdr_color_scale = 0.25f;
                sm.base_width = 84.0f;
                sm.base_height = 84.0f;
                sm.render_mode = 5; // Additive glow
                sm.initial_visible = true;
                sm.is_3d_skybox = vis.is_3d_skybox;
                sm.cluster = vis.cluster;
                scene.sprites.push_back(sm);
                scene.sprite_count += 1u;
            }
        }
    }

    // 7c. Build move_rope / keyframe_rope catenary cables (e.g. crane cables, power lines)
    {
        std::unordered_map<std::string, size_t> rope_nodes;
        for (size_t ent_idx = 0; ent_idx < bsp.entities.entities.size(); ++ent_idx) {
            const formats::Entity& ent = bsp.entities.entities[ent_idx];
            const std::string_view cls = ent.class_name();
            if (!util::equals_ignore_case(cls, "move_rope") && !util::equals_ignore_case(cls, "keyframe_rope")) {
                continue;
            }
            const std::string_view tn = ent.target_name();
            if (!tn.empty()) {
                rope_nodes.emplace(util::to_lower_ascii(tn), ent_idx);
            }
        }

        for (size_t ent_idx = 0; ent_idx < bsp.entities.entities.size(); ++ent_idx) {
            const formats::Entity& ent = bsp.entities.entities[ent_idx];
            const std::string_view cls = ent.class_name();
            if (!util::equals_ignore_case(cls, "move_rope") && !util::equals_ignore_case(cls, "keyframe_rope")) {
                continue;
            }
            const auto next_key = ent.find_string("NextKey");
            if (!next_key || next_key->empty()) continue;

            const auto next_it = rope_nodes.find(util::to_lower_ascii(*next_key));
            if (next_it == rope_nodes.end() || next_it->second == ent_idx) continue;

            const formats::Entity& end_ent = bsp.entities.entities[next_it->second];
            const bool dynamic_rope = !ent.find_string("parentname").value_or("").empty() ||
                                      !end_ent.find_string("parentname").value_or("").empty();
            const auto finite_float_or = [](const std::optional<float>& v, float fallback) noexcept {
                return (v && std::isfinite(*v)) ? *v : fallback;
            };
            const glm::vec3 p0 = ent.origin();
            const glm::vec3 p1 = end_ent.origin();
            if (!std::isfinite(p0.x) || !std::isfinite(p0.y) || !std::isfinite(p0.z) || !std::isfinite(p1.x) ||
                !std::isfinite(p1.y) || !std::isfinite(p1.z)) {
                continue;
            }
            const glm::vec3 chord = p1 - p0;
            const float chord_len = glm::length(chord);
            if (!std::isfinite(chord_len) || chord_len < 0.5f) continue;

            std::string mat_str(ent.find_string("RopeMaterial").value_or("cable/cable"));
            if (mat_str.empty()) mat_str = "cable/cable";
            mat_str = util::to_lower_ascii(mat_str);
            util::normalize_slashes_in_place(mat_str);
            if (!mat_str.starts_with("materials/")) mat_str.insert(0, "materials/");
            if (!mat_str.ends_with(".vmt")) mat_str.append(".vmt");

            bool skip_mat = false;
            const uint32_t mat_idx = ctx.get_or_load_material(mat_str, 0u, skip_mat);
            if (skip_mat || mat_idx == k_invalid_index) continue;

            const float width = std::clamp(finite_float_or(ent.find_float("Width"), 2.0f), 0.75f, 24.0f);
            // Enforce a small minimum radius so distant cables remain legible without shimmering away.
            const float radius = std::max(width * 0.5f, 1.35f);
            const float slack = std::clamp(finite_float_or(ent.find_float("Slack"), 0.0f), 0.0f, 512.0f);
            const float sag = std::min(slack * 0.35f, chord_len * 0.25f);
            const int32_t subdiv = std::clamp(ent.find_int("Subdiv").value_or(2), 0, 16);
            const uint32_t segs = physics::rope_node_count(subdiv) - 1u;
            const auto centerline = physics::initial_rope_points(p0, p1, slack, segs + 1u);
            const float tex_scale = std::clamp(finite_float_or(ent.find_float("TextureScale"), 1.0f), 0.1f, 8.0f);
            constexpr uint32_t k_sides = 4u;

            const glm::vec3 mid = 0.5f * (p0 + p1);
            const ClusterVisibility vis = resolve_cluster_and_sky3d(bsp, sky_cluster, mid);
            const std::array<glm::vec3, 6> ambient_cube = bsp.sample_ambient_cube(mid);

            const uint32_t v_base =
                static_cast<uint32_t>(dynamic_rope ? scene.skinned_vertices.size() : scene.prop_vertices.size());
            auto& indices = dynamic_rope ? scene.skinned_indices : scene.prop_indices;
            const uint32_t i_base = static_cast<uint32_t>(indices.size());
            formats::ParsedSkeleton rope_skeleton{};
            if (dynamic_rope) {
                rope_skeleton.model_path = "procedural_rope";
                rope_skeleton.bones.resize(segs + 1u);
            }

            glm::vec3 b_min(std::numeric_limits<float>::max());
            glm::vec3 b_max(std::numeric_limits<float>::lowest());

            float accum_len = 0.0f;
            glm::vec3 prev_pt = p0;
            for (uint32_t s = 0; s <= segs; ++s) {
                const float t = static_cast<float>(s) / static_cast<float>(segs);
                const glm::vec3 pt = centerline[s];
                if (dynamic_rope) {
                    auto& bone = rope_skeleton.bones[s];
                    bone.pos = pt;
                    bone.pose_to_bone[0].w = -pt.x;
                    bone.pose_to_bone[1].w = -pt.y;
                    bone.pose_to_bone[2].w = -pt.z;
                }
                if (s > 0u) accum_len += glm::length(pt - prev_pt);
                prev_pt = pt;

                // Analytic tangent of parabola p(t) = lerp(p0, p1, t) - (0, 0, 4*sag*t*(1-t))
                glm::vec3 tang = chord - glm::vec3(0.0f, 0.0f, 4.0f * sag * (1.0f - 2.0f * t));
                const float tang_len = glm::length(tang);
                tang = (tang_len > 1e-4f) ? (tang / tang_len) : glm::vec3(0.0f, 0.0f, -1.0f);

                const glm::vec3 ref_axis =
                    (std::abs(tang.z) < 0.9f) ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
                const glm::vec3 side_u = glm::normalize(glm::cross(ref_axis, tang));
                const glm::vec3 side_v = glm::cross(tang, side_u);

                const float v_coord = (accum_len / 64.0f) * tex_scale;
                for (uint32_t k = 0; k <= k_sides; ++k) {
                    const float ang =
                        (static_cast<float>(k) / static_cast<float>(k_sides)) * 6.28318530718f;
                    const glm::vec3 nrm = side_u * std::cos(ang) + side_v * std::sin(ang);
                    const glm::vec3 pos = pt + nrm * radius;
                    PropVertex pv{};
                    pv.position = pos;
                    pv.normal = nrm;
                    pv.uv = glm::vec2(static_cast<float>(k) / static_cast<float>(k_sides), v_coord);
                    pv.vertex_color = glm::vec3(k_rope_vertex_tint);
                    b_min = glm::min(b_min, pos);
                    b_max = glm::max(b_max, pos);
                    if (dynamic_rope) {
                        SkinnedVertex vertex{};
                        vertex.position = pv.position;
                        vertex.normal = pv.normal;
                        vertex.uv = pv.uv;
                        vertex.bone_indices[0] = s;
                        scene.skinned_vertices.push_back(vertex);
                    } else {
                        scene.prop_vertices.push_back(pv);
                    }
                }
            }

            const uint32_t stride = k_sides + 1u;
            for (uint32_t s = 0; s < segs; ++s) {
                for (uint32_t k = 0; k < k_sides; ++k) {
                    const uint32_t i00 = v_base + s * stride + k;
                    const uint32_t i10 = i00 + 1u;
                    const uint32_t i01 = i00 + stride;
                    const uint32_t i11 = i01 + 1u;
                    // Outward CCW winding: cross(side_v, tang) = +side_u = +nrm.
                    indices.push_back(i00);
                    indices.push_back(i11);
                    indices.push_back(i01);
                    indices.push_back(i00);
                    indices.push_back(i10);
                    indices.push_back(i11);
                }
            }

            PropBatch pb{};
            pb.first_index = i_base;
            pb.index_count = static_cast<uint32_t>(indices.size()) - i_base;
            pb.material_index = mat_idx;
            pb.pass_kind = scene.materials[mat_idx].pass_kind;
            pb.cluster = vis.cluster;
            pb.is_3d_skybox = vis.is_3d_skybox;
            pb.use_vhv = false;
            pb.is_skinned = dynamic_rope;
            pb.entity_id = dynamic_rope ? static_cast<uint32_t>(ent_idx) : k_invalid_index;
            if (dynamic_rope) {
                pb.skeleton_index = static_cast<uint32_t>(scene.skeletons.size());
                scene.skeletons.push_back(std::move(rope_skeleton));
                DynamicEntityMeta meta{};
                meta.entity_id = pb.entity_id;
                meta.is_rope = true;
                meta.skeleton_index = pb.skeleton_index;
                meta.local_mins = b_min;
                meta.local_maxs = b_max;
                meta.cluster = vis.cluster;
                meta.is_3d_skybox = vis.is_3d_skybox;
                scene.dynamic_entities.push_back(meta);
            }
            pb.bounds_min = b_min;
            pb.bounds_max = b_max;
            pb.sort_center = 0.5f * (b_min + b_max);
            pb.ambient_cube = ambient_cube;
            scene.prop_batches.push_back(pb);
        }
    }

    // 7c2. Resolve native Source effect entities (point_tesla, env_fire, env_steam, env_spark)
    // and map-referenced .pcf particle systems (info_particle_system).
    {
        bool has_any_effect = false;
        std::vector<std::string> requested_effects;
        std::unordered_set<std::string> requested_effect_set;

        for (const formats::Entity& ent : bsp.entities.entities) {
            const std::string_view cls = ent.class_name();
            if (util::equals_ignore_case(cls, "point_tesla") || util::equals_ignore_case(cls, "env_fire") ||
                util::equals_ignore_case(cls, "env_steam") || util::equals_ignore_case(cls, "env_spark")) {
                has_any_effect = true;
            } else if (util::equals_ignore_case(cls, "info_particle_system")) {
                has_any_effect = true;
                if (auto eff_sv = ent.find_string("effect_name"); eff_sv && !eff_sv->empty()) {
                    std::string lower_name = util::to_lower_ascii(*eff_sv);
                    if (requested_effect_set.insert(lower_name).second) {
                        requested_effects.push_back(std::move(lower_name));
                    }
                }
            }
        }

        if (has_any_effect) {
            auto try_load_effect_mat = [&](std::string_view path, bool all_frames = false) -> uint32_t {
                bool skip = false;
                const uint32_t idx = ctx.get_or_load_material(path, 0u, skip, /*quiet_missing=*/true, all_frames);
                return skip ? k_invalid_index : idx;
            };

            scene.effect_defaults.tesla_mat = try_load_effect_mat("materials/sprites/lgtning.vmt");
            scene.effect_defaults.fire_mat = try_load_effect_mat("materials/effects/fire_cloud1.vmt", true);
            if (scene.effect_defaults.fire_mat == k_invalid_index) {
                scene.effect_defaults.fire_mat = try_load_effect_mat("materials/sprites/flamelet1.vmt", true);
            }
            scene.effect_defaults.steam_mat = try_load_effect_mat("materials/particle/particle_smokegrenade.vmt", true);
            scene.effect_defaults.spark_mat = try_load_effect_mat("materials/effects/spark.vmt");

            for (size_t ent_idx = 0; ent_idx < bsp.entities.entities.size(); ++ent_idx) {
                const formats::Entity& ent = bsp.entities.entities[ent_idx];
                const std::string_view cls = ent.class_name();

                if (util::equals_ignore_case(cls, "point_tesla")) {
                    if (auto tex_sv = ent.find_string("texture"); tex_sv && !tex_sv->empty()) {
                        std::string mat_str = util::to_lower_ascii(*tex_sv);
                        util::normalize_slashes_in_place(mat_str);
                        if (mat_str.ends_with(".spr")) {
                            mat_str.resize(mat_str.size() - 4u);
                            mat_str.append(".vmt");
                        }
                        const uint32_t mat_idx = try_load_effect_mat(mat_str);
                        if (mat_idx != k_invalid_index) {
                            scene.tesla_entity_materials.push_back(
                                SceneEntityMaterial{ static_cast<uint32_t>(ent_idx), mat_idx });
                        }
                    }
                } else if (util::equals_ignore_case(cls, "env_steam") ||
                           util::equals_ignore_case(cls, "info_particle_system")) {
                    const glm::vec3 origin = ent.origin();
                    const std::array<glm::vec3, 6> cube = bsp.sample_ambient_cube(origin);
                    glm::vec3 avg(0.0f);
                    for (const glm::vec3& c : cube) {
                        avg += c;
                    }
                    avg /= 6.0f;
                    for (int ch = 0; ch < 3; ++ch) {
                        if (!std::isfinite(avg[ch])) avg[ch] = 0.5f;
                    }
                    avg = glm::clamp(avg, glm::vec3(0.08f), glm::vec3(2.0f));
                    scene.effect_ambients.push_back(SceneEffectAmbient{ static_cast<uint32_t>(ent_idx), avg });
                }
            }

            if (!requested_effects.empty()) {
                if (auto manifest_raw = vfs.read_file("particles/particles_manifest.txt"); manifest_raw) {
                    const std::string_view manifest_text(
                        reinterpret_cast<const char*>(manifest_raw->data.data()), manifest_raw->data.size());
                    if (auto manifest_res = formats::parse_particles_manifest(manifest_text); manifest_res) {
                        const auto& manifest_paths = *manifest_res;
                        std::vector<uint8_t> pcf_parsed(manifest_paths.size(), 0u);
                        std::unordered_map<std::string, formats::PcfSystemDef> parsed_defs;
                        std::unordered_set<std::string> visited_names;
                        std::vector<std::string> pending_names = std::move(requested_effects);

                        constexpr size_t k_max_resolved_systems = 512u;
                        auto emit_system = [&](const std::string& lower_key, std::vector<std::string>& next_pending) {
                            if (scene.particle_systems.size() >= k_max_resolved_systems) return;
                            auto def_it = parsed_defs.find(lower_key);
                            if (def_it == parsed_defs.end()) return;
                            if (!visited_names.insert(lower_key).second) return;

                            SceneParticleSystem sps{};
                            sps.def = def_it->second;
                            if (!sps.def.material.empty()) {
                                sps.material_index = try_load_effect_mat(sps.def.material, /*all_frames=*/true);
                            }
                            for (const auto& child : sps.def.children) {
                                if (child.name.empty()) continue;
                                std::string lower_child = util::to_lower_ascii(child.name);
                                if (visited_names.find(lower_child) == visited_names.end()) {
                                    next_pending.push_back(std::move(lower_child));
                                }
                            }
                            scene.particle_systems.push_back(std::move(sps));
                        };

                        while (!pending_names.empty() && scene.particle_systems.size() < k_max_resolved_systems) {
                            std::vector<std::string> next_pending;
                            std::vector<std::string> unresolved;
                            std::unordered_set<std::string> unresolved_set;

                            for (const std::string& name : pending_names) {
                                if (visited_names.find(name) != visited_names.end()) continue;
                                if (parsed_defs.find(name) != parsed_defs.end()) {
                                    emit_system(name, next_pending);
                                } else if (unresolved_set.insert(name).second) {
                                    unresolved.push_back(name);
                                }
                            }

                            if (!unresolved.empty()) {
                                for (size_t pi = 0; pi < manifest_paths.size(); ++pi) {
                                    if (pcf_parsed[pi] != 0u) continue;
                                    auto pcf_raw = vfs.read_file(manifest_paths[pi]);
                                    if (!pcf_raw) {
                                        pcf_parsed[pi] = 1u;
                                        continue;
                                    }
                                    if (!formats::pcf_buffer_contains_any_name(pcf_raw->data, unresolved)) {
                                        continue;
                                    }
                                    pcf_parsed[pi] = 1u;
                                    auto parsed = formats::parse_pcf(pcf_raw->data);
                                    if (!parsed) {
                                        log::warn("Failed to parse PCF '{}': {}", manifest_paths[pi],
                                                  parsed.error().message);
                                        continue;
                                    }
                                    for (auto& sys : parsed->systems) {
                                        std::string lower_sys = util::to_lower_ascii(sys.name);
                                        if (!lower_sys.empty()) {
                                            parsed_defs.emplace(std::move(lower_sys), std::move(sys));
                                        }
                                    }
                                }

                                for (const std::string& name : unresolved) {
                                    if (parsed_defs.find(name) != parsed_defs.end()) {
                                        emit_system(name, next_pending);
                                    } else {
                                        visited_names.insert(name);
                                    }
                                }
                            }

                            pending_names = std::move(next_pending);
                        }
                    }
                }
            }
        }
    }

    // 7d. Finish any deferred parallel VTF/cubemap reads & decodes (also populates sprite base sizes).
    ctx.flush_pending_textures();

    // Populate particle system frame counts from decoded/inspected VTF headers.
    for (auto& ps : scene.particle_systems) {
        ps.frame_count = 1u;
        if (ps.material_index != k_invalid_index && ps.material_index < scene.materials.size()) {
            const uint32_t base_idx = scene.materials[ps.material_index].base_texture_idx;
            if (base_idx != k_invalid_index && base_idx < scene.textures.size()) {
                const uint16_t frames = scene.textures[base_idx].texture.header.frames;
                if (frames > 0u) {
                    ps.frame_count = static_cast<uint32_t>(frames);
                }
            }
        }
    }
    build_collision(bsp, vfs, scene, ctx.pool);
    build_cubemap_probes(scene, options.solid_world_bvh);

    // 8. Load M10 navigation nodegraph (.ain from VFS, or fallback from BSP info_node* entities)
    {
        auto ain_res = formats::load_ain_from_vfs(vfs, map_name);
        if (ain_res) {
            scene.nav_graph = std::move(*ain_res);
            log::info("Loaded AIN nodegraph for '{}': {} nodes, {} links (v{}, mapRev={})", scene.map_name,
                      scene.nav_graph.nodes.size(), scene.nav_graph.links.size(), scene.nav_graph.version,
                      scene.nav_graph.map_version);
        } else {
            scene.nav_graph = formats::build_fallback_ain_from_entities(bsp.entities);
            if (!scene.nav_graph.empty()) {
                log::info("Built fallback entity nodegraph for '{}': {} nodes, {} links", scene.map_name,
                          scene.nav_graph.nodes.size(), scene.nav_graph.links.size());
            }
        }
    }

    log::info("Built WorldScene '{}': verts={}, tris={}, batches={}, bumpedFaces={}, waterBatches={}, cubemaps={}, "
              "sprites={}, npcs={}, navNodes={}, props={} (vhv={}, batches={}), mats={}, textures={}, lightmap={}x{} "
              "({} faces)",
              scene.map_name, scene.vertices.size(), scene.indices.size() / 3u, scene.batches.size(),
              scene.bumped_lightmap_face_count, scene.water_batch_count, scene.cubemap_count, scene.sprite_count,
              scene.npc_count, scene.nav_graph.nodes.size(), scene.static_prop_count, scene.static_prop_vhv_count,
              scene.prop_batches.size(), scene.materials.size(), scene.textures.size(), scene.lightmap_atlas.width,
              scene.lightmap_atlas.height, scene.lightmap_atlas.packed_face_count);

    return scene;
}

Result<WorldScene> load_world_scene_from_vfs(vfs::FileSystem& vfs, std::string_view map_name_or_path,
                                             const SceneBuildOptions& options) {

    const std::string map_path = util::normalize_map_virtual_path(map_name_or_path, false);

    auto raw_bsp = vfs.read_file(map_path);
    if (!raw_bsp) return std::unexpected(raw_bsp.error());

    auto bsp_res = formats::parse_bsp(raw_bsp->data);
    if (!bsp_res) return std::unexpected(bsp_res.error());

    bool pak_mounted = false;
    auto pak_res = formats::extract_bsp_pakfile(raw_bsp->data);
    if (pak_res && !pak_res->empty()) {
        if (auto m = vfs.mount_pakfile(std::move(*pak_res)); !m) {
            return std::unexpected(m.error());
        }
        pak_mounted = true;
    } else {
        vfs.unmount_pakfile();
    }

    // Release raw BSP bytes before building textures, lightmaps, and props.
    std::vector<std::byte>().swap(raw_bsp->data);

    auto scene_res = build_world_scene(*bsp_res, vfs, map_name_or_path, options);
    if (!scene_res && pak_mounted) {
        vfs.unmount_pakfile();
    }
    return scene_res;
}

} // namespace slw::scene
