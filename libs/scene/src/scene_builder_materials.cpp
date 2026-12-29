#include "scene_builder_internal.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/scene/roughness_synth.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace slw::scene::detail {

uint32_t BuilderContext::get_or_load_texture(const std::string& vtf_path, bool want_srgb, bool decode_all_frames) {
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

uint32_t BuilderContext::get_or_load_cubemap(std::string_view env_map_name) {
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

void BuilderContext::flush_pending_textures() {
    if (!pending_textures.empty() && pool != nullptr) {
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
                clear_if_failed(mat.roughness_texture_idx);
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
                    const uint32_t end_idx = std::min<uint32_t>(batch.first_index + batch.index_count,
                                                                static_cast<uint32_t>(scene.indices.size()));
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

    if (options.decode_textures) {
        auto decoded_tex = [&](uint32_t idx) -> const formats::VtfTexture* {
            if (idx == k_invalid_index || idx >= scene.textures.size()) return nullptr;
            const auto& st = scene.textures[idx];
            return st.decoded ? &st.texture : nullptr;
        };

        struct SynthJob {
            size_t mat_index = 0;
            RoughnessSynthInputs inputs{};
        };
        std::vector<SynthJob> jobs;
        jobs.reserve(scene.materials.size());

        for (size_t mi = 0; mi < scene.materials.size(); ++mi) {
            const auto& sm = scene.materials[mi];
            if (sm.roughness_texture_idx != k_invalid_index) continue;
            if (sm.pass_kind == RenderPassKind::Translucent) continue;
            if (!sm.wants_nearest_cubemap && sm.env_map_cubemap_idx == k_invalid_index) continue;

            RoughnessSynthInputs in{};
            in.base_roughness = sm.base_roughness;
            in.phong = sm.phong;
            in.phong_exponent = sm.phong_exponent;
            in.base_alpha_env_map_mask = sm.base_alpha_env_map_mask;
            in.normal_map_alpha_env_map_mask = sm.normal_map_alpha_env_map_mask;
            in.bump_is_ssbump = sm.ss_bump;
            in.base_tex = decoded_tex(sm.base_texture_idx);
            in.bump_tex = decoded_tex(sm.bump_texture_idx);
            if (in.bump_tex == nullptr) {
                in.bump_tex = decoded_tex(sm.normal_texture_idx);
            }
            in.env_mask_tex = decoded_tex(sm.env_map_mask_idx);
            in.phong_exp_tex = decoded_tex(sm.phong_exponent_idx);

            if (material_needs_roughness_map(in)) {
                jobs.push_back(SynthJob{ mi, in });
            }
        }

        if (!jobs.empty()) {
            std::vector<formats::VtfTexture> synth_outputs(jobs.size());
            if (pool != nullptr && jobs.size() > 1u) {
                pool->parallel_for(static_cast<uint32_t>(jobs.size()), 1u, JobPriority::High,
                                   [&](uint32_t begin, uint32_t end) {
                                       for (uint32_t i = begin; i < end; ++i) {
                                           synth_outputs[i] = synthesize_roughness_map(jobs[i].inputs);
                                       }
                                   });
            } else {
                for (size_t i = 0; i < jobs.size(); ++i) {
                    synth_outputs[i] = synthesize_roughness_map(jobs[i].inputs);
                }
            }

            // Append deterministically on the calling thread after all worker reads complete.
            for (size_t i = 0; i < jobs.size(); ++i) {
                if (synth_outputs[i].slices.empty() || synth_outputs[i].pixel_data.empty()) continue;
                auto& sm = scene.materials[jobs[i].mat_index];
                SceneTexture st{};
                st.vtf_path = sm.vmt_path + "#roughness";
                st.is_srgb = false;
                st.is_cubemap = false;
                st.decoded = true;
                st.texture = std::move(synth_outputs[i]);
                const uint32_t tex_idx = static_cast<uint32_t>(scene.textures.size());
                scene.textures.push_back(std::move(st));
                sm.roughness_texture_idx = tex_idx;
            }
        }
    }
}

void BuilderContext::find_nearest_two_cubemaps(const glm::vec3& pos, uint32_t& out_idx1, uint32_t& out_idx2, float& out_blend) {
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

uint32_t BuilderContext::find_nearest_cubemap(const glm::vec3& pos) {
    uint32_t i1 = k_invalid_index;
    uint32_t i2 = k_invalid_index;
    float b = 0.0f;
    find_nearest_two_cubemaps(pos, i1, i2, b);
    return i1;
}

uint32_t BuilderContext::get_or_load_material(std::string_view raw_mat_name, uint32_t tex_info_flags, bool& out_skip_face,
                                              bool quiet_missing, bool force_all_frames) {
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
    sm.base_roughness = derive_base_roughness(vmt);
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


void BuilderContext::resolve_2d_skybox() {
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

} // namespace slw::scene::detail
