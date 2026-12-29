#include "scene_builder_internal.hpp"
#include "slw/core/binary_reader.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/mdl.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace slw::scene::detail {

void build_static_props(BuilderContext& ctx, int32_t sky_cluster) {
    const formats::BspFile& bsp = ctx.bsp;
    const vfs::FileSystem& vfs = ctx.vfs;
    WorldScene& scene = ctx.scene;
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
}

void build_dynamic_props_and_npcs(BuilderContext& ctx, int32_t sky_cluster) {
    const formats::BspFile& bsp = ctx.bsp;
    const vfs::FileSystem& vfs = ctx.vfs;
    WorldScene& scene = ctx.scene;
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
}

} // namespace slw::scene::detail
