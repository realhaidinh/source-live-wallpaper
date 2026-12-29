#include "scene_builder_internal.hpp"
#include "slw/core/binary_reader.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/pcf.hpp"
#include "slw/physics/rope.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace slw::scene::detail {

void build_sprites_and_effects(BuilderContext& ctx, int32_t sky_cluster) {
    const formats::BspFile& bsp = ctx.bsp;
    const vfs::FileSystem& vfs = ctx.vfs;
    WorldScene& scene = ctx.scene;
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
}

} // namespace slw::scene::detail
