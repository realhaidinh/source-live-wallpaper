#include "scene_builder_internal.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace slw::scene::detail {

std::optional<BuilderContext::PackedLmRef> BuilderContext::pack_face_lightmap(const formats::BspFace& face, uint32_t tex_info_flags,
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

void BuilderContext::append_triangle_raw(BatchAccumulator& acc, uint32_t i0, uint32_t i1, uint32_t i2, bool flip_winding) {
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

void BuilderContext::append_triangle(BatchAccumulator& acc, uint32_t i0, uint32_t i1, uint32_t i2,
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

void BuilderContext::emit_face(size_t face_idx, const formats::BspFace& face, int32_t cluster, bool is_3d_skybox,
               const glm::vec3& brush_origin, const glm::mat3& brush_rot, bool has_brush_transform,
               uint32_t entity_id) {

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


void build_world_geometry(BuilderContext& ctx, int32_t sky_cluster, const std::vector<int32_t>& face_cluster) {
    const formats::BspFile& bsp = ctx.bsp;
    WorldScene& scene = ctx.scene;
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
}

} // namespace slw::scene::detail
