#include "slw/scene/scene_ir.hpp"
#include "slw/core/simd.hpp"
#include "slw/core/string_util.hpp"
#include "slw/core/triangle_bvh.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace slw::scene {

namespace {

// VBSP patches materials to reference maps/<map>/cX_Y_Z[.hdr].vtf directly.
// These captures need the same treatment as runtime nearest-probe selections.
std::optional<glm::vec3> capture_origin(std::string_view path, std::string_view prefix) {
    if (!util::starts_with_ignore_case(path, prefix) || !util::ends_with_ignore_case(path, ".vtf") ||
        path.size() <= prefix.size() + 4)
        return std::nullopt;
    path.remove_prefix(prefix.size());
    path.remove_suffix(4);
    if (util::ends_with_ignore_case(path, ".hdr")) path.remove_suffix(4);
    glm::vec3 origin{};
    for (int axis = 0; axis < 3; ++axis) {
        const auto sep = path.find('_');
        if ((sep == path.npos) != (axis == 2)) return std::nullopt;
        const auto coord = util::parse_int(path.substr(0, sep));
        if (!coord || *coord < -32768 || *coord > 32768) return std::nullopt;
        origin[axis] = static_cast<float>(*coord);
        if (axis < 2) path.remove_prefix(sep + 1);
    }
    return origin;
}

float measure_face(const geometry::TriangleBvh& bvh, const glm::vec3& origin, int axis, float sign, float fallback) {
    if (bvh.empty()) return fallback;
    // A narrow fan rejects isolated obstructions and small holes. Use the
    // axial distance, so all five samples agree on an axis-aligned wall.
    constexpr float k_range = 4096.0f;
    std::array<float, 5> distances{};
    size_t count = 0;
    for (int i = 0; i < 5; ++i) {
        glm::vec3 dir(0.0f);
        dir[axis] = sign;
        if (i != 0) dir[(axis + (i <= 2 ? 1 : 2)) % 3] = (i % 2 ? 0.1f : -0.1f);
        if (auto hit = bvh.trace_segment(origin, origin + k_range * dir); hit && hit->t * k_range >= 1.0f)
            distances[count++] = hit->t * k_range;
    }
    if (count < 3) return fallback;
    std::sort(distances.begin(), distances.begin() + static_cast<ptrdiff_t>(count));
    return distances[count / 2];
}

glm::vec4 normalize_plane(const glm::vec4& p) noexcept {
    const float len = glm::length(glm::vec3(p));
    if (len < 1e-8f) return glm::vec4(0.0f);
    return p / len;
}

} // namespace

FrustumPlanes FrustumPlanes::from_view_proj_vulkan_zo(const glm::mat4& vp) noexcept {
    // GLM matrices are column-major: row i is (vp[0][i], vp[1][i], vp[2][i], vp[3][i]).
    const glm::vec4 row0(vp[0][0], vp[1][0], vp[2][0], vp[3][0]);
    const glm::vec4 row1(vp[0][1], vp[1][1], vp[2][1], vp[3][1]);
    const glm::vec4 row2(vp[0][2], vp[1][2], vp[2][2], vp[3][2]);
    const glm::vec4 row3(vp[0][3], vp[1][3], vp[2][3], vp[3][3]);

    FrustumPlanes f{};
    f.planes[0] = normalize_plane(row3 + row0); // Left:   x >= -w
    f.planes[1] = normalize_plane(row3 - row0); // Right:  x <=  w
    f.planes[2] = normalize_plane(row3 + row1); // Bottom: y >= -w
    f.planes[3] = normalize_plane(row3 - row1); // Top:    y <=  w
    f.planes[4] = normalize_plane(row2);        // Near:   z >=  0 (Vulkan ZO)
    f.planes[5] = normalize_plane(row3 - row2); // Far:    z <=  w
    return f;
}

bool FrustumPlanes::intersects_aabb(const glm::vec3& b_min, const glm::vec3& b_max) const noexcept {
#if SLW_ARCH_X86_64
    const __m128 v_min = _mm_set_ps(1.0f, b_min.z, b_min.y, b_min.x);
    const __m128 v_max = _mm_set_ps(1.0f, b_max.z, b_max.y, b_max.x);
    const __m128 zero = _mm_setzero_ps();
    for (const glm::vec4& p : planes) {
        const __m128 vp = _mm_loadu_ps(&p.x);
        const __m128 mask = _mm_cmpge_ps(vp, zero);
        const __m128 pv = _mm_or_ps(_mm_and_ps(mask, v_max), _mm_andnot_ps(mask, v_min));
        const __m128 prod = _mm_mul_ps(vp, pv);
        const __m128 sh1 = _mm_shuffle_ps(prod, prod, _MM_SHUFFLE(2, 3, 0, 1));
        const __m128 s1 = _mm_add_ps(prod, sh1);
        const __m128 sh2 = _mm_shuffle_ps(s1, s1, _MM_SHUFFLE(1, 0, 3, 2));
        if (_mm_cvtss_f32(_mm_add_ss(s1, sh2)) < 0.0f) {
            return false;
        }
    }
    return true;
#else
    for (const glm::vec4& p : planes) {
        const glm::vec3 positive_vertex((p.x >= 0.0f) ? b_max.x : b_min.x, (p.y >= 0.0f) ? b_max.y : b_min.y,
                                        (p.z >= 0.0f) ? b_max.z : b_min.z);
        if (glm::dot(glm::vec3(p), positive_vertex) + p.w < 0.0f) {
            return false;
        }
    }
    return true;
#endif
}

namespace {

#if SLW_ARCH_X86_64
SLW_SIMD_TARGET("avx2")
void cull_frustum_avx2(const FrustumCullSoa& soa, const FrustumPlanes& frustum, size_t chunks,
                       std::vector<uint8_t>& out_bits) noexcept {
    __m256 pnx[6], pny[6], pnz[6], pw[6];
    for (size_t p = 0; p < 6; ++p) {
        pnx[p] = _mm256_set1_ps(frustum.planes[p].x);
        pny[p] = _mm256_set1_ps(frustum.planes[p].y);
        pnz[p] = _mm256_set1_ps(frustum.planes[p].z);
        pw[p] = _mm256_set1_ps(frustum.planes[p].w);
    }
    const __m256 zero = _mm256_setzero_ps();
    for (size_t c = 0; c < chunks; ++c) {
        const size_t i = c << 3u;
        const __m256 minx = _mm256_loadu_ps(soa.min_x.data() + i);
        const __m256 miny = _mm256_loadu_ps(soa.min_y.data() + i);
        const __m256 minz = _mm256_loadu_ps(soa.min_z.data() + i);
        const __m256 maxx = _mm256_loadu_ps(soa.max_x.data() + i);
        const __m256 maxy = _mm256_loadu_ps(soa.max_y.data() + i);
        const __m256 maxz = _mm256_loadu_ps(soa.max_z.data() + i);
        int mask = 0xFF;
        for (size_t p = 0; p < 6 && mask != 0; ++p) {
            const __m256 px = _mm256_blendv_ps(minx, maxx, _mm256_cmp_ps(pnx[p], zero, _CMP_GE_OQ));
            const __m256 py = _mm256_blendv_ps(miny, maxy, _mm256_cmp_ps(pny[p], zero, _CMP_GE_OQ));
            const __m256 pz = _mm256_blendv_ps(minz, maxz, _mm256_cmp_ps(pnz[p], zero, _CMP_GE_OQ));
            const __m256 dist = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(pnx[p], px), _mm256_mul_ps(pny[p], py)),
                _mm256_add_ps(_mm256_mul_ps(pnz[p], pz), pw[p]));
            // Exact parity with `if (dist < 0.0f) return false;` (NaN stays visible).
            mask &= ~_mm256_movemask_ps(_mm256_cmp_ps(dist, zero, _CMP_LT_OQ));
        }
        out_bits[c] = static_cast<uint8_t>(mask);
    }
}

void cull_frustum_sse2(const FrustumCullSoa& soa, const FrustumPlanes& frustum, size_t chunks,
                       std::vector<uint8_t>& out_bits) noexcept {
    __m128 pnx[6], pny[6], pnz[6], pw[6];
    for (size_t p = 0; p < 6; ++p) {
        pnx[p] = _mm_set1_ps(frustum.planes[p].x);
        pny[p] = _mm_set1_ps(frustum.planes[p].y);
        pnz[p] = _mm_set1_ps(frustum.planes[p].z);
        pw[p] = _mm_set1_ps(frustum.planes[p].w);
    }
    const __m128 zero = _mm_setzero_ps();
    for (size_t c = 0; c < chunks; ++c) {
        const size_t base = c << 3u;
        int byte_mask = 0;
        for (int half = 0; half < 2; ++half) {
            const size_t i = base + static_cast<size_t>(half) * 4u;
            const __m128 minx = _mm_loadu_ps(soa.min_x.data() + i);
            const __m128 miny = _mm_loadu_ps(soa.min_y.data() + i);
            const __m128 minz = _mm_loadu_ps(soa.min_z.data() + i);
            const __m128 maxx = _mm_loadu_ps(soa.max_x.data() + i);
            const __m128 maxy = _mm_loadu_ps(soa.max_y.data() + i);
            const __m128 maxz = _mm_loadu_ps(soa.max_z.data() + i);
            int m = 0xF;
            for (size_t p = 0; p < 6 && m != 0; ++p) {
                const __m128 sx = _mm_cmpge_ps(pnx[p], zero);
                const __m128 sy = _mm_cmpge_ps(pny[p], zero);
                const __m128 sz = _mm_cmpge_ps(pnz[p], zero);
                const __m128 px = _mm_or_ps(_mm_and_ps(sx, maxx), _mm_andnot_ps(sx, minx));
                const __m128 py = _mm_or_ps(_mm_and_ps(sy, maxy), _mm_andnot_ps(sy, miny));
                const __m128 pz = _mm_or_ps(_mm_and_ps(sz, maxz), _mm_andnot_ps(sz, minz));
                const __m128 dist = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(pnx[p], px), _mm_mul_ps(pny[p], py)),
                    _mm_add_ps(_mm_mul_ps(pnz[p], pz), pw[p]));
                // Exact parity with `if (dist < 0.0f) return false;` (NaN stays visible).
                m &= ~_mm_movemask_ps(_mm_cmplt_ps(dist, zero));
            }
            byte_mask |= (m << (half * 4));
        }
        out_bits[c] = static_cast<uint8_t>(byte_mask);
    }
}
#endif

} // namespace

void FrustumCullSoa::cull(const FrustumPlanes& frustum, std::vector<uint8_t>& out_bits) const {
    const size_t n = count;
    const size_t chunks = (n + 7u) >> 3u;
    out_bits.resize(chunks);
    if (n == 0) return;

#if SLW_ARCH_X86_64
    if (simd::get_cpu_features().avx2) {
        cull_frustum_avx2(*this, frustum, chunks, out_bits);
    } else {
        cull_frustum_sse2(*this, frustum, chunks, out_bits);
    }
#else
    for (size_t c = 0; c < chunks; ++c) {
        const size_t base = c << 3u;
        uint8_t byte_mask = 0;
        for (size_t lane = 0; lane < 8u && (base + lane) < n; ++lane) {
            const size_t i = base + lane;
            const glm::vec3 b_min(min_x[i], min_y[i], min_z[i]);
            const glm::vec3 b_max(max_x[i], max_y[i], max_z[i]);
            if (frustum.intersects_aabb(b_min, b_max)) {
                byte_mask |= static_cast<uint8_t>(1u << lane);
            }
        }
        out_bits[c] = byte_mask;
    }
#endif

    // Mask off any trailing padding lanes in the final chunk.
    const size_t tail = n & 7u;
    if (tail != 0u) {
        out_bits[chunks - 1u] &= static_cast<uint8_t>((1u << tail) - 1u);
    }
}

int32_t WorldScene::find_cluster_for_point(const glm::vec3& world_point) const noexcept {
    if (leaf_clusters.empty()) return -1;

    int32_t node_idx = world_head_node;
    const size_t max_steps = bsp_nodes.size() + 1u;
    size_t steps = 0;

    while (node_idx >= 0) {
        if (steps++ >= max_steps || static_cast<size_t>(node_idx) >= bsp_nodes.size()) {
            return -1;
        }
        const formats::BspNode& node = bsp_nodes[static_cast<size_t>(node_idx)];
        if (node.plane_num < 0 || static_cast<size_t>(node.plane_num) >= bsp_planes.size()) {
            return -1;
        }
        const formats::BspPlane& plane = bsp_planes[static_cast<size_t>(node.plane_num)];
        const float d = glm::dot(world_point, plane.normal) - plane.dist;
        node_idx = (d >= 0.0f) ? node.children[0] : node.children[1];
    }

    const int32_t leaf_idx = -(node_idx + 1);
    if (leaf_idx < 0 || static_cast<size_t>(leaf_idx) >= leaf_clusters.size()) {
        return -1;
    }
    return leaf_clusters[static_cast<size_t>(leaf_idx)];
}

VisibleBatchLists WorldScene::collect_visible_batches(const glm::vec3& camera_pos, const FrustumPlanes& world_frustum,
                                                      const FrustumPlanes* sky3d_frustum) const {

    VisibleBatchLists out{};
    const int32_t viewer_cluster = find_cluster_for_point(camera_pos);

    for (uint32_t i = 0; i < static_cast<uint32_t>(batches.size()); ++i) {
        const DrawBatch& b = batches[i];
        if (b.index_count == 0 || b.entity_id != k_invalid_index) continue;

        if (b.is_3d_skybox) {
            if (!skybox_3d.has_value()) continue;
            if (sky3d_frustum != nullptr && !sky3d_frustum->intersects_aabb(b.bounds_min, b.bounds_max)) {
                continue;
            }
            switch (b.pass_kind) {
            case RenderPassKind::Opaque:
                out.sky3d_opaque.push_back(i);
                break;
            case RenderPassKind::AlphaTest:
                out.sky3d_alpha_test.push_back(i);
                break;
            case RenderPassKind::Translucent:
                out.sky3d_translucent.push_back(i);
                break;
            }
            continue;
        }

        if (b.cluster >= 0 && viewer_cluster >= 0 && !visibility.is_cluster_visible(viewer_cluster, b.cluster)) {
            continue;
        }
        if (!world_frustum.intersects_aabb(b.bounds_min, b.bounds_max)) {
            continue;
        }

        switch (b.pass_kind) {
        case RenderPassKind::Opaque:
            out.world_opaque.push_back(i);
            break;
        case RenderPassKind::AlphaTest:
            out.world_alpha_test.push_back(i);
            break;
        case RenderPassKind::Translucent:
            out.world_translucent.push_back(i);
            break;
        }
    }

    auto sort_back_to_front = [&](std::vector<uint32_t>& list, const glm::vec3& ref_pos) {
        std::sort(list.begin(), list.end(), [&](uint32_t ia, uint32_t ib) {
            const glm::vec3 da = batches[ia].sort_center - ref_pos;
            const glm::vec3 db = batches[ib].sort_center - ref_pos;
            return glm::dot(da, da) > glm::dot(db, db);
        });
    };

    sort_back_to_front(out.world_translucent, camera_pos);
    if (skybox_3d.has_value()) {
        const float safe_scale = (skybox_3d->scale > 1e-3f) ? skybox_3d->scale : 16.0f;
        const glm::vec3 sky_cam_pos = skybox_3d->origin + (camera_pos / safe_scale);
        sort_back_to_front(out.sky3d_translucent, sky_cam_pos);
    }

    return out;
}

void build_solid_world_bvh(const WorldScene& scene, geometry::TriangleBvh& bvh,
                           std::span<const uint16_t> material_surfaces) {
    std::vector<glm::vec3> positions;
    std::vector<uint32_t> indices;
    std::vector<uint16_t> tri_surfaces;
    extract_solid_world_triangles(scene, positions, indices, material_surfaces,
                                  material_surfaces.empty() ? nullptr : &tri_surfaces);
    bvh.build(positions, indices, tri_surfaces);
}

void build_cubemap_probes(WorldScene& scene, geometry::TriangleBvh* solid_world_bvh) {
    scene.cubemap_probes.clear();
    const auto stem = util::strip_map_path_to_stem(scene.map_name);
    const std::string prefix = "materials/maps/" + std::string(stem.substr(stem.find_last_of("/\\") + 1)) + "/c";
    for (uint32_t i = 0; i < scene.textures.size(); ++i) {
        const auto& tex = scene.textures[i];
        if (!tex.is_cubemap) continue;
        if (auto origin = capture_origin(tex.vtf_path, prefix))
            scene.cubemap_probes.push_back(CubemapProbe{ .origin = *origin, .texture_idx = i });
    }
    if (scene.cubemap_probes.empty() && !solid_world_bvh) return;
    geometry::TriangleBvh scratch;
    auto& bvh = solid_world_bvh ? *solid_world_bvh : scratch;
    build_solid_world_bvh(scene, bvh);

    // Compiled maps often omit the original env_cubemap entities entirely.
    if (scene.cubemap_origins.empty()) {
        for (const auto& probe : scene.cubemap_probes)
            scene.cubemap_origins.push_back(probe.origin);
    }

    for (auto& probe : scene.cubemap_probes) {
        float nearest = 1024.0f;
        for (const auto& other : scene.cubemap_origins) {
            const float d = glm::distance(other, probe.origin);
            if (d > 16.0f && d < nearest) nearest = d;
        }
        const float half = std::clamp(nearest * 0.75f, 160.0f, 1024.0f);
        for (int axis = 0; axis < 3; ++axis) {
            const float fallback = axis == 2 ? half * 0.55f : half;
            probe.box_min[axis] = probe.origin[axis] - measure_face(bvh, probe.origin, axis, -1.0f, fallback);
            probe.box_max[axis] = probe.origin[axis] + measure_face(bvh, probe.origin, axis, 1.0f, fallback);
        }
    }
}

void extract_solid_world_triangles(const WorldScene& scene, std::vector<glm::vec3>& out_positions,
                                   std::vector<uint32_t>& out_indices, std::span<const uint16_t> material_surfaces,
                                   std::vector<uint16_t>* out_tri_surfaces) {
    out_positions.clear();
    out_indices.clear();
    if (out_tri_surfaces) out_tri_surfaces->clear();
    if (scene.vertices.empty() || scene.indices.empty()) return;

    out_positions.resize(scene.vertices.size());
    for (size_t i = 0; i < scene.vertices.size(); ++i) {
        out_positions[i] = scene.vertices[i].position;
    }

    size_t est_indices = 0;
    for (const DrawBatch& b : scene.batches) {
        if (b.entity_id != k_invalid_index || b.is_3d_skybox || b.is_water ||
            b.pass_kind == RenderPassKind::Translucent) {
            continue;
        }
        est_indices += b.index_count;
    }
    out_indices.reserve(est_indices);
    if (out_tri_surfaces && !material_surfaces.empty()) {
        out_tri_surfaces->reserve(est_indices / 3u);
    }

    for (const DrawBatch& b : scene.batches) {
        if (b.entity_id != k_invalid_index || b.is_3d_skybox || b.is_water ||
            b.pass_kind == RenderPassKind::Translucent) {
            continue;
        }
        const size_t start = b.first_index;
        const size_t end = std::min<size_t>(start + b.index_count, scene.indices.size());
        const size_t tri_count = (end > start) ? ((end - start) / 3u) : 0u;
        const size_t clamped_end = start + tri_count * 3u;
        for (size_t k = start; k < clamped_end; ++k) {
            out_indices.push_back(scene.indices[k]);
        }
        if (out_tri_surfaces && !material_surfaces.empty() && tri_count > 0u) {
            const uint16_t surf = (b.material_index < material_surfaces.size()) ? material_surfaces[b.material_index] : 0u;
            out_tri_surfaces->insert(out_tri_surfaces->end(), tri_count, surf);
        }
    }
}

} // namespace slw::scene
