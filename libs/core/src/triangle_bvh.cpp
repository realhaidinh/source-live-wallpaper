#include "slw/core/triangle_bvh.hpp"
#include "slw/core/simd.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace slw::geometry {

namespace {

inline constexpr uint32_t k_max_leaf_tris = 4u;
inline constexpr uint32_t k_max_bvh_depth = 48u;
inline constexpr uint32_t k_max_bvh_stack = 64u;
inline constexpr uint32_t k_leaf_bit = 1u << 31;
inline constexpr float k_ground_normal_z = 0.55f;
inline constexpr uint32_t k_sah_levels = 8;

[[nodiscard]] bool intersect_ray_aabb(const glm::vec3& origin, const glm::vec3& inv_dir, float t_max,
                                      const glm::vec3& b_min, const glm::vec3& b_max, float& out_t_min) noexcept {
    const float tx1 = (b_min.x - origin.x) * inv_dir.x;
    const float tx2 = (b_max.x - origin.x) * inv_dir.x;
    float tmin = std::min(tx1, tx2);
    float tmax = std::max(tx1, tx2);

    const float ty1 = (b_min.y - origin.y) * inv_dir.y;
    const float ty2 = (b_max.y - origin.y) * inv_dir.y;
    tmin = std::max(tmin, std::min(ty1, ty2));
    tmax = std::min(tmax, std::max(ty1, ty2));

    const float tz1 = (b_min.z - origin.z) * inv_dir.z;
    const float tz2 = (b_max.z - origin.z) * inv_dir.z;
    tmin = std::max(tmin, std::min(tz1, tz2));
    tmax = std::min(tmax, std::max(tz1, tz2));

    out_t_min = tmin;
    return tmax >= std::max(0.0f, tmin) && tmin <= t_max;
}

} // namespace

struct TriangleBvh::BuildTri {
    glm::vec3 centroid;
    glm::vec3 b_min;
    glm::vec3 b_max;
    glm::vec3 normal;
    size_t first_index;
};

void TriangleBvh::clear() {
    m_ground_nodes.clear();
    m_surfaces.clear();
    m_tris.clear();
    m_nodes.clear();
}

void TriangleBvh::build(std::span<const glm::vec3> positions, std::span<const uint32_t> indices) {
    build(positions, indices, {});
}

void TriangleBvh::build(std::span<const glm::vec3> positions, std::span<const uint32_t> indices,
                        std::span<const uint16_t> tri_surfaces) {
    clear();
    const size_t tri_count = indices.size() / 3u;
    if (tri_count == 0u || positions.empty()) return;

    std::vector<BuildTri> triangles;
    triangles.reserve(tri_count);
    for (size_t i = 0; i + 2u < indices.size(); i += 3u) {
        const uint32_t i0 = indices[i];
        const uint32_t i1 = indices[i + 1u];
        const uint32_t i2 = indices[i + 2u];
        if (i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size()) continue;

        const glm::vec3 v0 = positions[i0];
        const glm::vec3 v1 = positions[i1];
        const glm::vec3 v2 = positions[i2];
        const glm::vec3 e1 = v1 - v0;
        const glm::vec3 e2 = v2 - v0;
        const glm::vec3 cross_n = glm::cross(e1, e2);
        const float len_sq = glm::dot(cross_n, cross_n);
        if (!std::isfinite(len_sq) || len_sq < 1e-8f) continue;

        triangles.push_back({ (v0 + v1 + v2) * (1.0f / 3.0f), glm::min(v0, glm::min(v1, v2)),
                              glm::max(v0, glm::max(v1, v2)), cross_n / std::sqrt(len_sq), i });
    }

    if (triangles.empty()) return;
    std::vector<uint32_t> tri_indices(triangles.size());
    for (uint32_t i = 0; i < tri_indices.size(); ++i)
        tri_indices[i] = i;

    // Four-triangle leaves typically need about 0.7 nodes per triangle.
    // Subdivision uses indices, so skewed trees can safely grow beyond this estimate.
    m_nodes.reserve(triangles.size() * 3 / 4 + 1);
    m_nodes.emplace_back();
    subdivide(0u, triangles, tri_indices, 0u, static_cast<uint32_t>(triangles.size()), 0u);

    // Keep the original XY bounds: reconstructing them from edges can round
    // differently at shared vertices. Only tagged meshes need surface storage.
    m_tris.reserve(triangles.size());
    if (!tri_surfaces.empty()) m_surfaces.reserve(triangles.size());
    for (const auto idx : tri_indices) {
        const auto& t = triangles[idx];
        const size_t i = t.first_index;
        const auto& v0 = positions[indices[i]];
        m_tris.push_back({ v0, positions[indices[i + 1]] - v0, positions[indices[i + 2]] - v0, t.normal,
                           glm::vec2(t.b_min), glm::vec2(t.b_max) });
        if (!tri_surfaces.empty()) m_surfaces.push_back(i / 3 < tri_surfaces.size() ? tri_surfaces[i / 3] : 0u);
    }
}

void TriangleBvh::build_from_triangles(std::span<const glm::vec3> tri_verts) {
    const size_t n = (tri_verts.size() / 3u) * 3u;
    std::vector<uint32_t> indices(n);
    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
        indices[i] = i;
    }
    build(tri_verts.first(n), indices);
}

void TriangleBvh::subdivide(uint32_t node_idx, std::span<const BuildTri> triangles, std::vector<uint32_t>& tri_indices,
                            uint32_t first, uint32_t count, uint32_t depth) {
    glm::vec3 b_min(std::numeric_limits<float>::max());
    glm::vec3 b_max(std::numeric_limits<float>::lowest());
    glm::vec3 c_min(std::numeric_limits<float>::max());
    glm::vec3 c_max(std::numeric_limits<float>::lowest());

    for (uint32_t i = 0; i < count; ++i) {
        const BuildTri& t = triangles[tri_indices[first + i]];
        b_min = glm::min(b_min, t.b_min);
        b_max = glm::max(b_max, t.b_max);
        c_min = glm::min(c_min, t.centroid);
        c_max = glm::max(c_max, t.centroid);
    }

    m_nodes[node_idx].b_min = b_min;
    m_nodes[node_idx].b_max = b_max;

    if (count <= k_max_leaf_tris || depth >= k_max_bvh_depth) {
        m_nodes[node_idx].left_first = first;
        m_nodes[node_idx].tri_count = count;
        return;
    }

    const glm::vec3 extent = c_max - c_min;
    int axis = 0;
    if (extent.y > extent.x) axis = 1;
    if (extent.z > extent[axis]) axis = 2;

    if (extent[axis] < 1e-4f) {
        m_nodes[node_idx].left_first = first;
        m_nodes[node_idx].tri_count = count;
        return;
    }

    const float split_pos = 0.5f * (c_min[axis] + c_max[axis]);
    auto begin_it = tri_indices.begin() + static_cast<ptrdiff_t>(first);
    auto end_it = begin_it + static_cast<ptrdiff_t>(count);
    auto mid_it =
        std::partition(begin_it, end_it, [&](uint32_t idx) { return triangles[idx].centroid[axis] < split_pos; });

    uint32_t left_count = static_cast<uint32_t>(mid_it - begin_it);
    if (left_count == 0u || left_count == count) {
        left_count = count / 2u;
        std::nth_element(begin_it, begin_it + static_cast<ptrdiff_t>(left_count), end_it, [&](uint32_t a, uint32_t b) {
            return triangles[a].centroid[axis] < triangles[b].centroid[axis];
        });
    }

    const uint32_t left_child_idx = static_cast<uint32_t>(m_nodes.size());
    m_nodes.emplace_back();
    m_nodes.emplace_back();
    m_nodes[node_idx].left_first = left_child_idx;
    m_nodes[node_idx].tri_count = 0u;

    subdivide(left_child_idx, triangles, tri_indices, first, left_count, depth + 1u);
    subdivide(left_child_idx + 1u, triangles, tri_indices, first + left_count, count - left_count, depth + 1u);
}

void TriangleBvh::prepare_ground_queries() {
    if (!m_ground_nodes.empty() || m_nodes.size() < 32 || m_nodes.size() >= k_leaf_bit) return;

    // Preserve the binary walk's high-Z-first order, including ties. A
    // spatial re-sort can change normals and footstep IDs on shared edges.
    struct Bounds {
        glm::vec3 lo{ std::numeric_limits<float>::max() };
        glm::vec3 hi{ std::numeric_limits<float>::lowest() };
        void include(const Bounds& other) {
            lo = glm::min(lo, other.lo);
            hi = glm::max(hi, other.hi);
        }
        float area() const {
            const auto d = hi - lo;
            return d.x * d.y + d.y * d.z + d.z * d.x;
        }
    };
    struct Leaf {
        Bounds box;
        uint32_t index;
    };
    std::vector<Leaf> leaves;
    leaves.reserve(m_nodes.size() / 2 + 1);
    auto collect = [&](auto& self, uint32_t index) -> void {
        const auto& node = m_nodes[index];
        if (node.tri_count == 0) {
            const uint32_t l = node.left_first;
            const bool left_first = m_nodes[l].b_max.z >= m_nodes[l + 1].b_max.z;
            self(self, left_first ? l : l + 1);
            self(self, left_first ? l + 1 : l);
            return;
        }
        Bounds box;
        for (uint32_t i = 0; i < node.tri_count; ++i) {
            const auto& tri = m_tris[node.left_first + i];
            if (tri.normal.z < k_ground_normal_z) continue;
            box.include({ glm::vec3(tri.b_min, node.b_min.z), glm::vec3(tri.b_max, node.b_max.z) });
        }
        if (box.lo.x <= box.hi.x) leaves.push_back({ box, index });
    };
    collect(collect, 0u);
    if (leaves.empty()) return;

    // Eight-bin SAH over contiguous ranges of the ordered leaves. Splitting
    // each range twice gives up to four children without permuting triangles.
    using Range = std::span<const Leaf>;
    auto split = [](Range range, uint32_t depth) -> size_t {
        constexpr size_t k_bins = 8;
        const size_t n = range.size();
        if (n < k_bins || depth >= k_sah_levels) return (n + 1) / 2;
        std::array<Bounds, k_bins> bins;
        auto boundary = [n](size_t i) {
            return n * i / k_bins;
        };
        for (size_t i = 0; i < k_bins; ++i)
            for (size_t j = boundary(i); j < boundary(i + 1); ++j)
                bins[i].include(range[j].box);
        std::array<float, k_bins> right{};
        Bounds suffix;
        for (size_t i = k_bins - 1; i > 0; --i) {
            suffix.include(bins[i]);
            right[i] = suffix.area() * static_cast<float>(n - boundary(i));
        }
        Bounds prefix;
        float best = std::numeric_limits<float>::max();
        size_t mid = n / 2;
        for (size_t i = 1; i < k_bins; ++i) {
            prefix.include(bins[i - 1]);
            const float cost = prefix.area() * static_cast<float>(boundary(i)) + right[i];
            if (cost < best) {
                best = cost;
                mid = boundary(i);
            }
        }
        return mid;
    };
    m_ground_nodes.reserve(leaves.size() / 2 + 1);
    auto emit = [&](auto& self, Range range, uint32_t depth, Bounds& bounds) -> uint32_t {
        if (range.size() == 1 && depth != 0) {
            bounds = range.front().box;
            return k_leaf_bit | range.front().index;
        }
        const auto index = static_cast<uint32_t>(m_ground_nodes.size());
        m_ground_nodes.emplace_back();
        GroundNode node{};
        size_t lane = 0;
        const auto mid = split(range, depth);
        for (auto side : { range.first(mid), range.subspan(mid) }) {
            const auto cut = split(side, depth);
            for (auto child : { side.first(cut), side.subspan(cut) }) {
                if (child.empty()) continue;
                Bounds box;
                node.children[lane] = self(self, child, depth + 1, box);
                bounds.include(box);
                node.min_x[lane] = box.lo.x;
                node.max_x[lane] = box.hi.x;
                node.min_y[lane] = box.lo.y;
                node.max_y[lane] = box.hi.y;
                node.min_z[lane] = box.lo.z;
                node.max_z[lane] = box.hi.z;
                ++lane;
            }
        }
        for (; lane < 4; ++lane) {
            node.min_x[lane] = 1.0f;
            node.max_x[lane] = -1.0f;
        }
        m_ground_nodes[index] = node;
        return index;
    };
    Bounds root;
    emit(emit, leaves, 0u, root);
    // Keep the long-lived index compact when recursive emission outgrew its estimate.
    if (m_ground_nodes.capacity() > m_ground_nodes.size() + m_ground_nodes.size() / 8) m_ground_nodes.shrink_to_fit();
}

std::optional<GroundHit> TriangleBvh::trace_ground(const glm::vec3& pos, float step_up, float max_drop,
                                                   float min_normal_z) const noexcept {
    if (m_nodes.empty() || !std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z)) {
        return std::nullopt;
    }

    const float z_top = pos.z + step_up;
    const float z_bottom = pos.z - max_drop;
    float best_z = z_bottom - 1.0f;
    glm::vec3 best_normal{ 0.0f, 0.0f, 1.0f };
    uint16_t best_surface = 0u;
    bool found = false;

    const bool wide = !m_ground_nodes.empty() && min_normal_z >= k_ground_normal_z;
    // At most eight SAH levels then 16 balanced four-way levels for a
    // 32-bit leaf count, with at most three deferred siblings per level.
    std::array<uint32_t, 1 + 3 * (k_sah_levels + 16)> stack;
    static_assert(stack.size() >= k_max_bvh_stack);
    uint32_t sp = 0u;
    stack[sp++] = 0u;

    while (sp > 0u) {
        const auto index = stack[--sp];
        if (wide && !(index & k_leaf_bit)) {
            const auto& n = m_ground_nodes[index];
            const float bottom = found ? best_z : z_bottom;
#if SLW_ARCH_X86_64
            const auto x = _mm_set1_ps(pos.x), y = _mm_set1_ps(pos.y);
            const auto mx = _mm_and_ps(_mm_cmple_ps(_mm_load_ps(n.min_x), x), _mm_cmple_ps(x, _mm_load_ps(n.max_x)));
            const auto my = _mm_and_ps(_mm_cmple_ps(_mm_load_ps(n.min_y), y), _mm_cmple_ps(y, _mm_load_ps(n.max_y)));
            const auto mz = _mm_and_ps(_mm_cmple_ps(_mm_load_ps(n.min_z), _mm_set1_ps(z_top)),
                                       _mm_cmple_ps(_mm_set1_ps(bottom), _mm_load_ps(n.max_z)));
            auto mask = static_cast<uint32_t>(_mm_movemask_ps(_mm_and_ps(_mm_and_ps(mx, my), mz)));
            while (mask) {
                const auto lane = std::bit_width(mask) - 1;
                stack[sp++] = n.children[lane];
                mask ^= 1u << lane;
            }
#else
            for (int i = 3; i >= 0; --i) {
                if (pos.x >= n.min_x[i] && pos.x <= n.max_x[i] && pos.y >= n.min_y[i] && pos.y <= n.max_y[i] &&
                    z_top >= n.min_z[i] && bottom <= n.max_z[i])
                    stack[sp++] = n.children[i];
            }
#endif
            continue;
        }
        const BvhNode& node = m_nodes[wide ? index & ~k_leaf_bit : index];
        // Fast vertical-ray AABB rejection (zero divisions)
        if (pos.x < node.b_min.x || pos.x > node.b_max.x || pos.y < node.b_min.y || pos.y > node.b_max.y ||
            node.b_max.z < (found ? best_z : z_bottom) || node.b_min.z > z_top) {
            continue;
        }

        if (node.tri_count > 0u) {
            for (uint32_t i = 0; i < node.tri_count; ++i) {
                const Tri& t = m_tris[node.left_first + i];
                // Only consider upward-facing walkable surfaces
                if (t.normal.z < min_normal_z) continue;
                if (pos.x < t.b_min.x || pos.x > t.b_max.x || pos.y < t.b_min.y || pos.y > t.b_max.y) {
                    continue;
                }

                // 2D barycentric test in XY plane for vertical ray at (pos.x, pos.y)
                const float det = t.e1.x * t.e2.y - t.e1.y * t.e2.x;
                if (std::abs(det) < 1e-7f) continue;
                const float inv_det = 1.0f / det;
                const float dx = pos.x - t.v0.x;
                const float dy = pos.y - t.v0.y;
                const float u = (dx * t.e2.y - dy * t.e2.x) * inv_det;
                if (u < -1e-4f || u > 1.0001f) continue;
                const float v = (t.e1.x * dy - t.e1.y * dx) * inv_det;
                if (v < -1e-4f || (u + v) > 1.0001f) continue;

                const float hit_z = t.v0.z + u * t.e1.z + v * t.e2.z;
                if (hit_z <= z_top && hit_z >= z_bottom && (!found || hit_z > best_z)) {
                    best_z = hit_z;
                    best_normal = t.normal;
                    best_surface = m_surfaces.empty() ? 0u : m_surfaces[node.left_first + i];
                    found = true;
                }
            }
        } else {
            const uint32_t left_idx = node.left_first;
            const uint32_t right_idx = left_idx + 1u;
            // Visit higher Z child first to tighten best_z earlier
            if (sp + 2u <= k_max_bvh_stack) {
                if (m_nodes[left_idx].b_max.z >= m_nodes[right_idx].b_max.z) {
                    stack[sp++] = right_idx;
                    stack[sp++] = left_idx;
                } else {
                    stack[sp++] = left_idx;
                    stack[sp++] = right_idx;
                }
            }
        }
    }

    if (!found) return std::nullopt;
    return GroundHit{ best_z, best_normal, best_surface };
}

std::optional<RayHit> TriangleBvh::trace_segment(const glm::vec3& start, const glm::vec3& end) const noexcept {
    RayHit hit{};
    if (!traverse_segment<false>(start, end, &hit)) return std::nullopt;
    return hit;
}

bool TriangleBvh::intersects_segment(const glm::vec3& start, const glm::vec3& end) const noexcept {
    return traverse_segment<true>(start, end, nullptr);
}

template <bool AnyHit>
bool TriangleBvh::traverse_segment(const glm::vec3& start, const glm::vec3& end, RayHit* closest) const noexcept {
    if (m_nodes.empty() || !std::isfinite(start.x) || !std::isfinite(start.y) || !std::isfinite(start.z) ||
        !std::isfinite(end.x) || !std::isfinite(end.y) || !std::isfinite(end.z)) {
        return false;
    }

    const glm::vec3 dir = end - start;
    const float dir_len_sq = glm::dot(dir, dir);
    if (!std::isfinite(dir_len_sq) || dir_len_sq < 1e-10f) return false;

    const glm::vec3 inv_dir{
        (std::abs(dir.x) > 1e-8f) ? (1.0f / dir.x) : std::copysign(1e30f, dir.x),
        (std::abs(dir.y) > 1e-8f) ? (1.0f / dir.y) : std::copysign(1e30f, dir.y),
        (std::abs(dir.z) > 1e-8f) ? (1.0f / dir.z) : std::copysign(1e30f, dir.z),
    };

    float best_t = 1.0f;
    glm::vec3 best_normal{ 0.0f, 0.0f, 1.0f };
    bool found = false;

    struct StackEntry {
        uint32_t index;
        float near_t;
    };
    static_assert(k_max_bvh_stack > k_max_bvh_depth);
    std::array<StackEntry, k_max_bvh_stack> stack;
    uint32_t sp = 0u;
    float root_t;
    if (!intersect_ray_aabb(start, inv_dir, best_t, m_nodes[0].b_min, m_nodes[0].b_max, root_t)) return false;
    stack[sp++] = { 0u, root_t };

    while (sp > 0u) {
        const auto entry = stack[--sp];
        // Only the closest distance can change after pushing a child. Keep
        // equal-distance candidates to preserve the existing tie order.
        if (entry.near_t > best_t) continue;
        const BvhNode& node = m_nodes[entry.index];

        if (node.tri_count > 0u) {
            for (uint32_t i = 0; i < node.tri_count; ++i) {
                const Tri& tri = m_tris[node.left_first + i];
                // Moller-Trumbore ray-triangle intersection (double-sided)
                const glm::vec3 pvec = glm::cross(dir, tri.e2);
                const float det = glm::dot(tri.e1, pvec);
                if (std::abs(det) < 1e-8f) continue;
                const float inv_det = 1.0f / det;
                const glm::vec3 tvec = start - tri.v0;
                const float u = glm::dot(tvec, pvec) * inv_det;
                if (u < -1e-5f || u > 1.00001f) continue;
                const glm::vec3 qvec = glm::cross(tvec, tri.e1);
                const float v = glm::dot(dir, qvec) * inv_det;
                if (v < -1e-5f || (u + v) > 1.00001f) continue;
                const float t = glm::dot(tri.e2, qvec) * inv_det;
                if (t >= 0.0f && t <= best_t) {
                    if constexpr (AnyHit) return true;
                    best_t = t;
                    best_normal = (det < 0.0f) ? -tri.normal : tri.normal;
                    found = true;
                }
            }
        } else if (sp + 2u <= k_max_bvh_stack) {
            const uint32_t left_idx = node.left_first;
            const uint32_t right_idx = left_idx + 1u;
            float t_l = 0.0f;
            float t_r = 0.0f;
            const bool hit_l =
                intersect_ray_aabb(start, inv_dir, best_t, m_nodes[left_idx].b_min, m_nodes[left_idx].b_max, t_l);
            const bool hit_r =
                intersect_ray_aabb(start, inv_dir, best_t, m_nodes[right_idx].b_min, m_nodes[right_idx].b_max, t_r);
            if (hit_l && hit_r) {
                if (t_l < t_r) {
                    stack[sp++] = { right_idx, t_r };
                    stack[sp++] = { left_idx, t_l };
                } else {
                    stack[sp++] = { left_idx, t_l };
                    stack[sp++] = { right_idx, t_r };
                }
            } else if (hit_l) {
                stack[sp++] = { left_idx, t_l };
            } else if (hit_r) {
                stack[sp++] = { right_idx, t_r };
            }
        }
    }

    if (!found) return false;
    if constexpr (!AnyHit) *closest = { best_t, start + dir * best_t, best_normal };
    return true;
}

} // namespace slw::geometry
