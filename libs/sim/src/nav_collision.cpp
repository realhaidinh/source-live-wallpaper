#include "slw/sim/nav_collision.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace slw::sim {

namespace {

inline constexpr uint32_t kMaxLeafTris = 4u;
inline constexpr uint32_t kMaxBvhDepth = 48u;
inline constexpr uint32_t kMaxBvhStack = 64u;

[[nodiscard]] bool IntersectRayAabb(
    const glm::vec3& origin,
    const glm::vec3& invDir,
    float tMax,
    const glm::vec3& bMin,
    const glm::vec3& bMax,
    float& outTMin) noexcept {
    const float tx1 = (bMin.x - origin.x) * invDir.x;
    const float tx2 = (bMax.x - origin.x) * invDir.x;
    float tmin = std::min(tx1, tx2);
    float tmax = std::max(tx1, tx2);

    const float ty1 = (bMin.y - origin.y) * invDir.y;
    const float ty2 = (bMax.y - origin.y) * invDir.y;
    tmin = std::max(tmin, std::min(ty1, ty2));
    tmax = std::min(tmax, std::max(ty1, ty2));

    const float tz1 = (bMin.z - origin.z) * invDir.z;
    const float tz2 = (bMax.z - origin.z) * invDir.z;
    tmin = std::max(tmin, std::min(tz1, tz2));
    tmax = std::min(tmax, std::max(tz1, tz2));

    outTMin = tmin;
    return tmax >= std::max(0.0f, tmin) && tmin <= tMax;
}

} // namespace

void NavCollisionBvh::Clear() {
    m_tris.clear();
    m_nodes.clear();
}

void NavCollisionBvh::Build(std::span<const glm::vec3> positions, std::span<const uint32_t> indices) {
    Clear();
    const size_t triCount = indices.size() / 3u;
    if (triCount == 0u || positions.empty()) return;

    m_tris.reserve(triCount);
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
        const glm::vec3 crossN = glm::cross(e1, e2);
        const float lenSq = glm::dot(crossN, crossN);
        if (!std::isfinite(lenSq) || lenSq < 1e-8f) continue;

        Tri t{};
        t.v0 = v0;
        t.e1 = e1;
        t.e2 = e2;
        t.normal = crossN / std::sqrt(lenSq);
        t.centroid = (v0 + v1 + v2) * (1.0f / 3.0f);
        t.bMin = glm::min(v0, glm::min(v1, v2));
        t.bMax = glm::max(v0, glm::max(v1, v2));
        m_tris.push_back(t);
    }

    if (m_tris.empty()) return;

    std::vector<uint32_t> triIndices(m_tris.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(m_tris.size()); ++i) {
        triIndices[i] = i;
    }

    m_nodes.reserve(m_tris.size() * 2u);
    m_nodes.emplace_back();
    Subdivide(0u, triIndices, 0u, static_cast<uint32_t>(m_tris.size()), 0u);

    // Reorder m_tris to match leaf layout for cache-friendly traversal.
    std::vector<Tri> reordered(m_tris.size());
    for (size_t i = 0; i < triIndices.size(); ++i) {
        reordered[i] = m_tris[triIndices[i]];
    }
    m_tris = std::move(reordered);
}

void NavCollisionBvh::BuildFromTriangles(std::span<const glm::vec3> triVerts) {
    const size_t n = (triVerts.size() / 3u) * 3u;
    std::vector<uint32_t> indices(n);
    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
        indices[i] = i;
    }
    Build(triVerts.first(n), indices);
}

void NavCollisionBvh::Subdivide(
    uint32_t nodeIdx,
    std::vector<uint32_t>& triIndices,
    uint32_t first,
    uint32_t count,
    uint32_t depth) {
    glm::vec3 bMin(std::numeric_limits<float>::max());
    glm::vec3 bMax(std::numeric_limits<float>::lowest());
    glm::vec3 cMin(std::numeric_limits<float>::max());
    glm::vec3 cMax(std::numeric_limits<float>::lowest());

    for (uint32_t i = 0; i < count; ++i) {
        const Tri& t = m_tris[triIndices[first + i]];
        bMin = glm::min(bMin, t.bMin);
        bMax = glm::max(bMax, t.bMax);
        cMin = glm::min(cMin, t.centroid);
        cMax = glm::max(cMax, t.centroid);
    }

    m_nodes[nodeIdx].bMin = bMin;
    m_nodes[nodeIdx].bMax = bMax;

    if (count <= kMaxLeafTris || depth >= kMaxBvhDepth) {
        m_nodes[nodeIdx].leftFirst = first;
        m_nodes[nodeIdx].triCount = count;
        return;
    }

    const glm::vec3 extent = cMax - cMin;
    int axis = 0;
    if (extent.y > extent.x) axis = 1;
    if (extent.z > extent[axis]) axis = 2;

    if (extent[axis] < 1e-4f) {
        m_nodes[nodeIdx].leftFirst = first;
        m_nodes[nodeIdx].triCount = count;
        return;
    }

    const float splitPos = 0.5f * (cMin[axis] + cMax[axis]);
    auto beginIt = triIndices.begin() + static_cast<ptrdiff_t>(first);
    auto endIt = beginIt + static_cast<ptrdiff_t>(count);
    auto midIt = std::partition(beginIt, endIt, [&](uint32_t idx) {
        return m_tris[idx].centroid[axis] < splitPos;
    });

    uint32_t leftCount = static_cast<uint32_t>(midIt - beginIt);
    if (leftCount == 0u || leftCount == count) {
        leftCount = count / 2u;
        std::nth_element(beginIt, beginIt + static_cast<ptrdiff_t>(leftCount), endIt, [&](uint32_t a, uint32_t b) {
            return m_tris[a].centroid[axis] < m_tris[b].centroid[axis];
        });
    }

    const uint32_t leftChildIdx = static_cast<uint32_t>(m_nodes.size());
    m_nodes.emplace_back();
    m_nodes.emplace_back();
    m_nodes[nodeIdx].leftFirst = leftChildIdx;
    m_nodes[nodeIdx].triCount = 0u;

    Subdivide(leftChildIdx, triIndices, first, leftCount, depth + 1u);
    Subdivide(leftChildIdx + 1u, triIndices, first + leftCount, count - leftCount, depth + 1u);
}

std::optional<GroundHit> NavCollisionBvh::TraceGround(
    const glm::vec3& pos,
    float stepUp,
    float maxDrop,
    float minNormalZ) const noexcept {
    if (m_nodes.empty() || !std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z)) {
        return std::nullopt;
    }

    const float zTop = pos.z + stepUp;
    const float zBottom = pos.z - maxDrop;
    float bestZ = zBottom - 1.0f;
    glm::vec3 bestNormal{ 0.0f, 0.0f, 1.0f };
    bool found = false;

    std::array<uint32_t, kMaxBvhStack> stack{};
    uint32_t sp = 0u;
    stack[sp++] = 0u;

    while (sp > 0u) {
        const BvhNode& node = m_nodes[stack[--sp]];
        // Fast vertical-ray AABB rejection (zero divisions)
        if (pos.x < node.bMin.x || pos.x > node.bMax.x ||
            pos.y < node.bMin.y || pos.y > node.bMax.y ||
            node.bMax.z < (found ? bestZ : zBottom) ||
            node.bMin.z > zTop) {
            continue;
        }

        if (node.triCount > 0u) {
            for (uint32_t i = 0; i < node.triCount; ++i) {
                const Tri& t = m_tris[node.leftFirst + i];
                // Only consider upward-facing walkable surfaces
                if (t.normal.z < minNormalZ) continue;
                if (pos.x < t.bMin.x || pos.x > t.bMax.x ||
                    pos.y < t.bMin.y || pos.y > t.bMax.y) {
                    continue;
                }

                // 2D barycentric test in XY plane for vertical ray at (pos.x, pos.y)
                const float det = t.e1.x * t.e2.y - t.e1.y * t.e2.x;
                if (std::abs(det) < 1e-7f) continue;
                const float invDet = 1.0f / det;
                const float dx = pos.x - t.v0.x;
                const float dy = pos.y - t.v0.y;
                const float u = (dx * t.e2.y - dy * t.e2.x) * invDet;
                if (u < -1e-4f || u > 1.0001f) continue;
                const float v = (t.e1.x * dy - t.e1.y * dx) * invDet;
                if (v < -1e-4f || (u + v) > 1.0001f) continue;

                const float hitZ = t.v0.z + u * t.e1.z + v * t.e2.z;
                if (hitZ <= zTop && hitZ >= zBottom && (!found || hitZ > bestZ)) {
                    bestZ = hitZ;
                    bestNormal = t.normal;
                    found = true;
                }
            }
        } else {
            const uint32_t leftIdx = node.leftFirst;
            const uint32_t rightIdx = leftIdx + 1u;
            // Visit higher Z child first to tighten bestZ earlier
            if (sp + 2u <= kMaxBvhStack) {
                if (m_nodes[leftIdx].bMax.z >= m_nodes[rightIdx].bMax.z) {
                    stack[sp++] = rightIdx;
                    stack[sp++] = leftIdx;
                } else {
                    stack[sp++] = leftIdx;
                    stack[sp++] = rightIdx;
                }
            }
        }
    }

    if (!found) return std::nullopt;
    return GroundHit{ bestZ, bestNormal };
}

std::optional<RayHit> NavCollisionBvh::TraceSegment(
    const glm::vec3& start,
    const glm::vec3& end) const noexcept {
    if (m_nodes.empty() ||
        !std::isfinite(start.x) || !std::isfinite(start.y) || !std::isfinite(start.z) ||
        !std::isfinite(end.x) || !std::isfinite(end.y) || !std::isfinite(end.z)) {
        return std::nullopt;
    }

    const glm::vec3 dir = end - start;
    const float dirLenSq = glm::dot(dir, dir);
    if (!std::isfinite(dirLenSq) || dirLenSq < 1e-10f) return std::nullopt;

    const glm::vec3 invDir{
        (std::abs(dir.x) > 1e-8f) ? (1.0f / dir.x) : std::copysign(1e30f, dir.x),
        (std::abs(dir.y) > 1e-8f) ? (1.0f / dir.y) : std::copysign(1e30f, dir.y),
        (std::abs(dir.z) > 1e-8f) ? (1.0f / dir.z) : std::copysign(1e30f, dir.z),
    };

    float bestT = 1.0f;
    glm::vec3 bestNormal{ 0.0f, 0.0f, 1.0f };
    bool found = false;

    std::array<uint32_t, kMaxBvhStack> stack{};
    uint32_t sp = 0u;
    stack[sp++] = 0u;

    while (sp > 0u) {
        const BvhNode& node = m_nodes[stack[--sp]];
        float boxT = 0.0f;
        if (!IntersectRayAabb(start, invDir, bestT, node.bMin, node.bMax, boxT)) {
            continue;
        }

        if (node.triCount > 0u) {
            for (uint32_t i = 0; i < node.triCount; ++i) {
                const Tri& tri = m_tris[node.leftFirst + i];
                // Moller-Trumbore ray-triangle intersection (double-sided)
                const glm::vec3 pvec = glm::cross(dir, tri.e2);
                const float det = glm::dot(tri.e1, pvec);
                if (std::abs(det) < 1e-8f) continue;
                const float invDet = 1.0f / det;
                const glm::vec3 tvec = start - tri.v0;
                const float u = glm::dot(tvec, pvec) * invDet;
                if (u < -1e-5f || u > 1.00001f) continue;
                const glm::vec3 qvec = glm::cross(tvec, tri.e1);
                const float v = glm::dot(dir, qvec) * invDet;
                if (v < -1e-5f || (u + v) > 1.00001f) continue;
                const float t = glm::dot(tri.e2, qvec) * invDet;
                if (t >= 0.0f && t <= bestT) {
                    bestT = t;
                    bestNormal = (det < 0.0f) ? -tri.normal : tri.normal;
                    found = true;
                }
            }
        } else if (sp + 2u <= kMaxBvhStack) {
            const uint32_t leftIdx = node.leftFirst;
            const uint32_t rightIdx = leftIdx + 1u;
            float tL = 0.0f;
            float tR = 0.0f;
            const bool hitL = IntersectRayAabb(start, invDir, bestT, m_nodes[leftIdx].bMin, m_nodes[leftIdx].bMax, tL);
            const bool hitR = IntersectRayAabb(start, invDir, bestT, m_nodes[rightIdx].bMin, m_nodes[rightIdx].bMax, tR);
            if (hitL && hitR) {
                if (tL < tR) {
                    stack[sp++] = rightIdx;
                    stack[sp++] = leftIdx;
                } else {
                    stack[sp++] = leftIdx;
                    stack[sp++] = rightIdx;
                }
            } else if (hitL) {
                stack[sp++] = leftIdx;
            } else if (hitR) {
                stack[sp++] = rightIdx;
            }
        }
    }

    if (!found) return std::nullopt;
    return RayHit{ bestT, start + dir * bestT, bestNormal };
}

} // namespace slw::sim
