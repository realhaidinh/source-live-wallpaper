#pragma once

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace slw::geometry {

struct GroundHit {
    float z = 0.0f;
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    uint16_t surface_index = 0;
};

struct RayHit {
    float t = 1.0f;
    glm::vec3 point{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
};

// Compact triangle BVH over world brushes + tessellated displacements for fast
// vertical NPC grounding raycasts and 3D segment line-of-sight checks.
class TriangleBvh {
public:
    void clear();

    // Builds the BVH from an indexed triangle list in Source world space.
    // Degenerate triangles are automatically skipped.
    void build(std::span<const glm::vec3> positions, std::span<const uint32_t> indices);
    void build(std::span<const glm::vec3> positions, std::span<const uint32_t> indices,
               std::span<const uint16_t> tri_surfaces);

    // Builds the BVH from raw triangle triples (tri_count * 3 vertices).
    void build_from_triangles(std::span<const glm::vec3> tri_verts);

    [[nodiscard]] bool empty() const noexcept { return m_nodes.empty(); }
    [[nodiscard]] size_t triangle_count() const noexcept { return m_tris.size(); }
    [[nodiscard]] size_t node_count() const noexcept { return m_nodes.size(); }

    // Optional acceleration for repeated walkable-ground queries. Segment
    // queries and less restrictive slopes still use the original tree.
    void prepare_ground_queries();

    // Casts a vertical downward ray from (pos.x, pos.y, pos.z + step_up) down to
    // (pos.x, pos.y, pos.z - max_drop), returning the highest walkable surface
    // (normal.z >= min_normal_z).
    [[nodiscard]] std::optional<GroundHit> trace_ground(const glm::vec3& pos, float step_up = 28.0f,
                                                        float max_drop = 128.0f,
                                                        float min_normal_z = 0.55f) const noexcept;

    // Casts a general 3D segment from start to end, returning the closest hit.
    [[nodiscard]] std::optional<RayHit> trace_segment(const glm::vec3& start, const glm::vec3& end) const noexcept;

    // Visibility queries can stop at the first intersection in traversal order.
    [[nodiscard]] bool intersects_segment(const glm::vec3& start, const glm::vec3& end) const noexcept;

private:
    struct Tri {
        glm::vec3 v0{ 0.0f };
        glm::vec3 e1{ 0.0f }; // v1 - v0
        glm::vec3 e2{ 0.0f }; // v2 - v0
        glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
        glm::vec2 b_min{ 0.0f };
        glm::vec2 b_max{ 0.0f };
    };
    static_assert(sizeof(Tri) == 64);

    struct BvhNode {
        glm::vec3 b_min{ 0.0f };
        uint32_t left_first = 0; // Left child index (if tri_count == 0) or first tri index
        glm::vec3 b_max{ 0.0f };
        uint32_t tri_count = 0;  // 0 = internal node, >0 = leaf
    };

    struct BuildTri;
    void subdivide(uint32_t node_idx, std::span<const BuildTri> triangles, std::vector<uint32_t>& tri_indices,
                   uint32_t first, uint32_t count, uint32_t depth);

    template <bool AnyHit>
    bool traverse_segment(const glm::vec3& start, const glm::vec3& end, RayHit* closest) const noexcept;

    std::vector<Tri> m_tris;
    std::vector<uint16_t> m_surfaces; // Optional, indexed in leaf order.
    std::vector<BvhNode> m_nodes;

    struct alignas(16) GroundNode {
        float min_x[4], max_x[4], min_y[4], max_y[4], min_z[4], max_z[4];
        uint32_t children[4];
    };
    std::vector<GroundNode> m_ground_nodes;
};

} // namespace slw::geometry
