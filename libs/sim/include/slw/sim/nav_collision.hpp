#pragma once

#include <glm/vec3.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace slw::sim {

struct GroundHit {
    float z = 0.0f;
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
};

struct RayHit {
    float t = 1.0f;
    glm::vec3 point{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
};

// Compact triangle BVH over world brushes + tessellated displacements for fast
// vertical NPC grounding raycasts and 3D segment line-of-sight checks.
class NavCollisionBvh {
public:
    void Clear();

    // Builds the BVH from an indexed triangle list in Source world space.
    // Degenerate triangles are automatically skipped.
    void Build(std::span<const glm::vec3> positions, std::span<const uint32_t> indices);

    // Builds the BVH from raw triangle triples (triCount * 3 vertices).
    void BuildFromTriangles(std::span<const glm::vec3> triVerts);

    [[nodiscard]] bool Empty() const noexcept { return m_nodes.empty(); }
    [[nodiscard]] size_t TriangleCount() const noexcept { return m_tris.size(); }
    [[nodiscard]] size_t NodeCount() const noexcept { return m_nodes.size(); }

    // Casts a vertical downward ray from (pos.x, pos.y, pos.z + stepUp) down to
    // (pos.x, pos.y, pos.z - maxDrop), returning the highest walkable surface
    // (normal.z >= minNormalZ).
    [[nodiscard]] std::optional<GroundHit> TraceGround(
        const glm::vec3& pos,
        float stepUp = 28.0f,
        float maxDrop = 128.0f,
        float minNormalZ = 0.55f) const noexcept;

    // Casts a general 3D segment from start to end, returning the closest hit.
    [[nodiscard]] std::optional<RayHit> TraceSegment(
        const glm::vec3& start,
        const glm::vec3& end) const noexcept;

private:
    struct Tri {
        glm::vec3 v0{ 0.0f };
        glm::vec3 e1{ 0.0f }; // v1 - v0
        glm::vec3 e2{ 0.0f }; // v2 - v0
        glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
        glm::vec3 centroid{ 0.0f };
        glm::vec3 bMin{ 0.0f };
        glm::vec3 bMax{ 0.0f };
    };

    struct BvhNode {
        glm::vec3 bMin{ 0.0f };
        uint32_t leftFirst = 0; // Left child index (if triCount == 0) or first tri index
        glm::vec3 bMax{ 0.0f };
        uint32_t triCount = 0;  // 0 = internal node, >0 = leaf
    };

    void Subdivide(uint32_t nodeIdx, std::vector<uint32_t>& triIndices, uint32_t first, uint32_t count, uint32_t depth);

    std::vector<Tri> m_tris;
    std::vector<BvhNode> m_nodes;
};

} // namespace slw::sim
