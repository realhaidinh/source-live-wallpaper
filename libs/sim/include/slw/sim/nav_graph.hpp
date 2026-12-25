#pragma once

#include "slw/formats/ain.hpp"

#include <glm/vec3.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace slw::sim {

// Runtime navigation graph built from Source .ain (or entity fallback) supporting
// hull-filtered A* pathfinding and nearest-node queries.
class NavGraph {
public:
    void Clear();
    void Load(const formats::AinGraph& ain);

    [[nodiscard]] bool Empty() const noexcept { return m_nodes.empty(); }
    [[nodiscard]] size_t NodeCount() const noexcept { return m_nodes.size(); }
    [[nodiscard]] size_t LinkCount() const noexcept { return m_linkCount; }
    [[nodiscard]] const formats::AinNode& Node(int32_t idx) const noexcept {
        return m_nodes[static_cast<size_t>(idx)];
    }

    // Returns the world-space position of a node adjusted by the hull's Z offset.
    [[nodiscard]] glm::vec3 NodePosition(int32_t idx, formats::AinHull hull) const noexcept;

    // Finds the node index corresponding to a Hammer WorldCraft nodeid (-1 if not found).
    [[nodiscard]] int32_t FindNodeByWcId(int32_t wcId) const noexcept;

    // Finds the nearest node of the requested type (Ground/Air) within maxDist (-1 if none).
    [[nodiscard]] int32_t FindNearestNode(
        const glm::vec3& pos,
        formats::AinNodeType requiredType,
        float maxDist = 2048.0f) const noexcept;

    // Runs A* from startNode to goalNode using edges permitted for (hull, requiredMoveMask).
    // Writes world-space waypoints into outWaypoints. Returns true if a path was found.
    [[nodiscard]] bool FindPathNodes(
        int32_t startNode,
        int32_t goalNode,
        formats::AinHull hull,
        uint8_t requiredMoveMask,
        std::vector<glm::vec3>& outWaypoints) const;

    // High-level pathfinding from startPos to goalPos.
    // Returns true if a valid graph path was found; if the graph is empty or disconnected,
    // falls back to direct [goalPos] when allowDirectFallback is true.
    [[nodiscard]] bool FindPath(
        const glm::vec3& startPos,
        const glm::vec3& goalPos,
        formats::AinHull hull,
        uint8_t requiredMoveMask,
        std::vector<glm::vec3>& outWaypoints,
        bool allowDirectFallback = true) const;

private:
    struct Edge {
        int32_t to = -1;
        float cost = 0.0f;
        std::array<uint8_t, formats::kAinNumHulls> moves{};
    };

    std::vector<formats::AinNode> m_nodes;
    std::vector<std::vector<Edge>> m_adj;
    size_t m_linkCount = 0;
};

} // namespace slw::sim
