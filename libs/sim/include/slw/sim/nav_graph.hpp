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
    void clear();
    void load(const formats::AinGraph& ain);

    [[nodiscard]] bool empty() const noexcept { return m_nodes.empty(); }
    [[nodiscard]] size_t node_count() const noexcept { return m_nodes.size(); }
    [[nodiscard]] size_t link_count() const noexcept { return m_link_count; }
    [[nodiscard]] const formats::AinNode& node(int32_t idx) const noexcept { return m_nodes[static_cast<size_t>(idx)]; }

    // Returns the world-space position of a node adjusted by the hull's Z offset.
    [[nodiscard]] glm::vec3 node_position(int32_t idx, formats::AinHull hull) const noexcept;

    // Finds the node index corresponding to a Hammer WorldCraft nodeid (-1 if not found).
    [[nodiscard]] int32_t find_node_by_wc_id(int32_t wc_id) const noexcept;

    // Finds the nearest node of the requested type (Ground/Air) within max_dist (-1 if none).
    [[nodiscard]] int32_t find_nearest_node(const glm::vec3& pos, formats::AinNodeType required_type,
                                            float max_dist = 2048.0f) const noexcept;

    // Runs A* from start_node to goal_node using edges permitted for (hull, required_move_mask).
    // Writes world-space waypoints into out_waypoints. Returns true if a path was found.
    [[nodiscard]] bool find_path_nodes(int32_t start_node, int32_t goal_node, formats::AinHull hull,
                                       uint8_t required_move_mask, std::vector<glm::vec3>& out_waypoints) const;

    // High-level pathfinding from start_pos to goal_pos.
    // Returns true if a valid graph path was found; if the graph is empty or disconnected,
    // falls back to direct [goal_pos] when allow_direct_fallback is true.
    [[nodiscard]] bool find_path(const glm::vec3& start_pos, const glm::vec3& goal_pos, formats::AinHull hull,
                                 uint8_t required_move_mask, std::vector<glm::vec3>& out_waypoints,
                                 bool allow_direct_fallback = true) const;

private:
    struct Edge {
        int32_t to = -1;
        float cost = 0.0f;
        std::array<uint8_t, formats::k_ain_num_hulls> moves{};
    };

    struct OpenItem {
        float f_score = 0.0f;
        int32_t node = -1;
        bool operator>(const OpenItem& other) const noexcept { return f_score > other.f_score; }
    };

    std::vector<formats::AinNode> m_nodes;
    std::vector<std::vector<Edge>> m_adj;
    size_t m_link_count = 0;

    // Reusable A* scratch buffers (avoids 4 heap allocations per path query).
    mutable std::vector<float> m_g_score;
    mutable std::vector<int32_t> m_came_from;
    mutable std::vector<uint32_t> m_closed_stamp;
    mutable std::vector<uint32_t> m_g_stamp;
    mutable std::vector<OpenItem> m_open;
    mutable uint32_t m_search_stamp = 0;
};

} // namespace slw::sim
