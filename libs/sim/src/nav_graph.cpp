#include "slw/sim/nav_graph.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace slw::sim {

void NavGraph::clear() {
    m_nodes.clear();
    m_adj.clear();
    m_link_count = 0;
}

void NavGraph::load(const formats::AinGraph& ain) {
    clear();
    if (ain.nodes.empty()) return;

    m_nodes = ain.nodes;
    m_adj.resize(m_nodes.size());
    m_link_count = ain.links.size();

    for (const formats::AinLink& link : ain.links) {
        if (link.src_id < 0 || link.dest_id < 0) continue;
        const size_t u = static_cast<size_t>(link.src_id);
        const size_t v = static_cast<size_t>(link.dest_id);
        if (u >= m_nodes.size() || v >= m_nodes.size() || u == v) continue;

        const float dist = glm::distance(m_nodes[u].origin, m_nodes[v].origin);
        const float cost = std::max(dist, 1.0f);

        m_adj[u].push_back(Edge{ static_cast<int32_t>(v), cost, link.moves });
        m_adj[v].push_back(Edge{ static_cast<int32_t>(u), cost, link.moves });
    }
}

glm::vec3 NavGraph::node_position(int32_t idx, formats::AinHull hull) const noexcept {
    if (idx < 0 || static_cast<size_t>(idx) >= m_nodes.size()) {
        return glm::vec3(0.0f);
    }
    const formats::AinNode& n = m_nodes[static_cast<size_t>(idx)];
    const uint32_t h = std::min<uint32_t>(static_cast<uint32_t>(hull), formats::k_ain_num_hulls - 1u);
    glm::vec3 p = n.origin;
    const float z_off = n.offsets[h];
    if (std::isfinite(z_off) && std::abs(z_off) < 128.0f) {
        p.z += z_off;
    }
    return p;
}

int32_t NavGraph::find_node_by_wc_id(int32_t wc_id) const noexcept {
    if (wc_id < 0) return -1;
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        if (m_nodes[i].wc_id == wc_id) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

int32_t NavGraph::find_nearest_node(const glm::vec3& pos, formats::AinNodeType required_type,
                                    float max_dist) const noexcept {
    int32_t best_idx = -1;
    float best_dist_sq = max_dist * max_dist;

    for (size_t i = 0; i < m_nodes.size(); ++i) {
        const formats::AinNode& n = m_nodes[i];
        if (n.type == formats::AinNodeType::Deleted) continue;
        if (required_type != formats::AinNodeType::Any && n.type != required_type) continue;

        const glm::vec3 d = n.origin - pos;
        // Weight vertical Z difference slightly higher for ground nodes so we prefer same-floor nodes
        const float z_weight = (required_type == formats::AinNodeType::Ground) ? 2.5f : 1.0f;
        const float dist_sq = d.x * d.x + d.y * d.y + (d.z * z_weight) * (d.z * z_weight);
        if (dist_sq < best_dist_sq) {
            best_dist_sq = dist_sq;
            best_idx = static_cast<int32_t>(i);
        }
    }
    return best_idx;
}

bool NavGraph::find_path_nodes(int32_t start_node, int32_t goal_node, formats::AinHull hull, uint8_t required_move_mask,
                               std::vector<glm::vec3>& out_waypoints) const {
    out_waypoints.clear();
    if (start_node < 0 || goal_node < 0) return false;
    const size_t n_count = m_nodes.size();
    if (static_cast<size_t>(start_node) >= n_count || static_cast<size_t>(goal_node) >= n_count) {
        return false;
    }

    if (start_node == goal_node) {
        out_waypoints.push_back(node_position(goal_node, hull));
        return true;
    }

    const uint32_t hull_idx = std::min<uint32_t>(static_cast<uint32_t>(hull), formats::k_ain_num_hulls - 1u);
    const glm::vec3 goal_pos = m_nodes[static_cast<size_t>(goal_node)].origin;

    struct OpenItem {
        float f_score;
        int32_t node;
        bool operator>(const OpenItem& other) const noexcept { return f_score > other.f_score; }
    };

    std::vector<float> g_score(n_count, std::numeric_limits<float>::infinity());
    std::vector<int32_t> came_from(n_count, -1);
    std::vector<uint8_t> closed(n_count, 0u);
    std::priority_queue<OpenItem, std::vector<OpenItem>, std::greater<OpenItem>> open;

    g_score[static_cast<size_t>(start_node)] = 0.0f;
    const float h_start = glm::distance(m_nodes[static_cast<size_t>(start_node)].origin, goal_pos);
    open.push(OpenItem{ h_start, start_node });

    while (!open.empty()) {
        const OpenItem cur = open.top();
        open.pop();

        const size_t u = static_cast<size_t>(cur.node);
        if (closed[u]) continue;
        closed[u] = 1u;

        if (cur.node == goal_node) {
            // Reconstruct path from goal_node back to start_node
            int32_t trace = goal_node;
            while (trace >= 0) {
                out_waypoints.push_back(node_position(trace, hull));
                if (trace == start_node) break;
                trace = came_from[static_cast<size_t>(trace)];
            }
            std::reverse(out_waypoints.begin(), out_waypoints.end());
            return true;
        }

        const float g_cur = g_score[u];
        for (const Edge& edge : m_adj[u]) {
            const uint8_t caps = edge.moves[hull_idx];
            if (required_move_mask != 0u && (caps & required_move_mask) == 0u) {
                continue;
            }
            const size_t v = static_cast<size_t>(edge.to);
            if (closed[v]) continue;

            const float tentative_g = g_cur + edge.cost;
            if (tentative_g < g_score[v]) {
                g_score[v] = tentative_g;
                came_from[v] = cur.node;
                const float h = glm::distance(m_nodes[v].origin, goal_pos);
                open.push(OpenItem{ tentative_g + h, edge.to });
            }
        }
    }

    return false;
}

bool NavGraph::find_path(const glm::vec3& start_pos, const glm::vec3& goal_pos, formats::AinHull hull,
                         uint8_t required_move_mask, std::vector<glm::vec3>& out_waypoints,
                         bool allow_direct_fallback) const {
    out_waypoints.clear();

    const formats::AinNodeType node_type =
        (required_move_mask & formats::k_ain_move_fly) != 0u ? formats::AinNodeType::Air : formats::AinNodeType::Ground;

    if (!m_nodes.empty()) {
        const int32_t start_node = find_nearest_node(start_pos, node_type);
        const int32_t goal_node = find_nearest_node(goal_pos, node_type);
        if (start_node >= 0 && goal_node >= 0) {
            if (find_path_nodes(start_node, goal_node, hull, required_move_mask, out_waypoints)) {
                // Avoid backtracking to start_node if we're already closer to the second waypoint
                if (out_waypoints.size() >= 2u) {
                    const float d0 = glm::distance(start_pos, out_waypoints[0]);
                    const float d1 = glm::distance(start_pos, out_waypoints[1]);
                    const float seg = glm::distance(out_waypoints[0], out_waypoints[1]);
                    if (d1 < seg && d0 > 16.0f) {
                        out_waypoints.erase(out_waypoints.begin());
                    }
                }
                // Append exact goal_pos if it differs noticeably from the final node
                if (out_waypoints.empty() || glm::distance(out_waypoints.back(), goal_pos) > 8.0f) {
                    out_waypoints.push_back(goal_pos);
                }
                return true;
            }
        }
    }

    if (allow_direct_fallback) {
        out_waypoints.push_back(goal_pos);
        return true;
    }
    return false;
}

} // namespace slw::sim
