#include "slw/sim/nav_graph.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace slw::sim {

void NavGraph::Clear() {
    m_nodes.clear();
    m_adj.clear();
    m_linkCount = 0;
}

void NavGraph::Load(const formats::AinGraph& ain) {
    Clear();
    if (ain.nodes.empty()) return;

    m_nodes = ain.nodes;
    m_adj.resize(m_nodes.size());
    m_linkCount = ain.links.size();

    for (const formats::AinLink& link : ain.links) {
        if (link.srcId < 0 || link.destId < 0) continue;
        const size_t u = static_cast<size_t>(link.srcId);
        const size_t v = static_cast<size_t>(link.destId);
        if (u >= m_nodes.size() || v >= m_nodes.size() || u == v) continue;

        const float dist = glm::distance(m_nodes[u].origin, m_nodes[v].origin);
        const float cost = std::max(dist, 1.0f);

        m_adj[u].push_back(Edge{ static_cast<int32_t>(v), cost, link.moves });
        m_adj[v].push_back(Edge{ static_cast<int32_t>(u), cost, link.moves });
    }
}

glm::vec3 NavGraph::NodePosition(int32_t idx, formats::AinHull hull) const noexcept {
    if (idx < 0 || static_cast<size_t>(idx) >= m_nodes.size()) {
        return glm::vec3(0.0f);
    }
    const formats::AinNode& n = m_nodes[static_cast<size_t>(idx)];
    const uint32_t h = std::min<uint32_t>(static_cast<uint32_t>(hull), formats::kAinNumHulls - 1u);
    glm::vec3 p = n.origin;
    const float zOff = n.offsets[h];
    if (std::isfinite(zOff) && std::abs(zOff) < 128.0f) {
        p.z += zOff;
    }
    return p;
}

int32_t NavGraph::FindNodeByWcId(int32_t wcId) const noexcept {
    if (wcId < 0) return -1;
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        if (m_nodes[i].wcId == wcId) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

int32_t NavGraph::FindNearestNode(
    const glm::vec3& pos,
    formats::AinNodeType requiredType,
    float maxDist) const noexcept {
    int32_t bestIdx = -1;
    float bestDistSq = maxDist * maxDist;

    for (size_t i = 0; i < m_nodes.size(); ++i) {
        const formats::AinNode& n = m_nodes[i];
        if (n.type == formats::AinNodeType::Deleted) continue;
        if (requiredType != formats::AinNodeType::Any && n.type != requiredType) continue;

        const glm::vec3 d = n.origin - pos;
        // Weight vertical Z difference slightly higher for ground nodes so we prefer same-floor nodes
        const float zWeight = (requiredType == formats::AinNodeType::Ground) ? 2.5f : 1.0f;
        const float distSq = d.x * d.x + d.y * d.y + (d.z * zWeight) * (d.z * zWeight);
        if (distSq < bestDistSq) {
            bestDistSq = distSq;
            bestIdx = static_cast<int32_t>(i);
        }
    }
    return bestIdx;
}

bool NavGraph::FindPathNodes(
    int32_t startNode,
    int32_t goalNode,
    formats::AinHull hull,
    uint8_t requiredMoveMask,
    std::vector<glm::vec3>& outWaypoints) const {
    outWaypoints.clear();
    if (startNode < 0 || goalNode < 0) return false;
    const size_t nCount = m_nodes.size();
    if (static_cast<size_t>(startNode) >= nCount || static_cast<size_t>(goalNode) >= nCount) {
        return false;
    }

    if (startNode == goalNode) {
        outWaypoints.push_back(NodePosition(goalNode, hull));
        return true;
    }

    const uint32_t hullIdx = std::min<uint32_t>(static_cast<uint32_t>(hull), formats::kAinNumHulls - 1u);
    const glm::vec3 goalPos = m_nodes[static_cast<size_t>(goalNode)].origin;

    struct OpenItem {
        float fScore;
        int32_t node;
        bool operator>(const OpenItem& other) const noexcept { return fScore > other.fScore; }
    };

    std::vector<float> gScore(nCount, std::numeric_limits<float>::infinity());
    std::vector<int32_t> cameFrom(nCount, -1);
    std::vector<uint8_t> closed(nCount, 0u);
    std::priority_queue<OpenItem, std::vector<OpenItem>, std::greater<OpenItem>> open;

    gScore[static_cast<size_t>(startNode)] = 0.0f;
    const float hStart = glm::distance(m_nodes[static_cast<size_t>(startNode)].origin, goalPos);
    open.push(OpenItem{ hStart, startNode });

    while (!open.empty()) {
        const OpenItem cur = open.top();
        open.pop();

        const size_t u = static_cast<size_t>(cur.node);
        if (closed[u]) continue;
        closed[u] = 1u;

        if (cur.node == goalNode) {
            // Reconstruct path from goalNode back to startNode
            int32_t trace = goalNode;
            while (trace >= 0) {
                outWaypoints.push_back(NodePosition(trace, hull));
                if (trace == startNode) break;
                trace = cameFrom[static_cast<size_t>(trace)];
            }
            std::reverse(outWaypoints.begin(), outWaypoints.end());
            return true;
        }

        const float gCur = gScore[u];
        for (const Edge& edge : m_adj[u]) {
            const uint8_t caps = edge.moves[hullIdx];
            if (requiredMoveMask != 0u && (caps & requiredMoveMask) == 0u) {
                continue;
            }
            const size_t v = static_cast<size_t>(edge.to);
            if (closed[v]) continue;

            const float tentativeG = gCur + edge.cost;
            if (tentativeG < gScore[v]) {
                gScore[v] = tentativeG;
                cameFrom[v] = cur.node;
                const float h = glm::distance(m_nodes[v].origin, goalPos);
                open.push(OpenItem{ tentativeG + h, edge.to });
            }
        }
    }

    return false;
}

bool NavGraph::FindPath(
    const glm::vec3& startPos,
    const glm::vec3& goalPos,
    formats::AinHull hull,
    uint8_t requiredMoveMask,
    std::vector<glm::vec3>& outWaypoints,
    bool allowDirectFallback) const {
    outWaypoints.clear();

    const formats::AinNodeType nodeType =
        (requiredMoveMask & formats::kAinMoveFly) != 0u
            ? formats::AinNodeType::Air
            : formats::AinNodeType::Ground;

    if (!m_nodes.empty()) {
        const int32_t startNode = FindNearestNode(startPos, nodeType);
        const int32_t goalNode = FindNearestNode(goalPos, nodeType);
        if (startNode >= 0 && goalNode >= 0) {
            if (FindPathNodes(startNode, goalNode, hull, requiredMoveMask, outWaypoints)) {
                // Avoid backtracking to startNode if we're already closer to the second waypoint
                if (outWaypoints.size() >= 2u) {
                    const float d0 = glm::distance(startPos, outWaypoints[0]);
                    const float d1 = glm::distance(startPos, outWaypoints[1]);
                    const float seg = glm::distance(outWaypoints[0], outWaypoints[1]);
                    if (d1 < seg && d0 > 16.0f) {
                        outWaypoints.erase(outWaypoints.begin());
                    }
                }
                // Append exact goalPos if it differs noticeably from the final node
                if (outWaypoints.empty() || glm::distance(outWaypoints.back(), goalPos) > 8.0f) {
                    outWaypoints.push_back(goalPos);
                }
                return true;
            }
        }
    }

    if (allowDirectFallback) {
        outWaypoints.push_back(goalPos);
        return true;
    }
    return false;
}

} // namespace slw::sim
