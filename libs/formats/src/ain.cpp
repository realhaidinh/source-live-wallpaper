#include "slw/formats/ain.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace slw::formats {

namespace {

template <typename T>
[[nodiscard]] bool ReadLE(std::span<const std::byte> data, size_t& offset, T& out) noexcept {
    if (offset > data.size() || sizeof(T) > data.size() - offset) {
        return false;
    }
    std::memcpy(&out, data.data() + offset, sizeof(T));
    offset += sizeof(T);
    return true;
}

[[nodiscard]] bool EqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32) : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32) : cb;
        if (la != lb) return false;
    }
    return true;
}

[[nodiscard]] std::string NormalizeAinPath(std::string_view mapNameOrPath) {
    std::string s(mapNameOrPath);
    std::replace(s.begin(), s.end(), '\\', '/');
    // Strip leading "maps/" if present
    if (s.size() >= 5u) {
        std::string prefix = s.substr(0, 5);
        for (char& c : prefix) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
        }
        if (prefix == "maps/") {
            s.erase(0, 5);
        }
    }
    // Strip leading "graphs/" if already passed
    if (s.size() >= 7u) {
        std::string prefix = s.substr(0, 7);
        for (char& c : prefix) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
        }
        if (prefix == "graphs/") {
            s.erase(0, 7);
        }
    }
    // Strip trailing ".bsp" or ".ain"
    if (s.size() >= 4u) {
        std::string ext = s.substr(s.size() - 4u);
        for (char& c : ext) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
        }
        if (ext == ".bsp" || ext == ".ain") {
            s.erase(s.size() - 4u);
        }
    }
    return "maps/graphs/" + s + ".ain";
}

} // namespace

int32_t AinGraph::FindNodeByWcId(int32_t wcId) const noexcept {
    if (wcId < 0) return -1;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].wcId == wcId) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

Result<AinGraph> ParseAin(std::span<const std::byte> data) {
    // Header: int32 version, int32 mapVersion, int32 numNodes (12 bytes)
    if (data.size() < 12u) {
        return MakeError(ErrorCode::OutOfBounds, "AIN file too small for header");
    }

    size_t off = 0u;
    int32_t version = 0;
    int32_t mapVersion = 0;
    int32_t numNodesSigned = 0;
    if (!ReadLE(data, off, version) ||
        !ReadLE(data, off, mapVersion) ||
        !ReadLE(data, off, numNodesSigned)) {
        return MakeError(ErrorCode::OutOfBounds, "AIN header truncated");
    }

    if (version != kAinVersion) {
        return MakeError(ErrorCode::UnsupportedFeature,
            "Unsupported AIN version {} (expected 37)", version);
    }
    if (numNodesSigned < 0 || static_cast<uint32_t>(numNodesSigned) > kMaxAinNodes) {
        return MakeError(ErrorCode::InvalidFormat, "AIN numNodes out of valid range");
    }

    const uint32_t numNodes = static_cast<uint32_t>(numNodesSigned);
    // Each v37 node record is 61 bytes:
    // vec3(12) + yaw(4) + offsets[10](40) + nodeType(1) + nodeInfo(2) + zone(2)
    constexpr size_t kNodeRecordBytes = 61u;
    const size_t nodesByteCount = static_cast<size_t>(numNodes) * kNodeRecordBytes;
    if (nodesByteCount > data.size() - off) {
        return MakeError(ErrorCode::OutOfBounds, "AIN node array exceeds file bounds");
    }

    AinGraph graph{};
    graph.version = version;
    graph.mapVersion = mapVersion;
    graph.nodes.resize(numNodes);

    for (uint32_t i = 0; i < numNodes; ++i) {
        AinNode& n = graph.nodes[i];
        uint8_t rawType = 0;
        if (!ReadLE(data, off, n.origin.x) ||
            !ReadLE(data, off, n.origin.y) ||
            !ReadLE(data, off, n.origin.z) ||
            !ReadLE(data, off, n.yaw)) {
            return MakeError(ErrorCode::OutOfBounds, "AIN node header truncated");
        }
        if (!std::isfinite(n.origin.x) || !std::isfinite(n.origin.y) || !std::isfinite(n.origin.z)) {
            return MakeError(ErrorCode::InvalidFormat, "AIN node contains non-finite origin");
        }
        if (!std::isfinite(n.yaw)) n.yaw = 0.0f;
        for (uint32_t h = 0; h < kAinNumHulls; ++h) {
            if (!ReadLE(data, off, n.offsets[h])) {
                return MakeError(ErrorCode::OutOfBounds, "AIN node hull offsets truncated");
            }
            if (!std::isfinite(n.offsets[h])) n.offsets[h] = 0.0f;
        }
        if (!ReadLE(data, off, rawType) ||
            !ReadLE(data, off, n.info) ||
            !ReadLE(data, off, n.zone)) {
            return MakeError(ErrorCode::OutOfBounds, "AIN node trailer truncated");
        }
        n.type = (rawType <= static_cast<uint8_t>(AinNodeType::Water))
            ? static_cast<AinNodeType>(rawType)
            : AinNodeType::Any;
    }

    int32_t numLinksSigned = 0;
    if (!ReadLE(data, off, numLinksSigned)) {
        return MakeError(ErrorCode::OutOfBounds, "AIN missing numLinks");
    }
    if (numLinksSigned < 0 || static_cast<uint32_t>(numLinksSigned) > kMaxAinLinks) {
        return MakeError(ErrorCode::InvalidFormat, "AIN numLinks out of valid range");
    }

    const uint32_t numLinks = static_cast<uint32_t>(numLinksSigned);
    // Each v37 link record is 14 bytes: int16 srcId + int16 destId + uint8 moves[10]
    constexpr size_t kLinkRecordBytes = 14u;
    const size_t linksByteCount = static_cast<size_t>(numLinks) * kLinkRecordBytes;
    if (linksByteCount > data.size() - off) {
        return MakeError(ErrorCode::OutOfBounds, "AIN link array exceeds file bounds");
    }

    graph.links.reserve(numLinks);
    for (uint32_t i = 0; i < numLinks; ++i) {
        AinLink link{};
        if (!ReadLE(data, off, link.srcId) ||
            !ReadLE(data, off, link.destId)) {
            return MakeError(ErrorCode::OutOfBounds, "AIN link endpoints truncated");
        }
        for (uint32_t h = 0; h < kAinNumHulls; ++h) {
            if (!ReadLE(data, off, link.moves[h])) {
                return MakeError(ErrorCode::OutOfBounds, "AIN link moves truncated");
            }
        }
        // Validate endpoint indices against node table
        if (link.srcId >= 0 && link.destId >= 0 &&
            static_cast<uint32_t>(link.srcId) < numNodes &&
            static_cast<uint32_t>(link.destId) < numNodes &&
            link.srcId != link.destId) {
            graph.links.push_back(link);
        }
    }

    // Optional trailing WC lookup table (numNodes * int32_t)
    const size_t lookupBytes = static_cast<size_t>(numNodes) * sizeof(int32_t);
    if (lookupBytes <= data.size() - off) {
        for (uint32_t i = 0; i < numNodes; ++i) {
            int32_t wcId = -1;
            if (!ReadLE(data, off, wcId)) break;
            graph.nodes[i].wcId = wcId;
        }
    }

    return graph;
}

Result<AinGraph> LoadAinFromVfs(
    const vfs::FileSystem& vfs,
    std::string_view mapNameOrPath) {
    const std::string ainPath = NormalizeAinPath(mapNameOrPath);
    auto fileRes = vfs.ReadFile(ainPath);
    if (!fileRes) {
        return std::unexpected(fileRes.error());
    }
    return ParseAin(fileRes->data);
}

AinGraph BuildFallbackAinFromEntities(
    const EntityList& entities,
    float maxGroundLinkDist,
    float maxAirLinkDist) {
    AinGraph graph{};
    graph.version = kAinVersion;
    graph.mapVersion = 0;

    for (const Entity& ent : entities.entities) {
        const std::string_view cls = ent.ClassName();
        AinNodeType type = AinNodeType::Any;
        if (EqualsIgnoreCase(cls, "info_node") || EqualsIgnoreCase(cls, "info_node_hint")) {
            type = AinNodeType::Ground;
        } else if (EqualsIgnoreCase(cls, "info_node_air") || EqualsIgnoreCase(cls, "info_node_air_hint")) {
            type = AinNodeType::Air;
        } else if (EqualsIgnoreCase(cls, "info_node_climb")) {
            type = AinNodeType::Climb;
        } else {
            continue;
        }

        AinNode node{};
        node.origin = ent.Origin();
        node.yaw = ent.Angles().y;
        node.type = type;
        node.wcId = ent.FindInt("nodeid").value_or(-1);
        graph.nodes.push_back(node);
        if (graph.nodes.size() >= kMaxAinNodes) break;
    }

    const size_t count = graph.nodes.size();
    const float maxGroundSq = maxGroundLinkDist * maxGroundLinkDist;
    const float maxAirSq = maxAirLinkDist * maxAirLinkDist;

    for (size_t i = 0; i < count; ++i) {
        const AinNode& a = graph.nodes[i];
        for (size_t j = i + 1; j < count; ++j) {
            const AinNode& b = graph.nodes[j];
            if (a.type != b.type) continue;
            const glm::vec3 d = b.origin - a.origin;
            const float distSq = glm::dot(d, d);

            if (a.type == AinNodeType::Ground && distSq <= maxGroundSq && std::abs(d.z) <= 96.0f) {
                if (graph.links.size() >= kMaxAinLinks) return graph;
                AinLink link{};
                link.srcId = static_cast<int16_t>(i);
                link.destId = static_cast<int16_t>(j);
                link.moves.fill(kAinMoveGround);
                graph.links.push_back(link);
            } else if (a.type == AinNodeType::Air && distSq <= maxAirSq) {
                if (graph.links.size() >= kMaxAinLinks) return graph;
                AinLink link{};
                link.srcId = static_cast<int16_t>(i);
                link.destId = static_cast<int16_t>(j);
                link.moves.fill(kAinMoveFly);
                graph.links.push_back(link);
            }
        }
    }

    return graph;
}

} // namespace slw::formats
