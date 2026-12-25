#include "slw/formats/ain.hpp"

#include "slw/core/binary_reader.hpp"
#include "slw/core/string_util.hpp"

#include <glm/geometric.hpp>

#include <cmath>
#include <string>

namespace slw::formats {

namespace {

[[nodiscard]] std::string normalize_ain_path(std::string_view map_name_or_path) {
    std::string s(map_name_or_path);
    util::normalize_slashes_in_place(s);
    // Strip leading "maps/" if present
    if (util::starts_with_ignore_case(s, "maps/")) {
        s.erase(0, 5);
    }
    // Strip leading "graphs/" if already passed
    if (util::starts_with_ignore_case(s, "graphs/")) {
        s.erase(0, 7);
    }
    // Strip trailing ".bsp" or ".ain"
    if (util::ends_with_ignore_case(s, ".bsp") || util::ends_with_ignore_case(s, ".ain")) {
        s.erase(s.size() - 4u);
    }
    return "maps/graphs/" + s + ".ain";
}

} // namespace

int32_t AinGraph::find_node_by_wc_id(int32_t wc_id) const noexcept {
    if (wc_id < 0) return -1;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].wc_id == wc_id) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

Result<AinGraph> parse_ain(std::span<const std::byte> data) {
    // Header: int32 version, int32 map_version, int32 num_nodes (12 bytes)
    if (data.size() < 12u) {
        return make_error(ErrorCode::OutOfBounds, "AIN file too small for header");
    }

    size_t off = 0u;
    int32_t version = 0;
    int32_t map_version = 0;
    int32_t num_nodes_signed = 0;
    if (!util::read_le_checked(data, off, version) || !util::read_le_checked(data, off, map_version) ||
        !util::read_le_checked(data, off, num_nodes_signed)) {
        return make_error(ErrorCode::OutOfBounds, "AIN header truncated");
    }

    if (version != k_ain_version) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported AIN version {} (expected 37)", version);
    }
    if (num_nodes_signed < 0 || static_cast<uint32_t>(num_nodes_signed) > k_max_ain_nodes) {
        return make_error(ErrorCode::InvalidFormat, "AIN numNodes out of valid range");
    }

    const uint32_t num_nodes = static_cast<uint32_t>(num_nodes_signed);
    // Each v37 node record is 61 bytes:
    // vec3(12) + yaw(4) + offsets[10](40) + nodeType(1) + nodeInfo(2) + zone(2)
    constexpr size_t k_node_record_bytes = 61u;
    const size_t nodes_byte_count = static_cast<size_t>(num_nodes) * k_node_record_bytes;
    if (nodes_byte_count > data.size() - off) {
        return make_error(ErrorCode::OutOfBounds, "AIN node array exceeds file bounds");
    }

    AinGraph graph{};
    graph.version = version;
    graph.map_version = map_version;
    graph.nodes.resize(num_nodes);

    for (uint32_t i = 0; i < num_nodes; ++i) {
        AinNode& n = graph.nodes[i];
        uint8_t raw_type = 0;
        if (!util::read_le_checked(data, off, n.origin.x) || !util::read_le_checked(data, off, n.origin.y) ||
            !util::read_le_checked(data, off, n.origin.z) || !util::read_le_checked(data, off, n.yaw)) {
            return make_error(ErrorCode::OutOfBounds, "AIN node header truncated");
        }
        if (!std::isfinite(n.origin.x) || !std::isfinite(n.origin.y) || !std::isfinite(n.origin.z)) {
            return make_error(ErrorCode::InvalidFormat, "AIN node contains non-finite origin");
        }
        if (!std::isfinite(n.yaw)) n.yaw = 0.0f;
        for (uint32_t h = 0; h < k_ain_num_hulls; ++h) {
            if (!util::read_le_checked(data, off, n.offsets[h])) {
                return make_error(ErrorCode::OutOfBounds, "AIN node hull offsets truncated");
            }
            if (!std::isfinite(n.offsets[h])) n.offsets[h] = 0.0f;
        }
        if (!util::read_le_checked(data, off, raw_type) || !util::read_le_checked(data, off, n.info) ||
            !util::read_le_checked(data, off, n.zone)) {
            return make_error(ErrorCode::OutOfBounds, "AIN node trailer truncated");
        }
        n.type = (raw_type <= static_cast<uint8_t>(AinNodeType::Water)) ? static_cast<AinNodeType>(raw_type)
                                                                        : AinNodeType::Any;
    }

    int32_t num_links_signed = 0;
    if (!util::read_le_checked(data, off, num_links_signed)) {
        return make_error(ErrorCode::OutOfBounds, "AIN missing numLinks");
    }
    if (num_links_signed < 0 || static_cast<uint32_t>(num_links_signed) > k_max_ain_links) {
        return make_error(ErrorCode::InvalidFormat, "AIN numLinks out of valid range");
    }

    const uint32_t num_links = static_cast<uint32_t>(num_links_signed);
    // Each v37 link record is 14 bytes: int16 src_id + int16 dest_id + uint8 moves[10]
    constexpr size_t k_link_record_bytes = 14u;
    const size_t links_byte_count = static_cast<size_t>(num_links) * k_link_record_bytes;
    if (links_byte_count > data.size() - off) {
        return make_error(ErrorCode::OutOfBounds, "AIN link array exceeds file bounds");
    }

    graph.links.reserve(num_links);
    for (uint32_t i = 0; i < num_links; ++i) {
        AinLink link{};
        if (!util::read_le_checked(data, off, link.src_id) || !util::read_le_checked(data, off, link.dest_id)) {
            return make_error(ErrorCode::OutOfBounds, "AIN link endpoints truncated");
        }
        for (uint32_t h = 0; h < k_ain_num_hulls; ++h) {
            if (!util::read_le_checked(data, off, link.moves[h])) {
                return make_error(ErrorCode::OutOfBounds, "AIN link moves truncated");
            }
        }
        // Validate endpoint indices against node table
        if (link.src_id >= 0 && link.dest_id >= 0 && static_cast<uint32_t>(link.src_id) < num_nodes &&
            static_cast<uint32_t>(link.dest_id) < num_nodes && link.src_id != link.dest_id) {
            graph.links.push_back(link);
        }
    }

    // Optional trailing WC lookup table (num_nodes * int32_t)
    const size_t lookup_bytes = static_cast<size_t>(num_nodes) * sizeof(int32_t);
    if (lookup_bytes <= data.size() - off) {
        for (uint32_t i = 0; i < num_nodes; ++i) {
            int32_t wc_id = -1;
            if (!util::read_le_checked(data, off, wc_id)) break;
            graph.nodes[i].wc_id = wc_id;
        }
    }

    return graph;
}

Result<AinGraph> load_ain_from_vfs(const vfs::FileSystem& vfs, std::string_view map_name_or_path) {
    const std::string ain_path = normalize_ain_path(map_name_or_path);
    auto file_res = vfs.read_file(ain_path);
    if (!file_res) {
        return std::unexpected(file_res.error());
    }
    return parse_ain(file_res->data);
}

AinGraph build_fallback_ain_from_entities(const EntityList& entities, float max_ground_link_dist,
                                          float max_air_link_dist) {
    AinGraph graph{};
    graph.version = k_ain_version;
    graph.map_version = 0;

    for (const Entity& ent : entities.entities) {
        const std::string_view cls = ent.class_name();
        AinNodeType type = AinNodeType::Any;
        if (util::equals_ignore_case(cls, "info_node") || util::equals_ignore_case(cls, "info_node_hint")) {
            type = AinNodeType::Ground;
        } else if (util::equals_ignore_case(cls, "info_node_air") ||
                   util::equals_ignore_case(cls, "info_node_air_hint")) {
            type = AinNodeType::Air;
        } else if (util::equals_ignore_case(cls, "info_node_climb")) {
            type = AinNodeType::Climb;
        } else {
            continue;
        }

        AinNode node{};
        node.origin = ent.origin();
        node.yaw = ent.angles().y;
        node.type = type;
        node.wc_id = ent.find_int("nodeid").value_or(-1);
        graph.nodes.push_back(node);
        if (graph.nodes.size() >= k_max_ain_nodes) break;
    }

    const size_t count = graph.nodes.size();
    const float max_ground_sq = max_ground_link_dist * max_ground_link_dist;
    const float max_air_sq = max_air_link_dist * max_air_link_dist;

    for (size_t i = 0; i < count; ++i) {
        const AinNode& a = graph.nodes[i];
        for (size_t j = i + 1; j < count; ++j) {
            const AinNode& b = graph.nodes[j];
            if (a.type != b.type) continue;
            const glm::vec3 d = b.origin - a.origin;
            const float dist_sq = glm::dot(d, d);

            if (a.type == AinNodeType::Ground && dist_sq <= max_ground_sq && std::abs(d.z) <= 96.0f) {
                if (graph.links.size() >= k_max_ain_links) return graph;
                AinLink link{};
                link.src_id = static_cast<int16_t>(i);
                link.dest_id = static_cast<int16_t>(j);
                link.moves.fill(k_ain_move_ground);
                graph.links.push_back(link);
            } else if (a.type == AinNodeType::Air && dist_sq <= max_air_sq) {
                if (graph.links.size() >= k_max_ain_links) return graph;
                AinLink link{};
                link.src_id = static_cast<int16_t>(i);
                link.dest_id = static_cast<int16_t>(j);
                link.moves.fill(k_ain_move_fly);
                graph.links.push_back(link);
            }
        }
    }

    return graph;
}

} // namespace slw::formats
