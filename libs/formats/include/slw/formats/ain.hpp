#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/entity.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/vec3.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace slw::formats {

inline constexpr int32_t  kAinVersion        = 37;
inline constexpr uint32_t kAinNumHulls       = 10u;
inline constexpr uint32_t kMaxAinNodes       = 32767u; // int16_t link index limit
inline constexpr uint32_t kMaxAinLinks       = 524288u;

// Source Engine Hull_t indices (NUM_HULLS = 10 in Source 2004-2013).
enum class AinHull : uint8_t {
    Human        = 0,
    SmallCentered = 1,
    WideHuman    = 2,
    Tiny         = 3,
    WideShort    = 4,
    Medium       = 5,
    TinyCentered = 6,
    Large        = 7,
    LargeCentered = 8,
    MediumTall   = 9,
};

// Source Engine NodeType_e values stored in .ain node records.
enum class AinNodeType : uint8_t {
    Any     = 0,
    Deleted = 1,
    Ground  = 2,
    Air     = 3,
    Climb   = 4,
    Water   = 5,
};

// Source Engine Capability_t movement bits stored in AinLink::moves[hull].
inline constexpr uint8_t kAinMoveGround = 1u << 0u;
inline constexpr uint8_t kAinMoveJump   = 1u << 1u;
inline constexpr uint8_t kAinMoveFly    = 1u << 2u;
inline constexpr uint8_t kAinMoveClimb  = 1u << 3u;
inline constexpr uint8_t kAinMoveSwim   = 1u << 4u;

struct AinNode {
    glm::vec3 origin{ 0.0f };
    float yaw = 0.0f;
    std::array<float, kAinNumHulls> offsets{}; // Per-hull vertical Z offset from node origin
    AinNodeType type = AinNodeType::Ground;
    uint16_t info = 0;
    int16_t zone = 0;
    int32_t wcId = -1; // Hammer / WorldCraft nodeid from WC lookup table
};

struct AinLink {
    int16_t srcId = -1;
    int16_t destId = -1;
    std::array<uint8_t, kAinNumHulls> moves{}; // Per-hull movement capability bitmask
};

struct AinGraph {
    int32_t version = kAinVersion;
    int32_t mapVersion = 0;
    std::vector<AinNode> nodes;
    std::vector<AinLink> links;

    [[nodiscard]] bool Empty() const noexcept { return nodes.empty(); }

    // Finds node index by Hammer WorldCraft nodeid (-1 if not found).
    [[nodiscard]] int32_t FindNodeByWcId(int32_t wcId) const noexcept;
};

// Bounds-checked parser for Source Engine v37 .ain nodegraph files.
[[nodiscard]] Result<AinGraph> ParseAin(std::span<const std::byte> data);

// Loads maps/graphs/<mapName>.ain from VFS. Returns NotFound if absent.
[[nodiscard]] Result<AinGraph> LoadAinFromVfs(
    const vfs::FileSystem& vfs,
    std::string_view mapNameOrPath);

// Fallback graph builder when no .ain file exists for a map:
// extracts info_node / info_node_hint / info_node_air / info_node_air_hint entities
// and creates proximity links within maxLinkDist (default 384 Hammer units).
[[nodiscard]] AinGraph BuildFallbackAinFromEntities(
    const EntityList& entities,
    float maxGroundLinkDist = 384.0f,
    float maxAirLinkDist = 768.0f);

} // namespace slw::formats
