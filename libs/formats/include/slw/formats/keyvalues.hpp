#pragma once

#include "slw/core/error.hpp"

#include <glm/vec3.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

struct KvNode {
    std::string key;
    std::string value;
    std::vector<KvNode> children;
    bool isSection = false;

    // Case-insensitive child lookup (first matching key).
    [[nodiscard]] const KvNode* FindChild(std::string_view childKey) const noexcept;
    [[nodiscard]] KvNode* FindChild(std::string_view childKey) noexcept;

    [[nodiscard]] std::optional<std::string_view> FindString(std::string_view childKey) const noexcept;
    [[nodiscard]] std::optional<int32_t> FindInt(std::string_view childKey) const noexcept;
    [[nodiscard]] std::optional<float> FindFloat(std::string_view childKey) const noexcept;
    [[nodiscard]] std::optional<bool> FindBool(std::string_view childKey) const noexcept;

    // Parses Source color/vector literals: "[r g b]" (0..1 floats), "{r g b}" (0..255 bytes), or "x y z".
    [[nodiscard]] std::optional<glm::vec3> FindColorOrVec3(std::string_view childKey) const noexcept;

    // Upsert (for Patch "insert"): overwrites existing key or appends if missing; merges sections recursively.
    void MergeInsert(const KvNode& src);

    // Replace-if-present (for Patch "replace"): updates keys that already exist; recurses into matching sections.
    void MergeReplace(const KvNode& src);
};

// Parses a Valve KeyValues1 document (e.g. VMT).
// Preserves literal backslashes inside quoted strings (Source Engine VMT convention).
// Guards against excessive nesting depth for untrusted/fuzzed input.
[[nodiscard]] Result<KvNode> ParseKeyValues(std::string_view text, uint32_t maxDepth = 64);

} // namespace slw::formats
