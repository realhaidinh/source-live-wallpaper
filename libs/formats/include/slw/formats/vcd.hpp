#pragma once

#include "slw/core/error.hpp"
#include "slw/vfs/vfs.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace slw::formats {

inline constexpr size_t k_max_scene_bytes = 4ull * 1024ull * 1024ull; // 4 MiB cap

struct VcdSpeakEvent {
    float start_time = 0.0f;
    float end_time = 0.0f;
    std::string actor_name;
    std::string sound_name;
    float volume = 1.0f;
    int32_t pitch = 100;
};

struct ParsedVcdScene {
    std::vector<VcdSpeakEvent> speak_events;
    float duration = 0.0f;
};

// Valve Source Engine CRC32 of a normalized scene path (lowercase, backslash separators).
[[nodiscard]] uint32_t valve_scene_crc32(std::string_view scene_path) noexcept;

// Parses a loose text .vcd file (audio-only speak event extraction).
[[nodiscard]] Result<ParsedVcdScene> parse_vcd_text(std::string_view text);

// Parses a binary .bvcd payload using the scenes.image string table (or empty table for standalone).
[[nodiscard]] Result<ParsedVcdScene> parse_bvcd(std::span<const std::byte> bytes,
                                                std::span<const std::string> string_table = {});

class ScenesImage {
public:
    void clear();
    [[nodiscard]] bool empty() const noexcept { return m_entries.empty(); }
    [[nodiscard]] size_t scene_count() const noexcept { return m_entries.size(); }

    [[nodiscard]] VoidResult load_from_bytes(std::vector<std::byte> raw_bytes);
    [[nodiscard]] VoidResult load_from_vfs(const vfs::FileSystem& vfs,
                                           std::string_view path = "scenes/scenes.image");

    [[nodiscard]] Result<ParsedVcdScene> find_and_parse(std::string_view scene_path) const;

private:
    struct Entry {
        uint32_t data_offset = 0;
        uint32_t data_length = 0;
    };

    std::vector<std::byte> m_data;
    std::vector<std::string> m_strings;
    std::unordered_map<uint32_t, Entry> m_entries;
};

// Resolves a scene path against ScenesImage first, falling back to a loose .vcd file in VFS.
[[nodiscard]] Result<ParsedVcdScene> load_scene_from_vfs(const vfs::FileSystem& vfs, const ScenesImage* scenes_image,
                                                         std::string_view scene_path);

} // namespace slw::formats
