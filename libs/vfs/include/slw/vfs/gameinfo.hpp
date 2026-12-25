#pragma once

#include "slw/core/error.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace slw::vfs {

struct SearchPathEntry {
    std::string key;                // e.g. "game+mod", "game", "platform"
    std::filesystem::path resolved; // resolved filesystem path (directory or .vpk)
    bool is_wildcard = false;       // true when originally ended with /* (e.g. hl2/custom/*)
};

// Parses a gameinfo.txt buffer and resolves FileSystem -> SearchPaths in declaration order.
// Resolves |gameinfo_path| -> game_dir, |all_source_engine_paths| -> game_dir.parent_path(),
// and relative paths against game_dir.parent_path() (Source Engine convention).
[[nodiscard]] Result<std::vector<SearchPathEntry>> parse_game_info_search_paths(std::string_view game_info_text,
                                                                                const std::filesystem::path& game_dir);

// Loads <game_dir>/gameinfo.txt from disk and returns its resolved SearchPaths.
[[nodiscard]] Result<std::vector<SearchPathEntry>> load_game_info_search_paths(const std::filesystem::path& game_dir);

} // namespace slw::vfs
