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
    bool isWildcard = false;        // true when originally ended with /* (e.g. hl2/custom/*)
};

// Parses a gameinfo.txt buffer and resolves FileSystem -> SearchPaths in declaration order.
// Resolves |gameinfo_path| -> gameDir, |all_source_engine_paths| -> gameDir.parent_path(),
// and relative paths against gameDir.parent_path() (Source Engine convention).
[[nodiscard]] Result<std::vector<SearchPathEntry>> ParseGameInfoSearchPaths(
    std::string_view gameInfoText,
    const std::filesystem::path& gameDir);

// Loads <gameDir>/gameinfo.txt from disk and returns its resolved SearchPaths.
[[nodiscard]] Result<std::vector<SearchPathEntry>> LoadGameInfoSearchPaths(
    const std::filesystem::path& gameDir);

} // namespace slw::vfs
