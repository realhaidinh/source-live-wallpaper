#pragma once

#include "slw/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace slw::vfs {

inline constexpr uint32_t kHalfLife2AppId = 220;

// Parses Steam's libraryfolders.vdf (both legacy and modern nested formats) into library root paths.
[[nodiscard]] std::vector<std::filesystem::path> ParseLibraryFoldersVdf(std::string_view vdfText);

// Parses appmanifest_<appid>.acf to extract the "installdir" value (e.g. "Half-Life 2").
[[nodiscard]] Result<std::string> ParseAppManifestInstallDir(std::string_view acfText);

// Discovers the installed Half-Life 2 'hl2' game directory containing gameinfo.txt:
// - Windows: Steam registry (HKCU / HKLM WOW6432Node) -> libraryfolders.vdf -> appmanifest_220.acf
// - Linux:   standard Steam roots (~/.steam/steam, ~/.local/share/Steam, Flatpak)
[[nodiscard]] Result<std::filesystem::path> FindHl2GameDir();

} // namespace slw::vfs
