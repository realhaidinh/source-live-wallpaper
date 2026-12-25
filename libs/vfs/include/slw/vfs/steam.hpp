#pragma once

#include "slw/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace slw::vfs {

inline constexpr uint32_t k_half_life2_app_id = 220;

// Parses Steam's libraryfolders.vdf (both legacy and modern nested formats) into library root paths.
[[nodiscard]] std::vector<std::filesystem::path> parse_library_folders_vdf(std::string_view vdf_text);

// Parses appmanifest_<appid>.acf to extract the "installdir" value (e.g. "Half-Life 2").
[[nodiscard]] Result<std::string> parse_app_manifest_install_dir(std::string_view acf_text);

// Discovers the installed Half-Life 2 'hl2' game directory containing gameinfo.txt:
// - Windows: Steam registry (HKCU / HKLM WOW6432Node) -> libraryfolders.vdf -> appmanifest_220.acf
// - Linux:   standard Steam roots (~/.steam/steam, ~/.local/share/Steam, Flatpak)
[[nodiscard]] Result<std::filesystem::path> find_hl2_game_dir();

} // namespace slw::vfs
