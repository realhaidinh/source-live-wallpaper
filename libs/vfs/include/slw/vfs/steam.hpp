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

struct ResolvedMapMount {
    std::filesystem::path game_dir;
    std::string map_name;
};

// Discovers the installed Half-Life 2 'hl2' game directory containing gameinfo.txt:
// - Windows: Steam registry (HKCU / HKLM WOW6432Node) -> libraryfolders.vdf -> appmanifest_220.acf
// - Linux:   standard Steam roots (~/.steam/steam, ~/.local/share/Steam, Flatpak)
[[nodiscard]] Result<std::filesystem::path> find_hl2_game_dir();

// Discovers bundled HL2 20th Anniversary sibling directories containing gameinfo.txt
// (hl2, episodic, ep2, lostcoast). For a standalone mod dir, returns { game_dir }.
[[nodiscard]] std::vector<std::filesystem::path> discover_hl2_episode_dirs(const std::filesystem::path& game_dir);

// Resolves a map name (optionally qualified as "<mod>:<map>", e.g. "lostcoast:background01")
// to the specific game/episode directory whose gameinfo.txt should be mounted.
[[nodiscard]] ResolvedMapMount resolve_hl2_map_game_dir(const std::filesystem::path& base_game_dir,
                                                        std::string_view map_name_or_path);

// Lists available maps across base_game_dir and its bundled episode siblings (hl2, episodic, ep2, lostcoast).
// Unique stems are returned unqualified (e.g. "ep1_background01"); collisions with an earlier mod
// are disambiguated as "<mod>:<stem>" (e.g. "lostcoast:background01", "episodic:credits").
[[nodiscard]] std::vector<std::string> list_hl2_available_maps(const std::filesystem::path& base_game_dir);

} // namespace slw::vfs
