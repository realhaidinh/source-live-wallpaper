#pragma once

#include "slw/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slw::vfs {

inline constexpr uint32_t k_half_life2_app_id = 220;
inline constexpr uint32_t k_black_mesa_app_id = 362890;

struct InstalledGame {
    std::string id;
    std::string display_name;
    uint32_t app_id = 0;
    std::filesystem::path game_dir;
};

// Parses Steam's libraryfolders.vdf (both legacy and modern nested formats) into library root paths.
[[nodiscard]] std::vector<std::filesystem::path> parse_library_folders_vdf(std::string_view vdf_text);

// Parses appmanifest_<appid>.acf to extract the "installdir" value (e.g. "Half-Life 2").
[[nodiscard]] Result<std::string> parse_app_manifest_install_dir(std::string_view acf_text);

struct ResolvedMapMount {
    std::filesystem::path game_dir;
    std::string map_name;
};

// Discovers all supported Source Engine games installed in the user's Steam libraries (in catalog order).
[[nodiscard]] std::vector<InstalledGame> discover_installed_games();

// Discovers all supported Source Engine games within the provided Steam library root paths (in catalog order).
[[nodiscard]] std::vector<InstalledGame>
discover_installed_games_in_libraries(std::span<const std::filesystem::path> libraries);

// Looks up a supported game's mod directory by catalog id (e.g. "hl2", "bms"), case-insensitively.
[[nodiscard]] Result<std::filesystem::path> find_game_dir(std::string_view game_id);

// Discovers the installed Half-Life 2 'hl2' game directory containing gameinfo.txt:
// - Windows: Steam registry (HKCU / HKLM WOW6432Node) -> libraryfolders.vdf -> appmanifest_220.acf
// - Linux:   standard Steam roots (~/.steam/steam, ~/.local/share/Steam, Flatpak)
[[nodiscard]] Result<std::filesystem::path> find_hl2_game_dir();

// Discovers bundled HL2 20th Anniversary sibling directories containing gameinfo.txt
// (hl2, episodic, ep2, lostcoast). For a standalone mod dir, returns { game_dir }.
[[nodiscard]] std::vector<std::filesystem::path> discover_hl2_episode_dirs(const std::filesystem::path& game_dir);

// Resolves a map name (optionally qualified as "<mod>:<map>", e.g. "lostcoast:background01")
// to the specific game/episode directory whose gameinfo.txt should be mounted.
[[nodiscard]] ResolvedMapMount resolve_map_game_dir(const std::filesystem::path& base_game_dir,
                                                    std::string_view map_name_or_path);

// Backward-compatible wrapper for resolve_map_game_dir().
[[nodiscard]] ResolvedMapMount resolve_hl2_map_game_dir(const std::filesystem::path& base_game_dir,
                                                        std::string_view map_name_or_path);

// Lists available maps across base_game_dir and its bundled episode siblings (hl2, episodic, ep2, lostcoast),
// scanning both loose maps/*.bsp files and mod-local VPK archives referenced by gameinfo.txt.
// Unique stems are returned unqualified (e.g. "ep1_background01"); collisions with an earlier mod
// are disambiguated as "<mod>:<stem>" (e.g. "lostcoast:background01", "episodic:credits").
[[nodiscard]] std::vector<std::string> list_available_maps(const std::filesystem::path& base_game_dir);

// Backward-compatible wrapper for list_available_maps().
[[nodiscard]] std::vector<std::string> list_hl2_available_maps(const std::filesystem::path& base_game_dir);

} // namespace slw::vfs
