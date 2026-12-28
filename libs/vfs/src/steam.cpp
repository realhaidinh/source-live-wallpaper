#include "slw/vfs/steam.hpp"
#include "slw/core/file_util.hpp"
#include "slw/core/string_util.hpp"
#include "slw/vfs/gameinfo.hpp"
#include "slw/vfs/vpk.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <unordered_set>

#ifdef _WIN32
#include <windows.h>
#endif

namespace slw::vfs {

namespace {

// Simple quoted-string VDF/ACF tokenizer handling \\ and \" escapes and // comments.
bool next_vdf_token(std::string_view src, size_t& pos, std::string& out, bool& quoted) {
    out.clear();
    quoted = false;
    while (pos < src.size()) {
        const char c = src[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ++pos;
            continue;
        }
        if (c == '/' && pos + 1 < src.size() && src[pos + 1] == '/') {
            pos += 2;
            while (pos < src.size() && src[pos] != '\n')
                ++pos;
            continue;
        }
        break;
    }
    if (pos >= src.size()) return false;

    if (src[pos] == '{' || src[pos] == '}') {
        out.push_back(src[pos++]);
        return true;
    }
    if (src[pos] == '"') {
        quoted = true;
        ++pos;
        while (pos < src.size() && src[pos] != '"') {
            if (src[pos] == '\\' && pos + 1 < src.size() && (src[pos + 1] == '\\' || src[pos + 1] == '"')) {
                out.push_back(src[pos + 1]);
                pos += 2;
            } else {
                out.push_back(src[pos++]);
            }
        }
        if (pos < src.size() && src[pos] == '"') ++pos;
        return true;
    }

    while (pos < src.size()) {
        const char c = src[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '{' || c == '}' || c == '"') {
            break;
        }
        out.push_back(c);
        ++pos;
    }
    return !out.empty();
}

#ifdef _WIN32
std::filesystem::path query_steam_registry_path() {
    struct RegEntry {
        HKEY root;
        const wchar_t* subkey;
        const wchar_t* value;
    };
    const RegEntry candidates[] = {
        { HKEY_CURRENT_USER, L"Software\\Valve\\Steam", L"SteamPath" },
        { HKEY_LOCAL_MACHINE, L"SOFTWARE\\WOW6432Node\\Valve\\Steam", L"InstallPath" },
        { HKEY_LOCAL_MACHINE, L"SOFTWARE\\Valve\\Steam", L"InstallPath" },
    };

    for (const auto& c : candidates) {
        DWORD byte_size = 0;
        LSTATUS st = RegGetValueW(c.root, c.subkey, c.value, RRF_RT_REG_SZ, nullptr, nullptr, &byte_size);
        if (st == ERROR_SUCCESS && byte_size > sizeof(wchar_t)) {
            std::wstring buf(byte_size / sizeof(wchar_t), L'\0');
            st = RegGetValueW(c.root, c.subkey, c.value, RRF_RT_REG_SZ, nullptr, buf.data(), &byte_size);
            if (st == ERROR_SUCCESS) {
                while (!buf.empty() && buf.back() == L'\0')
                    buf.pop_back();
                if (!buf.empty()) {
                    return std::filesystem::path(buf);
                }
            }
        }
    }
    return {};
}
#endif

std::vector<std::filesystem::path> find_steam_roots() {
    std::vector<std::filesystem::path> roots;
#ifdef _WIN32
    if (auto p = query_steam_registry_path(); !p.empty()) {
        roots.push_back(std::move(p));
    }
#else
    if (const char* home = std::getenv("HOME"); home && *home) {
        const std::filesystem::path h(home);
        for (const auto& rel : { std::filesystem::path(".steam/steam"), std::filesystem::path(".local/share/Steam"),
                                 std::filesystem::path(".var/app/com.valvesoftware.Steam/.local/share/Steam") }) {
            std::error_code ec;
            auto cand = h / rel;
            if (std::filesystem::is_directory(cand, ec)) {
                roots.push_back(std::move(cand));
            }
        }
    }
#endif
    return roots;
}

} // namespace

std::vector<std::filesystem::path> parse_library_folders_vdf(std::string_view vdf_text) {
    std::vector<std::filesystem::path> paths;
    size_t pos = 0;
    std::string tok;
    bool quoted = false;
    int depth = 0;

    while (next_vdf_token(vdf_text, pos, tok, quoted)) {
        if (!quoted && tok == "{") {
            ++depth;
            continue;
        }
        if (!quoted && tok == "}") {
            if (depth > 0) --depth;
            continue;
        }

        const std::string lower_key = util::to_lower_ascii(tok);
        std::string next_tok;
        bool next_quoted = false;
        if (!next_vdf_token(vdf_text, pos, next_tok, next_quoted)) {
            break;
        }

        if (!next_quoted && next_tok == "{") {
            ++depth;
            continue;
        }

        // Modern format (depth 2): "path" "D:\\SteamLibrary"
        // Legacy format (depth 1): "1" "D:\\SteamLibrary"
        if ((depth == 2 && lower_key == "path") || (depth == 1 && util::is_all_digits(lower_key))) {
            if (!next_tok.empty()) {
                std::filesystem::path p(next_tok);
                if (std::find(paths.begin(), paths.end(), p) == paths.end()) {
                    paths.push_back(std::move(p));
                }
            }
        }
    }

    return paths;
}

Result<std::string> parse_app_manifest_install_dir(std::string_view acf_text) {
    size_t pos = 0;
    std::string tok;
    bool quoted = false;
    int depth = 0;

    while (next_vdf_token(acf_text, pos, tok, quoted)) {
        if (!quoted && tok == "{") {
            ++depth;
            continue;
        }
        if (!quoted && tok == "}") {
            if (depth > 0) --depth;
            continue;
        }

        const std::string lower_key = util::to_lower_ascii(tok);
        std::string val;
        bool val_quoted = false;
        if (!next_vdf_token(acf_text, pos, val, val_quoted)) {
            break;
        }

        if (!val_quoted && val == "{") {
            ++depth;
            continue;
        }

        if (depth == 1 && lower_key == "installdir" && !val.empty()) {
            return val;
        }
    }

    return make_error(ErrorCode::InvalidFormat, "appmanifest missing 'installdir' field");
}

namespace {

struct GameCatalogEntry {
    std::string_view id;
    std::string_view display_name;
    uint32_t app_id;
    std::string_view mod_dir;
    std::string_view fallback_install_dir;
};

constexpr std::array<GameCatalogEntry, 2> k_game_catalog = { {
    { "hl2", "Half-Life 2", k_half_life2_app_id, "hl2", "Half-Life 2" },
    { "bms", "Black Mesa", k_black_mesa_app_id, "bms", "Black Mesa" },
} };

std::vector<std::filesystem::path> gather_steam_libraries() {
    auto steam_roots = find_steam_roots();
    std::vector<std::filesystem::path> libraries;
    for (const auto& root : steam_roots) {
        if (std::find(libraries.begin(), libraries.end(), root) == libraries.end()) {
            libraries.push_back(root);
        }
        const auto vdf_path = root / "steamapps" / "libraryfolders.vdf";
        if (auto vdf_text = util::read_text_file(vdf_path); vdf_text && !vdf_text->empty()) {
            for (auto& lib : parse_library_folders_vdf(*vdf_text)) {
                if (std::find(libraries.begin(), libraries.end(), lib) == libraries.end()) {
                    libraries.push_back(std::move(lib));
                }
            }
        }
    }
    return libraries;
}

std::filesystem::path find_catalog_game_in_libraries(const GameCatalogEntry& entry,
                                                     std::span<const std::filesystem::path> libraries) {
    std::error_code ec;
    const std::string manifest_name = "appmanifest_" + std::to_string(entry.app_id) + ".acf";

    // Pass 1: authoritative check via appmanifest_<appid>.acf
    for (const auto& lib : libraries) {
        const auto acf_path = lib / "steamapps" / manifest_name;
        if (std::filesystem::is_regular_file(acf_path, ec)) {
            if (auto acf_text = util::read_text_file(acf_path)) {
                if (auto install_dir = parse_app_manifest_install_dir(*acf_text)) {
                    const auto candidate = lib / "steamapps" / "common" / *install_dir / entry.mod_dir;
                    if (std::filesystem::is_regular_file(candidate / "gameinfo.txt", ec)) {
                        return candidate;
                    }
                }
            }
        }
        ec.clear();
    }

    // Pass 2: direct folder fallback
    for (const auto& lib : libraries) {
        const auto candidate = lib / "steamapps" / "common" / entry.fallback_install_dir / entry.mod_dir;
        if (std::filesystem::is_regular_file(candidate / "gameinfo.txt", ec)) {
            return candidate;
        }
        ec.clear();
    }

    return {};
}

} // namespace

std::vector<InstalledGame> discover_installed_games_in_libraries(std::span<const std::filesystem::path> libraries) {
    std::vector<InstalledGame> out;
    for (const auto& entry : k_game_catalog) {
        auto game_dir = find_catalog_game_in_libraries(entry, libraries);
        if (!game_dir.empty()) {
            out.push_back(InstalledGame{
                .id = std::string(entry.id),
                .display_name = std::string(entry.display_name),
                .app_id = entry.app_id,
                .game_dir = std::move(game_dir),
            });
        }
    }
    return out;
}

std::vector<InstalledGame> discover_installed_games() {
    const auto libraries = gather_steam_libraries();
    return discover_installed_games_in_libraries(libraries);
}

Result<std::filesystem::path> find_game_dir(std::string_view game_id) {
    for (auto& game : discover_installed_games()) {
        if (util::equals_ignore_case(game.id, game_id)) {
            return std::move(game.game_dir);
        }
    }
    return make_error(ErrorCode::IoError, "Game '{}' installation not found in Steam libraries", game_id);
}

Result<std::filesystem::path> find_hl2_game_dir() {
    return find_game_dir("hl2");
}

namespace {

constexpr std::array<std::string_view, 4> k_bundled_hl2_mods = { "hl2", "episodic", "ep2", "lostcoast" };

bool is_bundled_hl2_mod_name(std::string_view name) noexcept {
    for (const std::string_view mod : k_bundled_hl2_mods) {
        if (util::equals_ignore_case(name, mod)) return true;
    }
    return false;
}

std::filesystem::path clean_dir_path(const std::filesystem::path& p) {
    auto out = p.lexically_normal();
    while (!out.empty() && !out.has_filename() && out != out.root_path()) {
        out = out.parent_path();
    }
    return out;
}

// Splits an optional "<mod>:<map>" specifier without misinterpreting a Windows drive letter ("C:\...").
std::pair<std::string_view, std::string_view> split_qualified_map(std::string_view spec) noexcept {
    const size_t colon = spec.find(':');
    if (colon == std::string_view::npos || colon <= 1u) {
        return { {}, spec };
    }
    const std::string_view prefix = spec.substr(0, colon);
    if (!is_bundled_hl2_mod_name(prefix)) {
        return { {}, spec };
    }
    return { prefix, spec.substr(colon + 1) };
}

bool mod_has_bsp_file(const std::filesystem::path& mod_dir, std::string_view map_name_or_path) {
    std::error_code ec;
    const std::string rel = util::normalize_map_virtual_path(map_name_or_path, false);
    if (std::filesystem::is_regular_file(mod_dir / std::filesystem::path(rel), ec)) {
        return true;
    }
    const std::string rel_lower = util::normalize_map_virtual_path(map_name_or_path, true);
    return rel_lower != rel && std::filesystem::is_regular_file(mod_dir / std::filesystem::path(rel_lower), ec);
}

bool is_path_inside_dir(const std::filesystem::path& candidate, const std::filesystem::path& dir) {
    const auto norm_cand = clean_dir_path(candidate);
    const auto norm_dir = clean_dir_path(dir);
    const auto rel = norm_cand.lexically_relative(norm_dir);
    if (rel.empty() || rel.is_absolute()) {
        return false;
    }
    const auto first = *rel.begin();
    return first != ".." && first != ".";
}

std::filesystem::path resolve_vpk_disk_path(const std::filesystem::path& declared_path) {
    std::error_code ec;
    const std::string ext_lower = util::to_lower_ascii(declared_path.extension().string());
    if (ext_lower != ".vpk") {
        return {};
    }

    const std::string stem_lower = util::to_lower_ascii(declared_path.stem().string());
    if (!stem_lower.ends_with("_dir")) {
        auto dir_candidate = declared_path.parent_path() / (declared_path.stem().string() + "_dir.vpk");
        if (std::filesystem::is_regular_file(dir_candidate, ec)) {
            return dir_candidate;
        }
        ec.clear();
    }

    if (std::filesystem::is_regular_file(declared_path, ec)) {
        return declared_path;
    }
    return {};
}

template <typename Visitor>
bool visit_mod_archives(const std::filesystem::path& dir, Visitor visit) {
    if (auto search_paths = load_game_info_search_paths(dir); search_paths.has_value()) {
        std::unordered_set<std::string> visited_vpks;
        for (const auto& sp : *search_paths) {
            if (sp.is_wildcard) continue;
            if (!util::equals_ignore_case(sp.resolved.extension().string(), ".vpk")) continue;
            if (!is_path_inside_dir(sp.resolved, dir)) continue;

            const auto vpk_path = resolve_vpk_disk_path(sp.resolved);
            if (vpk_path.empty()) continue;

            const std::string vpk_key = util::to_lower_ascii(vpk_path.lexically_normal().string());
            if (!visited_vpks.insert(vpk_key).second) continue;

            if (auto vpk = VpkArchive::open(vpk_path); vpk.has_value()) {
                if (visit(**vpk)) return true;
            }
        }
    }
    return false;
}

} // namespace

std::vector<std::filesystem::path> discover_hl2_episode_dirs(const std::filesystem::path& game_dir) {
    std::vector<std::filesystem::path> dirs;
    if (game_dir.empty()) return dirs;

    std::error_code ec;
    const std::filesystem::path cleaned = clean_dir_path(game_dir);
    std::filesystem::path root;

    if (std::filesystem::is_regular_file(cleaned / "gameinfo.txt", ec)) {
        if (!is_bundled_hl2_mod_name(cleaned.filename().string())) {
            dirs.push_back(cleaned);
            return dirs;
        }
        root = cleaned.parent_path();
    } else if (std::filesystem::is_regular_file(cleaned / "hl2" / "gameinfo.txt", ec)) {
        // User passed the Half-Life 2 install root instead of .../hl2.
        root = cleaned;
    } else {
        dirs.push_back(cleaned);
        return dirs;
    }

    for (const std::string_view mod : k_bundled_hl2_mods) {
        const std::filesystem::path candidate = root / mod;
        if (std::filesystem::is_regular_file(candidate / "gameinfo.txt", ec)) {
            dirs.push_back(candidate);
        }
    }
    if (dirs.empty()) {
        dirs.push_back(cleaned);
    }
    return dirs;
}

ResolvedMapMount resolve_map_game_dir(const std::filesystem::path& base_game_dir, std::string_view map_name_or_path) {
    const auto [mod_prefix, bare_map] = split_qualified_map(map_name_or_path);
    const auto episode_dirs = discover_hl2_episode_dirs(base_game_dir);

    if (!mod_prefix.empty()) {
        for (const auto& dir : episode_dirs) {
            if (util::equals_ignore_case(dir.filename().string(), mod_prefix)) {
                return ResolvedMapMount{ dir, std::string(bare_map) };
            }
        }
    }

    if (episode_dirs.size() == 1) return { episode_dirs.front(), std::string(bare_map) };
    const auto map_path = util::normalize_map_virtual_path(bare_map, true);
    for (const auto& dir : episode_dirs) {
        if (mod_has_bsp_file(dir, bare_map) ||
            visit_mod_archives(dir, [&](const VpkArchive& archive) { return archive.contains(map_path); })) {
            return ResolvedMapMount{ dir, std::string(bare_map) };
        }
    }

    // Fallback inference when the map file is absent from loose maps/ (e.g., packed or error reporting).
    const std::string_view stem = util::strip_map_path_to_stem(bare_map);
    std::string_view preferred_mod;
    if (util::starts_with_ignore_case(stem, "ep1_")) {
        preferred_mod = "episodic";
    } else if (util::starts_with_ignore_case(stem, "ep2_")) {
        preferred_mod = "ep2";
    } else if (util::starts_with_ignore_case(stem, "d2_lostcoast") ||
               util::starts_with_ignore_case(stem, "vst_lostcoast")) {
        preferred_mod = "lostcoast";
    }
    if (!preferred_mod.empty()) {
        for (const auto& dir : episode_dirs) {
            if (util::equals_ignore_case(dir.filename().string(), preferred_mod)) {
                return ResolvedMapMount{ dir, std::string(bare_map) };
            }
        }
    }

    return ResolvedMapMount{ episode_dirs.empty() ? base_game_dir : episode_dirs.front(), std::string(bare_map) };
}

ResolvedMapMount resolve_hl2_map_game_dir(const std::filesystem::path& base_game_dir,
                                          std::string_view map_name_or_path) {
    return resolve_map_game_dir(base_game_dir, map_name_or_path);
}

std::vector<std::string> list_available_maps(const std::filesystem::path& base_game_dir) {
    const auto episode_dirs = discover_hl2_episode_dirs(base_game_dir);
    std::vector<std::string> out;
    std::unordered_set<std::string> seen_stems;
    std::error_code ec;

    for (const auto& dir : episode_dirs) {
        const std::string mod_name = util::to_lower_ascii(dir.filename().string());
        std::vector<std::string> dir_stems;

        const std::filesystem::path maps_dir = dir / "maps";
        if (std::filesystem::is_directory(maps_dir, ec)) {
            for (const auto& entry : std::filesystem::directory_iterator(maps_dir, ec)) {
                if (!entry.is_regular_file(ec)) {
                    ec.clear();
                    continue;
                }
                const std::string filename = entry.path().filename().string();
                if (!util::ends_with_ignore_case(filename, ".bsp")) continue;
                const std::string stem = util::to_lower_ascii(entry.path().stem().string());
                if (!stem.empty()) {
                    dir_stems.push_back(stem);
                }
            }
        }
        ec.clear();

        visit_mod_archives(dir, [&](const VpkArchive& archive) {
            archive.for_each_file([&](std::string_view rel_path) {
                constexpr std::string_view k_maps_prefix = "maps/";
                constexpr std::string_view k_bsp_ext = ".bsp";
                if (!rel_path.starts_with(k_maps_prefix) || !rel_path.ends_with(k_bsp_ext)) {
                    return;
                }
                const std::string_view rest = rel_path.substr(k_maps_prefix.size());
                if (rest.find('/') != std::string_view::npos) {
                    return;
                }
                const std::string_view stem = rest.substr(0, rest.size() - k_bsp_ext.size());
                if (!stem.empty()) {
                    dir_stems.emplace_back(stem);
                }
            });
            return false;
        });

        std::sort(dir_stems.begin(), dir_stems.end());
        dir_stems.erase(std::unique(dir_stems.begin(), dir_stems.end()), dir_stems.end());

        for (const std::string& stem : dir_stems) {
            if (seen_stems.insert(stem).second) {
                out.push_back(stem);
            } else {
                out.push_back(mod_name + ":" + stem);
            }
        }
    }

    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> list_hl2_available_maps(const std::filesystem::path& base_game_dir) {
    return list_available_maps(base_game_dir);
}

} // namespace slw::vfs
