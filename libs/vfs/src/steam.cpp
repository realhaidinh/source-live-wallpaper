#include "slw/vfs/steam.hpp"
#include "slw/core/file_util.hpp"
#include "slw/core/string_util.hpp"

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

Result<std::filesystem::path> find_hl2_game_dir() {
    auto steam_roots = find_steam_roots();
    if (steam_roots.empty()) {
        return make_error(ErrorCode::IoError, "Steam installation not found");
    }

    std::vector<std::filesystem::path> libraries;
    for (const auto& root : steam_roots) {
        libraries.push_back(root);
        const auto vdf_path = root / "steamapps" / "libraryfolders.vdf";
        if (auto vdf_text = util::read_text_file(vdf_path); vdf_text && !vdf_text->empty()) {
            for (auto& lib : parse_library_folders_vdf(*vdf_text)) {
                if (std::find(libraries.begin(), libraries.end(), lib) == libraries.end()) {
                    libraries.push_back(std::move(lib));
                }
            }
        }
    }

    std::error_code ec;
    // Pass 1: authoritative check via appmanifest_220.acf
    for (const auto& lib : libraries) {
        const auto acf_path = lib / "steamapps" / "appmanifest_220.acf";
        if (std::filesystem::is_regular_file(acf_path, ec)) {
            if (auto acf_text = util::read_text_file(acf_path)) {
                if (auto install_dir = parse_app_manifest_install_dir(*acf_text)) {
                    const auto candidate = lib / "steamapps" / "common" / *install_dir / "hl2";
                    if (std::filesystem::is_regular_file(candidate / "gameinfo.txt", ec)) {
                        return candidate;
                    }
                }
            }
        }
    }

    // Pass 2: direct folder fallback
    for (const auto& lib : libraries) {
        const auto candidate = lib / "steamapps" / "common" / "Half-Life 2" / "hl2";
        if (std::filesystem::is_regular_file(candidate / "gameinfo.txt", ec)) {
            return candidate;
        }
    }

    return make_error(ErrorCode::IoError, "Half-Life 2 (app 220) installation not found in Steam libraries");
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

ResolvedMapMount resolve_hl2_map_game_dir(const std::filesystem::path& base_game_dir,
                                          std::string_view map_name_or_path) {
    const auto [mod_prefix, bare_map] = split_qualified_map(map_name_or_path);
    const auto episode_dirs = discover_hl2_episode_dirs(base_game_dir);

    if (!mod_prefix.empty()) {
        for (const auto& dir : episode_dirs) {
            if (util::equals_ignore_case(dir.filename().string(), mod_prefix)) {
                return ResolvedMapMount{ dir, std::string(bare_map) };
            }
        }
    }

    for (const auto& dir : episode_dirs) {
        if (mod_has_bsp_file(dir, bare_map)) {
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

std::vector<std::string> list_hl2_available_maps(const std::filesystem::path& base_game_dir) {
    const auto episode_dirs = discover_hl2_episode_dirs(base_game_dir);
    std::vector<std::string> out;
    std::unordered_set<std::string> seen_stems;
    std::error_code ec;

    for (const auto& dir : episode_dirs) {
        const std::string mod_name = util::to_lower_ascii(dir.filename().string());
        const std::filesystem::path maps_dir = dir / "maps";
        if (!std::filesystem::is_directory(maps_dir, ec)) {
            ec.clear();
            continue;
        }

        std::vector<std::string> dir_stems;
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
        std::sort(dir_stems.begin(), dir_stems.end());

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

} // namespace slw::vfs
