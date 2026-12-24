#include "slw/vfs/steam.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <windows.h>
#endif

namespace slw::vfs {

namespace {

std::string ToLowerAscii(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

bool IsAllDigits(std::string_view sv) noexcept {
    if (sv.empty()) return false;
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

// Simple quoted-string VDF/ACF tokenizer handling \\ and \" escapes and // comments.
bool NextVdfToken(std::string_view src, size_t& pos, std::string& out, bool& quoted) {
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
            while (pos < src.size() && src[pos] != '\n') ++pos;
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
            if (src[pos] == '\\' && pos + 1 < src.size() &&
                (src[pos + 1] == '\\' || src[pos + 1] == '"')) {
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

std::string ReadSmallTextFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) return {};
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

#ifdef _WIN32
std::filesystem::path QuerySteamRegistryPath() {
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
        DWORD byteSize = 0;
        LSTATUS st = RegGetValueW(c.root, c.subkey, c.value, RRF_RT_REG_SZ, nullptr, nullptr, &byteSize);
        if (st == ERROR_SUCCESS && byteSize > sizeof(wchar_t)) {
            std::wstring buf(byteSize / sizeof(wchar_t), L'\0');
            st = RegGetValueW(c.root, c.subkey, c.value, RRF_RT_REG_SZ, nullptr, buf.data(), &byteSize);
            if (st == ERROR_SUCCESS) {
                while (!buf.empty() && buf.back() == L'\0') buf.pop_back();
                if (!buf.empty()) {
                    return std::filesystem::path(buf);
                }
            }
        }
    }
    return {};
}
#endif

std::vector<std::filesystem::path> FindSteamRoots() {
    std::vector<std::filesystem::path> roots;
#ifdef _WIN32
    if (auto p = QuerySteamRegistryPath(); !p.empty()) {
        roots.push_back(std::move(p));
    }
#else
    if (const char* home = std::getenv("HOME"); home && *home) {
        std::filesystem::path h(home);
        for (const auto& rel : {
                 std::filesystem::path(".steam/steam"),
                 std::filesystem::path(".local/share/Steam"),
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

std::vector<std::filesystem::path> ParseLibraryFoldersVdf(std::string_view vdfText) {
    std::vector<std::filesystem::path> paths;
    size_t pos = 0;
    std::string tok;
    bool quoted = false;
    int depth = 0;

    while (NextVdfToken(vdfText, pos, tok, quoted)) {
        if (!quoted && tok == "{") {
            ++depth;
            continue;
        }
        if (!quoted && tok == "}") {
            if (depth > 0) --depth;
            continue;
        }

        const std::string lowerKey = ToLowerAscii(tok);
        std::string nextTok;
        bool nextQuoted = false;
        if (!NextVdfToken(vdfText, pos, nextTok, nextQuoted)) {
            break;
        }

        if (!nextQuoted && nextTok == "{") {
            ++depth;
            continue;
        }

        // Modern format (depth 2): "path" "D:\\SteamLibrary"
        // Legacy format (depth 1): "1" "D:\\SteamLibrary"
        if ((depth == 2 && lowerKey == "path") || (depth == 1 && IsAllDigits(lowerKey))) {
            if (!nextTok.empty()) {
                std::filesystem::path p(nextTok);
                if (std::find(paths.begin(), paths.end(), p) == paths.end()) {
                    paths.push_back(std::move(p));
                }
            }
        }
    }

    return paths;
}

Result<std::string> ParseAppManifestInstallDir(std::string_view acfText) {
    size_t pos = 0;
    std::string tok;
    bool quoted = false;
    int depth = 0;

    while (NextVdfToken(acfText, pos, tok, quoted)) {
        if (!quoted && tok == "{") {
            ++depth;
            continue;
        }
        if (!quoted && tok == "}") {
            if (depth > 0) --depth;
            continue;
        }

        const std::string lowerKey = ToLowerAscii(tok);
        std::string val;
        bool valQuoted = false;
        if (!NextVdfToken(acfText, pos, val, valQuoted)) {
            break;
        }

        if (!valQuoted && val == "{") {
            ++depth;
            continue;
        }

        if (depth == 1 && lowerKey == "installdir" && !val.empty()) {
            return val;
        }
    }

    return MakeError(ErrorCode::InvalidFormat, "appmanifest missing 'installdir' field");
}

Result<std::filesystem::path> FindHl2GameDir() {
    auto steamRoots = FindSteamRoots();
    if (steamRoots.empty()) {
        return MakeError(ErrorCode::IoError, "Steam installation not found");
    }

    std::vector<std::filesystem::path> libraries;
    for (const auto& root : steamRoots) {
        libraries.push_back(root);
        const auto vdfPath = root / "steamapps" / "libraryfolders.vdf";
        const std::string vdfText = ReadSmallTextFile(vdfPath);
        if (!vdfText.empty()) {
            for (auto& lib : ParseLibraryFoldersVdf(vdfText)) {
                if (std::find(libraries.begin(), libraries.end(), lib) == libraries.end()) {
                    libraries.push_back(std::move(lib));
                }
            }
        }
    }

    std::error_code ec;
    // Pass 1: authoritative check via appmanifest_220.acf
    for (const auto& lib : libraries) {
        const auto acfPath = lib / "steamapps" / "appmanifest_220.acf";
        if (std::filesystem::is_regular_file(acfPath, ec)) {
            const std::string acfText = ReadSmallTextFile(acfPath);
            if (auto installDir = ParseAppManifestInstallDir(acfText)) {
                const auto candidate = lib / "steamapps" / "common" / *installDir / "hl2";
                if (std::filesystem::is_regular_file(candidate / "gameinfo.txt", ec)) {
                    return candidate;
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

    return MakeError(ErrorCode::IoError, "Half-Life 2 (app 220) installation not found in Steam libraries");
}

} // namespace slw::vfs
