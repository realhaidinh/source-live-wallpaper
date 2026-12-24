#include "slw/vfs/gameinfo.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

namespace slw::vfs {

namespace {

std::string ToLowerAscii(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

struct KvTokenizer {
    std::string_view src;
    size_t pos = 0;

    void SkipWhitespaceAndComments() noexcept {
        while (pos < src.size()) {
            const char c = src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos;
                continue;
            }
            if (c == '/' && pos + 1 < src.size() && src[pos + 1] == '/') {
                pos += 2;
                while (pos < src.size() && src[pos] != '\n') {
                    ++pos;
                }
                continue;
            }
            break;
        }
    }

    // Returns empty string only on EOF.
    bool NextToken(std::string& out, bool& wasQuoted) {
        SkipWhitespaceAndComments();
        out.clear();
        wasQuoted = false;
        if (pos >= src.size()) {
            return false;
        }

        const char c = src[pos];
        if (c == '{' || c == '}') {
            out.push_back(c);
            ++pos;
            return true;
        }

        if (c == '"') {
            wasQuoted = true;
            ++pos;
            while (pos < src.size() && src[pos] != '"') {
                if (src[pos] == '\\' && pos + 1 < src.size() &&
                    (src[pos + 1] == '"' || src[pos + 1] == '\\')) {
                    out.push_back(src[pos + 1]);
                    pos += 2;
                } else {
                    out.push_back(src[pos]);
                    ++pos;
                }
            }
            if (pos < src.size() && src[pos] == '"') {
                ++pos;
            }
            return true;
        }

        while (pos < src.size()) {
            const char ch = src[pos];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' ||
                ch == '{' || ch == '}' || ch == '"') {
                break;
            }
            if (ch == '/' && pos + 1 < src.size() && src[pos + 1] == '/') {
                break;
            }
            out.push_back(ch);
            ++pos;
        }
        return !out.empty();
    }

    bool PeekIsConditionalTag() {
        SkipWhitespaceAndComments();
        return pos < src.size() && src[pos] == '[';
    }

    void SkipBlock() {
        int depth = 1;
        std::string tok;
        bool quoted = false;
        while (depth > 0 && NextToken(tok, quoted)) {
            if (!quoted && tok == "{") ++depth;
            else if (!quoted && tok == "}") --depth;
        }
    }
};

// Evaluates simple Valve KeyValues platform conditionals like [$WIN32], [!$X360], [$POSIX].
bool EvalCondition(std::string_view tag) noexcept {
    if (tag.size() < 3 || tag.front() != '[' || tag.back() != ']') {
        return true;
    }
    std::string body = ToLowerAscii(tag.substr(1, tag.size() - 2));
    bool negate = false;
    if (!body.empty() && body.front() == '!') {
        negate = true;
        body.erase(body.begin());
    }
    bool active = false;
#ifdef _WIN32
    if (body == "$win32" || body == "$windows" || body == "$pc") active = true;
#else
    if (body == "$linux" || body == "$posix" || body == "$pc") active = true;
#endif
    return negate ? !active : active;
}

bool ShouldIncludeSearchKey(std::string_view key) {
    const std::string lower = ToLowerAscii(key);
    size_t start = 0;
    while (start <= lower.size()) {
        size_t plus = lower.find('+', start);
        std::string_view part = (plus == std::string::npos)
            ? std::string_view(lower).substr(start)
            : std::string_view(lower).substr(start, plus - start);

        if (part == "game" || part == "mod" || part == "platform") {
            return true;
        }
        if (plus == std::string::npos) break;
        start = plus + 1;
    }
    return false;
}

std::filesystem::path CleanDirPath(const std::filesystem::path& dir) {
    auto p = dir.lexically_normal();
    while (!p.empty() && !p.has_filename() && p != p.root_path()) {
        p = p.parent_path();
    }
    return p;
}

SearchPathEntry ResolveSingleEntry(
    std::string key,
    std::string rawValue,
    const std::filesystem::path& gameDir) {

    const std::filesystem::path cleanGameDir = CleanDirPath(gameDir);
    const std::filesystem::path baseDir = cleanGameDir.parent_path();
    std::replace(rawValue.begin(), rawValue.end(), '\\', '/');

    bool isWildcard = false;
    if (rawValue.ends_with("/*")) {
        isWildcard = true;
        rawValue.resize(rawValue.size() - 2);
    } else if (rawValue == "*") {
        isWildcard = true;
        rawValue.clear();
    }

    constexpr std::string_view kGameInfoToken = "|gameinfo_path|";
    constexpr std::string_view kAllEngineToken = "|all_source_engine_paths|";

    std::filesystem::path resolved;
    const std::string lowerVal = ToLowerAscii(rawValue);

    if (lowerVal.starts_with(kGameInfoToken)) {
        std::string_view rest = std::string_view(rawValue).substr(kGameInfoToken.size());
        while (!rest.empty() && rest.front() == '/') rest.remove_prefix(1);
        resolved = (rest.empty() || rest == ".") ? cleanGameDir : (cleanGameDir / rest);
    } else if (lowerVal.starts_with(kAllEngineToken)) {
        std::string_view rest = std::string_view(rawValue).substr(kAllEngineToken.size());
        while (!rest.empty() && rest.front() == '/') rest.remove_prefix(1);
        resolved = (rest.empty() || rest == ".") ? baseDir : (baseDir / rest);
    } else {
        std::filesystem::path p(rawValue);
        resolved = p.is_absolute() ? p : (baseDir / p);
    }

    return SearchPathEntry{
        std::move(key),
        resolved.lexically_normal(),
        isWildcard
    };
}

} // namespace

Result<std::vector<SearchPathEntry>> ParseGameInfoSearchPaths(
    std::string_view gameInfoText,
    const std::filesystem::path& gameDir) {

    if (gameInfoText.starts_with("\xEF\xBB\xBF")) {
        gameInfoText.remove_prefix(3);
    }
    KvTokenizer tz{ gameInfoText, 0 };
    std::string tok;
    bool quoted = false;

    // Expect root block: "GameInfo" { ... }
    if (!tz.NextToken(tok, quoted)) {
        return MakeError(ErrorCode::InvalidFormat, "Empty gameinfo.txt");
    }
    if (!tz.NextToken(tok, quoted) || quoted || tok != "{") {
        return MakeError(ErrorCode::InvalidFormat, "Expected '{' after GameInfo root key");
    }

    std::vector<SearchPathEntry> results;
    bool foundSearchPaths = false;

    while (tz.NextToken(tok, quoted)) {
        if (!quoted && tok == "}") {
            break;
        }
        const std::string topKey = ToLowerAscii(tok);
        std::string nextTok;
        bool nextQuoted = false;
        if (!tz.NextToken(nextTok, nextQuoted)) {
            break;
        }

        if (!nextQuoted && nextTok == "{") {
            if (topKey != "filesystem") {
                tz.SkipBlock();
                continue;
            }

            // Inside FileSystem { ... }
            while (tz.NextToken(tok, quoted)) {
                if (!quoted && tok == "}") {
                    break;
                }
                const std::string fsKey = ToLowerAscii(tok);
                if (!tz.NextToken(nextTok, nextQuoted)) {
                    break;
                }
                if (!nextQuoted && nextTok == "{") {
                    if (fsKey != "searchpaths") {
                        tz.SkipBlock();
                        continue;
                    }
                    foundSearchPaths = true;

                    // Inside SearchPaths { key value [cond] ... }
                    while (tz.NextToken(tok, quoted)) {
                        if (!quoted && tok == "}") {
                            break;
                        }
                        std::string entryKey = tok;
                        std::string entryVal;
                        bool valQuoted = false;
                        if (!tz.NextToken(entryVal, valQuoted)) {
                            break;
                        }
                        if (!valQuoted && entryVal == "{") {
                            tz.SkipBlock();
                            continue;
                        }

                        bool condPass = true;
                        if (tz.PeekIsConditionalTag()) {
                            std::string condTok;
                            bool condQuoted = false;
                            if (tz.NextToken(condTok, condQuoted) && !condQuoted) {
                                condPass = EvalCondition(condTok);
                            }
                        }

                        if (condPass && ShouldIncludeSearchKey(entryKey)) {
                            results.push_back(ResolveSingleEntry(
                                std::move(entryKey),
                                std::move(entryVal),
                                gameDir));
                        }
                    }
                } else {
                    // Key-value inside FileSystem (e.g. SteamAppId 220); skip optional conditional tag
                    if (tz.PeekIsConditionalTag()) {
                        std::string condTok;
                        bool condQuoted = false;
                        tz.NextToken(condTok, condQuoted);
                    }
                }
            }
        } else {
            // Top-level key-value inside GameInfo
            if (tz.PeekIsConditionalTag()) {
                std::string condTok;
                bool condQuoted = false;
                tz.NextToken(condTok, condQuoted);
            }
        }
    }

    if (!foundSearchPaths) {
        return MakeError(ErrorCode::InvalidFormat, "gameinfo.txt missing FileSystem/SearchPaths block");
    }

    return results;
}

Result<std::vector<SearchPathEntry>> LoadGameInfoSearchPaths(const std::filesystem::path& gameDir) {
    const auto path = gameDir / "gameinfo.txt";
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        return MakeError(ErrorCode::IoError, "Unable to open gameinfo.txt: {}", path.string());
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ParseGameInfoSearchPaths(ss.str(), gameDir);
}

} // namespace slw::vfs
