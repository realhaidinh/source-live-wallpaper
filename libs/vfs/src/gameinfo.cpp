#include "slw/vfs/gameinfo.hpp"
#include "slw/core/file_util.hpp"
#include "slw/core/string_util.hpp"

namespace slw::vfs {

namespace {

struct KvTokenizer {
    std::string_view src;
    size_t pos = 0;

    void skip_whitespace_and_comments() noexcept {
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
    bool next_token(std::string& out, bool& was_quoted) {
        skip_whitespace_and_comments();
        out.clear();
        was_quoted = false;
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
            was_quoted = true;
            ++pos;
            while (pos < src.size() && src[pos] != '"') {
                if (src[pos] == '\\' && pos + 1 < src.size() && (src[pos + 1] == '"' || src[pos + 1] == '\\')) {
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
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '{' || ch == '}' || ch == '"') {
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

    bool peek_is_conditional_tag() {
        skip_whitespace_and_comments();
        return pos < src.size() && src[pos] == '[';
    }

    void skip_block() {
        int depth = 1;
        std::string tok;
        bool quoted = false;
        while (depth > 0 && next_token(tok, quoted)) {
            if (!quoted && tok == "{")
                ++depth;
            else if (!quoted && tok == "}")
                --depth;
        }
    }
};

// Evaluates simple Valve KeyValues platform conditionals like [$WIN32], [!$X360], [$POSIX].
bool eval_condition(std::string_view tag) noexcept {
    if (tag.size() < 3 || tag.front() != '[' || tag.back() != ']') {
        return true;
    }
    std::string body = util::to_lower_ascii(tag.substr(1, tag.size() - 2));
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

bool should_include_search_key(std::string_view key) {
    const std::string lower = util::to_lower_ascii(key);
    size_t start = 0;
    while (start <= lower.size()) {
        const size_t plus = lower.find('+', start);
        const std::string_view part = (plus == std::string::npos) ? std::string_view(lower).substr(start)
                                                                  : std::string_view(lower).substr(start, plus - start);

        if (part == "game" || part == "mod" || part == "platform") {
            return true;
        }
        if (plus == std::string::npos) break;
        start = plus + 1;
    }
    return false;
}

std::filesystem::path clean_dir_path(const std::filesystem::path& dir) {
    auto p = dir.lexically_normal();
    while (!p.empty() && !p.has_filename() && p != p.root_path()) {
        p = p.parent_path();
    }
    return p;
}

SearchPathEntry resolve_single_entry(std::string key, std::string raw_value, const std::filesystem::path& game_dir) {

    const std::filesystem::path clean_game_dir = clean_dir_path(game_dir);
    const std::filesystem::path base_dir = clean_game_dir.parent_path();
    util::normalize_slashes_in_place(raw_value);

    bool is_wildcard = false;
    if (raw_value.ends_with("/*")) {
        is_wildcard = true;
        raw_value.resize(raw_value.size() - 2);
    } else if (raw_value == "*") {
        is_wildcard = true;
        raw_value.clear();
    }

    constexpr std::string_view k_game_info_token = "|gameinfo_path|";
    constexpr std::string_view k_all_engine_token = "|all_source_engine_paths|";

    std::filesystem::path resolved;
    const std::string lower_val = util::to_lower_ascii(raw_value);

    if (lower_val.starts_with(k_game_info_token)) {
        std::string_view rest = std::string_view(raw_value).substr(k_game_info_token.size());
        while (!rest.empty() && rest.front() == '/')
            rest.remove_prefix(1);
        resolved = (rest.empty() || rest == ".") ? clean_game_dir : (clean_game_dir / rest);
    } else if (lower_val.starts_with(k_all_engine_token)) {
        std::string_view rest = std::string_view(raw_value).substr(k_all_engine_token.size());
        while (!rest.empty() && rest.front() == '/')
            rest.remove_prefix(1);
        resolved = (rest.empty() || rest == ".") ? base_dir : (base_dir / rest);
    } else {
        const std::filesystem::path p(raw_value);
        resolved = p.is_absolute() ? p : (base_dir / p);
    }

    return SearchPathEntry{ std::move(key), resolved.lexically_normal(), is_wildcard };
}

} // namespace

Result<std::vector<SearchPathEntry>> parse_game_info_search_paths(std::string_view game_info_text,
                                                                  const std::filesystem::path& game_dir) {

    if (game_info_text.starts_with("\xEF\xBB\xBF")) {
        game_info_text.remove_prefix(3);
    }
    KvTokenizer tz{ game_info_text, 0 };
    std::string tok;
    bool quoted = false;

    // Expect root block: "GameInfo" { ... }
    if (!tz.next_token(tok, quoted)) {
        return make_error(ErrorCode::InvalidFormat, "Empty gameinfo.txt");
    }
    if (!tz.next_token(tok, quoted) || quoted || tok != "{") {
        return make_error(ErrorCode::InvalidFormat, "Expected '{' after GameInfo root key");
    }

    std::vector<SearchPathEntry> results;
    bool found_search_paths = false;

    while (tz.next_token(tok, quoted)) {
        if (!quoted && tok == "}") {
            break;
        }
        const std::string top_key = util::to_lower_ascii(tok);
        std::string next_tok;
        bool next_quoted = false;
        if (!tz.next_token(next_tok, next_quoted)) {
            break;
        }

        if (!next_quoted && next_tok == "{") {
            if (top_key != "filesystem") {
                tz.skip_block();
                continue;
            }

            // Inside FileSystem { ... }
            while (tz.next_token(tok, quoted)) {
                if (!quoted && tok == "}") {
                    break;
                }
                const std::string fs_key = util::to_lower_ascii(tok);
                if (!tz.next_token(next_tok, next_quoted)) {
                    break;
                }
                if (!next_quoted && next_tok == "{") {
                    if (fs_key != "searchpaths") {
                        tz.skip_block();
                        continue;
                    }
                    found_search_paths = true;

                    // Inside SearchPaths { key value [cond] ... }
                    while (tz.next_token(tok, quoted)) {
                        if (!quoted && tok == "}") {
                            break;
                        }
                        std::string entry_key = tok;
                        std::string entry_val;
                        bool val_quoted = false;
                        if (!tz.next_token(entry_val, val_quoted)) {
                            break;
                        }
                        if (!val_quoted && entry_val == "{") {
                            tz.skip_block();
                            continue;
                        }

                        bool cond_pass = true;
                        if (tz.peek_is_conditional_tag()) {
                            std::string cond_tok;
                            bool cond_quoted = false;
                            if (tz.next_token(cond_tok, cond_quoted) && !cond_quoted) {
                                cond_pass = eval_condition(cond_tok);
                            }
                        }

                        if (cond_pass && should_include_search_key(entry_key)) {
                            results.push_back(
                                resolve_single_entry(std::move(entry_key), std::move(entry_val), game_dir));
                        }
                    }
                } else {
                    // Key-value inside FileSystem (e.g. SteamAppId 220); skip optional conditional tag
                    if (tz.peek_is_conditional_tag()) {
                        std::string cond_tok;
                        bool cond_quoted = false;
                        tz.next_token(cond_tok, cond_quoted);
                    }
                }
            }
        } else {
            // Top-level key-value inside GameInfo
            if (tz.peek_is_conditional_tag()) {
                std::string cond_tok;
                bool cond_quoted = false;
                tz.next_token(cond_tok, cond_quoted);
            }
        }
    }

    if (!found_search_paths) {
        return make_error(ErrorCode::InvalidFormat, "gameinfo.txt missing FileSystem/SearchPaths block");
    }

    return results;
}

Result<std::vector<SearchPathEntry>> load_game_info_search_paths(const std::filesystem::path& game_dir) {
    const auto path = game_dir / "gameinfo.txt";
    auto text = util::read_text_file(path);
    if (!text) {
        return make_error(ErrorCode::IoError, "Unable to open gameinfo.txt: {}", path.string());
    }
    return parse_game_info_search_paths(*text, game_dir);
}

} // namespace slw::vfs
