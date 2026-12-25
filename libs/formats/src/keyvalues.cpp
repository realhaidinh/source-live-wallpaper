#include "slw/formats/keyvalues.hpp"

#include "slw/core/string_util.hpp"

#include <algorithm>

namespace slw::formats {

namespace {

// Evaluates simple VMT/KeyValues conditional tags like [$WIN32], [!$X360], [>=dx90], [srgb].
bool eval_conditional_tag(std::string_view tag) {
    if (tag.size() < 3 || tag.front() != '[' || tag.back() != ']') {
        return true;
    }
    std::string expr = util::to_lower_ascii(util::trim_ascii(tag.substr(1, tag.size() - 2)));
    if (expr.empty()) return true;

    bool negate = false;
    if (expr.front() == '!') {
        negate = true;
        expr.erase(expr.begin());
    }

    bool active = false;
    if (expr == "$win32" || expr == "$windows" || expr == "$pc" || expr == "srgb" || expr == "hdr" ||
        expr == ">=dx90" || expr == ">=dx90_20b" || expr == "dx90" || expr == "$dx90") {
        active = true;
    } else if (expr == "$x360" || expr == "$xbox" || expr == "$ps3" || expr == "$osx" || expr == "<dx90" ||
               expr == "dx80" || expr == "dx70" || expr == "dx60") {
        active = false;
    } else {
        // Unknown conditional: conservatively accept unless negated.
        active = true;
    }

    return negate ? !active : active;
}

struct KvLexer {
    std::string_view src;
    size_t pos = 0;

    void skip_ws_and_comments() noexcept {
        while (pos < src.size()) {
            const char c = src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\0') {
                ++pos;
                continue;
            }
            if (c == '/' && pos + 1 < src.size() && src[pos + 1] == '/') {
                pos += 2;
                while (pos < src.size() && src[pos] != '\n')
                    ++pos;
                continue;
            }
            if (c == '/' && pos + 1 < src.size() && src[pos + 1] == '*') {
                pos += 2;
                while (pos + 1 < src.size() && !(src[pos] == '*' && src[pos + 1] == '/')) {
                    ++pos;
                }
                pos = std::min(pos + 2, src.size());
                continue;
            }
            break;
        }
    }

    bool peek_conditional() noexcept {
        skip_ws_and_comments();
        return pos < src.size() && src[pos] == '[';
    }

    bool read_conditional_tag(std::string& out) {
        skip_ws_and_comments();
        out.clear();
        if (pos >= src.size() || src[pos] != '[') return false;
        const size_t start = pos;
        while (pos < src.size() && src[pos] != ']' && src[pos] != '\n' && src[pos] != '\r') {
            ++pos;
        }
        if (pos < src.size() && src[pos] == ']') {
            ++pos;
        }
        out.assign(src.data() + start, pos - start);
        return true;
    }

    bool next_token(std::string& out, bool& was_quoted) {
        skip_ws_and_comments();
        out.clear();
        was_quoted = false;
        if (pos >= src.size()) return false;

        const char c = src[pos];
        if (c == '{' || c == '}') {
            out.push_back(c);
            ++pos;
            return true;
        }

        if (c == '"') {
            was_quoted = true;
            ++pos;
            const size_t start = pos;
            while (pos < src.size() && src[pos] != '"') {
                ++pos;
            }
            out.assign(src.data() + start, pos - start);
            if (pos < src.size() && src[pos] == '"') {
                ++pos;
            }
            return true;
        }

        // Unquoted token: stops at whitespace, braces, quote, or comment start.
        const size_t start = pos;
        while (pos < src.size()) {
            const char ch = src[pos];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '{' || ch == '}' || ch == '"' ||
                ch == '\0') {
                break;
            }
            if (ch == '/' && pos + 1 < src.size() && (src[pos + 1] == '/' || src[pos + 1] == '*')) {
                break;
            }
            ++pos;
        }
        out.assign(src.data() + start, pos - start);
        return !out.empty();
    }
};

VoidResult parse_section_body(KvLexer& lex, KvNode& section, uint32_t depth, uint32_t max_depth) {
    if (depth > max_depth) {
        return make_error(ErrorCode::InvalidFormat, "KeyValues nesting depth exceeded limit ({})", max_depth);
    }

    std::string key;
    bool key_quoted = false;

    while (lex.next_token(key, key_quoted)) {
        if (!key_quoted && key == "}") {
            return {};
        }
        if (!key_quoted && key == "{") {
            return make_error(ErrorCode::InvalidFormat, "Unexpected '{{' while expecting KeyValues key");
        }

        // Optional conditional directly after a section name before '{'
        bool cond_pass = true;
        if (lex.peek_conditional()) {
            std::string cond_tag;
            if (lex.read_conditional_tag(cond_tag)) {
                cond_pass = eval_conditional_tag(cond_tag);
            }
        }

        std::string val;
        bool val_quoted = false;
        if (!lex.next_token(val, val_quoted)) {
            return make_error(ErrorCode::InvalidFormat, "Unexpected EOF after KeyValues key '{}'", key);
        }

        if (!val_quoted && val == "}") {
            // Trailing key with missing value before closing brace -> tolerate cleanly.
            return {};
        }

        if (!val_quoted && val == "{") {
            KvNode child{};
            child.key = std::move(key);
            child.is_section = true;
            if (auto res = parse_section_body(lex, child, depth + 1, max_depth); !res) {
                return res;
            }
            if (cond_pass) {
                section.children.push_back(std::move(child));
            }
            continue;
        }

        // Key-value leaf; check for optional trailing conditional tag on same entry.
        if (lex.peek_conditional()) {
            std::string cond_tag;
            if (lex.read_conditional_tag(cond_tag)) {
                cond_pass = cond_pass && eval_conditional_tag(cond_tag);
            }
        }

        if (cond_pass) {
            KvNode leaf{};
            leaf.key = std::move(key);
            leaf.value = std::move(val);
            leaf.is_section = false;
            section.children.push_back(std::move(leaf));
        }
    }

    // Reached EOF without closing '}' — some retail Valve VMTs omit trailing brace on EOF; allow cleanly.
    return {};
}

} // namespace

const KvNode* KvNode::find_child(std::string_view child_key) const noexcept {
    for (const auto& c : children) {
        if (util::equals_ignore_case(c.key, child_key)) {
            return &c;
        }
    }
    return nullptr;
}

KvNode* KvNode::find_child(std::string_view child_key) noexcept {
    for (auto& c : children) {
        if (util::equals_ignore_case(c.key, child_key)) {
            return &c;
        }
    }
    return nullptr;
}

std::optional<std::string_view> KvNode::find_string(std::string_view child_key) const noexcept {
    const KvNode* c = find_child(child_key);
    if (!c || c->is_section) return std::nullopt;
    return std::string_view(c->value);
}

std::optional<int32_t> KvNode::find_int(std::string_view child_key) const noexcept {
    auto s = find_string(child_key);
    return s ? util::parse_int(*s) : std::nullopt;
}

std::optional<float> KvNode::find_float(std::string_view child_key) const noexcept {
    auto s = find_string(child_key);
    return s ? util::parse_float(*s) : std::nullopt;
}

std::optional<bool> KvNode::find_bool(std::string_view child_key) const noexcept {
    auto s = find_string(child_key);
    if (!s) return std::nullopt;
    const std::string_view t = util::trim_ascii(*s);
    if (auto iv = util::parse_int(t)) return *iv != 0;
    if (auto fv = util::parse_float(t)) return *fv != 0.0f;
    if (util::equals_ignore_case(t, "true")) return true;
    if (util::equals_ignore_case(t, "false")) return false;
    return std::nullopt;
}

std::optional<glm::vec3> KvNode::find_color_or_vec3(std::string_view child_key) const noexcept {
    auto s_opt = find_string(child_key);
    if (!s_opt) return std::nullopt;

    std::string_view s = util::trim_ascii(*s_opt);
    if (s.empty()) return std::nullopt;

    bool is_byte_color = false;
    if (s.front() == '[' && s.back() == ']') {
        s = util::trim_ascii(s.substr(1, s.size() - 2));
    } else if (s.front() == '{' && s.back() == '}') {
        s = util::trim_ascii(s.substr(1, s.size() - 2));
        is_byte_color = true;
    }

    glm::vec3 out{ 1.0f };
    size_t pos = 0;
    for (int comp = 0; comp < 3; ++comp) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == ','))
            ++pos;
        if (pos >= s.size()) return std::nullopt;
        const size_t start = pos;
        while (pos < s.size() && s[pos] != ' ' && s[pos] != '\t' && s[pos] != ',')
            ++pos;
        auto f = util::parse_float(s.substr(start, pos - start));
        if (!f) return std::nullopt;
        out[comp] = is_byte_color ? (*f / 255.0f) : *f;
    }
    return out;
}

void KvNode::merge_insert(const KvNode& src) {
    for (const auto& sc : src.children) {
        KvNode* existing = find_child(sc.key);
        if (!existing) {
            children.push_back(sc);
        } else if (existing->is_section && sc.is_section) {
            existing->merge_insert(sc);
        } else {
            // Source Engine Patch "insert" overwrites existing leaf keys.
            existing->value = sc.value;
            existing->is_section = sc.is_section;
            existing->children = sc.children;
        }
    }
}

void KvNode::merge_replace(const KvNode& src) {
    for (const auto& sc : src.children) {
        KvNode* existing = find_child(sc.key);
        if (!existing) {
            // Source Engine Patch "replace" only replaces keys that already exist in base material.
            continue;
        }
        if (existing->is_section && sc.is_section) {
            existing->merge_replace(sc);
        } else {
            existing->value = sc.value;
            existing->is_section = sc.is_section;
            existing->children = sc.children;
        }
    }
}

Result<KvNode> parse_key_values(std::string_view text, uint32_t max_depth) {
    if (text.starts_with("\xEF\xBB\xBF")) {
        text.remove_prefix(3);
    }

    KvLexer lex{ text, 0 };
    std::string root_key;
    bool root_quoted = false;
    if (!lex.next_token(root_key, root_quoted)) {
        return make_error(ErrorCode::InvalidFormat, "Empty KeyValues document");
    }
    if (!root_quoted && (root_key == "{" || root_key == "}")) {
        return make_error(ErrorCode::InvalidFormat, "Expected root key in KeyValues document");
    }

    std::string open_brace;
    bool brace_quoted = false;
    if (!lex.next_token(open_brace, brace_quoted) || brace_quoted || open_brace != "{") {
        return make_error(ErrorCode::InvalidFormat, "Expected '{{' after KeyValues root key '{}'", root_key);
    }

    KvNode root{};
    root.key = std::move(root_key);
    root.is_section = true;
    if (auto res = parse_section_body(lex, root, 1, max_depth); !res) {
        return std::unexpected(res.error());
    }

    return root;
}

Result<std::vector<KvNode>> parse_key_values_multi(std::string_view text, uint32_t max_depth) {
    if (text.starts_with("\xEF\xBB\xBF")) {
        text.remove_prefix(3);
    }

    KvLexer lex{ text, 0 };
    std::vector<KvNode> roots;

    std::string root_key;
    bool root_quoted = false;
    while (lex.next_token(root_key, root_quoted)) {
        if (!root_quoted && (root_key == "{" || root_key == "}")) {
            return make_error(ErrorCode::InvalidFormat, "Expected root key in KeyValues document");
        }

        bool cond_pass = true;
        if (lex.peek_conditional()) {
            std::string cond_tag;
            if (lex.read_conditional_tag(cond_tag)) {
                cond_pass = eval_conditional_tag(cond_tag);
            }
        }

        std::string open_brace;
        bool brace_quoted = false;
        if (!lex.next_token(open_brace, brace_quoted) || brace_quoted || open_brace != "{") {
            return make_error(ErrorCode::InvalidFormat, "Expected '{{' after KeyValues root key '{}'", root_key);
        }

        KvNode root{};
        root.key = std::move(root_key);
        root.is_section = true;
        if (auto res = parse_section_body(lex, root, 1, max_depth); !res) {
            return std::unexpected(res.error());
        }
        if (cond_pass) {
            roots.push_back(std::move(root));
        }
    }

    return roots;
}

} // namespace slw::formats
