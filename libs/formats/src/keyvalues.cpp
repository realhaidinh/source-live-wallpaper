#include "slw/formats/keyvalues.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>

namespace slw::formats {

namespace {

bool EqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string ToLowerAscii(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

std::string_view TrimAscii(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

std::optional<int32_t> ParseInt(std::string_view s) noexcept {
    s = TrimAscii(s);
    if (s.empty()) return std::nullopt;
    int32_t val = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), val);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) {
        return std::nullopt;
    }
    return val;
}

std::optional<float> ParseFloat(std::string_view s) noexcept {
    s = TrimAscii(s);
    if (s.empty() || s.size() >= 64) return std::nullopt;
    char buf[64]{};
    std::copy(s.begin(), s.end(), buf);
    char* endPtr = nullptr;
    const float val = std::strtof(buf, &endPtr);
    if (endPtr == buf || *endPtr != '\0' || !std::isfinite(val)) {
        return std::nullopt;
    }
    return val;
}

// Evaluates simple VMT/KeyValues conditional tags like [$WIN32], [!$X360], [>=dx90], [srgb].
bool EvalConditionalTag(std::string_view tag) {
    if (tag.size() < 3 || tag.front() != '[' || tag.back() != ']') {
        return true;
    }
    std::string expr = ToLowerAscii(TrimAscii(tag.substr(1, tag.size() - 2)));
    if (expr.empty()) return true;

    bool negate = false;
    if (expr.front() == '!') {
        negate = true;
        expr.erase(expr.begin());
    }

    bool active = false;
    if (expr == "$win32" || expr == "$windows" || expr == "$pc" ||
        expr == "srgb" || expr == "hdr" || expr == ">=dx90" || expr == ">=dx90_20b" ||
        expr == "dx90" || expr == "$dx90") {
        active = true;
    } else if (expr == "$x360" || expr == "$xbox" || expr == "$ps3" || expr == "$osx" ||
               expr == "<dx90" || expr == "dx80" || expr == "dx70" || expr == "dx60") {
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

    void SkipWsAndComments() noexcept {
        while (pos < src.size()) {
            const char c = src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\0') {
                ++pos;
                continue;
            }
            if (c == '/' && pos + 1 < src.size() && src[pos + 1] == '/') {
                pos += 2;
                while (pos < src.size() && src[pos] != '\n') ++pos;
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

    bool PeekConditional() noexcept {
        SkipWsAndComments();
        return pos < src.size() && src[pos] == '[';
    }

    bool ReadConditionalTag(std::string& out) {
        SkipWsAndComments();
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

    bool NextToken(std::string& out, bool& wasQuoted) {
        SkipWsAndComments();
        out.clear();
        wasQuoted = false;
        if (pos >= src.size()) return false;

        const char c = src[pos];
        if (c == '{' || c == '}') {
            out.push_back(c);
            ++pos;
            return true;
        }

        if (c == '"') {
            wasQuoted = true;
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
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' ||
                ch == '{' || ch == '}' || ch == '"' || ch == '\0') {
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

VoidResult ParseSectionBody(KvLexer& lex, KvNode& section, uint32_t depth, uint32_t maxDepth) {
    if (depth > maxDepth) {
        return MakeError(ErrorCode::InvalidFormat, "KeyValues nesting depth exceeded limit ({})", maxDepth);
    }

    std::string key;
    bool keyQuoted = false;

    while (lex.NextToken(key, keyQuoted)) {
        if (!keyQuoted && key == "}") {
            return {};
        }
        if (!keyQuoted && key == "{") {
            return MakeError(ErrorCode::InvalidFormat, "Unexpected '{{' while expecting KeyValues key");
        }

        // Optional conditional directly after a section name before '{'
        bool condPass = true;
        if (lex.PeekConditional()) {
            std::string condTag;
            if (lex.ReadConditionalTag(condTag)) {
                condPass = EvalConditionalTag(condTag);
            }
        }

        std::string val;
        bool valQuoted = false;
        if (!lex.NextToken(val, valQuoted)) {
            return MakeError(ErrorCode::InvalidFormat, "Unexpected EOF after KeyValues key '{}'", key);
        }

        if (!valQuoted && val == "}") {
            // Trailing key with missing value before closing brace -> tolerate cleanly.
            return {};
        }

        if (!valQuoted && val == "{") {
            KvNode child{};
            child.key = std::move(key);
            child.isSection = true;
            if (auto res = ParseSectionBody(lex, child, depth + 1, maxDepth); !res) {
                return res;
            }
            if (condPass) {
                section.children.push_back(std::move(child));
            }
            continue;
        }

        // Key-value leaf; check for optional trailing conditional tag on same entry.
        if (lex.PeekConditional()) {
            std::string condTag;
            if (lex.ReadConditionalTag(condTag)) {
                condPass = condPass && EvalConditionalTag(condTag);
            }
        }

        if (condPass) {
            KvNode leaf{};
            leaf.key = std::move(key);
            leaf.value = std::move(val);
            leaf.isSection = false;
            section.children.push_back(std::move(leaf));
        }
    }

    // Reached EOF without closing '}' — some retail Valve VMTs omit trailing brace on EOF; allow cleanly.
    return {};
}

} // namespace

const KvNode* KvNode::FindChild(std::string_view childKey) const noexcept {
    for (const auto& c : children) {
        if (EqualsIgnoreCase(c.key, childKey)) {
            return &c;
        }
    }
    return nullptr;
}

KvNode* KvNode::FindChild(std::string_view childKey) noexcept {
    for (auto& c : children) {
        if (EqualsIgnoreCase(c.key, childKey)) {
            return &c;
        }
    }
    return nullptr;
}

std::optional<std::string_view> KvNode::FindString(std::string_view childKey) const noexcept {
    const KvNode* c = FindChild(childKey);
    if (!c || c->isSection) return std::nullopt;
    return std::string_view(c->value);
}

std::optional<int32_t> KvNode::FindInt(std::string_view childKey) const noexcept {
    auto s = FindString(childKey);
    return s ? ParseInt(*s) : std::nullopt;
}

std::optional<float> KvNode::FindFloat(std::string_view childKey) const noexcept {
    auto s = FindString(childKey);
    return s ? ParseFloat(*s) : std::nullopt;
}

std::optional<bool> KvNode::FindBool(std::string_view childKey) const noexcept {
    auto s = FindString(childKey);
    if (!s) return std::nullopt;
    const std::string_view t = TrimAscii(*s);
    if (auto iv = ParseInt(t)) return *iv != 0;
    if (auto fv = ParseFloat(t)) return *fv != 0.0f;
    if (EqualsIgnoreCase(t, "true")) return true;
    if (EqualsIgnoreCase(t, "false")) return false;
    return std::nullopt;
}

std::optional<glm::vec3> KvNode::FindColorOrVec3(std::string_view childKey) const noexcept {
    auto sOpt = FindString(childKey);
    if (!sOpt) return std::nullopt;

    std::string_view s = TrimAscii(*sOpt);
    if (s.empty()) return std::nullopt;

    bool isByteColor = false;
    if (s.front() == '[' && s.back() == ']') {
        s = TrimAscii(s.substr(1, s.size() - 2));
    } else if (s.front() == '{' && s.back() == '}') {
        s = TrimAscii(s.substr(1, s.size() - 2));
        isByteColor = true;
    }

    glm::vec3 out{ 1.0f };
    size_t pos = 0;
    for (int comp = 0; comp < 3; ++comp) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == ',')) ++pos;
        if (pos >= s.size()) return std::nullopt;
        const size_t start = pos;
        while (pos < s.size() && s[pos] != ' ' && s[pos] != '\t' && s[pos] != ',') ++pos;
        auto f = ParseFloat(s.substr(start, pos - start));
        if (!f) return std::nullopt;
        out[comp] = isByteColor ? (*f / 255.0f) : *f;
    }
    return out;
}

void KvNode::MergeInsert(const KvNode& src) {
    for (const auto& sc : src.children) {
        KvNode* existing = FindChild(sc.key);
        if (!existing) {
            children.push_back(sc);
        } else if (existing->isSection && sc.isSection) {
            existing->MergeInsert(sc);
        } else {
            // Source Engine Patch "insert" overwrites existing leaf keys.
            existing->value = sc.value;
            existing->isSection = sc.isSection;
            existing->children = sc.children;
        }
    }
}

void KvNode::MergeReplace(const KvNode& src) {
    for (const auto& sc : src.children) {
        KvNode* existing = FindChild(sc.key);
        if (!existing) {
            // Source Engine Patch "replace" only replaces keys that already exist in base material.
            continue;
        }
        if (existing->isSection && sc.isSection) {
            existing->MergeReplace(sc);
        } else {
            existing->value = sc.value;
            existing->isSection = sc.isSection;
            existing->children = sc.children;
        }
    }
}

Result<KvNode> ParseKeyValues(std::string_view text, uint32_t maxDepth) {
    if (text.starts_with("\xEF\xBB\xBF")) {
        text.remove_prefix(3);
    }

    KvLexer lex{ text, 0 };
    std::string rootKey;
    bool rootQuoted = false;
    if (!lex.NextToken(rootKey, rootQuoted)) {
        return MakeError(ErrorCode::InvalidFormat, "Empty KeyValues document");
    }
    if (!rootQuoted && (rootKey == "{" || rootKey == "}")) {
        return MakeError(ErrorCode::InvalidFormat, "Expected root key in KeyValues document");
    }

    std::string openBrace;
    bool braceQuoted = false;
    if (!lex.NextToken(openBrace, braceQuoted) || braceQuoted || openBrace != "{") {
        return MakeError(ErrorCode::InvalidFormat, "Expected '{{' after KeyValues root key '{}'", rootKey);
    }

    KvNode root{};
    root.key = std::move(rootKey);
    root.isSection = true;
    if (auto res = ParseSectionBody(lex, root, 1, maxDepth); !res) {
        return std::unexpected(res.error());
    }

    return root;
}

} // namespace slw::formats
