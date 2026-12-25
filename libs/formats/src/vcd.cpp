#include "slw/formats/vcd.hpp"

#include "slw/core/binary_reader.hpp"
#include "slw/core/string_util.hpp"
#include "slw/vfs/lzma.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace slw::formats {

namespace {

constexpr std::array<uint32_t, 256> make_crc32_table() noexcept {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int bit = 0; bit < 8; ++bit) {
            c = ((c & 1u) != 0u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
        table[i] = c;
    }
    return table;
}

constexpr auto k_crc32_table = make_crc32_table();

uint32_t crc32_bytes(std::string_view s) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (char ch : s) {
        const uint8_t b = static_cast<uint8_t>(ch);
        crc = k_crc32_table[(crc ^ b) & 0xFFu] ^ (crc >> 8u);
    }
    return crc ^ 0xFFFFFFFFu;
}

std::string normalize_scene_key_backslash(std::string_view path) {
    std::string out = util::to_lower_ascii(util::trim_ascii(path));
    for (char& c : out) {
        if (c == '/') c = '\\';
    }
    while (!out.empty() && out.front() == '\\') {
        out.erase(out.begin());
    }
    return out;
}

// Tokenizer for text .vcd files (handles quoted strings, braces, // comments).
struct VcdLexer {
    std::string_view src;
    size_t pos = 0;

    void skip_ws_and_comments() noexcept {
        while (pos < src.size()) {
            const char c = src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos;
            } else if (c == '/' && pos + 1 < src.size() && src[pos + 1] == '/') {
                pos += 2;
                while (pos < src.size() && src[pos] != '\n') ++pos;
            } else {
                break;
            }
        }
    }

    bool next_token(std::string& out) {
        skip_ws_and_comments();
        if (pos >= src.size()) return false;
        const char c = src[pos];
        if (c == '{' || c == '}') {
            out.assign(1, c);
            ++pos;
            return true;
        }
        if (c == '"') {
            ++pos;
            const size_t start = pos;
            while (pos < src.size() && src[pos] != '"') ++pos;
            out.assign(src.substr(start, pos - start));
            if (pos < src.size() && src[pos] == '"') ++pos;
            return true;
        }
        const size_t start = pos;
        while (pos < src.size()) {
            const char ch = src[pos];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '{' || ch == '}' || ch == '"') break;
            if (ch == '/' && pos + 1 < src.size() && src[pos + 1] == '/') break;
            ++pos;
        }
        out.assign(src.substr(start, pos - start));
        return true;
    }

    void skip_block() {
        int depth = 1;
        std::string tok;
        while (depth > 0 && next_token(tok)) {
            if (tok == "{") ++depth;
            else if (tok == "}") --depth;
        }
    }
};

std::string resolve_string_idx(uint16_t idx, std::span<const std::string> string_table) {
    if (idx == 0xFFFFu || idx >= string_table.size()) return {};
    return string_table[idx];
}

// Skips/parses a single binary bvcd event (Valve CChoreoEvent::RestoreFromBuffer v4).
bool parse_bvcd_event(util::BinaryReader& r, uint8_t bvcd_version, std::span<const std::string> string_table,
                      std::string_view actor_name, ParsedVcdScene& out) {
    uint8_t ev_type = 0;
    uint16_t ev_name_idx = 0xFFFFu;
    float start_time = 0.0f;
    float end_time = 0.0f;
    uint16_t param1_idx = 0xFFFFu;
    uint16_t param2_idx = 0xFFFFu;
    uint16_t param3_idx = 0xFFFFu;

    if (!r.read_pod(ev_type) || !r.read_pod(ev_name_idx) || !r.read_pod(start_time) || !r.read_pod(end_time) ||
        !r.read_pod(param1_idx) || !r.read_pod(param2_idx) || !r.read_pod(param3_idx)) {
        return false;
    }

    // Event ramp (u8 count, each sample: float time + u8 value)
    uint8_t ramp_count = 0;
    if (!r.read_pod(ramp_count)) return false;
    for (uint8_t i = 0; i < ramp_count; ++i) {
        float t = 0.0f;
        uint8_t v = 0;
        if (!r.read_pod(t) || !r.read_pod(v)) return false;
    }

    uint8_t flags = 0;
    float dist_to_target = 0.0f;
    if (!r.read_pod(flags) || !r.read_pod(dist_to_target)) return false;

    // Relative tags (u8 count; each: u16 name + u8 percentage)
    uint8_t num_rel_tags = 0;
    if (!r.read_pod(num_rel_tags)) return false;
    for (uint8_t i = 0; i < num_rel_tags; ++i) {
        uint16_t name_idx = 0;
        uint8_t pct = 0;
        if (!r.read_pod(name_idx) || !r.read_pod(pct)) return false;
    }

    // Flex timing tags (u8 count; each: u16 name + u8 percentage)
    uint8_t num_flex_tags = 0;
    if (!r.read_pod(num_flex_tags)) return false;
    for (uint8_t i = 0; i < num_flex_tags; ++i) {
        uint16_t name_idx = 0;
        uint8_t pct = 0;
        if (!r.read_pod(name_idx) || !r.read_pod(pct)) return false;
    }

    // Absolute tags (2 types: playback + shifted; each: u8 count, u16 name + u16 pct)
    for (int t = 0; t < 2; ++t) {
        uint8_t num_abs = 0;
        if (!r.read_pod(num_abs)) return false;
        for (uint8_t i = 0; i < num_abs; ++i) {
            uint16_t name_idx = 0;
            uint16_t pct = 0;
            if (!r.read_pod(name_idx) || !r.read_pod(pct)) return false;
        }
    }

    // Sequence duration for GESTURE (type 3)
    if (ev_type == 3u) {
        float seq_dur = 0.0f;
        if (!r.read_pod(seq_dur)) return false;
    }

    // Using relative tag flag (separate byte in Valve bvcd)
    uint8_t using_rel_tag = 0;
    if (!r.read_pod(using_rel_tag)) return false;
    if (using_rel_tag != 0u) {
        uint16_t tag_name = 0;
        uint16_t tag_wav = 0;
        if (!r.read_pod(tag_name) || !r.read_pod(tag_wav)) return false;
    }

    // Flex animations (u8 count)
    uint8_t num_flex_tracks = 0;
    if (!r.read_pod(num_flex_tracks)) return false;
    for (uint8_t i = 0; i < num_flex_tracks; ++i) {
        uint16_t ctrl_name = 0;
        uint8_t track_flags = 0;
        float min_val = 0.0f;
        float max_val = 0.0f;
        if (!r.read_pod(ctrl_name) || !r.read_pod(track_flags) || !r.read_pod(min_val) || !r.read_pod(max_val)) {
            return false;
        }
        const int num_curves = ((track_flags & 0x02u) != 0u) ? 2 : 1; // combo track has 2 curves
        for (int c = 0; c < num_curves; ++c) {
            uint16_t num_samples = 0;
            if (!r.read_pod(num_samples)) return false;
            for (uint16_t s = 0; s < num_samples; ++s) {
                float st = 0.0f;
                uint8_t sv = 0;
                uint8_t curve_type = 0;
                if (!r.read_pod(st) || !r.read_pod(sv)) return false;
                if (bvcd_version >= 4u) {
                    if (!r.read_pod(curve_type)) return false;
                }
            }
        }
    }

    // Loop count for LOOP (type 12)
    if (ev_type == 12u) {
        uint8_t loop_count = 0;
        if (!r.read_pod(loop_count)) return false;
    }

    // Closed caption fields for SPEAK (type 2)
    if (ev_type == 2u) {
        uint8_t cc_type = 0;
        uint16_t cc_token = 0;
        uint8_t cc_flags = 0;
        if (!r.read_pod(cc_type) || !r.read_pod(cc_token) || !r.read_pod(cc_flags)) return false;

        std::string sound_name = resolve_string_idx(param1_idx, string_table);
        if (sound_name.empty()) {
            sound_name = resolve_string_idx(ev_name_idx, string_table);
        }
        if (!sound_name.empty() && std::isfinite(start_time)) {
            VcdSpeakEvent ev{};
            ev.start_time = std::max(0.0f, start_time);
            ev.end_time = (std::isfinite(end_time) && end_time > ev.start_time) ? end_time : ev.start_time;
            ev.actor_name = std::string(actor_name);
            ev.sound_name = std::move(sound_name);
            out.duration = std::max(out.duration, std::max(ev.start_time, ev.end_time));
            out.speak_events.push_back(std::move(ev));
        }
    }

    if (std::isfinite(end_time)) {
        out.duration = std::max(out.duration, end_time);
    }
    return true;
}

} // namespace

uint32_t valve_scene_crc32(std::string_view scene_path) noexcept {
    const std::string norm = normalize_scene_key_backslash(scene_path);
    return crc32_bytes(norm);
}

Result<ParsedVcdScene> parse_vcd_text(std::string_view text) {
    ParsedVcdScene out{};
    VcdLexer lex{ text, 0 };
    std::string tok;

    auto parse_event_block = [&](std::string_view actor_name, std::string_view event_kind,
                                 std::string_view event_label) {
        std::string brace;
        if (!lex.next_token(brace) || brace != "{") return;

        if (!util::equals_ignore_case(event_kind, "speak")) {
            lex.skip_block();
            return;
        }

        VcdSpeakEvent ev{};
        ev.actor_name = std::string(actor_name);
        ev.sound_name = std::string(event_label);

        int depth = 1;
        std::string t;
        while (depth > 0 && lex.next_token(t)) {
            if (t == "{") {
                ++depth;
            } else if (t == "}") {
                --depth;
            } else if (depth == 1) {
                if (util::equals_ignore_case(t, "time")) {
                    std::string s_start, s_end;
                    if (lex.next_token(s_start) && lex.next_token(s_end)) {
                        if (auto v = util::parse_float(s_start)) ev.start_time = std::max(0.0f, *v);
                        if (auto v = util::parse_float(s_end)) ev.end_time = std::max(ev.start_time, *v);
                    }
                } else if (util::equals_ignore_case(t, "param")) {
                    std::string param;
                    if (lex.next_token(param) && !param.empty()) {
                        ev.sound_name = std::move(param);
                    }
                } else if (util::equals_ignore_case(t, "volume")) {
                    std::string sv;
                    if (lex.next_token(sv)) {
                        if (auto v = util::parse_float(sv)) ev.volume = std::clamp(*v, 0.0f, 4.0f);
                    }
                } else if (util::equals_ignore_case(t, "pitch")) {
                    std::string sp;
                    if (lex.next_token(sp)) {
                        if (auto v = util::parse_int(sp)) ev.pitch = std::clamp(*v, 10, 255);
                    }
                }
            }
        }

        if (!ev.sound_name.empty()) {
            out.duration = std::max(out.duration, std::max(ev.start_time, ev.end_time));
            out.speak_events.push_back(std::move(ev));
        }
    };

    auto parse_channel_block = [&](std::string_view actor_name) {
        std::string brace;
        if (!lex.next_token(brace) || brace != "{") return;
        std::string t;
        while (lex.next_token(t)) {
            if (t == "}") break;
            if (t == "{") {
                lex.skip_block();
            } else if (util::equals_ignore_case(t, "event")) {
                std::string kind, label;
                if (lex.next_token(kind) && lex.next_token(label)) {
                    parse_event_block(actor_name, kind, label);
                }
            }
        }
    };

    auto parse_actor_block = [&](std::string_view actor_name) {
        std::string brace;
        if (!lex.next_token(brace) || brace != "{") return;
        std::string t;
        while (lex.next_token(t)) {
            if (t == "}") break;
            if (t == "{") {
                lex.skip_block();
            } else if (util::equals_ignore_case(t, "channel")) {
                std::string chan_name;
                if (lex.next_token(chan_name)) {
                    parse_channel_block(actor_name);
                }
            }
        }
    };

    while (lex.next_token(tok)) {
        if (util::equals_ignore_case(tok, "actor")) {
            std::string actor_name;
            if (lex.next_token(actor_name)) {
                parse_actor_block(actor_name);
            }
        } else if (util::equals_ignore_case(tok, "event")) {
            std::string kind, label;
            if (lex.next_token(kind) && lex.next_token(label)) {
                parse_event_block("", kind, label);
            }
        } else if (tok == "{") {
            lex.skip_block();
        }
    }

    std::stable_sort(out.speak_events.begin(), out.speak_events.end(),
                     [](const VcdSpeakEvent& a, const VcdSpeakEvent& b) { return a.start_time < b.start_time; });
    return out;
}

Result<ParsedVcdScene> parse_bvcd(std::span<const std::byte> bytes, std::span<const std::string> string_table) {
    if (bytes.size() < 11u || std::memcmp(bytes.data(), "bvcd", 4) != 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid bvcd header");
    }

    util::BinaryReader r(bytes.subspan(4u));

    uint8_t version = 0;
    uint32_t crc = 0;
    uint8_t num_global_events = 0;
    if (!r.read_pod(version) || !r.read_pod(crc) || !r.read_pod(num_global_events)) {
        return make_error(ErrorCode::OutOfBounds, "Truncated bvcd header");
    }
    if (version < 1u || version > 8u) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported bvcd version {}", version);
    }

    ParsedVcdScene out{};

    for (uint8_t e = 0; e < num_global_events; ++e) {
        if (!parse_bvcd_event(r, version, string_table, "", out)) {
            return make_error(ErrorCode::OutOfBounds, "Truncated bvcd global event {}", e);
        }
    }

    uint8_t num_actors = 0;
    if (!r.read_pod(num_actors)) {
        return make_error(ErrorCode::OutOfBounds, "Truncated bvcd actor count");
    }

    for (uint8_t a = 0; a < num_actors; ++a) {
        uint16_t actor_name_idx = 0xFFFFu;
        uint8_t num_channels = 0;
        if (!r.read_pod(actor_name_idx) || !r.read_pod(num_channels)) {
            return make_error(ErrorCode::OutOfBounds, "Truncated bvcd actor {}", a);
        }
        const std::string actor_name = resolve_string_idx(actor_name_idx, string_table);

        for (uint8_t c = 0; c < num_channels; ++c) {
            uint16_t chan_name_idx = 0xFFFFu;
            uint8_t num_events = 0;
            if (!r.read_pod(chan_name_idx) || !r.read_pod(num_events)) {
                return make_error(ErrorCode::OutOfBounds, "Truncated bvcd channel {}", c);
            }
            for (uint8_t e = 0; e < num_events; ++e) {
                if (!parse_bvcd_event(r, version, string_table, actor_name, out)) {
                    return make_error(ErrorCode::OutOfBounds, "Truncated bvcd event {}", e);
                }
            }
            uint8_t chan_active = 0;
            if (!r.read_pod(chan_active)) {
                return make_error(ErrorCode::OutOfBounds, "Truncated bvcd channel active flag");
            }
        }

        uint8_t actor_active = 0;
        if (!r.read_pod(actor_active)) {
            return make_error(ErrorCode::OutOfBounds, "Truncated bvcd actor active flag");
        }
    }

    std::stable_sort(out.speak_events.begin(), out.speak_events.end(),
                     [](const VcdSpeakEvent& a, const VcdSpeakEvent& b) { return a.start_time < b.start_time; });
    return out;
}

void ScenesImage::clear() {
    m_data.clear();
    m_strings.clear();
    m_entries.clear();
}

VoidResult ScenesImage::load_from_bytes(std::vector<std::byte> raw_bytes) {
    clear();
    constexpr size_t k_header_size = 20u;
    if (raw_bytes.size() < k_header_size || std::memcmp(raw_bytes.data(), "VSIF", 4) != 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid scenes.image magic (expected VSIF)");
    }

    const std::span<const std::byte> span(raw_bytes);
    const uint32_t version = util::read_u32_le(span, 4u);
    const uint32_t num_scenes = util::read_u32_le(span, 8u);
    const uint32_t num_strings = util::read_u32_le(span, 12u);
    const uint32_t scene_entry_offset = util::read_u32_le(span, 16u);

    if (version != 2u) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported scenes.image version {}", version);
    }
    if (num_scenes > 65536u || num_strings > 524288u) {
        return make_error(ErrorCode::OutOfBounds, "scenes.image counts out of range");
    }
    if (!util::has_array_range(span, k_header_size, num_strings, 4u)) {
        return make_error(ErrorCode::OutOfBounds, "scenes.image string table out of bounds");
    }
    if (!util::has_array_range(span, scene_entry_offset, num_scenes, 16u)) {
        return make_error(ErrorCode::OutOfBounds, "scenes.image entry table out of bounds");
    }

    constexpr size_t k_max_total_string_bytes = 16ull * 1024ull * 1024ull;
    size_t total_string_bytes = 0u;
    m_strings.reserve(num_strings);
    for (uint32_t i = 0; i < num_strings; ++i) {
        const uint32_t str_off = util::read_u32_le(span, k_header_size + static_cast<size_t>(i) * 4u);
        if (str_off >= span.size()) {
            m_strings.emplace_back();
        } else {
            std::string s = util::read_cstr_bounded(span, str_off, 1024u);
            total_string_bytes += s.size();
            if (total_string_bytes > k_max_total_string_bytes) {
                clear();
                return make_error(ErrorCode::OutOfBounds, "scenes.image string table exceeds 16 MiB cap");
            }
            m_strings.push_back(std::move(s));
        }
    }

    m_entries.reserve(num_scenes);
    for (uint32_t i = 0; i < num_scenes; ++i) {
        const size_t eo = static_cast<size_t>(scene_entry_offset) + static_cast<size_t>(i) * 16u;
        const uint32_t crc = util::read_u32_le(span, eo + 0u);
        const uint32_t data_off = util::read_u32_le(span, eo + 4u);
        const uint32_t data_len = util::read_u32_le(span, eo + 8u);
        if (data_len == 0u || data_len > k_max_scene_bytes || !util::has_range(span, data_off, data_len)) {
            continue;
        }
        m_entries[crc] = Entry{ data_off, data_len };
    }

    m_data = std::move(raw_bytes);
    return {};
}

VoidResult ScenesImage::load_from_vfs(const vfs::FileSystem& vfs, std::string_view path) {
    auto file = vfs.read_file(path);
    if (!file) return std::unexpected(file.error());
    return load_from_bytes(std::move(file->data));
}

Result<ParsedVcdScene> ScenesImage::find_and_parse(std::string_view scene_path) const {
    if (m_entries.empty()) {
        return make_error(ErrorCode::IoError, "scenes.image not loaded");
    }

    std::string norm_bs = normalize_scene_key_backslash(scene_path);
    std::string norm_fs = norm_bs;
    for (char& c : norm_fs) {
        if (c == '\\') c = '/';
    }

    auto try_lookup = [&](std::string_view key) { return m_entries.find(crc32_bytes(key)); };

    auto it = try_lookup(norm_bs);
    if (it == m_entries.end()) it = try_lookup(norm_fs);
    if (it == m_entries.end() && !norm_bs.starts_with("scenes\\")) {
        it = try_lookup("scenes\\" + norm_bs);
        if (it == m_entries.end()) it = try_lookup("scenes/" + norm_fs);
    }
    if (it == m_entries.end() && norm_bs.starts_with("scenes\\")) {
        it = try_lookup(norm_bs.substr(7u));
        if (it == m_entries.end()) it = try_lookup(norm_fs.substr(7u));
    }
    if (it == m_entries.end()) {
        return make_error(ErrorCode::IoError, "Scene '{}' not found in scenes.image", scene_path);
    }

    const Entry& e = it->second;
    if (!util::has_range(m_data, e.data_offset, e.data_length)) {
        return make_error(ErrorCode::OutOfBounds, "Scene '{}' entry out of bounds", scene_path);
    }

    std::span<const std::byte> payload(m_data.data() + e.data_offset, e.data_length);
    std::vector<std::byte> decompressed;
    if (payload.size() >= 17u && std::memcmp(payload.data(), "LZMA", 4) == 0) {
        auto dec = vfs::decompress_source_lzma_lump(payload, k_max_scene_bytes);
        if (!dec) return std::unexpected(dec.error());
        decompressed = std::move(*dec);
        payload = decompressed;
    }

    return parse_bvcd(payload, m_strings);
}

Result<ParsedVcdScene> load_scene_from_vfs(const vfs::FileSystem& vfs, const ScenesImage* scenes_image,
                                           std::string_view scene_path) {
    if (scenes_image && !scenes_image->empty()) {
        if (auto res = scenes_image->find_and_parse(scene_path); res.has_value()) {
            return res;
        }
    }

    std::string norm = util::to_lower_ascii(util::trim_ascii(scene_path));
    util::normalize_slashes_in_place(norm);
    while (!norm.empty() && norm.front() == '/') norm.erase(norm.begin());
    if (!norm.starts_with("scenes/")) {
        norm.insert(0, "scenes/");
    }

    auto file = vfs.read_file(norm);
    if (!file) return std::unexpected(file.error());

    if (file->data.size() >= 4u && std::memcmp(file->data.data(), "bvcd", 4) == 0) {
        return parse_bvcd(file->data);
    }
    const std::string_view text(reinterpret_cast<const char*>(file->data.data()), file->data.size());
    return parse_vcd_text(text);
}

} // namespace slw::formats
