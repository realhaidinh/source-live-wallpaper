#include "slw/formats/audio_scripts.hpp"

#include "slw/core/binary_reader.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/keyvalues.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace slw::formats {

namespace {

bool is_source_sound_prefix_char(char c) noexcept {
    switch (c) {
    case '*':
    case '#':
    case '@':
    case '^':
    case ')':
    case '(':
    case '>':
    case '<':
    case '!':
    case '~':
    case '$':
    case '?':
    case '&':
        return true;
    default:
        return false;
    }
}

float parse_volume_token(std::string_view tok) noexcept {
    tok = util::trim_ascii(tok);
    if (util::equals_ignore_case(tok, "VOL_NORM")) return 1.0f;
    if (auto v = util::parse_float(tok)) return std::clamp(*v, 0.0f, 1.0f);
    return 1.0f;
}

float parse_pitch_token(std::string_view tok) noexcept {
    tok = util::trim_ascii(tok);
    if (util::equals_ignore_case(tok, "PITCH_NORM")) return 100.0f;
    if (util::equals_ignore_case(tok, "PITCH_LOW")) return 95.0f;
    if (util::equals_ignore_case(tok, "PITCH_HIGH")) return 120.0f;
    if (auto v = util::parse_float(tok)) return std::clamp(*v, 1.0f, 255.0f);
    return 100.0f;
}

void parse_float_range(std::string_view raw, float (*parse_one)(std::string_view) noexcept, float& out_min,
                       float& out_max) noexcept {
    raw = util::trim_ascii(raw);
    if (raw.empty()) return;
    const size_t comma = raw.find(',');
    if (comma == std::string_view::npos) {
        const float v = parse_one(raw);
        out_min = v;
        out_max = v;
        return;
    }
    const float a = parse_one(raw.substr(0, comma));
    const float b = parse_one(raw.substr(comma + 1));
    out_min = std::min(a, b);
    out_max = std::max(a, b);
}

float parse_time_token(std::string_view tok) noexcept {
    if (auto v = util::parse_float(util::trim_ascii(tok))) {
        return std::max(0.05f, *v);
    }
    return 1.0f;
}

float parse_attenuation_to_db(std::string_view raw) noexcept {
    raw = util::trim_ascii(raw);
    if (util::equals_ignore_case(raw, "ATTN_NONE")) return 0.0f;
    if (util::equals_ignore_case(raw, "ATTN_NORM")) return 75.0f;
    if (util::equals_ignore_case(raw, "ATTN_IDLE")) return 60.0f;
    if (util::equals_ignore_case(raw, "ATTN_STATIC")) return 66.0f;
    if (util::equals_ignore_case(raw, "ATTN_RICOCHET")) return 65.0f;
    if (util::equals_ignore_case(raw, "ATTN_GUNFIRE")) return 140.0f;
    if (auto a = util::parse_float(raw)) {
        if (*a <= 0.0f) return 0.0f;
        return std::clamp(50.0f + 20.0f / (*a), 20.0f, 180.0f);
    }
    return 75.0f;
}

float parse_soundlevel_db(std::string_view raw) noexcept {
    raw = util::trim_ascii(raw);
    if (raw.empty()) return 75.0f;

    if (util::equals_ignore_case(raw, "SNDLVL_NONE") || util::equals_ignore_case(raw, "0")) return 0.0f;
    if (util::equals_ignore_case(raw, "SNDLVL_NORM")) return 75.0f;
    if (util::equals_ignore_case(raw, "SNDLVL_IDLE")) return 60.0f;
    if (util::equals_ignore_case(raw, "SNDLVL_STATIC")) return 66.0f;
    if (util::equals_ignore_case(raw, "SNDLVL_TALKING")) return 80.0f;
    if (util::equals_ignore_case(raw, "SNDLVL_GUNFIRE")) return 140.0f;

    if (util::starts_with_ignore_case(raw, "SNDLVL_")) {
        std::string_view rest = raw.substr(7);
        if (util::ends_with_ignore_case(rest, "dB")) {
            rest.remove_suffix(2);
        }
        if (auto v = util::parse_float(rest)) {
            return std::clamp(*v, 0.0f, 180.0f);
        }
    }

    if (util::starts_with_ignore_case(raw, "ATTN_")) {
        return parse_attenuation_to_db(raw);
    }

    if (auto v = util::parse_float(raw)) {
        return std::clamp(*v, 0.0f, 180.0f);
    }

    return 75.0f;
}

void append_normalized_wave(std::string_view raw_wave, std::vector<std::string>& out_waves) {
    if (auto norm = normalize_sound_path(raw_wave)) {
        out_waves.push_back(std::move(*norm));
    }
}

bool fourcc_eq(std::span<const std::byte> data, size_t offset, const char (&tag)[5]) noexcept {
    if (!util::has_range(data.size(), offset, 4u)) return false;
    return std::memcmp(data.data() + offset, tag, 4u) == 0;
}

} // namespace

Result<std::string> normalize_sound_path(std::string_view raw) {
    raw = util::trim_ascii(raw);
    while (!raw.empty() && is_source_sound_prefix_char(raw.front())) {
        raw.remove_prefix(1);
    }
    raw = util::trim_ascii(raw);
    if (raw.empty()) {
        return make_error(ErrorCode::InvalidFormat, "Empty sound path");
    }

    // Reject absolute paths or drive letters before normalizing through VFS helper.
    if (raw.front() == '/' || raw.front() == '\\' || (raw.size() >= 2 && raw[1] == ':')) {
        return make_error(ErrorCode::InvalidFormat, "Absolute sound path rejected: '{}'", raw);
    }

    auto vfs_norm = vfs::normalize_virtual_path(raw);
    if (!vfs_norm) {
        return std::unexpected(vfs_norm.error());
    }
    if (vfs_norm->empty()) {
        return make_error(ErrorCode::InvalidFormat, "Sound path normalized to empty: '{}'", raw);
    }

    if (!util::starts_with_ignore_case(*vfs_norm, "sound/")) {
        vfs_norm->insert(0, "sound/");
    }
    return *vfs_norm;
}

WavLoopInfo parse_wav_loop_points(std::span<const std::byte> wav_bytes) noexcept {
    WavLoopInfo result{};
    if (!util::has_range(wav_bytes.size(), 0u, 12u)) {
        return result;
    }
    if (!fourcc_eq(wav_bytes, 0u, "RIFF") || !fourcc_eq(wav_bytes, 8u, "WAVE")) {
        return result;
    }

    bool has_smpl = false;
    WavLoopInfo smpl_info{};
    bool has_cue = false;
    WavLoopInfo cue_info{};

    size_t offset = 12u;
    while (util::has_range(wav_bytes.size(), offset, 8u)) {
        const size_t tag_offset = offset;
        offset += 4u;
        uint32_t chunk_size = 0u;
        if (!util::read_le_checked(wav_bytes, offset, chunk_size)) {
            break;
        }
        if (!util::has_range(wav_bytes.size(), offset, chunk_size)) {
            break;
        }

        if (fourcc_eq(wav_bytes, tag_offset, "smpl") && !has_smpl) {
            // Sampler chunk header is 36 bytes (9 x u32); cSampleLoops is at offset 28.
            // Each sample loop entry is 24 bytes (6 x u32): dwIdentifier, dwType, dwStart, dwEnd, dwFraction, dwPlayCount.
            if (chunk_size >= 36u + 24u) {
                const uint32_t num_loops = util::read_u32_le(wav_bytes, offset + 28u);
                if (num_loops >= 1u) {
                    const size_t loop_ofs = offset + 36u;
                    const uint32_t loop_start = util::read_u32_le(wav_bytes, loop_ofs + 8u);
                    const uint32_t loop_end = util::read_u32_le(wav_bytes, loop_ofs + 12u);
                    smpl_info.has_loop = true;
                    smpl_info.loop_start_frame = loop_start;
                    smpl_info.loop_end_frame = (loop_end > loop_start) ? static_cast<uint64_t>(loop_end) : 0u;
                    has_smpl = true;
                }
            }
        } else if (fourcc_eq(wav_bytes, tag_offset, "cue ") && !has_cue) {
            // Cue chunk: dwCuePoints (u32) + array of 24-byte cue points.
            // dwSampleOffset is at offset 20 inside each cue point (dwPosition at offset 4).
            if (chunk_size >= 4u + 24u) {
                const uint32_t num_cues = util::read_u32_le(wav_bytes, offset);
                if (num_cues >= 1u) {
                    const size_t pt_ofs = offset + 4u;
                    const uint32_t sample_offset = util::read_u32_le(wav_bytes, pt_ofs + 20u);
                    cue_info.has_loop = true;
                    cue_info.loop_start_frame = sample_offset;
                    cue_info.loop_end_frame = 0u;
                    has_cue = true;
                }
            }
        }

        // RIFF chunks are word-aligned (padded to even byte count).
        const size_t padded_size = static_cast<size_t>(chunk_size) + (static_cast<size_t>(chunk_size) & 1u);
        if (!util::has_range(wav_bytes.size(), offset, padded_size)) {
            break;
        }
        offset += padded_size;
    }

    if (has_smpl) return smpl_info;
    if (has_cue) return cue_info;
    return result;
}

VoidResult parse_soundscript_file(std::string_view text, SoundScriptTable& out) {
    auto roots = parse_key_values_multi(text);
    if (!roots) {
        return std::unexpected(roots.error());
    }

    for (const auto& node : *roots) {
        if (!node.is_section || node.key.empty()) continue;

        SoundScriptEntry entry{};
        entry.name = node.key;

        for (const auto& child : node.children) {
            if (!child.is_section) {
                if (util::equals_ignore_case(child.key, "channel")) {
                    entry.channel = child.value;
                } else if (util::equals_ignore_case(child.key, "volume")) {
                    parse_float_range(child.value, &parse_volume_token, entry.volume_min, entry.volume_max);
                } else if (util::equals_ignore_case(child.key, "pitch")) {
                    parse_float_range(child.value, &parse_pitch_token, entry.pitch_min, entry.pitch_max);
                } else if (util::equals_ignore_case(child.key, "soundlevel")) {
                    entry.soundlevel_db = parse_soundlevel_db(child.value);
                } else if (util::equals_ignore_case(child.key, "attenuation")) {
                    entry.soundlevel_db = parse_attenuation_to_db(child.value);
                } else if (util::equals_ignore_case(child.key, "wave")) {
                    append_normalized_wave(child.value, entry.waves);
                }
            } else if (util::equals_ignore_case(child.key, "rndwave")) {
                for (const auto& w : child.children) {
                    if (!w.is_section && util::equals_ignore_case(w.key, "wave")) {
                        append_normalized_wave(w.value, entry.waves);
                    }
                }
            }
        }

        std::string key_lower = util::to_lower_ascii(node.key);
        out.insert_or_assign(std::move(key_lower), std::move(entry));
    }

    return {};
}

Result<SoundScriptTable> load_soundscripts_from_vfs(const vfs::FileSystem& vfs) {
    SoundScriptTable table;
    auto manifest_res = vfs.read_file("scripts/game_sounds_manifest.txt");
    if (!manifest_res) {
        return std::unexpected(manifest_res.error());
    }

    const std::string_view manifest_text(reinterpret_cast<const char*>(manifest_res->data.data()),
                                         manifest_res->data.size());
    auto roots = parse_key_values_multi(manifest_text);
    if (!roots) {
        return std::unexpected(roots.error());
    }

    for (const auto& root : *roots) {
        for (const auto& child : root.children) {
            if (child.is_section) continue;
            if (!util::equals_ignore_case(child.key, "precache_file") &&
                !util::equals_ignore_case(child.key, "preload_file")) {
                continue;
            }
            if (child.value.empty()) continue;

            auto file_res = vfs.read_file(child.value);
            if (!file_res) {
                log::warn("Soundscripts: unable to read '{}': {}", child.value, file_res.error().message);
                continue;
            }
            const std::string_view script_text(reinterpret_cast<const char*>(file_res->data.data()),
                                               file_res->data.size());
            if (auto parse_res = parse_soundscript_file(script_text, table); !parse_res) {
                log::warn("Soundscripts: parse error in '{}': {}", child.value, parse_res.error().message);
            }
        }
    }

    return table;
}

VoidResult parse_soundscape_file(std::string_view text, SoundscapeTable& out) {
    auto roots = parse_key_values_multi(text);
    if (!roots) {
        return std::unexpected(roots.error());
    }

    for (const auto& node : *roots) {
        if (!node.is_section || node.key.empty()) continue;

        SoundscapeDef def{};
        def.name = node.key;

        for (const auto& child : node.children) {
            if (!child.is_section) {
                if (util::equals_ignore_case(child.key, "dsp")) {
                    def.dsp = util::parse_int(child.value).value_or(0);
                }
                continue;
            }

            if (util::equals_ignore_case(child.key, "playlooping")) {
                PlayLoopingRule rule{};
                for (const auto& field : child.children) {
                    if (field.is_section) continue;
                    if (util::equals_ignore_case(field.key, "wave")) {
                        if (auto norm = normalize_sound_path(field.value)) {
                            rule.wave = std::move(*norm);
                        }
                    } else if (util::equals_ignore_case(field.key, "volume")) {
                        parse_float_range(field.value, &parse_volume_token, rule.volume_min, rule.volume_max);
                    } else if (util::equals_ignore_case(field.key, "pitch")) {
                        parse_float_range(field.value, &parse_pitch_token, rule.pitch_min, rule.pitch_max);
                    } else if (util::equals_ignore_case(field.key, "soundlevel")) {
                        rule.soundlevel_db = parse_soundlevel_db(field.value);
                    } else if (util::equals_ignore_case(field.key, "attenuation")) {
                        if (auto a = util::parse_float(util::trim_ascii(field.value))) {
                            rule.attenuation = *a;
                        }
                        rule.soundlevel_db = parse_attenuation_to_db(field.value);
                    } else if (util::equals_ignore_case(field.key, "position")) {
                        if (auto idx = util::parse_int(field.value); idx && *idx >= 0 && *idx < 8) {
                            rule.position_index = *idx;
                        }
                    } else if (util::equals_ignore_case(field.key, "origin")) {
                        if (auto orig = math::parse_vec3_ascii(field.value)) {
                            rule.origin = *orig;
                        }
                    }
                }
                if (!rule.wave.empty()) {
                    def.looping.push_back(std::move(rule));
                }
            } else if (util::equals_ignore_case(child.key, "playrandom")) {
                PlayRandomRule rule{};
                for (const auto& field : child.children) {
                    if (!field.is_section) {
                        if (util::equals_ignore_case(field.key, "time")) {
                            parse_float_range(field.value, &parse_time_token, rule.time_min, rule.time_max);
                        } else if (util::equals_ignore_case(field.key, "volume")) {
                            parse_float_range(field.value, &parse_volume_token, rule.volume_min, rule.volume_max);
                        } else if (util::equals_ignore_case(field.key, "pitch")) {
                            parse_float_range(field.value, &parse_pitch_token, rule.pitch_min, rule.pitch_max);
                        } else if (util::equals_ignore_case(field.key, "soundlevel")) {
                            rule.soundlevel_db = parse_soundlevel_db(field.value);
                        } else if (util::equals_ignore_case(field.key, "attenuation")) {
                            rule.soundlevel_db = parse_attenuation_to_db(field.value);
                        } else if (util::equals_ignore_case(field.key, "position")) {
                            if (auto idx = util::parse_int(field.value); idx && *idx >= 0 && *idx < 8) {
                                rule.position_index = *idx;
                            }
                        } else if (util::equals_ignore_case(field.key, "wave")) {
                            append_normalized_wave(field.value, rule.waves);
                        }
                    } else if (util::equals_ignore_case(field.key, "rndwave")) {
                        for (const auto& w : field.children) {
                            if (!w.is_section && util::equals_ignore_case(w.key, "wave")) {
                                append_normalized_wave(w.value, rule.waves);
                            }
                        }
                    }
                }
                if (!rule.waves.empty()) {
                    def.random.push_back(std::move(rule));
                }
            } else if (util::equals_ignore_case(child.key, "playsoundscape")) {
                PlaySoundscapeRule rule{};
                for (const auto& field : child.children) {
                    if (field.is_section) continue;
                    if (util::equals_ignore_case(field.key, "name")) {
                        rule.name = field.value;
                    } else if (util::equals_ignore_case(field.key, "volume")) {
                        rule.volume = parse_volume_token(field.value);
                    }
                }
                if (!rule.name.empty()) {
                    def.sub_soundscapes.push_back(std::move(rule));
                }
            }
        }

        std::string key_lower = util::to_lower_ascii(node.key);
        out.insert_or_assign(std::move(key_lower), std::move(def));
    }

    return {};
}

Result<SoundscapeTable> load_soundscapes_from_vfs(const vfs::FileSystem& vfs) {
    SoundscapeTable table;
    auto manifest_res = vfs.read_file("scripts/soundscapes_manifest.txt");
    if (!manifest_res) {
        return std::unexpected(manifest_res.error());
    }

    const std::string_view manifest_text(reinterpret_cast<const char*>(manifest_res->data.data()),
                                         manifest_res->data.size());
    auto roots = parse_key_values_multi(manifest_text);
    if (!roots) {
        return std::unexpected(roots.error());
    }

    for (const auto& root : *roots) {
        for (const auto& child : root.children) {
            if (child.is_section || !util::equals_ignore_case(child.key, "file") || child.value.empty()) {
                continue;
            }
            auto file_res = vfs.read_file(child.value);
            if (!file_res) {
                log::warn("Soundscapes: unable to read '{}': {}", child.value, file_res.error().message);
                continue;
            }
            const std::string_view script_text(reinterpret_cast<const char*>(file_res->data.data()),
                                               file_res->data.size());
            if (auto parse_res = parse_soundscape_file(script_text, table); !parse_res) {
                log::warn("Soundscapes: parse error in '{}': {}", child.value, parse_res.error().message);
            }
        }
    }

    return table;
}

} // namespace slw::formats
