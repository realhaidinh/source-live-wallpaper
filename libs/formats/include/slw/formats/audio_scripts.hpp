#pragma once

#include "slw/core/error.hpp"
#include "slw/core/hash.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/vec3.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace slw::formats {

// Normalizes a Source sound path:
// - Strips leading Source sound prefix/channel characters (* # @ ^ ) ( > < ! ~ $ ? &)
// - Normalizes backslashes to '/' and lowercases ASCII
// - Rejects empty paths, absolute paths, drive letters, and '..' traversal segments
// - Prepends "sound/" if not already prefixed
[[nodiscard]] Result<std::string> normalize_sound_path(std::string_view raw);

struct WavLoopInfo {
    bool has_loop = false;
    uint64_t loop_start_frame = 0;
    uint64_t loop_end_frame = 0; // 0 = loop until end of PCM stream
};

// Bounds-checked RIFF/WAVE chunk scanner for Source Engine loop metadata.
// Reads 'smpl' (Sampler chunk, first loop) first; falls back to 'cue ' (first cue point).
// Malformed or truncated buffers return { false, 0, 0 }.
[[nodiscard]] WavLoopInfo parse_wav_loop_points(std::span<const std::byte> wav_bytes) noexcept;

struct SoundScriptEntry {
    std::string name;
    std::string channel;
    float volume_min = 1.0f;
    float volume_max = 1.0f;
    float pitch_min = 100.0f;
    float pitch_max = 100.0f;
    float soundlevel_db = 75.0f; // 0 = SNDLVL_NONE (global / non-attenuated)
    std::vector<std::string> waves;
};

using SoundScriptTable =
    std::unordered_map<std::string, SoundScriptEntry, util::TransparentStringHash, std::equal_to<>>;

[[nodiscard]] VoidResult parse_soundscript_file(std::string_view text, SoundScriptTable& out);
[[nodiscard]] Result<SoundScriptTable> load_soundscripts_from_vfs(const vfs::FileSystem& vfs);

struct PlayLoopingRule {
    std::string wave;
    float volume_min = 1.0f;
    float volume_max = 1.0f;
    float pitch_min = 100.0f;
    float pitch_max = 100.0f;
    float soundlevel_db = 75.0f;
    float attenuation = 0.0f;
    int32_t position_index = -1; // -1 = ambient/2D, 0..7 = env_soundscape position0..7
    std::optional<glm::vec3> origin;
};

struct PlayRandomRule {
    float time_min = 1.0f;
    float time_max = 5.0f;
    float volume_min = 1.0f;
    float volume_max = 1.0f;
    float pitch_min = 100.0f;
    float pitch_max = 100.0f;
    float soundlevel_db = 75.0f;
    int32_t position_index = -1;
    std::vector<std::string> waves;
};

struct PlaySoundscapeRule {
    std::string name;
    float volume = 1.0f;
};

struct SoundscapeDef {
    std::string name;
    int32_t dsp = 0;
    std::vector<PlayLoopingRule> looping;
    std::vector<PlayRandomRule> random;
    std::vector<PlaySoundscapeRule> sub_soundscapes;
};

using SoundscapeTable =
    std::unordered_map<std::string, SoundscapeDef, util::TransparentStringHash, std::equal_to<>>;

[[nodiscard]] VoidResult parse_soundscape_file(std::string_view text, SoundscapeTable& out);
[[nodiscard]] Result<SoundscapeTable> load_soundscapes_from_vfs(const vfs::FileSystem& vfs);

} // namespace slw::formats
