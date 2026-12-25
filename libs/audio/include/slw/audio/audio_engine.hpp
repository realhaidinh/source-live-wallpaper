#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/audio_scripts.hpp"
#include "slw/formats/entity.hpp"
#include "slw/sim/sim_snapshot.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/vec3.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

namespace slw::audio {

inline constexpr uint32_t k_max_voices = 64u;

struct AudioConfig {
    bool enabled = true;
    float volume = 0.5f;
    uint32_t sample_rate = 48000u;
    size_t lru_budget_bytes = 64u * 1024u * 1024u;
    size_t pcm_decode_threshold_bytes = 2u * 1024u * 1024u;
    bool open_device = true;
};

struct ListenerState {
    glm::vec3 origin{ 0.0f };
    glm::vec3 forward{ 1.0f, 0.0f, 0.0f };
    glm::vec3 right{ 0.0f, -1.0f, 0.0f };
};

struct AudioStats {
    uint32_t active_voices = 0;
    uint32_t loaded_clips = 0;
    size_t cache_bytes = 0;
    uint32_t missing_assets = 0;
    bool device_open = false;
};

// Opaque off-thread staged map audio payload produced by prepare_map_audio()
// and atomically installed by commit_prepared_map_audio().
struct PreparedMapAudio;
struct PreparedMapAudioDeleter {
    void operator()(PreparedMapAudio* ptr) const noexcept;
};
using PreparedMapAudioPtr = std::unique_ptr<PreparedMapAudio, PreparedMapAudioDeleter>;

// Portable Source Engine map audio mixer backed by miniaudio.
// Supports headlessly testable deterministic mixing (mix_frames) and optional live playback device.
class AudioEngine {
public:
    AudioEngine();
    ~AudioEngine();

    AudioEngine(const AudioEngine&) = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    [[nodiscard]] VoidResult init(const AudioConfig& cfg = {});
    void shutdown();

    // Sets a mount identity string (e.g. game_dir path); changing it invalidates cached soundscripts/soundscapes/assets.
    void set_game_mount_key(std::string_view key);

    // Prepares map audio assets/scripts off-lock without mutating live playback state.
    // Safe to run on a background loader thread while another map is playing.
    [[nodiscard]] Result<PreparedMapAudioPtr> prepare_map_audio(const vfs::FileSystem& vfs,
                                                                const formats::EntityList& entities,
                                                                std::string_view game_mount_key = {});

    // Atomically installs a PreparedMapAudio result on the control/render thread.
    void commit_prepared_map_audio(PreparedMapAudioPtr prepared);

    // Convenience synchronous helper: prepare_map_audio() + commit_prepared_map_audio().
    [[nodiscard]] VoidResult load_map_audio(const vfs::FileSystem& vfs, const formats::EntityList& entities);
    void unload_map();

    // Applies latest simulation snapshot and listener orientation from the control/render thread.
    void sync_snapshot(const sim::SimSnapshot& snap, const ListenerState& listener);

    void set_enabled(bool enabled) noexcept;
    void set_volume(float volume_0_to_1) noexcept;
    void set_paused_mute(bool muted) noexcept;
    void set_external_mute(bool muted) noexcept;

    // Pure deterministic stereo float32 mixer (callable directly by headless tests or the audio device callback).
    void mix_frames(float* out_stereo_interleaved, uint32_t frame_count, uint32_t sample_rate);

    [[nodiscard]] AudioStats stats() const noexcept;
    [[nodiscard]] const formats::SoundScriptTable& soundscripts() const noexcept;
    [[nodiscard]] const formats::SoundscapeTable& soundscapes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace slw::audio
