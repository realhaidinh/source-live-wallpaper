#include "slw/audio/audio_engine.hpp"

#include "slw/audio/steam_audio_acoustics.hpp"
#include "slw/audio/steam_audio_loader.hpp"
#include "slw/core/hash.hpp"
#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"

#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#include <miniaudio.h>

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace slw::audio {

namespace {

constexpr uint32_t k_max_soundscape_depth = 8u;
constexpr float k_soundscape_crossfade_secs = 1.5f;
constexpr float k_master_ramp_secs = 0.05f;
constexpr uint32_t k_stream_chunk_frames = 512u;
constexpr float k_pi_over_4 = 0.7853981633974483f;

struct AudioAsset {
    std::string key;
    bool is_stream = false;
    uint32_t sample_rate = 44100u;
    uint32_t channels = 1u;
    uint64_t total_frames = 0u;
    formats::WavLoopInfo loop_info{};
    std::vector<int16_t> pcm16;
    std::vector<std::byte> raw_bytes;
    size_t memory_bytes = 0u;
    uint64_t last_use_gen = 0u;
    bool pinned = false;
};

struct StreamState {
    ma_decoder decoder{};
    bool decoder_initialized = false;
    std::array<float, (k_stream_chunk_frames + 2u) * 2u> buf{};
    uint32_t buf_frames = 0u;
    uint64_t buf_start_src_frame = 0u; // Source-rate frame index corresponding to buf[0]
    double src_cursor = 0.0;           // Current fractional source-rate frame position
    bool eof_reached = false;

    ~StreamState() {
        if (decoder_initialized) {
            ma_decoder_uninit(&decoder);
            decoder_initialized = false;
        }
    }
};

enum class VoiceOwner : uint8_t {
    AmbientGeneric = 0,
    SoundscapeLoop = 1,
    SoundscapeRandom = 2,
    DiscreteEvent = 3,
};

sim::AudioCategory classify_sound_category(std::string_view path_or_name, bool is_global, bool is_soundscape) noexcept {
    const std::string lower = util::to_lower_ascii(path_or_name);
    if (lower.find("sound/music/") != std::string::npos || lower.starts_with("music/") ||
        lower.find("hl2_song") != std::string::npos || lower.find("ep1_song") != std::string::npos ||
        lower.find("ep2_song") != std::string::npos || lower.find("song_") != std::string::npos) {
        return sim::AudioCategory::Music;
    }
    if (is_soundscape || is_global) {
        return sim::AudioCategory::Ambience;
    }
    return sim::AudioCategory::NpcSfx;
}

struct ActiveVoice {
    uint64_t voice_id = 0u;
    VoiceOwner owner = VoiceOwner::AmbientGeneric;
    sim::AudioCategory category = sim::AudioCategory::Ambience;
    uint32_t entity_id = 0u;
    uint64_t soundscape_gen = 0u;
    std::shared_ptr<AudioAsset> asset;
    std::unique_ptr<StreamState> stream;
    bool looping = false;
    double frame_cursor = 0.0;

    float current_fade = 1.0f;
    float target_fade = 1.0f;
    float fade_rate = 0.0f; // gain/sec; 0 = instant
    bool stop_on_zero = false;

    float base_volume = 1.0f;
    float ss_volume_mult = 1.0f;
    float pitch = 100.0f;
    bool pitch_from_ss = false;
    float ss_pitch = 100.0f;
    float smoothed_occlusion = 1.0f;

    bool is_global = true;
    bool use_radius_attenuation = false;
    glm::vec3 pos{ 0.0f };
    float radius = 1250.0f;
    float soundlevel_db = 75.0f;
    int32_t position_index = -1;
    bool finished = false;
};

struct AmbientEntityMeta {
    std::string message;
    bool has_soundscript = false;
    float ss_vol_min = 1.0f;
    float ss_vol_max = 1.0f;
    float ss_pitch_min = 100.0f;
    float ss_pitch_max = 100.0f;
    float ss_soundlevel_db = 75.0f;
    std::vector<std::shared_ptr<AudioAsset>> assets;
    uint32_t last_play_seq = 0u;
    bool last_playing = false;
};

struct RandomRuleScheduler {
    std::vector<std::shared_ptr<AudioAsset>> assets;
    float time_min = 1.0f;
    float time_max = 5.0f;
    float next_trigger_secs = 1.0f;
    float volume_min = 1.0f;
    float volume_max = 1.0f;
    float pitch_min = 100.0f;
    float pitch_max = 100.0f;
    float soundlevel_db = 75.0f;
    int32_t position_index = -1;
    float sub_volume = 1.0f;
};

using AssetCacheMap =
    std::unordered_map<std::string, std::shared_ptr<AudioAsset>, util::TransparentStringHash, std::equal_to<>>;
using StringSet = std::unordered_set<std::string, util::TransparentStringHash, std::equal_to<>>;

uint32_t xorshift32(uint32_t& state) noexcept {
    uint32_t x = state ? state : 0x6D2B79F5u;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    state = x;
    return x;
}

float rand_unit(uint32_t& state) noexcept {
    return static_cast<float>(xorshift32(state) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float rand_range(uint32_t& state, float lo, float hi) noexcept {
    if (hi <= lo) return lo;
    return lo + (hi - lo) * rand_unit(state);
}

void compute_voice_gains(const ActiveVoice& v, const ListenerState& listener, float& out_l, float& out_r) noexcept {
    const float base = (std::isfinite(v.base_volume) && v.base_volume > 0.0f) ? v.base_volume : 0.0f;
    if (v.is_global) {
        out_l = base;
        out_r = base;
        return;
    }

    const glm::vec3 delta = v.pos - listener.origin;
    const float dist = glm::length(delta);
    if (!std::isfinite(dist)) {
        out_l = 0.0f;
        out_r = 0.0f;
        return;
    }

    float atten = 1.0f;
    if (v.use_radius_attenuation && v.radius > 0.0f) {
        const float min_dist = 0.08f * v.radius;
        if (dist >= v.radius) {
            atten = 0.0f;
        } else if (dist > min_dist) {
            const float t = (dist - min_dist) / (v.radius - min_dist);
            atten = (1.0f - t) * (1.0f - t);
        }
    } else if (v.soundlevel_db > 0.0f) {
        const float dist_mult = std::pow(10.0f, -(v.soundlevel_db - 70.0f) / 20.0f);
        constexpr float k_ref_dist_units = 60.0f;
        const float eff_dist = std::max(0.0f, dist - k_ref_dist_units);
        atten = 1.0f / (1.0f + dist_mult * eff_dist / 240.0f);
        if (atten < 0.002f) atten = 0.0f;
    }

    if (atten <= 0.0f || !std::isfinite(atten)) {
        out_l = 0.0f;
        out_r = 0.0f;
        return;
    }

    const glm::vec3 dir = (dist > 1e-3f) ? (delta / dist) : listener.forward;
    const float pan = std::clamp(glm::dot(dir, listener.right), -1.0f, 1.0f);
    const float angle = (pan + 1.0f) * k_pi_over_4;
    out_l = base * atten * std::cos(angle);
    out_r = base * atten * std::sin(angle);
}

// Decodes or keeps compressed bytes off-lock.
std::shared_ptr<AudioAsset> decode_asset_from_vfs(const vfs::FileSystem& vfs, std::string_view norm_path,
                                                  size_t pcm_decode_threshold_bytes) {
    auto file_res = vfs.read_file(norm_path);
    if (!file_res || file_res->data.empty()) {
        log::warn("Audio: missing or empty sound asset '{}'", norm_path);
        return nullptr;
    }

    const auto& bytes = file_res->data;
    const formats::WavLoopInfo raw_loop = formats::parse_wav_loop_points(bytes);

    ma_decoder_config dec_cfg = ma_decoder_config_init(ma_format_s16, 0u, 0u);
    ma_decoder probe{};
    if (ma_decoder_init_memory(bytes.data(), bytes.size(), &dec_cfg, &probe) != MA_SUCCESS) {
        log::warn("Audio: failed to decode '{}'", norm_path);
        return nullptr;
    }

    const uint32_t channels = std::max<uint32_t>(1u, probe.outputChannels);
    const uint32_t sample_rate = std::max<uint32_t>(1u, probe.outputSampleRate);
    ma_uint64 length_frames = 0u;
    const ma_result len_res = ma_decoder_get_length_in_pcm_frames(&probe, &length_frames);

    const size_t bytes_per_frame = static_cast<size_t>(channels) * sizeof(int16_t);
    const size_t max_pcm_frames = (bytes_per_frame > 0u) ? (pcm_decode_threshold_bytes / bytes_per_frame) : 0u;

    auto asset = std::make_shared<AudioAsset>();
    asset->key = std::string(norm_path);
    asset->sample_rate = sample_rate;
    asset->channels = channels;
    asset->loop_info = raw_loop;

    const bool try_pcm_decode = (len_res == MA_SUCCESS && length_frames > 0u && length_frames <= max_pcm_frames);

    bool decoded_to_pcm = false;
    if (try_pcm_decode) {
        std::vector<int16_t> pcm;
        pcm.reserve(static_cast<size_t>(length_frames) * channels);
        std::array<int16_t, 2048u> chunk{};
        const ma_uint64 chunk_frames = chunk.size() / channels;
        uint64_t total_read = 0u;
        bool exceeded = false;

        while (chunk_frames > 0u) {
            ma_uint64 read_now = 0u;
            const ma_result r = ma_decoder_read_pcm_frames(&probe, chunk.data(), chunk_frames, &read_now);
            if (read_now > 0u) {
                if (total_read + read_now > max_pcm_frames) {
                    exceeded = true;
                    break;
                }
                pcm.insert(pcm.end(), chunk.data(), chunk.data() + read_now * channels);
                total_read += read_now;
            }
            if (r != MA_SUCCESS || read_now == 0u) {
                break;
            }
        }

        if (!exceeded && total_read > 0u) {
            asset->is_stream = false;
            asset->total_frames = total_read;
            asset->pcm16 = std::move(pcm);
            asset->memory_bytes = asset->pcm16.size() * sizeof(int16_t);

            if (asset->loop_info.has_loop) {
                if (asset->loop_info.loop_start_frame >= asset->total_frames) {
                    asset->loop_info.has_loop = false;
                    asset->loop_info.loop_start_frame = 0u;
                    asset->loop_info.loop_end_frame = 0u;
                } else {
                    if (asset->loop_info.loop_end_frame == 0u || asset->loop_info.loop_end_frame > asset->total_frames) {
                        asset->loop_info.loop_end_frame = asset->total_frames;
                    }
                    if (asset->loop_info.loop_end_frame <= asset->loop_info.loop_start_frame) {
                        asset->loop_info.has_loop = false;
                    }
                }
            }
            decoded_to_pcm = true;
        }
    }

    ma_decoder_uninit(&probe);

    if (!decoded_to_pcm) {
        asset->is_stream = true;
        asset->total_frames = length_frames;
        asset->raw_bytes = std::move(file_res->data);
        asset->memory_bytes = asset->raw_bytes.size();
        if (asset->loop_info.has_loop && asset->total_frames > 0u) {
            if (asset->loop_info.loop_start_frame >= asset->total_frames) {
                asset->loop_info.has_loop = false;
                asset->loop_info.loop_start_frame = 0u;
                asset->loop_info.loop_end_frame = 0u;
            } else if (asset->loop_info.loop_end_frame > asset->total_frames) {
                asset->loop_info.loop_end_frame = asset->total_frames;
            }
            if (asset->loop_info.loop_end_frame != 0u &&
                asset->loop_info.loop_end_frame <= asset->loop_info.loop_start_frame) {
                asset->loop_info.has_loop = false;
            }
        }
    }

    return asset;
}

std::unique_ptr<StreamState> create_stream_state(const AudioAsset& asset) {
    if (!asset.is_stream || asset.raw_bytes.empty()) return nullptr;
    auto st = std::make_unique<StreamState>();
    // Decode at native source sample rate so RIFF loop_start/loop_end frame indices are exact
    // and pitch shifting works seamlessly via linear resampling in mix_frames.
    ma_decoder_config dcfg = ma_decoder_config_init(ma_format_f32, 2u, asset.sample_rate);
    if (ma_decoder_init_memory(asset.raw_bytes.data(), asset.raw_bytes.size(), &dcfg, &st->decoder) != MA_SUCCESS) {
        return nullptr;
    }
    st->decoder_initialized = true;
    return st;
}

void compute_effective_loop(const AudioAsset& asset, uint64_t& out_start, uint64_t& out_end) noexcept {
    if (asset.loop_info.has_loop) {
        out_start = asset.loop_info.loop_start_frame;
        if (asset.loop_info.loop_end_frame > out_start &&
            (asset.total_frames == 0u || asset.loop_info.loop_end_frame <= asset.total_frames)) {
            out_end = asset.loop_info.loop_end_frame;
        } else {
            out_end = asset.total_frames;
        }
        return;
    }
    out_start = 0u;
    out_end = asset.total_frames;
}

// Advances a streaming voice's native-rate chunk buffer so that [frame_idx, frame_idx + 1] are readable if available.
bool ensure_stream_frames_available(StreamState& st, bool looping, uint64_t loop_start, uint64_t loop_end,
                                    uint64_t want_idx) noexcept {
    if (st.buf_frames > 0u && want_idx >= st.buf_start_src_frame &&
        want_idx + 1u < st.buf_start_src_frame + st.buf_frames) {
        return true;
    }

    auto seek_and_reset = [&](uint64_t target_frame) noexcept -> bool {
        ma_result sr = ma_decoder_seek_to_pcm_frame(&st.decoder, target_frame);
        if (sr != MA_SUCCESS && target_frame != 0u) {
            target_frame = 0u;
            sr = ma_decoder_seek_to_pcm_frame(&st.decoder, 0u);
        }
        if (sr != MA_SUCCESS) return false;
        st.buf_start_src_frame = target_frame;
        st.buf_frames = 0u;
        st.src_cursor = static_cast<double>(target_frame);
        st.eof_reached = false;
        return true;
    };

    if (st.buf_frames > 0u && want_idx < st.buf_start_src_frame) {
        if (!seek_and_reset(want_idx)) return false;
    }

    // Read forward in chunks until want_idx + 1 is covered or EOF/loop boundary is reached.
    for (int guard = 0; guard < 8; ++guard) {
        if (st.buf_frames > 0u && want_idx >= st.buf_start_src_frame &&
            want_idx + 1u < st.buf_start_src_frame + st.buf_frames) {
            return true;
        }
        if (st.eof_reached) {
            if (st.buf_frames > 0u && want_idx >= st.buf_start_src_frame &&
                want_idx < st.buf_start_src_frame + st.buf_frames) {
                return true;
            }
            return false;
        }

        // Preserve the last frame of the current buffer when advancing across a chunk boundary for interpolation.
        uint32_t carry = 0u;
        uint64_t next_read_frame = st.buf_start_src_frame + st.buf_frames;
        if (st.buf_frames > 0u && want_idx == next_read_frame - 1u) {
            st.buf[0] = st.buf[(st.buf_frames - 1u) * 2u];
            st.buf[1] = st.buf[(st.buf_frames - 1u) * 2u + 1u];
            st.buf_start_src_frame = next_read_frame - 1u;
            carry = 1u;
        } else {
            st.buf_start_src_frame = next_read_frame;
            carry = 0u;
        }

        uint32_t max_to_read = k_stream_chunk_frames;
        if (looping && loop_end > 0u && next_read_frame < loop_end) {
            const uint64_t until_loop = loop_end - next_read_frame;
            if (until_loop < max_to_read) {
                max_to_read = static_cast<uint32_t>(until_loop);
            }
        }

        ma_uint64 read_now = 0u;
        if (max_to_read > 0u) {
            (void)ma_decoder_read_pcm_frames(&st.decoder, st.buf.data() + carry * 2u, max_to_read, &read_now);
        }
        st.buf_frames = carry + static_cast<uint32_t>(read_now);

        if (read_now < max_to_read || (looping && loop_end > 0u && next_read_frame + read_now >= loop_end)) {
            if (looping && (read_now == 0u || (loop_end > 0u && next_read_frame + read_now >= loop_end))) {
                // If we already have want_idx inside buf, return now; caller will wrap cursor cleanly next frame.
                if (st.buf_frames > 0u && want_idx >= st.buf_start_src_frame &&
                    want_idx < st.buf_start_src_frame + st.buf_frames) {
                    if (st.buf_frames == carry) {
                        // Nothing left before wrap; seek immediately
                        if (!seek_and_reset(loop_start)) {
                            st.eof_reached = true;
                            return false;
                        }
                        want_idx = loop_start;
                        continue;
                    }
                    return true;
                }
                if (!seek_and_reset(loop_start)) {
                    st.eof_reached = true;
                    return false;
                }
                want_idx = loop_start;
                continue;
            }
            st.eof_reached = true;
        }

        if (st.buf_frames > 0u && want_idx >= st.buf_start_src_frame &&
            want_idx < st.buf_start_src_frame + st.buf_frames) {
            return true;
        }
        if (read_now == 0u) {
            st.eof_reached = true;
            return false;
        }
    }
    return false;
}

} // namespace

struct PreparedMapAudio {
    std::string game_mount_key;
    bool scripts_fresh = false;
    std::shared_ptr<formats::SoundScriptTable> soundscripts;
    std::shared_ptr<formats::SoundscapeTable> soundscapes;
    std::shared_ptr<formats::SurfacePropertyTable> surface_props;
    std::unique_ptr<SteamAudioAcoustics> acoustics;
    AssetCacheMap new_assets;
    StringSet pinned_keys;
    StringSet new_missing_keys;
    uint32_t missing_assets = 0u;
    std::unordered_map<uint32_t, AmbientEntityMeta> ambient_meta;
    std::unordered_map<uint32_t, std::string> soundscape_meta;
};

void PreparedMapAudioDeleter::operator()(PreparedMapAudio* ptr) const noexcept {
    delete ptr;
}

struct AudioEngine::Impl {
    AudioConfig cfg{};
    bool initialized = false;
    bool device_open = false;
    ma_device device{};

    mutable std::mutex mutex;
    std::string game_mount_key;
    bool scripts_loaded = false;
    std::shared_ptr<formats::SoundScriptTable> soundscripts = std::make_shared<formats::SoundScriptTable>();
    std::shared_ptr<formats::SoundscapeTable> soundscapes = std::make_shared<formats::SoundscapeTable>();
    std::shared_ptr<formats::SurfacePropertyTable> surface_props = std::make_shared<formats::SurfacePropertyTable>();

    SteamAudioApi steam_audio_api;
    std::unique_ptr<SteamAudioAcoustics> active_acoustics;
    std::atomic<bool> prep_cancel{ false };
    AcousticSimOutput cached_acoustic_output{};
    uint32_t last_acoustic_sources = 0u;
    uint64_t next_voice_id = 1u;
    uint64_t last_event_seq = 0u;

    // Zero-alloc pre-allocated reverb delay lines driven by Steam Audio ray-traced reverbTimes (spatial voices only)
    static constexpr uint32_t k_reverb_buf_len = 4096u;
    static constexpr uint32_t k_ipl_frame_size = 512u;
    static constexpr uint32_t k_max_binaural_slots = 16u;
    std::array<float, k_reverb_buf_len> reverb_buf_l{};
    std::array<float, k_reverb_buf_len> reverb_buf_r{};
    std::array<float, k_ipl_frame_size * 2u> spatial_wet_bus{};
    uint32_t reverb_write_idx = 0u;

    // Zero-alloc 512-frame output FIFO so Steam Audio IPLBinauralEffect ALWAYS processes exact 512-frame blocks
    // even when WASAPI/miniaudio requests 480-frame (10 ms) callbacks.
    std::array<float, k_ipl_frame_size * 2u> mix_fifo{};
    uint32_t mix_fifo_read = 0u;
    uint32_t mix_fifo_avail = 0u;
    uint32_t mix_fifo_sr = 0u;

#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
    std::array<IPLBinauralEffect, k_max_binaural_slots> binaural_effects{};
    std::array<uint64_t, k_max_binaural_slots> binaural_owner_ids{};
    uint32_t binaural_slot_count = 0u;
    IPLAudioBuffer ipl_mono_buf{};
    IPLAudioBuffer ipl_stereo_buf{};
    bool ipl_buffers_allocated = false;
#endif

    AssetCacheMap asset_cache;
    StringSet missing_keys;
    size_t cache_bytes = 0u;
    uint64_t cache_gen = 0u;
    uint32_t missing_assets = 0u;

    std::unordered_map<uint32_t, AmbientEntityMeta> ambient_meta;
    std::unordered_map<uint32_t, std::string> soundscape_meta;

    ListenerState listener{};
    std::vector<ActiveVoice> voices;
    std::vector<std::unique_ptr<StreamState>> retired_streams; // Freed only on control thread, never in audio callback
    std::vector<RandomRuleScheduler> random_schedulers;
    int32_t active_soundscape_entity = -1;
    uint64_t soundscape_gen = 0u;
    std::array<glm::vec3, 8> soundscape_positions{};
    uint8_t soundscape_pos_mask = 0u;

    std::atomic<bool> enabled{ true };
    std::atomic<float> volume{ 0.5f };
    std::atomic<float> cat_ambience{ 1.0f };
    std::atomic<float> cat_music{ 0.8f };
    std::atomic<float> cat_sfx{ 1.0f };
    std::atomic<float> cat_dialogue{ 1.0f };
    std::atomic<AudioOutputMode> output_mode{ AudioOutputMode::Headphones };
    std::atomic<AcousticsQuality> acoustics_quality{ AcousticsQuality::High };
    std::atomic<bool> paused_mute{ false };
    std::atomic<bool> external_mute{ false };
    float smoothed_master = 0.5f;

    float category_gain(sim::AudioCategory cat) const noexcept {
        switch (cat) {
        case sim::AudioCategory::Ambience:
            return cat_ambience.load(std::memory_order_relaxed);
        case sim::AudioCategory::Music:
            return cat_music.load(std::memory_order_relaxed);
        case sim::AudioCategory::NpcSfx:
            return cat_sfx.load(std::memory_order_relaxed);
        case sim::AudioCategory::Dialogue:
            return cat_dialogue.load(std::memory_order_relaxed);
        }
        return 1.0f;
    }

    struct RetiredAcoustics {
        std::unique_ptr<SteamAudioAcoustics> acoustics;
#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
        std::array<IPLBinauralEffect, k_max_binaural_slots> binaural_effects{};
        IPLAudioBuffer ipl_mono_buf{};
        IPLAudioBuffer ipl_stereo_buf{};
        bool ipl_buffers_allocated = false;
#endif
    };

    // Detaches Steam Audio DSP objects + acoustics under mutex without invoking phonon.dll while m_worker may be active.
    RetiredAcoustics detach_acoustics_locked() noexcept {
        RetiredAcoustics ret{};
        ret.acoustics = std::move(active_acoustics);
#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
        ret.binaural_effects = binaural_effects;
        binaural_effects.fill(nullptr);
        binaural_owner_ids.fill(0u);
        binaural_slot_count = 0u;
        ret.ipl_mono_buf = ipl_mono_buf;
        ret.ipl_stereo_buf = ipl_stereo_buf;
        ret.ipl_buffers_allocated = ipl_buffers_allocated;
        ipl_mono_buf = {};
        ipl_stereo_buf = {};
        ipl_buffers_allocated = false;
#endif
        return ret;
    }

    // Stops m_worker BEFORE releasing IPLBinauralEffect / IPLAudioBuffer / IPLContext (must run off-lock).
    void destroy_retired_acoustics(RetiredAcoustics& ret) noexcept {
        if (ret.acoustics) {
            ret.acoustics->stop_worker();
        }
#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
        if (steam_audio_api.is_loaded()) {
            for (auto& eff : ret.binaural_effects) {
                if (eff) {
                    steam_audio_api.binaural_effect_release(&eff);
                    eff = nullptr;
                }
            }
            if (ret.ipl_buffers_allocated && ret.acoustics && ret.acoustics->context()) {
                steam_audio_api.audio_buffer_free(ret.acoustics->context(), &ret.ipl_mono_buf);
                steam_audio_api.audio_buffer_free(ret.acoustics->context(), &ret.ipl_stereo_buf);
                ret.ipl_buffers_allocated = false;
            }
        }
#endif
        if (ret.acoustics) {
            ret.acoustics->shutdown();
            ret.acoustics.reset();
        }
    }

    void release_ipl_dsp_locked() noexcept {
#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
        if (steam_audio_api.is_loaded()) {
            for (uint32_t i = 0; i < k_max_binaural_slots; ++i) {
                if (binaural_effects[i]) {
                    steam_audio_api.binaural_effect_release(&binaural_effects[i]);
                    binaural_effects[i] = nullptr;
                }
                binaural_owner_ids[i] = 0u;
            }
            binaural_slot_count = 0u;
            if (ipl_buffers_allocated && active_acoustics && active_acoustics->context()) {
                steam_audio_api.audio_buffer_free(active_acoustics->context(), &ipl_mono_buf);
                steam_audio_api.audio_buffer_free(active_acoustics->context(), &ipl_stereo_buf);
                ipl_buffers_allocated = false;
            }
        }
#endif
    }

    void init_ipl_dsp_locked() noexcept {
        release_ipl_dsp_locked();
#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
        if (!steam_audio_api.is_loaded() || !active_acoustics || !active_acoustics->is_initialized() ||
            !active_acoustics->context() || !active_acoustics->hrtf()) {
            return;
        }
        IPLAudioSettings as{};
        as.samplingRate = static_cast<IPLint32>(cfg.sample_rate);
        as.frameSize = static_cast<IPLint32>(k_ipl_frame_size);
        if (steam_audio_api.audio_buffer_allocate(active_acoustics->context(), 1, static_cast<IPLint32>(k_ipl_frame_size),
                                                  &ipl_mono_buf) != IPL_STATUS_SUCCESS) {
            return;
        }
        if (steam_audio_api.audio_buffer_allocate(active_acoustics->context(), 2, static_cast<IPLint32>(k_ipl_frame_size),
                                                  &ipl_stereo_buf) != IPL_STATUS_SUCCESS) {
            steam_audio_api.audio_buffer_free(active_acoustics->context(), &ipl_mono_buf);
            return;
        }
        ipl_buffers_allocated = true;

        IPLBinauralEffectSettings bs{};
        bs.hrtf = active_acoustics->hrtf();
        binaural_slot_count = 0u;
        for (uint32_t i = 0; i < k_max_binaural_slots; ++i) {
            IPLBinauralEffect eff = nullptr;
            if (steam_audio_api.binaural_effect_create(active_acoustics->context(), &as, &bs, &eff) ==
                    IPL_STATUS_SUCCESS &&
                eff) {
                binaural_effects[binaural_slot_count] = eff;
                binaural_owner_ids[binaural_slot_count] = 0u;
                ++binaural_slot_count;
            } else {
                break;
            }
        }
        if (binaural_slot_count == 0u) {
            release_ipl_dsp_locked();
        }
#endif
    }

#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
    IPLBinauralEffect acquire_binaural_slot_locked(uint64_t voice_id) noexcept {
        if (binaural_slot_count == 0u || voice_id == 0u) return nullptr;
        // 1. Reuse existing slot already dedicated to this voice_id
        for (uint32_t i = 0; i < binaural_slot_count; ++i) {
            if (binaural_owner_ids[i] == voice_id) {
                return binaural_effects[i];
            }
        }
        // 2. Claim an unused slot (owner == 0 or owner no longer in active voices)
        for (uint32_t i = 0; i < binaural_slot_count; ++i) {
            bool in_use = false;
            if (binaural_owner_ids[i] != 0u) {
                for (const auto& av : voices) {
                    if (!av.finished && av.voice_id == binaural_owner_ids[i]) {
                        in_use = true;
                        break;
                    }
                }
            }
            if (!in_use) {
                binaural_owner_ids[i] = voice_id;
                return binaural_effects[i];
            }
        }
        return nullptr;
    }
#endif

    uint32_t rng_state = 0x12345678u;

    static void device_data_callback(ma_device* p_device, void* p_output, const void* /*p_input*/,
                                     ma_uint32 frame_count) {
        auto* self = static_cast<Impl*>(p_device->pUserData);
        auto* out = static_cast<float*>(p_output);
        if (!self || !out || frame_count == 0u) return;

        std::unique_lock lock(self->mutex, std::try_to_lock);
        if (!lock.owns_lock()) {
            std::memset(out, 0, static_cast<size_t>(frame_count) * 2u * sizeof(float));
            return;
        }
        self->mix_frames_locked(out, frame_count, p_device->sampleRate);
    }

    void retire_stream_locked(std::unique_ptr<StreamState>& st) noexcept {
        if (!st) return;
        if (retired_streams.size() < retired_streams.capacity()) {
            retired_streams.push_back(std::move(st));
        }
        // If capacity were somehow exhausted without sync_snapshot draining, leaving it attached until
        // the next control-thread drain avoids freeing inside the callback.
    }

    void drain_retired_streams(std::vector<std::unique_ptr<StreamState>>& local_trash) {
        // Destroyed outside m_impl->mutex so ma_decoder_uninit never holds the audio lock.
        local_trash.clear();
    }

    void evict_lru_unpinned_locked() {
        while (cache_bytes > cfg.lru_budget_bytes) {
            auto victim = asset_cache.end();
            uint64_t oldest_gen = UINT64_MAX;
            for (auto it = asset_cache.begin(); it != asset_cache.end(); ++it) {
                if (!it->second->pinned && it->second->last_use_gen < oldest_gen) {
                    oldest_gen = it->second->last_use_gen;
                    victim = it;
                }
            }
            if (victim == asset_cache.end()) {
                break;
            }
            cache_bytes = (cache_bytes >= victim->second->memory_bytes) ? (cache_bytes - victim->second->memory_bytes)
                                                                        : 0u;
            asset_cache.erase(victim);
        }
    }

    void unload_map_locked(std::vector<std::unique_ptr<StreamState>>& out_trash) {
        for (auto& v : voices) {
            if (v.stream) out_trash.push_back(std::move(v.stream));
        }
        for (auto& rs : retired_streams) {
            if (rs) out_trash.push_back(std::move(rs));
        }
        retired_streams.clear();
        voices.clear();
        random_schedulers.clear();
        ambient_meta.clear();
        soundscape_meta.clear();
        active_soundscape_entity = -1;
        soundscape_pos_mask = 0u;
        last_event_seq = 0u;
        last_acoustic_sources = 0u;
        cached_acoustic_output = {};
        reverb_buf_l.fill(0.0f);
        reverb_buf_r.fill(0.0f);
        reverb_write_idx = 0u;
        mix_fifo.fill(0.0f);
        mix_fifo_read = 0u;
        mix_fifo_avail = 0u;
        missing_assets = 0u;
        missing_keys.clear();
        for (auto& [k, a] : asset_cache) {
            a->pinned = false;
        }
        evict_lru_unpinned_locked();
    }

    void push_voice_locked(ActiveVoice&& v) {
        if (voices.size() >= k_max_voices) {
            size_t victim_idx = voices.size();
            float victim_score = 1e30f;
            for (size_t i = 0; i < voices.size(); ++i) {
                const auto& cand = voices[i];
                const bool is_oneshot =
                    (cand.owner == VoiceOwner::SoundscapeRandom) || (!cand.looping && cand.stop_on_zero);
                if (!is_oneshot) continue;
                float gl = 0.0f;
                float gr = 0.0f;
                compute_voice_gains(cand, listener, gl, gr);
                const float score = (gl + gr) * cand.current_fade;
                if (score < victim_score) {
                    victim_score = score;
                    victim_idx = i;
                }
            }
            if (victim_idx == voices.size()) {
                for (size_t i = 0; i < voices.size(); ++i) {
                    float gl = 0.0f;
                    float gr = 0.0f;
                    compute_voice_gains(voices[i], listener, gl, gr);
                    const float score = (gl + gr) * voices[i].current_fade;
                    if (score < victim_score) {
                        victim_score = score;
                        victim_idx = i;
                    }
                }
            }
            if (victim_idx < voices.size()) {
                retire_stream_locked(voices[victim_idx].stream);
                voices[victim_idx] = std::move(v);
                return;
            }
        }
        if (voices.size() < voices.capacity()) {
            voices.push_back(std::move(v));
        }
    }

    void activate_soundscape_recursive_locked(std::string_view sc_name_lower, float vol_scale, uint32_t depth) {
        if (depth >= k_max_soundscape_depth || vol_scale <= 0.001f || !soundscapes) return;
        auto it = soundscapes->find(sc_name_lower);
        if (it == soundscapes->end()) return;
        const auto& def = it->second;

        for (const auto& rule : def.looping) {
            auto asset_it = asset_cache.find(rule.wave);
            if (asset_it == asset_cache.end() || !asset_it->second) continue;
            const auto& asset = asset_it->second;

            ActiveVoice v{};
            v.voice_id = next_voice_id++;
            v.owner = VoiceOwner::SoundscapeLoop;
            v.category = classify_sound_category(rule.wave, true, true);
            v.soundscape_gen = soundscape_gen;
            v.asset = asset;
            v.looping = true;
            if (asset->is_stream) {
                v.stream = create_stream_state(*asset);
                if (!v.stream) continue;
            } else if (asset->total_frames > 0u) {
                uint64_t ls = 0u;
                uint64_t le = 0u;
                compute_effective_loop(*asset, ls, le);
                if (le > ls) {
                    v.frame_cursor =
                        static_cast<double>(ls) + static_cast<double>(rand_unit(rng_state)) * static_cast<double>(le - ls);
                } else {
                    v.frame_cursor = 0.0;
                }
            }
            v.current_fade = 0.0f;
            v.target_fade = 1.0f;
            v.fade_rate = 1.0f / k_soundscape_crossfade_secs;
            v.base_volume = vol_scale * rand_range(rng_state, rule.volume_min, rule.volume_max);
            v.pitch = rand_range(rng_state, rule.pitch_min, rule.pitch_max);
            v.soundlevel_db = rule.soundlevel_db;
            v.position_index = rule.position_index;
            if (rule.origin.has_value()) {
                v.pos = *rule.origin;
                v.is_global = (rule.soundlevel_db <= 0.0f);
            } else if (rule.position_index >= 0 && rule.position_index < 8 &&
                       (soundscape_pos_mask & static_cast<uint8_t>(1u << rule.position_index)) != 0u) {
                v.pos = soundscape_positions[static_cast<size_t>(rule.position_index)];
                v.is_global = (rule.soundlevel_db <= 0.0f);
            } else {
                v.is_global = true;
            }
            push_voice_locked(std::move(v));
        }

        for (const auto& rule : def.random) {
            RandomRuleScheduler sched{};
            sched.time_min = rule.time_min;
            sched.time_max = rule.time_max;
            sched.next_trigger_secs = rand_range(rng_state, rule.time_min, rule.time_max);
            sched.volume_min = rule.volume_min;
            sched.volume_max = rule.volume_max;
            sched.pitch_min = rule.pitch_min;
            sched.pitch_max = rule.pitch_max;
            sched.soundlevel_db = rule.soundlevel_db;
            sched.position_index = rule.position_index;
            sched.sub_volume = vol_scale;
            for (const auto& w : rule.waves) {
                if (auto ait = asset_cache.find(w); ait != asset_cache.end() && ait->second && !ait->second->is_stream) {
                    sched.assets.push_back(ait->second);
                }
            }
            if (!sched.assets.empty()) {
                random_schedulers.push_back(std::move(sched));
            }
        }

        for (const auto& sub : def.sub_soundscapes) {
            activate_soundscape_recursive_locked(util::to_lower_ascii(sub.name), vol_scale * sub.volume, depth + 1u);
        }
    }

    void mix_frames_locked(float* out, uint32_t frame_count, uint32_t sample_rate) {
        if (!out || frame_count == 0u || sample_rate == 0u) return;
        const AcousticsQuality cur_acoustics_q = acoustics_quality.load(std::memory_order_relaxed);
        const bool use_steam_audio = (cur_acoustics_q != AcousticsQuality::Off) && steam_audio_api.is_loaded() &&
                                     active_acoustics && active_acoustics->is_initialized();
        if (!use_steam_audio) {
            mix_fifo_read = 0u;
            mix_fifo_avail = 0u;
            mix_fixed_block_locked(out, frame_count, sample_rate);
            return;
        }
        if (mix_fifo_sr != sample_rate) {
            mix_fifo_read = 0u;
            mix_fifo_avail = 0u;
            mix_fifo_sr = sample_rate;
        }

        uint32_t written = 0u;
        while (written < frame_count) {
            if (mix_fifo_avail > 0u) {
                const uint32_t n = std::min(frame_count - written, mix_fifo_avail);
                std::memcpy(out + static_cast<size_t>(written) * 2u, mix_fifo.data() + static_cast<size_t>(mix_fifo_read) * 2u,
                            static_cast<size_t>(n) * 2u * sizeof(float));
                written += n;
                mix_fifo_read += n;
                mix_fifo_avail -= n;
                continue;
            }
            // Always mix exact k_ipl_frame_size (512) blocks so Steam Audio HRTF never sees partial zero-padded frames
            mix_fixed_block_locked(mix_fifo.data(), k_ipl_frame_size, sample_rate);
            mix_fifo_read = 0u;
            mix_fifo_avail = k_ipl_frame_size;
        }
    }

    void mix_fixed_block_locked(float* out, uint32_t frame_count, uint32_t sample_rate) {
        if (!out || frame_count == 0u || sample_rate == 0u) return;
        std::memset(out, 0, static_cast<size_t>(frame_count) * 2u * sizeof(float));

        const float inv_sr = 1.0f / static_cast<float>(sample_rate);
        const float dt_block = static_cast<float>(frame_count) * inv_sr;

        // 1. Advance playrandom schedulers (zero heap allocs: voices is pre-reserved to k_max_voices)
        for (auto& sched : random_schedulers) {
            sched.next_trigger_secs -= dt_block;
            if (sched.next_trigger_secs <= 0.0f) {
                sched.next_trigger_secs = rand_range(rng_state, sched.time_min, sched.time_max);
                if (!sched.assets.empty()) {
                    const size_t idx = xorshift32(rng_state) % sched.assets.size();
                    const auto& asset = sched.assets[idx];
                    if (asset && !asset->is_stream && asset->total_frames > 0u) {
                        ActiveVoice v{};
                        v.voice_id = next_voice_id++;
                        v.owner = VoiceOwner::SoundscapeRandom;
                        v.category = classify_sound_category(asset->key, true, true);
                        v.soundscape_gen = soundscape_gen;
                        v.asset = asset;
                        v.looping = false;
                        v.current_fade = 1.0f;
                        v.target_fade = 1.0f;
                        v.base_volume = sched.sub_volume * rand_range(rng_state, sched.volume_min, sched.volume_max);
                        v.pitch = rand_range(rng_state, sched.pitch_min, sched.pitch_max);
                        v.soundlevel_db = sched.soundlevel_db;
                        v.position_index = sched.position_index;
                        if (sched.position_index >= 0 && sched.position_index < 8 &&
                            (soundscape_pos_mask & static_cast<uint8_t>(1u << sched.position_index)) != 0u) {
                            v.pos = soundscape_positions[static_cast<size_t>(sched.position_index)];
                            v.is_global = (sched.soundlevel_db <= 0.0f);
                        } else {
                            v.is_global = true;
                        }
                        push_voice_locked(std::move(v));
                    }
                }
            }
        }

        // 2. Mix active voices in k_ipl_frame_size chunks (zero heap allocations, spatial-only wet bus + HRTF)
        const AcousticsQuality cur_acoustics_q = acoustics_quality.load(std::memory_order_relaxed);
        const bool use_steam_audio = (cur_acoustics_q != AcousticsQuality::Off) && steam_audio_api.is_loaded() &&
                                     active_acoustics && active_acoustics->is_initialized();
        if (use_steam_audio) {
            (void)active_acoustics->try_read_sim_output(cached_acoustic_output);
        }

        const AudioOutputMode cur_output_mode = output_mode.load(std::memory_order_relaxed);
        const float occ_smooth_alpha = std::clamp(dt_block * 12.0f, 0.05f, 1.0f);
        glm::vec3 listener_up = glm::cross(listener.right, listener.forward);
        if (glm::length(listener_up) < 1e-4f) {
            listener_up = glm::vec3(0.0f, 0.0f, 1.0f);
        } else {
            listener_up = glm::normalize(listener_up);
        }

        for (uint32_t block_off = 0u; block_off < frame_count; block_off += k_ipl_frame_size) {
            const uint32_t chunk_frames = std::min(k_ipl_frame_size, frame_count - block_off);
            float* chunk_out = out + block_off * 2u;
            if (use_steam_audio) {
                std::memset(spatial_wet_bus.data(), 0, static_cast<size_t>(chunk_frames) * 2u * sizeof(float));
            }

            for (auto& v : voices) {
                if (v.finished || !v.asset) {
                    v.finished = true;
                    continue;
                }

                const float cat_gain = category_gain(v.category);
                float gain_l = 0.0f;
                float gain_r = 0.0f;
                compute_voice_gains(v, listener, gain_l, gain_r);
                gain_l *= cat_gain;
                gain_r *= cat_gain;

                float acoustic_scale = 1.0f;
                if (use_steam_audio && !v.is_global) {
                    float target_occ = 1.0f;
                    float air_avg = 1.0f;
                    for (uint32_t ai = 0; ai < cached_acoustic_output.voice_count; ++ai) {
                        if (cached_acoustic_output.voices[ai].voice_id == v.voice_id) {
                            const auto& ao = cached_acoustic_output.voices[ai];
                            const float trans_avg =
                                (ao.transmission[0] + ao.transmission[1] + ao.transmission[2]) * (1.0f / 3.0f);
                            target_occ = std::clamp(ao.occlusion + (1.0f - ao.occlusion) * trans_avg, 0.0f, 1.0f);
                            air_avg =
                                (ao.air_absorption[0] + ao.air_absorption[1] + ao.air_absorption[2]) * (1.0f / 3.0f);
                            if (ao.has_path) {
                                const float path_avg = (ao.path_eq[0] + ao.path_eq[1] + ao.path_eq[2]) * (1.0f / 3.0f);
                                target_occ = std::max(target_occ, std::clamp(path_avg * 0.7f, 0.0f, 1.0f));
                            }
                            break;
                        }
                    }
                    if (block_off == 0u) {
                        v.smoothed_occlusion += (target_occ - v.smoothed_occlusion) * occ_smooth_alpha;
                    }
                    acoustic_scale = std::clamp(v.smoothed_occlusion * air_avg, 0.0f, 1.0f);
                    gain_l *= acoustic_scale;
                    gain_r *= acoustic_scale;
                }

#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
                IPLBinauralEffect voice_binaural = nullptr;
                if (use_steam_audio && !v.is_global && cur_output_mode == AudioOutputMode::Headphones &&
                    binaural_slot_count > 0u && ipl_buffers_allocated && chunk_frames == k_ipl_frame_size) {
                    voice_binaural = acquire_binaural_slot_locked(v.voice_id);
                }
                const bool use_hrtf_this_voice = (voice_binaural != nullptr);
                const float mono_gain = std::hypot(gain_l, gain_r);
                if (use_hrtf_this_voice) {
                    std::memset(ipl_mono_buf.data[0], 0, k_ipl_frame_size * sizeof(float));
                }
#else
                const bool use_hrtf_this_voice = false;
                const float mono_gain = 0.0f;
#endif

                const float fade_step = (v.fade_rate > 0.0f) ? (v.fade_rate * inv_sr) : 0.0f;
                auto step_fade = [&]() noexcept -> float {
                    if (v.fade_rate <= 0.0f) {
                        v.current_fade = v.target_fade;
                    } else if (v.current_fade < v.target_fade) {
                        v.current_fade = std::min(v.target_fade, v.current_fade + fade_step);
                    } else if (v.current_fade > v.target_fade) {
                        v.current_fade = std::max(v.target_fade, v.current_fade - fade_step);
                    }
                    if (v.stop_on_zero && v.current_fade <= 0.0f) {
                        v.finished = true;
                    }
                    return v.current_fade;
                };

                const float safe_pitch = std::isfinite(v.pitch) ? std::clamp(v.pitch, 1.0f, 255.0f) : 100.0f;
                const auto& asset = *v.asset;
                uint64_t loop_start = 0u;
                uint64_t loop_end = 0u;
                compute_effective_loop(asset, loop_start, loop_end);

                const double cursor_step = (static_cast<double>(asset.sample_rate) / static_cast<double>(sample_rate)) *
                                           (static_cast<double>(safe_pitch) / 100.0);

                auto emit_sample = [&](uint32_t f, float s_l, float s_r, float fade) noexcept {
#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
                    if (use_hrtf_this_voice) {
                        ipl_mono_buf.data[0][f] = 0.5f * (s_l + s_r) * mono_gain * fade;
                        return;
                    }
#endif
                    const float out_l = s_l * gain_l * fade;
                    const float out_r = s_r * gain_r * fade;
                    chunk_out[f * 2u] += out_l;
                    chunk_out[f * 2u + 1u] += out_r;
                    if (use_steam_audio && !v.is_global) {
                        spatial_wet_bus[f * 2u] += out_l;
                        spatial_wet_bus[f * 2u + 1u] += out_r;
                    }
                };

                if (!asset.is_stream) {
                    if (asset.total_frames == 0u || asset.pcm16.empty()) {
                        v.finished = true;
                        continue;
                    }

                    const double loop_len = (loop_end > loop_start) ? static_cast<double>(loop_end - loop_start) : 0.0;
                    const uint32_t ch = asset.channels;
                    constexpr float k_inv_i16 = 1.0f / 32768.0f;

                    for (uint32_t f = 0; f < chunk_frames; ++f) {
                        const float fade = step_fade();
                        if (v.finished) break;

                        if (v.looping) {
                            if (loop_len <= 0.0) {
                                v.finished = true;
                                break;
                            }
                            if (v.frame_cursor >= static_cast<double>(loop_end)) {
                                v.frame_cursor = static_cast<double>(loop_start) +
                                                 std::fmod(v.frame_cursor - static_cast<double>(loop_start), loop_len);
                            }
                            if (v.frame_cursor < 0.0) v.frame_cursor = 0.0;
                        } else if (v.frame_cursor >= static_cast<double>(asset.total_frames)) {
                            v.finished = true;
                            break;
                        }

                        const uint64_t idx0 = static_cast<uint64_t>(v.frame_cursor);
                        if (idx0 >= asset.total_frames) {
                            v.finished = true;
                            break;
                        }
                        uint64_t idx1 = idx0 + 1u;
                        if (v.looping && idx1 >= loop_end) {
                            idx1 = loop_start;
                        } else if (idx1 >= asset.total_frames) {
                            idx1 = asset.total_frames - 1u;
                        }
                        const float frac = static_cast<float>(v.frame_cursor - static_cast<double>(idx0));

                        float s_l = 0.0f;
                        float s_r = 0.0f;
                        if (ch == 1u) {
                            const float a = static_cast<float>(asset.pcm16[idx0]) * k_inv_i16;
                            const float b = static_cast<float>(asset.pcm16[idx1]) * k_inv_i16;
                            s_l = a + (b - a) * frac;
                            s_r = s_l;
                        } else {
                            const float a0 = static_cast<float>(asset.pcm16[idx0 * ch]) * k_inv_i16;
                            const float b0 = static_cast<float>(asset.pcm16[idx1 * ch]) * k_inv_i16;
                            const float a1 = static_cast<float>(asset.pcm16[idx0 * ch + 1u]) * k_inv_i16;
                            const float b1 = static_cast<float>(asset.pcm16[idx1 * ch + 1u]) * k_inv_i16;
                            s_l = a0 + (b0 - a0) * frac;
                            s_r = a1 + (b1 - a1) * frac;
                        }

                        emit_sample(f, s_l, s_r, fade);
                        v.frame_cursor += cursor_step;
                    }
                } else {
                    if (!v.stream || !v.stream->decoder_initialized) {
                        v.finished = true;
                        continue;
                    }
                    auto& st = *v.stream;
                    const double loop_len = (loop_end > loop_start) ? static_cast<double>(loop_end - loop_start) : 0.0;

                    for (uint32_t f = 0; f < chunk_frames; ++f) {
                        const float fade = step_fade();
                        if (v.finished) break;

                        if (v.looping && loop_end > 0u && loop_len > 0.0 &&
                            st.src_cursor >= static_cast<double>(loop_end)) {
                            st.src_cursor = static_cast<double>(loop_start) +
                                            std::fmod(st.src_cursor - static_cast<double>(loop_start), loop_len);
                        }

                        const uint64_t idx0 = static_cast<uint64_t>(std::max(0.0, st.src_cursor));
                        if (!ensure_stream_frames_available(st, v.looping, loop_start, loop_end, idx0)) {
                            v.finished = true;
                            break;
                        }

                        const uint64_t eff_idx0 = static_cast<uint64_t>(std::max(0.0, st.src_cursor));
                        if (eff_idx0 < st.buf_start_src_frame || eff_idx0 >= st.buf_start_src_frame + st.buf_frames) {
                            v.finished = true;
                            break;
                        }
                        const uint32_t local0 = static_cast<uint32_t>(eff_idx0 - st.buf_start_src_frame);
                        const uint32_t local1 = (local0 + 1u < st.buf_frames) ? (local0 + 1u) : local0;
                        const float frac = static_cast<float>(st.src_cursor - static_cast<double>(eff_idx0));

                        const float s_l = st.buf[local0 * 2u] + (st.buf[local1 * 2u] - st.buf[local0 * 2u]) * frac;
                        const float s_r =
                            st.buf[local0 * 2u + 1u] + (st.buf[local1 * 2u + 1u] - st.buf[local0 * 2u + 1u]) * frac;

                        emit_sample(f, s_l, s_r, fade);
                        st.src_cursor += cursor_step;
                    }
                }

#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
                if (use_hrtf_this_voice) {
                    const glm::vec3 d = v.pos - listener.origin;
                    const float len = glm::length(d);
                    const glm::vec3 wdir = (len > 1e-3f) ? (d / len) : listener.forward;
                    IPLBinauralEffectParams bp{};
                    bp.direction = IPLVector3{ glm::dot(wdir, listener.right), glm::dot(wdir, listener_up),
                                               -glm::dot(wdir, listener.forward) };
                    bp.interpolation = IPL_HRTFINTERPOLATION_NEAREST;
                    bp.spatialBlend = 1.0f;
                    bp.hrtf = active_acoustics->hrtf();
                    bp.peakDelays = nullptr;
                    steam_audio_api.binaural_effect_apply(voice_binaural, &bp, &ipl_mono_buf, &ipl_stereo_buf);
                    for (uint32_t f = 0; f < chunk_frames; ++f) {
                        const float bl = ipl_stereo_buf.data[0][f];
                        const float br = ipl_stereo_buf.data[1][f];
                        chunk_out[f * 2u] += bl;
                        chunk_out[f * 2u + 1u] += br;
                        spatial_wet_bus[f * 2u] += bl;
                        spatial_wet_bus[f * 2u + 1u] += br;
                    }
                }
#endif
            }

            // 2b. Apply zero-alloc wet room reverb ONLY to spatial_wet_bus (global music & ambience stay 100% dry)
            if (use_steam_audio && cached_acoustic_output.has_reverb) {
                const float avg_rt60 = (cached_acoustic_output.reverb_times[0] + cached_acoustic_output.reverb_times[1] +
                                        cached_acoustic_output.reverb_times[2]) *
                                       (1.0f / 3.0f);
                const float feedback = std::clamp(0.15f + avg_rt60 * 0.22f, 0.15f, 0.65f);
                const float wet_mix = std::clamp(0.06f + avg_rt60 * 0.05f, 0.04f, 0.18f);
                constexpr uint32_t k_tap_l = 1657u;
                constexpr uint32_t k_tap_r = 2111u;
                for (uint32_t f = 0; f < chunk_frames; ++f) {
                    const uint32_t rl_idx = (reverb_write_idx + k_reverb_buf_len - k_tap_l) % k_reverb_buf_len;
                    const uint32_t rr_idx = (reverb_write_idx + k_reverb_buf_len - k_tap_r) % k_reverb_buf_len;
                    const float dl = reverb_buf_l[rl_idx];
                    const float dr = reverb_buf_r[rr_idx];
                    const float in_l = spatial_wet_bus[f * 2u];
                    const float in_r = spatial_wet_bus[f * 2u + 1u];
                    reverb_buf_l[reverb_write_idx] = in_l + dr * feedback;
                    reverb_buf_r[reverb_write_idx] = in_r + dl * feedback;
                    reverb_write_idx = (reverb_write_idx + 1u) % k_reverb_buf_len;
                    chunk_out[f * 2u] += dl * wet_mix;
                    chunk_out[f * 2u + 1u] += dr * wet_mix;
                }
            }
        }

        // Retire finished voices' StreamStates without freeing/uniniting on the audio callback thread
        size_t write_idx = 0u;
        for (size_t i = 0; i < voices.size(); ++i) {
            if (voices[i].finished) {
                retire_stream_locked(voices[i].stream);
            } else {
                if (write_idx != i) {
                    voices[write_idx] = std::move(voices[i]);
                }
                ++write_idx;
            }
        }
        voices.resize(write_idx);

        // 3. Apply click-free master gain & mute ramp (~50 ms) with finite-sample sanitization
        const bool active_audio = enabled.load(std::memory_order_acquire) &&
                                  !paused_mute.load(std::memory_order_acquire) &&
                                  !external_mute.load(std::memory_order_acquire);
        const float raw_vol = volume.load(std::memory_order_acquire);
        const float target_master =
            (active_audio && std::isfinite(raw_vol)) ? std::clamp(raw_vol, 0.0f, 1.0f) : 0.0f;
        const float master_step = (1.0f / k_master_ramp_secs) * inv_sr;

        for (uint32_t f = 0; f < frame_count; ++f) {
            if (smoothed_master < target_master) {
                smoothed_master = std::min(target_master, smoothed_master + master_step);
            } else if (smoothed_master > target_master) {
                smoothed_master = std::max(target_master, smoothed_master - master_step);
            }
            const uint32_t idx = f * 2u;
            const float sl = out[idx] * smoothed_master;
            const float sr = out[idx + 1u] * smoothed_master;
            out[idx] = std::isfinite(sl) ? std::clamp(sl, -1.0f, 1.0f) : 0.0f;
            out[idx + 1u] = std::isfinite(sr) ? std::clamp(sr, -1.0f, 1.0f) : 0.0f;
        }
    }
};

AudioEngine::AudioEngine() : m_impl(std::make_unique<Impl>()) {}
AudioEngine::~AudioEngine() {
    shutdown();
}

VoidResult AudioEngine::init(const AudioConfig& cfg) {
    shutdown();

    {
        std::lock_guard lock(m_impl->mutex);
        m_impl->cfg = cfg;
        m_impl->voices.reserve(k_max_voices);
        m_impl->retired_streams.reserve(k_max_voices * 2u);
        m_impl->enabled.store(cfg.enabled, std::memory_order_release);
        m_impl->volume.store(std::clamp(cfg.volume, 0.0f, 1.0f), std::memory_order_release);
        m_impl->cat_ambience.store(std::clamp(cfg.ambience_volume, 0.0f, 1.0f), std::memory_order_release);
        m_impl->cat_music.store(std::clamp(cfg.music_volume, 0.0f, 1.0f), std::memory_order_release);
        m_impl->cat_sfx.store(std::clamp(cfg.sfx_volume, 0.0f, 1.0f), std::memory_order_release);
        m_impl->cat_dialogue.store(std::clamp(cfg.dialogue_volume, 0.0f, 1.0f), std::memory_order_release);
        m_impl->output_mode.store(cfg.output_mode, std::memory_order_release);
        m_impl->acoustics_quality.store(cfg.acoustics_quality, std::memory_order_release);
        m_impl->smoothed_master = cfg.enabled ? std::clamp(cfg.volume, 0.0f, 1.0f) : 0.0f;
        m_impl->prep_cancel.store(false, std::memory_order_release);
        m_impl->initialized = true;
    }

    if (cfg.acoustics_quality != AcousticsQuality::Off) {
        if (auto sa_res = m_impl->steam_audio_api.load(); !sa_res) {
            log::warn("Steam Audio unavailable ({}); using dry stereo mixer fallback", sa_res.error().message);
        } else {
            log::info("Steam Audio (phonon.dll) loaded dynamically");
        }
    }

    if (cfg.open_device) {
        ma_device_config dcfg = ma_device_config_init(ma_device_type_playback);
        dcfg.playback.format = ma_format_f32;
        dcfg.playback.channels = 2u;
        dcfg.sampleRate = cfg.sample_rate;
        dcfg.periodSizeInFrames = Impl::k_ipl_frame_size;
        dcfg.dataCallback = &Impl::device_data_callback;
        dcfg.pUserData = m_impl.get();

        if (ma_device_init(nullptr, &dcfg, &m_impl->device) == MA_SUCCESS) {
            if (ma_device_start(&m_impl->device) == MA_SUCCESS) {
                m_impl->device_open = true;
                log::info("AudioEngine initialized ({} Hz stereo float32)", m_impl->device.sampleRate);
            } else {
                ma_device_uninit(&m_impl->device);
                log::warn("AudioEngine: failed to start playback device; continuing in silent mode");
            }
        } else {
            log::warn("AudioEngine: no audio playback device available; continuing in silent mode");
        }
    }

    return {};
}

void AudioEngine::shutdown() {
    if (!m_impl) return;
    m_impl->prep_cancel.store(true, std::memory_order_release);
    if (m_impl->device_open) {
        ma_device_uninit(&m_impl->device);
        m_impl->device_open = false;
    }
    std::vector<std::unique_ptr<StreamState>> trash;
    Impl::RetiredAcoustics retired{};
    {
        std::lock_guard lock(m_impl->mutex);
        retired = m_impl->detach_acoustics_locked();
        m_impl->unload_map_locked(trash);
        m_impl->asset_cache.clear();
        m_impl->missing_keys.clear();
        m_impl->cache_bytes = 0u;
        m_impl->missing_assets = 0u;
        m_impl->active_soundscape_entity = -1;
        m_impl->initialized = false;
    }
    m_impl->destroy_retired_acoustics(retired);
    m_impl->steam_audio_api.unload();
    m_impl->drain_retired_streams(trash);
}

void AudioEngine::cancel_pending_map_prep() noexcept {
    if (m_impl) {
        m_impl->prep_cancel.store(true, std::memory_order_release);
    }
}

void AudioEngine::set_game_mount_key(std::string_view key) {
    std::lock_guard lock(m_impl->mutex);
    if (m_impl->game_mount_key != key) {
        m_impl->game_mount_key = std::string(key);
        m_impl->scripts_loaded = false;
        m_impl->soundscripts = std::make_shared<formats::SoundScriptTable>();
        m_impl->soundscapes = std::make_shared<formats::SoundscapeTable>();
        m_impl->asset_cache.clear();
        m_impl->cache_bytes = 0u;
        m_impl->missing_keys.clear();
    }
}

Result<PreparedMapAudioPtr> AudioEngine::prepare_map_audio(const vfs::FileSystem& vfs,
                                                           const formats::EntityList& entities,
                                                           std::string_view game_mount_key,
                                                           const formats::BspFile* bsp, std::string_view map_stem,
                                                           std::filesystem::path cache_dir,
                                                           std::span<const std::string> extra_sound_keys,
                                                           std::atomic<bool>* cancel_flag) {
    std::atomic<bool>& eff_cancel = cancel_flag ? *cancel_flag : m_impl->prep_cancel;
    if (!cancel_flag) {
        m_impl->prep_cancel.store(false, std::memory_order_release);
    }

    // 1. Briefly snapshot existing scripts & cache pointers under lock, then release lock for ALL I/O & decoding.
    std::string target_mount_key;
    bool need_scripts = true;
    size_t pcm_threshold = 2u * 1024u * 1024u;
    uint32_t sr = 48000u;
    std::filesystem::path eff_cache_dir = std::move(cache_dir);
    std::shared_ptr<formats::SoundScriptTable> ss_table;
    std::shared_ptr<formats::SoundscapeTable> sc_table;
    std::shared_ptr<formats::SurfacePropertyTable> surf_table;
    AssetCacheMap existing_assets;

    {
        std::lock_guard lock(m_impl->mutex);
        pcm_threshold = m_impl->cfg.pcm_decode_threshold_bytes;
        sr = m_impl->cfg.sample_rate;
        if (eff_cache_dir.empty()) eff_cache_dir = m_impl->cfg.cache_dir;
        target_mount_key = game_mount_key.empty() ? m_impl->game_mount_key : std::string(game_mount_key);
        const bool same_mount = (target_mount_key == m_impl->game_mount_key);
        if (same_mount) {
            existing_assets = m_impl->asset_cache;
            if (m_impl->scripts_loaded) {
                need_scripts = false;
                ss_table = m_impl->soundscripts;
                sc_table = m_impl->soundscapes;
                surf_table = m_impl->surface_props;
            }
        }
    }

    PreparedMapAudioPtr out(new PreparedMapAudio{});
    out->game_mount_key = target_mount_key;

    // 2. Load soundscripts, soundscapes & surfaceproperties off-lock if needed
    if (need_scripts) {
        ss_table = std::make_shared<formats::SoundScriptTable>();
        sc_table = std::make_shared<formats::SoundscapeTable>();
        surf_table = std::make_shared<formats::SurfacePropertyTable>();
        bool any_ok = false;
        if (auto ss = formats::load_soundscripts_from_vfs(vfs)) {
            *ss_table = std::move(*ss);
            log::info("Audio: loaded {} soundscript entries", ss_table->size());
            any_ok = true;
        } else {
            log::warn("Audio: soundscripts manifest not loaded: {}", ss.error().message);
        }
        if (auto sc = formats::load_soundscapes_from_vfs(vfs)) {
            *sc_table = std::move(*sc);
            log::info("Audio: loaded {} soundscape definitions", sc_table->size());
            any_ok = true;
        } else {
            log::warn("Audio: soundscapes manifest not loaded: {}", sc.error().message);
        }
        if (auto sp = formats::load_surface_properties_from_vfs(vfs)) {
            *surf_table = std::move(*sp);
        }
        out->scripts_fresh = any_ok;
        out->soundscripts = ss_table;
        out->soundscapes = sc_table;
        out->surface_props = surf_table;
    }

    auto resolve_asset_off_lock = [&](std::string_view norm_path, bool count_missing = true) -> std::shared_ptr<AudioAsset> {
        if (norm_path.empty()) return nullptr;
        if (auto it = out->new_assets.find(norm_path); it != out->new_assets.end()) {
            out->pinned_keys.emplace(norm_path);
            return it->second;
        }
        if (auto it = existing_assets.find(norm_path); it != existing_assets.end()) {
            out->pinned_keys.emplace(norm_path);
            return it->second;
        }
        if (out->new_missing_keys.contains(norm_path)) {
            return nullptr;
        }
        if (!count_missing && !vfs.exists(norm_path)) {
            return nullptr;
        }
        auto asset = decode_asset_from_vfs(vfs, norm_path, pcm_threshold);
        if (!asset) {
            if (count_missing) {
                out->new_missing_keys.emplace(norm_path);
                ++out->missing_assets;
            }
            return nullptr;
        }
        out->pinned_keys.emplace(asset->key);
        out->new_assets.emplace(asset->key, asset);
        return asset;
    };

    // 3. Pre-decode ambient_generic waves off-lock
    const auto ambs = formats::extract_ambient_generics(entities);
    for (const auto& info : ambs) {
        AmbientEntityMeta meta{};
        meta.message = info.message;

        const std::string key_lower = util::to_lower_ascii(info.message);
        if (ss_table) {
            if (auto ss_it = ss_table->find(key_lower); ss_it != ss_table->end()) {
                const auto& entry = ss_it->second;
                meta.has_soundscript = true;
                meta.ss_vol_min = entry.volume_min;
                meta.ss_vol_max = entry.volume_max;
                meta.ss_pitch_min = entry.pitch_min;
                meta.ss_pitch_max = entry.pitch_max;
                meta.ss_soundlevel_db = entry.soundlevel_db;
                for (const auto& w : entry.waves) {
                    if (auto asset = resolve_asset_off_lock(w)) {
                        meta.assets.push_back(std::move(asset));
                    }
                }
            }
        }
        if (!meta.has_soundscript) {
            if (auto norm = formats::normalize_sound_path(info.message)) {
                if (auto asset = resolve_asset_off_lock(*norm)) {
                    meta.assets.push_back(std::move(asset));
                }
            }
        }
        out->ambient_meta.emplace(info.entity_index, std::move(meta));
    }

    // 4. Pre-decode env_soundscape waves recursively off-lock (max depth 8)
    auto predecode_sc = [&](auto&& self, std::string_view sc_lower, uint32_t depth) -> void {
        if (depth >= k_max_soundscape_depth || !sc_table) return;
        auto it = sc_table->find(sc_lower);
        if (it == sc_table->end()) return;
        const auto& def = it->second;
        for (const auto& rule : def.looping) {
            (void)resolve_asset_off_lock(rule.wave);
        }
        for (const auto& rule : def.random) {
            for (const auto& w : rule.waves) {
                (void)resolve_asset_off_lock(w);
            }
        }
        for (const auto& sub : def.sub_soundscapes) {
            self(self, util::to_lower_ascii(sub.name), depth + 1u);
        }
    };

    const auto scs = formats::extract_soundscapes(entities);
    StringSet seen_sc;
    for (const auto& info : scs) {
        std::string sc_lower = util::to_lower_ascii(info.soundscape_name);
        if (seen_sc.insert(sc_lower).second) {
            predecode_sc(predecode_sc, sc_lower, 0u);
        }
        out->soundscape_meta.emplace(info.entity_index, std::move(sc_lower));
    }

    // 5. Pre-decode common footstep, bird reaction, VCD dialogue & MDL event waves off-lock
    {
        auto predecode_key_or_wave = [&](std::string_view key) {
            if (key.empty()) return;
            const std::string lk = util::to_lower_ascii(key);
            if (ss_table) {
                if (auto it = ss_table->find(lk); it != ss_table->end()) {
                    for (const auto& w : it->second.waves) {
                        (void)resolve_asset_off_lock(w, false);
                    }
                    return;
                }
            }
            if (auto norm = formats::normalize_sound_path(key)) {
                (void)resolve_asset_off_lock(*norm, false);
            }
        };
        predecode_key_or_wave("NPC_Crow.Alert");
        predecode_key_or_wave("NPC_Crow.Pain");
        predecode_key_or_wave("NPC_Crow.Flap");
        predecode_key_or_wave("NPC_Crow.Idle");
        predecode_key_or_wave("NPC_Crow.Hop");
        predecode_key_or_wave("NPC_Pigeon.Idle");
        predecode_key_or_wave("NPC_Seagull.Idle");
        predecode_key_or_wave("NPC_Seagull.Pain");
        predecode_key_or_wave("NPC_Citizen.FootstepLeft");
        predecode_key_or_wave("NPC_Citizen.FootstepRight");
        predecode_key_or_wave("NPC_Citizen.RunFootstepLeft");
        predecode_key_or_wave("NPC_Citizen.RunFootstepRight");
        predecode_key_or_wave("NPC_MetroPolice.FootstepLeft");
        predecode_key_or_wave("NPC_MetroPolice.FootstepRight");
        predecode_key_or_wave("NPC_MetroPolice.RunFootstepLeft");
        predecode_key_or_wave("NPC_MetroPolice.RunFootstepRight");
        predecode_key_or_wave("NPC_CScanner.FlyLoop");
        predecode_key_or_wave("NPC_CScanner.Idle");
        predecode_key_or_wave("NPC_CScanner.TakePhoto");
        predecode_key_or_wave("sound/npc/attack_helicopter/aheli_rotor_loop1.wav");
        predecode_key_or_wave("sound/npc/attack_helicopter/aheli_wash_loop3.wav");
        predecode_key_or_wave("NPC_MetroPolice.Radio.On");
        predecode_key_or_wave("NPC_MetroPolice.Radio.Off");
        predecode_key_or_wave("npc_metropolice.warn");
        predecode_key_or_wave("npc_metropolice.customs.goleft");
        predecode_key_or_wave("npc_metropolice.customs.goright");
        predecode_key_or_wave("npc_metropolice.hidingspeech");
        predecode_key_or_wave("npc_metropolice.cupcop.intro");
        predecode_key_or_wave("npc_metropolice.cupcop.goaway");
        predecode_key_or_wave("d1_trainstation.city_voice_misscount");
        predecode_key_or_wave("d1_trainstation.overwatch_scare_alyx_1");
        predecode_key_or_wave("sound/npc/overwatch/cityvoice/f_trainstation_assemble_spkr.wav");
        predecode_key_or_wave("sound/npc/overwatch/cityvoice/f_trainstation_inform_spkr.wav");
        predecode_key_or_wave("sound/npc/overwatch/cityvoice/f_trainstation_offworldrelocation_spkr.wav");
        predecode_key_or_wave("sound/npc/overwatch/cityvoice/f_innactionisconspiracy_spkr.wav");
        for (const auto& extra : extra_sound_keys) {
            if (eff_cancel.load(std::memory_order_relaxed)) break;
            predecode_key_or_wave(extra);
        }
        if (surf_table) {
            constexpr std::string_view k_common_surfs[] = { "default", "concrete", "metal", "wood", "dirt", "grass",
                                                            "gravel",  "tile",     "glass", "water" };
            for (auto sname : k_common_surfs) {
                if (auto sl = surf_table->resolve_footstep_sound(sname, true); !sl.empty()) predecode_key_or_wave(sl);
                if (auto sr_snd = surf_table->resolve_footstep_sound(sname, false); !sr_snd.empty())
                    predecode_key_or_wave(sr_snd);
            }
        }
    }

    // 6. Build Steam Audio BSP static mesh & load/bake pathing probes off-lock (cancellable)
    const AcousticsQuality acq = m_impl->acoustics_quality.load(std::memory_order_relaxed);
    if (bsp != nullptr && acq != AcousticsQuality::Off && m_impl->steam_audio_api.is_loaded() &&
        !eff_cancel.load(std::memory_order_relaxed)) {
        const formats::SurfacePropertyTable empty_sp;
        const auto mesh = build_bsp_acoustic_mesh(*bsp, vfs, surf_table ? *surf_table : empty_sp);
        if (!mesh.indices.empty() && !eff_cancel.load(std::memory_order_relaxed)) {
            auto ac = std::make_unique<SteamAudioAcoustics>();
            AcousticsInitParams ip{};
            ip.sample_rate = sr;
            ip.frame_size = 512u;
            ip.quality = acq;
            ip.cache_dir = eff_cache_dir;
            ip.map_stem = std::string(map_stem);
            ip.map_revision = bsp->map_revision;
            if (auto ir = ac->init(&m_impl->steam_audio_api, ip); !ir.has_value()) {
                log::warn("Steam Audio acoustics init failed ({}); using dry stereo fallback", ir.error().message);
            } else if (auto mr = ac->set_static_mesh(mesh); !mr.has_value()) {
                log::warn("Steam Audio static mesh build failed ({}); using dry stereo fallback", mr.error().message);
            } else {
                if (acq == AcousticsQuality::High) {
                    if (auto pr = ac->load_or_bake_probes(mesh, eff_cancel); !pr.has_value()) {
                        log::warn("Steam Audio probe bake warning: {}", pr.error().message);
                    }
                }
                if (!eff_cancel.load(std::memory_order_relaxed)) {
                    // Worker starts in commit_prepared_map_audio() after init_ipl_dsp_locked() finishes.
                    out->acoustics = std::move(ac);
                }
            }
        }
    }

    return out;
}

void AudioEngine::commit_prepared_map_audio(PreparedMapAudioPtr prepared) {
    if (!prepared) return;

    std::vector<std::unique_ptr<StreamState>> trash;
    Impl::RetiredAcoustics retired{};
    {
        std::lock_guard lock(m_impl->mutex);
        const bool mount_changed = (prepared->game_mount_key != m_impl->game_mount_key);
        retired = m_impl->detach_acoustics_locked();
        m_impl->unload_map_locked(trash);

        if (mount_changed) {
            m_impl->game_mount_key = prepared->game_mount_key;
            m_impl->asset_cache.clear();
            m_impl->cache_bytes = 0u;
            m_impl->scripts_loaded = false;
        }
        if (prepared->soundscripts) {
            m_impl->soundscripts = std::move(prepared->soundscripts);
        }
        if (prepared->soundscapes) {
            m_impl->soundscapes = std::move(prepared->soundscapes);
        }
        if (prepared->surface_props) {
            m_impl->surface_props = std::move(prepared->surface_props);
        }
        if (prepared->scripts_fresh) {
            m_impl->scripts_loaded = true;
        }

        for (auto& [k, asset] : prepared->new_assets) {
            if (!m_impl->asset_cache.contains(k)) {
                m_impl->cache_bytes += asset->memory_bytes;
                m_impl->asset_cache.emplace(k, std::move(asset));
            }
        }
        for (const auto& key : prepared->pinned_keys) {
            if (auto it = m_impl->asset_cache.find(key); it != m_impl->asset_cache.end()) {
                it->second->pinned = true;
                it->second->last_use_gen = ++m_impl->cache_gen;
            }
        }

        m_impl->missing_keys = std::move(prepared->new_missing_keys);
        m_impl->missing_assets = prepared->missing_assets;
        m_impl->ambient_meta = std::move(prepared->ambient_meta);
        m_impl->soundscape_meta = std::move(prepared->soundscape_meta);
        m_impl->active_acoustics = std::move(prepared->acoustics);
        m_impl->init_ipl_dsp_locked();
        if (m_impl->active_acoustics) {
            m_impl->active_acoustics->start_worker();
        }
        m_impl->evict_lru_unpinned_locked();
    }
    m_impl->destroy_retired_acoustics(retired);
    m_impl->drain_retired_streams(trash);
}

VoidResult AudioEngine::load_map_audio(const vfs::FileSystem& vfs, const formats::EntityList& entities,
                                       const formats::BspFile* bsp, std::string_view map_stem,
                                       std::filesystem::path cache_dir,
                                       std::span<const std::string> extra_sound_keys) {
    auto prep = prepare_map_audio(vfs, entities, {}, bsp, map_stem, std::move(cache_dir), extra_sound_keys, nullptr);
    if (!prep) return std::unexpected(prep.error());
    commit_prepared_map_audio(std::move(*prep));
    return {};
}

void AudioEngine::unload_map() {
    m_impl->prep_cancel.store(true, std::memory_order_release);
    std::vector<std::unique_ptr<StreamState>> trash;
    Impl::RetiredAcoustics retired{};
    {
        std::lock_guard lock(m_impl->mutex);
        retired = m_impl->detach_acoustics_locked();
        m_impl->unload_map_locked(trash);
    }
    m_impl->destroy_retired_acoustics(retired);
    m_impl->drain_retired_streams(trash);
}

void AudioEngine::sync_snapshot(const sim::SimSnapshot& snap, const ListenerState& listener) {
    std::vector<std::unique_ptr<StreamState>> trash;
    {
        std::lock_guard lock(m_impl->mutex);
        if (!m_impl->retired_streams.empty()) {
            trash.swap(m_impl->retired_streams);
            m_impl->retired_streams.reserve(k_max_voices * 2u);
        }

        m_impl->listener = listener;

        // 1. Update soundscape positions & check for active soundscape change
        m_impl->soundscape_positions = snap.soundscape.positions;
        m_impl->soundscape_pos_mask = snap.soundscape.position_valid_mask;
        const int32_t next_sc_ent = snap.soundscape.active ? snap.soundscape.entity_id : -1;

        if (next_sc_ent != m_impl->active_soundscape_entity) {
            m_impl->active_soundscape_entity = next_sc_ent;
            ++m_impl->soundscape_gen;

            for (auto& v : m_impl->voices) {
                if (v.owner == VoiceOwner::SoundscapeLoop || v.owner == VoiceOwner::SoundscapeRandom) {
                    v.target_fade = 0.0f;
                    v.fade_rate = 1.0f / k_soundscape_crossfade_secs;
                    v.stop_on_zero = true;
                }
            }
            m_impl->random_schedulers.clear();

            if (next_sc_ent >= 0) {
                if (auto it = m_impl->soundscape_meta.find(static_cast<uint32_t>(next_sc_ent));
                    it != m_impl->soundscape_meta.end()) {
                    m_impl->activate_soundscape_recursive_locked(it->second, 1.0f, 0u);
                }
            }
        }

        for (auto& v : m_impl->voices) {
            if ((v.owner == VoiceOwner::SoundscapeLoop || v.owner == VoiceOwner::SoundscapeRandom) &&
                v.soundscape_gen == m_impl->soundscape_gen && v.position_index >= 0 && v.position_index < 8 &&
                (m_impl->soundscape_pos_mask & static_cast<uint8_t>(1u << v.position_index)) != 0u) {
                v.pos = m_impl->soundscape_positions[static_cast<size_t>(v.position_index)];
            }
        }

        // 2. Sync ambient_generic voices
        for (const auto& ag : snap.ambient_generics) {
            auto mit = m_impl->ambient_meta.find(ag.entity_id);
            if (mit == m_impl->ambient_meta.end()) continue;
            auto& meta = mit->second;

            const bool triggered = ag.playing && (ag.play_seq != meta.last_play_seq || !meta.last_playing);
            const bool stopped = !ag.playing && meta.last_playing;
            meta.last_play_seq = ag.play_seq;
            meta.last_playing = ag.playing;

            if (stopped) {
                for (auto& v : m_impl->voices) {
                    if (v.owner == VoiceOwner::AmbientGeneric && v.entity_id == ag.entity_id) {
                        v.target_fade = 0.0f;
                        v.fade_rate = (ag.fade_out_secs > 1e-3f) ? (1.0f / ag.fade_out_secs) : 0.0f;
                        v.stop_on_zero = true;
                    }
                }
                continue;
            }

            if (triggered) {
                for (auto& v : m_impl->voices) {
                    if (v.owner == VoiceOwner::AmbientGeneric && v.entity_id == ag.entity_id) {
                        v.target_fade = 0.0f;
                        v.fade_rate = 1.0f / 0.02f;
                        v.stop_on_zero = true;
                    }
                }

                if (!meta.assets.empty()) {
                    const size_t idx = xorshift32(m_impl->rng_state) % meta.assets.size();
                    const auto& asset = meta.assets[idx];
                    if (asset) {
                        ActiveVoice v{};
                        v.voice_id = m_impl->next_voice_id++;
                        v.owner = VoiceOwner::AmbientGeneric;
                        v.category = classify_sound_category(
                            !meta.message.empty() ? std::string_view(meta.message) : std::string_view(asset->key),
                            ag.is_global, false);
                        v.entity_id = ag.entity_id;
                        v.asset = asset;
                        v.looping = ag.is_looped;
                        if (asset->is_stream) {
                            v.stream = create_stream_state(*asset);
                            if (!v.stream) continue;
                        }
                        if (ag.fade_in_secs > 1e-3f) {
                            v.current_fade = 0.0f;
                            v.target_fade = 1.0f;
                            v.fade_rate = 1.0f / ag.fade_in_secs;
                        } else {
                            v.current_fade = 1.0f;
                            v.target_fade = 1.0f;
                            v.fade_rate = 0.0f;
                        }

                        v.ss_volume_mult = meta.has_soundscript
                                               ? rand_range(m_impl->rng_state, meta.ss_vol_min, meta.ss_vol_max)
                                               : 1.0f;
                        v.base_volume = ag.volume * v.ss_volume_mult;
                        v.ss_pitch = meta.has_soundscript
                                         ? rand_range(m_impl->rng_state, meta.ss_pitch_min, meta.ss_pitch_max)
                                         : 100.0f;
                        const bool entity_pitch_explicit = (std::abs(ag.pitch - 100.0f) > 0.01f);
                        v.pitch_from_ss = meta.has_soundscript && !entity_pitch_explicit;
                        v.pitch = v.pitch_from_ss ? v.ss_pitch : ag.pitch;

                        v.is_global = ag.is_global || (meta.has_soundscript && meta.ss_soundlevel_db <= 0.0f);
                        v.use_radius_attenuation = !v.is_global && (ag.radius > 0.0f);
                        v.radius = ag.radius;
                        v.soundlevel_db = meta.has_soundscript ? meta.ss_soundlevel_db : 75.0f;
                        v.pos = ag.pos;
                        m_impl->push_voice_locked(std::move(v));
                    }
                }
            } else if (ag.playing) {
                for (auto& v : m_impl->voices) {
                    if (v.owner == VoiceOwner::AmbientGeneric && v.entity_id == ag.entity_id && !v.stop_on_zero) {
                        v.pos = ag.pos;
                        v.radius = ag.radius;
                        v.base_volume = ag.volume * v.ss_volume_mult;
                        if (std::abs(ag.pitch - 100.0f) > 0.01f) {
                            v.pitch = ag.pitch;
                            v.pitch_from_ss = false;
                        } else if (!v.pitch_from_ss) {
                            v.pitch = ag.pitch;
                        }
                    }
                }
            }
        }

        // 3. Consume discrete SimSoundEvents exactly once via monotonic event_seq
        for (const auto& ev : snap.sound_events) {
            if (ev.event_seq == 0u || ev.event_seq <= m_impl->last_event_seq) continue;
            m_impl->last_event_seq = ev.event_seq;

            if (ev.is_stop_entity) {
                for (auto& v : m_impl->voices) {
                    if (v.owner == VoiceOwner::DiscreteEvent && v.entity_id == ev.entity_id) {
                        v.target_fade = 0.0f;
                        v.fade_rate = 1.0f / 0.03f;
                        v.stop_on_zero = true;
                    }
                }
                continue;
            }

            std::string_view lookup_name(ev.sound_name.data());
            if (ev.is_footstep && m_impl->surface_props) {
                std::string_view surf(ev.surface_prop.data());
                const bool has_specific_surf =
                    !surf.empty() && !util::equals_ignore_case(surf, "default");
                if (has_specific_surf || lookup_name.empty()) {
                    auto resolved = m_impl->surface_props->resolve_footstep_sound(surf, ev.is_left_foot, false);
                    if (!resolved.empty()) lookup_name = resolved;
                }
            }
            if (lookup_name.empty()) continue;

            auto resolve_discrete_asset = [&](std::string_view name, std::shared_ptr<AudioAsset>& out_asset,
                                              float& out_vol_mult, float& out_pitch, float& out_sl_db) {
                const std::string lk = util::to_lower_ascii(name);
                if (m_impl->soundscripts) {
                    if (auto ss_it = m_impl->soundscripts->find(lk); ss_it != m_impl->soundscripts->end()) {
                        const auto& entry = ss_it->second;
                        if (!entry.waves.empty()) {
                            const size_t wi = xorshift32(m_impl->rng_state) % entry.waves.size();
                            if (auto ait = m_impl->asset_cache.find(entry.waves[wi]);
                                ait != m_impl->asset_cache.end()) {
                                out_asset = ait->second;
                            }
                        }
                        out_vol_mult = rand_range(m_impl->rng_state, entry.volume_min, entry.volume_max);
                        out_pitch = rand_range(m_impl->rng_state, entry.pitch_min, entry.pitch_max);
                        if (out_sl_db <= 0.0f || entry.soundlevel_db <= 0.0f) {
                            out_sl_db = 0.0f;
                        } else {
                            out_sl_db = entry.soundlevel_db;
                        }
                    }
                }
                if (!out_asset) {
                    if (auto norm = formats::normalize_sound_path(name)) {
                        if (auto ait = m_impl->asset_cache.find(*norm); ait != m_impl->asset_cache.end()) {
                            out_asset = ait->second;
                        }
                    }
                }
            };

            std::shared_ptr<AudioAsset> chosen_asset;
            float vol_mult = 1.0f;
            float pitch_val = ev.pitch;
            float sl_db = ev.soundlevel_db;
            resolve_discrete_asset(lookup_name, chosen_asset, vol_mult, pitch_val, sl_db);
            if (!chosen_asset && ev.is_footstep && m_impl->surface_props) {
                if (auto fallback = m_impl->surface_props->resolve_footstep_sound("default", ev.is_left_foot, false);
                    !fallback.empty() && fallback != lookup_name) {
                    resolve_discrete_asset(fallback, chosen_asset, vol_mult, pitch_val, sl_db);
                }
            }
            if (!chosen_asset) continue;

            if (ev.is_looping) {
                for (auto& existing : m_impl->voices) {
                    if (existing.owner == VoiceOwner::DiscreteEvent && existing.entity_id == ev.entity_id &&
                        existing.looping && existing.asset == chosen_asset) {
                        existing.target_fade = 0.0f;
                        existing.fade_rate = 1.0f / 0.05f;
                        existing.stop_on_zero = true;
                    }
                }
            }

            ActiveVoice v{};
            v.voice_id = m_impl->next_voice_id++;
            v.owner = VoiceOwner::DiscreteEvent;
            v.category = ev.category;
            v.entity_id = ev.entity_id;
            v.asset = chosen_asset;
            v.looping = ev.is_looping;
            if (chosen_asset->is_stream) {
                v.stream = create_stream_state(*chosen_asset);
                if (!v.stream) continue;
            }
            v.current_fade = 1.0f;
            v.target_fade = 1.0f;
            v.base_volume = std::clamp(ev.volume * vol_mult, 0.0f, 1.0f);
            v.pitch = pitch_val;
            v.is_global = (sl_db <= 0.0f);
            v.use_radius_attenuation = false;
            v.soundlevel_db = sl_db;
            v.pos = ev.pos;
            m_impl->push_voice_locked(std::move(v));
        }

        // 3b. Track moving entity positions for active DiscreteEvent voices (and fade out loops if entity vanishes)
        if (!snap.transforms.empty()) {
            for (auto& v : m_impl->voices) {
                if (v.owner != VoiceOwner::DiscreteEvent || v.stop_on_zero) continue;
                bool found = false;
                for (const auto& t : snap.transforms) {
                    if (t.entity_id == v.entity_id) {
                        found = true;
                        if (t.visible) {
                            v.pos = t.curr_pos;
                        } else if (v.looping) {
                            v.target_fade = 0.0f;
                            v.fade_rate = 1.0f / 0.05f;
                            v.stop_on_zero = true;
                        }
                        break;
                    }
                }
                if (!found && v.looping) {
                    v.target_fade = 0.0f;
                    v.fade_rate = 1.0f / 0.05f;
                    v.stop_on_zero = true;
                }
            }
        }

        // 4. Submit active spatial voices to async Steam Audio AcousticWorker (non-blocking)
        if (m_impl->active_acoustics && m_impl->active_acoustics->is_initialized() &&
            m_impl->acoustics_quality.load(std::memory_order_relaxed) != AcousticsQuality::Off) {
            AcousticSimInput sim_in{};
            sim_in.listener_pos = listener.origin;
            sim_in.listener_forward = listener.forward;
            sim_in.listener_up = glm::cross(listener.right, listener.forward);
            if (glm::length(sim_in.listener_up) < 1e-4f) {
                sim_in.listener_up = glm::vec3(0.0f, 0.0f, 1.0f);
            } else {
                sim_in.listener_up = glm::normalize(sim_in.listener_up);
            }
            uint32_t sc = 0u;
            for (const auto& v : m_impl->voices) {
                if (sc >= k_max_acoustic_sources) break;
                if (v.is_global || v.finished) continue;
                sim_in.sources[sc].voice_id = v.voice_id;
                sim_in.sources[sc].pos_source = v.pos;
                sim_in.sources[sc].radius_source = v.radius;
                ++sc;
            }
            sim_in.source_count = sc;
            m_impl->last_acoustic_sources = sc;
            m_impl->active_acoustics->submit_sim_input(sim_in);
        } else {
            m_impl->last_acoustic_sources = 0u;
        }
    }
    m_impl->drain_retired_streams(trash);
}

void AudioEngine::set_enabled(bool enabled) noexcept {
    m_impl->enabled.store(enabled, std::memory_order_release);
}

void AudioEngine::set_volume(float volume_0_to_1) noexcept {
    if (std::isfinite(volume_0_to_1)) {
        m_impl->volume.store(std::clamp(volume_0_to_1, 0.0f, 1.0f), std::memory_order_release);
    }
}

void AudioEngine::set_category_volumes(float ambience, float music, float sfx, float dialogue) noexcept {
    if (std::isfinite(ambience)) m_impl->cat_ambience.store(std::clamp(ambience, 0.0f, 1.0f), std::memory_order_release);
    if (std::isfinite(music)) m_impl->cat_music.store(std::clamp(music, 0.0f, 1.0f), std::memory_order_release);
    if (std::isfinite(sfx)) m_impl->cat_sfx.store(std::clamp(sfx, 0.0f, 1.0f), std::memory_order_release);
    if (std::isfinite(dialogue)) m_impl->cat_dialogue.store(std::clamp(dialogue, 0.0f, 1.0f), std::memory_order_release);
}

void AudioEngine::set_output_mode(AudioOutputMode mode) noexcept {
    m_impl->output_mode.store(mode, std::memory_order_release);
}

void AudioEngine::set_acoustics_quality(AcousticsQuality quality) noexcept {
    m_impl->acoustics_quality.store(quality, std::memory_order_release);
    std::lock_guard lock(m_impl->mutex);
    if (quality != AcousticsQuality::Off && !m_impl->steam_audio_api.is_loaded()) {
        if (auto sr = m_impl->steam_audio_api.load(); !sr) {
            log::warn("Steam Audio unavailable ({}); staying on dry stereo fallback", sr.error().message);
        }
    }
    if (m_impl->active_acoustics) {
        m_impl->active_acoustics->set_quality(quality);
    }
}

void AudioEngine::set_paused_mute(bool muted) noexcept {
    m_impl->paused_mute.store(muted, std::memory_order_release);
}

void AudioEngine::set_external_mute(bool muted) noexcept {
    m_impl->external_mute.store(muted, std::memory_order_release);
}

void AudioEngine::mix_frames(float* out_stereo_interleaved, uint32_t frame_count, uint32_t sample_rate) {
    std::lock_guard lock(m_impl->mutex);
    m_impl->mix_frames_locked(out_stereo_interleaved, frame_count, sample_rate);
}

AudioStats AudioEngine::stats() const noexcept {
    std::lock_guard lock(m_impl->mutex);
    AudioStats s{};
    s.active_voices = static_cast<uint32_t>(m_impl->voices.size());
    s.loaded_clips = static_cast<uint32_t>(m_impl->asset_cache.size());
    s.cache_bytes = m_impl->cache_bytes;
    s.missing_assets = m_impl->missing_assets;
    s.device_open = m_impl->device_open;
    const bool ac_on = (m_impl->acoustics_quality.load(std::memory_order_relaxed) != AcousticsQuality::Off) &&
                       m_impl->steam_audio_api.is_loaded() && m_impl->active_acoustics &&
                       m_impl->active_acoustics->is_initialized();
    s.steam_audio_active = ac_on;
    s.embree_active = ac_on && m_impl->active_acoustics->embree_active();
    s.probe_bake_in_progress =
        m_impl->active_acoustics && m_impl->active_acoustics->probe_bake_in_progress();
    s.probe_count = m_impl->active_acoustics ? m_impl->active_acoustics->probe_count() : 0u;
    s.acoustic_sources = m_impl->last_acoustic_sources;
    return s;
}

const formats::SoundScriptTable& AudioEngine::soundscripts() const noexcept {
    return *m_impl->soundscripts;
}

const formats::SoundscapeTable& AudioEngine::soundscapes() const noexcept {
    return *m_impl->soundscapes;
}

} // namespace slw::audio
