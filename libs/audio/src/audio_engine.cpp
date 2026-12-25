#include "slw/audio/audio_engine.hpp"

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
};

struct ActiveVoice {
    VoiceOwner owner = VoiceOwner::AmbientGeneric;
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
    std::atomic<bool> paused_mute{ false };
    std::atomic<bool> external_mute{ false };
    float smoothed_master = 0.5f;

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
            v.owner = VoiceOwner::SoundscapeLoop;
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
                        v.owner = VoiceOwner::SoundscapeRandom;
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

        // 2. Mix active voices
        for (auto& v : voices) {
            if (v.finished || !v.asset) {
                v.finished = true;
                continue;
            }

            float gain_l = 0.0f;
            float gain_r = 0.0f;
            compute_voice_gains(v, listener, gain_l, gain_r);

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

            if (!asset.is_stream) {
                if (asset.total_frames == 0u || asset.pcm16.empty()) {
                    v.finished = true;
                    continue;
                }

                const double loop_len = (loop_end > loop_start) ? static_cast<double>(loop_end - loop_start) : 0.0;
                const uint32_t ch = asset.channels;
                constexpr float k_inv_i16 = 1.0f / 32768.0f;

                for (uint32_t f = 0; f < frame_count; ++f) {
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

                    out[f * 2u] += s_l * gain_l * fade;
                    out[f * 2u + 1u] += s_r * gain_r * fade;
                    v.frame_cursor += cursor_step;
                }
            } else {
                // Native-rate streaming voice: exact source-rate loop_start/loop_end & full pitch resampling
                if (!v.stream || !v.stream->decoder_initialized) {
                    v.finished = true;
                    continue;
                }
                auto& st = *v.stream;
                const double loop_len = (loop_end > loop_start) ? static_cast<double>(loop_end - loop_start) : 0.0;

                for (uint32_t f = 0; f < frame_count; ++f) {
                    const float fade = step_fade();
                    if (v.finished) break;

                    if (v.looping && loop_end > 0u && loop_len > 0.0 && st.src_cursor >= static_cast<double>(loop_end)) {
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
                    const float s_r = st.buf[local0 * 2u + 1u] + (st.buf[local1 * 2u + 1u] - st.buf[local0 * 2u + 1u]) * frac;

                    out[f * 2u] += s_l * gain_l * fade;
                    out[f * 2u + 1u] += s_r * gain_r * fade;
                    st.src_cursor += cursor_step;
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
        m_impl->smoothed_master = cfg.enabled ? std::clamp(cfg.volume, 0.0f, 1.0f) : 0.0f;
        m_impl->initialized = true;
    }

    if (cfg.open_device) {
        ma_device_config dcfg = ma_device_config_init(ma_device_type_playback);
        dcfg.playback.format = ma_format_f32;
        dcfg.playback.channels = 2u;
        dcfg.sampleRate = cfg.sample_rate;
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
    if (m_impl->device_open) {
        ma_device_uninit(&m_impl->device);
        m_impl->device_open = false;
    }
    std::vector<std::unique_ptr<StreamState>> trash;
    {
        std::lock_guard lock(m_impl->mutex);
        m_impl->unload_map_locked(trash);
        m_impl->asset_cache.clear();
        m_impl->missing_keys.clear();
        m_impl->cache_bytes = 0u;
        m_impl->missing_assets = 0u;
        m_impl->active_soundscape_entity = -1;
        m_impl->initialized = false;
    }
    m_impl->drain_retired_streams(trash);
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
                                                           std::string_view game_mount_key) {
    // 1. Briefly snapshot existing scripts & cache pointers under lock, then release lock for ALL I/O & decoding.
    std::string target_mount_key;
    bool need_scripts = true;
    size_t pcm_threshold = 2u * 1024u * 1024u;
    std::shared_ptr<formats::SoundScriptTable> ss_table;
    std::shared_ptr<formats::SoundscapeTable> sc_table;
    AssetCacheMap existing_assets;

    {
        std::lock_guard lock(m_impl->mutex);
        pcm_threshold = m_impl->cfg.pcm_decode_threshold_bytes;
        target_mount_key = game_mount_key.empty() ? m_impl->game_mount_key : std::string(game_mount_key);
        const bool same_mount = (target_mount_key == m_impl->game_mount_key);
        if (same_mount) {
            existing_assets = m_impl->asset_cache;
            if (m_impl->scripts_loaded) {
                need_scripts = false;
                ss_table = m_impl->soundscripts;
                sc_table = m_impl->soundscapes;
            }
        }
    }

    PreparedMapAudioPtr out(new PreparedMapAudio{});
    out->game_mount_key = target_mount_key;

    // 2. Load soundscripts & soundscapes off-lock if needed
    if (need_scripts) {
        ss_table = std::make_shared<formats::SoundScriptTable>();
        sc_table = std::make_shared<formats::SoundscapeTable>();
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
        out->scripts_fresh = any_ok;
        out->soundscripts = ss_table;
        out->soundscapes = sc_table;
    }

    auto resolve_asset_off_lock = [&](std::string_view norm_path) -> std::shared_ptr<AudioAsset> {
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
        auto asset = decode_asset_from_vfs(vfs, norm_path, pcm_threshold);
        if (!asset) {
            out->new_missing_keys.emplace(norm_path);
            ++out->missing_assets;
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

    return out;
}

void AudioEngine::commit_prepared_map_audio(PreparedMapAudioPtr prepared) {
    if (!prepared) return;

    std::vector<std::unique_ptr<StreamState>> trash;
    {
        std::lock_guard lock(m_impl->mutex);
        const bool mount_changed = (prepared->game_mount_key != m_impl->game_mount_key);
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
        m_impl->evict_lru_unpinned_locked();
    }
    m_impl->drain_retired_streams(trash);
}

VoidResult AudioEngine::load_map_audio(const vfs::FileSystem& vfs, const formats::EntityList& entities) {
    auto prep = prepare_map_audio(vfs, entities);
    if (!prep) return std::unexpected(prep.error());
    commit_prepared_map_audio(std::move(*prep));
    return {};
}

void AudioEngine::unload_map() {
    std::vector<std::unique_ptr<StreamState>> trash;
    {
        std::lock_guard lock(m_impl->mutex);
        m_impl->unload_map_locked(trash);
    }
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
                        v.owner = VoiceOwner::AmbientGeneric;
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
    return s;
}

const formats::SoundScriptTable& AudioEngine::soundscripts() const noexcept {
    return *m_impl->soundscripts;
}

const formats::SoundscapeTable& AudioEngine::soundscapes() const noexcept {
    return *m_impl->soundscapes;
}

} // namespace slw::audio
