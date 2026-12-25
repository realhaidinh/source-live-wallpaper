#pragma once

#include "slw/core/error.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace slw::host {

struct ExternalSessionSample {
    uint32_t pid = 0u;
    float peak = 0.0f;
};

// Pure state machine that evaluates active WASAPI session peaks with 1.5 s release hysteresis
// and zero hardcoded process names:
// 1. Endpoint mix conservation: if the endpoint output peak matches our own session peak
//    (within epsilon), no other render stream contributed to the mix (active other sessions
//    are read-only WASAPI loopback taps), so we do not mute.
// 2. Self-echo circuit breaker: fallback for endpoints with DSP/APO gain differences — if an
//    external PID triggers mute while we play and drops to silence the instant we mute across
//    2 cycles, it is classified as a loopback session and ignored.
class ExternalAudioEvaluator {
public:
    static constexpr float k_peak_threshold = 0.001f;
    static constexpr float k_endpoint_match_eps = 2e-4f;
    static constexpr double k_release_hysteresis_secs = 1.5;

    // Evaluates one poll tick and returns true if wallpaper audio should be externally muted.
    // Pass endpoint_peak < 0 if the endpoint meter is unavailable.
    [[nodiscard]] bool evaluate(float self_peak, float endpoint_peak, std::span<const ExternalSessionSample> others,
                                double now_secs);

    void reset() noexcept;

    [[nodiscard]] bool is_ignored_loopback_pid(uint32_t pid) const noexcept {
        return m_ignored_loopback_pids.contains(pid);
    }

private:
    bool m_muted = false;
    double m_last_active_secs = -100.0;
    std::vector<uint32_t> m_suspect_pids;
    std::unordered_map<uint32_t, uint32_t> m_echo_strikes;
    std::unordered_set<uint32_t> m_ignored_loopback_pids;
};

// Monitors Windows WASAPI audio sessions on the default render endpoint and reports
// when another application is actively outputting sound, automatically ignoring loopback
// capture sessions without relying on hardcoded process names.
class AudioMuteWatcher {
public:
    using MuteCallback = std::function<void(bool external_audio_active)>;

    AudioMuteWatcher() = default;
    ~AudioMuteWatcher();

    AudioMuteWatcher(const AudioMuteWatcher&) = delete;
    AudioMuteWatcher& operator=(const AudioMuteWatcher&) = delete;

    [[nodiscard]] VoidResult start(MuteCallback callback, bool initial_enabled = true);
    void stop();

    void set_enabled(bool enabled) noexcept;
    [[nodiscard]] bool is_external_audio_active() const noexcept;

private:
    struct Impl;
    Impl* m_impl = nullptr;
};

} // namespace slw::host
