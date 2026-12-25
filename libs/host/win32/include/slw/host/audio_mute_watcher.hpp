#pragma once

#include "slw/core/error.hpp"

#include <functional>

namespace slw::host {

// Monitors Windows WASAPI audio sessions on the default render endpoint and reports
// when another application is actively outputting sound (peak > 0.001), with 1.5 s
// release hysteresis so short pauses do not flicker wallpaper audio.
class AudioMuteWatcher {
public:
    using MuteCallback = std::function<void(bool external_audio_active)>;

    AudioMuteWatcher() = default;
    ~AudioMuteWatcher();

    AudioMuteWatcher(const AudioMuteWatcher&) = delete;
    AudioMuteWatcher& operator=(const AudioMuteWatcher&) = delete;

    [[nodiscard]] VoidResult start(MuteCallback callback);
    void stop();

    void set_enabled(bool enabled) noexcept;
    [[nodiscard]] bool is_external_audio_active() const noexcept;

private:
    struct Impl;
    Impl* m_impl = nullptr;
};

} // namespace slw::host
