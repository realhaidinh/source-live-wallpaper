#include "slw/host/audio_mute_watcher.hpp"

#include "slw/core/log.hpp"

#include <windows.h>

#include <audiopolicy.h>
#include <endpointvolume.h>
#include <mmdeviceapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <vector>

namespace slw::host {

namespace {

constexpr DWORD k_poll_interval_ms = 500u;

template <typename T>
class ComPtr {
public:
    ComPtr() = default;
    ~ComPtr() { reset(); }

    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;

    void reset() noexcept {
        if (m_ptr) {
            m_ptr->Release();
            m_ptr = nullptr;
        }
    }

    T** put() noexcept {
        reset();
        return &m_ptr;
    }

    T* get() const noexcept { return m_ptr; }
    T* operator->() const noexcept { return m_ptr; }
    explicit operator bool() const noexcept { return m_ptr != nullptr; }

private:
    T* m_ptr = nullptr;
};

void sample_wasapi_sessions(IMMDeviceEnumerator* enumerator, DWORD self_pid, float& out_self_peak,
                            float& out_endpoint_peak, std::vector<ExternalSessionSample>& out_others) {
    out_self_peak = 0.0f;
    out_endpoint_peak = -1.0f;
    out_others.clear();
    if (!enumerator) return;

    ComPtr<IMMDevice> device;
    if (FAILED(enumerator->GetDefaultAudioEndpoint(eRender, eMultimedia, device.put())) || !device) {
        return;
    }

    ComPtr<IAudioMeterInformation> endpoint_meter;
    (void)device->Activate(__uuidof(IAudioMeterInformation), CLSCTX_ALL, nullptr,
                           reinterpret_cast<void**>(endpoint_meter.put()));

    ComPtr<IAudioSessionManager2> mgr;
    if (FAILED(device->Activate(__uuidof(IAudioSessionManager2), CLSCTX_ALL, nullptr,
                                reinterpret_cast<void**>(mgr.put()))) ||
        !mgr) {
        return;
    }

    ComPtr<IAudioSessionEnumerator> session_enum;
    if (FAILED(mgr->GetSessionEnumerator(session_enum.put())) || !session_enum) {
        return;
    }

    int count = 0;
    if (FAILED(session_enum->GetCount(&count)) || count <= 0) {
        return;
    }

    ComPtr<IAudioMeterInformation> self_meter;
    for (int i = 0; i < count; ++i) {
        ComPtr<IAudioSessionControl> ctrl;
        if (FAILED(session_enum->GetSession(i, ctrl.put())) || !ctrl) {
            continue;
        }

        AudioSessionState state = AudioSessionStateInactive;
        if (FAILED(ctrl->GetState(&state)) || state != AudioSessionStateActive) {
            continue;
        }

        DWORD pid = 0u;
        bool is_system_sounds = false;

        ComPtr<IAudioSessionControl2> ctrl2;
        if (SUCCEEDED(ctrl->QueryInterface(__uuidof(IAudioSessionControl2),
                                           reinterpret_cast<void**>(ctrl2.put()))) &&
            ctrl2) {
            (void)ctrl2->GetProcessId(&pid);
            is_system_sounds = (ctrl2->IsSystemSoundsSession() == S_OK);
        }

        ComPtr<IAudioMeterInformation> meter;
        if (FAILED(ctrl->QueryInterface(__uuidof(IAudioMeterInformation),
                                        reinterpret_cast<void**>(meter.put()))) ||
            !meter) {
            continue;
        }

        if (pid == self_pid) {
            if (!self_meter) {
                // Keep reference so we can sample self_meter and endpoint_meter back-to-back below.
                float pk = 0.0f;
                (void)meter->GetPeakValue(&pk);
                out_self_peak = std::max(out_self_peak, pk);
                ctrl->QueryInterface(__uuidof(IAudioMeterInformation), reinterpret_cast<void**>(self_meter.put()));
            } else {
                float pk = 0.0f;
                (void)meter->GetPeakValue(&pk);
                out_self_peak = std::max(out_self_peak, pk);
            }
            continue;
        }
        if (is_system_sounds || pid == 0u) {
            continue;
        }

        float peak = 0.0f;
        (void)meter->GetPeakValue(&peak);
        out_others.push_back(ExternalSessionSample{ static_cast<uint32_t>(pid), peak });
    }

    // Sample endpoint_meter and self_meter back-to-back (within ~1-2 us) so they observe
    // the exact same Windows Audio Engine 10 ms mix block. Retry once on rare boundary skew.
    if (endpoint_meter) {
        float ep = 0.0f;
        if (SUCCEEDED(endpoint_meter->GetPeakValue(&ep))) {
            out_endpoint_peak = ep;
        }
        if (self_meter) {
            float sp = 0.0f;
            if (SUCCEEDED(self_meter->GetPeakValue(&sp))) {
                out_self_peak = sp;
            }
            if (out_endpoint_peak >= 0.0f && out_self_peak > ExternalAudioEvaluator::k_peak_threshold &&
                std::fabs(out_endpoint_peak - out_self_peak) > ExternalAudioEvaluator::k_endpoint_match_eps) {
                float ep2 = 0.0f;
                float sp2 = 0.0f;
                if (SUCCEEDED(endpoint_meter->GetPeakValue(&ep2)) && SUCCEEDED(self_meter->GetPeakValue(&sp2))) {
                    out_endpoint_peak = ep2;
                    out_self_peak = sp2;
                }
            }
        }
    }
}

} // namespace

bool ExternalAudioEvaluator::evaluate(float self_peak, float endpoint_peak,
                                      std::span<const ExternalSessionSample> others, double now_secs) {
    // 1. Collect currently active non-ignored external sessions.
    std::vector<uint32_t> active_pids;
    bool all_active_could_be_echo = (self_peak > k_peak_threshold);

    for (const auto& s : others) {
        if (s.pid == 0u || m_ignored_loopback_pids.contains(s.pid)) {
            continue;
        }
        if (s.peak > k_peak_threshold) {
            active_pids.push_back(s.pid);
            if (self_peak <= k_peak_threshold || s.peak > self_peak * 1.25f + 0.015f) {
                all_active_could_be_echo = false;
            }
        }
    }

    // 2. Endpoint mix conservation (zero hardcoded process names):
    // When our own audio is playing and the default endpoint's master meter equals our own
    // session meter within epsilon, no other render stream contributed energy to the speaker mix.
    // Any other active session reporting a peak is therefore a read-only WASAPI loopback tap.
    const bool endpoint_matches_self =
        (self_peak > k_peak_threshold) && (endpoint_peak >= 0.0f) &&
        (std::fabs(endpoint_peak - self_peak) <= k_endpoint_match_eps);
    if (endpoint_matches_self && !m_muted) {
        return false;
    }

    // 3. Self-echo circuit breaker (fallback if an endpoint APO/DSP alters endpoint_peak vs self_peak):
    // If we muted because of suspect PID(s) and every suspect PID drops to silence as soon as we mute,
    // classify it as a loopback capture session after 2 cycles and unmute immediately.
    if (m_muted && !m_suspect_pids.empty() && self_peak <= k_peak_threshold) {
        bool any_suspect_still_active = false;
        for (const uint32_t spid : m_suspect_pids) {
            if (std::find(active_pids.begin(), active_pids.end(), spid) != active_pids.end()) {
                m_echo_strikes[spid] = 0u;
                any_suspect_still_active = true;
            }
        }
        if (!any_suspect_still_active) {
            bool all_suspects_now_ignored = true;
            for (const uint32_t spid : m_suspect_pids) {
                const uint32_t strikes = ++m_echo_strikes[spid];
                if (strikes >= 2u) {
                    if (m_ignored_loopback_pids.insert(spid).second) {
                        log::info("AudioMuteWatcher: ignoring loopback/echo WASAPI session (pid={})", spid);
                    }
                } else {
                    all_suspects_now_ignored = false;
                }
            }
            m_suspect_pids.clear();
            if (all_suspects_now_ignored && active_pids.empty()) {
                m_muted = false;
                return false;
            }
        } else {
            m_suspect_pids.clear();
        }
    }

    // 4. Standard mute + release hysteresis
    if (!active_pids.empty()) {
        m_last_active_secs = now_secs;
        if (!m_muted && all_active_could_be_echo) {
            m_suspect_pids = active_pids;
        } else if (!all_active_could_be_echo) {
            m_suspect_pids.clear();
            for (const uint32_t apid : active_pids) {
                m_echo_strikes[apid] = 0u;
            }
        }
        m_muted = true;
    } else if (m_muted) {
        if (now_secs - m_last_active_secs >= k_release_hysteresis_secs) {
            m_muted = false;
            m_suspect_pids.clear();
        }
    }

    return m_muted;
}

void ExternalAudioEvaluator::reset() noexcept {
    m_muted = false;
    m_last_active_secs = -100.0;
    m_suspect_pids.clear();
    m_echo_strikes.clear();
}

struct AudioMuteWatcher::Impl {
    MuteCallback callback;
    HANDLE stop_event = nullptr;
    std::atomic<bool> enabled{ true };
    std::atomic<bool> external_active{ false };
    std::jthread worker;

    void set_state_and_notify(bool next) {
        const bool prev = external_active.exchange(next, std::memory_order_acq_rel);
        if (prev != next) {
            log::info("AudioMuteWatcher: external audio {} -> {} wallpaper audio", next ? "detected" : "ended",
                      next ? "muting" : "unmuting");
            if (callback) {
                callback(next);
            }
        }
    }

    void run(std::stop_token st) {
        const HRESULT hr_co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        const bool com_owned = SUCCEEDED(hr_co);
        if (FAILED(hr_co) && hr_co != RPC_E_CHANGED_MODE) {
            log::warn("AudioMuteWatcher: CoInitializeEx failed (hr=0x{:08X})", static_cast<uint32_t>(hr_co));
            return;
        }

        const DWORD self_pid = GetCurrentProcessId();
        ComPtr<IMMDeviceEnumerator> enumerator;
        ExternalAudioEvaluator evaluator{};
        std::vector<ExternalSessionSample> others;
        others.reserve(16u);
        const auto start_tp = std::chrono::steady_clock::now();

        while (!st.stop_requested()) {
            if (!enabled.load(std::memory_order_acquire)) {
                evaluator.reset();
                set_state_and_notify(false);
            } else {
                if (!enumerator) {
                    const HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                                        __uuidof(IMMDeviceEnumerator),
                                                        reinterpret_cast<void**>(enumerator.put()));
                    if (FAILED(hr)) {
                        enumerator.reset();
                    }
                }

                float self_peak = 0.0f;
                float endpoint_peak = -1.0f;
                sample_wasapi_sessions(enumerator.get(), self_pid, self_peak, endpoint_peak, others);
                const double now_secs =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start_tp).count();
                const bool should_mute = evaluator.evaluate(self_peak, endpoint_peak, others, now_secs);
                if (enabled.load(std::memory_order_acquire)) {
                    set_state_and_notify(should_mute);
                } else {
                    evaluator.reset();
                    set_state_and_notify(false);
                }
            }

            if (WaitForSingleObject(stop_event, k_poll_interval_ms) == WAIT_OBJECT_0) {
                break;
            }
        }

        enumerator.reset();
        if (com_owned) {
            CoUninitialize();
        }
    }
};

AudioMuteWatcher::~AudioMuteWatcher() {
    stop();
}

VoidResult AudioMuteWatcher::start(MuteCallback callback, bool initial_enabled) {
    stop();

    auto* impl = new Impl{};
    impl->callback = std::move(callback);
    impl->enabled.store(initial_enabled, std::memory_order_release);
    impl->stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!impl->stop_event) {
        const DWORD err = GetLastError();
        delete impl;
        return make_error(ErrorCode::HostError, "AudioMuteWatcher: CreateEventW failed (Win32 error {})", err);
    }

    impl->worker = std::jthread([impl](std::stop_token st) { impl->run(st); });
    m_impl = impl;
    return {};
}

void AudioMuteWatcher::stop() {
    if (!m_impl) return;
    m_impl->worker.request_stop();
    if (m_impl->stop_event) {
        SetEvent(m_impl->stop_event);
    }
    if (m_impl->worker.joinable()) {
        m_impl->worker.join();
    }
    if (m_impl->stop_event) {
        CloseHandle(m_impl->stop_event);
        m_impl->stop_event = nullptr;
    }
    delete m_impl;
    m_impl = nullptr;
}

void AudioMuteWatcher::set_enabled(bool enabled) noexcept {
    if (!m_impl) return;
    m_impl->enabled.store(enabled, std::memory_order_release);
}

bool AudioMuteWatcher::is_external_audio_active() const noexcept {
    return m_impl ? m_impl->external_active.load(std::memory_order_acquire) : false;
}

} // namespace slw::host
