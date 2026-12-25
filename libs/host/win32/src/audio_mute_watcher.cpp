#include "slw/host/audio_mute_watcher.hpp"

#include "slw/core/log.hpp"

#include <windows.h>

#include <audiopolicy.h>
#include <endpointvolume.h>
#include <mmdeviceapi.h>

#include <atomic>
#include <chrono>
#include <thread>

namespace slw::host {

namespace {

constexpr DWORD k_poll_interval_ms = 500u;
constexpr float k_peak_threshold = 0.001f;
constexpr auto k_release_hysteresis = std::chrono::milliseconds(1500);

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

bool query_external_audio_peak_active(IMMDeviceEnumerator* enumerator, DWORD self_pid) noexcept {
    if (!enumerator) return false;

    ComPtr<IMMDevice> device;
    if (FAILED(enumerator->GetDefaultAudioEndpoint(eRender, eMultimedia, device.put())) || !device) {
        return false;
    }

    ComPtr<IAudioSessionManager2> mgr;
    if (FAILED(device->Activate(__uuidof(IAudioSessionManager2), CLSCTX_ALL, nullptr,
                                reinterpret_cast<void**>(mgr.put()))) ||
        !mgr) {
        return false;
    }

    ComPtr<IAudioSessionEnumerator> session_enum;
    if (FAILED(mgr->GetSessionEnumerator(session_enum.put())) || !session_enum) {
        return false;
    }

    int count = 0;
    if (FAILED(session_enum->GetCount(&count)) || count <= 0) {
        return false;
    }

    for (int i = 0; i < count; ++i) {
        ComPtr<IAudioSessionControl> ctrl;
        if (FAILED(session_enum->GetSession(i, ctrl.put())) || !ctrl) {
            continue;
        }

        AudioSessionState state = AudioSessionStateInactive;
        if (FAILED(ctrl->GetState(&state)) || state != AudioSessionStateActive) {
            continue;
        }

        ComPtr<IAudioSessionControl2> ctrl2;
        if (SUCCEEDED(ctrl->QueryInterface(__uuidof(IAudioSessionControl2),
                                           reinterpret_cast<void**>(ctrl2.put()))) &&
            ctrl2) {
            DWORD pid = 0u;
            if (SUCCEEDED(ctrl2->GetProcessId(&pid)) && pid == self_pid) {
                continue; // Ignore our own daemon process
            }
        }

        ComPtr<IAudioMeterInformation> meter;
        if (SUCCEEDED(ctrl->QueryInterface(__uuidof(IAudioMeterInformation),
                                           reinterpret_cast<void**>(meter.put()))) &&
            meter) {
            float peak = 0.0f;
            if (SUCCEEDED(meter->GetPeakValue(&peak)) && peak > k_peak_threshold) {
                return true;
            }
        }
    }

    return false;
}

} // namespace

struct AudioMuteWatcher::Impl {
    MuteCallback callback;
    HANDLE stop_event = nullptr;
    std::atomic<bool> enabled{ true };
    std::atomic<bool> external_active{ false };
    std::jthread worker;

    void set_state_and_notify(bool next) {
        const bool prev = external_active.exchange(next, std::memory_order_acq_rel);
        if (prev != next && callback) {
            callback(next);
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
        auto last_active_time = std::chrono::steady_clock::now() - k_release_hysteresis;

        while (!st.stop_requested()) {
            if (!enabled.load(std::memory_order_acquire)) {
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

                const bool active_now = query_external_audio_peak_active(enumerator.get(), self_pid);
                const auto now = std::chrono::steady_clock::now();
                if (active_now) {
                    last_active_time = now;
                    set_state_and_notify(true);
                } else if (external_active.load(std::memory_order_acquire)) {
                    if (now - last_active_time >= k_release_hysteresis) {
                        set_state_and_notify(false);
                    }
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

VoidResult AudioMuteWatcher::start(MuteCallback callback) {
    stop();

    auto* impl = new Impl{};
    impl->callback = std::move(callback);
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
