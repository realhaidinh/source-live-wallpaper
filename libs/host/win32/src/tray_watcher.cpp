#include "slw/core/log.hpp"
#include "slw/host/desktop_host.hpp"

#include <windows.h>

#include <shellapi.h>
#include <wtsapi32.h>

#include <algorithm>
#include <atomic>
#include <cwchar>
#include <mutex>
#include <string>

namespace slw::host {

namespace {

constexpr UINT k_msg_tray_icon = WM_APP + 1;
constexpr UINT k_msg_tray_update = WM_APP + 2;
constexpr UINT k_msg_tray_balloon = WM_APP + 3;
constexpr UINT k_msg_request_quit = WM_APP + 4;
constexpr UINT k_msg_wake_main = WM_APP + 5;
constexpr UINT_PTR k_timer_check = 42;
constexpr UINT k_timer_ms = 1000;
constexpr UINT k_cmd_pause = 1001;
constexpr UINT k_cmd_reload = 1002;
constexpr UINT k_cmd_exit = 1003;
constexpr UINT k_cmd_settings = 1004;
constexpr UINT k_cmd_mute_audio = 1005;
constexpr wchar_t k_class_name[] = L"SlwHiddenWatcherClass";

// GUID_CONSOLE_DISPLAY_STATE ({6fe69556-704a-47a0-8f24-c28d936fda47})
constexpr GUID k_guid_console_display_state = {
    0x6fe69556, 0x704a, 0x47a0, { 0x8f, 0x24, 0xc2, 0x8d, 0x93, 0x6f, 0xda, 0x47 }
};

void copy_wide_trunc(wchar_t* dst, size_t dst_count, std::wstring_view src) noexcept {
    if (dst_count == 0) return;
    const size_t n = std::min(src.size(), dst_count - 1);
    if (n > 0) wmemcpy(dst, src.data(), n);
    dst[n] = L'\0';
}

} // namespace

struct TrayWatcherWindow::Impl {
    HWND hwnd = nullptr;
    UINT msg_taskbar_created = 0;
    HPOWERNOTIFY power_notify = nullptr;
    bool wts_registered = false;
    NOTIFYICONDATAW nid{};
    bool tray_added = false;

    std::atomic<bool> paused{ false };
    std::atomic<bool> audio_muted{ false };
    std::mutex state_mutex;
    std::wstring reason_suffix;
    bool has_pending_balloon = false;
    std::wstring pending_balloon_title;
    std::wstring pending_balloon_message;
    bool pending_balloon_error = false;

    TrayCallbacks callbacks;

    void build_tooltip_locked(wchar_t (&out)[128]) const {
        if (!paused.load(std::memory_order_acquire)) {
            wcscpy_s(out, L"Source Live Wallpaper");
        } else if (!reason_suffix.empty()) {
            _snwprintf_s(out, _countof(out), _TRUNCATE, L"SLW (Paused: %ls)", reason_suffix.c_str());
        } else {
            wcscpy_s(out, L"Source Live Wallpaper (Paused)");
        }
    }

    // Must ONLY be called on the Main (window-owning) thread!
    void add_or_restore_tray_icon() {
        nid = {};
        nid.cbSize = sizeof(NOTIFYICONDATAW);
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = k_msg_tray_icon;
        nid.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
        {
            std::scoped_lock lock(state_mutex);
            build_tooltip_locked(nid.szTip);
        }
        tray_added = Shell_NotifyIconW(NIM_ADD, &nid) == TRUE;
        if (!tray_added) {
            log::warn("Shell_NotifyIconW(NIM_ADD) failed (Win32 error {})", GetLastError());
        }
    }

    // Must ONLY be called on the Main thread!
    void apply_tooltip_on_main_thread() {
        if (!tray_added) return;
        nid.uFlags = NIF_TIP;
        {
            std::scoped_lock lock(state_mutex);
            build_tooltip_locked(nid.szTip);
        }
        Shell_NotifyIconW(NIM_MODIFY, &nid);
    }

    // Must ONLY be called on the Main thread!
    void apply_balloon_on_main_thread() {
        if (!tray_added) return;
        std::wstring title;
        std::wstring message;
        bool is_error = false;
        {
            std::scoped_lock lock(state_mutex);
            if (!has_pending_balloon) return;
            title = std::move(pending_balloon_title);
            message = std::move(pending_balloon_message);
            is_error = pending_balloon_error;
            has_pending_balloon = false;
        }
        nid.uFlags = NIF_INFO;
        nid.dwInfoFlags = is_error ? NIIF_ERROR : NIIF_INFO;
        copy_wide_trunc(nid.szInfoTitle, _countof(nid.szInfoTitle), title);
        copy_wide_trunc(nid.szInfo, _countof(nid.szInfo), message);
        Shell_NotifyIconW(NIM_MODIFY, &nid);
    }

    // Must ONLY be called on the Main thread!
    void remove_tray_icon() {
        if (tray_added) {
            Shell_NotifyIconW(NIM_DELETE, &nid);
            tray_added = false;
        }
    }

    void show_context_menu() {
        HMENU menu = CreatePopupMenu();
        if (!menu) return;

        const bool is_paused = paused.load(std::memory_order_acquire);
        const bool is_muted = audio_muted.load(std::memory_order_acquire);
        AppendMenuW(menu, MF_STRING, k_cmd_settings, L"Settings...");
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING | (is_paused ? MF_CHECKED : 0), k_cmd_pause, L"Pause");
        AppendMenuW(menu, MF_STRING | (is_muted ? MF_CHECKED : 0), k_cmd_mute_audio, L"Mute Audio");
        AppendMenuW(menu, MF_STRING, k_cmd_reload, L"Reload Config");
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING, k_cmd_exit, L"Exit");

        POINT pt{};
        GetCursorPos(&pt);
        SetForegroundWindow(hwnd);
        TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_BOTTOMALIGN, pt.x, pt.y, 0, hwnd, nullptr);
        PostMessageW(hwnd, WM_NULL, 0, 0);
        DestroyMenu(menu);
    }

    LRESULT handle_message(UINT msg, WPARAM w_param, LPARAM l_param) {
        if (msg == msg_taskbar_created && msg_taskbar_created != 0) {
            log::info("TaskbarCreated received; restoring tray icon");
            add_or_restore_tray_icon();
            if (callbacks.on_taskbar_created) {
                callbacks.on_taskbar_created();
            }
            return 0;
        }

        switch (msg) {
        case k_msg_tray_icon:
            if (l_param == WM_RBUTTONUP || l_param == WM_CONTEXTMENU) {
                show_context_menu();
            } else if (l_param == WM_LBUTTONDBLCLK) {
                if (callbacks.on_pause_toggled) {
                    callbacks.on_pause_toggled(!paused.load(std::memory_order_acquire));
                }
            }
            return 0;

        case k_msg_tray_update:
            apply_tooltip_on_main_thread();
            return 0;

        case k_msg_tray_balloon:
            apply_balloon_on_main_thread();
            return 0;

        case k_msg_request_quit:
            PostQuitMessage(static_cast<int>(w_param));
            return 0;

        case k_msg_wake_main:
            if (callbacks.on_wake) callbacks.on_wake();
            return 0;

        case WM_COMMAND:
            switch (LOWORD(w_param)) {
            case k_cmd_settings:
                if (callbacks.on_settings_requested) callbacks.on_settings_requested();
                return 0;
            case k_cmd_pause:
                if (callbacks.on_pause_toggled) {
                    callbacks.on_pause_toggled(!paused.load(std::memory_order_acquire));
                }
                return 0;
            case k_cmd_mute_audio:
                if (callbacks.on_audio_mute_toggled) {
                    callbacks.on_audio_mute_toggled(!audio_muted.load(std::memory_order_acquire));
                }
                return 0;
            case k_cmd_reload:
                if (callbacks.on_reload_requested) callbacks.on_reload_requested();
                return 0;
            case k_cmd_exit:
                if (callbacks.on_exit_requested) callbacks.on_exit_requested();
                PostQuitMessage(0);
                return 0;
            }
            break;

        case WM_DISPLAYCHANGE:
            if (callbacks.on_display_changed) {
                callbacks.on_display_changed(LOWORD(l_param), HIWORD(l_param));
            }
            return 0;

        case WM_WTSSESSION_CHANGE:
            switch (w_param) {
            case WTS_SESSION_LOCK:
                if (callbacks.on_session_lock_changed) callbacks.on_session_lock_changed(true);
                break;
            case WTS_SESSION_UNLOCK:
                if (callbacks.on_session_lock_changed) callbacks.on_session_lock_changed(false);
                break;
            case WTS_CONSOLE_DISCONNECT:
            case WTS_REMOTE_DISCONNECT:
                if (callbacks.on_session_active_changed) callbacks.on_session_active_changed(false);
                break;
            case WTS_CONSOLE_CONNECT:
            case WTS_REMOTE_CONNECT:
                if (callbacks.on_session_active_changed) callbacks.on_session_active_changed(true);
                break;
            }
            return 0;

        case WM_POWERBROADCAST:
            switch (w_param) {
            case PBT_APMSUSPEND:
                if (callbacks.on_suspend_changed) callbacks.on_suspend_changed(true);
                return TRUE;
            case PBT_APMRESUMEAUTOMATIC:
            case PBT_APMRESUMESUSPEND:
                if (callbacks.on_suspend_changed) callbacks.on_suspend_changed(false);
                return TRUE;
            case PBT_APMPOWERSTATUSCHANGE:
                if (callbacks.on_power_status_changed) callbacks.on_power_status_changed();
                return TRUE;
            case PBT_POWERSETTINGCHANGE:
                if (l_param != 0) {
                    auto* pbs = reinterpret_cast<const POWERBROADCAST_SETTING*>(l_param);
                    if (pbs->PowerSetting == k_guid_console_display_state && pbs->DataLength >= sizeof(DWORD)) {
                        const DWORD state = *reinterpret_cast<const DWORD*>(pbs->Data);
                        // 0 = off, 1 = on, 2 = dimmed
                        if (callbacks.on_display_power_changed) {
                            callbacks.on_display_power_changed(state != 0);
                        }
                    }
                }
                return TRUE;
            }
            break;

        case WM_TIMER:
            if (w_param == k_timer_check && callbacks.on_periodic_check) {
                callbacks.on_periodic_check();
            }
            return 0;

        case WM_INPUT:
            if (callbacks.on_raw_input) {
                callbacks.on_raw_input(l_param);
            }
            return 0;

        case WM_ENDSESSION:
            if (w_param) {
                if (callbacks.on_end_session)
                    callbacks.on_end_session();
                else if (callbacks.on_exit_requested)
                    callbacks.on_exit_requested();
            }
            return 0;

        case WM_DESTROY:
            KillTimer(hwnd, k_timer_check);
            if (power_notify) {
                UnregisterPowerSettingNotification(power_notify);
                power_notify = nullptr;
            }
            if (wts_registered) {
                WTSUnRegisterSessionNotification(hwnd);
                wts_registered = false;
            }
            remove_tray_icon();
            return 0;
        }

        return DefWindowProcW(hwnd, msg, w_param, l_param);
    }

    static LRESULT CALLBACK static_wnd_proc(HWND hwnd, UINT msg, WPARAM w_param, LPARAM l_param) {
        Impl* self = nullptr;
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(l_param);
            self = static_cast<Impl*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            self->hwnd = hwnd;
        } else {
            self = reinterpret_cast<Impl*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        return self ? self->handle_message(msg, w_param, l_param) : DefWindowProcW(hwnd, msg, w_param, l_param);
    }
};

TrayWatcherWindow::~TrayWatcherWindow() {
    destroy();
}

VoidResult TrayWatcherWindow::create(TrayCallbacks callbacks) {
    destroy();
    m_impl = new Impl();
    m_impl->callbacks = std::move(callbacks);
    m_impl->msg_taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");

    HINSTANCE h_inst = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{ sizeof(WNDCLASSEXW) };
    wc.lpfnWndProc = &Impl::static_wnd_proc;
    wc.hInstance = h_inst;
    wc.lpszClassName = k_class_name;
    if (!RegisterClassExW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
        log::warn("RegisterClassExW for watcher window failed (Win32 error {})", GetLastError());
    }

    // Top-level hidden window (NOT HWND_MESSAGE) so it receives TaskbarCreated, WM_DISPLAYCHANGE,
    // WM_WTSSESSION_CHANGE, and WM_POWERBROADCAST.
    HWND hwnd =
        CreateWindowExW(0, k_class_name, L"SlwWatcher", WS_OVERLAPPED, 0, 0, 0, 0, nullptr, nullptr, h_inst, m_impl);

    if (!hwnd) {
        const DWORD err = GetLastError();
        delete m_impl;
        m_impl = nullptr;
        return make_error(ErrorCode::HostError, "CreateWindowExW failed (Win32 error {})", err);
    }

    m_impl->wts_registered = WTSRegisterSessionNotification(hwnd, NOTIFY_FOR_THIS_SESSION) == TRUE;
    if (!m_impl->wts_registered) {
        log::warn("WTSRegisterSessionNotification failed (Win32 error {})", GetLastError());
    }

    m_impl->power_notify =
        RegisterPowerSettingNotification(hwnd, &k_guid_console_display_state, DEVICE_NOTIFY_WINDOW_HANDLE);
    if (!m_impl->power_notify) {
        log::warn("RegisterPowerSettingNotification failed (Win32 error {})", GetLastError());
    }

    // Lightweight 1s timer as fallback for SHQueryUserNotificationState transitions.
    if (!SetTimer(hwnd, k_timer_check, k_timer_ms, nullptr)) {
        log::warn("SetTimer(k_timer_check) failed (Win32 error {})", GetLastError());
    }

    m_impl->add_or_restore_tray_icon();
    return {};
}

void TrayWatcherWindow::destroy() {
    if (!m_impl) return;
    if (IsWindow(m_impl->hwnd)) {
        DestroyWindow(m_impl->hwnd);
    }
    delete m_impl;
    m_impl = nullptr;
}

void TrayWatcherWindow::set_paused_state(bool paused, std::wstring_view reason_text) {
    if (!m_impl) return;
    m_impl->paused.store(paused, std::memory_order_release);
    {
        std::scoped_lock lock(m_impl->state_mutex);
        m_impl->reason_suffix.assign(reason_text);
    }
    // Marshal Shell_NotifyIconW onto the Main thread to avoid cross-thread IPC deadlocks.
    if (IsWindow(m_impl->hwnd)) {
        PostMessageW(m_impl->hwnd, k_msg_tray_update, 0, 0);
    }
}

void TrayWatcherWindow::set_audio_muted_state(bool muted) {
    if (!m_impl) return;
    m_impl->audio_muted.store(muted, std::memory_order_release);
}

void TrayWatcherWindow::show_balloon(std::wstring_view title, std::wstring_view message, bool is_error) {
    if (!m_impl) return;
    {
        std::scoped_lock lock(m_impl->state_mutex);
        m_impl->pending_balloon_title.assign(title);
        m_impl->pending_balloon_message.assign(message);
        m_impl->pending_balloon_error = is_error;
        m_impl->has_pending_balloon = true;
    }
    if (IsWindow(m_impl->hwnd)) {
        PostMessageW(m_impl->hwnd, k_msg_tray_balloon, 0, 0);
    }
}

void TrayWatcherWindow::wake_main_thread() {
    if (!m_impl || !IsWindow(m_impl->hwnd)) return;
    PostMessageW(m_impl->hwnd, k_msg_wake_main, 0, 0);
}

void TrayWatcherWindow::request_quit(int exit_code) {
    if (!m_impl || !IsWindow(m_impl->hwnd)) return;
    PostMessageW(m_impl->hwnd, k_msg_request_quit, static_cast<WPARAM>(exit_code), 0);
}

HWND TrayWatcherWindow::hwnd() const noexcept {
    return m_impl ? m_impl->hwnd : nullptr;
}

int TrayWatcherWindow::run_message_loop() {
    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return static_cast<int>(msg.wParam);
}

void restore_desktop_wallpaper() {
    SystemParametersInfoW(SPI_SETDESKWALLPAPER, 0, nullptr, SPIF_UPDATEINIFILE | SPIF_SENDCHANGE);
}

} // namespace slw::host
