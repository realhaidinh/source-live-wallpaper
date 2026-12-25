#include "slw/host/desktop_host.hpp"
#include "slw/core/log.hpp"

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

constexpr UINT kMsgTrayIcon    = WM_APP + 1;
constexpr UINT kMsgTrayUpdate  = WM_APP + 2;
constexpr UINT kMsgTrayBalloon = WM_APP + 3;
constexpr UINT kMsgRequestQuit = WM_APP + 4;
constexpr UINT kMsgWakeMain    = WM_APP + 5;
constexpr UINT_PTR kTimerCheck = 42;
constexpr UINT kTimerMs        = 1000;
constexpr UINT kCmdPause       = 1001;
constexpr UINT kCmdReload      = 1002;
constexpr UINT kCmdExit        = 1003;
constexpr UINT kCmdSettings    = 1004;
constexpr wchar_t kClassName[] = L"SlwHiddenWatcherClass";

// GUID_CONSOLE_DISPLAY_STATE ({6fe69556-704a-47a0-8f24-c28d936fda47})
constexpr GUID kGuidConsoleDisplayState = {
    0x6fe69556, 0x704a, 0x47a0,
    { 0x8f, 0x24, 0xc2, 0x8d, 0x93, 0x6f, 0xda, 0x47 }
};

void CopyWideTrunc(wchar_t* dst, size_t dstCount, std::wstring_view src) noexcept {
    if (dstCount == 0) return;
    const size_t n = std::min(src.size(), dstCount - 1);
    if (n > 0) wmemcpy(dst, src.data(), n);
    dst[n] = L'\0';
}

} // namespace

struct TrayWatcherWindow::Impl {
    HWND hwnd = nullptr;
    UINT msgTaskbarCreated = 0;
    HPOWERNOTIFY powerNotify = nullptr;
    bool wtsRegistered = false;
    NOTIFYICONDATAW nid{};
    bool trayAdded = false;

    std::atomic<bool> paused{ false };
    std::mutex stateMutex;
    std::wstring reasonSuffix;
    bool hasPendingBalloon = false;
    std::wstring pendingBalloonTitle;
    std::wstring pendingBalloonMessage;
    bool pendingBalloonError = false;

    TrayCallbacks callbacks;

    void BuildTooltipLocked(wchar_t (&out)[128]) const {
        if (!paused.load(std::memory_order_acquire)) {
            wcscpy_s(out, L"Source Live Wallpaper");
        } else if (!reasonSuffix.empty()) {
            _snwprintf_s(out, _countof(out), _TRUNCATE, L"SLW (Paused: %ls)", reasonSuffix.c_str());
        } else {
            wcscpy_s(out, L"Source Live Wallpaper (Paused)");
        }
    }

    // Must ONLY be called on the Main (window-owning) thread!
    void AddOrRestoreTrayIcon() {
        nid = {};
        nid.cbSize = sizeof(NOTIFYICONDATAW);
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = kMsgTrayIcon;
        nid.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
        {
            std::scoped_lock lock(stateMutex);
            BuildTooltipLocked(nid.szTip);
        }
        trayAdded = Shell_NotifyIconW(NIM_ADD, &nid) == TRUE;
        if (!trayAdded) {
            log::Warn("Shell_NotifyIconW(NIM_ADD) failed (Win32 error {})", GetLastError());
        }
    }

    // Must ONLY be called on the Main thread!
    void ApplyTooltipOnMainThread() {
        if (!trayAdded) return;
        nid.uFlags = NIF_TIP;
        {
            std::scoped_lock lock(stateMutex);
            BuildTooltipLocked(nid.szTip);
        }
        Shell_NotifyIconW(NIM_MODIFY, &nid);
    }

    // Must ONLY be called on the Main thread!
    void ApplyBalloonOnMainThread() {
        if (!trayAdded) return;
        std::wstring title;
        std::wstring message;
        bool isError = false;
        {
            std::scoped_lock lock(stateMutex);
            if (!hasPendingBalloon) return;
            title = std::move(pendingBalloonTitle);
            message = std::move(pendingBalloonMessage);
            isError = pendingBalloonError;
            hasPendingBalloon = false;
        }
        nid.uFlags = NIF_INFO;
        nid.dwInfoFlags = isError ? NIIF_ERROR : NIIF_INFO;
        CopyWideTrunc(nid.szInfoTitle, _countof(nid.szInfoTitle), title);
        CopyWideTrunc(nid.szInfo, _countof(nid.szInfo), message);
        Shell_NotifyIconW(NIM_MODIFY, &nid);
    }

    // Must ONLY be called on the Main thread!
    void RemoveTrayIcon() {
        if (trayAdded) {
            Shell_NotifyIconW(NIM_DELETE, &nid);
            trayAdded = false;
        }
    }

    void ShowContextMenu() {
        HMENU menu = CreatePopupMenu();
        if (!menu) return;

        const bool isPaused = paused.load(std::memory_order_acquire);
        AppendMenuW(menu, MF_STRING, kCmdSettings, L"Settings...");
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING | (isPaused ? MF_CHECKED : 0), kCmdPause, L"Pause");
        AppendMenuW(menu, MF_STRING, kCmdReload, L"Reload Config");
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING, kCmdExit, L"Exit");

        POINT pt{};
        GetCursorPos(&pt);
        SetForegroundWindow(hwnd);
        TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_BOTTOMALIGN, pt.x, pt.y, 0, hwnd, nullptr);
        PostMessageW(hwnd, WM_NULL, 0, 0);
        DestroyMenu(menu);
    }

    LRESULT HandleMessage(UINT msg, WPARAM wParam, LPARAM lParam) {
        if (msg == msgTaskbarCreated && msgTaskbarCreated != 0) {
            log::Info("TaskbarCreated received; restoring tray icon");
            AddOrRestoreTrayIcon();
            if (callbacks.onTaskbarCreated) {
                callbacks.onTaskbarCreated();
            }
            return 0;
        }

        switch (msg) {
        case kMsgTrayIcon:
            if (lParam == WM_RBUTTONUP || lParam == WM_CONTEXTMENU) {
                ShowContextMenu();
            } else if (lParam == WM_LBUTTONDBLCLK) {
                if (callbacks.onPauseToggled) {
                    callbacks.onPauseToggled(!paused.load(std::memory_order_acquire));
                }
            }
            return 0;

        case kMsgTrayUpdate:
            ApplyTooltipOnMainThread();
            return 0;

        case kMsgTrayBalloon:
            ApplyBalloonOnMainThread();
            return 0;

        case kMsgRequestQuit:
            PostQuitMessage(static_cast<int>(wParam));
            return 0;

        case kMsgWakeMain:
            if (callbacks.onWake) callbacks.onWake();
            return 0;

        case WM_COMMAND:
            switch (LOWORD(wParam)) {
            case kCmdSettings:
                if (callbacks.onSettingsRequested) callbacks.onSettingsRequested();
                return 0;
            case kCmdPause:
                if (callbacks.onPauseToggled) {
                    callbacks.onPauseToggled(!paused.load(std::memory_order_acquire));
                }
                return 0;
            case kCmdReload:
                if (callbacks.onReloadRequested) callbacks.onReloadRequested();
                return 0;
            case kCmdExit:
                if (callbacks.onExitRequested) callbacks.onExitRequested();
                PostQuitMessage(0);
                return 0;
            }
            break;

        case WM_DISPLAYCHANGE:
            if (callbacks.onDisplayChanged) {
                callbacks.onDisplayChanged(LOWORD(lParam), HIWORD(lParam));
            }
            return 0;

        case WM_WTSSESSION_CHANGE:
            switch (wParam) {
            case WTS_SESSION_LOCK:
                if (callbacks.onSessionLockChanged) callbacks.onSessionLockChanged(true);
                break;
            case WTS_SESSION_UNLOCK:
                if (callbacks.onSessionLockChanged) callbacks.onSessionLockChanged(false);
                break;
            case WTS_CONSOLE_DISCONNECT:
            case WTS_REMOTE_DISCONNECT:
                if (callbacks.onSessionActiveChanged) callbacks.onSessionActiveChanged(false);
                break;
            case WTS_CONSOLE_CONNECT:
            case WTS_REMOTE_CONNECT:
                if (callbacks.onSessionActiveChanged) callbacks.onSessionActiveChanged(true);
                break;
            }
            return 0;

        case WM_POWERBROADCAST:
            switch (wParam) {
            case PBT_APMSUSPEND:
                if (callbacks.onSuspendChanged) callbacks.onSuspendChanged(true);
                return TRUE;
            case PBT_APMRESUMEAUTOMATIC:
            case PBT_APMRESUMESUSPEND:
                if (callbacks.onSuspendChanged) callbacks.onSuspendChanged(false);
                return TRUE;
            case PBT_APMPOWERSTATUSCHANGE:
                if (callbacks.onPowerStatusChanged) callbacks.onPowerStatusChanged();
                return TRUE;
            case PBT_POWERSETTINGCHANGE:
                if (lParam != 0) {
                    auto* pbs = reinterpret_cast<const POWERBROADCAST_SETTING*>(lParam);
                    if (pbs->PowerSetting == kGuidConsoleDisplayState &&
                        pbs->DataLength >= sizeof(DWORD)) {
                        const DWORD state = *reinterpret_cast<const DWORD*>(pbs->Data);
                        // 0 = off, 1 = on, 2 = dimmed
                        if (callbacks.onDisplayPowerChanged) {
                            callbacks.onDisplayPowerChanged(state != 0);
                        }
                    }
                }
                return TRUE;
            }
            break;

        case WM_TIMER:
            if (wParam == kTimerCheck && callbacks.onPeriodicCheck) {
                callbacks.onPeriodicCheck();
            }
            return 0;

        case WM_ENDSESSION:
            if (wParam) {
                if (callbacks.onEndSession) callbacks.onEndSession();
                else if (callbacks.onExitRequested) callbacks.onExitRequested();
            }
            return 0;

        case WM_DESTROY:
            KillTimer(hwnd, kTimerCheck);
            if (powerNotify) {
                UnregisterPowerSettingNotification(powerNotify);
                powerNotify = nullptr;
            }
            if (wtsRegistered) {
                WTSUnRegisterSessionNotification(hwnd);
                wtsRegistered = false;
            }
            RemoveTrayIcon();
            return 0;
        }

        return DefWindowProcW(hwnd, msg, wParam, lParam);
    }

    static LRESULT CALLBACK StaticWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
        Impl* self = nullptr;
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
            self = static_cast<Impl*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            self->hwnd = hwnd;
        } else {
            self = reinterpret_cast<Impl*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        return self ? self->HandleMessage(msg, wParam, lParam)
                    : DefWindowProcW(hwnd, msg, wParam, lParam);
    }
};

TrayWatcherWindow::~TrayWatcherWindow() {
    Destroy();
}

VoidResult TrayWatcherWindow::Create(TrayCallbacks callbacks) {
    Destroy();
    m_impl = new Impl();
    m_impl->callbacks = std::move(callbacks);
    m_impl->msgTaskbarCreated = RegisterWindowMessageW(L"TaskbarCreated");

    HINSTANCE hInst = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{ sizeof(WNDCLASSEXW) };
    wc.lpfnWndProc = &Impl::StaticWndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = kClassName;
    if (!RegisterClassExW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
        log::Warn("RegisterClassExW for watcher window failed (Win32 error {})", GetLastError());
    }

    // Top-level hidden window (NOT HWND_MESSAGE) so it receives TaskbarCreated, WM_DISPLAYCHANGE,
    // WM_WTSSESSION_CHANGE, and WM_POWERBROADCAST.
    HWND hwnd = CreateWindowExW(
        0, kClassName, L"SlwWatcher", WS_OVERLAPPED,
        0, 0, 0, 0, nullptr, nullptr, hInst, m_impl);

    if (!hwnd) {
        const DWORD err = GetLastError();
        delete m_impl;
        m_impl = nullptr;
        return MakeError(ErrorCode::HostError, "CreateWindowExW failed (Win32 error {})", err);
    }

    m_impl->wtsRegistered = WTSRegisterSessionNotification(hwnd, NOTIFY_FOR_THIS_SESSION) == TRUE;
    if (!m_impl->wtsRegistered) {
        log::Warn("WTSRegisterSessionNotification failed (Win32 error {})", GetLastError());
    }

    m_impl->powerNotify = RegisterPowerSettingNotification(
        hwnd, &kGuidConsoleDisplayState, DEVICE_NOTIFY_WINDOW_HANDLE);
    if (!m_impl->powerNotify) {
        log::Warn("RegisterPowerSettingNotification failed (Win32 error {})", GetLastError());
    }

    // Lightweight 1s timer as fallback for SHQueryUserNotificationState transitions.
    if (!SetTimer(hwnd, kTimerCheck, kTimerMs, nullptr)) {
        log::Warn("SetTimer(kTimerCheck) failed (Win32 error {})", GetLastError());
    }

    m_impl->AddOrRestoreTrayIcon();
    return {};
}

void TrayWatcherWindow::Destroy() {
    if (!m_impl) return;
    if (IsWindow(m_impl->hwnd)) {
        DestroyWindow(m_impl->hwnd);
    }
    delete m_impl;
    m_impl = nullptr;
}

void TrayWatcherWindow::SetPausedState(bool paused, std::wstring_view reasonText) {
    if (!m_impl) return;
    m_impl->paused.store(paused, std::memory_order_release);
    {
        std::scoped_lock lock(m_impl->stateMutex);
        m_impl->reasonSuffix.assign(reasonText);
    }
    // Marshal Shell_NotifyIconW onto the Main thread to avoid cross-thread IPC deadlocks.
    if (IsWindow(m_impl->hwnd)) {
        PostMessageW(m_impl->hwnd, kMsgTrayUpdate, 0, 0);
    }
}

void TrayWatcherWindow::ShowBalloon(std::wstring_view title, std::wstring_view message, bool isError) {
    if (!m_impl) return;
    {
        std::scoped_lock lock(m_impl->stateMutex);
        m_impl->pendingBalloonTitle.assign(title);
        m_impl->pendingBalloonMessage.assign(message);
        m_impl->pendingBalloonError = isError;
        m_impl->hasPendingBalloon = true;
    }
    if (IsWindow(m_impl->hwnd)) {
        PostMessageW(m_impl->hwnd, kMsgTrayBalloon, 0, 0);
    }
}

void TrayWatcherWindow::WakeMainThread() {
    if (!m_impl || !IsWindow(m_impl->hwnd)) return;
    PostMessageW(m_impl->hwnd, kMsgWakeMain, 0, 0);
}

void TrayWatcherWindow::RequestQuit(int exitCode) {
    if (!m_impl || !IsWindow(m_impl->hwnd)) return;
    PostMessageW(m_impl->hwnd, kMsgRequestQuit, static_cast<WPARAM>(exitCode), 0);
}

HWND TrayWatcherWindow::Hwnd() const noexcept {
    return m_impl ? m_impl->hwnd : nullptr;
}

int TrayWatcherWindow::RunMessageLoop() {
    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return static_cast<int>(msg.wParam);
}

void RestoreDesktopWallpaper() {
    SystemParametersInfoW(
        SPI_SETDESKWALLPAPER,
        0,
        nullptr,
        SPIF_UPDATEINIFILE | SPIF_SENDCHANGE);
}

} // namespace slw::host
