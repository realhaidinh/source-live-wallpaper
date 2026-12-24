#include "slw/host/desktop_host.hpp"
#include "slw/core/log.hpp"

#include <windows.h>
#include <shellapi.h>

namespace slw::host {

namespace {

constexpr UINT kMsgTrayIcon = WM_APP + 1;
constexpr UINT kCmdPause    = 1001;
constexpr UINT kCmdReload   = 1002;
constexpr UINT kCmdExit     = 1003;
constexpr wchar_t kClassName[] = L"SlwHiddenWatcherClass";

} // namespace

struct TrayWatcherWindow::Impl {
    HWND hwnd = nullptr;
    UINT msgTaskbarCreated = 0;
    NOTIFYICONDATAW nid{};
    bool trayAdded = false;
    bool paused = false;
    TrayCallbacks callbacks;

    void AddOrRestoreTrayIcon() {
        nid = {};
        nid.cbSize = sizeof(NOTIFYICONDATAW);
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = kMsgTrayIcon;
        nid.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
        wcscpy_s(nid.szTip, paused ? L"Source Live Wallpaper (Paused)" : L"Source Live Wallpaper");
        trayAdded = Shell_NotifyIconW(NIM_ADD, &nid) == TRUE;
    }

    void UpdateTrayTooltip() {
        if (!trayAdded) return;
        wcscpy_s(nid.szTip, paused ? L"Source Live Wallpaper (Paused)" : L"Source Live Wallpaper");
        Shell_NotifyIconW(NIM_MODIFY, &nid);
    }

    void RemoveTrayIcon() {
        if (trayAdded) {
            Shell_NotifyIconW(NIM_DELETE, &nid);
            trayAdded = false;
        }
    }

    void ShowContextMenu() {
        HMENU menu = CreatePopupMenu();
        if (!menu) return;

        AppendMenuW(menu, MF_STRING | (paused ? MF_CHECKED : 0), kCmdPause, L"Pause");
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
                paused = !paused;
                UpdateTrayTooltip();
                if (callbacks.onPauseToggled) callbacks.onPauseToggled(paused);
            }
            return 0;

        case WM_COMMAND:
            switch (LOWORD(wParam)) {
            case kCmdPause:
                paused = !paused;
                UpdateTrayTooltip();
                if (callbacks.onPauseToggled) callbacks.onPauseToggled(paused);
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

        case WM_ENDSESSION:
            if (wParam) {
                if (callbacks.onExitRequested) callbacks.onExitRequested();
            }
            return 0;

        case WM_DESTROY:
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
    RegisterClassExW(&wc);

    // Top-level hidden window (NOT HWND_MESSAGE) so it receives TaskbarCreated & WM_DISPLAYCHANGE.
    HWND hwnd = CreateWindowExW(
        0, kClassName, L"SlwWatcher", WS_OVERLAPPED,
        0, 0, 0, 0, nullptr, nullptr, hInst, m_impl);

    if (!hwnd) {
        DWORD err = GetLastError();
        delete m_impl;
        m_impl = nullptr;
        return MakeError(ErrorCode::HostError, "CreateWindowExW failed (Win32 error {})", err);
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

void TrayWatcherWindow::SetPausedState(bool paused) {
    if (!m_impl) return;
    m_impl->paused = paused;
    m_impl->UpdateTrayTooltip();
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
