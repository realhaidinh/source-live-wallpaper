#include "slw/host/desktop_host.hpp"
#include "slw/core/log.hpp"

#include <windows.h>

#include <algorithm>
#include <cstdlib>

namespace slw::host {

namespace {

constexpr wchar_t kWallpaperClassName[] = L"SlwWallpaperSurfaceClass";
constexpr UINT kMsgSpawnWorkerW = 0x052Cu;

struct ShellSearchResult {
    HWND shellViewHost = nullptr;
    HWND defView = nullptr;
    HWND workerWBehindIcons = nullptr;
    bool raisedDesktop = false;
};

BOOL CALLBACK EnumFindShellViewProc(HWND hwnd, LPARAM lParam) {
    HWND defView = FindWindowExW(hwnd, nullptr, L"SHELLDLL_DefView", nullptr);
    if (defView != nullptr) {
        auto* out = reinterpret_cast<ShellSearchResult*>(lParam);
        out->shellViewHost = hwnd;
        out->defView = defView;
        // Classic Desktop: top-level WorkerW directly after the window hosting SHELLDLL_DefView.
        out->workerWBehindIcons = FindWindowExW(nullptr, hwnd, L"WorkerW", nullptr);
        return FALSE;
    }
    return TRUE;
}

LRESULT CALLBACK WallpaperWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_ERASEBKGND:
        return 1; // Vulkan swapchain owns the full client area.
    case WM_MOUSEACTIVATE:
        return MA_NOACTIVATE;
    case WM_NCHITTEST:
        return HTTRANSPARENT; // Clicks pass through to desktop icons/context menu.
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

bool EnsureWallpaperClassRegistered(HINSTANCE hInst) {
    WNDCLASSEXW existing{};
    existing.cbSize = sizeof(existing);
    if (GetClassInfoExW(hInst, kWallpaperClassName, &existing)) {
        return true;
    }
    WNDCLASSEXW wc{ sizeof(WNDCLASSEXW) };
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = &WallpaperWndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = kWallpaperClassName;
    return RegisterClassExW(&wc) != 0;
}

MonitorRect QueryPrimaryMonitorRect() {
    POINT origin{ 0, 0 };
    HMONITOR mon = MonitorFromPoint(origin, MONITOR_DEFAULTTOPRIMARY);
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(mon, &mi)) {
        return MonitorRect{ 0, 0, static_cast<uint32_t>(GetSystemMetrics(SM_CXSCREEN)),
                            static_cast<uint32_t>(GetSystemMetrics(SM_CYSCREEN)) };
    }
    const int32_t w = std::max<int32_t>(0, mi.rcMonitor.right - mi.rcMonitor.left);
    const int32_t h = std::max<int32_t>(0, mi.rcMonitor.bottom - mi.rcMonitor.top);
    return MonitorRect{
        mi.rcMonitor.left,
        mi.rcMonitor.top,
        static_cast<uint32_t>(w),
        static_cast<uint32_t>(h),
    };
}

class Win32DesktopHost final : public IDesktopHost {
public:
    ~Win32DesktopHost() override { Detach(); }

    VoidResult AttachPrimaryMonitor() override {
        Detach();

        const uint32_t build = QueryWindowsBuildNumber();
        HWND progman = FindWindowW(L"Progman", nullptr);
        if (!progman) {
            return MakeError(ErrorCode::HostError, "Progman window not found (Explorer not running?)");
        }

        // Trigger Explorer to spawn the desktop WorkerW hierarchy (Spec v3.1 Section 5.1).
        DWORD_PTR msgResult = 0;
        SendMessageTimeoutW(progman, kMsgSpawnWorkerW, 0xD, 0x1,
                            SMTO_NORMAL | SMTO_ABORTIFHUNG, 1000, &msgResult);

        const LONG_PTR progmanExStyle = GetWindowLongPtrW(progman, GWL_EXSTYLE);
        const bool isRaised = (progmanExStyle & WS_EX_NOREDIRECTIONBITMAP) != 0;

        ShellSearchResult search{};
        search.raisedDesktop = isRaised;

        if (isRaised) {
            search.defView = FindWindowExW(progman, nullptr, L"SHELLDLL_DefView", nullptr);
            search.shellViewHost = progman;
        }
        if (!search.defView) {
            EnumWindows(&EnumFindShellViewProc, reinterpret_cast<LPARAM>(&search));
        }

        HWND parentHwnd = nullptr;
        DWORD exStyle = WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT;
        HWND insertAfter = HWND_TOP;

        if (isRaised && search.defView != nullptr) {
            // Windows 11 24H2+ Raised Desktop:
            // WS_CHILD | WS_EX_LAYERED (alpha 255) child of Progman, directly behind SHELLDLL_DefView.
            m_mode = DesktopMode::RaisedProgman;
            parentHwnd = progman;
            exStyle |= WS_EX_LAYERED;
            insertAfter = search.defView;
        } else {
            // Classic Desktop: child of top-level WorkerW behind the window hosting SHELLDLL_DefView.
            if (!search.workerWBehindIcons) {
                SendMessageTimeoutW(progman, kMsgSpawnWorkerW, 0, 0,
                                    SMTO_NORMAL | SMTO_ABORTIFHUNG, 1000, &msgResult);
                EnumWindows(&EnumFindShellViewProc, reinterpret_cast<LPARAM>(&search));
            }
            if (!search.workerWBehindIcons) {
                return MakeError(
                    ErrorCode::HostError,
                    "Unable to locate desktop WorkerW behind SHELLDLL_DefView (build={}, raised={})",
                    build, isRaised);
            }
            m_mode = DesktopMode::ClassicWorkerW;
            parentHwnd = search.workerWBehindIcons;
        }

        HINSTANCE hInst = GetModuleHandleW(nullptr);
        if (!EnsureWallpaperClassRegistered(hInst)) {
            return MakeError(ErrorCode::HostError, "RegisterClassExW failed for wallpaper surface");
        }

        m_primaryRect = QueryPrimaryMonitorRect();
        if (m_primaryRect.width == 0 || m_primaryRect.height == 0) {
            return MakeError(ErrorCode::HostError, "Primary monitor reported zero dimensions");
        }

        RECT mapped{
            m_primaryRect.x,
            m_primaryRect.y,
            m_primaryRect.x + static_cast<LONG>(m_primaryRect.width),
            m_primaryRect.y + static_cast<LONG>(m_primaryRect.height),
        };
        MapWindowPoints(nullptr, parentHwnd, reinterpret_cast<LPPOINT>(&mapped), 2);

        const int localX = mapped.left;
        const int localY = mapped.top;
        const int localW = static_cast<int>(m_primaryRect.width);
        const int localH = static_cast<int>(m_primaryRect.height);

        HWND hwnd = CreateWindowExW(
            exStyle,
            kWallpaperClassName,
            L"SlwWallpaperSurface",
            WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_CLIPCHILDREN,
            localX, localY, localW, localH,
            parentHwnd,
            nullptr,
            hInst,
            nullptr);

        if (!hwnd) {
            const DWORD err = GetLastError();
            return MakeError(ErrorCode::HostError, "CreateWindowExW for wallpaper failed (Win32 error {})", err);
        }

        if (m_mode == DesktopMode::RaisedProgman) {
            if (!SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA)) {
                log::Warn("SetLayeredWindowAttributes failed (Win32 error {})", GetLastError());
            }
        }

        if (!SetWindowPos(hwnd, insertAfter, localX, localY, localW, localH,
                          SWP_NOACTIVATE | SWP_SHOWWINDOW)) {
            log::Warn("SetWindowPos during attach failed (Win32 error {})", GetLastError());
        }

        m_parentHwnd = parentHwnd;
        m_hwnd = hwnd;

        log::Info("Desktop host attached: mode={} (build={}, progman_ex=0x{:X}), primary={}x{} at ({},{}), local=({},{})",
                  DesktopModeName(m_mode), build, static_cast<unsigned long long>(progmanExStyle),
                  m_primaryRect.width, m_primaryRect.height, m_primaryRect.x, m_primaryRect.y,
                  localX, localY);
        return {};
    }

    VoidResult UpdateBounds() override {
        if (!m_hwnd || !IsWindow(m_hwnd) || !m_parentHwnd || !IsWindow(m_parentHwnd)) {
            return MakeError(ErrorCode::HostError, "Desktop host window invalid during UpdateBounds");
        }

        m_primaryRect = QueryPrimaryMonitorRect();
        if (m_primaryRect.width == 0 || m_primaryRect.height == 0) {
            return {};
        }

        RECT mapped{
            m_primaryRect.x,
            m_primaryRect.y,
            m_primaryRect.x + static_cast<LONG>(m_primaryRect.width),
            m_primaryRect.y + static_cast<LONG>(m_primaryRect.height),
        };
        MapWindowPoints(nullptr, m_parentHwnd, reinterpret_cast<LPPOINT>(&mapped), 2);

        HWND insertAfter = HWND_TOP;
        if (m_mode == DesktopMode::RaisedProgman) {
            HWND defView = FindWindowExW(m_parentHwnd, nullptr, L"SHELLDLL_DefView", nullptr);
            if (defView) insertAfter = defView;
        }

        if (!SetWindowPos(m_hwnd, insertAfter,
                          mapped.left, mapped.top,
                          static_cast<int>(m_primaryRect.width),
                          static_cast<int>(m_primaryRect.height),
                          SWP_NOACTIVATE | SWP_SHOWWINDOW)) {
            log::Warn("SetWindowPos during UpdateBounds failed (Win32 error {})", GetLastError());
        }

        log::Info("Desktop host bounds updated: {}x{} at screen ({},{})",
                  m_primaryRect.width, m_primaryRect.height, m_primaryRect.x, m_primaryRect.y);
        return {};
    }

    void Detach() override {
        if (!m_hwnd) return;
        const bool wasValid = IsWindow(m_hwnd) != FALSE;
        if (wasValid) {
            ShowWindow(m_hwnd, SW_HIDE);
            // Clear WS_CHILD and set WS_POPUP before unparenting per MSDN SetParent guidance.
            LONG_PTR style = GetWindowLongPtrW(m_hwnd, GWL_STYLE);
            style = (style & ~WS_CHILD) | WS_POPUP;
            SetWindowLongPtrW(m_hwnd, GWL_STYLE, style);
            SetParent(m_hwnd, nullptr);
            DestroyWindow(m_hwnd);
        }
        m_hwnd = nullptr;
        m_parentHwnd = nullptr;
        m_primaryRect = {};
        if (wasValid) {
            RestoreDesktopWallpaper();
            log::Info("Desktop host detached and original wallpaper restored");
        }
    }

    HWND WallpaperHwnd() const noexcept override { return m_hwnd; }
    MonitorRect PrimaryMonitorScreenRect() const noexcept override { return m_primaryRect; }
    DesktopMode Mode() const noexcept override { return m_mode; }

private:
    HWND m_parentHwnd = nullptr;
    HWND m_hwnd = nullptr;
    MonitorRect m_primaryRect{};
    DesktopMode m_mode = DesktopMode::ClassicWorkerW;
};

} // namespace

std::unique_ptr<IDesktopHost> CreateWin32DesktopHost() {
    return std::make_unique<Win32DesktopHost>();
}

uint32_t QueryWindowsBuildNumber() noexcept {
    wchar_t buf[32]{};
    DWORD bufSize = sizeof(buf);
    const LSTATUS status = RegGetValueW(
        HKEY_LOCAL_MACHINE,
        L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion",
        L"CurrentBuildNumber",
        RRF_RT_REG_SZ,
        nullptr,
        buf,
        &bufSize);
    if (status != ERROR_SUCCESS) return 0;
    return static_cast<uint32_t>(wcstoul(buf, nullptr, 10));
}

} // namespace slw::host
