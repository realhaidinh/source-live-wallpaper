#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"
#include "slw/host/desktop_host.hpp"

#include <windows.h>

#include <algorithm>
#include <cwchar>
#include <format>
#include <string>
#include <vector>

namespace slw::host {

namespace {

constexpr wchar_t k_wallpaper_class_name[] = L"SlwWallpaperSurfaceClass";
constexpr UINT k_msg_spawn_worker_w = 0x052Cu;

struct ShellSearchResult {
    HWND shell_view_host = nullptr;
    HWND def_view = nullptr;
    HWND worker_w_behind_icons = nullptr;
    bool raised_desktop = false;
};

BOOL CALLBACK enum_find_shell_view_proc(HWND hwnd, LPARAM l_param) {
    HWND def_view = FindWindowExW(hwnd, nullptr, L"SHELLDLL_DefView", nullptr);
    if (def_view != nullptr) {
        auto* out = reinterpret_cast<ShellSearchResult*>(l_param);
        out->shell_view_host = hwnd;
        out->def_view = def_view;
        // Classic Desktop: top-level WorkerW directly after the window hosting SHELLDLL_DefView.
        out->worker_w_behind_icons = FindWindowExW(nullptr, hwnd, L"WorkerW", nullptr);
        return FALSE;
    }
    return TRUE;
}

LRESULT CALLBACK wallpaper_wnd_proc(HWND hwnd, UINT msg, WPARAM w_param, LPARAM l_param) {
    switch (msg) {
    case WM_ERASEBKGND:
        return 1; // Vulkan swapchain owns the full client area.
    case WM_MOUSEACTIVATE:
        return MA_NOACTIVATE;
    case WM_NCHITTEST:
        return HTTRANSPARENT; // Clicks pass through to desktop icons/context menu.
    }
    return DefWindowProcW(hwnd, msg, w_param, l_param);
}

bool ensure_wallpaper_class_registered(HINSTANCE h_inst) {
    WNDCLASSEXW existing{};
    existing.cbSize = sizeof(existing);
    if (GetClassInfoExW(h_inst, k_wallpaper_class_name, &existing)) {
        return true;
    }
    WNDCLASSEXW wc{ sizeof(WNDCLASSEXW) };
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = &wallpaper_wnd_proc;
    wc.hInstance = h_inst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = k_wallpaper_class_name;
    return RegisterClassExW(&wc) != 0;
}

std::string wide_to_utf8(const wchar_t* ws) {
    if (!ws || ws[0] == L'\0') return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

BOOL CALLBACK enum_monitors_proc(HMONITOR h_mon, HDC, LPRECT, LPARAM l_param) {
    auto* list = reinterpret_cast<std::vector<MonitorInfo>*>(l_param);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(h_mon, &mi)) {
        return TRUE;
    }
    MonitorInfo info{};
    info.index = static_cast<uint32_t>(list->size());
    info.device_name = wide_to_utf8(mi.szDevice);
    info.is_primary = (mi.dwFlags & MONITORINFOF_PRIMARY) != 0;
    const int32_t w = std::max<int32_t>(0, mi.rcMonitor.right - mi.rcMonitor.left);
    const int32_t h = std::max<int32_t>(0, mi.rcMonitor.bottom - mi.rcMonitor.top);
    info.rect = MonitorRect{
        mi.rcMonitor.left,
        mi.rcMonitor.top,
        static_cast<uint32_t>(w),
        static_cast<uint32_t>(h),
    };

    std::string short_name = info.device_name;
    if (const size_t slash = short_name.find_last_of('\\'); slash != std::string::npos) {
        short_name = short_name.substr(slash + 1);
    }
    info.friendly_name =
        std::format("{} ({}x{}){}", short_name.empty() ? std::format("Monitor {}", info.index + 1) : short_name,
                    info.rect.width, info.rect.height, info.is_primary ? " [Primary]" : "");
    list->push_back(std::move(info));
    return TRUE;
}

MonitorRect query_primary_monitor_rect() {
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

MonitorRect resolve_target_monitor_rect(std::string_view selector, bool& out_is_span, std::string& out_active_name) {
    out_is_span = false;
    const std::string lower = slw::util::to_lower_ascii(selector);

    if (lower == "span" || lower == "all") {
        const int32_t vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
        const int32_t vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
        const int32_t vw = std::max<int32_t>(0, GetSystemMetrics(SM_CXVIRTUALSCREEN));
        const int32_t vh = std::max<int32_t>(0, GetSystemMetrics(SM_CYVIRTUALSCREEN));
        if (vw > 0 && vh > 0) {
            out_is_span = true;
            out_active_name = "span";
            return MonitorRect{ vx, vy, static_cast<uint32_t>(vw), static_cast<uint32_t>(vh) };
        }
    }

    const auto monitors = enumerate_monitors();
    if (!lower.empty() && lower != "primary") {
        // Match by exact device_name (case-insensitive)
        for (const auto& m : monitors) {
            if (slw::util::to_lower_ascii(m.device_name) == lower) {
                out_active_name = m.device_name;
                return m.rect;
            }
        }
        // Match by 0-based index
        if (const auto idx = slw::util::parse_uint32(lower); idx.has_value() && *idx < monitors.size()) {
            out_active_name = monitors[*idx].device_name;
            return monitors[*idx].rect;
        }
        log::warn("Requested monitor '{}' not found among {} display(s); falling back to primary", selector,
                  monitors.size());
    }

    for (const auto& m : monitors) {
        if (m.is_primary) {
            out_active_name = m.device_name;
            return m.rect;
        }
    }
    out_active_name = "primary";
    return query_primary_monitor_rect();
}

class Win32DesktopHost final : public IDesktopHost {
public:
    ~Win32DesktopHost() override { detach(); }

    VoidResult attach_primary_monitor() override { return attach_monitor(""); }

    VoidResult attach_monitor(std::string_view monitor_selector) override {
        detach();
        m_requested_selector = std::string(monitor_selector);

        const uint32_t build = query_windows_build_number();
        HWND progman = FindWindowW(L"Progman", nullptr);
        if (!progman) {
            return make_error(ErrorCode::HostError, "Progman window not found (Explorer not running?)");
        }

        // Trigger Explorer to spawn the desktop WorkerW hierarchy (Spec v3.1 Section 5.1).
        DWORD_PTR msg_result = 0;
        SendMessageTimeoutW(progman, k_msg_spawn_worker_w, 0xD, 0x1, SMTO_NORMAL | SMTO_ABORTIFHUNG, 1000, &msg_result);

        const LONG_PTR progman_ex_style = GetWindowLongPtrW(progman, GWL_EXSTYLE);
        const bool is_raised = (progman_ex_style & WS_EX_NOREDIRECTIONBITMAP) != 0;

        ShellSearchResult search{};
        search.raised_desktop = is_raised;

        if (is_raised) {
            search.def_view = FindWindowExW(progman, nullptr, L"SHELLDLL_DefView", nullptr);
            search.shell_view_host = progman;
        }
        if (!search.def_view) {
            EnumWindows(&enum_find_shell_view_proc, reinterpret_cast<LPARAM>(&search));
        }

        HWND parent_hwnd = nullptr;
        DWORD ex_style = WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT;
        HWND insert_after = HWND_TOP;

        if (is_raised && search.def_view != nullptr) {
            // Windows 11 24H2+ Raised Desktop:
            // WS_CHILD | WS_EX_LAYERED (alpha 255) child of Progman, directly behind SHELLDLL_DefView.
            m_mode = DesktopMode::RaisedProgman;
            parent_hwnd = progman;
            ex_style |= WS_EX_LAYERED;
            insert_after = search.def_view;
        } else {
            // Classic Desktop: child of top-level WorkerW behind the window hosting SHELLDLL_DefView.
            if (!search.worker_w_behind_icons) {
                SendMessageTimeoutW(progman, k_msg_spawn_worker_w, 0, 0, SMTO_NORMAL | SMTO_ABORTIFHUNG, 1000,
                                    &msg_result);
                EnumWindows(&enum_find_shell_view_proc, reinterpret_cast<LPARAM>(&search));
            }
            if (!search.worker_w_behind_icons) {
                return make_error(ErrorCode::HostError,
                                  "Unable to locate desktop WorkerW behind SHELLDLL_DefView (build={}, raised={})",
                                  build, is_raised);
            }
            m_mode = DesktopMode::ClassicWorkerW;
            parent_hwnd = search.worker_w_behind_icons;
        }

        HINSTANCE h_inst = GetModuleHandleW(nullptr);
        if (!ensure_wallpaper_class_registered(h_inst)) {
            return make_error(ErrorCode::HostError, "RegisterClassExW failed for wallpaper surface");
        }

        m_target_rect = resolve_target_monitor_rect(m_requested_selector, m_is_span, m_active_monitor_name);
        if (m_target_rect.width == 0 || m_target_rect.height == 0) {
            return make_error(ErrorCode::HostError, "Target monitor reported zero dimensions");
        }

        RECT mapped{
            m_target_rect.x,
            m_target_rect.y,
            m_target_rect.x + static_cast<LONG>(m_target_rect.width),
            m_target_rect.y + static_cast<LONG>(m_target_rect.height),
        };
        MapWindowPoints(nullptr, parent_hwnd, reinterpret_cast<LPPOINT>(&mapped), 2);

        const int local_x = mapped.left;
        const int local_y = mapped.top;
        const int local_w = static_cast<int>(m_target_rect.width);
        const int local_h = static_cast<int>(m_target_rect.height);

        HWND hwnd = CreateWindowExW(ex_style, k_wallpaper_class_name, L"SlwWallpaperSurface",
                                    WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_CLIPCHILDREN, local_x, local_y,
                                    local_w, local_h, parent_hwnd, nullptr, h_inst, nullptr);

        if (!hwnd) {
            const DWORD err = GetLastError();
            return make_error(ErrorCode::HostError, "CreateWindowExW for wallpaper failed (Win32 error {})", err);
        }

        if (m_mode == DesktopMode::RaisedProgman) {
            if (!SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA)) {
                log::warn("SetLayeredWindowAttributes failed (Win32 error {})", GetLastError());
            }
        }

        if (!SetWindowPos(hwnd, insert_after, local_x, local_y, local_w, local_h, SWP_NOACTIVATE | SWP_SHOWWINDOW)) {
            log::warn("SetWindowPos during attach failed (Win32 error {})", GetLastError());
        }

        m_parent_hwnd = parent_hwnd;
        m_hwnd = hwnd;

        log::info("Desktop host attached: mode={} (build={}, progman_ex=0x{:X}), monitor='{}', rect={}x{} at ({},{}), "
                  "local=({},{})",
                  desktop_mode_name(m_mode), build, static_cast<unsigned long long>(progman_ex_style),
                  m_active_monitor_name, m_target_rect.width, m_target_rect.height, m_target_rect.x, m_target_rect.y,
                  local_x, local_y);
        return {};
    }

    VoidResult update_bounds() override {
        if (!m_hwnd || !IsWindow(m_hwnd) || !m_parent_hwnd || !IsWindow(m_parent_hwnd)) {
            return make_error(ErrorCode::HostError, "Desktop host window invalid during update_bounds");
        }

        m_target_rect = resolve_target_monitor_rect(m_requested_selector, m_is_span, m_active_monitor_name);
        if (m_target_rect.width == 0 || m_target_rect.height == 0) {
            return {};
        }

        RECT mapped{
            m_target_rect.x,
            m_target_rect.y,
            m_target_rect.x + static_cast<LONG>(m_target_rect.width),
            m_target_rect.y + static_cast<LONG>(m_target_rect.height),
        };
        MapWindowPoints(nullptr, m_parent_hwnd, reinterpret_cast<LPPOINT>(&mapped), 2);

        HWND insert_after = HWND_TOP;
        if (m_mode == DesktopMode::RaisedProgman) {
            HWND def_view = FindWindowExW(m_parent_hwnd, nullptr, L"SHELLDLL_DefView", nullptr);
            if (def_view) insert_after = def_view;
        }

        if (!SetWindowPos(m_hwnd, insert_after, mapped.left, mapped.top, static_cast<int>(m_target_rect.width),
                          static_cast<int>(m_target_rect.height), SWP_NOACTIVATE | SWP_SHOWWINDOW)) {
            log::warn("SetWindowPos during update_bounds failed (Win32 error {})", GetLastError());
        }

        log::info("Desktop host bounds updated (monitor='{}'): {}x{} at screen ({},{})", m_active_monitor_name,
                  m_target_rect.width, m_target_rect.height, m_target_rect.x, m_target_rect.y);
        return {};
    }

    void detach() override {
        if (!m_hwnd) return;
        const bool was_valid = IsWindow(m_hwnd) != FALSE;
        if (was_valid) {
            ShowWindow(m_hwnd, SW_HIDE);
            // Clear WS_CHILD and set WS_POPUP before unparenting per MSDN SetParent guidance.
            LONG_PTR style = GetWindowLongPtrW(m_hwnd, GWL_STYLE);
            style = (style & ~WS_CHILD) | WS_POPUP;
            SetWindowLongPtrW(m_hwnd, GWL_STYLE, style);
            SetParent(m_hwnd, nullptr);
            DestroyWindow(m_hwnd);
        }
        m_hwnd = nullptr;
        m_parent_hwnd = nullptr;
        m_target_rect = {};
        if (was_valid) {
            restore_desktop_wallpaper();
            log::info("Desktop host detached and original wallpaper restored");
        }
    }

    HWND wallpaper_hwnd() const noexcept override { return m_hwnd; }
    MonitorRect primary_monitor_screen_rect() const noexcept override { return m_target_rect; }
    DesktopMode mode() const noexcept override { return m_mode; }
    std::string active_monitor_name() const override { return m_active_monitor_name; }
    bool is_spanning_all_monitors() const noexcept override { return m_is_span; }

private:
    HWND m_parent_hwnd = nullptr;
    HWND m_hwnd = nullptr;
    MonitorRect m_target_rect{};
    DesktopMode m_mode = DesktopMode::ClassicWorkerW;
    std::string m_requested_selector;
    std::string m_active_monitor_name;
    bool m_is_span = false;
};

} // namespace

std::vector<MonitorInfo> enumerate_monitors() {
    std::vector<MonitorInfo> list;
    EnumDisplayMonitors(nullptr, nullptr, &enum_monitors_proc, reinterpret_cast<LPARAM>(&list));
    return list;
}

std::unique_ptr<IDesktopHost> create_win32_desktop_host() {
    return std::make_unique<Win32DesktopHost>();
}

uint32_t query_windows_build_number() noexcept {
    wchar_t buf[32]{};
    DWORD buf_size = sizeof(buf);
    const LSTATUS status = RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion",
                                        L"CurrentBuildNumber", RRF_RT_REG_SZ, nullptr, buf, &buf_size);
    if (status != ERROR_SUCCESS) return 0;
    return static_cast<uint32_t>(std::wcstoul(buf, nullptr, 10));
}

} // namespace slw::host
