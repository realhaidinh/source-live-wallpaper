#include "slw/core/log.hpp"
#include "slw/host/desktop_host.hpp"

#include <dwmapi.h>
#include <shellapi.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <cwchar>

namespace slw::host {

namespace {

#ifndef EVENT_OBJECT_CLOAKED
#define EVENT_OBJECT_CLOAKED 0x8017
#endif
#ifndef EVENT_OBJECT_UNCLOAKED
#define EVENT_OBJECT_UNCLOAKED 0x8018
#endif

constexpr ULONGLONG k_window_event_debounce_ms = 100;

bool is_window_cloaked(HWND hwnd) noexcept {
    DWORD cloaked = 0;
    const HRESULT hr = DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, &cloaked, sizeof(cloaked));
    return SUCCEEDED(hr) && cloaked != 0;
}

bool is_ignored_shell_window(HWND hwnd) noexcept {
    wchar_t cls[64]{};
    if (GetClassNameW(hwnd, cls, _countof(cls)) <= 0) return false;
    return wcscmp(cls, L"Progman") == 0 || wcscmp(cls, L"WorkerW") == 0 || wcscmp(cls, L"Shell_TrayWnd") == 0 ||
           wcscmp(cls, L"Shell_SecondaryTrayWnd") == 0;
}

struct CoverageEnumCtx {
    RECT monitor_rect{};
    DWORD own_pid = 0;
    bool covered = false;
};

BOOL CALLBACK enum_window_coverage_proc(HWND hwnd, LPARAM l_param) {
    auto* ctx = reinterpret_cast<CoverageEnumCtx*>(l_param);
    if (!IsWindowVisible(hwnd) || IsIconic(hwnd)) return TRUE;

    DWORD pid = 0;
    GetWindowThreadProcessId(hwnd, &pid);
    if (pid == ctx->own_pid) return TRUE;

    const LONG_PTR ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
    if ((ex_style & WS_EX_TOOLWINDOW) != 0 && (ex_style & WS_EX_APPWINDOW) == 0) return TRUE;
    if (is_ignored_shell_window(hwnd)) return TRUE;
    if (is_window_cloaked(hwnd)) return TRUE;

    RECT wr{};
    if (!GetWindowRect(hwnd, &wr)) return TRUE;
    if (wr.right - wr.left < 64 || wr.bottom - wr.top < 64) return TRUE;

    RECT inter{};
    if (!IntersectRect(&inter, &wr, &ctx->monitor_rect)) return TRUE;

    const bool is_maximized = IsZoomed(hwnd) != FALSE;
    const int64_t mon_w = std::max<int64_t>(1, ctx->monitor_rect.right - ctx->monitor_rect.left);
    const int64_t mon_h = std::max<int64_t>(1, ctx->monitor_rect.bottom - ctx->monitor_rect.top);
    const int64_t mon_area = mon_w * mon_h;
    const int64_t int_area =
        static_cast<int64_t>(inter.right - inter.left) * static_cast<int64_t>(inter.bottom - inter.top);

    // Pause when any maximized window occupies the monitor OR a window covers >= 98% (borderless fullscreen).
    if ((is_maximized && int_area * 2 >= mon_area) || (int_area * 100 >= mon_area * 98)) {
        ctx->covered = true;
        return FALSE;
    }
    return TRUE;
}

bool query_notification_state_busy() noexcept {
    QUERY_USER_NOTIFICATION_STATE quns = QUNS_ACCEPTS_NOTIFICATIONS;
    if (FAILED(SHQueryUserNotificationState(&quns))) {
        return false;
    }
    return quns == QUNS_BUSY || quns == QUNS_RUNNING_D3D_FULL_SCREEN || quns == QUNS_PRESENTATION_MODE;
}

bool query_on_battery() noexcept {
    SYSTEM_POWER_STATUS sps{};
    if (!GetSystemPowerStatus(&sps)) {
        return false;
    }
    // ACLineStatus == 0 -> offline (on battery); 1 -> AC; 255 -> unknown.
    return sps.ACLineStatus == 0;
}

bool query_occluded_single(MonitorRect target_monitor) {
    if (target_monitor.width == 0 || target_monitor.height == 0) return false;
    CoverageEnumCtx ctx{};
    ctx.monitor_rect = {
        target_monitor.x,
        target_monitor.y,
        target_monitor.x + static_cast<LONG>(target_monitor.width),
        target_monitor.y + static_cast<LONG>(target_monitor.height),
    };
    ctx.own_pid = GetCurrentProcessId();
    EnumWindows(&enum_window_coverage_proc, reinterpret_cast<LPARAM>(&ctx));
    return ctx.covered;
}

bool query_occluded(MonitorRect target_monitor, bool span_all_monitors) {
    if (!span_all_monitors) {
        return query_occluded_single(target_monitor);
    }
    const auto monitors = enumerate_monitors();
    if (monitors.empty()) {
        return query_occluded_single(target_monitor);
    }
    // In span mode, pause only when EVERY monitor is covered by a maximized/fullscreen window.
    for (const auto& m : monitors) {
        if (!query_occluded_single(m.rect)) {
            return false;
        }
    }
    return true;
}

} // namespace

// Note: AutoPauseWatcher::start() and stop() must be called on the same message-pumping thread.
struct AutoPauseWatcher::Impl {
    static inline thread_local Impl* s_tls_current = nullptr;

    MonitorRect monitor{};
    bool span_all_monitors = false;
    bool occlusion_enabled = true;
    SnapshotCallback callback;
    DWORD owner_thread_id = 0;
    ULONGLONG last_event_eval_ms = 0;
    AutoPauseSnapshot last_snapshot{};
    std::array<HWINEVENTHOOK, 5> hooks{};

    void evaluate_full() {
        if (!callback) return;
        if (occlusion_enabled) {
            last_snapshot = AutoPauseWatcher::query_current_snapshot(monitor, span_all_monitors);
        } else {
            last_snapshot = AutoPauseSnapshot{};
            last_snapshot.on_battery = query_on_battery();
        }
        last_event_eval_ms = GetTickCount64();
        callback(last_snapshot);
    }

    void evaluate_window_event() {
        if (!callback || !occlusion_enabled) return;
        const ULONGLONG now = GetTickCount64();
        if (now - last_event_eval_ms < k_window_event_debounce_ms) {
            return;
        }
        last_event_eval_ms = now;
        last_snapshot.occluded_or_fullscreen = query_occluded(monitor, span_all_monitors);
        callback(last_snapshot);
    }

    static void CALLBACK win_event_proc(HWINEVENTHOOK, DWORD event, HWND hwnd, LONG id_object, LONG id_child, DWORD,
                                        DWORD) {
        if (!s_tls_current || !s_tls_current->occlusion_enabled || hwnd == nullptr) return;
        if (event >= EVENT_OBJECT_SHOW && event <= EVENT_OBJECT_UNCLOAKED) {
            if (id_object != OBJID_WINDOW || id_child != CHILDID_SELF) return;
            // Ignore child popups, tooltips, hover previews, shell, and tool windows to avoid
            // EnumWindows + DwmGetWindowAttribute churn while moving the mouse.
            if (GetAncestor(hwnd, GA_ROOT) != hwnd) return;
            if (is_ignored_shell_window(hwnd)) return;
            const LONG_PTR ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            if ((ex_style & WS_EX_TOOLWINDOW) != 0 && (ex_style & WS_EX_APPWINDOW) == 0) return;
        }
        s_tls_current->evaluate_window_event();
    }
};

AutoPauseWatcher::~AutoPauseWatcher() {
    stop();
}

AutoPauseSnapshot AutoPauseWatcher::query_current_snapshot(MonitorRect target_monitor, bool span_all_monitors) {
    AutoPauseSnapshot snap{};
    snap.notification_state_busy = query_notification_state_busy();
    snap.on_battery = query_on_battery();
    snap.occluded_or_fullscreen = query_occluded(target_monitor, span_all_monitors);
    return snap;
}

VoidResult AutoPauseWatcher::start(MonitorRect target_monitor, SnapshotCallback callback, bool span_all_monitors,
                                   bool occlusion_enabled) {
    stop();
    m_impl = new Impl();
    m_impl->monitor = target_monitor;
    m_impl->span_all_monitors = span_all_monitors;
    m_impl->occlusion_enabled = occlusion_enabled;
    m_impl->callback = std::move(callback);
    m_impl->owner_thread_id = GetCurrentThreadId();
    Impl::s_tls_current = m_impl;

    const DWORD flags = WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS;
    struct HookRange {
        DWORD min_evt;
        DWORD max_evt;
        const char* name;
    };
    static constexpr std::array<HookRange, 5> k_ranges = { {
        { EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND, "FOREGROUND" },
        { EVENT_SYSTEM_MOVESIZEEND, EVENT_SYSTEM_MOVESIZEEND, "MOVESIZEEND" },
        { EVENT_SYSTEM_MINIMIZESTART, EVENT_SYSTEM_MINIMIZEEND, "MINIMIZE" },
        { EVENT_OBJECT_SHOW, EVENT_OBJECT_HIDE, "SHOW/HIDE" },
        { EVENT_OBJECT_CLOAKED, EVENT_OBJECT_UNCLOAKED, "CLOAK" },
    } };

    for (size_t i = 0; i < k_ranges.size(); ++i) {
        m_impl->hooks[i] =
            SetWinEventHook(k_ranges[i].min_evt, k_ranges[i].max_evt, nullptr, &Impl::win_event_proc, 0, 0, flags);
        if (!m_impl->hooks[i]) {
            log::warn("SetWinEventHook({}) failed (Win32 error {})", k_ranges[i].name, GetLastError());
        }
    }

    m_impl->evaluate_full();
    return {};
}

void AutoPauseWatcher::stop() {
    if (!m_impl) return;
    if (m_impl->owner_thread_id != GetCurrentThreadId()) {
        log::warn("AutoPauseWatcher::stop called from a different thread than start");
    }
    for (HWINEVENTHOOK& h : m_impl->hooks) {
        if (h) {
            UnhookWinEvent(h);
            h = nullptr;
        }
    }
    if (Impl::s_tls_current == m_impl) {
        Impl::s_tls_current = nullptr;
    }
    delete m_impl;
    m_impl = nullptr;
}

void AutoPauseWatcher::set_target_monitor(MonitorRect target_monitor, bool span_all_monitors) {
    if (!m_impl) return;
    m_impl->monitor = target_monitor;
    m_impl->span_all_monitors = span_all_monitors;
    m_impl->evaluate_full();
}

void AutoPauseWatcher::set_occlusion_enabled(bool enabled) {
    if (!m_impl) return;
    if (m_impl->occlusion_enabled == enabled) return;
    m_impl->occlusion_enabled = enabled;
    m_impl->evaluate_full();
}

void AutoPauseWatcher::evaluate_now() {
    if (!m_impl) return;
    m_impl->evaluate_full();
}

} // namespace slw::host
